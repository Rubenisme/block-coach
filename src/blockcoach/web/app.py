"""Local web service: upload a screenshot or recording, get a review.

Run:  .venv/bin/uvicorn blockcoach.web.app:app --host 0.0.0.0 --port 8000
Then open http://<this computer's LAN IP>:8000 on the phone.
"""
from __future__ import annotations

import json
import mimetypes
import os
import sqlite3
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..review.run import advise_json, analyze_image, analyze_pack, analyze_video
from ..vision.grid import detect_geometry_robust
from ..vision.pack import MAGIC, geometry_json

ROOT = Path(os.environ.get("BLOCKCOACH_VAR", Path(__file__).resolve().parents[3] / "var"))
UPLOADS = ROOT / "uploads"
DB = ROOT / "reviews.sqlite"
STATIC = Path(__file__).parent / "static"
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic"}
MAX_UPLOAD = 1024 * 1024 * 1024
# Delete uploaded files (not the review results) after this many days; 0 keeps them.
KEEP_DAYS = float(os.environ.get("BLOCKCOACH_KEEP_DAYS", 0))

UPLOADS.mkdir(parents=True, exist_ok=True)
_lock = threading.Lock()
_pool = ThreadPoolExecutor(max_workers=1)


def _db() -> sqlite3.Connection:
    con = sqlite3.connect(DB, timeout=30)
    con.execute("""CREATE TABLE IF NOT EXISTS reviews (
        id TEXT PRIMARY KEY, kind TEXT, filename TEXT, path TEXT, status TEXT,
        progress REAL, message TEXT, created REAL, result TEXT, error TEXT)""")
    return con


def _update(rid: str, **fields) -> None:
    with _lock, _db() as con:
        cols = ", ".join(f"{k} = ?" for k in fields)
        con.execute(f"UPDATE reviews SET {cols} WHERE id = ?", (*fields.values(), rid))


def _json_default(o):
    import numpy as np
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    raise TypeError(type(o))


def _clean_uploads() -> None:
    if KEEP_DAYS <= 0:
        return
    cutoff = time.time() - KEEP_DAYS * 86400
    for f in UPLOADS.iterdir():
        try:
            if f.is_file() and f.stat().st_mtime < cutoff:
                f.unlink()
        except OSError:
            pass


def _run(rid: str, kind: str, path: str) -> None:
    last = [0.0]

    def progress(p: float, msg: str) -> None:
        now = time.time()
        if now - last[0] > 0.3 or p >= 1:
            last[0] = now
            _update(rid, progress=round(p, 3), message=msg)

    try:
        _update(rid, status="running", progress=0.0, message="Starting")
        if path.endswith(".bcpack"):
            result = analyze_pack(path, progress)
        elif kind == "video":
            result = analyze_video(path, progress)
        else:
            result = analyze_image(path, progress)
        _update(rid, status="done", progress=1.0, message="Done",
                result=json.dumps(result, default=_json_default))
    except Exception as e:  # report the failure to the client
        traceback.print_exc()
        _update(rid, status="error", message=str(e), error=traceback.format_exc())
    finally:
        _clean_uploads()


app = FastAPI(title="Block coach")


@app.on_event("startup")
def _resume() -> None:
    _clean_uploads()
    with _db() as con:
        rows = con.execute("SELECT id, kind, path FROM reviews WHERE status IN ('queued', 'running')").fetchall()
    for rid, kind, path in rows:
        _pool.submit(_run, rid, kind, path)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


class _RevalidatedStatic(StaticFiles):
    """Static files that browsers re-check (cheap 304s) so a deploy shows up without a hard reload."""

    def file_response(self, *args, **kwargs):
        resp = super().file_response(*args, **kwargs)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


app.mount("/static", _RevalidatedStatic(directory=STATIC), name="static")


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    name = file.filename or "upload"
    ext = Path(name).suffix.lower()
    if not ext and file.content_type:
        ext = mimetypes.guess_extension(file.content_type) or ""
    if ext in VIDEO_EXT or (file.content_type or "").startswith("video/"):
        kind = "video"
    elif ext in IMAGE_EXT or (file.content_type or "").startswith("image/"):
        kind = "image"
    else:
        raise HTTPException(400, "Upload a screenshot (JPEG/PNG) or a screen recording (MP4/MOV).")
    if ext == ".heic":
        raise HTTPException(400, "HEIC images are not supported yet. Take the screenshot as PNG/JPEG.")
    rid = uuid.uuid4().hex[:12]
    dest = UPLOADS / f"{rid}{ext or ('.mp4' if kind == 'video' else '.jpg')}"
    size = 0
    with dest.open("wb") as fh:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD:
                fh.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(413, "File too large.")
            fh.write(chunk)
    with _lock, _db() as con:
        con.execute("INSERT INTO reviews VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (rid, kind, name, str(dest), "queued", 0.0, "Queued", time.time(), None, None))
    _pool.submit(_run, rid, kind, str(dest))
    return {"id": rid, "kind": kind}


MAX_GEOMETRY_FRAMES = 12


@app.post("/api/geometry")
async def geometry(frames: list[UploadFile] = File(...)):
    """Where the score, board and tray slots are, from a few frames the browser sampled."""
    import cv2
    import numpy as np
    imgs = []
    for f in frames[:MAX_GEOMETRY_FRAMES]:
        data = await f.read(8 << 20)
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            imgs.append(img)
    g = detect_geometry_robust(imgs) if imgs else None
    if g is None:
        raise HTTPException(422, "Could not find the 8×8 board in this recording.")
    return geometry_json(g)


@app.post("/api/upload-pack")
async def upload_pack(file: UploadFile = File(...)):
    """A recording filtered in the browser (see vision/pack.py)."""
    rid = uuid.uuid4().hex[:12]
    dest = UPLOADS / f"{rid}.bcpack"
    size, head = 0, b""
    with dest.open("wb") as fh:
        while chunk := await file.read(1 << 20):
            if not head:
                head = chunk[:4]
                if head != MAGIC:
                    fh.close()
                    dest.unlink(missing_ok=True)
                    raise HTTPException(400, "Not a frame pack.")
            size += len(chunk)
            if size > MAX_UPLOAD:
                fh.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(413, "File too large.")
            fh.write(chunk)
    name = (file.filename or "recording").removesuffix(".bcpack")
    with _lock, _db() as con:
        con.execute("INSERT INTO reviews VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (rid, "video", name, str(dest), "queued", 0.0, "Queued", time.time(), None, None))
    _pool.submit(_run, rid, "video", str(dest))
    return {"id": rid, "kind": "video"}


@app.get("/api/reviews")
def list_reviews():
    with _db() as con:
        rows = con.execute("SELECT id, kind, filename, status, created FROM reviews "
                           "ORDER BY created DESC LIMIT 30").fetchall()
    return [{"id": r[0], "kind": r[1], "filename": r[2], "status": r[3], "created": r[4]} for r in rows]


@app.get("/api/review/{rid}")
def get_review(rid: str):
    with _db() as con:
        row = con.execute("SELECT kind, filename, status, progress, message, result, path FROM reviews "
                          "WHERE id = ?", (rid,)).fetchone()
    if not row:
        raise HTTPException(404, "No such review")
    kind, filename, status, progress, message, result, path = row
    body = {"id": rid, "kind": kind, "filename": filename, "status": status,
            "progress": progress, "message": message,
            "media": f"/api/media/{rid}" if Path(path).exists() and not path.endswith(".bcpack") else None,
            "filtered": path.endswith(".bcpack")}
    if result:
        body["result"] = json.loads(result)
    return JSONResponse(body)


@app.get("/api/media/{rid}")
def media(rid: str):
    with _db() as con:
        row = con.execute("SELECT path FROM reviews WHERE id = ?", (rid,)).fetchone()
    if not row or not Path(row[0]).exists() or row[0].endswith(".bcpack"):
        raise HTTPException(404, "No such file")
    return FileResponse(row[0])


class Position(BaseModel):
    board: list[list[int]]
    tray: list[list[str] | None]


@app.post("/api/advise")
def advise(pos: Position):
    if len(pos.board) != 8 or any(len(r) != 8 for r in pos.board):
        raise HTTPException(400, "board must be 8x8")
    try:
        result = advise_json(pos.board, pos.tray)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return JSONResponse(json.loads(json.dumps(result, default=_json_default)))
