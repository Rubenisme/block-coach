"""Frame packs: what the browser uploads instead of the whole recording.

The phone plays the recording and watches five areas: the score, the board
and each tray slot. It sends a crop of an area only once that area has stood still
for a moment (``STABLE`` samples), plus how long it stayed that way. A piece
being dragged never stands still, so drag frames are never sent, and nothing
outside these areas leaves the phone.

The server rebuilds a 30 fps timeline from the crops: at each moment every
area shows its latest still crop, or is unknown while it was moving. That
timeline goes through the same reconstruction as a full video.

``filter_video`` is the reference implementation of the browser filter
(``web/static/filter.js`` mirrors it); it is used to tune and test it.

Pack file layout: b"BCPK", uint32 manifest length, manifest JSON, image bytes.
The manifest lists every crop as {"r": area, "t0", "t1", "off", "len"}.
"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from .cells import Observation, SlotObs, classify_cells, recognize_slot
from .grid import Geometry, detect_geometry_robust
from .score import read_score, score_region
from .video import FrameObs, _scale, iter_frames, video_info
from ..engine.board import board_from_grid

MAGIC = b"BCPK"
TIMELINE_FPS = 30
AREAS = ("score", "board", "slot0", "slot1", "slot2")

# The browser filter (keep in step with filter.js)
SAMPLE_FPS = 20            # video time sampled per second
STABLE = 3                 # samples an area must stay unchanged before it is sent
SIG_SIZE = {"score": (40, 10), "board": (32, 32), "slot0": (16, 16), "slot1": (16, 16), "slot2": (16, 16)}
DIFF_LEVEL = 18            # grey-level change that counts for one signature pixel
DIFF_PIXELS = 2            # changed signature pixels that make the area "changed"
MARGIN = 3                 # pixels around each area


def area_rects(g: Geometry) -> dict[str, tuple[int, int, int, int]]:
    """(x, y, w, h) of each watched area, in work-scale pixels."""
    def clip(x0, y0, x1, y1):
        x0, y0 = max(0, int(x0) - MARGIN), max(0, int(y0) - MARGIN)
        x1, y1 = min(g.width, int(np.ceil(x1)) + MARGIN), min(g.height, int(np.ceil(y1)) + MARGIN)
        return x0, y0, x1 - x0, y1 - y0
    from .score import _X0, _X1, _Y0, _Y1
    bx, by, bs, bh = g.board_rect
    out = {
        "score": clip(g.x0 + _X0 * g.cell, g.y0 + _Y0 * g.ch, g.x0 + _X1 * g.cell, g.y0 + _Y1 * g.ch),
        "board": clip(bx, by, bx + bs, by + bh),
    }
    for i in range(3):      # each slot on its own: a piece dragged over one must not hide the others
        x, y, w, h = g.slot_rect(i)
        out[f"slot{i}"] = clip(x, y, x + w, y + h)
    return out


def geometry_json(g: Geometry) -> dict:
    return {**g.to_json(), "areas": {k: list(v) for k, v in area_rects(g).items()}}


# --------------------------------------------------------------------------
# Reading a pack
# --------------------------------------------------------------------------

def write_pack(manifest: dict, images: list[bytes]) -> bytes:
    off, crops = 0, []
    for c, img in zip(manifest["crops"], images):
        crops.append({**c, "off": off, "len": len(img)})
        off += len(img)
    m = json.dumps({**manifest, "crops": crops}).encode()
    return MAGIC + struct.pack("<I", len(m)) + m + b"".join(images)


def read_pack(data: bytes) -> tuple[dict, bytes]:
    if data[:4] != MAGIC:
        raise ValueError("not a frame pack")
    n = struct.unpack("<I", data[4:8])[0]
    return json.loads(data[8:8 + n]), data[8 + n:]


@dataclass
class _Part:
    t0: float
    t1: float
    value: object


def _observe_crop(area: str, crop: np.ndarray, g: Geometry, rect) -> object:
    """Read one area from its crop, by placing it back into an empty frame."""
    x, y, w, h = rect
    canvas = np.zeros((g.height, g.width, 3), np.uint8)
    ch, cw = min(h, crop.shape[0]), min(w, crop.shape[1])
    canvas[y:y + ch, x:x + cw] = crop[:ch, :cw]
    if area == "board":
        states, _, suspect = classify_cells(canvas, g)
        return states, suspect
    if area.startswith("slot"):
        return recognize_slot(canvas, g, int(area[4]))
    return read_score(canvas, g)


REFINE_MIN_CROPS = 10
REFINE_SEARCH = 4      # pixels around each expected grid line


def refine_geometry(g: Geometry, rect, crops: list[np.ndarray]) -> Geometry:
    """Fit the grid lines in the average of the still board crops.

    The few sample frames the geometry comes from are each off by a pixel or
    two, and the grid is not quite square. Averaged over all still boards the
    dark lines between cells stand out; the inner seven in each direction are
    fitted (the outer two are the frame).
    """
    x, y, w, h = rect
    same = [c for c in crops if c.shape[:2] == (h, w)]
    if len(same) < REFINE_MIN_CROPS:
        return g
    mean = np.mean([cv2.cvtColor(c, cv2.COLOR_BGR2HSV)[:, :, 2] for c in same], axis=0)
    fits = []
    for prof, start, size in ((mean.mean(axis=1), g.y0 - y, g.ch), (mean.mean(axis=0), g.x0 - x, g.cell)):
        pos = []
        for i in range(1, 8):
            e = start + i * size
            lo, hi = int(max(0, np.floor(e - REFINE_SEARCH))), int(min(len(prof) - 1, np.ceil(e + REFINE_SEARCH)))
            seg = prof[lo:hi + 1]
            k = int(np.argmin(seg))
            d = 0.0
            if 0 < k < len(seg) - 1:
                a, b, c = seg[k - 1], seg[k], seg[k + 1]
                if a - 2 * b + c:
                    d = float((a - c) / (2 * (a - 2 * b + c)))
            pos.append(lo + k + d)
        step, off = np.polyfit(np.arange(1, 8), pos, 1)
        fits.append((off, step))
    (oy, sy), (ox, sx) = fits
    if abs(sx - g.cell) > 1.5 or abs(sy - g.ch) > 1.5:
        return g      # not a grid: keep what we had
    return Geometry(float(ox + x), float(oy + y), float(sx), g.width, g.height, float(sy))


def observe_pack(manifest: dict, blob: bytes,
                 progress: Callable[[float], None] | None = None) -> tuple[Geometry, list[FrameObs]]:
    gj = manifest["geometry"]
    g0 = Geometry(gj["x0"], gj["y0"], gj["cell"], gj["width"], gj["height"], gj.get("cell_h", 0.0))
    rects = area_rects(g0)          # where the browser cut the crops
    parts: dict[str, list[_Part]] = {a: [] for a in AREAS}
    crops = manifest["crops"]
    images = []
    for c in crops:
        buf = np.frombuffer(blob[c["off"]:c["off"] + c["len"]], np.uint8)
        images.append(cv2.imdecode(buf, cv2.IMREAD_COLOR))
    g = refine_geometry(g0, rects["board"], [im for c, im in zip(crops, images)
                                             if c["r"] == "board" and im is not None])
    for k, (c, img) in enumerate(zip(crops, images)):
        if img is None:
            continue
        parts[c["r"]].append(_Part(c["t0"], c["t1"], _observe_crop(c["r"], img, g, rects[c["r"]])))
        if progress and k % 50 == 0:
            progress(k / max(1, len(crops)))
    for a in AREAS:
        parts[a].sort(key=lambda p: p.t0)

    unknown_states = np.full((8, 8), -1, np.int8)
    no_suspect = np.zeros((8, 8), bool)
    idx = {a: 0 for a in AREAS}

    def at(a, t):
        ps = parts[a]
        while idx[a] < len(ps) and ps[idx[a]].t1 < t - 1e-6:
            idx[a] += 1
        if idx[a] < len(ps) and ps[idx[a]].t0 <= t + 1e-6:
            return ps[idx[a]].value
        return None

    duration = float(manifest.get("duration") or max((c["t1"] for c in crops), default=0.0))
    frames: list[FrameObs] = []
    for i in range(int(duration * TIMELINE_FPS) + 1):
        t = i / TIMELINE_FPS
        b, sc = at("board", t), at("score", t)
        states, suspect = b if b is not None else (unknown_states, no_suspect)
        slots = [at(f"slot{i}", t) or SlotObs("unknown", None, 0.0) for i in range(3)]
        sure = (states >= 0) & ~suspect
        board = board_from_grid(states == 1) if (states >= 0).all() else None
        obs = Observation(board, states, slots, g, {"suspect": int((suspect & (states == 1)).sum()), "score": sc},
                          known=board_from_grid(sure), filled=board_from_grid(sure & (states == 1)))
        frames.append(FrameObs(t, i, obs))
    return g, frames


# --------------------------------------------------------------------------
# Reference browser filter
# --------------------------------------------------------------------------

def signature(img: np.ndarray, rect, area: str) -> np.ndarray:
    x, y, w, h = rect
    grey = cv2.cvtColor(img[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
    return cv2.resize(grey, SIG_SIZE[area], interpolation=cv2.INTER_AREA).astype(np.int16)


def changed(a: np.ndarray, b: np.ndarray) -> bool:
    return int((np.abs(a - b) > DIFF_LEVEL).sum()) >= DIFF_PIXELS


class AreaWatcher:
    """Sends an area once it has stood still for STABLE samples; tracks how long it stays."""

    def __init__(self, area: str):
        self.area = area
        self.prev = None
        self.run = 0
        self.run_start = 0.0
        self.ref = None          # signature of the crop sent last, while the area still matches it
        self.open = None         # the crop record being extended

    def step(self, t: float, sig: np.ndarray):
        """Returns a new crop record (to fill with the current frame) or None."""
        out = None
        if self.ref is not None and changed(sig, self.ref):
            # moved away from what was sent: needs STABLE fresh samples again
            self.ref, self.open = None, None
            self.run, self.run_start = 1, t
        elif self.prev is not None and not changed(sig, self.prev):
            self.run += 1
        else:
            self.run, self.run_start = 1, t
        if self.ref is None and self.run >= STABLE:
            self.ref = sig
            self.open = {"r": self.area, "t0": round(self.run_start, 3), "t1": round(t, 3)}
            out = self.open
        elif self.open is not None:
            self.open["t1"] = round(t, 3)
        self.prev = sig
        return out


JPEG_QUALITY = {"score": 85, "board": 75}   # None: PNG; slots use the board's


def encode(area: str, crop: np.ndarray) -> bytes:
    q = JPEG_QUALITY.get(area, JPEG_QUALITY["board"])
    if q is None:
        return cv2.imencode(".png", crop)[1].tobytes()
    return cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


def filter_video(path: str, sample_fps: float = SAMPLE_FPS) -> bytes:
    """Build the pack the browser would upload for this recording."""
    info = video_info(path)
    fps = info["fps"] or 30.0
    every = max(1, round(fps / sample_fps))
    total = info["frames"] or 1
    samples = [img for _, _, img in iter_frames(path, every=max(1, total // 8))][:8]
    g = detect_geometry_robust(samples)
    if g is None:
        raise ValueError("could not find the 8x8 board in this video")
    rects = area_rects(g)
    watchers = {a: AreaWatcher(a) for a in AREAS}
    crops, images = [], []
    for _, t, img in iter_frames(path, every=every):
        for a, w in watchers.items():
            rec = w.step(t, signature(img, rects[a], a))
            if rec is not None:
                x, y, cw, ch = rects[a]
                crops.append(rec)
                images.append(encode(a, img[y:y + ch, x:x + cw]))
    manifest = {"version": 1, "duration": info["duration"], "geometry": g.to_json(),
                "sample_fps": fps / every, "source": {"width": info["width"], "height": info["height"]},
                "crops": crops}
    return write_pack(manifest, images)
