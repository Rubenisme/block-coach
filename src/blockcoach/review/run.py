"""End-to-end analysis of an uploaded screenshot or recording."""
from __future__ import annotations

from typing import Callable

import cv2
import numpy as np

from ..engine.board import Piece, board_from_grid, board_to_grid
from ..engine.dealer import Dealer
from ..vision.pack import observe_pack, read_pack
from ..vision.video import observe_image, observe_video, video_info
from .advice import advise
from .attribute import find_mistakes
from .reconstruct import reconstruct

IMAGE_MAX_WIDTH = 900
# The website models this game's pieces, for advice and reviews alike.
DEALER = Dealer(new_wood_block=True)

Progress = Callable[[float, str], None]


def _noop(p: float, msg: str) -> None:
    pass


def load_image(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("could not read this image")
    h, w = img.shape[:2]
    if w > IMAGE_MAX_WIDTH:
        img = cv2.resize(img, (IMAGE_MAX_WIDTH, int(round(h * IMAGE_MAX_WIDTH / w))),
                         interpolation=cv2.INTER_AREA)
    return img


def analyze_image(path: str, progress: Progress = _noop) -> dict:
    progress(0.1, "Reading the board")
    obs = observe_image(load_image(path))
    out = {"kind": "image", "observation": obs.to_json()}
    if obs.board is None or not obs.tray_known:
        out["needs_correction"] = True
        out["message"] = ("Some cells or tray pieces could not be read. Fix them in the editor, "
                          "then ask for advice.")
        return out
    progress(0.3, "Searching the tray")
    out["advice"] = advise(obs.board, obs.tray, DEALER)
    return out


def analyze_video(path: str, progress: Progress = _noop) -> dict:
    info = video_info(path)
    progress(0.02, "Reading frames")
    geom, frames = observe_video(path, every=2, progress=lambda f: progress(0.02 + 0.6 * f, "Reading frames"))
    return _review(info, geom, frames, progress)


def analyze_pack(path: str, progress: Progress = _noop) -> dict:
    """A recording filtered in the browser: crops of the score, board and slots while they stood still."""
    with open(path, "rb") as fh:
        manifest, blob = read_pack(fh.read())
    progress(0.02, "Reading frames")
    geom, frames = observe_pack(manifest, blob, progress=lambda f: progress(0.02 + 0.3 * f, "Reading frames"))
    src = manifest.get("source") or {}
    info = {"duration": manifest.get("duration"), "width": src.get("width"), "height": src.get("height"),
            "codec": "filtered in the browser", "fps": manifest.get("sample_fps"),
            "frames": len(frames), "crops": len(manifest["crops"]), "upload_bytes": len(blob)}
    return _review(info, geom, frames, progress)


def _review(info: dict, geom, frames, progress: Progress) -> dict:
    progress(0.65, "Reconstructing moves")
    game = reconstruct(frames, info.get("duration"))
    progress(0.7, "Looking for mistakes")
    review = find_mistakes(game, DEALER, progress=lambda f: progress(0.7 + 0.22 * f, "Simulating alternatives"))
    out = {
        "kind": "video",
        "info": info,
        "geometry": geom.to_json(),
        "game": game.to_json(),
        "review": review,
        "frames_read": sum(1 for f in frames if f.obs.board is not None),
        "frames_total": len(frames),
    }
    if game.ending == "playable" and game.positions:
        last = game.positions[-1]
        progress(0.93, "Advice for the final position")
        out["final_advice"] = advise(last.board, last.tray, DEALER)
    elif game.ending == "unreadable" and game.positions:
        # The player may have kept moving after this board, so it is only a
        # starting point: the UI shows its time and asks for confirmation.
        last = game.positions[-1]
        out["last_readable"] = {"t": round(last.t_end, 3), "board": board_to_grid(last.board),
                                "tray": [p.to_ascii().split("\n") if p else None for p in last.tray]}
    return out


def advise_json(board_grid, tray_rows) -> dict:
    """Advice for a position sent by the client (e.g. after manual correction)."""
    board = board_from_grid(board_grid)
    tray = []
    for rows in tray_rows:
        if not rows or not any("#" in r for r in rows):
            tray.append(None)
        else:
            tray.append(Piece.from_ascii("\n".join(rows)))
    while len(tray) < 3:
        tray.append(None)
    return advise(board, tray[:3], DEALER)


__all__ = ["analyze_image", "analyze_video", "analyze_pack", "advise_json", "board_to_grid"]
