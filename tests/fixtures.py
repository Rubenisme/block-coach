from pathlib import Path

import pytest

from blockcoach.engine.board import Piece, board_from_ascii

FIXTURES = Path(__file__).parent / "fixtures"
RAW = Path(__file__).parent.parent / "data" / "raw"
# The sample recording (15 MB) is not in git; its filtered version (block-solver.bcpack: the
# still crops the browser would upload) is, and the reconstruction tests run on that.
VIDEO = RAW / "block-solver.mp4"
PACK = RAW / "block-solver.bcpack"
needs_video = pytest.mark.skipif(not VIDEO.exists(), reason=f"sample recording not in {RAW}")


def pack_frames():
    """(manifest, frames) of the filtered sample recording."""
    from blockcoach.vision.pack import observe_pack, read_pack
    manifest, images = read_pack(PACK.read_bytes())
    return manifest, observe_pack(manifest, images)[1]


def load_position(name: str):
    """Return (board, [Piece|None]*3) from a fixture file."""
    lines = [ln.rstrip() for ln in (FIXTURES / name).read_text().splitlines()
             if ln.strip() and not (ln.startswith("#") and " " in ln)]
    board = board_from_ascii("\n".join(lines[:8]))
    tray_txt = "\n".join(lines[8:]).split("--")
    tray = []
    for t in tray_txt:
        t = t.strip("\n")
        tray.append(None if t.strip() in ("", "-") else Piece.from_ascii(t))
    return board, tray
