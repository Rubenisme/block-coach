import numpy as np
import pytest

from blockcoach.review.reconstruct import reconstruct
from blockcoach.vision.grid import Geometry
from blockcoach.vision.pack import (MAGIC, area_rects, filter_video, observe_pack, read_pack,
                                    refine_geometry, write_pack)
from fixtures import VIDEO, needs_video, pack_frames


def test_pack_round_trip():
    manifest = {"version": 1, "duration": 2.0, "crops": [{"r": "score", "t0": 0.0, "t1": 1.0},
                                                         {"r": "board", "t0": 0.5, "t1": 2.0}]}
    blob = write_pack(manifest, [b"abc", b"defgh"])
    assert blob.startswith(MAGIC)
    m, images = read_pack(blob)
    assert [(c["r"], c["len"]) for c in m["crops"]] == [("score", 3), ("board", 5)]
    c = m["crops"][1]
    assert images[c["off"]:c["off"] + c["len"]] == b"defgh"


def test_refine_finds_the_grid_lines():
    # a dark-lined grid, slightly taller than wide, offset from the guess
    true = Geometry(30.4, 281.2, 41.3, 384, 848, 41.7)
    guess = Geometry(29.0, 280.0, 41.5, 384, 848)
    rect = area_rects(guess)["board"]
    x, y, w, h = rect
    img = np.full((h, w, 3), 160, np.uint8)
    for i in range(9):
        r = int(round(true.y0 + i * true.ch - y))
        c = int(round(true.x0 + i * true.cell - x))
        if 0 <= r < h:
            img[max(0, r - 1):r + 2, :] = 40
        if 0 <= c < w:
            img[:, max(0, c - 1):c + 2] = 40
    g = refine_geometry(guess, rect, [img] * 12)
    assert abs(g.y0 - true.y0) < 0.6 and abs(g.x0 - true.x0) < 0.6
    assert abs(g.ch - true.ch) < 0.15 and abs(g.cell - true.cell) < 0.15


def test_sample_pack_reconstructs_exactly():
    manifest, frames = pack_frames()
    game = reconstruct(frames, manifest["duration"])
    assert game.unresolved == []
    assert game.ending == "game_over"
    assert len(game.moves) == 35
    sc = game.score_check
    assert sc["reconstructed"] == sc["on_screen"] == 367


@needs_video
def test_filtered_recording_reconstructs_exactly():
    blob = filter_video(str(VIDEO))
    size = VIDEO.stat().st_size
    assert len(blob) < size / 3
    manifest, images = read_pack(blob)
    _, frames = observe_pack(manifest, images)
    game = reconstruct(frames, manifest["duration"])
    assert game.unresolved == []
    assert game.ending == "game_over"
    assert len(game.moves) == 35
    sc = game.score_check
    assert sc["reconstructed"] == sc["on_screen"] == 367
