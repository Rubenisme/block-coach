"""Bindings for the Rust rollout engine built by native/build.sh."""
from __future__ import annotations

import ctypes as C
import threading
from pathlib import Path

import numpy as np

from . import heuristic, search
from .board import LINE_POINTS, POINTS_PER_CELL, Piece
from .dealer import Dealer
from .pieces import FAMILIES, HARD_SHAPES

LIBRARY = Path(__file__).with_name("_rollout.so")
ABI = 1   # blockcoach_abi() in native/src/lib.rs
TRAY = 3
# One batch at a time, so parallel requests together stay within the worker limit.
_LOCK = threading.Lock()


class _Scoring(C.Structure):
    """``Scoring`` in native/src/lib.rs."""
    _fields_ = [
        ("line_points", C.c_int32 * 17), ("points_per_cell", C.c_int32),
        ("points_weight", C.c_double),
        ("empty", C.c_double), ("isolated", C.c_double), ("transitions", C.c_double),
        ("hard_fit", C.c_double), ("room_weight", C.c_double), ("room_cap", C.c_uint32),
    ]


class _Config(C.Structure):
    """``Config`` in native/src/lib.rs."""
    _fields_ = [
        ("shapes", C.c_void_p), ("n_shapes", C.c_size_t),
        ("hard", C.c_void_p), ("n_hard", C.c_size_t),
        ("room", C.c_uint64), ("scoring", _Scoring),
    ]


def _load(path: Path) -> C.CDLL:
    try:
        lib = C.CDLL(str(path))
        lib.blockcoach_abi.restype = C.c_uint32
        version = lib.blockcoach_abi()
        if version != ABI:
            raise ValueError(f"expected ABI {ABI}, got {version}")
        play = lib.blockcoach_play_outs
    except (OSError, AttributeError, ValueError) as exc:
        raise ImportError(
            f"Cannot load Rust rollout engine {path}: {exc}. "
            "Run native/build.sh and restart, or reinstall a compatible build."
        ) from exc
    play.argtypes = [
        C.POINTER(_Config), C.c_void_p, C.c_size_t, C.c_void_p, C.c_size_t, C.c_size_t,
        C.c_size_t, C.c_void_p]
    play.restype = C.c_int32
    return lib


_LIB = _load(LIBRARY)


def _masks(pieces: list[Piece]) -> np.ndarray:
    # A ninth column would alias the first cell of the next row in a u64.
    for p in pieces:
        if not p.cells or any(not (0 <= r < 8 and 0 <= c < 8) for r, c in p.cells):
            raise ValueError("rollout pieces must be nonempty and fit an 8x8 board")
    return np.array([p.mask for p in pieces], dtype=np.uint64)


def play_outs(boards: list[int], dealer: Dealer, seeds: list[int], horizon: int,
              threads: int) -> np.ndarray:
    """Simulate every board (rows) and seed (columns): (trays, points)."""
    shapes, hard = _masks(dealer.shapes), _masks(FAMILIES["V5"] if dealer.new_wood_block else HARD_SHAPES)
    w = heuristic.WEIGHTS
    scoring = _Scoring(
        (C.c_int32 * 17)(*LINE_POINTS), POINTS_PER_CELL, search.POINTS_WEIGHT,
        w["empty"], w["isolated"], w["transitions"], w["hard_fit"], 0.0 if dealer.new_wood_block else w["o3_room"], heuristic.O3_CAP)
    cfg = _Config(shapes.ctypes.data, len(shapes), hard.ctypes.data, len(hard),
                  Piece.from_ascii("###\n###\n###").mask, scoring)
    # Deal once per seed so every board sees the same sequence.
    trays = np.empty((len(seeds), horizon, TRAY), dtype=np.uint32)
    for i, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        for t in range(horizon):
            trays[i, t] = dealer.deal_indices(rng, TRAY)
    b = np.array(boards, dtype=np.uint64)
    out = np.zeros((len(b), len(seeds), 2), dtype=np.int32)
    if out.size == 0:
        return out
    with _LOCK:
        failed = _LIB.blockcoach_play_outs(
            C.byref(cfg), b.ctypes.data, len(b), trays.ctypes.data, len(seeds), horizon,
            max(1, min(threads, len(b) * len(seeds))), out.ctypes.data)
    if failed:
        raise RuntimeError("the compiled simulation failed")
    return out
