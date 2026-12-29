"""Hand-made board evaluation, vectorised over numpy uint64 arrays.

Higher is better. The value only ranks boards after the visible tray has
been placed; it is not a probability.
"""
from __future__ import annotations

import numpy as np

from .board import COL_MASKS, Piece
from .pieces import FAMILIES, HARD_SHAPES

U = np.uint64
NOT_COL0 = U(~COL_MASKS[0] & ((1 << 64) - 1))
NOT_COL7 = U(~COL_MASKS[7] & ((1 << 64) - 1))
LOW56 = U((1 << 56) - 1)
ALL = U((1 << 64) - 1)

WEIGHTS = {
    "empty": 1.0,          # per empty cell
    "isolated": -6.0,      # empty cell with no empty neighbour
    "transitions": -0.8,   # filled/empty boundaries between neighbouring cells
    "hard_fit": 4.0,       # per hard shape that still fits somewhere
    "o3_room": 1.0,        # per 3x3 placement, capped
}
O3_CAP = 4

def _fit_spec(piece: Piece) -> tuple[list[int], int]:
    """Shifts of the piece's cells and the mask of valid anchors."""
    shifts = [8 * r + c for r, c in sorted(piece.cells)]
    anchors = 0
    for r in range(8 - piece.height + 1):
        for c in range(8 - piece.width + 1):
            anchors |= 1 << (8 * r + c)
    return shifts, anchors


_HARD = [_fit_spec(p) for p in HARD_SHAPES]
_WOOD_HARD = [_fit_spec(p) for p in FAMILIES["V5"]]
_O3 = _fit_spec(Piece.from_ascii("###\n###\n###"))


def fit_anchors(empty: np.ndarray, spec) -> np.ndarray:
    """Bitmask of anchors where the shape fits, for each board (given as empty cells)."""
    shifts, anchors = spec
    acc = np.full(empty.shape, U(anchors), dtype=U)
    for sh in shifts:
        acc &= empty >> U(sh)
    return acc


def _pc(x: np.ndarray) -> np.ndarray:
    return np.bitwise_count(x).astype(np.int32)


def features(boards: np.ndarray, *, new_wood_block=False) -> dict[str, np.ndarray]:
    b = np.asarray(boards, dtype=U)
    e = ~b
    nb_empty = (
        ((e >> U(1)) & NOT_COL7) | ((e << U(1)) & NOT_COL0) | (e << U(8)) | (e >> U(8))
    )
    isolated = e & ~nb_empty
    trans = _pc((b ^ (b >> U(1))) & NOT_COL7) + _pc((b ^ (b >> U(8))) & LOW56)
    hard = np.zeros(b.shape, dtype=np.int32)
    for spec in (_WOOD_HARD if new_wood_block else _HARD):
        hard += fit_anchors(e, spec) != 0
    o3 = np.zeros_like(hard) if new_wood_block else np.minimum(_pc(fit_anchors(e, _O3)), O3_CAP)
    return {
        "empty": 64 - _pc(b),
        "isolated": _pc(isolated),
        "transitions": trans,
        "hard_fit": hard,
        "o3_room": o3,
    }


def evaluate(boards, *, new_wood_block=False) -> np.ndarray:
    f = features(np.atleast_1d(np.asarray(boards, dtype=U)), new_wood_block=new_wood_block)
    total = np.zeros(next(iter(f.values())).shape, dtype=np.float64)
    for k, w in WEIGHTS.items():
        total += w * f[k]
    return total


def evaluate_one(board: int, *, new_wood_block=False) -> float:
    return float(evaluate(np.array([board], dtype=U), new_wood_block=new_wood_block)[0])
