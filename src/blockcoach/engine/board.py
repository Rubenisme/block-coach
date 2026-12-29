"""Rules of the 8x8 block-placement game.

This module is the reference for the rules. Everything else (reconstruction,
search, rollouts, UI replays) goes through it, except the Rust
simulation (native/), which repeats them and is tested against this.

Conventions
-----------
* A board is a 64-bit integer. Bit ``r * 8 + c`` is set when the cell at
  row ``r``, column ``c`` (0-based, from the top-left) is occupied.
* A piece has a fixed orientation (pieces never rotate). It is stored as a
  frozenset of ``(dr, dc)`` offsets normalised so the smallest row and column
  are 0.
* An anchor ``(r, c)`` is where the top-left corner of the piece's bounding
  box goes, even when that corner cell of the piece is empty.
* Rows/columns are shown to users 1-based; internally everything is 0-based.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable

import numpy as np

N = 8
FULL = (1 << 64) - 1
ROW_MASKS = tuple(0xFF << (8 * r) for r in range(N))
COL_MASKS = tuple(sum(1 << (8 * r + c) for r in range(N)) for c in range(N))
LINE_MASKS = ROW_MASKS + COL_MASKS  # 0..7 rows, 8..15 columns

# Scoring as measured from the on-screen score: +1 per placed cell, 20 for one
# line, 50 for two at once (LINE_POINTS below; 3+ lines not yet seen).
POINTS_PER_CELL = 1
POINTS_PER_LINE = 20
# Points for clearing n lines with one move. Measured from the on-screen
# score: 1 line = 20, 2 lines = 50. 3+ lines not seen yet; assumed to keep
# the same +10 per extra line.
LINE_POINTS = [0, 20, 50] + [20 * n + 10 * (n - 1) for n in range(3, 17)]


@dataclass(frozen=True)
class Piece:
    cells: frozenset  # of (dr, dc)

    @staticmethod
    def from_cells(cells: Iterable[tuple[int, int]]) -> "Piece":
        cells = list(cells)
        if not cells:
            raise ValueError("empty piece")
        r0 = min(r for r, _ in cells)
        c0 = min(c for _, c in cells)
        return Piece(frozenset((r - r0, c - c0) for r, c in cells))

    @staticmethod
    def from_ascii(text: str) -> "Piece":
        rows = [ln for ln in text.strip("\n").splitlines()]
        return Piece.from_cells(
            (r, c) for r, ln in enumerate(rows) for c, ch in enumerate(ln) if ch in "#X"
        )

    @property
    def height(self) -> int:
        return max(r for r, _ in self.cells) + 1

    @property
    def width(self) -> int:
        return max(c for _, c in self.cells) + 1

    @property
    def size(self) -> int:
        return len(self.cells)

    @property
    def mask(self) -> int:
        """Bitmask with the anchor at (0, 0)."""
        return sum(1 << (8 * r + c) for r, c in self.cells)

    def to_ascii(self) -> str:
        return "\n".join(
            "".join("#" if (r, c) in self.cells else "." for c in range(self.width))
            for r in range(self.height)
        )

    def key(self) -> str:
        return self.to_ascii().replace("\n", "/")

    def __repr__(self) -> str:  # compact, e.g. Piece(###/.#.)
        return f"Piece({self.key()})"


@lru_cache(maxsize=None)
def placements(piece: Piece) -> tuple[tuple[tuple[int, int], int], ...]:
    """All in-bounds anchors and the piece's mask at each anchor."""
    out = []
    m = piece.mask
    for r in range(N - piece.height + 1):
        for c in range(N - piece.width + 1):
            out.append(((r, c), m << (8 * r + c)))
    return tuple(out)


@lru_cache(maxsize=None)
def placement_arrays(piece: Piece) -> tuple[np.ndarray, np.ndarray]:
    """(anchors int8[K,2], masks uint64[K]) for vectorised search."""
    pl = placements(piece)
    anchors = np.array([a for a, _ in pl], dtype=np.int8).reshape(-1, 2)
    masks = np.array([m for _, m in pl], dtype=np.uint64)
    return anchors, masks


def can_place(board: int, piece: Piece, anchor: tuple[int, int]) -> bool:
    r, c = anchor
    if r < 0 or c < 0 or r + piece.height > N or c + piece.width > N:
        return False
    return board & (piece.mask << (8 * r + c)) == 0


def legal_anchors(board: int, piece: Piece) -> list[tuple[int, int]]:
    return [a for a, m in placements(piece) if board & m == 0]


def has_move(board: int, piece: Piece) -> bool:
    return any(board & m == 0 for _, m in placements(piece))


@dataclass(frozen=True)
class MoveResult:
    placed: int          # mask of the cells the piece covered
    cleared_rows: tuple  # 0-based row indices
    cleared_cols: tuple  # 0-based column indices
    board: int           # board after clearing
    points: int

    @property
    def lines(self) -> int:
        return len(self.cleared_rows) + len(self.cleared_cols)

    @property
    def cleared_mask(self) -> int:
        m = 0
        for r in self.cleared_rows:
            m |= ROW_MASKS[r]
        for c in self.cleared_cols:
            m |= COL_MASKS[c]
        return m


def clear_lines(board: int) -> tuple[int, tuple, tuple]:
    rows = tuple(r for r in range(N) if board & ROW_MASKS[r] == ROW_MASKS[r])
    cols = tuple(c for c in range(N) if board & COL_MASKS[c] == COL_MASKS[c])
    out = board
    for r in rows:
        out &= ~ROW_MASKS[r]
    for c in cols:
        out &= ~COL_MASKS[c]
    return out & FULL, rows, cols


def move_points(cells: int, lines: int) -> int:
    return POINTS_PER_CELL * cells + LINE_POINTS[lines]


def apply_move(board: int, piece: Piece, anchor: tuple[int, int]) -> MoveResult:
    """Place ``piece`` with its bounding-box corner at ``anchor``.

    Rows and columns that become full are cleared simultaneously.
    Raises ValueError for an illegal move.
    """
    if not can_place(board, piece, anchor):
        raise ValueError(f"illegal move {piece} at {anchor}")
    r, c = anchor
    placed = piece.mask << (8 * r + c)
    new, rows, cols = clear_lines(board | placed)
    return MoveResult(placed, rows, cols, new, move_points(piece.size, len(rows) + len(cols)))


# --------------------------------------------------------------------------
# Conversions
# --------------------------------------------------------------------------

def board_from_ascii(text: str) -> int:
    rows = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if len(rows) != N or any(len(r) != N for r in rows):
        raise ValueError("board must be 8 lines of 8 characters")
    b = 0
    for r, ln in enumerate(rows):
        for c, ch in enumerate(ln):
            if ch in "#X":
                b |= 1 << (8 * r + c)
            elif ch not in ".-_ ":
                raise ValueError(f"bad char {ch!r}")
    return b


def board_to_ascii(board: int) -> str:
    return "\n".join(
        "".join("#" if board >> (8 * r + c) & 1 else "." for c in range(N)) for r in range(N)
    )


def board_from_grid(grid) -> int:
    """From an 8x8 nested list / array of truthy values."""
    b = 0
    for r in range(N):
        for c in range(N):
            if grid[r][c]:
                b |= 1 << (8 * r + c)
    return b


def board_to_grid(board: int) -> list[list[int]]:
    return [[(board >> (8 * r + c)) & 1 for c in range(N)] for r in range(N)]


def mask_cells(mask: int) -> list[tuple[int, int]]:
    return [(i // 8, i % 8) for i in range(64) if mask >> i & 1]


def popcount(x: int) -> int:
    return bin(x).count("1")
