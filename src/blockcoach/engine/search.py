"""Exhaustive search over the visible tray.

Every order of the remaining pieces and every legal placement is tried.
States are expanded level by level with numpy, de-duplicating identical
boards. The result is exact with respect to "can the whole tray be placed";
the ranking of complete lines uses the heuristic in ``heuristic.py``.
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field, replace

import numpy as np

from . import heuristic
from .board import LINE_MASKS, LINE_POINTS, POINTS_PER_CELL, Piece, apply_move, placement_arrays

U = np.uint64
_LINES = np.array(LINE_MASKS, dtype=U)
_LINE_PTS = np.array(LINE_POINTS, dtype=np.int32)

# Weight of game points relative to the heuristic when ranking complete lines.
POINTS_WEIGHT = 0.05


@dataclass
class Step:
    slot: int
    piece: Piece
    anchor: tuple[int, int]
    board_before: int
    board_after: int
    placed: int
    cleared_rows: tuple
    cleared_cols: tuple
    points: int

    def to_json(self) -> dict:
        from .board import board_to_grid, mask_cells
        return {
            "slot": self.slot,
            "piece": self.piece.to_ascii().split("\n"),
            "anchor": list(self.anchor),
            "board_before": board_to_grid(self.board_before),
            "board_after": board_to_grid(self.board_after),
            "placed": [list(x) for x in mask_cells(self.placed)],
            "cleared_rows": list(self.cleared_rows),
            "cleared_cols": list(self.cleared_cols),
            "points": self.points,
        }


@dataclass
class Line:
    steps: list[Step]
    final_board: int
    placed_count: int
    value: float        # heuristic of final board + POINTS_WEIGHT * points
    points: int

    def first(self) -> tuple[int, tuple[int, int]] | None:
        return (self.steps[0].slot, self.steps[0].anchor) if self.steps else None

    def to_json(self) -> dict:
        return {
            "steps": [s.to_json() for s in self.steps],
            "placed_count": self.placed_count,
            "value": round(self.value, 2),
            "points": self.points,
        }


@dataclass
class TrayResult:
    board: int
    slots: list[Piece | None]
    n_pieces: int
    best: Line | None
    by_first: dict = field(default_factory=dict)  # (slot, anchor) -> Line
    top_ends: list = field(default_factory=list)  # strongest complete lines, distinct end boards
    complete_possible: bool = False
    exhaustive: bool = True
    nodes: int = 0
    seconds: float = 0.0

    def first_move_summary(self, slot: int, anchor: tuple[int, int]) -> Line | None:
        return self.by_first.get((slot, tuple(anchor)))


def _expand(boards: np.ndarray, piece: Piece):
    anchors, masks = placement_arrays(piece)
    if len(boards) == 0 or len(masks) == 0:
        return (np.empty(0, np.int64),) * 2 + (np.empty(0, U), np.empty(0, np.int32))
    fits = (boards[:, None] & masks[None, :]) == 0
    si, pj = np.nonzero(fits)
    nb = boards[si] | masks[pj]
    full = (nb[:, None] & _LINES[None, :]) == _LINES[None, :]
    nlines = full.sum(axis=1).astype(np.int32)
    if nlines.any():
        clear = np.bitwise_or.reduce(np.where(full, _LINES[None, :], U(0)), axis=1)
        nb = nb & ~clear
    return si, pj, nb, nlines


def _orders(slots: list[Piece | None]) -> list[tuple[int, ...]]:
    active = [i for i, p in enumerate(slots) if p is not None]
    seen, out = set(), []
    for perm in itertools.permutations(active):
        key = tuple(slots[i] for i in perm)
        if key not in seen:
            seen.add(key)
            out.append(perm)
    return out


def _dedupe(group: np.ndarray, boards: np.ndarray) -> np.ndarray:
    """Indices of the first occurrence of each (group, board) pair."""
    if len(boards) == 0:
        return np.empty(0, np.int64)
    order = np.lexsort((boards, group))
    g, b = group[order], boards[order]
    keep = np.ones(len(order), bool)
    keep[1:] = (g[1:] != g[:-1]) | (b[1:] != b[:-1])
    return np.sort(order[keep])


def _swap_slots(line: Line, a: int, b: int) -> Line:
    swap = {a: b, b: a}
    return replace(line, steps=[replace(st, slot=swap.get(st.slot, st.slot)) for st in line.steps])


def _alias_identical_slots(res: TrayResult) -> None:
    """Give every copy of a repeated piece its own first-move entries.

    ``_orders`` searches identical pieces only once, under the lowest slot.
    A player who drags a later copy makes the same move, so the later slot
    gets the same lines with the two slot labels swapped.
    """
    slots = res.slots
    for s, p in enumerate(slots):
        if p is None:
            continue
        canon = next(k for k, q in enumerate(slots) if q is not None and q == p)
        if canon == s:
            continue
        for (fs, anchor), line in list(res.by_first.items()):
            if fs == canon and (s, anchor) not in res.by_first:
                res.by_first[(s, anchor)] = _swap_slots(line, canon, s)


def search_tray(board: int, slots: list[Piece | None], group_first: bool = True,
                time_limit: float | None = None, keep_ends: int = 0,
                *, new_wood_block: bool = False) -> TrayResult:
    """Search all ways to place the pieces in ``slots`` (None = empty slot).

    group_first: also keep the best line for every distinct first move
    (needed for reviews; the rollout policy turns it off for speed).
    keep_ends: also keep up to this many complete lines with distinct end
    boards, best heuristic value first (to compare them by simulation).
    """
    t0 = time.perf_counter()
    n = sum(p is not None for p in slots)
    res = TrayResult(board=board, slots=list(slots), n_pieces=n, best=None)
    if n == 0:
        res.best = Line([], board, 0, heuristic.evaluate_one(board, new_wood_block=new_wood_block), 0)
        res.complete_possible = True
        return res

    # candidate leaves collected over all orders: (placed, value, path-info)
    leaves = []  # list of dicts with arrays
    nodes = 0
    for order in _orders(slots):
        boards = np.array([board], dtype=U)
        first = np.zeros(1, np.int32)          # first-move id per state
        pts = np.zeros(1, np.int32)
        levels = []  # per level: (parent idx, placement idx)
        for depth, slot in enumerate(order):
            piece = slots[slot]
            si, pj, nb, nl = _expand(boards, piece)
            nodes += len(nb)
            # states with no continuation are dead ends at this depth
            has_child = np.zeros(len(boards), bool)
            has_child[si] = True
            dead = np.nonzero(~has_child)[0]
            if depth > 0 and len(dead):
                leaves.append(dict(order=order, levels=list(levels), idx=dead,
                                   boards=boards[dead], first=first[dead],
                                   pts=pts[dead], placed=depth))
            if depth == 0:
                fid = (slot * 64 + pj).astype(np.int32)
            else:
                fid = first[si]
            npts = pts[si] + POINTS_PER_CELL * piece.size + _LINE_PTS[nl]
            grp = fid if group_first else np.zeros(len(nb), np.int32)
            keep = _dedupe(grp, nb)
            levels.append((si[keep], pj[keep]))
            boards, first, pts = nb[keep], fid[keep], npts[keep]
            if time_limit is not None and time.perf_counter() - t0 > time_limit:
                res.exhaustive = False
                break
            if len(boards) == 0:
                break
        if len(boards) and len(levels) == len(order):
            leaves.append(dict(order=order, levels=list(levels), idx=np.arange(len(boards)),
                               boards=boards, first=first, pts=pts, placed=len(order)))
        if not res.exhaustive:
            break

    res.nodes = nodes
    if not leaves:
        res.best = Line([], board, 0, heuristic.evaluate_one(board, new_wood_block=new_wood_block), 0)
        res.seconds = time.perf_counter() - t0
        return res

    # score all leaves
    for lf in leaves:
        lf["value"] = heuristic.evaluate(lf["boards"], new_wood_block=new_wood_block) + POINTS_WEIGHT * lf["pts"]

    def rank_key(lf, i):
        return (lf["placed"], lf["value"][i])

    def build(lf, i) -> Line:
        # walk parents back to the root
        idx = lf["idx"][i]
        chain = []
        for si, pj in reversed(lf["levels"][: lf["placed"]]):
            chain.append(pj[idx])
            idx = si[idx]
        chain.reverse()
        steps, cur, total = [], board, 0
        for slot, pidx in zip(lf["order"], chain):
            piece = slots[slot]
            anchor = tuple(int(x) for x in placement_arrays(piece)[0][pidx])
            mr = apply_move(cur, piece, anchor)
            steps.append(Step(slot, piece, anchor, cur, mr.board, mr.placed,
                              mr.cleared_rows, mr.cleared_cols, mr.points))
            total += mr.points
            cur = mr.board
        return Line(steps, cur, lf["placed"], float(lf["value"][i]), total)

    best_lf, best_i, best_key = None, None, None
    group_best: dict[int, tuple] = {}
    for lf in leaves:
        if len(lf["value"]) == 0:
            continue
        # overall best within this leaf set
        top = int(np.argmax(lf["value"]))
        k = rank_key(lf, top)
        if best_key is None or k > best_key:
            best_lf, best_i, best_key = lf, top, k
        if group_first:
            # best per first-move id
            order = np.lexsort((-lf["value"], lf["first"]))
            f = lf["first"][order]
            heads = order[np.r_[True, f[1:] != f[:-1]]]
            for i in heads:
                fid = int(lf["first"][i])
                kk = rank_key(lf, i)
                if fid not in group_best or kk > group_best[fid][0]:
                    group_best[fid] = (kk, lf, int(i))

    res.best = build(best_lf, best_i)
    res.complete_possible = res.best.placed_count == n
    for fid, (_, lf, i) in group_best.items():
        line = build(lf, i)
        res.by_first[line.first()] = line
    if group_first:
        _alias_identical_slots(res)
    if keep_ends and res.complete_possible:
        cand = [(float(lf["value"][i]), int(lf["boards"][i]), k, i)
                for k, lf in enumerate(leaves) if lf["placed"] == n
                for i in np.argsort(-lf["value"])[: keep_ends * 4]]
        cand.sort(key=lambda x: -x[0])
        seen = set()
        for _, b, k, i in cand:
            if b not in seen:
                seen.add(b)
                res.top_ends.append(build(leaves[k], int(i)))
                if len(res.top_ends) == keep_ends:
                    break
    res.seconds = time.perf_counter() - t0
    return res
