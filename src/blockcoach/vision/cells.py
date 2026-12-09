"""Classify board cells and tray pieces.

The theme is fixed: empty cells are dark brown (low brightness, high
saturation), filled cells are bright gems. Tray pieces are drawn at a
fixed smaller scale; unplayable pieces are drawn grey.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..engine.board import Piece, board_from_grid
from .score import read_score
from .grid import Geometry

EMPTY_MAX_V = 100
FILLED_MIN_V = 180
EMPTY_MIN_S = 150


def classify_cells(img: np.ndarray, g: Geometry):
    """Return (states int8[8,8]: 1 filled, 0 empty, -1 unsure;
    medians float[8,8,3] HSV; suspect bool[8,8]: filled cell that covers grid lines)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h = max(2, int(g.cell * 0.25))
    states = np.full((8, 8), -1, np.int8)
    med = np.zeros((8, 8, 3), np.float32)
    H, W = img.shape[:2]
    for r in range(8):
        for c in range(8):
            cx, cy = g.cell_center(r, c)
            cx, cy = int(cx), int(cy)
            if cy - h < 0 or cx - h < 0 or cy + h > H or cx + h > W:
                continue
            patch = hsv[cy - h:cy + h, cx - h:cx + h].reshape(-1, 3)
            m = np.median(patch, axis=0)
            med[r, c] = m
            v, s = m[2], m[1]
            spread = np.percentile(patch[:, 2], 90) - np.percentile(patch[:, 2], 10)
            if v >= FILLED_MIN_V and spread < 90:
                states[r, c] = 1
            elif v <= EMPTY_MAX_V and s >= EMPTY_MIN_S and spread < 40:
                states[r, c] = 0
    # A placed gem leaves the dark grid line around it visible. A piece that is
    # being dragged is drawn on top of the grid and covers some of those lines.
    # Such cells are kept as filled but reported as suspect.
    vch = hsv[:, :, 2]
    suspect = np.zeros((8, 8), bool)
    for r, c in zip(*np.nonzero(states == 1)):
        suspect[r, c] = _edge_brightness(vch, g, r, c) > EDGE_MAX_V
    return states, med, suspect


EDGE_MAX_V = 100


def _edge_brightness(v: np.ndarray, g: Geometry, r: int, c: int) -> float:
    """Brightest of the four grid-line segments around a cell (median along each)."""
    H, W = v.shape
    d, dh = g.cell, g.ch
    x0, y0 = g.x0 + c * d, g.y0 + r * dh
    k = max(1, int(round(d * 0.04)))
    ts = np.linspace(0.25, 0.75, 9)
    worst = 0.0
    for horizontal, a, b0 in ((True, y0, x0), (True, y0 + dh, x0), (False, x0, y0), (False, x0 + d, y0)):
        along = np.rint(b0 + (d if horizontal else dh) * ts).astype(int)
        across = int(round(a))
        if across - k < 0 or across + k >= (H if horizontal else W):
            continue
        if horizontal:
            if along.max() >= W:
                continue
            band = v[across - k:across + k + 1, along]
        else:
            if along.max() >= H:
                continue
            band = v[along, across - k:across + k + 1].T
        worst = max(worst, float(np.median(band.min(axis=0))))
    return worst


@dataclass
class SlotObs:
    state: str                 # "empty" | "active" | "disabled" | "unknown"
    piece: Piece | None = None
    confidence: float = 1.0

    def to_json(self) -> dict:
        return {
            "state": self.state,
            "piece": self.piece.to_ascii().split("\n") if self.piece else None,
        }


def _piece_from_mask(mask: np.ndarray, block: float) -> tuple[Piece | None, float]:
    """Turn a binary mask of piece pixels into a piece grid."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    # drop specks (particles, sparkles)
    keep = np.zeros_like(mask, dtype=bool)
    min_area = 0.25 * block * block
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep |= lab == i
    ys, xs = np.nonzero(keep)
    if len(xs) == 0:
        return None, 0.0
    x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    cols = max(1, int(round((x2 - x1) / block)))
    rows = max(1, int(round((y2 - y1) / block)))
    if cols > 5 or rows > 5:
        return None, 0.0
    bw, bh = (x2 - x1) / cols, (y2 - y1) / rows
    cells, conf = [], 1.0
    for r in range(rows):
        for c in range(cols):
            sub = keep[int(y1 + r * bh):int(y1 + (r + 1) * bh), int(x1 + c * bw):int(x1 + (c + 1) * bw)]
            frac = sub.mean() if sub.size else 0
            if frac > 0.5:
                cells.append((r, c))
            conf = min(conf, abs(frac - 0.5) * 2)
    # size consistency: block estimate should match
    ratio = ((x2 - x1) / cols) / block
    if not (0.75 < ratio < 1.3) or not cells:
        return None, 0.0
    return Piece.from_cells(cells), conf


def recognize_slot(img: np.ndarray, g: Geometry, i: int) -> SlotObs:
    x, y, w, h = g.slot_rect(i)
    if w <= 0 or h <= 0:
        return SlotObs("unknown", None, 0.0)
    hsv = cv2.cvtColor(img[y:y + h, x:x + w], cv2.COLOR_BGR2HSV)
    s, v = hsv[:, :, 1].astype(int), hsv[:, :, 2].astype(int)
    active = (s > 110) & (v > 150)
    grey = (s < 70) & (v > 70) & (v < 210)
    block = g.tray_block
    min_px = 0.4 * block * block
    if active.sum() >= min_px:
        p, conf = _piece_from_mask(active, block)
        return SlotObs("active", p, conf) if p else SlotObs("unknown", None, 0.0)
    if grey.sum() >= min_px:
        p, conf = _piece_from_mask(grey, block)
        return SlotObs("disabled", p, conf) if p else SlotObs("unknown", None, 0.0)
    return SlotObs("empty", None, 1.0)


@dataclass
class Observation:
    board: int | None              # None when any cell is unsure
    states: np.ndarray             # int8[8,8]
    slots: list[SlotObs]
    geometry: Geometry
    meta: dict = field(default_factory=dict)
    # Partial reading: cells read with confidence (not unsure, not under a
    # dragged piece) and which of those are filled. Bit r*8+c, as boards.
    known: int = 0
    filled: int = 0

    @property
    def unsure_cells(self) -> int:
        return int((self.states < 0).sum())

    @property
    def tray(self) -> list[Piece | None]:
        return [s.piece for s in self.slots]

    @property
    def tray_known(self) -> bool:
        return all(s.state != "unknown" for s in self.slots)

    @property
    def clean(self) -> bool:
        return self.board is not None and self.tray_known

    def key(self):
        return (self.board, tuple(s.piece for s in self.slots), tuple(s.state for s in self.slots))

    def to_json(self) -> dict:
        return {
            "board": self.states.tolist(),
            "slots": [s.to_json() for s in self.slots],
            "geometry": self.geometry.to_json(),
            "unsure_cells": self.unsure_cells,
        }


def recognize(img: np.ndarray, g: Geometry) -> Observation:
    states, _, suspect = classify_cells(img, g)
    board = board_from_grid(states == 1) if (states >= 0).all() else None
    slots = [recognize_slot(img, g, i) for i in range(3)]
    sure = (states >= 0) & ~suspect
    return Observation(board, states, slots, g, {"suspect": int(suspect.sum()),
                                                 "score": read_score(img, g)},
                       known=board_from_grid(sure), filled=board_from_grid(sure & (states == 1)))
