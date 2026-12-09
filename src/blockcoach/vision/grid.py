"""Locate the 8x8 board and the tray in a screenshot or video frame.

The board is found from its dark grid lines: long thin dark structures are
kept with a morphological opening, and nine evenly spaced lines are fitted
in each direction. Cells are square, so the vertical fit fixes the cell size
for the horizontal one. A final check that the cells look like board cells
(dark-brown empty or bright filled) rejects fits shifted by a row.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

# Tray geometry relative to the board, measured on this game's layout.
TRAY_TOP = 0.35      # cells below the board's bottom edge
TRAY_BOTTOM = 2.45
TRAY_SLOT_CENTERS = (1 / 6, 1 / 2, 5 / 6)  # fraction of the board width
TRAY_SLOT_HALF = 0.125                       # half slot width, fraction of board width
TRAY_BLOCK = 0.407                           # tray block size in board cells


@dataclass
class Geometry:
    x0: float
    y0: float
    cell: float
    width: int
    height: int
    cell_h: float = 0.0   # cell height when the grid is not quite square (0: same as cell)

    @property
    def ch(self) -> float:
        return self.cell_h or self.cell

    def cell_center(self, r: int, c: int) -> tuple[float, float]:
        return self.x0 + (c + 0.5) * self.cell, self.y0 + (r + 0.5) * self.ch

    @property
    def board_rect(self) -> tuple[int, int, int, int]:
        return int(self.x0), int(self.y0), int(round(8 * self.cell)), int(round(8 * self.ch))

    def slot_rect(self, i: int) -> tuple[int, int, int, int]:
        bw = 8 * self.cell
        cx = self.x0 + TRAY_SLOT_CENTERS[i] * bw
        half = TRAY_SLOT_HALF * bw
        top = self.y0 + 8 * self.ch + TRAY_TOP * self.ch
        bot = self.y0 + 8 * self.ch + TRAY_BOTTOM * self.ch
        x1, x2 = max(0, int(cx - half)), min(self.width, int(cx + half))
        y1, y2 = max(0, int(top)), min(self.height, int(bot))
        return x1, y1, x2 - x1, y2 - y1

    @property
    def tray_block(self) -> float:
        return TRAY_BLOCK * self.cell

    def to_json(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_json(d: dict) -> "Geometry":
        return Geometry(**d)


def _fit_lines(profile: np.ndarray, dmin: float, dmax: float, n: int = 9, top: int = 5):
    """Return up to ``top`` (score, offset, spacing) fits, best first."""
    p = np.maximum.reduce([np.roll(profile, k) for k in (-1, 0, 1)]).astype(np.float64)
    fits = []
    for d in np.arange(dmin, dmax, 0.1):
        a = np.arange(0, len(p) - (n - 1) * d - 1)
        if len(a) == 0:
            continue
        idx = np.rint(a[:, None] + np.arange(n) * d).astype(int)
        sc = p[idx].sum(1)
        k = int(sc.argmax())
        fits.append((float(sc[k]), float(a[k]), float(d)))
    fits.sort(reverse=True)
    return fits[:top]


def _line_masks(img: np.ndarray):
    h, w = img.shape[:2]
    v = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2]
    dark = (v < 40).astype(np.uint8)
    length = max(10, int(w * 0.25))
    vert = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, length)))
    hor = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1)))
    return vert, hor


def cell_likeness(img: np.ndarray, g: Geometry) -> int:
    """How many of the 64 cells look like an empty or filled board cell."""
    from .cells import classify_cells
    states = classify_cells(img, g)[0]
    return int((states >= 0).sum())


def detect_geometry(img: np.ndarray) -> Geometry | None:
    h, w = img.shape[:2]
    vert, hor = _line_masks(img)
    xfits = _fit_lines(vert.sum(0), w / 14, w / 8, top=1)
    if not xfits:
        return None
    _, x0, d = xfits[0]
    # restrict horizontal profile to the board's columns
    xs, xe = int(max(0, x0)), int(min(w, x0 + 8 * d))
    yfits = _fit_lines(hor[:, xs:xe].sum(1), d * 0.98, d * 1.02, top=3)
    if not yfits:
        return None
    best, best_score = None, -1
    seen = set()
    for _, y0, dy in yfits:
        for k in (0, -1, 1):
            yy = y0 + k * dy
            if yy < 0 or yy + 8 * dy > h or round(yy) in seen:
                continue
            seen.add(round(yy))
            g = Geometry(x0, yy, (d + dy) / 2, w, h)
            s = cell_likeness(img, g)
            if s > best_score:
                best, best_score = g, s
    if best is None or best_score < 48:
        return None
    return best


def detect_geometry_robust(frames: list[np.ndarray]) -> Geometry | None:
    """Median geometry over several frames (for videos)."""
    gs = [g for g in (detect_geometry(f) for f in frames) if g is not None]
    if not gs:
        return None
    x0 = float(np.median([g.x0 for g in gs]))
    y0 = float(np.median([g.y0 for g in gs]))
    cell = float(np.median([g.cell for g in gs]))
    return Geometry(x0, y0, cell, gs[0].width, gs[0].height)
