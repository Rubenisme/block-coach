"""Read the score display above the board.

The score is drawn in one fixed bold font, light on a dark wooden plate,
at a fixed place relative to the board. Each digit is cut out as a
connected component, scaled to a small grid and matched against stored
templates (``digits.npz``, built from labelled frames by
``build_templates``). No OCR library is needed.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .grid import Geometry

GLYPH_W, GLYPH_H = 12, 18
MAX_DIST = 0.22          # mean absolute difference; above this a glyph is "unknown"
TEMPLATES = Path(__file__).with_name("digits.npz")

# The plate, in cells relative to the board's top-left corner.
_X0, _X1 = 1.5, 6.5
_Y0, _Y1 = -3.0, -1.95


def score_region(img: np.ndarray, g: Geometry) -> np.ndarray | None:
    x0, x1 = int(g.x0 + _X0 * g.cell), int(g.x0 + _X1 * g.cell)
    y0, y1 = int(g.y0 + _Y0 * g.ch), int(g.y0 + _Y1 * g.ch)
    if y0 < 0 or x0 < 0 or y1 > img.shape[0] or x1 > img.shape[1]:
        return None
    return img[y0:y1, x0:x1]


def glyphs(region: np.ndarray) -> list[tuple[np.ndarray, float]]:
    """The digit shapes left to right, as (normalised glyph, height/width)."""
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    ink = ((hsv[..., 2] > 170) & (hsv[..., 1] < 110)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    h = region.shape[0]
    parts = []
    for k in range(1, n):
        x, y, w, hh, area = stats[k]
        # digits are tall and fill much of the plate's height
        if hh < 0.4 * h or area < 15 or w > hh * 1.2:
            continue
        g = (lab[y:y + hh, x:x + w] == k).astype(np.float32)
        parts.append((x, cv2.resize(g, (GLYPH_W, GLYPH_H), interpolation=cv2.INTER_AREA), hh / w))
    parts.sort(key=lambda p: p[0])
    return [(g, r) for _, g, r in parts]


@lru_cache(maxsize=1)
def _templates() -> tuple[np.ndarray, np.ndarray] | None:
    if not TEMPLATES.exists():
        return None
    d = np.load(TEMPLATES)
    return d["glyphs"], d["ratios"]


def read_score(img: np.ndarray, g: Geometry) -> int | None:
    """The score shown on screen, or None if any digit cannot be read."""
    t = _templates()
    region = score_region(img, g)
    if t is None or region is None:
        return None
    tg, tr = t
    found = glyphs(region)
    if not 1 <= len(found) <= 7:
        return None
    digits = []
    for gl, ratio in found:
        dist = np.abs(tg - gl[None]).mean(axis=(1, 2)) + 0.05 * np.abs(np.log(tr / ratio))
        k = int(np.argmin(dist))
        if dist[k] > MAX_DIST:
            return None
        digits.append(str(k))
    return int("".join(digits))


def build_templates(samples: list[tuple[np.ndarray, Geometry, int]], out: Path = TEMPLATES) -> None:
    """Average the glyphs of labelled frames (image, geometry, score shown) into templates."""
    acc: dict[int, list] = {d: [] for d in range(10)}
    for img, g, value in samples:
        region = score_region(img, g)
        found = glyphs(region) if region is not None else []
        text = str(value)
        if len(found) != len(text):
            raise ValueError(f"expected {len(text)} digits for {value}, found {len(found)}")
        for (gl, ratio), ch in zip(found, text):
            acc[int(ch)].append((gl, ratio))
    missing = [d for d, v in acc.items() if not v]
    if missing:
        raise ValueError(f"no samples for digits {missing}")
    glyph_arr = np.stack([np.mean([g for g, _ in acc[d]], axis=0) for d in range(10)])
    ratio_arr = np.array([np.mean([r for _, r in acc[d]]) for d in range(10)])
    np.savez_compressed(out, glyphs=glyph_arr.astype(np.float32), ratios=ratio_arr.astype(np.float32))
    _templates.cache_clear()
