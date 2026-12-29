"""Simulated piece dealer.

The real game's dealing rules are unknown. The default model deals three
shapes independently from the catalogue. ``fit`` re-weights shapes from
pieces observed in recordings (with add-one smoothing), so the model can be
improved as more recordings are analysed. Everything built on it is a
*simulator estimate*.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from .board import Piece
from .pieces import CATALOGUE


class Dealer:
    def __init__(self, shapes: list[Piece] | None = None, weights: list[float] | None = None):
        self.shapes = list(shapes or CATALOGUE)
        w = np.array(weights if weights is not None else [1.0] * len(self.shapes), dtype=np.float64)
        self.p = w / w.sum()

    def deal(self, rng: np.random.Generator, n: int = 3) -> list[Piece]:
        return [self.shapes[i] for i in self.deal_indices(rng, n)]

    def deal_indices(self, rng: np.random.Generator, n: int = 3) -> np.ndarray:
        return rng.choice(len(self.shapes), size=n, p=self.p)

    @staticmethod
    def fit(observed: list[Piece], prior: float = 1.0) -> "Dealer":
        counts = Counter(observed)
        shapes = list(CATALOGUE) + [s for s in counts if s not in CATALOGUE]
        return Dealer(shapes, [prior + counts.get(s, 0) for s in shapes])

    def to_json(self) -> dict:
        return {"shapes": [s.key() for s in self.shapes], "p": self.p.round(5).tolist()}

    @staticmethod
    def load(path: str | Path) -> "Dealer":
        d = json.loads(Path(path).read_text())
        shapes = [Piece.from_ascii(k.replace("/", "\n")) for k in d["shapes"]]
        return Dealer(shapes, d["p"])

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_json()))
