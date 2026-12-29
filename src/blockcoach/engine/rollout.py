"""Monte Carlo survival estimates under the heuristic policy.

The simulated player follows the *heuristic policy*: it places each tray
with the exhaustive tray search and picks the line whose end board scores
best on the heuristic. This is not the live coach, which also ranks its top
candidates with rollouts; running that inside every rollout would nest
simulations and be far too slow. Survival figures are therefore for the
heuristic policy; how they compare with following the live coach has not
been measured. The player
only sees the current tray; the next tray is dealt after it is used up.

Candidates are compared with common random numbers: rollout k of every
candidate uses the same seed, so the same future trays.

Python deals the shared futures and aggregates the results. Rust searches
each simulated tray and plays the games.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

from . import native
from .dealer import Dealer

DEFAULT_HORIZON = 5
WORKERS = max(1, int(os.environ.get("BLOCKCOACH_WORKERS", 0)) or os.cpu_count() or 1)


def simulate(boards: list[int], dealer: Dealer, seeds: list[int], horizon: int,
             workers: int | None = None) -> np.ndarray:
    """Return (trays completed, points) per board and seed, in input order."""
    return native.play_outs(boards, dealer, seeds, horizon, workers or WORKERS)


@dataclass
class Estimate:
    samples: int
    survive: float          # share of rollouts that completed all trays
    low: float              # 95% Wilson interval
    high: float
    mean_trays: float
    mean_points: float

    def to_json(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - r) / d), min(1.0, (c + r) / d)


def estimate_boards(boards: list[int], dealer: Dealer | None = None, samples: int = 64,
                    horizon: int = DEFAULT_HORIZON, seed: int = 0, workers: int | None = None,
                    quick: int = 0) -> list[Estimate]:
    """Survival estimates for several end-of-tray boards, with shared seeds.

    quick: stop after this many samples if every board survived all of them.
    Otherwise the rest are run too, giving the same estimates as without it.
    """
    dealer = dealer or Dealer()
    seeds = [seed * 100003 + k for k in range(samples)]
    first = quick if 0 < quick < samples else samples
    results = simulate(boards, dealer, seeds[:first], horizon, workers)
    if first < samples and (results[..., 0] < horizon).any():
        rest = simulate(boards, dealer, seeds[first:], horizon, workers)
        results = np.concatenate([results, rest], axis=1)
    out = []
    for trays, points in results.transpose(0, 2, 1):
        n = len(trays)
        k = int((trays == horizon).sum())
        lo, hi = wilson(k, n)
        out.append(Estimate(n, k / n if n else 0.0, lo, hi,
                            float(trays.mean()) if n else 0.0,
                            float(points.mean()) if n else 0.0))
    return out


def rollout_matrix(boards: list[int], dealer: Dealer | None = None, samples: int = 96,
                   horizon: int = DEFAULT_HORIZON, seed: int = 0) -> np.ndarray:
    """Trays survived for every board (rows) on every shared future (columns)."""
    dealer = dealer or Dealer()
    seeds = [seed * 100003 + k for k in range(samples)]
    return simulate(boards, dealer, seeds, horizon)[..., 0].astype(float)


def paired_difference(boards: tuple[int, int], dealer: Dealer | None = None, samples: int = 128,
                      horizon: int = DEFAULT_HORIZON, seed: int = 0) -> dict:
    """Compare two boards on the same futures. Positive = first board better."""
    dealer = dealer or Dealer()
    seeds = [seed * 100003 + k for k in range(samples)]
    a, b = simulate(list(boards), dealer, seeds, horizon)[..., 0].astype(float)
    d = a - b
    se = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else float("inf")
    return {"samples": len(d), "mean_trays_diff": float(d.mean()), "se": float(se),
            "survive_a": float((a == horizon).mean()), "survive_b": float((b == horizon).mean())}
