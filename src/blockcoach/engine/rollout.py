"""Monte Carlo survival estimates under the coach policy.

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
"""
from __future__ import annotations

import math
import multiprocessing as mp
import os
import threading
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from .dealer import Dealer
from .search import search_tray

DEFAULT_HORIZON = 5

# Server knobs: BLOCKCOACH_WORKERS caps the simulation processes (default: all
# cores); BLOCKCOACH_POOL_IDLE shuts the pool down after that many idle
# seconds so its memory is returned (default 0: keep it warm).
WORKERS = max(1, int(os.environ.get("BLOCKCOACH_WORKERS", 0)) or os.cpu_count() or 1)
POOL_IDLE = float(os.environ.get("BLOCKCOACH_POOL_IDLE", 0))


def play_out(board: int, dealer: Dealer, seed: int, horizon: int = DEFAULT_HORIZON) -> tuple[int, int]:
    """Play ``horizon`` fresh trays from ``board``. Returns (trays completed, points)."""
    rng = np.random.default_rng(seed)
    points = 0
    for t in range(horizon):
        tray = dealer.deal(rng)
        res = search_tray(board, tray, group_first=False)
        if not res.complete_possible:
            return t, points + res.best.points
        board = res.best.final_board
        points += res.best.points
    return horizon, points


_POOL: ProcessPoolExecutor | None = None
_POOL_LOCK = threading.Lock()
_IDLE_TIMER: threading.Timer | None = None
_IN_USE = 0


class _pool:
    """Use the shared worker pool: ``with _pool() as pool: ...``.

    The pool starts on first use. With POOL_IDLE set, it shuts down once it
    has not been used for that long.
    """

    def __enter__(self) -> ProcessPoolExecutor:
        global _POOL, _IN_USE
        with _POOL_LOCK:
            if _IDLE_TIMER is not None:
                _IDLE_TIMER.cancel()
            if _POOL is None:
                # forkserver: the caller may have threads (PyAV, the web server), so plain fork is unsafe
                _POOL = ProcessPoolExecutor(WORKERS, mp_context=mp.get_context("forkserver"))
            _IN_USE += 1
            return _POOL

    def __exit__(self, *exc) -> None:
        global _IN_USE, _IDLE_TIMER
        with _POOL_LOCK:
            _IN_USE -= 1
            if POOL_IDLE > 0 and _IN_USE == 0:
                _IDLE_TIMER = threading.Timer(POOL_IDLE, shutdown_pool)
                _IDLE_TIMER.daemon = True
                _IDLE_TIMER.start()


def shutdown_pool() -> None:
    global _POOL
    with _POOL_LOCK:
        if _POOL is not None and _IN_USE == 0:
            _POOL.shutdown(wait=True)
            _POOL = None


def _worker(args):
    boards, dealer, seeds, horizon = args
    return [[play_out(b, dealer, s, horizon) for s in seeds] for b in boards]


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
    workers = workers or WORKERS

    def run(seeds: list[int]) -> list[list[tuple[int, int]]]:
        """Results per board. Boards are split over the workers too, so few seeds still use them all."""
        if workers == 1:
            return _worker((boards, dealer, seeds, horizon))
        n = min(len(seeds), workers)
        jobs = [(bi, seeds[i::n]) for bi in range(len(boards)) for i in range(n)]
        results: list[list[tuple[int, int]]] = [[] for _ in boards]
        with _pool() as pool:
            parts = pool.map(_worker, [([boards[bi]], dealer, c, horizon) for bi, c in jobs])
            for (bi, _), part in zip(jobs, parts):
                results[bi] += part[0]
        return results

    if 0 < quick < samples:
        results = run(seeds[:quick])
        if any(t < horizon for res in results for t, _ in res):
            results = [a + b for a, b in zip(results, run(seeds[quick:]))]
    else:
        results = run(seeds)
    out = []
    for res in results:
        n = len(res)
        k = sum(1 for t, _ in res if t == horizon)
        lo, hi = wilson(k, n)
        out.append(Estimate(n, k / n if n else 0.0, lo, hi,
                            float(np.mean([t for t, _ in res])) if n else 0.0,
                            float(np.mean([p for _, p in res])) if n else 0.0))
    return out


def rollout_matrix(boards: list[int], dealer: Dealer | None = None, samples: int = 96,
                   horizon: int = DEFAULT_HORIZON, seed: int = 0) -> np.ndarray:
    """Trays survived for every board (rows) on every shared future (columns)."""
    dealer = dealer or Dealer()
    seeds = [seed * 100003 + k for k in range(samples)]
    workers = min(len(seeds), WORKERS)
    chunks = [c for c in (seeds[i::workers] for i in range(workers)) if c]
    with _pool() as pool:
        parts = list(pool.map(_worker, [(list(boards), dealer, c, horizon) for c in chunks]))
    # undo the round-robin split so column k is seed k for every board
    out = np.zeros((len(boards), samples))
    for w, part in enumerate(parts):
        for bi in range(len(boards)):
            out[bi, w::workers] = [t for t, _ in part[bi]]
    return out


def paired_difference(boards: tuple[int, int], dealer: Dealer | None = None, samples: int = 128,
                      horizon: int = DEFAULT_HORIZON, seed: int = 0) -> dict:
    """Compare two boards on the same futures. Positive = first board better."""
    dealer = dealer or Dealer()
    seeds = [seed * 100003 + k for k in range(samples)]
    workers = min(len(seeds), WORKERS)
    chunks = [seeds[i::workers] for i in range(workers)]
    with _pool() as pool:
        parts = list(pool.map(_worker, [(list(boards), dealer, c, horizon) for c in chunks if c]))
    a = np.array([t for part in parts for t, _ in part[0]], dtype=float)
    b = np.array([t for part in parts for t, _ in part[1]], dtype=float)
    d = a - b
    se = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else float("inf")
    return {"samples": len(d), "mean_trays_diff": float(d.mean()), "se": float(se),
            "survive_a": float((a == horizon).mean()), "survive_b": float((b == horizon).mean())}
