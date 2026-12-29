"""Next-move advice for a position (screenshot or end of a recording)."""
from __future__ import annotations

from ..engine.board import Piece, board_to_grid, has_move, legal_anchors
from ..engine.dealer import Dealer
from ..engine.rollout import DEFAULT_HORIZON, estimate_boards
from ..engine.search import search_tray

TOP_CANDIDATES = 4
# If every candidate survives this many simulated futures, the rest are skipped.
QUICK_SAMPLES = 8


def advise(board: int, tray: list[Piece | None], dealer: Dealer | None = None,
           samples: int = 48, horizon: int = DEFAULT_HORIZON, seed: int = 0) -> dict:
    pieces = [p for p in tray if p is not None]
    out: dict = {
        "board": board_to_grid(board),
        "tray": [p.to_ascii().split("\n") if p else None for p in tray],
        "horizon": horizon,
    }
    if not pieces:
        out.update(status="empty_tray", message="The tray is empty: wait for the next pieces.")
        return out
    dealer = dealer or Dealer()
    res = search_tray(board, tray, new_wood_block=dealer.new_wood_block)
    out["complete_possible"] = res.complete_possible
    out["search"] = {"nodes": res.nodes, "seconds": round(res.seconds, 3), "exhaustive": res.exhaustive}

    if not any(has_move(board, p) for p in pieces):
        out.update(status="no_move", message="No piece in the tray fits anywhere. The game is over.")
        return out

    if not res.complete_possible:
        out.update(
            status="tray_impossible",
            message=(f"No order places all {len(pieces)} pieces. The best line places "
                     f"{res.best.placed_count}; after that the game is over."),
            recommended=res.best.to_json(),
            limits=_blocked(res.best.final_board, tray, res.best),
        )
        return out

    # Rank the strongest distinct first moves by simulated survival.
    complete = [ln for ln in res.by_first.values() if ln.placed_count == len(pieces)]
    complete.sort(key=lambda ln: -ln.value)
    cands, seen_end = [], set()
    for ln in complete:
        if ln.final_board in seen_end:
            continue
        seen_end.add(ln.final_board)
        cands.append(ln)
        if len(cands) == TOP_CANDIDATES:
            break
    ests = estimate_boards([ln.final_board for ln in cands], dealer, samples=samples,
                           horizon=horizon, seed=seed, quick=QUICK_SAMPLES)
    ranked = sorted(zip(cands, ests), key=lambda ce: (-ce[1].mean_trays, -ce[0].value))
    best_line, best_est = ranked[0]
    out.update(
        status="ok",
        message="Place the pieces in this order.",
        recommended=best_line.to_json(),
        estimate=best_est.to_json(),
        stopped_early=best_est.samples < samples,
        alternatives=[{"line": ln.to_json(), "estimate": e.to_json()} for ln, e in ranked[1:]],
        policy="heuristic",
        estimate_note=(("Preliminary estimate. Every candidate survived the first "
                        f"{best_est.samples} simulations, so sampling stopped early. "
                        if best_est.samples < samples else "")
                       + f"Simulator estimate: after this tray, {best_est.samples} games with random "
                       f"future pieces are played by a simple fixed strategy (each tray, the "
                       f"placement that leaves the best-looking board, with no look-ahead "
                       f"simulation). This is the share that survives the next {horizon} trays. "
                       f"It is not how often you would survive by asking the coach at every tray; "
                       f"that has not been measured. The real game's piece odds are unknown."),
    )
    return out


def _blocked(board: int, tray: list[Piece | None], line) -> list[dict]:
    used = {st.slot for st in line.steps}
    out = []
    for i, p in enumerate(tray):
        if p is not None and i not in used:
            out.append({"slot": i, "piece": p.to_ascii().split("\n"),
                        "legal_placements": len(legal_anchors(board, p))})
    return out
