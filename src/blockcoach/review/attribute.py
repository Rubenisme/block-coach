"""Find the moves worth learning from in a reconstructed game.

* Proven missed sequence: before the move, some order placed the whole
  tray; after the actual move, none does. The finding is the move that lost
  the option, not the forced failure later.
* Estimated improvement: the tray was completed, but one move gave up
  board value that no follow-up recovers. The strongest endings reachable
  before and after the move are simulated on the same random futures; the
  best one after the move must survive clearly shorter than the best one
  before it. Only that move is blamed.
* Moves the footage cannot put in one clear order are never blamed.

Only what was visible at the decision is used: the board and the current
tray. Later pieces from the recording are never given to the search.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..engine.board import Piece, apply_move, board_to_grid, legal_anchors
from ..engine.dealer import Dealer
from ..engine.heuristic import _fit_spec, evaluate_one, features, fit_anchors
from ..engine.pieces import FAMILIES, HARD_SHAPES
from ..engine.rollout import DEFAULT_HORIZON, rollout_matrix
from ..engine.search import POINTS_WEIGHT, Line, Step, search_tray
from .reconstruct import Game

MAX_FINDINGS = 3
STRATEGIC_CHECKS = 4          # trays checked with rollouts
STRATEGIC_MIN_HEURISTIC_GAP = 3.0
STRATEGIC_MIN_DIFF = 0.15     # trays survived


@dataclass
class Tray:
    start: int                # position index where this tray's decisions start
    moves: list[int]          # move indices
    complete: bool            # the player used every piece


def trays(game: Game) -> list[Tray]:
    out, cur = [], None
    for i, m in enumerate(game.moves):
        if m is None:
            cur = None
            continue
        if cur is None:
            cur = Tray(i, [], False)
            out.append(cur)
        cur.moves.append(i)
        before = game.positions[i]
        remaining = [p for k, p in enumerate(before.tray) if p is not None and k != m.slot]
        if not remaining:
            cur.complete = True
            cur = None
    return out


def _played_line(game: Game, move_ids: list[int], wood: bool) -> Line:
    steps = []
    board = game.positions[move_ids[0]].board
    total = 0
    for i in move_ids:
        m = game.moves[i]
        r = apply_move(board, m.piece, m.anchor)
        steps.append(Step(m.slot, m.piece, m.anchor, board, r.board, r.placed,
                          r.cleared_rows, r.cleared_cols, r.points))
        total += r.points
        board = r.board
    return Line(steps, board, len(steps), evaluate_one(board, new_wood_block=wood), total)


def _placements_summary(board_before: int, board_after: int, pieces: list[tuple[int, Piece]]) -> list[dict]:
    return [{"slot": s, "piece": p.to_ascii().split("\n"),
             "before": len(legal_anchors(board_before, p)),
             "after": len(legal_anchors(board_after, p))} for s, p in pieces]


def _moves_to_end(game: Game, i: int) -> int | None:
    if game.ending != "game_over":
        return None
    return sum(1 for m in game.moves[i:] if m is not None)


def _strategic_candidate(game: Game, tr: Tray, wood: bool):
    """The move in a completed tray that gave up the most board value.

    At each move, compare the best end of the tray still reachable after the
    move actually played with the best end reachable before it. Those drops
    add up to the gap between the coach's line and what was played, so each
    drop belongs to exactly one move. A move whose best continuation reaches
    an equally good board is not blamed, even if a later move went wrong.

    Returns (gap, move index, played line, better line), or a note when the
    largest drop falls on a move whose order the footage cannot settle.
    """
    best = None
    for i in tr.moves:
        m, pos = game.moves[i], game.positions[i]
        tray = list(pos.tray)
        if m.slot < 0 or tray[m.slot] is None:
            return None, None
        res = search_tray(pos.board, tray, new_wood_block=wood)
        actual = res.by_first.get((m.slot, m.anchor))
        if not res.complete_possible or actual is None or actual.placed_count < res.n_pieces:
            return None, None
        if actual.final_board == res.best.final_board:
            continue
        drop = res.best.value - actual.value
        if best is None or drop > best[0]:
            best = (drop, i, actual, res.best)
    if best is None or best[0] < STRATEGIC_MIN_HEURISTIC_GAP:
        return None, None
    i = best[1]
    if game.moves[i].uncertain:
        return None, {
            "kind": "uncertain_order", "move_index": i, "t": round(game.moves[i].t, 3),
            "text": ("A weaker placement happened during moves the recording does not show "
                     "in a clear order, so it is not attributed to one move."),
        }
    return best, None


_SQUARE3 = Piece.from_ascii("###\n###\n###")
_EXPLAIN_SHAPES = [_SQUARE3] + [p for p in HARD_SHAPES if p != _SQUARE3]


def _room(board: int, shapes: list[Piece]) -> dict:
    """Exact facts about a board a player can check: places for big shapes, holes."""
    e = np.array([~board & ((1 << 64) - 1)], dtype=np.uint64)
    out = {p: int(np.bitwise_count(fit_anchors(e, _fit_spec(p)))[0]) for p in shapes}
    out["isolated"] = int(features(np.array([board], dtype=np.uint64))["isolated"][0])
    return out


def _places(n: int) -> str:
    return "no places" if n == 0 else f"{n} place{'s' if n != 1 else ''}"


def explain_boards(better: int, played: int, *, new_wood_block: bool = False) -> str | None:
    """One concrete difference between two end boards, biggest first, or None.

    Counts are exact, so this holds however good the simulator's odds are.
    """
    # Only mention shapes the game can deal.
    shapes = FAMILIES["V5"] if new_wood_block else _EXPLAIN_SHAPES
    a, b = _room(better, shapes), _room(played, shapes)
    names = lambda ps: " or a ".join(dict.fromkeys(_name(p.to_ascii().split("\n")) for p in ps))
    # shapes that no longer fit at all matter most; the list is in order of importance
    gone = [p for p in shapes if a[p] > 0 and b[p] == 0]
    if gone:
        first = [p for p in gone if _name(p.to_ascii().split("\n")) != _name(gone[0].to_ascii().split("\n"))]
        shown = [gone[0]] + first[:1]
        return (f"The suggested line leaves room for a {names(shown)} "
                f"({_places(a[gone[0]])} for the {_name(gone[0].to_ascii().split(chr(10)))}); "
                f"after your move {'neither fits' if len(shown) > 1 else 'it no longer fits'} anywhere.")
    fewer = [p for p in shapes if a[p] > b[p]]
    if fewer:
        p = max(fewer, key=lambda q: a[q] - b[q])
        return (f"The suggested line leaves {_places(a[p])} for a {names([p])}; "
                f"after your move there {'are' if b[p] != 1 else 'is'} {_places(b[p])}.")
    if b["isolated"] > a["isolated"]:
        return (f"After your move the board has {b['isolated']} isolated empty "
                f"cell{'s' if b['isolated'] != 1 else ''} that only a single block can fill; "
                f"the suggested line leaves {a['isolated']}.")
    return None


FOLLOWUPS = 8   # strongest distinct tray endings simulated on each side of a strategic finding


def _simulate_followups(game: Game, i: int, dealer: Dealer | None, samples: int, horizon: int, seed: int):
    """Best line before move ``i`` vs best line after it, both chosen by simulation.

    Picking only the heuristic's favourite follow-up would overstate the
    gap, so the strongest distinct endings on each side are all simulated on
    the same futures, and each side is represented by its best one. Every
    line through the played move is also a line from the position, so the
    'before' side always includes the 'after' side.
    """
    dealer = dealer or Dealer()
    wood = dealer.new_wood_block
    m, pos = game.moves[i], game.positions[i]
    tray = list(pos.tray)
    before = search_tray(pos.board, tray, group_first=False, keep_ends=FOLLOWUPS,
                         new_wood_block=wood).top_ends
    r = apply_move(pos.board, m.piece, m.anchor)
    first = Step(m.slot, m.piece, m.anchor, pos.board, r.board, r.placed,
                 r.cleared_rows, r.cleared_cols, r.points)
    rest = [p if k != m.slot else None for k, p in enumerate(tray)]
    if any(rest):
        tails = search_tray(r.board, rest, group_first=False, keep_ends=FOLLOWUPS,
                            new_wood_block=wood).top_ends
    else:
        tails = [Line([], r.board, 0, 0.0, 0)]
    after = [Line([first] + t.steps, t.final_board, 1 + t.placed_count,
                  evaluate_one(t.final_board, new_wood_block=wood) + POINTS_WEIGHT * (r.points + t.points),
                  r.points + t.points)
             for t in tails]
    lines = before + after
    # Choose each side's best line on one set of futures, then measure the gap
    # on fresh ones: the best of many noisy candidates looks better than it is,
    # and the 'before' side has more candidates.
    pick = rollout_matrix([ln.final_board for ln in lines], dealer, samples, horizon, seed).mean(axis=1)
    bi = int(np.argmax(pick))
    ai = len(before) + int(np.argmax(pick[len(before):]))
    if lines[bi].final_board == lines[ai].final_board:
        return lines[bi], lines[ai], {"samples": samples, "followups": len(after),
                                      "mean_trays_diff": 0.0, "se": 0.0, "survive_a": 0.0, "survive_b": 0.0}
    a, b = rollout_matrix([lines[bi].final_board, lines[ai].final_board], dealer, samples, horizon,
                          seed + 7919)
    d = a - b
    se = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else float("inf")
    cmp = {"samples": len(d), "followups": len(after), "mean_trays_diff": float(d.mean()), "se": float(se),
           "survive_a": float((a == horizon).mean()), "survive_b": float((b == horizon).mean())}
    return lines[bi], lines[ai], cmp


def _impossible_last_tray(game: Game, tray_list: list[Tray]) -> dict | None:
    if not game.positions or (game.moves and game.moves[-1] is None):
        return None
    last = game.positions[-1]
    pieces = [p for p in last.tray if p is not None]
    fresh = len(pieces) == 3 and last.tray_seen and (not tray_list or tray_list[-1].complete)
    if not fresh or (tray_list and tray_list[-1].moves[-1] != len(game.moves) - 1):
        return None
    if search_tray(last.board, last.tray, group_first=False).complete_possible:
        return None
    fits = sum(1 for p in pieces if legal_anchors(last.board, p))
    return {
        "kind": "impossible_on_arrival", "move_index": None, "t": round(last.t_start, 3),
        "text": ("None of the three new pieces fit anywhere when they arrived." if fits == 0 else
                 "This tray could not be placed completely in any order when it arrived."),
    }


def find_mistakes(game: Game, dealer: Dealer | None = None, samples: int = 96,
                  horizon: int = DEFAULT_HORIZON, seed: int = 0, progress=None) -> dict:
    dealer = dealer or Dealer()
    wood = dealer.new_wood_block
    findings = []
    notes = []
    tray_list = trays(game)
    strategic_pool = []

    for ti, tr in enumerate(tray_list):
        proven_here = False
        for k, i in enumerate(tr.moves):
            m, pos = game.moves[i], game.positions[i]
            tray = list(pos.tray)
            if m.slot < 0 or tray[m.slot] is None:
                continue  # piece not known to be in the tray at this point
            res = search_tray(pos.board, tray, new_wood_block=wood)
            actual = res.by_first.get((m.slot, m.anchor))
            n = res.n_pieces
            if not res.complete_possible:
                # a tray the player went on to finish cannot have been impossible: misread
                if (k == 0 and tr.start == i and pos.tray_seen and not tr.complete
                        and sum(p is not None for p in tray) == 3):
                    notes.append({
                        "kind": "impossible_on_arrival", "move_index": i, "t": round(m.t, 3),
                        "text": "This tray could not be placed completely in any order when it arrived.",
                    })
                break
            if actual is not None and actual.placed_count < n:
                if m.uncertain:
                    notes.append({
                        "kind": "uncertain_order", "move_index": i, "t": round(m.t, 3),
                        "text": ("The tray stopped fitting during moves the recording does not show "
                                 "in a clear order, so the losing move is not named."),
                    })
                    proven_here = True
                    break
                alts = [ln for ln in res.by_first.values() if ln.placed_count == n]
                better = max(alts, key=lambda ln: ln.value)
                others = [(s, p) for s, p in enumerate(tray) if p is not None and s != m.slot]
                after = apply_move(pos.board, m.piece, m.anchor).board
                summary = _placements_summary(pos.board, after, others)
                stuck = [x for x in summary if x["after"] == 0]
                if stuck:
                    x = stuck[0]
                    detail = (f"Before this move the {_name(x['piece'])} piece had {x['before']} legal "
                              f"place{'s' if x['before'] != 1 else ''}; afterwards it had none.")
                else:
                    detail = "After this move no order fits the rest of the tray."
                findings.append({
                    "kind": "proven",
                    "label": "Proven missed sequence",
                    "move_index": i,
                    "position_index": i,
                    "t": round(m.t, 3),
                    "board": board_to_grid(pos.board),
                    "tray": [p.to_ascii().split("\n") if p else None for p in tray],
                    "played": _played_line(game, tr.moves[k:], wood).to_json(),
                    "played_recorded": True,
                    "better": better.to_json(),
                    "equivalent_alternatives": len({(ln.steps[0].piece, ln.steps[0].anchor) for ln in alts}),
                    "tray_inferred": not pos.tray_seen,
                    "detail": detail,
                    "placements": summary,
                    "moves_to_game_over": _moves_to_end(game, i),
                    "severity": 100.0,
                })
                proven_here = True
                break
        if not proven_here and tr.complete:
            cand, note = _strategic_candidate(game, tr, wood)
            if note:
                notes.append(note)
            if cand:
                strategic_pool.append(cand)

    # A fresh tray that arrived unplayable has no move, so the loop above never saw it.
    note = _impossible_last_tray(game, tray_list)
    if note:
        notes.append(note)

    strategic_pool.sort(key=lambda x: -x[0])
    for n_done, (gap, i, _, _) in enumerate(strategic_pool[:STRATEGIC_CHECKS]):
        if progress:
            progress(n_done / max(1, min(STRATEGIC_CHECKS, len(strategic_pool))))
        best, played, cmp = _simulate_followups(game, i, dealer, samples, horizon, seed)
        if cmp["mean_trays_diff"] >= STRATEGIC_MIN_DIFF and cmp["mean_trays_diff"] > 2 * cmp["se"]:
            pos = game.positions[i]
            findings.append({
                "kind": "strategic",
                "label": "Estimated strategic improvement",
                "move_index": i,
                "position_index": i,
                "t": round(game.moves[i].t, 3),
                "board": board_to_grid(pos.board),
                "tray": [p.to_ascii().split("\n") if p else None for p in pos.tray],
                "played": played.to_json(),
                "played_recorded": False,   # your move, then the best follow-up
                "better": best.to_json(),
                "detail": (f"Even with its best follow-up (the one that survived best of "
                           f"{cmp['followups']} tried in simulation, then measured on {cmp['samples']} "
                           f"fresh futures), this move ends the tray on a "
                           f"board that survives {cmp['mean_trays_diff']:.2f} fewer of the next {horizon} "
                           f"trays on average (±{2 * cmp['se']:.2f}). Survived all {horizon}: "
                           f"{cmp['survive_a']:.0%} suggested vs {cmp['survive_b']:.0%} after your move."),
                "comparison": cmp,
                "why": explain_boards(best.final_board, played.final_board,
                                      new_wood_block=wood),
                "tray_inferred": not pos.tray_seen,
                "moves_to_game_over": _moves_to_end(game, i),
                "severity": 10.0 * cmp["mean_trays_diff"],
            })

    findings.sort(key=lambda f: (-f["severity"], f["t"]))
    findings = findings[:MAX_FINDINGS]
    findings.sort(key=lambda f: f["t"])
    return {
        "findings": findings,
        "notes": notes,
        "summary": ("No clear mistake found." if not findings else
                    f"{len(findings)} move{'s' if len(findings) > 1 else ''} worth a second look."),
        "trays": len(tray_list),
    }


_NAMES = {
    "#": "single", "##": "2-long", "#/#": "2-tall", "###": "3-long", "#/#/#": "3-tall",
    "####": "4-long", "#/#/#/#": "4-tall", "#####": "5-long", "#/#/#/#/#": "5-tall",
    "##/##": "2×2 square", "###/###/###": "3×3 square",
    "###/###": "wide 2×3 block", "##/##/##": "tall 2×3 block",
}


_T = {"###/.#.", ".#./###", "#./##/#.", ".#/##/.#"}


def _name(rows: list[str]) -> str:
    key = "/".join(rows)
    if key in _NAMES:
        return _NAMES[key]
    if key in _T:
        return "T"
    cells = sum(r.count("#") for r in rows)
    if cells == 5 and len(rows) == 3 and len(rows[0]) == 3:
        return "big corner"
    if cells == 3:
        return "3-cell corner"
    return f"{cells}-cell"
