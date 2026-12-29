import numpy as np
import pytest

from blockcoach.engine.board import (Piece, apply_move, board_from_ascii, board_to_ascii,
                                     can_place, legal_anchors)
from blockcoach.engine import heuristic
from blockcoach.engine.pieces import CATALOGUE
from blockcoach.engine.search import search_tray

P = Piece.from_ascii


def B(s):
    return board_from_ascii(s)


def test_ascii_roundtrip():
    s = "#.......\n.#......\n........\n........\n........\n........\n........\n.......#"
    assert board_to_ascii(B(s)) == s


def test_anchor_is_bounding_box_corner():
    # J-shape whose top-left bbox cell is empty
    j = P(".#\n.#\n##")
    r = apply_move(0, j, (0, 0))
    assert board_to_ascii(r.placed).split("\n")[:3] == [".#......", ".#......", "##......"]


def test_out_of_bounds_and_overlap():
    i5 = P("#####")
    assert can_place(0, i5, (0, 3))
    assert not can_place(0, i5, (0, 4))
    assert not can_place(1 << 5, i5, (0, 1))
    assert len(legal_anchors(0, i5)) == 8 * 4


def test_simultaneous_row_and_column_clear():
    board = B("""
        .......#
        .......#
        .......#
        .......#
        #######.
        .......#
        .......#
        .......#
    """)
    r = apply_move(board, P("#"), (4, 7))
    assert r.cleared_rows == (4,) and r.cleared_cols == (7,)
    assert r.board == 0
    assert r.points == 1 + 50      # two lines in one move: 20 + 20 + 10 bonus (measured from the score)


def test_illegal_move_raises():
    with pytest.raises(ValueError):
        apply_move(1, P("#"), (0, 0))


def test_tray_complete_and_grouping():
    board = B("""
        ########
        ########
        ########
        ########
        ########
        ########
        ######..
        ######..
    """)
    # only a 2x2 hole: dot, dot, I2-vertical fits in exactly-matching ways
    res = search_tray(board, [P("#"), P("#"), P("#\n#")])
    assert res.complete_possible
    assert res.best.placed_count == 3
    # every first move is recorded
    assert len(res.by_first) > 0
    for (slot, anchor), line in res.by_first.items():
        assert line.steps[0].slot == slot and line.steps[0].anchor == anchor


def test_impossible_tray_but_legal_moves():
    board = B("""
        #.######
        ########
        ########
        ########
        ########
        ########
        ########
        #######.
    """)
    # two isolated holes, 3 dots: one dot clears row 0 / col 1 ... after clears
    # more room appears, so instead use pieces that cannot all fit
    res = search_tray(board, [P("##"), P("#"), None])
    assert res.n_pieces == 2
    # the dot fits; placing it at (0,1) clears row 0 and col 1 -> room for ##
    assert res.complete_possible

    board2 = B("""
        #.#.#.#.
        .#.#.#.#
        #.#.#.#.
        .#.#.#.#
        #.#.#.#.
        .#.#.#.#
        #.#.#.#.
        .#.#.#.#
    """)
    res2 = search_tray(board2, [P("##"), P("#"), P("###")])
    assert not res2.complete_possible
    assert res2.best.placed_count >= 1  # the dot can still be placed


def test_duplicate_pieces_deduped_orders():
    res = search_tray(0, [P("#"), P("#"), P("#")])
    assert res.complete_possible


def test_search_matches_bruteforce_on_random_boards():
    rng = np.random.default_rng(1)
    for _ in range(15):
        board = int(rng.integers(0, 2**63)) & int(rng.integers(0, 2**63))
        tray = [CATALOGUE[i] for i in rng.integers(0, len(CATALOGUE), 3)]
        res = search_tray(board, tray)
        # brute force feasibility
        import itertools
        def feasible(b, pieces):
            if not pieces:
                return True
            for i, p in enumerate(pieces):
                for a in legal_anchors(b, p):
                    if feasible(apply_move(b, p, a).board, pieces[:i] + pieces[i + 1:]):
                        return True
            return False
        assert res.complete_possible == feasible(board, tray)
        # replaying the best line is legal and gives the final board
        cur = board
        for st in res.best.steps:
            cur = apply_move(cur, st.piece, st.anchor).board
        assert cur == res.best.final_board


def test_heuristic_prefers_clean_board():
    clean = B("""
        ........
        ........
        ........
        ........
        ........
        ........
        ########
        ########
    """)
    holes = B("""
        #.#.#.#.
        ........
        .#.#.#.#
        ........
        #.#.#.#.
        ........
        .#.#.#.#
        ........
    """)
    assert heuristic.evaluate_one(clean) > heuristic.evaluate_one(holes)


def test_identical_pieces_share_first_moves():
    """Dragging the second copy of a repeated piece must find the same lines."""
    # a 4-cell gap in row 0; below it a checkerboard, where no domino fits and no line can fill
    rows = ["##....##"] + ["".join("#" if (r + c) % 2 else "." for c in range(8)) for r in range(1, 8)]
    board = B("\n".join(rows))
    d = P("##")
    res = search_tray(board, [d, None, d])
    for slot in (0, 2):
        assert res.by_first[(slot, (0, 3))].placed_count == 1    # middle strands the other copy
        good = res.by_first[(slot, (0, 2))]
        assert good.placed_count == 2
        assert [s.slot for s in good.steps] == [slot, 2 - slot]


def _count_playouts(monkeypatch, dies=lambda board, seed: False):
    """Replace the simulation by a stub; returns the list of (board, seed) it was asked for."""
    from blockcoach.engine import rollout
    asked = []

    def simulate(boards, dealer, seeds, horizon, workers):
        asked.extend((b, s) for b in boards for s in seeds)
        return np.array([[(horizon - int(dies(b, s)), s) for s in seeds] for b in boards])

    monkeypatch.setattr(rollout, "simulate", simulate)
    return asked


def test_estimates_stop_early_when_every_board_survives(monkeypatch):
    from blockcoach.engine.rollout import estimate_boards
    asked = _count_playouts(monkeypatch)
    ests = estimate_boards([1, 2], samples=48, workers=1, quick=8)
    assert len(asked) == 16
    assert [(e.samples, e.survive) for e in ests] == [(8, 1.0), (8, 1.0)]


def test_one_failed_future_runs_all_samples(monkeypatch):
    from blockcoach.engine.rollout import estimate_boards
    asked = _count_playouts(monkeypatch, dies=lambda board, seed: (board, seed) == (2, 7))
    ests = estimate_boards([1, 2], samples=48, workers=1, quick=8)
    assert sorted(asked) == [(b, s) for b in (1, 2) for s in range(48)]   # none twice
    assert [e.samples for e in ests] == [48, 48]
    assert ests == estimate_boards([1, 2], samples=48, workers=1)


def test_quick_estimates_match_full_ones_on_a_crowded_board():
    from blockcoach.engine.rollout import estimate_boards
    crowded = sum(1 << i for i in range(64) if i % 2 == 0 or i % 8 == 1)
    full = estimate_boards([crowded, 0], samples=12)
    assert full[0].survive < 1
    assert estimate_boards([crowded, 0], samples=12, quick=4) == full
    assert estimate_boards([crowded, 0], samples=12, workers=1) == full


def test_advice_labels_only_early_estimates(monkeypatch):
    from blockcoach.review.advice import advise
    _count_playouts(monkeypatch)
    quick = advise(0, [P("#")])
    assert quick["stopped_early"] and quick["estimate"]["samples"] == 8
    assert "Preliminary" in quick["estimate_note"]
    full = advise(0, [P("#")], samples=8)
    assert not full["stopped_early"] and "Preliminary" not in full["estimate_note"]
