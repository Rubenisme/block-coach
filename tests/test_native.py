"""Check Rust against the visible-tray search and seeded reference games."""
import random

import numpy as np
import pytest

from blockcoach.engine import native, rollout
from blockcoach.engine.board import Piece
from blockcoach.engine.dealer import Dealer
from blockcoach.engine.search import search_tray


def _boards(n: int, low: int, high: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    return [sum(1 << i for i in rng.sample(range(64), rng.randint(low, high))) for _ in range(n)]


def _check_one_tray(boards, dealer, seeds, threads):
    games = native.play_outs(boards, dealer, seeds, 1, threads)
    for i, board in enumerate(boards):
        for j, seed in enumerate(seeds):
            tray = dealer.deal(np.random.default_rng(seed))
            result = search_tray(board, tray, group_first=False, new_wood_block=dealer.new_wood_block)
            assert tuple(games[i, j]) == (int(result.complete_possible), result.best.points)


def test_same_search_as_visible_tray():
    boards = [0, (1 << 64) - 1] + _boards(6, 5, 20, 1) + _boards(24, 28, 44, 2) + _boards(12, 45, 60, 3)
    _check_one_tray(boards, Dealer(), list(range(4)), threads=4)


def test_fitted_dealer():
    odd = Piece.from_ascii("#.#\n###")
    dealer = Dealer.fit([odd] * 40 + [Piece.from_ascii("#")] * 40)
    _check_one_tray(_boards(12, 20, 44, 4), dealer, list(range(4)), threads=1)


def test_uses_the_weights_from_python(monkeypatch):
    from blockcoach.engine import heuristic, search
    boards = _boards(12, 20, 40, 5)
    before = native.play_outs(boards, Dealer(), [0, 1], 3, threads=2)
    monkeypatch.setitem(heuristic.WEIGHTS, "isolated", 3.0)
    monkeypatch.setitem(heuristic.WEIGHTS, "o3_room", -2.0)
    monkeypatch.setattr(search, "POINTS_WEIGHT", 0.5)
    after = native.play_outs(boards, Dealer(), [0, 1], 3, threads=2)
    assert (after != before).any()
    _check_one_tray(boards, Dealer(), [0, 1], threads=2)


def test_seeded_games():
    # Recorded with the original simulator at 1d8fdb2. Tests multi-tray
    # state transitions, partial scores, seed order and thread independence.
    boards = _boards(5, 20, 39, 44)
    expected = [
        [(2, 64), (1, 41), (0, 8), (5, 235)],
        [(5, 232), (0, 8), (0, 8), (0, 7)],
        [(5, 192), (0, 4), (0, 4), (5, 245)],
        [(5, 232), (0, 9), (0, 8), (0, 7)],
        [(5, 212), (0, 9), (0, 8), (0, 8)],
    ]
    for workers in (1, 4):
        games = rollout.simulate(boards, Dealer(), [0, 1, 2, 3], 5, workers)
        np.testing.assert_array_equal(games, expected)
    np.testing.assert_array_equal(rollout.rollout_matrix(boards, samples=4), games[..., 0])


def test_nothing_to_play():
    assert native.play_outs([], Dealer(), [0], 3, threads=4).shape == (0, 1, 2)
    assert native.play_outs([0], Dealer(), [], 3, threads=4).shape == (1, 0, 2)


@pytest.mark.parametrize("piece", ["#########", "#\n" * 9])
def test_oversized_piece_rejected_before_bit_packing(piece):
    dealer = Dealer([Piece.from_ascii(piece)])
    with pytest.raises(ValueError, match="8x8"):
        rollout.simulate([0], dealer, [0], 1)


def test_missing_library_reports_build_command(tmp_path):
    with pytest.raises(ImportError, match="native/build.sh"):
        native._load(tmp_path / "missing.so")


def test_new_wood_block(tmp_path):
    from blockcoach.engine import heuristic
    from blockcoach.engine.pieces import FAMILY_OF, CATALOGUE

    dealer = Dealer(new_wood_block=True)
    path = tmp_path / "dealer.json"
    dealer.save(path)
    dealer = Dealer.load(path)
    assert len(set(dealer.shapes)) == 26
    assert Piece.from_ascii("##.\n.##") in dealer.shapes
    assert Piece.from_ascii(".##\n##.") not in dealer.shapes
    rng = np.random.default_rng(42)
    seen = set()
    for _ in range(500):
        tray = dealer.deal(rng)
        assert len({FAMILY_OF[p] for p in tray}) == 3
        seen.update(tray)
    assert seen == set(dealer.shapes)
    assert {FAMILY_OF[p] for p in seen} == {"dot", "I2", "I3", "I4", "V3", "V5", "O2", "T4", "L4", "S4"}
    assert heuristic.evaluate_one(0, new_wood_block=True) == 64 + 4 * heuristic.WEIGHTS["hard_fit"]
    assert Dealer().shapes == CATALOGUE
    assert heuristic.evaluate_one(0) > heuristic.evaluate_one(0, new_wood_block=True)
    _check_one_tray(_boards(16, 20, 44, 4), dealer, list(range(5)), threads=2)
