from unittest.mock import ANY

import pytest

from blockcoach.engine.board import apply_move
from blockcoach.engine.search import search_tray
from blockcoach.review.reconstruct import reconstruct
from fixtures import load_position, pack_frames


@pytest.fixture(scope="module")
def game():
    manifest, frames = pack_frames()
    return reconstruct(frames, manifest["duration"])


def _move_near(game, t, tol=0.15):
    """Index of the move picked up at about t (seconds)."""
    return next(i for i, m in enumerate(game.moves) if m and abs(m.t - t) < tol)


def test_reconstruction_is_complete_and_legal(game):
    assert game.unresolved == []
    assert game.ending == "game_over"
    assert len(game.moves) >= 30
    for m, a, b in zip(game.moves, game.positions, game.positions[1:]):
        assert apply_move(a.board, m.piece, m.anchor).board == b.board


def test_golden_decision(game):
    board, tray = load_position("golden_68s.txt")
    idx = next(i for i, p in enumerate(game.positions) if p.board == board)
    pos, move = game.positions[idx], game.moves[idx]
    assert pos.tray == tray
    assert 68.0 < move.t < 69.5
    assert (move.slot, move.anchor) == (2, (3, 2))
    res = search_tray(board, tray)
    assert res.complete_possible
    assert res.by_first[(2, (3, 2))].placed_count == 1     # the played move strands the T
    better = res.by_first[(1, (3, 2))]                      # T first, at row 4 col 3 (1-based)
    assert better.placed_count == 2
    assert better.steps[1].anchor == (4, 6)
    assert better.steps[1].cleared_rows == (4,) and better.steps[1].cleared_cols == (6,)


def test_review_finds_golden_mistake(game):
    from blockcoach.review.attribute import find_mistakes
    review = find_mistakes(game, samples=32)
    proven = [f for f in review["findings"] if f["kind"] == "proven"]
    assert len(proven) == 1
    f = proven[0]
    assert 68.0 < f["t"] < 69.5
    assert f["played"]["steps"][0]["anchor"] == [3, 2] or tuple(f["played"]["steps"][0]["anchor"]) == (3, 2)
    assert f["better"]["placed_count"] == 2
    assert "had none" in f["detail"]


def test_no_hindsight_truncated_recording(game):
    """Cutting the recording right after the decision gives the same proven finding."""
    from dataclasses import replace
    from blockcoach.review.attribute import find_mistakes
    idx = max(i for i, m in enumerate(game.moves) if m and 68.0 < m.t < 69.5)
    short = replace(game, positions=game.positions[:idx + 2], moves=game.moves[:idx + 1])
    full = [f for f in find_mistakes(game, samples=16)["findings"] if f["kind"] == "proven"]
    cut = [f for f in find_mistakes(short, samples=16)["findings"] if f["kind"] == "proven"]
    assert [(f["t"], f["better"]["steps"][0]["anchor"]) for f in full] == \
           [(f["t"], f["better"]["steps"][0]["anchor"]) for f in cut]


def test_advice_at_golden_position_recommends_t_first():
    from blockcoach.review.advice import advise
    board, tray = load_position("golden_68s.txt")
    adv = advise(board, tray, samples=16)
    assert adv["status"] == "ok" and adv["complete_possible"]
    # every recommended line places both pieces
    assert adv["recommended"]["placed_count"] == 2


def test_strategic_findings_blame_a_move_that_lost_value(game):
    """A move whose best follow-up still reaches the coach's board is never flagged.

    Regression: the old review blamed the first move of the tray picked up at
    0:19.2, although the best line after it ends on the coach's exact board.
    """
    from blockcoach.review.attribute import find_mistakes
    review = find_mistakes(game, samples=32)
    for t in (19.182,):
        i = _move_near(game, t)
        pos, m = game.positions[i], game.moves[i]
        res = search_tray(pos.board, pos.tray)
        assert res.by_first[(m.slot, m.anchor)].final_board == res.best.final_board
        assert all(f["move_index"] != i for f in review["findings"])
    for f in review["findings"]:
        if f["kind"] != "strategic":
            continue
        pos, m = game.positions[f["move_index"]], game.moves[f["move_index"]]
        res = search_tray(pos.board, pos.tray)
        assert res.by_first[(m.slot, m.anchor)].final_board != res.best.final_board
        assert not m.uncertain


def test_link_reports_ambiguous_order():
    """Two pieces placed apart between readable frames: the order is unknown."""
    from blockcoach.engine.board import Piece
    from blockcoach.review.reconstruct import Position, _link
    dom, dot = Piece.from_ascii("##"), Piece.from_ascii("#")
    after = apply_move(apply_move(0, dom, (0, 0)).board, dot, (5, 5)).board

    def pos(board, tray):
        return Position(board, tray, 0.0, 1.0, [None] * 3, [False] * 3)

    for tray in ([dom, dot, None], [dot, dom, None]):
        lk = _link(pos(0, tray), pos(after, [None] * 3), [dom, dot], max_moves=2)
        assert len(lk) == 2 and lk.alternatives == 2
    single = _link(pos(0, [dom, dot, None]), pos(apply_move(0, dom, (0, 0)).board, [None, dot, None]),
                   [dom, dot], max_moves=2)
    assert len(single) == 1 and single.alternatives == 1


def test_link_rejects_path_using_a_piece_still_in_the_tray():
    """Two singles placed side by side look like a domino, but the domino is still visible."""
    from blockcoach.engine.board import Piece
    from blockcoach.review.reconstruct import Position, _link
    dom, dot = Piece.from_ascii("##"), Piece.from_ascii("#")
    after = apply_move(0, dom, (2, 2)).board

    def pos(board, tray):
        return Position(board, tray, 0.0, 1.0, [None] * 3, [False] * 3)

    lk = _link(pos(0, [dom, dot, dot]), pos(after, [dom, None, None]), [dom, dot], max_moves=2)
    assert [(slot, piece) for slot, piece, _ in lk] in ([(1, dot), (2, dot)], [(2, dot), (1, dot)])
    assert lk.alternatives == 2      # either single could have gone first
    # with the domino gone from the tray, the one-move domino path is the explanation
    lk = _link(pos(0, [dom, dot, dot]), pos(after, [None, dot, dot]), [dom, dot], max_moves=2)
    assert [(slot, piece) for slot, piece, _ in lk] == [(0, dom)]


def test_strategic_followup_is_chosen_by_simulation(game):
    """The 'your move' side uses its best simulated follow-up, never a weaker one."""
    from blockcoach.review.attribute import _simulate_followups
    i = _move_near(game, 22.952)
    best, played, cmp = _simulate_followups(game, i, None, 48, 5, 0)
    assert cmp["followups"] >= 2
    assert played.steps[0].anchor == game.moves[i].anchor
    assert best.final_board != played.final_board


def test_link_rejects_path_when_a_played_slot_shows_another_piece():
    """Before a refill, a played slot stays empty: a different piece there also contradicts the path."""
    from blockcoach.engine.board import Piece
    from blockcoach.review.reconstruct import Position, _link
    dom, dot, bar = Piece.from_ascii("##"), Piece.from_ascii("#"), Piece.from_ascii("###")
    after = apply_move(0, dom, (2, 2)).board

    def pos(board, tray):
        return Position(board, tray, 0.0, 1.0, [None] * 3, [False] * 3)

    # the domino path leaves both singles unused, so nothing could refill slot 0
    assert _link(pos(0, [dom, dot, dot]), pos(after, [bar, dot, dot]), [dom, dot, bar], max_moves=2) is None


def _pos(board, tray, **kw):
    from blockcoach.review.reconstruct import Position
    return Position(board, tray, 0.0, 1.0, [None] * 3, [False] * 3, **kw)


def test_untouched_slot_cannot_change_shape_before_refill():
    from blockcoach.engine.board import Piece
    from blockcoach.review.reconstruct import _link
    dom, dot, bar = Piece.from_ascii("##"), Piece.from_ascii("#"), Piece.from_ascii("###")
    after = apply_move(0, dot, (2, 2)).board
    assert _link(_pos(0, [dom, dot, dot]), _pos(after, [bar, None, dot]), [dom, dot, bar]) is None
    assert len(_link(_pos(0, [dom, dot, dot]), _pos(after, [dom, None, dot]), [dom, dot, bar])) == 1


def test_no_game_over_with_an_unread_slot():
    from blockcoach.engine.board import Piece
    from blockcoach.review.reconstruct import _ending
    full_but_one = ((1 << 64) - 1) & ~1           # only one empty cell
    dom = Piece.from_ascii("##")
    assert _ending([_pos(full_but_one, [dom, None, None])], [])[0] == "game_over"
    unread = _pos(full_but_one, [dom, None, None], unread=[False, True, False])
    assert _ending([unread], [])[0] == "unreadable"


def test_later_unexplained_board_makes_ending_unreadable():
    from blockcoach.engine.board import Piece
    from blockcoach.review.reconstruct import _ending
    dot = Piece.from_ascii("#")
    last = _pos(0, [dot, None, None])
    assert _ending([last], [])[0] == "playable"
    later = _pos(apply_move(0, Piece.from_ascii("###"), (0, 0)).board, [dot, None, None])
    ending, note = _ending([last], [], [later])
    assert ending == "unreadable" and "later board" in note


def test_note_for_fresh_tray_that_cannot_be_placed():
    from blockcoach.engine.board import Piece
    from blockcoach.review.attribute import find_mistakes
    from blockcoach.review.reconstruct import Game
    sq = Piece.from_ascii("###\n###\n###")
    board = sum(1 << (8 * r + c) for r in range(8) for c in range(8) if (r + c) % 3 == 0)
    game = Game([_pos(board, [sq, sq, sq])], [], [], "game_over")
    notes = find_mistakes(game, samples=8)["notes"]
    assert [n["kind"] for n in notes] == ["impossible_on_arrival"]
    assert "None of the three" in notes[0]["text"]


def test_strategic_finding_explains_the_board(game):
    from blockcoach.review.attribute import _simulate_followups, explain_boards
    i = _move_near(game, 22.952)
    best, played, _ = _simulate_followups(game, i, None, 48, 5, 0)
    why = explain_boards(best.final_board, played.final_board)
    assert why and why.startswith("The suggested line leaves room for a 3×3 square")
    assert why.endswith("fits anywhere.")


def test_points_match_the_score_on_screen(game):
    """The reconstructed moves add up to the score shown (incl. the double-clear bonus)."""
    sc = game.score_check
    assert sc["checkpoints"] >= 3
    assert sc["mismatches"] == [] and sc["gaps"] == []
    assert sc["reconstructed"] == sc["on_screen"] == 1972 - 1605


def test_double_clear_bonus():
    from blockcoach.engine.board import move_points
    assert move_points(4, 1) == 24 and move_points(4, 2) == 54


def test_link_fills_in_cells_hidden_by_a_dragged_piece():
    from blockcoach.engine.board import Piece
    from blockcoach.review.reconstruct import _link
    dom, dot = Piece.from_ascii("##"), Piece.from_ascii("#")
    after = apply_move(0, dom, (2, 2)).board
    hidden = ((1 << 64) - 1) & ~(1 << (2 * 8 + 3))          # one placed cell is under the next piece
    b = _pos(after & hidden, [None, dot, None], known=hidden)
    lk = _link(_pos(0, [dom, dot, None]), b, [dom, dot])
    assert [(slot, anchor) for slot, _, anchor in lk] == [(0, (2, 2))]
    assert lk.end == after


def test_website_uses_new_wood_block_rules(game, monkeypatch):
    from blockcoach.engine.board import board_to_grid
    from blockcoach.review import attribute, run
    from blockcoach.review.advice import advise

    # Every search in a review, and advice for a position, must follow the same rules.
    seen, search = [], attribute.search_tray
    monkeypatch.setattr(attribute, "search_tray", lambda *a, **k: (
        seen.append(k.get("new_wood_block")), search(*a, **k))[1])
    review = attribute.find_mistakes(game, run.DEALER, samples=16)
    assert seen and all(seen)
    assert [f["label"] for f in review["findings"] if f["kind"] == "proven"] == ["Proven missed sequence"]

    pos = game.positions[0]
    rows = [p.to_ascii().split("\n") if p else None for p in pos.tray]
    assert run.advise_json(board_to_grid(pos.board), rows) == {
        **advise(pos.board, pos.tray, run.DEALER), "search": ANY}


def test_new_wood_block_explanation_skips_shapes_it_never_deals():
    from blockcoach.review.attribute import explain_boards
    # A 3x3 hole fits the square and big corners; without its middle, only the corners fit.
    hole = sum(1 << (8 * r + c) for r in range(3) for c in range(3))
    full = (1 << 64) - 1
    better, played = full ^ hole, full ^ hole | 1 << 9
    assert "3×3 square" in explain_boards(better, played)
    assert explain_boards(better, played, new_wood_block=True) is None
