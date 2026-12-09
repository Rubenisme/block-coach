"""The tray as the move log, on small synthetic recordings (30 frames per second)."""
from blockcoach.engine.board import Piece, apply_move
from blockcoach.review.tracking import read_tray, reconstruct_from_tray
from blockcoach.vision.cells import Observation, SlotObs
from blockcoach.vision.video import FrameObs

FULL = (1 << 64) - 1
DOT, DOM, BAR = Piece.from_ascii("#"), Piece.from_ascii("##"), Piece.from_ascii("###")


def _frames(script, board_at=lambda t: 0, score_at=lambda t: 0):
    """script: list of (seconds, (slot0, slot1, slot2)); a slot is a Piece, "E" or None (unreadable)."""
    out, t, i = [], 0.0, 0
    for secs, slots in script:
        for _ in range(int(secs * 30)):
            obs = Observation(board_at(t), None, [SlotObs("empty") if s == "E" else
                                                  SlotObs("unknown") if s is None else SlotObs("active", s)
                                                  for s in slots], None, {"score": score_at(t)},
                              known=FULL, filled=board_at(t))
            out.append(FrameObs(t, i, obs))
            t += 1 / 30
            i += 1
    return out


def test_put_back_is_not_a_move():
    log = read_tray(_frames([(1, (DOT, DOM, BAR)), (0.5, (DOT, "E", BAR)), (0.5, (DOT, DOM, BAR)),
                             (0.5, ("E", DOM, BAR)), (0.5, ("E", "E", BAR))]))
    assert log.put_backs == 1
    assert [(m.slot, m.piece) for m in log.moves] == [(0, DOT)]      # the dot is down once the domino is lifted
    assert log.held_at_end == 1


def test_new_tray_repeating_a_shape_is_not_a_put_back():
    log = read_tray(_frames([(1, (DOT, DOM, BAR)), (0.5, ("E", DOM, BAR)), (0.5, ("E", "E", BAR)),
                             (0.5, ("E", "E", "E")), (1, (DOM, DOT, BAR))]))
    assert [m.piece for m in log.moves] == [DOT, DOM, BAR]
    assert log.put_backs == 0
    assert len(log.refills) == 2


def test_sparkles_in_empty_slots_are_not_a_new_tray():
    """A flicker of 'pieces' in the empty slots (clear-animation sparkles) must not count as a refill."""
    log = read_tray(_frames([(1, (DOT, DOM, BAR)), (0.5, ("E", DOM, BAR)), (0.5, ("E", "E", BAR)),
                             (0.3, ("E", "E", "E")), (0.1, (DOT, DOT, "E")), (0.5, ("E", "E", "E")),
                             (1, (BAR, BAR, BAR))]))
    assert len(log.refills) == 2
    assert log.moves[-1].piece == BAR and log.moves[-1].t_placed > 1.8   # placed by the real refill


def test_unseen_pickup_is_still_a_move():
    """The last slot goes unreadable instead of empty; the new tray proves it was played."""
    log = read_tray(_frames([(1, (DOT, DOM, BAR)), (0.5, ("E", DOM, BAR)), (0.5, ("E", "E", BAR)),
                             (0.5, ("E", "E", None)), (1, (DOM, DOM, DOM))]))
    assert [m.piece for m in log.moves] == [DOT, DOM, BAR]


def test_placements_follow_the_tray_and_score():
    """Two pieces, boards read only while nothing is held; score confirms each placement."""
    b1 = apply_move(0, DOT, (0, 0)).board
    b2 = apply_move(b1, DOM, (5, 3)).board

    def board_at(t):
        return 0 if t < 1.3 else b1 if t < 2.6 else b2

    def score_at(t):
        return 0 if t < 1.4 else 1 if t < 2.7 else 3
    script = [(1, (DOT, DOM, BAR)), (0.5, ("E", DOM, BAR)), (1, ("E", DOM, BAR)), (0.5, ("E", "E", BAR)),
              (1.5, ("E", "E", BAR))]
    game = reconstruct_from_tray(_frames(script, board_at, score_at))
    assert [(m.piece, m.anchor) for m in game.moves] == [(DOT, (0, 0)), (DOM, (5, 3))]
    assert game.positions[-1].board == b2
    assert game.score_check["reconstructed"] == 3 and game.score_check["mismatches"] == []
