"""Reconstruct a recorded game from the tray, the score and the board.

Each source answers one question:

* **Tray: which piece, in which order.** After a refill every slot only has
  to say "my piece is still there" or "it's gone". A slot that empties is a
  pickup; if its piece comes back it was put back. You hold one piece at a
  time, so a pickup is placed for certain once another slot empties, or once
  a new tray appears (three pieces that stay).
* **Score: that it landed, and how much it scored.** Every placement scores
  at least one point and a hovering piece scores nothing. Once the counter
  has moved after a pickup the piece is down, so the board read from then
  on shows where. Wherever the counter is at rest, the moves must add up to
  it; that settles placements the board alone leaves open.
* **Board: where.** Read while nothing is held: from the moment the score
  moves (or the last quarter second) until the next pickup. Cells covered
  by a dragged piece or by sparkles are unknown, and lines a move clears are
  ignored while their clear animation may still be running.

Placements are tracked as a set of possible boards, so a move the board
can't settle yet is decided by the moves after it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..engine.board import LINE_MASKS, Piece, apply_move, board_to_grid, legal_anchors
from ..vision.video import FrameObs
from .reconstruct import Game, Move, Position, _ending

FULL = (1 << 64) - 1
HOLD = 3              # frames a slot reading must last (sparkles and mid-lift misreads are shorter)
REFILL_HOLD = 5       # frames all three new pieces must last before a refill counts
REST_TAIL = 0.25      # seconds before the next pickup that always show the board at rest
SCORE_REST = 0.4      # seconds the counter must stand still to be read as a total
CLEAR_ANIMATION = 1.0 # seconds a cleared line may still be visible
MAX_BOARDS = 400      # possible boards kept at once
MIN_KNOWN_RESYNC = 60 # cells a reading needs to restart tracking after a contradiction
MAX_UNSEEN_START = 4  # unseen starting cells whose every combination is tried


# --------------------------------------------------------------------------
# The tray as the move log
# --------------------------------------------------------------------------

@dataclass
class TrayMove:
    slot: int
    piece: Piece
    t_pick: float          # the slot emptied
    t_placed: float        # placed for certain by now (next pickup, refill or end)
    tray: list             # pieces still unplayed when it was picked up (incl. this one)
    t_free: float          # hands free from here: previous placement confirmed / tray arrived


@dataclass
class TrayLog:
    moves: list[TrayMove] = field(default_factory=list)
    pickups: list[float] = field(default_factory=list)     # every pickup, put-backs included
    put_backs: int = 0
    refills: list[tuple[float, list]] = field(default_factory=list)
    final_tray: list = field(default_factory=lambda: [None, None, None])
    held_at_end: int | None = None    # slot of a piece still in hand when the recording ends
    start: float | None = None


def _label(sl):
    if sl.state == "empty":
        return "E"
    if sl.state in ("active", "disabled") and sl.piece is not None:
        return sl.piece
    return None


def read_tray(frames: list[FrameObs]) -> TrayLog:
    log = TrayLog()
    stable = [None] * 3          # last reading that lasted HOLD frames
    since = [0.0] * 3            # when that reading started
    cand, run, first = [None] * 3, [0] * 3, [0.0] * 3
    tray: list = [None] * 3      # pieces of the current tray (None: none / already placed)
    hidden: list = [None] * 3    # pickup time while a slot's piece is out of the tray
    tray_at_pick: list = [None] * 3
    free_at: list = [None] * 3
    last_seen: list = [None] * 3
    t_free = None
    started = False

    def place(j, t):
        nonlocal t_free
        log.moves.append(TrayMove(j, tray[j], hidden[j], t, tray_at_pick[j], free_at[j]))
        tray[j] = None
        hidden[j] = None
        t_free = t

    for fo in frames:
        t = fo.t
        for i, sl in enumerate(fo.obs.slots):
            lab = _label(sl)
            if lab is None:
                continue
            if lab == cand[i]:
                run[i] += 1
            else:
                cand[i], run[i], first[i] = lab, 1, t
            if run[i] >= HOLD and stable[i] != lab:
                stable[i], since[i] = lab, first[i]

        if not started:
            if all(s is not None for s in stable):
                started = True
                tray = [s if s != "E" else None for s in stable]
                log.start = t_free = t
                if any(tray):
                    log.refills.append((t, list(tray)))
            continue

        for i in range(3):
            if tray[i] is not None and hidden[i] is None and stable[i] == tray[i]:
                last_seen[i] = t
        # refill: three new pieces that stay, and no slot still shows its own unplayed piece
        # (a piece whose pickup was never seen, e.g. its slot went unreadable, was played)
        if all(s not in (None, "E") for s in stable) and \
                all(run[i] >= REFILL_HOLD and cand[i] == stable[i] for i in range(3)) and \
                all(tray[i] is None or hidden[i] is not None or stable[i] != tray[i] for i in range(3)) and \
                any(tray[i] is None or stable[i] != tray[i] for i in range(3)):
            t_new = min(since)
            for j in range(3):
                if tray[j] is not None and hidden[j] is None:
                    hidden[j] = last_seen[j] if last_seen[j] is not None else t_free
                    tray_at_pick[j] = [p if hidden[k] is None or k == j else None for k, p in enumerate(tray)]
                    free_at[j] = t_free
                    log.pickups.append(hidden[j])
            for j in sorted(range(3), key=lambda j: hidden[j] if hidden[j] is not None else 1e9):
                if hidden[j] is not None:
                    place(j, t_new)
            tray = list(stable)
            t_free = t_new
            log.refills.append((t_new, list(tray)))
            continue

        # put-backs first: when footage is sparse a put-back and the next pickup can show at once
        order = sorted(range(3), key=lambda i: not (hidden[i] is not None and stable[i] == tray[i]))
        for i in order:
            if tray[i] is None:
                continue
            s = stable[i]
            if hidden[i] is None and s == "E":
                tp = since[i]
                for j in range(3):          # one hand: anything else in hand was placed
                    if j != i and hidden[j] is not None:
                        place(j, tp)
                hidden[i] = tp
                tray_at_pick[i] = [p if (hidden[k] is None or k == i) else None for k, p in enumerate(tray)]
                free_at[i] = t_free
                log.pickups.append(tp)
            elif hidden[i] is not None and s == tray[i]:
                others = [j for j in range(3) if j != i]
                if all(cand[j] not in (None, "E") and
                       (tray[j] is None or hidden[j] is not None or cand[j] != tray[j]) for j in others):
                    continue                # a new tray that repeats this shape, not a put-back
                hidden[i] = None            # put back
                log.put_backs += 1
                t_free = since[i]

    # end of the recording: a piece still out of the tray was placed if the score moved
    t_end = frames[-1].t if frames else 0.0
    for j in range(3):
        if hidden[j] is not None:
            before = _settled(frames, hidden[j])
            after = _settled(frames, t_end)
            if before is not None and after is not None and after > before:
                place(j, t_end)
            else:
                log.held_at_end = j
    log.final_tray = list(tray)
    log.moves.sort(key=lambda m: m.t_pick)
    log.pickups.sort()
    return log


# --------------------------------------------------------------------------
# Board readings and the score
# --------------------------------------------------------------------------

def _reading(frames: list[FrameObs], t0: float, t1: float) -> tuple[int, int]:
    """(known, filled): cells every usable frame in [t0, t1) agrees on."""
    known, on, off = 0, FULL, FULL
    for fo in frames:
        if fo.t < t0:
            continue
        if fo.t >= t1:
            break
        o = fo.obs
        k = o.known if o.known else (FULL if o.board is not None else 0)
        if not k:
            continue
        f = o.filled if o.known else o.board
        known |= k
        on &= f | (~k & FULL)
        off &= (~f & FULL) | (~k & FULL)
    agree = known & (on ^ off)
    return agree, on & agree


REST_MIN_KNOWN = 58   # cells a stretch of agreeing frames must show to be taken as the resting board
REST_MIN_FRAMES = 3


def _rest_reading(frames: list[FrameObs], t0: float, t1: float) -> tuple[int, int, float]:
    """(known, filled, start) of the board at rest just before t1.

    The frames in [t0, t1) are split, reading back from t1, into stretches
    that agree on every cell they both see. The latest stretch that shows
    (almost) the whole board is the board at rest: the last moments before t1
    may be covered by a lifted next piece, sparkles or the game-over screen,
    and earlier stretches show the piece still in hand.
    """
    runs = []
    known = filled = 0
    n, start = 0, t1
    for fo in reversed([fo for fo in frames if t0 <= fo.t < t1]):
        o = fo.obs
        k = o.known if o.known else (FULL if o.board is not None else 0)
        if not k:
            continue
        f = (o.filled if o.known else o.board) & k
        if (f ^ filled) & k & known:
            runs.append((known, filled, start, n))
            known = filled = n = 0
        known |= k
        filled = (filled & ~k) | f
        n += 1
        start = fo.t
    runs.append((known, filled, start, n))
    for kn, fi, st, n in runs:
        if n >= REST_MIN_FRAMES and bin(kn).count("1") >= REST_MIN_KNOWN:
            return kn, fi, st
    kn, fi, st, n = max(runs, key=lambda r: (r[3] >= REST_MIN_FRAMES, bin(r[0]).count("1")))
    return kn, fi, st


def _settled(frames: list[FrameObs], t: float, span: float = SCORE_REST) -> int | None:
    """The score at time t if the counter stood still for ``span`` seconds."""
    vals = [fo.obs.meta.get("score") for fo in frames if t - span <= fo.t <= t]
    vals = [v for v in vals if v is not None]
    return vals[-1] if len(vals) >= 3 and len(set(vals)) == 1 else None


PLATEAU = 0.3   # seconds the counter must show one value to count as at rest


def _plateaus(frames: list[FrameObs]) -> list[tuple[float, float, int]]:
    """(start, end, value) for every stretch where the counter stood still."""
    out, cur = [], None
    for fo in frames:
        v = fo.obs.meta.get("score")
        if v is None:
            continue
        if cur and cur[2] == v:
            cur[1] = fo.t
        else:
            if cur and cur[1] - cur[0] >= PLATEAU:
                out.append(tuple(cur))
            cur = [fo.t, fo.t, v]
    if cur and cur[1] - cur[0] >= PLATEAU:
        out.append(tuple(cur))
    return out


def _values_between(plateaus, t0: float, t1: float) -> set[int]:
    return {v for a, b, v in plateaus if b > t0 and a < t1 and min(b, t1) - max(a, t0) >= 0.2}


def _first_change(frames: list[FrameObs], t0: float, t1: float, base: int | None) -> float | None:
    """When the counter first moves away from ``base`` in [t0, t1) (two readings in a row)."""
    if base is None:
        return None
    prev = None
    for fo in frames:
        if fo.t < t0:
            continue
        if fo.t >= t1:
            break
        v = fo.obs.meta.get("score")
        if v is not None and v > base:
            if prev is not None:
                return prev
            prev = fo.t
        else:
            prev = None
    return None


def _cleared(r) -> int:
    m = 0
    for row in r.cleared_rows:
        m |= LINE_MASKS[row]
    for col in r.cleared_cols:
        m |= LINE_MASKS[8 + col]
    return m


# --------------------------------------------------------------------------
# Following the possible boards
# --------------------------------------------------------------------------

@dataclass
class _Entry:
    points: int
    path: list            # per move: (anchor, MoveResult) or None when unexplained
    clear: int = 0        # lines the last move cleared (may still be animating)
    t_clear: float = -9.0
    agree: int = 0        # times the counter at rest showed exactly this path's running total
    start: int = 0        # the starting board this path assumes


@dataclass
class _Step:
    mv: TrayMove
    t0: float             # board at rest in [t0, t1)
    t1: float
    known: int
    filled: int
    score_before: int | None
    score_after: int | None
    totals: set = field(default_factory=set)   # counter values at rest after this move, before the next lands


def _steps(frames: list[FrameObs], log: TrayLog) -> list[_Step]:
    out = []
    plateaus = _plateaus(frames)
    t_last = frames[-1].t + 1e-6 if frames else 0.0
    for k, mv in enumerate(log.moves):
        # at rest until the next pickup (any other pickup also proves this piece is down)
        nxt = [p for p in log.pickups if p > mv.t_pick + 1e-6]
        t1 = nxt[0] if nxt else t_last
        s_before = _settled(frames, mv.t_pick)
        known, filled, t0 = _rest_reading(frames, mv.t_pick, t1)
        out.append(_Step(mv, t0, t1, known, filled, s_before, _settled(frames, t1)))
    # the counter at rest between this move's board and the next placement shows the
    # total through this move (or the one before, while it waits to start counting)
    for k, st in enumerate(out):
        end = log.moves[k + 1].t_placed if k + 1 < len(log.moves) else t_last
        st.totals = _values_between(plateaus, st.t0, end)
    return out


def _fits(entries: dict, piece: Piece, step: _Step | None) -> dict:
    """Every board reachable by placing ``piece`` that agrees with ``step``'s reading."""
    out: dict[int, _Entry] = {}
    for board, e in entries.items():
        for a in legal_anchors(board, piece):
            r = apply_move(board, piece, a)
            if step is not None:
                mask = _cleared(r)
                if e.clear and step.t0 < e.t_clear + CLEAR_ANIMATION:
                    mask |= e.clear
                kn = step.known & ~mask
                if (r.board & kn) != step.filled & kn:
                    continue
            pts = e.points + r.points
            old = out.get(r.board)
            if old is None or (old.points, old.agree) < (pts, e.agree):
                t_c = step.t1 if step is not None else e.t_clear
                out[r.board] = _Entry(pts, e.path + [(a, r)], _cleared(r), t_c, e.agree, e.start)
    return out


def _trim(entries: dict) -> dict:
    if len(entries) <= MAX_BOARDS:
        return entries
    keep = sorted(entries.items(), key=lambda kv: (-kv[1].agree, -kv[1].points))[:MAX_BOARDS]
    return dict(keep)


def reconstruct_from_tray(frames: list[FrameObs], duration: float | None = None) -> Game | None:
    log = read_tray(frames)
    if log.start is None or not log.refills:
        return None
    steps = _steps(frames, log)
    t_start = log.refills[0][0]
    t_first = steps[0].mv.t_pick if steps else frames[-1].t
    known, board0 = _reading(frames, t_start, t_first)
    if bin(known).count("1") < MIN_KNOWN_RESYNC:
        return None
    base = _settled(frames, t_first) if steps else None
    if base is None:
        base = next((fo.obs.meta.get("score") for fo in frames if fo.obs.meta.get("score") is not None), None)

    # cells not seen at the start: try every way they could be, the first moves decide
    hidden = [i for i in range(64) if not known >> i & 1]
    combos = [0]
    if len(hidden) <= MAX_UNSEEN_START:
        for i in hidden:
            combos = combos + [c | (1 << i) for c in combos]
    entries = {board0 | c: _Entry(0, [], start=board0 | c) for c in combos}
    unresolved: list[dict] = []
    resync: dict[int, int] = {}       # move index -> board the tracking restarted from
    deferred: dict | None = None      # entries before a move the board couldn't settle

    for k, st in enumerate(steps):
        if any((b & st.known) == st.filled for b in entries):
            # the board still shows the position before this move (no still frame
            # after the placement): it says nothing about where the piece went
            nxt = _fits(entries, st.mv.piece, None)
        else:
            nxt = _fits(entries, st.mv.piece, st)
            if not nxt and deferred is None:
                # board not readable yet: keep every placement, the next move decides
                deferred = entries
                nxt = _fits(entries, st.mv.piece, None)
            elif not nxt:
                # still contradicts: mark the move(s) unexplained and restart from what is seen
                old_board, old = max(deferred.items(), key=lambda kv: kv[1].points)
                new_board = st.filled | (old_board & ~st.known)
                unresolved.append({"move_index": k - 1, "t_before": round(steps[k - 1].mv.t_pick, 3),
                                   "t_after": round(st.t1, 3), "known_cells": bin(st.known).count("1")})
                resync[k] = new_board
                nxt = {new_board: _Entry(old.points, old.path + [None, None], start=old.start)}
                deferred = None
            else:
                deferred = None
        # the counter at rest must show the points so far (this move may not be counted yet)
        if st.totals and base is not None:
            ok = {b: e for b, e in nxt.items()
                  if {base + e.points, base + e.points - _last_points(e)} & st.totals}
            if ok:
                nxt = ok
            for e in nxt.values():
                e.agree += (base + e.points) in st.totals
        entries = _trim(nxt)

    plateaus = _plateaus(frames)
    end_score = plateaus[-1][2] if plateaus else None
    pool = entries
    if end_score is not None and base is not None:
        exact = {b: e for b, e in entries.items() if e.points + base == end_score}
        pool = exact or entries
    _, best = max(pool.items(), key=lambda kv: (kv[1].points, kv[1].agree))
    return _build_game(frames, log, steps, best, list(pool.values()), resync, unresolved, duration, best.start)


def _last_points(e: _Entry) -> int:
    last = e.path[-1] if e.path else None
    return last[1].points if last else 0


def _build_game(frames, log, steps, best, pool, resync, unresolved, duration, board0) -> Game:
    positions: list[Position] = []
    moves: list[Move | None] = []
    board = board0
    for k, st in enumerate(steps):
        mv = st.mv
        tray = list(mv.tray)
        disabled = _disabled(frames, mv.t_free if mv.t_free is not None else mv.t_pick, mv.t_pick)
        t0 = mv.t_free if mv.t_free is not None else mv.t_pick
        positions.append(Position(board, tray, t0, mv.t_pick, [mv.t_pick if i == mv.slot else None for i in range(3)],
                                  disabled))
        step = best.path[k] if k < len(best.path) else None
        if step is None:
            moves.append(None)
            board = resync.get(k, board)
            continue
        a, r = step
        alts = len({(e.path[k][0] if k < len(e.path) and e.path[k] else None) for e in pool})
        moves.append(Move(k, mv.slot, mv.piece, a, mv.t_pick, r.lines, r.points, alternatives=alts))
        board = r.board
    # the position the recording ends in (a piece still in hand counts as unplayed)
    t_last = steps[-1].mv.t_placed if steps else log.start
    t_end = frames[-1].t if frames else t_last
    positions.append(Position(board, list(log.final_tray), t_last, t_end,
                              [None, None, None], _disabled(frames, t_last, t_end)))
    for u in unresolved:
        i = u["move_index"]
        u["from_index"] = i
        u["board_before"] = board_to_grid(positions[i].board)
        u["board_after"] = board_to_grid(positions[min(i + 1, len(positions) - 1)].board)
    ending, note = _ending(positions, frames, [])
    seen = []
    for _, tr in log.refills:
        for p in tr:
            if p is not None and p not in seen:
                seen.append(p)
    game = Game(positions, moves, unresolved, ending, note, duration, dropped=0, seen_shapes=seen)
    game.score_check = _score_check(game, steps, frames)
    game.score_check["put_backs"] = log.put_backs
    return game


def _score_check(game: Game, steps: list[_Step], frames: list[FrameObs]) -> dict:
    """Compare every move's running total with the counter at rest after it.

    A move is a checkpoint when the counter stood still between its board and
    the next placement. Its total (or the one before it, if the counter had
    not started yet) must be among those values. After an unexplained move
    the difference is the points it hid, and counting resumes from the screen.
    """
    plateaus = _plateaus(frames)
    first_move = steps[0].mv.t_pick if steps else 0.0
    before = [v for a, b, v in plateaus if a < first_move]
    base = before[-1] if before else (plateaus[0][2] if plateaus else None)
    out = {"checkpoints": 0, "first": base, "last": plateaus[-1][2] if plateaus else None,
           "on_screen": None, "reconstructed": 0, "mismatches": [], "gaps": []}
    if base is None or out["last"] is None:
        return out
    out["on_screen"] = out["last"] - base
    total, prev, gap_from = base, base, None
    for k, (m, st) in enumerate(zip(game.moves, steps)):
        if m is None:
            gap_from = k if gap_from is None else gap_from
            continue
        out["reconstructed"] += m.points
        prev, total = total, total + m.points
        if not st.totals:
            continue
        if gap_from is not None:
            seen = max(st.totals)
            out["gaps"].append({"t_before": round(steps[gap_from].mv.t_pick, 3), "t_after": round(st.t1, 3),
                                "points": seen - total})
            total, gap_from = seen, None
            continue
        out["checkpoints"] += 1
        if total in st.totals or prev in st.totals:
            continue
        seen = min(st.totals, key=lambda v: abs(v - total))
        out["mismatches"].append({"t_before": round(m.t, 3), "t_after": round(st.t1, 3), "moves": 1,
                                  "reconstructed": total - prev, "on_screen": seen - prev})
        m.score_conflict = True       # never blame a move the score contradicts
        total = seen
    return out


def _disabled(frames: list[FrameObs], t0: float, t1: float) -> list[bool]:
    """Slots shown greyed out (no room for the piece) while the board was at rest."""
    seen = [0, 0, 0]
    dis = [0, 0, 0]
    for fo in frames:
        if fo.t < t0:
            continue
        if fo.t > t1:
            break
        for i, sl in enumerate(fo.obs.slots):
            if sl.state in ("active", "disabled"):
                seen[i] += 1
                dis[i] += sl.state == "disabled"
    return [seen[i] > 0 and dis[i] * 2 > seen[i] for i in range(3)]
