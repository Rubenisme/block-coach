"""Turn per-frame observations into a sequence of positions and moves.

``reconstruct`` follows the tray, the score and the board together (see
``tracking``). What follows here is the fallback for footage where the tray
can't be followed, plus the data classes and the ending check both use:

1. Frames whose 64 cells were all read form *candidate positions*: runs of
   frames with the same board. A slot's piece is the piece seen there while
   the board was unchanged (a dragged piece's slot looks empty, so the tray
   is the union of what was seen).
2. Some candidates are misreads, mostly a dragged piece that happened to line
   up with the grid. Such a candidate is usually reachable by a legal move
   but leads nowhere. So the chosen sequence is the best-scoring chain of
   candidates in which each step is explained by zero, one or two legal
   moves (``_link``). Steps no legal move explains become *unresolved*.
3. When the tray of a position was never read (typically a refill the
   player used immediately), the piece is inferred from the board change.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace

import numpy as np

from ..engine.board import LINE_MASKS, Piece, apply_move, board_to_grid, has_move, placement_arrays
from ..engine.pieces import CATALOGUE
from ..engine.search import _expand
from ..vision.video import FrameObs

U = np.uint64
MIN_STABLE_FRAMES = 3
MIN_SLOT_FRAMES = 3     # a tray piece must be read this often (sparkles look like dots)
WINDOW = 8            # how many candidates back a link may reach
TWO_MOVE_WINDOW = 4
BREAK_PENALTY = 6.0


@dataclass
class Position:
    board: int
    tray: list[Piece | None]
    t_start: float
    t_end: float
    slot_last_seen: list[float | None]
    disabled: list[bool]
    synthetic: bool = False
    tray_seen: bool = True         # False when the tray was inferred / never read
    suspect: float = 0.0           # share of frames with cells covering grid lines
    unread: list = field(default_factory=lambda: [False] * 3)  # slot neither read as a piece nor as empty
    known: int = (1 << 64) - 1     # cells actually seen; the rest of ``board`` is filled in by the moves

    @property
    def full(self) -> bool:
        return self.known == (1 << 64) - 1

    @property
    def weight(self) -> float:
        if not self.full:
            # pieced together during a drag: only worth using as a bridge
            # between boards that could not be linked otherwise
            return -0.05 - 0.01 * (64 - bin(self.known).count("1"))
        return 1.0 + min(self.t_end - self.t_start, 2.0) - 0.8 * self.suspect

    def to_json(self) -> dict:
        return {
            "board": board_to_grid(self.board),
            "tray": [p.to_ascii().split("\n") if p else None for p in self.tray],
            "disabled": self.disabled,
            "t_start": round(self.t_start, 3),
            "t_end": round(self.t_end, 3),
            "synthetic": self.synthetic,
            "tray_seen": self.tray_seen,
            "unread": self.unread,
        }


@dataclass
class Move:
    index: int            # position index the move starts from
    slot: int             # -1 when the piece was inferred, not seen in the tray
    piece: Piece
    anchor: tuple[int, int]
    t: float              # last moment the piece was seen in its slot
    lines: int
    points: int
    alternatives: int = 1   # distinct move sequences that explain this step's board change
    inferred: bool = False  # piece deduced from the board change, never seen in the tray

    score_conflict: bool = False  # the on-screen score disagrees with the moves around this one

    @property
    def uncertain(self) -> bool:
        """The footage fits more than one order or placement, or the score contradicts it."""
        return self.alternatives > 1 or self.score_conflict

    def to_json(self) -> dict:
        return {
            "index": self.index,
            "slot": self.slot,
            "piece": self.piece.to_ascii().split("\n"),
            "anchor": list(self.anchor),
            "t": round(self.t, 3),
            "lines": self.lines,
            "points": self.points,
            "inferred": self.inferred,
            "uncertain": self.uncertain,
            "score_conflict": self.score_conflict,
        }


@dataclass
class Game:
    positions: list[Position]
    moves: list[Move | None]     # moves[i] goes from positions[i] to positions[i+1]
    unresolved: list[dict]
    ending: str                  # "game_over" | "playable" | "unreadable"
    ending_note: str = ""
    duration: float | None = None
    dropped: int = 0             # candidate positions discarded as misreads
    seen_shapes: list = field(default_factory=list)
    score_check: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return {
            "positions": [p.to_json() for p in self.positions],
            "moves": [m.to_json() if m else None for m in self.moves],
            "unresolved": self.unresolved,
            "ending": self.ending,
            "ending_note": self.ending_note,
            "dropped": self.dropped,
            "score_check": self.score_check,
        }


# --------------------------------------------------------------------------
# Candidate positions
# --------------------------------------------------------------------------

FULL = (1 << 64) - 1
MIN_KNOWN_FRAME = 40    # cells a frame must read with confidence to be used at all
MIN_KNOWN_RUN = 56      # cells a stretch must cover to become a candidate position
PERSIST = 3             # frames a board change must last (shorter: a flicker or a drag artefact)
STRETCH_GAP = 0.5       # seconds without a usable partial frame that end a stretch


def _frame_reading(fo: FrameObs) -> tuple[int, int] | None:
    """(known, filled) for a frame, or None if too little of the board is readable."""
    o = fo.obs
    known = getattr(o, "known", 0)
    if not known and o.board is not None:
        known = FULL                       # readings made before partial boards existed
    filled = getattr(o, "filled", 0) if known != FULL or o.board is None else o.board
    if bin(known).count("1") < MIN_KNOWN_FRAME:
        return None
    return known, filled & known


class _Stretch:
    """Frames that agree on every cell both read: one resting board, partly hidden at times."""

    def __init__(self):
        self.frames: list[FrameObs] = []
        self.seen = np.zeros(64, np.int32)      # frames that read each cell
        self.on = np.zeros(64, np.int32)        # ... and found it filled

    @staticmethod
    def _bits(x: int) -> np.ndarray:
        return np.array([(x >> i) & 1 for i in range(64)], dtype=bool)

    def add(self, fo: FrameObs, known: int, filled: int) -> None:
        self.frames.append(fo)
        k, f = self._bits(known), self._bits(filled)
        self.seen += k
        self.on += k & f

    def board(self) -> tuple[int, int]:
        """(known, filled): cells read at all, filled by majority."""
        known = filled = 0
        for i in range(64):
            if self.seen[i]:
                known |= 1 << i
                if 2 * self.on[i] > self.seen[i]:
                    filled |= 1 << i
        return known, filled

    def conflicts(self, known: int, filled: int) -> int:
        k, f = self.board()
        return known & k & (filled ^ f)


def _position_from(run: list[FrameObs], known: int, filled: int) -> Position:
    """A candidate position from a run of frames showing one resting board."""
    counts: list[Counter] = [Counter(), Counter(), Counter()]
    last: list[float | None] = [None, None, None]
    disabled = [False, False, False]
    empty_seen = [0, 0, 0]
    for fo in run:
        for i, sl in enumerate(fo.obs.slots):
            if sl.state == "empty":
                empty_seen[i] += 1
            if sl.piece is not None and sl.state in ("active", "disabled"):
                counts[i][sl.piece] += 1
                last[i] = fo.t
                disabled[i] = sl.state == "disabled"
    tray: list[Piece | None] = [None, None, None]
    for i in range(3):
        if counts[i]:
            piece, k = counts[i].most_common(1)[0]
            if k >= MIN_SLOT_FRAMES:
                tray[i] = piece
            else:
                last[i] = None
    suspect = sum(1 for fo in run if fo.obs.meta.get("suspect", 0) > 0) / len(run)
    unread = [tray[i] is None and empty_seen[i] < MIN_SLOT_FRAMES for i in range(3)]
    return Position(filled, tray, run[0].t, run[-1].t, last, disabled, suspect=suspect,
                    unread=unread, known=known)


def _full_positions(frames: list[FrameObs]) -> list[Position]:
    """Runs of frames that read the whole board identically."""
    runs: list[list[FrameObs]] = []
    run: list[FrameObs] = []
    for fo in frames:
        b = fo.obs.board
        if b is not None and _has_full_line(b):
            b = None          # a clear animation, never a resting position
        if b is None:
            if run:
                runs.append(run)
            run = []
            continue
        if run and run[-1].obs.board != b:
            runs.append(run)
            run = []
        run.append(fo)
    if run:
        runs.append(run)
    out: list[Position] = []
    for run in runs:
        if len(run) < MIN_STABLE_FRAMES:
            continue
        p = _position_from(run, FULL, run[0].obs.board)
        if out and out[-1].board == p.board:
            _merge(out[-1], p)
        else:
            out.append(p)
    return out


def _partial_positions(frames: list[FrameObs]) -> list[Position]:
    """Boards pieced together from frames where a dragged piece hides some cells.

    Only frames that could not be read completely are used here, so this
    adds positions inside drags without changing the fully read ones.
    Frames that agree on every cell both see form one stretch; a change
    that lasts PERSIST frames starts a new one.
    """
    stretches: list[_Stretch] = []
    cur, pending = _Stretch(), []
    last_t = None
    for fo in frames:
        r = _frame_reading(fo)
        if r is None or r[0] == FULL:
            continue
        if last_t is not None and fo.t - last_t > STRETCH_GAP and cur.frames:
            stretches.append(cur)
            cur, pending = _Stretch(), []
        last_t = fo.t
        known, filled = r
        if not cur.frames or not cur.conflicts(known, filled):
            cur.add(fo, known, filled)
            pending = []
            continue
        pending.append((fo, known, filled))
        if len(pending) >= PERSIST:
            stretches.append(cur)
            cur = _Stretch()
            for q in pending:
                if cur.frames and cur.conflicts(q[1], q[2]):
                    cur = _Stretch()
                cur.add(*q)
            pending = []
    if cur.frames:
        stretches.append(cur)
    out = []
    for st in stretches:
        if len(st.frames) < MIN_STABLE_FRAMES:
            continue
        known, filled = st.board()
        if bin(known).count("1") < MIN_KNOWN_RUN or _has_full_line(filled, known):
            continue
        out.append(_position_from(st.frames, known, filled))
    return out


def candidate_positions(frames: list[FrameObs]) -> list[Position]:
    """Resting boards in time order: fully read ones, plus ones pieced together during drags.

    A piece being dragged hides the cells under it. When the player moves
    fast, the board is rarely fully visible between moves, so boards are
    also pieced together from the partly readable drag frames.
    """
    full = _full_positions(frames)
    partial = _partial_positions(frames)
    # a partial board seen while a full one is already known adds nothing
    partial = [p for p in partial
               if not any(f.t_start <= p.t_end and p.t_start <= f.t_end for f in full)]
    return sorted(full + partial, key=lambda p: p.t_start)


SCORE_SETTLE = 0.3   # seconds the counter must stand still before a reading counts
SCORE_DWELL = 0.4    # a board must be visible this long before its score is trusted


def _score_at(frames: list[FrameObs], ts: np.ndarray, t: float) -> int | None:
    """The score shown at time t, if it had not changed for SCORE_SETTLE seconds."""
    hi = int(np.searchsorted(ts, t, side="right"))
    window = [f.obs.meta.get("score") for f in frames[np.searchsorted(ts, t - SCORE_SETTLE):hi]]
    window = [v for v in window if v is not None]
    return window[-1] if len(window) >= 3 and len(set(window)) == 1 else None


def score_check(game: "Game", frames: list[FrameObs]) -> dict:
    """Compare the reconstructed moves' points with the score on screen.

    After a move the counter waits up to about a second, then counts the
    cells one by one and then the line points, which can overlap the next
    move. So the score is only compared at checkpoints: real positions whose
    board stayed visible for SCORE_DWELL seconds, read at the end with the
    counter at rest. There it must equal the first checkpoint's score plus
    the points of every move in between. Across an unexplained gap the
    difference is the points the gap hid, and the check carries on from the
    screen value; after a mismatch it does the same, so each error shows once.
    """
    ts = np.array([f.t for f in frames])
    checks = []
    for i, p in enumerate(game.positions):
        if p.synthetic or p.t_end - p.t_start < SCORE_DWELL:
            continue
        v = _score_at(frames, ts, p.t_end)
        if v is not None:
            checks.append((i, p, v))
    out = {"checkpoints": len(checks), "first": None, "last": None, "on_screen": None,
           "reconstructed": 0, "mismatches": [], "gaps": []}
    if len(checks) < 2:
        return out
    out["first"], out["last"] = checks[0][2], checks[-1][2]
    out["on_screen"] = out["last"] - out["first"]
    for (i, a, va), (j, b, vb) in zip(checks, checks[1:]):
        between = game.moves[i:j]
        delta = vb - va
        if any(m is None for m in between):
            out["gaps"].append({"t_before": round(a.t_end, 3), "t_after": round(b.t_end, 3),
                                "points": delta - sum(m.points for m in between if m)})
            out["reconstructed"] += sum(m.points for m in between if m)
            continue
        pts = sum(m.points for m in between)
        out["reconstructed"] += pts
        if pts != delta:
            out["mismatches"].append({"t_before": round(a.t_end, 3), "t_after": round(b.t_end, 3),
                                      "moves": len(between), "reconstructed": pts, "on_screen": delta})
            for m in between:
                m.score_conflict = True     # never blame a move the score contradicts
    return out


def _has_full_line(board: int, known: int = (1 << 64) - 1) -> bool:
    """A line seen completely filled: only shown during the clear animation."""
    return any(board & m == m and known & m == m for m in LINE_MASKS)


def _merge(a: Position, b: Position) -> None:
    """Fold b (same board, later) into a."""
    a.t_end = max(a.t_end, b.t_end)
    for i in range(3):
        if b.tray[i] is not None:
            if a.tray[i] is None:
                a.tray[i] = b.tray[i]
            a.slot_last_seen[i] = b.slot_last_seen[i]
            a.disabled[i] = b.disabled[i]
        a.unread[i] = a.unread[i] and b.unread[i] and a.tray[i] is None
    a.suspect = min(a.suspect, b.suspect)


# --------------------------------------------------------------------------
# Linking positions with legal moves
# --------------------------------------------------------------------------

def _anchor(piece: Piece, pj: int) -> tuple[int, int]:
    a = placement_arrays(piece)[0][pj]
    return int(a[0]), int(a[1])


MAX_PATHS = 16   # matching end states examined per branch when checking ambiguity


class LinkPath(list):
    """Moves explaining one board change; ``alternatives`` counts distinct sequences that fit."""

    def __init__(self, steps=(), alternatives: int = 1, end: int | None = None):
        super().__init__(steps)
        self.alternatives = alternatives
        self.end = end          # the board after the moves (fills in a partly seen target)


def _fits_visible_tray(a: Position, b: Position, steps) -> bool:
    """False if b's tray contradicts the path.

    Before a refill, a played slot stays empty and an untouched slot keeps
    its piece. An unread slot proves nothing either way.

    Without a refill, a played slot stays empty, so any piece seen there
    (the same shape, or a different one) contradicts the path; the caller
    then looks for a longer explanation or leaves the step unresolved. Only
    that direction is checked: an empty slot the path did not use may just
    be a piece being dragged. Once a's tray has been used up, the game
    refills the slots, so they prove nothing.
    """
    if not b.tray_seen:
        return True
    used = {slot for slot, *_ in steps if slot >= 0}
    if used >= {i for i, p in enumerate(a.tray) if p is not None}:
        return True   # tray emptied: b's slots may hold a refill
    if any(b.tray[slot] is not None for slot in used):
        return False
    # an untouched piece cannot change shape before a refill
    return not any(a.tray[s] is not None and b.tray[s] is not None and a.tray[s] != b.tray[s]
                   for s in range(3) if s not in used)


def _link(a: Position, b: Position, shapes: list[Piece], max_moves: int = 2):
    """Return a list of (slot, piece, anchor) explaining a -> b, or None.

    An empty list means both show the same board. Pieces come from a's tray;
    once that is used up (refill) or was never read, at most one piece is
    inferred from ``shapes`` (slot -1). a's board must be complete; b may be
    partly seen (b.known), and then only the seen cells have to match.
    """
    known = U(b.known)
    target = U(b.board & b.known)
    if (a.board & b.known) == b.board & b.known:
        return LinkPath([], end=a.board)
    avail0 = [(i, p) for i, p in enumerate(a.tray) if p is not None]
    # branch: (boards, steps, avail, inferred_used)
    branches = [(np.array([a.board], dtype=U), [], avail0, False)]
    for depth in range(1, max_moves + 1):
        new = []
        hits = []
        for boards, steps, avail, inferred in branches:
            if avail:
                opts = avail
            elif inferred:
                continue
            else:
                opts = [(-1, sh) for sh in shapes]
            for slot, piece in opts:
                si, pj, nb, _ = _expand(boards, piece)
                if len(nb) == 0:
                    continue
                st = steps + [(slot, piece, si, pj)]
                k = np.nonzero((nb & known) == target)[0]
                if len(k):
                    hits.extend((st, int(kk)) for kk in k[:MAX_PATHS])
                    continue
                if depth < max_moves:
                    _, keep = np.unique(nb, return_index=True)
                    st[-1] = (slot, piece, si[keep], pj[keep])
                    rest = [x for x in avail if x[0] != slot] if slot >= 0 else []
                    new.append((nb[keep], st, rest, inferred or slot < 0))
        hits = [h for h in hits if _fits_visible_tray(a, b, h[0])]
        if hits:
            def score(h):
                # prefer moves whose slot is empty afterwards (identical pieces)
                st, _ = h
                return sum(1 for slot, *_ in st if slot >= 0 and b.tray[slot] is not None)
            def walk(h):
                st, kk = h
                path = []
                for slot, piece, si, pj in reversed(st):
                    path.append((slot, piece, _anchor(piece, int(pj[kk]))))
                    kk = int(si[kk])
                return list(reversed(path))

            # Different (piece, anchor) sequences mean the footage does not
            # say which order the player used. Identical pieces in different
            # slots are the same sequence.
            variants = {tuple((piece, anchor) for _, piece, anchor in walk(h)) for h in hits}
            path = walk(min(hits, key=score))
            end = a.board
            for _, piece, anchor in path:
                end = apply_move(end, piece, anchor).board
            return LinkPath(path, alternatives=len(variants), end=end)
        branches = new
    return None


# --------------------------------------------------------------------------
# Choosing the chain
# --------------------------------------------------------------------------

def reconstruct(frames: list[FrameObs], duration: float | None = None) -> Game:
    """The tray, score and board together (``tracking``); boards alone when no tray can be followed."""
    from .tracking import reconstruct_from_tray
    game = reconstruct_from_tray(frames, duration)
    return game if game is not None else reconstruct_boards(frames, duration)


def reconstruct_boards(frames: list[FrameObs], duration: float | None = None) -> Game:
    """Fallback: chain resting boards with legal moves, without following the tray."""
    cands = candidate_positions(frames)
    seen = []
    for p in cands:
        for s in p.tray:
            if s is not None and s not in seen:
                seen.append(s)
    shapes = seen + [s for s in CATALOGUE if s not in seen]

    n = len(cands)
    if n == 0:
        return Game([], [], [], "unreadable", "No readable board in this recording.", duration)

    # A partly seen candidate gets its hidden cells from the moves that lead
    # to it, so its full board depends on the chain: completed[i] is the board
    # along the best chain ending at i. Chains start and restart only on
    # fully seen boards.
    completed: list[int | None] = [c.board if c.full else None for c in cands]
    cache: dict[tuple, object] = {}

    def view(j: int) -> Position:
        c = cands[j]
        return c if c.full else replace(c, board=completed[j], known=FULL)

    # distances count fully read boards only, so inserting partial ones
    # never pushes real neighbours out of reach
    rank = np.cumsum([1 if c.full else 0 for c in cands])

    def link(j, i):
        key = (j, i, completed[j])
        if key not in cache:
            gap = max(1, int(rank[i] - rank[j]) + (0 if cands[j].full else 1))
            cache[key] = _link(view(j), cands[i], shapes,
                               max_moves=3 if gap <= 2 else (2 if gap <= TWO_MOVE_WINDOW else 1))
        return cache[key]

    best = np.full(n, -np.inf)
    prev = np.full(n, -1)
    broken = np.zeros(n, bool)
    for i in range(n):
        w = cands[i].weight
        if cands[i].full:
            best[i] = w - (BREAK_PENALTY if i > 0 else 0.0)   # start a chain here
        lo = i
        while lo > 0 and rank[i] - rank[lo - 1] < WINDOW + (0 if cands[i].full else 1):
            lo -= 1
        for j in range(lo, i):
            if completed[j] is None or best[j] + w <= best[i]:
                continue
            lk = link(j, i)
            if lk is not None:
                best[i], prev[i], broken[i] = best[j] + w, j, False
                if not cands[i].full:
                    completed[i] = lk.end if lk.end is not None else completed[j]
        if prev[i] < 0 and i > 0 and cands[i].full:
            # nothing links: continue from the best recent chain with a break
            j = int(np.argmax(best[lo:i])) + lo
            best[i], prev[i], broken[i] = best[j] + w - BREAK_PENALTY, j, True

    # end at the best chain end, preferring later ends on ties
    end = int(max(range(n), key=lambda k: (best[k], k)))
    chain = []
    k = end
    while k >= 0:
        chain.append(k)
        k = int(prev[k])
    chain.reverse()

    positions: list[Position] = []
    moves: list[Move | None] = []
    unresolved = []
    for idx, ci in enumerate(chain):
        c = cands[ci]
        pos = c if c.full else replace(c, board=completed[ci], tray=list(c.tray),
                                       slot_last_seen=list(c.slot_last_seen), disabled=list(c.disabled),
                                       unread=list(c.unread))
        if idx == 0:
            positions.append(pos)
            continue
        cur = positions[-1]
        lk = None if broken[ci] else link(chain[idx - 1], ci)
        if lk is None:
            unresolved.append({
                "from_index": len(positions) - 1,
                "t_before": round(cur.t_end, 3),
                "t_after": round(pos.t_start, 3),
                "board_before": board_to_grid(cur.board),
                "board_after": board_to_grid(pos.board),
            })
            moves.append(None)
            positions.append(pos)
            continue
        if not lk:
            _merge(cur, pos)
            continue
        _append_link(positions, moves, lk, pos)

    later = [c for c in cands[end + 1:] if positions[-1].board & c.known != c.board & c.known]
    ending, note = _ending(positions, frames, later)
    game = Game(positions, moves, unresolved, ending, note, duration,
                dropped=n - len(chain), seen_shapes=seen)
    game.score_check = score_check(game, frames)
    return game


def _append_link(positions: list[Position], moves: list, lk: list, pos: Position) -> None:
    """Append the moves of one link (and synthetic in-between positions)."""
    # Inferred pieces belong to a refilled tray that was never read; they sit
    # in the slots that are empty in the next readable position.
    inferred = [k for k, (slot, _, _) in enumerate(lk) if slot < 0]
    free = [q for q in range(3) if pos.tray[q] is None]
    slot_of = {}
    if inferred and len(inferred) <= len(free):
        for k, q in zip(inferred, free):
            slot_of[k] = q
    refill = list(pos.tray)
    for k, q in slot_of.items():
        refill[q] = lk[k][1]

    src = positions[-1]
    board, tray = src.board, list(src.tray)
    if not any(tray) and slot_of:
        src.tray = list(refill)
        src.tray_seen = False
        tray = list(refill)
    for k, (slot, piece, anchor) in enumerate(lk):
        src = positions[-1]
        r = apply_move(board, piece, anchor)
        real_slot = slot if slot >= 0 else slot_of.get(k, -1)
        t = (src.slot_last_seen[slot] if slot >= 0 else None) or src.t_end
        moves.append(Move(len(positions) - 1, real_slot, piece, anchor, t, r.lines, r.points,
                          alternatives=getattr(lk, "alternatives", 1), inferred=slot < 0))
        if real_slot >= 0:
            tray[real_slot] = None
        board = r.board
        if k < len(lk) - 1:
            if not any(tray):
                tray = list(refill) if slot_of else [None, None, None]
            mid = Position(board, list(tray), t, pos.t_start,
                           [None, None, None], [False] * 3, synthetic=True,
                           tray_seen=False)
            positions.append(mid)
    positions.append(pos)


def _ending(positions: list[Position], frames: list[FrameObs],
            later: list[Position] = ()) -> tuple[str, str]:
    """How the recording ends. "game_over" and "playable" are only claimed when certain.

    later: stable boards after the chosen end that no legal move explains.
    """
    if not positions:
        return "unreadable", "No readable board in this recording."
    last = positions[-1]
    pieces = [p for p in last.tray if p is not None]
    if not pieces:
        return "unreadable", "The tray at the end could not be read."
    if not any(has_move(last.board, p) for p in pieces):
        if any(last.unread):
            return "unreadable", ("No piece seen in the tray fits, but a tray slot could not be "
                                  "read, so this may not be game over.")
        return "game_over", "No piece left in the tray fits on the board."
    if later:
        return "unreadable", (f"A later board (at {later[0].t_start:.1f} s) could not be explained "
                              f"by legal moves, so the last position may be out of date.")
    last_read = max((f.t for f in frames if f.obs.board is not None), default=0.0)
    tail = [f for f in frames if f.t > last_read]
    if len(tail) > max(10, 0.05 * len(frames)):
        return "unreadable", ("The recording ends with frames that could not be read "
                              "while a move was still possible.")
    return "playable", "The recording ends in a position where a move is still possible."
