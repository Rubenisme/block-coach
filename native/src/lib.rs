//! Monte Carlo games for Block Coach. Python supplies trays, scoring and shapes.
//! Keep search order and tie-breaking consistent with engine/search.py.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};

const COL0: u64 = 0x0101_0101_0101_0101;
const COL7: u64 = COL0 << 7;
const LOW56: u64 = (1 << 56) - 1;
const TRAY: usize = 3;
/// In the order of Python's `itertools.permutations`.
const ORDERS: [[usize; TRAY]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

/// Everything Python decides. The field order matches `_Config` in `engine/native.py`.
#[repr(C)]
pub struct Config {
    shapes: *const u64, // masks with the piece in the top-left corner
    n_shapes: usize,
    hard: *const u64,
    n_hard: usize,
    room: u64, // the shape whose free anchors are counted, up to room_cap
    scoring: Scoring,
}

/// Matches `_Scoring` in `engine/native.py`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Scoring {
    line_points: [i32; 17],
    points_per_cell: i32,
    points_weight: f64,
    empty: f64,
    isolated: f64,
    transitions: f64,
    hard_fit: f64,
    room_weight: f64,
    room_cap: u32,
}

struct Shape {
    points: i32,
    masks: Vec<u64>, // the piece at every anchor, row by row
    shifts: Vec<u32>,
    anchors: u64,
}

impl Shape {
    fn new(mask: u64, points_per_cell: i32) -> Shape {
        let shifts: Vec<u32> = (0..64).filter(|i| mask >> i & 1 == 1).collect();
        let height = shifts.iter().map(|i| i / 8 + 1).max().expect("empty shape");
        let width = shifts.iter().map(|i| i % 8 + 1).max().expect("empty shape");
        let (mut masks, mut anchors) = (vec![], 0);
        for r in 0..=8 - height {
            for c in 0..=8 - width {
                masks.push(mask << (8 * r + c));
                anchors |= 1 << (8 * r + c);
            }
        }
        Shape {
            points: points_per_cell * shifts.len() as i32,
            masks,
            shifts,
            anchors,
        }
    }

    /// The anchors where this shape fits in the empty cells.
    #[inline]
    fn fits(&self, empty: u64) -> u64 {
        self.shifts
            .iter()
            .fold(self.anchors, |a, &s| a & empty >> s)
    }
}

struct Rules {
    scoring: Scoring,
    shapes: Vec<Shape>,
    hard: Vec<Shape>,
    room: Shape,
}

impl Rules {
    /// `heuristic.evaluate` for one board, adding in the same order so rounding matches.
    fn evaluate(&self, board: u64) -> f64 {
        let e = !board;
        let near_empty = (e >> 1 & !COL7) | (e << 1 & !COL0) | e << 8 | e >> 8;
        let transitions = ((board ^ board >> 1) & !COL7).count_ones()
            + ((board ^ board >> 8) & LOW56).count_ones();
        let hard = self.hard.iter().filter(|s| s.fits(e) != 0).count();
        let room = self.room.fits(e).count_ones().min(self.scoring.room_cap);
        let mut total = 0.0;
        total += self.scoring.empty * e.count_ones() as f64;
        total += self.scoring.isolated * (e & !near_empty).count_ones() as f64;
        total += self.scoring.transitions * transitions as f64;
        total += self.scoring.hard_fit * hard as f64;
        total += self.scoring.room_weight * room as f64;
        total
    }
}

/// Clears full rows and columns at once. Returns the board and how many there were.
#[inline]
fn clear_lines(b: u64) -> (u64, usize) {
    let mut rows = b & b >> 1;
    rows &= rows >> 2;
    rows &= rows >> 4 & COL0; // the first cell of every full row
    let mut cols = b & b >> 8;
    cols &= cols >> 16;
    cols &= cols >> 32 & 0xFF; // the top cell of every full column
    if rows | cols == 0 {
        return (b, 0);
    }
    (
        b & !((rows * 0xFF) | (cols * COL0)),
        (rows.count_ones() + cols.count_ones()) as usize,
    )
}

/// A set of boards that is emptied by starting a new round.
struct Seen {
    slots: Vec<(u64, u32)>,
    round: u32,
    len: usize,
}

impl Seen {
    fn new() -> Seen {
        Seen {
            slots: vec![(0, 0); 1 << 12],
            round: 0,
            len: 0,
        }
    }

    fn clear(&mut self) {
        self.len = 0;
        self.round = self.round.wrapping_add(1);
        if self.round == 0 {
            self.slots.fill((0, 0));
            self.round = 1;
        }
    }

    /// True if the board was not there yet.
    fn insert(&mut self, board: u64) -> bool {
        if self.len * 2 > self.slots.len() {
            let bigger = vec![(0, 0); self.slots.len() * 4];
            let old = std::mem::replace(&mut self.slots, bigger);
            self.len = 0;
            for (b, round) in old {
                if round == self.round {
                    self.insert(b);
                }
            }
        }
        let last = self.slots.len() - 1;
        let mut i =
            ((board ^ board >> 31).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & last;
        while self.slots[i].1 == self.round {
            if self.slots[i].0 == board {
                return false;
            }
            i = (i + 1) & last;
        }
        self.slots[i] = (board, self.round);
        self.len += 1;
        true
    }
}

#[derive(Clone, Copy)]
struct State {
    board: u64,
    points: i32,
}

#[derive(Clone, Copy)]
struct Best {
    placed: usize,
    value: f64,
    state: State,
}

struct Player<'a> {
    rules: &'a Rules,
    states: Vec<State>,
    next: Vec<State>,
    seen: Seen,
}

impl Player<'_> {
    /// Keeps the first line with the most pieces placed and, among those, the best value.
    fn consider(&self, best: &mut Option<Best>, placed: usize, state: State) {
        if best.is_some_and(|b| b.placed > placed) {
            return;
        }
        let value = self.rules.evaluate(state.board)
            + self.rules.scoring.points_weight * state.points as f64;
        if best.is_none_or(|b| (placed, value) > (b.placed, b.value)) {
            *best = Some(Best {
                placed,
                value,
                state,
            });
        }
    }

    /// `search_tray(..., group_first=False)`: the pieces placed and the state after them.
    fn best_line(&mut self, board: u64, tray: [usize; TRAY]) -> (usize, State) {
        let start = State { board, points: 0 };
        let mut best = None;
        let orders = ORDERS.map(|o| o.map(|i| tray[i]));
        for (n, order) in orders.iter().enumerate() {
            if orders[..n].contains(order) {
                continue; // the same shapes in the same order
            }
            self.states.clear();
            self.states.push(start);
            for (depth, &shape) in order.iter().enumerate() {
                let shape = &self.rules.shapes[shape];
                self.next.clear();
                self.seen.clear();
                for i in 0..self.states.len() {
                    let s = self.states[i];
                    let mut stuck = true;
                    for &mask in &shape.masks {
                        if s.board & mask != 0 {
                            continue;
                        }
                        stuck = false;
                        let (board, lines) = clear_lines(s.board | mask);
                        if self.seen.insert(board) {
                            let points =
                                s.points + shape.points + self.rules.scoring.line_points[lines];
                            self.next.push(State { board, points });
                        }
                    }
                    if stuck && depth > 0 {
                        self.consider(&mut best, depth, s);
                    }
                }
                std::mem::swap(&mut self.states, &mut self.next);
            }
            for i in 0..self.states.len() {
                self.consider(&mut best, TRAY, self.states[i]);
            }
        }
        best.map_or((0, start), |b| (b.placed, b.state))
    }

    /// Play the pre-dealt trays: (trays completed, points).
    fn play_out(&mut self, mut board: u64, trays: &[u32]) -> (i32, i32) {
        let mut points = 0;
        for (t, tray) in trays.chunks_exact(TRAY).enumerate() {
            let (placed, end) = self.best_line(
                board,
                [tray[0] as usize, tray[1] as usize, tray[2] as usize],
            );
            points += end.points;
            if placed < TRAY {
                return (t as i32, points);
            }
            board = end.board;
        }
        ((trays.len() / TRAY) as i32, points)
    }
}

fn play_all(
    rules: &Rules,
    boards: &[u64],
    trays: &[u32],
    n_games: usize,
    threads: usize,
    out: &mut [i32],
) {
    let per_game = trays.len() / n_games;
    let next = AtomicUsize::new(0);
    let work = || {
        let mut player = Player {
            rules,
            states: vec![],
            next: vec![],
            seen: Seen::new(),
        };
        let mut done = vec![];
        loop {
            let job = next.fetch_add(1, Ordering::Relaxed);
            if job >= boards.len() * n_games {
                return done;
            }
            let game = job % n_games;
            done.push((
                job,
                player.play_out(boards[job / n_games], &trays[game * per_game..][..per_game]),
            ));
        }
    };
    let results = std::thread::scope(|s| {
        let helpers: Vec<_> = (1..threads).map(|_| s.spawn(work)).collect();
        let mut all = work();
        for h in helpers {
            all.extend(h.join().expect("a simulation thread failed"));
        }
        all
    });
    for (job, (t, points)) in results {
        out[2 * job] = t;
        out[2 * job + 1] = points;
    }
}

/// Raised when the arguments below change, so Python never calls an older build wrongly.
#[no_mangle]
pub extern "C" fn blockcoach_abi() -> u32 {
    1
}

/// Plays every board on every game's trays. Returns 0, or 1 if something went wrong.
///
/// # Safety
/// The pointers must be valid: `n_boards` boards, `n_games * horizon * 3` shape numbers
/// in `trays`, and room for `n_boards * n_games * 2` numbers in `out`.
#[no_mangle]
pub unsafe extern "C" fn blockcoach_play_outs(
    cfg: *const Config,
    boards: *const u64,
    n_boards: usize,
    trays: *const u32,
    n_games: usize,
    horizon: usize,
    threads: usize,
    out: *mut i32,
) -> i32 {
    let run = || {
        let cfg = &*cfg;
        let slice = |p, n| std::slice::from_raw_parts::<u64>(p, n).iter();
        let rules = Rules {
            scoring: cfg.scoring,
            shapes: slice(cfg.shapes, cfg.n_shapes)
                .map(|&m| Shape::new(m, cfg.scoring.points_per_cell))
                .collect(),
            hard: slice(cfg.hard, cfg.n_hard)
                .map(|&m| Shape::new(m, 0))
                .collect(),
            room: Shape::new(cfg.room, 0),
        };
        play_all(
            &rules,
            std::slice::from_raw_parts(boards, n_boards),
            std::slice::from_raw_parts(trays, n_games * horizon * TRAY),
            n_games,
            threads.max(1),
            std::slice::from_raw_parts_mut(out, n_boards * n_games * 2),
        );
    };
    catch_unwind(AssertUnwindSafe(run)).is_err() as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clears_intersecting_lines_together() {
        let row = 0xff << 24;
        let col = COL0 << 6;
        assert_eq!(clear_lines(row | col | 1), (1, 2));
        assert_eq!(clear_lines(u64::MAX), (0, 16));
        assert_eq!(clear_lines(0xff0), (0xff0, 0));
    }
}
