use crate::bb::see_ge;
use crate::eval::{evaluate, NnueNet};
use crate::movegen::MoveList;
use crate::pos::{Move, Position, NONE, WHITE};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::Instant;

pub const DEFAULT_TT_ENTRIES: usize = 1 << 20;

pub struct AtomicTT {
    pub keys: Vec<AtomicU64>,
    pub data: Vec<AtomicU64>,
    pub mask: usize,
}

impl AtomicTT {
    pub fn new(entries: usize) -> Self {
        let size = entries.max(1024).next_power_of_two();
        let mut keys = Vec::with_capacity(size);
        let mut data = Vec::with_capacity(size);
        for _ in 0..size {
            keys.push(AtomicU64::new(0));
            data.push(AtomicU64::new(0));
        }
        Self { keys, data, mask: size - 1 }
    }

    pub fn clear(&self) {
        for i in 0..=self.mask {
            self.keys[i].store(0, Ordering::Relaxed);
            self.data[i].store(0, Ordering::Relaxed);
        }
    }

    #[inline(always)]
    pub fn probe(&self, hash: u64) -> Option<(Move, i32, i8, u8)> {
        let idx = (hash as usize) & self.mask;
        let d = self.data[idx].load(Ordering::Relaxed);
        let k = self.keys[idx].load(Ordering::Relaxed);
        if (k ^ d) == hash && d != 0 {
            let mv = Move((d & 0xFFFFF) as u32);
            let score = (((d >> 20) & 0xFFFFFF) as i32) - 100_000;
            let depth = ((d >> 44) & 0xFF) as i8;
            let flag = ((d >> 52) & 0xFF) as u8;
            Some((mv, score, depth, flag))
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn store(&self, hash: u64, mv: Move, score: i32, depth: i8, flag: u8) {
        let idx = (hash as usize) & self.mask;
        let sc_u = ((score + 100_000).clamp(0, 200_000)) as u64;
        let d = ((mv.0 & 0xFFFFF) as u64)
            | (sc_u << 20)
            | (((depth as u8) as u64) << 44)
            | ((flag as u64) << 52);
        self.data[idx].store(d, Ordering::Relaxed);
        self.keys[idx].store(hash ^ d, Ordering::Relaxed);
    }
}

pub struct Searcher<'a> {
    pub pos: &'a mut Position,
    pub net: &'a NnueNet,
    pub tt: &'a AtomicTT,
    pub killers: [[Move; 2]; 64],
    pub history: [[i32; 64]; 12],
    pub countermoves: [[Move; 64]; 12],
    pub corr_hist: Vec<i32>,
    pub eval_stack: [i32; 64],
    pub nodes: u64,
    pub max_nodes: u64,
    pub start_time: Instant,
    pub time_limit_ms: u128,
    pub stop: bool,
    pub global_stop: &'a AtomicBool,
    pub is_main: bool,
}

#[inline(always)]
const fn piece_val(p: usize) -> i32 {
    match p {
        0 | 6 => 100, 1 | 7 => 320, 2 | 8 => 330,
        3 | 9 => 500, 4 | 10 => 900, 5 | 11 => 10000, _ => 0,
    }
}

impl<'a> Searcher<'a> {
    #[inline(always)]
    fn check_limits(&mut self) {
        if self.global_stop.load(Ordering::Relaxed) {
            self.stop = true;
            return;
        }
        if self.max_nodes > 0 && self.nodes >= self.max_nodes {
            self.stop = true;
            if self.is_main { self.global_stop.store(true, Ordering::Relaxed); }
        } else if self.is_main && (self.nodes & 2047) == 0 && self.start_time.elapsed().as_millis() >= self.time_limit_ms {
            self.stop = true;
            self.global_stop.store(true, Ordering::Relaxed);
        }
    }

    pub fn quiescence(&mut self, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        self.nodes += 1;
        self.check_limits();
        if self.stop { return alpha; }

        let stand_pat = evaluate(self.pos, self.net);
        if stand_pat >= beta { return beta; }
        if stand_pat > alpha { alpha = stand_pat; }
        if ply >= 62 { return stand_pat; }

        let mut list = MoveList::new();
        self.pos.generate_moves(&mut list, true, Move::NULL, Move::NULL, Move::NULL, &self.history);
        let us = self.pos.side;

        for i in 0..list.len {
            let m = list.pick_best(i);
            if m == Move::NULL { continue; }
            let moved_p = self.pos.board[m.from()] as usize;
            let cap_p = self.pos.board[m.to()];
            if moved_p >= 12 || (moved_p < 6) != (us == WHITE) { continue; }
            if cap_p != NONE && (cap_p < 6) == (us == WHITE) { continue; }

            let cap_val = piece_val(cap_p as usize);

            if m.promo() == 0 && stand_pat + cap_val + 180 < alpha { continue; }
            if m.promo() == 0 && !see_ge(self.pos, m, 0) { continue; }

            let u = self.pos.make_move(m);
            if self.pos.in_check(us) {
                self.pos.unmake_move(m, u);
                continue;
            }
            let sc = -self.quiescence(-beta, -alpha, ply + 1);
            self.pos.unmake_move(m, u);

            if self.stop { return alpha; }
            if sc >= beta { return beta; }
            if sc > alpha { alpha = sc; }
        }
        alpha
    }

    pub fn alphabeta(&mut self, mut depth: i32, mut alpha: i32, beta: i32, ply: usize, allow_null: bool, excluded: Move, prev_p: usize, prev_to: usize) -> i32 {
        if ply > 0 && self.pos.is_repetition() { return 0; }

        let us = self.pos.side;
        let in_chk = self.pos.in_check(us);
        if in_chk && ply < 40 { depth += 1; }
        if depth <= 0 || ply >= 62 { return self.quiescence(alpha, beta, ply); }

        self.nodes += 1;
        self.check_limits();
        if self.stop { return alpha; }

        let mut tt_move = Move::NULL;
        let mut tt_score = 0;
        let mut tt_depth = 0i8;
        let mut tt_flag = 0u8;

        if excluded == Move::NULL {
            if let Some((mv, sc, d, fl)) = self.tt.probe(self.pos.hash) {
                tt_move = mv;
                tt_score = sc;
                tt_depth = d;
                tt_flag = fl;
                if (d as i32) >= depth && ply > 0 {
                    if fl == 1 { return sc; }
                    if fl == 2 && sc <= alpha { return alpha; }
                    if fl == 3 && sc >= beta { return beta; }
                }
            }
        }

        if excluded == Move::NULL && tt_move == Move::NULL && depth >= 4 && !in_chk {
            depth -= 1;
        }

        let raw_eval = if !in_chk { evaluate(self.pos, self.net) } else { 0 };
        let corr_idx = ((self.pos.hash >> 16) as usize) & 16383;
        let static_eval = if !in_chk {
            raw_eval + (self.corr_hist[corr_idx] / 64).clamp(-120, 120)
        } else {
            0
        };
        if ply < 64 { self.eval_stack[ply] = static_eval; }
        let improving = !in_chk && ply >= 2 && static_eval > self.eval_stack[ply - 2];

        // Razoring: если позиция безнадёжна на глубине 1-2, проверяем только взятия
        if excluded == Move::NULL && !in_chk && ply > 0 && depth <= 2 && alpha.abs() < 80000
            && static_eval + 320 * depth <= alpha
        {
            let r_sc = self.quiescence(alpha, beta, ply);
            if r_sc <= alpha {
                return r_sc;
            }
        }

        // Reverse Futility Pruning
        if excluded == Move::NULL && !in_chk && ply > 0 && depth <= 3 && beta.abs() < 80000 && static_eval - 115 * depth >= beta {
            return static_eval;
        }

        // Null Move Pruning
        if excluded == Move::NULL && allow_null && !in_chk && depth >= 3 && ply > 0 && static_eval >= beta {
            let old_ep = self.pos.ep;
            if old_ep != -1 { self.pos.hash ^= crate::pos::ZOBRIST.ep[old_ep as usize]; self.pos.ep = -1; }
            self.pos.side ^= 1;
            self.pos.hash ^= crate::pos::ZOBRIST.side;

            let null_sc = -self.alphabeta(depth - 3, -beta, -beta + 1, ply + 1, false, Move::NULL, 12, 0);

            self.pos.side ^= 1;
            self.pos.hash ^= crate::pos::ZOBRIST.side;
            if old_ep != -1 { self.pos.ep = old_ep; self.pos.hash ^= crate::pos::ZOBRIST.ep[old_ep as usize]; }

            if self.stop { return alpha; }
            if null_sc >= beta { return beta; }
        }

        // ProbCut
        if excluded == Move::NULL && !in_chk && depth >= 5 && ply > 0 && beta.abs() < 80000 {
            let pc_beta = beta + 190;
            let pc_depth = depth - 4;
            let mut caps = MoveList::new();
            self.pos.generate_moves(&mut caps, true, tt_move, Move::NULL, Move::NULL, &self.history);
            for i in 0..caps.len {
                let m = caps.pick_best(i);
                if m == Move::NULL { continue; }
                let moved_p = self.pos.board[m.from()] as usize;
                let cap_p = self.pos.board[m.to()];
                if moved_p >= 12 || (moved_p < 6) != (us == WHITE) { continue; }
                if cap_p != NONE && (cap_p < 6) == (us == WHITE) { continue; }

                if !see_ge(self.pos, m, pc_beta - static_eval) { continue; }
                let to_sq = m.to();
                let u = self.pos.make_move(m);
                if self.pos.in_check(us) {
                    self.pos.unmake_move(m, u);
                    continue;
                }
                let mut pc_sc = -self.quiescence(-pc_beta, -pc_beta + 1, ply + 1);
                if pc_sc >= pc_beta && !self.stop {
                    pc_sc = -self.alphabeta(pc_depth, -pc_beta, -pc_beta + 1, ply + 1, true, Move::NULL, moved_p, to_sq);
                }
                self.pos.unmake_move(m, u);
                if self.stop { return alpha; }
                if pc_sc >= pc_beta {
                    return pc_sc;
                }
            }
        }

        let mut list = MoveList::new();
        let k1 = if ply < 64 { self.killers[ply][0] } else { Move::NULL };
        let k2 = if ply < 64 {
            if self.killers[ply][1] != Move::NULL {
                self.killers[ply][1]
            } else if prev_p < 12 {
                self.countermoves[prev_p][prev_to]
            } else {
                Move::NULL
            }
        } else {
            Move::NULL
        };
        self.pos.generate_moves(&mut list, false, tt_move, k1, k2, &self.history);

let orig_alpha = alpha;
let mut legal = 0;
let mut best_sc = -100000;
let mut best_mv = Move::NULL;
let can_futility = !in_chk && ply > 0 && depth <= 2 && alpha.abs() < 80000 && (static_eval + 180 * depth < alpha);
let mut quiets_tried = [(0usize, 0usize); 64];
let mut quiets_cnt = 0usize;
for i in 0..list.len {
let m = list.pick_best(i);
if m == excluded || m == Move::NULL { continue; }
let moved_p = self.pos.board[m.from()] as usize;
let cap_p = self.pos.board[m.to()];
if moved_p >= 12 || (moved_p < 6) != (us == WHITE) { continue; }
if cap_p != NONE && (cap_p < 6) == (us == WHITE) { continue; }
let is_cap = cap_p != NONE || m.flag() == 2;
let to_sq = m.to();
let to_r = to_sq / 8;
if can_futility && legal > 0 && !is_cap && m.promo() == 0 { continue; }
if !in_chk && ply > 0 && depth <= 3 && legal > 0 && is_cap && m.promo() == 0 {
if !see_ge(self.pos, m, -90 * depth) { continue; }
}
let mut ext = if (moved_p == 0 && to_r == 6) || (moved_p == 6 && to_r == 1) { 1 } else { 0 };
if ply > 0 && depth >= 7 && m == tt_move && excluded == Move::NULL
&& (tt_depth as i32) >= depth - 3 && (tt_flag == 1 || tt_flag == 3) && tt_score.abs() < 80000
{
let sing_beta = tt_score - depth * 2;
let sing_sc = self.alphabeta((depth - 1) / 2, sing_beta - 1, sing_beta, ply, false, m, prev_p, prev_to);
if sing_sc < sing_beta {
ext = 1;
}
}
let next_depth = depth - 1 + ext;
let u = self.pos.make_move(m);
if self.pos.in_check(us) {
self.pos.unmake_move(m, u);
continue;
}
legal += 1;
let mut sc;
if legal >= 4 && depth >= 3 && !in_chk && !is_cap && m.promo() == 0 && ext == 0 {
let mut r = if legal >= 10 && depth >= 4 { 3 } else { 2 };
if !improving && legal >= 6 && depth >= 4 { r += 1; }
sc = -self.alphabeta(depth - r, -alpha - 1, -alpha, ply + 1, true, Move::NULL, moved_p, to_sq);
if sc > alpha && !self.stop {
sc = -self.alphabeta(next_depth, -beta, -alpha, ply + 1, true, Move::NULL, moved_p, to_sq);
}
} else if legal == 1 {
sc = -self.alphabeta(next_depth, -beta, -alpha, ply + 1, true, Move::NULL, moved_p, to_sq);
} else {
sc = -self.alphabeta(next_depth, -alpha - 1, -alpha, ply + 1, true, Move::NULL, moved_p, to_sq);
if sc > alpha && sc < beta && !self.stop {
sc = -self.alphabeta(next_depth, -beta, -alpha, ply + 1, true, Move::NULL, moved_p, to_sq);
}
}
self.pos.unmake_move(m, u);
if self.stop { return best_sc; }
if sc > best_sc {
best_sc = sc;
best_mv = m;
if sc > alpha {
alpha = sc;
if alpha >= beta {
if !is_cap && ply < 64 {
self.killers[ply][1] = self.killers[ply][0];
self.killers[ply][0] = m;
if prev_p < 12 {
self.countermoves[prev_p][prev_to] = m;
}
let bonus = depth * depth * 16;
let h = &mut self.history[moved_p][to_sq];
*h += bonus - (*h * bonus.abs()) / 16384;
for q_idx in 0..quiets_cnt {
let (qp, qto) = quiets_tried[q_idx];
let qh = &mut self.history[qp][qto];
*qh += -bonus - (*qh * bonus.abs()) / 16384;
}
}
break;
}
}
}
if !is_cap && quiets_cnt < 64 {
quiets_tried[quiets_cnt] = (moved_p, to_sq);
quiets_cnt += 1;
}
}
if legal == 0 {
if excluded != Move::NULL { return alpha; }
return if in_chk { -90000 - depth } else { 0 };
}
if excluded == Move::NULL {
let flag = if best_sc <= orig_alpha { 2 } else if best_sc >= beta { 3 } else { 1 };
if !in_chk && flag == 1 && best_sc.abs() < 80000 {
let diff = (best_sc - raw_eval).clamp(-200, 200);
self.corr_hist[corr_idx] = (self.corr_hist[corr_idx] * 15 + diff * 64) / 16;
}
self.tt.store(self.pos.hash, best_mv, best_sc, depth as i8, flag);
}
best_sc
}
pub fn search_root(&mut self, max_depth: i32, depth_offset: i32) -> (Move, i32, i32) {
let mut list = MoveList::new();
self.pos.generate_moves(&mut list, false, Move::NULL, Move::NULL, Move::NULL, &self.history);
let mut root_moves = [Move::NULL; 256];
let mut root_len = 0;
for i in 0..list.len {
let m = list.pick_best(i);
let u = self.pos.make_move(m);
if !self.pos.in_check(self.pos.side ^ 1) {
root_moves[root_len] = m;
root_len += 1;
}
self.pos.unmake_move(m, u);
}
if root_len == 0 { return (Move::NULL, 0, 0); }
let mut best_move = root_moves[0];
let mut best_score = 0;
let mut reached = 1;
let mut stable_iters = 0;
for base_d in 1..=max_depth {
let d = if base_d > 1 { (base_d + depth_offset).min(max_depth) } else { 1 };
let mut delta = 55;
let mut alpha = if d >= 4 { (best_score - delta).max(-100000) } else { -100000 };
let mut beta = if d >= 4 { (best_score + delta).min(100000) } else { 100000 };
loop {
let mut cur_a = alpha;
let mut cur_best = root_moves[0];
let mut best_idx = 0;
for idx in 0..root_len {
let m = root_moves[idx];
let moved_p = self.pos.board[m.from()] as usize;
let to_sq = m.to();
let u = self.pos.make_move(m);
let sc = if idx == 0 {
-self.alphabeta(d - 1, -beta, -cur_a, 1, true, Move::NULL, moved_p, to_sq)
} else {
let mut s = -self.alphabeta(d - 1, -cur_a - 1, -cur_a, 1, true, Move::NULL, moved_p, to_sq);
if s > cur_a && s < beta && !self.stop {
s = -self.alphabeta(d - 1, -beta, -cur_a, 1, true, Move::NULL, moved_p, to_sq);
}
s
};
self.pos.unmake_move(m, u);
if self.stop { break; }
if sc > cur_a {
cur_a = sc;
cur_best = m;
best_idx = idx;
}
}
if self.stop { break; }
if cur_a <= alpha {
alpha = (alpha - delta).max(-100000);
delta *= 2;
} else if cur_a >= beta {
beta = (beta + delta).min(100000);
delta *= 2;
} else {
if cur_best == best_move {
stable_iters += 1;
} else {
stable_iters = 0;
}
best_move = cur_best;
best_score = cur_a;
reached = d;
if best_idx > 0 { root_moves.swap(0, best_idx); }
break;
}
}
if self.stop { break; }
if self.is_main && self.max_nodes == 0 && d >= 6 && stable_iters >= 4 {
if self.start_time.elapsed().as_millis() >= (self.time_limit_ms * 55) / 100 {
self.global_stop.store(true, Ordering::Relaxed);
break;
}
}
}
(best_move, best_score, reached)
}
}
pub fn search_smp(
pos: &mut Position,
net: &NnueNet,
tt: &AtomicTT,
threads: usize,
max_depth: i32,
limit_ms: u128,
max_nodes: u64,
) -> (Move, i32, i32, u64) {
let global_stop = AtomicBool::new(false);
let t0 = Instant::now();
let num_threads = threads.clamp(1, 64);
thread::scope(|scope| {
let mut handles = Vec::with_capacity(num_threads - 1);
for tid in 1..num_threads {
let mut p_clone = pos.clone();
let stop_ref = &global_stop;
let offset = (tid % 2) as i32;
handles.push(scope.spawn(move || {
let mut s = Searcher {
pos: &mut p_clone,
net,
tt,
killers: [[Move::NULL; 2]; 64],
history: [[0; 64]; 12],
countermoves: [[Move::NULL; 64]; 12],
corr_hist: vec![0; 16384],
eval_stack: [0; 64],
nodes: 0,
max_nodes: 0,
start_time: t0,
time_limit_ms: limit_ms,
stop: false,
global_stop: stop_ref,
is_main: false,
};
s.search_root(max_depth, offset);
s.nodes
}));
}
let mut main_searcher = Searcher {
pos,
net,
tt,
killers: [[Move::NULL; 2]; 64],
history: [[0; 64]; 12],
countermoves: [[Move::NULL; 64]; 12],
corr_hist: vec![0; 16384],
eval_stack: [0; 64],
nodes: 0,
max_nodes,
start_time: t0,
time_limit_ms: limit_ms,
stop: false,
global_stop: &global_stop,
is_main: true,
};
let (best_mv, score, depth) = main_searcher.search_root(max_depth, 0);
global_stop.store(true, Ordering::Relaxed);
let mut total_nodes = main_searcher.nodes;
for h in handles {
if let Ok(n) = h.join() {
total_nodes += n;
}
}
(best_mv, score, depth, total_nodes)
})
}
