use crate::bb::TABLES;
use crate::eval::{evaluate, NnueNet};
use crate::movegen::MoveList;
use crate::pos::{Move, Position, NONE, WHITE};
use std::time::Instant;

pub const TT_SIZE: usize = 1 << 20; // 1 млн записей (~16 МБ)

#[derive(Copy, Clone, Default)]
pub struct TTEntry {
    pub key: u64,
    pub best_move: Move,
    pub score: i32,
    pub depth: i8,
    pub flag: u8, // 0=empty, 1=exact, 2=alpha, 3=beta
}

pub struct Searcher<'a> {
    pub pos: &'a mut Position,
    pub net: &'a NnueNet,
    pub tt: &'a mut Vec<TTEntry>,
    pub killers: [[Move; 2]; 64],
    pub history: [[i32; 64]; 12],
    pub nodes: u64,
    pub max_nodes: u64,
    pub start_time: Instant,
    pub time_limit_ms: u128,
    pub stop: bool,
}

#[inline(always)]
const fn piece_val(p: usize) -> i32 {
    match p {
        0 | 6 => 100,
        1 | 7 => 320,
        2 | 8 => 330,
        3 | 9 => 500,
        4 | 10 => 900,
        5 | 11 => 10000,
        _ => 0,
    }
}
impl<'a> Searcher<'a> {
    #[inline(always)]
    fn check_limits(&mut self) {
        if self.max_nodes > 0 && self.nodes >= self.max_nodes {
            self.stop = true;
        } else if (self.nodes & 2047) == 0 && self.start_time.elapsed().as_millis() >= self.time_limit_ms {
            self.stop = true;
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
        let enemy_pawns = self.pos.pieces[(us ^ 1) * 6];

        for i in 0..list.len {
            let m = list.pick_best(i);
            let att_val = PIECE_VAL[self.pos.board[m.from()] as usize];
            let cap_val = PIECE_VAL[self.pos.board[m.to()] as usize];

            if m.promo() == 0 && stand_pat + cap_val + 180 < alpha { continue; }
            if m.promo() == 0 && att_val > cap_val + 150 && !(TABLES.pawn_att[us][m.to()] & enemy_pawns).is_empty() {
                continue;
            }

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

    pub fn alphabeta(&mut self, mut depth: i32, mut alpha: i32, beta: i32, ply: usize, allow_null: bool) -> i32 {
        if ply > 0 && self.pos.is_repetition() { return 0; }

        let us = self.pos.side;
        let in_chk = self.pos.in_check(us);
        if in_chk { depth += 1; }
        if depth <= 0 || ply >= 62 { return self.quiescence(alpha, beta, ply); }

        self.nodes += 1;
        self.check_limits();
        if self.stop { return alpha; }

        let tt_idx = (self.pos.hash as usize) & (TT_SIZE - 1);
        let entry = self.tt[tt_idx];
        let mut tt_move = Move::NULL;

        if entry.key == self.pos.hash && entry.flag != 0 {
            tt_move = entry.best_move;
            if (entry.depth as i32) >= depth && ply > 0 {
                if entry.flag == 1 { return entry.score; }
                if entry.flag == 2 && entry.score <= alpha { return alpha; }
                if entry.flag == 3 && entry.score >= beta { return beta; }
            }
        }

        let static_eval = if !in_chk && ply > 0 { evaluate(self.pos, self.net) } else { 0 };

        if !in_chk && ply > 0 && depth <= 3 && beta.abs() < 80000 && static_eval - 120 * depth >= beta {
            return static_eval;
        }

        if allow_null && !in_chk && depth >= 3 && ply > 0 && static_eval >= beta {
            let old_ep = self.pos.ep;
            if old_ep != -1 { self.pos.hash ^= crate::pos::ZOBRIST.ep[old_ep as usize]; self.pos.ep = -1; }
            self.pos.side ^= 1;
            self.pos.hash ^= crate::pos::ZOBRIST.side;

            let null_sc = -self.alphabeta(depth - 3, -beta, -beta + 1, ply + 1, false);

            self.pos.side ^= 1;
            self.pos.hash ^= crate::pos::ZOBRIST.side;
            if old_ep != -1 { self.pos.ep = old_ep; self.pos.hash ^= crate::pos::ZOBRIST.ep[old_ep as usize]; }

            if self.stop { return alpha; }
            if null_sc >= beta { return beta; }
        }

        let mut list = MoveList::new();
        let k1 = if ply < 64 { self.killers[ply][0] } else { Move::NULL };
        let k2 = if ply < 64 { self.killers[ply][1] } else { Move::NULL };
        self.pos.generate_moves(&mut list, false, tt_move, k1, k2, &self.history);

        let orig_alpha = alpha;
        let mut legal = 0;
        let mut best_sc = -100000;
        let mut best_mv = Move::NULL;
        let can_futility = !in_chk && ply > 0 && depth <= 2 && alpha.abs() < 80000 && (static_eval + 180 * depth < alpha);

        for i in 0..list.len {
            let m = list.pick_best(i);
            let is_cap = self.pos.board[m.to()] != NONE || m.flag() == 2;
            let moved_p = self.pos.board[m.from()] as usize;

            if can_futility && legal > 0 && !is_cap && m.promo() == 0 { continue; }

            let u = self.pos.make_move(m);
            if self.pos.in_check(us) {
                self.pos.unmake_move(m, u);
                continue;
            }
            legal += 1;

            let mut sc;
            if legal >= 4 && depth >= 3 && !in_chk && !is_cap && m.promo() == 0 {
                let r = if legal >= 10 && depth >= 4 { 3 } else { 2 };
                sc = -self.alphabeta(depth - r, -alpha - 1, -alpha, ply + 1, true);
                if sc > alpha && !self.stop {
                    sc = -self.alphabeta(depth - 1, -beta, -alpha, ply + 1, true);
                }
            } else if legal == 1 {
                sc = -self.alphabeta(depth - 1, -beta, -alpha, ply + 1, true);
            } else {
                sc = -self.alphabeta(depth - 1, -alpha - 1, -alpha, ply + 1, true);
                if sc > alpha && sc < beta && !self.stop {
                    sc = -self.alphabeta(depth - 1, -beta, -alpha, ply + 1, true);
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
                            self.history[moved_p][m.to()] += depth * depth;
                        }
                        break;
                    }
                }
            }
        }

        if legal == 0 {
            return if in_chk { -90000 - depth } else { 0 };
        }

        let flag = if best_sc <= orig_alpha { 2 } else if best_sc >= beta { 3 } else { 1 };
        self.tt[tt_idx] = TTEntry { key: self.pos.hash, best_move: best_mv, score: best_sc, depth: depth as i8, flag };
        best_sc
    }

    pub fn search_root(&mut self, max_depth: i32) -> (Move, i32, i32) {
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

        for d in 1..=max_depth {
            let mut delta = 60;
            let mut alpha = if d >= 4 { (best_score - delta).max(-100000) } else { -100000 };
            let mut beta = if d >= 4 { (best_score + delta).min(100000) } else { 100000 };

            loop {
                let mut cur_a = alpha;
                let mut cur_best = root_moves[0];
                let mut best_idx = 0;

                for idx in 0..root_len {
                    let m = root_moves[idx];
                    let u = self.pos.make_move(m);
                    let sc = if idx == 0 {
                        -self.alphabeta(d - 1, -beta, -cur_a, 1, true)
                    } else {
                        let mut s = -self.alphabeta(d - 1, -cur_a - 1, -cur_a, 1, true);
                        if s > cur_a && s < beta && !self.stop {
                            s = -self.alphabeta(d - 1, -beta, -cur_a, 1, true);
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
                    best_move = cur_best;
                    best_score = cur_a;
                    reached = d;
                    if best_idx > 0 { root_moves.swap(0, best_idx); }
                    break;
                }
            }
            if self.stop { break; }
        }
(best_move, best_score, reached)
}
}
