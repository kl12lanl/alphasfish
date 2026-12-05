use crate::board::Engine;
use crate::types::*;
use crate::zobrist::TTEntry;

impl Engine {
    #[inline(always)]
    fn defended_by_enemy_pawn(&self, sq: usize) -> bool {
        let sq_i = sq as i32;
        if self.side == 0 {
            for &d in &[-17, -15] {
                let p_sq = sq_i + d;
                if (p_sq & 0x88) == 0 && self.board[p_sq as usize] == 7 {
                    return true;
                }
            }
        } else {
            for &d in &[15, 17] {
                let p_sq = sq_i + d;
                if (p_sq & 0x88) == 0 && self.board[p_sq as usize] == 1 {
                    return true;
                }
            }
        }
        false
    }

    pub fn quiescence(&mut self, mut alpha: i32, beta: i32) -> i32 {
        self.nodes += 1;
        if (self.nodes & 1023) == 0 && self.start_time.elapsed().as_millis() >= self.time_limit_ms {
            self.stop_search = true;
            return self.evaluate_hybrid();
        }

        let stand_pat = self.evaluate_hybrid();
        if stand_pat >= beta {
            return beta;
        }
        if stand_pat > alpha {
            alpha = stand_pat;
        }
        if self.ply >= 62 {
            return stand_pat;
        }

        let mut moves = Vec::with_capacity(32);
        self.generate_moves(&mut moves, true, 0);

        for m in moves {
            let attacker_val = PIECE_VAL[self.board[m.from] as usize].abs();
            let cap_val = PIECE_VAL[self.board[m.to] as usize].abs();

            // Delta Pruning: даже взятие фигуры не поднимет оценку до alpha
            if m.promo == 0 && stand_pat + cap_val + 180 < alpha {
                continue;
            }

            // Отсекаем заведомо проигрышные взятия дорогой фигурой под защиту вражеской пешки
            if m.promo == 0 && attacker_val > cap_val + 150 && self.defended_by_enemy_pawn(m.to) {
                continue;
            }

            let u = self.make_move(m);
            if self.in_check(self.side ^ 1) {
                self.unmake_move(m, u);
                continue;
            }

            let score = -self.quiescence(-beta, -alpha);
            self.unmake_move(m, u);

            if self.stop_search {
                return alpha;
            }
            if score >= beta {
                return beta;
            }
            if score > alpha {
                alpha = score;
            }
        }
        alpha
    }

    pub fn alphabeta(&mut self, mut depth: i32, mut alpha: i32, beta: i32, allow_null: bool) -> i32 {
        if self.ply > 0 && self.is_repetition() {
            return 0;
        }

        let in_chk = self.in_check(self.side);
        if in_chk {
            depth += 1;
        }

        if depth <= 0 || self.ply >= 62 {
            return self.quiescence(alpha, beta);
        }

        self.nodes += 1;
        if (self.nodes & 1023) == 0 && self.start_time.elapsed().as_millis() >= self.time_limit_ms {
            self.stop_search = true;
            return self.evaluate_hybrid();
        }

        let tt_idx = (self.hash as usize) & (TT_SIZE - 1);
        let tt_entry = self.tt[tt_idx];
        let mut tt_move = 0u32;

        if tt_entry.key == self.hash {
            tt_move = tt_entry.best_move;
            if (tt_entry.depth as i32) >= depth && self.ply > 0 {
                let sc = tt_entry.score;
                if tt_entry.flag == TT_EXACT { return sc; }
                if tt_entry.flag == TT_ALPHA && sc <= alpha { return alpha; }
                if tt_entry.flag == TT_BETA && sc >= beta { return beta; }
            }
        }

        let static_eval = if !in_chk && self.ply > 0 { self.evaluate_hybrid() } else { 0 };

        // Reverse Futility Pruning (отсечение заведомо выигрышных веток на малой глубине)
        if !in_chk && self.ply > 0 && depth <= 3 && beta.abs() < 80000 {
            if static_eval - 120 * depth >= beta {
                return static_eval;
            }
        }

        if allow_null && !in_chk && depth >= 3 && self.ply > 0 && static_eval >= beta {
            self.side ^= 1;
            self.hash ^= self.zobrist.side;
            let old_ep = self.ep_square;
            if old_ep != -1 {
                self.hash ^= self.zobrist.ep[old_ep as usize];
                self.ep_square = -1;
            }

            let null_score = -self.alphabeta(depth - 3, -beta, -beta + 1, false);

            self.side ^= 1;
            self.hash ^= self.zobrist.side;
            if old_ep != -1 {
                self.ep_square = old_ep;
                self.hash ^= self.zobrist.ep[old_ep as usize];
            }

            if self.stop_search { return alpha; }
            if null_score >= beta { return beta; }
        }

        let mut moves = Vec::with_capacity(48);
        self.generate_moves(&mut moves, false, tt_move);

        let orig_alpha = alpha;
        let mut legal_count = 0;
        let mut best_score = -100000;
        let mut best_move_packed = 0u32;
        let can_futility = !in_chk && self.ply > 0 && depth <= 2 && alpha.abs() < 80000 && (static_eval + 180 * depth < alpha);

        for m in moves {
            let is_capture = self.board[m.to] != 0 || m.flags == 2;
            let moved_piece = self.board[m.from] as usize;

            // Futility Pruning: пропускаем безнадёжные тихие ходы на глубине 1-2
            if can_futility && legal_count > 0 && !is_capture && m.promo == 0 {
                continue;
            }

            let u = self.make_move(m);
            if self.in_check(self.side ^ 1) {
                self.unmake_move(m, u);
                continue;
            }
            legal_count += 1;

            let mut score;
            if legal_count >= 4 && depth >= 3 && !in_chk && !is_capture && m.promo == 0 {
                let r = if legal_count >= 10 && depth >= 4 { 3 } else { 2 };
                score = -self.alphabeta(depth - r, -alpha - 1, -alpha, true);
                if score > alpha {
                    score = -self.alphabeta(depth - 1, -beta, -alpha, true);
                }
            } else if legal_count == 1 {
                score = -self.alphabeta(depth - 1, -beta, -alpha, true);
            } else {
                score = -self.alphabeta(depth - 1, -alpha - 1, -alpha, true);
                if score > alpha && score < beta {
                    score = -self.alphabeta(depth - 1, -beta, -alpha, true);
                }
            }

            self.unmake_move(m, u);

            if self.stop_search { return best_score; }

            if score > best_score {
                best_score = score;
                best_move_packed = m.pack();
                if score > alpha {
                    alpha = score;
                    if alpha >= beta {
                        if !is_capture && self.ply < 64 {
                            self.killers[self.ply][1] = self.killers[self.ply][0];
                            self.killers[self.ply][0] = m.pack();
                            self.history[moved_piece][m.to] += depth * depth;
                        }
                        break;
                    }
                }
            }
        }

        if legal_count == 0 {
            return if in_chk { -90000 - depth } else { 0 };
        }

        let flag = if best_score <= orig_alpha { TT_ALPHA }
        else if best_score >= beta { TT_BETA }
        else { TT_EXACT };

        self.tt[tt_idx] = TTEntry {
            key: self.hash,
            depth: depth as i8,
            flag,
            score: best_score,
            best_move: best_move_packed,
        };

        best_score
    }
}
