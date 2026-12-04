mod board;
mod makemove;
mod movegen;
mod nnue;
mod types;
mod zobrist;

use board::Engine;
use std::io::{self, BufRead, Write};
use std::time::Instant;
use types::*;
use zobrist::TTEntry;

impl Engine {
    fn quiescence(&mut self, mut alpha: i32, beta: i32) -> i32 {
        self.nodes += 1;
        if (self.nodes & 4095) == 0 && self.start_time.elapsed().as_millis() >= self.time_limit_ms {
            self.stop_search = true;
            return self.evaluate_nnue();
        }

        let stand_pat = self.evaluate_nnue();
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
            let cap_val = PIECE_VAL[self.board[m.to] as usize].abs();
            if m.promo == 0 && stand_pat + cap_val + 200 < alpha {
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

    fn alphabeta(&mut self, mut depth: i32, mut alpha: i32, beta: i32, allow_null: bool) -> i32 {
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
        if (self.nodes & 4095) == 0 && self.start_time.elapsed().as_millis() >= self.time_limit_ms {
            self.stop_search = true;
            return self.evaluate_nnue();
        }

        let tt_idx = (self.hash as usize) & (TT_SIZE - 1);
        let tt_entry = self.tt[tt_idx];
        let mut tt_move = 0u32;

        if tt_entry.key == self.hash {
            tt_move = tt_entry.best_move;
            if (tt_entry.depth as i32) >= depth && self.ply > 0 {
                let sc = tt_entry.score;
                if tt_entry.flag == TT_EXACT {
                    return sc;
                }
                if tt_entry.flag == TT_ALPHA && sc <= alpha {
                    return alpha;
                }
                if tt_entry.flag == TT_BETA && sc >= beta {
                    return beta;
                }
            }
        }

        if allow_null && !in_chk && depth >= 3 && self.ply > 0 {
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

            if self.stop_search {
                return alpha;
            }
            if null_score >= beta {
                return beta;
            }
        }

        let mut moves = Vec::with_capacity(48);
        self.generate_moves(&mut moves, false, tt_move);

        let orig_alpha = alpha;
        let mut legal_count = 0;
        let mut best_score = -100000;
        let mut best_move_packed = 0u32;

        for m in moves {
            let is_capture = self.board[m.to] != 0 || m.flags == 2;
            let moved_piece = self.board[m.from] as usize;

            let u = self.make_move(m);
            if self.in_check(self.side ^ 1) {
                self.unmake_move(m, u);
                continue;
            }
            legal_count += 1;

            let mut score;
            if legal_count >= 4 && depth >= 3 && !in_chk && !is_capture && m.promo == 0 {
                score = -self.alphabeta(depth - 2, -alpha - 1, -alpha, true);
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

            if self.stop_search {
                return best_score;
            }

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
            if in_chk {
                return -90000 - depth;
            } else {
                return 0;
            }
        }

        let flag = if best_score <= orig_alpha {
            TT_ALPHA
        } else if best_score >= beta {
            TT_BETA
        } else {
            TT_EXACT
        };

        self.tt[tt_idx] = TTEntry {
            key: self.hash,
            depth: depth as i8,
            flag,
            score: best_score,
            best_move: best_move_packed,
        };

        best_score
    }

    fn apply_uci_move(&mut self, uci: &str) {
        let mut moves = Vec::with_capacity(48);
        self.generate_moves(&mut moves, false, 0);
        for m in moves {
            if m.to_uci() == uci {
                let u = self.make_move(m);
                if !self.in_check(self.side ^ 1) {
                    self.acc_stack[0] = self.acc_stack[self.ply];
                    self.ply = 0;
                    return;
                }
                self.unmake_move(m, u);
            }
        }
    }

    fn parse_time_limit(&mut self, line: &str) {
        let mut wtime: Option<u128> = None;
        let mut btime: Option<u128> = None;
        let mut winc: u128 = 0;
        let mut binc: u128 = 0;
        let mut movetime: Option<u128> = None;

        let parts: Vec<&str> = line.split_whitespace().collect();
        let mut i = 1;
        while i < parts.len() {
            match parts[i] {
                "wtime" if i + 1 < parts.len() => { wtime = parts[i + 1].parse().ok(); i += 1; }
                "btime" if i + 1 < parts.len() => { btime = parts[i + 1].parse().ok(); i += 1; }
                "winc" if i + 1 < parts.len() => { winc = parts[i + 1].parse().unwrap_or(0); i += 1; }
                "binc" if i + 1 < parts.len() => { binc = parts[i + 1].parse().unwrap_or(0); i += 1; }
                "movetime" if i + 1 < parts.len() => { movetime = parts[i + 1].parse().ok(); i += 1; }
                _ => {}
            }
            i += 1;
        }

        if let Some(mt) = movetime {
            self.time_limit_ms = mt.max(20);
            return;
        }

        let (my_time, my_inc) = if self.side == 0 { (wtime, winc) } else { (btime, binc) };
        if let Some(t) = my_time {
            let alloc = (t / 25) + (my_inc * 3 / 4);
            self.time_limit_ms = alloc.clamp(50, (t / 2).max(50));
        } else {
            self.time_limit_ms = DEFAULT_TIME_MS;
        }
    }
}

fn main() {
    let mut engine = Engine::new();
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    for line in stdin.lock().lines().flatten() {
        if line == "uci" {
            writeln!(stdout, "id name CustomFishRust Pro NNUE\nid author You\nuciok").unwrap();
            stdout.flush().unwrap();
        } else if line == "isready" {
            writeln!(stdout, "readyok").unwrap();
            stdout.flush().unwrap();
        } else if line == "ucinewgame" {
            engine.tt.fill(TTEntry::empty());
            engine.killers = [[0; 2]; 64];
            engine.history = [[0; 128]; 13];
        } else if line.starts_with("position") {
            engine.init_board();
            if let Some(idx) = line.find("moves") {
                for m in line[idx + 6..].split_whitespace() {
                    engine.apply_uci_move(m);
                }
            }
        } else if line.starts_with("go") {
            engine.nodes = 0;
            engine.stop_search = false;
            engine.start_time = Instant::now();
            engine.parse_time_limit(&line);

            let mut pseudo = Vec::with_capacity(48);
            engine.generate_moves(&mut pseudo, false, 0);
            let mut legal_root = Vec::new();
            for m in pseudo {
                let u = engine.make_move(m);
                if !engine.in_check(engine.side ^ 1) {
                    legal_root.push(m);
                }
                engine.unmake_move(m, u);
            }

            if legal_root.is_empty() {
                writeln!(stdout, "bestmove 0000").unwrap();
                stdout.flush().unwrap();
                continue;
            }

            let mut best_move = legal_root[0];
let mut reached_depth = 1;
for d in 1..=MAX_DEPTH {
let mut alpha = -100000;
let beta = 100000;
let mut current_best = legal_root[0];
for &m in &legal_root {
let u = engine.make_move(m);
let score = -engine.alphabeta((d as i32) - 1, -beta, -alpha, true);
engine.unmake_move(m, u);
if engine.stop_search {
break;
}
if score > alpha {
alpha = score;
current_best = m;
}
}
if !engine.stop_search {
best_move = current_best;
reached_depth = d;
} else {
break;
}
}
let sec = engine.start_time.elapsed().as_secs_f64();
let nps = if sec > 0.0 {
(engine.nodes as f64 / sec) as u64
} else {
engine.nodes
};
writeln!(
stdout,
"info depth {} nodes {} nps {}",
reached_depth, engine.nodes, nps
)
.unwrap();
writeln!(stdout, "bestmove {}", best_move.to_uci()).unwrap();
stdout.flush().unwrap();
} else if line == "quit" {
break;
}
}
}
