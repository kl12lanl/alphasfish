mod bitboards;
mod board;
mod eval;
mod fen;
mod makemove;
mod movegen;
mod nnue;
mod search;
mod selfplay;
mod trainer;
mod types;
mod zobrist;

use board::Engine;
use std::io::{self, BufRead, Write};
use std::time::Instant;
use types::*;
use zobrist::TTEntry;

impl Engine {
    fn apply_uci_move(&mut self, uci: &str) {
        let target = uci.trim().to_lowercase();
        let mut moves = Vec::with_capacity(64);
        self.generate_moves(&mut moves, false, 0);
        for m in moves {
            if m.to_uci() == target {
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
    let args: Vec<String> = std::env::args().collect();
    if args.len() > 1 && args[1] == "selfplay" {
        let games: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(5000);
        selfplay::run_native_selfplay(games, 2, "self_play_games.pgn");
        return;
    }
    if args.len() > 1 && args[1] == "train" {
        trainer::run_native_trainer("self_play_games.pgn", "custom_net.nnue");
        return;
    }

    let mut engine = Engine::new();
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    for line in stdin.lock().lines().flatten() {
        let line = line.trim();
        if line == "uci" {
            writeln!(stdout, "id name CustomFishRust Bitboard NNUE\nid author You\nuciok").unwrap();
            stdout.flush().unwrap();
        } else if line == "isready" {
            writeln!(stdout, "readyok").unwrap();
            stdout.flush().unwrap();
        } else if line == "ucinewgame" {
            engine.tt.fill(TTEntry::empty());
            engine.killers = [[0; 2]; 64];
            engine.history = [[0; 128]; 13];
        } else if line.starts_with("position") {
            if let Some(fen_idx) = line.find("fen ") {
                let rest = &line[fen_idx + 4..];
                let fen_part = if let Some(m_idx) = rest.find(" moves") { &rest[..m_idx] } else { rest };
                engine.load_fen(fen_part);
            } else {
                engine.init_board();
            }
            if let Some(idx) = line.find(" moves") {
                for m in line[idx + 6..].split_whitespace() {
                    engine.apply_uci_move(m);
                }
            }
        } else if line.starts_with("go") {
            engine.nodes = 0;
            engine.stop_search = false;
            engine.start_time = Instant::now();
            engine.parse_time_limit(line);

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
            let mut last_score = 0;

            for d in 1..=MAX_DEPTH {
                let mut delta = 60;
                let mut alpha = if d >= 4 { (last_score - delta).max(-100000) } else { -100000 };
                let mut beta = if d >= 4 { (last_score + delta).min(100000) } else { 100000 };

                loop {
                    let mut cur_alpha = alpha;
                    let mut current_best = legal_root[0];
                    let mut best_idx = 0;

                    for (idx, &m) in legal_root.iter().enumerate() {
                        let u = engine.make_move(m);
                        let score = if idx == 0 {
                            -engine.alphabeta((d as i32) - 1, -beta, -cur_alpha, true)
                        } else {
                            let mut sc = -engine.alphabeta((d as i32) - 1, -cur_alpha - 1, -cur_alpha, true);
                            if sc > cur_alpha && sc < beta && !engine.stop_search {
                                sc = -engine.alphabeta((d as i32) - 1, -beta, -cur_alpha, true);
                            }
                            sc
                        };
                        engine.unmake_move(m, u);

                        if engine.stop_search { break; }
                        if score > cur_alpha {
                            cur_alpha = score;
                            current_best = m;
                            best_idx = idx;
                        }
                    }

                    if engine.stop_search { break; }

                    if cur_alpha <= alpha {
                        alpha = (alpha - delta).max(-100000);
                        delta *= 2;
                    } else if cur_alpha >= beta {
                        beta = (beta + delta).min(100000);
                        delta *= 2;
                    } else {
                        best_move = current_best;
                        last_score = cur_alpha;
                        reached_depth = d;
                        if best_idx > 0 {
                            legal_root.swap(0, best_idx);
                        }
                        break;
                    }
                }
                if engine.stop_search { break; }
            }

            let sec = engine.start_time.elapsed().as_secs_f64();
            let nps = if sec > 0.0 { (engine.nodes as f64 / sec) as u64 } else { engine.nodes };
            writeln!(stdout, "info depth {} nodes {} nps {}", reached_depth, engine.nodes, nps).unwrap();
            writeln!(stdout, "bestmove {}", best_move.to_uci()).unwrap();
            stdout.flush().unwrap();
        } else if line == "quit" {
            break;
        }
    }
}
