use crate::board::Engine;
use crate::types::*;
use crate::zobrist::TTEntry;
use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn play_single_game(engine: &mut Engine, rng: &mut Rng, max_nodes: u64) -> Option<String> {
    engine.init_board();
    engine.tt.fill(TTEntry::empty());
    engine.killers = [[0; 2]; 64];
    engine.history = [[0; 128]; 13];

    let mut uci_moves = Vec::with_capacity(160);

    // 4 случайных стартовых полухода для уникальности каждой партии
    for _ in 0..4 {
        let mut pseudo = Vec::with_capacity(48);
        engine.generate_moves(&mut pseudo, false, 0);
        let mut legal = Vec::new();
        for m in pseudo {
            let u = engine.make_move(m);
            if !engine.in_check(engine.side ^ 1) {
                legal.push(m);
            }
            engine.unmake_move(m, u);
        }
        if legal.is_empty() {
            return None;
        }
        let chosen = legal[(rng.next() as usize) % legal.len()];
        engine.make_move(chosen);
        engine.acc_stack[0] = engine.acc_stack[engine.ply];
        engine.ply = 0;
        uci_moves.push(chosen.to_uci());
    }

    let mut result = "*";
    for _ in 0..176 {
        if engine.is_repetition() {
            result = "1/2-1/2";
            break;
        }

        let mut pseudo = Vec::with_capacity(48);
        engine.generate_moves(&mut pseudo, false, 0);
        let mut legal = Vec::new();
        for m in pseudo {
            let u = engine.make_move(m);
            if !engine.in_check(engine.side ^ 1) {
                legal.push(m);
            }
            engine.unmake_move(m, u);
        }

        if legal.is_empty() {
            result = if engine.in_check(engine.side) {
                if engine.side == 0 { "0-1" } else { "1-0" }
            } else {
                "1/2-1/2"
            };
            break;
        }

        engine.nodes = 0;
        engine.stop_search = false;
        engine.start_time = Instant::now();
        engine.time_limit_ms = 500;

        let mut best_move = legal[0];
        for d in 1..=6 {
            let mut alpha = -100000;
            let beta = 100000;
            let mut cur_best = legal[0];
            for &m in &legal {
                let u = engine.make_move(m);
                let sc = -engine.alphabeta(d - 1, -beta, -alpha, true);
                engine.unmake_move(m, u);
                if engine.nodes >= max_nodes || engine.stop_search {
                    engine.stop_search = true;
                    break;
                }
                if sc > alpha {
                    alpha = sc;
                    cur_best = m;
                }
            }
            if !engine.stop_search {
                best_move = cur_best;
            }
            if engine.nodes >= max_nodes || engine.stop_search {
                break;
            }
        }

        engine.make_move(best_move);
        engine.acc_stack[0] = engine.acc_stack[engine.ply];
        engine.ply = 0;
        uci_moves.push(best_move.to_uci());
    }

    if result == "*" {
        return None;
    }

    let mut pgn = format!(
        "[Event \"Rust Native Self-Play\"]\n[White \"AlphaFish\"]\n[Black \"AlphaFish\"]\n[Result \"{}\"]\n\n",
        result
    );
    for (i, mv) in uci_moves.iter().enumerate() {
        if i % 2 == 0 {
            pgn.push_str(&format!("{}. {} ", i / 2 + 1, mv));
        } else {
            pgn.push_str(&format!("{} ", mv));
        }
    }
    pgn.push_str(&format!("{}\n\n", result));
    Some(pgn)
}

pub fn run_native_selfplay(total_games: usize, threads: usize, out_path: &str) {
    let t0 = Instant::now();
    let per_thread = total_games / threads;
    let counter = Arc::new(AtomicUsize::new(0));
    let mut handles = Vec::new();

    println!(
        "[Rust Self-Play] Запускаю {} партий в {} потоках (лимит 4000 узлов/ход)...",
        total_games, threads
    );

    for tid in 0..threads {
        let cnt = Arc::clone(&counter);
        handles.push(thread::spawn(move || {
            let mut engine = Engine::new();
            let mut rng = Rng(0x9E3779B97F4A7C15u64 ^ ((tid as u64 + 1) * 1337));
            let mut games = Vec::with_capacity(per_thread);

            for _ in 0..per_thread {
                if let Some(pgn) = play_single_game(&mut engine, &mut rng, 4000) {
                    games.push(pgn);
                }
                let done = cnt.fetch_add(1, Ordering::Relaxed) + 1;
                if done % 1000 == 0 {
                    let elapsed = t0.elapsed().as_secs_f64();
                    println!(
                        "  [Прогресс] Сыграно: {}/{} | Скорость: {:.1} партий/сек",
                        done,
                        total_games,
                        done as f64 / elapsed
                    );
                }
            }
            games
        }));
    }

    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(out_path)
        .expect("Не удалось открыть PGN для записи");
    let mut writer = BufWriter::new(file);
    let mut saved = 0;

    for h in handles {
        for g in h.join().unwrap() {
            writer.write_all(g.as_bytes()).unwrap();
            saved += 1;
        }
    }
    writer.flush().unwrap();
    println!(
        "[ГОТОВО!] Сгенерировано {} результативных партий за {:.1} сек!",
        saved,
        t0.elapsed().as_secs_f64()
    );
}
