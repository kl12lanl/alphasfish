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
    #[inline(always)]
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

#[inline(always)]
fn pack_position(engine: &Engine, score_stm: i32, out: &mut Vec<u8>) {
    let mut fw = [0u16; 32];
    let mut fb = [0u16; 32];
    let mut cnt = 0usize;

    for r in 0..8 {
        let r16 = r << 4;
        let r8 = r << 3;
        for f in 0..8 {
            let p = engine.board[r16 | f];
            if p == 0 || cnt >= 32 { continue; }
            let sq = (r8 | f) as u16;
            let idx = (p - 1) as u16;
            let opp = if idx < 6 { idx + 6 } else { idx - 6 };
            fw[cnt] = idx * 64 + sq;
            fb[cnt] = opp * 64 + (sq ^ 56);
            cnt += 1;
        }
    }

    let (us, them) = if engine.side == 0 { (&fw, &fb) } else { (&fb, &fw) };
    out.push(cnt as u8);
    out.extend_from_slice(&(score_stm.clamp(-3000, 3000) as i16).to_le_bytes());
    for i in 0..cnt {
        out.extend_from_slice(&us[i].to_le_bytes());
        out.extend_from_slice(&them[i].to_le_bytes());
    }
}

fn play_binary_game(engine: &mut Engine, rng: &mut Rng, max_nodes: u64, buf: &mut Vec<u8>) -> usize {
    engine.init_board();
    engine.tt.fill(TTEntry::empty());
    engine.killers = [[0; 2]; 64];
    engine.history = [[0; 128]; 13];

    let mut pseudo = Vec::with_capacity(64);
    let mut legal = Vec::with_capacity(64);

    // 6 случайных полуходов для максимального разнообразия дебютов
    for _ in 0..6 {
        engine.generate_moves(&mut pseudo, false, 0);
        legal.clear();
        for &m in &pseudo {
            let u = engine.make_move(m);
            if !engine.in_check(engine.side ^ 1) { legal.push(m); }
            engine.unmake_move(m, u);
        }
        if legal.is_empty() { return 0; }
        let chosen = legal[(rng.next() as usize) % legal.len()];
        engine.make_move(chosen);
        engine.acc_stack[0] = engine.acc_stack[engine.ply];
        engine.ply = 0;
    }

    let mut samples_added = 0;
    for ply in 0..160 {
        if engine.is_repetition() { break; }

        engine.generate_moves(&mut pseudo, false, 0);
        legal.clear();
        for &m in &pseudo {
            let u = engine.make_move(m);
            if !engine.in_check(engine.side ^ 1) { legal.push(m); }
            engine.unmake_move(m, u);
        }
        if legal.is_empty() { break; }

        engine.nodes = 0;
        engine.stop_search = false;
        engine.start_time = Instant::now();
        engine.time_limit_ms = 200;

        let mut best_move = legal[0];
        let mut best_score = 0;

        for d in 1..=5 {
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
                best_score = alpha;
            }
            if engine.nodes >= max_nodes || engine.stop_search { break; }
        }

        // Сохраняем тихие позиции с оценкой глубокого поиска напрямую в бинарный буфер
        if ply >= 2 && !engine.in_check(engine.side) && best_score.abs() < 2500 {
            pack_position(engine, best_score, buf);
            samples_added += 1;
        }

        engine.make_move(best_move);
        engine.acc_stack[0] = engine.acc_stack[engine.ply];
        engine.ply = 0;
    }
    samples_added
}

pub fn run_native_selfplay(total_games: usize, threads: usize, out_bin: &str) {
    let t0 = Instant::now();
    let per_thread = total_games / threads;
    let counter = Arc::new(AtomicUsize::new(0));
    let mut handles = Vec::new();

    println!(
        "[Binary Self-Play] Генерирую {} партий в {} потоках напрямую в '{}'...",
        total_games, threads, out_bin
    );

    for tid in 0..threads {
        let cnt = Arc::clone(&counter);
        handles.push(thread::spawn(move || {
            let mut engine = Engine::new();
            let mut rng = Rng(0x9E3779B97F4A7C15u64 ^ ((tid as u64 + 1) * 7919));
            let mut local_buf = Vec::with_capacity(per_thread * 2500);
            let mut total_pos = 0;

            for _ in 0..per_thread {
                total_pos += play_binary_game(&mut engine, &mut rng, 1500, &mut local_buf);
                let done = cnt.fetch_add(1, Ordering::Relaxed) + 1;
                if done % 2500 == 0 {
                    let sec = t0.elapsed().as_secs_f64();
                    println!(
                        "  [Прогресс] Партий: {}/{} | Скорость: {:.1} партий/сек",
                        done, total_games, done as f64 / sec
                    );
                }
            }
            (local_buf, total_pos)
        }));
    }

    let file = OpenOptions::new().create(true).truncate(true).write(true).open(out_bin).unwrap();
    let mut writer = BufWriter::new(file);
    let mut all_pos = 0;

    for h in handles {
        let (buf, pos) = h.join().unwrap();
        writer.write_all(&buf).unwrap();
        all_pos += pos;
    }
    writer.flush().unwrap();
    println!(
        "[ГОТОВО!] Сгенерировано {} партий ({} позиций) в бинарном формате за {:.1} сек!",
        total_games, all_pos, t0.elapsed().as_secs_f64()
    );
