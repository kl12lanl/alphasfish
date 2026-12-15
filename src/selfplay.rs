use crate::eval::NnueNet;
use crate::movegen::MoveList;
use crate::pos::{Move, Position};
use crate::search::{AtomicTT, Searcher};
use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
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
fn pack_position(pos: &Position, score_stm: i32, out: &mut Vec<u8>) {
    let mut fw = [0u16; 32];
    let mut fb = [0u16; 32];
    let mut cnt = 0usize;

    for p in 0..12usize {
        let mut bb = pos.pieces[p];
        let opp = if p < 6 { p + 6 } else { p - 6 };
        while !bb.is_empty() && cnt < 32 {
            let sq = bb.pop_lsb() as u16;
            fw[cnt] = (p as u16) * 64 + (sq ^ 56);
            fb[cnt] = (opp as u16) * 64 + sq;
            cnt += 1;
        }
    }

    let (us, them) = if pos.side == 0 { (&fw, &fb) } else { (&fb, &fw) };
    out.push(cnt as u8);
    out.extend_from_slice(&(score_stm.clamp(-3000, 3000) as i16).to_le_bytes());
    for i in 0..cnt {
        out.extend_from_slice(&us[i].to_le_bytes());
        out.extend_from_slice(&them[i].to_le_bytes());
    }
}

fn play_binary_game(
    net: &NnueNet,
    tt: &AtomicTT,
    corr_hist: &mut Vec<i32>,
    rng: &mut Rng,
    max_nodes: u64,
    buf: &mut Vec<u8>,
) -> usize {
    let mut pos = Position::startpos();
    let empty_hist = [[0i32; 64]; 12];
    let mut list = MoveList::new();
    let mut legal = [Move::NULL; 256];
    let stop_flag = AtomicBool::new(false);

    for _ in 0..6 {
        list.len = 0;
        pos.generate_moves(&mut list, false, Move::NULL, Move::NULL, Move::NULL, &empty_hist);
        let mut l_cnt = 0;
        for i in 0..list.len {
            let m = list.list[i].mv;
            let u = pos.make_move(m);
            if !pos.in_check(pos.side ^ 1) {
                legal[l_cnt] = m;
                l_cnt += 1;
            }
            pos.unmake_move(m, u);
        }
        if l_cnt == 0 { return 0; }
        pos.make_move(legal[(rng.next() as usize) % l_cnt]);
    }

    let mut samples = 0;
    let mut win_streak = 0;
    let mut draw_streak = 0;

    for ply in 0..140 {
        if pos.is_repetition() { break; }

        let mut searcher = Searcher {
            pos: &mut pos,
            net,
            tt,
            killers: [[Move::NULL; 2]; 64],
            history: [[0; 64]; 12],
            countermoves: [[Move::NULL; 64]; 12],
            corr_hist: std::mem::take(corr_hist),
            eval_stack: [0; 64],
            nodes: 0,
            max_nodes,
            start_time: Instant::now(),
            time_limit_ms: 200,
            stop: false,
            global_stop: &stop_flag,
            is_main: true,
        };

        let (best_mv, score, _) = searcher.search_root(6, 0);
        *corr_hist = searcher.corr_hist;
        if best_mv == Move::NULL { break; }

        if score.abs() > 900 {
            win_streak += 1;
            if win_streak >= 4 { break; }
        } else {
            win_streak = 0;
        }
        if ply >= 40 && score.abs() <= 10 {
            draw_streak += 1;
            if draw_streak >= 8 { break; }
        } else {
            draw_streak = 0;
        }

        if ply >= 2 && !pos.in_check(pos.side) && score.abs() < 2500 {
            pack_position(&pos, score, buf);
            samples += 1;
        }
        pos.make_move(best_mv);
    }
    samples
}

pub fn run_native_selfplay(total_games: usize, threads: usize, out_bin: &str) {
    let t0 = Instant::now();
    let actual_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(threads)
        .max(threads);
    let per_thread = total_games / actual_threads;
    let counter = Arc::new(AtomicUsize::new(0));
    let mut handles = Vec::new();

    println!("[Turbo 64-bit Self-Play] Генерирую {} партий в {} потоках...", total_games, actual_threads);

    for tid in 0..actual_threads {
        let cnt = Arc::clone(&counter);
        handles.push(thread::spawn(move || {
            let net = NnueNet::load("custom_net.nnue");
            let tt = AtomicTT::new(1 << 15);
            let mut corr_hist = vec![0i32; 16384];
            let mut rng = Rng(0x9E3779B97F4A7C15u64 ^ ((tid as u64 + 1) * 7919));
            let mut local_buf = Vec::with_capacity(per_thread * 2000);
            let mut total_pos = 0;

            for g in 0..per_thread {
                if (g & 63) == 0 {
                    tt.clear();
                    corr_hist.fill(0);
                }
                total_pos += play_binary_game(&net, &tt, &mut corr_hist, &mut rng, 1200, &mut local_buf);
                let done = cnt.fetch_add(1, Ordering::Relaxed) + 1;
                if done % 2500 == 0 {
                    println!("  [Прогресс] Партий: {}/{} | Скорость: {:.1} партий/сек", done, total_games, done as f64 / t0.elapsed().as_secs_f64());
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
    println!("[ГОТОВО!] {} партий ({} позиций) за {:.1} сек!", total_games, all_pos, t0.elapsed().as_secs_f64());
}
