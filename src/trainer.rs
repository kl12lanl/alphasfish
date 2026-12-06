use crate::board::Engine;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const IN_SZ: usize = 768;
const HID_SZ: usize = 256;

struct Sample {
    us: Vec<usize>,
    them: Vec<usize>,
    target: f32,
}

fn extract_features(engine: &Engine) -> (Vec<usize>, Vec<usize>) {
    let mut fw = Vec::with_capacity(32);
    let mut fb = Vec::with_capacity(32);
    for r in 0..8 {
        let r16 = r << 4;
        let r8 = r << 3;
        for f in 0..8 {
            let p = engine.board[r16 | f];
            if p == 0 { continue; }
            let sq = r8 | f;
            let idx = (p - 1) as usize;
            let opp_idx = if idx < 6 { idx + 6 } else { idx - 6 };
            fw.push(idx * 64 + sq);
            fb.push(opp_idx * 64 + (sq ^ 56));
        }
    }
    if engine.side == 0 { (fw, fb) } else { (fb, fw) }
}

fn collect_positions(pgn_path: &str, max_pos: usize) -> Vec<(Vec<String>, Vec<usize>, Vec<usize>)> {
    let file = match File::open(pgn_path) {
        Ok(f) => f,
        Err(_) => return Vec::new(),
    };
    let reader = BufReader::new(file);
    let mut positions = Vec::with_capacity(max_pos);
    let mut engine = Engine::new();
    let mut game_moves: Vec<String> = Vec::new();
    let mut seed: u64 = 0x123456789ABCDEF;

    let mut parse_line = |line: &str, out: &mut Vec<(Vec<String>, Vec<usize>, Vec<usize>)>| {
        for tok in line.split_whitespace() {
            if tok.ends_with('.') || tok == "1-0" || tok == "0-1" || tok == "1/2-1/2" || tok == "*" {
                continue;
            }
            if tok.len() >= 4 {
                game_moves.push(tok.to_string());
            }
        }
    };

    for line in reader.lines().flatten() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') {
            if !game_moves.is_empty() {
                engine.init_board();
                let mut hist = Vec::with_capacity(game_moves.len());
                for (ply, mv) in game_moves.iter().enumerate() {
                    let mut legal = Vec::with_capacity(48);
                    engine.generate_moves(&mut legal, false, 0);
                    let mut applied = false;
                    for m in legal {
                        if m.to_uci() == *mv {
                            let u = engine.make_move(m);
                            if !engine.in_check(engine.side ^ 1) {
                                engine.acc_stack[0] = engine.acc_stack[engine.ply];
                                engine.ply = 0;
                                hist.push(mv.clone());
                                applied = true;
                                break;
                            }
                            engine.unmake_move(m, u);
                        }
                    }
                    if !applied { break; }
                    seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
                    if ply >= 6 && !engine.in_check(engine.side) && (seed % 100) < 60 {
                       if ply >= 6 && !engine.in_check(engine.side) && (seed % 100) < 60 {
                        let (us, them) = extract_features(&engine);
                        positions.push((hist.clone(), us, them));
                        if positions.len() >= max_pos { return positions; }
                    }
                }
                game_moves.clear();
            }
        } else if !trimmed.is_empty() {
            parse_line(trimmed, &mut positions);
            if positions.len() >= max_pos { break; }
        }
    }
    positions
}

fn label_with_stockfish(
    chunk: Vec<(Vec<String>, Vec<usize>, Vec<usize>)>,
    sf_path: &str,
) -> Vec<Sample> {
    let mut child = match Command::new(sf_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(_) => return Vec::new(),
    };

    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let mut reader = BufReader::new(stdout);

    writeln!(stdin, "uci\nisready").unwrap();
    stdin.flush().unwrap();
    let mut line = String::new();
    while reader.read_line(&mut line).unwrap_or(0) > 0 {
        if line.trim() == "readyok" { break; }
        line.clear();
    }

    let mut samples = Vec::with_capacity(chunk.len());
    for (moves, us, them) in chunk {
        writeln!(stdin, "position startpos moves {}", moves.join(" ")).unwrap();
        writeln!(stdin, "go nodes 1200").unwrap();
        stdin.flush().unwrap();

        let mut last_cp: Option<i32> = None;
        loop {
            line.clear();
            if reader.read_line(&mut line).unwrap_or(0) == 0 { break; }
            let trimmed = line.trim();
            if trimmed.starts_with("info ") {
                let parts: Vec<&str> = trimmed.split_whitespace().collect();
                for i in 0..parts.len() {
                    if parts[i] == "score" && i + 2 < parts.len() {
                        if parts[i + 1] == "cp" {
                            last_cp = parts[i + 2].parse().ok();
                        } else if parts[i + 1] == "mate" {
                            let m: i32 = parts[i + 2].parse().unwrap_or(0);
                            last_cp = Some(if m > 0 { 2000 } else { -2000 });
                        }
                    }
                }
            } else if trimmed.starts_with("bestmove") {
                break;
            }
        }

        if let Some(cp) = last_cp {
            let target = (cp as f32 / 400.0).tanh();
            samples.push(Sample { us, them, target });
        }
    }

    let _ = writeln!(stdin, "quit");
    let _ = child.wait();
    samples
}

pub fn run_native_trainer(pgn_path: &str, out_nnue: &str) {
    let t0 = Instant::now();
    let sf_path = if std::path::Path::new("/usr/games/stockfish").exists() {
        "/usr/games/stockfish"
    } else {
        "stockfish"
    };

    println!("[Rust Trainer 1/3] Собираю позиции из {}...", pgn_path);
    let raw = collect_positions(pgn_path, 120_000);
    if raw.is_empty() {
        println!("[-] Не найдено позиций для обучения.");
        return;
    }
    println!("[Rust Trainer 2/3] Размечаю {} позиций через Stockfish в 2 потока...", raw.len());

    let mid = raw.len() / 2;
    let mut right = raw;
    let left = right.split_off(mid);
    let sf1 = sf_path.to_string();
    let sf2 = sf_path.to_string();

    let h1 = thread::spawn(move || label_with_stockfish(left, &sf1));
    let h2 = thread::spawn(move || label_with_stockfish(right, &sf2));

    let mut samples = h1.join().unwrap();
    samples.extend(h2.join().unwrap());
    let n = samples.len();
    if n == 0 {
        println!("[-] Stockfish не ответил ни на одну позицию.");
        return;
    }

    println!("[Rust Trainer 3/3] Обучаю NNUE (768->256->1) на {} позициях за 25 эпох...", n);
    let mut seed: u64 = 42;
    let mut rand_f32 = || -> f32 {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
        ((seed % 10000) as f32 / 5000.0 - 1.0) * 0.05
    };

    let mut w1 = vec![0.0f32; IN_SZ * HID_SZ];
    for v in w1.iter_mut() { *v = rand_f32(); }
    let mut b1 = vec![0.0f32; HID_SZ];
    let mut w2 = vec![0.0f32; HID_SZ * 2];
    for v in w2.iter_mut() { *v = rand_f32(); }
    let mut b2 = 0.0f32;

    let epochs = 25;
    let lr = 0.004f32;
    let mut order: Vec<usize> = (0..n).collect();

    for ep in 1..=epochs {
        for i in (1..n).rev() {
            seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
            order.swap(i, (seed as usize) % (i + 1));
        }

        let mut loss_sum = 0.0f32;
        let mut h_us = [0.0f32; HID_SZ];
        let mut h_them = [0.0f32; HID_SZ];

        for &idx in &order {
            let s = &samples[idx];
            h_us.copy_from_slice(&b1);
            h_them.copy_from_slice(&b1);

            for &f in &s.us {
                let row = &w1[f * HID_SZ..(f + 1) * HID_SZ];
                for j in 0..HID_SZ { h_us[j] += row[j]; }
            }
            for &f in &s.them {
                let row = &w1[f * HID_SZ..(f + 1) * HID_SZ];
                for j in 0..HID_SZ { h_them[j] += row[j]; }
            }

            let mut sum = b2;
            for j in 0..HID_SZ {
                let au = h_us[j].clamp(0.0, 1.0);
                let at = h_them[j].clamp(0.0, 1.0);
                sum += au * w2[j] + at * w2[HID_SZ + j];
            }

            let pred = sum.tanh();
            let diff = pred - s.target;
            loss_sum += diff * diff;

            let d_out = 2.0 * diff * (1.0 - pred * pred);
            b2 -= lr * d_out;

            for j in 0..HID_SZ {
                let au = h_us[j].clamp(0.0, 1.0);
                let at = h_them[j].clamp(0.0, 1.0);
                let w2_u = w2[j];
                let w2_t = w2[HID_SZ + j];
                w2[j] -= lr * d_out * au;
                w2[HID_SZ + j] -= lr * d_out * at;

                let gu = if h_us[j] > 0.0 && h_us[j] < 1.0 { d_out * w2_u } else { 0.0 };
                let gt = if h_them[j] > 0.0 && h_them[j] < 1.0 { d_out * w2_t } else { 0.0 };

                b1[j] -= lr * (gu + gt);
                if gu != 0.0 {
                    for &f in &s.us { w1[f * HID_SZ + j] -= lr * gu; }
                }
                if gt != 0.0 {
                    for &f in &s.them { w1[f * HID_SZ + j] -= lr * gt; }
                }
            }
        }

        if ep % 5 == 0 || ep == 1 {
            println!("  Эпоха {}/{} | MSE Loss: {:.5}", ep, epochs, loss_sum / n as f32);
        }
    }

    let file = File::create(out_nnue).expect("Ошибка создания custom_net.nnue");
    let mut writer = BufWriter::new(file);
    for &v in &w1 {
        let q = (v * 127.0).round().clamp(-32000.0, 32000.0) as i16;
        writer.write_all(&q.to_le_bytes()).unwrap();
    }
    for &v in &b1 {
        let q = (v * 127.0).round().clamp(-32000.0, 32000.0) as i16;
        writer.write_all(&q.to_le_bytes()).unwrap();
    }
for &v in &w2 {
let q = (v * 1000.0).round().clamp(-32000.0, 32000.0) as i16;
writer.write_all(&q.to_le_bytes()).unwrap();
}
let b2_q = (b2 * 1000.0 * 64.0).round() as i32;
writer.write_all(&b2_q.to_le_bytes()).unwrap();
writer.flush().unwrap();
println!(
"[ГОТОВО!] Веса '{}' обучены на чистом Rust за {:.1} сек!",
out_nnue,
t0.elapsed().as_secs_f64()
);
}
