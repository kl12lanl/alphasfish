use crate::board::Engine;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::process::{Command, Stdio};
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
                        let (us, them) = extract_features(&engine);
                        positions.push((hist.clone(), us, them));
                        if positions.len() >= max_pos { return positions; }
                    }
                }
                game_moves.clear();
            }
        } else if !trimmed.is_empty() {
            for tok in trimmed.split_whitespace() {
                if tok.ends_with('.') || tok == "1-0" || tok == "0-1" || tok == "1/2-1/2" || tok == "*" {
                    continue;
                }
                if tok.len() >= 4 { game_moves.push(tok.to_string()); }
            }
        }
    }
    positions
}

fn label_with_stockfish(chunk: Vec<(Vec<String>, Vec<usize>, Vec<usize>)>, sf_path: &str) -> Vec<Sample> {
    let mut child = match Command::new(sf_path).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn() {
        Ok(c) => c,
        Err(_) => return Vec::new(),
    };
    let mut stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());

    writeln!(stdin, "uci\nisready").unwrap();
    stdin.flush().unwrap();
    let mut line = String::new();
    while reader.read_line(&mut line).unwrap_or(0) > 0 {
        if line.trim() == "readyok" { break; }
        line.clear();
    }

    let mut samples = Vec::with_capacity(chunk.len());
    for (moves, us, them) in chunk {
        writeln!(stdin, "position startpos moves {}\ngo nodes 1200", moves.join(" ")).unwrap();
        stdin.flush().unwrap();
        let mut last_cp: Option<i32> = None;
        loop {
            line.clear();
            if reader.read_line(&mut line).unwrap_or(0) == 0 { break; }
            let t = line.trim();
            if t.starts_with("info ") {
                let p: Vec<&str> = t.split_whitespace().collect();
                for i in 0..p.len() {
                    if p[i] == "score" && i + 2 < p.len() {
                        if p[i + 1] == "cp" { last_cp = p[i + 2].parse().ok(); }
                        else if p[i + 1] == "mate" {
                            let m: i32 = p[i + 2].parse().unwrap_or(0);
                            last_cp = Some(if m > 0 { 2000 } else { -2000 });
                        }
                    }
                }
            } else if t.starts_with("bestmove") { break; }
        }
        if let Some(cp) = last_cp {
            samples.push(Sample { us, them, target: (cp as f32 / 400.0).tanh() });
        }
    }
    let _ = writeln!(stdin, "quit");
    let _ = child.wait();
    samples
}

pub fn run_native_trainer(pgn_path: &str, out_nnue: &str) {
    let t0 = Instant::now();
    let sf = if std::path::Path::new("/usr/games/stockfish").exists() { "/usr/games/stockfish" } else { "stockfish" };
    println!("[Rust Trainer 1/3] Собираю позиции из {}...", pgn_path);
    let mut right = collect_positions(pgn_path, 120_000);
    if right.is_empty() { println!("[-] Нет позиций."); return; }
    println!("[Rust Trainer 2/3] Размечаю {} позиций через Stockfish в 2 потока...", right.len());

    let left = right.split_off(right.len() / 2);
    let (sf1, sf2) = (sf.to_string(), sf.to_string());
    let h1 = thread::spawn(move || label_with_stockfish(left, &sf1));
    let h2 = thread::spawn(move || label_with_stockfish(right, &sf2));
    let mut samples = h1.join().unwrap();
    samples.extend(h2.join().unwrap());
    let n = samples.len();
    if n == 0 { println!("[-] Stockfish не ответил."); return; }

    println!("[Rust Trainer 3/3] Обучаю NNUE на {} позициях за 25 эпох...", n);
    let mut seed: u64 = 42;
    let mut rng = || -> f32 {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
        ((seed % 10000) as f32 / 5000.0 - 1.0) * 0.05
    };
    let mut w1: Vec<f32> = (0..IN_SZ * HID_SZ).map(|_| rng()).collect();
    let mut b1 = vec![0.0f32; HID_SZ];
    let mut w2: Vec<f32> = (0..HID_SZ * 2).map(|_| rng()).collect();
    let mut b2 = 0.0f32;
    let mut order: Vec<usize> = (0..n).collect();

    for ep in 1..=25 {
        for i in (1..n).rev() {
            seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
            order.swap(i, (seed as usize) % (i + 1));
        }
        let mut loss = 0.0f32;
        let (mut hu, mut ht) = ([0.0f32; HID_SZ], [0.0f32; HID_SZ]);
        for &idx in &order {
            let s = &samples[idx];
            hu.copy_from_slice(&b1);
            ht.copy_from_slice(&b1);
            for &f in &s.us { for j in 0..HID_SZ { hu[j] += w1[f * HID_SZ + j]; } }
            for &f in &s.them { for j in 0..HID_SZ { ht[j] += w1[f * HID_SZ + j]; } }
            let mut sum = b2;
            for j in 0..HID_SZ {
                sum += hu[j].clamp(0.0, 1.0) * w2[j] + ht[j].clamp(0.0, 1.0) * w2[HID_SZ + j];
            }
            let pred = sum.tanh();
            let diff = pred - s.target;
            loss += diff * diff;
            let dout = 2.0 * diff * (1.0 - pred * pred);
            b2 -= 0.004 * dout;
            for j in 0..HID_SZ {
                let (au, at) = (hu[j].clamp(0.0, 1.0), ht[j].clamp(0.0, 1.0));
                let (w2u, w2t) = (w2[j], w2[HID_SZ + j]);
                w2[j] -= 0.004 * dout * au;
                w2[HID_SZ + j] -= 0.004 * dout * at;
                let gu = if hu[j] > 0.0 && hu[j] < 1.0 { dout * w2u } else { 0.0 };
                let gt = if ht[j] > 0.0 && ht[j] < 1.0 { dout * w2t } else { 0.0 };
                b1[j] -= 0.004 * (gu + gt);
                if gu != 0.0 { for &f in &s.us { w1[f * HID_SZ + j] -= 0.004 * gu; } }
                if gt != 0.0 { for &f in &s.them { w1[f * HID_SZ + j] -= 0.004 * gt; } }
            }
        }
        if ep % 5 == 0 || ep == 1 { println!("  Эпоха {}/25 | Loss: {:.5}", ep, loss / n as f32); }
    }

    let mut w = BufWriter::new(File::create(out_nnue).unwrap());
    for &v in &w1 { w.write_all(&((v * 127.0).round().clamp(-32000.0, 32000.0) as i16).to_le_bytes()).unwrap(); }
    for &v in &b1 { w.write_all(&((v * 127.0).round().clamp(-32000.0, 32000.0) as i16).to_le_bytes()).unwrap(); }
    for &v in &w2 { w.write_all(&((v * 1000.0).round().clamp(-32000.0, 32000.0) as i16).to_le_bytes()).unwrap(); }
    w.write_all(&((b2 * 64000.0).round() as i32).to_le_bytes()).unwrap();
    w.flush().unwrap();
    println!("[ГОТОВО!] Веса '{}' обучены на чистом Rust за {:.1} сек!", out_nnue, t0.elapsed().as_secs_f64());
}
