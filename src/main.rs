mod bb;
mod book;
mod eval;
mod movegen;
mod pos;
mod search;
mod selfplay;
mod syzygy;
mod trainer;

use book::OpeningBook;
use eval::NnueNet;
use movegen::MoveList;
use pos::{Move, Position};
use search::{search_smp, AtomicTT, DEFAULT_TT_ENTRIES};
use std::io::{self, BufRead, Write};
use std::sync::Arc;
use std::time::Instant;

fn parse_time(line: &str, side: usize) -> (u128, u64) {
    let mut wtime: Option<u128> = None;
    let mut btime: Option<u128> = None;
    let mut winc = 0u128;
    let mut binc = 0u128;
    let mut movetime: Option<u128> = None;
    let mut nodes = 0u64;

    let p: Vec<&str> = line.split_whitespace().collect();
    let mut i = 1;
    while i < p.len() {
        match p[i] {
            "wtime" if i + 1 < p.len() => { wtime = p[i + 1].parse().ok(); i += 1; }
            "btime" if i + 1 < p.len() => { btime = p[i + 1].parse().ok(); i += 1; }
            "winc" if i + 1 < p.len() => { winc = p[i + 1].parse().unwrap_or(0); i += 1; }
            "binc" if i + 1 < p.len() => { binc = p[i + 1].parse().unwrap_or(0); i += 1; }
            "movetime" if i + 1 < p.len() => { movetime = p[i + 1].parse().ok(); i += 1; }
            "nodes" if i + 1 < p.len() => { nodes = p[i + 1].parse().unwrap_or(0); i += 1; }
            _ => {}
        }
        i += 1;
    }

    if nodes > 0 { return (60_000, nodes); }
    if let Some(mt) = movetime { return (mt.max(15), 0); }
    let (t, inc) = if side == 0 { (wtime, winc) } else { (btime, binc) };
    if let Some(rem) = t {
        (((rem / 25) + (inc * 3 / 4)).clamp(40, (rem / 2).max(40)), 0)
    } else {
        (1000, 0)
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() > 1 && args[1] == "selfplay" {
        let games: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(10000);
        selfplay::run_native_selfplay(games, 2, "train_data.bin");
        return;
    }
    if args.len() > 1 && args[1] == "train" {
        trainer::run_native_trainer("train_data.bin", "custom_net.nnue");
        return;
    }

    let mut pos = Position::startpos();
    let net = Arc::new(NnueNet::load("custom_net.nnue"));
    let mut book = OpeningBook::load("book.bin");
    let mut own_book = true;
    let mut syzygy_enabled = true;
    let mut threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).clamp(1, 64);
    let mut tt = Arc::new(AtomicTT::new(DEFAULT_TT_ENTRIES));

    let stdin = io::stdin();
    let mut stdout = io::stdout();

    for line in stdin.lock().lines().flatten() {
        let line = line.trim();
        if line == "uci" {
            writeln!(stdout, "id name AlphaFish v2.0.0 64-Bit LazySMP NNUE").unwrap();
            writeln!(stdout, "id author kl12lanl").unwrap();
            writeln!(stdout, "option name Hash type spin default 16 min 1 max 2048").unwrap();
            writeln!(stdout, "option name Threads type spin default {} min 1 max 64", threads).unwrap();
            writeln!(stdout, "option name OwnBook type check default true").unwrap();
            writeln!(stdout, "option name BookPath type string default book.bin").unwrap();
            writeln!(stdout, "option name SyzygyEnabled type check default true").unwrap();
            writeln!(stdout, "uciok").unwrap();
            stdout.flush().unwrap();
        } else if line == "isready" {
            writeln!(stdout, "readyok").unwrap();
            stdout.flush().unwrap();
        } else if line == "ucinewgame" {
            tt.clear();
        } else if line.starts_with("setoption name ") {
            let rest = &line[15..];
            if let Some(v_idx) = rest.find(" value ") {
                let name = rest[..v_idx].trim().to_lowercase();
                let val = rest[v_idx + 7..].trim();
                match name.as_str() {
                    "hash" => {
                        if let Ok(mb) = val.parse::<usize>() {
                            let entries = (mb.clamp(1, 2048) * 1024 * 1024) / 16;
                            tt = Arc::new(AtomicTT::new(entries));
                        }
                    }
                    "threads" => {
                        if let Ok(t) = val.parse::<usize>() {
                            threads = t.clamp(1, 64);
                        }
                    }
                    "ownbook" => { own_book = val.eq_ignore_ascii_case("true"); }
                    "bookpath" => { book = OpeningBook::load(val); }
                    "syzygyenabled" => { syzygy_enabled = val.eq_ignore_ascii_case("true"); }
                    _ => {}
                }
            }
        } else if line.starts_with("position") {
            if let Some(f_idx) = line.find("fen ") {
                let rest = &line[f_idx + 4..];
                let fen = if let Some(m_idx) = rest.find(" moves") { &rest[..m_idx] } else { rest };
                pos.load_fen(fen);
            } else {
                pos = Position::startpos();
            }
            if let Some(m_idx) = line.find(" moves") {
                let empty_hist = [[0i32; 64]; 12];
                for uci in line[m_idx + 6..].split_whitespace() {
                    let target = uci.trim().to_lowercase();
                    let mut list = MoveList::new();
                    pos.generate_moves(&mut list, false, Move::NULL, Move::NULL, Move::NULL, &empty_hist);
                    for i in 0..list.len {
                        let m = list.list[i].mv;
                        if m.to_uci() == target {
                            let u = pos.make_move(m);
                            if !pos.in_check(pos.side ^ 1) {
                                break;
                            }
                            pos.unmake_move(m, u);
                        }
                    }
                }
            }
        } else if line.starts_with("go") {
            if own_book {
                if let Some(book_mv) = book.probe(&pos) {
                    writeln!(stdout, "info string book move\nbestmove {}", book_mv).unwrap();
                    stdout.flush().unwrap();
                    continue;
                }
            }
            if syzygy_enabled {
                if let Some(tb_mv) = syzygy::probe_syzygy_online(&pos) {
                    writeln!(stdout, "info string syzygy 7-men move\nbestmove {}", tb_mv).unwrap();
                    stdout.flush().unwrap();
                    continue;
                }
            }

            let t0 = Instant::now();
            let (limit_ms, max_nodes) = parse_time(line, pos.side);
            let (best_mv, score, depth, total_nodes) = search_smp(&mut pos, &net, &tt, threads, 32, limit_ms, max_nodes);
            let sec = t0.elapsed().as_secs_f64();
            let nps = if sec > 0.0 { (total_nodes as f64 / sec) as u64 } else { total_nodes };
            writeln!(stdout, "info depth {} score cp {} nodes {} nps {}", depth, score, total_nodes, nps).unwrap();
            writeln!(stdout, "bestmove {}", best_mv.to_uci()).unwrap();
            stdout.flush().unwrap();
        } else if line == "quit" {
            break;
        }
    }
}
