mod bb;
mod book;
mod eval;
mod movegen;
mod pos;
mod search;
mod selfplay;
mod trainer;

use book::OpeningBook;
use eval::NnueNet;
use movegen::MoveList;
use pos::{Move, Position};
use search::{Searcher, TTEntry, TT_SIZE};
use std::io::{self, BufRead, Write};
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
    let net = NnueNet::load("custom_net.nnue");
    let book = OpeningBook::load("book.bin");
    let mut tt = vec![TTEntry::default(); TT_SIZE];
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    for line in stdin.lock().lines().flatten() {
        let line = line.trim();
        if line == "uci" {
            writeln!(stdout, "id name AlphaFish v2.0 Bitboard\nid author You\nuciok").unwrap();
            stdout.flush().unwrap();
        } else if line == "isready" {
            writeln!(stdout, "readyok").unwrap();
            stdout.flush().unwrap();
        } else if line == "ucinewgame" {
            tt.fill(TTEntry::default());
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
            if let Some(book_mv) = book.probe(&pos) {
                writeln!(stdout, "info string book move\nbestmove {}", book_mv).unwrap();
                stdout.flush().unwrap();
                continue;
            }

            let (limit_ms, max_nodes) = parse_time(line, pos.side);
            let mut searcher = Searcher {
                pos: &mut pos,
                net: &net,
                tt: &mut tt,
                killers: [[Move::NULL; 2]; 64],
                history: [[0; 64]; 12],
                nodes: 0,
                max_nodes,
                start_time: Instant::now(),
                time_limit_ms: limit_ms,
                stop: false,
            };

            let (best_mv, score, depth) = searcher.search_root(32);
            let sec = searcher.start_time.elapsed().as_secs_f64();
            let nps = if sec > 0.0 { (searcher.nodes as f64 / sec) as u64 } else { searcher.nodes };
            writeln!(stdout, "info depth {} score cp {} nodes {} nps {}", depth, score, searcher.nodes, nps).unwrap();
            writeln!(stdout, "bestmove {}", best_mv.to_uci()).unwrap();
            stdout.flush().unwrap();
        } else if line == "quit" {
            break;
        }
    }
}
