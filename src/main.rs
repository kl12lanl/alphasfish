mod bb;
mod book;
mod eval;
mod movegen;
mod pos;
mod search;
mod selfplay;
mod syzygy;
mod trainer;

use crate::book::PolyglotBook;
use crate::eval::NnueNet;
use crate::pos::{Move, Position, WHITE};
use crate::search::{search_smp, AtomicTT, DEFAULT_TT_ENTRIES, MAX_SEARCH_DEPTH};
use crate::selfplay::run_native_selfplay;
use crate::syzygy::probe_syzygy_wdl;
use crate::trainer::train_nnue_from_bin;
use std::env;
use std::io::{self, BufRead, Write};
use std::sync::Arc;
use std::time::Instant;

fn parse_uci_move(pos: &Position, uci_str: &str) -> Move {
    let mut list = crate::movegen::MoveList::new();
    let empty_hist = [[0i32; 64]; 12];
    pos.generate_moves(&mut list, false, Move::NULL, Move::NULL, Move::NULL, &empty_hist);
    for i in 0..list.len {
        let m = list.list[i].mv;
        if m.to_uci() == uci_str {
            return m;
        }
    }
    Move::NULL
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() > 1 {
        match args[1].as_str() {
            "selfplay" => {
                let games = args.get(2).and_then(|s| s.parse::<usize>().ok()).unwrap_or(10000);
                let threads = args.get(3).and_then(|s| s.parse::<usize>().ok()).unwrap_or(4);
                let out = args.get(4).map(|s| s.as_str()).unwrap_or("train_data.bin");
                run_native_selfplay(games, threads, out);
                return;
            }
            "train" => {
                let data_path = args.get(2).map(|s| s.as_str()).unwrap_or("train_data.bin");
                let net_path = args.get(3).map(|s| s.as_str()).unwrap_or("custom_net.nnue");
                let epochs = args.get(4).and_then(|s| s.parse::<usize>().ok()).unwrap_or(15);
                train_nnue_from_bin(data_path, net_path, epochs);
                return;
            }
            _ => {}
        }
    }

    let stdin = io::stdin();
    let mut stdout = io::stdout();

    let mut net = Arc::new(NnueNet::load("custom_net.nnue"));
    let mut tt = Arc::new(AtomicTT::new(DEFAULT_TT_ENTRIES));
    let mut book = PolyglotBook::load("book.bin");
    let mut pos = Position::startpos();

    let mut threads: usize = 1;
    let mut own_book: bool = true;
    let mut syzygy_enabled: bool = true;
    let mut move_overhead_ms: u128 = 60;

    for line_res in stdin.lock().lines() {
        let line = match line_res {
            Ok(l) => l.trim().to_string(),
            Err(_) => break,
        };
        if line.is_empty() {
            continue;
        }

        let tokens: Vec<&str> = line.split_whitespace().collect();
        match tokens[0] {
            "uci" => {
                writeln!(stdout, "id name AlphaFish v2.0 64-Bit NNUE").unwrap();
                writeln!(stdout, "id author kl12lanl").unwrap();
                writeln!(stdout, "option name Hash type spin default 128 min 1 max 4096").unwrap();
                writeln!(stdout, "option name Threads type spin default 1 min 1 max 64").unwrap();
                writeln!(stdout, "option name OwnBook type check default true").unwrap();
                writeln!(stdout, "option name SyzygyEnabled type check default true").unwrap();
                writeln!(stdout, "option name MoveOverhead type spin default 60 min 0 max 2000").unwrap();
                writeln!(stdout, "uciok").unwrap();
                stdout.flush().unwrap();
            }
            "isready" => {
                writeln!(stdout, "readyok").unwrap();
                stdout.flush().unwrap();
            }
            "setoption" => {
                if let (Some(name_idx), Some(val_idx)) = (
                    tokens.iter().position(|&t| t.eq_ignore_ascii_case("name")),
                    tokens.iter().position(|&t| t.eq_ignore_ascii_case("value")),
                ) {
                    if name_idx + 1 < val_idx && val_idx + 1 < tokens.len() {
                        let opt_name = tokens[name_idx + 1..val_idx].join(" ").to_lowercase();
                        let opt_val = tokens[val_idx + 1];
                        match opt_name.as_str() {
                            "hash" => {
                                if let Ok(mb) = opt_val.parse::<usize>() {
                                    let entries = ((mb.clamp(1, 4096) * 1024 * 1024) / 16).max(1024);
                                    tt = Arc::new(AtomicTT::new(entries));
                                }
                            }
                            "threads" => {
                                if let Ok(t) = opt_val.parse::<usize>() {
                                    threads = t.clamp(1, 64);
                                }
                            }
                            "ownbook" => {
                                own_book = opt_val.eq_ignore_ascii_case("true");
                            }
                            "syzygyenabled" => {
                                syzygy_enabled = opt_val.eq_ignore_ascii_case("true");
                            }
                            "moveoverhead" => {
                                if let Ok(ov) = opt_val.parse::<u128>() {
                                    move_overhead_ms = ov.clamp(0, 2000);
                                }
                            }
                            "evalfile" => {
                                net = Arc::new(NnueNet::load(opt_val));
                            }
                            "bookfile" => {
                                book = PolyglotBook::load(opt_val);
                            }
                            _ => {}
                        }
                    }
                }
            }
            "ucinewgame" => {
                tt.clear();
                pos = Position::startpos();
            }
            "position" => {
                let mut idx = 1;
                if idx < tokens.len() && tokens[idx] == "startpos" {
                    pos = Position::startpos();
                    idx += 1;
                } else if idx < tokens.len() && tokens[idx] == "fen" {
                    idx += 1;
                    let mut fen_parts = Vec::new();
                    while idx < tokens.len() && tokens[idx] != "moves" {
                        fen_parts.push(tokens[idx]);
                        idx += 1;
                    }
                    if !fen_parts.is_empty() {
                        pos = Position::from_fen(&fen_parts.join(" "));
                    }
                }

                if idx < tokens.len() && tokens[idx] == "moves" {
                    idx += 1;
                    while idx < tokens.len() {
                        let m = parse_uci_move(&pos, tokens[idx]);
                        if m != Move::NULL {
                            pos.make_move(m);
                        }
                        idx += 1;
                    }
                }
            }
            "go" => {
                let mut wtime: Option<u128> = None;
                let mut btime: Option<u128> = None;
                let mut winc: u128 = 0;
                let mut binc: u128 = 0;
                let mut movestogo: Option<u128> = None;
                let mut movetime: Option<u128> = None;
                let mut max_depth: i32 = MAX_SEARCH_DEPTH;
                let mut max_nodes: u64 = 0;
                let mut infinite = false;

                let mut i = 1;
                while i < tokens.len() {
                    match tokens[i] {
                        "wtime" => {
                            if i + 1 < tokens.len() {
                                wtime = tokens[i + 1].parse::<u128>().ok();
                                i += 1;
                            }
                        }
                        "btime" => {
                            if i + 1 < tokens.len() {
                                btime = tokens[i + 1].parse::<u128>().ok();
                                i += 1;
                            }
                        }
                        "winc" => {
                            if i + 1 < tokens.len() {
                                winc = tokens[i + 1].parse::<u128>().unwrap_or(0);
                                i += 1;
                            }
                        }
                        "binc" => {
                            if i + 1 < tokens.len() {
                                binc = tokens[i + 1].parse::<u128>().unwrap_or(0);
                                i += 1;
                            }
                        }
                        "movestogo" => {
                            if i + 1 < tokens.len() {
                                movestogo = tokens[i + 1].parse::<u128>().ok();
                                i += 1;
                            }
                        }
                        "movetime" => {
                            if i + 1 < tokens.len() {
                                movetime = tokens[i + 1].parse::<u128>().ok();
                                i += 1;
                            }
                        }
                        "depth" => {
                            if i + 1 < tokens.len() {
                                max_depth = tokens[i + 1].parse::<i32>().unwrap_or(MAX_SEARCH_DEPTH).clamp(1, MAX_SEARCH_DEPTH);
                                i += 1;
                            }
                        }
                        "nodes" => {
                            if i + 1 < tokens.len() {
                                max_nodes = tokens[i + 1].parse::<u64>().unwrap_or(0);
                                i += 1;
                            }
                        }
                        "infinite" => {
                            infinite = true;
                        }
                        _ => {}
                    }
                    i += 1;
                }

                // 1. Проверка встроенной дебютной книги (если не задан жёсткий поиск по глубине/узлам)
if own_book && movetime.is_none() && max_nodes == 0 && !infinite {
if let Some(book_mv) = book.probe(&pos) {
writeln!(stdout, "info depth 1 score cp 0 nodes 1 nps 100000 pv {}", book_mv.to_uci()).unwrap();
writeln!(stdout, "bestmove {}", book_mv.to_uci()).unwrap();
stdout.flush().unwrap();
continue;
}
}
// 2. Проверка 7-фигурных таблиц Syzygy в эндшпиле
if syzygy_enabled && movetime.is_none() && max_nodes == 0 && !infinite {
if let Some((tb_mv, tb_score)) = probe_syzygy_wdl(&pos) {
writeln!(stdout, "info depth 100 score cp {} nodes 1 tbhits 1 pv {}", tb_score, tb_mv.to_uci()).unwrap();
writeln!(stdout, "bestmove {}", tb_mv.to_uci()).unwrap();
stdout.flush().unwrap();
continue;
}
}
// 3. Точный расчёт времени на ход по часам Lichess (wtime / btime / winc / binc)
let limit_ms: u128 = if infinite {
3_600_000
} else if let Some(mt) = movetime {
mt.saturating_sub(move_overhead_ms / 2).max(15)
} else if max_nodes > 0 || (max_depth < MAX_SEARCH_DEPTH && wtime.is_none() && btime.is_none()) {
600_000
} else {
let (rem_ms, inc_ms) = if pos.side == WHITE {
(wtime.unwrap_or(10_000), winc)
} else {
(btime.unwrap_or(10_000), binc)
};
let safe_rem = rem_ms.saturating_sub(move_overhead_ms);
let divisor = movestogo.unwrap_or(26).clamp(10, 45);
let mut alloc = (safe_rem / divisor) + (inc_ms * 3) / 4;
let max_cap = (safe_rem / 3).max(20);
alloc = alloc.clamp(20, max_cap);
alloc
};
let t0 = Instant::now();
let (best_mv, score, reached_depth, total_nodes) = search_smp(
&mut pos,
&net,
&tt,
threads,
max_depth,
limit_ms,
max_nodes,
);
let elapsed_ms = t0.elapsed().as_millis().max(1);
let nps = ((total_nodes as u128) * 1000 / elapsed_ms) as u64;
let final_mv = if best_mv != Move::NULL {
best_mv
} else {
let mut list = crate::movegen::MoveList::new();
let empty_hist = [[0i32; 64]; 12];
pos.generate_moves(&mut list, false, Move::NULL, Move::NULL, Move::NULL, ∅_hist);
let mut fallback = Move::NULL;
for j in 0..list.len {
let m = list.list[j].mv;
let u = pos.make_move(m);
let ok = !pos.in_check(pos.side ^ 1);
pos.unmake_move(m, u);
if ok {
fallback = m;
break;
}
}
fallback
};
let mv_str = if final_mv != Move::NULL {
final_mv.to_uci()
} else {
"0000".to_string()
};
writeln!(
stdout,
"info depth {} seldepth {} score cp {} nodes {} nps {} time {} pv {}",
reached_depth, reached_depth + 2, score, total_nodes, nps, elapsed_ms, mv_str
)
.unwrap();
writeln!(stdout, "bestmove {}", mv_str).unwrap();
stdout.flush().unwrap();
}
"quit" => {
break;
}
_ => {}
}
}
}
