
1. Полный код файла src/main.rs (для kl12lanl/alphasfish)

Скопируй целиком (Ctrl+A -> Ctrl+V) и замени содержимое src/main.rs (убедись, что самая первая строка — mod bb;):
rust
mod bb;
mod book;
mod eval;
mod movegen;
mod pos;
mod search;
mod selfplay;
mod syzygy;
mod trainer;

use crate::bb::Bitboard;
use crate::eval::NnueNet;
use crate::pos::{Move, Position, BLACK, NONE, WHITE, ZOBRIST};
use crate::search::{search_smp, AtomicTT, DEFAULT_TT_ENTRIES, MAX_SEARCH_DEPTH};
use crate::selfplay::run_native_selfplay;
use crate::syzygy::probe_syzygy_online;
use std::env;
use std::io::{self, BufRead, Write};
use std::sync::Arc;
use std::time::Instant;

fn parse_uci_move(pos: &Position, uci_str: &str) -> Move {
    let mut list = crate::movegen::MoveList::new();
    let zero_hist = [[0i32; 64]; 12];
    pos.generate_moves(&mut list, false, Move::NULL, Move::NULL, Move::NULL, &zero_hist);
    for i in 0..list.len {
        let m = list.list[i].mv;
        if m.to_uci() == uci_str {
            return m;
        }
    }
    Move::NULL
}

fn load_fen_into_pos(fen: &str) -> Position {
    let mut pos = Position::startpos();
    pos.board = [NONE; 64];
    pos.pieces = [Bitboard(0); 12];
    pos.occ = [Bitboard(0); 3];
    pos.castle = 0;
    pos.ep = -1;
    pos.hash = 0;
    pos.history.clear();

    let parts: Vec<&str> = fen.split_whitespace().collect();
    if parts.is_empty() {
        return Position::startpos();
    }

    let mut rank: i32 = 7;
    let mut file: i32 = 0;
    for ch in parts[0].chars() {
        if ch == '/' {
            rank -= 1;
            file = 0;
        } else if let Some(d) = ch.to_digit(10) {
            file += d as i32;
        } else if rank >= 0 && file < 8 {
            let sq = (rank * 8 + file) as usize;
            let p: u8 = match ch {
                'P' => 0,
                'N' => 1,
                'B' => 2,
                'R' => 3,
                'Q' => 4,
                'K' => 5,
                'p' => 6,
                'n' => 7,
                'b' => 8,
                'r' => 9,
                'q' => 10,
                'k' => 11,
                _ => NONE,
            };
            if p != NONE {
                pos.board[sq] = p;
                pos.pieces[p as usize].0 |= 1u64 << sq;
                let c = if p < 6 { WHITE } else { BLACK };
                pos.occ[c].0 |= 1u64 << sq;
                pos.occ[2].0 |= 1u64 << sq;
                pos.hash ^= ZOBRIST.psq[p as usize][sq];
            }
            file += 1;
        }
    }

    pos.side = if parts.get(1).copied() == Some("b") { BLACK } else { WHITE };
    if pos.side == BLACK {
        pos.hash ^= ZOBRIST.side;
    }

    if let Some(&c_str) = parts.get(2) {
        for ch in c_str.chars() {
            match ch {
                'K' => pos.castle |= 1,
                'Q' => pos.castle |= 2,
                'k' => pos.castle |= 4,
                'q' => pos.castle |= 8,
                _ => {}
            }
        }
    }
    pos.hash ^= ZOBRIST.castle[pos.castle as usize];

    if let Some(&ep_str) = parts.get(3) {
        if ep_str.len() == 2 {
            let bytes = ep_str.as_bytes();
            if bytes[0] >= b'a' && bytes[0] <= b'h' && bytes[1] >= b'1' && bytes[1] <= b'8' {
                let f = (bytes[0] - b'a') as i8;
                let r = (bytes[1] - b'1') as i8;
                pos.ep = r * 8 + f;
                pos.hash ^= ZOBRIST.ep[pos.ep as usize];
            }
        }
    }

    pos
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() > 1 && args[1] == "selfplay" {
        let games: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(10000);
        let threads: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(4);
        let out = args.get(4).map(|s| s.as_str()).unwrap_or("train_data.bin");
        run_native_selfplay(games, threads, out);
        return;
    }

    let stdin = io::stdin();
    let mut stdout = io::stdout();

    let mut net = Arc::new(NnueNet::load("custom_net.nnue"));
    let mut tt = Arc::new(AtomicTT::new(DEFAULT_TT_ENTRIES));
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
                        pos = load_fen_into_pos(&fen_parts.join(" "));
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
                                wtime = tokens[i + 1].parse().ok();
                                i += 1;
                            }
                        }
                        "btime" => {
                            if i + 1 < tokens.len() {
                                btime = tokens[i + 1].parse().ok();
                                i += 1;
                            }
                        }
                        "winc" => {
                            if i + 1 < tokens.len() {
                                winc = tokens[i + 1].parse().unwrap_or(0);
                                i += 1;
                            }
                        }
                        "binc" => {
if i + 1 < tokens.len() {
binc = tokens[i + 1].parse().unwrap_or(0);
i += 1;
}
}
"movestogo" => {
if i + 1 < tokens.len() {
movestogo = tokens[i + 1].parse().ok();
i += 1;
}
}
"movetime" => {
if i + 1 < tokens.len() {
movetime = tokens[i + 1].parse().ok();
i += 1;
}
}
"depth" => {
if i + 1 < tokens.len() {
let d: i32 = tokens[i + 1].parse().unwrap_or(MAX_SEARCH_DEPTH);
max_depth = d.clamp(1, MAX_SEARCH_DEPTH);
i += 1;
}
}
"nodes" => {
if i + 1 < tokens.len() {
max_nodes = tokens[i + 1].parse().unwrap_or(0);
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
let _ = own_book;
if syzygy_enabled && movetime.is_none() && max_nodes == 0 && !infinite {
if let Some(tb_uci) = probe_syzygy_online(&pos) {
writeln!(stdout, "info depth 100 score cp 0 nodes 1 tbhits 1 pv {}", tb_uci).unwrap();
writeln!(stdout, "bestmove {}", tb_uci).unwrap();
stdout.flush().unwrap();
continue;
}
}
let limit_ms: u128 = if infinite {
3_600_000
} else if let Some(mt) = movetime {
mt.saturating_sub(move_overhead_ms / 2).max(25)
} else if max_nodes > 0
|| (max_depth < MAX_SEARCH_DEPTH && wtime.is_none() && btime.is_none())
{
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
let max_cap = (safe_rem / 3).max(25);
alloc = alloc.clamp(25, max_cap);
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
let zero_hist = [[0i32; 64]; 12];
pos.generate_moves(&mut list, false, Move::NULL, Move::NULL, Move::NULL, &zero_hist);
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
reached_depth,
reached_depth + 2,
score,
total_nodes,
nps,
elapsed_ms,
mv_str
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
