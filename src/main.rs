use std::fs::File;
use std::io::{self, BufRead, Read, Write};
use std::time::Instant;

// === НАСТРОЙКИ ===
const TIME_LIMIT_MS: u128 = 1000;
const MAX_DEPTH: usize = 20;
const NNUE_FILE: &str = "custom_net.nnue";
const INPUT_SIZE: usize = 768;
const HIDDEN_SIZE: usize = 256;
// =================

const PIECE_VAL: [i32; 13] = [
    0, 100, 320, 330, 500, 900, 20000, -100, -320, -330, -500, -900, -20000,
];

const KNIGHT_DIRS: [i32; 8] = [-33, -31, -18, -14, 14, 18, 31, 33];
const BISHOP_DIRS: [i32; 4] = [-17, -15, 15, 17];
const ROOK_DIRS: [i32; 4] = [-16, -1, 1, 16];
const KING_DIRS: [i32; 8] = [-17, -16, -15, -1, 1, 15, 16, 17];

const WK: u8 = 1;
const WQ: u8 = 2;
const BK: u8 = 4;
const BQ: u8 = 8;

struct NNUEWeights {
    feature_weights: Vec<[i16; HIDDEN_SIZE]>,
    feature_bias: [i16; HIDDEN_SIZE],
    output_weights: [i16; HIDDEN_SIZE * 2],
    output_bias: i32,
}

impl NNUEWeights {
    fn load_or_default() -> Self {
        let mut weights = NNUEWeights {
            feature_weights: vec![[0i16; HIDDEN_SIZE]; INPUT_SIZE],
            feature_bias: [0i16; HIDDEN_SIZE],
            output_weights: [0i16; HIDDEN_SIZE * 2],
            output_bias: 0,
        };

        if let Ok(mut file) = File::open(NNUE_FILE) {
            let mut buf = Vec::new();
            if file.read_to_end(&mut buf).is_ok() {
                let expected = (INPUT_SIZE * HIDDEN_SIZE + HIDDEN_SIZE + HIDDEN_SIZE * 2) * 2 + 4;
                if buf.len() >= expected {
                    let mut offset = 0;
                    for f in 0..INPUT_SIZE {
                        for h in 0..HIDDEN_SIZE {
                            weights.feature_weights[f][h] =
                                i16::from_le_bytes([buf[offset], buf[offset + 1]]);
                            offset += 2;
                        }
                    }
                    for h in 0..HIDDEN_SIZE {
                        weights.feature_bias[h] =
                            i16::from_le_bytes([buf[offset], buf[offset + 1]]);
                        offset += 2;
                    }
                    for h in 0..(HIDDEN_SIZE * 2) {
                        weights.output_weights[h] =
                            i16::from_le_bytes([buf[offset], buf[offset + 1]]);
                        offset += 2;
                    }
                    weights.output_bias = i32::from_le_bytes([
                        buf[offset],
                        buf[offset + 1],
                        buf[offset + 2],
                        buf[offset + 3],
                    ]);
                    return weights;
                }
            }
        }

        let base_vals = [100, 320, 330, 500, 900, 0, -100, -320, -330, -500, -900, 0];
        for p in 0..12 {
            for sq in 0..64 {
                let feat = p * 64 + sq;
                let rank = 7 - (sq >> 3) as i32;
                let file_idx = (sq & 7) as i32;
                let pos_bonus = (3 - (3 - file_idx).abs()) * 4 + if p == 0 { rank * 5 } else { 0 };
                let total = base_vals[p] + if p < 6 { pos_bonus } else { -pos_bonus };
                weights.feature_weights[feat][p % HIDDEN_SIZE] = if total > 0 { 64 } else { -64 };
                weights.output_weights[p % HIDDEN_SIZE] = (total.abs() / 2) as i16;
                weights.output_weights[HIDDEN_SIZE + (p % HIDDEN_SIZE)] =
                    -(total.abs() / 2) as i16;
            }
        }
        weights
    }
}

#[derive(Clone, Copy)]
struct Accumulator {
    v: [[i16; HIDDEN_SIZE]; 2],
}

impl Accumulator {
    fn new() -> Self {
        Self {
            v: [[0; HIDDEN_SIZE]; 2],
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
struct Move {
    from: usize,
    to: usize,
    promo: u8,
    flags: u8,
    score: i32,
}

#[derive(Clone, Copy)]
struct UndoState {
    captured: u8,
    castle_rights: u8,
    ep_square: i32,
    wk_sq: usize,
    bk_sq: usize,
}

struct Engine {
    board: [u8; 128],
    side: usize,
    castle_rights: u8,
    ep_square: i32,
    wk_sq: usize,
    bk_sq: usize,
    castle_mask: [u8; 128],
    nnue: NNUEWeights,
    acc_stack: [Accumulator; 64],
    ply: usize,
    nodes: u64,
    stop_search: bool,
    start_time: Instant,
}

impl Engine {
    fn new() -> Self {
        let mut castle_mask = [15u8; 128];
        castle_mask[0x70] &= !WQ;
        castle_mask[0x77] &= !WK;
        castle_mask[0x74] &= !(WK | WQ);
        castle_mask[0x00] &= !BQ;
        castle_mask[0x07] &= !BK;
        castle_mask[0x04] &= !(BK | BQ);

        let mut eng = Self {
            board: [0; 128],
            side: 0,
            castle_rights: 15,
            ep_square: -1,
            wk_sq: 0x74,
            bk_sq: 0x04,
            castle_mask,
            nnue: NNUEWeights::load_or_default(),
            acc_stack: [Accumulator::new(); 64],
            ply: 0,
            nodes: 0,
            stop_search: false,
            start_time: Instant::now(),
        };
        eng.init_board();
        eng
    }

    fn init_board(&mut self) {
        self.board = [0; 128];
        let back_w = 0x0402030506030204u64.to_be_bytes();
        let back_b = 0x0a08090b0c09080au64.to_be_bytes();
        for i in 0..8 {
            self.board[i] = back_b[i];
            self.board[0x10 + i] = 7;
            self.board[0x60 + i] = 1;
            self.board[0x70 + i] = back_w[i];
        }
        self.side = 0;
        self.castle_rights = 15;
        self.ep_square = -1;
        self.wk_sq = 0x74;
        self.bk_sq = 0x04;
        self.refresh_accumulator();
    }

    #[inline(always)]
    fn get_feature_idx(piece: u8, sq64: usize, perspective: usize) -> usize {
        let mut p_idx = (piece - 1) as usize;
        let mut sq = sq64;
        if perspective == 1 {
            p_idx = if p_idx < 6 { p_idx + 6 } else { p_idx - 6 };
            sq ^= 56;
        }
        p_idx * 64 + sq
    }

    #[inline(always)]
    fn nnue_add(&mut self, ply: usize, piece: u8, sq64: usize) {
        if piece == 0 {
            return;
        }
        let idx_w = Self::get_feature_idx(piece, sq64, 0);
        let idx_b = Self::get_feature_idx(piece, sq64, 1);
        for i in 0..HIDDEN_SIZE {
            self.acc_stack[ply].v[0][i] = self.acc_stack[ply].v[0][i]
                .saturating_add(self.nnue.feature_weights[idx_w][i]);
            self.acc_stack[ply].v[1][i] = self.acc_stack[ply].v[1][i]
                .saturating_add(self.nnue.feature_weights[idx_b][i]);
        }
    }

    #[inline(always)]
    fn nnue_sub(&mut self, ply: usize, piece: u8, sq64: usize) {
        if piece == 0 {
            return;
        }
        let idx_w = Self::get_feature_idx(piece, sq64, 0);
        let idx_b = Self::get_feature_idx(piece, sq64, 1);
        for i in 0..HIDDEN_SIZE {
            self.acc_stack[ply].v[0][i] = self.acc_stack[ply].v[0][i]
                .saturating_sub(self.nnue.feature_weights[idx_w][i]);
            self.acc_stack[ply].v[1][i] = self.acc_stack[ply].v[1][i]
                .saturating_sub(self.nnue.feature_weights[idx_b][i]);
        }
    }

    fn refresh_accumulator(&mut self) {
        self.ply = 0;
        self.acc_stack[0].v[0] = self.nnue.feature_bias;
        self.acc_stack[0].v[1] = self.nnue.feature_bias;
        for r in 0..8 {
            for f in 0..8 {
                let sq = (r << 4) | f;
                let p = self.board[sq];
                if p != 0 {
                    self.nnue_add(0, p, (r << 3) | f);
                }
            }
        }
    }

    #[inline(always)]
    fn evaluate_nnue(&self) -> i32 {
        let acc = &self.acc_stack[self.ply];
        let mut sum = self.nnue.output_bias;
        let us = self.side;
        let them = self.side ^ 1;

        for i in 0..HIDDEN_SIZE {
            let a_us = acc.v[us][i].clamp(0, 127) as i32;
            let a_them = acc.v[them][i].clamp(0, 127) as i32;
            sum += a_us * (self.nnue.output_weights[i] as i32);
            sum += a_them * (self.nnue.output_weights[HIDDEN_SIZE + i] as i32);
        }
        sum / 64
    }

    #[inline(always)]
    fn is_square_attacked(&self, sq: usize, by_side: usize) -> bool {
        let sq_i = sq as i32;
        if by_side == 0 {
            if ((sq_i + 15) & 0x88) == 0 && self.board[(sq_i + 15) as usize] == 1 {
                return true;
            }
            if ((sq_i + 17) & 0x88) == 0 && self.board[(sq_i + 17) as usize] == 1 {
                return true;
            }
        } else {
            if ((sq_i - 15) & 0x88) == 0 && self.board[(sq_i - 15) as usize] == 7 {
                return true;
            }
            if ((sq_i - 17) & 0x88) == 0 && self.board[(sq_i - 17) as usize] == 7 {
                return true;
            }
        }

        let enemy_knight = if by_side == 0 { 2 } else { 8 };
        for &d in &KNIGHT_DIRS {
            let to = sq_i + d;
            if (to & 0x88) == 0 && self.board[to as usize] == enemy_knight {
                return true;
            }
        }

        let enemy_king = if by_side == 0 { 6 } else { 12 };
        for &d in &KING_DIRS {
            let to = sq_i + d;
            if (to & 0x88) == 0 && self.board[to as usize] == enemy_king {
                return true;
            }
        }

        let enemy_bishop = if by_side == 0 { 3 } else { 9 };
        let enemy_queen = if by_side == 0 { 5 } else { 11 };
        for &d in &BISHOP_DIRS {
            let mut to = sq_i + d;
            while (to & 0x88) == 0 {
                let p = self.board[to as usize];
                if p != 0 {
                    if p == enemy_bishop || p == enemy_queen {
                        return true;
                    }
                    break;
                }
                to += d;
            }
        }

        let enemy_rook = if by_side == 0 { 4 } else { 10 };
        for &d in &ROOK_DIRS {
            let mut to = sq_i + d;
            while (to & 0x88) == 0 {
                let p = self.board[to as usize];
if p != 0 {
if p == enemy_rook || p == enemy_queen {
return true;
}
break;
}
to += d;
}
}
false
}
#[inline(always)]
fn in_check(&self, check_side: usize) -> bool {
let k_sq = if check_side == 0 {
self.wk_sq
} else {
self.bk_sq
};
self.is_square_attacked(k_sq, check_side ^ 1)
}
#[inline(always)]
fn to_sq64(sq128: usize) -> usize {
((sq128 >> 4) << 3) | (sq128 & 7)
}
fn make_move(&mut self, m: Move) -> UndoState {
let u = UndoState {
captured: self.board[m.to],
castle_rights: self.castle_rights,
ep_square: self.ep_square,
wk_sq: self.wk_sq,
bk_sq: self.bk_sq,
};
let moved = self.board[m.from];
let placed = if m.promo != 0 { m.promo } else { moved };
self.acc_stack[self.ply + 1] = self.acc_stack[self.ply];
self.ply += 1;
let p_cur = self.ply;
self.nnue_sub(p_cur, moved, Self::to_sq64(m.from));
if u.captured != 0 {
self.nnue_sub(p_cur, u.captured, Self::to_sq64(m.to));
}
self.nnue_add(p_cur, placed, Self::to_sq64(m.to));
self.board[m.to] = placed;
self.board[m.from] = 0;
if moved == 6 {
self.wk_sq = m.to;
} else if moved == 12 {
self.bk_sq = m.to;
}
if m.flags == 2 {
let cap_sq = if self.side == 0 { m.to + 16 } else { m.to - 16 };
let cap_p = self.board[cap_sq];
self.nnue_sub(p_cur, cap_p, Self::to_sq64(cap_sq));
self.board[cap_sq] = 0;
} else if m.flags == 1 {
match m.to {
0x76 => {
self.board[0x75] = 4;
self.board[0x77] = 0;
self.nnue_sub(p_cur, 4, Self::to_sq64(0x77));
self.nnue_add(p_cur, 4, Self::to_sq64(0x75));
}
0x72 => {
self.board[0x73] = 4;
self.board[0x70] = 0;
self.nnue_sub(p_cur, 4, Self::to_sq64(0x70));
self.nnue_add(p_cur, 4, Self::to_sq64(0x73));
}
0x06 => {
self.board[0x05] = 10;
self.board[0x07] = 0;
self.nnue_sub(p_cur, 10, Self::to_sq64(0x07));
self.nnue_add(p_cur, 10, Self::to_sq64(0x05));
}
0x02 => {
self.board[0x03] = 10;
self.board[0x00] = 0;
self.nnue_sub(p_cur, 10, Self::to_sq64(0x00));
self.nnue_add(p_cur, 10, Self::to_sq64(0x03));
}
_ => {}
}
}
self.ep_square = if m.flags == 3 {
if self.side == 0 {
(m.from as i32) - 16
} else {
(m.from as i32) + 16
}
} else {
-1
};
self.castle_rights &= self.castle_mask[m.from] & self.castle_mask[m.to];
self.side ^= 1;
u
}
fn unmake_move(&mut self, m: Move, u: UndoState) {
self.ply -= 1;
self.side ^= 1;
self.castle_rights = u.castle_rights;
self.ep_square = u.ep_square;
self.wk_sq = u.wk_sq;
self.bk_sq = u.bk_sq;
self.board[m.from] = if m.promo != 0 {
if self.side == 0 {
1
} else {
7
}
} else {
self.board[m.to]
};
self.board[m.to] = u.captured;
if m.flags == 2 {
if self.side == 0 {
self.board[m.to + 16] = 7;
} else {
self.board[m.to - 16] = 1;
}
} else if m.flags == 1 {
match m.to {
0x76 => {
self.board[0x77] = 4;
self.board[0x75] = 0;
}
0x72 => {
self.board[0x70] = 4;
self.board[0x73] = 0;
}
0x06 => {
self.board[0x07] = 10;
self.board[0x05] = 0;
}
0x02 => {
self.board[0x00] = 10;
self.board[0x03] = 0;
}
_ => {}
}
}
}
    fn generate_pseudo_moves(&self, moves: &mut Vec<Move>) {
moves.clear();
for r in 0..8 {
let r16 = r << 4;
for f in 0..8 {
let sq = r16 | f;
let p = self.board[sq];
if p == 0 {
continue;
}
let sq_i = sq as i32;
if self.side == 0 {
if p > 6 {
continue;
}
if p == 1 {
if self.board[sq - 16] == 0 {
if r == 1 {
for &(pr, sc) in &[(5, 900), (4, 850), (3, 800), (2, 800)] {
moves.push(Move { from: sq, to: sq - 16, promo: pr, flags: 0, score: sc });
}
} else {
moves.push(Move { from: sq, to: sq - 16, promo: 0, flags: 0, score: 0 });
if r == 6 && self.board[sq - 32] == 0 {
moves.push(Move { from: sq, to: sq - 32, promo: 0, flags: 3, score: 0 });
}
}
}
for &d in &[-17, -15] {
let to = sq_i + d;
if (to & 0x88) == 0 {
let target = self.board[to as usize];
if target >= 7 {
let sc = 1000 - PIECE_VAL[target as usize];
if r == 1 {
for &(pr, psc) in &[(5, 900), (2, 800)] {
moves.push(Move { from: sq, to: to as usize, promo: pr, flags: 0, score: sc + psc });
}
} else {
moves.push(Move { from: sq, to: to as usize, promo: 0, flags: 0, score: sc });
}
} else if to == self.ep_square {
moves.push(Move { from: sq, to: to as usize, promo: 0, flags: 2, score: 1100 });
}
}
}
continue;
}
if p == 6 && sq == 0x74 {
if (self.castle_rights & WK) != 0 && self.board[0x75] == 0 && self.board[0x76] == 0 {
if !self.is_square_attacked(0x74, 1) && !self.is_square_attacked(0x75, 1) && !self.is_square_attacked(0x76, 1) {
moves.push(Move { from: 0x74, to: 0x76, promo: 0, flags: 1, score: 500 });
}
}
if (self.castle_rights & WQ) != 0 && self.board[0x73] == 0 && self.board[0x72] == 0 && self.board[0x71] == 0 {
if !self.is_square_attacked(0x74, 1) && !self.is_square_attacked(0x73, 1) && !self.is_square_attacked(0x72, 1) {
moves.push(Move { from: 0x74, to: 0x72, promo: 0, flags: 1, score: 500 });
}
}
}
} else {
if p < 7 {
continue;
}
if p == 7 {
if self.board[sq + 16] == 0 {
if r == 6 {
for &(pr, sc) in &[(11, 900), (10, 850), (9, 800), (8, 800)] {
moves.push(Move { from: sq, to: sq + 16, promo: pr, flags: 0, score: sc });
}
} else {
moves.push(Move { from: sq, to: sq + 16, promo: 0, flags: 0, score: 0 });
if r == 1 && self.board[sq + 32] == 0 {
moves.push(Move { from: sq, to: sq + 32, promo: 0, flags: 3, score: 0 });
}
}
}
for &d in &[15, 17] {
let to = sq_i + d;
if (to & 0x88) == 0 {
let target = self.board[to as usize];
if target >= 1 && target <= 6 {
let sc = 1000 + PIECE_VAL[target as usize];
if r == 6 {
for &(pr, psc) in &[(11, 900), (8, 800)] {
moves.push(Move { from: sq, to: to as usize, promo: pr, flags: 0, score: sc + psc });
}
} else {
moves.push(Move { from: sq, to: to as usize, promo: 0, flags: 0, score: sc });
}
} else if to == self.ep_square {
moves.push(Move { from: sq, to: to as usize, promo: 0, flags: 2, score: 1100 });
}
}
}
continue;
}
if p == 12 && sq == 0x04 {
if (self.castle_rights & BK) != 0 && self.board[0x05] == 0 && self.board[0x06] == 0 {
if !self.is_square_attacked(0x04, 0) && !self.is_square_attacked(0x05, 0) && !self.is_square_attacked(0x06, 0) {
moves.push(Move { from: 0x04, to: 0x06, promo: 0, flags: 1, score: 500 });
}
}
if (self.castle_rights & BQ) != 0 && self.board[0x03] == 0 && self.board[0x02] == 0 && self.board[0x01] == 0 {
if !self.is_square_attacked(0x04, 0) && !self.is_square_attacked(0x03, 0) && !self.is_square_attacked(0x02, 0) {
moves.push(Move { from: 0x04, to: 0x02, promo: 0, flags: 1, score: 500 });
}
}
}
}
if p == 2 || p == 8 || p == 6 || p == 12 {
let dirs = if p == 2 || p == 8 { &KNIGHT_DIRS } else { &KING_DIRS };
for &d in dirs {
let to = sq_i + d;
if (to & 0x88) != 0 {
continue;
}
let target = self.board[to as usize];
if target == 0 {
moves.push(Move { from: sq, to: to as usize, promo: 0, flags: 0, score: 0 });
} else if (self.side == 0 && target >= 7) || (self.side == 1 && target <= 6) {
moves.push(Move { from: sq, to: to as usize, promo: 0, flags: 0, score: 1000 + PIECE_VAL[target as usize].abs() });
}
}
} else {
if p == 3 || p == 9 || p == 5 || p == 11 {
for &d in &BISHOP_DIRS {
let mut to = sq_i + d;
while (to & 0x88) == 0 {
let target = self.board[to as usize];
if target == 0 {
moves.push(Move { from: sq, to: to as usize, promo: 0, flags: 0, score: 0 });
} else {
if (self.side == 0 && target >= 7) || (self.side == 1 && target <= 6) {
moves.push(Move { from: sq, to: to as usize, promo: 0, flags: 0, score: 1000 + PIECE_VAL[target as usize].abs() });
}
break;
}
to += d;
}
}
}
if p == 4 || p == 10 || p == 5 || p == 11 {
for &d in &ROOK_DIRS {
let mut to = sq_i + d;
while (to & 0x88) == 0 {
let target = self.board[to as usize];
if target == 0 {
moves.push(Move { from: sq, to: to as usize, promo: 0, flags: 0, score: 0 });
} else {
if (self.side == 0 && target >= 7) || (self.side == 1 && target <= 6) {
moves.push(Move { from: sq, to: to as usize, promo: 0, flags: 0, score: 1000 + PIECE_VAL[target as usize].abs() });
}
break;
}
to += d;
}
}
}
}
}
}
moves.sort_unstable_by(|a, b| b.score.cmp(&a.score));
}
fn alphabeta(&mut self, depth: usize, mut alpha: i32, beta: i32) -> i32 {
self.nodes += 1;
if (self.nodes & 4095) == 0 && self.start_time.elapsed().as_millis() >= TIME_LIMIT_MS {
self.stop_search = true;
return self.evaluate_nnue();
}
if depth == 0 || self.ply >= 62 {
return self.evaluate_nnue();
}
let mut moves = Vec::with_capacity(48);
self.generate_pseudo_moves(&mut moves);
let mut legal_count = 0;
let mut best = -100000;
for m in moves {
let u = self.make_move(m);
if self.in_check(self.side ^ 1) {
self.unmake_move(m, u);
continue;
}
legal_count += 1;
let score = -self.alphabeta(depth - 1, -beta, -alpha);
self.unmake_move(m, u);
if self.stop_search {
return best;
}
if score > best {
best = score;
}
if score > alpha {
alpha = score;
}
if alpha >= beta {
break;
}
}
if legal_count == 0 {
if self.in_check(self.side) {
return -90000 - (depth as i32);
} else {
return 0;
}
}
best
}
fn move_to_uci(m: Move) -> String {
let mut s = String::with_capacity(5);
s.push((b'a' + (m.from & 7) as u8) as char);
s.push((b'8' - (m.from >> 4) as u8) as char);
s.push((b'a' + (m.to & 7) as u8) as char);
s.push((b'8' - (m.to >> 4) as u8) as char);
match m.promo {
5 | 11 => s.push('q'),
4 | 10 => s.push('r'),
3 | 9 => s.push('b'),
2 | 8 => s.push('n'),
_ => {}
}
s
}
fn apply_uci_move(&mut self, uci: &str) {
let mut moves = Vec::with_capacity(48);
self.generate_pseudo_moves(&mut moves);
for m in moves {
if Self::move_to_uci(m) == uci {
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
}
fn main() {
let mut engine = Engine::new();
let stdin = io::stdin();
let mut stdout = io::stdout();
for line in stdin.lock().lines().flatten() {
if line == "uci" {
writeln!(stdout, "id name CustomFishRust NNUE\nid author You\nuciok").unwrap();
stdout.flush().unwrap();
} else if line == "isready" {
writeln!(stdout, "readyok").unwrap();
stdout.flush().unwrap();
} else if line.starts_with("position") {
engine.init_board();
if let Some(idx) = line.find("moves") {
for m in line[idx + 6..].split_whitespace() {
engine.apply_uci_move(m);
}
}
} else if line.starts_with("go") {
engine.nodes = 0;
engine.stop_search = false;
engine.start_time = Instant::now();
let mut pseudo = Vec::with_capacity(48);
engine.generate_pseudo_moves(&mut pseudo);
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
for d in 1..=MAX_DEPTH {
let mut alpha = -100000;
let beta = 100000;
let mut current_best = legal_root[0];
for &m in &legal_root {
let u = engine.make_move(m);
let score = -engine.alphabeta(d - 1, -beta, -alpha);
engine.unmake_move(m, u);
if engine.stop_search {
break;
}
if score > alpha {
alpha = score;
current_best = m;
}
}
if !engine.stop_search {
best_move = current_best;
} else {
break;
}
}
let sec = engine.start_time.elapsed().as_secs_f64();
let nps = if sec > 0.0 {
(engine.nodes as f64 / sec) as u64
} else {
engine.nodes
};
writeln!(stdout, "info nodes {} nps {}", engine.nodes, nps).unwrap();
writeln!(stdout, "bestmove {}", Engine::move_to_uci(best_move)).unwrap();
stdout.flush().unwrap();
} else if line == "quit" {
break;
}
}
}
