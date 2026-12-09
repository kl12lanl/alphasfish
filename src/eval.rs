use crate::bb::{bishop_attacks, queen_attacks, rook_attacks, TABLES};
use crate::pos::{Position, WHITE};
use std::fs;

const PAWN_PST: [i32; 64] = [
     0,  0,  0,  0,  0,  0,  0,  0,
     5, 10, 10,-20,-20, 10, 10,  5,
     5, -5,-10,  0,  0,-10, -5,  5,
     0,  0,  0, 20, 20,  0,  0,  0,
     5,  5, 10, 25, 25, 10,  5,  5,
    10, 10, 20, 30, 30, 20, 10, 10,
    50, 50, 50, 50, 50, 50, 50, 50,
     0,  0,  0,  0,  0,  0,  0,  0,
];

const KNIGHT_PST: [i32; 64] = [
   -50,-40,-30,-30,-30,-30,-40,-50,
   -40,-20,  0,  5,  5,  0,-20,-40,
   -30,  5, 10, 15, 15, 10,  5,-30,
   -30,  0, 15, 20, 20, 15,  0,-30,
   -30,  5, 15, 20, 20, 15,  5,-30,
   -30,  0, 10, 15, 15, 10,  0,-30,
   -40,-20,  0,  0,  0,  0,-20,-40,
   -50,-40,-30,-30,-30,-30,-40,-50,
];

const BISHOP_PST: [i32; 64] = [
   -20,-10,-10,-10,-10,-10,-10,-20,
   -10,  5,  0,  0,  0,  0,  5,-10,
   -10, 10, 10, 10, 10, 10, 10,-10,
   -10,  0, 10, 10, 10, 10,  0,-10,
   -10,  5,  5, 10, 10,  5,  5,-10,
   -10,  0,  5, 10, 10,  5,  0,-10,
   -10,  0,  0,  0,  0,  0,  0,-10,
   -20,-10,-10,-10,-10,-10,-10,-20,
];

const ROOK_PST: [i32; 64] = [
     0,  0,  0,  5,  5,  0,  0,  0,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
     5, 15, 15, 15, 15, 15, 15,  5,
     0,  0,  0,  0,  0,  0,  0,  0,
];

const QUEEN_PST: [i32; 64] = [
   -20,-10,-10, -5, -5,-10,-10,-20,
   -10,  0,  5,  0,  0,  0,  0,-10,
   -10,  5,  5,  5,  5,  5,  0,-10,
     0,  0,  5,  5,  5,  5,  0, -5,
    -5,  0,  5,  5,  5,  5,  0, -5,
   -10,  0,  5,  5,  5,  5,  0,-10,
   -10,  0,  0,  0,  0,  0,  0,-10,
   -20,-10,-10, -5, -5,-10,-10,-20,
];

const KING_MG_PST: [i32; 64] = [
    20, 35, 10,  0,  0, 10, 35, 20,
    20, 20,  0,  0,  0,  0, 20, 20,
   -10,-20,-20,-20,-20,-20,-20,-10,
   -20,-30,-30,-40,-40,-30,-30,-20,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
];

const KING_EG_PST: [i32; 64] = [
   -50,-30,-30,-30,-30,-30,-30,-50,
   -30,-30,  0,  0,  0,  0,-30,-30,
   -30,-10, 20, 30, 30, 20,-10,-30,
   -30,-10, 30, 40, 40, 30,-10,-30,
   -30,-10, 30, 40, 40, 30,-10,-30,
   -30,-10, 20, 30, 30, 20,-10,-30,
   -30,-20,-10,  0,  0,-10,-20,-30,
   -50,-40,-30,-20,-20,-30,-40,-50,
];

const FILE_MASKS: [u64; 8] = [
    0x0101010101010101, 0x0202020202020202, 0x0404040404040404, 0x0808080808080808,
    0x1010101010101010, 0x2020202020202020, 0x4040404040404040, 0x8080808080808080,
];

pub struct NnueNet {
    pub w1: Vec<i16>,
    pub b1: Vec<i16>,
    pub w2: Vec<i16>,
    pub b2: i32,
    pub loaded: bool,
}

impl NnueNet {
    pub fn load(path: &str) -> Self {
        if let Ok(bytes) = fs::read(path) {
            if bytes.len() >= (768 * 256 + 256 + 512) * 2 + 4 {
                let mut off = 0;
                let mut read_i16 = |cnt: usize| -> Vec<i16> {
                    let mut v = Vec::with_capacity(cnt);
                    for _ in 0..cnt {
                        v.push(i16::from_le_bytes([bytes[off], bytes[off + 1]]));
                        off += 2;
                    }
                    v
                };
                let w1 = read_i16(768 * 256);
                let b1 = read_i16(256);
                let w2 = read_i16(512);
                let b2 = i32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
                return Self { w1, b1, w2, b2, loaded: true };
            }
        }
        Self { w1: Vec::new(), b1: Vec::new(), w2: Vec::new(), b2: 0, loaded: false }
    }

    pub fn eval(&self, pos: &Position) -> i32 {
        if !self.loaded { return 0; }
        let mut acc_w = [0i32; 256];
        let mut acc_b = [0i32; 256];
        for i in 0..256 {
            acc_w[i] = self.b1[i] as i32;
            acc_b[i] = self.b1[i] as i32;
        }
        for p in 0..12usize {
            let mut bb = pos.pieces[p];
            let opp_p = if p < 6 { p + 6 } else { p - 6 };
            while !bb.is_empty() {
                let sq = bb.pop_lsb();
                let w_slice = &self.w1[(p * 64 + (sq ^ 56)) * 256..(p * 64 + (sq ^ 56) + 1) * 256];
                let b_slice = &self.w1[(opp_p * 64 + sq) * 256..(opp_p * 64 + sq + 1) * 256];
                for j in 0..256 {
                    acc_w[j] += w_slice[j] as i32;
                    acc_b[j] += b_slice[j] as i32;
                }
            }
        }
        let (us, them) = if pos.side == WHITE { (&acc_w, &acc_b) } else { (&acc_b, &acc_w) };
        let mut sum = self.b2;
        let w2_u = &self.w2[0..256];
        let w2_t = &self.w2[256..512];
        for j in 0..256 {
            sum += us[j].clamp(0, 127) * (w2_u[j] as i32);
            sum += them[j].clamp(0, 127) * (w2_t[j] as i32);
        }
        sum / (127 * 64)
    }
}

#[inline(always)]
fn is_white_outpost(sq: usize, wp: u64, bp: u64) -> bool {
    let (r, f) = (sq / 8, sq % 8);
    if !(3..=5).contains(&r) { return false; }
    if (TABLES.pawn_att[1][sq].0 & wp) == 0 { return false; }
    let mut adj = 0u64;
    if f > 0 { adj |= FILE_MASKS[f - 1]; }
    if f < 7 { adj |= FILE_MASKS[f + 1]; }
    (bp & adj & (!0u64 << ((r + 1) * 8))) == 0
}

#[inline(always)]
fn is_black_outpost(sq: usize, wp: u64, bp: u64) -> bool {
    let (r, f) = (sq / 8, sq % 8);
    if !(2..=4).contains(&r) { return false; }
    if (TABLES.pawn_att[0][sq].0 & bp) == 0 { return false; }
    let mut adj = 0u64;
    if f > 0 { adj |= FILE_MASKS[f - 1]; }
    if f < 7 { adj |= FILE_MASKS[f + 1]; }
    (wp & adj & ((1u64 << (r * 8)) - 1)) == 0
}

pub fn evaluate(pos: &Position, net: &NnueNet) -> i32 {
    let mut mg = 0;
    let mut eg = 0;
    let mut phase = 0;
    let occ = pos.occ[2];
    let not_w = !pos.occ[0];
    let not_b = !pos.occ[1];
    let wp_all = pos.pieces[0].0;
    let bp_all = pos.pieces[6].0;

    let wk = pos.pieces[5].lsb();
    let bk = pos.pieces[11].lsb();
    let w_king_zone = TABLES.king[wk].0;
    let b_king_zone = TABLES.king[bk].0;
    let mut w_att_units = 0;
    let mut b_att_units = 0;

    let mut bb = pos.pieces[0];
    while !bb.is_empty() { let s = bb.pop_lsb(); mg += 100 + PAWN_PST[s]; eg += 115 + PAWN_PST[s]; }
    bb = pos.pieces[1];
    while !bb.is_empty() {
        let s = bb.pop_lsb();
        let att = TABLES.knight[s];
        if (att.0 & b_king_zone) != 0 { w_att_units += 2; }
        let outpost = if is_white_outpost(s, wp_all, bp_all) { 22 } else { 0 };
        mg += 320 + KNIGHT_PST[s] + outpost; eg += 310 + KNIGHT_PST[s] + outpost / 2; phase += 1;
    }
    bb = pos.pieces[2];
    if bb.count() >= 2 { mg += 35; eg += 50; }
    while !bb.is_empty() {
        let s = bb.pop_lsb();
        let att = bishop_attacks(s, occ);
        if (att.0 & b_king_zone) != 0 { w_att_units += 2; }
        let mob = ((att & not_w).count() as i32 - 6) * 4;
        let outpost = if is_white_outpost(s, wp_all, bp_all) { 14 } else { 0 };
        mg += 330 + BISHOP_PST[s] + mob + outpost; eg += 335 + BISHOP_PST[s] + mob; phase += 1;
    }
    bb = pos.pieces[3];
    while !bb.is_empty() {
        let s = bb.pop_lsb();
        let f = s % 8;
        let att = rook_attacks(s, occ);
        if (att.0 & b_king_zone) != 0 { w_att_units += 3; }
        let mob = ((att & not_w).count() as i32 - 7) * 3;
        let open = if (wp_all & FILE_MASKS[f]) == 0 {
            if (bp_all & FILE_MASKS[f]) == 0 { 22 } else { 12 }
        } else { 0 };
        let doubled = if (pos.pieces[3].0 & FILE_MASKS[f]).count_ones() >= 2 { 10 } else { 0 };
        mg += 500 + ROOK_PST[s] + mob + open + doubled; eg += 525 + ROOK_PST[s] + mob + open + doubled; phase += 2;
    }
    bb = pos.pieces[4];
    while !bb.is_empty() {
        let s = bb.pop_lsb();
        let att = queen_attacks(s, occ);
        if (att.0 & b_king_zone) != 0 { w_att_units += 5; }
        mg += 900 + QUEEN_PST[s]; eg += 930 + QUEEN_PST[s]; phase += 4;
    }
    mg += KING_MG_PST[wk]; eg += KING_EG_PST[wk];

    bb = pos.pieces[6];
    while !bb.is_empty() { let s = bb.pop_lsb(); mg -= 100 + PAWN_PST[s ^ 56]; eg -= 115 + PAWN_PST[s ^ 56]; }
    bb = pos.pieces[7];
    while !bb.is_empty() {
        let s = bb.pop_lsb();
        let att = TABLES.knight[s];
        if (att.0 & w_king_zone) != 0 { b_att_units += 2; }
        let outpost = if is_black_outpost(s, wp_all, bp_all) { 22 } else { 0 };
        mg -= 320 + KNIGHT_PST[s ^ 56] + outpost; eg -= 310 + KNIGHT_PST[s ^ 56] + outpost / 2; phase += 1;
    }
    bb = pos.pieces[8];
    if bb.count() >= 2 { mg -= 35; eg -= 50; }
    while !bb.is_empty() {
        let s = bb.pop_lsb();
        let att = bishop_attacks(s, occ);
        if (att.0 & w_king_zone) != 0 { b_att_units += 2; }
        let mob = ((att & not_b).count() as i32 - 6) * 4;
        let outpost = if is_black_outpost(s, wp_all, bp_all) { 14 } else { 0 };
        mg -= 330 + BISHOP_PST[s ^ 56] + mob + outpost; eg -= 335 + BISHOP_PST[s ^ 56] + mob; phase += 1;
    }
    bb = pos.pieces[9];
    while !bb.is_empty() {
        let s = bb.pop_lsb();
        let f = s % 8;
        let att = rook_attacks(s, occ);
        if (att.0 & w_king_zone) != 0 { b_att_units += 3; }
        let mob = ((att & not_b).count() as i32 - 7) * 3;
        let open = if (bp_all & FILE_MASKS[f]) == 0 {
            if (wp_all & FILE_MASKS[f]) == 0 { 22 } else { 12 }
        } else { 0 };
        let doubled = if (pos.pieces[9].0 & FILE_MASKS[f]).count_ones() >= 2 { 10 } else { 0 };
        mg -= 500 + ROOK_PST[s ^ 56] + mob + open + doubled; eg -= 525 + ROOK_PST[s ^ 56] + mob + open + doubled; phase += 2;
    }
    bb = pos.pieces[10];
    while !bb.is_empty() {
        let s = bb.pop_lsb();
        let att = queen_attacks(s, occ);
        if (att.0 & w_king_zone) != 0 { b_att_units += 5; }
        mg -= 900 + QUEEN_PST[s ^ 56]; eg -= 930 + QUEEN_PST[s ^ 56]; phase += 4;
    }
    mg -= KING_MG_PST[bk ^ 56]; eg -= KING_EG_PST[bk ^ 56];

let (wkf, wkr) = (wk % 8, wk / 8);
if wkr <= 1 {
for df in -1i32..=1 {
let nf = wkf as i32 + df;
if (0..8).contains(&nf) && (wp_all & FILE_MASKS[nf as usize] & 0x0000000000FFFF00) == 0 {
mg -= 22;
}
}
}
let (bkf, bkr) = (bk % 8, bk / 8);
if bkr >= 6 {
for df in -1i32..=1 {
let nf = bkf as i32 + df;
if (0..8).contains(&nf) && (bp_all & FILE_MASKS[nf as usize] & 0x00FFFF0000000000) == 0 {
mg += 22;
}
}
}
mg += (w_att_units * w_att_units * 3).min(220);
mg -= (b_att_units * b_att_units * 3).min(220);
for f in 0..8usize {
let wp_f = wp_all & FILE_MASKS[f];
let bp_f = bp_all & FILE_MASKS[f];
let mut adj = 0u64;
if f > 0 { adj |= FILE_MASKS[f - 1]; }
if f < 7 { adj |= FILE_MASKS[f + 1]; }
if wp_f != 0 {
let cnt = wp_f.count_ones() as i32;
if cnt > 1 { mg -= (cnt - 1) * 14; eg -= (cnt - 1) * 22; }
if (wp_all & adj) == 0 { mg -= 15; eg -= 20; }
}
if bp_f != 0 {
let cnt = bp_f.count_ones() as i32;
if cnt > 1 { mg += (cnt - 1) * 14; eg += (cnt - 1) * 22; }
if (bp_all & adj) == 0 { mg += 15; eg += 20; }
}
}
// Проходные пешки + связанные проходные + правило Тарраша (ладья позади проходной)
let mut wp = pos.pieces[0];
while !wp.is_empty() {
let s = wp.pop_lsb();
let (r, f) = (s / 8, s % 8);
let mut span = FILE_MASKS[f];
if f > 0 { span |= FILE_MASKS[f - 1]; }
if f < 7 { span |= FILE_MASKS[f + 1]; }
if (bp_all & span & (!0u64 << ((r + 1) * 8))) == 0 {
let mut pb = (r as i32) * 24;
let mut adj = 0u64;
if f > 0 { adj |= FILE_MASKS[f - 1]; }
if f < 7 { adj |= FILE_MASKS[f + 1]; }
if (wp_all & adj) != 0 { pb += (r as i32) * 8; }
mg += pb / 2; eg += pb;
let behind_mask = FILE_MASKS[f] & ((1u64 << s) - 1);
if (pos.pieces[3].0 & behind_mask) != 0 { eg += 28; }
if (pos.pieces[9].0 & behind_mask) != 0 { eg -= 28; }
}
}
let mut bp = pos.pieces[6];
while !bp.is_empty() {
let s = bp.pop_lsb();
let (r, f) = (s / 8, s % 8);
let mut span = FILE_MASKS[f];
if f > 0 { span |= FILE_MASKS[f - 1]; }
if f < 7 { span |= FILE_MASKS[f + 1]; }
if (wp_all & span & ((1u64 << (r * 8)) - 1)) == 0 {
let mut pb = ((7 - r) as i32) * 24;
let mut adj = 0u64;
if f > 0 { adj |= FILE_MASKS[f - 1]; }
if f < 7 { adj |= FILE_MASKS[f + 1]; }
if (bp_all & adj) != 0 { pb += ((7 - r) as i32) * 8; }
mg -= pb / 2; eg -= pb;
let behind_mask = FILE_MASKS[f] & (!0u64 << (s + 1));
if (pos.pieces[9].0 & behind_mask) != 0 { eg -= 28; }
if (pos.pieces[3].0 & behind_mask) != 0 { eg += 28; }
}
}
let pc = phase.min(24);
let hce = (mg * pc + eg * (24 - pc)) / 24;
let stm = if pos.side == WHITE { hce } else { -hce };
if !net.loaded {
stm
} else {
// Проверенный оптимальный коридор 38M NNUE (±180 cp) поверх точного материала и миттельшпиля
let nnue_bonus = (net.eval(pos) / 3).clamp(-180, 180);
stm + nnue_bonus
}
}
