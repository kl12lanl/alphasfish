use crate::bb::{bishop_attacks, rook_attacks, Bitboard};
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
                let sq_w = sq ^ 56;
                let sq_b = sq;
                let off_w = (p * 64 + sq_w) * 256;
                let off_b = (opp_p * 64 + sq_b) * 256;
                for j in 0..256 {
                    acc_w[j] += self.w1[off_w + j] as i32;
                    acc_b[j] += self.w1[off_b + j] as i32;
                }
            }
        }

        let (us, them) = if pos.side == WHITE { (&acc_w, &acc_b) } else { (&acc_b, &acc_w) };
        let mut sum = self.b2;
        for j in 0..256 {
            sum += us[j].clamp(0, 127) * (self.w2[j] as i32);
            sum += them[j].clamp(0, 127) * (self.w2[256 + j] as i32);
        }
        sum / (127 * 64)
    }
}

pub fn evaluate(pos: &Position, net: &NnueNet) -> i32 {
    let mut mg = 0;
    let mut eg = 0;
    let mut phase = 0;
    let occ = pos.occ[2];
    let not_w = !pos.occ[0];
    let not_b = !pos.occ[1];

    // Белые фигуры
    let mut bb = pos.pieces[0];
    while !bb.is_empty() { let s = bb.pop_lsb(); mg += 100 + PAWN_PST[s]; eg += 115 + PAWN_PST[s]; }
    bb = pos.pieces[1];
    while !bb.is_empty() { let s = bb.pop_lsb(); mg += 320 + KNIGHT_PST[s]; eg += 310 + KNIGHT_PST[s]; phase += 1; }
    bb = pos.pieces[2];
    if bb.count() >= 2 { mg += 35; eg += 50; }
    while !bb.is_empty() {
        let s = bb.pop_lsb();
        let mob = ((bishop_attacks(s, occ) & not_w).count() as i32 - 6) * 4;
        mg += 330 + BISHOP_PST[s] + mob; eg += 335 + BISHOP_PST[s] + mob; phase += 1;
    }
    bb = pos.pieces[3];
    while !bb.is_empty() {
        let s = bb.pop_lsb();
        let f = s % 8;
        let mob = ((rook_attacks(s, occ) & not_w).count() as i32 - 7) * 3;
        let open = if (pos.pieces[0].0 & FILE_MASKS[f]) == 0 {
            if (pos.pieces[6].0 & FILE_MASKS[f]) == 0 { 22 } else { 12 }
        } else { 0 };
        mg += 500 + ROOK_PST[s] + mob + open; eg += 525 + ROOK_PST[s] + mob + open; phase += 2;
    }
    bb = pos.pieces[4];
    while !bb.is_empty() { let s = bb.pop_lsb(); mg += 900 + QUEEN_PST[s]; eg += 930 + QUEEN_PST[s]; phase += 4; }
    let wk = pos.pieces[5].lsb();
    mg += KING_MG_PST[wk]; eg += KING_EG_PST[wk];

    // Чёрные фигуры
    bb = pos.pieces[6];
    while !bb.is_empty() { let s = bb.pop_lsb(); mg -= 100 + PAWN_PST[s ^ 56]; eg -= 115 + PAWN_PST[s ^ 56]; }
    bb = pos.pieces[7];
    while !bb.is_empty() { let s = bb.pop_lsb(); mg -= 320 + KNIGHT_PST[s ^ 56]; eg -= 310 + KNIGHT_PST[s ^ 56]; phase += 1; }
    bb = pos.pieces[8];
    if bb.count() >= 2 { mg -= 35; eg -= 50; }
    while !bb.is_empty() {
        let s = bb.pop_lsb();
        let mob = ((bishop_attacks(s, occ) & not_b).count() as i32 - 6) * 4;
        mg -= 330 + BISHOP_PST[s ^ 56] + mob; eg -= 335 + BISHOP_PST[s ^ 56] + mob; phase += 1;
    }
    bb = pos.pieces[9];
    while !bb.is_empty() {
        let s = bb.pop_lsb();
        let f = s % 8;
        let mob = ((rook_attacks(s, occ) & not_b).count() as i32 - 7) * 3;
        let open = if (pos.pieces[6].0 & FILE_MASKS[f]) == 0 {
            if (pos.pieces[0].0 & FILE_MASKS[f]) == 0 { 22 } else { 12 }
        } else { 0 };
        mg -= 500 + ROOK_PST[s ^ 56] + mob + open; eg -= 525 + ROOK_PST[s ^ 56] + mob + open; phase += 2;
    }
    bb = pos.pieces[10];
    while !bb.is_empty() { let s = bb.pop_lsb(); mg -= 900 + QUEEN_PST[s ^ 56]; eg -= 930 + QUEEN_PST[s ^ 56]; phase += 4; }
    let bk = pos.pieces[11].lsb();
    mg -= KING_MG_PST[bk ^ 56]; eg -= KING_EG_PST[bk ^ 56];

    // Проходные пешки через битовые маски
    let mut wp = pos.pieces[0];
    while !wp.is_empty() {
        let s = wp.pop_lsb();
        let r = s / 8;
        let f = s % 8;
        let mut span = FILE_MASKS[f];
        if f > 0 { span |= FILE_MASKS[f - 1]; }
        if f < 7 { span |= FILE_MASKS[f + 1]; }
        let ahead = !0u64 << ((r + 1) * 8);
        if (pos.pieces[6].0 & span & ahead) == 0 {
            let pb = (r as i32) * 18;
            mg += pb / 2; eg += pb;
        }
    }
    let mut bp = pos.pieces[6];
    while !bp.is_empty() {
        let s = bp.pop_lsb();
        let r = s / 8;
        let f = s % 8;
        let mut span = FILE_MASKS[f];
        if f > 0 { span |= FILE_MASKS[f - 1]; }
        if f < 7 { span |= FILE_MASKS[f + 1]; }
        let ahead = (1u64 << (r * 8)) - 1;
        if (pos.pieces[0].0 & span & ahead) == 0 {
            let pb = ((7 - r) as i32) * 18;
            mg -= pb / 2; eg -= pb;
        }
    }

    let pc = phase.min(24);
    let hce = (mg * pc + eg * (24 - pc)) / 24;
    let stm = if pos.side == WHITE { hce } else { -hce };

    if pc <= 6 || !net.loaded {
        stm
    } else {
        let nnue = net.eval(pos).clamp(-350, 350);
        (stm * 4 + nnue) / 5
    }
}
