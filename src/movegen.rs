use crate::bb::{bishop_attacks, queen_attacks, rook_attacks, Bitboard, TABLES};
use crate::pos::{Move, Position, BLACK, NONE, WHITE};

#[derive(Copy, Clone, Default)]
pub struct ScoredMove {
    pub mv: Move,
    pub score: i32,
}

pub struct MoveList {
    pub list: [ScoredMove; 256],
    pub len: usize,
}

impl MoveList {
    #[inline(always)]
    pub const fn new() -> Self {
        Self { list: [ScoredMove { mv: Move::NULL, score: 0 }; 256], len: 0 }
    }

    #[inline(always)]
    pub fn push(&mut self, mv: Move, score: i32) {
        if self.len < 256 {
            self.list[self.len] = ScoredMove { mv, score };
            self.len += 1;
        }
    }

    #[inline(always)]
    pub fn pick_best(&mut self, idx: usize) -> Move {
        let mut best = idx;
        for i in (idx + 1)..self.len {
            if self.list[i].score > self.list[best].score {
                best = i;
            }
        }
        self.list.swap(idx, best);
        self.list[idx].mv
    }
}

#[inline(always)]
const fn mvv_val(p: usize) -> i32 {
    match p {
        0 | 6 => 100,
        1 | 7 => 320,
        2 | 8 => 330,
        3 | 9 => 500,
        4 | 10 => 900,
        5 | 11 => 10000,
        _ => 0,
    }
}


impl Position {
    pub fn generate_moves(&self, list: &mut MoveList, caps_only: bool, tt_move: Move, k1: Move, k2: Move, hist: &[[i32; 64]; 12]) {
        list.len = 0;
        let us = self.side;
        let them = us ^ 1;
        let off = us * 6;
        let occ = self.occ[2];
        let enemy = self.occ[them];
        let empty = !occ;
        let target_mask = if caps_only { enemy } else { !self.occ[us] };

        let mut push_scored = |from: usize, to: usize, promo: u8, flag: u8| {
            let mv = Move::new(from, to, promo, flag);
            let cap = self.board[to];
            let mut sc = if mv == tt_move {
                1_000_000
            } else if cap != NONE || flag == 2 {
                let p_idx = self.board[from] as usize;
                let c_idx = if flag == 2 { 0 } else { cap as usize };
                100_000 + mvv_val(c_idx) * 10 - mvv_val(p_idx)
            } else if mv == k1 {
                90_000
            } else if mv == k2 {
                80_000
            } else {
                hist[self.board[from] as usize][to]
            };
            if promo != 0 { sc += 50_000 + mvv_val(promo as usize); }

            list.push(mv, sc);
        };

        // 1. Пешки
        let mut pawns = self.pieces[off];
        while !pawns.is_empty() {
            let from = pawns.pop_lsb();
            let r = from / 8;
            if us == WHITE {
                let to = from + 8;
                if (occ.0 & (1u64 << to)) == 0 {
                    if r == 6 {
                        for &pr in &[4u8, 3, 2, 1] { push_scored(from, to, pr, 0); }
                    } else if !caps_only {
                        push_scored(from, to, 0, 0);
                        if r == 1 && (occ.0 & (1u64 << (from + 16))) == 0 {
                            push_scored(from, from + 16, 0, 3);
                        }
                    }
                }
                let mut att = TABLES.pawn_att[WHITE][from] & enemy;
                while !att.is_empty() {
                    let cap_to = att.pop_lsb();
                    if r == 6 {
                        for &pr in &[4u8, 3, 2, 1] { push_scored(from, cap_to, pr, 0); }
                    } else {
                        push_scored(from, cap_to, 0, 0);
                    }
                }
                if self.ep != -1 && (TABLES.pawn_att[WHITE][from].0 & (1u64 << self.ep)) != 0 {
                    push_scored(from, self.ep as usize, 0, 2);
                }
            } else {
                let to = from - 8;
                if (occ.0 & (1u64 << to)) == 0 {
                    if r == 1 {
                        for &pr in &[10u8, 9, 8, 7] { push_scored(from, to, pr, 0); }
                    } else if !caps_only {
                        push_scored(from, to, 0, 0);
                        if r == 6 && (occ.0 & (1u64 << (from - 16))) == 0 {
                            push_scored(from, from - 16, 0, 3);
                        }
                    }
                }
                let mut att = TABLES.pawn_att[BLACK][from] & enemy;
                while !att.is_empty() {
                    let cap_to = att.pop_lsb();
                    if r == 1 {
                        for &pr in &[10u8, 9, 8, 7] { push_scored(from, cap_to, pr, 0); }
                    } else {
                        push_scored(from, cap_to, 0, 0);
                    }
                }
                if self.ep != -1 && (TABLES.pawn_att[BLACK][from].0 & (1u64 << self.ep)) != 0 {
                    push_scored(from, self.ep as usize, 0, 2);
                }
            }
        }

        // 2. Кони
        let mut knights = self.pieces[off + 1];
        while !knights.is_empty() {
            let from = knights.pop_lsb();
            let mut att = TABLES.knight[from] & target_mask;
            while !att.is_empty() { push_scored(from, att.pop_lsb(), 0, 0); }
        }

        // 3. Слоны
        let mut bishops = self.pieces[off + 2];
        while !bishops.is_empty() {
            let from = bishops.pop_lsb();
            let mut att = bishop_attacks(from, occ) & target_mask;
            while !att.is_empty() { push_scored(from, att.pop_lsb(), 0, 0); }
        }

        // 4. Ладьи
        let mut rooks = self.pieces[off + 3];
        while !rooks.is_empty() {
            let from = rooks.pop_lsb();
            let mut att = rook_attacks(from, occ) & target_mask;
            while !att.is_empty() { push_scored(from, att.pop_lsb(), 0, 0); }
        }

        // 5. Ферзи
        let mut queens = self.pieces[off + 4];
        while !queens.is_empty() {
            let from = queens.pop_lsb();
            let mut att = queen_attacks(from, occ) & target_mask;
            while !att.is_empty() { push_scored(from, att.pop_lsb(), 0, 0); }
        }

        // 6. Король и рокировки
        let k_bb = self.pieces[off + 5];
        if !k_bb.is_empty() {
            let from = k_bb.lsb();
            let mut att = TABLES.king[from] & target_mask;
            while !att.is_empty() { push_scored(from, att.pop_lsb(), 0, 0); }

            if !caps_only {
                if us == WHITE && from == 4 {
                    if (self.castle & 1) != 0 && (occ.0 & 0x60) == 0 && !self.is_attacked(4, BLACK) && !self.is_attacked(5, BLACK) && !self.is_attacked(6, BLACK) {
                        push_scored(4, 6, 0, 1);
                    }
                    if (self.castle & 2) != 0 && (occ.0 & 0x0E) == 0 && !self.is_attacked(4, BLACK) && !self.is_attacked(3, BLACK) && !self.is_attacked(2, BLACK) {
                        push_scored(4, 2, 0, 1);
                    }
                } else if us == BLACK && from == 60 {
                    if (self.castle & 4) != 0 && (occ.0 & (0x60u64 << 56)) == 0 && !self.is_attacked(60, WHITE) && !self.is_attacked(61, WHITE) && !self.is_attacked(62, WHITE) {
                        push_scored(60, 62, 0, 1);
                    }
                    if (self.castle & 8) != 0 && (occ.0 & (0x0Eu64 << 56)) == 0 && !self.is_attacked(60, WHITE) && !self.is_attacked(59, WHITE) && !self.is_attacked(58, WHITE) {
                        push_scored(60, 58, 0, 1);
                    }
                }
            }
        }
    }
}
