use crate::bb::{bishop_attacks, queen_attacks, rook_attacks, TABLES};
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
    pub fn new() -> Self {
        Self { list: [ScoredMove::default(); 256], len: 0 }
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
        let mut best_i = idx;
        let mut best_s = self.list[idx].score;
        for j in (idx + 1)..self.len {
            if self.list[j].score > best_s {
                best_s = self.list[j].score;
                best_i = j;
            }
        }
        if best_i != idx {
            self.list.swap(idx, best_i);
        }
        self.list[idx].mv
    }
}

#[inline(always)]
const fn piece_order_val(p: usize) -> i32 {
    match p {
        0 | 6 => 10,
        1 | 7 => 20,
        2 | 8 => 30,
        3 | 9 => 40,
        4 | 10 => 50,
        5 | 11 => 60,
        _ => 0,
    }
}

#[inline(always)]
const fn mvv_lva(attacker: usize, victim: usize) -> i32 {
    piece_order_val(victim) + 6 - (piece_order_val(attacker) / 10)
}

impl Position {
    pub fn generate_moves(&self, list: &mut MoveList, caps_only: bool, tt_move: Move, k1: Move, k2: Move, history: &[[i32; 64]; 12]) {
        let us = self.side;
        let them = us ^ 1;
        let occ = self.occ[2];
        let our_occ = self.occ[us];
        let their_occ = self.occ[them];
        let off = us * 6;

        let mut add = |m: Move, is_cap: bool, victim: u8, attacker: usize| {
            if caps_only && !is_cap && m.promo() == 0 {
                return;
            }
            let sc = if m == tt_move {
                2_000_000
            } else if is_cap {
                let v = if victim != NONE { victim as usize } else { 0 };
                1_000_000 + mvv_lva(attacker, v) * 100
            } else if m.promo() == 4 || m.promo() == 10 {
                950_000
            } else if m == k1 {
                900_000
            } else if m == k2 {
                800_000
            } else {
                history[attacker][m.to()]
            };
            list.push(m, sc);
        };

        let mut pawns = self.pieces[off];
        while !pawns.is_empty() {
            let from = pawns.pop_lsb();
            let r = from / 8;
            if us == WHITE {
                let to = from + 8;
                if (occ.0 & (1u64 << to)) == 0 {
                    if r == 6 {
                        for pr in [4u8, 3, 2, 1] { add(Move::new(from, to, pr, 0), false, NONE, 0); }
                    } else {
                        add(Move::new(from, to, 0, 0), false, NONE, 0);
                        if r == 1 && (occ.0 & (1u64 << (from + 16))) == 0 {
                            add(Move::new(from, from + 16, 0, 3), false, NONE, 0);
                        }
                    }
                }
                let mut att = TABLES.pawn_att[WHITE][from] & their_occ;
                while !att.is_empty() {
                    let cto = att.pop_lsb();
                    let vic = self.board[cto];
                    if r == 6 {
                        for pr in [4u8, 3, 2, 1] { add(Move::new(from, cto, pr, 0), true, vic, 0); }
                    } else {
                        add(Move::new(from, cto, 0, 0), true, vic, 0);
                    }
                }
                if self.ep != -1 && (TABLES.pawn_att[WHITE][from].0 & (1u64 << (self.ep as usize))) != 0 {
                    add(Move::new(from, self.ep as usize, 0, 2), true, 6, 0);
                }
            } else {
                let to = from - 8;
                if (occ.0 & (1u64 << to)) == 0 {
                    if r == 1 {
                        for pr in [10u8, 9, 8, 7] { add(Move::new(from, to, pr, 0), false, NONE, 6); }
                    } else {
                        add(Move::new(from, to, 0, 0), false, NONE, 6);
                        if r == 6 && (occ.0 & (1u64 << (from - 16))) == 0 {
                            add(Move::new(from, from - 16, 0, 3), false, NONE, 6);
                        }
                    }
                }
                let mut att = TABLES.pawn_att[BLACK][from] & their_occ;
                while !att.is_empty() {
                    let cto = att.pop_lsb();
                    let vic = self.board[cto];
                    if r == 1 {
                        for pr in [10u8, 9, 8, 7] { add(Move::new(from, cto, pr, 0), true, vic, 6); }
                    } else {
                        add(Move::new(from, cto, 0, 0), true, vic, 6);
                    }
                }
                if self.ep != -1 && (TABLES.pawn_att[BLACK][from].0 & (1u64 << (self.ep as usize))) != 0 {
                    add(Move::new(from, self.ep as usize, 0, 2), true, 0, 6);
                }
            }
        }

        let mut knights = self.pieces[off + 1];
        while !knights.is_empty() {
            let from = knights.pop_lsb();
            let mut att = TABLES.knight[from] & !our_occ;
            while !att.is_empty() {
                let to = att.pop_lsb();
                let vic = self.board[to];
                add(Move::new(from, to, 0, 0), vic != NONE, vic, off + 1);
            }
        }

        let mut bishops = self.pieces[off + 2];
        while !bishops.is_empty() {
            let from = bishops.pop_lsb();
            let mut att = bishop_attacks(from, occ) & !our_occ;
            while !att.is_empty() {
                let to = att.pop_lsb();
                let vic = self.board[to];
                add(Move::new(from, to, 0, 0), vic != NONE, vic, off + 2);
            }
        }

        let mut rooks = self.pieces[off + 3];
        while !rooks.is_empty() {
            let from = rooks.pop_lsb();
            let mut att = rook_attacks(from, occ) & !our_occ;
            while !att.is_empty() {
                let to = att.pop_lsb();
                let vic = self.board[to];
                add(Move::new(from, to, 0, 0), vic != NONE, vic, off + 3);
            }
        }

        let mut queens = self.pieces[off + 4];
        while !queens.is_empty() {
            let from = queens.pop_lsb();
            let mut att = queen_attacks(from, occ) & !our_occ;
            while !att.is_empty() {
                let to = att.pop_lsb();
                let vic = self.board[to];
                add(Move::new(from, to, 0, 0), vic != NONE, vic, off + 4);
            }
        }

        let k_bb = self.pieces[off + 5];
        if !k_bb.is_empty() {
            let from = k_bb.lsb();
            let mut att = TABLES.king[from] & !our_occ;
            while !att.is_empty() {
                let to = att.pop_lsb();
                let vic = self.board[to];
                add(Move::new(from, to, 0, 0), vic != NONE, vic, off + 5);
            }
            if !caps_only {
                if us == WHITE && from == 4 {
                    if (self.castle & 1) != 0 && self.board[5] == NONE && self.board[6] == NONE
                        && !self.is_attacked(4, BLACK) && !self.is_attacked(5, BLACK) && !self.is_attacked(6, BLACK)
                    {
                        add(Move::new(4, 6, 0, 1), false, NONE, 5);
                    }
                    if (self.castle & 2) != 0 && self.board[3] == NONE && self.board[2] == NONE && self.board[1] == NONE
                        && !self.is_attacked(4, BLACK) && !self.is_attacked(3, BLACK) && !self.is_attacked(2, BLACK)
                    {
                        add(Move::new(4, 2, 0, 1), false, NONE, 5);
                    }
                } else if us == BLACK && from == 60 {
                    if (self.castle & 4) != 0 && self.board[61] == NONE && self.board[62] == NONE
                        && !self.is_attacked(60, WHITE) && !self.is_attacked(61, WHITE) && !self.is_attacked(62, WHITE)
                    {
                        add(Move::new(60, 62, 0, 1), false, NONE, 11);
                    }
                    if (self.castle & 8) != 0 && self.board[59] == NONE && self.board[58] == NONE && self.board[57] == NONE
                        && !self.is_attacked(60, WHITE) && !self.is_attacked(59, WHITE) && !self.is_attacked(58, WHITE)
                    {
                        add(Move::new(60, 58, 0, 1), false, NONE, 11);
                    }
                }
            }
        }
    }
}
