use crate::nnue::{get_feature_idx, Accumulator, NNUEWeights};
use crate::types::*;
use crate::zobrist::{TTEntry, Zobrist};
use std::time::Instant;

pub struct Engine {
    pub board: [u8; 128],
    pub side: usize,
    pub castle_rights: u8,
    pub ep_square: i32,
    pub wk_sq: usize,
    pub bk_sq: usize,
    pub castle_mask: [u8; 128],
    pub zobrist: Zobrist,
    pub hash: u64,
    pub hash_history: Vec<u64>,
    pub tt: Vec<TTEntry>,
    pub killers: [[u32; 2]; 64],
    pub history: [[i32; 128]; 13],
    pub nnue: NNUEWeights,
    pub acc_stack: [Accumulator; 64],
    pub ply: usize,
    pub nodes: u64,
    pub stop_search: bool,
    pub start_time: Instant,
    pub time_limit_ms: u128,
}

impl Engine {
    pub fn new() -> Self {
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
            zobrist: Zobrist::new(),
            hash: 0,
            hash_history: Vec::with_capacity(512),
            tt: vec![TTEntry::empty(); TT_SIZE],
            killers: [[0; 2]; 64],
            history: [[0; 128]; 13],
            nnue: NNUEWeights::load_or_default(),
            acc_stack: [Accumulator::new(); 64],
            ply: 0,
            nodes: 0,
            stop_search: false,
            start_time: Instant::now(),
            time_limit_ms: DEFAULT_TIME_MS,
        };
        eng.init_board();
        eng
    }

    pub fn compute_full_hash(&self) -> u64 {
        let mut h = 0u64;
        for r in 0..8 {
            for f in 0..8 {
                let sq = (r << 4) | f;
                let p = self.board[sq];
                if p != 0 {
                    h ^= self.zobrist.pieces[p as usize][sq];
                }
            }
        }
        h ^= self.zobrist.castle[self.castle_rights as usize];
        if self.ep_square != -1 {
            h ^= self.zobrist.ep[self.ep_square as usize];
        }
        if self.side == 1 {
            h ^= self.zobrist.side;
        }
        h
    }

    pub fn init_board(&mut self) {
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
        self.hash_history.clear();
        self.hash = self.compute_full_hash();
        self.hash_history.push(self.hash);
        self.refresh_accumulator();
    }

    #[inline(always)]
    pub fn nnue_add(&mut self, ply: usize, piece: u8, sq64: usize) {
        if piece == 0 {
            return;
        }
        let idx_w = get_feature_idx(piece, sq64, 0);
        let idx_b = get_feature_idx(piece, sq64, 1);
        for i in 0..HIDDEN_SIZE {
            self.acc_stack[ply].v[0][i] = self.acc_stack[ply].v[0][i]
                .saturating_add(self.nnue.feature_weights[idx_w][i]);
            self.acc_stack[ply].v[1][i] = self.acc_stack[ply].v[1][i]
                .saturating_add(self.nnue.feature_weights[idx_b][i]);
        }
    }

    #[inline(always)]
    pub fn nnue_sub(&mut self, ply: usize, piece: u8, sq64: usize) {
        if piece == 0 {
            return;
        }
        let idx_w = get_feature_idx(piece, sq64, 0);
        let idx_b = get_feature_idx(piece, sq64, 1);
        for i in 0..HIDDEN_SIZE {
            self.acc_stack[ply].v[0][i] = self.acc_stack[ply].v[0][i]
                .saturating_sub(self.nnue.feature_weights[idx_w][i]);
            self.acc_stack[ply].v[1][i] = self.acc_stack[ply].v[1][i]
                .saturating_sub(self.nnue.feature_weights[idx_b][i]);
        }
    }

    pub fn refresh_accumulator(&mut self) {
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
    pub fn evaluate_nnue(&self) -> i32 {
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
    pub fn is_square_attacked(&self, sq: usize, by_side: usize) -> bool {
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
    pub fn in_check(&self, check_side: usize) -> bool {
        let k_sq = if check_side == 0 { self.wk_sq } else { self.bk_sq };
        self.is_square_attacked(k_sq, check_side ^ 1)
    }

    pub fn is_repetition(&self) -> bool {
        let len = self.hash_history.len();
        if len < 5 {
            return false;
        }
        let mut i = len - 3;
        while i > 0 {
            if self.hash_history[i] == self.hash {
                return true;
            }
            if i < 2 {
                break;
            }
            i -= 2;
        }
        false
    }
}
