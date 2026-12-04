pub const DEFAULT_TIME_MS: u128 = 1000;
pub const MAX_DEPTH: usize = 32;
pub const TT_SIZE: usize = 1 << 21;
pub const NNUE_FILE: &str = "custom_net.nnue";
pub const INPUT_SIZE: usize = 768;
pub const HIDDEN_SIZE: usize = 256;

pub const PIECE_VAL: [i32; 13] = [
    0, 100, 320, 330, 500, 900, 20000, -100, -320, -330, -500, -900, -20000,
];

pub const KNIGHT_DIRS: [i32; 8] = [-33, -31, -18, -14, 14, 18, 31, 33];
pub const BISHOP_DIRS: [i32; 4] = [-17, -15, 15, 17];
pub const ROOK_DIRS: [i32; 4] = [-16, -1, 1, 16];
pub const KING_DIRS: [i32; 8] = [-17, -16, -15, -1, 1, 15, 16, 17];

pub const WK: u8 = 1;
pub const WQ: u8 = 2;
pub const BK: u8 = 4;
pub const BQ: u8 = 8;

pub const TT_EXACT: u8 = 0;
pub const TT_ALPHA: u8 = 1;
pub const TT_BETA: u8 = 2;

#[derive(Clone, Copy, PartialEq)]
pub struct Move {
    pub from: usize,
    pub to: usize,
    pub promo: u8,
    pub flags: u8,
    pub score: i32,
}

impl Move {
    #[inline(always)]
    pub fn pack(&self) -> u32 {
        (self.from as u32)
            | ((self.to as u32) << 8)
            | ((self.promo as u32) << 16)
            | ((self.flags as u32) << 24)
    }

    pub fn to_uci(&self) -> String {
        let mut s = String::with_capacity(5);
        s.push((b'a' + (self.from & 7) as u8) as char);
        s.push((b'8' - (self.from >> 4) as u8) as char);
        s.push((b'a' + (self.to & 7) as u8) as char);
        s.push((b'8' - (self.to >> 4) as u8) as char);
        match self.promo {
            5 | 11 => s.push('q'),
            4 | 10 => s.push('r'),
            3 | 9 => s.push('b'),
            2 | 8 => s.push('n'),
            _ => {}
        }
        s
    }
}

#[derive(Clone, Copy)]
pub struct UndoState {
    pub captured: u8,
    pub castle_rights: u8,
    pub ep_square: i32,
    pub wk_sq: usize,
    pub bk_sq: usize,
    pub hash: u64,
}

#[inline(always)]
pub fn to_sq64(sq128: usize) -> usize {
    ((sq128 >> 4) << 3) | (sq128 & 7)
}
