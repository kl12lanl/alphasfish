use crate::bb::{bishop_attacks, rook_attacks, Bitboard, TABLES};

pub const WHITE: usize = 0;
pub const BLACK: usize = 1;
pub const NONE: u8 = 12;

#[derive(Copy, Clone, PartialEq, Eq, Default)]
pub struct Move(pub u32);

impl Move {
    pub const NULL: Self = Self(0);

    #[inline(always)]
    pub const fn new(from: usize, to: usize, promo: u8, flag: u8) -> Self {
        Self((from as u32) | ((to as u32) << 6) | ((promo as u32) << 12) | ((flag as u32) << 16))
    }

    #[inline(always)]
    pub const fn from(self) -> usize { (self.0 & 0x3F) as usize }
    #[inline(always)]
    pub const fn to(self) -> usize { ((self.0 >> 6) & 0x3F) as usize }
    #[inline(always)]
    pub const fn promo(self) -> u8 { ((self.0 >> 12) & 0xF) as u8 }
    #[inline(always)]
    pub const fn flag(self) -> u8 { ((self.0 >> 16) & 0xF) as u8 }

    pub fn to_uci(self) -> String {
        if self == Self::NULL { return "0000".to_string(); }
        let (f1, r1) = ((self.from() % 8) as u8 + b'a', (self.from() / 8) as u8 + b'1');
        let (f2, r2) = ((self.to() % 8) as u8 + b'a', (self.to() / 8) as u8 + b'1');
        let mut s = format!("{}{}{}{}", f1 as char, r1 as char, f2 as char, r2 as char);
        match self.promo() {
            1 | 7 => s.push('n'),
            2 | 8 => s.push('b'),
            3 | 9 => s.push('r'),
            4 | 10 => s.push('q'),
            _ => {}
        }
        s
    }
}

pub struct Zobrist {
    pub psq: [[u64; 64]; 12],
    pub side: u64,
    pub castle: [u64; 16],
    pub ep: [u64; 64],
}

impl Zobrist {
    pub const fn new() -> Self {
        let mut psq = [[0u64; 64]; 12];
        let mut castle = [0u64; 16];
        let mut ep = [0u64; 64];
        let mut seed: u64 = 0x98F107;

        macro_rules! next_rand {
            () => {{
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            }};
        }

        let mut p = 0;
        while p < 12 {
            let mut s = 0;
            while s < 64 {
                psq[p][s] = next_rand!();
                s += 1;
            }
            p += 1;
        }
        let mut c = 0;
        while c < 16 {
            castle[c] = next_rand!();
            c += 1;
        }
        let mut e = 0;
        while e < 64 {
            ep[e] = next_rand!();
            e += 1;
        }
        let side = next_rand!();
        Self { psq, side, castle, ep }
    }
}

pub static ZOBRIST: Zobrist = Zobrist::new();

#[derive(Copy, Clone)]
pub struct Undo {
    pub cap: u8,
    pub castle: u8,
    pub ep: i8,
    pub halfmove: u16,
    pub hash: u64,
}

#[derive(Clone)]
pub struct Position {
    pub pieces: [Bitboard; 12],
    pub occ: [Bitboard; 3],
    pub board: [u8; 64],
    pub side: usize,
    pub castle: u8,
    pub ep: i8,
    pub halfmove: u16,
    pub hash: u64,
    pub history: Vec<u64>,
}

const CASTLE_MASK: [u8; 64] = [
    13, 15, 15, 15, 12, 15, 15, 14,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
     7, 15, 15, 15,  3, 15, 15, 11,
];

impl Position {
    pub fn startpos() -> Self {
        let mut pos = Self {
            pieces: [Bitboard::EMPTY; 12],
            occ: [Bitboard::EMPTY; 3],
            board: [NONE; 64],
            side: WHITE,
            castle: 15,
            ep: -1,
            halfmove: 0,
            hash: 0,
            history: Vec::with_capacity(256),
        };
        pos.load_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        pos
    }

    pub fn load_fen(&mut self, fen: &str) {
        self.pieces = [Bitboard::EMPTY; 12];
        self.occ = [Bitboard::EMPTY; 3];
        self.board = [NONE; 64];
        self.castle = 0;
        self.ep = -1;
        self.halfmove = 0;
        self.history.clear();

        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.is_empty() { return; }

        let mut r = 7usize;
        let mut f = 0usize;
        for ch in parts[0].chars() {
            if ch == '/' {
                r = r.saturating_sub(1);
                f = 0;
            } else if let Some(d) = ch.to_digit(10) {
                f += d as usize;
            } else {
                let p = match ch {
                    'P' => 0, 'N' => 1, 'B' => 2, 'R' => 3, 'Q' => 4, 'K' => 5,
                    'p' => 6, 'n' => 7, 'b' => 8, 'r' => 9, 'q' => 10, 'k' => 11,
                    _ => continue,
                };
                let sq = r * 8 + f;
                let bb = Bitboard::from_sq(sq);
                self.pieces[p] |= bb;
                let c = if p < 6 { WHITE } else { BLACK };
                self.occ[c] |= bb;
                self.occ[2] |= bb;
                self.board[sq] = p as u8;
                f += 1;
            }
        }

        self.side = if parts.get(1) == Some(&"b") { BLACK } else { WHITE };
        if let Some(&c_str) = parts.get(2) {
            for ch in c_str.chars() {
                match ch {
                    'K' => self.castle |= 1,
                    'Q' => self.castle |= 2,
                    'k' => self.castle |= 4,
                    'q' => self.castle |= 8,
                    _ => {}
                }
            }
        }
        if let Some(&ep_str) = parts.get(3) {
            if ep_str.len() >= 2 && ep_str != "-" {
                let b = ep_str.as_bytes();
                let ef = b[0].wrapping_sub(b'a') as usize;
                let er = b[1].wrapping_sub(b'1') as usize;
                if ef < 8 && er < 8 { self.ep = (er * 8 + ef) as i8; }
            }
        }
        if let Some(&hm) = parts.get(4) {
            self.halfmove = hm.parse().unwrap_or(0);
        }

        let mut h = 0u64;
        for sq in 0..64 {
            let p = self.board[sq];
            if p != NONE { h ^= ZOBRIST.psq[p as usize][sq]; }
        }
        if self.side == BLACK { h ^= ZOBRIST.side; }
        h ^= ZOBRIST.castle[self.castle as usize];
        if self.ep != -1 { h ^= ZOBRIST.ep[self.ep as usize]; }
        self.hash = h;
    }

    #[inline(always)]
    pub fn is_attacked(&self, sq: usize, by_side: usize) -> bool {
        let off = by_side * 6;
        let occ = self.occ[2];
        if !(TABLES.pawn_att[by_side ^ 1][sq] & self.pieces[off]).is_empty() { return true; }
        if !(TABLES.knight[sq] & self.pieces[off + 1]).is_empty() { return true; }
        if !(TABLES.king[sq] & self.pieces[off + 5]).is_empty() { return true; }
        let bq = self.pieces[off + 2] | self.pieces[off + 4];
        if !(bishop_attacks(sq, occ) & bq).is_empty() { return true; }
        let rq = self.pieces[off + 3] | self.pieces[off + 4];
        if !(rook_attacks(sq, occ) & rq).is_empty() { return true; }
        false
    }

    #[inline(always)]
    pub fn in_check(&self, side: usize) -> bool {
        let k_bb = self.pieces[side * 6 + 5];
        if k_bb.is_empty() { return true; }
        self.is_attacked(k_bb.lsb(), side ^ 1)
    }

    #[inline(always)]
    pub fn is_repetition(&self) -> bool {
        let len = self.history.len();
        let lim = (self.halfmove as usize).min(len);
        let mut i = 2;
        while i <= lim {
            if self.history[len - i] == self.hash { return true; }
            i += 2;
        }
        false
    }

    pub fn make_move(&mut self, m: Move) -> Undo {
        let (from, to, promo, flag) = (m.from(), m.to(), m.promo(), m.flag());
        let p = self.board[from] as usize;
        let cap = self.board[to];
        let us = self.side;
        let them = us ^ 1;

        let undo = Undo { cap, castle: self.castle, ep: self.ep, halfmove: self.halfmove, hash: self.hash };

        if p >= 12 || (p < 6) != (us == WHITE) || (cap != NONE && (cap < 6) == (us == WHITE)) {
            return undo;
        }

        self.history.push(self.hash);

        if self.ep != -1 { self.hash ^= ZOBRIST.ep[self.ep as usize]; }
        self.hash ^= ZOBRIST.castle[self.castle as usize];
        self.ep = -1;

        let from_bb = Bitboard::from_sq(from);
        let to_bb = Bitboard::from_sq(to);

        self.pieces[p] ^= from_bb;
        self.occ[us] ^= from_bb;
        self.occ[2] ^= from_bb;
        self.board[from] = NONE;
        self.hash ^= ZOBRIST.psq[p][from];

        if cap != NONE {
            self.pieces[cap as usize] ^= to_bb;
            self.occ[them] ^= to_bb;
            self.occ[2] ^= to_bb;
            self.hash ^= ZOBRIST.psq[cap as usize][to];
        } else if flag == 2 {
            let cap_sq = if us == WHITE { to - 8 } else { to + 8 };
            let ep_p = if us == WHITE { 6 } else { 0 };
            let c_bb = Bitboard::from_sq(cap_sq);
            self.pieces[ep_p] ^= c_bb;
            self.occ[them] ^= c_bb;
            self.occ[2] ^= c_bb;
            self.board[cap_sq] = NONE;
            self.hash ^= ZOBRIST.psq[ep_p][cap_sq];
        }

        let placed = if promo != 0 && (promo as usize) < 12 { promo as usize } else { p };
        self.pieces[placed] |= to_bb;
        self.occ[us] |= to_bb;
        self.occ[2] |= to_bb;
        self.board[to] = placed as u8;
        self.hash ^= ZOBRIST.psq[placed][to];

        if flag == 1 {
            let (rf, rt) = match to {
                6 => (7, 5), 2 => (0, 3), 62 => (63, 61), 58 => (56, 59), _ => (0, 0),
            };
            let rp = us * 6 + 3;
            let r_mask = Bitboard::from_sq(rf) | Bitboard::from_sq(rt);
            self.pieces[rp] ^= r_mask;
            self.occ[us] ^= r_mask;
            self.occ[2] ^= r_mask;
            self.board[rf] = NONE;
            self.board[rt] = rp as u8;
            self.hash ^= ZOBRIST.psq[rp][rf] ^ ZOBRIST.psq[rp][rt];
        } else if flag == 3 {
            self.ep = (if us == WHITE { from + 8 } else { from - 8 }) as i8;
            self.hash ^= ZOBRIST.ep[self.ep as usize];
        }

self.castle &= CASTLE_MASK[from] & CASTLE_MASK[to];
self.hash ^= ZOBRIST.castle[self.castle as usize];
self.halfmove = if p == 0 || p == 6 || cap != NONE { 0 } else { self.halfmove + 1 };
self.side ^= 1;
self.hash ^= ZOBRIST.side;
undo
}
pub fn unmake_move(&mut self, m: Move, u: Undo) {
if self.hash == u.hash && self.history.last() != Some(&u.hash) {
return;
}
self.side ^= 1;
self.castle = u.castle;
self.ep = u.ep;
self.halfmove = u.halfmove;
self.hash = u.hash;
self.history.pop();
let (from, to, promo, flag) = (m.from(), m.to(), m.promo(), m.flag());
let us = self.side;
let them = us ^ 1;
let placed = self.board[to] as usize;
if placed >= 12 { return; }
let orig_p = if promo != 0 { us * 6 } else { placed };
let from_bb = Bitboard::from_sq(from);
let to_bb = Bitboard::from_sq(to);
self.pieces[placed] ^= to_bb;
self.occ[us] ^= to_bb;
self.occ[2] ^= to_bb;
self.board[to] = NONE;
self.pieces[orig_p] |= from_bb;
self.occ[us] |= from_bb;
self.occ[2] |= from_bb;
self.board[from] = orig_p as u8;
if u.cap != NONE && (u.cap as usize) < 12 {
self.pieces[u.cap as usize] |= to_bb;
self.occ[them] |= to_bb;
self.occ[2] |= to_bb;
self.board[to] = u.cap;
} else if flag == 2 {
let cap_sq = if us == WHITE { to - 8 } else { to + 8 };
let ep_p = if us == WHITE { 6 } else { 0 };
let c_bb = Bitboard::from_sq(cap_sq);
self.pieces[ep_p] |= c_bb;
self.occ[them] |= c_bb;
self.occ[2] |= c_bb;
self.board[cap_sq] = ep_p as u8;
} else if flag == 1 {
let (rf, rt) = match to {
6 => (7, 5), 2 => (0, 3), 62 => (63, 61), 58 => (56, 59), _ => (0, 0),
};
let rp = us * 6 + 3;
let r_mask = Bitboard::from_sq(rf) | Bitboard::from_sq(rt);
self.pieces[rp] ^= r_mask;
self.occ[us] ^= r_mask;
self.occ[2] ^= r_mask;
self.board[rt] = NONE;
self.board[rf] = rp as u8;
}
}
pub fn to_fen(&self) -> String {
const CHARS: [char; 12] = ['P', 'N', 'B', 'R', 'Q', 'K', 'p', 'n', 'b', 'r', 'q', 'k'];
let mut s = String::with_capacity(64);
for r in (0..8).rev() {
let mut empty = 0;
for f in 0..8 {
let p = self.board[r * 8 + f];
if p == NONE {
empty += 1;
} else {
if empty > 0 {
s.push(std::char::from_digit(empty, 10).unwrap());
empty = 0;
}
s.push(CHARS[p as usize]);
}
}
if empty > 0 {
s.push(std::char::from_digit(empty, 10).unwrap());
}
if r > 0 {
s.push('/');
}
}
s.push(' ');
s.push(if self.side == WHITE { 'w' } else { 'b' });
s.push(' ');
if self.castle == 0 {
s.push('-');
} else {
if (self.castle & 1) != 0 { s.push('K'); }
if (self.castle & 2) != 0 { s.push('Q'); }
if (self.castle & 4) != 0 { s.push('k'); }
if (self.castle & 8) != 0 { s.push('q'); }
}
s.push(' ');
if self.ep == -1 {
s.push('-');
} else {
let ef = ((self.ep as u8) % 8 + b'a') as char;
let er = ((self.ep as u8) / 8 + b'1') as char;
s.push(ef);
s.push(er);
}
s.push_str(&format!(" {} 1", self.halfmove));
s
}
}
