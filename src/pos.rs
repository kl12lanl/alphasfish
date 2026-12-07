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
        if self.0 == 0 { return "0000".to_string(); }
        let f1 = (b'a' + (self.from() % 8) as u8) as char;
        let r1 = (b'1' + (self.from() / 8) as u8) as char;
        let f2 = (b'a' + (self.to() % 8) as u8) as char;
        let r2 = (b'1' + (self.to() / 8) as u8) as char;
        let p = match self.promo() {
            4 | 10 => "q",
            3 | 9 => "r",
            2 | 8 => "b",
            1 | 7 => "n",
            _ => "",
        };
        format!("{}{}{}{}{}", f1, r1, f2, r2, p)
    }
}

#[derive(Copy, Clone)]
pub struct Undo {
    pub captured: u8,
    pub castle: u8,
    pub ep: i8,
    pub hash: u64,
}

pub struct Zobrist {
    pub pieces: [[u64; 64]; 12],
    pub castle: [u64; 16],
    pub ep: [u64; 64],
    pub side: u64,
}

impl Zobrist {
    pub const fn new() -> Self {
        let mut s: u64 = 0x9E3779B97F4A7C15;
        macro_rules! next {
            () => {{
                s ^= s << 13; s ^= s >> 7; s ^= s << 17; s
            }};
        }
        let mut pieces = [[0u64; 64]; 12];
        let mut p = 0;
        while p < 12 {
            let mut sq = 0;
            while sq < 64 { pieces[p][sq] = next!(); sq += 1; }
            p += 1;
        }
        let mut castle = [0u64; 16];
        let mut c = 0;
        while c < 16 { castle[c] = next!(); c += 1; }
        let mut ep = [0u64; 64];
        let mut e = 0;
        while e < 64 { ep[e] = next!(); e += 1; }
        let side = next!();
        Self { pieces, castle, ep, side }
    }
}

pub static ZOBRIST: Zobrist = Zobrist::new();

pub struct Position {
    pub pieces: [Bitboard; 12],
    pub occ: [Bitboard; 3],
    pub board: [u8; 64],
    pub side: usize,
    pub castle: u8,
    pub ep: i8,
    pub hash: u64,
    pub history_hash: [u64; 512],
    pub hist_len: usize,
}

impl Position {
    pub fn startpos() -> Self {
        let mut pos = Self {
            pieces: [Bitboard::EMPTY; 12],
            occ: [Bitboard::EMPTY; 3],
            board: [NONE; 64],
            side: WHITE,
            castle: 15,
            ep: -1,
            hash: 0,
            history_hash: [0; 512],
            hist_len: 0,
        };
        pos.load_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        pos
    }

    pub fn put_piece(&mut self, p: u8, sq: usize) {
        let b = Bitboard::from_sq(sq);
        self.pieces[p as usize] |= b;
        self.occ[(p / 6) as usize] |= b;
        self.occ[2] |= b;
        self.board[sq] = p;
        self.hash ^= ZOBRIST.pieces[p as usize][sq];
    }

    pub fn remove_piece(&mut self, sq: usize) -> u8 {
        let p = self.board[sq];
        if p != NONE {
            let b = Bitboard::from_sq(sq);
            self.pieces[p as usize] ^= b;
            self.occ[(p / 6) as usize] ^= b;
            self.occ[2] ^= b;
            self.board[sq] = NONE;
            self.hash ^= ZOBRIST.pieces[p as usize][sq];
        }
        p
    }

    pub fn load_fen(&mut self, fen: &str) {
        self.pieces = [Bitboard::EMPTY; 12];
        self.occ = [Bitboard::EMPTY; 3];
        self.board = [NONE; 64];
        self.hash = 0;
        self.hist_len = 0;

        let parts: Vec<&str> = fen.split_whitespace().collect();
        let mut r = 7i32;
        let mut f = 0i32;
        for ch in parts.first().unwrap_or(&"").chars() {
            if ch == '/' { r -= 1; f = 0; }
            else if let Some(d) = ch.to_digit(10) { f += d as i32; }
            else {
                let p = match ch {
                    'P' => 0, 'N' => 1, 'B' => 2, 'R' => 3, 'Q' => 4, 'K' => 5,
                    'p' => 6, 'n' => 7, 'b' => 8, 'r' => 9, 'q' => 10, 'k' => 11,
                    _ => NONE,
                };
                if p != NONE && (0..8).contains(&r) && (0..8).contains(&f) {
                    self.put_piece(p, (r * 8 + f) as usize);
                }
                f += 1;
            }
        }
        self.side = if parts.get(1) == Some(&"b") { BLACK } else { WHITE };
        if self.side == BLACK { self.hash ^= ZOBRIST.side; }

        self.castle = 0;
        if let Some(c) = parts.get(2) {
            if c.contains('K') { self.castle |= 1; }
            if c.contains('Q') { self.castle |= 2; }
            if c.contains('k') { self.castle |= 4; }
            if c.contains('q') { self.castle |= 8; }
        }
        self.hash ^= ZOBRIST.castle[self.castle as usize];

        self.ep = -1;
        if let Some(ep_s) = parts.get(3) {
            if ep_s.len() == 2 {
                let bytes = ep_s.as_bytes();
                let ef = (bytes[0] as i8) - (b'a' as i8);
                let er = (bytes[1] as i8) - (b'1' as i8);
                if (0..8).contains(&ef) && (0..8).contains(&er) {
                    self.ep = er * 8 + ef;
                    self.hash ^= ZOBRIST.ep[self.ep as usize];
                }
            }
        }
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
    pub fn in_check(&self, s: usize) -> bool {
        let k_bb = self.pieces[s * 6 + 5];
        !k_bb.is_empty() && self.is_attacked(k_bb.lsb(), s ^ 1)
    }

    pub fn make_move(&mut self, m: Move) -> Undo {
        let undo = Undo { captured: self.board[m.to()], castle: self.castle, ep: self.ep, hash: self.hash };
        if self.hist_len < 512 {
            self.history_hash[self.hist_len] = self.hash;
            self.hist_len += 1;
        }

        if self.ep != -1 { self.hash ^= ZOBRIST.ep[self.ep as usize]; self.ep = -1; }
        self.hash ^= ZOBRIST.castle[self.castle as usize];

        let from = m.from();
        let to = m.to();
        let flag = m.flag();
        let p = self.remove_piece(from);
        if undo.captured != NONE { self.remove_piece(to); }

        if flag == 2 {
            let cap_sq = if self.side == WHITE { to - 8 } else { to + 8 };
            self.remove_piece(cap_sq);
        } else if flag == 3 {
            self.ep = if self.side == WHITE { (from + 8) as i8 } else { (from - 8) as i8 };
            self.hash ^= ZOBRIST.ep[self.ep as usize];
        } else if flag == 1 {
            match to {
                6 => { let r = self.remove_piece(7); self.put_piece(r, 5); }
                2 => { let r = self.remove_piece(0); self.put_piece(r, 3); }
                62 => { let r = self.remove_piece(63); self.put_piece(r, 61); }
                58 => { let r = self.remove_piece(56); self.put_piece(r, 59); }
                _ => {}
            }
        }

        let placed = if m.promo() != 0 { m.promo() } else { p };
        self.put_piece(placed, to);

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
        self.castle &= CASTLE_MASK[from] & CASTLE_MASK[to];
        self.hash ^= ZOBRIST.castle[self.castle as usize];
        self.side ^= 1;
        self.hash ^= ZOBRIST.side;
        undo
    }

    pub fn unmake_move(&mut self, m: Move, u: Undo) {
        self.side ^= 1;
        self.castle = u.castle;
        self.ep = u.ep;
        if self.hist_len > 0 { self.hist_len -= 1; }

        let from = m.from();
        let to = m.to();
        let flag = m.flag();
        let placed = self.remove_piece(to);
        let orig = if m.promo() != 0 { if self.side == WHITE { 0 } else { 6 } } else { placed };
        self.put_piece(orig, from);

        if u.captured != NONE { self.put_piece(u.captured, to); }
        if flag == 2 {
            let cap_sq = if self.side == WHITE { to - 8 } else { to + 8 };
            self.put_piece(if self.side == WHITE { 6 } else { 0 }, cap_sq);
        } else if flag == 1 {
            match to {
                6 => { let r = self.remove_piece(5); self.put_piece(r, 7); }
                2 => { let r = self.remove_piece(3); self.put_piece(r, 0); }
                62 => { let r = self.remove_piece(61); self.put_piece(r, 63); }
                58 => { let r = self.remove_piece(59); self.put_piece(r, 56); }
                _ => {}
            }
        }
        self.hash = u.hash;
    }

    #[inline(always)]
    pub fn is_repetition(&self) -> bool {
        if self.hist_len < 4 { return false; }
        let mut i = self.hist_len - 2;
        loop {
if self.history_hash[i] == self.hash { return true; }
if i < 2 { break; }
i -= 2;
}
false
}
pub fn to_fen(&self) -> String {
let mut s = String::with_capacity(80);
const CHARS: [u8; 12] = *b"PNBRQKpnbrqk";
for r in (0..8).rev() {
let mut empty = 0;
for f in 0..8 {
let p = self.board[r * 8 + f];
if p == NONE {
empty += 1;
} else {
if empty > 0 { s.push((b'0' + empty) as char); empty = 0; }
s.push(CHARS[p as usize] as char);
}
}
if empty > 0 { s.push((b'0' + empty) as char); }
if r > 0 { s.push('/'); }
}
s.push_str(if self.side == WHITE { " w " } else { " b " });
let mut c = String::new();
if (self.castle & 1) != 0 { c.push('K'); }
if (self.castle & 2) != 0 { c.push('Q'); }
if (self.castle & 4) != 0 { c.push('k'); }
if (self.castle & 8) != 0 { c.push('q'); }
if c.is_empty() { c.push('-'); }
s.push_str(&c);
s.push(' ');
if self.ep == -1 {
s.push('-');
} else {
let ep = self.ep as u8;
s.push((b'a' + (ep % 8)) as char);
s.push((b'1' + (ep / 8)) as char);
}
s.push_str(" 0 1");
s
}
}
