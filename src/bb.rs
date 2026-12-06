use crate::pos::{Move, Position};

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Bitboard(pub u64);

impl Bitboard {
    pub const EMPTY: Self = Self(0);

    #[inline(always)]
    pub const fn from_sq(sq: usize) -> Self { Self(1u64 << sq) }
    #[inline(always)]
    pub const fn is_empty(self) -> bool { self.0 == 0 }
    #[inline(always)]
    pub const fn count(self) -> u32 { self.0.count_ones() }
    #[inline(always)]
    pub const fn lsb(self) -> usize { self.0.trailing_zeros() as usize }
    #[inline(always)]
    pub fn pop_lsb(&mut self) -> usize {
        let sq = self.lsb();
        self.0 &= self.0 - 1;
        sq
    }
}

impl std::ops::BitOr for Bitboard {
    type Output = Self;
    #[inline(always)]
    fn bitor(self, rhs: Self) -> Self { Self(self.0 | rhs.0) }
}
impl std::ops::BitOrAssign for Bitboard {
    #[inline(always)]
    fn bitor_assign(&mut self, rhs: Self) { self.0 |= rhs.0; }
}
impl std::ops::BitAnd for Bitboard {
    type Output = Self;
    #[inline(always)]
    fn bitand(self, rhs: Self) -> Self { Self(self.0 & rhs.0) }
}
impl std::ops::BitXorAssign for Bitboard {
    #[inline(always)]
    fn bitxor_assign(&mut self, rhs: Self) { self.0 ^= rhs.0; }
}
impl std::ops::Not for Bitboard {
    type Output = Self;
    #[inline(always)]
    fn not(self) -> Self { Self(!self.0) }
}

pub struct AttackTables {
    pub knight: [Bitboard; 64],
    pub king: [Bitboard; 64],
    pub pawn_att: [[Bitboard; 64]; 2],
}

impl AttackTables {
    pub const fn new() -> Self {
        let mut knight = [Bitboard::EMPTY; 64];
        let mut king = [Bitboard::EMPTY; 64];
        let mut pawn_att = [[Bitboard::EMPTY; 64]; 2];
        let mut sq = 0;
        while sq < 64 {
            let r = (sq / 8) as i32;
            let f = (sq % 8) as i32;
            let ko: [(i32, i32); 8] = [(-2,-1),(-2,1),(-1,-2),(-1,2),(1,-2),(1,2),(2,-1),(2,1)];
            let mut i = 0;
            while i < 8 {
                let (nr, nf) = (r + ko[i].0, f + ko[i].1);
                if nr >= 0 && nr < 8 && nf >= 0 && nf < 8 { knight[sq].0 |= 1u64 << (nr * 8 + nf); }
                i += 1;
            }
            let kgo: [(i32, i32); 8] = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)];
            let mut j = 0;
            while j < 8 {
                let (nr, nf) = (r + kgo[j].0, f + kgo[j].1);
                if nr >= 0 && nr < 8 && nf >= 0 && nf < 8 { king[sq].0 |= 1u64 << (nr * 8 + nf); }
                j += 1;
            }
            if r < 7 {
                if f > 0 { pawn_att[0][sq].0 |= 1u64 << ((r + 1) * 8 + (f - 1)); }
                if f < 7 { pawn_att[0][sq].0 |= 1u64 << ((r + 1) * 8 + (f + 1)); }
            }
            if r > 0 {
                if f > 0 { pawn_att[1][sq].0 |= 1u64 << ((r - 1) * 8 + (f - 1)); }
                if f < 7 { pawn_att[1][sq].0 |= 1u64 << ((r - 1) * 8 + (f + 1)); }
            }
            sq += 1;
        }
        Self { knight, king, pawn_att }
    }
}

pub static TABLES: AttackTables = AttackTables::new();

#[inline(always)]
pub fn rook_attacks(sq: usize, occ: Bitboard) -> Bitboard {
    let mut att = 0u64;
    let (r, f) = ((sq / 8) as i32, (sq % 8) as i32);
    for &(dr, df) in &[(-1, 0), (1, 0), (0, -1), (0, 1)] {
        let (mut nr, mut nf) = (r + dr, f + df);
        while (0..8).contains(&nr) && (0..8).contains(&nf) {
            let bit = 1u64 << (nr * 8 + nf);
            att |= bit;
            if (occ.0 & bit) != 0 { break; }
            nr += dr; nf += df;
        }
    }
    Bitboard(att)
}

#[inline(always)]
pub fn bishop_attacks(sq: usize, occ: Bitboard) -> Bitboard {
    let mut att = 0u64;
    let (r, f) = ((sq / 8) as i32, (sq % 8) as i32);
    for &(dr, df) in &[(-1, -1), (-1, 1), (1, -1), (1, 1)] {
        let (mut nr, mut nf) = (r + dr, f + df);
        while (0..8).contains(&nr) && (0..8).contains(&nf) {
            let bit = 1u64 << (nr * 8 + nf);
            att |= bit;
            if (occ.0 & bit) != 0 { break; }
            nr += dr; nf += df;
        }
    }
    Bitboard(att)
}

#[inline(always)]
pub fn queen_attacks(sq: usize, occ: Bitboard) -> Bitboard {
    rook_attacks(sq, occ) | bishop_attacks(sq, occ)
}

#[inline(always)]
const fn piece_see_val(p: usize) -> i32 {
    match p {
        0 | 6 => 100, 1 | 7 => 320, 2 | 8 => 330,
        3 | 9 => 500, 4 | 10 => 900, 5 | 11 => 20000, _ => 0,
    }
}

pub fn see_ge(pos: &Position, m: Move, threshold: i32) -> bool {
    let (from, to) = (m.from(), m.to());
    let mut next_victim = if m.promo() != 0 { m.promo() as usize } else { pos.board[from] as usize };
    let mut balance = if m.flag() == 2 { 100 } else { piece_see_val(pos.board[to] as usize) } - threshold;
    if balance < 0 { return false; }
    balance -= piece_see_val(next_victim);
    if balance >= 0 { return true; }

    let mut occ = pos.occ[2].0 ^ (1u64 << from);
    if m.flag() == 2 {
        occ ^= 1u64 << (if pos.side == 0 { to - 8 } else { to + 8 });
    }

    let mut side = pos.side ^ 1;
    let bishops = pos.pieces[2].0 | pos.pieces[8].0 | pos.pieces[4].0 | pos.pieces[10].0;
    let rooks = pos.pieces[3].0 | pos.pieces[9].0 | pos.pieces[4].0 | pos.pieces[10].0;

    loop {
        let off = side * 6;
        let mut att = (TABLES.pawn_att[side ^ 1][to].0 & pos.pieces[off].0)
            | (TABLES.knight[to].0 & pos.pieces[off + 1].0)
            | (bishop_attacks(to, Bitboard(occ)).0 & bishops & pos.occ[side].0)
            | (rook_attacks(to, Bitboard(occ)).0 & rooks & pos.occ[side].0)
            | (TABLES.king[to].0 & pos.pieces[off + 5].0);
        att &= occ;
        if att == 0 { break; }

        side ^= 1;
        balance = -balance - 1 - piece_see_val(next_victim);
        let mut found = false;
        for pt in 0..6 {
            let sub = att & pos.pieces[off + pt].0;
            if sub != 0 {
                occ ^= 1u64 << (sub.trailing_zeros() as usize);
                next_victim = off + pt;
                found = true;
                break;
            }
        }
        if !found { break; }
        if balance >= 0 {
            if next_victim == off + 5 && (att & pos.occ[side].0) != 0 { side ^= 1; }
            break;
        }
    }
    pos.side != side
}
