#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Bitboard(pub u64);

impl Bitboard {
    pub const EMPTY: Self = Self(0);

    #[inline(always)]
    pub const fn from_sq(sq: usize) -> Self {
        Self(1u64 << sq)
    }

    #[inline(always)]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline(always)]
    pub const fn count(self) -> u32 {
        self.0.count_ones()
    }

    #[inline(always)]
    pub const fn lsb(self) -> usize {
        self.0.trailing_zeros() as usize
    }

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

            let k_offsets: [(i32, i32); 8] = [
                (-2, -1), (-2, 1), (-1, -2), (-1, 2),
                (1, -2), (1, 2), (2, -1), (2, 1),
            ];
            let mut i = 0;
            while i < 8 {
                let nr = r + k_offsets[i].0;
                let nf = f + k_offsets[i].1;
                if nr >= 0 && nr < 8 && nf >= 0 && nf < 8 {
                    knight[sq].0 |= 1u64 << (nr * 8 + nf);
                }
                i += 1;
            }

            let king_offsets: [(i32, i32); 8] = [
                (-1, -1), (-1, 0), (-1, 1), (0, -1),
                (0, 1), (1, -1), (1, 0), (1, 1),
            ];
            let mut j = 0;
            while j < 8 {
                let nr = r + king_offsets[j].0;
                let nf = f + king_offsets[j].1;
                if nr >= 0 && nr < 8 && nf >= 0 && nf < 8 {
                    king[sq].0 |= 1u64 << (nr * 8 + nf);
                }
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
    let r = (sq / 8) as i32;
    let f = (sq % 8) as i32;
    for &(dr, df) in &[(-1, 0), (1, 0), (0, -1), (0, 1)] {
        let mut nr = r + dr;
        let mut nf = f + df;
        while (0..8).contains(&nr) && (0..8).contains(&nf) {
            let bit = 1u64 << (nr * 8 + nf);
            att |= bit;
            if (occ.0 & bit) != 0 { break; }
            nr += dr;
            nf += df;
        }
    }
    Bitboard(att)
}

#[inline(always)]
pub fn bishop_attacks(sq: usize, occ: Bitboard) -> Bitboard {
    let mut att = 0u64;
    let r = (sq / 8) as i32;
    let f = (sq % 8) as i32;
    for &(dr, df) in &[(-1, -1), (-1, 1), (1, -1), (1, 1)] {
        let mut nr = r + dr;
        let mut nf = f + df;
        while (0..8).contains(&nr) && (0..8).contains(&nf) {
            let bit = 1u64 << (nr * 8 + nf);
            att |= bit;
            if (occ.0 & bit) != 0 { break; }
            nr += dr;
            nf += df;
        }
    }
    Bitboard(att)
}

#[inline(always)]
pub fn queen_attacks(sq: usize, occ: Bitboard) -> Bitboard {
    rook_attacks(sq, occ) | bishop_attacks(sq, occ)
}
