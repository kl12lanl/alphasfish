use crate::pos::{Move, Position};
use std::sync::LazyLock;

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
            let (r, f) = ((sq / 8) as i32, (sq % 8) as i32);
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

#[derive(Copy, Clone, Default)]
struct MagicEntry {
    mask: u64,
    magic: u64,
    shift: u32,
    offset: usize,
}

struct MagicTables {
    rook_entries: [MagicEntry; 64],
    bishop_entries: [MagicEntry; 64],
    attacks: Vec<u64>,
}

fn slow_rook_att(sq: usize, occ: u64) -> u64 {
    let mut att = 0u64;
    let (r, f) = ((sq / 8) as i32, (sq % 8) as i32);
    for &(dr, df) in &[(-1, 0), (1, 0), (0, -1), (0, 1)] {
        let (mut nr, mut nf) = (r + dr, f + df);
        while (0..8).contains(&nr) && (0..8).contains(&nf) {
            let b = 1u64 << (nr * 8 + nf);
            att |= b;
            if (occ & b) != 0 { break; }
            nr += dr; nf += df;
        }
    }
    att
}

fn slow_bishop_att(sq: usize, occ: u64) -> u64 {
    let mut att = 0u64;
    let (r, f) = ((sq / 8) as i32, (sq % 8) as i32);
    for &(dr, df) in &[(-1, -1), (-1, 1), (1, -1), (1, 1)] {
        let (mut nr, mut nf) = (r + dr, f + df);
        while (0..8).contains(&nr) && (0..8).contains(&nf) {
            let b = 1u64 << (nr * 8 + nf);
            att |= b;
            if (occ & b) != 0 { break; }
            nr += dr; nf += df;
        }
    }
    att
}

fn build_magics() -> MagicTables {
    let mut rng: u64 = 0x10624DD3F16835B7;
    let mut next_rand = || -> u64 {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        rng.wrapping_mul(0x2545F4914F6CDD1D)
    };
    let mut sparse_rand = || -> u64 { next_rand() & next_rand() & next_rand() };

    let mut rook_entries = [MagicEntry::default(); 64];
    let mut bishop_entries = [MagicEntry::default(); 64];
    let mut attacks = Vec::with_capacity(108_000);

    for sq in 0..64 {
        let (r, f) = (sq / 8, sq % 8);
        let mut rmask = 0u64;
        for nr in 1..7 { if nr != r { rmask |= 1u64 << (nr * 8 + f); } }
        for nf in 1..7 { if nf != f { rmask |= 1u64 << (r * 8 + nf); } }

        let bits = rmask.count_ones();
        let size = 1usize << bits;
        let mut occs = vec![0u64; size];
        let mut atts = vec![0u64; size];
        let mut sub = 0u64;
        for i in 0..size {
            occs[i] = sub;
            atts[i] = slow_rook_att(sq, sub);
            sub = sub.wrapping_sub(rmask) & rmask;
        }

        let shift = 64 - bits;
        let mut used = vec![u64::MAX; size];
        let magic = loop {
            let cand = sparse_rand();
            used.fill(u64::MAX);
            let mut ok = true;
            for i in 0..size {
                let idx = (occs[i].wrapping_mul(cand) >> shift) as usize;
                if used[idx] == u64::MAX { used[idx] = atts[i]; }
                else if used[idx] != atts[i] { ok = false; break; }
            }
            if ok { break cand; }
        };
        let offset = attacks.len();
        attacks.extend_from_slice(&used);
        rook_entries[sq] = MagicEntry { mask: rmask, magic, shift, offset };

        let mut bmask = 0u64;
        for &(dr, df) in &[(-1i32, -1i32), (-1, 1), (1, -1), (1, 1)] {
            let (mut nr, mut nf) = (r as i32 + dr, f as i32 + df);
            while (1..7).contains(&nr) && (1..7).contains(&nf) {
                bmask |= 1u64 << (nr * 8 + nf);
                nr += dr; nf += df;
            }
        }
        let bbits = bmask.count_ones();
        let bsize = 1usize << bbits;
        let mut boccs = vec![0u64; bsize];
        let mut batts = vec![0u64; bsize];
        let mut bsub = 0u64;
        for i in 0..bsize {
            boccs[i] = bsub;
            batts[i] = slow_bishop_att(sq, bsub);
            bsub = bsub.wrapping_sub(bmask) & bmask;
        }
        let bshift = 64 - bbits;
        let mut bused = vec![u64::MAX; bsize];
        let bmagic = loop {
            let cand = sparse_rand();
            bused.fill(u64::MAX);
            let mut ok = true;
            for i in 0..bsize {
                let idx = (boccs[i].wrapping_mul(cand) >> bshift) as usize;
                if bused[idx] == u64::MAX { bused[idx] = batts[i]; }
                else if bused[idx] != batts[i] { ok = false; break; }
            }
            if ok { break cand; }
        };
        let boffset = attacks.len();
        attacks.extend_from_slice(&bused);
        bishop_entries[sq] = MagicEntry { mask: bmask, magic: bmagic, shift: bshift, offset: boffset };
    }

    MagicTables { rook_entries, bishop_entries, attacks }
}

static MAGICS: LazyLock<MagicTables> = LazyLock::new(build_magics);

#[inline(always)]
pub fn rook_attacks(sq: usize, occ: Bitboard) -> Bitboard {
    let m = &MAGICS.rook_entries[sq];
    let idx = ((occ.0 & m.mask).wrapping_mul(m.magic) >> m.shift) as usize;
    Bitboard(MAGICS.attacks[m.offset + idx])
}

#[inline(always)]
pub fn bishop_attacks(sq: usize, occ: Bitboard) -> Bitboard {
    let m = &MAGICS.bishop_entries[sq];
    let idx = ((occ.0 & m.mask).wrapping_mul(m.magic) >> m.shift) as usize;
    Bitboard(MAGICS.attacks[m.offset + idx])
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
