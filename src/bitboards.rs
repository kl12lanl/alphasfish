pub struct BitboardTables {
    pub knight: [u64; 64],
    pub king: [u64; 64],
    pub pawn_att_w: [u64; 64],
    pub pawn_att_b: [u64; 64],
}

impl BitboardTables {
    pub fn new() -> Self {
        let mut knight = [0u64; 64];
        let mut king = [0u64; 64];
        let mut pawn_att_w = [0u64; 64];
        let mut pawn_att_b = [0u64; 64];

        for sq in 0..64 {
            let r = (sq / 8) as i32;
            let f = (sq % 8) as i32;

            for &(dr, df) in &[(-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)] {
                let nr = r + dr;
                let nf = f + df;
                if (0..8).contains(&nr) && (0..8).contains(&nf) {
                    knight[sq] |= 1u64 << (nr * 8 + nf);
                }
            }

            for dr in -1..=1 {
                for df in -1..=1 {
                    if dr == 0 && df == 0 { continue; }
                    let nr = r + dr;
                    let nf = f + df;
                    if (0..8).contains(&nr) && (0..8).contains(&nf) {
                        king[sq] |= 1u64 << (nr * 8 + nf);
                    }
                }
            }

            // В нашей системе координат r=0 — верх (чёрные), r=7 — низ (белые)
            if r > 0 {
                if f > 0 { pawn_att_w[sq] |= 1u64 << ((r - 1) * 8 + (f - 1)); }
                if f < 7 { pawn_att_w[sq] |= 1u64 << ((r - 1) * 8 + (f + 1)); }
            }
            if r < 7 {
                if f > 0 { pawn_att_b[sq] |= 1u64 << ((r + 1) * 8 + (f - 1)); }
                if f < 7 { pawn_att_b[sq] |= 1u64 << ((r + 1) * 8 + (f + 1)); }
            }
        }

        Self { knight, king, pawn_att_w, pawn_att_b }
    }
}

#[inline(always)]
pub fn rook_attacks(sq: usize, occ: u64) -> u64 {
    let mut att = 0u64;
    let r = (sq / 8) as i32;
    let f = (sq % 8) as i32;
    for &(dr, df) in &[(-1, 0), (1, 0), (0, -1), (0, 1)] {
        let mut nr = r + dr;
        let mut nf = f + df;
        while (0..8).contains(&nr) && (0..8).contains(&nf) {
            let bit = 1u64 << (nr * 8 + nf);
            att |= bit;
            if (occ & bit) != 0 { break; }
            nr += dr;
            nf += df;
        }
    }
    att
}

#[inline(always)]
pub fn bishop_attacks(sq: usize, occ: u64) -> u64 {
    let mut att = 0u64;
    let r = (sq / 8) as i32;
    let f = (sq % 8) as i32;
    for &(dr, df) in &[(-1, -1), (-1, 1), (1, -1), (1, 1)] {
        let mut nr = r + dr;
        let mut nf = f + df;
        while (0..8).contains(&nr) && (0..8).contains(&nf) {
            let bit = 1u64 << (nr * 8 + nf);
            att |= bit;
            if (occ & bit) != 0 { break; }
            nr += dr;
            nf += df;
        }
    }
    att
}
