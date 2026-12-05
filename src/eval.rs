use crate::board::Engine;

const PAWN_PST: [i32; 64] = [
     0,  0,  0,  0,  0,  0,  0,  0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
     5,  5, 10, 25, 25, 10,  5,  5,
     0,  0,  0, 20, 20,  0,  0,  0,
     5, -5,-10,  0,  0,-10, -5,  5,
     5, 10, 10,-20,-20, 10, 10,  5,
     0,  0,  0,  0,  0,  0,  0,  0,
];

const KNIGHT_PST: [i32; 64] = [
   -50,-40,-30,-30,-30,-30,-40,-50,
   -40,-20,  0,  0,  0,  0,-20,-40,
   -30,  0, 10, 15, 15, 10,  0,-30,
   -30,  5, 15, 20, 20, 15,  5,-30,
   -30,  0, 15, 20, 20, 15,  0,-30,
   -30,  5, 10, 15, 15, 10,  5,-30,
   -40,-20,  0,  5,  5,  0,-20,-40,
   -50,-40,-30,-30,-30,-30,-40,-50,
];

const BISHOP_PST: [i32; 64] = [
   -20,-10,-10,-10,-10,-10,-10,-20,
   -10,  0,  0,  0,  0,  0,  0,-10,
   -10,  0,  5, 10, 10,  5,  0,-10,
   -10,  5,  5, 10, 10,  5,  5,-10,
   -10,  0, 10, 10, 10, 10,  0,-10,
   -10, 10, 10, 10, 10, 10, 10,-10,
   -10,  5,  0,  0,  0,  0,  5,-10,
   -20,-10,-10,-10,-10,-10,-10,-20,
];

const ROOK_PST: [i32; 64] = [
     0,  0,  0,  0,  0,  0,  0,  0,
     5, 15, 15, 15, 15, 15, 15,  5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
     0,  0,  0,  5,  5,  0,  0,  0,
];

const QUEEN_PST: [i32; 64] = [
   -20,-10,-10, -5, -5,-10,-10,-20,
   -10,  0,  0,  0,  0,  0,  0,-10,
   -10,  0,  5,  5,  5,  5,  0,-10,
    -5,  0,  5,  5,  5,  5,  0, -5,
     0,  0,  5,  5,  5,  5,  0, -5,
   -10,  5,  5,  5,  5,  5,  0,-10,
   -10,  0,  5,  0,  0,  0,  0,-10,
   -20,-10,-10, -5, -5,-10,-10,-20,
];

const KING_MG_PST: [i32; 64] = [
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -20,-30,-30,-40,-40,-30,-30,-20,
   -10,-20,-20,-20,-20,-20,-20,-10,
    20, 20,  0,  0,  0,  0, 20, 20,
    20, 35, 10,  0,  0, 10, 35, 20,
];

const KING_EG_PST: [i32; 64] = [
   -50,-40,-30,-20,-20,-30,-40,-50,
   -30,-20,-10,  0,  0,-10,-20,-30,
   -30,-10, 20, 30, 30, 20,-10,-30,
   -30,-10, 30, 40, 40, 30,-10,-30,
   -30,-10, 30, 40, 40, 30,-10,-30,
   -30,-10, 20, 30, 30, 20,-10,-30,
   -30,-30,  0,  0,  0,  0,-30,-30,
   -50,-30,-30,-30,-30,-30,-30,-50,
];

impl Engine {
    #[inline(always)]
    fn count_mobility(&self, sq: usize, dirs: &[i32]) -> i32 {
        let mut cnt = 0;
        let sq_i = sq as i32;
        for &d in dirs {
            let mut to = sq_i + d;
            while (to & 0x88) == 0 {
                cnt += 1;
                if self.board[to as usize] != 0 { break; }
                to += d;
            }
        }
        cnt
    }

    #[inline(always)]
    pub fn evaluate_hybrid(&self) -> i32 {
        let mut mg = 0;
        let mut eg = 0;
        let mut phase = 0;
        let mut wb = 0;
        let mut bb = 0;
        let mut wm = 0;
        let mut bm = 0;
        let mut wp = [0i32; 8];
        let mut bp = [0i32; 8];
        let mut wmin = [8usize; 8];
        let mut bmax = [0usize; 8];

        for r in 0..8 {
            let r16 = r << 4;
            let r8 = r << 3;
            for f in 0..8 {
                let sq = r16 | f;
                let p = self.board[sq];
                if p == 0 { continue; }
                let sw = r8 | f;
                let sb = sw ^ 56;
                match p {
                    1 => { mg += 100 + PAWN_PST[sw]; eg += 115 + PAWN_PST[sw]; wp[f] += 1; if r < wmin[f] { wmin[f] = r; } }
                    2 => { mg += 320 + KNIGHT_PST[sw]; eg += 310 + KNIGHT_PST[sw]; phase += 1; wm += 320; }
                    3 => {
                        let mob = (self.count_mobility(sq, &[-17, -15, 15, 17]) - 6) * 4;
                        mg += 330 + BISHOP_PST[sw] + mob; eg += 335 + BISHOP_PST[sw] + mob;
                        phase += 1; wb += 1; wm += 330;
                    }
                    4 => {
                        let mob = (self.count_mobility(sq, &[-16, 16, -1, 1]) - 7) * 3;
                        mg += 500 + ROOK_PST[sw] + mob; eg += 525 + ROOK_PST[sw] + mob;
                        phase += 2; wm += 500;
                    }
                    5 => { mg += 900 + QUEEN_PST[sw]; eg += 930 + QUEEN_PST[sw]; phase += 4; wm += 900; }
                    6 => { mg += KING_MG_PST[sw]; eg += KING_EG_PST[sw]; }
                    7 => { mg -= 100 + PAWN_PST[sb]; eg -= 115 + PAWN_PST[sb]; bp[f] += 1; if r > bmax[f] { bmax[f] = r; } }
                    8 => { mg -= 320 + KNIGHT_PST[sb]; eg -= 310 + KNIGHT_PST[sb]; phase += 1; bm += 320; }
                    9 => {
                        let mob = (self.count_mobility(sq, &[-17, -15, 15, 17]) - 6) * 4;
                        mg -= 330 + BISHOP_PST[sb] + mob; eg -= 335 + BISHOP_PST[sb] + mob;
                        phase += 1; bb += 1; bm += 330;
                    }
                    10 => {
                        let mob = (self.count_mobility(sq, &[-16, 16, -1, 1]) - 7) * 3;
                        mg -= 500 + ROOK_PST[sb] + mob; eg -= 525 + ROOK_PST[sb] + mob;
                        phase += 2; bm += 500;
                    }
                    11 => { mg -= 900 + QUEEN_PST[sb]; eg -= 930 + QUEEN_PST[sb]; phase += 4; bm += 900; }
                    12 => { mg -= KING_MG_PST[sb]; eg -= KING_EG_PST[sb]; }
                    _ => {}
                }
            }
        }

        if wb >= 2 { mg += 35; eg += 50; }
        if bb >= 2 { mg -= 35; eg -= 50; }

        for f in 0..8 {
            if wp[f] > 1 { let pen = (wp[f] - 1) * 14; mg -= pen; eg -= pen + 6; }
            if bp[f] > 1 { let pen = (bp[f] - 1) * 14; mg += pen; eg += pen + 6; }
            if wp[f] > 0 && (f == 0 || wp[f - 1] == 0) && (f == 7 || wp[f + 1] == 0) { mg -= 12; eg -= 15; }
            if bp[f] > 0 && (f == 0 || bp[f - 1] == 0) && (f == 7 || bp[f + 1] == 0) { mg += 12; eg += 15; }
        }

        for r in 0..8 {
            let r16 = r << 4;
            for f in 0..8 {
                let p = self.board[r16 | f];
                if p == 1 {
                    let mut ok = true;
                    for df in -1i32..=1 {
                        let nf = f as i32 + df;
                        if nf >= 0 && nf < 8 && bmax[nf as usize] > 0 && bmax[nf as usize] < r { ok = false; break; }
                    }
                    if ok { let pb = (7 - r as i32) * 18; mg += pb / 2; eg += pb; }
                } else if p == 7 {
                    let mut ok = true;
                    for df in -1i32..=1 {
                        let nf = f as i32 + df;
                        if nf >= 0 && nf < 8 && wmin[nf as usize] < 8 && wmin[nf as usize] > r { ok = false; break; }
                    }
                    if ok { let pb = (r as i32) * 18; mg -= pb / 2; eg -= pb; }
                } else if p == 4 && wp[f] == 0 {
                    let b = if bp[f] == 0 { 22 } else { 12 }; mg += b; eg += b;
                } else if p == 10 && bp[f] == 0 {
                    let b = if wp[f] == 0 { 22 } else { 12 }; mg -= b; eg -= b;
                }
            }
        }

        let wkr = (self.wk_sq >> 4) as i32; let wkf = (self.wk_sq & 7) as i32;
        let bkr = (self.bk_sq >> 4) as i32; let bkf = (self.bk_sq & 7) as i32;
        let kd = (wkr - bkr).abs() + (wkf - bkf).abs();
        if bm == 0 && wm >= 500 { eg += (3 - bkr).abs().max((3 - bkf).abs()) * 25 + (14 - kd) * 12; }
        else if wm == 0 && bm >= 500 { eg -= (3 - wkr).abs().max((3 - wkf).abs()) * 25 + (14 - kd) * 12; }

        let pc = phase.min(24);
        let hce = (mg * pc + eg * (24 - pc)) / 24;
        let stm = if self.side == 0 { hce } else { -hce };

        if pc <= 6 {
            stm
        } else {
            let nnue = self.evaluate_nnue().clamp(-350, 350);
            (stm * 4 + nnue) / 5
        }
    }
}
