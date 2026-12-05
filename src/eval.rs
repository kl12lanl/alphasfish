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

const PASSED_BONUS: [i32; 8] =;

impl Engine {
    #[inline(always)]
    pub fn evaluate_hybrid(&self) -> i32 {
        let mut mg_score = 0;
        let mut eg_score = 0;
        let mut phase = 0;
        let mut w_bishops = 0;
        let mut b_bishops = 0;
        let mut w_mat = 0;
        let mut b_mat = 0;

        let mut w_pawns_file = [0i32; 8];
        let mut b_pawns_file = [0i32; 8];
        let mut w_min_rank = [8usize; 8];
        let mut b_max_rank = [0usize; 8];

        for r in 0..8 {
            let r16 = r << 4;
            let r8 = r << 3;
            for f in 0..8 {
                let p = self.board[r16 | f];
                if p == 0 { continue; }
                let sq_w = r8 | f;
                let sq_b = sq_w ^ 56;

                match p {
                    1 => {
                        mg_score += 100 + PAWN_PST[sq_w];
                        eg_score += 115 + PAWN_PST[sq_w];
                        w_pawns_file[f] += 1;
                        if r < w_min_rank[f] { w_min_rank[f] = r; }
                    }
                    2 => { mg_score += 320 + KNIGHT_PST[sq_w]; eg_score += 310 + KNIGHT_PST[sq_w]; phase += 1; w_mat += 320; }
                    3 => { mg_score += 330 + BISHOP_PST[sq_w]; eg_score += 335 + BISHOP_PST[sq_w]; phase += 1; w_bishops += 1; w_mat += 330; }
                    4 => { mg_score += 500 + ROOK_PST[sq_w]; eg_score += 525 + ROOK_PST[sq_w]; phase += 2; w_mat += 500; }
                    5 => { mg_score += 900 + QUEEN_PST[sq_w]; eg_score += 930 + QUEEN_PST[sq_w]; phase += 4; w_mat += 900; }
                    6 => { mg_score += KING_MG_PST[sq_w]; eg_score += KING_EG_PST[sq_w]; }
                    7 => {
                        mg_score -= 100 + PAWN_PST[sq_b];
                        eg_score -= 115 + PAWN_PST[sq_b];
                        b_pawns_file[f] += 1;
                        if r > b_max_rank[f] { b_max_rank[f] = r; }
                    }
                    8 => { mg_score -= 320 + KNIGHT_PST[sq_b]; eg_score -= 310 + KNIGHT_PST[sq_b]; phase += 1; b_mat += 320; }
                    9 => { mg_score -= 330 + BISHOP_PST[sq_b]; eg_score -= 335 + BISHOP_PST[sq_b]; phase += 1; b_bishops += 1; b_mat += 330; }
                    10 => { mg_score -= 500 + ROOK_PST[sq_b]; eg_score -= 525 + ROOK_PST[sq_b]; phase += 2; b_mat += 500; }
                    11 => { mg_score -= 900 + QUEEN_PST[sq_b]; eg_score -= 930 + QUEEN_PST[sq_b]; phase += 4; b_mat += 900; }
                    12 => { mg_score -= KING_MG_PST[sq_b]; eg_score -= KING_EG_PST[sq_b]; }
                    _ => {}
                }
            }
        }

        if w_bishops >= 2 { mg_score += 35; eg_score += 50; }
        if b_bishops >= 2 { mg_score -= 35; eg_score -= 50; }

        // Пешечная структура: сдвоенные и изолированные пешки
        for f in 0..8 {
            if w_pawns_file[f] > 1 {
                let pen = (w_pawns_file[f] - 1) * 14;
                mg_score -= pen; eg_score -= pen + 6;
            }
            if b_pawns_file[f] > 1 {
                let pen = (b_pawns_file[f] - 1) * 14;
                mg_score += pen; eg_score += pen + 6;
            }
            let w_iso = (f == 0 || w_pawns_file[f - 1] == 0) && (f == 7 || w_pawns_file[f + 1] == 0);
            let b_iso = (f == 0 || b_pawns_file[f - 1] == 0) && (f == 7 || b_pawns_file[f + 1] == 0);
            if w_pawns_file[f] > 0 && w_iso { mg_score -= 12; eg_score -= 15; }
            if b_pawns_file[f] > 0 && b_iso { mg_score += 12; eg_score += 15; }
        }

        // Проходные пешки и открытые линии для ладей
        for r in 0..8 {
            let r16 = r << 4;
            for f in 0..8 {
                let p = self.board[r16 | f];
                if p == 1 {
                    let mut passed = true;
                    for df in -1i32..=1 {
                        let nf = f as i32 + df;
                        if nf >= 0 && nf < 8 {
                            if b_max_rank[nf as usize] > 0 && b_max_rank[nf as usize] < r {
                                passed = false;
                                break;
                            }
                        }
                    }
                    if passed {
                        mg_score += PASSED_BONUS[r] / 2;
                        eg_score += PASSED_BONUS[r];
                    }
                } else if p == 7 {
                    let mut passed = true;
                    for df in -1i32..=1 {
                        let nf = f as i32 + df;
                        if nf >= 0 && nf < 8 {
                            if w_min_rank[nf as usize] < 8 && w_min_rank[nf as usize] > r {
                                passed = false;
                                break;
                            }
                        }
                    }
                    if passed {
                        mg_score -= PASSED_BONUS[7 - r] / 2;
                        eg_score -= PASSED_BONUS[7 - r];
                    }
                } else if p == 4 {
                    if w_pawns_file[f] == 0 {
                        let bonus = if b_pawns_file[f] == 0 { 22 } else { 12 };
                        mg_score += bonus; eg_score += bonus;
                    }
                } else if p == 10 {
                    if b_pawns_file[f] == 0 {
                        let bonus = if w_pawns_file[f] == 0 { 22 } else { 12 };
                        mg_score -= bonus; eg_score -= bonus;
                    }
                }
            }
        }

        // Оттеснение одинокого короля в эндшпиле (матование без вечного пата)
        let wk_r = (self.wk_sq >> 4) as i32;
        let wk_f = (self.wk_sq & 7) as i32;
        let bk_r = (self.bk_sq >> 4) as i32;
        let bk_f = (self.bk_sq & 7) as i32;
        let king_dist = (wk_r - bk_r).abs() + (wk_f - bk_f).abs();

        if b_mat == 0 && w_mat >= 500 {
            let edge = (3 - bk_r).abs().max((3 - bk_f).abs());
            eg_score += edge * 25 + (14 - king_dist) * 12;
        } else if w_mat == 0 && b_mat >= 500 {
            let edge = (3 - wk_r).abs().max((3 - wk_f).abs());
            eg_score -= edge * 25 + (14 - king_dist) * 12;
        }

        let p_clamped = phase.min(24);
        let hce_white = (mg_score * p_clamped + eg_score * (24 - p_clamped)) / 24;
        let hce_stm = if self.side == 0 { hce_white } else { -hce_white };

        // Пока NNUE не прошла дистилляцию Stockfish, даём HCE решающий вес (95% HCE + 5% NNUE)
        let nnue_stm = self.evaluate_nnue().clamp(-300, 300);
        (hce_stm * 19 + nnue_stm) / 20
    }
}
