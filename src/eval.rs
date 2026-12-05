use crate::board::Engine;
use crate::types::*;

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
     5, 10, 10, 10, 10, 10, 10,  5,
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
    20, 30, 10,  0,  0, 10, 30, 20,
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
    pub fn evaluate_hybrid(&self) -> i32 {
        let mut mg_score = 0;
        let mut eg_score = 0;
        let mut phase = 0;
        let mut w_bishops = 0;
        let mut b_bishops = 0;

        for r in 0..8 {
            let r16 = r << 4;
            let r8 = r << 3;
            for f in 0..8 {
                let p = self.board[r16 | f];
                if p == 0 { continue; }
                let sq_w = r8 | f;
                let sq_b = sq_w ^ 56;

                match p {
                    1 => { mg_score += 100 + PAWN_PST[sq_w]; eg_score += 115 + PAWN_PST[sq_w]; }
                    2 => { mg_score += 320 + KNIGHT_PST[sq_w]; eg_score += 310 + KNIGHT_PST[sq_w]; phase += 1; }
                    3 => { mg_score += 330 + BISHOP_PST[sq_w]; eg_score += 335 + BISHOP_PST[sq_w]; phase += 1; w_bishops += 1; }
                    4 => { mg_score += 500 + ROOK_PST[sq_w]; eg_score += 520 + ROOK_PST[sq_w]; phase += 2; }
                    5 => { mg_score += 900 + QUEEN_PST[sq_w]; eg_score += 920 + QUEEN_PST[sq_w]; phase += 4; }
                    6 => { mg_score += KING_MG_PST[sq_w]; eg_score += KING_EG_PST[sq_w]; }
                    7 => { mg_score -= 100 + PAWN_PST[sq_b]; eg_score -= 115 + PAWN_PST[sq_b]; }
                    8 => { mg_score -= 320 + KNIGHT_PST[sq_b]; eg_score -= 310 + KNIGHT_PST[sq_b]; phase += 1; }
                    9 => { mg_score -= 330 + BISHOP_PST[sq_b]; eg_score -= 335 + BISHOP_PST[sq_b]; phase += 1; b_bishops += 1; }
                    10 => { mg_score -= 500 + ROOK_PST[sq_b]; eg_score -= 520 + ROOK_PST[sq_b]; phase += 2; }
                    11 => { mg_score -= 900 + QUEEN_PST[sq_b]; eg_score -= 920 + QUEEN_PST[sq_b]; phase += 4; }
                    12 => { mg_score -= KING_MG_PST[sq_b]; eg_score -= KING_EG_PST[sq_b]; }
                    _ => {}
                }
            }
        }

        if w_bishops >= 2 { mg_score += 30; eg_score += 45; }
        if b_bishops >= 2 { mg_score -= 30; eg_score -= 45; }

        let p_clamped = phase.min(24);
        let hce_white = (mg_score * p_clamped + eg_score * (24 - p_clamped)) / 24;
        let hce_stm = if self.side == 0 { hce_white } else { -hce_white };

        // Смешиваем строгую HCE-оценку (80%) и нейросеть NNUE (20%)
        let nnue_stm = self.evaluate_nnue().clamp(-600, 600);
        (hce_stm * 4 + nnue_stm) / 5
    }
}
