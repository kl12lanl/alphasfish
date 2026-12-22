use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;
use std::sync::Arc;

use crate::pos::{Position, BLACK, NONE, WHITE};

pub const NUM_FEATURES: usize = 768; // 12 типов фигур (0..11) * 64 клетки
pub const HIDDEN_SIZE: usize = 256;  // Для перехода на SCReLU 512 поменять на 512
pub const MAX_STACK_PLY: usize = 164;

pub const QA: i32 = 255;
pub const QB: i32 = 64;
pub const NNUE_SCALE: i32 = 400;
pub const USE_SCRELU: bool = false;

#[repr(align(64))]
pub struct NnueNet {
    pub feature_weights: Vec<i16>, // [768 * HIDDEN_SIZE]
    pub feature_bias: Vec<i16>,    // [HIDDEN_SIZE]
    pub output_weights: Vec<i16>,  // [HIDDEN_SIZE * 2]
    pub output_bias: i32,
}

impl NnueNet {
    pub fn load<P: AsRef<Path>>(path: P) -> io::Result<Arc<Self>> {
        let file = File::open(path)?;
        let mut reader = BufReader::new(file);

        let mut feature_weights = vec![0i16; NUM_FEATURES * HIDDEN_SIZE];
        let mut feature_bias = vec![0i16; HIDDEN_SIZE];
        let mut output_weights = vec![0i16; HIDDEN_SIZE * 2];

        Self::read_i16_slice(&mut reader, &mut feature_weights)?;
        Self::read_i16_slice(&mut reader, &mut feature_bias)?;
        Self::read_i16_slice(&mut reader, &mut output_weights)?;

        let mut bias_buf = [0u8; 4];
        reader.read_exact(&mut bias_buf)?;
        let output_bias = i32::from_le_bytes(bias_buf);

        Ok(Arc::new(Self {
            feature_weights,
            feature_bias,
            output_weights,
            output_bias,
        }))
    }

    fn read_i16_slice<R: Read>(reader: &mut R, dst: &mut [i16]) -> io::Result<()> {
        let mut buf = vec![0u8; dst.len() * 2];
        reader.read_exact(&mut buf)?;
        for (i, chunk) in buf.chunks_exact(2).enumerate() {
            dst[i] = i16::from_le_bytes([chunk[0], chunk[1]]);
        }
        Ok(())
    }

    #[inline]
    pub fn forward(&self, acc: &Accumulator, side: usize) -> i32 {
        let (us_acc, them_acc) = if side == WHITE {
            (&acc.white, &acc.black)
        } else {
            (&acc.black, &acc.white)
        };

        let mut sum: i32 = 0;

        if USE_SCRELU {
            for i in 0..HIDDEN_SIZE {
                let v_us = (us_acc[i] as i32).clamp(0, QA);
                let v_them = (them_acc[i] as i32).clamp(0, QA);
                sum += (v_us * v_us) * (self.output_weights[i] as i32);
                sum += (v_them * v_them) * (self.output_weights[HIDDEN_SIZE + i] as i32);
            }
            sum = (sum / QA + self.output_bias) * NNUE_SCALE / (QA * QB);
        } else {
            for i in 0..HIDDEN_SIZE {
                let v_us = (us_acc[i] as i32).clamp(0, QA);
                let v_them = (them_acc[i] as i32).clamp(0, QA);
                sum += v_us * (self.output_weights[i] as i32);
                sum += v_them * (self.output_weights[HIDDEN_SIZE + i] as i32);
            }
            sum = (sum + self.output_bias) * NNUE_SCALE / (QA * QB);
        }

        sum
    }
}

#[repr(align(64))]
#[derive(Clone, Copy)]
pub struct Accumulator {
    pub white: [i16; HIDDEN_SIZE],
    pub black: [i16; HIDDEN_SIZE],
    pub computed: bool,
}

impl Default for Accumulator {
    fn default() -> Self {
        Self {
            white: [0; HIDDEN_SIZE],
            black: [0; HIDDEN_SIZE],
            computed: false,
        }
    }
}

#[derive(Clone, Copy, Default)]
pub struct DirtyPieces {
    pub sub_w: [usize; 2],
    pub sub_b: [usize; 2],
    pub sub_count: usize,

    pub add_w: [usize; 2],
    pub add_b: [usize; 2],
    pub add_count: usize,
}

impl DirtyPieces {
    #[inline(always)]
    pub fn clear(&mut self) {
        self.sub_count = 0;
        self.add_count = 0;
    }

    #[inline(always)]
    pub fn push_sub(&mut self, feat_w: usize, feat_b: usize) {
        debug_assert!(self.sub_count < 2);
        self.sub_w[self.sub_count] = feat_w;
        self.sub_b[self.sub_count] = feat_b;
        self.sub_count += 1;
    }

    #[inline(always)]
    pub fn push_add(&mut self, feat_w: usize, feat_b: usize) {
        debug_assert!(self.add_count < 2);
        self.add_w[self.add_count] = feat_w;
        self.add_b[self.add_count] = feat_b;
        self.add_count += 1;
    }
}

#[derive(Clone)]
pub struct AccumulatorStack {
    pub stack: [Accumulator; MAX_STACK_PLY],
    pub dirty: [DirtyPieces; MAX_STACK_PLY],
    pub current_ply: usize,
}

impl Default for AccumulatorStack {
    fn default() -> Self {
        Self::new()
    }
}

impl AccumulatorStack {
    pub fn new() -> Self {
        Self {
            stack: [Accumulator::default(); MAX_STACK_PLY],
            dirty: [DirtyPieces::default(); MAX_STACK_PLY],
            current_ply: 0,
        }
    }

    /// Полный пересчёт аккумуляторов по текущему pos.board (вызывается при set_fen / новой позиции)
    pub fn refresh(&mut self, net: &NnueNet, pos: &Position) {
        self.current_ply = 0;
        let acc = &mut self.stack[0];
        acc.white.copy_from_slice(&net.feature_bias);
        acc.black.copy_from_slice(&net.feature_bias);

        for sq in 0..64 {
            let piece = pos.board[sq];
            if piece != NONE {
                let (fw, fb) = feature_indices_from_board_piece(piece as usize, sq);
                let off_w = fw * HIDDEN_SIZE;
                let off_b = fb * HIDDEN_SIZE;
                for i in 0..HIDDEN_SIZE {
                    acc.white[i] += net.feature_weights[off_w + i];
                    acc.black[i] += net.feature_weights[off_b + i];
                }
            }
        }

        acc.computed = true;
    }

    /// Лениво догоняет стек до current_ply перед оценкой
    #[inline]
    pub fn ensure_updated(&mut self, net: &NnueNet) {
        if self.stack[self.current_ply].computed {
            return;
        }

        let mut idx = self.current_ply;
        while idx > 0 && !self.stack[idx].computed {
            idx -= 1;
        }

        while idx < self.current_ply {
            let next = idx + 1;
            let dp = self.dirty[next];

            let (left, right) = self.stack.split_at_mut(next);
            let prev_acc = &left[idx];
            let curr_acc = &mut right[0];

            curr_acc.white.copy_from_slice(&prev_acc.white);
            curr_acc.black.copy_from_slice(&prev_acc.black);

            for s in 0..dp.sub_count {
                let off_w = dp.sub_w[s] * HIDDEN_SIZE;
                let off_b = dp.sub_b[s] * HIDDEN_SIZE;
                for i in 0..HIDDEN_SIZE {
                    curr_acc.white[i] -= net.feature_weights[off_w + i];
                    curr_acc.black[i] -= net.feature_weights[off_b + i];
                }
            }

            for a in 0..dp.add_count {
                let off_w = dp.add_w[a] * HIDDEN_SIZE;
                let off_b = dp.add_b[a] * HIDDEN_SIZE;
                for i in 0..HIDDEN_SIZE {
                    curr_acc.white[i] += net.feature_weights[off_w + i];
                    curr_acc.black[i] += net.feature_weights[off_b + i];
                }
            }

            curr_acc.computed = true;
            idx = next;
        }
    }
}

/// Индексы фич (0..768) из кода фигуры pos.board[sq] (0..5 белые, 6..11 чёрные)
#[inline(always)]
pub fn feature_indices_from_board_piece(piece_code: usize, sq: usize) -> (usize, usize) {
    let color = piece_code / 6; // 0 = WHITE, 1 = BLACK
    let ptype = piece_code % 6; // 0..5 (Pawn..King)
    let white_feat = (color * 6 + ptype) * 64 + sq;
    let black_feat = ((color ^ 1) * 6 + ptype) * 64 + (sq ^ 56);
    (white_feat, black_feat)
}

/// Главная функция оценки позиции
pub fn evaluate(pos: &mut Position, net: Option<&NnueNet>) -> i32 {
    let mut score = if let Some(nnue) = net {
        if !pos.acc_stack.stack[0].computed {
            pos.acc_stack.refresh(nnue, pos);
        }
        pos.acc_stack.ensure_updated(nnue);
        let acc = &pos.acc_stack.stack[pos.acc_stack.current_ply];
        nnue.forward(acc, pos.side)
    } else {
        classical_fallback_eval(pos)
    };

    score += mobility_bonus(pos);
    score = scale_endgame(pos, score);

    score.clamp(-28_000, 28_000)
}

#[inline]
fn mobility_bonus(pos: &Position) -> i32 {
    // Предполагаем стандартную нумерацию фигур: 0..5 белые (P,N,B,R,Q,K), 6..11 чёрные (p,n,b,r,q,k)
    let mut w_bishops = 0;
    let mut b_bishops = 0;
    let mut w_knights = 0;
    let mut b_knights = 0;

    for sq in 0..64 {
        match pos.board[sq] {
            1 => w_knights += 1,
            2 => w_bishops += 1,
            7 => b_knights += 1,
            8 => b_bishops += 1,
            _ => {}
        }
    }

    let mut bonus = 0;
    if w_bishops >= 2 {
        bonus += 25;
    }
    if b_bishops >= 2 {
        bonus -= 25;
    }
    bonus += (w_knights - b_knights) * 2;

    if pos.side == WHITE {
        bonus
    } else {
        -bonus
    }
}

#[inline]
fn scale_endgame(pos: &Position, score: i32) -> i32 {
    let mut w_pawns = 0;
    let mut b_pawns = 0;
    let mut w_bishop_sq = None;
    let mut b_bishop_sq = None;
    let mut w_bishops = 0;
    let mut b_bishops = 0;
    let mut heavy_or_knights = 0;

    for sq in 0..64 {
        match pos.board[sq] {
            0 => w_pawns += 1,
            6 => b_pawns += 1,
            2 => {
                w_bishops += 1;
                w_bishop_sq = Some(sq);
            }
            8 => {
                b_bishops += 1;
                b_bishop_sq = Some(sq);
            }
            1 | 3 | 4 | 7 | 9 | 10 => heavy_or_knights += 1,
            _ => {}
        }
    }

    if w_pawns == 0 && b_pawns == 0 && score.abs() < 450 {
        return score / 4;
    }

    if heavy_or_knights == 0 && w_bishops == 1 && b_bishops == 1 {
        if let (Some(ws), Some(bs)) = (w_bishop_sq, b_bishop_sq) {
            let w_light = ((ws / 8) + (ws % 8)) % 2 == 1;
            let b_light = ((bs / 8) + (bs % 8)) % 2 == 1;
            if w_light != b_light {
                return score / 2;
            }
}
}
score
}
fn classical_fallback_eval(pos: &Position) -> i32 {
const PIECE_VALUES: [i32; 6] =;
let mut diff = 0;
for sq in 0..64 {
let p = pos.board[sq];
if p != NONE {
let val = PIECE_VALUES[(p as usize) % 6];
if (p as usize) < 6 {
diff += val;
} else {
diff -= val;
}
}
}
if pos.side == WHITE {
diff
} else {
-diff
}
}
