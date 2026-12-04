use crate::types::{HIDDEN_SIZE, INPUT_SIZE, NNUE_FILE};
use std::fs::File;
use std::io::Read;

pub struct NNUEWeights {
    pub feature_weights: Vec<[i16; HIDDEN_SIZE]>,
    pub feature_bias: [i16; HIDDEN_SIZE],
    pub output_weights: [i16; HIDDEN_SIZE * 2],
    pub output_bias: i32,
}

impl NNUEWeights {
    pub fn load_or_default() -> Self {
        let mut weights = NNUEWeights {
            feature_weights: vec![[0i16; HIDDEN_SIZE]; INPUT_SIZE],
            feature_bias: [0i16; HIDDEN_SIZE],
            output_weights: [0i16; HIDDEN_SIZE * 2],
            output_bias: 0,
        };

        if let Ok(mut file) = File::open(NNUE_FILE) {
            let mut buf = Vec::new();
            if file.read_to_end(&mut buf).is_ok() {
                let expected = (INPUT_SIZE * HIDDEN_SIZE + HIDDEN_SIZE + HIDDEN_SIZE * 2) * 2 + 4;
                if buf.len() >= expected {
                    let mut offset = 0;
                    for f in 0..INPUT_SIZE {
                        for h in 0..HIDDEN_SIZE {
                            weights.feature_weights[f][h] =
                                i16::from_le_bytes([buf[offset], buf[offset + 1]]);
                            offset += 2;
                        }
                    }
                    for h in 0..HIDDEN_SIZE {
                        weights.feature_bias[h] =
                            i16::from_le_bytes([buf[offset], buf[offset + 1]]);
                        offset += 2;
                    }
                    for h in 0..(HIDDEN_SIZE * 2) {
                        weights.output_weights[h] =
                            i16::from_le_bytes([buf[offset], buf[offset + 1]]);
                        offset += 2;
                    }
                    weights.output_bias = i32::from_le_bytes([
                        buf[offset],
                        buf[offset + 1],
                        buf[offset + 2],
                        buf[offset + 3],
                    ]);
                    return weights;
                }
            }
        }

        let base_vals = [100, 320, 330, 500, 900, 0, -100, -320, -330, -500, -900, 0];
        for p in 0..12 {
            for sq in 0..64 {
                let feat = p * 64 + sq;
                let rank = 7 - (sq >> 3) as i32;
                let file_idx = (sq & 7) as i32;
                let pos_bonus = (3 - (3 - file_idx).abs()) * 4 + if p == 0 { rank * 5 } else { 0 };
                let total = base_vals[p] + if p < 6 { pos_bonus } else { -pos_bonus };
                weights.feature_weights[feat][p % HIDDEN_SIZE] = if total > 0 { 64 } else { -64 };
                weights.output_weights[p % HIDDEN_SIZE] = (total.abs() / 2) as i16;
                weights.output_weights[HIDDEN_SIZE + (p % HIDDEN_SIZE)] =
                    -(total.abs() / 2) as i16;
            }
        }
        weights
    }
}

#[derive(Clone, Copy)]
pub struct Accumulator {
    pub v: [[i16; HIDDEN_SIZE]; 2],
}

impl Accumulator {
    pub fn new() -> Self {
        Self {
            v: [[0; HIDDEN_SIZE]; 2],
        }
    }
}

#[inline(always)]
pub fn get_feature_idx(piece: u8, sq64: usize, perspective: usize) -> usize {
    let mut p_idx = (piece - 1) as usize;
    let mut sq = sq64;
    if perspective == 1 {
        p_idx = if p_idx < 6 { p_idx + 6 } else { p_idx - 6 };
        sq ^= 56;
    }
    p_idx * 64 + sq
}
