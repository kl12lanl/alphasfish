use crate::bb::{bishop_attacks, queen_attacks, rook_attacks, TABLES};
use crate::pos::{Position, BLACK, WHITE};
use std::fs::File;
use std::io::Read;

pub const INPUT_SIZE: usize = 768;
pub const HIDDEN_SIZE: usize = 256;
const QA: i32 = 127;
const QB: i32 = 64;
const SCALE: i32 = 400;

pub struct NnueNet {
    pub feature_weights: Vec<[i16; HIDDEN_SIZE]>,
    pub feature_bias: [i16; HIDDEN_SIZE],
    pub output_weights: [i16; HIDDEN_SIZE * 2],
    pub output_bias: i32,
}

impl NnueNet {
    pub fn load(primary_path: &str) -> Self {
        let mut net = Self {
            feature_weights: vec![[0i16; HIDDEN_SIZE]; INPUT_SIZE],
            feature_bias: [0i16; HIDDEN_SIZE],
            output_weights: [0i16; HIDDEN_SIZE * 2],
            output_bias: 0,
        };

        let expected = (INPUT_SIZE * HIDDEN_SIZE + HIDDEN_SIZE + HIDDEN_SIZE * 2) * 2 + 4;
        let candidates = ["noksiy.nnue", primary_path, "custom_net.nnue"];

        for path in candidates {
            if let Ok(mut file) = File::open(path) {
                let mut buf = Vec::new();
                if file.read_to_end(&mut buf).is_ok() && buf.len() >= expected {
                    let mut offset = 0usize;
                    for f in 0..INPUT_SIZE {
                        for h in 0..HIDDEN_SIZE {
                            net.feature_weights[f][h] =
                                i16::from_le_bytes([buf[offset], buf[offset + 1]]);
                            offset += 2;
                        }
                    }
                    for h in 0..HIDDEN_SIZE {
                        net.feature_bias[h] =
                            i16::from_le_bytes([buf[offset], buf[offset + 1]]);
                        offset += 2;
                    }
                    for h in 0..(HIDDEN_SIZE * 2) {
                        net.output_weights[h] =
                            i16::from_le_bytes([buf[offset], buf[offset + 1]]);
                        offset += 2;
                    }
                    net.output_bias = i32::from_le_bytes([
                        buf[offset],
                        buf[offset + 1],
                        buf[offset + 2],
                        buf[offset + 3],
                    ]);
                    return net;
                }
            }
        }

        // Резервная инициализация HCE, если файлы весов не найдены
        let base_vals = [100, 320, 330, 500, 900, 0, -100, -320, -330, -500, -900, 0];
        for p in 0..12 {
            for sq in 0..64 {
                let feat = p * 64 + sq;
                let rank = (sq >> 3) as i32;
                let file_idx = (sq & 7) as i32;
                let center_bonus = 3 - (3 - file_idx).abs();
                let pos_bonus = center_bonus * 4 + if p == 0 { rank * 5 } else { 0 };
                let total = base_vals[p] + if p < 6 { pos_bonus } else { -pos_bonus };
                let neuron = p % HIDDEN_SIZE;
                net.feature_weights[feat][neuron] = if total > 0 { 64 } else { -64 };
                net.output_weights[neuron] = (total.abs() / 2) as i16;
                net.output_weights[HIDDEN_SIZE + neuron] = -(total.abs() / 2) as i16;
            }
        }
        net
    }
}

#[inline(always)]
fn eval_nnue_raw(pos: &Position, net: &NnueNet) -> i32 {
    let mut acc_w = net.feature_bias;
    let mut acc_b = net.feature_bias;

    for p in 0..12usize {
        let mut bb = pos.pieces[p];
        let opp_p = if p < 6 { p + 6 } else { p - 6 };
        while !bb.is_empty() {
            let sq = bb.pop_lsb() as usize;
            let fw_idx = p * 64 + (sq ^ 56);
            let fb_idx = opp_p * 64 + sq;

            let fw = &net.feature_weights[fw_idx];
            let fb = &net.feature_weights[fb_idx];

            let mut i = 0;
            while i < HIDDEN_SIZE {
                acc_w[i] = acc_w[i].saturating_add(fw[i]);
                acc_w[i + 1] = acc_w[i + 1].saturating_add(fw[i + 1]);
                acc_w[i + 2] = acc_w[i + 2].saturating_add(fw[i + 2]);
                acc_w[i + 3] = acc_w[i + 3].saturating_add(fw[i + 3]);

                acc_b[i] = acc_b[i].saturating_add(fb[i]);
                acc_b[i + 1] = acc_b[i + 1].saturating_add(fb[i + 1]);
                acc_b[i + 2] = acc_b[i + 2].saturating_add(fb[i + 2]);
                acc_b[i + 3] = acc_b[i + 3].saturating_add(fb[i + 3]);
                i += 4;
            }
        }
    }

    let (us_acc, them_acc) = if pos.side == WHITE {
        (&acc_w, &acc_b)
    } else {
        (&acc_b, &acc_w)
    };

    let mut sum: i32 = net.output_bias;
    for i in 0..HIDDEN_SIZE {
        let a = (us_acc[i] as i32).clamp(0, QA);
        sum += a * (net.output_weights[i] as i32);
    }
    for i in 0..HIDDEN_SIZE {
        let b = (them_acc[i] as i32).clamp(0, QA);
        sum += b * (net.output_weights[HIDDEN_SIZE + i] as i32);
    }

    (sum * SCALE) / (QA * QB)
}

#[inline(always)]
fn mobility_and_safety(pos: &Position) -> i32 {
    let occ = pos.occ[2];
    let w_occ = pos.occ[WHITE];
    let b_occ = pos.occ[BLACK];

    let mut score_w = 0i32;
    let mut score_b = 0i32;

    let mut wb = pos.pieces[2];
    while !wb.is_empty() {
        let sq = wb.pop_lsb() as usize;
        score_w += ((bishop_attacks(sq, occ).0 & !w_occ.0).count_ones() as i32) * 3;
    }
    let mut wr = pos.pieces[3];
    while !wr.is_empty() {
        let sq = wr.pop_lsb() as usize;
        score_w += ((rook_attacks(sq, occ).0 & !w_occ.0).count_ones() as i32) * 2;
    }
    let mut wq = pos.pieces[4];
    while !wq.is_empty() {
        let sq = wq.pop_lsb() as usize;
        score_w += (queen_attacks(sq, occ).0 & !w_occ.0).count_ones() as i32;
    }

    let mut bb = pos.pieces[8];
    while !bb.is_empty() {
        let sq = bb.pop_lsb() as usize;
        score_b += ((bishop_attacks(sq, occ).0 & !b_occ.0).count_ones() as i32) * 3;
    }
    let mut br = pos.pieces[9];
    while !br.is_empty() {
        let sq = br.pop_lsb() as usize;
        score_b += ((rook_attacks(sq, occ).0 & !b_occ.0).count_ones() as i32) * 2;
    }
    let mut bq = pos.pieces[10];
    while !bq.is_empty() {
        let sq = bq.pop_lsb() as usize;
        score_b += (queen_attacks(sq, occ).0 & !b_occ.0).count_ones() as i32;
    }

    let _ = TABLES.get();
    let diff = score_w - score_b;
    if pos.side == WHITE { diff } else { -diff }
}

#[inline(always)]
pub fn evaluate(pos: &Position, net: &NnueNet) -> i32 {
    let nnue_cp = eval_nnue_raw(pos, net);
    let mob_cp = mobility_and_safety(pos);

    let non_pawn_mat = (pos.pieces[1].0 | pos.pieces[7].0).count_ones() as i32 * 3
        + (pos.pieces[2].0 | pos.pieces[8].0).count_ones() as i32 * 3
        + (pos.pieces[3].0 | pos.pieces[9].0).count_ones() as i32 * 5
        + (pos.pieces[4].0 | pos.pieces[10].0).count_ones() as i32 * 9;

    let mut total = nnue_cp + (mob_cp / 2) + 12;

    // Эндшпильное масштабирование при малом количестве фигур
    if non_pawn_mat <= 10 {
        total = (total * (22 + non_pawn_mat)) / 32;
    }

    total.clamp(-25000, 25000)
}
