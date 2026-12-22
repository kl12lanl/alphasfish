use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;
use std::sync::Arc;

// Подстройте импорты под ваши модули в src/pos.rs и src/bitboards.rs
use crate::pos::{Color, Piece, Position};

pub const NUM_FEATURES: usize = 768; // 12 типов фигур (6 белых + 6 чёрных) * 64 клетки
pub const HIDDEN_SIZE: usize = 256;  // Для перехода на SCReLU 512 достаточно поменять на 512
pub const MAX_STACK_PLY: usize = 164;

/// Константы квантования NNUE (стандарт для сетей формата Bullet / Marlinflow / Noksiy)
pub const QA: i32 = 255;
pub const QB: i32 = 64;
pub const NNUE_SCALE: i32 = 400;

/// Переключатель функции активации (false = CReLU, true = SCReLU)
pub const USE_SCRELU: bool = false;

/// Веса нейросети (хранятся в Arc<NnueNet>, разделяются между всеми потоками Lazy SMP без блокировок)
#[repr(align(64))]
pub struct NnueNet {
    pub feature_weights: Vec<i16>, // [768 * HIDDEN_SIZE]
    pub feature_bias: Vec<i16>,    // [HIDDEN_SIZE]
    pub output_weights: Vec<i16>,  // [HIDDEN_SIZE * 2] (сначала перспектива ходящего, затем соперника)
    pub output_bias: i32,
}

impl NnueNet {
    /// Загружает сеть из бинарного файла формата little-endian (i16 / i32)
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

    /// Прямой проход от готовых аккумуляторов до оценки в сантипешках (с точки зрения ходящей стороны)
    #[inline]
    pub fn forward(&self, acc: &Accumulator, stm: Color) -> i32 {
        let (us_acc, them_acc) = match stm {
            Color::White => (&acc.white, &acc.black),
            Color::Black => (&acc.black, &acc.white),
        };

        let mut sum: i32 = 0;

        if USE_SCRELU {
            // SCReLU: clamp(x, 0, QA)^2
            for i in 0..HIDDEN_SIZE {
                let v_us = (us_acc[i] as i32).clamp(0, QA);
                let v_them = (them_acc[i] as i32).clamp(0, QA);
                sum += (v_us * v_us) * (self.output_weights[i] as i32);
                sum += (v_them * v_them) * (self.output_weights[HIDDEN_SIZE + i] as i32);
            }
            // Делим на QA из-за возведения в квадрат
            sum = (sum / QA + self.output_bias) * NNUE_SCALE / (QA * QB);
        } else {
            // Классический CReLU: clamp(x, 0, QA)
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

/// Один слой аккумулятора на конкретной глубине ply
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

/// Изменения фич за один полуход (максимум 2 снятия и 2 добавления — при рокировке)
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

/// Инкрементальный стек аккумуляторов (хранится локально в каждом потоке поиска)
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

    /// Полный пересчёт корневой позиции (вызывается после set_fen)
    pub fn refresh(&mut self, net: &NnueNet, pos: &Position) {
        self.current_ply = 0;
        let acc = &mut self.stack[0];
        acc.white.copy_from_slice(&net.feature_bias);
        acc.black.copy_from_slice(&net.feature_bias);

        for color_idx in 0..2 {
            let color = if color_idx == 0 { Color::White } else { Color::Black };
            for piece_idx in 0..6 {
                let piece = Piece::from_index(piece_idx);
                let mut bb = pos.pieces_bb(color, piece);
                while bb != 0 {
                    let sq = bb.trailing_zeros() as usize;
                    bb &= bb - 1;

                    let (fw, fb) = feature_indices(color_idx, piece_idx, sq);
                    let off_w = fw * HIDDEN_SIZE;
                    let off_b = fb * HIDDEN_SIZE;

                    for i in 0..HIDDEN_SIZE {
                        acc.white[i] += net.feature_weights[off_w + i];
                        acc.black[i] += net.feature_weights[off_b + i];
                    }
                }
            }
        }

        acc.computed = true;
    }

    /// Лениво догоняет стек до current_ply прямо перед оценкой листа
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

/// Вычисляет индексы фич (0..768) для перспективы белых и чёрных
/// color_idx: 0 = White, 1 = Black; piece_idx: 0..6 (Pawn=0 .. King=5); sq: 0..64
#[inline(always)]
pub fn feature_indices(color_idx: usize, piece_idx: usize, sq: usize) -> (usize, usize) {
    let white_feat = (color_idx * 6 + piece_idx) * 64 + sq;
    let black_feat = ((color_idx ^ 1) * 6 + piece_idx) * 64 + (sq ^ 56);
    (white_feat, black_feat)
}

/// Главная функция оценки позиции (вызывается из search.rs и qsearch)
pub fn evaluate(pos: &mut Position, net: Option<&NnueNet>) -> i32 {
    let mut score = if let Some(nnue) = net {
        // Если стек ещё не инициализирован (например, первый вызов после set_fen), делаем полный refresh
        if !pos.acc_stack.stack[0].computed {
            pos.acc_stack.refresh(nnue, pos);
        }
        pos.acc_stack.ensure_updated(nnue);
        let acc = &pos.acc_stack.stack[pos.acc_stack.current_ply];
        nnue.forward(acc, pos.side_to_move)
    } else {
        // Фоллбэк: базовая материально-позиционная оценка (на случай отсутствия .nnue файла)
        classical_fallback_eval(pos)
    };

    // Лёгкая гибридная поправка: мобильность и эндшпильное масштабирование
    score += mobility_bonus(pos);
    score = scale_endgame(pos, score);

    // Защита от пересечения с оценками мата и таблиц Syzygy
    score.clamp(-28_000, 28_000)
}

/// Небольшая поправка на мобильность фигур (усиливает тактическую активность в миттельшпиле)
#[inline]
fn mobility_bonus(pos: &Position) -> i32 {
let w_knights = pos.pieces_bb(Color::White, Piece::Knight).count_ones() as i32;
let b_knights = pos.pieces_bb(Color::Black, Piece::Knight).count_ones() as i32;
let w_bishops = pos.pieces_bb(Color::White, Piece::Bishop).count_ones() as i32;
let b_bishops = pos.pieces_bb(Color::Black, Piece::Bishop).count_ones() as i32;
// Бонус за пару слонов (+25 cp)
let mut bonus = 0;
if w_bishops >= 2 {
bonus += 25;
}
if b_bishops >= 2 {
bonus -= 25;
}
// Небольшой динамический фактор активности
bonus += (w_knights - b_knights) * 2;
if pos.side_to_move == Color::White {
bonus
} else {
-bonus
}
}
/// Эндшпильное масштабирование (гасит завышенные оценки в ничейных разноцветных слонах и безпешечных эндшпилях)
#[inline]
fn scale_endgame(pos: &Position, score: i32) -> i32 {
let w_pawns = pos.pieces_bb(Color::White, Piece::Pawn).count_ones();
let b_pawns = pos.pieces_bb(Color::Black, Piece::Pawn).count_ones();
// Если нет пешек и перевес меньше ладьи — позиция сильно тяготеет к ничьей
if w_pawns == 0 && b_pawns == 0 && score.abs() < 450 {
return score / 4;
}
// Проверка на разнопольных слонов в чистом слоновом эндшпиле
let w_bishops = pos.pieces_bb(Color::White, Piece::Bishop);
let b_bishops = pos.pieces_bb(Color::Black, Piece::Bishop);
let other_pieces = pos.pieces_bb(Color::White, Piece::Knight)
| pos.pieces_bb(Color::Black, Piece::Knight)
| pos.pieces_bb(Color::White, Piece::Rook)
| pos.pieces_bb(Color::Black, Piece::Rook)
| pos.pieces_bb(Color::White, Piece::Queen)
| pos.pieces_bb(Color::Black, Piece::Queen);
if other_pieces == 0 && w_bishops.count_ones() == 1 && b_bishops.count_ones() == 1 {
const LIGHT_SQUARES: u64 = 0x55AA_55AA_55AA_55AA;
let w_on_light = (w_bishops & LIGHT_SQUARES) != 0;
let b_on_light = (b_bishops & LIGHT_SQUARES) != 0;
if w_on_light != b_on_light {
return score / 2;
}
}
// Плавное затухание по правилу 50 ходов (halfmove_clock)
let rule50 = pos.halfmove_clock as i32;
if rule50 > 20 {
return score * (120 - rule50).max(20) / 100;
}
score
}
/// Фоллбэк-оценка, если файл noksiy.nnue не загружен
fn classical_fallback_eval(pos: &Position) -> i32 {
const PIECE_VALUES: [i32; 6] =;
let mut white_mat = 0;
let mut black_mat = 0;
for piece_idx in 0..5 {
let piece = Piece::from_index(piece_idx);
white_mat += pos.pieces_bb(Color::White, piece).count_ones() as i32 * PIECE_VALUES[piece_idx];
black_mat += pos.pieces_bb(Color::Black, piece).count_ones() as i32 * PIECE_VALUES[piece_idx];
}
let diff = white_mat - black_mat;
if pos.side_to_move == Color::White {
diff
} else {
-diff
}
}
