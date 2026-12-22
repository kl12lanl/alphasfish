use crate::eval::{feature_indices, AccumulatorStack, DirtyPieces};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
pub enum Color {
    White = 0,
    Black = 1,
}

impl Color {
    #[inline(always)]
    pub fn flip(self) -> Self {
        match self {
            Color::White => Color::Black,
            Color::Black => Color::White,
        }
    }

    #[inline(always)]
    pub fn index(self) -> usize {
        self as usize
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
pub enum Piece {
    Pawn = 0,
    Knight = 1,
    Bishop = 2,
    Rook = 3,
    Queen = 4,
    King = 5,
}

impl Piece {
    #[inline(always)]
    pub fn from_index(idx: usize) -> Self {
        match idx {
            0 => Piece::Pawn,
            1 => Piece::Knight,
            2 => Piece::Bishop,
            3 => Piece::Rook,
            4 => Piece::Queen,
            5 => Piece::King,
            _ => unreachable!("Invalid piece index"),
        }
    }

    #[inline(always)]
    pub fn index(self) -> usize {
        self as usize
    }
}

/// Упакованный 16-битный ход:
/// bits 0..5   : from (0..63)
/// bits 6..11  : to (0..63)
/// bits 12..15 : flags (0=Quiet, 1=DoublePawn, 2=KingCastle, 3=QueenCastle, 4=Capture, 5=EpCapture, 8..11=Promo, 12..15=PromoCapture)
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub struct Move(pub u16);

impl Move {
    pub const NULL: Move = Move(0);

    pub const FLAG_QUIET: u16 = 0;
    pub const FLAG_DOUBLE_PAWN: u16 = 1;
    pub const FLAG_KING_CASTLE: u16 = 2;
    pub const FLAG_QUEEN_CASTLE: u16 = 3;
    pub const FLAG_CAPTURE: u16 = 4;
    pub const FLAG_EP: u16 = 5;
    pub const FLAG_PROMO_N: u16 = 8;
    pub const FLAG_PROMO_B: u16 = 9;
    pub const FLAG_PROMO_R: u16 = 10;
    pub const FLAG_PROMO_Q: u16 = 11;

    #[inline(always)]
    pub fn new(from: usize, to: usize, flags: u16) -> Self {
        Move(((flags & 0xF) << 12) | (((to as u16) & 0x3F) << 6) | ((from as u16) & 0x3F))
    }

    #[inline(always)]
    pub fn from(self) -> usize {
        (self.0 & 0x3F) as usize
    }

    #[inline(always)]
    pub fn to(self) -> usize {
        ((self.0 >> 6) & 0x3F) as usize
    }

    #[inline(always)]
    pub fn flags(self) -> u16 {
        (self.0 >> 12) & 0xF
    }

    #[inline(always)]
    pub fn is_capture(self) -> bool {
        (self.flags() & 4) != 0
    }

    #[inline(always)]
    pub fn is_promotion(self) -> bool {
        (self.flags() & 8) != 0
    }

    #[inline(always)]
    pub fn is_ep(self) -> bool {
        self.flags() == Self::FLAG_EP
    }

    #[inline(always)]
    pub fn is_castle(self) -> bool {
        self.flags() == Self::FLAG_KING_CASTLE || self.flags() == Self::FLAG_QUEEN_CASTLE
    }

    #[inline(always)]
    pub fn promo_piece(self) -> Piece {
        match self.flags() & 3 {
            0 => Piece::Knight,
            1 => Piece::Bishop,
            2 => Piece::Rook,
            3 => Piece::Queen,
            _ => unreachable!(),
        }
    }

    pub fn to_uci(self) -> String {
        if self == Move::NULL {
            return "0000".to_string();
        }
        let f = self.from();
        let t = self.to();
        let mut s = format!(
            "{}{}{}{}",
            ((f % 8) as u8 + b'a') as char,
            ((f / 8) as u8 + b'1') as char,
            ((t % 8) as u8 + b'a') as char,
            ((t / 8) as u8 + b'1') as char
        );
        if self.is_promotion() {
            let c = match self.promo_piece() {
                Piece::Knight => 'n',
                Piece::Bishop => 'b',
                Piece::Rook => 'r',
                Piece::Queen => 'q',
                _ => 'q',
            };
            s.push(c);
        }
        s
    }
}

/// Права рокировки (4 бита: WK=1, WQ=2, BK=4, BQ=8)
pub const CASTLE_WK: u8 = 1;
pub const CASTLE_WQ: u8 = 2;
pub const CASTLE_BK: u8 = 4;
pub const CASTLE_BQ: u8 = 8;

/// Снимок необратимых параметров позиции для быстрого unmake_move
#[derive(Clone, Copy, Default)]
pub struct UndoState {
    pub captured: Option<Piece>,
    pub castle_rights: u8,
    pub ep_square: Option<usize>,
    pub halfmove_clock: u16,
    pub hash: u64,
}

/// Детерминированный генератор Zobrist-ключей (compile-time const)
pub struct Zobrist {
    pub pieces: [[[u64; 64]; 6]; 2],
    pub castle: [u64; 16],
    pub ep: [u64; 64],
    pub side: u64,
}

const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

const fn init_zobrist() -> Zobrist {
    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let mut pieces = [[[0u64; 64]; 6]; 2];
    let mut castle = [0u64; 16];
    let mut ep = [0u64; 64];

    let mut c = 0;
    while c < 2 {
        let mut p = 0;
        while p < 6 {
            let mut sq = 0;
            while sq < 64 {
                seed = splitmix64(seed);
                pieces[c][p][sq] = seed;
                sq += 1;
            }
            p += 1;
        }
        c += 1;
    }

    let mut i = 0;
    while i < 16 {
        seed = splitmix64(seed);
        castle[i] = seed;
        i += 1;
    }

    let mut sq = 0;
    while sq < 64 {
        seed = splitmix64(seed);
        ep[sq] = seed;
        sq += 1;
    }

    seed = splitmix64(seed);
    Zobrist {
        pieces,
        castle,
        ep,
        side: seed,
    }
}

pub static ZOBRIST: Zobrist = init_zobrist();

/// Маска обновления прав рокировки при уходе/приходе фигуры на клетку
const CASTLE_MASK: [u8; 64] = {
    let mut m = [0xFFu8; 64];
    m[0] &= !CASTLE_WQ;  // a1
    m[4] &= !(CASTLE_WK | CASTLE_WQ); // e1
    m[7] &= !CASTLE_WK;  // h1
    m[56] &= !CASTLE_BQ; // a8
    m[60] &= !(CASTLE_BK | CASTLE_BQ); // e8
    m[63] &= !CASTLE_BK; // h8
    m
};

/// Основная структура шахматной позиции (копируется по одному экземпляру в каждый поток Lazy SMP)
pub struct Position {
    pub pieces: [u64; 6],
    pub colors: [u64; 2],
    pub mailbox: [Option<(Color, Piece)>; 64],
    pub side_to_move: Color,
    pub castle_rights: u8,
    pub ep_square: Option<usize>,
    pub halfmove_clock: u16,
    pub fullmove_number: u16,
    pub hash: u64,
    pub history: Vec<UndoState>,
    pub acc_stack: AccumulatorStack,
}

impl Clone for Position {
    fn clone(&self) -> Self {
        let mut new_stack = AccumulatorStack::new();
        new_stack.current_ply = self.acc_stack.current_ply;
        // Копируем только активную глубину стека для экономии пропускной способности памяти при старте потоков
        for i in 0..=self.acc_stack.current_ply {
            new_stack.stack[i] = self.acc_stack.stack[i];
            new_stack.dirty[i] = self.acc_stack.dirty[i];
        }
        Self {
            pieces: self.pieces,
            colors: self.colors,
            mailbox: self.mailbox,
            side_to_move: self.side_to_move,
            castle_rights: self.castle_rights,
            ep_square: self.ep_square,
            halfmove_clock: self.halfmove_clock,
            fullmove_number: self.fullmove_number,
            hash: self.hash,
            history: self.history.clone(),
            acc_stack: new_stack,
        }
    }
}

impl Default for Position {
    fn default() -> Self {
        Self::startpos()
    }
}

impl Position {
    pub fn startpos() -> Self {
        Self::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
            .expect("Valid startpos FEN")
    }

    pub fn clear(&mut self) {
        self.pieces = [0; 6];
        self.colors = [0; 2];
        self.mailbox = [None; 64];
        self.side_to_move = Color::White;
        self.castle_rights = 0;
        self.ep_square = None;
        self.halfmove_clock = 0;
        self.fullmove_number = 1;
        self.hash = 0;
        self.history.clear();
        self.acc_stack.current_ply = 0;
        self.acc_stack.stack[0].computed = false;
    }

    pub fn from_fen(fen: &str) -> Result<Self, &'static str> {
        let mut pos = Self {
            pieces: [0; 6],
            colors: [0; 2],
            mailbox: [None; 64],
            side_to_move: Color::White,
            castle_rights: 0,
            ep_square: None,
            halfmove_clock: 0,
            fullmove_number: 1,
            hash: 0,
            history: Vec::with_capacity(256),
            acc_stack: AccumulatorStack::new(),
        };
        pos.set_fen(fen)?;
        Ok(pos)
    }

    pub fn set_fen(&mut self, fen: &str) -> Result<(), &'static str> {
        self.clear();
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 4 {
            return Err("Invalid FEN: too few parts");
        }

        let mut rank: usize = 7;
        let mut file: usize = 0;

        for ch in parts[0].chars() {
            if ch == '/' {
                if rank == 0 {
                    return Err("Invalid FEN: too many ranks");
                }
                rank -= 1;
                file = 0;
            } else if let Some(digit) = ch.to_digit(10) {
                file += digit as usize;
            } else {
                if file >= 8 {
                    return Err("Invalid FEN: file overflow");
                }
                let (color, piece) = match ch {
                    'P' => (Color::White, Piece::Pawn),
                    'N' => (Color::White, Piece::Knight),
                    'B' => (Color::White, Piece::Bishop),
                    'R' => (Color::White, Piece::Rook),
                    'Q' => (Color::White, Piece::Queen),
                    'K' => (Color::White, Piece::King),
                    'p' => (Color::Black, Piece::Pawn),
                    'n' => (Color::Black, Piece::Knight),
                    'b' => (Color::Black, Piece::Bishop),
                    'r' => (Color::Black, Piece::Rook),
                    'q' => (Color::Black, Piece::Queen),
'k' => (Color::Black, Piece::King),
_ => return Err("Invalid FEN: unknown piece char"),
};
let sq = rank * 8 + file;
self.put_piece_raw(color, piece, sq);
file += 1;
}
}
self.side_to_move = match parts[1] {
"w" => Color::White,
"b" => Color::Black,
_ => return Err("Invalid FEN: side to move"),
};
for ch in parts[2].chars() {
match ch {
'K' => self.castle_rights |= CASTLE_WK,
'Q' => self.castle_rights |= CASTLE_WQ,
'k' => self.castle_rights |= CASTLE_BK,
'q' => self.castle_rights |= CASTLE_BQ,
'-' => {}
_ => return Err("Invalid FEN: castling rights"),
}
}
if parts[3] != "-" {
let bytes = parts[3].as_bytes();
if bytes.len() == 2 && (b'a'..=b'h').contains(&bytes[0]) && (b'1'..=b'8').contains(&bytes[1]) {
let f = (bytes[0] - b'a') as usize;
let r = (bytes[1] - b'1') as usize;
self.ep_square = Some(r * 8 + f);
}
}
if parts.len() > 4 {
self.halfmove_clock = parts[4].parse().unwrap_or(0);
}
if parts.len() > 5 {
self.fullmove_number = parts[5].parse().unwrap_or(1);
}
self.recompute_hash();
// Помечаем корень как требующий полного refresh при первом вызове evaluate()
self.acc_stack.current_ply = 0;
self.acc_stack.stack[0].computed = false;
Ok(())
}
#[inline(always)]
pub fn pieces_bb(&self, color: Color, piece: Piece) -> u64 {
self.colors[color.index()] & self.pieces[piece.index()]
}
#[inline(always)]
pub fn occupied(&self) -> u64 {
self.colors[0] | self.colors[1]
}
#[inline(always)]
pub fn king_sq(&self, color: Color) -> usize {
self.pieces_bb(color, Piece::King).trailing_zeros() as usize
}
#[inline(always)]
fn put_piece_raw(&mut self, color: Color, piece: Piece, sq: usize) {
let bit = 1u64 << sq;
self.colors[color.index()] |= bit;
self.pieces[piece.index()] |= bit;
self.mailbox[sq] = Some((color, piece));
}
#[inline(always)]
fn put_piece(&mut self, color: Color, piece: Piece, sq: usize, dp: &mut DirtyPieces) {
self.put_piece_raw(color, piece, sq);
self.hash ^= ZOBRIST.pieces[color.index()][piece.index()][sq];
let (fw, fb) = feature_indices(color.index(), piece.index(), sq);
dp.push_add(fw, fb);
}
#[inline(always)]
fn remove_piece(&mut self, color: Color, piece: Piece, sq: usize, dp: &mut DirtyPieces) {
let bit = 1u64 << sq;
self.colors[color.index()] &= !bit;
self.pieces[piece.index()] &= !bit;
self.mailbox[sq] = None;
self.hash ^= ZOBRIST.pieces[color.index()][piece.index()][sq];
let (fw, fb) = feature_indices(color.index(), piece.index(), sq);
dp.push_sub(fw, fb);
}
fn recompute_hash(&mut self) {
let mut h = 0u64;
for sq in 0..64 {
if let Some((c, p)) = self.mailbox[sq] {
h ^= ZOBRIST.pieces[c.index()][p.index()][sq];
}
}
h ^= ZOBRIST.castle[self.castle_rights as usize];
if let Some(ep) = self.ep_square {
h ^= ZOBRIST.ep[ep];
}
if self.side_to_move == Color::Black {
h ^= ZOBRIST.side;
}
self.hash = h;
}
/// Выполняет ход и записывает дельту фич NNUE в acc_stack.dirty[ply + 1]
pub fn make_move(&mut self, mv: Move) {
let us = self.side_to_move;
let them = us.flip();
let from = mv.from();
let to = mv.to();
let flags = mv.flags();
let (moving_color, moving_piece) = self.mailbox[from].expect("No piece at from square");
debug_assert_eq!(moving_color, us);
// Сохраняем состояние для unmake_move
let mut captured_piece = None;
if mv.is_capture() && !mv.is_ep() {
captured_piece = self.mailbox[to].map(|(_, p)| p);
} else if mv.is_ep() {
captured_piece = Some(Piece::Pawn);
}
self.history.push(UndoState {
captured: captured_piece,
castle_rights: self.castle_rights,
ep_square: self.ep_square,
halfmove_clock: self.halfmove_clock,
hash: self.hash,
});
// Продвигаем стек аккумуляторов на 1 полуход вперёд (ленивый режим)
self.acc_stack.current_ply += 1;
let ply = self.acc_stack.current_ply;
self.acc_stack.stack[ply].computed = false;
let mut dp = DirtyPieces::default();
// Сбрасываем старый en-passant из хэша
if let Some(old_ep) = self.ep_square {
self.hash ^= ZOBRIST.ep[old_ep];
}
self.ep_square = None;
// Обновляем счётчик 50 ходов
if moving_piece == Piece::Pawn || mv.is_capture() {
self.halfmove_clock = 0;
} else {
self.halfmove_clock += 1;
}
// 1. Обработка взятия
if mv.is_ep() {
let cap_sq = if us == Color::White { to - 8 } else { to + 8 };
self.remove_piece(them, Piece::Pawn, cap_sq, &mut dp);
} else if let Some(cap_p) = captured_piece {
self.remove_piece(them, cap_p, to, &mut dp);
}
// 2. Перемещение самой фигуры (с учётом превращения)
self.remove_piece(us, moving_piece, from, &mut dp);
if mv.is_promotion() {
let promo = mv.promo_piece();
self.put_piece(us, promo, to, &mut dp);
} else {
self.put_piece(us, moving_piece, to, &mut dp);
}
// 3. Рокировка: дополнительно двигаем ладью (итого 2 снятия + 2 добавления в DirtyPieces)
if flags == Move::FLAG_KING_CASTLE {
let (r_from, r_to) = if us == Color::White { (7, 5) } else { (63, 61) };
self.remove_piece(us, Piece::Rook, r_from, &mut dp);
self.put_piece(us, Piece::Rook, r_to, &mut dp);
} else if flags == Move::FLAG_QUEEN_CASTLE {
let (r_from, r_to) = if us == Color::White { (0, 3) } else { (56, 59) };
self.remove_piece(us, Piece::Rook, r_from, &mut dp);
self.put_piece(us, Piece::Rook, r_to, &mut dp);
}
// 4. Двойной ход пешки -> новое поле взятия на проходе
if flags == Move::FLAG_DOUBLE_PAWN {
let ep = if us == Color::White { from + 8 } else { from - 8 };
self.ep_square = Some(ep);
self.hash ^= ZOBRIST.ep[ep];
}
// 5. Обновляем права рокировки
self.hash ^= ZOBRIST.castle[self.castle_rights as usize];
self.castle_rights &= CASTLE_MASK[from] & CASTLE_MASK[to];
self.hash ^= ZOBRIST.castle[self.castle_rights as usize];
// 6. Переключаем очередь хода
self.side_to_move = them;
self.hash ^= ZOBRIST.side;
if us == Color::Black {
self.fullmove_number += 1;
}
// Сохраняем накопленную дельту в стек
self.acc_stack.dirty[ply] = dp;
}
/// Откатывает ход. Аккумуляторы NNUE откатываются за O(1) простым декрементом ply!
pub fn unmake_move(&mut self, mv: Move) {
let undo = self.history.pop().expect("Empty history on unmake_move");
let them = self.side_to_move;
let us = them.flip();
let from = mv.from();
let to = mv.to();
let flags = mv.flags();
if us == Color::Black {
self.fullmove_number -= 1;
}
self.side_to_move = us;
self.castle_rights = undo.castle_rights;
self.ep_square = undo.ep_square;
self.halfmove_clock = undo.halfmove_clock;
self.hash = undo.hash;
// Откатываем ладью при рокировке
if flags == Move::FLAG_KING_CASTLE {
let (r_from, r_to) = if us == Color::White { (7, 5) } else { (63, 61) };
self.remove_piece_no_hash(us, Piece::Rook, r_to);
self.put_piece_raw(us, Piece::Rook, r_from);
} else if flags == Move::FLAG_QUEEN_CASTLE {
let (r_from, r_to) = if us == Color::White { (0, 3) } else { (56, 59) };
self.remove_piece_no_hash(us, Piece::Rook, r_to);
self.put_piece_raw(us, Piece::Rook, r_from);
}
// Возвращаем ходившую фигуру на from
let placed_piece = if mv.is_promotion() {
mv.promo_piece()
} else {
self.mailbox[to].expect("Missing moved piece on unmake").1
};
let original_piece = if mv.is_promotion() { Piece::Pawn } else { placed_piece };
self.remove_piece_no_hash(us, placed_piece, to);
self.put_piece_raw(us, original_piece, from);
// Восстанавливаем снятую фигуру
if mv.is_ep() {
let cap_sq = if us == Color::White { to - 8 } else { to + 8 };
self.put_piece_raw(them, Piece::Pawn, cap_sq);
} else if let Some(cap_p) = undo.captured {
self.put_piece_raw(them, cap_p, to);
}
// Откат стека аккумуляторов за 1 такт CPU
self.acc_stack.current_ply -= 1;
}
#[inline(always)]
fn remove_piece_no_hash(&mut self, color: Color, piece: Piece, sq: usize) {
let bit = 1u64 << sq;
self.colors[color.index()] &= !bit;
self.pieces[piece.index()] &= !bit;
self.mailbox[sq] = None;
}
/// Нулевой ход для Null Move Pruning (NMP)
pub fn make_null_move(&mut self) {
self.history.push(UndoState {
captured: None,
castle_rights: self.castle_rights,
ep_square: self.ep_square,
halfmove_clock: self.halfmove_clock,
hash: self.hash,
});
if let Some(old_ep) = self.ep_square {
self.hash ^= ZOBRIST.ep[old_ep];
}
self.ep_square = None;
self.halfmove_clock += 1;
self.side_to_move = self.side_to_move.flip();
self.hash ^= ZOBRIST.side;
// В NNUE при нулевом ходе фичи на доске не меняются: дельта пустая
self.acc_stack.current_ply += 1;
let ply = self.acc_stack.current_ply;
self.acc_stack.stack[ply].computed = false;
self.acc_stack.dirty[ply].clear();
}
pub fn unmake_null_move(&mut self) {
let undo = self.history.pop().expect("Empty history on unmake_null_move");
self.side_to_move = self.side_to_move.flip();
self.castle_rights = undo.castle_rights;
self.ep_square = undo.ep_square;
self.halfmove_clock = undo.halfmove_clock;
self.hash = undo.hash;
self.acc_stack.current_ply -= 1;
}
/// Проверка на повторение позиции (для ничьей в поиске)
pub fn is_repetition(&self) -> bool {
let len = self.history.len();
let limit = (self.halfmove_clock as usize).min(len);
let mut i = 2;
while i <= limit {
if self.history[len - i].hash == self.hash {
return true;
}
i += 2;
}
false
}
}
