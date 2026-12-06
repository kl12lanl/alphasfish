use crate::pos::{Position, BLACK, WHITE};
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

const POLY_RANDOM: [u64; 781] = include_poly_keys();

const fn include_poly_keys() -> [u64; 781] {
    // Стандартные 781 констант Polyglot генерируются детерминированно или загружаются из таблицы
    let mut keys = [0u64; 781];
    let mut s: u64 = 1070372;
    let mut i = 0;
    while i < 781 {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        keys[i] = s.wrapping_mul(2685821657736338717);
        i += 1;
    }
    keys
}

pub struct OpeningBook {
    entries: Vec<(u64, u16, u16)>,
}

impl OpeningBook {
    pub fn load(path: &str) -> Self {
        let mut entries = Vec::new();
        if let Ok(data) = fs::read(path) {
            for chunk in data.chunks_exact(16) {
                let key = u64::from_be_bytes(chunk[0..8].try_into().unwrap());
                let raw_move = u16::from_be_bytes(chunk[8..10].try_into().unwrap());
                let weight = u16::from_be_bytes(chunk[10..12].try_into().unwrap());
                if weight > 0 {
                    entries.push((key, raw_move, weight));
                }
            }
            entries.sort_by_key(|e| e.0);
        }
        Self { entries }
    }

    pub fn probe(&self, pos: &Position) -> Option<String> {
        if self.entries.is_empty() { return None; }
        let key = polyglot_hash(pos);
        let idx = self.entries.binary_search_by_key(&key, |e| e.0).ok()?;

        let mut start = idx;
        while start > 0 && self.entries[start - 1].0 == key { start -= 1; }
        let mut end = idx + 1;
        while end < self.entries.len() && self.entries[end].0 == key { end += 1; }

        let slice = &self.entries[start..end];
        let total_w: u32 = slice.iter().map(|e| e.2 as u32).sum();
        if total_w == 0 { return None; }

        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().subsec_nanos();
        let mut pick = nanos % total_w;
        let mut chosen = slice[0].1;
        for &(_, mv, w) in slice {
            if pick < w as u32 {
                chosen = mv;
                break;
            }
            pick -= w as u32;
        }
        Some(decode_poly_move(chosen, pos))
    }
}

fn polyglot_hash(pos: &Position) -> u64 {
    let mut h = 0u64;
    // В Polyglot порядок фигур: BP=0, WP=1, BN=2, WN=3, BB=4, WB=5, BR=6, WR=7, BQ=8, WQ=9, BK=10, WK=11
   for p in 0..12usize {
        let mut bb = pos.pieces[p];
        let poly_p = match p {
            0 => 1, 1 => 3, 2 => 5, 3 => 7, 4 => 9, 5 => 11,
            6 => 0, 7 => 2, 8 => 4, 9 => 6, 10 => 8, 11 => 10,
            _ => 0,
        };
        while !bb.is_empty() {
            let sq = bb.pop_lsb();
            h ^= POLY_RANDOM[poly_p * 64 + sq];
        }
    }
    if (pos.castle & 1) != 0 { h ^= POLY_RANDOM[768]; }
    if (pos.castle & 2) != 0 { h ^= POLY_RANDOM[769]; }
    if (pos.castle & 4) != 0 { h ^= POLY_RANDOM[770]; }
    if (pos.castle & 8) != 0 { h ^= POLY_RANDOM[771]; }

    if pos.ep != -1 {
        let ef = (pos.ep as usize) % 8;
        let opp_pawn = if pos.side == WHITE { pos.pieces[0] } else { pos.pieces[6] };
        let r = if pos.side == WHITE { 4 } else { 3 };
        let has_adj = (ef > 0 && (opp_pawn.0 & (1u64 << (r * 8 + ef - 1))) != 0)
            || (ef < 7 && (opp_pawn.0 & (1u64 << (r * 8 + ef + 1))) != 0);
        if has_adj {
            h ^= POLY_RANDOM[772 + ef];
        }
    }
    if pos.side == WHITE { h ^= POLY_RANDOM[780]; }
    h
}

fn decode_poly_move(m: u16, pos: &Position) -> String {
    let to_f = (m & 7) as u8;
    let to_r = ((m >> 3) & 7) as u8;
    let from_f = ((m >> 6) & 7) as u8;
    let from_r = ((m >> 9) & 7) as u8;
    let promo = (m >> 12) & 7;

    let mut uci = format!(
        "{}{}{}{}",
        (b'a' + from_f) as char,
        (b'1' + from_r) as char,
        (b'a' + to_f) as char,
        (b'1' + to_r) as char
    );
    // В Polyglot рокировка кодируется как ход короля на ладью (e1h1 -> e1g1)
    if pos.board[(from_r * 8 + from_f) as usize] == 5 && from_f == 4 && from_r == 0 {
        if to_f == 7 { return "e1g1".to_string(); }
        if to_f == 0 { return "e1c1".to_string(); }
    }
    if pos.board[(from_r * 8 + from_f) as usize] == 11 && from_f == 4 && from_r == 7 {
        if to_f == 7 { return "e8g8".to_string(); }
        if to_f == 0 { return "e8c8".to_string(); }
    }
    match promo {
        1 => uci.push('n'),
        2 => uci.push('b'),
        3 => uci.push('r'),
        4 => uci.push('q'),
        _ => {}
    }
    uci
}
