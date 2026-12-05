use crate::board::Engine;
use crate::types::*;

impl Engine {
    pub fn load_fen(&mut self, fen: &str) {
        self.board = [0; 128];
        self.castle_rights = 0;
        self.ep_square = -1;
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.is_empty() {
            self.init_board();
            return;
        }
        let mut r = 0usize;
        let mut f = 0usize;
        for ch in parts[0].chars() {
            if ch == '/' {
                r += 1;
                f = 0;
            } else if let Some(d) = ch.to_digit(10) {
                f += d as usize;
            } else {
                let sq = (r << 4) | f;
                let p = match ch {
                    'P' => 1, 'N' => 2, 'B' => 3, 'R' => 4, 'Q' => 5, 'K' => 6,
                    'p' => 7, 'n' => 8, 'b' => 9, 'r' => 10, 'q' => 11, 'k' => 12,
                    _ => 0,
                };
                self.board[sq] = p;
                if p == 6 { self.wk_sq = sq; }
                if p == 12 { self.bk_sq = sq; }
                f += 1;
            }
        }
        if parts.len() > 1 {
            self.side = if parts[1] == "b" { 1 } else { 0 };
        }
        if parts.len() > 2 {
            for ch in parts[2].chars() {
                match ch {
                    'K' => self.castle_rights |= WK,
                    'Q' => self.castle_rights |= WQ,
                    'k' => self.castle_rights |= BK,
                    'q' => self.castle_rights |= BQ,
                    _ => {}
                }
            }
        }
        if parts.len() > 3 && parts[3] != "-" {
            let b = parts[3].as_bytes();
            if b.len() == 2 {
                let ef = (b[0] - b'a') as i32;
                let er = (b'8' - b[1]) as i32;
                self.ep_square = (er << 4) | ef;
            }
        }
        self.hash_history.clear();
        self.hash = self.compute_full_hash();
        self.hash_history.push(self.hash);
        self.refresh_accumulator();
    }
}
