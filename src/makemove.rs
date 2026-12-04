use crate::board::Engine;
use crate::types::*;

impl Engine {
    pub fn make_move(&mut self, m: Move) -> UndoState {
        let u = UndoState {
            captured: self.board[m.to],
            castle_rights: self.castle_rights,
            ep_square: self.ep_square,
            wk_sq: self.wk_sq,
            bk_sq: self.bk_sq,
            hash: self.hash,
        };
        let moved = self.board[m.from];
        let placed = if m.promo != 0 { m.promo } else { moved };

        if self.ep_square != -1 {
            self.hash ^= self.zobrist.ep[self.ep_square as usize];
        }
        self.hash ^= self.zobrist.castle[self.castle_rights as usize];
        self.hash ^= self.zobrist.pieces[moved as usize][m.from];
        if u.captured != 0 {
            self.hash ^= self.zobrist.pieces[u.captured as usize][m.to];
        }
        self.hash ^= self.zobrist.pieces[placed as usize][m.to];

        self.acc_stack[self.ply + 1] = self.acc_stack[self.ply];
        self.ply += 1;
        let p_cur = self.ply;

        self.nnue_sub(p_cur, moved, to_sq64(m.from));
        if u.captured != 0 {
            self.nnue_sub(p_cur, u.captured, to_sq64(m.to));
        }
        self.nnue_add(p_cur, placed, to_sq64(m.to));

        self.board[m.to] = placed;
        self.board[m.from] = 0;

        if moved == 6 {
            self.wk_sq = m.to;
        } else if moved == 12 {
            self.bk_sq = m.to;
        }

        if m.flags == 2 {
            let cap_sq = if self.side == 0 { m.to + 16 } else { m.to - 16 };
            let cap_p = self.board[cap_sq];
            self.hash ^= self.zobrist.pieces[cap_p as usize][cap_sq];
            self.nnue_sub(p_cur, cap_p, to_sq64(cap_sq));
            self.board[cap_sq] = 0;
        } else if m.flags == 1 {
            match m.to {
                0x76 => {
                    self.board[0x75] = 4;
                    self.board[0x77] = 0;
                    self.hash ^= self.zobrist.pieces[4][0x77] ^ self.zobrist.pieces[4][0x75];
                    self.nnue_sub(p_cur, 4, to_sq64(0x77));
                    self.nnue_add(p_cur, 4, to_sq64(0x75));
                }
                0x72 => {
                    self.board[0x73] = 4;
                    self.board[0x70] = 0;
                    self.hash ^= self.zobrist.pieces[4][0x70] ^ self.zobrist.pieces[4][0x73];
                    self.nnue_sub(p_cur, 4, to_sq64(0x70));
                    self.nnue_add(p_cur, 4, to_sq64(0x73));
                }
                0x06 => {
                    self.board[0x05] = 10;
                    self.board[0x07] = 0;
                    self.hash ^= self.zobrist.pieces[10][0x07] ^ self.zobrist.pieces[10][0x05];
                    self.nnue_sub(p_cur, 10, to_sq64(0x07));
                    self.nnue_add(p_cur, 10, to_sq64(0x05));
                }
                0x02 => {
                    self.board[0x03] = 10;
                    self.board[0x00] = 0;
                    self.hash ^= self.zobrist.pieces[10][0x00] ^ self.zobrist.pieces[10][0x03];
                    self.nnue_sub(p_cur, 10, to_sq64(0x00));
                    self.nnue_add(p_cur, 10, to_sq64(0x03));
                }
                _ => {}
            }
        }

        self.ep_square = if m.flags == 3 {
            if self.side == 0 { (m.from as i32) - 16 } else { (m.from as i32) + 16 }
        } else {
            -1
        };
        if self.ep_square != -1 {
            self.hash ^= self.zobrist.ep[self.ep_square as usize];
        }

        self.castle_rights &= self.castle_mask[m.from] & self.castle_mask[m.to];
        self.hash ^= self.zobrist.castle[self.castle_rights as usize];
        self.side ^= 1;
        self.hash ^= self.zobrist.side;
        self.hash_history.push(self.hash);
        u
    }

    pub fn unmake_move(&mut self, m: Move, u: UndoState) {
        self.hash_history.pop();
        self.ply -= 1;
        self.side ^= 1;
        self.castle_rights = u.castle_rights;
        self.ep_square = u.ep_square;
        self.wk_sq = u.wk_sq;
        self.bk_sq = u.bk_sq;
        self.hash = u.hash;

        self.board[m.from] = if m.promo != 0 {
            if self.side == 0 { 1 } else { 7 }
        } else {
            self.board[m.to]
        };
        self.board[m.to] = u.captured;

        if m.flags == 2 {
            if self.side == 0 { self.board[m.to + 16] = 7; } else { self.board[m.to - 16] = 1; }
        } else if m.flags == 1 {
            match m.to {
                0x76 => { self.board[0x77] = 4; self.board[0x75] = 0; }
                0x72 => { self.board[0x70] = 4; self.board[0x73] = 0; }
                0x06 => { self.board[0x07] = 10; self.board[0x05] = 0; }
                0x02 => { self.board[0x00] = 10; self.board[0x03] = 0; }
                _ => {}
            }
        }
    }
}
