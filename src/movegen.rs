use crate::board::Engine;
use crate::types::*;

impl Engine {
    pub fn generate_moves(&self, moves: &mut Vec<Move>, captures_only: bool, tt_move: u32) {
        moves.clear();
        for r in 0..8 {
            let r16 = r << 4;
            for f in 0..8 {
                let sq = r16 | f;
                let p = self.board[sq];
                if p == 0 {
                    continue;
                }
                let sq_i = sq as i32;

                if self.side == 0 {
                    if p > 6 {
                        continue;
                    }
                    if p == 1 {
                        if self.board[sq - 16] == 0 {
                            if r == 1 {
                                moves.push(Move { from: sq, to: sq - 16, promo: 5, flags: 0, score: 15000 });
                                if !captures_only {
                                    moves.push(Move { from: sq, to: sq - 16, promo: 2, flags: 0, score: 14000 });
                                }
                            } else if !captures_only {
                                moves.push(Move { from: sq, to: sq - 16, promo: 0, flags: 0, score: self.history[1][sq - 16] });
                                if r == 6 && self.board[sq - 32] == 0 {
                                    moves.push(Move { from: sq, to: sq - 32, promo: 0, flags: 3, score: self.history[1][sq - 32] });
                                }
                            }
                        }
                        for &d in &[-17, -15] {
                            let to = sq_i + d;
                            if (to & 0x88) == 0 {
                                let target = self.board[to as usize];
                                if target >= 7 {
                                    let sc = 10000 + PIECE_VAL[target as usize].abs() * 10 - 100;
                                    if r == 1 {
                                        moves.push(Move { from: sq, to: to as usize, promo: 5, flags: 0, score: sc + 900 });
                                        moves.push(Move { from: sq, to: to as usize, promo: 2, flags: 0, score: sc + 800 });
                                    } else {
                                        moves.push(Move { from: sq, to: to as usize, promo: 0, flags: 0, score: sc });
                                    }
                                } else if to == self.ep_square {
                                    moves.push(Move { from: sq, to: to as usize, promo: 0, flags: 2, score: 10500 });
                                }
                            }
                        }
                        continue;
                    }
                    if !captures_only && p == 6 && sq == 0x74 {
                        if (self.castle_rights & WK) != 0 && self.board[0x75] == 0 && self.board[0x76] == 0 {
                            if !self.is_square_attacked(0x74, 1) && !self.is_square_attacked(0x75, 1) && !self.is_square_attacked(0x76, 1) {
                                moves.push(Move { from: 0x74, to: 0x76, promo: 0, flags: 1, score: 2000 });
                            }
                        }
                        if (self.castle_rights & WQ) != 0 && self.board[0x73] == 0 && self.board[0x72] == 0 && self.board[0x71] == 0 {
                            if !self.is_square_attacked(0x74, 1) && !self.is_square_attacked(0x73, 1) && !self.is_square_attacked(0x72, 1) {
                                moves.push(Move { from: 0x74, to: 0x72, promo: 0, flags: 1, score: 2000 });
                            }
                        }
                    }
                } else {
                    if p < 7 {
                        continue;
                    }
                    if p == 7 {
                        if self.board[sq + 16] == 0 {
                            if r == 6 {
                                moves.push(Move { from: sq, to: sq + 16, promo: 11, flags: 0, score: 15000 });
                                if !captures_only {
                                    moves.push(Move { from: sq, to: sq + 16, promo: 8, flags: 0, score: 14000 });
                                }
                            } else if !captures_only {
                                moves.push(Move { from: sq, to: sq + 16, promo: 0, flags: 0, score: self.history[7][sq + 16] });
                                if r == 1 && self.board[sq + 32] == 0 {
                                    moves.push(Move { from: sq, to: sq + 32, promo: 0, flags: 3, score: self.history[7][sq + 32] });
                                }
                            }
                        }
                        for &d in &[15, 17] {
                            let to = sq_i + d;
                            if (to & 0x88) == 0 {
                                let target = self.board[to as usize];
                                if target >= 1 && target <= 6 {
                                    let sc = 10000 + PIECE_VAL[target as usize].abs() * 10 - 100;
                                    if r == 6 {
                                        moves.push(Move { from: sq, to: to as usize, promo: 11, flags: 0, score: sc + 900 });
                                        moves.push(Move { from: sq, to: to as usize, promo: 8, flags: 0, score: sc + 800 });
                                    } else {
                                        moves.push(Move { from: sq, to: to as usize, promo: 0, flags: 0, score: sc });
                                    }
                                } else if to == self.ep_square {
                                    moves.push(Move { from: sq, to: to as usize, promo: 0, flags: 2, score: 10500 });
                                }
                            }
                        }
                        continue;
                    }
                    if !captures_only && p == 12 && sq == 0x04 {
                        if (self.castle_rights & BK) != 0 && self.board[0x05] == 0 && self.board[0x06] == 0 {
                            if !self.is_square_attacked(0x04, 0) && !self.is_square_attacked(0x05, 0) && !self.is_square_attacked(0x06, 0) {
                                moves.push(Move { from: 0x04, to: 0x06, promo: 0, flags: 1, score: 2000 });
                            }
                        }
                        if (self.castle_rights & BQ) != 0 && self.board[0x03] == 0 && self.board[0x02] == 0 && self.board[0x01] == 0 {
                            if !self.is_square_attacked(0x04, 0) && !self.is_square_attacked(0x03, 0) && !self.is_square_attacked(0x02, 0) {
                                moves.push(Move { from: 0x04, to: 0x02, promo: 0, flags: 1, score: 2000 });
                            }
                        }
                    }
                }

                if p == 2 || p == 8 || p == 6 || p == 12 {
                    let dirs = if p == 2 || p == 8 { &KNIGHT_DIRS } else { &KING_DIRS };
                    for &d in dirs {
                        let to = sq_i + d;
                        if (to & 0x88) != 0 {
                            continue;
                        }
                        let target = self.board[to as usize];
                        if target == 0 {
                            if !captures_only {
                                moves.push(Move { from: sq, to: to as usize, promo: 0, flags: 0, score: self.history[p as usize][to as usize] });
                            }
                        } else if (self.side == 0 && target >= 7) || (self.side == 1 && target <= 6) {
                            let sc = 10000 + PIECE_VAL[target as usize].abs() * 10 - PIECE_VAL[p as usize].abs();
                            moves.push(Move { from: sq, to: to as usize, promo: 0, flags: 0, score: sc });
                        }
                    }
                } else {
                    if p == 3 || p == 9 || p == 5 || p == 11 {
                        for &d in &BISHOP_DIRS {
                            let mut to = sq_i + d;
                            while (to & 0x88) == 0 {
                                let target = self.board[to as usize];
                                if target == 0 {
                                    if !captures_only {
                                        moves.push(Move { from: sq, to: to as usize, promo: 0, flags: 0, score: self.history[p as usize][to as usize] });
                                    }
                                } else {
                                    if (self.side == 0 && target >= 7) || (self.side == 1 && target <= 6) {
                                        let sc = 10000 + PIECE_VAL[target as usize].abs() * 10 - PIECE_VAL[p as usize].abs();
                                        moves.push(Move { from: sq, to: to as usize, promo: 0, flags: 0, score: sc });
                                    }
                                    break;
                                }
                                to += d;
                            }
                        }
                    }
                    if p == 4 || p == 10 || p == 5 || p == 11 {
                        for &d in &ROOK_DIRS {
                            let mut to = sq_i + d;
                            while (to & 0x88) == 0 {
                                let target = self.board[to as usize];
                                if target == 0 {
                                    if !captures_only {
                                        moves.push(Move { from: sq, to: to as usize, promo: 0, flags: 0, score: self.history[p as usize][to as usize] });
                                    }
                                } else {
                                    if (self.side == 0 && target >= 7) || (self.side == 1 && target <= 6) {
                                        let sc = 10000 + PIECE_VAL[target as usize].abs() * 10 - PIECE_VAL[p as usize].abs();
moves.push(Move { from: sq, to: to as usize, promo: 0, flags: 0, score: sc });
}
break;
}
to += d;
}
}
}
}
}
}
for m in moves.iter_mut() {
let packed = m.pack();
if packed == tt_move {
m.score = 100000;
} else if m.score < 9000 && self.ply < 64 {
if packed == self.killers[self.ply][0] {
m.score = 9000;
} else if packed == self.killers[self.ply][1] {
m.score = 8500;
}
}
}
moves.sort_unstable_by(|a, b| b.score.cmp(&a.score));
}
}
