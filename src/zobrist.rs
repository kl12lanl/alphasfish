#[derive(Clone, Copy)]
pub struct TTEntry {
    pub key: u64,
    pub depth: i8,
    pub flag: u8,
    pub score: i32,
    pub best_move: u32,
}

impl TTEntry {
    pub fn empty() -> Self {
        Self {
            key: 0,
            depth: -1,
            flag: 0,
            score: 0,
            best_move: 0,
        }
    }
}

pub struct Zobrist {
    pub pieces: [[u64; 128]; 13],
    pub castle: [u64; 16],
    pub ep: [u64; 128],
    pub side: u64,
}

impl Zobrist {
    pub fn new() -> Self {
        let mut seed: u64 = 0x9E3779B97F4A7C15;
        let mut next_rand = || -> u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        let mut z = Self {
            pieces: [[0; 128]; 13],
            castle: [0; 16],
            ep: [0; 128],
            side: next_rand(),
        };

        for p in 1..13 {
            for sq in 0..128 {
                z.pieces[p][sq] = next_rand();
            }
        }
        for c in 0..16 {
            z.castle[c] = next_rand();
        }
        for sq in 0..128 {
            z.ep[sq] = next_rand();
        }
        z
    }
}
