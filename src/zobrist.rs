//! Deterministic 64-bit Zobrist hashing for Xiangqi positions.

use crate::types::{Piece, Square, NUM_PIECES, NUM_SQUARES};

struct ZobristKeys {
    pieces: [[u64; NUM_SQUARES]; NUM_PIECES],
    side: u64,
}

const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

impl ZobristKeys {
    const fn init() -> Self {
        let mut seed = 0x5869_616e_6771_6958u64; // "XiangqiX"
        let mut pieces = [[0u64; NUM_SQUARES]; NUM_PIECES];
        let mut p = 0usize;
        while p < NUM_PIECES {
            let mut sq = 0usize;
            while sq < NUM_SQUARES {
                seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
                pieces[p][sq] = splitmix64(seed);
                sq += 1;
            }
            p += 1;
        }
        seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let side = splitmix64(seed);
        Self { pieces, side }
    }
}

static KEYS: ZobristKeys = ZobristKeys::init();

#[inline]
pub fn piece_key(piece: Piece, sq: Square) -> u64 {
    KEYS.pieces[piece.index()][sq.index()]
}

#[inline]
pub fn side_key() -> u64 {
    KEYS.side
}
