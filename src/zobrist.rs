//! Deterministic 64-bit Zobrist hashing for Xiangqi positions.

use std::sync::LazyLock;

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

static KEYS: LazyLock<ZobristKeys> = LazyLock::new(|| {
    let mut seed = 0x5869_616e_6771_6958u64; // "XiangqiX"
    let mut next = || {
        seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        splitmix64(seed)
    };
    let mut pieces = [[0u64; NUM_SQUARES]; NUM_PIECES];
    for row in &mut pieces {
        for cell in row.iter_mut() {
            *cell = next();
        }
    }
    let side = next();
    ZobristKeys { pieces, side }
});

#[inline]
pub fn piece_key(piece: Piece, sq: Square) -> u64 {
    KEYS.pieces[piece.index()][sq.index()]
}

#[inline]
pub fn side_key() -> u64 {
    KEYS.side
}
