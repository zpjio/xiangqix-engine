//! 90-bit Xiangqi bitboard backed by `u128`.

use std::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not, Shl, Shr};

use crate::types::{Square, FILES, RANKS};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Bitboard(pub u128);

pub const BOARD_MASK: u128 = (1u128 << 90) - 1;

const fn make_rank_mask(rank: u8) -> u128 {
    0x1ffu128 << (rank as u32 * FILES as u32)
}

const fn make_file_mask(file: u8) -> u128 {
    let mut m = 0u128;
    let mut r = 0u8;
    while r < RANKS {
        m |= 1u128 << (r as u32 * FILES as u32 + file as u32);
        r += 1;
    }
    m
}

pub const RANK_MASKS: [Bitboard; 10] = [
    Bitboard(make_rank_mask(0)),
    Bitboard(make_rank_mask(1)),
    Bitboard(make_rank_mask(2)),
    Bitboard(make_rank_mask(3)),
    Bitboard(make_rank_mask(4)),
    Bitboard(make_rank_mask(5)),
    Bitboard(make_rank_mask(6)),
    Bitboard(make_rank_mask(7)),
    Bitboard(make_rank_mask(8)),
    Bitboard(make_rank_mask(9)),
];

pub const FILE_MASKS: [Bitboard; 9] = [
    Bitboard(make_file_mask(0)),
    Bitboard(make_file_mask(1)),
    Bitboard(make_file_mask(2)),
    Bitboard(make_file_mask(3)),
    Bitboard(make_file_mask(4)),
    Bitboard(make_file_mask(5)),
    Bitboard(make_file_mask(6)),
    Bitboard(make_file_mask(7)),
    Bitboard(make_file_mask(8)),
];

pub const RED_HALF: Bitboard = Bitboard(
    make_rank_mask(0)
        | make_rank_mask(1)
        | make_rank_mask(2)
        | make_rank_mask(3)
        | make_rank_mask(4),
);

pub const BLACK_HALF: Bitboard = Bitboard(
    make_rank_mask(5)
        | make_rank_mask(6)
        | make_rank_mask(7)
        | make_rank_mask(8)
        | make_rank_mask(9),
);

const fn make_palace(min_rank: u8, max_rank: u8) -> Bitboard {
    let mut m = 0u128;
    let mut r = min_rank;
    while r <= max_rank {
        let mut f = 3u8;
        while f <= 5 {
            m |= 1u128 << (r as u32 * FILES as u32 + f as u32);
            f += 1;
        }
        r += 1;
    }
    Bitboard(m)
}

pub const PALACE_MASK: [Bitboard; 2] = [make_palace(0, 2), make_palace(7, 9)];

impl Bitboard {
    pub const EMPTY: Bitboard = Bitboard(0);
    pub const ALL: Bitboard = Bitboard(BOARD_MASK);

    #[inline]
    pub const fn from_sq(sq: Square) -> Self {
        Self(1u128 << sq.0)
    }

    #[inline]
    pub const fn from_file_rot_sq(sq: Square) -> Self {
        Self(1u128 << sq.file_rot_index())
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn is_not_empty(self) -> bool {
        self.0 != 0
    }

    #[inline]
    pub const fn contains(self, sq: Square) -> bool {
        (self.0 & (1u128 << sq.0)) != 0
    }

    #[inline]
    pub const fn count(self) -> u32 {
        self.0.count_ones()
    }

    #[inline]
    pub const fn lsb(self) -> Option<Square> {
        if self.0 == 0 {
            None
        } else {
            Some(Square::from_index_unchecked(self.0.trailing_zeros() as u8))
        }
    }

    #[inline]
    pub fn pop_lsb(&mut self) -> Option<Square> {
        if self.0 == 0 {
            return None;
        }
        let idx = self.0.trailing_zeros() as u8;
        self.0 &= self.0 - 1;
        Some(Square::from_index_unchecked(idx))
    }

    #[inline]
    pub const fn set_bit(&mut self, sq: Square) {
        self.0 |= 1u128 << sq.0;
    }

    #[inline]
    pub const fn clear_bit(&mut self, sq: Square) {
        self.0 &= !(1u128 << sq.0);
    }

    #[inline]
    pub const fn toggle_bit(&mut self, sq: Square) {
        self.0 ^= 1u128 << sq.0;
    }
}

impl Iterator for Bitboard {
    type Item = Square;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.pop_lsb()
    }
}

impl BitAnd for Bitboard {
    type Output = Self;
    #[inline]
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

impl BitAndAssign for Bitboard {
    #[inline]
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

impl BitOr for Bitboard {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for Bitboard {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitXor for Bitboard {
    type Output = Self;
    #[inline]
    fn bitxor(self, rhs: Self) -> Self {
        Self(self.0 ^ rhs.0)
    }
}

impl BitXorAssign for Bitboard {
    #[inline]
    fn bitxor_assign(&mut self, rhs: Self) {
        self.0 ^= rhs.0;
    }
}

impl Not for Bitboard {
    type Output = Self;
    #[inline]
    fn not(self) -> Self {
        Self((!self.0) & BOARD_MASK)
    }
}

impl Shl<u32> for Bitboard {
    type Output = Self;
    #[inline]
    fn shl(self, rhs: u32) -> Self {
        Self((self.0 << rhs) & BOARD_MASK)
    }
}

impl Shr<u32> for Bitboard {
    type Output = Self;
    #[inline]
    fn shr(self, rhs: u32) -> Self {
        Self(self.0 >> rhs)
    }
}
