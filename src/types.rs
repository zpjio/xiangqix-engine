//! Core primitive types and score helpers for `xiangqix-engine`.

use std::fmt;

pub const FILES: u8 = 9;
pub const RANKS: u8 = 10;
pub const NUM_SQUARES: usize = 90;
pub const NUM_COLORS: usize = 2;
pub const NUM_PIECE_KINDS: usize = 7;
pub const NUM_PIECES: usize = 14;
pub const MAX_PLY: usize = 128;

pub const INF_SCORE: i32 = 32_000;
pub const MATE_SCORE: i32 = 30_000;
pub const MATE_THRESHOLD: i32 = 29_000;
/// Perpetual check/chase foul penalty: exceeds any possible material total (~5,400 cp)
/// while remaining below `MATE_THRESHOLD` so UCI does not report a false `mate in N`.
pub const PERPETUAL_PENALTY: i32 = 15_000;

#[inline]
pub const fn score_to_tt(score: i32, ply: usize) -> i32 {
    if score >= MATE_THRESHOLD {
        score + ply as i32
    } else if score <= -MATE_THRESHOLD {
        score - ply as i32
    } else {
        score
    }
}

#[inline]
pub const fn score_from_tt(score: i32, ply: usize) -> i32 {
    if score >= MATE_THRESHOLD {
        score - ply as i32
    } else if score <= -MATE_THRESHOLD {
        score + ply as i32
    } else {
        score
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Color {
    Red = 0,
    Black = 1,
}

impl Color {
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn opposite(self) -> Self {
        match self {
            Color::Red => Color::Black,
            Color::Black => Color::Red,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PieceKind {
    King = 0,
    Advisor = 1,
    Elephant = 2,
    Knight = 3,
    Rook = 4,
    Cannon = 5,
    Pawn = 6,
}

impl PieceKind {
    pub const ALL: [PieceKind; 7] = [
        PieceKind::King,
        PieceKind::Advisor,
        PieceKind::Elephant,
        PieceKind::Knight,
        PieceKind::Rook,
        PieceKind::Cannon,
        PieceKind::Pawn,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(PieceKind::King),
            1 => Some(PieceKind::Advisor),
            2 => Some(PieceKind::Elephant),
            3 => Some(PieceKind::Knight),
            4 => Some(PieceKind::Rook),
            5 => Some(PieceKind::Cannon),
            6 => Some(PieceKind::Pawn),
            _ => None,
        }
    }
}

/// Packed piece (`color * 7 + kind`, `0..14`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Piece(pub u8);

impl Piece {
    #[inline]
    pub const fn new(color: Color, kind: PieceKind) -> Self {
        Self((color as u8) * 7 + (kind as u8))
    }

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    #[inline]
    pub const fn color(self) -> Color {
        if self.0 < 7 {
            Color::Red
        } else {
            Color::Black
        }
    }

    #[inline]
    pub const fn kind(self) -> PieceKind {
        match self.0 % 7 {
            0 => PieceKind::King,
            1 => PieceKind::Advisor,
            2 => PieceKind::Elephant,
            3 => PieceKind::Knight,
            4 => PieceKind::Rook,
            5 => PieceKind::Cannon,
            _ => PieceKind::Pawn,
        }
    }

    pub fn from_fen_char(c: char) -> Option<Self> {
        let color = if c.is_ascii_uppercase() {
            Color::Red
        } else {
            Color::Black
        };
        let kind = match c.to_ascii_lowercase() {
            'k' => PieceKind::King,
            'a' => PieceKind::Advisor,
            'b' => PieceKind::Elephant,
            'n' => PieceKind::Knight,
            'r' => PieceKind::Rook,
            'c' => PieceKind::Cannon,
            'p' => PieceKind::Pawn,
            _ => return None,
        };
        Some(Self::new(color, kind))
    }

    pub const fn to_fen_char(self) -> char {
        let base = match self.kind() {
            PieceKind::King => b'k',
            PieceKind::Advisor => b'a',
            PieceKind::Elephant => b'b',
            PieceKind::Knight => b'n',
            PieceKind::Rook => b'r',
            PieceKind::Cannon => b'c',
            PieceKind::Pawn => b'p',
        };
        let c = match self.color() {
            Color::Red => base.to_ascii_uppercase(),
            Color::Black => base,
        };
        c as char
    }
}

/// Board square index `0..90` (`rank * 9 + file`).
/// `file` in `0..9` (`a..i`), `rank` in `0..10` (`0` = Red bottom, `9` = Black top).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Square(pub u8);

impl Square {
    #[inline]
    pub const fn new(file: u8, rank: u8) -> Option<Self> {
        if file < FILES && rank < RANKS {
            Some(Self(rank * FILES + file))
        } else {
            None
        }
    }

    #[inline]
    pub const fn from_index_unchecked(idx: u8) -> Self {
        Self(idx)
    }

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    #[inline]
    pub const fn file(self) -> u8 {
        self.0 % FILES
    }

    #[inline]
    pub const fn rank(self) -> u8 {
        self.0 / FILES
    }

    /// Transposed bit index `file * 10 + rank` used by `occ_file`.
    #[inline]
    pub const fn file_rot_index(self) -> usize {
        self.file() as usize * RANKS as usize + self.rank() as usize
    }

    /// Vertical mirror `(file, 9 - rank)` for symmetric Red/Black PST lookup.
    #[inline]
    pub const fn flip_vertical(self) -> Self {
        let f = self.file();
        let r = (RANKS - 1) - self.rank();
        Self(r * FILES + f)
    }

    /// Horizontal mirror `(8 - file, rank)` for palace king-bucket symmetry.
    #[inline]
    pub const fn flip_horizontal(self) -> Self {
        let f = (FILES - 1) - self.file();
        let r = self.rank();
        Self(r * FILES + f)
    }

    pub fn from_uci(s: &str) -> Option<Self> {
        let b = s.as_bytes();
        if b.len() != 2 {
            return None;
        }
        let file = b[0].to_ascii_lowercase().wrapping_sub(b'a');
        let rank = b[1].wrapping_sub(b'0');
        Self::new(file, rank)
    }

    pub fn to_uci(self) -> String {
        format!("{}{}", (b'a' + self.file()) as char, self.rank())
    }
}

impl fmt::Display for Square {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_uci())
    }
}

/// Compact 16-bit move encoding:
/// - bits `0..7`: `from` square (`0..90`)
/// - bits `7..14`: `to` square (`0..90`)
/// - bit `14`: capture flag
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Move(pub u16);

impl Move {
    pub const NONE: Move = Move(0);

    #[inline]
    pub const fn new(from: Square, to: Square, is_capture: bool) -> Self {
        let cap = if is_capture { 1u16 << 14 } else { 0 };
        Self((from.0 as u16) | ((to.0 as u16) << 7) | cap)
    }

    #[inline]
    pub const fn is_none(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn from_sq(self) -> Square {
        Square((self.0 & 0x7f) as u8)
    }

    #[inline]
    pub const fn to_sq(self) -> Square {
        Square(((self.0 >> 7) & 0x7f) as u8)
    }

    #[inline]
    pub const fn is_capture(self) -> bool {
        (self.0 & (1 << 14)) != 0
    }

    #[inline]
    pub const fn raw_without_flags(self) -> u16 {
        self.0 & 0x3fff
    }

    #[inline]
    pub const fn same_coords(self, other: Self) -> bool {
        self.raw_without_flags() == other.raw_without_flags() && !self.is_none()
    }

    pub fn from_uci(s: &str) -> Option<Self> {
        let trimmed = s.trim();
        if trimmed.len() != 4 {
            return None;
        }
        let from = Square::from_uci(&trimmed[0..2])?;
        let to = Square::from_uci(&trimmed[2..4])?;
        if from == to {
            return None;
        }
        Some(Self::new(from, to, false))
    }

    pub fn to_uci(self) -> String {
        if self.is_none() {
            return "(none)".to_string();
        }
        format!("{}{}", self.from_sq().to_uci(), self.to_sq().to_uci())
    }
}

impl fmt::Display for Move {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_uci())
    }
}
