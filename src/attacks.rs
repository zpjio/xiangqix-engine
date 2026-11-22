//! Precomputed L1/L2-friendly Xiangqi attack and sliding tables.

use std::sync::LazyLock;

use crate::bitboard::{Bitboard, PALACE_MASK};
use crate::types::{Color, Square, FILES, NUM_SQUARES, RANKS};

pub struct AttackTables {
    pub king: [Bitboard; NUM_SQUARES],
    pub advisor: [Bitboard; NUM_SQUARES],
    pub pawn: [[Bitboard; NUM_SQUARES]; 2],
    pub pawn_rev: [[Bitboard; NUM_SQUARES]; 2],
    /// Forward elephant hops per square: `(eye_sq, dest_sq)`.
    pub elephant: [[(u8, u8); 4]; NUM_SQUARES],
    pub elephant_len: [u8; NUM_SQUARES],
    /// Forward knight legs per square: `(leg_sq, dest_bitboard_for_that_leg)`.
    pub knight: [[(u8, Bitboard); 4]; NUM_SQUARES],
    pub knight_len: [u8; NUM_SQUARES],
    /// Reverse knight attackers to square `sq`: `(diagonal_leg_sq, attacker_knight_bitboard)`.
    pub knight_rev: [[(u8, Bitboard); 4]; NUM_SQUARES],
    pub knight_rev_len: [u8; NUM_SQUARES],
    /// Rank sliding attacks indexed by `[file][9-bit rank_occ]`.
    pub rank_rook: [[u16; 512]; 9],
    pub rank_cannon_cap: [[u16; 512]; 9],
    /// File sliding attacks indexed by `[rank][10-bit file_occ]`.
    pub file_rook: [[u16; 1024]; 10],
    pub file_cannon_cap: [[u16; 1024]; 10],
    /// Expands a 10-bit file mask into file 0 of a standard `Bitboard`.
    pub file_expand: [Bitboard; 1024],
}

pub static TABLES: LazyLock<AttackTables> = LazyLock::new(AttackTables::init);

fn slide_line(pos: usize, len: usize, occ_mask: usize, cannon_capture: bool) -> u16 {
    let mut out = 0u16;
    for dir in [-1isize, 1isize] {
        let mut jumped = false;
        let mut cur = pos as isize + dir;
        while cur >= 0 && cur < len as isize {
            let bit = 1usize << (cur as usize);
            let occupied = (occ_mask & bit) != 0;
            if !cannon_capture {
                out |= bit as u16;
                if occupied {
                    break;
                }
            } else if !jumped {
                if occupied {
                    jumped = true;
                }
            } else if occupied {
                out |= bit as u16;
                break;
            }
            cur += dir;
        }
    }
    out
}

impl AttackTables {
    fn init() -> Self {
        let mut t = Self {
            king: [Bitboard::EMPTY; NUM_SQUARES],
            advisor: [Bitboard::EMPTY; NUM_SQUARES],
            pawn: [[Bitboard::EMPTY; NUM_SQUARES]; 2],
            pawn_rev: [[Bitboard::EMPTY; NUM_SQUARES]; 2],
            elephant: [[(0, 0); 4]; NUM_SQUARES],
            elephant_len: [0; NUM_SQUARES],
            knight: [[(0, Bitboard::EMPTY); 4]; NUM_SQUARES],
            knight_len: [0; NUM_SQUARES],
            knight_rev: [[(0, Bitboard::EMPTY); 4]; NUM_SQUARES],
            knight_rev_len: [0; NUM_SQUARES],
            rank_rook: [[0; 512]; 9],
            rank_cannon_cap: [[0; 512]; 9],
            file_rook: [[0; 1024]; 10],
            file_cannon_cap: [[0; 1024]; 10],
            file_expand: [Bitboard::EMPTY; 1024],
        };

        for (m, dst) in t.file_expand.iter_mut().enumerate() {
            let mut bb = 0u128;
            for r in 0..RANKS {
                if (m & (1usize << r)) != 0 {
                    bb |= 1u128 << (r as u32 * FILES as u32);
                }
            }
            *dst = Bitboard(bb);
        }

        for f in 0..FILES as usize {
            for occ in 0..512usize {
                t.rank_rook[f][occ] = slide_line(f, FILES as usize, occ, false);
                t.rank_cannon_cap[f][occ] = slide_line(f, FILES as usize, occ, true);
            }
        }
        for r in 0..RANKS as usize {
            for occ in 0..1024usize {
                t.file_rook[r][occ] = slide_line(r, RANKS as usize, occ, false);
                t.file_cannon_cap[r][occ] = slide_line(r, RANKS as usize, occ, true);
            }
        }

        for rank in 0..RANKS {
            for file in 0..FILES {
                let sq = Square::new(file, rank).unwrap();
                let idx = sq.index();
                let f = file as i8;
                let r = rank as i8;

                // King & Advisor (palace bounds per color)
                for color in [Color::Red, Color::Black] {
                    let palace = PALACE_MASK[color.index()];
                    if palace.contains(sq) {
                        for (df, dr) in [(1i8, 0), (-1, 0), (0, 1), (0, -1)] {
                            if let Some(to) = offset_sq(f, r, df, dr) {
                                if palace.contains(to) {
                                    t.king[idx].set_bit(to);
                                }
                            }
                        }
                        for (df, dr) in [(1i8, 1), (1, -1), (-1, 1), (-1, -1)] {
                            if let Some(to) = offset_sq(f, r, df, dr) {
                                if palace.contains(to) {
                                    t.advisor[idx].set_bit(to);
                                }
                            }
                        }
                    }
                }

                // Pawn forward + side after crossing river
                for color in [Color::Red, Color::Black] {
                    let fwd = match color {
                        Color::Red => 1i8,
                        Color::Black => -1i8,
                    };
                    if let Some(to) = offset_sq(f, r, 0, fwd) {
                        t.pawn[color.index()][idx].set_bit(to);
                    }
                    let crossed = match color {
                        Color::Red => rank >= 5,
                        Color::Black => rank <= 4,
                    };
                    if crossed {
                        for df in [-1i8, 1] {
                            if let Some(to) = offset_sq(f, r, df, 0) {
                                t.pawn[color.index()][idx].set_bit(to);
                            }
                        }
                    }
                }

                // Elephant (restricted to own half of river)
                let mut elen = 0usize;
                for (df, dr) in [(2i8, 2), (2, -2), (-2, 2), (-2, -2)] {
                    let Some(eye) = offset_sq(f, r, df / 2, dr / 2) else {
                        continue;
                    };
                    let Some(to) = offset_sq(f, r, df, dr) else {
                        continue;
                    };
                    let same_half = (rank <= 4 && to.rank() <= 4) || (rank >= 5 && to.rank() >= 5);
                    if same_half {
                        t.elephant[idx][elen] = (eye.0, to.0);
                        elen += 1;
                    }
                }
                t.elephant_len[idx] = elen as u8;

                // Forward knight hops grouped by orthogonal leg
                let knight_hops = [
                    ((0i8, 1i8), [(-1i8, 2i8), (1, 2)]),
                    ((0, -1), [(-1, -2), (1, -2)]),
                    ((1, 0), [(2, -1), (2, 1)]),
                    ((-1, 0), [(-2, -1), (-2, 1)]),
                ];
                let mut klen = 0usize;
                for ((ldf, ldr), dests) in knight_hops {
                    let Some(leg) = offset_sq(f, r, ldf, ldr) else {
                        continue;
                    };
                    let mut bb = Bitboard::EMPTY;
                    for (df, dr) in dests {
                        if let Some(to) = offset_sq(f, r, df, dr) {
                            bb.set_bit(to);
                        }
                    }
                    if bb.is_not_empty() {
                        t.knight[idx][klen] = (leg.0, bb);
                        klen += 1;
                    }
                }
                t.knight_len[idx] = klen as u8;

                // Reverse knight attacks grouped by diagonal leg relative to target square
                let rev_knight_hops = [
                    ((1i8, 1i8), [(2i8, 1i8), (1, 2)]),
                    ((1, -1), [(2, -1), (1, -2)]),
                    ((-1, 1), [(-2, 1), (-1, 2)]),
                    ((-1, -1), [(-2, -1), (-1, -2)]),
                ];
                let mut krlen = 0usize;
                for ((ldf, ldr), srcs) in rev_knight_hops {
                    let Some(leg) = offset_sq(f, r, ldf, ldr) else {
                        continue;
                    };
                    let mut bb = Bitboard::EMPTY;
                    for (df, dr) in srcs {
                        if let Some(src) = offset_sq(f, r, df, dr) {
                            bb.set_bit(src);
                        }
                    }
                    if bb.is_not_empty() {
                        t.knight_rev[idx][krlen] = (leg.0, bb);
                        krlen += 1;
                    }
                }
                t.knight_rev_len[idx] = krlen as u8;
            }
        }

        // Exact inverse of forward pawn attacks (handles river asymmetry cleanly)
        for color in [Color::Red, Color::Black] {
            for from_idx in 0..NUM_SQUARES {
                let from_sq = Square::from_index_unchecked(from_idx as u8);
                for dest_sq in t.pawn[color.index()][from_idx] {
                    t.pawn_rev[color.index()][dest_sq.index()].set_bit(from_sq);
                }
            }
        }

        t
    }
}

#[inline]
fn offset_sq(file: i8, rank: i8, df: i8, dr: i8) -> Option<Square> {
    let nf = file + df;
    let nr = rank + dr;
    if nf >= 0 && nr >= 0 {
        Square::new(nf as u8, nr as u8)
    } else {
        None
    }
}

#[inline]
pub fn rook_attacks(sq: Square, occ: Bitboard, occ_file: Bitboard) -> Bitboard {
    let t = &*TABLES;
    let r = sq.rank() as usize;
    let f = sq.file() as usize;
    let rank_shift = (r * FILES as usize) as u32;
    let rank_occ = ((occ.0 >> rank_shift) & 0x1ff) as usize;
    let rank_mask = (t.rank_rook[f][rank_occ] as u128) << rank_shift;

    let file_shift = (f * RANKS as usize) as u32;
    let file_occ = ((occ_file.0 >> file_shift) & 0x3ff) as usize;
    let file_mask = t.file_expand[t.file_rook[r][file_occ] as usize].0 << f;

    Bitboard(rank_mask | file_mask)
}

#[inline]
pub fn cannon_capture_attacks(sq: Square, occ: Bitboard, occ_file: Bitboard) -> Bitboard {
    let t = &*TABLES;
    let r = sq.rank() as usize;
    let f = sq.file() as usize;
    let rank_shift = (r * FILES as usize) as u32;
    let rank_occ = ((occ.0 >> rank_shift) & 0x1ff) as usize;
    let rank_mask = (t.rank_cannon_cap[f][rank_occ] as u128) << rank_shift;

    let file_shift = (f * RANKS as usize) as u32;
    let file_occ = ((occ_file.0 >> file_shift) & 0x3ff) as usize;
    let file_mask = t.file_expand[t.file_cannon_cap[r][file_occ] as usize].0 << f;

    Bitboard(rank_mask | file_mask)
}

#[inline]
pub fn knight_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    let t = &*TABLES;
    let idx = sq.index();
    let len = t.knight_len[idx] as usize;
    let mut out = Bitboard::EMPTY;
    for &(leg, dests) in t.knight[idx].iter().take(len) {
        if !occ.contains(Square::from_index_unchecked(leg)) {
            out |= dests;
        }
    }
    out
}

#[inline]
pub fn knight_attackers_to(sq: Square, occ: Bitboard) -> Bitboard {
    let t = &*TABLES;
    let idx = sq.index();
    let len = t.knight_rev_len[idx] as usize;
    let mut out = Bitboard::EMPTY;
    for &(leg, srcs) in t.knight_rev[idx].iter().take(len) {
        if !occ.contains(Square::from_index_unchecked(leg)) {
            out |= srcs;
        }
    }
    out
}

#[inline]
pub fn elephant_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    let t = &*TABLES;
    let idx = sq.index();
    let len = t.elephant_len[idx] as usize;
    let mut out = Bitboard::EMPTY;
    for &(eye, dest) in t.elephant[idx].iter().take(len) {
        if !occ.contains(Square::from_index_unchecked(eye)) {
            out.set_bit(Square::from_index_unchecked(dest));
        }
    }
    out
}

#[inline]
pub fn king_attacks(sq: Square) -> Bitboard {
    TABLES.king[sq.index()]
}

#[inline]
pub fn advisor_attacks(sq: Square) -> Bitboard {
    TABLES.advisor[sq.index()]
}

#[inline]
pub fn pawn_attacks(color: Color, sq: Square) -> Bitboard {
    TABLES.pawn[color.index()][sq.index()]
}

#[inline]
pub fn pawn_attackers_to(sq: Square, by: Color) -> Bitboard {
    TABLES.pawn_rev[by.index()][sq.index()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn knight_reverse_matches_forward_attacks() {
        let occ = Bitboard(0x1234_5678_9abc_def0_1122_3344) & Bitboard::ALL;
        for target_idx in 0..NUM_SQUARES {
            let target = Square::from_index_unchecked(target_idx as u8);
            let rev = knight_attackers_to(target, occ);
            for src_idx in 0..NUM_SQUARES {
                let src = Square::from_index_unchecked(src_idx as u8);
                let fwd_hits = knight_attacks(src, occ).contains(target);
                assert_eq!(rev.contains(src), fwd_hits, "src={src} target={target}");
            }
        }
    }

    #[test]
    fn pawn_reverse_matches_forward_attacks() {
        for color in [Color::Red, Color::Black] {
            for target_idx in 0..NUM_SQUARES {
                let target = Square::from_index_unchecked(target_idx as u8);
                let rev = pawn_attackers_to(target, color);
                for src_idx in 0..NUM_SQUARES {
                    let src = Square::from_index_unchecked(src_idx as u8);
                    let fwd_hits = pawn_attacks(color, src).contains(target);
                    assert_eq!(
                        rev.contains(src),
                        fwd_hits,
                        "color={color:?} src={src} target={target}"
                    );
                }
            }
        }
    }
}
