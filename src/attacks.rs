//! Precomputed L1/L2-friendly Xiangqi attack and sliding tables.

use crate::bitboard::{Bitboard, FILE_MASKS, PALACE_MASK, RANK_MASKS};
use crate::types::{Color, Square, FILES, NUM_SQUARES, RANKS};

pub struct AttackTables {
    pub king: [Bitboard; NUM_SQUARES],
    pub king_cross: [Bitboard; NUM_SQUARES],
    pub king_pin_candidates: [Bitboard; NUM_SQUARES],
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
    pub rank_cannon_threat: [[u16; 512]; 9],
    /// File sliding attacks indexed by `[rank][10-bit file_occ]`.
    pub file_rook: [[u16; 1024]; 10],
    pub file_cannon_cap: [[u16; 1024]; 10],
    pub file_cannon_threat: [[u16; 1024]; 10],
    /// Expands a 10-bit file mask into file 0 of a standard `Bitboard`.
    pub file_expand: [Bitboard; 1024],
}

pub static TABLES: AttackTables = AttackTables::init();

#[derive(Clone, Copy)]
enum SlideMode {
    Rook,
    CannonCapture,
    CannonThreat,
}

const fn slide_line(pos: usize, len: usize, occ_mask: usize, mode: SlideMode) -> u16 {
    const DIRS: [isize; 2] = [-1, 1];
    let mut out = 0u16;
    let mut d = 0usize;
    while d < 2 {
        let dir = DIRS[d];
        let mut jumped = false;
        let mut cur = pos as isize + dir;
        while cur >= 0 && cur < len as isize {
            let bit = 1usize << (cur as usize);
            let occupied = (occ_mask & bit) != 0;
            match mode {
                SlideMode::Rook => {
                    out |= bit as u16;
                    if occupied {
                        break;
                    }
                }
                SlideMode::CannonCapture => {
                    if !jumped {
                        if occupied {
                            jumped = true;
                        }
                    } else if occupied {
                        out |= bit as u16;
                        break;
                    }
                }
                SlideMode::CannonThreat => {
                    if !jumped {
                        if occupied {
                            jumped = true;
                        }
                    } else {
                        out |= bit as u16;
                        if occupied {
                            break;
                        }
                    }
                }
            }
            cur += dir;
        }
        d += 1;
    }
    out
}

impl AttackTables {
    const fn init() -> Self {
        type KnightHop = ((i8, i8), [(i8, i8); 2]);
        const COLORS: [Color; 2] = [Color::Red, Color::Black];
        const KING_STEPS: [(i8, i8); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
        const ADV_STEPS: [(i8, i8); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
        const ELEPHANT_STEPS: [(i8, i8); 4] = [(2, 2), (2, -2), (-2, 2), (-2, -2)];
        const KNIGHT_HOPS: [KnightHop; 4] = [
            ((0, 1), [(-1, 2), (1, 2)]),
            ((0, -1), [(-1, -2), (1, -2)]),
            ((1, 0), [(2, -1), (2, 1)]),
            ((-1, 0), [(-2, -1), (-2, 1)]),
        ];
        const REV_KNIGHT_HOPS: [KnightHop; 4] = [
            ((1, 1), [(2, 1), (1, 2)]),
            ((1, -1), [(2, -1), (1, -2)]),
            ((-1, 1), [(-2, 1), (-1, 2)]),
            ((-1, -1), [(-2, -1), (-1, -2)]),
        ];

        let mut t = Self {
            king: [Bitboard::EMPTY; NUM_SQUARES],
            king_cross: [Bitboard::EMPTY; NUM_SQUARES],
            king_pin_candidates: [Bitboard::EMPTY; NUM_SQUARES],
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
            rank_cannon_threat: [[0; 512]; 9],
            file_rook: [[0; 1024]; 10],
            file_cannon_cap: [[0; 1024]; 10],
            file_cannon_threat: [[0; 1024]; 10],
            file_expand: [Bitboard::EMPTY; 1024],
        };

        let mut m = 0usize;
        while m < 1024 {
            let mut bb = 0u128;
            let mut r = 0u8;
            while r < RANKS {
                if (m & (1usize << r)) != 0 {
                    bb |= 1u128 << (r as u32 * FILES as u32);
                }
                r += 1;
            }
            t.file_expand[m] = Bitboard(bb);
            m += 1;
        }

        let mut f = 0usize;
        while f < FILES as usize {
            let mut occ = 0usize;
            while occ < 512 {
                t.rank_rook[f][occ] = slide_line(f, FILES as usize, occ, SlideMode::Rook);
                t.rank_cannon_cap[f][occ] =
                    slide_line(f, FILES as usize, occ, SlideMode::CannonCapture);
                t.rank_cannon_threat[f][occ] =
                    slide_line(f, FILES as usize, occ, SlideMode::CannonThreat);
                occ += 1;
            }
            f += 1;
        }
        let mut r = 0usize;
        while r < RANKS as usize {
            let mut occ = 0usize;
            while occ < 1024 {
                t.file_rook[r][occ] = slide_line(r, RANKS as usize, occ, SlideMode::Rook);
                t.file_cannon_cap[r][occ] =
                    slide_line(r, RANKS as usize, occ, SlideMode::CannonCapture);
                t.file_cannon_threat[r][occ] =
                    slide_line(r, RANKS as usize, occ, SlideMode::CannonThreat);
                occ += 1;
            }
            r += 1;
        }

        let mut rank = 0u8;
        while rank < RANKS {
            let mut file = 0u8;
            while file < FILES {
                let sq = Square::from_index_unchecked(rank * FILES + file);
                let idx = sq.index();
                let f_i = file as i8;
                let r_i = rank as i8;

                // King & Advisor (palace bounds per color)
                let mut ci = 0usize;
                while ci < 2 {
                    let color = COLORS[ci];
                    let palace = PALACE_MASK[color.index()];
                    if palace.contains(sq) {
                        let mut si = 0usize;
                        while si < 4 {
                            let (df, dr) = KING_STEPS[si];
                            if let Some(to) = offset_sq(f_i, r_i, df, dr) {
                                if palace.contains(to) {
                                    t.king[idx].set_bit(to);
                                }
                            }
                            let (adf, adr) = ADV_STEPS[si];
                            if let Some(to) = offset_sq(f_i, r_i, adf, adr) {
                                if palace.contains(to) {
                                    t.advisor[idx].set_bit(to);
                                }
                            }
                            si += 1;
                        }
                    }
                    ci += 1;
                }

                // Pawn forward + side after crossing river
                let mut ci = 0usize;
                while ci < 2 {
                    let color = COLORS[ci];
                    let fwd = match color {
                        Color::Red => 1i8,
                        Color::Black => -1i8,
                    };
                    if let Some(to) = offset_sq(f_i, r_i, 0, fwd) {
                        t.pawn[color.index()][idx].set_bit(to);
                    }
                    let crossed = match color {
                        Color::Red => rank >= 5,
                        Color::Black => rank <= 4,
                    };
                    if crossed {
                        if let Some(to) = offset_sq(f_i, r_i, -1, 0) {
                            t.pawn[color.index()][idx].set_bit(to);
                        }
                        if let Some(to) = offset_sq(f_i, r_i, 1, 0) {
                            t.pawn[color.index()][idx].set_bit(to);
                        }
                    }
                    ci += 1;
                }

                // Elephant (restricted to own half of river)
                let mut elen = 0usize;
                let mut ei = 0usize;
                while ei < 4 {
                    let (df, dr) = ELEPHANT_STEPS[ei];
                    if let Some(eye) = offset_sq(f_i, r_i, df / 2, dr / 2) {
                        if let Some(to) = offset_sq(f_i, r_i, df, dr) {
                            let same_half =
                                (rank <= 4 && to.rank() <= 4) || (rank >= 5 && to.rank() >= 5);
                            if same_half {
                                t.elephant[idx][elen] = (eye.0, to.0);
                                elen += 1;
                            }
                        }
                    }
                    ei += 1;
                }
                t.elephant_len[idx] = elen as u8;

                // Forward knight hops grouped by orthogonal leg
                let mut klen = 0usize;
                let mut ki = 0usize;
                while ki < 4 {
                    let ((ldf, ldr), dests) = KNIGHT_HOPS[ki];
                    if let Some(leg) = offset_sq(f_i, r_i, ldf, ldr) {
                        let mut bb = Bitboard::EMPTY;
                        let mut di = 0usize;
                        while di < 2 {
                            let (df, dr) = dests[di];
                            if let Some(to) = offset_sq(f_i, r_i, df, dr) {
                                bb.set_bit(to);
                            }
                            di += 1;
                        }
                        if bb.is_not_empty() {
                            t.knight[idx][klen] = (leg.0, bb);
                            klen += 1;
                        }
                    }
                    ki += 1;
                }
                t.knight_len[idx] = klen as u8;

                // Reverse knight attacks grouped by diagonal leg relative to target square
                let mut krlen = 0usize;
                let mut kri = 0usize;
                while kri < 4 {
                    let ((ldf, ldr), srcs) = REV_KNIGHT_HOPS[kri];
                    if let Some(leg) = offset_sq(f_i, r_i, ldf, ldr) {
                        let mut bb = Bitboard::EMPTY;
                        let mut si = 0usize;
                        while si < 2 {
                            let (df, dr) = srcs[si];
                            if let Some(src) = offset_sq(f_i, r_i, df, dr) {
                                bb.set_bit(src);
                            }
                            si += 1;
                        }
                        if bb.is_not_empty() {
                            t.knight_rev[idx][krlen] = (leg.0, bb);
                            krlen += 1;
                        }
                    }
                    kri += 1;
                }
                t.knight_rev_len[idx] = krlen as u8;

                // King orthogonal cross + all board-valid diagonal neighbors (Knight legs, unconstrained by palace)
                let cross = RANK_MASKS[rank as usize].0 | FILE_MASKS[file as usize].0;
                t.king_cross[idx] = Bitboard(cross);
                let mut diag_legs = Bitboard::EMPTY;
                let mut di = 0usize;
                while di < 4 {
                    let (df, dr) = ADV_STEPS[di];
                    if let Some(leg) = offset_sq(f_i, r_i, df, dr) {
                        diag_legs.set_bit(leg);
                    }
                    di += 1;
                }
                t.king_pin_candidates[idx] = Bitboard(cross | diag_legs.0);

                file += 1;
            }
            rank += 1;
        }

        // Exact inverse of forward pawn attacks (handles river asymmetry cleanly)
        let mut ci = 0usize;
        while ci < 2 {
            let color = COLORS[ci];
            let c_idx = color.index();
            let mut from_idx = 0usize;
            while from_idx < NUM_SQUARES {
                let from_sq = Square::from_index_unchecked(from_idx as u8);
                let mut dest_idx = 0usize;
                while dest_idx < NUM_SQUARES {
                    let dest_sq = Square::from_index_unchecked(dest_idx as u8);
                    if t.pawn[c_idx][from_idx].contains(dest_sq) {
                        t.pawn_rev[c_idx][dest_idx].set_bit(from_sq);
                    }
                    dest_idx += 1;
                }
                from_idx += 1;
            }
            ci += 1;
        }

        t
    }
}

#[inline]
const fn offset_sq(file: i8, rank: i8, df: i8, dr: i8) -> Option<Square> {
    let nf = file + df;
    let nr = rank + dr;
    if nf >= 0 && nr >= 0 {
        Square::new(nf as u8, nr as u8)
    } else {
        None
    }
}

#[inline]
fn sliding_attacks(
    sq: Square,
    occ: Bitboard,
    occ_file: Bitboard,
    rank_table: &[[u16; 512]; 9],
    file_table: &[[u16; 1024]; 10],
) -> Bitboard {
    let t = &TABLES;
    let r = sq.rank() as usize;
    let f = sq.file() as usize;
    let rank_shift = (r * FILES as usize) as u32;
    let rank_occ = ((occ.0 >> rank_shift) & 0x1ff) as usize;
    let rank_mask = (rank_table[f][rank_occ] as u128) << rank_shift;

    let file_shift = (f * RANKS as usize) as u32;
    let file_occ = ((occ_file.0 >> file_shift) & 0x3ff) as usize;
    let file_mask = t.file_expand[file_table[r][file_occ] as usize].0 << f;

    Bitboard(rank_mask | file_mask)
}

#[inline]
pub fn rook_attacks(sq: Square, occ: Bitboard, occ_file: Bitboard) -> Bitboard {
    let t = &TABLES;
    sliding_attacks(sq, occ, occ_file, &t.rank_rook, &t.file_rook)
}

#[inline]
pub fn cannon_capture_attacks(sq: Square, occ: Bitboard, occ_file: Bitboard) -> Bitboard {
    let t = &TABLES;
    sliding_attacks(sq, occ, occ_file, &t.rank_cannon_cap, &t.file_cannon_cap)
}

/// Forward cannon attack threats including empty squares behind a screen up to first blocker.
#[inline]
pub fn cannon_threat_attacks(sq: Square, occ: Bitboard, occ_file: Bitboard) -> Bitboard {
    let t = &TABLES;
    sliding_attacks(
        sq,
        occ,
        occ_file,
        &t.rank_cannon_threat,
        &t.file_cannon_threat,
    )
}

#[inline]
pub fn knight_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    let t = &TABLES;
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
    let t = &TABLES;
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
    let t = &TABLES;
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

#[inline]
pub fn king_cross_mask(sq: Square) -> Bitboard {
    TABLES.king_cross[sq.index()]
}

#[inline]
pub fn king_pin_candidates(sq: Square) -> Bitboard {
    TABLES.king_pin_candidates[sq.index()]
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
