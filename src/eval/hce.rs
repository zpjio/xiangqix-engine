//! Tapered Hand-Crafted Evaluation (HCE) for Xiangqi.
//!
//! All tables are indexed from Red's perspective (`rank 0` = Red bottom,
//! `rank 9` = Black top). Black pieces look up `sq.flip_vertical()`.

use crate::attacks::{knight_attacks, rook_attacks};
use crate::bitboard::FILE_MASKS;
use crate::eval::Evaluator;
use crate::position::Position;
use crate::types::{Color, Piece, PieceKind, Square, NUM_PIECES, NUM_PIECE_KINDS, NUM_SQUARES};

pub const MAX_PHASE: i32 = 32;

/// Phase contribution per piece kind: Rook=4, Knight=2, Cannon=2, others=0.
pub const PIECE_PHASE: [i32; NUM_PIECE_KINDS] = [
    0, // King
    0, // Advisor
    0, // Elephant
    2, // Knight
    4, // Rook
    2, // Cannon
    0, // Pawn
];

pub const MG_BASE_VALUE: [i32; NUM_PIECE_KINDS] = [
    0,   // King
    120, // Advisor
    125, // Elephant
    410, // Knight
    920, // Rook
    475, // Cannon
    70,  // Pawn
];

pub const EG_BASE_VALUE: [i32; NUM_PIECE_KINDS] = [
    0,   // King
    130, // Advisor
    135, // Elephant
    445, // Knight
    960, // Rook
    415, // Cannon
    115, // Pawn
];

/// Macro helper: defines a 10-rank × 9-file table written top-to-bottom (`rank 9` down to `rank 0`)
/// for readability, returning flat `[i32; 90]` indexed by `rank * 9 + file`.
#[rustfmt::skip]
const fn flip_rows(top_to_bottom: [i32; 90]) -> [i32; 90] {
    let mut out = [0i32; 90];
    let mut r = 0usize;
    while r < 10 {
        let mut f = 0usize;
        while f < 9 {
            out[r * 9 + f] = top_to_bottom[(9 - r) * 9 + f];
            f += 1;
        }
        r += 1;
    }
    out
}

#[rustfmt::skip]
const KING_PST: [i32; 90] = flip_rows([
    0,  0,  0,  0,  0,  0,  0,  0,  0,
    0,  0,  0,  0,  0,  0,  0,  0,  0,
    0,  0,  0,  0,  0,  0,  0,  0,  0,
    0,  0,  0,  0,  0,  0,  0,  0,  0,
    0,  0,  0,  0,  0,  0,  0,  0,  0,
    0,  0,  0,  0,  0,  0,  0,  0,  0,
    0,  0,  0,  0,  0,  0,  0,  0,  0,
    0,  0,  0,-10,-12,-10,  0,  0,  0,
    0,  0,  0, -2,  2, -2,  0,  0,  0,
    0,  0,  0,  4, 12,  4,  0,  0,  0,
]);

#[rustfmt::skip]
const ADVISOR_PST: [i32; 90] = flip_rows([
    0,  0,  0,  0,  0,  0,  0,  0,  0,
    0,  0,  0,  0,  0,  0,  0,  0,  0,
    0,  0,  0,  0,  0,  0,  0,  0,  0,
    0,  0,  0,  0,  0,  0,  0,  0,  0,
    0,  0,  0,  0,  0,  0,  0,  0,  0,
    0,  0,  0,  0,  0,  0,  0,  0,  0,
    0,  0,  0,  0,  0,  0,  0,  0,  0,
    0,  0,  0,  4,  0,  4,  0,  0,  0,
    0,  0,  0,  0, 14,  0,  0,  0,  0,
    0,  0,  0,  6,  0,  6,  0,  0,  0,
]);

#[rustfmt::skip]
const ELEPHANT_PST: [i32; 90] = flip_rows([
    0,  0,  0,  0,  0,  0,  0,  0,  0,
    0,  0,  0,  0,  0,  0,  0,  0,  0,
    0,  0,  0,  0,  0,  0,  0,  0,  0,
    0,  0,  0,  0,  0,  0,  0,  0,  0,
    0,  0,  0,  0,  0,  0,  0,  0,  0,
    0,  0, -2,  0,  0,  0, -2,  0,  0,
    0,  0,  0,  0,  0,  0,  0,  0,  0,
   -4,  0,  0,  0, 16,  0,  0,  0, -4,
    0,  0,  0,  0,  0,  0,  0,  0,  0,
    0,  0,  8,  0,  0,  0,  8,  0,  0,
]);

#[rustfmt::skip]
const KNIGHT_MG_PST: [i32; 90] = flip_rows([
    -6,  6, 12,  8, -4,  8, 12,  6, -6,
     0, 12, 24, 24, 14, 24, 24, 12,  0,
     4, 16, 28, 32, 26, 32, 28, 16,  4,
     2, 18, 22, 28, 28, 28, 22, 18,  2,
     0, 14, 20, 22, 20, 22, 20, 14,  0,
    -2, 10, 14, 16, 14, 16, 14, 10, -2,
    -4,  6, 10, 14, 12, 14, 10,  6, -4,
    -8,  2, 12, 10,  8, 10, 12,  2, -8,
   -10,  0,  4,  6,  0,  6,  4,  0,-10,
   -14,-10, -4,  0, -6,  0, -4,-10,-14,
]);

#[rustfmt::skip]
const KNIGHT_EG_PST: [i32; 90] = flip_rows([
    -4,  8, 14, 10,  0, 10, 14,  8, -4,
     2, 14, 24, 26, 18, 26, 24, 14,  2,
     6, 18, 26, 30, 28, 30, 26, 18,  6,
     4, 18, 24, 28, 28, 28, 24, 18,  4,
     2, 14, 20, 22, 22, 22, 20, 14,  2,
     0, 10, 14, 16, 16, 16, 14, 10,  0,
    -2,  6, 10, 14, 12, 14, 10,  6, -2,
    -6,  4, 10, 10,  8, 10, 10,  4, -6,
    -8,  0,  4,  6,  2,  6,  4,  0, -8,
   -12, -8, -4,  0, -4,  0, -4, -8,-12,
]);

#[rustfmt::skip]
const ROOK_MG_PST: [i32; 90] = flip_rows([
    10, 14, 10, 16,  6, 16, 10, 14, 10,
    14, 20, 18, 26, 14, 26, 18, 20, 14,
    10, 16, 14, 22, 12, 22, 14, 16, 10,
     8, 18, 16, 24, 16, 24, 16, 18,  8,
     6, 14, 14, 20, 14, 20, 14, 14,  6,
     4, 12, 12, 16, 12, 16, 12, 12,  4,
     0, 10,  8, 14,  8, 14,  8, 10,  0,
    -4,  4,  2, 10,  4, 10,  2,  4, -4,
    -2,  6,  4, 12,  4, 12,  4,  6, -2,
   -10,  4,  2, 12,  0, 12,  2,  4,-10,
]);

#[rustfmt::skip]
const ROOK_EG_PST: [i32; 90] = flip_rows([
    12, 16, 14, 20, 12, 20, 14, 16, 12,
    16, 22, 20, 28, 20, 28, 20, 22, 16,
    12, 18, 16, 24, 18, 24, 16, 18, 12,
    10, 18, 16, 24, 18, 24, 16, 18, 10,
     8, 14, 14, 20, 16, 20, 14, 14,  8,
     4, 12, 12, 16, 14, 16, 12, 12,  4,
     2,  8,  8, 14, 10, 14,  8,  8,  2,
     0,  4,  4, 10,  6, 10,  4,  4,  0,
     0,  6,  6, 12,  6, 12,  6,  6,  0,
    -4,  4,  4, 10,  4, 10,  4,  4, -4,
]);

#[rustfmt::skip]
const CANNON_MG_PST: [i32; 90] = flip_rows([
     4,  6,  4,  2,  6,  2,  4,  6,  4,
     2,  8,  6,  4,  8,  4,  6,  8,  2,
     4,  8, 10, 10, 14, 10, 10,  8,  4,
     2,  6,  8, 12, 14, 12,  8,  6,  2,
     0,  4,  6,  8, 16,  8,  6,  4,  0,
    -2,  2,  4,  8, 12,  8,  4,  2, -2,
    -2,  0,  4,  6, 10,  6,  4,  0, -2,
    -2,  6,  4, 10, 16, 10,  4,  6, -2,
    -4,  0,  2,  4,  6,  4,  2,  0, -4,
    -4, -2,  0,  4,  4,  4,  0, -2, -4,
]);

#[rustfmt::skip]
const CANNON_EG_PST: [i32; 90] = flip_rows([
     2,  4,  4,  2,  4,  2,  4,  4,  2,
     2,  6,  4,  4,  6,  4,  4,  6,  2,
     2,  6,  8,  8, 10,  8,  8,  6,  2,
     0,  4,  6, 10, 12, 10,  6,  4,  0,
     0,  2,  4,  8, 12,  8,  4,  2,  0,
    -2,  2,  4,  6, 10,  6,  4,  2, -2,
    -2,  0,  2,  4,  8,  4,  2,  0, -2,
    -2,  4,  2,  6, 10,  6,  2,  4, -2,
    -4,  0,  2,  2,  4,  2,  2,  0, -4,
    -6, -2,  0,  2,  2,  2,  0, -2, -6,
]);

#[rustfmt::skip]
const PAWN_MG_PST: [i32; 90] = flip_rows([
    12, 16, 22, 26, 28, 26, 22, 16, 12,
    24, 34, 46, 56, 60, 56, 46, 34, 24,
    24, 36, 48, 60, 68, 60, 48, 36, 24,
    18, 28, 36, 46, 52, 46, 36, 28, 18,
    12, 18, 26, 32, 36, 32, 26, 18, 12,
     2,  0, 12,  0, 16,  0, 12,  0,  2,
    -2,  0,  6,  0,  8,  0,  6,  0, -2,
     0,  0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,  0,
]);

#[rustfmt::skip]
const PAWN_EG_PST: [i32; 90] = flip_rows([
    18, 24, 32, 38, 40, 38, 32, 24, 18,
    36, 50, 66, 82, 90, 82, 66, 50, 36,
    36, 52, 70, 90,102, 90, 70, 52, 36,
    26, 40, 52, 68, 76, 68, 52, 40, 26,
    16, 26, 36, 44, 50, 44, 36, 26, 16,
     4,  0, 14,  0, 18,  0, 14,  0,  4,
    -2,  0,  6,  0,  8,  0,  6,  0, -2,
     0,  0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,  0,
]);

const fn build_pst_tables() -> (
    [[i32; NUM_SQUARES]; NUM_PIECES],
    [[i32; NUM_SQUARES]; NUM_PIECES],
) {
    let mg_kind = [
        KING_PST,
        ADVISOR_PST,
        ELEPHANT_PST,
        KNIGHT_MG_PST,
        ROOK_MG_PST,
        CANNON_MG_PST,
        PAWN_MG_PST,
    ];
    let eg_kind = [
        KING_PST,
        ADVISOR_PST,
        ELEPHANT_PST,
        KNIGHT_EG_PST,
        ROOK_EG_PST,
        CANNON_EG_PST,
        PAWN_EG_PST,
    ];

    let mut mg = [[0i32; NUM_SQUARES]; NUM_PIECES];
    let mut eg = [[0i32; NUM_SQUARES]; NUM_PIECES];

    let mut k = 0usize;
    while k < NUM_PIECE_KINDS {
        let mut sq = 0usize;
        while sq < NUM_SQUARES {
            let red_idx = k;
            let black_idx = 7 + k;
            let flipped_sq = Square::from_index_unchecked(sq as u8)
                .flip_vertical()
                .index();
            mg[red_idx][sq] = MG_BASE_VALUE[k] + mg_kind[k][sq];
            eg[red_idx][sq] = EG_BASE_VALUE[k] + eg_kind[k][sq];
            mg[black_idx][sq] = MG_BASE_VALUE[k] + mg_kind[k][flipped_sq];
            eg[black_idx][sq] = EG_BASE_VALUE[k] + eg_kind[k][flipped_sq];
            sq += 1;
        }
        k += 1;
    }
    (mg, eg)
}

const PST_PAIR: (
    [[i32; NUM_SQUARES]; NUM_PIECES],
    [[i32; NUM_SQUARES]; NUM_PIECES],
) = build_pst_tables();

pub const MG_PST: [[i32; NUM_SQUARES]; NUM_PIECES] = PST_PAIR.0;
pub const EG_PST: [[i32; NUM_SQUARES]; NUM_PIECES] = PST_PAIR.1;

#[inline]
pub const fn pst_mg(piece: Piece, sq: Square) -> i32 {
    MG_PST[piece.index()][sq.index()]
}

#[inline]
pub const fn pst_eg(piece: Piece, sq: Square) -> i32 {
    EG_PST[piece.index()][sq.index()]
}

#[derive(Clone, Debug, Default)]
pub struct HceEvaluator;

impl HceEvaluator {
    fn side_dynamic(pos: &Position, color: Color) -> (i32, i32) {
        let mut mg = 0i32;
        let mut eg = 0i32;
        let c = color.index();

        let advisors = pos.bb_pieces[Piece::new(color, PieceKind::Advisor).index()].count();
        let elephants = pos.bb_pieces[Piece::new(color, PieceKind::Elephant).index()].count();
        let rooks = pos.bb_pieces[Piece::new(color, PieceKind::Rook).index()];
        let cannons = pos.bb_pieces[Piece::new(color, PieceKind::Cannon).index()];
        let knights = pos.bb_pieces[Piece::new(color, PieceKind::Knight).index()];
        let pawns = pos.bb_pieces[Piece::new(color, PieceKind::Pawn).index()];

        let enemy = color.opposite();
        let opp_rooks = pos.bb_pieces[Piece::new(enemy, PieceKind::Rook).index()].count();
        let opp_cannons = pos.bb_pieces[Piece::new(enemy, PieceKind::Cannon).index()].count();

        // Full defense pair synergy
        if advisors == 2 {
            mg += 14;
            eg += 16;
        } else if advisors == 0 && (opp_rooks >= 1 || opp_cannons >= 2) {
            mg -= 26;
            eg -= 20;
        }
        if elephants == 2 {
            mg += 14;
            eg += 16;
        }

        // Cannon strength rises in crowded boards and softens in sparse endgames
        let total_pieces = pos.occ.count() as i32;
        let cannon_count = cannons.count() as i32;
        if cannon_count > 0 {
            let screen_adj = (total_pieces - 20) * 2;
            mg += cannon_count * screen_adj;
            eg += cannon_count * (screen_adj / 2);
        }

        // Rook mobility, open/semi-open file, and 7th-rank pressure
        let enemy_seventh_rank = if color == Color::Red { 7 } else { 2 };
        let own_colors = pos.bb_colors[c];
        for sq in rooks {
            let mob = (rook_attacks(sq, pos.occ, pos.occ_file) & !own_colors).count() as i32;
            mg += (mob - 6) * 3;
            eg += (mob - 6) * 4;

            let file_mask = FILE_MASKS[sq.file() as usize];
            if (pawns & file_mask).is_empty() {
                mg += 14;
                eg += 12;
            }
            if sq.rank() == enemy_seventh_rank {
                mg += 16;
                eg += 20;
            }
        }

        // Knight mobility & central outpost
        for sq in knights {
            let mob = (knight_attacks(sq, pos.occ) & !own_colors).count() as i32;
            mg += (mob - 4) * 4;
            eg += (mob - 4) * 4;
        }

        (mg, eg)
    }

    fn has_winning_material(pos: &Position) -> bool {
        for color in [Color::Red, Color::Black] {
            if pos.bb_pieces[Piece::new(color, PieceKind::Rook).index()].is_not_empty()
                || pos.bb_pieces[Piece::new(color, PieceKind::Knight).index()].is_not_empty()
                || pos.bb_pieces[Piece::new(color, PieceKind::Cannon).index()].is_not_empty()
                || pos.bb_pieces[Piece::new(color, PieceKind::Pawn).index()].is_not_empty()
            {
                return true;
            }
        }
        false
    }
}

impl Evaluator for HceEvaluator {
    fn evaluate(&self, pos: &Position) -> i32 {
        if !Self::has_winning_material(pos) {
            return 0;
        }

        let us = pos.side;
        let them = us.opposite();

        let (us_dyn_mg, us_dyn_eg) = Self::side_dynamic(pos, us);
        let (them_dyn_mg, them_dyn_eg) = Self::side_dynamic(pos, them);

        let mg = (pos.mg_pst[us.index()] - pos.mg_pst[them.index()]) + (us_dyn_mg - them_dyn_mg);
        let eg = (pos.eg_pst[us.index()] - pos.eg_pst[them.index()]) + (us_dyn_eg - them_dyn_eg);

        let phase = pos.phase.clamp(0, MAX_PHASE);
        let tapered = (mg * phase + eg * (MAX_PHASE - phase)) / MAX_PHASE;
        tapered + 10 // side-to-move tempo
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hce_startpos_is_near_tempo() {
        let pos = Position::startpos();
        let eval = HceEvaluator;
        assert_eq!(eval.evaluate(&pos), 10);
    }

    #[test]
    fn hce_vertical_symmetry_holds() {
        let eval = HceEvaluator;
        let red_fen = "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C2C4/9/RNBAKABNR w - - 0 1";
        let black_fen = "rnbakabnr/9/1c2c4/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR b - - 0 1";
        let p_red = Position::from_fen(red_fen).unwrap();
        let p_black = Position::from_fen(black_fen).unwrap();
        assert_eq!(eval.evaluate(&p_red), eval.evaluate(&p_black));
    }
}
