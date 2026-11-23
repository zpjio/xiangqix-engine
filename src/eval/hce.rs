//! Parameterized Tapered Hand-Crafted Evaluation (HCE) & Texel Feature Extractor for Xiangqi.
//!
//! All tables are indexed from Red's perspective (`rank 0` = Red bottom,
//! `rank 9` = Black top). Black pieces look up `sq.flip_vertical()`.

use crate::attacks::{cannon_capture_attacks, knight_attacks, rook_attacks};
use crate::bitboard::{Bitboard, BLACK_HALF, FILE_MASKS, PALACE_MASK, RED_HALF};
use crate::eval::Evaluator;
use crate::position::Position;
use crate::types::{Color, Piece, PieceKind, Square, NUM_PIECES, NUM_PIECE_KINDS, NUM_SQUARES};

pub const MAX_PHASE: i32 = 32;
pub const NUM_HCE_FEATURES: usize = 20;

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

/// Tunable linear HCE parameter set (20 MG/EG feature pairs + side-to-move tempo).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HceParams {
    pub mg: [i32; NUM_HCE_FEATURES],
    pub eg: [i32; NUM_HCE_FEATURES],
    pub tempo: i32,
}

pub const DEFAULT_PARAMS: HceParams = HceParams {
    mg: [
        120, // 0: Advisor material
        125, // 1: Elephant material
        410, // 2: Knight material
        920, // 3: Rook material
        475, // 4: Cannon material
        70,  // 5: Pawn material
        14,  // 6: Full advisor pair
        -26, // 7: No advisors vs rooks/cannons penalty
        14,  // 8: Full elephant pair
        2,   // 9: Cannon crowded-board adjustment
        3,   // 10: Rook mobility
        14,  // 11: Rook on open/semi-open file (no own pawns)
        16,  // 12: Rook on enemy 7th rank
        18,  // 13: Connected rooks
        4,   // 14: Knight mobility
        2,   // 15: Cannon mobility
        85,  // 16: Hollow cannon (空头炮)
        28,  // 17: Central cannon (当头炮)
        16,  // 18: Connected crossed-river pawns (过河连兵)
        6,   // 19: Palace attack synergy (九宫攻防)
    ],
    eg: [
        130, // 0: Advisor material
        135, // 1: Elephant material
        445, // 2: Knight material
        960, // 3: Rook material
        415, // 4: Cannon material
        115, // 5: Pawn material
        16,  // 6: Full advisor pair
        -20, // 7: No advisors penalty
        16,  // 8: Full elephant pair
        1,   // 9: Cannon crowded-board adjustment
        4,   // 10: Rook mobility
        12,  // 11: Rook on open/semi-open file
        20,  // 12: Rook on enemy 7th rank
        22,  // 13: Connected rooks
        4,   // 14: Knight mobility
        2,   // 15: Cannon mobility
        55,  // 16: Hollow cannon
        14,  // 17: Central cannon
        24,  // 18: Connected crossed-river pawns
        4,   // 19: Palace attack synergy
    ],
    tempo: 10,
};

#[derive(Clone, Debug)]
pub struct EvalFeatures {
    pub pst_mg_diff: i32,
    pub pst_eg_diff: i32,
    pub feats: [i32; NUM_HCE_FEATURES],
    pub phase: i32,
    pub scale_12: i32,
}

/// Helper: defines a 10-rank × 9-file table written top-to-bottom (`rank 9` down to `rank 0`)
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

#[derive(Clone, Copy)]
struct SideSummary {
    mat: crate::endgame::EndgameMaterial,
    feats: [i32; NUM_HCE_FEATURES],
}

#[inline]
fn side_summary(pos: &Position, color: Color) -> SideSummary {
    let mut feats = [0i32; NUM_HCE_FEATURES];
    let c = color.index();
    let enemy = color.opposite();

    let advisors_bb = pos.bb_pieces[Piece::new(color, PieceKind::Advisor).index()];
    let elephants_bb = pos.bb_pieces[Piece::new(color, PieceKind::Elephant).index()];
    let knights_bb = pos.bb_pieces[Piece::new(color, PieceKind::Knight).index()];
    let rooks_bb = pos.bb_pieces[Piece::new(color, PieceKind::Rook).index()];
    let cannons_bb = pos.bb_pieces[Piece::new(color, PieceKind::Cannon).index()];
    let pawns_bb = pos.bb_pieces[Piece::new(color, PieceKind::Pawn).index()];

    let advisors = advisors_bb.count() as i32;
    let elephants = elephants_bb.count() as i32;
    let knights = knights_bb.count() as i32;
    let rooks = rooks_bb.count() as i32;
    let cannons = cannons_bb.count() as i32;
    let pawns = pawns_bb.count() as i32;

    feats[0] = advisors;
    feats[1] = elephants;
    feats[2] = knights;
    feats[3] = rooks;
    feats[4] = cannons;
    feats[5] = pawns;

    let opp_advisors = pos.bb_pieces[Piece::new(enemy, PieceKind::Advisor).index()].count() as i32;
    let opp_rooks = pos.bb_pieces[Piece::new(enemy, PieceKind::Rook).index()].count() as i32;
    let opp_cannons = pos.bb_pieces[Piece::new(enemy, PieceKind::Cannon).index()].count() as i32;

    if advisors == 2 {
        feats[6] = 1;
    } else if advisors == 0 && (opp_rooks >= 1 || opp_cannons >= 2) {
        feats[7] = 1;
    }
    if elephants == 2 {
        feats[8] = 1;
    }

    let total_pieces = pos.occ.count() as i32;
    if cannons > 0 {
        feats[9] = cannons * (total_pieces - 20);
    }

    let own_colors = pos.bb_colors[c];
    let enemy_palace = PALACE_MASK[enemy.index()];
    let ek_sq = pos.king_sq[enemy.index()];
    let ek_file = ek_sq.file() as usize;
    let ek_rank = ek_sq.rank();
    let enemy_seventh_rank = if color == Color::Red { 7 } else { 2 };

    let mut palace_attackers = 0i32;

    // Rooks: mobility, semi-open file, 7th rank, connected rooks, palace attack
    let mut connected_rooks = false;
    for sq in rooks_bb {
        let att = rook_attacks(sq, pos.occ, pos.occ_file);
        let mob = (att & !own_colors).count() as i32;
        feats[10] += mob - 6;

        let file_mask = FILE_MASKS[sq.file() as usize];
        if (pawns_bb & file_mask).is_empty() {
            feats[11] += 1;
        }
        if sq.rank() == enemy_seventh_rank {
            feats[12] += 1;
        }
        if rooks >= 2 && (att & (rooks_bb & !Bitboard::from_sq(sq))).is_not_empty() {
            connected_rooks = true;
        }
        if (att & enemy_palace).is_not_empty() {
            palace_attackers += 1;
        }
    }
    if connected_rooks {
        feats[13] = 1;
    }

    // Knights: mobility + palace attack
    for sq in knights_bb {
        let att = knight_attacks(sq, pos.occ);
        let mob = (att & !own_colors).count() as i32;
        feats[14] += mob - 4;
        if (att & enemy_palace).is_not_empty() {
            palace_attackers += 1;
        }
    }

    // Cannons: mobility, hollow/central cannon alignment, palace attack
    let empty = !pos.occ;
    let file_bits = ((pos.occ_file.0 >> (ek_file * 10)) & 0x3ff) as u32;
    for sq in cannons_bb {
        let slide = rook_attacks(sq, pos.occ, pos.occ_file);
        let cap = cannon_capture_attacks(sq, pos.occ, pos.occ_file);
        let mob = (slide & empty).count() as i32;
        feats[15] += mob - 5;

        if sq.file() as usize == ek_file {
            let lo = sq.rank().min(ek_rank);
            let hi = sq.rank().max(ek_rank);
            let between_mask = ((1u32 << hi) - 1) & !((1u32 << (lo + 1)) - 1);
            let blockers = (file_bits & between_mask).count_ones();
            if blockers == 0 {
                feats[16] += 1;
            } else if blockers == 1 {
                feats[17] += 1;
            }
        }
        if ((cap | (slide & empty)) & enemy_palace).is_not_empty() {
            palace_attackers += 1;
        }
    }

    // Crossed-river & horizontally connected pawns (过河连兵)
    let (crossed_mask, back_rank_mask) = match color {
        Color::Red => (BLACK_HALF, crate::bitboard::RANK_MASKS[9]),
        Color::Black => (RED_HALF, crate::bitboard::RANK_MASKS[0]),
    };
    let crossed_bb = pawns_bb & crossed_mask;
    let crossed_pawns = crossed_bb.count() as i32;
    let old_pawns = (pawns_bb & back_rank_mask).count() as i32;
    if crossed_pawns >= 2 {
        let east = (crossed_bb & !FILE_MASKS[8]) << 1;
        let west = (crossed_bb & !FILE_MASKS[0]) >> 1;
        feats[18] = (crossed_bb & (east | west)).count() as i32;
    }

    // Palace attack synergy (when >= 2 heavy/knight pieces coordinate against palace)
    if palace_attackers >= 2 {
        let weak_bonus = if opp_advisors < 2 {
            palace_attackers
        } else {
            0
        };
        feats[19] = palace_attackers * palace_attackers + weak_bonus;
    }

    SideSummary {
        mat: crate::endgame::EndgameMaterial {
            advisors,
            elephants,
            rooks,
            knights,
            cannons,
            pawns,
            crossed_pawns,
            old_pawns,
        },
        feats,
    }
}

#[inline]
fn compute_scale_12(us_s: &SideSummary, them_s: &SideSummary, raw_tapered: i32) -> i32 {
    crate::endgame::compute_endgame_scale_12(&us_s.mat, &them_s.mat, raw_tapered)
}

/// Extracts linear HCE feature differences (`us - them`) so Texel tuning runs directly
/// against `[i32; NUM_HCE_FEATURES]` without recomputing attacks during gradient descent.
pub fn extract_features(pos: &Position) -> EvalFeatures {
    if !HceEvaluator::has_winning_material(pos) {
        return EvalFeatures {
            pst_mg_diff: 0,
            pst_eg_diff: 0,
            feats: [0; NUM_HCE_FEATURES],
            phase: pos.phase.clamp(0, MAX_PHASE),
            scale_12: 12,
        };
    }

    let us = pos.side;
    let them = us.opposite();
    let us_s = side_summary(pos, us);
    let them_s = side_summary(pos, them);

    let mut feats = [0i32; NUM_HCE_FEATURES];
    for (i, dst) in feats.iter_mut().enumerate() {
        *dst = us_s.feats[i] - them_s.feats[i];
    }

    // Separate pure positional PST delta from incremental `pos.mg_pst` / `pos.eg_pst`
    // so material weights remain cleanly tunable via `feats[0..6]`.
    let base_mg_sum = feats[0] * MG_BASE_VALUE[PieceKind::Advisor.index()]
        + feats[1] * MG_BASE_VALUE[PieceKind::Elephant.index()]
        + feats[2] * MG_BASE_VALUE[PieceKind::Knight.index()]
        + feats[3] * MG_BASE_VALUE[PieceKind::Rook.index()]
        + feats[4] * MG_BASE_VALUE[PieceKind::Cannon.index()]
        + feats[5] * MG_BASE_VALUE[PieceKind::Pawn.index()];
    let base_eg_sum = feats[0] * EG_BASE_VALUE[PieceKind::Advisor.index()]
        + feats[1] * EG_BASE_VALUE[PieceKind::Elephant.index()]
        + feats[2] * EG_BASE_VALUE[PieceKind::Knight.index()]
        + feats[3] * EG_BASE_VALUE[PieceKind::Rook.index()]
        + feats[4] * EG_BASE_VALUE[PieceKind::Cannon.index()]
        + feats[5] * EG_BASE_VALUE[PieceKind::Pawn.index()];

    let pst_mg_diff = (pos.mg_pst[us.index()] - pos.mg_pst[them.index()]) - base_mg_sum;
    let pst_eg_diff = (pos.eg_pst[us.index()] - pos.eg_pst[them.index()]) - base_eg_sum;

    let mut mg = pst_mg_diff;
    let mut eg = pst_eg_diff;
    for (&feat, (mg_w, eg_w)) in feats
        .iter()
        .zip(DEFAULT_PARAMS.mg.iter().zip(DEFAULT_PARAMS.eg.iter()))
        .take(NUM_HCE_FEATURES)
    {
        mg += feat * mg_w;
        eg += feat * eg_w;
    }
    let phase = pos.phase.clamp(0, MAX_PHASE);
    let raw_tapered = (mg * phase + eg * (MAX_PHASE - phase)) / MAX_PHASE;
    let scale_12 = compute_scale_12(&us_s, &them_s, raw_tapered);

    EvalFeatures {
        pst_mg_diff,
        pst_eg_diff,
        feats,
        phase,
        scale_12,
    }
}

/// Evaluates pre-extracted features against an arbitrary `HceParams` weight vector.
#[inline]
pub fn evaluate_features_with_params(f: &EvalFeatures, params: &HceParams) -> i32 {
    let mut mg = f.pst_mg_diff;
    let mut eg = f.pst_eg_diff;
    for i in 0..NUM_HCE_FEATURES {
        mg += f.feats[i] * params.mg[i];
        eg += f.feats[i] * params.eg[i];
    }
    let tapered = (mg * f.phase + eg * (MAX_PHASE - f.phase)) / MAX_PHASE;
    (tapered * f.scale_12) / 12 + params.tempo
}

#[derive(Clone, Debug, Default)]
pub struct HceEvaluator;

impl HceEvaluator {
    #[inline]
    pub fn has_winning_material(pos: &Position) -> bool {
        pos.phase > 0
            || (pos.bb_pieces[Piece::new(Color::Red, PieceKind::Pawn).index()]
                | pos.bb_pieces[Piece::new(Color::Black, PieceKind::Pawn).index()])
            .is_not_empty()
    }

    pub fn evaluate_with_params(&self, pos: &Position, params: &HceParams) -> i32 {
        if !Self::has_winning_material(pos) {
            return 0;
        }

        let us = pos.side;
        let them = us.opposite();
        let us_s = side_summary(pos, us);
        let them_s = side_summary(pos, them);

        let mut dyn_mg = 0i32;
        let mut dyn_eg = 0i32;
        for i in 6..NUM_HCE_FEATURES {
            let d = us_s.feats[i] - them_s.feats[i];
            dyn_mg += d * params.mg[i];
            dyn_eg += d * params.eg[i];
        }

        let mg = (pos.mg_pst[us.index()] - pos.mg_pst[them.index()]) + dyn_mg;
        let eg = (pos.eg_pst[us.index()] - pos.eg_pst[them.index()]) + dyn_eg;

        let phase = pos.phase.clamp(0, MAX_PHASE);
        let raw_tapered = (mg * phase + eg * (MAX_PHASE - phase)) / MAX_PHASE;
        let scale_12 = compute_scale_12(&us_s, &them_s, raw_tapered);
        (raw_tapered * scale_12) / 12 + params.tempo
    }

    /// Evaluates a pre-maintained HalfKA `NnueAccumulator` in Pure NNUE mode with
    /// endgame fortress scaling as a low-phase safety guard.
    #[inline]
    pub fn evaluate_pure_nnue_acc(
        pos: &Position,
        acc: &crate::eval::nnue::NnueAccumulator,
        weights: &crate::eval::nnue::NnueWeights,
    ) -> i32 {
        if !Self::has_winning_material(pos) {
            return 0;
        }
        let raw = weights.evaluate_accumulator(acc, pos.side, pos.occ.count() as usize);
        if pos.phase <= 16 {
            let us_mat = crate::endgame::EndgameMaterial::from_position(pos, pos.side);
            let them_mat = crate::endgame::EndgameMaterial::from_position(pos, pos.side.opposite());
            let scale_12 = crate::endgame::compute_endgame_scale_12(&us_mat, &them_mat, raw);
            (raw * scale_12) / 12
        } else {
            raw
        }
    }

    /// Evaluates `pos` in Pure NNUE mode when an external `.xqnn` v2 network is active and
    /// `use_nnue` is enabled; otherwise falls back to Tapered HCE + endgame bonus.
    #[inline]
    pub fn evaluate_hybrid(
        &self,
        pos: &Position,
        use_nnue: bool,
        custom_nnue: Option<&crate::eval::nnue::NnueWeights>,
    ) -> i32 {
        if !Self::has_winning_material(pos) {
            return 0;
        }
        if let Some(w) = custom_nnue.filter(|_| use_nnue) {
            let mut acc = crate::eval::nnue::NnueAccumulator::zeroed();
            acc.refresh(pos, w);
            return Self::evaluate_pure_nnue_acc(pos, &acc, w);
        }
        self.evaluate_with_params(pos, &DEFAULT_PARAMS)
            + crate::endgame::evaluate_endgame_bonus(pos)
    }

    /// Formats a diagnostic summary of the current position's static evaluation using the
    /// active Pure NNUE (`EvalFile`) or Tapered HCE fallback mode.
    pub fn explain_with_nnue(
        &self,
        pos: &Position,
        use_nnue: bool,
        custom_nnue: Option<&crate::eval::nnue::NnueWeights>,
    ) -> String {
        let f = extract_features(pos);
        let hce_cp = if Self::has_winning_material(pos) {
            evaluate_features_with_params(&f, &DEFAULT_PARAMS)
                + crate::endgame::evaluate_endgame_bonus(pos)
        } else {
            0
        };
        if let Some(w) = custom_nnue.filter(|_| use_nnue) {
            let nnue_raw = if Self::has_winning_material(pos) {
                w.evaluate_position(pos)
            } else {
                0
            };
            let total_cp = self.evaluate_hybrid(pos, true, Some(w));
            let red_cp = if pos.side == Color::Red {
                total_cp
            } else {
                -total_cp
            };
            return format!(
                "mode=nnue stm={:?} cp={} (nnue_raw={:+} hce={} red_cp={:+}) phase={}/{} scale={}/12",
                pos.side, total_cp, nnue_raw, hce_cp, red_cp, f.phase, MAX_PHASE, f.scale_12
            );
        }
        let total_cp = hce_cp;
        let red_cp = if pos.side == Color::Red {
            total_cp
        } else {
            -total_cp
        };
        format!(
            "mode=hce stm={:?} cp={} (hce={} red_cp={:+}) phase={}/{} scale={}/12 pst_mg={:+} pst_eg={:+}",
            pos.side,
            total_cp,
            hce_cp,
            red_cp,
            f.phase,
            MAX_PHASE,
            f.scale_12,
            f.pst_mg_diff,
            f.pst_eg_diff
        )
    }

    /// Formats a diagnostic summary of the current position's static HCE evaluation.
    pub fn explain(&self, pos: &Position) -> String {
        self.explain_with_nnue(pos, false, None)
    }
}

impl Evaluator for HceEvaluator {
    #[inline]
    fn evaluate(&self, pos: &Position) -> i32 {
        self.evaluate_with_params(pos, &DEFAULT_PARAMS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hce_startpos_is_near_tempo() {
        let pos = Position::startpos();
        let eval = HceEvaluator;
        assert_eq!(eval.evaluate(&pos), DEFAULT_PARAMS.tempo);
    }

    #[test]
    fn hce_vertical_symmetry_holds() {
        let eval = HceEvaluator;
        // Asymmetric hollow cannon, connected pawns, connected rooks, palace attack.
        let red_fen = "3ak4/9/4b4/9/R3R4/2PP5/9/4C4/9/4K4 w - - 0 1";
        let black_fen = "4k4/9/4c4/9/2pp5/r3r4/9/4B4/9/3AK4 b - - 0 1";
        let p_red = Position::from_fen(red_fen).unwrap();
        let p_black = Position::from_fen(black_fen).unwrap();
        assert_eq!(eval.evaluate(&p_red), eval.evaluate(&p_black));
    }

    #[test]
    fn hce_linear_features_match_evaluate() {
        let eval = HceEvaluator;
        let fens = [
            crate::START_FEN,
            "r1bakab1r/9/1cn2nc2/p1p1p1p1p/9/2P6/P3P1P1P/1C2C1N2/9/RNBAKABR1 b - - 1 2",
            "3ak4/9/4b4/9/R3R4/2PP5/9/4C4/9/4K4 w - - 0 1",
            "3akab2/9/4b4/9/9/9/9/4C4/9/3AKAB2 w - - 0 1",
        ];
        for fen in fens {
            let pos = Position::from_fen(fen).unwrap();
            let direct = eval.evaluate(&pos);
            let f = extract_features(&pos);
            let linear = evaluate_features_with_params(&f, &DEFAULT_PARAMS);
            assert_eq!(linear, direct, "feature mismatch on {fen}");
        }
    }

    #[test]
    fn hce_hollow_cannon_and_drawish_endgame_direction() {
        let eval = HceEvaluator;
        // Hollow cannon on e-file gives substantial boost over off-file cannon
        let hollow = Position::from_fen("3ak4/9/9/9/9/9/9/9/4C4/4K4 w - - 0 1").unwrap();
        let side = Position::from_fen("3ak4/9/9/9/9/9/9/9/2C6/4K4 w - - 0 1").unwrap();
        assert!(eval.evaluate(&hollow) > eval.evaluate(&side) + 50);

        // Single cannon vs full advisors+elephants scales drawishly below bare 400cp material
        let single_cannon_vs_full =
            Position::from_fen("2bakab2/9/4b4/9/9/9/9/4C4/9/4K4 w - - 0 1").unwrap();
        let sc = eval.evaluate(&single_cannon_vs_full);
        assert!(sc < 120, "expected drawish scaling, got {sc}");
    }
}
