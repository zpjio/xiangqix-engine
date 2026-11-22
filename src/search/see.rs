//! Exact Xiangqi Static Exchange Evaluation (SEE) with sliding x-rays,
//! cannon screen updates, and knight-leg / elephant-eye unblocking.

use crate::attacks::{
    advisor_attacks, cannon_capture_attacks, elephant_attacks, king_attacks, knight_attackers_to,
    pawn_attackers_to, rook_attacks,
};
use crate::bitboard::Bitboard;
use crate::position::Position;
use crate::types::{Color, Move, Piece, PieceKind, Square};

pub const SEE_VALUES: [i32; 7] = [
    10_000, // King
    125,    // Advisor
    130,    // Elephant
    420,    // Knight
    940,    // Rook
    460,    // Cannon
    90,     // Pawn
];

const PIECE_ORDER: [PieceKind; 7] = [
    PieceKind::Pawn,
    PieceKind::Advisor,
    PieceKind::Elephant,
    PieceKind::Knight,
    PieceKind::Cannon,
    PieceKind::Rook,
    PieceKind::King,
];

#[inline]
pub const fn piece_see_value(kind: PieceKind) -> i32 {
    SEE_VALUES[kind.index()]
}

#[inline]
pub fn attackers_to(
    pos: &Position,
    sq: Square,
    occ: Bitboard,
    occ_file: Bitboard,
    color: Color,
    active: Bitboard,
) -> Bitboard {
    let pawns = pos.bb_pieces[Piece::new(color, PieceKind::Pawn).index()] & active;
    let advisors = pos.bb_pieces[Piece::new(color, PieceKind::Advisor).index()] & active;
    let elephants = pos.bb_pieces[Piece::new(color, PieceKind::Elephant).index()] & active;
    let knights = pos.bb_pieces[Piece::new(color, PieceKind::Knight).index()] & active;
    let cannons = pos.bb_pieces[Piece::new(color, PieceKind::Cannon).index()] & active;
    let rooks = pos.bb_pieces[Piece::new(color, PieceKind::Rook).index()] & active;
    let king = pos.bb_pieces[Piece::new(color, PieceKind::King).index()] & active;

    let mut out = Bitboard::EMPTY;
    out |= pawn_attackers_to(sq, color) & pawns;
    out |= advisor_attacks(sq) & advisors;
    if elephants.is_not_empty() {
        out |= elephant_attacks(sq, occ) & elephants;
    }
    if knights.is_not_empty() {
        out |= knight_attackers_to(sq, occ) & knights;
    }
    let rook_rays = if rooks.is_not_empty() {
        rook_attacks(sq, occ, occ_file)
    } else {
        Bitboard::EMPTY
    };
    out |= rook_rays & rooks;
    if cannons.is_not_empty() {
        out |= cannon_capture_attacks(sq, occ, occ_file) & cannons;
    }
    out |= king_attacks(sq) & king;
    out
}

#[inline]
fn pop_least_valuable(
    pos: &Position,
    attackers: Bitboard,
    color: Color,
) -> Option<(PieceKind, Square)> {
    for kind in PIECE_ORDER {
        let bb = pos.bb_pieces[Piece::new(color, kind).index()] & attackers;
        if let Some(sq) = bb.lsb() {
            return Some((kind, sq));
        }
    }
    None
}

/// Returns `true` if static exchange evaluation of `mv` is `>= threshold`.
pub fn see_ge(pos: &Position, mv: Move, threshold: i32) -> bool {
    let from = mv.from_sq();
    let to = mv.to_sq();
    let Some(attacker) = pos.piece_at(from) else {
        return false;
    };

    let victim_val = pos
        .piece_at(to)
        .map(|p| piece_see_value(p.kind()))
        .unwrap_or(0);
    let mut swap = victim_val - threshold;
    if swap < 0 {
        return false;
    }
    swap = piece_see_value(attacker.kind()) - swap;
    if swap <= 0 {
        return true;
    }

    let mut occ = pos.occ;
    let mut occ_file = pos.occ_file;
    occ.clear_bit(from);
    occ_file.0 &= !(1u128 << from.file_rot_index());
    occ.set_bit(to);
    occ_file.0 |= 1u128 << to.file_rot_index();

    let mut active = pos.occ;
    active.clear_bit(from);
    active.clear_bit(to);

    let mut stm = attacker.color().opposite();
    let mut res = 1u8;

    loop {
        let my_attackers = attackers_to(pos, to, occ, occ_file, stm, active);
        let Some((att_kind, att_sq)) = pop_least_valuable(pos, my_attackers, stm) else {
            break;
        };

        occ.clear_bit(att_sq);
        occ_file.0 &= !(1u128 << att_sq.file_rot_index());
        active.clear_bit(att_sq);

        if att_kind == PieceKind::King {
            let opp_rem = attackers_to(pos, to, occ, occ_file, stm.opposite(), active);
            if opp_rem.is_not_empty() {
                break;
            }
        }

        res ^= 1;
        swap = piece_see_value(att_kind) - swap;
        if swap < res as i32 {
            break;
        }
        stm = stm.opposite();
    }

    res != 0
}

/// Computes exact SEE centipawn score for diagnostic and test verification.
pub fn see(pos: &Position, mv: Move) -> i32 {
    let from = mv.from_sq();
    let to = mv.to_sq();
    let Some(attacker) = pos.piece_at(from) else {
        return 0;
    };

    let mut gains = [0i32; 32];
    let mut depth = 0usize;
    gains[0] = pos
        .piece_at(to)
        .map(|p| piece_see_value(p.kind()))
        .unwrap_or(0);

    let mut occ = pos.occ;
    let mut occ_file = pos.occ_file;
    occ.clear_bit(from);
    occ_file.0 &= !(1u128 << from.file_rot_index());
    occ.set_bit(to);
    occ_file.0 |= 1u128 << to.file_rot_index();

    let mut active = pos.occ;
    active.clear_bit(from);
    active.clear_bit(to);

    let mut cur_val = piece_see_value(attacker.kind());
    let mut stm = attacker.color().opposite();

    loop {
        depth += 1;
        if depth >= gains.len() {
            break;
        }
        let my_attackers = attackers_to(pos, to, occ, occ_file, stm, active);
        let Some((att_kind, att_sq)) = pop_least_valuable(pos, my_attackers, stm) else {
            break;
        };

        occ.clear_bit(att_sq);
        occ_file.0 &= !(1u128 << att_sq.file_rot_index());
        active.clear_bit(att_sq);

        if att_kind == PieceKind::King {
            let opp_rem = attackers_to(pos, to, occ, occ_file, stm.opposite(), active);
            if opp_rem.is_not_empty() {
                break;
            }
        }

        gains[depth] = cur_val - gains[depth - 1];
        cur_val = piece_see_value(att_kind);
        stm = stm.opposite();
    }

    while depth > 1 {
        depth -= 1;
        gains[depth - 1] = -(-gains[depth - 1]).max(gains[depth]);
    }
    gains[0]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mv_uci(from: &str, to: &str, cap: bool) -> Move {
        Move::new(
            Square::from_uci(from).unwrap(),
            Square::from_uci(to).unwrap(),
            cap,
        )
    }

    #[test]
    fn see_rook_takes_defended_pawn_is_negative() {
        // Black Rook @ e7 defends Black Pawn @ e5; Red Rook @ e1 takes e5.
        let pos = Position::from_fen("4k4/9/4r4/9/4p4/9/9/9/4R4/3AK4 w - - 0 1").unwrap();
        let mv = mv_uci("e1", "e5", true);
        assert_eq!(see(&pos, mv), 90 - 940);
        assert!(!see_ge(&pos, mv, 0));
    }

    #[test]
    fn see_knight_takes_defended_rook_is_positive() {
        // Black Advisor @ d8 defends Black Rook @ e7; Red Knight @ d5 takes e7.
        let pos = Position::from_fen("4k4/3a5/4r4/9/3N5/9/9/9/9/3AK4 w - - 0 1").unwrap();
        let mv = mv_uci("d5", "e7", true);
        assert_eq!(see(&pos, mv), 940 - 420);
        assert!(see_ge(&pos, mv, 0));
        assert!(see_ge(&pos, mv, 520));
        assert!(!see_ge(&pos, mv, 521));
    }

    #[test]
    fn see_cannon_screen_xray_updates_after_first_capture() {
        // File e: Black Cannon e9 behind e8 Knight (screen) + e7 Rook; target e5 Black Pawn.
        // Red Rook a5 takes e5 -> Black Rook e7 captures (+90-940) leaving only e8 Knight as screen
        // -> Red Cannon e2 (over e4 Knight) captures (+940) -> Black Cannon e9 (now unscreened to 1 piece) captures (-460).
        let pos2 = Position::from_fen("3kc4/4n4/4r4/9/R3p4/4N4/9/4C4/9/4K4 w - - 0 1").unwrap();
        let mv = mv_uci("a5", "e5", true);
        assert_eq!(see(&pos2, mv), 90 - 940 + 940 - 460);
        assert!(!see_ge(&pos2, mv, 0));
    }

    #[test]
    fn see_knight_leg_unblocking_reveals_defender() {
        // Without c9 Knight: +940 (R@e1xe8) - 940 (A@d9xe8) + 125 (R@a8xe8) = +125.
        let pos_no_knight = Position::from_fen("3a1k3/R3r4/9/9/9/9/9/9/4R4/4K4 w - - 0 1").unwrap();
        let mv = mv_uci("e1", "e8", true);
        assert_eq!(see(&pos_no_knight, mv), 125);
        assert!(see_ge(&pos_no_knight, mv, 125));

        // With c9 Knight (initially blocked by d9 Advisor): A@d9 recapturing unblocks N@c9,
        // so Red refuses recapture on e8 (`see = 0`, cannot gain +125 anymore).
        let pos_with_knight =
            Position::from_fen("2na1k3/R3r4/9/9/9/9/9/9/4R4/4K4 w - - 0 1").unwrap();
        assert_eq!(see(&pos_with_knight, mv), 0);
        assert!(see_ge(&pos_with_knight, mv, 0));
        assert!(!see_ge(&pos_with_knight, mv, 1));
    }

    #[test]
    fn see_equal_rook_trade_threshold() {
        let pos = Position::from_fen("3k5/9/r3r4/9/9/9/9/9/4R4/4K4 w - - 0 1").unwrap();
        let mv = mv_uci("e1", "e7", true);
        assert_eq!(see(&pos, mv), 0);
        assert!(see_ge(&pos, mv, 0));
        assert!(!see_ge(&pos, mv, 1));
    }
}
