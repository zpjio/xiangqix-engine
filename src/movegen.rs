//! Stack-allocated move generation and Perft verification.

use crate::attacks::{
    advisor_attacks, cannon_capture_attacks, cannon_threat_attacks, elephant_attacks, king_attacks,
    king_cross_mask, knight_attackers_to, knight_attacks, pawn_attackers_to, pawn_attacks,
    rook_attacks, TABLES,
};
use crate::bitboard::Bitboard;
use crate::position::Position;
use crate::types::{Move, Piece, PieceKind, Square};

pub const MAX_MOVES: usize = 128;

#[derive(Clone)]
pub struct MoveList {
    pub moves: [Move; MAX_MOVES],
    pub len: usize,
}

impl Default for MoveList {
    fn default() -> Self {
        Self::new()
    }
}

impl MoveList {
    #[inline]
    pub const fn new() -> Self {
        Self {
            moves: [Move::NONE; MAX_MOVES],
            len: 0,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub fn push(&mut self, mv: Move) {
        debug_assert!(self.len < MAX_MOVES);
        if self.len < MAX_MOVES {
            self.moves[self.len] = mv;
            self.len += 1;
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [Move] {
        &mut self.moves[..self.len]
    }
}

#[inline]
fn push_targets(from: Square, targets: Bitboard, opp: Bitboard, out: &mut MoveList) {
    for to in targets {
        let is_cap = opp.contains(to);
        out.push(Move::new(from, to, is_cap));
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GenMode {
    All,
    CapturesOnly,
    QuietsOnly,
}

fn generate_pseudo_legal_inner(pos: &Position, out: &mut MoveList, mode: GenMode) {
    out.clear();
    let us = pos.side;
    let opp_king = pos.bb_pieces[Piece::new(us.opposite(), PieceKind::King).index()];
    let opp = pos.bb_colors[us.opposite().index()] & !opp_king;
    let empty = !pos.occ;
    let not_us = !pos.bb_colors[us.index()] & !opp_king;
    let target_mask = match mode {
        GenMode::All => not_us,
        GenMode::CapturesOnly => opp,
        GenMode::QuietsOnly => empty,
    };
    let cap_mask = if mode == GenMode::QuietsOnly {
        Bitboard::EMPTY
    } else {
        opp
    };

    // King
    let ksq = pos.king_sq[us.index()];
    push_targets(ksq, king_attacks(ksq) & target_mask, cap_mask, out);

    // Advisors
    for from in pos.bb_pieces[Piece::new(us, PieceKind::Advisor).index()] {
        push_targets(from, advisor_attacks(from) & target_mask, cap_mask, out);
    }

    // Elephants
    for from in pos.bb_pieces[Piece::new(us, PieceKind::Elephant).index()] {
        push_targets(
            from,
            elephant_attacks(from, pos.occ) & target_mask,
            cap_mask,
            out,
        );
    }

    // Knights
    for from in pos.bb_pieces[Piece::new(us, PieceKind::Knight).index()] {
        push_targets(
            from,
            knight_attacks(from, pos.occ) & target_mask,
            cap_mask,
            out,
        );
    }

    // Rooks
    for from in pos.bb_pieces[Piece::new(us, PieceKind::Rook).index()] {
        push_targets(
            from,
            rook_attacks(from, pos.occ, pos.occ_file) & target_mask,
            cap_mask,
            out,
        );
    }

    // Cannons: quiet moves use non-capture rook rays onto empty squares; captures jump over 1 screen.
    for from in pos.bb_pieces[Piece::new(us, PieceKind::Cannon).index()] {
        if mode != GenMode::CapturesOnly {
            let quiets = rook_attacks(from, pos.occ, pos.occ_file) & empty;
            for to in quiets {
                out.push(Move::new(from, to, false));
            }
        }
        if mode != GenMode::QuietsOnly {
            let caps = cannon_capture_attacks(from, pos.occ, pos.occ_file) & opp;
            for to in caps {
                out.push(Move::new(from, to, true));
            }
        }
    }

    // Pawns
    for from in pos.bb_pieces[Piece::new(us, PieceKind::Pawn).index()] {
        push_targets(from, pawn_attacks(us, from) & target_mask, cap_mask, out);
    }
}

pub fn generate_pseudo_legal(pos: &Position, out: &mut MoveList, captures_only: bool) {
    let mode = if captures_only {
        GenMode::CapturesOnly
    } else {
        GenMode::All
    };
    generate_pseudo_legal_inner(pos, out, mode);
}

/// Generates only non-capture pseudo-legal moves onto empty squares.
pub fn generate_pseudo_legal_quiets(pos: &Position, out: &mut MoveList) {
    generate_pseudo_legal_inner(pos, out, GenMode::QuietsOnly);
}

#[inline]
fn between_orthogonal(a: Square, b: Square) -> Bitboard {
    let ar = a.rank() as i8;
    let af = a.file() as i8;
    let br = b.rank() as i8;
    let bf = b.file() as i8;
    let mut bb = Bitboard::EMPTY;
    if ar == br {
        let step = (bf - af).signum();
        let mut f = af + step;
        while f != bf {
            bb.set_bit(Square::from_index_unchecked((ar * 9 + f) as u8));
            f += step;
        }
    } else if af == bf {
        let step = (br - ar).signum();
        let mut r = ar + step;
        while r != br {
            bb.set_bit(Square::from_index_unchecked((r * 9 + af) as u8));
            r += step;
        }
    }
    bb
}

#[inline]
fn knight_leg(knight_sq: Square, target_sq: Square) -> Square {
    let dr = target_sq.rank() as i32 - knight_sq.rank() as i32;
    let df = target_sq.file() as i32 - knight_sq.file() as i32;
    if dr.abs() == 2 {
        Square::from_index_unchecked(
            ((knight_sq.rank() as i32 + dr.signum()) * 9 + knight_sq.file() as i32) as u8,
        )
    } else {
        Square::from_index_unchecked(
            (knight_sq.rank() as i32 * 9 + knight_sq.file() as i32 + df.signum()) as u8,
        )
    }
}

/// Generates an exact pseudo-legal superset of check evasions when `pos.side` is in check.
pub fn generate_pseudo_legal_evasions(pos: &Position, out: &mut MoveList) {
    out.clear();
    let us = pos.side;
    let opp_color = us.opposite();
    let ksq = pos.king_sq[us.index()];
    let occ = pos.occ;
    let occ_file = pos.occ_file;
    let us_bb = pos.bb_colors[us.index()];
    let opp_king = pos.bb_pieces[Piece::new(opp_color, PieceKind::King).index()];
    let opp = pos.bb_colors[opp_color.index()] & !opp_king;
    let empty = !occ;
    let not_us = !us_bb & !opp_king;

    let rook_rays = rook_attacks(ksq, occ, occ_file);
    if (rook_rays & opp_king).is_not_empty() {
        generate_pseudo_legal(pos, out, false);
        return;
    }

    // Each checker stores `(dest_mask, between_mask, friendly_cannon_screen)`.
    let mut checkers: [(Bitboard, Bitboard, Option<Square>); 8] =
        [(Bitboard::EMPTY, Bitboard::EMPTY, None); 8];
    let mut num_checkers = 0usize;

    let mut push_checker = |dm: Bitboard, between: Bitboard, screen: Option<Square>| -> bool {
        if num_checkers >= checkers.len() {
            return false;
        }
        checkers[num_checkers] = (dm, between, screen);
        num_checkers += 1;
        true
    };

    for c in pawn_attackers_to(ksq, opp_color)
        & pos.bb_pieces[Piece::new(opp_color, PieceKind::Pawn).index()]
    {
        if !push_checker(Bitboard::from_sq(c), Bitboard::EMPTY, None) {
            generate_pseudo_legal(pos, out, false);
            return;
        }
    }
    for c in knight_attackers_to(ksq, occ)
        & pos.bb_pieces[Piece::new(opp_color, PieceKind::Knight).index()]
    {
        let dm = Bitboard::from_sq(c) | Bitboard::from_sq(knight_leg(c, ksq));
        if !push_checker(dm, Bitboard::EMPTY, None) {
            generate_pseudo_legal(pos, out, false);
            return;
        }
    }
    for c in rook_rays & pos.bb_pieces[Piece::new(opp_color, PieceKind::Rook).index()] {
        let dm = Bitboard::from_sq(c) | between_orthogonal(ksq, c);
        if !push_checker(dm, Bitboard::EMPTY, None) {
            generate_pseudo_legal(pos, out, false);
            return;
        }
    }
    for c in cannon_capture_attacks(ksq, occ, occ_file)
        & pos.bb_pieces[Piece::new(opp_color, PieceKind::Cannon).index()]
    {
        let between = between_orthogonal(ksq, c);
        let screen = (between & occ).lsb().filter(|&s| us_bb.contains(s));
        let dm = Bitboard::from_sq(c) | between;
        if !push_checker(dm, between, screen) {
            generate_pseudo_legal(pos, out, false);
            return;
        }
    }

    if num_checkers == 0 {
        generate_pseudo_legal(pos, out, false);
        return;
    }

    // King evasions are always included; legality is checked on make.
    push_targets(ksq, king_attacks(ksq) & not_us, opp, out);

    let active_checkers = &checkers[..num_checkers];
    let mut base_mask = not_us;
    let mut friendly_screens = Bitboard::EMPTY;
    for &(dm, _, sc) in active_checkers {
        base_mask &= dm;
        if let Some(s) = sc {
            friendly_screens.set_bit(s);
        }
    }

    if base_mask.is_empty() && friendly_screens.is_empty() {
        return;
    }

    let allowed_for = |from: Square| -> Bitboard {
        if !friendly_screens.contains(from) {
            return base_mask;
        }
        let mut m = not_us;
        for &(dm, between, sc) in active_checkers {
            if sc == Some(from) {
                m &= !between;
            } else {
                m &= dm;
            }
        }
        m
    };

    for from in pos.bb_pieces[Piece::new(us, PieceKind::Advisor).index()] {
        let allowed = allowed_for(from);
        if allowed.is_not_empty() {
            push_targets(from, advisor_attacks(from) & allowed, opp, out);
        }
    }
    for from in pos.bb_pieces[Piece::new(us, PieceKind::Elephant).index()] {
        let allowed = allowed_for(from);
        if allowed.is_not_empty() {
            push_targets(from, elephant_attacks(from, occ) & allowed, opp, out);
        }
    }
    for from in pos.bb_pieces[Piece::new(us, PieceKind::Knight).index()] {
        let allowed = allowed_for(from);
        if allowed.is_not_empty() {
            push_targets(from, knight_attacks(from, occ) & allowed, opp, out);
        }
    }
    for from in pos.bb_pieces[Piece::new(us, PieceKind::Rook).index()] {
        let allowed = allowed_for(from);
        if allowed.is_not_empty() {
            push_targets(from, rook_attacks(from, occ, occ_file) & allowed, opp, out);
        }
    }
    for from in pos.bb_pieces[Piece::new(us, PieceKind::Cannon).index()] {
        let allowed = allowed_for(from);
        if allowed.is_not_empty() {
            let targets = (rook_attacks(from, occ, occ_file) & empty & allowed)
                | (cannon_capture_attacks(from, occ, occ_file) & opp & allowed);
            push_targets(from, targets, opp, out);
        }
    }
    for from in pos.bb_pieces[Piece::new(us, PieceKind::Pawn).index()] {
        let allowed = allowed_for(from);
        if allowed.is_not_empty() {
            push_targets(from, pawn_attacks(us, from) & allowed, opp, out);
        }
    }
}

/// Generates a tight pseudo-legal superset of quiet non-capture checking moves onto empty squares.
pub fn generate_pseudo_legal_quiet_checks(pos: &Position, out: &mut MoveList) {
    out.clear();
    let us = pos.side;
    let opp = us.opposite();
    let eksq = pos.king_sq[opp.index()];
    let occ = pos.occ;
    let occ_file = pos.occ_file;
    let empty = !occ;
    let us_bb = pos.bb_colors[us.index()];

    let eksq_rook_rays = rook_attacks(eksq, occ, occ_file);
    let eksq_cross = king_cross_mask(eksq);

    // 1. Screen-insertion targets (`垫炮架叫将`) for friendly Cannons unblocked to enemy King.
    let us_cannons = pos.bb_pieces[Piece::new(us, PieceKind::Cannon).index()];
    let mut interpose_cannon_targets = Bitboard::EMPTY;
    for c_sq in us_cannons & eksq_rook_rays {
        interpose_cannon_targets |= between_orthogonal(eksq, c_sq);
    }

    // 2. Discovered-check sources (`闪将 / 抽炮架 / 撤马腿闪将`).
    let mut discovered_from = Bitboard::EMPTY;
    let us_sliders = pos.bb_pieces[Piece::new(us, PieceKind::Rook).index()]
        | pos.bb_pieces[Piece::new(us, PieceKind::King).index()];
    for b_sq in eksq_rook_rays & us_bb {
        let occ_b = Bitboard(occ.0 & !(1u128 << b_sq.0));
        let occ_fb = Bitboard(occ_file.0 & !(1u128 << b_sq.file_rot_index()));
        if (rook_attacks(eksq, occ_b, occ_fb) & us_sliders).is_not_empty() {
            discovered_from.set_bit(b_sq);
        }
    }
    for c_sq in (us_cannons & eksq_cross) & !eksq_rook_rays {
        let bet = between_orthogonal(eksq, c_sq);
        if (bet & occ).count() == 2 {
            discovered_from |= bet & us_bb;
        }
    }
    let us_knights = pos.bb_pieces[Piece::new(us, PieceKind::Knight).index()];
    if us_knights.is_not_empty() {
        let rev_len = TABLES.knight_rev_len[eksq.index()] as usize;
        for &(leg_u8, srcs) in TABLES.knight_rev[eksq.index()].iter().take(rev_len) {
            let leg_sq = Square::from_index_unchecked(leg_u8);
            if us_bb.contains(leg_sq) && (srcs & us_knights).is_not_empty() {
                discovered_from.set_bit(leg_sq);
            }
        }
    }

    // 3. Direct checking target masks onto empty squares.
    let rook_direct = eksq_rook_rays & empty;
    let cannon_direct_off_cross = cannon_threat_attacks(eksq, occ, occ_file) & empty;
    let knight_direct = knight_attackers_to(eksq, occ) & empty;
    let pawn_direct = pawn_attackers_to(eksq, us) & empty;

    let push_quiets = |from: Square, targets: Bitboard, out: &mut MoveList| {
        for to in targets {
            out.push(Move::new(from, to, false));
        }
    };

    // King
    let ksq = pos.king_sq[us.index()];
    let king_mask = if discovered_from.contains(ksq) {
        empty
    } else {
        interpose_cannon_targets
    };
    push_quiets(ksq, king_attacks(ksq) & king_mask, out);

    // Advisors
    for from in pos.bb_pieces[Piece::new(us, PieceKind::Advisor).index()] {
        let mask = if discovered_from.contains(from) {
            empty
        } else {
            interpose_cannon_targets
        };
        push_quiets(from, advisor_attacks(from) & mask, out);
    }

    // Elephants
    for from in pos.bb_pieces[Piece::new(us, PieceKind::Elephant).index()] {
        let mask = if discovered_from.contains(from) {
            empty
        } else {
            interpose_cannon_targets
        };
        push_quiets(from, elephant_attacks(from, occ) & mask, out);
    }

    // Knights
    for from in us_knights {
        let mask = if discovered_from.contains(from) {
            empty
        } else {
            knight_direct | interpose_cannon_targets
        };
        push_quiets(from, knight_attacks(from, occ) & mask, out);
    }

    // Rooks
    for from in pos.bb_pieces[Piece::new(us, PieceKind::Rook).index()] {
        let mask = if discovered_from.contains(from) {
            empty
        } else {
            rook_direct | interpose_cannon_targets
        };
        push_quiets(from, rook_attacks(from, occ, occ_file) & mask, out);
    }

    // Cannons
    for from in us_cannons {
        let slide = rook_attacks(from, occ, occ_file) & empty;
        if discovered_from.contains(from) {
            push_quiets(from, slide, out);
        } else if eksq_cross.contains(from) {
            let occ_b = Bitboard(occ.0 & !(1u128 << from.0));
            let occ_fb = Bitboard(occ_file.0 & !(1u128 << from.file_rot_index()));
            let c_direct = cannon_threat_attacks(eksq, occ_b, occ_fb) & empty;
            let mut other_interpose = Bitboard::EMPTY;
            for other_c in us_cannons & eksq_rook_rays {
                if other_c != from {
                    other_interpose |= between_orthogonal(eksq, other_c);
                }
            }
            push_quiets(from, slide & (c_direct | other_interpose), out);
        } else {
            push_quiets(
                from,
                slide & (cannon_direct_off_cross | interpose_cannon_targets),
                out,
            );
        }
    }

    // Pawns
    for from in pos.bb_pieces[Piece::new(us, PieceKind::Pawn).index()] {
        let mask = if discovered_from.contains(from) {
            empty
        } else {
            pawn_direct | interpose_cannon_targets
        };
        push_quiets(from, pawn_attacks(us, from) & mask, out);
    }
}

pub fn generate_legal(pos: &mut Position, out: &mut MoveList) {
    let mut pseudo = MoveList::new();
    generate_pseudo_legal(pos, &mut pseudo, false);
    out.clear();
    for &mv in pseudo.as_slice() {
        if pos.is_legal_pseudo_move(mv) {
            out.push(mv);
        }
    }
}

pub fn perft(pos: &mut Position, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut pseudo = MoveList::new();
    generate_pseudo_legal(pos, &mut pseudo, false);
    if depth == 1 {
        let mut count = 0u64;
        for &mv in pseudo.as_slice() {
            if pos.is_legal_pseudo_move(mv) {
                count += 1;
            }
        }
        return count;
    }
    let mut nodes = 0u64;
    for &mv in pseudo.as_slice() {
        if let Some(undo) = pos.try_make_move(mv) {
            nodes += perft(pos, depth - 1);
            pos.unmake_move(mv, undo);
        }
    }
    nodes
}

pub fn perft_divide(pos: &mut Position, depth: u32) -> Vec<(Move, u64)> {
    let mut out = Vec::new();
    if depth == 0 {
        return out;
    }
    let mut legal = MoveList::new();
    generate_legal(pos, &mut legal);
    for &mv in legal.as_slice() {
        let undo = pos.make_move(mv);
        let nodes = if depth == 1 { 1 } else { perft(pos, depth - 1) };
        pos.unmake_move(mv, undo);
        out.push((mv, nodes));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn captures_and_quiets_partition_pseudo_legal() {
        let fens = [
            crate::position::START_FEN,
            "r1bakab1r/9/1cn2nc2/p1p1p1p1p/9/2P6/P3P1P1P/1C2C1N2/9/RNBAKABR1 b - - 1 2",
            "3ak4/4a4/9/4R4/9/9/9/9/4p4/3K5 w - - 0 1",
            "2bakab2/9/4c4/p1p3p1p/4n4/6P2/P1P5P/1C2C4/9/RNBAKABNR w - - 0 1",
        ];
        for fen in fens {
            let pos = Position::from_fen(fen).unwrap();
            let mut all = MoveList::new();
            let mut caps = MoveList::new();
            let mut quiets = MoveList::new();
            generate_pseudo_legal(&pos, &mut all, false);
            generate_pseudo_legal(&pos, &mut caps, true);
            generate_pseudo_legal_quiets(&pos, &mut quiets);

            let cap_set: HashSet<u16> = caps.as_slice().iter().map(|m| m.0).collect();
            let quiet_set: HashSet<u16> = quiets.as_slice().iter().map(|m| m.0).collect();
            let all_set: HashSet<u16> = all.as_slice().iter().map(|m| m.0).collect();

            assert_eq!(cap_set.len(), caps.len);
            assert_eq!(quiet_set.len(), quiets.len);
            assert!(cap_set.is_disjoint(&quiet_set));
            assert_eq!(cap_set.len() + quiet_set.len(), all_set.len());
            assert!(cap_set.union(&quiet_set).all(|id| all_set.contains(id)));
        }
    }

    fn verify_evasions_exact(pos: &mut Position, label: &str) {
        let mut evasions = MoveList::new();
        generate_pseudo_legal_evasions(pos, &mut evasions);
        let ev_ids: Vec<u16> = evasions.as_slice().iter().map(|m| m.0).collect();
        let ev_set: HashSet<u16> = ev_ids.iter().copied().collect();
        assert_eq!(ev_ids.len(), ev_set.len(), "duplicate evasion in {label}");

        let mut filtered_legal = HashSet::new();
        for &mv in evasions.as_slice() {
            if let Some(undo) = pos.try_make_move(mv) {
                pos.unmake_move(mv, undo);
                filtered_legal.insert(mv.0);
            }
        }
        let mut full_legal = MoveList::new();
        generate_legal(pos, &mut full_legal);
        let full_set: HashSet<u16> = full_legal.as_slice().iter().map(|m| m.0).collect();
        assert_eq!(
            filtered_legal, full_set,
            "evasion legal mismatch for {label}"
        );
    }

    #[test]
    fn evasions_match_generate_legal_across_xiangqi_check_types() {
        let check_fens = [
            // 1. Rook check on central file (Red Advisor at d2 can interpose at e1)
            "3ak4/4a4/9/9/9/9/4r4/3A5/9/4K4 w - - 0 1",
            // 2. Pawn check next to palace king (orthogonal pawn on d1, Red Rook can capture)
            "4k4/9/9/9/9/9/9/9/3p2R2/3K1A3 w - - 0 1",
            // 3. Knight check with horse-leg blockable by Rook (d2 -> e0, leg d1 empty)
            "4k4/9/9/9/9/9/9/3n5/2R6/4K4 w - - 0 1",
            // 4. Knight check from |df|==2 (c1 -> e0, leg d1 empty, Rook at d2 can capture or block)
            "4k4/9/9/9/9/9/9/3R5/2n6/4K4 w - - 0 1",
            // 5. Cannon check with friendly screen moving off ray (or capturing cannon)
            "4k4/9/9/4c4/9/4N4/9/9/3R5/4K4 w - - 0 1",
            // 6. Cannon check with second friendly interposition possible
            "4k4/9/9/4c4/9/4p4/9/R8/9/4K4 w - - 0 1",
            // 7. Cannon check with enemy Rook screen
            "4k4/9/9/4c4/9/4r4/9/2R6/9/4K4 w - - 0 1",
            // 8. Double check: Cannon (friendly Knight screen at e1) + Rook at a0; Knight jumps e1->c0 blocking Rook & uncovering Cannon!
            "4k4/9/9/9/9/4c4/9/9/4N4/r3K4 w - - 0 1",
            // 9. Double check: Rook + Knight (no shared block square -> only King evasions)
            "4k4/9/9/9/4r4/9/9/3n5/2R6/4K4 w - - 0 1",
            // 10. Double check: Cannon (Red screen e3) + Pawn e1 (capturing e1 stays on e-file -> still in check by Cannon!)
            "4k4/9/9/4c4/9/9/4R4/9/4p4/4K4 w - - 0 1",
            // 11. Corner palace check + facing king discovery awareness
            "3k5/9/9/9/9/9/9/9/3r5/3K5 w - - 0 1",
            // 12. Black in check from Red Cannon + Knight
            "4k4/4R4/2N6/9/9/9/9/9/4C4/4K4 b - - 0 1",
        ];

        for (idx, fen) in check_fens.iter().enumerate() {
            let mut pos = Position::from_fen(fen).expect("valid test fen");
            assert!(
                pos.is_in_check(pos.side),
                "test fen #{idx} expected side in check: {fen}"
            );
            verify_evasions_exact(&mut pos, &format!("fen#{idx}"));
        }

        // Recursive tactical sweep: verify every in-check child position reached within depth 3.
        fn sweep(pos: &mut Position, depth: u32, checked: &mut usize) {
            if pos.is_in_check(pos.side) {
                *checked += 1;
                verify_evasions_exact(pos, "recursive_sweep");
            }
            if depth == 0 {
                return;
            }
            let mut legal = MoveList::new();
            generate_legal(pos, &mut legal);
            for &mv in legal.as_slice().iter().take(12) {
                let undo = pos.make_move(mv);
                sweep(pos, depth - 1, checked);
                pos.unmake_move(mv, undo);
            }
        }

        let sweep_fens = [
            "3aka3/9/1c2c2n1/p1p1p1p1p/9/9/P1P1P1P1P/1C2C1N2/4R4/2BAKABR1 w - - 0 1",
            "2bak4/4a4/4c4/p1R5p/9/9/P3P3P/4C4/4r4/3AKAB2 b - - 0 1",
        ];
        let mut checked = 0usize;
        for fen in sweep_fens {
            let mut pos = Position::from_fen(fen).unwrap();
            sweep(&mut pos, 3, &mut checked);
        }
        assert!(
            checked > 0,
            "expected recursive sweep to hit in-check nodes"
        );
    }

    #[test]
    fn quiet_checks_match_exhaustive_legal_checks() {
        let mut fens: Vec<String> = vec![
            crate::position::START_FEN.into(),
            // Hollow cannon interpose & double cannons on e-file
            "4k4/9/9/9/9/4C4/9/3C5/9/4K4 w - - 0 1".into(),
            // 2-screen cannon discovered check (e5 Cannon, e6/e7 blockers -> moving e6 or e7 discovers!)
            "4k4/9/4p4/4P4/4C4/9/9/9/9/3K5 w - - 0 1".into(),
            // Diagonal knight-leg discovered check (Red Pawn at d8 blocks Red Knight at c7 aiming d9)
            "4k4/3P5/2N6/9/9/9/9/9/9/3K5 w - - 0 1".into(),
            // Rook & Flying-general discovered check
            "4k4/9/9/9/4P4/4R4/9/9/9/4K4 w - - 0 1".into(),
            "4k4/9/9/9/4A4/9/9/9/9/4K4 w - - 0 1".into(),
            // Cannon already on eksq cross sliding sideways
            "3ak4/9/9/4C4/9/9/9/9/9/3AK4 w - - 0 1".into(),
            "2bakab2/4n4/4c4/p1p1p1p1p/4r4/2P3P2/P3P3P/1C2C1N2/9/RNBAKABR1 w - - 0 1".into(),
        ];

        let mut seed = 0x517c_c1b7_2722_0a95u64;
        for _ in 0..320 {
            let mut p = Position::startpos();
            for _ in 0..10 {
                let mut ml = MoveList::new();
                generate_legal(&mut p, &mut ml);
                if ml.len == 0 {
                    break;
                }
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let mv = ml.moves[(seed as usize) % ml.len];
                p.make_move(mv);
                fens.push(p.to_fen());
            }
        }
        assert!(fens.len() >= 2500);

        for fen in fens {
            let mut pos = Position::from_fen(&fen).unwrap();
            assert!(
                !pos.is_in_check(pos.side.opposite()),
                "illegal test fen {fen}"
            );
            let mut qc = MoveList::new();
            generate_pseudo_legal_quiet_checks(&pos, &mut qc);
            let mut qc_seen = HashSet::new();
            let mut qc_legal = HashSet::new();
            for &mv in qc.as_slice() {
                assert!(qc_seen.insert(mv.0), "duplicate quiet check {mv} in {fen}");
                assert!(!mv.is_capture());
                if pos.is_legal_and_gives_check(mv) {
                    qc_legal.insert(mv.0);
                }
            }

            let mut all_quiets = MoveList::new();
            generate_pseudo_legal_quiets(&pos, &mut all_quiets);
            let mut expected = HashSet::new();
            for &mv in all_quiets.as_slice() {
                if pos.is_legal_and_gives_check(mv) {
                    expected.insert(mv.0);
                }
            }
            assert_eq!(qc_legal, expected, "quiet check mismatch in {fen}");
        }
    }
}
