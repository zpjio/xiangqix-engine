//! Stack-allocated move generation and Perft verification.

use crate::attacks::{
    advisor_attacks, cannon_capture_attacks, elephant_attacks, king_attacks, knight_attacks,
    pawn_attacks, rook_attacks,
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
}
