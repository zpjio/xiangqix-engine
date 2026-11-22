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

pub fn generate_pseudo_legal(pos: &Position, out: &mut MoveList, captures_only: bool) {
    out.clear();
    let us = pos.side;
    let opp_king = pos.bb_pieces[Piece::new(us.opposite(), PieceKind::King).index()];
    let opp = pos.bb_colors[us.opposite().index()] & !opp_king;
    let not_us = !pos.bb_colors[us.index()] & !opp_king;
    let target_mask = if captures_only { opp } else { not_us };

    // King
    let ksq = pos.king_sq[us.index()];
    push_targets(ksq, king_attacks(ksq) & target_mask, opp, out);

    // Advisors
    for from in pos.bb_pieces[Piece::new(us, PieceKind::Advisor).index()] {
        push_targets(from, advisor_attacks(from) & target_mask, opp, out);
    }

    // Elephants
    for from in pos.bb_pieces[Piece::new(us, PieceKind::Elephant).index()] {
        push_targets(
            from,
            elephant_attacks(from, pos.occ) & target_mask,
            opp,
            out,
        );
    }

    // Knights
    for from in pos.bb_pieces[Piece::new(us, PieceKind::Knight).index()] {
        push_targets(from, knight_attacks(from, pos.occ) & target_mask, opp, out);
    }

    // Rooks
    for from in pos.bb_pieces[Piece::new(us, PieceKind::Rook).index()] {
        push_targets(
            from,
            rook_attacks(from, pos.occ, pos.occ_file) & target_mask,
            opp,
            out,
        );
    }

    // Cannons: quiet moves use non-capture rook rays onto empty squares; captures jump over 1 screen.
    let empty = !pos.occ;
    for from in pos.bb_pieces[Piece::new(us, PieceKind::Cannon).index()] {
        if !captures_only {
            let quiets = rook_attacks(from, pos.occ, pos.occ_file) & empty;
            for to in quiets {
                out.push(Move::new(from, to, false));
            }
        }
        let caps = cannon_capture_attacks(from, pos.occ, pos.occ_file) & opp;
        for to in caps {
            out.push(Move::new(from, to, true));
        }
    }

    // Pawns
    for from in pos.bb_pieces[Piece::new(us, PieceKind::Pawn).index()] {
        push_targets(from, pawn_attacks(us, from) & target_mask, opp, out);
    }
}

pub fn generate_legal(pos: &mut Position, out: &mut MoveList) {
    let mut pseudo = MoveList::new();
    generate_pseudo_legal(pos, &mut pseudo, false);
    out.clear();
    let us = pos.side;
    for &mv in pseudo.as_slice() {
        let undo = pos.make_move(mv);
        let legal = !pos.is_in_check(us);
        pos.unmake_move(mv, undo);
        if legal {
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
    let us = pos.side;
    if depth == 1 {
        let mut count = 0u64;
        for &mv in pseudo.as_slice() {
            let undo = pos.make_move(mv);
            if !pos.is_in_check(us) {
                count += 1;
            }
            pos.unmake_move(mv, undo);
        }
        return count;
    }
    let mut nodes = 0u64;
    for &mv in pseudo.as_slice() {
        let undo = pos.make_move(mv);
        if !pos.is_in_check(us) {
            nodes += perft(pos, depth - 1);
        }
        pos.unmake_move(mv, undo);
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
