//! Xiangqi board state with incremental Zobrist hashing, PST sums, and history tracking.

use crate::attacks::{
    advisor_attacks, cannon_capture_attacks, cannon_threat_attacks, elephant_attacks, king_attacks,
    king_cross_mask, king_pin_candidates, knight_attackers_to, knight_attacks, pawn_attackers_to,
    pawn_attacks, rook_attacks,
};
use crate::bitboard::{Bitboard, FILE_MASKS};
use crate::eval::hce::{pst_eg, pst_mg, PIECE_PHASE};
use crate::types::{
    Color, Move, Piece, PieceKind, Square, FILES, NUM_PIECES, NUM_PIECE_KINDS, NUM_SQUARES, RANKS,
};
use crate::zobrist::{piece_key, side_key};

pub const START_FEN: &str = "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RepetitionKind {
    None,
    Draw,
    PerpetualCheckBy(Color),
    PerpetualChaseBy(Color),
}

#[derive(Clone, Copy, Debug)]
pub struct HistoryEntry {
    pub hash: u64,
    pub halfmove_clock: u16,
    pub is_capture: bool,
    pub gave_check: bool,
    pub mover: Color,
    pub mv: Move,
    pub moved: Piece,
}

#[inline]
const fn is_struct_kind(kind: PieceKind) -> bool {
    matches!(
        kind,
        PieceKind::Advisor | PieceKind::Elephant | PieceKind::Pawn
    )
}

#[derive(Clone, Copy, Debug)]
pub struct UndoInfo {
    pub captured: Option<Piece>,
    pub halfmove_clock: u16,
    pub fullmove_number: u16,
    pub hash: u64,
    pub struct_hash: u64,
    pub non_pawn_hash: [u64; 2],
    pub mg_pst: [i32; 2],
    pub eg_pst: [i32; 2],
    pub phase: i32,
}

#[derive(Clone, Debug)]
pub struct Position {
    pub bb_pieces: [Bitboard; NUM_PIECES],
    pub bb_colors: [Bitboard; 2],
    pub piece_counts: [[u8; NUM_PIECE_KINDS]; 2],
    pub total_pieces: u8,
    pub occ: Bitboard,
    pub occ_file: Bitboard,
    pub board: [Option<Piece>; NUM_SQUARES],
    pub king_sq: [Square; 2],
    pub side: Color,
    pub halfmove_clock: u16,
    pub fullmove_number: u16,
    pub hash: u64,
    pub struct_hash: u64,
    pub non_pawn_hash: [u64; 2],
    pub mg_pst: [i32; 2],
    pub eg_pst: [i32; 2],
    pub phase: i32,
    pub history: Vec<HistoryEntry>,
}

impl Default for Position {
    fn default() -> Self {
        Self::startpos()
    }
}

impl Position {
    pub fn empty() -> Self {
        Self {
            bb_pieces: [Bitboard::EMPTY; NUM_PIECES],
            bb_colors: [Bitboard::EMPTY; 2],
            piece_counts: [[0; NUM_PIECE_KINDS]; 2],
            total_pieces: 0,
            occ: Bitboard::EMPTY,
            occ_file: Bitboard::EMPTY,
            board: [None; NUM_SQUARES],
            king_sq: [
                Square::from_index_unchecked(4),
                Square::from_index_unchecked(85),
            ],
            side: Color::Red,
            halfmove_clock: 0,
            fullmove_number: 1,
            hash: 0,
            struct_hash: 0,
            non_pawn_hash: [0; 2],
            mg_pst: [0; 2],
            eg_pst: [0; 2],
            phase: 0,
            history: Vec::with_capacity(256),
        }
    }

    pub fn startpos() -> Self {
        Self::from_fen(START_FEN).expect("valid START_FEN")
    }

    #[inline]
    pub fn piece_at(&self, sq: Square) -> Option<Piece> {
        self.board[sq.index()]
    }

    #[inline]
    fn xor_split_hash(&mut self, piece: Piece, key: u64) {
        if is_struct_kind(piece.kind()) {
            self.struct_hash ^= key;
        } else {
            self.non_pawn_hash[piece.color().index()] ^= key;
        }
    }

    #[inline]
    fn put_piece(&mut self, sq: Square, piece: Piece) {
        self.board[sq.index()] = Some(piece);
        self.bb_pieces[piece.index()].set_bit(sq);
        let c = piece.color().index();
        self.bb_colors[c].set_bit(sq);
        self.piece_counts[c][piece.kind().index()] += 1;
        self.total_pieces += 1;
        self.occ.set_bit(sq);
        self.occ_file.0 |= 1u128 << sq.file_rot_index();
        let key = piece_key(piece, sq);
        self.hash ^= key;
        self.xor_split_hash(piece, key);
        self.mg_pst[c] += pst_mg(piece, sq);
        self.eg_pst[c] += pst_eg(piece, sq);
        self.phase += PIECE_PHASE[piece.kind().index()];
        if piece.kind() == PieceKind::King {
            self.king_sq[c] = sq;
        }
    }

    #[inline]
    fn remove_piece(&mut self, sq: Square) -> Piece {
        let piece = self.board[sq.index()].expect("remove_piece on empty square");
        self.board[sq.index()] = None;
        self.bb_pieces[piece.index()].clear_bit(sq);
        let c = piece.color().index();
        self.bb_colors[c].clear_bit(sq);
        self.piece_counts[c][piece.kind().index()] -= 1;
        self.total_pieces -= 1;
        self.occ.clear_bit(sq);
        self.occ_file.0 &= !(1u128 << sq.file_rot_index());
        let key = piece_key(piece, sq);
        self.hash ^= key;
        self.xor_split_hash(piece, key);
        self.mg_pst[c] -= pst_mg(piece, sq);
        self.eg_pst[c] -= pst_eg(piece, sq);
        self.phase -= PIECE_PHASE[piece.kind().index()];
        piece
    }

    #[inline]
    fn move_piece_quiet(&mut self, from: Square, to: Square, piece: Piece) {
        self.board[from.index()] = None;
        self.board[to.index()] = Some(piece);

        let from_bit = 1u128 << from.0;
        let to_bit = 1u128 << to.0;
        let delta = from_bit ^ to_bit;
        self.bb_pieces[piece.index()].0 ^= delta;
        let c = piece.color().index();
        self.bb_colors[c].0 ^= delta;
        self.occ.0 ^= delta;

        let rot_delta = (1u128 << from.file_rot_index()) ^ (1u128 << to.file_rot_index());
        self.occ_file.0 ^= rot_delta;

        let delta_key = piece_key(piece, from) ^ piece_key(piece, to);
        self.hash ^= delta_key;
        self.xor_split_hash(piece, delta_key);
        self.mg_pst[c] += pst_mg(piece, to) - pst_mg(piece, from);
        self.eg_pst[c] += pst_eg(piece, to) - pst_eg(piece, from);
        if piece.kind() == PieceKind::King {
            self.king_sq[c] = to;
        }
    }

    pub fn from_fen(fen: &str) -> Result<Self, String> {
        if fen.contains(['\r', '\n', '\0']) {
            return Err("invalid fen: unexpected control character".into());
        }
        let mut parts = fen.split_whitespace().peekable();
        let board_part = parts.next().ok_or_else(|| "missing board".to_string())?;
        let stm_part = parts.next().unwrap_or("w");
        let mut skipped_placeholders = 0u8;
        while skipped_placeholders < 2 {
            if parts
                .peek()
                .is_some_and(|t| matches!(*t, "-" | "--" | "---"))
            {
                parts.next();
                skipped_placeholders += 1;
            } else {
                break;
            }
        }
        let half = parts
            .next()
            .unwrap_or("0")
            .parse::<u16>()
            .map_err(|_| "bad halfmove".to_string())?;
        let full = parts
            .next()
            .unwrap_or("1")
            .parse::<u16>()
            .map_err(|_| "bad fullmove".to_string())?;
        if parts.next().is_some() {
            return Err("invalid fen: trailing tokens".into());
        }

        let mut pos = Self::empty();
        pos.halfmove_clock = half;
        pos.fullmove_number = full.max(1);
        pos.side = match stm_part {
            "w" | "r" | "R" => Color::Red,
            "b" | "B" => Color::Black,
            _ => return Err(format!("bad side-to-move: {stm_part}")),
        };
        if pos.side == Color::Black {
            pos.hash ^= side_key();
        }

        let ranks: Vec<&str> = board_part.split('/').collect();
        if ranks.len() != RANKS as usize {
            return Err(format!("expected 10 ranks, got {}", ranks.len()));
        }

        let mut red_kings = 0u8;
        let mut black_kings = 0u8;
        for (ri, rank_str) in ranks.iter().enumerate() {
            let fen_rank = (RANKS - 1) - ri as u8;
            let mut file = 0u8;
            for ch in rank_str.chars() {
                if let Some(d) = ch.to_digit(10) {
                    file = file
                        .checked_add(d as u8)
                        .ok_or_else(|| "file overflow".to_string())?;
                } else {
                    let piece =
                        Piece::from_fen_char(ch).ok_or_else(|| format!("bad piece {ch}"))?;
                    let sq = Square::new(file, fen_rank).ok_or_else(|| "bad square".to_string())?;
                    if piece.kind() == PieceKind::King {
                        if !crate::bitboard::PALACE_MASK[piece.color().index()].contains(sq) {
                            return Err("King outside palace in FEN".into());
                        }
                        match piece.color() {
                            Color::Red => red_kings += 1,
                            Color::Black => black_kings += 1,
                        }
                    }
                    pos.put_piece(sq, piece);
                    file += 1;
                }
                if file > FILES {
                    return Err("too many files".into());
                }
            }
            if file != FILES {
                return Err(format!("rank {fen_rank} width {file}"));
            }
        }
        if red_kings != 1 || black_kings != 1 {
            return Err("FEN must contain exactly one Red King and one Black King".into());
        }
        Ok(pos)
    }

    pub fn to_fen(&self) -> String {
        let mut out = String::with_capacity(80);
        for fen_row in 0..RANKS {
            if fen_row > 0 {
                out.push('/');
            }
            let rank = (RANKS - 1) - fen_row;
            let mut empty = 0u8;
            for file in 0..FILES {
                let sq = Square::new(file, rank).unwrap();
                match self.piece_at(sq) {
                    None => empty += 1,
                    Some(p) => {
                        if empty > 0 {
                            out.push(char::from_digit(empty as u32, 10).unwrap());
                            empty = 0;
                        }
                        out.push(p.to_fen_char());
                    }
                }
            }
            if empty > 0 {
                out.push(char::from_digit(empty as u32, 10).unwrap());
            }
        }
        let stm = match self.side {
            Color::Red => 'w',
            Color::Black => 'b',
        };
        format!(
            "{out} {stm} - - {} {}",
            self.halfmove_clock, self.fullmove_number
        )
    }

    /// True if Red King and Black King face each other on the same file with no pieces between.
    #[inline]
    pub fn kings_facing(&self) -> bool {
        let rk = self.king_sq[Color::Red.index()];
        let bk = self.king_sq[Color::Black.index()];
        if rk.file() != bk.file() {
            return false;
        }
        let f = rk.file() as usize;
        let between_mask = FILE_MASKS[f].0 & !((1u128 << (rk.0 + 1)) - 1) & ((1u128 << bk.0) - 1);
        (self.occ.0 & between_mask) == 0
    }

    /// True if `sq` is attacked by any piece of color `by` (including enemy King step/flying general).
    /// Computes the union of pseudo-legal attack squares of all pieces belonging to `by`.
    #[inline]
    pub fn attacked_squares_by(&self, by: Color) -> Bitboard {
        let mut out = king_attacks(self.king_sq[by.index()]);
        for from in self.bb_pieces[Piece::new(by, PieceKind::Advisor).index()] {
            out |= advisor_attacks(from);
        }
        for from in self.bb_pieces[Piece::new(by, PieceKind::Elephant).index()] {
            out |= elephant_attacks(from, self.occ);
        }
        for from in self.bb_pieces[Piece::new(by, PieceKind::Knight).index()] {
            out |= knight_attacks(from, self.occ);
        }
        for from in self.bb_pieces[Piece::new(by, PieceKind::Rook).index()] {
            out |= rook_attacks(from, self.occ, self.occ_file);
        }
        for from in self.bb_pieces[Piece::new(by, PieceKind::Cannon).index()] {
            out |= cannon_threat_attacks(from, self.occ, self.occ_file);
        }
        for from in self.bb_pieces[Piece::new(by, PieceKind::Pawn).index()] {
            out |= pawn_attacks(by, from);
        }
        out
    }

    #[inline]
    pub fn is_square_attacked(&self, sq: Square, by: Color) -> bool {
        let rooks = self.bb_pieces[Piece::new(by, PieceKind::Rook).index()];
        let cannons = self.bb_pieces[Piece::new(by, PieceKind::Cannon).index()];
        let knights = self.bb_pieces[Piece::new(by, PieceKind::Knight).index()];
        let pawns = self.bb_pieces[Piece::new(by, PieceKind::Pawn).index()];
        let king = self.bb_pieces[Piece::new(by, PieceKind::King).index()];

        if (pawn_attackers_to(sq, by) & pawns).is_not_empty() {
            return true;
        }
        if (knight_attackers_to(sq, self.occ) & knights).is_not_empty() {
            return true;
        }
        let rook_rays = rook_attacks(sq, self.occ, self.occ_file);
        if (rook_rays & rooks).is_not_empty() || (king_attacks(sq) & king).is_not_empty() {
            return true;
        }
        if (cannon_capture_attacks(sq, self.occ, self.occ_file) & cannons).is_not_empty() {
            return true;
        }
        let advisors = self.bb_pieces[Piece::new(by, PieceKind::Advisor).index()];
        if (advisor_attacks(sq) & advisors).is_not_empty() {
            return true;
        }
        let elephants = self.bb_pieces[Piece::new(by, PieceKind::Elephant).index()];
        (elephant_attacks(sq, self.occ) & elephants).is_not_empty()
    }

    /// True if `color`'s King is in check (or kings face each other).
    #[inline]
    pub fn is_in_check(&self, color: Color) -> bool {
        let ksq = self.king_sq[color.index()];
        let by = color.opposite();

        let pawns = self.bb_pieces[Piece::new(by, PieceKind::Pawn).index()];
        if (pawn_attackers_to(ksq, by) & pawns).is_not_empty() {
            return true;
        }
        let knights = self.bb_pieces[Piece::new(by, PieceKind::Knight).index()];
        if (knight_attackers_to(ksq, self.occ) & knights).is_not_empty() {
            return true;
        }
        let rooks = self.bb_pieces[Piece::new(by, PieceKind::Rook).index()];
        let opp_king = self.bb_pieces[Piece::new(by, PieceKind::King).index()];
        let rook_rays = rook_attacks(ksq, self.occ, self.occ_file);
        if (rook_rays & (rooks | opp_king)).is_not_empty() {
            return true;
        }
        let cannons = self.bb_pieces[Piece::new(by, PieceKind::Cannon).index()];
        (cannon_capture_attacks(ksq, self.occ, self.occ_file) & cannons).is_not_empty()
    }

    #[inline]
    pub fn make_move(&mut self, mv: Move) -> UndoInfo {
        let prev_hash = self.hash;
        let undo = UndoInfo {
            captured: self.piece_at(mv.to_sq()),
            halfmove_clock: self.halfmove_clock,
            fullmove_number: self.fullmove_number,
            hash: prev_hash,
            struct_hash: self.struct_hash,
            non_pawn_hash: self.non_pawn_hash,
            mg_pst: self.mg_pst,
            eg_pst: self.eg_pst,
            phase: self.phase,
        };

        let mover = self.side;
        let from = mv.from_sq();
        let to = mv.to_sq();
        let moved = self.piece_at(from).expect("make_move missing source piece");

        if let Some(_cap) = undo.captured {
            self.remove_piece(to);
            self.halfmove_clock = 0;
        } else {
            self.halfmove_clock = self.halfmove_clock.saturating_add(1);
        }

        self.move_piece_quiet(from, to, moved);

        if mover == Color::Black {
            self.fullmove_number = self.fullmove_number.saturating_add(1);
        }
        self.side = mover.opposite();
        self.hash ^= side_key();

        let is_capture = undo.captured.is_some();
        // Only quiet moves pay for gave_check tracking; capture TT/LMR checks use in_check_current.
        let gave_check = if is_capture {
            false
        } else {
            self.is_in_check(self.side)
        };
        self.history.push(HistoryEntry {
            hash: prev_hash,
            halfmove_clock: undo.halfmove_clock,
            is_capture,
            gave_check,
            mover,
            mv,
            moved,
        });

        undo
    }

    /// True if the most recent quiet move in `history` gave check.
    #[inline]
    pub fn last_move_gave_check(&self) -> bool {
        self.history.last().is_some_and(|h| h.gave_check)
    }

    /// True if `self.side` is currently in check, reusing `HistoryEntry::gave_check`
    /// in `O(1)` when the previous move was a quiet non-null move.
    #[inline]
    pub fn in_check_current(&self) -> bool {
        match self.history.last() {
            Some(h) if !h.is_capture && !h.mv.is_none() => h.gave_check,
            _ => self.is_in_check(self.side),
        }
    }

    #[inline]
    pub fn unmake_move(&mut self, mv: Move, undo: UndoInfo) {
        self.history.pop();
        let from = mv.from_sq();
        let to = mv.to_sq();
        self.side = self.side.opposite();

        let moved = self.piece_at(to).expect("unmake_move missing dest piece");
        self.move_piece_board_only(to, from, moved);

        if let Some(cap) = undo.captured {
            self.restore_board_piece(to, cap);
        }

        self.halfmove_clock = undo.halfmove_clock;
        self.fullmove_number = undo.fullmove_number;
        self.hash = undo.hash;
        self.struct_hash = undo.struct_hash;
        self.non_pawn_hash = undo.non_pawn_hash;
        self.mg_pst = undo.mg_pst;
        self.eg_pst = undo.eg_pst;
        self.phase = undo.phase;
    }

    #[inline]
    pub fn try_make_move(&mut self, mv: Move) -> Option<UndoInfo> {
        let known_not_in_check = self
            .history
            .last()
            .is_some_and(|h| !h.is_capture && !h.mv.is_none() && !h.gave_check);
        self.try_make_move_fast(mv, !known_not_in_check)
    }

    /// Fast pseudo-legal-to-legal transition skipping full `is_in_check(mover)` whenever
    /// `!currently_in_check` and moving a non-King piece cannot expose a slider, Cannon-screen,
    /// flying-general, or diagonal Knight-leg check against `mover`'s King.
    #[inline]
    pub fn try_make_move_fast(&mut self, mv: Move, currently_in_check: bool) -> Option<UndoInfo> {
        let from = mv.from_sq();
        let to = mv.to_sq();
        let mover = self.side;
        let moved = self
            .piece_at(from)
            .expect("try_make_move missing source piece");
        let captured = self.piece_at(to);

        if let Some(cap) = captured {
            self.clear_board_piece(to, cap);
        }
        self.move_piece_board_only(from, to, moved);

        let need_verify = if currently_in_check || moved.kind() == PieceKind::King {
            true
        } else {
            let ksq = self.king_sq[mover.index()];
            let cross = king_cross_mask(ksq);
            let pin_cands = king_pin_candidates(ksq);
            let from_bit = 1u128 << from.0;
            let to_bit = 1u128 << to.0;
            let touches_cross = ((from_bit | to_bit) & cross.0) != 0;
            let touches_diag_leg = (from_bit & (pin_cands.0 & !cross.0)) != 0;
            if !touches_cross && !touches_diag_leg {
                false
            } else {
                let opp = mover.opposite();
                let slider_threat = touches_cross && {
                    let sliders = self.bb_pieces[Piece::new(opp, PieceKind::Rook).index()]
                        | self.bb_pieces[Piece::new(opp, PieceKind::Cannon).index()]
                        | self.bb_pieces[Piece::new(opp, PieceKind::King).index()];
                    (sliders & cross).is_not_empty()
                };
                let knight_threat = touches_diag_leg
                    && self.piece_counts[opp.index()][PieceKind::Knight.index()] > 0;
                slider_threat || knight_threat
            }
        };

        if need_verify && self.is_in_check(mover) {
            self.move_piece_board_only(to, from, moved);
            if let Some(cap) = captured {
                self.restore_board_piece(to, cap);
            }
            return None;
        }

        let prev_hash = self.hash;
        let undo = UndoInfo {
            captured,
            halfmove_clock: self.halfmove_clock,
            fullmove_number: self.fullmove_number,
            hash: prev_hash,
            struct_hash: self.struct_hash,
            non_pawn_hash: self.non_pawn_hash,
            mg_pst: self.mg_pst,
            eg_pst: self.eg_pst,
            phase: self.phase,
        };

        let c = moved.color().index();
        if let Some(cap) = captured {
            let cc = cap.color().index();
            let cap_key = piece_key(cap, to);
            self.hash ^= cap_key;
            self.xor_split_hash(cap, cap_key);
            self.mg_pst[cc] -= pst_mg(cap, to);
            self.eg_pst[cc] -= pst_eg(cap, to);
            self.phase -= PIECE_PHASE[cap.kind().index()];
            self.halfmove_clock = 0;
        } else {
            self.halfmove_clock = self.halfmove_clock.saturating_add(1);
        }

        let mv_key = piece_key(moved, from) ^ piece_key(moved, to);
        self.hash ^= mv_key ^ side_key();
        self.xor_split_hash(moved, mv_key);
        self.mg_pst[c] += pst_mg(moved, to) - pst_mg(moved, from);
        self.eg_pst[c] += pst_eg(moved, to) - pst_eg(moved, from);

        if mover == Color::Black {
            self.fullmove_number = self.fullmove_number.saturating_add(1);
        }
        self.side = mover.opposite();

        let is_capture = captured.is_some();
        let gave_check = if is_capture {
            false
        } else {
            self.is_in_check(self.side)
        };
        self.history.push(HistoryEntry {
            hash: prev_hash,
            halfmove_clock: undo.halfmove_clock,
            is_capture,
            gave_check,
            mover,
            mv,
            moved,
        });

        Some(undo)
    }

    /// Fast O(1) pseudo-legal validation for TT / killer / countermove probes.
    #[inline]
    pub fn is_pseudo_legal(&self, mv: Move) -> bool {
        if mv.is_none() {
            return false;
        }
        let from = mv.from_sq();
        let to = mv.to_sq();
        if from == to || from.index() >= NUM_SQUARES || to.index() >= NUM_SQUARES {
            return false;
        }
        let Some(piece) = self.piece_at(from) else {
            return false;
        };
        if piece.color() != self.side {
            return false;
        }
        let cap = self.piece_at(to);
        if mv.is_capture() != cap.is_some() {
            return false;
        }
        if let Some(c) = cap {
            if c.color() == self.side || c.kind() == PieceKind::King {
                return false;
            }
        }
        let attacks = match piece.kind() {
            PieceKind::King => king_attacks(from),
            PieceKind::Advisor => advisor_attacks(from),
            PieceKind::Elephant => elephant_attacks(from, self.occ),
            PieceKind::Knight => knight_attacks(from, self.occ),
            PieceKind::Rook => rook_attacks(from, self.occ, self.occ_file),
            PieceKind::Cannon => {
                if cap.is_some() {
                    cannon_capture_attacks(from, self.occ, self.occ_file)
                } else {
                    rook_attacks(from, self.occ, self.occ_file)
                }
            }
            PieceKind::Pawn => pawn_attacks(self.side, from),
        };
        attacks.contains(to)
    }

    #[inline]
    pub fn is_legal_pseudo_move(&mut self, mv: Move) -> bool {
        self.with_board_move(mv, |pos, us| !pos.is_in_check(us))
    }

    #[inline]
    pub fn is_legal_and_gives_check(&mut self, mv: Move) -> bool {
        self.with_board_move(mv, |pos, us| {
            !pos.is_in_check(us) && pos.is_in_check(us.opposite())
        })
    }

    pub fn has_any_legal_move(&mut self) -> bool {
        let mut pseudo = crate::movegen::MoveList::new();
        crate::movegen::generate_pseudo_legal(self, &mut pseudo, false);
        pseudo
            .as_slice()
            .iter()
            .any(|&mv| self.is_legal_pseudo_move(mv))
    }

    #[inline]
    pub fn make_null_move(&mut self) -> UndoInfo {
        let prev_hash = self.hash;
        let undo = UndoInfo {
            captured: None,
            halfmove_clock: self.halfmove_clock,
            fullmove_number: self.fullmove_number,
            hash: prev_hash,
            struct_hash: self.struct_hash,
            non_pawn_hash: self.non_pawn_hash,
            mg_pst: self.mg_pst,
            eg_pst: self.eg_pst,
            phase: self.phase,
        };
        let mover = self.side;
        self.side = mover.opposite();
        self.hash ^= side_key();
        self.halfmove_clock = self.halfmove_clock.saturating_add(1);
        self.history.push(HistoryEntry {
            hash: prev_hash,
            halfmove_clock: undo.halfmove_clock,
            is_capture: false,
            gave_check: false,
            mover,
            mv: Move::NONE,
            moved: Piece::new(mover, PieceKind::King),
        });
        undo
    }

    #[inline]
    pub fn unmake_null_move(&mut self, undo: UndoInfo) {
        self.history.pop();
        self.side = self.side.opposite();
        self.halfmove_clock = undo.halfmove_clock;
        self.fullmove_number = undo.fullmove_number;
        self.hash = undo.hash;
        self.struct_hash = undo.struct_hash;
        self.non_pawn_hash = undo.non_pawn_hash;
    }

    /// True if `side` has at least one Rook, Knight, Cannon, or Pawn (used for NMP zugzwang guard).
    #[inline]
    pub fn has_attacking_material(&self, color: Color) -> bool {
        let pc = &self.piece_counts[color.index()];
        (pc[PieceKind::Rook.index()]
            | pc[PieceKind::Knight.index()]
            | pc[PieceKind::Cannon.index()]
            | pc[PieceKind::Pawn.index()])
            != 0
    }

    /// Detects repetition against `history` since the last irreversible capture (`search_ply > 0`
    /// flags 1st repeat inside the search tree and 3-fold across prior game history).
    pub fn repetition_status(&self, search_ply: usize) -> RepetitionKind {
        self.repetition_status_inner(search_ply, false)
    }

    /// Game-level 3-fold repetition and perpetual check/chase adjudication for self-play / matches.
    pub fn game_repetition_status(&self) -> RepetitionKind {
        self.repetition_status_inner(0, true)
    }

    fn repetition_status_inner(
        &self,
        search_ply: usize,
        allow_root_threefold: bool,
    ) -> RepetitionKind {
        if (!allow_root_threefold && search_ply == 0)
            || self.halfmove_clock < 4
            || self.history.len() < 4
        {
            return RepetitionKind::None;
        }
        let len = self.history.len();
        let mut us_all_checks = true;
        let mut opp_all_checks = true;
        let us = self.side;

        let mut i = len;
        while i > 0 {
            i -= 1;
            let entry = &self.history[i];
            if entry.is_capture || entry.mv.is_none() {
                break;
            }
            if entry.mover == us {
                us_all_checks &= entry.gave_check;
            } else {
                opp_all_checks &= entry.gave_check;
            }
            if entry.hash == self.hash {
                // In search, even first repeat flags cycle; only enforce 3-fold across game history
                // when the cycle started before the search root (`distance > search_ply`).
                let cycle_len = len - i;
                let inside_search = search_ply > 0 && cycle_len <= search_ply;
                let mut prior_repeats = 0usize;
                if !inside_search {
                    let mut j = i;
                    while j > 0 {
                        j -= 1;
                        if self.history[j].hash == self.hash {
                            prior_repeats += 1;
                            break;
                        }
                        if self.history[j].is_capture || self.history[j].mv.is_none() {
                            break;
                        }
                    }
                }
                if inside_search || prior_repeats >= 1 {
                    return match (us_all_checks, opp_all_checks) {
                        (false, true) => RepetitionKind::PerpetualCheckBy(us.opposite()),
                        (true, false) => RepetitionKind::PerpetualCheckBy(us),
                        (false, false) => self.detect_perpetual_chase(i),
                        (true, true) => RepetitionKind::Draw,
                    };
                }
            }
        }
        RepetitionKind::None
    }

    #[inline]
    fn clone_board_only(&self) -> Self {
        Self {
            bb_pieces: self.bb_pieces,
            bb_colors: self.bb_colors,
            piece_counts: self.piece_counts,
            total_pieces: self.total_pieces,
            occ: self.occ,
            occ_file: self.occ_file,
            board: self.board,
            king_sq: self.king_sq,
            side: self.side,
            halfmove_clock: self.halfmove_clock,
            fullmove_number: self.fullmove_number,
            hash: self.hash,
            struct_hash: self.struct_hash,
            non_pawn_hash: self.non_pawn_hash,
            mg_pst: self.mg_pst,
            eg_pst: self.eg_pst,
            phase: self.phase,
            history: Vec::new(),
        }
    }

    #[inline]
    fn move_piece_board_only(&mut self, from: Square, to: Square, piece: Piece) {
        self.board[from.index()] = None;
        self.board[to.index()] = Some(piece);

        let delta = (1u128 << from.0) ^ (1u128 << to.0);
        self.bb_pieces[piece.index()].0 ^= delta;
        self.bb_colors[piece.color().index()].0 ^= delta;
        self.occ.0 ^= delta;
        self.occ_file.0 ^= (1u128 << from.file_rot_index()) ^ (1u128 << to.file_rot_index());
        if piece.kind() == PieceKind::King {
            self.king_sq[piece.color().index()] = to;
        }
    }

    #[inline]
    fn clear_board_piece(&mut self, sq: Square, piece: Piece) {
        self.board[sq.index()] = None;
        self.bb_pieces[piece.index()].clear_bit(sq);
        self.bb_colors[piece.color().index()].clear_bit(sq);
        self.piece_counts[piece.color().index()][piece.kind().index()] -= 1;
        self.total_pieces -= 1;
        self.occ.clear_bit(sq);
        self.occ_file.0 &= !(1u128 << sq.file_rot_index());
    }

    #[inline]
    fn restore_board_piece(&mut self, sq: Square, piece: Piece) {
        self.board[sq.index()] = Some(piece);
        self.bb_pieces[piece.index()].set_bit(sq);
        self.bb_colors[piece.color().index()].set_bit(sq);
        self.piece_counts[piece.color().index()][piece.kind().index()] += 1;
        self.total_pieces += 1;
        self.occ.set_bit(sq);
        self.occ_file.0 |= 1u128 << sq.file_rot_index();
    }

    #[inline]
    fn with_board_move<R>(&mut self, mv: Move, f: impl FnOnce(&mut Self, Color) -> R) -> R {
        let from = mv.from_sq();
        let to = mv.to_sq();
        let mover = self
            .piece_at(from)
            .expect("with_board_move missing source piece");
        let us = mover.color();
        let captured = self.piece_at(to);

        if let Some(cap) = captured {
            self.clear_board_piece(to, cap);
        }
        self.move_piece_board_only(from, to, mover);
        let res = f(self, us);
        self.move_piece_board_only(to, from, mover);
        if let Some(cap) = captured {
            self.restore_board_piece(to, cap);
        }
        res
    }

    fn threatened_enemy_ids(&mut self, ids: &[u8; NUM_SQUARES], attacker_color: Color) -> u32 {
        let opp = attacker_color.opposite();
        let opp_king = Piece::new(opp, PieceKind::King);
        let opp_pawn = Piece::new(opp, PieceKind::Pawn);
        let our_king = Piece::new(attacker_color, PieceKind::King);
        let our_pawn = Piece::new(attacker_color, PieceKind::Pawn);

        let mut targets = self.bb_colors[opp.index()] & !self.bb_pieces[opp_king.index()];
        let uncrossed_pawns = self.bb_pieces[opp_pawn.index()]
            & match opp {
                Color::Red => crate::bitboard::RED_HALF,
                Color::Black => crate::bitboard::BLACK_HALF,
            };
        targets &= !uncrossed_pawns;

        let eligible_attackers =
            self.occ & !(self.bb_pieces[our_king.index()] | self.bb_pieces[our_pawn.index()]);

        let mut all_mask = 0u32;

        for t in targets {
            let id = ids[t.index()];
            if id == 0 {
                continue;
            }
            if self.piece_at(t).is_none() {
                continue;
            }
            let bit = 1u32 << (id - 1);
            let atts = crate::search::see::attackers_to(
                self,
                t,
                self.occ,
                self.occ_file,
                attacker_color,
                eligible_attackers,
            );
            if atts.is_empty() {
                continue;
            }

            for from in atts {
                let cap_mv = Move::new(from, t, true);
                if !self.is_legal_pseudo_move(cap_mv) {
                    continue;
                }
                if crate::search::see::see_ge(self, cap_mv, 1) {
                    all_mask |= bit;
                    break;
                }
            }
        }

        all_mask
    }

    fn detect_perpetual_chase(&self, cycle_start: usize) -> RepetitionKind {
        let len = self.history.len();
        if cycle_start >= len {
            return RepetitionKind::Draw;
        }
        let mut sim = self.clone_board_only();
        for entry in self.history[cycle_start..len].iter().rev() {
            if entry.mv.is_none() || entry.is_capture {
                return RepetitionKind::Draw;
            }
            sim.side = entry.mover;
            sim.move_piece_board_only(entry.mv.to_sq(), entry.mv.from_sq(), entry.moved);
        }

        let mut ids = [0u8; NUM_SQUARES];
        let mut next_id = 1u8;
        for (sq_idx, slot) in sim.board.iter().enumerate() {
            if slot.is_some() && next_id <= 32 {
                ids[sq_idx] = next_id;
                next_id += 1;
            }
        }

        let mut chased = [u32::MAX; 2];
        let mut had_non_check = [false; 2];

        for entry in &self.history[cycle_start..len] {
            let mover = entry.mover;
            let mv = entry.mv;
            let from = mv.from_sq();
            let to = mv.to_sq();

            if entry.gave_check {
                sim.move_piece_board_only(from, to, entry.moved);
                sim.side = mover.opposite();
                ids[to.index()] = ids[from.index()];
                ids[from.index()] = 0;
                continue;
            }

            let before_mask = sim.threatened_enemy_ids(&ids, mover);
            sim.move_piece_board_only(from, to, entry.moved);
            sim.side = mover.opposite();
            ids[to.index()] = ids[from.index()];
            ids[from.index()] = 0;

            let after_mask = sim.threatened_enemy_ids(&ids, mover);
            let chased_this_ply = after_mask & !before_mask;
            had_non_check[mover.index()] = true;
            chased[mover.index()] &= chased_this_ply;
        }

        let red_foul = had_non_check[Color::Red.index()] && chased[Color::Red.index()] != 0;
        let black_foul = had_non_check[Color::Black.index()] && chased[Color::Black.index()] != 0;
        match (red_foul, black_foul) {
            (true, false) => RepetitionKind::PerpetualChaseBy(Color::Red),
            (false, true) => RepetitionKind::PerpetualChaseBy(Color::Black),
            _ => RepetitionKind::Draw,
        }
    }

    /// Applies a 4-char UCI move string (like `h2e2`) if legal.
    pub fn apply_uci_move(&mut self, uci: &str) -> Result<Move, String> {
        let Some(parsed) = Move::from_uci(uci) else {
            return Err(format!("illegal uci move: {uci}"));
        };
        let mut buf = crate::movegen::MoveList::new();
        crate::movegen::generate_legal(self, &mut buf);
        for &mv in buf.as_slice() {
            if mv.same_coords(parsed) {
                self.make_move(mv);
                return Ok(mv);
            }
        }
        Err(format!("illegal uci move: {uci}"))
    }

    /// Formats a move `mv` on `self` into 4-character Chinese Xiangqi notation (e.g. `"炮二平五"`).
    pub fn move_to_chinese(&self, mv: Move) -> Result<String, String> {
        crate::notation::move_to_chinese(self, mv)
    }

    /// Parses a 4-character Chinese Xiangqi move string (e.g. `"炮二平五"`, `"马8进7"`) if legal.
    pub fn parse_chinese_move(&mut self, notation: &str) -> Result<Move, String> {
        crate::notation::parse_chinese_move(self, notation)
    }

    /// Applies a 4-character Chinese Xiangqi move string (e.g. `"炮二平五"`) if legal.
    pub fn apply_chinese_move(&mut self, notation: &str) -> Result<Move, String> {
        let mv = crate::notation::parse_chinese_move(self, notation)?;
        self.make_move(mv);
        Ok(mv)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incremental_split_hashes_match_from_fen_and_unmake() {
        let mut pos = Position::from_fen(
            "r1bakab1r/9/1cn2nc2/p1p1p1p1p/9/2P6/P3P1P1P/1C2C1N2/9/RNBAKABR1 w - - 0 1",
        )
        .unwrap();
        let initial_struct = pos.struct_hash;
        let initial_non_pawn = pos.non_pawn_hash;
        let initial_ref = Position::from_fen(&pos.to_fen()).unwrap();
        assert_eq!(initial_struct, initial_ref.struct_hash);
        assert_eq!(initial_non_pawn, initial_ref.non_pawn_hash);

        let null_u = pos.make_null_move();
        assert_eq!(pos.struct_hash, initial_struct);
        assert_eq!(pos.non_pawn_hash, initial_non_pawn);
        pos.unmake_null_move(null_u);
        assert_eq!(pos.struct_hash, initial_struct);
        assert_eq!(pos.non_pawn_hash, initial_non_pawn);

        let mut list = crate::movegen::MoveList::new();
        crate::movegen::generate_legal(&mut pos, &mut list);
        assert!(!list.as_slice().is_empty());

        for (idx, &mv) in list.as_slice().iter().enumerate() {
            if idx % 2 == 0 {
                let undo = pos.make_move(mv);
                let ref_pos = Position::from_fen(&pos.to_fen()).unwrap();
                assert_eq!(pos.hash, ref_pos.hash);
                assert_eq!(pos.struct_hash, ref_pos.struct_hash);
                assert_eq!(pos.non_pawn_hash, ref_pos.non_pawn_hash);

                let mut sub = crate::movegen::MoveList::new();
                crate::movegen::generate_legal(&mut pos, &mut sub);
                if let Some(&reply) = sub.as_slice().first() {
                    let u2 = pos.make_move(reply);
                    let ref2 = Position::from_fen(&pos.to_fen()).unwrap();
                    assert_eq!(pos.struct_hash, ref2.struct_hash);
                    assert_eq!(pos.non_pawn_hash, ref2.non_pawn_hash);
                    pos.unmake_move(reply, u2);
                }

                pos.unmake_move(mv, undo);
            } else if let Some(undo) = pos.try_make_move(mv) {
                let ref_pos = Position::from_fen(&pos.to_fen()).unwrap();
                assert_eq!(pos.hash, ref_pos.hash);
                assert_eq!(pos.struct_hash, ref_pos.struct_hash);
                assert_eq!(pos.non_pawn_hash, ref_pos.non_pawn_hash);
                pos.unmake_move(mv, undo);
            }
            assert_eq!(pos.struct_hash, initial_struct);
            assert_eq!(pos.non_pawn_hash, initial_non_pawn);
        }
    }

    #[test]
    fn is_pseudo_legal_matches_generate_pseudo_legal_exactly() {
        let fens = [
            START_FEN,
            "r1bakab1r/9/1cn2nc2/p1p1p1p1p/9/2P6/P3P1P1P/1C2C1N2/9/RNBAKABR1 b - - 1 2",
            "3ak4/4a4/9/4R4/9/9/9/9/4p4/3K5 w - - 0 1",
            "2bakab2/9/4c4/p1p3p1p/4n4/6P2/P1P5P/1C2C4/9/RNBAKABNR w - - 0 1",
            "4k4/4a4/4P4/9/9/9/9/4C4/9/3AK4 w - - 0 1",
        ];
        for fen in fens {
            let pos = Position::from_fen(fen).unwrap();
            let mut gen = crate::movegen::MoveList::new();
            crate::movegen::generate_pseudo_legal(&pos, &mut gen, false);
            let mut gen_set = std::collections::HashSet::new();
            for &mv in gen.as_slice() {
                assert!(
                    pos.is_pseudo_legal(mv),
                    "expected pseudo-legal {mv} in {fen}"
                );
                gen_set.insert(mv.0);
            }
            for f in 0..NUM_SQUARES {
                let from = Square::from_index_unchecked(f as u8);
                for t in 0..NUM_SQUARES {
                    let to = Square::from_index_unchecked(t as u8);
                    for is_cap in [false, true] {
                        let mv = Move::new(from, to, is_cap);
                        let expected = gen_set.contains(&mv.0);
                        assert_eq!(
                            pos.is_pseudo_legal(mv),
                            expected,
                            "mismatch for {mv} (cap={is_cap}) in {fen}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn attacked_squares_by_matches_is_square_attacked_all_squares() {
        let fens = [
            START_FEN,
            "r1bakab1r/9/1cn2nc2/p1p1p1p1p/9/2P6/P3P1P1P/1C2C1N2/9/RNBAKABR1 b - - 1 2",
            "3ak4/4a4/9/4R4/9/9/9/9/4p4/3K5 w - - 0 1",
            "2bakab2/9/4c4/p1p3p1p/4n4/6P2/P1P5P/1C2C4/9/RNBAKABNR w - - 0 1",
            "4k4/4a4/4P4/9/9/9/9/4C4/9/3AK4 w - - 0 1",
        ];
        for fen in fens {
            let pos = Position::from_fen(fen).unwrap();
            for by in [Color::Red, Color::Black] {
                let bb = pos.attacked_squares_by(by);
                for idx in 0..NUM_SQUARES {
                    let sq = Square::from_index_unchecked(idx as u8);
                    assert_eq!(
                        bb.contains(sq),
                        pos.is_square_attacked(sq, by),
                        "attack mismatch for {by:?} sq={sq} in {fen}"
                    );
                }
            }
        }
    }

    #[test]
    fn king_cross_fast_legality_matches_full_check() {
        let mut fens: Vec<String> = vec![
            START_FEN.into(),
            // Diagonal knight-leg pin at palace corner OUTSIDE palace (`c2` leg for Red King at `d1`, Black Knight at `b4`)
            "4k4/9/9/9/9/1n7/9/2P6/3K5/9 w - - 0 1".into(),
            "4k4/9/9/9/9/7n1/9/6P2/5K3/9 w - - 0 1".into(),
            // Double-cannon screen removal + empty cannon screen insertion onto King cross
            "4k4/9/4c4/4c4/9/4R4/9/2N6/4K4/9 w - - 0 1".into(),
            "4k4/9/9/4c4/9/9/2R6/9/4K4/9 w - - 0 1".into(),
            // Flying general unblocking + capture of checking slider
            "4k4/9/9/4r4/9/4R4/9/9/9/4K4 w - - 0 1".into(),
            "4k4/9/9/9/9/9/4R4/4C4/9/4K4 w - - 0 1".into(),
        ];
        // Generate ~2,600 varied positions by walking randomized pseudo-legal & capture plies
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..320 {
            let mut p = Position::startpos();
            for _ in 0..10 {
                let mut ml = crate::movegen::MoveList::new();
                crate::movegen::generate_legal(&mut p, &mut ml);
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
            let in_check = pos.is_in_check(pos.side);
            let mut pseudo = crate::movegen::MoveList::new();
            crate::movegen::generate_pseudo_legal(&pos, &mut pseudo, false);

            let assert_counts = |p: &Position| {
                let mut tot = 0u8;
                for c in [Color::Red, Color::Black] {
                    for k in 0..NUM_PIECE_KINDS {
                        let expected = p.bb_pieces[c.index() * NUM_PIECE_KINDS + k].count() as u8;
                        assert_eq!(
                            p.piece_counts[c.index()][k],
                            expected,
                            "count mismatch {fen}"
                        );
                        tot += expected;
                    }
                }
                assert_eq!(p.total_pieces, tot, "total_pieces mismatch {fen}");
                assert_eq!(p.occ.count() as u8, tot, "occ mismatch {fen}");
            };
            assert_counts(&pos);

            for &mv in pseudo.as_slice() {
                let expected = pos.with_board_move(mv, |p, us| !p.is_in_check(us));
                let fast = pos.try_make_move_fast(mv, in_check);
                assert_eq!(
                    fast.is_some(),
                    expected,
                    "fast legality mismatch on {mv} (in_check={in_check}) in {fen}"
                );
                if let Some(u) = fast {
                    assert_counts(&pos);
                    if u.captured.is_none() {
                        assert_eq!(
                            pos.last_move_gave_check(),
                            pos.is_in_check(pos.side),
                            "gave_check mismatch on {mv} in {fen}"
                        );
                    }
                    pos.unmake_move(mv, u);
                }
                assert_counts(&pos);
            }
        }
    }
}
