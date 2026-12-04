//! Move ordering heuristics: TT move, exact SEE + Capture History + MVV-LVA, Killers, Countermove, History.

use crate::bitboard::Bitboard;
use crate::movegen::{
    generate_pseudo_legal, generate_pseudo_legal_evasions, generate_pseudo_legal_quiets, MoveList,
    MAX_MOVES,
};
use crate::position::Position;
use crate::search::see::{piece_see_value, see_ge};
use crate::types::{
    Move, Piece, Square, MATE_THRESHOLD, MAX_PLY, NUM_PIECES, NUM_PIECE_KINDS, NUM_SQUARES,
};

pub const MAX_HISTORY: i32 = 32_768;
pub const MAX_CONT_HISTORY: i32 = 16_384;
pub const CORR_HIST_SIZE: usize = 16_384;
pub const CORR_HIST_MASK: usize = CORR_HIST_SIZE - 1;
pub const MAX_CORR_HIST: i32 = 8_192;
pub const CONT_NONE: usize = NUM_PIECES * NUM_SQUARES;
pub const CONT_SLOTS: usize = CONT_NONE + 1;

#[inline]
fn cont_corr_index(prev1: Option<(usize, usize)>, prev2: Option<(usize, usize)>) -> Option<usize> {
    let (p1, to1) = prev1?;
    let s1 = p1 * NUM_SQUARES + to1;
    let s2 = prev2.map_or(CONT_NONE, |(p2, to2)| p2 * NUM_SQUARES + to2);
    Some(s1 * CONT_SLOTS + s2)
}

#[inline]
fn apply_corr_update(entry: &mut i16, delta: i32) {
    let cur = *entry as i32;
    let clamped = delta.clamp(-MAX_CORR_HIST / 4, MAX_CORR_HIST / 4);
    let next = (cur + clamped - (cur * clamped.abs()) / MAX_CORR_HIST)
        .clamp(-MAX_CORR_HIST, MAX_CORR_HIST);
    *entry = next as i16;
}

#[inline]
fn apply_history_i16(entry: &mut i16, bonus: i32) {
    let clamped = bonus.clamp(-4096, 4096);
    let cur = *entry as i32;
    let next = (cur + clamped - (cur * clamped.abs()) / MAX_CONT_HISTORY)
        .clamp(-MAX_CONT_HISTORY, MAX_CONT_HISTORY);
    *entry = next as i16;
}

#[inline]
fn threat_pair(from_sq: usize, to_idx: usize, opp_threats: Bitboard) -> (usize, usize) {
    let ft = usize::from(opp_threats.contains(Square::from_index_unchecked(from_sq as u8)));
    let tt = usize::from(opp_threats.contains(Square::from_index_unchecked(to_idx as u8)));
    (ft, tt)
}

pub const LOW_PLY_HIST_DEPTH: usize = 4;
pub const PAWN_HIST_SIZE: usize = 512;
pub const PAWN_HIST_MASK: usize = PAWN_HIST_SIZE - 1;

#[derive(Clone, Copy, Debug, Default)]
pub struct ContPlies {
    pub prev1: Option<(usize, usize)>,
    pub prev2: Option<(usize, usize)>,
    pub prev3: Option<(usize, usize)>,
    pub prev4: Option<(usize, usize)>,
    pub prev6: Option<(usize, usize)>,
}

#[derive(Clone)]
pub struct SearchHeuristics {
    pub killers: [[Move; 2]; MAX_PLY],
    pub history: [[[[i16; 2]; 2]; NUM_SQUARES]; NUM_PIECES],
    pub pawn_history: Box<[[[i16; NUM_SQUARES]; NUM_PIECES]]>,
    pub low_ply_history: [[[i16; NUM_SQUARES]; NUM_PIECES]; LOW_PLY_HIST_DEPTH],
    pub countermoves: [[Move; NUM_SQUARES]; NUM_PIECES],
    pub cap_history: [[[i32; NUM_PIECE_KINDS]; NUM_SQUARES]; NUM_PIECES],
    pub cont_history: Box<[i16]>,
    pub struct_corr: Box<[[i16; 2]]>,
    pub non_pawn_corr: Box<[[[i16; 2]; 2]]>,
    pub cont_corr: Box<[i16]>,
}

impl Default for SearchHeuristics {
    fn default() -> Self {
        Self::new()
    }
}

impl SearchHeuristics {
    pub fn new() -> Self {
        Self {
            killers: [[Move::NONE; 2]; MAX_PLY],
            history: [[[[0; 2]; 2]; NUM_SQUARES]; NUM_PIECES],
            pawn_history: vec![[[0i16; NUM_SQUARES]; NUM_PIECES]; PAWN_HIST_SIZE]
                .into_boxed_slice(),
            low_ply_history: [[[0; NUM_SQUARES]; NUM_PIECES]; LOW_PLY_HIST_DEPTH],
            countermoves: [[Move::NONE; NUM_SQUARES]; NUM_PIECES],
            cap_history: [[[0; NUM_PIECE_KINDS]; NUM_SQUARES]; NUM_PIECES],
            cont_history: vec![0i16; CONT_NONE * CONT_NONE].into_boxed_slice(),
            struct_corr: vec![[0i16; 2]; CORR_HIST_SIZE].into_boxed_slice(),
            non_pawn_corr: vec![[[0i16; 2]; 2]; CORR_HIST_SIZE].into_boxed_slice(),
            cont_corr: vec![0i16; NUM_PIECES * NUM_SQUARES * CONT_SLOTS].into_boxed_slice(),
        }
    }

    pub fn clear(&mut self) {
        self.killers = [[Move::NONE; 2]; MAX_PLY];
        self.history = [[[[0; 2]; 2]; NUM_SQUARES]; NUM_PIECES];
        self.pawn_history.fill([[0i16; NUM_SQUARES]; NUM_PIECES]);
        self.low_ply_history = [[[0; NUM_SQUARES]; NUM_PIECES]; LOW_PLY_HIST_DEPTH];
        self.countermoves = [[Move::NONE; NUM_SQUARES]; NUM_PIECES];
        self.cap_history = [[[0; NUM_PIECE_KINDS]; NUM_SQUARES]; NUM_PIECES];
        self.cont_history.fill(0);
        self.struct_corr.fill([0; 2]);
        self.non_pawn_corr.fill([[0; 2]; 2]);
        self.cont_corr.fill(0);
    }

    pub fn decay_history(&mut self) {
        self.killers = [[Move::NONE; 2]; MAX_PLY];
        for piece_row in &mut self.history {
            for sq_row in piece_row.iter_mut() {
                for ft_row in sq_row.iter_mut() {
                    for v in ft_row.iter_mut() {
                        *v /= 2;
                    }
                }
            }
        }
        for sh_row in self.pawn_history.iter_mut() {
            for piece_row in sh_row.iter_mut() {
                for v in piece_row.iter_mut() {
                    *v /= 2;
                }
            }
        }
        for ply_row in &mut self.low_ply_history {
            for piece_row in ply_row.iter_mut() {
                for v in piece_row.iter_mut() {
                    *v /= 2;
                }
            }
        }
        for piece_row in &mut self.cap_history {
            for sq_row in piece_row.iter_mut() {
                for v in sq_row.iter_mut() {
                    *v /= 2;
                }
            }
        }
    }

    #[inline]
    pub fn cont_hist_get(
        &self,
        prev: Option<(usize, usize)>,
        piece_idx: usize,
        to_idx: usize,
    ) -> i32 {
        let Some((pp, pt)) = prev else {
            return 0;
        };
        let idx = (pp * NUM_SQUARES + pt) * CONT_NONE + (piece_idx * NUM_SQUARES + to_idx);
        self.cont_history[idx] as i32
    }

    #[inline]
    pub fn update_cont_history(
        &mut self,
        prev: Option<(usize, usize)>,
        piece_idx: usize,
        to_idx: usize,
        bonus: i32,
    ) {
        let Some((pp, pt)) = prev else {
            return;
        };
        let idx = (pp * NUM_SQUARES + pt) * CONT_NONE + (piece_idx * NUM_SQUARES + to_idx);
        apply_history_i16(&mut self.cont_history[idx], bonus);
    }

    #[inline]
    pub fn low_ply_hist_get(&self, ply: usize, piece_idx: usize, to_idx: usize) -> i32 {
        if ply < LOW_PLY_HIST_DEPTH {
            self.low_ply_history[ply][piece_idx][to_idx] as i32
        } else {
            0
        }
    }

    #[inline]
    pub fn update_low_ply_history(
        &mut self,
        ply: usize,
        piece_idx: usize,
        to_idx: usize,
        bonus: i32,
    ) {
        if ply < LOW_PLY_HIST_DEPTH {
            apply_history_i16(&mut self.low_ply_history[ply][piece_idx][to_idx], bonus);
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn quiet_history_score(
        &self,
        struct_hash: u64,
        piece_idx: usize,
        from_sq: usize,
        to_idx: usize,
        opp_threats: Bitboard,
        cont: ContPlies,
    ) -> i32 {
        let (ft, tt) = threat_pair(from_sq, to_idx, opp_threats);
        let ph =
            self.pawn_history[(struct_hash as usize) & PAWN_HIST_MASK][piece_idx][to_idx] as i32;
        2 * (self.history[piece_idx][to_idx][ft][tt] as i32)
            + ph
            + self.cont_hist_get(cont.prev1, piece_idx, to_idx)
            + self.cont_hist_get(cont.prev2, piece_idx, to_idx)
            + self.cont_hist_get(cont.prev3, piece_idx, to_idx) / 2
            + self.cont_hist_get(cont.prev4, piece_idx, to_idx) / 2
            + self.cont_hist_get(cont.prev6, piece_idx, to_idx) / 4
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn update_quiet_history(
        &mut self,
        struct_hash: u64,
        cont: ContPlies,
        piece_idx: usize,
        from_sq: usize,
        to_idx: usize,
        opp_threats: Bitboard,
        bonus: i32,
    ) {
        self.update_history(piece_idx, from_sq, to_idx, opp_threats, bonus);
        apply_history_i16(
            &mut self.pawn_history[(struct_hash as usize) & PAWN_HIST_MASK][piece_idx][to_idx],
            bonus,
        );
        self.update_cont_history(cont.prev1, piece_idx, to_idx, bonus);
        self.update_cont_history(cont.prev2, piece_idx, to_idx, bonus);
        self.update_cont_history(cont.prev3, piece_idx, to_idx, bonus / 2);
        self.update_cont_history(cont.prev4, piece_idx, to_idx, bonus / 2);
        self.update_cont_history(cont.prev6, piece_idx, to_idx, bonus / 4);
    }

    #[inline]
    pub fn correct_static_eval(
        &self,
        pos: &Position,
        prev1: Option<(usize, usize)>,
        prev2: Option<(usize, usize)>,
        raw_eval: i32,
        corr_div: i32,
    ) -> i32 {
        if raw_eval.abs() >= MATE_THRESHOLD {
            return raw_eval;
        }
        let stm = pos.side.index();
        let sc = self.struct_corr[(pos.struct_hash as usize) & CORR_HIST_MASK][stm] as i32;
        let np0 =
            self.non_pawn_corr[(pos.non_pawn_hash[0] as usize) & CORR_HIST_MASK][0][stm] as i32;
        let np1 =
            self.non_pawn_corr[(pos.non_pawn_hash[1] as usize) & CORR_HIST_MASK][1][stm] as i32;
        let cc = cont_corr_index(prev1, prev2).map_or(0, |idx| self.cont_corr[idx] as i32);
        let corr = (sc * 2 + np0 + np1 + cc) / corr_div.max(1);
        (raw_eval + corr).clamp(-MATE_THRESHOLD + 1, MATE_THRESHOLD - 1)
    }

    #[inline]
    pub fn update_correction(
        &mut self,
        pos: &Position,
        prev1: Option<(usize, usize)>,
        prev2: Option<(usize, usize)>,
        depth: i32,
        diff_cp: i32,
    ) {
        let stm = pos.side.index();
        let weight = (depth + 1).clamp(1, 16);
        let bonus = (diff_cp * weight * 4).clamp(-MAX_CORR_HIST / 4, MAX_CORR_HIST / 4);
        let np_bonus = (bonus * 3) / 4;
        apply_corr_update(
            &mut self.struct_corr[(pos.struct_hash as usize) & CORR_HIST_MASK][stm],
            bonus,
        );
        apply_corr_update(
            &mut self.non_pawn_corr[(pos.non_pawn_hash[0] as usize) & CORR_HIST_MASK][0][stm],
            np_bonus,
        );
        apply_corr_update(
            &mut self.non_pawn_corr[(pos.non_pawn_hash[1] as usize) & CORR_HIST_MASK][1][stm],
            np_bonus,
        );
        if let Some(idx) = cont_corr_index(prev1, prev2) {
            apply_corr_update(&mut self.cont_corr[idx], np_bonus);
        }
    }

    #[inline]
    pub fn record_killer(&mut self, ply: usize, mv: Move) {
        if ply < MAX_PLY && self.killers[ply][0] != mv {
            self.killers[ply][1] = self.killers[ply][0];
            self.killers[ply][0] = mv;
        }
    }

    #[inline]
    pub fn update_history(
        &mut self,
        piece_idx: usize,
        from_sq: usize,
        to_idx: usize,
        opp_threats: Bitboard,
        bonus: i32,
    ) {
        let (ft, tt) = threat_pair(from_sq, to_idx, opp_threats);
        apply_history_i16(&mut self.history[piece_idx][to_idx][ft][tt], bonus);
    }

    #[inline]
    pub fn update_capture_history(
        &mut self,
        piece_idx: usize,
        to_idx: usize,
        victim_kind: usize,
        bonus: i32,
    ) {
        let clamped = bonus.clamp(-4096, 4096);
        let entry = &mut self.cap_history[piece_idx][to_idx][victim_kind];
        *entry += clamped - (*entry * clamped.abs()) / MAX_HISTORY;
    }

    #[inline]
    pub fn record_countermove(&mut self, prev_piece_idx: usize, prev_to_idx: usize, mv: Move) {
        self.countermoves[prev_piece_idx][prev_to_idx] = mv;
    }
}

#[inline]
fn score_ordered_capture(
    pos: &Position,
    heuristics: &SearchHeuristics,
    mv: Move,
    victim: Piece,
) -> (bool, i32) {
    let attacker = pos.piece_at(mv.from_sq()).expect("attacker exists");
    let v_val = piece_see_value(victim.kind());
    let a_val = piece_see_value(attacker.kind());
    let mvv_lva = v_val * 16 - a_val;
    let ch = heuristics.cap_history[attacker.index()][mv.to_sq().index()][victim.kind().index()];
    let good_capture = v_val >= a_val || see_ge(pos, mv, 0);
    let score = if good_capture {
        1_000_000 + mvv_lva + ch / 4
    } else {
        -1_000_000 + mvv_lva + ch / 4
    };
    (good_capture, score)
}

pub fn score_moves(
    pos: &Position,
    list: &MoveList,
    scores: &mut [i32; crate::movegen::MAX_MOVES],
    tt_move: Move,
    heuristics: &SearchHeuristics,
    ply: usize,
    cont: ContPlies,
) {
    let k1 = if ply < MAX_PLY {
        heuristics.killers[ply][0]
    } else {
        Move::NONE
    };
    let k2 = if ply < MAX_PLY {
        heuristics.killers[ply][1]
    } else {
        Move::NONE
    };
    let cm = cont
        .prev1
        .map(|(p_idx, to_idx)| heuristics.countermoves[p_idx][to_idx])
        .unwrap_or(Move::NONE);
    let threats = pos.attacked_squares_by(pos.side.opposite());

    for (i, &mv) in list.as_slice().iter().enumerate() {
        if mv == tt_move {
            scores[i] = 2_000_000;
            continue;
        }
        if let Some(victim) = pos.piece_at(mv.to_sq()) {
            scores[i] = score_ordered_capture(pos, heuristics, mv, victim).1;
        } else if mv == k1 {
            scores[i] = 900_000;
        } else if mv == k2 {
            scores[i] = 800_000;
        } else if mv == cm {
            scores[i] = 700_000;
        } else {
            let mover = pos.piece_at(mv.from_sq()).expect("mover exists");
            scores[i] = heuristics.quiet_history_score(
                pos.struct_hash,
                mover.index(),
                mv.from_sq().index(),
                mv.to_sq().index(),
                threats,
                cont,
            );
        }
    }
}

pub fn score_captures(
    pos: &Position,
    list: &MoveList,
    scores: &mut [i32; crate::movegen::MAX_MOVES],
    tt_move: Move,
    heuristics: &SearchHeuristics,
) {
    for (i, &mv) in list.as_slice().iter().enumerate() {
        if mv == tt_move {
            scores[i] = 2_000_000;
        } else if let Some(victim) = pos.piece_at(mv.to_sq()) {
            let attacker = pos.piece_at(mv.from_sq()).expect("attacker exists");
            let v_val = piece_see_value(victim.kind());
            let a_val = piece_see_value(attacker.kind());
            let mvv_lva = v_val * 16 - a_val;
            let ch =
                heuristics.cap_history[attacker.index()][mv.to_sq().index()][victim.kind().index()];
            scores[i] = 1_000_000 + mvv_lva + ch / 4;
        } else {
            scores[i] = 0;
        }
    }
}

#[inline]
pub fn pick_next(list: &mut MoveList, scores: &mut [i32; MAX_MOVES], start: usize) {
    let mut best_idx = start;
    let mut best_score = scores[start];
    for (j, &s) in scores.iter().enumerate().take(list.len).skip(start + 1) {
        if s > best_score {
            best_score = s;
            best_idx = j;
        }
    }
    if best_idx != start {
        list.moves.swap(start, best_idx);
        scores.swap(start, best_idx);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PickStage {
    TtMove,
    GenEvasions,
    Evasions,
    GenCaptures,
    GoodCaptures,
    Killer1,
    Killer2,
    CounterMove,
    GenQuiets,
    Quiets,
    BadCaptures,
    Done,
}

/// Staged incremental move picker avoiding full quiet generation/scoring on early cutoffs.
pub struct MovePicker {
    stage: PickStage,
    in_check: bool,
    ply: usize,
    tt_move: Move,
    excluded: Move,
    killer1: Move,
    killer2: Move,
    countermove: Move,
    cont: ContPlies,
    opp_threats: Option<Bitboard>,
    moves: MoveList,
    scores: [i32; MAX_MOVES],
    idx: usize,
    bad_caps: MoveList,
    bad_scores: [i32; MAX_MOVES],
    bad_idx: usize,
}

impl MovePicker {
    pub fn new(
        tt_move: Move,
        excluded: Move,
        heuristics: &SearchHeuristics,
        ply: usize,
        cont: ContPlies,
        in_check: bool,
    ) -> Self {
        let (killer1, killer2) = if ply < MAX_PLY {
            (heuristics.killers[ply][0], heuristics.killers[ply][1])
        } else {
            (Move::NONE, Move::NONE)
        };
        let countermove = cont
            .prev1
            .map(|(p_idx, to_idx)| heuristics.countermoves[p_idx][to_idx])
            .unwrap_or(Move::NONE);
        Self {
            stage: PickStage::TtMove,
            in_check,
            ply,
            tt_move,
            excluded,
            killer1,
            killer2,
            countermove,
            cont,
            opp_threats: None,
            moves: MoveList::new(),
            scores: [0i32; MAX_MOVES],
            idx: 0,
            bad_caps: MoveList::new(),
            bad_scores: [0i32; MAX_MOVES],
            bad_idx: 0,
        }
    }

    #[inline]
    pub fn opp_threats(&self) -> Option<Bitboard> {
        self.opp_threats
    }

    #[inline]
    pub fn ensure_opp_threats(&mut self, pos: &Position) -> Bitboard {
        *self
            .opp_threats
            .get_or_insert_with(|| pos.attacked_squares_by(pos.side.opposite()))
    }

    pub fn next(&mut self, pos: &Position, heuristics: &SearchHeuristics) -> Option<(Move, i32)> {
        loop {
            match self.stage {
                PickStage::TtMove => {
                    self.stage = if self.in_check {
                        PickStage::GenEvasions
                    } else {
                        PickStage::GenCaptures
                    };
                    if !self.tt_move.is_none()
                        && self.tt_move != self.excluded
                        && pos.is_pseudo_legal(self.tt_move)
                    {
                        return Some((self.tt_move, 2_000_000));
                    }
                }
                PickStage::GenEvasions => {
                    generate_pseudo_legal_evasions(pos, &mut self.moves);
                    let mut e_len = 0usize;
                    for i in 0..self.moves.len {
                        let mv = self.moves.moves[i];
                        if mv == self.tt_move || mv == self.excluded {
                            continue;
                        }
                        let score = if let Some(victim) = pos.piece_at(mv.to_sq()) {
                            score_ordered_capture(pos, heuristics, mv, victim).1
                        } else if mv == self.killer1 {
                            900_000
                        } else if mv == self.killer2 {
                            800_000
                        } else if mv == self.countermove {
                            700_000
                        } else {
                            let mover = pos.piece_at(mv.from_sq()).expect("mover exists");
                            heuristics.quiet_history_score(
                                pos.struct_hash,
                                mover.index(),
                                mv.from_sq().index(),
                                mv.to_sq().index(),
                                Bitboard::EMPTY,
                                self.cont,
                            )
                        };
                        self.moves.moves[e_len] = mv;
                        self.scores[e_len] = score;
                        e_len += 1;
                    }
                    self.moves.len = e_len;
                    self.idx = 0;
                    self.stage = PickStage::Evasions;
                }
                PickStage::Evasions => {
                    if self.idx < self.moves.len {
                        pick_next(&mut self.moves, &mut self.scores, self.idx);
                        let i = self.idx;
                        self.idx += 1;
                        return Some((self.moves.moves[i], self.scores[i]));
                    }
                    self.stage = PickStage::Done;
                }
                PickStage::GenCaptures => {
                    generate_pseudo_legal(pos, &mut self.moves, true);
                    self.bad_caps.clear();
                    let mut good_len = 0usize;
                    for i in 0..self.moves.len {
                        let mv = self.moves.moves[i];
                        if mv == self.tt_move || mv == self.excluded {
                            continue;
                        }
                        let Some(victim) = pos.piece_at(mv.to_sq()) else {
                            continue;
                        };
                        let (good_capture, score) =
                            score_ordered_capture(pos, heuristics, mv, victim);
                        if good_capture {
                            self.moves.moves[good_len] = mv;
                            self.scores[good_len] = score;
                            good_len += 1;
                        } else {
                            let bi = self.bad_caps.len;
                            if bi < MAX_MOVES {
                                self.bad_caps.moves[bi] = mv;
                                self.bad_scores[bi] = score;
                                self.bad_caps.len = bi + 1;
                            }
                        }
                    }
                    self.moves.len = good_len;
                    self.idx = 0;
                    self.bad_idx = 0;
                    self.stage = PickStage::GoodCaptures;
                }
                PickStage::GoodCaptures => {
                    if self.idx < self.moves.len {
                        pick_next(&mut self.moves, &mut self.scores, self.idx);
                        let i = self.idx;
                        self.idx += 1;
                        return Some((self.moves.moves[i], self.scores[i]));
                    }
                    self.stage = PickStage::Killer1;
                }
                PickStage::Killer1 => {
                    self.stage = PickStage::Killer2;
                    let mv = self.killer1;
                    if !mv.is_none()
                        && !mv.is_capture()
                        && mv != self.tt_move
                        && mv != self.excluded
                        && pos.is_pseudo_legal(mv)
                    {
                        return Some((mv, 900_000));
                    }
                }
                PickStage::Killer2 => {
                    self.stage = PickStage::CounterMove;
                    let mv = self.killer2;
                    if !mv.is_none()
                        && !mv.is_capture()
                        && mv != self.tt_move
                        && mv != self.excluded
                        && mv != self.killer1
                        && pos.is_pseudo_legal(mv)
                    {
                        return Some((mv, 800_000));
                    }
                }
                PickStage::CounterMove => {
                    self.stage = PickStage::GenQuiets;
                    let mv = self.countermove;
                    if !mv.is_none()
                        && !mv.is_capture()
                        && mv != self.tt_move
                        && mv != self.excluded
                        && mv != self.killer1
                        && mv != self.killer2
                        && pos.is_pseudo_legal(mv)
                    {
                        return Some((mv, 700_000));
                    }
                }
                PickStage::GenQuiets => {
                    let threats = self.ensure_opp_threats(pos);
                    generate_pseudo_legal_quiets(pos, &mut self.moves);
                    let mut q_len = 0usize;
                    for i in 0..self.moves.len {
                        let mv = self.moves.moves[i];
                        if mv == self.tt_move
                            || mv == self.excluded
                            || mv == self.killer1
                            || mv == self.killer2
                            || mv == self.countermove
                        {
                            continue;
                        }
                        let mover = pos.piece_at(mv.from_sq()).expect("mover exists");
                        self.moves.moves[q_len] = mv;
                        self.scores[q_len] = heuristics.quiet_history_score(
                            pos.struct_hash,
                            mover.index(),
                            mv.from_sq().index(),
                            mv.to_sq().index(),
                            threats,
                            self.cont,
                        ) + heuristics.low_ply_hist_get(
                            self.ply,
                            mover.index(),
                            mv.to_sq().index(),
                        );
                        q_len += 1;
                    }
                    self.moves.len = q_len;
                    self.idx = 0;
                    self.stage = PickStage::Quiets;
                }
                PickStage::Quiets => {
                    if self.idx < self.moves.len {
                        pick_next(&mut self.moves, &mut self.scores, self.idx);
                        let i = self.idx;
                        self.idx += 1;
                        return Some((self.moves.moves[i], self.scores[i]));
                    }
                    self.stage = PickStage::BadCaptures;
                }
                PickStage::BadCaptures => {
                    if self.bad_idx < self.bad_caps.len {
                        pick_next(&mut self.bad_caps, &mut self.bad_scores, self.bad_idx);
                        let i = self.bad_idx;
                        self.bad_idx += 1;
                        return Some((self.bad_caps.moves[i], self.bad_scores[i]));
                    }
                    self.stage = PickStage::Done;
                }
                PickStage::Done => return None,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn movepicker_yields_exact_pseudo_legal_set_without_duplicates() {
        let fens = [
            crate::position::START_FEN,
            "r1bakab1r/9/1cn2nc2/p1p1p1p1p/9/2P6/P3P1P1P/1C2C1N2/9/RNBAKABR1 b - - 1 2",
            "3ak4/4a4/9/4R4/9/9/9/9/4p4/3K5 w - - 0 1",
            "2bakab2/9/4c4/p1p3p1p/4n4/6P2/P1P5P/1C2C4/9/RNBAKABNR w - - 0 1",
        ];
        for fen in fens {
            let pos = Position::from_fen(fen).unwrap();
            let mut all = MoveList::new();
            generate_pseudo_legal(&pos, &mut all, false);
            assert!(all.len >= 3);

            let tt_mv = all.as_slice()[0];
            let excluded = all.as_slice()[1];
            let quiet_mv = all
                .as_slice()
                .iter()
                .copied()
                .find(|m| !m.is_capture() && *m != tt_mv && *m != excluded)
                .unwrap_or(Move::NONE);
            let bogus_mv = Move::new(
                Square::from_index_unchecked(0),
                Square::from_index_unchecked(89),
                false,
            );

            let mut heuristics = SearchHeuristics::new();
            heuristics.killers[2][0] = quiet_mv;
            heuristics.killers[2][1] = tt_mv;
            heuristics.countermoves[0][0] = bogus_mv;

            let mut picker = MovePicker::new(
                tt_mv,
                excluded,
                &heuristics,
                2,
                ContPlies {
                    prev1: Some((0, 0)),
                    ..ContPlies::default()
                },
                false,
            );
            let mut picked = Vec::new();
            while let Some((mv, sc)) = picker.next(&pos, &heuristics) {
                picked.push((mv.0, sc));
            }

            let expected: HashSet<u16> = all
                .as_slice()
                .iter()
                .copied()
                .filter(|&m| m != excluded)
                .map(|m| m.0)
                .collect();
            let got: HashSet<u16> = picked.iter().map(|&(m, _)| m).collect();
            assert_eq!(picked.len(), got.len(), "duplicate move in {fen}");
            assert_eq!(got, expected, "move set mismatch in {fen}");
            assert_eq!(picked[0], (tt_mv.0, 2_000_000));
            if !quiet_mv.is_none() {
                assert!(picked.contains(&(quiet_mv.0, 900_000)));
            }
        }
    }

    #[test]
    fn movepicker_in_check_yields_exact_legal_evasions_without_duplicates() {
        let check_fens = [
            "3ak4/4a4/9/9/9/9/4r4/3A5/9/4K4 w - - 0 1",
            "4k4/9/9/9/9/4c4/9/9/4N4/r3K4 w - - 0 1",
            "4k4/9/9/4c4/9/4N4/9/9/3R5/4K4 w - - 0 1",
        ];
        for fen in check_fens {
            let mut pos = Position::from_fen(fen).unwrap();
            assert!(pos.is_in_check(pos.side));
            let mut legal = MoveList::new();
            crate::movegen::generate_legal(&mut pos, &mut legal);
            assert!(legal.len >= 1);

            let tt_mv = legal.as_slice()[0];
            let excluded = legal.as_slice().get(1).copied().unwrap_or(Move::NONE);
            let heuristics = SearchHeuristics::new();
            let mut picker =
                MovePicker::new(tt_mv, excluded, &heuristics, 1, ContPlies::default(), true);
            let mut picked = Vec::new();
            while let Some((mv, sc)) = picker.next(&pos, &heuristics) {
                picked.push((mv, sc));
            }
            let picked_ids: HashSet<u16> = picked.iter().map(|&(m, _)| m.0).collect();
            assert_eq!(picked.len(), picked_ids.len(), "duplicate evasion picked");
            assert_eq!(picked[0], (tt_mv, 2_000_000));
            assert!(!picked_ids.contains(&excluded.0));

            let mut picker_legal = HashSet::new();
            for &(mv, _) in &picked {
                if let Some(undo) = pos.try_make_move(mv) {
                    pos.unmake_move(mv, undo);
                    picker_legal.insert(mv.0);
                }
            }
            let expected_legal: HashSet<u16> = legal
                .as_slice()
                .iter()
                .copied()
                .filter(|&m| m != excluded)
                .map(|m| m.0)
                .collect();
            assert_eq!(
                picker_legal, expected_legal,
                "missing legal evasion in {fen}"
            );
        }
    }
}
