//! Move ordering heuristics: TT move, exact SEE + Capture History + MVV-LVA, Killers, Countermove, History.

use crate::movegen::MoveList;
use crate::position::Position;
use crate::search::see::{piece_see_value, see_ge};
use crate::types::{Move, MATE_THRESHOLD, MAX_PLY, NUM_PIECES, NUM_PIECE_KINDS, NUM_SQUARES};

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

#[derive(Clone)]
pub struct SearchHeuristics {
    pub killers: [[Move; 2]; MAX_PLY],
    pub history: [[i32; NUM_SQUARES]; NUM_PIECES],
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
            history: [[0; NUM_SQUARES]; NUM_PIECES],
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
        self.history = [[0; NUM_SQUARES]; NUM_PIECES];
        self.countermoves = [[Move::NONE; NUM_SQUARES]; NUM_PIECES];
        self.cap_history = [[[0; NUM_PIECE_KINDS]; NUM_SQUARES]; NUM_PIECES];
        self.cont_history.fill(0);
        self.struct_corr.fill([0; 2]);
        self.non_pawn_corr.fill([[0; 2]; 2]);
        self.cont_corr.fill(0);
    }

    pub fn decay_history(&mut self) {
        self.killers = [[Move::NONE; 2]; MAX_PLY];
        for row in &mut self.history {
            for v in row.iter_mut() {
                *v /= 2;
            }
        }
        for piece_row in &mut self.cap_history {
            for sq_row in piece_row.iter_mut() {
                for v in sq_row.iter_mut() {
                    *v /= 2;
                }
            }
        }
        for v in self.cont_history.iter_mut() {
            *v /= 2;
        }
        for pair in self.struct_corr.iter_mut() {
            pair[0] /= 2;
            pair[1] /= 2;
        }
        for entry in self.non_pawn_corr.iter_mut() {
            for c_row in entry.iter_mut() {
                c_row[0] /= 2;
                c_row[1] /= 2;
            }
        }
        for v in self.cont_corr.iter_mut() {
            *v /= 2;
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
        let clamped = bonus.clamp(-4096, 4096);
        let cur = self.cont_history[idx] as i32;
        let next = (cur + clamped - (cur * clamped.abs()) / MAX_CONT_HISTORY)
            .clamp(-MAX_CONT_HISTORY, MAX_CONT_HISTORY);
        self.cont_history[idx] = next as i16;
    }

    #[inline]
    pub fn quiet_history_score(
        &self,
        piece_idx: usize,
        to_idx: usize,
        prev1: Option<(usize, usize)>,
        prev2: Option<(usize, usize)>,
    ) -> i32 {
        self.history[piece_idx][to_idx]
            + self.cont_hist_get(prev1, piece_idx, to_idx)
            + self.cont_hist_get(prev2, piece_idx, to_idx)
    }

    #[inline]
    pub fn update_quiet_history(
        &mut self,
        prev1: Option<(usize, usize)>,
        prev2: Option<(usize, usize)>,
        piece_idx: usize,
        to_idx: usize,
        bonus: i32,
    ) {
        self.update_history(piece_idx, to_idx, bonus);
        self.update_cont_history(prev1, piece_idx, to_idx, bonus);
        self.update_cont_history(prev2, piece_idx, to_idx, bonus);
    }

    #[inline]
    pub fn correct_static_eval(
        &self,
        pos: &Position,
        prev1: Option<(usize, usize)>,
        prev2: Option<(usize, usize)>,
        raw_eval: i32,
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
        let corr = (sc * 2 + np0 + np1 + cc) / 320;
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
    pub fn update_history(&mut self, piece_idx: usize, to_idx: usize, bonus: i32) {
        let clamped = bonus.clamp(-4096, 4096);
        let entry = &mut self.history[piece_idx][to_idx];
        *entry += clamped - (*entry * clamped.abs()) / MAX_HISTORY;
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

#[allow(clippy::too_many_arguments)]
pub fn score_moves(
    pos: &Position,
    list: &MoveList,
    scores: &mut [i32; crate::movegen::MAX_MOVES],
    tt_move: Move,
    heuristics: &SearchHeuristics,
    ply: usize,
    prev_move_info: Option<(usize, usize)>,
    prev2_move_info: Option<(usize, usize)>,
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
    let cm = prev_move_info
        .map(|(p_idx, to_idx)| heuristics.countermoves[p_idx][to_idx])
        .unwrap_or(Move::NONE);

    for (i, &mv) in list.as_slice().iter().enumerate() {
        if mv == tt_move {
            scores[i] = 2_000_000;
            continue;
        }
        if let Some(victim) = pos.piece_at(mv.to_sq()) {
            let attacker = pos.piece_at(mv.from_sq()).expect("attacker exists");
            let v_val = piece_see_value(victim.kind());
            let a_val = piece_see_value(attacker.kind());
            let mvv_lva = v_val * 16 - a_val;
            let ch =
                heuristics.cap_history[attacker.index()][mv.to_sq().index()][victim.kind().index()];
            let good_capture = v_val >= a_val || see_ge(pos, mv, 0);
            scores[i] = if good_capture {
                1_000_000 + mvv_lva + ch / 4
            } else {
                -1_000_000 + mvv_lva + ch / 4
            };
        } else if mv == k1 {
            scores[i] = 900_000;
        } else if mv == k2 {
            scores[i] = 800_000;
        } else if mv == cm {
            scores[i] = 700_000;
        } else {
            let mover = pos.piece_at(mv.from_sq()).expect("mover exists");
            scores[i] = heuristics.quiet_history_score(
                mover.index(),
                mv.to_sq().index(),
                prev_move_info,
                prev2_move_info,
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
pub fn pick_next(list: &mut MoveList, scores: &mut [i32; crate::movegen::MAX_MOVES], start: usize) {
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
