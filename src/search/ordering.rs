//! Move ordering heuristics: TT move, exact SEE + Capture History + MVV-LVA, Killers, Countermove, History.

use crate::movegen::MoveList;
use crate::position::Position;
use crate::search::see::{piece_see_value, see_ge};
use crate::types::{Move, MAX_PLY, NUM_PIECES, NUM_PIECE_KINDS, NUM_SQUARES};

pub const MAX_HISTORY: i32 = 32_768;

#[derive(Clone)]
pub struct SearchHeuristics {
    pub killers: [[Move; 2]; MAX_PLY],
    pub history: [[i32; NUM_SQUARES]; NUM_PIECES],
    pub countermoves: [[Move; NUM_SQUARES]; NUM_PIECES],
    pub cap_history: [[[i32; NUM_PIECE_KINDS]; NUM_SQUARES]; NUM_PIECES],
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
        }
    }

    pub fn clear(&mut self) {
        self.killers = [[Move::NONE; 2]; MAX_PLY];
        self.history = [[0; NUM_SQUARES]; NUM_PIECES];
        self.countermoves = [[Move::NONE; NUM_SQUARES]; NUM_PIECES];
        self.cap_history = [[[0; NUM_PIECE_KINDS]; NUM_SQUARES]; NUM_PIECES];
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

pub fn score_moves(
    pos: &Position,
    list: &MoveList,
    scores: &mut [i32; crate::movegen::MAX_MOVES],
    tt_move: Move,
    heuristics: &SearchHeuristics,
    ply: usize,
    prev_move_info: Option<(usize, usize)>,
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
            scores[i] = heuristics.history[mover.index()][mv.to_sq().index()];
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
