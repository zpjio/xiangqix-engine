//! Move ordering heuristics: TT move, MVV-LVA + quick SEE, Killers, Countermove, History.

use crate::movegen::MoveList;
use crate::position::Position;
use crate::types::{Move, PieceKind, MAX_PLY, NUM_PIECES, NUM_SQUARES};

pub const SEE_VALUES: [i32; 7] = [
    10_000, // King
    125,    // Advisor
    130,    // Elephant
    420,    // Knight
    940,    // Rook
    460,    // Cannon
    90,     // Pawn
];

const MAX_HISTORY: i32 = 400_000;

pub struct SearchHeuristics {
    pub killers: [[Move; 2]; MAX_PLY],
    pub history: [[i32; NUM_SQUARES]; NUM_PIECES],
    pub countermoves: [[Move; NUM_SQUARES]; NUM_PIECES],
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
        }
    }

    pub fn clear(&mut self) {
        self.killers = [[Move::NONE; 2]; MAX_PLY];
        self.history = [[0; NUM_SQUARES]; NUM_PIECES];
        self.countermoves = [[Move::NONE; NUM_SQUARES]; NUM_PIECES];
    }

    pub fn decay_history(&mut self) {
        for row in &mut self.history {
            for v in row.iter_mut() {
                *v /= 2;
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
        let clamped = bonus.clamp(-16_384, 16_384);
        let entry = &mut self.history[piece_idx][to_idx];
        *entry += clamped - (*entry * clamped.abs()) / MAX_HISTORY;
    }

    #[inline]
    pub fn record_countermove(&mut self, prev_piece_idx: usize, prev_to_idx: usize, mv: Move) {
        self.countermoves[prev_piece_idx][prev_to_idx] = mv;
    }
}

#[inline]
pub fn piece_see_value(kind: PieceKind) -> i32 {
    SEE_VALUES[kind.index()]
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
    let enemy = pos.side.opposite();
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
            let good_capture = v_val >= a_val || !pos.is_square_attacked(mv.to_sq(), enemy);
            scores[i] = if good_capture {
                1_000_000 + mvv_lva
            } else {
                100_000 + mvv_lva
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
) {
    for (i, &mv) in list.as_slice().iter().enumerate() {
        if mv == tt_move {
            scores[i] = 2_000_000;
        } else if let Some(victim) = pos.piece_at(mv.to_sq()) {
            let attacker = pos.piece_at(mv.from_sq()).expect("attacker exists");
            scores[i] =
                1_000_000 + piece_see_value(victim.kind()) * 16 - piece_see_value(attacker.kind());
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
