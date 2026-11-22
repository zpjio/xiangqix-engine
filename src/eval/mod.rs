//! Pluggable position evaluation interface (`HceEvaluator` in M1; NNUE-ready in M3).

pub mod hce;

pub use hce::HceEvaluator;

use crate::position::Position;
use crate::types::{Move, Piece};

pub trait Evaluator: Send + Sync {
    /// Returns static evaluation in centipawns from `pos.side`'s perspective.
    fn evaluate(&self, pos: &Position) -> i32;

    /// Optional incremental hook called after a move is played (reserved for M3 NNUE).
    fn on_make_move(&mut self, _mv: Move, _moved: Piece, _captured: Option<Piece>) {}

    /// Optional incremental hook called when undoing a move (reserved for M3 NNUE).
    fn on_unmake_move(&mut self, _mv: Move, _moved: Piece, _captured: Option<Piece>) {}

    /// Optional full-board refresh (reserved for M3 NNUE).
    fn refresh(&mut self, _pos: &Position) {}
}
