//! Pluggable position evaluation interface (`HceEvaluator` + clean-room SIMD `NnueWeights`).

pub mod hce;
pub mod nnue;

pub use hce::HceEvaluator;
pub use nnue::{NnueAccumulator, NnueWeights, DEFAULT_NNUE};

use crate::position::Position;
use crate::types::{Move, Piece};

pub trait Evaluator: Send + Sync {
    /// Returns static evaluation in centipawns from `pos.side`'s perspective.
    fn evaluate(&self, pos: &Position) -> i32;

    /// Optional incremental hook called after a move is played.
    fn on_make_move(&mut self, _mv: Move, _moved: Piece, _captured: Option<Piece>) {}

    /// Optional incremental hook called when undoing a move.
    fn on_unmake_move(&mut self, _mv: Move, _moved: Piece, _captured: Option<Piece>) {}

    /// Optional full-board refresh.
    fn refresh(&mut self, _pos: &Position) {}
}
