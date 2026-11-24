//! Position evaluation (`HceEvaluator` + clean-room SIMD `NnueWeights`).

pub mod hce;
pub mod nnue;

pub use hce::HceEvaluator;
pub use nnue::{FinnyTable, NnueAccumulator, NnueWeights};
