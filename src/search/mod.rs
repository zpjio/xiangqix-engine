//! Search subsystem: Alpha-Beta/PVS, move ordering, and time management.

pub mod alphabeta;
pub mod ordering;
pub mod see;
pub mod time;

pub use alphabeta::{SearchConfig, SearchEngine, SearchLine, SearchOutcome};
pub use time::SearchLimits;
