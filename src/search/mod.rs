//! Search subsystem: Alpha-Beta/PVS, move ordering, and time management.

pub mod alphabeta;
pub mod ordering;
pub mod params;
pub mod see;
pub mod time;

pub use alphabeta::{SearchConfig, SearchEngine, SearchLine, SearchOutcome};
pub use params::SearchParams;
pub use time::SearchLimits;
