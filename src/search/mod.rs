//! Search subsystem: Alpha-Beta/PVS, move ordering, and time management.

pub mod alphabeta;
pub mod clock;
pub mod human;
pub mod ordering;
pub mod params;
pub mod see;
pub mod time;

pub use alphabeta::{SearchConfig, SearchEngine, SearchLine, SearchOutcome};
pub use clock::{set_wasm_clock_ms, MonotonicClock};
pub use human::{
    pick_human_line, HumanProfile, XiangqiGrade, DEFAULT_UCI_ELO, MAX_UCI_ELO, MIN_UCI_ELO,
};
pub use params::SearchParams;
pub use time::SearchLimits;
