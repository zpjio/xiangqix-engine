//! Clean-room XiangqiX UCI engine library.

pub mod attacks;
pub mod bitboard;
pub mod book;
pub mod endgame;
pub mod eval;
pub mod explain;
#[cfg(not(target_arch = "wasm32"))]
pub mod ffi;
pub mod host;
#[cfg(not(target_arch = "wasm32"))]
pub mod matchplay;
pub mod movegen;
pub mod notation;
pub mod openings;
pub mod pack;
pub mod position;
pub mod rules_adjudication;
pub mod search;
pub mod tb;
#[cfg(not(target_arch = "wasm32"))]
pub mod tb_gen;
pub mod tt;
#[cfg(not(target_arch = "wasm32"))]
pub mod tuning;
pub mod types;
#[cfg(not(target_arch = "wasm32"))]
pub mod uci;
#[cfg(target_arch = "wasm32")]
pub mod wasm;
pub mod zobrist;

pub const ENGINE_NAME: &str = "XiangqiX Engine";
pub const ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const ENGINE_DISPLAY_NAME: &str = concat!("XiangqiX Engine ", env!("CARGO_PKG_VERSION"));
pub const ENGINE_AUTHOR: &str = "XiangqiX / 象棋X contributors";

pub use book::{OpeningBook, DEFAULT_BOOK};
pub use eval::{FinnyTable, NnueAccumulator, NnueWeights};
pub use explain::{
    analyze_position_report, review_move, MoveGrade, MoveReview, PhaseKind, PositionReport,
    TacticalMotif, TacticalMotifKind,
};
#[cfg(not(target_arch = "wasm32"))]
pub use host::{EmbeddedEngineHost, SearchHandle};
pub use host::{EngineOptionUpdate, LocalEngineSession};
pub use notation::{move_to_chinese, parse_chinese_move};
pub use openings::{identify_opening, identify_opening_from_moves};
pub use pack::{
    derive_dev_key, derive_pack_nonce, derive_tier1_key, inspect_pack_header, pack_asset,
    parse_key_hex, parse_nonce_hex, unpack_asset, PackAssetKind, PackHeader, KEY_ID_DEV,
    KEY_ID_TIER1_MAX, KEY_ID_TIER1_MIN, KEY_ID_TIER2_MAX, KEY_ID_TIER2_MIN,
};
pub use position::{Position, START_FEN};
pub use search::{
    HumanProfile, MonotonicClock, SearchConfig, SearchEngine, SearchLimits, SearchLine,
    SearchOutcome, XiangqiGrade,
};
pub use tb::{Tablebase, TbProbeResult, TbWdl};
pub use types::{Color, Move, Piece, PieceKind, Square};

use std::sync::atomic::AtomicBool;
use std::sync::Arc;

/// Runs a deterministic multi-position benchmark for speed & node regression checks.
pub fn run_bench(depth: u32) -> (u64, u128) {
    run_bench_threads(depth, 1)
}

/// Runs the multi-position benchmark with the specified Lazy SMP thread count.
pub fn run_bench_threads(depth: u32, threads: usize) -> (u64, u128) {
    run_bench_with_eval(depth, threads, None).expect("default internal bench")
}

/// Runs the multi-position benchmark with optional `EvalFile` (`.xqnn` or `"none"`/`"hce"`).
pub fn run_bench_with_eval(
    depth: u32,
    threads: usize,
    evalfile: Option<&str>,
) -> Result<(u64, u128), String> {
    const BENCH_FENS: [&str; 4] = [
        START_FEN,
        "r1bakab1r/9/1cn2nc2/p1p1p1p1p/9/2P6/P3P1P1P/1C2C1N2/9/RNBAKABR1 b - - 1 2",
        "2bak4/4a4/4b4/p3R3p/9/2N6/P3P3P/4C4/4A4/2BAK4 w - - 0 15",
        "4k4/4a4/9/4R4/9/9/9/4C4/4A4/4K4 w - - 0 1",
    ];

    let mut engine = SearchEngine::new(SearchConfig {
        hash_mb: 16,
        threads: threads.clamp(1, 64),
        ..SearchConfig::default()
    });
    if let Some(ef) = evalfile {
        if ef.eq_ignore_ascii_case("none") || ef.eq_ignore_ascii_case("hce") {
            engine.config.use_nnue = false;
        } else {
            engine.config.use_nnue = true;
            engine.load_nnue_file(ef)?;
        }
    }
    let limits = SearchLimits {
        depth: Some(depth.clamp(1, 14)),
        ..SearchLimits::default()
    };
    let stop = Arc::new(AtomicBool::new(false));
    let start = MonotonicClock::now();
    let mut total_nodes = 0u64;

    for fen in BENCH_FENS {
        let pos = Position::from_fen(fen).expect("valid bench FEN");
        let outcome = engine.search(&pos, &limits, &stop, |_| {});
        total_nodes = total_nodes.saturating_add(outcome.nodes);
    }

    Ok((total_nodes, (start.elapsed_ms() as u128).max(1)))
}
