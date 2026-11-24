//! Clean-room XiangqiX UCI engine library.

pub mod attacks;
pub mod bitboard;
pub mod book;
pub mod endgame;
pub mod eval;
pub mod ffi;
pub mod matchplay;
pub mod movegen;
pub mod notation;
pub mod position;
pub mod search;
pub mod tt;
pub mod tuning;
pub mod types;
pub mod uci;
pub mod zobrist;

pub use book::{OpeningBook, DEFAULT_BOOK};
pub use eval::{FinnyTable, NnueAccumulator, NnueWeights};
pub use notation::{move_to_chinese, parse_chinese_move};
pub use position::{Position, START_FEN};
pub use search::{SearchConfig, SearchEngine, SearchLimits, SearchLine, SearchOutcome};
pub use types::{Color, Move, Piece, PieceKind, Square};
pub use uci::{ENGINE_AUTHOR, ENGINE_DISPLAY_NAME, ENGINE_NAME, ENGINE_VERSION};

use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

/// Runs a deterministic multi-position benchmark for speed & node regression checks.
pub fn run_bench(depth: u32) -> (u64, u128) {
    run_bench_threads(depth, 1)
}

/// Runs the multi-position benchmark with the specified Lazy SMP thread count.
pub fn run_bench_threads(depth: u32, threads: usize) -> (u64, u128) {
    run_bench_with_eval(depth, threads, None).expect("default internal bench")
}

/// Runs the multi-position benchmark with optional `EvalFile` (`.xqnn` v1 or `"none"`/`"hce"`).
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
    let start = Instant::now();
    let mut total_nodes = 0u64;

    for fen in BENCH_FENS {
        let pos = Position::from_fen(fen).expect("valid bench FEN");
        let outcome = engine.search(&pos, &limits, &stop, |_| {});
        total_nodes = total_nodes.saturating_add(outcome.nodes);
    }

    Ok((total_nodes, start.elapsed().as_millis().max(1)))
}
