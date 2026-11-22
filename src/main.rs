//! Standalone UCI / CLI binary entrypoint for `xiangqix-engine`.

use xiangqix_engine::movegen::perft;
use xiangqix_engine::{run_bench, uci, Position};

fn main() {
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        Some("bench") => {
            let depth = args.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(5);
            let (nodes, ms) = run_bench(depth);
            let nps = (nodes as u128 * 1000) / ms;
            println!("bench depth={depth} nodes={nodes} time={ms}ms nps={nps}");
        }
        Some("perft") => {
            let depth = args
                .next()
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(3)
                .min(7);
            let mut pos = Position::startpos();
            let nodes = perft(&mut pos, depth);
            println!("perft({depth}) = {nodes}");
        }
        _ => {
            uci::run_stdio();
        }
    }
}
