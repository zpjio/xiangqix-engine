//! Standalone UCI / CLI binary entrypoint for `xiangqix-engine`.

use std::process::ExitCode;

use xiangqix_engine::eval::nnue::run_nnue_tune;
use xiangqix_engine::eval::HceEvaluator;
use xiangqix_engine::matchplay::{run_sprt, MatchLimit};
use xiangqix_engine::movegen::perft;
use xiangqix_engine::tuning::{run_datagen, run_texel_tune};
use xiangqix_engine::{run_bench_threads, uci, Position, ENGINE_DISPLAY_NAME};

fn parse_flag(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn print_help() {
    println!("{ENGINE_DISPLAY_NAME}");
    println!("Usage:");
    println!("  xiangqix-engine                       Start interactive UCI protocol loop");
    println!("  xiangqix-engine bench [depth] [threads]");
    println!("  xiangqix-engine perft [depth]");
    println!("  xiangqix-engine eval [fen]");
    println!("  xiangqix-engine sprt --engine1 <path> --engine2 <path> [--games N] [--movetime MS | --nodes N] [--threads T] [--concurrency C]");
    println!("  xiangqix-engine datagen [--games N] [--nodes N] [--concurrency C] [--out <file>]");
    println!("  xiangqix-engine tune --data <file> [--epochs N]");
    println!("  xiangqix-engine tune-nnue --data <file> [--epochs N] [--out <net.xqnn>]");
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("--version" | "-V" | "version") => {
            println!("{ENGINE_DISPLAY_NAME}");
        }
        Some("--help" | "-h" | "help") => {
            print_help();
        }
        Some("bench") => {
            let depth = args.get(1).and_then(|s| s.parse::<u32>().ok()).unwrap_or(5);
            let threads = args
                .get(2)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(1)
                .clamp(1, 64);
            let (nodes, ms) = run_bench_threads(depth, threads);
            let nps = (nodes as u128 * 1000) / ms;
            println!("bench depth={depth} threads={threads} nodes={nodes} time={ms}ms nps={nps}");
        }
        Some("perft") => {
            let depth = args
                .get(1)
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(3)
                .min(7);
            let mut pos = Position::startpos();
            let nodes = perft(&mut pos, depth);
            println!("perft({depth}) = {nodes}");
        }
        Some("eval") => {
            let fen = if args.len() > 1 {
                args[1..].join(" ")
            } else {
                xiangqix_engine::START_FEN.to_string()
            };
            match Position::from_fen(&fen) {
                Ok(pos) => println!("eval {}", HceEvaluator.explain(&pos)),
                Err(e) => {
                    eprintln!("error: invalid FEN: {e}");
                    return ExitCode::FAILURE;
                }
            }
        }
        Some("sprt") => {
            let Some(engine1) = parse_flag(&args, "--engine1") else {
                eprintln!("error: missing required flag --engine1 <path>");
                return ExitCode::FAILURE;
            };
            let Some(engine2) = parse_flag(&args, "--engine2") else {
                eprintln!("error: missing required flag --engine2 <path>");
                return ExitCode::FAILURE;
            };
            let games = parse_flag(&args, "--games")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(40);
            let threads = parse_flag(&args, "--threads")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(1);
            let concurrency = parse_flag(&args, "--concurrency")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(4);
            let limit = if let Some(nodes) =
                parse_flag(&args, "--nodes").and_then(|s| s.parse::<u64>().ok())
            {
                MatchLimit::Nodes(nodes)
            } else {
                let ms = parse_flag(&args, "--movetime")
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(80);
                MatchLimit::MovetimeMs(ms)
            };
            let eval_file1 = parse_flag(&args, "--evalfile1");
            let eval_file2 = parse_flag(&args, "--evalfile2");
            run_sprt(
                &engine1,
                &engine2,
                games,
                limit,
                threads,
                concurrency,
                eval_file1.as_deref(),
                eval_file2.as_deref(),
            );
        }
        Some("datagen") => {
            let games = parse_flag(&args, "--games")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(100);
            let nodes = parse_flag(&args, "--nodes")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(8000);
            let concurrency = parse_flag(&args, "--concurrency")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(4);
            let out = parse_flag(&args, "--out").unwrap_or_else(|| "datagen.epd".to_string());
            run_datagen(games, nodes, concurrency, &out);
        }
        Some("tune") => {
            let Some(data) = parse_flag(&args, "--data") else {
                eprintln!("error: missing required flag --data <file>");
                return ExitCode::FAILURE;
            };
            let epochs = parse_flag(&args, "--epochs")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(200);
            run_texel_tune(&data, epochs);
        }
        Some("tune-nnue") => {
            let Some(data) = parse_flag(&args, "--data") else {
                eprintln!("error: missing required flag --data <file>");
                return ExitCode::FAILURE;
            };
            let epochs = parse_flag(&args, "--epochs")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(100);
            let out = parse_flag(&args, "--out").unwrap_or_else(|| "xiangqix.xqnn".to_string());
            run_nnue_tune(&data, epochs, &out);
        }
        _ => {
            uci::run_stdio();
        }
    }
    ExitCode::SUCCESS
}
