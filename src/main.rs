//! Standalone UCI / CLI binary entrypoint for `xiangqix-engine`.

use std::process::ExitCode;

use xiangqix_engine::eval::nnue::run_nnue_tune;
use xiangqix_engine::matchplay::{run_sprt, run_spsa, MatchLimit, SprtConfig, SpsaConfig};
use xiangqix_engine::movegen::perft;
use xiangqix_engine::search::params::ParamGroup;
use xiangqix_engine::search::{SearchConfig, SearchEngine};
use xiangqix_engine::tuning::{run_datagen_with_openings, run_texel_tune};
use xiangqix_engine::{run_bench_with_eval, uci, Position, ENGINE_DISPLAY_NAME};

fn parse_flag(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn positional_args(args: &[String], flags_with_val: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if flags_with_val.iter().any(|f| *f == args[i]) {
            i += 2;
            continue;
        }
        out.push(args[i].clone());
        i += 1;
    }
    out
}

fn parse_tc_flag(s: &str) -> Result<(u64, u64), String> {
    if let Some((b, inc)) = s.split_once('+') {
        let base_ms = b
            .trim()
            .parse::<u64>()
            .map_err(|_| format!("invalid --tc base ms: '{s}'"))?;
        let inc_ms = inc
            .trim()
            .parse::<u64>()
            .map_err(|_| format!("invalid --tc inc ms: '{s}'"))?;
        Ok((base_ms.max(50), inc_ms))
    } else {
        let base_ms = s
            .trim()
            .parse::<u64>()
            .map_err(|_| format!("invalid --tc value (expected base_ms+inc_ms): '{s}'"))?;
        Ok((base_ms.max(50), 0))
    }
}

fn print_help() {
    println!("{ENGINE_DISPLAY_NAME}");
    println!("Usage:");
    println!("  xiangqix-engine                       Start interactive UCI protocol loop");
    println!("  xiangqix-engine bench [depth] [threads] [--evalfile <net.xqnn>]");
    println!("  xiangqix-engine perft [depth]");
    println!("  xiangqix-engine eval [fen] [--evalfile <net.xqnn>]");
    println!("  xiangqix-engine sprt --engine1 <path> --engine2 <path> [--evalfile1 <path>] [--evalfile2 <path>] [--openings <path.epd>] [--games N] [--movetime MS | --nodes N | --tc BASE+INC] [--threads T] [--concurrency C]");
    println!("  xiangqix-engine spsa [--evalfile <net.xqnn>] [--openings <path.epd>] [--group all|lmr|pruning|node_prune|tactical] [--iters N] [--games-per-iter N] [--movetime MS] [--concurrency C] [--seed S]");
    println!("  xiangqix-engine datagen [--games N] [--nodes N] [--concurrency C] [--seed S] [--openings <path.epd>] [--evalfile <net.xqnn>] [--out <file>]");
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
            let evalfile = parse_flag(&args[1..], "--evalfile");
            let pos_args = positional_args(&args[1..], &["--evalfile"]);
            let depth = pos_args
                .first()
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(5);
            let threads = pos_args
                .get(1)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(1)
                .clamp(1, 64);
            match run_bench_with_eval(depth, threads, evalfile.as_deref()) {
                Ok((nodes, ms)) => {
                    let nps = (nodes as u128 * 1000) / ms;
                    println!(
                        "bench depth={depth} threads={threads} nodes={nodes} time={ms}ms nps={nps}"
                    );
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            }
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
            let evalfile = parse_flag(&args[1..], "--evalfile");
            let fen_tokens = positional_args(&args[1..], &["--evalfile"]);
            let fen = if fen_tokens.is_empty() {
                xiangqix_engine::START_FEN.to_string()
            } else {
                fen_tokens.join(" ")
            };
            let pos = match Position::from_fen(&fen) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("error: invalid FEN: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let mut engine = SearchEngine::new(SearchConfig::default());
            if let Some(ef) = evalfile.as_deref() {
                if ef.eq_ignore_ascii_case("none") || ef.eq_ignore_ascii_case("hce") {
                    engine.config.use_nnue = false;
                } else if let Err(e) = engine.load_nnue_file(ef) {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            }
            println!("eval {}", engine.explain_position(&pos));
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
            let evalfile1 = parse_flag(&args, "--evalfile1");
            let evalfile2 = parse_flag(&args, "--evalfile2");
            let openings = parse_flag(&args, "--openings");
            for (flag, ef) in [("--evalfile1", &evalfile1), ("--evalfile2", &evalfile2)] {
                if let Some(ef) = ef {
                    let special = ef.eq_ignore_ascii_case("none")
                        || ef.eq_ignore_ascii_case("hce")
                        || ef.eq_ignore_ascii_case("<internal>");
                    if !special && !std::path::Path::new(ef).exists() {
                        eprintln!("error: {flag} not found: '{ef}'");
                        return ExitCode::FAILURE;
                    }
                }
            }
            let games = parse_flag(&args, "--games")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(40);
            let threads = parse_flag(&args, "--threads")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(1);
            let concurrency = parse_flag(&args, "--concurrency")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(4);
            let limit = if let Some(tc_str) = parse_flag(&args, "--tc") {
                match parse_tc_flag(&tc_str) {
                    Ok((base_ms, inc_ms)) => MatchLimit::TimeControl { base_ms, inc_ms },
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::FAILURE;
                    }
                }
            } else if let Some(nodes) =
                parse_flag(&args, "--nodes").and_then(|s| s.parse::<u64>().ok())
            {
                MatchLimit::Nodes(nodes)
            } else {
                let ms = parse_flag(&args, "--movetime")
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(80);
                MatchLimit::MovetimeMs(ms)
            };
            if let Err(e) = run_sprt(SprtConfig {
                engine1: &engine1,
                engine2: &engine2,
                evalfile1: evalfile1.as_deref(),
                evalfile2: evalfile2.as_deref(),
                openings: openings.as_deref(),
                games,
                limit,
                threads,
                concurrency,
            }) {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        }
        Some("spsa") => {
            let evalfile = parse_flag(&args[1..], "--evalfile");
            let openings = parse_flag(&args, "--openings");
            let iters = parse_flag(&args, "--iters")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(500);
            let games_per_iter = parse_flag(&args, "--games-per-iter")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(32);
            let movetime_ms = parse_flag(&args, "--movetime")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(25);
            let concurrency = parse_flag(&args, "--concurrency")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(16);
            let seed = parse_flag(&args, "--seed")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(42);
            let group_str = parse_flag(&args, "--group").unwrap_or_else(|| "all".to_string());
            let group = match ParamGroup::parse(&group_str) {
                Ok(g) => g,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            if let Err(e) = run_spsa(SpsaConfig {
                evalfile: evalfile.as_deref(),
                openings: openings.as_deref(),
                iters,
                games_per_iter,
                movetime_ms,
                concurrency,
                seed,
                group,
            }) {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        }
        Some("datagen") => {
            let evalfile = parse_flag(&args[1..], "--evalfile");
            let openings = parse_flag(&args[1..], "--openings");
            let games = parse_flag(&args, "--games")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(100);
            let nodes = parse_flag(&args, "--nodes")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(8000);
            let concurrency = parse_flag(&args, "--concurrency")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(4);
            let seed = parse_flag(&args, "--seed")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(100_003);
            let out = parse_flag(&args, "--out").unwrap_or_else(|| "datagen.epd".to_string());
            if let Err(e) = run_datagen_with_openings(
                games,
                nodes,
                concurrency,
                &out,
                evalfile.as_deref(),
                seed,
                openings.as_deref(),
            ) {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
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
