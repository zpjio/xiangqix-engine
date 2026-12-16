//! Standalone UCI / CLI binary entrypoint for `xiangqix-engine`.

use std::process::ExitCode;

use xiangqix_engine::book::{OpeningBook, DEFAULT_BOOK};
use xiangqix_engine::eval::nnue::run_nnue_tune;
use xiangqix_engine::matchplay::{run_sprt, run_spsa, MatchLimit, SprtConfig, SpsaConfig};
use xiangqix_engine::movegen::perft;
use xiangqix_engine::search::params::ParamGroup;
use xiangqix_engine::search::{SearchConfig, SearchEngine, SearchLimits};
use xiangqix_engine::tuning::{run_datagen_with_openings, run_texel_tune};
use xiangqix_engine::{run_bench_with_eval, uci, Move, Position, ENGINE_DISPLAY_NAME};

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
    println!("  xiangqix-engine explain [--fen <fen>] [--move <uci>] [--depth D] [--evalfile <net.xqnn>] [--json]");
    println!("  xiangqix-engine book-build --in <lines.txt> --out <book.xqbook>");
    println!("  xiangqix-engine book-probe [--book <book.xqbook>] [--fen <fen>]");
    println!("  xiangqix-engine pack-build --kind nnue|book|tb --in <raw_or_tb_dir> --out <asset.xqpack> (--key-hex <64hex> | --seed-hex <64hex>) [--key-id N] [--nonce-hex <24hex>]");
    println!("  xiangqix-engine pack-derive-key --seed-hex <64hex> --key-id N");
    println!("  xiangqix-engine pack-inspect --in <asset.xqpack>");
    println!(
        "  xiangqix-engine pack-dual --big <big.xqnn> --small <small.xqnn> --out <dual_v4.xqnn>"
    );
    println!("  xiangqix-engine tb-gen --material <KRvK|KRvKAA|...> --out <table.xqtb>");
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
        Some("explain") => {
            let evalfile = parse_flag(&args[1..], "--evalfile");
            let fen = parse_flag(&args[1..], "--fen")
                .unwrap_or_else(|| xiangqix_engine::START_FEN.to_string());
            let played_str = parse_flag(&args[1..], "--move");
            let depth = parse_flag(&args[1..], "--depth")
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(8)
                .clamp(1, 20);
            let as_json = args[1..].iter().any(|a| a == "--json");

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
            if let Some(mv_str) = played_str {
                let Some(mv) = Move::from_uci(mv_str.trim()) else {
                    eprintln!("error: invalid UCI move '{mv_str}'");
                    return ExitCode::FAILURE;
                };
                let limits = SearchLimits {
                    depth: Some(depth),
                    ..SearchLimits::default()
                };
                match engine.review_move(&pos, mv, &limits) {
                    Ok(rev) => {
                        if as_json {
                            println!("{}", rev.to_json());
                        } else {
                            println!("{}", rev.explanation_zh);
                        }
                    }
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::FAILURE;
                    }
                }
            } else {
                let rep = engine.analyze_position_report(&pos);
                if as_json {
                    println!("{}", rep.to_json());
                } else {
                    println!("{}", rep.summary_zh);
                }
            }
        }
        Some("book-build") => {
            let Some(input) = parse_flag(&args[1..], "--in") else {
                eprintln!("error: missing required flag --in <lines.txt>");
                return ExitCode::FAILURE;
            };
            let out = parse_flag(&args[1..], "--out").unwrap_or_else(|| "book.xqbook".to_string());
            let book = if input.eq_ignore_ascii_case("<internal>") {
                OpeningBook::init_builtin()
            } else {
                match OpeningBook::load_from_file(&input) {
                    Ok(b) => b,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::FAILURE;
                    }
                }
            };
            if let Err(e) = book.save_binary(&out) {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
            println!(
                "built xqbook '{out}' ({} positions, {} entries)",
                book.len_positions(),
                book.len_entries()
            );
        }
        Some("book-probe") => {
            let book_path = parse_flag(&args[1..], "--book");
            let fen = parse_flag(&args[1..], "--fen")
                .unwrap_or_else(|| xiangqix_engine::START_FEN.to_string());
            let pos = match Position::from_fen(&fen) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("error: invalid FEN: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let loaded: Option<OpeningBook> = if let Some(path) = book_path {
                match OpeningBook::load_from_file(&path) {
                    Ok(b) => Some(b),
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::FAILURE;
                    }
                }
            } else {
                None
            };
            let book = loaded.as_ref().unwrap_or(&*DEFAULT_BOOK);
            let entries = book.probe_all(&pos);
            if entries.is_empty() {
                println!("(no book moves)");
            } else {
                for e in entries {
                    let zh = pos.move_to_chinese(e.mv).unwrap_or_else(|_| e.mv.to_uci());
                    println!("{} ({}) weight={}", e.mv.to_uci(), zh, e.weight);
                }
            }
        }
        Some("pack-build") => {
            let Some(kind_s) = parse_flag(&args[1..], "--kind") else {
                eprintln!("error: missing --kind nnue|book|tb");
                return ExitCode::FAILURE;
            };
            let Some(input) = parse_flag(&args[1..], "--in") else {
                eprintln!("error: missing --in <raw_file_or_tb_dir>");
                return ExitCode::FAILURE;
            };
            let Some(output) = parse_flag(&args[1..], "--out") else {
                eprintln!("error: missing --out <asset.xqpack>");
                return ExitCode::FAILURE;
            };
            let key_id = parse_flag(&args[1..], "--key-id")
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(1);
            let kind = match xiangqix_engine::PackAssetKind::parse_str(&kind_s) {
                Ok(k) => k,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let key = if let Some(key_hex) = parse_flag(&args[1..], "--key-hex") {
                match xiangqix_engine::parse_key_hex(&key_hex) {
                    Ok(k) => k,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::FAILURE;
                    }
                }
            } else if let Some(seed_hex) = parse_flag(&args[1..], "--seed-hex") {
                let seed = match xiangqix_engine::parse_key_hex(&seed_hex) {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!("error: invalid --seed-hex: {e}");
                        return ExitCode::FAILURE;
                    }
                };
                xiangqix_engine::derive_tier1_key(&seed, key_id)
            } else if key_id == xiangqix_engine::KEY_ID_DEV {
                xiangqix_engine::derive_dev_key()
            } else {
                eprintln!("error: missing --key-hex <64hex> or --seed-hex <64hex>");
                return ExitCode::FAILURE;
            };

            let raw = if kind == xiangqix_engine::PackAssetKind::Tablebase
                && std::path::Path::new(&input).is_dir()
            {
                match xiangqix_engine::Tablebase::pack_bundle_from_dir(&input) {
                    Ok((bundle, shards)) => {
                        eprintln!("bundled {shards} unique .xqtb shards from '{input}'");
                        bundle
                    }
                    Err(e) => {
                        eprintln!("error: failed to bundle tablebase dir '{input}': {e}");
                        return ExitCode::FAILURE;
                    }
                }
            } else {
                match std::fs::read(&input) {
                    Ok(b) => b,
                    Err(e) => {
                        eprintln!("error: failed to read '{input}': {e}");
                        return ExitCode::FAILURE;
                    }
                }
            };
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let nonce = if let Some(nonce_hex) = parse_flag(&args[1..], "--nonce-hex") {
                match xiangqix_engine::parse_nonce_hex(&nonce_hex) {
                    Ok(n) => n,
                    Err(e) => {
                        eprintln!("error: invalid --nonce-hex: {e}");
                        return ExitCode::FAILURE;
                    }
                }
            } else {
                let salt = nanos ^ ((std::process::id() as u128) << 64);
                xiangqix_engine::derive_pack_nonce(kind, key_id, &raw, salt)
            };
            let packed = xiangqix_engine::pack_asset(kind, key_id, &key, &nonce, &raw);
            if let Err(e) = std::fs::write(&output, &packed) {
                eprintln!("error: failed to write '{output}': {e}");
                return ExitCode::FAILURE;
            }
            println!(
                "packed '{}' ({} bytes) -> '{}' ({} bytes, kind={}, key_id={})",
                input,
                raw.len(),
                output,
                packed.len(),
                kind.name(),
                key_id
            );
        }
        Some("pack-derive-key") => {
            let Some(seed_hex) = parse_flag(&args[1..], "--seed-hex") else {
                eprintln!("error: missing --seed-hex <64-char hex seed>");
                return ExitCode::FAILURE;
            };
            let Some(key_id_s) = parse_flag(&args[1..], "--key-id") else {
                eprintln!("error: missing --key-id <u32>");
                return ExitCode::FAILURE;
            };
            let Ok(key_id) = key_id_s.parse::<u32>() else {
                eprintln!("error: invalid --key-id '{key_id_s}'");
                return ExitCode::FAILURE;
            };
            let seed = match xiangqix_engine::parse_key_hex(&seed_hex) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let derived = xiangqix_engine::derive_tier1_key(&seed, key_id);
            for b in derived {
                print!("{b:02x}");
            }
            println!();
        }
        Some("pack-inspect") => {
            let Some(input) = parse_flag(&args[1..], "--in") else {
                eprintln!("error: missing --in <asset.xqpack>");
                return ExitCode::FAILURE;
            };
            let bytes = match std::fs::read(&input) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("error: failed to read '{input}': {e}");
                    return ExitCode::FAILURE;
                }
            };
            match xiangqix_engine::inspect_pack_header(&bytes) {
                Ok(h) => println!(
                    "xqpack v{} kind={} key_id={} plain_len={} flags={}",
                    h.version,
                    h.asset_kind.name(),
                    h.key_id,
                    h.plain_len,
                    h.flags
                ),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            }
        }
        Some("pack-dual") => {
            let Some(big_path) = parse_flag(&args[1..], "--big") else {
                eprintln!("error: missing --big <big.xqnn>");
                return ExitCode::FAILURE;
            };
            let Some(small_path) = parse_flag(&args[1..], "--small") else {
                eprintln!("error: missing --small <small.xqnn>");
                return ExitCode::FAILURE;
            };
            let Some(out_path) = parse_flag(&args[1..], "--out") else {
                eprintln!("error: missing --out <dual_v4.xqnn>");
                return ExitCode::FAILURE;
            };
            let big = match xiangqix_engine::NnueWeights::load_from_file(&big_path) {
                Ok(w) => w,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let small = match xiangqix_engine::NnueWeights::load_from_file(&small_path) {
                Ok(w) => w,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let dual = match xiangqix_engine::NnueWeights::pack_dual(big, small) {
                Ok(d) => d,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            if let Err(e) = dual.save_to_file(&out_path) {
                eprintln!("error: failed to save '{out_path}': {e}");
                return ExitCode::FAILURE;
            }
            println!(
                "packed Dual-Net v4 '{}' (big L1={}, small L1={})",
                out_path,
                dual.l1_size,
                dual.small_net().map_or(0, |s| s.l1_size)
            );
        }
        Some("tb-gen") => {
            let Some(mat_str) = parse_flag(&args[1..], "--material") else {
                eprintln!("error: missing --material <KRvK|KRvKAA|...>");
                return ExitCode::FAILURE;
            };
            let Some(out_path) = parse_flag(&args[1..], "--out") else {
                eprintln!("error: missing --out <table.xqtb>");
                return ExitCode::FAILURE;
            };
            let sig = match xiangqix_engine::tb_gen::MaterialSignature::parse(&mat_str) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let t0 = std::time::Instant::now();
            match xiangqix_engine::tb_gen::build_tablebase_family(&sig) {
                Ok((bytes, counts)) => {
                    if let Err(e) = std::fs::write(&out_path, &bytes) {
                        eprintln!("error: failed to write '{out_path}': {e}");
                        return ExitCode::FAILURE;
                    }
                    println!(
                        "tb-gen {} -> '{}' ({} bytes, win={} draw={} loss={}, time={}ms)",
                        sig.canonical_name(),
                        out_path,
                        bytes.len(),
                        counts[0],
                        counts[1],
                        counts[2],
                        t0.elapsed().as_millis()
                    );
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            }
        }
        _ => {
            uci::run_stdio();
        }
    }
    ExitCode::SUCCESS
}
