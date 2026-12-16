//! Asynchronous UCI protocol loop with non-blocking `stop` / `ponderhit` / `isready` / `quit`.

use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;

use crate::movegen::perft;
use crate::position::Position;
use crate::run_bench;
use crate::search::{SearchConfig, SearchEngine, SearchLimits};
use crate::types::{Color, Move};

pub use crate::{ENGINE_AUTHOR, ENGINE_DISPLAY_NAME, ENGINE_NAME, ENGINE_VERSION};

/// Resolves a 32-byte `.xqpack` decryption key from its `key_id` strictly in memory.
pub type PackKeyResolver = Arc<dyn Fn(u32) -> Result<[u8; 32], String> + Send + Sync>;

enum WorkerCmd {
    Search {
        pos: Box<Position>,
        limits: SearchLimits,
        stop_flag: Arc<AtomicBool>,
        ponder_flag: Option<Arc<AtomicBool>>,
    },
    SetHash(usize),
    SetThreads(usize),
    SetMultiPv(u32),
    SetSkillLevel(u8),
    SetLimitStrength(bool),
    SetUciElo(u16),
    SetMoveOverhead(u64),
    SetUseNnue(bool),
    SetEvalFile(String),
    SetEvalPack(String),
    SetOwnBook(bool),
    SetBookFile(String),
    SetBookPack(String),
    SetBookVariety(u8),
    SetTablebasePath(String),
    SetTablebasePack(String),
    SetContempt(i32),
    SetShowWdl(bool),
    ClearHash,
    Eval(Box<Position>),
    Explain {
        pos: Box<Position>,
        played: Option<Move>,
        depth: u32,
    },
    Sync(mpsc::Sender<()>),
    Quit,
}

fn send_line<W: Write>(writer: &Arc<Mutex<W>>, line: &str) {
    if let Ok(mut guard) = writer.lock() {
        let _ = writeln!(guard, "{line}");
        let _ = guard.flush();
    }
}

pub fn run_stdio() {
    let stdin = io::stdin();
    let stdout = io::stdout();
    run_with_io_and_key_resolver(stdin.lock(), stdout, None);
}

/// Starts the UCI loop with an in-memory `.xqpack` key resolver (`EvalPack` / `BookPack` / `TablebasePack`).
pub fn run_stdio_with_key_resolver(resolver: PackKeyResolver) {
    let stdin = io::stdin();
    let stdout = io::stdout();
    run_with_io_and_key_resolver(stdin.lock(), stdout, Some(resolver));
}

pub fn run_with_io<R: BufRead, W: Write + Send + 'static>(reader: R, writer: W) {
    run_with_io_and_key_resolver(reader, writer, None);
}

fn load_pack_for_uci(
    engine: &mut SearchEngine,
    path: &str,
    expected_kind: crate::pack::PackAssetKind,
    resolver: Option<&PackKeyResolver>,
) -> Result<(), String> {
    let trimmed = path.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("<empty>") {
        return Ok(());
    }
    let resolver = resolver
        .ok_or_else(|| "xqpack decryption is not configured in this engine binary".to_string())?;
    engine.load_xqpack_file(trimmed, Some(expected_kind), |key_id| resolver(key_id))?;
    Ok(())
}

pub fn run_with_io_and_key_resolver<R: BufRead, W: Write + Send + 'static>(
    mut reader: R,
    writer: W,
    pack_key_resolver: Option<PackKeyResolver>,
) {
    let out = Arc::new(Mutex::new(writer));
    let (tx, rx) = mpsc::channel::<WorkerCmd>();
    let pending_searches = Arc::new(AtomicUsize::new(0));

    let worker_out = Arc::clone(&out);
    let worker_pending = Arc::clone(&pending_searches);
    let worker = thread::spawn(move || {
        let mut engine = SearchEngine::new(SearchConfig::default());
        while let Ok(cmd) = rx.recv() {
            match cmd {
                WorkerCmd::Search {
                    pos,
                    limits,
                    stop_flag,
                    ponder_flag,
                } => {
                    let line_out = Arc::clone(&worker_out);
                    let show_wdl = engine.config.show_wdl;
                    let outcome =
                        engine.search_with_ponder(&pos, &limits, &stop_flag, ponder_flag, |line| {
                            let score_str = if let Some(m) = line.mate_in {
                                format!("mate {m}")
                            } else {
                                format!("cp {}", line.score_cp)
                            };
                            let wdl_str = if show_wdl {
                                format!(" wdl {} {} {}", line.wdl.0, line.wdl.1, line.wdl.2)
                            } else {
                                String::new()
                            };
                            let pv_str = line
                                .pv
                                .iter()
                                .map(|m| m.to_uci())
                                .collect::<Vec<_>>()
                                .join(" ");
                            let msg = format!(
                                "info depth {} seldepth {} multipv {} score {}{} nodes {} nps {} hashfull {} time {} pv {}",
                                line.depth,
                                line.seldepth,
                                line.multipv,
                                score_str,
                                wdl_str,
                                line.nodes,
                                line.nps,
                                line.hashfull,
                                line.time_ms,
                                pv_str
                            );
                            send_line(&line_out, &msg);
                        });

                    let bm = outcome.bestmove.to_uci();
                    let best_line = if let Some(ponder) = outcome.ponder {
                        format!("bestmove {bm} ponder {}", ponder.to_uci())
                    } else {
                        format!("bestmove {bm}")
                    };
                    worker_pending.fetch_sub(1, Ordering::SeqCst);
                    send_line(&worker_out, &best_line);
                }
                WorkerCmd::SetHash(mb) => engine.set_hash_mb(mb),
                WorkerCmd::SetThreads(t) => engine.config.threads = t.clamp(1, 64),
                WorkerCmd::SetMultiPv(n) => engine.config.multipv = n.clamp(1, 10),
                WorkerCmd::SetSkillLevel(s) => engine.config.skill_level = s.min(20),
                WorkerCmd::SetLimitStrength(flag) => engine.config.limit_strength = flag,
                WorkerCmd::SetUciElo(elo) => {
                    engine.config.uci_elo =
                        elo.clamp(crate::search::MIN_UCI_ELO, crate::search::MAX_UCI_ELO);
                }
                WorkerCmd::SetMoveOverhead(ms) => {
                    engine.config.move_overhead_ms = ms.min(2000);
                }
                WorkerCmd::SetUseNnue(flag) => {
                    engine.config.use_nnue = flag;
                }
                WorkerCmd::SetEvalFile(path) => {
                    if let Err(err) = engine.load_nnue_file(&path) {
                        send_line(&worker_out, &format!("info string {err}"));
                    }
                }
                WorkerCmd::SetEvalPack(path) => {
                    if let Err(err) = load_pack_for_uci(
                        &mut engine,
                        &path,
                        crate::pack::PackAssetKind::Nnue,
                        pack_key_resolver.as_ref(),
                    ) {
                        send_line(&worker_out, &format!("info string {err}"));
                    }
                }
                WorkerCmd::SetOwnBook(flag) => {
                    engine.config.own_book = flag;
                }
                WorkerCmd::SetBookFile(path) => {
                    if let Err(err) = engine.load_book_file(&path) {
                        send_line(&worker_out, &format!("info string {err}"));
                    }
                }
                WorkerCmd::SetBookPack(path) => {
                    if let Err(err) = load_pack_for_uci(
                        &mut engine,
                        &path,
                        crate::pack::PackAssetKind::Book,
                        pack_key_resolver.as_ref(),
                    ) {
                        send_line(&worker_out, &format!("info string {err}"));
                    }
                }
                WorkerCmd::SetBookVariety(v) => {
                    engine.config.book_variety = v.min(100);
                }
                WorkerCmd::SetTablebasePath(path) => {
                    if let Err(err) = engine.load_tablebase_path(&path) {
                        send_line(&worker_out, &format!("info string {err}"));
                    }
                }
                WorkerCmd::SetTablebasePack(path) => {
                    if let Err(err) = load_pack_for_uci(
                        &mut engine,
                        &path,
                        crate::pack::PackAssetKind::Tablebase,
                        pack_key_resolver.as_ref(),
                    ) {
                        send_line(&worker_out, &format!("info string {err}"));
                    }
                }
                WorkerCmd::SetContempt(c) => {
                    engine.config.contempt = c.clamp(-100, 100);
                }
                WorkerCmd::SetShowWdl(flag) => {
                    engine.config.show_wdl = flag;
                }
                WorkerCmd::ClearHash => engine.clear_hash(),
                WorkerCmd::Eval(pos) => {
                    let summary = engine.explain_position(&pos);
                    send_line(&worker_out, &format!("info string eval {summary}"));
                }
                WorkerCmd::Explain { pos, played, depth } => {
                    if let Some(mv) = played {
                        let limits = SearchLimits {
                            depth: Some(depth.clamp(1, 20)),
                            ..SearchLimits::default()
                        };
                        match engine.review_move(&pos, mv, &limits) {
                            Ok(rev) => send_line(
                                &worker_out,
                                &format!("info string review_json {}", rev.to_json()),
                            ),
                            Err(err) => {
                                send_line(&worker_out, &format!("info string explain error {err}"));
                            }
                        }
                    } else {
                        let rep = engine.analyze_position_report(&pos);
                        send_line(
                            &worker_out,
                            &format!("info string explain_json {}", rep.to_json()),
                        );
                    }
                }
                WorkerCmd::Sync(ack) => {
                    let _ = ack.send(());
                }
                WorkerCmd::Quit => break,
            }
        }
    });

    let mut pos = Position::startpos();
    let mut pending_banmoves: Vec<Move> = Vec::new();
    let mut active_stop: Option<Arc<AtomicBool>> = None;
    let mut active_ponder: Option<Arc<AtomicBool>> = None;
    let mut line = String::new();

    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut tokens = trimmed.split_whitespace();
        let Some(cmd) = tokens.next() else {
            continue;
        };

        match cmd {
            "uci" | "ucci" => {
                send_line(&out, &format!("id name {ENGINE_DISPLAY_NAME}"));
                send_line(&out, &format!("id author {ENGINE_AUTHOR}"));
                send_line(&out, "option name Hash type spin default 64 min 1 max 4096");
                send_line(&out, "option name Threads type spin default 1 min 1 max 64");
                send_line(&out, "option name MultiPV type spin default 1 min 1 max 10");
                send_line(
                    &out,
                    "option name Skill Level type spin default 20 min 0 max 20",
                );
                send_line(
                    &out,
                    "option name UCI_LimitStrength type check default false",
                );
                send_line(
                    &out,
                    &format!(
                        "option name UCI_Elo type spin default {} min {} max {}",
                        crate::search::DEFAULT_UCI_ELO,
                        crate::search::MIN_UCI_ELO,
                        crate::search::MAX_UCI_ELO
                    ),
                );
                send_line(
                    &out,
                    "option name Move Overhead type spin default 30 min 0 max 2000",
                );
                send_line(&out, "option name Ponder type check default false");
                send_line(&out, "option name Use NNUE type check default true");
                send_line(&out, "option name EvalFile type string default <internal>");
                send_line(&out, "option name EvalPack type string default <empty>");
                send_line(&out, "option name OwnBook type check default false");
                send_line(&out, "option name BookFile type string default <internal>");
                send_line(&out, "option name BookPack type string default <empty>");
                send_line(
                    &out,
                    "option name BookVariety type spin default 50 min 0 max 100",
                );
                send_line(
                    &out,
                    "option name TablebasePath type string default <empty>",
                );
                send_line(
                    &out,
                    "option name TablebasePack type string default <empty>",
                );
                send_line(
                    &out,
                    "option name Contempt type spin default 0 min -100 max 100",
                );
                send_line(&out, "option name UCI_ShowWDL type check default false");
                send_line(&out, "option name Clear Hash type button");
                if cmd == "ucci" {
                    send_line(&out, "ucciok");
                } else {
                    send_line(&out, "uciok");
                }
            }
            "isready" => {
                // If an unstopped search is currently queued or running, reply immediately
                // so `isready` never blocks during `go infinite` / `go ponder`.
                // Otherwise (after `stop`, `ucinewgame`, `setoption`, or when idle),
                // synchronize with the worker thread before emitting `readyok`.
                if active_stop.is_some() && pending_searches.load(Ordering::SeqCst) > 0 {
                    send_line(&out, "readyok");
                } else {
                    let (ack_tx, ack_rx) = mpsc::channel();
                    if tx.send(WorkerCmd::Sync(ack_tx)).is_ok() {
                        let _ = ack_rx.recv();
                    }
                    send_line(&out, "readyok");
                }
            }
            "ucinewgame" | "uccinewgame" => {
                if let Some(flag) = active_stop.take() {
                    flag.store(true, Ordering::SeqCst);
                }
                active_ponder = None;
                pending_banmoves.clear();
                pos = Position::startpos();
                let _ = tx.send(WorkerCmd::ClearHash);
            }
            "setoption" => {
                handle_setoption(trimmed, &tx);
            }
            "position" => {
                pending_banmoves.clear();
                if let Err(err) = apply_position(trimmed, &mut pos) {
                    send_line(&out, &format!("info string {err}"));
                }
            }
            "banmoves" => {
                pending_banmoves.clear();
                for tok in tokens {
                    if let Some(mv) = Move::from_uci(tok) {
                        pending_banmoves.push(mv);
                    }
                }
            }
            "go" => {
                if let Some(flag) = active_stop.take() {
                    flag.store(true, Ordering::SeqCst);
                }
                let mut limits = parse_go(trimmed, pos.side);
                for &bm in &pending_banmoves {
                    if !limits.banmoves.iter().any(|m| m.same_coords(bm)) {
                        limits.banmoves.push(bm);
                    }
                }
                let stop_flag = Arc::new(AtomicBool::new(false));
                let ponder_flag = if limits.ponder {
                    let pf = Arc::new(AtomicBool::new(true));
                    active_ponder = Some(Arc::clone(&pf));
                    Some(pf)
                } else {
                    active_ponder = None;
                    None
                };
                active_stop = Some(Arc::clone(&stop_flag));
                pending_searches.fetch_add(1, Ordering::SeqCst);
                if tx
                    .send(WorkerCmd::Search {
                        pos: Box::new(pos.clone()),
                        limits,
                        stop_flag,
                        ponder_flag,
                    })
                    .is_err()
                {
                    pending_searches.fetch_sub(1, Ordering::SeqCst);
                }
            }
            "ponderhit" => {
                if let Some(pf) = active_ponder.take() {
                    pf.store(false, Ordering::SeqCst);
                }
            }
            "stop" => {
                if let Some(pf) = active_ponder.take() {
                    pf.store(false, Ordering::SeqCst);
                }
                if let Some(flag) = active_stop.take() {
                    flag.store(true, Ordering::SeqCst);
                }
            }
            "quit" => {
                if let Some(pf) = active_ponder.take() {
                    pf.store(false, Ordering::SeqCst);
                }
                if let Some(flag) = active_stop.take() {
                    flag.store(true, Ordering::SeqCst);
                }
                let _ = tx.send(WorkerCmd::Quit);
                break;
            }
            "d" => {
                send_line(&out, &format!("info string fen {}", pos.to_fen()));
            }
            "eval" => {
                let _ = tx.send(WorkerCmd::Eval(Box::new(pos.clone())));
            }
            "explain" => {
                let mut played: Option<Move> = None;
                let mut depth: u32 = 8;
                let toks: Vec<&str> = tokens.collect();
                let mut i = 0usize;
                while i < toks.len() {
                    match toks[i] {
                        "move" if i + 1 < toks.len() => {
                            played = Move::from_uci(toks[i + 1]);
                            i += 2;
                        }
                        "depth" if i + 1 < toks.len() => {
                            if let Ok(d) = toks[i + 1].parse::<u32>() {
                                depth = d;
                            }
                            i += 2;
                        }
                        _ => i += 1,
                    }
                }
                let _ = tx.send(WorkerCmd::Explain {
                    pos: Box::new(pos.clone()),
                    played,
                    depth,
                });
            }
            "perft" => {
                let d = tokens
                    .next()
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(1)
                    .min(7);
                let mut p = pos.clone();
                let nodes = perft(&mut p, d);
                send_line(&out, &format!("info string perft({d}) = {nodes}"));
            }
            "bench" => {
                let d = tokens
                    .next()
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(5);
                let (nodes, ms) = run_bench(d);
                let nps = (nodes as u128 * 1000) / ms;
                send_line(
                    &out,
                    &format!("info string bench depth {d} nodes {nodes} time {ms}ms nps {nps}"),
                );
            }
            _ => {}
        }
    }

    if let Some(pf) = active_ponder.take() {
        pf.store(false, Ordering::SeqCst);
    }
    if let Some(flag) = active_stop.take() {
        flag.store(true, Ordering::SeqCst);
    }
    let _ = tx.send(WorkerCmd::Quit);
    let _ = worker.join();
}

fn handle_setoption(line: &str, tx: &mpsc::Sender<WorkerCmd>) {
    let trimmed = line.trim();
    let Some(rest) = trimmed.strip_prefix("setoption").map(str::trim_start) else {
        return;
    };
    if rest.is_empty() {
        return;
    }

    let mut spans: Vec<(usize, usize, &str)> = Vec::new();
    let mut tok_start: Option<usize> = None;
    for (idx, ch) in rest.char_indices() {
        if ch.is_whitespace() {
            if let Some(start) = tok_start.take() {
                spans.push((start, idx, &rest[start..idx]));
            }
        } else if tok_start.is_none() {
            tok_start = Some(idx);
        }
    }
    if let Some(start) = tok_start {
        spans.push((start, rest.len(), &rest[start..]));
    }
    if spans.is_empty() {
        return;
    }

    let (name, value) = if spans[0].2.eq_ignore_ascii_case("name") {
        if let Some(val_pos) = spans
            .iter()
            .enumerate()
            .skip(1)
            .find(|(_, s)| s.2.eq_ignore_ascii_case("value"))
            .map(|(idx, _)| idx)
        {
            let name = spans[1..val_pos]
                .iter()
                .map(|s| s.2)
                .collect::<Vec<_>>()
                .join(" ")
                .to_ascii_lowercase();
            let value = if val_pos + 1 < spans.len() {
                rest[spans[val_pos + 1].0..].trim_end().to_string()
            } else {
                String::new()
            };
            (name, value)
        } else {
            let name = spans[1..]
                .iter()
                .map(|s| s.2)
                .collect::<Vec<_>>()
                .join(" ")
                .to_ascii_lowercase();
            (name, String::new())
        }
    } else {
        // UCCI shorthand syntax: `setoption <option_name> [value]`
        let name = spans[0].2.to_ascii_lowercase();
        let value = if spans.len() >= 2 {
            rest[spans[1].0..].trim_end().to_string()
        } else {
            String::new()
        };
        (name, value)
    };

    match name.as_str() {
        "hash" | "hashsize" => {
            if let Ok(mb) = value.parse::<usize>() {
                let _ = tx.send(WorkerCmd::SetHash(mb));
            }
        }
        "threads" => {
            if let Ok(t) = value.parse::<usize>() {
                let _ = tx.send(WorkerCmd::SetThreads(t));
            }
        }
        "multipv" => {
            if let Ok(n) = value.parse::<u32>() {
                let _ = tx.send(WorkerCmd::SetMultiPv(n));
            }
        }
        "skill level" => {
            if let Ok(s) = value.parse::<u8>() {
                let _ = tx.send(WorkerCmd::SetSkillLevel(s));
            }
        }
        "uci_limitstrength" | "limitstrength" => {
            if let Ok(flag) = value.to_ascii_lowercase().parse::<bool>() {
                let _ = tx.send(WorkerCmd::SetLimitStrength(flag));
            }
        }
        "uci_elo" | "elo" => {
            if let Ok(elo) = value.parse::<u16>() {
                let _ = tx.send(WorkerCmd::SetUciElo(elo));
            }
        }
        "move overhead" => {
            if let Ok(ms) = value.parse::<u64>() {
                let _ = tx.send(WorkerCmd::SetMoveOverhead(ms));
            }
        }
        "use nnue" | "usennue" => {
            if let Ok(flag) = value.to_ascii_lowercase().parse::<bool>() {
                let _ = tx.send(WorkerCmd::SetUseNnue(flag));
            }
        }
        "evalfile" => {
            let _ = tx.send(WorkerCmd::SetEvalFile(value));
        }
        "evalpack" => {
            let _ = tx.send(WorkerCmd::SetEvalPack(value));
        }
        "ownbook" | "usebook" => {
            if let Ok(flag) = value.to_ascii_lowercase().parse::<bool>() {
                let _ = tx.send(WorkerCmd::SetOwnBook(flag));
            }
        }
        "bookfile" | "bookfiles" => {
            let _ = tx.send(WorkerCmd::SetBookFile(value));
        }
        "bookpack" => {
            let _ = tx.send(WorkerCmd::SetBookPack(value));
        }
        "bookvariety" | "book variety" => {
            if let Ok(v) = value.parse::<u8>() {
                let _ = tx.send(WorkerCmd::SetBookVariety(v));
            }
        }
        "tablebasepath" | "syzygypath" => {
            let _ = tx.send(WorkerCmd::SetTablebasePath(value));
        }
        "tablebasepack" => {
            let _ = tx.send(WorkerCmd::SetTablebasePack(value));
        }
        "contempt" => {
            if let Ok(c) = value.parse::<i32>() {
                let _ = tx.send(WorkerCmd::SetContempt(c));
            }
        }
        "uci_showwdl" => {
            if let Ok(flag) = value.to_ascii_lowercase().parse::<bool>() {
                let _ = tx.send(WorkerCmd::SetShowWdl(flag));
            }
        }
        "clear hash" | "clearhash" => {
            let _ = tx.send(WorkerCmd::ClearHash);
        }
        _ => {}
    }
}

fn apply_position(line: &str, pos: &mut Position) -> Result<(), String> {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    if tokens.len() < 2 {
        return Err("missing position specifier".into());
    }

    let mut idx = 1usize;
    let mut next_pos = if tokens[idx] == "startpos" {
        idx += 1;
        Position::startpos()
    } else if tokens[idx] == "fen" {
        idx += 1;
        let fen_start = idx;
        while idx < tokens.len() && tokens[idx] != "moves" {
            idx += 1;
        }
        let fen_str = tokens[fen_start..idx].join(" ");
        Position::from_fen(&fen_str)?
    } else {
        return Err(format!("unknown position target: {}", tokens[idx]));
    };

    if idx < tokens.len() && tokens[idx] == "moves" {
        idx += 1;
        while idx < tokens.len() {
            next_pos.apply_uci_move(tokens[idx])?;
            idx += 1;
        }
    }

    *pos = next_pos;
    Ok(())
}

fn parse_go(line: &str, side: Color) -> SearchLimits {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    let mut limits = SearchLimits::default();
    let mut has_constraint = false;
    let mut i = 1usize;

    while i < tokens.len() {
        match tokens[i] {
            "depth" => {
                if let Some(v) = tokens.get(i + 1).and_then(|s| s.parse::<u32>().ok()) {
                    limits.depth = Some(v);
                    has_constraint = true;
                    i += 1;
                }
            }
            "mate" => {
                if let Some(v) = tokens.get(i + 1).and_then(|s| s.parse::<u32>().ok()) {
                    limits.mate = Some(v);
                    has_constraint = true;
                    i += 1;
                }
            }
            "movetime" => {
                if let Some(v) = tokens.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    limits.movetime_ms = Some(v);
                    has_constraint = true;
                    i += 1;
                }
            }
            "nodes" => {
                if let Some(v) = tokens.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    limits.nodes = Some(v);
                    has_constraint = true;
                    i += 1;
                }
            }
            "infinite" => {
                limits.infinite = true;
                has_constraint = true;
            }
            "ponder" => {
                limits.ponder = true;
                has_constraint = true;
            }
            "time" => {
                // UCCI `go time <ms>` maps to the side-to-move's remaining clock
                if let Some(v) = tokens.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    match side {
                        Color::Red => limits.wtime_ms = Some(v),
                        Color::Black => limits.btime_ms = Some(v),
                    }
                    has_constraint = true;
                    i += 1;
                }
            }
            "opptime" => {
                if let Some(v) = tokens.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    match side.opposite() {
                        Color::Red => limits.wtime_ms = Some(v),
                        Color::Black => limits.btime_ms = Some(v),
                    }
                    i += 1;
                }
            }
            "increment" => {
                if let Some(v) = tokens.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    match side {
                        Color::Red => limits.winc_ms = Some(v),
                        Color::Black => limits.binc_ms = Some(v),
                    }
                    i += 1;
                }
            }
            "oppincrement" => {
                if let Some(v) = tokens.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    match side.opposite() {
                        Color::Red => limits.winc_ms = Some(v),
                        Color::Black => limits.binc_ms = Some(v),
                    }
                    i += 1;
                }
            }
            "wtime" => {
                if let Some(v) = tokens.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    limits.wtime_ms = Some(v);
                    has_constraint = true;
                    i += 1;
                }
            }
            "btime" => {
                if let Some(v) = tokens.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    limits.btime_ms = Some(v);
                    has_constraint = true;
                    i += 1;
                }
            }
            "winc" => {
                if let Some(v) = tokens.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    limits.winc_ms = Some(v);
                    i += 1;
                }
            }
            "binc" => {
                if let Some(v) = tokens.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    limits.binc_ms = Some(v);
                    i += 1;
                }
            }
            "movestogo" => {
                if let Some(v) = tokens.get(i + 1).and_then(|s| s.parse::<u32>().ok()) {
                    limits.movestogo = Some(v);
                    i += 1;
                }
            }
            "searchmoves" => {
                while let Some(&next_tok) = tokens.get(i + 1) {
                    if let Some(mv) = Move::from_uci(next_tok) {
                        limits.searchmoves.push(mv);
                        i += 1;
                    } else {
                        break;
                    }
                }
            }
            "banmoves" => {
                while let Some(&next_tok) = tokens.get(i + 1) {
                    if let Some(mv) = Move::from_uci(next_tok) {
                        limits.banmoves.push(mv);
                        i += 1;
                    } else {
                        break;
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }

    if !has_constraint {
        limits.infinite = true;
    }
    limits
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn setoption_preserves_consecutive_spaces_in_paths() {
        let (tx, rx) = mpsc::channel();
        handle_setoption(
            "setoption name EvalFile value /tmp/dir  with  spaces/net.xqnn",
            &tx,
        );
        match rx.try_recv().unwrap() {
            WorkerCmd::SetEvalFile(path) => {
                assert_eq!(path, "/tmp/dir  with  spaces/net.xqnn");
            }
            _ => panic!("expected SetEvalFile"),
        }
    }

    #[test]
    fn uci_key_resolver_loads_book_and_tablebase_packs_in_memory() {
        let seed = [0x5Au8; 32];
        let key_id = 1u32;
        let key = crate::pack::derive_tier1_key(&seed, key_id);

        let dir = std::env::temp_dir().join(format!(
            "uci_pack_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let book_raw = crate::book::OpeningBook::init_builtin().to_binary_bytes();
        let book_pack = crate::pack::pack_asset(
            crate::pack::PackAssetKind::Book,
            key_id,
            &key,
            &[1u8; 12],
            &book_raw,
        );
        let book_path = dir.join("book.xqpack");
        std::fs::write(&book_path, &book_pack).unwrap();

        let pos = Position::from_fen("3ak4/9/9/9/9/9/9/9/9/3K4R w - - 0 1").unwrap();
        let mut map = std::collections::BTreeMap::new();
        map.insert(
            pos.hash,
            (
                crate::tb::TbWdl::Win,
                Some(1),
                Some(Move::from_uci("i0i9").unwrap()),
            ),
        );
        let tb_raw = crate::tb::Tablebase::encode_entries(&map);
        let tb_pack = crate::pack::pack_asset(
            crate::pack::PackAssetKind::Tablebase,
            key_id,
            &key,
            &[2u8; 12],
            &tb_raw,
        );
        let tb_path = dir.join("tb.xqpack");
        std::fs::write(&tb_path, &tb_pack).unwrap();

        let commands = format!(
            "uci\nsetoption name OwnBook value true\nsetoption name EvalPack value {}\nsetoption name BookPack value {}\nsetoption name TablebasePack value {}\nisready\nposition fen 3ak4/9/9/9/9/9/9/9/9/3K4R w - - 0 1\ngo depth 2\nquit\n",
            book_path.display(),
            book_path.display(),
            tb_path.display(),
        );

        struct SharedWriter(Arc<Mutex<Vec<u8>>>);
        impl Write for SharedWriter {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let buf = Arc::new(Mutex::new(Vec::new()));
        let resolver: PackKeyResolver = Arc::new(move |id| {
            if id == key_id {
                Ok(crate::pack::derive_tier1_key(&seed, id))
            } else {
                Err(format!("unknown key_id {id}"))
            }
        });
        run_with_io_and_key_resolver(
            io::Cursor::new(commands.into_bytes()),
            SharedWriter(Arc::clone(&buf)),
            Some(resolver),
        );
        let _ = std::fs::remove_dir_all(&dir);

        let out = String::from_utf8(buf.lock().unwrap().clone()).unwrap();
        assert!(out.contains("option name EvalPack type string"));
        assert!(out.contains("option name BookPack type string"));
        assert!(out.contains("option name TablebasePack type string"));
        assert!(
            out.contains("info string xqpack asset kind mismatch: expected nnue, got book"),
            "EvalPack must reject book pack before loading:\n{out}"
        );
        assert!(out.contains("readyok"));
        assert!(out.contains("bestmove i0i9"), "output was:\n{out}");
    }
}
