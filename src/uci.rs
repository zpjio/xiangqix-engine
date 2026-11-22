//! Asynchronous UCI protocol loop with non-blocking `stop` / `isready` / `quit`.

use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;

use crate::movegen::perft;
use crate::position::Position;
use crate::run_bench;
use crate::search::{SearchConfig, SearchEngine, SearchLimits};

pub const ENGINE_NAME: &str = "XiangqiX Engine";
pub const ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const ENGINE_DISPLAY_NAME: &str = concat!("XiangqiX Engine ", env!("CARGO_PKG_VERSION"));
pub const ENGINE_AUTHOR: &str = "XiangqiX / 象棋X contributors";

enum WorkerCmd {
    Search {
        pos: Box<Position>,
        limits: SearchLimits,
        stop_flag: Arc<AtomicBool>,
    },
    SetHash(usize),
    SetThreads(usize),
    SetMultiPv(u32),
    SetSkillLevel(u8),
    SetMoveOverhead(u64),
    ClearHash,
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
    run_with_io(stdin.lock(), stdout);
}

pub fn run_with_io<R: BufRead, W: Write + Send + 'static>(mut reader: R, writer: W) {
    let out = Arc::new(Mutex::new(writer));
    let (tx, rx) = mpsc::channel::<WorkerCmd>();
    let searching = Arc::new(AtomicBool::new(false));

    let worker_out = Arc::clone(&out);
    let worker_searching = Arc::clone(&searching);
    let worker = thread::spawn(move || {
        let mut engine = SearchEngine::new(SearchConfig::default());
        while let Ok(cmd) = rx.recv() {
            match cmd {
                WorkerCmd::Search {
                    pos,
                    limits,
                    stop_flag,
                } => {
                    worker_searching.store(true, Ordering::SeqCst);
                    let line_out = Arc::clone(&worker_out);
                    let outcome = engine.search(&pos, &limits, &stop_flag, |line| {
                        let score_str = if let Some(m) = line.mate_in {
                            format!("mate {m}")
                        } else {
                            format!("cp {}", line.score_cp)
                        };
                        let pv_str = line
                            .pv
                            .iter()
                            .map(|m| m.to_uci())
                            .collect::<Vec<_>>()
                            .join(" ");
                        let msg = format!(
                            "info depth {} seldepth {} multipv {} score {} nodes {} nps {} hashfull {} time {} pv {}",
                            line.depth,
                            line.seldepth,
                            line.multipv,
                            score_str,
                            line.nodes,
                            line.nps,
                            line.hashfull,
                            line.time_ms,
                            pv_str
                        );
                        send_line(&line_out, &msg);
                    });
                    worker_searching.store(false, Ordering::SeqCst);

                    let bm = outcome.bestmove.to_uci();
                    let best_line = if let Some(ponder) = outcome.ponder {
                        format!("bestmove {bm} ponder {}", ponder.to_uci())
                    } else {
                        format!("bestmove {bm}")
                    };
                    send_line(&worker_out, &best_line);
                }
                WorkerCmd::SetHash(mb) => engine.set_hash_mb(mb),
                WorkerCmd::SetThreads(t) => engine.config.threads = t.clamp(1, 64),
                WorkerCmd::SetMultiPv(n) => engine.config.multipv = n.clamp(1, 10),
                WorkerCmd::SetSkillLevel(s) => engine.config.skill_level = s.min(20),
                WorkerCmd::SetMoveOverhead(ms) => {
                    engine.config.move_overhead_ms = ms.min(2000);
                }
                WorkerCmd::ClearHash => engine.clear_hash(),
                WorkerCmd::Sync(ack) => {
                    let _ = ack.send(());
                }
                WorkerCmd::Quit => break,
            }
        }
    });

    let mut pos = Position::startpos();
    let mut active_stop: Option<Arc<AtomicBool>> = None;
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
            "uci" => {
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
                    "option name Move Overhead type spin default 30 min 0 max 2000",
                );
                send_line(&out, "option name Clear Hash type button");
                send_line(&out, "uciok");
            }
            "isready" => {
                if searching.load(Ordering::SeqCst) {
                    send_line(&out, "readyok");
                } else {
                    let (ack_tx, ack_rx) = mpsc::channel();
                    if tx.send(WorkerCmd::Sync(ack_tx)).is_ok() {
                        let _ = ack_rx.recv();
                    }
                    send_line(&out, "readyok");
                }
            }
            "ucinewgame" => {
                if let Some(flag) = &active_stop {
                    flag.store(true, Ordering::SeqCst);
                }
                pos = Position::startpos();
                let _ = tx.send(WorkerCmd::ClearHash);
            }
            "setoption" => {
                handle_setoption(trimmed, &tx);
            }
            "position" => {
                if let Err(err) = apply_position(trimmed, &mut pos) {
                    send_line(&out, &format!("info string {err}"));
                }
            }
            "go" => {
                if let Some(flag) = &active_stop {
                    flag.store(true, Ordering::SeqCst);
                }
                let limits = parse_go(trimmed);
                let stop_flag = Arc::new(AtomicBool::new(false));
                active_stop = Some(Arc::clone(&stop_flag));
                let _ = tx.send(WorkerCmd::Search {
                    pos: Box::new(pos.clone()),
                    limits,
                    stop_flag,
                });
            }
            "stop" => {
                if let Some(flag) = &active_stop {
                    flag.store(true, Ordering::SeqCst);
                }
            }
            "quit" => {
                if let Some(flag) = &active_stop {
                    flag.store(true, Ordering::SeqCst);
                }
                let _ = tx.send(WorkerCmd::Quit);
                break;
            }
            "d" => {
                send_line(&out, &format!("info string fen {}", pos.to_fen()));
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

    if let Some(flag) = &active_stop {
        flag.store(true, Ordering::SeqCst);
    }
    let _ = tx.send(WorkerCmd::Quit);
    let _ = worker.join();
}

fn handle_setoption(line: &str, tx: &mpsc::Sender<WorkerCmd>) {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    let mut name_parts = Vec::new();
    let mut value_parts = Vec::new();
    let mut mode = 0u8;

    for &tok in tokens.iter().skip(1) {
        if tok.eq_ignore_ascii_case("name") && mode == 0 {
            mode = 1;
            continue;
        }
        if tok.eq_ignore_ascii_case("value") && mode == 1 {
            mode = 2;
            continue;
        }
        match mode {
            1 => name_parts.push(tok),
            2 => value_parts.push(tok),
            _ => {}
        }
    }

    let name = name_parts.join(" ").to_ascii_lowercase();
    let value = value_parts.join(" ");

    match name.as_str() {
        "hash" => {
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
        "move overhead" => {
            if let Ok(ms) = value.parse::<u64>() {
                let _ = tx.send(WorkerCmd::SetMoveOverhead(ms));
            }
        }
        "clear hash" => {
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

fn parse_go(line: &str) -> SearchLimits {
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
            _ => {}
        }
        i += 1;
    }

    if !has_constraint {
        limits.infinite = true;
    }
    limits
}
