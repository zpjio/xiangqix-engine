//! Standalone WebAssembly (`wasm32-unknown-unknown`) C-ABI exports — **ABI v4**.
//!
//! Single-threaded friendly, zero Rust-side dependencies, no `wasm-bindgen`.
//! The single wasm import is the clock: `env.xiangqix_now_ms() -> f64` (milliseconds).
//! Supplying a live clock is what makes `movetime` limits terminate a search; a constant-returning
//! stub is acceptable and simply makes time limits ineffective (depth/nodes still work).
//!
//! Memory ownership: callers allocate input buffers with `xiangqix_wasm_alloc` and free values
//! returned by `*-json` exports with `xiangqix_wasm_dealloc`. Packed results use
//! `(ptr << 32) | len` so a single `u64` carries both.
//!
//! Result envelope for every `*-json` export:
//! `{"ok":true,...}` on success, `{"ok":false,"code":<i32>,"message":"..."}` on failure.
//! The same error is retrievable through `xiangqix_wasm_last_error_json()`.
//!
//! See `docs/wasm-abi.md` / `docs/wasm-abi.json` for the normative contract.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::host::{EngineOptionUpdate, LocalEngineSession};
use crate::position::Position;
use crate::search::{SearchConfig, SearchLimits, SearchLine};
use crate::types::Move;

/// Bumped whenever an export is added, removed, or changes semantics.
pub const WASM_ABI_VERSION: u32 = 4;

/// Error codes reported through the JSON envelope and `last_error_json`.
pub const ERR_EMPTY_INPUT: i32 = -1;
pub const ERR_INVALID_UTF8: i32 = -2;
pub const ERR_INVALID_FEN: i32 = -3;
pub const ERR_INVALID_MOVE: i32 = -4;
pub const ERR_LOAD_FAILED: i32 = -6;

thread_local! {
    static SESSION: RefCell<LocalEngineSession> = RefCell::new(LocalEngineSession::new(SearchConfig {
        hash_mb: 16,
        threads: 1,
        ..SearchConfig::default()
    }));
    static STOP_FLAG: Arc<AtomicBool> = Arc::new(AtomicBool::new(false));
    static LAST_ERROR: RefCell<(i32, String)> = const { RefCell::new((0, String::new())) };
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn pack_utf8(s: String) -> u64 {
    let boxed = s.into_bytes().into_boxed_slice();
    let len = boxed.len() as u64;
    let ptr = Box::into_raw(boxed) as *mut u8 as usize as u64;
    (ptr << 32) | (len & 0xffff_ffff)
}

fn record_error(code: i32, msg: &str) {
    LAST_ERROR.with(|cell| *cell.borrow_mut() = (code, msg.to_string()));
}

fn fail(code: i32, msg: &str) -> u64 {
    record_error(code, msg);
    pack_utf8(format!(
        "{{\"ok\":false,\"code\":{code},\"message\":\"{}\"}}",
        escape_json(msg)
    ))
}

unsafe fn read_utf8<'a>(ptr: *const u8, len: usize) -> Result<&'a str, i32> {
    if ptr.is_null() || len == 0 {
        return Err(ERR_EMPTY_INPUT);
    }
    let bytes = std::slice::from_raw_parts(ptr, len);
    std::str::from_utf8(bytes).map_err(|_| ERR_INVALID_UTF8)
}

fn parse_position(fen: &str) -> Result<Position, (i32, String)> {
    Position::from_fen(fen.trim()).map_err(|e| (ERR_INVALID_FEN, e))
}

fn line_json(line: &SearchLine) -> String {
    let pv = line
        .pv
        .iter()
        .map(|m| format!("\"{}\"", m.to_uci()))
        .collect::<Vec<_>>()
        .join(",");
    let mate = match line.mate_in {
        Some(m) => m.to_string(),
        None => "null".to_string(),
    };
    format!(
        "{{\"multipv\":{},\"depth\":{},\"seldepth\":{},\"scoreCp\":{},\"mateIn\":{mate},\
         \"wdl\":[{},{},{}],\"nodes\":{},\"nps\":{},\"hashfull\":{},\"timeMs\":{},\"pv\":[{pv}]}}",
        line.multipv,
        line.depth,
        line.seldepth,
        line.score_cp,
        line.wdl.0,
        line.wdl.1,
        line.wdl.2,
        line.nodes,
        line.nps,
        line.hashfull,
        line.time_ms,
    )
}

#[no_mangle]
pub extern "C" fn xiangqix_wasm_abi_version() -> u32 {
    WASM_ABI_VERSION
}

#[no_mangle]
pub extern "C" fn xiangqix_wasm_alloc(len: usize) -> *mut u8 {
    if len == 0 {
        return std::ptr::NonNull::<u8>::dangling().as_ptr();
    }
    let boxed = vec![0u8; len].into_boxed_slice();
    Box::into_raw(boxed) as *mut u8
}

/// # Safety
/// `ptr` and `len` must match a buffer returned by `xiangqix_wasm_alloc` or a `*-json` export.
#[no_mangle]
pub unsafe extern "C" fn xiangqix_wasm_dealloc(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    let slice = std::slice::from_raw_parts_mut(ptr, len);
    drop(Box::from_raw(slice));
}

/// Fallback clock seed (see `env.xiangqix_now_ms`); safe to ignore.
#[no_mangle]
pub extern "C" fn xiangqix_wasm_set_clock_ms(now_ms: u64) {
    crate::search::clock::set_wasm_clock_ms(now_ms);
}

/// Requests cancellation of the current search. Effective only when the host can call this
/// concurrently (threaded host); on a single-threaded worker it is a no-op and time limits are
/// the supported way to bound a search.
#[no_mangle]
pub extern "C" fn xiangqix_wasm_request_stop() {
    STOP_FLAG.with(|flag| flag.store(true, Ordering::SeqCst));
}

#[no_mangle]
pub extern "C" fn xiangqix_wasm_nnue_state() -> u32 {
    SESSION.with(|cell| u32::from(cell.borrow().nnue_active()))
}

/// Clears the transposition table and per-game state (call when a new game starts).
#[no_mangle]
pub extern "C" fn xiangqix_wasm_new_game() {
    SESSION.with(|cell| cell.borrow_mut().new_game());
}

#[no_mangle]
pub extern "C" fn xiangqix_wasm_last_error_json() -> u64 {
    let (code, msg) = LAST_ERROR.with(|cell| cell.borrow().clone());
    pack_utf8(format!(
        "{{\"code\":{code},\"message\":\"{}\"}}",
        escape_json(&msg)
    ))
}

#[no_mangle]
pub extern "C" fn xiangqix_wasm_set_hash_mb(mb: u32) -> i32 {
    let result = SESSION.with(|cell| {
        cell.borrow_mut()
            .apply_option(EngineOptionUpdate::HashMb(mb.clamp(1, 512) as usize))
    });
    match result {
        Ok(()) => 0,
        Err(e) => {
            record_error(ERR_LOAD_FAILED, &e);
            ERR_LOAD_FAILED
        }
    }
}

#[no_mangle]
pub extern "C" fn xiangqix_wasm_set_limit_strength(enabled: i32, elo: u16) -> i32 {
    SESSION.with(|cell| {
        let mut s = cell.borrow_mut();
        let _ = s.apply_option(EngineOptionUpdate::LimitStrength(enabled != 0));
        let _ = s.apply_option(EngineOptionUpdate::UciElo(elo));
    });
    0
}

/// # Safety
/// `ptr..ptr+len` must be a valid readable byte slice containing `.xqnn` weights.
#[no_mangle]
pub unsafe extern "C" fn xiangqix_wasm_load_nnue_bytes(ptr: *const u8, len: usize) -> i32 {
    if ptr.is_null() || len == 0 {
        record_error(ERR_EMPTY_INPUT, "empty weights buffer");
        return ERR_EMPTY_INPUT;
    }
    let slice = std::slice::from_raw_parts(ptr, len);
    let owned: Arc<[u8]> = Arc::from(slice);
    let result = SESSION.with(|cell| {
        cell.borrow_mut()
            .apply_option(EngineOptionUpdate::EvalBytes(owned))
    });
    match result {
        Ok(()) => 0,
        Err(e) => {
            record_error(ERR_LOAD_FAILED, &e);
            ERR_LOAD_FAILED
        }
    }
}

/// # Safety
/// `ptr..ptr+len` must be a valid readable byte slice containing `.xqbook` v1 data.
#[no_mangle]
pub unsafe extern "C" fn xiangqix_wasm_load_book_bytes(ptr: *const u8, len: usize) -> i32 {
    if ptr.is_null() || len == 0 {
        record_error(ERR_EMPTY_INPUT, "empty book buffer");
        return ERR_EMPTY_INPUT;
    }
    let slice = std::slice::from_raw_parts(ptr, len);
    let owned: Arc<[u8]> = Arc::from(slice);
    let result = SESSION.with(|cell| {
        cell.borrow_mut()
            .apply_option(EngineOptionUpdate::BookBytes(owned))
    });
    match result {
        Ok(()) => 0,
        Err(e) => {
            record_error(ERR_LOAD_FAILED, &e);
            ERR_LOAD_FAILED
        }
    }
}

/// # Safety
/// `ptr..ptr+len` must point to `.xqpack` v1 bytes; `key_ptr` must point to 32 key bytes.
#[no_mangle]
pub unsafe extern "C" fn xiangqix_wasm_load_pack_bytes(
    ptr: *const u8,
    len: usize,
    key_ptr: *const u8,
) -> i32 {
    if ptr.is_null() || len == 0 || key_ptr.is_null() {
        record_error(ERR_EMPTY_INPUT, "empty pack buffer or key");
        return ERR_EMPTY_INPUT;
    }
    let slice = std::slice::from_raw_parts(ptr, len);
    let key_slice = std::slice::from_raw_parts(key_ptr, 32);
    let key: [u8; 32] = key_slice.try_into().unwrap();
    let owned: Arc<[u8]> = Arc::from(slice);
    let result = SESSION.with(|cell| {
        cell.borrow_mut()
            .apply_option(EngineOptionUpdate::LoadPackBytes { data: owned, key })
    });
    match result {
        Ok(()) => 0,
        Err(e) => {
            record_error(ERR_LOAD_FAILED, &e);
            ERR_LOAD_FAILED
        }
    }
}

/// Searches `fen` and returns a JSON envelope.
///
/// * `depth` — hard depth cap, `0` = no depth cap.
/// * `movetime_ms` — wall-clock budget, `0` = unlimited (needs a live `env.xiangqix_now_ms`).
/// * `nodes` — node budget, `0` = unlimited.
/// * `multipv` — number of `lines[]` entries, clamped to `1..=10`.
/// * `skill` — `0..=20`, `20` = full strength.
///
/// # Safety
/// `fen_ptr..fen_ptr+fen_len` must be valid UTF-8.
#[no_mangle]
pub unsafe extern "C" fn xiangqix_wasm_search_json(
    fen_ptr: *const u8,
    fen_len: usize,
    depth: u32,
    movetime_ms: u64,
    nodes: u64,
    multipv: u32,
    skill: u32,
) -> u64 {
    let fen = match read_utf8(fen_ptr, fen_len) {
        Ok(s) => s,
        Err(code) => {
            let msg = if code == ERR_EMPTY_INPUT {
                "empty fen"
            } else {
                "invalid utf-8 in fen"
            };
            return fail(code, msg);
        }
    };
    let pos = match parse_position(fen) {
        Ok(p) => p,
        Err((code, e)) => return fail(code, &e),
    };

    let limits = SearchLimits {
        depth: (depth > 0).then(|| depth.min(64)),
        movetime_ms: (movetime_ms > 0).then_some(movetime_ms),
        nodes: (nodes > 0).then_some(nodes),
        ..SearchLimits::default()
    };

    SESSION.with(|cell| {
        let mut session = cell.borrow_mut();
        let _ = session.apply_option(EngineOptionUpdate::MultiPv(multipv));
        let _ = session.apply_option(EngineOptionUpdate::SkillLevel(skill.min(20) as u8));
        let stop = STOP_FLAG.with(|flag| {
            flag.store(false, Ordering::SeqCst);
            Arc::clone(flag)
        });
        let started = crate::search::clock::now_ms();
        let outcome = session.search_with_stop(&pos, &limits, stop, |_| {});
        let elapsed = crate::search::clock::now_ms().saturating_sub(started);

        let best = outcome.lines.first();
        let lines = outcome
            .lines
            .iter()
            .map(line_json)
            .collect::<Vec<_>>()
            .join(",");
        let ponder = outcome
            .ponder
            .map(|m| format!("\"{}\"", m.to_uci()))
            .unwrap_or_else(|| "null".to_string());
        let nnue = session.nnue_active();
        pack_utf8(format!(
            "{{\"ok\":true,\"bestmove\":\"{}\",\"ponder\":{ponder},\"depth\":{},\"seldepth\":{},\
             \"scoreCp\":{},\"mateIn\":{},\"nodes\":{},\"elapsedMs\":{elapsed},\"nnue\":{nnue},\
             \"lines\":[{lines}]}}",
            outcome.bestmove.to_uci(),
            best.map(|l| l.depth).unwrap_or(0),
            best.map(|l| l.seldepth).unwrap_or(0),
            best.map(|l| l.score_cp).unwrap_or(0),
            best.map(|l| match l.mate_in {
                Some(m) => m.to_string(),
                None => "null".to_string(),
            })
            .unwrap_or_else(|| "null".to_string()),
            outcome.nodes,
        ))
    })
}

/// # Safety
/// `fen_ptr..fen_ptr+fen_len` must be valid UTF-8.
#[no_mangle]
pub unsafe extern "C" fn xiangqix_wasm_explain_json(fen_ptr: *const u8, fen_len: usize) -> u64 {
    let fen = match read_utf8(fen_ptr, fen_len) {
        Ok(s) => s,
        Err(code) => {
            let msg = if code == ERR_EMPTY_INPUT {
                "empty fen"
            } else {
                "invalid utf-8 in fen"
            };
            return fail(code, msg);
        }
    };
    let pos = match parse_position(fen) {
        Ok(p) => p,
        Err((code, e)) => return fail(code, &e),
    };
    SESSION.with(|cell| {
        let report = cell.borrow().explain_position(&pos);
        pack_utf8(format!("{{\"ok\":true,\"report\":{}}}", report.to_json()))
    })
}

/// # Safety
/// `fen_ptr..fen_ptr+fen_len` and `uci_ptr..uci_ptr+uci_len` must be valid UTF-8.
#[no_mangle]
pub unsafe extern "C" fn xiangqix_wasm_review_move_json(
    fen_ptr: *const u8,
    fen_len: usize,
    uci_ptr: *const u8,
    uci_len: usize,
    depth: u32,
) -> u64 {
    let fen = match read_utf8(fen_ptr, fen_len) {
        Ok(s) => s,
        Err(code) => return fail(code, "invalid fen buffer"),
    };
    let uci = match read_utf8(uci_ptr, uci_len) {
        Ok(s) => s,
        Err(code) => return fail(code, "invalid move buffer"),
    };
    let pos = match parse_position(fen) {
        Ok(p) => p,
        Err((code, e)) => return fail(code, &e),
    };
    let Some(mv) = Move::from_uci(uci.trim()) else {
        return fail(ERR_INVALID_MOVE, "invalid uci move");
    };
    let limits = SearchLimits {
        depth: Some(if depth > 0 { depth.min(16) } else { 6 }),
        ..SearchLimits::default()
    };
    SESSION.with(
        |cell| match cell.borrow_mut().review_move(&pos, mv, &limits) {
            Ok(review) => pack_utf8(format!("{{\"ok\":true,\"review\":{}}}", review.to_json())),
            Err(e) => fail(ERR_LOAD_FAILED, &e),
        },
    )
}
