//! Standalone zero-dependency WebAssembly (`wasm32-unknown-unknown`) C-ABI exports.
//!
//! Designed for single-threaded WebWorkers with optional `simd128` acceleration.
//! Memory ownership: callers allocate input buffers with `xiangqix_wasm_alloc` and free
//! returned `(ptr << 32) | len` slices with `xiangqix_wasm_dealloc`.

use std::cell::RefCell;
use std::sync::Arc;

use crate::host::{EngineOptionUpdate, LocalEngineSession};
use crate::position::Position;
use crate::search::{set_wasm_clock_ms, SearchConfig, SearchLimits};
use crate::types::Move;

thread_local! {
    static SESSION: RefCell<LocalEngineSession> = RefCell::new(LocalEngineSession::new(SearchConfig {
        hash_mb: 16,
        threads: 1,
        ..SearchConfig::default()
    }));
}

fn pack_utf8(s: String) -> u64 {
    let boxed = s.into_bytes().into_boxed_slice();
    let len = boxed.len() as u64;
    let ptr = Box::into_raw(boxed) as *mut u8 as usize as u64;
    (ptr << 32) | (len & 0xffff_ffff)
}

fn err_json(msg: &str) -> u64 {
    let escaped = msg.replace('\\', "\\\\").replace('"', "\\\"");
    pack_utf8(format!("{{\"ok\":false,\"error\":\"{escaped}\"}}"))
}

unsafe fn read_utf8<'a>(ptr: *const u8, len: usize) -> Result<&'a str, &'static str> {
    if ptr.is_null() || len == 0 {
        return Err("empty input");
    }
    let bytes = std::slice::from_raw_parts(ptr, len);
    std::str::from_utf8(bytes).map_err(|_| "invalid utf-8")
}

#[no_mangle]
pub extern "C" fn xiangqix_wasm_abi_version() -> u32 {
    3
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
/// `ptr` and `len` must match a buffer returned by `xiangqix_wasm_alloc` or a JSON export.
#[no_mangle]
pub unsafe extern "C" fn xiangqix_wasm_dealloc(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    let slice = std::slice::from_raw_parts_mut(ptr, len);
    drop(Box::from_raw(slice));
}

#[no_mangle]
pub extern "C" fn xiangqix_wasm_set_clock_ms(now_ms: u64) {
    set_wasm_clock_ms(now_ms);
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
        return -1;
    }
    let slice = std::slice::from_raw_parts(ptr, len);
    let owned: Arc<[u8]> = Arc::from(slice);
    SESSION.with(|cell| {
        let mut s = cell.borrow_mut();
        if s.apply_option(EngineOptionUpdate::EvalBytes(owned)).is_ok() {
            0
        } else {
            -6
        }
    })
}

/// # Safety
/// `ptr..ptr+len` must be a valid readable byte slice containing `.xqbook` v1 data.
#[no_mangle]
pub unsafe extern "C" fn xiangqix_wasm_load_book_bytes(ptr: *const u8, len: usize) -> i32 {
    if ptr.is_null() || len == 0 {
        return -1;
    }
    let slice = std::slice::from_raw_parts(ptr, len);
    let owned: Arc<[u8]> = Arc::from(slice);
    SESSION.with(|cell| {
        let mut s = cell.borrow_mut();
        if s.apply_option(EngineOptionUpdate::BookBytes(owned)).is_ok() {
            0
        } else {
            -6
        }
    })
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
        return -1;
    }
    let slice = std::slice::from_raw_parts(ptr, len);
    let key_slice = std::slice::from_raw_parts(key_ptr, 32);
    let key: [u8; 32] = key_slice.try_into().unwrap();
    let owned: Arc<[u8]> = Arc::from(slice);
    SESSION.with(|cell| {
        let mut s = cell.borrow_mut();
        if s.apply_option(EngineOptionUpdate::LoadPackBytes { data: owned, key })
            .is_ok()
        {
            0
        } else {
            -6
        }
    })
}

/// # Safety
/// `fen_ptr..fen_ptr+fen_len` must be valid UTF-8.
#[no_mangle]
pub unsafe extern "C" fn xiangqix_wasm_search_json(
    fen_ptr: *const u8,
    fen_len: usize,
    depth: u32,
    nodes: u64,
) -> u64 {
    let fen = match read_utf8(fen_ptr, fen_len) {
        Ok(s) => s,
        Err(e) => return err_json(e),
    };
    let pos = match Position::from_fen(fen.trim()) {
        Ok(p) => p,
        Err(e) => return err_json(&e),
    };
    SESSION.with(|cell| {
        let mut s = cell.borrow_mut();
        let limits = SearchLimits {
            depth: (depth > 0).then_some(depth.clamp(1, 20)),
            nodes: (nodes > 0).then_some(nodes),
            ..SearchLimits::default()
        };
        let out = s.search(&pos, &limits, |_| {});
        let score_cp = out.lines.first().map(|l| l.score_cp).unwrap_or(0);
        let d = out.lines.first().map(|l| l.depth).unwrap_or(0);
        let ponder = out
            .ponder
            .map(|m| format!("\"{}\"", m.to_uci()))
            .unwrap_or_else(|| "null".to_string());
        pack_utf8(format!(
            "{{\"ok\":true,\"bestmove\":\"{}\",\"ponder\":{ponder},\"scoreCp\":{score_cp},\"depth\":{d},\"nodes\":{}}}",
            out.bestmove.to_uci(),
            out.nodes
        ))
    })
}

/// # Safety
/// `fen_ptr..fen_ptr+fen_len` must be valid UTF-8.
#[no_mangle]
pub unsafe extern "C" fn xiangqix_wasm_explain_json(fen_ptr: *const u8, fen_len: usize) -> u64 {
    let fen = match read_utf8(fen_ptr, fen_len) {
        Ok(s) => s,
        Err(e) => return err_json(e),
    };
    let pos = match Position::from_fen(fen.trim()) {
        Ok(p) => p,
        Err(e) => return err_json(&e),
    };
    SESSION.with(|cell| {
        let s = cell.borrow();
        let rep = s.explain_position(&pos);
        pack_utf8(format!("{{\"ok\":true,\"report\":{}}}", rep.to_json()))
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
        Err(e) => return err_json(e),
    };
    let uci = match read_utf8(uci_ptr, uci_len) {
        Ok(s) => s,
        Err(e) => return err_json(e),
    };
    let pos = match Position::from_fen(fen.trim()) {
        Ok(p) => p,
        Err(e) => return err_json(&e),
    };
    let Some(mv) = Move::from_uci(uci.trim()) else {
        return err_json("invalid uci move");
    };
    SESSION.with(|cell| {
        let mut s = cell.borrow_mut();
        let limits = SearchLimits {
            depth: Some(if depth > 0 { depth.clamp(1, 16) } else { 6 }),
            ..SearchLimits::default()
        };
        match s.review_move(&pos, mv, &limits) {
            Ok(rev) => pack_utf8(format!("{{\"ok\":true,\"review\":{}}}", rev.to_json())),
            Err(e) => err_json(&e),
        }
    })
}
