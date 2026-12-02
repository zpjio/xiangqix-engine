//! Embeddable C-ABI / FFI interface for commercial desktop, mobile (iOS/Android), and SDK integration.
//!
//! Host applications (Swift, Kotlin/JNI, C++, C#, Flutter, Tauri) can instantiate and query
//! multiple independent `XiangqiEngineHandle` instances in-process without spawning child processes.

use std::ffi::{c_char, c_void, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::position::Position;
use crate::search::{SearchConfig, SearchEngine, SearchLimits, MAX_UCI_ELO, MIN_UCI_ELO};
use crate::types::Move;

pub const XQ_ABI_VERSION: u32 = 3;

pub const XQ_OK: i32 = 0;
pub const XQ_ERR_NULL_PTR: i32 = -1;
pub const XQ_ERR_INVALID_UTF8: i32 = -2;
pub const XQ_ERR_INVALID_FEN: i32 = -3;
pub const XQ_ERR_ILLEGAL_MOVE: i32 = -4;
pub const XQ_ERR_BUFFER_TOO_SMALL: i32 = -5;
pub const XQ_ERR_INVALID_OPTION: i32 = -6;
pub const XQ_ERR_PANIC: i32 = -99;

const ENGINE_VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();

#[inline]
fn ffi_guard<T, F: FnOnce() -> T>(fallback: T, f: F) -> T {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(fallback)
}

unsafe fn write_cstr_with_probe(
    text: &str,
    out_buf: *mut c_char,
    out_cap: usize,
    out_required: *mut usize,
) -> i32 {
    let bytes = text.as_bytes();
    let needed = bytes.len() + 1;
    if !out_required.is_null() {
        *out_required = needed;
    }
    if out_buf.is_null() || out_cap < needed {
        return XQ_ERR_BUFFER_TOO_SMALL;
    }
    std::ptr::copy_nonoverlapping(bytes.as_ptr() as *const c_char, out_buf, bytes.len());
    *out_buf.add(bytes.len()) = 0;
    XQ_OK
}

/// Returns the C-ABI contract version (`XQ_ABI_VERSION`).
#[no_mangle]
pub extern "C" fn xiangqix_engine_abi_version() -> u32 {
    XQ_ABI_VERSION
}

/// Returns a static null-terminated UTF-8 version string (e.g. `"5.1.0"`).
#[no_mangle]
pub extern "C" fn xiangqix_engine_version() -> *const c_char {
    ENGINE_VERSION_CSTR.as_ptr() as *const c_char
}

/// C-ABI search progress snapshot delivered to `XiangqiInfoCallback` on each iteration/MultiPV line.
#[repr(C)]
pub struct XiangqiSearchInfo {
    pub depth: u32,
    pub seldepth: u32,
    pub multipv: u32,
    pub score_cp: i32,
    /// `0` if not a forced mate; `> 0` mate in N moves for side to move; `< 0` being mated in N moves.
    pub mate_in: i32,
    pub wdl_win: u32,
    pub wdl_draw: u32,
    pub wdl_loss: u32,
    pub nodes: u64,
    pub nps: u64,
    pub hashfull: u32,
    pub time_ms: u64,
    /// Null-terminated space-separated UCI PV string (valid for the duration of the callback).
    pub pv_uci: *const c_char,
}

/// Optional C callback invoked as iterative deepening produces each `SearchLine`.
pub type XiangqiInfoCallback =
    Option<unsafe extern "C" fn(info: *const XiangqiSearchInfo, user_data: *mut c_void)>;

/// Opaque engine session handle managed across the C-ABI boundary.
pub struct XiangqiEngineHandle {
    engine: SearchEngine,
    pos: Position,
    stop_flag: Arc<AtomicBool>,
}

/// Creates a new in-process `XiangqiEngineHandle` with the given TT size (`hash_mb`) and thread count.
/// Must be freed with `xiangqix_engine_destroy`.
#[no_mangle]
pub extern "C" fn xiangqix_engine_create(
    hash_mb: usize,
    threads: usize,
) -> *mut XiangqiEngineHandle {
    ffi_guard(std::ptr::null_mut(), || {
        let config = SearchConfig {
            hash_mb: hash_mb.clamp(1, 4096),
            threads: threads.clamp(1, 64),
            ..SearchConfig::default()
        };
        let handle = Box::new(XiangqiEngineHandle {
            engine: SearchEngine::new(config),
            pos: Position::startpos(),
            stop_flag: Arc::new(AtomicBool::new(false)),
        });
        Box::into_raw(handle)
    })
}

/// Destroys a `XiangqiEngineHandle` previously created by `xiangqix_engine_create`.
///
/// # Safety
/// `handle` must be either null or a valid pointer returned by `xiangqix_engine_create`.
#[no_mangle]
pub unsafe extern "C" fn xiangqix_engine_destroy(handle: *mut XiangqiEngineHandle) {
    ffi_guard((), || {
        if !handle.is_null() {
            drop(Box::from_raw(handle));
        }
    });
}

/// Resets the engine position to `START_FEN` and clears the transposition table.
///
/// # Safety
/// `handle` must be a valid non-null pointer to `XiangqiEngineHandle`.
#[no_mangle]
pub unsafe extern "C" fn xiangqix_engine_new_game(handle: *mut XiangqiEngineHandle) -> i32 {
    ffi_guard(XQ_ERR_PANIC, || {
        let Some(h) = handle.as_mut() else {
            return XQ_ERR_NULL_PTR;
        };
        h.stop_flag.store(true, Ordering::SeqCst);
        h.pos = Position::startpos();
        h.engine.clear_hash();
        XQ_OK
    })
}

/// Sets the board state from a null-terminated UTF-8 FEN string (or `"startpos"`).
///
/// # Safety
/// `handle` and `fen_cstr` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn xiangqix_engine_set_position(
    handle: *mut XiangqiEngineHandle,
    fen_cstr: *const c_char,
) -> i32 {
    ffi_guard(XQ_ERR_PANIC, || {
        let Some(h) = handle.as_mut() else {
            return XQ_ERR_NULL_PTR;
        };
        if fen_cstr.is_null() {
            return XQ_ERR_NULL_PTR;
        }
        let Ok(fen) = CStr::from_ptr(fen_cstr).to_str() else {
            return XQ_ERR_INVALID_UTF8;
        };
        let trimmed = fen.trim();
        let next_pos = if trimmed.eq_ignore_ascii_case("startpos") {
            Position::startpos()
        } else {
            match Position::from_fen(trimmed) {
                Ok(p) => p,
                Err(_) => return XQ_ERR_INVALID_FEN,
            }
        };
        h.pos = next_pos;
        XQ_OK
    })
}

/// Applies a 4-character UCI move (e.g. `"h2e2"`) to the current board state.
///
/// # Safety
/// `handle` and `uci_move_cstr` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn xiangqix_engine_apply_move(
    handle: *mut XiangqiEngineHandle,
    uci_move_cstr: *const c_char,
) -> i32 {
    ffi_guard(XQ_ERR_PANIC, || {
        let Some(h) = handle.as_mut() else {
            return XQ_ERR_NULL_PTR;
        };
        if uci_move_cstr.is_null() {
            return XQ_ERR_NULL_PTR;
        }
        let Ok(mv_str) = CStr::from_ptr(uci_move_cstr).to_str() else {
            return XQ_ERR_INVALID_UTF8;
        };
        match h.pos.apply_uci_move(mv_str) {
            Ok(_) => XQ_OK,
            Err(_) => XQ_ERR_ILLEGAL_MOVE,
        }
    })
}

/// Signals an active search on `handle` to stop as soon as possible.
/// Can be safely called from another thread while `xiangqix_engine_search` is running.
///
/// # Safety
/// `handle` must be a valid pointer to `XiangqiEngineHandle`.
#[no_mangle]
pub unsafe extern "C" fn xiangqix_engine_stop(handle: *const XiangqiEngineHandle) -> i32 {
    ffi_guard(XQ_ERR_PANIC, || {
        let Some(h) = handle.as_ref() else {
            return XQ_ERR_NULL_PTR;
        };
        h.stop_flag.store(true, Ordering::SeqCst);
        XQ_OK
    })
}

/// Runs a search on the handle's current position and writes the 4-char UCI bestmove
/// (null-terminated, requiring `out_cap >= 7`) into `out_bestmove` and centipawn score into `out_score_cp`.
///
/// # Safety
/// `handle` and `out_bestmove` must be valid non-null pointers; `out_bestmove` must point
/// to a writable buffer of at least `out_cap` bytes.
#[no_mangle]
pub unsafe extern "C" fn xiangqix_engine_search(
    handle: *mut XiangqiEngineHandle,
    depth: u32,
    movetime_ms: u64,
    out_bestmove: *mut c_char,
    out_cap: usize,
    out_score_cp: *mut i32,
) -> i32 {
    xiangqix_engine_search_streaming(
        handle,
        depth,
        movetime_ms,
        None,
        std::ptr::null_mut(),
        out_bestmove,
        out_cap,
        out_score_cp,
    )
}

/// Runs a search with real-time streaming progress notifications via `on_info`.
///
/// # Safety
/// `handle` and `out_bestmove` must be valid non-null pointers; if `on_info` is provided,
/// it must be safe to call on the search thread with `user_data`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn xiangqix_engine_search_streaming(
    handle: *mut XiangqiEngineHandle,
    depth: u32,
    movetime_ms: u64,
    on_info: XiangqiInfoCallback,
    user_data: *mut c_void,
    out_bestmove: *mut c_char,
    out_cap: usize,
    out_score_cp: *mut i32,
) -> i32 {
    ffi_guard(XQ_ERR_PANIC, || {
        let Some(h) = handle.as_mut() else {
            return XQ_ERR_NULL_PTR;
        };
        if out_bestmove.is_null() {
            return XQ_ERR_NULL_PTR;
        }
        if out_cap < 7 {
            return XQ_ERR_BUFFER_TOO_SMALL;
        }

        h.stop_flag.store(false, Ordering::SeqCst);
        let limits = SearchLimits {
            depth: (depth > 0).then_some(depth),
            movetime_ms: (movetime_ms > 0).then_some(movetime_ms),
            ..SearchLimits::default()
        };
        let stop_clone = Arc::clone(&h.stop_flag);
        let outcome = h.engine.search(&h.pos, &limits, &stop_clone, |line| {
            if let Some(cb) = on_info {
                let pv_str = line
                    .pv
                    .iter()
                    .map(|m| m.to_uci())
                    .collect::<Vec<_>>()
                    .join(" ");
                let c_pv = CString::new(pv_str).unwrap_or_default();
                let info = XiangqiSearchInfo {
                    depth: line.depth,
                    seldepth: line.seldepth,
                    multipv: line.multipv,
                    score_cp: line.score_cp,
                    mate_in: line.mate_in.unwrap_or(0),
                    wdl_win: line.wdl.0,
                    wdl_draw: line.wdl.1,
                    wdl_loss: line.wdl.2,
                    nodes: line.nodes,
                    nps: line.nps,
                    hashfull: line.hashfull,
                    time_ms: line.time_ms,
                    pv_uci: c_pv.as_ptr(),
                };
                cb(&info, user_data);
            }
        });
        let bm_str = outcome.bestmove.to_uci();
        let bytes = bm_str.as_bytes();
        if bytes.len() + 1 > out_cap {
            return XQ_ERR_BUFFER_TOO_SMALL;
        }

        std::ptr::copy_nonoverlapping(bytes.as_ptr() as *const c_char, out_bestmove, bytes.len());
        *out_bestmove.add(bytes.len()) = 0;

        if !out_score_cp.is_null() {
            *out_score_cp = outcome.lines.first().map(|l| l.score_cp).unwrap_or(0);
        }
        XQ_OK
    })
}

/// Converts a 4-char UCI move (e.g. `"h2e2"`) on `handle`'s current position into a null-terminated
/// UTF-8 Chinese notation string (e.g. `"炮二平五"`).
///
/// # Safety
/// `handle`, `uci_move_cstr`, and `out_chinese` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn xiangqix_engine_move_to_chinese(
    handle: *const XiangqiEngineHandle,
    uci_move_cstr: *const c_char,
    out_chinese: *mut c_char,
    out_cap: usize,
) -> i32 {
    ffi_guard(XQ_ERR_PANIC, || {
        let Some(h) = handle.as_ref() else {
            return XQ_ERR_NULL_PTR;
        };
        if uci_move_cstr.is_null() || out_chinese.is_null() {
            return XQ_ERR_NULL_PTR;
        }
        let Ok(uci_str) = CStr::from_ptr(uci_move_cstr).to_str() else {
            return XQ_ERR_INVALID_UTF8;
        };
        let Some(mv) = Move::from_uci(uci_str) else {
            return XQ_ERR_ILLEGAL_MOVE;
        };
        let mut work = h.pos.clone();
        let mut legal = crate::movegen::MoveList::new();
        crate::movegen::generate_legal(&mut work, &mut legal);
        let Some(&legal_mv) = legal.as_slice().iter().find(|m| m.same_coords(mv)) else {
            return XQ_ERR_ILLEGAL_MOVE;
        };
        let Ok(cn) = h.pos.move_to_chinese(legal_mv) else {
            return XQ_ERR_ILLEGAL_MOVE;
        };
        let bytes = cn.as_bytes();
        if bytes.len() + 1 > out_cap {
            return XQ_ERR_BUFFER_TOO_SMALL;
        }
        std::ptr::copy_nonoverlapping(bytes.as_ptr() as *const c_char, out_chinese, bytes.len());
        *out_chinese.add(bytes.len()) = 0;
        XQ_OK
    })
}

/// Parses a 4-char Chinese notation move (e.g. `"炮二平五"`) on `handle`'s current position
/// and writes its 4-char UCI coordinate string (e.g. `"h2e2"`) into `out_uci`.
///
/// # Safety
/// `handle`, `chinese_cstr`, and `out_uci` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn xiangqix_engine_chinese_to_move(
    handle: *mut XiangqiEngineHandle,
    chinese_cstr: *const c_char,
    out_uci: *mut c_char,
    out_cap: usize,
) -> i32 {
    ffi_guard(XQ_ERR_PANIC, || {
        let Some(h) = handle.as_mut() else {
            return XQ_ERR_NULL_PTR;
        };
        if chinese_cstr.is_null() || out_uci.is_null() {
            return XQ_ERR_NULL_PTR;
        }
        let Ok(cn_str) = CStr::from_ptr(chinese_cstr).to_str() else {
            return XQ_ERR_INVALID_UTF8;
        };
        let Ok(mv) = h.pos.parse_chinese_move(cn_str) else {
            return XQ_ERR_ILLEGAL_MOVE;
        };
        let uci_str = mv.to_uci();
        let bytes = uci_str.as_bytes();
        if bytes.len() + 1 > out_cap {
            return XQ_ERR_BUFFER_TOO_SMALL;
        }
        std::ptr::copy_nonoverlapping(bytes.as_ptr() as *const c_char, out_uci, bytes.len());
        *out_uci.add(bytes.len()) = 0;
        XQ_OK
    })
}

/// Returns the static evaluation (in centipawns from side-to-move's perspective) of `handle`'s current position.
///
/// # Safety
/// `handle` must be a valid non-null pointer to `XiangqiEngineHandle`.
#[no_mangle]
pub unsafe extern "C" fn xiangqix_engine_eval(handle: *const XiangqiEngineHandle) -> i32 {
    ffi_guard(0, || {
        let Some(h) = handle.as_ref() else {
            return 0;
        };
        h.engine.evaluate_position(&h.pos)
    })
}

/// Configures an engine option by name and value (`"Hash"`, `"Threads"`, `"MultiPV"`,
/// `"Skill Level"`, `"Move Overhead"`, `"Use NNUE"`, `"EvalFile"`, `"OwnBook"`,
/// `"BookFile"`, `"BookVariety"`, `"Contempt"`, `"UCI_ShowWDL"`, `"Clear Hash"`).
///
/// # Safety
/// `handle`, `name_cstr`, and `value_cstr` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn xiangqix_engine_set_option(
    handle: *mut XiangqiEngineHandle,
    name_cstr: *const c_char,
    value_cstr: *const c_char,
) -> i32 {
    ffi_guard(XQ_ERR_PANIC, || {
        let Some(h) = handle.as_mut() else {
            return XQ_ERR_NULL_PTR;
        };
        if name_cstr.is_null() || value_cstr.is_null() {
            return XQ_ERR_NULL_PTR;
        }
        let (Ok(name_raw), Ok(val_raw)) = (
            CStr::from_ptr(name_cstr).to_str(),
            CStr::from_ptr(value_cstr).to_str(),
        ) else {
            return XQ_ERR_INVALID_UTF8;
        };
        let name = name_raw.trim().to_ascii_lowercase();
        let val = val_raw.trim();

        match name.as_str() {
            "hash" | "hashsize" => match val.parse::<usize>() {
                Ok(mb) => h.engine.set_hash_mb(mb),
                Err(_) => return XQ_ERR_INVALID_OPTION,
            },
            "threads" => match val.parse::<usize>() {
                Ok(t) => h.engine.config.threads = t.clamp(1, 64),
                Err(_) => return XQ_ERR_INVALID_OPTION,
            },
            "multipv" => match val.parse::<u32>() {
                Ok(n) => h.engine.config.multipv = n.clamp(1, 10),
                Err(_) => return XQ_ERR_INVALID_OPTION,
            },
            "skill level" => match val.parse::<u8>() {
                Ok(s) => h.engine.config.skill_level = s.min(20),
                Err(_) => return XQ_ERR_INVALID_OPTION,
            },
            "uci_limitstrength" | "limitstrength" => match val.to_ascii_lowercase().parse::<bool>()
            {
                Ok(flag) => h.engine.config.limit_strength = flag,
                Err(_) => return XQ_ERR_INVALID_OPTION,
            },
            "uci_elo" | "elo" => match val.parse::<u16>() {
                Ok(elo) => h.engine.config.uci_elo = elo.clamp(MIN_UCI_ELO, MAX_UCI_ELO),
                Err(_) => return XQ_ERR_INVALID_OPTION,
            },
            "move overhead" => match val.parse::<u64>() {
                Ok(ms) => h.engine.config.move_overhead_ms = ms.min(2000),
                Err(_) => return XQ_ERR_INVALID_OPTION,
            },
            "use nnue" | "usennue" => match val.to_ascii_lowercase().parse::<bool>() {
                Ok(flag) => h.engine.config.use_nnue = flag,
                Err(_) => return XQ_ERR_INVALID_OPTION,
            },
            "evalfile" => {
                if h.engine.load_nnue_file(val).is_err() {
                    return XQ_ERR_INVALID_OPTION;
                }
            }
            "ownbook" | "usebook" => match val.to_ascii_lowercase().parse::<bool>() {
                Ok(flag) => h.engine.config.own_book = flag,
                Err(_) => return XQ_ERR_INVALID_OPTION,
            },
            "bookfile" | "bookfiles" => {
                if h.engine.load_book_file(val).is_err() {
                    return XQ_ERR_INVALID_OPTION;
                }
            }
            "bookvariety" | "book variety" => match val.parse::<u8>() {
                Ok(v) => h.engine.config.book_variety = v.min(100),
                Err(_) => return XQ_ERR_INVALID_OPTION,
            },
            "contempt" => match val.parse::<i32>() {
                Ok(c) => h.engine.config.contempt = c.clamp(-100, 100),
                Err(_) => return XQ_ERR_INVALID_OPTION,
            },
            "uci_showwdl" => match val.to_ascii_lowercase().parse::<bool>() {
                Ok(flag) => h.engine.config.show_wdl = flag,
                Err(_) => return XQ_ERR_INVALID_OPTION,
            },
            "clear hash" | "clearhash" => h.engine.clear_hash(),
            _ => return XQ_ERR_INVALID_OPTION,
        }
        XQ_OK
    })
}

/// Writes the current position's FEN string (null-terminated) into `out_fen`.
///
/// # Safety
/// `handle` and `out_fen` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn xiangqix_engine_get_fen(
    handle: *const XiangqiEngineHandle,
    out_fen: *mut c_char,
    out_cap: usize,
) -> i32 {
    ffi_guard(XQ_ERR_PANIC, || {
        let Some(h) = handle.as_ref() else {
            return XQ_ERR_NULL_PTR;
        };
        if out_fen.is_null() {
            return XQ_ERR_NULL_PTR;
        }
        let fen = h.pos.to_fen();
        let bytes = fen.as_bytes();
        if bytes.len() + 1 > out_cap {
            return XQ_ERR_BUFFER_TOO_SMALL;
        }
        std::ptr::copy_nonoverlapping(bytes.as_ptr() as *const c_char, out_fen, bytes.len());
        *out_fen.add(bytes.len()) = 0;
        XQ_OK
    })
}

/// Configures human-calibrated sparring strength (`UCI_LimitStrength` + `UCI_Elo`).
///
/// # Safety
/// `handle` must be a valid non-null pointer to `XiangqiEngineHandle`.
#[no_mangle]
pub unsafe extern "C" fn xiangqix_engine_set_limit_strength(
    handle: *mut XiangqiEngineHandle,
    enabled: i32,
    elo: u16,
) -> i32 {
    ffi_guard(XQ_ERR_PANIC, || {
        let Some(h) = handle.as_mut() else {
            return XQ_ERR_NULL_PTR;
        };
        h.engine.config.limit_strength = enabled != 0;
        h.engine.config.uci_elo = elo.clamp(MIN_UCI_ELO, MAX_UCI_ELO);
        XQ_OK
    })
}

/// Loads `.xqnn` NNUE weights directly from an in-memory byte buffer (ideal for mobile App Bundles).
///
/// # Safety
/// `handle` must be a valid non-null pointer; `data` must point to `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn xiangqix_engine_load_nnue_bytes(
    handle: *mut XiangqiEngineHandle,
    data: *const u8,
    len: usize,
) -> i32 {
    ffi_guard(XQ_ERR_PANIC, || {
        let Some(h) = handle.as_mut() else {
            return XQ_ERR_NULL_PTR;
        };
        if data.is_null() || len == 0 {
            return XQ_ERR_NULL_PTR;
        }
        let slice = std::slice::from_raw_parts(data, len);
        match h.engine.load_nnue_bytes(slice) {
            Ok(()) => XQ_OK,
            Err(_) => XQ_ERR_INVALID_OPTION,
        }
    })
}

/// Loads a `.xqbook` v1 binary opening book directly from an in-memory byte buffer.
///
/// # Safety
/// `handle` must be a valid non-null pointer; `data` must point to `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn xiangqix_engine_load_book_bytes(
    handle: *mut XiangqiEngineHandle,
    data: *const u8,
    len: usize,
) -> i32 {
    ffi_guard(XQ_ERR_PANIC, || {
        let Some(h) = handle.as_mut() else {
            return XQ_ERR_NULL_PTR;
        };
        if data.is_null() || len == 0 {
            return XQ_ERR_NULL_PTR;
        }
        let slice = std::slice::from_raw_parts(data, len);
        let owned: Arc<[u8]> = Arc::from(slice);
        match h.engine.load_book_bytes(owned) {
            Ok(()) => XQ_OK,
            Err(_) => XQ_ERR_INVALID_OPTION,
        }
    })
}

/// Loads an encrypted `.xqpack` v1 asset (NNUE, Book, or Tablebase) directly into memory
/// using the provided 32-byte ChaCha20-Poly1305 key (never touches disk).
///
/// # Safety
/// `handle` must be valid; `data` must point to `len` bytes; `key_32` must point to 32 bytes.
#[no_mangle]
pub unsafe extern "C" fn xiangqix_engine_load_pack_bytes(
    handle: *mut XiangqiEngineHandle,
    data: *const u8,
    len: usize,
    key_32: *const u8,
) -> i32 {
    ffi_guard(XQ_ERR_PANIC, || {
        let Some(h) = handle.as_mut() else {
            return XQ_ERR_NULL_PTR;
        };
        if data.is_null() || len == 0 || key_32.is_null() {
            return XQ_ERR_NULL_PTR;
        }
        let slice = std::slice::from_raw_parts(data, len);
        let key_slice = std::slice::from_raw_parts(key_32, 32);
        let key: [u8; 32] = key_slice.try_into().unwrap();
        match h.engine.load_xqpack_bytes(slice, &key) {
            Ok(_) => XQ_OK,
            Err(_) => XQ_ERR_INVALID_OPTION,
        }
    })
}

/// Configures the endgame tablebase (`.xqtb`) file or directory path.
///
/// # Safety
/// `handle` and `path_cstr` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn xiangqix_engine_set_tablebase_path(
    handle: *mut XiangqiEngineHandle,
    path_cstr: *const c_char,
) -> i32 {
    ffi_guard(XQ_ERR_PANIC, || {
        let Some(h) = handle.as_mut() else {
            return XQ_ERR_NULL_PTR;
        };
        if path_cstr.is_null() {
            return XQ_ERR_NULL_PTR;
        }
        let Ok(path_str) = CStr::from_ptr(path_cstr).to_str() else {
            return XQ_ERR_INVALID_UTF8;
        };
        match h.engine.load_tablebase_path(path_str) {
            Ok(()) => XQ_OK,
            Err(_) => XQ_ERR_INVALID_OPTION,
        }
    })
}

/// Writes a structured JSON tactical & positional diagnosis (`PositionReport`) for the current position.
///
/// Pass `out_buf == NULL` (with `out_required != NULL`) to query the required buffer size including NUL.
///
/// # Safety
/// `handle` must be valid; `out_buf` (if non-null) must hold `out_cap` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn xiangqix_engine_explain_position_json(
    handle: *const XiangqiEngineHandle,
    out_buf: *mut c_char,
    out_cap: usize,
    out_required: *mut usize,
) -> i32 {
    ffi_guard(XQ_ERR_PANIC, || {
        let Some(h) = handle.as_ref() else {
            return XQ_ERR_NULL_PTR;
        };
        let report = h.engine.analyze_position_report(&h.pos);
        let json = report.to_json();
        write_cstr_with_probe(&json, out_buf, out_cap, out_required)
    })
}

/// Compares `played_uci_cstr` against the engine's best move at the current position and writes a
/// structured JSON `MoveReview` payload into `out_buf`.
///
/// Pass `out_buf == NULL` (with `out_required != NULL`) to query the required buffer size including NUL.
///
/// # Safety
/// `handle` and `played_uci_cstr` must be valid; `out_buf` (if non-null) must hold `out_cap` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn xiangqix_engine_review_move_json(
    handle: *mut XiangqiEngineHandle,
    played_uci_cstr: *const c_char,
    depth: u32,
    movetime_ms: u64,
    out_buf: *mut c_char,
    out_cap: usize,
    out_required: *mut usize,
) -> i32 {
    ffi_guard(XQ_ERR_PANIC, || {
        let Some(h) = handle.as_mut() else {
            return XQ_ERR_NULL_PTR;
        };
        if played_uci_cstr.is_null() {
            return XQ_ERR_NULL_PTR;
        }
        let Ok(uci_str) = CStr::from_ptr(played_uci_cstr).to_str() else {
            return XQ_ERR_INVALID_UTF8;
        };
        let Some(mv) = Move::from_uci(uci_str.trim()) else {
            return XQ_ERR_ILLEGAL_MOVE;
        };
        let limits = SearchLimits {
            depth: if depth > 0 {
                Some(depth.clamp(1, 20))
            } else {
                None
            },
            movetime_ms: if movetime_ms > 0 {
                Some(movetime_ms)
            } else {
                None
            },
            ..SearchLimits::default()
        };
        match h.engine.review_move(&h.pos, mv, &limits) {
            Ok(review) => {
                let json = review.to_json();
                write_cstr_with_probe(&json, out_buf, out_cap, out_required)
            }
            Err(_) => XQ_ERR_ILLEGAL_MOVE,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    #[test]
    fn ffi_create_search_eval_destroy_lifecycle() {
        unsafe {
            let handle = xiangqix_engine_create(16, 1);
            assert!(!handle.is_null());

            let start = CString::new("startpos").unwrap();
            assert_eq!(xiangqix_engine_set_position(handle, start.as_ptr()), XQ_OK);

            let mv = CString::new("h2e2").unwrap();
            assert_eq!(xiangqix_engine_apply_move(handle, mv.as_ptr()), XQ_OK);

            let bad_mv = CString::new("h2e9").unwrap();
            assert_eq!(
                xiangqix_engine_apply_move(handle, bad_mv.as_ptr()),
                XQ_ERR_ILLEGAL_MOVE
            );

            let mut buf = [0 as c_char; 16];
            let mut score_cp = 0i32;
            let mut callback_count = 0u32;

            unsafe extern "C" fn on_info_cb(
                info: *const XiangqiSearchInfo,
                user_data: *mut c_void,
            ) {
                let counter = &mut *(user_data as *mut u32);
                *counter += 1;
                let info_ref = &*info;
                assert_eq!(
                    info_ref.wdl_win + info_ref.wdl_draw + info_ref.wdl_loss,
                    1000
                );
                assert!(!info_ref.pv_uci.is_null());
            }

            let rc = xiangqix_engine_search_streaming(
                handle,
                3,
                0,
                Some(on_info_cb),
                (&mut callback_count as *mut u32).cast::<c_void>(),
                buf.as_mut_ptr(),
                buf.len(),
                &mut score_cp,
            );
            assert_eq!(rc, XQ_OK);
            assert!(callback_count >= 3);

            let bm = CStr::from_ptr(buf.as_ptr()).to_str().unwrap();
            assert_eq!(bm.len(), 4);

            // Test Chinese notation FFI conversion on startpos
            assert_eq!(xiangqix_engine_new_game(handle), XQ_OK);
            let mut cn_buf = [0 as c_char; 32];
            assert_eq!(
                xiangqix_engine_move_to_chinese(
                    handle,
                    mv.as_ptr(),
                    cn_buf.as_mut_ptr(),
                    cn_buf.len()
                ),
                XQ_OK
            );
            let cn_str = CStr::from_ptr(cn_buf.as_ptr()).to_str().unwrap();
            assert_eq!(cn_str, "炮二平五");

            let mut uci_buf = [0 as c_char; 16];
            assert_eq!(
                xiangqix_engine_chinese_to_move(
                    handle,
                    cn_buf.as_ptr(),
                    uci_buf.as_mut_ptr(),
                    uci_buf.len()
                ),
                XQ_OK
            );
            let uci_back = CStr::from_ptr(uci_buf.as_ptr()).to_str().unwrap();
            assert_eq!(uci_back, "h2e2");

            // Illegal move formatting must return XQ_ERR_ILLEGAL_MOVE
            assert_eq!(
                xiangqix_engine_move_to_chinese(
                    handle,
                    bad_mv.as_ptr(),
                    cn_buf.as_mut_ptr(),
                    cn_buf.len()
                ),
                XQ_ERR_ILLEGAL_MOVE
            );

            let opt_name = CString::new("UCI_ShowWDL").unwrap();
            let opt_val = CString::new("true").unwrap();
            assert_eq!(
                xiangqix_engine_set_option(handle, opt_name.as_ptr(), opt_val.as_ptr()),
                XQ_OK
            );

            let _eval_cp = xiangqix_engine_eval(handle);
            xiangqix_engine_destroy(handle);
        }
    }

    #[test]
    fn ffi_concurrent_multi_handle_search_and_eval_safety() {
        let fens = [
            "startpos",
            "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C2C4/9/RNBAKABNR b - - 1 1",
            "r1bakab1r/9/1cn2nc2/p1p1p1p1p/9/2P6/P3P1P1P/1C2C1N2/9/RNBAKABR1 w - - 2 3",
            "3ak4/4a4/9/4R4/9/9/9/9/4p4/3K5 w - - 0 1",
        ];

        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(fens.len());
            for &fen in &fens {
                handles.push(scope.spawn(move || unsafe {
                    let handle = xiangqix_engine_create(16, 2);
                    assert!(!handle.is_null());

                    let pos_cstr = CString::new(fen).unwrap();
                    assert_eq!(
                        xiangqix_engine_set_position(handle, pos_cstr.as_ptr()),
                        XQ_OK
                    );

                    let _eval = xiangqix_engine_eval(handle);

                    let mut buf = [0 as c_char; 16];
                    let mut score_cp = 0i32;
                    let rc = xiangqix_engine_search(
                        handle,
                        3,
                        0,
                        buf.as_mut_ptr(),
                        buf.len(),
                        &mut score_cp,
                    );
                    assert_eq!(rc, XQ_OK);
                    let bm = CStr::from_ptr(buf.as_ptr()).to_str().unwrap();
                    assert_eq!(bm.len(), 4, "invalid FFI bestmove '{bm}' for {fen}");

                    xiangqix_engine_destroy(handle);
                }));
            }
            for h in handles {
                h.join().expect("FFI worker thread panicked");
            }
        });
    }

    #[test]
    fn ffi_abi_v2_explain_review_book_and_panic_guard() {
        assert_eq!(xiangqix_engine_abi_version(), XQ_ABI_VERSION);
        unsafe {
            let ver = CStr::from_ptr(xiangqix_engine_version()).to_str().unwrap();
            assert_eq!(ver, env!("CARGO_PKG_VERSION"));

            let handle = xiangqix_engine_create(8, 1);
            assert!(!handle.is_null());

            // LimitStrength + Elo
            assert_eq!(xiangqix_engine_set_limit_strength(handle, 1, 1350), XQ_OK);

            // Load .xqbook bytes directly from memory
            let book_bytes = crate::book::OpeningBook::init_builtin().to_binary_bytes();
            assert_eq!(
                xiangqix_engine_load_book_bytes(handle, book_bytes.as_ptr(), book_bytes.len()),
                XQ_OK
            );
            // Invalid book bytes rejected cleanly
            let bad_book = [0u8; 16];
            assert_eq!(
                xiangqix_engine_load_book_bytes(handle, bad_book.as_ptr(), bad_book.len()),
                XQ_ERR_INVALID_OPTION
            );

            // Explain position JSON probe + fill
            let fen = CString::new("4k4/9/9/9/4r4/9/4R4/9/9/3K5 w - - 0 1").unwrap();
            assert_eq!(xiangqix_engine_set_position(handle, fen.as_ptr()), XQ_OK);
            let mut req_len = 0usize;
            assert_eq!(
                xiangqix_engine_explain_position_json(
                    handle,
                    std::ptr::null_mut(),
                    0,
                    &mut req_len
                ),
                XQ_ERR_BUFFER_TOO_SMALL
            );
            assert!(req_len > 32);
            let mut json_buf = vec![0 as c_char; req_len];
            assert_eq!(
                xiangqix_engine_explain_position_json(
                    handle,
                    json_buf.as_mut_ptr(),
                    json_buf.len(),
                    &mut req_len
                ),
                XQ_OK
            );
            let explain_str = CStr::from_ptr(json_buf.as_ptr()).to_str().unwrap();
            assert!(explain_str.contains("\"motifs\":["));

            // Review move JSON
            assert_eq!(xiangqix_engine_set_limit_strength(handle, 0, 2800), XQ_OK);
            let played = CString::new("e3a3").unwrap();
            let mut rev_len = 0usize;
            assert_eq!(
                xiangqix_engine_review_move_json(
                    handle,
                    played.as_ptr(),
                    3,
                    0,
                    std::ptr::null_mut(),
                    0,
                    &mut rev_len
                ),
                XQ_ERR_BUFFER_TOO_SMALL
            );
            let mut rev_buf = vec![0 as c_char; rev_len];
            assert_eq!(
                xiangqix_engine_review_move_json(
                    handle,
                    played.as_ptr(),
                    3,
                    0,
                    rev_buf.as_mut_ptr(),
                    rev_buf.len(),
                    &mut rev_len
                ),
                XQ_OK
            );
            let rev_str = CStr::from_ptr(rev_buf.as_ptr()).to_str().unwrap();
            assert!(rev_str.contains("\"bestUci\":\"e3e5\""));

            xiangqix_engine_destroy(handle);
        }

        // Verify panic guard catches unwinds cleanly
        let guarded = ffi_guard(XQ_ERR_PANIC, || -> i32 {
            panic!("simulated FFI internal panic");
        });
        assert_eq!(guarded, XQ_ERR_PANIC);
    }
}
