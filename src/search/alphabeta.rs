//! Iterative-deepening PVS + Lazy SMP + Aspiration + QSearch(TT+SEE) + NMP/Verif + RFP + Razoring + IIR + LMP + Futility + SEE Pruning + LMR.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

use crate::bitboard::Bitboard;
use crate::book::{OpeningBook, DEFAULT_BOOK};
use crate::eval::{FinnyTable, HceEvaluator, NnueAccumulator, NnueWeights};
use crate::movegen::{
    generate_legal, generate_pseudo_legal, generate_pseudo_legal_evasions, MoveList, MAX_MOVES,
};
use crate::position::{Position, RepetitionKind};
use crate::search::human::{pick_human_line, HumanProfile, DEFAULT_UCI_ELO};
use crate::search::ordering::{
    pick_next, score_captures, score_moves, ContPlies, MovePicker, SearchHeuristics,
};
use crate::search::params::SearchParams;
use crate::search::see::{piece_see_value, see_ge};
use crate::search::time::{SearchLimits, TimeManager};
use crate::tt::{Bound, TranspositionTable, EVAL_NONE_I32};
use crate::types::{
    Color, Move, Piece, PieceKind, Square, INF_SCORE, MATE_SCORE, MATE_THRESHOLD, MAX_PLY,
    PERPETUAL_PENALTY,
};

#[derive(Clone, Debug)]
pub struct SearchLine {
    pub multipv: u32,
    pub depth: u32,
    pub seldepth: u32,
    pub score_cp: i32,
    pub mate_in: Option<i32>,
    /// Win / Draw / Loss probabilities in per-mille (`0..=1000`, summing to `1000`).
    pub wdl: (u32, u32, u32),
    pub nodes: u64,
    pub nps: u64,
    pub hashfull: u32,
    pub time_ms: u64,
    pub pv: Vec<Move>,
}

/// Phase-calibrated Xiangqi Win / Draw / Loss probability model (`0..=1000` per-mille).
pub fn compute_wdl(score_cp: i32, mate_in: Option<i32>, phase: i32) -> (u32, u32, u32) {
    if let Some(m) = mate_in {
        return if m >= 0 { (1000, 0, 0) } else { (0, 0, 1000) };
    }
    if score_cp >= MATE_THRESHOLD {
        return (1000, 0, 0);
    }
    if score_cp <= -MATE_THRESHOLD {
        return (0, 0, 1000);
    }
    let s = score_cp as f64;
    let p = phase.clamp(0, 32) as f64;
    // Draw margin widens in low-phase endgames
    let a = 110.0 + (32.0 - p) * 2.5;
    let b = 140.0;
    let win_f = 1.0 / (1.0 + (-(s - a) / b).exp());
    let loss_f = 1.0 / (1.0 + ((s + a) / b).exp());
    let w = (win_f * 1000.0).round().clamp(0.0, 1000.0) as u32;
    let l = (loss_f * 1000.0).round().clamp(0.0, (1000 - w) as f64) as u32;
    let d = 1000 - w - l;
    (w, d, l)
}

#[derive(Clone, Debug)]
pub struct SearchOutcome {
    pub bestmove: Move,
    pub ponder: Option<Move>,
    pub lines: Vec<SearchLine>,
    pub nodes: u64,
}

#[derive(Clone, Debug)]
pub struct SearchConfig {
    pub hash_mb: usize,
    pub threads: usize,
    pub multipv: u32,
    pub skill_level: u8,
    pub limit_strength: bool,
    pub uci_elo: u16,
    pub human_seed: u64,
    pub move_overhead_ms: u64,
    pub use_nnue: bool,
    pub own_book: bool,
    pub book_variety: u8,
    pub contempt: i32,
    pub show_wdl: bool,
    pub params: SearchParams,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            hash_mb: 64,
            threads: 1,
            multipv: 1,
            skill_level: 20,
            limit_strength: false,
            uci_elo: DEFAULT_UCI_ELO,
            human_seed: 0,
            move_overhead_ms: 30,
            use_nnue: true,
            own_book: false,
            book_variety: 50,
            contempt: 0,
            show_wdl: false,
            params: SearchParams::default(),
        }
    }
}

struct PvTable {
    moves: Box<[[Move; MAX_PLY]; MAX_PLY]>,
    lens: [usize; MAX_PLY],
}

impl PvTable {
    fn new() -> Self {
        Self {
            moves: Box::new([[Move::NONE; MAX_PLY]; MAX_PLY]),
            lens: [0; MAX_PLY],
        }
    }

    #[inline]
    fn clear_ply(&mut self, ply: usize) {
        if ply < MAX_PLY {
            self.lens[ply] = 0;
        }
    }

    #[inline]
    fn update(&mut self, ply: usize, mv: Move) {
        if ply >= MAX_PLY {
            return;
        }
        self.moves[ply][0] = mv;
        let child_len = if ply + 1 < MAX_PLY {
            self.lens[ply + 1].min(MAX_PLY - 1)
        } else {
            0
        };
        for i in 0..child_len {
            self.moves[ply][i + 1] = self.moves[ply + 1][i];
        }
        self.lens[ply] = child_len + 1;
    }

    fn root_pv(&self) -> Vec<Move> {
        let len = self.lens[0].min(MAX_PLY);
        self.moves[0][..len].to_vec()
    }
}

struct WorkerState {
    heuristics: SearchHeuristics,
    acc_stack: Vec<LazyAccEntry>,
    finny: Box<FinnyTable>,
    small_acc_stack: Vec<LazyAccEntry>,
    small_finny: Box<FinnyTable>,
    last_nnue_ptr: usize,
}

impl WorkerState {
    fn new() -> Self {
        Self {
            heuristics: SearchHeuristics::new(),
            acc_stack: vec![LazyAccEntry::empty(); MAX_PLY + 2],
            finny: Box::new(FinnyTable::new()),
            small_acc_stack: vec![LazyAccEntry::empty(); MAX_PLY + 2],
            small_finny: Box::new(FinnyTable::new()),
            last_nnue_ptr: 0,
        }
    }
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
struct HelperJob {
    pos: Position,
    root_moves: MoveList,
    tt: Arc<TranspositionTable>,
    active_nnue: Option<Arc<NnueWeights>>,
    lmr: Arc<[[i32; 64]; 64]>,
    params: SearchParams,
    contempt: i32,
    tm: Arc<TimeManager>,
    stop_flag: Arc<AtomicBool>,
    helper_stop: Arc<AtomicBool>,
    shared_nodes: Arc<AtomicU64>,
}

struct PoolInner {
    shutdown: bool,
    job_id: u64,
    clear_epoch: u64,
    finny_epoch: u64,
    active_helpers: usize,
    pending: usize,
    job: Option<Arc<HelperJob>>,
    results: Vec<HelperResult>,
}

struct WorkerPool {
    shared: Arc<(Mutex<PoolInner>, Condvar, Condvar)>,
    handles: Vec<thread::JoinHandle<()>>,
}

impl WorkerPool {
    fn new() -> Self {
        Self {
            shared: Arc::new((
                Mutex::new(PoolInner {
                    shutdown: false,
                    job_id: 0,
                    clear_epoch: 0,
                    finny_epoch: 0,
                    active_helpers: 0,
                    pending: 0,
                    job: None,
                    results: Vec::new(),
                }),
                Condvar::new(),
                Condvar::new(),
            )),
            handles: Vec::new(),
        }
    }

    fn ensure_workers(&mut self, needed_helpers: usize) {
        #[cfg(target_arch = "wasm32")]
        {
            let _ = needed_helpers;
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if self.handles.len() >= needed_helpers {
                return;
            }
            let (init_job_id, init_clear, init_finny) = {
                let guard = self.shared.0.lock().expect("pool lock");
                (guard.job_id, guard.clear_epoch, guard.finny_epoch)
            };
            while self.handles.len() < needed_helpers {
                let tid = self.handles.len() + 1;
                let shared = Arc::clone(&self.shared);
                let handle = thread::spawn(move || {
                    lower_current_thread_priority();
                    let mut state = WorkerState::new();
                    let mut last_job_id = init_job_id;
                    let mut last_clear_epoch = init_clear;
                    let mut last_finny_epoch = init_finny;
                    loop {
                        let (job, cur_clear, cur_finny) = {
                            let (lock, job_cv, _) = &*shared;
                            let mut guard = lock.lock().expect("pool lock");
                            loop {
                                if guard.shutdown {
                                    return;
                                }
                                if guard.job_id != last_job_id {
                                    last_job_id = guard.job_id;
                                    if tid <= guard.active_helpers {
                                        if let Some(ref job) = guard.job {
                                            break (
                                                Arc::clone(job),
                                                guard.clear_epoch,
                                                guard.finny_epoch,
                                            );
                                        }
                                    }
                                }
                                guard = job_cv.wait(guard).expect("pool wait");
                            }
                        };

                        struct PendingGuard {
                            shared: Arc<(Mutex<PoolInner>, Condvar, Condvar)>,
                            res: Option<HelperResult>,
                        }
                        impl Drop for PendingGuard {
                            fn drop(&mut self) {
                                let (lock, _, done_cv) = &*self.shared;
                                let mut guard = lock.lock().expect("pool lock");
                                if let Some(r) = self.res.take() {
                                    guard.results.push(r);
                                }
                                guard.pending = guard.pending.saturating_sub(1);
                                if guard.pending == 0 {
                                    done_cv.notify_one();
                                }
                            }
                        }

                        let mut done_guard = PendingGuard {
                            shared: Arc::clone(&shared),
                            res: None,
                        };

                        if cur_clear != last_clear_epoch {
                            state.heuristics.clear();
                            state.finny.reset();
                            state.small_finny.reset();
                            state.last_nnue_ptr = 0;
                            last_clear_epoch = cur_clear;
                            last_finny_epoch = cur_finny;
                        } else {
                            state.heuristics.decay_history();
                            if cur_finny != last_finny_epoch {
                                state.finny.reset();
                                state.small_finny.reset();
                                state.last_nnue_ptr = 0;
                                last_finny_epoch = cur_finny;
                            }
                        }

                        let mut h_pos = job.pos.clone();
                        let active_nnue = job.active_nnue.as_deref();
                        prepare_acc_stack(&h_pos, active_nnue, &mut state);
                        let finny = active_nnue.is_some().then_some(&mut *state.finny);
                        let small_finny = active_nnue
                            .is_some_and(NnueWeights::has_small_net)
                            .then_some(&mut *state.small_finny);
                        let mut worker = SearchWorker {
                            tt: job.tt.as_ref(),
                            heuristics: &mut state.heuristics,
                            active_nnue,
                            acc_stack: &mut state.acc_stack,
                            finny,
                            small_acc_stack: &mut state.small_acc_stack,
                            small_finny,
                            lmr: job.lmr.as_ref(),
                            params: job.params,
                            contempt: job.contempt,
                            tm: job.tm.as_ref(),
                            stop_flag: job.stop_flag.as_ref(),
                            helper_stop: Some(job.helper_stop.as_ref()),
                            shared_nodes: Some(job.shared_nodes.as_ref()),
                            unflushed_nodes: 0,
                            root_depth: 1,
                            pv: PvTable::new(),
                            nodes: 0,
                            seldepth: 0,
                            aborted: false,
                            allow_abort: true,
                            prev_moves: [None; MAX_PLY],
                            eval_stack: [EVAL_NONE_I32; MAX_PLY],
                            excluded_move: [Move::NONE; MAX_PLY],
                            cutoff_cnt: [0; MAX_PLY + 2],
                            root_move_nodes: [0; MAX_MOVES],
                        };
                        done_guard.res = worker.run_helper(&mut h_pos, &job.root_moves, tid);
                        worker.flush_nodes();
                    }
                });
                self.handles.push(handle);
            }
        }
    }

    fn start_job(&mut self, active_helpers: usize, job: Arc<HelperJob>) {
        self.ensure_workers(active_helpers);
        let (lock, job_cv, _) = &*self.shared;
        let mut guard = lock.lock().expect("pool lock");
        guard.results.clear();
        guard.active_helpers = active_helpers;
        guard.pending = active_helpers;
        guard.job = Some(job);
        guard.job_id = guard.job_id.wrapping_add(1);
        job_cv.notify_all();
    }

    fn wait_job(&mut self) -> Vec<HelperResult> {
        let (lock, _, done_cv) = &*self.shared;
        let mut guard = lock.lock().expect("pool lock");
        while guard.pending > 0 {
            guard = done_cv.wait(guard).expect("pool done wait");
        }
        guard.job = None;
        guard.active_helpers = 0;
        std::mem::take(&mut guard.results)
    }

    fn bump_clear_epoch(&mut self) {
        let mut guard = self.shared.0.lock().expect("pool lock");
        guard.clear_epoch = guard.clear_epoch.wrapping_add(1);
    }

    fn bump_finny_reset_epoch(&mut self) {
        let mut guard = self.shared.0.lock().expect("pool lock");
        guard.finny_epoch = guard.finny_epoch.wrapping_add(1);
    }

    /// Shuts down and joins idle helper threads, releasing per-worker Finny/history
    /// allocations. Subsequent searches lazily respawn workers as needed.
    fn release_workers(&mut self) {
        if self.handles.is_empty() {
            return;
        }
        {
            let (lock, job_cv, _) = &*self.shared;
            let mut guard = lock.lock().expect("pool lock");
            guard.shutdown = true;
            job_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
        let mut guard = self.shared.0.lock().expect("pool lock");
        guard.shutdown = false;
        guard.active_helpers = 0;
        guard.pending = 0;
        guard.job = None;
        guard.results.clear();
    }
}

/// Lowers the calling OS thread's scheduling priority so background engine search
/// threads yield cleanly to UI, screen-capture, and vision-recognition threads on
/// lower-core machines without adding external crate dependencies.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) fn lower_current_thread_priority() {
    #[cfg(target_os = "macos")]
    {
        // QOS_CLASS_UTILITY = 0x11: energy-efficient compute tier below user-interactive
        // and user-initiated threads (UI / capture / vision).
        const QOS_CLASS_UTILITY: u32 = 0x11;
        extern "C" {
            fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
        }
        unsafe {
            let _ = pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
        }
    }
    #[cfg(target_os = "windows")]
    {
        const THREAD_PRIORITY_BELOW_NORMAL: i32 = -1;
        extern "system" {
            fn GetCurrentThread() -> *mut core::ffi::c_void;
            fn SetThreadPriority(h_thread: *mut core::ffi::c_void, n_priority: i32) -> i32;
        }
        unsafe {
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        }
    }
    #[cfg(target_os = "linux")]
    {
        extern "C" {
            fn nice(inc: i32) -> i32;
        }
        unsafe {
            let _ = nice(5);
        }
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        if self.handles.is_empty() {
            return;
        }
        {
            let (lock, job_cv, _) = &*self.shared;
            let mut guard = lock.lock().expect("pool lock");
            guard.shutdown = true;
            job_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

pub struct SearchEngine {
    tt: Arc<TranspositionTable>,
    main_state: WorkerState,
    worker_pool: WorkerPool,
    custom_nnue: Option<Arc<NnueWeights>>,
    custom_book: Option<Arc<OpeningBook>>,
    custom_tb: Option<Arc<crate::tb::Tablebase>>,
    book_nonce: u64,
    lmr_table: Arc<[[i32; 64]; 64]>,
    pub config: SearchConfig,
}

#[derive(Clone, Copy, Debug)]
struct AccDelta {
    moved: Piece,
    from: Square,
    to: Square,
    captured: Option<Piece>,
    is_null: bool,
}

impl AccDelta {
    const NONE: Self = Self {
        moved: Piece::new(Color::Red, PieceKind::King),
        from: Square::from_index_unchecked(0),
        to: Square::from_index_unchecked(0),
        captured: None,
        is_null: true,
    };
}

#[derive(Clone, Copy, Debug)]
struct LazyAccEntry {
    acc: NnueAccumulator,
    delta: AccDelta,
    computed: [bool; 2],
}

impl LazyAccEntry {
    const fn empty() -> Self {
        Self {
            acc: NnueAccumulator::zeroed(),
            delta: AccDelta::NONE,
            computed: [false; 2],
        }
    }
}

#[derive(Clone)]
struct HelperResult {
    best_move: Move,
    score_cp: i32,
    depth: u32,
    pv: Vec<Move>,
}

#[inline]
fn score_to_mate_in(score: i32) -> Option<i32> {
    if score >= MATE_THRESHOLD {
        let plies = (MATE_SCORE - score).max(1);
        Some((plies + 1) / 2)
    } else if score <= -MATE_THRESHOLD {
        let plies = (MATE_SCORE + score).max(1);
        Some(-((plies + 1) / 2))
    } else {
        None
    }
}

struct SearchWorker<'a> {
    tt: &'a TranspositionTable,
    heuristics: &'a mut SearchHeuristics,
    active_nnue: Option<&'a NnueWeights>,
    acc_stack: &'a mut [LazyAccEntry],
    finny: Option<&'a mut FinnyTable>,
    small_acc_stack: &'a mut [LazyAccEntry],
    small_finny: Option<&'a mut FinnyTable>,
    lmr: &'a [[i32; 64]; 64],
    params: SearchParams,
    contempt: i32,
    tm: &'a TimeManager,
    stop_flag: &'a AtomicBool,
    helper_stop: Option<&'a AtomicBool>,
    shared_nodes: Option<&'a AtomicU64>,
    unflushed_nodes: u64,
    root_depth: usize,
    pv: PvTable,
    nodes: u64,
    seldepth: u32,
    aborted: bool,
    allow_abort: bool,
    prev_moves: [Option<(usize, usize)>; MAX_PLY],
    eval_stack: [i32; MAX_PLY],
    excluded_move: [Move; MAX_PLY],
    cutoff_cnt: [u8; MAX_PLY + 2],
    root_move_nodes: [u64; MAX_MOVES],
}

impl SearchEngine {
    pub fn new(config: SearchConfig) -> Self {
        let tt = Arc::new(TranspositionTable::new(config.hash_mb));
        let lmr_table = Arc::new(config.params.build_lmr_table_fp());
        Self {
            tt,
            main_state: WorkerState::new(),
            worker_pool: WorkerPool::new(),
            custom_nnue: None,
            custom_book: None,
            custom_tb: None,
            book_nonce: 0,
            lmr_table,
            config,
        }
    }

    pub fn set_search_params(&mut self, params: SearchParams) {
        self.config.params = params;
        self.lmr_table = Arc::new(params.build_lmr_table_fp());
    }

    fn reset_finny_tables(&mut self) {
        self.main_state.finny.reset();
        self.main_state.small_finny.reset();
        self.main_state.last_nnue_ptr = 0;
        self.worker_pool.bump_finny_reset_epoch();
    }

    #[inline]
    pub fn active_nnue(&self) -> Option<&NnueWeights> {
        self.config
            .use_nnue
            .then_some(self.custom_nnue.as_deref())
            .flatten()
    }

    pub fn set_nnue_weights(&mut self, weights: Option<Arc<NnueWeights>>) {
        self.custom_nnue = weights;
        self.reset_finny_tables();
    }

    pub fn load_nnue_file(&mut self, path: &str) -> Result<(), String> {
        let trimmed = path.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("<internal>") {
            self.custom_nnue = None;
            self.reset_finny_tables();
            return Ok(());
        }
        let weights = NnueWeights::load_from_file(trimmed)?;
        self.custom_nnue = Some(Arc::new(weights));
        self.reset_finny_tables();
        Ok(())
    }

    /// Loads `.xqnn` weights directly from an in-memory byte slice (e.g. mobile App Bundle / WASM).
    pub fn load_nnue_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        let weights = NnueWeights::from_bytes(bytes)?;
        self.custom_nnue = Some(Arc::new(weights));
        self.reset_finny_tables();
        Ok(())
    }

    pub fn load_book_file(&mut self, path: &str) -> Result<(), String> {
        let trimmed = path.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("<internal>") {
            self.custom_book = None;
            return Ok(());
        }
        let book = OpeningBook::load_from_file(trimmed)?;
        self.custom_book = Some(Arc::new(book));
        Ok(())
    }

    /// Loads a `.xqbook` v1 binary opening book directly from an in-memory buffer.
    pub fn load_book_bytes(&mut self, bytes: Arc<[u8]>) -> Result<(), String> {
        let book = OpeningBook::from_binary_bytes(bytes)?;
        self.custom_book = Some(Arc::new(book));
        Ok(())
    }

    /// Loads `.xqtb` endgame tablebase file(s) from a file or directory path.
    pub fn load_tablebase_path(&mut self, path: &str) -> Result<(), String> {
        let trimmed = path.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("<empty>") {
            self.custom_tb = None;
            return Ok(());
        }
        let tb = crate::tb::Tablebase::load_path(trimmed)?;
        self.custom_tb = Some(Arc::new(tb));
        Ok(())
    }

    /// Loads a `.xqtb` endgame tablebase shard directly from an in-memory buffer.
    pub fn load_tablebase_bytes(&mut self, bytes: Arc<[u8]>) -> Result<(), String> {
        let tb = crate::tb::Tablebase::from_bytes(bytes)?;
        self.custom_tb = Some(Arc::new(tb));
        Ok(())
    }

    /// Appends `.xqtb` shard(s) or an `XQTBB001` bundle onto the active tablebase in memory.
    pub fn add_tablebase_bytes(&mut self, bytes: Arc<[u8]>) -> Result<(), String> {
        let extra = crate::tb::Tablebase::from_bytes(bytes)?;
        let mut combined = self.custom_tb.as_deref().cloned().unwrap_or_default();
        combined.merge(extra);
        self.custom_tb = Some(Arc::new(combined));
        Ok(())
    }

    /// Authenticates and decrypts a `.xqpack` v1 container strictly in memory (zero temp files)
    /// and loads the underlying NNUE, Book, or Tablebase asset directly into this engine.
    pub fn load_xqpack_bytes(
        &mut self,
        pack_bytes: &[u8],
        key: &[u8; 32],
    ) -> Result<crate::pack::PackAssetKind, String> {
        let (hdr, plain) = crate::pack::unpack_asset(pack_bytes, key)?;
        match hdr.asset_kind {
            crate::pack::PackAssetKind::Nnue => self.load_nnue_bytes(plain.as_slice())?,
            crate::pack::PackAssetKind::Book => {
                self.load_book_bytes(Arc::from(plain.as_slice()))?
            }
            crate::pack::PackAssetKind::Tablebase => {
                self.load_tablebase_bytes(Arc::from(plain.as_slice()))?
            }
        }
        Ok(hdr.asset_kind)
    }

    /// Reads a `.xqpack` file from `path`, verifies `expected_kind` (when provided) BEFORE
    /// resolving the decryption key or mutating engine state, and loads the decrypted asset
    /// strictly in memory.
    pub fn load_xqpack_file<F>(
        &mut self,
        path: &str,
        expected_kind: Option<crate::pack::PackAssetKind>,
        resolve_key: F,
    ) -> Result<crate::pack::PackHeader, String>
    where
        F: FnOnce(u32) -> Result<[u8; 32], String>,
    {
        let pack_bytes =
            std::fs::read(path).map_err(|e| format!("failed to read xqpack '{path}': {e}"))?;
        let hdr = crate::pack::inspect_pack_header(&pack_bytes)?;
        if let Some(exp) = expected_kind {
            if hdr.asset_kind != exp {
                return Err(format!(
                    "xqpack asset kind mismatch: expected {}, got {}",
                    exp.name(),
                    hdr.asset_kind.name()
                ));
            }
        }
        let key = resolve_key(hdr.key_id)?;
        self.load_xqpack_bytes(&pack_bytes, &key)?;
        Ok(hdr)
    }

    /// Evaluates `pos` in centipawns from `pos.side`'s perspective using the engine's active
    /// Pure NNUE (`EvalFile`) or HCE + endgame fallback configuration.
    #[inline]
    pub fn evaluate_position(&self, pos: &Position) -> i32 {
        HceEvaluator::evaluate_position(pos, self.active_nnue())
    }

    /// Formats a diagnostic evaluation summary using the engine's active NNUE/HCE configuration.
    pub fn explain_position(&self, pos: &Position) -> String {
        HceEvaluator::explain_position(pos, self.active_nnue())
    }

    /// Returns a structured tactical & positional diagnosis report for `pos`.
    pub fn analyze_position_report(&self, pos: &Position) -> crate::explain::PositionReport {
        crate::explain::analyze_position_report(pos, self.active_nnue())
    }

    /// Compares `played` against the engine's best move at `pos` and produces a structured review.
    pub fn review_move(
        &mut self,
        pos: &Position,
        played: Move,
        limits: &SearchLimits,
    ) -> Result<crate::explain::MoveReview, String> {
        crate::explain::review_move(self, pos, played, limits)
    }

    pub fn set_hash_mb(&mut self, hash_mb: usize) {
        self.config.hash_mb = hash_mb.clamp(1, 4096);
        if let Some(tt) = Arc::get_mut(&mut self.tt) {
            tt.resize(self.config.hash_mb);
        } else {
            self.tt = Arc::new(TranspositionTable::new(self.config.hash_mb));
        }
    }

    pub fn clear_hash(&mut self) {
        self.tt.clear();
        self.main_state.heuristics.clear();
        self.main_state.finny.reset();
        self.main_state.small_finny.reset();
        self.main_state.last_nnue_ptr = 0;
        self.worker_pool.bump_clear_epoch();
    }

    /// Releases idle SMP helper threads and their per-thread NNUE/history buffers
    /// while keeping the transposition table and loaded NNUE weights warm.
    pub fn release_idle_workers(&mut self) {
        self.worker_pool.release_workers();
    }

    pub fn search<F>(
        &mut self,
        pos: &Position,
        limits: &SearchLimits,
        stop_flag: &Arc<AtomicBool>,
        on_line: F,
    ) -> SearchOutcome
    where
        F: FnMut(&SearchLine),
    {
        self.search_with_ponder(pos, limits, stop_flag, None, on_line)
    }

    pub fn search_with_ponder<F>(
        &mut self,
        pos: &Position,
        limits: &SearchLimits,
        stop_flag: &Arc<AtomicBool>,
        ponder_flag: Option<Arc<AtomicBool>>,
        mut on_line: F,
    ) -> SearchOutcome
    where
        F: FnMut(&SearchLine),
    {
        let mut work_pos = pos.clone();
        let mut all_root_moves = MoveList::new();
        generate_legal(&mut work_pos, &mut all_root_moves);

        if all_root_moves.len == 0 {
            return SearchOutcome {
                bestmove: Move::NONE,
                ponder: None,
                lines: Vec::new(),
                nodes: 0,
            };
        }

        let mut root_moves = MoveList::new();
        for &mv in all_root_moves.as_slice() {
            let allowed = limits.searchmoves.is_empty()
                || limits.searchmoves.iter().any(|s| mv.same_coords(*s));
            let banned = limits.banmoves.iter().any(|b| mv.same_coords(*b));
            if allowed && !banned {
                root_moves.push(mv);
            }
        }
        if root_moves.len == 0 {
            root_moves = all_root_moves;
        }

        // Root Endgame Tablebase (.xqtb) exact probe
        if let Some(tb) = self.custom_tb.as_deref() {
            if limits.searchmoves.is_empty()
                && !limits.infinite
                && !limits.ponder
                && !self.config.limit_strength
            {
                if let Some(hit) = tb.probe(pos) {
                    if let Some(bm) = hit.bestmove {
                        if root_moves.as_slice().iter().any(|m| m.same_coords(bm)) {
                            let score_cp = hit.wdl.to_score(0);
                            let line = SearchLine {
                                multipv: 1,
                                depth: 1,
                                seldepth: 1,
                                score_cp,
                                mate_in: None,
                                wdl: compute_wdl(score_cp, None, pos.phase),
                                nodes: 1,
                                nps: 1000,
                                hashfull: self.tt.hashfull(),
                                time_ms: 0,
                                pv: vec![bm],
                            };
                            on_line(&line);
                            return SearchOutcome {
                                bestmove: bm,
                                ponder: None,
                                lines: vec![line],
                                nodes: 1,
                            };
                        }
                    }
                }
            }
        }

        if self.config.own_book
            && limits.searchmoves.is_empty()
            && limits.mate.is_none()
            && !limits.infinite
            && !limits.ponder
            && pos.history.len() <= 20
        {
            let book = self.custom_book.as_deref().unwrap_or(&*DEFAULT_BOOK);
            let variety_seed = if self.config.book_variety == 0 {
                0
            } else {
                self.book_nonce = self.book_nonce.wrapping_add(1);
                let nanos = {
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map(|d| d.subsec_nanos() as u64)
                            .unwrap_or(0)
                    }
                    #[cfg(target_arch = "wasm32")]
                    {
                        pos.hash.rotate_left(17)
                    }
                };
                self.book_nonce.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ nanos
            };
            if let Some(bm) = book.probe(pos, variety_seed) {
                if root_moves.as_slice().iter().any(|m| m.same_coords(bm)) {
                    let score_cp = self.evaluate_position(pos);
                    let line = SearchLine {
                        multipv: 1,
                        depth: 1,
                        seldepth: 1,
                        score_cp,
                        mate_in: None,
                        wdl: compute_wdl(score_cp, None, pos.phase),
                        nodes: 1,
                        nps: 1000,
                        hashfull: self.tt.hashfull(),
                        time_ms: 0,
                        pv: vec![bm],
                    };
                    on_line(&line);
                    return SearchOutcome {
                        bestmove: bm,
                        ponder: None,
                        lines: vec![line],
                        nodes: 1,
                    };
                }
            }
        }

        self.tt.new_search();
        self.main_state.heuristics.decay_history();

        let human_profile = if self.config.limit_strength {
            Some(HumanProfile::from_elo(self.config.uci_elo))
        } else {
            HumanProfile::from_skill_level(self.config.skill_level.min(20))
        };

        let num_threads = if cfg!(target_arch = "wasm32")
            || human_profile.is_some_and(|p| p.node_budget.is_some() || p.temperature_cp > 0.0)
        {
            1
        } else {
            self.config.threads.clamp(1, 64)
        };

        let mut eff_limits = limits.clone();
        eff_limits.move_overhead_ms = self.config.move_overhead_ms;

        let default_depth = if let Some(prof) = human_profile {
            prof.max_depth
        } else {
            64
        };
        if let Some(prof) = human_profile {
            eff_limits.depth = Some(
                eff_limits
                    .depth
                    .map(|d| d.min(prof.max_depth))
                    .unwrap_or(prof.max_depth),
            );
            if let Some(node_cap) = prof.node_budget {
                eff_limits.nodes = Some(
                    eff_limits
                        .nodes
                        .map(|n| n.min(node_cap))
                        .unwrap_or(node_cap),
                );
            }
        }

        let tm = Arc::new(TimeManager::new(
            &eff_limits,
            work_pos.side,
            default_depth,
            ponder_flag,
        ));
        let req_multipv = self.config.multipv.clamp(1, 10) as usize;
        let active_pvs = if let Some(prof) = human_profile {
            if req_multipv == 1 {
                root_moves.len.min(prof.candidate_pvs)
            } else {
                req_multipv.min(root_moves.len)
            }
        } else {
            req_multipv.min(root_moves.len)
        };

        let active_nnue_arc = self
            .config
            .use_nnue
            .then(|| self.custom_nnue.as_ref().map(Arc::clone))
            .flatten();
        let active_nnue = active_nnue_arc.as_deref();
        let contempt = self.config.contempt.clamp(-100, 100);
        let root_phase = work_pos.phase;
        let params = self.config.params;

        let mut best_lines: Vec<SearchLine> = Vec::with_capacity(active_pvs);
        let mut total_nodes = 0u64;

        let shared_nodes = Arc::new(AtomicU64::new(0));
        let helper_stop = Arc::new(AtomicBool::new(false));
        let use_smp = num_threads > 1;

        if use_smp {
            let job = Arc::new(HelperJob {
                pos: work_pos.clone(),
                root_moves: root_moves.clone(),
                tt: Arc::clone(&self.tt),
                active_nnue: active_nnue_arc.as_ref().map(Arc::clone),
                lmr: Arc::clone(&self.lmr_table),
                params,
                contempt,
                tm: Arc::clone(&tm),
                stop_flag: Arc::clone(stop_flag),
                helper_stop: Arc::clone(&helper_stop),
                shared_nodes: Arc::clone(&shared_nodes),
            });
            self.worker_pool.start_job(num_threads - 1, job);
        }

        {
            let main_state = &mut self.main_state;
            prepare_acc_stack(&work_pos, active_nnue, main_state);
            let finny = active_nnue.is_some().then_some(&mut *main_state.finny);
            let small_finny = active_nnue
                .is_some_and(NnueWeights::has_small_net)
                .then_some(&mut *main_state.small_finny);
            let mut worker = SearchWorker {
                tt: self.tt.as_ref(),
                heuristics: &mut main_state.heuristics,
                active_nnue,
                acc_stack: &mut main_state.acc_stack,
                finny,
                small_acc_stack: &mut main_state.small_acc_stack,
                small_finny,
                lmr: self.lmr_table.as_ref(),
                params,
                contempt,
                tm: tm.as_ref(),
                stop_flag: stop_flag.as_ref(),
                helper_stop: if use_smp {
                    Some(helper_stop.as_ref())
                } else {
                    None
                },
                shared_nodes: if use_smp {
                    Some(shared_nodes.as_ref())
                } else {
                    None
                },
                unflushed_nodes: 0,
                root_depth: 1,
                pv: PvTable::new(),
                nodes: 0,
                seldepth: 0,
                aborted: false,
                allow_abort: false,
                prev_moves: [None; MAX_PLY],
                eval_stack: [EVAL_NONE_I32; MAX_PLY],
                excluded_move: [Move::NONE; MAX_PLY],
                cutoff_cnt: [0; MAX_PLY + 2],
                root_move_nodes: [0; MAX_MOVES],
            };

            let mut prev_scores = vec![0i32; active_pvs];
            let mut prev_pv_moves = vec![Move::NONE; active_pvs];
            let mut prev_best = Move::NONE;
            let mut prev_main_score = 0i32;
            let mut avg_score: Option<f64> = None;
            let mut last_bm_changed = false;
            let mut last_score_drop = 0i32;
            let mut last_fail_low = false;
            let mut stability = 0u32;
            let mut last_iter_best_frac: Option<f64> = None;

            for depth in 1..=tm.max_depth() {
                let cur_nodes = worker.effective_total_nodes();
                let scale_pct = if depth <= 4 {
                    100
                } else {
                    let mut scale = 1.0f64;
                    let avg_drop = avg_score.map_or(0, |a| (a.round() as i32) - prev_main_score);
                    let drop = last_score_drop.max(avg_drop);
                    if drop > 15 {
                        scale *= (1.0 + (drop as f64) * 0.008).clamp(1.0, 1.65);
                    } else if drop < -30 {
                        scale *= 0.90;
                    }
                    if last_bm_changed {
                        scale *= 1.30;
                    } else if last_fail_low {
                        scale *= 1.20;
                    } else if stability >= 7 {
                        scale *= 0.72;
                    } else if stability >= 5 {
                        scale *= 0.80;
                    } else if stability >= 3 {
                        scale *= 0.90;
                    }
                    if let Some(best_frac) = last_iter_best_frac {
                        scale *= (1.45 - best_frac * 0.85).clamp(0.65, 1.45);
                    }
                    (scale * 100.0).round().clamp(40.0, 220.0) as u64
                };

                if depth > 1
                    && tm.should_stop_soft_scaled(depth, cur_nodes, stop_flag.as_ref(), scale_pct)
                {
                    break;
                }

                // Never abort depth 1 so at least 1 complete iteration is produced.
                worker.allow_abort = depth > 1;
                worker.root_depth = depth as usize;
                worker.root_move_nodes.fill(0);
                let mut iter_fail_low = false;
                let mut excluded = Vec::with_capacity(active_pvs);
                let mut iter_lines = Vec::with_capacity(active_pvs);

                for pv_idx in 0..active_pvs {
                    worker.seldepth = depth;
                    let mut alpha = -INF_SCORE;
                    let mut beta = INF_SCORE;
                    let mut delta = 25;
                    let mut pv_hint = prev_pv_moves[pv_idx];

                    if depth >= 4 && pv_idx == 0 && prev_scores[0].abs() < MATE_THRESHOLD - 100 {
                        alpha = (prev_scores[0] - delta).max(-INF_SCORE);
                        beta = (prev_scores[0] + delta).min(INF_SCORE);
                    }

                    let (mut best_mv, score) = loop {
                        worker.aborted = false;
                        let (mv, sc) = worker.search_root(
                            &mut work_pos,
                            &root_moves,
                            &excluded,
                            pv_hint,
                            depth as i32,
                            alpha,
                            beta,
                        );
                        if worker.aborted {
                            break (mv, sc);
                        }
                        if sc <= alpha && alpha > -INF_SCORE {
                            if pv_idx == 0 {
                                iter_fail_low = true;
                            }
                            beta = (alpha + beta) / 2;
                            delta = delta * 2 + 10;
                            alpha = if delta >= 800 {
                                -INF_SCORE
                            } else {
                                (sc - delta).max(-INF_SCORE)
                            };
                            continue;
                        }
                        if sc >= beta && beta < INF_SCORE {
                            if !mv.is_none() {
                                pv_hint = mv;
                            }
                            delta = delta * 2 + 10;
                            beta = if delta >= 800 {
                                INF_SCORE
                            } else {
                                (sc + delta).min(INF_SCORE)
                            };
                            continue;
                        }
                        break (mv, sc);
                    };

                    if worker.aborted {
                        break;
                    }

                    if best_mv.is_none() {
                        if let Some(&fallback) =
                            root_moves.as_slice().iter().find(|m| !excluded.contains(m))
                        {
                            best_mv = fallback;
                        }
                    }
                    if !best_mv.is_none() {
                        excluded.push(best_mv);
                    }
                    prev_scores[pv_idx] = score;
                    prev_pv_moves[pv_idx] = best_mv;

                    let mut pv_vec = worker.pv.root_pv();
                    if pv_vec.is_empty() && !best_mv.is_none() {
                        pv_vec.push(best_mv);
                    }

                    let report_nodes = worker.effective_total_nodes();
                    let elapsed_ms = tm.elapsed_ms();
                    let secs = tm.elapsed().as_secs_f64();
                    let nps = if secs > 0.000_1 {
                        (report_nodes as f64 / secs) as u64
                    } else {
                        report_nodes.saturating_mul(1000)
                    };
                    let mate_in = score_to_mate_in(score);

                    iter_lines.push(SearchLine {
                        multipv: (pv_idx as u32) + 1,
                        depth,
                        seldepth: worker.seldepth.max(depth),
                        score_cp: score,
                        mate_in,
                        wdl: compute_wdl(score, mate_in, root_phase),
                        nodes: report_nodes,
                        nps,
                        hashfull: self.tt.hashfull(),
                        time_ms: elapsed_ms,
                        pv: pv_vec,
                    });
                }

                if worker.aborted {
                    break;
                }

                iter_lines.sort_by_key(|a| std::cmp::Reverse(a.score_cp));
                for (i, line) in iter_lines.iter_mut().enumerate() {
                    line.multipv = (i as u32) + 1;
                }
                if let Some(first) = iter_lines.first() {
                    let cur_bm = first.pv.first().copied().unwrap_or(Move::NONE);
                    last_bm_changed = !prev_best.is_none() && cur_bm != prev_best;
                    last_score_drop = if !prev_best.is_none()
                        && prev_main_score.abs() < MATE_THRESHOLD
                        && first.score_cp.abs() < MATE_THRESHOLD
                    {
                        prev_main_score - first.score_cp
                    } else {
                        0
                    };
                    last_fail_low = iter_fail_low;
                    if first.score_cp.abs() < MATE_THRESHOLD {
                        avg_score = Some(match avg_score {
                            Some(a) => 0.5 * a + 0.5 * (first.score_cp as f64),
                            None => first.score_cp as f64,
                        });
                    }
                    stability = if !cur_bm.is_none() && cur_bm == prev_best {
                        stability + 1
                    } else {
                        0
                    };
                    let tot_root_nodes: u64 = worker.root_move_nodes
                        [..root_moves.len.min(MAX_MOVES)]
                        .iter()
                        .sum();
                    last_iter_best_frac = if tot_root_nodes > 0 && !cur_bm.is_none() {
                        root_moves
                            .as_slice()
                            .iter()
                            .position(|&m| m == cur_bm)
                            .filter(|&ri| ri < MAX_MOVES)
                            .map(|ri| (worker.root_move_nodes[ri] as f64) / (tot_root_nodes as f64))
                    } else {
                        None
                    };
                    prev_best = cur_bm;
                    prev_main_score = first.score_cp;
                }

                if human_profile.is_none() || req_multipv > 1 {
                    for line in &iter_lines {
                        on_line(line);
                    }
                } else if let Some(first) = iter_lines.first() {
                    on_line(first);
                }
                best_lines = iter_lines;

                if root_moves.len == 1
                    && depth >= 4
                    && !limits.infinite
                    && !tm.is_pondering()
                    && limits.depth.is_none()
                    && limits.nodes.is_none()
                    && limits.movetime_ms.is_none()
                {
                    break;
                }

                if let Some(target_mate) = limits.mate {
                    if best_lines
                        .first()
                        .and_then(|l| l.mate_in)
                        .is_some_and(|m| m > 0 && (m as u32) <= target_mate)
                    {
                        break;
                    }
                } else if !limits.infinite
                    && !tm.is_pondering()
                    && limits.depth.is_none()
                    && best_lines
                        .first()
                        .and_then(|l| l.mate_in)
                        .is_some_and(|m| m.abs() * 2 <= depth as i32)
                {
                    break;
                }
            }

            worker.flush_nodes();
            if !use_smp {
                total_nodes = worker.nodes;
            }
        }

        if use_smp {
            helper_stop.store(true, Ordering::Relaxed);
            let helper_results = self.worker_pool.wait_job();
            total_nodes = shared_nodes.load(Ordering::Relaxed);
            for line in &mut best_lines {
                line.nodes = total_nodes;
            }
            if human_profile.is_none() && active_pvs == 1 && !best_lines.is_empty() {
                vote_smp_best_line(&mut best_lines[0], helper_results, root_phase, &mut on_line);
            }
        }

        if best_lines.is_empty() {
            let fallback = root_moves.as_slice()[0];
            let n = total_nodes.max(1);
            let line = SearchLine {
                multipv: 1,
                depth: 1,
                seldepth: 1,
                score_cp: 0,
                mate_in: None,
                wdl: compute_wdl(0, None, root_phase),
                nodes: n,
                nps: n,
                hashfull: self.tt.hashfull(),
                time_ms: tm.elapsed_ms(),
                pv: vec![fallback],
            };
            on_line(&line);
            best_lines.push(line);
            total_nodes = n;
        }

        let picked_line = if let Some(prof) = human_profile {
            if best_lines.len() > 1 {
                let seed = if self.config.human_seed != 0 {
                    self.config.human_seed ^ (pos.history.len() as u64)
                } else {
                    self.book_nonce = self.book_nonce.wrapping_add(1);
                    self.book_nonce.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (pos.history.len() as u64)
                };
                pick_human_line(&work_pos, &best_lines, &prof, seed)
            } else {
                &best_lines[0]
            }
        } else {
            &best_lines[0]
        };

        let bestmove = picked_line
            .pv
            .first()
            .copied()
            .unwrap_or_else(|| root_moves.as_slice()[0]);
        let ponder = picked_line.pv.get(1).copied();

        let emitted_lines = if human_profile.is_some() && req_multipv == 1 {
            vec![SearchLine {
                multipv: 1,
                ..picked_line.clone()
            }]
        } else {
            best_lines
        };

        SearchOutcome {
            bestmove,
            ponder,
            lines: emitted_lines,
            nodes: total_nodes,
        }
    }
}

fn vote_smp_best_line<F>(
    main_line: &mut SearchLine,
    helper_results: Vec<HelperResult>,
    root_phase: i32,
    on_line: &mut F,
) where
    F: FnMut(&SearchLine),
{
    let main_bm = main_line.pv.first().copied().unwrap_or(Move::NONE);
    if main_bm.is_none() || helper_results.is_empty() {
        return;
    }

    let mut cands = Vec::with_capacity(1 + helper_results.len());
    cands.push(HelperResult {
        best_move: main_bm,
        score_cp: main_line.score_cp,
        depth: main_line.depth,
        pv: main_line.pv.clone(),
    });
    cands.extend(helper_results);

    let best_mate = cands
        .iter()
        .filter(|c| c.score_cp >= MATE_THRESHOLD)
        .max_by_key(|c| (c.score_cp, c.depth));
    let winner_mv = if let Some(m) = best_mate {
        m.best_move
    } else {
        let min_score = cands.iter().map(|c| c.score_cp).min().unwrap_or(0);
        let mut votes: Vec<(Move, i64)> = Vec::new();
        for c in &cands {
            let w = (c.score_cp - min_score + 14).max(1) as i64 * (c.depth as i64);
            if let Some((_, sum)) = votes.iter_mut().find(|(m, _)| *m == c.best_move) {
                *sum += w;
            } else {
                votes.push((c.best_move, w));
            }
        }
        votes
            .into_iter()
            .max_by_key(|&(_, w)| w)
            .map(|(m, _)| m)
            .unwrap_or(main_bm)
    };

    if winner_mv != main_bm {
        if let Some(best_cand) = cands
            .into_iter()
            .filter(|c| c.best_move == winner_mv)
            .max_by_key(|c| (c.depth, c.score_cp))
        {
            let mate_in = score_to_mate_in(best_cand.score_cp);
            main_line.score_cp = best_cand.score_cp;
            main_line.depth = best_cand.depth;
            main_line.seldepth = main_line.seldepth.max(best_cand.depth);
            main_line.mate_in = mate_in;
            main_line.wdl = compute_wdl(best_cand.score_cp, mate_in, root_phase);
            main_line.pv = best_cand.pv;
            on_line(main_line);
        }
    }
}

fn prepare_acc_stack(pos: &Position, active_nnue: Option<&NnueWeights>, state: &mut WorkerState) {
    let cur_ptr = active_nnue.map_or(0, |w| (w as *const NnueWeights) as usize);
    if state.last_nnue_ptr != cur_ptr {
        state.finny.reset();
        state.small_finny.reset();
        state.last_nnue_ptr = cur_ptr;
    }
    if let Some(w) = active_nnue {
        state.acc_stack[0]
            .acc
            .refresh_perspective_cached(pos, Color::Red, w, &mut state.finny);
        state.acc_stack[0]
            .acc
            .refresh_perspective_cached(pos, Color::Black, w, &mut state.finny);
        state.acc_stack[0].computed = [true, true];
        if let Some(small) = w.small_net() {
            state.small_acc_stack[0].acc.refresh_perspective_cached(
                pos,
                Color::Red,
                small,
                &mut state.small_finny,
            );
            state.small_acc_stack[0].acc.refresh_perspective_cached(
                pos,
                Color::Black,
                small,
                &mut state.small_finny,
            );
            state.small_acc_stack[0].computed = [true, true];
        }
    }
}

#[inline]
fn ensure_acc_computed(
    acc_stack: &mut [LazyAccEntry],
    mut finny: Option<&mut FinnyTable>,
    pos: &Position,
    ply: usize,
    w: &NnueWeights,
) {
    for persp in [Color::Red, Color::Black] {
        let p_idx = persp.index();
        if acc_stack[ply].computed[p_idx] {
            continue;
        }

        let mut base = ply;
        let mut need_refresh = false;
        while base > 0 && !acc_stack[base].computed[p_idx] {
            let d = acc_stack[base].delta;
            if !d.is_null && d.moved.kind() == PieceKind::King && d.moved.color() == persp {
                need_refresh = true;
                break;
            }
            base -= 1;
        }

        if need_refresh || !acc_stack[base].computed[p_idx] {
            if let Some(f) = finny.as_deref_mut() {
                acc_stack[ply]
                    .acc
                    .refresh_perspective_cached(pos, persp, w, f);
            } else {
                acc_stack[ply].acc.refresh_perspective(pos, persp, w);
            }
            acc_stack[ply].computed[p_idx] = true;
            continue;
        }

        let mut src_idx = base;
        for cur in (base + 1)..=ply {
            let d = acc_stack[cur].delta;
            if d.is_null && cur < ply {
                continue;
            }
            let (left, right) = acc_stack.split_at_mut(cur);
            let prev_entry = &left[src_idx];
            let cur_entry = &mut right[0];
            if d.is_null {
                cur_entry.acc.v[p_idx][..w.l1_size]
                    .copy_from_slice(&prev_entry.acc.v[p_idx][..w.l1_size]);
                cur_entry.acc.psqt[p_idx] = prev_entry.acc.psqt[p_idx];
                cur_entry.acc.bucket[p_idx] = prev_entry.acc.bucket[p_idx];
                cur_entry.acc.mirror_h[p_idx] = prev_entry.acc.mirror_h[p_idx];
            } else {
                cur_entry.acc.apply_non_king_delta_perspective(
                    &prev_entry.acc,
                    persp,
                    d.moved,
                    d.from,
                    d.to,
                    d.captured,
                    w,
                );
            }
            cur_entry.computed[p_idx] = true;
            src_idx = cur;
        }
    }
}

impl<'a> SearchWorker<'a> {
    #[inline]
    fn push_nnue_move(
        &mut self,
        ply: usize,
        moved: Piece,
        from: Square,
        to: Square,
        captured: Option<Piece>,
    ) {
        if let Some(w) = self.active_nnue {
            let delta = AccDelta {
                moved,
                from,
                to,
                captured,
                is_null: false,
            };
            let entry = &mut self.acc_stack[ply + 1];
            entry.delta = delta;
            entry.computed = [false, false];
            if w.has_small_net() {
                let s_entry = &mut self.small_acc_stack[ply + 1];
                s_entry.delta = delta;
                s_entry.computed = [false, false];
            }
        }
    }

    #[inline]
    fn push_nnue_null(&mut self, ply: usize) {
        if let Some(w) = self.active_nnue {
            let entry = &mut self.acc_stack[ply + 1];
            entry.delta.is_null = true;
            entry.computed = [false, false];
            if w.has_small_net() {
                let s_entry = &mut self.small_acc_stack[ply + 1];
                s_entry.delta.is_null = true;
                s_entry.computed = [false, false];
            }
        }
    }

    #[inline]
    fn ensure_nnue_computed(&mut self, pos: &Position, ply: usize, w: &NnueWeights) {
        ensure_acc_computed(self.acc_stack, self.finny.as_deref_mut(), pos, ply, w);
    }

    #[inline]
    fn evaluate_pos(&mut self, pos: &Position, ply: usize) -> i32 {
        if let Some(w) = self.active_nnue {
            if let Some(small) = w.small_net() {
                ensure_acc_computed(
                    self.small_acc_stack,
                    self.small_finny.as_deref_mut(),
                    pos,
                    ply,
                    small,
                );
                let small_eval = HceEvaluator::evaluate_pure_nnue_acc(
                    pos,
                    &self.small_acc_stack[ply].acc,
                    small,
                );
                if small_eval.abs() >= self.params.dual_net_thresh {
                    return small_eval;
                }
            }
            self.ensure_nnue_computed(pos, ply, w);
            HceEvaluator::evaluate_pure_nnue_acc(pos, &self.acc_stack[ply].acc, w)
        } else {
            HceEvaluator::evaluate_hce(pos)
        }
    }

    /// Evaluates a draw from the perspective of `pos.side` at `ply`, applying root `contempt`.
    #[inline]
    fn draw_score(&self, ply: usize) -> i32 {
        if (ply & 1) == 1 {
            self.contempt
        } else {
            -self.contempt
        }
    }

    #[inline]
    fn bump_node(&mut self) {
        self.nodes += 1;
        if let Some(shared) = self.shared_nodes {
            self.unflushed_nodes += 1;
            if (self.unflushed_nodes & 1023) == 0 {
                shared.fetch_add(1024, Ordering::Relaxed);
                self.unflushed_nodes = 0;
            }
        }
    }

    #[inline]
    fn flush_nodes(&mut self) {
        if let Some(shared) = self.shared_nodes {
            if self.unflushed_nodes > 0 {
                shared.fetch_add(self.unflushed_nodes, Ordering::Relaxed);
                self.unflushed_nodes = 0;
            }
        }
    }

    #[inline]
    fn effective_total_nodes(&self) -> u64 {
        match self.shared_nodes {
            Some(shared) => shared.load(Ordering::Relaxed) + self.unflushed_nodes,
            None => self.nodes,
        }
    }

    #[inline]
    fn should_abort(&self) -> bool {
        if !self.allow_abort {
            return false;
        }
        let has_node_limit = self.tm.has_node_limit();
        if !has_node_limit && (self.nodes & 255) != 0 {
            return false;
        }
        if let Some(hs) = self.helper_stop {
            if hs.load(Ordering::Relaxed) {
                return true;
            }
        }
        let total_nodes = if has_node_limit {
            self.effective_total_nodes()
        } else {
            0
        };
        let stop = self
            .tm
            .should_stop_hard(self.nodes, total_nodes, self.stop_flag);
        if stop {
            if let Some(hs) = self.helper_stop {
                hs.store(true, Ordering::Relaxed);
            }
        }
        stop
    }

    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    fn run_helper(
        &mut self,
        pos: &mut Position,
        root_moves: &MoveList,
        tid: usize,
    ) -> Option<HelperResult> {
        const SMP_SKIP_SIZE: [usize; 16] = [1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4];
        const SMP_SKIP_PHASE: [usize; 16] = [0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3];
        let skip_idx = tid.saturating_sub(1) % 16;
        let skip_size = SMP_SKIP_SIZE[skip_idx];
        let skip_phase = SMP_SKIP_PHASE[skip_idx];

        let mut prev_score = 0i32;
        let mut pv_hint = Move::NONE;
        let mut last_best = Move::NONE;
        let mut last_depth = 0u32;
        let mut last_pv: Vec<Move> = Vec::new();
        for depth in 1..=self.tm.max_depth() {
            if self.should_abort() {
                break;
            }
            if depth >= 4 && (((depth as usize) + skip_phase) / skip_size) % 2 == 1 {
                continue;
            }
            self.root_depth = depth as usize;
            self.seldepth = depth;
            let mut alpha = -INF_SCORE;
            let mut beta = INF_SCORE;
            let mut delta = 25 + ((tid % 4) as i32) * 8;

            if depth >= 4 && prev_score.abs() < MATE_THRESHOLD - 100 {
                alpha = (prev_score - delta).max(-INF_SCORE);
                beta = (prev_score + delta).min(INF_SCORE);
            }

            let (best_mv, score) = loop {
                self.aborted = false;
                let (mv, sc) =
                    self.search_root(pos, root_moves, &[], pv_hint, depth as i32, alpha, beta);
                if self.aborted {
                    break (mv, sc);
                }
                if sc <= alpha && alpha > -INF_SCORE {
                    beta = (alpha + beta) / 2;
                    delta = delta * 2 + 10;
                    alpha = if delta >= 800 {
                        -INF_SCORE
                    } else {
                        (sc - delta).max(-INF_SCORE)
                    };
                    continue;
                }
                if sc >= beta && beta < INF_SCORE {
                    if !mv.is_none() {
                        pv_hint = mv;
                    }
                    delta = delta * 2 + 10;
                    beta = if delta >= 800 {
                        INF_SCORE
                    } else {
                        (sc + delta).min(INF_SCORE)
                    };
                    continue;
                }
                break (mv, sc);
            };
            if self.aborted {
                break;
            }
            if !best_mv.is_none() {
                pv_hint = best_mv;
                last_best = best_mv;
                last_depth = depth;
                last_pv = self.pv.root_pv();
                if last_pv.is_empty() {
                    last_pv.push(best_mv);
                }
            }
            prev_score = score;
        }
        if !last_best.is_none() {
            Some(HelperResult {
                best_move: last_best,
                score_cp: prev_score,
                depth: last_depth,
                pv: last_pv,
            })
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn search_root(
        &mut self,
        pos: &mut Position,
        root_moves: &MoveList,
        excluded: &[Move],
        pv_hint: Move,
        depth: i32,
        mut alpha: i32,
        beta: i32,
    ) -> (Move, i32) {
        self.pv.clear_ply(0);
        let mut moves = root_moves.clone();
        let mut scores = [0i32; MAX_MOVES];
        let root_in_check = pos.is_in_check(pos.side);
        let tt_hit_root = self.tt.probe(pos.hash, 0);
        let tt_move = tt_hit_root.map(|p| p.mv).unwrap_or(Move::NONE);
        let raw_root_eval = if root_in_check {
            EVAL_NONE_I32
        } else if let Some(h) = tt_hit_root.filter(|h| h.static_eval as i32 != EVAL_NONE_I32) {
            h.static_eval as i32
        } else {
            self.evaluate_pos(pos, 0)
        };
        self.eval_stack[0] = if root_in_check {
            EVAL_NONE_I32
        } else {
            self.heuristics.correct_static_eval(
                pos,
                None,
                None,
                raw_root_eval,
                self.params.corr_div,
            )
        };
        score_moves(
            pos,
            &moves,
            &mut scores,
            tt_move,
            self.heuristics,
            0,
            ContPlies::default(),
        );
        if !pv_hint.is_none() {
            for (i, &mv) in moves.as_slice().iter().enumerate() {
                if mv == pv_hint {
                    scores[i] = 3_000_000;
                    break;
                }
            }
        }

        let mut best_move = Move::NONE;
        let mut best_score = -INF_SCORE;
        let orig_alpha = alpha;
        let mut searched = 0usize;
        self.cutoff_cnt[1] = 0;

        for i in 0..moves.len {
            pick_next(&mut moves, &mut scores, i);
            let mv = moves.moves[i];
            if excluded.contains(&mv) {
                continue;
            }

            let moved_piece = pos.piece_at(mv.from_sq()).expect("root piece");
            self.prev_moves[0] = Some((moved_piece.index(), mv.to_sq().index()));
            let rm_idx = root_moves.as_slice().iter().position(|&m| m == mv);
            let nodes_before = self.nodes;

            let undo = pos.make_move(mv);
            self.tt.prefetch(pos.hash);
            self.push_nnue_move(0, moved_piece, mv.from_sq(), mv.to_sq(), undo.captured);
            let score = if searched == 0 {
                -self.alphabeta(pos, depth - 1, -beta, -alpha, 1, false, true, false)
            } else {
                let mut s =
                    -self.alphabeta(pos, depth - 1, -alpha - 1, -alpha, 1, false, false, true);
                if !self.aborted && s > alpha && s < beta {
                    s = -self.alphabeta(pos, depth - 1, -beta, -alpha, 1, false, true, false);
                }
                s
            };
            pos.unmake_move(mv, undo);

            if let Some(ri) = rm_idx {
                if ri < MAX_MOVES {
                    self.root_move_nodes[ri] = self.root_move_nodes[ri]
                        .saturating_add(self.nodes.saturating_sub(nodes_before));
                }
            }

            if self.aborted {
                return (best_move, best_score);
            }

            searched += 1;
            if score > best_score {
                best_score = score;
                best_move = mv;
                self.pv.update(0, mv);
                if score > alpha {
                    alpha = score;
                    if score >= beta {
                        break;
                    }
                }
            }
        }

        if excluded.is_empty() && !best_move.is_none() {
            let (bound, stored_mv) = if best_score >= beta {
                (Bound::Lower, best_move)
            } else if best_score > orig_alpha {
                (Bound::Exact, best_move)
            } else {
                (Bound::Upper, Move::NONE)
            };
            self.tt.store(
                pos.hash,
                stored_mv,
                best_score,
                raw_root_eval,
                depth as u8,
                bound,
                0,
                true,
            );
        }

        (best_move, best_score)
    }

    #[allow(clippy::too_many_arguments)]
    fn alphabeta(
        &mut self,
        pos: &mut Position,
        mut depth: i32,
        mut alpha: i32,
        beta: i32,
        ply: usize,
        null_moved: bool,
        pv_node: bool,
        cut_node: bool,
    ) -> i32 {
        self.pv.clear_ply(ply);

        if self.should_abort() {
            self.aborted = true;
            return 0;
        }

        if ply >= MAX_PLY - 1 {
            return self.evaluate_pos(pos, ply);
        }

        if ply > 0 {
            match pos.repetition_status(ply) {
                RepetitionKind::None => {}
                RepetitionKind::Draw => return self.draw_score(ply),
                RepetitionKind::PerpetualCheckBy(c) | RepetitionKind::PerpetualChaseBy(c) => {
                    return if c == pos.side {
                        -PERPETUAL_PENALTY
                    } else {
                        PERPETUAL_PENALTY
                    };
                }
            }
            if pos.halfmove_clock >= 120 {
                return self.draw_score(ply);
            }
        }

        let in_check = if ply > 0 {
            pos.in_check_current()
        } else {
            pos.is_in_check(pos.side)
        };
        if in_check && depth < 60 && ply < (self.root_depth * 2).min(MAX_PLY - 4) {
            depth += 1;
        }

        if depth <= 0 {
            return self.qsearch(pos, alpha, beta, ply, pv_node);
        }

        self.bump_node();
        if (ply as u32) > self.seldepth {
            self.seldepth = ply as u32;
        }

        // Mate-distance pruning
        let r_alpha = alpha.max(-MATE_SCORE + ply as i32);
        let r_beta = beta.min(MATE_SCORE - (ply as i32) - 1);
        if r_alpha >= r_beta {
            return r_alpha;
        }

        let singular_excluded = self.excluded_move[ply];

        // Transposition Table probe
        let mut tt_move = Move::NONE;
        let tt_hit = if singular_excluded.is_none() {
            self.tt.probe(pos.hash, ply)
        } else {
            None
        };
        if let Some(hit) = tt_hit {
            tt_move = hit.mv;
            if !pv_node && (hit.depth as i32) >= depth {
                match hit.bound {
                    Bound::Exact => return hit.score,
                    Bound::Lower if hit.score >= beta => return hit.score,
                    Bound::Upper if hit.score <= alpha => return hit.score,
                    _ => {}
                }
            }
        }

        // Internal Iterative Reduction when TT move is absent at high depth (PV or Cut nodes)
        if depth >= 4
            && tt_move.is_none()
            && !in_check
            && singular_excluded.is_none()
            && (pv_node || cut_node)
        {
            depth -= 1 + i32::from(depth >= 8 && !pv_node);
        }
        let tt_pv = pv_node || tt_hit.is_some_and(|h| h.tt_pv);

        let prev_info = if ply > 0 {
            self.prev_moves[ply - 1]
        } else {
            None
        };
        let prev2_info = if ply > 1 {
            self.prev_moves[ply - 2]
        } else {
            None
        };
        let cont = ContPlies {
            prev1: prev_info,
            prev2: prev2_info,
            prev3: if ply > 2 {
                self.prev_moves[ply - 3]
            } else {
                None
            },
            prev4: if ply > 3 {
                self.prev_moves[ply - 4]
            } else {
                None
            },
            prev6: if ply > 5 {
                self.prev_moves[ply - 6]
            } else {
                None
            },
        };

        let tt_eval = tt_hit
            .map(|h| h.static_eval as i32)
            .unwrap_or(EVAL_NONE_I32);
        let raw_static_eval = if in_check {
            EVAL_NONE_I32
        } else if tt_eval != EVAL_NONE_I32 {
            tt_eval
        } else {
            self.evaluate_pos(pos, ply)
        };
        let corrected_static_eval = if in_check {
            EVAL_NONE_I32
        } else {
            self.heuristics.correct_static_eval(
                pos,
                prev_info,
                prev2_info,
                raw_static_eval,
                self.params.corr_div,
            )
        };
        self.eval_stack[ply] = corrected_static_eval;

        let mut eval = corrected_static_eval;
        if !in_check {
            if let Some(hit) = tt_hit {
                if hit.score.abs() < PERPETUAL_PENALTY {
                    match hit.bound {
                        Bound::Exact => eval = hit.score,
                        Bound::Lower if hit.score > eval => eval = hit.score,
                        Bound::Upper if hit.score < eval => eval = hit.score,
                        _ => {}
                    }
                }
            }
        }

        let improving = if in_check {
            false
        } else if ply >= 2 && self.eval_stack[ply - 2] != EVAL_NONE_I32 {
            corrected_static_eval > self.eval_stack[ply - 2]
        } else if ply >= 4 && self.eval_stack[ply - 4] != EVAL_NONE_I32 {
            corrected_static_eval > self.eval_stack[ply - 4]
        } else {
            true
        };

        // Reverse Futility Pruning (with Improving margin; guard depth == 1 bare-king stalemate)
        if !pv_node
            && !in_check
            && singular_excluded.is_none()
            && depth <= 7
            && beta.abs() < MATE_THRESHOLD
            && (depth >= 2 || pos.has_attacking_material(pos.side))
        {
            let margin = self.params.rfp_depth_mul * depth
                - self.params.rfp_improving * i32::from(improving)
                + self.params.rfp_tt_pv * i32::from(tt_pv);
            if eval - margin >= beta {
                return eval;
            }
        }

        // Razoring into QSearch at shallow non-PV nodes
        if !pv_node
            && !in_check
            && singular_excluded.is_none()
            && depth <= 3
            && alpha.abs() < MATE_THRESHOLD
            && eval + self.params.razor_depth_mul * depth <= alpha
        {
            let q = self.qsearch(pos, alpha, alpha + 1, ply, false);
            if self.aborted {
                return 0;
            }
            if q <= alpha {
                return q;
            }
        }

        // Null Move Pruning (with verification at high depth to prevent endgame zugzwang errors)
        if !pv_node
            && !in_check
            && !null_moved
            && singular_excluded.is_none()
            && depth >= 3
            && eval >= beta
            && beta.abs() < MATE_THRESHOLD
            && pos.has_attacking_material(pos.side)
        {
            let r = 2 + depth / 3 + ((eval - beta) / self.params.nmp_eval_div.max(1)).clamp(0, 2);
            let null_undo = pos.make_null_move();
            self.tt.prefetch(pos.hash);
            self.push_nnue_null(ply);
            self.prev_moves[ply] = None;
            let score = -self.alphabeta(
                pos,
                depth - 1 - r,
                -beta,
                -beta + 1,
                ply + 1,
                true,
                false,
                !cut_node,
            );
            pos.unmake_null_move(null_undo);
            if self.aborted {
                return 0;
            }
            if score >= beta {
                if depth >= 12 {
                    let v =
                        self.alphabeta(pos, depth - r - 1, beta - 1, beta, ply, true, false, false);
                    if self.aborted {
                        return 0;
                    }
                    if v >= beta {
                        return if v >= MATE_THRESHOLD { beta } else { v };
                    }
                } else {
                    return if score >= MATE_THRESHOLD { beta } else { score };
                }
            }
        }

        // ProbCut: capture beating `beta + margin` verified at `depth - 4`
        if !pv_node
            && !in_check
            && singular_excluded.is_none()
            && depth >= 5
            && beta.abs() < MATE_THRESHOLD
        {
            let probcut_beta = (beta + self.params.probcut_margin
                - self.params.probcut_improving * i32::from(improving))
            .min(MATE_THRESHOLD - 1);
            let skip_probcut = tt_hit.is_some_and(|hit| {
                (hit.depth as i32) >= depth - 3
                    && hit.score < probcut_beta
                    && matches!(hit.bound, Bound::Upper | Bound::Exact)
            });
            if !skip_probcut {
                let mut pc_moves = MoveList::new();
                generate_pseudo_legal(pos, &mut pc_moves, true);
                let mut pc_scores = [0i32; MAX_MOVES];
                score_captures(pos, &pc_moves, &mut pc_scores, Move::NONE, self.heuristics);
                let pc_see_thresh = (probcut_beta - eval).max(1);
                for idx in 0..pc_moves.len {
                    pick_next(&mut pc_moves, &mut pc_scores, idx);
                    let mv = pc_moves.moves[idx];
                    if !see_ge(pos, mv, pc_see_thresh) {
                        continue;
                    }
                    let moved_piece = pos.piece_at(mv.from_sq()).expect("probcut moved piece");
                    let Some(undo) = pos.try_make_move_fast(mv, false) else {
                        continue;
                    };
                    self.tt.prefetch(pos.hash);
                    self.push_nnue_move(ply, moved_piece, mv.from_sq(), mv.to_sq(), undo.captured);
                    self.prev_moves[ply] = Some((moved_piece.index(), mv.to_sq().index()));
                    let mut pc_score =
                        -self.qsearch(pos, -probcut_beta, -probcut_beta + 1, ply + 1, false);
                    if !self.aborted && pc_score >= probcut_beta {
                        pc_score = -self.alphabeta(
                            pos,
                            depth - 4,
                            -probcut_beta,
                            -probcut_beta + 1,
                            ply + 1,
                            false,
                            false,
                            !cut_node,
                        );
                    }
                    pos.unmake_move(mv, undo);
                    if self.aborted {
                        return 0;
                    }
                    if pc_score >= probcut_beta {
                        self.tt.store(
                            pos.hash,
                            mv,
                            pc_score,
                            raw_static_eval,
                            (depth - 3) as u8,
                            Bound::Lower,
                            ply,
                            tt_pv,
                        );
                        return pc_score;
                    }
                }
            }
        }

        let tt_is_cap = !tt_move.is_none() && tt_move.is_capture() && pos.is_pseudo_legal(tt_move);
        let mut picker = MovePicker::new(
            tt_move,
            singular_excluded,
            self.heuristics,
            ply,
            cont,
            in_check,
        );

        let orig_alpha = alpha;
        let mut best_score = -INF_SCORE;
        let mut best_move = Move::NONE;
        let mut legal_count = 0usize;
        let mut quiet_tried = [Move::NONE; MAX_MOVES];
        let mut quiet_pieces = [0usize; MAX_MOVES];
        let mut quiet_froms = [0usize; MAX_MOVES];
        let mut quiet_len = 0usize;
        let mut caps_tried = [(0usize, 0usize, 0usize); MAX_MOVES];
        let mut cap_len = 0usize;
        self.cutoff_cnt[ply + 1] = 0;

        while let Some((mv, mv_score)) = picker.next(pos, self.heuristics) {
            if mv == singular_excluded {
                continue;
            }
            let moved_piece = pos.piece_at(mv.from_sq()).expect("moved piece");
            let victim_kind = pos.piece_at(mv.to_sq()).map(|p| p.kind());
            let is_cap = victim_kind.is_some();
            let (cap_hist, quiet_hist) = if !in_check {
                if let Some(vk) = victim_kind {
                    (
                        self.heuristics.cap_history[moved_piece.index()][mv.to_sq().index()]
                            [vk.index()],
                        0,
                    )
                } else {
                    (
                        0,
                        self.heuristics.quiet_history_score(
                            pos.struct_hash,
                            moved_piece.index(),
                            mv.from_sq().index(),
                            mv.to_sq().index(),
                            picker.opp_threats().unwrap_or(Bitboard::EMPTY),
                            cont,
                        ),
                    )
                }
            } else {
                (0, 0)
            };
            let can_prune = !pv_node
                && !in_check
                && legal_count > 0
                && best_score > -MATE_THRESHOLD
                && mv != tt_move;

            // Pre-compute SEE pruning condition before mutating board state (`pos` untouched).
            let mut prune_move = false;
            if can_prune {
                if is_cap {
                    prune_move = depth <= 5
                        && !see_ge(pos, mv, -self.params.cap_see_mul * depth - cap_hist / 64);
                } else if mv_score < 700_000 {
                    let lmp = depth <= 7
                        && (quiet_len as i32) >= (3 + depth * depth) / (2 - i32::from(improving));
                    let fp = depth <= 6
                        && alpha.abs() < MATE_THRESHOLD
                        && eval + self.params.fp_base + self.params.fp_depth_mul * depth <= alpha;
                    let hp = depth <= 3 && quiet_hist < -self.params.hp_depth_mul * depth;
                    prune_move = lmp
                        || fp
                        || hp
                        || (depth <= 4
                            && !see_ge(pos, mv, -self.params.quiet_see_mul * depth * depth));
                }
            }

            if prune_move && !pos.is_legal_and_gives_check(mv) {
                continue;
            }
            let Some(mut undo) = pos.try_make_move_fast(mv, in_check) else {
                continue;
            };
            self.tt.prefetch(pos.hash);
            let gives_check = if prune_move {
                true
            } else if is_cap {
                false
            } else {
                pos.last_move_gave_check()
            };

            // Singular Extension verification for TT move at deep nodes
            let mut extension = 0i32;
            if mv == tt_move
                && singular_excluded.is_none()
                && depth >= 6
                && ply > 0
                && ply < (self.root_depth * 2).min(MAX_PLY - 4)
                && !in_check
            {
                if let Some(hit) = tt_hit {
                    if (hit.depth as i32) + 3 >= depth
                        && matches!(hit.bound, Bound::Lower | Bound::Exact)
                        && hit.score.abs() < MATE_THRESHOLD
                    {
                        let s_beta = (hit.score - (self.params.se_beta_x10 * depth) / 10)
                            .max(-MATE_THRESHOLD + 1);
                        let s_depth = (depth - 1) / 2;
                        pos.unmake_move(mv, undo);
                        self.excluded_move[ply] = mv;
                        let s_score = self.alphabeta(
                            pos,
                            s_depth,
                            s_beta - 1,
                            s_beta,
                            ply,
                            true,
                            false,
                            cut_node,
                        );
                        self.excluded_move[ply] = Move::NONE;
                        if self.aborted {
                            return 0;
                        }
                        if s_score < s_beta {
                            extension = if !pv_node
                                && s_score < s_beta - self.params.se_double_margin
                                && depth < 14
                            {
                                2
                            } else {
                                1
                            };
                        } else if s_beta >= beta && s_score >= beta {
                            // Multi-cut: check BEFORE re-making `mv` so returning leaves `pos` intact.
                            return s_score;
                        } else if hit.score >= beta {
                            extension = -2;
                        } else if cut_node {
                            extension = -1;
                        }
                        undo = pos.make_move(mv);
                    }
                }
            }

            legal_count += 1;
            self.tt.prefetch(pos.hash);
            self.prev_moves[ply] = Some((moved_piece.index(), mv.to_sq().index()));
            self.push_nnue_move(ply, moved_piece, mv.from_sq(), mv.to_sq(), undo.captured);
            let new_depth = depth - 1 + extension;

            let score = if legal_count == 1 {
                -self.alphabeta(
                    pos,
                    new_depth,
                    -beta,
                    -alpha,
                    ply + 1,
                    false,
                    pv_node,
                    if pv_node { false } else { !cut_node },
                )
            } else {
                let mut reduction = 0;
                if depth >= 3
                    && legal_count > 2
                    && !in_check
                    && !is_cap
                    && (!gives_check || (!pv_node && quiet_hist < -1024))
                {
                    let mut r_fp = self.lmr[depth.min(63) as usize][legal_count.min(63)];
                    if tt_pv {
                        r_fp -= 1024 + 256 * i32::from(pv_node);
                    }
                    if !improving {
                        r_fp += 768;
                    }
                    if cut_node {
                        r_fp += 1152;
                    }
                    if tt_is_cap {
                        r_fp += 896;
                    }
                    if self.cutoff_cnt[ply + 1] >= 3 {
                        r_fp += 960;
                    }
                    if mv_score >= 700_000 {
                        r_fp -= 896;
                    }
                    if let Some(threats) = picker.opp_threats() {
                        if piece_see_value(moved_piece.kind()) >= 300
                            && threats.contains(mv.from_sq())
                            && !threats.contains(mv.to_sq())
                        {
                            r_fp -= 896;
                        }
                    }
                    r_fp -= ((quiet_hist as i64 * 1024) / (self.params.lmr_hist_div.max(1) as i64))
                        .clamp(-2304, 2304) as i32;
                    if gives_check {
                        r_fp /= 2;
                    }
                    reduction = ((r_fp + 512) >> 10).clamp(0, (new_depth - 1).max(0));
                } else if is_cap
                    && mv_score < 0
                    && depth >= 3
                    && legal_count > 2
                    && !in_check
                    && !gives_check
                    && !pv_node
                {
                    let mut r_fp = self.lmr[depth.min(63) as usize][legal_count.min(63)] / 2;
                    if cut_node {
                        r_fp += 1024;
                    }
                    r_fp -= ((cap_hist as i64 * 1024) / 8_192).clamp(-1024, 1024) as i32;
                    reduction = ((r_fp + 512) >> 10).clamp(0, (new_depth - 1).max(0));
                }

                let mut s = -self.alphabeta(
                    pos,
                    new_depth - reduction,
                    -alpha - 1,
                    -alpha,
                    ply + 1,
                    false,
                    false,
                    true,
                );
                if !self.aborted && reduction > 0 && s > alpha {
                    let do_deeper = s > best_score + self.params.lmr_deeper_base + 2 * new_depth;
                    let do_shallower = s < best_score + new_depth;
                    let research_depth =
                        (new_depth + i32::from(do_deeper) - i32::from(do_shallower)).max(1);
                    s = -self.alphabeta(
                        pos,
                        research_depth,
                        -alpha - 1,
                        -alpha,
                        ply + 1,
                        false,
                        false,
                        !cut_node,
                    );
                }
                if !self.aborted && s > alpha && s < beta {
                    s = -self.alphabeta(
                        pos,
                        new_depth,
                        -beta,
                        -alpha,
                        ply + 1,
                        false,
                        pv_node,
                        false,
                    );
                }
                s
            };

            pos.unmake_move(mv, undo);
            if self.aborted {
                return 0;
            }

            if let Some(vk) = victim_kind {
                if cap_len < MAX_MOVES {
                    caps_tried[cap_len] = (moved_piece.index(), mv.to_sq().index(), vk.index());
                    cap_len += 1;
                }
            } else if quiet_len < MAX_MOVES {
                quiet_tried[quiet_len] = mv;
                quiet_pieces[quiet_len] = moved_piece.index();
                quiet_froms[quiet_len] = mv.from_sq().index();
                quiet_len += 1;
            }

            if score > best_score {
                best_score = score;
                best_move = mv;
                if score > alpha {
                    alpha = score;
                    if pv_node {
                        self.pv.update(ply, mv);
                    }
                    if score >= beta {
                        self.cutoff_cnt[ply] = self.cutoff_cnt[ply].saturating_add(1);
                        let bonus = (240 * depth - 160).clamp(32, 2560);
                        if let Some(vk) = victim_kind {
                            self.heuristics.update_capture_history(
                                moved_piece.index(),
                                mv.to_sq().index(),
                                vk.index(),
                                bonus,
                            );
                            for &(cp, cto, cvk) in caps_tried.iter().take(cap_len.saturating_sub(1))
                            {
                                self.heuristics.update_capture_history(cp, cto, cvk, -bonus);
                            }
                        } else {
                            let threats = picker.ensure_opp_threats(pos);
                            self.heuristics.record_killer(ply, mv);
                            self.heuristics.update_quiet_history(
                                pos.struct_hash,
                                cont,
                                moved_piece.index(),
                                mv.from_sq().index(),
                                mv.to_sq().index(),
                                threats,
                                bonus,
                            );
                            self.heuristics.update_low_ply_history(
                                ply,
                                moved_piece.index(),
                                mv.to_sq().index(),
                                bonus,
                            );
                            for q in 0..(quiet_len.saturating_sub(1)) {
                                self.heuristics.update_quiet_history(
                                    pos.struct_hash,
                                    cont,
                                    quiet_pieces[q],
                                    quiet_froms[q],
                                    quiet_tried[q].to_sq().index(),
                                    threats,
                                    -bonus,
                                );
                                self.heuristics.update_low_ply_history(
                                    ply,
                                    quiet_pieces[q],
                                    quiet_tried[q].to_sq().index(),
                                    -bonus,
                                );
                            }
                            for &(cp, cto, cvk) in caps_tried.iter().take(cap_len) {
                                self.heuristics
                                    .update_capture_history(cp, cto, cvk, -bonus / 2);
                            }
                            if let Some((pp, pt)) = prev_info {
                                self.heuristics.record_countermove(pp, pt, mv);
                            }
                        }
                        break;
                    }
                }
            }
        }

        // Xiangqi: 0 legal moves (both checkmate and stalemate) is a loss!
        if legal_count == 0 {
            if !singular_excluded.is_none() {
                return alpha;
            }
            return -MATE_SCORE + ply as i32;
        }

        if singular_excluded.is_none() {
            if !in_check
                && raw_static_eval != EVAL_NONE_I32
                && best_score.abs() < PERPETUAL_PENALTY
                && (best_move.is_none() || pos.piece_at(best_move.to_sq()).is_none())
                && ((best_score >= beta && best_score > corrected_static_eval)
                    || (best_score <= orig_alpha && best_score < corrected_static_eval)
                    || (best_score > orig_alpha && best_score < beta))
            {
                self.heuristics.update_correction(
                    pos,
                    prev_info,
                    prev2_info,
                    depth,
                    best_score - corrected_static_eval,
                );
            }
            let (bound, stored_mv) = if best_score >= beta {
                (Bound::Lower, best_move)
            } else if best_score > orig_alpha {
                (Bound::Exact, best_move)
            } else {
                (Bound::Upper, Move::NONE)
            };
            self.tt.store(
                pos.hash,
                stored_mv,
                best_score,
                raw_static_eval,
                depth as u8,
                bound,
                ply,
                tt_pv,
            );
        }
        best_score
    }

    fn qsearch(
        &mut self,
        pos: &mut Position,
        mut alpha: i32,
        beta: i32,
        ply: usize,
        pv_node: bool,
    ) -> i32 {
        if self.should_abort() {
            self.aborted = true;
            return 0;
        }

        if ply >= MAX_PLY - 1 {
            return self.evaluate_pos(pos, ply);
        }

        if ply > 0 {
            match pos.repetition_status(ply) {
                RepetitionKind::None => {}
                RepetitionKind::Draw => return self.draw_score(ply),
                RepetitionKind::PerpetualCheckBy(c) | RepetitionKind::PerpetualChaseBy(c) => {
                    return if c == pos.side {
                        -PERPETUAL_PENALTY
                    } else {
                        PERPETUAL_PENALTY
                    };
                }
            }
            if pos.halfmove_clock >= 120 {
                return self.draw_score(ply);
            }
        }

        self.bump_node();
        if (ply as u32) > self.seldepth {
            self.seldepth = ply as u32;
        }

        let orig_alpha = alpha;
        let tt_hit = self.tt.probe(pos.hash, ply);
        let tt_move = tt_hit.map(|h| h.mv).unwrap_or(Move::NONE);
        let q_tt_pv = pv_node || tt_hit.is_some_and(|h| h.tt_pv);
        if !pv_node {
            if let Some(hit) = tt_hit {
                match hit.bound {
                    Bound::Exact => return hit.score,
                    Bound::Lower if hit.score >= beta => return hit.score,
                    Bound::Upper if hit.score <= alpha => return hit.score,
                    _ => {}
                }
            }
        }

        let in_check = if ply > 0 {
            pos.in_check_current()
        } else {
            pos.is_in_check(pos.side)
        };
        let prev1 = if ply > 0 {
            self.prev_moves[ply - 1]
        } else {
            None
        };
        let prev2 = if ply > 1 {
            self.prev_moves[ply - 2]
        } else {
            None
        };
        let (raw_static_eval, stand_pat) = if in_check {
            (EVAL_NONE_I32, EVAL_NONE_I32)
        } else {
            if pos.bb_colors[pos.side.index()].count() <= 5 && !pos.has_any_legal_move() {
                return -MATE_SCORE + ply as i32;
            }
            let tt_eval = tt_hit
                .map(|h| h.static_eval as i32)
                .unwrap_or(EVAL_NONE_I32);
            let raw_eval = if tt_eval != EVAL_NONE_I32 {
                tt_eval
            } else {
                self.evaluate_pos(pos, ply)
            };
            let eval = self.heuristics.correct_static_eval(
                pos,
                prev1,
                prev2,
                raw_eval,
                self.params.corr_div,
            );
            if eval >= beta {
                return eval;
            }
            if eval > alpha {
                alpha = eval;
            }
            (raw_eval, eval)
        };

        let mut best_score = if in_check { -INF_SCORE } else { stand_pat };
        let mut best_move = Move::NONE;
        let mut legal_count = 0usize;

        let try_qsearch_tt = !tt_move.is_none()
            && (in_check || tt_move.is_capture())
            && pos.is_pseudo_legal(tt_move);
        if try_qsearch_tt {
            if let Some(score) =
                self.eval_qsearch_move(pos, tt_move, alpha, beta, ply, pv_node, in_check)
            {
                if self.aborted {
                    return 0;
                }
                legal_count += 1;
                if score > best_score {
                    best_score = score;
                    best_move = tt_move;
                    if score > alpha {
                        alpha = score;
                        if score >= beta {
                            self.tt.store(
                                pos.hash,
                                best_move,
                                score,
                                raw_static_eval,
                                0,
                                Bound::Lower,
                                ply,
                                q_tt_pv,
                            );
                            return score;
                        }
                    }
                }
            }
        }

        let mut moves = MoveList::new();
        if in_check {
            generate_pseudo_legal_evasions(pos, &mut moves);
        } else {
            generate_pseudo_legal(pos, &mut moves, true);
        }
        let mut scores = [0i32; MAX_MOVES];
        score_captures(
            pos,
            &moves,
            &mut scores,
            if try_qsearch_tt { Move::NONE } else { tt_move },
            self.heuristics,
        );
        if in_check {
            let skip_tt = if try_qsearch_tt { Move::NONE } else { tt_move };
            for (&mv, score_slot) in moves.as_slice().iter().zip(scores.iter_mut()) {
                if !mv.is_capture() && mv != skip_tt {
                    if let Some(mover) = pos.piece_at(mv.from_sq()) {
                        *score_slot =
                            self.heuristics.history[mover.index()][mv.to_sq().index()][0][0] as i32;
                    }
                }
            }
        }

        for i in 0..moves.len {
            pick_next(&mut moves, &mut scores, i);
            let mv = moves.moves[i];
            if try_qsearch_tt && mv == tt_move {
                continue;
            }

            if !in_check && mv != tt_move {
                if let Some(victim) = pos.piece_at(mv.to_sq()) {
                    let delta = piece_see_value(victim.kind()) + self.params.qsearch_delta;
                    if stand_pat + delta < alpha {
                        continue;
                    }
                    if !see_ge(pos, mv, 0) {
                        continue;
                    }
                }
            }

            let Some(score) = self.eval_qsearch_move(pos, mv, alpha, beta, ply, pv_node, in_check)
            else {
                continue;
            };
            legal_count += 1;
            if self.aborted {
                return 0;
            }
            if score > best_score {
                best_score = score;
                best_move = mv;
                if score > alpha {
                    alpha = score;
                    if score >= beta {
                        self.tt.store(
                            pos.hash,
                            best_move,
                            score,
                            raw_static_eval,
                            0,
                            Bound::Lower,
                            ply,
                            q_tt_pv,
                        );
                        return score;
                    }
                }
            }
        }

        if in_check && legal_count == 0 {
            return -MATE_SCORE + ply as i32;
        }
        let (bound, stored_mv) = if best_score > orig_alpha {
            (Bound::Exact, best_move)
        } else {
            (Bound::Upper, Move::NONE)
        };
        self.tt.store(
            pos.hash,
            stored_mv,
            best_score,
            raw_static_eval,
            0,
            bound,
            ply,
            q_tt_pv,
        );
        best_score
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn eval_qsearch_move(
        &mut self,
        pos: &mut Position,
        mv: Move,
        alpha: i32,
        beta: i32,
        ply: usize,
        pv_node: bool,
        in_check: bool,
    ) -> Option<i32> {
        let moved_piece = pos.piece_at(mv.from_sq()).expect("qsearch moved piece");
        let undo = pos.try_make_move_fast(mv, in_check)?;
        self.tt.prefetch(pos.hash);
        self.push_nnue_move(ply, moved_piece, mv.from_sq(), mv.to_sq(), undo.captured);
        self.prev_moves[ply] = Some((moved_piece.index(), mv.to_sq().index()));
        let score = -self.qsearch(pos, -beta, -alpha, ply + 1, pv_node);
        pos.unmake_move(mv, undo);
        Some(score)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pure_nnue_search_uses_incremental_stack_single_and_smp() {
        let weights = Arc::new(NnueWeights::new_deterministic_test());
        let mut engine = SearchEngine::new(SearchConfig {
            hash_mb: 16,
            threads: 2,
            ..SearchConfig::default()
        });
        engine.custom_nnue = Some(Arc::clone(&weights));

        let pos = Position::from_fen(
            "r1bakab1r/9/1cn2nc2/p1p1p1p1p/9/2P6/P3P1P1P/1C2C1N2/9/RNBAKABR1 b - - 1 2",
        )
        .unwrap();
        let expected_static = weights.evaluate_position(&pos);
        assert_eq!(engine.evaluate_position(&pos), expected_static);
        assert!(engine.explain_position(&pos).starts_with("mode=nnue "));

        let stop = Arc::new(AtomicBool::new(false));
        let outcome = engine.search(
            &pos,
            &SearchLimits {
                depth: Some(4),
                ..SearchLimits::default()
            },
            &stop,
            |_| {},
        );
        assert!(!outcome.bestmove.is_none());
        assert!(outcome.nodes > 0);
    }

    #[test]
    fn lazy_accumulator_matches_refresh_across_null_capture_and_king_moves() {
        let w = NnueWeights::new_deterministic_test();
        let mut pos = Position::from_fen("3ak4/9/2p6/9/9/4P4/9/2R6/9/4K4 w - - 0 1").unwrap();
        let tt = TranspositionTable::new(1);
        let tm = TimeManager::new(
            &SearchLimits {
                depth: Some(1),
                ..SearchLimits::default()
            },
            pos.side,
            1,
            None,
        );
        let stop = AtomicBool::new(false);
        let mut state = WorkerState::new();
        prepare_acc_stack(&pos, Some(&w), &mut state);

        let def_params = SearchParams::default();
        let def_lmr = def_params.build_lmr_table_fp();
        let mut worker = SearchWorker {
            tt: &tt,
            heuristics: &mut state.heuristics,
            active_nnue: Some(&w),
            acc_stack: &mut state.acc_stack,
            finny: Some(&mut *state.finny),
            small_acc_stack: &mut state.small_acc_stack,
            small_finny: None,
            lmr: &def_lmr,
            params: def_params,
            contempt: 0,
            tm: &tm,
            stop_flag: &stop,
            helper_stop: None,
            shared_nodes: None,
            unflushed_nodes: 0,
            root_depth: 1,
            pv: PvTable::new(),
            nodes: 0,
            seldepth: 0,
            aborted: false,
            allow_abort: false,
            prev_moves: [None; MAX_PLY],
            eval_stack: [EVAL_NONE_I32; MAX_PLY],
            excluded_move: [Move::NONE; MAX_PLY],
            cutoff_cnt: [0; MAX_PLY + 2],
            root_move_nodes: [0; MAX_MOVES],
        };

        // Ply 0 -> 1 (capture), 1 -> 2 (Black King cross mirror), 2 -> 3 (null), 3 -> 4 (Red King cross)
        let uci_moves = ["c2c7", "e9f9", "null", "e0d0", "f9f8", "d0d1"];
        let mut undos: Vec<(Option<Move>, crate::position::UndoInfo)> = Vec::new();
        for (ply, &m_str) in uci_moves.iter().enumerate() {
            if m_str == "null" {
                let undo = pos.make_null_move();
                worker.push_nnue_null(ply);
                undos.push((None, undo));
            } else {
                let parsed = Move::from_uci(m_str).unwrap();
                let moved = pos.piece_at(parsed.from_sq()).unwrap();
                let undo = pos.make_move(Move::new(
                    parsed.from_sq(),
                    parsed.to_sq(),
                    pos.piece_at(parsed.to_sq()).is_some(),
                ));
                worker.push_nnue_move(ply, moved, parsed.from_sq(), parsed.to_sq(), undo.captured);
                undos.push((
                    Some(Move::new(parsed.from_sq(), parsed.to_sq(), false)),
                    undo,
                ));
            }
        }

        // Skip evaluating plies 1..=5, evaluate lazily directly at ply 6 and assert bit-exact match
        let ply = uci_moves.len();
        worker.ensure_nnue_computed(&pos, ply, &w);
        let mut fresh = NnueAccumulator::zeroed();
        fresh.refresh(&pos, &w);
        assert_eq!(worker.acc_stack[ply].acc, fresh);
        assert_eq!(
            w.evaluate_accumulator(
                &worker.acc_stack[ply].acc,
                pos.side,
                pos.occ.count() as usize
            ),
            w.evaluate_position(&pos)
        );
        assert_eq!(
            worker.evaluate_pos(&pos, ply),
            HceEvaluator::evaluate_position(&pos, Some(&w))
        );

        // Unwind to ply 2 (before null/king moves) and branch cleanly with a quiet move
        while undos.len() > 2 {
            let (mv_opt, undo) = undos.pop().unwrap();
            match mv_opt {
                Some(mv) => pos.unmake_move(mv, undo),
                None => pos.unmake_null_move(undo),
            }
        }
        let branch_mv = Move::from_uci("c7d7").unwrap();
        let moved = pos.piece_at(branch_mv.from_sq()).unwrap();
        let undo = pos.make_move(branch_mv);
        worker.push_nnue_move(
            2,
            moved,
            branch_mv.from_sq(),
            branch_mv.to_sq(),
            undo.captured,
        );
        worker.ensure_nnue_computed(&pos, 3, &w);
        fresh.refresh(&pos, &w);
        assert_eq!(worker.acc_stack[3].acc, fresh);
        pos.unmake_move(branch_mv, undo);
    }

    #[test]
    fn smp_voting_prefers_weighted_majority_and_shortest_mate() {
        let mv_a = Move::from_uci("h2e2").unwrap();
        let mv_b = Move::from_uci("b2e2").unwrap();
        let mut line = SearchLine {
            multipv: 1,
            depth: 10,
            seldepth: 14,
            score_cp: 40,
            mate_in: None,
            wdl: (200, 650, 150),
            nodes: 1000,
            nps: 100_000,
            hashfull: 1,
            time_ms: 10,
            pv: vec![mv_a],
        };
        let mut emitted = Vec::new();
        vote_smp_best_line(
            &mut line,
            vec![
                HelperResult {
                    best_move: mv_b,
                    score_cp: 45,
                    depth: 10,
                    pv: vec![mv_b],
                },
                HelperResult {
                    best_move: mv_b,
                    score_cp: 42,
                    depth: 11,
                    pv: vec![mv_b],
                },
            ],
            32,
            &mut |l| emitted.push(l.pv[0]),
        );
        assert_eq!(line.pv[0], mv_b);
        assert_eq!(line.depth, 11);
        assert_eq!(emitted, vec![mv_b]);

        // Shortest mate overrides weighted heuristic votes
        let mv_mate = Move::from_uci("c3c4").unwrap();
        vote_smp_best_line(
            &mut line,
            vec![HelperResult {
                best_move: mv_mate,
                score_cp: MATE_SCORE - 3,
                depth: 9,
                pv: vec![mv_mate],
            }],
            32,
            &mut |_| {},
        );
        assert_eq!(line.pv[0], mv_mate);
        assert_eq!(line.mate_in, Some(2));
    }

    #[test]
    fn worker_pool_smp_search_and_drop_lifecycle() {
        let weights = Arc::new(NnueWeights::new_deterministic_test());
        let mut engine = SearchEngine::new(SearchConfig {
            hash_mb: 16,
            threads: 1,
            ..SearchConfig::default()
        });
        engine.set_nnue_weights(Some(weights));
        let pos = Position::startpos();
        let stop = Arc::new(AtomicBool::new(false));
        let limits = SearchLimits {
            depth: Some(4),
            ..SearchLimits::default()
        };

        for t in [1usize, 4, 2, 8, 1] {
            engine.config.threads = t;
            if t == 2 {
                engine.clear_hash();
            }
            let out = engine.search(&pos, &limits, &stop, |_| {});
            assert!(!out.bestmove.is_none());
            assert!(out.nodes > 0);
        }
    }
}
