//! Unified in-process engine host (`EmbeddedEngineHost`).
//!
//! Replaces child-process stdin/stdout pipes for desktop (Tauri) and native app hosts
//! with a zero-IPC, strongly-typed asynchronous worker session. On `wasm32` targets,
//! provides a synchronous `LocalEngineSession` with the same configuration and analysis API.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::explain::{MoveReview, PositionReport};
use crate::position::Position;
use crate::search::{
    SearchConfig, SearchEngine, SearchLimits, SearchLine, SearchOutcome, MAX_UCI_ELO, MIN_UCI_ELO,
};
use crate::types::Move;

/// Runtime configuration updates accepted by `EmbeddedEngineHost` and `LocalEngineSession`.
#[derive(Clone, Debug)]
pub enum EngineOptionUpdate {
    HashMb(usize),
    Threads(usize),
    MultiPv(u32),
    SkillLevel(u8),
    LimitStrength(bool),
    UciElo(u16),
    MoveOverheadMs(u64),
    UseNnue(bool),
    EvalFile(String),
    EvalBytes(Arc<[u8]>),
    OwnBook(bool),
    BookFile(String),
    BookBytes(Arc<[u8]>),
    BookVariety(u8),
    TablebasePath(String),
    TablebaseBytes(Arc<[u8]>),
    LoadPackBytes { data: Arc<[u8]>, key: [u8; 32] },
    AddTablebasePackBytes { data: Arc<[u8]>, key: [u8; 32] },
    Contempt(i32),
    ShowWdl(bool),
    ClearHash,
}

fn apply_option_to_engine(
    engine: &mut SearchEngine,
    opt: EngineOptionUpdate,
) -> Result<(), String> {
    match opt {
        EngineOptionUpdate::HashMb(mb) => engine.set_hash_mb(mb),
        EngineOptionUpdate::Threads(t) => engine.config.threads = t.clamp(1, 64),
        EngineOptionUpdate::MultiPv(n) => engine.config.multipv = n.clamp(1, 10),
        EngineOptionUpdate::SkillLevel(s) => engine.config.skill_level = s.min(20),
        EngineOptionUpdate::LimitStrength(flag) => engine.config.limit_strength = flag,
        EngineOptionUpdate::UciElo(elo) => {
            engine.config.uci_elo = elo.clamp(MIN_UCI_ELO, MAX_UCI_ELO);
        }
        EngineOptionUpdate::MoveOverheadMs(ms) => {
            engine.config.move_overhead_ms = ms.min(2000);
        }
        EngineOptionUpdate::UseNnue(flag) => engine.config.use_nnue = flag,
        EngineOptionUpdate::EvalFile(path) => engine.load_nnue_file(&path)?,
        EngineOptionUpdate::EvalBytes(bytes) => engine.load_nnue_bytes(&bytes)?,
        EngineOptionUpdate::OwnBook(flag) => engine.config.own_book = flag,
        EngineOptionUpdate::BookFile(path) => engine.load_book_file(&path)?,
        EngineOptionUpdate::BookBytes(bytes) => engine.load_book_bytes(bytes)?,
        EngineOptionUpdate::BookVariety(v) => engine.config.book_variety = v.min(100),
        EngineOptionUpdate::TablebasePath(path) => engine.load_tablebase_path(&path)?,
        EngineOptionUpdate::TablebaseBytes(bytes) => engine.load_tablebase_bytes(bytes)?,
        EngineOptionUpdate::LoadPackBytes { data, key } => {
            engine.load_xqpack_bytes(&data, &key)?;
        }
        EngineOptionUpdate::AddTablebasePackBytes { data, key } => {
            let (hdr, plain) = crate::pack::unpack_asset(&data, &key)?;
            if hdr.asset_kind != crate::pack::PackAssetKind::Tablebase {
                return Err(format!(
                    "xqpack asset kind mismatch: expected tb, got {}",
                    hdr.asset_kind.name()
                ));
            }
            engine.add_tablebase_bytes(Arc::from(plain.as_slice()))?;
        }
        EngineOptionUpdate::Contempt(c) => engine.config.contempt = c.clamp(-100, 100),
        EngineOptionUpdate::ShowWdl(flag) => engine.config.show_wdl = flag,
        EngineOptionUpdate::ClearHash => engine.clear_hash(),
    }
    Ok(())
}

/// Single-threaded in-process engine session (usable on all targets including `wasm32`).
pub struct LocalEngineSession {
    engine: SearchEngine,
    stop_flag: Arc<AtomicBool>,
}

impl LocalEngineSession {
    pub fn new(config: SearchConfig) -> Self {
        Self {
            engine: SearchEngine::new(config),
            stop_flag: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn apply_option(&mut self, opt: EngineOptionUpdate) -> Result<(), String> {
        apply_option_to_engine(&mut self.engine, opt)
    }

    pub fn new_game(&mut self) {
        self.engine.clear_hash();
    }

    pub fn search<F>(&mut self, pos: &Position, limits: &SearchLimits, on_line: F) -> SearchOutcome
    where
        F: FnMut(&SearchLine),
    {
        self.stop_flag.store(false, Ordering::SeqCst);
        self.engine.search(pos, limits, &self.stop_flag, on_line)
    }

    /// Runs a search that can be cancelled from another thread through `stop_flag`.
    ///
    /// The caller owns the flag lifecycle: clear it before starting a new search. This is the
    /// path used by the wasm ABI (`xiangqix_wasm_request_stop`), where a host thread can abort an
    /// in-flight search; on a single-threaded worker it degenerates to an ordinary search.
    pub fn search_with_stop<F>(
        &mut self,
        pos: &Position,
        limits: &SearchLimits,
        stop_flag: Arc<AtomicBool>,
        on_line: F,
    ) -> SearchOutcome
    where
        F: FnMut(&SearchLine),
    {
        self.engine.search(pos, limits, &stop_flag, on_line)
    }

    /// True when NNUE weights are loaded *and* enabled in the current configuration.
    pub fn nnue_active(&self) -> bool {
        self.engine.active_nnue().is_some()
    }

    pub fn evaluate(&self, pos: &Position) -> i32 {
        self.engine.evaluate_position(pos)
    }

    pub fn explain_position(&self, pos: &Position) -> PositionReport {
        self.engine.analyze_position_report(pos)
    }

    pub fn review_move(
        &mut self,
        pos: &Position,
        played: Move,
        limits: &SearchLimits,
    ) -> Result<MoveReview, String> {
        self.engine.review_move(pos, played, limits)
    }

    pub fn config(&self) -> &SearchConfig {
        &self.engine.config
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod threaded {
    use super::*;
    use std::sync::{mpsc, Mutex};
    use std::thread::{self, JoinHandle};

    type LineCallback = Box<dyn FnMut(&SearchLine) + Send + 'static>;
    type DoneCallback = Box<dyn FnOnce(SearchOutcome) + Send + 'static>;

    enum HostCmd {
        ApplyOption(EngineOptionUpdate, mpsc::Sender<Result<(), String>>),
        Search {
            pos: Box<Position>,
            limits: SearchLimits,
            stop_flag: Arc<AtomicBool>,
            ponder_flag: Option<Arc<AtomicBool>>,
            on_line: LineCallback,
            on_done: DoneCallback,
        },
        Eval(Box<Position>, mpsc::Sender<i32>),
        ExplainPosition(Box<Position>, mpsc::Sender<PositionReport>),
        ReviewMove {
            pos: Box<Position>,
            played: Move,
            limits: SearchLimits,
            reply: mpsc::Sender<Result<MoveReview, String>>,
        },
        NewGame,
        ReleaseWorkers,
        Sync(mpsc::Sender<()>),
        Shutdown,
    }

    /// Lock-free cancellation/ponder handle for an in-flight `EmbeddedEngineHost` search.
    #[derive(Clone)]
    pub struct SearchHandle {
        stop_flag: Arc<AtomicBool>,
        ponder_flag: Option<Arc<AtomicBool>>,
    }

    impl SearchHandle {
        pub fn stop(&self) {
            if let Some(pf) = &self.ponder_flag {
                pf.store(false, Ordering::SeqCst);
            }
            self.stop_flag.store(true, Ordering::SeqCst);
        }

        pub fn ponderhit(&self) {
            if let Some(pf) = &self.ponder_flag {
                pf.store(false, Ordering::SeqCst);
            }
        }
    }

    /// Asynchronous in-process engine host backed by a dedicated worker thread.
    ///
    /// Thread-safe and safe to wrap in `Arc<EmbeddedEngineHost>` for Tauri/native backends.
    pub struct EmbeddedEngineHost {
        tx: Mutex<Option<mpsc::Sender<HostCmd>>>,
        active_search: Mutex<Option<SearchHandle>>,
        worker: Mutex<Option<JoinHandle<()>>>,
    }

    impl EmbeddedEngineHost {
        pub fn start(config: SearchConfig) -> Self {
            let (tx, rx) = mpsc::channel::<HostCmd>();
            let worker = thread::Builder::new()
                .name("xiangqix-embedded-host".to_string())
                .spawn(move || {
                    crate::search::alphabeta::lower_current_thread_priority();
                    let mut engine = SearchEngine::new(config);
                    while let Ok(cmd) = rx.recv() {
                        match cmd {
                            HostCmd::ApplyOption(opt, reply) => {
                                let res = apply_option_to_engine(&mut engine, opt);
                                let _ = reply.send(res);
                            }
                            HostCmd::Search {
                                pos,
                                limits,
                                stop_flag,
                                ponder_flag,
                                mut on_line,
                                on_done,
                            } => {
                                let outcome = engine.search_with_ponder(
                                    &pos,
                                    &limits,
                                    &stop_flag,
                                    ponder_flag,
                                    |line| on_line(line),
                                );
                                on_done(outcome);
                            }
                            HostCmd::Eval(pos, reply) => {
                                let _ = reply.send(engine.evaluate_position(&pos));
                            }
                            HostCmd::ExplainPosition(pos, reply) => {
                                let _ = reply.send(engine.analyze_position_report(&pos));
                            }
                            HostCmd::ReviewMove {
                                pos,
                                played,
                                limits,
                                reply,
                            } => {
                                let res = engine.review_move(&pos, played, &limits);
                                let _ = reply.send(res);
                            }
                            HostCmd::NewGame => engine.clear_hash(),
                            HostCmd::ReleaseWorkers => engine.release_idle_workers(),
                            HostCmd::Sync(ack) => {
                                let _ = ack.send(());
                            }
                            HostCmd::Shutdown => break,
                        }
                    }
                })
                .expect("failed to spawn xiangqix-embedded-host thread");

            Self {
                tx: Mutex::new(Some(tx)),
                active_search: Mutex::new(None),
                worker: Mutex::new(Some(worker)),
            }
        }

        fn send_cmd(&self, cmd: HostCmd) -> Result<(), String> {
            let guard = self
                .tx
                .lock()
                .map_err(|_| "embedded host tx lock poisoned".to_string())?;
            let tx = guard
                .as_ref()
                .ok_or_else(|| "embedded host already shut down".to_string())?;
            tx.send(cmd)
                .map_err(|_| "embedded host worker disconnected".to_string())
        }

        /// Immediately requests cancellation of the currently active search (non-blocking).
        pub fn stop(&self) {
            if let Ok(mut guard) = self.active_search.lock() {
                if let Some(handle) = guard.take() {
                    handle.stop();
                }
            }
        }

        /// Converts an active ponder search into a timed search (non-blocking).
        pub fn ponderhit(&self) {
            if let Ok(guard) = self.active_search.lock() {
                if let Some(handle) = guard.as_ref() {
                    handle.ponderhit();
                }
            }
        }

        /// Applies a configuration option synchronously on the worker thread.
        pub fn apply_option(&self, opt: EngineOptionUpdate) -> Result<(), String> {
            let (reply_tx, reply_rx) = mpsc::channel();
            self.send_cmd(HostCmd::ApplyOption(opt, reply_tx))?;
            reply_rx
                .recv()
                .map_err(|_| "embedded host worker closed before option ack".to_string())?
        }

        /// Clears hash/heuristics and cancels any running search.
        pub fn new_game(&self) -> Result<(), String> {
            self.stop();
            self.send_cmd(HostCmd::NewGame)
        }

        /// Cancels any running search and releases idle SMP helper threads/buffers.
        pub fn release_idle_workers(&self) -> Result<(), String> {
            self.stop();
            self.send_cmd(HostCmd::ReleaseWorkers)
        }

        /// Waits until all queued commands on the worker thread have completed.
        pub fn sync(&self) -> Result<(), String> {
            let (ack_tx, ack_rx) = mpsc::channel();
            self.send_cmd(HostCmd::Sync(ack_tx))?;
            ack_rx
                .recv()
                .map_err(|_| "embedded host worker closed during sync".to_string())
        }

        /// Starts an asynchronous search, cancelling any previous in-flight search first.
        pub fn start_search<FL, FD>(
            &self,
            pos: Position,
            limits: SearchLimits,
            on_line: FL,
            on_done: FD,
        ) -> Result<SearchHandle, String>
        where
            FL: FnMut(&SearchLine) + Send + 'static,
            FD: FnOnce(SearchOutcome) + Send + 'static,
        {
            self.stop();
            let stop_flag = Arc::new(AtomicBool::new(false));
            let ponder_flag = limits.ponder.then(|| Arc::new(AtomicBool::new(true)));
            let handle = SearchHandle {
                stop_flag: Arc::clone(&stop_flag),
                ponder_flag: ponder_flag.as_ref().map(Arc::clone),
            };
            if let Ok(mut guard) = self.active_search.lock() {
                *guard = Some(handle.clone());
            }
            self.send_cmd(HostCmd::Search {
                pos: Box::new(pos),
                limits,
                stop_flag,
                ponder_flag,
                on_line: Box::new(on_line),
                on_done: Box::new(on_done),
            })?;
            Ok(handle)
        }

        /// Runs a blocking search on the worker thread while streaming `SearchLine` callbacks.
        pub fn search_blocking<FL>(
            &self,
            pos: Position,
            limits: SearchLimits,
            on_line: FL,
        ) -> Result<SearchOutcome, String>
        where
            FL: FnMut(&SearchLine) + Send + 'static,
        {
            let (done_tx, done_rx) = mpsc::channel();
            self.start_search(pos, limits, on_line, move |outcome| {
                let _ = done_tx.send(outcome);
            })?;
            done_rx
                .recv()
                .map_err(|_| "embedded host worker closed during search".to_string())
        }

        pub fn evaluate(&self, pos: Position) -> Result<i32, String> {
            let (reply_tx, reply_rx) = mpsc::channel();
            self.send_cmd(HostCmd::Eval(Box::new(pos), reply_tx))?;
            reply_rx
                .recv()
                .map_err(|_| "embedded host worker closed during eval".to_string())
        }

        pub fn explain_position(&self, pos: Position) -> Result<PositionReport, String> {
            let (reply_tx, reply_rx) = mpsc::channel();
            self.send_cmd(HostCmd::ExplainPosition(Box::new(pos), reply_tx))?;
            reply_rx
                .recv()
                .map_err(|_| "embedded host worker closed during explain".to_string())
        }

        pub fn review_move(
            &self,
            pos: Position,
            played: Move,
            limits: SearchLimits,
        ) -> Result<MoveReview, String> {
            let (reply_tx, reply_rx) = mpsc::channel();
            self.send_cmd(HostCmd::ReviewMove {
                pos: Box::new(pos),
                played,
                limits,
                reply: reply_tx,
            })?;
            reply_rx
                .recv()
                .map_err(|_| "embedded host worker closed during review_move".to_string())?
        }

        pub fn shutdown(&self) {
            self.stop();
            if let Ok(mut tx_guard) = self.tx.lock() {
                if let Some(tx) = tx_guard.take() {
                    let _ = tx.send(HostCmd::Shutdown);
                }
            }
            if let Ok(mut w_guard) = self.worker.lock() {
                if let Some(handle) = w_guard.take() {
                    let _ = handle.join();
                }
            }
        }
    }

    impl Drop for EmbeddedEngineHost {
        fn drop(&mut self) {
            self.shutdown();
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use threaded::{EmbeddedEngineHost, SearchHandle};

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn embedded_host_lifecycle_search_stop_and_explain() {
        let host = EmbeddedEngineHost::start(SearchConfig {
            hash_mb: 8,
            threads: 1,
            use_nnue: false,
            ..SearchConfig::default()
        });

        host.apply_option(EngineOptionUpdate::LimitStrength(true))
            .unwrap();
        host.apply_option(EngineOptionUpdate::UciElo(1400)).unwrap();
        host.sync().unwrap();

        let lines = Arc::new(AtomicUsize::new(0));
        let lines_cb = Arc::clone(&lines);
        let outcome = host
            .search_blocking(
                Position::startpos(),
                SearchLimits {
                    depth: Some(4),
                    ..SearchLimits::default()
                },
                move |_| {
                    lines_cb.fetch_add(1, Ordering::Relaxed);
                },
            )
            .expect("blocking search succeeds");
        assert!(!outcome.bestmove.is_none());
        assert!(lines.load(Ordering::Relaxed) >= 1);

        let report = host
            .explain_position(Position::from_fen("4k4/9/9/9/9/9/9/4C4/9/4K4 w - - 0 1").unwrap())
            .unwrap();
        assert!(!report.motifs.is_empty());

        // Test non-blocking stop on infinite search
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let handle = host
            .start_search(
                Position::startpos(),
                SearchLimits {
                    infinite: true,
                    ..SearchLimits::default()
                },
                |_| {},
                move |out| {
                    let _ = done_tx.send(out);
                },
            )
            .unwrap();
        std::thread::sleep(std::time::Duration::from_millis(30));
        handle.stop();
        let stopped_out = done_rx
            .recv_timeout(std::time::Duration::from_secs(3))
            .expect("infinite search stopped promptly");
        assert!(!stopped_out.bestmove.is_none());

        // Verify SMP helper release and subsequent multi-threaded search with soft budget.
        host.apply_option(EngineOptionUpdate::Threads(2)).unwrap();
        let _ = host
            .search_blocking(
                Position::startpos(),
                SearchLimits {
                    depth: Some(4),
                    movetime_ms: Some(300),
                    soft_movetime_ms: Some(120),
                    ..SearchLimits::default()
                },
                |_| {},
            )
            .expect("smp search before release succeeds");
        host.release_idle_workers().unwrap();
        host.sync().unwrap();
        let after = host
            .search_blocking(
                Position::startpos(),
                SearchLimits {
                    depth: Some(4),
                    ..SearchLimits::default()
                },
                |_| {},
            )
            .expect("smp search after release succeeds");
        assert!(!after.bestmove.is_none());

        host.shutdown();
    }
}
