//! Built-in multi-threaded paired-opening UCI match runner & SPRT Elo evaluator.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use crate::eval::NnueWeights;
use crate::movegen::{generate_legal, MoveList};
use crate::position::{Position, RepetitionKind};
use crate::search::params::{ParamGroup, NUM_SEARCH_PARAMS};
use crate::search::{SearchConfig, SearchEngine, SearchLimits, SearchParams};
use crate::tuning::generate_opening_position;
use crate::types::{Color, Move, MATE_THRESHOLD};

#[derive(Clone, Copy, Debug)]
pub enum MatchLimit {
    MovetimeMs(u64),
    Nodes(u64),
    TimeControl { base_ms: u64, inc_ms: u64 },
}

#[derive(Clone, Copy, Debug)]
pub struct SprtConfig<'a> {
    pub engine1: &'a str,
    pub engine2: &'a str,
    pub evalfile1: Option<&'a str>,
    pub evalfile2: Option<&'a str>,
    pub openings: Option<&'a str>,
    pub games: usize,
    pub limit: MatchLimit,
    pub threads: usize,
    pub concurrency: usize,
}

/// Loads balanced opening positions from an EPD/FEN file (`#` comments and `| ...` metadata stripped).
pub fn load_openings_file(path: &str) -> Result<Vec<Position>, String> {
    let content = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read openings file '{path}': {e}"))?;
    let mut positions = Vec::new();
    for (idx, raw) in content.lines().enumerate() {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let fen_part = trimmed.split('|').next().unwrap_or("").trim();
        if fen_part.is_empty() {
            continue;
        }
        let pos = Position::from_fen(fen_part)
            .map_err(|e| format!("invalid FEN at {path}:{}: {e}", idx + 1))?;
        positions.push(pos);
    }
    if positions.is_empty() {
        return Err(format!(
            "openings file '{path}' contains no valid FEN positions"
        ));
    }
    Ok(positions)
}

struct UciSubprocess {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl UciSubprocess {
    fn spawn(path: &str, threads: usize, evalfile: Option<&str>) -> Result<Self, String> {
        let mut child = Command::new(path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("failed to spawn UCI binary '{path}': {e}"))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| format!("missing stdin pipe for '{path}'"))?;
        let stdout = BufReader::new(
            child
                .stdout
                .take()
                .ok_or_else(|| format!("missing stdout pipe for '{path}'"))?,
        );
        let mut proc = Self {
            child,
            stdin,
            stdout,
        };
        if !proc.send("uci") || !proc.wait_for("uciok") {
            return Err(format!("UCI handshake failed for '{path}'"));
        }
        if !proc.send("setoption name Hash value 32")
            || !proc.send(&format!(
                "setoption name Threads value {}",
                threads.clamp(1, 64)
            ))
        {
            return Err(format!("failed sending options to '{path}'"));
        }
        if let Some(ef) = evalfile {
            if ef.eq_ignore_ascii_case("none") || ef.eq_ignore_ascii_case("hce") {
                if !proc.send("setoption name Use NNUE value false") {
                    return Err(format!("failed disabling NNUE on '{path}'"));
                }
            } else if ef.eq_ignore_ascii_case("<internal>") {
                if !proc.send("setoption name Use NNUE value true")
                    || !proc.send("setoption name EvalFile value <internal>")
                {
                    return Err(format!("failed resetting EvalFile on '{path}'"));
                }
            } else {
                if !std::path::Path::new(ef).exists() {
                    return Err(format!("evalfile not found: '{ef}'"));
                }
                let resolved = std::fs::canonicalize(ef)
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|_| ef.to_string());
                if !proc.send("setoption name Use NNUE value true")
                    || !proc.send(&format!("setoption name EvalFile value {resolved}"))
                {
                    return Err(format!("failed setting EvalFile on '{path}'"));
                }
            }
        }
        if !proc.send("isready") || !proc.wait_for("readyok") {
            return Err(format!("engine '{path}' did not respond with readyok"));
        }
        Ok(proc)
    }

    fn send(&mut self, cmd: &str) -> bool {
        writeln!(self.stdin, "{cmd}").is_ok() && self.stdin.flush().is_ok()
    }

    fn wait_for(&mut self, token: &str) -> bool {
        let mut line = String::new();
        loop {
            line.clear();
            let Ok(n) = self.stdout.read_line(&mut line) else {
                return false;
            };
            if n == 0 {
                return false;
            }
            if line.trim() == token {
                return true;
            }
        }
    }

    fn new_game(&mut self) {
        if self.send("ucinewgame") && self.send("isready") {
            let _ = self.wait_for("readyok");
        }
    }

    fn search(
        &mut self,
        opening_fen: &str,
        moves: &[String],
        go_cmd: &str,
    ) -> (String, Option<i32>) {
        let pos_ok = if moves.is_empty() {
            self.send(&format!("position fen {opening_fen}"))
        } else {
            self.send(&format!(
                "position fen {opening_fen} moves {}",
                moves.join(" ")
            ))
        };
        if !pos_ok {
            return ("(none)".to_string(), None);
        }
        if !self.send(go_cmd) {
            return ("(none)".to_string(), None);
        }

        let mut line = String::new();
        let mut last_cp: Option<i32> = None;
        loop {
            line.clear();
            let Ok(n) = self.stdout.read_line(&mut line) else {
                return ("(none)".to_string(), last_cp);
            };
            if n == 0 {
                return ("(none)".to_string(), last_cp);
            }
            let t = line.trim();
            if t.starts_with("info ") {
                let toks: Vec<&str> = t.split_whitespace().collect();
                for w in toks.windows(3) {
                    if w[0] == "score" {
                        if w[1] == "cp" {
                            if let Ok(cp) = w[2].parse::<i32>() {
                                last_cp = Some(cp);
                            }
                        } else if w[1] == "mate" {
                            if let Ok(m) = w[2].parse::<i32>() {
                                last_cp = Some(if m >= 0 { 29_900 } else { -29_900 });
                            }
                        }
                    }
                }
            } else if let Some(rest) = t.strip_prefix("bestmove ") {
                let bm = rest.split_whitespace().next().unwrap_or("(none)");
                return (bm.to_string(), last_cp);
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SpsaConfig<'a> {
    pub evalfile: Option<&'a str>,
    pub openings: Option<&'a str>,
    pub iters: usize,
    pub games_per_iter: usize,
    pub movetime_ms: u64,
    pub concurrency: usize,
    pub seed: u64,
    pub group: ParamGroup,
}

impl Drop for UciSubprocess {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, "quit");
        let _ = self.stdin.flush();
        let _ = self.child.wait();
    }
}

fn adjudicate_turn_start(pos: &mut Position, list: &mut MoveList) -> Option<f64> {
    generate_legal(pos, list);
    if list.len == 0 {
        return Some(if pos.side == Color::Red { 0.0 } else { 1.0 });
    }
    match pos.game_repetition_status() {
        RepetitionKind::None => {}
        RepetitionKind::Draw => return Some(0.5),
        RepetitionKind::PerpetualCheckBy(c) | RepetitionKind::PerpetualChaseBy(c) => {
            return Some(if c == Color::Red { 0.0 } else { 1.0 });
        }
    }
    if pos.halfmove_clock >= 120 {
        return Some(0.5);
    }
    None
}

fn update_resign_streak(
    side: Color,
    score_opt: Option<i32>,
    high_streak: &mut u32,
    last_sign: &mut i8,
) -> Option<f64> {
    if let Some(cp) = score_opt {
        let red_cp = if side == Color::Red { cp } else { -cp };
        if red_cp.abs() >= 900 && red_cp.abs() < MATE_THRESHOLD {
            let s = if red_cp > 0 { 1i8 } else { -1i8 };
            if s == *last_sign {
                *high_streak += 1;
            } else {
                *last_sign = s;
                *high_streak = 1;
            }
            if *high_streak >= 6 {
                return Some(if s > 0 { 1.0 } else { 0.0 });
            }
        } else {
            *high_streak = 0;
            *last_sign = 0;
        }
    }
    None
}

/// Returns score for Red (`1.0`, `0.5`, or `0.0`).
fn play_single_game(
    red: &mut UciSubprocess,
    black: &mut UciSubprocess,
    opening: &Position,
    limit: MatchLimit,
) -> f64 {
    red.new_game();
    black.new_game();

    let opening_fen = opening.to_fen();
    let mut moves_uci: Vec<String> = Vec::with_capacity(260);
    let mut pos = opening.clone();
    let mut list = MoveList::new();
    let mut high_streak = 0u32;
    let mut last_sign = 0i8;
    let mut red_rem_ms = match limit {
        MatchLimit::TimeControl { base_ms, .. } => base_ms,
        _ => 0,
    };
    let mut black_rem_ms = red_rem_ms;

    for _ in 0..260 {
        if let Some(res) = adjudicate_turn_start(&mut pos, &mut list) {
            return res;
        }

        let go_cmd = match limit {
            MatchLimit::MovetimeMs(ms) => format!("go movetime {ms}"),
            MatchLimit::Nodes(n) => format!("go nodes {n}"),
            MatchLimit::TimeControl { inc_ms, .. } => format!(
                "go wtime {} btime {} winc {inc_ms} binc {inc_ms}",
                red_rem_ms.max(10),
                black_rem_ms.max(10)
            ),
        };
        let t_move = std::time::Instant::now();
        let (bm_str, score_opt) = if pos.side == Color::Red {
            red.search(&opening_fen, &moves_uci, &go_cmd)
        } else {
            black.search(&opening_fen, &moves_uci, &go_cmd)
        };
        if let MatchLimit::TimeControl { inc_ms, .. } = limit {
            let elapsed_ms = t_move.elapsed().as_millis() as u64;
            let rem = if pos.side == Color::Red {
                &mut red_rem_ms
            } else {
                &mut black_rem_ms
            };
            if elapsed_ms >= *rem {
                return if pos.side == Color::Red { 0.0 } else { 1.0 };
            }
            *rem = (*rem - elapsed_ms).saturating_add(inc_ms);
        }

        let picked = Move::from_uci(&bm_str).and_then(|parsed| {
            list.as_slice()
                .iter()
                .copied()
                .find(|mv| mv.same_coords(parsed))
        });
        let Some(mv) = picked else {
            // Illegal/missing bestmove forfeits the game.
            return if pos.side == Color::Red { 0.0 } else { 1.0 };
        };

        if let Some(res) =
            update_resign_streak(pos.side, score_opt, &mut high_streak, &mut last_sign)
        {
            return res;
        }

        pos.make_move(mv);
        moves_uci.push(mv.to_uci());
    }

    0.5
}

fn play_inprocess_game(
    red: &mut SearchEngine,
    black: &mut SearchEngine,
    opening: &Position,
    movetime_ms: u64,
    stop: &Arc<AtomicBool>,
) -> f64 {
    red.clear_hash();
    black.clear_hash();

    let limits = SearchLimits {
        movetime_ms: Some(movetime_ms.max(5)),
        ..SearchLimits::default()
    };
    let mut pos = opening.clone();
    let mut list = MoveList::new();
    let mut high_streak = 0u32;
    let mut last_sign = 0i8;

    for _ in 0..260 {
        if let Some(res) = adjudicate_turn_start(&mut pos, &mut list) {
            return res;
        }
        let outcome = if pos.side == Color::Red {
            red.search(&pos, &limits, stop, |_| {})
        } else {
            black.search(&pos, &limits, stop, |_| {})
        };
        let mv = outcome.bestmove;
        if mv.is_none() || !list.as_slice().iter().any(|m| m.same_coords(mv)) {
            return if pos.side == Color::Red { 0.0 } else { 1.0 };
        }
        let score_opt = outcome.lines.first().map(|l| l.score_cp);
        if let Some(res) =
            update_resign_streak(pos.side, score_opt, &mut high_streak, &mut last_sign)
        {
            return res;
        }
        pos.make_move(mv);
    }

    0.5
}

#[inline]
fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

/// Runs normalized Spall SPSA tuning over `SearchParams` using fast in-process self-play.
pub fn run_spsa(cfg: SpsaConfig<'_>) -> Result<SearchParams, String> {
    let weights: Option<Arc<NnueWeights>> = if let Some(ef) = cfg.evalfile {
        if ef.eq_ignore_ascii_case("none")
            || ef.eq_ignore_ascii_case("hce")
            || ef.eq_ignore_ascii_case("<internal>")
        {
            None
        } else {
            Some(Arc::new(NnueWeights::load_from_file(ef)?))
        }
    } else {
        None
    };

    let openings_book: Option<Arc<Vec<Position>>> = cfg
        .openings
        .map(load_openings_file)
        .transpose()?
        .map(Arc::new);

    let iters = cfg.iters.max(1);
    let pairs = (cfg.games_per_iter / 2).max(1);
    let total_games_per_iter = (pairs * 2) as f64;
    let workers = cfg.concurrency.clamp(1, 64).min(pairs);

    let make_engine = || {
        let mut eng = SearchEngine::new(SearchConfig {
            hash_mb: 16,
            threads: 1,
            move_overhead_ms: 5,
            use_nnue: weights.is_some(),
            ..SearchConfig::default()
        });
        eng.set_nnue_weights(weights.clone());
        eng
    };
    let mut engine_pairs: Vec<(SearchEngine, SearchEngine)> = (0..workers)
        .map(|_| (make_engine(), make_engine()))
        .collect();

    let big_a = (0.1 * (iters as f64)).max(10.0);
    let alpha = 0.602;
    let gamma = 0.101;
    let a0 = 12.0;
    let tail_start = iters.saturating_sub((iters / 5).max(1));
    let active = cfg.group.active_indices();

    let mut theta = SearchParams::default().to_array();
    let mut tail_sum = [0.0f64; NUM_SEARCH_PARAMS];
    let mut tail_cnt = 0usize;
    let mut rng = cfg.seed ^ 0x9e37_79b9_7f4a_7c15;
    if rng == 0 {
        rng = 1;
    }

    println!(
        "spsa start: group={} ({} params) iters={iters} games/iter={} movetime={}ms concurrency={workers} seed={} eval={}",
        cfg.group.name(),
        active.len(),
        pairs * 2,
        cfg.movetime_ms,
        cfg.seed,
        cfg.evalfile.unwrap_or("none")
    );

    for k in 0..iters {
        let mut delta = [0.0f64; NUM_SEARCH_PARAMS];
        let mut theta_plus = theta;
        let mut theta_minus = theta;
        let ck = 1.0 / ((k + 1) as f64).powf(gamma);
        let ak = a0 / (big_a + (k + 1) as f64).powf(alpha);

        for &i in active {
            let s = crate::search::params::PARAM_SPECS[i];
            delta[i] = if (xorshift64(&mut rng) & 1) == 0 {
                1.0
            } else {
                -1.0
            };
            let step = ck * s.c_scale * delta[i];
            theta_plus[i] = (theta[i] + step).clamp(s.min, s.max);
            theta_minus[i] = (theta[i] - step).clamp(s.min, s.max);
        }

        let params_plus = SearchParams::from_array(&theta_plus);
        let params_minus = SearchParams::from_array(&theta_minus);
        let next_pair = AtomicUsize::new(0);
        // Stored scaled by 2 so draws cleanly add 1 without float atomics.
        let score_plus_x2 = AtomicUsize::new(0);
        let wins_plus = AtomicUsize::new(0);
        let draws = AtomicUsize::new(0);
        let losses_plus = AtomicUsize::new(0);

        thread::scope(|scope| {
            for (eng_plus, eng_minus) in engine_pairs.iter_mut() {
                eng_plus.set_search_params(params_plus);
                eng_minus.set_search_params(params_minus);
                let np = &next_pair;
                let sp = &score_plus_x2;
                let wp = &wins_plus;
                let da = &draws;
                let lp = &losses_plus;
                let book = openings_book.as_deref();

                scope.spawn(move || {
                    let stop = Arc::new(AtomicBool::new(false));
                    loop {
                        let pair_idx = np.fetch_add(1, Ordering::Relaxed);
                        if pair_idx >= pairs {
                            break;
                        }
                        let opening = if let Some(positions) = book {
                            positions[(k * pairs + pair_idx) % positions.len()].clone()
                        } else {
                            let open_seed = 700_000u64
                                .wrapping_add((k as u64).wrapping_mul(1009))
                                .wrapping_add((pair_idx as u64).wrapping_mul(17));
                            generate_opening_position(open_seed, 4)
                        };

                        let sa = play_inprocess_game(
                            eng_plus,
                            eng_minus,
                            &opening,
                            cfg.movetime_ms,
                            &stop,
                        );
                        let sb = 1.0
                            - play_inprocess_game(
                                eng_minus,
                                eng_plus,
                                &opening,
                                cfg.movetime_ms,
                                &stop,
                            );

                        for s in [sa, sb] {
                            let sx2 = (s * 2.0).round() as usize;
                            sp.fetch_add(sx2, Ordering::Relaxed);
                            if sx2 == 2 {
                                wp.fetch_add(1, Ordering::Relaxed);
                            } else if sx2 == 0 {
                                lp.fetch_add(1, Ordering::Relaxed);
                            } else {
                                da.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                });
            }
        });

        let score_plus = (score_plus_x2.load(Ordering::Relaxed) as f64) * 0.5;
        let score_minus = total_games_per_iter - score_plus;
        let g = ((score_plus - score_minus) / total_games_per_iter).clamp(-0.5, 0.5);

        for &i in active {
            let s = crate::search::params::PARAM_SPECS[i];
            theta[i] = (theta[i] + s.c_scale * (ak / ck) * g * delta[i]).clamp(s.min, s.max);
        }

        if k >= tail_start {
            for &i in active {
                tail_sum[i] += theta[i];
            }
            tail_cnt += 1;
        }

        if (k + 1) % 25 == 0 || k + 1 == iters || k == 0 {
            let w = wins_plus.load(Ordering::Relaxed);
            let d = draws.load(Ordering::Relaxed);
            let l = losses_plus.load(Ordering::Relaxed);
            let cur = SearchParams::from_array(&theta);
            println!(
                "iter {:4}/{} W-L-D={}-{}-{} g={:+.3} ak/ck={:.3} | {}",
                k + 1,
                iters,
                w,
                l,
                d,
                g,
                ak / ck,
                cur.format_rust_literal()
            );
        }
    }

    let final_params = SearchParams::from_array(&theta);
    let mut tail_arr = theta;
    if tail_cnt > 0 {
        for &i in active {
            tail_arr[i] = tail_sum[i] / (tail_cnt as f64);
        }
    }
    let tail_params = SearchParams::from_array(&tail_arr);
    println!("spsa final: {}", final_params.format_rust_literal());
    println!(
        "spsa tail_avg ({} iters): {}",
        tail_cnt,
        tail_params.format_rust_literal()
    );
    Ok(tail_params)
}

fn erf_approx(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-ax * ax).exp();
    sign * y
}

pub fn run_sprt(cfg: SprtConfig<'_>) -> Result<(), String> {
    let openings_book: Option<Arc<Vec<Position>>> = cfg
        .openings
        .map(load_openings_file)
        .transpose()?
        .map(Arc::new);
    let pairs = (cfg.games / 2).max(1);
    let workers = cfg.concurrency.clamp(1, 64).min(pairs);
    let next_pair = AtomicUsize::new(0);

    // Pentanomial buckets for engine1 score per pair: [0.0, 0.5, 1.0, 1.5, 2.0]
    let penta = Mutex::new([0usize; 5]);
    let w1 = AtomicUsize::new(0);
    let d_all = AtomicUsize::new(0);
    let l1 = AtomicUsize::new(0);
    let mut first_err: Option<String> = None;

    let book = openings_book.as_deref();

    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            handles.push(scope.spawn(|| -> Result<(), String> {
                let mut p1 = UciSubprocess::spawn(cfg.engine1, cfg.threads, cfg.evalfile1)?;
                let mut p2 = UciSubprocess::spawn(cfg.engine2, cfg.threads, cfg.evalfile2)?;

                loop {
                    let pair_idx = next_pair.fetch_add(1, Ordering::Relaxed);
                    if pair_idx >= pairs {
                        break;
                    }
                    let opening = if let Some(positions) = book {
                        positions[pair_idx % positions.len()].clone()
                    } else {
                        generate_opening_position(900_001 + pair_idx as u64 * 17, 4)
                    };

                    // Game A: engine1 = Red, engine2 = Black
                    let red_score_a = play_single_game(&mut p1, &mut p2, &opening, cfg.limit);
                    let e1_a = red_score_a;

                    // Game B: engine2 = Red, engine1 = Black
                    let red_score_b = play_single_game(&mut p2, &mut p1, &opening, cfg.limit);
                    let e1_b = 1.0 - red_score_b;

                    for s in [e1_a, e1_b] {
                        if (s - 1.0).abs() < 1e-6 {
                            w1.fetch_add(1, Ordering::Relaxed);
                        } else if s.abs() < 1e-6 {
                            l1.fetch_add(1, Ordering::Relaxed);
                        } else {
                            d_all.fetch_add(1, Ordering::Relaxed);
                        }
                    }

                    let bucket = ((e1_a + e1_b) * 2.0).round() as usize;
                    if let Ok(mut guard) = penta.lock() {
                        guard[bucket.min(4)] += 1;
                    }
                }
                Ok(())
            }));
        }
        for h in handles {
            match h.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some("sprt worker thread panicked".to_string());
                    }
                }
            }
        }
    });

    if let Some(err) = first_err {
        return Err(err);
    }

    let wins = w1.load(Ordering::Relaxed);
    let draws = d_all.load(Ordering::Relaxed);
    let losses = l1.load(Ordering::Relaxed);
    let total_games = (wins + draws + losses).max(1) as f64;
    let pt = *penta.lock().unwrap();
    let total_pairs = pt.iter().sum::<usize>().max(1) as f64;

    let pair_scores = [0.0, 0.25, 0.5, 0.75, 1.0];
    let mu: f64 = pt
        .iter()
        .enumerate()
        .map(|(i, &c)| (c as f64 / total_pairs) * pair_scores[i])
        .sum();
    let var: f64 = pt
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            let d = pair_scores[i] - mu;
            (c as f64 / total_pairs) * d * d
        })
        .sum();
    let sigma = (var / total_pairs).sqrt().max(1e-6);

    let clamped_mu = mu.clamp(0.01, 0.99);
    let elo = -400.0 * ((1.0 / clamped_mu) - 1.0).log10();
    let lo_mu = (mu - 1.96 * sigma).clamp(0.005, 0.995);
    let hi_mu = (mu + 1.96 * sigma).clamp(0.005, 0.995);
    let elo_err =
        0.5 * ((-400.0 * ((1.0 / hi_mu) - 1.0).log10()) - (-400.0 * ((1.0 / lo_mu) - 1.0).log10()));
    let los = 0.5 * (1.0 + erf_approx((mu - 0.5) / (sigma * std::f64::consts::SQRT_2))) * 100.0;

    // SPRT LLR under pentanomial normal approximation (H0: 0 Elo, H1: +20 Elo)
    let elo_to_s = |e: f64| 1.0 / (1.0 + 10.0f64.powf(-e / 400.0));
    let s0 = elo_to_s(0.0);
    let s1 = elo_to_s(20.0);
    let llr = (mu - 0.5 * (s0 + s1)) * (s1 - s0) / (var.max(1e-4) / total_pairs);

    let label1 = match cfg.evalfile1 {
        Some(ef) => format!("{} ({ef})", cfg.engine1),
        None => cfg.engine1.to_string(),
    };
    let label2 = match cfg.evalfile2 {
        Some(ef) => format!("{} ({ef})", cfg.engine2),
        None => cfg.engine2.to_string(),
    };

    println!(
        "Score of {} vs {}: {} - {} - {} [{:.3}] {}",
        label1,
        label2,
        wins,
        losses,
        draws,
        (wins as f64 + 0.5 * draws as f64) / total_games,
        wins + draws + losses
    );
    println!("Pentanomial pairs [LL, LD, WL/DD, WD, WW]: {:?}", pt);
    println!("Elo difference: {elo:+.1} +/- {elo_err:.1}, LOS: {los:.1} %");
    println!("SPRT (H0=0, H1=+20 Elo): LLR = {llr:+.2} [-2.94, 2.94]");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn openings_loader_parses_fen_and_epd_lines() {
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("xiangqix_openings_test_{pid}.epd"));
        let empty_path = std::env::temp_dir().join(format!("xiangqix_openings_empty_{pid}.epd"));

        let sample = "\
# UHO balanced openings
   
rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1 | +35 | 0.54
rnbakabnr/9/1c5c1/p1p1p1p1p/9/2P6/P3P1P1P/1C5C1/9/RNBAKABNR b - - 1 1
";
        std::fs::write(&path, sample).expect("write valid openings file");
        let loaded = load_openings_file(&path.display().to_string()).expect("load valid openings");
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0].side, Color::Red);
        assert_eq!(loaded[1].side, Color::Black);
        let _ = std::fs::remove_file(&path);

        std::fs::write(&empty_path, "# comment only\n\n").expect("write empty openings");
        assert!(load_openings_file(&empty_path.display().to_string()).is_err());
        let _ = std::fs::remove_file(&empty_path);

        let bad_path = std::env::temp_dir().join(format!("xiangqix_openings_bad_{pid}.epd"));
        std::fs::write(&bad_path, "not_a_fen | 0 | 0.5\n").expect("write invalid openings");
        assert!(load_openings_file(&bad_path.display().to_string()).is_err());
        let _ = std::fs::remove_file(&bad_path);
    }
}
