//! Clean-room self-play dataset generation and Texel HCE auto-tuning.

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use crate::eval::hce::{
    evaluate_features_with_params, extract_features, EvalFeatures, HceParams, DEFAULT_PARAMS,
    NUM_HCE_FEATURES,
};
use crate::eval::NnueWeights;
use crate::movegen::{generate_legal, MoveList};
use crate::position::{Position, RepetitionKind};
use crate::search::see::see_ge;
use crate::search::{SearchConfig, SearchEngine, SearchLimits};
use crate::types::{Color, MATE_THRESHOLD};

const WEIGHT_COUNT: usize = NUM_HCE_FEATURES * 2 + 1;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper.max(1)
    }
}

pub fn generate_opening_position(seed: u64, plies: usize) -> Position {
    let mut rng = SplitMix64(seed ^ 0x517c_c1b7_2722_0a95);
    loop {
        let mut pos = Position::startpos();
        let mut list = MoveList::new();
        let mut ok = true;
        for _ in 0..plies {
            generate_legal(&mut pos, &mut list);
            if list.len == 0 {
                ok = false;
                break;
            }
            let mut safe = Vec::with_capacity(list.len);
            for &mv in list.as_slice() {
                if !mv.is_capture() || see_ge(&pos, mv, -150) {
                    safe.push(mv);
                }
            }
            let mv = if safe.is_empty() {
                list.moves[rng.gen_range(list.len)]
            } else {
                safe[rng.gen_range(safe.len())]
            };
            pos.make_move(mv);
        }
        if ok {
            generate_legal(&mut pos, &mut list);
            if list.len > 0 && !pos.is_in_check(pos.side) {
                return pos;
            }
        }
    }
}

pub fn run_datagen(
    games: usize,
    nodes_per_move: u64,
    concurrency: usize,
    out_path: &str,
    evalfile: Option<&str>,
    seed_base: u64,
) -> Result<(), String> {
    run_datagen_with_openings(
        games,
        nodes_per_move,
        concurrency,
        out_path,
        evalfile,
        seed_base,
        None,
    )
}

pub fn run_datagen_with_openings(
    games: usize,
    nodes_per_move: u64,
    concurrency: usize,
    out_path: &str,
    evalfile: Option<&str>,
    seed_base: u64,
    openings_path: Option<&str>,
) -> Result<(), String> {
    let (use_nnue, shared_nnue) = match evalfile {
        Some(ef) if ef.eq_ignore_ascii_case("none") || ef.eq_ignore_ascii_case("hce") => {
            (false, None)
        }
        Some(ef) if !ef.trim().is_empty() && !ef.trim().eq_ignore_ascii_case("<internal>") => {
            let weights = NnueWeights::load_from_file(ef.trim())?;
            (true, Some(Arc::new(weights)))
        }
        _ => (true, None),
    };

    let openings: Option<Arc<Vec<Position>>> = if let Some(path) = openings_path {
        let f = File::open(path)
            .map_err(|e| format!("failed to open datagen openings '{path}': {e}"))?;
        let reader = BufReader::new(f);
        let mut parsed = Vec::new();
        for line in reader.lines() {
            let line = line.map_err(|e| format!("failed reading openings '{path}': {e}"))?;
            let fen = line.split('|').next().unwrap_or("").trim();
            if fen.is_empty() || fen.starts_with('#') {
                continue;
            }
            if let Ok(pos) = Position::from_fen(fen) {
                parsed.push(pos);
            }
        }
        if parsed.is_empty() {
            return Err(format!("no valid openings found in '{path}'"));
        }
        Some(Arc::new(parsed))
    } else {
        None
    };

    let workers = concurrency.clamp(1, 32).min(games.max(1));
    let started = Instant::now();
    let next_game = AtomicUsize::new(0);
    let red_wins = AtomicUsize::new(0);
    let draws = AtomicUsize::new(0);
    let black_wins = AtomicUsize::new(0);
    let total_samples = AtomicUsize::new(0);

    let mut per_thread_lines: Vec<Vec<String>> = vec![Vec::new(); workers];

    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let nnue_ref = shared_nnue.as_ref().map(Arc::clone);
            let openings_ref = openings.as_ref().map(Arc::clone);
            let next_game = &next_game;
            let red_wins = &red_wins;
            let draws = &draws;
            let black_wins = &black_wins;
            let total_samples = &total_samples;
            handles.push(scope.spawn(move || {
                let mut engine = SearchEngine::new(SearchConfig {
                    hash_mb: 16,
                    threads: 1,
                    multipv: 1,
                    skill_level: 20,
                    move_overhead_ms: 0,
                    use_nnue,
                    ..SearchConfig::default()
                });
                engine.set_nnue_weights(nnue_ref);
                let stop = Arc::new(AtomicBool::new(false));
                let limits = SearchLimits {
                    nodes: Some(nodes_per_move.clamp(500, 5_000_000)),
                    ..SearchLimits::default()
                };
                let mut local_lines = Vec::new();

                loop {
                    let g_idx = next_game.fetch_add(1, Ordering::Relaxed);
                    if g_idx >= games {
                        break;
                    }
                    let opening_plies = 4 + (g_idx % 3);
                    let g_seed = seed_base.wrapping_add(g_idx as u64);
                    let mut pos = if let Some(book) = openings_ref.as_deref() {
                        if !g_idx.is_multiple_of(4) {
                            let mut rng = SplitMix64(g_seed ^ 0x517c_c1b7_2722_0a95);
                            let idx = rng.gen_range(book.len());
                            let mut p = book[idx].clone();
                            let mut list = MoveList::new();
                            let extra_plies = 2 + (g_idx % 2);
                            for _ in 0..extra_plies {
                                generate_legal(&mut p, &mut list);
                                if list.len == 0 {
                                    break;
                                }
                                let mut safe = Vec::with_capacity(list.len);
                                for &mv in list.as_slice() {
                                    if !mv.is_capture() || see_ge(&p, mv, -150) {
                                        safe.push(mv);
                                    }
                                }
                                let mv = if safe.is_empty() {
                                    list.moves[rng.gen_range(list.len)]
                                } else {
                                    safe[rng.gen_range(safe.len())]
                                };
                                p.make_move(mv);
                            }
                            generate_legal(&mut p, &mut list);
                            if list.len > 0 && !p.is_in_check(p.side) {
                                p
                            } else {
                                generate_opening_position(g_seed, opening_plies)
                            }
                        } else {
                            generate_opening_position(g_seed, opening_plies)
                        }
                    } else {
                        generate_opening_position(g_seed, opening_plies)
                    };
                    engine.clear_hash();

                    let mut candidates: Vec<(String, i32)> = Vec::new();
                    let mut high_score_streak = 0u32;
                    let mut last_sign = 0i8;
                    let mut red_score = 0.5f64;
                    let mut move_list = MoveList::new();

                    for ply in 0..240usize {
                        generate_legal(&mut pos, &mut move_list);
                        if move_list.len == 0 {
                            red_score = if pos.side == Color::Red { 0.0 } else { 1.0 };
                            break;
                        }
                        match pos.game_repetition_status() {
                            RepetitionKind::None => {}
                            RepetitionKind::Draw => {
                                red_score = 0.5;
                                break;
                            }
                            RepetitionKind::PerpetualCheckBy(c)
                            | RepetitionKind::PerpetualChaseBy(c) => {
                                red_score = if c == Color::Red { 0.0 } else { 1.0 };
                                break;
                            }
                        }
                        if pos.halfmove_clock >= 120 {
                            red_score = 0.5;
                            break;
                        }

                        let out = engine.search(&pos, &limits, &stop, |_| {});
                        if out.bestmove.is_none() {
                            red_score = if pos.side == Color::Red { 0.0 } else { 1.0 };
                            break;
                        }
                        let search_cp = out.lines.first().map(|l| l.score_cp).unwrap_or(0);
                        let static_cp = engine.evaluate_position(&pos);
                        let in_check = pos.is_in_check(pos.side);
                        let red_cp = if pos.side == Color::Red {
                            search_cp
                        } else {
                            -search_cp
                        };

                        if ply >= 6
                            && !in_check
                            && !out.bestmove.is_capture()
                            && (search_cp - static_cp).abs() <= 120
                            && search_cp.abs() < MATE_THRESHOLD - 500
                        {
                            candidates.push((pos.to_fen(), red_cp));
                        }

                        if red_cp.abs() >= 800 {
                            let s = if red_cp > 0 { 1i8 } else { -1i8 };
                            if s == last_sign {
                                high_score_streak += 1;
                            } else {
                                last_sign = s;
                                high_score_streak = 1;
                            }
                            if high_score_streak >= 6 {
                                red_score = if s > 0 { 1.0 } else { 0.0 };
                                break;
                            }
                        } else {
                            high_score_streak = 0;
                            last_sign = 0;
                        }

                        pos.make_move(out.bestmove);
                    }

                    if (red_score - 1.0).abs() < 1e-6 {
                        red_wins.fetch_add(1, Ordering::Relaxed);
                    } else if red_score.abs() < 1e-6 {
                        black_wins.fetch_add(1, Ordering::Relaxed);
                    } else {
                        draws.fetch_add(1, Ordering::Relaxed);
                    }

                    let tag = if (red_score - 1.0).abs() < 1e-6 {
                        "1.0"
                    } else if red_score.abs() < 1e-6 {
                        "0.0"
                    } else {
                        "0.5"
                    };
                    total_samples.fetch_add(candidates.len(), Ordering::Relaxed);
                    for (fen, red_cp) in candidates {
                        local_lines.push(format!("{fen} | {red_cp} | {tag}"));
                    }
                }
                local_lines
            }));
        }
        for (slot, h) in per_thread_lines.iter_mut().zip(handles) {
            *slot = h.join().expect("datagen worker panicked");
        }
    });

    let file = File::create(out_path)
        .map_err(|e| format!("failed to create datagen output '{out_path}': {e}"))?;
    let mut writer = BufWriter::new(file);
    for chunk in per_thread_lines {
        for line in chunk {
            writeln!(writer, "{line}")
                .map_err(|e| format!("failed writing datagen sample: {e}"))?;
        }
    }
    writer
        .flush()
        .map_err(|e| format!("failed flushing datagen output: {e}"))?;

    println!(
        "datagen done: games={} samples={} W-D-L={}-{}-{} time={}ms out={}",
        games,
        total_samples.load(Ordering::Relaxed),
        red_wins.load(Ordering::Relaxed),
        draws.load(Ordering::Relaxed),
        black_wins.load(Ordering::Relaxed),
        started.elapsed().as_millis(),
        out_path
    );
    Ok(())
}

fn params_to_vec(p: &HceParams) -> [f64; WEIGHT_COUNT] {
    let mut w = [0.0f64; WEIGHT_COUNT];
    for i in 0..NUM_HCE_FEATURES {
        w[i] = p.mg[i] as f64;
        w[NUM_HCE_FEATURES + i] = p.eg[i] as f64;
    }
    w[NUM_HCE_FEATURES * 2] = p.tempo as f64;
    w
}

fn vec_to_params(w: &[f64; WEIGHT_COUNT]) -> HceParams {
    let mut p = DEFAULT_PARAMS;
    for i in 0..NUM_HCE_FEATURES {
        p.mg[i] = w[i].round() as i32;
        p.eg[i] = w[NUM_HCE_FEATURES + i].round() as i32;
    }
    p.tempo = w[NUM_HCE_FEATURES * 2].round().max(0.0) as i32;
    p
}

#[inline]
fn eval_linear_f64(f: &EvalFeatures, w: &[f64; WEIGHT_COUNT]) -> f64 {
    let mut mg = f.pst_mg_diff as f64;
    let mut eg = f.pst_eg_diff as f64;
    for i in 0..NUM_HCE_FEATURES {
        let fi = f.feats[i] as f64;
        mg += fi * w[i];
        eg += fi * w[NUM_HCE_FEATURES + i];
    }
    let phase = f.phase as f64;
    let tapered = (mg * phase + eg * (32.0 - phase)) / 32.0;
    (tapered * f.scale_12 as f64) / 12.0 + w[NUM_HCE_FEATURES * 2]
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn mse_for_k(samples: &[(EvalFeatures, f64)], w: &[f64; WEIGHT_COUNT], k: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0;
    for (f, target) in samples {
        let s = eval_linear_f64(f, w);
        let pred = sigmoid(k * s);
        let diff = pred - *target;
        sum += diff * diff;
    }
    sum / (samples.len() as f64)
}

fn calibrate_k(samples: &[(EvalFeatures, f64)], w: &[f64; WEIGHT_COUNT]) -> f64 {
    let mut lo = 0.0005f64;
    let mut hi = 0.025f64;
    for _ in 0..40 {
        let m1 = lo + (hi - lo) / 3.0;
        let m2 = hi - (hi - lo) / 3.0;
        if mse_for_k(samples, w, m1) < mse_for_k(samples, w, m2) {
            hi = m2;
        } else {
            lo = m1;
        }
    }
    (lo + hi) * 0.5
}

fn parse_texel_line(line: &str) -> Option<(Position, f64)> {
    let mut cols = line.split('|').map(str::trim);
    let fen_raw = cols.next()?;
    let last_raw = cols.next_back()?;
    let pos = Position::from_fen(fen_raw).ok()?;
    let red_res = last_raw.parse::<f64>().ok()?;
    let stm_res = if pos.side == Color::Red {
        red_res
    } else {
        1.0 - red_res
    };
    Some((pos, stm_res))
}

pub fn run_texel_tune(data_path: &str, epochs: usize) {
    let file = match File::open(data_path) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("error: failed to open training data '{data_path}': {e}");
            return;
        }
    };
    let reader = BufReader::new(file);
    let mut train = Vec::new();
    let mut val = Vec::new();

    for (idx, line_res) in reader.lines().enumerate() {
        let Ok(line) = line_res else {
            continue;
        };
        let Some((pos, stm_res)) = parse_texel_line(&line) else {
            continue;
        };
        let feats = extract_features(&pos);
        if idx.is_multiple_of(5) {
            val.push((feats, stm_res));
        } else {
            train.push((feats, stm_res));
        }
    }

    if train.is_empty() {
        eprintln!("no valid training samples found in {data_path}");
        return;
    }

    let base_w = params_to_vec(&DEFAULT_PARAMS);
    let mut w = base_w;
    let k = calibrate_k(&train, &w);
    let init_train_mse = mse_for_k(&train, &w, k);
    let init_val_mse = mse_for_k(&val, &w, k);

    let mut m = [0.0f64; WEIGHT_COUNT];
    let mut v = [0.0f64; WEIGHT_COUNT];
    let lr = 0.8;
    let beta1 = 0.9f64;
    let beta2 = 0.999f64;
    let eps = 1e-8;
    let l2 = 2e-6;
    let inv_n = 1.0 / (train.len() as f64);

    for epoch in 1..=epochs.max(1) {
        let mut grad = [0.0f64; WEIGHT_COUNT];
        for (f, target) in &train {
            let score = eval_linear_f64(f, &w);
            let p = sigmoid(k * score);
            let d_loss = 2.0 * (p - *target) * p * (1.0 - p) * k;
            let scale = (f.scale_12 as f64) / 12.0;
            let mg_fac = (f.phase as f64) / 32.0 * scale;
            let eg_fac = ((32 - f.phase) as f64) / 32.0 * scale;

            for i in 0..NUM_HCE_FEATURES {
                let fi = f.feats[i] as f64;
                if fi != 0.0 {
                    grad[i] += d_loss * fi * mg_fac;
                    grad[NUM_HCE_FEATURES + i] += d_loss * fi * eg_fac;
                }
            }
            grad[NUM_HCE_FEATURES * 2] += d_loss;
        }

        let t = epoch as i32;
        let bc1 = 1.0 - beta1.powi(t);
        let bc2 = 1.0 - beta2.powi(t);
        for i in 0..WEIGHT_COUNT {
            let g = grad[i] * inv_n + l2 * (w[i] - base_w[i]);
            m[i] = beta1 * m[i] + (1.0 - beta1) * g;
            v[i] = beta2 * v[i] + (1.0 - beta2) * g * g;
            let m_hat = m[i] / bc1;
            let v_hat = v[i] / bc2;
            w[i] -= lr * m_hat / (v_hat.sqrt() + eps);
        }
    }

    let final_train_mse = mse_for_k(&train, &w, k);
    let final_val_mse = mse_for_k(&val, &w, k);
    let tuned = vec_to_params(&w);

    // Also compute integer quantized validation error
    let quantized_mse = if val.is_empty() {
        0.0
    } else {
        let mut sum = 0.0;
        for (f, target) in &val {
            let s = evaluate_features_with_params(f, &tuned) as f64;
            let d = sigmoid(k * s) - *target;
            sum += d * d;
        }
        sum / (val.len() as f64)
    };

    println!(
        "tune summary: train={} val={} K={k:.6} train_mse={init_train_mse:.6}->{final_train_mse:.6} val_mse={init_val_mse:.6}->{final_val_mse:.6} (quantized_val={quantized_mse:.6})",
        train.len(),
        val.len()
    );
    println!("tuned HceParams {{");
    println!("  mg: {:?},", tuned.mg);
    println!("  eg: {:?},", tuned.eg);
    println!("  tempo: {},", tuned.tempo);
    println!("}}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texel_parser_accepts_3col_distillation_and_2col_formats() {
        let line_3col =
            "rnbakabnr/9/4c4/p1c1p1p1p/2p4C1/9/P1P1P1P1P/5CN2/9/RNBAKAB1R b - - 9 5 | -64 | 1.0";
        let (pos3, stm3) = parse_texel_line(line_3col).expect("3-col sample");
        assert_eq!(pos3.side, Color::Black);
        assert!((stm3 - 0.0).abs() < 1e-9);

        let line_2col =
            "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1 | 0.5";
        let (pos2, stm2) = parse_texel_line(line_2col).expect("2-col sample");
        assert_eq!(pos2.side, Color::Red);
        assert!((stm2 - 0.5).abs() < 1e-9);

        assert!(parse_texel_line("invalid_without_pipe").is_none());
        assert!(parse_texel_line("bad_fen | 0 | 0.5").is_none());
    }
}
