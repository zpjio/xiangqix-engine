//! Human-calibrated sparring profiles (`UCI_LimitStrength` / `UCI_Elo`).
//!
//! Replaces crude fixed-depth uniform noise with a smooth Elo calibration model:
//! - Hardware-independent node budgets + soft depth caps
//! - Softmax temperature move selection over root MultiPV candidates
//! - Xiangqi-specific tactical oversight attenuation (cannon screen / knight leg / long-range tactics)
//! - Mate-in-1 sanity guardrails for intermediate+ Elo bands

use crate::position::Position;
use crate::search::alphabeta::SearchLine;
use crate::types::{PieceKind, MATE_THRESHOLD};

pub const MIN_UCI_ELO: u16 = 800;
pub const MAX_UCI_ELO: u16 = 2800;
pub const DEFAULT_UCI_ELO: u16 = 1800;

/// Standard Xiangqi sparring grade presets mapped onto calibrated `UCI_Elo` values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XiangqiGrade {
    /// 入门
    Beginner,
    /// 新手
    Novice,
    /// 业余
    Amateur,
    /// 进阶
    Advanced,
    /// 专业
    Expert,
    /// 大师
    Master,
}

impl XiangqiGrade {
    pub const fn default_elo(self) -> u16 {
        match self {
            XiangqiGrade::Beginner => 1000,
            XiangqiGrade::Novice => 1300,
            XiangqiGrade::Amateur => 1650,
            XiangqiGrade::Advanced => 2000,
            XiangqiGrade::Expert => 2350,
            XiangqiGrade::Master => MAX_UCI_ELO,
        }
    }

    pub const fn limit_strength(self) -> bool {
        !matches!(self, XiangqiGrade::Master)
    }

    pub const fn label_zh(self) -> &'static str {
        match self {
            XiangqiGrade::Beginner => "入门",
            XiangqiGrade::Novice => "新手",
            XiangqiGrade::Amateur => "业余",
            XiangqiGrade::Advanced => "进阶",
            XiangqiGrade::Expert => "专业",
            XiangqiGrade::Master => "大师",
        }
    }
}

/// Calibrated strength-limiting parameters derived from `UCI_Elo` (`800..=2800`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HumanProfile {
    pub elo: u16,
    /// Hardware-independent node cap (`None` = full strength / no artificial cap).
    pub node_budget: Option<u64>,
    /// Soft maximum search depth.
    pub max_depth: u32,
    /// Number of root MultiPV candidates evaluated for softmax sampling.
    pub candidate_pvs: usize,
    /// Softmax temperature in centipawns (`0.0` = always pick best line).
    pub temperature_cp: f64,
    /// Maximum tolerated centipawn drop below the best move.
    pub max_drop_cp: i32,
    /// Xiangqi tactical blindness factor (`0..=100`): attenuates perceived superiority
    /// of subtle quiet/cannon-screen/knight-maneuver computer tactics at lower Elo.
    pub tactical_blindness_pct: u8,
}

#[derive(Clone, Copy)]
struct EloAnchor {
    elo: u16,
    nodes: u64,
    depth: u32,
    pvs: usize,
    temp_cp: f64,
    max_drop_cp: i32,
    blindness: u8,
}

const ANCHORS: &[EloAnchor] = &[
    EloAnchor {
        elo: 800,
        nodes: 120,
        depth: 2,
        pvs: 6,
        temp_cp: 120.0,
        max_drop_cp: 420,
        blindness: 85,
    },
    EloAnchor {
        elo: 1000,
        nodes: 350,
        depth: 3,
        pvs: 5,
        temp_cp: 95.0,
        max_drop_cp: 320,
        blindness: 70,
    },
    EloAnchor {
        elo: 1300,
        nodes: 1_200,
        depth: 4,
        pvs: 5,
        temp_cp: 70.0,
        max_drop_cp: 230,
        blindness: 52,
    },
    EloAnchor {
        elo: 1650,
        nodes: 6_500,
        depth: 6,
        pvs: 4,
        temp_cp: 45.0,
        max_drop_cp: 160,
        blindness: 34,
    },
    EloAnchor {
        elo: 2000,
        nodes: 28_000,
        depth: 9,
        pvs: 3,
        temp_cp: 26.0,
        max_drop_cp: 100,
        blindness: 18,
    },
    EloAnchor {
        elo: 2350,
        nodes: 140_000,
        depth: 13,
        pvs: 2,
        temp_cp: 14.0,
        max_drop_cp: 55,
        blindness: 7,
    },
    EloAnchor {
        elo: 2600,
        nodes: 550_000,
        depth: 16,
        pvs: 2,
        temp_cp: 7.0,
        max_drop_cp: 25,
        blindness: 2,
    },
    EloAnchor {
        elo: 2800,
        nodes: 0,
        depth: 64,
        pvs: 1,
        temp_cp: 0.0,
        max_drop_cp: 0,
        blindness: 0,
    },
];

impl HumanProfile {
    /// Builds a smoothly interpolated `HumanProfile` for `elo` clamped to `800..=2800`.
    pub fn from_elo(elo: u16) -> Self {
        let clamped = elo.clamp(MIN_UCI_ELO, MAX_UCI_ELO);
        if clamped >= MAX_UCI_ELO {
            return Self {
                elo: MAX_UCI_ELO,
                node_budget: None,
                max_depth: 64,
                candidate_pvs: 1,
                temperature_cp: 0.0,
                max_drop_cp: 0,
                tactical_blindness_pct: 0,
            };
        }

        let mut lo = ANCHORS[0];
        let mut hi = ANCHORS[ANCHORS.len() - 1];
        for win in ANCHORS.windows(2) {
            if clamped >= win[0].elo && clamped <= win[1].elo {
                lo = win[0];
                hi = win[1];
                break;
            }
        }

        let span = (hi.elo.saturating_sub(lo.elo)).max(1) as f64;
        let t = (clamped.saturating_sub(lo.elo) as f64) / span;

        // Log-linear interpolation for node budget (exponential scaling with Elo)
        let node_budget = if hi.nodes == 0 {
            let log_lo = (lo.nodes as f64).ln();
            let log_hi = (2_200_000.0_f64).ln();
            Some((log_lo + t * (log_hi - log_lo)).exp().round() as u64)
        } else {
            let log_lo = (lo.nodes as f64).ln();
            let log_hi = (hi.nodes as f64).ln();
            Some((log_lo + t * (log_hi - log_lo)).exp().round() as u64)
        };

        let max_depth = ((lo.depth as f64) + t * ((hi.depth as f64) - (lo.depth as f64)))
            .round()
            .clamp(1.0, 64.0) as u32;
        let candidate_pvs = ((lo.pvs as f64) + t * ((hi.pvs as f64) - (lo.pvs as f64)))
            .round()
            .clamp(1.0, 6.0) as usize;
        let temperature_cp = (lo.temp_cp + t * (hi.temp_cp - lo.temp_cp)).max(0.0);
        let max_drop_cp = ((lo.max_drop_cp as f64)
            + t * ((hi.max_drop_cp as f64) - (lo.max_drop_cp as f64)))
            .round()
            .max(0.0) as i32;
        let tactical_blindness_pct = ((lo.blindness as f64)
            + t * ((hi.blindness as f64) - (lo.blindness as f64)))
            .round()
            .clamp(0.0, 100.0) as u8;

        Self {
            elo: clamped,
            node_budget,
            max_depth,
            candidate_pvs,
            temperature_cp,
            max_drop_cp,
            tactical_blindness_pct,
        }
    }

    /// Maps legacy `Skill Level` (`0..=19`) onto a calibrated `HumanProfile`.
    /// Returns `None` for `skill >= 20` (full strength).
    pub fn from_skill_level(skill: u8) -> Option<Self> {
        if skill >= 20 {
            return None;
        }
        // Skill 0 -> 800, Skill 19 -> 2700 (100 Elo per step)
        let elo = MIN_UCI_ELO + (skill as u16) * 100;
        Some(Self::from_elo(elo))
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Estimates how subtle / non-obvious a candidate move is for a human player in Xiangqi.
/// Returns a small centipawn penalty applied during lower-Elo candidate comparison so that
/// subtle quiet cannon/knight maneuvers are occasionally overlooked in favor of natural moves.
fn subtlety_penalty_cp(pos: &Position, line: &SearchLine, blindness_pct: u8) -> f64 {
    if blindness_pct == 0 {
        return 0.0;
    }
    let Some(&mv) = line.pv.first() else {
        return 0.0;
    };
    let moved = pos.piece_at(mv.from_sq());
    let is_capture = pos.piece_at(mv.to_sq()).is_some();
    if is_capture {
        // Direct captures are visually obvious to humans.
        return 0.0;
    }

    let mut base = 0.0;
    if let Some(p) = moved {
        match p.kind() {
            // Long-range cannon repositioning / screen setup or quiet knight retreats
            // are classically harder for amateurs to spot than direct rook/pawn pushes.
            PieceKind::Cannon => {
                let df = (mv.from_sq().file() as i32 - mv.to_sq().file() as i32).abs();
                let dr = (mv.from_sq().rank() as i32 - mv.to_sq().rank() as i32).abs();
                if df + dr >= 3 {
                    base += 28.0;
                } else {
                    base += 14.0;
                }
            }
            PieceKind::Knight => {
                // Backward knight jump (retreat to re-route) is subtle for amateurs
                let dr = mv.to_sq().rank() as i32 - mv.from_sq().rank() as i32;
                let retreating = matches!(
                    (p.color(), dr < 0),
                    (crate::types::Color::Red, true) | (crate::types::Color::Black, false)
                );
                base += if retreating { 26.0 } else { 12.0 };
            }
            PieceKind::Advisor | PieceKind::Elephant | PieceKind::King => {
                // Quiet prophylactic palace moves are subtle
                base += 16.0;
            }
            _ => {}
        }
    }
    // Deep tactical PV lines (length >= 4) that start with a quiet move are harder to calculate.
    if line.pv.len() >= 4 {
        base += 12.0;
    }

    base * (blindness_pct as f64) / 100.0
}

/// Selects a human-calibrated move line from root MultiPV candidates using Softmax sampling
/// and Xiangqi tactical guardrails.
pub fn pick_human_line<'a>(
    pos: &Position,
    lines: &'a [SearchLine],
    profile: &HumanProfile,
    seed: u64,
) -> &'a SearchLine {
    if lines.len() <= 1 || profile.temperature_cp <= 0.5 {
        return &lines[0];
    }

    let top = &lines[0];
    // Guardrail 1: Intermediate+ players always play an obvious mate-in-1.
    if top.mate_in == Some(1) && profile.elo >= 1100 {
        return top;
    }

    let top_score = top.score_cp;
    let top_is_mated = top.score_cp <= -MATE_THRESHOLD;

    // Collect eligible candidates within `max_drop_cp` and mate guardrails.
    let mut eligible: Vec<(usize, f64)> = Vec::with_capacity(lines.len());
    for (idx, line) in lines.iter().enumerate() {
        if idx > 0 {
            // Guardrail 2: Don't walk into mate-in-1 when top move survives (elo >= 1200).
            if !top_is_mated && line.mate_in == Some(-1) && profile.elo >= 1200 {
                continue;
            }
            let drop = top_score.saturating_sub(line.score_cp);
            if drop > profile.max_drop_cp {
                continue;
            }
        }
        let perceived =
            (line.score_cp as f64) - subtlety_penalty_cp(pos, line, profile.tactical_blindness_pct);
        eligible.push((idx, perceived));
    }

    if eligible.len() <= 1 {
        return top;
    }

    // Numerically stable Softmax over perceived scores.
    let max_perceived = eligible
        .iter()
        .map(|&(_, s)| s)
        .fold(f64::NEG_INFINITY, f64::max);
    let temp = profile.temperature_cp.max(1.0);
    let mut weights: Vec<(usize, f64)> = Vec::with_capacity(eligible.len());
    let mut sum = 0.0;
    for (idx, s) in eligible {
        let w = ((s - max_perceived) / temp).exp();
        sum += w;
        weights.push((idx, w));
    }
    if sum <= 0.0 || !sum.is_finite() {
        return top;
    }

    // Draw uniform u in [0, 1) from SplitMix64(pos.hash ^ seed).
    let r = splitmix64(pos.hash ^ seed);
    let u = ((r >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    let mut target = u * sum;
    for (idx, w) in weights {
        target -= w;
        if target <= 0.0 {
            return &lines[idx];
        }
    }
    top
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::{SearchConfig, SearchEngine, SearchLimits};
    use crate::types::Move;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;

    #[test]
    fn human_profile_is_monotonic_across_elo_range() {
        let elos = [800u16, 1000, 1300, 1650, 2000, 2350, 2600, 2800];
        let profiles: Vec<HumanProfile> = elos.iter().map(|&e| HumanProfile::from_elo(e)).collect();

        for win in profiles.windows(2) {
            let lo = win[0];
            let hi = win[1];
            assert!(hi.max_depth >= lo.max_depth, "depth must increase with Elo");
            assert!(
                hi.temperature_cp <= lo.temperature_cp,
                "temperature must decrease with Elo"
            );
            assert!(
                hi.max_drop_cp <= lo.max_drop_cp,
                "max_drop must decrease with Elo"
            );
            assert!(
                hi.tactical_blindness_pct <= lo.tactical_blindness_pct,
                "blindness must decrease with Elo"
            );
            if let (Some(n_lo), Some(n_hi)) = (lo.node_budget, hi.node_budget) {
                assert!(n_hi >= n_lo, "node_budget must increase with Elo");
            }
        }
        assert!(profiles.last().unwrap().node_budget.is_none());
    }

    #[test]
    fn mate_in_one_guardrail_protects_intermediate_elo() {
        let pos = Position::startpos();
        let m1 = Move::from_uci("h2e2").unwrap();
        let m2 = Move::from_uci("b0c2").unwrap();
        let mk_line = |mv: Move, score: i32, mate: Option<i32>| SearchLine {
            multipv: 1,
            depth: 4,
            seldepth: 4,
            score_cp: score,
            mate_in: mate,
            wdl: (1000, 0, 0),
            nodes: 100,
            nps: 1000,
            hashfull: 0,
            time_ms: 1,
            pv: vec![mv],
        };
        let lines = vec![mk_line(m1, 30_000, Some(1)), mk_line(m2, 200, None)];
        let prof = HumanProfile::from_elo(1300);
        for seed in 1..=20 {
            let picked = pick_human_line(&pos, &lines, &prof, seed);
            assert_eq!(picked.pv[0], m1);
        }
    }

    #[test]
    fn higher_elo_beats_lower_elo_in_quick_calibration_match() {
        let mut strong = SearchEngine::new(SearchConfig {
            hash_mb: 8,
            threads: 1,
            use_nnue: false,
            limit_strength: true,
            uci_elo: 1850,
            human_seed: 101,
            ..SearchConfig::default()
        });
        let mut weak = SearchEngine::new(SearchConfig {
            hash_mb: 8,
            threads: 1,
            use_nnue: false,
            limit_strength: true,
            uci_elo: 850,
            human_seed: 202,
            ..SearchConfig::default()
        });
        let stop = Arc::new(AtomicBool::new(false));
        let limits = SearchLimits {
            movetime_ms: Some(150),
            ..SearchLimits::default()
        };

        let mut strong_pts = 0.0f64;
        let games = 6;
        for g in 0..games {
            let strong_is_red = g % 2 == 0;
            let mut pos = Position::startpos();
            strong.clear_hash();
            weak.clear_hash();
            strong.config.human_seed = 1000 + g as u64;
            weak.config.human_seed = 2000 + g as u64;

            for _ply in 0..120 {
                let is_strong_turn = (pos.side == crate::types::Color::Red) == strong_is_red;
                let eng = if is_strong_turn {
                    &mut strong
                } else {
                    &mut weak
                };
                let out = eng.search(&pos, &limits, &stop, |_| {});
                if out.bestmove.is_none() {
                    // Current side has no legal move -> loses
                    if !is_strong_turn {
                        strong_pts += 1.0;
                    }
                    break;
                }
                pos.make_move(out.bestmove);
                if pos.halfmove_clock >= 120 {
                    strong_pts += 0.5;
                    break;
                }
            }
            // Adjudicate unfinished games by static material/eval margin
            if pos.halfmove_clock < 120 {
                let mut check_legal = crate::movegen::MoveList::new();
                crate::movegen::generate_legal(&mut pos, &mut check_legal);
                if check_legal.len > 0 {
                    let ev = strong.evaluate_position(&pos);
                    let red_ev = if pos.side == crate::types::Color::Red {
                        ev
                    } else {
                        -ev
                    };
                    let strong_ev = if strong_is_red { red_ev } else { -red_ev };
                    if strong_ev > 150 {
                        strong_pts += 1.0;
                    } else if strong_ev > -150 {
                        strong_pts += 0.5;
                    }
                }
            }
        }
        assert!(
            strong_pts >= 4.0,
            "expected 1850 Elo to dominate 850 Elo, got {strong_pts}/{games}"
        );
    }
}
