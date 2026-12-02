//! Explainable Xiangqi game review and tactical diagnosis API.
//!
//! Provides structured position reports (`PositionReport`) and move-vs-bestmove
//! comparative explanations (`MoveReview`) backed by deterministic Xiangqi motif detection.

pub mod json;
pub mod motifs;

use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use crate::endgame::{compute_endgame_scale_12, EndgameMaterial};
use crate::eval::{HceEvaluator, NnueWeights};
use crate::position::Position;
use crate::search::alphabeta::compute_wdl;
use crate::search::see::piece_see_value;
use crate::search::{SearchEngine, SearchLimits};
use crate::types::{Color, Move, PieceKind};

pub use motifs::{detect_motifs, endgame_fortress_label, TacticalMotif, TacticalMotifKind};

/// High-level game stage classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhaseKind {
    Opening,
    Middlegame,
    Endgame,
}

impl PhaseKind {
    pub const fn code(self) -> &'static str {
        match self {
            Self::Opening => "opening",
            Self::Middlegame => "middlegame",
            Self::Endgame => "endgame",
        }
    }

    pub const fn label_zh(self) -> &'static str {
        match self {
            Self::Opening => "开局",
            Self::Middlegame => "中局",
            Self::Endgame => "残局",
        }
    }
}

/// Move quality classification aligned with commercial Xiangqi review UIs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoveGrade {
    Brilliant,
    Great,
    Good,
    Inaccuracy,
    Mistake,
    Blunder,
}

impl MoveGrade {
    pub const fn code(self) -> &'static str {
        match self {
            Self::Brilliant => "brilliant",
            Self::Great => "great",
            Self::Good => "good",
            Self::Inaccuracy => "inaccuracy",
            Self::Mistake => "mistake",
            Self::Blunder => "blunder",
        }
    }

    pub const fn label_zh(self) -> &'static str {
        match self {
            Self::Brilliant => "妙",
            Self::Great => "优",
            Self::Good => "良",
            Self::Inaccuracy => "缓",
            Self::Mistake => "失",
            Self::Blunder => "败",
        }
    }
}

/// Structured static + tactical diagnosis of a single board position.
#[derive(Clone, Debug)]
pub struct PositionReport {
    pub fen: String,
    pub side_to_move: Color,
    pub eval_mode: &'static str,
    pub score_cp: i32,
    pub red_cp: i32,
    pub wdl: (u32, u32, u32),
    pub phase: PhaseKind,
    /// Raw material balance in centipawns from Red's perspective (`+` = Red ahead).
    pub material_diff_cp: i32,
    pub endgame_scale_12: i32,
    pub endgame_label: Option<&'static str>,
    pub opening_name_zh: Option<&'static str>,
    pub motifs: Vec<TacticalMotif>,
    pub summary_zh: String,
}

impl PositionReport {
    pub fn to_json(&self) -> String {
        json::encode_position_report(self)
    }
}

/// Comparative review of a played move versus the engine's recommended best move.
#[derive(Clone, Debug)]
pub struct MoveReview {
    pub played_uci: String,
    pub played_zh: String,
    pub best_uci: String,
    pub best_zh: String,
    /// Engine score (mover's perspective) before the move.
    pub before_score_cp: i32,
    /// Engine score (mover's perspective) after the played move.
    pub after_played_score_cp: i32,
    /// Estimated centipawn loss (`>= 0`).
    pub loss_cp: i32,
    /// Win-probability drop in basis points (`0..=10000`).
    pub win_prob_drop_bp: u16,
    pub grade: MoveGrade,
    pub pv_best_zh: Vec<String>,
    pub pv_refutation_zh: Vec<String>,
    /// Vulnerabilities or opponent threats newly exposed after playing `played`.
    pub new_blunder_motifs: Vec<TacticalMotif>,
    /// Strong tactical motifs that `bestmove` would have created.
    pub missed_motifs: Vec<TacticalMotif>,
    pub explanation_zh: String,
}

impl MoveReview {
    pub fn to_json(&self) -> String {
        json::encode_move_review(self)
    }
}

fn material_diff_red(pos: &Position) -> i32 {
    let mut diff = 0i32;
    for kind in [
        PieceKind::Rook,
        PieceKind::Cannon,
        PieceKind::Knight,
        PieceKind::Advisor,
        PieceKind::Elephant,
        PieceKind::Pawn,
    ] {
        let v = piece_see_value(kind);
        let r = pos.piece_counts[Color::Red.index()][kind.index()] as i32;
        let b = pos.piece_counts[Color::Black.index()][kind.index()] as i32;
        diff += (r - b) * v;
    }
    diff
}

fn classify_phase(pos: &Position) -> PhaseKind {
    if pos.phase <= 10 {
        PhaseKind::Endgame
    } else if pos.fullmove_number <= 10 && pos.phase >= 24 {
        PhaseKind::Opening
    } else {
        PhaseKind::Middlegame
    }
}

fn cp_to_win_prob(cp: i32) -> f64 {
    1.0 / (1.0 + (-0.004 * (cp as f64)).exp())
}

fn format_pv_chinese(pos: &Position, pv: &[Move], max_len: usize) -> Vec<String> {
    let mut work = pos.clone();
    let mut out = Vec::new();
    for &mv in pv.iter().take(max_len) {
        if mv.is_none() {
            break;
        }
        let zh = work.move_to_chinese(mv).unwrap_or_else(|_| mv.to_uci());
        out.push(zh);
        if work.try_make_move(mv).is_none() {
            break;
        }
    }
    out
}

/// Produces a structured static & tactical diagnosis for `pos`.
pub fn analyze_position_report(
    pos: &Position,
    active_nnue: Option<&NnueWeights>,
) -> PositionReport {
    let eval_mode = if active_nnue.is_some() { "nnue" } else { "hce" };
    let score_cp = HceEvaluator::evaluate_position(pos, active_nnue);
    let red_cp = if pos.side == Color::Red {
        score_cp
    } else {
        -score_cp
    };
    let wdl = compute_wdl(score_cp, None, pos.phase);
    let phase = classify_phase(pos);
    let material_diff_cp = material_diff_red(pos);

    let us = EndgameMaterial::from_position(pos, pos.side);
    let them = EndgameMaterial::from_position(pos, pos.side.opposite());
    let endgame_scale_12 = compute_endgame_scale_12(&us, &them, score_cp);
    let endgame_label = endgame_fortress_label(pos, score_cp);
    let opening_name_zh = crate::openings::identify_opening(pos);
    let motifs = detect_motifs(pos, score_cp);

    let eval_desc = if red_cp >= 300 {
        "红方大优"
    } else if red_cp >= 100 {
        "红方占优"
    } else if red_cp <= -300 {
        "黑方大优"
    } else if red_cp <= -100 {
        "黑方占优"
    } else {
        "双方均势"
    };

    let mut summary_zh = format!(
        "{}阶段，{}（红方视角 {:+} 分）",
        phase.label_zh(),
        eval_desc,
        red_cp
    );
    if let Some(op) = opening_name_zh {
        summary_zh.push_str(&format!("，布局：{op}"));
    }
    if let Some(eg) = endgame_label {
        summary_zh.push_str(&format!("，属于{eg}"));
    }
    if !motifs.is_empty() {
        let top_labels: Vec<&str> = motifs.iter().take(3).map(|m| m.kind.label_zh()).collect();
        summary_zh.push_str(&format!("；关键特征：{}", top_labels.join("、")));
    }
    summary_zh.push('。');

    PositionReport {
        fen: pos.to_fen(),
        side_to_move: pos.side,
        eval_mode,
        score_cp,
        red_cp,
        wdl,
        phase,
        material_diff_cp,
        endgame_scale_12,
        endgame_label,
        opening_name_zh,
        motifs,
        summary_zh,
    }
}

/// Compares `played` against the engine's best move at `pos` and produces an explainable
/// `MoveReview` including Chinese PV notation, blunder motifs, and missed tactical motifs.
pub fn review_move(
    engine: &mut SearchEngine,
    pos: &Position,
    played: Move,
    limits: &SearchLimits,
) -> Result<MoveReview, String> {
    let mut work = pos.clone();
    if !work.is_pseudo_legal(played) || !work.is_legal_pseudo_move(played) {
        return Err(format!(
            "illegal move '{}' for given position",
            played.to_uci()
        ));
    }
    let played = Move::new(
        played.from_sq(),
        played.to_sq(),
        pos.piece_at(played.to_sq()).is_some(),
    );

    let mover = pos.side;
    let played_uci = played.to_uci();
    let played_zh = pos
        .move_to_chinese(played)
        .unwrap_or_else(|_| played_uci.clone());

    let stop = Arc::new(AtomicBool::new(false));
    let best_outcome = engine.search(pos, limits, &stop, |_| {});
    let best_mv = if best_outcome.bestmove.is_none() {
        played
    } else {
        best_outcome.bestmove
    };
    let best_uci = best_mv.to_uci();
    let best_zh = pos
        .move_to_chinese(best_mv)
        .unwrap_or_else(|_| best_uci.clone());
    let before_score_cp = best_outcome
        .lines
        .first()
        .map(|l| l.score_cp)
        .unwrap_or_else(|| engine.evaluate_position(pos));
    let pv_best_zh = best_outcome
        .lines
        .first()
        .map(|l| format_pv_chinese(pos, &l.pv, 6))
        .unwrap_or_else(|| vec![best_zh.clone()]);

    let is_best = played.same_coords(best_mv);

    let mut after_played_pos = pos.clone();
    after_played_pos.make_move(played);

    let (after_played_score_cp, pv_refutation_zh) = if is_best {
        (before_score_cp, Vec::new())
    } else {
        let ref_outcome = engine.search(&after_played_pos, limits, &stop, |_| {});
        let opp_score = ref_outcome
            .lines
            .first()
            .map(|l| l.score_cp)
            .unwrap_or_else(|| engine.evaluate_position(&after_played_pos));
        let ref_pv = ref_outcome
            .lines
            .first()
            .map(|l| format_pv_chinese(&after_played_pos, &l.pv, 5))
            .unwrap_or_default();
        (-opp_score, ref_pv)
    };

    let raw_loss_cp = if is_best {
        0
    } else {
        before_score_cp.saturating_sub(after_played_score_cp).max(0)
    };
    let before_wp = cp_to_win_prob(before_score_cp);
    let after_wp = cp_to_win_prob(after_played_score_cp);
    let wp_drop = (before_wp - after_wp).max(0.0);
    let win_prob_drop_bp = (wp_drop * 10_000.0).round().clamp(0.0, 10_000.0) as u16;

    // Cap perceived loss when already overwhelmingly won (matches desktop review UX)
    let loss_cp = if before_wp >= 0.94 && after_wp >= 0.88 {
        raw_loss_cp.min(60)
    } else {
        raw_loss_cp
    };

    let grade = if is_best {
        MoveGrade::Brilliant
    } else if loss_cp < 30 {
        MoveGrade::Great
    } else if loss_cp < 80 {
        MoveGrade::Good
    } else if loss_cp < 160 {
        MoveGrade::Inaccuracy
    } else if loss_cp < 300 {
        MoveGrade::Mistake
    } else {
        MoveGrade::Blunder
    };

    // Diff tactical motifs: before vs after played vs after bestmove
    let before_motifs = detect_motifs(pos, before_score_cp);
    let after_played_motifs = detect_motifs(&after_played_pos, -after_played_score_cp);

    let mut after_best_pos = pos.clone();
    after_best_pos.make_move(best_mv);
    let after_best_motifs = detect_motifs(&after_best_pos, -before_score_cp);

    let opp = mover.opposite();
    let new_blunder_motifs: Vec<TacticalMotif> = if is_best {
        Vec::new()
    } else {
        after_played_motifs
            .into_iter()
            .filter(|m| {
                let hurts_mover = (m.side == opp && m.severity >= 3)
                    || (m.side == mover
                        && matches!(
                            m.kind,
                            TacticalMotifKind::HangingPiece
                                | TacticalMotifKind::ExposedKing
                                | TacticalMotifKind::PerpetualCheckViolation
                                | TacticalMotifKind::PerpetualChaseViolation
                        ));
                let already_present = before_motifs
                    .iter()
                    .any(|b| b.kind == m.kind && b.side == m.side);
                hurts_mover && !already_present
            })
            .take(3)
            .collect()
    };

    let missed_motifs: Vec<TacticalMotif> = if is_best || loss_cp < 80 {
        Vec::new()
    } else {
        after_best_motifs
            .into_iter()
            .filter(|m| {
                m.side == mover
                    && m.severity >= 3
                    && !matches!(
                        m.kind,
                        TacticalMotifKind::HangingPiece | TacticalMotifKind::ExposedKing
                    )
                    && !before_motifs
                        .iter()
                        .any(|b| b.kind == m.kind && b.side == m.side)
            })
            .take(3)
            .collect()
    };

    let explanation_zh = build_move_explanation_zh(
        &played_zh,
        &best_zh,
        grade,
        loss_cp,
        &new_blunder_motifs,
        &missed_motifs,
        &pv_refutation_zh,
    );

    Ok(MoveReview {
        played_uci,
        played_zh,
        best_uci,
        best_zh,
        before_score_cp,
        after_played_score_cp,
        loss_cp,
        win_prob_drop_bp,
        grade,
        pv_best_zh,
        pv_refutation_zh,
        new_blunder_motifs,
        missed_motifs,
        explanation_zh,
    })
}

fn build_move_explanation_zh(
    played_zh: &str,
    best_zh: &str,
    grade: MoveGrade,
    loss_cp: i32,
    blunder_motifs: &[TacticalMotif],
    missed_motifs: &[TacticalMotif],
    refutation_pv: &[String],
) -> String {
    match grade {
        MoveGrade::Brilliant => format!("实战 {played_zh} 与引擎推荐一致，属于本局面最佳着法。"),
        MoveGrade::Great => {
            format!("实战 {played_zh} 稳健有力（仅与推荐 {best_zh} 相差 {loss_cp} 分）。")
        }
        MoveGrade::Good => {
            format!("实战 {played_zh} 可行，但略缓于推荐 {best_zh}（损失约 {loss_cp} 分）。")
        }
        MoveGrade::Inaccuracy | MoveGrade::Mistake | MoveGrade::Blunder => {
            let mut msg = format!(
                "实战 {played_zh} 评为「{}」（损失约 {loss_cp} 分）",
                grade.label_zh()
            );
            if let Some(m) = blunder_motifs.first() {
                msg.push_str(&format!("，导致{}", m.detail_zh));
            }
            if let Some(m) = missed_motifs.first() {
                msg.push_str(&format!("；原本走 {best_zh} 可形成{}", m.kind.label_zh()));
            } else {
                msg.push_str(&format!("；推荐改走 {best_zh}"));
            }
            if !refutation_pv.is_empty() {
                let line: Vec<&str> = refutation_pv.iter().take(3).map(String::as_str).collect();
                msg.push_str(&format!("（对手反击参考：{}）", line.join(" ")));
            }
            msg.push('。');
            msg
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::SearchConfig;

    fn has_motif(fen: &str, kind: TacticalMotifKind) -> bool {
        let pos = Position::from_fen(fen).expect("valid fen");
        let report = analyze_position_report(&pos, None);
        report.motifs.iter().any(|m| m.kind == kind)
    }

    #[test]
    fn detects_classical_xiangqi_attacking_and_positional_motifs() {
        // 1. Hollow Cannon (空头炮)
        assert!(has_motif(
            "4k4/9/9/9/9/9/9/4C4/9/4K4 w - - 0 1",
            TacticalMotifKind::HollowCannon
        ));
        // 2. Central Cannon (当头炮)
        assert!(has_motif(
            "4k4/4a4/9/9/9/9/9/4C4/9/4K4 w - - 0 1",
            TacticalMotifKind::CentralCannon
        ));
        // 3. Double Cannon (重炮)
        assert!(has_motif(
            "4k4/9/9/9/4C4/9/9/4C4/9/4K4 w - - 0 1",
            TacticalMotifKind::DoubleCannon
        ));
        // 4. Smothered Mate (闷宫)
        assert!(has_motif(
            "3aka3/4r4/9/9/9/9/9/4C4/9/4K4 b - - 0 1",
            TacticalMotifKind::SmotheredMate
        ));
        // 5. Iron Bolt (铁门栓)
        assert!(has_motif(
            "4k4/4a4/9/3R5/9/9/9/4C4/9/4K4 w - - 0 1",
            TacticalMotifKind::IronBolt
        ));
        // 6. Crouching Horse (卧槽马)
        assert!(has_motif(
            "4k4/9/2N6/9/9/9/9/9/9/4K4 w - - 0 1",
            TacticalMotifKind::CrouchingHorse
        ));
        // 7. Corner Horse (挂角马)
        assert!(has_motif(
            "4k4/9/3N5/9/9/9/9/9/9/4K4 w - - 0 1",
            TacticalMotifKind::CornerHorse
        ));
        // 8. Double Rook Mate (双车错)
        assert!(has_motif(
            "3k5/R8/1R7/9/9/9/9/9/9/4K4 w - - 0 1",
            TacticalMotifKind::DoubleRookMate
        ));
        // 9. Connected Rooks (双车联通)
        assert!(has_motif(
            "4k4/9/9/9/R3R4/9/9/9/9/4K4 w - - 0 1",
            TacticalMotifKind::ConnectedRooks
        ));
        // 10. Fork Attack (捉双)
        assert!(has_motif(
            "4k4/9/9/2r1r4/9/3N5/9/9/9/4K4 w - - 0 1",
            TacticalMotifKind::ForkAttack
        ));
        // 11. Pin (牵制)
        assert!(has_motif(
            "4k4/9/4r4/9/4R4/9/9/9/9/4K4 w - - 0 1",
            TacticalMotifKind::Pin
        ));
        // 12. Hanging Piece (悬子)
        assert!(has_motif(
            "4k4/9/9/9/4r4/9/4R4/9/9/4K4 b - - 0 1",
            TacticalMotifKind::HangingPiece
        ));
        // 13. Exposed King (将帅暴露)
        assert!(has_motif(
            "4k4/9/9/9/r3c4/9/9/9/9/4K4 w - - 0 1",
            TacticalMotifKind::ExposedKing
        ));
        // 14. Crossed River Pawn (过河兵逼宫)
        assert!(has_motif(
            "4k4/9/9/4P4/9/9/9/9/9/4K4 w - - 0 1",
            TacticalMotifKind::CrossedRiverPawn
        ));
        // 15. Endgame Fortress Draw (单车对士象全例和)
        assert!(has_motif(
            "2bakab2/9/9/9/9/9/4R4/9/9/4K4 w - - 0 1",
            TacticalMotifKind::EndgameFortressDraw
        ));
        // 16. Sixty-move draw near
        assert!(has_motif(
            "4k4/9/9/9/9/9/9/9/9/4K4 w - - 104 60",
            TacticalMotifKind::SixtyMoveDrawNear
        ));
    }

    #[test]
    fn report_json_and_move_review_work_end_to_end() {
        let pos = Position::from_fen("4k4/9/9/9/4r4/9/4R4/9/9/3K5 w - - 0 1").unwrap();
        let report = analyze_position_report(&pos, None);
        let json_str = report.to_json();
        assert!(json_str.starts_with('{') && json_str.ends_with('}'));
        assert!(json_str.contains("\"evalMode\":\"hce\""));
        assert!(json_str.contains("\"motifs\":["));

        // Red can capture Black's undefended Rook `e3e5`; playing `e3a3` is a massive blunder.
        let mut engine = SearchEngine::new(SearchConfig {
            hash_mb: 8,
            threads: 1,
            use_nnue: false,
            ..SearchConfig::default()
        });
        let limits = SearchLimits {
            depth: Some(4),
            ..SearchLimits::default()
        };
        let blunder = Move::from_uci("e3a3").unwrap();
        let review = review_move(&mut engine, &pos, blunder, &limits).expect("review succeeds");
        assert_eq!(review.best_uci, "e3e5");
        assert!(matches!(
            review.grade,
            MoveGrade::Mistake | MoveGrade::Blunder
        ));
        assert!(review.loss_cp >= 200);
        let review_json = review.to_json();
        assert!(review_json.contains("\"playedUci\":\"e3a3\""));
        assert!(review_json.contains("\"bestUci\":\"e3e5\""));
        assert!(!review.explanation_zh.is_empty());

        // Non-pseudo-legal move must be rejected cleanly
        let bogus = Move::from_uci("a0i9").unwrap();
        assert!(review_move(&mut engine, &pos, bogus, &limits).is_err());
    }
}
