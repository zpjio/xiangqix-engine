//! Zero-dependency JSON encoder for `PositionReport` and `MoveReview`.
//!
//! Keeps `xiangqix-engine` 100% pure Rust `std` while providing clean camelCase JSON
//! payloads for UCI extensions, C-ABI FFI, and WASM hosts.

use crate::explain::motifs::TacticalMotif;
use crate::explain::{MoveReview, PositionReport};
use crate::types::Color;

fn push_escaped(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let code = c as u32;
                out.push_str(&format!("\\u{code:04x}"));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn color_str(c: Color) -> &'static str {
    match c {
        Color::Red => "red",
        Color::Black => "black",
    }
}

fn push_motif(out: &mut String, m: &TacticalMotif) {
    out.push('{');
    out.push_str("\"code\":");
    push_escaped(out, m.kind.code());
    out.push_str(",\"labelZh\":");
    push_escaped(out, m.kind.label_zh());
    out.push_str(",\"side\":");
    push_escaped(out, color_str(m.side));
    out.push_str(&format!(",\"severity\":{}", m.severity));
    out.push_str(",\"squares\":[");
    for (i, sq) in m.squares.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_escaped(out, &sq.to_uci());
    }
    out.push_str("],\"detailZh\":");
    push_escaped(out, &m.detail_zh);
    out.push('}');
}

fn push_motifs_array(out: &mut String, motifs: &[TacticalMotif]) {
    out.push('[');
    for (i, m) in motifs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_motif(out, m);
    }
    out.push(']');
}

fn push_string_array(out: &mut String, items: &[String]) {
    out.push('[');
    for (i, s) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_escaped(out, s);
    }
    out.push(']');
}

pub fn encode_position_report(r: &PositionReport) -> String {
    let mut out = String::with_capacity(512);
    out.push('{');
    out.push_str("\"fen\":");
    push_escaped(&mut out, &r.fen);
    out.push_str(",\"sideToMove\":");
    push_escaped(&mut out, color_str(r.side_to_move));
    out.push_str(",\"evalMode\":");
    push_escaped(&mut out, r.eval_mode);
    out.push_str(&format!(
        ",\"scoreCp\":{},\"redCp\":{},\"wdl\":[{},{},{}],\"phase\":",
        r.score_cp, r.red_cp, r.wdl.0, r.wdl.1, r.wdl.2
    ));
    push_escaped(&mut out, r.phase.code());
    out.push_str(&format!(
        ",\"materialDiffCp\":{},\"endgameScale12\":{}",
        r.material_diff_cp, r.endgame_scale_12
    ));
    out.push_str(",\"endgameLabel\":");
    if let Some(lbl) = r.endgame_label {
        push_escaped(&mut out, lbl);
    } else {
        out.push_str("null");
    }
    out.push_str(",\"openingNameZh\":");
    if let Some(op) = r.opening_name_zh {
        push_escaped(&mut out, op);
    } else {
        out.push_str("null");
    }
    out.push_str(",\"motifs\":");
    push_motifs_array(&mut out, &r.motifs);
    out.push_str(",\"summaryZh\":");
    push_escaped(&mut out, &r.summary_zh);
    out.push('}');
    out
}

pub fn encode_move_review(r: &MoveReview) -> String {
    let mut out = String::with_capacity(768);
    out.push('{');
    out.push_str("\"playedUci\":");
    push_escaped(&mut out, &r.played_uci);
    out.push_str(",\"playedZh\":");
    push_escaped(&mut out, &r.played_zh);
    out.push_str(",\"bestUci\":");
    push_escaped(&mut out, &r.best_uci);
    out.push_str(",\"bestZh\":");
    push_escaped(&mut out, &r.best_zh);
    out.push_str(&format!(
        ",\"beforeScoreCp\":{},\"afterPlayedScoreCp\":{},\"lossCp\":{},\"winProbDropBp\":{}",
        r.before_score_cp, r.after_played_score_cp, r.loss_cp, r.win_prob_drop_bp
    ));
    out.push_str(",\"grade\":");
    push_escaped(&mut out, r.grade.code());
    out.push_str(",\"gradeZh\":");
    push_escaped(&mut out, r.grade.label_zh());
    out.push_str(",\"pvBestZh\":");
    push_string_array(&mut out, &r.pv_best_zh);
    out.push_str(",\"pvRefutationZh\":");
    push_string_array(&mut out, &r.pv_refutation_zh);
    out.push_str(",\"newBlunderMotifs\":");
    push_motifs_array(&mut out, &r.new_blunder_motifs);
    out.push_str(",\"missedMotifs\":");
    push_motifs_array(&mut out, &r.missed_motifs);
    out.push_str(",\"explanationZh\":");
    push_escaped(&mut out, &r.explanation_zh);
    out.push('}');
    out
}
