//! Pure-Rust exact retrograde endgame tablebase generator (`.xqtb` v1).
//!
//! Enumerates all legal Xiangqi positions for a specified material signature (e.g. `KRvK`,
//! `KRvKAA`, `KRvKEE`, `KRvKAE`, `KNvK`, `KNvKA`, `KNvKE`, `KCAvK`, `KPvK`) and solves exact
//! Win / Draw / Loss (`TbWdl`) and Distance-to-Conversion/Mate (`dtc`) via bucket-queued
//! retrograde BFS, resolving capture transitions into previously solved sub-material tables.

use std::collections::{BTreeMap, HashMap};

use crate::movegen::{generate_legal, MoveList};
use crate::position::Position;
use crate::tb::{Tablebase, TbWdl};
use crate::types::{Color, Move, Piece, PieceKind, Square, NUM_SQUARES};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MaterialSignature {
    pub red: Vec<PieceKind>,
    pub black: Vec<PieceKind>,
}

impl MaterialSignature {
    /// Parses signatures like `"KRvKAA"`, `"KNvKE"`, `"KRvK"`, `"KCAvK"`.
    /// Each side must contain exactly one `'K'`.
    pub fn parse(spec: &str) -> Result<Self, String> {
        let trimmed = spec.trim();
        let (lhs, rhs) = trimmed
            .split_once('v')
            .or_else(|| trimmed.split_once('V'))
            .ok_or_else(|| {
                format!("invalid material signature '{spec}', expected <Red>v<Black> (e.g. KRvKAA)")
            })?;
        let parse_side = |s: &str| -> Result<Vec<PieceKind>, String> {
            let mut out = Vec::new();
            let mut kings = 0usize;
            for ch in s.trim().chars() {
                let kind = match ch.to_ascii_uppercase() {
                    'K' => {
                        kings += 1;
                        PieceKind::King
                    }
                    'A' => PieceKind::Advisor,
                    'E' | 'B' => PieceKind::Elephant,
                    'N' | 'H' => PieceKind::Knight,
                    'R' => PieceKind::Rook,
                    'C' => PieceKind::Cannon,
                    'P' => PieceKind::Pawn,
                    _ => return Err(format!("unknown piece code '{ch}' in '{spec}'")),
                };
                out.push(kind);
            }
            if kings != 1 {
                return Err(format!("each side in '{spec}' must have exactly 1 King"));
            }
            // Canonical order: King first, then descending strength so permutations match canonically.
            out[1..].sort_by_key(|k| k.index());
            Ok(out)
        };
        let red = parse_side(lhs)?;
        let black = parse_side(rhs)?;
        Ok(Self { red, black })
    }

    pub fn canonical_name(&self) -> String {
        let fmt_side = |kinds: &[PieceKind]| -> String {
            kinds
                .iter()
                .map(|k| match k {
                    PieceKind::King => 'K',
                    PieceKind::Advisor => 'A',
                    PieceKind::Elephant => 'E',
                    PieceKind::Knight => 'N',
                    PieceKind::Rook => 'R',
                    PieceKind::Cannon => 'C',
                    PieceKind::Pawn => 'P',
                })
                .collect()
        };
        format!("{}v{}", fmt_side(&self.red), fmt_side(&self.black))
    }

    /// Recursively computes all strict capture sub-signatures needed before generating `self`.
    pub fn dependency_order(&self) -> Vec<MaterialSignature> {
        let mut seen = std::collections::HashSet::new();
        let mut order = Vec::new();
        fn dfs(
            sig: &MaterialSignature,
            seen: &mut std::collections::HashSet<MaterialSignature>,
            order: &mut Vec<MaterialSignature>,
        ) {
            if !seen.insert(sig.clone()) {
                return;
            }
            // Any non-King piece on Red or Black can be captured into a smaller table.
            for idx in 1..sig.red.len() {
                let mut child = sig.clone();
                child.red.remove(idx);
                dfs(&child, seen, order);
            }
            for idx in 1..sig.black.len() {
                let mut child = sig.clone();
                child.black.remove(idx);
                dfs(&child, seen, order);
            }
            order.push(sig.clone());
        }
        dfs(self, &mut seen, &mut order);
        order
    }
}

fn legal_squares_for(color: Color, kind: PieceKind) -> Vec<Square> {
    let mut out = Vec::new();
    match (color, kind) {
        (Color::Red, PieceKind::King) => {
            for r in 0..=2u8 {
                for f in 3..=5u8 {
                    out.push(Square::new(f, r).unwrap());
                }
            }
        }
        (Color::Black, PieceKind::King) => {
            for r in 7..=9u8 {
                for f in 3..=5u8 {
                    out.push(Square::new(f, r).unwrap());
                }
            }
        }
        (Color::Red, PieceKind::Advisor) => {
            for (f, r) in [(3, 0), (5, 0), (4, 1), (3, 2), (5, 2)] {
                out.push(Square::new(f, r).unwrap());
            }
        }
        (Color::Black, PieceKind::Advisor) => {
            for (f, r) in [(3, 9), (5, 9), (4, 8), (3, 7), (5, 7)] {
                out.push(Square::new(f, r).unwrap());
            }
        }
        (Color::Red, PieceKind::Elephant) => {
            for (f, r) in [(2, 0), (6, 0), (0, 2), (4, 2), (8, 2), (2, 4), (6, 4)] {
                out.push(Square::new(f, r).unwrap());
            }
        }
        (Color::Black, PieceKind::Elephant) => {
            for (f, r) in [(2, 9), (6, 9), (0, 7), (4, 7), (8, 7), (2, 5), (6, 5)] {
                out.push(Square::new(f, r).unwrap());
            }
        }
        (Color::Red, PieceKind::Pawn) => {
            for r in 3..=9u8 {
                for f in 0..9u8 {
                    if r <= 4 && (f & 1) == 1 {
                        continue;
                    }
                    out.push(Square::new(f, r).unwrap());
                }
            }
        }
        (Color::Black, PieceKind::Pawn) => {
            for r in 0..=6u8 {
                for f in 0..9u8 {
                    if r >= 5 && (f & 1) == 1 {
                        continue;
                    }
                    out.push(Square::new(f, r).unwrap());
                }
            }
        }
        _ => {
            for idx in 0..NUM_SQUARES {
                out.push(Square::from_index_unchecked(idx as u8));
            }
        }
    }
    out
}

#[derive(Clone, Copy)]
struct PieceSlot {
    piece: Piece,
    min_sq_if_same_as_prev: bool,
}

fn enumerate_signature_positions(sig: &MaterialSignature) -> Vec<Position> {
    let mut slots: Vec<PieceSlot> = Vec::with_capacity(sig.red.len() + sig.black.len());
    let mut sq_lists: Vec<Vec<Square>> = Vec::with_capacity(sig.red.len() + sig.black.len());

    let mut push_side = |color: Color, kinds: &[PieceKind]| {
        let mut prev_kind: Option<PieceKind> = None;
        for &k in kinds {
            slots.push(PieceSlot {
                piece: Piece::new(color, k),
                min_sq_if_same_as_prev: prev_kind == Some(k),
            });
            sq_lists.push(legal_squares_for(color, k));
            prev_kind = Some(k);
        }
    };
    push_side(Color::Red, &sig.red);
    push_side(Color::Black, &sig.black);

    let mut used = [false; NUM_SQUARES];
    let mut chosen = vec![Square::from_index_unchecked(0); slots.len()];
    let mut positions = Vec::new();

    #[allow(clippy::too_many_arguments)]
    fn backtrack(
        depth: usize,
        prev_sq: usize,
        slots: &[PieceSlot],
        sq_lists: &[Vec<Square>],
        used: &mut [bool; NUM_SQUARES],
        chosen: &mut [Square],
        positions: &mut Vec<Position>,
    ) {
        if depth == slots.len() {
            let mut pairs = Vec::with_capacity(slots.len());
            for (&slot, &sq) in slots.iter().zip(chosen.iter()) {
                pairs.push((sq, slot.piece));
            }
            for side in [Color::Red, Color::Black] {
                let pos = Position::from_pieces(side, &pairs);
                if pos.kings_facing() {
                    continue;
                }
                if pos.is_in_check(side.opposite()) {
                    continue;
                }
                positions.push(pos);
            }
            return;
        }
        let min_idx = if slots[depth].min_sq_if_same_as_prev {
            prev_sq + 1
        } else {
            0
        };
        for &sq in &sq_lists[depth] {
            let si = sq.index();
            if si < min_idx || used[si] {
                continue;
            }
            used[si] = true;
            chosen[depth] = sq;
            backtrack(depth + 1, si, slots, sq_lists, used, chosen, positions);
            used[si] = false;
        }
    }

    backtrack(
        0,
        0,
        &slots,
        &sq_lists,
        &mut used,
        &mut chosen,
        &mut positions,
    );
    positions
}

pub type TbEntryMap = BTreeMap<u64, (TbWdl, Option<u8>, Option<Move>)>;

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum SolveState {
    Unknown = 0,
    Win = 1,
    Loss = 2,
}

/// Generates and solves `sig` (along with any needed smaller capture sub-signatures unless already
/// present in `existing_tb`), returning canonical `.xqtb` entries for `sig` alone and statistics.
pub fn generate_tablebase_entries(
    sig: &MaterialSignature,
    sub_tb: &Tablebase,
) -> Result<(TbEntryMap, [usize; 3]), String> {
    let positions = enumerate_signature_positions(sig);
    let n = positions.len();
    if n == 0 {
        return Ok((BTreeMap::new(), [0, 0, 0]));
    }

    let mut hash_to_idx: HashMap<u64, u32> = HashMap::with_capacity(n * 2);
    for (idx, pos) in positions.iter().enumerate() {
        hash_to_idx.insert(pos.hash, idx as u32);
    }

    let mut state = vec![SolveState::Unknown; n];
    let mut dtc = vec![255u8; n];
    let mut bestmove = vec![Move::NONE; n];
    let mut out_deg = vec![0u16; n];
    let mut has_draw_cap = vec![false; n];
    let mut draw_cap_mv = vec![Move::NONE; n];
    let mut cap_win_dtc = vec![u16::MAX; n];
    let mut preds: Vec<Vec<(u32, u16)>> = vec![Vec::new(); n];

    let mut loss_queue: Vec<Vec<u32>> = vec![Vec::new(); 256];
    let mut win_queue: Vec<Vec<u32>> = vec![Vec::new(); 256];
    let mut win_cap_buckets: Vec<Vec<(u32, Move)>> = vec![Vec::new(); 256];

    let mut legal = MoveList::new();
    for (idx, orig_pos) in positions.iter().enumerate() {
        let mut pos = orig_pos.clone();
        generate_legal(&mut pos, &mut legal);
        if legal.len == 0 {
            state[idx] = SolveState::Loss;
            dtc[idx] = 0;
            loss_queue[0].push(idx as u32);
            continue;
        }

        let mut min_win_dtc = u16::MAX;
        let mut min_win_mv = Move::NONE;
        let mut safe_non_caps = 0u16;

        for &mv in legal.as_slice() {
            let undo = pos.make_move(mv);
            if undo.captured.is_some() {
                if let Some(sub) = sub_tb.probe(&pos) {
                    match sub.wdl {
                        TbWdl::Loss => {
                            let child_d = sub.dtc.unwrap_or(0) as u16;
                            let cand_d = (child_d + 1).min(254);
                            if cand_d < min_win_dtc {
                                min_win_dtc = cand_d;
                                min_win_mv = mv;
                            }
                        }
                        TbWdl::Draw => {
                            has_draw_cap[idx] = true;
                            if draw_cap_mv[idx].is_none() {
                                draw_cap_mv[idx] = mv;
                            }
                        }
                        TbWdl::Win => {}
                    }
                }
            } else if let Some(&child_idx) = hash_to_idx.get(&pos.hash) {
                safe_non_caps += 1;
                preds[child_idx as usize].push((idx as u32, mv.raw_without_flags()));
            }
            pos.unmake_move(mv, undo);
        }

        if min_win_dtc < u16::MAX {
            cap_win_dtc[idx] = min_win_dtc;
            win_cap_buckets[min_win_dtc as usize].push((idx as u32, min_win_mv));
        }
        out_deg[idx] = safe_non_caps;
        if safe_non_caps == 0 && !has_draw_cap[idx] && min_win_dtc == u16::MAX {
            state[idx] = SolveState::Loss;
            dtc[idx] = 0;
            loss_queue[0].push(idx as u32);
        }
    }

    for d in 0usize..255 {
        // 1) Process Loss(d): unresolved predecessors win in (d + 1) plies.
        let next_d_usize = (d + 1).min(254);
        let next_d = next_d_usize as u8;
        let losses_here = std::mem::take(&mut loss_queue[d]);
        for u in losses_here {
            for &(p_idx, mv_raw) in &preds[u as usize] {
                let pi = p_idx as usize;
                if state[pi] == SolveState::Unknown {
                    state[pi] = SolveState::Win;
                    dtc[pi] = next_d;
                    bestmove[pi] = Move(mv_raw);
                    win_queue[next_d_usize].push(p_idx);
                }
            }
        }

        // 2) Inject capture wins at depth `d` that were not preempted by a shorter mate/win.
        if d > 0 {
            for (u, mv) in std::mem::take(&mut win_cap_buckets[d]) {
                let ui = u as usize;
                if state[ui] == SolveState::Unknown {
                    state[ui] = SolveState::Win;
                    dtc[ui] = d as u8;
                    bestmove[ui] = mv;
                    win_queue[d].push(u);
                }
            }
        }

        // 3) Process Win(d): decrement unresolved non-capture out-degree of predecessors.
        let wins_here = std::mem::take(&mut win_queue[d]);
        for u in wins_here {
            for &(p_idx, mv_raw) in &preds[u as usize] {
                let pi = p_idx as usize;
                if state[pi] != SolveState::Unknown {
                    continue;
                }
                if out_deg[pi] > 0 {
                    out_deg[pi] -= 1;
                    if out_deg[pi] == 0 && !has_draw_cap[pi] && cap_win_dtc[pi] == u16::MAX {
                        state[pi] = SolveState::Loss;
                        dtc[pi] = next_d;
                        bestmove[pi] = Move(mv_raw);
                        loss_queue[next_d_usize].push(p_idx);
                    }
                }
            }
        }
    }

    // Remaining Unknown states cannot be forced to lose => exact Draws.
    let mut counts = [0usize; 3]; // [Win, Draw, Loss]
    let mut entries = BTreeMap::new();
    for (idx, pos) in positions.iter().enumerate() {
        let (wdl, d_opt, mut mv_opt) = match state[idx] {
            SolveState::Win => {
                counts[0] += 1;
                (
                    TbWdl::Win,
                    Some(dtc[idx]),
                    (!bestmove[idx].is_none()).then_some(bestmove[idx]),
                )
            }
            SolveState::Loss => {
                counts[2] += 1;
                (
                    TbWdl::Loss,
                    Some(dtc[idx]),
                    (!bestmove[idx].is_none()).then_some(bestmove[idx]),
                )
            }
            SolveState::Unknown => {
                counts[1] += 1;
                let mut draw_mv = if has_draw_cap[idx] && !draw_cap_mv[idx].is_none() {
                    Some(draw_cap_mv[idx])
                } else {
                    None
                };
                if draw_mv.is_none() {
                    let mut work = pos.clone();
                    generate_legal(&mut work, &mut legal);
                    for &cand in legal.as_slice() {
                        let undo = work.make_move(cand);
                        let is_draw = if undo.captured.is_none() {
                            hash_to_idx
                                .get(&work.hash)
                                .is_some_and(|&ci| !matches!(state[ci as usize], SolveState::Win))
                        } else {
                            false
                        };
                        work.unmake_move(cand, undo);
                        if is_draw {
                            draw_mv = Some(cand);
                            break;
                        }
                    }
                }
                (TbWdl::Draw, None, draw_mv)
            }
        };
        if mv_opt.is_some_and(Move::is_none) {
            mv_opt = None;
        }
        entries.insert(pos.hash, (wdl, d_opt, mv_opt));
    }

    Ok((entries, counts))
}

/// Generates `.xqtb` bytes for `sig` after solving all required capture sub-material signatures.
pub fn build_tablebase_family(sig: &MaterialSignature) -> Result<(Vec<u8>, [usize; 3]), String> {
    let order = sig.dependency_order();
    let mut combined_tb = Tablebase::new();
    let mut target_bytes = Vec::new();
    let mut target_counts = [0usize; 3];

    for (i, sub_sig) in order.iter().enumerate() {
        let (entries, counts) = generate_tablebase_entries(sub_sig, &combined_tb)?;
        let bytes = Tablebase::encode_entries(&entries);
        if i + 1 == order.len() {
            target_bytes = bytes;
            target_counts = counts;
        } else {
            combined_tb.add_bytes(std::sync::Arc::from(bytes))?;
        }
    }

    Ok((target_bytes, target_counts))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn kr_vs_k_exact_retrograde_matches_basic_mate_rules() {
        let sig = MaterialSignature::parse("KRvK").unwrap();
        let (bytes, counts) = build_tablebase_family(&sig).expect("KRvK generation");
        let tb = Tablebase::from_bytes(Arc::from(bytes)).expect("valid KRvK .xqtb");
        assert!(counts[0] > 0 && counts[2] > 0);

        // Classic Rook vs bare King winning position (Red to move, Kings off-file, Rook at c1)
        let mut pos = Position::from_fen("3k5/9/9/9/9/9/9/9/2R6/4K4 w - - 0 1").unwrap();
        let hit = tb.probe(&pos).expect("KRvK hit");
        assert_eq!(hit.wdl, TbWdl::Win);
        let mut dtc = hit.dtc.expect("dtc");
        assert!((1..=28).contains(&dtc));

        // Step 1 ply with tablebase bestmove; opponent best defense keeps WDL=Loss & decrements DTC.
        let bm = hit.bestmove.expect("bestmove");
        pos.try_make_move(bm).expect("legal bestmove");
        let opp_hit = tb.probe(&pos).expect("opponent hit");
        assert_eq!(opp_hit.wdl, TbWdl::Loss);
        assert_eq!(opp_hit.dtc, Some(dtc - 1));
        dtc -= 1;
        let _ = dtc;
    }

    #[test]
    fn bare_cannon_vs_single_advisor_is_draw() {
        let sig = MaterialSignature::parse("KCvKA").unwrap();
        let (bytes, counts) = build_tablebase_family(&sig).expect("KCvKA generation");
        let tb = Tablebase::from_bytes(Arc::from(bytes)).expect("valid KCvKA .xqtb");
        // With at most one Cannon + one Advisor, neither side can ever checkmate when King avoids facing.
        assert_eq!(counts[0], 0);
        let pos = Position::from_fen("3ak4/9/9/9/9/9/9/9/4C4/4K4 w - - 0 1").unwrap();
        let hit = tb.probe(&pos).expect("KCvKA hit");
        assert_eq!(hit.wdl, TbWdl::Draw);
    }
}
