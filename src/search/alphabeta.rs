//! Iterative-deepening PVS + Aspiration + QSearch + NMP + RFP + LMR + MultiPV search engine.

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, LazyLock};

use crate::eval::{Evaluator, HceEvaluator};
use crate::movegen::{generate_legal, generate_pseudo_legal, MoveList, MAX_MOVES};
use crate::position::{Position, RepetitionKind};
use crate::search::ordering::{
    pick_next, piece_see_value, score_captures, score_moves, SearchHeuristics,
};
use crate::search::time::{SearchLimits, TimeManager};
use crate::tt::{Bound, TranspositionTable};
use crate::types::{Move, INF_SCORE, MATE_SCORE, MATE_THRESHOLD, MAX_PLY, PERPETUAL_PENALTY};

static LMR_TABLE: LazyLock<[[i32; 64]; 64]> = LazyLock::new(|| {
    let mut t = [[0i32; 64]; 64];
    for (d, row) in t.iter_mut().enumerate().skip(1) {
        for (m, cell) in row.iter_mut().enumerate().skip(1) {
            let r = 0.55 + (d as f64).ln() * (m as f64).ln() / 2.25;
            *cell = (r as i32).max(0);
        }
    }
    t
});

#[derive(Clone, Debug)]
pub struct SearchLine {
    pub multipv: u32,
    pub depth: u32,
    pub seldepth: u32,
    pub score_cp: i32,
    pub mate_in: Option<i32>,
    pub nodes: u64,
    pub nps: u64,
    pub hashfull: u32,
    pub time_ms: u64,
    pub pv: Vec<Move>,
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
    pub move_overhead_ms: u64,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            hash_mb: 64,
            threads: 1,
            multipv: 1,
            skill_level: 20,
            move_overhead_ms: 30,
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

pub struct SearchEngine {
    tt: TranspositionTable,
    heuristics: SearchHeuristics,
    evaluator: HceEvaluator,
    pub config: SearchConfig,
}

struct SearchWorker<'a> {
    tt: &'a TranspositionTable,
    heuristics: &'a mut SearchHeuristics,
    evaluator: &'a HceEvaluator,
    tm: &'a TimeManager,
    stop_flag: &'a AtomicBool,
    pv: PvTable,
    nodes: u64,
    seldepth: u32,
    aborted: bool,
    allow_abort: bool,
    prev_moves: [Option<(usize, usize)>; MAX_PLY],
}

impl SearchEngine {
    pub fn new(config: SearchConfig) -> Self {
        let tt = TranspositionTable::new(config.hash_mb);
        Self {
            tt,
            heuristics: SearchHeuristics::new(),
            evaluator: HceEvaluator,
            config,
        }
    }

    pub fn set_hash_mb(&mut self, hash_mb: usize) {
        self.config.hash_mb = hash_mb.clamp(1, 4096);
        self.tt.resize(self.config.hash_mb);
    }

    pub fn clear_hash(&mut self) {
        self.tt.clear();
        self.heuristics.clear();
    }

    pub fn search<F>(
        &mut self,
        pos: &Position,
        limits: &SearchLimits,
        stop_flag: &Arc<AtomicBool>,
        mut on_line: F,
    ) -> SearchOutcome
    where
        F: FnMut(&SearchLine),
    {
        let mut work_pos = pos.clone();
        let mut root_moves = MoveList::new();
        generate_legal(&mut work_pos, &mut root_moves);

        if root_moves.len == 0 {
            return SearchOutcome {
                bestmove: Move::NONE,
                ponder: None,
                lines: Vec::new(),
                nodes: 0,
            };
        }

        self.tt.new_search();
        self.heuristics.decay_history();

        let mut eff_limits = limits.clone();
        eff_limits.move_overhead_ms = self.config.move_overhead_ms;

        let skill = self.config.skill_level.min(20);
        let default_depth = if skill < 20 {
            (1 + (skill as u32) / 2).max(1)
        } else {
            64
        };
        if skill < 20 {
            eff_limits.depth = Some(
                eff_limits
                    .depth
                    .map(|d| d.min(default_depth))
                    .unwrap_or(default_depth),
            );
        }

        let tm = TimeManager::new(&eff_limits, work_pos.side, default_depth);
        let req_multipv = self.config.multipv.clamp(1, 10) as usize;
        let active_pvs = if skill < 20 && req_multipv == 1 {
            root_moves.len.min(4)
        } else {
            req_multipv.min(root_moves.len)
        };

        let mut best_lines: Vec<SearchLine> = Vec::with_capacity(active_pvs);
        let mut total_nodes = 0u64;
        let mut prev_scores = vec![0i32; active_pvs];

        let mut worker = SearchWorker {
            tt: &self.tt,
            heuristics: &mut self.heuristics,
            evaluator: &self.evaluator,
            tm: &tm,
            stop_flag: stop_flag.as_ref(),
            pv: PvTable::new(),
            nodes: 0,
            seldepth: 0,
            aborted: false,
            allow_abort: false,
            prev_moves: [None; MAX_PLY],
        };

        for depth in 1..=tm.max_depth() {
            if depth > 1 && tm.should_stop_soft(depth, worker.nodes, stop_flag.as_ref()) {
                break;
            }

            // Never abort depth 1 unless already empty; guarantees at least 1 full iteration.
            worker.allow_abort = depth > 1;
            let mut excluded = Vec::with_capacity(active_pvs);
            let mut iter_lines = Vec::with_capacity(active_pvs);

            for pv_idx in 0..active_pvs {
                worker.seldepth = depth;
                let mut alpha = -INF_SCORE;
                let mut beta = INF_SCORE;
                let mut delta = 35;

                if depth >= 5 && pv_idx == 0 && prev_scores[0].abs() < MATE_THRESHOLD - 100 {
                    alpha = (prev_scores[0] - delta).max(-INF_SCORE);
                    beta = (prev_scores[0] + delta).min(INF_SCORE);
                }

                let (mut best_mv, score) = loop {
                    worker.aborted = false;
                    let (mv, sc) = worker.search_root(
                        &mut work_pos,
                        &root_moves,
                        &excluded,
                        depth as i32,
                        alpha,
                        beta,
                    );
                    if worker.aborted {
                        break (mv, sc);
                    }
                    if sc <= alpha && alpha > -INF_SCORE {
                        delta = (delta * 2).min(4000);
                        alpha = if delta >= 4000 {
                            -INF_SCORE
                        } else {
                            (sc - delta).max(-INF_SCORE)
                        };
                        continue;
                    }
                    if sc >= beta && beta < INF_SCORE {
                        delta = (delta * 2).min(4000);
                        beta = if delta >= 4000 {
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

                let mut pv_vec = worker.pv.root_pv();
                if pv_vec.is_empty() && !best_mv.is_none() {
                    pv_vec.push(best_mv);
                }

                let elapsed_ms = tm.elapsed_ms();
                let secs = tm.elapsed().as_secs_f64();
                let nps = if secs > 0.000_1 {
                    (worker.nodes as f64 / secs) as u64
                } else {
                    worker.nodes.saturating_mul(1000)
                };
                let mate_in = if score >= MATE_THRESHOLD {
                    let plies = (MATE_SCORE - score).max(1);
                    Some((plies + 1) / 2)
                } else if score <= -MATE_THRESHOLD {
                    let plies = (MATE_SCORE + score).max(1);
                    Some(-((plies + 1) / 2))
                } else {
                    None
                };

                iter_lines.push(SearchLine {
                    multipv: (pv_idx as u32) + 1,
                    depth,
                    seldepth: worker.seldepth.max(depth),
                    score_cp: score,
                    mate_in,
                    nodes: worker.nodes,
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
            if skill == 20 || req_multipv > 1 {
                for line in &iter_lines {
                    on_line(line);
                }
            } else if let Some(first) = iter_lines.first() {
                on_line(first);
            }
            best_lines = iter_lines;
            total_nodes = worker.nodes;

            // Stop early on forced mate found unless infinite mode.
            if !limits.infinite
                && limits.depth.is_none()
                && best_lines
                    .first()
                    .and_then(|l| l.mate_in)
                    .is_some_and(|m| m.abs() * 2 <= depth as i32)
            {
                break;
            }
        }

        if best_lines.is_empty() {
            let fallback = root_moves.as_slice()[0];
            let line = SearchLine {
                multipv: 1,
                depth: 1,
                seldepth: 1,
                score_cp: 0,
                mate_in: None,
                nodes: worker.nodes.max(1),
                nps: worker.nodes.max(1),
                hashfull: self.tt.hashfull(),
                time_ms: tm.elapsed_ms(),
                pv: vec![fallback],
            };
            on_line(&line);
            best_lines.push(line);
            total_nodes = worker.nodes.max(1);
        }

        let picked_line = if skill < 20 && best_lines.len() > 1 {
            pick_skill_line(&best_lines, skill, pos.hash)
        } else {
            &best_lines[0]
        };

        let bestmove = picked_line
            .pv
            .first()
            .copied()
            .unwrap_or_else(|| root_moves.as_slice()[0]);
        let ponder = picked_line.pv.get(1).copied();

        let emitted_lines = if skill < 20 && req_multipv == 1 {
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

fn pick_skill_line(lines: &[SearchLine], skill: u8, seed: u64) -> &SearchLine {
    let top_score = lines[0].score_cp;
    let weakness = (20 - skill) as i32;
    let max_drop = weakness * 22;
    let mut best_idx = 0usize;
    let mut best_noisy = i32::MIN;
    let mut rng = seed ^ 0x9e37_79b9_7f4a_7c15;

    for (i, line) in lines.iter().enumerate() {
        if top_score - line.score_cp > max_drop {
            continue;
        }
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let noise = ((rng % ((weakness as u64 * 25).max(1))) as i32) - (weakness * 10);
        let val = line.score_cp + noise;
        if val > best_noisy {
            best_noisy = val;
            best_idx = i;
        }
    }
    &lines[best_idx]
}

impl<'a> SearchWorker<'a> {
    fn search_root(
        &mut self,
        pos: &mut Position,
        root_moves: &MoveList,
        excluded: &[Move],
        depth: i32,
        mut alpha: i32,
        beta: i32,
    ) -> (Move, i32) {
        self.pv.clear_ply(0);
        let mut moves = root_moves.clone();
        let mut scores = [0i32; MAX_MOVES];
        let tt_move = self
            .tt
            .probe(pos.hash, 0)
            .map(|p| p.mv)
            .unwrap_or(Move::NONE);
        score_moves(pos, &moves, &mut scores, tt_move, self.heuristics, 0, None);

        let mut best_move = Move::NONE;
        let mut best_score = -INF_SCORE;
        let orig_alpha = alpha;
        let mut searched = 0usize;

        for i in 0..moves.len {
            pick_next(&mut moves, &mut scores, i);
            let mv = moves.moves[i];
            if excluded.contains(&mv) {
                continue;
            }

            let moved_piece = pos.piece_at(mv.from_sq()).expect("root piece");
            self.prev_moves[0] = Some((moved_piece.index(), mv.to_sq().index()));

            let undo = pos.make_move(mv);
            let gives_check = pos.is_in_check(pos.side);
            let ext = i32::from(gives_check);

            let score = if searched == 0 {
                -self.alphabeta(pos, depth - 1 + ext, -beta, -alpha, 1, false, true)
            } else {
                let mut s =
                    -self.alphabeta(pos, depth - 1 + ext, -alpha - 1, -alpha, 1, false, false);
                if !self.aborted && s > alpha && s < beta {
                    s = -self.alphabeta(pos, depth - 1 + ext, -beta, -alpha, 1, false, true);
                }
                s
            };
            pos.unmake_move(mv, undo);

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
            let bound = if best_score >= beta {
                Bound::Lower
            } else if best_score > orig_alpha {
                Bound::Exact
            } else {
                Bound::Upper
            };
            let se = self.evaluator.evaluate(pos);
            self.tt
                .store(pos.hash, best_move, best_score, se, depth as u8, bound, 0);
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
    ) -> i32 {
        self.pv.clear_ply(ply);

        if self.allow_abort && self.tm.should_stop_hard(self.nodes, self.stop_flag) {
            self.aborted = true;
            return 0;
        }

        if ply >= MAX_PLY - 1 {
            return self.evaluator.evaluate(pos);
        }

        if ply > 0 {
            match pos.repetition_status(ply) {
                RepetitionKind::None => {}
                RepetitionKind::Draw => return 0,
                RepetitionKind::PerpetualCheckBy(c) => {
                    return if c == pos.side {
                        -PERPETUAL_PENALTY
                    } else {
                        PERPETUAL_PENALTY
                    };
                }
            }
            if pos.halfmove_clock >= 120 {
                return 0;
            }
        }

        let in_check = pos.is_in_check(pos.side);
        if in_check && depth < 60 && ply < MAX_PLY / 2 {
            depth += 1;
        }

        if depth <= 0 {
            return self.qsearch(pos, alpha, beta, ply);
        }

        self.nodes += 1;
        if (ply as u32) > self.seldepth {
            self.seldepth = ply as u32;
        }

        // Mate-distance pruning
        let r_alpha = alpha.max(-MATE_SCORE + ply as i32);
        let r_beta = beta.min(MATE_SCORE - (ply as i32) - 1);
        if r_alpha >= r_beta {
            return r_alpha;
        }

        // Transposition Table probe
        let mut tt_move = Move::NONE;
        if let Some(hit) = self.tt.probe(pos.hash, ply) {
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

        let static_eval = if in_check {
            -INF_SCORE
        } else {
            self.evaluator.evaluate(pos)
        };

        // Reverse Futility Pruning
        if !pv_node
            && !in_check
            && depth <= 5
            && beta.abs() < MATE_THRESHOLD
            && static_eval - 95 * depth >= beta
        {
            return static_eval;
        }

        // Null Move Pruning
        if !pv_node
            && !in_check
            && !null_moved
            && depth >= 3
            && static_eval >= beta
            && beta.abs() < MATE_THRESHOLD
            && pos.has_attacking_material(pos.side)
        {
            let r = 2 + i32::from(depth >= 6);
            let null_undo = pos.make_null_move();
            self.prev_moves[ply] = None;
            let score = -self.alphabeta(pos, depth - 1 - r, -beta, -beta + 1, ply + 1, true, false);
            pos.unmake_null_move(null_undo);
            if self.aborted {
                return 0;
            }
            if score >= beta {
                return if score >= MATE_THRESHOLD { beta } else { score };
            }
        }

        let mut moves = MoveList::new();
        generate_pseudo_legal(pos, &mut moves, false);
        let prev_info = if ply > 0 {
            self.prev_moves[ply - 1]
        } else {
            None
        };
        let mut scores = [0i32; MAX_MOVES];
        score_moves(
            pos,
            &moves,
            &mut scores,
            tt_move,
            self.heuristics,
            ply,
            prev_info,
        );

        let us = pos.side;
        let orig_alpha = alpha;
        let mut best_score = -INF_SCORE;
        let mut best_move = Move::NONE;
        let mut legal_count = 0usize;
        let mut quiet_tried = [Move::NONE; MAX_MOVES];
        let mut quiet_pieces = [0usize; MAX_MOVES];
        let mut quiet_len = 0usize;

        for i in 0..moves.len {
            pick_next(&mut moves, &mut scores, i);
            let mv = moves.moves[i];
            let moved_piece = pos.piece_at(mv.from_sq()).expect("moved piece");
            let is_cap = mv.is_capture();

            let undo = pos.make_move(mv);
            if pos.kings_facing() || pos.is_in_check(us) {
                pos.unmake_move(mv, undo);
                continue;
            }

            legal_count += 1;
            self.prev_moves[ply] = Some((moved_piece.index(), mv.to_sq().index()));
            let gives_check = pos.is_in_check(pos.side);

            let score = if legal_count == 1 {
                -self.alphabeta(pos, depth - 1, -beta, -alpha, ply + 1, false, pv_node)
            } else {
                let mut reduction = 0;
                if depth >= 3 && legal_count > 3 && !in_check && !is_cap && !gives_check {
                    reduction = LMR_TABLE[depth.min(63) as usize][legal_count.min(63)];
                    if pv_node {
                        reduction = (reduction - 1).max(0);
                    }
                    if scores[i] >= 700_000 {
                        reduction = (reduction - 1).max(0);
                    }
                    reduction = reduction.min(depth - 2);
                }

                let mut s = -self.alphabeta(
                    pos,
                    depth - 1 - reduction,
                    -alpha - 1,
                    -alpha,
                    ply + 1,
                    false,
                    false,
                );
                if !self.aborted && reduction > 0 && s > alpha {
                    s = -self.alphabeta(pos, depth - 1, -alpha - 1, -alpha, ply + 1, false, false);
                }
                if !self.aborted && s > alpha && s < beta {
                    s = -self.alphabeta(pos, depth - 1, -beta, -alpha, ply + 1, false, pv_node);
                }
                s
            };

            pos.unmake_move(mv, undo);
            if self.aborted {
                return 0;
            }

            if !is_cap && quiet_len < MAX_MOVES {
                quiet_tried[quiet_len] = mv;
                quiet_pieces[quiet_len] = moved_piece.index();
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
                        if !is_cap {
                            self.heuristics.record_killer(ply, mv);
                            let bonus = depth * depth;
                            self.heuristics.update_history(
                                moved_piece.index(),
                                mv.to_sq().index(),
                                bonus,
                            );
                            for q in 0..(quiet_len.saturating_sub(1)) {
                                self.heuristics.update_history(
                                    quiet_pieces[q],
                                    quiet_tried[q].to_sq().index(),
                                    -bonus / 2,
                                );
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
            return -MATE_SCORE + ply as i32;
        }

        let bound = if best_score >= beta {
            Bound::Lower
        } else if best_score > orig_alpha {
            Bound::Exact
        } else {
            Bound::Upper
        };
        self.tt.store(
            pos.hash,
            best_move,
            best_score,
            static_eval,
            depth as u8,
            bound,
            ply,
        );
        best_score
    }

    fn qsearch(&mut self, pos: &mut Position, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        if self.allow_abort && self.tm.should_stop_hard(self.nodes, self.stop_flag) {
            self.aborted = true;
            return 0;
        }

        if ply >= MAX_PLY - 1 {
            return self.evaluator.evaluate(pos);
        }

        self.nodes += 1;
        if (ply as u32) > self.seldepth {
            self.seldepth = ply as u32;
        }

        let in_check = pos.is_in_check(pos.side);
        let stand_pat = if in_check {
            -INF_SCORE
        } else {
            let eval = self.evaluator.evaluate(pos);
            if eval >= beta {
                return eval;
            }
            if eval > alpha {
                alpha = eval;
            }
            eval
        };

        let mut moves = MoveList::new();
        generate_pseudo_legal(pos, &mut moves, !in_check);
        let tt_move = self
            .tt
            .probe(pos.hash, ply)
            .map(|p| p.mv)
            .unwrap_or(Move::NONE);
        let mut scores = [0i32; MAX_MOVES];
        score_captures(pos, &moves, &mut scores, tt_move);

        let us = pos.side;
        let mut best_score = stand_pat;
        let mut legal_count = 0usize;

        for i in 0..moves.len {
            pick_next(&mut moves, &mut scores, i);
            let mv = moves.moves[i];

            if !in_check {
                if let Some(victim) = pos.piece_at(mv.to_sq()) {
                    let delta = piece_see_value(victim.kind()) + 180;
                    if stand_pat + delta < alpha {
                        continue;
                    }
                }
            }

            let undo = pos.make_move(mv);
            if pos.kings_facing() || pos.is_in_check(us) {
                pos.unmake_move(mv, undo);
                continue;
            }
            legal_count += 1;

            let score = -self.qsearch(pos, -beta, -alpha, ply + 1);
            pos.unmake_move(mv, undo);

            if self.aborted {
                return 0;
            }
            if score > best_score {
                best_score = score;
                if score > alpha {
                    alpha = score;
                    if score >= beta {
                        return score;
                    }
                }
            }
        }

        if in_check && legal_count == 0 {
            return -MATE_SCORE + ply as i32;
        }
        best_score
    }
}
