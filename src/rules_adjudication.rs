//! Authoritative 2020 Chinese Xiangqi Competition Rules (中国象棋竞赛规则 2020 / 亚规)
//! repetition & perpetual violation adjudication engine.
//!
//! Handles:
//! - Pure perpetual check (长将)
//! - Pure perpetual mate threat (长杀)
//! - Pure perpetual chase (长捉: both single-target and alternating multi-target)
//! - Compound prohibited cycles (一将一杀, 一将一捉, 一杀一捉)
//! - Statutory exemptions:
//!   - King / Pawn attackers exempt from chase
//!   - Uncrossed opponent pawns exempt as chase targets
//!   - Equal-value mutual exchange (兑子) exempt from chase
//!   - Escaping check with incidental attack (解将还捉) exempt from chase
//!   - Violation priority resolution (长将 > 复合将杀 > 纯长捉; equal priority -> Draw)

use crate::movegen::{generate_legal, MoveList};
use crate::position::{Position, RepetitionKind};
use crate::search::see::{attackers_to, piece_see_value, see_ge};
use crate::types::{Color, Move, Piece, PieceKind, NUM_SQUARES};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CycleMoveRole {
    Check,
    MateThreat,
    Chase(u32),
    Idle,
}

/// Checks whether `attacker` has a direct 1-move checkmate threat if given an immediate turn.
/// Only invoked on non-check, non-chase plies inside an already-detected repetition cycle.
fn has_one_move_mate_threat(sim: &mut Position, attacker: Color) -> bool {
    let saved_side = sim.side;
    sim.side = attacker;

    let mut atk_moves = MoveList::new();
    generate_legal(sim, &mut atk_moves);

    let mut found_mate = false;
    for &mv in atk_moves.as_slice() {
        let undo = sim.make_move(mv);
        // Only direct checks (or stalemates) can be 1-move mates in Xiangqi.
        let opp = attacker.opposite();
        if sim.is_in_check(opp) && !sim.has_any_legal_move() {
            found_mate = true;
            sim.unmake_move(mv, undo);
            break;
        }
        sim.unmake_move(mv, undo);
    }

    sim.side = saved_side;
    found_mate
}

/// Computes the bitmask of opponent piece IDs genuinely chased by `attacker_color` in `sim`,
/// applying 2020 Xiangqi rule exemptions (King/Pawn attackers, uncrossed pawns, mutual equal exchanges).
fn genuine_chase_mask(sim: &mut Position, ids: &[u8; NUM_SQUARES], attacker_color: Color) -> u32 {
    let opp = attacker_color.opposite();
    let opp_king = Piece::new(opp, PieceKind::King);
    let opp_pawn = Piece::new(opp, PieceKind::Pawn);
    let our_king = Piece::new(attacker_color, PieceKind::King);
    let our_pawn = Piece::new(attacker_color, PieceKind::Pawn);

    let mut targets = sim.bb_colors[opp.index()] & !sim.bb_pieces[opp_king.index()];
    let uncrossed_pawns = sim.bb_pieces[opp_pawn.index()]
        & match opp {
            Color::Red => crate::bitboard::RED_HALF,
            Color::Black => crate::bitboard::BLACK_HALF,
        };
    targets &= !uncrossed_pawns;

    // King and Pawn attackers never constitute a chase under Xiangqi rules.
    let eligible_attackers =
        sim.occ & !(sim.bb_pieces[our_king.index()] | sim.bb_pieces[our_pawn.index()]);

    let mut all_mask = 0u32;

    for t in targets {
        let id = ids[t.index()];
        if id == 0 {
            continue;
        }
        let Some(target_piece) = sim.piece_at(t) else {
            continue;
        };
        let target_kind = target_piece.kind();
        let bit = 1u32 << (id - 1);

        let atts = attackers_to(
            sim,
            t,
            sim.occ,
            sim.occ_file,
            attacker_color,
            eligible_attackers,
        );
        if atts.is_empty() {
            continue;
        }

        for from in atts {
            let Some(atk_piece) = sim.piece_at(from) else {
                continue;
            };
            let atk_kind = atk_piece.kind();
            let cap_mv = Move::new(from, t, true);

            let saved_side = sim.side;
            sim.side = attacker_color;
            let legal_cap = sim.is_legal_pseudo_move(cap_mv);
            sim.side = saved_side;
            if !legal_cap {
                continue;
            }

            // Mutual equal-value exchange (兑子) exemption:
            // If both pieces have the same kind (e.g. Rook vs Rook, Knight vs Knight, Cannon vs Cannon)
            // and the target can legally capture the attacker back, it is an offer of exchange, not a chase.
            if atk_kind == target_kind {
                let mutual_cap = Move::new(t, from, true);
                sim.side = opp;
                let can_trade_back =
                    sim.is_pseudo_legal(mutual_cap) && sim.is_legal_pseudo_move(mutual_cap);
                sim.side = saved_side;
                if can_trade_back {
                    continue;
                }
            }

            // Genuine chase criteria:
            // 1. Capture wins material on SEE (covers all undefended pieces and lower-attacks-higher,
            //    e.g., Knight/Cannon attacking defended Rook, or Rook attacking undefended piece).
            // 2. Rook attacking a defended Knight/Cannon only counts if SEE >= 1 (otherwise equal/losing).
            sim.side = attacker_color;
            let wins_material = see_ge(sim, cap_mv, 1);
            // Also handle Rook attacking defended Advisor/Elephant? No, protected Advisor/Elephant loses Rook.
            // Handle lower-value piece attacking higher-value defended piece (Knight/Cannon -> Rook):
            let lower_vs_higher = piece_see_value(atk_kind) < piece_see_value(target_kind);
            sim.side = saved_side;

            if wins_material || lower_vs_higher {
                all_mask |= bit;
                break;
            }
        }
    }

    all_mask
}

/// Adjudicates a repetition cycle starting at `cycle_start` in `pos.history` according to
/// the 2020 Chinese Xiangqi Competition Rules.
pub fn adjudicate_repetition_cycle(pos: &Position, cycle_start: usize) -> RepetitionKind {
    let len = pos.history.len();
    if cycle_start >= len {
        return RepetitionKind::Draw;
    }

    let mut sim = pos.clone_board_only_pub();
    for entry in pos.history[cycle_start..len].iter().rev() {
        if entry.mv.is_none() || entry.is_capture {
            return RepetitionKind::Draw;
        }
        sim.side = entry.mover;
        sim.move_piece_board_only_pub(entry.mv.to_sq(), entry.mv.from_sq(), entry.moved);
    }

    let mut ids = [0u8; NUM_SQUARES];
    let mut next_id = 1u8;
    for (sq_idx, slot) in sim.board.iter().enumerate() {
        if slot.is_some() && next_id <= 32 {
            ids[sq_idx] = next_id;
            next_id += 1;
        }
    }

    let mut move_count = [0usize; 2];
    let mut all_checks = [true; 2];
    let mut all_prohibited = [true; 2];
    let mut has_check_or_mate = [false; 2];

    for entry in &pos.history[cycle_start..len] {
        let mover = entry.mover;
        let side_idx = mover.index();
        let mv = entry.mv;
        let from = mv.from_sq();
        let to = mv.to_sq();

        sim.side = mover;
        let was_in_check = sim.is_in_check(mover);
        let before_mask = if !entry.gave_check && !was_in_check {
            genuine_chase_mask(&mut sim, &ids, mover)
        } else {
            0
        };

        sim.move_piece_board_only_pub(from, to, entry.moved);
        sim.side = mover.opposite();
        ids[to.index()] = ids[from.index()];
        ids[from.index()] = 0;

        let role = if entry.gave_check {
            CycleMoveRole::Check
        } else if was_in_check {
            // 解将还捉 exemption: escaping check with an incidental attack is not a chase;
            // only a direct 1-move mate threat counts as prohibited.
            if has_one_move_mate_threat(&mut sim, mover) {
                CycleMoveRole::MateThreat
            } else {
                CycleMoveRole::Idle
            }
        } else {
            let after_mask = genuine_chase_mask(&mut sim, &ids, mover);
            let chased_this_ply = after_mask & !before_mask;
            if chased_this_ply != 0 {
                CycleMoveRole::Chase(chased_this_ply)
            } else if has_one_move_mate_threat(&mut sim, mover) {
                CycleMoveRole::MateThreat
            } else {
                CycleMoveRole::Idle
            }
        };

        move_count[side_idx] += 1;
        match role {
            CycleMoveRole::Check => {
                has_check_or_mate[side_idx] = true;
            }
            CycleMoveRole::MateThreat => {
                all_checks[side_idx] = false;
                has_check_or_mate[side_idx] = true;
            }
            CycleMoveRole::Chase(_) => {
                all_checks[side_idx] = false;
            }
            CycleMoveRole::Idle => {
                all_checks[side_idx] = false;
                all_prohibited[side_idx] = false;
            }
        }
    }

    let priority = |c: Color| -> u8 {
        let idx = c.index();
        if move_count[idx] == 0 || !all_prohibited[idx] {
            0 // Legal / Idle
        } else if all_checks[idx] {
            3 // Pure perpetual check (长将)
        } else if has_check_or_mate[idx] {
            2 // Compound check/mate/chase or perpetual mate (一将一捉 / 一将一杀 / 一杀一捉 / 长杀)
        } else {
            1 // Pure perpetual chase (长捉 / 轮流长捉)
        }
    };

    let red_p = priority(Color::Red);
    let black_p = priority(Color::Black);

    if red_p > black_p {
        if red_p >= 2 {
            RepetitionKind::PerpetualCheckBy(Color::Red)
        } else {
            RepetitionKind::PerpetualChaseBy(Color::Red)
        }
    } else if black_p > red_p {
        if black_p >= 2 {
            RepetitionKind::PerpetualCheckBy(Color::Black)
        } else {
            RepetitionKind::PerpetualChaseBy(Color::Black)
        }
    } else {
        RepetitionKind::Draw
    }
}
