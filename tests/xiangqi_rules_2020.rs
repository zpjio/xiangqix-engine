//! Authoritative 2020 Chinese Xiangqi Competition Rules (中国象棋竞赛规则 2020)
//! repetition & perpetual violation adjudication test suite.

use xiangqix_engine::position::RepetitionKind;
use xiangqix_engine::{Color, Position};

fn replay_cycle(fen: &str, moves: &[&str], repeats: usize) -> RepetitionKind {
    let mut pos = Position::from_fen(fen).expect("valid fen");
    for _ in 0..repeats {
        for &u in moves {
            pos.apply_uci_move(u)
                .unwrap_or_else(|e| panic!("move {u} failed on {}: {e}", pos.to_fen()));
        }
    }
    pos.game_repetition_status()
}

#[test]
fn rules_2020_pure_perpetual_check_is_loss() {
    // 长将: Red Rook repeatedly checks Black King along file d/e
    let res = replay_cycle(
        "4ka3/R8/9/3R5/9/9/9/9/9/5K3 w - - 0 1",
        &["d6e6", "e9d9", "e6d6", "d9e9"],
        2,
    );
    assert_eq!(res, RepetitionKind::PerpetualCheckBy(Color::Red));
}

#[test]
fn rules_2020_perpetual_chase_undefended_piece_is_loss() {
    // 长捉无根子: Red Rook repeatedly chases Black's undefended Cannon
    let res = replay_cycle(
        "3k5/9/9/9/c8/9/1R7/9/9/5K3 w - - 0 1",
        &["b3a3", "a5b5", "a3b3", "b5a5"],
        2,
    );
    assert_eq!(res, RepetitionKind::PerpetualChaseBy(Color::Red));
}

#[test]
fn rules_2020_mutual_rook_exchange_offer_is_draw() {
    // 兑子免责: Red Rook attacks Black Rook which can legally capture Red Rook back -> Draw
    let res = replay_cycle(
        "3k5/9/9/9/1r7/9/R8/9/9/5K3 w - - 0 1",
        &["a3b3", "b5a5", "b3a3", "a5b5"],
        2,
    );
    assert_eq!(res, RepetitionKind::Draw);
}

#[test]
fn rules_2020_pawn_chasing_is_exempt_draw() {
    // 兵/卒免责: Crossed Red Pawn repeatedly chases Black Rook -> Draw
    let res = replay_cycle(
        "3k5/9/9/1r7/P8/9/9/9/9/5K3 w - - 0 1",
        &["a5b5", "b6a6", "b5a5", "a6b6"],
        2,
    );
    assert_eq!(res, RepetitionKind::Draw);
}

#[test]
fn rules_2020_king_chasing_is_exempt_draw() {
    // 帅/将免责: Red King steps up/down attacking Black's undefended Cannon -> Draw
    let res = replay_cycle(
        "3k5/9/9/9/9/9/9/9/4c4/5K3 w - - 0 1",
        &["f0f1", "e1d1", "f1f0", "d1e1"],
        2,
    );
    assert_eq!(res, RepetitionKind::Draw);
}

#[test]
fn rules_2020_cannon_chasing_defended_rook_is_loss() {
    // 炮捉有根车: Red Cannon repeatedly uses screens d6/f6 to chase Black Rook defended by Advisor
    let res = replay_cycle(
        "4ka3/9/3r5/3p1p3/9/9/5C3/9/9/5K3 w - - 0 1",
        &["f3d3", "d7f7", "d3f3", "f7d7"],
        2,
    );
    assert_eq!(res, RepetitionKind::PerpetualChaseBy(Color::Red));
}

#[test]
fn rules_2020_compound_one_check_one_chase_is_prohibited() {
    // 一将一捉: Red checks on ply 1 (`b3e3`), chases undefended Cannon at b6 on ply 3 (`e3b3`)
    let res = replay_cycle(
        "4k4/9/9/1c7/9/9/1R7/9/9/3K5 w - - 0 1",
        &["b3e3", "e9f9", "e3b3", "f9e9"],
        2,
    );
    assert_eq!(res, RepetitionKind::PerpetualCheckBy(Color::Red));
}

#[test]
fn rules_2020_one_check_one_idle_is_legal_draw() {
    // 一将一闲: Red checks on ply 1 (`h0h9`), retreats idly on ply 3 (`h9h0`) -> legal Draw
    let res = replay_cycle(
        "4k4/9/9/9/9/9/9/9/9/3K3R1 w - - 0 1",
        &["h0h9", "e9e8", "h9h0", "e8e9"],
        2,
    );
    assert_eq!(res, RepetitionKind::Draw);
}

#[test]
fn rules_2020_escaping_check_with_incidental_attack_is_exempt_draw() {
    // 解将还捉免责: Black checks on d5e5, Red blocks with Advisor d1e2, Black retreats idly -> Draw
    let res = replay_cycle(
        "3k5/9/9/9/3r5/9/9/2c6/3A5/4K4 b - - 0 1",
        &["d5e5", "d1e2", "e5d5", "e2d1"],
        2,
    );
    assert_eq!(res, RepetitionKind::Draw);
}

#[test]
fn rules_2020_mutual_idle_or_mutual_chase_is_draw() {
    // 双方均非单方违例 -> Draw
    let res = replay_cycle(
        "3k5/9/9/1n7/9/9/1R7/9/9/5K3 w - - 0 1",
        &["b3a3", "b6c4", "a3b3", "c4b6"],
        2,
    );
    assert_eq!(res, RepetitionKind::Draw);
}

#[test]
fn rules_2020_alternating_multi_target_perpetual_chase_is_loss() {
    // 轮流长捉不同无根子 (2020 中规): Red Rook alternates chasing undefended Black Cannons a6 & c6
    // while Black plays idle King moves e9 <-> f9.
    let res = replay_cycle(
        "4k4/9/9/c1c6/9/9/2R6/9/9/3K5 w - - 0 1",
        &["c3a3", "e9f9", "a3c3", "f9e9"],
        2,
    );
    assert_eq!(res, RepetitionKind::PerpetualChaseBy(Color::Red));
}
