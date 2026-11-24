use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use xiangqix_engine::movegen::{generate_legal, MoveList};
use xiangqix_engine::position::RepetitionKind;
use xiangqix_engine::types::MATE_THRESHOLD;
use xiangqix_engine::{Position, SearchConfig, SearchEngine, SearchLimits, START_FEN};

#[test]
fn finds_mate_in_one() {
    let pos = Position::from_fen("3ak4/4p4/9/9/9/9/9/9/9/3K4R w - - 0 1").unwrap();
    let mut engine = SearchEngine::new(SearchConfig::default());
    let limits = SearchLimits {
        depth: Some(3),
        ..SearchLimits::default()
    };
    let stop = Arc::new(AtomicBool::new(false));
    let out = engine.search(&pos, &limits, &stop, |_| {});
    assert_eq!(out.bestmove.to_uci(), "i0i9");
    assert!(out.lines[0].score_cp >= MATE_THRESHOLD);
}

#[test]
fn finds_mate_in_two() {
    let pos = Position::from_fen("3ak4/4p2r1/9/9/9/9/9/9/7R1/3K4R w - - 0 1").unwrap();
    let mut engine = SearchEngine::new(SearchConfig::default());
    let limits = SearchLimits {
        depth: Some(5),
        ..SearchLimits::default()
    };
    let stop = Arc::new(AtomicBool::new(false));
    let out = engine.search(&pos, &limits, &stop, |_| {});
    assert_eq!(out.bestmove.to_uci(), "i0i9");
    assert!(out.lines[0].score_cp >= MATE_THRESHOLD);
}

#[test]
fn xiangqi_stalemate_is_loss() {
    // Black to move with 0 legal moves and not in check => loss => (none)
    // K@e0 controls e9/e8 via flying general; R@a8 controls rank 8 (d8).
    let stalemated = Position::from_fen("P2k5/R8/9/9/3P5/9/9/9/9/4K4 b - - 0 1").unwrap();
    assert!(!stalemated.is_in_check(stalemated.side));
    let mut engine = SearchEngine::new(SearchConfig::default());
    let limits = SearchLimits {
        depth: Some(2),
        ..SearchLimits::default()
    };
    let stop = Arc::new(AtomicBool::new(false));
    let out_b = engine.search(&stalemated, &limits, &stop, |_| {});
    assert!(out_b.bestmove.is_none());

    // Red to move chooses immediate stalemate win `a1a8` in 1 ply (unique 1-ply win)
    let pre = Position::from_fen("P2k5/9/9/9/3P5/9/9/9/R8/4K4 w - - 0 1").unwrap();
    let out_w = engine.search(&pre, &limits, &stop, |_| {});
    assert_eq!(out_w.bestmove.to_uci(), "a1a8");
    assert!(out_w.lines[0].score_cp >= MATE_THRESHOLD);

    // Even at depth=1 (relying on QSearch leaf stalemate detection), `a1a8` is scored as mate-in-1.
    let mut engine_d1 = SearchEngine::new(SearchConfig::default());
    let out_d1 = engine_d1.search(
        &pre,
        &SearchLimits {
            depth: Some(1),
            ..SearchLimits::default()
        },
        &stop,
        |_| {},
    );
    assert_eq!(out_d1.bestmove.to_uci(), "a1a8");
    assert!(out_d1.lines[0].score_cp >= MATE_THRESHOLD);
}

#[test]
fn captures_free_rook() {
    let pos = Position::from_fen("4k4/9/9/9/4r4/9/9/9/4R4/4K4 w - - 0 1").unwrap();
    let mut engine = SearchEngine::new(SearchConfig::default());
    let limits = SearchLimits {
        depth: Some(4),
        ..SearchLimits::default()
    };
    let stop = Arc::new(AtomicBool::new(false));
    let out = engine.search(&pos, &limits, &stop, |_| {});
    // Note: e1e5 captures black rook at e5 (`4r4` is rank 5!)
    assert_eq!(out.bestmove.to_uci(), "e1e5");
}

#[test]
fn avoids_perpetual_check_repetition() {
    // 3k1a3/1Cp1p4/9/9/9/9/9/9/9/4RK3 w - - 0 1:
    // Black King can only toggle d9 <-> e9 (`d8` controlled by Cannon b8 over c8, `e8` occupied, `f9` occupied).
    // Repeating e0d0 -> d9e9 -> d0e0 -> e9d9 twice means another `e0d0` is 3-fold perpetual check by Red.
    let mut pos = Position::from_fen("3k1a3/1Cp1p4/9/9/9/9/9/9/9/4RK3 w - - 0 1").unwrap();
    for _ in 0..2 {
        pos.apply_uci_move("e0d0").unwrap();
        pos.apply_uci_move("d9e9").unwrap();
        pos.apply_uci_move("d0e0").unwrap();
        pos.apply_uci_move("e9d9").unwrap();
    }
    let mut engine = SearchEngine::new(SearchConfig::default());
    let limits = SearchLimits {
        depth: Some(4),
        ..SearchLimits::default()
    };
    let stop = Arc::new(AtomicBool::new(false));
    let out = engine.search(&pos, &limits, &stop, |_| {});
    assert_ne!(
        out.bestmove.to_uci(),
        "e0d0",
        "engine should avoid illegal 3-fold perpetual check"
    );
}

#[test]
fn avoids_perpetual_chase_unprotected_cannon() {
    // Red Rook @ a1 chases unprotected Black Cannon @ b7 across a1<->b1 vs b7<->a7.
    let mut pos = Position::from_fen("5k3/9/1c7/9/9/9/9/9/R8/3K5 w - - 0 1").unwrap();
    for _ in 0..2 {
        pos.apply_uci_move("a1b1").unwrap();
        pos.apply_uci_move("b7a7").unwrap();
        pos.apply_uci_move("b1a1").unwrap();
        pos.apply_uci_move("a7b7").unwrap();
    }
    let mut engine = SearchEngine::new(SearchConfig::default());
    let limits = SearchLimits {
        depth: Some(4),
        ..SearchLimits::default()
    };
    let stop = Arc::new(AtomicBool::new(false));
    let out = engine.search(&pos, &limits, &stop, |_| {});
    assert_ne!(
        out.bestmove.to_uci(),
        "a1b1",
        "engine should avoid illegal perpetual chase of unprotected cannon"
    );
}

#[test]
fn avoids_perpetual_chase_defended_rook_by_cannon() {
    // Lower-value Red Cannon @ a2 (over screen Pawns a5/b5) chases defended Black Rook @ b8 (guarded by p@b9).
    let mut pos = Position::from_fen("pp3k3/1r7/9/9/PP7/9/9/C8/9/3K5 w - - 0 1").unwrap();
    for _ in 0..2 {
        pos.apply_uci_move("a2b2").unwrap();
        pos.apply_uci_move("b8a8").unwrap();
        pos.apply_uci_move("b2a2").unwrap();
        pos.apply_uci_move("a8b8").unwrap();
    }
    let mut engine = SearchEngine::new(SearchConfig::default());
    let limits = SearchLimits {
        depth: Some(4),
        ..SearchLimits::default()
    };
    let stop = Arc::new(AtomicBool::new(false));
    let out = engine.search(&pos, &limits, &stop, |_| {});
    assert_ne!(
        out.bestmove.to_uci(),
        "a2b2",
        "engine should avoid illegal perpetual chase of defended rook by lower-value cannon"
    );
}

#[test]
fn pawn_perpetual_chase_is_draw() {
    // Crossed Red Pawn toggles c7<->d7 chasing Black Cannon c8<->d8: legal draw in Xiangqi.
    let mut pos = Position::from_fen("5k3/2c6/2P6/9/9/9/9/9/9/3K5 w - - 0 1").unwrap();
    for _ in 0..2 {
        pos.apply_uci_move("c7d7").unwrap();
        pos.apply_uci_move("c8d8").unwrap();
        pos.apply_uci_move("d7c7").unwrap();
        pos.apply_uci_move("d8c8").unwrap();
    }
    assert_eq!(pos.game_repetition_status(), RepetitionKind::Draw);
}

#[test]
fn multithreaded_search_returns_legal_moves_and_finds_mate() {
    let mate_pos = Position::from_fen("3ak4/4p2r1/9/9/9/9/9/9/7R1/3K4R w - - 0 1").unwrap();
    let mut engine = SearchEngine::new(SearchConfig {
        threads: 4,
        hash_mb: 32,
        ..SearchConfig::default()
    });
    let stop = Arc::new(AtomicBool::new(false));
    let out = engine.search(
        &mate_pos,
        &SearchLimits {
            depth: Some(5),
            ..SearchLimits::default()
        },
        &stop,
        |_| {},
    );
    assert_eq!(out.bestmove.to_uci(), "i0i9");
    assert!(out.lines[0].score_cp >= MATE_THRESHOLD);
    assert!(out.nodes > 0);

    let mut start = Position::from_fen(START_FEN).unwrap();
    let out_start = engine.search(
        &start,
        &SearchLimits {
            movetime_ms: Some(120),
            ..SearchLimits::default()
        },
        &stop,
        |_| {},
    );
    let mut legal = MoveList::new();
    generate_legal(&mut start, &mut legal);
    assert!(
        legal.as_slice().contains(&out_start.bestmove),
        "4-thread search returned illegal move: {}",
        out_start.bestmove
    );
}

#[test]
fn preexisting_unexecuted_threat_is_not_perpetual_chase() {
    // Red Rook @ a1 already attacks crossed unprotected Black Pawn @ a6 (`before_mask` has a6).
    // Red Rook slides a1<->a2 while Black King toggles d9<->e9 (leaving a6 untouched).
    // Since the threat on a6 existed before each Red move, sliding a1<->a2 is NOT a chase (`长捉`).
    let mut pos = Position::from_fen("3k5/9/9/p8/9/9/9/9/R8/5K3 w - - 0 1").unwrap();
    for _ in 0..2 {
        pos.apply_uci_move("a1a2").unwrap();
        pos.apply_uci_move("d9e9").unwrap();
        pos.apply_uci_move("a2a1").unwrap();
        pos.apply_uci_move("e9d9").unwrap();
    }
    assert_eq!(pos.game_repetition_status(), RepetitionKind::Draw);
}

#[test]
fn searchmoves_and_banmoves_filter_root_candidates() {
    use xiangqix_engine::Move;

    let pos = Position::from_fen("4k4/9/9/9/4r4/9/9/9/4R4/4K4 w - - 0 1").unwrap();
    let mut engine = SearchEngine::new(SearchConfig::default());
    let stop = Arc::new(AtomicBool::new(false));

    // Normally e1e5 is the obvious winning capture; banning e1e5 forces an alternative move.
    let out_banned = engine.search(
        &pos,
        &SearchLimits {
            depth: Some(3),
            banmoves: vec![Move::from_uci("e1e5").unwrap()],
            ..SearchLimits::default()
        },
        &stop,
        |_| {},
    );
    assert_ne!(out_banned.bestmove.to_uci(), "e1e5");

    // Restricting searchmoves to e0d0 and e0f0 forces bestmove from that subset.
    let out_restricted = engine.search(
        &pos,
        &SearchLimits {
            depth: Some(3),
            searchmoves: vec![
                Move::from_uci("e0d0").unwrap(),
                Move::from_uci("e0f0").unwrap(),
            ],
            ..SearchLimits::default()
        },
        &stop,
        |_| {},
    );
    assert!(
        matches!(out_restricted.bestmove.to_uci().as_str(), "e0d0" | "e0f0"),
        "unexpected restricted bestmove: {}",
        out_restricted.bestmove
    );
}
