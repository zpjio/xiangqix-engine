use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use xiangqix_engine::types::MATE_THRESHOLD;
use xiangqix_engine::{Position, SearchConfig, SearchEngine, SearchLimits};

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
