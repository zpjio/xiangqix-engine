use xiangqix_engine::movegen::{generate_legal, perft, MoveList};
use xiangqix_engine::{Position, START_FEN};

#[test]
fn startpos_perft_exact() {
    let mut pos = Position::startpos();
    assert_eq!(perft(&mut pos, 1), 44);
    assert_eq!(perft(&mut pos, 2), 1_920);
    assert_eq!(perft(&mut pos, 3), 79_666);
}

#[test]
fn fen_roundtrip_and_edge_cases() {
    let fens = [
        START_FEN,
        "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C2C4/9/RNBAKABNR b - - 1 1",
        "4k4/9/9/9/9/9/9/9/9/4K4 w - - 0 1",
        "4k4/4a4/4b4/4n4/4c4/4R4/9/9/9/4K4 w - - 0 1",
    ];
    for fen in fens {
        let pos = Position::from_fen(fen).expect("valid fen");
        assert_eq!(pos.to_fen(), fen);
    }

    // UCCI 5-token (`---`) and simplified 4-token/2-token FEN formats must parse cleanly
    let ucci_pos =
        Position::from_fen("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR r --- 0 1")
            .expect("valid UCCI fen");
    assert_eq!(ucci_pos.to_fen(), START_FEN);

    let short_pos =
        Position::from_fen("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w")
            .expect("valid 2-token fen");
    assert_eq!(short_pos.to_fen(), START_FEN);

    // Bare kings: moving Red King from e0 to d0 or f0 is legal, e0 to e1 exposes flying general?
    // Wait: moving e0->e1 stays on file e so kings still face each other (still illegal!).
    let mut bare = Position::from_fen("4k4/9/9/9/9/9/9/9/9/4K4 w - - 0 1").unwrap();
    let mut moves = MoveList::new();
    generate_legal(&mut bare, &mut moves);
    // e0 -> d0, f0 are legal; e0 -> e1 keeps kings facing on file e -> illegal!
    assert_eq!(moves.len, 2);
}

#[test]
fn invalid_fens_rejected() {
    assert!(Position::from_fen("").is_err());
    assert!(Position::from_fen("4k4/9/9/9/9/9/9/9/9/9 w - - 0 1").is_err());
    assert!(Position::from_fen("4k4/9/9/9/9/9/9/9/9/4K4 w\nquit").is_err());
    // King outside palace (a0 / a9) must be rejected
    assert!(Position::from_fen("k8/9/9/9/9/9/9/9/9/4K4 w - - 0 1").is_err());
    assert!(Position::from_fen("4k4/9/9/9/9/9/9/9/9/K8 w - - 0 1").is_err());
}

#[test]
fn pseudo_legal_never_captures_enemy_king() {
    use xiangqix_engine::movegen::generate_pseudo_legal;
    use xiangqix_engine::PieceKind;

    // Contrived position where Red Rook at e8 attacks Black King at e9 on Red's turn
    let pos = Position::from_fen("4k4/4R4/9/9/9/9/9/9/9/4K4 w - - 0 1").unwrap();
    let mut pseudo = MoveList::new();
    generate_pseudo_legal(&pos, &mut pseudo, false);
    for &mv in pseudo.as_slice() {
        if let Some(target_piece) = pos.piece_at(mv.to_sq()) {
            assert_ne!(
                target_piece.kind(),
                PieceKind::King,
                "pseudo-legal move {mv} must never capture a King"
            );
        }
    }
}
