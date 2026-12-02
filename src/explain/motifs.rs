//! Deterministic Chinese Xiangqi tactical, structural, endgame, and rule motif detector.

use crate::attacks::{cannon_capture_attacks, elephant_attacks, knight_attacks, rook_attacks};
use crate::bitboard::Bitboard;
use crate::endgame::{compute_endgame_scale_12, EndgameMaterial};
use crate::position::{Position, RepetitionKind};
use crate::search::see::{piece_see_value, see_ge};
use crate::types::{Color, Move, Piece, PieceKind, Square};

/// Categorized Xiangqi tactical, strategic, endgame, and rule motifs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TacticalMotifKind {
    HollowCannon,
    CentralCannon,
    DoubleCannon,
    SmotheredMate,
    IronBolt,
    HorseBackCannon,
    CrouchingHorse,
    CornerHorse,
    DoubleRookMate,
    HangingPiece,
    ForkAttack,
    Pin,
    BlockedHorseLeg,
    BlockedElephantEye,
    ExposedKing,
    ConnectedRooks,
    CrossedRiverPawn,
    EndgameFortressDraw,
    PerpetualCheckViolation,
    PerpetualChaseViolation,
    SixtyMoveDrawNear,
}

impl TacticalMotifKind {
    pub const fn code(self) -> &'static str {
        match self {
            Self::HollowCannon => "hollow_cannon",
            Self::CentralCannon => "central_cannon",
            Self::DoubleCannon => "double_cannon",
            Self::SmotheredMate => "smothered_mate",
            Self::IronBolt => "iron_bolt",
            Self::HorseBackCannon => "horse_back_cannon",
            Self::CrouchingHorse => "crouching_horse",
            Self::CornerHorse => "corner_horse",
            Self::DoubleRookMate => "double_rook_mate",
            Self::HangingPiece => "hanging_piece",
            Self::ForkAttack => "fork_attack",
            Self::Pin => "pin",
            Self::BlockedHorseLeg => "blocked_horse_leg",
            Self::BlockedElephantEye => "blocked_elephant_eye",
            Self::ExposedKing => "exposed_king",
            Self::ConnectedRooks => "connected_rooks",
            Self::CrossedRiverPawn => "crossed_river_pawn",
            Self::EndgameFortressDraw => "endgame_fortress_draw",
            Self::PerpetualCheckViolation => "perpetual_check_violation",
            Self::PerpetualChaseViolation => "perpetual_chase_violation",
            Self::SixtyMoveDrawNear => "sixty_move_draw_near",
        }
    }

    pub const fn label_zh(self) -> &'static str {
        match self {
            Self::HollowCannon => "空头炮",
            Self::CentralCannon => "当头炮",
            Self::DoubleCannon => "重炮",
            Self::SmotheredMate => "闷宫",
            Self::IronBolt => "铁门栓",
            Self::HorseBackCannon => "马后炮",
            Self::CrouchingHorse => "卧槽马",
            Self::CornerHorse => "挂角马",
            Self::DoubleRookMate => "双车错",
            Self::HangingPiece => "悬子送吃",
            Self::ForkAttack => "捉双抽子",
            Self::Pin => "牵制",
            Self::BlockedHorseLeg => "蹩马腿",
            Self::BlockedElephantEye => "塞象眼",
            Self::ExposedKing => "将帅暴露",
            Self::ConnectedRooks => "双车联通",
            Self::CrossedRiverPawn => "过河兵逼宫",
            Self::EndgameFortressDraw => "例和定式",
            Self::PerpetualCheckViolation => "长将违例风险",
            Self::PerpetualChaseViolation => "长捉违例风险",
            Self::SixtyMoveDrawNear => "临近60回合限着",
        }
    }
}

/// A detected motif instance anchored to a specific side and board coordinates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TacticalMotif {
    pub kind: TacticalMotifKind,
    /// The side that owns the tactical advantage (or suffers the vulnerability/violation).
    pub side: Color,
    /// Relative importance (`1..=5`, where 5 is immediate mating/winning threat).
    pub severity: u8,
    /// Key board squares involved (for UI board highlighting / arrows).
    pub squares: Vec<Square>,
    /// Concise Chinese description of this motif instance.
    pub detail_zh: String,
}

#[inline]
fn side_zh(c: Color) -> &'static str {
    match c {
        Color::Red => "红方",
        Color::Black => "黑方",
    }
}

#[inline]
const fn sq_fr(file: u8, rank: u8) -> Square {
    Square::from_index_unchecked(rank * 9 + file)
}

/// Counts pieces strictly between two squares on the same file or rank.
fn count_between_orthogonal(pos: &Position, a: Square, b: Square) -> Option<usize> {
    let (fa, ra) = (a.file() as i32, a.rank() as i32);
    let (fb, rb) = (b.file() as i32, b.rank() as i32);
    if fa != fb && ra != rb {
        return None;
    }
    let df = (fb - fa).signum();
    let dr = (rb - ra).signum();
    let mut f = fa + df;
    let mut r = ra + dr;
    let mut cnt = 0usize;
    while f != fb || r != rb {
        let sq = sq_fr(f as u8, r as u8);
        if pos.piece_at(sq).is_some() {
            cnt += 1;
        }
        f += df;
        r += dr;
    }
    Some(cnt)
}

/// Classifies classical Xiangqi endgame fortress draw labels when `scale_12 <= 4`.
pub fn endgame_fortress_label(pos: &Position, raw_eval_stm: i32) -> Option<&'static str> {
    if pos.phase > 12 {
        return None;
    }
    let us = EndgameMaterial::from_position(pos, pos.side);
    let them = EndgameMaterial::from_position(pos, pos.side.opposite());
    let scale = compute_endgame_scale_12(&us, &them, raw_eval_stm);
    if scale > 4 {
        return None;
    }
    let (strong, weak) = if raw_eval_stm >= 0 {
        (&us, &them)
    } else {
        (&them, &us)
    };
    if strong.rooks == 1 && strong.knights == 0 && strong.cannons == 0 && strong.pawns == 0 {
        return Some("单车对士象全例和");
    }
    if strong.rooks == 0 && strong.knights == 0 && strong.cannons == 0 {
        if strong.pawns == 0 {
            return Some("双方无进攻子力必和");
        }
        if strong.pawns == 1 && strong.old_pawns == 1 {
            return Some("底兵对士象必和");
        }
        if strong.pawns == 1 {
            return Some("单兵对双士/士象例和");
        }
        return Some("双兵对士象全例和");
    }
    if strong.cannons == 2 && strong.knights == 0 && strong.pawns == 0 {
        return Some("双炮无仕相对士象全例和");
    }
    if strong.cannons == 1 && strong.knights == 0 {
        if strong.pawns == 0 && weak.non_king_total() == 0 {
            return Some("光杆单炮对光将必和");
        }
        if strong.pawns == 0 {
            return Some("单炮无兵对士象例和");
        }
        return Some("单炮弱兵对士象全例和");
    }
    if strong.knights == 1 && strong.cannons == 0 {
        if strong.pawns == 0 {
            return Some("单马对双士/士象例和");
        }
        return Some("单马底兵对双士例和");
    }
    Some("残局例和定式")
}

/// Detects all active Xiangqi tactical, structural, endgame, and rule motifs in `pos`.
pub fn detect_motifs(pos: &Position, raw_eval_stm: i32) -> Vec<TacticalMotif> {
    let mut motifs = Vec::new();
    let occ = pos.occ;
    let occ_file = pos.occ_file;

    for side in [Color::Red, Color::Black] {
        let enemy = side.opposite();
        let enemy_king = pos.king_sq[enemy.index()];
        let cannons_bb = pos.bb_pieces[Piece::new(side, PieceKind::Cannon).index()];
        let rooks_bb = pos.bb_pieces[Piece::new(side, PieceKind::Rook).index()];
        let knights_bb = pos.bb_pieces[Piece::new(side, PieceKind::Knight).index()];
        let pawns_bb = pos.bb_pieces[Piece::new(side, PieceKind::Pawn).index()];
        let enemy_occ = pos.bb_colors[enemy.index()];

        // 1. Cannon batteries against enemy King: Hollow Cannon / Central Cannon / Double Cannon / Smothered Mate
        let mut aligned_file_cannons: Vec<Square> = Vec::new();
        let mut aligned_rank_cannons: Vec<Square> = Vec::new();
        let mut has_central_cannon_pin = false;

        for csq in cannons_bb {
            if csq.file() == enemy_king.file() {
                aligned_file_cannons.push(csq);
                if let Some(between) = count_between_orthogonal(pos, csq, enemy_king) {
                    if between == 0 {
                        motifs.push(TacticalMotif {
                            kind: TacticalMotifKind::HollowCannon,
                            side,
                            severity: 5,
                            squares: vec![csq, enemy_king],
                            detail_zh: format!("{}形成空头炮直指对方将帅", side_zh(side)),
                        });
                    } else if csq.file() == 4 && enemy_king.file() == 4 {
                        motifs.push(TacticalMotif {
                            kind: TacticalMotifKind::CentralCannon,
                            side,
                            severity: 3,
                            squares: vec![csq, enemy_king],
                            detail_zh: format!("{}中炮瞄准对方中宫", side_zh(side)),
                        });
                        if between == 1 {
                            // Verify the single screen piece on file 4 belongs to enemy (pinned defender)
                            let dr = (enemy_king.rank() as i32 - csq.rank() as i32).signum();
                            let mut r = csq.rank() as i32 + dr;
                            while r != enemy_king.rank() as i32 {
                                if let Some(mid_p) = pos.piece_at(sq_fr(4, r as u8)) {
                                    if mid_p.color() == enemy {
                                        has_central_cannon_pin = true;
                                    }
                                    break;
                                }
                                r += dr;
                            }
                        }
                    }
                }
            } else if csq.rank() == enemy_king.rank() {
                aligned_rank_cannons.push(csq);
            }
        }

        if aligned_file_cannons.len() >= 2 {
            motifs.push(TacticalMotif {
                kind: TacticalMotifKind::DoubleCannon,
                side,
                severity: 5,
                squares: vec![aligned_file_cannons[0], aligned_file_cannons[1], enemy_king],
                detail_zh: format!("{}双炮纵线重炮威慑九宫", side_zh(side)),
            });
        } else if aligned_rank_cannons.len() >= 2 {
            motifs.push(TacticalMotif {
                kind: TacticalMotifKind::DoubleCannon,
                side,
                severity: 5,
                squares: vec![aligned_rank_cannons[0], aligned_rank_cannons[1], enemy_king],
                detail_zh: format!("{}双炮横线重炮威慑九宫", side_zh(side)),
            });
        }

        // Smothered mate pattern: enemy king on back rank boxed in by own advisors while cannon checks/aligns
        let enemy_back_rank = if enemy == Color::Black { 9u8 } else { 0u8 };
        if enemy_king.rank() == enemy_back_rank && enemy_king.file() == 4 {
            let left_sq = sq_fr(3, enemy_back_rank);
            let right_sq = sq_fr(5, enemy_back_rank);
            let front_rank = if enemy == Color::Black { 8u8 } else { 1u8 };
            let front_sq = sq_fr(4, front_rank);
            let boxed = pos.piece_at(left_sq).is_some_and(|p| p.color() == enemy)
                && pos.piece_at(right_sq).is_some_and(|p| p.color() == enemy)
                && pos.piece_at(front_sq).is_some_and(|p| p.color() == enemy);
            if boxed {
                for csq in cannons_bb {
                    if cannon_capture_attacks(csq, occ, occ_file).contains(enemy_king) {
                        motifs.push(TacticalMotif {
                            kind: TacticalMotifKind::SmotheredMate,
                            side,
                            severity: 5,
                            squares: vec![csq, enemy_king],
                            detail_zh: format!("{}炮打闷宫，对方将帅被己方子力封死", side_zh(side)),
                        });
                        break;
                    }
                }
            }
        }

        // 2. Iron Bolt (铁门栓): central cannon pinning palace center + rook penetrating enemy palace files/rank
        if has_central_cannon_pin && !rooks_bb.is_empty() {
            let mut iron_rook = None;
            for rsq in rooks_bb {
                let near_palace = (3..=5).contains(&rsq.file())
                    || rsq.rank() == enemy_back_rank
                    || (side == Color::Red && rsq.rank() >= 7)
                    || (side == Color::Black && rsq.rank() <= 2);
                if near_palace {
                    iron_rook = Some(rsq);
                    break;
                }
            }
            if let Some(rsq) = iron_rook {
                motifs.push(TacticalMotif {
                    kind: TacticalMotifKind::IronBolt,
                    side,
                    severity: 5,
                    squares: vec![rsq, enemy_king],
                    detail_zh: format!("{}车炮配合形成铁门栓攻势", side_zh(side)),
                });
            }
        }

        // 3. Crouching Horse (卧槽马), Corner Horse (挂角马), Horse-Back Cannon (马后炮)
        let (crouch_rank, corner_rank) = match side {
            Color::Red => (7u8, 7u8),
            Color::Black => (2u8, 2u8),
        };
        for nsq in knights_bb {
            if nsq.rank() == crouch_rank && (nsq.file() == 2 || nsq.file() == 6) {
                motifs.push(TacticalMotif {
                    kind: TacticalMotifKind::CrouchingHorse,
                    side,
                    severity: 4,
                    squares: vec![nsq, enemy_king],
                    detail_zh: format!("{}卧槽马直逼九宫", side_zh(side)),
                });
            } else if nsq.rank() == corner_rank && (nsq.file() == 3 || nsq.file() == 5) {
                motifs.push(TacticalMotif {
                    kind: TacticalMotifKind::CornerHorse,
                    side,
                    severity: 4,
                    squares: vec![nsq, enemy_king],
                    detail_zh: format!("{}挂角马控制九宫要道", side_zh(side)),
                });
            }

            // Horse-back cannon: knight near palace + cannon aligned with knight and enemy king
            let knight_near_king = (nsq.file() as i32 - enemy_king.file() as i32).abs() <= 2
                && (nsq.rank() as i32 - enemy_king.rank() as i32).abs() <= 2;
            if knight_near_king {
                for csq in cannons_bb {
                    let aligned = (csq.file() == enemy_king.file()
                        && nsq.file() == enemy_king.file())
                        || (csq.rank() == enemy_king.rank() && nsq.rank() == enemy_king.rank());
                    if aligned && cannon_capture_attacks(csq, occ, occ_file).contains(enemy_king) {
                        motifs.push(TacticalMotif {
                            kind: TacticalMotifKind::HorseBackCannon,
                            side,
                            severity: 5,
                            squares: vec![nsq, csq, enemy_king],
                            detail_zh: format!("{}形成马后炮绝杀阵型", side_zh(side)),
                        });
                        break;
                    }
                }
            }
        }

        // 4. Double Rook Mate / Connected Rooks
        let rooks_vec: Vec<Square> = rooks_bb.into_iter().collect();
        if rooks_vec.len() == 2 {
            let (r1, r2) = (rooks_vec[0], rooks_vec[1]);
            let deep_r1 =
                (side == Color::Red && r1.rank() >= 7) || (side == Color::Black && r1.rank() <= 2);
            let deep_r2 =
                (side == Color::Red && r2.rank() >= 7) || (side == Color::Black && r2.rank() <= 2);
            if deep_r1 && deep_r2 {
                motifs.push(TacticalMotif {
                    kind: TacticalMotifKind::DoubleRookMate,
                    side,
                    severity: 5,
                    squares: vec![r1, r2, enemy_king],
                    detail_zh: format!("{}双车深入底线，构成双车错威胁", side_zh(side)),
                });
            } else if rook_attacks(r1, occ, occ_file).contains(r2) {
                motifs.push(TacticalMotif {
                    kind: TacticalMotifKind::ConnectedRooks,
                    side,
                    severity: 2,
                    squares: vec![r1, r2],
                    detail_zh: format!("{}双车联通相互呼应", side_zh(side)),
                });
            }
        }

        // 5. Fork / Double attack (捉双/抽子): single attacker hitting >= 2 valuable enemy targets
        for kind in [PieceKind::Rook, PieceKind::Cannon, PieceKind::Knight] {
            let bb = pos.bb_pieces[Piece::new(side, kind).index()];
            for sq in bb {
                let atk = match kind {
                    PieceKind::Rook => rook_attacks(sq, occ, occ_file),
                    PieceKind::Cannon => cannon_capture_attacks(sq, occ, occ_file),
                    PieceKind::Knight => knight_attacks(sq, occ),
                    _ => Bitboard::EMPTY,
                };
                let mut targets: Vec<Square> = Vec::new();
                for tsq in atk & enemy_occ {
                    if let Some(tp) = pos.piece_at(tsq) {
                        if matches!(
                            tp.kind(),
                            PieceKind::King
                                | PieceKind::Rook
                                | PieceKind::Cannon
                                | PieceKind::Knight
                        ) {
                            targets.push(tsq);
                        }
                    }
                }
                if targets.len() >= 2 {
                    let mut sqs = Vec::with_capacity(1 + targets.len());
                    sqs.push(sq);
                    sqs.extend(targets.iter().copied());
                    motifs.push(TacticalMotif {
                        kind: TacticalMotifKind::ForkAttack,
                        side,
                        severity: 4,
                        squares: sqs,
                        detail_zh: format!(
                            "{}一子同时瞄准对方多个大子（捉双/抽子）",
                            side_zh(side)
                        ),
                    });
                    break;
                }
            }
        }

        // 6. Pin (牵制): enemy major piece pinned between our Rook and enemy King
        for rsq in &rooks_vec {
            if let Some(1) = count_between_orthogonal(pos, *rsq, enemy_king) {
                let (fa, ra) = (rsq.file() as i32, rsq.rank() as i32);
                let (fb, rb) = (enemy_king.file() as i32, enemy_king.rank() as i32);
                let df = (fb - fa).signum();
                let dr = (rb - ra).signum();
                let (mut f, mut r) = (fa + df, ra + dr);
                while f != fb || r != rb {
                    let mid = sq_fr(f as u8, r as u8);
                    if let Some(mp) = pos.piece_at(mid) {
                        if mp.color() == enemy
                            && matches!(
                                mp.kind(),
                                PieceKind::Rook | PieceKind::Cannon | PieceKind::Knight
                            )
                        {
                            motifs.push(TacticalMotif {
                                kind: TacticalMotifKind::Pin,
                                side,
                                severity: 4,
                                squares: vec![*rsq, mid, enemy_king],
                                detail_zh: format!("{}车牵制对方主力棋子于将帅线上", side_zh(side)),
                            });
                        }
                        break;
                    }
                    f += df;
                    r += dr;
                }
            }
        }

        // 7. Hanging piece (悬子): our valuable piece attacked by enemy and losing on SEE
        let enemy_attacks = pos.attacked_squares_by(enemy);
        for kind in [PieceKind::Rook, PieceKind::Cannon, PieceKind::Knight] {
            let bb = pos.bb_pieces[Piece::new(side, kind).index()];
            for sq in bb {
                if !enemy_attacks.contains(sq) {
                    continue;
                }
                // Find the cheapest enemy attacker to test SEE from enemy's perspective
                let mut best_loss = false;
                let mut test_pos = pos.clone();
                test_pos.side = enemy;
                for atk_kind in [
                    PieceKind::Pawn,
                    PieceKind::Advisor,
                    PieceKind::Elephant,
                    PieceKind::Knight,
                    PieceKind::Cannon,
                    PieceKind::Rook,
                ] {
                    let ebb = pos.bb_pieces[Piece::new(enemy, atk_kind).index()];
                    for esq in ebb {
                        let hits = match atk_kind {
                            PieceKind::Rook => rook_attacks(esq, occ, occ_file).contains(sq),
                            PieceKind::Cannon => {
                                cannon_capture_attacks(esq, occ, occ_file).contains(sq)
                            }
                            PieceKind::Knight => knight_attacks(esq, occ).contains(sq),
                            PieceKind::Elephant => elephant_attacks(esq, occ).contains(sq),
                            PieceKind::Advisor => crate::attacks::advisor_attacks(esq).contains(sq),
                            PieceKind::Pawn => {
                                crate::attacks::pawn_attacks(enemy, esq).contains(sq)
                            }
                            PieceKind::King => false,
                        };
                        if hits {
                            let cap = Move::new(esq, sq, true);
                            if test_pos.is_legal_pseudo_move(cap)
                                && see_ge(&test_pos, cap, piece_see_value(kind) / 2)
                            {
                                best_loss = true;
                                break;
                            }
                        }
                    }
                    if best_loss {
                        break;
                    }
                }
                if best_loss {
                    motifs.push(TacticalMotif {
                        kind: TacticalMotifKind::HangingPiece,
                        side,
                        severity: if kind == PieceKind::Rook { 5 } else { 4 },
                        squares: vec![sq],
                        detail_zh: format!("{}存在无根/受损悬子，面临丢子风险", side_zh(side)),
                    });
                }
            }
        }

        // 8. Blocked Horse Leg (蹩马腿) & Blocked Elephant Eye (塞象眼)
        for nsq in knights_bb {
            let moves = knight_attacks(nsq, occ);
            if moves.count() <= 1 {
                motifs.push(TacticalMotif {
                    kind: TacticalMotifKind::BlockedHorseLeg,
                    side,
                    severity: 2,
                    squares: vec![nsq],
                    detail_zh: format!("{}马腿受蹩，出路严重受限", side_zh(side)),
                });
                break;
            }
        }
        let elephants_bb = pos.bb_pieces[Piece::new(side, PieceKind::Elephant).index()];
        for esq in elephants_bb {
            let mut blocked_by_enemy = false;
            let (f, r) = (esq.file() as i32, esq.rank() as i32);
            for (df, dr) in [(-1, -1), (1, -1), (-1, 1), (1, 1)] {
                let (ef, er) = (f + df, r + dr);
                let (tf, tr) = (f + 2 * df, r + 2 * dr);
                let in_own_half = if side == Color::Red {
                    (0..=4).contains(&tr)
                } else {
                    (5..=9).contains(&tr)
                };
                if (0..=8).contains(&tf) && in_own_half {
                    let eye = sq_fr(ef as u8, er as u8);
                    if pos.piece_at(eye).is_some_and(|p| p.color() == enemy) {
                        blocked_by_enemy = true;
                        break;
                    }
                }
            }
            if blocked_by_enemy {
                motifs.push(TacticalMotif {
                    kind: TacticalMotifKind::BlockedElephantEye,
                    side,
                    severity: 2,
                    squares: vec![esq],
                    detail_zh: format!("{}被对方塞象眼，防线受阻", side_zh(side)),
                });
                break;
            }
        }

        // 9. Exposed King (缺仕相)
        let def_cnt = pos.piece_counts[side.index()][PieceKind::Advisor.index()]
            + pos.piece_counts[side.index()][PieceKind::Elephant.index()];
        let enemy_heavy = pos.piece_counts[enemy.index()][PieceKind::Rook.index()] * 2
            + pos.piece_counts[enemy.index()][PieceKind::Cannon.index()]
            + pos.piece_counts[enemy.index()][PieceKind::Knight.index()];
        if def_cnt <= 1 && enemy_heavy >= 2 {
            motifs.push(TacticalMotif {
                kind: TacticalMotifKind::ExposedKing,
                side,
                severity: 3,
                squares: vec![pos.king_sq[side.index()]],
                detail_zh: format!("{}残缺仕相且对方尚有强攻子力，将帅暴露", side_zh(side)),
            });
        }

        // 10. Deep crossed-river pawn (过河兵逼宫)
        for psq in pawns_bb {
            let deep = (side == Color::Red && psq.rank() >= 6 && (2..=6).contains(&psq.file()))
                || (side == Color::Black && psq.rank() <= 3 && (2..=6).contains(&psq.file()));
            if deep {
                motifs.push(TacticalMotif {
                    kind: TacticalMotifKind::CrossedRiverPawn,
                    side,
                    severity: 2,
                    squares: vec![psq],
                    detail_zh: format!("{}过河兵深入九宫前沿助攻", side_zh(side)),
                });
                break;
            }
        }
    }

    // 11. Endgame fortress draw classification
    if let Some(label) = endgame_fortress_label(pos, raw_eval_stm) {
        motifs.push(TacticalMotif {
            kind: TacticalMotifKind::EndgameFortressDraw,
            side: pos.side,
            severity: 3,
            squares: Vec::new(),
            detail_zh: format!("残局定式：{label}"),
        });
    }

    // 12. Rule & repetition risk motifs
    match pos.game_repetition_status() {
        RepetitionKind::PerpetualCheckBy(violator) => {
            motifs.push(TacticalMotif {
                kind: TacticalMotifKind::PerpetualCheckViolation,
                side: violator,
                severity: 5,
                squares: vec![pos.king_sq[violator.opposite().index()]],
                detail_zh: format!("{}存在长将违例判负风险，须立即变着", side_zh(violator)),
            });
        }
        RepetitionKind::PerpetualChaseBy(violator) => {
            motifs.push(TacticalMotif {
                kind: TacticalMotifKind::PerpetualChaseViolation,
                side: violator,
                severity: 4,
                squares: Vec::new(),
                detail_zh: format!("{}存在长捉违例风险，建议改换招法", side_zh(violator)),
            });
        }
        RepetitionKind::None | RepetitionKind::Draw => {}
    }

    if pos.halfmove_clock >= 100 {
        motifs.push(TacticalMotif {
            kind: TacticalMotifKind::SixtyMoveDrawNear,
            side: pos.side,
            severity: 2,
            squares: Vec::new(),
            detail_zh: format!(
                "已连续 {} 半回合无吃子，临近 60 回合自然限着判和",
                pos.halfmove_clock
            ),
        });
    }

    // Sort by severity descending, then stable kind order
    motifs.sort_by(|a, b| {
        b.severity
            .cmp(&a.severity)
            .then_with(|| a.kind.code().cmp(b.kind.code()))
    });
    motifs
}
