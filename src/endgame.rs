//! Classical Chinese Xiangqi endgame fortress classification (`例胜 / 例和定式`),
//! drawish scaling (`scale_12`), and endgame king-assist / pawn-proximity evaluation.

use crate::bitboard::{BLACK_HALF, RANK_MASKS, RED_HALF};
use crate::position::Position;
use crate::types::{Color, Piece, PieceKind};

#[derive(Clone, Copy, Debug)]
pub struct EndgameMaterial {
    pub advisors: i32,
    pub elephants: i32,
    pub rooks: i32,
    pub knights: i32,
    pub cannons: i32,
    pub pawns: i32,
    pub crossed_pawns: i32,
    pub old_pawns: i32,
}

impl EndgameMaterial {
    #[inline]
    pub fn from_position(pos: &Position, color: Color) -> Self {
        let c = &pos.piece_counts[color.index()];
        let advisors = c[PieceKind::Advisor.index()] as i32;
        let elephants = c[PieceKind::Elephant.index()] as i32;
        let rooks = c[PieceKind::Rook.index()] as i32;
        let knights = c[PieceKind::Knight.index()] as i32;
        let cannons = c[PieceKind::Cannon.index()] as i32;
        let pawns = c[PieceKind::Pawn.index()] as i32;

        let (crossed_pawns, old_pawns) = if pawns == 0 {
            (0, 0)
        } else {
            let pawns_bb = pos.bb_pieces[Piece::new(color, PieceKind::Pawn).index()];
            let (crossed_mask, back_rank_mask) = match color {
                Color::Red => (BLACK_HALF, RANK_MASKS[9]),
                Color::Black => (RED_HALF, RANK_MASKS[0]),
            };
            (
                (pawns_bb & crossed_mask).count() as i32,
                (pawns_bb & back_rank_mask).count() as i32,
            )
        };

        Self {
            advisors,
            elephants,
            rooks,
            knights,
            cannons,
            pawns,
            crossed_pawns,
            old_pawns,
        }
    }

    #[inline]
    pub const fn non_king_total(&self) -> i32 {
        self.advisors + self.elephants + self.rooks + self.knights + self.cannons + self.pawns
    }
}

/// Computes the 12-based endgame scaling factor (`0..=12`) for `raw_tapered` score
/// according to Chinese Xiangqi endgame theory (`例胜 / 例和`).
#[inline]
pub fn compute_endgame_scale_12(
    us: &EndgameMaterial,
    them: &EndgameMaterial,
    raw_tapered: i32,
) -> i32 {
    let (strong, weak) = if raw_tapered >= 0 {
        (us, them)
    } else {
        (them, us)
    };

    let weak_full_defense = weak.advisors >= 2 && weak.elephants >= 2;
    let weak_pair_defense =
        weak.advisors >= 2 || weak.elephants >= 2 || (weak.advisors >= 1 && weak.elephants >= 1);

    // 1. Single Rook vs Fortress (单车对士象全 / 炮士象全 / 马士象全)
    if strong.rooks == 1 && strong.knights == 0 && strong.cannons == 0 && strong.pawns == 0 {
        if weak.rooks == 0 && weak_full_defense {
            return 4;
        }
        return 12;
    }

    if strong.rooks > 0 {
        return 12;
    }

    // 2. Pawn-only endgames (无车马炮)
    if strong.knights == 0 && strong.cannons == 0 {
        if strong.pawns == 0 {
            return 1;
        }
        if strong.pawns == 1 {
            if strong.old_pawns == 1 && (weak.advisors + weak.elephants >= 1) {
                return 1; // 底线老兵对单士/单象必和
            }
            if weak_pair_defense {
                return 2; // 单兵对双士/双象/士象例和
            }
            if weak.advisors == 1 || weak.elephants == 1 {
                return 6; // 单兵对单士/单象难胜
            }
        } else if strong.pawns == 2 {
            if strong.old_pawns == 2 && weak.advisors >= 2 {
                return 2; // 双底兵对双士必和
            }
            if weak_full_defense {
                return 3; // 双兵对士象全例和
            }
        }
        return 12;
    }

    // 3. Double Cannons without Rooks/Knights (双炮无仕相无兵对士象全例和)
    if strong.cannons == 2
        && strong.knights == 0
        && strong.pawns == 0
        && strong.advisors == 0
        && strong.elephants == 0
        && weak.rooks == 0
        && weak.knights == 0
        && weak.cannons == 0
        && weak.pawns == 0
        && weak_full_defense
    {
        return 3;
    }

    // 4. Single Cannon without Rooks/Knights (单炮类残局)
    if strong.cannons == 1 && strong.knights == 0 {
        if strong.pawns == 0 {
            if strong.advisors == 0
                && strong.elephants == 0
                && weak.rooks == 0
                && weak.knights == 0
                && weak.cannons == 0
                && weak.pawns == 0
            {
                if weak.non_king_total() == 0 {
                    return 1; // 光杆单炮对光将：绝对无炮架必和
                }
                if weak.advisors == 1 && weak.elephants == 0 {
                    return 1; // 无仕相单炮对单士：全局仅一士无法成杀，绝对必和
                }
            }
            if weak_pair_defense {
                return 2; // 单炮无兵对双士/双象/士象例和
            }
        } else if strong.pawns == 1
            && strong.old_pawns == 1
            && strong.advisors + strong.elephants == 0
            && weak_full_defense
        {
            return 3; // 无仕相单炮底兵例和士象全
        } else if strong.pawns == 1 && strong.crossed_pawns == 0 && weak_full_defense {
            return 4; // 单炮带未过河兵对士象全
        }
        return 12;
    }

    // 5. Single Knight without Rooks/Cannons (单马类残局)
    if strong.knights == 1 && strong.cannons == 0 {
        if strong.pawns == 0 {
            if weak_pair_defense {
                return 2; // 单马无兵对双士/双象/士象例和
            }
            if weak.advisors == 1 {
                return 6; // 单马对单士难胜
            }
            if weak.elephants == 1 {
                return 5; // 单马对单象难胜
            }
        } else if strong.pawns == 1 && strong.old_pawns == 1 && weak.advisors >= 2 {
            return 2; // 单马底兵例和双士
        }
        return 12;
    }

    12
}

/// Evaluates endgame-specific positional bonuses (`pos.phase <= 16`) from `pos.side`'s perspective:
/// - King central file assist (`老将占中助攻`) when the opponent has no Rooks
/// - Crossed-river pawn proximity to the enemy King (`过河兵逼宫`)
#[inline]
pub fn evaluate_endgame_bonus(pos: &Position) -> i32 {
    if pos.phase > 16 {
        return 0;
    }
    let us = pos.side;
    let them = us.opposite();
    let eg_weight = 16 - pos.phase.clamp(0, 16); // 0..=16
    let diff = side_endgame_activity(pos, us) - side_endgame_activity(pos, them);
    (diff * eg_weight) / 16
}

#[inline]
fn side_endgame_activity(pos: &Position, color: Color) -> i32 {
    let enemy = color.opposite();
    let mut bonus = 0i32;

    let opp_rooks = pos.bb_pieces[Piece::new(enemy, PieceKind::Rook).index()];
    let our_king = pos.king_sq[color.index()];
    if opp_rooks.is_empty() && our_king.file() == 4 {
        bonus += 10;
    }

    let enemy_king = pos.king_sq[enemy.index()];
    let ek_f = enemy_king.file() as i32;
    let ek_r = enemy_king.rank() as i32;

    let crossed_mask = match color {
        Color::Red => BLACK_HALF,
        Color::Black => RED_HALF,
    };
    let back_rank = if color == Color::Red { 9 } else { 0 };
    let crossed_pawns = pos.bb_pieces[Piece::new(color, PieceKind::Pawn).index()] & crossed_mask;

    for sq in crossed_pawns {
        let dist = (sq.file() as i32 - ek_f).abs() + (sq.rank() as i32 - ek_r).abs();
        let prox = (7 - dist).max(0);
        if sq.rank() == back_rank {
            // Back-rank old pawn loses forward mobility
            bonus += prox * 2 - 8;
        } else {
            bonus += prox * 5;
        }
    }

    bonus
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endgame_bare_cannon_and_single_knight_fortresses_scale_down() {
        // Bare Cannon vs Bare King is a dead draw (scale_12 == 1)
        let bare_cannon = Position::from_fen("4k4/9/9/9/9/9/9/9/4C4/4K4 w - - 0 1").unwrap();
        let us = EndgameMaterial::from_position(&bare_cannon, Color::Red);
        let them = EndgameMaterial::from_position(&bare_cannon, Color::Black);
        assert_eq!(compute_endgame_scale_12(&us, &them, 400), 1);

        // Single Knight vs 2 Advisors is a fortress draw (scale_12 == 2)
        let knight_vs_advisors =
            Position::from_fen("3ak4/4a4/9/9/4N4/9/9/9/9/4K4 w - - 0 1").unwrap();
        let us_k = EndgameMaterial::from_position(&knight_vs_advisors, Color::Red);
        let them_k = EndgameMaterial::from_position(&knight_vs_advisors, Color::Black);
        assert_eq!(compute_endgame_scale_12(&us_k, &them_k, 300), 2);

        // Old pawn on back rank vs single advisor is a draw (scale_12 == 1)
        let old_pawn = Position::from_fen("3ak1P2/9/9/9/9/9/9/9/9/4K4 w - - 0 1").unwrap();
        let us_p = EndgameMaterial::from_position(&old_pawn, Color::Red);
        let them_p = EndgameMaterial::from_position(&old_pawn, Color::Black);
        assert_eq!(compute_endgame_scale_12(&us_p, &them_p, 100), 1);

        // Single Rook vs bare full defense (1R vs 2A2E) scales drawishly (scale_12 == 4)
        let rook_vs_full = Position::from_fen("2bakab2/9/9/9/4R4/9/9/9/9/4K4 w - - 0 1").unwrap();
        let us_r = EndgameMaterial::from_position(&rook_vs_full, Color::Red);
        let them_r = EndgameMaterial::from_position(&rook_vs_full, Color::Black);
        assert_eq!(compute_endgame_scale_12(&us_r, &them_r, 600), 4);

        // Bare single Cannon vs single Advisor is an absolute draw (scale_12 == 1)
        let cannon_vs_adv = Position::from_fen("3ak4/9/9/9/9/9/9/4C4/9/4K4 w - - 0 1").unwrap();
        let us_ca = EndgameMaterial::from_position(&cannon_vs_adv, Color::Red);
        let them_ca = EndgameMaterial::from_position(&cannon_vs_adv, Color::Black);
        assert_eq!(compute_endgame_scale_12(&us_ca, &them_ca, 250), 1);

        // Bare Cannon + back-rank old pawn vs full defense scales drawishly (scale_12 == 3)
        let cannon_old_pawn =
            Position::from_fen("2bakabP1/9/9/9/9/9/9/4C4/9/4K4 w - - 0 1").unwrap();
        let us_co = EndgameMaterial::from_position(&cannon_old_pawn, Color::Red);
        let them_co = EndgameMaterial::from_position(&cannon_old_pawn, Color::Black);
        assert_eq!(compute_endgame_scale_12(&us_co, &them_co, 300), 3);

        // Bare Double Cannons vs full defense scales drawishly (scale_12 == 3),
        // while Double Cannons WITH an own Advisor keeps full winning scale (12)!
        let bare_2c = Position::from_fen("2bakab2/9/9/9/9/9/9/2C1C4/9/4K4 w - - 0 1").unwrap();
        let us_2c = EndgameMaterial::from_position(&bare_2c, Color::Red);
        let them_2c = EndgameMaterial::from_position(&bare_2c, Color::Black);
        assert_eq!(compute_endgame_scale_12(&us_2c, &them_2c, 500), 3);

        let adv_2c = Position::from_fen("2bakab2/9/9/9/9/9/9/2C1C4/4A4/4K4 w - - 0 1").unwrap();
        let us_a2c = EndgameMaterial::from_position(&adv_2c, Color::Red);
        let them_a2c = EndgameMaterial::from_position(&adv_2c, Color::Black);
        assert_eq!(compute_endgame_scale_12(&us_a2c, &them_a2c, 500), 12);

        // Single Knight + back-rank old pawn vs Pair Advisors scales drawishly (scale_12 == 2)
        let knight_old_pawn =
            Position::from_fen("3ak1P2/4a4/9/9/4N4/9/9/9/9/4K4 w - - 0 1").unwrap();
        let us_no = EndgameMaterial::from_position(&knight_old_pawn, Color::Red);
        let them_no = EndgameMaterial::from_position(&knight_old_pawn, Color::Black);
        assert_eq!(compute_endgame_scale_12(&us_no, &them_no, 300), 2);
    }

    #[test]
    fn endgame_bonus_rewards_pawn_approaching_enemy_king() {
        let near = Position::from_fen("4k4/3P5/9/9/9/9/9/9/9/4K4 w - - 0 1").unwrap();
        let far = Position::from_fen("4k4/9/9/P8/9/9/9/9/9/4K4 w - - 0 1").unwrap();
        assert!(evaluate_endgame_bonus(&near) > evaluate_endgame_bonus(&far));
    }
}
