//! Chinese Xiangqi traditional 4-character notation (`炮二平五`, `马8进7`, `前车进二`)
//! formatting and flexible parsing.

use crate::bitboard::FILE_MASKS;
use crate::movegen::{generate_legal, MoveList};
use crate::position::Position;
use crate::types::{Color, Move, Piece, PieceKind, Square};

const RED_NUMS: [char; 9] = ['一', '二', '三', '四', '五', '六', '七', '八', '九'];
const BLACK_NUMS: [char; 9] = ['1', '2', '3', '4', '5', '6', '7', '8', '9'];

#[inline]
const fn piece_chinese_char(piece: Piece) -> char {
    match (piece.color(), piece.kind()) {
        (Color::Red, PieceKind::King) => '帅',
        (Color::Black, PieceKind::King) => '将',
        (Color::Red, PieceKind::Advisor) => '仕',
        (Color::Black, PieceKind::Advisor) => '士',
        (Color::Red, PieceKind::Elephant) => '相',
        (Color::Black, PieceKind::Elephant) => '象',
        (_, PieceKind::Knight) => '马',
        (_, PieceKind::Rook) => '车',
        (_, PieceKind::Cannon) => '炮',
        (Color::Red, PieceKind::Pawn) => '兵',
        (Color::Black, PieceKind::Pawn) => '卒',
    }
}

/// Converts a 0-based board `file` (`0..9`, `a..i`) to 1-based right-to-left line number (`1..=9`)
/// from `color`'s perspective.
#[inline]
const fn file_to_line_num(color: Color, file: u8) -> u8 {
    match color {
        Color::Red => 9 - file,
        Color::Black => file + 1,
    }
}

#[inline]
fn num_to_display_char(color: Color, n: u8) -> char {
    let idx = (n.saturating_sub(1) as usize).min(8);
    match color {
        Color::Red => RED_NUMS[idx],
        Color::Black => BLACK_NUMS[idx],
    }
}

fn parse_line_or_step_num(c: char) -> Option<u8> {
    match c {
        '1' | '１' | '一' => Some(1),
        '2' | '２' | '二' => Some(2),
        '3' | '３' | '三' => Some(3),
        '4' | '４' | '四' => Some(4),
        '5' | '５' | '五' => Some(5),
        '6' | '６' | '六' => Some(6),
        '7' | '７' | '七' => Some(7),
        '8' | '８' | '八' => Some(8),
        '9' | '９' | '九' => Some(9),
        _ => None,
    }
}

fn parse_piece_kind(c: char) -> Option<PieceKind> {
    match c {
        '帅' | '帥' | '将' | '將' => Some(PieceKind::King),
        '仕' | '士' => Some(PieceKind::Advisor),
        '相' | '象' => Some(PieceKind::Elephant),
        '马' | '馬' => Some(PieceKind::Knight),
        '车' | '車' => Some(PieceKind::Rook),
        '炮' | '包' | '砲' => Some(PieceKind::Cannon),
        '兵' | '卒' => Some(PieceKind::Pawn),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MoveDir {
    Advance, // 进
    Retreat, // 退
    Flat,    // 平
}

fn parse_dir(c: char) -> Option<MoveDir> {
    match c {
        '进' | '進' => Some(MoveDir::Advance),
        '退' => Some(MoveDir::Retreat),
        '平' => Some(MoveDir::Flat),
        _ => None,
    }
}

/// Returns pieces of `piece` on `file`, ordered from front (closest to enemy) to back.
fn same_file_pieces_front_to_back(pos: &Position, piece: Piece, file: u8) -> Vec<Square> {
    let bb = pos.bb_pieces[piece.index()] & FILE_MASKS[file as usize];
    let mut sqs: Vec<Square> = bb.into_iter().collect();
    match piece.color() {
        Color::Red => sqs.sort_by_key(|s| std::cmp::Reverse(s.rank())),
        Color::Black => sqs.sort_by_key(|s| s.rank()),
    }
    sqs
}

/// Formats a move `mv` on `pos` into canonical 4-char Chinese Xiangqi notation
/// (e.g. `"炮二平五"` for Red, `"马8进7"` for Black, `"前车进二"` for disambiguated files).
pub fn move_to_chinese(pos: &Position, mv: Move) -> Result<String, String> {
    if mv.is_none() {
        return Err("cannot format Move::NONE".into());
    }
    let from = mv.from_sq();
    let to = mv.to_sq();
    let Some(piece) = pos.piece_at(from) else {
        return Err(format!("no piece on source square {from}"));
    };
    let color = piece.color();
    let kind = piece.kind();
    let p_char = piece_chinese_char(piece);

    let same_file = same_file_pieces_front_to_back(pos, piece, from.file());
    let use_prefix = same_file.len() >= 2
        && !matches!(
            kind,
            PieceKind::Advisor | PieceKind::Elephant | PieceKind::King
        );

    let (c1, c2) = if use_prefix {
        let rank_idx = same_file.iter().position(|&s| s == from).unwrap_or(0);
        let prefix = match (same_file.len(), rank_idx) {
            (_, 0) => '前',
            (2, _) => '后',
            (3, 1) => '中',
            (3, _) => '后',
            (len, idx) if idx + 1 == len => '后',
            (_, idx) => RED_NUMS[idx.min(8)],
        };
        (prefix, p_char)
    } else {
        let line_num = file_to_line_num(color, from.file());
        (p_char, num_to_display_char(color, line_num))
    };

    let (c3, c4) = if from.rank() == to.rank() {
        let target_line = file_to_line_num(color, to.file());
        ('平', num_to_display_char(color, target_line))
    } else {
        let is_advance = match color {
            Color::Red => to.rank() > from.rank(),
            Color::Black => to.rank() < from.rank(),
        };
        let dir_char = if is_advance { '进' } else { '退' };
        let n4 = match kind {
            PieceKind::Advisor | PieceKind::Elephant | PieceKind::Knight => {
                file_to_line_num(color, to.file())
            }
            PieceKind::King | PieceKind::Rook | PieceKind::Cannon | PieceKind::Pawn => {
                from.rank().abs_diff(to.rank())
            }
        };
        (dir_char, num_to_display_char(color, n4))
    };

    let mut out = String::with_capacity(12);
    out.push(c1);
    out.push(c2);
    out.push(c3);
    out.push(c4);
    Ok(out)
}

/// Parses a 4-character Chinese Xiangqi notation string (accepting Red/Black numerals,
/// traditional/simplified characters, and `前/中/后` prefixes) into a legal `Move` in `pos`.
pub fn parse_chinese_move(pos: &mut Position, notation: &str) -> Result<Move, String> {
    let chars: Vec<char> = notation.trim().chars().collect();
    if chars.len() != 4 {
        return Err(format!(
            "expected 4-character Chinese move, got '{notation}'"
        ));
    }

    let dir = parse_dir(chars[2])
        .ok_or_else(|| format!("invalid direction '{}' in '{notation}'", chars[2]))?;
    let num4 = parse_line_or_step_num(chars[3])
        .ok_or_else(|| format!("invalid target/step number '{}' in '{notation}'", chars[3]))?;

    let mut legal = MoveList::new();
    generate_legal(pos, &mut legal);
    let us = pos.side;

    let mut matches = Vec::new();
    for &mv in legal.as_slice() {
        let from = mv.from_sq();
        let to = mv.to_sq();
        let Some(piece) = pos.piece_at(from) else {
            continue;
        };
        let kind = piece.kind();

        // Check direction & 4th character first
        let mv_dir = if from.rank() == to.rank() {
            MoveDir::Flat
        } else {
            let adv = match us {
                Color::Red => to.rank() > from.rank(),
                Color::Black => to.rank() < from.rank(),
            };
            if adv {
                MoveDir::Advance
            } else {
                MoveDir::Retreat
            }
        };
        if mv_dir != dir {
            continue;
        }

        let expected_num4 = if mv_dir == MoveDir::Flat {
            file_to_line_num(us, to.file())
        } else {
            match kind {
                PieceKind::Advisor | PieceKind::Elephant | PieceKind::Knight => {
                    file_to_line_num(us, to.file())
                }
                PieceKind::King | PieceKind::Rook | PieceKind::Cannon | PieceKind::Pawn => {
                    from.rank().abs_diff(to.rank())
                }
            }
        };
        if expected_num4 != num4 {
            continue;
        }

        // Check first 2 characters: either `<Prefix><Piece>` or `<Piece><StartLine>`
        let same_file = same_file_pieces_front_to_back(pos, piece, from.file());
        let rank_idx = same_file.iter().position(|&s| s == from).unwrap_or(0);

        let prefix_match = match chars[0] {
            '前' => same_file.len() >= 2 && rank_idx == 0,
            '中' => same_file.len() >= 3 && rank_idx == 1,
            '后' | '後' => same_file.len() >= 2 && rank_idx + 1 == same_file.len(),
            _ => {
                same_file.len() >= 4
                    && parse_line_or_step_num(chars[0]).is_some_and(|n| {
                        let idx = (n as usize).saturating_sub(1);
                        n >= 1 && (n as usize) <= same_file.len() && rank_idx == idx
                    })
            }
        };

        if prefix_match {
            if parse_piece_kind(chars[1]) == Some(kind) {
                matches.push(mv);
            }
        } else if parse_piece_kind(chars[0]) == Some(kind) {
            if let Some(start_line) = parse_line_or_step_num(chars[1]) {
                if file_to_line_num(us, from.file()) == start_line {
                    matches.push(mv);
                }
            }
        }
    }

    match matches.len() {
        1 => Ok(matches[0]),
        0 => Err(format!(
            "no legal move matches Chinese notation '{notation}'"
        )),
        _ => Err(format!("ambiguous Chinese notation '{notation}'")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chinese_notation_roundtrip_opening_and_disambiguation() {
        let mut pos = Position::startpos();
        let sequence = [
            ("h2e2", "炮二平五"),
            ("h9g7", "马8进7"),
            ("h0g2", "马二进三"),
            ("i9h9", "车9平8"),
            ("i0h0", "车一平二"),
            ("b9c7", "马2进3"),
            ("c3c4", "兵七进一"),
            ("c6c5", "卒3进1"),
            ("b0c2", "马八进七"),
            ("a9b9", "车1平2"),
            ("a0b0", "车九平八"),
        ];
        for (uci_str, expected_cn) in sequence {
            let parsed_cn = parse_chinese_move(&mut pos, expected_cn).expect("parse chinese");
            assert_eq!(parsed_cn.to_uci(), uci_str);
            let formatted = move_to_chinese(&pos, parsed_cn).expect("format chinese");
            assert_eq!(formatted, expected_cn);
            pos.make_move(parsed_cn);
        }

        // Two Red Rooks on file a (`a1` and `a5`): `a5a7` is `前车进二`, `a1a3` is `后车进二`
        let mut double_rooks = Position::from_fen("3k5/9/9/9/R8/9/9/9/R8/4K4 w - - 0 1").unwrap();
        let front_mv = parse_chinese_move(&mut double_rooks, "前车进二").unwrap();
        assert_eq!(front_mv.to_uci(), "a5a7");
        assert_eq!(
            move_to_chinese(&double_rooks, front_mv).unwrap(),
            "前车进二"
        );

        let back_mv = parse_chinese_move(&mut double_rooks, "后车进二").unwrap();
        assert_eq!(back_mv.to_uci(), "a1a3");
        assert_eq!(move_to_chinese(&double_rooks, back_mv).unwrap(), "后车进二");

        // Four Red Pawns on file e (`e8, e7, e6, e5`): roundtrip 前/二/三/后
        let mut four_pawns =
            Position::from_fen("3k5/4P4/4P4/4P4/4P4/9/9/9/9/4K4 w - - 0 1").unwrap();
        for (uci, cn) in [
            ("e8d8", "前兵平六"),
            ("e7d7", "二兵平六"),
            ("e6d6", "三兵平六"),
            ("e5d5", "后兵平六"),
        ] {
            let parsed = parse_chinese_move(&mut four_pawns, cn).expect(cn);
            assert_eq!(parsed.to_uci(), uci);
            assert_eq!(move_to_chinese(&four_pawns, parsed).unwrap(), cn);
        }
    }
}
