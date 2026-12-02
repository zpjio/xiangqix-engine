//! Classical Chinese Xiangqi Opening Nomenclature Dictionary (中国象棋经典布局名称词典).
//!
//! Identifies standard Xiangqi opening systems and named variations via Zobrist position hashes
//! replayed from `START_FEN`, enabling explainable game reviews and opening-book labeling.

use std::collections::HashMap;
use std::sync::LazyLock;

use crate::position::Position;
use crate::types::Move;

/// `(uci_move_sequence, chinese_opening_name)` ordered from broad systems to deep variations.
const NAMED_OPENINGS: &[(&str, &str)] = &[
    // 中炮系 (Central Cannon)
    ("h2e2", "中炮局"),
    ("b2e2", "左中炮局"),
    ("h2e2 h9g7", "中炮对屏风马"),
    ("h2e2 b9c7", "中炮对屏风马"),
    ("h2e2 h9g7 b0c2 i9h9 a0b0 b9c7", "中炮直车对屏风马"),
    ("h2e2 h9g7 b0c2 i9h9 a0b0 b9c7 c3c4", "中炮进三兵对屏风马"),
    (
        "h2e2 h9g7 b0c2 i9h9 a0b0 b9c7 c3c4 a9b9",
        "中炮进三兵对屏风马双直车",
    ),
    ("h2e2 h9g7 b0c2 i9h9 a0b0 b9c7 g3g4", "中炮进七兵对屏风马"),
    (
        "h2e2 h9g7 b0c2 i9h9 a0b0 b9c7 g3g4 c6c5",
        "中炮进七兵对屏风马挺7卒",
    ),
    ("h2e2 h9g7 b0c2 i9h9 a0b0 b9c7 b2c2", "五八炮对屏风马"),
    ("h2e2 h9g7 b0c2 i9h9 a0b0 b9c7 b2d2", "五七炮对屏风马"),
    (
        "h2e2 h9g7 b0c2 i9h9 a0b0 b9c7 h0g2 c6c5 b2d2 a9b9",
        "五七炮对屏风马进7卒",
    ),
    (
        "h2e2 h9g7 b0c2 i9h9 a0b0 b9c7 g3g4 c6c5 b0b4",
        "中炮过河车对屏风马",
    ),
    (
        "h2e2 h9g7 b0c2 i9h9 a0b0 b9c7 g3g4 c6c5 b0b4 h7i7",
        "中炮过河车对屏风马平炮兑车",
    ),
    (
        "h2e2 h9g7 b0c2 i9h9 a0b0 b9c7 g3g4 c6c5 b0b4 b7c7",
        "中炮过河车对屏风马左马盘河",
    ),
    ("h2e2 h9g7 b0c2 b7d7", "中炮对反宫马"),
    ("h2e2 b9c7 b0c2 h7f7", "中炮对反宫马"),
    (
        "h2e2 b9c7 b0c2 c9e7 a0b0 h9g7 c3c4 h7f7",
        "中炮进三兵对反宫马",
    ),
    ("h2e2 h9g7 b0c2 a9a8", "中炮对单提马横车"),
    ("h2e2 b9a7", "中炮对单提马"),
    ("h2e2 h7e7", "顺炮局"),
    ("h2e2 h7e7 b0c2 h9g7 a0b0 i9h9", "顺炮直车对直车"),
    (
        "h2e2 h7e7 b0c2 h9g7 a0b0 i9h9 h0g2 b9c7 i0h0 a9a8",
        "顺炮直车对横车",
    ),
    ("h2e2 h7e7 b0c2 h9g7 i0i1", "顺炮横车对直车"),
    ("h2e2 b7e7", "列手炮"),
    ("h2e2 b7e7 b0c2 h9g7", "大列手炮"),
    ("h2e2 h9g7 b0c2 b7e7", "半途列炮"),
    ("h2e2 c9e7", "中炮对飞象"),
    ("h2e2 g9e7", "中炮对飞象"),
    ("h2e2 h9i7", "中炮对边马"),
    ("b2e2 b9c7 h0g2 h9g7 i0h0 i9h9 c3c4 c6c5", "左中炮对屏风马"),
    // 仙人指路系 (Immortal's Guide)
    ("c3c4", "仙人指路"),
    ("g3g4", "仙人指路"),
    ("c3c4 h7e7", "仙人指路对卒底炮"),
    ("g3g4 b7e7", "仙人指路对卒底炮"),
    (
        "c3c4 h7e7 b0c2 h9g7 h0g2 b9c7 a0b0 i9h9",
        "仙人指路对卒底炮飞正马",
    ),
    ("c3c4 c9e7", "仙人指路对飞象"),
    (
        "c3c4 c9e7 b0c2 h9g7 h2e2 b9c7 a0b0 i9h9",
        "仙人指路转中炮对飞象",
    ),
    ("c3c4 c6c5", "仙人指路对挺卒"),
    ("c3c4 h9g7", "仙人指路对起马"),
    // 飞相局系 (Elephant Opening)
    ("c0e2", "飞相局"),
    ("g0e2", "飞相局"),
    ("c0e2 h7e7", "飞相局对左中炮"),
    ("g0e2 b7e7", "飞相局对右中炮"),
    (
        "c0e2 h7e7 b0c2 h9g7 g0i2 b9c7 i0h0 i9h9",
        "飞相局对中炮屏风马",
    ),
    ("c0e2 b7f7", "飞相局对过宫炮"),
    ("c0e2 c6c5", "飞相局对挺卒"),
    ("c0e2 h9g7", "飞相局对起马"),
    // 过宫炮 / 士角炮 / 金钩炮 / 起马局
    ("h2d2", "过宫炮"),
    ("b2f2", "过宫炮"),
    (
        "h2d2 h9g7 b0c2 i9h9 a0b0 b9c7 h0g2 c6c5",
        "过宫炮对起马进7卒",
    ),
    ("h2f2", "士角炮"),
    ("b2d2", "士角炮"),
    ("h2c2", "金钩炮"),
    ("b2g2", "金钩炮"),
    ("b0c2", "起马局"),
    ("h0g2", "起马局"),
    ("b0c2 c6c5", "起马局对挺卒"),
    ("b0c2 c6c5 g0e2 h9g7 h2f2 b9c7 i0h0 i9h9", "起马局转屏风马"),
    ("b0a2", "边马局"),
    ("h0i2", "边马局"),
    ("a0a1", "起横车局"),
    ("i0i1", "起横车局"),
    ("d0e1", "上仕局"),
    ("f0e1", "上仕局"),
];

static OPENING_MAP: LazyLock<HashMap<u64, &'static str>> = LazyLock::new(|| {
    let mut map = HashMap::with_capacity(NAMED_OPENINGS.len() * 2);
    for &(line, name) in NAMED_OPENINGS {
        let mut pos = Position::startpos();
        let mut ok = true;
        for tok in line.split_whitespace() {
            if pos.apply_uci_move(tok).is_err() {
                ok = false;
                break;
            }
        }
        if ok {
            map.insert(pos.hash, name);
        }
    }
    map
});

/// Looks up the Chinese Xiangqi opening name for `pos` if it matches a known named opening position.
pub fn identify_opening(pos: &Position) -> Option<&'static str> {
    OPENING_MAP.get(&pos.hash).copied()
}

/// Replays `moves` from `start` and returns `(last_matched_ply, opening_name_zh)` for the deepest
/// named opening encountered along the game line.
pub fn identify_opening_from_moves(
    start: &Position,
    moves: &[Move],
) -> Option<(usize, &'static str)> {
    let mut pos = start.clone();
    let mut best: Option<(usize, &'static str)> = identify_opening(&pos).map(|n| (0, n));
    for (idx, &mv) in moves.iter().enumerate() {
        if pos.try_make_move(mv).is_none() {
            break;
        }
        if let Some(name) = identify_opening(&pos) {
            best = Some((idx + 1, name));
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identifies_major_classical_xiangqi_openings() {
        let mut pos = Position::startpos();
        pos.apply_uci_move("h2e2").unwrap();
        assert_eq!(identify_opening(&pos), Some("中炮局"));
        pos.apply_uci_move("h9g7").unwrap();
        assert_eq!(identify_opening(&pos), Some("中炮对屏风马"));

        let mut p2 = Position::startpos();
        p2.apply_uci_move("c3c4").unwrap();
        assert_eq!(identify_opening(&p2), Some("仙人指路"));
        p2.apply_uci_move("h7e7").unwrap();
        assert_eq!(identify_opening(&p2), Some("仙人指路对卒底炮"));

        let mut p3 = Position::startpos();
        p3.apply_uci_move("c0e2").unwrap();
        assert_eq!(identify_opening(&p3), Some("飞相局"));
    }
}
