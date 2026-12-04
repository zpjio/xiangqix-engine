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
    ("h2e2 h9g7 b0c2 i9h9", "中炮直车对屏风马"),
    ("h2e2 h9g7 b0c2 i9h9 a0b0 b9c7", "中炮直车对屏风马双马"),
    ("h2e2 h9g7 b0c2 i9h9 a0b0 b9c7 c3c4", "中炮进三兵对屏风马"),
    (
        "h2e2 h9g7 b0c2 i9h9 a0b0 b9c7 c3c4 a9b9",
        "中炮进三兵对屏风马双直车",
    ),
    (
        "h2e2 h9g7 h0g2 i9h9 b2c2 b9c7 c3c4 a9b9",
        "中炮进三兵五七炮对屏风马",
    ),
    (
        "h2e2 h9g7 b0c2 i9h9 a0b0 b9c7 c3c4 g6g5",
        "中炮进三兵对屏风马互进三兵",
    ),
    (
        "h2e2 h9g7 b0c2 i9h9 a0b0 b9c7 c3c4 c6c5",
        "中炮进三兵对屏风马挺7卒",
    ),
    ("h2e2 h9g7 b0c2 i9h9 a0b0 b9c7 g3g4", "中炮进七兵对屏风马"),
    (
        "h2e2 h9g7 b0c2 i9h9 a0b0 b9c7 g3g4 c6c5",
        "中炮进七兵对屏风马挺7卒",
    ),
    (
        "h2e2 h9g7 h0g2 i9h9 i0h0 b9c7 g3g4 c6c5 h0h6",
        "中炮过河车对屏风马",
    ),
    (
        "h2e2 h9g7 h0g2 i9h9 i0h0 b9c7 g3g4 c6c5 h0h6 h7i7",
        "中炮过河车对屏风马平炮兑车",
    ),
    (
        "h2e2 h9g7 h0g2 i9h9 i0h0 b9c7 g3g4 c6c5 h0h6 c7d5",
        "中炮过河车对屏风马右马盘河",
    ),
    (
        "h2e2 h9g7 h0g2 i9h9 i0h0 b9c7 c3c4 g6g5 h0h6 g7f5",
        "中炮过河车对屏风马左马盘河",
    ),
    (
        "h2e2 h9g7 h0g2 i9h9 i0h0 b9c7 g3g4 c6c5 h0h6 b7b5",
        "中炮过河车对屏风马巡河炮",
    ),
    (
        "h2e2 h9g7 h0g2 i9h9 i0h0 b9c7 g3g4 c6c5 h0h4",
        "中炮进七兵巡河车对屏风马",
    ),
    (
        "h2e2 h9g7 h0g2 i9h9 i0h0 b9c7 g3g4 c6c5 h0h6 h7i7 e3e4",
        "中炮急进中兵对屏风马",
    ),
    (
        "h2e2 h9g7 b0c2 i9h9 a0b0 b9c7 g3g4 a9b9 h0g2 c6c5",
        "中炮进七兵正马对屏风马挺7卒",
    ),
    ("h2e2 h9g7 b0c2 i9h9 a0b0 b9c7 h0g2", "五八炮对屏风马"),
    (
        "h2e2 h9g7 b0c2 i9h9 a0b0 b9c7 h0g2 c6c5",
        "五八炮进七卒对屏风马",
    ),
    ("h2e2 h9g7 h0g2 i9h9 b2c2 b9c7", "五七炮对屏风马"),
    (
        "h2e2 h9g7 h0g2 i9h9 b2c2 b9c7 i0h0 c6c5 a0a1",
        "五七炮对屏风马进卒",
    ),
    (
        "h2e2 h9g7 h0g2 i9h9 b2c2 b9c7 c3c4 c6c5",
        "五七炮进三兵对屏风马",
    ),
    ("h2e2 h9g7 b0c2 i9h9 a0b0 b9c7 b2a2", "五九炮对屏风马"),
    ("h2e2 h9g7 h0g2 i9h9 b2d2 b9c7", "五六炮对屏风马"),
    (
        "h2e2 h9g7 h0g2 i9h9 b2d2 b9c7 i0h0 h7i7",
        "五六炮对屏风马平炮兑车",
    ),
    (
        "h2e2 h9g7 b0c2 i9h9 h0g2 h7i7 a0b0 b9c7",
        "中炮互进对左炮封车",
    ),
    ("h2e2 h9g7 a0a1", "中炮横车对屏风马"),
    ("h2e2 h9g7 a0a1 b9c7 a1f1", "中炮左横车对屏风马"),
    ("h2e2 h9g7 b0c2 b7d7", "中炮对反宫马"),
    ("h2e2 b9c7 b0c2 h7f7", "中炮对反宫马"),
    (
        "h2e2 b9c7 b0c2 c9e7 a0b0 h7f7 c3c4 h9g7",
        "中炮进三兵对反宫马",
    ),
    (
        "h2e2 b9c7 b0c2 h7f7 a0b0 h9g7 c3c4 c6c5",
        "中炮进三兵对反宫马挺7卒",
    ),
    (
        "h2e2 b9c7 b0c2 h7f7 a0b0 h9g7 g3g4 c6c5",
        "中炮进七兵对反宫马",
    ),
    ("h2e2 b9c7 a0a1 h7f7 h0g2 h9g7", "中炮横车对反宫马"),
    ("h2e2 h9g7 b0c2 a9a8", "中炮对单提马横车"),
    ("h2e2 b9a7", "中炮对单提马"),
    ("h2e2 h9i7", "中炮对单提马(右边马)"),
    ("h2e2 b9a7 b0c2 h9g7", "中炮对单提马正马"),
    ("h2e2 b9a7 b0c2 h9g7 a0b0 i9h9", "中炮对单提马直车"),
    ("h2e2 h7e7", "顺炮局"),
    ("b2e2 b7e7", "左顺炮局"),
    ("h2e2 h7e7 b0c2 h9g7 a0b0 i9h9", "顺炮直车对直车"),
    (
        "h2e2 h7e7 b0c2 h9g7 a0b0 i9h9 h0g2 b9c7 i0h0 a9a8",
        "顺炮直车对横车",
    ),
    (
        "h2e2 h7e7 b0c2 h9g7 a0b0 i9h9 c3c4 b9c7",
        "顺炮直车对缓开车",
    ),
    ("h2e2 h7e7 b0c2 h9g7 i0i1", "顺炮横车对直车"),
    ("h2e2 h7e7 i0i1 h9g7 i1d1", "顺炮横车过宫对直车"),
    ("h2e2 b7e7", "列手炮"),
    ("b2e2 h7e7", "左列手炮"),
    ("h2e2 b7e7 b0c2 h9g7", "大列手炮"),
    ("h2e2 b7e7 b0c2 h9g7 h0g2 i9h9", "大列手炮对正马直车"),
    ("h2e2 h9g7 b0c2 b7e7", "半途列炮"),
    ("h2e2 h9g7 b0c2 b7e7 a0b0 i9h9", "半途列炮直车对直车"),
    ("h2e2 c9e7", "中炮对飞象"),
    ("h2e2 g9e7", "中炮对飞象"),
    ("h2e2 c9e7 b0c2 h9g7", "中炮对飞象正马"),
    ("h2e2 c9e7 b0c2 h7i7", "中炮对左叠炮飞象"),
    ("h2e2 d9e8", "中炮对上士(龟背炮系)"),
    ("h2e2 f9e8", "中炮对上士"),
    ("h2e2 h7g7", "中炮对三步虎/卒底炮"),
    ("h2e2 b7c7", "中炮对左士角炮"),
    ("h2e2 h7f7", "中炮对右过宫炮"),
    ("h2e2 c6c5", "中炮对挺7卒"),
    ("h2e2 g6g5", "中炮对挺3卒"),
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
    ("c3c4 h7e7 c0e2 h9g7 b0c2 b9c7", "仙人指路对卒底炮飞相"),
    ("c3c4 h7e7 h2e2 h9g7", "仙人指路对卒底炮还架中炮"),
    ("c3c4 h7e7 b2c2", "仙人指路对卒底炮金钩炮"),
    ("c3c4 c9e7", "仙人指路对飞象"),
    ("g3g4 g9e7", "仙人指路对飞象"),
    (
        "c3c4 c9e7 b0c2 h9g7 h2e2 b9c7 a0b0 i9h9",
        "仙人指路转中炮对飞象",
    ),
    ("c3c4 c9e7 h2f2 h9g7", "仙人指路转过宫炮对飞象"),
    ("c3c4 c6c5", "仙人指路对挺卒(对兵局)"),
    ("g3g4 g6g5", "仙人指路对挺卒(对兵局)"),
    ("c3c4 c6c5 h0g2 h9g7", "对兵局互跳正马"),
    ("c3c4 g6g5", "仙人指路对挺另一路卒"),
    ("c3c4 h9g7", "仙人指路对起马"),
    ("c3c4 b9c7", "仙人指路对起左马"),
    ("c3c4 b7f7", "仙人指路对过宫炮"),
    ("c3c4 b7d7", "仙人指路对士角炮"),
    ("c3c4 h7c7", "仙人指路对金钩炮"),
    // 飞相局系 (Elephant Opening)
    ("c0e2", "飞相局"),
    ("g0e2", "飞相局"),
    ("c0e2 h7e7", "飞相局对左中炮"),
    ("g0e2 b7e7", "飞相局对右中炮"),
    (
        "c0e2 h7e7 b0c2 h9g7 g0i2 b9c7 h0g2 i9h9",
        "飞相局对中炮屏风马",
    ),
    ("c0e2 b7e7 b0c2 h9g7", "飞相局对顺手过宫中炮"),
    ("c0e2 b7f7", "飞相局对过宫炮"),
    ("g0e2 h7d7", "飞相局对过宫炮"),
    ("c0e2 c6c5", "飞相局对挺7卒"),
    ("c0e2 g6g5", "飞相局对挺3卒"),
    ("c0e2 h9g7", "飞相局对起正马"),
    ("c0e2 b9c7", "飞相局对起左马"),
    ("c0e2 c9e7", "飞相局对飞象"),
    ("c0e2 b7d7", "飞相局对士角炮"),
    ("c0e2 h7f7", "飞相局对左士角炮"),
    ("c0e2 b7c7", "飞相局对金钩炮"),
    // 过宫炮 / 士角炮 / 金钩炮 / 兵底炮 / 起马局 / 边马 / 仕角 / 横车
    ("h2d2", "过宫炮"),
    ("b2f2", "过宫炮"),
    (
        "h2d2 h9g7 b0c2 i9h9 a0b0 b9c7 h0g2 c6c5",
        "过宫炮对起马进7卒",
    ),
    ("h2d2 h7e7 b0c2 h9g7", "过宫炮对中炮"),
    ("h2d2 c6c5 h0g2 h9g7", "过宫炮对挺卒正马"),
    ("h2d2 c9e7", "过宫炮对飞象"),
    ("h2f2", "士角炮"),
    ("b2d2", "士角炮"),
    ("h2f2 h9g7 b0c2 c6c5", "士角炮对进7卒"),
    ("h2f2 b7e7 b0c2 h9g7", "士角炮对中炮"),
    ("h2c2", "金钩炮"),
    ("b2g2", "金钩炮"),
    ("h2c2 c6c5 b0a2 h9g7", "金钩炮对挺7卒"),
    ("h2g2", "兵底炮"),
    ("b2c2", "兵底炮"),
    ("b0c2", "起马局"),
    ("h0g2", "起马局"),
    ("b0c2 c6c5", "起马局对挺卒"),
    ("b0c2 c6c5 g0e2 h9g7 h2f2 b9c7 h0g2 i9h9", "起马局转屏风马"),
    ("b0c2 h9g7 g3g4 c6c5", "起马局进七兵对起马挺卒"),
    ("b0c2 h7e7 h2e2", "起马转顺炮"),
    ("b0a2", "边马局"),
    ("h0i2", "边马局"),
    ("a0a1", "起横车局"),
    ("i0i1", "起横车局"),
    ("d0e1", "上仕局(仕角局)"),
    ("f0e1", "上仕局(仕角局)"),
    ("d0e1 h7e7 h0g2", "上仕局对中炮"),
    ("a3a4", "进边兵局(九尾龟)"),
    ("i3i4", "进边兵局(九尾龟)"),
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
        assert!(NAMED_OPENINGS.len() >= 120);
        let mut errs = Vec::new();
        for &(line, name) in NAMED_OPENINGS {
            let mut p = Position::startpos();
            for tok in line.split_whitespace() {
                if let Err(e) = p.apply_uci_move(tok) {
                    errs.push(format!("{name} ({line}): {tok} -> {e}"));
                    break;
                }
            }
        }
        assert!(errs.is_empty(), "invalid openings:\n{}", errs.join("\n"));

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
