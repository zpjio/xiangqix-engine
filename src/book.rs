//! Clean-room Xiangqi Opening Book (`OwnBook` / `BookFile`) with Zobrist-keyed weighted lines.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::sync::LazyLock;

use crate::movegen::{generate_legal, MoveList};
use crate::position::Position;
use crate::types::Move;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BookEntry {
    pub mv: Move,
    pub weight: u16,
}

#[derive(Clone, Debug, Default)]
pub struct OpeningBook {
    entries: HashMap<u64, Vec<BookEntry>>,
}

/// Clean-room classical Xiangqi opening repertoire (UCI coordinates from `START_FEN`):
/// - 中炮对屏风马 (Central Cannon vs Screen Horses)
/// - 五七炮 / 五八炮对屏风马 (5th & 7th/8th File Cannons vs Screen Horses)
/// - 中炮进三兵 / 进七兵 (Central Cannon with 3rd/7th Pawn Advance)
/// - 顺炮直车对横车 (Same-Direction Cannons)
/// - 中炮对反宫马 (Central Cannon vs Sandwich Horses)
/// - 仙人指路对卒底炮 / 飞象 (Immortal's Guide)
/// - 飞相局对左中炮 / 过宫炮 (Elephant Opening)
/// - 过宫炮对起马 (Palace Cannon)
/// - 起马局转屏风马 (Knight Opening)
const BUILTIN_LINES: &[(&str, u16)] = &[
    ("h2e2 h9g7 b0c2 i9h9 a0b0 b9c7 c3c4 a9b9", 40),
    ("h2e2 h9g7 b0c2 i9h9 a0b0 b9c7 g3g4 c6c5", 35),
    ("h2e2 h9g7 b0c2 i9h9 a0b0 b9c7 b2c2 a9b9", 30),
    ("h2e2 h9g7 b0c2 i9h9 a0b0 b9c7 h0g2 c6c5 b2d2 a9b9", 28),
    ("h2e2 b9c7 b0c2 c9e7 a0b0 h9g7 c3c4 h7f7", 25),
    ("h2e2 h7e7 b0c2 h9g7 a0b0 i9h9 h0g2 b9c7 i0h0 a9a8", 25),
    ("c3c4 h7e7 b0c2 h9g7 h0g2 b9c7 a0b0 i9h9", 30),
    ("c3c4 c9e7 b0c2 h9g7 h2e2 b9c7 a0b0 i9h9", 25),
    ("c0e2 h7e7 b0c2 h9g7 g0i2 b9c7 i0h0 i9h9", 22),
    ("h2d2 h9g7 b0c2 i9h9 a0b0 b9c7 h0g2 c6c5", 22),
    ("b0c2 c6c5 g0e2 h9g7 h2f2 b9c7 i0h0 i9h9", 20),
    ("b2e2 b9c7 h0g2 h9g7 i0h0 i9h9 c3c4 c6c5", 30),
];

pub static DEFAULT_BOOK: LazyLock<OpeningBook> = LazyLock::new(OpeningBook::init_builtin);

impl OpeningBook {
    pub fn new() -> Self {
        Self {
            entries: HashMap::new(),
        }
    }

    pub fn init_builtin() -> Self {
        let mut book = Self::new();
        for &(line, weight) in BUILTIN_LINES {
            let _ = book.insert_line_from_startpos(line, weight);
        }
        book
    }

    pub fn len_positions(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn insert_entry(&mut self, hash: u64, mv: Move, weight: u16) {
        let slot = self.entries.entry(hash).or_default();
        if let Some(existing) = slot.iter_mut().find(|e| e.mv.same_coords(mv)) {
            existing.weight = existing.weight.saturating_add(weight).max(1);
        } else {
            slot.push(BookEntry {
                mv,
                weight: weight.max(1),
            });
            slot.sort_by_key(|a| std::cmp::Reverse(a.weight));
        }
    }

    /// Replays a whitespace-separated UCI move sequence from `START_FEN` and inserts each step.
    pub fn insert_line_from_startpos(&mut self, line: &str, weight: u16) -> Result<usize, String> {
        let mut pos = Position::startpos();
        let mut count = 0usize;
        for tok in line.split_whitespace() {
            let hash = pos.hash;
            let mv = pos.apply_uci_move(tok)?;
            self.insert_entry(hash, mv, weight);
            count += 1;
        }
        Ok(count)
    }

    /// Loads an opening book file. Supports two line formats:
    /// 1. `<fen> | <uci_move> [weight]`
    /// 2. `<uci_move_1> <uci_move_2> ... [| weight]` (replayed from `START_FEN`)
    pub fn load_from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let file = File::open(path.as_ref())
            .map_err(|e| format!("failed to open book '{}': {e}", path.as_ref().display()))?;
        let reader = BufReader::new(file);
        let mut book = Self::new();

        for (line_idx, line_res) in reader.lines().enumerate() {
            let line =
                line_res.map_err(|e| format!("book read error at line {}: {e}", line_idx + 1))?;
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            if trimmed.contains('/') {
                let Some((fen_part, rest)) = trimmed.split_once('|') else {
                    continue;
                };
                let mut pos = Position::from_fen(fen_part.trim())?;
                let mut toks = rest.split_whitespace();
                let Some(mv_str) = toks.next() else {
                    continue;
                };
                let weight = toks
                    .next()
                    .and_then(|w| w.parse::<u16>().ok())
                    .unwrap_or(10);
                let hash = pos.hash;
                let mv = pos.apply_uci_move(mv_str)?;
                book.insert_entry(hash, mv, weight);
            } else {
                let (moves_part, weight) = match trimmed.split_once('|') {
                    Some((m, w)) => (m.trim(), w.trim().parse::<u16>().unwrap_or(10)),
                    None => (trimmed, 10),
                };
                let _ = book.insert_line_from_startpos(moves_part, weight);
            }
        }
        Ok(book)
    }

    /// Probes the opening book for `pos`, returning a verified legal move.
    /// If `variety_seed == 0`, always picks the highest-weight book move;
    /// otherwise selects proportionally to entry weights.
    pub fn probe(&self, pos: &Position, variety_seed: u64) -> Option<Move> {
        let candidates = self.entries.get(&pos.hash)?;
        if candidates.is_empty() {
            return None;
        }
        let mut work = pos.clone();
        let mut legal = MoveList::new();
        generate_legal(&mut work, &mut legal);

        let mut valid: Vec<BookEntry> = Vec::with_capacity(candidates.len());
        let mut total_weight = 0u64;
        for entry in candidates {
            if let Some(&legal_mv) = legal.as_slice().iter().find(|m| m.same_coords(entry.mv)) {
                let w = (entry.weight as u64).max(1);
                total_weight += w;
                valid.push(BookEntry {
                    mv: legal_mv,
                    weight: entry.weight,
                });
            }
        }
        if valid.is_empty() {
            return None;
        }
        if variety_seed == 0 || valid.len() == 1 {
            return Some(valid[0].mv);
        }

        // SplitMix64 hash of `(pos.hash ^ variety_seed)` for weighted selection
        let mut z = (pos.hash ^ variety_seed).wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let pick = (z ^ (z >> 31)) % total_weight.max(1);

        let mut acc = 0u64;
        for entry in &valid {
            acc += (entry.weight as u64).max(1);
            if pick < acc {
                return Some(entry.mv);
            }
        }
        Some(valid[0].mv)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_book_has_valid_opening_moves() {
        let book = &*DEFAULT_BOOK;
        assert!(book.len_positions() >= 30);

        let mut pos = Position::startpos();
        let mv1 = book.probe(&pos, 0).expect("startpos book move");
        assert_eq!(mv1.to_uci(), "h2e2");

        pos.make_move(mv1);
        let mv2 = book.probe(&pos, 0).expect("black reply book move");
        assert_eq!(mv2.to_uci(), "h9g7");
    }
}
