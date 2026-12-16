//! Clean-room Xiangqi Opening Book (`OwnBook` / `BookFile`) supporting both
//! human-readable text repertoires and zero-copy `.xqbook` v1 binary files.
//!
//! `.xqbook` v1 binary layout (little-endian):
//! - Header (32 bytes):
//!   - `0..8`:   magic `b"XQBOOK01"`
//!   - `8..12`:  version `u32` (`1`)
//!   - `12..16`: flags `u32` (`0`)
//!   - `16..24`: record_count `u64`
//!   - `24..32`: fnv1a64 checksum over all record bytes
//! - Records (`record_count * 16` bytes, sorted by `(zobrist_hash ASC, weight DESC)`):
//!   - `0..8`:   zobrist_hash `u64`
//!   - `8..10`:  packed_move `u16` (`from_sq | (to_sq << 7)`)
//!   - `10..12`: weight `u16` (`>= 1`)
//!   - `12..14`: win_permille `u16` (`0..=1000`, `0xFFFF` = unknown)
//!   - `14..16`: move_flags `u16`

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::sync::{Arc, LazyLock};

use crate::movegen::{generate_legal, MoveList};
use crate::position::Position;
use crate::types::Move;

pub const XQBOOK_MAGIC: &[u8; 8] = b"XQBOOK01";
pub const XQBOOK_VERSION: u32 = 1;
pub const XQBOOK_HEADER_LEN: usize = 32;
pub const XQBOOK_RECORD_LEN: usize = 16;
pub const WIN_PERMILLE_UNKNOWN: u16 = 0xFFFF;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BookEntry {
    pub mv: Move,
    pub weight: u16,
    pub win_permille: u16,
    pub flags: u16,
}

#[derive(Clone, Debug)]
enum BookStorage {
    Memory(HashMap<u64, Vec<BookEntry>>),
    Binary {
        data: Arc<[u8]>,
        record_count: usize,
    },
}

impl Default for BookStorage {
    fn default() -> Self {
        Self::Memory(HashMap::new())
    }
}

#[derive(Clone, Debug, Default)]
pub struct OpeningBook {
    storage: BookStorage,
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

#[inline]
fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[inline]
fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

#[inline]
fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes(buf[off..off + 2].try_into().unwrap())
}

#[inline]
fn record_hash(data: &[u8], idx: usize) -> u64 {
    let off = XQBOOK_HEADER_LEN + idx * XQBOOK_RECORD_LEN;
    read_u64_le(data, off)
}

#[inline]
fn record_entry(data: &[u8], idx: usize) -> BookEntry {
    let off = XQBOOK_HEADER_LEN + idx * XQBOOK_RECORD_LEN;
    let packed_mv = read_u16_le(data, off + 8) & 0x3FFF;
    let weight = read_u16_le(data, off + 10).max(1);
    let win_permille = read_u16_le(data, off + 12);
    let flags = read_u16_le(data, off + 14);
    BookEntry {
        mv: Move(packed_mv),
        weight,
        win_permille,
        flags,
    }
}

impl OpeningBook {
    pub fn new() -> Self {
        Self {
            storage: BookStorage::Memory(HashMap::new()),
        }
    }

    pub fn init_builtin() -> Self {
        let mut book = Self::new();
        for &(line, weight) in BUILTIN_LINES {
            let _ = book.insert_line_from_startpos(line, weight);
        }
        book
    }

    /// Loads a zero-copy `.xqbook` v1 binary buffer with header & FNV-1a checksum validation.
    pub fn from_binary_bytes(data: Arc<[u8]>) -> Result<Self, String> {
        if data.len() < XQBOOK_HEADER_LEN {
            return Err("xqbook truncated header".into());
        }
        if &data[0..8] != XQBOOK_MAGIC {
            return Err("invalid xqbook magic".into());
        }
        let version = read_u32_le(&data, 8);
        if version != XQBOOK_VERSION {
            return Err(format!("unsupported xqbook version {version}"));
        }
        let record_count_u64 = read_u64_le(&data, 16);
        let record_count = usize::try_from(record_count_u64)
            .map_err(|_| "xqbook record_count overflows usize".to_string())?;
        let expected_len = XQBOOK_HEADER_LEN
            .checked_add(
                record_count
                    .checked_mul(XQBOOK_RECORD_LEN)
                    .ok_or_else(|| "xqbook size overflow".to_string())?,
            )
            .ok_or_else(|| "xqbook size overflow".to_string())?;
        if data.len() != expected_len {
            return Err(format!(
                "xqbook length mismatch: got {} bytes, expected {expected_len}",
                data.len()
            ));
        }
        let expected_sum = read_u64_le(&data, 24);
        let actual_sum = fnv1a64(&data[XQBOOK_HEADER_LEN..]);
        if actual_sum != expected_sum {
            return Err(format!(
                "xqbook checksum mismatch: expected {expected_sum:#018x}, got {actual_sum:#018x}"
            ));
        }
        Ok(Self {
            storage: BookStorage::Binary { data, record_count },
        })
    }

    /// Serializes this book into canonical sorted `.xqbook` v1 binary bytes.
    pub fn to_binary_bytes(&self) -> Vec<u8> {
        let mut records: Vec<(u64, BookEntry)> = Vec::new();
        match &self.storage {
            BookStorage::Memory(map) => {
                for (&hash, entries) in map {
                    for &e in entries {
                        records.push((hash, e));
                    }
                }
            }
            BookStorage::Binary { data, record_count } => {
                return data[..XQBOOK_HEADER_LEN + record_count * XQBOOK_RECORD_LEN].to_vec();
            }
        }

        records.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| b.1.weight.cmp(&a.1.weight))
                .then_with(|| a.1.mv.0.cmp(&b.1.mv.0))
        });

        let body_len = records.len() * XQBOOK_RECORD_LEN;
        let mut out = Vec::with_capacity(XQBOOK_HEADER_LEN + body_len);
        out.extend_from_slice(XQBOOK_MAGIC);
        out.extend_from_slice(&XQBOOK_VERSION.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // flags
        out.extend_from_slice(&(records.len() as u64).to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes()); // checksum placeholder

        for (hash, e) in records {
            out.extend_from_slice(&hash.to_le_bytes());
            out.extend_from_slice(&(e.mv.0 & 0x3FFF).to_le_bytes());
            out.extend_from_slice(&e.weight.max(1).to_le_bytes());
            out.extend_from_slice(&e.win_permille.to_le_bytes());
            out.extend_from_slice(&e.flags.to_le_bytes());
        }

        let checksum = fnv1a64(&out[XQBOOK_HEADER_LEN..]);
        out[24..32].copy_from_slice(&checksum.to_le_bytes());
        out
    }

    /// Writes this opening book as a `.xqbook` v1 binary file.
    pub fn save_binary<P: AsRef<Path>>(&self, path: P) -> Result<(), String> {
        let bytes = self.to_binary_bytes();
        let mut file = File::create(path.as_ref())
            .map_err(|e| format!("failed to create xqbook '{}': {e}", path.as_ref().display()))?;
        file.write_all(&bytes)
            .map_err(|e| format!("failed to write xqbook '{}': {e}", path.as_ref().display()))
    }

    pub fn len_positions(&self) -> usize {
        match &self.storage {
            BookStorage::Memory(m) => m.len(),
            BookStorage::Binary { data, record_count } => {
                let mut unique = 0usize;
                let mut prev: Option<u64> = None;
                for i in 0..*record_count {
                    let h = record_hash(data, i);
                    if prev != Some(h) {
                        unique += 1;
                        prev = Some(h);
                    }
                }
                unique
            }
        }
    }

    pub fn len_entries(&self) -> usize {
        match &self.storage {
            BookStorage::Memory(m) => m.values().map(Vec::len).sum(),
            BookStorage::Binary { record_count, .. } => *record_count,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len_entries() == 0
    }

    pub fn is_binary(&self) -> bool {
        matches!(self.storage, BookStorage::Binary { .. })
    }

    fn ensure_mutable_map(&mut self) -> &mut HashMap<u64, Vec<BookEntry>> {
        if let BookStorage::Binary { data, record_count } = &self.storage {
            let mut map: HashMap<u64, Vec<BookEntry>> = HashMap::new();
            for i in 0..*record_count {
                let h = record_hash(data, i);
                let e = record_entry(data, i);
                map.entry(h).or_default().push(e);
            }
            self.storage = BookStorage::Memory(map);
        }
        match &mut self.storage {
            BookStorage::Memory(m) => m,
            BookStorage::Binary { .. } => unreachable!(),
        }
    }

    pub fn insert_entry(&mut self, hash: u64, mv: Move, weight: u16) {
        let map = self.ensure_mutable_map();
        let slot = map.entry(hash).or_default();
        if let Some(existing) = slot.iter_mut().find(|e| e.mv.same_coords(mv)) {
            existing.weight = existing.weight.saturating_add(weight).max(1);
        } else {
            slot.push(BookEntry {
                mv,
                weight: weight.max(1),
                win_permille: WIN_PERMILLE_UNKNOWN,
                flags: 0,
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

    /// Loads a `.xqbook` v1 binary opening book directly from an encrypted `.xqpack` container.
    pub fn from_xqpack_bytes(pack_bytes: &[u8], key: &[u8; 32]) -> Result<Self, String> {
        let (hdr, plain) = crate::pack::unpack_asset(pack_bytes, key)?;
        if hdr.asset_kind != crate::pack::PackAssetKind::Book {
            return Err(format!(
                "xqpack asset kind mismatch: expected book, got {}",
                hdr.asset_kind.name()
            ));
        }
        Self::from_binary_bytes(Arc::from(plain.as_slice()))
    }

    /// Loads an opening book file. Automatically detects `.xqbook` v1 binary files by magic
    /// header; otherwise parses text format:
    /// 1. `<fen> | <uci_move> [weight]`
    /// 2. `<uci_move_1> <uci_move_2> ... [| weight]` (replayed from `START_FEN`)
    pub fn load_from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let raw = fs::read(path.as_ref())
            .map_err(|e| format!("failed to open book '{}': {e}", path.as_ref().display()))?;
        if raw.len() >= XQBOOK_MAGIC.len() && &raw[..8] == XQBOOK_MAGIC {
            return Self::from_binary_bytes(Arc::from(raw));
        }
        Self::load_from_text_reader(BufReader::new(raw.as_slice()))
    }

    fn load_from_text_reader<R: BufRead>(reader: R) -> Result<Self, String> {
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

    /// Returns all raw entries stored for `hash` (sorted by descending weight).
    fn lookup_raw(&self, hash: u64) -> Vec<BookEntry> {
        match &self.storage {
            BookStorage::Memory(map) => map.get(&hash).cloned().unwrap_or_default(),
            BookStorage::Binary { data, record_count } => {
                if *record_count == 0 {
                    return Vec::new();
                }
                // Binary search for the first record with `record_hash >= hash`.
                let mut lo = 0usize;
                let mut hi = *record_count;
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    if record_hash(data, mid) < hash {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                let mut out = Vec::new();
                let mut idx = lo;
                while idx < *record_count && record_hash(data, idx) == hash {
                    out.push(record_entry(data, idx));
                    idx += 1;
                }
                out
            }
        }
    }

    /// Returns all verified legal book candidate entries for `pos` sorted by descending weight.
    pub fn probe_all(&self, pos: &Position) -> Vec<BookEntry> {
        let candidates = self.lookup_raw(pos.hash);
        if candidates.is_empty() {
            return Vec::new();
        }
        let mut work = pos.clone();
        let mut legal = MoveList::new();
        generate_legal(&mut work, &mut legal);

        let mut valid: Vec<BookEntry> = Vec::with_capacity(candidates.len());
        for entry in candidates {
            if let Some(&legal_mv) = legal.as_slice().iter().find(|m| m.same_coords(entry.mv)) {
                valid.push(BookEntry {
                    mv: legal_mv,
                    weight: entry.weight.max(1),
                    win_permille: entry.win_permille,
                    flags: entry.flags,
                });
            }
        }
        valid
    }

    /// Probes the opening book for `pos`, returning a verified legal move.
    /// If `variety_seed == 0`, always picks the highest-weight book move;
    /// otherwise selects proportionally to entry weights.
    pub fn probe(&self, pos: &Position, variety_seed: u64) -> Option<Move> {
        let valid = self.probe_all(pos);
        if valid.is_empty() {
            return None;
        }
        if variety_seed == 0 || valid.len() == 1 {
            return Some(valid[0].mv);
        }

        let total_weight: u64 = valid.iter().map(|e| (e.weight as u64).max(1)).sum();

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

    #[test]
    fn xqbook_binary_roundtrip_and_corruption_rejection() {
        let builtin = OpeningBook::init_builtin();
        let bytes = builtin.to_binary_bytes();
        assert!(bytes.starts_with(XQBOOK_MAGIC));

        let loaded =
            OpeningBook::from_binary_bytes(Arc::from(bytes.clone())).expect("valid xqbook");
        assert!(loaded.is_binary());
        assert_eq!(loaded.len_positions(), builtin.len_positions());
        assert_eq!(loaded.len_entries(), builtin.len_entries());

        let pos = Position::startpos();
        assert_eq!(loaded.probe(&pos, 0), builtin.probe(&pos, 0));
        assert_eq!(loaded.probe_all(&pos).len(), builtin.probe_all(&pos).len());

        // Corrupted checksum must be rejected
        let mut corrupted = bytes.clone();
        let last = corrupted.len() - 1;
        corrupted[last] ^= 0xFF;
        assert!(OpeningBook::from_binary_bytes(Arc::from(corrupted)).is_err());

        // Truncated payload must be rejected
        assert!(OpeningBook::from_binary_bytes(Arc::from(&bytes[..20])).is_err());
    }

    #[test]
    fn xqbook_from_xqpack_roundtrip_and_kind_guard() {
        let builtin = OpeningBook::init_builtin();
        let raw = builtin.to_binary_bytes();
        let key = crate::pack::derive_dev_key();
        let packed_book =
            crate::pack::pack_asset(crate::pack::PackAssetKind::Book, 0, &key, &[3u8; 12], &raw);
        let loaded = OpeningBook::from_xqpack_bytes(&packed_book, &key).unwrap();
        assert_eq!(loaded.len_entries(), builtin.len_entries());

        let packed_wrong_kind =
            crate::pack::pack_asset(crate::pack::PackAssetKind::Nnue, 0, &key, &[4u8; 12], &raw);
        assert!(OpeningBook::from_xqpack_bytes(&packed_wrong_kind, &key).is_err());
    }
}
