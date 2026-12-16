//! Clean-room zero-dependency Xiangqi Endgame Tablebase (`.xqtb` v1) probe & builder.
//!
//! Binary layout (little-endian):
//! - Header (32 bytes):
//!   - `0..8`:   magic `b"XQTB0001"`
//!   - `8..12`:  version `u32` (`1`)
//!   - `12..16`: flags `u32` (bit 0 = has DTC & bestmove)
//!   - `16..24`: record_count `u64`
//!   - `24..32`: fnv1a64 checksum over all record bytes
//! - Records (`record_count * 12` bytes, sorted by `zobrist_hash ASC`):
//!   - `0..8`:   zobrist_hash `u64`
//!   - `8`:      wdl `u8` (`0=Loss, 1=Draw, 2=Win`)
//!   - `9`:      dtc `u8` (distance to conversion/mate in plies; `255` = unknown)
//!   - `10..12`: bestmove_packed `u16` (`0` = none, otherwise `from | (to << 7)`)

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

use crate::movegen::{generate_legal, MoveList};
use crate::position::Position;
use crate::types::{Move, MATE_THRESHOLD};

pub const XQTB_MAGIC: &[u8; 8] = b"XQTB0001";
pub const XQTB_VERSION: u32 = 1;
pub const XQTB_HEADER_LEN: usize = 32;
pub const XQTB_RECORD_LEN: usize = 12;

/// Multi-shard `.xqtb` bundle container (`XQTBB001`) for single-`.xqpack` distribution.
pub const XQTB_BUNDLE_MAGIC: &[u8; 8] = b"XQTBB001";
pub const XQTB_BUNDLE_VERSION: u32 = 1;
pub const XQTB_BUNDLE_HEADER_LEN: usize = 16;

/// Decisive tablebase score placed cleanly below forced mate (`MATE_THRESHOLD`).
pub const TB_WIN_SCORE: i32 = MATE_THRESHOLD - 1_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TbWdl {
    Loss = 0,
    Draw = 1,
    Win = 2,
}

impl TbWdl {
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Loss),
            1 => Some(Self::Draw),
            2 => Some(Self::Win),
            _ => None,
        }
    }

    /// Converts WDL into a search score adjusted by `ply` to prefer faster wins / slower losses.
    #[inline]
    pub const fn to_score(self, ply: usize) -> i32 {
        match self {
            Self::Win => TB_WIN_SCORE - (ply as i32),
            Self::Draw => 0,
            Self::Loss => -TB_WIN_SCORE + (ply as i32),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TbProbeResult {
    pub wdl: TbWdl,
    pub dtc: Option<u8>,
    pub bestmove: Option<Move>,
}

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

/// Zero-copy read-only `.xqtb` shard backed by `Arc<[u8]>`.
#[derive(Clone, Debug)]
struct TbShard {
    data: Arc<[u8]>,
    record_count: usize,
}

impl TbShard {
    fn from_bytes(data: Arc<[u8]>) -> Result<Self, String> {
        if data.len() < XQTB_HEADER_LEN {
            return Err("xqtb truncated header".into());
        }
        if &data[0..8] != XQTB_MAGIC {
            return Err("invalid xqtb magic".into());
        }
        let ver = read_u32_le(&data, 8);
        if ver != XQTB_VERSION {
            return Err(format!("unsupported xqtb version {ver}"));
        }
        let count_u64 = read_u64_le(&data, 16);
        let record_count =
            usize::try_from(count_u64).map_err(|_| "xqtb record_count overflow".to_string())?;
        let expected_len = XQTB_HEADER_LEN
            .checked_add(
                record_count
                    .checked_mul(XQTB_RECORD_LEN)
                    .ok_or_else(|| "xqtb size overflow".to_string())?,
            )
            .ok_or_else(|| "xqtb size overflow".to_string())?;
        if data.len() != expected_len {
            return Err(format!(
                "xqtb length mismatch: got {}, expected {expected_len}",
                data.len()
            ));
        }
        let expected_sum = read_u64_le(&data, 24);
        let actual_sum = fnv1a64(&data[XQTB_HEADER_LEN..]);
        if actual_sum != expected_sum {
            return Err(format!(
                "xqtb checksum mismatch: expected {expected_sum:#018x}, got {actual_sum:#018x}"
            ));
        }
        Ok(Self { data, record_count })
    }

    #[inline]
    fn hash_at(&self, idx: usize) -> u64 {
        read_u64_le(&self.data, XQTB_HEADER_LEN + idx * XQTB_RECORD_LEN)
    }

    fn probe_hash(&self, hash: u64) -> Option<TbProbeResult> {
        if self.record_count == 0 {
            return None;
        }
        let mut lo = 0usize;
        let mut hi = self.record_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let h = self.hash_at(mid);
            if h < hash {
                lo = mid + 1;
            } else if h > hash {
                hi = mid;
            } else {
                let off = XQTB_HEADER_LEN + mid * XQTB_RECORD_LEN;
                let wdl = TbWdl::from_u8(self.data[off + 8])?;
                let dtc_raw = self.data[off + 9];
                let dtc = (dtc_raw != 255).then_some(dtc_raw);
                let mv_raw = read_u16_le(&self.data, off + 10) & 0x3FFF;
                let bestmove = (mv_raw != 0).then_some(Move(mv_raw));
                return Some(TbProbeResult { wdl, dtc, bestmove });
            }
        }
        None
    }
}

/// Multi-shard Xiangqi Endgame Tablebase container.
#[derive(Clone, Debug, Default)]
pub struct Tablebase {
    shards: Vec<TbShard>,
}

impl Tablebase {
    pub fn new() -> Self {
        Self { shards: Vec::new() }
    }

    pub fn is_empty(&self) -> bool {
        self.shards.iter().all(|s| s.record_count == 0)
    }

    pub fn len_entries(&self) -> usize {
        self.shards.iter().map(|s| s.record_count).sum()
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    pub fn merge(&mut self, other: Tablebase) {
        self.shards.extend(other.shards);
    }

    /// Loads either a single `.xqtb` shard or an `XQTBB001` multi-shard bundle from `data`.
    pub fn from_bytes(data: Arc<[u8]>) -> Result<Self, String> {
        if data.len() >= XQTB_BUNDLE_MAGIC.len() && &data[0..8] == XQTB_BUNDLE_MAGIC {
            if data.len() < XQTB_BUNDLE_HEADER_LEN {
                return Err("xqtb bundle truncated header".into());
            }
            let ver = read_u32_le(&data, 8);
            if ver != XQTB_BUNDLE_VERSION {
                return Err(format!("unsupported xqtb bundle version {ver}"));
            }
            let shard_count = read_u32_le(&data, 12) as usize;
            let mut cursor = XQTB_BUNDLE_HEADER_LEN;
            let mut shards = Vec::with_capacity(shard_count);
            for idx in 0..shard_count {
                if cursor + 4 > data.len() {
                    return Err(format!("xqtb bundle truncated at shard {idx} length"));
                }
                let len = read_u32_le(&data, cursor) as usize;
                cursor += 4;
                let end = cursor
                    .checked_add(len)
                    .ok_or_else(|| "xqtb bundle shard offset overflow".to_string())?;
                if end > data.len() {
                    return Err(format!("xqtb bundle truncated at shard {idx} payload"));
                }
                let shard_arc: Arc<[u8]> = Arc::from(&data[cursor..end]);
                shards.push(TbShard::from_bytes(shard_arc)?);
                cursor = end;
            }
            if cursor != data.len() {
                return Err(format!(
                    "xqtb bundle trailing bytes: parsed {cursor}, total {}",
                    data.len()
                ));
            }
            return Ok(Self { shards });
        }

        let shard = TbShard::from_bytes(data)?;
        Ok(Self {
            shards: vec![shard],
        })
    }

    /// Packs all unique `*.xqtb` shards inside `dir` into an `XQTBB001` multi-shard bundle.
    pub fn pack_bundle_from_dir<P: AsRef<Path>>(dir: P) -> Result<(Vec<u8>, usize), String> {
        let p = dir.as_ref();
        if !p.is_dir() {
            return Err(format!("tablebase dir not found: '{}'", p.display()));
        }
        let mut paths: Vec<std::path::PathBuf> = fs::read_dir(p)
            .map_err(|e| format!("failed to list tablebase dir '{}': {e}", p.display()))?
            .flatten()
            .map(|e| e.path())
            .filter(|ep| {
                ep.is_file()
                    && ep
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("xqtb"))
            })
            .collect();
        paths.sort();
        if paths.is_empty() {
            return Err(format!("no *.xqtb shards found in '{}'", p.display()));
        }

        let mut unique_shards: Vec<Vec<u8>> = Vec::new();
        let mut seen_hashes: std::collections::HashMap<u64, Vec<usize>> =
            std::collections::HashMap::new();
        let mut total_payload = 0usize;

        for ep in paths {
            let bytes = fs::read(&ep)
                .map_err(|e| format!("failed to read shard '{}': {e}", ep.display()))?;
            let _ = TbShard::from_bytes(Arc::from(bytes.as_slice()))?;
            let h = fnv1a64(&bytes);
            let is_dup = seen_hashes
                .get(&h)
                .is_some_and(|idxs| idxs.iter().any(|&i| unique_shards[i] == bytes));
            if is_dup {
                continue;
            }
            let idx = unique_shards.len();
            total_payload = total_payload
                .checked_add(4 + bytes.len())
                .ok_or_else(|| "xqtb bundle size overflow".to_string())?;
            unique_shards.push(bytes);
            seen_hashes.entry(h).or_default().push(idx);
        }

        let count_u32 = u32::try_from(unique_shards.len())
            .map_err(|_| "xqtb bundle shard count overflow".to_string())?;
        let mut out = Vec::with_capacity(XQTB_BUNDLE_HEADER_LEN + total_payload);
        out.extend_from_slice(XQTB_BUNDLE_MAGIC);
        out.extend_from_slice(&XQTB_BUNDLE_VERSION.to_le_bytes());
        out.extend_from_slice(&count_u32.to_le_bytes());
        for shard in &unique_shards {
            let len_u32 = u32::try_from(shard.len())
                .map_err(|_| "xqtb shard length exceeds u32".to_string())?;
            out.extend_from_slice(&len_u32.to_le_bytes());
            out.extend_from_slice(shard);
        }
        Ok((out, unique_shards.len()))
    }

    pub fn add_bytes(&mut self, data: Arc<[u8]>) -> Result<(), String> {
        self.shards.push(TbShard::from_bytes(data)?);
        Ok(())
    }

    /// Loads either a single `.xqtb` file or every `*.xqtb` shard inside a directory.
    pub fn load_path<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let p = path.as_ref();
        if p.is_file() {
            let bytes = fs::read(p)
                .map_err(|e| format!("failed to read tablebase '{}': {e}", p.display()))?;
            return Self::from_bytes(Arc::from(bytes));
        }
        if !p.is_dir() {
            return Err(format!("tablebase path not found: '{}'", p.display()));
        }
        let mut tb = Self::new();
        let entries = fs::read_dir(p)
            .map_err(|e| format!("failed to list tablebase dir '{}': {e}", p.display()))?;
        for entry in entries.flatten() {
            let ep = entry.path();
            if ep
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("xqtb"))
            {
                let bytes =
                    fs::read(&ep).map_err(|e| format!("failed to read '{}': {e}", ep.display()))?;
                tb.add_bytes(Arc::from(bytes))?;
            }
        }
        Ok(tb)
    }

    /// Probes all loaded shards for `pos.hash`, verifying any stored `bestmove` is legal.
    pub fn probe(&self, pos: &Position) -> Option<TbProbeResult> {
        for shard in &self.shards {
            if let Some(mut res) = shard.probe_hash(pos.hash) {
                if let Some(bm) = res.bestmove {
                    let mut work = pos.clone();
                    let mut legal = MoveList::new();
                    generate_legal(&mut work, &mut legal);
                    res.bestmove = legal.as_slice().iter().copied().find(|m| m.same_coords(bm));
                }
                return Some(res);
            }
        }
        None
    }

    /// Encodes a map of `zobrist_hash -> (wdl, dtc, bestmove)` into canonical `.xqtb` v1 bytes.
    pub fn encode_entries(entries: &BTreeMap<u64, (TbWdl, Option<u8>, Option<Move>)>) -> Vec<u8> {
        let mut out = Vec::with_capacity(XQTB_HEADER_LEN + entries.len() * XQTB_RECORD_LEN);
        out.extend_from_slice(XQTB_MAGIC);
        out.extend_from_slice(&XQTB_VERSION.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes()); // flags: bit0 = has dtc/bestmove
        out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes()); // checksum placeholder

        for (&hash, &(wdl, dtc, bestmove)) in entries {
            out.extend_from_slice(&hash.to_le_bytes());
            out.push(wdl as u8);
            out.push(dtc.unwrap_or(255));
            let mv_raw = bestmove.map_or(0, |m| m.raw_without_flags());
            out.extend_from_slice(&mv_raw.to_le_bytes());
        }

        let checksum = fnv1a64(&out[XQTB_HEADER_LEN..]);
        out[24..32].copy_from_slice(&checksum.to_le_bytes());
        out
    }

    pub fn save_entries<P: AsRef<Path>>(
        path: P,
        entries: &BTreeMap<u64, (TbWdl, Option<u8>, Option<Move>)>,
    ) -> Result<(), String> {
        let bytes = Self::encode_entries(entries);
        let mut f = File::create(path.as_ref())
            .map_err(|e| format!("failed to create xqtb '{}': {e}", path.as_ref().display()))?;
        f.write_all(&bytes)
            .map_err(|e| format!("failed to write xqtb '{}': {e}", path.as_ref().display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xqtb_roundtrip_probe_and_corruption_rejection() {
        let pos = Position::from_fen("3ak4/9/9/9/9/9/9/9/9/3K4R w - - 0 1").unwrap();
        let win_mv = Move::from_uci("i0i9").unwrap();
        let mut map = BTreeMap::new();
        map.insert(pos.hash, (TbWdl::Win, Some(1), Some(win_mv)));

        let bytes = Tablebase::encode_entries(&map);
        let tb = Tablebase::from_bytes(Arc::from(bytes.clone())).expect("valid xqtb");
        assert_eq!(tb.len_entries(), 1);

        let hit = tb.probe(&pos).expect("expected TB hit");
        assert_eq!(hit.wdl, TbWdl::Win);
        assert_eq!(hit.dtc, Some(1));
        assert_eq!(hit.bestmove.unwrap().to_uci(), "i0i9");
        assert_eq!(hit.wdl.to_score(0), TB_WIN_SCORE);

        // Corrupted checksum must be rejected
        let mut corrupted = bytes.clone();
        let last = corrupted.len() - 1;
        corrupted[last] ^= 0xFF;
        assert!(Tablebase::from_bytes(Arc::from(corrupted)).is_err());
    }

    #[test]
    fn xqtb_bundle_pack_unpack_and_xqpack_roundtrip() {
        let pos1 = Position::from_fen("3ak4/9/9/9/9/9/9/9/9/3K4R w - - 0 1").unwrap();
        let mut m1 = BTreeMap::new();
        m1.insert(
            pos1.hash,
            (TbWdl::Win, Some(1), Some(Move::from_uci("i0i9").unwrap())),
        );
        let b1 = Tablebase::encode_entries(&m1);

        let pos2 = Position::from_fen("4k4/9/9/9/9/9/9/9/9/3K4R w - - 0 1").unwrap();
        let mut m2 = BTreeMap::new();
        m2.insert(pos2.hash, (TbWdl::Win, Some(2), None));
        let b2 = Tablebase::encode_entries(&m2);

        let dir = std::env::temp_dir().join(format!(
            "xqtb_bundle_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("a.xqtb"), &b1).unwrap();
        fs::write(dir.join("b.xqtb"), &b2).unwrap();
        fs::write(dir.join("dup.xqtb"), &b1).unwrap();

        let (bundle_bytes, count) = Tablebase::pack_bundle_from_dir(&dir).unwrap();
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(count, 2);

        let key = crate::pack::derive_dev_key();
        let packed = crate::pack::pack_asset(
            crate::pack::PackAssetKind::Tablebase,
            0,
            &key,
            &[9u8; 12],
            &bundle_bytes,
        );
        let (hdr, plain) = crate::pack::unpack_asset(&packed, &key).unwrap();
        assert_eq!(hdr.asset_kind, crate::pack::PackAssetKind::Tablebase);

        let tb = Tablebase::from_bytes(Arc::from(plain.as_slice())).unwrap();
        assert_eq!(tb.shard_count(), 2);
        assert_eq!(tb.len_entries(), 2);
        assert_eq!(tb.probe(&pos1).unwrap().wdl, TbWdl::Win);
        assert_eq!(tb.probe(&pos2).unwrap().dtc, Some(2));
    }
}
