//! Lockless 64-byte cache-line-aligned 4-way cluster transposition table ready for Lazy SMP.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

use crate::types::{score_from_tt, score_to_tt, Move};

pub const EVAL_NONE: i16 = i16::MIN;
pub const EVAL_NONE_I32: i32 = i16::MIN as i32;
const CLUSTER_SIZE: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Bound {
    None = 0,
    Exact = 1,
    Lower = 2,
    Upper = 3,
}

impl Bound {
    #[inline]
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Bound::Exact,
            2 => Bound::Lower,
            3 => Bound::Upper,
            _ => Bound::None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TTProbe {
    pub mv: Move,
    pub score: i32,
    pub depth: u8,
    pub bound: Bound,
    pub static_eval: i16,
    pub tt_pv: bool,
}

#[repr(C)]
struct AtomicTTEntry {
    key_xor_data: AtomicU64,
    data: AtomicU64,
}

impl Default for AtomicTTEntry {
    fn default() -> Self {
        Self {
            key_xor_data: AtomicU64::new(0),
            data: AtomicU64::new(0),
        }
    }
}

#[repr(C, align(64))]
struct TTCluster {
    entries: [AtomicTTEntry; CLUSTER_SIZE],
}

impl Default for TTCluster {
    fn default() -> Self {
        Self {
            entries: std::array::from_fn(|_| AtomicTTEntry::default()),
        }
    }
}

const _: () = assert!(std::mem::size_of::<TTCluster>() == 64);

#[inline]
fn pack_data(
    mv: Move,
    score: i16,
    depth: u8,
    bound: Bound,
    gen: u8,
    tt_pv: bool,
    static_eval: i16,
) -> u64 {
    (mv.0 as u64)
        | ((score as u16 as u64) << 16)
        | ((depth as u64) << 32)
        | (((bound as u64) & 0x3) << 40)
        | (((gen as u64) & 0x1f) << 42)
        | ((u64::from(tt_pv)) << 47)
        | ((static_eval as u16 as u64) << 48)
}

#[inline]
fn unpack_mv(data: u64) -> Move {
    Move((data & 0xffff) as u16)
}

#[inline]
fn unpack_score(data: u64) -> i16 {
    ((data >> 16) & 0xffff) as u16 as i16
}

#[inline]
fn unpack_depth(data: u64) -> u8 {
    ((data >> 32) & 0xff) as u8
}

#[inline]
fn unpack_bound(data: u64) -> Bound {
    Bound::from_u8(((data >> 40) & 0x3) as u8)
}

#[inline]
fn unpack_gen(data: u64) -> u8 {
    ((data >> 42) & 0x1f) as u8
}

#[inline]
fn unpack_tt_pv(data: u64) -> bool {
    ((data >> 47) & 1) != 0
}

#[inline]
fn unpack_static_eval(data: u64) -> i16 {
    ((data >> 48) & 0xffff) as u16 as i16
}

pub struct TranspositionTable {
    clusters: Vec<TTCluster>,
    generation: AtomicU8,
}

impl TranspositionTable {
    pub fn new(hash_mb: usize) -> Self {
        let len = Self::calc_len(hash_mb);
        let mut clusters = Vec::with_capacity(len);
        clusters.resize_with(len, TTCluster::default);
        Self {
            clusters,
            generation: AtomicU8::new(0),
        }
    }

    fn calc_len(hash_mb: usize) -> usize {
        let clamped_mb = hash_mb.clamp(1, 4096);
        ((clamped_mb * 1024 * 1024) / std::mem::size_of::<TTCluster>()).max(256)
    }

    #[inline]
    fn cluster_index(&self, key: u64) -> usize {
        (((key as u128) * (self.clusters.len() as u128)) >> 64) as usize
    }

    pub fn resize(&mut self, hash_mb: usize) {
        let new_len = Self::calc_len(hash_mb);
        if new_len != self.clusters.len() {
            self.clusters = Vec::with_capacity(new_len);
            self.clusters.resize_with(new_len, TTCluster::default);
            self.generation.store(0, Ordering::Relaxed);
        } else {
            self.clear();
        }
    }

    pub fn clear(&self) {
        for cluster in &self.clusters {
            for entry in &cluster.entries {
                entry.key_xor_data.store(0, Ordering::Relaxed);
                entry.data.store(0, Ordering::Relaxed);
            }
        }
    }

    #[inline]
    pub fn new_search(&self) {
        let prev = self.generation.load(Ordering::Relaxed);
        self.generation
            .store(prev.wrapping_add(1) & 0x1f, Ordering::Relaxed);
    }

    #[inline]
    pub fn prefetch(&self, key: u64) {
        let idx = self.cluster_index(key);
        let ptr = (&self.clusters[idx] as *const TTCluster).cast::<u8>();
        #[cfg(target_arch = "aarch64")]
        unsafe {
            core::arch::asm!(
                "prfm pldl1keep, [{ptr}]",
                ptr = in(reg) ptr,
                options(readonly, nostack, preserves_flags)
            );
        }
        #[cfg(target_arch = "x86_64")]
        unsafe {
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(ptr.cast::<i8>());
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        let _ = ptr;
    }

    #[inline]
    pub fn probe(&self, key: u64, ply: usize) -> Option<TTProbe> {
        let idx = self.cluster_index(key);
        let cluster = &self.clusters[idx];
        for entry in &cluster.entries {
            let data = entry.data.load(Ordering::Relaxed);
            let kxd = entry.key_xor_data.load(Ordering::Relaxed);
            if (kxd ^ data) == key {
                let bound = unpack_bound(data);
                if bound != Bound::None {
                    return Some(TTProbe {
                        mv: unpack_mv(data),
                        score: score_from_tt(unpack_score(data) as i32, ply),
                        depth: unpack_depth(data),
                        bound,
                        static_eval: unpack_static_eval(data),
                        tt_pv: unpack_tt_pv(data),
                    });
                }
            }
        }
        None
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn store(
        &self,
        key: u64,
        mv: Move,
        score: i32,
        static_eval: i32,
        depth: u8,
        bound: Bound,
        ply: usize,
        tt_pv: bool,
    ) {
        let idx = self.cluster_index(key);
        let cluster = &self.clusters[idx];
        let cur_gen = self.generation.load(Ordering::Relaxed);

        let mut target_idx = 0usize;
        let mut lowest_priority = i32::MAX;
        let mut preserved_mv = mv;
        let mut stored_tt_pv = tt_pv;

        for (slot_idx, entry) in cluster.entries.iter().enumerate() {
            let old_data = entry.data.load(Ordering::Relaxed);
            let old_kxd = entry.key_xor_data.load(Ordering::Relaxed);
            let old_bound = unpack_bound(old_data);
            let same_key = old_bound != Bound::None && (old_kxd ^ old_data) == key;

            if same_key {
                let old_depth = unpack_depth(old_data);
                let old_gen = unpack_gen(old_data);
                let should_replace = old_gen != cur_gen
                    || bound == Bound::Exact
                    || depth.saturating_add(2) >= old_depth;
                if !should_replace {
                    return;
                }
                if mv.is_none() {
                    preserved_mv = unpack_mv(old_data);
                }
                stored_tt_pv |= unpack_tt_pv(old_data);
                target_idx = slot_idx;
                break;
            }

            if old_bound == Bound::None {
                target_idx = slot_idx;
                lowest_priority = i32::MIN;
                continue;
            }

            if lowest_priority > i32::MIN {
                let old_depth = unpack_depth(old_data);
                let old_gen = unpack_gen(old_data);
                let age_diff = cur_gen.wrapping_sub(old_gen) & 0x1f;
                let priority = (old_depth as i32) - (age_diff as i32) * 8
                    + if old_bound == Bound::Exact { 2 } else { 0 };
                if priority < lowest_priority {
                    lowest_priority = priority;
                    target_idx = slot_idx;
                }
            }
        }

        let tt_score = score_to_tt(score, ply).clamp(i16::MIN as i32 + 1, i16::MAX as i32) as i16;
        let tt_eval = if static_eval == EVAL_NONE_I32 {
            EVAL_NONE
        } else {
            static_eval.clamp(i16::MIN as i32 + 1, i16::MAX as i32) as i16
        };
        let new_data = pack_data(
            preserved_mv,
            tt_score,
            depth,
            bound,
            cur_gen,
            stored_tt_pv,
            tt_eval,
        );
        let entry = &cluster.entries[target_idx];
        entry.data.store(new_data, Ordering::Relaxed);
        entry.key_xor_data.store(key ^ new_data, Ordering::Relaxed);
    }

    /// Estimate occupancy per mille (`0..=1000`) by sampling the first 250 clusters (1000 slots).
    pub fn hashfull(&self) -> u32 {
        let cur_gen = self.generation.load(Ordering::Relaxed);
        let sample_clusters = self.clusters.len().min(250);
        let mut used = 0u32;
        for cluster in &self.clusters[..sample_clusters] {
            for entry in &cluster.entries {
                let data = entry.data.load(Ordering::Relaxed);
                if unpack_bound(data) != Bound::None && unpack_gen(data) == cur_gen {
                    used += 1;
                }
            }
        }
        let total_slots = (sample_clusters * CLUSTER_SIZE).max(1) as u32;
        (used * 1000) / total_slots
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Square;

    #[test]
    fn tt_4way_cluster_handles_collisions_and_preserves_move() {
        let tt = TranspositionTable::new(1);
        let len = tt.clusters.len() as u128;
        let base = (7u128 << 64).div_ceil(len) as u64;
        // Craft 5 distinct keys that map to cluster index 7
        let [k0, k1, k2, k3, k4] = [base, base + 1, base + 2, base + 3, base + 4];
        for k in [k0, k1, k2, k3, k4] {
            assert_eq!(tt.cluster_index(k), 7);
        }

        let mv = Move::new(
            Square::from_uci("h2").unwrap(),
            Square::from_uci("e2").unwrap(),
            false,
        );
        tt.store(k0, mv, 40, 35, 6, Bound::Exact, 0, true);
        tt.store(k1, mv, 10, 10, 2, Bound::Lower, 0, false);
        tt.store(k2, mv, 20, 20, 4, Bound::Upper, 0, false);
        tt.store(k3, mv, 30, 30, 5, Bound::Exact, 0, true);

        // All 4 colliding keys coexist in the same cluster
        assert_eq!(tt.probe(k0, 0).unwrap().score, 40);
        assert!(tt.probe(k0, 0).unwrap().tt_pv);
        assert_eq!(tt.probe(k1, 0).unwrap().score, 10);
        assert!(!tt.probe(k1, 0).unwrap().tt_pv);
        assert_eq!(tt.probe(k2, 0).unwrap().score, 20);
        assert_eq!(tt.probe(k3, 0).unwrap().score, 30);

        // Fail-low update on k0 with Move::NONE must preserve existing bestmove & tt_pv
        tt.store(k0, Move::NONE, 15, 35, 7, Bound::Upper, 0, false);
        let hit0 = tt.probe(k0, 0).unwrap();
        assert_eq!(hit0.mv, mv);
        assert_eq!(hit0.score, 15);
        assert!(hit0.tt_pv);

        // 5th colliding key evicts lowest priority (k1 at depth=2), keeping k0/k2/k3
        tt.store(k4, mv, 50, 50, 8, Bound::Exact, 0, false);
        assert!(tt.probe(k1, 0).is_none());
        assert!(tt.probe(k4, 0).is_some());
        assert!(tt.probe(k0, 0).is_some());

        tt.new_search();
        assert_eq!(tt.hashfull(), 0);
    }
}
