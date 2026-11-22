//! Lockless 16-byte atomic transposition table ready for Lazy SMP.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::types::{score_from_tt, score_to_tt, Move};

pub const EVAL_NONE: i16 = i16::MIN;
pub const EVAL_NONE_I32: i32 = i16::MIN as i32;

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

#[inline]
fn pack_data(mv: Move, score: i16, depth: u8, bound: Bound, gen: u8, static_eval: i16) -> u64 {
    (mv.0 as u64)
        | ((score as u16 as u64) << 16)
        | ((depth as u64) << 32)
        | (((bound as u64) & 0x3) << 40)
        | (((gen as u64) & 0x3f) << 42)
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
    ((data >> 42) & 0x3f) as u8
}

#[inline]
fn unpack_static_eval(data: u64) -> i16 {
    ((data >> 48) & 0xffff) as u16 as i16
}

pub struct TranspositionTable {
    entries: Vec<AtomicTTEntry>,
    mask: usize,
    generation: u8,
}

impl TranspositionTable {
    pub fn new(hash_mb: usize) -> Self {
        let len = Self::calc_len(hash_mb);
        let mut entries = Vec::with_capacity(len);
        entries.resize_with(len, AtomicTTEntry::default);
        Self {
            entries,
            mask: len - 1,
            generation: 0,
        }
    }

    fn calc_len(hash_mb: usize) -> usize {
        let clamped_mb = hash_mb.clamp(1, 4096);
        let max_entries = (clamped_mb * 1024 * 1024) / std::mem::size_of::<AtomicTTEntry>();
        let shift = (usize::BITS - 1) - max_entries.max(1024).leading_zeros();
        1usize << shift
    }

    pub fn resize(&mut self, hash_mb: usize) {
        let new_len = Self::calc_len(hash_mb);
        if new_len != self.entries.len() {
            self.entries = Vec::with_capacity(new_len);
            self.entries.resize_with(new_len, AtomicTTEntry::default);
            self.mask = new_len - 1;
            self.generation = 0;
        } else {
            self.clear();
        }
    }

    pub fn clear(&self) {
        for entry in &self.entries {
            entry.key_xor_data.store(0, Ordering::Relaxed);
            entry.data.store(0, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn new_search(&mut self) {
        self.generation = self.generation.wrapping_add(1) & 0x3f;
    }

    #[inline]
    pub fn probe(&self, key: u64, ply: usize) -> Option<TTProbe> {
        let idx = (key as usize) & self.mask;
        let entry = &self.entries[idx];
        let data = entry.data.load(Ordering::Relaxed);
        let kxd = entry.key_xor_data.load(Ordering::Relaxed);
        if (kxd ^ data) != key {
            return None;
        }
        let bound = unpack_bound(data);
        if bound == Bound::None {
            return None;
        }
        Some(TTProbe {
            mv: unpack_mv(data),
            score: score_from_tt(unpack_score(data) as i32, ply),
            depth: unpack_depth(data),
            bound,
            static_eval: unpack_static_eval(data),
        })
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
    ) {
        let idx = (key as usize) & self.mask;
        let entry = &self.entries[idx];
        let old_data = entry.data.load(Ordering::Relaxed);
        let old_kxd = entry.key_xor_data.load(Ordering::Relaxed);
        let same_key = (old_kxd ^ old_data) == key;
        let old_bound = unpack_bound(old_data);
        let old_depth = unpack_depth(old_data);
        let old_gen = unpack_gen(old_data);

        let should_replace = old_bound == Bound::None
            || old_gen != self.generation
            || bound == Bound::Exact
            || depth.saturating_add(2) >= old_depth;

        if !should_replace {
            return;
        }

        let stored_mv = if mv.is_none() && same_key {
            unpack_mv(old_data)
        } else {
            mv
        };
        let tt_score = score_to_tt(score, ply).clamp(i16::MIN as i32 + 1, i16::MAX as i32) as i16;
        let tt_eval = if static_eval == EVAL_NONE_I32 {
            EVAL_NONE
        } else {
            static_eval.clamp(i16::MIN as i32 + 1, i16::MAX as i32) as i16
        };
        let new_data = pack_data(stored_mv, tt_score, depth, bound, self.generation, tt_eval);
        entry.data.store(new_data, Ordering::Relaxed);
        entry.key_xor_data.store(key ^ new_data, Ordering::Relaxed);
    }

    /// Estimate occupancy per mille (`0..=1000`) by sampling the first 1000 slots.
    pub fn hashfull(&self) -> u32 {
        let sample = self.entries.len().min(1000);
        let mut used = 0u32;
        for entry in &self.entries[..sample] {
            let data = entry.data.load(Ordering::Relaxed);
            if unpack_bound(data) != Bound::None && unpack_gen(data) == self.generation {
                used += 1;
            }
        }
        (used * 1000) / (sample.max(1) as u32)
    }
}
