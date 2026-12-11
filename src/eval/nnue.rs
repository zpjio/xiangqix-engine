//! Clean-room 6-Bucket King-Bucketed Xiangqi HalfKA NNUE (`7560 -> L1x2 -> 8`)
//! supporting `.xqnn` v1 (single-layer SCReLU), `.xqnn` v2 (Pairwise Clamp-Mul + 8-bucket Dual-Activation MLP),
//! and `.xqnn` v3 (8-bucket incremental PSQT + configurable `L2 ∈ {16, 32}` Deep MLP),
//! with `aarch64` SDOT (`vdotq_s32`) / NEON / `x86_64` AVX2 (`_mm256_maddubs_epi16`) / scalar inference,
//! Finny Table accumulator cache, and mini-batch AdamW CPU tuner.

use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::Path;

use crate::bitboard::Bitboard;
use crate::position::Position;
use crate::types::{Color, Piece, Square, NUM_PIECES, NUM_SQUARES};

pub const NUM_BUCKETS: usize = 6;
pub const NUM_OUTPUT_BUCKETS: usize = 8;
pub const FEATURES_PER_BUCKET: usize = NUM_PIECES * NUM_SQUARES; // 14 * 90 = 1260
pub const NUM_FEATURES: usize = NUM_BUCKETS * FEATURES_PER_BUCKET; // 6 * 1260 = 7560
pub const L1_SIZE: usize = 256;
pub const MAX_L1_SIZE: usize = 1024;
pub const SUPPORTED_L1_SIZES: [usize; 3] = [256, 384, 512];
pub const QA: i32 = 255;
pub const QB: i32 = 64;
pub const EVAL_SCALE: i32 = 400;
pub const XQNN_MAGIC: &[u8; 4] = b"XQNN";
pub const XQNN_VERSION: u32 = 1;
pub const XQNN_VERSION_V2: u32 = 2;
pub const XQNN_VERSION_V3: u32 = 3;
pub const XQNN_VERSION_V4: u32 = 4;
pub const XQNN_V4_FLAG_HAS_SMALL_NET: u32 = 1 << 24;
pub const DUAL_NET_LAZY_THRESHOLD: i32 = 260;
pub const V2_L2_OUT: usize = 16;
pub const V2_L3_IN: usize = V2_L2_OUT * 2;
pub const V3_L2_SIZES: [usize; 2] = [16, 32];
pub const MAX_V2_L2_OUT: usize = 32;
pub const MAX_V2_L3_IN: usize = MAX_V2_L2_OUT * 2;
pub const V2_L1_SIZES: [usize; 2] = [384, 512];
pub const V4_L1_SIZES: [usize; 6] = [128, 256, 384, 512, 768, 1024];
pub const V2_PW_SCALE: i32 = (QA * QA) >> 9; // 127
pub const V2_OUT_SCALE: i32 = V2_PW_SCALE * QB; // 127 * 64 = 8128
pub const V2_MAX_STEPS_16: usize = MAX_L1_SIZE / 16;
pub const V2_L2_BLOCKS_4: usize = V2_L2_OUT / 4;
pub const MAX_V2_BLOCKS_4: usize = MAX_V2_L2_OUT / 4;

pub type V2PackedSdotBucket = [[[[i8; 16]; MAX_V2_BLOCKS_4]; 4]; V2_MAX_STEPS_16];

const XQNN_HEADER_LEN: usize = 36;
const XQNN_CHECKSUM_LEN: usize = 8;

/// Computes expected `.xqnn` v1 byte length for `l1_size` (`256 | 384 | 512`).
pub const fn xqnn_v1_file_len(l1_size: usize) -> usize {
    XQNN_HEADER_LEN
        + (l1_size * 2)
        + (NUM_FEATURES * l1_size * 2)
        + (NUM_OUTPUT_BUCKETS * l1_size * 2) * 2
        + (NUM_OUTPUT_BUCKETS * 4)
        + XQNN_CHECKSUM_LEN
}

/// Computes expected `.xqnn` v2 byte length for `l1_size` (`384 | 512`).
pub const fn xqnn_v2_file_len(l1_size: usize) -> usize {
    XQNN_HEADER_LEN
        + (l1_size * 2)
        + (NUM_FEATURES * l1_size * 2)
        + (NUM_OUTPUT_BUCKETS * V2_L2_OUT * l1_size)
        + (NUM_OUTPUT_BUCKETS * V2_L2_OUT * 4)
        + (NUM_OUTPUT_BUCKETS * V2_L3_IN * 2)
        + (NUM_OUTPUT_BUCKETS * 4)
        + XQNN_CHECKSUM_LEN
}

/// Computes expected `.xqnn` v3 byte length for `l1_size` (`384 | 512`) and `l2_out` (`16 | 32`).
pub const fn xqnn_v3_file_len(l1_size: usize, l2_out: usize) -> usize {
    XQNN_HEADER_LEN
        + (l1_size * 2)
        + (NUM_FEATURES * l1_size * 2)
        + (NUM_FEATURES * NUM_OUTPUT_BUCKETS * 2)
        + (NUM_OUTPUT_BUCKETS * l2_out * l1_size)
        + (NUM_OUTPUT_BUCKETS * l2_out * 4)
        + (NUM_OUTPUT_BUCKETS * (l2_out * 2) * 2)
        + (NUM_OUTPUT_BUCKETS * 4)
        + XQNN_CHECKSUM_LEN
}

pub const XQNN_V1_FILE_LEN: usize = xqnn_v1_file_len(L1_SIZE);

/// Maps total pieces on board (`2..=32`) into one of 8 output buckets (`0..=7`).
#[inline]
pub const fn output_bucket_from_pieces(piece_count: usize) -> usize {
    let b = piece_count.saturating_sub(2) / 4;
    if b < NUM_OUTPUT_BUCKETS {
        b
    } else {
        NUM_OUTPUT_BUCKETS - 1
    }
}

/// Maps `perspective`'s own King square into `(bucket: 0..6, mirror_h: bool)`.
///
/// Center file (`e`, file=4) -> `col_bucket = 0`, `mirror_h = false`.
/// Left palace file (`d`, file=3) -> `col_bucket = 1`, `mirror_h = false`.
/// Right palace file (`f`, file=5) -> `col_bucket = 1`, `mirror_h = true` (horizontally mirrors all squares).
/// Ranks `0..=2` (oriented to `perspective`'s bottom palace) -> `bucket = rank * 2 + col_bucket`.
#[inline]
pub const fn king_bucket_and_mirror(perspective: Color, own_king_sq: Square) -> (usize, bool) {
    let rel_ksq = match perspective {
        Color::Red => own_king_sq,
        Color::Black => own_king_sq.flip_vertical(),
    };
    let r = if rel_ksq.rank() <= 2 {
        rel_ksq.rank() as usize
    } else {
        0
    };
    let f = rel_ksq.file();
    let mirror_h = f > 4;
    let col_bucket = if f == 4 { 0 } else { 1 };
    (r * 2 + col_bucket, mirror_h)
}

/// Bucket-indexed, horizontally-mirrored, perspective-symmetric feature index `(0..7560)`.
#[inline]
pub const fn feature_index(
    perspective: Color,
    bucket: usize,
    mirror_h: bool,
    piece: Piece,
    sq: Square,
) -> usize {
    let (rel_piece, mut rel_sq) = match perspective {
        Color::Red => (piece, sq),
        Color::Black => (
            Piece::new(piece.color().opposite(), piece.kind()),
            sq.flip_vertical(),
        ),
    };
    if mirror_h {
        rel_sq = rel_sq.flip_horizontal();
    }
    bucket * FEATURES_PER_BUCKET + rel_piece.index() * NUM_SQUARES + rel_sq.index()
}

/// Per-perspective, per-king-bucket/mirror Finny Table cache enabling fast bitboard-diff
/// refreshes whenever a King crosses a bucket or horizontal mirror boundary.
#[derive(Clone)]
#[repr(align(32))]
struct FinnyEntry {
    v: [i16; MAX_L1_SIZE],
    psqt: [i32; NUM_OUTPUT_BUCKETS],
    bb_pieces: [Bitboard; NUM_PIECES],
    initialized: bool,
}

impl FinnyEntry {
    const fn empty() -> Self {
        Self {
            v: [0; MAX_L1_SIZE],
            psqt: [0; NUM_OUTPUT_BUCKETS],
            bb_pieces: [Bitboard::EMPTY; NUM_PIECES],
            initialized: false,
        }
    }
}

#[derive(Clone)]
pub struct FinnyTable {
    entries: [[FinnyEntry; NUM_BUCKETS * 2]; 2],
}

impl Default for FinnyTable {
    fn default() -> Self {
        Self::new()
    }
}

impl FinnyTable {
    pub fn new() -> Self {
        Self {
            entries: std::array::from_fn(|_| std::array::from_fn(|_| FinnyEntry::empty())),
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        for side in &mut self.entries {
            for entry in side.iter_mut() {
                entry.initialized = false;
            }
        }
    }
}

/// Incremental dual-perspective (`[Red, Black]`) int16 HalfKA + int32 PSQT accumulator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(align(32))]
pub struct NnueAccumulator {
    pub v: [[i16; MAX_L1_SIZE]; 2],
    pub psqt: [[i32; NUM_OUTPUT_BUCKETS]; 2],
    pub bucket: [usize; 2],
    pub mirror_h: [bool; 2],
}

impl Default for NnueAccumulator {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl NnueAccumulator {
    #[inline]
    pub const fn zeroed() -> Self {
        Self {
            v: [[0; MAX_L1_SIZE]; 2],
            psqt: [[0; NUM_OUTPUT_BUCKETS]; 2],
            bucket: [0; 2],
            mirror_h: [false; 2],
        }
    }

    fn refresh_perspective_n<const N: usize>(
        &mut self,
        pos: &Position,
        perspective: Color,
        weights: &NnueWeights,
    ) {
        let p_idx = perspective.index();
        let (bucket, mirror_h) = king_bucket_and_mirror(perspective, pos.king_sq[p_idx]);
        self.bucket[p_idx] = bucket;
        self.mirror_h[p_idx] = mirror_h;
        self.v[p_idx][..N].copy_from_slice(&weights.l1_bias[..N]);
        self.psqt[p_idx] = [0; NUM_OUTPUT_BUCKETS];
        let psqt_w = weights.psqt_weights.as_deref();

        for sq in pos.occ {
            if let Some(piece) = pos.piece_at(sq) {
                let f = feature_index(perspective, bucket, mirror_h, piece, sq);
                vec_add_i16_n::<N>(&mut self.v[p_idx], &weights.l1_weights[f]);
                if let Some(pw) = psqt_w {
                    psqt_add_i32_8(&mut self.psqt[p_idx], &pw[f]);
                }
            }
        }
    }

    #[inline]
    pub fn refresh_perspective(
        &mut self,
        pos: &Position,
        perspective: Color,
        weights: &NnueWeights,
    ) {
        match weights.l1_size {
            128 => self.refresh_perspective_n::<128>(pos, perspective, weights),
            256 => self.refresh_perspective_n::<256>(pos, perspective, weights),
            384 => self.refresh_perspective_n::<384>(pos, perspective, weights),
            512 => self.refresh_perspective_n::<512>(pos, perspective, weights),
            768 => self.refresh_perspective_n::<768>(pos, perspective, weights),
            1024 => self.refresh_perspective_n::<1024>(pos, perspective, weights),
            other => panic!("unsupported l1_size: {other}"),
        }
    }

    fn refresh_perspective_cached_n<const N: usize>(
        &mut self,
        pos: &Position,
        perspective: Color,
        weights: &NnueWeights,
        finny: &mut FinnyTable,
    ) {
        let p_idx = perspective.index();
        let (bucket, mirror_h) = king_bucket_and_mirror(perspective, pos.king_sq[p_idx]);
        self.bucket[p_idx] = bucket;
        self.mirror_h[p_idx] = mirror_h;

        let slot = &mut finny.entries[p_idx][bucket * 2 + usize::from(mirror_h)];
        let psqt_w = weights.psqt_weights.as_deref();
        if !slot.initialized {
            slot.v[..N].copy_from_slice(&weights.l1_bias[..N]);
            slot.psqt = [0; NUM_OUTPUT_BUCKETS];
            for (piece_idx, &bb) in pos.bb_pieces.iter().enumerate() {
                let piece = Piece(piece_idx as u8);
                for sq in bb {
                    let f = feature_index(perspective, bucket, mirror_h, piece, sq);
                    vec_add_i16_n::<N>(&mut slot.v, &weights.l1_weights[f]);
                    if let Some(pw) = psqt_w {
                        psqt_add_i32_8(&mut slot.psqt, &pw[f]);
                    }
                }
            }
            slot.bb_pieces = pos.bb_pieces;
            slot.initialized = true;
        } else {
            for (piece_idx, (&cur_bb, prev_bb)) in pos
                .bb_pieces
                .iter()
                .zip(slot.bb_pieces.iter_mut())
                .enumerate()
            {
                let diff = cur_bb ^ *prev_bb;
                if diff.is_empty() {
                    continue;
                }
                let piece = Piece(piece_idx as u8);
                for sq in cur_bb & diff {
                    let f = feature_index(perspective, bucket, mirror_h, piece, sq);
                    vec_add_i16_n::<N>(&mut slot.v, &weights.l1_weights[f]);
                    if let Some(pw) = psqt_w {
                        psqt_add_i32_8(&mut slot.psqt, &pw[f]);
                    }
                }
                for sq in *prev_bb & diff {
                    let f = feature_index(perspective, bucket, mirror_h, piece, sq);
                    vec_sub_i16_n::<N>(&mut slot.v, &weights.l1_weights[f]);
                    if let Some(pw) = psqt_w {
                        psqt_sub_i32_8(&mut slot.psqt, &pw[f]);
                    }
                }
                *prev_bb = cur_bb;
            }
        }
        self.v[p_idx][..N].copy_from_slice(&slot.v[..N]);
        self.psqt[p_idx] = slot.psqt;
    }

    /// Refreshes `perspective` using `finny` bitboard-diff caching so repeated King bucket
    /// transitions only add/subtract pieces that moved since the last visit to `(bucket, mirror_h)`.
    #[inline]
    pub fn refresh_perspective_cached(
        &mut self,
        pos: &Position,
        perspective: Color,
        weights: &NnueWeights,
        finny: &mut FinnyTable,
    ) {
        match weights.l1_size {
            128 => self.refresh_perspective_cached_n::<128>(pos, perspective, weights, finny),
            256 => self.refresh_perspective_cached_n::<256>(pos, perspective, weights, finny),
            384 => self.refresh_perspective_cached_n::<384>(pos, perspective, weights, finny),
            512 => self.refresh_perspective_cached_n::<512>(pos, perspective, weights, finny),
            768 => self.refresh_perspective_cached_n::<768>(pos, perspective, weights, finny),
            1024 => self.refresh_perspective_cached_n::<1024>(pos, perspective, weights, finny),
            other => panic!("unsupported l1_size: {other}"),
        }
    }

    #[inline]
    pub fn refresh(&mut self, pos: &Position, weights: &NnueWeights) {
        self.refresh_perspective(pos, Color::Red, weights);
        self.refresh_perspective(pos, Color::Black, weights);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn apply_non_king_delta_perspective_n<const N: usize>(
        &mut self,
        prev: &Self,
        persp: Color,
        moved: Piece,
        from: Square,
        to: Square,
        captured: Option<Piece>,
        weights: &NnueWeights,
    ) {
        let p_idx = persp.index();
        let bucket = prev.bucket[p_idx];
        let mirror_h = prev.mirror_h[p_idx];
        self.bucket[p_idx] = bucket;
        self.mirror_h[p_idx] = mirror_h;

        let from_f = feature_index(persp, bucket, mirror_h, moved, from);
        let to_f = feature_index(persp, bucket, mirror_h, moved, to);
        let psqt_w = weights.psqt_weights.as_deref();
        if let Some(cap) = captured {
            let cap_f = feature_index(persp, bucket, mirror_h, cap, to);
            vec_copy_add_sub2_i16_n::<N>(
                &mut self.v[p_idx],
                &prev.v[p_idx],
                &weights.l1_weights[to_f],
                &weights.l1_weights[from_f],
                &weights.l1_weights[cap_f],
            );
            if let Some(pw) = psqt_w {
                psqt_copy_add_sub2_8(
                    &mut self.psqt[p_idx],
                    &prev.psqt[p_idx],
                    &pw[to_f],
                    &pw[from_f],
                    &pw[cap_f],
                );
            }
        } else {
            vec_copy_add_sub_i16_n::<N>(
                &mut self.v[p_idx],
                &prev.v[p_idx],
                &weights.l1_weights[to_f],
                &weights.l1_weights[from_f],
            );
            if let Some(pw) = psqt_w {
                psqt_copy_add_sub_8(
                    &mut self.psqt[p_idx],
                    &prev.psqt[p_idx],
                    &pw[to_f],
                    &pw[from_f],
                );
            }
        }
    }

    /// Single-perspective `O(1)` incremental delta update when `persp`'s King bucket did not change.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn apply_non_king_delta_perspective(
        &mut self,
        prev: &Self,
        persp: Color,
        moved: Piece,
        from: Square,
        to: Square,
        captured: Option<Piece>,
        weights: &NnueWeights,
    ) {
        match weights.l1_size {
            128 => self.apply_non_king_delta_perspective_n::<128>(
                prev, persp, moved, from, to, captured, weights,
            ),
            256 => self.apply_non_king_delta_perspective_n::<256>(
                prev, persp, moved, from, to, captured, weights,
            ),
            384 => self.apply_non_king_delta_perspective_n::<384>(
                prev, persp, moved, from, to, captured, weights,
            ),
            512 => self.apply_non_king_delta_perspective_n::<512>(
                prev, persp, moved, from, to, captured, weights,
            ),
            768 => self.apply_non_king_delta_perspective_n::<768>(
                prev, persp, moved, from, to, captured, weights,
            ),
            1024 => self.apply_non_king_delta_perspective_n::<1024>(
                prev, persp, moved, from, to, captured, weights,
            ),
            other => panic!("unsupported l1_size: {other}"),
        }
    }
}

/// Checks if per-lane `u^2 * l2` sums across all output buckets fit safely inside signed `i32`.
fn compute_l2_fits_i32(
    l1_size: usize,
    qa: i32,
    l2_us: &[[i16; MAX_L1_SIZE]; NUM_OUTPUT_BUCKETS],
    l2_them: &[[i16; MAX_L1_SIZE]; NUM_OUTPUT_BUCKETS],
) -> bool {
    let qa2 = (qa.max(0) as i64).saturating_mul(qa.max(0) as i64);
    for ob in 0..NUM_OUTPUT_BUCKETS {
        let mut us_lane = [0i64; 8];
        let mut them_lane = [0i64; 8];
        for i in 0..l1_size {
            us_lane[i & 7] += (l2_us[ob][i] as i64).abs();
            them_lane[i & 7] += (l2_them[ob][i] as i64).abs();
        }
        for lane in 0..8 {
            if us_lane[lane].saturating_mul(qa2) > i32::MAX as i64
                || them_lane[lane].saturating_mul(qa2) > i32::MAX as i64
            {
                return false;
            }
        }
    }
    true
}

/// Quantized `.xqnn` v2/v3 deep head: 8-bucket `i8` L2 (`L1 -> l2_out ∈ {16, 32}`), Dual CReLU||SCReLU (`2*l2_out`), L3 -> 1.
#[repr(C, align(64))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NnueV2Head {
    pub l2_out: usize,
    pub l2_weights: Box<[[[i8; MAX_L1_SIZE]; MAX_V2_L2_OUT]; NUM_OUTPUT_BUCKETS]>,
    /// Pre-transposed SDOT tiles `[ob][step (k/16)][lane (0..4)][jb (0..8)][16]` for `vdotq_laneq_s32`.
    pub l2_packed_sdot: Box<[V2PackedSdotBucket; NUM_OUTPUT_BUCKETS]>,
    pub l2_bias: [[i32; MAX_V2_L2_OUT]; NUM_OUTPUT_BUCKETS],
    pub l3_weights: [[i16; MAX_V2_L3_IN]; NUM_OUTPUT_BUCKETS],
    pub l3_bias: [i32; NUM_OUTPUT_BUCKETS],
}

impl NnueV2Head {
    /// Allocates a zero-initialized `.xqnn` v2/v3 head on the heap for `l2_out ∈ {16, 32}`.
    pub fn zeroed_box(l2_out: usize) -> Box<Self> {
        assert!(
            V3_L2_SIZES.contains(&l2_out),
            "unsupported deep l2_out={l2_out}, expected one of {V3_L2_SIZES:?}"
        );
        let l2_weights: Box<[[[i8; MAX_L1_SIZE]; MAX_V2_L2_OUT]; NUM_OUTPUT_BUCKETS]> =
            vec![[[0i8; MAX_L1_SIZE]; MAX_V2_L2_OUT]; NUM_OUTPUT_BUCKETS]
                .into_boxed_slice()
                .try_into()
                .expect("NUM_OUTPUT_BUCKETS length");
        let l2_packed_sdot: Box<[V2PackedSdotBucket; NUM_OUTPUT_BUCKETS]> =
            vec![[[[[0i8; 16]; MAX_V2_BLOCKS_4]; 4]; V2_MAX_STEPS_16]; NUM_OUTPUT_BUCKETS]
                .into_boxed_slice()
                .try_into()
                .expect("NUM_OUTPUT_BUCKETS length");
        // Heap allocations keep ~260 KiB off the stack in debug builds while preserving 64-byte alignment.
        Box::new(Self {
            l2_out,
            l2_weights,
            l2_packed_sdot,
            l2_bias: [[0i32; MAX_V2_L2_OUT]; NUM_OUTPUT_BUCKETS],
            l3_weights: [[0i16; MAX_V2_L3_IN]; NUM_OUTPUT_BUCKETS],
            l3_bias: [0i32; NUM_OUTPUT_BUCKETS],
        })
    }

    /// Populates L1d/L2-friendly pre-transposed `int8x16_t` tiles for `aarch64` `vdotq_laneq_s32`.
    pub fn pack_sdot(&mut self, l1_size: usize) {
        let steps = l1_size / 16;
        let blocks_4 = self.l2_out / 4;
        for ob in 0..NUM_OUTPUT_BUCKETS {
            self.l2_packed_sdot[ob] = [[[[0i8; 16]; MAX_V2_BLOCKS_4]; 4]; V2_MAX_STEPS_16];
            for step in 0..steps {
                let k_base = step * 16;
                for lane in 0..4 {
                    for jb in 0..blocks_4 {
                        let mut tile = [0i8; 16];
                        for m in 0..4 {
                            let row = &self.l2_weights[ob][jb * 4 + m];
                            for t in 0..4 {
                                tile[m * 4 + t] = row[k_base + lane * 4 + t];
                            }
                        }
                        self.l2_packed_sdot[ob][step][lane][jb] = tile;
                    }
                }
            }
        }
    }
}

/// Returns true when the current host CPU supports hardware `int8`/`u8` dot-product SIMD.
#[inline]
pub fn hardware_simd_dot_supported() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("dotprod")
    }
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        false
    }
}

/// Quantized HalfKA NNUE weight set supporting `.xqnn` v1 (`7560 -> L1x2 -> 8`),
/// `.xqnn` v2 (`7560 -> L1x2 (Pairwise) -> 16 -> 8`), and `.xqnn` v3 (`+ 8-bucket PSQT, L2 ∈ {16, 32}`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NnueWeights {
    pub version: u32,
    pub l1_size: usize,
    pub qa: i32,
    pub qb: i32,
    pub eval_scale: i32,
    pub l2_fits_i32: bool,
    pub has_simd_dot: bool,
    pub l1_bias: [i16; MAX_L1_SIZE],
    pub l1_weights: Box<[[i16; MAX_L1_SIZE]; NUM_FEATURES]>,
    pub psqt_weights: Option<Box<[[i16; NUM_OUTPUT_BUCKETS]; NUM_FEATURES]>>,
    pub l2_us: [[i16; MAX_L1_SIZE]; NUM_OUTPUT_BUCKETS],
    pub l2_them: [[i16; MAX_L1_SIZE]; NUM_OUTPUT_BUCKETS],
    pub l2_bias: [i32; NUM_OUTPUT_BUCKETS],
    pub v2_head: Option<Box<NnueV2Head>>,
    /// Optional embedded fast small network (`L1=128`) for `.xqnn` v4 Dual-Net lazy gating.
    pub small_net: Option<Box<NnueWeights>>,
}

impl NnueWeights {
    fn alloc_zero_l1_weights() -> Box<[[i16; MAX_L1_SIZE]; NUM_FEATURES]> {
        vec![[0i16; MAX_L1_SIZE]; NUM_FEATURES]
            .into_boxed_slice()
            .try_into()
            .expect("NUM_FEATURES length")
    }

    fn alloc_zero_psqt_weights() -> Box<[[i16; NUM_OUTPUT_BUCKETS]; NUM_FEATURES]> {
        vec![[0i16; NUM_OUTPUT_BUCKETS]; NUM_FEATURES]
            .into_boxed_slice()
            .try_into()
            .expect("NUM_FEATURES length")
    }

    /// Creates zero-initialized `.xqnn` v1 weights for a supported `l1_size` (`256 | 384 | 512`).
    pub fn new_zeroed_with_l1(l1_size: usize) -> Self {
        assert!(
            SUPPORTED_L1_SIZES.contains(&l1_size),
            "unsupported .xqnn l1_size {l1_size}, expected one of {SUPPORTED_L1_SIZES:?}"
        );
        Self {
            version: XQNN_VERSION,
            l1_size,
            qa: QA,
            qb: QB,
            eval_scale: EVAL_SCALE,
            l2_fits_i32: true,
            has_simd_dot: false,
            l1_bias: [0; MAX_L1_SIZE],
            l1_weights: Self::alloc_zero_l1_weights(),
            psqt_weights: None,
            l2_us: [[0; MAX_L1_SIZE]; NUM_OUTPUT_BUCKETS],
            l2_them: [[0; MAX_L1_SIZE]; NUM_OUTPUT_BUCKETS],
            l2_bias: [0; NUM_OUTPUT_BUCKETS],
            v2_head: None,
            small_net: None,
        }
    }

    pub fn new_zeroed() -> Self {
        Self::new_zeroed_with_l1(L1_SIZE)
    }

    /// Creates zero-initialized `.xqnn` v2 weights for `l1_size` (`384 | 512`).
    pub fn new_zeroed_v2(l1_size: usize) -> Self {
        assert!(
            V2_L1_SIZES.contains(&l1_size),
            "unsupported .xqnn v2 l1_size {l1_size}, expected one of {V2_L1_SIZES:?}"
        );
        Self {
            version: XQNN_VERSION_V2,
            l1_size,
            qa: QA,
            qb: QB,
            eval_scale: EVAL_SCALE,
            l2_fits_i32: true,
            has_simd_dot: hardware_simd_dot_supported(),
            l1_bias: [0; MAX_L1_SIZE],
            l1_weights: Self::alloc_zero_l1_weights(),
            psqt_weights: None,
            l2_us: [[0; MAX_L1_SIZE]; NUM_OUTPUT_BUCKETS],
            l2_them: [[0; MAX_L1_SIZE]; NUM_OUTPUT_BUCKETS],
            l2_bias: [0; NUM_OUTPUT_BUCKETS],
            v2_head: Some(NnueV2Head::zeroed_box(V2_L2_OUT)),
            small_net: None,
        }
    }

    /// Creates zero-initialized `.xqnn` v3 weights for `l1_size ∈ {384, 512}` and `l2_out ∈ {16, 32}`.
    pub fn new_zeroed_v3(l1_size: usize, l2_out: usize) -> Self {
        assert!(
            V2_L1_SIZES.contains(&l1_size),
            "unsupported .xqnn v3 l1_size {l1_size}, expected one of {V2_L1_SIZES:?}"
        );
        assert!(
            V3_L2_SIZES.contains(&l2_out),
            "unsupported .xqnn v3 l2_out {l2_out}, expected one of {V3_L2_SIZES:?}"
        );
        Self {
            version: XQNN_VERSION_V3,
            l1_size,
            qa: QA,
            qb: QB,
            eval_scale: EVAL_SCALE,
            l2_fits_i32: true,
            has_simd_dot: hardware_simd_dot_supported(),
            l1_bias: [0; MAX_L1_SIZE],
            l1_weights: Self::alloc_zero_l1_weights(),
            psqt_weights: Some(Self::alloc_zero_psqt_weights()),
            l2_us: [[0; MAX_L1_SIZE]; NUM_OUTPUT_BUCKETS],
            l2_them: [[0; MAX_L1_SIZE]; NUM_OUTPUT_BUCKETS],
            l2_bias: [0; NUM_OUTPUT_BUCKETS],
            v2_head: Some(NnueV2Head::zeroed_box(l2_out)),
            small_net: None,
        }
    }

    /// Creates zero-initialized `.xqnn` v4 weights for `l1_size ∈ {128, 256, 384, 512, 768, 1024}`
    /// and `l2_out ∈ {16, 32}` (supporting standalone BigNet, standalone SmallNet, or Dual-Net).
    pub fn new_zeroed_v4(l1_size: usize, l2_out: usize) -> Self {
        assert!(
            V4_L1_SIZES.contains(&l1_size),
            "unsupported .xqnn v4 l1_size {l1_size}, expected one of {V4_L1_SIZES:?}"
        );
        assert!(
            V3_L2_SIZES.contains(&l2_out),
            "unsupported .xqnn v4 l2_out {l2_out}, expected one of {V3_L2_SIZES:?}"
        );
        Self {
            version: XQNN_VERSION_V4,
            l1_size,
            qa: QA,
            qb: QB,
            eval_scale: EVAL_SCALE,
            l2_fits_i32: true,
            has_simd_dot: hardware_simd_dot_supported(),
            l1_bias: [0; MAX_L1_SIZE],
            l1_weights: Self::alloc_zero_l1_weights(),
            psqt_weights: Some(Self::alloc_zero_psqt_weights()),
            l2_us: [[0; MAX_L1_SIZE]; NUM_OUTPUT_BUCKETS],
            l2_them: [[0; MAX_L1_SIZE]; NUM_OUTPUT_BUCKETS],
            l2_bias: [0; NUM_OUTPUT_BUCKETS],
            v2_head: Some(NnueV2Head::zeroed_box(l2_out)),
            small_net: None,
        }
    }

    /// Creates a deterministic `.xqnn` v4 test network (`l1_size ∈ V4_L1_SIZES`, `l2_out ∈ {16, 32}`).
    pub fn new_deterministic_test_v4(l1_size: usize, l2_out: usize) -> Self {
        let mut w = Self::new_zeroed_v4(l1_size, l2_out);
        Self::populate_deterministic_deep(&mut w, 0x6000_0000_0000_0004 ^ ((l2_out as u64) << 16));
        w
    }

    /// Packs a `BigNet` and `SmallNet` into a single `.xqnn` v4 Dual-Net container.
    pub fn pack_dual(mut big: Self, small: Self) -> Result<Self, String> {
        if big.v2_head.is_none() || big.psqt_weights.is_none() {
            return Err("Dual-Net big network must be a deep PSQT network (v3/v4)".into());
        }
        if small.v2_head.is_none() || small.psqt_weights.is_none() {
            return Err("Dual-Net small network must be a deep PSQT network (v3/v4)".into());
        }
        if small.small_net.is_some() {
            return Err("nested Dual-Net small networks are not allowed".into());
        }
        big.version = XQNN_VERSION_V4;
        big.small_net = Some(Box::new(small));
        Ok(big)
    }

    #[inline]
    pub fn has_small_net(&self) -> bool {
        self.small_net.is_some()
    }

    #[inline]
    pub fn small_net(&self) -> Option<&NnueWeights> {
        self.small_net.as_deref()
    }

    fn populate_deterministic_deep(w: &mut Self, seed_tag: u64) {
        let l1_size = w.l1_size;
        let mut seed = seed_tag ^ (l1_size as u64);
        let mut next_i32 = |bound: i32| -> i32 {
            seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            let span = (bound * 2 + 1) as u64;
            (z % span) as i32 - bound
        };

        for b in &mut w.l1_bias[..l1_size] {
            *b = (48 + next_i32(40)) as i16;
        }
        for row in w.l1_weights.iter_mut() {
            for cell in &mut row[..l1_size] {
                *cell = next_i32(96) as i16;
            }
        }
        if let Some(psqt) = w.psqt_weights.as_deref_mut() {
            for row in psqt.iter_mut() {
                for cell in row.iter_mut() {
                    *cell = next_i32(6_000) as i16;
                }
            }
        }
        let head = w.v2_head.as_mut().expect("v2_head");
        let l2_out = head.l2_out;
        let l3_in = l2_out * 2;
        for ob in 0..NUM_OUTPUT_BUCKETS {
            for j in 0..l2_out {
                for cell in &mut head.l2_weights[ob][j][..l1_size] {
                    *cell = next_i32(64) as i8;
                }
                // Spread biases so CReLU spans {0, interior 1..=126, saturated 127}.
                head.l2_bias[ob][j] = next_i32(5_500) + 1_200;
            }
            if ob % 2 == 1 {
                // Ensure both negative and positive i64 >> 6 signed passthrough paths are tested.
                head.l2_bias[ob][l2_out - 1] = -3_700 + (ob as i32) * 311;
            }
            for cell in &mut head.l3_weights[ob][..l3_in] {
                *cell = next_i32(128) as i16;
            }
            head.l3_bias[ob] = next_i32(4_000) + (ob as i32) * 19;
        }
        head.pack_sdot(l1_size);
    }

    /// Deterministic non-zero `.xqnn` v2 weight table across all buckets for `l1_size` (`384 | 512`).
    pub fn new_deterministic_test_v2(l1_size: usize) -> Self {
        let mut w = Self::new_zeroed_v2(l1_size);
        Self::populate_deterministic_deep(&mut w, 0x5851_4e4e_7634_0002);
        w
    }

    /// Deterministic non-zero `.xqnn` v3 weight table across all buckets for `(l1_size, l2_out)`.
    pub fn new_deterministic_test_v3(l1_size: usize, l2_out: usize) -> Self {
        let mut w = Self::new_zeroed_v3(l1_size, l2_out);
        Self::populate_deterministic_deep(&mut w, 0x5851_4e4e_7635_0003 ^ ((l2_out as u64) << 16));
        w
    }

    /// Deterministic non-zero weight table across all 6 king buckets and 8 output buckets for `l1_size`.
    pub fn new_deterministic_test_with_l1(l1_size: usize) -> Self {
        let mut w = Self::new_zeroed_with_l1(l1_size);
        let mut seed = 0x5851_4e4e_7633_0001u64 ^ (l1_size as u64);
        let next_i16 = |s: &mut u64, bound: i32| -> i16 {
            *s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = *s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            let span = (bound * 2 + 1) as u64;
            ((z % span) as i32 - bound) as i16
        };

        for b in &mut w.l1_bias[..l1_size] {
            *b = 32 + next_i16(&mut seed, 24);
        }
        for row in w.l1_weights.iter_mut() {
            for cell in &mut row[..l1_size] {
                *cell = next_i16(&mut seed, 96);
            }
        }
        for ob in 0..NUM_OUTPUT_BUCKETS {
            for (us, them) in w.l2_us[ob][..l1_size]
                .iter_mut()
                .zip(w.l2_them[ob][..l1_size].iter_mut())
            {
                *us = next_i16(&mut seed, 48);
                *them = next_i16(&mut seed, 48);
            }
            w.l2_bias[ob] = 96 + (ob as i32) * 17;
        }
        w.l2_fits_i32 = compute_l2_fits_i32(w.l1_size, w.qa, &w.l2_us, &w.l2_them);
        w
    }

    /// Deterministic non-zero weight table across all 6 king buckets and 8 output buckets.
    pub fn new_deterministic_test() -> Self {
        Self::new_deterministic_test_with_l1(L1_SIZE)
    }

    /// Evaluates a pre-maintained `NnueAccumulator` from `side`'s perspective in centipawns,
    /// selecting the output bucket from `piece_count`.
    #[inline]
    pub fn evaluate_accumulator(
        &self,
        acc: &NnueAccumulator,
        side: Color,
        piece_count: usize,
    ) -> i32 {
        let (us_acc, them_acc) = match side {
            Color::Red => (&acc.v[0], &acc.v[1]),
            Color::Black => (&acc.v[1], &acc.v[0]),
        };
        let ob = output_bucket_from_pieces(piece_count);
        if let Some(head) = self.v2_head.as_deref() {
            let psqt_term = if self.psqt_weights.is_some() {
                let (us_p, them_p) = match side {
                    Color::Red => (&acc.psqt[0], &acc.psqt[1]),
                    Color::Black => (&acc.psqt[1], &acc.psqt[0]),
                };
                ((us_p[ob] as i64) - (them_p[ob] as i64)) / 2
            } else {
                0
            };
            return match (self.l1_size, head.l2_out) {
                (128, 16) => forward_deep_n::<128, 16>(
                    us_acc,
                    them_acc,
                    &head.l2_weights[ob],
                    &head.l2_packed_sdot[ob],
                    &head.l2_bias[ob],
                    &head.l3_weights[ob],
                    head.l3_bias[ob],
                    psqt_term,
                    self.qa,
                    self.eval_scale,
                    self.has_simd_dot,
                ),
                (128, 32) => forward_deep_n::<128, 32>(
                    us_acc,
                    them_acc,
                    &head.l2_weights[ob],
                    &head.l2_packed_sdot[ob],
                    &head.l2_bias[ob],
                    &head.l3_weights[ob],
                    head.l3_bias[ob],
                    psqt_term,
                    self.qa,
                    self.eval_scale,
                    self.has_simd_dot,
                ),
                (256, 16) => forward_deep_n::<256, 16>(
                    us_acc,
                    them_acc,
                    &head.l2_weights[ob],
                    &head.l2_packed_sdot[ob],
                    &head.l2_bias[ob],
                    &head.l3_weights[ob],
                    head.l3_bias[ob],
                    psqt_term,
                    self.qa,
                    self.eval_scale,
                    self.has_simd_dot,
                ),
                (256, 32) => forward_deep_n::<256, 32>(
                    us_acc,
                    them_acc,
                    &head.l2_weights[ob],
                    &head.l2_packed_sdot[ob],
                    &head.l2_bias[ob],
                    &head.l3_weights[ob],
                    head.l3_bias[ob],
                    psqt_term,
                    self.qa,
                    self.eval_scale,
                    self.has_simd_dot,
                ),
                (384, 16) => forward_deep_n::<384, 16>(
                    us_acc,
                    them_acc,
                    &head.l2_weights[ob],
                    &head.l2_packed_sdot[ob],
                    &head.l2_bias[ob],
                    &head.l3_weights[ob],
                    head.l3_bias[ob],
                    psqt_term,
                    self.qa,
                    self.eval_scale,
                    self.has_simd_dot,
                ),
                (384, 32) => forward_deep_n::<384, 32>(
                    us_acc,
                    them_acc,
                    &head.l2_weights[ob],
                    &head.l2_packed_sdot[ob],
                    &head.l2_bias[ob],
                    &head.l3_weights[ob],
                    head.l3_bias[ob],
                    psqt_term,
                    self.qa,
                    self.eval_scale,
                    self.has_simd_dot,
                ),
                (512, 16) => forward_deep_n::<512, 16>(
                    us_acc,
                    them_acc,
                    &head.l2_weights[ob],
                    &head.l2_packed_sdot[ob],
                    &head.l2_bias[ob],
                    &head.l3_weights[ob],
                    head.l3_bias[ob],
                    psqt_term,
                    self.qa,
                    self.eval_scale,
                    self.has_simd_dot,
                ),
                (512, 32) => forward_deep_n::<512, 32>(
                    us_acc,
                    them_acc,
                    &head.l2_weights[ob],
                    &head.l2_packed_sdot[ob],
                    &head.l2_bias[ob],
                    &head.l3_weights[ob],
                    head.l3_bias[ob],
                    psqt_term,
                    self.qa,
                    self.eval_scale,
                    self.has_simd_dot,
                ),
                (768, 16) => forward_deep_n::<768, 16>(
                    us_acc,
                    them_acc,
                    &head.l2_weights[ob],
                    &head.l2_packed_sdot[ob],
                    &head.l2_bias[ob],
                    &head.l3_weights[ob],
                    head.l3_bias[ob],
                    psqt_term,
                    self.qa,
                    self.eval_scale,
                    self.has_simd_dot,
                ),
                (768, 32) => forward_deep_n::<768, 32>(
                    us_acc,
                    them_acc,
                    &head.l2_weights[ob],
                    &head.l2_packed_sdot[ob],
                    &head.l2_bias[ob],
                    &head.l3_weights[ob],
                    head.l3_bias[ob],
                    psqt_term,
                    self.qa,
                    self.eval_scale,
                    self.has_simd_dot,
                ),
                (1024, 16) => forward_deep_n::<1024, 16>(
                    us_acc,
                    them_acc,
                    &head.l2_weights[ob],
                    &head.l2_packed_sdot[ob],
                    &head.l2_bias[ob],
                    &head.l3_weights[ob],
                    head.l3_bias[ob],
                    psqt_term,
                    self.qa,
                    self.eval_scale,
                    self.has_simd_dot,
                ),
                (1024, 32) => forward_deep_n::<1024, 32>(
                    us_acc,
                    them_acc,
                    &head.l2_weights[ob],
                    &head.l2_packed_sdot[ob],
                    &head.l2_bias[ob],
                    &head.l3_weights[ob],
                    head.l3_bias[ob],
                    psqt_term,
                    self.qa,
                    self.eval_scale,
                    self.has_simd_dot,
                ),
                (l1, l2) => panic!("unsupported .xqnn v2/v3/v4 shape: l1_size={l1}, l2_out={l2}"),
            };
        }
        match self.l1_size {
            256 => forward_l2_screlu_n::<256>(
                us_acc,
                them_acc,
                &self.l2_us[ob],
                &self.l2_them[ob],
                self.l2_bias[ob],
                self.qa,
                self.qb,
                self.eval_scale,
                self.l2_fits_i32,
            ),
            384 => forward_l2_screlu_n::<384>(
                us_acc,
                them_acc,
                &self.l2_us[ob],
                &self.l2_them[ob],
                self.l2_bias[ob],
                self.qa,
                self.qb,
                self.eval_scale,
                self.l2_fits_i32,
            ),
            512 => forward_l2_screlu_n::<512>(
                us_acc,
                them_acc,
                &self.l2_us[ob],
                &self.l2_them[ob],
                self.l2_bias[ob],
                self.qa,
                self.qb,
                self.eval_scale,
                self.l2_fits_i32,
            ),
            other => panic!("unsupported l1_size: {other}"),
        }
    }

    /// Computes a full accumulator refresh and evaluates `pos` in centipawns.
    /// When a `.xqnn` v4 Dual-Net (`small_net`) is embedded, applies fast lazy gating on clearly
    /// decisive positions (`|small_cp| >= DUAL_NET_LAZY_THRESHOLD`).
    pub fn evaluate_position(&self, pos: &Position) -> i32 {
        if let Some(small) = self.small_net.as_deref() {
            let small_cp = small.evaluate_position_big_only(pos);
            if small_cp.abs() >= DUAL_NET_LAZY_THRESHOLD {
                return small_cp;
            }
        }
        self.evaluate_position_big_only(pos)
    }

    /// Evaluates `pos` directly through this network's main accumulator (bypassing Dual-Net shortcut).
    pub fn evaluate_position_big_only(&self, pos: &Position) -> i32 {
        let mut acc = NnueAccumulator::zeroed();
        acc.refresh(pos, self);
        self.evaluate_accumulator(&acc, pos.side, pos.occ.count() as usize)
    }

    /// Serializes the quantized network into `.xqnn` v1, v2, v3, or v4 (with optional Dual-Net SmallNet) + FNV-1a checksum.
    pub fn to_bytes(&self) -> Vec<u8> {
        let l1 = self.l1_size;
        let is_v2 = self.version == XQNN_VERSION_V2;
        let is_v3 = self.version == XQNN_VERSION_V3;
        let is_v4 = self.version == XQNN_VERSION_V4;
        let has_psqt = is_v3 || is_v4;
        let small_bytes_opt = if is_v4 {
            self.small_net.as_deref().map(NnueWeights::to_bytes)
        } else {
            None
        };
        let (cap, out_field) = if has_psqt {
            let head = self
                .v2_head
                .as_ref()
                .expect("v3/v4 NnueWeights must carry v2_head");
            let flag_bit = if small_bytes_opt.is_some() {
                XQNN_V4_FLAG_HAS_SMALL_NET
            } else {
                0
            };
            let extra = small_bytes_opt.as_ref().map_or(0, |b| 4 + b.len());
            (
                xqnn_v3_file_len(l1, head.l2_out) + extra,
                ((NUM_OUTPUT_BUCKETS | (head.l2_out << 16)) as u32) | flag_bit,
            )
        } else if is_v2 {
            (xqnn_v2_file_len(l1), NUM_OUTPUT_BUCKETS as u32)
        } else {
            (xqnn_v1_file_len(l1), NUM_OUTPUT_BUCKETS as u32)
        };
        let mut buf = Vec::with_capacity(cap);
        buf.extend_from_slice(XQNN_MAGIC);
        buf.extend_from_slice(&self.version.to_le_bytes());
        buf.extend_from_slice(&(NUM_BUCKETS as u32).to_le_bytes());
        buf.extend_from_slice(&(NUM_FEATURES as u32).to_le_bytes());
        buf.extend_from_slice(&(l1 as u32).to_le_bytes());
        buf.extend_from_slice(&out_field.to_le_bytes());
        buf.extend_from_slice(&(self.qa as u32).to_le_bytes());
        buf.extend_from_slice(&(self.qb as u32).to_le_bytes());
        buf.extend_from_slice(&(self.eval_scale as u32).to_le_bytes());

        for &b in &self.l1_bias[..l1] {
            buf.extend_from_slice(&b.to_le_bytes());
        }
        for row in self.l1_weights.iter() {
            for &w in &row[..l1] {
                buf.extend_from_slice(&w.to_le_bytes());
            }
        }
        if is_v2 || has_psqt {
            if has_psqt {
                let psqt = self
                    .psqt_weights
                    .as_deref()
                    .expect("v3/v4 NnueWeights must carry psqt_weights");
                for row in psqt.iter() {
                    for &w in row {
                        buf.extend_from_slice(&w.to_le_bytes());
                    }
                }
            }
            let head = self
                .v2_head
                .as_ref()
                .expect("v2/v3 NnueWeights must carry v2_head");
            let l2_out = head.l2_out;
            let l3_in = l2_out * 2;
            for ob_rows in &head.l2_weights {
                for row in &ob_rows[..l2_out] {
                    for &w in &row[..l1] {
                        buf.push(w as u8);
                    }
                }
            }
            for ob_bias in &head.l2_bias {
                for &b in &ob_bias[..l2_out] {
                    buf.extend_from_slice(&b.to_le_bytes());
                }
            }
            for ob_l3 in &head.l3_weights {
                for &w in &ob_l3[..l3_in] {
                    buf.extend_from_slice(&w.to_le_bytes());
                }
            }
            for &b in &head.l3_bias {
                buf.extend_from_slice(&b.to_le_bytes());
            }
            if let Some(sb) = small_bytes_opt {
                buf.extend_from_slice(&(sb.len() as u32).to_le_bytes());
                buf.extend_from_slice(&sb);
            }
        } else {
            for row in &self.l2_us {
                for &w in &row[..l1] {
                    buf.extend_from_slice(&w.to_le_bytes());
                }
            }
            for row in &self.l2_them {
                for &w in &row[..l1] {
                    buf.extend_from_slice(&w.to_le_bytes());
                }
            }
            for &b in &self.l2_bias {
                buf.extend_from_slice(&b.to_le_bytes());
            }
        }

        let checksum = fnv1a_64(&buf);
        buf.extend_from_slice(&checksum.to_le_bytes());
        buf
    }

    /// Deserializes and checksum-verifies `.xqnn` v1, v2, or v3 binary weight buffers.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < XQNN_HEADER_LEN + XQNN_CHECKSUM_LEN {
            return Err(format!(
                "invalid .xqnn size: truncated header ({} bytes)",
                bytes.len()
            ));
        }
        if &bytes[0..4] != XQNN_MAGIC {
            return Err("invalid .xqnn magic header".into());
        }
        let payload = &bytes[..bytes.len() - XQNN_CHECKSUM_LEN];
        let stored_sum = u64::from_le_bytes(
            bytes[bytes.len() - XQNN_CHECKSUM_LEN..]
                .try_into()
                .expect("checksum slice"),
        );
        let calc_sum = fnv1a_64(payload);
        if stored_sum != calc_sum {
            return Err("corrupted .xqnn file: checksum mismatch".into());
        }

        let read_u32 = |pos: usize| -> u32 {
            u32::from_le_bytes(bytes[pos..pos + 4].try_into().expect("u32 slice"))
        };
        let ver = read_u32(4);
        let buckets = read_u32(8) as usize;
        let nf = read_u32(12) as usize;
        let l1 = read_u32(16) as usize;
        let raw_ob = read_u32(20);
        let out_buckets = (raw_ob & 0xffff) as usize;
        let qa = read_u32(24) as i32;
        let qb = read_u32(28) as i32;
        let eval_scale = read_u32(32) as i32;

        if ver == XQNN_VERSION {
            if buckets != NUM_BUCKETS
                || nf != NUM_FEATURES
                || !SUPPORTED_L1_SIZES.contains(&l1)
                || (raw_ob as usize) != NUM_OUTPUT_BUCKETS
                || !(1..=255).contains(&qa)
                || !(1..=1024).contains(&qb)
                || !(1..=4000).contains(&eval_scale)
            {
                return Err(format!(
                    "incompatible .xqnn v1 architecture: v={ver} buckets={buckets} features={nf} l1={l1} out={raw_ob} qa={qa} qb={qb} scale={eval_scale}"
                ));
            }
            let expected_len = xqnn_v1_file_len(l1);
            if bytes.len() != expected_len {
                return Err(format!(
                    "invalid .xqnn size for l1={l1}: expected {expected_len} (v1) bytes, got {}",
                    bytes.len()
                ));
            }

            let mut offset = XQNN_HEADER_LEN;
            let mut l1_bias = [0i16; MAX_L1_SIZE];
            for dst in &mut l1_bias[..l1] {
                *dst = read_i16_at(bytes, &mut offset);
            }
            let mut l1_weights = Self::alloc_zero_l1_weights();
            for row in l1_weights.iter_mut() {
                for dst in &mut row[..l1] {
                    *dst = read_i16_at(bytes, &mut offset);
                }
            }

            let mut l2_us = [[0i16; MAX_L1_SIZE]; NUM_OUTPUT_BUCKETS];
            for row in &mut l2_us {
                for dst in &mut row[..l1] {
                    *dst = read_i16_at(bytes, &mut offset);
                }
            }
            let mut l2_them = [[0i16; MAX_L1_SIZE]; NUM_OUTPUT_BUCKETS];
            for row in &mut l2_them {
                for dst in &mut row[..l1] {
                    *dst = read_i16_at(bytes, &mut offset);
                }
            }
            let mut l2_bias = [0i32; NUM_OUTPUT_BUCKETS];
            for dst in &mut l2_bias {
                *dst = read_i32_at(bytes, &mut offset);
            }

            let l2_fits_i32 = compute_l2_fits_i32(l1, qa, &l2_us, &l2_them);

            Ok(Self {
                version: XQNN_VERSION,
                l1_size: l1,
                qa,
                qb,
                eval_scale,
                l2_fits_i32,
                has_simd_dot: false,
                l1_bias,
                l1_weights,
                psqt_weights: None,
                l2_us,
                l2_them,
                l2_bias,
                v2_head: None,
                small_net: None,
            })
        } else if ver == XQNN_VERSION_V2 || ver == XQNN_VERSION_V3 || ver == XQNN_VERSION_V4 {
            let is_v3 = ver == XQNN_VERSION_V3;
            let is_v4 = ver == XQNN_VERSION_V4;
            let has_psqt = is_v3 || is_v4;
            let has_small_net = is_v4 && (raw_ob & XQNN_V4_FLAG_HAS_SMALL_NET) != 0;
            let l2_out = if has_psqt {
                ((raw_ob >> 16) & 0xFF) as usize
            } else {
                if raw_ob as usize != NUM_OUTPUT_BUCKETS {
                    return Err(format!(
                        "incompatible .xqnn v2 out_buckets: expected {NUM_OUTPUT_BUCKETS}, got {raw_ob}"
                    ));
                }
                V2_L2_OUT
            };
            let valid_l1 = if is_v4 {
                V4_L1_SIZES.contains(&l1)
            } else {
                V2_L1_SIZES.contains(&l1)
            };
            if buckets != NUM_BUCKETS
                || nf != NUM_FEATURES
                || !valid_l1
                || out_buckets != NUM_OUTPUT_BUCKETS
                || !V3_L2_SIZES.contains(&l2_out)
                || qa != QA
                || qb != QB
                || !(1..=4000).contains(&eval_scale)
            {
                return Err(format!(
                    "incompatible .xqnn v{ver} architecture: buckets={buckets} features={nf} l1={l1} out={out_buckets} l2={l2_out} qa={qa} qb={qb} scale={eval_scale}"
                ));
            }
            let base_len = if has_psqt {
                xqnn_v3_file_len(l1, l2_out)
            } else {
                xqnn_v2_file_len(l1)
            };
            if has_small_net {
                if bytes.len() < base_len + 4 {
                    return Err(format!(
                        "truncated .xqnn v4 Dual-Net payload: got {} bytes",
                        bytes.len()
                    ));
                }
            } else if bytes.len() != base_len {
                return Err(format!(
                    "invalid .xqnn size for l1={l1} l2={l2_out}: expected {base_len} (v{ver}) bytes, got {}",
                    bytes.len()
                ));
            }

            let mut offset = XQNN_HEADER_LEN;
            let mut l1_bias = [0i16; MAX_L1_SIZE];
            for dst in &mut l1_bias[..l1] {
                *dst = read_i16_at(bytes, &mut offset);
            }
            let mut l1_weights = Self::alloc_zero_l1_weights();
            for row in l1_weights.iter_mut() {
                for dst in &mut row[..l1] {
                    *dst = read_i16_at(bytes, &mut offset);
                }
            }
            let psqt_weights = if has_psqt {
                let mut pw = Self::alloc_zero_psqt_weights();
                for row in pw.iter_mut() {
                    for dst in row.iter_mut() {
                        *dst = read_i16_at(bytes, &mut offset);
                    }
                }
                Some(pw)
            } else {
                None
            };

            let mut head = NnueV2Head::zeroed_box(l2_out);
            let l3_in = l2_out * 2;
            for ob_rows in &mut head.l2_weights {
                for row in &mut ob_rows[..l2_out] {
                    for dst in &mut row[..l1] {
                        *dst = bytes[offset] as i8;
                        offset += 1;
                    }
                }
            }
            for ob_bias in &mut head.l2_bias {
                for dst in &mut ob_bias[..l2_out] {
                    *dst = read_i32_at(bytes, &mut offset);
                }
            }
            for ob_l3 in &mut head.l3_weights {
                for dst in &mut ob_l3[..l3_in] {
                    *dst = read_i16_at(bytes, &mut offset);
                }
            }
            for dst in &mut head.l3_bias {
                *dst = read_i32_at(bytes, &mut offset);
            }
            head.pack_sdot(l1);

            let small_net = if has_small_net {
                let small_len = read_i32_at(bytes, &mut offset) as u32 as usize;
                let payload_end = bytes.len() - XQNN_CHECKSUM_LEN;
                if offset.checked_add(small_len) != Some(payload_end) {
                    return Err(format!(
                        "invalid .xqnn v4 embedded SmallNet length {small_len} (remaining {})",
                        payload_end.saturating_sub(offset)
                    ));
                }
                let sn = Self::from_bytes(&bytes[offset..offset + small_len])?;
                if sn.small_net.is_some() {
                    return Err("nested Dual-Net small networks are not allowed".into());
                }
                Some(Box::new(sn))
            } else {
                None
            };

            Ok(Self {
                version: ver,
                l1_size: l1,
                qa,
                qb,
                eval_scale,
                l2_fits_i32: true,
                has_simd_dot: hardware_simd_dot_supported(),
                l1_bias,
                l1_weights,
                psqt_weights,
                l2_us: [[0; MAX_L1_SIZE]; NUM_OUTPUT_BUCKETS],
                l2_them: [[0; MAX_L1_SIZE]; NUM_OUTPUT_BUCKETS],
                l2_bias: [0; NUM_OUTPUT_BUCKETS],
                v2_head: Some(head),
                small_net,
            })
        } else {
            Err(format!("unsupported .xqnn version: {ver}"))
        }
    }

    pub fn save_to_file<P: AsRef<Path>>(&self, path: P) -> io::Result<()> {
        let mut file = File::create(path)?;
        let bytes = self.to_bytes();
        file.write_all(&bytes)?;
        file.flush()
    }

    pub fn load_from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let mut file = File::open(path.as_ref())
            .map_err(|e| format!("failed to open '{}': {e}", path.as_ref().display()))?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)
            .map_err(|e| format!("failed to read '{}': {e}", path.as_ref().display()))?;
        Self::from_bytes(&bytes)
    }
}

#[inline]
fn read_i16_at(bytes: &[u8], offset: &mut usize) -> i16 {
    let v = i16::from_le_bytes(bytes[*offset..*offset + 2].try_into().expect("i16 slice"));
    *offset += 2;
    v
}

#[inline]
fn read_i32_at(bytes: &[u8], offset: &mut usize) -> i32 {
    let v = i32::from_le_bytes(bytes[*offset..*offset + 4].try_into().expect("i32 slice"));
    *offset += 4;
    v
}

const fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut i = 0;
    while i < bytes.len() {
        hash ^= bytes[i] as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
        i += 1;
    }
    hash
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vec_add_i16_avx2_n<const N: usize>(acc: &mut [i16; MAX_L1_SIZE], w: &[i16; MAX_L1_SIZE]) {
    use std::arch::x86_64::{__m256i, _mm256_add_epi16, _mm256_loadu_si256, _mm256_storeu_si256};
    let mut i = 0;
    while i < N {
        let a0 = _mm256_loadu_si256(acc.as_ptr().add(i).cast::<__m256i>());
        let b0 = _mm256_loadu_si256(w.as_ptr().add(i).cast::<__m256i>());
        let a1 = _mm256_loadu_si256(acc.as_ptr().add(i + 16).cast::<__m256i>());
        let b1 = _mm256_loadu_si256(w.as_ptr().add(i + 16).cast::<__m256i>());
        _mm256_storeu_si256(
            acc.as_mut_ptr().add(i).cast::<__m256i>(),
            _mm256_add_epi16(a0, b0),
        );
        _mm256_storeu_si256(
            acc.as_mut_ptr().add(i + 16).cast::<__m256i>(),
            _mm256_add_epi16(a1, b1),
        );
        i += 32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vec_sub_i16_avx2_n<const N: usize>(acc: &mut [i16; MAX_L1_SIZE], w: &[i16; MAX_L1_SIZE]) {
    use std::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_storeu_si256, _mm256_sub_epi16};
    let mut i = 0;
    while i < N {
        let a0 = _mm256_loadu_si256(acc.as_ptr().add(i).cast::<__m256i>());
        let b0 = _mm256_loadu_si256(w.as_ptr().add(i).cast::<__m256i>());
        let a1 = _mm256_loadu_si256(acc.as_ptr().add(i + 16).cast::<__m256i>());
        let b1 = _mm256_loadu_si256(w.as_ptr().add(i + 16).cast::<__m256i>());
        _mm256_storeu_si256(
            acc.as_mut_ptr().add(i).cast::<__m256i>(),
            _mm256_sub_epi16(a0, b0),
        );
        _mm256_storeu_si256(
            acc.as_mut_ptr().add(i + 16).cast::<__m256i>(),
            _mm256_sub_epi16(a1, b1),
        );
        i += 32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vec_copy_add_sub_i16_avx2_n<const N: usize>(
    dst: &mut [i16; MAX_L1_SIZE],
    src: &[i16; MAX_L1_SIZE],
    add_w: &[i16; MAX_L1_SIZE],
    sub_w: &[i16; MAX_L1_SIZE],
) {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi16, _mm256_loadu_si256, _mm256_storeu_si256, _mm256_sub_epi16,
    };
    let mut i = 0;
    while i < N {
        let s0 = _mm256_loadu_si256(src.as_ptr().add(i).cast::<__m256i>());
        let aw0 = _mm256_loadu_si256(add_w.as_ptr().add(i).cast::<__m256i>());
        let sw0 = _mm256_loadu_si256(sub_w.as_ptr().add(i).cast::<__m256i>());
        let s1 = _mm256_loadu_si256(src.as_ptr().add(i + 16).cast::<__m256i>());
        let aw1 = _mm256_loadu_si256(add_w.as_ptr().add(i + 16).cast::<__m256i>());
        let sw1 = _mm256_loadu_si256(sub_w.as_ptr().add(i + 16).cast::<__m256i>());
        _mm256_storeu_si256(
            dst.as_mut_ptr().add(i).cast::<__m256i>(),
            _mm256_sub_epi16(_mm256_add_epi16(s0, aw0), sw0),
        );
        _mm256_storeu_si256(
            dst.as_mut_ptr().add(i + 16).cast::<__m256i>(),
            _mm256_sub_epi16(_mm256_add_epi16(s1, aw1), sw1),
        );
        i += 32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vec_copy_add_sub2_i16_avx2_n<const N: usize>(
    dst: &mut [i16; MAX_L1_SIZE],
    src: &[i16; MAX_L1_SIZE],
    add_w: &[i16; MAX_L1_SIZE],
    sub_w1: &[i16; MAX_L1_SIZE],
    sub_w2: &[i16; MAX_L1_SIZE],
) {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi16, _mm256_loadu_si256, _mm256_storeu_si256, _mm256_sub_epi16,
    };
    let mut i = 0;
    while i < N {
        let s0 = _mm256_loadu_si256(src.as_ptr().add(i).cast::<__m256i>());
        let aw0 = _mm256_loadu_si256(add_w.as_ptr().add(i).cast::<__m256i>());
        let sw10 = _mm256_loadu_si256(sub_w1.as_ptr().add(i).cast::<__m256i>());
        let sw20 = _mm256_loadu_si256(sub_w2.as_ptr().add(i).cast::<__m256i>());
        let s1 = _mm256_loadu_si256(src.as_ptr().add(i + 16).cast::<__m256i>());
        let aw1 = _mm256_loadu_si256(add_w.as_ptr().add(i + 16).cast::<__m256i>());
        let sw11 = _mm256_loadu_si256(sub_w1.as_ptr().add(i + 16).cast::<__m256i>());
        let sw21 = _mm256_loadu_si256(sub_w2.as_ptr().add(i + 16).cast::<__m256i>());
        _mm256_storeu_si256(
            dst.as_mut_ptr().add(i).cast::<__m256i>(),
            _mm256_sub_epi16(_mm256_sub_epi16(_mm256_add_epi16(s0, aw0), sw10), sw20),
        );
        _mm256_storeu_si256(
            dst.as_mut_ptr().add(i + 16).cast::<__m256i>(),
            _mm256_sub_epi16(_mm256_sub_epi16(_mm256_add_epi16(s1, aw1), sw11), sw21),
        );
        i += 32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn forward_l2_screlu_avx2_n<const N: usize>(
    us_acc: &[i16; MAX_L1_SIZE],
    them_acc: &[i16; MAX_L1_SIZE],
    l2_us: &[i16; MAX_L1_SIZE],
    l2_them: &[i16; MAX_L1_SIZE],
    l2_bias: i32,
    qa: i32,
    qb: i32,
    eval_scale: i32,
    fits_i32: bool,
) -> i32 {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm256_add_epi32, _mm256_add_epi64, _mm256_castsi256_si128,
        _mm256_cvtepi16_epi32, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_max_epi16,
        _mm256_min_epi16, _mm256_mul_epi32, _mm256_mullo_epi32, _mm256_set1_epi16,
        _mm256_setzero_si256, _mm256_srli_epi64, _mm256_storeu_si256,
    };

    #[inline(always)]
    unsafe fn accum_half(acc64: __m256i, a8: __m128i, w8: __m128i) -> __m256i {
        let a32 = _mm256_cvtepi16_epi32(a8);
        let w32 = _mm256_cvtepi16_epi32(w8);
        let aw = _mm256_mullo_epi32(a32, w32);
        let even = _mm256_mul_epi32(aw, a32);
        let odd = _mm256_mul_epi32(_mm256_srli_epi64::<32>(aw), _mm256_srli_epi64::<32>(a32));
        _mm256_add_epi64(_mm256_add_epi64(acc64, even), odd)
    }

    #[inline(always)]
    unsafe fn accum_half_i32(acc32: __m256i, a8: __m128i, w8: __m128i) -> __m256i {
        let a32 = _mm256_cvtepi16_epi32(a8);
        let w32 = _mm256_cvtepi16_epi32(w8);
        let sq = _mm256_mullo_epi32(a32, a32);
        _mm256_add_epi32(acc32, _mm256_mullo_epi32(sq, w32))
    }

    let zero = _mm256_setzero_si256();
    let qa_v = _mm256_set1_epi16(qa as i16);
    let sum = if fits_i32 {
        // Each of the 8 `i32` lanes corresponds 1-to-1 with `i & 7` in `compute_l2_fits_i32`,
        // guaranteeing partial sums never overflow signed `i32::MAX`.
        let mut acc_us = _mm256_setzero_si256();
        let mut acc_them = _mm256_setzero_si256();
        let mut i = 0;
        while i < N {
            let u = _mm256_min_epi16(
                _mm256_max_epi16(
                    _mm256_loadu_si256(us_acc.as_ptr().add(i).cast::<__m256i>()),
                    zero,
                ),
                qa_v,
            );
            let wu = _mm256_loadu_si256(l2_us.as_ptr().add(i).cast::<__m256i>());
            acc_us = accum_half_i32(
                acc_us,
                _mm256_castsi256_si128(u),
                _mm256_castsi256_si128(wu),
            );
            acc_us = accum_half_i32(
                acc_us,
                _mm256_extracti128_si256::<1>(u),
                _mm256_extracti128_si256::<1>(wu),
            );

            let t = _mm256_min_epi16(
                _mm256_max_epi16(
                    _mm256_loadu_si256(them_acc.as_ptr().add(i).cast::<__m256i>()),
                    zero,
                ),
                qa_v,
            );
            let wt = _mm256_loadu_si256(l2_them.as_ptr().add(i).cast::<__m256i>());
            acc_them = accum_half_i32(
                acc_them,
                _mm256_castsi256_si128(t),
                _mm256_castsi256_si128(wt),
            );
            acc_them = accum_half_i32(
                acc_them,
                _mm256_extracti128_si256::<1>(t),
                _mm256_extracti128_si256::<1>(wt),
            );
            i += 16;
        }
        let mut us_lanes = [0i32; 8];
        let mut them_lanes = [0i32; 8];
        _mm256_storeu_si256(us_lanes.as_mut_ptr().cast::<__m256i>(), acc_us);
        _mm256_storeu_si256(them_lanes.as_mut_ptr().cast::<__m256i>(), acc_them);
        us_lanes
            .iter()
            .zip(them_lanes.iter())
            .map(|(&u, &t)| (u as i64) + (t as i64))
            .sum()
    } else {
        let mut acc64 = _mm256_setzero_si256();
        let mut i = 0;
        while i < N {
            let u = _mm256_min_epi16(
                _mm256_max_epi16(
                    _mm256_loadu_si256(us_acc.as_ptr().add(i).cast::<__m256i>()),
                    zero,
                ),
                qa_v,
            );
            let wu = _mm256_loadu_si256(l2_us.as_ptr().add(i).cast::<__m256i>());
            acc64 = accum_half(acc64, _mm256_castsi256_si128(u), _mm256_castsi256_si128(wu));
            acc64 = accum_half(
                acc64,
                _mm256_extracti128_si256::<1>(u),
                _mm256_extracti128_si256::<1>(wu),
            );

            let t = _mm256_min_epi16(
                _mm256_max_epi16(
                    _mm256_loadu_si256(them_acc.as_ptr().add(i).cast::<__m256i>()),
                    zero,
                ),
                qa_v,
            );
            let wt = _mm256_loadu_si256(l2_them.as_ptr().add(i).cast::<__m256i>());
            acc64 = accum_half(acc64, _mm256_castsi256_si128(t), _mm256_castsi256_si128(wt));
            acc64 = accum_half(
                acc64,
                _mm256_extracti128_si256::<1>(t),
                _mm256_extracti128_si256::<1>(wt),
            );

            i += 16;
        }
        let mut lanes = [0i64; 4];
        _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), acc64);
        lanes[0] + lanes[1] + lanes[2] + lanes[3]
    };

    let qa64 = qa as i64;
    let qb64 = qb as i64;
    let total = sum / qa64 + (l2_bias as i64);
    ((total * (eval_scale as i64)) / (qa64 * qb64)) as i32
}

#[inline]
pub fn vec_add_i16_n<const N: usize>(acc: &mut [i16; MAX_L1_SIZE], w: &[i16; MAX_L1_SIZE]) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::{vaddq_s16, vld1q_s16, vst1q_s16};
        let mut i = 0;
        while i < N {
            let a0 = vld1q_s16(acc.as_ptr().add(i));
            let b0 = vld1q_s16(w.as_ptr().add(i));
            let a1 = vld1q_s16(acc.as_ptr().add(i + 8));
            let b1 = vld1q_s16(w.as_ptr().add(i + 8));
            let a2 = vld1q_s16(acc.as_ptr().add(i + 16));
            let b2 = vld1q_s16(w.as_ptr().add(i + 16));
            let a3 = vld1q_s16(acc.as_ptr().add(i + 24));
            let b3 = vld1q_s16(w.as_ptr().add(i + 24));
            vst1q_s16(acc.as_mut_ptr().add(i), vaddq_s16(a0, b0));
            vst1q_s16(acc.as_mut_ptr().add(i + 8), vaddq_s16(a1, b1));
            vst1q_s16(acc.as_mut_ptr().add(i + 16), vaddq_s16(a2, b2));
            vst1q_s16(acc.as_mut_ptr().add(i + 24), vaddq_s16(a3, b3));
            i += 32;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::{i16x8_add, v128, v128_load, v128_store};
        let mut i = 0;
        while i < N {
            let a = v128_load(acc.as_ptr().add(i) as *const v128);
            let b = v128_load(w.as_ptr().add(i) as *const v128);
            v128_store(acc.as_mut_ptr().add(i) as *mut v128, i16x8_add(a, b));
            i += 8;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { vec_add_i16_avx2_n::<N>(acc, w) };
            return;
        }
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        for i in 0..N {
            acc[i] = acc[i].wrapping_add(w[i]);
        }
    }
}

#[inline]
pub fn vec_sub_i16_n<const N: usize>(acc: &mut [i16; MAX_L1_SIZE], w: &[i16; MAX_L1_SIZE]) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::{vld1q_s16, vst1q_s16, vsubq_s16};
        let mut i = 0;
        while i < N {
            let a0 = vld1q_s16(acc.as_ptr().add(i));
            let b0 = vld1q_s16(w.as_ptr().add(i));
            let a1 = vld1q_s16(acc.as_ptr().add(i + 8));
            let b1 = vld1q_s16(w.as_ptr().add(i + 8));
            let a2 = vld1q_s16(acc.as_ptr().add(i + 16));
            let b2 = vld1q_s16(w.as_ptr().add(i + 16));
            let a3 = vld1q_s16(acc.as_ptr().add(i + 24));
            let b3 = vld1q_s16(w.as_ptr().add(i + 24));
            vst1q_s16(acc.as_mut_ptr().add(i), vsubq_s16(a0, b0));
            vst1q_s16(acc.as_mut_ptr().add(i + 8), vsubq_s16(a1, b1));
            vst1q_s16(acc.as_mut_ptr().add(i + 16), vsubq_s16(a2, b2));
            vst1q_s16(acc.as_mut_ptr().add(i + 24), vsubq_s16(a3, b3));
            i += 32;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::{i16x8_sub, v128, v128_load, v128_store};
        let mut i = 0;
        while i < N {
            let a = v128_load(acc.as_ptr().add(i) as *const v128);
            let b = v128_load(w.as_ptr().add(i) as *const v128);
            v128_store(acc.as_mut_ptr().add(i) as *mut v128, i16x8_sub(a, b));
            i += 8;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { vec_sub_i16_avx2_n::<N>(acc, w) };
            return;
        }
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        for i in 0..N {
            acc[i] = acc[i].wrapping_sub(w[i]);
        }
    }
}

#[inline]
pub fn vec_copy_add_sub_i16_n<const N: usize>(
    dst: &mut [i16; MAX_L1_SIZE],
    src: &[i16; MAX_L1_SIZE],
    add_w: &[i16; MAX_L1_SIZE],
    sub_w: &[i16; MAX_L1_SIZE],
) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::{vaddq_s16, vld1q_s16, vst1q_s16, vsubq_s16};
        let mut i = 0;
        while i < N {
            let s0 = vld1q_s16(src.as_ptr().add(i));
            let aw0 = vld1q_s16(add_w.as_ptr().add(i));
            let sw0 = vld1q_s16(sub_w.as_ptr().add(i));
            let s1 = vld1q_s16(src.as_ptr().add(i + 8));
            let aw1 = vld1q_s16(add_w.as_ptr().add(i + 8));
            let sw1 = vld1q_s16(sub_w.as_ptr().add(i + 8));
            let s2 = vld1q_s16(src.as_ptr().add(i + 16));
            let aw2 = vld1q_s16(add_w.as_ptr().add(i + 16));
            let sw2 = vld1q_s16(sub_w.as_ptr().add(i + 16));
            let s3 = vld1q_s16(src.as_ptr().add(i + 24));
            let aw3 = vld1q_s16(add_w.as_ptr().add(i + 24));
            let sw3 = vld1q_s16(sub_w.as_ptr().add(i + 24));
            vst1q_s16(dst.as_mut_ptr().add(i), vsubq_s16(vaddq_s16(s0, aw0), sw0));
            vst1q_s16(
                dst.as_mut_ptr().add(i + 8),
                vsubq_s16(vaddq_s16(s1, aw1), sw1),
            );
            vst1q_s16(
                dst.as_mut_ptr().add(i + 16),
                vsubq_s16(vaddq_s16(s2, aw2), sw2),
            );
            vst1q_s16(
                dst.as_mut_ptr().add(i + 24),
                vsubq_s16(vaddq_s16(s3, aw3), sw3),
            );
            i += 32;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::{i16x8_add, i16x8_sub, v128, v128_load, v128_store};
        let mut i = 0;
        while i < N {
            let s = v128_load(src.as_ptr().add(i) as *const v128);
            let aw = v128_load(add_w.as_ptr().add(i) as *const v128);
            let sw = v128_load(sub_w.as_ptr().add(i) as *const v128);
            v128_store(
                dst.as_mut_ptr().add(i) as *mut v128,
                i16x8_sub(i16x8_add(s, aw), sw),
            );
            i += 8;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { vec_copy_add_sub_i16_avx2_n::<N>(dst, src, add_w, sub_w) };
            return;
        }
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        for i in 0..N {
            dst[i] = src[i].wrapping_add(add_w[i]).wrapping_sub(sub_w[i]);
        }
    }
}

#[inline]
pub fn vec_copy_add_sub2_i16_n<const N: usize>(
    dst: &mut [i16; MAX_L1_SIZE],
    src: &[i16; MAX_L1_SIZE],
    add_w: &[i16; MAX_L1_SIZE],
    sub_w1: &[i16; MAX_L1_SIZE],
    sub_w2: &[i16; MAX_L1_SIZE],
) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::{vaddq_s16, vld1q_s16, vst1q_s16, vsubq_s16};
        let mut i = 0;
        while i < N {
            let s0 = vld1q_s16(src.as_ptr().add(i));
            let aw0 = vld1q_s16(add_w.as_ptr().add(i));
            let sw10 = vld1q_s16(sub_w1.as_ptr().add(i));
            let sw20 = vld1q_s16(sub_w2.as_ptr().add(i));
            let s1 = vld1q_s16(src.as_ptr().add(i + 8));
            let aw1 = vld1q_s16(add_w.as_ptr().add(i + 8));
            let sw11 = vld1q_s16(sub_w1.as_ptr().add(i + 8));
            let sw21 = vld1q_s16(sub_w2.as_ptr().add(i + 8));
            let s2 = vld1q_s16(src.as_ptr().add(i + 16));
            let aw2 = vld1q_s16(add_w.as_ptr().add(i + 16));
            let sw12 = vld1q_s16(sub_w1.as_ptr().add(i + 16));
            let sw22 = vld1q_s16(sub_w2.as_ptr().add(i + 16));
            let s3 = vld1q_s16(src.as_ptr().add(i + 24));
            let aw3 = vld1q_s16(add_w.as_ptr().add(i + 24));
            let sw13 = vld1q_s16(sub_w1.as_ptr().add(i + 24));
            let sw23 = vld1q_s16(sub_w2.as_ptr().add(i + 24));
            vst1q_s16(
                dst.as_mut_ptr().add(i),
                vsubq_s16(vsubq_s16(vaddq_s16(s0, aw0), sw10), sw20),
            );
            vst1q_s16(
                dst.as_mut_ptr().add(i + 8),
                vsubq_s16(vsubq_s16(vaddq_s16(s1, aw1), sw11), sw21),
            );
            vst1q_s16(
                dst.as_mut_ptr().add(i + 16),
                vsubq_s16(vsubq_s16(vaddq_s16(s2, aw2), sw12), sw22),
            );
            vst1q_s16(
                dst.as_mut_ptr().add(i + 24),
                vsubq_s16(vsubq_s16(vaddq_s16(s3, aw3), sw13), sw23),
            );
            i += 32;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::{i16x8_add, i16x8_sub, v128, v128_load, v128_store};
        let mut i = 0;
        while i < N {
            let s = v128_load(src.as_ptr().add(i) as *const v128);
            let aw = v128_load(add_w.as_ptr().add(i) as *const v128);
            let sw1 = v128_load(sub_w1.as_ptr().add(i) as *const v128);
            let sw2 = v128_load(sub_w2.as_ptr().add(i) as *const v128);
            v128_store(
                dst.as_mut_ptr().add(i) as *mut v128,
                i16x8_sub(i16x8_sub(i16x8_add(s, aw), sw1), sw2),
            );
            i += 8;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { vec_copy_add_sub2_i16_avx2_n::<N>(dst, src, add_w, sub_w1, sub_w2) };
            return;
        }
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        for i in 0..N {
            dst[i] = src[i]
                .wrapping_add(add_w[i])
                .wrapping_sub(sub_w1[i])
                .wrapping_sub(sub_w2[i]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn psqt_add_i32_avx2(acc: &mut [i32; NUM_OUTPUT_BUCKETS], w: &[i16; NUM_OUTPUT_BUCKETS]) {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm256_add_epi32, _mm256_cvtepi16_epi32, _mm256_loadu_si256,
        _mm256_storeu_si256, _mm_loadu_si128,
    };
    let a = _mm256_loadu_si256(acc.as_ptr().cast::<__m256i>());
    let wv = _mm256_cvtepi16_epi32(_mm_loadu_si128(w.as_ptr().cast::<__m128i>()));
    _mm256_storeu_si256(acc.as_mut_ptr().cast::<__m256i>(), _mm256_add_epi32(a, wv));
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn psqt_sub_i32_avx2(acc: &mut [i32; NUM_OUTPUT_BUCKETS], w: &[i16; NUM_OUTPUT_BUCKETS]) {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm256_cvtepi16_epi32, _mm256_loadu_si256, _mm256_storeu_si256,
        _mm256_sub_epi32, _mm_loadu_si128,
    };
    let a = _mm256_loadu_si256(acc.as_ptr().cast::<__m256i>());
    let wv = _mm256_cvtepi16_epi32(_mm_loadu_si128(w.as_ptr().cast::<__m128i>()));
    _mm256_storeu_si256(acc.as_mut_ptr().cast::<__m256i>(), _mm256_sub_epi32(a, wv));
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn psqt_copy_add_sub_avx2(
    dst: &mut [i32; NUM_OUTPUT_BUCKETS],
    src: &[i32; NUM_OUTPUT_BUCKETS],
    add_w: &[i16; NUM_OUTPUT_BUCKETS],
    sub_w: &[i16; NUM_OUTPUT_BUCKETS],
) {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm256_add_epi32, _mm256_cvtepi16_epi32, _mm256_loadu_si256,
        _mm256_storeu_si256, _mm256_sub_epi32, _mm_loadu_si128,
    };
    let s = _mm256_loadu_si256(src.as_ptr().cast::<__m256i>());
    let aw = _mm256_cvtepi16_epi32(_mm_loadu_si128(add_w.as_ptr().cast::<__m128i>()));
    let sw = _mm256_cvtepi16_epi32(_mm_loadu_si128(sub_w.as_ptr().cast::<__m128i>()));
    _mm256_storeu_si256(
        dst.as_mut_ptr().cast::<__m256i>(),
        _mm256_sub_epi32(_mm256_add_epi32(s, aw), sw),
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn psqt_copy_add_sub2_avx2(
    dst: &mut [i32; NUM_OUTPUT_BUCKETS],
    src: &[i32; NUM_OUTPUT_BUCKETS],
    add_w: &[i16; NUM_OUTPUT_BUCKETS],
    sub_w1: &[i16; NUM_OUTPUT_BUCKETS],
    sub_w2: &[i16; NUM_OUTPUT_BUCKETS],
) {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm256_add_epi32, _mm256_cvtepi16_epi32, _mm256_loadu_si256,
        _mm256_storeu_si256, _mm256_sub_epi32, _mm_loadu_si128,
    };
    let s = _mm256_loadu_si256(src.as_ptr().cast::<__m256i>());
    let aw = _mm256_cvtepi16_epi32(_mm_loadu_si128(add_w.as_ptr().cast::<__m128i>()));
    let sw1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(sub_w1.as_ptr().cast::<__m128i>()));
    let sw2 = _mm256_cvtepi16_epi32(_mm_loadu_si128(sub_w2.as_ptr().cast::<__m128i>()));
    _mm256_storeu_si256(
        dst.as_mut_ptr().cast::<__m256i>(),
        _mm256_sub_epi32(_mm256_sub_epi32(_mm256_add_epi32(s, aw), sw1), sw2),
    );
}

/// Adds an 8-bucket `i16` PSQT feature row into an `i32` PSQT accumulator.
#[inline]
pub fn psqt_add_i32_8(acc: &mut [i32; NUM_OUTPUT_BUCKETS], w: &[i16; NUM_OUTPUT_BUCKETS]) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::{
            vaddw_s16, vget_high_s16, vget_low_s16, vld1q_s16, vld1q_s32, vst1q_s32,
        };
        let wv = vld1q_s16(w.as_ptr());
        let a0 = vld1q_s32(acc.as_ptr());
        let a1 = vld1q_s32(acc.as_ptr().add(4));
        vst1q_s32(acc.as_mut_ptr(), vaddw_s16(a0, vget_low_s16(wv)));
        vst1q_s32(acc.as_mut_ptr().add(4), vaddw_s16(a1, vget_high_s16(wv)));
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { psqt_add_i32_avx2(acc, w) };
            return;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for (a, &wi) in acc.iter_mut().zip(w.iter()) {
            *a = a.wrapping_add(wi as i32);
        }
    }
}

/// Subtracts an 8-bucket `i16` PSQT feature row from an `i32` PSQT accumulator.
#[inline]
pub fn psqt_sub_i32_8(acc: &mut [i32; NUM_OUTPUT_BUCKETS], w: &[i16; NUM_OUTPUT_BUCKETS]) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::{
            vget_high_s16, vget_low_s16, vld1q_s16, vld1q_s32, vst1q_s32, vsubw_s16,
        };
        let wv = vld1q_s16(w.as_ptr());
        let a0 = vld1q_s32(acc.as_ptr());
        let a1 = vld1q_s32(acc.as_ptr().add(4));
        vst1q_s32(acc.as_mut_ptr(), vsubw_s16(a0, vget_low_s16(wv)));
        vst1q_s32(acc.as_mut_ptr().add(4), vsubw_s16(a1, vget_high_s16(wv)));
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { psqt_sub_i32_avx2(acc, w) };
            return;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for (a, &wi) in acc.iter_mut().zip(w.iter()) {
            *a = a.wrapping_sub(wi as i32);
        }
    }
}

/// Computes `dst = src + add_w - sub_w` across 8 `i32` PSQT output buckets.
#[inline]
pub fn psqt_copy_add_sub_8(
    dst: &mut [i32; NUM_OUTPUT_BUCKETS],
    src: &[i32; NUM_OUTPUT_BUCKETS],
    add_w: &[i16; NUM_OUTPUT_BUCKETS],
    sub_w: &[i16; NUM_OUTPUT_BUCKETS],
) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::{
            vaddw_s16, vget_high_s16, vget_low_s16, vld1q_s16, vld1q_s32, vst1q_s32, vsubw_s16,
        };
        let s0 = vld1q_s32(src.as_ptr());
        let s1 = vld1q_s32(src.as_ptr().add(4));
        let aw = vld1q_s16(add_w.as_ptr());
        let sw = vld1q_s16(sub_w.as_ptr());
        vst1q_s32(
            dst.as_mut_ptr(),
            vsubw_s16(vaddw_s16(s0, vget_low_s16(aw)), vget_low_s16(sw)),
        );
        vst1q_s32(
            dst.as_mut_ptr().add(4),
            vsubw_s16(vaddw_s16(s1, vget_high_s16(aw)), vget_high_s16(sw)),
        );
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { psqt_copy_add_sub_avx2(dst, src, add_w, sub_w) };
            return;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for i in 0..NUM_OUTPUT_BUCKETS {
            dst[i] = src[i]
                .wrapping_add(add_w[i] as i32)
                .wrapping_sub(sub_w[i] as i32);
        }
    }
}

/// Computes `dst = src + add_w - sub_w1 - sub_w2` across 8 `i32` PSQT output buckets.
#[inline]
pub fn psqt_copy_add_sub2_8(
    dst: &mut [i32; NUM_OUTPUT_BUCKETS],
    src: &[i32; NUM_OUTPUT_BUCKETS],
    add_w: &[i16; NUM_OUTPUT_BUCKETS],
    sub_w1: &[i16; NUM_OUTPUT_BUCKETS],
    sub_w2: &[i16; NUM_OUTPUT_BUCKETS],
) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::{
            vaddw_s16, vget_high_s16, vget_low_s16, vld1q_s16, vld1q_s32, vst1q_s32, vsubw_s16,
        };
        let s0 = vld1q_s32(src.as_ptr());
        let s1 = vld1q_s32(src.as_ptr().add(4));
        let aw = vld1q_s16(add_w.as_ptr());
        let sw1 = vld1q_s16(sub_w1.as_ptr());
        let sw2 = vld1q_s16(sub_w2.as_ptr());
        vst1q_s32(
            dst.as_mut_ptr(),
            vsubw_s16(
                vsubw_s16(vaddw_s16(s0, vget_low_s16(aw)), vget_low_s16(sw1)),
                vget_low_s16(sw2),
            ),
        );
        vst1q_s32(
            dst.as_mut_ptr().add(4),
            vsubw_s16(
                vsubw_s16(vaddw_s16(s1, vget_high_s16(aw)), vget_high_s16(sw1)),
                vget_high_s16(sw2),
            ),
        );
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { psqt_copy_add_sub2_avx2(dst, src, add_w, sub_w1, sub_w2) };
            return;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for i in 0..NUM_OUTPUT_BUCKETS {
            dst[i] = src[i]
                .wrapping_add(add_w[i] as i32)
                .wrapping_sub(sub_w1[i] as i32)
                .wrapping_sub(sub_w2[i] as i32);
        }
    }
}

/// Scalar SCReLU forward pass using `i64` accumulation so `u^2 * w` never overflows.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn forward_l2_screlu_scalar_n<const N: usize>(
    us_acc: &[i16; MAX_L1_SIZE],
    them_acc: &[i16; MAX_L1_SIZE],
    l2_us: &[i16; MAX_L1_SIZE],
    l2_them: &[i16; MAX_L1_SIZE],
    l2_bias: i32,
    qa: i32,
    qb: i32,
    eval_scale: i32,
) -> i32 {
    let mut sum = 0i64;
    for i in 0..N {
        let u = (us_acc[i] as i32).clamp(0, qa) as i64;
        let t = (them_acc[i] as i32).clamp(0, qa) as i64;
        sum += u * u * (l2_us[i] as i64) + t * t * (l2_them[i] as i64);
    }
    let qa64 = qa as i64;
    let qb64 = qb as i64;
    let total = sum / qa64 + (l2_bias as i64);
    ((total * (eval_scale as i64)) / (qa64 * qb64)) as i32
}

/// Overflow-safe SCReLU forward pass (`aarch64` NEON & `x86_64` AVX2 overflow-proven `i32` fast paths with automatic `i64` / scalar fallback).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn forward_l2_screlu_n<const N: usize>(
    us_acc: &[i16; MAX_L1_SIZE],
    them_acc: &[i16; MAX_L1_SIZE],
    l2_us: &[i16; MAX_L1_SIZE],
    l2_them: &[i16; MAX_L1_SIZE],
    l2_bias: i32,
    qa: i32,
    qb: i32,
    eval_scale: i32,
    fits_i32: bool,
) -> i32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::{
            int16x8_t, int64x2_t, vaddq_s64, vdupq_n_s16, vdupq_n_s32, vdupq_n_s64, vget_high_s16,
            vget_high_s32, vget_low_s16, vget_low_s32, vld1q_s16, vmaxq_s16, vminq_s16, vmlal_s32,
            vmlaq_s32, vmovl_s16, vmull_s16, vpaddlq_s32, vst1q_s64,
        };

        #[inline(always)]
        unsafe fn neon_mac_screlu(
            acc_a: int64x2_t,
            acc_b: int64x2_t,
            acc_ptr: *const i16,
            w_ptr: *const i16,
            zero: int16x8_t,
            qa_v: int16x8_t,
        ) -> (int64x2_t, int64x2_t) {
            let v = vminq_s16(vmaxq_s16(vld1q_s16(acc_ptr), zero), qa_v);
            let w = vld1q_s16(w_ptr);

            let v_lo = vget_low_s16(v);
            let vw_lo = vmull_s16(v_lo, vget_low_s16(w));
            let v32_lo = vmovl_s16(v_lo);
            let na = vmlal_s32(acc_a, vget_low_s32(vw_lo), vget_low_s32(v32_lo));
            let nb = vmlal_s32(acc_b, vget_high_s32(vw_lo), vget_high_s32(v32_lo));

            let v_hi = vget_high_s16(v);
            let vw_hi = vmull_s16(v_hi, vget_high_s16(w));
            let v32_hi = vmovl_s16(v_hi);
            (
                vmlal_s32(na, vget_low_s32(vw_hi), vget_low_s32(v32_hi)),
                vmlal_s32(nb, vget_high_s32(vw_hi), vget_high_s32(v32_hi)),
            )
        }

        let zero = vdupq_n_s16(0);
        let qa_v = vdupq_n_s16(qa as i16);
        let sum = if fits_i32 {
            // Each 32-bit lane corresponds 1-to-1 with `i & 7` in `compute_l2_fits_i32`,
            // guaranteeing partial sums never exceed signed `i32::MAX`.
            let mut u_lo = vdupq_n_s32(0);
            let mut u_hi = vdupq_n_s32(0);
            let mut t_lo = vdupq_n_s32(0);
            let mut t_hi = vdupq_n_s32(0);
            let mut i = 0;
            while i < N {
                let u = vminq_s16(vmaxq_s16(vld1q_s16(us_acc.as_ptr().add(i)), zero), qa_v);
                let wu = vld1q_s16(l2_us.as_ptr().add(i));
                let u_l16 = vget_low_s16(u);
                let u_h16 = vget_high_s16(u);
                u_lo = vmlaq_s32(u_lo, vmull_s16(u_l16, vget_low_s16(wu)), vmovl_s16(u_l16));
                u_hi = vmlaq_s32(u_hi, vmull_s16(u_h16, vget_high_s16(wu)), vmovl_s16(u_h16));

                let t = vminq_s16(vmaxq_s16(vld1q_s16(them_acc.as_ptr().add(i)), zero), qa_v);
                let wt = vld1q_s16(l2_them.as_ptr().add(i));
                let t_l16 = vget_low_s16(t);
                let t_h16 = vget_high_s16(t);
                t_lo = vmlaq_s32(t_lo, vmull_s16(t_l16, vget_low_s16(wt)), vmovl_s16(t_l16));
                t_hi = vmlaq_s32(t_hi, vmull_s16(t_h16, vget_high_s16(wt)), vmovl_s16(t_h16));

                i += 8;
            }
            let combined = vaddq_s64(
                vaddq_s64(vpaddlq_s32(u_lo), vpaddlq_s32(u_hi)),
                vaddq_s64(vpaddlq_s32(t_lo), vpaddlq_s32(t_hi)),
            );
            let mut lanes = [0i64; 2];
            vst1q_s64(lanes.as_mut_ptr(), combined);
            lanes[0] + lanes[1]
        } else {
            let mut acc64_0 = vdupq_n_s64(0);
            let mut acc64_1 = vdupq_n_s64(0);
            let mut acc64_2 = vdupq_n_s64(0);
            let mut acc64_3 = vdupq_n_s64(0);
            let mut i = 0;
            while i < N {
                (acc64_0, acc64_1) = neon_mac_screlu(
                    acc64_0,
                    acc64_1,
                    us_acc.as_ptr().add(i),
                    l2_us.as_ptr().add(i),
                    zero,
                    qa_v,
                );
                (acc64_2, acc64_3) = neon_mac_screlu(
                    acc64_2,
                    acc64_3,
                    them_acc.as_ptr().add(i),
                    l2_them.as_ptr().add(i),
                    zero,
                    qa_v,
                );
                (acc64_0, acc64_1) = neon_mac_screlu(
                    acc64_0,
                    acc64_1,
                    us_acc.as_ptr().add(i + 8),
                    l2_us.as_ptr().add(i + 8),
                    zero,
                    qa_v,
                );
                (acc64_2, acc64_3) = neon_mac_screlu(
                    acc64_2,
                    acc64_3,
                    them_acc.as_ptr().add(i + 8),
                    l2_them.as_ptr().add(i + 8),
                    zero,
                    qa_v,
                );
                i += 16;
            }
            let combined = vaddq_s64(vaddq_s64(acc64_0, acc64_1), vaddq_s64(acc64_2, acc64_3));
            let mut lanes = [0i64; 2];
            vst1q_s64(lanes.as_mut_ptr(), combined);
            lanes[0] + lanes[1]
        };

        let qa64 = qa as i64;
        let qb64 = qb as i64;
        let total = sum / qa64 + (l2_bias as i64);
        ((total * (eval_scale as i64)) / (qa64 * qb64)) as i32
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return unsafe {
                forward_l2_screlu_avx2_n::<N>(
                    us_acc, them_acc, l2_us, l2_them, l2_bias, qa, qb, eval_scale, fits_i32,
                )
            };
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = fits_i32;
        forward_l2_screlu_scalar_n::<N>(
            us_acc, them_acc, l2_us, l2_them, l2_bias, qa, qb, eval_scale,
        )
    }
}

/// Scalar reference `.xqnn` v2/v3 forward pass (`Pairwise Clamp-Mul >> 9 -> L2 i8 dot -> >> 6 -> CReLU||SCReLU >> 7 -> L3 + PSQT / 8128`).
#[allow(clippy::too_many_arguments)]
pub fn forward_deep_scalar_n<const N: usize, const L2: usize>(
    us_acc: &[i16; MAX_L1_SIZE],
    them_acc: &[i16; MAX_L1_SIZE],
    l2_weights: &[[i8; MAX_L1_SIZE]; MAX_V2_L2_OUT],
    l2_bias: &[i32; MAX_V2_L2_OUT],
    l3_weights: &[i16; MAX_V2_L3_IN],
    l3_bias: i32,
    psqt_term: i64,
    qa: i32,
    eval_scale: i32,
) -> i32 {
    let half = N / 2;
    let mut pw = [0i8; MAX_L1_SIZE];
    for i in 0..half {
        let ua = (us_acc[i] as i32).clamp(0, qa);
        let ub = (us_acc[half + i] as i32).clamp(0, qa);
        pw[i] = ((ua * ub) >> 9) as i8;

        let ta = (them_acc[i] as i32).clamp(0, qa);
        let tb = (them_acc[half + i] as i32).clamp(0, qa);
        pw[half + i] = ((ta * tb) >> 9) as i8;
    }

    let mut l3_sum = (l3_bias as i64) + psqt_term;
    for j in 0..L2 {
        let mut dot = l2_bias[j];
        let row = &l2_weights[j];
        for (&p, &w) in pw[..N].iter().zip(row[..N].iter()) {
            dot += (p as i32) * (w as i32);
        }
        let c = (dot >> 6).clamp(0, V2_PW_SCALE);
        l3_sum += (c as i64) * (l3_weights[j] as i64);
        if j + 1 < L2 {
            let s = (c * c) >> 7;
            l3_sum += (s as i64) * (l3_weights[L2 + j] as i64);
        } else {
            l3_sum += ((dot as i64) * (l3_weights[L2 + j] as i64)) >> 6;
        }
    }

    ((l3_sum * (eval_scale as i64)) / (V2_OUT_SCALE as i64)) as i32
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn compress_pairwise_neon<const N: usize>(
    us_acc: &[i16; MAX_L1_SIZE],
    them_acc: &[i16; MAX_L1_SIZE],
    pw: &mut [i8; MAX_L1_SIZE],
    qa: i32,
) {
    use std::arch::aarch64::{
        int16x8_t, vcombine_s8, vdupq_n_s16, vld1q_s16, vmaxq_s16, vminq_s16, vqdmulhq_s16,
        vqmovn_s16, vshlq_n_s16, vst1q_s8,
    };
    let half = N / 2;
    let zero = vdupq_n_s16(0);
    let qa_v = vdupq_n_s16(qa as i16);

    #[inline(always)]
    unsafe fn pack_half(
        src: *const i16,
        half: usize,
        dst: *mut i8,
        zero: int16x8_t,
        qa_v: int16x8_t,
    ) {
        let mut i = 0;
        while i < half {
            let a0 = vminq_s16(vmaxq_s16(vld1q_s16(src.add(i)), zero), qa_v);
            let b0 = vminq_s16(vmaxq_s16(vld1q_s16(src.add(half + i)), zero), qa_v);
            // 2 * (a0 << 6) * b0 >> 16 == (a0 * b0) >> 9 without u16 widening or overflow.
            let p0 = vqdmulhq_s16(vshlq_n_s16::<6>(a0), b0);

            let a1 = vminq_s16(vmaxq_s16(vld1q_s16(src.add(i + 8)), zero), qa_v);
            let b1 = vminq_s16(vmaxq_s16(vld1q_s16(src.add(half + i + 8)), zero), qa_v);
            let p1 = vqdmulhq_s16(vshlq_n_s16::<6>(a1), b1);

            vst1q_s8(dst.add(i), vcombine_s8(vqmovn_s16(p0), vqmovn_s16(p1)));
            i += 16;
        }
    }

    pack_half(us_acc.as_ptr(), half, pw.as_mut_ptr(), zero, qa_v);
    pack_half(
        them_acc.as_ptr(),
        half,
        pw.as_mut_ptr().add(half),
        zero,
        qa_v,
    );
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
unsafe fn forward_deep_aarch64_dotprod_n<const N: usize, const L2: usize>(
    us_acc: &[i16; MAX_L1_SIZE],
    them_acc: &[i16; MAX_L1_SIZE],
    l2_packed: &V2PackedSdotBucket,
    l2_bias: &[i32; MAX_V2_L2_OUT],
    l3_weights: &[i16; MAX_V2_L3_IN],
    l3_bias: i32,
    psqt_term: i64,
    qa: i32,
    eval_scale: i32,
) -> i32 {
    use std::arch::aarch64::{
        int16x8_t, int32x4_t, int8x16_t, vaddq_s32, vcombine_s8, vdotq_laneq_s32, vdupq_n_s16,
        vdupq_n_s32, vgetq_lane_s32, vld1_s16, vld1q_s16, vld1q_s32, vld1q_s8, vmaxq_s16,
        vmaxq_s32, vminq_s16, vminq_s32, vmlaq_s32, vmovl_s16, vmulq_s32, vqdmulhq_s16, vqmovn_s16,
        vsetq_lane_s32, vshlq_n_s16, vshrq_n_s32, vst1q_s32,
    };

    #[inline(always)]
    unsafe fn compress_16_pairs(
        src: *const i16,
        offset: usize,
        half: usize,
        zero16: int16x8_t,
        qa_v: int16x8_t,
    ) -> int8x16_t {
        let a0 = vminq_s16(vmaxq_s16(vld1q_s16(src.add(offset)), zero16), qa_v);
        let b0 = vminq_s16(vmaxq_s16(vld1q_s16(src.add(half + offset)), zero16), qa_v);
        let p0 = vqdmulhq_s16(vshlq_n_s16::<6>(a0), b0);

        let a1 = vminq_s16(vmaxq_s16(vld1q_s16(src.add(offset + 8)), zero16), qa_v);
        let b1 = vminq_s16(
            vmaxq_s16(vld1q_s16(src.add(half + offset + 8)), zero16),
            qa_v,
        );
        let p1 = vqdmulhq_s16(vshlq_n_s16::<6>(a1), b1);
        vcombine_s8(vqmovn_s16(p0), vqmovn_s16(p1))
    }

    #[inline(always)]
    unsafe fn accum_4_tiles(
        acc0: &mut int32x4_t,
        acc1: &mut int32x4_t,
        acc2: &mut int32x4_t,
        acc3: &mut int32x4_t,
        p: int8x16_t,
        tiles: &[[[i8; 16]; MAX_V2_BLOCKS_4]; 4],
        jb_off: usize,
    ) {
        *acc0 = vdotq_laneq_s32::<0>(*acc0, vld1q_s8(tiles[0][jb_off].as_ptr()), p);
        *acc1 = vdotq_laneq_s32::<0>(*acc1, vld1q_s8(tiles[0][jb_off + 1].as_ptr()), p);
        *acc2 = vdotq_laneq_s32::<0>(*acc2, vld1q_s8(tiles[0][jb_off + 2].as_ptr()), p);
        *acc3 = vdotq_laneq_s32::<0>(*acc3, vld1q_s8(tiles[0][jb_off + 3].as_ptr()), p);

        *acc0 = vdotq_laneq_s32::<1>(*acc0, vld1q_s8(tiles[1][jb_off].as_ptr()), p);
        *acc1 = vdotq_laneq_s32::<1>(*acc1, vld1q_s8(tiles[1][jb_off + 1].as_ptr()), p);
        *acc2 = vdotq_laneq_s32::<1>(*acc2, vld1q_s8(tiles[1][jb_off + 2].as_ptr()), p);
        *acc3 = vdotq_laneq_s32::<1>(*acc3, vld1q_s8(tiles[1][jb_off + 3].as_ptr()), p);

        *acc0 = vdotq_laneq_s32::<2>(*acc0, vld1q_s8(tiles[2][jb_off].as_ptr()), p);
        *acc1 = vdotq_laneq_s32::<2>(*acc1, vld1q_s8(tiles[2][jb_off + 1].as_ptr()), p);
        *acc2 = vdotq_laneq_s32::<2>(*acc2, vld1q_s8(tiles[2][jb_off + 2].as_ptr()), p);
        *acc3 = vdotq_laneq_s32::<2>(*acc3, vld1q_s8(tiles[2][jb_off + 3].as_ptr()), p);

        *acc0 = vdotq_laneq_s32::<3>(*acc0, vld1q_s8(tiles[3][jb_off].as_ptr()), p);
        *acc1 = vdotq_laneq_s32::<3>(*acc1, vld1q_s8(tiles[3][jb_off + 1].as_ptr()), p);
        *acc2 = vdotq_laneq_s32::<3>(*acc2, vld1q_s8(tiles[3][jb_off + 2].as_ptr()), p);
        *acc3 = vdotq_laneq_s32::<3>(*acc3, vld1q_s8(tiles[3][jb_off + 3].as_ptr()), p);
    }

    #[inline(always)]
    unsafe fn accum_l3_block4<const L2_IN: usize>(
        j: usize,
        biased: int32x4_t,
        l3_ptr: *const i16,
        zero32: int32x4_t,
        max_c32: int32x4_t,
        crelu_acc: &mut int32x4_t,
        screlu_acc: &mut int32x4_t,
    ) {
        let c = vminq_s32(vmaxq_s32(vshrq_n_s32::<6>(biased), zero32), max_c32);
        let mut s = vshrq_n_s32::<7>(vmulq_s32(c, c));
        if j + 4 == L2_IN {
            s = vsetq_lane_s32::<3>(0, s);
        }
        let w3_c = vmovl_s16(vld1_s16(l3_ptr.add(j)));
        let w3_s = vmovl_s16(vld1_s16(l3_ptr.add(L2_IN + j)));
        *crelu_acc = vmlaq_s32(*crelu_acc, c, w3_c);
        *screlu_acc = vmlaq_s32(*screlu_acc, s, w3_s);
    }

    let zero16 = vdupq_n_s16(0);
    let qa_v = vdupq_n_s16(qa as i16);
    let mut acc0 = vld1q_s32(l2_bias.as_ptr());
    let mut acc1 = vld1q_s32(l2_bias.as_ptr().add(4));
    let mut acc2 = vld1q_s32(l2_bias.as_ptr().add(8));
    let mut acc3 = vld1q_s32(l2_bias.as_ptr().add(12));
    let mut acc4 = if L2 == 32 {
        vld1q_s32(l2_bias.as_ptr().add(16))
    } else {
        vdupq_n_s32(0)
    };
    let mut acc5 = if L2 == 32 {
        vld1q_s32(l2_bias.as_ptr().add(20))
    } else {
        vdupq_n_s32(0)
    };
    let mut acc6 = if L2 == 32 {
        vld1q_s32(l2_bias.as_ptr().add(24))
    } else {
        vdupq_n_s32(0)
    };
    let mut acc7 = if L2 == 32 {
        vld1q_s32(l2_bias.as_ptr().add(28))
    } else {
        vdupq_n_s32(0)
    };

    let half = N / 2;
    let half_steps = half / 16;
    let us_ptr = us_acc.as_ptr();
    let them_ptr = them_acc.as_ptr();

    for (step, tiles) in l2_packed.iter().enumerate().take(half_steps) {
        let p = compress_16_pairs(us_ptr, step * 16, half, zero16, qa_v);
        accum_4_tiles(&mut acc0, &mut acc1, &mut acc2, &mut acc3, p, tiles, 0);
        if L2 == 32 {
            accum_4_tiles(&mut acc4, &mut acc5, &mut acc6, &mut acc7, p, tiles, 4);
        }
    }
    for (step, tiles) in l2_packed[half_steps..].iter().enumerate().take(half_steps) {
        let p = compress_16_pairs(them_ptr, step * 16, half, zero16, qa_v);
        accum_4_tiles(&mut acc0, &mut acc1, &mut acc2, &mut acc3, p, tiles, 0);
        if L2 == 32 {
            accum_4_tiles(&mut acc4, &mut acc5, &mut acc6, &mut acc7, p, tiles, 4);
        }
    }

    let zero32 = vdupq_n_s32(0);
    let max_c32 = vdupq_n_s32(V2_PW_SCALE);
    let passthrough_last = if L2 == 32 {
        vgetq_lane_s32::<3>(acc7)
    } else {
        vgetq_lane_s32::<3>(acc3)
    };

    let mut crelu_acc = vdupq_n_s32(0);
    let mut screlu_acc = vdupq_n_s32(0);
    let w3_ptr = l3_weights.as_ptr();
    accum_l3_block4::<L2>(
        0,
        acc0,
        w3_ptr,
        zero32,
        max_c32,
        &mut crelu_acc,
        &mut screlu_acc,
    );
    accum_l3_block4::<L2>(
        4,
        acc1,
        w3_ptr,
        zero32,
        max_c32,
        &mut crelu_acc,
        &mut screlu_acc,
    );
    accum_l3_block4::<L2>(
        8,
        acc2,
        w3_ptr,
        zero32,
        max_c32,
        &mut crelu_acc,
        &mut screlu_acc,
    );
    accum_l3_block4::<L2>(
        12,
        acc3,
        w3_ptr,
        zero32,
        max_c32,
        &mut crelu_acc,
        &mut screlu_acc,
    );
    if L2 == 32 {
        accum_l3_block4::<L2>(
            16,
            acc4,
            w3_ptr,
            zero32,
            max_c32,
            &mut crelu_acc,
            &mut screlu_acc,
        );
        accum_l3_block4::<L2>(
            20,
            acc5,
            w3_ptr,
            zero32,
            max_c32,
            &mut crelu_acc,
            &mut screlu_acc,
        );
        accum_l3_block4::<L2>(
            24,
            acc6,
            w3_ptr,
            zero32,
            max_c32,
            &mut crelu_acc,
            &mut screlu_acc,
        );
        accum_l3_block4::<L2>(
            28,
            acc7,
            w3_ptr,
            zero32,
            max_c32,
            &mut crelu_acc,
            &mut screlu_acc,
        );
    }

    let mut lanes = [0i32; 4];
    vst1q_s32(lanes.as_mut_ptr(), vaddq_s32(crelu_acc, screlu_acc));
    let passthrough_term = ((passthrough_last as i64) * (l3_weights[L2 * 2 - 1] as i64)) >> 6;
    let l3_sum = (l3_bias as i64)
        + (lanes[0] as i64)
        + (lanes[1] as i64)
        + (lanes[2] as i64)
        + (lanes[3] as i64)
        + passthrough_term
        + psqt_term;
    ((l3_sum * (eval_scale as i64)) / (V2_OUT_SCALE as i64)) as i32
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn forward_deep_aarch64_neon_n<const N: usize, const L2: usize>(
    us_acc: &[i16; MAX_L1_SIZE],
    them_acc: &[i16; MAX_L1_SIZE],
    l2_weights: &[[i8; MAX_L1_SIZE]; MAX_V2_L2_OUT],
    l2_bias: &[i32; MAX_V2_L2_OUT],
    l3_weights: &[i16; MAX_V2_L3_IN],
    l3_bias: i32,
    psqt_term: i64,
    qa: i32,
    eval_scale: i32,
) -> i32 {
    use std::arch::aarch64::{
        vaddq_s32, vdupq_n_s32, vget_high_s8, vget_low_s8, vgetq_lane_s32, vld1_s16, vld1q_s32,
        vld1q_s8, vmaxq_s32, vminq_s32, vmlaq_s32, vmovl_s16, vmull_s8, vmulq_s32, vpadalq_s16,
        vpaddq_s32, vsetq_lane_s32, vshrq_n_s32, vst1q_s32,
    };

    let mut pw = [0i8; MAX_L1_SIZE];
    compress_pairwise_neon::<N>(us_acc, them_acc, &mut pw, qa);

    let zero32 = vdupq_n_s32(0);
    let max_c32 = vdupq_n_s32(V2_PW_SCALE);
    let mut crelu_acc = vdupq_n_s32(0);
    let mut screlu_acc = vdupq_n_s32(0);
    let mut passthrough_last = 0i32;

    let mut j = 0;
    while j < L2 {
        let mut s0 = vdupq_n_s32(0);
        let mut s1 = vdupq_n_s32(0);
        let mut s2 = vdupq_n_s32(0);
        let mut s3 = vdupq_n_s32(0);

        let w0 = l2_weights[j].as_ptr();
        let w1 = l2_weights[j + 1].as_ptr();
        let w2 = l2_weights[j + 2].as_ptr();
        let w3 = l2_weights[j + 3].as_ptr();
        let p_ptr = pw.as_ptr();

        let mut k = 0;
        while k < N {
            let p = vld1q_s8(p_ptr.add(k));
            let pl = vget_low_s8(p);
            let ph = vget_high_s8(p);
            for (acc, wp) in [(&mut s0, w0), (&mut s1, w1), (&mut s2, w2), (&mut s3, w3)] {
                let w = vld1q_s8(wp.add(k));
                *acc = vpadalq_s16(*acc, vmull_s8(pl, vget_low_s8(w)));
                *acc = vpadalq_s16(*acc, vmull_s8(ph, vget_high_s8(w)));
            }
            k += 16;
        }

        let dots = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
        let biased = vaddq_s32(dots, vld1q_s32(l2_bias.as_ptr().add(j)));
        let c = vminq_s32(vmaxq_s32(vshrq_n_s32::<6>(biased), zero32), max_c32);
        let mut s = vshrq_n_s32::<7>(vmulq_s32(c, c));
        if j + 4 == L2 {
            passthrough_last = vgetq_lane_s32::<3>(biased);
            s = vsetq_lane_s32::<3>(0, s);
        }

        let w3_c = vmovl_s16(vld1_s16(l3_weights.as_ptr().add(j)));
        let w3_s = vmovl_s16(vld1_s16(l3_weights.as_ptr().add(L2 + j)));
        crelu_acc = vmlaq_s32(crelu_acc, c, w3_c);
        screlu_acc = vmlaq_s32(screlu_acc, s, w3_s);
        j += 4;
    }

    let mut lanes = [0i32; 4];
    vst1q_s32(lanes.as_mut_ptr(), vaddq_s32(crelu_acc, screlu_acc));
    let passthrough_term = ((passthrough_last as i64) * (l3_weights[L2 * 2 - 1] as i64)) >> 6;
    let l3_sum = (l3_bias as i64)
        + (lanes[0] as i64)
        + (lanes[1] as i64)
        + (lanes[2] as i64)
        + (lanes[3] as i64)
        + passthrough_term
        + psqt_term;
    ((l3_sum * (eval_scale as i64)) / (V2_OUT_SCALE as i64)) as i32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn forward_deep_avx2_n<const N: usize, const L2: usize>(
    us_acc: &[i16; MAX_L1_SIZE],
    them_acc: &[i16; MAX_L1_SIZE],
    l2_weights: &[[i8; MAX_L1_SIZE]; MAX_V2_L2_OUT],
    l2_bias: &[i32; MAX_V2_L2_OUT],
    l3_weights: &[i16; MAX_V2_L3_IN],
    l3_bias: i32,
    psqt_term: i64,
    qa: i32,
    eval_scale: i32,
) -> i32 {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm256_add_epi32, _mm256_castsi256_si128, _mm256_extracti128_si256,
        _mm256_hadd_epi32, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16,
        _mm256_max_epi16, _mm256_min_epi16, _mm256_mulhi_epu16, _mm256_packus_epi16,
        _mm256_permute4x64_epi64, _mm256_set1_epi16, _mm256_setzero_si256, _mm256_slli_epi16,
        _mm256_storeu_si256, _mm256_testz_si256, _mm_add_epi32, _mm_storeu_si128,
    };

    let half = N / 2;
    let mut pw = [0u8; MAX_L1_SIZE];
    let zero16 = _mm256_setzero_si256();
    let qa_v = _mm256_set1_epi16(qa as i16);

    #[inline(always)]
    unsafe fn pack_half_avx2(
        src: *const i16,
        half: usize,
        dst: *mut u8,
        zero16: __m256i,
        qa_v: __m256i,
    ) {
        let mut i = 0;
        while i < half {
            let a0 = _mm256_min_epi16(
                _mm256_max_epi16(_mm256_loadu_si256(src.add(i).cast::<__m256i>()), zero16),
                qa_v,
            );
            let b0 = _mm256_min_epi16(
                _mm256_max_epi16(
                    _mm256_loadu_si256(src.add(half + i).cast::<__m256i>()),
                    zero16,
                ),
                qa_v,
            );
            let p0 = _mm256_mulhi_epu16(_mm256_slli_epi16::<7>(a0), b0);

            let a1 = _mm256_min_epi16(
                _mm256_max_epi16(
                    _mm256_loadu_si256(src.add(i + 16).cast::<__m256i>()),
                    zero16,
                ),
                qa_v,
            );
            let b1 = _mm256_min_epi16(
                _mm256_max_epi16(
                    _mm256_loadu_si256(src.add(half + i + 16).cast::<__m256i>()),
                    zero16,
                ),
                qa_v,
            );
            let p1 = _mm256_mulhi_epu16(_mm256_slli_epi16::<7>(a1), b1);

            // Reorder 128-bit lane-interleaved packus output into strictly linear byte order.
            let packed = _mm256_packus_epi16(p0, p1);
            let linear = _mm256_permute4x64_epi64::<0xD8>(packed);
            _mm256_storeu_si256(dst.add(i).cast::<__m256i>(), linear);
            i += 32;
        }
    }

    pack_half_avx2(us_acc.as_ptr(), half, pw.as_mut_ptr(), zero16, qa_v);
    pack_half_avx2(
        them_acc.as_ptr(),
        half,
        pw.as_mut_ptr().add(half),
        zero16,
        qa_v,
    );

    let ones16 = _mm256_set1_epi16(1);
    let mut l3_sum = (l3_bias as i64) + psqt_term;
    let mut j = 0;
    while j < L2 {
        let mut s0 = _mm256_setzero_si256();
        let mut s1 = _mm256_setzero_si256();
        let mut s2 = _mm256_setzero_si256();
        let mut s3 = _mm256_setzero_si256();

        let w0 = l2_weights[j].as_ptr();
        let w1 = l2_weights[j + 1].as_ptr();
        let w2 = l2_weights[j + 2].as_ptr();
        let w3 = l2_weights[j + 3].as_ptr();
        let p_ptr = pw.as_ptr();

        let mut k = 0;
        while k < N {
            let p = _mm256_loadu_si256(p_ptr.add(k).cast::<__m256i>());
            if _mm256_testz_si256(p, p) == 0 {
                let m0 = _mm256_maddubs_epi16(p, _mm256_loadu_si256(w0.add(k).cast::<__m256i>()));
                let m1 = _mm256_maddubs_epi16(p, _mm256_loadu_si256(w1.add(k).cast::<__m256i>()));
                let m2 = _mm256_maddubs_epi16(p, _mm256_loadu_si256(w2.add(k).cast::<__m256i>()));
                let m3 = _mm256_maddubs_epi16(p, _mm256_loadu_si256(w3.add(k).cast::<__m256i>()));

                s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(m0, ones16));
                s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(m1, ones16));
                s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(m2, ones16));
                s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(m3, ones16));
            }
            k += 32;
        }

        let h01 = _mm256_hadd_epi32(s0, s1);
        let h23 = _mm256_hadd_epi32(s2, s3);
        let h = _mm256_hadd_epi32(h01, h23);
        let dots_vec = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h));
        let mut dots = [0i32; 4];
        _mm_storeu_si128(dots.as_mut_ptr().cast::<__m128i>(), dots_vec);
        for (m, &dot_val) in dots.iter().enumerate() {
            let idx = j + m;
            let dot = dot_val + l2_bias[idx];
            let c = (dot >> 6).clamp(0, V2_PW_SCALE);
            l3_sum += (c as i64) * (l3_weights[idx] as i64);
            if idx + 1 < L2 {
                let s = (c * c) >> 7;
                l3_sum += (s as i64) * (l3_weights[L2 + idx] as i64);
            } else {
                l3_sum += ((dot as i64) * (l3_weights[L2 + idx] as i64)) >> 6;
            }
        }
        j += 4;
    }

    ((l3_sum * (eval_scale as i64)) / (V2_OUT_SCALE as i64)) as i32
}

/// Hardware-accelerated `.xqnn` v2/v3 forward pass (`aarch64` SDOT / NEON, `x86_64` AVX2, scalar fallback).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn forward_deep_n<const N: usize, const L2: usize>(
    us_acc: &[i16; MAX_L1_SIZE],
    them_acc: &[i16; MAX_L1_SIZE],
    l2_weights: &[[i8; MAX_L1_SIZE]; MAX_V2_L2_OUT],
    l2_packed_sdot: &V2PackedSdotBucket,
    l2_bias: &[i32; MAX_V2_L2_OUT],
    l3_weights: &[i16; MAX_V2_L3_IN],
    l3_bias: i32,
    psqt_term: i64,
    qa: i32,
    eval_scale: i32,
    use_simd_dot: bool,
) -> i32 {
    #[cfg(target_arch = "aarch64")]
    {
        if use_simd_dot {
            return unsafe {
                forward_deep_aarch64_dotprod_n::<N, L2>(
                    us_acc,
                    them_acc,
                    l2_packed_sdot,
                    l2_bias,
                    l3_weights,
                    l3_bias,
                    psqt_term,
                    qa,
                    eval_scale,
                )
            };
        }
        unsafe {
            forward_deep_aarch64_neon_n::<N, L2>(
                us_acc, them_acc, l2_weights, l2_bias, l3_weights, l3_bias, psqt_term, qa,
                eval_scale,
            )
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let _ = l2_packed_sdot;
        if use_simd_dot {
            return unsafe {
                forward_deep_avx2_n::<N, L2>(
                    us_acc, them_acc, l2_weights, l2_bias, l3_weights, l3_bias, psqt_term, qa,
                    eval_scale,
                )
            };
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (use_simd_dot, l2_packed_sdot);
        forward_deep_scalar_n::<N, L2>(
            us_acc, them_acc, l2_weights, l2_bias, l3_weights, l3_bias, psqt_term, qa, eval_scale,
        )
    }
}

struct TuneSample {
    us_feats: Vec<u16>,
    them_feats: Vec<u16>,
    out_bucket: u8,
    target: f32,
}

fn parse_tune_sample(line: &str) -> Option<TuneSample> {
    let parts: Vec<&str> = line.split('|').map(str::trim).collect();
    if parts.len() < 2 {
        return None;
    }
    let pos = Position::from_fen(parts[0]).ok()?;

    let stm_target = if parts.len() >= 3 {
        let red_cp = parts[1].parse::<f64>().ok()?;
        let red_res = parts[2].parse::<f64>().ok()?;
        let stm_cp = if pos.side == Color::Red {
            red_cp
        } else {
            -red_cp
        };
        let stm_res = if pos.side == Color::Red {
            red_res
        } else {
            1.0 - red_res
        };
        let score_wdl = 1.0 / (1.0 + (-stm_cp / EVAL_SCALE as f64).exp());
        (0.75 * score_wdl + 0.25 * stm_res) as f32
    } else {
        let red_res = parts[1].parse::<f64>().ok()?;
        let stm_res = if pos.side == Color::Red {
            red_res
        } else {
            1.0 - red_res
        };
        stm_res as f32
    };

    let us = pos.side;
    let them = us.opposite();
    let (us_b, us_m) = king_bucket_and_mirror(us, pos.king_sq[us.index()]);
    let (them_b, them_m) = king_bucket_and_mirror(them, pos.king_sq[them.index()]);

    let mut us_feats = Vec::with_capacity(32);
    let mut them_feats = Vec::with_capacity(32);
    for sq in pos.occ {
        if let Some(piece) = pos.piece_at(sq) {
            us_feats.push(feature_index(us, us_b, us_m, piece, sq) as u16);
            them_feats.push(feature_index(them, them_b, them_m, piece, sq) as u16);
        }
    }

    Some(TuneSample {
        us_feats,
        them_feats,
        out_bucket: output_bucket_from_pieces(pos.occ.count() as usize) as u8,
        target: stm_target,
    })
}

/// CPU mini-batch AdamW trainer for `.xqnn` v1 HalfKA SCReLU networks (`8` output buckets).
///
/// Accepts `<fen> | <red_cp> | <red_result>` or `<fen> | <red_result>`.
pub fn run_nnue_tune(data_path: &str, epochs: usize, out_path: &str) {
    let file = match File::open(data_path) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("error: failed to open training data '{data_path}': {e}");
            return;
        }
    };
    let reader = BufReader::new(file);
    let mut samples: Vec<TuneSample> = Vec::new();
    for line in reader.lines().map_while(Result::ok) {
        if let Some(sample) = parse_tune_sample(&line) {
            samples.push(sample);
        }
    }

    if samples.is_empty() {
        eprintln!("no valid training samples found in {data_path}");
        return;
    }

    let mut prng = 0x5851_5455_4e45_0001u64;
    let next_f32 = |s: &mut u64, scale: f32| -> f32 {
        *s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        let u = ((z >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    };

    let mut l1_bias = [0.0f32; L1_SIZE];
    let mut l1_w = vec![[0.0f32; L1_SIZE]; NUM_FEATURES];
    for row in &mut l1_w {
        for cell in row.iter_mut() {
            *cell = next_f32(&mut prng, 0.08);
        }
    }
    let mut l2_us = [[0.0f32; L1_SIZE]; NUM_OUTPUT_BUCKETS];
    let mut l2_them = [[0.0f32; L1_SIZE]; NUM_OUTPUT_BUCKETS];
    for ob in 0..NUM_OUTPUT_BUCKETS {
        for i in 0..L1_SIZE {
            l2_us[ob][i] = next_f32(&mut prng, 0.08);
            l2_them[ob][i] = next_f32(&mut prng, 0.08);
        }
    }
    let mut l2_bias = [0.0f32; NUM_OUTPUT_BUCKETS];

    let forward = |sample: &TuneSample,
                   l1b: &[f32; L1_SIZE],
                   l1w: &[[f32; L1_SIZE]],
                   l2u: &[[f32; L1_SIZE]; NUM_OUTPUT_BUCKETS],
                   l2t: &[[f32; L1_SIZE]; NUM_OUTPUT_BUCKETS],
                   b: &[f32; NUM_OUTPUT_BUCKETS]| {
        let ob = sample.out_bucket as usize;
        let mut u_acc = *l1b;
        let mut t_acc = *l1b;
        for &fi in &sample.us_feats {
            let row = &l1w[fi as usize];
            for (dst, &w) in u_acc.iter_mut().zip(row.iter()) {
                *dst += w;
            }
        }
        for &fi in &sample.them_feats {
            let row = &l1w[fi as usize];
            for (dst, &w) in t_acc.iter_mut().zip(row.iter()) {
                *dst += w;
            }
        }
        let mut raw = b[ob];
        let mut u_clamped = [0.0f32; L1_SIZE];
        let mut t_clamped = [0.0f32; L1_SIZE];
        for i in 0..L1_SIZE {
            let uc = u_acc[i].clamp(0.0, 1.0);
            let tc = t_acc[i].clamp(0.0, 1.0);
            u_clamped[i] = uc;
            t_clamped[i] = tc;
            raw += (uc * uc) * l2u[ob][i] + (tc * tc) * l2t[ob][i];
        }
        (raw, u_acc, t_acc, u_clamped, t_clamped)
    };

    let eval_mse = |l1b: &[f32; L1_SIZE],
                    l1w: &[[f32; L1_SIZE]],
                    l2u: &[[f32; L1_SIZE]; NUM_OUTPUT_BUCKETS],
                    l2t: &[[f32; L1_SIZE]; NUM_OUTPUT_BUCKETS],
                    b: &[f32; NUM_OUTPUT_BUCKETS]| {
        let mut sum = 0.0f64;
        for sample in &samples {
            let (raw, _, _, _, _) = forward(sample, l1b, l1w, l2u, l2t, b);
            let pred = 1.0f32 / (1.0f32 + (-raw).exp());
            let diff = (pred - sample.target) as f64;
            sum += diff * diff;
        }
        sum / (samples.len() as f64)
    };

    let init_mse = eval_mse(&l1_bias, &l1_w, &l2_us, &l2_them, &l2_bias);

    let mut m_l1b = [0.0f32; L1_SIZE];
    let mut v_l1b = [0.0f32; L1_SIZE];
    let mut m_l1w = vec![[0.0f32; L1_SIZE]; NUM_FEATURES];
    let mut v_l1w = vec![[0.0f32; L1_SIZE]; NUM_FEATURES];
    let mut m_l2u = [[0.0f32; L1_SIZE]; NUM_OUTPUT_BUCKETS];
    let mut v_l2u = [[0.0f32; L1_SIZE]; NUM_OUTPUT_BUCKETS];
    let mut m_l2t = [[0.0f32; L1_SIZE]; NUM_OUTPUT_BUCKETS];
    let mut v_l2t = [[0.0f32; L1_SIZE]; NUM_OUTPUT_BUCKETS];
    let mut m_b = [0.0f32; NUM_OUTPUT_BUCKETS];
    let mut v_b = [0.0f32; NUM_OUTPUT_BUCKETS];

    let lr = 1e-3f32;
    let wd = 1e-4f32;
    let beta1 = 0.9f32;
    let beta2 = 0.999f32;
    let eps = 1e-8f32;
    let batch_size = 1024usize;
    let mut order: Vec<usize> = (0..samples.len()).collect();
    let mut step = 0i32;

    let mut g_l1w = vec![[0.0f32; L1_SIZE]; NUM_FEATURES];
    let mut touched_flag = vec![0u32; NUM_FEATURES];
    let mut touched_list = Vec::with_capacity(4096);
    let mut stamp = 0u32;

    for _epoch in 0..epochs.max(1) {
        for i in (1..order.len()).rev() {
            prng ^= prng << 13;
            prng ^= prng >> 7;
            prng ^= prng << 17;
            let j = (prng as usize) % (i + 1);
            order.swap(i, j);
        }

        for chunk in order.chunks(batch_size) {
            step += 1;
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                touched_flag.fill(0);
                stamp = 1;
            }
            touched_list.clear();

            let mut g_l1b = [0.0f32; L1_SIZE];
            let mut g_l2u = [[0.0f32; L1_SIZE]; NUM_OUTPUT_BUCKETS];
            let mut g_l2t = [[0.0f32; L1_SIZE]; NUM_OUTPUT_BUCKETS];
            let mut g_b = [0.0f32; NUM_OUTPUT_BUCKETS];
            let inv_bs = 1.0f32 / (chunk.len() as f32);

            for &idx in chunk {
                let sample = &samples[idx];
                let ob = sample.out_bucket as usize;
                let (raw, u_acc, t_acc, u_c, t_c) =
                    forward(sample, &l1_bias, &l1_w, &l2_us, &l2_them, &l2_bias);
                let pred = 1.0f32 / (1.0f32 + (-raw).exp());
                let d_raw = 2.0f32 * (pred - sample.target) * pred * (1.0f32 - pred) * inv_bs;
                g_b[ob] += d_raw;

                let mut d_u = [0.0f32; L1_SIZE];
                let mut d_t = [0.0f32; L1_SIZE];
                for i in 0..L1_SIZE {
                    g_l2u[ob][i] += d_raw * u_c[i] * u_c[i];
                    g_l2t[ob][i] += d_raw * t_c[i] * t_c[i];
                    if u_acc[i] > 0.0 && u_acc[i] < 1.0 {
                        let du = d_raw * l2_us[ob][i] * (2.0 * u_c[i]);
                        d_u[i] = du;
                        g_l1b[i] += du;
                    }
                    if t_acc[i] > 0.0 && t_acc[i] < 1.0 {
                        let dt = d_raw * l2_them[ob][i] * (2.0 * t_c[i]);
                        d_t[i] = dt;
                        g_l1b[i] += dt;
                    }
                }

                for &fi in &sample.us_feats {
                    let f = fi as usize;
                    if touched_flag[f] != stamp {
                        touched_flag[f] = stamp;
                        touched_list.push(f);
                        g_l1w[f].fill(0.0);
                    }
                    for (g, &du) in g_l1w[f].iter_mut().zip(d_u.iter()) {
                        *g += du;
                    }
                }
                for &fi in &sample.them_feats {
                    let f = fi as usize;
                    if touched_flag[f] != stamp {
                        touched_flag[f] = stamp;
                        touched_list.push(f);
                        g_l1w[f].fill(0.0);
                    }
                    for (g, &dt) in g_l1w[f].iter_mut().zip(d_t.iter()) {
                        *g += dt;
                    }
                }
            }

            let bc1 = 1.0f32 - beta1.powi(step);
            let bc2 = 1.0f32 - beta2.powi(step);
            for ob in 0..NUM_OUTPUT_BUCKETS {
                for i in 0..L1_SIZE {
                    let gu = g_l2u[ob][i];
                    m_l2u[ob][i] = beta1 * m_l2u[ob][i] + (1.0 - beta1) * gu;
                    v_l2u[ob][i] = beta2 * v_l2u[ob][i] + (1.0 - beta2) * gu * gu;
                    l2_us[ob][i] = (l2_us[ob][i] * (1.0 - lr * wd)
                        - lr * (m_l2u[ob][i] / bc1) / ((v_l2u[ob][i] / bc2).sqrt() + eps))
                        .clamp(-400.0, 400.0);

                    let gt = g_l2t[ob][i];
                    m_l2t[ob][i] = beta1 * m_l2t[ob][i] + (1.0 - beta1) * gt;
                    v_l2t[ob][i] = beta2 * v_l2t[ob][i] + (1.0 - beta2) * gt * gt;
                    l2_them[ob][i] = (l2_them[ob][i] * (1.0 - lr * wd)
                        - lr * (m_l2t[ob][i] / bc1) / ((v_l2t[ob][i] / bc2).sqrt() + eps))
                        .clamp(-400.0, 400.0);
                }
                m_b[ob] = beta1 * m_b[ob] + (1.0 - beta1) * g_b[ob];
                v_b[ob] = beta2 * v_b[ob] + (1.0 - beta2) * g_b[ob] * g_b[ob];
                l2_bias[ob] -= lr * (m_b[ob] / bc1) / ((v_b[ob] / bc2).sqrt() + eps);
            }

            for i in 0..L1_SIZE {
                let gb = g_l1b[i];
                m_l1b[i] = beta1 * m_l1b[i] + (1.0 - beta1) * gb;
                v_l1b[i] = beta2 * v_l1b[i] + (1.0 - beta2) * gb * gb;
                l1_bias[i] = (l1_bias[i] * (1.0 - lr * wd)
                    - lr * (m_l1b[i] / bc1) / ((v_l1b[i] / bc2).sqrt() + eps))
                    .clamp(-120.0, 120.0);
            }

            for &f in &touched_list {
                for i in 0..L1_SIZE {
                    let g = g_l1w[f][i];
                    m_l1w[f][i] = beta1 * m_l1w[f][i] + (1.0 - beta1) * g;
                    v_l1w[f][i] = beta2 * v_l1w[f][i] + (1.0 - beta2) * g * g;
                    l1_w[f][i] = (l1_w[f][i] * (1.0 - lr * wd)
                        - lr * (m_l1w[f][i] / bc1) / ((v_l1w[f][i] / bc2).sqrt() + eps))
                        .clamp(-120.0, 120.0);
                }
            }
        }
    }

    let final_mse = eval_mse(&l1_bias, &l1_w, &l2_us, &l2_them, &l2_bias);

    let mut weights = NnueWeights::new_zeroed();
    let qa_f = QA as f32;
    let qb_f = QB as f32;
    let qab_f = (QA * QB) as f32;
    for (dst, &src) in weights.l1_bias.iter_mut().zip(l1_bias.iter()) {
        *dst = ((src * qa_f).round() as i32).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
    }
    for ob in 0..NUM_OUTPUT_BUCKETS {
        for i in 0..L1_SIZE {
            weights.l2_us[ob][i] = ((l2_us[ob][i] * qb_f).round() as i32)
                .clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            weights.l2_them[ob][i] = ((l2_them[ob][i] * qb_f).round() as i32)
                .clamp(i16::MIN as i32, i16::MAX as i32)
                as i16;
        }
        weights.l2_bias[ob] = (l2_bias[ob] * qab_f).round() as i32;
    }
    for (dst_row, src_row) in weights.l1_weights.iter_mut().zip(l1_w.iter()) {
        for (d, &s) in dst_row.iter_mut().zip(src_row.iter()) {
            *d = ((s * qa_f).round() as i32).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        }
    }
    weights.l2_fits_i32 = compute_l2_fits_i32(
        weights.l1_size,
        weights.qa,
        &weights.l2_us,
        &weights.l2_them,
    );

    if let Err(e) = weights.save_to_file(out_path) {
        eprintln!("error: failed to save .xqnn file '{out_path}': {e}");
        return;
    }
    println!(
        "tune-nnue v1 done: samples={} epochs={} mse={init_mse:.6}->{final_mse:.6} out={out_path}",
        samples.len(),
        epochs
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nnue_halfka_bucket_and_horizontal_mirror_symmetry() {
        let mut seen_red = [false; NUM_BUCKETS];
        let mut seen_black = [false; NUM_BUCKETS];
        for r in 0..=2u8 {
            for f in 3..=5u8 {
                let (br, mr) = king_bucket_and_mirror(Color::Red, Square::new(f, r).unwrap());
                assert!(br < NUM_BUCKETS);
                assert_eq!(mr, f == 5);
                seen_red[br] = true;

                let (bb, mb) = king_bucket_and_mirror(Color::Black, Square::new(f, 9 - r).unwrap());
                assert_eq!(bb, br);
                assert_eq!(mb, mr);
                seen_black[bb] = true;
            }
        }
        assert!(seen_red.iter().all(|&x| x));
        assert!(seen_black.iter().all(|&x| x));

        // All 8 output buckets are reachable across 2..=32 piece counts.
        let mut seen_out = [false; NUM_OUTPUT_BUCKETS];
        for pc in 2..=32usize {
            let ob = output_bucket_from_pieces(pc);
            assert!(ob < NUM_OUTPUT_BUCKETS);
            seen_out[ob] = true;
        }
        assert!(seen_out.iter().all(|&x| x));

        // Horizontal mirror symmetry: left palace king vs right palace king with mirrored pieces.
        let w = NnueWeights::new_deterministic_test();
        let left = Position::from_fen("3k5/9/1c7/9/3P5/9/9/2N6/9/3K5 w - - 0 1").unwrap();
        let right = Position::from_fen("5k3/9/7c1/9/5P3/9/9/6N2/9/5K3 w - - 0 1").unwrap();
        assert_eq!(w.evaluate_position(&left), w.evaluate_position(&right));

        // Vertical symmetry: Red vs Black rotated 180° (color-swapped + vertical flip).
        let p_red = Position::from_fen("3ak4/9/4b4/9/R3R4/2PP5/9/4C4/9/4K4 w - - 0 1").unwrap();
        let p_black = Position::from_fen("4k4/9/4c4/9/2pp5/r3r4/9/4B4/9/3AK4 b - - 0 1").unwrap();
        assert_eq!(w.evaluate_position(&p_red), w.evaluate_position(&p_black));
    }

    fn check_screlu_parity_for<const N: usize>(extreme: bool) {
        let mut us_acc = [0i16; MAX_L1_SIZE];
        let mut them_acc = [0i16; MAX_L1_SIZE];
        let mut l2_us = [0i16; MAX_L1_SIZE];
        let mut l2_them = [0i16; MAX_L1_SIZE];

        for i in 0..N {
            us_acc[i] = match i % 4 {
                0 => 255,
                1 => -120,
                2 => 340,
                _ => ((i as i16) % 200) - 64,
            };
            them_acc[i] = match i % 3 {
                0 => 255,
                1 => 180,
                _ => -45,
            };
            if extreme {
                l2_us[i] = if i == 0 {
                    i16::MAX
                } else if i == 1 {
                    i16::MIN
                } else if i % 2 == 0 {
                    30_000
                } else {
                    -29_500
                };
                l2_them[i] = if i % 3 == 0 { -30_100 } else { 28_000 };
            } else {
                l2_us[i] = if i % 2 == 0 { 195 } else { -185 };
                l2_them[i] = if i % 3 == 0 { -175 } else { 160 };
            }
        }

        let fits_i32 = compute_l2_fits_i32(
            N,
            QA,
            &[l2_us; NUM_OUTPUT_BUCKETS],
            &[l2_them; NUM_OUTPUT_BUCKETS],
        );
        assert_eq!(fits_i32, !extreme);

        let simd = forward_l2_screlu_n::<N>(
            &us_acc, &them_acc, &l2_us, &l2_them, 2500, QA, QB, EVAL_SCALE, fits_i32,
        );
        let scalar = forward_l2_screlu_scalar_n::<N>(
            &us_acc, &them_acc, &l2_us, &l2_them, 2500, QA, QB, EVAL_SCALE,
        );
        assert_eq!(
            simd, scalar,
            "SCReLU parity failed for N={N} extreme={extreme}"
        );
    }

    #[test]
    fn nnue_screlu_simd_matches_scalar_exact() {
        check_screlu_parity_for::<256>(false);
        check_screlu_parity_for::<256>(true);
        check_screlu_parity_for::<384>(false);
        check_screlu_parity_for::<512>(false);
        check_screlu_parity_for::<512>(true);
    }

    fn verify_incremental_and_finny_for_weights(w: &NnueWeights) {
        let mut pos = Position::from_fen("3ak4/9/2p6/9/9/4P4/9/2R6/9/4K4 w - - 0 1").unwrap();
        let mut finny = FinnyTable::new();
        let mut acc = NnueAccumulator::zeroed();
        acc.refresh_perspective_cached(&pos, Color::Red, w, &mut finny);
        acc.refresh_perspective_cached(&pos, Color::Black, w, &mut finny);

        let seq = [
            "c2c7", // Red Rook captures Black Pawn
            "e9f9", // Black King: center -> mirrored right bucket
            "e0d0", // Red King: center -> left bucket
            "f9f8", // Black King: rank 0 -> rank 1 (mirrored)
            "d0d1", // Red King: rank 0 -> rank 1
            "f8e8", // Black King: mirrored right -> center (unmirrors)
            "d1e1", // Red King: left -> center
            "e8e9", // Black King: rank 1 -> rank 0 (revisits cached Finny slot after captures/moves)
            "e1f1", // Red King: center -> mirrored right bucket
            "d9e8", // Black Advisor quiet move
            "c7b7", // Red Rook quiet move
            "e9d9", // Black King: center -> left bucket
            "f1e1", // Red King: mirrored right -> center (revisits cached Finny slot)
        ];

        for mv_str in seq {
            let parsed = crate::types::Move::from_uci(mv_str).unwrap();
            let cap_before = pos.piece_at(parsed.to_sq());
            let mv = pos.apply_uci_move(mv_str).unwrap();
            let moved = pos.history.last().unwrap().moved;

            let mut updated = NnueAccumulator::zeroed();
            for persp in [Color::Red, Color::Black] {
                if moved.kind() == crate::types::PieceKind::King && moved.color() == persp {
                    updated.refresh_perspective_cached(&pos, persp, w, &mut finny);
                } else {
                    updated.apply_non_king_delta_perspective(
                        &acc,
                        persp,
                        moved,
                        mv.from_sq(),
                        mv.to_sq(),
                        cap_before,
                        w,
                    );
                }
            }
            acc = updated;

            let mut fresh = NnueAccumulator::zeroed();
            fresh.refresh(&pos, w);
            assert_eq!(acc, fresh, "incremental/finny drifted after {mv_str}");
        }

        // Verify FinnyTable diff refresh matches full refresh across arbitrary position jumps
        let other = Position::startpos();
        let mut cached_other = NnueAccumulator::zeroed();
        cached_other.refresh_perspective_cached(&other, Color::Red, w, &mut finny);
        cached_other.refresh_perspective_cached(&other, Color::Black, w, &mut finny);
        let mut fresh_other = NnueAccumulator::zeroed();
        fresh_other.refresh(&other, w);
        assert_eq!(cached_other, fresh_other);
    }

    #[test]
    fn nnue_incremental_and_finny_cache_match_refresh_across_king_and_capture_moves() {
        let w = NnueWeights::new_deterministic_test();
        verify_incremental_and_finny_for_weights(&w);
    }

    #[test]
    fn nnue_v1_binary_roundtrip_and_rejects_invalid() {
        let w = NnueWeights::new_deterministic_test();
        let bytes = w.to_bytes();
        assert_eq!(bytes.len(), XQNN_V1_FILE_LEN);
        assert_eq!(bytes.len(), 3_879_500);

        let loaded = NnueWeights::from_bytes(&bytes).expect("valid .xqnn v1 roundtrip");
        assert_eq!(loaded, w);

        let mut corrupted = bytes.clone();
        corrupted[40] ^= 0xff;
        assert!(NnueWeights::from_bytes(&corrupted).is_err());

        let mut wrong_ver = bytes;
        wrong_ver[4] = 2;
        assert!(NnueWeights::from_bytes(&wrong_ver).is_err());

        // Unexpected byte length must be rejected
        let wrong_len = vec![0u8; XQNN_V1_FILE_LEN - 7200];
        assert!(NnueWeights::from_bytes(&wrong_len).is_err());
    }

    #[test]
    fn nnue_v1_l512_roundtrip_and_incremental_finny_parity() {
        let w = NnueWeights::new_deterministic_test_with_l1(512);
        assert_eq!(w.l1_size, 512);
        assert!(w.l2_fits_i32);

        let bytes = w.to_bytes();
        assert_eq!(bytes.len(), xqnn_v1_file_len(512));
        assert_eq!(bytes.len(), 7_758_924);

        let loaded = NnueWeights::from_bytes(&bytes).expect("valid L1=512 .xqnn v1 roundtrip");
        assert_eq!(loaded, w);

        verify_incremental_and_finny_for_weights(&loaded);
    }

    #[test]
    fn nnue_screlu_i32_and_i64_paths_match_scalar_all_widths() {
        for l1 in SUPPORTED_L1_SIZES {
            let mut w = NnueWeights::new_deterministic_test_with_l1(l1);
            assert!(
                w.l2_fits_i32,
                "deterministic test net L1={l1} expected to fit i32"
            );
            w.l2_us[0].fill(i16::MAX);
            assert!(
                !compute_l2_fits_i32(l1, w.qa, &w.l2_us, &w.l2_them),
                "saturated L1={l1} bucket must trigger i64 fallback"
            );
        }

        fn verify_width<const N: usize>(w: &NnueWeights, acc: &NnueAccumulator) {
            let exp = forward_l2_screlu_scalar_n::<N>(
                &acc.v[0],
                &acc.v[1],
                &w.l2_us[7],
                &w.l2_them[7],
                w.l2_bias[7],
                w.qa,
                w.qb,
                w.eval_scale,
            );
            for fits_i32 in [true, false] {
                assert_eq!(
                    forward_l2_screlu_n::<N>(
                        &acc.v[0],
                        &acc.v[1],
                        &w.l2_us[7],
                        &w.l2_them[7],
                        w.l2_bias[7],
                        w.qa,
                        w.qb,
                        w.eval_scale,
                        fits_i32,
                    ),
                    exp
                );
            }
        }

        let pos = Position::startpos();
        let w256 = NnueWeights::new_deterministic_test_with_l1(256);
        let mut acc256 = NnueAccumulator::zeroed();
        acc256.refresh(&pos, &w256);
        verify_width::<256>(&w256, &acc256);

        let w384 = NnueWeights::new_deterministic_test_with_l1(384);
        let mut acc384 = NnueAccumulator::zeroed();
        acc384.refresh(&pos, &w384);
        verify_width::<384>(&w384, &acc384);

        let w512 = NnueWeights::new_deterministic_test_with_l1(512);
        let mut acc512 = NnueAccumulator::zeroed();
        acc512.refresh(&pos, &w512);
        verify_width::<512>(&w512, &acc512);
    }

    fn verify_deep_simd_parity<const N: usize, const L2: usize>(w: &NnueWeights) {
        verify_incremental_and_finny_for_weights(w);

        let head = w.v2_head.as_deref().expect("v2_head");
        let pos = Position::startpos();
        let mut acc_pos = NnueAccumulator::zeroed();
        acc_pos.refresh(&pos, w);

        let mut acc_edge = NnueAccumulator::zeroed();
        for i in 0..N {
            acc_edge.v[0][i] = match i % 5 {
                0 => 0,
                1 => 255,
                2 => -50,
                3 => 340,
                _ => (((i as i32 * 37) % 270) - 20) as i16,
            };
            acc_edge.v[1][i] = match i % 4 {
                0 => 255,
                1 => 255,
                2 => -120,
                _ => (((i as i32 * 53) % 260) - 5) as i16,
            };
        }
        if w.psqt_weights.is_some() {
            for ob in 0..NUM_OUTPUT_BUCKETS {
                acc_edge.psqt[0][ob] = ((ob as i32) - 3) * 14_321 - 777;
                acc_edge.psqt[1][ob] = ((5 - ob as i32) * 11_111) + 444;
            }
        }

        for ob in 0..NUM_OUTPUT_BUCKETS {
            for acc in [&acc_pos, &acc_edge] {
                let psqt_term = if w.psqt_weights.is_some() {
                    ((acc.psqt[0][ob] as i64) - (acc.psqt[1][ob] as i64)) / 2
                } else {
                    0
                };
                let exp = forward_deep_scalar_n::<N, L2>(
                    &acc.v[0],
                    &acc.v[1],
                    &head.l2_weights[ob],
                    &head.l2_bias[ob],
                    &head.l3_weights[ob],
                    head.l3_bias[ob],
                    psqt_term,
                    w.qa,
                    w.eval_scale,
                );
                let got_dispatch = forward_deep_n::<N, L2>(
                    &acc.v[0],
                    &acc.v[1],
                    &head.l2_weights[ob],
                    &head.l2_packed_sdot[ob],
                    &head.l2_bias[ob],
                    &head.l3_weights[ob],
                    head.l3_bias[ob],
                    psqt_term,
                    w.qa,
                    w.eval_scale,
                    w.has_simd_dot,
                );
                assert_eq!(
                    got_dispatch, exp,
                    "deep SIMD dispatch mismatch N={N} L2={L2} ob={ob}"
                );
                #[cfg(target_arch = "aarch64")]
                {
                    let got_neon = unsafe {
                        forward_deep_aarch64_neon_n::<N, L2>(
                            &acc.v[0],
                            &acc.v[1],
                            &head.l2_weights[ob],
                            &head.l2_bias[ob],
                            &head.l3_weights[ob],
                            head.l3_bias[ob],
                            psqt_term,
                            w.qa,
                            w.eval_scale,
                        )
                    };
                    assert_eq!(
                        got_neon, exp,
                        "deep baseline NEON mismatch N={N} L2={L2} ob={ob}"
                    );
                }
            }
        }
    }

    #[test]
    fn xqnn_v2_simd_sdot_avx2_matches_scalar_all_buckets() {
        fn verify_v2_width<const N: usize>(l1: usize) {
            let w = NnueWeights::new_deterministic_test_v2(l1);
            assert_eq!(w.version, XQNN_VERSION_V2);
            assert_eq!(w.l1_size, l1);

            let bytes = w.to_bytes();
            assert_eq!(bytes.len(), xqnn_v2_file_len(l1));
            let loaded = NnueWeights::from_bytes(&bytes).expect("valid .xqnn v2 roundtrip");
            assert_eq!(loaded, w);

            // Corrupt checksum and truncated/mismatched length must fail cleanly
            let mut bad_sum = bytes.clone();
            bad_sum[XQNN_HEADER_LEN] ^= 0xff;
            assert!(NnueWeights::from_bytes(&bad_sum).is_err());
            let truncated = &bytes[..bytes.len() - 32];
            assert!(NnueWeights::from_bytes(truncated).is_err());

            verify_deep_simd_parity::<N, 16>(&loaded);
        }

        verify_v2_width::<384>(384);
        verify_v2_width::<512>(512);
    }

    #[test]
    fn nnue_v3_psqt_incremental_finny_and_simd_parity() {
        fn verify_v3_shape<const N: usize, const L2: usize>(expected_len: usize) {
            let w = NnueWeights::new_deterministic_test_v3(N, L2);
            assert_eq!(w.version, XQNN_VERSION_V3);
            assert_eq!(w.l1_size, N);
            assert_eq!(w.v2_head.as_ref().expect("head").l2_out, L2);
            assert!(w.psqt_weights.is_some());

            let bytes = w.to_bytes();
            assert_eq!(bytes.len(), expected_len);
            assert_eq!(bytes.len(), xqnn_v3_file_len(N, L2));
            let loaded = NnueWeights::from_bytes(&bytes).expect("valid .xqnn v3 roundtrip");
            assert_eq!(loaded, w);

            // Corrupted checksum and invalid l2_out header encoding must fail cleanly.
            let mut bad_sum = bytes.clone();
            bad_sum[XQNN_HEADER_LEN + 17] ^= 0xff;
            assert!(NnueWeights::from_bytes(&bad_sum).is_err());
            assert!(NnueWeights::from_bytes(&bytes[..bytes.len() - 16]).is_err());

            verify_deep_simd_parity::<N, L2>(&loaded);
        }

        verify_v3_shape::<384, 16>(5_978_060);
        verify_v3_shape::<384, 32>(6_028_236);
        verify_v3_shape::<512, 16>(xqnn_v3_file_len(512, 16));
        verify_v3_shape::<512, 32>(xqnn_v3_file_len(512, 32));
    }

    #[test]
    fn nnue_v4_l1024_and_l128_roundtrip_and_nnz_simd_parity() {
        fn verify_v4_shape<const N: usize, const L2: usize>() {
            let w = NnueWeights::new_deterministic_test_v4(N, L2);
            assert_eq!(w.version, XQNN_VERSION_V4);
            assert_eq!(w.l1_size, N);
            assert!(!w.has_small_net());
            let bytes = w.to_bytes();
            assert_eq!(bytes.len(), xqnn_v3_file_len(N, L2));
            let loaded = NnueWeights::from_bytes(&bytes).expect("valid .xqnn v4 roundtrip");
            assert_eq!(loaded, w);
            verify_deep_simd_parity::<N, L2>(&loaded);
        }

        verify_v4_shape::<128, 16>();
        verify_v4_shape::<768, 16>();
        verify_v4_shape::<1024, 16>();
    }

    #[test]
    fn nnue_v4_dual_net_pack_roundtrip_and_lazy_gating() {
        let big = NnueWeights::new_deterministic_test_v4(1024, 16);
        let small = NnueWeights::new_deterministic_test_v4(128, 16);
        let dual = NnueWeights::pack_dual(big, small).expect("pack Dual-Net");
        assert!(dual.has_small_net());
        assert_eq!(dual.l1_size, 1024);
        assert_eq!(dual.small_net().unwrap().l1_size, 128);

        let bytes = dual.to_bytes();
        let loaded = NnueWeights::from_bytes(&bytes).expect("valid .xqnn v4 Dual-Net roundtrip");
        assert_eq!(loaded, dual);
        assert!(loaded.has_small_net());

        // Corrupted tail byte in embedded SmallNet must fail checksum
        let mut corrupted = bytes.clone();
        let idx = corrupted.len() - 12;
        corrupted[idx] ^= 0x5A;
        assert!(NnueWeights::from_bytes(&corrupted).is_err());

        // Verify evaluate_position executes cleanly through Dual-Net lazy gate
        let pos = Position::startpos();
        let _score = loaded.evaluate_position(&pos);
    }
}
