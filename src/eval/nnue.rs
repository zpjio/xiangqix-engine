//! Clean-room 6-Bucket King-Bucketed Xiangqi HalfKA NNUE (`7560 -> 256x2 -> 1`)
//! with SCReLU activation, `aarch64` NEON / scalar inference, `.xqnn` v2 serialization,
//! and mini-batch AdamW CPU tuner.

use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::Path;

use crate::position::Position;
use crate::types::{Color, Piece, PieceKind, Square, NUM_PIECES, NUM_SQUARES};

pub const NUM_BUCKETS: usize = 6;
pub const FEATURES_PER_BUCKET: usize = NUM_PIECES * NUM_SQUARES; // 14 * 90 = 1260
pub const NUM_FEATURES: usize = NUM_BUCKETS * FEATURES_PER_BUCKET; // 6 * 1260 = 7560
pub const L1_SIZE: usize = 256;
pub const QA: i32 = 255;
pub const QB: i32 = 64;
pub const EVAL_SCALE: i32 = 400;
pub const XQNN_MAGIC: &[u8; 4] = b"XQNN";
pub const XQNN_VERSION: u32 = 2;

const XQNN_HEADER_LEN: usize = 32;
const XQNN_CHECKSUM_LEN: usize = 8;
pub const XQNN_V2_FILE_LEN: usize = XQNN_HEADER_LEN
    + (L1_SIZE * 2)
    + (NUM_FEATURES * L1_SIZE * 2)
    + (L1_SIZE * 2)
    + (L1_SIZE * 2)
    + 4
    + XQNN_CHECKSUM_LEN;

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

/// Incremental dual-perspective (`[Red, Black]`) int16 HalfKA accumulator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(align(16))]
pub struct NnueAccumulator {
    pub v: [[i16; L1_SIZE]; 2],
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
            v: [[0; L1_SIZE]; 2],
            bucket: [0; 2],
            mirror_h: [false; 2],
        }
    }

    #[inline]
    pub fn refresh_perspective(
        &mut self,
        pos: &Position,
        perspective: Color,
        weights: &NnueWeights,
    ) {
        let p_idx = perspective.index();
        let (bucket, mirror_h) = king_bucket_and_mirror(perspective, pos.king_sq[p_idx]);
        self.bucket[p_idx] = bucket;
        self.mirror_h[p_idx] = mirror_h;
        self.v[p_idx] = weights.l1_bias;

        for sq in pos.occ {
            if let Some(piece) = pos.piece_at(sq) {
                let f = feature_index(perspective, bucket, mirror_h, piece, sq);
                vec_add_i16(&mut self.v[p_idx], &weights.l1_weights[f]);
            }
        }
    }

    #[inline]
    pub fn refresh(&mut self, pos: &Position, weights: &NnueWeights) {
        self.refresh_perspective(pos, Color::Red, weights);
        self.refresh_perspective(pos, Color::Black, weights);
    }

    /// Computes this accumulator from `prev` after `(moved, from -> to, captured)` has been
    /// applied to `pos_after`. Falls back to single-perspective `refresh_perspective` only when
    /// that perspective's King crosses a bucket or horizontal mirror boundary.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn apply_move_from(
        &mut self,
        prev: &Self,
        pos_after: &Position,
        moved: Piece,
        from: Square,
        to: Square,
        captured: Option<Piece>,
        weights: &NnueWeights,
    ) {
        for persp in [Color::Red, Color::Black] {
            let p_idx = persp.index();
            if moved.kind() == PieceKind::King && moved.color() == persp {
                let (nb, nm) = king_bucket_and_mirror(persp, to);
                if nb != prev.bucket[p_idx] || nm != prev.mirror_h[p_idx] {
                    self.refresh_perspective(pos_after, persp, weights);
                    continue;
                }
            }

            let bucket = prev.bucket[p_idx];
            let mirror_h = prev.mirror_h[p_idx];
            self.bucket[p_idx] = bucket;
            self.mirror_h[p_idx] = mirror_h;

            let from_f = feature_index(persp, bucket, mirror_h, moved, from);
            let to_f = feature_index(persp, bucket, mirror_h, moved, to);
            if let Some(cap) = captured {
                let cap_f = feature_index(persp, bucket, mirror_h, cap, to);
                vec_copy_add_sub2_i16(
                    &mut self.v[p_idx],
                    &prev.v[p_idx],
                    &weights.l1_weights[to_f],
                    &weights.l1_weights[from_f],
                    &weights.l1_weights[cap_f],
                );
            } else {
                vec_copy_add_sub_i16(
                    &mut self.v[p_idx],
                    &prev.v[p_idx],
                    &weights.l1_weights[to_f],
                    &weights.l1_weights[from_f],
                );
            }
        }
    }
}

/// Quantized HalfKA SCReLU NNUE weight set (`7560 -> 256x2 -> 1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NnueWeights {
    pub qa: i32,
    pub qb: i32,
    pub eval_scale: i32,
    pub l1_bias: [i16; L1_SIZE],
    pub l1_weights: Box<[[i16; L1_SIZE]; NUM_FEATURES]>,
    pub l2_us: [i16; L1_SIZE],
    pub l2_them: [i16; L1_SIZE],
    pub l2_bias: i32,
}

impl NnueWeights {
    fn alloc_zero_l1_weights() -> Box<[[i16; L1_SIZE]; NUM_FEATURES]> {
        vec![[0i16; L1_SIZE]; NUM_FEATURES]
            .into_boxed_slice()
            .try_into()
            .expect("NUM_FEATURES length")
    }

    pub fn new_zeroed() -> Self {
        Self {
            qa: QA,
            qb: QB,
            eval_scale: EVAL_SCALE,
            l1_bias: [0; L1_SIZE],
            l1_weights: Self::alloc_zero_l1_weights(),
            l2_us: [0; L1_SIZE],
            l2_them: [0; L1_SIZE],
            l2_bias: 0,
        }
    }

    /// Deterministic non-zero weight table for unit/integration tests and benchmarks.
    pub fn new_deterministic_test() -> Self {
        let mut w = Self::new_zeroed();
        let mut seed = 0x5851_4e4e_7632_0001u64;
        let next_i16 = |s: &mut u64, bound: i32| -> i16 {
            *s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = *s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            let span = (bound * 2 + 1) as u64;
            ((z % span) as i32 - bound) as i16
        };

        for b in &mut w.l1_bias {
            *b = 32 + next_i16(&mut seed, 24);
        }
        for row in w.l1_weights.iter_mut() {
            for cell in row.iter_mut() {
                *cell = next_i16(&mut seed, 96);
            }
        }
        for (us, them) in w.l2_us.iter_mut().zip(w.l2_them.iter_mut()) {
            *us = next_i16(&mut seed, 48);
            *them = next_i16(&mut seed, 48);
        }
        w.l2_bias = 128;
        w
    }

    /// Evaluates a pre-maintained `NnueAccumulator` from `side`'s perspective in centipawns.
    #[inline]
    pub fn evaluate_accumulator(&self, acc: &NnueAccumulator, side: Color) -> i32 {
        let (us_acc, them_acc) = match side {
            Color::Red => (&acc.v[0], &acc.v[1]),
            Color::Black => (&acc.v[1], &acc.v[0]),
        };
        forward_l2_screlu(
            us_acc,
            them_acc,
            &self.l2_us,
            &self.l2_them,
            self.l2_bias,
            self.qa,
            self.qb,
            self.eval_scale,
        )
    }

    /// Computes a full accumulator refresh and evaluates `pos` in centipawns.
    pub fn evaluate_position(&self, pos: &Position) -> i32 {
        let mut acc = NnueAccumulator::zeroed();
        acc.refresh(pos, self);
        self.evaluate_accumulator(&acc, pos.side)
    }

    /// Serializes the quantized network into the binary `.xqnn` v2 format with FNV-1a checksum.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(XQNN_V2_FILE_LEN);
        buf.extend_from_slice(XQNN_MAGIC);
        buf.extend_from_slice(&XQNN_VERSION.to_le_bytes());
        buf.extend_from_slice(&(NUM_BUCKETS as u32).to_le_bytes());
        buf.extend_from_slice(&(NUM_FEATURES as u32).to_le_bytes());
        buf.extend_from_slice(&(L1_SIZE as u32).to_le_bytes());
        buf.extend_from_slice(&(self.qa as u32).to_le_bytes());
        buf.extend_from_slice(&(self.qb as u32).to_le_bytes());
        buf.extend_from_slice(&(self.eval_scale as u32).to_le_bytes());

        for &b in &self.l1_bias {
            buf.extend_from_slice(&b.to_le_bytes());
        }
        for row in self.l1_weights.iter() {
            for &w in row {
                buf.extend_from_slice(&w.to_le_bytes());
            }
        }
        for &w in &self.l2_us {
            buf.extend_from_slice(&w.to_le_bytes());
        }
        for &w in &self.l2_them {
            buf.extend_from_slice(&w.to_le_bytes());
        }
        buf.extend_from_slice(&self.l2_bias.to_le_bytes());

        let checksum = fnv1a_64(&buf);
        buf.extend_from_slice(&checksum.to_le_bytes());
        buf
    }

    /// Deserializes and checksum-verifies a `.xqnn` v2 binary weight buffer.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() != XQNN_V2_FILE_LEN {
            return Err(format!(
                "invalid .xqnn size: expected {XQNN_V2_FILE_LEN} bytes, got {}",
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
        let qa = read_u32(20) as i32;
        let qb = read_u32(24) as i32;
        let eval_scale = read_u32(28) as i32;

        if ver != XQNN_VERSION
            || buckets != NUM_BUCKETS
            || nf != NUM_FEATURES
            || l1 != L1_SIZE
            || !(1..=255).contains(&qa)
            || !(1..=1024).contains(&qb)
            || !(1..=4000).contains(&eval_scale)
        {
            return Err(format!(
                "incompatible .xqnn architecture: v={ver} buckets={buckets} features={nf} l1={l1} qa={qa} qb={qb} scale={eval_scale}"
            ));
        }

        let mut offset = XQNN_HEADER_LEN;
        let mut read_i16 = || {
            let v = i16::from_le_bytes(bytes[offset..offset + 2].try_into().expect("i16 slice"));
            offset += 2;
            v
        };

        let mut l1_bias = [0i16; L1_SIZE];
        for dst in &mut l1_bias {
            *dst = read_i16();
        }
        let mut l1_weights = Self::alloc_zero_l1_weights();
        for row in l1_weights.iter_mut() {
            for dst in row.iter_mut() {
                *dst = read_i16();
            }
        }
        let mut l2_us = [0i16; L1_SIZE];
        for dst in &mut l2_us {
            *dst = read_i16();
        }
        let mut l2_them = [0i16; L1_SIZE];
        for dst in &mut l2_them {
            *dst = read_i16();
        }
        let l2_bias = i32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("l2_bias"));

        Ok(Self {
            qa,
            qb,
            eval_scale,
            l1_bias,
            l1_weights,
            l2_us,
            l2_them,
            l2_bias,
        })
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

#[inline]
pub fn vec_add_i16(acc: &mut [i16; L1_SIZE], w: &[i16; L1_SIZE]) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::{vaddq_s16, vld1q_s16, vst1q_s16};
        let mut i = 0;
        while i < L1_SIZE {
            let a = vld1q_s16(acc.as_ptr().add(i));
            let b = vld1q_s16(w.as_ptr().add(i));
            vst1q_s16(acc.as_mut_ptr().add(i), vaddq_s16(a, b));
            i += 8;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for (a, &b) in acc.iter_mut().zip(w.iter()) {
            *a = a.wrapping_add(b);
        }
    }
}

#[inline]
pub fn vec_copy_add_sub_i16(
    dst: &mut [i16; L1_SIZE],
    src: &[i16; L1_SIZE],
    add_w: &[i16; L1_SIZE],
    sub_w: &[i16; L1_SIZE],
) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::{vaddq_s16, vld1q_s16, vst1q_s16, vsubq_s16};
        let mut i = 0;
        while i < L1_SIZE {
            let s = vld1q_s16(src.as_ptr().add(i));
            let aw = vld1q_s16(add_w.as_ptr().add(i));
            let sw = vld1q_s16(sub_w.as_ptr().add(i));
            vst1q_s16(dst.as_mut_ptr().add(i), vsubq_s16(vaddq_s16(s, aw), sw));
            i += 8;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for i in 0..L1_SIZE {
            dst[i] = src[i].wrapping_add(add_w[i]).wrapping_sub(sub_w[i]);
        }
    }
}

#[inline]
pub fn vec_copy_add_sub2_i16(
    dst: &mut [i16; L1_SIZE],
    src: &[i16; L1_SIZE],
    add_w: &[i16; L1_SIZE],
    sub_w1: &[i16; L1_SIZE],
    sub_w2: &[i16; L1_SIZE],
) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::{vaddq_s16, vld1q_s16, vst1q_s16, vsubq_s16};
        let mut i = 0;
        while i < L1_SIZE {
            let s = vld1q_s16(src.as_ptr().add(i));
            let aw = vld1q_s16(add_w.as_ptr().add(i));
            let sw1 = vld1q_s16(sub_w1.as_ptr().add(i));
            let sw2 = vld1q_s16(sub_w2.as_ptr().add(i));
            let r = vsubq_s16(vsubq_s16(vaddq_s16(s, aw), sw1), sw2);
            vst1q_s16(dst.as_mut_ptr().add(i), r);
            i += 8;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for i in 0..L1_SIZE {
            dst[i] = src[i]
                .wrapping_add(add_w[i])
                .wrapping_sub(sub_w1[i])
                .wrapping_sub(sub_w2[i]);
        }
    }
}

/// Scalar SCReLU forward pass using `i64` accumulation so `u^2 * w` never overflows.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn forward_l2_screlu_scalar(
    us_acc: &[i16; L1_SIZE],
    them_acc: &[i16; L1_SIZE],
    l2_us: &[i16; L1_SIZE],
    l2_them: &[i16; L1_SIZE],
    l2_bias: i32,
    qa: i32,
    qb: i32,
    eval_scale: i32,
) -> i32 {
    let mut sum = 0i64;
    for i in 0..L1_SIZE {
        let u = (us_acc[i] as i32).clamp(0, qa) as i64;
        let t = (them_acc[i] as i32).clamp(0, qa) as i64;
        sum += u * u * (l2_us[i] as i64) + t * t * (l2_them[i] as i64);
    }
    let qa64 = qa as i64;
    let qb64 = qb as i64;
    let total = sum / qa64 + (l2_bias as i64);
    ((total * (eval_scale as i64)) / (qa64 * qb64)) as i32
}

/// Overflow-safe SCReLU forward pass (`aarch64` NEON or scalar fallback).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn forward_l2_screlu(
    us_acc: &[i16; L1_SIZE],
    them_acc: &[i16; L1_SIZE],
    l2_us: &[i16; L1_SIZE],
    l2_them: &[i16; L1_SIZE],
    l2_bias: i32,
    qa: i32,
    qb: i32,
    eval_scale: i32,
) -> i32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::{
            vaddq_s64, vdupq_n_s16, vdupq_n_s64, vget_high_s16, vget_high_s32, vget_low_s16,
            vget_low_s32, vld1q_s16, vmaxq_s16, vminq_s16, vmlal_s32, vmovl_s16, vmull_s16,
            vst1q_s64,
        };
        let zero = vdupq_n_s16(0);
        let qa_v = vdupq_n_s16(qa as i16);
        let mut acc64_a = vdupq_n_s64(0);
        let mut acc64_b = vdupq_n_s64(0);
        let mut i = 0;
        while i < L1_SIZE {
            let u = vminq_s16(vmaxq_s16(vld1q_s16(us_acc.as_ptr().add(i)), zero), qa_v);
            let wu = vld1q_s16(l2_us.as_ptr().add(i));

            let u_lo = vget_low_s16(u);
            let wu_lo = vget_low_s16(wu);
            let uw_lo = vmull_s16(u_lo, wu_lo);
            let u32_lo = vmovl_s16(u_lo);
            acc64_a = vmlal_s32(acc64_a, vget_low_s32(uw_lo), vget_low_s32(u32_lo));
            acc64_b = vmlal_s32(acc64_b, vget_high_s32(uw_lo), vget_high_s32(u32_lo));

            let u_hi = vget_high_s16(u);
            let wu_hi = vget_high_s16(wu);
            let uw_hi = vmull_s16(u_hi, wu_hi);
            let u32_hi = vmovl_s16(u_hi);
            acc64_a = vmlal_s32(acc64_a, vget_low_s32(uw_hi), vget_low_s32(u32_hi));
            acc64_b = vmlal_s32(acc64_b, vget_high_s32(uw_hi), vget_high_s32(u32_hi));

            let t = vminq_s16(vmaxq_s16(vld1q_s16(them_acc.as_ptr().add(i)), zero), qa_v);
            let wt = vld1q_s16(l2_them.as_ptr().add(i));

            let t_lo = vget_low_s16(t);
            let wt_lo = vget_low_s16(wt);
            let tw_lo = vmull_s16(t_lo, wt_lo);
            let t32_lo = vmovl_s16(t_lo);
            acc64_a = vmlal_s32(acc64_a, vget_low_s32(tw_lo), vget_low_s32(t32_lo));
            acc64_b = vmlal_s32(acc64_b, vget_high_s32(tw_lo), vget_high_s32(t32_lo));

            let t_hi = vget_high_s16(t);
            let wt_hi = vget_high_s16(wt);
            let tw_hi = vmull_s16(t_hi, wt_hi);
            let t32_hi = vmovl_s16(t_hi);
            acc64_a = vmlal_s32(acc64_a, vget_low_s32(tw_hi), vget_low_s32(t32_hi));
            acc64_b = vmlal_s32(acc64_b, vget_high_s32(tw_hi), vget_high_s32(t32_hi));

            i += 8;
        }
        let mut lanes = [0i64; 2];
        vst1q_s64(lanes.as_mut_ptr(), vaddq_s64(acc64_a, acc64_b));
        let sum = lanes[0] + lanes[1];
        let qa64 = qa as i64;
        let qb64 = qb as i64;
        let total = sum / qa64 + (l2_bias as i64);
        ((total * (eval_scale as i64)) / (qa64 * qb64)) as i32
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        forward_l2_screlu_scalar(
            us_acc, them_acc, l2_us, l2_them, l2_bias, qa, qb, eval_scale,
        )
    }
}

struct TuneSample {
    us_feats: Vec<u16>,
    them_feats: Vec<u16>,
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
        target: stm_target,
    })
}

/// CPU mini-batch AdamW trainer for `.xqnn` v2 HalfKA SCReLU networks.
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
    let mut l2_us = [0.0f32; L1_SIZE];
    let mut l2_them = [0.0f32; L1_SIZE];
    for i in 0..L1_SIZE {
        l2_us[i] = next_f32(&mut prng, 0.08);
        l2_them[i] = next_f32(&mut prng, 0.08);
    }
    let mut l2_bias = 0.0f32;

    let forward = |sample: &TuneSample,
                   l1b: &[f32; L1_SIZE],
                   l1w: &[[f32; L1_SIZE]],
                   l2u: &[f32; L1_SIZE],
                   l2t: &[f32; L1_SIZE],
                   b: f32| {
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
        let mut raw = b;
        let mut u_clamped = [0.0f32; L1_SIZE];
        let mut t_clamped = [0.0f32; L1_SIZE];
        for i in 0..L1_SIZE {
            let uc = u_acc[i].clamp(0.0, 1.0);
            let tc = t_acc[i].clamp(0.0, 1.0);
            u_clamped[i] = uc;
            t_clamped[i] = tc;
            raw += (uc * uc) * l2u[i] + (tc * tc) * l2t[i];
        }
        (raw, u_acc, t_acc, u_clamped, t_clamped)
    };

    let eval_mse = |l1b: &[f32; L1_SIZE],
                    l1w: &[[f32; L1_SIZE]],
                    l2u: &[f32; L1_SIZE],
                    l2t: &[f32; L1_SIZE],
                    b: f32| {
        let mut sum = 0.0f64;
        for sample in &samples {
            let (raw, _, _, _, _) = forward(sample, l1b, l1w, l2u, l2t, b);
            let pred = 1.0f32 / (1.0f32 + (-raw).exp());
            let diff = (pred - sample.target) as f64;
            sum += diff * diff;
        }
        sum / (samples.len() as f64)
    };

    let init_mse = eval_mse(&l1_bias, &l1_w, &l2_us, &l2_them, l2_bias);

    let mut m_l1b = [0.0f32; L1_SIZE];
    let mut v_l1b = [0.0f32; L1_SIZE];
    let mut m_l1w = vec![[0.0f32; L1_SIZE]; NUM_FEATURES];
    let mut v_l1w = vec![[0.0f32; L1_SIZE]; NUM_FEATURES];
    let mut m_l2u = [0.0f32; L1_SIZE];
    let mut v_l2u = [0.0f32; L1_SIZE];
    let mut m_l2t = [0.0f32; L1_SIZE];
    let mut v_l2t = [0.0f32; L1_SIZE];
    let mut m_b = 0.0f32;
    let mut v_b = 0.0f32;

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
        // Fisher-Yates shuffle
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
            let mut g_l2u = [0.0f32; L1_SIZE];
            let mut g_l2t = [0.0f32; L1_SIZE];
            let mut g_b = 0.0f32;
            let inv_bs = 1.0f32 / (chunk.len() as f32);

            for &idx in chunk {
                let sample = &samples[idx];
                let (raw, u_acc, t_acc, u_c, t_c) =
                    forward(sample, &l1_bias, &l1_w, &l2_us, &l2_them, l2_bias);
                let pred = 1.0f32 / (1.0f32 + (-raw).exp());
                let d_raw = 2.0f32 * (pred - sample.target) * pred * (1.0f32 - pred) * inv_bs;
                g_b += d_raw;

                let mut d_u = [0.0f32; L1_SIZE];
                let mut d_t = [0.0f32; L1_SIZE];
                for i in 0..L1_SIZE {
                    g_l2u[i] += d_raw * u_c[i] * u_c[i];
                    g_l2t[i] += d_raw * t_c[i] * t_c[i];
                    if u_acc[i] > 0.0 && u_acc[i] < 1.0 {
                        let du = d_raw * l2_us[i] * (2.0 * u_c[i]);
                        d_u[i] = du;
                        g_l1b[i] += du;
                    }
                    if t_acc[i] > 0.0 && t_acc[i] < 1.0 {
                        let dt = d_raw * l2_them[i] * (2.0 * t_c[i]);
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
            for i in 0..L1_SIZE {
                m_l2u[i] = beta1 * m_l2u[i] + (1.0 - beta1) * g_l2u[i];
                v_l2u[i] = beta2 * v_l2u[i] + (1.0 - beta2) * g_l2u[i] * g_l2u[i];
                l2_us[i] = (l2_us[i] * (1.0 - lr * wd)
                    - lr * (m_l2u[i] / bc1) / ((v_l2u[i] / bc2).sqrt() + eps))
                    .clamp(-400.0, 400.0);

                m_l2t[i] = beta1 * m_l2t[i] + (1.0 - beta1) * g_l2t[i];
                v_l2t[i] = beta2 * v_l2t[i] + (1.0 - beta2) * g_l2t[i] * g_l2t[i];
                l2_them[i] = (l2_them[i] * (1.0 - lr * wd)
                    - lr * (m_l2t[i] / bc1) / ((v_l2t[i] / bc2).sqrt() + eps))
                    .clamp(-400.0, 400.0);

                m_l1b[i] = beta1 * m_l1b[i] + (1.0 - beta1) * g_l1b[i];
                v_l1b[i] = beta2 * v_l1b[i] + (1.0 - beta2) * g_l1b[i] * g_l1b[i];
                l1_bias[i] = (l1_bias[i] * (1.0 - lr * wd)
                    - lr * (m_l1b[i] / bc1) / ((v_l1b[i] / bc2).sqrt() + eps))
                    .clamp(-120.0, 120.0);
            }
            m_b = beta1 * m_b + (1.0 - beta1) * g_b;
            v_b = beta2 * v_b + (1.0 - beta2) * g_b * g_b;
            l2_bias -= lr * (m_b / bc1) / ((v_b / bc2).sqrt() + eps);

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

    let final_mse = eval_mse(&l1_bias, &l1_w, &l2_us, &l2_them, l2_bias);

    let mut weights = NnueWeights::new_zeroed();
    let qa_f = QA as f32;
    let qb_f = QB as f32;
    let qab_f = (QA * QB) as f32;
    for i in 0..L1_SIZE {
        weights.l1_bias[i] =
            ((l1_bias[i] * qa_f).round() as i32).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        weights.l2_us[i] =
            ((l2_us[i] * qb_f).round() as i32).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        weights.l2_them[i] =
            ((l2_them[i] * qb_f).round() as i32).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
    }
    for (dst_row, src_row) in weights.l1_weights.iter_mut().zip(l1_w.iter()) {
        for (d, &s) in dst_row.iter_mut().zip(src_row.iter()) {
            *d = ((s * qa_f).round() as i32).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        }
    }
    weights.l2_bias = (l2_bias * qab_f).round() as i32;

    if let Err(e) = weights.save_to_file(out_path) {
        eprintln!("error: failed to save .xqnn file '{out_path}': {e}");
        return;
    }
    println!(
        "tune-nnue v2 done: samples={} epochs={} mse={init_mse:.6}->{final_mse:.6} out={out_path}",
        samples.len(),
        epochs
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nnue_halfka_bucket_and_horizontal_mirror_symmetry() {
        // Check all 9 palace squares for both Red and Black map cleanly into 6 buckets.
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

    #[test]
    fn nnue_screlu_simd_matches_scalar_exact() {
        let mut us_acc = [0i16; L1_SIZE];
        let mut them_acc = [0i16; L1_SIZE];
        let mut l2_us = [0i16; L1_SIZE];
        let mut l2_them = [0i16; L1_SIZE];

        // Include boundary/overflow-stress values where `u * w > i16::MAX` (e.g., 255 * 500 = 127500).
        for i in 0..L1_SIZE {
            us_acc[i] = match i % 4 {
                0 => 255,
                1 => -120,
                2 => 340, // above QA (clamped to 255)
                _ => (i as i16) - 64,
            };
            them_acc[i] = match i % 3 {
                0 => 255,
                1 => 180,
                _ => -45,
            };
            l2_us[i] = if i % 2 == 0 { 500 } else { -450 };
            l2_them[i] = if i % 3 == 0 { -520 } else { 410 };
        }

        let simd = forward_l2_screlu(
            &us_acc, &them_acc, &l2_us, &l2_them, 2500, QA, QB, EVAL_SCALE,
        );
        let scalar = forward_l2_screlu_scalar(
            &us_acc, &them_acc, &l2_us, &l2_them, 2500, QA, QB, EVAL_SCALE,
        );
        assert_eq!(simd, scalar);
    }

    #[test]
    fn nnue_incremental_matches_refresh_across_king_and_capture_moves() {
        let w = NnueWeights::new_deterministic_test();
        // Covers capture (`c2c7`), quiet moves (`c7d7`, `d9e8`), and both Kings crossing all bucket
        // and horizontal-mirror boundaries (`e0->d0->d1->e1->f1` and `e9->f9->f8->e8->e9`).
        let mut pos = Position::from_fen("3ak4/9/2p6/9/9/4P4/9/2R6/9/4K4 w - - 0 1").unwrap();
        let mut acc = NnueAccumulator::zeroed();
        acc.refresh(&pos, &w);

        let seq = [
            "c2c7", // Red Rook captures Black Pawn
            "e9f9", // Black King: center -> mirrored right bucket
            "e0d0", // Red King: center -> left bucket
            "f9f8", // Black King: rank 0 -> rank 1 (mirrored)
            "d0d1", // Red King: rank 0 -> rank 1
            "f8e8", // Black King: mirrored right -> center (unmirrors)
            "d1e1", // Red King: left -> center
            "e8e9", // Black King: rank 1 -> rank 0
            "e1f1", // Red King: center -> mirrored right bucket
            "d9e8", // Black Advisor quiet move
            "c7d7", // Red Rook quiet move
        ];

        for mv_str in seq {
            let parsed = crate::types::Move::from_uci(mv_str).unwrap();
            let cap_before = pos.piece_at(parsed.to_sq());
            let mv = pos.apply_uci_move(mv_str).unwrap();
            let moved = pos.history.last().unwrap().moved;

            let mut updated = NnueAccumulator::zeroed();
            updated.apply_move_from(&acc, &pos, moved, mv.from_sq(), mv.to_sq(), cap_before, &w);
            acc = updated;

            let mut fresh = NnueAccumulator::zeroed();
            fresh.refresh(&pos, &w);
            assert_eq!(acc, fresh, "incremental drifted after {mv_str}");
        }
    }

    #[test]
    fn nnue_v2_binary_roundtrip_and_corruption_detection() {
        let w = NnueWeights::new_deterministic_test();
        let bytes = w.to_bytes();
        assert_eq!(bytes.len(), XQNN_V2_FILE_LEN);
        assert_eq!(bytes.len(), 3_872_300);

        let loaded = NnueWeights::from_bytes(&bytes).expect("valid .xqnn v2 roundtrip");
        assert_eq!(loaded, w);

        let mut corrupted = bytes.clone();
        corrupted[40] ^= 0xff;
        assert!(NnueWeights::from_bytes(&corrupted).is_err());

        let mut wrong_ver = bytes;
        wrong_ver[4] = 1;
        assert!(NnueWeights::from_bytes(&wrong_ver).is_err());
    }
}
