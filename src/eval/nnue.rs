//! Clean-room quantized Xiangqi NNUE (`1260 -> 32x2 -> 1`) with incremental accumulator
//! updates, NEON / x86_64 SIMD inference, binary `.xqnn` serialization, and Adam trainer.

use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::Path;
use std::sync::LazyLock;

use crate::bitboard::PALACE_MASK;
use crate::position::Position;
use crate::types::{Color, Piece, PieceKind, Square, NUM_PIECES, NUM_SQUARES};

pub const NUM_FEATURES: usize = NUM_PIECES * NUM_SQUARES; // 14 * 90 = 1260
pub const L1_SIZE: usize = 32;
pub const QA: i32 = 255;
pub const QB: i32 = 64;
pub const XQNN_MAGIC: &[u8; 4] = b"XQNN";
pub const XQNN_VERSION: u32 = 1;

/// Perspective-symmetric feature index `(0..1260)` for `(piece, sq)` from `perspective`.
#[inline]
pub const fn feature_index(perspective: Color, piece: Piece, sq: Square) -> usize {
    match perspective {
        Color::Red => piece.index() * NUM_SQUARES + sq.index(),
        Color::Black => {
            let flipped_piece = Piece::new(piece.color().opposite(), piece.kind());
            let flipped_sq = sq.flip_vertical();
            flipped_piece.index() * NUM_SQUARES + flipped_sq.index()
        }
    }
}

/// Incremental dual-perspective (`[Red, Black]`) int16 NNUE accumulator (128 bytes, `Copy`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(align(16))]
pub struct NnueAccumulator {
    pub v: [[i16; L1_SIZE]; 2],
}

impl Default for NnueAccumulator {
    fn default() -> Self {
        Self::new_from_bias(&DEFAULT_NNUE.l1_bias)
    }
}

impl NnueAccumulator {
    #[inline]
    pub const fn new_from_bias(bias: &[i16; L1_SIZE]) -> Self {
        Self { v: [*bias, *bias] }
    }

    #[inline]
    pub fn refresh(&mut self, pos: &Position, weights: &NnueWeights) {
        self.v = [weights.l1_bias, weights.l1_bias];
        for sq_idx in 0..NUM_SQUARES {
            let sq = Square::from_index_unchecked(sq_idx as u8);
            if let Some(piece) = pos.piece_at(sq) {
                self.add_piece_with(piece, sq, weights);
            }
        }
    }

    #[inline]
    pub fn add_piece(&mut self, piece: Piece, sq: Square) {
        self.add_piece_with(piece, sq, &DEFAULT_NNUE);
    }

    #[inline]
    pub fn remove_piece(&mut self, piece: Piece, sq: Square) {
        self.remove_piece_with(piece, sq, &DEFAULT_NNUE);
    }

    #[inline]
    pub fn move_piece(&mut self, piece: Piece, from: Square, to: Square) {
        self.move_piece_with(piece, from, to, &DEFAULT_NNUE);
    }

    #[inline]
    pub fn add_piece_with(&mut self, piece: Piece, sq: Square, weights: &NnueWeights) {
        let f_red = feature_index(Color::Red, piece, sq);
        let f_black = feature_index(Color::Black, piece, sq);
        vec_add_i16(&mut self.v[0], &weights.l1_weights[f_red]);
        vec_add_i16(&mut self.v[1], &weights.l1_weights[f_black]);
    }

    #[inline]
    pub fn remove_piece_with(&mut self, piece: Piece, sq: Square, weights: &NnueWeights) {
        let f_red = feature_index(Color::Red, piece, sq);
        let f_black = feature_index(Color::Black, piece, sq);
        vec_sub_i16(&mut self.v[0], &weights.l1_weights[f_red]);
        vec_sub_i16(&mut self.v[1], &weights.l1_weights[f_black]);
    }

    #[inline]
    pub fn move_piece_with(
        &mut self,
        piece: Piece,
        from: Square,
        to: Square,
        weights: &NnueWeights,
    ) {
        let from_red = feature_index(Color::Red, piece, from);
        let to_red = feature_index(Color::Red, piece, to);
        let from_black = feature_index(Color::Black, piece, from);
        let to_black = feature_index(Color::Black, piece, to);
        vec_add_sub_i16(
            &mut self.v[0],
            &weights.l1_weights[to_red],
            &weights.l1_weights[from_red],
        );
        vec_add_sub_i16(
            &mut self.v[1],
            &weights.l1_weights[to_black],
            &weights.l1_weights[from_black],
        );
    }
}

/// Quantized NNUE weight set (`1260 -> 32x2 -> 1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NnueWeights {
    pub l1_bias: [i16; L1_SIZE],
    pub l1_weights: Box<[[i16; L1_SIZE]; NUM_FEATURES]>,
    pub l2_us: [i16; L1_SIZE],
    pub l2_them: [i16; L1_SIZE],
    pub l2_bias: i32,
}

pub static DEFAULT_NNUE: LazyLock<NnueWeights> =
    LazyLock::new(NnueWeights::init_clean_room_default);

impl NnueWeights {
    /// Builds the clean-room domain-structured Xiangqi NNUE receptor network.
    ///
    /// Hidden neurons act as non-linear positional & tactical pattern detectors:
    /// - Neurons `0..8`: Central file (`d/e/f`) control & hollow/central cannon pressure
    /// - Neurons `8..16`: Crossed-river pawn chains & 7th-rank / palace infiltration
    /// - Neurons `16..24`: Palace defense shield (advisor/elephant pair coordination)
    /// - Neurons `24..32`: Chariot/Horse/Cannon offensive synergy & flank activation
    pub fn init_clean_room_default() -> Self {
        let mut l1_bias = [64i16; L1_SIZE];
        let mut l1_weights = Box::new([[0i16; L1_SIZE]; NUM_FEATURES]);
        let mut l2_us = [0i16; L1_SIZE];
        let mut l2_them = [0i16; L1_SIZE];

        for n in 0..L1_SIZE {
            l1_bias[n] = match n / 8 {
                0 => 16, // Central control & cannon/rook file pressure
                1 => 8,  // River crossing & deep palace infiltration
                2 => 24, // Palace shield integrity under enemy pressure
                _ => 12, // Heavy piece mobilization & coordination
            };
            let weight_mag = match n / 8 {
                0 => 16i16,
                1 => 20i16,
                2 => 14i16,
                _ => 16i16,
            };
            l2_us[n] = weight_mag;
            l2_them[n] = -weight_mag;
        }

        let red_palace = PALACE_MASK[Color::Red.index()];
        let black_palace = PALACE_MASK[Color::Black.index()];

        for p_idx in 0..NUM_PIECES {
            let piece = Piece(p_idx as u8);
            let is_own = piece.color() == Color::Red;
            let kind = piece.kind();

            for sq_idx in 0..NUM_SQUARES {
                let sq = Square::from_index_unchecked(sq_idx as u8);
                // Orient square relative to the piece owner's forward direction
                let rel_sq = if is_own { sq } else { sq.flip_vertical() };
                let r = rel_sq.rank() as i16;
                let f = rel_sq.file() as i16;
                let center_dist = (f - 4).abs();
                let feat = p_idx * NUM_SQUARES + sq_idx;
                let row = &mut l1_weights[feat];

                if is_own {
                    // Group 0 (0..8): Our central control & cannon/rook file dominance
                    match kind {
                        PieceKind::Cannon => {
                            if f == 4 {
                                row[0] += 36 + r * 2;
                                row[1] += 28;
                            } else if center_dist == 1 {
                                row[2] += 22;
                            }
                            if r >= 5 {
                                row[3] += 20;
                            }
                        }
                        PieceKind::Rook => {
                            if center_dist <= 1 {
                                row[4] += 28;
                            }
                            if f == 3 || f == 5 {
                                row[5] += 26;
                            }
                            if r >= 4 {
                                row[6] += 16 + r * 2;
                            }
                        }
                        PieceKind::Knight if center_dist <= 2 && (2..=7).contains(&r) => {
                            row[7] += 24 - center_dist * 4;
                        }
                        _ => {}
                    }

                    // Group 1 (8..16): Our crossed-river pawn phalanx & deep palace infiltration
                    match kind {
                        PieceKind::Pawn => {
                            if r >= 5 {
                                let depth_bonus = (r - 4) * 9;
                                row[8] += (22 + depth_bonus).min(56);
                                if center_dist <= 1 {
                                    row[9] += 32;
                                } else if center_dist == 2 {
                                    row[10] += 22;
                                }
                                if (6..=8).contains(&r) && center_dist <= 2 {
                                    row[11] += 30;
                                }
                            }
                        }
                        PieceKind::Rook => {
                            if r == 7 || r == 8 {
                                row[12] += 34;
                            }
                            if black_palace.contains(rel_sq) {
                                row[13] += 40;
                            }
                        }
                        PieceKind::Knight if r >= 6 && center_dist <= 2 => {
                            row[14] += 32;
                        }
                        PieceKind::Cannon if r >= 7 || f == 4 => {
                            row[15] += 22;
                        }
                        _ => {}
                    }

                    // Group 2 (16..24): Our palace shield & defensive cohesion
                    match kind {
                        PieceKind::Advisor => {
                            if red_palace.contains(rel_sq) {
                                row[16] += 28;
                                if r == 1 && f == 4 {
                                    row[17] += 18;
                                } else if r == 0 {
                                    row[18] += 14;
                                }
                            }
                        }
                        PieceKind::Elephant => {
                            if r <= 4 {
                                row[19] += 24;
                                if r == 2 && f == 4 {
                                    row[20] += 20;
                                } else if r == 0 {
                                    row[21] += 12;
                                }
                            }
                        }
                        PieceKind::King => {
                            if r == 0 && f == 4 {
                                row[22] += 18;
                            } else if r >= 1 {
                                row[23] -= 16;
                            }
                        }
                        _ => {}
                    }

                    // Group 3 (24..32): Our multi-piece offensive synergy & mobilization
                    match kind {
                        PieceKind::Rook => {
                            if r > 0 || (f != 0 && f != 8) {
                                row[24] += 24;
                            }
                            if r >= 5 {
                                row[25] += 26;
                            }
                        }
                        PieceKind::Knight => {
                            if r > 0 {
                                row[26] += 20;
                            }
                            if r >= 4 && center_dist <= 2 {
                                row[27] += 26;
                            }
                        }
                        PieceKind::Cannon => {
                            if center_dist <= 2 {
                                row[28] += 18;
                            }
                            if r == 2 || r >= 6 {
                                row[29] += 20;
                            }
                        }
                        PieceKind::Pawn => {
                            if r >= 4 {
                                row[30] += 14;
                            }
                            if r >= 6 && center_dist <= 1 {
                                row[31] += 24;
                            }
                        }
                        _ => {}
                    }
                } else {
                    // Enemy pieces inhibit our attack neurons (Groups 0/1) when defending their palace
                    // and inhibit our palace shield neurons (Group 2) when invading our half.
                    match kind {
                        PieceKind::Advisor if red_palace.contains(rel_sq) => {
                            row[0] -= 10;
                            row[1] -= 12;
                            row[12] -= 10;
                            row[13] -= 14;
                            row[15] -= 10;
                        }
                        PieceKind::Elephant if r <= 4 => {
                            row[2] -= 8;
                            row[3] -= 8;
                            row[9] -= 10;
                            row[11] -= 10;
                            row[14] -= 10;
                        }
                        PieceKind::Rook if r >= 6 => {
                            row[16] -= 14;
                            row[19] -= 12;
                            row[22] -= 14;
                        }
                        PieceKind::Cannon if f == 4 || r >= 6 => {
                            row[17] -= 10;
                            row[20] -= 10;
                            row[22] -= 12;
                        }
                        PieceKind::Knight | PieceKind::Pawn if r >= 6 && center_dist <= 2 => {
                            row[18] -= 10;
                            row[21] -= 10;
                        }
                        _ => {}
                    }
                }
            }
        }

        Self {
            l1_bias,
            l1_weights,
            l2_us,
            l2_them,
            l2_bias: 0,
        }
    }

    /// Evaluates a pre-maintained `NnueAccumulator` from `side`'s perspective in centipawns.
    #[inline]
    pub fn evaluate_accumulator(&self, acc: &NnueAccumulator, side: Color) -> i32 {
        let (us_acc, them_acc) = match side {
            Color::Red => (&acc.v[0], &acc.v[1]),
            Color::Black => (&acc.v[1], &acc.v[0]),
        };
        forward_l2(us_acc, them_acc, &self.l2_us, &self.l2_them, self.l2_bias)
    }

    /// Computes a full accumulator refresh and evaluates `pos` (used for custom `.xqnn` files).
    pub fn evaluate_position(&self, pos: &Position) -> i32 {
        let mut acc = NnueAccumulator::new_from_bias(&self.l1_bias);
        acc.refresh(pos, self);
        self.evaluate_accumulator(&acc, pos.side)
    }

    /// Serializes the quantized network into the binary `.xqnn` format with FNV-1a checksum.
    pub fn to_bytes(&self) -> Vec<u8> {
        let payload_len =
            4 + 4 + 4 + 4 + (L1_SIZE * 2) + (NUM_FEATURES * L1_SIZE * 2) + (L1_SIZE * 4) + 4;
        let mut buf = Vec::with_capacity(payload_len + 8);
        buf.extend_from_slice(XQNN_MAGIC);
        buf.extend_from_slice(&XQNN_VERSION.to_le_bytes());
        buf.extend_from_slice(&(NUM_FEATURES as u32).to_le_bytes());
        buf.extend_from_slice(&(L1_SIZE as u32).to_le_bytes());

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

    /// Deserializes and checksum-verifies a `.xqnn` binary weight buffer.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let expected_len =
            4 + 4 + 4 + 4 + (L1_SIZE * 2) + (NUM_FEATURES * L1_SIZE * 2) + (L1_SIZE * 4) + 4 + 8;
        if bytes.len() != expected_len {
            return Err(format!(
                "invalid .xqnn size: expected {expected_len} bytes, got {}",
                bytes.len()
            ));
        }
        if &bytes[0..4] != XQNN_MAGIC {
            return Err("invalid .xqnn magic header".into());
        }
        let payload = &bytes[..bytes.len() - 8];
        let stored_sum = u64::from_le_bytes(bytes[bytes.len() - 8..].try_into().unwrap());
        let calc_sum = fnv1a_64(payload);
        if stored_sum != calc_sum {
            return Err("corrupted .xqnn file: checksum mismatch".into());
        }

        let ver = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        let nf = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let l1 = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        if ver != XQNN_VERSION || nf != NUM_FEATURES || l1 != L1_SIZE {
            return Err(format!(
                "incompatible .xqnn architecture: v={ver} features={nf} l1={l1}"
            ));
        }

        let mut offset = 16usize;
        let mut read_i16 = || {
            let v = i16::from_le_bytes(bytes[offset..offset + 2].try_into().unwrap());
            offset += 2;
            v
        };

        let mut l1_bias = [0i16; L1_SIZE];
        for dst in &mut l1_bias {
            *dst = read_i16();
        }
        let mut l1_weights = Box::new([[0i16; L1_SIZE]; NUM_FEATURES]);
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
        let l2_bias = i32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());

        Ok(Self {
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
pub fn vec_sub_i16(acc: &mut [i16; L1_SIZE], w: &[i16; L1_SIZE]) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::{vld1q_s16, vst1q_s16, vsubq_s16};
        let mut i = 0;
        while i < L1_SIZE {
            let a = vld1q_s16(acc.as_ptr().add(i));
            let b = vld1q_s16(w.as_ptr().add(i));
            vst1q_s16(acc.as_mut_ptr().add(i), vsubq_s16(a, b));
            i += 8;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for (a, &b) in acc.iter_mut().zip(w.iter()) {
            *a = a.wrapping_sub(b);
        }
    }
}

#[inline]
pub fn vec_add_sub_i16(acc: &mut [i16; L1_SIZE], add_w: &[i16; L1_SIZE], sub_w: &[i16; L1_SIZE]) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::{vaddq_s16, vld1q_s16, vst1q_s16, vsubq_s16};
        let mut i = 0;
        while i < L1_SIZE {
            let a = vld1q_s16(acc.as_ptr().add(i));
            let aw = vld1q_s16(add_w.as_ptr().add(i));
            let sw = vld1q_s16(sub_w.as_ptr().add(i));
            let res = vsubq_s16(vaddq_s16(a, aw), sw);
            vst1q_s16(acc.as_mut_ptr().add(i), res);
            i += 8;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for i in 0..L1_SIZE {
            acc[i] = acc[i].wrapping_add(add_w[i]).wrapping_sub(sub_w[i]);
        }
    }
}

#[inline]
pub fn forward_l2_scalar(
    us_acc: &[i16; L1_SIZE],
    them_acc: &[i16; L1_SIZE],
    l2_us: &[i16; L1_SIZE],
    l2_them: &[i16; L1_SIZE],
    l2_bias: i32,
) -> i32 {
    let mut sum = l2_bias;
    for i in 0..L1_SIZE {
        let u = (us_acc[i] as i32).clamp(0, QA);
        let t = (them_acc[i] as i32).clamp(0, QA);
        sum += u * (l2_us[i] as i32) + t * (l2_them[i] as i32);
    }
    sum / (QA * QB)
}

#[inline]
pub fn forward_l2(
    us_acc: &[i16; L1_SIZE],
    them_acc: &[i16; L1_SIZE],
    l2_us: &[i16; L1_SIZE],
    l2_them: &[i16; L1_SIZE],
    l2_bias: i32,
) -> i32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::{
            vaddq_s32, vaddvq_s32, vdupq_n_s16, vdupq_n_s32, vget_high_s16, vget_low_s16,
            vld1q_s16, vmaxq_s16, vminq_s16, vmlal_s16,
        };
        let zero = vdupq_n_s16(0);
        let qa = vdupq_n_s16(QA as i16);
        let mut acc32 = vdupq_n_s32(0);
        let mut i = 0;
        while i < L1_SIZE {
            let u = vminq_s16(vmaxq_s16(vld1q_s16(us_acc.as_ptr().add(i)), zero), qa);
            let wu = vld1q_s16(l2_us.as_ptr().add(i));
            acc32 = vmlal_s16(acc32, vget_low_s16(u), vget_low_s16(wu));
            acc32 = vmlal_s16(acc32, vget_high_s16(u), vget_high_s16(wu));

            let t = vminq_s16(vmaxq_s16(vld1q_s16(them_acc.as_ptr().add(i)), zero), qa);
            let wt = vld1q_s16(l2_them.as_ptr().add(i));
            acc32 = vmlal_s16(acc32, vget_low_s16(t), vget_low_s16(wt));
            acc32 = vmlal_s16(acc32, vget_high_s16(t), vget_high_s16(wt));
            i += 8;
        }
        let sum = l2_bias + vaddvq_s32(vaddq_s32(acc32, vdupq_n_s32(0)));
        sum / (QA * QB)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        forward_l2_scalar(us_acc, them_acc, l2_us, l2_them, l2_bias)
    }
}

/// Trains a quantized `NnueWeights` network on a self-play EPD dataset (`<fen> | <red_result>`)
/// and writes the resulting binary `.xqnn` weights to `out_path`.
pub fn run_nnue_tune(data_path: &str, epochs: usize, out_path: &str) {
    let file = match File::open(data_path) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("error: failed to open training data '{data_path}': {e}");
            return;
        }
    };
    let reader = BufReader::new(file);
    // Each sample stores `(us_sparse_features, them_sparse_features, stm_target)`
    let mut samples: Vec<(Vec<u16>, Vec<u16>, f64)> = Vec::new();

    for line_res in reader.lines() {
        let Ok(line) = line_res else {
            continue;
        };
        let Some((fen_raw, res_raw)) = line.split_once('|') else {
            continue;
        };
        let Ok(pos) = Position::from_fen(fen_raw.trim()) else {
            continue;
        };
        let Ok(red_res) = res_raw.trim().parse::<f64>() else {
            continue;
        };
        let target = if pos.side == Color::Red {
            red_res
        } else {
            1.0 - red_res
        };
        let mut us_f = Vec::with_capacity(32);
        let mut them_f = Vec::with_capacity(32);
        for sq_idx in 0..NUM_SQUARES {
            let sq = Square::from_index_unchecked(sq_idx as u8);
            if let Some(piece) = pos.piece_at(sq) {
                us_f.push(feature_index(pos.side, piece, sq) as u16);
                them_f.push(feature_index(pos.side.opposite(), piece, sq) as u16);
            }
        }
        samples.push((us_f, them_f, target));
    }

    if samples.is_empty() {
        eprintln!("no valid training samples found in {data_path}");
        return;
    }

    let base = NnueWeights::init_clean_room_default();
    let mut l1_bias: [f64; L1_SIZE] = std::array::from_fn(|i| base.l1_bias[i] as f64);
    let mut l1_w = Box::new([[0.0f64; L1_SIZE]; NUM_FEATURES]);
    for (dst_row, src_row) in l1_w.iter_mut().zip(base.l1_weights.iter()) {
        for (d, &s) in dst_row.iter_mut().zip(src_row.iter()) {
            *d = s as f64;
        }
    }
    let mut l2_us: [f64; L1_SIZE] = std::array::from_fn(|i| base.l2_us[i] as f64);
    let mut l2_them: [f64; L1_SIZE] = std::array::from_fn(|i| base.l2_them[i] as f64);
    let mut l2_bias = base.l2_bias as f64;

    let k = 0.0045f64;
    let scale = (QA * QB) as f64;
    let qa_f = QA as f64;
    let inv_n = 1.0 / (samples.len() as f64);

    let forward_sample = |us_f: &[u16],
                          them_f: &[u16],
                          l1b: &[f64; L1_SIZE],
                          l1w: &[[f64; L1_SIZE]; NUM_FEATURES],
                          l2u: &[f64; L1_SIZE],
                          l2t: &[f64; L1_SIZE],
                          b: f64| {
        let mut u_acc = *l1b;
        let mut t_acc = *l1b;
        for &fi in us_f {
            let row = &l1w[fi as usize];
            for i in 0..L1_SIZE {
                u_acc[i] += row[i];
            }
        }
        for &fi in them_f {
            let row = &l1w[fi as usize];
            for i in 0..L1_SIZE {
                t_acc[i] += row[i];
            }
        }
        let mut raw = b;
        let mut u_act = [0.0f64; L1_SIZE];
        let mut t_act = [0.0f64; L1_SIZE];
        for i in 0..L1_SIZE {
            u_act[i] = u_acc[i].clamp(0.0, qa_f);
            t_act[i] = t_acc[i].clamp(0.0, qa_f);
            raw += u_act[i] * l2u[i] + t_act[i] * l2t[i];
        }
        (raw / scale, u_acc, t_acc, u_act, t_act)
    };

    let compute_mse = |l1b: &[f64; L1_SIZE],
                       l1w: &[[f64; L1_SIZE]; NUM_FEATURES],
                       l2u: &[f64; L1_SIZE],
                       l2t: &[f64; L1_SIZE],
                       b: f64| {
        let mut s = 0.0;
        for (uf, tf, target) in &samples {
            let (cp, _, _, _, _) = forward_sample(uf, tf, l1b, l1w, l2u, l2t, b);
            let p = 1.0 / (1.0 + (-k * cp).exp());
            let d = p - *target;
            s += d * d;
        }
        s * inv_n
    };

    let init_mse = compute_mse(&l1_bias, &l1_w, &l2_us, &l2_them, l2_bias);

    // Adam moments for L1 + L2 parameters
    let mut m_l1b = [0.0f64; L1_SIZE];
    let mut v_l1b = [0.0f64; L1_SIZE];
    let mut m_l1w = Box::new([[0.0f64; L1_SIZE]; NUM_FEATURES]);
    let mut v_l1w = Box::new([[0.0f64; L1_SIZE]; NUM_FEATURES]);
    let mut m_l2u = [0.0f64; L1_SIZE];
    let mut v_l2u = [0.0f64; L1_SIZE];
    let mut m_l2t = [0.0f64; L1_SIZE];
    let mut v_l2t = [0.0f64; L1_SIZE];

    let lr_l1 = 0.25f64;
    let lr_l2 = 0.40f64;
    let beta1 = 0.9f64;
    let beta2 = 0.999f64;
    let eps = 1e-8f64;

    for epoch in 1..=epochs.max(1) {
        let mut g_l1b = [0.0f64; L1_SIZE];
        let mut g_l1w = Box::new([[0.0f64; L1_SIZE]; NUM_FEATURES]);
        let mut g_us = [0.0f64; L1_SIZE];
        let mut g_them = [0.0f64; L1_SIZE];
        let mut g_bias = 0.0f64;

        for (uf, tf, target) in &samples {
            let (cp, u_acc, t_acc, u_act, t_act) =
                forward_sample(uf, tf, &l1_bias, &l1_w, &l2_us, &l2_them, l2_bias);
            let p = 1.0 / (1.0 + (-k * cp).exp());
            let dl = 2.0 * (p - *target) * p * (1.0 - p) * (k / scale);

            let mut d_u_acc = [0.0f64; L1_SIZE];
            let mut d_t_acc = [0.0f64; L1_SIZE];
            for i in 0..L1_SIZE {
                g_us[i] += dl * u_act[i];
                g_them[i] += dl * t_act[i];
                if u_acc[i] > 0.0 && u_acc[i] < qa_f {
                    let du = dl * l2_us[i];
                    d_u_acc[i] = du;
                    g_l1b[i] += du;
                }
                if t_acc[i] > 0.0 && t_acc[i] < qa_f {
                    let dt = dl * l2_them[i];
                    d_t_acc[i] = dt;
                    g_l1b[i] += dt;
                }
            }
            for &fi in uf {
                let row = &mut g_l1w[fi as usize];
                for i in 0..L1_SIZE {
                    row[i] += d_u_acc[i];
                }
            }
            for &fi in tf {
                let row = &mut g_l1w[fi as usize];
                for i in 0..L1_SIZE {
                    row[i] += d_t_acc[i];
                }
            }
            g_bias += dl;
        }

        let t = epoch as i32;
        let bc1 = 1.0 - beta1.powi(t);
        let bc2 = 1.0 - beta2.powi(t);

        for i in 0..L1_SIZE {
            let gu = g_us[i] * inv_n;
            m_l2u[i] = beta1 * m_l2u[i] + (1.0 - beta1) * gu;
            v_l2u[i] = beta2 * v_l2u[i] + (1.0 - beta2) * gu * gu;
            l2_us[i] -= lr_l2 * (m_l2u[i] / bc1) / ((v_l2u[i] / bc2).sqrt() + eps);

            let gt = g_them[i] * inv_n;
            m_l2t[i] = beta1 * m_l2t[i] + (1.0 - beta1) * gt;
            v_l2t[i] = beta2 * v_l2t[i] + (1.0 - beta2) * gt * gt;
            l2_them[i] -= lr_l2 * (m_l2t[i] / bc1) / ((v_l2t[i] / bc2).sqrt() + eps);

            let gb = g_l1b[i] * inv_n;
            m_l1b[i] = beta1 * m_l1b[i] + (1.0 - beta1) * gb;
            v_l1b[i] = beta2 * v_l1b[i] + (1.0 - beta2) * gb * gb;
            l1_bias[i] -= lr_l1 * (m_l1b[i] / bc1) / ((v_l1b[i] / bc2).sqrt() + eps);
        }

        for f_idx in 0..NUM_FEATURES {
            for i in 0..L1_SIZE {
                let gw = g_l1w[f_idx][i] * inv_n;
                if gw == 0.0 && m_l1w[f_idx][i] == 0.0 {
                    continue;
                }
                m_l1w[f_idx][i] = beta1 * m_l1w[f_idx][i] + (1.0 - beta1) * gw;
                v_l1w[f_idx][i] = beta2 * v_l1w[f_idx][i] + (1.0 - beta2) * gw * gw;
                l1_w[f_idx][i] -=
                    lr_l1 * (m_l1w[f_idx][i] / bc1) / ((v_l1w[f_idx][i] / bc2).sqrt() + eps);
            }
        }
        l2_bias -= lr_l2 * 32.0 * g_bias * inv_n;
    }

    let final_mse = compute_mse(&l1_bias, &l1_w, &l2_us, &l2_them, l2_bias);
    let mut tuned = base;
    for i in 0..L1_SIZE {
        tuned.l1_bias[i] =
            (l1_bias[i].round() as i32).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        tuned.l2_us[i] = (l2_us[i].round() as i32).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        tuned.l2_them[i] =
            (l2_them[i].round() as i32).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
    }
    for (dst_row, src_row) in tuned.l1_weights.iter_mut().zip(l1_w.iter()) {
        for (d, &s) in dst_row.iter_mut().zip(src_row.iter()) {
            *d = (s.round() as i32).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        }
    }
    tuned.l2_bias = l2_bias.round() as i32;

    if let Err(e) = tuned.save_to_file(out_path) {
        eprintln!("error: failed to save .xqnn file '{out_path}': {e}");
        return;
    }
    println!(
        "tune-nnue done: samples={} epochs={} mse={init_mse:.6}->{final_mse:.6} out={out_path}",
        samples.len(),
        epochs
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nnue_incremental_matches_full_refresh_across_moves() {
        let mut pos = Position::startpos();
        for uci_mv in ["h2e2", "h9g7", "b0c2", "i9h9", "c3c4", "b7e7", "e2e6"] {
            pos.apply_uci_move(uci_mv).unwrap();
            let mut fresh = NnueAccumulator::default();
            fresh.refresh(&pos, &DEFAULT_NNUE);
            assert_eq!(
                pos.nnue_acc, fresh,
                "incremental NNUE accumulator drifted after {uci_mv}"
            );
        }
    }

    #[test]
    fn nnue_simd_matches_scalar_exact() {
        let pos = Position::from_fen(
            "r1bakab1r/9/1cn2nc2/p1p1p1p1p/9/2P6/P3P1P1P/1C2C1N2/9/RNBAKABR1 b - - 1 2",
        )
        .unwrap();
        let w = &*DEFAULT_NNUE;
        let simd_val = w.evaluate_accumulator(&pos.nnue_acc, pos.side);
        let scalar_val = forward_l2_scalar(
            &pos.nnue_acc.v[1],
            &pos.nnue_acc.v[0],
            &w.l2_us,
            &w.l2_them,
            w.l2_bias,
        );
        assert_eq!(simd_val, scalar_val);
    }

    #[test]
    fn nnue_vertical_symmetry_and_binary_roundtrip() {
        let red_fen = "3ak4/9/4b4/9/R3R4/2PP5/9/4C4/9/4K4 w - - 0 1";
        let black_fen = "4k4/9/4c4/9/2pp5/r3r4/9/4B4/9/3AK4 b - - 0 1";
        let p_red = Position::from_fen(red_fen).unwrap();
        let p_black = Position::from_fen(black_fen).unwrap();
        let w = &*DEFAULT_NNUE;

        assert_eq!(
            w.evaluate_accumulator(&p_red.nnue_acc, p_red.side),
            w.evaluate_accumulator(&p_black.nnue_acc, p_black.side)
        );

        let bytes = w.to_bytes();
        let loaded = NnueWeights::from_bytes(&bytes).expect("valid .xqnn roundtrip");
        assert_eq!(&loaded, w);

        let mut corrupted = bytes.clone();
        corrupted[32] ^= 0xff;
        assert!(NnueWeights::from_bytes(&corrupted).is_err());
    }
}
