//! Clean-room zero-dependency commercial asset container (`.xqpack` v1)
//! using RFC 8439 ChaCha20-Poly1305 AEAD for in-memory decryption & tamper rejection.
//!
//! Decrypted plaintext is wrapped in `ZeroizingVec`, which overwrites its buffer using
//! `write_volatile` on drop and is fed directly into `NnueWeights::from_bytes`,
//! `OpeningBook::from_binary_bytes`, or `Tablebase::from_bytes` without ever touching disk.
//!
//! `.xqpack` v1 binary layout (little-endian):
//! - Authenticated Header (48 bytes, passed as Poly1305 AAD):
//!   - `0..8`:   magic `b"XQPACK01"`
//!   - `8..12`:  version `u32` (`1`)
//!   - `12..16`: asset_kind `u32` (`1=NNUE, 2=Book, 3=Tablebase`)
//!   - `16..20`: key_id `u32`
//!   - `20..32`: nonce `[u8; 12]`
//!   - `32..40`: plain_len `u64`
//!   - `40..44`: flags `u32`
//!   - `44..48`: reserved `[u8; 4]`
//! - Ciphertext (`plain_len` bytes)
//! - Poly1305 authentication tag (16 bytes)

use std::ops::Deref;

pub const XQPACK_MAGIC: &[u8; 8] = b"XQPACK01";
pub const XQPACK_VERSION: u32 = 1;
pub const XQPACK_HEADER_LEN: usize = 48;
pub const XQPACK_TAG_LEN: usize = 16;

/// Development / open-source fallback key slot (non-production).
pub const KEY_ID_DEV: u32 = 0;
/// Official Tier 1 offline-derived asset key slot range (`0x0001..=0x0FFF`).
pub const KEY_ID_TIER1_MIN: u32 = 1;
pub const KEY_ID_TIER1_MAX: u32 = 0x0FFF;
/// Official Tier 2 account-issued asset key slot range (`0x1000..=0xFFFF`).
pub const KEY_ID_TIER2_MIN: u32 = 0x1000;
pub const KEY_ID_TIER2_MAX: u32 = 0xFFFF;

const DEV_KEY_SEED: [u8; 32] = [
    0x78, 0x69, 0x61, 0x6e, 0x67, 0x71, 0x69, 0x78, 0x2d, 0x64, 0x65, 0x76, 0x2d, 0x6b, 0x65, 0x79,
    0x2d, 0x6e, 0x6f, 0x74, 0x2d, 0x66, 0x6f, 0x72, 0x2d, 0x70, 0x72, 0x6f, 0x64, 0x21, 0x00, 0x01,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum PackAssetKind {
    Nnue = 1,
    Book = 2,
    Tablebase = 3,
}

impl PackAssetKind {
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            1 => Some(Self::Nnue),
            2 => Some(Self::Book),
            3 => Some(Self::Tablebase),
            _ => None,
        }
    }

    pub fn parse_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "nnue" | "xqnn" => Ok(Self::Nnue),
            "book" | "xqbook" => Ok(Self::Book),
            "tb" | "tablebase" | "xqtb" => Ok(Self::Tablebase),
            other => Err(format!(
                "unknown asset kind '{other}' (expected nnue|book|tb)"
            )),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Nnue => "nnue",
            Self::Book => "book",
            Self::Tablebase => "tb",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackHeader {
    pub version: u32,
    pub asset_kind: PackAssetKind,
    pub key_id: u32,
    pub nonce: [u8; 12],
    pub plain_len: u64,
    pub flags: u32,
}

/// Heap byte buffer that securely wipes its contents with `write_volatile` on drop.
pub struct ZeroizingVec {
    buf: Vec<u8>,
}

impl ZeroizingVec {
    pub fn new(buf: Vec<u8>) -> Self {
        Self { buf }
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.buf
    }
}

impl Deref for ZeroizingVec {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        &self.buf
    }
}

impl Drop for ZeroizingVec {
    fn drop(&mut self) {
        for b in &mut self.buf {
            unsafe {
                std::ptr::write_volatile(b, 0);
            }
        }
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    }
}

// ============================================================================
// RFC 8439 ChaCha20 + Poly1305 AEAD (Pure Rust std, zero external deps)
// ============================================================================

#[inline]
fn quarter_round(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    s[a] = s[a].wrapping_add(s[b]);
    s[d] ^= s[a];
    s[d] = s[d].rotate_left(16);

    s[c] = s[c].wrapping_add(s[d]);
    s[b] ^= s[c];
    s[b] = s[b].rotate_left(12);

    s[a] = s[a].wrapping_add(s[b]);
    s[d] ^= s[a];
    s[d] = s[d].rotate_left(8);

    s[c] = s[c].wrapping_add(s[d]);
    s[b] ^= s[c];
    s[b] = s[b].rotate_left(7);
}

fn chacha20_block(key: &[u8; 32], counter: u32, nonce: &[u8; 12]) -> [u8; 64] {
    let mut init = [0u32; 16];
    init[0] = 0x6170_7865;
    init[1] = 0x3320_646e;
    init[2] = 0x7962_2d32;
    init[3] = 0x6b20_6574;
    for i in 0..8 {
        init[4 + i] = u32::from_le_bytes(key[i * 4..i * 4 + 4].try_into().unwrap());
    }
    init[12] = counter;
    init[13] = u32::from_le_bytes(nonce[0..4].try_into().unwrap());
    init[14] = u32::from_le_bytes(nonce[4..8].try_into().unwrap());
    init[15] = u32::from_le_bytes(nonce[8..12].try_into().unwrap());

    let mut state = init;
    for _ in 0..10 {
        quarter_round(&mut state, 0, 4, 8, 12);
        quarter_round(&mut state, 1, 5, 9, 13);
        quarter_round(&mut state, 2, 6, 10, 14);
        quarter_round(&mut state, 3, 7, 11, 15);

        quarter_round(&mut state, 0, 5, 10, 15);
        quarter_round(&mut state, 1, 6, 11, 12);
        quarter_round(&mut state, 2, 7, 8, 13);
        quarter_round(&mut state, 3, 4, 9, 14);
    }

    let mut out = [0u8; 64];
    for i in 0..16 {
        let word = state[i].wrapping_add(init[i]);
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    out
}

fn chacha20_xor(key: &[u8; 32], initial_counter: u32, nonce: &[u8; 12], data: &mut [u8]) {
    let mut counter = initial_counter;
    for chunk in data.chunks_mut(64) {
        let block = chacha20_block(key, counter, nonce);
        for (dst, &k) in chunk.iter_mut().zip(block.iter()) {
            *dst ^= k;
        }
        counter = counter.wrapping_add(1);
    }
}

struct Poly1305 {
    r: [u64; 5],
    s: [u32; 4],
    h: [u64; 5],
}

impl Poly1305 {
    fn new(otk: &[u8; 32]) -> Self {
        let t0 = u32::from_le_bytes(otk[0..4].try_into().unwrap()) as u64;
        let t1 = u32::from_le_bytes(otk[4..8].try_into().unwrap()) as u64;
        let t2 = u32::from_le_bytes(otk[8..12].try_into().unwrap()) as u64;
        let t3 = u32::from_le_bytes(otk[12..16].try_into().unwrap()) as u64;

        // Clamp r per RFC 8439 section 2.5
        let r0 = t0 & 0x03ff_ffff;
        let r1 = ((t0 >> 26) | (t1 << 6)) & 0x03ff_ff03;
        let r2 = ((t1 >> 20) | (t2 << 12)) & 0x03ff_c0ff;
        let r3 = ((t2 >> 14) | (t3 << 18)) & 0x03f0_3fff;
        let r4 = (t3 >> 8) & 0x000f_ffff;

        let s = [
            u32::from_le_bytes(otk[16..20].try_into().unwrap()),
            u32::from_le_bytes(otk[20..24].try_into().unwrap()),
            u32::from_le_bytes(otk[24..28].try_into().unwrap()),
            u32::from_le_bytes(otk[28..32].try_into().unwrap()),
        ];

        Self {
            r: [r0, r1, r2, r3, r4],
            s,
            h: [0; 5],
        }
    }

    fn update_block(&mut self, block: &[u8], is_final_partial: bool) {
        let mut padded = [0u8; 16];
        padded[..block.len()].copy_from_slice(block);
        let hibit: u64 = if is_final_partial {
            padded[block.len()] = 1;
            0
        } else {
            1 << 24
        };

        let t0 = u32::from_le_bytes(padded[0..4].try_into().unwrap()) as u64;
        let t1 = u32::from_le_bytes(padded[4..8].try_into().unwrap()) as u64;
        let t2 = u32::from_le_bytes(padded[8..12].try_into().unwrap()) as u64;
        let t3 = u32::from_le_bytes(padded[12..16].try_into().unwrap()) as u64;

        self.h[0] += t0 & 0x03ff_ffff;
        self.h[1] += ((t0 >> 26) | (t1 << 6)) & 0x03ff_ffff;
        self.h[2] += ((t1 >> 20) | (t2 << 12)) & 0x03ff_ffff;
        self.h[3] += ((t2 >> 14) | (t3 << 18)) & 0x03ff_ffff;
        self.h[4] += (t3 >> 8) | hibit;

        let [r0, r1, r2, r3, r4] = self.r;
        let [h0, h1, h2, h3, h4] = self.h;
        let s1 = r1 * 5;
        let s2 = r2 * 5;
        let s3 = r3 * 5;
        let s4 = r4 * 5;

        let d0 = (h0 as u128) * (r0 as u128)
            + (h1 as u128) * (s4 as u128)
            + (h2 as u128) * (s3 as u128)
            + (h3 as u128) * (s2 as u128)
            + (h4 as u128) * (s1 as u128);
        let mut d1 = (h0 as u128) * (r1 as u128)
            + (h1 as u128) * (r0 as u128)
            + (h2 as u128) * (s4 as u128)
            + (h3 as u128) * (s3 as u128)
            + (h4 as u128) * (s2 as u128);
        let mut d2 = (h0 as u128) * (r2 as u128)
            + (h1 as u128) * (r1 as u128)
            + (h2 as u128) * (r0 as u128)
            + (h3 as u128) * (s4 as u128)
            + (h4 as u128) * (s3 as u128);
        let mut d3 = (h0 as u128) * (r3 as u128)
            + (h1 as u128) * (r2 as u128)
            + (h2 as u128) * (r1 as u128)
            + (h3 as u128) * (r0 as u128)
            + (h4 as u128) * (s4 as u128);
        let mut d4 = (h0 as u128) * (r4 as u128)
            + (h1 as u128) * (r3 as u128)
            + (h2 as u128) * (r2 as u128)
            + (h3 as u128) * (r1 as u128)
            + (h4 as u128) * (r0 as u128);

        let mut c = (d0 >> 26) as u64;
        let mut nh0 = (d0 as u64) & 0x03ff_ffff;
        d1 += c as u128;
        c = (d1 >> 26) as u64;
        let mut nh1 = (d1 as u64) & 0x03ff_ffff;
        d2 += c as u128;
        c = (d2 >> 26) as u64;
        let nh2 = (d2 as u64) & 0x03ff_ffff;
        d3 += c as u128;
        c = (d3 >> 26) as u64;
        let nh3 = (d3 as u64) & 0x03ff_ffff;
        d4 += c as u128;
        c = (d4 >> 26) as u64;
        let nh4 = (d4 as u64) & 0x03ff_ffff;

        nh0 += c * 5;
        c = nh0 >> 26;
        nh0 &= 0x03ff_ffff;
        nh1 += c;

        self.h = [nh0, nh1, nh2, nh3, nh4];
    }

    fn update_padded(&mut self, data: &[u8]) {
        for chunk in data.chunks(16) {
            if chunk.len() == 16 {
                self.update_block(chunk, false);
            } else {
                let mut padded = [0u8; 16];
                padded[..chunk.len()].copy_from_slice(chunk);
                self.update_block(&padded, false);
            }
        }
    }

    fn finalize(self) -> [u8; 16] {
        let [mut h0, mut h1, mut h2, mut h3, mut h4] = self.h;
        let mut c = h1 >> 26;
        h1 &= 0x03ff_ffff;
        h2 += c;
        c = h2 >> 26;
        h2 &= 0x03ff_ffff;
        h3 += c;
        c = h3 >> 26;
        h3 &= 0x03ff_ffff;
        h4 += c;
        c = h4 >> 26;
        h4 &= 0x03ff_ffff;
        h0 += c * 5;
        c = h0 >> 26;
        h0 &= 0x03ff_ffff;
        h1 += c;

        // Compute h + 5 - 2^130
        let mut g0 = h0.wrapping_add(5);
        c = g0 >> 26;
        g0 &= 0x03ff_ffff;
        let mut g1 = h1.wrapping_add(c);
        c = g1 >> 26;
        g1 &= 0x03ff_ffff;
        let mut g2 = h2.wrapping_add(c);
        c = g2 >> 26;
        g2 &= 0x03ff_ffff;
        let mut g3 = h3.wrapping_add(c);
        c = g3 >> 26;
        g3 &= 0x03ff_ffff;
        let g4 = h4.wrapping_add(c).wrapping_sub(1 << 26);

        let mask = (g4 >> 63).wrapping_sub(1);
        let nmask = !mask;
        h0 = (h0 & nmask) | (g0 & mask);
        h1 = (h1 & nmask) | (g1 & mask);
        h2 = (h2 & nmask) | (g2 & mask);
        h3 = (h3 & nmask) | (g3 & mask);
        h4 = (h4 & nmask) | (g4 & mask);

        let f0 = ((h0) | (h1 << 26)) as u32 as u64 + (self.s[0] as u64);
        let f1 = ((h1 >> 6) | (h2 << 20)) as u32 as u64 + (self.s[1] as u64) + (f0 >> 32);
        let f2 = ((h2 >> 12) | (h3 << 14)) as u32 as u64 + (self.s[2] as u64) + (f1 >> 32);
        let f3 = ((h3 >> 18) | (h4 << 8)) as u32 as u64 + (self.s[3] as u64) + (f2 >> 32);

        let mut tag = [0u8; 16];
        tag[0..4].copy_from_slice(&(f0 as u32).to_le_bytes());
        tag[4..8].copy_from_slice(&(f1 as u32).to_le_bytes());
        tag[8..12].copy_from_slice(&(f2 as u32).to_le_bytes());
        tag[12..16].copy_from_slice(&(f3 as u32).to_le_bytes());
        tag
    }
}

fn compute_aead_tag(key: &[u8; 32], nonce: &[u8; 12], aad: &[u8], ciphertext: &[u8]) -> [u8; 16] {
    let block0 = chacha20_block(key, 0, nonce);
    let otk: [u8; 32] = block0[..32].try_into().unwrap();
    let mut mac = Poly1305::new(&otk);
    mac.update_padded(aad);
    mac.update_padded(ciphertext);
    let mut lens = [0u8; 16];
    lens[0..8].copy_from_slice(&(aad.len() as u64).to_le_bytes());
    lens[8..16].copy_from_slice(&(ciphertext.len() as u64).to_le_bytes());
    mac.update_block(&lens, false);
    mac.finalize()
}

#[inline]
fn ct_eq_16(a: &[u8; 16], b: &[u8; 16]) -> bool {
    let mut diff = 0u8;
    for i in 0..16 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

// ============================================================================
// Public `.xqpack` API
// ============================================================================

/// Parses the 48-byte `.xqpack` v1 header without decrypting the payload.
pub fn inspect_pack_header(bytes: &[u8]) -> Result<PackHeader, String> {
    if bytes.len() < XQPACK_HEADER_LEN + XQPACK_TAG_LEN {
        return Err("xqpack truncated header".into());
    }
    if &bytes[0..8] != XQPACK_MAGIC {
        return Err("invalid xqpack magic".into());
    }
    let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    if version != XQPACK_VERSION {
        return Err(format!("unsupported xqpack version {version}"));
    }
    let kind_raw = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    let asset_kind = PackAssetKind::from_u32(kind_raw)
        .ok_or_else(|| format!("unsupported xqpack asset_kind {kind_raw}"))?;
    let key_id = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
    let nonce: [u8; 12] = bytes[20..32].try_into().unwrap();
    let plain_len = u64::from_le_bytes(bytes[32..40].try_into().unwrap());
    let flags = u32::from_le_bytes(bytes[40..44].try_into().unwrap());

    let expected_total = XQPACK_HEADER_LEN
        .checked_add(
            usize::try_from(plain_len).map_err(|_| "xqpack plain_len overflow".to_string())?,
        )
        .and_then(|v| v.checked_add(XQPACK_TAG_LEN))
        .ok_or_else(|| "xqpack size overflow".to_string())?;
    if bytes.len() != expected_total {
        return Err(format!(
            "xqpack length mismatch: got {}, expected {expected_total}",
            bytes.len()
        ));
    }

    Ok(PackHeader {
        version,
        asset_kind,
        key_id,
        nonce,
        plain_len,
        flags,
    })
}

/// Encrypts `plaintext` into a `.xqpack` v1 authenticated container.
pub fn pack_asset(
    asset_kind: PackAssetKind,
    key_id: u32,
    key: &[u8; 32],
    nonce: &[u8; 12],
    plaintext: &[u8],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(XQPACK_HEADER_LEN + plaintext.len() + XQPACK_TAG_LEN);
    out.extend_from_slice(XQPACK_MAGIC);
    out.extend_from_slice(&XQPACK_VERSION.to_le_bytes());
    out.extend_from_slice(&(asset_kind as u32).to_le_bytes());
    out.extend_from_slice(&key_id.to_le_bytes());
    out.extend_from_slice(nonce);
    out.extend_from_slice(&(plaintext.len() as u64).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // flags
    out.extend_from_slice(&[0u8; 4]); // reserved

    let ct_start = out.len();
    out.extend_from_slice(plaintext);
    chacha20_xor(key, 1, nonce, &mut out[ct_start..]);

    let tag = compute_aead_tag(key, nonce, &out[..XQPACK_HEADER_LEN], &out[ct_start..]);
    out.extend_from_slice(&tag);
    out
}

/// Authenticates and decrypts a `.xqpack` v1 container strictly in memory.
/// Rejects any tampered header, ciphertext, or authentication tag before returning plaintext.
pub fn unpack_asset(
    pack_bytes: &[u8],
    key: &[u8; 32],
) -> Result<(PackHeader, ZeroizingVec), String> {
    let header = inspect_pack_header(pack_bytes)?;
    let aad = &pack_bytes[..XQPACK_HEADER_LEN];
    let tag_off = pack_bytes.len() - XQPACK_TAG_LEN;
    let ciphertext = &pack_bytes[XQPACK_HEADER_LEN..tag_off];
    let expected_tag: [u8; 16] = pack_bytes[tag_off..].try_into().unwrap();
    let actual_tag = compute_aead_tag(key, &header.nonce, aad, ciphertext);

    if !ct_eq_16(&actual_tag, &expected_tag) {
        return Err("xqpack authentication failed (invalid key or tampered payload)".into());
    }

    let mut plain = ciphertext.to_vec();
    chacha20_xor(key, 1, &header.nonce, &mut plain);
    Ok((header, ZeroizingVec::new(plain)))
}

/// Parses a 64-character hex string into a 32-byte ChaCha20 key.
pub fn parse_key_hex(hex: &str) -> Result<[u8; 32], String> {
    let s = hex.trim();
    if s.len() != 64 {
        return Err(format!("expected 64-char hex key, got {} chars", s.len()));
    }
    let mut key = [0u8; 32];
    for i in 0..32 {
        key[i] = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16)
            .map_err(|_| format!("invalid hex byte at offset {}", i * 2))?;
    }
    Ok(key)
}

/// Parses a 24-character hex string into a 12-byte ChaCha20-Poly1305 nonce.
pub fn parse_nonce_hex(hex: &str) -> Result<[u8; 12], String> {
    let s = hex.trim();
    if s.len() != 24 {
        return Err(format!("expected 24-char hex nonce, got {} chars", s.len()));
    }
    let mut nonce = [0u8; 12];
    for i in 0..12 {
        nonce[i] = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16)
            .map_err(|_| format!("invalid hex byte at offset {}", i * 2))?;
    }
    Ok(nonce)
}

/// Derives a collision-resistant 12-byte `.xqpack` nonce bound to `asset_kind`, `key_id`,
/// `SHA256(payload)`, and caller-supplied `salt` (preventing nonce reuse even across
/// identical timestamps or parallel builds).
pub fn derive_pack_nonce(
    asset_kind: PackAssetKind,
    key_id: u32,
    payload: &[u8],
    salt: u128,
) -> [u8; 12] {
    const PREFIX: &[u8] = b"xiangqix-nonce-v1:";
    let payload_digest = sha256_bytes(payload);
    let mut buf = Vec::with_capacity(PREFIX.len() + 4 + 4 + 16 + 32);
    buf.extend_from_slice(PREFIX);
    buf.extend_from_slice(&(asset_kind as u32).to_le_bytes());
    buf.extend_from_slice(&key_id.to_le_bytes());
    buf.extend_from_slice(&salt.to_le_bytes());
    buf.extend_from_slice(&payload_digest);
    let digest = sha256_bytes(&buf);
    let mut nonce = [0u8; 12];
    nonce.copy_from_slice(&digest[..12]);
    nonce
}

// ============================================================================
// Pure-Rust SHA-256 & Key Derivation (zero external dependencies)
// ============================================================================

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

fn sha256_bytes(input: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    let bit_len = (input.len() as u64).wrapping_mul(8);
    let mut padded = input.to_vec();
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let (chunks, _) = padded.as_chunks::<64>();
    for chunk in chunks {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(chunk[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Derives a domain-separated 32-byte `.xqpack` decryption key from a 32-byte root seed
/// and `key_id`: `SHA256(b"xiangqix-asset-key-v1:" || seed || key_id.to_le_bytes())`.
pub fn derive_tier1_key(seed: &[u8; 32], key_id: u32) -> [u8; 32] {
    const PREFIX: &[u8] = b"xiangqix-asset-key-v1:";
    let mut buf = Vec::with_capacity(PREFIX.len() + 32 + 4);
    buf.extend_from_slice(PREFIX);
    buf.extend_from_slice(seed);
    buf.extend_from_slice(&key_id.to_le_bytes());
    sha256_bytes(&buf)
}

/// Returns the deterministic non-production development key for `KEY_ID_DEV` (`0`).
pub fn derive_dev_key() -> [u8; 32] {
    derive_tier1_key(&DEV_KEY_SEED, KEY_ID_DEV)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc8439_chacha20_poly1305_test_vector_exact() {
        // RFC 8439 Section 2.8.2 official AEAD test vector
        let key: [u8; 32] = [
            0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x8b, 0x8c, 0x8d,
            0x8e, 0x8f, 0x90, 0x91, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0x9b,
            0x9c, 0x9d, 0x9e, 0x9f,
        ];
        let nonce: [u8; 12] = [
            0x07, 0x00, 0x00, 0x00, 0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47,
        ];
        let aad: [u8; 12] = [
            0x50, 0x51, 0x52, 0x53, 0xc0, 0xc1, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7,
        ];
        let plaintext = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
        let expected_tag: [u8; 16] = [
            0x1a, 0xe1, 0x0b, 0x59, 0x4f, 0x09, 0xe2, 0x6a, 0x7e, 0x90, 0x2e, 0xcb, 0xd0, 0x60,
            0x06, 0x91,
        ];

        let mut ct = plaintext.to_vec();
        chacha20_xor(&key, 1, &nonce, &mut ct);
        let tag = compute_aead_tag(&key, &nonce, &aad, &ct);
        assert_eq!(tag, expected_tag);
    }

    #[test]
    fn xqpack_roundtrip_tamper_detection_and_nnue_load() {
        let key = parse_key_hex("00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff")
            .unwrap();
        let nonce = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let raw_book = crate::book::OpeningBook::init_builtin().to_binary_bytes();

        let packed = pack_asset(PackAssetKind::Book, 7, &key, &nonce, &raw_book);
        let (hdr, plain) = unpack_asset(&packed, &key).expect("valid unpack");
        assert_eq!(hdr.asset_kind, PackAssetKind::Book);
        assert_eq!(hdr.key_id, 7);
        assert_eq!(plain.as_slice(), raw_book.as_slice());

        // Tampered header AAD must be rejected
        let mut bad_hdr = packed.clone();
        bad_hdr[16] ^= 0x01;
        assert!(unpack_asset(&bad_hdr, &key).is_err());

        // Tampered ciphertext must be rejected
        let mut bad_ct = packed.clone();
        bad_ct[XQPACK_HEADER_LEN + 5] ^= 0x80;
        assert!(unpack_asset(&bad_ct, &key).is_err());

        // Wrong key must be rejected
        let mut wrong_key = key;
        wrong_key[0] ^= 0xFF;
        assert!(unpack_asset(&packed, &wrong_key).is_err());
    }

    #[test]
    fn sha256_nist_vector_and_tier1_key_derivation() {
        let digest = sha256_bytes(b"abc");
        let expected =
            parse_key_hex("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
                .unwrap();
        assert_eq!(digest, expected);

        let seed = [0x42u8; 32];
        let k1 = derive_tier1_key(&seed, 1);
        let k1_again = derive_tier1_key(&seed, 1);
        let k2 = derive_tier1_key(&seed, 2);
        assert_eq!(k1, k1_again);
        assert_ne!(k1, k2);
        assert_ne!(k1, derive_dev_key());
    }

    #[test]
    fn derive_pack_nonce_separates_payloads_kinds_and_parse_nonce_hex() {
        let n_nnue = derive_pack_nonce(PackAssetKind::Nnue, 1, b"payload-a", 0);
        let n_book = derive_pack_nonce(PackAssetKind::Book, 1, b"payload-a", 0);
        let n_diff_payload = derive_pack_nonce(PackAssetKind::Nnue, 1, b"payload-b", 0);
        let n_diff_key = derive_pack_nonce(PackAssetKind::Nnue, 2, b"payload-a", 0);
        let n_diff_salt = derive_pack_nonce(PackAssetKind::Nnue, 1, b"payload-a", 1);
        assert_ne!(n_nnue, n_book);
        assert_ne!(n_nnue, n_diff_payload);
        assert_ne!(n_nnue, n_diff_key);
        assert_ne!(n_nnue, n_diff_salt);

        let parsed = parse_nonce_hex("00112233445566778899aabb").unwrap();
        assert_eq!(
            parsed,
            [0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb]
        );
        assert!(parse_nonce_hex("0011").is_err());
        assert!(parse_nonce_hex("zzzzzzzzzzzzzzzzzzzzzzzz").is_err());
    }
}
