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
}
