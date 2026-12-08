//! Block quantization formats: scalar reference dequantization and row dots.
//!
//! Layouts follow llama.cpp `ggml-quants.c` at the pinned oracle commit
//! `5c28615b8266246ce5859320fad5ca622682e4aa`. The scalar code here is the
//! *reference*; [`crate::simd`] holds the fused AVX2 kernels and checks them
//! against these functions.
//!
//! P2 adds activation quantization ([`quantize_q8_0`], [`quantize_q8_k`]) and
//! the quantized-activation dot references. The conventions mirror llama.cpp:
//! Q8_0 activations use a positive block scale, Q8_K activations use the
//! negative-delta convention plus 16-bit bsums.
//!
//! Derived in part from tiny-infer (MIT, Copyright (c) 2026 Ibrar Amin) and
//! llama.cpp (MIT); see `THIRD-PARTY.md`.

use half::f16;

use crate::gguf::DType;

/// Elements per K-quant super-block.
pub const QK_K: usize = 256;

/// Decode an IEEE-754 binary16 bit pattern.
pub fn f16_to_f32(bits: u16) -> f32 {
    f16::from_bits(bits).to_f32()
}

/// Decode a bfloat16 bit pattern (high half of an f32).
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Dequantize `src` into `dst` (`dst.len()` elements).
pub fn dequantize(dtype: DType, src: &[u8], dst: &mut [f32]) -> Result<(), String> {
    let block = dtype.block_size();
    if !dst.len().is_multiple_of(block) {
        return Err(format!(
            "dequantize: {} values is not a multiple of block size {block} ({})",
            dst.len(),
            dtype.name()
        ));
    }
    let expected = (dst.len() / block)
        .checked_mul(dtype.type_size())
        .ok_or_else(|| "dequantize: byte length overflow".to_string())?;
    if src.len() != expected {
        return Err(format!(
            "dequantize: {} needs {expected} bytes for {} values, got {}",
            dtype.name(),
            dst.len(),
            src.len()
        ));
    }

    match dtype {
        DType::F32 => {
            for (chunk, out) in src.chunks_exact(4).zip(dst.iter_mut()) {
                *out = f32::from_le_bytes(chunk.try_into().unwrap());
            }
        }
        DType::F16 => {
            for (chunk, out) in src.chunks_exact(2).zip(dst.iter_mut()) {
                *out = f16_to_f32(u16::from_le_bytes(chunk.try_into().unwrap()));
            }
        }
        DType::BF16 => {
            for (chunk, out) in src.chunks_exact(2).zip(dst.iter_mut()) {
                *out = bf16_to_f32(u16::from_le_bytes(chunk.try_into().unwrap()));
            }
        }
        DType::F64 => {
            for (chunk, out) in src.chunks_exact(8).zip(dst.iter_mut()) {
                *out = f64::from_le_bytes(chunk.try_into().unwrap()) as f32;
            }
        }
        DType::Q4_0 => dequant_q4_0(src, dst),
        DType::Q4_1 => dequant_q4_1(src, dst),
        DType::Q5_0 => dequant_q5_0(src, dst),
        DType::Q5_1 => dequant_q5_1(src, dst),
        DType::Q8_0 => dequant_q8_0(src, dst),
        DType::Q8_1 => dequant_q8_1(src, dst),
        DType::Q4K => dequant_q4_k(src, dst),
        DType::Q5K => dequant_q5_k(src, dst),
        DType::Q6K => dequant_q6_k(src, dst),
        other => {
            return Err(format!(
                "dequantize: {} ({}) is not implemented in the scalar reference",
                other.name(),
                other.id()
            ));
        }
    }
    Ok(())
}

fn block_scale(src: &[u8], offset: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([src[offset], src[offset + 1]]))
}

fn dequant_q4_0(src: &[u8], dst: &mut [f32]) {
    for (i, block) in src.chunks_exact(18).enumerate() {
        let d = block_scale(block, 0);
        let qs = &block[2..18];
        let out = &mut dst[i * 32..i * 32 + 32];
        for j in 0..16 {
            out[j] = f32::from((qs[j] & 0x0F) as i8 - 8) * d;
            out[j + 16] = f32::from((qs[j] >> 4) as i8 - 8) * d;
        }
    }
}

fn dequant_q4_1(src: &[u8], dst: &mut [f32]) {
    for (i, block) in src.chunks_exact(20).enumerate() {
        let d = block_scale(block, 0);
        let m = block_scale(block, 2);
        let qs = &block[4..20];
        let out = &mut dst[i * 32..i * 32 + 32];
        for j in 0..16 {
            out[j] = f32::from(qs[j] & 0x0F) * d + m;
            out[j + 16] = f32::from(qs[j] >> 4) * d + m;
        }
    }
}

fn dequant_q5_0(src: &[u8], dst: &mut [f32]) {
    for (i, block) in src.chunks_exact(22).enumerate() {
        let d = block_scale(block, 0);
        let mut qh = [0u8; 4];
        qh.copy_from_slice(&block[2..6]);
        let qh = u32::from_le_bytes(qh);
        let qs = &block[6..22];
        let out = &mut dst[i * 32..i * 32 + 32];
        for j in 0..16 {
            let h0 = (((qh >> j) << 4) & 0x10) as u8;
            let h1 = ((qh >> (j + 12)) & 0x10) as u8;
            out[j] = f32::from(((qs[j] & 0x0F) | h0) as i8 - 16) * d;
            out[j + 16] = f32::from(((qs[j] >> 4) | h1) as i8 - 16) * d;
        }
    }
}

fn dequant_q5_1(src: &[u8], dst: &mut [f32]) {
    for (i, block) in src.chunks_exact(24).enumerate() {
        let d = block_scale(block, 0);
        let m = block_scale(block, 2);
        let mut qh = [0u8; 4];
        qh.copy_from_slice(&block[4..8]);
        let qh = u32::from_le_bytes(qh);
        let qs = &block[8..24];
        let out = &mut dst[i * 32..i * 32 + 32];
        for j in 0..16 {
            let h0 = (((qh >> j) << 4) & 0x10) as u8;
            let h1 = ((qh >> (j + 12)) & 0x10) as u8;
            out[j] = f32::from((qs[j] & 0x0F) | h0) * d + m;
            out[j + 16] = f32::from((qs[j] >> 4) | h1) * d + m;
        }
    }
}

fn dequant_q8_0(src: &[u8], dst: &mut [f32]) {
    for (i, block) in src.chunks_exact(34).enumerate() {
        let d = block_scale(block, 0);
        let out = &mut dst[i * 32..i * 32 + 32];
        for (j, q) in block[2..34].iter().enumerate() {
            out[j] = f32::from(*q as i8) * d;
        }
    }
}

fn dequant_q8_1(src: &[u8], dst: &mut [f32]) {
    for (i, block) in src.chunks_exact(36).enumerate() {
        let d = block_scale(block, 0);
        let out = &mut dst[i * 32..i * 32 + 32];
        for (j, q) in block[4..36].iter().enumerate() {
            out[j] = f32::from(*q as i8) * d;
        }
    }
}

/// Unpack one 6-bit scale/minimum pair from the Q4_K `scales` field.
///
/// Mirrors llama.cpp's `get_scale_min_k4`: the first four pairs are plain
/// 6-bit values, the last four borrow their high bits from the earlier bytes.
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

fn dequant_q4_k(src: &[u8], dst: &mut [f32]) {
    for (i, block) in src.chunks_exact(144).enumerate() {
        let d = block_scale(block, 0);
        let dmin = block_scale(block, 2);
        let scales = &block[4..16];
        let qs = &block[16..144];
        let out = &mut dst[i * QK_K..(i + 1) * QK_K];
        // 256 values = four groups of 64: 32 low nibbles then 32 high nibbles.
        for (group, chunk) in out.chunks_exact_mut(64).enumerate() {
            let (sc0, m0) = scale_min_k4(2 * group, scales);
            let (sc1, m1) = scale_min_k4(2 * group + 1, scales);
            let d0 = d * f32::from(sc0);
            let m0 = dmin * f32::from(m0);
            let d1 = d * f32::from(sc1);
            let m1 = dmin * f32::from(m1);
            let q = &qs[group * 32..group * 32 + 32];
            for l in 0..32 {
                chunk[l] = d0 * f32::from(q[l] & 0x0F) - m0;
                chunk[l + 32] = d1 * f32::from(q[l] >> 4) - m1;
            }
        }
    }
}

fn dequant_q5_k(src: &[u8], dst: &mut [f32]) {
    for (i, block) in src.chunks_exact(176).enumerate() {
        let d = block_scale(block, 0);
        let dmin = block_scale(block, 2);
        let scales = &block[4..16];
        let qh = &block[16..48];
        let qs = &block[48..176];
        let out = &mut dst[i * QK_K..(i + 1) * QK_K];
        // 256 values = four groups of 64 (32 low nibbles, 32 high nibbles);
        // the fifth bit of each quant comes from bit `2*group` / `2*group+1`
        // of the shared 32-byte `qh` field.
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        for (group, chunk) in out.chunks_exact_mut(64).enumerate() {
            let (sc0, m0) = scale_min_k4(2 * group, scales);
            let (sc1, m1) = scale_min_k4(2 * group + 1, scales);
            let d0 = d * f32::from(sc0);
            let m0 = dmin * f32::from(m0);
            let d1 = d * f32::from(sc1);
            let m1 = dmin * f32::from(m1);
            let q = &qs[group * 32..group * 32 + 32];
            for l in 0..32 {
                let lo = u32::from(q[l] & 0x0F) + if qh[l] & u1 != 0 { 16 } else { 0 };
                let hi = u32::from(q[l] >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 };
                chunk[l] = d0 * lo as f32 - m0;
                chunk[l + 32] = d1 * hi as f32 - m1;
            }
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

fn dequant_q6_k(src: &[u8], dst: &mut [f32]) {
    for (i, block) in src.chunks_exact(210).enumerate() {
        let d = block_scale(block, 208);
        let ql_all = &block[0..128];
        let qh_all = &block[128..192];
        let sc_all = &block[192..208];
        let out = &mut dst[i * QK_K..(i + 1) * QK_K];
        // Two halves of 128 values; each half has its own 64 ql / 32 qh / 8 sc.
        for half in 0..2 {
            let ql = &ql_all[half * 64..half * 64 + 64];
            let qh = &qh_all[half * 32..half * 32 + 32];
            let sc = &sc_all[half * 8..half * 8 + 8];
            let out = &mut out[half * 128..half * 128 + 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) as i32 - 32;
                let q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                out[l] = d * f32::from(sc[is] as i8) * q1 as f32;
                out[l + 32] = d * f32::from(sc[is + 2] as i8) * q2 as f32;
                out[l + 64] = d * f32::from(sc[is + 4] as i8) * q3 as f32;
                out[l + 96] = d * f32::from(sc[is + 6] as i8) * q4 as f32;
            }
        }
    }
}

/// Dot product of one quantized row with an f32 vector.
///
/// This is the scalar reference for the fused GEMV kernels of P2. The
/// accumulation order is per block, matching `vec_dot` structure but summing
/// f32 activations directly instead of re-quantizing them.
pub fn dot_row(dtype: DType, src: &[u8], x: &[f32]) -> Result<f32, String> {
    let block = dtype.block_size();
    if !x.len().is_multiple_of(block) {
        return Err(format!(
            "dot_row: {} values is not a multiple of block size {block} ({})",
            x.len(),
            dtype.name()
        ));
    }
    let expected = (x.len() / block)
        .checked_mul(dtype.type_size())
        .ok_or_else(|| "dot_row: byte length overflow".to_string())?;
    if src.len() != expected {
        return Err(format!(
            "dot_row: {} needs {expected} bytes for {} values, got {}",
            dtype.name(),
            x.len(),
            src.len()
        ));
    }

    Ok(match dtype {
        DType::F32 => src
            .chunks_exact(4)
            .zip(x)
            .map(|(b, v)| f32::from_le_bytes(b.try_into().unwrap()) * v)
            .sum(),
        DType::F16 => src
            .chunks_exact(2)
            .zip(x)
            .map(|(b, v)| f16_to_f32(u16::from_le_bytes(b.try_into().unwrap())) * v)
            .sum(),
        DType::BF16 => src
            .chunks_exact(2)
            .zip(x)
            .map(|(b, v)| bf16_to_f32(u16::from_le_bytes(b.try_into().unwrap())) * v)
            .sum(),
        DType::Q8_0 => {
            let mut acc = 0.0f32;
            for (i, block) in src.chunks_exact(34).enumerate() {
                let d = block_scale(block, 0);
                let xs = &x[i * 32..i * 32 + 32];
                let mut sum = 0.0f32;
                for j in 0..32 {
                    sum += f32::from(block[2 + j] as i8) * xs[j];
                }
                acc += d * sum;
            }
            acc
        }
        DType::Q4_0 => {
            let mut acc = 0.0f32;
            for (i, block) in src.chunks_exact(18).enumerate() {
                let d = block_scale(block, 0);
                let xs = &x[i * 32..i * 32 + 32];
                let qs = &block[2..18];
                let mut sum = 0.0f32;
                for j in 0..16 {
                    sum += f32::from((qs[j] & 0x0F) as i8 - 8) * xs[j];
                    sum += f32::from((qs[j] >> 4) as i8 - 8) * xs[j + 16];
                }
                acc += d * sum;
            }
            acc
        }
        DType::Q4_1 => {
            let mut acc = 0.0f32;
            for (i, block) in src.chunks_exact(20).enumerate() {
                let d = block_scale(block, 0);
                let m = block_scale(block, 2);
                let xs = &x[i * 32..i * 32 + 32];
                let qs = &block[4..20];
                for j in 0..16 {
                    acc += (f32::from(qs[j] & 0x0F) * d + m) * xs[j];
                    acc += (f32::from(qs[j] >> 4) * d + m) * xs[j + 16];
                }
            }
            acc
        }
        DType::Q4K => {
            let mut acc = 0.0f32;
            for (i, block) in src.chunks_exact(144).enumerate() {
                let d = block_scale(block, 0);
                let dmin = block_scale(block, 2);
                let scales = &block[4..16];
                let qs = &block[16..144];
                let xs = &x[i * QK_K..(i + 1) * QK_K];
                for group in 0..4 {
                    let (sc0, m0) = scale_min_k4(2 * group, scales);
                    let (sc1, m1) = scale_min_k4(2 * group + 1, scales);
                    let d0 = d * f32::from(sc0);
                    let m0 = dmin * f32::from(m0);
                    let d1 = d * f32::from(sc1);
                    let m1 = dmin * f32::from(m1);
                    let q = &qs[group * 32..group * 32 + 32];
                    let base = group * 64;
                    let (mut low, mut low_x, mut high, mut high_x) =
                        (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                    for l in 0..32 {
                        low += f32::from(q[l] & 0x0F) * xs[base + l];
                        low_x += xs[base + l];
                        high += f32::from(q[l] >> 4) * xs[base + 32 + l];
                        high_x += xs[base + 32 + l];
                    }
                    acc += d0 * low - m0 * low_x + d1 * high - m1 * high_x;
                }
            }
            acc
        }
        DType::Q6K => {
            let mut acc = 0.0f32;
            for (i, block) in src.chunks_exact(210).enumerate() {
                let d = block_scale(block, 208);
                let ql_all = &block[0..128];
                let qh_all = &block[128..192];
                let sc_all = &block[192..208];
                let xs = &x[i * QK_K..(i + 1) * QK_K];
                for half in 0..2 {
                    let ql = &ql_all[half * 64..half * 64 + 64];
                    let qh = &qh_all[half * 32..half * 32 + 32];
                    let sc = &sc_all[half * 8..half * 8 + 8];
                    let xs = &xs[half * 128..half * 128 + 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                        acc += d * f32::from(sc[is] as i8) * q1 as f32 * xs[l];
                        acc += d * f32::from(sc[is + 2] as i8) * q2 as f32 * xs[l + 32];
                        acc += d * f32::from(sc[is + 4] as i8) * q3 as f32 * xs[l + 64];
                        acc += d * f32::from(sc[is + 6] as i8) * q4 as f32 * xs[l + 96];
                    }
                }
            }
            acc
        }
        other => {
            // Fallback: dequantize the row with the reference and dot in f32.
            let mut row = vec![0.0f32; x.len()];
            dequantize(other, src, &mut row)?;
            row.iter().zip(x).map(|(a, b)| a * b).sum()
        }
    })
}

/// Elements per Q8_0 block (also the Q8_0 activation block).
pub const QK8_0: usize = 32;

/// Elements per Q8_K activation super-block.
pub const QK8_K: usize = 256;

/// Bytes per Q8_0 block: one `f16` scale plus 32 `i8` quants.
pub const Q8_0_BLOCK_BYTES: usize = 34;

/// Bytes per Q4_0 block: one `f16` scale plus 16 nibble bytes.
pub const Q4_0_BLOCK_BYTES: usize = 18;

/// Bytes per Q5_K super-block: two `f16` scales, 12 scale/min bytes, a 32-byte
/// high-bit plane and 128 nibble bytes.
pub const Q5_K_BLOCK_BYTES: usize = 176;

/// Bytes per Q8_K super-block: `f32` delta, 256 `i8` quants, 16 `i16` bsums.
pub const Q8_K_BLOCK_BYTES: usize = 292;

/// Quantized activation vector consumed by the fused dot kernels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Activation {
    /// Q8_0 blocks (used with Q8_0 weights).
    Q8_0(Vec<u8>),
    /// Q8_K super-blocks (used with K-quant weights).
    Q8K(Vec<u8>),
}

impl Activation {
    /// Total bytes of the quantized activation vector.
    pub fn byte_len(&self) -> usize {
        match self {
            Activation::Q8_0(v) => v.len(),
            Activation::Q8K(v) => v.len(),
        }
    }

    /// True when the activation vector is empty.
    pub fn is_empty(&self) -> bool {
        self.byte_len() == 0
    }
}

/// Quantize activations to the layout the fused kernel for `dtype` expects.
///
/// Q8_0/Q4_0 weights take Q8_0 activations; Q4_K/Q5_K/Q6_K weights take Q8_K
/// activations. Other weight types keep the f32 path and return `None`.
pub fn quantize_activation(dtype: DType, x: &[f32]) -> Option<Activation> {
    match dtype {
        DType::Q8_0 | DType::Q4_0 => Some(Activation::Q8_0(quantize_q8_0(x))),
        DType::Q4K | DType::Q5K | DType::Q6K => Some(Activation::Q8K(quantize_q8_k(x))),
        _ => None,
    }
}

/// llama.cpp `nearest_int`: round to nearest with the magic-number trick,
/// which matches the oracle's rounding exactly.
fn nearest_int(value: f32) -> i32 {
    let val = value + 12_582_912.0f32;
    ((val.to_bits() & 0x007F_FFFF) as i32) - 0x0040_0000
}

/// Quantize `x` into Q8_0 blocks (positive block scale, `d = amax / 127`).
///
/// The number of values must be a multiple of [`QK8_0`].
///
/// **Non-finite inputs are not supported.** The quantizer folds NaN to zero
/// and treats `Inf` inconsistently, matching llama.cpp's behavior; callers must
/// reject non-finite activations before running a matvec (the parity/report
/// tools already reject non-finite logits).
pub fn quantize_q8_0(x: &[f32]) -> Vec<u8> {
    assert!(
        x.len().is_multiple_of(QK8_0),
        "quantize_q8_0: {} values is not a multiple of {QK8_0}",
        x.len()
    );
    let mut out = Vec::with_capacity(x.len() / QK8_0 * Q8_0_BLOCK_BYTES);
    for block in x.chunks_exact(QK8_0) {
        let amax = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f16::from_f32(d).to_bits().to_le_bytes());
        for v in block {
            let q = (v * id).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

/// Quantize `x` into Q8_K super-blocks (`d = 1 / (-127 / max)`, plus bsums).
///
/// The number of values must be a multiple of [`QK8_K`]. Non-finite inputs are
/// not supported (see [`quantize_q8_0`]); zero blocks are written as `d = 0`,
/// zero quants and zero bsums.
pub fn quantize_q8_k(x: &[f32]) -> Vec<u8> {
    assert!(
        x.len().is_multiple_of(QK8_K),
        "quantize_q8_k: {} values is not a multiple of {QK8_K}",
        x.len()
    );
    let mut out = Vec::with_capacity(x.len() / QK8_K * Q8_K_BLOCK_BYTES);
    for block in x.chunks_exact(QK8_K) {
        let mut max = 0.0f32;
        let mut amax = 0.0f32;
        for &v in block {
            let ax = v.abs();
            if ax > amax {
                amax = ax;
                max = v;
            }
        }
        if amax == 0.0 {
            out.extend_from_slice(&0.0f32.to_le_bytes());
            out.extend_from_slice(&[0u8; QK8_K]);
            out.extend_from_slice(&[0u8; QK8_K / 16 * 2]);
            continue;
        }
        let iscale = -127.0 / max;
        out.extend_from_slice(&(1.0 / iscale).to_le_bytes());
        let qs_start = out.len();
        for &v in block {
            let q = nearest_int(iscale * v).min(127) as i8;
            out.push(q as u8);
        }
        for j in 0..QK8_K / 16 {
            let mut sum = 0i16;
            for i in 0..16 {
                sum += out[qs_start + j * 16 + i] as i8 as i16;
            }
            out.extend_from_slice(&sum.to_le_bytes());
        }
    }
    out
}

fn block_q8_k_bsums(x: &[u8], block: usize) -> [i16; 16] {
    let base = block * Q8_K_BLOCK_BYTES + 4 + QK8_K;
    let mut out = [0i16; 16];
    for (i, v) in out.iter_mut().enumerate() {
        let o = base + i * 2;
        *v = i16::from_le_bytes([x[o], x[o + 1]]);
    }
    out
}

/// Dequantize a Q8_K activation vector back to f32.
pub fn dequantize_q8_k(src: &[u8], dst: &mut [f32]) {
    assert!(src.len().is_multiple_of(Q8_K_BLOCK_BYTES));
    assert_eq!(src.len() / Q8_K_BLOCK_BYTES * QK8_K, dst.len());
    for (block, xb) in src.chunks_exact(Q8_K_BLOCK_BYTES).enumerate() {
        let d = f32::from_le_bytes(xb[0..4].try_into().unwrap());
        let out = &mut dst[block * QK8_K..(block + 1) * QK8_K];
        for (o, &q) in out.iter_mut().zip(&xb[4..4 + QK8_K]) {
            *o = d * f32::from(q as i8);
        }
    }
}

/// Dequantize an [`Activation`] into `dst` (`dst.len()` values).
pub fn dequantize_activation(activation: &Activation, dst: &mut [f32]) {
    match activation {
        Activation::Q8_0(src) => dequantize(DType::Q8_0, src, dst).expect("valid Q8_0 activation"),
        Activation::Q8K(src) => dequantize_q8_k(src, dst),
    }
}

/// Scalar Q8_0 × Q8_0 row dot; reference for the fused kernel.
pub fn dot_q8_0_q8_0_scalar(weights: &[u8], x: &[u8]) -> f32 {
    assert_eq!(
        weights.len(),
        x.len(),
        "q8_0 scalar dot: byte length mismatch"
    );
    assert!(
        weights.len().is_multiple_of(Q8_0_BLOCK_BYTES),
        "q8_0 scalar dot: length {} is not a multiple of {Q8_0_BLOCK_BYTES}",
        weights.len()
    );
    let mut sum = 0.0f32;
    for (wb, xb) in weights
        .chunks_exact(Q8_0_BLOCK_BYTES)
        .zip(x.chunks_exact(Q8_0_BLOCK_BYTES))
    {
        let dw = block_scale(wb, 0);
        let dx = block_scale(xb, 0);
        let mut dot = 0i32;
        for j in 0..QK8_0 {
            dot += i32::from(wb[2 + j] as i8) * i32::from(xb[2 + j] as i8);
        }
        sum += dot as f32 * (dw * dx);
    }
    sum
}

/// Scalar Q4_K × Q8_K row dot; reference for the fused kernel.
pub fn dot_q4_k_q8_k_scalar(weights: &[u8], x: &[u8]) -> f32 {
    assert!(
        weights.len().is_multiple_of(144)
            && x.len().is_multiple_of(Q8_K_BLOCK_BYTES)
            && weights.len() / 144 == x.len() / Q8_K_BLOCK_BYTES,
        "q4_k scalar dot: {} weight bytes do not match {} activation bytes",
        weights.len(),
        x.len()
    );
    let mut sum = 0.0f32;
    for (block, wb) in weights.chunks_exact(144).enumerate() {
        let d = block_scale(wb, 0);
        let dmin = block_scale(wb, 2);
        let scales = &wb[4..16];
        let qs = &wb[16..144];
        let xb = &x[block * Q8_K_BLOCK_BYTES..(block + 1) * Q8_K_BLOCK_BYTES];
        let yd = f32::from_le_bytes(xb[0..4].try_into().unwrap());
        let q8 = &xb[4..4 + QK8_K];
        let bsums = block_q8_k_bsums(x, block);

        let mut acc = 0.0f32;
        for group in 0..4 {
            let (sc0, m0) = scale_min_k4(2 * group, scales);
            let (sc1, m1) = scale_min_k4(2 * group + 1, scales);
            let q = &qs[group * 32..group * 32 + 32];
            let base = group * 64;
            let mut low = 0i32;
            let mut high = 0i32;
            for l in 0..32 {
                low += i32::from(q[l] & 0x0F) * i32::from(q8[base + l] as i8);
                high += i32::from(q[l] >> 4) * i32::from(q8[base + 32 + l] as i8);
            }
            let bsum0 = i32::from(bsums[4 * group]) + i32::from(bsums[4 * group + 1]);
            let bsum1 = i32::from(bsums[4 * group + 2]) + i32::from(bsums[4 * group + 3]);
            acc += d * yd * (f32::from(sc0) * low as f32 + f32::from(sc1) * high as f32);
            acc -= dmin * yd * (f32::from(m0) * bsum0 as f32 + f32::from(m1) * bsum1 as f32);
        }
        sum += acc;
    }
    sum
}

/// Scalar Q6_K × Q8_K row dot; reference for the fused kernel.
pub fn dot_q6_k_q8_k_scalar(weights: &[u8], x: &[u8]) -> f32 {
    assert!(
        weights.len().is_multiple_of(210)
            && x.len().is_multiple_of(Q8_K_BLOCK_BYTES)
            && weights.len() / 210 == x.len() / Q8_K_BLOCK_BYTES,
        "q6_k scalar dot: {} weight bytes do not match {} activation bytes",
        weights.len(),
        x.len()
    );
    let mut sum = 0.0f32;
    for (block, wb) in weights.chunks_exact(210).enumerate() {
        let d = block_scale(wb, 208);
        let ql_all = &wb[0..128];
        let qh_all = &wb[128..192];
        let sc_all = &wb[192..208];
        let xb = &x[block * Q8_K_BLOCK_BYTES..(block + 1) * Q8_K_BLOCK_BYTES];
        let yd = f32::from_le_bytes(xb[0..4].try_into().unwrap());
        let q8 = &xb[4..4 + QK8_K];

        let mut acc = 0.0f32;
        for half in 0..2 {
            let ql = &ql_all[half * 64..half * 64 + 64];
            let qh = &qh_all[half * 32..half * 32 + 32];
            let sc = &sc_all[half * 8..half * 8 + 8];
            let q8 = &q8[half * 128..half * 128 + 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) as i32 - 32;
                let q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                let s0 = f32::from(sc[is] as i8);
                let s1 = f32::from(sc[is + 2] as i8);
                let s2 = f32::from(sc[is + 4] as i8);
                let s3 = f32::from(sc[is + 6] as i8);
                acc += q1 as f32 * s0 * f32::from(q8[l] as i8);
                acc += q2 as f32 * s1 * f32::from(q8[l + 32] as i8);
                acc += q3 as f32 * s2 * f32::from(q8[l + 64] as i8);
                acc += q4 as f32 * s3 * f32::from(q8[l + 96] as i8);
            }
        }
        sum += d * yd * acc;
    }
    sum
}

/// Scalar Q4_0 × Q8_0 row dot; reference for the fused kernel.
pub fn dot_q4_0_q8_0_scalar(weights: &[u8], x: &[u8]) -> f32 {
    assert!(
        weights.len().is_multiple_of(18)
            && x.len().is_multiple_of(Q8_0_BLOCK_BYTES)
            && weights.len() / 18 == x.len() / Q8_0_BLOCK_BYTES,
        "q4_0 scalar dot: {} weight bytes do not match {} activation bytes",
        weights.len(),
        x.len()
    );
    let mut sum = 0.0f32;
    for (wb, xb) in weights
        .chunks_exact(18)
        .zip(x.chunks_exact(Q8_0_BLOCK_BYTES))
    {
        let d = block_scale(wb, 0) * block_scale(xb, 0);
        let qs = &wb[2..18];
        let mut dot = 0i32;
        for j in 0..16 {
            dot += i32::from((qs[j] & 0x0F) as i8 - 8) * i32::from(xb[2 + j] as i8);
            dot += i32::from((qs[j] >> 4) as i8 - 8) * i32::from(xb[2 + 16 + j] as i8);
        }
        sum += d * dot as f32;
    }
    sum
}

/// Scalar Q5_K × Q8_K row dot; reference for the fused kernel.
pub fn dot_q5_k_q8_k_scalar(weights: &[u8], x: &[u8]) -> f32 {
    assert!(
        weights.len().is_multiple_of(176)
            && x.len().is_multiple_of(Q8_K_BLOCK_BYTES)
            && weights.len() / 176 == x.len() / Q8_K_BLOCK_BYTES,
        "q5_k scalar dot: {} weight bytes do not match {} activation bytes",
        weights.len(),
        x.len()
    );
    let mut sum = 0.0f32;
    for (block, wb) in weights.chunks_exact(176).enumerate() {
        let d = block_scale(wb, 0);
        let dmin = block_scale(wb, 2);
        let scales = &wb[4..16];
        let qh = &wb[16..48];
        let qs = &wb[48..176];
        let xb = &x[block * Q8_K_BLOCK_BYTES..(block + 1) * Q8_K_BLOCK_BYTES];
        let yd = f32::from_le_bytes(xb[0..4].try_into().unwrap());
        let q8 = &xb[4..4 + QK8_K];
        let bsums = block_q8_k_bsums(x, block);

        let mut acc = 0.0f32;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        for group in 0..4 {
            let (sc0, m0) = scale_min_k4(2 * group, scales);
            let (sc1, m1) = scale_min_k4(2 * group + 1, scales);
            let q = &qs[group * 32..group * 32 + 32];
            let base = group * 64;
            let (mut low, mut high) = (0i32, 0i32);
            for l in 0..32 {
                let lo = i32::from(q[l] & 0x0F) + if qh[l] & u1 != 0 { 16 } else { 0 };
                let hi = i32::from(q[l] >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 };
                low += lo * i32::from(q8[base + l] as i8);
                high += hi * i32::from(q8[base + 32 + l] as i8);
            }
            let bsum0 = i32::from(bsums[4 * group]) + i32::from(bsums[4 * group + 1]);
            let bsum1 = i32::from(bsums[4 * group + 2]) + i32::from(bsums[4 * group + 3]);
            acc += d * yd * (f32::from(sc0) * low as f32 + f32::from(sc1) * high as f32);
            acc -= dmin * yd * (f32::from(m0) * bsum0 as f32 + f32::from(m1) * bsum1 as f32);
            u1 <<= 2;
            u2 <<= 2;
        }
        sum += acc;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q4_0_block(scale: u16, bytes: [u8; 16]) -> Vec<u8> {
        let mut b = scale.to_le_bytes().to_vec();
        b.extend_from_slice(&bytes);
        b
    }

    #[test]
    fn f16_and_bf16_decode_known_values() {
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0x3800), 0.5);
        assert_eq!(f16_to_f32(0xBC00), -1.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        // Smallest positive subnormal: 2^-24.
        assert!((f16_to_f32(0x0001) - 5.9604645e-8).abs() < 1e-12);
        assert_eq!(bf16_to_f32(0x3F80), 1.0);
        assert_eq!(bf16_to_f32(0xBF80), -1.0);
    }

    #[test]
    fn q4_0_nibbles_map_to_halves() {
        let b = q4_0_block(0x3C00, [0x98; 16]);
        let mut out = [0.0f32; 32];
        dequantize(DType::Q4_0, &b, &mut out).unwrap();
        assert!(out[..16].iter().all(|v| *v == 0.0));
        assert!(out[16..].iter().all(|v| (*v - 1.0).abs() < 1e-6));
    }

    #[test]
    fn q5_0_high_bit_is_the_fifth_bit() {
        // qh bit 0 sets bit 4 for element 0; nibble 0 -> (0 | 16) - 16 = 0.
        // qh bit 16 sets bit 4 for element 16; nibble 1 -> (1 | 16) - 16 = 1.
        let mut b = 0x3C00u16.to_le_bytes().to_vec(); // d = 1.0
        b.extend_from_slice(&0x0001_0001u32.to_le_bytes());
        let mut qs = [0u8; 16];
        qs[0] = 0x01; // low nibble 1 for elem 0, high nibble 0 for elem 16
        b.extend_from_slice(&qs);
        let mut out = [0.0f32; 32];
        dequantize(DType::Q5_0, &b, &mut out).unwrap();
        assert!((out[0] - 1.0).abs() < 1e-6, "elem 0 = {}", out[0]);
        assert!((out[16] - 0.0).abs() < 1e-6, "elem 16 = {}", out[16]);
    }

    #[test]
    fn q8_0_signed_values_scale() {
        let mut b = 0x3800u16.to_le_bytes().to_vec(); // 0.5
        b.extend_from_slice(&[1u8, 255u8, 2u8]);
        b.extend_from_slice(&[0u8; 29]);
        let mut out = [0.0f32; 32];
        dequantize(DType::Q8_0, &b, &mut out).unwrap();
        assert!((out[0] - 0.5).abs() < 1e-6);
        assert!((out[1] + 0.5).abs() < 1e-6);
        assert!((out[2] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn dot_matches_dequantized_dot() {
        let b = q4_0_block(0x3800, [0x98; 16]);
        let mut row = [0.0f32; 32];
        dequantize(DType::Q4_0, &b, &mut row).unwrap();
        let x: Vec<f32> = (0..32).map(|i| (i as f32) * 0.25 - 3.0).collect();
        let expected: f32 = row.iter().zip(&x).map(|(a, b)| a * b).sum();
        let got = dot_row(DType::Q4_0, &b, &x).unwrap();
        assert!((got - expected).abs() < 1e-5, "{got} vs {expected}");
    }

    #[test]
    fn rejects_wrong_lengths() {
        let b = q4_0_block(0x3C00, [0x88; 16]);
        assert!(dequantize(DType::Q4_0, &b, &mut [0.0; 31]).is_err());
        assert!(dequantize(DType::Q4_0, &b[..17], &mut [0.0; 32]).is_err());
        assert!(dot_row(DType::Q4_0, &b, &[0.0; 16]).is_err());
        assert!(dequantize(DType::Q5K, &[0u8; 175], &mut [0.0; 256]).is_err());
    }

    #[test]
    fn q4_0_and_q5_k_scalar_dots_match_dequantized_dots() {
        // Q4_0 × Q8_0: compare the integer dot against f32 dequantization.
        let weights = q4_0_block(0x3800, [0x98; 16]);
        let x: Vec<f32> = (0..32).map(|i| (i as f32) * 0.25 - 3.0).collect();
        let act = quantize_q8_0(&x);
        let mut row = [0.0f32; 32];
        dequantize(DType::Q4_0, &weights, &mut row).unwrap();
        let mut deq_act = [0.0f32; 32];
        dequantize(DType::Q8_0, &act, &mut deq_act).unwrap();
        let expected: f32 = row.iter().zip(&deq_act).map(|(a, b)| a * b).sum();
        let got = dot_q4_0_q8_0_scalar(&weights, &act);
        assert!(
            (got - expected).abs() <= 1e-4 * expected.abs().max(1.0),
            "{got} vs {expected}"
        );

        // Q5_K × Q8_K: same check, exercising both high-bit planes.
        let mut block = Vec::new();
        block.extend_from_slice(&0x3800u16.to_le_bytes()); // d
        block.extend_from_slice(&0x3000u16.to_le_bytes()); // dmin = 0.125
        block.extend_from_slice(&[0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0, 6, 5, 4, 3]);
        block.extend_from_slice(&[0xAA; 32]); // qh
        block.extend_from_slice(&[0x5A; 128]); // qs
        let x: Vec<f32> = (0..256).map(|i| (i as f32) * 0.01 - 1.2).collect();
        let act = quantize_q8_k(&x);
        let mut row = [0.0f32; 256];
        dequantize(DType::Q5K, &block, &mut row).unwrap();
        let mut deq_act = [0.0f32; 256];
        dequantize_q8_k(&act, &mut deq_act);
        let expected: f32 = row.iter().zip(&deq_act).map(|(a, b)| a * b).sum();
        let got = dot_q5_k_q8_k_scalar(&block, &act);
        assert!(
            (got - expected).abs() <= 1e-4 * expected.abs().max(1.0),
            "{got} vs {expected}"
        );
    }

    #[test]
    fn q4k_and_q6k_zero_blocks_decode_to_zero() {
        // d = 0 in a zero super-block, so every value must be zero.
        let mut out = [1.0f32; QK_K];
        dequantize(DType::Q4K, &[0u8; 144], &mut out).unwrap();
        assert!(out.iter().all(|v| *v == 0.0));
        let mut out = [1.0f32; QK_K];
        dequantize(DType::Q6K, &[0u8; 210], &mut out).unwrap();
        assert!(out.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn activation_quantization_round_trip_is_close() {
        use crate::bench_support::synthetic_activation;
        let x = synthetic_activation(1024, 7);
        let q8_0 = quantize_q8_0(&x);
        assert_eq!(q8_0.len(), 1024 / QK8_0 * Q8_0_BLOCK_BYTES);
        let mut deq = vec![0.0f32; x.len()];
        dequantize(DType::Q8_0, &q8_0, &mut deq).unwrap();
        let err: f32 = x
            .iter()
            .zip(&deq)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(err < 0.01, "Q8_0 activation max error {err}");

        let q8_k = quantize_q8_k(&x);
        assert_eq!(q8_k.len(), 1024 / QK8_K * Q8_K_BLOCK_BYTES);
        // Reconstruct through the block scale: x ~= d * q.
        let mut err = 0.0f32;
        for block in 0..1024 / QK8_K {
            let xb = &q8_k[block * Q8_K_BLOCK_BYTES..(block + 1) * Q8_K_BLOCK_BYTES];
            let d = f32::from_le_bytes(xb[0..4].try_into().unwrap());
            for j in 0..QK8_K {
                let approx = d * f32::from(xb[4 + j] as i8);
                err = err.max((x[block * QK8_K + j] - approx).abs());
            }
        }
        assert!(err < 0.01, "Q8_K activation max error {err}");
    }

    fn q8_reference_matches_f32_dot(dtype: DType, seed: u64) {
        use crate::bench_support::{synthetic_activation, synthetic_weights};
        let n_rows = 4;
        let n_cols = 512;
        let weights = synthetic_weights(dtype, n_rows, n_cols, seed);
        let x = synthetic_activation(n_cols, seed + 1);
        let row = weights.len() / n_rows;
        let q8 = match dtype {
            DType::Q8_0 | DType::Q4_0 => Activation::Q8_0(quantize_q8_0(&x)),
            _ => Activation::Q8K(quantize_q8_k(&x)),
        };
        let mut deq = vec![0.0f32; n_cols];
        for r in 0..n_rows {
            let w = &weights[r * row..(r + 1) * row];
            let f32_dot = dot_row(dtype, w, &x).unwrap();
            let q8_dot = match &q8 {
                Activation::Q8_0(a) => match dtype {
                    DType::Q4_0 => dot_q4_0_q8_0_scalar(w, a),
                    _ => dot_q8_0_q8_0_scalar(w, a),
                },
                Activation::Q8K(a) => match dtype {
                    DType::Q4K => dot_q4_k_q8_k_scalar(w, a),
                    DType::Q5K => dot_q5_k_q8_k_scalar(w, a),
                    DType::Q6K => dot_q6_k_q8_k_scalar(w, a),
                    _ => unreachable!(),
                },
            };
            // Normalize by the L1 scale: these are random tensors whose dot can
            // land near zero, so a relative-to-result bound is meaningless.
            dequantize(dtype, w, &mut deq).unwrap();
            let l1: f32 = deq.iter().zip(&x).map(|(a, b)| (a * b).abs()).sum();
            let err = (f32_dot - q8_dot).abs();
            assert!(
                err <= 0.02 * l1.max(1.0),
                "{:?} row {r}: f32 {f32_dot} vs q8 {q8_dot} (abs {err}, L1 {l1})",
                dtype
            );
        }
    }

    #[test]
    fn quantized_reference_kernels_match_f32_dot() {
        q8_reference_matches_f32_dot(DType::Q8_0, 51);
        q8_reference_matches_f32_dot(DType::Q4_0, 54);
        q8_reference_matches_f32_dot(DType::Q4K, 52);
        q8_reference_matches_f32_dot(DType::Q5K, 55);
        q8_reference_matches_f32_dot(DType::Q6K, 53);
    }

    #[test]
    fn q8_k_zero_block_is_all_zero() {
        let q = quantize_q8_k(&[0.0f32; QK8_K]);
        assert_eq!(q.len(), Q8_K_BLOCK_BYTES);
        // The zero-block branch must store an exact +0.0 delta and zero payload;
        // without it, iscale would be -inf and d would be -0.0 (different bits).
        let d = f32::from_le_bytes(q[0..4].try_into().unwrap());
        assert_eq!(d.to_bits(), 0, "zero block must store a +0.0 delta");
        assert!(q[4..4 + QK8_K].iter().all(|b| *b == 0));
        assert!(q[4 + QK8_K..].iter().all(|b| *b == 0));
        let mut out = [1.0f32; QK8_K];
        dequantize_q8_k(&q, &mut out);
        assert!(out.iter().all(|v| *v == 0.0));
    }
}
