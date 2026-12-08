//! Block quantization formats: scalar reference dequantization and row dots.
//!
//! Layouts follow llama.cpp `ggml-quants.c` at the pinned oracle commit. The
//! scalar code here is the *reference*: P2 adds fused SIMD microkernels and
//! checks them against these functions.
//!
//! Derived in part from tiny-infer (MIT, Copyright (c) 2026 Ibrar Amin).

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
    if dst.len() % block != 0 {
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
    if x.len() % block != 0 {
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
        // Q5_K is still outside the scalar reference (Q4_K_M needs Q4_K/Q6_K only).
        assert!(dequantize(DType::Q5K, &[0u8; 176], &mut [0.0; 256]).is_err());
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
}
