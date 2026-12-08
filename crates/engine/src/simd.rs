//! Fused quantized dot kernels.
//!
//! [`crate::quant`] holds the scalar references; this module selects an AVX2+FMA
//! implementation at runtime on x86-64 and otherwise falls back to scalar code.
//! The AVX2 kernels are ports of llama.cpp's
//! `ggml-cpu/arch/x86/quants.c` at the pinned oracle commit
//! `5c28615b8266246ce5859320fad5ca622682e4aa` (MIT; see `THIRD-PARTY.md`).
//!
//! # Safety and length contracts
//!
//! The dtype-specific kernels are crate-internal, and every entry point checks
//! the weight/activation byte lengths with real `assert!`s (not `debug_assert!`)
//! before touching a pointer. [`dot`] additionally returns `None` instead of
//! panicking when the pair or lengths are unsupported, so the public API cannot
//! read out of bounds and callers such as [`crate::ops::matvec`] can surface a
//! recoverable error.
//!
//! AVX-512 and NEON kernels remain deferred until validating hardware exists
//! (the dev laptop is AVX2-only); the runtime dispatch below is the complete,
//! portable path.
#![allow(unsafe_code)] // `std::arch` intrinsics; unmatched lengths are rejected before any pointer access.

use crate::gguf::DType;
use crate::quant::{self, Activation};

/// Fused quantized-activation dot for one weight row.
///
/// Returns `None` when `dtype` and `activation` are not a supported pair or the
/// byte lengths do not match the block layouts. Callers surface that as an
/// error (or fall back to the f32 reference path).
pub fn dot(dtype: DType, weights: &[u8], activation: &Activation) -> Option<f32> {
    match (dtype, activation) {
        (DType::Q8_0, Activation::Q8_0(x)) => {
            if weights.len() != x.len() || !weights.len().is_multiple_of(quant::Q8_0_BLOCK_BYTES) {
                return None;
            }
            Some(dot_q8_0_q8_0(weights, x))
        }
        (DType::Q4_0, Activation::Q8_0(x)) => {
            if !weights.len().is_multiple_of(quant::Q4_0_BLOCK_BYTES)
                || !x.len().is_multiple_of(quant::Q8_0_BLOCK_BYTES)
                || weights.len() / quant::Q4_0_BLOCK_BYTES != x.len() / quant::Q8_0_BLOCK_BYTES
            {
                return None;
            }
            Some(dot_q4_0_q8_0(weights, x))
        }
        (DType::Q4K, Activation::Q8K(x)) => {
            if !weights.len().is_multiple_of(144)
                || !x.len().is_multiple_of(quant::Q8_K_BLOCK_BYTES)
                || weights.len() / 144 != x.len() / quant::Q8_K_BLOCK_BYTES
            {
                return None;
            }
            Some(dot_q4_k_q8_k(weights, x))
        }
        (DType::Q5K, Activation::Q8K(x)) => {
            if !weights.len().is_multiple_of(quant::Q5_K_BLOCK_BYTES)
                || !x.len().is_multiple_of(quant::Q8_K_BLOCK_BYTES)
                || weights.len() / quant::Q5_K_BLOCK_BYTES != x.len() / quant::Q8_K_BLOCK_BYTES
            {
                return None;
            }
            Some(dot_q5_k_q8_k(weights, x))
        }
        (DType::Q6K, Activation::Q8K(x)) => {
            if !weights.len().is_multiple_of(210)
                || !x.len().is_multiple_of(quant::Q8_K_BLOCK_BYTES)
                || weights.len() / 210 != x.len() / quant::Q8_K_BLOCK_BYTES
            {
                return None;
            }
            Some(dot_q6_k_q8_k(weights, x))
        }
        _ => None,
    }
}

/// Q8_0 × Q8_0 row dot.
pub(crate) fn dot_q8_0_q8_0(weights: &[u8], x: &[u8]) -> f32 {
    assert_eq!(
        weights.len(),
        x.len(),
        "q8_0 dot: weight and activation byte lengths differ"
    );
    assert!(
        weights.len().is_multiple_of(quant::Q8_0_BLOCK_BYTES),
        "q8_0 dot: length {} is not a multiple of {}",
        weights.len(),
        quant::Q8_0_BLOCK_BYTES
    );
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: the real length checks above reject any mismatched or
        // partial block, so the kernel's in-block reads are in bounds; the
        // runtime check guarantees AVX2+FMA.
        return unsafe { avx2::dot_q8_0_q8_0(weights, x) };
    }
    quant::dot_q8_0_q8_0_scalar(weights, x)
}

/// Q4_0 × Q8_0 row dot.
pub(crate) fn dot_q4_0_q8_0(weights: &[u8], x: &[u8]) -> f32 {
    assert!(
        weights.len().is_multiple_of(quant::Q4_0_BLOCK_BYTES)
            && x.len().is_multiple_of(quant::Q8_0_BLOCK_BYTES)
            && weights.len() / quant::Q4_0_BLOCK_BYTES == x.len() / quant::Q8_0_BLOCK_BYTES,
        "q4_0 dot: {} weight bytes do not match {} activation bytes",
        weights.len(),
        x.len()
    );
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: the real length checks above reject any mismatched or
        // partial block, so the kernel's in-block reads are in bounds.
        return unsafe { avx2::dot_q4_0_q8_0(weights, x) };
    }
    quant::dot_q4_0_q8_0_scalar(weights, x)
}

/// Q4_K × Q8_K row dot.
pub(crate) fn dot_q4_k_q8_k(weights: &[u8], x: &[u8]) -> f32 {
    assert!(
        weights.len().is_multiple_of(144)
            && x.len().is_multiple_of(quant::Q8_K_BLOCK_BYTES)
            && weights.len() / 144 == x.len() / quant::Q8_K_BLOCK_BYTES,
        "q4_k dot: {} weight bytes do not match {} activation bytes",
        weights.len(),
        x.len()
    );
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: see [`dot_q8_0_q8_0`].
        return unsafe { avx2::dot_q4_k_q8_k(weights, x) };
    }
    quant::dot_q4_k_q8_k_scalar(weights, x)
}

/// Q5_K × Q8_K row dot.
pub(crate) fn dot_q5_k_q8_k(weights: &[u8], x: &[u8]) -> f32 {
    assert!(
        weights.len().is_multiple_of(quant::Q5_K_BLOCK_BYTES)
            && x.len().is_multiple_of(quant::Q8_K_BLOCK_BYTES)
            && weights.len() / quant::Q5_K_BLOCK_BYTES == x.len() / quant::Q8_K_BLOCK_BYTES,
        "q5_k dot: {} weight bytes do not match {} activation bytes",
        weights.len(),
        x.len()
    );
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: see [`dot_q4_0_q8_0`].
        return unsafe { avx2::dot_q5_k_q8_k(weights, x) };
    }
    quant::dot_q5_k_q8_k_scalar(weights, x)
}

/// Q6_K × Q8_K row dot.
pub(crate) fn dot_q6_k_q8_k(weights: &[u8], x: &[u8]) -> f32 {
    assert!(
        weights.len().is_multiple_of(210)
            && x.len().is_multiple_of(quant::Q8_K_BLOCK_BYTES)
            && weights.len() / 210 == x.len() / quant::Q8_K_BLOCK_BYTES,
        "q6_k dot: {} weight bytes do not match {} activation bytes",
        weights.len(),
        x.len()
    );
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: see [`dot_q8_0_q8_0`].
        return unsafe { avx2::dot_q6_k_q8_k(weights, x) };
    }
    quant::dot_q6_k_q8_k_scalar(weights, x)
}

/// True when the AVX2+FMA fused kernels are active on this machine.
///
/// Non-x86 targets (and old x86 CPUs) use the scalar reference path.
pub fn avx2_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        has_avx2_fma()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
fn has_avx2_fma() -> bool {
    use std::sync::OnceLock;
    static SUPPORT: OnceLock<bool> = OnceLock::new();
    *SUPPORT.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    })
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use core::arch::x86_64::*;

    use crate::quant;

    /// Shuffle table for Q4_K scales: line `i` expands u16 scale `i` to 16 lanes.
    static K4_SHUFFLE: [u8; 256] = k4_table();
    /// Shuffle table for Q6_K scales: line `i` expands i8 scales `2i`, `2i+1`.
    static K6_SHUFFLE: [u8; 128] = k6_table();

    const fn k4_table() -> [u8; 256] {
        let mut table = [0u8; 256];
        let mut i = 0;
        while i < 8 {
            let mut j = 0;
            while j < 16 {
                table[i * 32 + j * 2] = (2 * i) as u8;
                table[i * 32 + j * 2 + 1] = (2 * i + 1) as u8;
                j += 1;
            }
            i += 1;
        }
        table
    }

    const fn k6_table() -> [u8; 128] {
        let mut table = [0u8; 128];
        let mut i = 0;
        while i < 8 {
            let mut j = 0;
            while j < 16 {
                table[i * 16 + j] = if j < 8 {
                    (2 * i) as u8
                } else {
                    (2 * i + 1) as u8
                };
                j += 1;
            }
            i += 1;
        }
        table
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum_float_8(x: __m256) -> f32 {
        let hi = _mm256_extractf128_ps::<1>(x);
        let lo = _mm256_castps256_ps128(x);
        let sum = _mm_add_ps(hi, lo);
        let sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
        let sum = _mm_add_ss(sum, _mm_movehdup_ps(sum));
        _mm_cvtss_f32(sum)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn join128(lo: __m128i, hi: __m128i) -> __m256i {
        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn k4_mask(i: usize) -> __m256i {
        _mm256_loadu_si256(K4_SHUFFLE.as_ptr().add(i * 32) as *const __m256i)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn k6_mask(i: usize) -> __m128i {
        _mm_loadu_si128(K6_SHUFFLE.as_ptr().add(i * 16) as *const __m128i)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn f16_at(p: *const u8) -> f32 {
        quant::f16_to_f32(u16::from_le_bytes([*p, *p.add(1)]))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn f32_at(p: *const u8) -> f32 {
        f32::from_le_bytes([*p, *p.add(1), *p.add(2), *p.add(3)])
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn u32_at(p: *const u8) -> u32 {
        u32::from_le_bytes([*p, *p.add(1), *p.add(2), *p.add(3)])
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn q8_0_block(w: *const u8, xp: *const u8) -> __m256 {
        let d = _mm256_set1_ps(f16_at(w) * f16_at(xp));
        let qw = _mm256_loadu_si256(w.add(2) as *const __m256i);
        let qx = _mm256_loadu_si256(xp.add(2) as *const __m256i);
        // Sign trick: |qx| * (qw * sign(qx)). Values are -127..=127 (the
        // quantizers clamp there); a malformed GGUF carrying -128 would wrap
        // under `_mm256_sign_epi8` exactly as in the oracle, so validate files
        // before trusting adversarial weights.
        let ax = _mm256_sign_epi8(qx, qx);
        let sy = _mm256_sign_epi8(qw, qx);
        let dot = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), _mm256_set1_epi16(1));
        _mm256_mul_ps(d, _mm256_cvtepi32_ps(dot))
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_q8_0_q8_0(weights: &[u8], x: &[u8]) -> f32 {
        const B: usize = quant::Q8_0_BLOCK_BYTES;
        let nb = weights.len() / B;
        let w = weights.as_ptr();
        let xp = x.as_ptr();
        // Four independent accumulators break the fma/madd latency chain; Q8_0
        // has the most blocks per row and is the latency-bound case.
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut i = 0;
        while i + 4 <= nb {
            acc0 = _mm256_add_ps(acc0, q8_0_block(w.add(i * B), xp.add(i * B)));
            acc1 = _mm256_add_ps(acc1, q8_0_block(w.add((i + 1) * B), xp.add((i + 1) * B)));
            acc2 = _mm256_add_ps(acc2, q8_0_block(w.add((i + 2) * B), xp.add((i + 2) * B)));
            acc3 = _mm256_add_ps(acc3, q8_0_block(w.add((i + 3) * B), xp.add((i + 3) * B)));
            i += 4;
        }
        while i < nb {
            acc0 = _mm256_add_ps(acc0, q8_0_block(w.add(i * B), xp.add(i * B)));
            i += 1;
        }
        hsum_float_8(_mm256_add_ps(
            _mm256_add_ps(acc0, acc1),
            _mm256_add_ps(acc2, acc3),
        ))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn q4_0_block(w: *const u8, xp: *const u8) -> __m256 {
        let d = _mm256_set1_ps(f16_at(w) * f16_at(xp));
        // q4_0 stores element j in the low nibble and j+16 in the high nibble
        // of byte j; llama.cpp's `bytes_from_nibbles_32` does the same.
        let q4bits = _mm_loadu_si128(w.add(2) as *const __m128i);
        let bytes = join128(q4bits, _mm_srli_epi16::<4>(q4bits));
        let qw = _mm256_sub_epi8(
            _mm256_and_si256(bytes, _mm256_set1_epi8(0x0F)),
            _mm256_set1_epi8(8),
        );
        let qx = _mm256_loadu_si256(xp.add(2) as *const __m256i);
        let ax = _mm256_sign_epi8(qw, qw);
        let sy = _mm256_sign_epi8(qx, qw);
        let dot = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), _mm256_set1_epi16(1));
        _mm256_mul_ps(d, _mm256_cvtepi32_ps(dot))
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_q4_0_q8_0(weights: &[u8], x: &[u8]) -> f32 {
        const B: usize = quant::Q4_0_BLOCK_BYTES;
        const XB: usize = quant::Q8_0_BLOCK_BYTES;
        let nb = weights.len() / B;
        let w = weights.as_ptr();
        let xp = x.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut i = 0;
        while i + 4 <= nb {
            acc0 = _mm256_add_ps(acc0, q4_0_block(w.add(i * B), xp.add(i * XB)));
            acc1 = _mm256_add_ps(acc1, q4_0_block(w.add((i + 1) * B), xp.add((i + 1) * XB)));
            acc2 = _mm256_add_ps(acc2, q4_0_block(w.add((i + 2) * B), xp.add((i + 2) * XB)));
            acc3 = _mm256_add_ps(acc3, q4_0_block(w.add((i + 3) * B), xp.add((i + 3) * XB)));
            i += 4;
        }
        while i < nb {
            acc0 = _mm256_add_ps(acc0, q4_0_block(w.add(i * B), xp.add(i * XB)));
            i += 1;
        }
        hsum_float_8(_mm256_add_ps(
            _mm256_add_ps(acc0, acc1),
            _mm256_add_ps(acc2, acc3),
        ))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn q5_k_block(w: *const u8, xb: *const u8) -> (__m256, __m128) {
        const KMASK1: u32 = 0x3f3f_3f3f;
        const KMASK2: u32 = 0x0f0f_0f0f;
        const KMASK3: u32 = 0x0303_0303;

        let d = f32_at(xb) * f16_at(w);
        let dmin = -f32_at(xb) * f16_at(w.add(2));

        let s = w.add(4);
        let mut utmp = [0u32; 4];
        utmp[0] = u32_at(s);
        utmp[1] = u32_at(s.add(4));
        utmp[2] = u32_at(s.add(8));
        utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
        let aux = utmp[1] & KMASK1;
        utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
        utmp[2] = aux;
        utmp[0] &= KMASK1;

        let mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(
            utmp[3] as i32,
            utmp[2] as i32,
            utmp[1] as i32,
            utmp[0] as i32,
        ));

        let q8sums = _mm256_loadu_si256(xb.add(4 + quant::QK8_K) as *const __m256i);
        let q8s = _mm_hadd_epi16(
            _mm256_extracti128_si256::<0>(q8sums),
            _mm256_extracti128_si256::<1>(q8sums),
        );
        let prod = _mm_madd_epi16(_mm256_extracti128_si256::<1>(mins_and_scales), q8s);
        let contrib_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), _mm_setzero_ps());

        let sc128 = _mm256_extracti128_si256::<0>(mins_and_scales);
        let scales = join128(sc128, sc128);

        let m4 = _mm256_set1_epi8(0x0F);
        let hbits = _mm256_loadu_si256(w.add(16) as *const __m256i);
        let q5 = w.add(48);
        let q8 = xb.add(4);
        let mut hmask_l = _mm256_set1_epi8(1);
        let mut hmask_h = _mm256_set1_epi8(2);
        let sixteen = _mm256_set1_epi8(16);
        let mut sumi = _mm256_setzero_si256();
        for j in 0..4 {
            let scale_l = _mm256_shuffle_epi8(scales, k4_mask(2 * j));
            let scale_h = _mm256_shuffle_epi8(scales, k4_mask(2 * j + 1));

            let q5bits = _mm256_loadu_si256(q5.add(j * 32) as *const __m256i);

            // The fifth bit of each quant is one `qh` bit per 64-value group;
            // `hmask` doubles per plane (same bits as llama.cpp's shifting mask,
            // without the const-generic immediate).
            let add_l = _mm256_and_si256(
                _mm256_cmpeq_epi8(_mm256_and_si256(hbits, hmask_l), hmask_l),
                sixteen,
            );
            let add_h = _mm256_and_si256(
                _mm256_cmpeq_epi8(_mm256_and_si256(hbits, hmask_h), hmask_h),
                sixteen,
            );
            hmask_l = _mm256_add_epi8(hmask_l, hmask_l);
            hmask_l = _mm256_add_epi8(hmask_l, hmask_l);
            hmask_h = _mm256_add_epi8(hmask_h, hmask_h);
            hmask_h = _mm256_add_epi8(hmask_h, hmask_h);

            let q5l = _mm256_add_epi8(_mm256_and_si256(q5bits, m4), add_l);
            let q5h = _mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16::<4>(q5bits), m4), add_h);

            let q8l = _mm256_loadu_si256(q8.add(j * 64) as *const __m256i);
            let mut p16l = _mm256_maddubs_epi16(q5l, q8l);
            p16l = _mm256_madd_epi16(scale_l, p16l);

            let q8h = _mm256_loadu_si256(q8.add(j * 64 + 32) as *const __m256i);
            let mut p16h = _mm256_maddubs_epi16(q5h, q8h);
            p16h = _mm256_madd_epi16(scale_h, p16h);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
        }

        (
            _mm256_fmadd_ps(
                _mm256_set1_ps(d),
                _mm256_cvtepi32_ps(sumi),
                _mm256_setzero_ps(),
            ),
            contrib_m,
        )
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_q5_k_q8_k(weights: &[u8], x: &[u8]) -> f32 {
        const B: usize = quant::Q5_K_BLOCK_BYTES;
        let nb = weights.len() / B;
        let w = weights.as_ptr();
        let xp = x.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc_m = _mm_setzero_ps();
        let mut i = 0;
        while i + 2 <= nb {
            let (a, b) = q5_k_block(w.add(i * B), xp.add(i * quant::Q8_K_BLOCK_BYTES));
            acc0 = _mm256_add_ps(acc0, a);
            acc_m = _mm_add_ps(acc_m, b);
            let (a, b) = q5_k_block(
                w.add((i + 1) * B),
                xp.add((i + 1) * quant::Q8_K_BLOCK_BYTES),
            );
            acc1 = _mm256_add_ps(acc1, a);
            acc_m = _mm_add_ps(acc_m, b);
            i += 2;
        }
        if i < nb {
            let (a, b) = q5_k_block(w.add(i * B), xp.add(i * quant::Q8_K_BLOCK_BYTES));
            acc0 = _mm256_add_ps(acc0, a);
            acc_m = _mm_add_ps(acc_m, b);
        }

        acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
        acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));
        hsum_float_8(_mm256_add_ps(acc0, acc1)) + _mm_cvtss_f32(acc_m)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn q4_k_block(w: *const u8, xb: *const u8) -> (__m256, __m128) {
        const KMASK1: u32 = 0x3f3f_3f3f;
        const KMASK2: u32 = 0x0f0f_0f0f;
        const KMASK3: u32 = 0x0303_0303;

        let d = f32_at(xb) * f16_at(w);
        let dmin = -f32_at(xb) * f16_at(w.add(2));

        // Unpack 8 six-bit scales and 8 six-bit mins, matching llama.cpp.
        let s = w.add(4);
        let mut utmp = [0u32; 4];
        utmp[0] = u32_at(s);
        utmp[1] = u32_at(s.add(4));
        utmp[2] = u32_at(s.add(8));
        utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
        let aux = utmp[1] & KMASK1;
        utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
        utmp[2] = aux;
        utmp[0] &= KMASK1;

        let mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(
            utmp[3] as i32,
            utmp[2] as i32,
            utmp[1] as i32,
            utmp[0] as i32,
        ));

        let q8sums = _mm256_loadu_si256(xb.add(4 + quant::QK8_K) as *const __m256i);
        let q8s = _mm_hadd_epi16(
            _mm256_extracti128_si256::<0>(q8sums),
            _mm256_extracti128_si256::<1>(q8sums),
        );
        let prod = _mm_madd_epi16(_mm256_extracti128_si256::<1>(mins_and_scales), q8s);
        let contrib_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), _mm_setzero_ps());

        let sc128 = _mm256_extracti128_si256::<0>(mins_and_scales);
        let scales = join128(sc128, sc128);

        let m4 = _mm256_set1_epi8(0x0F);
        let q4 = w.add(16);
        let q8 = xb.add(4);
        let mut sumi = _mm256_setzero_si256();
        for j in 0..4 {
            let scale_l = _mm256_shuffle_epi8(scales, k4_mask(2 * j));
            let scale_h = _mm256_shuffle_epi8(scales, k4_mask(2 * j + 1));

            let q4bits = _mm256_loadu_si256(q4.add(j * 32) as *const __m256i);
            let q4l = _mm256_and_si256(q4bits, m4);
            let q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);

            let q8l = _mm256_loadu_si256(q8.add(j * 64) as *const __m256i);
            let mut p16l = _mm256_maddubs_epi16(q4l, q8l);
            p16l = _mm256_madd_epi16(scale_l, p16l);

            let q8h = _mm256_loadu_si256(q8.add(j * 64 + 32) as *const __m256i);
            let mut p16h = _mm256_maddubs_epi16(q4h, q8h);
            p16h = _mm256_madd_epi16(scale_h, p16h);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
        }

        (
            _mm256_fmadd_ps(
                _mm256_set1_ps(d),
                _mm256_cvtepi32_ps(sumi),
                _mm256_setzero_ps(),
            ),
            contrib_m,
        )
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_q4_k_q8_k(weights: &[u8], x: &[u8]) -> f32 {
        const B: usize = 144;
        let nb = weights.len() / B;
        let w_base = weights.as_ptr();
        let x_base = x.as_ptr();
        // Two independent block chains hide the unpack/fma latency. A four-chain
        // variant measured within run-to-run noise on the 6800HS and increases
        // register pressure, so the gated two-chain form stays.
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc_m = _mm_setzero_ps();
        let mut i = 0;
        while i + 2 <= nb {
            let (a, b) = q4_k_block(w_base.add(i * B), x_base.add(i * quant::Q8_K_BLOCK_BYTES));
            acc0 = _mm256_add_ps(acc0, a);
            acc_m = _mm_add_ps(acc_m, b);
            let (a, b) = q4_k_block(
                w_base.add((i + 1) * B),
                x_base.add((i + 1) * quant::Q8_K_BLOCK_BYTES),
            );
            acc1 = _mm256_add_ps(acc1, a);
            acc_m = _mm_add_ps(acc_m, b);
            i += 2;
        }
        if i < nb {
            let (a, b) = q4_k_block(w_base.add(i * B), x_base.add(i * quant::Q8_K_BLOCK_BYTES));
            acc0 = _mm256_add_ps(acc0, a);
            acc_m = _mm_add_ps(acc_m, b);
        }

        acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
        acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));
        hsum_float_8(_mm256_add_ps(acc0, acc1)) + _mm_cvtss_f32(acc_m)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn q6_k_block(w: *const u8, xb: *const u8) -> __m256 {
        let d = f16_at(w.add(208)) * f32_at(xb);

        let q4 = w;
        let qh = w.add(128);
        let q8 = xb.add(4);

        let m3 = _mm256_set1_epi8(0x03);
        let m12 = _mm256_set1_epi8(0x0C);
        let m48 = _mm256_set1_epi8(0x30);
        let mc0 = _mm256_set1_epi8(-64i8);
        let m15 = _mm256_set1_epi8(0x0F);

        let q8sums = _mm256_loadu_si256(xb.add(4 + quant::QK8_K) as *const __m256i);
        let scales = _mm_loadu_si128(w.add(192) as *const __m128i);
        let scales16 = _mm256_cvtepi8_epi16(scales);
        let q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales16), 5);

        let mut sumi = _mm256_setzero_si256();
        let mut is = 0usize;
        for j in 0..2 {
            let q4bits1 = _mm256_loadu_si256(q4.add(j * 64) as *const __m256i);
            let q4bits2 = _mm256_loadu_si256(q4.add(j * 64 + 32) as *const __m256i);
            let q4bitsh = _mm256_loadu_si256(qh.add(j * 32) as *const __m256i);

            let hi0 = _mm256_slli_epi16(_mm256_and_si256(q4bitsh, m3), 4);
            let hi1 = _mm256_slli_epi16(_mm256_and_si256(q4bitsh, m12), 2);
            let hi2 = _mm256_and_si256(q4bitsh, m48);
            let hi3 = _mm256_srli_epi16(_mm256_and_si256(q4bitsh, mc0), 2);

            let v0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), hi0);
            let v1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), hi1);
            let v2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), hi2);
            let v3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), hi3);

            let q8_0 = _mm256_loadu_si256(q8.add(j * 128) as *const __m256i);
            let q8_1 = _mm256_loadu_si256(q8.add(j * 128 + 32) as *const __m256i);
            let q8_2 = _mm256_loadu_si256(q8.add(j * 128 + 64) as *const __m256i);
            let q8_3 = _mm256_loadu_si256(q8.add(j * 128 + 96) as *const __m256i);

            let s0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, k6_mask(is)));
            let s1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, k6_mask(is + 1)));
            let s2 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, k6_mask(is + 2)));
            let s3 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, k6_mask(is + 3)));
            is += 4;

            let p0 = _mm256_madd_epi16(s0, _mm256_maddubs_epi16(v0, q8_0));
            let p1 = _mm256_madd_epi16(s1, _mm256_maddubs_epi16(v1, q8_1));
            let p2 = _mm256_madd_epi16(s2, _mm256_maddubs_epi16(v2, q8_2));
            let p3 = _mm256_madd_epi16(s3, _mm256_maddubs_epi16(v3, q8_3));

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p0, p1));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p2, p3));
        }

        let sumi = _mm256_sub_epi32(sumi, q8sclsub);
        _mm256_mul_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi))
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_q6_k_q8_k(weights: &[u8], x: &[u8]) -> f32 {
        const B: usize = 210;
        let nb = weights.len() / B;
        let w_base = weights.as_ptr();
        let x_base = x.as_ptr();
        // Two super-block chains hide the unpack latency; four chains showed no
        // reproducible gain on the 6800HS (register pressure).
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0;
        while i + 2 <= nb {
            acc0 = _mm256_add_ps(
                acc0,
                q6_k_block(w_base.add(i * B), x_base.add(i * quant::Q8_K_BLOCK_BYTES)),
            );
            acc1 = _mm256_add_ps(
                acc1,
                q6_k_block(
                    w_base.add((i + 1) * B),
                    x_base.add((i + 1) * quant::Q8_K_BLOCK_BYTES),
                ),
            );
            i += 2;
        }
        if i < nb {
            acc0 = _mm256_add_ps(
                acc0,
                q6_k_block(w_base.add(i * B), x_base.add(i * quant::Q8_K_BLOCK_BYTES)),
            );
        }
        hsum_float_8(_mm256_add_ps(acc0, acc1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench_support::{synthetic_activation, synthetic_weights};

    fn assert_close(actual: f32, expected: f32, tolerance: f32, what: &str) {
        let err = (actual - expected).abs() / expected.abs().max(1.0);
        assert!(
            err <= tolerance,
            "{what}: {actual} vs {expected} (relative {err} > {tolerance})"
        );
    }

    #[test]
    fn q8_0_fused_matches_scalar_reference() {
        let weights = synthetic_weights(DType::Q8_0, 8, 256, 11);
        let x = synthetic_activation(256, 12);
        let act = quant::quantize_q8_0(&x);
        let row = 256 / quant::QK8_0 * quant::Q8_0_BLOCK_BYTES;
        for r in 0..8 {
            let w = &weights[r * row..(r + 1) * row];
            let fused = dot_q8_0_q8_0(w, &act);
            let scalar = quant::dot_q8_0_q8_0_scalar(w, &act);
            assert_close(fused, scalar, 1e-5, "Q8_0 row dot");
        }
    }

    #[test]
    fn q4_k_fused_matches_scalar_reference() {
        let weights = synthetic_weights(DType::Q4K, 4, 512, 21);
        let x = synthetic_activation(512, 22);
        let act = quant::quantize_q8_k(&x);
        let row = (512 / quant::QK8_K) * 144;
        for r in 0..4 {
            let w = &weights[r * row..(r + 1) * row];
            let fused = dot_q4_k_q8_k(w, &act);
            let scalar = quant::dot_q4_k_q8_k_scalar(w, &act);
            assert_close(fused, scalar, 1e-5, "Q4_K row dot");
        }
    }

    #[test]
    fn q6_k_fused_matches_scalar_reference() {
        let weights = synthetic_weights(DType::Q6K, 4, 512, 31);
        let x = synthetic_activation(512, 32);
        let act = quant::quantize_q8_k(&x);
        let row = (512 / quant::QK8_K) * 210;
        for r in 0..4 {
            let w = &weights[r * row..(r + 1) * row];
            let fused = dot_q6_k_q8_k(w, &act);
            let scalar = quant::dot_q6_k_q8_k_scalar(w, &act);
            assert_close(fused, scalar, 1e-5, "Q6_K row dot");
        }
    }

    #[test]
    fn q4_0_fused_matches_scalar_reference() {
        let weights = synthetic_weights(DType::Q4_0, 8, 256, 13);
        let x = synthetic_activation(256, 14);
        let act = quant::quantize_q8_0(&x);
        let row = 256 / quant::QK8_0 * quant::Q4_0_BLOCK_BYTES;
        for r in 0..8 {
            let w = &weights[r * row..(r + 1) * row];
            assert_close(
                dot_q4_0_q8_0(w, &act),
                quant::dot_q4_0_q8_0_scalar(w, &act),
                1e-5,
                "Q4_0 row dot",
            );
        }
    }

    #[test]
    fn q5_k_fused_matches_scalar_reference() {
        let weights = synthetic_weights(DType::Q5K, 4, 512, 23);
        let x = synthetic_activation(512, 24);
        let act = quant::quantize_q8_k(&x);
        let row = 512 / quant::QK8_K * quant::Q5_K_BLOCK_BYTES;
        for r in 0..4 {
            let w = &weights[r * row..(r + 1) * row];
            assert_close(
                dot_q5_k_q8_k(w, &act),
                quant::dot_q5_k_q8_k_scalar(w, &act),
                1e-5,
                "Q5_K row dot",
            );
        }
    }

    #[test]
    fn dispatch_rejects_mismatched_pairs() {
        let x = synthetic_activation(256, 41);
        let q8_0 = Activation::Q8_0(quant::quantize_q8_0(&x));
        let q8_k = Activation::Q8K(quant::quantize_q8_k(&x));
        let w8 = synthetic_weights(DType::Q8_0, 1, 256, 51);
        let w4 = synthetic_weights(DType::Q4K, 1, 256, 52);
        let w6 = synthetic_weights(DType::Q6K, 1, 256, 53);
        let w40 = synthetic_weights(DType::Q4_0, 1, 256, 54);
        let w5 = synthetic_weights(DType::Q5K, 1, 256, 55);
        assert!(dot(DType::Q8_0, &w8, &q8_0).is_some());
        assert!(dot(DType::Q8_0, &w8, &q8_k).is_none());
        assert!(dot(DType::Q4_0, &w40, &q8_0).is_some());
        assert!(dot(DType::Q4_0, &w40, &q8_k).is_none());
        assert!(dot(DType::Q4K, &w4, &q8_0).is_none());
        assert!(dot(DType::Q4K, &w4, &q8_k).is_some());
        assert!(dot(DType::Q5K, &w5, &q8_k).is_some());
        assert!(dot(DType::Q5K, &w5, &q8_0).is_none());
        assert!(dot(DType::Q6K, &w6, &q8_k).is_some());
        // Length mismatch is a recoverable `None`, never an OOB read.
        assert!(dot(DType::Q8_0, &w8[..quant::Q8_0_BLOCK_BYTES], &q8_0).is_none());
        assert!(dot(DType::Q4_0, &w40[..quant::Q4_0_BLOCK_BYTES], &q8_0).is_none());
        assert!(dot(DType::Q4K, &[0u8; 288], &q8_k).is_none());
        assert!(dot(DType::Q5K, &[0u8; 352], &q8_k).is_none());
        assert!(dot(DType::Q6K, &[0u8; 420], &q8_k).is_none());
    }

    #[test]
    fn tails_match_scalar_reference() {
        // Non-multiple-of-4 block counts exercise the unrolled tails.
        let w = synthetic_weights(DType::Q8_0, 1, 96, 71);
        let x = synthetic_activation(96, 72);
        let act = quant::quantize_q8_0(&x);
        assert_close(
            dot_q8_0_q8_0(&w, &act),
            quant::dot_q8_0_q8_0_scalar(&w, &act),
            1e-5,
            "q8_0 tail",
        );
        // Q4_0: one and three blocks exercise the 4-way unroll tail.
        for cols in [32usize, 96] {
            let x = synthetic_activation(cols, 76);
            let act = quant::quantize_q8_0(&x);
            let w = synthetic_weights(DType::Q4_0, 1, cols, 77);
            assert_close(
                dot_q4_0_q8_0(&w, &act),
                quant::dot_q4_0_q8_0_scalar(&w, &act),
                1e-5,
                "q4_0 tail",
            );
        }
        for cols in [256usize, 768] {
            let x = synthetic_activation(cols, 73);
            let act = quant::quantize_q8_k(&x);
            let w4 = synthetic_weights(DType::Q4K, 1, cols, 74);
            assert_close(
                dot_q4_k_q8_k(&w4, &act),
                quant::dot_q4_k_q8_k_scalar(&w4, &act),
                1e-5,
                "q4_k tail",
            );
            // Q5_K: one and three super-blocks; one is the 2-way unroll tail.
            let w5 = synthetic_weights(DType::Q5K, 1, cols, 78);
            assert_close(
                dot_q5_k_q8_k(&w5, &act),
                quant::dot_q5_k_q8_k_scalar(&w5, &act),
                1e-5,
                "q5_k tail",
            );
            let w6 = synthetic_weights(DType::Q6K, 1, cols, 75);
            assert_close(
                dot_q6_k_q8_k(&w6, &act),
                quant::dot_q6_k_q8_k_scalar(&w6, &act),
                1e-5,
                "q6_k tail",
            );
        }
    }

    #[test]
    #[should_panic(expected = "q8_0 dot")]
    fn q8_0_rejects_length_mismatch() {
        dot_q8_0_q8_0(&[0u8; quant::Q8_0_BLOCK_BYTES], &[]);
    }

    #[test]
    #[should_panic(expected = "q4_0 dot")]
    fn q4_0_rejects_length_mismatch() {
        dot_q4_0_q8_0(&[0u8; quant::Q4_0_BLOCK_BYTES], &[]);
    }

    #[test]
    #[should_panic(expected = "q4_k dot")]
    fn q4_k_rejects_block_count_mismatch() {
        dot_q4_k_q8_k(&[0u8; 144], &[]);
    }

    #[test]
    #[should_panic(expected = "q5_k dot")]
    fn q5_k_rejects_block_count_mismatch() {
        dot_q5_k_q8_k(&[0u8; quant::Q5_K_BLOCK_BYTES], &[]);
    }

    #[test]
    #[should_panic(expected = "q6_k dot")]
    fn q6_k_rejects_block_count_mismatch() {
        dot_q6_k_q8_k(&[0u8; 210], &[]);
    }
}
