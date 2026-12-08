//! Deterministic synthetic tensors for kernel benchmarks and gates.
//!
//! These helpers are not used by inference. They build valid block layouts with
//! realistic scales so that [`crate::ops::matvec`] and
//! [`crate::ops::matvec_dequant_f32`] can be compared on identical data without
//! a model file.

use half::f16;

use crate::gguf::DType;
use crate::quant::{Q4_0_BLOCK_BYTES, Q5_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK8_0, QK8_K};

/// Small deterministic LCG (no external dependency, reproducible across runs).
struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as u32
    }

    fn next_i8(&mut self) -> i8 {
        ((self.next_u32() % 255) as i32 - 127) as i8
    }

    fn next_f32(&mut self) -> f32 {
        (self.next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0
    }
}

/// Deterministic f32 activation vector of `n_cols` values in `[-1, 1]`.
pub fn synthetic_activation(n_cols: usize, seed: u64) -> Vec<f32> {
    let mut rng = Lcg::new(seed);
    (0..n_cols).map(|_| rng.next_f32()).collect()
}

/// Deterministic quantized weight tensor with a valid block layout.
///
/// Only the dtypes used by the kernel gate are supported: `Q8_0`, `Q4_0`,
/// `Q4K`, `Q5K`, `Q6K`.
pub fn synthetic_weights(dtype: DType, n_rows: usize, n_cols: usize, seed: u64) -> Vec<u8> {
    let mut rng = Lcg::new(seed);
    match dtype {
        DType::Q4_0 => {
            assert!(
                n_cols.is_multiple_of(QK8_0),
                "Q4_0 columns must be a multiple of {QK8_0}"
            );
            let blocks = n_rows * n_cols / QK8_0;
            let mut out = Vec::with_capacity(blocks * Q4_0_BLOCK_BYTES);
            for _ in 0..blocks {
                out.extend_from_slice(&f16::from_f32(0.02).to_bits().to_le_bytes());
                for _ in 0..16 {
                    out.push(rng.next_u32() as u8);
                }
            }
            out
        }
        DType::Q8_0 => {
            assert!(
                n_cols.is_multiple_of(QK8_0),
                "Q8_0 columns must be a multiple of {QK8_0}"
            );
            let blocks = n_rows * n_cols / QK8_0;
            let mut out = Vec::with_capacity(blocks * Q8_0_BLOCK_BYTES);
            for _ in 0..blocks {
                out.extend_from_slice(&f16::from_f32(0.02).to_bits().to_le_bytes());
                for _ in 0..QK8_0 {
                    out.push(rng.next_i8() as u8);
                }
            }
            out
        }
        DType::Q4K => {
            assert!(
                n_cols.is_multiple_of(QK8_K),
                "K-quant columns must be a multiple of {QK8_K}"
            );
            let blocks = n_rows * n_cols / QK8_K;
            let mut out = Vec::with_capacity(blocks * 144);
            for _ in 0..blocks {
                out.extend_from_slice(&f16::from_f32(0.02).to_bits().to_le_bytes());
                out.extend_from_slice(&f16::from_f32(0.01).to_bits().to_le_bytes());
                for _ in 0..12 {
                    out.push(rng.next_u32() as u8);
                }
                for _ in 0..128 {
                    out.push(rng.next_u32() as u8);
                }
            }
            out
        }
        DType::Q5K => {
            assert!(
                n_cols.is_multiple_of(QK8_K),
                "K-quant columns must be a multiple of {QK8_K}"
            );
            let blocks = n_rows * n_cols / QK8_K;
            let mut out = Vec::with_capacity(blocks * Q5_K_BLOCK_BYTES);
            for _ in 0..blocks {
                out.extend_from_slice(&f16::from_f32(0.02).to_bits().to_le_bytes());
                out.extend_from_slice(&f16::from_f32(0.01).to_bits().to_le_bytes());
                for _ in 0..12 {
                    out.push(rng.next_u32() as u8);
                }
                for _ in 0..32 {
                    out.push(rng.next_u32() as u8);
                }
                for _ in 0..128 {
                    out.push(rng.next_u32() as u8);
                }
            }
            out
        }
        DType::Q6K => {
            assert!(
                n_cols.is_multiple_of(QK8_K),
                "K-quant columns must be a multiple of {QK8_K}"
            );
            let blocks = n_rows * n_cols / QK8_K;
            let mut out = Vec::with_capacity(blocks * 210);
            for _ in 0..blocks {
                for _ in 0..128 {
                    out.push(rng.next_u32() as u8);
                }
                for _ in 0..64 {
                    out.push(rng.next_u32() as u8);
                }
                for _ in 0..16 {
                    let scale = (rng.next_u32() % 41) as i32 - 20;
                    out.push(scale as i8 as u8);
                }
                out.extend_from_slice(&f16::from_f32(0.01).to_bits().to_le_bytes());
            }
            out
        }
        other => panic!("synthetic_weights: unsupported dtype {}", other.name()),
    }
}
