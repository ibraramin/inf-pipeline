//! Differential tests for the committed real-file quantization fixtures.
//!
//! The fixtures are raw super-block slices of the pinned Qwen3-0.6B Q4_K_M
//! image; the `.f32.bin` companions are llama.cpp's own `to_float` output at
//! the pinned oracle commit (`scripts/fixtures.sh`). The engine's scalar
//! reference kernels must reproduce them exactly.

use inf_engine::{quant, DType};

fn little_endian_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
        .collect()
}

/// Deterministic activation vector for the dot-product checks.
fn activations(len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| ((i as f32) * 0.031 - 2.5).sin() * 0.5 + 0.25)
        .collect()
}

#[test]
fn q4k_blocks_match_the_oracle() {
    let raw = include_bytes!("data/qwen3-0.6b-q4k-ffn-gate.raw.bin");
    let golden = little_endian_f32(include_bytes!("data/qwen3-0.6b-q4k-ffn-gate.f32.bin"));
    let mut decoded = vec![0.0f32; golden.len()];
    quant::dequantize(DType::Q4K, raw, &mut decoded).expect("q4_K dequantizes");

    assert_eq!(decoded.len(), golden.len());
    for (index, (got, want)) in decoded.iter().zip(&golden).enumerate() {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "q4_K value {index}: engine {got} vs llama.cpp {want}"
        );
    }
}

#[test]
fn q6k_blocks_match_the_oracle() {
    let raw = include_bytes!("data/qwen3-0.6b-q6k-token-embd.raw.bin");
    let golden = little_endian_f32(include_bytes!("data/qwen3-0.6b-q6k-token-embd.f32.bin"));
    let mut decoded = vec![0.0f32; golden.len()];
    quant::dequantize(DType::Q6K, raw, &mut decoded).expect("q6_K dequantizes");

    assert_eq!(decoded.len(), golden.len());
    for (index, (got, want)) in decoded.iter().zip(&golden).enumerate() {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "q6_K value {index}: engine {got} vs llama.cpp {want}"
        );
    }
}

#[test]
fn fused_dot_rows_match_the_dequantized_dot() {
    for (dtype, raw) in [
        (
            DType::Q4K,
            &include_bytes!("data/qwen3-0.6b-q4k-ffn-gate.raw.bin")[..],
        ),
        (
            DType::Q6K,
            &include_bytes!("data/qwen3-0.6b-q6k-token-embd.raw.bin")[..],
        ),
    ] {
        let mut weights = vec![0.0f32; 1024];
        quant::dequantize(dtype, raw, &mut weights).expect("fixture dequantizes");
        let x = activations(weights.len());
        let expected: f32 = weights.iter().zip(&x).map(|(w, v)| w * v).sum();
        let got = quant::dot_row(dtype, raw, &x).expect("fused dot runs");
        let tolerance = 1e-3 * expected.abs().max(1.0);
        assert!(
            (got - expected).abs() <= tolerance,
            "{dtype:?}: fused dot {got} vs dequantized dot {expected} (tol {tolerance})"
        );
    }
}
