//! P2 kernel gate: the fused kernels must beat the dequantize-to-f32 baseline
//! by the required factor at equal thread counts, and must agree with it
//! numerically.
//!
//! Run with:
//! `cargo test --release -p inf-engine --test kernel_gate -- --ignored --nocapture`
//!
//! The baseline is the naive path a first implementation uses: dequantize each
//! weight row to f32, then dot in f32. Both paths use the same worker pool, so
//! the ratio isolates kernel work.
//!
//! ## Floors
//!
//! The roadmap's P2 gate is "decode ≥ 3× the dequant-f32 baseline at equal
//! threads" for the model dtypes (Q4_K, Q6_K, Q8_0); Q5_K is held to the same
//! floor. Q4_0 has a much cheaper dequant baseline (18 bytes of weights per 32
//! values, so the scalar reference is only a nibble decode plus a short f32
//! dot) and is held to a 2.5× regression tripwire instead. The measured
//! Q4_0 ratio on the dev laptop is 2.7–3.7× under load; see
//! `docs/parity/p2-gate.md` for the recorded numbers.

use std::time::{Duration, Instant};

use inf_engine::bench_support::{synthetic_activation, synthetic_weights};
use inf_engine::ops::{matvec, matvec_dequant_f32, thread_count};
use inf_engine::parity::cosine;
use inf_engine::{simd, DType};

/// Representative Qwen3-0.6B decode shapes: (dtype, rows, columns, floor).
///
/// Shapes are full FFN projections (not toy 32-row cases) so the timed work
/// dominates rayon dispatch overhead and the ratio is stable on a laptop.
const CASES: &[(DType, usize, usize, f64)] = &[
    (DType::Q4K, 3072, 1024, 3.0),
    (DType::Q6K, 1024, 3072, 3.0),
    (DType::Q8_0, 3072, 1024, 3.0),
    (DType::Q4K, 1024, 3072, 3.0),
    (DType::Q5K, 3072, 1024, 3.0),
    (DType::Q4_0, 1024, 3072, 2.5),
];

fn median(mut samples: Vec<Duration>) -> Duration {
    samples.sort_unstable();
    samples[samples.len() / 2]
}

fn measure(mut run: impl FnMut()) -> Duration {
    for _ in 0..3 {
        run();
    }
    let samples = (0..15)
        .map(|_| {
            let start = Instant::now();
            run();
            start.elapsed()
        })
        .collect();
    median(samples)
}

#[test]
#[ignore = "timing gate: run in release mode"]
fn fused_decode_beats_dequant_f32_by_3x() {
    let threads = thread_count();
    println!(
        "kernel gate: {threads} threads, avx2={}",
        simd::avx2_available()
    );
    for (index, &(dtype, n_rows, n_cols, floor)) in CASES.iter().enumerate() {
        let seed = 100 + index as u64;
        let weights = synthetic_weights(dtype, n_rows, n_cols, seed);
        let x = synthetic_activation(n_cols, seed + 1);
        let mut fused = vec![0.0f32; n_rows];
        let mut baseline = vec![0.0f32; n_rows];

        matvec(dtype, &weights, n_rows, &x, &mut fused).unwrap();
        matvec_dequant_f32(dtype, &weights, n_rows, &x, &mut baseline).unwrap();
        let cos = cosine(&baseline, &fused).unwrap();
        assert!(
            cos >= 0.999,
            "{dtype:?} {n_rows}x{n_cols}: fused vs f32 cosine {cos} < 0.999"
        );

        let baseline_time = measure(|| {
            matvec_dequant_f32(dtype, &weights, n_rows, &x, &mut baseline).unwrap();
        });
        let fused_time = measure(|| {
            matvec(dtype, &weights, n_rows, &x, &mut fused).unwrap();
        });
        let ratio = baseline_time.as_secs_f64() / fused_time.as_secs_f64();
        println!(
            "{dtype:?} {n_rows}x{n_cols}: fused {:.3} ms, dequant-f32 {:.3} ms, ratio {ratio:.2}x (floor {floor:.1}x), cosine {cos:.6}",
            fused_time.as_secs_f64() * 1e3,
            baseline_time.as_secs_f64() * 1e3
        );
        assert!(
            ratio >= floor,
            "{dtype:?} {n_rows}x{n_cols}: ratio {ratio:.2}x < {floor:.1}x (fused {:.3} ms vs baseline {:.3} ms)",
            fused_time.as_secs_f64() * 1e3,
            baseline_time.as_secs_f64() * 1e3
        );
    }
}
