//! P2 criterion benches: fused quantized matvec vs the dequantize-to-f32 baseline
//! on representative Qwen3-0.6B decode shapes.
//!
//! Run with `cargo bench -p inf-engine --bench decode`.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};

use inf_engine::bench_support::{synthetic_activation, synthetic_weights};
use inf_engine::ops::{matvec, matvec_dequant_f32};
use inf_engine::DType;

const CASES: &[(&str, DType, usize, usize)] = &[
    ("q4k_3072x1024", DType::Q4K, 3072, 1024),
    ("q6k_1024x3072", DType::Q6K, 1024, 3072),
    ("q8_0_3072x1024", DType::Q8_0, 3072, 1024),
    ("q4k_1024x3072", DType::Q4K, 1024, 3072),
    ("q5k_3072x1024", DType::Q5K, 3072, 1024),
    ("q4_0_1024x3072", DType::Q4_0, 1024, 3072),
];

fn bench_matvec(c: &mut Criterion) {
    let mut group = c.benchmark_group("decode_matvec");
    for (index, &(name, dtype, n_rows, n_cols)) in CASES.iter().enumerate() {
        let seed = 200 + index as u64;
        let weights = synthetic_weights(dtype, n_rows, n_cols, seed);
        let x = synthetic_activation(n_cols, seed + 1);
        let mut out = vec![0.0f32; n_rows];

        group.throughput(Throughput::Bytes(weights.len() as u64));
        group.bench_with_input(BenchmarkId::new("fused", name), &(), |b, _| {
            b.iter(|| matvec(dtype, &weights, n_rows, &x, &mut out).unwrap());
        });
        group.bench_with_input(BenchmarkId::new("dequant_f32", name), &(), |b, _| {
            b.iter(|| matvec_dequant_f32(dtype, &weights, n_rows, &x, &mut out).unwrap());
        });
    }
    group.finish();
}

criterion_group!(benches, bench_matvec);
criterion_main!(benches);
