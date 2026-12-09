//! P4-a2 GEMV kernel-rewrite spike (ADR 0011 candidate): measures whether
//! the gemv2 superblock-cooperative kernels (`WgpuBackend::matvec_gemv2`,
//! spike-only) beat the production GEMV kernels on the largest real
//! Qwen3.5 tensors.
//!
//! For each of the 3 largest eligible (Q4_K/Q5_K/Q6_K, 2-D) tensors it times
//! the current batched path (`matvec_multi`), gemv2 batched, and gemv2
//! single-token, and checks gemv2 vs current cosine on identical
//! activations (hard fail at <= 0.999 or non-finite output). With
//! `--per-dtype` it additionally measures the single largest eligible
//! tensor of each gemv2-supported dtype not already in the top 3 (e.g.
//! Q4_K, which the top-3 sampling can miss), printing a `per_dtype_note:`
//! line stating bytes covered; no whole-model projection is computed
//! from that partial coverage.
//!
//! Effective GB/s = tensor bytes / per-token seconds. The batched number
//! is an optimistic throughput bound (weights re-streamed per token, no
//! host work between ops); scaling its median by total model tensor
//! bytes/token gives `gemv2_projected_upper_tok_s`. Milestone: >= 52 GB/s
//! effective (= 521,555,200 tensor bytes/token in 10 ms = 100 tok/s).
//!
//! Exit code is 0 iff the measurement ran and every cosine passed; the
//! milestone verdict is printed, not encoded in the exit code.

use std::process::ExitCode;
use std::time::Instant;

use inf_engine::backend::{Backend, WgpuBackend};
use inf_engine::gguf::{DType, Gguf};
use inf_engine::parity;

const MILESTONE_GB_S: f64 = 52.0;

struct Lcg(u64);

impl Lcg {
    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = (self.0 >> 40) as u32;
        (u as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = values.len();
    if n == 0 {
        return f64::NAN;
    }
    if n % 2 == 1 {
        values[n / 2]
    } else {
        (values[n / 2 - 1] + values[n / 2]) / 2.0
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("gpu_gemv_spike: {message}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let mut model: Option<String> = None;
    let mut tokens: usize = 64;
    let mut sync_reps: usize = 12;
    let mut batch_reps: usize = 5;
    let mut per_dtype = false;
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--model" => {
                model = Some(
                    it.next()
                        .ok_or_else(|| "missing value for --model".to_string())?,
                );
            }
            "--tokens" => {
                tokens = it
                    .next()
                    .and_then(|v| v.parse().ok())
                    .filter(|v| *v > 0)
                    .ok_or_else(|| "--tokens needs a positive integer".to_string())?;
            }
            "--sync-reps" => {
                sync_reps = it
                    .next()
                    .and_then(|v| v.parse().ok())
                    .filter(|v| *v > 0)
                    .ok_or_else(|| "--sync-reps needs a positive integer".to_string())?;
            }
            "--batch-reps" => {
                batch_reps = it
                    .next()
                    .and_then(|v| v.parse().ok())
                    .filter(|v| *v > 0)
                    .ok_or_else(|| "--batch-reps needs a positive integer".to_string())?;
            }
            "--per-dtype" => per_dtype = true,
            other => return Err(format!("unknown argument {other}")),
        }
    }
    let path = model.ok_or_else(|| "missing required --model PATH".to_string())?;

    let gguf = Gguf::open(&path).map_err(|e| e.to_string())?;
    let backend = WgpuBackend::new()?;
    let info = backend.info();
    println!(
        "backend: {} ({} / {}, vram {} B)",
        info.kind, info.device_name, info.backend, info.vram_bytes
    );

    let total_bytes: u64 = gguf.meta().tensors.iter().map(|t| t.len as u64).sum();
    println!("model: {path}");
    println!("batch_tokens: {tokens} sync_reps: {sync_reps} batch_reps: {batch_reps}");
    println!("tensor_bytes_per_token: {total_bytes}");

    let mut eligible: Vec<_> = gguf
        .meta()
        .tensors
        .iter()
        .filter(|t| {
            t.dims.len() == 2
                && matches!(t.dtype, DType::Q4K | DType::Q5K | DType::Q6K)
                && backend.supports_dtype(t.dtype)
                && t.n_cols.is_multiple_of(t.dtype.block_size())
                && t.n_rows > 0
        })
        .collect();
    eligible.sort_by_key(|t| std::cmp::Reverse(t.len));
    if eligible.is_empty() {
        return Err("no eligible 2-D Q4_K/Q5_K/Q6_K tensors found in model".to_string());
    }
    let mut sampled: Vec<_> = eligible.iter().take(3).copied().collect();
    let top3_len = sampled.len();
    if per_dtype {
        for dtype in [DType::Q4K, DType::Q5K, DType::Q6K] {
            if sampled.iter().any(|t| t.dtype == dtype) {
                continue;
            }
            if let Some(t) = eligible.iter().find(|t| t.dtype == dtype) {
                sampled.push(t);
            }
        }
    }

    let bytes = gguf.bytes();
    let mut batch_gb_s_values: Vec<f64> = Vec::new();
    let mut projections: Vec<f64> = Vec::new();
    // (dtype name, batch GB/s) of the largest measured tensor per dtype, in
    // measurement order (eligible is sorted by bytes descending).
    let mut per_dtype_gb_s: Vec<(String, f64)> = Vec::new();
    let mut measured_bytes: u64 = 0;
    for (idx, tensor) in sampled.iter().enumerate() {
        let data = &bytes[tensor.start..tensor.start + tensor.len];
        let (rows, cols) = (tensor.n_rows, tensor.n_cols);
        let mut lcg = Lcg(0x5eed_u64 ^ (rows as u64) ^ ((cols as u64) << 17));
        let x: Vec<f32> = (0..cols).map(|_| lcg.next_f32() * 0.01).collect();
        let xs: Vec<f32> = (0..tokens * cols).map(|_| lcg.next_f32() * 0.01).collect();
        let mut out = vec![0.0f32; rows];
        let mut out2 = vec![0.0f32; rows];
        let mut out_batch = vec![0.0f32; tokens * rows];
        let mut out2_batch = vec![0.0f32; tokens * rows];
        let name = tensor.name.as_str();

        // Warmup: weight upload/slab growth and pipeline creation for both
        // kernel families must not land inside any measurement.
        backend.matvec(name, tensor.dtype, data, rows, &x, &mut out)?;
        backend.matvec_gemv2(name, tensor.dtype, data, rows, &x, 1, &mut out2)?;
        backend.matvec_multi(
            name,
            tensor.dtype,
            data,
            rows,
            &xs[..cols],
            1,
            &mut out_batch[..rows],
        )?;
        backend.matvec_gemv2(
            name,
            tensor.dtype,
            data,
            rows,
            &xs[..cols],
            1,
            &mut out2_batch[..rows],
        )?;

        // Correctness: gemv2 vs current on the identical activation.
        let cos = parity::cosine(&out, &out2).map_err(|e| format!("{name}: cosine failed: {e}"))?;
        if !out.iter().all(|v| v.is_finite()) || !out2.iter().all(|v| v.is_finite()) {
            return Err(format!("{name}: non-finite output"));
        }
        if cos <= 0.999 || !cos.is_finite() {
            return Err(format!("{name}: gemv2 vs current cosine {cos:.6} <= 0.999"));
        }

        // Current batched.
        let mut times = Vec::new();
        for _ in 0..batch_reps {
            let start = Instant::now();
            backend.matvec_multi(name, tensor.dtype, data, rows, &xs, tokens, &mut out_batch)?;
            times.push(start.elapsed().as_secs_f64());
        }
        if !out_batch.iter().all(|v| v.is_finite()) {
            return Err(format!("{name}: current batched output non-finite"));
        }
        let current_per_token_s = median(times) / tokens as f64;
        let current_gb_s = tensor.len as f64 / current_per_token_s / 1e9;

        // Gemv2 batched.
        let mut times = Vec::new();
        for _ in 0..batch_reps {
            let start = Instant::now();
            backend.matvec_gemv2(name, tensor.dtype, data, rows, &xs, tokens, &mut out2_batch)?;
            times.push(start.elapsed().as_secs_f64());
        }
        if !out2_batch.iter().all(|v| v.is_finite()) {
            return Err(format!("{name}: gemv2 batched output non-finite"));
        }
        let gemv2_batch_per_token_s = median(times) / tokens as f64;
        let gemv2_batch_gb_s = tensor.len as f64 / gemv2_batch_per_token_s / 1e9;

        // Gemv2 single-token (sync-shaped call).
        let mut times = Vec::new();
        for _ in 0..sync_reps {
            let start = Instant::now();
            backend.matvec_gemv2(name, tensor.dtype, data, rows, &x, 1, &mut out2)?;
            times.push(start.elapsed().as_secs_f64());
        }
        if !out2.iter().all(|v| v.is_finite()) {
            return Err(format!("{name}: gemv2 single-token output non-finite"));
        }
        let gemv2_sync_gb_s = tensor.len as f64 / median(times) / 1e9;

        measured_bytes += tensor.len as u64;
        if !per_dtype_gb_s.iter().any(|(d, _)| d == tensor.dtype.name()) {
            per_dtype_gb_s.push((tensor.dtype.name().to_string(), gemv2_batch_gb_s));
        }
        // Projected/milestone aggregates stay top-3-only (unchanged
        // semantics); --per-dtype extras report per-dtype rates only.
        if idx < top3_len {
            batch_gb_s_values.push(gemv2_batch_gb_s);
            projections.push(gemv2_batch_gb_s * 1e9 / total_bytes as f64);
        }
        println!(
            "{} {} rows={rows} cols={cols} bytes={} current_gb_s={current_gb_s:.2} \
             gemv2_batch_gb_s={gemv2_batch_gb_s:.2} gemv2_sync_gb_s={gemv2_sync_gb_s:.2} \
             cosine={cos:.6}",
            tensor.name,
            tensor.dtype.name(),
            tensor.len,
        );
    }

    if per_dtype {
        let rates: Vec<String> = per_dtype_gb_s
            .iter()
            .map(|(dtype, gb_s)| format!("{dtype}={gb_s:.2}"))
            .collect();
        println!("per_dtype_gb_s: {}", rates.join(" "));
        println!(
            "per_dtype_note: measured_bytes={measured_bytes} \
             total_tensor_bytes={total_bytes} \
             coverage_pct={:.2} (largest measured tensor per dtype; \
             partial coverage, no whole-model projection from it)",
            measured_bytes as f64 / total_bytes as f64 * 100.0,
        );
    }

    let projected = median(projections);
    println!("gemv2_projected_upper_tok_s={projected:.1}");
    let min_batch_gb_s = batch_gb_s_values
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    if min_batch_gb_s >= MILESTONE_GB_S {
        println!("milestone_verdict: pass (need >=52 GB/s)");
    } else {
        println!("milestone_verdict: below-milestone (need >=52 GB/s)");
    }
    Ok(())
}
