//! P4 perf spike (ADR 0010): per-op blocking-readback ablation.
//!
//! For the largest real weight tensors of a model, times the same GEMV two
//! ways through the public backend API:
//!
//! * sync: repeated single-token `matvec` calls (one submit + one blocking
//!   readback per call — what decode does today, per projection);
//! * batched: one `matvec_multi` call over N tokens (one activation upload,
//!   one submit, one readback for the whole batch — the GEMM path landed in
//!   P4b-b, applying the same kernels with a token dimension).
//!
//! The batched per-weight-byte time is an optimistic (upper-bound) estimate
//! of pure kernel throughput: it excludes host-side work between ops and may
//! benefit from weight residency across batch tokens. One element biases the
//! other way — the batched call uploads all batch activations inside the
//! timed region — but it is swamped by the optimistic omissions and cannot
//! move a ~15 vs 100 tok/s verdict. Scaling it by the
//! total tensor bytes a decode token reads gives an upper bound on the
//! tok/s any sync-removal redesign could reach. If even that bound is below
//! the 100 tok/s gate, the kill criterion in ADR 0010 fires (cudarc route);
//! if it clears 100, the bound only proves the redesign is worth attempting
//! — it does not promise the gate.
//!
//! Exit code is 0 when the measurement ran (the verdict is printed, not
//! encoded in the exit code): `spike_verdict: proceed|below-gate`.

use std::process::ExitCode;
use std::time::Instant;

use inf_engine::backend::{Backend, KvStore, WgpuBackend};
use inf_engine::gguf::Gguf;
use inf_engine::parity;

const GATE_TOK_S: f64 = 100.0;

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

/// Sync per-call times for the non-GEMV GPU ops decode issues per token,
/// at representative Qwen3.5 shapes (n_embd=1024; attention 8 heads x
/// head_dim 128 with a gate half at stride 256, evaluated at position 127;
/// GDN 16 value heads x state 128, one head stepped). These are the calls a
/// device-resident redesign would fuse/batch away; their sum (times calls
/// per token) bounds what sync removal can save outside GEMV.
fn bench_ops(backend: &WgpuBackend) -> Result<(), String> {
    let mut lcg = Lcg(7);
    let rnd =
        |lcg: &mut Lcg, n: usize| -> Vec<f32> { (0..n).map(|_| lcg.next_f32() * 0.01).collect() };

    let x = rnd(&mut lcg, 1024);
    let w = vec![1.0f32; 1024];
    let _ = backend.rmsnorm(&x, &w, 1e-5)?;
    let mut times = Vec::new();
    for _ in 0..200 {
        let start = Instant::now();
        let _ = backend.rmsnorm(&x, &w, 1e-5)?;
        times.push(start.elapsed().as_secs_f64());
    }
    println!("op rmsnorm1024 sync_ms={:.3}", median(times) * 1e3);

    let (n_heads, head_dim, rot_dim, stride) = (8usize, 128usize, 64usize, 256usize);
    let half = rot_dim / 2;
    let mut q = rnd(&mut lcg, n_heads * stride);
    let cos = vec![1.0f32; half];
    let sin = vec![0.0f32; half];
    backend.rope(&mut q, &cos, &sin, n_heads, head_dim, rot_dim, stride)?;
    let mut times = Vec::new();
    for _ in 0..200 {
        let start = Instant::now();
        backend.rope(&mut q, &cos, &sin, n_heads, head_dim, rot_dim, stride)?;
        times.push(start.elapsed().as_secs_f64());
    }
    println!("op rope sync_ms={:.3}", median(times) * 1e3);

    let kv_dim = n_heads * head_dim;
    let kv = backend.reserve_kv(1, kv_dim, 1024)?;
    let row = rnd(&mut lcg, kv_dim);
    for pos in 0..128 {
        kv.write(0, true, pos, &row)?;
        kv.write(0, false, pos, &row)?;
    }
    let mut out = vec![0.0f32; n_heads * head_dim];
    let scale = 1.0 / (head_dim as f32).sqrt();
    let attn = |kv: &dyn KvStore, q: &[f32], out: &mut [f32]| -> Result<(), String> {
        kv.attention_decode(
            q,
            0,
            127,
            n_heads,
            n_heads,
            head_dim,
            stride,
            head_dim as u32,
            scale,
            out,
        )
    };
    attn(&*kv, &q, &mut out)?;
    let mut times = Vec::new();
    for _ in 0..50 {
        let start = Instant::now();
        attn(&*kv, &q, &mut out)?;
        times.push(start.elapsed().as_secs_f64());
    }
    println!("op attention_decode@127 sync_ms={:.3}", median(times) * 1e3);

    let gdn = backend.reserve_gdn(16, 128)?;
    let k = rnd(&mut lcg, 128);
    let v = rnd(&mut lcg, 128);
    let qq = rnd(&mut lcg, 128);
    let mut gout = vec![0.0f32; 128];
    gdn.step(0, &k, &v, &qq, -0.1, 0.5, 0.088, &mut gout)?;
    let mut times = Vec::new();
    for _ in 0..200 {
        let start = Instant::now();
        gdn.step(0, &k, &v, &qq, -0.1, 0.5, 0.088, &mut gout)?;
        times.push(start.elapsed().as_secs_f64());
    }
    println!("op gdn_step_one_head sync_ms={:.3}", median(times) * 1e3);
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("gpu_sync_spike: {message}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let mut model: Option<String> = None;
    let mut tokens: usize = 64;
    let mut sync_reps: usize = 12;
    let mut batch_reps: usize = 3;
    let mut ops_bench = false;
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
            "--ops-bench" => ops_bench = true,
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

    // Weight bytes one decode token reads: every tensor in the file (layer
    // weights plus the tied embedding/output head). Norms and small tensors
    // are included, which makes the bound slightly optimistic.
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
                && backend.supports_dtype(t.dtype)
                && t.n_cols.is_multiple_of(t.dtype.block_size())
                && t.n_rows > 0
        })
        .collect();
    eligible.sort_by_key(|t| std::cmp::Reverse(t.len));
    if eligible.is_empty() {
        return Err("no eligible 2-D tensors found in model".to_string());
    }
    let sampled: Vec<_> = eligible.iter().take(3).copied().collect();

    let bytes = gguf.bytes();
    let mut projections: Vec<f64> = Vec::new();
    for tensor in &sampled {
        let data = &bytes[tensor.start..tensor.start + tensor.len];
        let (rows, cols) = (tensor.n_rows, tensor.n_cols);
        let mut lcg = Lcg(0x5eed_u64 ^ (rows as u64) ^ ((cols as u64) << 17));
        let x: Vec<f32> = (0..cols).map(|_| lcg.next_f32() * 0.01).collect();
        let xs: Vec<f32> = (0..tokens * cols).map(|_| lcg.next_f32() * 0.01).collect();
        let mut out = vec![0.0f32; rows];
        let mut out_batch = vec![0.0f32; tokens * rows];

        // Warmup: weight upload/slab growth and pipeline creation must not
        // land inside either measurement.
        backend.matvec(tensor.name.as_str(), tensor.dtype, data, rows, &x, &mut out)?;
        backend.matvec_multi(
            tensor.name.as_str(),
            tensor.dtype,
            data,
            rows,
            &xs[..cols],
            1,
            &mut out_batch[..rows],
        )?;

        let mut sync_times: Vec<f64> = Vec::new();
        for _ in 0..sync_reps {
            let start = Instant::now();
            backend.matvec(tensor.name.as_str(), tensor.dtype, data, rows, &x, &mut out)?;
            sync_times.push(start.elapsed().as_secs_f64());
        }
        if !out.iter().all(|v| v.is_finite()) {
            return Err(format!("{}: sync output non-finite", tensor.name));
        }

        let mut batch_times: Vec<f64> = Vec::new();
        for _ in 0..batch_reps {
            let start = Instant::now();
            backend.matvec_multi(
                tensor.name.as_str(),
                tensor.dtype,
                data,
                rows,
                &xs,
                tokens,
                &mut out_batch,
            )?;
            batch_times.push(start.elapsed().as_secs_f64());
        }
        if !out_batch.iter().all(|v| v.is_finite()) {
            return Err(format!("{}: batched output non-finite", tensor.name));
        }
        // Batch token 0 uses a different activation row than the sync call;
        // sanity-check the batch path against a sync call on that same row.
        let mut row0 = vec![0.0f32; rows];
        backend.matvec(
            tensor.name.as_str(),
            tensor.dtype,
            data,
            rows,
            &xs[..cols],
            &mut row0,
        )?;
        let cos = parity::cosine(&row0, &out_batch[..rows])
            .map_err(|e| format!("{}: cosine failed: {e}", tensor.name))?;
        if cos <= 0.999 {
            return Err(format!(
                "{}: batched vs sync cosine {cos:.6} <= 0.999",
                tensor.name
            ));
        }

        let sync_per_call_ms = median(sync_times) * 1e3;
        let batch_total_ms = median(batch_times) * 1e3;
        let batch_per_token_ms = batch_total_ms / tokens as f64;
        let sec_per_byte = (batch_per_token_ms / 1e3) / tensor.len as f64;
        let projected_token_s = sec_per_byte * total_bytes as f64;
        let upper_tok_s = if projected_token_s > 0.0 {
            1.0 / projected_token_s
        } else {
            f64::INFINITY
        };
        projections.push(upper_tok_s);
        println!(
            "{} {} rows={rows} cols={cols} bytes={} sync_ms={sync_per_call_ms:.3} \
             batch_ms={batch_total_ms:.3} batch_per_token_ms={batch_per_token_ms:.3} \
             cosine={cos:.6} projected_upper_tok_s={upper_tok_s:.1}",
            tensor.name,
            tensor.dtype.name(),
            tensor.len,
        );
    }

    if ops_bench {
        bench_ops(&backend)?;
    }

    let verdict_proj = median(projections);
    println!("projected_upper_tok_s_median={verdict_proj:.1} gate={GATE_TOK_S:.0}");
    if verdict_proj < GATE_TOK_S {
        println!("spike_verdict: below-gate (upper bound misses {GATE_TOK_S:.0} tok/s; cudarc route per ADR 0010)");
    } else {
        println!("spike_verdict: proceed (upper bound clears {GATE_TOK_S:.0} tok/s; redesign still has to prove it)");
    }
    Ok(())
}
