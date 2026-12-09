//! P4 cudarc spike (ADR 0013): measures whether direct CUDA GEMV kernels
//! for Q4_K/Q5_K/Q6_K (`.cu` source beside this file, compiled at runtime
//! by NVRTC via cudarc) can beat the wgpu gemv2 numbers from ADR 0012 on
//! the largest real Qwen3.5 tensors.
//!
//! Method mirrors `gpu_gemv_spike.rs` (ADR 0011/0012) so the numbers are
//! comparable: same eligible tensors (top-3 by bytes plus, with
//! `--per-dtype`, the largest tensor of each dtype), same LCG activations,
//! batch timing = median over reps of a tokens-wide launch divided by the
//! token count, sync timing = single-token launch + stream synchronize +
//! host copyback per rep. Correctness is checked against the CPU
//! `quant::dot_row` reference (stronger than GPU-vs-GPU) for both the
//! single-token output and one non-zero token of the batch output:
//! cosine <= 0.999, an RMS amplitude ratio outside 1%, or any
//! non-finite output fails the run with a non-zero exit code. The
//! milestone verdict (byte-weighted GEMV <= 7.5 ms/token over the model's
//! Q4_K+Q5_K+Q6_K bytes, per ADR 0012 terms) is printed, not encoded in
//! the exit code.
//!
//! Spike-only: behind the `cuda-spike` feature, production CPU/wgpu
//! routing untouched. Requires libnvrtc at runtime (the pip venv
//! `nvidia-cuda-nvrtc-cu12` wheel; point LD_LIBRARY_PATH at its `lib/`
//! directory) and the NVIDIA driver (`libcuda.so`, system-provided).

use std::process::ExitCode;
use std::time::Instant;

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::safe::{compile_ptx_with_opts, CompileOptions};
use inf_engine::gguf::{DType, Gguf};
use inf_engine::parity;
use inf_engine::quant::dot_row;

const KERNEL_SRC: &str = include_str!("cuda_gemv_spike.cu");
/// ADR 0012 kill line, carried over unchanged for the (b) spike.
const TARGET_MS_PER_TOKEN: f64 = 7.5;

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

/// Correctness gate vs the CPU reference: cosine > 0.999 plus an RMS
/// amplitude ratio within 1% (cosine alone is scale-invariant, so a
/// uniform scale error would pass it). Returns the cosine.
fn check_against_reference(name: &str, reference: &[f32], got: &[f32]) -> Result<f32, String> {
    if !got.iter().all(|v| v.is_finite()) {
        return Err(format!("{name}: non-finite cuda output"));
    }
    let cos = parity::cosine(reference, got).map_err(|e| format!("{name}: cosine failed: {e}"))?;
    if cos <= 0.999 || !cos.is_finite() {
        return Err(format!("{name}: cuda vs cpu cosine {cos:.6} <= 0.999"));
    }
    let rms =
        |v: &[f32]| (v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
    let (ref_rms, got_rms) = (rms(reference), rms(got));
    let ratio_ok = if ref_rms == 0.0 {
        got_rms == 0.0
    } else {
        (got_rms / ref_rms - 1.0).abs() <= 0.01
    };
    if !ratio_ok {
        return Err(format!(
            "{name}: cuda vs cpu RMS ratio {:.6} outside 1% (ref rms {ref_rms:.6}, got rms {got_rms:.6})",
            got_rms / ref_rms
        ));
    }
    Ok(cos)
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

type SpikeResult<T> = Result<T, String>;

#[allow(clippy::too_many_arguments)] // spike helper: mirrors kernel signature + launch config
fn launch(
    stream: &CudaStream,
    func: &CudaFunction,
    weights: &CudaSlice<u8>,
    x: &CudaSlice<f32>,
    y: &mut CudaSlice<f32>,
    rows: usize,
    cols: usize,
    tokens: usize,
    block_dim: u32,
) -> SpikeResult<()> {
    let (rows_i, cols_i, tokens_i) = (rows as i32, cols as i32, tokens as i32);
    let mut builder = stream.launch_builder(func);
    builder.arg(weights);
    builder.arg(x);
    builder.arg(y);
    builder.arg(&rows_i);
    builder.arg(&cols_i);
    builder.arg(&tokens_i);
    // Warp-per-row kernels: block_dim/32 warps per block, one row per warp.
    let warps_per_block = (block_dim / 32) as usize;
    let cfg = LaunchConfig {
        block_dim: (block_dim, 1, 1),
        grid_dim: (rows.div_ceil(warps_per_block) as u32, tokens as u32, 1),
        shared_mem_bytes: 0,
    };
    // SAFETY: argument types/order match the kernel signatures in
    // cuda_gemv_spike.cu (u8*, f32*, f32*, i32, i32, i32) and all slices
    // outlive the launch on this stream.
    unsafe { builder.launch(cfg) }
        .map(|_| ())
        .map_err(|e| format!("kernel launch failed: {e:?}"))
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("cuda_gemv_spike: {message}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> SpikeResult<()> {
    let mut model: Option<String> = None;
    let mut tokens: usize = 64;
    let mut sync_reps: usize = 12;
    let mut batch_reps: usize = 5;
    let mut per_dtype = false;
    // Final tuned config (ADR 0013): block-dim 512 was the best of the
    // bounded sweep (128/256/512) on the 3050M.
    let mut block_dim: u32 = 512;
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
                    .filter(|v| *v > 0 && *v <= 65535)
                    .ok_or_else(|| {
                        "--tokens needs a positive integer <= 65535 (gridDim.y limit)".to_string()
                    })?;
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
            "--block-dim" => {
                block_dim = it
                    .next()
                    .and_then(|v| v.parse().ok())
                    .filter(|v| *v >= 32 && *v <= 1024 && v % 32 == 0)
                    .ok_or_else(|| "--block-dim needs a multiple of 32 in 32..=1024".to_string())?;
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    let path = model.ok_or_else(|| "missing required --model PATH".to_string())?;

    let gguf = Gguf::open(&path).map_err(|e| e.to_string())?;
    let ctx = CudaContext::new(0).map_err(|e| format!("cuda context failed: {e:?}"))?;
    let stream = ctx.default_stream();
    println!("device: {}", ctx.name().map_err(|e| format!("{e:?}"))?);
    let opts = CompileOptions {
        ftz: Some(true),
        fmad: Some(true),
        arch: Some("compute_86"),
        options: vec![],
        ..Default::default()
    };
    let ptx = compile_ptx_with_opts(KERNEL_SRC, opts)
        .map_err(|e| format!("nvrtc compile failed: {e:?}"))?;
    let module = ctx
        .load_module(ptx)
        .map_err(|e| format!("module load failed: {e:?}"))?;
    let funcs: [(DType, CudaFunction); 3] = [
        (
            DType::Q4K,
            module
                .load_function("gemv_q4k")
                .map_err(|e| format!("load gemv_q4k: {e:?}"))?,
        ),
        (
            DType::Q5K,
            module
                .load_function("gemv_q5k")
                .map_err(|e| format!("load gemv_q5k: {e:?}"))?,
        ),
        (
            DType::Q6K,
            module
                .load_function("gemv_q6k")
                .map_err(|e| format!("load gemv_q6k: {e:?}"))?,
        ),
    ];
    let func_for = |dtype: DType| -> SpikeResult<&CudaFunction> {
        funcs
            .iter()
            .find(|(d, _)| *d == dtype)
            .map(|(_, f)| f)
            .ok_or_else(|| format!("no kernel for {dtype:?}"))
    };

    // Per-dtype byte totals over the whole model (byte-weighted metric).
    let mut dtype_bytes: [(DType, u64); 3] = [(DType::Q4K, 0), (DType::Q5K, 0), (DType::Q6K, 0)];
    for t in &gguf.meta().tensors {
        if let Some(slot) = dtype_bytes.iter_mut().find(|(d, _)| *d == t.dtype) {
            slot.1 += t.len as u64;
        }
    }
    let total_quant_bytes: u64 = dtype_bytes.iter().map(|(_, b)| *b).sum();

    let mut eligible: Vec<_> = gguf
        .meta()
        .tensors
        .iter()
        .filter(|t| {
            t.dims.len() == 2
                && matches!(t.dtype, DType::Q4K | DType::Q5K | DType::Q6K)
                && t.n_cols.is_multiple_of(t.dtype.block_size())
                && t.n_rows > 0
        })
        .collect();
    eligible.sort_by_key(|t| std::cmp::Reverse(t.len));
    if eligible.is_empty() {
        return Err("no eligible 2-D Q4_K/Q5_K/Q6_K tensors found in model".to_string());
    }
    let mut sampled: Vec<_> = eligible.iter().take(3).copied().collect();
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

    println!("model: {path}");
    println!("batch_tokens: {tokens} sync_reps: {sync_reps} batch_reps: {batch_reps} block_dim: {block_dim}");
    println!(
        "quant_bytes_per_token: Q4_K={} Q5_K={} Q6_K={} total={}",
        dtype_bytes[0].1, dtype_bytes[1].1, dtype_bytes[2].1, total_quant_bytes
    );

    let bytes = gguf.bytes();
    // (dtype, batch GB/s, sync GB/s) of the largest measured tensor per dtype.
    let mut per_dtype_rates: Vec<(DType, f64, f64)> = Vec::new();

    for tensor in &sampled {
        let data = &bytes[tensor.start..tensor.start + tensor.len];
        let (rows, cols) = (tensor.n_rows, tensor.n_cols);
        // Kernel parameters are i32; refuse absurd shapes instead of truncating.
        if rows > i32::MAX as usize || cols > i32::MAX as usize {
            return Err(format!(
                "{}: rows/cols exceed i32 kernel parameters",
                tensor.name
            ));
        }
        let func = func_for(tensor.dtype)?;
        let mut lcg = Lcg(0x5eed_u64 ^ (rows as u64) ^ ((cols as u64) << 17));
        let x: Vec<f32> = (0..cols).map(|_| lcg.next_f32() * 0.01).collect();
        let xs: Vec<f32> = (0..tokens * cols).map(|_| lcg.next_f32() * 0.01).collect();

        // CPU reference for the single-token case (ground truth).
        let row_bytes = data.len() / rows;
        let mut reference = vec![0.0f32; rows];
        for (r, out) in reference.iter_mut().enumerate() {
            *out = dot_row(tensor.dtype, &data[r * row_bytes..(r + 1) * row_bytes], &x)
                .map_err(|e| format!("{} cpu reference row {r}: {e}", tensor.name))?;
        }

        let weights_dev: CudaSlice<u8> = stream
            .clone_htod(data)
            .map_err(|e| format!("weight upload {}: {e:?}", tensor.name))?;
        let x_dev: CudaSlice<f32> = stream
            .clone_htod(&x)
            .map_err(|e| format!("activation upload {}: {e:?}", tensor.name))?;
        let xs_dev: CudaSlice<f32> = stream
            .clone_htod(&xs)
            .map_err(|e| format!("batch activation upload {}: {e:?}", tensor.name))?;
        let mut out_dev: CudaSlice<f32> = stream
            .alloc_zeros(rows)
            .map_err(|e| format!("output alloc {}: {e:?}", tensor.name))?;
        let mut out_batch_dev: CudaSlice<f32> = stream
            .alloc_zeros(tokens * rows)
            .map_err(|e| format!("batch output alloc {}: {e:?}", tensor.name))?;

        // Warmup: module load / first-touch costs stay out of the timings.
        launch(
            &stream,
            func,
            &weights_dev,
            &x_dev,
            &mut out_dev,
            rows,
            cols,
            1,
            block_dim,
        )?;
        launch(
            &stream,
            func,
            &weights_dev,
            &xs_dev,
            &mut out_batch_dev,
            rows,
            cols,
            tokens,
            block_dim,
        )?;
        stream
            .synchronize()
            .map_err(|e| format!("warmup synchronize {}: {e:?}", tensor.name))?;

        // Correctness vs CPU reference on the identical activation.
        let got: Vec<f32> = stream
            .clone_dtoh(&out_dev)
            .map_err(|e| format!("result copy {}: {e:?}", tensor.name))?;
        let cos = check_against_reference(&tensor.name, &reference, &got)?;

        // Batch-path correctness: one non-zero token of the warmup batch
        // launch vs CPU dot_row (the batched rate feeds the milestone
        // verdict, so its indexing must be checked too, not just tokens=1).
        let batch_token = if tokens > 1 { 1 } else { 0 };
        let batch_x = &xs[batch_token * cols..(batch_token + 1) * cols];
        let mut batch_reference = vec![0.0f32; rows];
        for (r, out) in batch_reference.iter_mut().enumerate() {
            *out = dot_row(
                tensor.dtype,
                &data[r * row_bytes..(r + 1) * row_bytes],
                batch_x,
            )
            .map_err(|e| format!("{} batch-token cpu reference row {r}: {e}", tensor.name))?;
        }
        let got_batch_full: Vec<f32> = stream
            .clone_dtoh(&out_batch_dev)
            .map_err(|e| format!("batch result copy {}: {e:?}", tensor.name))?;
        let got_batch = &got_batch_full[batch_token * rows..(batch_token + 1) * rows];
        let cos_batch = check_against_reference(
            &format!("{} batch-token{batch_token}", tensor.name),
            &batch_reference,
            got_batch,
        )?;

        // Batched timing (one launch for all tokens, sync once per rep).
        let mut times = Vec::new();
        for _ in 0..batch_reps {
            let start = Instant::now();
            launch(
                &stream,
                func,
                &weights_dev,
                &xs_dev,
                &mut out_batch_dev,
                rows,
                cols,
                tokens,
                block_dim,
            )?;
            stream
                .synchronize()
                .map_err(|e| format!("batch synchronize {}: {e:?}", tensor.name))?;
            times.push(start.elapsed().as_secs_f64());
        }
        let batch_per_token_s = median(times) / tokens as f64;
        let batch_gb_s = tensor.len as f64 / batch_per_token_s / 1e9;

        // Single-token sync timing (launch + synchronize + host copyback).
        let mut host_out = vec![0.0f32; rows];
        let mut times = Vec::new();
        for _ in 0..sync_reps {
            let start = Instant::now();
            launch(
                &stream,
                func,
                &weights_dev,
                &x_dev,
                &mut out_dev,
                rows,
                cols,
                1,
                block_dim,
            )?;
            stream
                .synchronize()
                .map_err(|e| format!("sync synchronize {}: {e:?}", tensor.name))?;
            stream
                .memcpy_dtoh(&out_dev, &mut host_out)
                .map_err(|e| format!("sync copyback {}: {e:?}", tensor.name))?;
            times.push(start.elapsed().as_secs_f64());
        }
        let sync_gb_s = tensor.len as f64 / median(times) / 1e9;

        if !per_dtype_rates.iter().any(|(d, _, _)| *d == tensor.dtype) {
            per_dtype_rates.push((tensor.dtype, batch_gb_s, sync_gb_s));
        }
        println!(
            "{} {} rows={rows} cols={cols} bytes={} cuda_batch_gb_s={batch_gb_s:.2} \
             cuda_sync_gb_s={sync_gb_s:.2} cosine={cos:.6} batch_cosine={cos_batch:.6}",
            tensor.name,
            tensor.dtype.name(),
            tensor.len,
        );
    }

    // Byte-weighted GEMV time per token from the per-dtype largest-tensor
    // rates, exactly as ADR 0012 computed it for wgpu gemv2.
    let weighted = |rate_idx: usize| -> SpikeResult<f64> {
        let mut secs = 0.0f64;
        for (dtype, bytes_for_dtype) in dtype_bytes {
            let (_, batch_gb_s, sync_gb_s) =
                per_dtype_rates
                    .iter()
                    .find(|(d, _, _)| *d == dtype)
                    .ok_or_else(|| format!("no measured tensor for {dtype:?}"))?;
            let gb_s = if rate_idx == 0 {
                *batch_gb_s
            } else {
                *sync_gb_s
            };
            secs += bytes_for_dtype as f64 / (gb_s * 1e9);
        }
        Ok(secs)
    };
    let batch_ms = weighted(0)? * 1e3;
    let sync_ms = weighted(1)? * 1e3;
    let batch_gb_s = total_quant_bytes as f64 / (batch_ms / 1e3) / 1e9;
    let sync_gb_s = total_quant_bytes as f64 / (sync_ms / 1e3) / 1e9;
    println!(
        "per_dtype_gb_s: {}",
        per_dtype_rates
            .iter()
            .map(|(d, b, s)| format!("{}=batch{b:.2}/sync{s:.2}", d.name()))
            .collect::<Vec<_>>()
            .join(" ")
    );
    println!("byte_weighted_batch_ms_per_token: {batch_ms:.3} ({batch_gb_s:.1} GB/s)");
    println!("byte_weighted_sync_ms_per_token: {sync_ms:.3} ({sync_gb_s:.1} GB/s)");
    if batch_ms <= TARGET_MS_PER_TOKEN {
        println!("milestone_verdict: pass (byte-weighted batch <= {TARGET_MS_PER_TOKEN} ms/token)");
    } else {
        println!("milestone_verdict: below-milestone (byte-weighted batch > {TARGET_MS_PER_TOKEN} ms/token)");
    }
    Ok(())
}
