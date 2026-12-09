//! Scalar reference kernels.
//!
//! P1 ships correctness-first scalar code; P2 replaces the hot paths with fused
//! SIMD kernels and checks them against these functions.

use std::sync::OnceLock;

use rayon::prelude::*;

use crate::gguf::DType;
use crate::quant;
use crate::simd;

/// Worker threads for row-parallel matvec (`INF_THREADS` overrides, capped at
/// 64). The pool reads this value once when it is first created; changing the
/// environment afterwards does not resize it.
///
/// The default is the number of **physical** cores when the OS exposes it
/// (Linux `/proc/cpuinfo`, clamped to 16), otherwise half the logical count when
/// that exceeds 8. Decode is memory-bandwidth bound, so SMT siblings mostly
/// contend: on the 6800HS (8C/16T) 8 threads consistently beat 16 in the
/// recorded series. Gates that compare against the 16-thread profile set
/// `INF_THREADS=16` explicitly.
pub fn thread_count() -> usize {
    if let Ok(raw) = std::env::var("INF_THREADS") {
        if let Ok(n) = raw.parse::<usize>() {
            if n > 0 {
                return n.min(64);
            }
        }
    }
    if let Some(physical) = physical_core_count() {
        return physical.clamp(1, 16);
    }
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    if logical > 8 {
        (logical / 2).max(1)
    } else {
        logical
    }
}

/// Count physical cores via `/proc/cpuinfo` (`physical id` + `core id`).
///
/// Returns `None` off Linux or when the file does not carry both fields.
fn physical_core_count() -> Option<usize> {
    let text = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    let mut observed: Vec<(String, String)> = Vec::new();
    let mut physical: Option<String> = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("physical id") {
            physical = Some(rest.trim_start_matches([':', ' ', '\t']).to_string());
        } else if let Some(rest) = line.strip_prefix("core id") {
            if let Some(p) = physical.take() {
                let pair = (p, rest.trim_start_matches([':', ' ', '\t']).to_string());
                if !observed.contains(&pair) {
                    observed.push(pair);
                }
            }
        }
    }
    (!observed.is_empty()).then_some(observed.len())
}

/// Process-wide rayon pool sized by [`thread_count`].
///
/// A persistent pool matters: decode calls ~200 matvecs per token, and spawning
/// worker threads per call costs more than the kernels themselves.
fn pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(thread_count())
            .thread_name(|i| format!("inf-worker-{i}"))
            .build()
            .expect("failed to build the inf-engine worker pool")
    })
}

/// Run `f` on the engine's persistent worker pool.
///
/// Use this to nest rayon parallel iterators inside the same pool the
/// quantized kernels use; a bare `par_iter` would build a second global pool
/// with the wrong thread count.
pub fn pool_install<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    pool().install(f)
}

/// Worker threads in the persistent pool.
pub fn pool_threads() -> usize {
    pool().current_num_threads()
}

/// Dot product; both slices must have the same length.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// RMSNorm in place: `x * w / sqrt(mean(x^2) + eps)`.
pub fn rmsnorm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    debug_assert_eq!(x.len(), w.len());
    let n = x.len() as f32;
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / n;
    let scale = 1.0 / (mean_sq + eps).sqrt();
    for (v, wv) in x.iter_mut().zip(w) {
        *v = *v * scale * wv;
    }
}

/// RMSNorm returning a new vector.
pub fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut out = x.to_vec();
    rmsnorm_inplace(&mut out, w, eps);
    out
}

/// Numerically stable softmax in place.
pub fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for v in x.iter_mut() {
            *v *= inv;
        }
    }
}

/// SiLU / swish.
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Precomputed Neox-style (split-half) RoPE table.
///
/// For head dimension `d`, element `i < d/2` rotates with element `i + d/2` at
/// frequency `theta^(-2i/d)`. This matches the Qwen3 reference and llama.cpp's
/// `LLAMA_ROPE_TYPE_NEOX`.
pub struct RopeTable {
    half: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl RopeTable {
    pub fn new(head_dim: usize, max_pos: usize, theta: f32) -> Self {
        assert!(
            head_dim.is_multiple_of(2),
            "RoPE needs an even head dimension"
        );
        let half = head_dim / 2;
        let max_pos = max_pos.max(1);
        let mut cos = vec![0.0f32; max_pos * half];
        let mut sin = vec![0.0f32; max_pos * half];
        for pos in 0..max_pos {
            for i in 0..half {
                let freq = 1.0 / theta.powf(2.0 * i as f32 / head_dim as f32);
                let angle = pos as f32 * freq;
                cos[pos * half + i] = angle.cos();
                sin[pos * half + i] = angle.sin();
            }
        }
        Self { half, cos, sin }
    }

    pub fn half(&self) -> usize {
        self.half
    }

    pub fn max_positions(&self) -> usize {
        self.cos.len() / self.half
    }

    /// Cos/sin rows for `pos` (each `half` long), for backend RoPE calls.
    pub fn cos_sin(&self, pos: usize) -> (&[f32], &[f32]) {
        assert!(pos < self.max_positions(), "RoPE position out of range");
        let start = pos * self.half;
        (
            &self.cos[start..start + self.half],
            &self.sin[start..start + self.half],
        )
    }

    /// Rotate `n_heads` heads of `head_dim` at absolute position `pos`.
    pub fn apply(&self, x: &mut [f32], n_heads: usize, pos: usize) {
        let head_dim = self.half * 2;
        assert_eq!(x.len(), n_heads * head_dim);
        assert!(pos < self.max_positions(), "RoPE position out of range");
        for h in 0..n_heads {
            let base = h * head_dim;
            for i in 0..self.half {
                let c = self.cos[pos * self.half + i];
                let s = self.sin[pos * self.half + i];
                let a = x[base + i];
                let b = x[base + self.half + i];
                x[base + i] = a * c - b * s;
                x[base + self.half + i] = a * s + b * c;
            }
        }
    }
}

/// Validate a matvec invocation and return the per-row byte length.
fn check_matvec(
    dtype: DType,
    data: &[u8],
    n_rows: usize,
    x: &[f32],
    out: &[f32],
) -> Result<usize, String> {
    if out.len() != n_rows {
        return Err(format!(
            "matvec: out has {} rows, expected {n_rows}",
            out.len()
        ));
    }
    let block = dtype.block_size();
    if !x.len().is_multiple_of(block) {
        return Err(format!(
            "matvec: input width {} is not a multiple of block size {block} ({})",
            x.len(),
            dtype.name()
        ));
    }
    let row_bytes = (x.len() / block) * dtype.type_size();
    let expected = n_rows
        .checked_mul(row_bytes)
        .ok_or_else(|| "matvec: byte length overflow".to_string())?;
    if data.len() != expected {
        return Err(format!(
            "matvec: {} weight bytes for {n_rows} rows, expected {expected}",
            data.len()
        ));
    }
    Ok(row_bytes)
}

/// Row-parallel matrix-vector product: `out[r] = dot(row(r), x)`.
///
/// For Q8_0/Q4_K/Q6_K weights — the model weights used by the flagship models —
/// the activation vector is quantized once (Q8_0 or Q8_K) and rows run through
/// the fused kernels in [`crate::simd`]. Other dtypes keep the f32 reference
/// row dot.
pub fn matvec(
    dtype: DType,
    data: &[u8],
    n_rows: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    let row_bytes = check_matvec(dtype, data, n_rows, x, out)?;

    if let Some(activation) = quant::quantize_activation(dtype, x) {
        return matvec_quantized(dtype, data, n_rows, row_bytes, &activation, out);
    }

    // Validate the dtype once (skipped for an empty tensor, so a zero-row
    // matvec stays a no-op instead of slicing past an empty buffer).
    if n_rows > 0 {
        quant::dot_row(dtype, &data[..row_bytes], x)?;
    }

    let threads = pool().current_num_threads().min(n_rows).max(1);
    if threads == 1 || data.len() < (1 << 16) {
        for (r, o) in out.iter_mut().enumerate() {
            *o = quant::dot_row(dtype, &data[r * row_bytes..(r + 1) * row_bytes], x)?;
        }
        return Ok(());
    }

    let chunk = n_rows.div_ceil(threads);
    pool().install(|| {
        out.par_chunks_mut(chunk).enumerate().try_for_each(
            |(chunk_index, out_chunk)| -> Result<(), String> {
                let start_row = chunk_index * chunk;
                let rows = out_chunk.len();
                let chunk_data = &data[start_row * row_bytes..(start_row + rows) * row_bytes];
                for (j, o) in out_chunk.iter_mut().enumerate() {
                    *o = quant::dot_row(dtype, &chunk_data[j * row_bytes..(j + 1) * row_bytes], x)?;
                }
                Ok(())
            },
        )
    })
}

/// Batched matvec for prefill: `out[t][r] = dot(row(r), xs[t])`.
///
/// `xs` is row-major (`n_tokens × n_cols`) and `out` is row-major
/// (`n_tokens × n_rows`), matching the per-token callers' layouts. Work is
/// partitioned by weight rows and every worker walks all tokens for its rows,
/// so a weight row is loaded once per row block and then stays hot in L1
/// instead of being re-streamed from DRAM for every prompt token — the
/// difference between per-token matvec (the P1 prefill) and a blocked prefill
/// GEMM. (The nibbles are still decoded per token; a token-blocked micro-kernel
/// that also reuses the decoded weights is future work.)
///
/// The activation for each token is quantized once up front. Dtypes without a
/// fused activation layout fall back to the scalar row dot.
pub fn matvec_multi(
    dtype: DType,
    data: &[u8],
    n_rows: usize,
    xs: &[f32],
    n_tokens: usize,
    out: &mut [f32],
) -> Result<(), String> {
    if n_tokens == 0 {
        return if xs.is_empty() && out.is_empty() {
            Ok(())
        } else {
            Err("matvec_multi: zero tokens with non-empty buffers".to_string())
        };
    }
    if !xs.len().is_multiple_of(n_tokens) {
        return Err(format!(
            "matvec_multi: {} activation values do not split into {n_tokens} tokens",
            xs.len()
        ));
    }
    let n_cols = xs.len() / n_tokens;
    let expected_out = n_tokens
        .checked_mul(n_rows)
        .ok_or_else(|| "matvec_multi: output length overflow".to_string())?;
    if out.len() != expected_out {
        return Err(format!(
            "matvec_multi: out has {} values, expected {expected_out} ({n_tokens}x{n_rows})",
            out.len()
        ));
    }
    if n_rows == 0 {
        return Ok(());
    }
    let row_bytes = check_matvec(dtype, data, n_rows, &xs[..n_cols], &out[..n_rows])?;

    let activations: Option<Vec<quant::Activation>> = (0..n_tokens)
        .map(|t| quant::quantize_activation(dtype, &xs[t * n_cols..(t + 1) * n_cols]))
        .collect();

    // Split the token-major output into one row-chunk per worker: chunk `c`
    // owns rows `[c*chunk, (c+1)*chunk)` of every token. The pieces are
    // disjoint mutable slices, so this stays inside safe Rust.
    let threads = pool().current_num_threads().min(n_rows).max(1);
    let chunk = n_rows.div_ceil(threads);
    let mut by_chunk: Vec<Vec<&mut [f32]>> = (0..n_rows.div_ceil(chunk))
        .map(|_| Vec::with_capacity(n_tokens))
        .collect();
    for tok_out in out.chunks_mut(n_rows) {
        for (c, piece) in tok_out.chunks_mut(chunk).enumerate() {
            by_chunk[c].push(piece);
        }
    }

    pool().install(|| {
        by_chunk
            .par_iter_mut()
            .enumerate()
            .try_for_each(|(c, pieces)| -> Result<(), String> {
                let start_row = c * chunk;
                let rows = pieces.first().map_or(0, |p| p.len());
                for j in 0..rows {
                    let r = start_row + j;
                    let row = &data[r * row_bytes..(r + 1) * row_bytes];
                    if let Some(activations) = &activations {
                        for (t, piece) in pieces.iter_mut().enumerate() {
                            piece[j] = simd::dot(dtype, row, &activations[t]).ok_or_else(|| {
                                format!(
                                    "matvec_multi: no fused kernel for {} (unsupported pair or bad lengths)",
                                    dtype.name()
                                )
                            })?;
                        }
                    } else {
                        for (t, piece) in pieces.iter_mut().enumerate() {
                            piece[j] =
                                quant::dot_row(dtype, row, &xs[t * n_cols..(t + 1) * n_cols])?;
                        }
                    }
                }
                Ok(())
            })
    })
}

/// Quantized-activation row loop; the activation was quantized by the caller.
fn matvec_quantized(
    dtype: DType,
    data: &[u8],
    n_rows: usize,
    row_bytes: usize,
    activation: &quant::Activation,
    out: &mut [f32],
) -> Result<(), String> {
    let dot = |row: &[u8]| -> Result<f32, String> {
        simd::dot(dtype, row, activation).ok_or_else(|| {
            format!(
                "matvec: no fused kernel for {} (unsupported pair or bad lengths)",
                dtype.name()
            )
        })
    };

    let threads = pool().current_num_threads().min(n_rows).max(1);
    if threads == 1 || data.len() < (1 << 16) {
        for (r, o) in out.iter_mut().enumerate() {
            *o = dot(&data[r * row_bytes..(r + 1) * row_bytes])?;
        }
        return Ok(());
    }

    let chunk = n_rows.div_ceil(threads);
    pool().install(|| {
        out.par_chunks_mut(chunk).enumerate().try_for_each(
            |(chunk_index, out_chunk)| -> Result<(), String> {
                let start_row = chunk_index * chunk;
                let rows = out_chunk.len();
                let chunk_data = &data[start_row * row_bytes..(start_row + rows) * row_bytes];
                for (j, o) in out_chunk.iter_mut().enumerate() {
                    *o = dot(&chunk_data[j * row_bytes..(j + 1) * row_bytes])?;
                }
                Ok(())
            },
        )
    })
}

/// Naive dequantize-to-f32 matvec: the benchmark baseline for the fused
/// kernels. Not used by inference.
pub fn matvec_dequant_f32(
    dtype: DType,
    data: &[u8],
    n_rows: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    let row_bytes = check_matvec(dtype, data, n_rows, x, out)?;
    matvec_dequant_rows(dtype, data, n_rows, row_bytes, x, out)
}

/// Reference path for the P2 self-parity gate: dequantize weights to f32 but
/// keep the fused path's activation quantization, isolating the weight-kernel
/// arithmetic (a full f32-activation reference is [`matvec_dequant_f32`]).
pub fn matvec_dequant_weights(
    dtype: DType,
    data: &[u8],
    n_rows: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    let row_bytes = check_matvec(dtype, data, n_rows, x, out)?;
    match quant::quantize_activation(dtype, x) {
        Some(activation) => {
            let mut dequantized = vec![0.0f32; x.len()];
            quant::dequantize_activation(&activation, &mut dequantized);
            matvec_dequant_rows(dtype, data, n_rows, row_bytes, &dequantized, out)
        }
        None => matvec_dequant_rows(dtype, data, n_rows, row_bytes, x, out),
    }
}

/// Dequantize each row to f32 and dot it against `activation`.
fn matvec_dequant_rows(
    dtype: DType,
    data: &[u8],
    n_rows: usize,
    row_bytes: usize,
    activation: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    let threads = pool().current_num_threads().min(n_rows).max(1);
    if threads == 1 || data.len() < (1 << 16) {
        let mut scratch = vec![0.0f32; activation.len()];
        for (r, o) in out.iter_mut().enumerate() {
            quant::dequantize(
                dtype,
                &data[r * row_bytes..(r + 1) * row_bytes],
                &mut scratch,
            )?;
            *o = dot(&scratch, activation);
        }
        return Ok(());
    }

    let chunk = n_rows.div_ceil(threads);
    pool().install(|| {
        out.par_chunks_mut(chunk).enumerate().try_for_each(
            |(chunk_index, out_chunk)| -> Result<(), String> {
                let start_row = chunk_index * chunk;
                let rows = out_chunk.len();
                let chunk_data = &data[start_row * row_bytes..(start_row + rows) * row_bytes];
                let mut scratch = vec![0.0f32; activation.len()];
                for (j, o) in out_chunk.iter_mut().enumerate() {
                    quant::dequantize(
                        dtype,
                        &chunk_data[j * row_bytes..(j + 1) * row_bytes],
                        &mut scratch,
                    )?;
                    *o = dot(&scratch, activation);
                }
                Ok(())
            },
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rmsnorm_matches_hand_computation() {
        let x = [1.0f32, 2.0, 3.0, 4.0];
        let w = [1.0f32; 4];
        let out = rmsnorm(&x, &w, 0.0);
        let rms = (30.0f32 / 4.0).sqrt();
        for (a, b) in out.iter().zip(&x) {
            assert!((a - b / rms).abs() < 1e-6);
        }
    }

    #[test]
    fn softmax_is_stable_and_normalized() {
        let mut x = [1000.0f32, 1001.0, 999.0];
        softmax_inplace(&mut x);
        assert!((x.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(x[1] > x[0] && x[0] > x[2]);
    }

    #[test]
    fn rope_rotates_split_halves() {
        // theta = 1 so every frequency is 1; at pos 1, half 0 rotates by 1 rad.
        let table = RopeTable::new(4, 8, 1.0);
        let mut x = [1.0f32, 0.0, 0.0, 0.0];
        table.apply(&mut x, 1, 1);
        let (c, s) = (1.0f32.cos(), 1.0f32.sin());
        assert!((x[0] - c).abs() < 1e-6);
        assert!((x[2] - s).abs() < 1e-6);
        assert!((x[1]).abs() < 1e-6);
        assert!((x[3]).abs() < 1e-6);
    }

    #[test]
    fn rope_position_zero_is_identity() {
        let table = RopeTable::new(8, 4, 1e6);
        let mut x: Vec<f32> = (0..8).map(|i| i as f32 + 0.5).collect();
        let before = x.clone();
        table.apply(&mut x, 1, 0);
        for (a, b) in x.iter().zip(&before) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn matvec_multi_matches_per_token_matvec() {
        use crate::bench_support::{synthetic_activation, synthetic_weights};

        for &(dtype, n_rows, n_cols) in &[
            (DType::Q4K, 16, 512),
            (DType::Q5K, 16, 512),
            (DType::Q6K, 16, 512),
            (DType::Q8_0, 16, 256),
            (DType::Q4_0, 16, 256),
        ] {
            let weights = synthetic_weights(dtype, n_rows, n_cols, 31);
            let n_tokens = 4;
            let xs = synthetic_activation(n_tokens * n_cols, 32);
            let mut multi = vec![0.0f32; n_tokens * n_rows];
            matvec_multi(dtype, &weights, n_rows, &xs, n_tokens, &mut multi).unwrap();

            let mut single = vec![0.0f32; n_tokens * n_rows];
            for t in 0..n_tokens {
                matvec(
                    dtype,
                    &weights,
                    n_rows,
                    &xs[t * n_cols..(t + 1) * n_cols],
                    &mut single[t * n_rows..(t + 1) * n_rows],
                )
                .unwrap();
            }
            assert_eq!(multi, single, "{dtype:?}: batched and per-token differ");
        }
    }

    #[test]
    fn matvec_multi_matches_per_token_on_f32_fallback() {
        let n_rows = 3;
        let n_cols = 6;
        let n_tokens = 2;
        let data: Vec<u8> = (0..n_rows * n_cols)
            .flat_map(|i| (i as f32 * 0.5 - 4.0).to_le_bytes())
            .collect();
        let xs: Vec<f32> = (0..n_tokens * n_cols)
            .map(|i| (i as f32) * 0.25 - 1.0)
            .collect();
        let mut multi = vec![0.0f32; n_tokens * n_rows];
        matvec_multi(DType::F32, &data, n_rows, &xs, n_tokens, &mut multi).unwrap();
        let mut single = vec![0.0f32; n_tokens * n_rows];
        for t in 0..n_tokens {
            matvec(
                DType::F32,
                &data,
                n_rows,
                &xs[t * n_cols..(t + 1) * n_cols],
                &mut single[t * n_rows..(t + 1) * n_rows],
            )
            .unwrap();
        }
        assert_eq!(multi, single);
    }

    #[test]
    fn matvec_multi_rejects_bad_shapes() {
        let weights = vec![0u8; 144];
        let mut out = vec![0.0f32; 2];
        assert!(matvec_multi(DType::Q4K, &weights, 1, &[0.0; 300], 2, &mut out).is_err());
        assert!(matvec_multi(DType::Q4K, &weights, 1, &[0.0; 512], 1, &mut out).is_err());
        assert!(matvec_multi(DType::Q4K, &weights, 1, &[0.0; 512], 1, &mut []).is_err());
        assert!(matvec_multi(DType::Q4K, &[], 0, &[], 0, &mut []).is_ok());
    }

    #[test]
    fn matvec_zero_rows_is_ok() {
        let x = [0.5f32; 256];
        let mut out: [f32; 0] = [];
        assert!(matvec(DType::F32, &[], 0, &x[..4], &mut out).is_ok());
        assert!(matvec(DType::Q4K, &[], 0, &x, &mut out).is_ok());
        assert!(matvec(DType::Q8_0, &[], 0, &x, &mut out).is_ok());
    }

    #[test]
    fn matvec_rejects_bad_shapes() {
        let data = vec![0u8; 34];
        let mut out = [0.0f32; 1];
        assert!(matvec(DType::Q8_0, &data, 1, &[0.0; 33], &mut out).is_err());
        assert!(matvec(DType::Q8_0, &data, 2, &[0.0; 32], &mut out).is_err());
        assert!(matvec(DType::Q8_0, &data, 1, &[0.0; 32], &mut out).is_ok());
    }

    #[test]
    fn matvec_f32_matches_dot() {
        let w = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let data: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x = [0.5f32, 0.25, 0.125];
        let mut out = [0.0f32; 2];
        matvec(DType::F32, &data, 2, &x, &mut out).unwrap();
        assert!((out[0] - dot(&w[..3], &x)).abs() < 1e-6);
        assert!((out[1] - dot(&w[3..], &x)).abs() < 1e-6);
    }
}
