//! Scalar reference kernels.
//!
//! P1 ships correctness-first scalar code; P2 replaces the hot paths with fused
//! SIMD kernels and checks them against these functions.

use crate::gguf::DType;
use crate::quant;

/// Worker threads for row-parallel matvec (`INF_THREADS` overrides).
pub fn thread_count() -> usize {
    if let Ok(raw) = std::env::var("INF_THREADS") {
        if let Ok(n) = raw.parse::<usize>() {
            if n > 0 {
                return n;
            }
        }
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(16)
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
        assert!(head_dim % 2 == 0, "RoPE needs an even head dimension");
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

/// Row-parallel matrix-vector product: `out[r] = dot(row(r), x)`.
pub fn matvec(
    dtype: DType,
    data: &[u8],
    n_rows: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    if out.len() != n_rows {
        return Err(format!(
            "matvec: out has {} rows, expected {n_rows}",
            out.len()
        ));
    }
    let block = dtype.block_size();
    if x.len() % block != 0 {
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
    // Validate the dtype once; the per-row calls below cannot fail afterwards.
    quant::dot_row(dtype, &data[..row_bytes], x)?;

    let threads = thread_count().min(n_rows).max(1);
    if threads == 1 || row_bytes.saturating_mul(n_rows) < (1 << 16) {
        for (r, o) in out.iter_mut().enumerate() {
            *o = quant::dot_row(dtype, &data[r * row_bytes..(r + 1) * row_bytes], x)?;
        }
        return Ok(());
    }

    let chunk = n_rows.div_ceil(threads);
    let results: Vec<Result<(), String>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for (chunk_index, out_chunk) in out.chunks_mut(chunk).enumerate() {
            let start_row = chunk_index * chunk;
            let rows = out_chunk.len();
            let chunk_data = &data[start_row * row_bytes..(start_row + rows) * row_bytes];
            handles.push(scope.spawn(move || -> Result<(), String> {
                for (j, o) in out_chunk.iter_mut().enumerate() {
                    *o = quant::dot_row(dtype, &chunk_data[j * row_bytes..(j + 1) * row_bytes], x)?;
                }
                Ok(())
            }));
        }
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err("matvec: worker thread panicked".to_string()))
            })
            .collect()
    });
    results.into_iter().collect()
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
