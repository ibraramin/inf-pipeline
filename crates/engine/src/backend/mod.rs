//! Pluggable compute backend (CPU reference and wgpu GPU) — P4a foundations.
//!
//! The engines dispatch single-vector matvecs through [`Backend::matvec`]
//! when a backend is attached; prefill (`matvec_multi`) stays on the CPU
//! path in P4a. RMSNorm/RoPE/KV are exposed on the trait for the GPU
//! migration that follows.
//!
//! P4a scope (founder split decision): attention, the gated delta net,
//! GEMM/GPU prefill, per-layer dumps, and perf/VRAM gates are deferred to
//! P4b. Unsupported-dtype and prefill fallbacks to CPU are explicit in P4a:
//! the engines count them (`cpu_fallback_count`) and log the first per kind.

pub mod wgpu_backend;

pub use wgpu_backend::WgpuBackend;

use std::sync::Mutex;

use crate::gguf::DType;
use crate::ops;

/// Device/accounting summary for one backend.
#[derive(Debug, Clone)]
pub struct BackendInfo {
    pub kind: String,
    pub device_name: String,
    pub backend: String,
    pub max_storage_buffer_binding_size: u64,
    pub max_buffer_size: u64,
    pub vram_bytes: u64,
    pub live_tensor_bytes: u64,
}

/// KV cache storage behind a backend.
pub trait KvStore: Send + Sync {
    fn write(&self, layer: usize, is_key: bool, pos: usize, data: &[f32]) -> Result<(), String>;
    fn read(&self, layer: usize, is_key: bool, pos: usize) -> Result<Vec<f32>, String>;
    fn bytes(&self) -> usize;
}

/// Compute backend contract.
pub trait Backend: Send + Sync {
    fn kind(&self) -> &'static str;
    fn info(&self) -> BackendInfo;
    fn supports_dtype(&self, d: DType) -> bool;
    /// `key` must uniquely identify one immutable tensor for the backend
    /// instance's lifetime; a `WgpuBackend` is single-model (do not reuse
    /// across models), and `data` for a given key must never change.
    fn matvec(
        &self,
        key: &str,
        dtype: DType,
        data: &[u8],
        n_rows: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), String>;
    fn rmsnorm(&self, x: &[f32], w: &[f32], eps: f32) -> Result<Vec<f32>, String>;
    /// Partial RoPE: pairs `(i, i + rot_dim/2)` for `i < rot_dim/2`, per head.
    /// `cos`/`sin` have length `rot_dim / 2`.
    fn rope(
        &self,
        x: &mut [f32],
        cos: &[f32],
        sin: &[f32],
        n_heads: usize,
        head_dim: usize,
        rot_dim: usize,
    ) -> Result<(), String>;
    fn reserve_kv(
        &self,
        n_layer: usize,
        kv_dim: usize,
        max_pos: usize,
    ) -> Result<Box<dyn KvStore>, String>;
    fn vram_bytes(&self) -> u64;
}

/// Shared validation for partial-RoPE calls (CPU and GPU must agree).
pub(crate) fn check_rope(
    x_len: usize,
    cos: &[f32],
    sin: &[f32],
    n_heads: usize,
    head_dim: usize,
    rot_dim: usize,
) -> Result<(), String> {
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(format!(
            "rope: head_dim {head_dim} must be a positive even number"
        ));
    }
    if rot_dim == 0 || !rot_dim.is_multiple_of(2) {
        return Err(format!(
            "rope: rot_dim {rot_dim} must be a positive even number"
        ));
    }
    if rot_dim > head_dim {
        return Err(format!(
            "rope: rot_dim {rot_dim} exceeds head_dim {head_dim}"
        ));
    }
    let half = rot_dim / 2;
    if cos.len() != half || sin.len() != half {
        return Err(format!(
            "rope: cos/sin must have length {half}, got {} / {}",
            cos.len(),
            sin.len()
        ));
    }
    let expected = n_heads
        .checked_mul(head_dim)
        .ok_or_else(|| "rope: shape overflow".to_string())?;
    if x_len != expected {
        return Err(format!(
            "rope: x has {x_len} values, expected {n_heads} heads x {head_dim} dim"
        ));
    }
    Ok(())
}

/// In-place partial RoPE on CPU (shared reference semantics).
pub(crate) fn rope_partial_cpu(
    x: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    n_heads: usize,
    head_dim: usize,
    rot_dim: usize,
) -> Result<(), String> {
    check_rope(x.len(), cos, sin, n_heads, head_dim, rot_dim)?;
    let half = rot_dim / 2;
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let a = x[base + i];
            let b = x[base + half + i];
            let c = cos[i];
            let s = sin[i];
            x[base + i] = a * c - b * s;
            x[base + half + i] = a * s + b * c;
        }
    }
    Ok(())
}

/// Validate matvec shapes exactly like `ops::check_matvec`; returns row bytes.
pub(crate) fn check_matvec(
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

struct CpuKvInner {
    n_layer: usize,
    kv_dim: usize,
    max_pos: usize,
    keys: Vec<f32>,
    values: Vec<f32>,
}

/// Vec-backed CPU KV store.
pub struct CpuKvStore {
    inner: Mutex<CpuKvInner>,
}

impl CpuKvStore {
    fn new(n_layer: usize, kv_dim: usize, max_pos: usize) -> Result<Self, String> {
        if n_layer == 0 || kv_dim == 0 || max_pos == 0 {
            return Err(format!(
                "reserve_kv: dimensions must be positive, got layer={n_layer} kv_dim={kv_dim} max_pos={max_pos}"
            ));
        }
        let count = n_layer
            .checked_mul(max_pos)
            .and_then(|n| n.checked_mul(kv_dim))
            .ok_or_else(|| "reserve_kv: size overflow".to_string())?;
        Ok(Self {
            inner: Mutex::new(CpuKvInner {
                n_layer,
                kv_dim,
                max_pos,
                keys: vec![0.0f32; count],
                values: vec![0.0f32; count],
            }),
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, CpuKvInner> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn slice(
        inner: &CpuKvInner,
        layer: usize,
        pos: usize,
    ) -> Result<std::ops::Range<usize>, String> {
        if layer >= inner.n_layer {
            return Err(format!(
                "kv: layer {layer} out of range ({} layers)",
                inner.n_layer
            ));
        }
        if pos >= inner.max_pos {
            return Err(format!(
                "kv: pos {pos} out of range ({} positions)",
                inner.max_pos
            ));
        }
        let start = (layer * inner.max_pos + pos) * inner.kv_dim;
        Ok(start..start + inner.kv_dim)
    }
}

impl KvStore for CpuKvStore {
    fn write(&self, layer: usize, is_key: bool, pos: usize, data: &[f32]) -> Result<(), String> {
        let mut inner = self.lock();
        if data.len() != inner.kv_dim {
            return Err(format!(
                "kv write: {} values, expected kv_dim {}",
                data.len(),
                inner.kv_dim
            ));
        }
        let range = Self::slice(&inner, layer, pos)?;
        let dst = if is_key {
            &mut inner.keys[range]
        } else {
            &mut inner.values[range]
        };
        dst.copy_from_slice(data);
        Ok(())
    }

    fn read(&self, layer: usize, is_key: bool, pos: usize) -> Result<Vec<f32>, String> {
        let inner = self.lock();
        let range = Self::slice(&inner, layer, pos)?;
        let src = if is_key {
            &inner.keys[range]
        } else {
            &inner.values[range]
        };
        Ok(src.to_vec())
    }

    fn bytes(&self) -> usize {
        let inner = self.lock();
        (inner.keys.len() + inner.values.len()) * std::mem::size_of::<f32>()
    }
}

/// Reference CPU backend: every kernel delegates to `ops`/`quant`.
#[derive(Debug, Default)]
pub struct CpuBackend;

impl Backend for CpuBackend {
    fn kind(&self) -> &'static str {
        "cpu"
    }

    fn info(&self) -> BackendInfo {
        BackendInfo {
            kind: "cpu".to_string(),
            device_name: "cpu".to_string(),
            backend: "cpu".to_string(),
            max_storage_buffer_binding_size: 0,
            max_buffer_size: 0,
            vram_bytes: 0,
            live_tensor_bytes: 0,
        }
    }

    fn supports_dtype(&self, d: DType) -> bool {
        // Types the scalar `quant::dequantize` reference (and therefore
        // `ops::matvec`'s fallback row dot) implements.
        matches!(
            d,
            DType::F32
                | DType::F16
                | DType::BF16
                | DType::F64
                | DType::Q4_0
                | DType::Q4_1
                | DType::Q5_0
                | DType::Q5_1
                | DType::Q8_0
                | DType::Q8_1
                | DType::Q4K
                | DType::Q5K
                | DType::Q6K
        )
    }

    fn matvec(
        &self,
        _key: &str,
        dtype: DType,
        data: &[u8],
        n_rows: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        check_matvec(dtype, data, n_rows, x, out)?;
        ops::matvec(dtype, data, n_rows, x, out)
    }

    fn rmsnorm(&self, x: &[f32], w: &[f32], eps: f32) -> Result<Vec<f32>, String> {
        if x.is_empty() {
            return Err("rmsnorm: empty input".to_string());
        }
        if x.len() != w.len() {
            return Err(format!(
                "rmsnorm: x has {} values, w has {}",
                x.len(),
                w.len()
            ));
        }
        Ok(ops::rmsnorm(x, w, eps))
    }

    fn rope(
        &self,
        x: &mut [f32],
        cos: &[f32],
        sin: &[f32],
        n_heads: usize,
        head_dim: usize,
        rot_dim: usize,
    ) -> Result<(), String> {
        rope_partial_cpu(x, cos, sin, n_heads, head_dim, rot_dim)
    }

    fn reserve_kv(
        &self,
        n_layer: usize,
        kv_dim: usize,
        max_pos: usize,
    ) -> Result<Box<dyn KvStore>, String> {
        Ok(Box::new(CpuKvStore::new(n_layer, kv_dim, max_pos)?))
    }

    fn vram_bytes(&self) -> u64 {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant;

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

    fn expected_rope_partial(
        x: &[f32],
        n_heads: usize,
        head_dim: usize,
        rot_dim: usize,
        pos: usize,
        theta: f32,
    ) -> Vec<f32> {
        let half = rot_dim / 2;
        let mut out = x.to_vec();
        for h in 0..n_heads {
            let base = h * head_dim;
            for i in 0..half {
                let freq = 1.0 / theta.powf(2.0 * i as f32 / rot_dim as f32);
                let angle = pos as f32 * freq;
                let (c, s) = (angle.cos(), angle.sin());
                let a = x[base + i];
                let b = x[base + half + i];
                out[base + i] = a * c - b * s;
                out[base + half + i] = a * s + b * c;
            }
        }
        out
    }

    #[test]
    fn cpu_backend_matches_ops() {
        let backend = CpuBackend;
        assert_eq!(backend.kind(), "cpu");
        assert_eq!(backend.info().device_name, "cpu");
        assert_eq!(backend.vram_bytes(), 0);

        // matvec (Q8_0): compare against ops::matvec.
        let mut lcg = Lcg(0x1234_5678);
        let (rows, cols) = (5usize, 64usize);
        let mut data = Vec::new();
        for _ in 0..(rows * cols / 32) {
            data.extend_from_slice(&half::f16::from_f32(0.01).to_bits().to_le_bytes());
            for _ in 0..32 {
                data.push((lcg.next_f32() * 127.0) as i8 as u8);
            }
        }
        let x: Vec<f32> = (0..cols).map(|_| lcg.next_f32()).collect();
        let mut expected = vec![0.0f32; rows];
        ops::matvec(DType::Q8_0, &data, rows, &x, &mut expected).unwrap();
        let mut got = vec![0.0f32; rows];
        backend
            .matvec("t", DType::Q8_0, &data, rows, &x, &mut got)
            .unwrap();
        for (a, b) in expected.iter().zip(&got) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
        // Bad shapes are errors, not panics.
        assert!(backend
            .matvec("t", DType::Q8_0, &data[..10], rows, &x, &mut got)
            .is_err());
        assert!(backend.rmsnorm(&[1.0, 2.0], &[1.0], 1e-5).is_err());
        assert!(backend.rmsnorm(&[], &[], 1e-5).is_err());

        // rmsnorm vs ops.
        let x: Vec<f32> = (0..37).map(|_| lcg.next_f32()).collect();
        let w: Vec<f32> = (0..37).map(|_| lcg.next_f32().abs() + 0.25).collect();
        let got = backend.rmsnorm(&x, &w, 1e-5).unwrap();
        let expected = ops::rmsnorm(&x, &w, 1e-5);
        for (a, b) in expected.iter().zip(&got) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }

        // Partial rope vs manual formula (rot_dim < head_dim).
        let (heads, head_dim, rot_dim, pos) = (3usize, 128usize, 64usize, 7usize);
        let mut x: Vec<f32> = (0..heads * head_dim).map(|_| lcg.next_f32()).collect();
        let half = rot_dim / 2;
        let (mut cos, mut sin) = (vec![0.0f32; half], vec![0.0f32; half]);
        for i in 0..half {
            let freq = 1.0f32.powf(0.0) / 10000f32.powf(2.0 * i as f32 / rot_dim as f32);
            let angle = pos as f32 * freq;
            cos[i] = angle.cos();
            sin[i] = angle.sin();
        }
        let expected = expected_rope_partial(&x, heads, head_dim, rot_dim, pos, 10000.0);
        backend
            .rope(&mut x, &cos, &sin, heads, head_dim, rot_dim)
            .unwrap();
        for (a, b) in expected.iter().zip(&x) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
        // Elements at/after rot_dim are untouched.
        for h in 0..heads {
            for i in rot_dim..head_dim {
                assert_eq!(x[h * head_dim + i], {
                    // recompute original is unnecessary: expected shares values
                    expected[h * head_dim + i]
                });
            }
        }
        // Bad rope shapes error.
        assert!(backend
            .rope(&mut x, &cos[..4], &sin, heads, head_dim, rot_dim)
            .is_err());

        // quantize_activation is the CPU path's activation contract (smoke).
        assert!(quant::quantize_activation(DType::Q8_0, &[0.0f32; 32]).is_some());
    }

    #[test]
    fn cpu_kv_roundtrip() {
        let backend = CpuBackend;
        let kv = backend.reserve_kv(2, 4, 8).unwrap();
        kv.write(1, true, 3, &[1.0, 2.0, 3.0, 4.0]).unwrap();
        assert_eq!(kv.read(1, true, 3).unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(kv.read(1, false, 3).unwrap(), vec![0.0; 4]);
        assert!(kv.write(2, true, 0, &[0.0; 4]).is_err());
        assert!(kv.write(0, true, 8, &[0.0; 4]).is_err());
        assert!(kv.write(0, true, 0, &[0.0; 3]).is_err());
        assert_eq!(kv.bytes(), 2 * 2 * 8 * 4 * 4);
    }
}
