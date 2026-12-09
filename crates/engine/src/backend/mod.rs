//! Pluggable compute backend (CPU reference and wgpu GPU).
//!
//! The engines dispatch single-vector matvecs through [`Backend::matvec`]
//! and batched prefill projections through [`Backend::matvec_multi`] when a
//! backend is attached and supports the dtype. P4b-a landed: attention
//! decode runs on the GPU KV store, the gated delta net recurrent step runs
//! behind [`GdnStore`], and RMSNorm/RoPE/KV are wired into both engines via
//! this trait. Errors from backend kernels propagate — there is no silent
//! CPU fallback for the wired paths (unsupported-dtype matvec/matvec_multi
//! and reference-f32 fallbacks stay explicit and counted in the engines;
//! qwen3 prefill routes through `matvec_multi` when supported, with no
//! fallback count on that path).
//! Still host when a backend is attached: per-head QK norms, embedding-row
//! dequant, GDN conv/gates/L2/gated-norm, qwen3 prefill norms/RoPE/attention,
//! and host sampling.
//!
//! Still deferred: chunked prefill, per-layer dumps, and perf/VRAM gates.
//! GPU KV sessions are capped at 8192 positions
//! (`reserve_kv(..., min(context_length, 8192))` in the engines).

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
    /// Reset the attention bound to `len` positions (session reset /
    /// rollback). Writes at or after `len` extend it again.
    fn truncate(&self, len: usize) -> Result<(), String> {
        let _ = len;
        Err("truncate not implemented".to_string())
    }
    /// Single-position attention decode over positions `0..=pos`.
    ///
    /// `q` layout: head `h` query at `q[h*q_stride .. +head_dim]`; the
    /// optional gate (sigmoid applied per element to the head output) at
    /// `q[h*q_stride + gate_offset .. +head_dim]`, where
    /// `gate_offset == u32::MAX` means no gate. `kv_head = h / (n_head/n_kv)`.
    /// `out` has length `n_head * head_dim`.
    #[allow(clippy::too_many_arguments)]
    fn attention_decode(
        &self,
        q: &[f32],
        layer: usize,
        pos: usize,
        n_head: usize,
        n_kv: usize,
        head_dim: usize,
        q_stride: usize,
        gate_offset: u32,
        scale: f32,
        out: &mut [f32],
    ) -> Result<(), String> {
        let _ = (
            q,
            layer,
            pos,
            n_head,
            n_kv,
            head_dim,
            q_stride,
            gate_offset,
            scale,
            out,
        );
        Err("attention_decode not implemented".to_string())
    }
}

/// Recurrent gated-delta-net state behind a backend (one delta matrix per
/// head). `step` mirrors the CPU `delta_step` order exactly: decay by
/// `exp(gate)`, `delta = beta * (v - S^T k)`, rank-1 update `S += delta x k`
/// (transposed row-major layout), output `S^T q * scale`.
pub trait GdnStore: Send + Sync {
    #[allow(clippy::too_many_arguments)]
    fn step(
        &self,
        head: usize,
        k: &[f32],
        v: &[f32],
        q: &[f32],
        gate: f32,
        beta: f32,
        scale: f32,
        out: &mut [f32],
    ) -> Result<(), String>;
    fn reset(&self) -> Result<(), String>;
    /// Raw state matrix for `head` (test/debug).
    fn read_state(&self, head: usize) -> Result<Vec<f32>, String>;
    fn state_dim(&self) -> usize;
    fn n_heads(&self) -> usize;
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
    /// Batched matvec: `out[t * n_rows + r] = dot(row(r), xs[t])` for
    /// `t in 0..n_tokens`, `xs` row-major (`n_tokens x n_cols`).
    ///
    /// Default implementation validates shapes mirroring
    /// `ops::matvec_multi` and loops over [`Self::matvec`] per token.
    /// Backends with a batched kernel override this.
    #[allow(clippy::too_many_arguments)]
    fn matvec_multi(
        &self,
        key: &str,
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
        for t in 0..n_tokens {
            self.matvec(
                key,
                dtype,
                data,
                n_rows,
                &xs[t * n_cols..(t + 1) * n_cols],
                &mut out[t * n_rows..(t + 1) * n_rows],
            )?;
        }
        Ok(())
    }
    fn rmsnorm(&self, x: &[f32], w: &[f32], eps: f32) -> Result<Vec<f32>, String>;
    /// Partial RoPE: pairs `(i, i + rot_dim/2)` for `i < rot_dim/2` within
    /// the first `rot_dim` of each head; heads are `head_stride` apart in
    /// `x` (stride between heads, may exceed `head_dim`). `cos`/`sin` have
    /// length `rot_dim / 2`.
    #[allow(clippy::too_many_arguments)]
    fn rope(
        &self,
        x: &mut [f32],
        cos: &[f32],
        sin: &[f32],
        n_heads: usize,
        head_dim: usize,
        rot_dim: usize,
        head_stride: usize,
    ) -> Result<(), String>;
    fn reserve_kv(
        &self,
        n_layer: usize,
        kv_dim: usize,
        max_pos: usize,
    ) -> Result<Box<dyn KvStore>, String>;
    /// Reserve recurrent delta-net state (`n_heads` matrices of
    /// `state_dim x state_dim`). Default: not implemented.
    fn reserve_gdn(&self, n_heads: usize, state_dim: usize) -> Result<Box<dyn GdnStore>, String> {
        let _ = (n_heads, state_dim);
        Err("reserve_gdn not implemented".to_string())
    }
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
    head_stride: usize,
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
    if head_stride < head_dim {
        return Err(format!(
            "rope: head_stride {head_stride} is smaller than head_dim {head_dim}"
        ));
    }
    let needed = if n_heads == 0 {
        0
    } else {
        (n_heads - 1)
            .checked_mul(head_stride)
            .and_then(|n| n.checked_add(head_dim))
            .ok_or_else(|| "rope: shape overflow".to_string())?
    };
    if x_len < needed {
        return Err(format!(
            "rope: x has {x_len} values, expected at least {needed} \
             ({n_heads} heads x {head_dim} dim at stride {head_stride})"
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
    head_stride: usize,
) -> Result<(), String> {
    check_rope(x.len(), cos, sin, n_heads, head_dim, rot_dim, head_stride)?;
    let half = rot_dim / 2;
    for h in 0..n_heads {
        let base = h * head_stride;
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
    /// Attention bound: positions `0..len` are valid.
    len: usize,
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
                len: 0,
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
        if pos >= inner.len {
            inner.len = pos + 1;
        }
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

    fn truncate(&self, len: usize) -> Result<(), String> {
        let mut inner = self.lock();
        if len > inner.max_pos {
            return Err(format!(
                "kv truncate: len {len} exceeds {} positions",
                inner.max_pos
            ));
        }
        inner.len = len;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_decode(
        &self,
        q: &[f32],
        layer: usize,
        pos: usize,
        n_head: usize,
        n_kv: usize,
        head_dim: usize,
        q_stride: usize,
        gate_offset: u32,
        scale: f32,
        out: &mut [f32],
    ) -> Result<(), String> {
        validate_attention(
            layer,
            pos,
            n_head,
            n_kv,
            head_dim,
            q_stride,
            gate_offset,
            q.len(),
            out.len(),
        )?;
        let inner = self.lock();
        if layer >= inner.n_layer {
            return Err(format!(
                "kv attention: layer {layer} out of range ({} layers)",
                inner.n_layer
            ));
        }
        if n_kv * head_dim != inner.kv_dim {
            return Err(format!(
                "kv attention: n_kv*head_dim {} != kv_dim {}",
                n_kv * head_dim,
                inner.kv_dim
            ));
        }
        if pos >= inner.max_pos {
            return Err(format!(
                "kv attention: pos {pos} out of range ({} positions)",
                inner.max_pos
            ));
        }
        if pos >= inner.len {
            return Err(format!(
                "kv attention: pos {pos} beyond written length {}",
                inner.len
            ));
        }
        let group = n_head / n_kv;
        let layer_base = layer * inner.max_pos * inner.kv_dim;
        let mut scores = vec![0.0f32; pos + 1];
        out.fill(0.0);
        for h in 0..n_head {
            let kv_head = h / group;
            let q_head = &q[h * q_stride..h * q_stride + head_dim];
            for (t, score) in scores.iter_mut().enumerate() {
                let kbase = layer_base + (t * inner.kv_dim + kv_head * head_dim);
                let key = &inner.keys[kbase..kbase + head_dim];
                *score = ops::dot(q_head, key) * scale;
            }
            ops::softmax_inplace(&mut scores);
            let out_head = &mut out[h * head_dim..(h + 1) * head_dim];
            for (t, &p) in scores.iter().enumerate() {
                let vbase = layer_base + (t * inner.kv_dim + kv_head * head_dim);
                let value = &inner.values[vbase..vbase + head_dim];
                for (o, vv) in out_head.iter_mut().zip(value) {
                    *o += p * vv;
                }
            }
            if gate_offset != u32::MAX {
                let goff = gate_offset as usize;
                let gate = &q[h * q_stride + goff..h * q_stride + goff + head_dim];
                for (o, &g) in out_head.iter_mut().zip(gate) {
                    *o *= 1.0 / (1.0 + (-g).exp());
                }
            }
        }
        Ok(())
    }
}

/// Shared shape validation for `attention_decode` (CPU and GPU stores).
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_attention(
    _layer: usize,
    _pos: usize,
    n_head: usize,
    n_kv: usize,
    head_dim: usize,
    q_stride: usize,
    gate_offset: u32,
    q_len: usize,
    out_len: usize,
) -> Result<(), String> {
    if n_kv == 0 || head_dim == 0 || n_head == 0 {
        return Err(format!(
            "kv attention: n_head={n_head} n_kv={n_kv} head_dim={head_dim} must be positive"
        ));
    }
    if !n_head.is_multiple_of(n_kv) {
        return Err(format!(
            "kv attention: n_head {n_head} is not a multiple of n_kv {n_kv}"
        ));
    }
    if q_stride < head_dim {
        return Err(format!(
            "kv attention: q_stride {q_stride} smaller than head_dim {head_dim}"
        ));
    }
    let need_gate = if gate_offset == u32::MAX {
        head_dim
    } else {
        let goff = gate_offset as usize;
        match goff.checked_add(head_dim) {
            Some(end) if end <= q_stride => end,
            _ => {
                return Err(format!(
                    "kv attention: gate_offset {gate_offset} + head_dim {head_dim} exceeds q_stride {q_stride}"
                ))
            }
        }
    };
    let need_q = (n_head - 1) * q_stride + need_gate.max(head_dim);
    if q_len < need_q {
        return Err(format!(
            "kv attention: q has {q_len} values, expected at least {need_q}"
        ));
    }
    let need_out = n_head * head_dim;
    if out_len != need_out {
        return Err(format!(
            "kv attention: out has {out_len} values, expected {need_out}"
        ));
    }
    Ok(())
}

/// Host delta-net store: f64 dot accumulation mirroring
/// `arch::qwen35::delta_step` exactly (implemented locally; the backend
/// layer sits below `arch`, so it must not import it).
pub struct CpuGdnStore {
    n_heads: usize,
    state_dim: usize,
    states: Mutex<Vec<Vec<f32>>>,
}

impl CpuGdnStore {
    fn new(n_heads: usize, state_dim: usize) -> Result<Self, String> {
        if n_heads == 0 || state_dim == 0 {
            return Err(format!(
                "reserve_gdn: dimensions must be positive, got n_heads={n_heads} state_dim={state_dim}"
            ));
        }
        let elems = state_dim
            .checked_mul(state_dim)
            .ok_or_else(|| "reserve_gdn: size overflow".to_string())?;
        Ok(Self {
            n_heads,
            state_dim,
            states: Mutex::new(vec![vec![0.0f32; elems]; n_heads]),
        })
    }
}

fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum()
}

impl GdnStore for CpuGdnStore {
    fn step(
        &self,
        head: usize,
        k: &[f32],
        v: &[f32],
        q: &[f32],
        gate: f32,
        beta: f32,
        scale: f32,
        out: &mut [f32],
    ) -> Result<(), String> {
        if head >= self.n_heads {
            return Err(format!(
                "gdn step: head {head} out of range ({} heads)",
                self.n_heads
            ));
        }
        let s = self.state_dim;
        if k.len() != s || v.len() != s || q.len() != s || out.len() != s {
            return Err(format!(
                "gdn step: k/v/q/out must have {s} values, got {}/{}/{}/{}",
                k.len(),
                v.len(),
                q.len(),
                out.len()
            ));
        }
        let mut states = self
            .states
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let m = &mut states[head];
        let decay = gate.exp();
        if decay != 1.0 {
            for value in m.iter_mut() {
                *value *= decay;
            }
        }
        let mut delta = vec![0.0f32; s];
        for (j, row) in m.chunks_exact(s).enumerate() {
            let sum = dot_f64(row, k) as f32;
            delta[j] = (v[j] - sum) * beta;
        }
        for (j, row) in m.chunks_exact_mut(s).enumerate() {
            let d = delta[j];
            if d != 0.0 {
                for (value, &ki) in row.iter_mut().zip(k) {
                    *value += d * ki;
                }
            }
        }
        for (j, row) in m.chunks_exact(s).enumerate() {
            out[j] = dot_f64(row, q) as f32 * scale;
        }
        Ok(())
    }

    fn reset(&self) -> Result<(), String> {
        let mut states = self
            .states
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for state in states.iter_mut() {
            state.fill(0.0);
        }
        Ok(())
    }

    fn read_state(&self, head: usize) -> Result<Vec<f32>, String> {
        if head >= self.n_heads {
            return Err(format!(
                "gdn read_state: head {head} out of range ({} heads)",
                self.n_heads
            ));
        }
        let states = self
            .states
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        Ok(states[head].clone())
    }

    fn state_dim(&self) -> usize {
        self.state_dim
    }

    fn n_heads(&self) -> usize {
        self.n_heads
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

    #[allow(clippy::too_many_arguments)]
    fn matvec_multi(
        &self,
        _key: &str,
        dtype: DType,
        data: &[u8],
        n_rows: usize,
        xs: &[f32],
        n_tokens: usize,
        out: &mut [f32],
    ) -> Result<(), String> {
        ops::matvec_multi(dtype, data, n_rows, xs, n_tokens, out)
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

    #[allow(clippy::too_many_arguments)]
    fn rope(
        &self,
        x: &mut [f32],
        cos: &[f32],
        sin: &[f32],
        n_heads: usize,
        head_dim: usize,
        rot_dim: usize,
        head_stride: usize,
    ) -> Result<(), String> {
        rope_partial_cpu(x, cos, sin, n_heads, head_dim, rot_dim, head_stride)
    }

    fn reserve_kv(
        &self,
        n_layer: usize,
        kv_dim: usize,
        max_pos: usize,
    ) -> Result<Box<dyn KvStore>, String> {
        Ok(Box::new(CpuKvStore::new(n_layer, kv_dim, max_pos)?))
    }

    fn reserve_gdn(&self, n_heads: usize, state_dim: usize) -> Result<Box<dyn GdnStore>, String> {
        Ok(Box::new(CpuGdnStore::new(n_heads, state_dim)?))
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
            .rope(&mut x, &cos, &sin, heads, head_dim, rot_dim, head_dim)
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
            .rope(&mut x, &cos[..4], &sin, heads, head_dim, rot_dim, head_dim)
            .is_err());
        // head_stride smaller than head_dim errors; a strided layout
        // (stride 2*head_dim, as in qwen35 queries) rotates within each
        // head's first rot_dim only.
        assert!(backend
            .rope(&mut x, &cos, &sin, heads, head_dim, rot_dim, head_dim / 2)
            .is_err());
        let stride = 2 * head_dim;
        let mut xs: Vec<f32> = (0..heads * stride).map(|_| lcg.next_f32()).collect();
        let xs0 = xs.clone();
        backend
            .rope(&mut xs, &cos, &sin, heads, head_dim, rot_dim, stride)
            .unwrap();
        for h in 0..heads {
            for i in 0..half {
                let a = xs0[h * stride + i];
                let b = xs0[h * stride + half + i];
                assert!((xs[h * stride + i] - (a * cos[i] - b * sin[i])).abs() < 1e-6);
                assert!((xs[h * stride + half + i] - (a * sin[i] + b * cos[i])).abs() < 1e-6);
            }
            for i in rot_dim..stride {
                assert_eq!(xs[h * stride + i], xs0[h * stride + i]);
            }
        }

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

    /// Manual attention reference for the CPU store test.
    #[allow(clippy::too_many_arguments)]
    fn manual_attention(
        keys: &[Vec<f32>],
        values: &[Vec<f32>],
        q: &[f32],
        n_head: usize,
        n_kv: usize,
        head_dim: usize,
        q_stride: usize,
        gate_offset: u32,
        scale: f32,
        pos: usize,
    ) -> Vec<f32> {
        let kv_dim = n_kv * head_dim;
        let group = n_head / n_kv;
        let mut out = vec![0.0f32; n_head * head_dim];
        let mut scores = vec![0.0f32; pos + 1];
        for h in 0..n_head {
            let kv_head = h / group;
            let q_head = &q[h * q_stride..h * q_stride + head_dim];
            for t in 0..=pos {
                let key = &keys[t][kv_head * head_dim..(kv_head + 1) * head_dim];
                scores[t] = q_head.iter().zip(key).map(|(a, b)| a * b).sum::<f32>() * scale;
            }
            ops::softmax_inplace(&mut scores);
            let out_head = &mut out[h * head_dim..(h + 1) * head_dim];
            for t in 0..=pos {
                let value = &values[t][kv_head * head_dim..(kv_head + 1) * head_dim];
                for (o, vv) in out_head.iter_mut().zip(value) {
                    *o += scores[t] * vv;
                }
            }
            if gate_offset != u32::MAX {
                let goff = gate_offset as usize;
                for (o, &g) in out_head
                    .iter_mut()
                    .zip(&q[h * q_stride + goff..h * q_stride + goff + head_dim])
                {
                    *o *= 1.0 / (1.0 + (-g).exp());
                }
            }
        }
        let _ = kv_dim;
        out
    }

    #[test]
    fn cpu_attention_decode_matches_manual() {
        let backend = CpuBackend;
        let (n_head, n_kv, head_dim, pos_count) = (4usize, 2usize, 8usize, 5usize);
        let kv_dim = n_kv * head_dim;
        let mut lcg = Lcg(4242);
        let keys: Vec<Vec<f32>> = (0..pos_count)
            .map(|_| (0..kv_dim).map(|_| lcg.next_f32()).collect())
            .collect();
        let values: Vec<Vec<f32>> = (0..pos_count)
            .map(|_| (0..kv_dim).map(|_| lcg.next_f32()).collect())
            .collect();
        let kv = backend.reserve_kv(1, kv_dim, 8).unwrap();
        for t in 0..pos_count {
            kv.write(0, true, t, &keys[t]).unwrap();
            kv.write(0, false, t, &values[t]).unwrap();
        }
        let pos = pos_count - 1;
        let scale = 1.0 / (head_dim as f32).sqrt();

        // With gate (q_stride = 2*head_dim, gate at head_dim).
        let gate_stride = 2 * head_dim;
        let q: Vec<f32> = (0..n_head * gate_stride).map(|_| lcg.next_f32()).collect();
        let expected = manual_attention(
            &keys,
            &values,
            &q,
            n_head,
            n_kv,
            head_dim,
            gate_stride,
            head_dim as u32,
            scale,
            pos,
        );
        let mut got = vec![0.0f32; n_head * head_dim];
        kv.attention_decode(
            &q,
            0,
            pos,
            n_head,
            n_kv,
            head_dim,
            gate_stride,
            head_dim as u32,
            scale,
            &mut got,
        )
        .unwrap();
        for (a, b) in expected.iter().zip(&got) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }

        // Without gate (q_stride = head_dim, gate_offset = MAX).
        let q2: Vec<f32> = (0..n_head * head_dim).map(|_| lcg.next_f32()).collect();
        let expected2 = manual_attention(
            &keys,
            &values,
            &q2,
            n_head,
            n_kv,
            head_dim,
            head_dim,
            u32::MAX,
            scale,
            pos,
        );
        let mut got2 = vec![0.0f32; n_head * head_dim];
        kv.attention_decode(
            &q2,
            0,
            pos,
            n_head,
            n_kv,
            head_dim,
            head_dim,
            u32::MAX,
            scale,
            &mut got2,
        )
        .unwrap();
        for (a, b) in expected2.iter().zip(&got2) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }

        // Errors: pos beyond written / beyond max, bad out len, bad layer,
        // truncate beyond max_pos; truncate(0) rewinds the bound.
        assert!(kv
            .attention_decode(
                &q2,
                0,
                pos_count,
                n_head,
                n_kv,
                head_dim,
                head_dim,
                u32::MAX,
                scale,
                &mut got2,
            )
            .is_err());
        assert!(kv
            .attention_decode(
                &q2,
                0,
                99,
                n_head,
                n_kv,
                head_dim,
                head_dim,
                u32::MAX,
                scale,
                &mut got2,
            )
            .is_err());
        assert!(kv
            .attention_decode(
                &q2,
                1,
                pos,
                n_head,
                n_kv,
                head_dim,
                head_dim,
                u32::MAX,
                scale,
                &mut got2,
            )
            .is_err());
        let mut short = vec![0.0f32; 3];
        assert!(kv
            .attention_decode(
                &q2,
                0,
                pos,
                n_head,
                n_kv,
                head_dim,
                head_dim,
                u32::MAX,
                scale,
                &mut short,
            )
            .is_err());
        assert!(kv.truncate(99).is_err());
        kv.truncate(2).unwrap();
        assert!(kv
            .attention_decode(
                &q2,
                0,
                pos,
                n_head,
                n_kv,
                head_dim,
                head_dim,
                u32::MAX,
                scale,
                &mut got2,
            )
            .is_err());
        kv.attention_decode(
            &q2,
            0,
            1,
            n_head,
            n_kv,
            head_dim,
            head_dim,
            u32::MAX,
            scale,
            &mut got2,
        )
        .unwrap();
        kv.truncate(0).unwrap();
        assert!(kv
            .attention_decode(
                &q2,
                0,
                0,
                n_head,
                n_kv,
                head_dim,
                head_dim,
                u32::MAX,
                scale,
                &mut got2,
            )
            .is_err());
    }

    /// Naive f64 reference for CpuGdnStore (mirrors arch delta_step).
    #[allow(clippy::too_many_arguments)]
    fn naive_delta_step(
        m: &mut [f32],
        k: &[f32],
        v: &[f32],
        q: &[f32],
        gate: f32,
        beta: f32,
        scale: f32,
        out: &mut [f32],
    ) {
        let s = k.len();
        let decay = gate.exp();
        if decay != 1.0 {
            for value in m.iter_mut() {
                *value *= decay;
            }
        }
        let mut delta = vec![0.0f32; s];
        for (j, row) in m.chunks_exact(s).enumerate() {
            let sum = dot_f64(row, k) as f32;
            delta[j] = (v[j] - sum) * beta;
        }
        for (j, row) in m.chunks_exact_mut(s).enumerate() {
            let d = delta[j];
            for (value, &ki) in row.iter_mut().zip(k) {
                *value += d * ki;
            }
        }
        for (j, row) in m.chunks_exact(s).enumerate() {
            out[j] = dot_f64(row, q) as f32 * scale;
        }
    }

    #[test]
    fn cpu_gdn_step_matches_naive_three_steps() {
        let backend = CpuBackend;
        let (n_heads, s) = (2usize, 8usize);
        let gdn = backend.reserve_gdn(n_heads, s).unwrap();
        assert_eq!(gdn.n_heads(), n_heads);
        assert_eq!(gdn.state_dim(), s);
        assert_eq!(gdn.read_state(0).unwrap(), vec![0.0; s * s]);
        let mut lcg = Lcg(99);
        let scale = 1.0 / (s as f32).sqrt();
        let mut reference = vec![vec![0.0f32; s * s]; n_heads];
        for step in 0..3 {
            for (head, ref_state) in reference.iter_mut().enumerate() {
                let k: Vec<f32> = (0..s).map(|_| lcg.next_f32()).collect();
                let v: Vec<f32> = (0..s).map(|_| lcg.next_f32()).collect();
                let q: Vec<f32> = (0..s).map(|_| lcg.next_f32()).collect();
                let gate = -lcg.next_f32().abs() * 0.3 - 0.01 * step as f32;
                let beta = lcg.next_f32().abs();
                let mut want = vec![0.0f32; s];
                naive_delta_step(ref_state, &k, &v, &q, gate, beta, scale, &mut want);
                let mut got = vec![0.0f32; s];
                gdn.step(head, &k, &v, &q, gate, beta, scale, &mut got)
                    .unwrap();
                for (i, (a, b)) in want.iter().zip(&got).enumerate() {
                    assert!(
                        (a - b).abs() < 1e-6,
                        "step {step} head {head} i {i}: {a} vs {b}"
                    );
                }
                let state = gdn.read_state(head).unwrap();
                for (a, b) in ref_state.iter().zip(&state) {
                    assert!(
                        (a - b).abs() < 1e-6,
                        "state step {step} head {head}: {a} vs {b}"
                    );
                }
            }
        }
        assert!(gdn
            .step(
                n_heads,
                &[0.0; 8],
                &[0.0; 8],
                &[0.0; 8],
                0.0,
                0.5,
                scale,
                &mut [0.0; 8]
            )
            .is_err());
        gdn.reset().unwrap();
        assert_eq!(gdn.read_state(1).unwrap(), vec![0.0; s * s]);
        assert!(backend.reserve_gdn(0, 8).is_err());
        assert!(backend.reserve_gdn(2, 0).is_err());
    }
}
