//! Dense Qwen3 runtime: prefill and incremental decode on the CPU.
//!
//! The graph mirrors llama.cpp's `qwen3` implementation at the pinned oracle
//! commit: pre-norm blocks, per-head QK-RMSNorm, grouped-query attention,
//! split-half RoPE, SwiGLU feed-forward, final RMSNorm and a tied (or explicit)
//! output projection. Weights stay in their GGUF quantization; `ops::matvec`
//! dequantizes on the fly, so the resident footprint is the file size.
//!
//! Correctness-first by design: P1 is scalar kernels, P2 replaces the hot paths
//! with fused SIMD kernels and checks them against this code.

use std::fmt;
use std::path::Path;

use crate::backend::KvStore;
use crate::chat::{ChatMessage, ChatTemplate};
use crate::gguf::{Gguf, GgufError, GgufMeta, TensorInfo};
use crate::kv_cache::KvCache;
use crate::ops::{self, RopeTable};
use crate::parity::TraceSink;
use crate::quant;
use crate::tokenizer::{TokenizerAdapter, TokenizerError};

/// ggml architecture name this runtime implements.
pub const ARCHITECTURE: &str = "qwen3";

/// Failure modes for loading and running a Qwen3 model.
#[derive(Debug)]
pub enum Qwen3Error {
    /// The GGUF image could not be opened or parsed.
    Gguf(GgufError),
    /// The file declares a different architecture.
    UnsupportedArchitecture(String),
    /// A required metadata key is absent.
    MissingMetadata(String),
    /// A required tensor is absent.
    MissingTensor(String),
    /// The metadata is internally inconsistent.
    BadConfig(String),
    /// A tensor has an unexpected shape.
    Shape {
        /// Tensor name.
        tensor: String,
        /// Expected `rows x cols`.
        expected: String,
        /// Observed shape or buffer lengths.
        got: String,
    },
    /// A kernel rejected its inputs.
    Kernel(String),
    /// The token id is outside the vocabulary.
    InvalidToken(u32),
    /// An empty prompt was supplied.
    EmptyPrompt,
    /// The requested position exceeds the RoPE table.
    ContextOverflow {
        /// Requested absolute position.
        position: usize,
        /// Supported positions.
        limit: usize,
    },
    /// The tokenizer failed.
    Tokenizer(TokenizerError),
    /// The tokenizer lacks a token a mode requires.
    MissingToken(String),
}

impl fmt::Display for Qwen3Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gguf(e) => write!(f, "gguf: {e}"),
            Self::UnsupportedArchitecture(arch) => {
                write!(
                    f,
                    "unsupported architecture: {arch} (expected {ARCHITECTURE})"
                )
            }
            Self::MissingMetadata(key) => write!(f, "missing GGUF metadata: {key}"),
            Self::MissingTensor(name) => write!(f, "missing GGUF tensor: {name}"),
            Self::BadConfig(msg) => write!(f, "invalid Qwen3 config: {msg}"),
            Self::Shape {
                tensor,
                expected,
                got,
            } => write!(
                f,
                "shape mismatch for {tensor}: expected {expected}, got {got}"
            ),
            Self::Kernel(msg) => write!(f, "kernel: {msg}"),
            Self::InvalidToken(token) => write!(f, "token id {token} is outside the vocabulary"),
            Self::EmptyPrompt => write!(f, "prompt is empty"),
            Self::ContextOverflow { position, limit } => {
                write!(f, "position {position} exceeds the RoPE table ({limit})")
            }
            Self::Tokenizer(e) => write!(f, "tokenizer: {e}"),
            Self::MissingToken(token) => {
                write!(
                    f,
                    "tokenizer is missing the token {token:?} required by this mode"
                )
            }
        }
    }
}

impl std::error::Error for Qwen3Error {}

impl From<GgufError> for Qwen3Error {
    fn from(e: GgufError) -> Self {
        Self::Gguf(e)
    }
}

impl From<TokenizerError> for Qwen3Error {
    fn from(e: TokenizerError) -> Self {
        Self::Tokenizer(e)
    }
}

/// Qwen3 hyper-parameters, read from the GGUF header.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen3Config {
    /// Transformer blocks.
    pub n_layer: usize,
    /// Hidden width.
    pub n_embd: usize,
    /// Query heads.
    pub n_head: usize,
    /// Key/value heads (GQA).
    pub n_head_kv: usize,
    /// Per-head width.
    pub head_dim: usize,
    /// Feed-forward width.
    pub n_ff: usize,
    /// Vocabulary size.
    pub n_vocab: usize,
    /// RoPE base frequency.
    pub rope_theta: f32,
    /// RMSNorm epsilon.
    pub rms_eps: f32,
    /// Trained context length (RoPE table size).
    pub context_length: usize,
    /// No `output.weight`: the embedding matrix doubles as the LM head.
    pub tied_output: bool,
}

impl Qwen3Config {
    /// Read and validate the `qwen3.*` metadata block.
    pub fn from_meta(meta: &GgufMeta) -> Result<Self, Qwen3Error> {
        let arch = meta.metadata_string("general.architecture").unwrap_or("");
        if arch != ARCHITECTURE {
            return Err(Qwen3Error::UnsupportedArchitecture(arch.to_string()));
        }
        let required = |suffix: &str| -> Result<u64, Qwen3Error> {
            let key = format!("{ARCHITECTURE}.{suffix}");
            meta.metadata_u64(&key)
                .ok_or(Qwen3Error::MissingMetadata(key))
        };
        let n_layer = required("block_count")? as usize;
        let n_embd = required("embedding_length")? as usize;
        let n_ff = required("feed_forward_length")? as usize;
        let n_head = required("attention.head_count")? as usize;
        let n_head_kv = required("attention.head_count_kv")? as usize;
        let head_dim = meta
            .metadata_u64(&format!("{ARCHITECTURE}.attention.key_length"))
            .map(|v| v as usize)
            .unwrap_or_else(|| n_embd.checked_div(n_head).unwrap_or(0));
        let rope_theta = meta
            .metadata_f32(&format!("{ARCHITECTURE}.rope.freq_base"))
            .unwrap_or(10_000.0);
        let rms_eps = meta
            .metadata_f32(&format!("{ARCHITECTURE}.attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-6);
        let context_length = meta
            .metadata_u64(&format!("{ARCHITECTURE}.context_length"))
            .unwrap_or(4096) as usize;

        let embd = meta
            .tensor_index("token_embd.weight")
            .map(|index| &meta.tensors[index])
            .ok_or_else(|| Qwen3Error::MissingTensor("token_embd.weight".to_string()))?;
        let n_vocab = embd.n_rows;
        if embd.n_cols != n_embd {
            return Err(Qwen3Error::BadConfig(format!(
                "token_embd width {} does not match embedding_length {n_embd}",
                embd.n_cols
            )));
        }

        if n_layer == 0 || n_embd == 0 || n_ff == 0 || n_head == 0 || n_head_kv == 0 || n_vocab == 0
        {
            return Err(Qwen3Error::BadConfig(
                "zero-sized dimension in GGUF metadata".to_string(),
            ));
        }
        if !n_head.is_multiple_of(n_head_kv) {
            return Err(Qwen3Error::BadConfig(format!(
                "head_count {n_head} is not a multiple of head_count_kv {n_head_kv}"
            )));
        }
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(Qwen3Error::BadConfig(format!(
                "head dimension {head_dim} must be even and non-zero"
            )));
        }
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(Qwen3Error::BadConfig(format!(
                "rope theta {rope_theta} must be finite and positive"
            )));
        }
        if !rms_eps.is_finite() || rms_eps <= 0.0 {
            return Err(Qwen3Error::BadConfig(format!(
                "rms epsilon {rms_eps} must be finite and positive"
            )));
        }

        Ok(Self {
            n_layer,
            n_embd,
            n_head,
            n_head_kv,
            head_dim,
            n_ff,
            n_vocab,
            rope_theta,
            rms_eps,
            context_length,
            tied_output: meta.tensor_index("output.weight").is_none(),
        })
    }

    /// Query heads per key/value head.
    pub fn head_groups(&self) -> usize {
        self.n_head / self.n_head_kv
    }

    /// Width of the query/output projections.
    pub fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }

    /// Width of the key/value projections.
    pub fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }
}

/// Per-layer weight handles (indices resolved at load, data stays in the mmap).
struct LayerWeights {
    attn_norm: Vec<f32>,
    q: TensorInfo,
    k: TensorInfo,
    v: TensorInfo,
    o: TensorInfo,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    gate: TensorInfo,
    up: TensorInfo,
    down: TensorInfo,
}

/// A loaded Qwen3 model.
pub struct Qwen3Engine {
    gguf: Gguf,
    config: Qwen3Config,
    token_embd: TensorInfo,
    output: Option<TensorInfo>,
    output_norm: Vec<f32>,
    layers: Vec<LayerWeights>,
    rope: RopeTable,
    /// When true, every projection dequantizes weights to f32 and dots in f32.
    /// Used by the P2 self-parity gate as the numerical reference.
    reference_f32: bool,
    backend: Option<std::sync::Arc<dyn crate::backend::Backend>>,
    backend_fallbacks: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    fallback_logged: std::sync::Mutex<std::collections::HashSet<String>>,
    /// Optional per-layer trace sink (post-layer residual stream records).
    layer_trace: Option<TraceSink>,
}

impl Qwen3Engine {
    /// Memory-map `path` and build the runtime.
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, Qwen3Error> {
        let gguf = Gguf::open(path)?;
        Self::from_gguf(gguf)
    }

    /// Build the runtime from an already-open GGUF image.
    pub fn from_gguf(gguf: Gguf) -> Result<Self, Qwen3Error> {
        let config = Qwen3Config::from_meta(gguf.meta())?;

        let token_embd = expect_tensor(&gguf, "token_embd.weight")?;
        expect_matrix(
            &token_embd,
            config.n_vocab,
            config.n_embd,
            "token_embd.weight",
        )?;
        let output = if gguf.meta().tensor_index("output.weight").is_some() {
            let info = expect_tensor(&gguf, "output.weight")?;
            expect_matrix(&info, config.n_vocab, config.n_embd, "output.weight")?;
            Some(info)
        } else {
            None
        };
        let output_norm = tensor_f32(&gguf, "output_norm.weight")?;
        expect_len(&output_norm, config.n_embd, "output_norm.weight")?;

        let mut layers = Vec::with_capacity(config.n_layer);
        for layer in 0..config.n_layer {
            let name = |suffix: &str| format!("blk.{layer}.{suffix}");
            let q = expect_tensor(&gguf, &name("attn_q.weight"))?;
            let k = expect_tensor(&gguf, &name("attn_k.weight"))?;
            let v = expect_tensor(&gguf, &name("attn_v.weight"))?;
            let o = expect_tensor(&gguf, &name("attn_output.weight"))?;
            let gate = expect_tensor(&gguf, &name("ffn_gate.weight"))?;
            let up = expect_tensor(&gguf, &name("ffn_up.weight"))?;
            let down = expect_tensor(&gguf, &name("ffn_down.weight"))?;

            expect_matrix(&q, config.q_dim(), config.n_embd, &name("attn_q.weight"))?;
            expect_matrix(&k, config.kv_dim(), config.n_embd, &name("attn_k.weight"))?;
            expect_matrix(&v, config.kv_dim(), config.n_embd, &name("attn_v.weight"))?;
            expect_matrix(
                &o,
                config.n_embd,
                config.q_dim(),
                &name("attn_output.weight"),
            )?;
            expect_matrix(&gate, config.n_ff, config.n_embd, &name("ffn_gate.weight"))?;
            expect_matrix(&up, config.n_ff, config.n_embd, &name("ffn_up.weight"))?;
            expect_matrix(&down, config.n_embd, config.n_ff, &name("ffn_down.weight"))?;

            let attn_norm = tensor_f32(&gguf, &name("attn_norm.weight"))?;
            let ffn_norm = tensor_f32(&gguf, &name("ffn_norm.weight"))?;
            let q_norm = tensor_f32(&gguf, &name("attn_q_norm.weight"))?;
            let k_norm = tensor_f32(&gguf, &name("attn_k_norm.weight"))?;
            expect_len(&attn_norm, config.n_embd, &name("attn_norm.weight"))?;
            expect_len(&ffn_norm, config.n_embd, &name("ffn_norm.weight"))?;
            expect_len(&q_norm, config.head_dim, &name("attn_q_norm.weight"))?;
            expect_len(&k_norm, config.head_dim, &name("attn_k_norm.weight"))?;

            layers.push(LayerWeights {
                attn_norm,
                q,
                k,
                v,
                o,
                q_norm,
                k_norm,
                ffn_norm,
                gate,
                up,
                down,
            });
        }

        let rope = RopeTable::new(
            config.head_dim,
            config.context_length.max(2),
            config.rope_theta,
        );

        Ok(Self {
            gguf,
            config,
            token_embd,
            output,
            output_norm,
            layers,
            rope,
            reference_f32: false,
            backend: None,
            backend_fallbacks: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            fallback_logged: std::sync::Mutex::new(std::collections::HashSet::new()),
            layer_trace: None,
        })
    }

    /// Select the dequantize-to-f32 reference path for every projection.
    ///
    /// Weights are dequantized to f32 per row, but the same Q8_0/Q8_K activation
    /// quantization as the fused path is kept, so the comparison isolates the
    /// weight-kernel arithmetic rather than activation quantization. Slow by
    /// design; used by the P2 self-parity gate.
    pub fn with_reference_math(mut self, enabled: bool) -> Self {
        self.reference_f32 = enabled;
        self
    }

    /// Route matvecs through `backend` (decode kernels and prefill
    /// `matvec_multi` alike, when the dtype is supported).
    pub fn with_backend(mut self, backend: std::sync::Arc<dyn crate::backend::Backend>) -> Self {
        self.backend = Some(backend);
        self
    }

    /// Install (or clear) the per-layer trace sink.
    ///
    /// Records are the post-layer residual stream (`x` after the FFN residual
    /// add), named `layer_{index}`. Token-path (`step_hidden`) records are
    /// per-token `[n_embd]`; batched prefill (`block_forward`) records are
    /// `[n_tokens, n_embd]` — `compare_layers.py` requires like-for-like paths.
    pub fn set_layer_trace(&mut self, sink: Option<TraceSink>) {
        self.layer_trace = sink;
    }

    /// Push one layer record if a sink is installed; clones `data` only then.
    fn trace_layer(&self, layer: usize, shape: Vec<u32>, data: &[f32]) {
        if self.layer_trace.is_some() {
            crate::parity::trace_push(
                &self.layer_trace,
                &format!("layer_{layer}"),
                shape,
                data.to_vec(),
            );
        }
    }

    /// Count/log a backend->CPU fallback (unsupported dtype or prefill).
    /// Counter increments on every call; the stderr line prints once per
    /// distinct `what`.
    fn note_backend_fallback_key(&self, key: &str, message: &str) {
        self.backend_fallbacks
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut logged = self
            .fallback_logged
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if logged.insert(key.to_string()) {
            eprintln!("backend: {message} on CPU (CPU fallback, counted)");
        }
    }

    /// Number of matvec/matvec_multi calls that fell back to CPU while a
    /// backend was attached (unsupported dtype only; supported prefill
    /// `matvec_multi` goes through the backend and is not counted).
    pub fn cpu_fallback_count(&self) -> usize {
        self.backend_fallbacks
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Model hyper-parameters.
    pub fn config(&self) -> &Qwen3Config {
        &self.config
    }

    /// Fresh session with an empty KV cache.
    pub fn new_session(&self) -> Qwen3Session<'_> {
        Qwen3Session::new(self)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(
            self.config.n_layer,
            self.config.n_head_kv,
            self.config.head_dim,
        )
    }

    fn tensor_bytes<'a>(&'a self, info: &TensorInfo) -> &'a [u8] {
        &self.gguf.bytes()[info.start..info.start + info.len]
    }

    fn matvec(&self, info: &TensorInfo, x: &[f32], out: &mut [f32]) -> Result<(), Qwen3Error> {
        if x.len() != info.n_cols || out.len() != info.n_rows {
            return Err(Qwen3Error::Shape {
                tensor: info.name.clone(),
                expected: format!("{}x{}", info.n_rows, info.n_cols),
                got: format!("input {} / output {}", x.len(), out.len()),
            });
        }
        if !self.reference_f32 {
            if let Some(backend) = &self.backend {
                if !backend.supports_dtype(info.dtype) {
                    // Explicit fallback: counted + logged once per dtype.
                    self.note_backend_fallback_key(
                        &format!("dtype {:?}", info.dtype),
                        &format!("dtype {:?} tensor {}", info.dtype, info.name),
                    );
                } else {
                    backend
                        .matvec(
                            &info.name,
                            info.dtype,
                            self.tensor_bytes(info),
                            info.n_rows,
                            x,
                            out,
                        )
                        .map_err(Qwen3Error::Kernel)?;
                    return Ok(());
                }
            }
        }
        if self.reference_f32 {
            ops::matvec_dequant_weights(info.dtype, self.tensor_bytes(info), info.n_rows, x, out)
                .map_err(Qwen3Error::Kernel)
        } else {
            ops::matvec(info.dtype, self.tensor_bytes(info), info.n_rows, x, out)
                .map_err(Qwen3Error::Kernel)
        }
    }

    /// Batched projection for prefill: `n_tokens` activation rows at once.
    /// Routes through the attached backend when present, not in
    /// reference-f32 mode, and the dtype is supported (no fallback count);
    /// otherwise the counted CPU fallback / dequant path below applies.
    fn matvec_multi(
        &self,
        info: &TensorInfo,
        xs: &[f32],
        n_tokens: usize,
        out: &mut [f32],
    ) -> Result<(), Qwen3Error> {
        if xs.len() != n_tokens * info.n_cols || out.len() != n_tokens * info.n_rows {
            return Err(Qwen3Error::Shape {
                tensor: info.name.clone(),
                expected: format!("{} rows of {}", n_tokens, info.n_rows * info.n_cols),
                got: format!("input {} / output {}", xs.len(), out.len()),
            });
        }
        if !self.reference_f32 {
            if let Some(backend) = &self.backend {
                if backend.supports_dtype(info.dtype) {
                    backend
                        .matvec_multi(
                            &info.name,
                            info.dtype,
                            self.tensor_bytes(info),
                            info.n_rows,
                            xs,
                            n_tokens,
                            out,
                        )
                        .map_err(Qwen3Error::Kernel)?;
                    return Ok(());
                }
                self.note_backend_fallback_key(
                    &format!("dtype {:?}", info.dtype),
                    &format!(
                        "dtype {:?} tensor {} (prefill matvec_multi)",
                        info.dtype, info.name
                    ),
                );
            }
        }
        if self.reference_f32 {
            for t in 0..n_tokens {
                ops::matvec_dequant_weights(
                    info.dtype,
                    self.tensor_bytes(info),
                    info.n_rows,
                    &xs[t * info.n_cols..(t + 1) * info.n_cols],
                    &mut out[t * info.n_rows..(t + 1) * info.n_rows],
                )
                .map_err(Qwen3Error::Kernel)?;
            }
            return Ok(());
        }
        ops::matvec_multi(
            info.dtype,
            self.tensor_bytes(info),
            info.n_rows,
            xs,
            n_tokens,
            out,
        )
        .map_err(Qwen3Error::Kernel)
    }

    /// Big-norm RMSNorm through the attached backend when present (the
    /// reference-f32 path bypasses it, mirroring `matvec`); per-head QK
    /// norms stay on the host.
    fn backend_rmsnorm(&self, x: &mut [f32], w: &[f32], eps: f32) -> Result<(), Qwen3Error> {
        if self.backend.is_some() && !self.reference_f32 {
            let backend = self.backend.as_ref().expect("backend checked");
            let out = backend.rmsnorm(x, w, eps).map_err(Qwen3Error::Kernel)?;
            if out.len() != x.len() {
                return Err(Qwen3Error::Kernel(format!(
                    "rmsnorm: backend returned {} values for {} inputs",
                    out.len(),
                    x.len()
                )));
            }
            x.copy_from_slice(&out);
        } else {
            ops::rmsnorm_inplace(x, w, eps);
        }
        Ok(())
    }

    fn embedding_row(&self, token: u32) -> Result<Vec<f32>, Qwen3Error> {
        let info = &self.token_embd;
        let row = token as usize;
        if row >= info.n_rows {
            return Err(Qwen3Error::InvalidToken(token));
        }
        let row_bytes = info.row_bytes();
        let mut out = vec![0.0f32; info.n_cols];
        quant::dequantize(
            info.dtype,
            &self.tensor_bytes(info)[row * row_bytes..(row + 1) * row_bytes],
            &mut out,
        )
        .map_err(Qwen3Error::Kernel)?;
        Ok(out)
    }

    fn logits_from_hidden(&self, hidden: &[f32]) -> Result<Vec<f32>, Qwen3Error> {
        let mut logits = vec![0.0f32; self.config.n_vocab];
        let output = self.output.as_ref().unwrap_or(&self.token_embd);
        self.matvec(output, hidden, &mut logits)?;
        Ok(logits)
    }

    /// Blocked prefill: run `n_tokens` positions through every layer with
    /// batched projections.
    ///
    /// `x` holds `n_tokens` row-major hidden states, filled with the token
    /// embeddings on entry and overwritten in place. Each projection processes
    /// all prompt tokens together, so a weight row is decoded once per row block
    /// and reused across the prompt instead of being re-streamed per token.
    /// Per-token work (QK-norm, RoPE, KV append, causal attention) is unchanged
    /// and runs in position order, which keeps the logits identical to the
    /// decode loop.
    fn block_forward(
        &self,
        tokens: &[u32],
        start_pos: usize,
        cache: &mut KvCache,
        x: &mut [f32],
    ) -> Result<(), Qwen3Error> {
        let cfg = &self.config;
        let n_tokens = tokens.len();
        let n_embd = cfg.n_embd;
        let head_dim = cfg.head_dim;
        let group = cfg.head_groups();
        let scale = 1.0 / (head_dim as f32).sqrt();
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let n_ff = cfg.n_ff;
        let end_pos = start_pos + n_tokens;
        if end_pos > self.rope.max_positions() {
            return Err(Qwen3Error::ContextOverflow {
                position: end_pos - 1,
                limit: self.rope.max_positions(),
            });
        }
        if x.len() != n_tokens * n_embd {
            return Err(Qwen3Error::Shape {
                tensor: "hidden_state".to_string(),
                expected: format!("{}x{n_embd}", n_tokens),
                got: format!("{} values", x.len()),
            });
        }

        let mut xn = vec![0.0f32; n_tokens * n_embd];
        let mut q = vec![0.0f32; n_tokens * q_dim];
        let mut k = vec![0.0f32; n_tokens * kv_dim];
        let mut v = vec![0.0f32; n_tokens * kv_dim];
        let mut attn = vec![0.0f32; n_tokens * q_dim];
        let mut proj = vec![0.0f32; n_tokens * n_embd];
        let mut gate = vec![0.0f32; n_tokens * n_ff];
        let mut up = vec![0.0f32; n_tokens * n_ff];
        let mut act = vec![0.0f32; n_tokens * n_ff];
        let mut scores = vec![0.0f32; end_pos];

        for layer in 0..cfg.n_layer {
            let lw = &self.layers[layer];

            for t in 0..n_tokens {
                let r = t * n_embd;
                xn[r..r + n_embd].copy_from_slice(&x[r..r + n_embd]);
                ops::rmsnorm_inplace(&mut xn[r..r + n_embd], &lw.attn_norm, cfg.rms_eps);
            }
            self.matvec_multi(&lw.q, &xn, n_tokens, &mut q)?;
            self.matvec_multi(&lw.k, &xn, n_tokens, &mut k)?;
            self.matvec_multi(&lw.v, &xn, n_tokens, &mut v)?;

            for t in 0..n_tokens {
                let pos = start_pos + t;
                let qr = t * q_dim;
                let kr = t * kv_dim;
                for head in 0..cfg.n_head {
                    let base = qr + head * head_dim;
                    ops::rmsnorm_inplace(&mut q[base..base + head_dim], &lw.q_norm, cfg.rms_eps);
                }
                for head in 0..cfg.n_head_kv {
                    let base = kr + head * head_dim;
                    ops::rmsnorm_inplace(&mut k[base..base + head_dim], &lw.k_norm, cfg.rms_eps);
                }
                self.rope.apply(&mut q[qr..qr + q_dim], cfg.n_head, pos);
                self.rope.apply(&mut k[kr..kr + kv_dim], cfg.n_head_kv, pos);
                cache.append(layer, &k[kr..kr + kv_dim], &v[kr..kr + kv_dim]);

                let attn_row = &mut attn[qr..qr + q_dim];
                attn_row.fill(0.0);
                for head in 0..cfg.n_head {
                    let kv_head = head / group;
                    let q_head = &q[qr + head * head_dim..qr + (head + 1) * head_dim];
                    for (s, score) in scores[..=pos].iter_mut().enumerate() {
                        let key = cache.key(layer, s);
                        *score =
                            ops::dot(q_head, &key[kv_head * head_dim..(kv_head + 1) * head_dim])
                                * scale;
                    }
                    ops::softmax_inplace(&mut scores[..=pos]);
                    let out_head = &mut attn_row[head * head_dim..(head + 1) * head_dim];
                    for (s, &p) in scores[..=pos].iter().enumerate() {
                        let value = cache.value(layer, s);
                        let v_head = &value[kv_head * head_dim..(kv_head + 1) * head_dim];
                        for (o, vv) in out_head.iter_mut().zip(v_head) {
                            *o += p * vv;
                        }
                    }
                }
            }
            self.matvec_multi(&lw.o, &attn, n_tokens, &mut proj)?;
            for (xi, p) in x.iter_mut().zip(&proj) {
                *xi += p;
            }

            for t in 0..n_tokens {
                let r = t * n_embd;
                xn[r..r + n_embd].copy_from_slice(&x[r..r + n_embd]);
                ops::rmsnorm_inplace(&mut xn[r..r + n_embd], &lw.ffn_norm, cfg.rms_eps);
            }
            self.matvec_multi(&lw.gate, &xn, n_tokens, &mut gate)?;
            self.matvec_multi(&lw.up, &xn, n_tokens, &mut up)?;
            for i in 0..n_tokens * n_ff {
                act[i] = ops::silu(gate[i]) * up[i];
            }
            self.matvec_multi(&lw.down, &act, n_tokens, &mut proj)?;
            for (xi, p) in x.iter_mut().zip(&proj) {
                *xi += p;
            }
            // Per-layer trace: post-FFN residual stream for all positions.
            // Prefill record shape is [n_tokens, n_embd] (cf. per-token
            // [n_embd] in step_hidden); compare like-for-like paths only.
            self.trace_layer(layer, vec![n_tokens as u32, n_embd as u32], x);
        }
        Ok(())
    }

    fn step_hidden(
        &self,
        token: u32,
        pos: usize,
        cache: &mut KvCache,
        gpu_kv: Option<&dyn KvStore>,
    ) -> Result<Vec<f32>, Qwen3Error> {
        let cfg = &self.config;
        if pos >= self.rope.max_positions() {
            return Err(Qwen3Error::ContextOverflow {
                position: pos,
                limit: self.rope.max_positions(),
            });
        }
        let head_dim = cfg.head_dim;
        let group = cfg.head_groups();
        let scale = 1.0 / (head_dim as f32).sqrt();

        let mut x = self.embedding_row(token)?;
        let mut xn = vec![0.0f32; cfg.n_embd];
        let mut q = vec![0.0f32; cfg.q_dim()];
        let mut k = vec![0.0f32; cfg.kv_dim()];
        let mut v = vec![0.0f32; cfg.kv_dim()];
        let mut attn = vec![0.0f32; cfg.q_dim()];
        let mut proj = vec![0.0f32; cfg.n_embd];
        let mut gate = vec![0.0f32; cfg.n_ff];
        let mut up = vec![0.0f32; cfg.n_ff];
        let mut act = vec![0.0f32; cfg.n_ff];
        let mut scores = vec![0.0f32; pos + 1];

        for layer in 0..cfg.n_layer {
            let lw = &self.layers[layer];

            xn.copy_from_slice(&x);
            self.backend_rmsnorm(&mut xn, &lw.attn_norm, cfg.rms_eps)?;
            self.matvec(&lw.q, &xn, &mut q)?;
            self.matvec(&lw.k, &xn, &mut k)?;
            self.matvec(&lw.v, &xn, &mut v)?;

            for head in 0..cfg.n_head {
                let base = head * head_dim;
                ops::rmsnorm_inplace(&mut q[base..base + head_dim], &lw.q_norm, cfg.rms_eps);
            }
            for head in 0..cfg.n_head_kv {
                let base = head * head_dim;
                ops::rmsnorm_inplace(&mut k[base..base + head_dim], &lw.k_norm, cfg.rms_eps);
            }
            if self.backend.is_some() && !self.reference_f32 {
                let (cos, sin) = self.rope.cos_sin(pos);
                let backend = self.backend.as_ref().expect("backend checked");
                backend
                    .rope(&mut q, cos, sin, cfg.n_head, head_dim, head_dim, head_dim)
                    .map_err(Qwen3Error::Kernel)?;
                backend
                    .rope(
                        &mut k,
                        cos,
                        sin,
                        cfg.n_head_kv,
                        head_dim,
                        head_dim,
                        head_dim,
                    )
                    .map_err(Qwen3Error::Kernel)?;
            } else {
                self.rope.apply(&mut q, cfg.n_head, pos);
                self.rope.apply(&mut k, cfg.n_head_kv, pos);
            }
            cache.append(layer, &k, &v);
            if let Some(store) = gpu_kv {
                store
                    .write(layer, true, pos, &k)
                    .map_err(Qwen3Error::Kernel)?;
                store
                    .write(layer, false, pos, &v)
                    .map_err(Qwen3Error::Kernel)?;
            }

            if let Some(store) = gpu_kv {
                store
                    .attention_decode(
                        &q,
                        layer,
                        pos,
                        cfg.n_head,
                        cfg.n_head_kv,
                        head_dim,
                        head_dim,
                        u32::MAX,
                        scale,
                        &mut attn,
                    )
                    .map_err(Qwen3Error::Kernel)?;
            } else {
                attn.fill(0.0);
                for head in 0..cfg.n_head {
                    let kv_head = head / group;
                    let q_head = &q[head * head_dim..(head + 1) * head_dim];
                    for (t, score) in scores.iter_mut().enumerate() {
                        let key = cache.key(layer, t);
                        *score =
                            ops::dot(q_head, &key[kv_head * head_dim..(kv_head + 1) * head_dim])
                                * scale;
                    }
                    ops::softmax_inplace(&mut scores);
                    let out_head = &mut attn[head * head_dim..(head + 1) * head_dim];
                    for (t, &p) in scores.iter().enumerate() {
                        let value = cache.value(layer, t);
                        let v_head = &value[kv_head * head_dim..(kv_head + 1) * head_dim];
                        for (o, vv) in out_head.iter_mut().zip(v_head) {
                            *o += p * vv;
                        }
                    }
                }
            }
            self.matvec(&lw.o, &attn, &mut proj)?;
            for (xi, p) in x.iter_mut().zip(&proj) {
                *xi += p;
            }

            xn.copy_from_slice(&x);
            self.backend_rmsnorm(&mut xn, &lw.ffn_norm, cfg.rms_eps)?;
            self.matvec(&lw.gate, &xn, &mut gate)?;
            self.matvec(&lw.up, &xn, &mut up)?;
            for i in 0..cfg.n_ff {
                act[i] = ops::silu(gate[i]) * up[i];
            }
            self.matvec(&lw.down, &act, &mut proj)?;
            for (xi, p) in x.iter_mut().zip(&proj) {
                *xi += p;
            }
            // Per-layer trace: post-FFN residual stream for this token.
            // Token-path record shape is [n_embd] (cf. [n_tokens, n_embd] in
            // block_forward); compare like-for-like paths only.
            self.trace_layer(layer, vec![cfg.n_embd as u32], &x);
        }

        xn.copy_from_slice(&x);
        self.backend_rmsnorm(&mut xn, &self.output_norm, cfg.rms_eps)?;
        Ok(xn)
    }

    fn step(
        &self,
        token: u32,
        pos: usize,
        cache: &mut KvCache,
        gpu_kv: Option<&dyn KvStore>,
    ) -> Result<Vec<f32>, Qwen3Error> {
        let hidden = self.step_hidden(token, pos, cache, gpu_kv)?;
        self.logits_from_hidden(&hidden)
    }

    /// Run `tokens` from position 0 and return the final position's logits.
    pub fn prefill(&self, tokens: &[u32]) -> Result<Vec<f32>, Qwen3Error> {
        let mut session = self.new_session();
        session.prefill(tokens)
    }

    /// Run `tokens` and return logits for every position.
    pub fn prefill_all(&self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, Qwen3Error> {
        if tokens.is_empty() {
            return Err(Qwen3Error::EmptyPrompt);
        }
        let mut session = self.new_session();
        tokens.iter().map(|&token| session.decode(token)).collect()
    }

    /// Last-token hidden state, L2-normalized (embedding mode).
    ///
    /// Drives a fresh internal [`Qwen3Session`] exactly like decode, so
    /// `reserve_kv` runs and a deferred `gpu_init_error` surfaces via
    /// `check_gpu_init` instead of being silently bypassed; no external
    /// session is mutated. With no backend the per-token work is identical
    /// to the previous direct loop.
    pub fn embed(&self, tokens: &[u32]) -> Result<Vec<f32>, Qwen3Error> {
        if tokens.is_empty() {
            return Err(Qwen3Error::EmptyPrompt);
        }
        let mut session = Qwen3Session::new(self);
        session.check_gpu_init()?;
        let mut hidden = Vec::new();
        for (pos, &token) in tokens.iter().enumerate() {
            hidden = self.step_hidden(token, pos, &mut session.cache, session.gpu_kv.as_deref())?;
        }
        Ok(l2_normalize(&hidden))
    }

    /// Embedding for raw text (no instruction prefix), L2-normalized.
    pub fn embed_text(
        &self,
        tokenizer: &TokenizerAdapter,
        text: &str,
    ) -> Result<Vec<f32>, Qwen3Error> {
        let tokens = tokenizer.encode(text, false)?;
        self.embed(&tokens)
    }

    /// Query embedding using the official `Instruct: ...\nQuery:` format.
    pub fn embed_query(
        &self,
        tokenizer: &TokenizerAdapter,
        instruction: &str,
        query: &str,
    ) -> Result<Vec<f32>, Qwen3Error> {
        let tokens = tokenizer.encode(&embed_query_text(instruction, query), false)?;
        self.embed(&tokens)
    }

    /// Reranker relevance score `P(yes)` for `(query, document)`.
    pub fn rerank(
        &self,
        tokenizer: &TokenizerAdapter,
        instruction: &str,
        query: &str,
        document: &str,
    ) -> Result<f32, Qwen3Error> {
        let ids = RerankIds::from_tokenizer(tokenizer)?;
        self.rerank_with_ids(tokenizer, &ids, instruction, query, document)
    }

    /// Reranker score with pre-resolved `yes`/`no` ids (batch scoring).
    pub fn rerank_with_ids(
        &self,
        tokenizer: &TokenizerAdapter,
        ids: &RerankIds,
        instruction: &str,
        query: &str,
        document: &str,
    ) -> Result<f32, Qwen3Error> {
        let prompt = rerank_prompt(instruction, query, document);
        let tokens = tokenizer.encode(&prompt, false)?;
        let logits = self.prefill(&tokens)?;
        let no_logit = *logits
            .get(ids.no as usize)
            .ok_or(Qwen3Error::InvalidToken(ids.no))?;
        let yes_logit = *logits
            .get(ids.yes as usize)
            .ok_or(Qwen3Error::InvalidToken(ids.yes))?;
        yes_no_score(no_logit, yes_logit)
    }
}

/// Default task description for the Qwen3 reranker (model-card default).
pub const RERANK_DEFAULT_INSTRUCTION: &str =
    "Given a web search query, retrieve relevant passages that answer the query";

/// System turn of the Qwen3-Reranker chat template (verbatim model card).
pub const RERANK_SYSTEM_PROMPT: &str = concat!(
    "Judge whether the Document meets the requirements based on the Query and ",
    "the Instruct provided. Note that the answer can only be \"yes\" or \"no\"."
);

/// Query text for embedding mode: the official instruction format.
///
/// Documents are embedded without a prefix; only queries carry it
/// (`docs/RESEARCH.md` §8).
pub fn embed_query_text(instruction: &str, query: &str) -> String {
    format!("Instruct: {instruction}\nQuery:{query}")
}

/// Render the Qwen3-Reranker prompt (system + user + assistant header).
///
/// The reranker suffix is the bare assistant header — no empty reasoning block
/// — which is why this renders with `thinking(true)` and an explicit system
/// turn instead of the chat default.
pub fn rerank_prompt(instruction: &str, query: &str, document: &str) -> String {
    let user = format!("<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}");
    ChatTemplate::new()
        .thinking(true)
        .with_system(None::<String>)
        .render(
            &[
                ChatMessage::system(RERANK_SYSTEM_PROMPT),
                ChatMessage::user(user),
            ],
            true,
        )
}

/// Truncate an embedding to `dims` (Matryoshka) and re-normalize.
///
/// `dims == 0` or `dims >= embedding.len()` returns the full L2-normalized
/// vector. The re-normalization is required: a truncated unit vector is no
/// longer unit length (`docs/RESEARCH.md` §8).
pub fn truncate_embedding(embedding: &[f32], dims: usize) -> Vec<f32> {
    if dims == 0 || dims >= embedding.len() {
        l2_normalize(embedding)
    } else {
        l2_normalize(&embedding[..dims])
    }
}

/// Reranker score `P(yes)` from the two final-position logits.
///
/// This is the official formula: softmax over `[no, yes]`, taking the `yes`
/// component, which reduces to the logistic function of their difference.
pub fn yes_no_score(no_logit: f32, yes_logit: f32) -> Result<f32, Qwen3Error> {
    let diff = yes_logit - no_logit;
    if diff.is_nan() {
        return Err(Qwen3Error::Kernel(
            "reranker logits are not a number".to_string(),
        ));
    }
    Ok(1.0 / (1.0 + (-diff).exp()))
}

/// The `yes` / `no` token ids the reranker scores.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RerankIds {
    /// Token id of `yes`.
    pub yes: u32,
    /// Token id of `no`.
    pub no: u32,
}

impl RerankIds {
    /// Resolve the ids from a Qwen tokenizer.
    pub fn from_tokenizer(tokenizer: &TokenizerAdapter) -> Result<Self, Qwen3Error> {
        let require = |token: &str| -> Result<u32, Qwen3Error> {
            tokenizer
                .token_to_id(token)
                .ok_or_else(|| Qwen3Error::MissingToken(token.to_string()))
        };
        Ok(Self {
            yes: require("yes")?,
            no: require("no")?,
        })
    }
}

/// L2-normalize a vector; a zero vector is returned unchanged.
pub fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        v.iter().map(|x| x / norm).collect()
    } else {
        v.to_vec()
    }
}

/// A single-sequence generation session.
pub struct Qwen3Session<'a> {
    engine: &'a Qwen3Engine,
    cache: KvCache,
    pos: usize,
    /// Backend KV store mirroring the host cache for decode (present only
    /// when a backend is attached and the reference path is off). Prefill
    /// itself stays on the host path; its rows are synced in afterwards.
    gpu_kv: Option<Box<dyn KvStore>>,
    /// Deferred `reserve_kv` failure from `new`; checked at first use.
    gpu_init_error: Option<String>,
}

impl<'a> Qwen3Session<'a> {
    /// Empty session for `engine`.
    pub fn new(engine: &'a Qwen3Engine) -> Self {
        // GPU KV sessions are capped at 8192 positions.
        let mut gpu_kv: Option<Box<dyn KvStore>> = None;
        let mut gpu_init_error: Option<String> = None;
        if engine.backend.is_some() && !engine.reference_f32 {
            let backend = engine.backend.as_ref().expect("backend checked");
            let cap = engine.config.context_length.min(8192);
            match backend.reserve_kv(engine.config.n_layer, engine.config.kv_dim(), cap) {
                Ok(store) => gpu_kv = Some(store),
                Err(e) => gpu_init_error = Some(e),
            }
        }
        Self {
            cache: engine.new_cache(),
            engine,
            pos: 0,
            gpu_kv,
            gpu_init_error,
        }
    }

    fn check_gpu_init(&self) -> Result<(), Qwen3Error> {
        if let Some(error) = &self.gpu_init_error {
            return Err(Qwen3Error::Kernel(error.clone()));
        }
        Ok(())
    }

    /// Copy host-cache rows `0..upto` into the backend KV store (prefill
    /// sync; decode keeps the store current write-by-write).
    fn sync_gpu_kv(&self, upto: usize) -> Result<(), Qwen3Error> {
        if let Some(store) = &self.gpu_kv {
            for layer in 0..self.cache.n_layer() {
                for p in 0..upto {
                    store
                        .write(layer, true, p, self.cache.key(layer, p))
                        .map_err(Qwen3Error::Kernel)?;
                    store
                        .write(layer, false, p, self.cache.value(layer, p))
                        .map_err(Qwen3Error::Kernel)?;
                }
            }
        }
        Ok(())
    }

    fn truncate_gpu_kv(&self, len: usize) {
        if let Some(store) = &self.gpu_kv {
            // Best-effort rollback alongside the host cache; a stale store
            // row is overwritten by the next decode at the same position.
            let _ = store.truncate(len);
        }
    }

    /// Feed a prompt and return the final position's logits.
    ///
    /// Prompts run through the blocked prefill path: all positions are
    /// projected in one batched sweep per layer, and only the final position
    /// costs a vocabulary projection. The logits are identical to feeding the
    /// tokens one at a time ([`Self::decode`]) because every dot keeps the same
    /// kernel and accumulation order per `(row, token)` pair.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, Qwen3Error> {
        if tokens.is_empty() {
            return Err(Qwen3Error::EmptyPrompt);
        }
        self.check_gpu_init()?;
        let engine = self.engine;
        let n_embd = engine.config.n_embd;
        let mut x = vec![0.0f32; tokens.len() * n_embd];
        for (t, &token) in tokens.iter().enumerate() {
            let row = engine.embedding_row(token)?;
            x[t * n_embd..(t + 1) * n_embd].copy_from_slice(&row);
        }
        // A failed block forward can leave per-layer KV appends behind without
        // advancing `pos`; roll the cache back so the session stays usable.
        if let Err(error) = engine.block_forward(tokens, self.pos, &mut self.cache, &mut x) {
            self.cache.truncate(self.pos);
            self.truncate_gpu_kv(self.pos);
            return Err(error);
        }

        let last = &mut x[(tokens.len() - 1) * n_embd..tokens.len() * n_embd];
        ops::rmsnorm_inplace(last, &engine.output_norm, engine.config.rms_eps);
        // Advance the position only after the output projection succeeds, so a
        // failure anywhere in prefill rolls back to the pre-prompt state.
        let logits = match engine.logits_from_hidden(last) {
            Ok(logits) => logits,
            Err(error) => {
                self.cache.truncate(self.pos);
                self.truncate_gpu_kv(self.pos);
                return Err(error);
            }
        };
        // Prefill ran on the host cache; sync its rows into the backend
        // store so following decode steps attend over the prompt.
        if let Err(error) = self.sync_gpu_kv(self.pos + tokens.len()) {
            self.cache.truncate(self.pos);
            self.truncate_gpu_kv(self.pos);
            return Err(error);
        }
        self.pos += tokens.len();
        Ok(logits)
    }

    /// Feed one token at the next position.
    ///
    /// On error the KV cache is rolled back to the last good position, so a
    /// failed step does not poison the session.
    pub fn decode(&mut self, token: u32) -> Result<Vec<f32>, Qwen3Error> {
        self.check_gpu_init()?;
        let gpu_kv = self.gpu_kv.as_deref();
        match self.engine.step(token, self.pos, &mut self.cache, gpu_kv) {
            Ok(logits) => {
                self.pos += 1;
                Ok(logits)
            }
            Err(error) => {
                self.cache.truncate(self.pos);
                self.truncate_gpu_kv(self.pos);
                Err(error)
            }
        }
    }

    /// Next absolute position.
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Read-only KV cache view.
    pub fn cache(&self) -> &KvCache {
        &self.cache
    }

    /// Drop all cached positions.
    pub fn reset(&mut self) {
        self.cache.reset();
        self.pos = 0;
        self.truncate_gpu_kv(0);
    }
}

fn expect_tensor(gguf: &Gguf, name: &str) -> Result<TensorInfo, Qwen3Error> {
    gguf.tensor(name)
        .map(|view| view.info().clone())
        .ok_or_else(|| Qwen3Error::MissingTensor(name.to_string()))
}

fn tensor_f32(gguf: &Gguf, name: &str) -> Result<Vec<f32>, Qwen3Error> {
    gguf.tensor(name)
        .ok_or_else(|| Qwen3Error::MissingTensor(name.to_string()))?
        .to_f32()
        .map_err(Qwen3Error::Kernel)
}

fn expect_matrix(
    info: &TensorInfo,
    rows: usize,
    cols: usize,
    what: &str,
) -> Result<(), Qwen3Error> {
    if info.n_rows != rows || info.n_cols != cols {
        return Err(Qwen3Error::Shape {
            tensor: what.to_string(),
            expected: format!("{rows}x{cols}"),
            got: format!("{}x{}", info.n_rows, info.n_cols),
        });
    }
    Ok(())
}

fn expect_len(values: &[f32], len: usize, what: &str) -> Result<(), Qwen3Error> {
    if values.len() != len {
        return Err(Qwen3Error::Shape {
            tensor: what.to_string(),
            expected: format!("{len}"),
            got: format!("{}", values.len()),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{DType, MetaValue};

    fn info(name: &str, dims: &[u64]) -> TensorInfo {
        let n_cols = dims[0] as usize;
        let n_rows: usize = dims[1..].iter().map(|v| *v as usize).product();
        let n_elem = (n_cols * n_rows) as u64;
        TensorInfo {
            name: name.to_string(),
            dims: dims.to_vec(),
            dtype: DType::F32,
            offset: 0,
            start: 0,
            len: DType::F32.tensor_byte_len(n_elem).unwrap_or(0) as usize,
            n_cols,
            n_rows,
        }
    }

    fn meta(arch: &str) -> GgufMeta {
        let metadata = [
            ("general.architecture", MetaValue::String(arch.to_string())),
            ("qwen3.block_count", MetaValue::U32(2)),
            ("qwen3.embedding_length", MetaValue::U32(8)),
            ("qwen3.feed_forward_length", MetaValue::U32(16)),
            ("qwen3.attention.head_count", MetaValue::U32(2)),
            ("qwen3.attention.head_count_kv", MetaValue::U32(1)),
            ("qwen3.attention.key_length", MetaValue::U32(4)),
            (
                "qwen3.attention.layer_norm_rms_epsilon",
                MetaValue::F32(1e-6),
            ),
            ("qwen3.rope.freq_base", MetaValue::F32(1_000_000.0)),
            ("qwen3.context_length", MetaValue::U32(64)),
        ]
        .into_iter()
        .map(|(key, value)| (key.to_string(), value))
        .collect();
        GgufMeta {
            version: 3,
            alignment: 32,
            data_base: 0,
            file_size: 0,
            metadata,
            tensors: vec![info("token_embd.weight", &[8, 32])],
        }
    }

    fn set(meta: &mut GgufMeta, key: &str, value: MetaValue) {
        if let Some(entry) = meta.metadata.iter_mut().find(|(k, _)| k == key) {
            entry.1 = value;
        }
    }

    #[test]
    fn reads_qwen3_metadata() {
        let config = Qwen3Config::from_meta(&meta("qwen3")).unwrap();
        assert_eq!(config.n_layer, 2);
        assert_eq!(config.n_embd, 8);
        assert_eq!(config.n_ff, 16);
        assert_eq!(config.n_head, 2);
        assert_eq!(config.n_head_kv, 1);
        assert_eq!(config.head_dim, 4);
        assert_eq!(config.n_vocab, 32);
        assert_eq!(config.head_groups(), 2);
        assert_eq!(config.q_dim(), 8);
        assert_eq!(config.kv_dim(), 4);
        assert_eq!(config.context_length, 64);
        assert!(config.tied_output);
    }

    #[test]
    fn rejects_other_architectures() {
        assert!(matches!(
            Qwen3Config::from_meta(&meta("llama")),
            Err(Qwen3Error::UnsupportedArchitecture(_))
        ));
    }

    #[test]
    fn rejects_missing_metadata() {
        let mut meta = meta("qwen3");
        meta.metadata.retain(|(key, _)| key != "qwen3.block_count");
        assert!(matches!(
            Qwen3Config::from_meta(&meta),
            Err(Qwen3Error::MissingMetadata(_))
        ));
    }

    #[test]
    fn rejects_incompatible_gqa() {
        let mut meta = meta("qwen3");
        set(
            &mut meta,
            "qwen3.attention.head_count_kv",
            MetaValue::U32(3),
        );
        assert!(matches!(
            Qwen3Config::from_meta(&meta),
            Err(Qwen3Error::BadConfig(_))
        ));
    }

    #[test]
    fn l2_normalize_has_unit_norm() {
        let normalized = l2_normalize(&[3.0, 4.0]);
        let norm = normalized.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-6);
        assert_eq!(l2_normalize(&[0.0, 0.0]), vec![0.0, 0.0]);
    }

    #[test]
    fn embedding_query_text_uses_the_official_format() {
        assert_eq!(
            embed_query_text("retrieve relevant passages", "what is rust?"),
            "Instruct: retrieve relevant passages\nQuery:what is rust?"
        );
    }

    #[test]
    fn truncate_embedding_renormalizes_slices() {
        let embedding = l2_normalize(&[3.0, 4.0, 0.0]);
        let sliced = truncate_embedding(&embedding, 2);
        assert_eq!(sliced.len(), 2);
        let norm = sliced.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-6);
        assert!((sliced[0] - 0.6).abs() < 1e-6);
        // Zero / oversized dimensions keep the full vector.
        assert_eq!(truncate_embedding(&embedding, 0), embedding);
        assert_eq!(truncate_embedding(&embedding, 99), embedding);
    }

    #[test]
    fn yes_no_score_is_a_stable_logistic() {
        assert!((yes_no_score(1.0, 1.0).unwrap() - 0.5).abs() < 1e-6);
        assert!(yes_no_score(0.0, 10.0).unwrap() > 0.999);
        assert!(yes_no_score(10.0, 0.0).unwrap() < 1e-3);
        // Extreme differences saturate instead of producing NaN/inf.
        assert_eq!(yes_no_score(-1e30, 1e30).unwrap(), 1.0);
        assert_eq!(yes_no_score(1e30, -1e30).unwrap(), 0.0);
        assert!(yes_no_score(f32::NAN, 0.0).is_err());
    }

    #[test]
    fn rerank_prompt_matches_the_model_card() {
        use crate::chat::{IM_END, IM_START};
        let prompt = rerank_prompt(RERANK_DEFAULT_INSTRUCTION, "q", "d");
        let expected = format!(
            "{IM_START}system\n{RERANK_SYSTEM_PROMPT}{IM_END}\n\
             {IM_START}user\n<Instruct>: {RERANK_DEFAULT_INSTRUCTION}\n\
             <Query>: q\n<Document>: d{IM_END}\n\
             {IM_START}assistant\n"
        );
        assert_eq!(prompt, expected);
        // The reranker suffix carries no empty reasoning block.
        assert!(!prompt.contains(crate::chat::THINK_OPEN));
        assert!(!prompt.contains(crate::chat::THINK_CLOSE));
    }

    #[test]
    fn rerank_ids_fail_cleanly_without_yes_no_tokens() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/tiny-tokenizer.json"
        );
        let tokenizer = TokenizerAdapter::from_file(path).expect("tiny tokenizer loads");
        match RerankIds::from_tokenizer(&tokenizer) {
            Err(Qwen3Error::MissingToken(token)) => assert_eq!(token, "yes"),
            other => panic!("expected MissingToken, got {other:?}"),
        }
    }

    #[test]
    fn loads_pinned_model_when_present() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/Qwen3-0.6B-Q8_0.gguf");
        if !path.exists() {
            return;
        }
        let engine = Qwen3Engine::load(&path).expect("pinned model loads");
        let config = engine.config();
        assert_eq!(config.n_layer, 28);
        assert_eq!(config.n_embd, 1024);
        assert_eq!(config.n_head, 16);
        assert_eq!(config.n_head_kv, 8);
        assert_eq!(config.head_dim, 128);
        assert_eq!(config.n_ff, 3072);
        assert_eq!(config.n_vocab, 151936);
        assert!(config.tied_output);
    }
}
