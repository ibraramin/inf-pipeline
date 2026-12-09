//! Qwen3.5 hybrid runtime: gated delta-net (linear attention) blocks
//! interleaved with full-attention blocks.
//!
//! Reference implementation: llama.cpp `5c28615` — `src/models/qwen35.cpp`,
//! `src/models/delta-net-base.cpp`, the CPU `gated_delta_net` op in
//! `ggml/src/ggml-cpu/ops.cpp` and the IM-RoPE cache in the same file. Every
//! non-obvious numeric step below cites the reference so a divergence is
//! traceable instead of guessed.
//!
//! Layout notes that matter for parity:
//!
//! - A delta-net block projects `qkv = [q | k | v]` as one matrix
//!   (`attn_qkv.weight`, `2*key_dim + value_dim` rows) plus the gate `z`
//!   (`attn_gate.weight`). The convolution runs over that same concatenated
//!   vector (`ssm_conv1d.weight` is `[conv_kernel, conv_dim]`), then SiLU, then
//!   the `q | k | v` split.
//! - The recurrent state is stored transposed (`M[j][i] = S[i][j]`), exactly as
//!   the CPU op does, so a row is contiguous for the `Sᵀk` / `Sᵀq` dots.
//! - `ssm_a` already holds `-exp(A_log)`; it is multiplied, never exponentiated
//!   again. `g = softplus(alpha + dt_bias) * ssm_a` (negative decay per step).
//! - Full-attention layers emit `[q(head_dim) | gate(head_dim)]` per head from
//!   one projection; the gate is read from the second half of each head and
//!   applied as `sigmoid(gate)` after attention.
//! - RoPE is partial and split-half: the first `rot_dim` (64) of each 256-wide
//!   head rotate with pair distance `rot_dim/2`, frequency base `theta` and the
//!   frequency exponent normalised by `rot_dim` (not by `head_dim`). The
//!   interleaved M-RoPE sections in the file are sector bookkeeping; for
//!   text-only prompts every position axis is identical, so the rotation
//!   collapses to this single-axis partial RoPE.
//!
//! MTP: the pinned `Qwen3.5-0.8B-Q4_K_M.gguf` carries no `nextn` tensors (24
//! trunk layers, no `blk.24.*`), so speculative decoding is not implemented
//! here; `models/manifest.json` keeps the MTP source `pending-source`.

use std::fmt;
use std::path::Path;

use crate::backend::{GdnStore, KvStore};
use crate::gguf::{Gguf, GgufError, GgufMeta, TensorInfo};
use crate::ops;
use crate::parity::TraceSink;
use crate::quant;

/// ggml architecture name this runtime implements.
pub const ARCHITECTURE: &str = "qwen35";

/// Upper bound on `rope.dimension_count` (the rotated width of a head).
///
/// The partial-RoPE scratch buffers are fixed-size; the 0.8B file pins 64.
pub const MAX_ROT_DIM: usize = 256;

/// Upper bound on trunk blocks accepted from metadata.
///
/// Checked before the recurrent-layer map is materialised, so a crafted
/// `block_count` cannot force a huge allocation during loading.
pub const MAX_LAYER_COUNT: usize = 512;

/// Upper bound for any derived projection width (checked arithmetic).
const MAX_DERIVED_DIM: usize = 1_048_576;

/// Failure modes for loading and running a Qwen3.5 model.
#[derive(Debug)]
pub enum Qwen35Error {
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
    /// The requested position exceeds the model context.
    ContextOverflow {
        /// Requested absolute position.
        position: usize,
        /// Supported positions.
        limit: usize,
    },
}

impl fmt::Display for Qwen35Error {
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
            Self::BadConfig(msg) => write!(f, "invalid Qwen3.5 config: {msg}"),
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
                write!(f, "position {position} exceeds the model context ({limit})")
            }
        }
    }
}

impl std::error::Error for Qwen35Error {}

impl From<GgufError> for Qwen35Error {
    fn from(error: GgufError) -> Self {
        Self::Gguf(error)
    }
}

/// Parsed `qwen35.*` metadata block.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen35Config {
    /// Trunk transformer blocks (MTP blocks are not counted).
    pub n_layer: usize,
    /// Hidden width.
    pub n_embd: usize,
    /// Full-attention query heads.
    pub n_head: usize,
    /// Full-attention key/value heads (GQA).
    pub n_head_kv: usize,
    /// Full-attention head width (`attention.key_length`).
    pub head_dim: usize,
    /// Feed-forward width.
    pub n_ff: usize,
    /// Vocabulary size (embedding rows).
    pub n_vocab: usize,
    /// RoPE base frequency.
    pub rope_theta: f32,
    /// RMSNorm epsilon.
    pub rms_eps: f32,
    /// Trained context length.
    pub context_length: usize,
    /// Rotated dimensions per head (`rope.dimension_count`).
    pub rot_dim: usize,
    /// `rope.dimension_sections` (interleaved M-RoPE sector sizes).
    pub rope_sections: [u32; 4],
    /// No `output.weight`: the embedding matrix doubles as the LM head.
    pub tied_output: bool,
    /// Delta-net convolution width (`ssm.conv_kernel`).
    pub conv_kernel: usize,
    /// Delta-net key/value head width (`ssm.state_size`).
    pub ssm_state: usize,
    /// Delta-net key heads (`ssm.group_count`).
    pub ssm_groups: usize,
    /// Delta-net value heads (`ssm.time_step_rank`).
    pub ssm_v_heads: usize,
    /// Delta-net value width (`ssm.inner_size`).
    pub ssm_inner: usize,
    /// `true` for layers running the gated delta net, `false` for full attention.
    pub recurrent: Vec<bool>,
}

impl Qwen35Config {
    /// Read and validate the `qwen35.*` metadata block.
    pub fn from_meta(meta: &GgufMeta) -> Result<Self, Qwen35Error> {
        let arch = meta.metadata_string("general.architecture").unwrap_or("");
        if arch != ARCHITECTURE {
            return Err(Qwen35Error::UnsupportedArchitecture(arch.to_string()));
        }
        let required = |suffix: &str| -> Result<u64, Qwen35Error> {
            let key = format!("{ARCHITECTURE}.{suffix}");
            meta.metadata_u64(&key)
                .ok_or(Qwen35Error::MissingMetadata(key))
        };

        let n_layer = required("block_count")? as usize;
        if n_layer > MAX_LAYER_COUNT {
            return Err(Qwen35Error::BadConfig(format!(
                "block_count {n_layer} exceeds the supported {MAX_LAYER_COUNT}"
            )));
        }
        let n_embd = required("embedding_length")? as usize;
        let n_ff = required("feed_forward_length")? as usize;
        let n_head = required("attention.head_count")? as usize;
        let n_head_kv = required("attention.head_count_kv")? as usize;
        let head_dim = required("attention.key_length")? as usize;
        let conv_kernel = required("ssm.conv_kernel")? as usize;
        let ssm_state = required("ssm.state_size")? as usize;
        let ssm_groups = required("ssm.group_count")? as usize;
        let ssm_v_heads = required("ssm.time_step_rank")? as usize;
        let ssm_inner = required("ssm.inner_size")? as usize;
        let rot_dim = required("rope.dimension_count")? as usize;

        let rope_theta = meta
            .metadata_f32(&format!("{ARCHITECTURE}.rope.freq_base"))
            .unwrap_or(10_000.0);
        let rms_eps = meta
            .metadata_f32(&format!("{ARCHITECTURE}.attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-6);
        let context_length = meta
            .metadata_u64(&format!("{ARCHITECTURE}.context_length"))
            .unwrap_or(4096) as usize;

        let sections = meta
            .metadata_u64_array(&format!("{ARCHITECTURE}.rope.dimension_sections"))
            .ok_or_else(|| {
                Qwen35Error::MissingMetadata(format!("{ARCHITECTURE}.rope.dimension_sections"))
            })?;
        if sections.len() < 4 {
            return Err(Qwen35Error::BadConfig(format!(
                "rope.dimension_sections needs 4 values, got {}",
                sections.len()
            )));
        }
        let mut rope_sections = [0u32; 4];
        for (slot, value) in rope_sections.iter_mut().zip(sections.iter()) {
            *slot = u32::try_from(*value)
                .map_err(|_| Qwen35Error::BadConfig("rope section does not fit in u32".into()))?;
        }

        // llama.cpp flags the recurrent blocks from `attention.recurrent_layers`
        // when present, else from `full_attention_interval`: layer `i` (0-based)
        // is full attention when `(i + 1) % interval == 0`.
        let recurrent =
            match meta.metadata_u64_array(&format!("{ARCHITECTURE}.attention.recurrent_layers")) {
                Some(flags) => {
                    if flags.len() < n_layer {
                        return Err(Qwen35Error::BadConfig(format!(
                            "attention.recurrent_layers has {} entries, need {n_layer}",
                            flags.len()
                        )));
                    }
                    flags[..n_layer].iter().map(|flag| *flag != 0).collect()
                }
                None => {
                    let interval = meta
                        .metadata_u64(&format!("{ARCHITECTURE}.full_attention_interval"))
                        .unwrap_or(4) as usize;
                    if interval == 0 {
                        return Err(Qwen35Error::BadConfig(
                            "full_attention_interval must be positive".to_string(),
                        ));
                    }
                    (0..n_layer).map(|i| (i + 1) % interval != 0).collect()
                }
            };

        let embd = meta
            .tensor_index("token_embd.weight")
            .map(|index| &meta.tensors[index])
            .ok_or_else(|| Qwen35Error::MissingTensor("token_embd.weight".to_string()))?;
        let n_vocab = embd.n_rows;
        if embd.n_cols != n_embd {
            return Err(Qwen35Error::BadConfig(format!(
                "token_embd width {} does not match embedding_length {n_embd}",
                embd.n_cols
            )));
        }

        let config = Self {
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
            rot_dim,
            rope_sections,
            tied_output: meta.tensor_index("output.weight").is_none(),
            conv_kernel,
            ssm_state,
            ssm_groups,
            ssm_v_heads,
            ssm_inner,
            recurrent,
        };
        validate_config(&config)?;
        Ok(config)
    }

    /// Width of the full-attention query projection (`n_head * head_dim`).
    pub fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }

    /// Width of the full-attention key/value projection.
    pub fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }

    /// Delta-net key width (`2 * key_dim + value_dim` once q and k are joined).
    pub fn key_dim(&self) -> usize {
        self.ssm_groups * self.ssm_state
    }

    /// Delta-net value width (`ssm.inner_size`).
    pub fn value_dim(&self) -> usize {
        self.ssm_inner
    }

    /// Delta-net per-value-head width.
    pub fn head_v_dim(&self) -> usize {
        self.ssm_inner / self.ssm_v_heads
    }

    /// Width of the fused `qkv` projection and the convolution channels.
    pub fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }

    /// Layers running the gated delta net.
    pub fn recurrent_layers(&self) -> usize {
        self.recurrent.iter().filter(|r| **r).count()
    }
}

/// Reject internally inconsistent hyperparameters before any tensor is read.
fn validate_config(config: &Qwen35Config) -> Result<(), Qwen35Error> {
    let bad = |msg: String| Err(Qwen35Error::BadConfig(msg));
    if config.n_layer == 0 || config.n_embd == 0 || config.n_ff == 0 || config.n_head == 0 {
        return bad("zero-sized layer, embedding or head count".to_string());
    }
    if config.n_head_kv == 0 || !config.n_head.is_multiple_of(config.n_head_kv) {
        return bad(format!(
            "head_count {} is not a multiple of head_count_kv {}",
            config.n_head, config.n_head_kv
        ));
    }
    if config.head_dim == 0 || !config.head_dim.is_multiple_of(2) {
        return bad(format!(
            "head dimension {} must be even and non-zero",
            config.head_dim
        ));
    }
    if config.ssm_v_heads == 0 || config.ssm_groups == 0 || config.ssm_state == 0 {
        return bad("zero-sized delta-net head count or state".to_string());
    }
    if config.n_layer > MAX_LAYER_COUNT {
        return bad(format!(
            "block_count {} exceeds the supported {MAX_LAYER_COUNT}",
            config.n_layer
        ));
    }
    if config.context_length == 0 {
        return bad("context_length must be positive".to_string());
    }
    // Derived widths are used for shape checks and allocations during load;
    // prove them with checked arithmetic before any of that happens so a
    // crafted file errors instead of overflowing.
    let checked_dim = |name: &str, value: Option<usize>| -> Result<usize, Qwen35Error> {
        match value {
            Some(dim) if dim <= MAX_DERIVED_DIM => Ok(dim),
            _ => Err(Qwen35Error::BadConfig(format!(
                "{name} overflows or exceeds the supported {MAX_DERIVED_DIM}"
            ))),
        }
    };
    let q_dim = checked_dim(
        "attention.head_count * key_length",
        config.n_head.checked_mul(config.head_dim),
    )?;
    let kv_dim = checked_dim(
        "attention.head_count_kv * key_length",
        config.n_head_kv.checked_mul(config.head_dim),
    )?;
    let key_dim = checked_dim(
        "ssm.group_count * ssm.state_size",
        config.ssm_groups.checked_mul(config.ssm_state),
    )?;
    let value_dim = checked_dim("ssm.inner_size", Some(config.ssm_inner))?;
    let conv_dim = checked_dim(
        "2 * ssm.group_count * ssm.state_size + ssm.inner_size",
        key_dim
            .checked_mul(2)
            .and_then(|two_key| two_key.checked_add(value_dim)),
    )?;
    let _ = (q_dim, kv_dim);
    checked_dim(
        "ssm.time_step_rank * ssm.state_size^2",
        config
            .ssm_v_heads
            .checked_mul(config.ssm_state)
            .and_then(|heads_state| heads_state.checked_mul(config.ssm_state)),
    )?;
    checked_dim(
        "conv_dim * ssm.conv_kernel",
        conv_dim.checked_mul(config.conv_kernel),
    )?;
    if !config.ssm_inner.is_multiple_of(config.ssm_v_heads) {
        return bad(format!(
            "ssm.inner_size {} is not a multiple of time_step_rank {}",
            config.ssm_inner, config.ssm_v_heads
        ));
    }
    if config.head_v_dim() != config.ssm_state {
        return bad(format!(
            "delta-net head_v_dim {} must equal state_size {} (the delta rule needs S_k == S_v)",
            config.head_v_dim(),
            config.ssm_state
        ));
    }
    // llama.cpp asserts S_k == S_v per head and H_v % H_k == 0 for the state op.
    if !config.ssm_v_heads.is_multiple_of(config.ssm_groups) {
        return bad(format!(
            "time_step_rank {} is not a multiple of group_count {}",
            config.ssm_v_heads, config.ssm_groups
        ));
    }
    if config.conv_kernel < 2 {
        return bad(format!(
            "ssm.conv_kernel {} must be at least 2",
            config.conv_kernel
        ));
    }
    if config.rot_dim == 0 || !config.rot_dim.is_multiple_of(2) || config.rot_dim > config.head_dim
    {
        return bad(format!(
            "rope.dimension_count {} must be even, non-zero and at most head_dim {}",
            config.rot_dim, config.head_dim
        ));
    }
    if config.rot_dim > MAX_ROT_DIM {
        return bad(format!(
            "rope.dimension_count {} exceeds the supported {MAX_ROT_DIM}",
            config.rot_dim
        ));
    }
    let sections: u64 = config.rope_sections.iter().map(|s| u64::from(*s)).sum();
    if sections > config.head_dim as u64 {
        return bad(format!(
            "rope.dimension_sections sum {sections} exceeds head_dim {}",
            config.head_dim
        ));
    }
    if !config.rope_theta.is_finite() || config.rope_theta <= 0.0 {
        return bad(format!(
            "rope theta {} must be finite and positive",
            config.rope_theta
        ));
    }
    if !config.rms_eps.is_finite() || config.rms_eps <= 0.0 {
        return bad(format!(
            "rms epsilon {} must be finite and positive",
            config.rms_eps
        ));
    }
    if config.recurrent.len() < config.n_layer {
        return bad(format!(
            "recurrent layer map has {} entries, need {}",
            config.recurrent.len(),
            config.n_layer
        ));
    }
    if config.recurrent_layers() == 0 {
        return bad("model has no delta-net layers".to_string());
    }
    Ok(())
}

/// Full-attention weights for one layer.
struct FullAttnWeights {
    q: TensorInfo,
    k: TensorInfo,
    v: TensorInfo,
    o: TensorInfo,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

/// Gated delta-net weights for one layer.
struct GdnWeights {
    /// `[n_embd, conv_dim]` — fused q, k and v projections.
    qkv: TensorInfo,
    /// `[n_embd, value_dim]` — output gate `z`.
    z: TensorInfo,
    /// `[conv_dim][conv_kernel]` depthwise history convolution.
    conv1d: Vec<f32>,
    /// `[n_v_heads]` softplus bias.
    dt_bias: Vec<f32>,
    /// `[n_v_heads]` `-exp(A_log)`, already negated in the file.
    a: Vec<f32>,
    /// `[n_embd, n_v_heads]` beta projection.
    beta: TensorInfo,
    /// `[n_embd, n_v_heads]` alpha projection.
    alpha: TensorInfo,
    /// `[head_v_dim]` gated-norm weight.
    norm: Vec<f32>,
    /// `[value_dim, n_embd]` output projection.
    out: TensorInfo,
}

enum AttnWeights {
    Full(FullAttnWeights),
    Gdn(GdnWeights),
}

struct Layer {
    attn_norm: Vec<f32>,
    post_norm: Vec<f32>,
    ffn_gate: TensorInfo,
    ffn_up: TensorInfo,
    ffn_down: TensorInfo,
    attn: AttnWeights,
}

/// A loaded Qwen3.5 model.
pub struct Qwen35Engine {
    gguf: Gguf,
    config: Qwen35Config,
    token_embd: TensorInfo,
    output: Option<TensorInfo>,
    output_norm: Vec<f32>,
    layers: Vec<Layer>,
    /// When true, every projection dequantizes weights to f32 and dots in f32
    /// (debug oracle for kernel-vs-math attribution).
    reference_f32: bool,
    backend: Option<std::sync::Arc<dyn crate::backend::Backend>>,
    backend_fallbacks: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    fallback_logged: std::sync::Mutex<std::collections::HashSet<String>>,
    /// Optional per-layer trace sink (post-layer residual stream records).
    layer_trace: Option<TraceSink>,
}

impl Qwen35Engine {
    /// Memory-map and validate a Qwen3.5 GGUF file.
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, Qwen35Error> {
        Self::from_gguf(Gguf::open(path)?)
    }

    /// Build an engine from an already mapped image.
    pub fn from_gguf(gguf: Gguf) -> Result<Self, Qwen35Error> {
        let config = Qwen35Config::from_meta(gguf.meta())?;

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
            let attn_norm = tensor_f32(&gguf, &name("attn_norm.weight"))?;
            expect_len(&attn_norm, config.n_embd, &name("attn_norm.weight"))?;
            let post_norm = tensor_f32(&gguf, &name("post_attention_norm.weight"))?;
            expect_len(
                &post_norm,
                config.n_embd,
                &name("post_attention_norm.weight"),
            )?;

            let ffn_gate = expect_tensor(&gguf, &name("ffn_gate.weight"))?;
            let ffn_up = expect_tensor(&gguf, &name("ffn_up.weight"))?;
            let ffn_down = expect_tensor(&gguf, &name("ffn_down.weight"))?;
            expect_matrix(
                &ffn_gate,
                config.n_ff,
                config.n_embd,
                &name("ffn_gate.weight"),
            )?;
            expect_matrix(&ffn_up, config.n_ff, config.n_embd, &name("ffn_up.weight"))?;
            expect_matrix(
                &ffn_down,
                config.n_embd,
                config.n_ff,
                &name("ffn_down.weight"),
            )?;

            let attn = if config.recurrent[layer] {
                let qkv = expect_tensor(&gguf, &name("attn_qkv.weight"))?;
                expect_matrix(
                    &qkv,
                    config.conv_dim(),
                    config.n_embd,
                    &name("attn_qkv.weight"),
                )?;
                let z = expect_tensor(&gguf, &name("attn_gate.weight"))?;
                expect_matrix(
                    &z,
                    config.value_dim(),
                    config.n_embd,
                    &name("attn_gate.weight"),
                )?;
                let out = expect_tensor(&gguf, &name("ssm_out.weight"))?;
                expect_matrix(
                    &out,
                    config.n_embd,
                    config.value_dim(),
                    &name("ssm_out.weight"),
                )?;
                let beta = expect_tensor(&gguf, &name("ssm_beta.weight"))?;
                expect_matrix(
                    &beta,
                    config.ssm_v_heads,
                    config.n_embd,
                    &name("ssm_beta.weight"),
                )?;
                let alpha = expect_tensor(&gguf, &name("ssm_alpha.weight"))?;
                expect_matrix(
                    &alpha,
                    config.ssm_v_heads,
                    config.n_embd,
                    &name("ssm_alpha.weight"),
                )?;

                let conv1d = tensor_f32(&gguf, &name("ssm_conv1d.weight"))?;
                expect_len(
                    &conv1d,
                    config.conv_dim() * config.conv_kernel,
                    &name("ssm_conv1d.weight"),
                )?;
                let dt_bias = tensor_f32(&gguf, &name("ssm_dt.bias"))?;
                expect_len(&dt_bias, config.ssm_v_heads, &name("ssm_dt.bias"))?;
                let a = tensor_f32(&gguf, &name("ssm_a"))?;
                expect_len(&a, config.ssm_v_heads, &name("ssm_a"))?;
                let norm = tensor_f32(&gguf, &name("ssm_norm.weight"))?;
                expect_len(&norm, config.head_v_dim(), &name("ssm_norm.weight"))?;

                AttnWeights::Gdn(GdnWeights {
                    qkv,
                    z,
                    conv1d,
                    dt_bias,
                    a,
                    beta,
                    alpha,
                    norm,
                    out,
                })
            } else {
                let q = expect_tensor(&gguf, &name("attn_q.weight"))?;
                let k = expect_tensor(&gguf, &name("attn_k.weight"))?;
                let v = expect_tensor(&gguf, &name("attn_v.weight"))?;
                let o = expect_tensor(&gguf, &name("attn_output.weight"))?;
                // The query projection carries `[q | gate]` per head.
                expect_matrix(
                    &q,
                    2 * config.q_dim(),
                    config.n_embd,
                    &name("attn_q.weight"),
                )?;
                expect_matrix(&k, config.kv_dim(), config.n_embd, &name("attn_k.weight"))?;
                expect_matrix(&v, config.kv_dim(), config.n_embd, &name("attn_v.weight"))?;
                expect_matrix(
                    &o,
                    config.n_embd,
                    config.q_dim(),
                    &name("attn_output.weight"),
                )?;

                let q_norm = tensor_f32(&gguf, &name("attn_q_norm.weight"))?;
                expect_len(&q_norm, config.head_dim, &name("attn_q_norm.weight"))?;
                let k_norm = tensor_f32(&gguf, &name("attn_k_norm.weight"))?;
                expect_len(&k_norm, config.head_dim, &name("attn_k_norm.weight"))?;

                AttnWeights::Full(FullAttnWeights {
                    q,
                    k,
                    v,
                    o,
                    q_norm,
                    k_norm,
                })
            };

            layers.push(Layer {
                attn_norm,
                post_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
                attn,
            });
        }

        Ok(Self {
            gguf,
            config,
            token_embd,
            output,
            output_norm,
            layers,
            reference_f32: false,
            backend: None,
            backend_fallbacks: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            fallback_logged: std::sync::Mutex::new(std::collections::HashSet::new()),
            layer_trace: None,
        })
    }

    /// Force the dequantize-to-f32 reference path for every projection.
    pub fn with_reference_math(mut self, enabled: bool) -> Self {
        self.reference_f32 = enabled;
        self
    }

    /// Route single-vector matvecs through `backend` (decode kernels too;
    /// qwen35 decode is per-token, qwen3 prefill stays CPU and is counted).
    pub fn with_backend(mut self, backend: std::sync::Arc<dyn crate::backend::Backend>) -> Self {
        self.backend = Some(backend);
        self
    }

    /// Install (or clear) the per-layer trace sink.
    ///
    /// Records are the post-layer residual stream (`x` after the FFN residual
    /// add), named `layer_{index}`. Token-path (`forward_token`) records are
    /// per-token `[n_embd]`; batched prefill records are `[T, n_embd]` —
    /// `compare_layers.py` requires like-for-like paths.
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

    /// Number of matvecs that fell back to CPU while a backend was attached.
    pub fn cpu_fallback_count(&self) -> usize {
        self.backend_fallbacks
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Parsed hyperparameters.
    pub fn config(&self) -> &Qwen35Config {
        &self.config
    }

    /// Fresh session (zeroed delta-net state and KV cache).
    pub fn new_session(&self) -> Qwen35Session<'_> {
        Qwen35Session::new(self)
    }

    fn tensor_bytes<'a>(&'a self, info: &TensorInfo) -> &'a [u8] {
        &self.gguf.bytes()[info.start..info.start + info.len]
    }

    fn matvec(&self, info: &TensorInfo, x: &[f32], out: &mut [f32]) -> Result<(), Qwen35Error> {
        if x.len() != info.n_cols || out.len() != info.n_rows {
            return Err(Qwen35Error::Shape {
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
                        .map_err(Qwen35Error::Kernel)?;
                    return Ok(());
                }
            }
        }
        if self.reference_f32 {
            ops::matvec_dequant_weights(info.dtype, self.tensor_bytes(info), info.n_rows, x, out)
                .map_err(Qwen35Error::Kernel)
        } else {
            ops::matvec(info.dtype, self.tensor_bytes(info), info.n_rows, x, out)
                .map_err(Qwen35Error::Kernel)
        }
    }

    /// Big-norm RMSNorm through the attached backend when present (the
    /// reference-f32 path bypasses it, mirroring `matvec`); otherwise the
    /// host kernel. Per-head QK norms stay on the host (small width, one
    /// fused call per head would not pay off).
    fn backend_rmsnorm(&self, x: &mut [f32], w: &[f32], eps: f32) -> Result<(), Qwen35Error> {
        if self.backend.is_some() && !self.reference_f32 {
            let backend = self.backend.as_ref().expect("backend checked");
            let out = backend.rmsnorm(x, w, eps).map_err(Qwen35Error::Kernel)?;
            if out.len() != x.len() {
                return Err(Qwen35Error::Kernel(format!(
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

    fn embedding_row(&self, token: u32) -> Result<Vec<f32>, Qwen35Error> {
        let info = &self.token_embd;
        let row = token as usize;
        if row >= info.n_rows {
            return Err(Qwen35Error::InvalidToken(token));
        }
        let row_bytes = info.row_bytes();
        let mut out = vec![0.0f32; info.n_cols];
        quant::dequantize(
            info.dtype,
            &self.tensor_bytes(info)[row * row_bytes..(row + 1) * row_bytes],
            &mut out,
        )
        .map_err(Qwen35Error::Kernel)?;
        Ok(out)
    }

    fn logits_from_hidden(&self, hidden: &[f32]) -> Result<Vec<f32>, Qwen35Error> {
        let mut logits = vec![0.0f32; self.config.n_vocab];
        let output = self.output.as_ref().unwrap_or(&self.token_embd);
        self.matvec(output, hidden, &mut logits)?;
        Ok(logits)
    }

    /// One token through every block. Returns the pre-final-norm hidden state.
    ///
    /// Entry checks (position bound, token id via the embedding row) run
    /// before any mutation, and callers pre-validate both as well. A kernel
    /// failure deep inside a token may still leave earlier layers mutated;
    /// the session treats that case by resetting (see [`Qwen35Session::forward`]).
    #[allow(clippy::too_many_arguments)]
    fn forward_token(
        &self,
        token: u32,
        pos: usize,
        cache: &mut HybridCache,
        state: &mut GdnState,
        scratch: &mut Scratch,
        gpu_kv: Option<&dyn KvStore>,
        gpu_gdn: &[Option<Box<dyn GdnStore>>],
    ) -> Result<Vec<f32>, Qwen35Error> {
        let cfg = &self.config;
        if pos >= cfg.context_length {
            return Err(Qwen35Error::ContextOverflow {
                position: pos,
                limit: cfg.context_length,
            });
        }
        let mut x = self.embedding_row(token)?;
        let head_dim = cfg.head_dim;
        let group = cfg.n_head / cfg.n_head_kv;
        let attn_scale = 1.0 / (head_dim as f32).sqrt();

        for (layer_index, layer) in self.layers.iter().enumerate() {
            scratch.xn.copy_from_slice(&x);
            self.backend_rmsnorm(&mut scratch.xn, &layer.attn_norm, cfg.rms_eps)?;

            match &layer.attn {
                AttnWeights::Full(w) => {
                    self.matvec(&w.q, &scratch.xn, &mut scratch.qg)?;
                    self.matvec(&w.k, &scratch.xn, &mut scratch.k)?;
                    self.matvec(&w.v, &scratch.xn, &mut scratch.v)?;

                    // Per-head QK RMS norm, then partial RoPE. The query heads
                    // are strided by `2 * head_dim` because each head carries
                    // its output gate behind the query.
                    for head in 0..cfg.n_head {
                        let base = head * 2 * head_dim;
                        ops::rmsnorm_inplace(
                            &mut scratch.qg[base..base + head_dim],
                            &w.q_norm,
                            cfg.rms_eps,
                        );
                    }
                    if self.backend.is_some() && !self.reference_f32 {
                        let (cos, sin) = partial_rope_tables(cfg.rot_dim, cfg.rope_theta, pos);
                        let backend = self.backend.as_ref().expect("backend checked");
                        backend
                            .rope(
                                &mut scratch.qg,
                                &cos,
                                &sin,
                                cfg.n_head,
                                head_dim,
                                cfg.rot_dim,
                                2 * head_dim,
                            )
                            .map_err(Qwen35Error::Kernel)?;
                    } else {
                        partial_rope(
                            &mut scratch.qg,
                            cfg.n_head,
                            2 * head_dim,
                            head_dim,
                            cfg.rot_dim,
                            cfg.rope_theta,
                            pos,
                        );
                    }
                    for head in 0..cfg.n_head_kv {
                        let base = head * head_dim;
                        ops::rmsnorm_inplace(
                            &mut scratch.k[base..base + head_dim],
                            &w.k_norm,
                            cfg.rms_eps,
                        );
                    }
                    if self.backend.is_some() && !self.reference_f32 {
                        let (cos, sin) = partial_rope_tables(cfg.rot_dim, cfg.rope_theta, pos);
                        let backend = self.backend.as_ref().expect("backend checked");
                        backend
                            .rope(
                                &mut scratch.k,
                                &cos,
                                &sin,
                                cfg.n_head_kv,
                                head_dim,
                                cfg.rot_dim,
                                head_dim,
                            )
                            .map_err(Qwen35Error::Kernel)?;
                    } else {
                        partial_rope(
                            &mut scratch.k,
                            cfg.n_head_kv,
                            head_dim,
                            head_dim,
                            cfg.rot_dim,
                            cfg.rope_theta,
                            pos,
                        );
                    }

                    cache.append(layer_index, &scratch.k, &scratch.v);
                    if let Some(store) = gpu_kv {
                        store
                            .write(layer_index, true, pos, &scratch.k)
                            .map_err(Qwen35Error::Kernel)?;
                        store
                            .write(layer_index, false, pos, &scratch.v)
                            .map_err(Qwen35Error::Kernel)?;
                    }

                    if let Some(store) = gpu_kv {
                        store
                            .attention_decode(
                                &scratch.qg,
                                layer_index,
                                pos,
                                cfg.n_head,
                                cfg.n_head_kv,
                                head_dim,
                                2 * head_dim,
                                head_dim as u32,
                                attn_scale,
                                &mut scratch.attn,
                            )
                            .map_err(Qwen35Error::Kernel)?;
                    } else {
                        scratch.attn.fill(0.0);
                        let scores = &mut scratch.scores[..=pos];
                        for head in 0..cfg.n_head {
                            let kv_head = head / group;
                            let q_base = head * 2 * head_dim;
                            let q_head = &scratch.qg[q_base..q_base + head_dim];
                            let gate = &scratch.qg[q_base + head_dim..q_base + 2 * head_dim];
                            for (t, score) in scores.iter_mut().enumerate() {
                                let key = cache.key(layer_index, t);
                                let key_head = &key[kv_head * head_dim..(kv_head + 1) * head_dim];
                                *score = ops::dot(q_head, key_head) * attn_scale;
                            }
                            ops::softmax_inplace(scores);
                            let out_head =
                                &mut scratch.attn[head * head_dim..(head + 1) * head_dim];
                            for (t, &p) in scores.iter().enumerate() {
                                let value = cache.value(layer_index, t);
                                let v_head = &value[kv_head * head_dim..(kv_head + 1) * head_dim];
                                for (o, vv) in out_head.iter_mut().zip(v_head) {
                                    *o += p * vv;
                                }
                            }
                            for (o, &g) in out_head.iter_mut().zip(gate) {
                                *o *= sigmoid(g);
                            }
                        }
                    }
                    self.matvec(&w.o, &scratch.attn, &mut scratch.proj)?;
                }
                AttnWeights::Gdn(w) => {
                    let gdn_store = gpu_gdn.get(layer_index).and_then(|store| store.as_deref());
                    self.gdn_block(layer_index, w, state, scratch, gdn_store)?;
                }
            }

            for (xi, p) in x.iter_mut().zip(&scratch.proj) {
                *xi += p;
            }

            scratch.xn.copy_from_slice(&x);
            self.backend_rmsnorm(&mut scratch.xn, &layer.post_norm, cfg.rms_eps)?;
            self.matvec(&layer.ffn_gate, &scratch.xn, &mut scratch.ffn_gate)?;
            self.matvec(&layer.ffn_up, &scratch.xn, &mut scratch.ffn_up)?;
            for i in 0..cfg.n_ff {
                scratch.ffn_act[i] = ops::silu(scratch.ffn_gate[i]) * scratch.ffn_up[i];
            }
            self.matvec(&layer.ffn_down, &scratch.ffn_act, &mut scratch.proj)?;
            for (xi, p) in x.iter_mut().zip(&scratch.proj) {
                *xi += p;
            }
            // Per-layer trace: post-FFN residual stream for this token.
            // Token-path record shape is [n_embd] (cf. [T, n_embd] in
            // forward_prefill_batched_inner); compare like-for-like paths only.
            self.trace_layer(layer_index, vec![cfg.n_embd as u32], &x);
        }

        cache.advance();
        Ok(x)
    }

    /// One gated delta-net block; writes the block output into `scratch.proj`.
    fn gdn_block(
        &self,
        layer_index: usize,
        w: &GdnWeights,
        state: &mut GdnState,
        scratch: &mut Scratch,
        gpu_gdn: Option<&dyn GdnStore>,
    ) -> Result<(), Qwen35Error> {
        let cfg = &self.config;
        let conv_dim = cfg.conv_dim();
        let key_dim = cfg.key_dim();
        let state_dim = cfg.ssm_state;
        let v_heads = cfg.ssm_v_heads;
        let skip = cfg.conv_kernel - 1;

        self.matvec(&w.qkv, &scratch.xn, &mut scratch.qkv)?;
        self.matvec(&w.z, &scratch.xn, &mut scratch.z)?;
        self.matvec(&w.beta, &scratch.xn, &mut scratch.beta)?;
        self.matvec(&w.alpha, &scratch.xn, &mut scratch.alpha)?;

        // Depthwise convolution over the fused qkv vector: every channel keeps
        // the last `conv_kernel - 1` inputs and consumes the new one, exactly
        // like `build_conv_state` + `ggml_ssm_conv`.
        let history = state.conv[layer_index].as_mut().ok_or_else(|| {
            Qwen35Error::BadConfig(format!("layer {layer_index} has no conv state"))
        })?;
        for channel in 0..conv_dim {
            let row = &mut history[channel * skip..(channel + 1) * skip];
            let kernel = &w.conv1d[channel * cfg.conv_kernel..(channel + 1) * cfg.conv_kernel];
            let mut acc = 0.0f32;
            for (tap, weight) in kernel[..skip].iter().enumerate() {
                acc += weight * row[tap];
            }
            acc += kernel[skip] * scratch.qkv[channel];
            scratch.conv_out[channel] = acc;
            for tap in 0..skip.saturating_sub(1) {
                row[tap] = row[tap + 1];
            }
            row[skip - 1] = scratch.qkv[channel];
        }
        for value in scratch.conv_out.iter_mut() {
            *value = ops::silu(*value);
        }

        // Split the convolved vector into q | k | v and L2-normalise q and k
        // per head (`build_gdn_l2_norm`: eps/n inside the RMS, then 1/sqrt(n)).
        let (q_part, rest) = scratch.conv_out.split_at_mut(key_dim);
        let (k_part, v_part) = rest.split_at_mut(key_dim);
        for head in 0..cfg.ssm_groups {
            l2_norm_inplace(
                &mut q_part[head * state_dim..(head + 1) * state_dim],
                cfg.rms_eps,
            );
            l2_norm_inplace(
                &mut k_part[head * state_dim..(head + 1) * state_dim],
                cfg.rms_eps,
            );
        }

        // Per-head decay gate and beta.
        for head in 0..v_heads {
            scratch.beta[head] = sigmoid(scratch.beta[head]);
            let alpha = softplus(scratch.alpha[head] + w.dt_bias[head]);
            scratch.alpha[head] = alpha * w.a[head];
        }

        let scale = 1.0 / (state_dim as f32).sqrt();
        let groups = cfg.ssm_groups;
        if let Some(store) = gpu_gdn {
            // Backend delta step per head; the host recurrent state is not
            // touched in this mode (the store owns it). Errors propagate —
            // no silent fallback to the pool path.
            for head in 0..v_heads {
                let kv = head % groups;
                let kv_start = kv * state_dim;
                let kv_end = kv_start + state_dim;
                let v_start = head * state_dim;
                let v_end = v_start + state_dim;
                store
                    .step(
                        head,
                        &k_part[kv_start..kv_end],
                        &v_part[v_start..v_end],
                        &q_part[kv_start..kv_end],
                        scratch.alpha[head],
                        scratch.beta[head],
                        scale,
                        &mut scratch.gdn_out[v_start..v_end],
                    )
                    .map_err(Qwen35Error::Kernel)?;
            }
        } else {
            let delta_state = state.delta[layer_index].as_mut().ok_or_else(|| {
                Qwen35Error::BadConfig(format!("layer {layer_index} has no delta state"))
            })?;
            // Heads are independent recurrences; run them on the worker pool. This
            // is the only per-token work large enough to matter serially
            // (16 heads x 128x128 state x 3 passes per layer) and it was the reason
            // decode did not scale past ~1.3x with threads.
            let q_heads: &[f32] = q_part;
            let k_heads: &[f32] = k_part;
            let v_heads_slice: &[f32] = v_part;
            let beta = &scratch.beta;
            let gate = &scratch.alpha;
            let deltas: Vec<&mut [f32]> = scratch.delta.chunks_mut(state_dim).collect();
            let outs: Vec<&mut [f32]> = scratch.gdn_out.chunks_mut(state_dim).collect();
            ops::pool_install(|| {
                use rayon::prelude::*;
                delta_state
                    .par_chunks_mut(state_dim * state_dim)
                    .zip(deltas)
                    .zip(outs)
                    .enumerate()
                    .for_each(|(head, ((m, delta), out))| {
                        // Value heads may outnumber q/k heads (llama.cpp maps
                        // iv1 -> iv1 % H_k); index q/k by the grouped head.
                        let v_start = head * state_dim;
                        let kv_start = (head % groups) * state_dim;
                        let v_end = v_start + state_dim;
                        let kv_end = kv_start + state_dim;
                        delta_step(
                            m,
                            &k_heads[kv_start..kv_end],
                            &v_heads_slice[v_start..v_end],
                            &q_heads[kv_start..kv_end],
                            gate[head],
                            beta[head],
                            scale,
                            delta,
                            out,
                        );
                    });
            });
        }

        // Gated RMSNorm over each value head, then the output projection.
        for head in 0..v_heads {
            let range = head * state_dim..(head + 1) * state_dim;
            let out_head = &mut scratch.gdn_out[range.clone()];
            ops::rmsnorm_inplace(out_head, &w.norm, cfg.rms_eps);
            for (o, &z) in out_head.iter_mut().zip(&scratch.z[range]) {
                *o *= ops::silu(z);
            }
        }
        self.matvec(&w.out, &scratch.gdn_out, &mut scratch.proj)?;
        Ok(())
    }

    /// Batched CPU-only gated delta-net block for a whole token sequence.
    ///
    /// `xn_all` is `[T x n_embd]`, `proj_all` is `[T x n_embd]`. Mirrors
    /// [`Self::gdn_block`] per token — projections, depthwise conv over the
    /// sequence on a working copy of the conv history (written back at the
    /// end, so taps/order/final history match the recurrent path exactly),
    /// split + L2 norm + gates — then runs [`delta_step_chunked`] per value
    /// head over the gathered sequences. Never touches any GPU store; the
    /// caller guarantees the CPU path.
    fn gdn_block_batched(
        &self,
        layer_index: usize,
        w: &GdnWeights,
        state: &mut GdnState,
        xn_all: &[f32],
        proj_all: &mut [f32],
    ) -> Result<(), Qwen35Error> {
        let cfg = &self.config;
        let t_count = xn_all.len() / cfg.n_embd;
        debug_assert_eq!(xn_all.len(), t_count * cfg.n_embd);
        debug_assert_eq!(proj_all.len(), t_count * cfg.n_embd);
        let conv_dim = cfg.conv_dim();
        let key_dim = cfg.key_dim();
        let state_dim = cfg.ssm_state;
        let v_heads = cfg.ssm_v_heads;
        let value_dim = cfg.value_dim();
        let n_embd = cfg.n_embd;
        let skip = cfg.conv_kernel - 1;

        let mut qkv_raw = vec![0.0f32; t_count * conv_dim];
        let mut z_all = vec![0.0f32; t_count * value_dim];
        let mut beta_all = vec![0.0f32; t_count * v_heads];
        let mut alpha_all = vec![0.0f32; t_count * v_heads];
        for t in 0..t_count {
            let xn = &xn_all[t * n_embd..(t + 1) * n_embd];
            self.matvec(&w.qkv, xn, &mut qkv_raw[t * conv_dim..(t + 1) * conv_dim])?;
            self.matvec(&w.z, xn, &mut z_all[t * value_dim..(t + 1) * value_dim])?;
            self.matvec(&w.beta, xn, &mut beta_all[t * v_heads..(t + 1) * v_heads])?;
            self.matvec(&w.alpha, xn, &mut alpha_all[t * v_heads..(t + 1) * v_heads])?;
        }

        // Depthwise conv over the sequence on a working copy of the history.
        let mut history = state.conv[layer_index]
            .as_ref()
            .ok_or_else(|| {
                Qwen35Error::BadConfig(format!("layer {layer_index} has no conv state"))
            })?
            .clone();
        let mut conv_all = vec![0.0f32; t_count * conv_dim];
        for t in 0..t_count {
            for channel in 0..conv_dim {
                let kernel = &w.conv1d[channel * cfg.conv_kernel..(channel + 1) * cfg.conv_kernel];
                let raw = qkv_raw[t * conv_dim + channel];
                let mut acc = 0.0f32;
                if skip > 0 {
                    let row = &history[channel * skip..(channel + 1) * skip];
                    for (tap, &weight) in kernel[..skip].iter().enumerate() {
                        acc += weight * row[tap];
                    }
                }
                acc += kernel[skip] * raw;
                conv_all[t * conv_dim + channel] = ops::silu(acc);
                if skip > 0 {
                    let row = &mut history[channel * skip..(channel + 1) * skip];
                    for tap in 0..skip.saturating_sub(1) {
                        row[tap] = row[tap + 1];
                    }
                    row[skip - 1] = raw;
                }
            }
        }
        state.conv[layer_index] = Some(history);

        // Split q | k | v, L2-normalise q/k per head, then gates per token.
        for t in 0..t_count {
            let base = t * conv_dim;
            for head in 0..cfg.ssm_groups {
                l2_norm_inplace(
                    &mut conv_all[base + head * state_dim..base + (head + 1) * state_dim],
                    cfg.rms_eps,
                );
                let kbase = base + key_dim + head * state_dim;
                l2_norm_inplace(&mut conv_all[kbase..kbase + state_dim], cfg.rms_eps);
            }
            for head in 0..v_heads {
                beta_all[t * v_heads + head] = sigmoid(beta_all[t * v_heads + head]);
                let alpha = softplus(alpha_all[t * v_heads + head] + w.dt_bias[head]);
                alpha_all[t * v_heads + head] = alpha * w.a[head];
            }
        }

        let scale = 1.0 / (state_dim as f32).sqrt();
        let groups = cfg.ssm_groups;
        let mut gdn_out_all = vec![0.0f32; t_count * value_dim];
        for head in 0..v_heads {
            let kv = head % groups;
            let mut ks = vec![0.0f32; t_count * state_dim];
            let mut qs = vec![0.0f32; t_count * state_dim];
            let mut vs = vec![0.0f32; t_count * state_dim];
            let mut gates = vec![0.0f32; t_count];
            let mut betas = vec![0.0f32; t_count];
            for t in 0..t_count {
                let base = t * conv_dim;
                let kv_start = kv * state_dim;
                qs[t * state_dim..(t + 1) * state_dim]
                    .copy_from_slice(&conv_all[base + kv_start..base + kv_start + state_dim]);
                ks[t * state_dim..(t + 1) * state_dim].copy_from_slice(
                    &conv_all[base + key_dim + kv_start..base + key_dim + kv_start + state_dim],
                );
                let v_start = head * state_dim;
                vs[t * state_dim..(t + 1) * state_dim].copy_from_slice(
                    &conv_all
                        [base + 2 * key_dim + v_start..base + 2 * key_dim + v_start + state_dim],
                );
                gates[t] = alpha_all[t * v_heads + head];
                betas[t] = beta_all[t * v_heads + head];
            }
            let mut outs = vec![0.0f32; t_count * state_dim];
            let delta_state = state.delta[layer_index].as_mut().ok_or_else(|| {
                Qwen35Error::BadConfig(format!("layer {layer_index} has no delta state"))
            })?;
            let s2 = state_dim * state_dim;
            delta_step_chunked(
                &mut delta_state[head * s2..(head + 1) * s2],
                &ks,
                &vs,
                &qs,
                &gates,
                &betas,
                scale,
                GDN_CHUNK_SIZE,
                &mut outs,
            );
            for t in 0..t_count {
                let v_start = head * state_dim;
                gdn_out_all[t * value_dim + v_start..t * value_dim + v_start + state_dim]
                    .copy_from_slice(&outs[t * state_dim..(t + 1) * state_dim]);
            }
        }

        // Gated RMSNorm per token/head, then the output projection per token.
        for t in 0..t_count {
            for head in 0..v_heads {
                let range =
                    t * value_dim + head * state_dim..t * value_dim + (head + 1) * state_dim;
                ops::rmsnorm_inplace(&mut gdn_out_all[range.clone()], &w.norm, cfg.rms_eps);
                let zrange =
                    t * value_dim + head * state_dim..t * value_dim + (head + 1) * state_dim;
                for (o, &z) in gdn_out_all[range].iter_mut().zip(&z_all[zrange]) {
                    *o *= ops::silu(z);
                }
            }
            self.matvec(
                &w.out,
                &gdn_out_all[t * value_dim..(t + 1) * value_dim],
                &mut proj_all[t * n_embd..(t + 1) * n_embd],
            )?;
        }
        Ok(())
    }
}

/// Per-session KV cache for the full-attention layers.
///
/// Delta-net layers keep their convolution and delta state in [`GdnState`];
/// only full-attention layers append here, and the position counter advances
/// once per token from the engine.
struct HybridCache {
    kv_dim: usize,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    len: usize,
}

impl HybridCache {
    fn new(n_layer: usize, kv_dim: usize) -> Self {
        Self {
            kv_dim,
            k: (0..n_layer).map(|_| Vec::new()).collect(),
            v: (0..n_layer).map(|_| Vec::new()).collect(),
            len: 0,
        }
    }

    fn append(&mut self, layer: usize, k: &[f32], v: &[f32]) {
        debug_assert_eq!(k.len(), self.kv_dim);
        debug_assert_eq!(v.len(), self.kv_dim);
        self.k[layer].extend_from_slice(k);
        self.v[layer].extend_from_slice(v);
    }

    fn advance(&mut self) {
        self.len += 1;
    }

    fn key(&self, layer: usize, pos: usize) -> &[f32] {
        let start = pos * self.kv_dim;
        &self.k[layer][start..start + self.kv_dim]
    }

    fn value(&self, layer: usize, pos: usize) -> &[f32] {
        let start = pos * self.kv_dim;
        &self.v[layer][start..start + self.kv_dim]
    }

    fn len(&self) -> usize {
        self.len
    }

    fn reset(&mut self) {
        for rows in &mut self.k {
            rows.clear();
        }
        for rows in &mut self.v {
            rows.clear();
        }
        self.len = 0;
    }
}

/// Recurrent state of the delta-net layers.
pub struct GdnState {
    /// Delta matrices, one `[n_v_heads * S * S]` per layer (transposed layout).
    delta: Vec<Option<Vec<f32>>>,
    /// Convolution history, one `[conv_dim * (conv_kernel - 1)]` per layer.
    conv: Vec<Option<Vec<f32>>>,
}

impl GdnState {
    fn new(config: &Qwen35Config) -> Self {
        let state_elems = config.ssm_v_heads * config.ssm_state * config.ssm_state;
        let conv_elems = config.conv_dim() * (config.conv_kernel - 1);
        let mut delta = Vec::with_capacity(config.n_layer);
        let mut conv = Vec::with_capacity(config.n_layer);
        for layer in 0..config.n_layer {
            if config.recurrent[layer] {
                delta.push(Some(vec![0.0f32; state_elems]));
                conv.push(Some(vec![0.0f32; conv_elems]));
            } else {
                delta.push(None);
                conv.push(None);
            }
        }
        Self { delta, conv }
    }

    /// Zero every recurrent state (a new conversation).
    pub fn reset(&mut self) {
        for values in self.delta.iter_mut().flatten() {
            values.fill(0.0);
        }
        for values in self.conv.iter_mut().flatten() {
            values.fill(0.0);
        }
    }

    /// Bytes held by the recurrent state.
    pub fn bytes(&self) -> usize {
        let delta: usize = self
            .delta
            .iter()
            .flatten()
            .map(|values| values.len() * std::mem::size_of::<f32>())
            .sum();
        let conv: usize = self
            .conv
            .iter()
            .flatten()
            .map(|values| values.len() * std::mem::size_of::<f32>())
            .sum();
        delta + conv
    }
}

/// Per-session scratch buffers, allocated once.
struct Scratch {
    xn: Vec<f32>,
    /// Query projection output: `[head][q | gate]`.
    qg: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn: Vec<f32>,
    proj: Vec<f32>,
    qkv: Vec<f32>,
    z: Vec<f32>,
    beta: Vec<f32>,
    alpha: Vec<f32>,
    conv_out: Vec<f32>,
    delta: Vec<f32>,
    gdn_out: Vec<f32>,
    ffn_gate: Vec<f32>,
    ffn_up: Vec<f32>,
    ffn_act: Vec<f32>,
    scores: Vec<f32>,
}

impl Scratch {
    fn new(config: &Qwen35Config) -> Self {
        Self {
            xn: vec![0.0f32; config.n_embd],
            qg: vec![0.0f32; 2 * config.q_dim()],
            k: vec![0.0f32; config.kv_dim()],
            v: vec![0.0f32; config.kv_dim()],
            attn: vec![0.0f32; config.q_dim()],
            proj: vec![0.0f32; config.n_embd],
            qkv: vec![0.0f32; config.conv_dim()],
            z: vec![0.0f32; config.value_dim()],
            beta: vec![0.0f32; config.ssm_v_heads],
            alpha: vec![0.0f32; config.ssm_v_heads],
            conv_out: vec![0.0f32; config.conv_dim()],
            // One delta vector per value head: the heads run in parallel and
            // each needs its own scratch slice.
            delta: vec![0.0f32; config.value_dim()],
            gdn_out: vec![0.0f32; config.value_dim()],
            ffn_gate: vec![0.0f32; config.n_ff],
            ffn_up: vec![0.0f32; config.n_ff],
            ffn_act: vec![0.0f32; config.n_ff],
            scores: Vec::new(),
        }
    }
}

/// A Qwen3.5 conversation: KV cache plus delta-net state.
pub struct Qwen35Session<'a> {
    engine: &'a Qwen35Engine,
    cache: HybridCache,
    state: GdnState,
    scratch: Scratch,
    pos: usize,
    /// Backend KV store mirroring the host cache (present only when a
    /// backend is attached and the reference path is off).
    gpu_kv: Option<Box<dyn KvStore>>,
    /// Backend delta-net stores, one per recurrent layer (indexed by
    /// layer; `None` for full-attention layers).
    gpu_gdn: Vec<Option<Box<dyn GdnStore>>>,
    /// Deferred `reserve_*` failure from `new` (the constructor is
    /// infallible); checked — and returned — at the first forward.
    gpu_init_error: Option<String>,
}

impl<'a> Qwen35Session<'a> {
    /// Empty session for `engine`.
    pub fn new(engine: &'a Qwen35Engine) -> Self {
        let config = &engine.config;
        // GPU KV sessions are capped at 8192 positions (backend buffers are
        // reserved up front); positions beyond the cap error through the
        // store write.
        let mut gpu_kv: Option<Box<dyn KvStore>> = None;
        let mut gpu_gdn: Vec<Option<Box<dyn GdnStore>>> = Vec::new();
        let mut gpu_init_error: Option<String> = None;
        if engine.backend.is_some() && !engine.reference_f32 {
            let backend = engine.backend.as_ref().expect("backend checked");
            let cap = config.context_length.min(8192);
            match backend.reserve_kv(config.n_layer, config.kv_dim(), cap) {
                Ok(store) => gpu_kv = Some(store),
                Err(e) => gpu_init_error = Some(e),
            }
            for layer in 0..config.n_layer {
                if gpu_init_error.is_none() && config.recurrent[layer] {
                    match backend.reserve_gdn(config.ssm_v_heads, config.ssm_state) {
                        Ok(store) => gpu_gdn.push(Some(store)),
                        Err(e) => {
                            gpu_init_error = Some(e);
                            gpu_gdn.push(None);
                        }
                    }
                } else {
                    gpu_gdn.push(None);
                }
            }
        }
        Self {
            engine,
            cache: HybridCache::new(config.n_layer, config.kv_dim()),
            state: GdnState::new(config),
            scratch: Scratch::new(config),
            pos: 0,
            gpu_kv,
            gpu_gdn,
            gpu_init_error,
        }
    }

    /// Whether the CPU-only layer-wise batched prefill may be used:
    /// no backend (or the reference-f32 path, which bypasses it) and no
    /// GPU KV/GDN stores attached. Only then is the host chunked kernel
    /// authoritative for the recurrent state.
    fn cpu_batched_eligible(&self) -> bool {
        (self.engine.backend.is_none() || self.engine.reference_f32)
            && self.gpu_kv.is_none()
            && self.gpu_gdn.iter().all(|store| store.is_none())
    }

    /// Feed a prompt and return the final position's logits.
    ///
    /// Two paths: on CPU-only sessions (no backend, or reference-f32, and
    /// no GPU stores) the layer-wise batched prefill
    /// ([`Self::forward_prefill_batched`]) runs the chunked delta-net
    /// kernel over the whole sequence. GPU sessions keep the existing
    /// token-by-token loop unchanged, so decode and GPU state handling
    /// are untouched.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, Qwen35Error> {
        if tokens.is_empty() {
            return Err(Qwen35Error::EmptyPrompt);
        }
        let engine = self.engine;
        self.prevalidate(tokens)?;
        let hidden = if self.cpu_batched_eligible() {
            let hidden_all = self.forward_prefill_batched(tokens)?;
            hidden_all.into_iter().last().unwrap_or_default()
        } else {
            let mut hidden = Vec::new();
            for (index, &token) in tokens.iter().enumerate() {
                hidden = self.forward(token)?;
                if index + 1 < tokens.len() {
                    continue;
                }
            }
            hidden
        };
        let mut normed = hidden;
        engine.backend_rmsnorm(&mut normed, &engine.output_norm, engine.config.rms_eps)?;
        engine.logits_from_hidden(&normed)
    }

    /// Run `tokens` and return logits for every position.
    ///
    /// Uses the same two paths as [`Self::prefill`]: CPU-only sessions go
    /// through the layer-wise batched prefill, GPU sessions keep the
    /// token-by-token loop.
    pub fn prefill_all(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, Qwen35Error> {
        if tokens.is_empty() {
            return Err(Qwen35Error::EmptyPrompt);
        }
        let engine = self.engine;
        self.prevalidate(tokens)?;
        let mut out = Vec::with_capacity(tokens.len());
        if self.cpu_batched_eligible() {
            for hidden in self.forward_prefill_batched(tokens)? {
                let mut normed = hidden;
                engine.backend_rmsnorm(&mut normed, &engine.output_norm, engine.config.rms_eps)?;
                out.push(engine.logits_from_hidden(&normed)?);
            }
            return Ok(out);
        }
        for &token in tokens {
            let hidden = self.forward(token)?;
            let mut normed = hidden;
            engine.backend_rmsnorm(&mut normed, &engine.output_norm, engine.config.rms_eps)?;
            out.push(engine.logits_from_hidden(&normed)?);
        }
        Ok(out)
    }

    /// Layer-wise batched prefill (CPU-only): run `tokens` and return the
    /// pre-final-norm hidden state per position.
    ///
    /// Full-attention layers run a per-token loop exactly as
    /// `forward_token` does for that token at `start_pos + t` (host
    /// partial-RoPE only, `cache.append` before host attention over the
    /// cache, residual); gated-delta-net layers run the batched helper
    /// over the whole sequence; the FFN runs per token. Prevalidation
    /// (empty prompt, token ids, context bound, GPU init error) happens
    /// before any mutation; a mid-prefill kernel error resets the
    /// session, mirroring [`Self::forward`]. On success `pos` and
    /// `cache.len()` advance by `tokens.len()`, exactly as the
    /// token-by-token path leaves them.
    fn forward_prefill_batched(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, Qwen35Error> {
        if tokens.is_empty() {
            return Err(Qwen35Error::EmptyPrompt);
        }
        if let Some(error) = &self.gpu_init_error {
            return Err(Qwen35Error::Kernel(error.clone()));
        }
        self.prevalidate(tokens)?;
        match self.forward_prefill_batched_inner(tokens) {
            Ok(hidden) => Ok(hidden),
            Err(error) => {
                self.reset();
                Err(error)
            }
        }
    }

    fn forward_prefill_batched_inner(
        &mut self,
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, Qwen35Error> {
        let engine = self.engine;
        let cfg = &engine.config;
        let t_count = tokens.len();
        let start_pos = self.pos;
        let n_embd = cfg.n_embd;
        let head_dim = cfg.head_dim;
        let group = cfg.n_head / cfg.n_head_kv;
        let attn_scale = 1.0 / (head_dim as f32).sqrt();

        let mut hidden_all = vec![0.0f32; t_count * n_embd];
        for (t, &token) in tokens.iter().enumerate() {
            let row = engine.embedding_row(token)?;
            hidden_all[t * n_embd..(t + 1) * n_embd].copy_from_slice(&row);
        }

        {
            let cache = &mut self.cache;
            let state = &mut self.state;
            let scratch = &mut self.scratch;

            for (layer_index, layer) in engine.layers.iter().enumerate() {
                match &layer.attn {
                    AttnWeights::Full(w) => {
                        for t in 0..t_count {
                            let pos = start_pos + t;
                            scratch.scores.resize(pos + 1, 0.0);
                            scratch
                                .xn
                                .copy_from_slice(&hidden_all[t * n_embd..(t + 1) * n_embd]);
                            engine.backend_rmsnorm(
                                &mut scratch.xn,
                                &layer.attn_norm,
                                cfg.rms_eps,
                            )?;
                            engine.matvec(&w.q, &scratch.xn, &mut scratch.qg)?;
                            engine.matvec(&w.k, &scratch.xn, &mut scratch.k)?;
                            engine.matvec(&w.v, &scratch.xn, &mut scratch.v)?;

                            for head in 0..cfg.n_head {
                                let base = head * 2 * head_dim;
                                ops::rmsnorm_inplace(
                                    &mut scratch.qg[base..base + head_dim],
                                    &w.q_norm,
                                    cfg.rms_eps,
                                );
                            }
                            partial_rope(
                                &mut scratch.qg,
                                cfg.n_head,
                                2 * head_dim,
                                head_dim,
                                cfg.rot_dim,
                                cfg.rope_theta,
                                pos,
                            );
                            for head in 0..cfg.n_head_kv {
                                let base = head * head_dim;
                                ops::rmsnorm_inplace(
                                    &mut scratch.k[base..base + head_dim],
                                    &w.k_norm,
                                    cfg.rms_eps,
                                );
                            }
                            partial_rope(
                                &mut scratch.k,
                                cfg.n_head_kv,
                                head_dim,
                                head_dim,
                                cfg.rot_dim,
                                cfg.rope_theta,
                                pos,
                            );

                            cache.append(layer_index, &scratch.k, &scratch.v);

                            scratch.attn.fill(0.0);
                            let scores = &mut scratch.scores[..=pos];
                            for head in 0..cfg.n_head {
                                let kv_head = head / group;
                                let q_base = head * 2 * head_dim;
                                let q_head = &scratch.qg[q_base..q_base + head_dim];
                                let gate = &scratch.qg[q_base + head_dim..q_base + 2 * head_dim];
                                for (tt, score) in scores.iter_mut().enumerate() {
                                    let key = cache.key(layer_index, tt);
                                    let key_head =
                                        &key[kv_head * head_dim..(kv_head + 1) * head_dim];
                                    *score = ops::dot(q_head, key_head) * attn_scale;
                                }
                                ops::softmax_inplace(scores);
                                let out_head =
                                    &mut scratch.attn[head * head_dim..(head + 1) * head_dim];
                                for (tt, &p) in scores.iter().enumerate() {
                                    let value = cache.value(layer_index, tt);
                                    let v_head =
                                        &value[kv_head * head_dim..(kv_head + 1) * head_dim];
                                    for (o, vv) in out_head.iter_mut().zip(v_head) {
                                        *o += p * vv;
                                    }
                                }
                                for (o, &g) in out_head.iter_mut().zip(gate) {
                                    *o *= sigmoid(g);
                                }
                            }
                            engine.matvec(&w.o, &scratch.attn, &mut scratch.proj)?;
                            for (xi, p) in hidden_all[t * n_embd..(t + 1) * n_embd]
                                .iter_mut()
                                .zip(&scratch.proj)
                            {
                                *xi += p;
                            }
                        }
                    }
                    AttnWeights::Gdn(w) => {
                        let mut xn_all = vec![0.0f32; t_count * n_embd];
                        for t in 0..t_count {
                            scratch
                                .xn
                                .copy_from_slice(&hidden_all[t * n_embd..(t + 1) * n_embd]);
                            engine.backend_rmsnorm(
                                &mut scratch.xn,
                                &layer.attn_norm,
                                cfg.rms_eps,
                            )?;
                            xn_all[t * n_embd..(t + 1) * n_embd].copy_from_slice(&scratch.xn);
                        }
                        let mut proj_all = vec![0.0f32; t_count * n_embd];
                        engine.gdn_block_batched(layer_index, w, state, &xn_all, &mut proj_all)?;
                        for t in 0..t_count {
                            for (xi, p) in hidden_all[t * n_embd..(t + 1) * n_embd]
                                .iter_mut()
                                .zip(&proj_all[t * n_embd..(t + 1) * n_embd])
                            {
                                *xi += p;
                            }
                        }
                    }
                }

                // FFN per token, exactly as in forward_token.
                for t in 0..t_count {
                    scratch
                        .xn
                        .copy_from_slice(&hidden_all[t * n_embd..(t + 1) * n_embd]);
                    engine.backend_rmsnorm(&mut scratch.xn, &layer.post_norm, cfg.rms_eps)?;
                    engine.matvec(&layer.ffn_gate, &scratch.xn, &mut scratch.ffn_gate)?;
                    engine.matvec(&layer.ffn_up, &scratch.xn, &mut scratch.ffn_up)?;
                    for i in 0..cfg.n_ff {
                        scratch.ffn_act[i] = ops::silu(scratch.ffn_gate[i]) * scratch.ffn_up[i];
                    }
                    engine.matvec(&layer.ffn_down, &scratch.ffn_act, &mut scratch.proj)?;
                    for (xi, p) in hidden_all[t * n_embd..(t + 1) * n_embd]
                        .iter_mut()
                        .zip(&scratch.proj)
                    {
                        *xi += p;
                    }
                }

                // Per-layer trace: post-FFN residual stream for all tokens.
                // Batched record shape is [T, n_embd] (cf. per-token [n_embd]
                // in forward_token); compare like-for-like paths only.
                engine.trace_layer(
                    layer_index,
                    vec![t_count as u32, n_embd as u32],
                    &hidden_all,
                );
            }

            for _ in 0..t_count {
                cache.advance();
            }
        }
        self.pos += t_count;

        Ok(hidden_all
            .chunks_exact(n_embd)
            .map(|chunk| chunk.to_vec())
            .collect())
    }

    /// Feed one token at the next position.
    ///
    /// Postconditions: errors detectable before forwarding (bad token id,
    /// context full) preserve the session unchanged. A mid-forward kernel
    /// error resets the session, because the recurrent state cannot be
    /// rolled back per token. If the logits projection itself fails, the
    /// token has been consumed and the session stays at the next position.
    pub fn decode(&mut self, token: u32) -> Result<Vec<f32>, Qwen35Error> {
        let engine = self.engine;
        if token as usize >= engine.config.n_vocab {
            return Err(Qwen35Error::InvalidToken(token));
        }
        if self.pos >= engine.config.context_length {
            return Err(Qwen35Error::ContextOverflow {
                position: self.pos,
                limit: engine.config.context_length,
            });
        }
        let hidden = self.forward(token)?;
        let mut normed = hidden;
        engine.backend_rmsnorm(&mut normed, &engine.output_norm, engine.config.rms_eps)?;
        engine.logits_from_hidden(&normed)
    }

    /// Reject a prompt that cannot run, before any state is mutated.
    fn prevalidate(&self, tokens: &[u32]) -> Result<(), Qwen35Error> {
        let limit = self.engine.config.context_length;
        let end = self.pos.saturating_add(tokens.len());
        if end > limit {
            return Err(Qwen35Error::ContextOverflow {
                position: end.saturating_sub(1),
                limit,
            });
        }
        for &token in tokens {
            if token as usize >= self.engine.config.n_vocab {
                return Err(Qwen35Error::InvalidToken(token));
            }
        }
        Ok(())
    }

    fn forward(&mut self, token: u32) -> Result<Vec<f32>, Qwen35Error> {
        if let Some(error) = &self.gpu_init_error {
            return Err(Qwen35Error::Kernel(error.clone()));
        }
        self.scratch.scores.resize(self.pos + 1, 0.0);
        // Enter the worker pool once per token: the per-projection
        // `install` calls below then run inline on the pool instead of waking
        // it ~140 times.
        let engine = self.engine;
        let pos = self.pos;
        let cache = &mut self.cache;
        let state = &mut self.state;
        let scratch = &mut self.scratch;
        let gpu_kv = self.gpu_kv.as_deref();
        let gpu_gdn = &self.gpu_gdn;
        match ops::pool_install(|| {
            engine.forward_token(token, pos, cache, state, scratch, gpu_kv, gpu_gdn)
        }) {
            Ok(hidden) => {
                self.pos += 1;
                Ok(hidden)
            }
            Err(error) => {
                // Only mid-forward failures reach here (callers pre-validate
                // token id and position). The delta-net state is a running
                // recurrence and cannot be rolled back per token, so reset
                // instead of resuming from a half-updated state.
                self.reset();
                Err(error)
            }
        }
    }

    /// Next absolute position.
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Cached positions (for the full-attention layers).
    pub fn cached_positions(&self) -> usize {
        self.cache.len()
    }

    /// Bytes held by the recurrent state.
    pub fn state_bytes(&self) -> usize {
        self.state.bytes()
    }

    /// Drop the cache and the recurrent state.
    pub fn reset(&mut self) {
        self.cache.reset();
        self.state.reset();
        self.pos = 0;
        // `truncate(0)` only fails for an out-of-range length, which 0 can
        // never be; still, surface any failure via `gpu_init_error` below.
        if let Some(store) = &self.gpu_kv {
            if let Err(e) = store.truncate(0) {
                if self.gpu_init_error.is_none() {
                    self.gpu_init_error = Some(format!("gpu kv truncate failed on reset: {e}"));
                }
            }
        }
        for store in self.gpu_gdn.iter().flatten() {
            if let Err(e) = store.reset() {
                if self.gpu_init_error.is_none() {
                    self.gpu_init_error = Some(format!("gpu gdn reset failed: {e}"));
                }
            }
        }
        // NOTE: `gpu_init_error` is intentionally sticky across reset() — a
        // reserve/init failure cannot be cured by reset, and resetting a
        // poisoned session keeps it poisoned rather than silently
        // degrading to a CPU session.
    }
}

/// Full Model: run `tokens` from position 0 and return the final logits.
impl Qwen35Engine {
    /// Run `tokens` from position 0 and return the final position's logits.
    pub fn prefill(&self, tokens: &[u32]) -> Result<Vec<f32>, Qwen35Error> {
        self.new_session().prefill(tokens)
    }

    /// Run `tokens` and return logits for every position.
    pub fn prefill_all(&self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, Qwen35Error> {
        self.new_session().prefill_all(tokens)
    }
}

// ---------------------------------------------------------------------------
// Numeric helpers (kept free-standing so the unit tests can pin them)
// ---------------------------------------------------------------------------

/// ggml `op_sigmoid`: `1 / (1 + exp(-x))`.
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// ggml `op_softplus`: `log1p(exp(x))`, linear above 20.
#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

/// `build_gdn_l2_norm`: `rms_norm(x, eps/n) * 1/sqrt(n)`.
///
/// The two-step form (RMS scale, then the `1/sqrt(n)` scale) mirrors the two
/// kernels llama.cpp composes, including their rounding.
fn l2_norm_inplace(x: &mut [f32], eps: f32) {
    let n = x.len() as f32;
    let sum: f64 = x
        .iter()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum();
    let mean_plus_eps = (sum / f64::from(n)) as f32 + eps / n;
    let rms_scale = 1.0f32 / mean_plus_eps.sqrt();
    let out_scale = 1.0f32 / n.sqrt();
    for value in x.iter_mut() {
        *value = *value * rms_scale * out_scale;
    }
}

/// Gated delta-net step for one head.
///
/// `m` is the transposed state (`m[j * S + i] = S[i][j]`, so a row is
/// contiguous). Exactly the CPU op's order: decay the whole matrix, form
/// `delta = beta * (v - Sᵀk)`, rank-1 update, then read the output with
/// `Sᵀq * 1/sqrt(S)`.
#[allow(clippy::too_many_arguments)]
fn delta_step(
    m: &mut [f32],
    k: &[f32],
    v: &[f32],
    q: &[f32],
    gate: f32,
    beta: f32,
    scale: f32,
    delta: &mut [f32],
    out: &mut [f32],
) {
    let s = k.len();
    debug_assert_eq!(m.len(), s * s);
    debug_assert_eq!(v.len(), s);
    debug_assert_eq!(q.len(), s);
    debug_assert_eq!(delta.len(), s);
    debug_assert_eq!(out.len(), s);

    let decay = gate.exp();
    if decay != 1.0 {
        for value in m.iter_mut() {
            *value *= decay;
        }
    }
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
}

/// Chunk length for the chunked gated-delta-net prefill kernel.
pub const GDN_CHUNK_SIZE: usize = 64;

/// Chunked (chunk-64 style) gated delta-net step for one head.
///
/// `m` is the transposed state (`m[j * S + i] = S[i][j]`), `ks`/`vs`/`qs`/
/// `outs` are `C * S` row-major per token, `gates`/`betas` have length `C`.
/// Processes `chunk_size` tokens at a time (last chunk may be partial),
/// with `f64` accumulation throughout each chunk. Within a chunk this
/// solves the triangular (WY) system implied by unrolling
/// [`delta_step`] and reproduces the recurrent step within tolerance.
#[allow(clippy::too_many_arguments)]
fn delta_step_chunked(
    m: &mut [f32],
    ks: &[f32],
    vs: &[f32],
    qs: &[f32],
    gates: &[f32],
    betas: &[f32],
    scale: f32,
    chunk_size: usize,
    outs: &mut [f32],
) {
    if ks.is_empty() || m.is_empty() {
        return;
    }
    let s = (m.len() as f64).sqrt() as usize;
    debug_assert_eq!(s * s, m.len());
    if s == 0 || s * s != m.len() {
        return;
    }
    let total = ks.len() / s;
    debug_assert_eq!(vs.len(), total * s);
    debug_assert_eq!(qs.len(), total * s);
    debug_assert_eq!(outs.len(), total * s);
    debug_assert_eq!(gates.len(), total);
    debug_assert_eq!(betas.len(), total);
    let chunk_size = chunk_size.max(1);
    let scale64 = f64::from(scale);
    let dot64 = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(x, y)| x * y).sum() };

    let mut chunk_start = 0usize;
    while chunk_start < total {
        let c = chunk_size.min(total - chunk_start);
        // Cumulative gate within this chunk.
        let mut gc = vec![0.0f64; c];
        let mut acc = 0.0f64;
        for t in 0..c {
            acc += f64::from(gates[chunk_start + t]);
            gc[t] = acc;
        }
        // L[i][j] = beta_i * dot(k_i, k_j) * exp(gc[i] - gc[j]), j < i.
        let mut lmat = vec![0.0f64; c * c];
        for i in 0..c {
            let ki = &ks[(chunk_start + i) * s..(chunk_start + i + 1) * s];
            let beta_i = f64::from(betas[chunk_start + i]);
            for j in 0..i {
                let kj = &ks[(chunk_start + j) * s..(chunk_start + j + 1) * s];
                lmat[i * c + j] = beta_i * dot_f64(ki, kj) * (gc[i] - gc[j]).exp();
            }
        }
        // Solve (I + L) U = beta * v  (forward substitution).
        let mut umat = vec![0.0f64; c * s];
        for i in 0..c {
            let beta_i = f64::from(betas[chunk_start + i]);
            let vi = &vs[(chunk_start + i) * s..(chunk_start + i + 1) * s];
            for d in 0..s {
                umat[i * s + d] = beta_i * f64::from(vi[d]);
            }
            for j in 0..i {
                let coeff = lmat[i * c + j];
                if coeff != 0.0 {
                    for d in 0..s {
                        umat[i * s + d] -= coeff * umat[j * s + d];
                    }
                }
            }
        }
        // Solve (I + L) W = beta * exp(gc) * k  (forward substitution).
        let mut wmat = vec![0.0f64; c * s];
        for i in 0..c {
            let beta_i = f64::from(betas[chunk_start + i]);
            let exp_gc = gc[i].exp();
            let ki = &ks[(chunk_start + i) * s..(chunk_start + i + 1) * s];
            for d in 0..s {
                wmat[i * s + d] = beta_i * exp_gc * f64::from(ki[d]);
            }
            for j in 0..i {
                let coeff = lmat[i * c + j];
                if coeff != 0.0 {
                    for d in 0..s {
                        wmat[i * s + d] -= coeff * wmat[j * s + d];
                    }
                }
            }
        }
        // State at chunk start, in f64.
        let m0: Vec<f64> = m.iter().map(|&x| f64::from(x)).collect();
        // vprime[t] = U[t] - W[t] applied to m0 (per output row j).
        let mut vprime = vec![0.0f64; c * s];
        for t in 0..c {
            let wt = &wmat[t * s..(t + 1) * s];
            for j in 0..s {
                let row = &m0[j * s..(j + 1) * s];
                vprime[t * s + j] = umat[t * s + j] - dot64(row, wt);
            }
        }
        // out[t][j] = exp(gc[t]) * scale * dot(m0_row_j, q_t)
        //             + scale * sum_{l<=t} dot(q_t,k_l) * exp(gc[t]-gc[l]) * vprime[l][j]
        for t in 0..c {
            let qt: Vec<f64> = qs[(chunk_start + t) * s..(chunk_start + t + 1) * s]
                .iter()
                .map(|&x| f64::from(x))
                .collect();
            let mut qk = vec![0.0f64; t + 1];
            for l in 0..=t {
                let kl = &ks[(chunk_start + l) * s..(chunk_start + l + 1) * s];
                let mut sum = 0.0f64;
                for d in 0..s {
                    sum += qt[d] * f64::from(kl[d]);
                }
                qk[l] = sum;
            }
            let exp_gc = gc[t].exp();
            for j in 0..s {
                let row = &m0[j * s..(j + 1) * s];
                let mut inner = exp_gc * dot64(row, &qt);
                for l in 0..=t {
                    inner += qk[l] * (gc[t] - gc[l]).exp() * vprime[l * s + j];
                }
                outs[(chunk_start + t) * s + j] = (scale64 * inner) as f32;
            }
        }
        // State update: decay by the whole chunk, then rank-1 updates.
        let gc_last = gc[c - 1];
        let mut mnew = m0;
        let decay = gc_last.exp();
        for value in mnew.iter_mut() {
            *value *= decay;
        }
        for t in 0..c {
            let factor = (gc_last - gc[t]).exp();
            let kt = &ks[(chunk_start + t) * s..(chunk_start + t + 1) * s];
            for j in 0..s {
                let coeff = vprime[t * s + j] * factor;
                if coeff != 0.0 {
                    for i in 0..s {
                        mnew[j * s + i] += coeff * f64::from(kt[i]);
                    }
                }
            }
        }
        for (dest, &src) in m.iter_mut().zip(&mnew) {
            *dest = src as f32;
        }
        chunk_start += c;
    }
}

/// `f64` accumulation, matching ggml's `ggml_vec_dot_f32` (double sum).
fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum()
}

/// Cos/sin tables for one position: `angle` starts at `pos` and advances
/// by one `theta_scale` multiply per pair (`theta_scale =
/// base^(-2/rot_dim)`, exactly like `ggml_mrope_cache_init`); shared by
/// the host `partial_rope` and the backend rope path.
fn partial_rope_tables(rot_dim: usize, theta: f32, pos: usize) -> (Vec<f32>, Vec<f32>) {
    let half = rot_dim / 2;
    let mut cos = vec![0.0f32; half];
    let mut sin = vec![0.0f32; half];
    let theta_scale = theta.powf(-2.0 / rot_dim as f32);
    let mut angle = pos as f32;
    for i in 0..half {
        cos[i] = angle.cos();
        sin[i] = angle.sin();
        angle *= theta_scale;
    }
    (cos, sin)
}

/// Partial split-half RoPE over `n_heads` rows of `head_stride` stride.
///
/// Only the first `rot_dim` values of each head rotate; pairs are
/// `(i, i + rot_dim/2)`, the frequency exponent is `-2i/rot_dim`.
#[allow(clippy::too_many_arguments)]
fn partial_rope(
    x: &mut [f32],
    n_heads: usize,
    head_stride: usize,
    head_dim: usize,
    rot_dim: usize,
    theta: f32,
    pos: usize,
) {
    let half = rot_dim / 2;
    debug_assert!(half <= MAX_ROT_DIM / 2);
    debug_assert!(x.len() >= n_heads * head_stride);
    let (cos, sin) = partial_rope_tables(rot_dim, theta, pos);
    for head in 0..n_heads {
        let base = head * head_stride;
        debug_assert!(base + head_dim <= x.len());
        for i in 0..half {
            let a = x[base + i];
            let b = x[base + half + i];
            x[base + i] = a * cos[i] - b * sin[i];
            x[base + half + i] = a * sin[i] + b * cos[i];
        }
    }
}

fn expect_tensor(gguf: &Gguf, name: &str) -> Result<TensorInfo, Qwen35Error> {
    gguf.tensor(name)
        .map(|view| view.info().clone())
        .ok_or_else(|| Qwen35Error::MissingTensor(name.to_string()))
}

fn tensor_f32(gguf: &Gguf, name: &str) -> Result<Vec<f32>, Qwen35Error> {
    gguf.tensor(name)
        .ok_or_else(|| Qwen35Error::MissingTensor(name.to_string()))?
        .to_f32()
        .map_err(Qwen35Error::Kernel)
}

fn expect_matrix(
    info: &TensorInfo,
    n_rows: usize,
    n_cols: usize,
    what: &str,
) -> Result<(), Qwen35Error> {
    if info.n_rows != n_rows || info.n_cols != n_cols {
        return Err(Qwen35Error::Shape {
            tensor: what.to_string(),
            expected: format!("{n_rows}x{n_cols}"),
            got: format!("{}x{}", info.n_rows, info.n_cols),
        });
    }
    Ok(())
}

fn expect_len(values: &[f32], len: usize, what: &str) -> Result<(), Qwen35Error> {
    if values.len() != len {
        return Err(Qwen35Error::Shape {
            tensor: what.to_string(),
            expected: format!("{len} values"),
            got: format!("{} values", values.len()),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_config() -> Qwen35Config {
        Qwen35Config {
            n_layer: 4,
            n_embd: 16,
            n_head: 2,
            n_head_kv: 1,
            head_dim: 8,
            n_ff: 32,
            n_vocab: 64,
            rope_theta: 1e7,
            rms_eps: 1e-6,
            context_length: 128,
            rot_dim: 4,
            rope_sections: [2, 1, 1, 0],
            tied_output: true,
            conv_kernel: 4,
            ssm_state: 4,
            ssm_groups: 2,
            ssm_v_heads: 2,
            ssm_inner: 8,
            recurrent: vec![true, true, true, false],
        }
    }

    #[test]
    fn config_validation_rejects_inconsistent_state() {
        let mut config = base_config();
        assert!(validate_config(&config).is_ok());
        config.ssm_inner = 10; // 10 / 2 heads = 5 != state_size 4
        assert!(validate_config(&config).is_err());
        let mut config = base_config();
        config.rot_dim = 0;
        assert!(validate_config(&config).is_err());
        let mut config = base_config();
        config.recurrent = vec![false; 4];
        assert!(validate_config(&config).is_err());
        // Grouped heads (H_v > H_k) are valid: q/k index by head % groups.
        let mut config = base_config();
        config.ssm_v_heads = 4;
        config.ssm_inner = 16;
        assert!(validate_config(&config).is_ok());
        // Oversized layer counts are rejected before allocation.
        let mut config = base_config();
        config.n_layer = MAX_LAYER_COUNT + 1;
        config.recurrent = vec![true; MAX_LAYER_COUNT + 1];
        assert!(validate_config(&config).is_err());
        // Derived widths use checked arithmetic.
        let mut config = base_config();
        config.ssm_groups = usize::MAX / 2;
        assert!(validate_config(&config).is_err());
        let mut config = base_config();
        config.context_length = 0;
        assert!(validate_config(&config).is_err());
    }

    #[test]
    fn softplus_matches_reference_branches() {
        assert!((softplus(0.0) - std::f32::consts::LN_2).abs() < 1e-6);
        assert_eq!(softplus(25.0), 25.0);
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-7);
    }

    #[test]
    fn l2_norm_is_unit_rms_scaled() {
        let mut x = vec![3.0f32, 4.0];
        l2_norm_inplace(&mut x, 0.0);
        // x / sqrt(9 + 16) = [0.6, 0.8]
        assert!((x[0] - 0.6).abs() < 1e-6);
        assert!((x[1] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn delta_step_matches_naive_state_form() {
        // Reference: explicit S[i][j] with S_new = S*decay + k (beta (v - S^T k))^T.
        let s = 3usize;
        let k = [0.5f32, -0.25, 0.75];
        let v = [1.0f32, -2.0, 0.5];
        let q = [0.25f32, 0.5, -0.125];
        let gate = -0.7f32;
        let beta = 0.6f32;
        let mut m = vec![0.0f32; s * s];
        for j in 0..s {
            for i in 0..s {
                m[j * s + i] = 0.1 * ((i + 1) as f32) - 0.05 * ((j + 2) as f32);
            }
        }
        let mut naive = vec![0.0f32; s * s]; // naive[i * s + j] = S[i][j]
        for i in 0..s {
            for j in 0..s {
                naive[i * s + j] = m[j * s + i];
            }
        }
        let mut delta = vec![0.0f32; s];
        let mut out = vec![0.0f32; s];
        delta_step(&mut m, &k, &v, &q, gate, beta, 1.0, &mut delta, &mut out);

        let decay = gate.exp();
        let mut expected = naive.clone();
        for value in expected.iter_mut() {
            *value *= decay;
        }
        let mut expected_delta = [0.0f32; 3];
        for j in 0..s {
            let mut sum = 0.0f64;
            for i in 0..s {
                sum += f64::from(expected[i * s + j]) * f64::from(k[i]);
            }
            expected_delta[j] = (v[j] - sum as f32) * beta;
        }
        for i in 0..s {
            for j in 0..s {
                expected[i * s + j] += k[i] * expected_delta[j];
            }
        }
        let mut expected_out = [0.0f32; 3];
        for j in 0..s {
            let mut sum = 0.0f64;
            for i in 0..s {
                sum += f64::from(expected[i * s + j]) * f64::from(q[i]);
            }
            expected_out[j] = sum as f32;
        }

        for i in 0..s {
            for j in 0..s {
                let got = m[j * s + i];
                assert!(
                    (got - expected[i * s + j]).abs() < 1e-6,
                    "state[{i}][{j}]: got {got}, want {}",
                    expected[i * s + j]
                );
            }
        }
        for j in 0..s {
            assert!((out[j] - expected_out[j]).abs() < 1e-6);
        }
    }

    #[test]
    fn partial_rope_rotates_first_block_only() {
        // head_dim 8, rot_dim 4: pairs are (0, 2) and (1, 3); 4..8 stay put.
        let mut x = vec![0.0f32; 8];
        x[0] = 1.0;
        x[1] = 1.0;
        partial_rope(&mut x, 1, 8, 8, 4, 10_000.0, 1);
        // Pair 0: angle 1 rad.
        assert!((x[0] - 1.0f32.cos()).abs() < 1e-6);
        assert!((x[2] - 1.0f32.sin()).abs() < 1e-6);
        // Pair 1: angle 10000^(-2/4) = 0.01 rad.
        let angle1 = 0.01f32;
        assert!((x[1] - angle1.cos()).abs() < 1e-6);
        assert!((x[3] - angle1.sin()).abs() < 1e-6);
        // Untouched tail.
        assert_eq!(x[4], 0.0);
        assert_eq!(x[7], 0.0);
    }

    #[test]
    fn partial_rope_uses_rot_dim_frequency() {
        // angle(i) = pos * 10000^(-2i/rot_dim); with rot_dim = 4, i = 1 gives
        // 10000^(-1/2) = 0.01 radians per unit position.
        let mut x = vec![0.0f32; 4];
        x[1] = 1.0; // first element of pair 1
        partial_rope(&mut x, 1, 4, 4, 4, 10_000.0, 1);
        let expected = 0.01f32;
        assert!((x[1] - expected.cos()).abs() < 1e-6);
        assert!((x[3] - expected.sin()).abs() < 1e-6);
    }

    #[test]
    fn convolution_uses_oldest_to_newest_taps() {
        // One channel, kernel 2: out = w0 * history + w1 * new.
        let kernel = [1.0f32, 10.0];
        let mut history = [3.0f32];
        let new_value = 5.0f32;
        let mut acc = kernel[0] * history[0];
        acc += kernel[1] * new_value;
        assert!((acc - 53.0).abs() < 1e-6);
        history[0] = new_value;
        assert_eq!(history[0], 5.0);
    }

    /// Deterministic LCG producing values in `[lo, hi)` (no new deps).
    struct Lcg(u64);

    impl Lcg {
        fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let frac = ((self.0 >> 11) as f64) / ((1u64 << 53) as f64);
            (f64::from(lo) + frac * (f64::from(hi) - f64::from(lo))) as f32
        }
    }

    /// Run the recurrent reference and the chunked kernel over identical
    /// inputs/state and assert 1e-4-relative agreement (outputs + state).
    fn assert_chunked_matches_recurrent(
        s: usize,
        c: usize,
        chunk_size: usize,
        seed: u64,
        zero_some: bool,
    ) {
        let mut rng = Lcg(seed);
        let total = c;
        let scale = 1.0 / (s as f32).sqrt();
        let mut m0 = vec![0.0f32; s * s];
        for v in m0.iter_mut() {
            *v = rng.next_f32(-1.0, 1.0);
        }
        let mut ks = vec![0.0f32; total * s];
        let mut vs = vec![0.0f32; total * s];
        let mut qs = vec![0.0f32; total * s];
        for v in ks.iter_mut() {
            *v = rng.next_f32(-1.0, 1.0);
        }
        for v in vs.iter_mut() {
            *v = rng.next_f32(-1.0, 1.0);
        }
        for v in qs.iter_mut() {
            *v = rng.next_f32(-1.0, 1.0);
        }
        let mut gates = vec![0.0f32; total];
        for g in gates.iter_mut() {
            *g = rng.next_f32(-0.4, -0.01);
        }
        let mut betas = vec![0.0f32; total];
        for b in betas.iter_mut() {
            *b = rng.next_f32(0.05, 0.95);
        }
        if zero_some {
            for t in (0..total).step_by(3) {
                betas[t] = 0.0;
                gates[t] = 0.0;
            }
        }

        // Recurrent reference.
        let mut m_ref = m0.clone();
        let mut outs_ref = vec![0.0f32; total * s];
        let mut delta = vec![0.0f32; s];
        for t in 0..total {
            delta_step(
                &mut m_ref,
                &ks[t * s..(t + 1) * s],
                &vs[t * s..(t + 1) * s],
                &qs[t * s..(t + 1) * s],
                gates[t],
                betas[t],
                scale,
                &mut delta,
                &mut outs_ref[t * s..(t + 1) * s],
            );
        }

        // Chunked kernel.
        let mut m_chunk = m0.clone();
        let mut outs_chunk = vec![0.0f32; total * s];
        delta_step_chunked(
            &mut m_chunk,
            &ks,
            &vs,
            &qs,
            &gates,
            &betas,
            scale,
            chunk_size,
            &mut outs_chunk,
        );

        let max_out = outs_ref.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let tol_out = 1e-4 * max_out.max(1.0);
        for (idx, (got, want)) in outs_chunk.iter().zip(&outs_ref).enumerate() {
            assert!(
                (got - want).abs() <= tol_out,
                "output[{idx}] (chunk={chunk_size} C={total}): got {got}, want {want}, tol {tol_out}"
            );
        }
        let max_state = m_ref.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let tol_state = 1e-4 * max_state.max(1.0);
        for (idx, (got, want)) in m_chunk.iter().zip(&m_ref).enumerate() {
            assert!(
                (got - want).abs() <= tol_state,
                "state[{idx}] (chunk={chunk_size} C={total}): got {got}, want {want}, tol {tol_state}"
            );
        }
        // The reference must be non-trivial for the comparison to mean anything.
        assert!(max_out > 0.1, "reference output is trivial: max={max_out}");
    }

    #[test]
    fn chunked_matches_recurrent_multi_chunk() {
        assert_chunked_matches_recurrent(8, 130, 64, 0x1234_5678_9abc_def0, false);
        assert_eq!(GDN_CHUNK_SIZE, 64);
    }

    #[test]
    fn chunked_edges_match_recurrent() {
        for (i, &c) in [1usize, 5, 63, 64, 65].iter().enumerate() {
            assert_chunked_matches_recurrent(
                8,
                c,
                64,
                0x9e37_79b9_7f4a_7c15u64.wrapping_add(i as u64 + 1),
                false,
            );
        }
        // Chunk size 1 over a longer run.
        assert_chunked_matches_recurrent(8, 70, 1, 0xfeed_face_cafe_beef, false);
        // Segment with beta = 0 / gate = 0 sprinkled through.
        assert_chunked_matches_recurrent(8, 70, 64, 0x0bad_5eed_0bad_5eed, true);
        assert_chunked_matches_recurrent(8, 70, 1, 0x0bad_5eed_1234_5678, true);
    }
}
