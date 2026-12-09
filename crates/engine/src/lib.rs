//! `inf-engine` — a from-scratch LLM inference engine.
//!
//! Successor to [`tiny-infer`](https://github.com/ibraramin/tiny-infer)
//! (MIT, Copyright (c) 2026 Ibrar Amin); derived code retains that notice, see
//! `THIRD-PARTY.md`. The Phase 0 audit of the ancestor is at
//! <https://github.com/ibraramin/tiny-infer/pull/2>.
//!
//! Phase 1 modules:
//!
//! - [`gguf`] — mmap GGUF v3 reader with the current `ggml_type` table
//!   (ids 0–43 at the pinned llama.cpp commit), validated tensor extents and
//!   per-type block sizes.
//! - [`quant`] — block layouts, scalar dequantization/dot oracles, activation
//!   quantization (Q8_0/Q8_K).
//! - [`simd`] — fused AVX2+FMA quantized dot kernels with a scalar fallback.
//! - [`ops`] — reference kernels (RMSNorm, RoPE, softmax, matvec) plus the
//!   dequantize-to-f32 benchmark baseline.
//! - [`tokenizer`] — `tokenizer.json` adapter with special tokens.
//! - [`chat`] — native Qwen3 ChatML rendering with `enable_thinking`.
//! - [`arch::qwen3`] — dense Qwen3 runtime (QK-norm, GQA, RoPE, SwiGLU).
//! - [`sampling`] — temperature/top-k/top-p sampler with a seeded RNG.
//! - [`parity`] — logit comparison and report primitives.
//!
//! `unsafe` is limited to [`simd`] (hand-written `std::arch` kernels) and the
//! read-only mmap in [`gguf`]; every other module is safe Rust.
#![warn(unsafe_code)]

pub mod arch;
pub mod backend;
pub mod bench_support;
pub mod chat;
pub mod gguf;
pub mod kv_cache;
pub mod model;
pub mod ops;
pub mod parity;
pub mod quant;
pub mod sampling;
pub mod simd;
pub mod tokenizer;

pub use arch::qwen3::{
    embed_query_text, l2_normalize, rerank_prompt, truncate_embedding, yes_no_score, Qwen3Config,
    Qwen3Engine, RerankIds, RERANK_DEFAULT_INSTRUCTION,
};
pub use arch::qwen35::{Qwen35Config, Qwen35Engine, Qwen35Error, Qwen35Session};
pub use backend::{Backend, BackendInfo, CpuBackend, WgpuBackend};
pub use gguf::{DType, Gguf, GgufError, GgufMeta, MetaValue, TensorInfo, TensorView};
pub use model::{Model, ModelSession};
pub use tokenizer::TokenizerAdapter;

/// Crate version, derived from `Cargo.toml`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Short capability summary for `inf --version` and diagnostics.
/// This is the compiled-in feature list, not probed hardware: `"wgpu"`
/// means the GPU backend code is built in, not that an adapter exists.
pub const CAPABILITIES: &[&str] = &[
    "gguf",
    "qwen3-cpu",
    "qwen35-cpu",
    "tokenizer",
    "parity",
    "wgpu",
];
