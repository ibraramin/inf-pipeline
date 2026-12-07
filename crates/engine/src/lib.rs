//! `inf-engine` — a from-scratch LLM inference engine.
//!
//! Successor to [`tiny-infer`](https://github.com/ibraramin/tiny-infer)
//! (MIT, Copyright (c) 2026 Ibrar Amin); derived code retains that notice, see
//! `THIRD-PARTY.md`. The Phase 0 audit of the ancestor is at
//! <https://github.com/ibraramin/tiny-infer/pull/2>.
//!
//! ## Phase 1 modules (landing next)
//!
//! - `gguf` — mmap GGUF reader with the current `ggml_type` table (F32/F16/BF16,
//!   Q4_0/Q4_1/Q5_0/Q5_1/Q8_0, Q2_K…Q6_K) and per-type block sizes.
//! - `tokenizer` — byte-level BPE built from the pinned `tokenizer.json`, with
//!   the `qwen2`/`qwen35` pre-tokenizer regex, special tokens and native chat
//!   templates (thinking mode included).
//! - `quant` — packed block formats and the scalar reference oracles.
//! - `kernels` — fused dequant×matmul: AVX2/AVX-512/NEON with runtime dispatch;
//!   the wgpu compute backend lives behind the same trait.
//! - `kv` — GQA-aware cache, f16/Q8 storage, bounded growth.
//! - `arch` — `qwen3` (dense, QK-norm, GQA) and `qwen3_5` (Gated DeltaNet +
//!   gated full attention, partial RoPE, optional MTP head).
//! - `runtime` — prefill/decode loop, sampling, streaming, cancellation.

/// Crate version, derived from `Cargo.toml`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Short capability summary for `inf --version` and diagnostics.
pub const CAPABILITIES: &[&str] = &["phase0-scaffold"];
