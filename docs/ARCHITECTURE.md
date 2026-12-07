# Architecture

Status: v0.1 (Phase 0) · 2026-12-08 · supersedes nothing

## System

```mermaid
flowchart LR
    UI["React + Tauri 2 UI<br/>chat · documents · inspector · settings"]
    APP["App core (Rust)<br/>commands · config · sessions"]
    ENG["inf-engine<br/>GGUF · tokenizer · kernels · KV · archs"]
    RAG["inf-rag<br/>ingest · index · retrieve · cite · eval"]
    DB[("SQLite<br/>metadata · FTS5 · vectors")]
    SRV["inf-server<br/>OpenAI-compatible API (optional)"]
    CPU["CPU SIMD<br/>AVX2 / AVX-512 / NEON"]
    GPU["wgpu 31<br/>Vulkan / DX12"]

    UI <-->|"IPC: commands + channels"| APP
    APP --> ENG
    APP --> RAG
    RAG <--> DB
    ENG --> CPU
    ENG --> GPU
    SRV --> ENG
    SRV --> RAG
```

The desktop app embeds the engine in-process (no sidecar). `inf-server` exposes
the same runtime over HTTP for headless use, automation and OpenAI-client
compatibility. `inf-cli` owns model fetching, benchmarks and evaluation.

## Crates

| Crate | Responsibility | Dependencies (planned) |
|---|---|---|
| `inf-engine` | GGUF, tokenizer adapter, quant formats, kernels, KV cache, architectures, sampling, streaming | `memmap2`, `half`, `bytemuck`, `wgpu`, `tokenizers` |
| `inf-rag` | ingestion, chunking, contextualization, index, retrieval, rerank, citations, eval | `rusqlite`, `sqlite-vec`, `pdf-extract`, `docx-rs`, `html2text`, `serde` |
| `inf-server` | OpenAI-compatible HTTP/SSE API | `axum`, `tokio`, `serde_json` |
| `inf-cli` | `models`, `run`, `serve`, `bench`, `eval` | `clap` |
| `app/` | Tauri 2 shell + React UI | Tauri plugins (`store`, `dialog`, `opener`), React, Vite, Tailwind, shadcn/ui |

The engine core stays product-agnostic: no HTTP, no UI, no database.

## Engine pipeline

```text
GGUF (mmap) ─► tensor registry ─► arch runtime ─► sampler ─► token stream
                    │                  │
                    │                  ├─ KV cache (GQA-aware, f16/Q8)
                    │                  └─ GDN state (fp32) + conv state
                    └─ per-tensor dtype: F32/F16/BF16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q2_K…Q6_K
```

- **Load:** mmap the file; validate header, offsets, alignment, per-tensor sizes
  and non-overlap against the *current* `ggml_type` table. Unsupported dtypes are
  a parse-time error, never an unbounded view (audit F1/F2).
- **Tokenize:** `tokenizer.json` (pinned, Apache-2.0) via the `tokenizers` crate;
  native chat templates for Qwen3/Qwen3.5 with `enable_thinking`, tool-call and
  stop-token handling. The fuzz differential against llama.cpp is a gate.
- **Prefill:** chunked (512–1024 tokens) so long prompts stay responsive; decode
  is incremental. Cancellation is checked per token.
- **KV cache:** only full-attention layers allocate KV (6 of 24 for Qwen3.5),
  `[seq, kv_heads, head_dim]` per layer, f16 default, optional Q8; bounded by
  the configured context and preallocated in blocks.
- **Sampling:** temperature, top-k, top-p, min-p, repetition/frequency penalty,
  logit bias, seeded RNG; greedy mode is bit-deterministic.
- **Streaming:** token callbacks with text deltas, plus usage/timing metadata
  (TTFT, prefill tok/s, decode tok/s, tokens).

## Backends

A single `Backend` trait exposes the primitive ops: RMSNorm (plain and
zero-centered), RoPE/MRoPE slice, quantized GEMV/GEMM, attention (decode and
chunked prefill), Gated DeltaNet step/chunk, KV write, embedding lookup and the
final LM head.

| Backend | Design |
|---|---|
| **CPU** | `std::arch` AVX2+FMA with runtime dispatch (AVX-512 kernels compiled but validated only on capable hardware; NEON behind `cfg(target_arch)`), fused dequant×dot (Q8_0 activations × Q4_K/Q6_K/Q8_0 weights), row/batch work-stealing thread pool, packed microkernels. |
| **GPU (wgpu 31, pinned)** | One code path for Vulkan (Linux) and DX12 (Windows). Weights uploaded once, suballocated across as many buffers as `adapter.limits()` allows (a 0.8B Q4 file exceeds the default 256 MiB `max_buffer_size`). Kernels: quantized GEMV/GEMM, RMSNorm, RoPE slice, attention, GDN recurrent (decode) and chunked (prefill), KV write. f32 accumulation everywhere; f16 storage where it does not affect parity. |

**Fallback contract.** Phase 4 is gated on measured throughput and parity. If
wgpu cannot sustain the decode target or hybrid-model parity on the 3050M, the
fallback order is: (1) **CUDA via `cudarc` for NVIDIA**, which keeps the flagship
model GPU-accelerated on the founder's machine; (2) if no GPU backend can run the
hybrid model within budget, pause and renegotiate the model/scope with the
founder — pillar 1 is CPU *and* GPU inference for the chosen model, so a
CPU-only flagship is a scope change, not a silent fallback. Dense-only GPU
acceleration is an intermediate development state, not a shipping contract. The
decision is made from `scripts/bench.sh` output, not from sunk cost.

## Architectures

### `qwen3` (dense)

Qwen3-0.6B/1.7B chat, and the embedding/reranker modes. Pre-norm decoder,
GQA, QK-norm, full RoPE, SwiGLU, tied embeddings. Modes: causal LM (chat),
last-token pooling with L2 normalization (embedding, with the instruction
prefix), and yes/no logit scoring (reranker).

### `qwen3_5` (hybrid)

24 layers at 3:1 — 18 Gated DeltaNet layers, 6 gated full-attention layers.

- **Norms:** every non-GDN norm is zero-centered, `x̂ · (1 + w)` with `w`
  init 0; only the GDN output norm (`RMSNormGated`) uses `w` directly. This is
  the highest-risk detail for silent quality loss.
- **GDN:** `in_proj_qkv` → depthwise causal conv (k=4) + SiLU; separate `z`,
  `b`, `a` projections; `β = σ(b)`, `g = −exp(A_log)·softplus(a + dt_bias)` in
  fp32; L2-normalized q/k, q scaled by `1/√128`; fp32 state `[16,128,128]`;
  delta-rule decode step and chunk-64 prefill (triangular solve) that must agree
  to ~1e-5; gated RMSNorm output → `out_proj`.
- **Full attention:** 8 q-heads / 2 KV-heads, head_dim 256, q_proj interleaved
  `[q | gate]` per head, zero-centered QK-norm before RoPE, partial RoPE on the
  first 64 dims, sigmoid output gate. Text-only MRoPE degenerates to plain RoPE.
- **MTP (optional):** one extra block (concat of normalized embedding and
  previous hidden → `eh_proj` → one gated-attention block + MLP), post-norm
  hidden, shared tied head. Speculative decoding verifies drafts in one batch;
  rejected GDN state is discarded by replay. Gate: acceptance ≥ 50% and ≥ 1.3×
  decode speedup, else the toggle stays off by default.

## Memory budget (Qwen3.5-0.8B, Q4_K_M)

| Item | 2k ctx | 8k ctx | 32k ctx |
|---|---|---|---|
| Weights (packed) | 532 MB | 532 MB | 532 MB |
| KV cache (6 layers, f16) | 25 MB | 100 MB | 403 MB |
| GDN state + conv (fp32) | 20 MB | 20 MB | 20 MB |
| Activations, logits, workspace | ~60 MB | ~80 MB | ~140 MB |
| **Total** | **~640 MB** | **~730 MB** | **~1.1 GB** |

Fits the 4 GB target with room for the embedding model (639 MB Q8_0) and the
app.

## RAG

Ingestion → structure-aware chunking (256–512 tokens, 10–15% overlap) →
optional LLM contextual prefixes (one-time ingest job) → embeddings
(Qwen3-Embedding-0.6B, 1024d, MRL-slicable) → SQLite (metadata, FTS5 BM25,
vector table) → query paraphrases (2–3) → hybrid retrieval with RRF (`k=60`) →
rerank top 20 (GPU: Qwen3-Reranker; CPU: fusion/MMR by default) → grounded
prompt with numbered sources → streamed answer with `[n]` citations → quote
validation against the retrieved text → optional single agentic retry.
An index manifest records corpus hash, chunker config, embedding model and
quantization, so silent index drift is detectable.

## Config

One `config.toml` per install, validated against a published JSON schema, with
documented keys, ranges and hot-reload class (see `docs/CONFIG.md`). Every UI
control binds to a config key; nothing is settings-only. Portable mode reads
`./config.toml` beside the binary.

## Evidence architecture

| Layer | Mechanism |
|---|---|
| Logit parity | Dump per-prompt logits from a pinned llama.cpp build and from our engine on identical token ids; report cosine, KL, top-1/top-5. Provenance includes model SHA-256, quantization, backend, device, driver, threads, context, seed. Thresholds live in code, not in the report. |
| Falsification | A script tampers with a copy of the parity report (thresholds, provenance, metrics) and asserts the checker rejects every case. |
| Benchmarks | Fixed machine profiles, contexts and prompts; TTFT, prefill/decode tok/s, RSS/VRAM; llama.cpp baseline on the same file and hardware. |
| RAG evaluation | 30–60 question golden set over 20–50 documents, labelled gold chunk ids; recall@k/MRR first (judge-free), then faithfulness/citation validity with a larger local judge model. |
| Product | Screenshot gate for every UI change; clean-VM installer smoke tests; `--selftest` mode used by CI. |
