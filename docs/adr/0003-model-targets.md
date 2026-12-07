# ADR 0003 — Model targets: Qwen3.5-0.8B flagship, Qwen3 family for retrieval

- **Status:** accepted (2026-12-08)
- **Deciders:** founder, orchestrator
- **Supersedes:** nothing

## Context

The bundle must stay small enough for an offline installer and run on 4 GB of
VRAM, while supporting a credible chat model, an embedding model and a reranker.
The engine should exercise a current-generation architecture (hybrid linear
attention) without shipping a zoo.

## Decision

| Role | Model | Quant | Size | License |
|---|---|---|---|---|
| Chat (default) | Qwen3.5-0.8B | Q4_K_M | 532 MB | Apache-2.0 |
| Chat (optional) | Qwen3.5-2B | Q4_K_M | ~1.2 GB | Apache-2.0 |
| Embedding | Qwen3-Embedding-0.6B | Q8_0 | 639 MB | Apache-2.0 |
| Reranker (optional) | Qwen3-Reranker-0.6B | Q8/Q4 | ~0.4–0.6 GB | Apache-2.0 |
| Dev baseline | Qwen3-0.6B | Q8_0 | 639 MB | Apache-2.0 |

- **Two architecture runtimes, one engine:** `qwen3` (dense, full attention) is
  required anyway for embeddings/reranking, and doubles as the bring-up target;
  `qwen3_5` (Gated DeltaNet + gated full attention, partial RoPE, MTP head) is
  the flagship.
- **Tokenizer:** the pinned Qwen3.5 `tokenizer.json` via the `tokenizers` crate.
  `byte-bpe` cannot represent this vocabulary (audit F3–F5).
- **Mixed dtypes:** GGUF files keep `ssm_conv1d`, `ssm_a`, `ssm_dt` in F32 even
  at Q4_K_M; the loader must support per-tensor dtypes, not a single global
  quantization.
- **Text-only:** the Qwen3.5 vision tower is out of scope for v1.0; the bundled
  GGUF is the text model. Image input is a documented stretch goal.
- **MTP:** the extra draft head is implemented only after parity and the GPU
  backend pass; it is a toggle and a benchmark, not a dependency.
- **Offline bundle:** 0.8B chat + tokenizer + embedder ≈ 1.2 GB of weights;
  installer target ≈ 1.3–1.6 GB. Reranker and 2B are optional downloads.

## Alternatives

1. **Qwen3-1.7B only.** Simpler engine, better answers than 0.6B, but loses the
   hybrid-attention showcase and reads as last-generation in 2026.
2. **Qwen3.5-2B flagship.** Stronger answers, ~1.2 GB Q4 and slower CPU; kept as
   the optional download instead.
3. **Gemma-3-1B.** Good quality, but the Gemma license and sliding-window
   architecture add complexity for no portfolio advantage.
4. **Separate small ONNX embedder/reranker.** Smaller bundle, but abandons the
   "one engine runs every model" story and adds a runtime.

## Consequences

- Positive: current-generation model, one engine for five models, clean
  Apache-2.0 licensing, credible "small and lightweight" pitch.
- Negative: Gated DeltaNet is the hardest kernel work (CPU and GPU); the 248k
  vocabulary inflates embeddings; Qwen3.5-0.8B quality still needs RAG support
  (rerank, citations) to shine.
- Guardrail: Qwen3-0.6B bring-up lands first, so the engine is never blocked on
  the hybrid implementation.

## Evidence

- Qwen3.5-0.8B `config.json` (24 layers, 3:1 hybrid, head_dim 256, partial
  RoPE 0.25, vocab 248320, MTP layer 1)
- `unsloth/Qwen3.5-0.8B-GGUF` Q4_K_M = 532,517,120 bytes (SHA-256 pinned)
- `Qwen/Qwen3-Embedding-0.6B-GGUF` Q8_0 = 639,150,592 bytes
- llama.cpp `qwen35` support and MTP handling (`src/models/qwen35.cpp`)
