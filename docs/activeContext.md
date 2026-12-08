# Active context

Updated: 2026-12-08 (Session 1 closed, partial)

## Current task

**P1 — engine foundations + Qwen3 dense, in progress.** The numerical substrate
landed in Session 1: GGUF reader rewrite (dtype table 0–43), scalar quant
oracles, kernels, sampler, KV cache. The model runtime, tokenizer adapter, chat
template and parity harness are **not written yet**, so `inf-engine` does not
compile (four modules declared, not implemented).

Session 1 was cut short by a model-side generation failure, not a code problem.
The work-burst is re-based into Session 2.

## Recent decisions

- GGUF dtype ids mirror llama.cpp `5c28615` exactly, including the 2026 additions
  (NVFP4=40, Q1_0=41, Q2_0=42, F8_E4M3=43); removed ids 4/5/31–33/36–38 are
  hard parse errors.
- Weights stay packed; the P1 matvec calls `quant::dot_row` per row instead of
  dequantizing the 639 MB file to ≈2.4 GB of f32.
- Oracle KV cache will be pinned to f32 in the parity tool so the comparison
  isolates model math.
- Qwen3-0.6B tokenizer.json downloaded; SHA-256
  `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`, not yet
  pinned in `models/manifest.json`.

## In progress

- Uncommitted engine WIP: `gguf.rs`, `quant.rs`, `ops.rs`, `sampling.rs`,
  `kv_cache.rs`, plus `Cargo.toml`/`lib.rs`/`Cargo.lock`.
- `cargo check -p inf-engine` fails on `arch`, `chat`, `parity`, `tokenizer`
  (E0583). `kv_cache::reserve` borrow error already fixed.

## Next

1. Write `tokenizer.rs` (tokenizers 0.23), `chat.rs` (Qwen3 ChatML +
   `enable_thinking`), `parity.rs`, `arch/qwen3.rs`; make
   `cargo test -p inf-engine` green.
2. Pin the tokenizer asset in the manifest; add the real-file GGUF test and the
   committed Q4_K fixture (`models/Qwen3-0.6B-Q4_K_M.gguf` is the source,
   SHA-256 `ac2d9771…`).
3. Build `tools/oracle/logits.cpp` + `scripts/parity.sh`; run the P1 gate
   (cosine ≥ 0.999, top-1 ≥ 4/5) and the 200-string tokenizer differential.
4. Finish P1: embedding/reranker modes, `inf embed`, coherent 200-token
   generation, gate sign-off.

## Blockers

- Engine build red until the four missing modules land. Everything else is
  staged: model, tokenizer, Q4_K_M fixture source, llama.cpp oracle build.
