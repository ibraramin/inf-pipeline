# Active context

Updated: 2026-12-08 (Session 5 closed)

## Current task

**P2 — fused quantized kernels, not started.** P1 is signed off
(`docs/parity/p1-gate.md`): tokenizer 200/200, logits 0.999161 / top-1 5/5,
chat-template case 0.999749, 200-token Q4_K_M generation, embedding sanity,
Q4_K/Q6_K fixtures bit-exact vs llama.cpp.

## Recent decisions

- Q4_K/Q6_K scalar kernels landed in P1 because the Q4_K_M gate needs them;
  P2 owns the SIMD/GEMM/activation-quantization work.
- Embedding and reranker modes live on `arch/qwen3.rs`; reranker real-weight
  scoring waits for a pinned GGUF (Phase 6).
- `inf run` / `inf embed` are dependency-free CLIs; the mode gate lives in
  `scripts/modes-check.sh`.
- Chat-template parity renders ChatML in the engine and tokenizes the same
  bytes with llama.cpp, then compares ids and logits.
- Manifest pins the Qwen3-0.6B tokenizer and Q4_K_M; both verified by
  `scripts/fetch-models.sh`.

## In progress

- Nothing; the P1 burst is closed and the working tree is clean.

## Next

1. P2: packed tensor registry, per-tensor dtypes, Q8_0 activation quantization.
2. P2: fused `vec_dot` microkernels, thread pool, blocked prefill GEMM,
   criterion baselines.
3. P2 gate: ≥ 3× decode vs dequant-f32, Q4_K cosine ≥ 0.9995 vs f32, llama.cpp
   top-1 ≥ 4/5, `docs/BENCHMARKS.md` updated.
4. Fetch Qwen3-Embedding-0.6B and re-check embedding sanity on real weights.

## Blockers

- None. Artifacts: `/var/tmp/opencode/parity/qwen3-0.6b-q8_0/` and
  `/var/tmp/opencode/modes/qwen3-0.6b-q4_k_m/`.
