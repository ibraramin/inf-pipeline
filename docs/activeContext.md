# Active context

Updated: 2026-12-09 (Session 7)

## Current task

**P2 — fused quantized kernels: DONE for everything testable here.** Session 7
landed the S7 remainders: blocked prefill with bit-identical logits, Q4_0/Q5_K
fused kernels, the criterion baseline + perf gate, and worker-count tuning.
AVX-512/NEON still need hardware. Gate report: `docs/parity/p2-gate.md`.

## Recent decisions

- Blocked prefill = `ops::matvec_multi` (row-block parallel, prompt tokens
  inner) + `Qwen3Engine::block_forward`; projections batched, per-token
  attention/KV order unchanged, so logits are bit-identical (gate: cosine
  1.000000000 and exact equality). Prefill 3.21× at 39 tokens, 2.67× at 282
  (attention stays O(N²)).
- Q4_0×Q8_0 and Q5_K×Q8_K kernels landed; Q5_K dequantization/dot_row added.
  Q4_0's kernel-gate floor is 2.5× because its dequant baseline is cheap.
- Software prefetch and four-chain accumulator blocking were A/B-benchmarked;
  the result is inconclusive (criterion change estimates: unchanged dequant
  baselines −20.7%…+23.2%, fused −20.2%…+1.1%), so the simpler S6 form ships.
- `ops::thread_count()` defaults to physical cores (8 on the 6800HS); every gate
  script pins `INF_THREADS=16` so the north-star profile is unchanged.
- Perf policy: committed criterion baseline + fused/dequant ratio tripwire
  (`scripts/perf-check.sh`, 50% — cross-run noise is 30–70%); the precise ratio
  floors are the in-process kernel gate that CI enforces.

## In progress

- Nothing; the S7 burst is committed as `01bd5ae` and the closing commit records
  the review outcome.

## Next

1. P3: Qwen3.5 hybrid graph (GDN, partial RoPE, zero-centered QK-norm, thinking,
   MTP) and qwen35 parity assets; gate ≥30 tok/s CPU Q4_K_M on the 0.8B flagship.
   Qwen3.5 weights are not fetched yet (`scripts/fetch-models.sh`).
2. P3 parity needs the Qwen3.5 tokenizer differential (the Qwen3 one is 200/200).
3. Optional: token-blocked prefill micro-kernel (reuse decoded weights across
   2–4 tokens) to lift long-prompt prefill beyond 2.67×.
4. Fetch Qwen3-Embedding-0.6B, re-run embedding sanity on real weights, pin the
   reranker GGUF before Phase 6.

## Blockers

- None. AVX-512/NEON kernels are blocked on validating hardware only.
  Artifacts: `/var/tmp/opencode/bench/p2-s7-final/`,
  `/var/tmp/opencode/parity/qwen3-0.6b-{q4_k_m,q8_0}-final/`,
  `/var/tmp/opencode/modes/qwen3-0.6b-q4_k_m/`.
