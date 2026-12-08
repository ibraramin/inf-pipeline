# Active context

Updated: 2026-12-09 (Session 6 closed)

## Current task

**P2 — fused quantized kernels: gate-critical path landed (S3).** P1 is signed
off (`docs/parity/p1-gate.md`); the P2 gate report is
`docs/parity/p2-gate.md`. S7 remainders: blocked prefill GEMM (also batch
parallelism), software prefetch and wider register blocking, Q4_0/Q5_K fused
kernels, AVX-512/NEON, CI perf threshold, worker-count tuning.

## Recent decisions

- Q8_0/Q8_K activation quantization now feeds fused AVX2 kernels for Q8_0,
  Q4_K and Q6_K weights; scalar fallback stays portable.
- A persistent rayon pool replaces spawn-per-matvec threading (ADR 0008);
  spawn overhead made 16 threads slower than 1 before the change.
- The Q4_K-vs-f32 self-parity error grows with position (f32 rounding through
  28 layers); the gate is measured on the first step, with multi-token top-1
  and the llama.cpp parity run as external evidence.
- `scripts/parity.sh` gained `COSINE_FLOOR`/`TOP1_MIN`; the Q4_K oracle run
  gates on top-1 (P2) with a 0.99 cosine sanity floor.

## In progress

- Nothing; the S6 burst is closed pending the commit described below.

## Next

1. S7: blocked prefill GEMM, AVX-512 runtime dispatch (needs hardware),
   NEON compile path (needs an ARM host), Q5_K loader.
2. S7: criterion baseline committed + CI regression threshold; tune the
   default worker count (8 threads beats 16 on the 6800HS under load).
3. P3: Qwen3.5 hybrid (GDN, partial RoPE, zero-centered norms, thinking, MTP)
   per the roadmap, starting with the qwen35 graph and parity assets.
4. Fetch Qwen3-Embedding-0.6B; re-run embedding sanity on real weights; pin
   the reranker GGUF before Phase 6.

## Blockers

- None. Artifacts: `/var/tmp/opencode/bench/p2/`,
  `/var/tmp/opencode/parity/qwen3-0.6b-q4_k_m/`,
  `/var/tmp/opencode/parity/qwen3-0.6b-q8_0-p2/`,
  `/var/tmp/opencode/modes/qwen3-0.6b-q4_k_m/`.
