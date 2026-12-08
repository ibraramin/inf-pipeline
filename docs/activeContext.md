# Active context

Updated: 2026-12-09 (Session 8)

## Current task

**P3 — Qwen3.5 hybrid: graph done; BF16 parity pass, Q4_K_M top-1 pass (strict 0.999 floor missed by 0.00007); perf gate load-sensitive.** Session 8
landed `arch/qwen35.rs` (gated delta net + full attention), architecture
dispatch, and the Qwen3.5 chat template. Gate report:
`docs/parity/p3-gate.md`. Two commits: `e6b0a97` (runtime) and `2118b8a`
(per-head delta scratch + per-arch thinking template fixes).

## Recent decisions

- Parity: BF16 min cosine 0.999994 / top-1 5/5; Q4_K_M top-1 5/5, min
  cosine 0.998932 (just under the strict 0.999 roadmap floor — compounded
  quantisation rounding, same story as P2's Q4_K_M at a 0.99 floor).
  Tokenizer differential 200/200 exact.
- A parallel-delta scratch bug (one delta buffer zipped against 16 heads)
  silently skipped 15 heads; caught by a 50-token logits comparison and
  fixed. Earlier tok/s numbers from that build are discarded.
- Qwen3 vs Qwen3.5 thinking templates differ (Qwen3 appends nothing,
  Qwen3.5 opens the block) — encoded as `thinking_opens_block`.
- Perf (persisted idle log `perf-series.txt`; loaded series transcribed in
  `perf-loaded-transcript.txt`): loaded
  8T 29.07 / 16T 19.42 tok/s; idle repeats 16T median 32.84 tok/s. The
  ≥30 @16T gate is load-sensitive. llama.cpp idle: 60.58 @8T, 36.50 @16T.

## In progress

- Nothing uncommitted except these docs/state updates.

## Next

1. P3 perf: close the 8T gap to llama.cpp (projection dispatch, delta-rule
   vectorisation) or take the 16-thread wording to the founder.
2. P3 deferred: chunk-64 GDN prefill (≤1e-4 equivalence item still open);
   MTP blocked — no `nextn` tensors in the pinned GGUF.
3. P4: wgpu backend (GDN shaders unproven — key risk).
4. Fetch Qwen3-Embedding-0.6B; embedding sanity on real weights; pin the
   reranker GGUF before Phase 6.

## Blockers

- None blocking P4 planning. AVX-512/NEON still need validating hardware.
  Artifacts: `/var/tmp/opencode/parity/qwen3.5-0.8b-{bf16,q4_k_m}-fixed2/`,
  `/var/tmp/opencode/modes/qwen3.5-0.8b-q4_k_m-fixed2/`.
