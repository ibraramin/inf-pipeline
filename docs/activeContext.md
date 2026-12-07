# Active context

Updated: 2026-12-08 (Session 0 complete)

## Current task

Phase 0 is complete (bootstrap commit `5f854f0`): research, north-star draft,
architecture, seven ADRs, product spec, roadmap with runnable gates, config
schema v0, benchmark methodology, pinned model manifest + verified fetch script,
workspace skeleton, CI, state skeleton, and the tiny-infer audit PR.

Next: **Session 1 — P1 engine foundations + Qwen3 dense**.

## Recent decisions

- Qwen3.5-0.8B Q4_K_M flagship; Qwen3 dense runtime for the embedding/reranker
  models; pinned `tokenizer.json` instead of `byte-bpe`.
- Rust + CPU SIMD + single wgpu 31 backend; CUDA is the written fallback.
- Offline bundle is the showcased download; the small web installer is the
  updater target.
- Parity oracle pinned (llama.cpp `5c28615b…`, BF16 model in the manifest).
- Config-first customization; every phase must register its config keys.

## In progress

Nothing. Working tree clean after the handoff commit.

## Next

1. P1: import tiny-infer seams; GGUF dtype rewrite with real-file fixtures;
   tokenizer adapter + Qwen chat template; Qwen3-0.6B Q8_0 CPU parity.
2. Extend the parity harness with backend/quant provenance.
3. Pin Qwen3.5-2B, reranker and MTP assets before exposing downloads.
4. Founder sign-off on `docs/NORTH-STAR.md`.
5. Create the GitHub remote when a push is approved.

## Blockers

- None. (North star remains a draft by design.)
