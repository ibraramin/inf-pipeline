# Active context

Updated: 2026-12-10 (Session 21, P6a increment 1 landed — inf-rag library, panel closed)

## Current task

**P6a in progress (Option A). Increment 1 committed this
checkpoint: `inf-rag` library — MD/TXT/HTML ingest with heading
paths, contextual chunking (1400ch/180ov), SQLite store
(FTS5 + vector blobs + index manifest), sanitised FTS search +
exact cosine search. 41 rag tests; workspace gate 210.**
Next: increment 2 (embedding wiring + `inf ingest` + RRF).

## Recent decisions

- Session 21 audit (ADR 0018, committed `6a9f55c`): TTFT@2k →
  stretch (426.343 s retained), estimate ≈35 sessions, counter
  reset 0. Carried flags unchanged (mean-cosine row, Phase-0
  wording, CUDA clause).
- Session 20 prep (`dd5617b`): embedding fetched (0.889857 vs
  0.213960), community reranker pinned+validated (0.98746 vs
  ~1e-05), TTFT measured, schedule 13–17 for P6–P10.
- Incr1 deviations recorded in crate docs: heading-path
  prefixes (LLM prefixes trigger-gated on recall@5 <0.85),
  blob+exact scan vs sqlite-vec, char vs token budgets.
- Incr1 panel: R1 major heading-stack bug fixed (level-keyed
  stack); closed R1/fresh APPROVE(_WITH_NOTES), R2/Q1/Q2
  APPROVED, zero blockers.

## In progress

- P6a increment 2 next: embed `contextual_text` with pinned
  Qwen3-Embedding-0.6B at ingest (CLI, sha256 dedupe), hybrid
  FTS+dense RRF retrieval. Then rerank/MMR in P6a finish;
  citations/golden set/`inf eval` in P6b.

## Next

1. P6a incr2: `inf ingest` CLI (embed + store), RRF fusion
   in inf-rag, retrieval smoke on a small fixture corpus.
2. PDF/DOCX sub-decision (licensing-safe extractors) before
   they enter any golden set.

## Blockers

- None for P6a incr2. Carried: TTFT/prefill restructuring
  deferred post-v1.0 (ADR 0018); community reranker pin
  (re-pin if official GGUF appears); duplicate-ingestion
  dedupe lands with CLI in incr2; combining-mark-only FTS
  terms theoretical residual; P5 limits (decode-phase
  cancel, SSE log-only errors, config unwired → P8).
- Evidence: `/var/tmp/opencode/p6/` (S20),
  `/var/tmp/opencode/p6a1/` (incr1: rag-tests-r4, task-gate
  210, fmt/clippy logs).
