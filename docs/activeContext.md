# Active context

Updated: 2026-12-10 (Session 21, P6a increments 1–2 landed; incr3 next)

## Current task

**P6a in progress (Option A). Increments 1–2 committed:
`inf-rag` ingest/chunk/store + embedding wiring (`inf ingest`
sha-dedupe/atomic insert, `inf search` hybrid RRF k=60 with
printed ranks), real-model smoke PASS (incl. keyword query
proving fts+vec fusion). Workspace gate 229 tests.**
Next: increment 3 (rerank + MMR).

## Recent decisions

- Audit (ADR 0018, `6a9f55c`): TTFT@2k → stretch, estimate
  ≈35 sessions, counter reset 0.
- S20 prep (`dd5617b`): embedding fetched (0.889857 vs
  0.213960), community reranker pinned+validated (0.98746 vs
  ~1e-05), schedule 13–17 P6–P10.
- Incr1 (`7e5b756`): library foundation; deviations recorded
  (heading prefixes trigger-gated, blob exact-scan vs
  sqlite-vec, char budgets).
- Incr2: embed-all-then-atomic-insert (panel major fix);
  one embedding model + chunker config per DB (mismatch
  refused); search guards missing-DB and model mismatch;
  chunker manifest inside insert tx. Panel closed across
  both increments, zero blockers.

## In progress

- P6a increment 3 next: rerank stage (pinned
  Qwen3-Reranker-0.6B over hybrid top-N → top 6–8) + MMR in
  inf-rag retrieval; CLI search gains rerank path; smoke
  extended. Then P6b: citations, golden set, `inf eval`.

## Next

1. P6a incr3 rerank+MMR (see handoff spec details at dispatch).
2. PDF/DOCX sub-decision (licence-safe extractors) before
   golden set (P6b).

## Blockers

- None for incr3. Carried: TTFT/prefill deferred post-v1.0
  (ADR 0018); community reranker pin; combining-mark FTS
  residual (theoretical); concurrent ingest unsupported
  (documented); P5 limits (decode-phase cancel, SSE
  log-only errors, config unwired → P8).
- Evidence: `/var/tmp/opencode/p6/` (S20), `p6a1/` (incr1),
  `p6a2/` (incr2: tests-r3 65, smoke-r4, exit-codes-r2,
  task-gate 229).
