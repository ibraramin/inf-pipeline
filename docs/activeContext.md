# Active context

Updated: 2026-12-10 (Session 21, P6a COMPLETE — retrieval landed; P6b next)

## Current task

**P6a complete (increments 1–3, Session 21): ingest →
contextual chunking → SQLite FTS5+vector store → hybrid RRF
(k=60) → opt-in rerank (pinned Qwen3-Reranker-0.6B) + MMR
(λ=0.7). Real-model smoke PASS (fusion + rerank assertions);
workspace gate 246 tests. Next: P6b — structured citations,
golden set, `inf eval`.**

## Recent decisions

- Audit (ADR 0018, `6a9f55c`): TTFT@2k → stretch, estimate
  ≈35 sessions, counter reset 0.
- Incr1 (`7e5b756`): rag library; deviations recorded
  (heading prefixes trigger-gated, blob scan, char budgets).
- Incr2 (`179d760`): embedding wiring, atomic insert,
  one-config-per-DB gate, search guards.
- Incr3 (this checkpoint): rerank+MMR opt-in (CPU
  ~1.7–1.9 s/chunk single-run, BENCHMARKS labelled); roadmap
  P6a/P6b label reconciled (rerank landed in P6a incr3).
  All panels closed zero blockers.

## In progress

- Nothing in progress between increments; P6b is next.

## Next

1. P6b: structured citations (chunk-id selection + mechanical
   verbatim quote validation + abstention) in the
   retrieval→answer path; generator = Qwen3.5-0.8B via
   existing engine/server APIs.
2. Golden set authoring (25 docs licence-clean, 30–60 q +
   unanswerable, gold labels) — PDF/DOCX sub-decision first
   if those formats are included; then `inf eval`:
   judge-free recall@5/MRR/citation/abstention, 4B-judge
   faithfulness dev-time. Roadmap P6 gate at end.

## Blockers

- None for P6b start. Carried: weakest-assumption watch
  (0.8B citation/faithfulness + self-authored golden recall
  inflation — mitigated by structured citations; trigger:
  recall@5 <0.85 → tune retrieval/chunking before generator,
  LLM prefixes only if still failing); rerank CPU latency
  (opt-in); community reranker pin; TTFT deferred (ADR
  0018); P5 limits (P8 config wiring).
- Evidence: `/var/tmp/opencode/p6/` (S20), `p6a1/`, `p6a2/`,
  `p6a3/` (incr3: tests-r2 82, smoke-r3, wrong-arch,
  task-gate 246).
