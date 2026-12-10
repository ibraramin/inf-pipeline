# Active context

Updated: 2026-12-10 (Session 21, P6b increment 2 landed; P6 closeout pending full run)

## Current task

**P6b increment 2 committed this checkpoint: golden set
(25 docs / 45 questions) + `inf eval` runner. Retrieval-only
full run: recall@5 0.9722, MRR 0.8542 (both above roadmap
gate); context precision@5 (gold proxy) 0.2389. Generation
metrics + faithfulness pending the full closeout run.
Workspace gate 284.**

## Recent decisions

- Audit (ADR 0018, `6a9f55c`): TTFT → stretch, ≈35 sessions.
- P6a incr1–3 (`7e5b756`, `179d760`, `6ca019e`): library,
  embedding wiring + RRF, rerank+MMR opt-in.
- P6b incr1 (`6bd632b`): structured citations + `inf ask`;
  smoke honesty on record (abstention on format, chess
  entailment residual → eval).
- P6b incr2 (this commit): eval verdicts PASS/FAIL/PARTIAL/
  PARTIAL_FAITHFULNESS_NOT_MEASURED, partial never PASS;
  faithfulness denominator = answered (unparsed=0); judge
  must be larger pinned model (none pinned; 0.8B self-judge
  invalid per README). Panels closed zero blockers.

## In progress

- P6 closeout sequenced next: full generation eval run
  (background, ~45 questions) → committed report; founder
  decisions on judge pinning + PDF/DOCX disposition.

## Next

1. Full `inf eval` generation run → `eval/reports/` commit.
2. Founder: pin Qwen3.5-2B judge (+sha/fetch) and judge pass,
   or waive faithfulness via ADR; PDF/DOCX parsers or
   deferral ADR. Then P6 gate verdict recorded; P7 next.

## Blockers

- None for closeout run start. Open gate items: faithfulness
  unmeasured, PDF/DOCX unimplemented (both founder-disposition
  at closeout, honestly recorded — not silently dropped).
- Evidence: `/var/tmp/opencode/p6b2/` (tests-r3 120,
  task-gate 284), `/var/tmp/opencode/evaldev1|evaldev2/`
  (retrieval reports), `p6b1/`, `p6a3/`, `p6a2/`, `p6a1/`, `p6/`.
