# Active context

Updated: 2026-12-10 (Session 21, P6b increment 1 landed; golden set + eval next)

## Current task

**P6b in progress. Increment 1 committed this checkpoint:
structured citations + `inf ask` (mechanical quote validation
with min-substance, sentence filtering, typed abstention).
Smoke honesty on record: sourdough query abstains (0.8B format
non-compliance, validation held); chess query answers with a
verbatim-but-irrelevant multi-word quote (entailment residual
→ eval increment). Workspace gate 265. Next: golden set +
`inf eval` to close the P6 gate.**

## Recent decisions

- Audit (ADR 0018): TTFT → stretch, ≈35 sessions, counter 0.
- P6a (incr1–3): ingest/chunk/store, embedding wiring +
  hybrid RRF, rerank+MMR opt-in (latency BENCHMARKS-labelled).
- P6b incr1: citations limited to kept-sentence ids; invalid
  inline ids stripped; seed pinned 42 (documented vs cmd_run
  default); mechanical validity ≠ entailment — faithfulness
  measured only in eval increment. Panels closed incr1
  zero blockers (R1 adjudicated residual out of scope).

## In progress

- Nothing between increments; P6b increment 2 (golden set +
  `inf eval`) is next.

## Next

1. Golden set under `eval/` (25 licence-clean authored docs —
   MD/TXT/HTML unless PDF/DOCX sub-decision taken; 30–60
   questions ~60/20/20 answerable/multi-hop/unanswerable
   with gold chunk labels per ADR 0004).
2. `inf eval`: index golden corpus, run retrieval+ask per
   question, judge-free metrics (recall@5, MRR, citation
   validity mechanical, abstention) → `eval/reports/`;
   4B-judge faithfulness only if judge pinned, else flagged
   not-measured. Roadmap P6 gate at end.

## Blockers

- None for P6b incr2 start. Carried: weakest-assumption now
  measured by eval (recall/citation/abstention judge-free;
  faithfulness needs judge pin decision); 0.8B format
  compliance low (abstention-heavy — eval will quantify);
  rerank CPU latency opt-in; combining-mark FTS residual;
  TTFT deferred; P5 limits → P8.
- Evidence: `/var/tmp/opencode/p6b1/` (tests-r2 101,
  smoke-r2 both ask outcomes, task-gate 265), `p6a3/`,
  `p6a2/`, `p6a1/`, `p6/`.
