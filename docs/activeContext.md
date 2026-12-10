# Active context

Updated: 2026-12-11 (Session 21 closeout: P6 CLOSED via ADR 0019)

## Current task

**P6 closed. Official eval report committed at
`eval/reports/` (v2 judged, verdict FAIL retained):
recall@5 0.9722, MRR 0.8542, citation validity 1.0000,
abstention 0.8889 — all PASS. Faithfulness 0.7500 FAIL
(≥0.85), retained verbatim and renegotiated to post-v1.0
stretch in ADR 0019. No faithfulness claim for 0.8B path.
Workspace gate 286.**

## Recent decisions

- Judge pinned: Qwen3.5-2B-Q4_K_M (`aaf42c8b…`), measured
  both runs (v1 0.7619, v2 0.7500; 0 unparsed).
- Bounded tuning round: relevance gate `MIN_TOP_COSINE=0.54`
  (dev-set calibrated, disclosed) fixed abstention
  (0.6667→0.8889); prompt tuning churned, faithfulness
  unchanged — kill fired, ADR close per founder pick.
- PDF/DOCX deferred post-P6 (ADR 0019 decision 3); MD/TXT/HTML ship.
- EOL: sessions_completed 21, audit counter 0.

## In progress

- Nothing. P6 closeout commit is this checkpoint.

## Next

1. P7 Frontend (fresh session + approval gate): Tauri 2
   shell per ADR 0005, screenshot gate on every major
   state; documents manager MD/TXT/HTML only (ADR 0019).

## Blockers

- None for P7 start. Carried: faithfulness stretch item
  (ADR 0019), PDF/DOCX gap, gate-floor recalibration duty
  on any future golden set.
- Evidence: `/var/tmp/opencode/p6-closeout/` (calib, mini1,
  fullrun2, judge logs, task-gate 286), `p6b2/fullrun/` (v1).
