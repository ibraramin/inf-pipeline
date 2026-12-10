# Active context

Updated: 2026-12-11 (Session 22: P7 Frontend implemented, uncommitted)

## Current task

**P7 implemented in Session 22.** Tauri 2 shell at `apps/desktop/`
(separate workspace; engine in-process per ADR 0005): streaming
chat, cited Q&A + source drawer, documents manager (MD/TXT/HTML
only, ADR 0019), retrieval inspector, model manager + SHA-256
verify, first-run wizard, core-SQLite persistence. Research-first
note at `docs/research/p7-frontend.md`. Gates: npm build EXIT 0,
workspace 291 tests OK, desktop crate 6 tests + clippy clean,
16 screenshots vision-checked (`/var/tmp/opencode/shots/p7-*.png`,
mock bridge labelled in-UI).

## Recent decisions

- Bridge extended additively in `inf-server`; real handler in
  `src-tauri` over the existing Engine trait + inf-rag.
- Panel round 1 fixes landed: ingest canonical-path containment
  under documents root, inert Markdown links + navigation guard,
  CSP tightening, cancel-before-load, honest Ask-mode Working…
  state, persist-out-of-updater + visible persist errors.
- Thinking blocks DEFERRED explicitly (no engine reasoning channel
  in P7; dead toggle removed, claim corrected in CHANGELOG).
- ADR 0005 deviations recorded: no KaTeX / syntax highlighting /
  virtualized list / shadcn init in P7.

## In progress

- Nothing. Panel CLOSED (R1/R2 APPROVE_WITH_NOTES, Q1/Q2 APPROVED,
  fresh APPROVE_WITH_NOTES; zero blockers).
- Tree uncommitted pending founder commit instruction.

## Next

1. Commit P7 on founder instruction (panel already closed).
2. P8 Customization (fresh session + approval gate): config.toml
   schema/hot reload binding P7 settings, personas/recipes/themes,
   custom GGUF import, portable mode.
3. P9: native-window screenshots, packaged data-dir, install CI.

## Blockers

- None blocking. Carried: faithfulness stretch (ADR 0019),
  PDF/DOCX absent, thinking blocks deferred, ask-mode uncancellable,
  dev-checkout path resolution (P9).
- Evidence: `/var/tmp/opencode/p7/` (logs EXIT 0), shots/p7-*.png,
  p7-shots.py.
