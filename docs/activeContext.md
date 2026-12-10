# Active context

Updated: 2026-12-10 (Session 19, P5 CLOSED — inf-server + bridge contract spike)

## Current task

**P5 CLOSED (Session 19): `inf-server` delivered and gate-met.**
OpenAI-compatible CPU server (health public; models; chat SSE +
non-stream; embeddings string|array; rerank; optional bearer,
non-loopback requires a token; 1 concurrent generation else 429;
serialized model ops) plus a contract-only Tauri bridge spike
(founder pick A; real shell P7). Work in `Inf-Pipeline-Fixed/`
only. P6 next.

## Recent decisions

- Founder pick A: Tauri spike as contract-only `bridge.rs`
  (typed commands/events + in-memory handler, no tauri dep; real
  shell P7 per ADR 0005), then proceed.
- Design: `Engine` trait behind axum; `RealEngine` = CPU
  `Model::load` + CLI-pattern sampler defaults (seed 42),
  cancel checked before each decode step, one internal mutex
  serializing all model ops. Embed/rerank arch decided via the
  public loaded-`Model` variant (`Model::arch()`; Qwen3Engine
  load errors cleanly on qwen35) — no engine-crate edits.
- Evidence: `cargo test -p inf-server` 17 passed initially,
  **26 passed** after panel fixes (workspace 143+26=169);
  `scripts/api-smoke.sh` PASS on Qwen3-0.6B-Q4_K_M
  (finish=stop, dims=1024, initial cancel 36.9 ms; writer
  32.0/43.6 ms); task gate OK 3/3, 169 tests (160 initial + 9
  fix-round)
  (`/var/tmp/opencode/p5/`). Two server clippy lints fixed by
  the orchestrator pre-gate. CPU evidence only (ADR 0017).
- Panel round 1 (Session 19): Q2 APPROVED; Q1/R1/R2
  CHANGES_REQUESTED — all blockers fixed: empty-token guard
  normalization, JSON-rejection envelope, smoke = curl +
  OpenAI SDK (`CLIENT_MODE=sdk:3.66.0` via smoke venv; stdlib
  fallback verified; cancel all-3 <100 ms: writer SDK
  24.7/24.8/25.0 ms; orchestrator SDK rerun 18.6/18.2/24.2 ms
  in `/var/tmp/opencode/p5/api-smoke-fix.txt`). Fresh
  confirmation: R1/R2 APPROVE_WITH_NOTES, Q1/Q2 APPROVED.
- P4 closeout (Session 18, ADR 0017) stands unchanged: failure
  #1 retained, ≥100 tok/s = stretch, parity + VRAM retained.

## In progress

- Nothing in progress; P5 committed at EOL (see git log).
  P6 is next.

## Next

1. P6 prep: fetch Qwen3-Embedding-0.6B; pin/fetch reranker GGUF
   (rerank currently scores from chat weights — meaningless).
2. Schedule re-estimate for P6–P10 (still owed; alignment audit
   counter 9, due next session).

## Blockers

- Embedding + reranker GGUF fetch/pin owed before P6.
  TTFT@2k still unmeasured/unclaimed (carried).
- Carried limits: cancellation decode-phase only (long prefill
  not cancellable mid-prefill); mid-stream errors log-only
  (SSE closes with `[DONE]`); config loading not yet wired.
  Evidence: `/var/tmp/opencode/p5/api-smoke.txt`,
  `/var/tmp/opencode/p5/api-smoke-fix.txt`,
  `/var/tmp/opencode/p5/task-gate.txt`.
