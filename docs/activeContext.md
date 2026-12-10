# Active context

Updated: 2026-12-10 (Session 18, P4 CLOSED via (c) renegotiate — ADR 0017)

## Current task

**P4 CLOSED via (c) renegotiate (ADR 0017, Session 18).**
Closed on parity + VRAM; ≥100 tok/s GPU decode renegotiated
from a v1.0 gate to stretch; failure #1 retained, not erased.
Work in `Inf-Pipeline-Fixed/` only. P5 next on CPU evidence.

## Recent decisions

- Founder-delegated orchestrator pick (c) at the ADR 0016 gate
  (session-state, commit `a8aa62b`). NORTH-STAR.md:50 edit
  founder-authorized, orchestrator-applied (one-time
  authorization 2026-12-10; founder-owned file): target cell
  `stretch: ≥100 tok/s (not a v1.0 gate; ADR 0017)`.
- Failure #1 retained (`docs/parity/p4b-b-gate.md`): GPU decode
  median 4.80 tok/s vs ≥100 tok/s @2k, first gated attempt —
  not erased, not retroactively passed. Parity PASS: BF16 GPU
  0.999994, Q4_K_M GPU 0.998785 (top-1 5/5, fallback 0);
  VRAM PASS 1541 MiB < 2 GB @8192 cap.
- (d) subgroup-capable native-Vulkan = deferred stretch (needs
  founder NORTH-STAR:32 wgpu-contract clarification; revisit
  only if schedule recovers after P5–P9). (b3-2) attention
  rewrite rejected as insufficient alone (27.0 ms > whole
  10 ms/token budget).
- Panel round 1: R1/R2 APPROVE_WITH_NOTES, Q1/Q2 APPROVED,
  zero blockers; non-blocking accuracy fixes applied
  (provenance wording, ADR 0012 15.8–31.5 GB/s rates,
  BENCHMARKS contract-table stretch qualifier). Task gate
  OK 3/3, 143 tests (`/var/tmp/opencode/p4-closeout/task-gate.txt`).

## In progress

- Nothing in progress; closeout docs/state drafted, commit
  pending panel confirmation. P5 is next.

## Next

1. P5 (server/integration) start on CPU evidence; must not
   claim the ≥100 tok/s GPU gate (ADR 0017).
2. Fetch Qwen3-Embedding-0.6B before P6.
3. Schedule re-estimate for P5–P10 (still owed; nominal
   ~18-session estimate exhausted at Session 18).

## Blockers

- No perf-pick blocker remains (P4 closed by ADR 0017).
  Parity/VRAM from P4b-b unchanged (BF16 GPU 0.999994/5-5
  strict, Q4_K_M GPU 0.998785/5-5, VRAM 1541 MiB PASS).
  TTFT@2k still unmeasured/unclaimed; embedding fetch owed
  before P6. Evidence: `/var/tmp/opencode/p4-closeout/`,
  `/var/tmp/opencode/p4-b3-spike/` (MANIFEST.txt),
  `/var/tmp/opencode/p4-comparator/`,
  `/var/tmp/opencode/p4-device-spike/`.
