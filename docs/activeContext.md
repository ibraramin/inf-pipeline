# Active context

Updated: 2026-12-09 (Session 15, P4 cudarc spike done — milestone NOT met, founder pick (c)/(b2) pending)

## Current task

**P4 perf: (b) cudarc spike DONE (ADR 0013). P4 remains open on
the perf item only** (failure #1 stands; spikes were not gated
attempts). Work in `Inf-Pipeline-Fixed/` only.

## Recent decisions

- Founder picked (b) at the S15 approval gate: cudarc ADR+spike
  with the same ≤7.5 ms/token byte-weighted milestone as ADR
  0012. Toolkit gate: user-local pip venv libnvrtc 12.9
  (no system install; nvcc wheel rejected — ptxas only).
- Bounded sweep (10 configurations, 11 measurements; naive
  36.30 ms → warp-per-row + unroll 4 + cache hints + block 512
  final, spike-only behind `cuda-spike`, production routing
  unchanged): **median 8.42 ms/token (61.7 GB/s)**, five full
  runs 8.17–8.62 ms, sync 9.79–10.39 ms, cosine vs CPU
  `dot_row` 1.000000 (post-panel hardening adds batch-token +
  RMS-amplitude checks; final5 corroborates at 8.407 ms).
  **Milestone not met** — converges with wgpu gemv2 plateau.
- Panel closed: R1 CONFIRMED, Q2 CONFIRMED, fresh APPROVE,
  R2/Q1 APPROVE-family round 1; zero unresolved blockers.

## In progress

- Nothing uncommitted except these EOL docs/state updates
  (committed at session close; see git log).

## Next

1. **Founder P4 perf next pick (ADR 0013 §Consequences):**
   (c) renegotiate ≥100 tok/s @2k (orchestrator recommendation)
   vs (b2) deeper CUDA redesign commitment. Required before
   any second gated attempt or P5 GPU claim.
2. P5 (server/integration) on CPU evidence; fetch
   Qwen3-Embedding-0.6B before P6; AVX-512/NEON need hardware.
3. Schedule re-estimate for P5–P10 (audit follow-up, still owed;
   S15 of ~18 nominal).

## Blockers

- Perf path pick (above) blocks closing P4, not other work.
  Parity/VRAM from P4b-b unchanged (BF16 GPU 0.999994/5-5 strict,
  Q4_K_M GPU 0.998785/5-5, VRAM 1541 MiB PASS). Evidence:
  `/var/tmp/opencode/p4-cudarc-spike/`, `/var/tmp/opencode/p4-cudarc/venv/`.
