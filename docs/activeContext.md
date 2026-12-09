# Active context

Updated: 2026-12-09 (Session 12, P4 perf spike done — kill criterion fired, founder pick b/a2/c pending)

## Current task

**P4 perf: spike DONE, sync-removal-only redesign REJECTED (ADR 0010).
P4 remains open on the perf item only** (failure #1 stands; this spike
was not a second gated attempt). Work in `Inf-Pipeline-Fixed/` only.

## Recent decisions

- Founder picked option (a) spike-first at the S12 approval gate:
  bounded ablation with pre-agreed kill criterion before committing
  to the wgpu redesign.
- Spike (`gpu_sync_spike`, release, 3050M Vulkan): batched GEMV ≈
  sync GEMV per token; projected sync-removal upper bound
  **14.9–15.0 tok/s** (r1 median 15.0, r2 median 14.9;
  Qwen3.5-0.8B Q4_K_M, 521,555,200 tensor bytes/token), Qwen3-0.6B
  **31.5**. GEMV kernel throughput
  7.7–11.1 GB/s effective (Qwen3.5 tensors; 13.8 best observed) vs ≥52 GB/s needed — kernel-bound, not
  readback-bound. Kill criterion fired.
- Non-GEMV census: rmsnorm 0.062 ms, rope 0.062 ms,
  attention@127 0.205 ms, GDN step/head 0.326 ms (≈94 ms/token over
  ~288 per-head steps — the largest sync share today, but removing
  it still leaves the GEMV bound).
- Baseline decode re-confirmed 4.79 tok/s (single run; S11 gated
  median 4.80 stands). 138 workspace tests PASS under
  `INF_REQUIRE_GPU=1`; fmt/clippy clean. No production code changed.

## In progress

- Nothing uncommitted except these EOL docs/state updates.

## Next

1. **Founder P4 perf pick (ADR 0010 §Consequences):** (b) cudarc
   fallback ADR+spike vs (a2) wgpu GEMV kernel-rewrite spike
   (≥52 GB/s effective milestone) vs (c) renegotiate ≥100 tok/s @2k.
   Required before any second gated perf attempt or P5 GPU claim.
2. P5 (server/integration) on CPU evidence; fetch
   Qwen3-Embedding-0.6B before P6; AVX-512/NEON need hardware.
3. Schedule re-estimate for P5–P10 (audit follow-up, still owed).

## Blockers

- Perf path pick (above) blocks closing P4, not other work.
  Parity/VRAM from P4b-b unchanged (BF16 GPU 0.999994/5-5 strict,
  Q4_K_M GPU 0.998785/5-5, VRAM 1541 MiB PASS). Evidence:
  `/var/tmp/opencode/p4-spike/`, `/var/tmp/opencode/p4b-b/evidence/`.
