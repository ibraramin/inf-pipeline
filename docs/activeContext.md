# Active context

Updated: 2026-12-09 (Session 14, P4 a3 gemv2 tuning done — kill criterion fired, founder pick b/c pending)

## Current task

**P4 perf: a3 tuning DONE (ADR 0012). P4 remains open on the perf
item only** (failure #1 stands; spikes were not gated attempts).
Work in `Inf-Pipeline-Fixed/` only.

## Recent decisions

- Founder picked (a3) at the S14 approval gate: bounded tuning to
  byte-weighted GEMV ≤7.5 ms/token (≥69 GB/s incl. Q4_K +
  small-shape latency), kill pre-stated → (b) vs (c).
- Bounded sweep (~10 configs + repeats; WG/ROWS shapes, packed
  scales, integer dot, vec4 dm/sw, direct Q6 loads; final WG64 ·
  ROWS 12, spike-only, production routing unchanged): median
  **8.38 ms/token (61.9 GB/s)**, best run 8.15 ms,
  orchestrator-confirmed 8.49–8.51 ms, cosine 1.000000.
  Q4_K best 55.89 GB/s; failed f16-decode variant (cosine 0.108)
  discarded and recorded. **Kill fired.**
- Small-shape sync rates (final config): embed Q6_K 82.5–87.6
  GB/s sync, but attn_qkv Q5_K 18.4–31.5 and attn_q Q4_K
  15.8–20.6 GB/s sync vs 51–64 batch — small projections are
  sync-bound; single-token decode would be worse than the
  already-missing batch bound.
- Census (read-only): 288 blocking GDN head-steps/token
  (~93.9 ms) must batch to 1 dispatch/layer; ~542 blocking
  submit+readbacks/token (fresh staging; only weights/KV/state
  persistent); host conv/norms/gates/sampling inventory;
  attention@2k ≈50.3 MB KV/token estimate (unmeasured kernel);
  TTFT@2k unmeasured.

## In progress

- Nothing uncommitted except these EOL docs/state updates.
  Panel closed: R1/R2/fresh APPROVE, Q1/Q2 APPROVED after fixes
  (small-shape reporting, wording corrections, test hardening,
  provenance gate rerun OK 4/4); zero unresolved blockers.

## Next

1. **Founder P4 perf pick (ADR 0012 §Consequences):** (b) cudarc
   ADR+spike (same ≤7.5 ms milestone + toolkit/north-star
   clarification) vs (c) renegotiate ≥100 tok/s @2k. Required
   before any second gated attempt or P5 GPU claim.
2. P5 (server/integration) on CPU evidence; fetch
   Qwen3-Embedding-0.6B before P6; AVX-512/NEON need hardware.
3. Schedule re-estimate for P5–P10 (audit follow-up, still owed;
   S14 of ~18 nominal).

## Blockers

- Perf path pick (above) blocks closing P4, not other work.
  Parity/VRAM from P4b-b unchanged (BF16 GPU 0.999994/5-5 strict,
  Q4_K_M GPU 0.998785/5-5, VRAM 1541 MiB PASS). Evidence:
  `/var/tmp/opencode/p4-a3-spike/`, `/var/tmp/opencode/p4b-b/evidence/`.
