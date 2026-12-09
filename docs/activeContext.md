# Active context

Updated: 2026-12-10 (Session 17, P4 (b3) Stage-1 gemv1 spike KILL — founder pick (c)/(b3-2)/(d) pending)

## Current task

**P4 perf: (b3) Stage-1 GEMV spike DONE — KILL (ADR 0016).
P4 remains open on the perf item only** (failure #1
stands; spikes/comparator were not gated attempts).
Work in `Inf-Pipeline-Fixed/` only.

## Recent decisions

- Founder picked (b3) at the ADR 0015 gate, GEMV-first
  form approved (attention Stage-2 gated on GEMV pass,
  not executed). Llama-pattern single-token kernels:
  sweep WG64·ROWS2 (llama rm_kq=2 shape) 18.075 ms/token,
  WG128·ROWS4 22.593 discarded, WG64·ROWS8-tree 16.178
  → final. Adapter advertises SUBGROUP 32/32 but
  **Naga 31 rejects `enable subgroups;`** — tree
  reduction shipped; conditional SUBGROUP request
  reverted in panel fixes (production `Features::empty()`).
- Final config ten full runs (identical 151-tensor chain,
  518,934,528 B): **gemv1 13.392–18.496 ms/token
  (28.1–38.8 GB/s), every run ≥1.79× the ≤7.5 ms kill
  line**; same-run vs gemv2 +2.0..+28.1% (indistinguishable
  within spread). Record ≤1.35 ms. Anchors vs CPU
  `dot_row` ≥0.999991. Attention alone (27.0 ms, ADR 0015)
  exceeds the whole 10 ms/token budget regardless.
- Panel closed: R1/R2/fresh APPROVE(_WITH_NOTES), Q1/Q2
  APPROVED after 4 fix rounds (SUBGROUP revert, sink
  poll/filter, linkage + cols=2048 tests, prose/MANIFEST
  corrections to recomputed ranges). Gate OK 3/3, 143 tests.

## In progress

- Nothing uncommitted except these EOL docs/state updates
  (committed at session close; see git log).

## Next

1. **Founder P4 perf next pick (ADR 0016 §Consequences):**
   (c) renegotiate ≥100 tok/s @2k (schedule) vs
   (b3-2) attention-rewrite spike (necessary, not
   sufficient) vs (d) subgroup-capable native-Vulkan
   stack spike (north-star wgpu-contract clarification).
   Required before any second gated attempt / P5 GPU claim.
2. P5 (server/integration) on CPU evidence; fetch
   Qwen3-Embedding-0.6B before P6; AVX-512/NEON need hardware.
3. Schedule re-estimate for P5–P10 (audit follow-up, still
   owed; S17 of ~18 nominal — see roadmap actuals).

## Blockers

- Perf path pick (above) blocks closing P4, not other work.
  Parity/VRAM from P4b-b unchanged (BF16 GPU 0.999994/5-5
  strict, Q4_K_M GPU 0.998785/5-5, VRAM 1541 MiB PASS).
  Evidence: `/var/tmp/opencode/p4-b3-spike/` (MANIFEST.txt
  maps all 33 artifacts), `/var/tmp/opencode/p4-comparator/`,
  `/var/tmp/opencode/p4-device-spike/`.
