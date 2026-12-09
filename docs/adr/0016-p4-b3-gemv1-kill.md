# ADR 0016 — P4 perf: (b3) Stage-1 single-token GEMV kernels — KILL

Status: accepted 2026-12-10 (Session 17). Founder picked
(b3) at the ADR 0015 gate; the approved Stage-1 form was
GEMV-first (attention rewrite staged after, gated on a
GEMV pass): llama-pattern single-token WGSL kernels
measured in the identical ADR 0015 Part A chain harness
against the unmoved ≤7.5 ms/token kill line. This spike
is not a gated perf attempt; P4 remains failure #1
(`docs/parity/p4b-b-gate.md`), VRAM PASS unchanged, this
engine's TTFT@2k still unmeasured. Stage-2 (attention)
was not executed.

## Method

- Research first (in-repo evidence): llama.cpp Vulkan
  `mul_mat_vec` K-quant shaders use 16 threads per
  256-element superblock with block-group striding,
  workgroup = 1-4 subgroups (subgroup-16, NUM_ROWS=2 on
  NVIDIA), activations as vec4, reduction by subgroupAdd
  where available. Our gemv2 contrast: WG64, 12 rows/WG.
- Subgroup availability measured, not assumed: the RTX
  3050 adapter advertises `SUBGROUP=true`, subgroup
  32/32 (`probe-subgroup.log`) — but Naga 31 rejects
  `enable subgroups;` ("not yet implemented", wgpu#5555;
  `test-gemv1-v3subgroup.log`). The subgroup variant is
  therefore unusable through wgpu 31; shipped gemv1
  kernels use shared-memory tree reduction (gemv2
  precedent). A conditional SUBGROUP device-feature
  request added during the spike was reverted after
  panel review (no consumer); production device creation
  requests `Features::empty()` exactly as before.
- Kernels: `gemv1_{q4_k,q5_k,q6_k}.wgsl` (gemv2 unpack
  math verbatim; only the work mapping changed),
  generated from the gemv2 sources by a script kept in
  the evidence dir (`gen_gemv1.py`, ephemeral — shader
  headers record the parameters). Spike-only optional
  pipelines + `record_gemv1` on the ADR 0015
  `DeviceChain` (same chain-local Q8_K activation path)
  + sync `matvec_gemv1` wrapper; Part A2 in
  `gpu_device_spike.rs` re-runs the identical 151-tensor
  chain (exactly 518,934,528 B, one submit/rep, record
  split printed). Production routing unchanged.
- Bounded sweep (release smokes, reps 5/warmup 1; one
  debug-build run discarded and labeled in MANIFEST):
  WG64·ROWS2·tree (the literal llama rm_kq=2 shape)
  18.075 ms/token; WG128·ROWS4·tree 22.593 (discarded);
  WG64·ROWS8·tree 16.178 → final config. Subgroup
  variant blocked at compile (above).
- Correctness (hard-fail): gemv1 vs CPU `quant::dot_row`
  on the largest tensor per dtype (cosine 0.999991-
  0.999992, rel-RMS 3.9e-3-4.2e-3 — Q8_K activation
  quantization delta) and vs sync gemv2 (1.000000);
  GPU-gated tests `gemv1_matches_cpu` (incl. cols=2048
  case exercising blocks_per_row > GROUPS) and
  `gemv1_rows_per_wg_matches_shaders` (Rust↔WGSL const
  linkage incl. `@workgroup_size(64)`).

## Results

Final config (WG64 · ROWS 8 · GROUPS 4 · tree), ten full
runs (reps 7/warmup 3: three finals + fix rounds +
orchestrator verifies): **gemv1 13.392-18.496 ms/token
(28.1-38.8 GB/s)**, record 0.92-1.35 ms — every run
≥1.79× the ≤7.5 ms kill line (best single run 13.392 =
1.79×). Same-run deltas vs gemv2 across those ten runs:
+2.0%..+28.1% (+ = gemv1 faster; release smoke variants
-10.8%..+14.2%) — variants are not separated beyond the
same-config spread (13.39-18.50 ms/token), and Part A2
always runs after Part A (clock warm-up may bias toward
gemv1). Logs + provenance:
`/var/tmp/opencode/p4-b3-spike/` (MANIFEST.txt maps
every artifact; gate OK 3/3, 143 tests).

## Decision

**Stage b3-1 KILL: llama's row mapping without subgroup
ops buys only same-run noise-level gains in WGSL — the
2.3× needed (best 13.392 vs 7.5) is not there.** The
remaining gap attribution is deliberately not claimed:
record time is measured and small (≤1.35 ms, ~305
code-derived dispatches/rep), so the chain time is
GPU-execution-bound, but dispatch-vs-streaming overhead
was not isolated by these logs. Two structural facts do
stand: (1) the subgroup reduction llama relies on is
unavailable through Naga 31 despite adapter support;
(2) attention alone (27.0 ms, ADR 0015 Part C) exceeds
the entire 10 ms/token PASS budget, so no GEMV-only
result — even a hypothetical pass — could close P4
without an attention rewrite as well. Production
routing is unchanged (one production-visible init
detail: gemv1 optional-pipeline errors are filtered
from the uncaptured-error sink after a best-effort
poll; gemv2/gdn/quantize optional pipelines retain the
pre-existing exposure, panel-reviewed). Panel: round 1
R1/R2 APPROVE_WITH_NOTES, Q1/Q2 CHANGES_REQUESTED
(non-blocking) → four fix rounds (SUBGROUP revert,
sink poll/filter, linkage + cols=2048 tests, prose
corrections to recomputed ranges) → Q1 APPROVED, Q2
APPROVED (final rerun), fresh APPROVE / APPROVE_WITH_NOTES;
zero unresolved blockers.

## Consequences / next decision for the founder

Pick one before any second gated perf attempt:

1. **(c) renegotiate** the ≥100 tok/s @2k target/scope
   (founder-owned north-star metric, `docs/NORTH-STAR.md:50`)
   — schedule grounds strengthened: three kernel
   structures (wgpu batch gemv2, CUDA warp-per-row,
   wgpu single-token gemv1) now miss the decode-shaped
   line, and the subgroup lever is blocked in Naga 31.
2. **(b3-2) attention-rewrite spike** — necessary under
   any path (27.0 ms vs a ≤~1.2 ms budget share) but
   **not sufficient alone**: even a free GEMV cannot
   pass with today's GEMV chain at 13.4+ ms. Only worth
   picking paired with a GEMV lever (below).
3. **(d) subgroup-capable stack spike** — raw Vulkan
   (ash) or a Naga/wgpu version that accepts
   `enable subgroups`, i.e. leaving the pure-wgpu
   contract for a native Vulkan spike path (needs the
   founder-owned `docs/NORTH-STAR.md:32` "no CUDA-only /
  one portable (wgpu) path" clarification). Llama's
   134 tok/s (ADR 0014) is the evidence this class of
   stack can reach the line; wgpu-as-is, on this
   evidence, cannot with mapping changes alone.

Deferred: production device-resident decode graph,
host-op removal, this engine's TTFT@2k, in-repo
provenance for the generated gemv1 shaders.
