# Session handoff — 2026-12-10 (Session 17, P4 (b3) Stage-1 gemv1 spike)

## Objective

Founder P4 perf decision execution after ADR 0015:
(b3) single-token-shaped WGSL kernel spike, GEMV-first
stage approved at the gate (attention Stage-2 gated on a
GEMV pass, not executed), against the unmoved pre-stated
≤7.5 ms/token byte-weighted kill line in the identical
ADR 0015 Part A chain harness. No production backend,
no second gated perf attempt, no P5 GPU claim, no TTFT
claim for this engine.

## Phase

**P4: perf item still OPEN, failure #1 stands; (b3)
Stage-1 milestone KILLed.** Llama-pattern single-token
kernels reach 13.392–18.496 ms/token in decode shape —
every full run ≥1.79× the kill line; the subgroup
reduction llama relies on is blocked by Naga 31
(`enable subgroups;` not implemented) despite adapter
support. Working tree:
`/home/shafin/Opencode/Inf-Pipeline-Fixed`. Alignment
audit counter 6 at start (not due), now 7. NORTH-STAR.md
untouched (founder-owned). Note: this burst continued
in the Session 16 session at founder instruction
("start the next session's workburst here").

## Decisions made

- **Founder pick (b3)** at the ADR 0015 re-pick gate
  (question tool, Session 16→17 continuation);
  **approved form**: Stage-1 GEMV kernels first vs the
  same ≤7.5 ms line, attention Stage-2 only on a pass.
  Weakest assumption stated at the gate: llama's
  single-token mapping transfers to WGSL limits — partly
  falsified (below).
- **Research findings driving design**: llama Vulkan
  `mul_mat_vec` K-quants use 16 threads/superblock with
  block-group stride, subgroup-16 workgroups (NUM_ROWS=2
  on NVIDIA), vec4 activations, subgroupAdd reduction.
  Measured here: adapter `SUBGROUP=true` 32/32
  (`probe-subgroup.log`), but Naga 31 rejects
  `enable subgroups;` (`test-gemv1-v3subgroup.log`,
  wgpu#5555) → shipped kernels use shared-memory tree
  reduction (gemv2 precedent). A conditional SUBGROUP
  device-feature request added during the spike was
  **reverted in panel fixes**; production device
  creation requests `Features::empty()` as before.
- **Bounded sweep** (release smokes reps5/warmup1; one
  debug-build run discarded and labeled): WG64·ROWS2·tree
  (literal llama shape) 18.075 ms/token; WG128·ROWS4·tree
  22.593 discarded; WG64·ROWS8·tree 16.178 → final config
  (WG64·ROWS8·GROUPS4·tree; shaders generated from gemv2
  sources, generator ephemeral in evidence dir).
  **Ten full runs** (identical 151-tensor chain, exactly
  518,934,528 B, record split): **gemv1 13.392–18.496
  ms/token (28.1–38.8 GB/s), record 0.92–1.35 ms —
  every run ≥1.79× the kill line.** Same-run deltas vs
  gemv2 +2.0..+28.1% over those ten runs (smoke release
  variants −10.8..+14.2%), indistinguishable within the
  13.39–18.50 same-config spread. Correctness: CPU
  `dot_row` anchors cosine 0.999991–2 (rel-RMS
  3.9e-3–4.2e-3), sync anchors 1.000000; new tests
  `gemv1_matches_cpu` (incl. cols=2048) +
  `gemv1_rows_per_wg_matches_shaders`.
  Production routing unchanged; init sink poll/filter
  scoped to gemv1 optional pipelines (panel-reviewed;
  older optional pipelines retain the pre-existing
  exposure, documented in code).

## Verification

| Claim | Command | Observed |
|---|---|---|
| Sweep variants (smoke) | `cargo run [--release] -p inf-engine --example gpu_device_spike -- --model models/Qwen3.5-0.8B-Q4_K_M.gguf --reps 5 --warmup 1` per variant (MANIFEST-mapped) | WG64·ROWS2-rel 18.075, WG128·ROWS4 22.593 discarded, WG64·ROWS8 16.178 ms/token; debug artifact 122.924 discarded+labeled — `/var/tmp/opencode/p4-b3-spike/smoke-*.log` + `MANIFEST.txt` |
| Subgroup availability + blocker | adapter probe test; subgroup shader test | `SUBGROUP=true min=max=32` (probe-subgroup.log); Naga rejects `enable subgroups;` (test-gemv1-v3subgroup.log) |
| Final-config verdict runs (10 full) | same, `--release --reps 7 --warmup 3` | gemv1 13.392–18.496 ms/token, all fail ≥1.79×; record 0.92–1.35 ms — `final-run{1,2,3}.log`, `fix{,2,3}-run.log`, `orchestrator-verify{,2,3,4}.log` |
| Workspace tests, GPU really runs | `INF_REQUIRE_GPU=1 cargo test --workspace` (in task gate) | 143 passed — `task-gate-final5.txt` (gate OK 3/3) |
| Format / lints | `cargo fmt --all -- --check`; `cargo clippy --workspace --all-targets -- -D warnings` (in task gate) | PASS ×3 |
| Scope / production unchanged | `git status --short` / diff stat at gate time; grep SUBGROUP in src | 2 modified (wgpu_backend.rs, gpu_device_spike.rs) + 3 new gemv1 shaders; required_features empty restored; production matvec still Production kind; no arch/trait/Cargo/NORTH-STAR changes |

| Review panel | 2 reviewers + 2 requirements lanes (parallel, disjoint focuses), 4 fix rounds + reruns | Round 1: R1/R2 APPROVE_WITH_NOTES, Q1/Q2 CHANGES_REQUESTED (non-blocking). Fixes: SUBGROUP revert, init sink poll/filter, linkage test + @workgroup_size pin, cols=2048 case, CPU anchors already present, prose corrected to recomputed ranges (ratios full 1.79–2.47× / smoke 2.16–3.01×; deltas scoped to ten MANIFEST runs +2.0..+28.1%), MANIFEST completed + mechanically verified, dual projected labels. Reruns: Q1 APPROVED, Q2 APPROVED (final), fresh APPROVE + APPROVE_WITH_NOTES. Zero unresolved blockers; ≥1 APPROVE per family. Residual non-blocking notes: sink filter name-based/best-effort (late delivery unverified; other optional pipelines exposed), spike caches unbounded, generated-shader generator ephemeral, find_const first-occurrence caveat. |

Parity/perf-check correctly not run (same verified
pattern as ADR 0013/0015): production routing untouched
by the spike-only API. No screenshot gate applies: no
user-facing visual surface changed.

## Risks and blockers

- **P4 perf pick DECIDED (c) renegotiate** 2026-12-10
  (founder-delegated; see Next actions) — execution
  (founder NORTH-STAR edit + ADR 0017) pending next
  session; until it lands, failure #1 stands and no
  P5 GPU claim, though other work is unblocked.
- Three kernel structures now miss decode-shaped lines
  (batch gemv2, CUDA warp-per-row, single-token gemv1);
  the subgroup lever is blocked in Naga 31; attention
  alone (27.0 ms) exceeds the entire 10 ms/token budget,
  so (b3-2) attention-only cannot pass without a GEMV
  lever. (d) leaves the pure-wgpu contract (north-star
  clarification needed, founder-owned).
- Carried: schedule re-estimate P5–P10 still owed (S17
  of ~18 nominal; realistic remaining 14–19 sessions
  via (c), 18–26 via kernel paths — see roadmap talk);
  embedding fetch before P6; AVX-512/NEON hardware;
  DX12 untested; GPU KV 8192 cap; this engine TTFT@2k
  unmeasured.

## Uncommitted files

- Code + docs committed at EOL (see git log after this
  session); evidence under `/var/tmp/opencode/p4-b3-spike/`
  (MANIFEST.txt maps all 33 artifacts), comparator +
  device-spike dirs from Sessions 16.

## Next actions

1. **P4 closeout via (c) — DECIDED 2026-12-10**
   (founder delegated the ADR 0016 pick to the
   orchestrator; recorded in `session-state.json`
   decisions). Next session: (1) founder applies the
   `NORTH-STAR.md:50` edit (target → "stretch:
   ≥100 tok/s (not a v1.0 gate; ADR 0017)"); (2) ADR 0017
   closes P4 on parity+VRAM, failure #1 retained;
   (3) roadmap/BENCHMARKS/CHANGELOG/state updates,
   task gate + panel, commit. (d) native-Vulkan =
   deferred stretch, recorded not dropped.
2. P5 (server/integration) may proceed on CPU parity
   evidence; it must not claim the ≥100 tok/s GPU gate.
3. Fetch Qwen3-Embedding-0.6B before P6; schedule
   re-estimate.

## Signposts for the next session

- Plan: `docs/plans/0001-roadmap.md` → **P4** (Session 17
  b3 note); spec `docs/specs/0001-product-spec.md` §4/§6
- Gates/ADR: `docs/adr/0016-p4-b3-gemv1-kill.md`,
  `docs/adr/0015-p4-device-spike-kill.md`,
  `docs/adr/0014-p4-llama-vulkan-comparator.md`,
  `docs/parity/p4b-b-gate.md` (failure #1),
  `docs/BENCHMARKS.md` → P4 (b3) section
- Read first: `state/session-state.json`, this file,
  `docs/activeContext.md`
- Evidence: `/var/tmp/opencode/p4-b3-spike/` (MANIFEST.txt
  first — maps sweep/finals/fix/verify logs, subgroup
  probe + Naga rejection, task-gate-final5 OK 3/3 143)
- Gates to run: `INF_REQUIRE_GPU=1 cargo test --workspace`
  (143), `cargo fmt --all -- --check`,
  `cargo clippy --workspace --all-targets -- -D warnings`,
  spike rerun (Part A2 verdict_gemv1): `cargo run --release -p inf-engine --example gpu_device_spike -- --model models/Qwen3.5-0.8B-Q4_K_M.gguf --reps 7 --warmup 3`
