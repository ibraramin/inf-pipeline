# Session handoff — 2026-12-09 (Session 15, P4 cudarc spike / ADR 0013)

## Objective

Founder P4 perf decision execution, pick (b) from ADR 0012: a
cudarc ADR + spike carrying the same pre-stated byte-weighted
GEMV ≤7.5 ms/token milestone (≥69 GB/s over 518,934,528
quantized bytes/token incl. Q4_K) before any redesign
commitment. No production backend, no second gated perf
attempt, no P5 GPU claim, no TTFT claim.

## Phase

**P4: perf item still OPEN, failure #1 stands; (b) spike
milestone NOT met.** Direct CUDA GEMV reaches byte-weighted
median 8.42 ms/token (61.7 GB/s) — the same plateau as tuned
wgpu gemv2 (ADR 0012: 8.38 ms, 61.9 GB/s) within noise
(`docs/adr/0013-p4-cudarc-spike.md`). Working tree:
`/home/shafin/Opencode/Inf-Pipeline-Fixed`. Alignment audit
counter 4 at start (not due), now 5. NORTH-STAR.md untouched
(founder-owned).

## Decisions made

- **Founder pick (b)** at the Session 15 approval gate;
  **toolkit gate**: user-local pip venv
  (`nvidia-cuda-nvrtc-cu12==12.9.86`, `/var/tmp/opencode/p4-cudarc/venv`)
  approved over pacman `cuda` (2.72 GiB, sudo). The nvcc wheel
  was tried first and rejected (ships only `ptxas`); NVRTC
  runtime compilation via cudarc is the compiler. Weakest
  assumption stated at the gate: CUDA GEMV beating wgpu enough
  in either stack — not borne out (both plateau ≈62 GB/s).
- **Bounded sweep: 10 configurations, 11 measurements.**
  Naive thread-per-element 36.30 ms and shared-scale hoist
  36.96 ms (smoke, discarded); warp-per-row redesign 10.25 ms
  (smoke); +unroll 4 9.14 ms; block 128/512 smoke 8.40/8.27 ms;
  cache hints (`__ldcs`/`__ldg`) adopted; unroll 2 (8.99 ms)
  and Q6_K u32 path (8.67 ms) discarded. Final config
  (warp-per-row · unroll 4 · cache hints · Q6_K u16 assembly ·
  block 512), five full runs (full2-cachehints, final1–4):
  **8.17–8.62 ms/token, median 8.42 ms (61.7 GB/s)**;
  per-dtype Q6_K 60.2–61.7, Q5_K 59.9–62.1, Q4_K 59.1–68.6
  GB/s; byte-weighted sync 9.79–10.39 ms. Cosine vs CPU
  `dot_row` printed 1.000000 in every run.
- **cudarc retained spike-only** behind the optional
  `cuda-spike` feature (`cudarc = "=0.19.10"`,
  std/driver/nvrtc/cuda-12090/fallback-dynamic-loading);
  default builds never compile/link it (example
  `required-features`); production CPU/wgpu routing unchanged.

## Verification

| Claim | Command | Observed |
|---|---|---|
| Sweep configs (smoke + full ablations) | `LD_LIBRARY_PATH=<venv nvrtc lib> cargo run --release --features cuda-spike --example cuda_gemv_spike -- --model models/Qwen3.5-0.8B-Q4_K_M.gguf --per-dtype [--tokens 8 --batch-reps 2 --sync-reps 3 \| --tokens 64 --batch-reps 5 --sync-reps 12] [--block-dim N]` | 11 measurements 36.30 → 8.27 ms weighted; cosine 1.000000 — `/var/tmp/opencode/p4-cudarc-spike/{smoke1..6,full1..4}*.txt` |
| Final-config verdict runs (5) | same, tokens=64 batch 5 sync 12 block 512 | 8.174/8.400/8.415/8.490/8.619 ms → median 8.42 ms (61.7 GB/s); sync 9.79–10.39 ms — `full2-cachehints-block512.txt`, `final{1,2,3}.txt`, `final4-postfix.txt` |
| Hardened-gate corroboration (post-panel fix) | same, final files | batch_cosine=1.000000 + RMS-amplitude gate pass all tensors; 8.407 ms — `final5-hardened.txt` |
| Workspace tests, GPU really runs | `INF_REQUIRE_GPU=1 INF_THREADS=4 cargo test --workspace` (in task gate) | 139 passed — `task-gate-final.txt` (header: timestamp, HEAD 1298b6d, status, diff+file sha256; gate OK 4/4) |
| Format / lints | `cargo fmt --all -- --check`; `cargo clippy --workspace --all-targets -- -D warnings`; `cargo clippy -p inf-engine --all-targets --features cuda-spike -- -D warnings` (in task gate) | PASS ×3 |
| Scope / production unchanged | `git status --short` / `git diff --stat` at gate time; grep cudarc in `crates/*/src` | 5 tracked files (CHANGELOG, Cargo.lock, engine Cargo.toml, BENCHMARKS, roadmap) + 3 new (spike .rs/.cu, ADR 0013); no `src/` or NORTH-STAR changes; sibling `Inf-Pipeline/` untouched |

| Review panel | 2 reviewers + 2 requirements lanes (parallel, disjoint focuses) | Round 1: R1 APPROVE, R2 APPROVE_WITH_NOTES, Q1 APPROVED, Q2 APPROVED. Fixes: spike batch-token + RMS-amplitude hardening, `--tokens ≤65535`/i32 guards; ADR/BENCHMARKS/CHANGELOG precision (10-config count, feature surface, five files itemized, median note, libnvrtc deferral); gate regenerated OK 4/4. Reruns: R1 CONFIRMED, Q2 CONFIRMED, fresh APPROVE. Zero unresolved blockers; ≥1 APPROVE per family. Residual non-blocking note: fresh lane called ADR's "median from unrounded values" not byte-reproducible from printed weighted lines; Q2 recompute from printed per-dtype rates gives 8.4156 → 8.42 ms, so left as-is. |

Parity/perf-check correctly not run (Q1/Q2-verified): production
routing untouched by the spike-only feature, so no per-layer or
ratio claim arises. No screenshot gate applies: no user-facing
visual surface changed (kernel spike + docs only).

## Risks and blockers

- **Founder P4 perf next pick pending** ((c) renegotiate vs
  (b2) deeper CUDA redesign, per ADR 0013) — blocks closing
  P4 and any second gated attempt / P5 GPU claim, not other work.
- Two independent stacks (wgpu gemv2, direct CUDA) plateau at
  ≈62 GB/s byte-weighted — evidence suggests ≤7.5 ms GEMV-only
  is unattainable on the 3050M with straightforward GEMV
  structures; a deeper redesign remains unproven against the
  same line, with the ADR 0012 census costs still on top.
- Carried: schedule re-estimate P5–P10 still owed (S15 of ~18
  nominal); embedding fetch before P6; AVX-512/NEON hardware;
  DX12 untested; GPU KV 8192 cap; TTFT@2k unmeasured.

## Uncommitted files

- Code + docs committed at EOL (see git log after this session);
  evidence logs under `/var/tmp/opencode/p4-cudarc-spike/`,
  venv under `/var/tmp/opencode/p4-cudarc/` (not in repo).

## Next actions

1. **Founder P4 perf next pick** — (c) renegotiate ≥100 tok/s
   @2k (orchestrator recommendation) vs (b2) deeper CUDA
   redesign commitment (`docs/adr/0013-p4-cudarc-spike.md`
   §Consequences). Required before any second perf-gate attempt.
2. P5 (server/integration) may proceed on CPU parity evidence;
   it must not claim the ≥100 tok/s GPU gate.
3. Fetch Qwen3-Embedding-0.6B before P6; schedule re-estimate.

## Signposts for the next session

- Plan: `docs/plans/0001-roadmap.md` → **P4** (Session 15
  cudarc-spike note); spec `docs/specs/0001-product-spec.md` §4/§6
- Gates/ADR: `docs/adr/0013-p4-cudarc-spike.md`,
  `docs/adr/0012-p4-a3-tuning-kill.md`,
  `docs/adr/0011-p4-gemv2-spike.md`, `docs/parity/p4b-b-gate.md`
  (failure #1), `docs/BENCHMARKS.md` → P4 cudarc spike section
- Read first: `state/session-state.json`, this file,
  `docs/activeContext.md`
- Evidence: `/var/tmp/opencode/p4-cudarc-spike/`
  (smoke/full/final logs, `final5-hardened.txt`,
  `task-gate-final.txt`); venv `/var/tmp/opencode/p4-cudarc/venv`
- Gates to run: `INF_REQUIRE_GPU=1 cargo test --workspace` (139),
  `cargo fmt --all -- --check`,
  `cargo clippy --workspace --all-targets -- -D warnings`,
  spike rerun needs `LD_LIBRARY_PATH=<venv>/lib/python3.14/site-packages/nvidia/cuda_nvrtc/lib cargo run --release --features cuda-spike --example cuda_gemv_spike -- --model models/Qwen3.5-0.8B-Q4_K_M.gguf --per-dtype --tokens 64 --batch-reps 5 --sync-reps 12`
