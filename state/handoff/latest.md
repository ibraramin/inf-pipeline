# Session handoff — 2026-12-09 (Session 14, P4 a3 gemv2 tuning / ADR 0012)

## Objective

Founder P4 perf decision execution: the founder picked option
(a3) gemv2 tuning round from ADR 0011 §Consequences — a bounded
kernel-tuning round to ≤7.5 ms/token byte-weighted GEMV
(≥69 GB/s over quantized bytes incl. Q4_K), with the kill
criterion stated before measurement (failure → (b) cudarc vs
(c) renegotiate). No device-resident redesign commitment, no
second gated perf attempt, no P5 GPU claim, no TTFT claim.

## Phase

**P4: perf item still OPEN, failure #1 stands; (a3) kill
criterion FIRED.** Tuned gemv2 reaches median 8.38 ms/token
byte-weighted (61.9 GB/s) — the ≤7.5 ms target is unattainable
with this kernel structure on the 3050M (`docs/adr/0012-p4-a3-tuning-kill.md`).
Working tree: `/home/shafin/Opencode/Inf-Pipeline-Fixed` (never
the stale `Inf-Pipeline/` sibling). Alignment audit counter 3 at
start (not due), now 4. NORTH-STAR.md untouched (founder-owned).

## Decisions made

- **Founder pick (a3)** at the Session 14 approval gate. Weakest
  assumption stated at the gate: 64-token batch GB/s may not
  translate to single-token decode of ~250 small projections —
  confirmed by measurement (small-projection sync 16–32 GB/s).
- **Bounded sweep ≈10 configs + repeats** (WG 32/64/128 ×
  ROWS 4/8/16; packed scales; integer dot; vec4 dm/sw; direct Q6
  loads; ROWS=12 final): baseline 9.58 ms → final median
  **8.38 ms/token (61.9 GB/s)**, best run 8.15 ms (63.7),
  orchestrator reruns on final files 8.49–8.51 ms, cosine
  1.000000 in every retained run. Q4_K best observed 55.89 GB/s
  (final-config runs 53.08–55.80; orchestrator reruns
  50.98–52.58), never near 69. A "fast f16 decode"
  variant failed at cosine 0.108, was root-caused and discarded;
  the failure is persisted in the logs, not hidden.
- **Census (read-only explorer lane):** 288 sequential blocking
  GDN head-steps/token (18 recurrent of 24 layers × 16 heads,
  `arch/qwen35.rs:1147-1164`, `wgpu_backend.rs:1659-1727`)
  ≈93.9 ms/token at the S12 rate; ≈542 blocking
  submit+readbacks/token (fresh staging per readback,
  `wgpu_backend.rs:132-169`; only weights/KV/GDN-state/scores
  persistent); host-resident embedding dequant, per-head QK
  norms, GDN conv/SiLU/L2/gates/gated-RMSNorm, residuals, FFN
  activation, sampling (`backend/mod.rs:13-15`); attention@2k
  ≈50.3 MB/token unique KV reads (FP32, estimate — up to
  192 MiB logical via GQA×4; kernel efficiency unmeasured;
  S12 @127 used head_dim 128 vs production 256); TTFT@2k
  unmeasured (no timing code; GPU prefill token-by-token).
- **gemv2 retained spike-only at tuned final config** (WG64 ·
  ROWS 12 · packed scales · integer dot · vec4 dm/sw · direct Q6
  loads); production `matvec`/`matvec_multi` routing
  bit-unchanged (const change unread on the production path,
  non-fatal optional init preserved).

## Verification

| Claim | Command | Observed |
|---|---|---|
| Sweep runs 00–16 (fixer, serial GPU) | `cargo run --release --example gpu_gemv_spike -- --model models/Qwen3.5-0.8B-Q4_K_M.gguf --tokens 64 --sync-reps 12 --batch-reps 5 --per-dtype` per config | Baseline 9.584 ms → final-config runs 8.148–8.610 ms, median 8.377; cosine 1.000000 retained / 0.108 discarded decodefast — `/var/tmp/opencode/p4-a3-spike/{00..16}-*.txt` |
| Orchestrator reruns, final files | same command (r1/r2 pre-fix, r3 post-fix) | r1 8.512 ms, r2 8.490 ms, r3 ≈8.55 ms quantized-only; Q4_K 50.98/52.32/52.58 GB/s, cosine 1.000000 — `orchestrator-r{1,2}.txt`, `orchestrator-r3-postfix.txt` |
| Byte-weighted recompute | `python3 weighted.py` over persisted logs + independent recompute | Per-run: final five 8.148/8.307/8.377/8.490/8.610 ms → median 8.38 ms = 61.9 GB/s over 518,934,528 B; target ≤7.5 ms = 69.2 GB/s — `weighted-check.txt` |
| Small-shape sync rates | extracted from final-config logs | embed Q6_K sync 82.5–87.6 GB/s; attn_qkv Q5_K sync 18.4–31.5; attn_q Q4_K sync 15.8–20.6 (vs batch 51–64) — `small-shape-sync.txt` |
| Census | read-only code inventory (explorer lane) | 288 GDN steps/token (`qwen35.rs:1147-1164`); ~542 blocking readbacks/token (fresh staging `wgpu_backend.rs:132-169`); attention@2k 6×2×256×2048×4×2 = 50.3 MB estimate; TTFT@2k: no measurement exists |
| Hardened gemv2 test | `INF_REQUIRE_GPU=1 cargo test -p inf-engine gemv2_matches_cpu` | 1 passed (8 cases incl. rows=36 multiple-of-12 + n_tokens=1; cosine >0.99999 + <1% relative-amplitude assert) |
| Workspace tests, GPU really runs | `INF_REQUIRE_GPU=1 INF_THREADS=4 cargo test --workspace` (provenance rerun, see below) | 139 passed — `task-gate-final.txt` (header: timestamp, HEAD, crates-code diff sha256, git status) |
| Format / lints | `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings` in same gate | PASS (gate OK) |
| Scope / production unchanged | `git diff --stat`, `git status --short`; persisted at gate time | 3 gemv2 shaders + 1 const line + test hardening in `wgpu_backend.rs`; no Cargo changes; NORTH-STAR diff empty; no cudarc/CUDA in code diff; sibling `Inf-Pipeline/` HEAD still a71c0fb |

| Review panel | 2 reviewers + 2 requirements lanes (parallel, disjoint focuses) | Round 1: R1 APPROVED, R2 APPROVE; Q1 CHANGES_REQUESTED (small-shape latency missing from written record), Q2 CHANGES_REQUESTED (gate provenance header; Q4_K plateau wording). Fixes: sync-rate reporting added (ADR 0012/BENCHMARKS), Q4_K/Q6 per-run ranges corrected, census 18-of-24 clarified, stale 8-rows comment fixed, test hardened, Q6 OOB comment corrected, provenance-bound gate rerun (OK 4/4, 139 tests). Reruns: R1 APPROVE, Q1 APPROVED, Q2 APPROVED (all round-1 findings closed by recompute), fresh APPROVE. Post-panel docs-only precision fixes (BENCHMARKS sweep wording; r3 in orchestrator range) scoped-confirmed by final fresh lane. Zero unresolved blockers. |

Parity/perf-check/dump_layers correctly not run (Q2-verified):
production routing untouched by spike-only edits, so no
per-layer or ratio claim arises. No screenshot gate applies:
no user-facing visual surface changed (kernel spike + docs only).

## Risks and blockers

- **Founder P4 perf pick pending** ((b) cudarc ADR+spike vs
  (c) renegotiate, per ADR 0012) — blocks closing P4 and any
  second gated attempt / P5 GPU claim, not other work.
- At 8.4 ms GEMV-only (batch-equivalent) a device-resident
  redesign leaves ≤1.6 ms for attention@2k (est. ~1 ms at GEMV
  rates, unmeasured as a kernel) + batched GDN + host ops —
  census gives no reason it fits; small-projection sync rates
  (16–32 GB/s) worsen single-token decode further.
- Carried: schedule re-estimate P5–P10 still owed (S14 of ~18
  nominal); embedding fetch before P6; AVX-512/NEON hardware;
  DX12 untested; GPU KV 8192 cap; TTFT@2k unmeasured.

## Uncommitted files

- Code + docs committed at EOL (see git log after this session);
  evidence logs under `/var/tmp/opencode/p4-a3-spike/` (not in repo).

## Next actions

1. **Founder P4 perf pick** — (b) cudarc ADR+spike vs
   (c) renegotiate (`docs/adr/0012-p4-a3-tuning-kill.md`
   §Consequences). Required before any second perf-gate attempt.
2. P5 (server/integration) may proceed on CPU parity evidence; it
   must not claim the ≥100 tok/s GPU gate.
3. Fetch Qwen3-Embedding-0.6B before P6; schedule re-estimate.

## Signposts for the next session

- Plan: `docs/plans/0001-roadmap.md` → **P4** (Session 14 a3 note);
  spec `docs/specs/0001-product-spec.md` §4/§6
- Gates/ADR: `docs/adr/0012-p4-a3-tuning-kill.md`,
  `docs/adr/0011-p4-gemv2-spike.md`, `docs/adr/0010-p4-perf-spike.md`,
  `docs/parity/p4b-b-gate.md` (failure #1), `docs/BENCHMARKS.md`
  → P4 a3 section
- Read first: `state/session-state.json`, this file,
  `docs/activeContext.md`
- Evidence: `/var/tmp/opencode/p4-a3-spike/`
  (`00..16` sweep logs, `weighted-check.txt`,
  `small-shape-sync.txt`, `orchestrator-r{1,2,3-postfix}.txt`,
  `task-gate-final.txt`)
- Gates to run: `INF_REQUIRE_GPU=1 cargo test --workspace` (139),
  `cargo fmt --all -- --check`,
  `cargo clippy --workspace --all-targets -- -D warnings`
