# Session handoff — 2026-12-09 (Session 12, P4 perf spike / ADR 0010)

## Objective

Founder P4 perf decision execution: the founder picked option (a)
wgpu sync-removal redesign in spike-first form — run the bounded
sync-vs-batched ablation under the pre-agreed kill criterion
(projected sync-removal upper bound < 100 tok/s ⇒ reject the
redesign as scoped) before committing to the architectural redesign
or triggering the cudarc fallback. No P5 GPU claim, no unchanged
perf-gate re-run.

## Phase

**P4: perf item still OPEN, failure #1 stands.** Spike verdict:
kill criterion fired — sync-removal-only redesign rejected
(`docs/adr/0010-p4-perf-spike.md`). This spike was a measurement,
not a second gated attempt. Working tree:
`/home/shafin/Opencode/Inf-Pipeline-Fixed` (never the stale
`Inf-Pipeline/` sibling). Alignment audit counter 1 at start
(not due), now 2. NORTH-STAR.md untouched (founder-owned).

## Decisions made

- **Founder pick (a) spike-first** — recorded in ADR 0010 with the
  kill criterion stated before measurement (upper-bound projection
  via batched `matvec_multi` rate × tensor bytes/token).
- **Kill criterion fired:** projected upper bound 14.9 tok/s median (r1 15.0, r2 14.9)
  (Qwen3.5-0.8B Q4_K_M; two runs agree), 31.5 on Qwen3-0.6B.
  Batched GEMV ≈ sync GEMV per token (7.7–11.1 GB/s effective on Qwen3.5 tensors vs
  ≥52 GB/s needed for 100 tok/s at 521,555,200 tensor bytes/token):
  GEMV is kernel-throughput-bound, not readback-bound.
- **Non-GEMV census:** rmsnorm1024 0.062 ms, rope 0.062 ms,
  attention_decode@127 0.205 ms, GDN step/head 0.326 ms. GDN
  per-head steps ≈94 ms/token (18 GDN layers × 16 value heads,
  `qwen35.rs` loop at 1147–1165) are the largest sync share today,
  but sync removal still leaves the GEMV bound.
- **Next pick is the founder's again** (ADR 0010): (b) cudarc
  fallback ADR+spike vs (a2) wgpu GEMV kernel-rewrite spike vs
  (c) renegotiate. Neither kernel path is proven against the
  ≥52 GB/s criterion yet.

## Verification

| Claim | Command | Observed |
|---|---|---|
| Spike runs (r1) | `cargo run --release --example gpu_sync_spike -- --model models/Qwen3.5-0.8B-Q4_K_M.gguf --tokens 64 --sync-reps 12 --batch-reps 3` | embed Q6_K sync 18.238 ms / batched-token 18.775 ms (21.3 tok/s proj.); attn_qkv Q5_K 0.640 / 0.556 (14.9); median **15.0** (run 1) — `/var/tmp/opencode/p4-spike/gpu-sync-spike.txt` |
| Spike runs (r2 + ops census) | same, `--tokens 128 --sync-reps 20 --batch-reps 5 --ops-bench` | median 14.9 tok/s (run 2; run1 15.0 — stable); ops census rmsnorm 0.062 / rope 0.062 / attention@127 0.205 / gdn_step 0.326 ms — `gpu-sync-spike-r2.txt` |
| Corroboration (dense model) | same example on `models/Qwen3-0.6B-Q4_K_M.gguf` | median projected upper 31.5 tok/s, cosine 1.000000 — `gpu-sync-spike-qwen3.txt` |
| Batched path is really batched | code read: `WgpuBackend::matvec_multi` → `gemv_batched`, one `queue.submit` + one `read_f32_buffer` (`wgpu_backend.rs:864-878, 792-794`) | confirmed; spike comparison is valid |
| Baseline decode unchanged | `./target/release/inf run --backend wgpu … --max-tokens 128 --seed 42` (Qwen3.5-0.8B Q4_K_M) | 4.79 tok/s single run — `decode.stderr` (S11 gated median 4.80 stands) |
| Workspace tests, GPU really runs | `INF_REQUIRE_GPU=1 INF_THREADS=4 cargo test --workspace` | 138 passed (130 lib + 3 + 2 + 3), 0 failed, 3 ignored — `workspace-tests-summary.txt` |
| Format / lints / task gate | `scripts/gates/task-gate.sh "cargo fmt --all -- --check" "cargo clippy --workspace --all-targets -- -D warnings" "python3 -m json.tool state/session-state.json > /dev/null" "INF_REQUIRE_GPU=1 INF_THREADS=4 cargo test --workspace"` | task gate OK (4/4 per-command PASS) — `task-gate-full.txt`; `fmt.txt` empty exit 0, `clippy.txt` Finished exit 0 |
| State JSON valid; scope | `python3 -m json.tool state/session-state.json`; `git diff --stat` | OK; counters sessions_completed=12, audit=2 — `state-json-check.txt`; diff = example+docs/state only, NORTH-STAR 0 lines, `crates/*/src/` 0 lines — `git-diff-stat.txt` (code-read claim verified at `wgpu_backend.rs:864-878, 792-794`) |

| Review panel | 2 reviewers + 2 requirements lanes + fresh confirmation (parallel, disjoint focuses) | R1 APPROVE, R2 APPROVED, Q1 APPROVED, Q2 CHANGES_REQUESTED (evidence hygiene) → fixes → Q2 APPROVED, fresh lane APPROVED (+ GB/s wording nitpick → tightened → confirmed resolved); zero unresolved blockers |

No screenshot gate applies: no user-facing visual surface changed
(example + docs only; no production code changed).

## Risks and blockers

- **Founder P4 perf pick pending** (b cudarc ADR+spike vs a2 wgpu
  kernel-rewrite spike vs c renegotiate) — blocks closing P4 and any
  second gated attempt / P5 GPU claim, not other work.
- Any GPU path must prove ≥52 GB/s effective GEMV streaming; plus
  batched-per-layer GDN dispatch, persistent activation buffers
  (fresh uploads + per-readback staging today), host-op inventory.
- Carried: schedule re-estimate P5–P10 still owed (S12 of ~18
  nominal); embedding fetch before P6; AVX-512/NEON hardware; DX12
  untested; GPU KV 8192 cap; TTFT@2k unmeasured.

## Uncommitted files

- None after the closing docs commit.

## Next actions

1. **Founder P4 perf pick** — options in `docs/adr/0010-p4-perf-spike.md`
   §Consequences. Required before any second perf-gate attempt.
2. Session 13 per that pick: cudarc ADR+GEMV spike, or wgpu GEMV
   kernel-rewrite spike (≥52 GB/s milestone), or renegotiated gate
   wording. Do not re-run the perf gate unchanged.
3. P5 (server/integration) may proceed on CPU parity evidence; it
   must not claim the ≥100 tok/s GPU gate.
4. Fetch Qwen3-Embedding-0.6B before P6; schedule re-estimate.

## Signposts for the next session

- Plan: `docs/plans/0001-roadmap.md` → **P4** (Session 12 spike note);
  spec `docs/specs/0001-product-spec.md` §4/§6 (TTFT budget)
- Gates/ADR: `docs/adr/0010-p4-perf-spike.md`,
  `docs/parity/p4b-b-gate.md` (failure #1), `docs/BENCHMARKS.md`
  → P4 perf spike section
- Read first: `state/session-state.json`, this file,
  `docs/activeContext.md`
- Evidence: `/var/tmp/opencode/p4-spike/`
  (`gpu-sync-spike{,-r2}.txt`, `gpu-sync-spike-qwen3.txt`,
  `decode.stderr`, `workspace-tests-summary.txt`)
- Gates to run: `INF_REQUIRE_GPU=1 cargo test --workspace` (138),
  `cargo fmt --all -- --check`,
  `cargo clippy --workspace --all-targets -- -D warnings`
