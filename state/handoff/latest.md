# Session handoff — 2026-12-09 (Session 13, P4 a2 GEMV-rewrite spike / ADR 0011)

## Objective

Founder P4 perf decision execution: the founder picked option
(a2) wgpu GEMV kernel-rewrite spike from ADR 0010 §Consequences —
a bounded kernel rewrite proving (or killing) ≥52 GB/s effective
GEMV weight-streaming on the RTX 3050M before any device-resident
redesign, cudarc fallback, or renegotiation. No production routing
change, no second gated perf attempt, no P5 GPU claim.

## Phase

**P4: perf item still OPEN, failure #1 stands.** a2 milestone
passes as pre-stated on the mandatory tensors; the byte-weighted
bound including Q4_K straddles 100 tok/s *before* non-GEMV time,
so the gate is not proven (`docs/adr/0011-p4-gemv2-spike.md`).
Working tree: `/home/shafin/Opencode/Inf-Pipeline-Fixed` (never
the stale `Inf-Pipeline/` sibling). Alignment audit counter 2 at
start (not due), now 3. NORTH-STAR.md untouched (founder-owned).

## Decisions made

- **Founder pick (a2)** at the Session 13 approval gate, after a
  research-first lane (llama.cpp Vulkan `mul_mat_vec_q*_k`
  superblock pattern; wgpu 31 limits; 3050M peak 192 GB/s ⇒ 52 GB/s
  = 27% of peak) and env check (`nvcc` absent — (b) would start
  with a toolkit install). Weakest assumption stated at the gate:
  even 52 GB/s consumes the whole 10 ms/token budget.
- **Milestone PASS (batch metric, tokens=64):** embed Q6_K
  54.84–61.92 GB/s, attn_qkv Q5_K 55.1–59.3 GB/s across 4 runs + per-dtype
  (current kernels 11.0–11.4 / 7.6–7.8), cosine 1.000000. Kernel
  structure was the bottleneck, not wgpu: gemv2 = WG64, 16
  threads/superblock, 8 rows/workgroup, SWAR decode, scales once
  per chunk (sweep 35→48–54→55–57→final documented in ADR 0011).
- **Q4_K is below the line:** largest real Q4_K tensor 48.29 GB/s
  batch (current 6.92). Byte-weighted GEMV-only bound 9.30–9.87
  ms/token ≈ 99–105 tok/s incl. small-dtype assumption — before
  attention@2k/GDN/host. ≥69 GB/s byte-weighted needed for a
  7.5 ms GEMV budget. Next pick is the founder's again (ADR 0011):
  (a3) tuning round [orchestrator recommendation] vs redesign now
  vs (b) cudarc vs (c) renegotiate.
- **gemv2 retained spike-only:** pipelines + `matvec_gemv2` +
  example; production `matvec`/`matvec_multi` routing bit-unchanged
  (selector defaults false; existing tests pass identically).

## Verification

| Claim | Command | Observed |
|---|---|---|
| Research-first (before code) | @explorer lane: llama.cpp Vulkan GEMV, wgpu 31 limits, 3050M bandwidth | Superblock/SWAR/rows-per-WG design adopted; 192 GB/s peak cited; findings in ADR 0011 §Milestone |
| Spike runs r1/r2 (fixer) | `cargo run --release --example gpu_gemv_spike -- --model models/Qwen3.5-0.8B-Q4_K_M.gguf --tokens 64 --sync-reps 12 --batch-reps 5` | embed 59.40/60.31, Q5_K 57.5–59.1 GB/s batch, cosine 1.000000, verdict pass — `/var/tmp/opencode/p4-a2-spike/gpu-gemv-spike{,-r2}.txt` |
| Spike orchestrator rerun | `./target/release/examples/gpu_gemv_spike` (same args) | embed 54.84, Q5_K 59.27/58.10 GB/s batch, cosine 1.000000, projected 111.4 — `gpu-gemv-spike-orchestrator.txt` |
| Per-dtype Q4_K (real tensor) | same + `--per-dtype` | blk.3 attn_q Q4_K 48.29 batch / 13.74 sync GB/s (current 6.92), cosine 1.000000 — `gpu-gemv-spike-perdtype.txt` |
| Byte totals cross-check | `python3 /var/tmp/opencode/p4-a2-spike/dtype_bytes.py` | Q6_K 246,435,840 + Q4_K 168,689,664 + Q5_K 103,809,024 + F32/Q8_0 2,620,672 = 521,555,200 B (matches S12 tensor_bytes_per_token) — `dtype-bytes.txt` |
| Byte-weighted bound | arithmetic in `byte-weighted.txt` | 9.304 ms (per-dtype run) / 9.871 ms (cross-run minima, 4 runs) quantized-only → 104.5 / 98.7 tok/s incl. small dtypes at assumed 10 GB/s; ≥69.2 GB/s for 7.5 ms budget |
| Workspace tests, GPU really runs | `INF_REQUIRE_GPU=1 INF_THREADS=4 cargo test --workspace` | 139 passed (baseline 138 + new `gemv2_matches_cpu`), 0 failed — `workspace-tests.txt` + orchestrator task gate |
| Format / lints / task gate | `scripts/gates/task-gate.sh "cargo fmt --all -- --check" "cargo clippy --workspace --all-targets -- -D warnings" "python3 -m json.tool state/session-state.json > /dev/null" "INF_REQUIRE_GPU=1 INF_THREADS=4 cargo test --workspace"` | PASS 4/4 — `/var/tmp/opencode/p4-a2-spike/task-gate-final.txt` (header: timestamp, HEAD 9dd5d19, diff sha256, git status — run after final code state) |
| Scope / production unchanged | `git diff --stat`, `git status --short`; persisted in `/var/tmp/opencode/p4-a2-spike/git-scope-final.txt` | `wgpu_backend.rs` additive only (selector default false; `gemv_pipeline` untouched; gemv2 init non-fatal per panel R2), 3 new gemv2 shaders + 1 example; no Cargo changes; NORTH-STAR diff empty; no cudarc/CUDA in code diff; sibling `Inf-Pipeline/` HEAD still a71c0fb |

| Review panel | 2 reviewers + 2 requirements lanes + fresh confirmation (parallel, disjoint focuses) | Round 1: R1 APPROVE; R2 CHANGES_REQUESTED (eager gemv2 init could fail production init), Q1 BLOCKED + Q2 CHANGES_REQUESTED (evidence persistence/provenance), fresh CHANGES_REQUESTED (ADR projection range excluded post-fix run). Fixes: non-fatal Option gemv2 pipelines + `#[doc(hidden)]` + F32/BF16 asserts; persisted `git-scope-final.txt`; regenerated `byte-weighted.txt`; timestamped task gate with code hashes; range/run-count consistency pass. Reconfirmation: R2 APPROVED, Q1 APPROVED, Q2 APPROVED, fresh APPROVE — zero unresolved blockers |

No screenshot gate applies: no user-facing visual surface changed
(kernel spike + docs only; production decode path unchanged).

## Risks and blockers

- **Founder P4 perf pick pending** (a3 tuning vs redesign now vs
  b cudarc vs c renegotiate) — blocks closing P4 and any second
  gated attempt / P5 GPU claim, not other work.
- At current gemv2 rates a redesign credibly misses the gate at
  2k once attention KV reads/GDN/host time are added; Q4_K and
  small-projection latency are the known shortfalls. F32/Q8_0
  bytes have no gemv2 variant (0.5% of bytes).
- Carried: schedule re-estimate P5–P10 still owed (S13 of ~18
  nominal); embedding fetch before P6; AVX-512/NEON hardware; DX12
  untested; GPU KV 8192 cap; TTFT@2k unmeasured.

## Uncommitted files

- Code + docs committed at EOL (see git log after this session);
  evidence logs under `/var/tmp/opencode/p4-a2-spike/` (not in repo).

## Next actions

1. **Founder P4 perf pick** — options in `docs/adr/0011-p4-gemv2-spike.md`
   §Consequences. Required before any second perf-gate attempt.
2. Session 14 per that pick: (a3) tuning round to ≤7.5 ms/token
   byte-weighted, or redesign, or cudarc ADR+spike, or renegotiated
   gate wording. Do not re-run the perf gate unchanged.
3. P5 (server/integration) may proceed on CPU parity evidence; it
   must not claim the ≥100 tok/s GPU gate.
4. Fetch Qwen3-Embedding-0.6B before P6; schedule re-estimate.

## Signposts for the next session

- Plan: `docs/plans/0001-roadmap.md` → **P4** (Session 13 spike note
  to be added); spec `docs/specs/0001-product-spec.md` §4/§6
- Gates/ADR: `docs/adr/0011-p4-gemv2-spike.md`,
  `docs/adr/0010-p4-perf-spike.md`, `docs/parity/p4b-b-gate.md`
  (failure #1), `docs/BENCHMARKS.md` → P4 a2 spike section
- Read first: `state/session-state.json`, this file,
  `docs/activeContext.md`
- Evidence: `/var/tmp/opencode/p4-a2-spike/`
  (`gpu-gemv-spike{,-r2,-orchestrator,-perdtype}.txt`,
  `dtype-bytes.txt`, `byte-weighted.txt`)
- Gates to run: `INF_REQUIRE_GPU=1 cargo test --workspace` (139),
  `cargo fmt --all -- --check`,
  `cargo clippy --workspace --all-targets -- -D warnings`
