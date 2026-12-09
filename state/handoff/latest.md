# Session handoff — 2026-12-09 (Session 11, P4b-b + alignment audit)

## Objective

Run the due north-star alignment audit first (counter was 10),
then land the P4b-b remainder: chunked GDN prefill + ≤1e-4
equivalence, GPU GEMM prefill (qwen3 `matvec_multi`), per-layer
dump harness (INFL v2), the ≥100 tok/s + VRAM perf gate, and the
`parity.sh` fallback stamp.

## Phase

**P4b-b code: DONE (`3267b22` + `216982e` + `c05b9e5`); P4 perf
item OPEN** (gate `docs/parity/p4b-b-gate.md`). The alignment
audit landed first as its own commit (`0699d0d`, counter reset)
before any P4b-b code, per instructions. Working tree:
`/home/shafin/Opencode/Inf-Pipeline-Fixed` (never the stale
`Inf-Pipeline/` sibling).

## Decisions made

- **Alignment audit (S11 start, due):** no phase retired or
  reprioritised; founder wording flags recorded (stale Phase 0
  stage, cosine metric vs ADR 0009, CUDA-only non-goal vs the
  fallback clause); schedule re-estimate owed at closeout of
  the remaining phases. Counter reset `0699d0d`; EOL counter
  now 1.
- **Chunked GDN is CPU-wired, GPU stays recurrent:** chunk-64
  triangular-solve kernel (`delta_step_chunked`, f64) +
  batched block + layer-wise CPU prefill; GPU sessions keep the
  token-by-token recurrent prefill. Equivalence tolerance form:
  `1e-4 · max(1, max|ref|)` on outputs + state.
- **GEMM scope:** batched-token WGSL dispatch over the six GEMV
  shaders for qwen3 `matvec_multi` projections only; qwen3
  prefill attention/norms/RoPE stay host; multi-token unit
  evidence covers Q4_K/Q8_0 (other dtypes share the verified
  dispatch, disclosed).
- **embed()** routes through an internal session and surfaces
  `gpu_init_error` (was bypassed).
- **Perf gate NOT met (failure #1, first gated attempt):**
  decode median 4.80 tok/s vs ≥100 @2k. P4a/P4b-a numbers were
  informative-only under the founder-approved split, so this is
  not yet the roadmap's "fails twice → cudarc" trigger.
  Founder decision required before P5 / any second attempt
  (wgpu sync-removal redesign vs cudarc ADR vs renegotiate);
  no silent CPU-only flagship.

## Verification

| Claim | Command | Observed |
|---|---|---|
| Audit before code, counter reset | `git log` (`0699d0d` precedes `3267b22`); `session-state.json` counter 0 at audit commit | done; NORTH-STAR.md untouched (`git diff 0b03932..HEAD -- docs/NORTH-STAR.md` empty) |
| Workspace tests, GPU really runs | `INF_REQUIRE_GPU=1 INF_THREADS=4 cargo test --workspace` | 138 passed, 0 failed, 3 ignored (130 lib) — `/var/tmp/opencode/p4b-b/evidence/workspace-tests-full.txt` |
| Format / lints / script syntax | `cargo fmt --all -- --check`; `cargo clippy --workspace --all-targets -- -D warnings`; `bash -n scripts/parity.sh` | clean — `fmt.txt`, `clippy.txt` |
| BF16 GPU parity (strict ≥0.999) | `BACKEND=wgpu MODEL=models/Qwen3.5-0.8B-BF16.gguf COSINE_FLOOR=0.999 OUT=/var/tmp/opencode/parity/qwen3.5-0.8b-bf16-gpu-p4bb scripts/parity.sh` | min 0.999994, top-1 5/5, chat 0.999990, fallback stamped 0 PASS |
| Q4_K_M GPU parity (≥0.99) | same pattern, `qwen3.5-0.8b-q4_k_m-gpu-p4bb` | min 0.998785, top-1 5/5, chat 0.998978, fallback 0 PASS |
| Q4_K_M CPU parity (chunked batched path) | `OUT=qwen3.5-0.8b-q4_k_m-p4bb-cpu scripts/parity.sh` | min 0.998923 (recurrent was 0.998932), top-1 5/5 PASS |
| Qwen3 Q4_K_M GPU parity (GEMM route) | `BACKEND=wgpu MODEL=models/Qwen3-0.6B-Q4_K_M.gguf OUT=qwen3-0.6b-q4_k_m-gpu-p4bb{,-r2}` | min 0.996688, top-1 5/5, fallback stamped 0 (was counted) PASS |
| Chunked ⇔ recurrent ≤1e-4 | `cargo test` chunked_matches_recurrent_multi_chunk + edges (in 138) | PASS (C=130 chunk-64; C=1/5/63/64/65; chunk=1; β=0/g=0) |
| Per-layer dumps CPU↔GPU | `dump_layers` cpu+wgpu, `compare_layers.py --cosine-floor 0.999` | 24 layers ≥0.999076, `first_divergence: none` — `compare-layers-cpu-vs-gpu.txt` |
| Modes / bench / perf tripwire | `scripts/modes-check.sh`; `scripts/bench.sh --with-series`; `THREADS=16 scripts/perf-check.sh` | PASS ×3 (no baseline re-record) |
| GPU decode perf gate | `inf run --backend wgpu` Q4_K_M seed 42 ×3, 128 tok | 4.86 / 3.73 / 4.80 → **median 4.80 tok/s vs ≥100: FAIL (failure #1)** — `gpu-gen-run{1,2,3}.stderr` |
| VRAM @8k-cap | `nvidia-smi` sampled mid-run (~15 s, 512 tok gen) | per-process 1541 MiB, whole-GPU 1556 MiB < 2 GB PASS — `vram-sample3.txt` |
| Review panel | 2 reviewers + 2 requirements + fresh lanes | R1 APPROVE, R2 APPROVED, Q1 APPROVED, Q2 CHANGES_REQUESTED→fixes→APPROVED, fresh stamp finding→hardening→APPROVE, final fresh APPROVE; zero blockers |

No screenshot gate applies: no user-facing visual surface changed.

## Risks and blockers

- **Founder P4 perf decision pending** (blocking P5's GPU perf
  claim, not P5 itself): wgpu sync-removal redesign vs cudarc
  fallback ADR vs renegotiate. Second gated tok/s failure
  triggers the roadmap cudarc contract.
- GPU chunked prefill + qwen3 prefill attention still host /
  recurrent (disclosed scope boundaries, gate doc).
- Audit counter now 1 (due again ~Session 21); schedule
  re-estimate for P5–P10 still owed.
- Carried: embedding fetch before P6; AVX-512/NEON hardware;
  DX12 untested; GPU KV 8192 cap; TTFT@2k unmeasured.

## Uncommitted files

- None after the closing docs commit.

## Next actions

1. **Founder P4 perf decision (ADR)** — options in
   `docs/parity/p4b-b-gate.md` Performance section. Required
   before P5 or any second perf-gate attempt.
2. Session 12: either the wgpu sync-removal design session
   (device-resident residual stream scoping) or the cudarc
   fallback spike, per that decision. Do not re-run the perf
   gate unchanged.
3. Fetch Qwen3-Embedding-0.6B before P6; AVX-512/NEON blocked
   on hardware.
4. P5 (server/integration) may proceed on CPU parity evidence;
   it must not claim the ≥100 tok/s GPU gate.

## Signposts for the next session

- Plan: `docs/plans/0001-roadmap.md` → **P4** (P4b-b note:
  code landed, perf item open); spec
  `docs/specs/0001-product-spec.md` §4
- Gates: `docs/parity/p4b-b-gate.md` (+ `p4b-a-gate.md`),
  `docs/adr/0009-p3-gate-disposition.md`
- Last commits: `c05b9e5` (parity stamp hardening) on
  `216982e`, `3267b22` (P4b-b code), `0699d0d` (audit)
- Read first: `state/session-state.json`, this file,
  `docs/activeContext.md`
- Evidence: `/var/tmp/opencode/p4b-b/evidence/`,
  `/var/tmp/opencode/parity/*p4bb*/`
- Gates to run: `BACKEND=wgpu scripts/parity.sh` (BF16 0.999 /
  Q4 0.99), `INF_REQUIRE_GPU=1 cargo test --workspace` (138),
  `THREADS=16 scripts/perf-check.sh`, + a dump_layers
  CPU↔GPU compare before claiming per-layer parity
