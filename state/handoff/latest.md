# Session handoff — 2026-12-09 (Session 7, P2 S7 remainders)

## Objective

Close the P2 remainder queue that can be validated in this workspace: blocked
prefill (batch parallelism), Q4_0/Q5_K fused kernels, software prefetch and
wider register blocking experiments, a committed criterion baseline with a perf
regression gate, and worker-count/SMT tuning. AVX-512/NEON were explicitly out
of scope (no validating hardware).

## Phase

**P2 — fused quantized kernels: complete for everything testable here.** Gate
report: `docs/parity/p2-gate.md` (S6 table + S7 additions). P3 (Qwen3.5 hybrid)
is next and needs the Qwen3.5 weights fetched.

## Decisions made

- **Blocked prefill** — `ops::matvec_multi` (row-block parallel, prompt tokens
  inner so a weight row stays L1-hot) + `Qwen3Engine::block_forward` (batched
  projections; per-token QK-norm/RoPE/KV/attention unchanged). Logits are
  bit-identical to per-token decode; prefill 3.21× at 39 tokens, 2.67× at 282
  (second run 2.70×/2.32×). Evidence: `crates/engine/tests/prefill_batch.rs`.
- **Q4_0×Q8_0 and Q5_K×Q8_K kernels** — AVX2 with scalar references, Q5_K
  dequantization/dot_row, synthetic tensors, tail and length-mismatch tests.
  Q4_0 gated at 2.5× because its dequant baseline is much cheaper per byte.
- **Prefetch and four-chain blocking: no reproducible effect** — criterion A/B
  (`--save-baseline`/`--baseline`) is inconclusive because the unchanged
  dequant baselines drifted −20.7%…+23.2% between the two runs; the simpler
  S6-gated two-chain form ships and no rejection percentage is claimed.
- **Worker default = physical cores** (`/proc/cpuinfo`, 8 on the 6800HS;
  verified by `kernel gate: 8 threads` with `INF_THREADS` unset). Gates pin
  `INF_THREADS=16`, so the north-star profile is unchanged.
- **Perf policy** — committed 12-case criterion baseline with fused/dequant
  ratios (`benchmarks/criterion-baseline.json`); `scripts/perf-check.sh` rejects
  host/args mismatches and stale/incomplete sets and fails on a >50% ratio drop.
  Ratio-based because absolute times move with load; the precise floors are the
  in-process kernel gate that CI runs (`INF_THREADS=2`) plus baseline-schema
  validation.

## Verification

| Claim | Command | Observed |
|---|---|---|
| Workspace tests | `cargo test --workspace` | 95 passed, 0 failed (`/var/tmp/opencode/p2/s7-workspace-final.txt`) |
| Format / lints | `cargo fmt --all -- --check`; `cargo clippy --workspace --all-targets -- -D warnings` | clean |
| Prefill == per-token logits | `INF_THREADS=16 cargo test --release -p inf-engine --test prefill_batch -- --ignored --nocapture` | cosine 1.000000000 and exact (bit-identical) logits on every prompt/prefix, 0 mismatches; 39 tok 779.0→242.9 ms (3.21×), 282 tok 8923.8→3339.6 ms (2.67×) — `/var/tmp/opencode/p2/s7-task-gate-final.txt`; second run 2.70×/2.32× at `/var/tmp/opencode/p2/s7-prefill-batch.txt`; a third under load 2.10×/2.15× at `s7-task-gate-final2.txt` |
| Kernel gate (16T) | `scripts/bench.sh` | Q4_K 10.70×/12.56×, Q6_K 9.27×, Q8_0 3.39×, Q5_K 9.74×, Q4_0 4.19× (floor 2.5×); 1T 21.28–28.91× K-quants, Q8_0 6.42×, Q4_0 7.39× — PASS (`/var/tmp/opencode/bench/p2-s7-final/`) |
| Q4_K self-parity | `scripts/bench.sh` | first-step min cosine 0.99996769 (floor 0.9995), top-1 5/5 |
| Q4_K_M llama.cpp parity | `MODEL=models/Qwen3-0.6B-Q4_K_M.gguf COSINE_FLOOR=0.99 OUT=/var/tmp/opencode/parity/qwen3-0.6b-q4_k_m-final scripts/parity.sh` | min cosine 0.997574 (floor 0.99), top-1 5/5; chat 0.998166; tokenizer 200/200 — PASS |
| Q8_0 llama.cpp parity | `MODEL=models/Qwen3-0.6B-Q8_0.gguf OUT=/var/tmp/opencode/parity/qwen3-0.6b-q8_0-final scripts/parity.sh` | min cosine 0.999505 (floor 0.999), top-1 5/5; chat 0.999768; tokenizer 200/200 — PASS |
| Generation + embedding | `scripts/modes-check.sh` | 200 tokens at 29.21 tok/s, diversity 0.57, top 5-gram 0.65%; embedding 0.8902 > 0.7973 — PASS |
| Criterion baseline + gate | `THREADS=16 scripts/bench-baseline.sh`; `THREADS=16 scripts/perf-check.sh` | 12 cases + 6 ratios recorded (host/commit/args); ratio changes −4.6%…+48.7%, none breached the gated −50% — PASS (`/var/tmp/opencode/perf-check.txt`) |
| Decode series (128 tok) | `scripts/bench.sh --with-series` | 4T median 31.24, 8T 32.17, 16T 29.20 tok/s; bench run 27.82; mode gate 29.21 (`/var/tmp/opencode/bench/p2-s7-final/e2e-series.txt`) |
| Prefetch/4-chain A/B | `cargo bench -p inf-engine --bench decode -- --save-baseline s7ship` / `--baseline s7ship` | inconclusive: criterion change estimates put unchanged dequant baselines at −20.7%…+23.2% and fused deltas at −20.2%…+1.1% — no claim (`/var/tmp/opencode/p2/s7-prefetch-ab-{ship,variant}.txt`) |
| Review panel | 2 reviewers + 2 requirements lanes + fresh confirmation | Round 1: R1 APPROVE, Q1 APPROVED, R2/Q2 CHANGES_REQUESTED (perf-gate stale/empty pass; evidence defects) → fixed in `01bd5ae`. Round 2: R1/R2 APPROVE; Q2/R4 CHANGES_REQUESTED on residual evidence wording (test count, drift ranges, panel record) → fixed in the closing commit. Fresh lane R5 on the closing tree: APPROVE |

Artifacts: `/var/tmp/opencode/bench/p2-s7-final/` (bench-report, kernel-gate,
kernel-gate-1t, self-parity, e2e-series, criterion), `/var/tmp/opencode/parity/
qwen3-0.6b-{q4_k_m,q8_0}-final/`, `/var/tmp/opencode/modes/qwen3-0.6b-q4_k_m/`,
`/var/tmp/opencode/p2/s7-*.txt`, `/var/tmp/opencode/perf-check.txt`,
`benchmarks/criterion-baseline.json`.
The independent task-gate re-run (`s7-task-gate-final.txt`) measured 14.30× /
9.68× / 12.24× / 3.60× / 11.85× / 4.17× with the same verdicts; like-for-like
differences are laptop load.

## Risks and blockers

- Decode at the 16-thread north-star profile is 29.20 tok/s median on the final
  loaded series; the ≥30 tok/s CPU target is not met and is P3's gate on the
  0.8B flagship. Levers: token-blocked prefill micro-kernel, activation-scale
  hoisting.
- AVX-512/NEON are unimplemented until a validating machine exists; do not
  claim them.
- Kernel and cross-run perf measurements on this laptop carry 30–70% noise;
  the local perf gate is a coarse tripwire and the in-process kernel gate is
  the precise floor.
- Q4_0 (3.25–4.19×) and Q8_0 (3.39×) have the least kernel-gate headroom.
- No blockers on P3 except the unfetched Qwen3.5 assets.

## Uncommitted files

- None at handoff close: the S7 work is `01bd5ae`; the closing commit carries the
  review outcome and this refreshed handoff.

## Next actions

1. P3: fetch Qwen3.5-0.8B Q4_K_M + tokenizer (`scripts/fetch-models.sh`), then
   write `arch/qwen35.rs` (GDN, partial RoPE, zero-centered QK-norm, thinking,
   MTP) and the qwen35 parity assets; gate ≥30 tok/s CPU Q4_K_M.
2. P3: Qwen3.5 tokenizer differential vs llama.cpp and the qwen35 chat template.
3. Optional: token-blocked prefill micro-kernel; hoist Q8_0/Q4_0 activation
   scales.
4. Fetch Qwen3-Embedding-0.6B; re-check embedding sanity on real weights; pin
   the reranker before Phase 6.

## Signposts for the next session

- Plan: `docs/plans/0001-roadmap.md` → **P3 — Qwen3.5 hybrid**
- Spec: `docs/specs/0001-product-spec.md` §4; gate report
  `docs/parity/p2-gate.md`; benchmarks `docs/BENCHMARKS.md` → S7 additions
- Last commits: `01bd5ae` (S7 work) + the closing review-outcome commit, on top
  of `45f0b11` (P2 S6 sign-off)
- Read first: `state/session-state.json`, this file, `docs/activeContext.md`,
  `docs/parity/p2-gate.md`
- Oracle checkout: `/var/tmp/opencode/llama.cpp` @ `5c28615` (CPU-only)
- Assets: `models/` currently holds Qwen3-0.6B Q8_0/Q4_K_M/tokenizer only;
  Qwen3.5 pins live in `models/manifest.json` and are fetched on demand
- Gates: `scripts/bench.sh --with-series`, `scripts/parity.sh`
  (`COSINE_FLOOR=0.99` for Q4_K), `scripts/modes-check.sh`,
  `THREADS=16 scripts/perf-check.sh`
