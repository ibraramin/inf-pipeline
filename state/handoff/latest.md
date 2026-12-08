# Session handoff — 2026-12-09 (Session 6, P2 fused kernels)

## Objective

Land the P2 gate-critical path: Q8_0/Q8_K activation quantization, fused
AVX2+FMA kernels for Q8_0/Q4_K/Q6_K weights, a persistent worker pool, criterion
benches, the runnable kernel and self-parity gates, llama.cpp Q4_K parity, and
an honest performance/parity report.

## Phase

**P2 — fused quantized kernels: gate-critical path DONE (S3).** Gate report:
`docs/parity/p2-gate.md`. S7 remainders: blocked prefill GEMM (also batch
parallelism), software prefetch and wider register blocking, Q4_0/Q5_K fused
kernels, AVX-512/NEON, CI perf threshold, worker-count tuning.

## Decisions made

- **Fused path + activation quantization** (`quant.rs`, `simd.rs`, `ops.rs`):
  Q8_0 weights take Q8_0 activations; Q4_K/Q6_K take Q8_K with bsums; AVX2
  kernels are ports of llama.cpp `5c28615` (attribution in `THIRD-PARTY.md`)
  with 2–4 accumulators; runtime dispatch, scalar fallback. `matvec` keeps the
  old signature and now runs the fused path.
- **Persistent rayon pool** (ADR 0008): spawn-per-matvec made 16 threads
  slower than 1 (13.62 vs 23.94 tok/s, manual S6 measurement); with the pool the
  recorded 16-thread runs are 28.59 tok/s (128-token bench) and 26.30 tok/s
  (200-token mode gate). rayon was already transitive via `tokenizers`.
- **Self-parity reference**: `matvec_dequant_weights` dequantizes weights to
  f32 but keeps the same Q8_K activations, isolating kernel arithmetic. The
  cosine gate is measured on the first step because later positions drift from
  compounded f32 rounding (documented with numbers).
- **Parity script**: `COSINE_FLOOR`/`TOP1_MIN` knobs; Q4_K_M gates on top-1
  (P2) with a 0.99 sanity floor; Q8_0 keeps the 0.999 floor and improved.

## Verification

| Claim | Command | Observed |
|---|---|---|
| Kernel gate ≥3× | `scripts/bench.sh` | Q4_K 10.34–12.28×, Q6_K 10.82×, Q8_0 4.01× (16T); 7.27–28.57× single-thread; cosine ≥0.999992 |
| Single-thread kernel ratios | `INF_THREADS=1` kernel gate (`kernel-gate-1t.txt`) | 7.27–28.57× |
| Q4_K self-parity | `scripts/bench.sh` (`self-parity.txt`) | first-step min cosine 0.999935, top-1 5/5; multi-token top-1 5/5, final cosine 0.997763–0.999463 (reported) |
| Q4_K llama.cpp parity | `MODEL=models/Qwen3-0.6B-Q4_K_M.gguf COSINE_FLOOR=0.99 OUT=/var/tmp/opencode/parity/qwen3-0.6b-q4_k_m scripts/parity.sh` | top-1 5/5, final cosine 0.996963 (first position 0.999937–0.999982), chat 0.997449/1/1, tokenizer 200/200 → PASS |
| Q8_0 llama.cpp parity | `MODEL=models/Qwen3-0.6B-Q8_0.gguf OUT=/var/tmp/opencode/parity/qwen3-0.6b-q8_0-p2 scripts/parity.sh` | final cosine 0.999505 (P1: 0.999161), top-1 5/5, first position 0.999869–0.999985 → PASS |
| Generation + embedding | `scripts/modes-check.sh` | 200 tokens, 26.30 tok/s, diversity 0.61, top 5-gram 0.70%; paraphrase 0.8864 > 0.7948, L2 1.000001 → PASS |
| Workspace | `cargo test --workspace` | 86 passed, 0 failed |
| Release lib tests | `cargo test --release -p inf-engine --lib` | 78 passed, 0 failed (`/var/tmp/opencode/p2/release-lib-tests.txt`) |
| Format / lints | `cargo fmt --all -- --check`; `cargo clippy --workspace --all-targets -- -D warnings` | clean |
| Criterion benches | `cargo bench -p inf-engine --bench decode -- --quick` | runs; log at `/var/tmp/opencode/bench/p2/criterion.txt` (report-only; no committed baseline yet) |
| Parallel review panel | 2 reviewers + 2 requirements lanes + fresh confirmation | Round 1: R1/R2/Q1/Q2 CHANGES_REQUESTED (one release-only OOB in `simd`, evidence/doc gaps) → fixed; R3 rounds 1–2 CHANGES_REQUESTED (stale handoff row, unsupported quiet-run numbers) → fixed; R3 round 3 **APPROVE**; fresh lane R4 round 2 **APPROVE**; full detail in `docs/parity/p2-gate.md` → Review panel |

Artifacts: `/var/tmp/opencode/bench/p2/bench-report.txt`,
`/var/tmp/opencode/parity/qwen3-0.6b-q4_k_m/`,
`/var/tmp/opencode/parity/qwen3-0.6b-q8_0-p2/`,
`/var/tmp/opencode/modes/qwen3-0.6b-q4_k_m/modes-report.txt`.

## Risks and blockers

- No blockers. Decode is load-sensitive: the recorded series medians are
  29.90 / 32.41 / 22.60 tok/s for 4 / 8 / 16 threads (loaded session), and the
  200-token mode gate is 26.30. The 30 tok/s north-star CPU target is not met
  on the recorded series and P3's 0.8B gate still needs headroom — worker-count
  tuning is scheduled for S7.
- Q4_K_M llama.cpp final cosine 0.9970 (top-1 5/5) vs Q8_0's 0.9995; first-step
  cosines are 0.99994–0.99999, so this is documented rounding drift, not a
  kernel defect. P4 GPU parity must use per-position reporting too.
- AVX-512/NEON/Q4_0/Q5_K/blocked GEMM/prefetch/register blocking are explicit
  S7 remainders, not silent drops.

## Uncommitted files

- None at handoff close: the feature commit is `f1d8d5d`, the review-hardening
  commit follows it, and the sign-off commit carries this file. The bench report
  records the feature commit + `inf` SHA-256; logs:
  `/var/tmp/opencode/p2/s6-task-gate.txt`,
  `/var/tmp/opencode/p2/release-lib-tests.txt`.

## Next actions

1. S7: blocked prefill GEMM (also covers batch parallelism); prefetch and wider
   register blocking; Q4_0/Q5_K fused kernels; a committed criterion baseline
   and the CI regression threshold; AVX-512/NEON when hardware exists.
2. S7: tune the default worker count/SMT policy and consider batching q/k/v and
   gate/up behind one dispatch.
3. P3: Qwen3.5 hybrid graph (GDN, partial RoPE, zero-centered QK-norm,
   thinking, MTP) and qwen35 parity assets; gate ≥30 tok/s CPU on Q4_K_M.
4. Fetch Qwen3-Embedding-0.6B; re-check embedding sanity on real weights; pin
   the reranker GGUF before Phase 6.

## Signposts for the next session

- Plan: `docs/plans/0001-roadmap.md` → **P2 remainder (S7)** then P3
- Spec: `docs/specs/0001-product-spec.md` §4; gate report `docs/parity/p2-gate.md`
- Last commits: `f1d8d5d` feat(engine): fused AVX2 quantized kernels + Q8
  activation path (P2), then the review-hardening and sign-off commits
- Read first: `state/session-state.json`, this file, `docs/activeContext.md`,
  `docs/parity/p2-gate.md`
- Oracle checkout: `/var/tmp/opencode/llama.cpp` at `5c28615` (CPU-only)
- Assets: `models/` symlinks (Q8_0, Q4_K_M, tokenizer); all pinned in the manifest
- Gates: `scripts/bench.sh` (kernel + decode), `scripts/parity.sh`
  (`COSINE_FLOOR=0.99` for Q4_K), `scripts/modes-check.sh`
