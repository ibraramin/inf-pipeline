# Session handoff — 2026-12-08 (Session 5, P1 completion)

## Objective

Finish P1 in the ordered burst: embedding and reranker modes on the Qwen3
runtime, `inf run` / `inf embed` with a coherent 200-token generation check on
Qwen3-0.6B Q4_K_M, a chat-template parity case in `scripts/parity.sh`, then pin
the dense assets and sign off the phase gate.

## Phase

**P1 — Engine foundations + Qwen3 dense: DONE.** Signed off in
`docs/parity/p1-gate.md`. Next phase: **P2 — fused quantized kernels**.

## Decisions made

- **Q4_K/Q6_K landed in P1** (`3664870`): the Q4_K_M gate needs them (168 Q4_K
  + 29 Q6_K tensors; `token_embd` is Q6_K). Scalar dequant plus fused row dots,
  bit-exact against llama.cpp `5c28615` `to_float` on committed real-file
  fixtures (`scripts/fixtures.sh`, `tools/oracle/dequant.cpp`). P2 keeps SIMD,
  GEMM and activation quantization.
- **Embedding/reranker API** (`461f66e`): last-token pooling + L2 + official
  `Instruct: {task}\nQuery:{query}` prefix, MRL truncation with re-normalization;
  reranker model-card prompt (bare assistant header) and `P(yes) =
  sigmoid(yes − no)`. Real-model reranker scoring waits for a pinned GGUF.
- **CLI + mode gate** (`27dc71d`): `inf run` stops at `im_end`/`endoftext`,
  strips only a leading reasoning block via `chat::visible_answer`; `inf embed`
  prints a JSON vector or cosine lines. `scripts/modes-check.sh` gates 200-token
  coherence and embedding sanity.
- **Chat-template parity** (`0c9b863`): the engine renders ChatML, llama.cpp
  tokenizes the same bytes (`--whole-file`), ids and logits are compared. This
  couples template, tokenizer and model math in one case.
- **Pins** (`09e93f7`): tokenizer `aeb13307…dae4` stored locally as
  `Qwen3-0.6B-tokenizer.json` (no clash with the Qwen3.5 bundle tokenizer);
  Q4_K_M `ac2d9771…524a`, 396,705,472 B. `fetch-models.sh` verified both.

## Verification

| Claim | Command | Observed |
|---|---|---|
| Workspace green | `cargo test --workspace` | 74 passed, 0 failed |
| Formatting | `cargo fmt --all -- --check` | clean |
| Tokenizer differential | `scripts/parity.sh` | `tokenizer differential: 200/200 exact` |
| Logits parity | `scripts/parity.sh` | min cosine 0.999161 (≥ 0.999), top-1 5/5 → PASS |
| Chat-template case | `scripts/parity.sh` | 44 tokens, ids 1/1 exact, cosine 0.999749, top-1 785 → PASS |
| Q4_K/Q6_K kernels | `cargo test -p inf-engine --test quant_fixtures` | 4 + 4 blocks bit-exact vs llama.cpp |
| 200-token generation | `scripts/modes-check.sh` | 200 tokens, 163 words, diversity 0.56, top 5-gram 1.89%, 5.80 tok/s (in `generation.stderr`); guard not applicable at 973 B (diversity/5-gram carry the gate); verdicts persisted in `modes-report.txt` |
| Embedding sanity | `scripts/modes-check.sh` | paraphrase 0.8876 > unrelated 0.7942 (margin 0.05); norm 1.000000 |
| New pins verified | `scripts/fetch-models.sh --only qwen3-0.6b-tokenizer` and `--only qwen3-0.6b-q4_k_m` (run separately; a repeated `--only` is now rejected) | `ok` ×2 (SHA-256 verified, no download) |
| Oracle at the pinned commit | `git -C /var/tmp/opencode/llama.cpp rev-parse HEAD` | `5c28615b8266246ce5859320fad5ca622682e4aa` |
| Guard restarted | `pgrep -af repetition_guard` | watcher 2522302 on this session |
| Parallel review panel | 2 reviewers + 2 requirements lanes + fresh confirmation; fixes `a0abd8d`..`9c7d5a0` | R1 APPROVE, R2 APPROVE, Q1 APPROVED, Q2 APPROVED, R3-retry APPROVE; no unresolved blocking findings |

Artifacts: `/var/tmp/opencode/parity/qwen3-0.6b-q8_0/` (report, ids, logit dumps),
`/var/tmp/opencode/modes/qwen3-0.6b-q4_k_m/` (generation transcript, embedding
scores, persisted `modes-report.txt`) and `/var/tmp/opencode/test-report.txt`
(the `cargo test --workspace` log). Committed gate report:
`docs/parity/p1-gate.md`.

## Risks and blockers

- No blockers; P1 is signed off.
- Embedding sanity used the Qwen3-0.6B chat baseline; Qwen3-Embedding-0.6B is
  pinned but not fetched, and the reranker has no pinned GGUF yet (Phase 6).
- Q4_K/Q6_K kernels are scalar (5.80 tok/s). P2's SIMD/GEMM work owns the
  ≥ 30 tok/s CPU target.
- Early-position cosine dips to 0.9387 (llama.cpp Q8_0 activation quantization);
  the final-position gate passes, P2 aligns the activation path.
- Generation stopped at the token cap mid-sentence (expected for a 200-token
  gate; the transcript is coherent).

## Uncommitted files

- None; the tree is clean at `9c7d5a0`.

## Next actions

1. P2: packed tensor registry (no dequantize-to-f32 per row), per-tensor dtype
   handles, Q8_0 activation quantization.
2. P2: fused `vec_dot` microkernels (AVX2+FMA first, AVX-512 dispatch, NEON
   compile path), row/batch thread pool, blocked prefill GEMM; criterion benches
   with a committed baseline.
3. P2 gate: decode ≥ 3× the dequant-f32 baseline; Q4_K cosine ≥ 0.9995 vs f32;
   llama.cpp Q4_K top-1 ≥ 4/5; update `docs/BENCHMARKS.md`.
4. Fetch Qwen3-Embedding-0.6B and re-run the embedding sanity on real weights;
   pin the reranker source before Phase 6.
5. Optional maintenance: back up and prune the opencode DB, then VACUUM.

## Signposts for the next session

- Plan: `docs/plans/0001-roadmap.md` → **P2 — Fused quantized kernels**
- Spec: `docs/specs/0001-product-spec.md` §4; architecture engine pipeline
- Gate report: `docs/parity/p1-gate.md`; parity: `scripts/parity.sh`;
  modes: `scripts/modes-check.sh`; fixtures: `scripts/fixtures.sh`
- Last commits: `3664870`, `461f66e`, `27dc71d`, `0c9b863`, `09e93f7`, plus the
  EOL docs commit
- Read first: `state/session-state.json`, this file, `docs/activeContext.md`,
  `docs/AGENT-SAFEGUARDS.md`
- Oracle checkout: `/var/tmp/opencode/llama.cpp` at `5c28615` (CPU-only)
- Assets: `models/` symlinks (Q8_0, Q4_K_M, tokenizer); all pinned in the manifest
- Guard: restart the watcher at session start; output cap 32768 is active
