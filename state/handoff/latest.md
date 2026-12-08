# Session handoff — 2026-12-09 (Session 8, P3 Qwen3.5 hybrid)

## Objective

Land the P3 Qwen3.5 hybrid graph (gated delta net + full attention) with
llama.cpp parity on BF16 and Q4_K_M, generate sane text in both thinking
modes, and measure CPU decode throughput against the ≥30 tok/s gate.

## Phase

**P3 — Qwen3.5 hybrid: graph + parity done, perf gate open.** Commits
`e6b0a97` (runtime) and `2118b8a` (fixes). Gate report:
`docs/parity/p3-gate.md`. P4 (wgpu) is next.

## Decisions made

- **Qwen3.5 runtime follows llama.cpp `5c28615` exactly** — transposed delta
  state, `ssm_a` already negated, conv over the fused qkv vector, partial
  split-half RoPE (64 of 256 dims, exponent normalised by rot_dim).
  Evidence: BF16 min cosine 0.999994.
- **Per-head delta scratch** — the parallel delta rule needs one delta slice
  per value head; a single shared slice silently skipped 15 heads. Caught
  by a 50-token logits comparison (cosine 0.24 → 0.995 after the fix).
- **Template flavour flag** — Qwen3 thinking mode appends nothing; Qwen3.5
  opens the reasoning block. `thinking_opens_block` encodes it; the Qwen3
  reranker prompt test caught the conflation.
- **Perf gate reported as not met** — 16T 19.42 tok/s vs ≥30 required
  (llama.cpp itself gets 10.95 @16T on this laptop; 47.06 @8T). No
  silent redefinition of the gate.

## Verification

| Claim | Command | Observed |
|---|---|---|
| Workspace tests | `INF_THREADS=4 cargo test --workspace` | 95 engine tests + all workspace suites pass |
| Format / lints | `cargo fmt --all -- --check`; `cargo clippy --workspace --all-targets -- -D warnings` | clean |
| BF16 parity | `MODEL=models/Qwen3.5-0.8B-BF16.gguf TOKENIZER=models/Qwen3.5-0.8B-tokenizer.json COSINE_FLOOR=0.999 OUT=/var/tmp/opencode/parity/qwen3.5-0.8b-bf16-fixed scripts/parity.sh` | min cosine 0.999994, top-1 5/5, tokenizer 200/200, chat 0.999991 — PASS |
| Q4_K_M parity | `MODEL=models/Qwen3.5-0.8B-Q4_K_M.gguf TOKENIZER=models/Qwen3.5-0.8B-tokenizer.json COSINE_FLOOR=0.99 OUT=/var/tmp/opencode/parity/qwen3.5-0.8b-q4_k_m-fixed scripts/parity.sh` | min cosine 0.998932, top-1 5/5, tokenizer 200/200, chat 0.998705 — PASS at the P2 Q4 floor; strict 0.999 roadmap floor missed by 0.00007 |
| 50-token prompt logits | oracle vs engine on the modes-check prompt ids | cosine 0.995370, top-1 match (was 0.237706 before the scratch fix) |
| Generation (non-thinking) | `SKIP_EMBED=1 scripts/modes-check.sh` on Q4_K_M | 200 tokens, 173 words, unique 0.64, top 5-gram 0.59% — coherent prose (transcript read) |
| Generation (thinking) | `inf run --thinking --max-tokens 200 --seed 42` | coherent reasoning block, stops on stop token |
| Decode throughput | `inf run` 128 tokens at 1/4/8/12/16 threads | 14.83 / 25.82 / 29.07 / 21.45 / **19.42 tok/s** — ≥30 @16T **NOT met** |
| Reference throughput | `llama-bench` on the same GGUF (tg64) | 4T 51.31, 8T 47.06, 12T 33.50, 16T 10.95 tok/s |

Artifacts: `/var/tmp/opencode/parity/qwen3.5-0.8b-{bf16,q4_k_m}-fixed/`,
`/var/tmp/opencode/modes/qwen3.5-0.8b-q4_k_m-fixed2/`,
`/var/tmp/opencode/p3/debug2/`.

## Risks and blockers

- **Perf gate open** (see above): closing the 8T gap to llama.cpp needs
  projection-dispatch / delta-rule vectorisation work; the 16-thread
  wording may need a founder decision.
- Chunk-64 GDN prefill deferred; the ≤1e-4 equivalence item stays open.
- MTP blocked: no `nextn` tensors in the pinned GGUF.
- wgpu GDN shaders (P4) remain the largest unproven risk.

## Uncommitted files

- Docs/state updates from this session (this handoff, `p3-gate.md`,
  `BENCHMARKS.md`, `CHANGELOG.md`, `activeContext.md`, `session-state.json`)
  — committed with the closing commit.

## Next actions

1. P3 perf follow-up: dispatch/vectorisation work toward llama.cpp's
   47 tok/s @8T, or take the 16-thread gate to the founder with the table
   in `docs/parity/p3-gate.md`.
2. P4: wgpu backend — CPU↔GPU parity harness, then GDN kernels.
3. Optional: chunk-64 prefill + equivalence test; fetch
   Qwen3-Embedding-0.6B for real-weight embedding sanity.

## Signposts for the next session

- Plan: `docs/plans/0001-roadmap.md` → **P4 — wgpu backend** (P3 perf item above)
- Spec: `docs/specs/0001-product-spec.md` §4; gate report `docs/parity/p3-gate.md`
- Last commits: `2118b8a` (fixes) on `e6b0a97` (P3 runtime), on `4e98a9e`
- Read first: `state/session-state.json`, this file, `docs/activeContext.md`
- Assets: `models/Qwen3.5-0.8B-{Q4_K_M,BF16}.gguf`, `models/Qwen3.5-0.8B-tokenizer.json`
- Gates: `scripts/parity.sh` (Q4_K_M floor 0.99, BF16 floor 0.999),
  `scripts/modes-check.sh` (`SKIP_EMBED=1` for the hybrid)
