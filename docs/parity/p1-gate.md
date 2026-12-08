# P1 gate — engine foundations + Qwen3 dense

Run: 2026-12-08 · Session 5 · verdict **PASS**

P1's definition of done (`docs/plans/0001-roadmap.md` → P1): the Qwen3 dense
runtime is parity-proven against llama.cpp, the tokenizer differential is
exact, embedding mode is sane, and a coherent 200-token generation runs on the
dev baseline. Every claim below is a command in this repository.

## Gate results

| # | Gate | Command | Observed |
|---|---|---|---|
| 1 | Tokenizer differential, 200 strings | `scripts/parity.sh` | **200/200 exact** |
| 2 | Logits parity, 5 prompts, Qwen3-0.6B Q8_0 | `scripts/parity.sh` | min cosine **0.999161** (floor 0.999); top-1 **5/5** |
| 3 | Chat-template case (render ChatML → encode → score) | `scripts/parity.sh` | 44 tokens; ids **1/1 exact** vs llama.cpp; cosine **0.999749**, top-1 match (785) |
| 4 | Coherent 200-token generation, Qwen3-0.6B Q4_K_M | `scripts/modes-check.sh` | **200 tokens**, 163 words, unique ratio 0.56, top 5-gram 1.89%, **5.80 tok/s**; repetition guard not applicable at 973 B (< 4096 B floor) — diversity/5-gram checks carry the gate |
| 5 | Embedding sanity | `scripts/modes-check.sh` | paraphrase **0.8876** > unrelated **0.7942** (margin 0.05); 1024 dims, L2 norm **1.000000** |
| 6 | Q4_K/Q6_K scalar kernels vs llama.cpp | `cargo test -p inf-engine --test quant_fixtures` | 4 + 4 real super-blocks **bit-exact** vs `to_float` |
| 7 | Workspace | `cargo test --workspace` | **74 passed, 0 failed** (66 engine lib, 3 quant fixtures, 3 CLI, 2 manifest) |

The detailed logits report for gate 2/3 is committed at
`docs/parity/qwen3-0.6b-q8_0.md`; the fresh run's `report.txt` is under
`/var/tmp/opencode/parity/qwen3-0.6b-q8_0/`.

## Gate 4: generation transcript (excerpt)

Prompt: *"Explain in plain language how a computer executes a program: how the
CPU fetches an instruction, decodes it, and produces output. Keep it under two
hundred words and do not use lists."*

Deterministic sampler (`--seed 42`, temperature 0.7, top-k 20, top-p 0.9),
non-thinking template, 5.80 tok/s, stopped at the 200-token cap:

> When a computer executes a program, the process involves several key steps.
> First, the **CPU** reads the program from memory, which is stored in a memory
> location. The CPU then **fetches** this program to execute it.
>
> Next, the CPU **decodes** the instruction. Instructions in a program are
> encoded in binary, and the CPU uses a special instruction set to interpret
> them. This decoding process allows the CPU to understand what action needs to
> be taken, like adding a number or performing a mathematical operation.
>
> Once the instruction is decoded, the CPU **executes** the operation. Depending
> on the type of operation, the CPU performs the calculation or processes data
> and stores the result in a register or in memory. This results in the
> **output**.

Full transcript: `/var/tmp/opencode/modes/qwen3-0.6b-q4_k_m/generation.txt`;
throughput is the `inf run:` line in `generation.stderr`, and the persisted
verdicts for diversity, 5-gram share, guard applicability, cosine margins and
L2 norm are in `modes-report.txt` next to it.

## Scope and honest limits

- **Q4_K/Q6_K landed in P1, not P2.** Q4_K_M is the dev baseline named by the
  phase gate, but the Session-1 scalar reference implemented Q4_0..Q8_1 only.
  Q4_K (144 B) and Q6_K (210 B) dequantization and fused row dots were added
  with real-file, oracle-generated fixtures (`scripts/fixtures.sh`). P2 still
  owns the fused SIMD/GEMM kernels and the activation-quantization path.
- **Early-position cosine** dips to 0.9387 because llama.cpp re-quantizes
  activations to Q8_0 while P1 keeps f32 activations. The final-position gate
  (the one that drives generation) clears 0.999 on every case; P2 closes this.
- **Reranker** prompt rendering, `yes`/`no` id resolution and the `P(yes)`
  sigmoid are implemented and unit-tested, but not scored on real weights:
  Qwen3-Reranker-0.6B has no pinned GGUF yet (`models/manifest.json` →
  `pending`; Phase 6 pins source/size/SHA-256).
- **Embedding sanity uses the Qwen3-0.6B chat baseline**, not
  Qwen3-Embedding-0.6B (pinned in the manifest but not fetched in this
  workspace). It proves pooling/normalization/instruction plumbing and ranking
  direction; Phase 6 re-runs it on the embedding weights.
- **Generation is scalar CPU** by design in P1 (5.80 tok/s). P2's kernels and
  P4's wgpu path own the throughput targets. Throughput is not a P1 gate, so the
  number is recorded from the persisted run, not treated as a threshold.

## Review panel

Parallel panel at `9c7d5a0`: two reviewers (R1 correctness, R2 contracts/security)
and two requirements lanes (Q1 verbatim scope, Q2 evidence), plus a fresh
confirmation lane (R3). Round 1: R1 **APPROVE**, Q1 **APPROVED**; R2 and Q2
blocked on real findings — repeated `--only` silently ignored, a stale
throughput number, an inert `<4 KiB` repetition-guard claim, unpersisted mode
verdicts, and a warning-only oracle pin. After fixes `a0abd8d`..`9c7d5a0`:
R2 **APPROVE**, Q2 **APPROVED**, R3 retry **APPROVE**. The first R3 run
degenerated into a repetition loop and was discarded; the retried lane is the
one counted. No unresolved blocking findings.

## Reproduce

```bash
cargo test --workspace                          # gates 6, 7
scripts/parity.sh                               # gates 1-3 (oracle at 5c28615)
scripts/modes-check.sh                          # gates 4-5 (release build)
scripts/fixtures.sh                             # regenerate Q4_K/Q6_K fixtures
```

`scripts/fetch-models.sh --only qwen3-0.6b-tokenizer` and
`--only qwen3-0.6b-q4_k_m` were exercised: both are SHA-256 pinned and verified
against the local assets.

## Provenance

| Item | Value |
|---|---|
| Model (parity) | `models/Qwen3-0.6B-Q8_0.gguf`, SHA-256 `9465e63a…b031` |
| Model (generation) | `models/Qwen3-0.6B-Q4_K_M.gguf`, SHA-256 `ac2d9771…524a`, 396,705,472 B |
| Tokenizer | `models/Qwen3-0.6B-tokenizer.json`, SHA-256 `aeb13307…dae4` |
| Oracle | llama.cpp `5c28615b8266246ce5859320fad5ca622682e4aa`, CPU-only |
| Engine | commits `3664870` (quant), `461f66e` (modes), `27dc71d` (CLI), `0c9b863` (chat parity), `09e93f7` (pins) |
| Threads | 16 |
