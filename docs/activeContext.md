# Active context

Updated: 2026-12-08 (Session 4 closed)

## Current task

**P1 — engine foundations + Qwen3 dense, in progress.** The engine compiles and
57 tests pass; the Qwen3-0.6B Q8_0 parity gate is green (tokenizer 200/200
exact, logits min cosine 0.999161, top-1 5/5). Remaining P1: embedding and
reranker modes, `inf run` / `inf embed`, a coherent 200-token generation check,
and a chat-template parity case.

## Recent decisions

- Engine foundation committed (`0b9d3e4`): tokenizer, chat, parity and
  `arch::qwen3`; the Session 1 WIP is preserved in that commit.
- Parity gate PASS (`118c74a`) against llama.cpp `5c28615`; report committed at
  `docs/parity/qwen3-0.6b-q8_0.md`.
- Engine follows the `tokenizer.json` NFC normalizer (HF-faithful); llama.cpp
  does not normalize BPE input, so the differential corpus excludes
  NFC-composable base+mark sequences.
- llama.cpp quantizes activations to Q8_0, so early-position cosine dips to
  0.9387; the final-position gate passes and P2 aligns the activation path.
- Four Session 1 GGUF test bugs fixed (IQ3_S size 110, data-base alignment,
  aligned overlap case); the dtype table and parser were already correct.

## In progress

- Nothing; the burst is closed and the working tree is clean.

## Next

1. Embedding mode (last-token pooling, L2, instruction prefix) and reranker
   yes/no scoring on the Qwen3 runtime.
2. CLI `inf run` / `inf embed`; coherent 200-token generation on Q4_K_M; add a
   chat-template parity case, then sign off P1.
3. Pin the Qwen3-0.6B tokenizer + dense parity models in `models/manifest.json`;
   extract a committed Q4_K real-file fixture.

## Blockers

- None. `inf-engine` is green; parity artifacts live under
  `/var/tmp/opencode/parity/qwen3-0.6b-q8_0/`.
