# Parity report — Qwen3-0.6B Q8_0 (P1 gate)

Run: 2026-12-08T13:05:46Z · Session 4 · verdict **PASS**

## Provenance

| Item | Value |
|---|---|
| Model | `models/Qwen3-0.6B-Q8_0.gguf` (Qwen3-0.6B-Instruct, Apache-2.0) |
| Tokenizer | `models/Qwen3-0.6B-tokenizer.json` |
| Oracle | llama.cpp `5c28615b8266246ce5859320fad5ca622682e4aa`, CPU-only, `/var/tmp/opencode/llama.cpp` |
| Engine | `inf-engine` at the commit that introduced `scripts/parity.sh` |
| Threads | 16 |
| Artifacts | `/var/tmp/opencode/parity/qwen3-0.6b-q8_0/` |

Command:

```bash
scripts/parity.sh
```

Both sides consume the *same* token ids per prompt (the oracle tokenizes
`scripts/parity/prompts.txt` once), so the logits gate isolates model math from
tokenizer differences; tokenization is gated separately.

## Logits gate — cosine ≥ 0.999, top-1 ≥ 4/5

| Case | Prompt | Positions | Cosine | RMSE | Max diff | Top-1 |
|---|---|---|---|---|---|---|
| 0 | `The capital of France is` | 5 | 0.999834 | 0.07023 | 0.33355 | 12095 = 12095 |
| 1 | `def fibonacci(n):` | 4 | 0.999725 | 0.06521 | 0.30985 | 198 = 198 |
| 2 | `1, 2, 3, 5, 8, 13,` | 18 | 0.999161 | 0.10798 | 0.36967 | 220 = 220 |
| 3 | `Explain in one sentence why the sky is blue.` | 11 | 0.999632 | 0.07788 | 0.37064 | 576 = 576 |
| 4 | `Qwen is a large language model developed by` | 9 | 0.999877 | 0.11156 | 0.60159 | 54364 = 54364 |

- Minimum final-position cosine: **0.999161** (floor 0.999).
- Top-1 agreement: **5/5** (floor 4/5).
- Per-position cosine is lower early in the sequence (min 0.9387 at case 0
  position 0) because llama.cpp quantizes activations to Q8_0 inside its
  `vec_dot` kernels while the P1 engine keeps f32 activations; the final
  position — the one that drives generation — clears the gate on every case.
  P2 aligns this exactly by adding the Q8_0 activation path.

## Tokenizer differential — 200/200 exact

`scripts/parity/gen_strings.py` generates a fixed 200-string corpus (prose,
contractions, code, numbers, whitespace, CJK, RTL, emoji, ZWJ sequences,
combining marks). Engine ids equal llama.cpp ids on every line.

Known boundary: `tokenizer.json` pins an NFC normalizer, which the engine
applies (HF-faithful); llama.cpp does not implement BPE normalizers. The corpus
therefore avoids base+mark sequences that NFC would compose (for example
`e` + U+0301), and keeps combining marks on non-composing bases instead.

## Reproduce

```bash
# Builds tools/oracle/build/logits against the pinned checkout, then runs both gates.
scripts/parity.sh

# Or reuse a built oracle:
scripts/parity.sh --skip-oracle-build
```

Environment overrides: `MODEL`, `TOKENIZER`, `LLAMA_CPP`, `OUT`, `THREADS`.
