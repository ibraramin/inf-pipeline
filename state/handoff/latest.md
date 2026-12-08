# Session handoff — 2026-12-08 (Session 4, engine foundation + parity gate)

## Objective

Land the four missing engine modules so `inf-engine` compiles, commit the
Session 1 WIP, then build the llama.cpp oracle and run the P1 gate on
Qwen3-0.6B Q8_0 (logits cosine ≥ 0.999, top-1 ≥ 4/5) plus the 200-string
tokenizer differential.

## Phase

P1 — Engine foundations + Qwen3 dense. **Partial**: the runtime and parity gate
are done; embedding/reranker modes, the CLI and the generation gate remain.

## Decisions made

- **Engine foundation** (`0b9d3e4`): `tokenizer.rs` (tokenizers 0.23 adapter,
  resolved ChatML ids, tokenizer.json NFC normalizer), `chat.rs` (native Qwen3
  ChatML + `enable_thinking` soft switch), `parity.rs` (cosine/RMSE/top-k and
  the gate report), `arch/qwen3.rs` (GGUF config, per-head QK-RMSNorm, GQA,
  split-half RoPE, SwiGLU, tied output, prefill, incremental decode,
  last-token embed). Weights stay in GGUF quantization; `ops::matvec`
  dequantizes per row, so resident memory is the file size.
- **Parity gate** (`118c74a`): oracle `tools/oracle/logits.cpp` linked against
  llama.cpp `5c28615` (CPU-only, flash attention disabled); both sides consume
  the same pre-tokenized ids so the logits gate isolates model math.
- **NFC boundary**: the engine applies the `tokenizer.json` normalizer
  (HF-faithful); llama.cpp does not implement BPE normalizers. The differential
  corpus therefore excludes base+mark sequences that NFC would compose and
  keeps combining marks on non-composing bases.
- **GGUF test fixes**: IQ3_S `type_size` is 110 (`sizeof(block_iq3_s)`), the
  tensor-data base must be alignment-padded, and the overlap case needs aligned
  offsets. Parser and dtype table were already correct.

## Verification

| Claim | Command | Observed |
|---|---|---|
| Engine builds and tests pass | `cargo test -p inf-engine` | 57 passed, 0 failed; real `Qwen3-0.6B-Q8_0.gguf` load test passes |
| Workspace is green and formatted | `cargo test --workspace`; `cargo fmt --all -- --check` | 2 + 57 passed; fmt clean |
| Engine foundation committed | `git show --stat 0b9d3e4` | 14 files, +4637/−17 |
| Tokenizer differential | `scripts/parity.sh` | `tokenizer differential: 200/200 exact` |
| Logits gate | `scripts/parity.sh` | min cosine 0.999161 (≥ 0.999), top-1 5/5 (≥ 4/5) → PASS |
| Oracle at the pinned commit | `git -C /var/tmp/opencode/llama.cpp rev-parse HEAD` | `5c28615b8266246ce5859320fad5ca622682e4aa` |
| Parity work committed | `git log -1` | `118c74a` |
| Guard restarted for this session | `pgrep -af repetition_guard` | watcher PID 2261808 on `ses_daa5ffd25ffe…` |

Artifacts: `/var/tmp/opencode/parity/qwen3-0.6b-q8_0/` (strings, token dumps,
`oracle.bin`, `rust.bin`, `report.txt`); committed report at
`docs/parity/qwen3-0.6b-q8_0.md`.

## Risks and blockers

- No blockers. `inf-engine` is green and the P1 parity gate passes.
- Early-position cosine dips to 0.9387 because llama.cpp re-quantizes
  activations to Q8_0; the final-position gate passes, and P2 aligns the
  activation path.
- The differential corpus intentionally avoids NFC-composable base+mark pairs.
- The 32k output cap is active this session; the watcher detects runaway output
  after ~4 KiB and depends on the local opencode API for the interrupt.

## Uncommitted files

- None after the EOL commit.

## Next actions

1. Finish P1: embedding mode (last-token pooling, L2, instruction prefix) and
   reranker yes/no scoring on the Qwen3 runtime.
2. Add `inf run` / `inf embed` to the CLI; run a coherent 200-token generation
   check on `models/Qwen3-0.6B-Q4_K_M.gguf`.
3. Add a chat-template parity case (render ChatML, encode, compare logits) and
   sign off the P1 gate.
4. Validate the dtype layer against the real Q8_0 file and extract the
   committed Q4_K fixture; record attribution in `THIRD-PARTY.md`.
5. Pin the Qwen3-0.6B tokenizer and dense parity models in
   `models/manifest.json`.
6. Optional maintenance: prune the opencode event table + VACUUM after a backup.

## Signposts for the next session

- Plan: `docs/plans/0001-roadmap.md` → **P1 — Engine foundations + Qwen3 dense**
- Spec: `docs/specs/0001-product-spec.md` §3.1, §4
- Architecture: `docs/ARCHITECTURE.md` → engine pipeline, `qwen3` section
- Last commit: use `git log -1` (EOL commit follows `118c74a`)
- Read first: `state/session-state.json`, this file, `docs/activeContext.md`,
  `docs/AGENT-SAFEGUARDS.md`
- Oracle checkout: `/var/tmp/opencode/llama.cpp` at `5c28615` (CPU-only)
- Assets: model weights and tokenizer JSON are symlinked under `models/`
- Working tree: clean; `cargo test -p inf-engine` is the fast gate,
  `scripts/parity.sh` is the parity gate
- Guard: restart the watcher at session start; output cap 32768 is active
