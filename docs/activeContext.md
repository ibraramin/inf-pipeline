# Active context

Updated: 2026-12-08 (Session 3 closed)

## Current task

**P1 — engine foundations + Qwen3 dense, in progress.** Session 3 diagnosed and
contained the 2026-12-07/08 output failure, added the live guard and output cap,
and restored the working tree into `Inf-Pipeline-Fixed`. No engine code changed:
`inf-engine` is still red (E0583 for `arch`, `chat`, `parity`, `tokenizer`).

## Recent decisions

- Root cause: the model's CoT quoted the Qwen3 reasoning sentinels; the serving
  layer matched the sentinel as its reasoning delimiter and exposed the rest of
  the CoT as the answer, which then collapsed into a repetition loop.
- Live guard: `scripts/agent/repetition_guard.py`; default interrupt
  `opencode api POST /api/session/<id>/interrupt`; 2 strikes; calibrated on the
  real 566 KB / 110 KB artifacts.
- Output cap: `opencode-go/deepseek-v4.1-flash` → `limit.output = 32768` in
  `~/.config/opencode/opencode.json` (backup kept; next start).
- Sentinel convention: no raw Qwen think sentinels in prose/docs/source; use
  `concat!` fragments or escaped notation (`docs/AGENT-SAFEGUARDS.md`).
- Restore: `../Inf-Pipeline` → `Inf-Pipeline-Fixed` with history, docs/state,
  engine WIP; weights symlinked.

## In progress

- Engine WIP uncommitted: `gguf.rs`, `quant.rs`, `ops.rs`, `sampling.rs`,
  `kv_cache.rs`, plus modified `Cargo.toml` / `lib.rs` / `Cargo.lock`.
- `cargo check -p inf-engine` fails on the four missing modules.
- Guard stopped at EOL; the next session must restart it.

## Next

1. Write `tokenizer.rs` (tokenizers 0.23), `chat.rs` (Qwen3 ChatML +
   `enable_thinking`), `parity.rs`, `arch/mod.rs`, `arch/qwen3.rs`; make
   `cargo test -p inf-engine` green; commit.
2. Add `tools/oracle/logits.cpp` + `scripts/parity.sh`; run Qwen3-0.6B Q8_0
   parity (cosine ≥ 0.999, top-1 ≥ 4/5) and the 200-string tokenizer
   differential.
3. Finish P1: embedding/reranker modes, `inf run` / `inf embed`, coherent
   200-token generation, gate sign-off.

## Blockers

- `inf-engine` build red until the four missing modules land.
- Guard only watches; output cap applies on next start.
- The 16 GB opencode DB is unpruned (optional maintenance).
