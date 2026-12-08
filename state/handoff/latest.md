# Session handoff — 2026-12-08 (Session 1, partial)

## Objective

Session 1 of P1: import the tiny-infer seams, rewrite the GGUF dtype layer with
real-file fixtures, add the tokenizer adapter + Qwen chat template, and bring up
Qwen3-0.6B Q8_0 CPU parity against the pinned llama.cpp oracle.

## Phase

**P1 — engine foundations + Qwen3 dense. In progress (partial).**
Session S1 landed the numerical substrate only; the model runtime is not yet
wired. Session 1 was cut short by a model-side generation failure (repeated-token
loop), not by a code or design problem. The work-burst is re-based into S2.

## Done this session

- **GGUF dtype layer rewritten** (`crates/engine/src/gguf.rs`): every dtype id
  0–43 from the pinned llama.cpp commit (`5c28615b…`), per-type block and byte
  sizes, exact tensor extents, alignment/monotonicity/non-overlap validation,
  unknown dtype = parse-time error (audit F1/F2), numeric metadata arrays kept
  (F4), mmap-backed reader with owned-bytes fallback for fixtures.
- **Scalar quant oracles** (`quant.rs`): F32/F16/BF16/F64, Q4_0/Q4_1,
  Q5_0/Q5_1, Q8_0/Q8_1 dequantization and row dots.
- **Kernels** (`ops.rs`): RMSNorm, stable softmax, SiLU, precomputed Neox RoPE
  table, row-parallel matvec with `INF_THREADS` override.
- **Sampler** (`sampling.rs`): seeded xorshift64*, temperature/top-k/top-p/min-p,
  greedy argmax.
- **KV cache** (`kv_cache.rs`): GQA-aware f32 rows, growth + reset + byte count.
- **Assets staged (not committed):** `models/Qwen3-0.6B-Q8_0.gguf` verified
  against the manifest SHA; `models/Qwen3-0.6B-tokenizer.json` downloaded
  (SHA-256 `aeb13307…`), not yet pinned in the manifest;
  `models/Qwen3-0.6B-Q4_K_M.gguf` downloaded as the Q4_K fixture source
  (SHA-256 `ac2d9771…`).
- **Oracle built:** llama.cpp `5c28615b…` configured and built CPU-only at
  `/var/tmp/opencode/llama.cpp` (`build/bin/libllama.so`).
- **Type-table verification:** a C++ `sizeof(block_*)` probe against
  `ggml-common.h` confirmed all 27 block sizes used by `DType::type_size`.

## Not done (S2 scope)

- `tokenizer.rs`, `chat.rs`, `parity.rs`, `arch/mod.rs`, `arch/qwen3.rs` — all
  declared in `lib.rs`, none written yet. **`cargo check -p inf-engine` fails**
  on the four missing modules (E0583); the crate does not compile.
- Real-file GGUF fixture extraction and the committed Q4_K slice.
- Oracle logits tool (`tools/oracle/logits.cpp`) and `scripts/parity.sh`.
- Tokenizer fuzz corpus + goldens (200+ strings vs llama.cpp).
- CLI (`inf info/tokenize/run`).
- Qwen3-0.6B parity run (cosine ≥ 0.999, top-1 ≥ 4/5) and 200-token generation.

## Verification

| Claim | Command | Observed |
|---|---|---|
| Q8_0 asset matches the manifest | `scripts/fetch-models.sh --only qwen3-0.6b-q8` | `Qwen3-0.6B-Q8_0.gguf.part: OK`; verified 1 asset |
| Real file metadata read back | `python3 /var/tmp/opencode/gguf_inspect.py models/Qwen3-0.6B-Q8_0.gguf` | 310 tensors (197 Q8_0, 113 F32), 28 layers, 16/8 heads, head_dim 128, RoPE θ=1e6, tied embeddings |
| Dtype block sizes match llama.cpp | `g++` + `sizeof(block_*)` probe on `ggml-common.h` | 27/27 sizes match `DType::type_size` (q3_K 110, iq3_s 110, q4_K 144, …) |
| llama.cpp oracle revision | `git rev-parse --short HEAD` in `/var/tmp/opencode/llama.cpp` | `5c28615` |
| Engine build | `cargo check -p inf-engine` | **FAILED** — E0583 for `arch`, `chat`, `parity`, `tokenizer`; one E0502 in `kv_cache::reserve` fixed afterwards |
| Type-table unit tests | `cargo test -p inf-engine gguf` | not run: crate does not compile |
| Tokenizer asset hash | `sha256sum models/Qwen3-0.6B-tokenizer.json` | `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4` |
| Q4_K_M source hash | `sha256sum models/Qwen3-0.6B-Q4_K_M.gguf` | `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a` |

No screenshot gate applies: this session changed no user-facing surface.

## Decisions made

- Mirror `enum ggml_type` **exactly** at the pinned commit rather than the older
  table: ids 40 (NVFP4), 41 (Q1_0), 42 (Q2_0), 43 (F8_E4M3) are now known, and
  the removed ids 4/5/31–33/36–38 are hard parse errors.
- The reader keeps metadata arrays in full (F4), even though the tokenizer uses
  `tokenizer.json` — the GGUF vocab remains inspectable and comparable.
- P1's matvec is a scalar reference with row-parallel threads; fused SIMD
  kernels stay in P2, as the roadmap requires.
- `llama.cpp` KV cache type will be pinned to f32 in the oracle tool so the
  parity comparison isolates the model math, not KV storage rounding.

## Risks and blockers

- **Blocker:** `inf-engine` does not compile until the four missing modules
  land. This is the first action of S2.
- Tokenizer divergence vs llama.cpp's `qwen2` pre-tokenizer remains the main
  correctness risk; the 200-string differential is the gate.
- The 639 MB Q8_0 file dequantized to f32 would need ≈2.4 GB; the engine must
  keep weights packed and use `dot_row` (already implemented) to stay inside the
  14 GB box shared with the oracle.
- Session-1 generation failure cost roughly one session of schedule; recorded in
  `state/session-state.json` open_risks.

## Uncommitted files

```
M  Cargo.lock
M  crates/engine/Cargo.toml
M  crates/engine/src/lib.rs
?? crates/engine/src/gguf.rs
?? crates/engine/src/quant.rs
?? crates/engine/src/ops.rs
?? crates/engine/src/sampling.rs
?? crates/engine/src/kv_cache.rs
```

`models/*.gguf` and `models/*/tokenizer.json` are git-ignored by design.

## Next actions

1. **S2 first:** write `tokenizer.rs`, `chat.rs`, `parity.rs`, `arch/mod.rs`,
   `arch/qwen3.rs`; make `cargo test -p inf-engine` green.
2. Pin `qwen3-0.6b-tokenizer` in `models/manifest.json` with the hash above.
3. Add the real-file GGUF integration test (full Q8_0 file) and commit the
   extracted Q4_K fixture with a `THIRD-PARTY.md` row.
4. Build `tools/oracle/logits.cpp` + `scripts/parity.sh`; run the P1 gate
   (cosine ≥ 0.999, top-1 ≥ 4/5) and the tokenizer differential.
5. Then the rest of P1 from the roadmap: embedding/reranker modes, `inf embed`,
   coherent 200-token generation, gate sign-off.

## Signposts for the next session

- Plan: `docs/plans/0001-roadmap.md` → **P1 — Engine foundations + Qwen3 dense**.
- Spec: `docs/specs/0001-product-spec.md` §3.1, §4.
- Architecture: `docs/ARCHITECTURE.md` → Engine pipeline, `qwen3` section.
- Read first: `state/session-state.json`, this file, `docs/activeContext.md`.
- Oracle checkout: `/var/tmp/opencode/llama.cpp` at `5c28615` (built).
- Assets: `models/Qwen3-0.6B-Q8_0.gguf`, `models/Qwen3-0.6B-tokenizer.json`,
  `models/Qwen3-0.6B-Q4_K_M.gguf` (all SHA-verified or hash-recorded above).
- Working tree: engine WIP uncommitted; docs/state committed separately.
