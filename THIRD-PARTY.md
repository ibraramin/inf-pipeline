# Third-party notices

Inf-Pipeline is MIT-licensed (see `LICENSE`). This file records the provenance
of code and assets that are not original to this repository. Keep it current:
every new dependency or bundled asset must be added here in the phase that
introduces it.

## Code derived from tiny-infer

`crates/engine` is derived, in part, from **tiny-infer**
(<https://github.com/ibraramin/tiny-infer>), Copyright (c) 2026 Ibrar Amin,
licensed under the MIT License. The original copyright and permission notice
are reproduced in `LICENSE` and apply to the derived portions. Files imported
from tiny-infer keep a header noting the origin; the rewrite of the GGUF dtype
layer, tokenizer, kernels and model runtime is documented in
`docs/adr/0002-engine-stack.md` and `docs/RESEARCH.md`.

The 2026-12 audit of tiny-infer is published as
<https://github.com/ibraramin/tiny-infer/pull/2>.

## Code ported from llama.cpp

The P2/S7 fused quantized dot kernels in `crates/engine/src/simd.rs` (AVX2
paths for Q8_0×Q8_0, Q4_0×Q8_0, Q4_K×Q8_K, Q5_K×Q8_K and Q6_K×Q8_K, plus the
scale-shuffle tables and the Q8_K convention) are ports of **llama.cpp** at the pinned parity commit
`5c28615b8266246ce5859320fad5ca622682e4aa`, MIT License,
Copyright (c) 2023-2024 The ggml authors. The corresponding scalar references
in `crates/engine/src/quant.rs` follow llama.cpp's generic
`ggml_vec_dot_*_q8_*` implementations. The port is documented in the module docs of `crates/engine/src/simd.rs` and
validated by `crates/engine/tests/kernel_gate.rs` and
`crates/engine/tests/q4k_self_parity.rs`. The Qwen3.5 runtime in
`crates/engine/src/arch/qwen35.rs` is original Rust written against the same
pinned MIT reference (graph structure and formulas, cited per function) and
validated by the parity harness; no upstream code is copied.

## Model weights and tokenizers (not committed)

| Asset | License | Source |
|---|---|---|
| Qwen3.5-0.8B (Q4_K_M GGUF) | Apache-2.0 | `unsloth/Qwen3.5-0.8B-GGUF` |
| Qwen3.5-0.8B tokenizer.json | Apache-2.0 | `Qwen/Qwen3.5-0.8B` |
| Qwen3.5-2B (optional download) | Apache-2.0 | `unsloth/Qwen3.5-2B-GGUF` |
| Qwen3-Embedding-0.6B (Q8_0 GGUF) | Apache-2.0 | `Qwen/Qwen3-Embedding-0.6B-GGUF` |
| Qwen3-0.6B (dev/parity baseline) | Apache-2.0 | `Qwen/Qwen3-0.6B-GGUF` |
| Qwen3-0.6B Q4_K_M (generation baseline) | Apache-2.0 | `Qwen/Qwen3-0.6B-GGUF` |
| Qwen3-0.6B tokenizer.json (pinned) | Apache-2.0 | `Qwen/Qwen3-0.6B` |
| Qwen3-Reranker-0.6B (Q8_0 GGUF, community quant) | Apache-2.0 | `mradermacher/Qwen3-Reranker-0.6B-GGUF` (quant of `Qwen/Qwen3-Reranker-0.6B`; no official Qwen GGUF as of 2026-12-10) |

Weights are downloaded at build/install time and verified against the SHA-256
values in `models/manifest.json`; they are never committed to this repository.

## Committed quantization fixtures

`crates/engine/tests/data/qwen3-0.6b-{q4k,q6k}-*` are small raw super-block
slices (576 B / 840 B) of the Qwen3-0.6B Q4_K_M image above, with f32 golden
dequantizations. The goldens are produced by **llama.cpp** at the pinned parity
commit (`5c28615b8266246ce5859320fad5ca622682e4aa`), MIT License,
Copyright (c) 2023-2024 The ggml authors, via its `to_float` type traits; the
fixtures are numeric test data, not llama.cpp source. Regenerate with
`scripts/fixtures.sh`; provenance is recorded in
`crates/engine/tests/data/README.md`.

## Direct dependencies (added per phase)

| Crate | License | Purpose |
|---|---|---|
| `tokenizers` | Apache-2.0 | Byte-level BPE with the Qwen pre-tokenizer |
| Oniguruma (vendored via `tokenizers`' `onig` feature) | BSD-2-Clause | Regex engine behind the Qwen pre-tokenizer |
| `wgpu` + `naga` | MIT / Apache-2.0 | Portable GPU compute backend |
| `pollster` | MIT / Apache-2.0 | Blocking executor for wgpu setup/readback futures |
| `bytemuck`, `half`, `memmap2` | MIT / Apache-2.0 | Buffer views, f16, mmap |
| `rayon` | MIT / Apache-2.0 | CPU worker pool for row-parallel matvec (ADR 0008; already transitive via `tokenizers`) |
| `criterion` (dev-only) | Apache-2.0 / MIT | Kernel and decode benches |
| `axum` + `tokio` | MIT | OpenAI-compatible HTTP API |
| `rusqlite` (bundled SQLite) | MIT | Metadata, FTS5, vector index |
| `sqlite-vec` | MIT / Apache-2.0 | Exact vector search at demo scale |
| `pdf-extract`, `lopdf`, `docx-rs`, `html2text` | MIT | Document ingestion |
| `tauri` 2 (2.12.7 in Cargo.lock) + `tauri-plugin-dialog` (=2.3.2) + `tauri-plugin-fs` (=2.7.1; scoped write-text-file for chat export) | MIT / Apache-2.0 | Desktop shell (P7, `apps/desktop/src-tauri`); fs plugin added for Broom-round export fix (2.7.1 is newest rustc-1.92-compatible; 2.8.x needs rustc 1.94) |
| `@tauri-apps/api` (~2.12.5), `@tauri-apps/plugin-dialog` (~2.3.2), `@tauri-apps/plugin-fs` (~2.7.1) JS | MIT / Apache-2.0 | Tauri JS bindings (P7; api/plugin-fs in Broom round) |
| `sha2` | MIT / Apache-2.0 | SHA-256 file verification in the desktop core (P7) |
| `react`, `react-dom`, `react-markdown`, `remark-gfm`, `lucide-react` | MIT (lucide: ISC) | Desktop frontend (`apps/desktop`) |
| `vite`, `@vitejs/plugin-react`, `typescript`, `tailwindcss` v4 + `@tailwindcss/vite`, `@tauri-apps/cli` (dev-only) | MIT / Apache-2.0 | Frontend build tooling (P7) |
| `serde`, `toml`, `schemars` | MIT / Apache-2.0 | Config schema and settings |
| `toml` (+ transitive `toml_edit`, `toml_datetime`, `serde_spanned`, `winnow`) | MIT / Apache-2.0 | TOML parsing/serialization for `inf-config` (P8) |
| `toml_write` 0.1.2 (transitive via `toml_edit`) | MIT / Apache-2.0 | TOML serialization support for the `toml`/`toml_edit` stack used by `inf-config` (P8) |

`byte-bpe` (MIT) was used by tiny-infer v0.1 but is **not** used here: it cannot
represent the Qwen pre-tokenizer or special tokens (see the audit, F3–F5).
