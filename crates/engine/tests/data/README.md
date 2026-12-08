# Real-file quantization fixtures

These files are slices of `models/Qwen3-0.6B-Q4_K_M.gguf`, used by
`crates/engine/tests/quant_fixtures.rs` as a differential test of the scalar
dequantization kernels against llama.cpp.

| File | Source tensor | Type | Values |
|---|---|---|---|
| `qwen3-0.6b-q4k-ffn-gate.raw.bin` | `blk.0.ffn_gate.weight` | Q4_K, 4 super-blocks | 1024 |
| `qwen3-0.6b-q4k-ffn-gate.f32.bin` | golden (`ggml_get_type_traits(Q4_K)->to_float`) | f32 | 1024 |
| `qwen3-0.6b-q6k-token-embd.raw.bin` | `token_embd.weight` (row 0..3) | Q6_K, 4 super-blocks | 1024 |
| `qwen3-0.6b-q6k-token-embd.f32.bin` | golden (`ggml_get_type_traits(Q6_K)->to_float`) | f32 | 1024 |

Provenance: Qwen3-0.6B (Apache-2.0, `Qwen/Qwen3-0.6B-GGUF`), Q4_K_M image pinned
in `models/manifest.json`; goldens produced by llama.cpp
`5c28615b8266246ce5859320fad5ca622682e4aa` (`to_float`), the pinned parity oracle.

Regenerate with `scripts/fixtures.sh`. The raw slices are 576 B (Q4_K) and
840 B (Q6_K); the f32 goldens are 4 KiB each.
