# Inf-Pipeline

**A fully local AI workspace built from scratch — inference engine, RAG, desktop app, installers.**

Inf-Pipeline is a portfolio-grade demonstration of the whole LLM pipeline: a
from-scratch Rust inference engine for current-generation small models, a
citation-grounded retrieval pipeline, a polished desktop chat interface, and
one-click Windows/Linux packages. Every performance, quality and parity claim in
this repository is backed by a reproducible gate — logits against llama.cpp,
benchmarks against a pinned oracle, and a RAG evaluation harness with a
committed report.

**Status: Phase 0 (scaffold).** No runnable app yet. The roadmap, specifications
and gates land first, on purpose; implementation starts in Phase 1.
See [`docs/plans/0001-roadmap.md`](docs/plans/0001-roadmap.md).

## The four pillars (+ one)

| Pillar | What ships |
|---|---|
| **Engine** | Custom GGUF loader, fused Q4_K/Q6_K/Q5_K/Q4_0/Q8_0 kernels, AVX2+FMA CPU path (AVX-512/NEON deferred until validating hardware), one portable wgpu GPU backend (Vulkan/DX12), KV cache, MTP speculative decoding (gated), OpenAI-compatible server |
| **RAG** | Structure-aware ingestion, contextual chunks, hybrid dense + BM25 with RRF, reranking, multi-query retrieval, quote-validated citations, local eval harness |
| **App** | Tauri 2 + React chat: streaming, thinking mode, citations and source inspector, document manager, retrieval debug view, export |
| **Packaging** | CI release pipeline (`release.yml`) building Linux deb/AppImage and Windows NSIS (offline + web) installers with offline model bundle and first-run verification; Linux artifacts smoke-gated locally, Windows installers CI-built only and not yet published/verified — see [`docs/PACKAGING.md`](docs/PACKAGING.md) |
| **Customization** | Config-first (`config.toml` + schema), model import, personas, theme packs, retrieval knobs, recipes, portable mode |

## Model targets

- **Chat:** Qwen3.5-0.8B (hybrid Gated DeltaNet + full attention, 262k context,
  thinking mode, MTP head), Q4_K_M — 532 MB.
- **Embeddings:** Qwen3-Embedding-0.6B, Q8_0 — 639 MB.
- **Reranker (optional):** Qwen3-Reranker-0.6B on GPU; fusion/MMR by default on CPU.
- **Optional:** Qwen3.5-2B for stronger machines.

All assets are Apache-2.0. See [`models/manifest.json`](models/manifest.json)
for pinned sizes and SHA-256 values.

## Architecture

```text
React + Tauri UI ── IPC ── app core ──┬── inf-engine (CPU SIMD / wgpu)
                                      ├── inf-rag (SQLite FTS5 + vectors)
                                      └── inf-server (OpenAI-compatible API, optional)
```

Details: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). Decisions and their
evidence: [`docs/adr/`](docs/adr/). Research digest: [`docs/RESEARCH.md`](docs/RESEARCH.md).

## Repository layout

```text
crates/engine     from-scratch inference engine (successor to tiny-infer)
crates/rag        ingestion, index, retrieval, citations, evaluation
crates/server     OpenAI-compatible HTTP API
crates/cli        model fetch, run, serve, bench, eval
app/              Tauri 2 desktop application (added in Phase 7)
models/           manifest + fetch script (weights are never committed)
docs/             north star, architecture, ADRs, specs, plans, config, benchmarks, audit
state/            session state and handoff notes (append-only memory)
```

## Evidence gates

| Gate | Command | Status |
|---|---|---|
| Build + tests | `cargo test --workspace` | Phase 0: manifest contract tests |
| Logit parity vs llama.cpp | `scripts/parity.sh` | Phase 1 |
| Kernel performance | `cargo bench -p inf-engine` | Phase 2 |
| RAG quality | `cargo run -p inf-cli -- eval` | Phase 6 |
| Installer smoke test | `scripts/smoke.sh` | Phase 9 |

## Ancestor

The engine began as [tiny-infer](https://github.com/ibraramin/tiny-infer)
(MIT, v0.1.0): a CPU-only Qwen2.5 decoder that proved logit parity with
llama.cpp. This project keeps the parity discipline, fixes the defects found in
the 2026-12 audit ([PR #2](https://github.com/ibraramin/tiny-infer/pull/2)),
and grows the scope to a full local AI pipeline.

## License

MIT — see [`LICENSE`](LICENSE) and [`THIRD-PARTY.md`](THIRD-PARTY.md).
