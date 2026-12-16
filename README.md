# Minerva

**A local AI workspace with a from-scratch Rust inference engine.**

Minerva runs small Qwen3/Qwen3.5 models entirely on your machine — chat,
embedding and reranking through its own GGUF inference engine, plus
citation-grounded answers over your own documents. No telemetry, no account,
no cloud round-trip. (Product renamed from Inf-Pipeline to Minerva;
repository, crate and binary names keep the old identifiers for data
continuity.) Every performance, quality and parity claim in this
repository is backed by a reproducible gate, including the ones that failed.

![Minerva chat](docs/assets/hero-chat.png)

![Minerva 32-second tour](docs/assets/minerva-intro.gif)

🎬 [Watch the tour as MP4 (3840×2400)](docs/assets/minerva-intro.mp4)

## Features

- **From-scratch inference engine** (`inf-engine`): mmap GGUF reader with
  validated tensor bounds, fused AVX2 quantized kernels (Q4_K/Q5_K/Q6_K/Q4_0/Q8_0),
  Qwen3 dense and Qwen3.5 hybrid (Gated DeltaNet + attention) runtimes, KV cache,
  seeded sampling, and a portable wgpu backend kept honest by parity gates.
- **Citation-grounded RAG** (`inf-rag`): Markdown/text/HTML ingestion,
  structure-aware chunking, SQLite FTS5 + dense hybrid retrieval with RRF,
  optional cross-encoder reranking and MMR, mechanically quote-validated
  citations, and typed abstention when evidence is insufficient.
- **Desktop app** (Tauri 2 + React): streaming chat, cited Q&A with a source
  drawer, document manager, retrieval inspector, model manager with SHA-256
  verification and custom GGUF import, first-run wizard, personas, theme
  packs and recipes. The engine runs in-process.
- **OpenAI-compatible server** (`inf-server`): `/v1/chat/completions`
  (streaming), `/v1/embeddings`, `/v1/rerank`, `/v1/models` — loopback by
  default, bearer token required for non-loopback binds.
- **Config-first customisation** (`inf-config`): one typed `config.toml`
  (validated, schema-published) behind every UI control, CLI flag and server
  knob, with live/reload/restart tiers and honest "stored vs effective" badges.
- **CLI** (`inf`): `run`, `embed`, `ingest`, `search`, `ask`, `eval`,
  `config`, `--selftest`.

## Performance (honest version)

On the dev machine (Ryzen 7 6800HS), Minerva decodes Qwen3.5-0.8B Q4_K_M at
**≈29.2 tok/s on CPU**; the wgpu path is parity-correct but slower (≈4.9 tok/s)
and is not the default. llama.cpp's Vulkan build decodes the same file at
≈136.7 tok/s — the comparator, not our engine. The GPU gap is documented, not
hidden: see [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) and ADR 0020. There are
no GPU-speed claims for Minerva.

## Download & install

Latest draft: **[v0.1.0-alpha.9](https://github.com/ibraramin/minerva/releases/tag/v0.1.0-alpha.9)**
(2026-12-17, Broom UI) — app-only installers with first-launch,
SHA-256-verified model download: Windows `.exe` setup (13.6 MB), Linux
`.deb` (30 MB) / AppImage, a separate offline model bundle
(`Minerva-models-qwen35-08b.tar.zst`) and `SHA256SUMS.txt`. The Windows
build embeds the WebView2 bootstrapper and is verified under Wine and
Bottles (install, UI load, full feature suite + CLI); artifacts are
unsigned — expect an OS SmartScreen-style warning. Earlier drafts:
alpha.7 (2026-12-12, Hallmark build, first app-only installers) and
alpha.8 (2026-12-13, Broom UI + WebView2 bootstrapper).
Artifact list, checksums, smoke-gate status and Windows verification
details: [`docs/PACKAGING.md`](docs/PACKAGING.md). Start with the
[TUTORIAL](docs/TUTORIAL.md).

## Quickstart (from source)

```bash
bash scripts/fetch-models.sh          # pinned models per models/manifest.json (SHA-256 verified)
cargo test --workspace                # full test gate

# CLI: one chat answer (or: cargo run -p inf-cli -- help)
cargo run -p inf-cli -- run --model models/Qwen3.5-0.8B-Q4_K_M.gguf \
  --tokenizer models/Qwen3.5-0.8B-tokenizer.json \
  --prompt "Explain Rust enums in one paragraph"

# Desktop app (dev): frontend deps, then the Tauri dev command
cd apps/desktop && npm ci && ./node_modules/.bin/tauri dev
```

## Documentation

| Doc | What it covers |
|---|---|
| [HANDBOOK](docs/HANDBOOK.md) | How Minerva was made: architecture map, ADR index, evidence philosophy, honest performance table |
| [TUTORIAL](docs/TUTORIAL.md) | Hands-on: install, first run, documents → cited answers, custom GGUF import, config tour, CLI tour, troubleshooting |
| [PACKAGING](docs/PACKAGING.md) | Installers, checksums, smoke gate, release process, per-artifact verification status |
| [CONFIG](docs/CONFIG.md) | `config.toml` schema, precedence, reload classes, key reference |
| [BENCHMARKS](docs/BENCHMARKS.md) | Parity/benchmark methodology and measured results with provenance |

Decisions and their evidence: [`docs/adr/`](docs/adr/). Research notes:
[`docs/research/`](docs/research/).

## Repository layout

```text
crates/engine     from-scratch inference engine (GGUF, kernels, runtimes, backends)
crates/rag        ingestion, hybrid retrieval, citations, evaluation
crates/server     OpenAI-compatible HTTP API + desktop bridge contract
crates/config     typed config.toml core (schema, validation, precedence)
crates/cli        inf: run · embed · ingest · search · ask · eval · config
apps/desktop      Tauri 2 desktop app (React UI + in-process Rust core)
models/           manifest + fetch script (weights are never committed)
docs/             handbook, tutorial, architecture, ADRs, benchmarks, packaging
```

## License & attribution

MIT — see [`LICENSE`](LICENSE). The engine is derived in part from
[tiny-infer](https://github.com/ibraramin/tiny-infer) (MIT, © 2026 Ibrar Amin)
and its fused AVX2 kernels are ports of llama.cpp (MIT, © The ggml authors);
model weights/tokenizers are Apache-2.0, pinned by SHA-256 and never committed.
Full notices: [`THIRD-PARTY.md`](THIRD-PARTY.md).

## Contributing

Issues and PRs welcome. Read the [HANDBOOK](docs/HANDBOOK.md) evidence rules
first: claims need a runnable gate, thresholds live in code, and failed gates
stay in the record. Run `cargo test --workspace` before submitting.
