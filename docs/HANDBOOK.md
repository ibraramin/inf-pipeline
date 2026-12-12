# Minerva Handbook — how this was made

Status: wrap-out handbook (Session 24). The project was built in this
repository as **Inf-Pipeline** and is being renamed **Minerva**; crate, binary,
and on-disk names in the code as read still use the old names in places, and
the user interface is being redesigned in parallel (cyan, Minerva branding).
Where this handbook describes the interface, it describes behaviour ("in the
app"), not pixel layout, so it should survive that redesign. Screenshots in
`docs/assets/` show the pre-redesign UI and will be refreshed.

> **Packaging state documented here — read this first.** At the time this
> handbook was written, `.github/workflows/release.yml` had **not yet landed**
> the packaging decoupling. The shipping pipeline as read still builds
> model-bundled offline installers (Linux `.deb`/AppImage, Windows NSIS
> offline) plus a Windows app-only "web" installer, and there is no separate
> model-bundle release asset. The founder-directed **target state** —
> installers become app-only, models download (SHA-256-verified, resumable)
> on first launch, and an optional model-bundle release asset serves offline
> installs — is described below flagged **"rolling out with the next alpha"**.
> It is a target, not a shipped claim. See [`PACKAGING.md`](PACKAGING.md) for
> the pipeline as implemented.

## The idea in one paragraph

Minerva is a fully local AI workspace built from scratch in Rust: a custom
inference engine for Qwen3/Qwen3.5 GGUF models, a citation-grounded RAG
pipeline over your own documents, a Tauri desktop app that runs the engine
in-process, an OpenAI-compatible HTTP server for headless use, and a
config-first customisation system. No telemetry is implemented; the only
background request the app can make is an opt-in update check, off by default
([`CONFIG.md`](CONFIG.md)).

## Architecture map

```text
Desktop app (React + Tauri 2 shell, apps/desktop)
  └── inf-desktop core ──┬── inf-engine   GGUF · quant kernels · KV · sampler · backends
                         ├── inf-rag      ingest · chunk · FTS5+dense · cite · eval
                         └── inf-config   typed config.toml (single source of truth)
inf-server (axum) ─── wraps inf-engine over HTTP (OpenAI-compatible, optional)
inf (CLI) ─────────── run · embed · ingest · search · ask · eval · config · --selftest
SQLite (rusqlite) ─── app DB (conversations/messages/settings) + RAG store (FTS5 + vectors)
```

The engine core is product-agnostic: no HTTP, no UI, no database
([`ARCHITECTURE.md`](ARCHITECTURE.md)). The desktop app embeds it in-process —
there is no sidecar engine process (the `inf` CLI ships alongside the desktop
binary as a packaging convenience, see `PACKAGING.md`).

### `inf-engine` (`crates/engine`) — the from-scratch runtime

- **GGUF reader** (`gguf.rs`): mmap-backed GGUF v3 reader mirroring the
  `ggml_type` table (ids 0–43) at the pinned llama.cpp commit. Header, offsets,
  alignment, per-tensor extents and non-overlap are validated at parse time;
  an unsupported dtype is a parse-time error, never an unbounded view.
- **Quant kernels** (`quant.rs`, `simd.rs`, `ops.rs`): scalar dequantization/dot
  oracles (the correctness reference), and fused AVX2+FMA kernels that
  quantize activations once to Q8_0/Q8_K and dot against packed weights —
  Q8_0×Q8_0, Q4_0×Q8_0, Q4_K×Q8_K, Q5_K×Q8_K, Q6_K×Q8_K — with a portable
  scalar fallback and runtime feature detection. A persistent rayon worker
  pool (ADR 0008) parallels matvec rows; `INF_THREADS` overrides the thread
  count (default: physical cores).
- **Qwen3 runtime** (`arch/qwen3.rs`): dense decoder — QK-norm, GQA, RoPE,
  SwiGLU, tied embeddings — in three modes: causal-LM chat, last-token-pooled
  L2-normalized embeddings (with the official instruction prefix,
  Matryoshka-truncatable), and yes/no-logit reranking.
- **Qwen3.5 runtime** (`arch/qwen35.rs`): the hybrid flagship — 24 layers at
  3:1, i.e. 18 Gated DeltaNet layers and 6 gated full-attention layers.
  Zero-centered norms, depthwise causal conv, fp32 recurrent GDN state,
  chunk-64 batched prefill, 8q/2kv heads with partial RoPE (first 64 of 256
  dims) and a sigmoid output gate. MTP speculative decoding is designed for
  but the pinned GGUF has no MTP tensors, so it never shipped enabled
  (gate: acceptance ≥ 50% and ≥ 1.3× decode speedup, else off).
- **Sampler and KV** (`sampling.rs`, `kv_cache.rs`): temperature, top-k,
  top-p, min-p, seeded RNG (greedy is bit-deterministic). KV is allocated only
  for full-attention layers (6 of 24 on Qwen3.5), f16 by default (Q8
  optional), bounded by the configured context. Streaming surfaces token
  deltas plus TTFT/prefill/decode timing.
- **Tokenization/chat** (`tokenizer.rs`, `chat.rs`): `tokenizer.json` via the
  `tokenizers` crate; native Qwen3/Qwen3.5 ChatML rendering with
  `enable_thinking` handling and stop-token rules.
- **wgpu backend** (`backend/`): one portable GPU path (Vulkan on Linux,
  DX12 on Windows) behind the same `Backend` trait as CPU — quantized GEMV,
  RMSNorm, RoPE, attention decode, GDN step, KV ops. It is **correct**
  (parity-gated, below) but **slow**: measured wgpu decode is ~4.8–4.9 tok/s
  versus ~29 tok/s on CPU on the dev machine, so the product is CPU-first and
  `engine.backend = "auto"` defers to CPU unless explicitly set to GPU.
  Measured limits, honestly: prefill TTFT@2k on GPU was 426 s in the recorded
  measurement (Session 20), and four successive GPU-kernel spikes (sync
  removal, GEMM tuning, device-resident chains, single-token GEMV tilings —
  ADR 0010–0016, and the native-Vulkan spike ADR 0020) all hit their
  pre-stated kill lines. ADR 0020's diagnosis is that our kernel *tilings*,
  not the hardware, are the limit — llama.cpp's Vulkan build decodes the same
  file at 136.74 tok/s on the same GPU, so closing the gap is a dedicated
  kernel project, not a tweak. No production routing was changed by any spike.

### `inf-rag` (`crates/rag`) — retrieval you can audit

- **Ingest**: Markdown / plain-text / HTML only (PDF/DOCX deferred post-v1.0,
  ADR 0019). Structure-aware chunking with heading paths; the CLI chunker
  records 1400 chars / 180-char overlap. Deterministic `title > heading_path`
  contextual prefixes ship instead of LLM-generated prefixes (a trigger-gated
  follow-up: only funded if recall@5 < 0.85).
- **Store**: one SQLite file — metadata, FTS5 (BM25), vectors as f32 blobs
  searched by exact cosine scan (a recorded deviation from `sqlite-vec` at
  demo scale), plus an index manifest (corpus hash, chunker config, embedding
  model) so silent index drift is detectable. One embedding model and one
  chunker config per database; a mismatch is refused. Ingestion dedupes by
  document SHA-256 and embeds-then-inserts atomically (no half-embedded docs).
- **Retrieve**: hybrid FTS5 + dense search fused with reciprocal-rank fusion
  (k=60, top-50/top-50 pools), in `hybrid_search` / `hybrid_search_with_k`.
  Optional cross-encoder reranking (pinned Qwen3-Reranker-0.6B GGUF, opt-in;
  ~1.7–1.9 s/chunk on CPU) followed by MMR diversification (λ default 0.7).
- **Cite**: answers are prompted against numbered, delimited sources and then
  *mechanically validated* — each cited quote must appear verbatim
  (normalized) in the retrieved text. Invalid citations are filtered; if
  nothing valid survives, or the best hit's cosine is below the dev-calibrated
  relevance floor (`MIN_TOP_COSINE = 0.54`), the system **abstains** with a
  typed reason instead of guessing (`low_relevance` never calls the generator).
- **Eval gates**: a committed golden set (45 questions over 25 licence-clean
  documents) drives `inf eval`. Recorded closeout (ADR 0019): recall@5
  0.9722, MRR 0.8542, citation validity 1.0000, abstention 0.8889 — all PASS;
  faithfulness 0.75 vs the ≥0.85 gate — **FAIL, retained verbatim** and
  renegotiated to a post-v1.0 stretch. The failure is in the report, not
  edited away.

### `inf-server` (`crates/server`) — the bridge

An axum/tokio HTTP server over the same engine: public `GET /health`;
`GET /v1/models`; `POST /v1/chat/completions` (SSE streaming + non-streaming,
usage counts); `POST /v1/embeddings`; `POST /v1/rerank`. Bearer auth is
optional on loopback and required for any non-loopback bind (exit 2 without
it); one concurrent generation at a time (429 beyond that); errors use the
OpenAI `{error:{message,type,code}}` envelope. CPU-only: it loads one model
with the CLI-style flags `--model/--tokenizer/--host/--port/--model-id/
--auth-token`. `bridge.rs` began as a typed command/event contract spike (no
Tauri dependency) and grew, additively, into the DTO contract the desktop
shell implements — one engine trait, two front doors.

### `inf-config` (`crates/config`) — settings are config, not app state

One typed `config.toml` per install, validated against the published schema
(`docs/CONFIG.md`, `docs/config.schema.json`), deny-unknown-keys with
closest-key suggestions, secrets redacted on export. Precedence:
built-in defaults < `config.toml` < `INF_*` environment < CLI flags < UI
overrides (persisted back to the file). Reload classes: **live** (sampling,
UI, non-model RAG), **reload** (backend, threads, context, models — prompts a
runtime restart), **restart** (server bind/port, update channel).
Portable mode: a `config.toml` beside the binary wins and model paths resolve
relative to it. The schema↔UI coverage gate records, of 52 schema leaves:
28 effective, 13 stored, 10 not-yet-effective (badged in the UI with reasons —
e.g. repetition_penalty, token chunk knobs, thinking), 1 headless. Honest
tiers, not silent dead switches.

### Desktop shell (`apps/desktop`) — Tauri 2, engine in-process

React + TypeScript frontend over a Rust core (`inf-desktop`) that wraps
`inf-server`'s engine trait and `inf-rag` directly. Streaming runs over a
Tauri channel; Stop flips a per-request cancel flag the engine polls between
tokens (registered *before* the first model load, so stopping during load
works). Conversations, messages and settings persist in a core-owned SQLite
database. The command surface as read (`src-tauri/src/lib.rs`, 33 commands):
`chat_generate`, `chat_cancel`, `ask_question`, `inspect_search`,
`list_documents`, `ingest_document`, `delete_document`,
`set_document_enabled`, `document_chunks`, `list_model_files`, `verify_models`,
`download_model`, `cancel_download`, `list_conversations`,
`create_conversation`, `load_conversation`, `append_message`, `get_settings`,
`set_setting`, `delete_all_data`, `get_config`, `set_config_key`,
`reset_config`, `export_config`, `import_config`, `import_model`,
`list_personas`, `save_persona`, `list_theme_packs`, `list_recipes`,
`apply_recipe`, `export_recipe`, `get_conversation_override`,
`set_conversation_override`. Features behind them: streaming chat with
regenerate/edit/branch/export; cited Q&A with a source drawer showing the
exact validated passage; a documents manager (ingest progress, chunk preview,
enable/disable, cascade delete); a retrieval inspector (FTS/dense ranks,
cosine, RRF, rerank scores); a model manager with SHA-256 verification and
custom GGUF import; personas, theme packs, recipes, configurable keybindings;
and a first-run wizard (verify models → profile). Thinking blocks are rendered
but, recorded honestly, never populated in the current engine event stream —
no toggle is offered for a channel that does not exist yet.

### Packaging and release pipeline (current state + target)

Current pipeline as implemented in `release.yml` (see `PACKAGING.md` for the
binding detail): on a `v*` tag (or manual dispatch), CI builds a Linux `.deb`
(primary) and AppImage (fallback, `continue-on-error`) on `ubuntu-22.04` —
the glibc floor is load-bearing, host-built binaries fail on 22.04 — and
Windows NSIS **offline** (models bundled) plus **web** (app-only) installers.
A publish job merges `SHA256SUMS.txt` and creates a **draft** release for
manual review. Linux artifacts are smoke-gated locally
(`scripts/smoke.sh`: clean-container install → `--selftest` on both binaries
→ 2-token headless chat → clean uninstall; run 3 PASSED). Windows installers
are CI-built only; install verification on a real Windows machine is still
**pending-founder** — not verified. Builds are unsigned unless signing secrets
are set; Windows SmartScreen warnings are documented behaviour.

**Target (rolling out with the next alpha):** installers become app-only on
both platforms; on first launch the user explicitly downloads the pinned
models (`.part` file, HTTP Range resume, SHA-256 verified before atomic
rename — the flow the current web installer and in-app repair already use),
and an optional model-bundle release asset provides the offline path for
those who want it. Updates then replace the app, never the weights.

## Key decisions (ADR index, one line each)

| ADR | Decision |
|---|---|
| 0001 | New monorepo, reusing tiny-infer's seams under MIT rather than forking it. |
| 0002 | Rust engine: CPU SIMD first, one portable wgpu GPU backend behind a trait. |
| 0003 | Model targets: Qwen3.5-0.8B flagship (chat), Qwen3 family for embedding/rerank. |
| 0004 | RAG: evidence-first hybrid retrieval, rerank, validated citations, local eval. |
| 0005 | Desktop is a Tauri 2 shell with the engine in-process (no sidecar). |
| 0006 | Packaging: offline bundle + small app-only updater installer; weights verified/replaceable (now being decoupled further — see above). |
| 0007 | Customisation is config-first: every UI control binds to a `config.toml` key. |
| 0008 | rayon for the CPU worker pool. |
| 0009 | P3 gate disposition (founder-delegated orchestrator pick, recorded). |
| 0010 | wgpu sync-removal spike: kill criterion fired — GEMV throughput, not readback, binds. |
| 0011 | wgpu GEMV-rewrite spike: milestone pass, ≥100 tok/s gate not proven. |
| 0012 | (a3) GEMV tuning round: kill criterion fired. |
| 0013 | cudarc (CUDA) spike: milestone not met; converges with the wgpu plateau. |
| 0014 | llama.cpp Vulkan comparator: the plateau is kernel-structure-bound, not hardware-bound. |
| 0015 | (b2-wgpu) device-resident spike: KILL vs pre-stated lines. |
| 0016 | (b3) single-token GEMV kernels: KILL (13.4–18.5 ms/token vs ≤7.5 ms line). |
| 0017 | P4 closeout via renegotiate: GPU ≥100 tok/s demoted from v1.0 gate to stretch; failure retained. |
| 0018 | Alignment audit: TTFT@2k demoted to stretch; schedule estimate updated. |
| 0019 | P6 closeout: faithfulness FAIL retained, renegotiated post-v1.0; PDF/DOCX deferred. |
| 0020 | Native-Vulkan GEMV spike (three tilings): KILL; CPU-first stays the shipped perf story. |

Full text: [`docs/adr/`](adr/).

## Evidence philosophy

Every claim in this project is paired with a runnable gate and a persisted
artifact — a claim without evidence is not shipped:

- **Parity**: logits from our engine vs a pinned llama.cpp build (`5c28615`)
  on identical token ids; cosine/top-1 thresholds live in code, provenance
  (model SHA-256, quant, backend, device, threads, seed) travels with every
  report. A falsification script tampers with reports and asserts the checker
  rejects them — a gate that cannot fail is not a gate.
- **Benchmarks**: fixed machine profiles, pinned assets only, oracle row
  beside ours ([`BENCHMARKS.md`](BENCHMARKS.md)). Unmeasured cells stay empty.
- **Eval**: golden-set retrieval metrics first (judge-free), then generation
  metrics; FAIL verdicts are committed, not tuned away.
- **Product**: screenshot gate for UI changes, clean-container installer
  smoke tests, `--selftest` in CI.
- **Kill lines are pre-stated.** Four GPU spikes were stopped by criteria
  written down before the runs. The P4 GPU perf gate and the P6 faithfulness
  gate both failed, were renegotiated with the founder, and the failures remain
  in the record (ADR 0017/0019/0020).

## Performance, honestly

Dev machine: Ryzen 7 6800HS, RTX 3050 Mobile 4 GB (`dev-laptop` profile).
Model: Qwen3.5-0.8B Q4_K_M. Full tables and provenance:
[`BENCHMARKS.md`](BENCHMARKS.md).

| Path | Decode | Note |
|---|---:|---|
| Minerva CPU (AVX2 fused kernels) | **29.2 tok/s** | the shipped default path |
| Minerva wgpu (Vulkan/DX12) | **4.92 tok/s** | correct, parity-gated; not the default |
| llama.cpp Vulkan (same file, same GPU) | 136.7 tok/s (tg128) | comparator oracle, not our engine |

There is no GPU-speed claim for Minerva. CPU decode was the v1.0 perf story;
GPU ≥100 tok/s is a post-v1.0 stretch gated on a dedicated kernel project
(ADR 0020). TTFT and memory figures: see `BENCHMARKS.md` (GPU TTFT@2k is
recorded there as not met).

## Models, license, attribution

- **Minerva code: MIT** (`LICENSE`). The engine is derived in part from
  [tiny-infer](https://github.com/ibraramin/tiny-infer) (MIT, Copyright
  © 2026 Ibrar Amin) — the GGUF parser/server/parity seams were reused and
  then substantially rewritten (tokenizer, fused kernels, runtimes); the
  original notice is retained per `THIRD-PARTY.md`. The fused AVX2 dot kernels
  in `simd.rs` are ports of llama.cpp (MIT, © The ggml authors) at the pinned
  commit, attributed in-module and in `THIRD-PARTY.md`. The Qwen3.5 runtime is
  original Rust written against that pinned reference.
- **Weights and tokenizers are Apache-2.0 and never committed.** They are
  pinned by SHA-256 in `models/manifest.json` and fetched by
  `scripts/fetch-models.sh` (the reranker is a community GGUF quant, noted in
  the manifest; no official Qwen reranker GGUF was published).
- Dependencies and their licenses are tabled in `THIRD-PARTY.md`.

## What is not verified (needs review)

- Windows installer installation end-to-end (CI-built; founder checklist
  pending) and the signed auto-updater path (hooks secret-gated, no signed
  release cut yet).
- The decoupled packaging target above (app-only installers + model-bundle
  asset) — rolling out with the next alpha; not in `release.yml` as read.
- The redesigned UI: screenshots in `docs/assets/` are pre-redesign and will
  be refreshed; interface locations by name may shift.
- Anything about real-world user testing: research notes in `docs/research/`
  are spec/code-derived and labelled as such.
