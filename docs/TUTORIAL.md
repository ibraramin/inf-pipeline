# Minerva Tutorial — your first hour

A small hands-on tour for a new user, and for a developer-user who wants to
see how the pieces connect. It describes behaviour in the app ("in the app")
rather than pixel locations, because the interface is being redesigned in
parallel; names of features may sit in different places after the redesign.
Screenshots show the pre-redesign UI and will be refreshed.

> **Packaging note (read first).** The target install flow is: install the
> small **app-only** installer, then download the pinned models **on first
> launch** inside the app (explicit button press only; resumable; SHA-256
> verified before anything is installed). At the time of writing this
> tutorial, that decoupling was **rolling out with the next alpha**: the
> then-current pipeline still shipped model-bundled offline installers
> (Linux `.deb`, Windows NSIS offline) alongside an app-only Windows web
> installer, with no separate model-bundle asset yet. Both paths lead to the
> same first-run wizard below — if your models are already present and
> verified, the wizard just confirms it. Detail: [`PACKAGING.md`](PACKAGING.md).

## 1. Install

Pick one:

- **App-only installer (target default; Windows web installer today):** small
  download, no models inside. On first launch the wizard offers to download
  the missing models. Nothing downloads until you press the button.
- **Offline installer (today's Linux `.deb` / Windows NSIS offline; later an
  optional model-bundle release asset):** models are bundled or attached, so
  first run needs no network; the wizard verifies each file against its
  pinned SHA-256 fingerprint.

Unsigned builds will trigger an OS warning (e.g. Windows SmartScreen) —
documented behaviour for now; see `PACKAGING.md`. Verify any download against
the release's `SHA256SUMS.txt`, never a hash quoted elsewhere.

From source instead? See the README quickstart (`scripts/fetch-models.sh`,
then `cargo test --workspace` / the desktop dev command).

## 2. First run: the wizard

On first launch the app walks you through, in order:

1. **Models** — one status line per required file: `present` (not yet
   verified), `verified`, `damaged` (present but fingerprint-mismatched), or
   `missing`. "Missing" and "damaged" are deliberately different states with
   different fixes.
2. **Verify / Download / Repair** — with everything present, Verify checks
   each file's size and SHA-256 against `models/manifest.json`. If anything
   is missing or damaged, a **Download missing models** / **Repair damaged
   models** action appears, preceded by a plain consent sentence: downloads
   happen only on this press, each file is checked against its pinned
   fingerprint, nothing is sent anywhere else. Downloads show per-file size,
   progress and Cancel; interrupted `.part` files resume later; a file whose
   hash does not match is refused, never installed.
3. **Profile** — basic preferences. Honest tier note: profile choices here
   are *stored* configuration; today only some of them take effect
   immediately (the coverage tiers are in `docs/HANDBOOK.md` → config).

Healthy end state: every line `verified`, then open chat. No account, no
telemetry — if models had to be downloaded, that was your explicit press.

## 3. Chat, then ask your documents

**Plain chat.** Open a chat in the app, type, send. Replies stream token by
token; Stop cancels (even during the first, slow, model load). You can
regenerate, edit-and-resend, branch, copy, and export a conversation as
Markdown. Conversations persist locally.

**Add documents.** In the app's Documents area, add `.md`, `.txt`, or
`.html` files (PDF/DOCX are deferred — see ADR 0019). Ingestion runs
parse → chunk → embed → insert with progress shown; afterwards you can
preview a document's chunks, disable a document (excluded from retrieval,
not deleted), or delete it (with its chunks). Re-adding an unchanged file is
a no-op (SHA-256 dedupe).

**Ask with citations.** Switch the conversation to the ask/documents mode
and ask a question grounded in what you ingested. What to expect:

- Retrieved passages appear as numbered sources; answer sentences carry
  `[n]` citation markers.
- Open a source to see the exact passage with the validated quote
  highlighted. Citations are *mechanically checked*: the quoted text must
  occur verbatim in the retrieved passage, or the citation is dropped.
- If nothing relevant is found (best-match cosine below the relevance
  floor), the app abstains and says so instead of inventing an answer.
  Abstention is a successful, honest outcome — try asking about something
  none of your documents cover.
- The retrieval inspector shows *why*: FTS and dense ranks, cosine scores,
  fusion order, and rerank scores when reranking is on.

Try it: ingest this repository's `README.md` (or any short note), then ask
*"What does this document say about X?"* and open the source chip.

## 4. Bring your own GGUF

In the app's model area you can import a custom GGUF model file. The import
validates the file with the engine's own GGUF reader (architecture,
quantization, bounds) and computes its SHA-256, copies it into the user
models area (`models/imported/`), registers it, and resolves its tokenizer.
You can switch the active chat model without restarting the app. Only
architectures the engine implements (`qwen3`, `qwen3_5`) will load — an
unsupported file fails validation with a reason rather than crashing later.
*Needs review: exact import constraints for exotic quants beyond the
validated reader paths were not re-verified for this tutorial.*

## 5. Settings and `config.toml`

Everything in Settings is backed by one typed `config.toml`; the UI, the CLI
and the headless server read the same file. Full schema:
[`CONFIG.md`](CONFIG.md). The tour:

- **Where it lives:** portable mode first — a `config.toml` beside the
  executable wins (model paths resolve relative to it); otherwise the
  per-user config location documented in `CONFIG.md`.
- **Precedence:** defaults < `config.toml` < `INF_*` environment variables
  (e.g. `INF_THREADS`, `INF_MODELS_DIR`) < CLI flags < UI overrides, which
  are persisted back to the file.
- **Reload classes:** sampling/UI changes apply live; engine/model changes
  (backend, threads, context, models) prompt a runtime reload; server
  bind/port applies on next launch.
- **Worth touching first:** `[sampling]` (temperature/top-p/top-k/min-p,
  max tokens), `[engine] backend` (`auto`/`cpu`/`gpu` — see Troubleshooting),
  `[rag]` (`top_k`, candidates, rerank on/off), `[chat] thinking`, and
  `[server]` if you want the local HTTP API. `privacy.telemetry` must stay
  `false`; the validator rejects anything else, and unknown keys are errors
  with a suggested correction.
- **Command line:** `inf config validate|export|import|reset|get|set`
  (`--json` exports with the auth token redacted; writes back up the old
  file to `.bak` first).

## 6. CLI tour

The `inf` CLI (built with `cargo run -p inf-cli -- …` from source, or shipped
beside the desktop app) — usage text is `inf help`. Exit codes: `0` success,
`1` error, `2` usage error. Replace the `M`/`T` paths with your model and
tokenizer files (after `bash scripts/fetch-models.sh` they are in `models/`).

```bash
# Chat (streams statistics to stderr: prefill, TTFT, tok/s)
cargo run -p inf-cli -- run --model M.gguf --tokenizer T.json \
  --prompt "Explain Rust enums in one paragraph" --seed 42

# Embed a query and compare against other texts by cosine
cargo run -p inf-cli -- embed --model E.gguf --tokenizer T.json \
  --text "how do I bake bread" --compare "sourdough starter schedule"

# Ingest documents into a fresh index (embedding model + chunker recorded in the DB)
cargo run -p inf-cli -- ingest --embedding-model E.gguf --tokenizer T.json \
  --db docs.sqlite notes.md README.md

# Hybrid search (FTS5 + dense, RRF); add --rerank-model R.gguf for cross-encoder rerank + MMR
cargo run -p inf-cli -- search --embedding-model E.gguf --tokenizer T.json \
  --db docs.sqlite --query "how do I bake bread" --limit 8

# Cited answer over that index; prints Sources: or a typed abstention
cargo run -p inf-cli -- ask --chat-model M.gguf --chat-tokenizer T.json \
  --embedding-model E.gguf --tokenizer T.json \
  --db docs.sqlite --query "What does my note say about starter?"

# Evaluate retrieval/generation against a golden set (writes report.json + report.md)
cargo run -p inf-cli -- eval --golden eval/golden.json --corpus eval/corpus \
  --embedding-model E.gguf --tokenizer T.json \
  --chat-model M.gguf --chat-tokenizer T.json --out out/

# Verify the installed/bundled model set headlessly (CI uses --skip-generation)
inf --selftest [--models-dir DIR] [--skip-generation]
inf-server --model M.gguf --tokenizer T.json --port 8765   # OpenAI-compatible API
```

Good first experiments: the same query through `search` (look at the ranks),
then `ask` (look at what survives quote validation); `embed --compare` with a
paraphrase vs an unrelated sentence; `run --temp 0` for deterministic output.

## 7. Troubleshooting

- **"Missing models" / chat refuses to start.** Open the first-run/model
  checks in the app: files shown `missing` need the explicit Download action;
  files shown `damaged` need Repair (re-download). Verify re-checks SHA-256
  against the manifest at any time. Headless equivalent:
  `inf --selftest --skip-generation`, whose output names the offending asset.
- **A download stalls or was cancelled.** Resume is expected behaviour:
  the partial `.part` file is kept and the next Download press resumes it;
  the file is installed only after its hash matches. If it keeps failing,
  check the network/proxy, then re-run Repair.
- **GPU backend feels slower than CPU.** That is the measured truth today:
  CPU ≈ 29.2 tok/s vs wgpu ≈ 4.9 tok/s on the dev machine (RTX 3050M), and
  the native-Vulkan spike to close the gap was killed (ADR 0020). Leave
  `[engine] backend = "auto"` (defers to CPU) or set `cpu` explicitly;
  `gpu` is an honest opt-in switch, not a speed promise. Details:
  [`BENCHMARKS.md`](BENCHMARKS.md), `docs/HANDBOOK.md`.
- **Config edited by hand and the app complains.** Run
  `inf config validate` — unknown keys and out-of-range values come back with
  actionable messages, and secrets are redacted from diagnostics. A file the
  app considers invalid keeps the last-good config in memory; fix the file
  in the location shown in `CONFIG.md`. Imports/resets leave a `.bak` backup.
- **"Where are the logs?"** *Needs review (unverified for this tutorial):*
  log-file locations were not verified from code while writing this; the
  supported diagnostics are the `--selftest` outputs (both binaries),
  `inf config validate`, and the steps in `docs/PACKAGING.md` (smoke gate).
  The app's telemetry is off by design, so there is no upload path to check.
- **Ask mode abstains on a document you ingested.** Check the document is
  enabled in Documents, then inspect the retrieval ranking: if the right
  chunk is not in the top hits, that's a retrieval tuning question
  (`[rag]` knobs / the inspector), not a citation bug — citations only ever
  quote what retrieval actually returned.

## Next steps

[`HANDBOOK.md`](HANDBOOK.md) (how it was built and why), [`CONFIG.md`](CONFIG.md)
(every key), [`PACKAGING.md`](PACKAGING.md) (installers, checksums, smoke
gate), [`BENCHMARKS.md`](BENCHMARKS.md) (measured numbers with provenance).
