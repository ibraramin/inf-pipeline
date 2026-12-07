# Product specification — Inf-Pipeline v1.0

Status: draft (Phase 0) · Owner: orchestrator · 2026-12-08
Related: `docs/NORTH-STAR.md`, `docs/ARCHITECTURE.md`, `docs/CONFIG.md`,
`docs/plans/0001-roadmap.md`

## 1. Users and jobs

| User | Job to be done |
|---|---|
| **Portfolio visitor** | Install in minutes, chat offline, see cited answers over their own documents, and understand why the stack is impressive |
| **Developer / reviewer** | Read the code, run the parity/bench/eval gates, verify claims, and see clean architecture and honest numbers |
| **Power user** | Import a model, tune retrieval and sampling, theme the app, share a recipe, run headless via the API |

## 2. Core flows

1. **First run.** Detect hardware (CPU/GPU), verify bundled models (SHA-256),
   offer a one-click micro-benchmark, choose a profile (CPU / GPU / balanced),
   land in chat.
2. **Chat.** Type or paste; tokens stream; thinking mode can be toggled per
   message; stop, regenerate, edit-and-resend, branch; copy/export.
3. **Document Q&A.** Drag files in; watch parse → chunk → embed progress; ask a
   question; get an answer with inline `[n]` citations; open a source drawer to
   read the exact passage; inspect retrieval scores.
4. **Inspect.** Toggle "show what the model saw": prompt, retrieved chunks,
   dense/BM25/fused/rerank scores, query paraphrases, timings, token counts.
5. **Customize.** Change model, sampling, retrieval and appearance; import a
   GGUF; apply or export a recipe; switch to portable mode.
6. **Headless.** Enable the local API; use any OpenAI-compatible client for chat
   and embeddings.

## 3. Feature scope

### 3.1 Must ship (MVP)

| Area | Features |
|---|---|
| Chat | Streaming, stop, regenerate, edit + resend, message branching, markdown, code highlighting, KaTeX, copy, export |
| Thinking | Collapsible reasoning block, per-message toggle, "thinking off" default preserved |
| Citations | Inline `[n]`, hover preview, source drawer with highlighted quote, validity badge, "no support → abstain" behavior |
| Documents | Drag-drop PDF/MD/TXT/HTML/DOCX, progress, collections, enable/disable, chunk preview, reindex, delete, index manifest |
| Models | Bundled 0.8B, switch model, import GGUF with arch/quant/SHA validation, per-model context/backend/threads, verify/delete |
| Retrieval | RAG on/off per chat, top-k, rerank toggle, query rewriting, retrieval inspector, MMR dedupe |
| Settings | All config keys, sampling controls, system prompt, personas, appearance, keybindings, reset/export/import, portable mode |
| Customization | Theme packs, recipes, personas, model import, advanced retrieval knobs, keybindings, dev mode |
| Data | Conversations and documents persisted; export JSON/Markdown; delete-all with confirmation |
| Server | Local OpenAI-compatible API toggle (port, optional token, model list) |
| Updates | Check/download/install, stable/beta channel, model repair flow |
| Errors | Model missing/corrupt, OOM, GPU unavailable → CPU fallback, parse failure, each with an actionable next step |

### 3.2 Should ship (stretch within the milestone)

Branch comparison view, message search, prompt snippet library,
per-conversation overrides, in-app evaluation runner, tokenizer debug view,
GPU layer-offload control, KV-cache quantization toggle, MTP toggle, reranker
choice, collection export/import.

### 3.3 Out of scope (v1.0)

Vision/audio input, cloud sync, accounts, telemetry, mobile, multi-user,
training/fine-tuning, arbitrary architecture support.

## 4. Acceptance criteria

- Clean install → first streamed token in **< 5 minutes** on Windows 11 and
  Ubuntu 22.04, including model verification.
- First-run verification catches a corrupted model file and offers repair.
- A citation's quote is mechanically found in the cited chunk; an unsupported
  claim is not rendered as cited.
- Every settings control persists across restart and round-trips through
  `inf config export | import`.
- Importing a compatible GGUF makes it selectable and chat-capable without a
  restart; an incompatible file fails with a specific reason.
- A recipe import changes persona, theme and retrieval preset in one action.
- The app remains interactive during generation (UI thread never blocks) and
  cancels within 100 ms.
- With the network disabled, chat, RAG, model switching (local files), settings
  and export all work.
- Headless API: an OpenAI-compatible client completes a streaming chat and an
  embedding request against `127.0.0.1`.

## 5. UX principles

1. **Local-first and honest.** Offline by default; show what is measured and
   what is estimated; no dark patterns.
2. **Transparent.** Retrieval is inspectable; the prompt is inspectable in dev
   mode; model/quant/hardware are visible.
3. **Reversible.** Reset settings, delete data, branch instead of overwrite.
4. **Fast-feeling.** Stream immediately, skeletons over spinners, disable
   controls instead of lying about state.
5. **Keyboard-first.** Every primary action has a shortcut; focus is visible;
   reduced-motion respected.

## 6. Budgets

| Interaction | Budget |
|---|---|
| Cold start to interactive UI | < 3 s |
| First token, GPU, 2k ctx | < 1 s |
| First token, CPU, 2k ctx | < 3 s |
| UI interaction feedback | < 100 ms |
| Ingest 1 MB text document (parse + chunk + embed) | < 10 s on CPU |
| Cancel generation | < 100 ms |
| App memory (excluding weights) | < 500 MB |
