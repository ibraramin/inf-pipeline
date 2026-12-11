# Configuration schema — v0

Status: implemented for the shared typed core (`inf-config`, `inf config`,
`docs/config.schema.json`); UI binding lands in Phase 8 · Owner: orchestrator
Implementation: Phase 1 (schema types), Phase 8 (full UI binding)

One `config.toml` per installation, validated against a JSON schema (typed
config lands in Phase 1; `docs/config.schema.json` is published in Phase 8).
The UI, CLI and headless server all read the same structure. Unknown keys are
errors with a suggested correction; ranges are enforced with actionable messages.

## Precedence

`built-in defaults` < `config.toml` < `environment (INF_*)` < `CLI flags` <
`UI overrides (persisted back to config.toml)`.

Environment overrides honoured by `inf-config` (`ENV_OVERRIDES`):
`INF_MODELS_DIR` → `models.models_dir`, `INF_SERVER_AUTH_TOKEN` →
`server.auth_token`, `INF_THREADS` → `engine.threads`,
`INF_TEMPERATURE` → `sampling.temperature` (invalid numerics ignored);
`INF_CONFIG` selects the config file path. `ui.dev_mode` defaults to `false`
and, when enabled, exposes debug surfaces (ADR 0007 §9) — it never enables
telemetry, which must remain `false`.

## Location

1. **Portable mode:** if `./config.toml` exists beside the binary, it wins; model
   paths resolve relative to it.
2. **Per-user:** `$XDG_CONFIG_HOME/inf-pipeline/config.toml` on Linux,
   `%APPDATA%\InfPipeline\config.toml` on Windows.

## Reload classes

| Class | Keys | Behavior |
|---|---|---|
| live | `ui.*`, `sampling.*`, `rag.*` (non-model), `keybindings.*` | applied immediately |
| reload | `engine.backend`, `engine.threads`, `engine.context_size`, `models.*`, `rerank.model` | prompts "reload required"; app restarts the runtime |
| restart | `server.bind`, `server.port`, `updates.channel` | takes effect on next launch |

## Example

```toml
schema_version = 1

[engine]
backend = "auto"          # auto | cpu | gpu (desktop: explicit cpu/gpu wins;
                          # auto defers to the first-run profile, else CPU —
                          # measured wgpu decode is slower today, ADR 0017)
threads = 0               # 0 = physical cores
context_size = 8192       # 2048..32768
kv_cache = "f16"          # f16 | q8
mtp = false               # speculative decoding (Phase 3 gate)
seed = 42

[models]
default = "qwen3.5-0.8b-chat"
models_dir = "models"     # relative to config in portable mode

[models.overrides."qwen3.5-0.8b-chat"]
context_size = 8192
backend = "auto"

[sampling]
temperature = 0.7
top_p = 0.9
top_k = 40
min_p = 0.05
repetition_penalty = 1.05
max_tokens = 1024

[chat]
system_prompt = "You are a helpful, concise assistant. Cite sources with [n] when context is provided."
thinking = false
citations = true
stream = true

[personas]
dir = "personas"          # persona files (JSON); created and managed by the app
default = "default"

[rag]
enabled = true
chunk_tokens = 384
chunk_overlap = 48
contextual_prefixes = true
query_rewrites = 2
top_k = 8
candidates = 40
rrf_k = 60
mmr_lambda = 0.7
rerank = "auto"           # auto | on | off
agentic_retry = false

[rerank]
model = "auto"            # auto | qwen3-reranker-0.6b | none
top_n = 40                # reranked candidates before final selection (top_k above)

[ui]
theme = "dark"            # light | dark | amoled | <theme-pack-id>
accent = "violet"
density = "comfortable"   # comfortable | compact
font_size = 14
code_theme = "github-dark"
reduce_motion = false
sidebar = "expanded"      # expanded | collapsed

[ui.keybindings]
"chat.new" = "Ctrl+N"
"chat.stop" = "Esc"
"chat.regenerate" = "Ctrl+R"
"docs.add" = "Ctrl+O"

[server]
enabled = false
bind = "127.0.0.1"        # loopback only; non-loopback requires auth_token
port = 8765
auth_token = ""           # empty = loopback-only, no auth

[updates]
channel = "stable"        # stable | beta
auto_check = false        # opt-in; the only background request the app makes

[privacy]
telemetry = false         # must remain false; no telemetry is implemented
log_level = "info"        # error | warn | info | debug
```

## Key reference (v0)

| Key | Type | Default | Range / values | Reload |
|---|---|---|---|---|
| `schema_version` | int | 1 | 1 | restart |
| `engine.backend` | enum | `auto` | auto, cpu, gpu | reload |
| `engine.threads` | int | 0 | 0 = physical cores; 1..=cores×2 | reload |
| `engine.context_size` | int | 8192 | 2048..=32768 (model max 262144) | reload |
| `engine.kv_cache` | enum | `f16` | f16, q8 | reload |
| `engine.mtp` | bool | false | — | reload |
| `engine.seed` | int | 42 | u64 | live |
| `models.default` | string | bundled chat id | must resolve in manifest or user models | reload |
| `models.models_dir` | path | `models` | relative or absolute | reload |
| `sampling.*` | numbers | see example | temperature 0..=2, top_p 0..=1, top_k 0..=vocab, min_p 0..=1, penalty 1..=2 | live |
| `chat.thinking` | bool | false | — | live |
| `personas.dir` | path | `personas` | relative or absolute | reload |
| `personas.default` | string | `default` | persona id present in `personas.dir` | live |
| `rag.*` | mixed | see example | chunk 128..=1024, overlap 0..=chunk/2, rewrites 0..=4, top_k 1..=20, candidates 10..=100 | live |
| `rerank.model` | enum | `auto` | auto, qwen3-reranker-0.6b, none | live |
| `rerank.top_n` | int | 40 | 10..=100 | live |
| `ui.theme` | string | `dark` | built-in or theme-pack id | live |
| `ui.keybindings.*` | string | platform defaults | chord syntax, conflicts rejected | live |
| `server.bind` | string | `127.0.0.1` | loopback only unless `auth_token` is set | restart |
| `server.port` | int | 8765 | 1024..=65535 | restart |
| `server.auth_token` | string | empty | bearer token; empty means no auth | restart |
| `updates.auto_check` | bool | false | opt-in background update check | live |
| `privacy.telemetry` | bool | false | must remain false | live |

## Validation rules

- Unknown keys → error with the closest known key.
- `models.default` and any override must resolve to a detected model file with a
  verified SHA-256; otherwise the app starts in "models missing" state with a
  repair flow.
- `rag.rerank = on` with `rerank.model = none` → validation error.
- Keybinding conflicts → error listing both actions.
- `server.bind` outside loopback → rejected unless `server.auth_token` is
  non-empty; the default binds `127.0.0.1` only.
- `updates.auto_check` defaults to `false`; when enabled it is the only
  background request the app makes (model downloads happen only on explicit user
  action; no telemetry, no analytics).
- Theme pack missing fields fall back to the built-in theme, with a warning.
- `engine.context_size` above the model's trained maximum → warning + clamp.
- `privacy.telemetry = true` → rejected (not implemented by design).

## CLI

```
inf config validate [--file PATH]
inf config export [--json]        # emits the effective config with provenance
inf config import PATH [--merge]
inf config reset [--section NAME]
inf config get KEY
inf config set KEY VALUE
```

## Migration

`schema_version` drives migrations. A migration is a pure function
`ConfigVn -> ConfigVn+1` with a fixture test; downgrades are refused with a
clear message. Migrations run before validation and write a backup
(`config.toml.bak`).
