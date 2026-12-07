# ADR 0007 — Customization is config-first, not settings-menu-first

- **Status:** accepted (2026-12-08)
- **Deciders:** founder, orchestrator
- **Supersedes:** nothing

## Context

The founder asked for user customization as a first-class feature: visitors
should be able to change models, behavior, retrieval, appearance and workflow
without forking the app. Bolting a settings table onto the UI late produces
hidden state, untestable combinations and a second source of truth.

## Decision

1. **One schema, one file.** Every tunable lives in `config.toml`, validated
   against a published JSON schema (`docs/CONFIG.md`). Precedence: defaults <
   config file < environment < CLI flags < UI overrides persisted back to the
   file. Unknown keys are errors with a suggested correction.
2. **UI binds 1:1 to keys.** A settings control that is not a config key is a
   defect. A test enumerates schema keys and asserts each has a UI binding (or a
   documented headless-only reason).
3. **Hot-reload classes.** Appearance, sampling defaults, retrieval knobs and
   keybindings apply live; model, backend and context changes require a reload
   and say so in the UI.
4. **Portable mode.** If `config.toml` sits beside the binary, it wins over the
   OS config directory; models resolve relative to it. USB-friendly.
5. **Import/export.**
   - **Recipes:** one JSON bundling persona + theme + retrieval preset + model
     preferences; one-click import/export ("share your setup").
   - **Theme packs:** JSON design tokens + optional CSS, loaded from a `themes/`
     folder with live preview and validation. Validation allows design tokens and
     a documented CSS subset only: no remote URLs, no script execution; packs are
     injected into the app's own document under the existing CSP.
   - **Model import:** any compatible GGUF (Qwen3/Qwen3.5 text) with metadata
     preview, SHA-256, architecture/quant validation, per-model overrides.
6. **Advanced surface.** Retrieval knobs (chunk size/overlap, hybrid weights,
   RRF k, top-k, rerank on/off, MMR, query rewriting, agentic depth), sampling,
   KV quantization, MTP toggle, GPU on/off, thread count — each with an
   "explain this" tooltip and a reset.
7. **Keybindings** are user-editable with conflict detection and reset.
8. **Extensibility (stretch):** declarative plugin hooks (JSON tool definitions)
   and an optional WASM post-processor ABI for retrieval, loaded from
   `plugins/`. Not required for v1.0.
9. **No hidden state.** Dev mode exposes the exact prompt, token ids, retrieval
   scores and timings; "copy debug bundle" produces a redacted report.

## Alternatives

1. **Settings-only database (no file).** Simple UI, but opaque, hard to diff,
   impossible to share, and hostile to power users.
2. **Environment-variable-only configuration.** Great for CI, poor for humans.
3. **Full plugin API from day one.** Highest flexibility, highest risk; deferred
   to a stretch tier after the core ships.

## Consequences

- Positive: testable configuration matrix, shareable setups, portable demos,
  and a credible "hackable" story for the portfolio.
- Negative: schema discipline from Phase 1 (every phase must register its keys);
  migration code for config versions; more UI surface to test.
- Guardrail: `inf config validate`, `export`, `import`, `reset` and a round-trip
  test are part of Phase 8's gate.

## Evidence

- Phase 8 gate: schema-to-UI coverage test, recipe round-trip, portable-mode
  test, invalid-config diagnostics.
- Upstream patterns: Ollama/llama.cpp CLI flags, LM Studio presets, VS Code
  settings.json + schema, Tauri app config conventions.
