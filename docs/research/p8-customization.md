# P8 customization research — viewer types, format, density, jargon

Owner: docs-writer · 2026-12-11 · Gate: research-first (AGENTS.md L4) — written before any P8 UI code.
Sources: `docs/research/p7-frontend.md`, spec `docs/specs/0001-product-spec.md` §1/§3–§5, ADR 0007, `docs/CONFIG.md`, `docs/NORTH-STAR.md`, roadmap P8 (`docs/plans/0001-roadmap.md:410-421`).
Honesty note: spec-derived research, not user testing — no survey, interview, or usage statistic backs these recommendations; revisit after first-run feedback (same labelling as P7).

## Viewer types carried forward from P7

| Viewer | Questions they bring to P8 | Density / terminology owed |
|---|---|---|
| Portfolio visitor | "Where is that? Will this break my chat? Can I undo it?" | Low density, plain words first, one obvious action per view; numbers only when measured. |
| Developer / reviewer | "Does this bind 1:1 to a config key? Default, range, reload class?" | Exact dotted keys, values, ranges, provenance on demand. |
| Power user | "Can I tune, share, and reset this quickly, incl. from a recipe or file?" | Compact, searchable, resettable per key; advanced knobs one disclosure away. |

## Per-item decisions (binding on P8 implementation)

### 1. Settings density and grouping (12 config sections)
- **Viewers:** all three. **Format:** progressive disclosure, not one long page — a section nav showing
  one section at a time, plus search matching both plain label and dotted key (e.g. `rag.rrf_k`).
- **Nav groups → sections:** Model & engine (`engine`, `models`); Chat & personas (`chat`, `personas`);
  Sampling (`sampling`); Documents & retrieval (`rag`, `rerank`); Appearance (`ui`); Keybindings
  (`ui.keybindings`); Local server (`server`); Updates & privacy (`updates`, `privacy`). None hidden.
- **Every control row:** plain label first, dotted key small/mono beneath, current value, default shown,
  per-key reset when changed, "Explain this" tooltip (ADR 0007 §6), and a reload badge in CONFIG's exact
  classes: "Applies immediately" (live), "Reload required" (reload), "Next launch" (restart).
- **Reset/export/import location:** per-section reset in the section footer; full-file actions only in a
  "Settings file" block at the foot of the nav (Export / Import settings file, Reset all settings),
  visually apart from theme/recipe import (§3–4). Reset-all confirms with its scope named (spec §5).

### 2. Personas — editing and switching
- **Viewers:** visitor picks, power user authors. **Questions:** "Who am I talking as? Can I see it?"
- **Format:** persona list + detail; plain summary first, full text in a collapsed editor labelled
  "Instructions this persona gives the model (system prompt)". Chat-side selector sets
  `personas.default` (live, CONFIG) and affects subsequent messages, never rewrites history.
- **Needs review:** persona text vs `chat.system_prompt` precedence is unstated in the sources read.
  Do not invent concatenation; the plan must name it before this editor is coded.

### 3. Theme packs — preview, tokens, validation wording
- **Viewers:** visitor chooses by look; power user edits tokens/CSS. **Format:** gallery cards, each a
  live mini-preview (background, bubble, button, accent); editing is two-layer — visual swatches for
  the visitor, exact token-name table beneath for the power user, kept in sync. Preview first;
  "Apply theme" persists `ui.theme`.
- **Wording (CONFIG/ADR 0007):** missing fields = non-blocking warning — "Missing `<field>` — using the
  built-in theme's value instead" — and the pack still applies. Remote URLs, script execution, CSS
  beyond the documented subset, or anything breaking the CSP = blocking, names the field/rule, pack
  not applied. The exact allowed CSS subset is stated only by those exclusions — **needs review**.

### 4. Recipes — import/export UX
- **Viewers:** power user exports; visitor may receive one. **Questions:** "What will change? Overwrite?"
- **Format:** recipe = ADR 0007 JSON bundle (persona + theme + retrieval preset + model preferences).
  Picking a file opens a preview, never applies at once: table of setting, current → recipe value,
  conflicts highlighted, unknown keys with closest-known-key suggestion (CONFIG). One "Apply recipe"
  then changes persona, theme, and retrieval preset together (spec §4). Export shows the recipe name
  and suggested filename (`<recipe-name>.json`) before saving. Label "Shareable setup (recipe)";
  recipes are subset bundles, not config backups (§1).

### 5. Keybindings — chord capture, conflicts
- **Viewers:** all. **Format:** click a binding → "Press a key combination…" capture showing the
  canonical chord (`Ctrl+N`); secondary text entry for exact chord syntax. Plain action label first,
  dotted id (`chat.new`) beneath.
- **Conflict wording:** blocking and specific — "`<chord>` is already used by <Other action> (`<id>`).
  Pick a different combination." (CONFIG: rejected, both actions listed.) Offer "Cancel" and a jump to
  the other action; never silently swap. Per-row reset + "Reset all keybindings"; live class.

### 6. Advanced retrieval panel
- **Viewers:** power user/developer; visitor via one "Advanced retrieval" disclosure only. **Questions:**
  "What does this do in plain words? Default? Will my documents change?"
- **Jargon without dumbing down:** plain label first, exact term kept in tooltip + key — "Merge ranking
  constant — explain: RRF k (`rag.rrf_k`)", "Balance similar vs varied results — explain: MMR lambda
  (`rag.mmr_lambda`)"; first use in the view carries a one-line gloss (P7 rule). Every row: value,
  range, "Default `<value>`", per-key reset.
- **Chunk knobs** (`rag.chunk_tokens`, `rag.chunk_overlap`, `rag.contextual_prefixes`) carry "Applies to
  newly added or reindexed documents" + pointer to reindex (spec §3.1) — never imply existing chunks
  change silently. `rerank.model` is labelled "Reload required" (CONFIG reload table) in this panel too.

### 7. Per-conversation overrides
- **Viewers:** visitor + power user. **Questions:** "Why is this chat different? Change just this chat?"
- **Format:** one header button opens a "This conversation" panel — discoverable, nothing added to the
  message stream. Rows show Effective vs Global (Settings) value with "Use global value" reset; the
  button badges a count only when overrides are active. Footer: "Changes here apply only to this
  conversation." Roadmap P8 lists the feature; spec §3.2 lists it as stretch.
- **Needs review:** the overridable key list is unstated — the plan must enumerate it; reload-class keys (model/context) must not silently apply per conversation.

### 8. Custom GGUF import
- **Viewers:** power user; developer/reviewer verifies. **Questions:** "Right file? Passed? Replaces mine?"
- **Metadata preview before import (measured values only):** file name, architecture, quantisation, file
  size, SHA-256 (verified, mono, middle-truncated with copy), per-check supported/not — supported =
  compatible Qwen3/Qwen3.5 text (ADR 0007). Import adds a selectable model without restart (spec §4)
  and never replaces the current default unasked.
- **Rejection wording:** the specific failed check, never generic failure — "Architecture `<x>` is not
  supported. Supported: Qwen3 / Qwen3.5 text models." Rejected files never enter the model list.
- **Tokenizer-missing — needs review:** sources pin a bundled `tokenizer.json` for bundled models but state no import detection/handling rule. If the probe reports tokenizer state, show its own row ("Tokenizer: found / missing"); if missing, block the chat-capable claim with that reason + next step, and promise no repair path no source describes.

### 9. Dev mode and redacted debug bundle
- **Viewers:** developer/reviewer + power user filing a bug; never a visitor landing surface (on
  demand, like P7's inspector). **Questions:** "What did the model actually see? Can I share this?"
- **Format:** "Developer tools" disclosure: exact prompt, token ids, retrieval scores, timings
  (ADR 0007 §9). "Copy debug bundle" = redacted report on that explicit action only, never auto-sent
  (NORTH-STAR: offline, no telemetry).
- **Never in the bundle:** the `server.auth_token` value — always `[redacted]`. List bundle contents
  before copy/export (it may contain prompt/document text) so the user reviews what leaves the machine.
  **Needs review:** CONFIG v0 names no dev-mode key and ADR 0007 §2 makes a non-key control a defect —
  resolve key/default before building the toggle.

### 10. Portable mode
- **Viewers:** visitor on USB/demo ("will my settings travel?"), power user verifying the path.
  **Format:** status line in Updates & privacy (or the Settings-file block): "Portable mode: On — using
  the settings file next to the app: `<path>`" / "Off — using your usual settings folder: `<path>`",
  path copyable.
- **Plain explanation, no terminal:** "Put `config.toml` in the same folder as the app. The app reads
  that file instead of your usual settings folder, and looks for models beside it." No "exe-adjacent"/
  "working directory" in visitor copy. Refresh timing after moving the file is unstated (**needs
  review**): label it "settings file loaded from", claim no live detection.

## Implementation directives

1. Settings: one-section-at-a-time nav over the §1 groups, search over plain labels and dotted keys, no stub controls; every control binds 1:1 to a CONFIG key (ADR 0007 §2).
2. Each control shows plain label, dotted key, value, default, range, reload badge, "Explain this"
   tooltip, and per-key reset when changed.
3. Per-section reset in section footers; Export/Import settings file and Reset all settings only in
   the "Settings file" block; reset-all confirms with scope named.
4. Personas: summary first, system-prompt text collapsed; chat selector sets `personas.default`;
   resolve persona-vs-`chat.system_prompt` precedence in the plan first.
5. Theme packs: live preview, swatches synced to token table, Apply persists `ui.theme`; missing field = warning + built-in fallback; remote URL/script/out-of-subset CSS = blocking named error.
6. Recipes: preview diff (current → recipe) before applying; unknown keys get a suggested correction; one Apply changes persona + theme + retrieval preset; export shows name and `<name>.json` first.
7. Keybindings: chord capture primary, text entry secondary; conflicts block naming both actions/ids,
   with Cancel and jump-to-other; per-row reset and reset-all.
8. Advanced retrieval: collapsed by default; plain label + exact term in tooltip; value, range,
   "Default `<v>`", per-key reset on every row.
9. Chunk knobs labelled "Applies to newly added or reindexed documents" with reindex pointer;
   `rerank.model` labelled "Reload required".
10. Per-conversation overrides: header button + "This conversation" panel only; effective vs global with "Use global value"; count badge; expose only plan-enumerated keys.
11. GGUF import: arch/quant/size/SHA-256/per-check table before import; specific rejection reasons;
    rejected files never listed; compatible files selectable without restart.
12. Tokenizer-missing: show only probe-reported state as its own row; block the chat-capable claim;
    invent no repair flow.
13. Dev mode: on-demand prompt/token-id/score/timing disclosure; resolve its missing config key first.
14. Debug bundle: explicit action only, contents listed first, `server.auth_token` always `[redacted]`, never sent anywhere.
15. Portable mode: loaded-from path status line (copyable) with the §10 same-folder wording; claim
    no live detection.
16. P7 jargon rule throughout: gloss on first use in the view, exact term retained, and nothing
    labelled measured that was not measured.

## Could not verify (needs review)

- Persona vs `chat.system_prompt` precedence; dev-mode key/default; exact allowed theme-CSS subset;
  GGUF tokenizer detection/handling; per-conversation overridable keys; portable refresh timing.
- UI format for full settings-file export: CONFIG specifies native TOML plus a CLI `--json` flag; the
  UI must label the format it writes and round-trip it (spec §4).
- Nothing above rests on user testing; viewer needs derive from spec §1 jobs and §5 principles, ADR 0007, and CONFIG v0.
