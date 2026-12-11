# Session handoff — 2026-12-11 (Session 23: P8 Customization implemented)

## Objective

Start P8 Customization from the founder-approved plan: config.toml
schema + JSON schema + validation + hot reload binding the P7 settings
surface for real; personas, theme packs, recipes, keybindings,
per-conversation overrides, advanced retrieval panel, dev mode, custom
GGUF import, portable mode — with the roadmap gate (schema↔UI coverage,
round-trips, portable from a different CWD) and the screenshot +
research-first gates.

## Phase

**P8 IMPLEMENTED + PANEL CLOSED (Session 23)** — tiers recorded honestly
(27/52 keys effective, 14 stored, 10 not-yet-effective badged with
reasons, 1 headless), nothing tiered claimed as effective. P7 committed
first as `9f43d96` on founder go-ahead. **Panel:** round 1 Q2 APPROVED,
R1/R2/Q1 CHANGES_REQUESTED → fix rounds (token-safe diagnostics incl.
escaped-quote span, export→import token preservation, ask consumes
effective config, max_tokens/accent tier honesty, hot-reload/atomic/
import hardening) → reruns R1 APPROVE_WITH_NOTES, R2
APPROVE_WITH_NOTES, Q1 APPROVED (tiering ruled ADR-0007-literal
compliant; 10-key functional partial disclosed + founder-approved),
Q2 APPROVED, fresh confirmation APPROVE_WITH_NOTES. Zero unresolved
blockers. `sessions_completed=23`, alignment counter 2 (audit due after
8 more sessions). Final gates after all fixes: workspace 321 OK,
desktop 21 + clippy EXIT 0, npm EXIT 0. Next: P9 (fresh session).

## Decisions made

- **Defaults canonicalized to CONFIG.md v0** (founder-approved at gate):
  CLI `inf run` defaults aligned (max-tokens 1024, top-k 40, min-p 0.05);
  ask/eval paths kept their own limits.
- **Tiered coverage** (the approved alternative to fake-binding every
  key): `scripts/config-coverage.py` requires every schema leaf to have a
  UI binding with a tier — effective / stored / not-yet-effective+reason /
  headless. 27/14/10/1 split.
- **config.toml is the single source of truth** in desktop; the P7 SQLite
  `settings` KV is migrated once (`theme` only; `first_run_done` stays
  app-state, `profile` orphaned by design).
- **Persona precedence:** selected persona's system_prompt wins;
  `chat.system_prompt` is the fallback. Ask path keeps its cite.rs prompt
  (persona tiered there), fixed answer max_tokens=512/seed=42 by design.
- **Hot reload:** (mtime,len) stamp check on backend calls; invalid file
  keeps last-good config + redacted diagnostics; live/reload/restart
  badges in UI. No fs-watcher dependency.
- **Security hardening from panel R2/R1:** TOML-error diagnostics are
  snippet-free (`summarize_toml_error` + `redact_secrets` incl. serde
  invalid-type value scrub — integer-token regression test);
  export→import preserves `server.auth_token` through redacted exports
  (merge + carry-over, smoke-verified); config writes atomic
  (tmp+rename, `.bak`, Unix 0600); GGUF import under registry lock with
  destination re-hash; theme token values validated; PACK_VALUE_RE
  anchored.
- **Qwen3 tokenizer rule:** qwen3-arch imports without an explicit
  tokenizer file fail at load with a specific error instead of silently
  using the Qwen3.5 tokenizer (manifest has no Qwen3 tokenizer entry to
  fall back to — recorded, not hidden).
- **Research-first gate:** `docs/research/p8-customization.md` written
  before UI code; 16 implementation directives (2 bounded deviations:
  recipe preview is JSON+diff-lite not a full conflict table; theme
  preview is card-based with visible pack application verified by shots).

## Verification

| Claim | Command | Observed |
|---|---|---|
| Workspace gate | `scripts/gates/task-gate.sh "cargo test --workspace" "cargo fmt --all -- --check" "cargo clippy --workspace --all-targets -- -D warnings"` | OK 3/3 exit 0; **321 passed** in-log (`/var/tmp/opencode/p8/task-gate-final.txt`); +30 vs P7 (config 25, server sampler/bridge, rag k-test, cli) |
| Desktop crate gate | `cargo test --manifest-path apps/desktop/src-tauri/Cargo.toml`; clippy `-D warnings` | **21 passed** EXIT 0; clippy clean EXIT 0 (`/var/tmp/opencode/p8/desktop-gate-final.txt`) |
| Frontend builds | `npm run build --prefix apps/desktop` | EXIT 0 (`/var/tmp/opencode/p8/npm-build-final.txt`) |
| Schema↔UI coverage | `python3 scripts/config-coverage.py` | EXIT 0, 52/52 leaves bound (27 effective/14 stored/10 not-effective/1 headless) (`config-coverage.log`) |
| Config export→import round-trip + token preservation | Inc1 smoke (`/var/tmp/opencode/p8/smoke.log`, cmp identical, token 0 occurrences) + panel-fix smoke (`token-preservation-smoke.log`: export 0 occurrences → merge-import get `"s3cr3t-value"` → replace-import get `"s3cr3t-value"`) | PASS both |
| Recipe round-trip | `cargo test -p inf-config` (`recipe_apply_and_json_round_trip`) | PASS in workspace log |
| Invalid-config diagnostics | config_tests (`telemetry_true_rejected`, `keybinding_conflict_rejected`, `unknown_key_error_contains_suggestion`, rerank/non-loopback cross-field) + `inf config validate` on unterminated-token file | Rejected with snippet-free redacted message, exit 1 (no secret in output) |
| Custom GGUF import + chat | desktop `import_real_model_registers_it` (real-file register+resolve) + CLI chat from imported copy (`gguf-import-chat.log`: CMD header, EXIT 0, 2 tokens generated from `…/imported/qwen35-test-00000000.gguf`; answer "Lyon" is 0.8B quality, mechanical proof only) + sha256 log | PASS (mechanical) |
| Portable mode from different CWD | `bash scripts/portable-smoke.sh` | EXIT 0: exe-adjacent config resolved from another CWD, decoy XDG config ignored (`portable-smoke-final.log`) |
| Screenshot gate — all major P8 states | `python3 /var/tmp/opencode/p8-shots.py` (Playwright vs vite preview, MOCK bridge labelled in-UI) | 14 PNGs `/var/tmp/opencode/shots/p8-*.png`, ALL SHOTS OK (`shots-run3.txt`); vision-verified: 01 overrides, 02 engine, 03 model manager+import, 04 sampling, 05 personas, 06 retrieval, 07 appearance+theme preview, 08/09 Midnight Amber visibly applied (warm brown/amber, no blue), 10 keybindings incl. regenerate, 11 server, 12 dev mode, 13 settings file/portable wording, 14 bottom/danger zone. Defects found+fixed+rechecked: invisible theme pack, sticky settings nav, shot-14 duplicate |
| Research-first gate | `docs/research/p8-customization.md` | Exists, written before P8 UI code in session flow; labelled spec-derived, not user testing |
| Scope / holds | `git diff HEAD -- docs/NORTH-STAR.md` (0 lines); diff stat | NORTH-STAR untouched; thinking badged not-effective (no reasoning channel), PDF/DOCX absent, collections text corrected to deferred, no GPU/TTFT claims, no packaged-data-dir claims |
| JSON validity | `python3 -m json.tool state/session-state.json` | Valid |

## Risks and blockers

- **Panel residuals (non-blocking, recorded):** config tmp filename is
  pid-only (concurrent same-process writers would collide; unreachable
  today — sync Tauri commands + single-threaded CLI); registry skip is
  silent (a later import rewrites user-models.json without bad entries,
  deliberate); `imported/` prefix construction duplicated in two state.rs
  sites; `resolve_tokenizer` swallows manifest-read errors into the
  needs-tokenizer message.
- **Tiered-key debt (10 not-effective):** repetition_penalty,
  chat.thinking, rag chunk/query-rewrite/agentic/mmr/contextual knobs,
  ui.code_theme. Badged in UI with reasons; closing any needs its own
  engine/desktop gate.
- **Stored-only keys (14)** round-trip and validate but are not consumed
  by the desktop runtime (load-time/headless/restart classes).
- **Mock divergence:** browser-preview mock validates a subset of ranges
  and imports JSON only (labelled); native Tauri window behaviour for new
  commands (camelCase args, capture, CSP pack CSS) is unverified until P9.
- **Qwen3 imports without tokenizer files fail at load** with a specific
  error by design (no silent wrong-vocab chat).
- Carried from P7 unchanged: faithfulness stretch (ADR 0019), ask-mode
  uncancellable in UI honesty terms (backend ask still has no cancel
  flag), dev-checkout path resolution defaults (portable mode now
  exe-adjacent-aware; packaged layout still P9).

## Commits (Session 23)

- `9f43d96` P7 (step 0, founder go-ahead), then P8 in three splits:
  config core+CLI+schema / desktop binding+import / frontend+docs+state.
  Models untouched; imported-test GGUF copy lives only in /var/tmp.

## Next actions

1. **P9 Packaging** (fresh session, approval gate): installers, packaged
   data-dir, native-window screenshots, clean-VM/container smoke.
2. Tiered-key debt only via own gates (repetition penalty in sampler,
   token chunk knobs, desktop MMR, thinking channel).

## Signposts for the next session

- Plan: `docs/plans/0001-roadmap.md` → P8 section + Session 23 progress paragraph; P9 next
- Spec: `docs/specs/0001-product-spec.md`; research: `docs/research/p8-customization.md`; ADR 0007 (customization), `docs/CONFIG.md`
- Last commits: `9f43d96 feat(frontend): P7 Tauri 2 desktop shell (Session 22)`; P8 uncommitted on top (pending panel reruns)
- Read first: `state/session-state.json`, this file, `docs/activeContext.md`
- Evidence: `/var/tmp/opencode/p8/` (task-gate-final 321, desktop-gate-final 21, npm-build-final, config-coverage, portable-smoke-final, token-preservation-smoke, gguf-import-chat, smoke), `/var/tmp/opencode/shots/p8-*.png` (14), `/var/tmp/opencode/p8-shots.py`
