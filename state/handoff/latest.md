# Session handoff — 2026-12-11 (Session 22: P7 Frontend implemented)

## Objective

Start P7 Frontend from the founder-approved plan: Tauri 2 shell per
ADR 0005 (engine in-process, bridge contract in
`crates/server/src/bridge.rs`), research-first gate before UI/text
work, MD/TXT/HTML-only documents manager (ADR 0019), screenshot gate
on every major state.

## Phase

**P7 IMPLEMENTED (Session 22)** — full roadmap P7 scope in one burst
with recorded deferrals (thinking blocks, KaTeX, collections,
config.toml binding, packaged data-dir). **Panel CLOSED:** R1
APPROVE_WITH_NOTES; R2 APPROVE_WITH_NOTES (rerun); Q1 APPROVED
(rerun); Q2 APPROVED (rerun); fresh confirmation
APPROVE_WITH_NOTES; zero unresolved blockers. `sessions_completed=22`,
alignment counter 1 (audit due after 9 more sessions). Tree
**uncommitted** (no commit instruction received this session).
Next: commit on instruction, then P8.

## Decisions made

- **Research-first gate:** `docs/research/p7-frontend.md` (spec-derived
  viewer research: portfolio visitor / developer-reviewer / power
  user; honestly labelled not user testing) written before UI code.
- **Bridge layer (approval-gate Q2, suggested option taken):**
  `bridge.rs` extended additively (P7 commands/DTOs/`Progress`);
  real handler lives in `src-tauri` over the existing `Engine` trait
  + `inf-rag`. P5 contract tests intact.
- **Separate desktop workspace:** `src-tauri/Cargo.toml` declares its
  own `[workspace]` + lockfile (seeded from root lock; the yanked
  `serde =1.0.229` pin resolves only via an existing lock). Root
  291-test gate unaffected.
- **Panel R2 security fixes:** ingest paths canonicalized + contained
  under a documents root (`$HOME` default, `INF_DOCUMENTS_ROOT`), so
  symlink escapes and arbitrary reads are rejected in the core, not
  just the UI dialog; manifest `file` entries contained under the
  models root; Markdown links inert; `WebviewWindowBuilder`
  `on_navigation` allows only `tauri://`/loopback-dev; CSP tightened
  (`object-src/base-uri/frame-ancestors 'none'`); `isTauri()`
  detection; dialog JS pinned `~2.3.2` to match Rust `=2.3.2`.
- **Panel R1 correctness fixes:** cancel flag registered BEFORE first
  model load (Stop during load no longer lost); Ask mode shows an
  honest `Working…` button instead of a no-op Stop (ask path is
  uncancellable in P7); ingest duplicate re-checked inside the insert
  lock (TOCTOU closed); persistence moved out of the React updater;
  persist failures surfaced as a dismissible banner; legacy-DB
  `enabled` migration test + FTS `integrity-check` after delete;
  model-verify I/O errors propagate instead of masquerading as hash
  mismatches.
- **Thinking blocks DEFERRED (Q1 blocker decision):** the engine
  `GenEvent` has Token/Done only — no reasoning channel exists to
  render. The dead settings toggle was removed, the CHANGELOG claim
  corrected, and the collapsed rendering kept for when the event
  exists. Not claimed as shipped anywhere.
- **Screenshot defects fixed via vision lanes:** source drawer now
  pushes layout instead of overlaying/clipping chat text; solid
  citation chips; highlight no longer paints trailing padding;
  first-run section-3 heading moved inside its card; non-chat views
  scroll (content was unreachable below the fold at 720px — script
  now scrolls to the Danger zone and screenshots it); light-theme
  secondary-text contrast raised; blue-bubble action icons, header
  icons, Send-button state/alignment fixes; abstention icon neutral
  (Info, not alert); generation failures render a distinct red error
  box with actionable hint + labeled `Try again`.

## Verification

| Claim | Command | Observed |
|---|---|---|
| Frontend builds | `npm install --prefix apps/desktop && npm run build --prefix apps/desktop` | EXIT 0 (`/var/tmp/opencode/p7/npm-build.txt`); dist emitted, tsc clean |
| Workspace gate (286 baseline preserved + P7 tests) | `scripts/gates/task-gate.sh "cargo test --workspace" "cargo fmt --all -- --check" "cargo clippy --workspace --all-targets -- -D warnings"` | OK 3/3 exit 0; **291 passed** in-log (`/var/tmp/opencode/p7/task-gate-final.txt`); +5 vs P6 (rag: list/delete/enable, vector-disabled, legacy migration; server: 2 bridge) |
| Desktop crate tests + clippy (separate workspace) | `cargo test --manifest-path apps/desktop/src-tauri/Cargo.toml`; `cargo clippy --manifest-path apps/desktop/src-tauri/Cargo.toml --all-targets -- -D warnings` | 6 passed EXIT 0; clippy clean EXIT 0 (`desktop-cargo-test.txt`, `desktop-clippy.txt`). Tests are state/persistence unit tests (cancel registry, extension+root containment incl. symlink escape, abstain mapping, model-id, SQLite CRUD) — no Tauri-runtime handler tests exist |
| Screenshot gate — all major states | `python3 /var/tmp/opencode/p7-shots.py` (Playwright/Chromium vs `vite preview`, MOCK bridge labelled in-UI) | 16 PNGs `/var/tmp/opencode/shots/p7-*.png`: 01 first-run, 02 verified, 03 chat thread, 04 cited answer, 05 source drawer, 06 documents+chunks, 07 inspector, 08 settings dark, 09 settings light, 10 chat 1920×1080, 11 streaming+Stop 1280×720, 12 abstention, 13 ingest progress, 14 reduced-motion 720, 15 error state, 16 settings scrolled-to-bottom. Every state vision-inspected; defects fixed and rechecked clean (drawer push-layout, chips, highlight, first-run heading, scroll wrapper, contrast, error box) |
| Manual UX checklist | same script (keyboard: Ctrl+K, type into composer, Enter submits, Ctrl+1–4 nav; viewports 1280×720 + 1920×1080; light+dark shots; `emulate_media(reduced_motion)` → matchMedia True) | Keyboard send path exercised (Ctrl+K pressed, composer focused, typed, Enter submitted; script stdout persisted at `/var/tmp/opencode/p7/shots-run.txt`: `ALL SHOTS OK`, `reduced-motion media matches: True`); 1280×720 base + 1920×1080; both themes; reduced-motion media verified in-page (shot 14). Not covered: full keyboard-only traversal of every dialog (Tab order), native-window behaviour — deferred to P9 checklist |
| Research-first gate | `docs/research/p7-frontend.md` | Exists, dated before UI implementation in this session; labelled spec-derived, not user testing |
| Scope / holds | `git diff --stat` + `git status --short` | Modified: rag store/lib, server bridge, roadmap, CHANGELOG, THIRD-PARTY, .gitignore, state/docs. New: `apps/desktop/` (29 files incl. both lockfiles), `docs/research/`. NORTH-STAR.md untouched (0-line diff); no engine-kernel/HTTP/schema edits; no GPU/TTFT claims anywhere |
| JSON validity | `python3 -m json.tool state/session-state.json` | Valid |

## Risks and blockers

- **Native-window evidence gap:** screenshots are the frontend under
  vite preview with the mock bridge (labelled in-UI). The real Tauri
  webkit2gtk window, WebView2 on Windows, and in-shell real-model
  streaming latency are unverified — P9 platform checklist owns them.
  No screenshot here is presented as real-model evidence.
- **Thinking blocks absent** (deferred decision above): needs an
  engine-side reasoning event; mind the sentinel convention
  (`docs/AGENT-SAFEGUARDS.md`) when that lands.
- **Ask mode uncancellable** in P7 (documented in-UI); chat Stop
  during first model load now works via pre-registration, but a
  generation queued behind another still only sees cancel at decode
  phase (carried P5 residual).
- **Path resolution is dev-checkout-first** (`CARGO_MANIFEST_DIR`
  fallback, CWD fallback); packaged data-dir layout is P9 work.
- **Hand-mirrored Rust/TS wire types** with no contract test (R2
  note); drift surfaces at runtime, not compile time.
- **Overlay scrollbars** are invisible in still captures; scrolling
  itself was verified by script (shot 16).
- **Panel residuals (non-blocking, recorded):** error/stats fields
  are not persisted (an error-only turn writes no assistant row; the
  box is lost on reload); manifest containment is lexical (a symlink
  inside `models/` could still escape on verify-read — app-controlled
  dir, low risk); `on_new_window`/`window.open` behaviour unverified
  in native runtime (moot while anchors are inert); ingest
  validate→read TOCTOU is local-single-user only; long engine/store
  lock holds during first load/rerank stall other commands
  (responsiveness, no deadlock — R1 verified lock ordering).
- Carried from P6 unchanged: faithfulness stretch (ADR 0019),
  PDF/DOCX absent (now also enforced in the ingest command, not
  just the picker), relevance-gate dev-set calibration disclosure.

## Uncommitted files

- Everything above is uncommitted (no commit instruction this
  session). `git add --dry-run` shows a clean 29-file new set under
  `apps/` + `docs/research/` (node_modules/dist/target/.data all
  gitignored) plus 7 modified tracked files. Models/fixtures
  untouched; `.data/` app DBs are gitignored.

## Next actions

1. **Panel reruns (immediate):** R2 (security fixes), Q1 (thinking
   deferral + error state), Q2 (this handoff's evidence rows +
   persisted logs), each plus one fresh confirmation lane. Fix any
   remaining blockers, then record closure in session-state.
2. **Commit P7** on founder instruction (single commit, suggested
   subject `feat(frontend): P7 Tauri 2 desktop shell (Session 22)`).
3. **P8 Customization** (fresh session, approval gate): config.toml
   schema + JSON schema + hot reload binding the P7 settings
   surface, personas/theme packs/recipes/keybindings, custom GGUF
   import, portable mode — roadmap P8 gate incl. schema↔UI coverage
   test.
4. **P9 note:** native-window screenshots (Linux webkit + founder
   Windows/WebView2), packaged data-dir resolution, clean-VM
   install checklist.

## Signposts for the next session

- Plan: `docs/plans/0001-roadmap.md` → P7 section + Session 22 progress paragraph; P8 section next
- Spec: `docs/specs/0001-product-spec.md`; research: `docs/research/p7-frontend.md`; ADRs 0005 (shell), 0019 (P6/PDF-DOCX)
- Last commit: `658927f feat(rag): P6 closeout — judge pinned, relevance gate, ADR 0019 (Session 21)` (P7 uncommitted on top)
- Read first: `state/session-state.json`, this file, `docs/activeContext.md`
- Evidence: `/var/tmp/opencode/p7/` (task-gate-final 291, npm-build, desktop-cargo-test 6, desktop-clippy — all EXIT 0), `/var/tmp/opencode/shots/p7-*.png` (16), `/var/tmp/opencode/p7-shots.py`
