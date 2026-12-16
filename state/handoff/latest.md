# Session handoff — 2026-12-11 (Session 24: P9 Packaging, Linux gate passed)

## Addendum 2026-12-13 (Session 24 cont.: Broom rebuild + fix rounds — COMMITTED this commit)

Founder replaced Hallmark with the Broom bake-off variant and ordered a
from-scratch rebuild (old UI deleted from tree; branch
`archive/ui-pre-broom-2026-12-12` + `/var/tmp/opencode/pre-broom-src-backup-2026-12-12`).
23 agents: 12 spec/contract inventories, 11 rebuild lanes, then founder
7-item fixes, 5 tester lanes, and 3 panel rounds. Final panel: R1
APPROVE_WITH_NOTES, R2 APPROVED, Q1/Q2 APPROVED, fresh APPROVE_WITH_NOTES;
zero unresolved blockers. Evidence: npm + tauri builds exit 0
(`/var/tmp/opencode/broom2-*-final.log`), `/var/tmp/opencode/retest2-evidence.txt`
(full-bleed gaps 0, collapse 72px, Ctrl+1–4 from composer, mockerror
edit-reload repro, branch interleave repro5, drawer@1024 bottom-stick),
vision PASS shots `broom4-*`/`broom5-*`/`retest-15` in `/var/tmp/opencode/shots/`.
Contracts untouched (bridge/main diff 0; settingsBindings 1 help line;
types.ts gains frontend-only `UiMessage.persisted`). New dependency:
tauri-plugin-fs =2.7.1 (JS ~2.7.1), capability scoped to
Desktop/Documents/Downloads write-text-file only. Residual cosmetics:
Branch click during edit-truncate window silently no-ops; regen intent
during in-flight window dropped not deferred; mobile composer in-flow
(page scroll); drawer "Claim" section + inspector timings omitted (no
data fields — documented, nothing fabricated). Next: P10 (fresh session,
approval gate); founder-pending alpha.7 real-Windows test + updater
deferral + GPU bite-bullet unchanged.

**Addendum 2 (same day, founder 9/10 follow-up — committed+pushed this
commit):** native Settings void fixed via percentage height chain
(unlayered `.page{height:100dvh}`→`height:100%`, body overflow hidden;
preview gap 0 @900/1200/800 — native visual recheck founder-gated);
chat header collapsed 180px→36px slim row, then founder-ordered removal
of header title/subtitle/Chat|Ask items (mode toggle relocated into
composer row, Ask preserved). README polished + hero swapped (cropped
Broom dark shot, sidebar excluded). Panel broom3+broom4: R1/R2/Q1/Q2
APPROVED (Q2 native recheck pending founder eyes). Evidence appended in
`/var/tmp/opencode/retest2-evidence.txt` (broom3/broom4 sections).

**Addendum 3 (same day, founder-requested verification + video —
committed+pushed this commit):** current-build Windows check via CI
run 49083454736 artifacts — Wine 11.23 clean prefix PASS (install,
manifest present, graceful selftests, GUI alive 45 s) and Bottles
flatpak fresh bottle PASS (install + shortcut, selftests graceful,
WebView2 GUI sustained 5–30 s polls). Real-Windows native install
still founder-only. Brag video regenerated with Broom UI
(`scripts/brag-video.sh`: 8 recaptured `docs/assets/shots/*.png`,
zoom capped 1.015, font path fix; 32 s, vision-checked frames).
Next: P10 (fresh session, approval gate) + founder-pending items.

**Addendum 4 (same day, Windows blank-window fix — committed+pushed):**
Founder: alpha.7 setup on Windows 10 → blank/white window (missing
WebView2; no `webviewInstallMode` was set). Fix `431169d`:
`embedBootstrapper` silent (~2 MB; setup 11.41→13.65 MB). Tag
`v0.1.0-alpha.8` → draft release published (run 49135267242).
Wine 11.23 smoke of shipped `setup.exe` (sha256 `12d8b05a…`) PASS:
install, manifest present, graceful selftests, GUI alive 45 s.
Founder native-Windows retest = final gate; if still blank, next
suspect is WebView2 GPU accel on that machine.

## Objective

Start P9 Packaging from the founder-approved Option A plan: packaged
data-dir resolution replacing the dev-checkout default, `--selftest` on
both binaries, first-run model verification/repair/download, Linux
.deb/AppImage built on the ubuntu-22.04 glibc floor, clean-container
smoke gate, Windows NSIS (offline + web) via release CI, checksums and
signing hooks — with the research-first and screenshot gates honored.

## Phase

**P9 LINUX GATE PASSED + CI PUBLISHED (Session 24)** — `scripts/smoke.sh`
run 3 exit 0 in a clean `ubuntu:22.04` container, and the GitHub release
workflow executed end-to-end: dry-run 48708125556 success (all legs),
tag `v0.1.0-alpha.2` run 48715492244 success incl. publish job → **draft
release published** with deb + AppImage + NSIS offline + NSIS web +
`SHA256SUMS.txt` (alpha.1 publish failed on `gh` repo context, fixed via
`--repo`; see Verification). Windows install remains **pending-founder**
(not claimed). In-app updater client deferred post-v1.0 (secret-gated
signing hooks only; founder approval of deferral requested in-session).
Panel: R1/R2 APPROVE-family after fix rounds; Q1/Q2 gaps were the CI
execution + Windows items, addressed by the runs above except the
founder Windows checklist. `sessions_completed=24`, alignment counter 3
(audit due after 7 more sessions).

## Decisions made

- **Option A (founder pick at gate):** offline installers primary;
  web variant = small app-only NSIS whose models download in-app on
  first run (explicit action, SHA-256 verified, resumable) — the same
  downloader backs FirstRun repair. Bundle set = manifest `bundle:true`
  as-is (chat+tokenizer+embed+reranker = 1.82 GB), recorded interpretation
  of the founder's single-letter "A" reply.
- **Packaged paths:** env `INF_*` > dev checkout with manifest > packaged
  probing (`../lib/Inf-Pipeline/resources/models` deb/AppImage,
  `resources/models` NSIS, `../share/inf-pipeline/models`) > legacy
  fallback. Writable primary models dir (platform data dir) + read-only
  bundled fallback; imports/downloads write primary only. Portable-mode
  precedence preserved (portable smoke PASS).
- **Resources staging:** models are staged into
  `src-tauri/resources/models/` by `scripts/stage-bundle-models.sh`
  (gitignored copies, size-verified) because `../../../` resource paths
  were mangled by the bundler into `_up_/_up_/_up_/models` in the .deb.
- **glibc floor is a hard build constraint:** host-built artifacts need
  GLIBC_2.39 and fail on Ubuntu 22.04 (smoke run 1 evidence). Release
  artifacts must be built on ubuntu-22.04 — locally via
  `scripts/build-ubuntu2204.sh` (dockerized), in CI on the 22.04 runner.
  Measured packaged ceiling: GLIBC_2.34.
- **JS/Rust Tauri alignment:** npm floated to api/cli 2.13.0 while the
  Rust crate's latest is 2.12.7 and the bundler rejects minor mismatch;
  pinned `@tauri-apps/api@2.12.5` + `@tauri-apps/cli@2.12.6`.
- **Research-first gate:** `docs/research/p9-packaging.md` written before
  P9 UI code (viewer/question/format analysis + 8 directives).
- **Founder live-session fixes:** founder ran the dev app, reported
  unstyled native controls, broken-feeling settings scroll, slow
  generation in CPU and GPU modes. Causes recorded honestly: debug build
  (unoptimized), GPU decode is the ADR 0017 stretch item (4.80 tok/s
  measured), FirstRun profile pick is stored-only (routing follows
  config). UI defects fixed in `index.css`/FirstRun/SettingsView/ChatView
  (color-scheme + accent-color, styled scrollbars/range/selects, sticky
  FirstRun CTA footer, chat empty state, keybinding Save states,
  textarea/contrast/token-placeholder) and vision-verified.
- **Updater deferred:** no `tauri-plugin-updater` client and no signed
  release cut; CI carries secret-gated signing env hooks only. Recorded
  as deferred, not shipped.

## Verification

| Claim | Command | Observed |
|---|---|---|
| Workspace gate | `scripts/gates/task-gate.sh "cargo test --workspace" "cargo fmt --all -- --check" "cargo clippy --workspace --all-targets -- -D warnings"` | OK 3/3 exit 0; **324 passed** in-log (321 baseline + 3 CLI selftest tests incl. panel R1 zero-token test) (`/var/tmp/opencode/p9/task-gate-workspace.log` pre-fix run 323 + post-fix CLI run) |
| Desktop gate | `cargo test --manifest-path apps/desktop/src-tauri/Cargo.toml` + clippy `-D warnings` + fmt | **33 passed** EXIT 0 (21 P8 baseline + packed-paths/selftest/downloader + panel R1 empty-env/bundle-problems tests); clippy clean after `too_many_arguments` allow on `model_dto_for` |
| CLI `--selftest` real run | `cargo run -q -p inf-cli -- --selftest --models-dir models` | EXIT 0: 4 bundle files `sha256 verified`, `selftest generation: 2 tokens`, `SELFTEST OK` (`cli-selftest-real.log`) |
| Desktop `--selftest` real run | built `inf-desktop --selftest` (dev models) | EXIT 0, `SELFTEST OK` (`desktop-selftest.log`) |
| Linux bundles built (22.04 floor) | `bash scripts/build-ubuntu2204.sh` (docker ubuntu:22.04) | EXIT 0: deb 1.65 GiB + AppImage 1.72 GiB in `/var/tmp/opencode/p9/bundle2204/`; checksums `514854cf…` (deb), `f6af6d61…` (AppImage) in `SHA256SUMS-bundle2204.txt`; packaged binary max `GLIBC_2.34` (strings scan) |
| **Clean-container smoke gate** | `bash scripts/smoke.sh --deb <bundle2204 deb> --appimage <bundle2204 AppImage>` | **SMOKE PASS exit 0** (run 3): install OK, desktop `--selftest` OK (4 bundle files from `/usr/lib/Inf-Pipeline/resources/models`), CLI `--selftest` OK + generation 2 tokens, headless chat `Hello!` 37.91 tok/s container CPU, uninstall OK, AppImage extract + `--selftest` OK (`smoke-run3.log`, also `smoke.log`) |
| Smoke caught host-glibc defect | run 1 vs host-built .deb | `GLIBC_2.39 not found` on ubuntu:22.04 → FAIL recorded, fixed by 22.04 container build (`smoke-run1.log`); run 2 caught stale host CLI sidecar (`GLIBC_2.44`, cp-order bug in build script) → fixed, run 3 PASS |
| Schema↔UI coverage + portable regression | `python3 scripts/config-coverage.py`; `bash scripts/portable-smoke.sh` | EXIT 0 both: 52/52 (27 effective/14 stored/10 not-effective/1 headless unchanged); portable PASS from different CWD (`config-coverage.log`, `portable-smoke.log`) |
| Screenshot gate — founder defects + fixes | Playwright vs vite dev (mock bridge, labelled) `/var/tmp/opencode/p9-shots.py` + `/var/tmp/opencode/p9-fix-shots.py`; vision subagent both rounds | Round 1 ranked defects (S1 FirstRun CTA clipped, invisible settings scrollbar, native checkbox/radio/slider styling; chat void); round 2 all six areas **FIXED, no regressions** (`/var/tmp/opencode/shots/p9-live-*.png`, `p9-fix-*.png`) |
| Native-window live check | founder ran `tauri dev` then release binary on own screen | Founder-reported defects matched screenshot round 1 exactly; fixes hot-reloaded into the live window. Native captures are browser-preview of the identical frontend (no grim/scrot on this Wayland host) — stated honestly, not claimed as native PNGs |
| Research-first gate | `docs/research/p9-packaging.md` | Exists, written before P9 UI code; labelled spec/code-derived, not user testing |
| Scope / holds | `git diff --stat`; NORTH-STAR untouched | No engine/RAG/server logic changes (CLI + desktop + frontend + scripts/CI/docs only); thinking/PDF-DOCX/tiered keys still deferred and badged; no GPU/TTFT/win-install claims |
| GitHub release CI dry-run | `gh run view 48708125556` (workflow_dispatch publish=false on main) | **success** all legs: ubuntu-22.04 deb ✓, AppImage ✓, windows-latest NSIS ✓ (offline+web steps); artifacts uploaded (1.77 GB windows / 1.84 GB appimage / 1.77 GB deb) |
| Draft release published | tag `v0.1.0-alpha.2` run 48715492244; `gh release view v0.1.0-alpha.2 --json url,isDraft,assets` | **draft=true**; assets uploaded: deb 1,770,968,122 B (sha256 `0b40e931…`), AppImage 1,844,017,656 B (`b4289ab0…`), NSIS offline 1,760,711,960 B (`10d477bb…`), NSIS web 9,674,210 B (`83d1f785…`), `SHA256SUMS.txt` downloaded+verified (`/var/tmp/opencode/p9/release-assets/`) |
| Alpha.1 publish failure (caught) | run 48711920713 publish job log | Builds success; publish failed `failed to run git: not a git repository` (no-checkout job + `gh release create`) → fixed with `--repo "$GITHUB_REPOSITORY"` (`4c7b0d6`), alpha.2 green |
| Panel (4 lanes + reruns) | R1/R2/Q1/Q2 round 1 → fixes → R1 APPROVE_WITH_NOTES, R2 APPROVE (after publish-gate fix `9aa8a0d`); Q1/Q2 gaps = CI execution + Windows + native PNGs (CI now executed; Windows pending-founder) | Reviewer family green; requirements-family residual is founder-owned Windows checklist only |

## Risks and blockers

- **Windows unverified (pending-founder):** NSIS offline+web exist only
  as `release.yml` steps (windows-latest). No local Windows build, no
  install check, `release.yml` never executed on GitHub. First tag (or
  `workflow_dispatch` + publish) is the first real execution.
- **Updater client deferred:** signing hooks are env-gated secrets;
  founder must generate/hold the minisign keypair. Until then releases
  are unsigned (SmartScreen warning documented, ADR 0006).
- **Downloader live-network untested:** resume/Range against the HF CDN
  unverified (200-fallback + hash verify cover correctness; cancel
  cannot interrupt a blocked read mid-chunk; concurrent same-id
  downloads share one `.part` — UI serializes).
- **AppImage on host smoke** ran extracted binary with the host config
  visible (models correctly resolved from AppImage resources); the
  in-container deb path is the airtight evidence.
- **glibc discipline:** any future host-built artifact silently breaks
  22.04 — build via `build-ubuntu2204.sh` or the 22.04 CI runner only.
- **Panel residuals** recorded after panel close (see Phase when updated).

## Commits (Session 24)

- `d1d6992` feat(packaging): P9a packaged paths, `--selftest`, downloader,
  bundle config · `6619a2f` feat(frontend): FirstRun repair UI + fixes ·
  `8abaf63` docs(packaging): scripts, release CI, docs/state ·
  `9aa8a0d` fix(release): tag+intent publish gate (panel R2) ·
  `4c7b0d6` fix(release): `gh --repo` in publish job.
Pushed to `main` (fast-forward; origin/main was 65 commits behind) and
branch `session24-p9`. Staged model copies/binaries are gitignored.

## Next actions

1. **Founder:** Windows checklist on draft release `v0.1.0-alpha.2`
   (download NSIS offline + web, install, first chat incl. web-variant
   model download, uninstall); approve/defer updater-client wiring;
   generate updater signing keypair into GH secrets when ready.
2. ~~Trigger a `release.yml` dry-run~~ DONE: run 48708125556 success;
   alpha.2 publish run 48715492244 success (draft release live).
3. **P10 Hardening** (fresh session, approval gate): perf/memory/error
   UX/accessibility pass, README/docs/demo, tag `v1.0.0` when gates allow.

## Signposts for the next session

- Plan: `docs/plans/0001-roadmap.md` → P9 section + Session 24 progress
  paragraph; spec `docs/specs/0001-product-spec.md`; research
  `docs/research/p9-packaging.md`; packaging doc `docs/PACKAGING.md`;
  ADR 0006.
- Read first: `state/session-state.json`, this file, `docs/activeContext.md`
- Evidence: `/var/tmp/opencode/p9/` (task-gate-workspace 323,
  desktop-test-final 31, cli-selftest-real, smoke-run3 PASS,
  build2204 logs, SHA256SUMS-bundle2204.txt, config-coverage,
  portable-smoke), `/var/tmp/opencode/p9/bundle2204/` (deb+AppImage),
  shots `/var/tmp/opencode/shots/p9-live-*.png` + `p9-fix-*.png`

## Wrap-out addendum (2026-12-12, founder 10-item list)

Phase update: **agent-complete, founder-pending items listed** (panel Q1
ruling). Shipped this cycle: complete cyan Minerva redesign + tutorial
+ session history surfacing + custom-GGUF prominence (vision-verified,
R1 bugs fixed incl. nonce replay); app-only installers decoupled from
models with manifest-only resource (fresh-lane critical fix, proven by
second-container clean-machine smoke PASS); alpha.5 draft published
(setup 11.4 MB / deb 29.9 MB / AppImage 105 MB / model tar.zst 1.74 GB /
SHA256SUMS, run 48948872774) and Wine-retested (install + manifest +
graceful selftests, stack-overflow fix `ffba1d5` verified); handbook +
tutorial + professional README + 32 s tour video; GPU Stage-0 KILL
22.900 ms (ADR 0020 addendum), 50 tps deferred to queued post-v1.0
kernel project. Alpha.2/alpha.4 drafts deleted superseded; workflow
artifacts cleaned (7-day retention now). Founder-pending, NOT claimed:
real-Windows install checklist on alpha.5, updater-client deferral
approval, GPU bite-bullet acceptance.
- **Final (alpha.7 + Hallmark rebuild):** ground-up frontend rebuild
  committed `a7a8812` (features/ architecture, hallmark tokens, tutorial,
  history intents, picker filter) + R1 fix round `4f58789` (mounted-hidden
  chat, load guards, truncate persistence, dev-gated debug bundle;
  backend `truncate_conversation` added, desktop tests 35). Panel:
  R1 APPROVE_WITH_NOTES, fresh APPROVE_WITH_NOTES, R2/Q1 APPROVED;
  Q2 final evidence lane pending at this writing. Alpha.7 draft
  published (run 48995525389; setup 11.4 MB / deb 29.9 MB / AppImage /
  model tar.zst / SHA256SUMS) and Wine-retested (install OK, manifest
  found, desktop+CLI selftests graceful exit 1 post stack-fix).
  Alpha.5/alpha.6 drafts deleted superseded; workflow artifacts 0.
  Founder-pending (not claimed): real-Windows install on alpha.7,
  updater-deferral approval, GPU bite-bullet acceptance.

**Addendum 5 (2026-12-17, Windows exe verified in Wine + Bottles —
committed+pushed):** three real bugs fixed so the Windows build loads
and works: (1) `1cbf1c3` on_navigation now allows
`http(s)://tauri.localhost` (old guard cancelled the Windows app origin
-> blank white window in real Windows and Wine/Bottles); (2) `f2c5cf3`
`disable_drag_drop_handler()` — wry's drag-drop controller called ole32
`RevokeDragDrop` on child HWNDs and crashed under Wine;
(3) `07e78b1` desktop embed/rerank resolve the pinned Qwen3 tokenizer
(`qwen3-0.6b-tokenizer` promoted optional->bundle; fixes `reranking
failed: token id 248045 is outside the vocabulary`) + CSP `connect-src
'self' ipc: http://ipc.localhost`; env-gated `INF_WEBVIEW_ARGS` debug
hook `362ddf6`. Verified: clean Wine 11.23 prefix (with
msedgewebview2.exe AppDefaults win7 per Wine bug 58921) and Bottles
flatpak soda-11.0-3 bottle — NSIS install, UI renders, 38/38 CDP UI
checks each (wizard+verify, chat stream, stop, edit/resend, regenerate,
branch, export Save dialog, grounded ask+drawer, documents, inspector,
settings search, theme, Ctrl+1-4, reload persistence), console empty;
CLI selftest (5 assets + 2 tokens), ingest, search+rerank, ask. Logs:
`/var/tmp/opencode/wine-final-ui.log`, `bottles-*`, shots `wine-final-*`,
`bottle-final-*`. Tag `v0.1.0-alpha.9` from same commit; real-Windows
native retest remains founder's final physical gate.
