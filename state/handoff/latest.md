# Session handoff — 2026-12-11 (Session 24: P9 Packaging, Linux gate passed)

## Objective

Start P9 Packaging from the founder-approved Option A plan: packaged
data-dir resolution replacing the dev-checkout default, `--selftest` on
both binaries, first-run model verification/repair/download, Linux
.deb/AppImage built on the ubuntu-22.04 glibc floor, clean-container
smoke gate, Windows NSIS (offline + web) via release CI, checksums and
signing hooks — with the research-first and screenshot gates honored.

## Phase

**P9 LINUX GATE PASSED (Session 24)** — `scripts/smoke.sh` run 3 exit 0
in a clean `ubuntu:22.04` container. Windows artifacts are CI-authored
only: NSIS offline+web build in `.github/workflows/release.yml`
(windows-latest) but have **not** been built or install-verified anywhere
yet — the founder-laptop checklist is pending-founder and is **not**
claimed. The release workflow itself has not been executed on GitHub.
In-app updater client is deferred post-v1.0 (secret-gated signing hooks
only). `sessions_completed=24`, alignment counter 3 (audit due after 7
more sessions).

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

Pending panel close; planned splits: (1) CLI `--selftest` + desktop
packaged paths/selftest/downloader/bundle config/icons,
(2) frontend FirstRun repair UI + defect-fix CSS/components,
(3) packaging scripts + release CI + docs/state.
Staged model copies and Tauri binaries are gitignored build artifacts.

## Next actions

1. **Founder:** run the Windows checklist when the first CI NSIS exists
   (install offline + web fresh-profile, first chat, uninstall);
   generate updater signing keypair into GH secrets when ready.
2. Trigger a `release.yml` dry-run (workflow_dispatch, publish=false)
   to prove the matrix end-to-end once P9 commits land on `main`.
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
