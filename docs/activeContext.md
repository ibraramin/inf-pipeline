# Active context

Updated: 2026-12-11 (Session 24: P9 Packaging — Linux gate passed)

## Current task

**P9 Linux packaging implemented in Session 24.** Packaged `Paths`
resolution (no more dev-checkout default; writable primary + bundled
fallback), `inf --selftest` + desktop `--selftest`, FirstRun
verify/repair/download (resumable, SHA-verified, explicit-only), staged
bundle resources, and .deb/AppImage built inside ubuntu:22.04 with the
clean-container smoke gate PASS (`scripts/smoke.sh` run 3 exit 0).
Founder live-session UI feedback fixed + vision-verified. Windows NSIS
is CI-authored only — founder-laptop checklist pending-founder.

## Recent decisions

- Option A: offline installers primary; web variant downloads models
  in-app on first run (same downloader as repair). Bundle = manifest set
  incl. reranker (1.82 GB).
- Artifacts must be built on ubuntu-22.04 (host glibc 2.39 breaks 22.04;
  packaged ceiling GLIBC_2.34). `scripts/build-ubuntu2204.sh` locally,
  `release.yml` matrix in CI.
- Updater client deferred post-v1.0; signing hooks secret-gated only.

## In progress

- Parallel review panel, then P9 commits (3 splits) + EOL.

## Next

1. Founder: Windows laptop checklist after first CI NSIS; release.yml
   dry-run once P9 is on `main`.
2. P10 Hardening (approval gate, fresh session).

## Blockers

- None blocking. Windows verification pending-founder (not claimed).
- Evidence: `/var/tmp/opencode/p9/` (smoke-run3 PASS, 323 workspace,
  31 desktop, coverage 52/52, portable PASS), bundle2204 artifacts +
  SHA256SUMS, shots/p9-live-*.png + p9-fix-*.png.
