# Active context

Updated: 2026-12-12 (Session 24 wrap-out: agent-complete, founder-pending)

## Current task

**Wrap-out shipped (Session 24):** Minerva Hallmark ground-up rebuild
+ tutorial, app-only installers (alpha.7 draft published + Wine-retested),
handbook/tutorial/README/video. GPU 50 tps missed (Stage-0 KILL 22.9 ms) and
queued post-v1.0.

## Recent decisions

- Models decoupled: installers ship manifest only; weights download
  in-app on first launch or via separate model-bundle asset.
- CPU-first perf story (29.2 tok/s); GPU = stretch, kernel project queued.
- Product renamed Minerva; identifiers/binaries keep inf-* names.
- Frontend rebuilt ground-up (features/ architecture); backend
  `truncate_conversation` added for edit/regenerate persistence.

## Next

1. Founder: real-Windows install test on alpha.7 draft; approve updater
   deferral; accept GPU bite-bullet (queued project).
2. P10 Hardening (approval gate, fresh session).

## Blockers

- None agent-blocking. Evidence: /var/tmp/opencode/p9/ (smoke
  manifestfix2 PASS, workspace 324, desktop 35, coverage 28/13),
  vulkan-spike stage0 log, shots rebuild-*.png, alpha.7 draft release.
