# Active context

Updated: 2026-12-13 (Session 24 cont.: Broom rebuild + layout/removal rounds committed & pushed)

## Current task

**Broom ground-up UI rebuild committed (Session 24 cont., 2026-12-13):**
founder picked the Broom bake-off variant over Hallmark; old UI deleted
from tree (branch `archive/ui-pre-broom-2026-12-12` + `/var/tmp` backup),
UI rebuilt from scratch (23 agents), then a founder 7-item fix round +
5-tester bug hunt + 3 panel rounds (all lanes APPROVED/APPROVE_WITH_NOTES).
Wrap-out below (alpha.7, handbook, GPU spike) stands as shipped.

## Recent decisions

- Models decoupled: installers ship manifest only; weights download
  in-app on first launch or via separate model-bundle asset.
- CPU-first perf story (29.2 tok/s); GPU = stretch, kernel project queued.
- Product renamed Minerva; identifiers/binaries keep inf-* names.
- Frontend rebuilt ground-up (features/ architecture); backend
  `truncate_conversation` added for edit/regenerate persistence.
- Founder pivot (2026-12-12): Broom design supersedes Hallmark; UI rebuilt
  from absolute scratch against `design-bakeoff/broom` (sibling tree),
  contracts (bridge/types/mock, 52-key settings format) preserved.
  `tauri-plugin-fs` 2.7.1 added for chat/settings export save dialogs,
  capability scoped to Desktop/Documents/Downloads only (clipboard
  fallback out-of-scope). Full-bleed shell (no floating card), self-hosted
  IBM Plex fonts, `ui.accent` no longer repaints primaries (sliders only).

## Next

1. Founder: real-Windows install test on alpha.7 draft; approve updater
   deferral; accept GPU bite-bullet (queued project).
2. P10 Hardening (approval gate, fresh session).

## Blockers

- None agent-blocking. Evidence: /var/tmp/opencode/p9/ (smoke
  manifestfix2 PASS, workspace 324, desktop 35, coverage 28/13),
  vulkan-spike stage0 log, shots rebuild-*.png, alpha.7 draft release.
