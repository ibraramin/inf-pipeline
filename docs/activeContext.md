# Active context

Updated: 2026-12-11 (Session 23: P8 Customization implemented + panel CLOSED)

## Current task

**P8 implemented in Session 23.** `inf-config` crate + `inf config` CLI +
published `docs/config.schema.json`; desktop bound to config.toml as single
source of truth (hot reload, effective sampling/retrieval/persona/model
selection, per-conversation overrides); custom GGUF import + registry;
personas, theme pack `midnight-amber`, recipe `citation-research`,
keybindings, dev mode, portable mode shipped. Tiered honestly: 27/52 keys
effective, 14 stored, 10 not-yet-effective (badged), 1 headless. Research
note `docs/research/p8-customization.md`. P7 committed first (`9f43d96`).

## Recent decisions

- CONFIG.md v0 defaults canonical; coverage test tiers keys instead of
  fake-binding ineffective ones (ADR 0007 §2 documented-reason path).
- Panel round-1 blockers fixed: snippet-free redacted TOML diagnostics,
  export→import token preservation, ask consumes effective config,
  atomic config writes, import locking/re-hash.

## In progress

- Nothing. Panel CLOSED (R1/R2 APPROVE_WITH_NOTES reruns, Q1/Q2 APPROVED
  reruns, fresh APPROVE_WITH_NOTES; zero blockers). Committing P8.

## Next

1. P9 Packaging (approval gate): installers, packaged data-dir, native
   screenshots, clean-VM smoke.
2. Tiered-key debt only via own gates (repetition penalty, token chunk
   knobs, desktop MMR, thinking channel).

## Blockers

- None blocking.
- Evidence: `/var/tmp/opencode/p8/` (321 root tests, desktop 21, coverage
  52/52, portable PASS, token-preservation + GGUF smokes), shots/p8-*.png (14),
  p8-shots.py.
