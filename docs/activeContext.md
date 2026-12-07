# Active context

Updated: 2026-12-08 (Session 0)

## Current task

Phase 0 close-out: validate the bootstrap (docs, workspace skeleton, manifest,
scripts, state), run the parallel review panel, then commit.

## Recent decisions

- Seven ADRs accepted (repo strategy, engine stack, model targets, RAG, app
  shell, packaging, customization).
- Qwen3.5-0.8B Q4_K_M is the flagship; Qwen3 dense runtime is required anyway
  for the embedding/reranker models.
- Tokenizer: `tokenizers` crate + pinned `tokenizer.json`; `byte-bpe` retired.
- Packaging: offline bundle + small updater installer (deb + AppImage on Linux).
- tiny-infer audit published upstream as PR #2.

## In progress

- Session 0 gate: fmt/clippy/test, JSON, script syntax, model-manifest listing.
- Review panel (2 reviewers + 2 requirements reviewers) before the bootstrap
  commit.

## Next

1. Session 1 (P1): import tiny-infer seams; rewrite the GGUF dtype layer with
   real-file fixtures; tokenizer adapter + chat template; Qwen3-0.6B CPU parity.
2. Pin remaining manifest assets (Qwen3.5-2B hash, reranker, MTP).
3. Create the GitHub remote when the first push is approved.

## Blockers

- None.
