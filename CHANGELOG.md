# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
phase-based milestones (see `docs/plans/0001-roadmap.md`).

## [Unreleased]

### Added

- Phase 0 research digest with cited findings: model landscape, Qwen3.5 hybrid
  attention internals, llama.cpp support, tokenizer requirements, wgpu state,
  Tauri packaging constraints, and 2026 RAG practice (`docs/RESEARCH.md`).
- North-star draft, architecture document, product spec, roadmap with runnable
  per-phase gates, config schema v0, and benchmark methodology.
- Seven architecture decision records (repo strategy, engine stack, model
  targets, RAG, app shell, packaging, customization).
- Cargo workspace skeleton (`inf-engine`, `inf-rag`, `inf-server`, `inf-cli`)
  and a CI workflow stub.
- Pinned model manifest and `scripts/fetch-models.sh` with SHA-256 verification.
- Session state skeleton (`state/session-state.json`, handoff template) and
  rolling context (`docs/activeContext.md`).
- Audit of tiny-infer v0.1.0 with 12 findings, published upstream as PR #2 and
  archived at `docs/audit/tiny-infer-2026-12-08.md`.

### Verified

- Phase 0 gate passed: `cargo fmt --check`, `cargo clippy -D warnings`,
  `cargo test --workspace` (2 manifest contract tests), JSON validation, script
  syntax, manifest listing, config-example TOML parse, internal link check;
  4-lane review panel with all blocking findings resolved; bootstrap commit
  `5f854f0`.

### Changed

- Engine strategy: reuse tiny-infer's parser/server/parity seams under MIT, but
  replace the tokenizer adapter (`byte-bpe` cannot represent Qwen vocabularies)
  and the dequantize-to-f32 weight path.
- Packaging strategy: offline bundle plus a small updater target, so automatic
  updates do not re-download model weights.

## [0.0.0] - 2026-12-08

- Repository created. No runnable components yet.
