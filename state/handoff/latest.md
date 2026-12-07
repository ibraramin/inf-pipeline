# Session handoff — 2026-12-08

## Objective

Stand up Phase 0 of Inf-Pipeline: research, cited specification and roadmap,
seven ADRs, workspace scaffold, pinned model assets with a verified downloader,
CI stub, state skeleton — and publish the tiny-infer defect audit upstream.

## Phase

**P0 — research, specification, scaffold. Complete.**
Session S0. Next session: **S1 (P1 — engine foundations + Qwen3 dense)**.

## Decisions made

- New monorepo; engine derived from tiny-infer under MIT with attribution (ADR 0001).
- Rust engine; CPU `std::arch` SIMD; single wgpu `=31.0.1` GPU backend; CUDA only
  as the written fallback (ADR 0002).
- Qwen3.5-0.8B Q4_K_M flagship; Qwen3 dense runtime for
  Qwen3-Embedding-0.6B / Qwen3-Reranker-0.6B; pinned `tokenizer.json`;
  text-only v1.0 (ADR 0003).
- RAG: contextual prefixes, hybrid FTS5/dense with RRF, rerank, quote-validated
  citations, local eval; HyDE not a default (ADR 0004).
- Tauri 2 shell with the engine in-process; rusqlite owned by the core; optional
  OpenAI-compatible server (ADR 0005).
- Packaging: offline bundle is the showcased download; small web installer is the
  updater target; deb + AppImage; Ubuntu 22.04 build floor (ADR 0006; founder
  approved the dual-artifact refinement in the Session 0 plan).
- Customization is config-first: `config.toml` + schema, 1:1 UI bindings,
  recipes, theme packs, portable mode (ADR 0007).
- Parity oracle pinned: llama.cpp `5c28615b8266246ce5859320fad5ca622682e4aa`;
  Qwen3.5-0.8B BF16 oracle pinned in the manifest.
- tiny-infer audit published as PR #2 and archived locally.

## Verification

| Claim | Command | Observed |
|---|---|---|
| Phase 0 docs set exists (7 ADRs, spec, roadmap, research, config, benchmarks, audit) | `ls docs docs/adr docs/specs docs/plans docs/audit` | 20 markdown files, all present |
| Formatting | `cargo fmt --all -- --check` | exit 0 |
| Lints | `cargo clippy --workspace --all-targets -- -D warnings` | exit 0, no warnings |
| Tests | `cargo test --workspace` | `2 passed; 0 failed` (`manifest_contract`) |
| JSON artifacts | `python3 -c "import json; [json.load(open(p)) for p in ['models/manifest.json','state/session-state.json']]"` | `json ok` |
| Script syntax | `bash -n scripts/fetch-models.sh && bash -n scripts/gates/task-gate.sh` | exit 0 |
| Manifest listing | `scripts/fetch-models.sh --list` | 6 assets: 3 bundled + BF16 oracle + dev baseline pinned; Qwen3.5-2B explicitly unpinned |
| Task gate wrapper | `scripts/gates/task-gate.sh "cargo test --workspace"` | `task gate: OK (1 command(s))` |
| Config example parses | `python3` + `tomllib` on the `docs/CONFIG.md` fenced block | parses; `models.overrides` key is `qwen3.5-0.8b-chat` |
| Internal links | Python markdown link check over the repo | 0 missing |
| Forbidden strings | `grep -RInE "git push --force|...|reboot"` | none |
| tiny-infer PR | `gh pr view 2 --repo ibraramin/tiny-infer --json state,url` | `OPEN`, <https://github.com/ibraramin/tiny-infer/pull/2> |
| Review panel | 4 lanes, then re-checks | R1b APPROVED, R2b APPROVED, Q4 APPROVED; no open blocking findings |
| Bootstrap commit | `git log --oneline -1` | `5f854f0 chore: bootstrap Inf-Pipeline phase 0 (research, roadmap, scaffold)` |

## Risks and blockers

- **GDN correctness** (fp32 gates/state, conv tap order, chunk vs recurrent
  equivalence) — mitigated by llama.cpp parity and an equivalence test; fallback
  to recurrent-only prefill if needed.
- **wgpu performance / GDN shaders unproven on the 4 GB 3050M** — Phase 4 gate
  decides; fallback is CUDA via `cudarc`; if hybrid GPU remains infeasible, stop
  and renegotiate scope (no silent CPU-only flagship).
- **Unpinned assets by design:** Qwen3.5-2B SHA-256 (Phase 3), reranker and MTP
  sources (Phase 3/6). The fetch script refuses unpinned `--only` requests.
- **North star approved** by the founder on 2026-12-08; changes now require the
  founder (agents may propose, never rewrite).

## Uncommitted files

None. (This handoff file is added in a follow-up commit.)

## Next actions

1. **S1 (P1):** import tiny-infer seams with attribution; rewrite the GGUF dtype
   layer against the current `ggml_type` table with real-file fixtures; add the
   tokenizer adapter (`tokenizer.json` + Qwen pre-tokenizer + ChatML template);
   bring up Qwen3-0.6B Q8_0 CPU parity (`cosine ≥ 0.999`, top-1 ≥ 4/5).
2. Extend the parity harness with backend/quant provenance before the P1 gate.
3. Pin the remaining asset hashes before any download is offered in the app.
4. Repository published: <https://github.com/ibraramin/inf-pipeline> (public, branch `main`).

## Signposts for the next session

- Plan: `docs/plans/0001-roadmap.md` → **P1 — Engine foundations + Qwen3 dense**
- Spec: `docs/specs/0001-product-spec.md` → §3.1, §4
- Architecture: `docs/ARCHITECTURE.md` → Engine pipeline, Backends
- Config: `docs/CONFIG.md` → schema v0
- Commits: `5f854f0` bootstrap · `88b7ec5` handoff · `ff81d0d` north-star sign-off · `137b72a` publication.
- Remote: <https://github.com/ibraramin/inf-pipeline> (public, `main`).
- Read first: `state/session-state.json`, this file, `docs/activeContext.md`.
