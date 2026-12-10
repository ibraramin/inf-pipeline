# Session handoff — 2026-12-10 (Session 20, P6 prep + TTFT@2k + schedule)

## Objective

P6 preparation per the Session 19 handoff: fetch
Qwen3-Embedding-0.6B, pin/fetch a reranker GGUF (rerank ran on
chat weights until now), re-estimate the P6–P10 schedule,
measure TTFT@2k if a slot allowed, then present the P6 plan
at its approval gate **before** implementing anything.

## Phase

**P6 prep done; P6 NOT started (gate presented).** Working
tree: `/home/shafin/Opencode/Inf-Pipeline-Fixed`, HEAD
`15ae272` + uncommitted prep diff (below). Alignment counter
was 9 at session start — **audit not due** (rule is ≥10;
handoff "due next session" verified) — now 10, so the full
audit is due Session 21 start. CPU evidence only for product
claims; no ≥100 tok/s GPU claim (ADR 0017).

## Decisions made

- **Embedding asset**: fetched via the pinned manifest path
  (`--only qwen3-embedding-0.6b`, official Qwen GGUF); sanity
  reran on the real embedding model (below), superseding the
  chat-baseline placeholder.
- **Reranker source**: no official
  `Qwen/Qwen3-Reranker-0.6B-GGUF` exists (HF API masked 401,
  checked 2026-12-10). Pinned instead the community quant
  `mradermacher/Qwen3-Reranker-0.6B-GGUF` Q8_0 (Apache-2.0
  quant of `Qwen/Qwen3-Reranker-0.6B`, base-model card
  matches, size 639,150,752 B ≈ official embedding Q8_0
  639,150,592 B). Staged in `/var/tmp` and validated
  **in-engine before pinning** (server `/v1/rerank` on the
  staged file); only then moved pending→bundle in the
  manifest + THIRD-PARTY row. Re-pin if an official GGUF
  appears.
- **TTFT instrumentation**: `inf run` printed no prefill/TTFT
  timing (timer started after prefill), so a timer from
  prefill start → first sampled token was added and the
  stats line gained `prefill`/`ttft` fields (parsers verified
  format-safe: modes-check regex + bench tee).
- **Schedule**: P6–P10 re-estimated at 13–17 sessions from
  actuals (roadmap subsection); NORTH-STAR:67 stale wording
  flagged for the founder, file not edited.
- **Panel/commit deferred**: this session ends at the P6
  approval gate by instruction; the parallel review panel
  (≥2 `@reviewer` + ≥2 `@requirements-reviewer`) and the EOL
  commit run on the founder's go-ahead next turn — the
  lighter-panel reason is recorded here per AGENTS.md.
  Direct verification (task gate + smokes below) was run
  instead of silent completion.
- **Panel round-1 fixes (post-Q2):** task gate re-run
  unpiped (the first gate's `| tail -5` masked the test
  step — Q2/R2); retained evidence logs created
  (`sha256-models.txt`, `ttft/calibration.txt`,
  `rerank-request.json`/`rerank-real-r2.json`); roadmap now
  records the approved Option A plan + weakest assumption
  in-repo (Q2); manifest date/path nitpicks (R2); TTFT
  definition + midpoint-counting clarifiers (R1). Residual
  nitpick accepted: `--max-tokens 0` prints ttft=prefill
  (R1, not requirement-tied).
- **Panel CLOSED (Session 20):** R1 APPROVE_WITH_NOTES,
  R2 APPROVED, fresh APPROVE_WITH_NOTES; Q1/Q2 APPROVED
  (Q2 after two reruns). Zero unresolved blockers. Fresh-lane
  residuals fixed as docs-only precision (above).
  Founder Option A approval recorded consistently across
  roadmap/handoff/activeContext/session-state.

## Verification

| Claim | Command | Observed |
|---|---|---|
| Embedding GGUF fetched + SHA-verified | `scripts/fetch-models.sh --only qwen3-embedding-0.6b` (`/var/tmp/opencode/p6/fetch-embedding.txt`) | `verified 1 asset(s)`; 639,150,592 B, sha `06507c7b…` (script-enforced) |
| Real embedding sanity passes (modes-check criteria) | `inf embed --model models/Qwen3-Embedding-0.6B-Q8_0.gguf --tokenizer models/Qwen3-0.6B-tokenizer.json --text QUERY --instruction … --compare PARAPHRASE --compare UNRELATED` (`embed-real.txt`) + JSON-norm run (`embed-real.json`) | paraphrase **0.889857** > unrelated **0.213960** + 0.05 floor (margin 0.676); dims 1024, L2 1.0 |
| Reranker candidate SHA/size match HF LFS pin | `curl` staging download + `sha256sum -c`; retained `sha256sum`+`stat`+fetch-verify log (`/var/tmp/opencode/p6/sha256-models.txt`, panel-fix round) | `OK`, 639,150,752 B = `c525a744…`; both assets `ok`/`verified 1` via fetch-models |
| Reranker semantics real in-engine (staged file) | `inf-server` (staged reranker) + `POST /v1/rerank`, 1 relevant + 2 irrelevant docs (`rerank-real.json`); panel-fix rerun with retained request (`rerank-request.json` → `rerank-real-r2.json`) | relevant **0.98746** vs 6.4e-06 / 1.5e-05; rerun byte-identical scores (deterministic) |
| Manifest pin valid; assets verified | `scripts/fetch-models.sh --only qwen3-reranker-0.6b` + `--only qwen3-embedding-0.6b` (retained in `sha256-models.txt` — existing-file verify path; original downloads: fetch-embedding.txt download log + reranker staging curl SHA-matched); `cargo test -p inf-cli --test manifest_contract` | `ok`/`verified 1` both; contract 2 passed |
| TTFT@2k measured, CPU (exact 2048-token prompt) | `inf run` Qwen3.5-0.8B Q4_K_M, `INF_THREADS=16`, max-tokens 4 (`ttft/cpu-2k.err`) | prompt 2048 tokens; prefill 93.220 s, **TTFT 93.227 s** (single run) |
| TTFT@2k measured, GPU (exact 2048-token prompt) | `inf run --backend wgpu` same prompt (`ttft/gpu-2k.err`); probe `@512` (`gpu-512.err`) | prefill 426.322 s, **TTFT 426.343 s** (single run); @512 TTFT 95.693 s — north-star GPU <1 s **NOT met** |
| CLI timing change regression-free | `scripts/modes-check.sh --skip-build` (Qwen3 baseline, `modes-qwen3/`) | PASS: generation 200 tok, embedding paraphrase 0.8902 > 0.7973 (chat baseline unchanged), dims/L2 pass; new stats line parses |
| Task gate (workspace tests + fmt + clippy) | `scripts/gates/task-gate.sh "cargo test --workspace" "cargo fmt --all -- --check" "cargo clippy --workspace --all-targets -- -D warnings"` (`task-gate.txt`, unpiped rerun in panel-fix round after Q2 flagged the first run's `| tail -5` masking) | OK 3/3, gate-exit 0; **169 passed in the gate log itself** (sum of `test result` lines); matches separate `workspace-tests.txt` |
| Change scope is prep-sized, no engine/server edits | `git status --short` | Modified: `CHANGELOG.md`, `THIRD-PARTY.md`, `crates/cli/src/main.rs`, `docs/BENCHMARKS.md`, `docs/plans/0001-roadmap.md`, `docs/activeContext.md`, `models/manifest.json`, `state/session-state.json`, this handoff. Weights fetched but gitignored (not shown) |
| session-state JSON valid, counters advanced | `python3 -m json.tool state/session-state.json` | Valid; `sessions_completed=20`, `sessions_since_alignment_audit=10` (audit due S21), append-only grew (decisions 89, open_risks 49, next_actions 40, artifacts 98) |
| Screenshot gate | — | N/A stated: no UI change this session |
| Parallel review panel | Round 1 (R1+R2+Q1+Q2 parallel), Q2 rerun ×2, fresh confirmation `@reviewer` | **CLOSED**: R1 APPROVE_WITH_NOTES, R2 APPROVED, fresh APPROVE_WITH_NOTES; Q1 APPROVED, Q2 APPROVED after reruns (findings 1–4 closed, status-wording fixed). Zero unresolved blockers; ≥1 APPROVE per family. Residual notes fixed post-fresh-lane as docs-only precision (roadmap header pointer, BENCHMARKS assets list, CHANGELOG attribution, TTFT `provenance.txt`, fetchable wording); accepted nitpick: `--max-tokens 0` ttft fallback (R1) |

## Risks and blockers

- **Founder gate decided**: Option A approved ("Proceed
  with option A"); P6a starts after panel-close/commit and
  the Session 21 alignment audit (sequence, not a gate).
- TTFT@2k <1 s (GPU) NOT met by ~426× (single runs); needs
  prefill restructuring — owner: founder reprioritisation
  decision, not P6 scope by default.
- Reranker is a community quant — trust mitigated by SHA pin
  + pre-pin in-engine validation; re-pin if official GGUF
  appears — owner: P6/P9 packaging.
- Schedule: P6–P10 ≈13–17 sessions vs NORTH-STAR:67's
  exhausted ≈18 total — founder-owned wording, audit item
  Session 21.
- Carried P5 limits unchanged: cancellation decode-phase
  only; mid-stream SSE errors log-only; config-file loading
  unwired (P8).

## Uncommitted files

- Modified: `CHANGELOG.md`, `THIRD-PARTY.md`,
  `crates/cli/src/main.rs` (prefill/ttft timing),
  `docs/BENCHMARKS.md`, `docs/plans/0001-roadmap.md`,
  `docs/activeContext.md`, `models/manifest.json`,
  `state/session-state.json`, `state/handoff/latest.md`.
- Fetched weights (gitignored, not committed):
  `models/Qwen3-Embedding-0.6B-Q8_0.gguf`,
  `models/Qwen3-Reranker-0.6B-Q8_0.gguf`.
- No `crates/engine`/`crates/server`/NORTH-STAR edits.

## Next actions

1. **Done — founder gate decision**: Option A approved
   ("Proceed with option A"), including the P6a/P6b split
   and the community reranker pin.
2. Panel-close (rerun verdicts) + commit Session 20; then
   Session 21 alignment audit (counter 10) **before** P6a
   execution.
3. P6a: ingest MD/TXT/HTML first (pure-Rust,
   no-copyleft-safe), structure-aware chunking, SQLite
   FTS5+vector store, hybrid RRF retrieval with the pinned
   embedding+reranker; PDF/DOCX parsers as a distinct
   sub-decision (licensing constraint).

## Signposts for the next session

- Plan: `docs/plans/0001-roadmap.md` → P6 prep note +
  Schedule re-estimate (Session 20)
- Spec: `docs/specs/0001-product-spec.md`; RAG design in
  ADR 0004 (`docs/adr/0004-*.md`)
- Last commit: `15ae272 feat(server): OpenAI-compatible
  inf-server API + bridge contract spike (P5)`
- Read first: `state/session-state.json`, this file,
  `docs/activeContext.md`
- Evidence: `/var/tmp/opencode/p6/` (fetch-embedding.txt,
  embed-real.*, rerank-real.json, ttft/, modes-qwen3/,
  task-gate.txt, workspace-tests.txt)
