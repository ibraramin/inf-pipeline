# Session handoff — 2026-12-10 (Session 21 checkpoint: audit + P6a increment 1)

## Objective

Record the Session 21 north-star alignment audit (counter 10,
founder-approved recommended options), then land P6a
increment 1 of the approved Option A plan: the `inf-rag`
library foundation (MD/TXT/HTML ingestion, contextual
chunking, SQLite FTS5+vector store, retrieval primitives)
with tests and a closed parallel review panel.

## Phase

**P6a in progress — increment 1 landed (Session 21 checkpoint).**
Commits this session so far: `dd5617b` (S20 prep, prior
session), `6a9f55c` (audit/ADR 0018), this increment-1 commit
(see git log). Working tree clean after this commit.
`sessions_completed=20` (S21 in progress),
`sessions_since_alignment_audit=0`.

## Decisions made

- **Audit (ADR 0018, committed `6a9f55c`):** TTFT@2k →
  stretch (426.343 s retained); Time estimate ≈35 sessions;
  both NORTH-STAR edits founder-approved/orchestrator-applied.
  No phase retired/reprioritised. Carried flags unchanged.
- **Incr1 design:** deps exact-pinned `rusqlite =0.44.0`
  (bundled; SQLite amalgamation public-domain, crate MIT),
  `pulldown-cmark =0.13.6` (MIT), `sha2 =0.11.3`
  (MIT/Apache). HTML hand-rolled. Vectors stored as blobs
  with exact Rust cosine scan (ADR 0004 sqlite-vec deviation
  recorded: demo scale, swap only if scale demands).
  Contextual prefixes are deterministic heading paths
  (ADR LLM-generated prefixes trigger-gated on recall@5
  <0.85 per approved Option A). Chunker works in chars
  (~4 chars/token vs ADR token budgets, documented).
- **Panel fix rounds:** R1 major (heading stack indexed by
  position → level-keyed `Vec<(u8,String)>`) fixed with
  regression tests; F2–F13 (HTML literal `<`/quoted attrs,
  entity decoder bounded+resume, title dedupe, MD/HTML
  heading alignment, newline chunk boundary, FTS query
  sanitisation, f64 norms + malformed-blob skip,
  transactional `set_embedding`, trigger/tiebreak/tempdir/
  doc fixes); micro-round F14–F19 (underscore-only FTS
  terms dropped, entity search window bounded, implicit
  heading/title close, attribute-value quote state, script/
  style raw-text, deep→shallow→deep test); `<br>`-in-heading
  regression fixed (br removed from implicit-close set).
  All verified closed by reruns.

## Verification

| Claim | Command | Observed |
|---|---|---|
| inf-rag tests pass (final) | `cargo test -p inf-rag` (`/var/tmp/opencode/p6a1/rag-tests-r4.txt`, orchestrator rerun) | exit 0; **41 passed** (33 lib + 8 integration), 0 failed |
| fmt/clippy clean (package) | `cargo fmt -p inf-rag -- --check`; `cargo clippy -p inf-rag --all-targets -- -D warnings` (logs in `/var/tmp/opencode/p6a1/`) | both exit 0 |
| Workspace gate (tests+fmt+clippy) | `scripts/gates/task-gate.sh "cargo test --workspace" "cargo fmt --all -- --check" "cargo clippy --workspace --all-targets -- -D warnings"` (`/var/tmp/opencode/p6a1/task-gate.txt`) | OK 3/3, exit 0; **210 passed** in-log (169 prior + 41 rag) |
| Scope confined | `git status --short` | `crates/rag/**` + `Cargo.lock` for code; docs/state per checkpoint ritual. No engine/server/CLI/NORTH-STAR edits in incr1 |
| Panel closed, zero blockers | R1+R2+Q1+Q2 parallel; R1/Q2 reruns; fresh lanes ×3 rounds | R1 APPROVE_WITH_NOTES, R2 APPROVED, fresh APPROVE; Q1 APPROVED, Q2 APPROVED |
| Embedding/reranker assets (S20, carried) | `scripts/fetch-models.sh --only …`; `inf embed`; `/v1/rerank` | verified; 0.889857 vs 0.213960; rerank 0.98746 vs ~1e-05 (`/var/tmp/opencode/p6/`) |
| TTFT@2k (S20, carried) | `inf run` exact-2048 prompts (`/var/tmp/opencode/p6/ttft/`) | CPU16T 93.227 s; GPU 426.343 s — NOT met, now stretch (ADR 0018) |
| Screenshot gate | — | N/A: no UI change |
| session-state JSON valid | `python3 -m json.tool state/session-state.json` | Valid (checked pre-commit) |

## Risks and blockers

- Accepted residuals (panel-recorded): combining-mark-only
  FTS terms may still error in FTS5 (theoretical, no runtime
  failure constructed; underscore case fixed by test);
  duplicate ingestion allowed until CLI sha256 dedupe
  (incr2); unclosed `<script>` drops rest (conservative);
  raw HTML inside Markdown dropped; FTS delete-trigger vs FK
  cascade revisit when a delete API lands; whole-file read
  in `ingest_path` accepted at v1 corpus scale.
- PDF/DOCX extraction quality/licensing sub-decision still
  open before those formats enter any golden set (no
  MuPDF/AGPL; ADR 0004 candidates `pdf-extract`+`lopdf`,
  `docx-rs`).
- Carried: community reranker pin (re-pin if official GGUF);
  P5 limits (decode-phase cancel, SSE log-only errors,
  config unwired → P8).

## Uncommitted files

- None after this checkpoint commit (see git log). Weights
  in `models/*.gguf` remain gitignored/uncommitted.

## Next actions

1. **P6a increment 2:** wire pinned Qwen3-Embedding-0.6B —
   `inf ingest` CLI (dedupe by document sha256, embed
   `contextual_text`, manifest embedding_model/dims),
   hybrid retrieval in inf-rag (FTS5 top-50 + dense top-50,
   RRF k=60), retrieval smoke on a small fixture corpus.
2. P6a finish: rerank (pinned GGUF, CPU latency noted in
   ADR 0004) + MMR. P6b: structured citations, golden set
   (25 docs/30–60 q), `inf eval` judge-free then 4B judge.
3. Session 21 EOL: increment counters
   (`sessions_completed` 20→21), regenerate this handoff,
   commit.

## Signposts for the next session

- Plan: `docs/plans/0001-roadmap.md` → P6 (Option A plan
  paragraph) + Schedule re-estimate
- Spec/ADR: `docs/adr/0004-rag-architecture.md`,
  `docs/adr/0018-s21-alignment-audit.md`
- Last commits: `6a9f55c docs(p6): Session 21 alignment
  audit recorded (ADR 0018)`; `dd5617b feat(p6-prep): …`
  (S20); increment-1 commit on top (see git log)
- Read first: `state/session-state.json`, this file,
  `docs/activeContext.md`
- Evidence: `/var/tmp/opencode/p6a1/` (rag-tests-r4,
  task-gate 210, fmt/clippy), `/var/tmp/opencode/p6/` (S20)
