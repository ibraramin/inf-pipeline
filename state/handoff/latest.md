# Session handoff — 2026-12-10 (Session 21 checkpoint 2: P6a increments 1–2)

## Objective

Session 21 alignment audit (recorded, ADR 0018), then P6a
increments 1–2 of approved Option A: (1) `inf-rag` ingestion/
chunking/SQLite-store library; (2) embedding wiring —
`inf ingest` (pinned Qwen3-Embedding-0.6B, sha256 dedupe,
atomic embed-then-insert) and `inf search` (hybrid
FTS5+dense RRF k=60) with a real-model smoke script.

## Phase

**P6a in progress — increments 1–2 landed (Session 21).**
Commits: `dd5617b` (S20 prep), `6a9f55c` (audit), `7e5b756`
(incr1), this incr2 commit (see git log). Tree clean after.
`sessions_completed=20` (S21 in progress), counter 0.

## Decisions made

- **Audit (ADR 0018):** TTFT@2k → stretch (426.343 s
  retained), estimate ≈35; counter reset. Carried flags
  unchanged (mean-cosine row, Phase-0 wording, CUDA clause).
- **Incr1:** deps `rusqlite =0.44.0` bundled, `pulldown-cmark
  =0.13.6`, `sha2 =0.11.3`; recorded deviations (heading
  prefixes trigger-gated on recall@5<0.85; blob+exact scan
  vs sqlite-vec; char budgets). Panel major (heading stack)
  + parser/FTS fix rounds closed.
- **Incr2:** embed-all-then-atomic-insert (R1 major fix:
  insert_document_with_embeddings incl. chunker manifest
  in-tx; COMMIT-failure rollback via commit_tx);
  one-model/one-chunker-per-DB compatibility gate
  (provenance: R1 chunker-policy note + R2 model-blind
  dedupe trap — Q1 accepted); search guards (missing DB,
  model mismatch — R2); format_hit with breadcrumb dedupe
  + printed ranks (Q2 verifiability gap). Panel: round1
  R1/Q1/Q2 CHANGES_REQUESTED + R2 notes → fix F1–F7 →
  micro M1–M4 → reruns all APPROVE-family, fresh APPROVE;
  zero blockers.

## Verification

| Claim | Command | Observed |
|---|---|---|
| rag+cli tests (final) | `cargo test -p inf-rag -p inf-cli` (`/var/tmp/opencode/p6a2/tests-r3.txt`) | exit 0; **65 passed** (51 rag + 14 cli), 0 failed |
| Workspace gate | `scripts/gates/task-gate.sh "cargo test --workspace" "cargo fmt --all -- --check" "cargo clippy --workspace --all-targets -- -D warnings"` (`/var/tmp/opencode/p6a2/task-gate.txt`) | OK 3/3 exit 0; **229 passed** in-log |
| fmt/clippy (pkgs) | retained `/var/tmp/opencode/p6a2/{fmt-check,clippy}.txt` | both exit 0 |
| Real-model smoke incl. fusion | `scripts/rag-smoke.sh` orchestrator rerun (`smoke-r4.txt`) | PASS exit 0; NL query top hit sourdough (vec #1, cos 0.7716); keyword query top hit chunk3 `(fts #1, vec #1, cos 0.4978)` score 0.032787 |
| Exit contract | retained `/var/tmp/opencode/p6a2/exit-codes-r2.txt` + `exit-codes.txt` | no-args=2; pdf=1; missing-db=1; chunker-mismatch=1; wrong-stem-search=1; search-france=0 correct hit |
| Scope | `git status --short` pre-commit | incr2: `crates/rag/**`, `crates/cli/**`, `scripts/rag-smoke.sh`, `Cargo.lock`, CHANGELOG/docs/state. No engine/server edits |
| Panels incr1+incr2 | 4-lane panels + reruns + fresh lanes (see session-state decisions) | incr1: R1/fresh APPROVE(_WITH_NOTES), R2/Q1/Q2 APPROVED. incr2: same pattern, fresh APPROVE outright. Zero unresolved blockers both |
| Screenshot gate | — | N/A: no UI change |
| JSON validity | `python3 -m json.tool state/session-state.json` | Valid (pre-commit check) |

## Risks and blockers

- Resolved in incr2: half-embedded-doc trap (atomic
  embed-first insert); duplicate ingestion (sha dedupe);
  model-blind dedupe (one-config gate + search guard).
- Open residuals (accepted, recorded): combining-mark-only
  FTS terms theoretical; concurrent ingest unsupported
  (documented in CLI); renamed GGUF refuses search by design
  (stem mismatch message tells why); FTS AND-semantics with
  stopword-heavy NL queries often yields zero FTS hits
  (dense carries — golden-set recall tuning in P6b may
  revisit query handling per ADR guardrail).
- PDF/DOCX sub-decision open (licence-safe extractors; ADR
  0004 candidates `pdf-extract`+`lopdf`, `docx-rs`).
- Carried: reranker community pin; TTFT deferred (ADR
  0018); P5 limits (P8 config wiring).

## Uncommitted files

- None after this checkpoint commit (git log). Fetched
  weights in `models/*.gguf` gitignored.

## Next actions

1. **P6a increment 3:** rerank stage in inf-rag retrieval
   (pinned Qwen3-Reranker-0.6B via engine `rerank_with_ids`
   over hybrid top-30→top 6–8 per ADR 0004, CPU latency
   measured) + MMR (λ tunable, default from ADR/research);
   CLI `inf search --rerank` path; smoke extended to assert
   reranked top hit + latency print. Panel + commit.
2. P6b: structured citations (chunk-id selection + mechanical
   quote validation), golden set (25 docs/30–60 q +
   unanswerable), `inf eval` judge-free recall@5/MRR/
   citation/abstention, 4B judge faithfulness dev-time;
   PDF/DOCX sub-decision before golden docs in those formats.
3. Session 21 EOL at P6a completion (or earlier checkpoint):
   `sessions_completed` 20→21, regenerate handoff, commit.

## Signposts for the next session

- Plan: `docs/plans/0001-roadmap.md` → P6 Option A paragraph
  + Schedule re-estimate
- Spec/ADRs: `docs/adr/0004-rag-architecture.md`,
  `docs/adr/0018-s21-alignment-audit.md`
- Last commits: `7e5b756 feat(rag): P6a increment 1 …`,
  `6a9f55c docs(p6): Session 21 alignment audit …`,
  `dd5617b feat(p6-prep): … (S20)`; incr2 on top (git log)
- Read first: `state/session-state.json`, this file,
  `docs/activeContext.md`
- Evidence: `/var/tmp/opencode/p6a2/` (tests-r3, smoke-r4,
  exit-codes-r2, task-gate 229), `p6a1/`, `p6/`
