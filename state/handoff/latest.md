# Session handoff — 2026-12-10 (Session 21 checkpoint 3: P6a complete)

## Objective

Session 21: record the alignment audit (ADR 0018), then land
P6a increments 1–3 of approved Option A — ingestion/chunking/
store library, embedding wiring with hybrid RRF retrieval,
and rerank+MMR — each panel-gated and committed separately.

## Phase

**P6a COMPLETE (retrieval path landed); P6b next.**
Commits: `dd5617b` (S20 prep), `6a9f55c` (audit), `7e5b756`
(incr1), `179d760` (incr2), this incr3 commit (git log).
Tree clean after. `sessions_completed=20` (S21 in progress),
counter 0.

## Decisions made

- **Audit:** TTFT@2k → stretch, estimate ≈35 (ADR 0018).
- **Incr1 deviations:** heading-path prefixes (LLM prefixes
  trigger-gated on recall@5<0.85), blob exact-scan vs
  sqlite-vec, char budgets vs ADR tokens.
- **Incr2:** embed-all-then-atomic-insert; one embedding
  model + chunker config per DB (mismatch refused, from
  R1/R2 findings); search missing-DB/model guards.
- **Incr3:** rerank opt-in (`--rerank-model`, pool 30,
  ~1.7–1.9 s/chunk CPU single-run — BENCHMARKS labelled);
  MMR λ=0.7 (`CONFIG.md:79` provenance) with dims-mismatch/
  missing → pure-rerank fallback; printed score remains RRF,
  ordering rerank+MMR. Roadmap P6a/P6b label reconciled
  (rerank/MMR in incr3; P6b = citations/golden/eval).
- **Panels:** incr1 R1-major heading-stack fix round;
  incr2 R1-major half-embed fix + provenance round;
  incr3 evidence/test rounds. All closed zero blockers
  (final: R1 APPROVE, R2/Q1/Q2 APPROVED, fresh
  APPROVE_WITH_NOTES; incr2 fresh APPROVE outright).

## Verification

| Claim | Command | Observed |
|---|---|---|
| rag+cli tests (final) | `cargo test -p inf-rag -p inf-cli` (`/var/tmp/opencode/p6a3/tests-r2.txt`) | exit 0; **82 passed** (incr3 round), 0 failed |
| Workspace gate | `scripts/gates/task-gate.sh "cargo test --workspace" "cargo fmt --all -- --check" "cargo clippy --workspace --all-targets -- -D warnings"` (`/var/tmp/opencode/p6a3/task-gate.txt`) | OK 3/3 exit 0; **246 passed** in-log |
| Real-model smoke (all sections) | `scripts/rag-smoke.sh` orchestrator reruns (`p6a3/smoke-r3.txt`, `smoke.txt`) | PASS exit 0: NL top hit sourdough vec#1 cos0.7716; keyword `(fts #1, vec #1, cos 0.4978)`; rerank top chunk3 `rerank 0.579`, scored 7 in 12.204 s + pool-3 scored 3 in 5.516 s — single-run timings |
| Exit contract | retained `/var/tmp/opencode/p6a3/{wrong-arch,limit0,lambda-bad}.txt` | wrong-arch rerank exit 1 clean error; λ=1.5 exit 2; limit-0+rerank instant no-results exit 0 |
| Scope | `git status --short` pre-commit | incr3: rag retrieve/lib, cli main, smoke script + docs/state/changelog. No engine/server/store-schema edits |
| Panels | 4-lane panels + reruns + fresh per increment | All closed zero blockers (see Decisions) |
| Screenshot gate | — | N/A: no UI change |
| JSON validity | `python3 -m json.tool state/session-state.json` | Valid (pre-commit check) |

## Risks and blockers

- P6b weakest assumption (unchanged, now active): 0.8B
  structured-citation faithfulness/validity + self-authored
  golden-set recall inflation. Mitigation: mechanical quote
  validation; trigger recall@5<0.85 → retrieval tuning
  before generator work (ADR 0004 guardrail).
- FTS AND-semantics: stopword-heavy NL queries often yield
  zero FTS hits (dense carries) — revisit in P6b eval tuning
  if recall suffers (paraphrases/RAG-Fusion per ADR 0004#4
  are P6b/retrieval-tuning candidates, not yet built).
- Rerank CPU latency ~1.7–1.9 s/chunk single-run (pool 30
  ≈ 1 min/query) — opt-in only; P7 UI must not enable by
  default without budget discussion.
- PDF/DOCX sub-decision open before golden set uses them.
- Carried residuals: combining-mark FTS terms (theoretical),
  outlier-first dims derivation (conservative fallback,
  untested edge), concurrent ingest unsupported (documented),
  community reranker pin, TTFT deferred, P5 limits → P8.

## Uncommitted files

- None after this checkpoint commit (git log). Weights
  gitignored.

## Next actions

1. **P6b increment 1:** structured citations — answer path
   (CLI `inf ask` or rag `answer` module using engine
   generation): generator selects chunk ids, system assembles
   verbatim quotes, mechanical validation (quote ∈ chunk
   text, normalised whitespace), abstention when no chunk
   passes support threshold; unit tests with fake generator
   + real-model smoke on fixture corpus.
2. **P6b increment 2:** golden set (25 docs licence-clean —
   decide PDF/DOCX inclusion first; 30–60 questions:
   ~60% answerable/~20% multi-hop/~20% unanswerable per ADR
   0004, gold chunk labels) + `inf eval` judge-free metrics
   (recall@5, MRR, citation validity, abstention) with
   report under `eval/reports/`; 4B-judge faithfulness
   dev-time if a judge model gets pinned.
3. Session 21 EOL at P6b increment 1 or 2 checkpoint:
   counters (20→21), regenerate handoff, commit.

## Signposts for the next session

- Plan: `docs/plans/0001-roadmap.md` → P6 (Option A
  paragraph as reconciled) + gate line
- Spec/ADRs: `docs/adr/0004-rag-architecture.md`,
  `docs/adr/0018-s21-alignment-audit.md`
- Last commits: `179d760 feat(rag): P6a increment 2 …`,
  `7e5b756 feat(rag): P6a increment 1 …`, `6a9f55c` audit,
  `dd5617b` S20 prep; incr3 on top (git log)
- Read first: `state/session-state.json`, this file,
  `docs/activeContext.md`
- Evidence: `/var/tmp/opencode/p6a3/` (tests-r2 82,
  smoke-r3, wrong-arch, task-gate 246), `p6a2/`, `p6a1/`, `p6/`
