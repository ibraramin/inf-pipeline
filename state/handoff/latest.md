# Session handoff — 2026-12-10 (Session 21 checkpoint 4: P6b increment 1)

## Objective

Land P6b increment 1 of Option A: structured citation-grounded
answering in `inf-rag` (prompt builder, tolerant parser,
mechanical quote validation, sentence filtering, typed
abstention) plus `inf ask` CLI over the P6a retrieval path,
with honest real-model smoke outcomes recorded.

## Phase

**P6b in progress — increment 1 landed (Session 21).**
Commits: `dd5617b` (S20), `6a9f55c` (audit), `7e5b756`
(P6a1), `179d760` (P6a2), `6ca019e` (P6a3), this incr1
commit (git log). Tree clean after. `sessions_completed=20`
(S21 in progress), counter 0.

## Decisions made

- **Validation contract:** quote valid iff whitespace-normalised
  verbatim substring of cited chunk AND (≥2 tokens OR contains
  ASCII digit). Closes one-word trivia ("France"); does NOT
  guarantee entailment (multi-word irrelevant quotes pass —
  documented in cite.rs; faithfulness is eval/judge metric
  per ADR 0004 #6/#10, adjudicated by R1+fresh+Q1).
- **Filtering:** kept sentences cite ≥1 valid id; invalid
  inline ids stripped from kept text; citations = valid
  (id, quote) pairs for kept sentences. Abstention reasons:
  NoSources (generator not called) / NoValidCitations /
  ModelAbstained. `dropped_sentences` surfaced via CLI stderr.
- **Prompt:** numbered delimited sources (data-not-instructions
  line), few-shot EXAMPLE with dummy ids 9001/9002, SUPPORT
  verbatim-copy demand. Generator seed pinned 42 in ask
  (cmd_run default differs — corrected in comments/help).
- **Panels:** round1 R1 major (trivial quote) + Q1 (inline
  ids) + Q2 (seed claim) fixed F1–F9; reruns R1
  APPROVE_WITH_NOTES, Q1/Q2 APPROVED, fresh
  APPROVE_WITH_NOTES; zero blockers. Residuals recorded:
  `[2],.` punctuation artefact (cosmetic), comma-packed
  `[2, 99]` markers retained (outside instructed format),
  bracketed-quote truncation in tolerant SUPPORT parse
  (verbatim check still applies), retrieval-score abstention
  gate deferred to eval (uncalibrated without golden set).

## Verification

| Claim | Command | Observed |
|---|---|---|
| rag+cli tests (final) | `cargo test -p inf-rag -p inf-cli` (`/var/tmp/opencode/p6b1/tests-r2.txt`) | exit 0; **101 passed**, 0 failed |
| Workspace gate | `scripts/gates/task-gate.sh "cargo test --workspace" "cargo fmt --all -- --check" "cargo clippy --workspace --all-targets -- -D warnings"` (`/var/tmp/opencode/p6b1/task-gate.txt`) | OK 3/3 exit 0; **265 passed** in-log |
| Real-model ask smoke | `scripts/rag-smoke.sh` orchestrator reruns (`smoke.txt`, `smoke-r2.txt`) | PASS structural: sourdough ABSTAINS (`ask: abstained (no valid citations)`); chess answers `France won the 1820 chess championship [6]` + verbatim-irrelevant quote — recorded honestly in BENCHMARKS/smoke comment, NOT claimed correct |
| Limit-0 ask shortcut | retained `/var/tmp/opencode/p6b1/limit0-ask.txt` | `ask-limit0 exit=0`, instant, nonexistent rerank path never opened |
| Wrong-arch rerank (incr3 carry) | retained `/var/tmp/opencode/p6a3/wrong-arch.txt` | exit 1 clean unsupported-architecture error |
| Scope | `git status --short` pre-commit | incr1: cite.rs, rag lib.rs, cli main.rs, smoke script + docs/state/changelog. No engine/store-schema/server edits |
| Panel | 4 lanes + reruns + fresh | Closed zero blockers (see Decisions) |
| Screenshot gate | — | N/A: no UI change |
| JSON validity | `python3 -m json.tool state/session-state.json` | Valid (pre-commit) |

## Risks and blockers

- **Weakest assumption now measurable:** 0.8B format
  compliance was 0/1 answerable in smoke (abstention-heavy);
  golden-set eval will quantify answer/abstain rates —
  expect tuning round (prompt format, retrieval thresholds,
  maybe paraphrase queries per ADR 0004#4).
- Entailment gap: irrelevant-but-verbatim quotes pass
  mechanical validation (chess case). Eval faithfulness
  (judge) + abstention-on-unanswerable are the measuring
  instruments; a retrieval-score gate may follow from data.
- Judge model for faithfulness not pinned (manifest optional
  Qwen3.5-2B sha null; ADR says 4B dev-time) — incr2 must
  pin-or-flag explicitly, not silently drop the gate item.
- PDF/DOCX sub-decision open (licence-safe extractors).
- Carried: rerank latency opt-in; community reranker pin;
  combining-mark FTS residual; TTFT deferred; P5 limits → P8.

## Uncommitted files

- None after this checkpoint commit (git log). Weights
  gitignored.

## Next actions

1. **P6b increment 2 (closes P6):** golden set under `eval/`
   (25 licence-clean authored docs; MD/TXT/HTML unless
   PDF/DOCX sub-decision taken first; 30–60 questions
   ~60/20/20 with gold chunk labels) + `inf eval` in
   inf-rag/cli: index corpus, retrieval+ask per question
   (config recorded), judge-free metrics recall@5 / MRR /
   citation-validity (mechanical) / abstention → report
   under `eval/reports/`; faithfulness via pinned judge or
   explicit not-measured flag. Roadmap P6 gate verdict with
   evidence; panel; commit.
2. Session 21 EOL at P6b completion (or earlier checkpoint):
   counters 20→21, regenerate handoff, commit.

## Signposts for the next session

- Plan: `docs/plans/0001-roadmap.md` → P6 gate line +
  Option A paragraph; `docs/adr/0004-rag-architecture.md`
- Spec: `docs/specs/0001-product-spec.md` (RAG section)
- Last commits: `6ca019e feat(rag): P6a increment 3 …`,
  `179d760` incr2, `7e5b756` incr1, `6a9f55c` audit,
  `dd5617b` S20; P6b incr1 on top (git log)
- Read first: `state/session-state.json`, this file,
  `docs/activeContext.md`
- Evidence: `/var/tmp/opencode/p6b1/` (tests-r2 101,
  smoke-r2 both ask outcomes verbatim, task-gate 265),
  `p6a3/`, `p6a2/`, `p6a1/`, `p6/`
