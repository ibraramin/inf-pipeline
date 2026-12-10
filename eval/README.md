# `inf eval` — authored golden set

Licence note: every document in `corpus/` is original synthetic prose authored
for this repository (no third-party text), so the corpus is licence-clean and
safe to commit and redistribute with the project code.

PDF/DOCX exclusion note: the corpus uses only Markdown (`.md`), plain text
(`.txt`), and HTML (`.html`) — the three formats the ingestor supports.
PDF/DOCX ingestion is NOT implemented and is deferred post-P6 by
ADR 0019 decision 3 (founder disposition at P6 closeout; revisit at the P7
documents manager with golden coverage added).

## Corpus

25 documents (17 `.md`, 4 `.txt`, 4 `.html`), 535–758 words each, organised
by H1/H2 sections or paragraphs so each section is individually retrievable.
Topics span cooking, gardening, bicycle maintenance/touring, photography,
networking, astronomy, plumbing, jazz, bookbinding, chess, hiking, woodwork,
houseplants, tide pools, fermentation, map reading, beekeeping, telescopes,
camping, fountain pens, an invented town history, and sourdough (plus a
dedicated starter-troubleshooting guide).

## Golden set schema (`golden.json`)

```json
{
  "version": 1,
  "weeks_note": "…",
  "questions": [
    {"id": "q01", "question": "…", "kind": "answerable",
     "gold": [{"doc": "sourdough.md", "chunk": 2}]}
  ]
}
```

- `kind` is `answerable` (≥1 gold), `multi_hop` (≥2 gold), or
  `unanswerable` (0 gold). IDs are unique. The loader in `inf-rag` validates
  all of this and errors descriptively.
- `gold[].chunk` is the 0-based **ordinal** of the chunk within that
  document's chunks under `ChunkerConfig::default()` (1400 chars / 180
  overlap), in ingest order. Gold ordinals were assigned from a dumped
  chunk listing and verified against the chunk texts.
- Counts: 45 questions = 27 answerable (1 gold chunk each), 9 multi_hop
  (2 gold chunks each), 9 unanswerable (the asked facts are absent from
  the corpus; a few are topic-adjacent to corpus documents, e.g. q40/q43).

## Metric definitions (as implemented in `inf-rag` / `inf-cli`)

- **recall@5** — per question `|top-5 retrieved ∩ gold| / |gold|`, macro-
  averaged over answerable + multi_hop questions. Multi-hop recall is the
  fraction of its gold set retrieved. The measured ranking is at least 5
  deep (`ranking_limit = max(--limit, 5)`, recorded in the report config);
  `--limit` below 5 is raised to 5 for recall@5 measurement.
- **context_precision@5** (gold-based proxy, **not** a gate metric) — per
  question `|top-5 retrieved ∩ gold| / |top-5 retrieved|` (0.0 if nothing
  was retrieved), macro-averaged over answerable + multi_hop. The ADR's
  judge-based context precision remains unmeasured without a judge pass.
- **MRR** — per question `1/rank` of the first gold hit (0 if none),
  macro-averaged over the same questions.
- **citation_validity** — fraction of answered questions with ≥1 citation.
  Mechanical by construction (validated answers always carry ≥1 verbatim
  quote); labelled as such in the report.
- **abstention_rate** — fraction of unanswerable questions the system
  abstained on. `answered_but_unanswerable` is also reported as a count.
- **relevance gate** (generation-side, recorded as
  `config.min_top_cosine`) — before generation, if the best dense cosine
  among the presented hits is below `MIN_TOP_COSINE` (0.54 in
  `inf-rag::cite`), the question abstains as `low_relevance` without
  calling the generator. The floor is dev-set calibrated on this golden
  set (answerable/multi min 0.5809 vs unanswerable cluster ≤0.4997;
  see ADR 0019) — disclosed, not a held-out estimate.
- **faithfulness** — only in the optional judge pass (below): mean over
  answered questions; unparsed judge outputs count 0 (the report records
  `faithfulness_scored` / `faithfulness_unparsed` counts). Judge
  generation errors on answered questions also count 0. **Not measured**
  in a fresh run, which makes the verdict
  `PARTIAL_FAITHFULNESS_NOT_MEASURED` (exit 1). The pinned judge is
  `qwen3.5-2b-chat` (Qwen3.5-2B-Q4_K_M, SHA-256 in
  `models/manifest.json`, ADR 0019) with the pinned Qwen3.5-0.8B
  tokenizer (byte-identical to the 2B upstream tokenizer) — a 0.8B
  model judging its own answers is not a valid faithfulness
  measurement and must not be substituted.
- **errors** — count of per-question rows with a recorded generation or
  judge-generation error (`error` field set), recomputed from the final
  rows whenever a report is written (including the judge pass);
  recorded per-kind and in aggregate, never silently dropped.

Roadmap P6 gate thresholds: recall@5 ≥ 0.85, MRR ≥ 0.70,
citation_validity ≥ 0.95, faithfulness ≥ 0.85, abstention ≥ 0.80
(context_precision@5 has no gate and never affects the verdict). Exit 0
only when every *measured* metric passes **and** faithfulness was measured
and passes **and** the run was not partial (verdict `PASS`); any measured
miss is `FAIL` (exit 1). A partial run that otherwise passes is verdict
`PARTIAL` (exit 1); a partial run without faithfulness stays
`PARTIAL_FAITHFULNESS_NOT_MEASURED`.

## How to rerun

Fresh run (retrieval + generation; chat model required):

```sh
cargo run -p inf-cli -- eval \
  --golden eval/golden.json --corpus eval/corpus \
  --embedding-model models/Qwen3-Embedding-0.6B-Q8_0.gguf \
  --tokenizer models/Qwen3-0.6B-tokenizer.json \
  --chat-model models/Qwen3.5-0.8B-Q4_K_M.gguf \
  --chat-tokenizer models/Qwen3.5-0.8B-tokenizer.json \
  --out eval/reports
```

Retrieval-only mode (no chat model; citation/abstention/faithfulness
unmeasured):

```sh
cargo run -p inf-cli -- eval \
  --golden eval/golden.json --corpus eval/corpus \
  --embedding-model models/Qwen3-Embedding-0.6B-Q8_0.gguf \
  --tokenizer models/Qwen3-0.6B-tokenizer.json \
  --skip-generation --out eval/reports
```

Useful flags: `--limit N` (retrieved hits recorded, default 8),
`--ask-limit N` (chunks fed to the generator, default 4),
`--max-questions N` (first N only; report marked `partial: true`),
`--rerank-model M --rerank-pool N --mmr-lambda F` (as for `inf search`).

Fresh runs delete any pre-existing `OUT/index.sqlite` file first (a fresh
index is built from the corpus sorted by file name; the rebuilt index
persists at `OUT/index.sqlite` for inspection); if that path is a
directory the run refuses. Outputs are `OUT/report.json` + `OUT/report.md`.

Judge pass (separate scoring pass over a saved report; no generation):

```sh
cargo run -p inf-cli -- eval \
  --judge-report eval/reports/report.json \
  --judge-model models/Qwen3.5-2B-Q4_K_M.gguf \
  --judge-tokenizer models/Qwen3.5-0.8B-tokenizer.json
```

Fetch/verify the judge with `scripts/fetch-models.sh --only
qwen3.5-2b-chat` (SHA-256 pinned Session 21, ADR 0019). Do not
substitute the 0.8B chat model used for generation.

This loads the report, scores each answered question's answer against its
stored citations with the judge chat model (fixed seed 42), parses a 0.0–1.0
score per question, and rewrites report.json + report.md **beside** the
judged `report.json` with the faithfulness aggregate and a recomputed
verdict. Fresh-run flags are rejected in judge mode; `--judge-report` must
name a file called `report.json`.
