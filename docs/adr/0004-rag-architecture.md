# ADR 0004 — RAG: evidence-first hybrid retrieval, rerank, citations, local eval

- **Status:** accepted (2026-12-08)
- **Deciders:** founder, orchestrator
- **Supersedes:** nothing

## Context

The RAG pipeline must be genuinely current (2026) yet run offline on a laptop
with an 0.8B generator. Compute spent on retrieval is far more reliable than
making a small model reason harder; the design must be measurable, not
demo-driven. The demo corpus is 20–50 documents.

## Decision

1. **Ingestion:** parse structure (headings, sections, tables, code) and store
   `doc_title > heading_path`; split at 256–512 tokens with 10–15% overlap.
2. **Contextual prefixes:** LLM-generated 50–100-token document context
   prepended to each chunk before embedding *and* BM25 (Anthropic contextual
   retrieval); one-time ingest cost, cheap at this corpus size.
3. **Hybrid retrieval:** dense top-50 + SQLite FTS5 BM25 top-50, fused with
   Reciprocal Rank Fusion (`k=60`). RRF avoids score-normalization issues.
4. **Query transformation:** 2–3 paraphrases + RRF (RAG-Fusion). **No HyDE by
   default** (mixed evidence; hurts some collections and hallucinates with small
   models). Decompose only explicit multi-part questions.
5. **Rerank:** top 30–50 → 6–8 chunks. GPU: Qwen3-Reranker-0.6B (yes/no logits).
   CPU: fusion + MMR by default; a MiniLM-class in-engine cross-encoder is a
   Phase 6 candidate if it clears the latency budget (0.6B reranking is ~1 s/doc
   on CPU, too slow for interactive use).
6. **Synthesis:** numbered sources, "answer only from context", inline `[n]`
   citations, a short verbatim quote per claim, mechanical quote validation
   against retrieved text, and abstention when support is absent.
7. **Agentic retrieval:** at most one optional retry via a `search_docs` tool
   call, gated by a setting. No open-ended multi-hop loops.
8. **Storage:** one SQLite file: metadata + FTS5 + exact vector search via
   `sqlite-vec` (ideal below ~100k chunks). Swap to `usearch` only if scale or
   p95 latency demands ANN.
9. **Index manifest:** corpus hash, chunker config, embedding model + quant,
   prompt/eval version. Silent index drift is a defect.
10. **Evaluation:** 30–60 questions over 20–50 documents, ~60% answerable, ~20%
    multi-hop, ~20% unanswerable, with labelled gold chunks. Judge-free
    recall@k/MRR first; then faithfulness, context precision/recall and citation
    validity with a larger local judge (4B, offline, dev-time only).

## Alternatives

- **HyDE default:** rejected on evidence (mixed/negative on MS MARCO and beyond).
- **Late chunking:** rejected — Qwen3-Embedding uses last-token pooling; late
  chunking needs mean-pooled token vectors, a corpus-dependent gain.
- **usearch/LanceDB:** rejected for v1.0 — ANN complexity and heavier builds for
  a corpus that exact search handles fine.
- **pdfium/MuPDF:** pdfium is BSD-3 but ships a ~10 MB binary blob; MuPDF is
  AGPL (unacceptable for distribution). Default: `pdf-extract` + `lopdf`,
  `docx-rs`, `html2text`; pdfium only if extraction quality demands it.

## Consequences

- Positive: strong quality-per-FLOP, measurable gate, no copyleft, offline.
- Negative: contextual prefixes add ingest time; reranker quality on CPU is
  limited; exact vector search caps corpus size (~100k chunks).
- Guardrail: if recall@5 < 0.85, fix chunking/retrieval before touching the
  generator.

## Evidence

- Anthropic, *Contextual Retrieval* (failed top-20: 5.7% → 1.9% with contextual
  embeddings + BM25 + rerank)
- Cormack et al., RRF (SIGIR 2009)
- Qwen3-Embedding-0.6B / Qwen3-Reranker-0.6B model cards
- RAG evaluation practice: judge-free recall first, then RAGAS-style metrics
