//! `inf-rag` — local retrieval-augmented generation (library only).
//!
//! Pipeline position: Phase 6 (P6a) is underway. Landed so far:
//! structure-aware ingestion of Markdown / plain text / HTML, deterministic
//! contextual chunking, a single-file SQLite store (metadata + FTS5 +
//! vector blobs + index manifest) with exact vector search and hybrid RRF
//! retrieval, plus the `inf ingest` / `inf search` CLI wiring that embeds
//! with the pinned Qwen3 embedding model. This crate itself stays a pure
//! library: it makes no embedding-model calls (callers supply vectors via
//! `set_embedding` / `insert_document_with_embeddings`).
//!
//! Recorded deviations from `docs/adr/0004-rag-architecture.md`:
//!
//! - **ADR point 2 (contextual prefixes):** this increment uses the
//!   deterministic `title > heading_path` prefix instead of LLM-generated
//!   50–100-token contextual prefixes. Per the roadmap P6 plan, LLM-generated
//!   prefixes are a trigger-gated follow-up: only funded if `recall@5 < 0.85`
//!   after tuning this increment's chunking/retrieval.
//! - **ADR point 8 (vector storage):** vectors are stored as `f32` LE blobs
//!   and searched with an exact Rust cosine scan instead of `sqlite-vec` for
//!   this increment. At demo scale (far below 100k chunks) an exact scan is
//!   simple and sufficient; swap only if scale or latency demands it.
//!
//! Reranking itself lives with the caller (the CLI drives the engine's
//! cross-encoder); this crate provides [`mmr_select`] diversification over
//! caller-supplied scores/embeddings.
//!
//! Structured citation-grounded answering landed in P6b increment 1
//! ([`cite`]): prompt builder, tolerant parser, mechanical verbatim-quote
//! validation, sentence filtering, and abstention.
//!
//! Deferred (later increments): PDF/DOCX ingestion, LLM contextual prefixes.
//! Golden-set evaluation ([`eval`] + `inf eval`) landed in P6b increment 2.

pub mod chunk;
pub mod cite;
pub mod eval;
pub mod ingest;
pub mod retrieve;
pub mod store;

pub use chunk::{chunk_doc, ChunkDraft, ChunkerConfig};
pub use cite::{
    answer_with_citations, breadcrumb, build_answer_prompt, parse_answer, validate_answer,
    validate_quote, AbstainReason, AnswerOutcome, CitationGenerator, RawAnswer, RetrievedChunk,
    ValidatedAnswer, MIN_TOP_COSINE,
};
pub use eval::{
    build_judge_prompt, faithfulness_mean, load_golden, parse_golden_str, parse_judge_score,
    precision_at_k, recall_at_k, reciprocal_rank, validate_golden_set, EvalError, EvalKind,
    GoldChunkRef, GoldenQuestion, GoldenSet,
};
pub use ingest::{ingest_path, ingest_str, Block, IngestError, IngestedDoc, SourceFormat};
pub use retrieve::{hybrid_search, hybrid_search_with_k, mmr_select, rrf_fuse, HybridHit};
pub use store::{DocumentInfo, RagStore, StoreError, StoredChunk};

/// Crate version, derived from `Cargo.toml`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
