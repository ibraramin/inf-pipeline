//! `inf-rag` — local retrieval-augmented generation.
//!
//! Phase 6 lands the pipeline described in `docs/adr/0004-rag-architecture.md`:
//! structure-aware ingestion, contextual chunk prefixes, hybrid dense + FTS5
//! BM25 retrieval with Reciprocal Rank Fusion, reranking, multi-query expansion,
//! quote-validated citations, an index manifest (corpus + chunker + model
//! hashes), and a committed evaluation harness with golden-set metrics.

/// Crate version, derived from `Cargo.toml`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
