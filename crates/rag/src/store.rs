//! SQLite store: documents, chunks, FTS5 full-text index, vector blobs,
//! and a key/value index manifest for recording corpus/model drift.
//!
//! This module makes no embedding-model calls: callers compute vectors and
//! attach them with [`RagStore::set_embedding`] or atomically at insert time
//! with [`RagStore::insert_document_with_embeddings`].

use std::fmt;
use std::path::Path;

use rusqlite::{params, Connection, OptionalExtension};

use crate::chunk::ChunkDraft;

/// Failure modes for store operations.
#[derive(Debug)]
pub enum StoreError {
    /// Underlying SQLite failure.
    Sqlite(rusqlite::Error),
    /// `set_embedding` was given an empty vector.
    EmptyVector,
    /// A chunk id that does not exist was targeted.
    ChunkNotFound(i64),
    /// `insert_document_with_embeddings` chunk/embedding count mismatch.
    EmbeddingCountMismatch { chunks: usize, embeddings: usize },
    /// `insert_document_with_embeddings` embeddings disagree on dimensionality.
    EmbeddingDimsMismatch,
    /// A document id that does not exist was targeted.
    DocumentNotFound(i64),
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sqlite(e) => write!(f, "sqlite: {e}"),
            Self::EmptyVector => write!(f, "embedding vector is empty"),
            Self::ChunkNotFound(id) => write!(f, "chunk {id} not found"),
            Self::EmbeddingCountMismatch { chunks, embeddings } => {
                write!(
                    f,
                    "chunk/embedding count mismatch: {chunks} chunks, {embeddings} embeddings"
                )
            }
            Self::EmbeddingDimsMismatch => {
                write!(f, "embedding dims mismatch within batch")
            }
            Self::DocumentNotFound(id) => write!(f, "document {id} not found"),
        }
    }
}

impl std::error::Error for StoreError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Sqlite(e) => Some(e),
            Self::EmptyVector
            | Self::ChunkNotFound(_)
            | Self::EmbeddingCountMismatch { .. }
            | Self::EmbeddingDimsMismatch
            | Self::DocumentNotFound(_) => None,
        }
    }
}

impl From<rusqlite::Error> for StoreError {
    fn from(e: rusqlite::Error) -> Self {
        Self::Sqlite(e)
    }
}

/// One stored chunk row, with its embedding decoded when present.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredChunk {
    /// Chunk row id.
    pub id: i64,
    /// Owning document id.
    pub doc_id: i64,
    /// Position of the chunk within its document (0-based).
    pub ordinal: usize,
    /// Heading path of the source block.
    pub heading_path: String,
    /// Chunk text.
    pub text: String,
    /// Embedding model recorded for this chunk, if one was set.
    pub embedding_model: Option<String>,
    /// Decoded embedding vector, if one was set.
    pub embedding: Option<Vec<f32>>,
}

/// One document row, as listed by the desktop documents manager (P7).
#[derive(Debug, Clone, PartialEq)]
pub struct DocumentInfo {
    pub id: i64,
    pub title: String,
    pub source_path: String,
    pub format: String,
    pub sha256: String,
    /// Disabled documents are excluded from FTS and vector retrieval.
    pub enabled: bool,
    pub chunk_count: i64,
}

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    source_path TEXT NOT NULL,
    format TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS idx_documents_sha256 ON documents(sha256);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    heading_path TEXT NOT NULL,
    text TEXT NOT NULL,
    embedding BLOB,
    embedding_model TEXT,
    embedding_dims INTEGER
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    heading_path,
    text,
    content='chunks',
    content_rowid='id'
);
CREATE TRIGGER IF NOT EXISTS chunks_fts_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, heading_path, text)
    VALUES (new.id, new.heading_path, new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_fts_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, heading_path, text)
    VALUES ('delete', old.id, old.heading_path, old.text);
    INSERT INTO chunks_fts(rowid, heading_path, text)
    VALUES (new.id, new.heading_path, new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_fts_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, heading_path, text)
    VALUES ('delete', old.id, old.heading_path, old.text);
END;
CREATE TABLE IF NOT EXISTS index_manifest (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
";

/// A SQLite-backed RAG store (one file, or in-memory for tests).
pub struct RagStore {
    conn: Connection,
}

impl RagStore {
    /// Open (creating if needed) the store at `path` and install the schema.
    pub fn open(path: &Path) -> Result<Self, StoreError> {
        let conn = Connection::open(path)?;
        Self::init(conn)
    }

    /// Open an in-memory store (used by tests and ephemeral indexes).
    pub fn open_in_memory() -> Result<Self, StoreError> {
        let conn = Connection::open_in_memory()?;
        Self::init(conn)
    }

    fn init(conn: Connection) -> Result<Self, StoreError> {
        conn.execute_batch("PRAGMA foreign_keys = ON;")?;
        conn.execute_batch(SCHEMA)?;
        // Migration for stores created before P7: add documents.enabled.
        let mut cols: Vec<String> = Vec::new();
        {
            let mut stmt = conn.prepare("PRAGMA table_info(documents)")?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                cols.push(row.get::<_, String>(1)?);
            }
        }
        if !cols.iter().any(|c| c == "enabled") {
            conn.execute_batch(
                "ALTER TABLE documents ADD COLUMN enabled INTEGER NOT NULL DEFAULT 1;",
            )?;
        }
        Ok(Self { conn })
    }

    /// All documents, oldest first, with chunk counts (P7 manager listing).
    pub fn list_documents(&self) -> Result<Vec<DocumentInfo>, StoreError> {
        let mut stmt = self.conn.prepare(
            "SELECT d.id, d.title, d.source_path, d.format, d.sha256, d.enabled, \
             (SELECT COUNT(*) FROM chunks c WHERE c.doc_id = d.id) \
             FROM documents d ORDER BY d.id ASC",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(DocumentInfo {
                id: row.get(0)?,
                title: row.get(1)?,
                source_path: row.get(2)?,
                format: row.get(3)?,
                sha256: row.get(4)?,
                enabled: row.get::<_, i64>(5)? != 0,
                chunk_count: row.get(6)?,
            })
        })?;
        rows.collect::<Result<_, _>>().map_err(StoreError::from)
    }

    /// Delete a document; its chunks cascade and FTS rows drop via trigger.
    pub fn delete_document(&self, doc_id: i64) -> Result<(), StoreError> {
        let n = self
            .conn
            .execute("DELETE FROM documents WHERE id = ?1", params![doc_id])?;
        if n == 0 {
            return Err(StoreError::DocumentNotFound(doc_id));
        }
        Ok(())
    }

    /// Enable/disable a document for retrieval (both FTS and vector paths).
    pub fn set_document_enabled(&self, doc_id: i64, enabled: bool) -> Result<(), StoreError> {
        let n = self.conn.execute(
            "UPDATE documents SET enabled = ?1 WHERE id = ?2",
            params![i64::from(enabled), doc_id],
        )?;
        if n == 0 {
            return Err(StoreError::DocumentNotFound(doc_id));
        }
        Ok(())
    }

    /// Insert a document and its chunks in a single transaction; FTS5 is
    /// kept in sync by triggers. Returns the new document id.
    pub fn insert_document(
        &self,
        title: &str,
        source_path: &str,
        format: &str,
        sha256: &str,
        chunks: &[ChunkDraft],
    ) -> Result<i64, StoreError> {
        self.conn.execute_batch("BEGIN IMMEDIATE")?;
        let result = self.insert_document_inner(title, source_path, format, sha256, chunks);
        match result {
            Ok(doc_id) => {
                self.commit_tx()?;
                Ok(doc_id)
            }
            Err(e) => {
                // Best-effort rollback; the original error is the reportable one.
                let _ = self.conn.execute_batch("ROLLBACK");
                Err(e)
            }
        }
    }

    /// Commit the current transaction; on failure attempt a best-effort
    /// rollback first so no dangling transaction leaks into subsequent
    /// same-connection operations.
    fn commit_tx(&self) -> Result<(), StoreError> {
        match self.conn.execute_batch("COMMIT") {
            Ok(()) => Ok(()),
            Err(e) => {
                let _ = self.conn.execute_batch("ROLLBACK");
                Err(e.into())
            }
        }
    }

    fn insert_document_inner(
        &self,
        title: &str,
        source_path: &str,
        format: &str,
        sha256: &str,
        chunks: &[ChunkDraft],
    ) -> Result<i64, StoreError> {
        self.conn.execute(
            "INSERT INTO documents (title, source_path, format, sha256) VALUES (?1, ?2, ?3, ?4)",
            params![title, source_path, format, sha256],
        )?;
        let doc_id = self.conn.last_insert_rowid();
        for (ordinal, chunk) in chunks.iter().enumerate() {
            self.conn.execute(
                "INSERT INTO chunks (doc_id, ordinal, heading_path, text) \
                 VALUES (?1, ?2, ?3, ?4)",
                params![doc_id, ordinal as i64, chunk.heading_path, chunk.text],
            )?;
        }
        Ok(doc_id)
    }

    /// Insert a document, its chunks, and caller-supplied embeddings in ONE
    /// transaction (atomic embed-then-insert for CLI callers).
    ///
    /// Validation happens before any write: `embeddings.len()` must equal
    /// `chunks.len()`, every embedding must be non-empty, and all embeddings
    /// must share one dimensionality — otherwise an error is returned and
    /// nothing is written. On success the chunk rows carry their `f32` LE
    /// embedding blobs, `embedding_model`, and dims, and the manifest's
    /// `embedding_model`/`embedding_dims`/`chunker` are recorded first-wins
    /// (`INSERT OR IGNORE`, mirroring [`RagStore::set_embedding`]) inside the
    /// same transaction — a failed insert records no manifest entries at
    /// all. An empty chunk/embedding pair inserts a chunk-less document and
    /// writes no embedding manifest entries (the `chunker` entry is still
    /// recorded).
    #[allow(clippy::too_many_arguments)] // document fields + model + embeddings
    pub fn insert_document_with_embeddings(
        &mut self,
        title: &str,
        source_path: &str,
        format: &str,
        sha256: &str,
        chunks: &[ChunkDraft],
        embedding_model: &str,
        embeddings: &[Vec<f32>],
        chunker_config: &str,
    ) -> Result<i64, StoreError> {
        if chunks.len() != embeddings.len() {
            return Err(StoreError::EmbeddingCountMismatch {
                chunks: chunks.len(),
                embeddings: embeddings.len(),
            });
        }
        if embeddings.iter().any(|v| v.is_empty()) {
            return Err(StoreError::EmptyVector);
        }
        let dims = embeddings.first().map(|v| v.len());
        if let Some(dims) = dims {
            if embeddings.iter().any(|v| v.len() != dims) {
                return Err(StoreError::EmbeddingDimsMismatch);
            }
        }
        let blobs: Vec<Vec<u8>> = embeddings.iter().map(|v| encode_f32_blob(v)).collect();
        self.conn.execute_batch("BEGIN IMMEDIATE")?;
        let result = self.insert_document_with_embeddings_inner(
            title,
            source_path,
            format,
            sha256,
            chunks,
            embedding_model,
            &blobs,
            dims,
            chunker_config,
        );
        match result {
            Ok(doc_id) => {
                self.commit_tx()?;
                Ok(doc_id)
            }
            Err(e) => {
                // Best-effort rollback; the original error is the reportable one.
                let _ = self.conn.execute_batch("ROLLBACK");
                Err(e)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_document_with_embeddings_inner(
        &self,
        title: &str,
        source_path: &str,
        format: &str,
        sha256: &str,
        chunks: &[ChunkDraft],
        embedding_model: &str,
        blobs: &[Vec<u8>],
        dims: Option<usize>,
        chunker_config: &str,
    ) -> Result<i64, StoreError> {
        self.conn.execute(
            "INSERT INTO documents (title, source_path, format, sha256) VALUES (?1, ?2, ?3, ?4)",
            params![title, source_path, format, sha256],
        )?;
        let doc_id = self.conn.last_insert_rowid();
        for (ordinal, (chunk, blob)) in chunks.iter().zip(blobs).enumerate() {
            self.conn.execute(
                "INSERT INTO chunks (doc_id, ordinal, heading_path, text, embedding, embedding_model, embedding_dims) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![
                    doc_id,
                    ordinal as i64,
                    chunk.heading_path,
                    chunk.text,
                    blob,
                    embedding_model,
                    dims.map(|d| d as i64)
                ],
            )?;
        }
        // First-wins manifest recording, inside the same transaction
        // (mirrors set_embedding_inner).
        self.conn.execute(
            "INSERT OR IGNORE INTO index_manifest (key, value) VALUES ('chunker', ?1)",
            params![chunker_config],
        )?;
        if let Some(dims) = dims {
            self.conn.execute(
                "INSERT OR IGNORE INTO index_manifest (key, value) VALUES ('embedding_model', ?1)",
                params![embedding_model],
            )?;
            self.conn.execute(
                "INSERT OR IGNORE INTO index_manifest (key, value) VALUES ('embedding_dims', ?1)",
                params![dims.to_string()],
            )?;
        }
        Ok(doc_id)
    }

    /// Attach a caller-supplied embedding to a chunk, stored as an `f32`
    /// little-endian blob. The chunk update and the manifest writes happen
    /// in a single transaction.
    ///
    /// The first call overall records `embedding_model` and
    /// `embedding_dims` in the index manifest; later calls never overwrite
    /// the manifest. A later call with a different model or dimensionality
    /// is still stored exactly as given on that chunk's row — search filters
    /// by model (and dims), so mixed-model rows coexist without silently
    /// corrupting the recorded index identity.
    pub fn set_embedding(
        &self,
        chunk_id: i64,
        model: &str,
        vector: &[f32],
    ) -> Result<(), StoreError> {
        if vector.is_empty() {
            return Err(StoreError::EmptyVector);
        }
        let blob = encode_f32_blob(vector);
        // UPDATE + both manifest inserts in a single transaction (mirrors
        // insert_document): a failure rolls back all three writes.
        self.conn.execute_batch("BEGIN IMMEDIATE")?;
        let result = self.set_embedding_inner(chunk_id, model, vector.len(), &blob);
        match result {
            Ok(()) => {
                self.commit_tx()?;
                Ok(())
            }
            Err(e) => {
                let _ = self.conn.execute_batch("ROLLBACK");
                Err(e)
            }
        }
    }

    fn set_embedding_inner(
        &self,
        chunk_id: i64,
        model: &str,
        dims: usize,
        blob: &[u8],
    ) -> Result<(), StoreError> {
        let updated = self.conn.execute(
            "UPDATE chunks SET embedding = ?1, embedding_model = ?2, embedding_dims = ?3 \
             WHERE id = ?4",
            params![blob, model, dims as i64, chunk_id],
        )?;
        if updated == 0 {
            return Err(StoreError::ChunkNotFound(chunk_id));
        }
        // First-call-wins manifest recording (INSERT OR IGNORE).
        self.conn.execute(
            "INSERT OR IGNORE INTO index_manifest (key, value) VALUES ('embedding_model', ?1)",
            params![model],
        )?;
        self.conn.execute(
            "INSERT OR IGNORE INTO index_manifest (key, value) VALUES ('embedding_dims', ?1)",
            params![dims.to_string()],
        )?;
        Ok(())
    }

    /// Whether a document with this SHA-256 hex digest is already stored.
    pub fn has_document_with_sha256(&self, sha: &str) -> Result<bool, StoreError> {
        let exists: i64 = self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM documents WHERE sha256 = ?1)",
            params![sha],
            |row| row.get(0),
        )?;
        Ok(exists != 0)
    }

    /// Title of a stored document, if that document exists. (Needed by
    /// callers rendering search hits, whose chunks carry only `doc_id`.)
    pub fn document_title(&self, doc_id: i64) -> Result<Option<String>, StoreError> {
        let title = self
            .conn
            .query_row(
                "SELECT title FROM documents WHERE id = ?1",
                params![doc_id],
                |row| row.get::<_, String>(0),
            )
            .optional()?;
        Ok(title)
    }

    /// Id of a document by its recorded `source_path`, if present. When
    /// several documents share a source path (re-ingested under a new
    /// sha256), the lowest id wins. (Needed by `inf eval` to resolve gold
    /// `(doc, ordinal)` references to stored chunk ids.)
    pub fn document_id_by_source_path(&self, source_path: &str) -> Result<Option<i64>, StoreError> {
        let id = self
            .conn
            .query_row(
                "SELECT id FROM documents WHERE source_path = ?1 ORDER BY id ASC LIMIT 1",
                params![source_path],
                |row| row.get::<_, i64>(0),
            )
            .optional()?;
        Ok(id)
    }

    /// Record (or replace) a manifest key/value pair.
    pub fn set_manifest(&self, key: &str, value: &str) -> Result<(), StoreError> {
        self.conn.execute(
            "INSERT INTO index_manifest (key, value) VALUES (?1, ?2) \
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![key, value],
        )?;
        Ok(())
    }

    /// Read a manifest value, if present.
    pub fn get_manifest(&self, key: &str) -> Result<Option<String>, StoreError> {
        let value = self
            .conn
            .query_row(
                "SELECT value FROM index_manifest WHERE key = ?1",
                params![key],
                |row| row.get::<_, String>(0),
            )
            .optional()?;
        Ok(value)
    }

    /// Fetch one chunk by id, with its embedding decoded when present.
    pub fn get_chunk(&self, id: i64) -> Result<Option<StoredChunk>, StoreError> {
        let chunk = self
            .conn
            .query_row(
                "SELECT id, doc_id, ordinal, heading_path, text, embedding_model, embedding \
                 FROM chunks WHERE id = ?1",
                params![id],
                row_to_chunk,
            )
            .optional()?;
        Ok(chunk)
    }

    /// All chunks of a document, in ordinal order.
    pub fn chunks_for_doc(&self, doc_id: i64) -> Result<Vec<StoredChunk>, StoreError> {
        let mut stmt = self.conn.prepare(
            "SELECT id, doc_id, ordinal, heading_path, text, embedding_model, embedding \
             FROM chunks WHERE doc_id = ?1 ORDER BY ordinal ASC",
        )?;
        let rows = stmt.query_map(params![doc_id], row_to_chunk)?;
        let mut chunks = Vec::new();
        for row in rows {
            chunks.push(row?);
        }
        Ok(chunks)
    }

    /// Full-text search via FTS5 BM25, best (lowest score) first.
    /// Returns `(chunk_id, bm25_score)` pairs.
    ///
    /// Query contract: caller text is treated as natural language, never as
    /// raw FTS5 syntax. Term tokens (runs of Unicode alphanumeric characters
    /// and `_`) are extracted, each emitted as a quoted phrase, and joined
    /// with spaces (FTS5 AND semantics). All other characters — quotes,
    /// operators, punctuation — are dropped, so queries like `C++` or an
    /// unbalanced `"` cannot produce FTS5 syntax errors. Terms with no
    /// alphanumeric character (e.g. `_`, `___`) are also dropped. A query
    /// with zero terms returns an empty result.
    pub fn fts_search(&self, query: &str, limit: usize) -> Result<Vec<(i64, f32)>, StoreError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let match_query = sanitize_fts_query(query);
        if match_query.is_empty() {
            return Ok(Vec::new());
        }
        let mut stmt = self.conn.prepare(
            "SELECT rowid, bm25(chunks_fts) FROM chunks_fts \
             WHERE chunks_fts MATCH ?1 \
             AND EXISTS (SELECT 1 FROM chunks c JOIN documents d ON d.id = c.doc_id \
                         WHERE c.id = chunks_fts.rowid AND d.enabled = 1) \
             ORDER BY bm25(chunks_fts) ASC, rowid ASC LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![match_query, limit as i64], |row| {
            Ok((row.get::<_, i64>(0)?, row.get::<_, f32>(1)?))
        })?;
        let mut hits = Vec::new();
        for row in rows {
            hits.push(row?);
        }
        Ok(hits)
    }

    /// Exact cosine search over stored embedding blobs for one model.
    ///
    /// Deviation from ADR 0004 point 8 (recorded): ADR 0004 specifies exact
    /// vector search via `sqlite-vec`; this increment stores vectors as
    /// `f32` LE blobs and runs an exact Rust cosine scan instead. At demo
    /// scale (far below ~100k chunks) an exact scan is simple and sufficient;
    /// swap to `sqlite-vec` (or ANN) only if scale or latency demands it.
    ///
    /// Only chunks whose `embedding_model` matches `model` and whose stored
    /// dims equal the query length are considered; zero-norm (or non-finite)
    /// stored vectors and rows whose blob length is not a whole number of
    /// `f32` values are skipped (the scan continues past them). Norms are
    /// computed in `f64`. Results are `(chunk_id, cosine)` ordered by cosine
    /// descending (ties broken by chunk id for determinism).
    pub fn exact_vector_search(
        &self,
        query: &[f32],
        model: &str,
        limit: usize,
    ) -> Result<Vec<(i64, f32)>, StoreError> {
        if query.is_empty() || limit == 0 || query_norm(query) == 0.0 {
            return Ok(Vec::new());
        }
        let mut stmt = self.conn.prepare(
            "SELECT c.id, c.embedding FROM chunks c \
             JOIN documents d ON d.id = c.doc_id \
             WHERE c.embedding_model = ?1 AND c.embedding_dims = ?2 \
             AND c.embedding IS NOT NULL AND d.enabled = 1",
        )?;
        let rows = stmt.query_map(params![model, query.len() as i64], |row| {
            Ok((row.get::<_, i64>(0)?, row.get::<_, Vec<u8>>(1)?))
        })?;
        let mut scored: Vec<(i64, f32)> = Vec::new();
        for row in rows {
            let (id, blob) = row?;
            // Malformed blob (not a whole number of f32s): skip this row and
            // keep scanning rather than aborting the whole search.
            if blob.len() % 4 != 0 {
                continue;
            }
            let vector = decode_blob(&blob);
            if vector.len() != query.len() {
                continue;
            }
            if let Some(score) = cosine(query, &vector) {
                scored.push((id, score));
            }
        }
        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        scored.truncate(limit);
        Ok(scored)
    }
}

/// Build a safe FTS5 MATCH expression from natural-language caller text:
/// each term token (Unicode alphanumeric or `_`) becomes a quoted phrase,
/// joined with spaces (AND semantics). Tokens cannot contain `"`, so the
/// quoting is always well-formed. Tokens with no alphanumeric character
/// (`_`, `___`, …) are dropped: they match nothing meaningful in FTS5 and
/// must not poison an otherwise-valid query.
fn sanitize_fts_query(query: &str) -> String {
    query
        .split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .filter(|term| term.chars().any(|c| c.is_alphanumeric()))
        .map(|term| format!("\"{term}\""))
        .collect::<Vec<_>>()
        .join(" ")
}

fn row_to_chunk(row: &rusqlite::Row<'_>) -> rusqlite::Result<StoredChunk> {
    let id: i64 = row.get(0)?;
    let blob: Option<Vec<u8>> = row.get(6)?;
    // Blobs written by set_embedding are always whole f32s; decode_blob
    // ignores any trailing partial word defensively.
    let embedding = blob.map(|bytes| decode_blob(&bytes));
    Ok(StoredChunk {
        id,
        doc_id: row.get(1)?,
        ordinal: row.get::<_, i64>(2)? as usize,
        heading_path: row.get(3)?,
        text: row.get(4)?,
        embedding_model: row.get(5)?,
        embedding,
    })
}

fn encode_f32_blob(vector: &[f32]) -> Vec<u8> {
    let mut blob = Vec::with_capacity(vector.len() * 4);
    for value in vector {
        blob.extend_from_slice(&value.to_le_bytes());
    }
    blob
}

fn decode_blob(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

fn query_norm(query: &[f32]) -> f64 {
    query
        .iter()
        .map(|v| f64::from(*v) * f64::from(*v))
        .sum::<f64>()
        .sqrt()
}

/// Cosine similarity, or `None` for zero-norm / non-finite vectors.
fn cosine(a: &[f32], b: &[f32]) -> Option<f32> {
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        let (x, y) = (f64::from(*x), f64::from(*y));
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom == 0.0 || !denom.is_finite() {
        return None;
    }
    let score = (dot / denom) as f32;
    score.is_finite().then_some(score)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::ChunkerConfig;
    use crate::ingest::{ingest_str, SourceFormat};

    fn sample_store() -> (RagStore, i64, Vec<i64>) {
        let store = RagStore::open_in_memory().unwrap();
        let doc = ingest_str(
            SourceFormat::Markdown,
            "# Guide\nRust is a systems language.\n## Install\nCargo builds Rust projects quickly.\n",
        );
        let chunks = crate::chunk::chunk_doc(&doc, &ChunkerConfig::default());
        let doc_id = store
            .insert_document(
                &doc.title,
                "guide.md",
                doc.format.as_str(),
                &doc.source_sha256,
                &chunks,
            )
            .unwrap();
        let ids: Vec<i64> = store
            .chunks_for_doc(doc_id)
            .unwrap()
            .iter()
            .map(|c| c.id)
            .collect();
        (store, doc_id, ids)
    }

    #[test]
    fn insert_get_roundtrip_and_order() {
        let (store, doc_id, ids) = sample_store();
        assert!(ids.len() >= 2);
        let first = store.get_chunk(ids[0]).unwrap().unwrap();
        assert_eq!(first.doc_id, doc_id);
        assert_eq!(first.ordinal, 0);
        assert_eq!(first.heading_path, "Guide");
        assert!(first.text.contains("Rust is a systems language"));
        assert_eq!(first.embedding, None);
        assert_eq!(first.embedding_model, None);

        let chunks = store.chunks_for_doc(doc_id).unwrap();
        assert_eq!(chunks.iter().map(|c| c.id).collect::<Vec<_>>(), ids);
        assert_eq!(
            chunks.iter().map(|c| c.ordinal).collect::<Vec<_>>(),
            vec![0, 1]
        );
        assert_eq!(chunks[1].heading_path, "Guide > Install");
        assert!(store.get_chunk(999_999).unwrap().is_none());
        assert!(store.chunks_for_doc(999_999).unwrap().is_empty());
    }

    #[test]
    fn fts_trigger_sync_top_hit_is_matching_chunk() {
        let (store, _doc_id, ids) = sample_store();
        let hits = store.fts_search("Cargo", 10).unwrap();
        assert!(!hits.is_empty(), "FTS found nothing for inserted term");
        assert_eq!(hits[0].0, ids[1], "top hit should be the Install chunk");
        let hits = store.fts_search("systems", 10).unwrap();
        assert_eq!(hits[0].0, ids[0]);
        assert!(store.fts_search("", 10).unwrap().is_empty());
        assert!(store.fts_search("nonexistentterm", 10).unwrap().is_empty());
    }

    #[test]
    fn list_delete_and_enable_documents() {
        let (store, doc_id, ids) = sample_store();
        let docs = store.list_documents().unwrap();
        assert_eq!(docs.len(), 1);
        assert_eq!(docs[0].id, doc_id);
        assert_eq!(docs[0].format, "md");
        assert!(docs[0].enabled);
        assert_eq!(docs[0].chunk_count as usize, ids.len());

        // Disabled docs vanish from FTS retrieval but stay listed.
        store.set_document_enabled(doc_id, false).unwrap();
        assert!(store.fts_search("Cargo", 10).unwrap().is_empty());
        assert!(!store.list_documents().unwrap()[0].enabled);
        store.set_document_enabled(doc_id, true).unwrap();
        assert!(!store.fts_search("Cargo", 10).unwrap().is_empty());

        // Delete cascades chunks (+FTS via trigger) and is not idempotent.
        store.delete_document(doc_id).unwrap();
        assert!(store.list_documents().unwrap().is_empty());
        assert!(store.get_chunk(ids[0]).unwrap().is_none());
        assert!(store.fts_search("Cargo", 10).unwrap().is_empty());
        // The EXISTS filter in fts_search would hide orphaned FTS rows, so
        // verify index/content consistency directly (panel R1 #7).
        store
            .conn
            .execute_batch("INSERT INTO chunks_fts(chunks_fts) VALUES('integrity-check')")
            .unwrap();
        assert!(matches!(
            store.delete_document(doc_id),
            Err(StoreError::DocumentNotFound(_))
        ));
        assert!(matches!(
            store.set_document_enabled(doc_id, true),
            Err(StoreError::DocumentNotFound(_))
        ));
    }

    #[test]
    fn disabled_document_excluded_from_vector_search() {
        let (store, doc_id, ids) = sample_store();
        for id in &ids {
            store.set_embedding(*id, "m", &[1.0, 0.0]).unwrap();
        }
        assert_eq!(
            store
                .exact_vector_search(&[1.0, 0.0], "m", 10)
                .unwrap()
                .len(),
            ids.len()
        );
        store.set_document_enabled(doc_id, false).unwrap();
        assert!(store
            .exact_vector_search(&[1.0, 0.0], "m", 10)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn pre_p7_database_migrates_enabled_column() {
        // Build a legacy DB with the pre-P7 documents schema (no `enabled`).
        let path = std::env::temp_dir().join(format!(
            "inf-rag-legacy-{}-{}.sqlite",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        {
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch(
                "CREATE TABLE documents (
                     id INTEGER PRIMARY KEY, title TEXT NOT NULL,
                     source_path TEXT NOT NULL, format TEXT NOT NULL,
                     sha256 TEXT NOT NULL);",
            )
            .unwrap();
            conn.execute(
                "INSERT INTO documents(title, source_path, format, sha256) VALUES ('Old', 'old.md', 'md', 'sha-old')",
                [],
            )
            .unwrap();
        }
        let store = RagStore::open(&path).unwrap();
        let docs = store.list_documents().unwrap();
        assert_eq!(docs.len(), 1);
        assert!(docs[0].enabled, "legacy rows default to enabled");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn fts_search_sanitises_raw_syntax_and_ands_terms() {
        let (store, _doc_id, ids) = sample_store();
        // Raw FTS5 syntax characters are dropped, never an error.
        assert!(store.fts_search("C++", 10).is_ok());
        assert!(store.fts_search("\"unbalanced", 10).is_ok());
        assert!(store.fts_search("!!! ???", 10).unwrap().is_empty());
        // Multi-term AND: chunk 1 contains both "Cargo" and "Rust".
        let hits = store.fts_search("Cargo Rust", 10).unwrap();
        assert!(!hits.is_empty());
        assert_eq!(hits[0].0, ids[1]);
        // No single chunk contains both terms -> empty (AND, not OR).
        assert!(store.fts_search("systems Cargo", 10).unwrap().is_empty());
        // Absent term -> empty.
        assert!(store
            .fts_search("Cargo nonexistentterm", 10)
            .unwrap()
            .is_empty());
        // Punctuation between terms is dropped, terms still extracted.
        let hits = store.fts_search("Cargo, Rust!", 10).unwrap();
        assert_eq!(hits[0].0, ids[1]);
    }

    #[test]
    fn fts_search_drops_underscore_only_terms() {
        let store = RagStore::open_in_memory().unwrap();
        let draft = ChunkDraft {
            heading_path: String::new(),
            text: "foo bar baz".to_string(),
            contextual_text: "foo bar baz".to_string(),
        };
        store
            .insert_document("T", "t.txt", "txt", "sha", &[draft])
            .unwrap();
        // Underscore-only terms are dropped; with none left, Ok(empty).
        assert!(store.fts_search("_", 10).unwrap().is_empty());
        assert!(store.fts_search("___", 10).unwrap().is_empty());
        assert!(store.fts_search("_ __", 10).unwrap().is_empty());
        // Underscore token dropped, real term kept and still finds docs.
        let hits = store.fts_search("_ foo", 10).unwrap();
        assert_eq!(hits.len(), 1);
        let hits = store.fts_search("___ foo", 10).unwrap();
        assert_eq!(hits.len(), 1);
        // Underscores inside a term with alphanumerics are kept.
        assert!(store.fts_search("_foo", 10).is_ok());
    }

    #[test]
    fn exact_vector_search_skips_malformed_blob_row() {
        let store = RagStore::open_in_memory().unwrap();
        let draft = |text: &str| ChunkDraft {
            heading_path: String::new(),
            text: text.to_string(),
            contextual_text: text.to_string(),
        };
        let doc_id = store
            .insert_document("T", "t.txt", "txt", "sha", &[draft("bad"), draft("good")])
            .unwrap();
        let chunks = store.chunks_for_doc(doc_id).unwrap();
        store.set_embedding(chunks[0].id, "m", &[1.0, 0.0]).unwrap();
        store.set_embedding(chunks[1].id, "m", &[1.0, 0.0]).unwrap();
        // Corrupt the first row's blob to a non-multiple-of-4 length
        // (simulating on-disk corruption); dims column still says 2.
        store
            .conn
            .execute(
                "UPDATE chunks SET embedding = X'0102030405' WHERE id = ?1",
                params![chunks[0].id],
            )
            .unwrap();
        // The scan must skip the malformed row, not abort.
        let hits = store.exact_vector_search(&[1.0, 0.0], "m", 10).unwrap();
        assert_eq!(hits.len(), 1, "{hits:?}");
        assert_eq!(hits[0].0, chunks[1].id);
    }

    #[test]
    fn exact_vector_search_ranking_model_filter_and_manifest() {
        let (store, _doc_id, ids) = sample_store();
        assert_eq!(ids.len(), 2);
        store.set_embedding(ids[0], "model-a", &[1.0, 0.0]).unwrap();
        store.set_embedding(ids[1], "model-a", &[0.0, 1.0]).unwrap();
        // A chunk under a different model must not leak into model-a search.
        store.set_embedding(ids[1], "model-b", &[1.0, 0.0]).unwrap();

        // Manifest records the first model/dims only.
        assert_eq!(
            store.get_manifest("embedding_model").unwrap().as_deref(),
            Some("model-a")
        );
        assert_eq!(
            store.get_manifest("embedding_dims").unwrap().as_deref(),
            Some("2")
        );

        let hits = store
            .exact_vector_search(&[1.0, 0.0], "model-a", 10)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, ids[0]);
        assert!((hits[0].1 - 1.0).abs() < 1e-6);

        let hits = store
            .exact_vector_search(&[1.0, 0.0], "model-b", 10)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, ids[1]);

        // Embedding round-trips through get_chunk as decoded f32.
        let chunk = store.get_chunk(ids[0]).unwrap().unwrap();
        assert_eq!(chunk.embedding, Some(vec![1.0, 0.0]));
        assert_eq!(chunk.embedding_model.as_deref(), Some("model-a"));
    }

    #[test]
    fn exact_vector_search_ranking_and_zero_norm_skip() {
        let store = RagStore::open_in_memory().unwrap();
        let draft = |text: &str| ChunkDraft {
            heading_path: String::new(),
            text: text.to_string(),
            contextual_text: text.to_string(),
        };
        let doc_id = store
            .insert_document(
                "T",
                "t.txt",
                "txt",
                "sha",
                &[draft("near"), draft("far"), draft("zero")],
            )
            .unwrap();
        let chunks = store.chunks_for_doc(doc_id).unwrap();
        store.set_embedding(chunks[0].id, "m", &[1.0, 0.1]).unwrap();
        store
            .set_embedding(chunks[1].id, "m", &[-1.0, 0.0])
            .unwrap();
        store.set_embedding(chunks[2].id, "m", &[0.0, 0.0]).unwrap();

        let hits = store.exact_vector_search(&[1.0, 0.0], "m", 10).unwrap();
        assert_eq!(hits.len(), 2, "zero-norm vector must be skipped: {hits:?}");
        assert_eq!(hits[0].0, chunks[0].id);
        assert_eq!(hits[1].0, chunks[1].id);
        assert!(hits[0].1 > hits[1].1);
        // Dims mismatch filters everything out.
        assert!(store
            .exact_vector_search(&[1.0, 0.0, 0.0], "m", 10)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn has_document_with_sha256_and_document_title() {
        let store = RagStore::open_in_memory().unwrap();
        assert!(!store.has_document_with_sha256("abc123").unwrap());
        let draft = ChunkDraft {
            heading_path: String::new(),
            text: "hello".to_string(),
            contextual_text: "hello".to_string(),
        };
        let doc_id = store
            .insert_document("My Title", "t.txt", "txt", "abc123", &[draft])
            .unwrap();
        assert!(store.has_document_with_sha256("abc123").unwrap());
        assert!(!store.has_document_with_sha256("xyz789").unwrap());
        assert_eq!(
            store.document_title(doc_id).unwrap().as_deref(),
            Some("My Title")
        );
        assert_eq!(store.document_title(999_999).unwrap(), None);
    }

    #[test]
    fn document_id_by_source_path_lookup() {
        let (store, doc_id, _ids) = sample_store();
        assert_eq!(
            store.document_id_by_source_path("guide.md").unwrap(),
            Some(doc_id)
        );
        assert_eq!(store.document_id_by_source_path("nope.md").unwrap(), None);
        assert_eq!(store.document_id_by_source_path("").unwrap(), None);
    }

    fn document_count(store: &RagStore) -> i64 {
        store
            .conn
            .query_row("SELECT COUNT(*) FROM documents", [], |row| row.get(0))
            .unwrap()
    }

    fn draft(text: &str) -> ChunkDraft {
        ChunkDraft {
            heading_path: String::new(),
            text: text.to_string(),
            contextual_text: text.to_string(),
        }
    }

    #[test]
    fn insert_with_embeddings_roundtrip_and_manifest() {
        let mut store = RagStore::open_in_memory().unwrap();
        let doc_id = store
            .insert_document_with_embeddings(
                "T",
                "t.txt",
                "txt",
                "sha1",
                &[draft("one"), draft("two")],
                "model-m",
                &[vec![1.0, 0.0], vec![0.0, 1.0]],
                "max_chars=1400;overlap_chars=180",
            )
            .unwrap();
        let chunks = store.chunks_for_doc(doc_id).unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].embedding, Some(vec![1.0, 0.0]));
        assert_eq!(chunks[1].embedding, Some(vec![0.0, 1.0]));
        assert_eq!(chunks[0].embedding_model.as_deref(), Some("model-m"));
        assert_eq!(
            store.get_manifest("embedding_model").unwrap().as_deref(),
            Some("model-m")
        );
        assert_eq!(
            store.get_manifest("embedding_dims").unwrap().as_deref(),
            Some("2")
        );
        assert_eq!(
            store.get_manifest("chunker").unwrap().as_deref(),
            Some("max_chars=1400;overlap_chars=180")
        );
        // Vector search sees the atomically inserted embeddings.
        let hits = store
            .exact_vector_search(&[1.0, 0.0], "model-m", 10)
            .unwrap();
        assert_eq!(hits[0].0, chunks[0].id);
    }

    #[test]
    fn insert_with_embeddings_length_mismatch_writes_nothing() {
        let mut store = RagStore::open_in_memory().unwrap();
        let before = document_count(&store);
        let result = store.insert_document_with_embeddings(
            "T",
            "t.txt",
            "txt",
            "sha-mismatch",
            &[draft("one"), draft("two")],
            "model-m",
            &[vec![1.0, 0.0]],
            "max_chars=1400;overlap_chars=180",
        );
        assert!(matches!(
            result,
            Err(StoreError::EmbeddingCountMismatch {
                chunks: 2,
                embeddings: 1
            })
        ));
        assert!(!store.has_document_with_sha256("sha-mismatch").unwrap());
        assert_eq!(document_count(&store), before);
        assert_eq!(store.get_manifest("embedding_model").unwrap(), None);
        // Atomicity: the chunker manifest entry is absent too.
        assert_eq!(store.get_manifest("chunker").unwrap(), None);
    }

    #[test]
    fn insert_with_embeddings_dims_mismatch_writes_nothing() {
        let mut store = RagStore::open_in_memory().unwrap();
        let before = document_count(&store);
        let result = store.insert_document_with_embeddings(
            "T",
            "t.txt",
            "txt",
            "sha-dims",
            &[draft("one"), draft("two")],
            "model-m",
            &[vec![1.0, 0.0], vec![1.0, 0.0, 0.0]],
            "max_chars=1400;overlap_chars=180",
        );
        assert!(matches!(result, Err(StoreError::EmbeddingDimsMismatch)));
        assert!(!store.has_document_with_sha256("sha-dims").unwrap());
        assert_eq!(document_count(&store), before);
        // Empty embedding also rejected with no writes.
        let result = store.insert_document_with_embeddings(
            "T",
            "t.txt",
            "txt",
            "sha-empty",
            &[draft("one")],
            "model-m",
            &[vec![]],
            "max_chars=1400;overlap_chars=180",
        );
        assert!(matches!(result, Err(StoreError::EmptyVector)));
        assert!(!store.has_document_with_sha256("sha-empty").unwrap());
        assert_eq!(document_count(&store), before);
    }

    #[test]
    fn manifest_roundtrip_and_embedding_validation() {
        let (store, _doc_id, ids) = sample_store();
        store.set_manifest("corpus_sha256", "abc123").unwrap();
        assert_eq!(
            store.get_manifest("corpus_sha256").unwrap().as_deref(),
            Some("abc123")
        );
        store.set_manifest("corpus_sha256", "def456").unwrap();
        assert_eq!(
            store.get_manifest("corpus_sha256").unwrap().as_deref(),
            Some("def456")
        );
        assert_eq!(store.get_manifest("missing").unwrap(), None);

        assert!(matches!(
            store.set_embedding(ids[0], "m", &[]),
            Err(StoreError::EmptyVector)
        ));
        assert!(matches!(
            store.set_embedding(999_999, "m", &[1.0]),
            Err(StoreError::ChunkNotFound(_))
        ));
    }
}
