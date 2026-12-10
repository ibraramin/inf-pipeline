//! Desktop core state (ADR 0005): engines in-process, one RAG store behind
//! a mutex, one app SQLite database, per-request cancel flags.
//!
//! Path resolution is dev-checkout-first for P7 (env overrides win):
//! `INF_WORKSPACE_ROOT`, `INF_MODELS_DIR`, `INF_RAG_DB`, `INF_APP_DB`.
//! Packaged-app data-dir resolution lands with P9 packaging.

use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use inf_engine::{Qwen3Engine, RerankIds, TokenizerAdapter, RERANK_DEFAULT_INSTRUCTION};
use inf_rag::{
    answer_with_citations, breadcrumb, chunk_doc, hybrid_search, ingest_path, AbstainReason,
    AnswerOutcome, ChunkerConfig, CitationGenerator, HybridHit, RagStore, RetrievedChunk,
};
use inf_server::bridge::{AnswerDto, CitationDto, DocumentDto, InspectorHitDto, ModelDto};
use inf_server::engine::{Engine, GenEvent, GenRequest, RealEngine};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::persistence::AppDb;

/// Same query instruction the CLI uses for search/ask (kept identical so
/// desktop retrieval matches the evaluated P6 configuration).
pub const SEARCH_DEFAULT_INSTRUCTION: &str =
    "Given a web search query, retrieve relevant passages that answer the query";

pub const CHAT_MODEL_ID: &str = "Qwen3.5-0.8B-Q4_K_M";
pub const EMBEDDING_MODEL_FILE: &str = "Qwen3-Embedding-0.6B-Q8_0.gguf";
pub const RERANKER_MODEL_FILE: &str = "Qwen3-Reranker-0.6B-Q8_0.gguf";
pub const TOKENIZER_FILE: &str = "Qwen3.5-0.8B-tokenizer.json";

#[derive(Debug, Clone)]
pub struct Paths {
    pub models_dir: PathBuf,
    pub rag_db: PathBuf,
    pub app_db: PathBuf,
    /// ADR 0005 root containment for ingested documents: canonical paths
    /// must stay under this root (default `$HOME`, override
    /// `INF_DOCUMENTS_ROOT`).
    pub documents_root: PathBuf,
}

impl Paths {
    pub fn resolve() -> Self {
        let root = std::env::var_os("INF_WORKSPACE_ROOT")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("../../..")
                    .canonicalize()
                    .unwrap_or_else(|_| PathBuf::from("."))
            });
        let models_dir = std::env::var_os("INF_MODELS_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| root.join("models"));
        let data_dir = root.join("apps/desktop/.data");
        let rag_db = std::env::var_os("INF_RAG_DB")
            .map(PathBuf::from)
            .unwrap_or_else(|| data_dir.join("rag.sqlite"));
        let app_db = std::env::var_os("INF_APP_DB")
            .map(PathBuf::from)
            .unwrap_or_else(|| data_dir.join("app.sqlite"));
        let documents_root = std::env::var_os("INF_DOCUMENTS_ROOT")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(PathBuf::from))
            .unwrap_or_else(|| root.clone());
        Self {
            models_dir,
            rag_db,
            app_db,
            documents_root,
        }
    }

    pub fn chat_model(&self) -> PathBuf {
        self.models_dir.join(format!("{CHAT_MODEL_ID}.gguf"))
    }
    pub fn embedding_model(&self) -> PathBuf {
        self.models_dir.join(EMBEDDING_MODEL_FILE)
    }
    pub fn reranker_model(&self) -> PathBuf {
        self.models_dir.join(RERANKER_MODEL_FILE)
    }
    pub fn tokenizer(&self) -> PathBuf {
        self.models_dir.join(TOKENIZER_FILE)
    }
    pub fn manifest(&self) -> PathBuf {
        self.models_dir.join("manifest.json")
    }
}

pub struct EmbedHandle {
    pub engine: Qwen3Engine,
    pub tokenizer: TokenizerAdapter,
    pub model_id: String,
}

#[derive(Default)]
struct Engines {
    chat: Option<Arc<RealEngine>>,
    embed: Option<Arc<EmbedHandle>>,
    reranker: Option<Arc<Qwen3Engine>>,
    rerank_ids: Option<RerankIds>,
}

struct Inner {
    paths: Paths,
    engines: Mutex<Engines>,
    store: Mutex<Option<RagStore>>,
    appdb: Mutex<AppDb>,
    cancels: Mutex<HashMap<String, Arc<AtomicBool>>>,
}

#[derive(Clone)]
pub struct AppState {
    inner: Arc<Inner>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IngestOutcomeDto {
    /// `"inserted"` or `"duplicate"`.
    pub status: String,
    pub document_id: Option<i64>,
    pub title: String,
    pub chunks: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChunkPreviewDto {
    pub ordinal: usize,
    pub heading_path: String,
    pub text: String,
}

/// Extension gate for the documents manager (ADR 0019: MD/TXT/HTML only).
pub fn validate_ingest_extension(path: &Path) -> Result<(), String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "md" | "markdown" | "txt" | "html" | "htm" => Ok(()),
        "pdf" | "docx" | "doc" => Err(format!(
            "{}: PDF/DOCX ingestion is deferred (ADR 0019); Markdown, Text and HTML are supported",
            path.display()
        )),
        other => Err(format!(
            "{}: unsupported format {other:?} (Markdown, Text and HTML only)",
            path.display()
        )),
    }
}

/// Canonicalize `path`, apply the MD/TXT/HTML extension gate, and require
/// containment under `root` (ADR 0005: paths validated against configured
/// roots; canonicalization also defeats symlink escapes). Returns the
/// canonical path to actually read.
pub fn validate_ingest_path(path: &Path, root: &Path) -> Result<PathBuf, String> {
    let canon = path
        .canonicalize()
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    validate_ingest_extension(&canon)?;
    // Fail closed: a missing/unreadable root must not silently widen the gate.
    let root_canon = root
        .canonicalize()
        .map_err(|e| format!("documents root {}: {e}", root.display()))?;
    if !canon.starts_with(&root_canon) {
        return Err(format!(
            "{}: outside the documents root {} — pick files from inside your home folder through the dialog, or set INF_DOCUMENTS_ROOT (ADR 0005)",
            path.display(),
            root_canon.display()
        ));
    }
    Ok(canon)
}

pub fn abstain_reason_str(reason: AbstainReason) -> &'static str {
    match reason {
        AbstainReason::NoSources => "no_sources",
        AbstainReason::LowRelevance => "low_relevance",
        AbstainReason::NoValidCitations => "no_valid_citations",
        AbstainReason::ModelAbstained => "model_abstained",
    }
}

pub fn embedding_model_id(path: &Path) -> String {
    path.file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string())
}

fn hit_to_dto(
    hit: &HybridHit,
    chunk_text: &str,
    heading_path: &str,
    document_id: i64,
    title: &str,
) -> InspectorHitDto {
    InspectorHitDto {
        chunk_id: hit.chunk_id,
        document_id,
        breadcrumb: breadcrumb(title, heading_path),
        heading_path: heading_path.to_string(),
        text: chunk_text.to_string(),
        rrf_score: hit.rrf_score,
        fts_rank: hit.fts_rank,
        vector_rank: hit.vector_rank,
        vector_score: hit.vector_score,
        rerank_score: hit.rerank_score,
    }
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

/// Blocking citation generator over the chat engine (collects GenEvents).
struct EngineGenerator {
    engine: Arc<RealEngine>,
}

impl CitationGenerator for EngineGenerator {
    fn generate(&self, prompt: &str) -> Result<String, String> {
        let (tx, mut rx) = tokio::sync::mpsc::channel(64);
        let engine = Arc::clone(&self.engine);
        let req = GenRequest {
            messages: vec![inf_server::engine::ChatMsg {
                role: "user".into(),
                content: prompt.to_string(),
            }],
            max_tokens: 512,
            temperature: None,
            top_p: None,
            seed: Some(42),
        };
        let handle =
            std::thread::spawn(move || engine.generate(req, Arc::new(AtomicBool::new(false)), tx));
        let mut out = String::new();
        while let Some(event) = rx.blocking_recv() {
            if let GenEvent::Token(text) = event {
                out.push_str(&text);
            }
        }
        handle
            .join()
            .map_err(|_| "generation thread panicked".to_string())?
            .map_err(|e| e.to_string())?;
        Ok(out)
    }
}

impl AppState {
    pub fn new(paths: Paths) -> Result<Self, String> {
        let appdb = AppDb::open(&paths.app_db)?;
        Ok(Self {
            inner: Arc::new(Inner {
                paths,
                engines: Mutex::new(Engines::default()),
                store: Mutex::new(None),
                appdb: Mutex::new(appdb),
                cancels: Mutex::new(HashMap::new()),
            }),
        })
    }

    pub fn with_appdb<R>(&self, f: impl FnOnce(&AppDb) -> Result<R, String>) -> Result<R, String> {
        let db = self.inner.appdb.lock().map_err(|e| e.to_string())?;
        f(&db)
    }

    fn with_store<R>(&self, f: impl FnOnce(&RagStore) -> Result<R, String>) -> Result<R, String> {
        let mut guard = self.inner.store.lock().map_err(|e| e.to_string())?;
        if guard.is_none() {
            *guard = Some(RagStore::open(&self.inner.paths.rag_db).map_err(|e| e.to_string())?);
        }
        f(guard.as_ref().expect("store just opened"))
    }

    fn with_store_mut<R>(
        &self,
        f: impl FnOnce(&mut RagStore) -> Result<R, String>,
    ) -> Result<R, String> {
        let mut guard = self.inner.store.lock().map_err(|e| e.to_string())?;
        if guard.is_none() {
            *guard = Some(RagStore::open(&self.inner.paths.rag_db).map_err(|e| e.to_string())?);
        }
        f(guard.as_mut().expect("store just opened"))
    }

    pub fn ensure_chat(&self) -> Result<Arc<RealEngine>, String> {
        let mut engines = self.inner.engines.lock().map_err(|e| e.to_string())?;
        if let Some(chat) = &engines.chat {
            return Ok(Arc::clone(chat));
        }
        let engine = RealEngine::load(
            &self.inner.paths.chat_model(),
            &self.inner.paths.tokenizer(),
            CHAT_MODEL_ID.to_string(),
        )?;
        let arc = Arc::new(engine);
        engines.chat = Some(Arc::clone(&arc));
        Ok(arc)
    }

    pub fn ensure_embed(&self) -> Result<Arc<EmbedHandle>, String> {
        let mut engines = self.inner.engines.lock().map_err(|e| e.to_string())?;
        if let Some(embed) = &engines.embed {
            return Ok(Arc::clone(embed));
        }
        let path = self.inner.paths.embedding_model();
        let engine =
            Qwen3Engine::load(&path).map_err(|e| format!("cannot load {}: {e}", path.display()))?;
        let tokenizer = TokenizerAdapter::from_file(self.inner.paths.tokenizer())
            .map_err(|e| format!("cannot load tokenizer: {e}"))?;
        let arc = Arc::new(EmbedHandle {
            engine,
            model_id: embedding_model_id(&path),
            tokenizer,
        });
        engines.embed = Some(Arc::clone(&arc));
        Ok(arc)
    }

    fn ensure_reranker(&self, tokenizer: &TokenizerAdapter) -> Result<Arc<Qwen3Engine>, String> {
        let mut engines = self.inner.engines.lock().map_err(|e| e.to_string())?;
        if let Some(r) = &engines.reranker {
            return Ok(Arc::clone(r));
        }
        let path = self.inner.paths.reranker_model();
        let engine =
            Qwen3Engine::load(&path).map_err(|e| format!("cannot load {}: {e}", path.display()))?;
        let ids = RerankIds::from_tokenizer(tokenizer).map_err(|e| e.to_string())?;
        engines.rerank_ids = Some(ids);
        let arc = Arc::new(engine);
        engines.reranker = Some(Arc::clone(&arc));
        Ok(arc)
    }

    // -- cancel registry ----------------------------------------------------

    pub fn register_cancel(&self, request_id: &str) -> Arc<AtomicBool> {
        let flag = Arc::new(AtomicBool::new(false));
        self.inner
            .cancels
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(request_id.to_string(), Arc::clone(&flag));
        flag
    }

    pub fn cancel(&self, request_id: &str) -> Result<(), String> {
        let map = self.inner.cancels.lock().unwrap_or_else(|p| p.into_inner());
        match map.get(request_id) {
            Some(flag) => {
                flag.store(true, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            None => Err(format!("cancel: unknown request_id {request_id:?}")),
        }
    }

    pub fn unregister_cancel(&self, request_id: &str) {
        self.inner
            .cancels
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(request_id);
    }

    // -- retrieval ----------------------------------------------------------

    /// Hybrid retrieval (+ optional cross-encoder rerank by score-sort;
    /// the CLI's MMR path remains canonical for eval). Returns both the
    /// materialised chunks (for answering) and inspector DTOs.
    pub fn retrieve_raw(
        &self,
        query: &str,
        limit: usize,
        rerank: bool,
    ) -> Result<(Vec<RetrievedChunk>, Vec<InspectorHitDto>), String> {
        if limit == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let embed = self.ensure_embed()?;
        let query_embedding = embed
            .engine
            .embed_query(&embed.tokenizer, SEARCH_DEFAULT_INSTRUCTION, query)
            .map_err(|e| format!("embedding failed: {e}"))?;
        let reranker = if rerank {
            Some(self.ensure_reranker(&embed.tokenizer)?)
        } else {
            None
        };
        let rerank_ids = if rerank {
            self.inner
                .engines
                .lock()
                .map_err(|e| e.to_string())?
                .rerank_ids
        } else {
            None
        };
        let model_id = embed.model_id.clone();
        self.with_store(|store| {
            // Fail fast on a mixed-model database (mirrors the CLI guard).
            if let Some(existing) = store.get_manifest("embedding_model").map_err(|e| e.to_string())? {
                if existing != model_id {
                    return Err(format!(
                        "database was embedded with {existing:?}; this build embeds with {model_id:?} (re-ingest to switch)"
                    ));
                }
            }
            let pool = if reranker.is_some() { 30usize.max(limit) } else { limit };
            let mut hits = hybrid_search(store, query, &query_embedding, &model_id, 50, 50, pool)
                .map_err(|e| e.to_string())?;
            if let (Some(reranker), Some(ids)) = (&reranker, &rerank_ids) {
                for hit in &mut hits {
                    let chunk = store
                        .get_chunk(hit.chunk_id)
                        .map_err(|e| e.to_string())?
                        .ok_or_else(|| format!("chunk {} not found", hit.chunk_id))?;
                    let score = reranker
                        .rerank_with_ids(&embed.tokenizer, ids, RERANK_DEFAULT_INSTRUCTION, query, &chunk.text)
                        .map_err(|e| format!("reranking failed: {e}"))?;
                    hit.rerank_score = Some(score);
                }
                hits.sort_by(|a, b| {
                    b.rerank_score
                        .partial_cmp(&a.rerank_score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.chunk_id.cmp(&b.chunk_id))
                });
                hits.truncate(limit);
            }
            let mut retrieved = Vec::with_capacity(hits.len());
            let mut dtos = Vec::with_capacity(hits.len());
            for hit in &hits {
                let chunk = store
                    .get_chunk(hit.chunk_id)
                    .map_err(|e| e.to_string())?
                    .ok_or_else(|| format!("chunk {} not found", hit.chunk_id))?;
                let title = store
                    .document_title(chunk.doc_id)
                    .map_err(|e| e.to_string())?
                    .unwrap_or_default();
                dtos.push(hit_to_dto(hit, &chunk.text, &chunk.heading_path, chunk.doc_id, &title));
                retrieved.push(RetrievedChunk {
                    chunk_id: chunk.id,
                    title,
                    heading_path: chunk.heading_path.clone(),
                    text: chunk.text.clone(),
                    vector_score: hit.vector_score,
                });
            }
            Ok((retrieved, dtos))
        })
    }

    pub fn ask(&self, query: &str, limit: usize, rerank: bool) -> Result<AnswerDto, String> {
        if limit == 0 {
            return Ok(AnswerDto {
                outcome: "abstained".into(),
                text: String::new(),
                citations: Vec::new(),
                dropped_sentences: 0,
                abstain_reason: Some("no_sources".into()),
            });
        }
        let (retrieved, hit_dtos) = self.retrieve_raw(query, limit, rerank)?;
        if retrieved.is_empty() {
            return Ok(AnswerDto {
                outcome: "abstained".into(),
                text: String::new(),
                citations: Vec::new(),
                dropped_sentences: 0,
                abstain_reason: Some("no_sources".into()),
            });
        }
        let chat = self.ensure_chat()?;
        let gen = EngineGenerator { engine: chat };
        match answer_with_citations(&gen, query, &retrieved)? {
            AnswerOutcome::Answered {
                text,
                citations,
                dropped_sentences,
            } => Ok(AnswerDto {
                outcome: "answered".into(),
                text,
                citations: citations
                    .into_iter()
                    .map(|(chunk_id, quote)| {
                        let hit = hit_dtos.iter().find(|h| h.chunk_id == chunk_id);
                        CitationDto {
                            breadcrumb: hit.map(|h| h.breadcrumb.clone()).unwrap_or_else(|| {
                                retrieved
                                    .iter()
                                    .find(|c| c.chunk_id == chunk_id)
                                    .map(|c| breadcrumb(&c.title, &c.heading_path))
                                    .unwrap_or_default()
                            }),
                            document_id: hit.map(|h| h.document_id).unwrap_or(0),
                            text: hit.map(|h| h.text.clone()).unwrap_or_default(),
                            chunk_id,
                            quote,
                        }
                    })
                    .collect(),
                dropped_sentences,
                abstain_reason: None,
            }),
            AnswerOutcome::Abstained { reason } => Ok(AnswerDto {
                outcome: "abstained".into(),
                text: String::new(),
                citations: Vec::new(),
                dropped_sentences: 0,
                abstain_reason: Some(abstain_reason_str(reason).into()),
            }),
        }
    }

    // -- documents ----------------------------------------------------------

    pub fn list_documents(&self) -> Result<Vec<DocumentDto>, String> {
        self.with_store(|store| {
            store
                .list_documents()
                .map(|docs| {
                    docs.into_iter()
                        .map(|d| DocumentDto {
                            id: d.id,
                            title: d.title,
                            source_path: d.source_path,
                            format: d.format,
                            sha256: d.sha256,
                            enabled: d.enabled,
                            chunk_count: d.chunk_count,
                        })
                        .collect()
                })
                .map_err(|e| e.to_string())
        })
    }

    pub fn document_chunks(&self, document_id: i64) -> Result<Vec<ChunkPreviewDto>, String> {
        self.with_store(|store| {
            store
                .chunks_for_doc(document_id)
                .map(|chunks| {
                    chunks
                        .into_iter()
                        .map(|c| ChunkPreviewDto {
                            ordinal: c.ordinal,
                            heading_path: c.heading_path,
                            text: c.text,
                        })
                        .collect()
                })
                .map_err(|e| e.to_string())
        })
    }

    pub fn delete_document(&self, document_id: i64) -> Result<(), String> {
        self.with_store(|store| {
            store
                .delete_document(document_id)
                .map_err(|e| e.to_string())
        })
    }

    pub fn set_document_enabled(&self, document_id: i64, enabled: bool) -> Result<(), String> {
        self.with_store(|store| {
            store
                .set_document_enabled(document_id, enabled)
                .map_err(|e| e.to_string())
        })
    }

    pub fn ingest(
        &self,
        path_str: &str,
        progress: &dyn Fn(&str, &str, Option<u8>),
    ) -> Result<IngestOutcomeDto, String> {
        let path_buf = validate_ingest_path(Path::new(path_str), &self.inner.paths.documents_root)?;
        let path = path_buf.as_path();
        progress("parse", path_str, Some(5));
        let doc = ingest_path(path).map_err(|e| format!("error {}: {e}", path.display()))?;
        let config = ChunkerConfig::default();
        let chunker_str = format!(
            "max_chars={};overlap_chars={}",
            config.max_chars, config.overlap_chars
        );
        let chunks = chunk_doc(&doc, &config);
        progress(
            "chunk",
            &format!("split into {} chunks", chunks.len()),
            Some(20),
        );
        // Duplicate check before any embedding work (mirrors the CLI).
        let dup = self.with_store(|store| {
            store
                .has_document_with_sha256(&doc.source_sha256)
                .map_err(|e| e.to_string())
        })?;
        if dup {
            progress("done", "already ingested (duplicate file)", Some(100));
            return Ok(IngestOutcomeDto {
                status: "duplicate".into(),
                document_id: None,
                title: doc.title.clone(),
                chunks: chunks.len(),
            });
        }
        let embed = self.ensure_embed()?;
        // One embedding model + one chunker per database (CLI compat gate).
        self.with_store(|store| {
            let existing_model = store.get_manifest("embedding_model").map_err(|e| e.to_string())?;
            let existing_chunker = store.get_manifest("chunker").map_err(|e| e.to_string())?;
            if let Some(m) = &existing_model {
                if *m != embed.model_id {
                    return Err(format!(
                        "database was embedded with {m:?}; this build embeds with {:?} (use a fresh database to switch)",
                        embed.model_id
                    ));
                }
            }
            if let Some(c) = &existing_chunker {
                if *c != chunker_str {
                    return Err(format!(
                        "database chunker is {c:?}; this build uses {chunker_str:?} (use a fresh database to switch)"
                    ));
                }
            }
            Ok(())
        })?;
        progress("embed", "embedding chunks", Some(10));
        let mut embeddings = Vec::with_capacity(chunks.len());
        for (i, draft) in chunks.iter().enumerate() {
            let vector = embed
                .engine
                .embed_text(&embed.tokenizer, &draft.contextual_text)
                .map_err(|e| format!("embedding failed: {e}"))?;
            embeddings.push(vector);
            if !chunks.is_empty() {
                let pct = 10 + (90 * (i + 1) / chunks.len()) as u8;
                progress(
                    "embed",
                    &format!("embedded {}/{} chunks", i + 1, chunks.len()),
                    Some(pct.min(95)),
                );
            }
        }
        progress("insert", "inserting document", Some(98));
        let model_id = embed.model_id.clone();
        let title = doc.title.clone();
        let source_path = path.display().to_string();
        let format = doc.format.as_str().to_string();
        let sha = doc.source_sha256.clone();
        let n_chunks = chunks.len();
        // Re-check the duplicate inside the insert lock (panel R1 #3):
        // the pre-embed check above is TOCTOU against a concurrent ingest.
        let inserted = self.with_store_mut(|store| {
            if store
                .has_document_with_sha256(&sha)
                .map_err(|e| e.to_string())?
            {
                return Ok(None);
            }
            store
                .insert_document_with_embeddings(
                    &title,
                    &source_path,
                    &format,
                    &sha,
                    &chunks,
                    &model_id,
                    &embeddings,
                    &chunker_str,
                )
                .map(Some)
                .map_err(|e| e.to_string())
        })?;
        let doc_id = match inserted {
            Some(id) => id,
            None => {
                progress("done", "already ingested (duplicate file)", Some(100));
                return Ok(IngestOutcomeDto {
                    status: "duplicate".into(),
                    document_id: None,
                    title,
                    chunks: n_chunks,
                });
            }
        };
        progress("done", "ingested", Some(100));
        Ok(IngestOutcomeDto {
            status: "inserted".into(),
            document_id: Some(doc_id),
            title,
            chunks: n_chunks,
        })
    }

    // -- models -------------------------------------------------------------

    pub fn list_models(&self, verify: bool) -> Result<Vec<ModelDto>, String> {
        let manifest_path = self.inner.paths.manifest();
        let raw = std::fs::read_to_string(&manifest_path)
            .map_err(|e| format!("cannot read {}: {e}", manifest_path.display()))?;
        let manifest: serde_json::Value =
            serde_json::from_str(&raw).map_err(|e| format!("manifest parse: {e}"))?;
        let entries = manifest
            .get("models")
            .and_then(|m| m.as_array())
            .ok_or("manifest has no models array")?;
        let mut out = Vec::with_capacity(entries.len());
        for entry in entries {
            let id = entry
                .get("id")
                .and_then(|v| v.as_str())
                .unwrap_or("?")
                .to_string();
            let file_name = entry
                .get("file")
                .and_then(|v| v.as_str())
                .unwrap_or("?")
                .to_string();
            // ADR 0005: manifest paths must stay inside the models root.
            let rel = Path::new(&file_name);
            let unsafe_name = rel.components().any(|c| {
                matches!(
                    c,
                    std::path::Component::ParentDir
                        | std::path::Component::RootDir
                        | std::path::Component::Prefix(_)
                )
            });
            if unsafe_name {
                out.push(ModelDto {
                    id,
                    file_name,
                    present: false,
                    size_bytes: None,
                    verified: if verify { Some(false) } else { None },
                });
                continue;
            }
            let full = self.inner.paths.models_dir.join(&file_name);
            let present = full.is_file();
            let size_bytes = std::fs::metadata(&full)
                .ok()
                .filter(|_| present)
                .map(|m| m.len());
            let verified = if verify && present {
                let pin = entry.get("sha256").and_then(|v| v.as_str());
                match (pin, sha256_file(&full)) {
                    (Some(pin), Ok(actual)) => Some(actual.eq_ignore_ascii_case(pin)),
                    // I/O failure is NOT a hash mismatch: surface it (panel R1 #9).
                    (_, Err(e)) => return Err(e),
                    _ => Some(false),
                }
            } else {
                None
            };
            out.push(ModelDto {
                id,
                file_name,
                present,
                size_bytes,
                verified,
            });
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ingest_extension_gate() {
        assert!(validate_ingest_extension(Path::new("a.md")).is_ok());
        assert!(validate_ingest_extension(Path::new("a.TXT")).is_ok());
        assert!(validate_ingest_extension(Path::new("a.html")).is_ok());
        let pdf = validate_ingest_extension(Path::new("a.pdf")).unwrap_err();
        assert!(pdf.contains("ADR 0019"), "{pdf}");
        assert!(validate_ingest_extension(Path::new("a.bin")).is_err());
    }

    #[test]
    fn ingest_path_root_containment() {
        let base = std::env::temp_dir().join(format!(
            "inf-ingest-gate-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let root = base.join("root");
        let outside = base.join("outside");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(root.join("a.md"), "# hi").unwrap();
        std::fs::write(outside.join("b.md"), "# secret").unwrap();
        std::fs::write(root.join("c.pdf"), "x").unwrap();
        // Inside + allowed extension: passes and canonicalizes.
        assert!(validate_ingest_path(&root.join("a.md"), &root).is_ok());
        // Outside the root: rejected even with an allowed extension.
        let err = validate_ingest_path(&outside.join("b.md"), &root).unwrap_err();
        assert!(err.contains("documents root"), "{err}");
        // PDF inside the root: rejected by the ADR 0019 extension gate.
        assert!(validate_ingest_path(&root.join("c.pdf"), &root).is_err());
        // Symlink inside the root pointing outside: canonicalization wins.
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(outside.join("b.md"), root.join("link.md")).unwrap();
            assert!(validate_ingest_path(&root.join("link.md"), &root).is_err());
        }
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn abstain_reason_mapping_is_stable() {
        assert_eq!(abstain_reason_str(AbstainReason::NoSources), "no_sources");
        assert_eq!(
            abstain_reason_str(AbstainReason::LowRelevance),
            "low_relevance"
        );
        assert_eq!(
            abstain_reason_str(AbstainReason::NoValidCitations),
            "no_valid_citations"
        );
        assert_eq!(
            abstain_reason_str(AbstainReason::ModelAbstained),
            "model_abstained"
        );
    }

    #[test]
    fn model_id_is_file_stem() {
        assert_eq!(
            embedding_model_id(Path::new("/x/Qwen3-Embedding-0.6B-Q8_0.gguf")),
            "Qwen3-Embedding-0.6B-Q8_0"
        );
    }

    #[test]
    fn cancel_registry_semantics() {
        let dir = std::env::temp_dir().join(format!("inf-desktop-test-{}", std::process::id()));
        let paths = Paths {
            models_dir: dir.clone(),
            rag_db: dir.join("rag.sqlite"),
            app_db: dir.join("app.sqlite"),
            documents_root: dir.clone(),
        };
        let state = AppState::new(paths).unwrap();
        assert!(state.cancel("nope").is_err());
        let flag = state.register_cancel("r1");
        state.cancel("r1").unwrap();
        assert!(flag.load(std::sync::atomic::Ordering::Relaxed));
        state.unregister_cancel("r1");
        assert!(state.cancel("r1").is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
