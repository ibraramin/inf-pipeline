//! Desktop core state (ADR 0005): engines in-process, one RAG store behind
//! a mutex, one app SQLite database, per-request cancel flags.
//!
//! Path resolution (P9a precedence, highest first):
//! 1. env overrides (`INF_WORKSPACE_ROOT`, `INF_MODELS_DIR`, `INF_RAG_DB`,
//!    `INF_APP_DB`, `INF_DOCUMENTS_ROOT`, `INF_CONFIG`) — unchanged, always win;
//! 2. a dev checkout (`CARGO_MANIFEST_DIR/../../..`) whose `models/` holds a
//!    `manifest.json` (exact P7/P8 behavior, `bundled_models_dir = None`);
//! 3. a packaged install: bundled models beside the exe (deb `share/` layout
//!    or Tauri `resources/`), writable primary data under the platform data
//!    dir (`$XDG_DATA_HOME/inf-pipeline` etc.);
//! 4. the legacy dev fallback (canonical dev dir or `.`) so dev/tests that
//!    lack a manifest keep working.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::{Arc, Mutex, RwLock};
use std::time::SystemTime;

use inf_config::{Config, Persona, Recipe, ThemePack};
use inf_engine::{
    DType, Gguf, Qwen3Engine, RerankIds, TokenizerAdapter, RERANK_DEFAULT_INSTRUCTION,
};
use inf_rag::{
    answer_with_citations, breadcrumb, chunk_doc, hybrid_search_with_k, ingest_path, AbstainReason,
    AnswerOutcome, ChunkerConfig, CitationGenerator, HybridHit, RagStore, RetrievedChunk,
};
use inf_server::bridge::{
    AnswerDto, CitationDto, ConfigDto, DocumentDto, InspectorHitDto, ModelDto, PersonaDto,
    PersonaListDto, RecipeListDto, ThemePackDto, ThemePackListDto,
};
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
    /// Workspace/dev root (`INF_WORKSPACE_ROOT` or the checkout), used as the
    /// fallback search root for shipped themes/recipes/personas.
    pub root: PathBuf,
    /// Resolved `config.toml` path (`INF_CONFIG` > exe-adjacent > XDG).
    pub config_path: PathBuf,
    /// `true` when an exe-adjacent `config.toml` exists (portable mode).
    pub portable: bool,
    /// Read-only packaged model location (P9a); `None` in dev/env mode.
    /// The writable primary `models_dir` always wins when a file exists
    /// there (the user's repaired/imported copy); this is only a fallback
    /// for reading shipped bundle files.
    pub bundled_models_dir: Option<PathBuf>,
}

/// Exe-adjacent `config.toml`, only when it exists (portable mode trigger).
pub fn portable_config_in(exe_dir: &Path) -> Option<PathBuf> {
    let candidate = exe_dir.join("config.toml");
    candidate.exists().then_some(candidate)
}

/// Resolve the config path; `bool` is portable (exe-adjacent exists).
/// An explicit path (e.g. `INF_CONFIG`) is used as-is but is not labelled
/// portable. Falls back to `config_home/inf-pipeline/config.toml`.
pub fn resolve_config_for(
    explicit: Option<PathBuf>,
    exe_dir: &Path,
    config_home: Option<PathBuf>,
) -> (PathBuf, bool) {
    if let Some(path) = explicit {
        return (path, false);
    }
    if let Some(adjacent) = portable_config_in(exe_dir) {
        return (adjacent, true);
    }
    // Windows: mirror inf-config's `%APPDATA%\InfPipeline\config.toml`
    // fallback (not cfg(windows)-checkable on Linux; kept conservative).
    #[cfg(windows)]
    if let Ok(appdata) = std::env::var("APPDATA") {
        if !appdata.trim().is_empty() {
            return (
                PathBuf::from(appdata)
                    .join("InfPipeline")
                    .join("config.toml"),
                false,
            );
        }
    }
    match config_home {
        Some(home) => (home.join("inf-pipeline").join("config.toml"), false),
        None => (exe_dir.join("config.toml"), false),
    }
}

/// Models dir beside the config in portable mode: env override wins, an
/// absolute config value wins, otherwise relative to the config directory
/// (default `"models"` therefore sits beside `config.toml` when portable).
pub fn portable_models_dir(
    config_dir: &Path,
    models_dir_cfg: &str,
    env_override: Option<PathBuf>,
) -> PathBuf {
    if let Some(env) = env_override {
        return env;
    }
    let cfg_path = Path::new(models_dir_cfg);
    if cfg_path.is_absolute() {
        return cfg_path.to_path_buf();
    }
    config_dir.join(cfg_path)
}

/// Shared startup/reload config parse (panel D1): read the file, parse +
/// validate it, apply the `INF_*` environment overlay, and re-validate —
/// exactly `inf-config::load_effective` semantics for an existing file.
/// Error strings pass through `redact_secrets` (toml errors embed lines).
pub fn parse_cfg_file(path: &Path) -> Result<Config, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut cfg =
        Config::from_toml_str(&text).map_err(|e| inf_config::redact_secrets(&e.to_string()))?;
    cfg.apply_env_with(|key| std::env::var(key).ok());
    cfg.validate()
        .map_err(|e| inf_config::redact_secrets(&e.to_string()))?;
    Ok(cfg)
}

/// `(mtime, len)` stamp of a file, for hot-reload change detection.
fn file_stamp(path: &Path) -> (Option<SystemTime>, Option<u64>) {
    match std::fs::metadata(path) {
        Ok(meta) => (meta.modified().ok(), Some(meta.len())),
        Err(_) => (None, None),
    }
}

/// P8 migration mapping: a legacy settings-KV `theme` of `light`/`dark`
/// carries into `ui.theme` on a freshly created config file.
pub fn migrated_theme_setting(value: Option<&str>) -> Option<String> {
    match value {
        Some(v @ ("light" | "dark")) => Some(v.to_string()),
        _ => None,
    }
}

/// Platform data dir for packaged installs (P9a), pure over its inputs so
/// tests can pin it without touching the real environment.
/// Linux: `$XDG_DATA_HOME/inf-pipeline` else `$HOME/.local/share/inf-pipeline`.
/// Windows: `%LOCALAPPDATA%\InfPipeline` else `%APPDATA%\InfPipeline`.
/// macOS: `$HOME/Library/Application Support/InfPipeline`.
fn platform_data_dir(
    xdg_data: Option<PathBuf>,
    home: Option<PathBuf>,
    _local_appdata: Option<PathBuf>,
    _appdata: Option<PathBuf>,
) -> PathBuf {
    #[cfg(windows)]
    {
        if let Some(dir) = _local_appdata {
            return dir.join("InfPipeline");
        }
        if let Some(dir) = _appdata {
            return dir.join("InfPipeline");
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(home) = home {
            return home
                .join("Library")
                .join("Application Support")
                .join("InfPipeline");
        }
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        if let Some(dir) = xdg_data {
            return dir.join("inf-pipeline");
        }
        if let Some(home) = home {
            return home.join(".local").join("share").join("inf-pipeline");
        }
        PathBuf::from(".local").join("share").join("inf-pipeline")
    }
    #[cfg(any(windows, target_os = "macos"))]
    {
        let _ = (&xdg_data, &home);
        PathBuf::from(".inf-pipeline-data")
    }
}

/// Base layout chosen by [`resolve_base`]: workspace root, writable primary
/// models dir, data dir (rag/app DBs live here unless env-overridden) and
/// the optional read-only bundled models dir.
#[derive(Debug, Clone, PartialEq)]
struct ResolvedBase {
    root: PathBuf,
    models_dir: PathBuf,
    data_dir: PathBuf,
    bundled_models_dir: Option<PathBuf>,
}

/// Packaged candidate dirs relative to the exe dir, in probe order:
/// deb (`../share/inf-pipeline/models`), Tauri resources (both spellings),
/// then exe-adjacent `models`.
fn packaged_candidates(exe_dir: &Path) -> Vec<PathBuf> {
    vec![
        exe_dir.join("../share/inf-pipeline/models"),
        // Linux deb/AppImage installs (Tauri resource_dir layout).
        exe_dir.join("../lib/Inf-Pipeline/resources/models"),
        exe_dir.join("../lib/inf-pipeline/resources/models"),
        exe_dir.join("../lib/Minerva/resources/models"),
        exe_dir.join("../lib/minerva/resources/models"),
        exe_dir.join("resources/models"),
        exe_dir.join("../resources/models"),
        exe_dir.join("models"),
    ]
}

/// Pure-ish base-layout resolver (P9a): env overrides win, then a dev
/// checkout with `models/manifest.json`, then the first packaged layout
/// with a manifest, then the legacy fallback. `dev_root` is the already
/// canonicalized dev candidate (`None` when canonicalization failed);
/// `platform_data` is the packaged writable data dir.
///
/// Portable-mode choice: packaged probing only runs when there is no dev
/// manifest and no `INF_WORKSPACE_ROOT`/`INF_MODELS_DIR` override, so a
/// portable dev checkout keeps its dev root. In a packaged+portable
/// install, `AppState::new` (P8) still repoints the writable primary
/// `models_dir` beside the exe-adjacent `config.toml` when
/// `INF_MODELS_DIR` is unset; `bundled_models_dir` stays set as the
/// read-only fallback, so the two never fight (primary wins on reads).
fn resolve_base(
    env_root: Option<PathBuf>,
    env_models_dir: Option<PathBuf>,
    dev_root: Option<PathBuf>,
    exe_dir: &Path,
    platform_data: &Path,
) -> ResolvedBase {
    // Empty env values count as unset: `INF_MODELS_DIR=` must not
    // hijack a packaged install into cwd-relative resolution (panel R1 #5).
    let env_root = env_root.filter(|p| !p.as_os_str().is_empty());
    let env_models_dir = env_models_dir.filter(|p| !p.as_os_str().is_empty());
    let legacy_root = dev_root.clone().unwrap_or_else(|| PathBuf::from("."));
    // 1. Explicit env overrides keep the exact legacy derivation.
    if env_root.is_some() || env_models_dir.is_some() {
        let root = env_root.unwrap_or_else(|| legacy_root.clone());
        let models_dir = env_models_dir.unwrap_or_else(|| root.join("models"));
        let data_dir = root.join("apps/desktop/.data");
        return ResolvedBase {
            root,
            models_dir,
            data_dir,
            bundled_models_dir: None,
        };
    }
    // 2. Dev checkout: canonicalized root with a manifest.
    if let Some(root) = &dev_root {
        if root.join("models/manifest.json").exists() {
            return ResolvedBase {
                models_dir: root.join("models"),
                data_dir: root.join("apps/desktop/.data"),
                root: root.clone(),
                bundled_models_dir: None,
            };
        }
    }
    // 3. Packaged layouts beside the exe; first manifest wins.
    for candidate in packaged_candidates(exe_dir) {
        if candidate.join("manifest.json").exists() {
            let bundled = candidate.canonicalize().unwrap_or(candidate);
            let root = bundled
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| bundled.clone());
            return ResolvedBase {
                root,
                models_dir: platform_data.join("models"),
                data_dir: platform_data.to_path_buf(),
                bundled_models_dir: Some(bundled),
            };
        }
    }
    // 4. Legacy fallback (no manifest anywhere): dev/tests unaffected.
    ResolvedBase {
        models_dir: legacy_root.join("models"),
        data_dir: legacy_root.join("apps/desktop/.data"),
        root: legacy_root,
        bundled_models_dir: None,
    }
}

impl Paths {
    pub fn resolve() -> Self {
        let non_empty_env = |key: &str| {
            std::env::var_os(key)
                .map(PathBuf::from)
                .filter(|p| !p.as_os_str().is_empty())
        };
        let env_root = std::env::var_os("INF_WORKSPACE_ROOT").map(PathBuf::from);
        let env_models_dir = std::env::var_os("INF_MODELS_DIR").map(PathBuf::from);
        let dev_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../..")
            .canonicalize()
            .ok();
        let exe_dir_for_base = std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(Path::to_path_buf))
            .unwrap_or_else(|| dev_root.clone().unwrap_or_else(|| PathBuf::from(".")));
        let platform_data = platform_data_dir(
            non_empty_env("XDG_DATA_HOME"),
            non_empty_env("HOME"),
            non_empty_env("LOCALAPPDATA"),
            non_empty_env("APPDATA"),
        );
        let base = resolve_base(
            env_root,
            env_models_dir,
            dev_root,
            &exe_dir_for_base,
            &platform_data,
        );
        let ResolvedBase {
            root,
            models_dir,
            data_dir,
            bundled_models_dir,
        } = base;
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
        let explicit_config = std::env::var_os("INF_CONFIG")
            .map(PathBuf::from)
            .filter(|p| !p.as_os_str().is_empty());
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(Path::to_path_buf))
            .unwrap_or_else(|| root.clone());
        let config_home = std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .filter(|p| !p.as_os_str().is_empty())
            .or_else(|| {
                std::env::var_os("HOME")
                    .map(PathBuf::from)
                    .filter(|p| !p.as_os_str().is_empty())
                    .map(|home| home.join(".config"))
            });
        let (config_path, portable) = resolve_config_for(explicit_config, &exe_dir, config_home);
        Self {
            models_dir,
            rag_db,
            app_db,
            documents_root,
            root,
            config_path,
            portable,
            bundled_models_dir,
        }
    }

    /// Resolve `file` for reading: the writable primary `models_dir` wins
    /// when the file exists there (the user's repaired/imported copy — a
    /// tampered bundled file is never silently preferred over it, and the
    /// resolved file is hash-verified by callers). Falls back to the
    /// read-only bundled dir, else the primary path.
    pub fn model_path(&self, file: &str) -> PathBuf {
        let primary_path = self.models_dir.join(file);
        if primary_path.exists() {
            return primary_path;
        }
        if let Some(dir) = &self.bundled_models_dir {
            let candidate = dir.join(file);
            if candidate.exists() {
                return candidate;
            }
        }
        primary_path
    }

    pub fn embedding_model(&self) -> PathBuf {
        self.model_path(EMBEDDING_MODEL_FILE)
    }
    pub fn reranker_model(&self) -> PathBuf {
        self.model_path(RERANKER_MODEL_FILE)
    }
    pub fn tokenizer(&self) -> PathBuf {
        self.model_path(TOKENIZER_FILE)
    }
    pub fn manifest(&self) -> PathBuf {
        self.model_path("manifest.json")
    }
}

pub struct EmbedHandle {
    pub engine: Qwen3Engine,
    pub tokenizer: TokenizerAdapter,
    pub model_id: String,
}

#[derive(Default)]
struct Engines {
    /// Cached chat engine keyed by resolved model id (P8 model selection).
    chat: Option<(String, Arc<RealEngine>)>,
    embed: Option<Arc<EmbedHandle>>,
    reranker: Option<Arc<Qwen3Engine>>,
    rerank_ids: Option<RerankIds>,
}

/// Live config holder: parsed config, file mtime, last load diagnostic and a
/// generation counter bumped on every accepted (re)load/write.
struct ConfigHolder {
    cfg: Config,
    mtime: Option<SystemTime>,
    /// File length at last accepted load/write; together with `mtime` this
    /// detects same-mtime-granularity rewrites (hot reload, panel D1).
    len: Option<u64>,
    diagnostics: Option<String>,
    generation: u64,
}

struct Inner {
    paths: Paths,
    config: RwLock<ConfigHolder>,
    engines: Mutex<Engines>,
    store: Mutex<Option<RagStore>>,
    appdb: Mutex<AppDb>,
    cancels: Mutex<HashMap<String, Arc<AtomicBool>>>,
    /// Serializes user-models registry read-modify-write (panel D4a).
    registry_lock: Mutex<()>,
}

/// Process-wide counter for unique registry tmp filenames (panel D4a).
static REGISTRY_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Per-conversation config overrides (allowlisted keys only; unknown keys
/// are rejected). `None` fields fall back to the global config.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ConversationOverride {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub persona_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rag_enabled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rag_top_k: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rerank: Option<bool>,
}

impl ConversationOverride {
    pub fn parse(text: &str) -> Result<Self, String> {
        let value: Self = serde_json::from_str(text)
            .map_err(|e| format!("invalid conversation override: {e}"))?;
        value.validate()?;
        Ok(value)
    }

    pub fn validate(&self) -> Result<(), String> {
        if let Some(v) = self.temperature {
            if !(0.0..=2.0).contains(&v) {
                return Err(format!("override temperature must be in 0..=2 (got {v})"));
            }
        }
        if let Some(v) = self.top_p {
            if !(0.0..=1.0).contains(&v) {
                return Err(format!("override top_p must be in 0..=1 (got {v})"));
            }
        }
        if let Some(v) = self.min_p {
            if !(0.0..=1.0).contains(&v) {
                return Err(format!("override min_p must be in 0..=1 (got {v})"));
            }
        }
        if let Some(v) = self.top_k {
            if v < 0 {
                return Err(format!("override top_k must be >= 0 (got {v})"));
            }
        }
        if let Some(v) = self.rag_top_k {
            if !(1..=20).contains(&v) {
                return Err(format!("override rag_top_k must be in 1..=20 (got {v})"));
            }
        }
        Ok(())
    }

    pub fn apply_to(&self, cfg: &mut Config) {
        if let Some(v) = self.temperature {
            cfg.sampling.temperature = v;
        }
        if let Some(v) = self.top_p {
            cfg.sampling.top_p = v;
        }
        if let Some(v) = self.top_k {
            cfg.sampling.top_k = u32::try_from(v).unwrap_or(u32::MAX);
        }
        if let Some(v) = self.min_p {
            cfg.sampling.min_p = v;
        }
        if let Some(v) = self.max_tokens {
            cfg.sampling.max_tokens = v;
        }
        if let Some(v) = &self.persona_id {
            cfg.personas.default = v.clone();
        }
        if let Some(v) = self.rag_enabled {
            cfg.rag.enabled = v;
        }
        if let Some(v) = self.rag_top_k {
            cfg.rag.top_k = u32::try_from(v).unwrap_or(u32::MAX);
        }
        if let Some(v) = self.rerank {
            cfg.rag.rerank = if v { "on" } else { "off" }.to_string();
        }
    }
}

/// Effective retrieval knobs resolved from config + caller overrides.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectiveRetrieval {
    pub limit: usize,
    pub candidates: usize,
    pub pool: usize,
    pub rerank: bool,
    pub rrf_k: u64,
}

/// Pure retrieval resolution (unit-tested without loading models).
/// `rerank_available` is whether the pinned reranker file exists (only
/// consulted for `rag.rerank = "auto"`).
pub fn effective_retrieval(
    cfg: &Config,
    caller_rerank: Option<bool>,
    rerank_available: bool,
) -> EffectiveRetrieval {
    let limit = cfg.rag.top_k as usize;
    let candidates = cfg.rag.candidates as usize;
    let rerank = if cfg.rerank.model == "none" {
        false
    } else if let Some(caller) = caller_rerank {
        caller
    } else {
        match cfg.rag.rerank.as_str() {
            "off" => false,
            "on" => true,
            // "auto" (also when rerank.model names the pinned
            // `qwen3-reranker-0.6b`): rerank only when the file is present.
            _ => rerank_available,
        }
    };
    let pool = if rerank {
        (cfg.rerank.top_n as usize).max(limit)
    } else {
        limit
    };
    EffectiveRetrieval {
        limit,
        candidates,
        pool,
        rerank,
        rrf_k: u64::from(cfg.rag.rrf_k),
    }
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
    temperature: f32,
    top_p: Option<f32>,
    top_k: Option<i64>,
    min_p: Option<f64>,
}

impl CitationGenerator for EngineGenerator {
    fn generate(&self, prompt: &str) -> Result<String, String> {
        let (tx, mut rx) = tokio::sync::mpsc::channel(64);
        let engine = Arc::clone(&self.engine);
        // Ask answer length (max_tokens=512) and seed (42) stay fixed by
        // design for citation reproducibility; the sampling knobs
        // (temperature/top_k/min_p) come from the effective config.
        let req = GenRequest {
            messages: vec![inf_server::engine::ChatMsg {
                role: "user".into(),
                content: prompt.to_string(),
            }],
            max_tokens: 512,
            temperature: Some(self.temperature),
            top_p: self.top_p,
            top_k: self.top_k,
            min_p: self.min_p,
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

// -- P8 free helpers (pure where practical, for unit tests) ------------------

/// Progress/terminal event for an explicit model download (ADR 0006,
/// P9 Option-A). Sent over the Tauri `Channel` from `download_model`;
/// exactly one terminal event (`done` or `error`) ends a download.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DownloadEventDto {
    pub id: String,
    pub downloaded: u64,
    pub total: u64,
    pub done: bool,
    pub error: Option<String>,
}

/// What to do with an existing `.part` file given the HTTP status of a
/// (possibly resumed) request: append on 206, truncate-restart on 200,
/// error on anything else (incl. an unexpected 206 with nothing to resume).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResumeAction {
    Append,
    Restart,
    Error,
}

/// Pure resume decision over `(part_len, status)` — see [`ResumeAction`].
pub fn resume_action(part_len: u64, status: u16) -> ResumeAction {
    match (part_len, status) {
        (_, 200) => ResumeAction::Restart,
        (0, _) => ResumeAction::Error,
        (_, 206) => ResumeAction::Append,
        _ => ResumeAction::Error,
    }
}

/// Effective total for progress events: the wire `content_length` (plus
/// the resumed offset on append), else the manifest `size_bytes`, else 0
/// (unknown).
pub fn download_total(
    part_len: u64,
    action: ResumeAction,
    content_length: Option<u64>,
    manifest_size: Option<u64>,
) -> u64 {
    match action {
        ResumeAction::Append => content_length
            .map(|c| part_len.saturating_add(c))
            .or(manifest_size)
            .unwrap_or(0),
        ResumeAction::Restart => content_length.or(manifest_size).unwrap_or(0),
        ResumeAction::Error => manifest_size.unwrap_or(0),
    }
}

/// The `.part` temp path for `dest` (same directory, `".part"` appended
/// to the file name) so the final rename is atomic on the same filesystem.
pub fn download_part_path(dest: &Path) -> PathBuf {
    let mut name = dest.as_os_str().to_os_string();
    name.push(".part");
    PathBuf::from(name)
}

/// Verify `part_path` against `expected_sha256` (case-insensitive) and,
/// on match, rename it into `dest_path` (atomic same-dir rename). On
/// mismatch the `.part` is deleted and an error mentioning the mismatch
/// is returned; `dest_path` is left untouched.
pub fn finalize_download(
    part_path: &Path,
    dest_path: &Path,
    expected_sha256: &str,
) -> Result<(), String> {
    let actual = sha256_file(part_path)?;
    if actual.eq_ignore_ascii_case(expected_sha256) {
        std::fs::rename(part_path, dest_path).map_err(|e| {
            format!(
                "cannot install downloaded model {} -> {}: {e}",
                part_path.display(),
                dest_path.display()
            )
        })
    } else {
        let _ = std::fs::remove_file(part_path);
        Err(format!(
            "sha256 mismatch for downloaded model: expected {}, got {} ({} deleted)",
            expected_sha256.to_ascii_lowercase(),
            actual,
            part_path.display()
        ))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ManifestEntry {
    pub id: String,
    pub file: String,
    pub url: Option<String>,
    pub sha256: Option<String>,
    pub tokenizer: Option<String>,
    pub arch: Option<String>,
    pub role: Option<String>,
    pub bundle: bool,
    pub size_bytes: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegistryEntry {
    pub id: String,
    pub file: String,
    #[serde(default)]
    pub sha256: Option<String>,
    #[serde(default)]
    pub arch: Option<String>,
    #[serde(default)]
    pub quant: Option<String>,
    #[serde(default)]
    pub tokenizer_file: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct UserRegistry {
    #[serde(default)]
    pub models: Vec<RegistryEntry>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedModel {
    pub id: String,
    pub path: PathBuf,
    pub tokenizer: PathBuf,
}

pub fn is_unsafe_relative(file: &str) -> bool {
    Path::new(file).components().any(|c| {
        matches!(
            c,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        )
    })
}

/// Join `file` under `models_dir` rejecting absolute/`..` paths, and (when
/// the result exists) requiring canonical containment under the models dir.
pub fn contained_models_path(models_dir: &Path, file: &str) -> Result<PathBuf, String> {
    if is_unsafe_relative(file) {
        return Err(format!("model file {file:?} escapes the models directory"));
    }
    let joined = models_dir.join(file);
    if joined.exists() {
        let canon = joined
            .canonicalize()
            .map_err(|e| format!("{}: {e}", joined.display()))?;
        let root = models_dir
            .canonicalize()
            .map_err(|e| format!("{}: {e}", models_dir.display()))?;
        if !canon.starts_with(&root) {
            return Err(format!("model file {file:?} escapes the models directory"));
        }
        return Ok(canon);
    }
    Ok(joined)
}

/// Parse manifest `models` entries from `manifest_path` (shared by
/// `AppState::manifest_entries` and the `--selftest` headless check).
/// A missing file yields no entries; a malformed one errors.
pub fn parse_manifest_entries(manifest_path: &Path) -> Result<Vec<ManifestEntry>, String> {
    if !manifest_path.exists() {
        return Ok(Vec::new());
    }
    let raw = std::fs::read_to_string(manifest_path)
        .map_err(|e| format!("cannot read {}: {e}", manifest_path.display()))?;
    let manifest: serde_json::Value =
        serde_json::from_str(&raw).map_err(|e| format!("manifest parse: {e}"))?;
    let entries = manifest
        .get("models")
        .and_then(|m| m.as_array())
        .ok_or("manifest has no models array")?;
    Ok(entries
        .iter()
        .map(|entry| ManifestEntry {
            id: entry
                .get("id")
                .and_then(|v| v.as_str())
                .unwrap_or("?")
                .to_string(),
            file: entry
                .get("file")
                .and_then(|v| v.as_str())
                .unwrap_or("?")
                .to_string(),
            url: entry
                .get("url")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
                .map(str::to_string),
            sha256: entry
                .get("sha256")
                .and_then(|v| v.as_str())
                .map(str::to_string),
            tokenizer: entry
                .get("tokenizer")
                .or_else(|| entry.get("tokenizer_file"))
                .and_then(|v| v.as_str())
                .map(str::to_string),
            arch: entry
                .get("arch")
                .and_then(|v| v.as_str())
                .map(str::to_string),
            role: entry
                .get("role")
                .and_then(|v| v.as_str())
                .map(str::to_string),
            bundle: entry
                .get("bundle")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            size_bytes: entry.get("size_bytes").and_then(|v| v.as_u64()),
        })
        .collect())
}

/// Pure bundle-set validation for `--selftest`: at least one
/// `bundle:true` entry must exist and every bundle entry must carry a
/// SHA-256 pin. A pinless/empty bundle set verifies nothing, so it is a
/// failure — never a pass on file existence alone (panel R1 #1).
fn selftest_bundle_problems(entries: &[ManifestEntry]) -> Vec<String> {
    let bundle: Vec<&ManifestEntry> = entries.iter().filter(|e| e.bundle).collect();
    if bundle.is_empty() {
        return vec!["manifest has no bundle:true entries to verify".to_string()];
    }
    bundle
        .iter()
        .filter(|e| e.sha256.as_deref().is_none_or(|p| p.trim().is_empty()))
        .map(|e| format!("{}: manifest sha256 pin missing", e.id))
        .collect()
}

/// Headless `--selftest` (P9a): verify bundled manifest files and the
/// config without opening any database or window. Prints one line per
/// check; `Err` carries a failure summary for the caller to exit(1) on.
pub fn run_selftest(paths: &Paths) -> Result<(), String> {
    let mut failures: Vec<String> = Vec::new();
    let manifest_path = paths.manifest();
    let entries = match parse_manifest_entries(&manifest_path) {
        Ok(entries) => entries,
        Err(e) => {
            println!("manifest: FAIL ({e})");
            return Err(format!("SELFTEST FAILED: {e}"));
        }
    };
    if entries.is_empty() {
        failures.push(format!(
            "manifest has no models entries ({})",
            manifest_path.display()
        ));
        println!("manifest: FAIL (no entries at {})", manifest_path.display());
    }
    // A selftest over an empty bundle set (or pinless entries) verifies
    // nothing — that must FAIL, never pass on file existence alone.
    for problem in selftest_bundle_problems(&entries) {
        failures.push(problem);
    }
    for entry in entries.iter().filter(|e| e.bundle) {
        let resolved = paths.model_path(&entry.file);
        let mut problems: Vec<String> = Vec::new();
        if !resolved.is_file() {
            problems.push("missing".to_string());
        } else {
            if let Some(expected_size) = entry.size_bytes {
                match std::fs::metadata(&resolved) {
                    Ok(meta) if meta.len() == expected_size => {}
                    Ok(meta) => {
                        problems.push(format!("size {} != manifest {expected_size}", meta.len()))
                    }
                    Err(e) => problems.push(format!("metadata: {e}")),
                }
            }
            match entry.sha256.as_deref() {
                Some(pin) => match sha256_file(&resolved) {
                    Ok(actual) if actual.eq_ignore_ascii_case(pin) => {}
                    Ok(actual) => problems.push(format!("sha256 {actual} != manifest {pin}")),
                    Err(e) => problems.push(e),
                },
                None => problems.push("manifest sha256 pin missing".to_string()),
            }
        }
        if problems.is_empty() {
            println!("{}: OK ({})", entry.id, resolved.display());
        } else {
            let detail = problems.join("; ");
            println!("{}: FAIL ({detail})", entry.id);
            failures.push(format!("{}: {detail}", entry.id));
        }
    }
    let tokenizer = paths.tokenizer();
    if tokenizer.is_file() {
        println!("tokenizer: OK ({})", tokenizer.display());
    } else {
        println!("tokenizer: FAIL (missing {})", tokenizer.display());
        failures.push(format!("tokenizer missing ({})", tokenizer.display()));
    }
    if paths.config_path.exists() {
        match parse_cfg_file(&paths.config_path) {
            Ok(_) => println!("config: OK ({})", paths.config_path.display()),
            Err(e) => {
                println!("config: FAIL ({e})");
                failures.push(format!("config: {e}"));
            }
        }
    } else {
        println!(
            "config: OK (none at {}, defaults apply)",
            paths.config_path.display()
        );
    }
    if failures.is_empty() {
        println!("SELFTEST OK");
        Ok(())
    } else {
        Err(format!("SELFTEST FAILED: {}", failures.join("; ")))
    }
}

pub fn sanitize_model_slug(stem: &str) -> String {
    let mapped: String = stem
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = mapped.trim_matches('-');
    // Collapse runs of '-' produced by replacement.
    let mut out = String::new();
    let mut prev_dash = false;
    for c in trimmed.chars() {
        if c == '-' {
            if prev_dash {
                continue;
            }
            prev_dash = true;
        } else {
            prev_dash = false;
        }
        out.push(c);
    }
    if out.is_empty() {
        "model".to_string()
    } else {
        out
    }
}

fn dedupe_paths(paths: Vec<PathBuf>) -> Vec<PathBuf> {
    let mut seen: HashSet<PathBuf> = HashSet::new();
    let mut out = Vec::new();
    for p in paths {
        if seen.insert(p.clone()) {
            out.push(p);
        }
    }
    out
}

fn json_files_in(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = match std::fs::read_dir(dir) {
        Ok(rd) => rd
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| {
                p.extension()
                    .is_some_and(|x| x.eq_ignore_ascii_case("json"))
                    && p.is_file()
            })
            .collect(),
        Err(_) => Vec::new(),
    };
    files.sort();
    files
}

/// Pure discovery over explicit roots (config-dir root first wins on dup id).
pub fn discover_personas(roots: &[PathBuf]) -> (Vec<Persona>, Vec<String>) {
    let mut out: Vec<Persona> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut warnings = Vec::new();
    for root in roots {
        for file in json_files_in(root) {
            match std::fs::read_to_string(&file) {
                Ok(text) => match serde_json::from_str::<Persona>(&text) {
                    Ok(persona) => match persona.validate() {
                        Ok(()) => {
                            if seen.insert(persona.id.clone()) {
                                out.push(persona);
                            }
                        }
                        Err(e) => warnings.push(format!("{}: {e}", file.display())),
                    },
                    Err(e) => {
                        warnings.push(format!("{}: invalid persona JSON: {e}", file.display()))
                    }
                },
                Err(e) => warnings.push(format!("{}: {e}", file.display())),
            }
        }
    }
    (out, warnings)
}

/// Prepend a synthesized `default` persona from `chat.system_prompt` when no
/// persona with id `default` was discovered.
pub fn ensure_default_persona(mut personas: Vec<Persona>, cfg: &Config) -> Vec<Persona> {
    if !personas.iter().any(|p| p.id == "default") {
        personas.insert(
            0,
            Persona {
                id: "default".to_string(),
                name: "Default".to_string(),
                system_prompt: cfg.chat.system_prompt.clone(),
            },
        );
    }
    personas
}

pub fn discover_theme_packs(roots: &[PathBuf]) -> (Vec<ThemePack>, Vec<String>) {
    let mut out: Vec<ThemePack> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut warnings = Vec::new();
    for root in roots {
        for file in json_files_in(root) {
            match std::fs::read_to_string(&file) {
                Ok(text) => match serde_json::from_str::<ThemePack>(&text) {
                    Ok(pack) => match pack.validate() {
                        Ok(()) => {
                            if seen.insert(pack.id.clone()) {
                                out.push(pack);
                            }
                        }
                        Err(e) => warnings.push(format!("{}: {e}", file.display())),
                    },
                    Err(e) => {
                        warnings.push(format!("{}: invalid theme pack JSON: {e}", file.display()))
                    }
                },
                Err(e) => warnings.push(format!("{}: {e}", file.display())),
            }
        }
    }
    (out, warnings)
}

pub fn discover_recipes(roots: &[PathBuf]) -> (Vec<Recipe>, Vec<String>) {
    let mut out: Vec<Recipe> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut warnings = Vec::new();
    for root in roots {
        for file in json_files_in(root) {
            match std::fs::read_to_string(&file) {
                Ok(text) => match Recipe::from_json_str(&text) {
                    Ok(recipe) => {
                        if seen.insert(recipe.name.clone()) {
                            out.push(recipe);
                        }
                    }
                    Err(e) => warnings.push(format!("{}: {e}", file.display())),
                },
                Err(e) => warnings.push(format!("{}: {e}", file.display())),
            }
        }
    }
    (out, warnings)
}

fn persona_to_dto(p: Persona) -> PersonaDto {
    PersonaDto {
        id: p.id,
        name: p.name,
        system_prompt: p.system_prompt,
    }
}

fn theme_to_dto(t: ThemePack) -> ThemePackDto {
    ThemePackDto {
        id: t.id,
        name: t.name,
        tokens: t.tokens,
        css: t.css,
    }
}

// Keep BTreeMap referenced for ThemePackDto token ordering docs.
#[allow(dead_code)]
type _Tokens = BTreeMap<String, String>;

/// Desktop chat backend selection (founder-reported 2026-12-11: CPU and
/// "GPU" modes generated at identical rates because nothing consumed
/// either the FirstRun profile or `engine.backend` — the desktop always
/// loaded the CPU engine). Precedence: an explicit config backend
/// (`cpu`/`gpu`) wins; config `auto` falls back to the stored FirstRun
/// profile (`gpu`/`cpu`/`balanced`); unresolved `auto` currently
/// resolves CPU because measured wgpu production decode is slower than
/// CPU today (ADR 0017 stretch) — explicit `gpu` still selects wgpu and
/// fails loudly if no adapter is available.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BackendChoice {
    Cpu,
    Gpu,
}

fn backend_choice(config_backend: &str, profile: Option<&str>) -> BackendChoice {
    match config_backend.trim().to_ascii_lowercase().as_str() {
        "cpu" => BackendChoice::Cpu,
        "gpu" | "wgpu" => BackendChoice::Gpu,
        _ => match profile.map(str::trim) {
            Some("gpu") => BackendChoice::Gpu,
            _ => BackendChoice::Cpu,
        },
    }
}

impl AppState {
    pub fn new(mut paths: Paths) -> Result<Self, String> {
        // --- Config load (before any models-dir adjustment) -------------
        let config_path = paths.config_path.clone();
        let mut diagnostics: Option<String> = None;
        let mut created_new_file = false;
        let mut cfg = Config::default();
        let mut mtime: Option<SystemTime> = None;
        let mut len: Option<u64> = None;
        if config_path.exists() {
            (mtime, len) = file_stamp(&config_path);
            match parse_cfg_file(&config_path) {
                Ok(parsed) => cfg = parsed,
                // Never overwrite a bad file: fall back to the un-overlaid
                // file value when it parses (overlay-induced invalidity),
                // else defaults; surface the redacted diagnostic.
                Err(e) => {
                    diagnostics = Some(inf_config::redact_secrets(&format!(
                        "{}: {e}",
                        config_path.display()
                    )));
                    cfg = std::fs::read_to_string(&config_path)
                        .ok()
                        .and_then(|t| Config::from_toml_str(&t).ok())
                        .unwrap_or_default();
                }
            }
        } else {
            // Fresh install (panel D2): create the config directory chain
            // (e.g. a missing ~/.config/inf-pipeline) before writing the
            // default config; directory/write failures become diagnostics
            // and the in-memory defaults are used.
            let cfg_dir = config_path.parent().map(Path::to_path_buf);
            let dir_result = match cfg_dir.as_deref() {
                Some(dir) if !dir.as_os_str().is_empty() => std::fs::create_dir_all(dir),
                _ => Ok(()),
            };
            match dir_result {
                Ok(()) => match cfg.write_with_backup(&config_path) {
                    Ok(()) => {
                        created_new_file = true;
                        (mtime, len) = file_stamp(&config_path);
                    }
                    Err(e) => {
                        diagnostics = Some(inf_config::redact_secrets(&format!(
                            "cannot create {}: {e}",
                            config_path.display()
                        )));
                    }
                },
                Err(e) => {
                    diagnostics = Some(inf_config::redact_secrets(&format!(
                        "cannot create config directory {}: {e}",
                        cfg_dir
                            .as_deref()
                            .map(|d| d.display().to_string())
                            .unwrap_or_default()
                    )));
                }
            }
        }
        // Portable models-dir adjustment (post-load).
        if paths.portable && std::env::var_os("INF_MODELS_DIR").is_none() {
            if let Some(config_dir) = config_path.parent() {
                paths.models_dir = portable_models_dir(config_dir, &cfg.models.models_dir, None);
            }
        }
        let appdb = AppDb::open(&paths.app_db)?;
        let mut generation: u64 = 0;
        if created_new_file {
            // Migration: legacy settings-KV theme -> ui.theme in the new file.
            if let Ok(Some(legacy)) = appdb.get_setting("theme") {
                if let Some(theme) = migrated_theme_setting(Some(&legacy)) {
                    cfg.ui.theme = theme;
                    match cfg.write_with_backup(&config_path) {
                        Ok(()) => {
                            generation += 1;
                            (mtime, len) = file_stamp(&config_path);
                        }
                        Err(e) => {
                            diagnostics = Some(inf_config::redact_secrets(&format!(
                                "theme migration write failed ({}): {e}",
                                config_path.display()
                            )));
                        }
                    }
                }
            }
        }
        Ok(Self {
            inner: Arc::new(Inner {
                paths,
                config: RwLock::new(ConfigHolder {
                    cfg,
                    mtime,
                    len,
                    diagnostics,
                    generation,
                }),
                engines: Mutex::new(Engines::default()),
                store: Mutex::new(None),
                appdb: Mutex::new(appdb),
                cancels: Mutex::new(HashMap::new()),
                registry_lock: Mutex::new(()),
            }),
        })
    }

    fn config_path(&self) -> PathBuf {
        self.inner.paths.config_path.clone()
    }

    fn current_config(&self) -> Config {
        self.inner
            .config
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .cfg
            .clone()
    }

    /// Hot-reload: re-read the file when `(mtime, len)` differs from the
    /// stored stamp (length catches same-mtime-granularity rewrites).
    /// Parse/validate uses the shared `parse_cfg_file` helper (env overlay
    /// included), exactly as startup. Failures keep the old config AND the
    /// old stored stamp — so a later fix is reprocessed — and only update
    /// the (redacted) diagnostic; this never breaks chat/ask paths.
    pub fn reload_config_if_changed(&self) -> Result<(), String> {
        let path = self.config_path();
        let (meta_mtime, meta_len) = file_stamp(&path);
        let (stored_mtime, stored_len) = {
            let holder = self.inner.config.read().unwrap_or_else(|p| p.into_inner());
            (holder.mtime, holder.len)
        };
        let changed = meta_mtime != stored_mtime || meta_len != stored_len;
        if !changed {
            return Ok(());
        }
        match parse_cfg_file(&path) {
            Ok(parsed) => {
                let mut holder = self.inner.config.write().unwrap_or_else(|p| p.into_inner());
                // Re-check under the write lock: another writer may have
                // already consumed this exact stamp.
                if holder.mtime == meta_mtime && holder.len == meta_len {
                    return Ok(());
                }
                holder.cfg = parsed;
                holder.mtime = meta_mtime;
                holder.len = meta_len;
                holder.generation += 1;
                holder.diagnostics = None;
            }
            Err(e) => {
                let mut holder = self.inner.config.write().unwrap_or_else(|p| p.into_inner());
                holder.diagnostics = Some(inf_config::redact_secrets(&format!(
                    "{}: {e}",
                    path.display()
                )));
                // Stored (mtime, len) deliberately NOT advanced.
            }
        }
        Ok(())
    }

    fn build_config_dto(&self) -> ConfigDto {
        let holder = self.inner.config.read().unwrap_or_else(|p| p.into_inner());
        ConfigDto {
            config: holder.cfg.export_json_redacted()["config"].clone(),
            path: self.inner.paths.config_path.display().to_string(),
            portable: self.inner.paths.portable,
            diagnostics: holder.diagnostics.clone(),
            generation: holder.generation,
        }
    }

    /// Persist `cfg` (backup first), swap it in, bump generation, refresh mtime.
    fn persist_and_swap(&self, cfg: Config) -> Result<ConfigDto, String> {
        let path = self.config_path();
        cfg.write_with_backup(&path)
            .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        let (new_mtime, new_len) = file_stamp(&path);
        {
            let mut holder = self.inner.config.write().unwrap_or_else(|p| p.into_inner());
            holder.cfg = cfg;
            holder.mtime = new_mtime;
            holder.len = new_len;
            holder.generation += 1;
            holder.diagnostics = None;
        }
        Ok(self.build_config_dto())
    }

    pub fn get_config(&self) -> Result<ConfigDto, String> {
        self.reload_config_if_changed()?;
        Ok(self.build_config_dto())
    }

    pub fn set_config_key(&self, key: &str, value: &str) -> Result<ConfigDto, String> {
        self.reload_config_if_changed()?;
        let mut cfg = self.current_config();
        cfg.set_key(key, value).map_err(|e| e.to_string())?;
        self.persist_and_swap(cfg)
    }

    pub fn reset_config(&self, section: Option<String>) -> Result<ConfigDto, String> {
        self.reload_config_if_changed()?;
        let mut cfg = self.current_config();
        match section.as_deref() {
            None => cfg = Config::default(),
            Some(s) => cfg.reset_section(s).map_err(|e| e.to_string())?,
        }
        self.persist_and_swap(cfg)
    }

    /// Redacted TOML export (auth token blanked before serialization).
    pub fn export_config(&self) -> Result<String, String> {
        self.reload_config_if_changed()?;
        let mut cfg = self.current_config();
        cfg.server.auth_token = String::new();
        Ok(cfg.to_toml_string())
    }

    pub fn import_config(&self, text: &str, merge: bool) -> Result<ConfigDto, String> {
        self.reload_config_if_changed()?;
        let current_token = self.current_config().server.auth_token;
        let mut candidate = if merge {
            let path = self.config_path();
            let base = std::fs::read_to_string(&path)
                .unwrap_or_else(|_| Config::default().to_toml_string());
            let merged = Config::merge_toml_strs(&base, text).map_err(|e| e.to_string())?;
            Config::from_toml_str(&merged).map_err(|e| e.to_string())?
        } else {
            Config::from_toml_str(text).map_err(|e| e.to_string())?
        };
        // Export blanks/redacts the token; importing such a document must
        // not destroy the live token (merge already preserves the file
        // base token — this also covers the merge=false path and a
        // missing-file base).
        if matches!(candidate.server.auth_token.as_str(), "" | "***") && !current_token.is_empty() {
            candidate.server.auth_token = current_token;
            candidate.validate().map_err(|e| e.to_string())?;
        }
        self.persist_and_swap(candidate)
    }

    /// Effective config: global clone with the conversation's allowlisted
    /// overrides applied (when a conversation id is given).
    pub fn effective_config(&self, conversation_id: Option<&str>) -> Result<Config, String> {
        self.reload_config_if_changed()?;
        let mut cfg = self.current_config();
        if let Some(id) = conversation_id {
            let stored = self.with_appdb(|db| db.get_conversation_override(id))?;
            if let Some(json) = stored {
                let over = ConversationOverride::parse(&json)?;
                over.apply_to(&mut cfg);
                cfg.validate().map_err(|e| e.to_string())?;
            }
        }
        Ok(cfg)
    }

    pub fn get_conversation_override(
        &self,
        conversation_id: &str,
    ) -> Result<Option<String>, String> {
        let stored = self.with_appdb(|db| db.get_conversation_override(conversation_id))?;
        if let Some(json) = &stored {
            // Validate on read so corrupt rows surface as errors.
            ConversationOverride::parse(json)?;
        }
        Ok(stored)
    }

    pub fn set_conversation_override(
        &self,
        conversation_id: &str,
        override_json: Option<String>,
    ) -> Result<Option<String>, String> {
        if let Some(json) = &override_json {
            ConversationOverride::parse(json)?;
        }
        self.with_appdb(|db| {
            db.set_conversation_override(conversation_id, override_json.as_deref())
        })?;
        Ok(override_json)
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

    /// Preserved convenience wrapper (config-driven default model).
    #[allow(dead_code)]
    pub fn ensure_chat(&self) -> Result<Arc<RealEngine>, String> {
        self.ensure_chat_for(None)
    }

    /// Load (or reuse) the chat engine for `model_id`, falling back to the
    /// effective config's `models.default` (then the historical
    /// `CHAT_MODEL_ID` only when the config default is empty). An
    /// unresolvable configured default surfaces as an error via
    /// `resolve_model` (available ids listed) — never a silent swap.
    pub fn ensure_chat_for(&self, model_id: Option<&str>) -> Result<Arc<RealEngine>, String> {
        self.reload_config_if_changed()?;
        let desired = match model_id {
            Some(id) if !id.trim().is_empty() => id.to_string(),
            _ => {
                let cfg = self.current_config();
                if cfg.models.default.trim().is_empty() {
                    CHAT_MODEL_ID.to_string()
                } else {
                    cfg.models.default.clone()
                }
            }
        };
        let cfg = self.current_config();
        let profile = self
            .with_appdb(|db| db.get_setting("profile"))
            .ok()
            .flatten();
        let choice = backend_choice(&cfg.engine.backend, profile.as_deref());
        let cache_key = format!(
            "{desired}|{}",
            match choice {
                BackendChoice::Cpu => "cpu",
                BackendChoice::Gpu => "wgpu",
            }
        );
        {
            let engines = self.inner.engines.lock().map_err(|e| e.to_string())?;
            if let Some((cached_id, cached)) = &engines.chat {
                if *cached_id == cache_key {
                    return Ok(Arc::clone(cached));
                }
            }
        }
        let resolved = self.resolve_model(&desired)?;
        let engine = match choice {
            BackendChoice::Cpu => {
                RealEngine::load(&resolved.path, &resolved.tokenizer, resolved.id.clone())?
            }
            BackendChoice::Gpu => {
                let backend: Arc<dyn inf_engine::Backend> =
                    Arc::new(inf_engine::WgpuBackend::new().map_err(|e| {
                        format!("cannot create wgpu backend (engine.backend=gpu): {e}")
                    })?);
                RealEngine::load_with_backend(
                    &resolved.path,
                    &resolved.tokenizer,
                    resolved.id.clone(),
                    Some(backend),
                )?
            }
        };
        let arc = Arc::new(engine);
        let mut engines = self.inner.engines.lock().map_err(|e| e.to_string())?;
        if let Some((cached_id, cached)) = &engines.chat {
            if *cached_id == cache_key {
                return Ok(Arc::clone(cached));
            }
        }
        engines.chat = Some((cache_key, Arc::clone(&arc)));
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
        // Embedding + reranker are Qwen3-arch models (Qwen3 vocab): use the
        // pinned Qwen3 tokenizer from the manifest, never the Qwen3.5 chat
        // tokenizer. Feeding Qwen3.5 special-token ids to the Qwen3 reranker
        // failed with "token id 248045 is outside the vocabulary".
        let tokenizer_path = self.resolve_tokenizer(None, "qwen3-embedding-0.6b", Some("qwen3"))?;
        let tokenizer = TokenizerAdapter::from_file(&tokenizer_path).map_err(|e| {
            format!(
                "cannot load tokenizer {}: {e}",
                tokenizer_path.display()
            )
        })?;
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
        caller_limit: Option<usize>,
        caller_rerank: Option<bool>,
    ) -> Result<(Vec<RetrievedChunk>, Vec<InspectorHitDto>), String> {
        self.reload_config_if_changed()?;
        let cfg = self.current_config();
        self.retrieve_with_config(query, &cfg, caller_limit, caller_rerank)
    }

    /// Retrieval against an explicit (effective) config: the inspector
    /// path passes the global config with caller overrides, while `ask`
    /// passes the conversation-effective config with no caller overrides
    /// so per-conversation `rag_top_k`/`rerank` actually take effect.
    fn retrieve_with_config(
        &self,
        query: &str,
        cfg: &Config,
        caller_limit: Option<usize>,
        caller_rerank: Option<bool>,
    ) -> Result<(Vec<RetrievedChunk>, Vec<InspectorHitDto>), String> {
        if !cfg.rag.enabled {
            return Err("RAG is disabled in settings (rag.enabled=false)".to_string());
        }
        let mut er = effective_retrieval(
            cfg,
            caller_rerank,
            self.inner.paths.reranker_model().is_file(),
        );
        if let Some(limit) = caller_limit {
            er.limit = limit;
            er.pool = if er.rerank {
                (cfg.rerank.top_n as usize).max(limit)
            } else {
                limit
            };
        }
        let limit = er.limit;
        let rerank = er.rerank;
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
            let pool = er.pool;
            let mut hits = hybrid_search_with_k(
                store,
                query,
                &query_embedding,
                &model_id,
                er.candidates,
                er.candidates,
                pool,
                er.rrf_k,
            )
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

    /// Citation-grounded ask over the conversation-effective config:
    /// retrieval limit / rerank / sampling all come from
    /// `effective_config(conversation_id)` (per-conversation overrides
    /// included) — there are no caller overrides on this path.
    pub fn ask(&self, query: &str, conversation_id: Option<&str>) -> Result<AnswerDto, String> {
        self.reload_config_if_changed()?;
        let eff = self.effective_config(conversation_id)?;
        if !eff.rag.enabled {
            return Ok(AnswerDto {
                outcome: "abstained".into(),
                text: String::new(),
                citations: Vec::new(),
                dropped_sentences: 0,
                abstain_reason: Some("no_sources".into()),
            });
        }
        // Retrieval knobs resolve purely from the effective config
        // (rag.top_k already carries any rag_top_k override; rerank via
        // effective_retrieval with no caller override).
        let er = effective_retrieval(&eff, None, self.inner.paths.reranker_model().is_file());
        if er.limit == 0 {
            return Ok(AnswerDto {
                outcome: "abstained".into(),
                text: String::new(),
                citations: Vec::new(),
                dropped_sentences: 0,
                abstain_reason: Some("no_sources".into()),
            });
        }
        // NOTE: persona/chat system prompt does not affect the ask generator
        // prompt — inf-rag's cite.rs builds its own prompt (tiered by design).
        let (retrieved, hit_dtos) =
            self.retrieve_with_config(query, &eff, Some(er.limit), Some(er.rerank))?;
        if retrieved.is_empty() {
            return Ok(AnswerDto {
                outcome: "abstained".into(),
                text: String::new(),
                citations: Vec::new(),
                dropped_sentences: 0,
                abstain_reason: Some("no_sources".into()),
            });
        }
        let default_id = if eff.models.default.trim().is_empty() {
            None
        } else {
            Some(eff.models.default.as_str())
        };
        let chat = self.ensure_chat_for(default_id)?;
        let gen = EngineGenerator {
            engine: chat,
            temperature: eff.sampling.temperature as f32,
            top_p: Some(eff.sampling.top_p as f32),
            top_k: Some(i64::from(eff.sampling.top_k)),
            min_p: Some(eff.sampling.min_p),
        };
        match answer_with_citations(&gen, query, &retrieved)? {
            AnswerOutcome::Answered {
                text,
                citations,
                dropped_sentences,
            } => Ok(AnswerDto {
                outcome: "answered".into(),
                text,
                // chat.citations=false: citations were still validated
                // internally by inf-rag; they are just not surfaced.
                citations: if eff.chat.citations {
                    citations
                } else {
                    Vec::new()
                }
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

    fn manifest_entries(&self) -> Result<Vec<ManifestEntry>, String> {
        parse_manifest_entries(&self.inner.paths.manifest())
    }

    fn registry_path(&self) -> PathBuf {
        self.inner.paths.models_dir.join("user-models.json")
    }

    /// Lenient per-entry registry parse (panel D4c): entries that fail to
    /// deserialize or fail containment validation (unsafe `file` /
    /// `tokenizer_file`, empty id/file) are skipped individually instead
    /// of failing the whole list/resolve call. A malformed top-level
    /// document still errors.
    fn load_registry(&self) -> Result<UserRegistry, String> {
        let path = self.registry_path();
        if !path.exists() {
            return Ok(UserRegistry { models: Vec::new() });
        }
        let raw = std::fs::read_to_string(&path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let value: serde_json::Value =
            serde_json::from_str(&raw).map_err(|e| format!("user-models parse: {e}"))?;
        let entries = value
            .get("models")
            .and_then(|m| m.as_array())
            .ok_or("user-models parse: models array missing")?;
        let models = entries
            .iter()
            .filter_map(|entry| serde_json::from_value::<RegistryEntry>(entry.clone()).ok())
            .filter(|entry| {
                !entry.id.is_empty()
                    && !entry.file.is_empty()
                    && !is_unsafe_relative(&entry.file)
                    && entry
                        .tokenizer_file
                        .as_deref()
                        .is_none_or(|t| !is_unsafe_relative(t))
            })
            .collect();
        Ok(UserRegistry { models })
    }

    // 8 args: id/file/path/pin/flags/size are independent DTO inputs.
    #[allow(clippy::too_many_arguments)]
    fn model_dto_for(
        &self,
        id: &str,
        file: &str,
        full: &Path,
        sha256: Option<&str>,
        imported: bool,
        verify: bool,
        manifest_size: Option<u64>,
    ) -> Result<ModelDto, String> {
        let present = full.is_file();
        // Present files report their real size; missing files report the
        // manifest-pinned size so the P9 download offer can show GB
        // before anything is downloaded (FirstRun research directive 3).
        let size_bytes = std::fs::metadata(full)
            .ok()
            .filter(|_| present)
            .map(|m| m.len())
            .or(manifest_size.filter(|s| *s > 0));
        let verified = if verify && present {
            match (sha256, sha256_file(full)) {
                (Some(pin), Ok(actual)) => Some(actual.eq_ignore_ascii_case(pin)),
                (_, Err(e)) => return Err(e),
                _ => Some(false),
            }
        } else {
            None
        };
        // file_name is the registry/manifest relative `file` value verbatim
        // (e.g. `imported/<name>.gguf`), matching import_model's DTO.
        let file_name = file.to_string();
        Ok(ModelDto {
            id: id.to_string(),
            file_name,
            present,
            size_bytes,
            verified,
            imported,
        })
    }

    pub fn list_models(&self, verify: bool) -> Result<Vec<ModelDto>, String> {
        let mut out = Vec::new();
        for entry in self.manifest_entries()? {
            // ADR 0005: manifest paths must stay inside the models root.
            if is_unsafe_relative(&entry.file) {
                out.push(ModelDto {
                    id: entry.id,
                    file_name: entry.file,
                    present: false,
                    size_bytes: None,
                    verified: if verify { Some(false) } else { None },
                    imported: false,
                });
                continue;
            }
            let full = self.inner.paths.model_path(&entry.file);
            out.push(self.model_dto_for(
                &entry.id,
                &entry.file,
                &full,
                entry.sha256.as_deref(),
                false,
                verify,
                entry.size_bytes,
            )?);
        }
        let registry = self.load_registry()?;
        for entry in &registry.models {
            // Skip individually-invalid entries (bad containment) instead
            // of failing the whole listing (panel D4c).
            let full = match contained_models_path(&self.inner.paths.models_dir, &entry.file) {
                Ok(f) => f,
                Err(_) => continue,
            };
            out.push(self.model_dto_for(
                &entry.id,
                &entry.file,
                &full,
                entry.sha256.as_deref(),
                true,
                verify,
                None,
            )?);
        }
        Ok(out)
    }

    /// Explicit, cancellable, resumable model download/repair (ADR 0006,
    /// P9 Option-A): ONLY on this explicit call, never at startup. The
    /// caller (lib.rs) owns `request_id` (`download:<id>`) so
    /// `cancel_download` flips the same flag; this method registers it
    /// before any network/shop work and always unregisters on exit.
    /// `on_event` receives progress per chunk plus exactly one terminal
    /// event (`done` or `error`). Dest is ALWAYS the writable primary
    /// `models_dir/<file>` (never the bundled dir); bytes land in
    /// `<file>.part` beside it, are SHA-256-verified, then atomically
    /// renamed into place. Cancel/network errors keep `.part` for resume.
    /// Runs blocking IO + reqwest-blocking: callers must invoke it from
    /// `spawn_blocking`/a std thread, never the async runtime directly.
    pub fn download_model<F>(&self, id: &str, request_id: &str, on_event: F) -> Result<(), String>
    where
        F: Fn(DownloadEventDto) + Send + 'static,
    {
        let flag = self.register_cancel(request_id);
        let emit: Arc<dyn Fn(DownloadEventDto) + Send> = Arc::new(on_event);
        let result = self.download_model_inner(id, &flag, &emit);
        self.unregister_cancel(request_id);
        result
    }

    fn download_model_inner(
        &self,
        id: &str,
        flag: &AtomicBool,
        emit: &Arc<dyn Fn(DownloadEventDto) + Send>,
    ) -> Result<(), String> {
        // Error path helper: terminal event (error set) + Err(msg).
        macro_rules! fail {
            ($downloaded:expr, $total:expr, $msg:expr) => {{
                let msg: String = $msg;
                emit(DownloadEventDto {
                    id: id.to_string(),
                    downloaded: $downloaded,
                    total: $total,
                    done: false,
                    error: Some(msg.clone()),
                });
                return Err(msg);
            }};
        }
        let entries = match self.manifest_entries() {
            Ok(entries) => entries,
            Err(e) => fail!(0, 0, e),
        };
        let entry = match entries.iter().find(|e| e.id == id) {
            Some(entry) => entry.clone(),
            None => fail!(0, 0, format!("unknown model {id:?}")),
        };
        let url = match entry
            .url
            .as_deref()
            .map(str::trim)
            .filter(|u| !u.is_empty())
        {
            Some(url) if url.starts_with("https://") || url.starts_with("http://") => {
                url.to_string()
            }
            _ => fail!(
                0,
                0,
                format!("model {id:?} has no download url in the manifest")
            ),
        };
        let pin = match entry
            .sha256
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(pin) => pin.to_ascii_lowercase(),
            None => {
                fail!(0, 0, format!("model {id:?} has no sha256 pin in the manifest; refusing unverified download"))
            }
        };
        if entry.file.trim().is_empty() || is_unsafe_relative(&entry.file) {
            fail!(
                0,
                0,
                format!(
                    "model {id:?} file {:?} escapes the models directory",
                    entry.file
                )
            );
        }
        // Destination is always the writable primary models_dir (never
        // the read-only bundled dir); contained_models_path re-checks
        // containment whenever the destination already exists.
        let dest = match contained_models_path(&self.inner.paths.models_dir, &entry.file) {
            Ok(dest) => dest,
            Err(e) => fail!(0, entry.size_bytes.unwrap_or(0), e),
        };
        // Already present and verified: done immediately, no network.
        if dest.is_file() {
            if let Ok(actual) = sha256_file(&dest) {
                if actual.eq_ignore_ascii_case(&pin) {
                    let len = std::fs::metadata(&dest).map(|m| m.len()).unwrap_or(0);
                    emit(DownloadEventDto {
                        id: id.to_string(),
                        downloaded: len,
                        total: entry.size_bytes.unwrap_or(len),
                        done: true,
                        error: None,
                    });
                    return Ok(());
                }
            }
        }
        if let Some(parent) = dest.parent() {
            if let Err(e) = std::fs::create_dir_all(parent) {
                fail!(
                    0,
                    entry.size_bytes.unwrap_or(0),
                    format!("cannot create {}: {e}", parent.display())
                );
            }
        }
        let part = download_part_path(&dest);
        let mut part_len = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
        if part_len > 0 {
            if let Some(size) = entry.size_bytes {
                if part_len > size {
                    let _ = std::fs::remove_file(&part);
                    part_len = 0;
                } else if part_len == size {
                    // Crashed after a complete download, before rename:
                    // verify + install without network when it matches;
                    // a mismatch deletes .part (finalize) and we restart.
                    match finalize_download(&part, &dest, &pin) {
                        Ok(()) => {
                            emit(DownloadEventDto {
                                id: id.to_string(),
                                downloaded: part_len,
                                total: part_len,
                                done: true,
                                error: None,
                            });
                            return Ok(());
                        }
                        Err(e) if e.contains("mismatch") => part_len = 0,
                        Err(e) => fail!(part_len, size, e),
                    }
                }
            }
        }
        if flag.load(std::sync::atomic::Ordering::Relaxed) {
            fail!(
                part_len,
                entry.size_bytes.unwrap_or(0),
                "cancelled".to_string()
            );
        }
        let client = match reqwest::blocking::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(30))
            .build()
        {
            Ok(client) => client,
            Err(e) => {
                fail!(
                    part_len,
                    entry.size_bytes.unwrap_or(0),
                    format!("download client: {e}")
                )
            }
        };
        let mut builder = client.get(&url);
        if part_len > 0 {
            builder = builder.header(reqwest::header::RANGE, format!("bytes={part_len}-"));
        }
        let mut resp = match builder.send() {
            Ok(resp) => resp,
            Err(e) => {
                fail!(
                    part_len,
                    entry.size_bytes.unwrap_or(0),
                    format!("download failed for {id:?}: {e}")
                )
            }
        };
        let mut status = resp.status().as_u16();
        let mut action = resume_action(part_len, status);
        if action == ResumeAction::Error && status == 416 && part_len > 0 {
            // Range past EOF: a complete `.part` whose manifest size was
            // absent, so the size shortcut above could not finalize it.
            // Verify + install the `.part` as-is; on mismatch discard it
            // and restart fresh without Range. Never dead-end (panel R1 #4).
            match finalize_download(&part, &dest, &pin) {
                Ok(()) => {
                    emit(DownloadEventDto {
                        id: id.to_string(),
                        downloaded: part_len,
                        total: part_len,
                        done: true,
                        error: None,
                    });
                    return Ok(());
                }
                Err(_) => {
                    let _ = std::fs::remove_file(&part);
                    part_len = 0;
                    match client.get(&url).send() {
                        Ok(fresh) => {
                            resp = fresh;
                            status = resp.status().as_u16();
                            action = resume_action(0, status);
                        }
                        Err(e) => {
                            fail!(
                                0,
                                entry.size_bytes.unwrap_or(0),
                                format!("download failed for {id:?}: {e}")
                            )
                        }
                    }
                }
            }
        }
        if action == ResumeAction::Error {
            fail!(
                part_len,
                entry.size_bytes.unwrap_or(0),
                format!("download failed for {id:?}: HTTP {status}")
            );
        }
        let total = download_total(part_len, action, resp.content_length(), entry.size_bytes);
        let mut downloaded = if action == ResumeAction::Append {
            part_len
        } else {
            0
        };
        let mut file = match match action {
            ResumeAction::Append => std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&part),
            _ => std::fs::OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&part),
        } {
            Ok(file) => file,
            Err(e) => {
                fail!(
                    downloaded,
                    total,
                    format!("cannot write {}: {e}", part.display())
                )
            }
        };
        emit(DownloadEventDto {
            id: id.to_string(),
            downloaded,
            total,
            done: false,
            error: None,
        });
        let mut buf = [0u8; 256 * 1024];
        loop {
            if flag.load(std::sync::atomic::Ordering::Relaxed) {
                drop(file);
                fail!(downloaded, total, "cancelled".to_string());
            }
            match resp.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if let Err(e) = file.write_all(&buf[..n]) {
                        drop(file);
                        fail!(
                            downloaded,
                            total,
                            format!("cannot write {}: {e}", part.display())
                        );
                    }
                    downloaded = downloaded.saturating_add(n as u64);
                    emit(DownloadEventDto {
                        id: id.to_string(),
                        downloaded,
                        total,
                        done: false,
                        error: None,
                    });
                }
                Err(e) => {
                    drop(file);
                    fail!(
                        downloaded,
                        total,
                        format!("download failed for {id:?}: {e}")
                    );
                }
            }
        }
        if let Err(e) = file.flush() {
            drop(file);
            fail!(
                downloaded,
                total,
                format!("cannot write {}: {e}", part.display())
            );
        }
        drop(file);
        match finalize_download(&part, &dest, &pin) {
            Ok(()) => {
                emit(DownloadEventDto {
                    id: id.to_string(),
                    downloaded,
                    total: if total == 0 { downloaded } else { total },
                    done: true,
                    error: None,
                });
                Ok(())
            }
            Err(e) => fail!(downloaded, total, e),
        }
    }

    pub fn resolve_model(&self, id: &str) -> Result<ResolvedModel, String> {
        let mut available: Vec<String> = Vec::new();
        for entry in self.manifest_entries()? {
            available.push(entry.id.clone());
            if entry.id == id && !is_unsafe_relative(&entry.file) {
                let path = self.inner.paths.model_path(&entry.file);
                let tokenizer =
                    self.resolve_tokenizer(entry.tokenizer.as_deref(), id, entry.arch.as_deref())?;
                return Ok(ResolvedModel {
                    id: id.to_string(),
                    path,
                    tokenizer,
                });
            }
        }
        let registry = self.load_registry()?;
        for entry in &registry.models {
            available.push(entry.id.clone());
            if entry.id == id {
                let path = contained_models_path(&self.inner.paths.models_dir, &entry.file)
                    .map_err(|e| format!("model {id:?} registry path rejected: {e}"))?;
                let tokenizer = self.resolve_tokenizer(
                    entry.tokenizer_file.as_deref(),
                    id,
                    entry.arch.as_deref(),
                )?;
                return Ok(ResolvedModel {
                    id: id.to_string(),
                    path,
                    tokenizer,
                });
            }
        }
        Err(format!(
            "unknown model {id:?} (available: {})",
            if available.is_empty() {
                "none".to_string()
            } else {
                available.join(", ")
            }
        ))
    }

    /// Canonicalize `name` under the models dir and require containment
    /// (mirrors `contained_models_path`); the file must exist. The
    /// writable primary dir is preferred; the read-only bundled dir is
    /// accepted as a second containment root (P9a) — an escaping file in
    /// the primary is still rejected, never masked by the bundled copy.
    fn contained_existing_path(&self, name: &str) -> Result<PathBuf, String> {
        if is_unsafe_relative(name) {
            return Err(format!(
                "tokenizer file {name:?} escapes the models directory"
            ));
        }
        let mut roots: Vec<&Path> = vec![self.inner.paths.models_dir.as_path()];
        if let Some(bundled) = self.inner.paths.bundled_models_dir.as_deref() {
            roots.push(bundled);
        }
        for root_dir in roots {
            let joined = root_dir.join(name);
            if !joined.is_file() {
                continue;
            }
            let canon = joined
                .canonicalize()
                .map_err(|e| format!("{}: {e}", joined.display()))?;
            let root = root_dir
                .canonicalize()
                .map_err(|e| format!("{}: {e}", root_dir.display()))?;
            if canon.starts_with(&root) {
                return Ok(canon);
            }
            // Present but escaping (e.g. symlink out): reject outright.
            return Err(format!(
                "tokenizer file {name:?} escapes the models directory"
            ));
        }
        Err(format!(
            "tokenizer file {name:?} not found in models directory"
        ))
    }

    /// Tokenizer resolution (panel D5): an explicit entry tokenizer must
    /// exist and be contained under the canonical models dir. Without
    /// one, `qwen3`-arch models look for a Qwen3 (not Qwen3.5) tokenizer
    /// in the manifest and otherwise fail specifically — the bundled
    /// Qwen3.5 tokenizer is NOT silently substituted. `qwen35` (and
    /// unknown-arch legacy entries) keep the bundled fallback.
    fn resolve_tokenizer(
        &self,
        entry_tokenizer: Option<&str>,
        id: &str,
        arch: Option<&str>,
    ) -> Result<PathBuf, String> {
        if let Some(name) = entry_tokenizer {
            return self
                .contained_existing_path(name)
                .map_err(|e| format!("model {id:?} tokenizer: {e}"));
        }
        if arch == Some("qwen3") {
            if let Ok(entries) = self.manifest_entries() {
                for entry in &entries {
                    let is_qwen3_tokenizer_entry = entry.arch.as_deref() == Some("qwen3")
                        && (entry.role.as_deref() == Some("tokenizer")
                            || entry.file.to_ascii_lowercase().ends_with(".json"));
                    if is_qwen3_tokenizer_entry {
                        if let Ok(path) = self.contained_existing_path(&entry.file) {
                            return Ok(path);
                        }
                    }
                    let lowered = entry.id.to_ascii_lowercase();
                    let id_matches =
                        lowered.starts_with("qwen3-") && !lowered.starts_with("qwen3.5");
                    if id_matches {
                        if let Some(name) = entry.tokenizer.as_deref() {
                            if let Ok(path) = self.contained_existing_path(name) {
                                return Ok(path);
                            }
                        }
                    }
                }
            }
            return Err(format!(
                "Qwen3 model '{id}' needs a tokenizer file: import placed none; \
                 bundled Qwen3.5 tokenizer is not compatible"
            ));
        }
        self.contained_existing_path(TOKENIZER_FILE).map_err(|_| {
            format!("model {id:?} needs a tokenizer file (looked for {TOKENIZER_FILE} in models)")
        })
    }

    pub fn import_model(&self, source_path: &str) -> Result<ModelDto, String> {
        let source = Path::new(source_path)
            .canonicalize()
            .map_err(|e| format!("cannot read {source_path}: {e}"))?;
        if !source.is_file() {
            return Err(format!("not a file: {source_path}"));
        }
        let ext_ok = source
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
        if !ext_ok {
            return Err(format!("not a .gguf file: {source_path}"));
        }
        // Metadata-only: Gguf::open mmaps and parses the header (validated
        // tensor extents) without loading weights. fs::read is avoided.
        let gguf = Gguf::open(&source).map_err(|e| format!("not a valid GGUF file: {e}"))?;
        let meta = gguf.meta();
        let arch = meta
            .metadata_string("general.architecture")
            .ok_or_else(|| "GGUF has no general.architecture metadata".to_string())?
            .to_string();
        // Exactly the arch strings Model::load dispatches on.
        if arch != inf_engine::arch::qwen3::ARCHITECTURE
            && arch != inf_engine::arch::qwen35::ARCHITECTURE
        {
            return Err(format!(
                "unsupported architecture {arch:?}: Minerva imports Qwen3/Qwen3.5 text GGUF files only"
            ));
        }
        let file_type = meta
            .metadata_u64("general.file_type")
            .ok_or_else(|| "GGUF has no general.file_type (quantization) metadata".to_string())?;
        if file_type > 43 {
            return Err(format!(
                "unsupported general.file_type {file_type}: ggml_type ids run 0..=43"
            ));
        }
        let quant = u32::try_from(file_type)
            .ok()
            .and_then(DType::from_id)
            .map(|d| d.name().to_string())
            .unwrap_or_else(|| file_type.to_string());
        // Files are user-picked local models (up to ~2GB); streaming hash.
        let sha = sha256_file(&source)?;
        let stem = source
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let slug = sanitize_model_slug(&stem);
        // Serialize the whole dedupe + copy + registry read-modify-write
        // (panel D4a) so concurrent imports cannot race on ids/tmp names.
        let _registry_guard = self.inner.registry_lock.lock().map_err(|e| e.to_string())?;
        let mut taken: HashSet<String> = HashSet::new();
        for e in self.manifest_entries()? {
            taken.insert(e.id);
        }
        for e in &self.load_registry()?.models {
            taken.insert(e.id.clone());
        }
        let mut dest_id = slug.clone();
        let mut n = 2u32;
        while taken.contains(&dest_id) {
            dest_id = format!("{slug}-{n}");
            n += 1;
        }
        let short = &sha[..8.min(sha.len())];
        let dest_name = format!("{dest_id}-{short}.gguf");
        let imported_dir = self.inner.paths.models_dir.join("imported");
        std::fs::create_dir_all(&imported_dir)
            .map_err(|e| format!("cannot create {}: {e}", imported_dir.display()))?;
        let dest = imported_dir.join(&dest_name);
        let skip_copy = dest.is_file() && sha256_file(&dest).ok().as_deref() == Some(sha.as_str());
        if !skip_copy {
            std::fs::copy(&source, &dest)
                .map_err(|e| format!("cannot copy model into {}: {e}", dest.display()))?;
        }
        // Verify the copied destination against the source hash (panel
        // D4b): `verified: true` below comes only from this match, and a
        // mismatch deletes the destination and fails the import.
        let dest_sha = sha256_file(&dest)?;
        if dest_sha != sha {
            let _ = std::fs::remove_file(&dest);
            return Err(format!(
                "imported model sha256 mismatch: source {sha} != destination {dest_sha} ({} deleted)",
                dest.display()
            ));
        }
        let mut registry = self.load_registry()?;
        registry.models.push(RegistryEntry {
            id: dest_id.clone(),
            file: format!("imported/{dest_name}"),
            sha256: Some(sha.clone()),
            arch: Some(arch),
            quant: Some(quant),
            tokenizer_file: None,
        });
        let registry_json = serde_json::to_string_pretty(&registry)
            .map_err(|e| format!("cannot serialize user-models: {e}"))?;
        let tmp_name = format!(
            "user-models.json.tmp-{}-{}",
            std::process::id(),
            REGISTRY_TMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        );
        let tmp = self.inner.paths.models_dir.join(tmp_name);
        std::fs::write(&tmp, &registry_json)
            .map_err(|e| format!("cannot write {}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, self.registry_path())
            .map_err(|e| format!("cannot finalize user-models.json: {e}"))?;
        let size = std::fs::metadata(&source).map(|m| m.len()).ok();
        Ok(ModelDto {
            id: dest_id,
            // Same construction as the registry `file` value pushed above
            // and as list_models returns for imported entries.
            file_name: format!("imported/{dest_name}"),
            present: true,
            size_bytes: size,
            verified: Some(true),
            imported: true,
        })
    }

    // -- personas / themes / recipes ----------------------------------------

    fn config_dir(&self) -> PathBuf {
        self.inner
            .paths
            .config_path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."))
    }

    fn personas_dir_resolved(&self, cfg: &Config) -> PathBuf {
        let dir = Path::new(&cfg.personas.dir);
        if dir.is_absolute() {
            dir.to_path_buf()
        } else {
            self.config_dir().join(dir)
        }
    }

    fn persona_roots(&self, cfg: &Config) -> Vec<PathBuf> {
        dedupe_paths(vec![
            self.personas_dir_resolved(cfg),
            self.inner.paths.root.join("personas"),
        ])
    }

    fn theme_roots(&self) -> Vec<PathBuf> {
        dedupe_paths(vec![
            self.config_dir().join("themes"),
            self.inner.paths.root.join("themes"),
        ])
    }

    fn recipe_roots(&self) -> Vec<PathBuf> {
        dedupe_paths(vec![
            self.config_dir().join("recipes"),
            self.inner.paths.root.join("recipes"),
        ])
    }

    pub fn list_personas(&self) -> Result<PersonaListDto, String> {
        let cfg = self.current_config();
        let (personas, warnings) = discover_personas(&self.persona_roots(&cfg));
        let personas = ensure_default_persona(personas, &cfg);
        Ok(PersonaListDto {
            personas: personas.into_iter().map(persona_to_dto).collect(),
            warnings,
        })
    }

    pub fn save_persona(&self, persona: PersonaDto) -> Result<(), String> {
        let cfg = self.current_config();
        let persona = Persona {
            id: persona.id,
            name: persona.name,
            system_prompt: persona.system_prompt,
        };
        persona.validate().map_err(|e| e.to_string())?;
        let dir = self.personas_dir_resolved(&cfg);
        std::fs::create_dir_all(&dir)
            .map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
        let path = dir.join(format!("{}.json", persona.id));
        let text = serde_json::to_string_pretty(&persona)
            .map_err(|e| format!("cannot serialize persona: {e}"))?;
        std::fs::write(&path, text).map_err(|e| format!("cannot write {}: {e}", path.display()))
    }

    pub fn list_theme_packs(&self) -> Result<ThemePackListDto, String> {
        let (packs, warnings) = discover_theme_packs(&self.theme_roots());
        Ok(ThemePackListDto {
            packs: packs.into_iter().map(theme_to_dto).collect(),
            warnings,
        })
    }

    pub fn list_recipes(&self) -> Result<RecipeListDto, String> {
        let (recipes, warnings) = discover_recipes(&self.recipe_roots());
        let values = recipes
            .iter()
            .map(|r| serde_json::to_value(r).unwrap_or(serde_json::Value::Null))
            .collect();
        Ok(RecipeListDto {
            recipes: values,
            warnings,
        })
    }

    pub fn apply_recipe(&self, recipe_json: &str) -> Result<ConfigDto, String> {
        self.reload_config_if_changed()?;
        let recipe = Recipe::from_json_str(recipe_json).map_err(|e| e.to_string())?;
        let mut cfg = self.current_config();
        recipe.apply_to(&mut cfg);
        cfg.validate().map_err(|e| e.to_string())?;
        self.persist_and_swap(cfg)
    }

    pub fn export_recipe(&self, name: &str) -> Result<String, String> {
        self.reload_config_if_changed()?;
        let cfg = self.current_config();
        let recipe = Recipe {
            schema_version: 1,
            name: name.to_string(),
            persona_id: Some(cfg.personas.default.clone()),
            theme: Some(cfg.ui.theme.clone()),
            model_id: Some(cfg.models.default.clone()),
            sampling: Some(cfg.sampling.clone()),
            rag: Some(cfg.rag.clone()),
        };
        recipe.to_json_string().map_err(|e| e.to_string())
    }

    /// Persona system prompt beats `chat.system_prompt` (name it: persona
    /// wins when its id resolves; otherwise the chat prompt).
    pub fn effective_system_prompt(&self, eff: &Config) -> String {
        let (personas, _warnings) = discover_personas(&self.persona_roots(eff));
        if let Some(p) = personas.iter().find(|p| p.id == eff.personas.default) {
            return p.system_prompt.clone();
        }
        eff.chat.system_prompt.clone()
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
            root: dir.clone(),
            config_path: dir.join("config.toml"),
            portable: false,
            bundled_models_dir: None,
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
    fn temp_dir(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "inf-p8-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }

    fn temp_paths(dir: &Path) -> Paths {
        Paths {
            models_dir: dir.join("models"),
            rag_db: dir.join("rag.sqlite"),
            app_db: dir.join("app.sqlite"),
            documents_root: dir.to_path_buf(),
            root: dir.to_path_buf(),
            config_path: dir.join("config.toml"),
            portable: false,
            bundled_models_dir: None,
        }
    }

    #[test]
    fn portable_helpers() {
        let dir = temp_dir("portable");
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(portable_config_in(&dir), None);
        std::fs::write(dir.join("config.toml"), "").unwrap();
        assert_eq!(portable_config_in(&dir), Some(dir.join("config.toml")));
        let (path, portable) = resolve_config_for(None, &dir, Some(dir.join("xdg")));
        assert!(portable);
        assert_eq!(path, dir.join("config.toml"));
        let (path, portable) =
            resolve_config_for(Some(dir.join("exp.toml")), &dir, Some(dir.join("xdg")));
        assert!(!portable);
        assert_eq!(path, dir.join("exp.toml"));
        let empty = temp_dir("empty");
        std::fs::create_dir_all(&empty).unwrap();
        let (path, portable) = resolve_config_for(None, &empty, Some(empty.join("xdg")));
        assert!(!portable);
        assert_eq!(path, empty.join("xdg/inf-pipeline/config.toml"));
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&empty);
    }

    #[test]
    fn portable_models_dir_resolution() {
        let cfg_dir = Path::new("/usb/app");
        assert_eq!(
            portable_models_dir(cfg_dir, "models", None),
            PathBuf::from("/usb/app/models")
        );
        assert_eq!(
            portable_models_dir(cfg_dir, "/abs/models", None),
            PathBuf::from("/abs/models")
        );
        assert_eq!(
            portable_models_dir(cfg_dir, "models", Some(PathBuf::from("/env/models"))),
            PathBuf::from("/env/models")
        );
        assert_eq!(migrated_theme_setting(Some("light")), Some("light".into()));
        assert_eq!(migrated_theme_setting(Some("dark")), Some("dark".into()));
        assert_eq!(migrated_theme_setting(Some("midnight-amber")), None);
        assert_eq!(migrated_theme_setting(None), None);
    }

    #[test]
    fn resolve_base_dev_root_with_manifest_wins() {
        let base = temp_dir("resolve-dev");
        let dev_root = base.join("checkout");
        let exe_dir = base.join("bin");
        let platform = base.join("platform-data");
        std::fs::create_dir_all(dev_root.join("models")).unwrap();
        std::fs::write(dev_root.join("models/manifest.json"), "{}").unwrap();
        // Packaged layout also present: dev must still win, bundled None.
        std::fs::create_dir_all(base.join("share/inf-pipeline/models")).unwrap();
        std::fs::write(base.join("share/inf-pipeline/models/manifest.json"), "{}").unwrap();
        std::fs::create_dir_all(&exe_dir).unwrap();
        let resolved = resolve_base(None, None, Some(dev_root.clone()), &exe_dir, &platform);
        assert_eq!(resolved.root, dev_root);
        assert_eq!(resolved.models_dir, dev_root.join("models"));
        assert_eq!(resolved.data_dir, dev_root.join("apps/desktop/.data"));
        assert_eq!(resolved.bundled_models_dir, None);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn resolve_base_packaged_share_layout_when_dev_manifest_absent() {
        let base = temp_dir("resolve-packaged");
        let dev_root = base.join("checkout");
        let exe_dir = base.join("bin");
        let platform = base.join("platform-data");
        std::fs::create_dir_all(dev_root.join("models")).unwrap();
        std::fs::create_dir_all(&exe_dir).unwrap();
        let bundled_dir = base.join("share/inf-pipeline/models");
        std::fs::create_dir_all(&bundled_dir).unwrap();
        std::fs::write(bundled_dir.join("manifest.json"), "{}").unwrap();
        let resolved = resolve_base(None, None, Some(dev_root), &exe_dir, &platform);
        let expected_bundled = bundled_dir.canonicalize().unwrap();
        assert_eq!(resolved.bundled_models_dir, Some(expected_bundled.clone()));
        assert_eq!(
            resolved.root,
            expected_bundled.parent().unwrap().to_path_buf()
        );
        assert_eq!(resolved.models_dir, platform.join("models"));
        assert_eq!(resolved.data_dir, platform);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn resolve_base_env_override_still_wins() {
        let base = temp_dir("resolve-env");
        let dev_root = base.join("checkout");
        let exe_dir = base.join("bin");
        let platform = base.join("platform-data");
        std::fs::create_dir_all(dev_root.join("models")).unwrap();
        std::fs::write(dev_root.join("models/manifest.json"), "{}").unwrap();
        std::fs::create_dir_all(&exe_dir).unwrap();
        // INF_MODELS_DIR wins over dev + packaged layouts.
        let env_models = base.join("elsewhere/models");
        let resolved = resolve_base(
            None,
            Some(env_models.clone()),
            Some(dev_root.clone()),
            &exe_dir,
            &platform,
        );
        assert_eq!(resolved.models_dir, env_models);
        assert_eq!(resolved.bundled_models_dir, None);
        assert_eq!(resolved.data_dir, dev_root.join("apps/desktop/.data"));
        // INF_WORKSPACE_ROOT wins and derives models/data beneath it.
        let env_root = base.join("ws");
        let resolved = resolve_base(
            Some(env_root.clone()),
            None,
            Some(dev_root),
            &exe_dir,
            &platform,
        );
        assert_eq!(resolved.root, env_root);
        assert_eq!(resolved.models_dir, env_root.join("models"));
        assert_eq!(resolved.data_dir, env_root.join("apps/desktop/.data"));
        assert_eq!(resolved.bundled_models_dir, None);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn backend_choice_precedence_config_then_profile_then_cpu() {
        // Explicit config wins over profile.
        assert_eq!(backend_choice("cpu", Some("gpu")), BackendChoice::Cpu);
        assert_eq!(backend_choice("gpu", Some("cpu")), BackendChoice::Gpu);
        assert_eq!(backend_choice("GPU", None), BackendChoice::Gpu);
        assert_eq!(backend_choice("wgpu", None), BackendChoice::Gpu);
        // Auto defers to the FirstRun profile; unresolved auto is CPU
        // (measured wgpu decode is slower today, ADR 0017).
        assert_eq!(backend_choice("auto", Some("gpu")), BackendChoice::Gpu);
        assert_eq!(backend_choice("auto", Some("cpu")), BackendChoice::Cpu);
        assert_eq!(backend_choice("auto", Some("balanced")), BackendChoice::Cpu);
        assert_eq!(backend_choice("auto", None), BackendChoice::Cpu);
        assert_eq!(backend_choice("", Some("gpu")), BackendChoice::Gpu);
    }

    #[test]
    fn resolve_base_empty_env_counts_as_unset() {
        // `INF_MODELS_DIR=` (empty) must not hijack packaged probing.
        let base = temp_dir("resolve-empty-env");
        let dev_root = base.join("checkout");
        let exe_dir = base.join("bin");
        let platform = base.join("platform-data");
        let bundled = exe_dir.join("../lib/Inf-Pipeline/resources/models");
        std::fs::create_dir_all(&bundled).unwrap();
        std::fs::write(bundled.join("manifest.json"), "{}").unwrap();
        let resolved = resolve_base(
            Some(PathBuf::new()),
            Some(PathBuf::new()),
            Some(dev_root),
            &exe_dir,
            &platform,
        );
        assert!(
            resolved.bundled_models_dir.is_some(),
            "empty env must fall through to packaged probing: {resolved:?}"
        );
        assert_eq!(resolved.models_dir, platform.join("models"));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn selftest_bundle_problems_rejects_empty_and_pinless_bundles() {
        let entry = |bundle: bool, sha256: Option<&str>| ManifestEntry {
            id: "m".to_string(),
            file: "m.gguf".to_string(),
            url: None,
            sha256: sha256.map(str::to_string),
            tokenizer: None,
            arch: None,
            role: None,
            bundle,
            size_bytes: None,
        };
        // No bundle entries at all -> fail (verifies nothing).
        assert_eq!(selftest_bundle_problems(&[]).len(), 1);
        assert_eq!(selftest_bundle_problems(&[entry(false, None)]).len(), 1);
        // Pinless bundle entry -> fail.
        assert_eq!(selftest_bundle_problems(&[entry(true, None)]).len(), 1);
        assert_eq!(
            selftest_bundle_problems(&[entry(true, Some("  "))]).len(),
            1
        );
        // Pinned bundle entry -> no problems.
        assert!(selftest_bundle_problems(&[entry(true, Some("ab12"))]).is_empty());
    }

    #[test]
    fn resolve_base_legacy_fallback_without_any_manifest() {
        let base = temp_dir("resolve-fallback");
        let dev_root = base.join("checkout");
        let exe_dir = base.join("bin");
        let platform = base.join("platform-data");
        std::fs::create_dir_all(&dev_root).unwrap();
        std::fs::create_dir_all(&exe_dir).unwrap();
        let resolved = resolve_base(None, None, Some(dev_root.clone()), &exe_dir, &platform);
        assert_eq!(resolved.root, dev_root);
        assert_eq!(resolved.models_dir, dev_root.join("models"));
        assert_eq!(resolved.data_dir, dev_root.join("apps/desktop/.data"));
        assert_eq!(resolved.bundled_models_dir, None);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn model_path_primary_wins_then_bundled_fallback() {
        let base = temp_dir("model-path");
        let primary = base.join("primary");
        let bundled = base.join("bundled");
        std::fs::create_dir_all(&primary).unwrap();
        std::fs::create_dir_all(&bundled).unwrap();
        std::fs::write(bundled.join("only-bundled.gguf"), "b").unwrap();
        std::fs::write(primary.join("both.gguf"), "p").unwrap();
        std::fs::write(bundled.join("both.gguf"), "b").unwrap();
        let paths = Paths {
            models_dir: primary.clone(),
            rag_db: base.join("rag.sqlite"),
            app_db: base.join("app.sqlite"),
            documents_root: base.clone(),
            root: base.clone(),
            config_path: base.join("config.toml"),
            portable: false,
            bundled_models_dir: Some(bundled.clone()),
        };
        assert_eq!(paths.model_path("both.gguf"), primary.join("both.gguf"));
        assert_eq!(
            paths.model_path("only-bundled.gguf"),
            bundled.join("only-bundled.gguf")
        );
        assert_eq!(paths.model_path("absent.gguf"), primary.join("absent.gguf"));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(not(any(windows, target_os = "macos")))]
    #[test]
    fn platform_data_dir_linux_xdg_then_home() {
        assert_eq!(
            platform_data_dir(
                Some(PathBuf::from("/xdg-data")),
                Some(PathBuf::from("/home/u")),
                None,
                None,
            ),
            PathBuf::from("/xdg-data/inf-pipeline")
        );
        assert_eq!(
            platform_data_dir(None, Some(PathBuf::from("/home/u")), None, None),
            PathBuf::from("/home/u/.local/share/inf-pipeline")
        );
    }

    #[test]
    fn effective_retrieval_table() {
        let mut cfg = Config::default();
        cfg.rag.top_k = 5;
        cfg.rag.candidates = 33;
        cfg.rag.rrf_k = 17;
        cfg.rerank.top_n = 21;
        // auto + file present -> rerank; pool = top_n.max(limit)
        let er = effective_retrieval(&cfg, None, true);
        assert_eq!(
            (er.limit, er.candidates, er.pool, er.rrf_k),
            (5, 33, 21, 17)
        );
        assert!(er.rerank);
        // auto + no file -> no rerank, pool = limit
        let er = effective_retrieval(&cfg, None, false);
        assert!(!er.rerank && er.pool == 5);
        // off + caller Some(true) wins
        cfg.rag.rerank = "off".into();
        assert!(effective_retrieval(&cfg, Some(true), false).rerank);
        assert!(!effective_retrieval(&cfg, None, true).rerank);
        // on
        cfg.rag.rerank = "on".into();
        assert!(effective_retrieval(&cfg, None, false).rerank);
        assert!(!effective_retrieval(&cfg, Some(false), true).rerank);
        // rerank.model none -> always false
        cfg.rerank.model = "none".into();
        assert!(!effective_retrieval(&cfg, Some(true), true).rerank);
        assert!(!effective_retrieval(&cfg, None, true).rerank);
        // pinned named model behaves as auto
        cfg.rerank.model = "qwen3-reranker-0.6b".into();
        cfg.rag.rerank = "auto".into();
        assert!(effective_retrieval(&cfg, None, true).rerank);
        assert!(!effective_retrieval(&cfg, None, false).rerank);
    }

    #[test]
    fn registry_containment_rejects_escape() {
        let dir = temp_dir("registry");
        std::fs::create_dir_all(dir.join("models")).unwrap();
        let models = dir.join("models");
        assert!(contained_models_path(&models, "../x.gguf").is_err());
        assert!(contained_models_path(&models, "/etc/passwd").is_err());
        assert!(contained_models_path(&models, "imported/a.gguf").is_ok());
        assert_eq!(sanitize_model_slug("My Model (Q4)!!"), "my-model-q4");
        assert_eq!(sanitize_model_slug("!!!"), "model");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn persona_synthesize_and_discovery_dedupe() {
        let cfg = Config::default();
        let personas = ensure_default_persona(Vec::new(), &cfg);
        assert_eq!(personas[0].id, "default");
        assert_eq!(personas[0].name, "Default");
        assert_eq!(personas[0].system_prompt, cfg.chat.system_prompt);
        // discovery: config root wins on duplicate id, invalid -> warning
        let base = temp_dir("disc");
        let r1 = base.join("cfg/personas");
        let r2 = base.join("ws/personas");
        std::fs::create_dir_all(&r1).unwrap();
        std::fs::create_dir_all(&r2).unwrap();
        std::fs::write(
            r1.join("a.json"),
            r#"{"id":"helper","name":"Cfg","system_prompt":"from cfg"}"#,
        )
        .unwrap();
        std::fs::write(
            r2.join("a.json"),
            r#"{"id":"helper","name":"Ws","system_prompt":"from ws"}"#,
        )
        .unwrap();
        std::fs::write(r2.join("bad.json"), "not json").unwrap();
        let (found, warnings) = discover_personas(&[r1, r2]);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].system_prompt, "from cfg");
        assert_eq!(warnings.len(), 1);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn theme_and_recipe_discovery() {
        let base = temp_dir("themes");
        let r1 = base.join("themes");
        std::fs::create_dir_all(&r1).unwrap();
        std::fs::write(
            r1.join("midnight-amber.json"),
            r##"{"id":"midnight-amber","name":"Midnight Amber","tokens":{"background":"#14100c"},"css":".app-shell { letter-spacing: 0.01em; }"}"##,
        )
        .unwrap();
        let (packs, warnings) = discover_theme_packs(std::slice::from_ref(&r1));
        assert!(warnings.is_empty());
        assert_eq!(packs[0].id, "midnight-amber");
        assert_eq!(packs[0].name, "Midnight Amber");
        assert_eq!(packs[0].tokens.get("background").unwrap(), "#14100c");
        // Recipes in their own root: concrete name assertion (no tautology).
        let r2 = base.join("recipes");
        std::fs::create_dir_all(&r2).unwrap();
        std::fs::write(
            r2.join("citation.json"),
            r##"{"schema_version":1,"name":"Citation research","theme":"midnight-amber"}"##,
        )
        .unwrap();
        let (recipes, warnings) = discover_recipes(&[r2]);
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(recipes.len(), 1);
        assert_eq!(recipes[0].name, "Citation research");
        assert_eq!(recipes[0].theme.as_deref(), Some("midnight-amber"));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn config_set_get_and_override_roundtrip() {
        let dir = temp_dir("roundtrip");
        std::fs::create_dir_all(&dir).unwrap();
        let state = AppState::new(temp_paths(&dir)).unwrap();
        // fresh config file created under temp root
        assert!(dir.join("config.toml").exists());
        let dto = state.get_config().unwrap();
        assert_eq!(dto.generation, 0);
        let dto = state.set_config_key("sampling.temperature", "0.3").unwrap();
        assert_eq!(dto.generation, 1);
        assert_eq!(
            dto.config["sampling"]["temperature"],
            serde_json::json!(0.3)
        );
        // conversation override persistence + effective application
        let conv = state.with_appdb(|db| db.create_conversation("T")).unwrap();
        assert_eq!(state.get_conversation_override(&conv).unwrap(), None);
        state
            .set_conversation_override(
                &conv,
                Some(r#"{"temperature":1.5,"rag_top_k":3,"persona_id":"helper"}"#.into()),
            )
            .unwrap();
        let eff = state.effective_config(Some(&conv)).unwrap();
        assert_eq!(eff.sampling.temperature, 1.5);
        assert_eq!(eff.rag.top_k, 3);
        assert_eq!(eff.personas.default, "helper");
        // unknown override key rejected
        assert!(state
            .set_conversation_override(&conv, Some(r#"{"bogus":1}"#.into()))
            .is_err());
        // clearing override
        state.set_conversation_override(&conv, None).unwrap();
        assert_eq!(state.get_conversation_override(&conv).unwrap(), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn list_personas_synthesizes_default_when_empty() {
        let dir = temp_dir("personas-empty");
        std::fs::create_dir_all(&dir).unwrap();
        let state = AppState::new(temp_paths(&dir)).unwrap();
        let list = state.list_personas().unwrap();
        assert_eq!(list.personas.len(), 1);
        assert_eq!(list.personas[0].id, "default");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn shipped_fixtures_parse_and_validate() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let (themes, warnings) = discover_theme_packs(&[root.join("themes")]);
        assert!(warnings.is_empty(), "{warnings:?}");
        assert!(themes.iter().any(|t| t.id == "midnight-amber"));
        let (recipes, warnings) = discover_recipes(&[root.join("recipes")]);
        assert!(warnings.is_empty(), "{warnings:?}");
        assert!(recipes.iter().any(|r| r.name == "Citation research"));
        let (personas, warnings) = discover_personas(&[root.join("personas")]);
        assert!(warnings.is_empty(), "{warnings:?}");
        assert!(personas.iter().any(|p| p.id == "default"));
    }

    #[test]
    fn import_model_rejects_bad_files() {
        let dir = temp_dir("import-bad");
        std::fs::create_dir_all(dir.join("models")).unwrap();
        let state = AppState::new(temp_paths(&dir)).unwrap();
        std::fs::write(dir.join("fake.gguf"), "hello not gguf").unwrap();
        let err = state
            .import_model(dir.join("fake.gguf").to_str().unwrap())
            .unwrap_err();
        assert!(err.contains("not a valid GGUF"), "{err}");
        std::fs::write(dir.join("notes.txt"), "x").unwrap();
        let err = state
            .import_model(dir.join("notes.txt").to_str().unwrap())
            .unwrap_err();
        assert!(err.contains(".gguf"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn import_real_model_registers_it() {
        let src = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../models/Qwen3.5-0.8B-Q4_K_M.gguf");
        if !src.exists() {
            return;
        }
        let dir = temp_dir("import-real");
        std::fs::create_dir_all(dir.join("models")).unwrap();
        let state = AppState::new(temp_paths(&dir)).unwrap();
        let dto = state.import_model(src.to_str().unwrap()).unwrap();
        assert!(dto.imported && dto.present && dto.verified == Some(true));
        let listed = state.list_models(false).unwrap();
        assert!(
            listed.iter().any(|m| m.id == dto.id && m.imported),
            "{listed:?}"
        );
        // resolve_model resolves the imported file (bundled-tokenizer
        // fallback for this qwen35 model: plant a tokenizer file in the
        // temp models dir so resolution can succeed).
        let models_dir = state.inner.paths.models_dir.clone();
        std::fs::write(models_dir.join(TOKENIZER_FILE), "{}").unwrap();
        let resolved = state.resolve_model(&dto.id).unwrap();
        let expected = models_dir.join(&dto.file_name).canonicalize().unwrap();
        assert_eq!(resolved.path, expected);
        assert_eq!(resolved.id, dto.id);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hot_reload_keeps_last_good_and_recovers_on_fix() {
        let dir = temp_dir("hotreload");
        std::fs::create_dir_all(&dir).unwrap();
        let state = AppState::new(temp_paths(&dir)).unwrap();
        state.set_config_key("ui.theme", "light").unwrap();
        let path = dir.join("config.toml");
        // Invalid overwrite (different length than the stored file; the
        // diagnostic must not leak the auth_token secret).
        std::fs::write(&path, "[server]\nauth_token = \"s3cr3t-value\n").unwrap();
        state.reload_config_if_changed().unwrap();
        assert_eq!(state.current_config().ui.theme, "light");
        let diag = state
            .get_config()
            .unwrap()
            .diagnostics
            .expect("diagnostics set after invalid reload");
        assert!(!diag.contains("s3cr3t-value"), "{diag}");
        // Fixed valid overwrite with different-length content: the kept
        // (mtime, len) stamp means this is reprocessed and picked up.
        std::fs::write(
            &path,
            "[ui]\ntheme = \"dark\"\n# fixed config, different length\n",
        )
        .unwrap();
        state.reload_config_if_changed().unwrap();
        assert_eq!(state.current_config().ui.theme, "dark");
        assert!(state.get_config().unwrap().diagnostics.is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fresh_install_creates_nested_config_dirs() {
        let dir = temp_dir("fresh-nested");
        std::fs::create_dir_all(&dir).unwrap();
        let mut paths = temp_paths(&dir);
        paths.config_path = dir.join("a").join("b").join("config.toml");
        let _state = AppState::new(paths).unwrap();
        assert!(dir.join("a").join("b").join("config.toml").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn registry_skips_individually_invalid_entries() {
        let dir = temp_dir("registry-skip");
        std::fs::create_dir_all(dir.join("models")).unwrap();
        let state = AppState::new(temp_paths(&dir)).unwrap();
        let models_dir = state.inner.paths.models_dir.clone();
        std::fs::create_dir_all(models_dir.join("imported")).unwrap();
        std::fs::write(models_dir.join("imported/good.gguf"), "x").unwrap();
        std::fs::write(
            models_dir.join("user-models.json"),
            r##"{"models":[{"id":"bad","file":"../escape.gguf"},{"id":"good-one","file":"imported/good.gguf","arch":"qwen35"}]}"##,
        )
        .unwrap();
        let listed = state.list_models(false).unwrap();
        assert!(listed.iter().any(|m| m.id == "good-one"), "{listed:?}");
        assert!(!listed.iter().any(|m| m.id == "bad"), "{listed:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn export_import_preserves_auth_token_and_override_ask_path() {
        let dir = temp_dir("tokenflow");
        std::fs::create_dir_all(&dir).unwrap();
        let state = AppState::new(temp_paths(&dir)).unwrap();
        state
            .set_config_key("server.auth_token", "live-secret")
            .unwrap();
        let exported = state.export_config().unwrap();
        assert!(!exported.contains("live-secret"));
        // merge=true round-trip (panel Fix B test) ...
        state.import_config(&exported, true).unwrap();
        assert_eq!(state.current_config().server.auth_token, "live-secret");
        // ... and the merge=false path must not destroy the token either.
        state.import_config(&exported, false).unwrap();
        assert_eq!(state.current_config().server.auth_token, "live-secret");
        // Fix C: per-conversation override reaches the ask-path resolution.
        let conv = state.with_appdb(|db| db.create_conversation("T")).unwrap();
        state
            .set_conversation_override(&conv, Some(r#"{"rag_top_k":3,"rerank":true}"#.into()))
            .unwrap();
        let eff = state.effective_config(Some(&conv)).unwrap();
        assert_eq!(eff.rag.top_k, 3);
        let er = effective_retrieval(&eff, None, true);
        assert_eq!(er.limit, 3);
        assert!(er.rerank);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn download_resume_decision_and_total() {
        assert_eq!(resume_action(100, 206), ResumeAction::Append);
        assert_eq!(resume_action(100, 200), ResumeAction::Restart);
        assert_eq!(resume_action(0, 200), ResumeAction::Restart);
        assert_eq!(resume_action(0, 206), ResumeAction::Error);
        assert_eq!(resume_action(100, 404), ResumeAction::Error);
        assert_eq!(resume_action(100, 416), ResumeAction::Error);
        // Totals: append adds the offset, restart does not; manifest
        // size is the fallback when content_length is unknown.
        assert_eq!(
            download_total(100, ResumeAction::Append, Some(4000), Some(4100)),
            4100
        );
        assert_eq!(
            download_total(100, ResumeAction::Append, None, Some(4100)),
            4100
        );
        assert_eq!(
            download_total(100, ResumeAction::Restart, Some(4100), Some(4100)),
            4100
        );
        assert_eq!(download_total(0, ResumeAction::Restart, None, None), 0);
        assert_eq!(
            download_part_path(Path::new("/m/a.gguf")),
            PathBuf::from("/m/a.gguf.part")
        );
    }

    #[test]
    fn download_finalize_hash_match_renames_part() {
        let dir = temp_dir("dl-finalize-ok");
        std::fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("model.gguf");
        let part = download_part_path(&dest);
        std::fs::write(&part, b"hello model").unwrap();
        let sha = sha256_file(&part).unwrap();
        finalize_download(&part, &dest, &sha).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"hello model");
        assert!(!part.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn download_finalize_hash_mismatch_deletes_part() {
        let dir = temp_dir("dl-finalize-bad");
        std::fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("model.gguf");
        let part = download_part_path(&dest);
        std::fs::write(&part, b"corrupt bytes").unwrap();
        let err = finalize_download(
            &part,
            &dest,
            "0000000000000000000000000000000000000000000000000000000000000000",
        )
        .unwrap_err();
        assert!(err.contains("mismatch"), "{err}");
        assert!(!part.exists(), ".part must be deleted on mismatch");
        assert!(!dest.exists(), "no dest may be installed on mismatch");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn download_unknown_id_errors_without_network() {
        let dir = temp_dir("dl-unknown");
        std::fs::create_dir_all(dir.join("models")).unwrap();
        let state = AppState::new(temp_paths(&dir)).unwrap();
        let events: Arc<Mutex<Vec<DownloadEventDto>>> = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&events);
        let err = state
            .download_model("no-such-model", "download:no-such-model", move |e| {
                sink.lock().unwrap().push(e);
            })
            .unwrap_err();
        assert!(err.contains("unknown model"), "{err}");
        let events = events.lock().unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].id, "no-such-model");
        assert!(!events[0].done);
        assert_eq!(events[0].error.as_deref(), Some(err.as_str()));
        // Cancel registry was unregistered on exit.
        assert!(state.cancel("download:no-such-model").is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
