//! Shared typed configuration core for Inf-Pipeline (schema v1).
//!
//! Canonical defaults and ranges come from `docs/CONFIG.md`. Unknown keys are
//! rejected with a closest-key suggestion, ranges/enums/cross-field rules are
//! enforced by [`Config::validate`], and secrets are redacted on export.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};

/// Configuration error: a plain diagnostic message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigError(pub String);

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ConfigError {}

impl From<String> for ConfigError {
    fn from(message: String) -> Self {
        Self(message)
    }
}

impl From<&str> for ConfigError {
    fn from(message: &str) -> Self {
        Self(message.to_string())
    }
}

impl From<std::io::Error> for ConfigError {
    fn from(error: std::io::Error) -> Self {
        Self(error.to_string())
    }
}

/// Redact `auth_token` values from a diagnostic string line by line: for
/// every line containing `auth_token`, everything after the first `=`
/// is replaced with ` "***"` (trailing whitespace trimmed). TOML parse
/// errors embed the offending source line, so an unterminated
/// `auth_token = "secret` line would otherwise leak the secret into
/// errors/diagnostics returned to callers and the UI.
pub fn redact_secrets(s: &str) -> String {
    s.lines()
        .map(|line| {
            if line.contains("auth_token") {
                // Replace only the value span after `auth_token =` so
                // inline-table output (`{ auth_token = "…", port = 1 }`)
                // keeps its other keys; an unterminated quote redacts to
                // end-of-line.
                if let Some(pos) = line.find("auth_token") {
                    if let Some(rel) = line[pos..].find('=') {
                        let eq = pos + rel;
                        let rest = &line[eq + 1..];
                        let trimmed = rest.trim_start();
                        let lead = rest.len() - trimmed.len();
                        let value_start = eq + 1 + lead;
                        let suffix = if let Some(after_open) = trimmed.strip_prefix('"') {
                            // Escape-aware scan: a token containing `\"`
                            // must not end the redacted span early and
                            // leak the suffix after the escaped quote.
                            let mut escaped = false;
                            let mut close = None;
                            for (i, ch) in after_open.char_indices() {
                                if escaped {
                                    escaped = false;
                                } else if ch == '\\' {
                                    escaped = true;
                                } else if ch == '"' {
                                    close = Some(i);
                                    break;
                                }
                            }
                            match close {
                                Some(end) => &after_open[end + 1..],
                                None => "",
                            }
                        } else {
                            match trimmed.find([',', '}']) {
                                Some(end) => &trimmed[end..],
                                None => "",
                            }
                        };
                        return format!("{} \"***\"{}", line[..value_start].trim_end(), suffix);
                    }
                    return format!("{} = \"***\"", &line[..pos + "auth_token".len()]);
                }
                return line.to_string();
            }
            // Serde type errors interpolate the offending value without
            // naming the key (e.g. auth_token given as a bare integer:
            // "invalid type: integer `987654321`, expected a string").
            // Scrub the first backtick-quoted value on such lines.
            if line.contains("invalid type") {
                if let Some(start) = line.find('`') {
                    if let Some(end) = line[start + 1..].find('`') {
                        let mut out = String::with_capacity(line.len());
                        out.push_str(&line[..=start]);
                        out.push_str("***");
                        out.push_str(&line[start + 1 + end..]);
                        return out;
                    }
                }
            }
            line.to_string()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Snippet-free summary of a toml error: the snippet Display form embeds
/// the offending source line (which may hold `auth_token`); the Display
/// header line (location only) plus `message()` carries the diagnostic
/// without the source text.
fn summarize_toml_error(e: &toml::de::Error) -> String {
    // Display's first line is the location header ("TOML parse error at
    // line X, column Y") and carries no source text; later lines are the
    // snippet we must not propagate.
    let display = e.to_string();
    let s = match display.lines().next() {
        Some(header) if header.starts_with("TOML parse error at line") => {
            format!("{header}: {}", e.message())
        }
        _ => e.message().to_string(),
    };
    redact_secrets(&s)
}

/// How a change to a key takes effect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReloadClass {
    Live,
    Reload,
    Restart,
}

/// Environment variables honoured as overlays on the config file.
pub const ENV_OVERRIDES: &[&str] = &[
    "INF_MODELS_DIR",
    "INF_SERVER_AUTH_TOKEN",
    "INF_THREADS",
    "INF_TEMPERATURE",
];

const TOP_KEYS: &[&str] = &[
    "schema_version",
    "engine",
    "models",
    "sampling",
    "chat",
    "personas",
    "rag",
    "rerank",
    "ui",
    "server",
    "updates",
    "privacy",
];

const SECTION_NAMES: &[&str] = &[
    "engine", "models", "sampling", "chat", "personas", "rag", "rerank", "ui", "server", "updates",
    "privacy",
];

fn section_keys(section: &str) -> Option<&'static [&'static str]> {
    Some(match section {
        "engine" => &[
            "backend",
            "threads",
            "context_size",
            "kv_cache",
            "mtp",
            "seed",
        ],
        "models" => &["default", "models_dir", "overrides"],
        "sampling" => &[
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "repetition_penalty",
            "max_tokens",
        ],
        "chat" => &["system_prompt", "thinking", "citations", "stream"],
        "personas" => &["dir", "default"],
        "rag" => &[
            "enabled",
            "chunk_tokens",
            "chunk_overlap",
            "contextual_prefixes",
            "query_rewrites",
            "top_k",
            "candidates",
            "rrf_k",
            "mmr_lambda",
            "rerank",
            "agentic_retry",
        ],
        "rerank" => &["model", "top_n"],
        "ui" => &[
            "theme",
            "accent",
            "density",
            "font_size",
            "code_theme",
            "reduce_motion",
            "sidebar",
            "dev_mode",
            "keybindings",
        ],
        "server" => &["enabled", "bind", "port", "auth_token"],
        "updates" => &["channel", "auto_check"],
        "privacy" => &["telemetry", "log_level"],
        _ => return None,
    })
}

fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur: Vec<usize> = vec![0; b.len() + 1];
    for (i, ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            cur[j + 1] = (prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

fn closest<'a>(name: &str, candidates: &[&'a str]) -> &'a str {
    candidates
        .iter()
        .min_by_key(|cand| levenshtein(name, cand))
        .copied()
        .unwrap_or("")
}

fn unknown_key_error(full: &str, leaf: &str, allowed: &[&str], prefix: &str) -> ConfigError {
    let suggestion = closest(leaf, allowed);
    let suggestion_full = if prefix.is_empty() {
        suggestion.to_string()
    } else {
        format!("{prefix}.{suggestion}")
    };
    ConfigError(format!(
        "unknown config key '{full}' (did you mean '{suggestion_full}'?)"
    ))
}

fn walk_known(path: &str, value: &toml::Value) -> Result<(), ConfigError> {
    let table = match value.as_table() {
        Some(table) => table,
        None => return Ok(()), // deserialization reports non-table sections
    };
    if path == "ui.keybindings" {
        return Ok(());
    }
    if path == "models.overrides" {
        for (id, entry) in table {
            if let Some(entry_table) = entry.as_table() {
                let prefix = format!("models.overrides.{id}");
                for key in entry_table.keys() {
                    if !["context_size", "backend", "threads"].contains(&key.as_str()) {
                        return Err(unknown_key_error(
                            &format!("{prefix}.{key}"),
                            key,
                            &["context_size", "backend", "threads"],
                            &prefix,
                        ));
                    }
                }
            }
        }
        return Ok(());
    }
    let allowed: &[&str] = if path.is_empty() {
        TOP_KEYS
    } else {
        section_keys(path).unwrap_or(&[])
    };
    for (key, child) in table {
        if !allowed.contains(&key.as_str()) {
            let full = if path.is_empty() {
                key.clone()
            } else {
                format!("{path}.{key}")
            };
            return Err(unknown_key_error(&full, key, allowed, path));
        }
        let child_path = if path.is_empty() {
            key.clone()
        } else {
            format!("{path}.{key}")
        };
        match child_path.as_str() {
            "models.overrides" | "ui.keybindings" => {
                walk_known(&child_path, child)?;
            }
            "engine" | "models" | "sampling" | "chat" | "personas" | "rag" | "rerank" | "ui"
            | "server" | "updates" | "privacy" => {
                walk_known(&child_path, child)?;
            }
            _ => {}
        }
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EngineCfg {
    pub backend: String,
    pub threads: u32,
    pub context_size: u32,
    pub kv_cache: String,
    pub mtp: bool,
    pub seed: u64,
}

impl Default for EngineCfg {
    fn default() -> Self {
        Self {
            backend: "auto".to_string(),
            threads: 0,
            context_size: 8192,
            kv_cache: "f16".to_string(),
            mtp: false,
            seed: 42,
        }
    }
}

#[derive(Debug, Default, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ModelOverride {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_size: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub threads: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ModelsCfg {
    pub default: String,
    pub models_dir: String,
    pub overrides: BTreeMap<String, ModelOverride>,
}

impl Default for ModelsCfg {
    fn default() -> Self {
        let mut overrides = BTreeMap::new();
        overrides.insert(
            "qwen3.5-0.8b-chat".to_string(),
            ModelOverride {
                context_size: Some(8192),
                backend: Some("auto".to_string()),
                threads: None,
            },
        );
        Self {
            default: "qwen3.5-0.8b-chat".to_string(),
            models_dir: "models".to_string(),
            overrides,
        }
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SamplingCfg {
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: u32,
    pub min_p: f64,
    pub repetition_penalty: f64,
    pub max_tokens: u32,
}

impl Default for SamplingCfg {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 40,
            min_p: 0.05,
            repetition_penalty: 1.05,
            max_tokens: 1024,
        }
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ChatCfg {
    pub system_prompt: String,
    pub thinking: bool,
    pub citations: bool,
    pub stream: bool,
}

impl Default for ChatCfg {
    fn default() -> Self {
        Self {
            system_prompt: "You are a helpful, concise assistant. Cite sources with [n] when context is provided.".to_string(),
            thinking: false,
            citations: true,
            stream: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PersonasCfg {
    pub dir: String,
    pub default: String,
}

impl Default for PersonasCfg {
    fn default() -> Self {
        Self {
            dir: "personas".to_string(),
            default: "default".to_string(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RagCfg {
    pub enabled: bool,
    pub chunk_tokens: u32,
    pub chunk_overlap: u32,
    pub contextual_prefixes: bool,
    pub query_rewrites: u32,
    pub top_k: u32,
    pub candidates: u32,
    pub rrf_k: u32,
    pub mmr_lambda: f64,
    pub rerank: String,
    pub agentic_retry: bool,
}

impl Default for RagCfg {
    fn default() -> Self {
        Self {
            enabled: true,
            chunk_tokens: 384,
            chunk_overlap: 48,
            contextual_prefixes: true,
            query_rewrites: 2,
            top_k: 8,
            candidates: 40,
            rrf_k: 60,
            mmr_lambda: 0.7,
            rerank: "auto".to_string(),
            agentic_retry: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RerankCfg {
    pub model: String,
    pub top_n: u32,
}

impl Default for RerankCfg {
    fn default() -> Self {
        Self {
            model: "auto".to_string(),
            top_n: 40,
        }
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct UiCfg {
    pub theme: String,
    pub accent: String,
    pub density: String,
    pub font_size: u32,
    pub code_theme: String,
    pub reduce_motion: bool,
    pub sidebar: String,
    pub dev_mode: bool,
    pub keybindings: BTreeMap<String, String>,
}

impl Default for UiCfg {
    fn default() -> Self {
        let mut keybindings = BTreeMap::new();
        for (action, chord) in [
            ("chat.new", "Ctrl+N"),
            ("chat.stop", "Esc"),
            ("chat.regenerate", "Ctrl+R"),
            ("docs.add", "Ctrl+O"),
        ] {
            keybindings.insert(action.to_string(), chord.to_string());
        }
        Self {
            theme: "dark".to_string(),
            accent: "violet".to_string(),
            density: "comfortable".to_string(),
            font_size: 14,
            code_theme: "github-dark".to_string(),
            reduce_motion: false,
            sidebar: "expanded".to_string(),
            dev_mode: false,
            keybindings,
        }
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ServerCfg {
    pub enabled: bool,
    pub bind: String,
    pub port: u32,
    pub auth_token: String,
}

impl Default for ServerCfg {
    fn default() -> Self {
        Self {
            enabled: false,
            bind: "127.0.0.1".to_string(),
            port: 8765,
            auth_token: String::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct UpdatesCfg {
    pub channel: String,
    pub auto_check: bool,
}

impl Default for UpdatesCfg {
    fn default() -> Self {
        Self {
            channel: "stable".to_string(),
            auto_check: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PrivacyCfg {
    pub telemetry: bool,
    pub log_level: String,
}

impl Default for PrivacyCfg {
    fn default() -> Self {
        Self {
            telemetry: false,
            log_level: "info".to_string(),
        }
    }
}

/// The effective Inf-Pipeline configuration (schema v1).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub schema_version: u32,
    pub engine: EngineCfg,
    pub models: ModelsCfg,
    pub sampling: SamplingCfg,
    pub chat: ChatCfg,
    pub personas: PersonasCfg,
    pub rag: RagCfg,
    pub rerank: RerankCfg,
    pub ui: UiCfg,
    pub server: ServerCfg,
    pub updates: UpdatesCfg,
    pub privacy: PrivacyCfg,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            schema_version: 1,
            engine: EngineCfg::default(),
            models: ModelsCfg::default(),
            sampling: SamplingCfg::default(),
            chat: ChatCfg::default(),
            personas: PersonasCfg::default(),
            rag: RagCfg::default(),
            rerank: RerankCfg::default(),
            ui: UiCfg::default(),
            server: ServerCfg::default(),
            updates: UpdatesCfg::default(),
            privacy: PrivacyCfg::default(),
        }
    }
}

fn range_err(key: &str, value: impl fmt::Display, range: &str) -> ConfigError {
    ConfigError(format!("{key} must be in {range} (got {value})"))
}

fn check_enum(key: &str, value: &str, allowed: &[&str]) -> Result<(), ConfigError> {
    if allowed.contains(&value) {
        Ok(())
    } else {
        Err(ConfigError(format!(
            "{key} must be one of {} (got {value:?})",
            allowed.join(", ")
        )))
    }
}

fn check_sampling(sampling: &SamplingCfg) -> Result<(), ConfigError> {
    if !(0.0..=2.0).contains(&sampling.temperature) {
        return Err(range_err(
            "sampling.temperature",
            sampling.temperature,
            "0..=2",
        ));
    }
    if !(0.0..=1.0).contains(&sampling.top_p) {
        return Err(range_err("sampling.top_p", sampling.top_p, "0..=1"));
    }
    if !(0.0..=1.0).contains(&sampling.min_p) {
        return Err(range_err("sampling.min_p", sampling.min_p, "0..=1"));
    }
    // Sanity bound only (not a product limit): keeps absurd values out of
    // downstream sampler casts (mirrored in `sampling.top_k` in the schema).
    if sampling.top_k > 1_000_000 {
        return Err(range_err("sampling.top_k", sampling.top_k, "0..=1000000"));
    }
    if !(1.0..=2.0).contains(&sampling.repetition_penalty) {
        return Err(range_err(
            "sampling.repetition_penalty",
            sampling.repetition_penalty,
            "1..=2",
        ));
    }
    Ok(())
}

fn check_rag(rag: &RagCfg) -> Result<(), ConfigError> {
    if !(128..=1024).contains(&rag.chunk_tokens) {
        return Err(range_err(
            "rag.chunk_tokens",
            rag.chunk_tokens,
            "128..=1024",
        ));
    }
    if rag.chunk_overlap > rag.chunk_tokens / 2 {
        return Err(ConfigError(format!(
            "rag.chunk_overlap must be <= rag.chunk_tokens/2 ({}) (got {})",
            rag.chunk_tokens / 2,
            rag.chunk_overlap
        )));
    }
    if rag.query_rewrites > 4 {
        return Err(range_err("rag.query_rewrites", rag.query_rewrites, "0..=4"));
    }
    if !(1..=20).contains(&rag.top_k) {
        return Err(range_err("rag.top_k", rag.top_k, "1..=20"));
    }
    if !(10..=100).contains(&rag.candidates) {
        return Err(range_err("rag.candidates", rag.candidates, "10..=100"));
    }
    if rag.rrf_k < 1 {
        return Err(range_err("rag.rrf_k", rag.rrf_k, ">= 1"));
    }
    if !(0.0..=1.0).contains(&rag.mmr_lambda) {
        return Err(range_err("rag.mmr_lambda", rag.mmr_lambda, "0..=1"));
    }
    check_enum("rag.rerank", &rag.rerank, &["auto", "on", "off"])
}

fn normalize_chord(chord: &str) -> String {
    let mut parts: Vec<String> = chord
        .split('+')
        .map(|part| {
            let lowered = part.trim().to_lowercase();
            match lowered.as_str() {
                "control" => "ctrl".to_string(),
                "escape" => "esc".to_string(),
                other => other.to_string(),
            }
        })
        .filter(|part| !part.is_empty())
        .collect();
    parts.sort();
    parts.join("+")
}

fn schema_version_err(version: u32) -> ConfigError {
    if version > 1 {
        ConfigError(format!(
            "unsupported schema_version {version}: this build supports schema_version 1; \
             downgrade refused (downgrades are refused with a clear message)"
        ))
    } else {
        ConfigError(format!(
            "unsupported schema_version {version}: schema_version must be 1; downgrade refused"
        ))
    }
}

impl Config {
    /// Parse TOML, rejecting unknown keys (with a suggestion), then validate.
    pub fn from_toml_str(text: &str) -> Result<Self, ConfigError> {
        // Error strings are wrapped through `redact_secrets`: toml parse /
        // deserialize errors embed the offending source line, which for an
        // `auth_token` line would leak the secret.
        let value: toml::Value = text
            .parse()
            .map_err(|e| ConfigError(format!("invalid TOML: {}", summarize_toml_error(&e))))?;
        walk_known("", &value)?;
        let config: Self = value
            .try_into()
            .map_err(|e| ConfigError(format!("invalid config: {}", summarize_toml_error(&e))))?;
        config
            .validate()
            .map_err(|e| ConfigError(redact_secrets(&e.to_string())))?;
        Ok(config)
    }

    /// Validate all ranges, enums and cross-field rules (see `docs/CONFIG.md`).
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.schema_version != 1 {
            return Err(schema_version_err(self.schema_version));
        }
        check_enum(
            "engine.backend",
            &self.engine.backend,
            &["auto", "cpu", "gpu"],
        )?;
        // Sanity bound only (not a product limit): no engine spawns more
        // than 1024 threads (mirrored in `engine.threads` in the schema).
        if self.engine.threads > 1024 {
            return Err(range_err("engine.threads", self.engine.threads, "0..=1024"));
        }
        if !(2048..=32768).contains(&self.engine.context_size) {
            return Err(range_err(
                "engine.context_size",
                self.engine.context_size,
                "2048..=32768",
            ));
        }
        check_enum("engine.kv_cache", &self.engine.kv_cache, &["f16", "q8"])?;
        for (id, override_cfg) in &self.models.overrides {
            if let Some(context_size) = override_cfg.context_size {
                if !(2048..=32768).contains(&context_size) {
                    return Err(range_err(
                        &format!("models.overrides.{id}.context_size"),
                        context_size,
                        "2048..=32768",
                    ));
                }
            }
            if let Some(backend) = &override_cfg.backend {
                check_enum(
                    &format!("models.overrides.{id}.backend"),
                    backend,
                    &["auto", "cpu", "gpu"],
                )?;
            }
        }
        check_sampling(&self.sampling)?;
        check_rag(&self.rag)?;
        check_enum(
            "rerank.model",
            &self.rerank.model,
            &["auto", "qwen3-reranker-0.6b", "none"],
        )?;
        if !(10..=100).contains(&self.rerank.top_n) {
            return Err(range_err("rerank.top_n", self.rerank.top_n, "10..=100"));
        }
        if self.rag.rerank == "on" && self.rerank.model == "none" {
            return Err(ConfigError(
                "rag.rerank is \"on\" but rerank.model is \"none\": enable a rerank model or set rag.rerank to auto/off"
                    .to_string(),
            ));
        }
        if !(9..=24).contains(&self.ui.font_size) {
            return Err(range_err("ui.font_size", self.ui.font_size, "9..=24"));
        }
        check_enum("ui.density", &self.ui.density, &["comfortable", "compact"])?;
        check_enum("ui.sidebar", &self.ui.sidebar, &["expanded", "collapsed"])?;
        if !(1024..=65535).contains(&self.server.port) {
            return Err(range_err("server.port", self.server.port, "1024..=65535"));
        }
        check_enum(
            "updates.channel",
            &self.updates.channel,
            &["stable", "beta"],
        )?;
        check_enum(
            "privacy.log_level",
            &self.privacy.log_level,
            &["error", "warn", "info", "debug"],
        )?;
        if self.privacy.telemetry {
            return Err(ConfigError(
                "telemetry is not implemented and must remain false".to_string(),
            ));
        }
        let bind = self.server.bind.trim();
        let loopback = matches!(bind, "127.0.0.1" | "::1" | "localhost" | "[::1]");
        if !loopback && self.server.auth_token.is_empty() {
            return Err(ConfigError(format!(
                "server.bind {bind:?} is not loopback (127.0.0.1/::1/localhost) and server.auth_token is empty: \
                 non-loopback bind requires a non-empty auth_token"
            )));
        }
        let mut seen: BTreeMap<String, String> = BTreeMap::new();
        for (action, chord) in &self.ui.keybindings {
            let normalized = normalize_chord(chord);
            if let Some(other) = seen.get(&normalized) {
                return Err(ConfigError(format!(
                    "keybinding conflict: '{other}' and '{action}' both use chord '{normalized}'"
                )));
            }
            seen.insert(normalized, action.clone());
        }
        Ok(())
    }

    /// Serialize to a TOML string.
    pub fn to_toml_string(&self) -> String {
        toml::to_string(self).expect("config serialization cannot fail")
    }

    fn to_toml_value(&self) -> Result<toml::Value, ConfigError> {
        self.to_toml_string().parse::<toml::Value>().map_err(|e| {
            ConfigError(format!(
                "cannot serialize config: {}",
                summarize_toml_error(&e)
            ))
        })
    }

    /// Look up a dotted key. Pattern leaves (`ui.keybindings`,
    /// `models.overrides`) return the whole table; nested pattern entries
    /// such as `ui.keybindings.chat.new` also resolve.
    pub fn get_key(&self, dotted: &str) -> Option<toml::Value> {
        let value = self.to_toml_value().ok()?;
        let parts: Vec<&str> = dotted.split('.').filter(|part| !part.is_empty()).collect();
        if parts.is_empty() {
            return None;
        }
        navigate_value(&value, &parts).cloned()
    }

    /// Set a dotted key from a string value, converting by the existing
    /// scalar type, then validate. Supports `ui.keybindings.<action>`
    /// insertion and `models.overrides.<id>.<field>` creation.
    pub fn set_key(&mut self, dotted: &str, value_str: &str) -> Result<(), ConfigError> {
        let dotted = dotted.trim();
        if let Some(action) = dotted.strip_prefix("ui.keybindings.") {
            if action.is_empty() {
                return Err(ConfigError(
                    "ui.keybindings requires an action after the prefix".to_string(),
                ));
            }
            let mut candidate = self.clone();
            candidate
                .ui
                .keybindings
                .insert(action.to_string(), value_str.to_string());
            candidate.validate()?;
            *self = candidate;
            return Ok(());
        }
        if dotted == "ui.keybindings" || dotted == "models.overrides" {
            return Err(ConfigError(format!(
                "cannot set '{dotted}': it is a table; set a leaf key under it"
            )));
        }
        if let Some(rest) = dotted.strip_prefix("models.overrides.") {
            if let Some((id, field)) = rest.rsplit_once('.') {
                if ["context_size", "backend", "threads"].contains(&field) && !id.is_empty() {
                    let mut candidate = self.clone();
                    let entry = candidate
                        .models
                        .overrides
                        .entry(id.to_string())
                        .or_default();
                    match field {
                        "context_size" => {
                            entry.context_size = Some(
                                parse_value_as(
                                    "context_size",
                                    value_str,
                                    &toml::Value::Integer(0),
                                )?
                                .as_integer()
                                .ok_or_else(|| {
                                    ConfigError("context_size must be an integer".to_string())
                                })
                                .and_then(|v| {
                                    u32::try_from(v).map_err(|_| {
                                        ConfigError(
                                            "context_size must be a non-negative integer"
                                                .to_string(),
                                        )
                                    })
                                })?,
                            );
                        }
                        "threads" => {
                            entry.threads = Some(
                                parse_value_as("threads", value_str, &toml::Value::Integer(0))?
                                    .as_integer()
                                    .ok_or_else(|| {
                                        ConfigError("threads must be an integer".to_string())
                                    })
                                    .and_then(|v| {
                                        u32::try_from(v).map_err(|_| {
                                            ConfigError(
                                                "threads must be a non-negative integer"
                                                    .to_string(),
                                            )
                                        })
                                    })?,
                            );
                        }
                        _ => entry.backend = Some(value_str.to_string()),
                    }
                    candidate.validate()?;
                    *self = candidate;
                    return Ok(());
                }
            }
            return Err(unknown_override_key_error(dotted));
        }
        let leaves = known_leaf_keys();
        if !leaves.contains(&dotted) {
            let suggestion = closest(dotted, &leaves);
            return Err(ConfigError(format!(
                "unknown config key '{dotted}' (did you mean '{suggestion}'?)"
            )));
        }
        let current = self
            .get_key(dotted)
            .ok_or_else(|| ConfigError(format!("unknown config key '{dotted}'")))?;
        if matches!(current, toml::Value::Table(_) | toml::Value::Array(_)) {
            return Err(ConfigError(format!(
                "cannot set '{dotted}': it is a table, not a scalar"
            )));
        }
        let parsed = parse_value_as(dotted, value_str, &current)?;
        let mut value = self.to_toml_value()?;
        let parts: Vec<&str> = dotted.split('.').collect();
        let slot = get_mut_path(&mut value, &parts)
            .ok_or_else(|| ConfigError(format!("unknown config key '{dotted}'")))?;
        *slot = parsed;
        let candidate: Self = value.try_into().map_err(|e| {
            ConfigError(format!(
                "invalid config value for '{dotted}': {}",
                summarize_toml_error(&e)
            ))
        })?;
        candidate.validate()?;
        *self = candidate;
        Ok(())
    }

    /// JSON export with `server.auth_token` redacted (`"***"` if non-empty).
    pub fn export_json_redacted(&self) -> serde_json::Value {
        let mut redacted = self.clone();
        let mut redacted_keys: Vec<serde_json::Value> = Vec::new();
        if !redacted.server.auth_token.is_empty() {
            redacted.server.auth_token = "***".to_string();
            redacted_keys.push(serde_json::Value::String("server.auth_token".to_string()));
        }
        let config = serde_json::to_value(&redacted).unwrap_or(serde_json::Value::Null);
        serde_json::json!({
            "config": config,
            "redacted": redacted_keys,
        })
    }

    /// Replace a section (or `ui.keybindings`) with its default.
    pub fn reset_section(&mut self, section: &str) -> Result<(), ConfigError> {
        let defaults = Config::default();
        let mut candidate = self.clone();
        match section {
            "schema_version" => candidate.schema_version = defaults.schema_version,
            "engine" => candidate.engine = defaults.engine,
            "models" => candidate.models = defaults.models,
            "sampling" => candidate.sampling = defaults.sampling,
            "chat" => candidate.chat = defaults.chat,
            "personas" => candidate.personas = defaults.personas,
            "rag" => candidate.rag = defaults.rag,
            "rerank" => candidate.rerank = defaults.rerank,
            "ui" => candidate.ui = defaults.ui,
            "ui.keybindings" => candidate.ui.keybindings = defaults.ui.keybindings,
            "server" => candidate.server = defaults.server,
            "updates" => candidate.updates = defaults.updates,
            "privacy" => candidate.privacy = defaults.privacy,
            other => {
                let mut allowed: Vec<&str> = SECTION_NAMES.to_vec();
                allowed.push("schema_version");
                allowed.push("ui.keybindings");
                let suggestion = closest(other, &allowed);
                return Err(ConfigError(format!(
                    "unknown config section '{other}' (did you mean '{suggestion}'?)"
                )));
            }
        }
        candidate.validate()?;
        *self = candidate;
        Ok(())
    }

    /// Reload class for a dotted key (associated form of [`reload_class`]).
    pub fn reload_class(dotted: &str) -> ReloadClass {
        crate::reload_class(dotted)
    }

    /// Every dotted leaf key (associated form of [`known_leaf_keys`]).
    pub fn known_leaf_keys() -> Vec<&'static str> {
        crate::known_leaf_keys()
    }

    /// Deep-merge two TOML documents (associated form of [`merge_toml_strs`]).
    pub fn merge_toml_strs(base: &str, overlay: &str) -> Result<String, ConfigError> {
        crate::merge_toml_strs(base, overlay)
    }

    /// Write with a `.bak` copy of any existing file first.
    pub fn write_with_backup(&self, path: &Path) -> std::io::Result<()> {
        crate::write_with_backup(path, self)
    }

    /// Apply environment overlays (associated form of [`apply_env_with`]).
    pub fn apply_env_with<F>(&mut self, get: F)
    where
        F: Fn(&str) -> Option<String>,
    {
        crate::apply_env_with(self, get);
    }

    /// Load the effective config (associated form of [`load_effective`]).
    pub fn load_effective(explicit: Option<PathBuf>) -> Result<(Config, PathBuf), ConfigError> {
        crate::load_effective(explicit)
    }
}

fn unknown_override_key_error(dotted: &str) -> ConfigError {
    ConfigError(format!(
        "unknown config key '{dotted}' (overrides use models.overrides.<model-id>.context_size|backend|threads)"
    ))
}

fn parse_value_as(key: &str, raw: &str, current: &toml::Value) -> Result<toml::Value, ConfigError> {
    match current {
        toml::Value::Boolean(_) => raw.parse::<bool>().map(toml::Value::Boolean).map_err(|_| {
            ConfigError(format!(
                "bad value for {key}: {raw:?} (expected true or false)"
            ))
        }),
        toml::Value::Integer(_) => raw
            .parse::<i64>()
            .map(toml::Value::Integer)
            .map_err(|_| ConfigError(format!("bad value for {key}: {raw:?} (expected integer)"))),
        toml::Value::Float(_) => raw
            .parse::<f64>()
            .map(toml::Value::Float)
            .map_err(|_| ConfigError(format!("bad value for {key}: {raw:?} (expected number)"))),
        toml::Value::String(_) => Ok(toml::Value::String(raw.to_string())),
        other => Err(ConfigError(format!(
            "cannot set '{key}' from {other} to a scalar"
        ))),
    }
}

fn navigate_value<'v>(value: &'v toml::Value, parts: &[&str]) -> Option<&'v toml::Value> {
    if parts.is_empty() {
        return Some(value);
    }
    let table = value.as_table()?;
    for take in (1..=parts.len()).rev() {
        let key = parts[..take].join(".");
        if let Some(child) = table.get(&key) {
            if take == parts.len() {
                return Some(child);
            }
            if let Some(found) = navigate_value(child, &parts[take..]) {
                return Some(found);
            }
        }
    }
    None
}

fn get_mut_path<'v>(value: &'v mut toml::Value, parts: &[&str]) -> Option<&'v mut toml::Value> {
    let mut current = value;
    for part in parts {
        let table = current.as_table_mut()?;
        current = table.get_mut(*part)?;
    }
    Some(current)
}

/// Parse a config from TOML text (free-function form of [`Config::from_toml_str`]).
pub fn from_toml_str(text: &str) -> Result<Config, ConfigError> {
    Config::from_toml_str(text)
}

/// Reload class for a dotted key.
pub fn reload_class(dotted: &str) -> ReloadClass {
    if dotted == "schema_version" || dotted.starts_with("server.") || dotted == "updates.channel" {
        return ReloadClass::Restart;
    }
    match dotted {
        "engine.backend"
        | "engine.threads"
        | "engine.context_size"
        | "engine.kv_cache"
        | "engine.mtp"
        | "personas.dir"
        | "rerank.model" => ReloadClass::Reload,
        _ if dotted.starts_with("models.") => ReloadClass::Reload,
        _ => ReloadClass::Live,
    }
}

/// Every dotted leaf key; `ui.keybindings` and `models.overrides` are the
/// pattern leaves standing for their tables.
pub fn known_leaf_keys() -> Vec<&'static str> {
    vec![
        "schema_version",
        "engine.backend",
        "engine.threads",
        "engine.context_size",
        "engine.kv_cache",
        "engine.mtp",
        "engine.seed",
        "models.default",
        "models.models_dir",
        "models.overrides",
        "sampling.temperature",
        "sampling.top_p",
        "sampling.top_k",
        "sampling.min_p",
        "sampling.repetition_penalty",
        "sampling.max_tokens",
        "chat.system_prompt",
        "chat.thinking",
        "chat.citations",
        "chat.stream",
        "personas.dir",
        "personas.default",
        "rag.enabled",
        "rag.chunk_tokens",
        "rag.chunk_overlap",
        "rag.contextual_prefixes",
        "rag.query_rewrites",
        "rag.top_k",
        "rag.candidates",
        "rag.rrf_k",
        "rag.mmr_lambda",
        "rag.rerank",
        "rag.agentic_retry",
        "rerank.model",
        "rerank.top_n",
        "ui.theme",
        "ui.accent",
        "ui.density",
        "ui.font_size",
        "ui.code_theme",
        "ui.reduce_motion",
        "ui.sidebar",
        "ui.dev_mode",
        "ui.keybindings",
        "server.enabled",
        "server.bind",
        "server.port",
        "server.auth_token",
        "updates.channel",
        "updates.auto_check",
        "privacy.telemetry",
        "privacy.log_level",
    ]
}

/// Resolve a config path: explicit > exe-adjacent `config.toml` (only if it
/// exists) > `config_home/inf-pipeline/config.toml`.
pub fn resolve_config_path_with(
    explicit: Option<PathBuf>,
    exe_dir: &Path,
    config_home: Option<PathBuf>,
) -> PathBuf {
    if let Some(path) = explicit {
        return path;
    }
    let adjacent = exe_dir.join("config.toml");
    if adjacent.exists() {
        return adjacent;
    }
    match config_home {
        Some(home) => home.join("inf-pipeline").join("config.toml"),
        None => adjacent,
    }
}

/// Resolve a config path using `INF_CONFIG`, the executable directory, and
/// `$XDG_CONFIG_HOME` (or `$HOME/.config`; `%APPDATA%\InfPipeline` on Windows).
pub fn resolve_config_path(explicit: Option<PathBuf>) -> PathBuf {
    if let Some(path) = explicit {
        return path;
    }
    if let Ok(value) = std::env::var("INF_CONFIG") {
        if !value.trim().is_empty() {
            return PathBuf::from(value);
        }
    }
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."));
    #[cfg(windows)]
    {
        let adjacent = exe_dir.join("config.toml");
        if adjacent.exists() {
            return adjacent;
        }
        if let Ok(appdata) = std::env::var("APPDATA") {
            if !appdata.trim().is_empty() {
                return PathBuf::from(appdata)
                    .join("InfPipeline")
                    .join("config.toml");
            }
        }
        return adjacent;
    }
    #[cfg(not(windows))]
    {
        resolve_config_path_with(None, &exe_dir, config_home_env())
    }
}

#[cfg(not(windows))]
fn config_home_env() -> Option<PathBuf> {
    if let Ok(value) = std::env::var("XDG_CONFIG_HOME") {
        if !value.trim().is_empty() {
            return Some(PathBuf::from(value));
        }
    }
    std::env::var_os("HOME")
        .filter(|home| !home.is_empty())
        .map(|home| PathBuf::from(home).join(".config"))
}

/// Apply `INF_*` environment overlays through a pure getter (invalid numeric
/// values are ignored).
pub fn apply_env_with<F>(config: &mut Config, get: F)
where
    F: Fn(&str) -> Option<String>,
{
    if let Some(value) = get("INF_MODELS_DIR") {
        config.models.models_dir = value;
    }
    if let Some(value) = get("INF_SERVER_AUTH_TOKEN") {
        config.server.auth_token = value;
    }
    if let Some(value) = get("INF_THREADS") {
        if let Ok(threads) = value.parse::<u32>() {
            config.engine.threads = threads;
        }
    }
    if let Some(value) = get("INF_TEMPERATURE") {
        if let Ok(temperature) = value.parse::<f64>() {
            config.sampling.temperature = temperature;
        }
    }
}

/// Load the effective config: the resolved file when it exists (parsed and
/// validated), otherwise [`Config::default`] (no file is created). The
/// `INF_*` environment overlay is then applied and re-validated.
pub fn load_effective(explicit: Option<PathBuf>) -> Result<(Config, PathBuf), ConfigError> {
    let path = resolve_config_path(explicit);
    let mut config = if path.exists() {
        let text = std::fs::read_to_string(&path)
            .map_err(|e| ConfigError(format!("cannot read {}: {e}", path.display())))?;
        Config::from_toml_str(&text)?
    } else {
        Config::default()
    };
    apply_env_with(&mut config, |key| std::env::var(key).ok());
    config.validate()?;
    Ok((config, path))
}

fn toml_auth_token(value: &toml::Value) -> Option<String> {
    value
        .get("server")
        .and_then(|server| server.get("auth_token"))
        .and_then(|token| token.as_str())
        .map(str::to_string)
}

/// Deep-merge two TOML documents; overlay tables merge recursively and
/// overlay scalars win. Special case: `server.auth_token` — an overlay
/// value of `""` or `"***"` (the redacted/blanked export form) never
/// destroys a non-empty base token; a real overlay token replaces it.
pub fn merge_toml_strs(base: &str, overlay: &str) -> Result<String, ConfigError> {
    let mut base_value: toml::Value = base
        .parse()
        .map_err(|e| ConfigError(format!("invalid base TOML: {}", summarize_toml_error(&e))))?;
    let overlay_value: toml::Value = overlay.parse().map_err(|e| {
        ConfigError(format!(
            "invalid overlay TOML: {}",
            summarize_toml_error(&e)
        ))
    })?;
    let base_token = toml_auth_token(&base_value);
    let overlay_token = toml_auth_token(&overlay_value);
    deep_merge(&mut base_value, overlay_value);
    if matches!(overlay_token.as_deref(), Some("") | Some("***")) {
        if let Some(token) = base_token.as_deref().filter(|t| !t.is_empty()) {
            if let Some(server) = base_value
                .get_mut("server")
                .and_then(|server| server.as_table_mut())
            {
                server.insert(
                    "auth_token".to_string(),
                    toml::Value::String(token.to_string()),
                );
            }
        }
    }
    toml::to_string(&base_value).map_err(|e| {
        ConfigError(redact_secrets(&format!(
            "cannot serialize merged TOML: {e}"
        )))
    })
}

fn deep_merge(base: &mut toml::Value, overlay: toml::Value) {
    match (&mut *base, overlay) {
        (toml::Value::Table(base_table), toml::Value::Table(overlay_table)) => {
            for (key, value) in overlay_table {
                match base_table.get_mut(&key) {
                    Some(existing) => deep_merge(existing, value),
                    None => {
                        base_table.insert(key, value);
                    }
                }
            }
        }
        (slot, overlay_value) => *slot = overlay_value,
    }
}

/// Write `config` to `path` atomically, copying any existing file to
/// `<path>.bak` first. The new content goes to `<path>.tmp-<pid>` in the
/// same directory, is synced, then renamed over the target (on rename
/// failure the destination is removed and the rename retried once, for
/// Windows-style semantics; the tmp file is cleaned up on failure). On
/// Unix the written file gets `0600` permissions (it may hold a token).
pub fn write_with_backup(path: &Path, config: &Config) -> std::io::Result<()> {
    use std::io::Write as _;

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut tmp_os = path.as_os_str().to_owned();
    tmp_os.push(format!(".tmp-{}", std::process::id()));
    let tmp = PathBuf::from(tmp_os);
    let write_tmp = (|| -> std::io::Result<()> {
        // Create with 0600 from the start on Unix: the tmp file holds the
        // token-bearing config, so there must be no world-readable window
        // between create and chmod.
        #[cfg(unix)]
        let mut file = {
            use std::os::unix::fs::OpenOptionsExt as _;
            std::fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .mode(0o600)
                .open(&tmp)?
        };
        #[cfg(not(unix))]
        let mut file = std::fs::File::create(&tmp)?;
        file.write_all(config.to_toml_string().as_bytes())?;
        file.sync_all()?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600))?;
        }
        Ok(())
    })();
    if let Err(e) = write_tmp {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if path.exists() {
        let mut backup = path.as_os_str().to_owned();
        backup.push(".bak");
        let backup_path = PathBuf::from(backup);
        if let Err(e) = std::fs::copy(path, &backup_path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            // The .bak holds the same token; tighten its mode too. If chmod
            // fails the write itself already succeeded — surface the error
            // rather than silently leaving a readable backup.
            if let Err(e) =
                std::fs::set_permissions(&backup_path, std::fs::Permissions::from_mode(0o600))
            {
                let _ = std::fs::remove_file(&tmp);
                return Err(e);
            }
        }
    }
    match std::fs::rename(&tmp, path) {
        Ok(()) => Ok(()),
        Err(first) => {
            let _ = std::fs::remove_file(path);
            match std::fs::rename(&tmp, path) {
                Ok(()) => Ok(()),
                Err(_) => {
                    let _ = std::fs::remove_file(&tmp);
                    Err(first)
                }
            }
        }
    }
}

/// A shareable setup bundle: persona + theme + model + sampling/RAG presets.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recipe {
    pub schema_version: u32,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persona_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub theme: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampling: Option<SamplingCfg>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rag: Option<RagCfg>,
}

impl Recipe {
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.schema_version != 1 {
            return Err(schema_version_err(self.schema_version));
        }
        if self.name.trim().is_empty() {
            return Err(ConfigError("recipe name must be non-empty".to_string()));
        }
        if let Some(sampling) = &self.sampling {
            check_sampling(sampling)?;
        }
        if let Some(rag) = &self.rag {
            check_rag(rag)?;
        }
        Ok(())
    }

    /// Apply this recipe onto `config`, replacing only the fields present.
    pub fn apply_to(&self, config: &mut Config) {
        if let Some(persona_id) = &self.persona_id {
            config.personas.default = persona_id.clone();
        }
        if let Some(theme) = &self.theme {
            config.ui.theme = theme.clone();
        }
        if let Some(model_id) = &self.model_id {
            config.models.default = model_id.clone();
        }
        if let Some(sampling) = &self.sampling {
            config.sampling = sampling.clone();
        }
        if let Some(rag) = &self.rag {
            config.rag = rag.clone();
        }
    }

    pub fn to_json_string(&self) -> Result<String, ConfigError> {
        self.validate()?;
        serde_json::to_string_pretty(self)
            .map_err(|e| ConfigError(format!("cannot serialize recipe: {e}")))
    }

    pub fn from_json_str(text: &str) -> Result<Self, ConfigError> {
        let recipe: Self = serde_json::from_str(text)
            .map_err(|e| ConfigError(format!("invalid recipe JSON: {e}")))?;
        recipe.validate()?;
        Ok(recipe)
    }
}

fn is_slug(value: &str) -> bool {
    !value.is_empty()
        && value
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
        && value
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
}

/// A theme token value must be a plain CSS color with no url()/expression
/// surface: `#` + 3–8 hex digits, `rgb(r, g, b)` with 1–3 digit channels,
/// or a bare alphabetic named-color word (`^[a-zA-Z]+$`).
fn is_valid_token_value(value: &str) -> bool {
    if let Some(hex) = value.strip_prefix('#') {
        return (3..=8).contains(&hex.len()) && hex.chars().all(|c| c.is_ascii_hexdigit());
    }
    if let Some(inner) = value
        .strip_prefix("rgb(")
        .and_then(|rest| rest.strip_suffix(')'))
    {
        let parts: Vec<&str> = inner.split(',').collect();
        return parts.len() == 3
            && parts.iter().all(|part| {
                let part = part.trim();
                (1..=3).contains(&part.len()) && part.chars().all(|c| c.is_ascii_digit())
            });
    }
    !value.is_empty() && value.chars().all(|c| c.is_ascii_alphabetic())
}

fn is_token_key(value: &str) -> bool {
    let mut chars = value.chars();
    match chars.next() {
        Some(first) if first.is_ascii_lowercase() => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
}

/// A theme pack: design tokens plus optional restricted CSS.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ThemePack {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub tokens: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub css: Option<String>,
}

impl ThemePack {
    pub fn validate(&self) -> Result<(), ConfigError> {
        if !is_slug(&self.id) {
            return Err(ConfigError(format!(
                "theme pack id {:?} must be a slug ([a-z0-9-])",
                self.id
            )));
        }
        for (key, value) in &self.tokens {
            if !is_token_key(key) {
                return Err(ConfigError(format!(
                    "theme token key {key:?} must match ^[a-z][a-z0-9-]*$"
                )));
            }
            if !is_valid_token_value(value) {
                return Err(ConfigError(format!(
                    "theme token {key:?} value {value:?} is not a valid color \
                     (expected #hex, rgb(r, g, b) or a named color word)"
                )));
            }
        }
        if let Some(css) = &self.css {
            let lowered = css.to_lowercase();
            for needle in [
                "url(",
                "@import",
                "script",
                "javascript:",
                "expression(",
                "<",
            ] {
                if lowered.contains(needle) {
                    return Err(ConfigError(format!(
                        "theme pack css is rejected: contains forbidden {needle:?} (no remote URLs, imports or scripts)"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// A persona: an id, a display name and a system prompt.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Persona {
    pub id: String,
    pub name: String,
    pub system_prompt: String,
}

impl Persona {
    pub fn validate(&self) -> Result<(), ConfigError> {
        if !is_slug(&self.id) {
            return Err(ConfigError(format!(
                "persona id {:?} must be a slug ([a-z0-9-])",
                self.id
            )));
        }
        if self.name.trim().is_empty() {
            return Err(ConfigError("persona name must be non-empty".to_string()));
        }
        if self.system_prompt.trim().is_empty() {
            return Err(ConfigError(
                "persona system_prompt must be non-empty".to_string(),
            ));
        }
        Ok(())
    }
}
