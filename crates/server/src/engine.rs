//! Engine abstraction behind the HTTP server.
//!
//! [`Engine`] decouples the axum handlers from the blocking, CPU-only
//! `inf-engine` runtime: generation runs on a blocking thread and streams
//! [`GenEvent`]s over a tokio mpsc channel, embeddings/rerank are plain
//! blocking calls. [`RealEngine`] adapts [`inf_engine::Model`] (loaded with
//! the CPU default); all real model operations serialize on one internal
//! mutex by design — one sequence at a time, matching the single-session
//! engine.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use inf_engine::chat::{ChatMessage, Role};
use inf_engine::sampling::{sample, Rng, SamplerParams};
use inf_engine::{Model, TokenizerAdapter, RERANK_DEFAULT_INSTRUCTION};
use tokio::sync::mpsc::Sender;

/// One chat message (role name as on the wire, e.g. `"user"`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ChatMsg {
    pub role: String,
    pub content: String,
}

/// Generation request.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct GenRequest {
    pub messages: Vec<ChatMsg>,
    pub max_tokens: usize,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<i64>,
    #[serde(default)]
    pub min_p: Option<f64>,
    #[serde(default)]
    pub seed: Option<u64>,
}

/// Map a [`GenRequest`] onto sampler params: CLI-pattern defaults
/// (temperature 0.7, top_k 20, top_p 0.9) unless a field is `Some`; the
/// seed defaults to 42 so smoke runs are deterministic. A negative
/// `top_k` is clamped back to the default (i.e. treated like `None`).
/// Extracted from `RealEngine::generate` so the mapping is unit-testable
/// without loading a model.
fn sampler_params_for(req: &GenRequest) -> SamplerParams {
    let seed = req.seed.unwrap_or(42);
    let mut params = SamplerParams {
        seed,
        ..Default::default()
    };
    if let Some(t) = req.temperature {
        params.temperature = t;
    }
    if let Some(p) = req.top_p {
        params.top_p = p;
    }
    if let Some(k) = req.top_k {
        if k >= 0 {
            params.top_k = k as usize;
        }
    }
    if let Some(p) = req.min_p {
        params.min_p = p as f32;
    }
    params
}

/// Events produced by [`Engine::generate`].
#[derive(Debug, Clone)]
pub enum GenEvent {
    /// One decoded token's text.
    Token(String),
    /// Generation finished. `finish_reason` is `"stop"`, `"length"` or
    /// `"cancelled"`.
    Done {
        finish_reason: &'static str,
        prompt_tokens: usize,
        completion_tokens: usize,
    },
}

/// Engine failures surfaced to the HTTP layer.
#[derive(Debug, Clone)]
pub enum EngineError {
    /// The request itself is invalid (e.g. prompt ≥ context limit).
    /// Maps to HTTP 400.
    BadRequest(String),
    /// The loaded model/runtime cannot do this (e.g. embeddings on the
    /// hybrid runtime). Maps to HTTP 501.
    NotSupported(String),
    /// A real failure. Maps to HTTP 500.
    Fatal(String),
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadRequest(msg) | Self::NotSupported(msg) | Self::Fatal(msg) => {
                write!(f, "{msg}")
            }
        }
    }
}

/// Blocking engine surface used by the server. Implementations must check
/// `cancel` between decode steps and emit [`GenEvent::Done`] with
/// `"cancelled"` instead of running to completion once it is set.
pub trait Engine: Send + Sync {
    /// Model identifier reported by `/v1/models` and `/health`.
    fn info(&self) -> &str;

    /// Generate a completion, streaming token events into `tx`. Blocking:
    /// call from `spawn_blocking`. Returns `Err` (without a trailing
    /// `Done`) on fatal failure so the HTTP layer can answer 500 on the
    /// non-streaming path and simply close the stream otherwise.
    fn generate(
        &self,
        req: GenRequest,
        cancel: Arc<AtomicBool>,
        tx: Sender<GenEvent>,
    ) -> Result<(), EngineError>;

    /// Embed each text: last-token pooled, L2-normalized (Qwen3 dense only).
    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EngineError>;

    /// Relevance score in `[0, 1]` per document (Qwen3 dense only).
    fn rerank(&self, query: &str, docs: &[String]) -> Result<Vec<f32>, EngineError>;
}

/// Production engine: a CPU-loaded [`Model`] plus its tokenizer.
///
/// Embedding/rerank availability is decided from the *loaded* model's
/// architecture — [`Model::arch`] is a public, infallible peek at the
/// runtime that `Model::load` dispatched to, so no second GGUF open is
/// needed and nothing panics: the dense variant carries the
/// [`inf_engine::Qwen3Engine`] (whose `load`, via `Qwen3Config::from_meta`,
/// cleanly errors `UnsupportedArchitecture` on a `qwen35` file instead of
/// panicking); the hybrid variant has no embedding head and yields
/// [`EngineError::NotSupported`].
pub struct RealEngine {
    model: Model,
    tokenizer: TokenizerAdapter,
    model_path: PathBuf,
    model_id: String,
    lock: Mutex<()>,
}

impl RealEngine {
    /// Load `model_path` (CPU) + `tokenizer_path`; `model_id` is the wire id.
    pub fn load(
        model_path: &Path,
        tokenizer_path: &Path,
        model_id: String,
    ) -> Result<Self, String> {
        Self::load_with_backend(model_path, tokenizer_path, model_id, None)
    }

    /// Load with an optional compute backend attached (e.g. wgpu). `None`
    /// is the CPU reference path. Backend errors during generation
    /// propagate; there is no silent CPU fallback for wired GPU paths.
    pub fn load_with_backend(
        model_path: &Path,
        tokenizer_path: &Path,
        model_id: String,
        backend: Option<std::sync::Arc<dyn inf_engine::Backend>>,
    ) -> Result<Self, String> {
        let model = Model::load_with_backend(model_path, backend)
            .map_err(|e| format!("cannot load {}: {e}", model_path.display()))?;
        let tokenizer = TokenizerAdapter::from_file(tokenizer_path)
            .map_err(|e| format!("cannot load {}: {e}", tokenizer_path.display()))?;
        Ok(Self {
            model,
            tokenizer,
            model_path: model_path.to_path_buf(),
            model_id,
            lock: Mutex::new(()),
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, ()> {
        self.lock.lock().unwrap_or_else(|p| p.into_inner())
    }
}

impl Engine for RealEngine {
    fn info(&self) -> &str {
        &self.model_id
    }

    fn generate(
        &self,
        req: GenRequest,
        cancel: Arc<AtomicBool>,
        tx: Sender<GenEvent>,
    ) -> Result<(), EngineError> {
        let _guard = self.lock();
        let fatal = |msg: String| EngineError::Fatal(msg);

        let messages: Vec<ChatMessage> = req
            .messages
            .iter()
            .map(|m| ChatMessage {
                role: match m.role.as_str() {
                    "system" => Role::System,
                    "assistant" => Role::Assistant,
                    _ => Role::User,
                },
                content: m.content.clone(),
            })
            .collect();
        let rendered = self.model.chat_template().render(&messages, true);
        let prompt_ids = self
            .tokenizer
            .encode_prompt(&rendered)
            .map_err(|e| fatal(format!("prompt encode failed: {e}")))?;
        if prompt_ids.is_empty() {
            return Err(fatal("prompt encoded to zero tokens".to_string()));
        }
        let prompt_tokens = prompt_ids.len();
        let limit = self.model.context_length();
        if prompt_tokens >= limit {
            return Err(EngineError::BadRequest(format!(
                "prompt is {prompt_tokens} tokens, context limit is {limit}"
            )));
        }
        let max_tokens = req.max_tokens.min(limit - prompt_tokens);

        let params = sampler_params_for(&req);
        let seed = params.seed;
        let mut rng = Rng::new(seed);
        let stop = [
            self.tokenizer.special().im_end,
            self.tokenizer.special().endoftext,
        ];

        let mut session = self.model.new_session();
        let mut logits = session
            .prefill(&prompt_ids)
            .map_err(|e| fatal(format!("prefill failed: {e}")))?;

        let mut completion_tokens = 0usize;
        let mut finish_reason: &'static str = "length";
        // Incremental decode-delta: decode the whole prefix each step and
        // emit only the new suffix. Decoding single tokens alone garbles
        // multi-byte characters split across tokens (byte-level BPE); a
        // trailing U+FFFD marks an incomplete sequence and is held back
        // until the next token resolves it (flushed once after the loop).
        let mut generated_ids: Vec<u32> = Vec::new();
        let mut emitted = String::new();
        for _ in 0..max_tokens {
            // Cancellation is checked BEFORE every decode step.
            if cancel.load(Ordering::Relaxed) {
                finish_reason = "cancelled";
                break;
            }
            let next = sample(&logits, &params, &mut rng);
            if stop.contains(&next) {
                finish_reason = "stop";
                break;
            }
            generated_ids.push(next);
            completion_tokens += 1;
            let decoded = self
                .tokenizer
                .decode(&generated_ids, true)
                .map_err(|e| fatal(format!("decode failed: {e}")))?;
            let visible_len = decoded.trim_end_matches('\u{fffd}').len();
            let visible = &decoded[..visible_len];
            // Prefix guard (no panic path): normally `visible` extends
            // `emitted`; if a resync ever breaks that (e.g. a held-back
            // replacement char resolving differently), adopt `visible`
            // as the new baseline and emit nothing this step.
            match visible.strip_prefix(emitted.as_str()) {
                Some(delta) if !delta.is_empty() => {
                    let delta = delta.to_string();
                    emitted.push_str(&delta);
                    if tx.blocking_send(GenEvent::Token(delta)).is_err() {
                        // Receiver gone: treat as cancellation and stop work.
                        finish_reason = "cancelled";
                        break;
                    }
                }
                Some(_) => {}
                None => {
                    eprintln!("inf-server: decode prefix mismatch; resyncing emitted baseline");
                    emitted = visible.to_string();
                }
            }
            if completion_tokens >= max_tokens {
                finish_reason = "length";
                break;
            }
            logits = session
                .decode(next)
                .map_err(|e| fatal(format!("decode failed: {e}")))?;
        }
        // Flush any held-back tail (e.g. a character completed only by the
        // final token, or a genuine trailing replacement character).
        if finish_reason != "cancelled" && !generated_ids.is_empty() {
            if let Ok(decoded) = self.tokenizer.decode(&generated_ids, true) {
                if let Some(delta) = decoded.strip_prefix(emitted.as_str()) {
                    if !delta.is_empty() {
                        let _ = tx.blocking_send(GenEvent::Token(delta.to_string()));
                    }
                }
            }
        }

        let _ = tx.blocking_send(GenEvent::Done {
            finish_reason,
            prompt_tokens,
            completion_tokens,
        });
        Ok(())
    }

    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EngineError> {
        let _guard = self.lock();
        match &self.model {
            Model::Qwen3(engine) => {
                let mut out = Vec::with_capacity(texts.len());
                for text in texts {
                    let vector = engine
                        .embed_text(&self.tokenizer, text)
                        .map_err(|e| EngineError::Fatal(format!("embedding failed: {e}")))?;
                    out.push(vector);
                }
                Ok(out)
            }
            Model::Qwen35(_) => Err(EngineError::NotSupported(format!(
                "embedding head unavailable for hybrid runtime ({}) loaded from {}",
                self.model.arch(),
                self.model_path.display()
            ))),
        }
    }

    fn rerank(&self, query: &str, docs: &[String]) -> Result<Vec<f32>, EngineError> {
        let _guard = self.lock();
        match &self.model {
            Model::Qwen3(engine) => {
                let ids = inf_engine::RerankIds::from_tokenizer(&self.tokenizer)
                    .map_err(|e| EngineError::Fatal(format!("reranker setup failed: {e}")))?;
                let mut out = Vec::with_capacity(docs.len());
                for doc in docs {
                    let score = engine
                        .rerank_with_ids(
                            &self.tokenizer,
                            &ids,
                            RERANK_DEFAULT_INSTRUCTION,
                            query,
                            doc,
                        )
                        .map_err(|e| EngineError::Fatal(format!("rerank failed: {e}")))?;
                    out.push(score);
                }
                Ok(out)
            }
            Model::Qwen35(_) => Err(EngineError::NotSupported(format!(
                "rerank head unavailable for hybrid runtime ({}) loaded from {}",
                self.model.arch(),
                self.model_path.display()
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chat_msg(role: &str, content: &str) -> ChatMsg {
        ChatMsg {
            role: role.to_string(),
            content: content.to_string(),
        }
    }

    #[test]
    fn request_defaults_are_carried() {
        let req = GenRequest {
            messages: vec![chat_msg("user", "hi")],
            max_tokens: 256,
            temperature: None,
            top_p: None,
            top_k: None,
            min_p: None,
            seed: None,
        };
        assert_eq!(req.seed.unwrap_or(42), 42);
        assert_eq!(req.messages[0].role, "user");
    }

    #[test]
    fn sampler_params_apply_top_k_and_min_p() {
        let req = GenRequest {
            messages: vec![chat_msg("user", "hi")],
            max_tokens: 256,
            temperature: Some(0.9),
            top_p: Some(0.95),
            top_k: Some(7),
            min_p: Some(0.05),
            seed: Some(42),
        };
        let params = sampler_params_for(&req);
        assert_eq!(params.top_k, 7);
        assert!((params.min_p - 0.05).abs() < 1e-6);
        assert_eq!(params.temperature, 0.9);
        assert_eq!(params.top_p, 0.95);
        assert_eq!(params.seed, 42);
    }

    #[test]
    fn sampler_params_keep_defaults_when_absent() {
        let req = GenRequest {
            messages: vec![chat_msg("user", "hi")],
            max_tokens: 256,
            temperature: None,
            top_p: None,
            top_k: None,
            min_p: None,
            seed: None,
        };
        let params = sampler_params_for(&req);
        let default = SamplerParams::default();
        assert_eq!(params.top_k, default.top_k);
        assert_eq!(params.min_p, default.min_p);
        assert_eq!(params.temperature, default.temperature);
        assert_eq!(params.top_p, default.top_p);
        assert_eq!(params.seed, 42);
    }

    #[test]
    fn sampler_params_clamp_negative_top_k_to_default() {
        let req = GenRequest {
            messages: vec![chat_msg("user", "hi")],
            max_tokens: 256,
            temperature: None,
            top_p: None,
            top_k: Some(-3),
            min_p: None,
            seed: None,
        };
        assert_eq!(
            sampler_params_for(&req).top_k,
            SamplerParams::default().top_k
        );
    }

    #[test]
    fn gen_request_serde_roundtrip_and_absent_defaults() {
        let req = GenRequest {
            messages: vec![chat_msg("user", "hi")],
            max_tokens: 256,
            temperature: Some(0.9),
            top_p: Some(0.95),
            top_k: Some(7),
            min_p: Some(0.05),
            seed: Some(42),
        };
        let json = serde_json::to_string(&req).unwrap();
        assert_eq!(serde_json::from_str::<GenRequest>(&json).unwrap(), req);
        // Absent optional fields (incl. the new top_k/min_p) default to None.
        let bare = r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":16}"#;
        let parsed: GenRequest = serde_json::from_str(bare).unwrap();
        assert_eq!(parsed.top_k, None);
        assert_eq!(parsed.min_p, None);
        assert_eq!(parsed.temperature, None);
        assert_eq!(parsed.top_p, None);
        assert_eq!(parsed.seed, None);
    }
}
