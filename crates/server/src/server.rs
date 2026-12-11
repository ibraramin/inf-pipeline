//! OpenAI-compatible HTTP surface (axum).
//!
//! `GET /health` is public. `/v1/models`, `/v1/chat/completions`,
//! `/v1/embeddings` and `/v1/rerank` sit behind bearer auth when a token is
//! configured (all of them, so an unauthenticated client learns nothing but
//! health). Chat generation is serialized: one in-flight generation holds
//! the semaphore permit, further chats get `429` instead of queueing.
//! Client disconnect during streaming drops the SSE body, whose guard flips
//! the generation cancel flag — the blocking loop observes it before its
//! next decode step.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::rejection::JsonRejection;
use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::middleware::{self, Next};
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream::{self, Stream};
use serde::Deserialize;
use tokio::sync::mpsc;
use tokio::sync::Semaphore;

use crate::engine::{ChatMsg, Engine, EngineError, GenEvent, GenRequest};

const DEFAULT_MAX_TOKENS: usize = 256;
const MAX_TOKENS_CAP: usize = 4096;

#[derive(Clone)]
pub struct AppState {
    pub engine: Arc<dyn Engine>,
    pub model_id: String,
    pub auth_token: Option<String>,
    pub gen_sem: Arc<Semaphore>,
}

impl AppState {
    pub fn new(engine: Arc<dyn Engine>, model_id: String, auth_token: Option<String>) -> Self {
        Self {
            engine,
            model_id,
            auth_token,
            gen_sem: Arc::new(Semaphore::new(1)),
        }
    }
}

/// Build the router: public health + bearer-protected `/v1/*`.
pub fn router(state: AppState) -> Router {
    let protected = Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/rerank", post(rerank))
        .route_layer(middleware::from_fn_with_state(state.clone(), require_auth))
        .with_state(state.clone());
    Router::new()
        .route("/health", get(health))
        .merge(protected)
        .with_state(state)
}

/// Constant-time byte equality (hand-rolled; no new dependency): folds a
/// length difference and every byte (zero-padded) into one accumulator so
/// the comparison does not short-circuit on the first mismatch.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut acc = (a.len() ^ b.len()) as u32;
    let n = a.len().max(b.len());
    for i in 0..n {
        let x = a.get(i).copied().unwrap_or(0);
        let y = b.get(i).copied().unwrap_or(0);
        acc |= (x ^ y) as u32;
    }
    acc == 0
}

async fn require_auth(State(state): State<AppState>, req: Request, next: Next) -> Response {
    // Defense-in-depth (main.rs also normalizes): a stored token that is
    // empty after trimming behaves exactly like no token configured.
    let token = state
        .auth_token
        .as_deref()
        .map(str::trim)
        .filter(|t| !t.is_empty());
    let Some(token) = token else {
        return next.run(req).await;
    };
    let presented = req
        .headers()
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| {
            let (scheme, rest) = v.split_once(' ')?;
            if scheme.eq_ignore_ascii_case("bearer") {
                Some(rest.trim())
            } else {
                None
            }
        });
    if presented.is_some_and(|p| constant_time_eq(p.as_bytes(), token.as_bytes())) {
        next.run(req).await
    } else {
        error_response(
            StatusCode::UNAUTHORIZED,
            "invalid or missing bearer token",
            None,
        )
    }
}

/// OpenAI-style error envelope: `{error:{message,type,code}}`.
fn error_response(status: StatusCode, message: &str, code: Option<String>) -> Response {
    let kind = if status.is_server_error() {
        "server_error"
    } else {
        "invalid_request_error"
    };
    let code = code.unwrap_or_else(|| status.as_u16().to_string());
    (
        status,
        Json(serde_json::json!({
            "error": { "message": message, "type": kind, "code": code }
        })),
    )
        .into_response()
}

/// Map an axum `Json` rejection into the same envelope (status preserved).
fn rejection_response(err: JsonRejection) -> Response {
    error_response(err.status(), &err.body_text(), None)
}

fn engine_error_response(err: &EngineError) -> Response {
    match err {
        EngineError::BadRequest(msg) => {
            error_response(StatusCode::BAD_REQUEST, msg, Some("bad_request".into()))
        }
        EngineError::NotSupported(msg) => error_response(
            StatusCode::NOT_IMPLEMENTED,
            msg,
            Some("not_supported".into()),
        ),
        EngineError::Fatal(msg) => {
            eprintln!("inf-server: engine error: {msg}");
            error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                msg,
                Some("engine_error".into()),
            )
        }
    }
}

async fn health(State(state): State<AppState>) -> Response {
    Json(serde_json::json!({
        "status": "ok",
        "model": state.model_id,
    }))
    .into_response()
}

async fn models(State(state): State<AppState>) -> Response {
    Json(serde_json::json!({
        "object": "list",
        "data": [{
            "id": state.model_id,
            "object": "model",
            "created": 0,
            "owned_by": "inf-server",
        }],
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
struct ChatRequest {
    model: Option<String>,
    messages: Vec<ChatMsg>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
}

impl ChatRequest {
    fn effective_max_tokens(&self) -> usize {
        self.max_tokens
            .or(self.max_completion_tokens)
            .unwrap_or(DEFAULT_MAX_TOKENS)
            .min(MAX_TOKENS_CAP)
    }
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

static REQUEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn completion_id() -> String {
    format!(
        "chatcmpl-{}-{}",
        now_secs(),
        REQUEST_SEQ.fetch_add(1, Ordering::Relaxed)
    )
}

/// Sets the generation cancel flag when dropped (client disconnect or the
/// handler/stream being torn down).
struct CancelGuard(Arc<AtomicBool>);

impl Drop for CancelGuard {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

fn chunk_json(
    id: &str,
    model: &str,
    created: u64,
    content: Option<&str>,
    finish_reason: Option<&str>,
) -> String {
    serde_json::json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": content.map(|c| serde_json::json!({ "content": c }))
                .unwrap_or_else(|| serde_json::json!({})),
            "finish_reason": finish_reason,
        }],
    })
    .to_string()
}

struct SseState {
    rx: Option<mpsc::Receiver<GenEvent>>,
    _guard: CancelGuard,
    id: String,
    model: String,
    created: u64,
    finished: bool,
}

fn sse_stream(
    rx: mpsc::Receiver<GenEvent>,
    guard: CancelGuard,
    id: String,
    model: String,
    created: u64,
) -> impl Stream<Item = Result<Event, std::convert::Infallible>> {
    let initial = SseState {
        rx: Some(rx),
        _guard: guard,
        id,
        model,
        created,
        finished: false,
    };
    stream::unfold(initial, |mut state: SseState| async move {
        if state.finished {
            return None;
        }
        let event = match state.rx.as_mut() {
            Some(rx) => rx.recv().await,
            None => None,
        };
        match event {
            Some(GenEvent::Token(text)) => {
                let data = chunk_json(&state.id, &state.model, state.created, Some(&text), None);
                Some((Ok(Event::default().data(data)), state))
            }
            Some(GenEvent::Done { finish_reason, .. }) => {
                state.finished = true;
                state.rx = None;
                if finish_reason == "cancelled" {
                    // Cancelled final chunk omitted; just [DONE].
                    Some((Ok(Event::default().data("[DONE]")), state))
                } else {
                    let data = chunk_json(
                        &state.id,
                        &state.model,
                        state.created,
                        None,
                        Some(finish_reason),
                    );
                    // Emit the final chunk now; [DONE] follows via a
                    // one-shot state flag handled below by re-entering
                    // with rx=None -> falls into the None arm next call.
                    state.finished = false;
                    state.rx = None;
                    Some((Ok(Event::default().data(data)), state))
                }
            }
            None => {
                state.finished = true;
                Some((Ok(Event::default().data("[DONE]")), state))
            }
        }
    })
}

async fn chat_completions(
    State(state): State<AppState>,
    req: Result<Json<ChatRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match req {
        Ok(json) => json,
        Err(rejection) => return rejection_response(rejection),
    };
    if let Some(model) = &req.model {
        if model != &state.model_id {
            return error_response(
                StatusCode::NOT_FOUND,
                &format!(
                    "model {model:?} not found (this server serves {:?})",
                    state.model_id
                ),
                Some("model_not_found".into()),
            );
        }
    }
    if req.messages.is_empty() {
        return error_response(StatusCode::BAD_REQUEST, "messages must be non-empty", None);
    }
    let requested_max = req.max_tokens.or(req.max_completion_tokens);
    if requested_max == Some(0) {
        return error_response(StatusCode::BAD_REQUEST, "max_tokens must be positive", None);
    }

    let permit = match state.gen_sem.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => {
            return error_response(
                StatusCode::TOO_MANY_REQUESTS,
                "a generation is already in progress",
                Some("concurrency_limit".into()),
            );
        }
    };

    let gen_request = GenRequest {
        messages: req.messages.clone(),
        max_tokens: req.effective_max_tokens(),
        temperature: req.temperature,
        top_p: req.top_p,
        // HTTP ChatRequest has no top_k/min_p this increment: None keeps
        // the sampler defaults unchanged on the HTTP path.
        top_k: None,
        min_p: None,
        seed: req.seed,
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let (tx, mut rx) = mpsc::channel::<GenEvent>(32);
    let engine = Arc::clone(&state.engine);
    let cancel_for_gen = Arc::clone(&cancel);
    let gen_handle = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let result = engine.generate(gen_request, cancel_for_gen, tx);
        if let Err(e) = &result {
            eprintln!("inf-server: generation failed: {e}");
        }
        result
    });

    if req.stream.unwrap_or(false) {
        let guard = CancelGuard(Arc::clone(&cancel));
        let body = sse_stream(
            rx,
            guard,
            completion_id(),
            state.model_id.clone(),
            now_secs(),
        );
        Sse::new(body).into_response()
    } else {
        // Guard lives until collection ends; a dropped handler future
        // (client disconnect) flips the flag for the blocking loop.
        let _guard = CancelGuard(Arc::clone(&cancel));
        let mut content = String::new();
        let mut done: Option<(String, usize, usize)> = None;
        while let Some(event) = rx.recv().await {
            match event {
                GenEvent::Token(text) => content.push_str(&text),
                GenEvent::Done {
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                } => {
                    done = Some((finish_reason.to_string(), prompt_tokens, completion_tokens));
                    break;
                }
            }
        }
        match done {
            Some((finish_reason, prompt_tokens, completion_tokens)) => Json(serde_json::json!({
                "id": completion_id(),
                "object": "chat.completion",
                "created": now_secs(),
                "model": state.model_id,
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": content },
                    "finish_reason": finish_reason,
                }],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            }))
            .into_response(),
            // No Done: the blocking task ended (its sender dropped). Surface
            // its real error — BadRequest (e.g. prompt too long) → 400 with
            // the engine message, Fatal → 500 with message — instead of a
            // generic collapse. (Stream path intentionally keeps the
            // disclosed close-with-[DONE] behavior; see BENCHMARKS.)
            None => match gen_handle.await {
                Ok(Err(e)) => engine_error_response(&e),
                _ => error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "generation ended without completing",
                    Some("engine_error".into()),
                ),
            },
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum EmbeddingInput {
    One(String),
    Many(Vec<String>),
}

#[derive(Debug, Deserialize)]
struct EmbeddingRequest {
    input: EmbeddingInput,
    #[serde(default)]
    model: Option<String>,
}

impl EmbeddingInput {
    fn into_vec(self) -> Vec<String> {
        match self {
            Self::One(s) => vec![s],
            Self::Many(v) => v,
        }
    }
}

async fn embeddings(
    State(state): State<AppState>,
    req: Result<Json<EmbeddingRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match req {
        Ok(json) => json,
        Err(rejection) => return rejection_response(rejection),
    };
    if let Some(model) = &req.model {
        if model != &state.model_id {
            return error_response(
                StatusCode::NOT_FOUND,
                &format!(
                    "model {model:?} not found (this server serves {:?})",
                    state.model_id
                ),
                Some("model_not_found".into()),
            );
        }
    }
    let texts = req.input.into_vec();
    if texts.iter().any(|t| t.is_empty()) {
        return error_response(
            StatusCode::BAD_REQUEST,
            "embedding inputs must be non-empty",
            None,
        );
    }
    let engine = Arc::clone(&state.engine);
    match tokio::task::spawn_blocking(move || engine.embed(&texts)).await {
        Ok(Ok(vectors)) => {
            let data: Vec<serde_json::Value> = vectors
                .into_iter()
                .enumerate()
                .map(|(index, embedding)| {
                    serde_json::json!({
                        "object": "embedding",
                        "index": index,
                        "embedding": embedding,
                    })
                })
                .collect();
            Json(serde_json::json!({
                "object": "list",
                "model": state.model_id,
                "data": data,
                // Token counts are not tracked for embeddings yet; zero
                // placeholders keep the OpenAI response shape.
                "usage": { "prompt_tokens": 0, "total_tokens": 0 },
            }))
            .into_response()
        }
        Ok(Err(e)) => engine_error_response(&e),
        Err(e) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("embedding task failed: {e}"),
            Some("engine_error".into()),
        ),
    }
}

#[derive(Debug, Deserialize)]
struct RerankRequest {
    query: String,
    documents: Vec<String>,
    #[serde(default)]
    model: Option<String>,
}

async fn rerank(
    State(state): State<AppState>,
    req: Result<Json<RerankRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match req {
        Ok(json) => json,
        Err(rejection) => return rejection_response(rejection),
    };
    if let Some(model) = &req.model {
        if model != &state.model_id {
            return error_response(
                StatusCode::NOT_FOUND,
                &format!(
                    "model {model:?} not found (this server serves {:?})",
                    state.model_id
                ),
                Some("model_not_found".into()),
            );
        }
    }
    let engine = Arc::clone(&state.engine);
    let query = req.query.clone();
    let docs = req.documents.clone();
    match tokio::task::spawn_blocking(move || engine.rerank(&query, &docs)).await {
        Ok(Ok(scores)) => {
            let results: Vec<serde_json::Value> = scores
                .into_iter()
                .enumerate()
                .map(|(index, score)| {
                    serde_json::json!({ "index": index, "relevance_score": score })
                })
                .collect();
            Json(serde_json::json!({
                "model": state.model_id,
                "results": results,
            }))
            .into_response()
        }
        Ok(Err(e)) => engine_error_response(&e),
        Err(e) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("rerank task failed: {e}"),
            Some("engine_error".into()),
        ),
    }
}
