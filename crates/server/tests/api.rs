//! Fast fake-engine API tests (tower oneshot; no real model, no network
//! except the loopback cancellation probe).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use inf_server::engine::{Engine, EngineError, GenEvent, GenRequest};
use inf_server::server::{router, AppState};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::mpsc::Sender;
use tower::ServiceExt;

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Normal,
    /// Emit the first token, then wait for `release` (concurrency probe).
    BlockUntilRelease,
    /// Keep emitting until the cancel flag flips (disconnect probe).
    EmitUntilCancelled,
}

struct FakeEngine {
    tokens: Vec<String>,
    embed_supported: bool,
    mode: Mode,
    started: Arc<AtomicBool>,
    observed_cancel: Arc<AtomicBool>,
    release: Arc<AtomicBool>,
    /// When true, generate fails immediately with BadRequest.
    bad_request: bool,
}

impl FakeEngine {
    fn new(tokens: &[&str]) -> Self {
        Self {
            tokens: tokens.iter().map(|s| s.to_string()).collect(),
            embed_supported: true,
            mode: Mode::Normal,
            started: Arc::new(AtomicBool::new(false)),
            observed_cancel: Arc::new(AtomicBool::new(false)),
            release: Arc::new(AtomicBool::new(false)),
            bad_request: false,
        }
    }

    fn with_mode(tokens: &[&str], mode: Mode) -> Self {
        let mut fake = Self::new(tokens);
        fake.mode = mode;
        fake
    }
}

impl Engine for FakeEngine {
    fn info(&self) -> &str {
        "fake-model"
    }

    fn generate(
        &self,
        _req: GenRequest,
        cancel: Arc<AtomicBool>,
        tx: Sender<GenEvent>,
    ) -> Result<(), EngineError> {
        self.started.store(true, Ordering::Relaxed);
        if self.bad_request {
            return Err(EngineError::BadRequest(
                "prompt is 99999 tokens, context limit is 4096".into(),
            ));
        }
        let send_done = |tx: &Sender<GenEvent>, reason: &'static str, completion: usize| {
            let _ = tx.blocking_send(GenEvent::Done {
                finish_reason: reason,
                prompt_tokens: 3,
                completion_tokens: completion,
            });
        };
        let cancelled = |tx: &Sender<GenEvent>, completion: usize| {
            self.observed_cancel.store(true, Ordering::Relaxed);
            send_done(tx, "cancelled", completion);
        };

        match self.mode {
            Mode::Normal => {
                for (i, token) in self.tokens.iter().enumerate() {
                    if cancel.load(Ordering::Relaxed) {
                        cancelled(&tx, i);
                        return Ok(());
                    }
                    if tx.blocking_send(GenEvent::Token(token.clone())).is_err() {
                        cancelled(&tx, i);
                        return Ok(());
                    }
                }
                send_done(&tx, "stop", self.tokens.len());
                Ok(())
            }
            Mode::BlockUntilRelease => {
                if let Some(first) = self.tokens.first() {
                    if tx.blocking_send(GenEvent::Token(first.clone())).is_err() {
                        cancelled(&tx, 0);
                        return Ok(());
                    }
                }
                while !self.release.load(Ordering::Relaxed) && !cancel.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(5));
                }
                if cancel.load(Ordering::Relaxed) {
                    cancelled(&tx, 1);
                    return Ok(());
                }
                for (i, token) in self.tokens.iter().skip(1).enumerate() {
                    if cancel.load(Ordering::Relaxed) {
                        cancelled(&tx, i + 1);
                        return Ok(());
                    }
                    let _ = tx.blocking_send(GenEvent::Token(token.clone()));
                }
                send_done(&tx, "stop", self.tokens.len());
                Ok(())
            }
            Mode::EmitUntilCancelled => {
                for i in 0..10_000usize {
                    if cancel.load(Ordering::Relaxed) {
                        cancelled(&tx, i);
                        return Ok(());
                    }
                    if tx.blocking_send(GenEvent::Token("x".into())).is_err() {
                        cancelled(&tx, i);
                        return Ok(());
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                send_done(&tx, "stop", 10_000);
                Ok(())
            }
        }
    }

    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EngineError> {
        if !self.embed_supported {
            return Err(EngineError::NotSupported(
                "embedding head unavailable for hybrid runtime".into(),
            ));
        }
        Ok(texts.iter().map(|_| vec![0.1, 0.2, 0.3, 0.4]).collect())
    }

    fn rerank(&self, _query: &str, docs: &[String]) -> Result<Vec<f32>, EngineError> {
        if !self.embed_supported {
            return Err(EngineError::NotSupported(
                "rerank head unavailable for hybrid runtime".into(),
            ));
        }
        Ok(docs.iter().map(|_| 0.42).collect())
    }
}

fn make_router(fake: Arc<FakeEngine>, token: Option<&str>) -> Router {
    let state = AppState::new(
        fake as Arc<dyn Engine>,
        "fake-model".to_string(),
        token.map(|t| t.to_string()),
    );
    router(state)
}

async fn send(
    app: Router,
    method: &str,
    uri: &str,
    token: Option<&str>,
    body: Option<Value>,
) -> (StatusCode, String) {
    let (status, _, text) = send_raw_full(
        app,
        method,
        uri,
        token.map(|t| format!("Bearer {t}")),
        body.map(|v| ("application/json", v.to_string())),
    )
    .await;
    (status, text)
}

/// Raw request helper: explicit Authorization header value and raw body, so
/// tests can exercise scheme casing and malformed JSON.
#[allow(clippy::too_many_arguments)]
async fn send_raw_full(
    app: Router,
    method: &str,
    uri: &str,
    authorization: Option<String>,
    body: Option<(&str, String)>,
) -> (StatusCode, Option<String>, String) {
    let mut builder = Request::builder().method(method).uri(uri);
    if let Some(auth) = authorization {
        builder = builder.header("Authorization", auth);
    }
    let body = match body {
        Some((content_type, text)) => {
            builder = builder.header("content-type", content_type);
            Body::from(text)
        }
        None => Body::empty(),
    };
    let resp = app
        .oneshot(builder.body(body).unwrap())
        .await
        .expect("router responds");
    let status = resp.status();
    let content_type = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .expect("body readable");
    (
        status,
        content_type,
        String::from_utf8_lossy(&bytes).into_owned(),
    )
}

fn chat_body() -> Value {
    json!({"model": "fake-model", "messages": [{"role": "user", "content": "hi"}]})
}

#[tokio::test]
async fn health_is_public_and_reports_model() {
    let app = make_router(Arc::new(FakeEngine::new(&["a"])), Some("secret"));
    let (status, text) = send(app, "GET", "/health", None, None).await;
    assert_eq!(status, StatusCode::OK);
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["status"], "ok");
    assert_eq!(v["model"], "fake-model");
}

#[tokio::test]
async fn models_lists_the_model() {
    let app = make_router(Arc::new(FakeEngine::new(&["a"])), None);
    let (status, text) = send(app, "GET", "/v1/models", None, None).await;
    assert_eq!(status, StatusCode::OK);
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["data"][0]["id"], "fake-model");
}

#[tokio::test]
async fn chat_non_stream_concatenates_content() {
    let app = make_router(Arc::new(FakeEngine::new(&["Hel", "lo"])), None);
    let (status, text) = send(
        app.clone(),
        "POST",
        "/v1/chat/completions",
        None,
        Some(chat_body()),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["choices"][0]["message"]["content"], "Hello");
    assert_eq!(v["choices"][0]["message"]["role"], "assistant");
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    assert_eq!(v["usage"]["prompt_tokens"], 3);
    assert_eq!(v["usage"]["completion_tokens"], 2);
    assert_eq!(v["usage"]["total_tokens"], 5);
}

#[tokio::test]
async fn chat_stream_deltas_concatenate_and_done() {
    let app = make_router(Arc::new(FakeEngine::new(&["Hel", "lo"])), None);
    let mut body = chat_body();
    body["stream"] = json!(true);
    let (status, text) = send(
        app.clone(),
        "POST",
        "/v1/chat/completions",
        None,
        Some(body),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert!(text.trim_end().ends_with("data: [DONE]"), "{text}");
    let mut content = String::new();
    let mut finish = None;
    for line in text.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            continue;
        }
        let v: Value = serde_json::from_str(data).unwrap();
        if let Some(c) = v["choices"][0]["delta"]["content"].as_str() {
            content.push_str(c);
        }
        if let Some(f) = v["choices"][0]["finish_reason"].as_str() {
            finish = Some(f.to_string());
        }
    }
    assert_eq!(content, "Hello");
    assert_eq!(finish.as_deref(), Some("stop"));
}

#[tokio::test]
async fn unknown_model_is_404() {
    let app = make_router(Arc::new(FakeEngine::new(&["a"])), None);
    let body = json!({"model": "nope", "messages": [{"role": "user", "content": "hi"}]});
    let (status, text) = send(app, "POST", "/v1/chat/completions", None, Some(body)).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    assert!(v["error"]["message"].as_str().is_some());
}

#[tokio::test]
async fn empty_messages_is_400() {
    let app = make_router(Arc::new(FakeEngine::new(&["a"])), None);
    let body = json!({"messages": []});
    let (status, _) = send(app, "POST", "/v1/chat/completions", None, Some(body)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn zero_max_tokens_is_400() {
    let app = make_router(Arc::new(FakeEngine::new(&["a"])), None);
    let mut body = chat_body();
    body["max_tokens"] = json!(0);
    let (status, _) = send(app, "POST", "/v1/chat/completions", None, Some(body)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn auth_required_when_token_set() {
    let app = make_router(Arc::new(FakeEngine::new(&["a"])), Some("secret"));
    // No token -> 401.
    let (status, text) = send(
        app.clone(),
        "POST",
        "/v1/chat/completions",
        None,
        Some(chat_body()),
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["error"]["type"], "invalid_request_error");
    // Wrong token -> 401.
    let (status, _) = send(
        app.clone(),
        "POST",
        "/v1/chat/completions",
        Some("wrong"),
        Some(chat_body()),
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    // Right token -> 200.
    let (status, text) = send(
        app,
        "POST",
        "/v1/chat/completions",
        Some("secret"),
        Some(chat_body()),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{text}");
}

#[tokio::test]
async fn embeddings_accept_string_and_array() {
    let app = make_router(Arc::new(FakeEngine::new(&["a"])), None);
    let (status, text) = send(
        app.clone(),
        "POST",
        "/v1/embeddings",
        None,
        Some(json!({"input": "hello"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["data"].as_array().unwrap().len(), 1);
    assert_eq!(v["data"][0]["embedding"].as_array().unwrap().len(), 4);
    assert_eq!(v["usage"]["prompt_tokens"], 0);
    assert_eq!(v["usage"]["total_tokens"], 0);

    let (status, text) = send(
        app,
        "POST",
        "/v1/embeddings",
        None,
        Some(json!({"input": ["one", "two"]})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["data"].as_array().unwrap().len(), 2);
    assert_eq!(v["data"][1]["index"], 1);
}

#[tokio::test]
async fn rerank_returns_scores() {
    let app = make_router(Arc::new(FakeEngine::new(&["a"])), None);
    let body = json!({"query": "q", "documents": ["d1", "d2"]});
    let (status, text) = send(app, "POST", "/v1/rerank", None, Some(body)).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["model"], "fake-model");
    assert_eq!(v["results"][0]["index"], 0);
    assert_eq!(v["results"][1]["index"], 1);
    assert!((v["results"][0]["relevance_score"].as_f64().unwrap() - 0.42).abs() < 1e-4);
}

#[tokio::test]
async fn embed_unsupported_is_501() {
    let mut fake = FakeEngine::new(&["a"]);
    fake.embed_supported = false;
    let app = make_router(Arc::new(fake), None);
    let (status, text) = send(
        app,
        "POST",
        "/v1/embeddings",
        None,
        Some(json!({"input": "hello"})),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["error"]["code"], "not_supported");
}

#[tokio::test]
async fn second_chat_is_429_while_first_is_blocked() {
    let fake = Arc::new(FakeEngine::with_mode(&["a", "b"], Mode::BlockUntilRelease));
    let app = make_router(Arc::clone(&fake), None);
    let app1 = app.clone();
    let first = tokio::spawn(async move {
        send(
            app1,
            "POST",
            "/v1/chat/completions",
            None,
            Some(chat_body()),
        )
        .await
    });
    // Wait until the blocking generation has actually started.
    let deadline = Instant::now() + Duration::from_secs(2);
    while !fake.started.load(Ordering::Relaxed) {
        assert!(Instant::now() < deadline, "first generation never started");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let (status, text) = send(
        app.clone(),
        "POST",
        "/v1/chat/completions",
        None,
        Some(chat_body()),
    )
    .await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{text}");

    fake.release.store(true, Ordering::Relaxed);
    let (status, text) = tokio::time::timeout(Duration::from_secs(5), first)
        .await
        .expect("first completes")
        .expect("first task ok");
    assert_eq!(status, StatusCode::OK, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["choices"][0]["message"]["content"], "ab");
}

#[tokio::test]
async fn client_disconnect_observes_cancellation() {
    let fake = Arc::new(FakeEngine::with_mode(&["x"], Mode::EmitUntilCancelled));
    let app = make_router(Arc::clone(&fake), None);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback");
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let body = json!({
        "model": "fake-model",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": true,
        "max_tokens": 512,
    })
    .to_string();
    let mut stream = tokio::net::TcpStream::connect(addr).await.expect("connect");
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    stream.write_all(request.as_bytes()).await.expect("write");

    // Read until the first SSE chunk arrives, then drop the socket.
    let mut buf = vec![0u8; 4096];
    let mut received = String::new();
    let read_deadline = Instant::now() + Duration::from_secs(5);
    while !received.contains("data:") {
        assert!(
            Instant::now() < read_deadline,
            "no SSE chunk; got {received:?}"
        );
        let n = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut buf))
            .await
            .expect("read timeout")
            .expect("read");
        assert!(n > 0, "socket closed before first chunk");
        received.push_str(&String::from_utf8_lossy(&buf[..n]));
    }
    drop(stream);

    let deadline = Instant::now() + Duration::from_secs(2);
    while !fake.observed_cancel.load(Ordering::Relaxed) {
        assert!(
            Instant::now() < deadline,
            "engine never observed the cancel flag after disconnect"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    server.abort();
}

#[tokio::test]
async fn auth_accepts_lowercase_bearer_scheme() {
    let app = make_router(Arc::new(FakeEngine::new(&["a"])), Some("secret"));
    let (status, _, text) = send_raw_full(
        app.clone(),
        "POST",
        "/v1/chat/completions",
        Some("bearer secret".into()),
        Some(("application/json", chat_body().to_string())),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{text}");
    let (status, _, _) = send_raw_full(
        app,
        "POST",
        "/v1/chat/completions",
        Some("BEARER wrong".into()),
        Some(("application/json", chat_body().to_string())),
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn json_wrong_type_body_is_422_envelope() {
    let app = make_router(Arc::new(FakeEngine::new(&["a"])), None);
    let (status, content_type, text) = send_raw_full(
        app,
        "POST",
        "/v1/chat/completions",
        None,
        Some(("application/json", "{\"messages\":5}".into())),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{text}");
    assert!(
        content_type
            .as_deref()
            .is_some_and(|c| c.contains("application/json")),
        "content-type={content_type:?}"
    );
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["error"]["type"], "invalid_request_error");
    assert!(v["error"]["message"].as_str().is_some());
}

#[tokio::test]
async fn json_syntax_error_is_400_envelope() {
    let app = make_router(Arc::new(FakeEngine::new(&["a"])), None);
    let (status, content_type, text) = send_raw_full(
        app,
        "POST",
        "/v1/chat/completions",
        None,
        Some(("application/json", "{not json".into())),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{text}");
    assert!(
        content_type
            .as_deref()
            .is_some_and(|c| c.contains("application/json")),
        "content-type={content_type:?}"
    );
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["error"]["type"], "invalid_request_error");
    assert!(v["error"]["message"].as_str().is_some());
}

#[tokio::test]
async fn prompt_too_long_is_400_with_engine_message() {
    let mut fake = FakeEngine::new(&["a"]);
    fake.bad_request = true;
    let app = make_router(Arc::new(fake), None);
    let (status, text) = send(
        app.clone(),
        "POST",
        "/v1/chat/completions",
        None,
        Some(chat_body()),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["error"]["code"], "bad_request");
    assert!(
        v["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("context limit")),
        "{text}"
    );
}

#[tokio::test]
async fn rerank_unsupported_is_501() {
    let mut fake = FakeEngine::new(&["a"]);
    fake.embed_supported = false;
    let app = make_router(Arc::new(fake), None);
    let body = json!({"query": "q", "documents": ["d1"]});
    let (status, text) = send(app, "POST", "/v1/rerank", None, Some(body)).await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["error"]["code"], "not_supported");
}
