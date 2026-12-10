//! `inf-server` — OpenAI-compatible local API.
//!
//! Phase 5 lands `POST /v1/chat/completions` (SSE), `POST /v1/embeddings`,
//! `POST /v1/rerank`, `GET /v1/models`, `GET /health`, request cancellation and
//! concurrency limits (see `docs/ARCHITECTURE.md`). The desktop app runs the
//! engine in-process and does not depend on this crate; the server exists for
//! headless use, automation and client compatibility.
//!
//! [`bridge`] is the Tauri contract spike (typed commands/events, no tauri
//! dependency); the real shell is P7 (docs/adr/0005-app-shell.md).

pub mod bridge;
pub mod engine;
pub mod server;

/// Crate version, derived from `Cargo.toml`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
