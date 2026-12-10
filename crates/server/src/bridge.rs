//! Tauri bridge contract spike (Option A of the P5 scope).
//!
//! Typed in-process command/event contract for the desktop shell. This is a
//! **contract spike only**: no `tauri` dependency is taken here, and the real
//! Tauri 2 shell is P7 work (docs/adr/0005-app-shell.md — engine in-process
//! in the Tauri Rust core, typed commands plus streaming channels,
//! cancellation as a command that flips an engine-side flag).
//!
//! [`InMemoryBridge`] is the reference handler used by the tests: a `Generate`
//! walks its injected token list, checking the per-request cancel flag
//! between tokens; `Cancel` flips the registered flag for that request id.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

/// One chat turn on the bridge.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BridgeMessage {
    pub role: String,
    pub content: String,
}

/// Typed commands from the shell frontend/core to the engine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum BridgeCommand {
    /// Stream a completion for `request_id`.
    Generate {
        request_id: String,
        messages: Vec<BridgeMessage>,
        max_tokens: Option<usize>,
    },
    /// Cancel the in-flight generation for `request_id`.
    Cancel { request_id: String },
    /// Embed input texts for `request_id`.
    Embed {
        request_id: String,
        input: Vec<String>,
    },
}

/// Events back to the shell; `Generate` yields `Token`* then exactly one
/// terminal `Done` (or `Error`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum BridgeEvent {
    Token {
        request_id: String,
        text: String,
    },
    Done {
        request_id: String,
        finish_reason: String,
    },
    Error {
        request_id: String,
        message: String,
    },
}

/// Handler semantics: `cancel` is the caller's flag for this command; a
/// `Generate` handler must poll it between tokens and end with
/// `Done{finish_reason: "cancelled"}` (and no further tokens) once set.
pub trait BridgeHandler: Send + Sync {
    fn handle(
        &self,
        cmd: &BridgeCommand,
        cancel: &Arc<AtomicBool>,
    ) -> Result<Vec<BridgeEvent>, String>;
}

/// In-memory reference handler with an injected token script.
pub struct InMemoryBridge {
    tokens: Vec<String>,
    flags: Mutex<HashMap<String, Arc<AtomicBool>>>,
    /// Called after each emitted token with its index (test hook: cancel
    /// mid-generation deterministically).
    on_token: Option<Arc<dyn Fn(usize) + Send + Sync>>,
}

impl InMemoryBridge {
    pub fn new(tokens: Vec<String>) -> Self {
        Self {
            tokens,
            flags: Mutex::new(HashMap::new()),
            on_token: None,
        }
    }

    pub fn with_on_token(tokens: Vec<String>, on_token: Arc<dyn Fn(usize) + Send + Sync>) -> Self {
        Self {
            tokens,
            flags: Mutex::new(HashMap::new()),
            on_token: Some(on_token),
        }
    }
}

impl BridgeHandler for InMemoryBridge {
    fn handle(
        &self,
        cmd: &BridgeCommand,
        cancel: &Arc<AtomicBool>,
    ) -> Result<Vec<BridgeEvent>, String> {
        match cmd {
            BridgeCommand::Generate { request_id, .. } => {
                self.flags
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .insert(request_id.clone(), Arc::clone(cancel));
                let mut events = Vec::new();
                let mut finish_reason = "stop";
                for (i, token) in self.tokens.iter().enumerate() {
                    if cancel.load(Ordering::Relaxed) {
                        finish_reason = "cancelled";
                        break;
                    }
                    events.push(BridgeEvent::Token {
                        request_id: request_id.clone(),
                        text: token.clone(),
                    });
                    if let Some(hook) = &self.on_token {
                        hook(i);
                    }
                }
                if finish_reason == "stop" && cancel.load(Ordering::Relaxed) {
                    finish_reason = "cancelled";
                }
                // Generation complete: unregister so a late Cancel reports
                // "unknown request" instead of hitting a stale flag.
                self.flags
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .remove(request_id);
                events.push(BridgeEvent::Done {
                    request_id: request_id.clone(),
                    finish_reason: finish_reason.to_string(),
                });
                Ok(events)
            }
            BridgeCommand::Cancel { request_id } => {
                let registered = self
                    .flags
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .get(request_id)
                    .cloned();
                match registered {
                    Some(flag) => {
                        flag.store(true, Ordering::Relaxed);
                        cancel.store(true, Ordering::Relaxed);
                        Ok(Vec::new())
                    }
                    // Unknown (or already-finished) id: error, and do NOT
                    // flip the caller's flag — it may belong to a live
                    // unrelated generation.
                    None => Err(format!("cancel: unknown request_id {request_id:?}")),
                }
            }
            BridgeCommand::Embed { request_id, .. } => Err(format!(
                "embeddings are not part of the bridge spike yet (request {request_id})"
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn generate_cmd(id: &str) -> BridgeCommand {
        BridgeCommand::Generate {
            request_id: id.to_string(),
            messages: vec![BridgeMessage {
                role: "user".to_string(),
                content: "hi".to_string(),
            }],
            max_tokens: Some(8),
        }
    }

    #[test]
    fn generate_emits_tokens_then_done() {
        let bridge = InMemoryBridge::new(vec!["Hel".into(), "lo".into()]);
        let cancel = Arc::new(AtomicBool::new(false));
        let events = bridge.handle(&generate_cmd("r1"), &cancel).unwrap();
        assert_eq!(
            events,
            vec![
                BridgeEvent::Token {
                    request_id: "r1".into(),
                    text: "Hel".into()
                },
                BridgeEvent::Token {
                    request_id: "r1".into(),
                    text: "lo".into()
                },
                BridgeEvent::Done {
                    request_id: "r1".into(),
                    finish_reason: "stop".into()
                },
            ]
        );
    }

    #[test]
    fn cancel_flag_is_observed_between_tokens() {
        let cancel = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&cancel);
        let bridge = InMemoryBridge::with_on_token(
            vec!["a".into(), "b".into(), "c".into()],
            Arc::new(move |i| {
                if i == 0 {
                    flag.store(true, Ordering::Relaxed);
                }
            }),
        );
        let events = bridge.handle(&generate_cmd("r2"), &cancel).unwrap();
        assert_eq!(events.len(), 2);
        assert_eq!(
            events[1],
            BridgeEvent::Done {
                request_id: "r2".into(),
                finish_reason: "cancelled".into()
            }
        );
    }

    #[test]
    fn cancel_command_flips_the_registered_flag() {
        let cancel = Arc::new(AtomicBool::new(false));
        // The hook must reach the very bridge running this generation, which
        // only exists after construction — share it through a OnceLock.
        let cell: Arc<std::sync::OnceLock<Arc<InMemoryBridge>>> =
            Arc::new(std::sync::OnceLock::new());
        let cell2 = Arc::clone(&cell);
        let bridge = Arc::new(InMemoryBridge::with_on_token(
            vec!["a".into(), "b".into()],
            Arc::new(move |i| {
                if i == 0 {
                    let dummy = Arc::new(AtomicBool::new(false));
                    let _ = cell2.get().unwrap().handle(
                        &BridgeCommand::Cancel {
                            request_id: "r3".into(),
                        },
                        &dummy,
                    );
                }
            }),
        ));
        let _ = cell.set(Arc::clone(&bridge));
        let events = bridge.handle(&generate_cmd("r3"), &cancel).unwrap();
        assert!(cancel.load(Ordering::Relaxed));
        assert_eq!(
            events.last(),
            Some(&BridgeEvent::Done {
                request_id: "r3".into(),
                finish_reason: "cancelled".into()
            })
        );
    }

    #[test]
    fn cancel_unknown_request_errors_without_flipping_flag() {
        let bridge = InMemoryBridge::new(vec!["a".into()]);
        let cancel = Arc::new(AtomicBool::new(false));
        let result = bridge.handle(
            &BridgeCommand::Cancel {
                request_id: "nope".into(),
            },
            &cancel,
        );
        assert!(result.is_err());
        assert!(!cancel.load(Ordering::Relaxed));
    }

    #[test]
    fn registry_entry_is_removed_on_completion() {
        let bridge = InMemoryBridge::new(vec!["a".into()]);
        let cancel = Arc::new(AtomicBool::new(false));
        let events = bridge.handle(&generate_cmd("r4"), &cancel).unwrap();
        assert!(matches!(events.last(), Some(BridgeEvent::Done { .. })));
        // Same id after completion is now unknown: Err, flag untouched.
        let late = Arc::new(AtomicBool::new(false));
        let result = bridge.handle(
            &BridgeCommand::Cancel {
                request_id: "r4".into(),
            },
            &late,
        );
        assert!(result.is_err());
        assert!(!late.load(Ordering::Relaxed));
    }
}
