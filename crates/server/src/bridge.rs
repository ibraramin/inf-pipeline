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

use std::collections::BTreeMap;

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
    Cancel {
        request_id: String,
    },
    /// Embed input texts for `request_id`.
    Embed {
        request_id: String,
        input: Vec<String>,
    },
    /// Citation-grounded RAG answer over the document store (P7).
    Ask {
        request_id: String,
        query: String,
        limit: usize,
    },
    /// Retrieval-inspector search: fused hits with per-source ranks/scores.
    Search {
        request_id: String,
        query: String,
        limit: usize,
    },
    /// List ingested documents for the documents manager.
    ListDocuments {
        request_id: String,
    },
    /// Ingest one MD/TXT/HTML file (PDF/DOCX deferred, ADR 0019).
    Ingest {
        request_id: String,
        path: String,
    },
    /// Delete a document and its chunks.
    DeleteDocument {
        request_id: String,
        document_id: i64,
    },
    /// Enable/disable a document for retrieval.
    SetDocumentEnabled {
        request_id: String,
        document_id: i64,
        enabled: bool,
    },
    /// List locally available bundled models.
    ListModels {
        request_id: String,
    },
    // P8 customization commands (config/personas/themes/recipes/models).
    GetConfig,
    SetConfigKey {
        key: String,
        value: String,
    },
    ResetConfig {
        section: Option<String>,
    },
    ExportConfig,
    ImportConfig {
        text: String,
        merge: bool,
    },
    ImportModel {
        path: String,
    },
    ListPersonas,
    SavePersona {
        persona: PersonaDto,
    },
    ListThemePacks,
    ListRecipes,
    ApplyRecipe {
        recipe_json: String,
    },
    ExportRecipe {
        name: String,
    },
    GetConversationOverride {
        conversation_id: String,
    },
    SetConversationOverride {
        conversation_id: String,
        override_json: Option<String>,
    },
}

/// One document row for the desktop documents manager (P7).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DocumentDto {
    pub id: i64,
    pub title: String,
    pub source_path: String,
    pub format: String,
    pub sha256: String,
    pub enabled: bool,
    pub chunk_count: i64,
}

/// One retrieval-inspector hit with per-source ranks/scores (P7).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InspectorHitDto {
    pub chunk_id: i64,
    pub document_id: i64,
    pub breadcrumb: String,
    pub heading_path: String,
    pub text: String,
    pub rrf_score: f64,
    pub fts_rank: Option<usize>,
    pub vector_rank: Option<usize>,
    pub vector_score: Option<f32>,
    pub rerank_score: Option<f32>,
}

/// One mechanically validated citation (P7 source drawer).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CitationDto {
    pub chunk_id: i64,
    pub document_id: i64,
    pub quote: String,
    pub breadcrumb: String,
    /// Full chunk text the quote was validated against (source drawer).
    pub text: String,
}

/// Citation-grounded answer result (P7). `outcome` is `"answered"` or
/// `"abstained"`; when abstained, `abstain_reason` carries the machine
/// reason (`no_sources`, `low_relevance`, `no_valid_citations`,
/// `model_abstained`) and `text` is empty.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnswerDto {
    pub outcome: String,
    pub text: String,
    pub citations: Vec<CitationDto>,
    pub dropped_sentences: usize,
    pub abstain_reason: Option<String>,
}

/// One bundled-model row for the model manager / first-run wizard (P7).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelDto {
    pub id: String,
    pub file_name: String,
    pub present: bool,
    pub size_bytes: Option<u64>,
    /// `Some(true/false)` only after a SHA-256 check against the pin.
    pub verified: Option<bool>,
    /// `true` for user-imported GGUFs (user-models registry), `false` for
    /// bundled manifest models. Defaults `false` for older payloads.
    #[serde(default)]
    pub imported: bool,
}

/// Effective desktop configuration snapshot (P8): the redacted config JSON
/// (`export_json_redacted()["config"]`), its file path/portability, any
/// load diagnostics, and the in-memory generation counter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConfigDto {
    pub config: serde_json::Value,
    pub path: String,
    pub portable: bool,
    pub diagnostics: Option<String>,
    pub generation: u64,
}

/// One persona row (mirrors `inf-config::Persona`; kept engine-free here).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PersonaDto {
    pub id: String,
    pub name: String,
    pub system_prompt: String,
}

/// One theme-pack row (mirrors `inf-config::ThemePack`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThemePackDto {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub tokens: BTreeMap<String, String>,
    #[serde(default)]
    pub css: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersonaListDto {
    pub personas: Vec<PersonaDto>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThemePackListDto {
    pub packs: Vec<ThemePackDto>,
    pub warnings: Vec<String>,
}

/// Recipes are returned as raw JSON values (validated by the desktop core
/// against `inf-config::Recipe` before listing).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecipeListDto {
    pub recipes: Vec<serde_json::Value>,
    pub warnings: Vec<String>,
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
    /// Non-terminal progress for long operations (ingest parse/chunk/embed).
    Progress {
        request_id: String,
        stage: String,
        message: String,
        percent: Option<u8>,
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
            // P7 document/RAG/model operations are real-handler territory:
            // the in-memory reference bridge only scripts Generate/Cancel.
            BridgeCommand::Ask { request_id, .. }
            | BridgeCommand::Search { request_id, .. }
            | BridgeCommand::ListDocuments { request_id }
            | BridgeCommand::Ingest { request_id, .. }
            | BridgeCommand::DeleteDocument { request_id, .. }
            | BridgeCommand::SetDocumentEnabled { request_id, .. }
            | BridgeCommand::ListModels { request_id } => Err(format!(
                "desktop store operations are not part of the in-memory bridge (request {request_id})"
            )),
            // P8 customization commands are real-desktop-handler territory.
            BridgeCommand::GetConfig
            | BridgeCommand::SetConfigKey { .. }
            | BridgeCommand::ResetConfig { .. }
            | BridgeCommand::ExportConfig
            | BridgeCommand::ImportConfig { .. }
            | BridgeCommand::ImportModel { .. }
            | BridgeCommand::ListPersonas
            | BridgeCommand::SavePersona { .. }
            | BridgeCommand::ListThemePacks
            | BridgeCommand::ListRecipes
            | BridgeCommand::ApplyRecipe { .. }
            | BridgeCommand::ExportRecipe { .. }
            | BridgeCommand::GetConversationOverride { .. }
            | BridgeCommand::SetConversationOverride { .. } => Err(
                "config/persona/theme/recipe operations are not part of the in-memory bridge"
                    .to_string(),
            ),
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

    #[test]
    fn p7_desktop_commands_error_in_in_memory_bridge() {
        let bridge = InMemoryBridge::new(vec!["a".into()]);
        let cancel = Arc::new(AtomicBool::new(false));
        for cmd in [
            BridgeCommand::Ask {
                request_id: "q1".into(),
                query: "x".into(),
                limit: 4,
            },
            BridgeCommand::Search {
                request_id: "q2".into(),
                query: "x".into(),
                limit: 4,
            },
            BridgeCommand::ListDocuments {
                request_id: "q3".into(),
            },
            BridgeCommand::ListModels {
                request_id: "q4".into(),
            },
        ] {
            assert!(bridge.handle(&cmd, &cancel).is_err(), "{cmd:?}");
        }
    }

    #[test]
    fn p7_dto_serde_roundtrip() {
        let ans = AnswerDto {
            outcome: "answered".into(),
            text: "Rust is a systems language [3].".into(),
            citations: vec![CitationDto {
                chunk_id: 3,
                document_id: 1,
                quote: "Rust is a systems language.".into(),
                breadcrumb: "Guide".into(),
                text: "Rust is a systems language.".into(),
            }],
            dropped_sentences: 1,
            abstain_reason: None,
        };
        let json = serde_json::to_string(&ans).unwrap();
        assert_eq!(serde_json::from_str::<AnswerDto>(&json).unwrap(), ans);
        let cmd = BridgeCommand::Ask {
            request_id: "r".into(),
            query: "what is rust".into(),
            limit: 8,
        };
        let json = serde_json::to_string(&cmd).unwrap();
        assert_eq!(serde_json::from_str::<BridgeCommand>(&json).unwrap(), cmd);
    }
}
