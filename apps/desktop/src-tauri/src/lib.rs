//! Inf-Pipeline desktop shell (P7, ADR 0005): Tauri 2 host with the engine
//! in-process. Commands wrap `inf-server`'s Engine trait and `inf-rag`
//! directly; token streaming goes over a Tauri `Channel<BridgeEvent>` and
//! cancellation flips the per-request flag the engine polls between tokens.

mod persistence;
mod state;

use std::sync::Arc;

use inf_server::bridge::{AnswerDto, BridgeEvent, DocumentDto, InspectorHitDto, ModelDto};
use inf_server::engine::{ChatMsg, Engine, GenEvent, GenRequest};
use serde::Deserialize;
use tauri::ipc::Channel;
use tauri::State;

use persistence::ConversationSummary;
use state::{AppState, ChunkPreviewDto, IngestOutcomeDto, Paths};

#[derive(Debug, Deserialize, Clone)]
pub struct ChatMessageDto {
    pub role: String,
    pub content: String,
}

fn run_chat(
    state: AppState,
    request_id: String,
    messages: Vec<ChatMessageDto>,
    max_tokens: Option<usize>,
    on_event: Channel<BridgeEvent>,
) -> Result<(), String> {
    // Register BEFORE loading the model (panel R1 #1): Stop pressed during
    // the (seconds-long) first load must flip a flag the engine then sees
    // before its first decode step.
    let flag = state.register_cancel(&request_id);
    let engine = match state.ensure_chat() {
        Ok(engine) => engine,
        Err(e) => {
            state.unregister_cancel(&request_id);
            return Err(e);
        }
    };
    let (tx, mut rx) = tokio::sync::mpsc::channel::<GenEvent>(64);
    let req = GenRequest {
        messages: messages
            .into_iter()
            .map(|m| ChatMsg {
                role: m.role,
                content: m.content,
            })
            .collect(),
        max_tokens: max_tokens.unwrap_or(512),
        temperature: None,
        top_p: None,
        seed: Some(42),
    };
    let gen_flag = Arc::clone(&flag);
    let handle = std::thread::spawn(move || engine.generate(req, gen_flag, tx));
    let mut outcome: Result<(), String> = Ok(());
    while let Some(event) = rx.blocking_recv() {
        let bridge_event = match event {
            GenEvent::Token(text) => BridgeEvent::Token {
                request_id: request_id.clone(),
                text,
            },
            GenEvent::Done { finish_reason, .. } => BridgeEvent::Done {
                request_id: request_id.clone(),
                finish_reason: finish_reason.to_string(),
            },
        };
        if let Err(e) = on_event.send(bridge_event) {
            outcome = Err(format!("stream closed: {e}"));
            flag.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
    match handle.join() {
        Ok(Ok(())) => {}
        // Intentional (panel R1 #10): generation failure is delivered as a
        // BridgeEvent::Error on the stream (the bridge contract, bridge.rs
        // "Token* then exactly one terminal Done (or Error)"); the command
        // itself resolves Ok so the frontend's event handler owns the error
        // UI exactly once.
        Ok(Err(e)) => {
            let _ = on_event.send(BridgeEvent::Error {
                request_id: request_id.clone(),
                message: e.to_string(),
            });
        }
        Err(_) => {
            let _ = on_event.send(BridgeEvent::Error {
                request_id: request_id.clone(),
                message: "generation thread panicked".into(),
            });
        }
    }
    state.unregister_cancel(&request_id);
    outcome
}

#[tauri::command]
async fn chat_generate(
    state: State<'_, AppState>,
    request_id: String,
    messages: Vec<ChatMessageDto>,
    max_tokens: Option<usize>,
    on_event: Channel<BridgeEvent>,
) -> Result<(), String> {
    let st = (*state).clone();
    tauri::async_runtime::spawn_blocking(move || {
        run_chat(st, request_id, messages, max_tokens, on_event)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
fn chat_cancel(state: State<'_, AppState>, request_id: String) -> Result<(), String> {
    state.cancel(&request_id)
}

#[tauri::command]
async fn ask_question(
    state: State<'_, AppState>,
    query: String,
    limit: Option<usize>,
    rerank: Option<bool>,
) -> Result<AnswerDto, String> {
    let st = (*state).clone();
    tauri::async_runtime::spawn_blocking(move || {
        st.ask(&query, limit.unwrap_or(8), rerank.unwrap_or(false))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn inspect_search(
    state: State<'_, AppState>,
    query: String,
    limit: Option<usize>,
    rerank: Option<bool>,
) -> Result<Vec<InspectorHitDto>, String> {
    let st = (*state).clone();
    tauri::async_runtime::spawn_blocking(move || {
        st.retrieve_raw(&query, limit.unwrap_or(10), rerank.unwrap_or(false))
            .map(|(_, dtos)| dtos)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn list_documents(state: State<'_, AppState>) -> Result<Vec<DocumentDto>, String> {
    let st = (*state).clone();
    tauri::async_runtime::spawn_blocking(move || st.list_documents())
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn ingest_document(
    state: State<'_, AppState>,
    path: String,
    on_progress: Channel<BridgeEvent>,
) -> Result<IngestOutcomeDto, String> {
    let st = (*state).clone();
    tauri::async_runtime::spawn_blocking(move || {
        st.ingest(&path, &|stage, message, percent| {
            let _ = on_progress.send(BridgeEvent::Progress {
                request_id: "ingest".into(),
                stage: stage.to_string(),
                message: message.to_string(),
                percent,
            });
        })
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn delete_document(state: State<'_, AppState>, document_id: i64) -> Result<(), String> {
    let st = (*state).clone();
    tauri::async_runtime::spawn_blocking(move || st.delete_document(document_id))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn set_document_enabled(
    state: State<'_, AppState>,
    document_id: i64,
    enabled: bool,
) -> Result<(), String> {
    let st = (*state).clone();
    tauri::async_runtime::spawn_blocking(move || st.set_document_enabled(document_id, enabled))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn document_chunks(
    state: State<'_, AppState>,
    document_id: i64,
) -> Result<Vec<ChunkPreviewDto>, String> {
    let st = (*state).clone();
    tauri::async_runtime::spawn_blocking(move || st.document_chunks(document_id))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn list_model_files(state: State<'_, AppState>) -> Result<Vec<ModelDto>, String> {
    let st = (*state).clone();
    tauri::async_runtime::spawn_blocking(move || st.list_models(false))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn verify_models(state: State<'_, AppState>) -> Result<Vec<ModelDto>, String> {
    let st = (*state).clone();
    tauri::async_runtime::spawn_blocking(move || st.list_models(true))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
fn list_conversations(state: State<'_, AppState>) -> Result<Vec<ConversationSummary>, String> {
    state.with_appdb(|db| db.list_conversations())
}

#[tauri::command]
fn create_conversation(state: State<'_, AppState>, title: String) -> Result<String, String> {
    state.with_appdb(|db| db.create_conversation(&title))
}

#[tauri::command]
fn load_conversation(
    state: State<'_, AppState>,
    conversation_id: String,
) -> Result<Vec<persistence::MessageRow>, String> {
    state.with_appdb(|db| db.load_messages(&conversation_id))
}

#[tauri::command]
fn append_message(
    state: State<'_, AppState>,
    conversation_id: String,
    role: String,
    content: String,
    citations_json: Option<String>,
    abstained: Option<bool>,
) -> Result<i64, String> {
    state.with_appdb(|db| {
        db.append_message(
            &conversation_id,
            &role,
            &content,
            citations_json.as_deref().unwrap_or("[]"),
            abstained.unwrap_or(false),
        )
    })
}

#[tauri::command]
fn get_settings(state: State<'_, AppState>) -> Result<Vec<(String, String)>, String> {
    state.with_appdb(|db| db.all_settings())
}

#[tauri::command]
fn set_setting(state: State<'_, AppState>, key: String, value: String) -> Result<(), String> {
    state.with_appdb(|db| db.set_setting(&key, &value))
}

#[tauri::command]
fn delete_all_data(state: State<'_, AppState>) -> Result<(), String> {
    state.with_appdb(|db| db.delete_all())
}

pub fn run() {
    let paths = Paths::resolve();
    let state = AppState::new(paths).expect("failed to open desktop app database");
    tauri::Builder::default()
        // ADR 0005: no remote content in the webview. The main window is
        // built here (not in tauri.conf.json) because the navigation guard
        // is a WebviewWindowBuilder option: top-level navigation is allowed
        // only to the app itself (tauri:// in release, the loopback dev
        // server in development), so links in ingested/model Markdown
        // cannot leave the shell.
        .setup(|app| {
            tauri::WebviewWindowBuilder::new(
                app,
                "main",
                tauri::WebviewUrl::App("index.html".into()),
            )
            .title("Inf-Pipeline")
            .inner_size(1280.0, 800.0)
            .min_inner_size(960.0, 600.0)
            .on_navigation(|url| {
                url.scheme() == "tauri"
                    || (url.scheme() == "http"
                        && matches!(url.host_str(), Some("localhost" | "127.0.0.1")))
            })
            .build()?;
            Ok(())
        })
        .plugin(tauri_plugin_dialog::init())
        .manage(state)
        .invoke_handler(tauri::generate_handler![
            chat_generate,
            chat_cancel,
            ask_question,
            inspect_search,
            list_documents,
            ingest_document,
            delete_document,
            set_document_enabled,
            document_chunks,
            list_model_files,
            verify_models,
            list_conversations,
            create_conversation,
            load_conversation,
            append_message,
            get_settings,
            set_setting,
            delete_all_data
        ])
        .run(tauri::generate_context!())
        .expect("error while running Inf-Pipeline desktop shell");
}
