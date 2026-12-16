//! Inf-Pipeline desktop shell (P7, ADR 0005): Tauri 2 host with the engine
//! in-process. Commands wrap `inf-server`'s Engine trait and `inf-rag`
//! directly; token streaming goes over a Tauri `Channel<BridgeEvent>` and
//! cancellation flips the per-request flag the engine polls between tokens.

mod persistence;
mod state;

use std::sync::Arc;

use inf_server::bridge::{
    AnswerDto, BridgeEvent, ConfigDto, DocumentDto, InspectorHitDto, ModelDto, PersonaDto,
    PersonaListDto, RecipeListDto, ThemePackListDto,
};
use inf_server::engine::{ChatMsg, Engine, GenEvent, GenRequest};
use serde::Deserialize;
use tauri::ipc::Channel;
use tauri::State;

use persistence::ConversationSummary;
use state::{AppState, ChunkPreviewDto, DownloadEventDto, IngestOutcomeDto, Paths};

#[derive(Debug, Deserialize, Clone)]
pub struct ChatMessageDto {
    pub role: String,
    pub content: String,
}

/// Chat generation with effective-config wiring (P8): sampling defaults,
/// seed and max-tokens come from the effective config when the request does
/// not override them; `chat.stream=false` buffers deltas into one token
/// event before Done. The request shape (`messages`/`max_tokens`) is
/// unchanged — `conversation_id`/`model_id` are additive optional args the
/// current frontend does not send yet.
#[allow(clippy::too_many_arguments)]
fn run_chat(
    state: AppState,
    request_id: String,
    messages: Vec<ChatMessageDto>,
    max_tokens: Option<usize>,
    conversation_id: Option<String>,
    model_id: Option<String>,
    on_event: Channel<BridgeEvent>,
) -> Result<(), String> {
    // Register BEFORE loading the model (panel R1 #1): Stop pressed during
    // the (seconds-long) first load must flip a flag the engine then sees
    // before its first decode step.
    let flag = state.register_cancel(&request_id);
    let eff = match state.effective_config(conversation_id.as_deref()) {
        Ok(cfg) => cfg,
        Err(e) => {
            state.unregister_cancel(&request_id);
            return Err(e);
        }
    };
    let engine = match state.ensure_chat_for(model_id.as_deref()) {
        Ok(engine) => engine,
        Err(e) => {
            state.unregister_cancel(&request_id);
            return Err(e);
        }
    };
    let (tx, mut rx) = tokio::sync::mpsc::channel::<GenEvent>(64);
    // Persona beats chat.system_prompt: replace a leading system message
    // when present, otherwise insert one (the current frontend sends none).
    // Temperature/top_p/top_k/min_p/seed/max_tokens defaults come from the
    // effective config (incl. per-conversation overrides); config always
    // wins desktop-side (no request-level sampling overrides yet).
    // repetition_penalty stays tiered: SamplerParams has no such field.
    let system_prompt = state.effective_system_prompt(&eff);
    let mut chat_msgs: Vec<ChatMsg> = messages
        .into_iter()
        .map(|m| ChatMsg {
            role: m.role,
            content: m.content,
        })
        .collect();
    if chat_msgs.first().is_some_and(|m| m.role == "system") {
        chat_msgs[0].content = system_prompt;
    } else {
        chat_msgs.insert(
            0,
            ChatMsg {
                role: "system".to_string(),
                content: system_prompt,
            },
        );
    }
    let streaming = eff.chat.stream;
    let req = GenRequest {
        messages: chat_msgs,
        max_tokens: max_tokens.unwrap_or(eff.sampling.max_tokens as usize),
        temperature: Some(eff.sampling.temperature as f32),
        top_p: Some(eff.sampling.top_p as f32),
        top_k: Some(i64::from(eff.sampling.top_k)),
        min_p: Some(eff.sampling.min_p),
        seed: Some(eff.engine.seed),
    };
    let gen_flag = Arc::clone(&flag);
    let handle = std::thread::spawn(move || engine.generate(req, gen_flag, tx));
    let mut outcome: Result<(), String> = Ok(());
    let mut buffered = String::new();
    while let Some(event) = rx.blocking_recv() {
        let bridge_event = match event {
            GenEvent::Token(text) => {
                if streaming {
                    BridgeEvent::Token {
                        request_id: request_id.clone(),
                        text,
                    }
                } else {
                    buffered.push_str(&text);
                    continue;
                }
            }
            GenEvent::Done { finish_reason, .. } => {
                if !streaming && !buffered.is_empty() {
                    let _ = on_event.send(BridgeEvent::Token {
                        request_id: request_id.clone(),
                        text: std::mem::take(&mut buffered),
                    });
                }
                BridgeEvent::Done {
                    request_id: request_id.clone(),
                    finish_reason: finish_reason.to_string(),
                }
            }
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
            if !streaming && !buffered.is_empty() {
                let _ = on_event.send(BridgeEvent::Token {
                    request_id: request_id.clone(),
                    text: buffered,
                });
            }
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
    conversation_id: Option<String>,
    model_id: Option<String>,
    on_event: Channel<BridgeEvent>,
) -> Result<(), String> {
    let st = (*state).clone();
    tauri::async_runtime::spawn_blocking(move || {
        run_chat(
            st,
            request_id,
            messages,
            max_tokens,
            conversation_id,
            model_id,
            on_event,
        )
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
    // Kept for compat but IGNORED for ask: the inspector passes explicit
    // limit/rerank values to inspect_search; ask always uses the
    // conversation-effective config (Settings + per-conversation overrides).
    limit: Option<usize>,
    rerank: Option<bool>,
    conversation_id: Option<String>,
) -> Result<AnswerDto, String> {
    let _ = (limit, rerank);
    let st = (*state).clone();
    tauri::async_runtime::spawn_blocking(move || st.ask(&query, conversation_id.as_deref()))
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
        st.retrieve_raw(&query, limit, rerank).map(|(_, dtos)| dtos)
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

/// Explicit model download/repair (ADR 0006, P9 Option-A): runs
/// reqwest-blocking via `spawn_blocking` (never the async runtime).
/// The cancel request_id is `download:<id>`, registered inside
/// `AppState::download_model`; `cancel_download` flips that flag and
/// the `.part` file is kept for a later resume. Progress + exactly one
/// terminal event arrive on `on_event`.
#[tauri::command]
async fn download_model(
    state: State<'_, AppState>,
    id: String,
    on_event: Channel<DownloadEventDto>,
) -> Result<(), String> {
    let st = (*state).clone();
    let request_id = format!("download:{id}");
    tauri::async_runtime::spawn_blocking(move || {
        st.download_model(&id, &request_id, move |event| {
            let _ = on_event.send(event);
        })
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
fn cancel_download(state: State<'_, AppState>, id: String) -> Result<(), String> {
    state.cancel(&format!("download:{id}"))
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
fn truncate_conversation(
    state: State<'_, AppState>,
    conversation_id: String,
    keep_count: i64,
) -> Result<usize, String> {
    state.with_appdb(|db| db.truncate_messages(&conversation_id, keep_count))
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

// -- P8 customization commands ---------------------------------------------

#[tauri::command]
fn get_config(state: State<'_, AppState>) -> Result<ConfigDto, String> {
    state.get_config()
}

#[tauri::command]
fn set_config_key(
    state: State<'_, AppState>,
    key: String,
    value: String,
) -> Result<ConfigDto, String> {
    state.set_config_key(&key, &value)
}

#[tauri::command]
fn reset_config(state: State<'_, AppState>, section: Option<String>) -> Result<ConfigDto, String> {
    state.reset_config(section)
}

#[tauri::command]
fn export_config(state: State<'_, AppState>) -> Result<String, String> {
    state.export_config()
}

#[tauri::command]
fn import_config(
    state: State<'_, AppState>,
    text: String,
    merge: bool,
) -> Result<ConfigDto, String> {
    state.import_config(&text, merge)
}

#[tauri::command]
async fn import_model(state: State<'_, AppState>, source_path: String) -> Result<ModelDto, String> {
    let st = (*state).clone();
    tauri::async_runtime::spawn_blocking(move || st.import_model(&source_path))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
fn list_personas(state: State<'_, AppState>) -> Result<PersonaListDto, String> {
    state.list_personas()
}

#[tauri::command]
fn save_persona(state: State<'_, AppState>, persona: PersonaDto) -> Result<(), String> {
    state.save_persona(persona)
}

#[tauri::command]
fn list_theme_packs(state: State<'_, AppState>) -> Result<ThemePackListDto, String> {
    state.list_theme_packs()
}

#[tauri::command]
fn list_recipes(state: State<'_, AppState>) -> Result<RecipeListDto, String> {
    state.list_recipes()
}

#[tauri::command]
fn apply_recipe(state: State<'_, AppState>, recipe_json: String) -> Result<ConfigDto, String> {
    state.apply_recipe(&recipe_json)
}

#[tauri::command]
fn export_recipe(state: State<'_, AppState>, name: String) -> Result<String, String> {
    state.export_recipe(&name)
}

#[tauri::command]
fn get_conversation_override(
    state: State<'_, AppState>,
    conversation_id: String,
) -> Result<Option<String>, String> {
    state.get_conversation_override(&conversation_id)
}

#[tauri::command]
fn set_conversation_override(
    state: State<'_, AppState>,
    conversation_id: String,
    override_json: Option<String>,
) -> Result<Option<String>, String> {
    state.set_conversation_override(&conversation_id, override_json)
}

pub fn run() {
    // Headless `--selftest` (P9a): verify bundled models + config and exit
    // before AppState::new (no DB open, no window). Env overrides apply
    // naturally via Paths::resolve. Runs on a spawned large-stack thread:
    // the Windows main thread's PE stack reserve is small, and the
    // manifest-parse + hashing call chain overflowed it under Wine
    // (Session 24 Windows-under-Wine test, exit 5 stack overflow).
    if std::env::args().any(|arg| arg == "--selftest") {
        let code = std::thread::Builder::new()
            .name("selftest".to_string())
            .stack_size(64 * 1024 * 1024)
            .spawn(|| {
                let paths = Paths::resolve();
                match state::run_selftest(&paths) {
                    Ok(()) => 0,
                    Err(e) => {
                        eprintln!("{e}");
                        1
                    }
                }
            })
            .expect("spawn selftest thread")
            .join()
            .unwrap_or(1);
        std::process::exit(code);
    }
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
            let builder = tauri::WebviewWindowBuilder::new(
                app,
                "main",
                tauri::WebviewUrl::App("index.html".into()),
            )
            .title("Minerva")
            .inner_size(1280.0, 800.0)
            .min_inner_size(960.0, 600.0)
            // Minerva consumes no DragDropEvent (files are picked via the
            // dialog) and has no HTML5 drag-drop UI; wry's WebView2 drag-drop
            // controller calls ole32 RevokeDragDrop/RegisterDragDrop on every
            // child HWND at startup, which page-faults under Wine.
            .disable_drag_drop_handler()
            .on_navigation(|url| {
                // Local app origin only. Linux/macOS serve the app from
                // `tauri://localhost`; Windows WebView2 uses
                // `http://tauri.localhost` (or https with useHttpsScheme).
                // Without the tauri.localhost host the guard cancelled the
                // initial page load and the Windows window stayed blank white.
                url.scheme() == "tauri"
                    || (matches!(url.scheme(), "http" | "https")
                        && matches!(
                            url.host_str(),
                            Some("localhost" | "127.0.0.1" | "tauri.localhost")
                        ))
            });
            // Debugging/diagnostics hook (Windows only): extra WebView2 browser
            // arguments from INF_WEBVIEW_ARGS (e.g. --remote-debugging-port=9222),
            // replacing wry's defaults. Unset/empty keeps the default behaviour.
            // Replaces wry's defaults (incl. --disable-features=... and autoplay) —
            // pass everything needed when setting it.
            #[allow(unused_mut)]
            let mut builder = builder;
            #[cfg(target_os = "windows")]
            if let Ok(value) = std::env::var("INF_WEBVIEW_ARGS") {
                let value = value.trim();
                if !value.is_empty() {
                    builder = builder.additional_browser_args(value);
                }
            }
            builder.build()?;
            Ok(())
        })
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_fs::init())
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
            download_model,
            cancel_download,
            list_conversations,
            create_conversation,
            load_conversation,
            append_message,
            truncate_conversation,
            get_settings,
            set_setting,
            delete_all_data,
            get_config,
            set_config_key,
            reset_config,
            export_config,
            import_config,
            import_model,
            list_personas,
            save_persona,
            list_theme_packs,
            list_recipes,
            apply_recipe,
            export_recipe,
            get_conversation_override,
            set_conversation_override
        ])
        .run(tauri::generate_context!())
        .expect("error while running Inf-Pipeline desktop shell");
}
