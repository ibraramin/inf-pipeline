// Backend bridge: Tauri IPC when running in the desktop shell; the in-browser
// mock lives in ./mock (vite preview / headless screenshots, visibly
// labelled in the UI, never presented as real-model evidence). Invoke
// names/args here mirror src-tauri command registrations exactly.

import { Channel, invoke, isTauri } from "@tauri-apps/api/core";
import type {
  AnswerDto,
  BridgeEvent,
  ChatMsg,
  ChunkPreviewDto,
  ConfigDto,
  ConversationOverride,
  ConversationSummary,
  DocumentDto,
  DownloadEventDto,
  IngestOutcomeDto,
  InspectorHitDto,
  ModelDto,
  PersonaDto,
  PersonaListDto,
  RecipeListDto,
  ThemePackListDto,
} from "./types";
import { mockBackend } from "./mock";

export type BackendKind = "tauri" | "mock";

export const backendKind: BackendKind = isTauri() ? "tauri" : "mock";

export interface Backend {
  kind: BackendKind;
  chatStream(
    requestId: string,
    messages: ChatMsg[],
    maxTokens: number | null | undefined,
    onEvent: (e: BridgeEvent) => void,
    conversationId?: string,
  ): Promise<void>;
  cancelChat(requestId: string): Promise<void>;
  // Ask always resolves limit/rerank from the effective config backend-side;
  // callers pass null for both plus the conversation id (null = global).
  ask(
    query: string,
    limit: number | null | undefined,
    rerank: boolean | null | undefined,
    conversationId?: string | null,
  ): Promise<AnswerDto>;
  inspect(query: string, limit: number, rerank: boolean): Promise<InspectorHitDto[]>;
  listDocuments(): Promise<DocumentDto[]>;
  ingestDocument(
    path: string,
    onProgress: (e: BridgeEvent) => void,
  ): Promise<IngestOutcomeDto>;
  deleteDocument(id: number): Promise<void>;
  setDocumentEnabled(id: number, enabled: boolean): Promise<void>;
  documentChunks(id: number): Promise<ChunkPreviewDto[]>;
  listModels(): Promise<ModelDto[]>;
  verifyModels(): Promise<ModelDto[]>;
  // P9 explicit model download/repair: progress events, exactly one
  // terminal event (done or error); cancel keeps the partial file for resume.
  downloadModel(id: string, onEvent: (e: DownloadEventDto) => void): Promise<void>;
  cancelDownload(id: string): Promise<void>;
  pickDocument(): Promise<string | null>;
  listConversations(): Promise<ConversationSummary[]>;
  createConversation(title: string): Promise<string>;
  loadConversation(id: string): Promise<unknown[]>;
  appendMessage(
    conversationId: string,
    role: string,
    content: string,
    citationsJson: string,
    abstained: boolean,
  ): Promise<number>;
  // Keep the first keepCount persisted messages (order preserved);
  // resolves with the number deleted. Backend: truncate_conversation.
  truncateConversation(conversationId: string, keepCount: number): Promise<number>;
  getSettings(): Promise<Record<string, string>>;
  setSetting(key: string, value: string): Promise<void>;
  deleteAllData(): Promise<void>;
  // P8 customization (Inc2 desktop commands)
  getConfig(): Promise<ConfigDto>;
  setConfigKey(key: string, value: string): Promise<ConfigDto>;
  resetConfig(section?: string | null): Promise<ConfigDto>;
  exportConfig(): Promise<string>;
  importConfig(text: string, merge: boolean): Promise<ConfigDto>;
  listPersonas(): Promise<PersonaListDto>;
  savePersona(persona: PersonaDto): Promise<void>;
  listThemePacks(): Promise<ThemePackListDto>;
  listRecipes(): Promise<RecipeListDto>;
  applyRecipe(json: string): Promise<ConfigDto>;
  exportRecipe(name: string): Promise<string>;
  importModel(): Promise<ModelDto | null>;
  importModelDialog(): Promise<ModelDto | null>;
  getConversationOverride(id: string): Promise<ConversationOverride | null>;
  setConversationOverride(
    id: string,
    override: ConversationOverride | null,
  ): Promise<ConversationOverride | null>;
}

// ---------------------------------------------------------------------------
// Tauri backend
// ---------------------------------------------------------------------------

const tauriBackend: Backend = {
  kind: "tauri",
  async chatStream(requestId, messages, maxTokens, onEvent, conversationId) {
    const channel = new Channel<BridgeEvent>();
    channel.onmessage = onEvent;
    await invoke("chat_generate", {
      requestId,
      messages,
      maxTokens: maxTokens ?? null,
      conversationId: conversationId ?? null,
      onEvent: channel,
    });
  },
  async cancelChat(requestId) {
    await invoke("chat_cancel", { requestId });
  },
  async ask(query, limit, rerank, conversationId) {
    return invoke<AnswerDto>("ask_question", {
      query,
      limit: limit ?? null,
      rerank: rerank ?? null,
      conversationId: conversationId ?? null,
    });
  },
  async inspect(query, limit, rerank) {
    return invoke<InspectorHitDto[]>("inspect_search", { query, limit, rerank });
  },
  async listDocuments() {
    return invoke<DocumentDto[]>("list_documents");
  },
  async ingestDocument(path, onProgress) {
    const channel = new Channel<BridgeEvent>();
    channel.onmessage = onProgress;
    return invoke<IngestOutcomeDto>("ingest_document", { path, onProgress: channel });
  },
  async deleteDocument(id) {
    await invoke("delete_document", { documentId: id });
  },
  async setDocumentEnabled(id, enabled) {
    await invoke("set_document_enabled", { documentId: id, enabled });
  },
  async documentChunks(id) {
    return invoke<ChunkPreviewDto[]>("document_chunks", { documentId: id });
  },
  async listModels() {
    return invoke<ModelDto[]>("list_model_files");
  },
  async verifyModels() {
    return invoke<ModelDto[]>("verify_models");
  },
  async downloadModel(id, onEvent) {
    const channel = new Channel<DownloadEventDto>();
    channel.onmessage = onEvent;
    await invoke("download_model", { id, onEvent: channel });
  },
  async cancelDownload(id) {
    await invoke("cancel_download", { id });
  },
  async pickDocument() {
    const { open } = await import("@tauri-apps/plugin-dialog");
    const picked = await open({
      multiple: false,
      filters: [{ name: "Documents (Markdown, Text, HTML)", extensions: ["md", "markdown", "txt", "html", "htm"] }],
    });
    return typeof picked === "string" ? picked : null;
  },
  async listConversations() {
    return invoke<ConversationSummary[]>("list_conversations");
  },
  async createConversation(title) {
    return invoke<string>("create_conversation", { title });
  },
  async loadConversation(id) {
    return invoke<unknown[]>("load_conversation", { conversationId: id });
  },
  async appendMessage(conversationId, role, content, citationsJson, abstained) {
    return invoke<number>("append_message", {
      conversationId,
      role,
      content,
      citationsJson,
      abstained,
    });
  },
  async truncateConversation(conversationId, keepCount) {
    return invoke<number>("truncate_conversation", { conversationId, keepCount });
  },
  async getSettings() {
    const rows = await invoke<[string, string][]>("get_settings");
    return Object.fromEntries(rows);
  },
  async setSetting(key, value) {
    await invoke("set_setting", { key, value });
  },
  async deleteAllData() {
    await invoke("delete_all_data");
  },
  async getConfig() {
    return invoke<ConfigDto>("get_config");
  },
  async setConfigKey(key, value) {
    return invoke<ConfigDto>("set_config_key", { key, value });
  },
  async resetConfig(section) {
    return invoke<ConfigDto>("reset_config", { section: section ?? null });
  },
  async exportConfig() {
    return invoke<string>("export_config");
  },
  async importConfig(text, merge) {
    return invoke<ConfigDto>("import_config", { text, merge });
  },
  async listPersonas() {
    return invoke<PersonaListDto>("list_personas");
  },
  async savePersona(persona) {
    await invoke("save_persona", { persona });
  },
  async listThemePacks() {
    return invoke<ThemePackListDto>("list_theme_packs");
  },
  async listRecipes() {
    return invoke<RecipeListDto>("list_recipes");
  },
  async applyRecipe(json) {
    return invoke<ConfigDto>("apply_recipe", { recipeJson: json });
  },
  async exportRecipe(name) {
    return invoke<string>("export_recipe", { name });
  },
  async importModel() {
    const { open } = await import("@tauri-apps/plugin-dialog");
    const picked = await open({
      multiple: false,
      filters: [{ name: "GGUF model", extensions: ["gguf"] }],
    });
    if (typeof picked !== "string") return null;
    return invoke<ModelDto>("import_model", { sourcePath: picked });
  },
  async importModelDialog() {
    return tauriBackend.importModel();
  },
  async getConversationOverride(id) {
    const raw = await invoke<string | null>("get_conversation_override", {
      conversationId: id,
    });
    return raw ? (JSON.parse(raw) as ConversationOverride) : null;
  },
  async setConversationOverride(id, override) {
    const raw = await invoke<string | null>("set_conversation_override", {
      conversationId: id,
      overrideJson: override ? JSON.stringify(override) : null,
    });
    return raw ? (JSON.parse(raw) as ConversationOverride) : null;
  },
};

export const backend: Backend = backendKind === "tauri" ? tauriBackend : mockBackend;
