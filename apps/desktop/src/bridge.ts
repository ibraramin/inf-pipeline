// Backend bridge: Tauri IPC when running in the desktop shell, an in-browser
// mock otherwise (vite preview / headless screenshots). The mock is labelled
// in the UI ("Browser preview (mock)") and never presented as real-model
// evidence.

import { Channel, invoke, isTauri } from "@tauri-apps/api/core";
import type {
  AnswerDto,
  BridgeEvent,
  ChatMsg,
  ChunkPreviewDto,
  ConversationSummary,
  DocumentDto,
  IngestOutcomeDto,
  InspectorHitDto,
  ModelDto,
} from "./types";

export type BackendKind = "tauri" | "mock";

export const backendKind: BackendKind = isTauri() ? "tauri" : "mock";

export interface Backend {
  kind: BackendKind;
  chatStream(
    requestId: string,
    messages: ChatMsg[],
    maxTokens: number | undefined,
    onEvent: (e: BridgeEvent) => void,
  ): Promise<void>;
  cancelChat(requestId: string): Promise<void>;
  ask(query: string, limit: number, rerank: boolean): Promise<AnswerDto>;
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
  getSettings(): Promise<Record<string, string>>;
  setSetting(key: string, value: string): Promise<void>;
  deleteAllData(): Promise<void>;
}

// ---------------------------------------------------------------------------
// Tauri backend
// ---------------------------------------------------------------------------

const tauriBackend: Backend = {
  kind: "tauri",
  async chatStream(requestId, messages, maxTokens, onEvent) {
    const channel = new Channel<BridgeEvent>();
    channel.onmessage = onEvent;
    await invoke("chat_generate", {
      requestId,
      messages,
      maxTokens: maxTokens ?? null,
      onEvent: channel,
    });
  },
  async cancelChat(requestId) {
    await invoke("chat_cancel", { requestId });
  },
  async ask(query, limit, rerank) {
    return invoke<AnswerDto>("ask_question", { query, limit, rerank });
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
};

// ---------------------------------------------------------------------------
// Mock backend (browser preview / screenshots — labelled in the UI)
// ---------------------------------------------------------------------------

const RUST_CHUNK =
  "Rust is a systems language that runs blazingly fast, prevents segfaults, and guarantees thread safety. Cargo builds Rust projects quickly and manages their dependencies. Ownership and borrowing are checked at compile time, so data races are turned into compile errors rather than runtime failures. The standard library ships with threads, files and networking modules, and the compiler's borrow checker explains violations with pointed diagnostics instead of segfaults.";
const MOCK_DOCS: DocumentDto[] = [
  {
    id: 1,
    title: "Install and toolchain guide",
    source_path: "guide.md",
    format: "md",
    sha256: "9f2c…a1",
    enabled: true,
    chunk_count: 4,
  },
  {
    id: 2,
    title: "Rust language notes",
    source_path: "rust-notes.md",
    format: "md",
    sha256: "41bd…07",
    enabled: true,
    chunk_count: 6,
  },
  {
    id: 3,
    title: "Sourdough field notes",
    source_path: "sourdough.txt",
    format: "txt",
    sha256: "c77e…3d",
    enabled: true,
    chunk_count: 3,
  },
];

let mockDocs: DocumentDto[] = [...MOCK_DOCS];
const mockCancels = new Map<string, () => void>();

function mockSettingsLoad(): Record<string, string> {
  try {
    return JSON.parse(localStorage.getItem("inf.mock.settings") ?? "{}") as Record<string, string>;
  } catch {
    return {};
  }
}
function mockSettingsSave(s: Record<string, string>) {
  localStorage.setItem("inf.mock.settings", JSON.stringify(s));
}

function delay(ms: number) {
  return new Promise((r) => setTimeout(r, ms));
}

const mockBackend: Backend = {
  kind: "mock",
  async chatStream(requestId, messages, _maxTokens, onEvent) {
    const lastUser = [...messages].reverse().find((m) => m.role === "user")?.content ?? "";
    const text = lastUser.toLowerCase().includes("rust")
      ? "Rust is a systems language focused on safety and speed. Cargo is its build tool and package manager, and rustc checks ownership and borrowing at compile time so whole classes of memory bugs never reach runtime."
      : "This is a streamed answer from the local model in the browser preview. In the desktop app the same view streams from the in-process engine over a Tauri channel, and Stop cancels within 100 ms.";
    let cancelled = false;
    mockCancels.set(requestId, () => {
      cancelled = true;
    });
    // Error-state capture hook for the screenshot/UX evidence (mock only):
    // a user message containing "mockerror" fails generation mid-stream.
    if (lastUser.toLowerCase().includes("mockerror")) {
      await delay(300);
      onEvent({
        event: "error",
        request_id: requestId,
        message:
          "Generation failed (injected by the browser-preview mock for error-state capture).",
      });
      mockCancels.delete(requestId);
      return;
    }
    const words = text.split(" ");
    for (let i = 0; i < words.length; i++) {
      if (cancelled) {
        onEvent({ event: "done", request_id: requestId, finish_reason: "cancelled" });
        mockCancels.delete(requestId);
        return;
      }
      onEvent({ event: "token", request_id: requestId, text: (i === 0 ? "" : " ") + words[i] });
      await delay(45);
    }
    onEvent({ event: "done", request_id: requestId, finish_reason: "stop" });
    mockCancels.delete(requestId);
  },
  async cancelChat(requestId) {
    mockCancels.get(requestId)?.();
  },
  async ask(query, _limit, _rerank) {
    await delay(250);
    if (query.toLowerCase().includes("moon")) {
      return {
        outcome: "abstained",
        text: "",
        citations: [],
        dropped_sentences: 0,
        abstain_reason: "low_relevance",
      };
    }
    return {
      outcome: "answered",
      text: "Rust is a systems language that runs blazingly fast, prevents segfaults, and guarantees thread safety [2]. Cargo builds Rust projects quickly [1].",
      citations: [
        {
          chunk_id: 2,
          document_id: 2,
          quote: "Rust is a systems language that runs blazingly fast, prevents segfaults, and guarantees thread safety.",
          breadcrumb: "Rust language notes > Overview",
          text: RUST_CHUNK,
        },
        {
          chunk_id: 1,
          document_id: 1,
          quote: "Cargo builds Rust projects quickly",
          breadcrumb: "Install and toolchain guide > Install",
          text: "Cargo builds Rust projects quickly and manages their dependencies. Run cargo --version to check your toolchain.",
        },
      ],
      dropped_sentences: 0,
      abstain_reason: null,
    };
  },
  async inspect(_query, _limit, rerank) {
    await delay(200);
    return [
      {
        chunk_id: 2,
        document_id: 2,
        breadcrumb: "Rust language notes > Overview",
        heading_path: "Rust language notes > Overview",
        text: RUST_CHUNK,
        rrf_score: 0.0325,
        fts_rank: 1,
        vector_rank: 1,
        vector_score: 0.891,
        rerank_score: rerank ? 0.987 : null,
      },
      {
        chunk_id: 1,
        document_id: 1,
        breadcrumb: "Install and toolchain guide > Install",
        heading_path: "Install and toolchain guide > Install",
        text: "Cargo builds Rust projects quickly and manages their dependencies.",
        rrf_score: 0.0164,
        fts_rank: 2,
        vector_rank: 3,
        vector_score: 0.612,
        rerank_score: rerank ? 0.743 : null,
      },
      {
        chunk_id: 5,
        document_id: 3,
        breadcrumb: "Sourdough field notes",
        heading_path: "Sourdough field notes",
        text: "Feed the starter with equal parts flour and water the night before you bake.",
        rrf_score: 0.0081,
        fts_rank: null,
        vector_rank: 2,
        vector_score: 0.498,
        rerank_score: rerank ? 0.021 : null,
      },
    ];
  },
  async listDocuments() {
    return mockDocs;
  },
  async ingestDocument(path, onProgress) {
    const stages: [string, string, number][] = [
      ["parse", `Parsing ${path}`, 15],
      ["chunk", "Splitting into chunks", 45],
      ["embed", "Embedding chunks (local embedding model)", 80],
      ["insert", "Inserting into the local index", 95],
    ];
    for (const [stage, message, percent] of stages) {
      onProgress({ event: "progress", request_id: "ingest", stage, message, percent });
      await delay(350);
    }
    const doc: DocumentDto = {
      id: mockDocs.length + 1,
      title: "Field notes (just ingested)",
      source_path: path,
      format: "md",
      sha256: "demo…00",
      enabled: true,
      chunk_count: 3,
    };
    mockDocs = [...mockDocs, doc];
    onProgress({ event: "progress", request_id: "ingest", stage: "done", message: "Ingested", percent: 100 });
    return { status: "inserted", document_id: doc.id, title: doc.title, chunks: 3 };
  },
  async deleteDocument(id) {
    mockDocs = mockDocs.filter((d) => d.id !== id);
  },
  async setDocumentEnabled(id, enabled) {
    mockDocs = mockDocs.map((d) => (d.id === id ? { ...d, enabled } : d));
  },
  async documentChunks(id) {
    if (id === 2) {
      return [
        { ordinal: 0, heading_path: "Rust language notes > Overview", text: RUST_CHUNK },
        { ordinal: 1, heading_path: "Rust language notes > Ownership", text: "Ownership moves values; borrowing is checked at compile time." },
      ];
    }
    return [{ ordinal: 0, heading_path: "Overview", text: "Sample chunk preview from the local index." }];
  },
  async listModels() {
    return MOCK_MODELS.map((m) => ({ ...m, verified: null }));
  },
  async verifyModels() {
    await delay(400);
    return MOCK_MODELS.map((m) => ({ ...m, verified: true }));
  },
  async pickDocument() {
    return "field-notes.md";
  },
  async listConversations() {
    return [{ id: "mock-1", title: "Welcome", updated_at: Date.now(), message_count: 2 }];
  },
  async createConversation(_title) {
    return `mock-${Date.now()}`;
  },
  async loadConversation(_id) {
    return [
      {
        id: 1,
        role: "user",
        content: "What is Rust?",
        citations_json: "[]",
        abstained: false,
        created_at: Date.now(),
      },
    ];
  },
  async appendMessage() {
    return 1;
  },
  async getSettings() {
    return mockSettingsLoad();
  },
  async setSetting(key, value) {
    const s = mockSettingsLoad();
    s[key] = value;
    mockSettingsSave(s);
  },
  async deleteAllData() {
    localStorage.removeItem("inf.mock.settings");
    mockDocs = [...MOCK_DOCS];
  },
};

const MOCK_MODELS: ModelDto[] = [
  { id: "qwen3.5-0.8b-chat", file_name: "Qwen3.5-0.8B-Q4_K_M.gguf", present: true, size_bytes: 532_517_120, verified: null },
  { id: "qwen3-embedding-0.6b", file_name: "Qwen3-Embedding-0.6B-Q8_0.gguf", present: true, size_bytes: 639_150_592, verified: null },
  { id: "qwen3-reranker-0.6b", file_name: "Qwen3-Reranker-0.6B-Q8_0.gguf", present: true, size_bytes: 639_150_752, verified: null },
  { id: "qwen3.5-2b-chat (judge, dev-only)", file_name: "Qwen3.5-2B-Q4_K_M.gguf", present: true, size_bytes: 1_280_835_840, verified: null },
];

export const backend: Backend = backendKind === "tauri" ? tauriBackend : mockBackend;
