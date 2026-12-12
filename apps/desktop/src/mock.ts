// In-browser mock backend (vite preview / headless screenshots only).
// Split from bridge.ts in the ground-up rebuild; behaviour is unchanged:
// ?mockModels=ok|missing|damaged modes, labelled preview, Channel-free
// event callbacks mirroring the Tauri DTOs. Never real-model evidence.

import type { Backend } from "./bridge";
import type {
  ConfigDto,
  ConfigShape,
  ConversationOverride,
  DocumentDto,
  ModelDto,
  PersonaDto,
  ThemePackDto,
} from "./types";
import { DEFAULT_CONFIG } from "./settingsBindings";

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

// -- Mock P8 config/persona/theme/recipe fixtures (browser preview only) --

const MOCK_CONFIG_KEY = "inf.mock.config.v1";
const MOCK_PERSONAS_KEY = "inf.mock.personas.v1";

function cloneJson<T>(v: T): T {
  return JSON.parse(JSON.stringify(v)) as T;
}

interface MockConfigStore {
  config: ConfigShape;
  generation: number;
}

function mockConfigLoad(): MockConfigStore {
  try {
    const raw = localStorage.getItem(MOCK_CONFIG_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as MockConfigStore;
      if (parsed?.config) {
        return {
          config: { ...cloneJson(DEFAULT_CONFIG), ...parsed.config },
          generation: parsed.generation ?? 0,
        };
      }
    }
  } catch {
    /* fall through to defaults */
  }
  return { config: cloneJson(DEFAULT_CONFIG), generation: 0 };
}

function mockConfigSave(store: MockConfigStore) {
  try {
    localStorage.setItem(MOCK_CONFIG_KEY, JSON.stringify(store));
  } catch {
    /* in-memory only */
  }
}

let mockConfigStore: MockConfigStore | null = null;
function mockConfig(): MockConfigStore {
  if (!mockConfigStore) mockConfigStore = mockConfigLoad();
  return mockConfigStore;
}

function mockConfigDto(): ConfigDto {
  const store = mockConfig();
  const config = cloneJson(store.config);
  // Backend redacts a non-empty auth token to "***" in get_config.
  if (config.server.auth_token) config.server.auth_token = "***";
  return {
    config,
    path: "Browser preview (mock) — no file",
    portable: false,
    diagnostics: null,
    generation: store.generation,
  };
}

/** Minimal backend-style range validation for the mock setter (panel Fix F). */
const MOCK_RANGES: [string, number, number][] = [
  ["sampling.temperature", 0, 2],
  ["sampling.top_p", 0, 1],
  ["sampling.min_p", 0, 1],
  ["rag.top_k", 1, 20],
  ["server.port", 1024, 65535],
  ["ui.font_size", 9, 24],
];

function mockValidateSetKey(key: string, rawValue: string): void {
  if (!key.startsWith("ui.keybindings.")) {
    const section = key.split(".")[0];
    if (!(section in DEFAULT_CONFIG)) {
      throw new Error(`unknown config key '${key}'`);
    }
  }
  const range = MOCK_RANGES.find(([k]) => k === key);
  if (range) {
    const [, min, max] = range;
    const n = Number(rawValue);
    if (!Number.isFinite(n) || n < min || n > max) {
      throw new Error(`${key} must be in ${min}..=${max} (got ${rawValue})`);
    }
  }
}

/** Dotted-set on the mock config (max 3 parts; ui.keybindings.<action> keeps dots). */
function mockSetDotted(cfg: ConfigShape, key: string, rawValue: string): void {
  const coerce = (current: unknown): unknown => {
    if (typeof current === "boolean") return rawValue === "true";
    if (typeof current === "number") {
      const n = Number(rawValue);
      if (!Number.isFinite(n)) throw new Error(`bad value for ${key}: ${rawValue} (expected number)`);
      return n;
    }
    return rawValue;
  };
  const rec = cfg as unknown as Record<string, unknown>;
  if (key.startsWith("ui.keybindings.")) {
    const action = key.slice("ui.keybindings.".length);
    const ui = rec.ui as Record<string, unknown>;
    const kb = (ui.keybindings ?? {}) as Record<string, unknown>;
    kb[action] = rawValue;
    ui.keybindings = kb;
    return;
  }
  const parts = key.split(".");
  if (parts.length === 1) {
    if (!(parts[0] in rec)) throw new Error(`unknown config key '${key}'`);
    rec[parts[0]] = coerce(rec[parts[0]]);
    return;
  }
  const section = rec[parts[0]] as Record<string, unknown>;
  if (!section || typeof section !== "object") throw new Error(`unknown config key '${key}'`);
  const leaf = parts.slice(1).join(".");
  if (!(leaf in section)) throw new Error(`unknown config key '${key}'`);
  section[leaf] = coerce(section[leaf]);
}

function mockPersonasLoad(): PersonaDto[] {
  try {
    const raw = localStorage.getItem(MOCK_PERSONAS_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as PersonaDto[];
      if (Array.isArray(parsed)) return parsed;
    }
  } catch {
    /* defaults below */
  }
  return [
    {
      id: "default",
      name: "Default",
      system_prompt:
        "You are a helpful, concise assistant. Cite sources with [n] when context is provided.",
    },
  ];
}

let mockPersonas: PersonaDto[] | null = null;
function mockPersonasAll(): PersonaDto[] {
  if (!mockPersonas) mockPersonas = mockPersonasLoad();
  return mockPersonas;
}

const MOCK_THEME_PACK: ThemePackDto = {
  id: "midnight-amber",
  name: "Midnight Amber",
  tokens: {
    background: "#14100c",
    surface: "#201913",
    text: "#f3e9dc",
    "text-muted": "#b8a894",
    accent: "#e8a33d",
    "accent-text": "#14100c",
    border: "#3a2d1e",
    danger: "#e5484d",
    success: "#46a758",
  },
  css: ".app-shell { letter-spacing: 0.01em; }",
};

const MOCK_RECIPE: Record<string, unknown> = {
  schema_version: 1,
  name: "Citation research",
  persona_id: "default",
  theme: "midnight-amber",
  model_id: null,
  sampling: {
    temperature: 0.3,
    top_p: 0.9,
    top_k: 40,
    min_p: 0.05,
    repetition_penalty: 1.05,
    max_tokens: 1024,
  },
  rag: {
    enabled: true,
    chunk_tokens: 384,
    chunk_overlap: 48,
    contextual_prefixes: true,
    query_rewrites: 2,
    top_k: 8,
    candidates: 40,
    rrf_k: 60,
    mmr_lambda: 0.7,
    rerank: "on",
    agentic_retry: false,
  },
};

const mockOverrides = new Map<string, ConversationOverride>();
// Mock model list is mutable so importModel can append and downloadModel
// can repair entries (in-memory only).
let mockModels: ModelDto[] | null = null;
// Ids present on disk but failing their fingerprint check (verify -> false).
const mockDamagedModels = new Set<string>();
const mockDownloadCancels = new Map<string, () => void>();

/** Browser-preview model state: ?mockModels=missing|damaged|ok (default ok). */
function mockModelsMode(): "missing" | "damaged" | "ok" {
  try {
    const v = new URLSearchParams(window.location.search).get("mockModels");
    return v === "missing" || v === "damaged" ? v : "ok";
  } catch {
    return "ok";
  }
}

/** Lazily seed the mock model list; the seed depends on ?mockModels=. */
function ensureMockModels(): ModelDto[] {
  if (!mockModels) {
    mockModels = MOCK_MODELS.map((m) => ({ ...m, imported: false }));
    const mode = mockModelsMode();
    if (mode === "missing") {
      // Keep the manifest size_bytes so the download offer can show GB sizes.
      mockModels = mockModels.map((m) =>
        m.id === "qwen3.5-0.8b-chat" || m.id === "qwen3-embedding-0.6b"
          ? { ...m, present: false }
          : m,
      );
    } else if (mode === "damaged") {
      mockDamagedModels.add("qwen3.5-0.8b-chat");
    }
  }
  return mockModels;
}

// -- Mock conversation store (faithful slice/append semantics so edit &
// truncate flows are browser-testable; in-memory only) --
interface MockStoredMsg {
  id: number;
  role: string;
  content: string;
  citations_json: string;
  abstained: boolean;
  created_at: number;
}
const mockConversationStore = new Map<string, MockStoredMsg[]>();
const mockConversationTitles = new Map<string, string>([["mock-1", "Welcome"]]);

function ensureMockConversation(id: string): MockStoredMsg[] {
  let rows = mockConversationStore.get(id);
  if (!rows) {
    rows =
      id === "mock-1"
        ? [{ id: 1, role: "user", content: "What is Rust?", citations_json: "[]", abstained: false, created_at: Date.now() }]
        : [];
    mockConversationStore.set(id, rows);
  }
  return rows;
}

/** Seeded inspector chunks (the former fixed inspect() hits, verbatim;
 *  rerank_score here is the rerank-on value). inspect() filters/sorts them. */
const MOCK_INSPECT_CHUNKS = [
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
    rerank_score: 0.987,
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
    rerank_score: 0.743,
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
    rerank_score: 0.021,
  },
] as const;

export const mockBackend: Backend = {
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
  async ask(query, _limit, _rerank, _conversationId) {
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
  async inspect(query, limit, rerank) {
    await delay(200);
    // Query-aware (minimal honesty): tokenize [a-z0-9]{3,}, score seeded
    // chunks by distinct-token overlap in breadcrumb/heading/text, keep
    // overlap>0 sorted desc (rrf breaks ties). Empty/no-overlap -> [].
    const tokens = [...new Set(query.toLowerCase().match(/[a-z0-9]{3,}/g) ?? [])];
    if (tokens.length === 0) return [];
    const cap = typeof limit === "number" && limit > 0 ? limit : Number.POSITIVE_INFINITY;
    return MOCK_INSPECT_CHUNKS.map((hit) => {
      const haystack = `${hit.breadcrumb} ${hit.heading_path} ${hit.text}`.toLowerCase();
      return { hit, overlap: tokens.filter((t) => haystack.includes(t)).length };
    })
      .filter(({ overlap }) => overlap > 0)
      .sort((a, b) => b.overlap - a.overlap || b.hit.rrf_score - a.hit.rrf_score)
      .slice(0, cap)
      .map(({ hit }) => ({ ...hit, rerank_score: rerank ? hit.rerank_score : null }));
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
    // Mirrors the real list_models(false): present/missing, verified null.
    return ensureMockModels().map((m) => ({ ...m, verified: null }));
  },
  async verifyModels() {
    await delay(400);
    // Mirrors list_models(true): present files get a real check outcome
    // (damaged seed -> false), missing files stay unverified (null).
    return ensureMockModels().map((m) => ({
      ...m,
      verified: m.present ? !mockDamagedModels.has(m.id) : null,
    }));
  },
  async downloadModel(id, onEvent) {
    const entry = ensureMockModels().find((m) => m.id === id);
    if (!entry) {
      const message = `unknown model ${JSON.stringify(id)}`;
      onEvent({ id, downloaded: 0, total: 0, done: false, error: message });
      throw new Error(message);
    }
    const total = entry.size_bytes && entry.size_bytes > 0 ? entry.size_bytes : 600_000_000;
    await new Promise<void>((resolve) => {
      let downloaded = 0;
      let cancelled = false;
      mockDownloadCancels.set(id, () => {
        cancelled = true;
      });
      const timer = setInterval(() => {
        if (cancelled) {
          clearInterval(timer);
          mockDownloadCancels.delete(id);
          onEvent({ id, downloaded, total, done: false, error: "cancelled" });
          resolve();
          return;
        }
        downloaded = Math.min(total, downloaded + Math.ceil(total / 20));
        if (downloaded >= total) {
          clearInterval(timer);
          mockDownloadCancels.delete(id);
          // Repair lands before the terminal event so a following
          // listModels/verifyModels already reflects the fixed file.
          mockModels = ensureMockModels().map((m) =>
            m.id === id ? { ...m, present: true } : m,
          );
          mockDamagedModels.delete(id);
        }
        onEvent({
          id,
          downloaded,
          total,
          done: downloaded >= total,
          error: null,
        });
        if (downloaded >= total) resolve();
      }, 100);
    });
  },
  async cancelDownload(id) {
    mockDownloadCancels.get(id)?.();
  },
  async pickDocument() {
    return "field-notes.md";
  },
  async listConversations() {
    ensureMockConversation("mock-1");
    return [...mockConversationTitles.entries()].map(([id, title]) => ({
      id,
      title,
      updated_at: Date.now(),
      message_count: ensureMockConversation(id).length,
    }));
  },
  async createConversation(title) {
    const id = `mock-${Date.now()}`;
    mockConversationTitles.set(id, title || "Untitled conversation");
    mockConversationStore.set(id, []);
    return id;
  },
  async loadConversation(id) {
    return ensureMockConversation(id).map((r) => ({ ...r }));
  },
  async appendMessage(conversationId, role, content, citationsJson, abstained) {
    const rows = ensureMockConversation(conversationId);
    const row: MockStoredMsg = {
      id: rows.length + 1,
      role,
      content,
      citations_json: citationsJson,
      abstained,
      created_at: Date.now(),
    };
    rows.push(row);
    return row.id;
  },
  async truncateConversation(conversationId, keepCount) {
    const rows = ensureMockConversation(conversationId);
    const keep = Math.max(0, Math.min(keepCount, rows.length));
    const deleted = rows.length - keep;
    rows.length = keep;
    return deleted;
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
    mockConversationStore.clear();
    mockConversationTitles.clear();
    mockConversationTitles.set("mock-1", "Welcome");
    localStorage.removeItem("inf.mock.settings");
    mockDocs = [...MOCK_DOCS];
  },
  async getConfig() {
    return mockConfigDto();
  },
  async setConfigKey(key, value) {
    if (key === "privacy.telemetry" && value === "true") {
      throw new Error("telemetry is not implemented and must remain false");
    }
    mockValidateSetKey(key, value);
    const store = mockConfig();
    mockSetDotted(store.config, key, value);
    store.generation += 1;
    mockConfigSave(store);
    return mockConfigDto();
  },
  async resetConfig(section) {
    const store = mockConfig();
    const defaults = cloneJson(DEFAULT_CONFIG);
    if (!section) {
      store.config = defaults;
    } else if (section === "ui.keybindings") {
      store.config.ui.keybindings = defaults.ui.keybindings;
    } else if (section in defaults) {
      (store.config as unknown as Record<string, unknown>)[section] =
        (defaults as unknown as Record<string, unknown>)[section];
    } else {
      throw new Error(`unknown config section '${section}'`);
    }
    store.generation += 1;
    mockConfigSave(store);
    return mockConfigDto();
  },
  async exportConfig() {
    const cfg = cloneJson(mockConfig().config);
    cfg.server.auth_token = "";
    const lines: string[] = [`schema_version = ${cfg.schema_version}`, ""];
    const section = (name: string, rec: Record<string, unknown>) => {
      lines.push(`[${name}]`);
      for (const [k, v] of Object.entries(rec)) {
        if (k === "keybindings" || k === "overrides") continue;
        lines.push(`${k} = ${typeof v === "string" ? JSON.stringify(v) : String(v)}`);
      }
      lines.push("");
    };
    const { schema_version: _sv, ...rest } = cfg as unknown as Record<string, unknown>;
    for (const [name, rec] of Object.entries(rest)) {
      section(name, rec as Record<string, unknown>);
    }
    lines.push("[ui.keybindings]");
    for (const [k, v] of Object.entries(cfg.ui.keybindings)) {
      lines.push(`${JSON.stringify(k)} = ${JSON.stringify(v)}`);
    }
    return lines.join("\n");
  },
  async importConfig(text, merge) {
    let parsed: unknown;
    try {
      parsed = JSON.parse(text);
    } catch {
      throw new Error(
        "mock import expects JSON (the real desktop backend handles TOML settings files)",
      );
    }
    const obj = (parsed ?? {}) as Record<string, unknown>;
    const incoming = (obj.config ?? obj) as Record<string, unknown>;
    if (typeof incoming !== "object" || incoming === null) {
      throw new Error("mock import expects a JSON settings object");
    }
    const store = mockConfig();
    if (merge) {
      for (const [k, v] of Object.entries(incoming)) {
        if (v && typeof v === "object" && !Array.isArray(v)) {
          const cur = (store.config as unknown as Record<string, unknown>)[k];
          (store.config as unknown as Record<string, unknown>)[k] = {
            ...(cur as object),
            ...(v as object),
          };
        } else {
          (store.config as unknown as Record<string, unknown>)[k] = v;
        }
      }
    } else {
      store.config = { ...cloneJson(DEFAULT_CONFIG), ...(incoming as Partial<ConfigShape>) };
    }
    store.generation += 1;
    mockConfigSave(store);
    return mockConfigDto();
  },
  async listPersonas() {
    return { personas: cloneJson(mockPersonasAll()), warnings: [] };
  },
  async savePersona(persona) {
    const all = mockPersonasAll();
    const idx = all.findIndex((p) => p.id === persona.id);
    mockPersonas = idx >= 0 ? all.map((p) => (p.id === persona.id ? { ...persona } : p)) : [...all, { ...persona }];
    try {
      localStorage.setItem(MOCK_PERSONAS_KEY, JSON.stringify(mockPersonas));
    } catch {
      /* in-memory only */
    }
  },
  async listThemePacks() {
    return { packs: [cloneJson(MOCK_THEME_PACK)], warnings: [] };
  },
  async listRecipes() {
    return { recipes: [cloneJson(MOCK_RECIPE)], warnings: [] };
  },
  async applyRecipe(json) {
    let recipe: Record<string, unknown>;
    try {
      recipe = JSON.parse(json) as Record<string, unknown>;
    } catch {
      throw new Error("invalid recipe JSON");
    }
    const store = mockConfig();
    const cfg = store.config;
    if (typeof recipe.persona_id === "string") cfg.personas.default = recipe.persona_id;
    if (typeof recipe.theme === "string") cfg.ui.theme = recipe.theme;
    if (typeof recipe.model_id === "string" && recipe.model_id) cfg.models.default = recipe.model_id;
    if (recipe.sampling && typeof recipe.sampling === "object") {
      Object.assign(cfg.sampling, recipe.sampling);
    }
    if (recipe.rag && typeof recipe.rag === "object") {
      Object.assign(cfg.rag, recipe.rag);
    }
    store.generation += 1;
    mockConfigSave(store);
    return mockConfigDto();
  },
  async exportRecipe(name) {
    const cfg = mockConfig().config;
    const recipe = {
      schema_version: 1,
      name: name || "exported-recipe",
      persona_id: cfg.personas.default,
      theme: cfg.ui.theme,
      model_id: cfg.models.default,
      sampling: { ...cfg.sampling },
      rag: { ...cfg.rag },
    };
    return JSON.stringify(recipe, null, 2);
  },
  async importModel() {
    ensureMockModels();
    const dto: ModelDto = {
      id: "imported-mock-model",
      file_name: "imported/imported-mock-model.gguf",
      present: true,
      size_bytes: 0,
      verified: false,
      imported: true,
    };
    const current = ensureMockModels();
    if (!current.some((m) => m.id === dto.id)) mockModels = [...current, dto];
    return dto;
  },
  async importModelDialog() {
    return mockBackend.importModel();
  },
  async getConversationOverride(id) {
    const ov = mockOverrides.get(id);
    return ov ? cloneJson(ov) : null;
  },
  async setConversationOverride(id, override) {
    if (override) mockOverrides.set(id, cloneJson(override));
    else mockOverrides.delete(id);
    return override ? cloneJson(override) : null;
  },
};

const MOCK_MODELS: ModelDto[] = [
  { id: "qwen3.5-0.8b-chat", file_name: "Qwen3.5-0.8B-Q4_K_M.gguf", present: true, size_bytes: 532_517_120, verified: null },
  { id: "qwen3-embedding-0.6b", file_name: "Qwen3-Embedding-0.6B-Q8_0.gguf", present: true, size_bytes: 639_150_592, verified: null },
  { id: "qwen3-reranker-0.6b", file_name: "Qwen3-Reranker-0.6B-Q8_0.gguf", present: true, size_bytes: 639_150_752, verified: null },
  { id: "qwen3.5-2b-chat (judge, dev-only)", file_name: "Qwen3.5-2B-Q4_K_M.gguf", present: true, size_bytes: 1_280_835_840, verified: null },
];

