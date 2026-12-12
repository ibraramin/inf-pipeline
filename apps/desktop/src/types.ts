// Wire types mirroring crates/server/src/bridge.rs serde DTOs and the
// Tauri command payloads in apps/desktop/src-tauri/src/lib.rs.

export type Role = "system" | "user" | "assistant";

export interface ChatMsg {
  role: string;
  content: string;
}

export type BridgeEvent =
  | { event: "token"; request_id: string; text: string }
  | { event: "done"; request_id: string; finish_reason: string }
  | { event: "error"; request_id: string; message: string }
  | {
      event: "progress";
      request_id: string;
      stage: string;
      message: string;
      percent: number | null;
    };

export interface DocumentDto {
  id: number;
  title: string;
  source_path: string;
  format: string;
  sha256: string;
  enabled: boolean;
  chunk_count: number;
}

export interface InspectorHitDto {
  chunk_id: number;
  document_id: number;
  breadcrumb: string;
  heading_path: string;
  text: string;
  rrf_score: number;
  fts_rank: number | null;
  vector_rank: number | null;
  vector_score: number | null;
  rerank_score: number | null;
}

export interface CitationDto {
  chunk_id: number;
  document_id: number;
  quote: string;
  breadcrumb: string;
  text: string;
}

export interface AnswerDto {
  outcome: "answered" | "abstained";
  text: string;
  citations: CitationDto[];
  dropped_sentences: number;
  abstain_reason: string | null;
}

/** Chat-capable = a .gguf file that is not a tokenizer/embedding/reranker
 *  sidecar. Frontend filter for chat model pickers; the Settings model
 *  manager table stays unfiltered. Imported user GGUFs pass (they are .gguf
 *  and carry no sidecar role words). Shape unchanged — filter only. */
export function isChatCapableModel(m: ModelDto): boolean {
  const file = m.file_name.toLowerCase();
  if (!file.endsWith(".gguf")) return false;
  const hay = `${m.id} ${m.file_name}`.toLowerCase();
  return !/(tokenizer|embedding|reranker)/.test(hay);
}

/** Display role for non-chat manifest entries in the model manager. */
export function modelRoleLabel(m: ModelDto): string | null {
  const hay = `${m.id} ${m.file_name}`.toLowerCase();
  if (hay.includes("tokenizer") || hay.endsWith(".json")) return "tokenizer";
  if (hay.includes("embedding")) return "embedding";
  if (hay.includes("reranker")) return "reranker";
  return null;
}

export interface ModelDto {
  id: string;
  file_name: string;
  present: boolean;
  size_bytes: number | null;
  verified: boolean | null;
  imported?: boolean;
}

/** Mirrors `DownloadEventDto` (serde camelCase) in state.rs: progress
 *  events plus exactly one terminal event (`done` or `error`). */
export interface DownloadEventDto {
  id: string;
  downloaded: number;
  total: number;
  done: boolean;
  error: string | null;
}

// -- P8 customization DTOs (mirror bridge.rs serde field casing exactly) --

export interface ModelOverrideShape {
  context_size?: number;
  backend?: string;
  threads?: number;
}

export interface EngineConfigShape {
  backend: string;
  threads: number;
  context_size: number;
  kv_cache: string;
  mtp: boolean;
  seed: number;
}

export interface ModelsConfigShape {
  default: string;
  models_dir: string;
  overrides: Record<string, ModelOverrideShape>;
}

export interface SamplingConfigShape {
  temperature: number;
  top_p: number;
  top_k: number;
  min_p: number;
  repetition_penalty: number;
  max_tokens: number;
}

export interface ChatConfigShape {
  system_prompt: string;
  thinking: boolean;
  citations: boolean;
  stream: boolean;
}

export interface PersonasConfigShape {
  dir: string;
  default: string;
}

export interface RagConfigShape {
  enabled: boolean;
  chunk_tokens: number;
  chunk_overlap: number;
  contextual_prefixes: boolean;
  query_rewrites: number;
  top_k: number;
  candidates: number;
  rrf_k: number;
  mmr_lambda: number;
  rerank: string;
  agentic_retry: boolean;
}

export interface RerankConfigShape {
  model: string;
  top_n: number;
}

export interface UiConfigShape {
  theme: string;
  accent: string;
  density: string;
  font_size: number;
  code_theme: string;
  reduce_motion: boolean;
  sidebar: string;
  dev_mode: boolean;
  keybindings: Record<string, string>;
}

export interface ServerConfigShape {
  enabled: boolean;
  bind: string;
  port: number;
  auth_token: string;
}

export interface UpdatesConfigShape {
  channel: string;
  auto_check: boolean;
}

export interface PrivacyConfigShape {
  telemetry: boolean;
  log_level: string;
}

export interface ConfigShape {
  schema_version: number;
  engine: EngineConfigShape;
  models: ModelsConfigShape;
  sampling: SamplingConfigShape;
  chat: ChatConfigShape;
  personas: PersonasConfigShape;
  rag: RagConfigShape;
  rerank: RerankConfigShape;
  ui: UiConfigShape;
  server: ServerConfigShape;
  updates: UpdatesConfigShape;
  privacy: PrivacyConfigShape;
}

export interface ConfigDto {
  config: ConfigShape;
  path: string;
  portable: boolean;
  diagnostics: string | null;
  generation: number;
}

export interface PersonaDto {
  id: string;
  name: string;
  system_prompt: string;
}

export interface ThemePackDto {
  id: string;
  name: string;
  tokens: Record<string, string>;
  css: string | null;
}

export interface PersonaListDto {
  personas: PersonaDto[];
  warnings: string[];
}

export interface ThemePackListDto {
  packs: ThemePackDto[];
  warnings: string[];
}

export interface RecipeListDto {
  recipes: Record<string, unknown>[];
  warnings: string[];
}

/** Mirrors `ConversationOverride` serde fields in src-tauri state.rs. */
export interface ConversationOverride {
  temperature?: number;
  top_p?: number;
  top_k?: number;
  min_p?: number;
  max_tokens?: number;
  persona_id?: string;
  rag_enabled?: boolean;
  rag_top_k?: number;
  rerank?: boolean;
}

export interface IngestOutcomeDto {
  status: "inserted" | "duplicate";
  document_id: number | null;
  title: string;
  chunks: number;
}

export interface ChunkPreviewDto {
  ordinal: number;
  heading_path: string;
  text: string;
}

export interface ConversationSummary {
  id: string;
  title: string;
  updated_at: number;
  message_count: number;
}

export interface UiMessage {
  id: number;
  role: Role;
  content: string;
  /// Generation failure text (rendered as a distinct error box, P7 panel).
  error?: string;
  citations?: CitationDto[];
  abstained?: boolean;
  abstainReason?: string | null;
  thinking?: string;
  stats?: string;
  streaming?: boolean;
  /** Frontend-only persistence tracking for truncate counts: explicit
   *  `false` = this UI bubble has no persisted backend row (error/streaming
   *  placeholder, or an append that failed). Undefined counts as persisted
   *  (loaded/legacy messages). Never sent to the backend. */
  persisted?: boolean;
}

export const ABSTAIN_REASON_LABELS: Record<string, string> = {
  no_sources: "No documents match closely enough (no sources retrieved).",
  low_relevance:
    "The closest passage is probably not about this (relevance gate) — the model was not asked, so nothing unsupported is shown as an answer.",
  no_valid_citations:
    "The model answered, but no sentence kept a mechanically checked quote, so it is not shown as supported.",
  model_abstained: "The model said it does not know from these sources.",
};
