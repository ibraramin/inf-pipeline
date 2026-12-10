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

export interface ModelDto {
  id: string;
  file_name: string;
  present: boolean;
  size_bytes: number | null;
  verified: boolean | null;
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
}

export const ABSTAIN_REASON_LABELS: Record<string, string> = {
  no_sources: "No documents match closely enough (no sources retrieved).",
  low_relevance:
    "The closest passage is probably not about this (relevance gate) — the model was not asked, so nothing unsupported is shown as an answer.",
  no_valid_citations:
    "The model answered, but no sentence kept a mechanically checked quote, so it is not shown as supported.",
  model_abstained: "The model said it does not know from these sources.",
};
