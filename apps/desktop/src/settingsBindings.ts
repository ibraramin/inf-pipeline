// P8 settings bindings registry: every config leaf (crates/config
// known_leaf_keys, 52 leaves) bound 1:1 to a control with its Inc2 tier.
// Tier honesty: `effective` = wired now; `stored` = saved+validated only,
// no functional claim; `not-effective` = saved for a future version;
// `headless` = shown read-only. Never present a tiered key as effective.

import type { ConfigShape } from "./types";

export type BindingTier = "effective" | "stored" | "not-effective" | "headless";
export type ReloadClass = "live" | "reload" | "restart";

export interface Binding {
  key: string;
  label: string;
  section: string;
  kind: "text" | "number" | "toggle" | "select" | "password" | "multiline" | "slider";
  options?: { value: string; label: string }[];
  min?: number;
  max?: number;
  step?: number;
  help: string;
  tier: BindingTier;
  reason?: string;
  reload: ReloadClass;
}

export const KEYBINDING_ACTIONS: { id: string; label: string; def: string }[] = [
  { id: "nav.chat", label: "Go to Chat", def: "Ctrl+1" },
  { id: "nav.documents", label: "Go to Documents", def: "Ctrl+2" },
  { id: "nav.inspector", label: "Go to Inspector", def: "Ctrl+3" },
  { id: "nav.settings", label: "Go to Settings", def: "Ctrl+4" },
  { id: "composer.focus", label: "Focus composer", def: "Ctrl+K" },
  { id: "chat.new", label: "New conversation", def: "Ctrl+N" },
  { id: "chat.stop", label: "Stop generation", def: "Esc" },
  { id: "chat.regenerate", label: "Regenerate last reply", def: "Ctrl+R" },
  { id: "docs.add", label: "Go to Documents (add files)", def: "Ctrl+O" },
];

export const DEFAULT_CONFIG: ConfigShape = {
  schema_version: 1,
  engine: { backend: "auto", threads: 0, context_size: 8192, kv_cache: "f16", mtp: false, seed: 42 },
  models: {
    default: "qwen3.5-0.8b-chat",
    models_dir: "models",
    overrides: {
      "qwen3.5-0.8b-chat": { context_size: 8192, backend: "auto" },
    },
  },
  sampling: { temperature: 0.7, top_p: 0.9, top_k: 40, min_p: 0.05, repetition_penalty: 1.05, max_tokens: 1024 },
  chat: {
    system_prompt: "You are a helpful, concise assistant. Cite sources with [n] when context is provided.",
    thinking: false,
    citations: true,
    stream: true,
  },
  personas: { dir: "personas", default: "default" },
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
    rerank: "auto",
    agentic_retry: false,
  },
  rerank: { model: "auto", top_n: 40 },
  ui: {
    theme: "dark",
    accent: "ink",
    density: "comfortable",
    font_size: 14,
    code_theme: "github-dark",
    reduce_motion: false,
    sidebar: "expanded",
    dev_mode: false,
    keybindings: {
      "chat.new": "Ctrl+N",
      "chat.stop": "Esc",
      "chat.regenerate": "Ctrl+R",
      "docs.add": "Ctrl+O",
    },
  },
  server: { enabled: false, bind: "127.0.0.1", port: 8765, auth_token: "" },
  updates: { channel: "stable", auto_check: false },
  privacy: { telemetry: false, log_level: "info" },
};

const sel = (...vs: string[]) => vs.map((v) => ({ value: v, label: v }));

export const SETTINGS_BINDINGS: Binding[] = [
  // Settings file (headless)
  { key: "schema_version", label: "Settings schema version", section: "Settings file", kind: "number", min: 1, max: 1, step: 1, help: "Configuration schema version, managed by app migrations.", tier: "headless", reason: "Headless only — read-only here; migrations are handled by the app.", reload: "restart" },
  // Engine & models
  { key: "engine.backend", label: "Engine backend", section: "Engine & models", kind: "select", options: sel("auto", "cpu", "gpu"), help: "Where inference runs. auto = CPU today (GPU measured slower, ADR 0017) unless the first-run profile chose GPU; pick GPU to force the wgpu backend.", tier: "effective", reload: "reload" },
  { key: "engine.threads", label: "Threads (0 = all cores)", section: "Engine & models", kind: "number", min: 0, step: 1, help: "CPU threads for the engine; 0 uses physical cores.", tier: "stored", reason: "Saved — applies after an engine reload.", reload: "reload" },
  { key: "engine.context_size", label: "Context size", section: "Engine & models", kind: "number", min: 2048, max: 32768, step: 256, help: "Context window length in tokens (2048–32768).", tier: "stored", reason: "Saved — applies after an engine reload.", reload: "reload" },
  { key: "engine.kv_cache", label: "KV cache type", section: "Engine & models", kind: "select", options: sel("f16", "q8"), help: "Precision of the key/value cache (f16 or q8).", tier: "stored", reason: "Saved — applies after an engine reload.", reload: "reload" },
  { key: "engine.mtp", label: "Speculative decoding (MTP)", section: "Engine & models", kind: "toggle", help: "Multi-token prediction / speculative decoding.", tier: "stored", reason: "Saved — applies after an engine reload.", reload: "reload" },
  { key: "engine.seed", label: "Random seed", section: "Engine & models", kind: "number", min: 0, step: 1, help: "Deterministic sampling seed for generation.", tier: "effective", reload: "live" },
  { key: "models.default", label: "Default chat model", section: "Engine & models", kind: "select", options: [], help: "Model used for chat when none is chosen per conversation.", tier: "effective", reload: "reload" },
  { key: "models.models_dir", label: "Models folder", section: "Engine & models", kind: "text", help: "Folder holding model files; relative paths resolve beside the settings file in portable mode.", tier: "stored", reason: "Saved — applies after a reload (portable-relative).", reload: "reload" },
  { key: "models.overrides", label: "Per-model overrides", section: "Engine & models", kind: "text", help: "Per-model engine overrides stored in the settings file.", tier: "stored", reason: "Stored in the settings file; not applied yet", reload: "reload" },
  // Sampling & chat
  { key: "sampling.temperature", label: "Temperature", section: "Sampling & chat", kind: "slider", min: 0, max: 2, step: 0.05, help: "Sampling randomness: lower is steadier, higher is wilder (0–2).", tier: "effective", reload: "live" },
  { key: "sampling.top_p", label: "Top P (nucleus)", section: "Sampling & chat", kind: "slider", min: 0, max: 1, step: 0.05, help: "Only sample from the smallest set of tokens whose probability sums to top_p (0–1).", tier: "effective", reload: "live" },
  { key: "sampling.top_k", label: "Top K", section: "Sampling & chat", kind: "number", min: 0, max: 200, step: 1, help: "Only sample from the k most likely tokens; 0 disables the cutoff.", tier: "effective", reload: "live" },
  { key: "sampling.min_p", label: "Min P", section: "Sampling & chat", kind: "slider", min: 0, max: 1, step: 0.01, help: "Drop tokens below min_p × the top token's probability (0–1).", tier: "effective", reload: "live" },
  { key: "sampling.repetition_penalty", label: "Repetition penalty", section: "Sampling & chat", kind: "slider", min: 1, max: 2, step: 0.05, help: "Penalise repeated tokens (1–2); 1.0 disables it.", tier: "not-effective", reason: "Not yet — engine sampler has no repetition penalty yet", reload: "live" },
  { key: "sampling.max_tokens", label: "Max tokens per reply", section: "Sampling & chat", kind: "number", min: 1, max: 8192, step: 64, help: "Maximum tokens generated per chat reply. Ask-mode answers use a fixed 512-token budget by design.", tier: "effective", reload: "live" },
  { key: "chat.system_prompt", label: "Fallback system prompt", section: "Sampling & chat", kind: "multiline", help: "Used when no persona applies; a persona's instructions take precedence.", tier: "effective", reload: "live" },
  { key: "chat.thinking", label: "Show thinking/reasoning", section: "Sampling & chat", kind: "toggle", help: "Show the model's reasoning channel separately, when one exists.", tier: "not-effective", reason: "Not yet — no reasoning channel yet (see P7 deferral)", reload: "live" },
  { key: "chat.citations", label: "Show citations", section: "Sampling & chat", kind: "toggle", help: "Surface mechanically checked source citations in document answers.", tier: "effective", reload: "live" },
  { key: "chat.stream", label: "Stream replies", section: "Sampling & chat", kind: "toggle", help: "Show tokens as they are generated instead of all at once.", tier: "effective", reload: "live" },
  // Personas
  { key: "personas.dir", label: "Personas folder", section: "Personas", kind: "text", help: "Folder holding persona JSON files.", tier: "effective", reload: "reload" },
  { key: "personas.default", label: "Default persona", section: "Personas", kind: "select", options: [], help: "Persona whose instructions apply to new chats by default.", tier: "effective", reload: "live" },
  // Retrieval
  { key: "rag.enabled", label: "Document search (RAG)", section: "Retrieval", kind: "toggle", help: "Retrieve passages from your documents for document questions.", tier: "effective", reload: "live" },
  { key: "rag.chunk_tokens", label: "Chunk size (tokens)", section: "Retrieval", kind: "number", min: 128, max: 1024, step: 16, help: "Tokens per document chunk when ingesting (128–1024).", tier: "not-effective", reason: "Not yet — applies to a future token chunker; documents added now use the current chunker", reload: "live" },
  { key: "rag.chunk_overlap", label: "Chunk overlap (tokens)", section: "Retrieval", kind: "number", min: 0, max: 512, step: 8, help: "Overlapping tokens between neighbouring chunks (0 to half the chunk size).", tier: "not-effective", reason: "Not yet — applies to a future token chunker; documents added now use the current chunker", reload: "live" },
  { key: "rag.contextual_prefixes", label: "Contextual prefixes", section: "Retrieval", kind: "toggle", help: "Prefix chunks with document context at ingest time.", tier: "not-effective", reason: "Not yet — always on in the current ingest", reload: "live" },
  { key: "rag.query_rewrites", label: "Query rewrites", section: "Retrieval", kind: "number", min: 0, max: 4, step: 1, help: "Extra rewritten/perspective queries per search (0–4) — also called query augmentation.", tier: "not-effective", reason: "Not yet — no desktop implementation yet", reload: "live" },
  { key: "rag.top_k", label: "Passages per answer (top K)", section: "Retrieval", kind: "number", min: 1, max: 20, step: 1, help: "How many passages retrieval returns (1–20).", tier: "effective", reload: "live" },
  { key: "rag.candidates", label: "Candidates before merging", section: "Retrieval", kind: "number", min: 10, max: 100, step: 1, help: "Candidate pool each ranking contributes before ranks are merged (10–100).", tier: "effective", reload: "live" },
  { key: "rag.rrf_k", label: "Merge ranking constant (RRF k)", section: "Retrieval", kind: "number", min: 1, max: 200, step: 1, help: "Reciprocal Rank Fusion constant smoothing the merged ranking; higher favours agreement. Explain: RRF k (rag.rrf_k).", tier: "effective", reload: "live" },
  { key: "rag.mmr_lambda", label: "Balance similar vs varied results (MMR lambda)", section: "Retrieval", kind: "slider", min: 0, max: 1, step: 0.05, help: "Maximal Marginal Relevance balance between relevance and diversity (0–1). Explain: MMR lambda (rag.mmr_lambda).", tier: "not-effective", reason: "Not yet — used by the CLI evaluator; desktop ranking doesn't use MMR yet", reload: "live" },
  { key: "rag.rerank", label: "Reranking mode", section: "Retrieval", kind: "select", options: sel("auto", "on", "off"), help: "Second-pass re-ordering of matches: auto (when the reranker model is present), on, or off.", tier: "effective", reload: "live" },
  { key: "rag.agentic_retry", label: "Agentic retry", section: "Retrieval", kind: "toggle", help: "Retry retrieval with a reframed query when no sources match.", tier: "not-effective", reason: "Not yet — no desktop implementation yet", reload: "live" },
  { key: "rerank.model", label: "Reranker model", section: "Retrieval", kind: "select", options: sel("auto", "qwen3-reranker-0.6b", "none"), help: "auto = pinned reranker when present; qwen3-reranker-0.6b = pinned; none disables reranking.", tier: "effective", reload: "reload" },
  { key: "rerank.top_n", label: "Reranked pool (top N)", section: "Retrieval", kind: "number", min: 10, max: 100, step: 1, help: "Candidates kept before final selection by top K (10–100).", tier: "effective", reload: "live" },
  // Appearance
  { key: "ui.theme", label: "Theme", section: "Appearance", kind: "select", options: sel("dark", "light", "amoled"), help: "Built-in theme, or a theme pack id from the packs below.", tier: "effective", reload: "live" },
  { key: "ui.accent", label: "Accent colour", section: "Appearance", kind: "select", options: sel("ink", "cyan", "violet", "sky", "amber", "emerald", "rose"), help: "Accent colour for sliders and highlights (buttons always stay ink; theme packs override it while active).", tier: "effective", reload: "live" },
  { key: "ui.density", label: "Density", section: "Appearance", kind: "select", options: sel("comfortable", "compact"), help: "Spacing density of the interface.", tier: "effective", reload: "live" },
  { key: "ui.font_size", label: "Font size (px)", section: "Appearance", kind: "slider", min: 9, max: 24, step: 1, help: "Base font size in pixels (9–24).", tier: "effective", reload: "live" },
  { key: "ui.code_theme", label: "Code theme", section: "Appearance", kind: "text", help: "Syntax highlighting theme for code blocks.", tier: "not-effective", reason: "Not yet — no syntax highlighting yet", reload: "live" },
  { key: "ui.reduce_motion", label: "Reduce motion", section: "Appearance", kind: "toggle", help: "Minimise animation and transitions.", tier: "effective", reload: "live" },
  { key: "ui.sidebar", label: "Sidebar", section: "Appearance", kind: "select", options: sel("expanded", "collapsed"), help: "Whether the sidebar starts expanded or collapsed.", tier: "effective", reload: "live" },
  // Keybindings (pattern leaf; rendered as the actions table)
  { key: "ui.keybindings", label: "Keybindings", section: "Keybindings", kind: "text", help: "Keyboard shortcuts by action (ui.keybindings.<action>).", tier: "effective", reload: "live" },
  // Dev mode
  { key: "ui.dev_mode", label: "Developer mode", section: "Dev mode", kind: "toggle", help: "Expose debug surfaces (effective retrieval values, debug bundle). Never enables telemetry.", tier: "effective", reload: "live" },
  // Server & privacy
  { key: "server.enabled", label: "Local server enabled", section: "Server & privacy", kind: "toggle", help: "Enable the local (loopback) server.", tier: "stored", reason: "Saved — the headless server reads its own flags/environment, not this file yet.", reload: "restart" },
  { key: "server.bind", label: "Server bind address", section: "Server & privacy", kind: "text", help: "Loopback only unless an auth token is set.", tier: "stored", reason: "Saved — the headless server reads its own flags/environment, not this file yet.", reload: "restart" },
  { key: "server.port", label: "Server port", section: "Server & privacy", kind: "number", min: 1024, max: 65535, step: 1, help: "Port for the local server (1024–65535).", tier: "stored", reason: "Saved — the headless server reads its own flags/environment, not this file yet.", reload: "restart" },
  { key: "server.auth_token", label: "Server auth token", section: "Server & privacy", kind: "password", help: "Bearer token; empty means loopback-only with no auth. Shown redacted in exports and debug bundles.", tier: "stored", reason: "Saved — the headless server reads its own flags/environment, not this file yet. Never included in a debug bundle.", reload: "restart" },
  { key: "updates.channel", label: "Update channel", section: "Server & privacy", kind: "select", options: sel("stable", "beta"), help: "stable or beta update channel.", tier: "stored", reason: "Saved — takes effect on next launch.", reload: "restart" },
  { key: "updates.auto_check", label: "Check for updates automatically", section: "Server & privacy", kind: "toggle", help: "Opt-in background update check; the only background request the app makes.", tier: "stored", reason: "Saved — no background request happens until update checking is wired.", reload: "live" },
  { key: "privacy.telemetry", label: "Telemetry", section: "Server & privacy", kind: "toggle", help: "Telemetry is not implemented and must remain false.", tier: "not-effective", reason: "Must remain false — telemetry is not implemented", reload: "live" },
  { key: "privacy.log_level", label: "Log level", section: "Server & privacy", kind: "select", options: sel("error", "warn", "info", "debug"), help: "Verbosity of local logs.", tier: "stored", reason: "Saved in the settings file.", reload: "live" },
];

/** Dotted lookup; `ui.keybindings.<action>` keeps the dotted action intact. */
export function getDotted(obj: unknown, key: string): unknown {
  if (obj == null || typeof obj !== "object") return undefined;
  if (key.startsWith("ui.keybindings.")) {
    const action = key.slice("ui.keybindings.".length);
    const ui = (obj as Record<string, unknown>).ui as Record<string, unknown> | undefined;
    const kb = ui?.keybindings as Record<string, string> | undefined;
    return kb?.[action];
  }
  let cur: unknown = obj;
  for (const part of key.split(".")) {
    if (cur == null || typeof cur !== "object") return undefined;
    cur = (cur as Record<string, unknown>)[part];
  }
  return cur;
}

/** Immutable dotted set (used by helpers/tests; the server round-trip is authoritative). */
export function setDottedImmutable<T extends object>(obj: T, key: string, value: unknown): T {
  const clone = JSON.parse(JSON.stringify(obj)) as Record<string, unknown>;
  if (key.startsWith("ui.keybindings.")) {
    const action = key.slice("ui.keybindings.".length);
    const ui = (clone.ui ?? {}) as Record<string, unknown>;
    const kb = (ui.keybindings ?? {}) as Record<string, unknown>;
    kb[action] = value;
    ui.keybindings = kb;
    clone.ui = ui;
    return clone as T;
  }
  const parts = key.split(".");
  let cur: Record<string, unknown> = clone;
  for (let i = 0; i < parts.length - 1; i++) {
    const next = cur[parts[i]];
    if (next == null || typeof next !== "object") cur[parts[i]] = {};
    cur = cur[parts[i]] as Record<string, unknown>;
  }
  cur[parts[parts.length - 1]] = value;
  return clone as T;
}

const MOD_ORDER = ["Ctrl", "Alt", "Shift"] as const;

function normalizeKeyName(key: string): string {
  if (key === "Escape") return "Esc";
  if (key === " ") return "Space";
  if (key.length === 1) return key.toUpperCase();
  return key;
}

/** Canonicalise a chord string: `shift+ctrl+n` -> `Ctrl+Shift+N`. */
export function parseChord(chord: string): string {
  const parts = chord.split("+").map((p) => p.trim()).filter(Boolean);
  if (parts.length === 0) return "";
  const mods = new Set<string>();
  let keyPart = "";
  for (const part of parts) {
    const lower = part.toLowerCase();
    if (lower === "ctrl" || lower === "control" || lower === "meta" || lower === "cmd" || lower === "command") mods.add("Ctrl");
    else if (lower === "alt" || lower === "option") mods.add("Alt");
    else if (lower === "shift") mods.add("Shift");
    else keyPart = part;
  }
  const ordered = MOD_ORDER.filter((m) => mods.has(m));
  const key = normalizeKeyName(keyPart);
  return [...ordered, key].filter(Boolean).join("+");
}

type ChordEvent = Pick<KeyboardEvent, "key" | "ctrlKey" | "altKey" | "shiftKey" | "metaKey">;

/** Build a canonical chord from a keydown; null for pure-modifier presses. */
export function chordFromEvent(e: ChordEvent): string | null {
  if (["Control", "Shift", "Alt", "Meta"].includes(e.key)) return null;
  const parts: string[] = [];
  if (e.ctrlKey || e.metaKey) parts.push("Ctrl");
  if (e.altKey) parts.push("Alt");
  if (e.shiftKey) parts.push("Shift");
  parts.push(normalizeKeyName(e.key));
  return parts.join("+");
}

export function chordMatches(e: ChordEvent, chord: string): boolean {
  const fromEvent = chordFromEvent(e);
  return fromEvent !== null && fromEvent === parseChord(chord);
}
