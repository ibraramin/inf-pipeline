import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  Copy,
  Info,
  Download,
  GitBranch,
  Pencil,
  Plus,
  RotateCcw,
  SendHorizontal,
  Square,
} from "lucide-react";
import { backend } from "../bridge";
import { Markdown } from "./Markdown";
import {
  ABSTAIN_REASON_LABELS,
  type BridgeEvent,
  type ChatMsg,
  type CitationDto,
  type ConfigShape,
  type ConversationOverride,
  type PersonaDto,
  type UiMessage,
} from "../types";

interface MessageRow {
  id: number;
  role: string;
  content: string;
  citations_json?: string;
  abstained?: boolean;
}

function parseCitations(json: string | undefined): CitationDto[] {
  if (!json) return [];
  try {
    const v = JSON.parse(json) as CitationDto[];
    return Array.isArray(v) ? v : [];
  } catch {
    return [];
  }
}

interface Props {
  seedPrompt: string | null;
  onSeedConsumed: () => void;
  onShowSource: (c: CitationDto) => void;
  onShowInspector: () => void;
  personas?: PersonaDto[];
  personaId?: string;
  onPersonaChange?: (id: string) => void;
  config?: ConfigShape | null;
}

export function ChatView({
  seedPrompt,
  onSeedConsumed,
  onShowSource,
  onShowInspector,
  personas: personasProp,
  personaId,
  onPersonaChange,
  config,
}: Props) {
  const [messages, setMessages] = useState<UiMessage[]>([]);
  const [input, setInput] = useState("");
  const [mode, setMode] = useState<"chat" | "ask">("chat");
  const [streaming, setStreaming] = useState(false);
  const [persistError, setPersistError] = useState<string | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const composerRef = useRef<HTMLTextAreaElement>(null);
  const requestRef = useRef<string>("");
  // Mode the in-flight request started in: toggling the mode switch
  // mid-stream must not swap Stop<->Working (fresh-lane nitpick).
  const activeModeRef = useRef<"chat" | "ask">("chat");
  const conversationRef = useRef<string | null>(null);
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null);
  const [personas, setPersonas] = useState<PersonaDto[]>(personasProp ?? []);
  const [showOverrides, setShowOverrides] = useState(false);
  const [overrideForm, setOverrideForm] = useState({
    temperature: "",
    top_k: "",
    max_tokens: "",
    rag_enabled: "", // "" = global, "on", "off"
    rerank: "",
    persona_id: "",
  });
  const [overrideCount, setOverrideCount] = useState(0);
  const [overrideError, setOverrideError] = useState<string | null>(null);
  const nextId = useRef(1);

  const setActive = useCallback((id: string | null) => {
    conversationRef.current = id;
    setActiveConversationId(id);
  }, []);

  // Personas: use the prop when App supplies it, else fetch once.
  useEffect(() => {
    if (personasProp && personasProp.length > 0) setPersonas(personasProp);
  }, [personasProp]);
  useEffect(() => {
    if (personasProp && personasProp.length > 0) return;
    let alive = true;
    backend
      .listPersonas()
      .then((dto) => {
        if (alive) setPersonas(dto.personas);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [personasProp]);

  function applyOverrideToForm(ov: ConversationOverride | null) {
    setOverrideCount(ov ? Object.values(ov).filter((v) => v !== undefined).length : 0);
    setOverrideForm({
      temperature: ov?.temperature?.toString() ?? "",
      top_k: ov?.top_k?.toString() ?? "",
      max_tokens: ov?.max_tokens?.toString() ?? "",
      rag_enabled: ov?.rag_enabled === undefined ? "" : ov.rag_enabled ? "on" : "off",
      rerank: ov?.rerank === undefined ? "" : ov.rerank ? "on" : "off",
      persona_id: ov?.persona_id ?? "",
    });
  }

  // Load this conversation's overrides whenever the active conversation changes.
  useEffect(() => {
    let alive = true;
    if (!activeConversationId) {
      applyOverrideToForm(null);
      return;
    }
    backend
      .getConversationOverride(activeConversationId)
      .then((ov) => {
        if (alive) applyOverrideToForm(ov);
      })
      .catch(() => {
        if (alive) applyOverrideToForm(null);
      });
    return () => {
      alive = false;
    };
  }, [activeConversationId]);

  async function saveOverrides() {
    if (!activeConversationId) return;
    setOverrideError(null);
    const ov: ConversationOverride = {};
    const num = (label: string, raw: string): number | undefined => {
      if (raw.trim() === "") return undefined;
      const n = Number(raw);
      if (!Number.isFinite(n)) throw new Error(`${label} must be a number`);
      return n;
    };
    try {
      const temperature = num("Temperature", overrideForm.temperature);
      if (temperature !== undefined) ov.temperature = temperature;
      const topK = num("Top K", overrideForm.top_k);
      if (topK !== undefined) ov.top_k = topK;
      const maxTokens = num("Max tokens", overrideForm.max_tokens);
      if (maxTokens !== undefined) ov.max_tokens = Math.trunc(maxTokens);
      if (overrideForm.rag_enabled) ov.rag_enabled = overrideForm.rag_enabled === "on";
      if (overrideForm.rerank) ov.rerank = overrideForm.rerank === "on";
      if (overrideForm.persona_id) ov.persona_id = overrideForm.persona_id;
      const saved = await backend.setConversationOverride(
        activeConversationId,
        Object.keys(ov).length > 0 ? ov : null,
      );
      applyOverrideToForm(saved);
    } catch (e) {
      setOverrideError(String(e instanceof Error ? e.message : e));
    }
  }

  async function clearOverrides() {
    if (!activeConversationId) return;
    setOverrideError(null);
    try {
      await backend.setConversationOverride(activeConversationId, null);
      applyOverrideToForm(null);
    } catch (e) {
      setOverrideError(String(e instanceof Error ? e.message : e));
    }
  }

  const scrollDown = useCallback(() => {
    const el = scrollRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, []);

  useEffect(scrollDown, [messages, scrollDown]);

  // Load the most recent conversation (Tauri) or the mock welcome thread.
  useEffect(() => {
    let alive = true;
    (async () => {
      try {
        const convs = await backend.listConversations();
        if (!alive) return;
        if (convs.length === 0) return;
        const id = convs[0].id;
        setActive(id);
        const rows = (await backend.loadConversation(id)) as MessageRow[];
        if (!alive || rows.length === 0) return;
        // Mock loadConversation returns a one-row thread; that is enough to
        // show the persisted shape without inventing a transcript.
        setMessages(
          rows.map((r) => ({
            id: nextId.current++,
            role: (r.role === "assistant" ? "assistant" : "user") as UiMessage["role"],
            content: r.content,
            citations: parseCitations(r.citations_json),
            abstained: r.abstained === true,
          })),
        );
      } catch {
        /* fresh install: empty thread is correct */
      }
    })();
    return () => {
      alive = false;
    };
  }, []);

  useEffect(() => {
    const focus = () => composerRef.current?.focus();
    window.addEventListener("inf:focus-composer", focus);
    return () => window.removeEventListener("inf:focus-composer", focus);
  }, []);

  // Keybinding actions dispatched from App (config-driven chords).
  useEffect(() => {
    const onNew = () => {
      setMessages([]);
      setActive(null);
      setInput("");
    };
    const onStop = () => {
      void (async () => {
        try {
          await backend.cancelChat(requestRef.current);
        } catch {
          /* already finished */
        }
      })();
    };
    const onRegenerate = () => {
      const idx = [...messages].map((m) => m.role).lastIndexOf("user");
      if (idx < 0 || streaming) return;
      void send(messages.slice(0, idx + 1), true);
    };
    window.addEventListener("inf:new-chat", onNew);
    window.addEventListener("inf:stop-generation", onStop);
    window.addEventListener("inf:regenerate", onRegenerate);
    return () => {
      window.removeEventListener("inf:new-chat", onNew);
      window.removeEventListener("inf:stop-generation", onStop);
      window.removeEventListener("inf:regenerate", onRegenerate);
    };
    // Re-subscribe when the thread/streaming state changes so the
    // regenerate handler never acts on a stale closure.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [setActive, messages, streaming]);

  useEffect(() => {
    if (seedPrompt !== null) {
      setInput(seedPrompt);
      setMode("ask");
      onSeedConsumed();
      composerRef.current?.focus();
    }
  }, [seedPrompt, onSeedConsumed]);

  async function ensureConversation(title: string): Promise<string | null> {
    try {
      if (!conversationRef.current) {
        conversationRef.current = await backend.createConversation(title);
        setActiveConversationId(conversationRef.current);
      }
      return conversationRef.current;
    } catch (e) {
      setPersistError(`Could not create a conversation to save into: ${String(e)}`);
      return null;
    }
  }

  async function persist(msg: UiMessage) {
    const conv = conversationRef.current;
    if (!conv) return;
    try {
      await backend.appendMessage(
        conv,
        msg.role,
        msg.content,
        JSON.stringify(msg.citations ?? []),
        msg.abstained ?? false,
      );
      setPersistError(null);
    } catch (e) {
      // Never lose a message silently (panel R1 #5): surface it in the UI.
      setPersistError(`Could not save a message: ${String(e)}`);
    }
  }

  async function runAsk(query: string) {
    // Ask consumes the conversation-effective config backend-side; no
    // caller limit/rerank is sent from here (the inspector sends explicit
    // values to inspect_search instead).
    const answer = await backend.ask(query, null, null, conversationRef.current ?? null);
    const assistant: UiMessage =
      answer.outcome === "answered"
        ? {
            id: nextId.current++,
            role: "assistant",
            content: answer.text,
            citations: answer.citations,
            stats:
              answer.dropped_sentences > 0
                ? `${answer.dropped_sentences} unsupported sentence(s) dropped by quote validation`
                : "Citations mechanically checked against sources",
          }
        : {
            id: nextId.current++,
            role: "assistant",
            content: "",
            abstained: true,
            abstainReason: answer.abstain_reason,
          };
    setMessages((m) => [...m, assistant]);
    // The user message is persisted by send() BEFORE the ask runs, so a
    // failed ask never loses the question (fresh-lane note).
    await persist(assistant);
  }

  async function send(history: UiMessage[], skipUserAppend = false) {
    const lastUser = [...history].reverse().find((m) => m.role === "user");
    if (!lastUser || streaming) return;
    const userMsg = skipUserAppend ? lastUser : history[history.length - 1];
    // Regenerate (skipUserAppend): truncate to the history ending at the
    // last user message so the old answer is replaced, not duplicated.
    setMessages(history);
    activeModeRef.current = mode;
    await ensureConversation(lastUser.content.slice(0, 48));
    if (!skipUserAppend) await persist(userMsg);

    if (mode === "ask") {
      setStreaming(true);
      try {
        await runAsk(lastUser.content);
      } catch (e) {
        setMessages((m) => [
          ...m,
          {
            id: nextId.current++,
            role: "assistant",
            content: `Document question failed: ${String(e)}. Check that documents are ingested (Documents tab) and models are present (Settings).`,
          },
        ]);
      } finally {
        setStreaming(false);
      }
      return;
    }

    const assistantId = nextId.current++;
    setMessages((m) => [
      ...m,
      { id: assistantId, role: "assistant", content: "", streaming: true },
    ]);
    const requestId = `req-${Date.now()}`;
    requestRef.current = requestId;
    setStreaming(true);
    const started = performance.now();
    let tokens = 0;
    // Locals mirror the streamed result so persistence happens AFTER the
    // stream resolves — never inside a setMessages updater, which React
    // may invoke twice (panel R1 #4).
    let accumulated = "";
    let doneStats: string | undefined;
    let errorText: string | undefined;
    // userMsg already persisted by send() above (both modes).
    const chatHistory: ChatMsg[] = history.map((m) => ({
      role: m.role,
      content: m.content || "I don't know.",
    }));
    const onEvent = (e: BridgeEvent) => {
      if (e.event === "token") {
        tokens += 1;
        accumulated += e.text;
        setMessages((m) =>
          m.map((msg) =>
            msg.id === assistantId ? { ...msg, content: msg.content + e.text } : msg,
          ),
        );
      } else if (e.event === "done") {
        const secs = Math.max((performance.now() - started) / 1000, 0.001);
        const rate = tokens > 0 ? ` · ≈${((tokens / secs) as number).toFixed(1)} tok/s (client-measured)` : "";
        doneStats = `${tokens} token events · ${secs.toFixed(1)} s${rate}${e.finish_reason !== "stop" ? ` · finished: ${e.finish_reason}` : ""}`;
        setMessages((m) =>
          m.map((msg) =>
            msg.id === assistantId
              ? { ...msg, streaming: false, stats: doneStats }
              : msg,
          ),
        );
      } else if (e.event === "error") {
        errorText = e.message;
        setMessages((m) =>
          m.map((msg) =>
            msg.id === assistantId ? { ...msg, streaming: false, error: e.message } : msg,
          ),
        );
      }
    };
    try {
      // null maxTokens: follow effective config (sampling.max_tokens incl.
      // per-conversation override) backend-side; ask keeps its fixed 512.
      await backend.chatStream(requestId, chatHistory, null, onEvent, conversationRef.current ?? undefined);
    } catch (e) {
      errorText = `Could not start generation: ${String(e)}. Is the bundled model present and verified? See Settings.`;
      setMessages((m) =>
        m.map((msg) =>
          msg.id === assistantId
            ? { ...msg, streaming: false, error: errorText }
            : msg,
        ),
      );
    } finally {
      setStreaming(false);
    }
    // Only persist a non-empty answer row: an error-only turn would
    // otherwise store an empty assistant message (error/stats are not
    // persisted fields — accepted residual, fresh-lane note).
    if (accumulated) {
      await persist({
        id: assistantId,
        role: "assistant",
        content: accumulated,
        error: errorText,
        stats: doneStats,
      });
    }
  }

  function handleSubmit() {
    const text = input.trim();
    if (!text || streaming) return;
    const userMsg: UiMessage = { id: nextId.current++, role: "user", content: text };
    setInput("");
    void send([...messages, userMsg]);
  }

  async function stop() {
    try {
      await backend.cancelChat(requestRef.current);
    } catch {
      /* already finished */
    }
  }

  function regenerate() {
    const idx = [...messages].map((m) => m.role).lastIndexOf("user");
    if (idx < 0 || streaming) return;
    void send(messages.slice(0, idx + 1), true);
  }

  function editAndResend(msg: UiMessage) {
    const idx = messages.findIndex((m) => m.id === msg.id);
    if (idx < 0 || streaming) return;
    setInput(msg.content);
    setMessages(messages.slice(0, idx));
    composerRef.current?.focus();
  }

  async function branch() {
    try {
      const id = await backend.createConversation("Branch");
      setActive(id);
      for (const m of messages) {
        await backend.appendMessage(id, m.role, m.content, JSON.stringify(m.citations ?? []), m.abstained ?? false);
      }
    } catch {
      /* preview */
    }
  }

  function exportChat() {
    const text = messages
      .map((m) => `## ${m.role}\n\n${m.content || "(abstained)"}`)
      .join("\n\n");
    const blob = new Blob([`# Inf-Pipeline chat export\n\n${text}\n`], { type: "text/markdown" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "inf-chat-export.md";
    a.click();
    URL.revokeObjectURL(url);
  }

  function newChat() {
    setMessages([]);
    setActive(null);
    setInput("");
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="flex flex-wrap items-center gap-2 border-b border-zinc-200 px-4 py-2 dark:border-zinc-800">
        <button
          onClick={newChat}
          className="flex items-center gap-1.5 rounded-lg border border-zinc-300 px-2.5 py-1.5 text-xs font-medium dark:border-zinc-700"
        >
          <Plus size={14} /> New chat
        </button>
        <label className="flex items-center gap-1.5 text-xs text-zinc-600 dark:text-zinc-300">
          Persona
          <select
            value={personaId ?? config?.personas.default ?? "default"}
            onChange={(e) => {
              const id = e.target.value;
              if (onPersonaChange) onPersonaChange(id);
              else void backend.setConfigKey("personas.default", id).catch(() => {});
            }}
            className="rounded-lg border border-zinc-300 bg-white px-2 py-1.5 text-xs dark:border-zinc-700 dark:bg-zinc-900"
            aria-label="Persona"
          >
            {personas.map((p) => (
              <option key={p.id} value={p.id}>{p.name}</option>
            ))}
            {(personaId ?? config?.personas.default) &&
              !personas.some((p) => p.id === (personaId ?? config?.personas.default)) && (
                <option value={personaId ?? config?.personas.default}>{personaId ?? config?.personas.default}</option>
              )}
          </select>
        </label>
        <button
          onClick={() => setShowOverrides((s) => !s)}
          className="flex items-center gap-1.5 rounded-lg border border-zinc-300 px-2.5 py-1.5 text-xs font-medium dark:border-zinc-700"
          title="Per-conversation overrides — changes apply only to this conversation"
        >
          This conversation
          {overrideCount > 0 && (
            <span className="rounded-full bg-sky-600 px-1.5 py-0.5 text-[10px] font-semibold text-white">{overrideCount}</span>
          )}
        </button>
        <div className="flex rounded-lg border border-zinc-300 p-0.5 dark:border-zinc-700" role="radiogroup" aria-label="Answer mode">
          <button
            role="radio"
            aria-checked={mode === "chat"}
            onClick={() => setMode("chat")}
            className={`rounded-md px-2.5 py-1 text-xs font-medium ${mode === "chat" ? "bg-sky-600 text-white" : ""}`}
          >
            Chat
          </button>
          <button
            role="radio"
            aria-checked={mode === "ask"}
            onClick={() => setMode("ask")}
            className={`rounded-md px-2.5 py-1 text-xs font-medium ${mode === "ask" ? "bg-sky-600 text-white" : ""}`}
          >
            Ask my documents
          </button>
        </div>
        {mode === "ask" && (
          <span
            className="text-xs text-zinc-500 dark:text-zinc-400"
            title="Reranking is a second pass that re-orders the best matches"
          >
            Rerank follows Settings — or “This conversation” overrides
          </span>
        )}
        <span className="ml-auto flex gap-1">
          <button onClick={exportChat} title="Export chat as Markdown" className="rounded-md p-1.5 text-zinc-600 hover:bg-zinc-100 dark:text-zinc-300 dark:hover:bg-zinc-800">
            <Download size={16} />
          </button>
          <button onClick={() => void branch()} title="Branch: copy this thread" className="rounded-md p-1.5 text-zinc-600 hover:bg-zinc-100 dark:text-zinc-300 dark:hover:bg-zinc-800">
            <GitBranch size={16} />
          </button>
        </span>
      </div>

      {showOverrides && (
        <div className="border-b border-zinc-200 px-4 py-3 dark:border-zinc-800">
          <div className="mx-auto max-w-3xl">
            <div className="text-sm font-semibold">This conversation</div>
            <p className="mt-0.5 text-xs text-zinc-600 dark:text-zinc-400">
              Changes here apply only to this conversation. Blank / “Global” means use the Settings value.
            </p>
            {!activeConversationId && (
              <p className="mt-1 text-xs text-zinc-500">Start a conversation first</p>
            )}
            {overrideError && <p role="alert" className="mt-2 text-xs text-red-700 dark:text-red-300">{overrideError}</p>}
            <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
              <label className="text-xs font-medium text-zinc-500 uppercase">
                Temperature <span className="normal-case text-zinc-400">(global: {config?.sampling.temperature ?? "—"})</span>
                <input type="number" step="0.1" min="0" max="2" disabled={!activeConversationId} value={overrideForm.temperature} onChange={(e) => setOverrideForm((f) => ({ ...f, temperature: e.target.value }))} placeholder="Global" className="mt-1 w-full rounded-lg border border-zinc-300 bg-white px-2 py-1.5 text-sm normal-case dark:border-zinc-700 dark:bg-zinc-900" />
              </label>
              <label className="text-xs font-medium text-zinc-500 uppercase">
                Top K <span className="normal-case text-zinc-400">(global: {config?.sampling.top_k ?? "—"})</span>
                <input type="number" step="1" min="0" disabled={!activeConversationId} value={overrideForm.top_k} onChange={(e) => setOverrideForm((f) => ({ ...f, top_k: e.target.value }))} placeholder="Global" className="mt-1 w-full rounded-lg border border-zinc-300 bg-white px-2 py-1.5 text-sm normal-case dark:border-zinc-700 dark:bg-zinc-900" />
              </label>
              <label className="text-xs font-medium text-zinc-500 uppercase">
                Max tokens <span className="normal-case text-zinc-400">(global: {config?.sampling.max_tokens ?? "—"})</span>
                <input type="number" step="1" min="1" disabled={!activeConversationId} value={overrideForm.max_tokens} onChange={(e) => setOverrideForm((f) => ({ ...f, max_tokens: e.target.value }))} placeholder="Global" className="mt-1 w-full rounded-lg border border-zinc-300 bg-white px-2 py-1.5 text-sm normal-case dark:border-zinc-700 dark:bg-zinc-900" />
              </label>
              <label className="text-xs font-medium text-zinc-500 uppercase">
                Persona <span className="normal-case text-zinc-400">(global: {config?.personas.default ?? "—"})</span>
                <select disabled={!activeConversationId} value={overrideForm.persona_id} onChange={(e) => setOverrideForm((f) => ({ ...f, persona_id: e.target.value }))} className="mt-1 w-full rounded-lg border border-zinc-300 bg-white px-2 py-1.5 text-sm normal-case dark:border-zinc-700 dark:bg-zinc-900">
                  <option value="">Global default</option>
                  {personas.map((p) => (
                    <option key={p.id} value={p.id}>{p.name}</option>
                  ))}
                </select>
              </label>
              <label className="text-xs font-medium text-zinc-500 uppercase">
                Use documents (RAG) <span className="normal-case text-zinc-400">(global: {config ? String(config.rag.enabled) : "—"})</span>
                <select disabled={!activeConversationId} value={overrideForm.rag_enabled} onChange={(e) => setOverrideForm((f) => ({ ...f, rag_enabled: e.target.value }))} className="mt-1 w-full rounded-lg border border-zinc-300 bg-white px-2 py-1.5 text-sm normal-case dark:border-zinc-700 dark:bg-zinc-900">
                  <option value="">Global</option>
                  <option value="on">On</option>
                  <option value="off">Off</option>
                </select>
              </label>
              <label className="text-xs font-medium text-zinc-500 uppercase">
                Rerank <span className="normal-case text-zinc-400">(global: {config?.rag.rerank ?? "—"})</span>
                <select disabled={!activeConversationId} value={overrideForm.rerank} onChange={(e) => setOverrideForm((f) => ({ ...f, rerank: e.target.value }))} className="mt-1 w-full rounded-lg border border-zinc-300 bg-white px-2 py-1.5 text-sm normal-case dark:border-zinc-700 dark:bg-zinc-900">
                  <option value="">Global</option>
                  <option value="on">On</option>
                  <option value="off">Off</option>
                </select>
              </label>
            </div>
            <div className="mt-3 flex gap-2">
              <button onClick={() => void saveOverrides()} disabled={!activeConversationId} className="rounded-lg bg-sky-600 px-3 py-1.5 text-sm font-medium text-white disabled:opacity-50">Save for this conversation</button>
              <button onClick={() => void clearOverrides()} disabled={!activeConversationId} className="rounded-lg border border-zinc-300 px-3 py-1.5 text-sm dark:border-zinc-700 disabled:opacity-50">Use global values (clear all)</button>
            </div>
          </div>
        </div>
      )}

      {persistError && (
        <div
          role="alert"
          className="flex items-center justify-between gap-3 border-b border-red-200 bg-red-50 px-4 py-2 text-xs text-red-900 dark:border-red-900/70 dark:bg-red-950/60 dark:text-red-200"
        >
          <span>{persistError} The thread still shows above, but it may not survive a restart.</span>
          <button onClick={() => setPersistError(null)} className="shrink-0 rounded px-1.5 py-0.5 font-medium hover:bg-red-100 dark:hover:bg-red-900">
            Dismiss
          </button>
        </div>
      )}

      <div ref={scrollRef} className="chat-scroll min-h-0 flex-1 overflow-y-auto px-4 py-4">
        <div className="mx-auto max-w-3xl space-y-4">
          {messages.length === 0 && (
            <div className="flex min-h-[55vh] flex-col items-center justify-center py-10 text-center">
              <h2 className="text-xl font-semibold">Inf-Pipeline</h2>
              <p className="mt-2 text-sm text-zinc-600 dark:text-zinc-300">
                Ask anything — answers can cite your documents.
              </p>
              <div className="mt-5 flex flex-wrap justify-center gap-2">
                {["What is Rust?", "Summarize my documents", "Write a haiku about autumn"].map((s) => (
                  <button
                    key={s}
                    onClick={() => {
                      setInput(s);
                      composerRef.current?.focus();
                    }}
                    className="rounded-full border border-zinc-300 bg-white px-3 py-1.5 text-sm text-zinc-700 hover:border-sky-500 hover:text-sky-700 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-200 dark:hover:text-sky-300"
                  >
                    {s}
                  </button>
                ))}
              </div>
              <button
                onClick={onShowInspector}
                className="mt-4 text-xs text-zinc-500 underline hover:text-zinc-700 dark:text-zinc-400 dark:hover:text-zinc-200"
              >
                Show what the model saw
              </button>
            </div>
          )}

          {messages.map((m) => (
            <div key={m.id} className={m.role === "user" ? "flex justify-end" : "flex justify-start"}>
              <div
                className={
                  m.role === "user"
                    ? "max-w-[85%] rounded-2xl bg-sky-600 px-4 py-2.5 text-sm text-white"
                    : "w-full max-w-[92%] rounded-2xl border border-zinc-200 bg-white px-4 py-3 dark:border-zinc-800 dark:bg-zinc-900"
                }
              >
                {m.role === "assistant" && m.abstained ? (
                  <div className="flex gap-2 text-sm">
                    <Info size={17} className="mt-0.5 shrink-0 text-sky-600" />
                    <div>
                      <div className="font-medium">No supported answer</div>
                      <p className="mt-0.5 text-zinc-600 dark:text-zinc-300">
                        {ABSTAIN_REASON_LABELS[m.abstainReason ?? ""] ??
                          "The sources do not support an answer."}{" "}
                        Add a document, or rephrase the question.
                      </p>
                    </div>
                  </div>
                ) : m.role === "assistant" ? (
                  <>
                    {/* Thinking blocks are DEFERRED in P7 (recorded in CHANGELOG):
                        the engine's GenEvent has no reasoning channel, so
                        `thinking` is never populated yet. This collapsed-by-
                        default block renders it once that event exists. */}
                    {m.thinking && (
                      <details className="mb-2 rounded-lg bg-zinc-50 p-2 dark:bg-zinc-800/60">
                        <summary className="cursor-pointer text-xs font-medium text-zinc-500">
                          Reasoning (model text, verbatim)
                        </summary>
                        <p className="mt-1 text-xs whitespace-pre-wrap text-zinc-600 dark:text-zinc-300">{m.thinking}</p>
                      </details>
                    )}
                    {m.content ? (
                      <Markdown text={m.content} />
                    ) : (
                      <span className="text-sm text-zinc-400">{m.streaming ? "Generating…" : ""}</span>
                    )}
                    {m.streaming && <span className="ml-1 inline-block h-3 w-2 animate-pulse bg-sky-500 align-middle" aria-hidden />}
                  </>
                ) : (
                  <span className="whitespace-pre-wrap">{m.content}</span>
                )}

                {m.citations && m.citations.length > 0 && (
                  <div className="mt-2 flex flex-wrap items-center gap-1.5">
                    <span className="text-xs text-zinc-500">Sources:</span>
                    {m.citations.map((c, i) => (
                      <button
                        key={`${c.chunk_id}-${i}`}
                        onClick={() => onShowSource(c)}
                        title={`${c.breadcrumb} — “${c.quote}”`}
                        className="rounded-full bg-sky-600 px-2 py-0.5 text-xs font-medium text-white hover:bg-sky-500"
                      >
                        [{c.chunk_id}] {c.breadcrumb}
                      </button>
                    ))}
                  </div>
                )}

                {m.error && (
                  <div className="mt-2 flex gap-2 rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-900 dark:border-red-900/70 dark:bg-red-950/60 dark:text-red-200">
                    <AlertCircle size={17} className="mt-0.5 shrink-0 text-red-600 dark:text-red-400" />
                    <div>
                      <div className="font-medium">Generation failed</div>
                      <p className="mt-0.5">{m.error}</p>
                      <p className="mt-0.5 text-xs">
                        Check the model in Settings, then use Try again below.
                      </p>
                    </div>
                  </div>
                )}

                {m.stats && !m.streaming && (
                  <div className="mt-2 text-xs text-zinc-400">{m.stats}</div>
                )}

                {!m.streaming && (
                  <div
                    className={`mt-1.5 flex gap-1 ${
                      m.role === "user" ? "text-white/90" : "text-zinc-500 dark:text-zinc-400"
                    }`}
                  >
                    <button
                      onClick={() => void navigator.clipboard.writeText(m.content)}
                      title="Copy message"
                      className={
                        m.role === "user"
                          ? "rounded p-1 hover:bg-white/25"
                          : "rounded p-1 hover:bg-zinc-100 hover:text-zinc-700 dark:hover:bg-zinc-800 dark:hover:text-zinc-200"
                      }
                    >
                      <Copy size={13} />
                    </button>
                    {m.role === "user" && (
                      <button
                        onClick={() => editAndResend(m)}
                        title="Edit and resend (replaces from here)"
                        className="rounded p-1 hover:bg-white/25"
                      >
                        <Pencil size={13} />
                      </button>
                    )}
                    {m.role === "assistant" &&
                      messages[messages.length - 1].id === m.id &&
                      messages.some((x) => x.role === "user") && (
                        <button
                          onClick={regenerate}
                          title="Regenerate last answer"
                          className={
                            m.error
                              ? "flex items-center gap-1 rounded-md bg-sky-600 px-2 py-1 text-xs font-medium text-white"
                              : "rounded p-1 hover:bg-zinc-100 hover:text-zinc-700 dark:hover:bg-zinc-800"
                          }
                        >
                          <RotateCcw size={13} />
                          {m.error ? "Try again" : null}
                        </button>
                      )}
                  </div>
                )}
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="border-t border-zinc-200 px-4 py-3 dark:border-zinc-800">
        <form
          className="mx-auto flex max-w-3xl items-stretch gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            handleSubmit();
          }}
        >
          <label className="sr-only" htmlFor="composer">Message</label>
          <textarea
            id="composer"
            ref={composerRef}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                handleSubmit();
              }
            }}
            rows={2}
            placeholder={
              mode === "ask"
                ? "Ask a question over your documents… (Enter to send)"
                : "Message the local model… (Enter to send, Shift+Enter for a new line)"
            }
            className="flex-1 resize-none rounded-xl border border-zinc-300 bg-white px-3 py-2 text-sm dark:border-zinc-700 dark:bg-zinc-900"
          />
          {streaming && activeModeRef.current === "ask" ? (
            // Ask runs to completion in P7 (no cancel flag on that path) —
            // label it honestly instead of showing a Stop that does nothing
            // (panel R1 #2).
            <button
              type="button"
              disabled
              title="Document questions run to completion and cannot be cancelled yet"
              className="flex items-center gap-1.5 self-stretch rounded-xl bg-zinc-300 px-3 py-2 text-sm font-medium text-zinc-700 dark:bg-zinc-700 dark:text-zinc-200"
            >
              Working…
            </button>
          ) : streaming ? (
            <button
              type="button"
              onClick={() => void stop()}
              className="flex items-center gap-1.5 self-stretch rounded-xl bg-red-600 px-3 py-2 text-sm font-medium text-white"
            >
              <Square size={15} /> Stop
            </button>
          ) : (
            <button
              type="submit"
              aria-disabled={!input.trim()}
              className="flex items-center gap-1.5 self-stretch rounded-xl bg-sky-600 px-3 py-2 text-sm font-medium text-white hover:bg-sky-500"
            >
              <SendHorizontal size={15} /> Send
            </button>
          )}
        </form>
      </div>
    </div>
  );
}
