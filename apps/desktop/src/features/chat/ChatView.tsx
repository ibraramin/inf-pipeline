import { useCallback, useEffect, useRef, useState } from "react";
import { Download, GitBranch } from "lucide-react";
import { backend } from "../../bridge";
import { Btn } from "../../components/ui";
import { Composer } from "./Composer";
import { MessageList } from "./MessageList";
import {
  isChatCapableModel,
  type BridgeEvent,
  type ChatMsg,
  type CitationDto,
  type ConfigShape,
  type ConversationOverride,
  type ModelDto,
  type PersonaDto,
  type UiMessage,
} from "../../types";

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

export interface ChatIntent {
  nonce: number;
}

interface Props {
  /** Inspector "Ask in chat" seed (ask mode), consumed via onSeedConsumed. */
  seedPrompt: string | null;
  onSeedConsumed: () => void;
  onShowSource: (c: CitationDto) => void;
  onShowInspector: () => void;
  personas?: PersonaDto[];
  personaId?: string;
  onPersonaChange?: (id: string) => void;
  config?: ConfigShape | null;
  onOpenDocuments?: () => void;
  onModelChange?: (id: string) => void;
  /** Cross-view intents from App state, consumed once each (no window
   *  events): history load, new chat, tutorial seed, keybinding actions. */
  loadRequest?: { id: string; nonce: number } | null;
  onLoadConsumed?: () => void;
  newChatNonce?: number;
  onNewChatConsumed?: (nonce: number) => void;
  tutorialSeed?: { prompt: string; nonce: number } | null;
  onTutorialSeedConsumed?: () => void;
  focusNonce?: number;
  stopNonce?: number;
  regenerateNonce?: number;
  onActiveConversation?: (id: string | null) => void;
  onConversationsChanged?: () => void;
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
  onOpenDocuments,
  onModelChange,
  loadRequest,
  onLoadConsumed,
  newChatNonce = 0,
  onNewChatConsumed,
  tutorialSeed,
  onTutorialSeedConsumed,
  focusNonce = 0,
  stopNonce = 0,
  regenerateNonce = 0,
  onActiveConversation,
  onConversationsChanged,
}: Props) {
  const [messages, setMessages] = useState<UiMessage[]>([]);
  const [input, setInput] = useState("");
  const [mode, setMode] = useState<"chat" | "ask">("chat");
  const [streaming, setStreaming] = useState(false);
  const [persistError, setPersistError] = useState<string | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const composerRef = useRef<HTMLTextAreaElement>(null);
  const requestRef = useRef<string>("");
  const activeModeRef = useRef<"chat" | "ask">("chat");
  const conversationRef = useRef<string | null>(null);
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null);
  const [personas, setPersonas] = useState<PersonaDto[]>(personasProp ?? []);
  const [chatModels, setChatModels] = useState<ModelDto[]>([]);
  const [showOverrides, setShowOverrides] = useState(false);
  const [overrideForm, setOverrideForm] = useState({
    temperature: "",
    top_k: "",
    max_tokens: "",
    rag_enabled: "",
    rerank: "",
    persona_id: "",
  });
  const [overrideCount, setOverrideCount] = useState(0);
  const [overrideError, setOverrideError] = useState<string | null>(null);
  const nextId = useRef(1);
  const initialLoadRequestRef = useRef(loadRequest);
  const initialNewChatNonceRef = useRef(newChatNonce);
  const consumedLoadNonceRef = useRef(0);
  const consumedNewNonceRef = useRef(0);
  const consumedSeedNonceRef = useRef(0);
  const consumedFocusRef = useRef(0);
  const consumedStopRef = useRef(0);
  const consumedRegenRef = useRef(0);
  const messagesRef = useRef(messages);
  messagesRef.current = messages;
  const streamingRef = useRef(streaming);
  streamingRef.current = streaming;

  const setActive = useCallback(
    (id: string | null) => {
      conversationRef.current = id;
      setActiveConversationId(id);
      onActiveConversation?.(id);
    },
    [onActiveConversation],
  );

  // Chat-capable models only (filter persists nothing; see types helper).
  useEffect(() => {
    let alive = true;
    backend
      .listModels()
      .then((ms) => {
        if (alive) setChatModels(ms.filter(isChatCapableModel));
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, []);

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

  const loadConversationById = useCallback(
    async (id: string) => {
      try {
        const rows = (await backend.loadConversation(id)) as MessageRow[];
        setActive(id);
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
        /* keep the current thread if a load fails */
      }
    },
    [setActive],
  );

  // Most-recent autoload only when no intent was pending at mount.
  useEffect(() => {
    if (initialLoadRequestRef.current || initialNewChatNonceRef.current > 0) return;
    let alive = true;
    (async () => {
      try {
        const convs = await backend.listConversations();
        if (!alive || convs.length === 0) return;
        await loadConversationById(convs[0].id);
      } catch {
        /* fresh install: empty thread is correct */
      }
    })();
    return () => {
      alive = false;
    };
  }, [loadConversationById]);

  // Intent consumption (each nonce once; App clears load/new/seed after).
  useEffect(() => {
    if (!loadRequest || consumedLoadNonceRef.current === loadRequest.nonce) return;
    consumedLoadNonceRef.current = loadRequest.nonce;
    void loadConversationById(loadRequest.id);
    onLoadConsumed?.();
  }, [loadRequest, loadConversationById, onLoadConsumed]);

  useEffect(() => {
    if (newChatNonce === 0 || consumedNewNonceRef.current === newChatNonce) return;
    consumedNewNonceRef.current = newChatNonce;
    setMessages([]);
    setActive(null);
    setInput("");
    onNewChatConsumed?.(newChatNonce);
  }, [newChatNonce, setActive, onNewChatConsumed]);

  useEffect(() => {
    if (!tutorialSeed || consumedSeedNonceRef.current === tutorialSeed.nonce) return;
    consumedSeedNonceRef.current = tutorialSeed.nonce;
    setMode("chat");
    setInput(tutorialSeed.prompt);
    onTutorialSeedConsumed?.();
    composerRef.current?.focus();
  }, [tutorialSeed, onTutorialSeedConsumed]);

  useEffect(() => {
    if (focusNonce === 0 || consumedFocusRef.current === focusNonce) return;
    consumedFocusRef.current = focusNonce;
    composerRef.current?.focus();
  }, [focusNonce]);

  useEffect(() => {
    if (stopNonce === 0 || consumedStopRef.current === stopNonce) return;
    consumedStopRef.current = stopNonce;
    void backend.cancelChat(requestRef.current).catch(() => {});
  }, [stopNonce]);

  const sendRef = useRef<(history: UiMessage[], skip?: boolean) => Promise<void>>(async () => {});
  useEffect(() => {
    if (regenerateNonce === 0 || consumedRegenRef.current === regenerateNonce) return;
    consumedRegenRef.current = regenerateNonce;
    const msgs = messagesRef.current;
    const idx = [...msgs].map((m) => m.role).lastIndexOf("user");
    if (idx < 0 || streamingRef.current) return;
    void sendRef.current(msgs.slice(0, idx + 1), true);
  }, [regenerateNonce]);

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
        onActiveConversation?.(conversationRef.current);
        onConversationsChanged?.();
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
      setPersistError(`Could not save a message: ${String(e)}`);
    }
  }

  async function runAsk(query: string) {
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
    onConversationsChanged?.();
    await persist(assistant);
  }

  async function send(history: UiMessage[], skipUserAppend = false) {
    const lastUser = [...history].reverse().find((m) => m.role === "user");
    if (!lastUser || streamingRef.current) return;
    const userMsg = skipUserAppend ? lastUser : history[history.length - 1];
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
    setMessages((m) => [...m, { id: assistantId, role: "assistant", content: "", streaming: true }]);
    const requestId = `req-${Date.now()}`;
    requestRef.current = requestId;
    setStreaming(true);
    const started = performance.now();
    let tokens = 0;
    let accumulated = "";
    let doneStats: string | undefined;
    let errorText: string | undefined;
    const chatHistory: ChatMsg[] = history.map((m) => ({
      role: m.role,
      content: m.content || "I don't know.",
    }));
    const onEvent = (e: BridgeEvent) => {
      if (e.event === "token") {
        tokens += 1;
        accumulated += e.text;
        setMessages((m) => m.map((msg) => (msg.id === assistantId ? { ...msg, content: msg.content + e.text } : msg)));
      } else if (e.event === "done") {
        const secs = Math.max((performance.now() - started) / 1000, 0.001);
        const rate = tokens > 0 ? ` · ≈${((tokens / secs) as number).toFixed(1)} tok/s (client-measured)` : "";
        doneStats = `${tokens} token events · ${secs.toFixed(1)} s${rate}${e.finish_reason !== "stop" ? ` · finished: ${e.finish_reason}` : ""}`;
        setMessages((m) =>
          m.map((msg) => (msg.id === assistantId ? { ...msg, streaming: false, stats: doneStats } : msg)),
        );
      } else if (e.event === "error") {
        errorText = e.message;
        setMessages((m) =>
          m.map((msg) => (msg.id === assistantId ? { ...msg, streaming: false, error: e.message } : msg)),
        );
      }
    };
    try {
      await backend.chatStream(requestId, chatHistory, null, onEvent, conversationRef.current ?? undefined);
    } catch (e) {
      errorText = `Could not start generation: ${String(e)}. Is the bundled model present and verified? See Settings.`;
      setMessages((m) =>
        m.map((msg) => (msg.id === assistantId ? { ...msg, streaming: false, error: errorText } : msg)),
      );
    } finally {
      setStreaming(false);
    }
    if (accumulated) {
      await persist({ id: assistantId, role: "assistant", content: accumulated, error: errorText, stats: doneStats });
      onConversationsChanged?.();
    }
  }
  sendRef.current = send;

  function handleSubmit() {
    const text = input.trim();
    if (!text || streaming) return;
    const userMsg: UiMessage = { id: nextId.current++, role: "user", content: text };
    setInput("");
    void send([...messages, userMsg]);
  }

  function stop() {
    void backend.cancelChat(requestRef.current).catch(() => {});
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
      onConversationsChanged?.();
    } catch {
      /* preview */
    }
  }

  function exportChat() {
    const text = messages.map((m) => `## ${m.role}\n\n${m.content || "(abstained)"}`).join("\n\n");
    const blob = new Blob([`# Minerva chat export\n\n${text}\n`], { type: "text/markdown" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "minerva-chat-export.md";
    a.click();
    URL.revokeObjectURL(url);
  }

  const selectCls = "min-input px-2 py-1.5 text-xs";

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div
        className="flex flex-wrap items-center gap-2 px-5 py-3"
        style={{ borderBottom: "1px solid var(--min-text)", background: "var(--min-panel)" }}
      >
        <label className="flex items-center gap-1.5 text-xs" style={{ color: "var(--min-text-2)" }}>
          Model
          <select
            value={config?.models.default ?? ""}
            onChange={(e) => {
              const id = e.target.value;
              const picked = chatModels.find((m) => m.id === id);
              if (!picked || !isChatCapableModel(picked)) return;
              if (onModelChange) onModelChange(id);
              else void backend.setConfigKey("models.default", id).catch(() => {});
            }}
            className={selectCls}
            aria-label="Chat model"
            title="Model used for chat"
          >
            {chatModels.length === 0 && config?.models.default && (
              <option value={config.models.default}>{config.models.default}</option>
            )}
            {config?.models.default &&
              chatModels.length > 0 &&
              !chatModels.some((m) => m.id === config.models.default) && (
                <option value={config.models.default} disabled>
                  {config.models.default} (not a chat model)
                </option>
              )}
            {chatModels.map((m) => (
              <option key={m.id} value={m.id}>
                {m.id}
                {m.imported ? " · your GGUF" : ""} · {m.present ? "ready" : "missing"}
              </option>
            ))}
          </select>
        </label>
        <label className="flex items-center gap-1.5 text-xs" style={{ color: "var(--min-text-2)" }}>
          Persona
          <select
            value={personaId ?? config?.personas.default ?? "default"}
            onChange={(e) => {
              const id = e.target.value;
              if (onPersonaChange) onPersonaChange(id);
              else void backend.setConfigKey("personas.default", id).catch(() => {});
            }}
            className={selectCls}
            aria-label="Persona"
          >
            {personas.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name}
              </option>
            ))}
            {(personaId ?? config?.personas.default) &&
              !personas.some((p) => p.id === (personaId ?? config?.personas.default)) && (
                <option value={personaId ?? config?.personas.default}>
                  {personaId ?? config?.personas.default}
                </option>
              )}
          </select>
        </label>
        <Btn onClick={() => setShowOverrides((s) => !s)} className="px-3 py-1.5 text-xs" title="Per-conversation overrides — changes apply only to this conversation">
          This conversation
          {overrideCount > 0 && (
            <span className="rounded-full px-1.5 py-0.5 text-[10px] font-bold" style={{ background: "var(--min-accent-soft)", color: "var(--min-accent-soft-ink)" }}>
              {overrideCount}
            </span>
          )}
        </Btn>
        <div
          className="flex rounded-full p-0.5"
          style={{ border: "1px solid var(--min-border)", background: "var(--min-surface)" }}
          role="radiogroup"
          aria-label="Answer mode"
        >
          {(["chat", "ask"] as const).map((mo) => (
            <button
              key={mo}
              role="radio"
              aria-checked={mode === mo}
              onClick={() => setMode(mo)}
              className="rounded-full px-3 py-1 text-xs font-semibold"
              style={
                mode === mo
                  ? { background: "var(--min-text)", color: "var(--min-bg)" }
                  : { color: "var(--min-text-2)" }
              }
            >
              {mo === "chat" ? "Chat" : "Ask my documents"}
            </button>
          ))}
        </div>
        {mode === "ask" && (
          <span className="text-xs" style={{ color: "var(--min-text-3)" }} title="Reranking is a second pass that re-orders the best matches">
            Rerank follows Settings — or “This conversation” overrides
          </span>
        )}
        <span className="ml-auto flex gap-1">
          <Btn onClick={exportChat} title="Export chat as Markdown" className="p-2">
            <Download size={16} />
          </Btn>
          <Btn onClick={() => void branch()} title="Branch: copy this thread" className="p-2">
            <GitBranch size={16} />
          </Btn>
        </span>
      </div>

      {showOverrides && (
        <div className="px-5 py-4" style={{ borderBottom: "1px solid var(--min-border)", background: "var(--min-surface)" }}>
          <div className="mx-auto max-w-3xl">
            <div className="font-display text-sm font-bold">This conversation</div>
            <p className="mt-0.5 text-xs" style={{ color: "var(--min-text-2)" }}>
              Changes here apply only to this conversation. Blank / “Global” means use the Settings value.
            </p>
            {!activeConversationId && <p className="mt-1 text-xs" style={{ color: "var(--min-text-3)" }}>Start a conversation first</p>}
            {overrideError && (
              <p role="alert" className="mt-2 text-xs text-red-700 dark:text-red-300">
                {overrideError}
              </p>
            )}
            <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
              {(
                [
                  ["Temperature", "temperature", config?.sampling.temperature],
                  ["Top K", "top_k", config?.sampling.top_k],
                  ["Max tokens", "max_tokens", config?.sampling.max_tokens],
                ] as const
              ).map(([label, field, global]) => (
                <label key={field} className="text-xs font-semibold uppercase" style={{ color: "var(--min-text-3)" }}>
                  {label} <span className="font-normal normal-case">(global: {global ?? "—"})</span>
                  <input
                    type="number"
                    step="0.1"
                    min="0"
                    disabled={!activeConversationId}
                    value={overrideForm[field]}
                    onChange={(e) => setOverrideForm((f) => ({ ...f, [field]: e.target.value }))}
                    placeholder="Global"
                    className="min-input mt-1 w-full px-2 py-1.5 text-sm normal-case"
                  />
                </label>
              ))}
              <label className="text-xs font-semibold uppercase" style={{ color: "var(--min-text-3)" }}>
                Persona <span className="font-normal normal-case">(global: {config?.personas.default ?? "—"})</span>
                <select
                  disabled={!activeConversationId}
                  value={overrideForm.persona_id}
                  onChange={(e) => setOverrideForm((f) => ({ ...f, persona_id: e.target.value }))}
                  className="min-input mt-1 w-full px-2 py-1.5 text-sm normal-case"
                >
                  <option value="">Global default</option>
                  {personas.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name}
                    </option>
                  ))}
                </select>
              </label>
              <label className="text-xs font-semibold uppercase" style={{ color: "var(--min-text-3)" }}>
                Use documents (RAG) <span className="font-normal normal-case">(global: {config ? String(config.rag.enabled) : "—"})</span>
                <select
                  disabled={!activeConversationId}
                  value={overrideForm.rag_enabled}
                  onChange={(e) => setOverrideForm((f) => ({ ...f, rag_enabled: e.target.value }))}
                  className="min-input mt-1 w-full px-2 py-1.5 text-sm normal-case"
                >
                  <option value="">Global</option>
                  <option value="on">On</option>
                  <option value="off">Off</option>
                </select>
              </label>
              <label className="text-xs font-semibold uppercase" style={{ color: "var(--min-text-3)" }}>
                Rerank <span className="font-normal normal-case">(global: {config?.rag.rerank ?? "—"})</span>
                <select
                  disabled={!activeConversationId}
                  value={overrideForm.rerank}
                  onChange={(e) => setOverrideForm((f) => ({ ...f, rerank: e.target.value }))}
                  className="min-input mt-1 w-full px-2 py-1.5 text-sm normal-case"
                >
                  <option value="">Global</option>
                  <option value="on">On</option>
                  <option value="off">Off</option>
                </select>
              </label>
            </div>
            <div className="mt-3 flex gap-2">
              <Btn variant="primary" onClick={() => void saveOverrides()} disabled={!activeConversationId} className="px-3 py-1.5 text-sm">
                Save for this conversation
              </Btn>
              <Btn onClick={() => void clearOverrides()} disabled={!activeConversationId} className="px-3 py-1.5 text-sm">
                Use global values (clear all)
              </Btn>
            </div>
          </div>
        </div>
      )}

      {persistError && (
        <div role="alert" className="flex items-center justify-between gap-3 border-b border-red-200 bg-red-50 px-4 py-2 text-xs text-red-900 dark:border-red-900/70 dark:bg-red-950/60 dark:text-red-200">
          <span>{persistError} The thread still shows above, but it may not survive a restart.</span>
          <button onClick={() => setPersistError(null)} className="shrink-0 rounded px-1.5 py-0.5 font-medium hover:bg-red-100 dark:hover:bg-red-900">
            Dismiss
          </button>
        </div>
      )}

      <div ref={scrollRef} className="chat-scroll min-h-0 flex-1 overflow-y-auto px-5 py-5">
        <div className="mx-auto max-w-3xl space-y-5">
          <MessageList
            messages={messages}
            onShowSource={onShowSource}
            onShowInspector={onShowInspector}
            onPickSuggestion={(s) => {
              setInput(s);
              composerRef.current?.focus();
            }}
            onEditResend={editAndResend}
            onRegenerate={regenerate}
          />
        </div>
      </div>

      <Composer
        input={input}
        onInputChange={setInput}
        mode={mode}
        streaming={streaming}
        activeMode={activeModeRef.current}
        composerRef={composerRef}
        onSubmit={handleSubmit}
        onStop={stop}
        onOpenDocuments={onOpenDocuments}
      />
    </div>
  );
}
