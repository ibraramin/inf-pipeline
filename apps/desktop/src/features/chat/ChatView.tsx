import { useCallback, useEffect, useRef, useState } from "react";
import { Download, GitBranch } from "lucide-react";
import { backend } from "../../bridge";
import { saveTextExport } from "../../exportFile";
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

/** Backend truncate keeps the first N *persisted* rows, so the keepCount
 *  must exclude UI-only bubbles before `idx` (error/streaming placeholders,
 *  failed appends). Only explicit `persisted === false` is unpersisted;
 *  undefined (loaded/legacy) counts as persisted. */
function persistedKeepCount(msgs: UiMessage[], idx: number): number {
  return msgs.slice(0, idx).filter((m) => m.persisted !== false).length;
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
  onShowSource: (c: CitationDto, siblings?: CitationDto[]) => void;
  onShowInspector: () => void;
  personas?: PersonaDto[];
  personaId?: string;
  onPersonaChange?: (id: string) => void;
  config?: ConfigShape | null;
  onOpenDocuments?: () => void;
  onModelChange?: (id: string) => void;
  /** App-owned config writer (refreshes configDto + surfaces errors); when
   *  absent (archived standalone use) fall back to the bare backend call. */
  onSetConfigKey?: (key: string, value: string) => Promise<unknown>;
  /** App-owned current citation (App sets it on show/select/close). When
   *  provided — including null on close — it is authoritative for the
   *  MessageList highlight; when undefined, internal state is used. */
  currentCitation?: CitationDto | null;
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
  /** Ctrl+R intent captured with the conversation it targeted (App state). */
  regenerateRequest?: { nonce: number; conversationId: string | null } | null;
  onRegenerateConsumed?: (nonce: number) => void;
  /** True while the chat panel is mounted but display:none (other views). */
  hidden?: boolean;
  onStreamingChange?: (streaming: boolean) => void;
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
  onSetConfigKey,
  currentCitation: currentCitationProp,
  loadRequest,
  onLoadConsumed,
  newChatNonce = 0,
  onNewChatConsumed,
  tutorialSeed,
  onTutorialSeedConsumed,
  focusNonce = 0,
  stopNonce = 0,
  regenerateRequest,
  onRegenerateConsumed,
  hidden = false,
  onStreamingChange,
  onActiveConversation,
  onConversationsChanged,
}: Props) {
  const [messages, setMessages] = useState<UiMessage[]>([]);
  const [input, setInput] = useState("");
  const [mode, setMode] = useState<"chat" | "ask">("chat");
  const [streaming, setStreaming] = useState(false);
  const [openCitation, setOpenCitation] = useState<CitationDto | null>(null);
  const sourceSiblingsRef = useRef<CitationDto[]>([]);
  useEffect(() => {
    onStreamingChange?.(streaming);
  }, [streaming, onStreamingChange]);
  // Sequence guard: every load/new/edit/regenerate initiation bumps the
  // token; async completions apply state only if their token is current.
  const loadTokenRef = useRef(0);
  const [loadSettled, setLoadSettled] = useState(false);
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
  // Shared header-action feedback (branch + export): success auto-clears
  // after 4s; errors stick (with Dismiss) so a failure is not missed.
  const [headerNote, setHeaderNote] = useState<{ kind: "success" | "error" | "info"; text: string } | null>(null);
  const headerNoteTimerRef = useRef<number | undefined>(undefined);
  const [branchBusy, setBranchBusy] = useState(false);
  const branchBusyRef = useRef(false);
  // Synchronous in-flight ownership for send/edit/regenerate (and the ask
  // path inside send): set before the first await, cleared in finally only
  // by its owner. branch() and standalone send() no-op while it is held, so
  // a branch can never snapshot a half-truncated origin or double-send.
  const inFlightRef = useRef<string | null>(null);
  const inFlightSeqRef = useRef(0);
  const [exportBusy, setExportBusy] = useState(false);

  function showHeaderNote(kind: "success" | "error" | "info", text: string) {
    window.clearTimeout(headerNoteTimerRef.current);
    setHeaderNote({ kind, text });
    if (kind !== "error") {
      headerNoteTimerRef.current = window.setTimeout(() => setHeaderNote(null), 4000);
    }
  }

  useEffect(() => () => window.clearTimeout(headerNoteTimerRef.current), []);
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
  // Stick to bottom on new messages AND when the source drawer opens
  // (drawer shrinks the chat pane; without this the view stays at top).
  useEffect(scrollDown, [messages, scrollDown, currentCitationProp]);

  const loadConversationById = useCallback(
    async (id: string, opts?: { duringBranch?: boolean }): Promise<boolean> => {
      if (branchBusyRef.current && !opts?.duringBranch) return false;
      const token = ++loadTokenRef.current;
      try {
        const rows = (await backend.loadConversation(id)) as MessageRow[];
        if (token !== loadTokenRef.current) return false;
        setLoadSettled(true);
        setActive(id);
        setMessages(
          rows.map((r) => ({
            id: nextId.current++,
            role: (r.role === "assistant" ? "assistant" : "user") as UiMessage["role"],
            content: r.content,
            citations: parseCitations(r.citations_json),
            abstained: r.abstained === true,
            persisted: true,
          })),
        );
        return true;
      } catch {
        if (token === loadTokenRef.current) setLoadSettled(true);
        /* keep the current thread if a load fails */
        return false;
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
        if (!alive) return;
        if (convs.length === 0) {
          setLoadSettled(true);
          return;
        }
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
  // Choice (panel R1): while a generation is in flight, load/new intents
  // are DEFERRED unconsumed and retried when streaming ends (the streaming
  // dep re-runs these effects); App additionally disables the sidebar
  // buttons during streaming. Persist uses a conversation id captured at
  // generation start, so a finished answer can never land in a thread the
  // user has since switched to.
  useEffect(() => {
    if (!loadRequest || consumedLoadNonceRef.current === loadRequest.nonce) return;
    if (streaming || branchBusy) return;
    consumedLoadNonceRef.current = loadRequest.nonce;
    void loadConversationById(loadRequest.id);
    onLoadConsumed?.();
  }, [loadRequest, loadConversationById, onLoadConsumed, streaming, branchBusy]);

  useEffect(() => {
    if (newChatNonce === 0 || consumedNewNonceRef.current === newChatNonce) return;
    if (streaming || branchBusy) return;
    consumedNewNonceRef.current = newChatNonce;
    loadTokenRef.current += 1;
    setLoadSettled(true);
    setMessages([]);
    setActive(null);
    setInput("");
    onNewChatConsumed?.(newChatNonce);
  }, [newChatNonce, setActive, onNewChatConsumed, streaming, branchBusy]);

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
    if (hidden) return;
    consumedFocusRef.current = focusNonce;
    composerRef.current?.focus();
  }, [focusNonce, hidden]);

  useEffect(() => {
    if (stopNonce === 0 || consumedStopRef.current === stopNonce) return;
    consumedStopRef.current = stopNonce;
    void backend.cancelChat(requestRef.current).catch(() => {});
  }, [stopNonce]);

  const sendRef = useRef<(history: UiMessage[], skip?: boolean, opts?: { internal?: boolean }) => Promise<boolean>>(
    async () => false,
  );
  const regenRef = useRef<(msgs: UiMessage[]) => Promise<boolean>>(async () => false);
  useEffect(() => {
    if (!regenerateRequest || consumedRegenRef.current === regenerateRequest.nonce) return;
    if (streaming || branchBusy) return;
    const activeId = conversationRef.current;
    if (activeId !== regenerateRequest.conversationId) {
      // Target thread not loaded yet: defer while the initial load is
      // pending; once settled on a different conversation, drop the intent.
      if (!loadSettled && activeId === null) return;
      if (!loadSettled) return;
      consumedRegenRef.current = regenerateRequest.nonce;
      onRegenerateConsumed?.(regenerateRequest.nonce);
      return;
    }
    if (!loadSettled) return;
    consumedRegenRef.current = regenerateRequest.nonce;
    onRegenerateConsumed?.(regenerateRequest.nonce);
    const msgs = messagesRef.current;
    if (!msgs.some((m) => m.role === "user")) return;
    void regenRef.current(msgs);
  }, [regenerateRequest, streaming, branchBusy, loadSettled, activeConversationId, onRegenerateConsumed]);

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

  async function persist(msg: UiMessage, targetId?: string | null): Promise<boolean> {
    const conv = targetId ?? conversationRef.current;
    if (!conv) return false;
    try {
      await backend.appendMessage(
        conv,
        msg.role,
        msg.content,
        JSON.stringify(msg.citations ?? []),
        msg.abstained ?? false,
      );
      setPersistError(null);
      return true;
    } catch (e) {
      setPersistError(`Could not save a message: ${String(e)}`);
      return false;
    }
  }

  function markPersisted(id: number) {
    setMessages((m) => m.map((msg) => (msg.id === id ? { ...msg, persisted: true } : msg)));
  }

  async function runAsk(query: string, targetId?: string | null) {
    const answer = await backend.ask(query, null, null, targetId ?? conversationRef.current ?? null);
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
            persisted: false,
          }
        : {
            id: nextId.current++,
            role: "assistant",
            content: "",
            abstained: true,
            abstainReason: answer.abstain_reason,
            persisted: false,
          };
    setMessages((m) => [...m, assistant]);
    onConversationsChanged?.();
    if (await persist(assistant, targetId)) markPersisted(assistant.id);
  }

  async function send(
    history: UiMessage[],
    skipUserAppend = false,
    opts?: { internal?: boolean },
  ): Promise<boolean> {
    const lastUser = [...history].reverse().find((m) => m.role === "user");
    if (!lastUser || streamingRef.current) return false;
    // Standalone sends no-op under branch/in-flight; internal sends (from
    // edit/regenerate) are owned by their caller, which already holds
    // inFlightRef, so they neither re-check it nor set/clear it.
    if (!opts?.internal && (branchBusyRef.current || inFlightRef.current)) return false;
    const opId = opts?.internal ? null : `send-${++inFlightSeqRef.current}`;
    if (opId) inFlightRef.current = opId;
    try {
      const userMsg = skipUserAppend ? lastUser : history[history.length - 1];
      setMessages(history);
      activeModeRef.current = mode;
      const targetConversationId = await ensureConversation(lastUser.content.slice(0, 48));
      if (!skipUserAppend && (await persist(userMsg, targetConversationId))) markPersisted(userMsg.id);

      if (mode === "ask") {
        setStreaming(true);
        try {
          await runAsk(lastUser.content, targetConversationId);
        } catch (e) {
          setMessages((m) => [
            ...m,
            {
              id: nextId.current++,
              role: "assistant",
              content: `Document question failed: ${String(e)}. Check that documents are ingested (Documents tab) and models are present (Settings).`,
              persisted: false,
            },
          ]);
        } finally {
          setStreaming(false);
        }
        return true;
      }

      const assistantId = nextId.current++;
      setMessages((m) => [...m, { id: assistantId, role: "assistant", content: "", streaming: true, persisted: false }]);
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
        await backend.chatStream(requestId, chatHistory, null, onEvent, targetConversationId ?? undefined);
      } catch (e) {
        errorText = `Could not start generation: ${String(e)}. Is the bundled model present and verified? See Settings.`;
        setMessages((m) =>
          m.map((msg) => (msg.id === assistantId ? { ...msg, streaming: false, error: errorText } : msg)),
        );
      } finally {
        setStreaming(false);
      }
      if (accumulated) {
        const ok = await persist(
          { id: assistantId, role: "assistant", content: accumulated, error: errorText, stats: doneStats, persisted: false },
          targetConversationId,
        );
        if (ok) markPersisted(assistantId);
        onConversationsChanged?.();
      }
      return true;
    } finally {
      if (opId && inFlightRef.current === opId) inFlightRef.current = null;
    }
  }
  sendRef.current = send;

  function handleSubmit() {
    const text = input.trim();
    if (!text || streaming || branchBusyRef.current || inFlightRef.current) return;
    const userMsg: UiMessage = { id: nextId.current++, role: "user", content: text, persisted: false };
    setInput("");
    void send([...messages, userMsg]);
  }

  function stop() {
    void backend.cancelChat(requestRef.current).catch(() => {});
  }

  /** Truncate persisted thread to keepCount, then resend a fresh copy of
   *  the last user message (persist appends it again). On truncate error:
   *  surface it and abort WITHOUT mutating UI. Returns true if sent. */
  async function regenerateFromLastUser(msgs: UiMessage[]): Promise<boolean> {
    const idx = [...msgs].map((m) => m.role).lastIndexOf("user");
    if (idx < 0 || streamingRef.current || branchBusyRef.current || inFlightRef.current) return false;
    const opId = `regen-${++inFlightSeqRef.current}`;
    inFlightRef.current = opId;
    try {
      const convId = conversationRef.current;
      const token = ++loadTokenRef.current;
      if (convId) {
        try {
          await backend.truncateConversation(convId, persistedKeepCount(msgs, idx));
        } catch (e) {
          setPersistError(
            `Could not regenerate: truncating the saved thread failed (${String(e)}). Nothing was changed.`,
          );
          return false;
        }
      }
      if (loadTokenRef.current !== token) return false;
      const fresh: UiMessage = { ...msgs[idx], id: nextId.current++, persisted: false };
      const history = [...msgs.slice(0, idx), fresh];
      setMessages(history);
      return await send(history, false, { internal: true });
    } finally {
      if (inFlightRef.current === opId) inFlightRef.current = null;
    }
  }
  regenRef.current = regenerateFromLastUser;

  function regenerate() {
    void regenerateFromLastUser(messages);
  }

  /** Edit = truncate persisted thread to just before the edited message,
   *  truncate UI likewise, then resend the edited text (fresh copies are
   *  persisted by send). Truncate failure aborts with a visible error and
   *  returns false (UI untouched, so MessageList can keep its editor open);
   *  blank editedText falls back to the message's current content. */
  async function editAndResend(idx: number, editedText?: string): Promise<boolean> {
    if (streamingRef.current || branchBusyRef.current || inFlightRef.current) return false;
    const current = messagesRef.current;
    const msg = current[idx];
    if (!msg || msg.role !== "user") return false;
    const text = editedText && editedText.trim() ? editedText : msg.content;
    const opId = `edit-${++inFlightSeqRef.current}`;
    inFlightRef.current = opId;
    try {
      const convId = conversationRef.current;
      const token = ++loadTokenRef.current;
      if (convId) {
        try {
          await backend.truncateConversation(convId, persistedKeepCount(current, idx));
        } catch (e) {
          setPersistError(
            `Could not edit message: truncating the saved thread failed (${String(e)}). Nothing was changed.`,
          );
          return false;
        }
      }
      if (loadTokenRef.current !== token) return false;
      const history = current.slice(0, idx);
      const fresh: UiMessage = { ...msg, content: text, id: nextId.current++, persisted: false };
      setMessages(history);
      setInput("");
      return await send([...history, fresh], false, { internal: true });
    } finally {
      if (inFlightRef.current === opId) inFlightRef.current = null;
    }
  }

  async function branch(): Promise<boolean> {
    const originId = conversationRef.current;
    if (inFlightRef.current) return false;
    if (streaming || branchBusy || branchBusyRef.current) return false; // panel fresh-lane: never branch a partial snapshot mid-stream
    window.clearTimeout(headerNoteTimerRef.current);
    setHeaderNote(null);
    branchBusyRef.current = true;
    setBranchBusy(true);
    try {
      const firstUser = messages.find((m) => m.role === "user")?.content.trim().slice(0, 32);
      let title = (firstUser ? `${firstUser} (branch)` : "Branch").slice(0, 48);
      try {
        const titles = new Set((await backend.listConversations()).map((c) => c.title));
        if (titles.has(title)) {
          for (let n = 2; ; n++) {
            const suffix = ` ${n}`;
            const candidate = `${title.slice(0, 48 - suffix.length)}${suffix}`;
            if (!titles.has(candidate)) {
              title = candidate;
              break;
            }
          }
        }
      } catch {
        /* fetch failed: fall back to the base title */
      }
      const id = await backend.createConversation(title);
      const persistedMessages = messages.filter((m) => m.persisted !== false);
      for (const m of persistedMessages) {
        await backend.appendMessage(id, m.role, m.content, JSON.stringify(m.citations ?? []), m.abstained ?? false);
      }
      const ok = await loadConversationById(id, { duringBranch: true });
      onConversationsChanged?.();
      if (ok) {
        showHeaderNote("success", "Branched — opened the copy. The original conversation is unchanged.");
      } else if (conversationRef.current === originId) {
        setActive(id);
        setMessages(persistedMessages);
        showHeaderNote("success", "Branched — opened the copy. The original conversation is unchanged.");
      } else {
        showHeaderNote("success", "Branch created — find it in History.");
      }
      return true;
    } catch (e) {
      showHeaderNote("error", `Could not branch: ${e instanceof Error ? e.message : String(e)}`);
      return false;
    } finally {
      branchBusyRef.current = false;
      setBranchBusy(false);
    }
  }

  async function exportChat() {
    if (exportBusy) return;
    const text = messages.map((m) => `## ${m.role}\n\n${m.content || "(abstained)"}`).join("\n\n");
    const fullText = `# Minerva chat export\n\n${text}\n`;
    const filename = "minerva-chat-export.md";
    setExportBusy(true);
    try {
      const result = await saveTextExport(filename, fullText);
      if (result.status === "saved") {
        showHeaderNote("success", `Saved ${result.path.split(/[\\/]/).pop() || result.path}`);
      } else if (result.status === "downloaded") {
        showHeaderNote("success", "Download started");
      } else if (result.status === "cancelled") {
        showHeaderNote("info", "Export cancelled.");
      } else {
        showHeaderNote("error", "Export copied to clipboard (file save unavailable)");
      }
    } catch (e) {
      showHeaderNote("error", `Export failed: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setExportBusy(false);
    }
  }

  // Archived model-picker wiring, moved verbatim to the Composer row:
  // chat-capable models only, then App callback or static-settings write.
  function handleComposerModelChange(id: string) {
    const picked = chatModels.find((m) => m.id === id);
    if (!picked || !isChatCapableModel(picked)) return;
    if (onModelChange) onModelChange(id);
    else void backend.setConfigKey("models.default", id).catch(() => {});
  }

  // Archived thinking wiring: `chat.thinking` is a stored settings toggle
  // (Settings writes the same key); chatStream takes no thinking parameter.
  function handleThinkingChange(next: boolean) {
    if (onSetConfigKey) {
      void onSetConfigKey("chat.thinking", String(next)).catch(() => {});
    } else {
      void backend.setConfigKey("chat.thinking", String(next)).catch(() => {});
    }
  }

  // Store the opened citation + its message siblings, and forward siblings
  // as the optional 2nd arg (back-compatible). App owns <SourceDrawer>
  // rendering and receives them here to pass as siblings/onSelectSource.
  function handleShowSource(c: CitationDto, siblings?: CitationDto[]) {
    setOpenCitation(c);
    sourceSiblingsRef.current = siblings ?? [c];
    onShowSource(c, sourceSiblingsRef.current);
  }

  const modelName = config?.models.default ?? "";

  return (
    <main className="chat flex min-h-0 w-full flex-1 flex-col gap-6 p-6 max-[700px]:flex-none">
      <header className="chat-head flex flex-wrap items-end gap-4">
        <div className="chat-head-text">
          <h2 className="chat-title font-mono text-xl font-semibold" style={{ color: "var(--ink)" }}>
            {mode === "ask" ? "Answers from your documents" : "Chat"}
          </h2>
          <p className="chat-note muted mt-1 text-sm" style={{ color: "var(--muted)" }}>
            {mode === "ask"
              ? "Grounded in your documents, on this machine"
              : modelName
                ? `${modelName}, running on this machine`
                : "Running on this machine"}
          </p>
        </div>
        <div
          className="segmented sunken flex rounded-lg p-1"
          role="radiogroup"
          aria-label="Answer mode"
        >
          {(["chat", "ask"] as const).map((mo) => (
            <button
              key={mo}
              type="button"
              role="radio"
              aria-checked={mode === mo}
              onClick={() => setMode(mo)}
              className={mode === mo ? "segmented-option active surface rounded-md px-3 py-1 text-xs font-semibold" : "segmented-option rounded-md px-3 py-1 text-xs font-semibold"}
            >
              {mo === "chat" ? "Chat" : "Ask my documents"}
            </button>
          ))}
        </div>
        <label className="field block text-xs font-semibold">
          Persona
          <select
            value={personaId ?? config?.personas.default ?? "default"}
            onChange={(e) => {
              const id = e.target.value;
              if (onPersonaChange) onPersonaChange(id);
              else void backend.setConfigKey("personas.default", id).catch(() => {});
            }}
            className="control-select mt-1 block"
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
        <button
          type="button"
          onClick={() => setShowOverrides((s) => !s)}
          className="btn btn-soft inline-flex items-center justify-center gap-1.5"
          title="Per-conversation overrides — changes apply only to this conversation"
          aria-expanded={showOverrides}
          aria-controls="conversation-overrides"
        >
          This conversation
          {overrideCount > 0 && <span className="tag-chip valid-badge">{overrideCount}</span>}
        </button>
        {mode === "ask" && (
          <span className="muted text-xs" title="Reranking is a second pass that re-orders the best matches">
            Rerank follows Settings — or “This conversation” overrides
          </span>
        )}
        <span className="ml-auto flex gap-2">
          <button
            type="button"
            onClick={() => void exportChat()}
            disabled={exportBusy}
            title="Export chat as Markdown"
            aria-label="Export chat as Markdown"
            className="btn btn-ghost inline-flex items-center justify-center gap-1.5"
          >
            <Download size={16} />
          </button>
          <button
            type="button"
            onClick={() => void branch()}
            disabled={streaming || branchBusy}
            title={streaming ? "Wait for the current reply to finish" : branchBusy ? "Branching…" : "Branch: copy this thread"}
            aria-label="Branch thread"
            className="btn btn-ghost inline-flex items-center justify-center gap-1.5"
          >
            <GitBranch size={16} />
          </button>
        </span>
      </header>

      {headerNote && (
        <p
          role={headerNote.kind === "error" ? "alert" : "status"}
          className={
            headerNote.kind === "error"
              ? "flex items-center justify-between gap-3 text-sm text-red-700 dark:text-red-300"
              : "field-note"
          }
          style={headerNote.kind === "info" ? { color: "var(--muted)" } : undefined}
        >
          <span>{headerNote.text}</span>
          {headerNote.kind === "error" && (
            <button type="button" onClick={() => setHeaderNote(null)} className="btn btn-ghost shrink-0 font-medium">
              Dismiss
            </button>
          )}
        </p>
      )}

      {showOverrides && (
        <section
          id="conversation-overrides"
          className="sunken-card card p-5"
          aria-label="This conversation overrides"
        >
          <h3 className="font-mono text-base font-bold">This conversation</h3>
          <p className="muted mt-1 text-sm">
            Changes here apply only to this conversation. Blank / “Global” means use the Settings value.
          </p>
          {!activeConversationId && <p className="muted mt-2 text-sm">Start a conversation first</p>}
          {overrideError && (
            <p role="alert" className="mt-2 text-sm text-red-700 dark:text-red-300">
              {overrideError}
            </p>
          )}
          <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-2">
            {(
              [
                ["Temperature", "temperature", config?.sampling.temperature],
                ["Top K", "top_k", config?.sampling.top_k],
                ["Max tokens", "max_tokens", config?.sampling.max_tokens],
              ] as const
            ).map(([label, field, global]) => (
              <label key={field} className="field block text-xs font-semibold">
                {label} <span className="field-hint font-normal">(global: {global ?? "—"})</span>
                <input
                  type="number"
                  step="0.1"
                  min="0"
                  disabled={!activeConversationId}
                  value={overrideForm[field]}
                  onChange={(e) => setOverrideForm((f) => ({ ...f, [field]: e.target.value }))}
                  placeholder="Global"
                  className="control-input mt-1 block w-full"
                />
              </label>
            ))}
            <label className="field block text-xs font-semibold">
              Persona <span className="field-hint font-normal">(global: {config?.personas.default ?? "—"})</span>
              <select
                disabled={!activeConversationId}
                value={overrideForm.persona_id}
                onChange={(e) => setOverrideForm((f) => ({ ...f, persona_id: e.target.value }))}
                className="control-select mt-1 block w-full"
              >
                <option value="">Global default</option>
                {personas.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
              </select>
            </label>
            <label className="field block text-xs font-semibold">
              Use documents (RAG) <span className="field-hint font-normal">(global: {config ? String(config.rag.enabled) : "—"})</span>
              <select
                disabled={!activeConversationId}
                value={overrideForm.rag_enabled}
                onChange={(e) => setOverrideForm((f) => ({ ...f, rag_enabled: e.target.value }))}
                className="control-select mt-1 block w-full"
              >
                <option value="">Global</option>
                <option value="on">On</option>
                <option value="off">Off</option>
              </select>
            </label>
            <label className="field block text-xs font-semibold">
              Rerank <span className="field-hint font-normal">(global: {config?.rag.rerank ?? "—"})</span>
              <select
                disabled={!activeConversationId}
                value={overrideForm.rerank}
                onChange={(e) => setOverrideForm((f) => ({ ...f, rerank: e.target.value }))}
                className="control-select mt-1 block w-full"
              >
                <option value="">Global</option>
                <option value="on">On</option>
                <option value="off">Off</option>
              </select>
            </label>
          </div>
          <div className="mt-4 flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => void saveOverrides()}
              disabled={!activeConversationId}
              className="btn btn-primary inline-flex items-center justify-center gap-1.5"
            >
              Save for this conversation
            </button>
            <button
              type="button"
              onClick={() => void clearOverrides()}
              disabled={!activeConversationId}
              className="btn btn-soft inline-flex items-center justify-center gap-1.5"
            >
              Use global values (clear all)
            </button>
          </div>
        </section>
      )}

      {persistError && (
        <div role="alert" className="flex items-center justify-between gap-3 rounded-md border border-red-200 bg-red-50 px-4 py-2 text-xs text-red-900 dark:border-red-900/70 dark:bg-red-950/60 dark:text-red-200">
          <span>{persistError} The thread still shows above, but it may not survive a restart.</span>
          <button
            type="button"
            onClick={() => setPersistError(null)}
            className="btn btn-ghost shrink-0 font-medium"
          >
            Dismiss
          </button>
        </div>
      )}

      <div ref={scrollRef} className="chat-scroll min-h-0 w-full min-w-0 flex-1 overflow-y-auto max-[700px]:flex-none max-[700px]:overflow-visible">
        <div className="w-full min-w-0">
          <MessageList
            key={activeConversationId ?? "new-chat"}
            messages={messages}
            onShowSource={handleShowSource}
            currentCitation={currentCitationProp !== undefined ? currentCitationProp : openCitation}
            onShowInspector={onShowInspector}
            onPickSuggestion={(s) => {
              setInput(s);
              composerRef.current?.focus();
            }}
            onEditResend={editAndResend}
            onRegenerate={regenerate}
            streaming={streaming}
            busy={branchBusy}
          />
        </div>
      </div>

      <Composer
        input={input}
        onInputChange={setInput}
        mode={mode}
        streaming={streaming}
        busy={branchBusy}
        activeMode={activeModeRef.current}
        composerRef={composerRef}
        onSubmit={handleSubmit}
        onStop={stop}
        onOpenDocuments={onOpenDocuments}
        modelValue={config?.models.default ?? ""}
        chatModels={chatModels}
        onModelChange={handleComposerModelChange}
        thinking={config?.chat.thinking ?? false}
        onThinkingChange={handleThinkingChange}
      />
    </main>
  );
}
