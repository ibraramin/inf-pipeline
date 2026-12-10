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
}

export function ChatView({
  seedPrompt,
  onSeedConsumed,
  onShowSource,
  onShowInspector,
}: Props) {
  const [messages, setMessages] = useState<UiMessage[]>([]);
  const [input, setInput] = useState("");
  const [mode, setMode] = useState<"chat" | "ask">("chat");
  const [rerank, setRerank] = useState(false);
  const [streaming, setStreaming] = useState(false);
  const [persistError, setPersistError] = useState<string | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const composerRef = useRef<HTMLTextAreaElement>(null);
  const requestRef = useRef<string>("");
  // Mode the in-flight request started in: toggling the mode switch
  // mid-stream must not swap Stop<->Working (fresh-lane nitpick).
  const activeModeRef = useRef<"chat" | "ask">("chat");
  const conversationRef = useRef<string | null>(null);
  const nextId = useRef(1);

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
        conversationRef.current = id;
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
    const answer = await backend.ask(query, 8, rerank);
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
      await backend.chatStream(requestId, chatHistory, 512, onEvent);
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
      conversationRef.current = id;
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
    conversationRef.current = null;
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
          <label className="flex items-center gap-1.5 text-xs text-zinc-600 dark:text-zinc-300" title="Reranking is a second pass that re-orders the best matches">
            <input type="checkbox" checked={rerank} onChange={(e) => setRerank(e.target.checked)} />
            Rerank
          </label>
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

      <div ref={scrollRef} className="min-h-0 flex-1 overflow-y-auto px-4 py-4">
        <div className="mx-auto max-w-3xl space-y-4">
          {messages.length === 0 && (
            <div className="pt-10 text-center">
              <h2 className="text-lg font-semibold">Chat locally, cite your documents</h2>
              <p className="mx-auto mt-2 max-w-md text-sm text-zinc-600 dark:text-zinc-300">
                Ask anything in Chat mode, or switch to “Ask my documents” for
                answers grounded in your library — every claim keeps only
                mechanically checked quotes, and unsupported questions abstain.
              </p>
              <div className="mt-4 flex justify-center gap-2">
                <button
                  onClick={() => setMode("ask")}
                  className="rounded-lg bg-sky-600 px-3 py-1.5 text-sm font-medium text-white"
                >
                  Ask my documents
                </button>
                <button
                  onClick={onShowInspector}
                  className="rounded-lg border border-zinc-300 px-3 py-1.5 text-sm dark:border-zinc-700"
                >
                  Show what the model saw
                </button>
              </div>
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
