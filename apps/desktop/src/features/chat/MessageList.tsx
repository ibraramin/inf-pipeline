import { useState } from "react";
import { Copy, Pencil, RotateCcw } from "lucide-react";
import { ABSTAIN_REASON_LABELS, type CitationDto, type UiMessage } from "../../types";
import { Markdown } from "./Markdown";

interface Props {
  messages: UiMessage[];
  onShowSource: (c: CitationDto, siblings?: CitationDto[]) => void;
  onShowInspector: () => void;
  onPickSuggestion: (prompt: string) => void;
  /** (index, editedText); resolve false to keep the editor open on failure. */
  onEditResend: (index: number, editedText: string) => void | Promise<boolean>;
  onRegenerate: () => void;
  /** While streaming, Edit is disabled (global, not per-message m.streaming). */
  streaming?: boolean;
  /** While busy (e.g. branch finishing), Edit/Regenerate are disabled. */
  busy?: boolean;
  /** Optional: citation currently open in the drawer (adds .cite-current).
   *  Archived callers omit it; behaviour is unchanged without it. */
  currentCitation?: CitationDto | null;
  /** Optional: wired to the empty-state "Add a document" button, rendered
   *  only when a caller actually provides it (never invented here). */
  onAddDocument?: () => void;
}

const SUGGESTIONS = ["What is Rust?", "Summarize my documents", "Write a haiku about autumn"];

/** Thinking: Broom sunken card (.thinking). Closed by default (as
 *  archived); summary mirrors the native <details> open state. Body is
 *  the model text verbatim, shown as numbered mono lines. */
function Thinking({ text }: { text: string }) {
  const [open, setOpen] = useState(false);
  return (
    <details className="thinking" style={{ marginBottom: 12 }} onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary className="thinking-summary">
        Thinking
        <span className="thinking-state">{open ? "Shown" : "Hidden"}</span>
      </summary>
      <div className="thinking-body">
        <div className="mono" style={{ whiteSpace: "pre-wrap", lineHeight: 1.6 }}>
          {text.split("\n").map((line, i) => (
            <div key={i}>
              <span style={{ opacity: 0.7 }}>{String(i + 1).padStart(2, "0")}  </span>
              {line}
            </div>
          ))}
        </div>
        <p className="caption">Reasoning (model text, verbatim)</p>
      </div>
    </details>
  );
}

export function MessageList({
  messages,
  onShowSource,
  onShowInspector,
  onPickSuggestion,
  onEditResend,
  onRegenerate,
  streaming,
  busy,
  currentCitation,
  onAddDocument,
}: Props) {
  // Single inline editor: the index being edited (null = none) + its draft.
  // Clicking Edit on another message replaces both.
  const [editingIndex, setEditingIndex] = useState<number | null>(null);
  const [editText, setEditText] = useState("");
  const [editBusy, setEditBusy] = useState(false);

  function openEditor(index: number, content: string) {
    setEditingIndex(index);
    setEditText(content);
  }
  function cancelEdit() {
    setEditingIndex(null);
    setEditText("");
  }
  async function submitEdit() {
    if (editingIndex === null || editBusy || !editText.trim()) return;
    const index = editingIndex;
    setEditBusy(true);
    try {
      const ok = await onEditResend(index, editText);
      if (ok !== false) cancelEdit(); // false = truncate failed; keep draft open
    } finally {
      setEditBusy(false);
    }
  }

  const isCurrent = (c: CitationDto) =>
    !!currentCitation &&
    c.chunk_id === currentCitation.chunk_id &&
    c.document_id === currentCitation.document_id;

  return (
    <div className="msg">
      {messages.length === 0 && (
        <div
          style={{
            background: "var(--sunken)",
            borderRadius: "var(--radius-surface)",
            padding: 16,
            display: "grid",
            gap: 12,
          }}
        >
          <h2 style={{ fontSize: 17 }}>No messages yet</h2>
          <p style={{ color: "var(--muted-strong)" }}>
            A private assistant that runs entirely on this machine. Chat freely, or switch to{" "}
            <strong>Ask my documents</strong> for answers checked against your own files.
          </p>
          {onAddDocument && (
            <div>
              <button type="button" onClick={onAddDocument} className="btn btn-soft">
                Add a document
              </button>
            </div>
          )}
          <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
            {SUGGESTIONS.map((s) => (
              <button key={s} type="button" onClick={() => onPickSuggestion(s)} className="btn btn-soft">
                {s}
              </button>
            ))}
          </div>
          <div>
            <button type="button" onClick={onShowInspector} className="text-btn">
              Show what the model saw
            </button>
          </div>
        </div>
      )}

      {messages.map((m, idx) => (
        <div key={m.id}>
          <div>
            <span className="msg-who">{m.role === "user" ? "You" : "Assistant"}</span>
            {m.role === "assistant" && <span className="who-note">  local model, not a person</span>}
          </div>

          {m.role === "user" && editingIndex === idx ? (
            <div style={{ marginTop: 8 }}>
              <textarea
                className="control-textarea w-full"
                autoFocus
                rows={Math.min(3, Math.max(2, editText.split("\n").length))}
                value={editText}
                aria-label="Edit message"
                disabled={editBusy}
                onChange={(e) => setEditText(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Escape") {
                    // Best-effort: the App window Esc listener runs after the
                    // React root, but it only stops generation, which is
                    // harmless while not streaming.
                    e.preventDefault();
                    e.stopPropagation();
                    cancelEdit();
                  } else if (e.key === "Enter" && e.ctrlKey) {
                    e.preventDefault();
                    e.stopPropagation();
                    void submitEdit();
                  }
                }}
              />
              <div style={{ marginTop: 8, display: "flex", flexWrap: "wrap", gap: 8 }}>
                <button
                  type="button"
                  onClick={() => void submitEdit()}
                  disabled={editBusy || !editText.trim()}
                  className="btn btn-primary"
                >
                  Resend edited message
                </button>
                <button type="button" onClick={cancelEdit} disabled={editBusy} className="btn btn-ghost">
                  Cancel
                </button>
              </div>
            </div>
          ) : m.role === "user" ? (
            <div className="msg-user msg-text w-full" style={{ marginTop: 8, whiteSpace: "pre-wrap" }}>
              {m.content}
            </div>
          ) : m.abstained ? (
            <section
              className="alert"
              role="note"
              style={{ marginTop: 8, background: "var(--warn-subtle)" }}
            >
              <div>
                <span className="alert-tag" style={{ color: "var(--ink)" }}>
                  {m.abstainReason ?? "abstained"}
                </span>
              </div>
              <h3 style={{ color: "var(--ink)" }}>No supported answer</h3>
              <p style={{ color: "var(--ink)" }}>
                {ABSTAIN_REASON_LABELS[m.abstainReason ?? ""] ??
                  "The sources do not support an answer."}{" "}
                Add a document, or rephrase the question.
              </p>
            </section>
          ) : (
            <div className="answer w-full" style={{ marginTop: 8 }}>
              {m.thinking && <Thinking text={m.thinking} />}
              {m.content ? <Markdown text={m.content} /> : null}
              {m.streaming && m.content ? <span className="stream-mark" aria-hidden /> : null}
              {m.streaming && (
                <div className="stream-status" style={{ marginTop: 8 }}>
                  <span className="dot dot-live" aria-hidden />
                  Streaming answer
                  {!m.content ? <span className="stream-mark" aria-hidden /> : null}
                </div>
              )}
            </div>
          )}

          {m.citations && m.citations.length > 0 && (
            <div style={{ marginTop: 10, display: "flex", flexWrap: "wrap", alignItems: "center", gap: 6 }}>
              <span className="caption">Sources:</span>
              {m.citations.map((c, i) => (
                <button
                  key={`${c.chunk_id}-${i}`}
                  type="button"
                  onClick={() => onShowSource(c, m.citations ?? [c])}
                  title={`${c.breadcrumb} — “${c.quote}”`}
                  className={isCurrent(c) ? "cite cite-current" : "cite"}
                >
                  [{c.chunk_id}] {c.breadcrumb}
                </button>
              ))}
            </div>
          )}

          {m.error && (
            <section className="alert alert-error" role="alert" style={{ marginTop: 10 }}>
              <div>
                <span className="alert-tag">Error state</span>
              </div>
              <h3>Generation failed</h3>
              <p>{m.error}</p>
              <p>Check the model in Settings, then use Try again below.</p>
            </section>
          )}

          {m.stats && !m.streaming && (
            <div className="caption mono num" style={{ marginTop: 8, textAlign: "left" }}>
              {m.stats}
            </div>
          )}

          {!m.streaming && editingIndex !== idx && (
            <div className="msg-actions" style={{ marginTop: 8 }}>
              <button
                type="button"
                onClick={() => void navigator.clipboard.writeText(m.content)}
                title="Copy message"
                aria-label="Copy message"
                className="btn btn-soft"
              >
                <Copy size={13} /> Copy answer
              </button>
              {m.role === "user" && (
                <button
                  type="button"
                  onClick={() => openEditor(idx, m.content)}
                  disabled={!!streaming || !!busy}
                  aria-label={`Edit and resend: ${m.content.slice(0, 60)}`}
                  title={busy ? "Finishing branch…" : streaming ? "Wait for the current reply to finish" : "Edit and resend (replaces from here)"}
                  className="btn btn-soft"
                >
                  <Pencil size={13} /> Edit and resend
                </button>
              )}
              {m.role === "assistant" &&
                messages[messages.length - 1].id === m.id &&
                messages.some((x) => x.role === "user") && (
                  <button
                    type="button"
                    onClick={onRegenerate}
                    disabled={!!busy}
                    title={busy ? "Finishing branch…" : "Regenerate last answer"}
                    className="btn btn-soft"
                  >
                    <RotateCcw size={13} /> {m.error ? "Try again" : "Regenerate answer"}
                  </button>
                )}
            </div>
          )}
        </div>
      ))}
    </div>
  );
}
