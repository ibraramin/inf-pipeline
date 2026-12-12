import { AlertCircle, Copy, Info, Pencil, RotateCcw } from "lucide-react";
import { ABSTAIN_REASON_LABELS, type CitationDto, type UiMessage } from "../../types";
import { MinervaMark } from "../../components/ui";
import { Markdown } from "./Markdown";

interface Props {
  messages: UiMessage[];
  onShowSource: (c: CitationDto) => void;
  onShowInspector: () => void;
  onPickSuggestion: (prompt: string) => void;
  onEditResend: (m: UiMessage) => void;
  onRegenerate: () => void;
}

const SUGGESTIONS = ["What is Rust?", "Summarize my documents", "Write a haiku about autumn"];

/** Thread: hallmark restraint — user bubble is paper-2 with a hairline
 *  border; assistant answers are plain ink on paper with hairline
 *  separation. Citations are quiet underlined references (.cite-btn);
 *  opening one shows the signature source drawer. */
export function MessageList({
  messages,
  onShowSource,
  onShowInspector,
  onPickSuggestion,
  onEditResend,
  onRegenerate,
}: Props) {
  return (
    <>
      {messages.length === 0 && (
        <div className="flex min-h-[58vh] flex-col items-center justify-center py-10 text-center">
          <div className="min-rise">
            <MinervaMark size={64} />
          </div>
          <h2 className="font-display min-rise min-rise-1 mt-6 text-3xl font-bold">Ask Minerva anything</h2>
          <p className="min-rise min-rise-2 mt-3 max-w-md text-sm leading-relaxed" style={{ color: "var(--min-text-2)" }}>
            A private assistant that runs entirely on this machine. Chat freely, or
            switch to <strong>Ask my documents</strong> for answers checked against
            your own files.
          </p>
          <div className="min-rise min-rise-3 mt-6 flex flex-wrap justify-center gap-2">
            {SUGGESTIONS.map((s) => (
              <button key={s} onClick={() => onPickSuggestion(s)} className="min-chip px-4 py-2 text-sm">
                {s}
              </button>
            ))}
          </div>
          <button
            onClick={onShowInspector}
            className="mt-5 text-xs underline underline-offset-4"
            style={{ color: "var(--min-text-3)" }}
          >
            Show what the model saw
          </button>
        </div>
      )}

      {messages.map((m) => (
        <div key={m.id} className={m.role === "user" ? "flex justify-end" : "flex justify-start"}>
          <div
            style={
              m.role === "user"
                ? { background: "var(--min-surface)", border: "1px solid var(--min-border)" }
                : { background: "transparent" }
            }
            className={
              m.role === "user"
                ? "max-w-[82%] rounded-xl px-4 py-3 text-sm"
                : "w-full max-w-[92%] px-2 py-3"
            }
          >
            {m.role === "assistant" && m.abstained ? (
              <div className="flex gap-2 text-sm">
                <Info size={17} className="mt-0.5 shrink-0" style={{ color: "var(--min-accent)" }} />
                <div>
                  <div className="font-display font-bold">No supported answer</div>
                  <p className="mt-0.5" style={{ color: "var(--min-text-2)" }}>
                    {ABSTAIN_REASON_LABELS[m.abstainReason ?? ""] ??
                      "The sources do not support an answer."}{" "}
                    Add a document, or rephrase the question.
                  </p>
                </div>
              </div>
            ) : m.role === "assistant" ? (
              <>
                {m.thinking && (
                  <details
                    className="mb-3 rounded-xl p-3"
                    style={{ background: "var(--min-surface)", border: "1px solid var(--min-border)" }}
                  >
                    <summary className="cursor-pointer text-xs font-semibold" style={{ color: "var(--min-text-2)" }}>
                      Reasoning (model text, verbatim)
                    </summary>
                    <p className="mt-1 text-xs whitespace-pre-wrap" style={{ color: "var(--min-text-2)" }}>
                      {m.thinking}
                    </p>
                  </details>
                )}
                {m.content ? (
                  <Markdown text={m.content} />
                ) : (
                  <span className="text-sm" style={{ color: "var(--min-text-3)" }}>
                    {m.streaming ? "Generating…" : ""}
                  </span>
                )}
                {m.streaming && (
                  <span
                    className="ml-1 inline-block h-4 w-2 animate-pulse align-middle"
                    style={{ background: "var(--min-text)" }}
                    aria-hidden
                  />
                )}
              </>
            ) : (
              <span className="whitespace-pre-wrap">{m.content}</span>
            )}

            {m.citations && m.citations.length > 0 && (
              <div className="mt-2 flex flex-wrap items-center gap-1.5">
                <span className="text-xs" style={{ color: "var(--min-text-3)" }}>
                  Sources:
                </span>
                {m.citations.map((c, i) => (
                  <button
                    key={`${c.chunk_id}-${i}`}
                    onClick={() => onShowSource(c)}
                    title={`${c.breadcrumb} — “${c.quote}”`}
                    className="cite-btn px-1.5 py-0.5 text-xs"
                  >
                    [{c.chunk_id}] {c.breadcrumb}
                  </button>
                ))}
              </div>
            )}

            {m.error && (
              <div
                className="mt-2 flex gap-2 rounded-xl p-3 text-sm"
                style={{ border: "1px solid var(--min-border)", background: "var(--min-surface)" }}
              >
                <AlertCircle size={17} className="mt-0.5 shrink-0 text-red-600 dark:text-red-400" />
                <div>
                  <div className="font-display font-bold">Generation failed</div>
                  <p className="mt-0.5">{m.error}</p>
                  <p className="mt-0.5 text-xs" style={{ color: "var(--min-text-3)" }}>
                    Check the model in Settings, then use Try again below.
                  </p>
                </div>
              </div>
            )}

            {m.stats && !m.streaming && (
              <div className="mt-2 font-mono text-[11px]" style={{ color: "var(--min-text-3)" }}>
                {m.stats}
              </div>
            )}

            {!m.streaming && (
              <div className="mt-1.5 flex gap-1" style={{ color: "var(--min-text-3)" }}>
                <button
                  onClick={() => void navigator.clipboard.writeText(m.content)}
                  title="Copy message"
                  className="rounded-full p-1.5 transition-colors hover:bg-[var(--min-elevated)]"
                >
                  <span className="flex items-center gap-1 px-0.5 text-xs font-medium">
                    <Copy size={13} /> Copy
                  </span>
                </button>
                {m.role === "user" && (
                  <button
                    onClick={() => onEditResend(m)}
                    aria-label={`Edit and resend: ${m.content.slice(0, 60)}`}
                    title="Edit and resend (replaces from here)"
                    className="rounded-full p-1.5 transition-colors hover:bg-[var(--min-elevated)]"
                    style={{ color: "var(--min-text-2)" }}
                  >
                    <Pencil size={13} />
                  </button>
                )}
                {m.role === "assistant" &&
                  messages[messages.length - 1].id === m.id &&
                  messages.some((x) => x.role === "user") && (
                    <button
                      onClick={onRegenerate}
                      title="Regenerate last answer"
                      className={
                        m.error
                          ? "min-btn-primary flex items-center gap-1 px-2.5 py-1 text-xs"
                          : "rounded-full p-1.5 transition-colors hover:bg-[var(--min-elevated)]"
                      }
                    >
                      <span className="flex items-center gap-1 px-0.5 text-xs font-medium">
                        <RotateCcw size={13} /> {m.error ? "Try again" : "Regenerate"}
                      </span>
                    </button>
                  )}
              </div>
            )}
          </div>
        </div>
      ))}
    </>
  );
}
