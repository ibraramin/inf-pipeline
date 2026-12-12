import type { RefObject } from "react";
import { FilePlus2 } from "lucide-react";
import type { ModelDto } from "../../types";

interface Props {
  input: string;
  onInputChange: (v: string) => void;
  mode: "chat" | "ask";
  /** When provided, renders the compact Chat|Ask segmented toggle in the
   *  composer row (relocated from the chat header; same setMode semantics).
   *  Omitted by other callers → no toggle rendered. */
  onModeChange?: (mode: "chat" | "ask") => void;
  streaming: boolean;
  /** True while a branch operation is finishing; disables Send (textarea
   *  stays enabled so the draft is preserved). Optional/back-compatible. */
  busy?: boolean;
  activeMode: "chat" | "ask";
  composerRef: RefObject<HTMLTextAreaElement | null>;
  onSubmit: () => void;
  onStop: () => void;
  onOpenDocuments?: () => void;
  /** Current chat model + chat-capable choices; change handler keeps the
   *  archived ChatView guard (chat-capable only, then App/static-settings
   *  write) so moving the picker here changes no wiring. */
  modelValue?: string;
  chatModels?: ModelDto[];
  onModelChange?: (id: string) => void;
  /** Stored `chat.thinking` config toggle (archived wiring: a static
   *  settings write via ChatView, not a per-request parameter). */
  thinking?: boolean;
  onThinkingChange?: (next: boolean) => void;
}

/** Broom composer: bold Message label, mode hint, textarea, then a row with
 *  the model picker, thinking switch, and the send/stop action right-aligned.
 *  Ask-mode runs to completion honestly labelled (disabled "Working…");
 *  chat mode shows Stop while streaming. Enter sends, Shift+Enter newlines. */
export function Composer({
  input,
  onInputChange,
  mode,
  onModeChange,
  streaming,
  busy = false,
  activeMode,
  composerRef,
  onSubmit,
  onStop,
  onOpenDocuments,
  modelValue = "",
  chatModels = [],
  onModelChange,
  thinking = false,
  onThinkingChange,
}: Props) {
  return (
    <form
      className="composer grid w-full gap-3"
      onSubmit={(e) => {
        e.preventDefault();
        onSubmit();
      }}
    >
      <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <label htmlFor="composer" className="composer-label shrink-0 font-bold" style={{ color: "var(--ink)" }}>
          Message
        </label>
        <p className="composer-hint muted text-sm" style={{ color: "var(--muted)" }}>
          {mode === "ask"
            ? "Ask about the documents on this machine. Citations appear with the answer."
            : "Ask the local model. Nothing leaves this machine."}
        </p>
      </div>
      <textarea
        id="composer"
        ref={composerRef}
        value={input}
        onChange={(e) => onInputChange(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            onSubmit();
          }
        }}
        rows={2}
        placeholder={
          mode === "ask"
            ? "Ask a question over your documents… (Enter to send)"
            : "Message the local model… (Enter to send, Shift+Enter for a new line)"
        }
        className="control-textarea w-full"
        style={{ minHeight: 64, fontSize: 16 }}
      />
      <div className="composer-row flex flex-wrap items-center gap-3">
        {onOpenDocuments && (
          <button
            type="button"
            onClick={onOpenDocuments}
            title="Add documents to ask questions over"
            aria-label="Add documents"
            className="btn btn-soft inline-flex items-center justify-center gap-1.5"
          >
            <FilePlus2 size={18} />
          </button>
        )}
        {onModeChange && (
          <div
            className="segmented sunken flex shrink-0 items-center rounded-[10px] p-0.5"
            role="radiogroup"
            aria-label="Answer mode"
          >
            {(["chat", "ask"] as const).map((mo) => (
              <button
                key={mo}
                type="button"
                role="radio"
                aria-checked={mode === mo}
                onClick={() => onModeChange(mo)}
                className={
                  mode === mo
                    ? "segmented-option active surface inline-flex h-8 items-center rounded-[8px] px-2.5 text-sm font-semibold"
                    : "segmented-option inline-flex h-8 items-center rounded-[8px] px-2.5 text-sm font-semibold"
                }
              >
                {mo === "chat" ? "Chat" : "Ask my documents"}
              </button>
            ))}
          </div>
        )}
        <label className="field flex items-center gap-2 text-left text-xs font-semibold">
          <span className="muted" style={{ color: "var(--muted)" }}>Model</span>
          <select
            value={modelValue}
            onChange={(e) => onModelChange?.(e.target.value)}
            className="control-select"
            aria-label="Chat model"
            title="Model used for chat"
          >
            {chatModels.length === 0 && modelValue && <option value={modelValue}>{modelValue}</option>}
            {modelValue && chatModels.length > 0 && !chatModels.some((m) => m.id === modelValue) && (
              <option value={modelValue} disabled>
                {modelValue} (not a chat model)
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
        <label className="field switch-row flex items-center gap-2 text-xs font-semibold">
          <span>Thinking</span>
          <input
            type="checkbox"
            role="switch"
            aria-checked={thinking}
            aria-label="Thinking"
            checked={thinking}
            onChange={(e) => onThinkingChange?.(e.target.checked)}
          />
          <span className="switch"><span className="thumb" aria-hidden="true" /></span>
          <span aria-hidden="true">{thinking ? "On" : "Off"}</span>
        </label>
        {streaming && activeMode === "ask" ? (
          <button
            type="button"
            disabled
            title="Document questions run to completion and cannot be cancelled yet"
            className="btn btn-soft ml-auto inline-flex items-center justify-center gap-1.5"
          >
            Working…
          </button>
        ) : streaming ? (
          <button
            type="button"
            onClick={onStop}
            className="btn btn-soft ml-auto inline-flex items-center justify-center gap-1.5"
          >
            Stop generating
          </button>
        ) : busy ? (
          <button
            type="submit"
            disabled
            title="Finishing branch…"
            className="btn btn-primary ml-auto inline-flex items-center justify-center gap-1.5"
          >
            Send message
          </button>
        ) : (
          <button
            type="submit"
            aria-disabled={!input.trim()}
            className="btn btn-primary ml-auto inline-flex items-center justify-center gap-1.5"
          >
            Send message
          </button>
        )}
      </div>
    </form>
  );
}
