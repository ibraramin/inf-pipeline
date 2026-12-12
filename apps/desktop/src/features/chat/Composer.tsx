import type { RefObject } from "react";
import { FilePlus2, SendHorizontal, Square } from "lucide-react";
import { Btn } from "../../components/ui";

interface Props {
  input: string;
  onInputChange: (v: string) => void;
  mode: "chat" | "ask";
  streaming: boolean;
  activeMode: "chat" | "ask";
  composerRef: RefObject<HTMLTextAreaElement | null>;
  onSubmit: () => void;
  onStop: () => void;
  onOpenDocuments?: () => void;
}

/** Composer: ink top rule, paper field with hairline-strong border, ink pill
 *  Send (hallmark .composer/.btn). Ask-mode runs to completion honestly
 *  labelled; chat mode shows Stop while streaming. */
export function Composer({
  input,
  onInputChange,
  mode,
  streaming,
  activeMode,
  composerRef,
  onSubmit,
  onStop,
  onOpenDocuments,
}: Props) {
  return (
    <div
      className="px-5 pt-4 pb-5"
      style={{ borderTop: "1px solid var(--min-text)", background: "var(--min-panel)" }}
    >
      <form
        className="mx-auto flex max-w-3xl items-end gap-2"
        onSubmit={(e) => {
          e.preventDefault();
          onSubmit();
        }}
      >
        {onOpenDocuments && (
          <Btn
            type="button"
            onClick={onOpenDocuments}
            title="Add documents to ask questions over"
            aria-label="Add documents"
            className="shrink-0 p-3"
          >
            <FilePlus2 size={18} />
          </Btn>
        )}
        <label className="sr-only" htmlFor="composer">
          Message
        </label>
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
          className="min-input flex-1 resize-none px-4 py-3 text-sm"
        />
        {streaming && activeMode === "ask" ? (
          <button
            type="button"
            disabled
            title="Document questions run to completion and cannot be cancelled yet"
            className="inline-flex items-center gap-1.5 self-stretch rounded-full px-4 py-2 text-sm font-semibold"
            style={{ background: "var(--min-elevated)", color: "var(--min-text-2)" }}
          >
            Working…
          </button>
        ) : streaming ? (
          <button
            type="button"
            onClick={onStop}
            className="inline-flex items-center gap-1.5 self-stretch rounded-full px-4 py-2 text-sm font-semibold text-white"
            style={{ background: "var(--min-text)", color: "var(--min-bg)" }}
          >
            <Square size={15} /> Stop
          </button>
        ) : (
          <Btn variant="primary" type="submit" aria-disabled={!input.trim()} className="self-stretch px-4 py-2 text-sm">
            <SendHorizontal size={15} /> Send
          </Btn>
        )}
      </form>
    </div>
  );
}
