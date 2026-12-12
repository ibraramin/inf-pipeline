import { BadgeCheck, X } from "lucide-react";
import type { CitationDto } from "../../types";

/** Source drawer — the hallmark product signature: a right-side framed
 *  panel (paper-2, hairline left rule) with the verified quote highlighted
 *  in accent-soft/accent-soft-ink beside the cited answer. */
export function SourceDrawer({
  citation,
  onClose,
}: {
  citation: CitationDto | null;
  onClose: () => void;
}) {
  if (!citation) return null;
  const idx = citation.text.indexOf(citation.quote);
  return (
    <aside
      aria-label="Source passage"
      className="flex h-full w-[380px] max-w-[92vw] shrink-0 flex-col"
      style={{ background: "var(--min-surface)", borderLeft: "1px solid var(--min-border)" }}
    >
      <div
        className="flex items-start justify-between gap-3 p-5"
        style={{ borderBottom: "1px solid var(--min-text)" }}
      >
        <div>
          <div
            className="text-xs font-semibold tracking-wide uppercase"
            style={{ color: "var(--min-accent-soft-ink)" }}
          >
            Source [{citation.chunk_id}]
          </div>
          <div className="font-display mt-1 text-base font-bold">{citation.breadcrumb}</div>
        </div>
        <button
          onClick={onClose}
          aria-label="Close source drawer"
          className="min-btn-ghost p-1.5"
          style={{ color: "var(--min-text-3)" }}
        >
          <X size={18} />
        </button>
      </div>
      <div className="space-y-4 overflow-y-auto p-5">
        <p
          className="inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-semibold"
          style={{ background: "var(--min-accent-soft)", color: "var(--min-accent-soft-ink)" }}
        >
          <BadgeCheck size={15} />
          Quote verified in source
        </p>
        <blockquote
          className="pt-3 text-sm leading-relaxed italic"
          style={{ borderTop: "1px solid var(--min-text)", color: "var(--min-text-2)" }}
        >
          “{citation.quote}”
        </blockquote>
        <div
          className="text-xs font-semibold tracking-wide uppercase"
          style={{ color: "var(--min-text-3)" }}
        >
          Exact passage
        </div>
        <p className="max-w-[65ch] text-sm leading-relaxed whitespace-pre-wrap">
          {idx >= 0 ? (
            <>
              {citation.text.slice(0, idx)}
              <mark
                className="box-decoration-clone rounded px-0.5"
                style={{ background: "var(--min-accent-soft)", color: "var(--min-accent-soft-ink)" }}
              >
                {citation.quote}
              </mark>
              {citation.text.slice(idx + citation.quote.length)}
            </>
          ) : (
            citation.text
          )}
        </p>
        <p className="text-xs leading-relaxed" style={{ color: "var(--min-text-3)" }}>
          The highlighted words were found verbatim in this retrieved passage — that check is
          what makes the citation worth reading.
        </p>
      </div>
      <div
        className="mt-auto p-4 font-mono text-xs"
        style={{ borderTop: "1px solid var(--min-border)", color: "var(--min-text-3)" }}
      >
        Chunk {citation.chunk_id} · Document {citation.document_id}
      </div>
    </aside>
  );
}
