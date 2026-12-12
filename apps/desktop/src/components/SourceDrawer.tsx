import { BadgeCheck, X } from "lucide-react";
import type { CitationDto } from "../types";

/** Source drawer: the exact passage a citation was validated against, with
 *  the verbatim quote highlighted (spec §2 flow 3, §4 acceptance). */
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
      style={{ background: "var(--min-panel)", borderLeft: "1px solid var(--min-border)", boxShadow: "var(--min-shadow)" }}
    >
      <div className="flex items-start justify-between gap-3 border-b border-zinc-200 p-4 dark:border-zinc-800">
        <div>
          <div className="text-xs font-medium tracking-wide text-zinc-500 uppercase dark:text-zinc-400">
            Source [{citation.chunk_id}]
          </div>
          <div className="mt-1 text-sm font-semibold">{citation.breadcrumb}</div>
        </div>
        <button
          onClick={onClose}
          aria-label="Close source drawer"
          className="rounded-md p-1.5 text-zinc-500 hover:bg-zinc-100 hover:text-zinc-800 dark:hover:bg-zinc-800 dark:hover:text-zinc-100"
        >
          <X size={18} />
        </button>
      </div>
      <div className="space-y-3 overflow-y-auto p-4">
        <p className="flex items-center gap-1.5 text-xs font-medium text-emerald-700 dark:text-emerald-400">
          <BadgeCheck size={15} />
          Quote found verbatim in this passage (mechanically checked)
        </p>
        <blockquote className="rounded-lg bg-zinc-50 p-3 text-sm text-zinc-600 italic dark:bg-zinc-800/60 dark:text-zinc-300">
          “{citation.quote}”
        </blockquote>
        <div className="text-xs font-medium tracking-wide text-zinc-500 uppercase dark:text-zinc-400">
          Exact passage
        </div>
        <p className="text-sm leading-relaxed whitespace-pre-wrap">
          {idx >= 0 ? (
            <>
              {citation.text.slice(0, idx)}
              <mark className="box-decoration-clone rounded px-0.5 text-inherit" style={{ background: "rgb(34 211 238 / 0.35)" }}>
                {citation.quote}
              </mark>
              {citation.text.slice(idx + citation.quote.length)}
            </>
          ) : (
            citation.text
          )}
        </p>
      </div>
      <div className="mt-auto border-t border-zinc-200 p-4 text-xs text-zinc-500 dark:border-zinc-800 dark:text-zinc-400">
        Chunk {citation.chunk_id} · Document {citation.document_id}
      </div>
    </aside>
  );
}
