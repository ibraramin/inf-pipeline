import type { CitationDto } from "../../types";

export function SourceDrawer({
  citation,
  onClose,
  index,
  total,
  siblings,
  onSelectSource,
}: {
  citation: CitationDto | null;
  onClose: () => void;
  /** Optional Broom position/nav data; archived two-prop callers omit these. */
  index?: number;
  total?: number;
  siblings?: CitationDto[];
  onSelectSource?: (c: CitationDto) => void;
}) {
  if (!citation) return null;
  const idx = citation.text.indexOf(citation.quote);
  const sibs = siblings ?? [];
  const foundIndex = sibs.findIndex(
    (s) => s.chunk_id === citation.chunk_id && s.document_id === citation.document_id,
  );
  const n = index ?? (foundIndex >= 0 ? foundIndex + 1 : undefined);
  const totalN = total ?? (sibs.length > 0 ? sibs.length : undefined);
  const others = sibs.filter(
    (s) => !(s.chunk_id === citation.chunk_id && s.document_id === citation.document_id),
  );

  return (
    <aside aria-label="Source passage" className="drawer">
      <div className="drawer-head">
        <h2>
          {n !== undefined && totalN !== undefined
            ? `Source ${n} of ${totalN}`
            : `Source [${citation.chunk_id}]`}
        </h2>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close source drawer"
          className="btn btn-ghost btn-close"
        >
          Close
        </button>
      </div>

      <div className="source-name">{citation.breadcrumb}</div>

      {idx >= 0 ? (
        <p className="valid-badge" style={{ justifySelf: "start" }}>
          <span className="dot dot-ok" aria-hidden />
          Quote verified in chunk {citation.chunk_id}
        </p>
      ) : (
        <p className="tag-chip" style={{ justifySelf: "start" }}>
          Quote in chunk {citation.chunk_id}
        </p>
      )}

      <blockquote className="quote-box">
        <p>
          {idx >= 0 ? (
            <>
              {citation.text.slice(0, idx)}
              <mark>{citation.quote}</mark>
              {citation.text.slice(idx + citation.quote.length)}
            </>
          ) : (
            citation.text
          )}
        </p>
      </blockquote>

      <p className="caption mono">
        Chunk {citation.chunk_id} · Document {citation.document_id}
      </p>

      {others.length > 0 ? (
        <div>
          <div
            className="drawer-sub"
            style={{ fontFamily: "var(--font-mono)", fontSize: 14, fontWeight: 600 }}
          >
            Other sources
          </div>
          {others.map((s, i) => (
            <div key={`${s.chunk_id}-${s.document_id}-${i}`} className="source-alt" style={{ marginTop: 8 }}>
              <button
                type="button"
                onClick={() => onSelectSource?.(s)}
                title={`${s.breadcrumb} — “${s.quote}”`}
                className="cite"
              >
                [{s.chunk_id}]
              </button>
              <button type="button" onClick={() => onSelectSource?.(s)} className="text-btn">
                {s.breadcrumb}
              </button>
            </div>
          ))}
        </div>
      ) : null}
    </aside>
  );
}
