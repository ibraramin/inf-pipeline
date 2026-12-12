import { useEffect, useState } from "react";
import { Loader2, Search } from "lucide-react";
import { backend } from "../../bridge";
import type { InspectorHitDto } from "../../types";
import { Btn } from "../../components/ui";

function fmt(v: number | null, digits = 3): string {
  return v === null ? "—" : v.toFixed(digits);
}

/** Retrieval inspector: what the model saw, with per-source ranks/scores
 *  behind the fused order. Hallmark ruled table (ink top rule) mirrors the
 *  prototype's secondary screen. */
export function InspectorView({
  onAskInChat,
  devMode,
  effective,
}: {
  onAskInChat: (query: string) => void;
  devMode?: boolean;
  effective?: { top_k: number; candidates: number; rrf_k: number; rerank: string };
}) {
  const [query, setQuery] = useState("What is Rust?");
  const [rerank, setRerank] = useState(false);
  const [hits, setHits] = useState<InspectorHitDto[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [ran, setRan] = useState(false);

  async function run() {
    setBusy(true);
    setError(null);
    try {
      setHits(await backend.inspect(query, 10, rerank));
      setRan(true);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }

  useEffect(() => {
    void run();
    // Run once on open with the seed query.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div className="mx-auto w-full max-w-5xl p-6">
      <h2 className="font-display text-2xl font-bold">Retrieval inspector</h2>
      <div className="mt-2 h-px w-16" style={{ background: "var(--min-accent)" }} />
      <p className="mt-2 max-w-2xl text-sm" style={{ color: "var(--min-text-2)" }}>
        Show what the model saw: the passages retrieved for a query, in fused
        order. <strong>FTS</strong> is the keyword ranking, <strong>dense</strong> is
        vector similarity (cosine), <strong>RRF</strong> fuses both rankings, and{" "}
        <strong>reranking</strong> is a second pass that re-orders the best matches.
      </p>

      {devMode && effective && (
        <section className="min-card mt-5 p-5">
          <h3 className="font-display text-sm font-bold">Dev mode — effective retrieval</h3>
          <dl className="mt-3 grid grid-cols-2 gap-3 text-sm sm:grid-cols-4">
            <div><dt className="font-mono text-xs" style={{ color: "var(--min-text-3)" }}>rag.top_k</dt><dd className="font-mono">{effective.top_k}</dd></div>
            <div><dt className="font-mono text-xs" style={{ color: "var(--min-text-3)" }}>rag.candidates</dt><dd className="font-mono">{effective.candidates}</dd></div>
            <div><dt className="font-mono text-xs" style={{ color: "var(--min-text-3)" }}>rag.rrf_k</dt><dd className="font-mono">{effective.rrf_k}</dd></div>
            <div><dt className="font-mono text-xs" style={{ color: "var(--min-text-3)" }}>rerank</dt><dd className="font-mono">{effective.rerank}</dd></div>
          </dl>
          <p className="mt-2 text-xs" style={{ color: "var(--min-text-3)" }}>
            Token ids are not exposed by the engine, so nothing here claims them.
          </p>
        </section>
      )}

      <form
        className="mt-5 flex flex-wrap items-end gap-3"
        onSubmit={(e) => {
          e.preventDefault();
          void run();
        }}
      >
        <label className="min-w-64 flex-1 text-xs font-semibold uppercase" style={{ color: "var(--min-text-3)" }}>
          Query
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            className="min-input mt-1 w-full px-3 py-2 text-sm normal-case"
          />
        </label>
        <label className="flex items-center gap-2 pb-2 text-sm">
          <input type="checkbox" checked={rerank} onChange={(e) => setRerank(e.target.checked)} />
          Rerank (second pass)
        </label>
        <Btn variant="primary" type="submit" disabled={busy} className="px-4 py-2 text-sm">
          {busy ? <Loader2 size={15} className="animate-spin" /> : <Search size={15} />}
          Inspect
        </Btn>
        <Btn type="button" onClick={() => onAskInChat(query)} className="px-4 py-2 text-sm">
          Ask in chat
        </Btn>
      </form>

      {error && (
        <p className="mt-5 rounded-xl bg-red-50 p-3 text-sm text-red-800 dark:bg-red-950 dark:text-red-200">{error}</p>
      )}

      {ran && hits.length === 0 && !error && (
        <p className="mt-5 text-sm" style={{ color: "var(--min-text-2)" }}>
          No passages matched. With no sources retrieved, document questions
          abstain instead of answering.
        </p>
      )}

      {hits.length > 0 && (
        <div className="mt-5 overflow-x-auto rounded-xl" style={{ border: "1px solid var(--min-border)" }}>
          <table className="w-full min-w-[42rem] text-left text-sm">
            <thead>
              <tr>
                {["#", "Source", "Passage", "FTS rank", "Dense rank", "Cosine", "RRF", "Rerank"].map((h) => (
                  <th
                    key={h}
                    className="px-3 py-2.5 text-xs font-semibold tracking-wide whitespace-nowrap uppercase"
                    style={{
                      color: "var(--min-text)",
                      borderTop: "1px solid var(--min-text)",
                      borderBottom: "1px solid var(--min-border)",
                      background: "var(--min-surface)",
                    }}
                  >
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {hits.map((h, i) => (
                <tr key={h.chunk_id} className="align-top">
                  <td className="px-3 py-2.5 font-mono" style={{ borderBottom: "1px solid var(--min-border)", color: "var(--min-text-3)" }}>{i + 1}</td>
                  <td className="max-w-44 px-3 py-2.5 font-semibold" style={{ borderBottom: "1px solid var(--min-border)" }}>{h.breadcrumb}</td>
                  <td className="max-w-md px-3 py-2.5" style={{ borderBottom: "1px solid var(--min-border)", color: "var(--min-text-2)" }}>{h.text}</td>
                  <td className="px-3 py-2.5 font-mono" style={{ borderBottom: "1px solid var(--min-border)" }}>{h.fts_rank ?? "—"}</td>
                  <td className="px-3 py-2.5 font-mono" style={{ borderBottom: "1px solid var(--min-border)" }}>{h.vector_rank ?? "—"}</td>
                  <td className="px-3 py-2.5 font-mono" style={{ borderBottom: "1px solid var(--min-border)" }}>{fmt(h.vector_score)}</td>
                  <td className="px-3 py-2.5 font-mono" style={{ borderBottom: "1px solid var(--min-border)" }}>{fmt(h.rrf_score, 4)}</td>
                  <td className="px-3 py-2.5 font-mono" style={{ borderBottom: "1px solid var(--min-border)" }}>{fmt(h.rerank_score)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
