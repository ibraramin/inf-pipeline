import { useEffect, useState } from "react";
import { Loader2, Search } from "lucide-react";
import { backend } from "../../bridge";
import type { InspectorHitDto } from "../../types";
import { Btn } from "../../components/ui";

function fmt(v: number | null, digits = 3): string {
  return v === null ? "—" : v.toFixed(digits);
}

/** Retrieval inspector: what the model saw, with per-source ranks/scores
 *  behind the fused order. */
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
  const [lastRun, setLastRun] = useState<{
    query: string;
    limit: number;
    rerank: boolean;
    count: number;
  } | null>(null);

  async function run() {
    const q = query;
    const r = rerank;
    const limit = 10;
    setBusy(true);
    setError(null);
    try {
      const results = await backend.inspect(q, limit, r);
      setHits(results);
      setLastRun({ query: q, limit, rerank: r, count: results.length });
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

  const maxRrf = hits.length > 0 ? Math.max(...hits.map((h) => h.rrf_score), 0) : 0;

  return (
    <div className="mx-auto flex min-h-0 w-full max-w-5xl flex-1 flex-col overflow-y-auto p-6 max-[700px]:flex-none max-[700px]:overflow-visible">
      <h2 className="mono20">Retrieval inspector</h2>
      <p className="muted mt-2 max-w-2xl text-sm">
        Show what the model saw: the passages retrieved for a query, in fused
        order. <strong>FTS</strong> is the keyword ranking, <strong>dense</strong> is
        vector similarity (cosine), <strong>RRF</strong> fuses both rankings, and{" "}
        <strong>reranking</strong> is a second pass that re-orders the best matches.
      </p>

      {devMode && effective && (
        <section className="sunken mt-5 p-5">
          <h3 className="font-mono text-sm font-bold">Dev mode — effective retrieval</h3>
          <dl className="mt-3 grid grid-cols-2 gap-3 text-sm sm:grid-cols-4">
            <div><dt className="mono12 muted">rag.top_k</dt><dd className="font-mono">{effective.top_k}</dd></div>
            <div><dt className="mono12 muted">rag.candidates</dt><dd className="font-mono">{effective.candidates}</dd></div>
            <div><dt className="mono12 muted">rag.rrf_k</dt><dd className="font-mono">{effective.rrf_k}</dd></div>
            <div><dt className="mono12 muted">rerank</dt><dd className="font-mono">{effective.rerank}</dd></div>
          </dl>
          <p className="mono12 muted mt-2">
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
        <label className="min-w-64 flex-1 text-xs font-semibold">
          Query
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            className="control-input mt-1 w-full px-3 py-2 text-sm"
          />
        </label>
        <label className="switch-row pb-2 text-sm">
          <input
            type="checkbox"
            checked={rerank}
            onChange={(e) => setRerank(e.target.checked)}
          />
          <span className="switch"><span className="thumb" /></span>
          Rerank (second pass)
        </label>
        <Btn variant="primary" type="submit" disabled={busy} className="px-4 py-2 text-sm">
          {busy ? <Loader2 size={15} className="animate-spin" /> : <Search size={15} />}
          Inspect
        </Btn>
        <Btn type="button" onClick={() => onAskInChat(query)} className="btn-soft px-4 py-2 text-sm">
          Ask in chat
        </Btn>
      </form>

      {lastRun && (
        <p className="mono12 muted meta-line mt-3">
          Query: {lastRun.query} · {lastRun.count} chunks shown · rerank{" "}
          {lastRun.rerank ? "on" : "off"} · top-k {lastRun.limit}
        </p>
      )}

      {error && (
        <p className="danger mt-5 text-sm" role="alert">{error}</p>
      )}

      {ran && hits.length === 0 && !error && (
        <div className="sunken empty-state mt-5 p-5">
          <p className="text-sm">
            No passages matched. With no sources retrieved, document questions
            abstain instead of answering.
          </p>
        </div>
      )}

      {hits.length > 0 && (
        <>
          <div className="table-wrap mt-5 overflow-x-auto">
            <table className="w-full text-left text-sm" style={{ minWidth: 520 }}>
              <thead>
                <tr>
                  <th scope="col">Chunk</th>
                  <th scope="col">Passage</th>
                  <th scope="col" className="num">FTS rank</th>
                  <th scope="col" className="num">Dense rank</th>
                  <th scope="col" className="num">Cosine</th>
                  <th scope="col" className="num">Fused (RRF)</th>
                  <th scope="col" className="num">Rerank</th>
                </tr>
              </thead>
              <tbody>
                {hits.map((h, i) => {
                  const pct = maxRrf > 0 ? Math.min(100, Math.max(0, (h.rrf_score / maxRrf) * 100)) : 0;
                  return (
                    <tr key={h.chunk_id} className="align-top">
                      <td>
                        <span className="font-semibold">{h.breadcrumb}</span>
                        {h.heading_path && h.heading_path !== h.breadcrumb && (
                          <span className="mono12 muted block">{h.heading_path}</span>
                        )}
                        <span className="mono12 muted block">#{i + 1}</span>
                      </td>
                      <td className="muted">{h.text}</td>
                      <td className="num font-mono">{h.fts_rank ?? "—"}</td>
                      <td className="num font-mono">{h.vector_rank ?? "—"}</td>
                      <td className="num font-mono">{fmt(h.vector_score)}</td>
                      <td className="num font-mono">
                        <span
                          className="score-bar"
                          style={{ width: `${pct}%` }}
                          aria-hidden="true"
                        >
                          <span className="score-bar-fill" style={{ width: "100%" }} />
                        </span>{" "}
                        {fmt(h.rrf_score, 4)}
                      </td>
                      <td className="num font-mono">{fmt(h.rerank_score)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <p className="mono12 muted mt-2">
            Bars are scaled relative to the highest RRF score in these results;
            the printed number is the actual RRF score, and the bar and the
            printed number always appear together.
          </p>
        </>
      )}
    </div>
  );
}
