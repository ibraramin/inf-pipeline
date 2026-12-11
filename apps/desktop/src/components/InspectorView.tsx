import { useEffect, useState } from "react";
import { Loader2, Search } from "lucide-react";
import { backend } from "../bridge";
import type { InspectorHitDto } from "../types";

function fmt(v: number | null, digits = 3): string {
  return v === null ? "—" : v.toFixed(digits);
}

/** Retrieval inspector (spec §2 flow 4): what the model saw, with the
 *  per-source ranks and scores behind the fused order. */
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
    // Run once on open with the seed query (screenshot + first paint).
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div className="mx-auto w-full max-w-5xl p-5">
      <h2 className="text-base font-semibold">Retrieval inspector</h2>
      <p className="mt-1 max-w-2xl text-sm text-zinc-600 dark:text-zinc-300">
        Show what the model saw: the passages retrieved for a query, in fused
        order. <strong>FTS</strong> is the keyword ranking, <strong>dense</strong> is
        vector similarity (cosine), <strong>RRF</strong> fuses both rankings, and{" "}
        <strong>reranking</strong> is a second pass that re-orders the best matches.
      </p>

      {devMode && effective && (
        <section className="mt-4 rounded-xl border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900">
          <h3 className="text-sm font-semibold">Dev mode — effective retrieval</h3>
          <dl className="mt-2 grid grid-cols-2 gap-2 text-sm sm:grid-cols-4">
            <div><dt className="font-mono text-xs text-zinc-500">rag.top_k</dt><dd>{effective.top_k}</dd></div>
            <div><dt className="font-mono text-xs text-zinc-500">rag.candidates</dt><dd>{effective.candidates}</dd></div>
            <div><dt className="font-mono text-xs text-zinc-500">rag.rrf_k</dt><dd>{effective.rrf_k}</dd></div>
            <div><dt className="font-mono text-xs text-zinc-500">rerank</dt><dd>{effective.rerank}</dd></div>
          </dl>
          <p className="mt-2 text-xs text-zinc-500">
            Token ids are not exposed by the engine, so nothing here claims them.
          </p>
        </section>
      )}

      <form
        className="mt-4 flex flex-wrap items-end gap-3"
        onSubmit={(e) => {
          e.preventDefault();
          void run();
        }}
      >
        <label className="min-w-64 flex-1 text-xs font-medium text-zinc-500 uppercase dark:text-zinc-400">
          Query
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            className="mt-1 w-full rounded-lg border border-zinc-300 bg-white px-3 py-2 text-sm normal-case dark:border-zinc-700 dark:bg-zinc-900"
          />
        </label>
        <label className="flex items-center gap-2 pb-2 text-sm">
          <input type="checkbox" checked={rerank} onChange={(e) => setRerank(e.target.checked)} />
          Rerank (second pass)
        </label>
        <button
          type="submit"
          disabled={busy}
          className="flex items-center gap-1.5 rounded-lg bg-sky-600 px-3 py-2 text-sm font-medium text-white disabled:opacity-50"
        >
          {busy ? <Loader2 size={15} className="animate-spin" /> : <Search size={15} />}
          Inspect
        </button>
        <button
          type="button"
          onClick={() => onAskInChat(query)}
          className="rounded-lg border border-zinc-300 px-3 py-2 text-sm dark:border-zinc-700"
        >
          Ask in chat
        </button>
      </form>

      {error && (
        <p className="mt-4 rounded-lg bg-red-50 p-3 text-sm text-red-800 dark:bg-red-950 dark:text-red-200">
          {error}
        </p>
      )}

      {ran && hits.length === 0 && !error && (
        <p className="mt-4 text-sm text-zinc-600 dark:text-zinc-300">
          No passages matched. With no sources retrieved, document questions
          abstain instead of answering.
        </p>
      )}

      {hits.length > 0 && (
        <div className="mt-4 overflow-x-auto rounded-xl border border-zinc-200 dark:border-zinc-800">
          <table className="w-full text-left text-sm">
            <thead className="bg-zinc-50 text-xs tracking-wide text-zinc-500 uppercase dark:bg-zinc-900 dark:text-zinc-400">
              <tr>
                <th className="px-3 py-2">#</th>
                <th className="px-3 py-2">Source</th>
                <th className="px-3 py-2">Passage</th>
                <th className="px-3 py-2">FTS rank</th>
                <th className="px-3 py-2">Dense rank</th>
                <th className="px-3 py-2">Cosine</th>
                <th className="px-3 py-2">RRF</th>
                <th className="px-3 py-2">Rerank</th>
              </tr>
            </thead>
            <tbody>
              {hits.map((h, i) => (
                <tr key={h.chunk_id} className="border-t border-zinc-100 align-top dark:border-zinc-800/70">
                  <td className="px-3 py-2 text-zinc-500">{i + 1}</td>
                  <td className="max-w-44 px-3 py-2 font-medium">{h.breadcrumb}</td>
                  <td className="max-w-md px-3 py-2 text-zinc-600 dark:text-zinc-300">{h.text}</td>
                  <td className="px-3 py-2">{h.fts_rank ?? "—"}</td>
                  <td className="px-3 py-2">{h.vector_rank ?? "—"}</td>
                  <td className="px-3 py-2">{fmt(h.vector_score)}</td>
                  <td className="px-3 py-2">{fmt(h.rrf_score, 4)}</td>
                  <td className="px-3 py-2">{fmt(h.rerank_score)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
