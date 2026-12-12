import { useEffect, useRef, useState } from "react";
import { FilePlus2, FileText, Loader2, Trash2 } from "lucide-react";
import { backend } from "../bridge";
import type { ChunkPreviewDto, DocumentDto } from "../types";
import { Markdown } from "./Markdown";

/** Documents manager (P7c): Markdown/Text/HTML only (ADR 0019), ingest
 *  progress, chunk preview, enable/disable, delete. */
export function DocumentsView() {
  const [docs, setDocs] = useState<DocumentDto[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [progress, setProgress] = useState<string | null>(null);
  const [percent, setPercent] = useState<number | null>(null);
  const [busyPath, setBusyPath] = useState(false);
  const [expandedId, setExpandedId] = useState<number | null>(null);
  const [chunks, setChunks] = useState<ChunkPreviewDto[]>([]);
  const [confirmDeleteId, setConfirmDeleteId] = useState<number | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const addDocumentRef = useRef<(() => Promise<void>) | null>(null);

  async function refresh() {
    try {
      setDocs(await backend.listDocuments());
      setError(null);
    } catch (e) {
      setError(String(e));
    }
  }

  useEffect(() => {
    void refresh();
  }, []);

  // Keybinding `docs.add` dispatches this after navigating here.
  useEffect(() => {
    const onAdd = () => void addDocumentRef.current?.();
    window.addEventListener("inf:add-documents", onAdd);
    return () => window.removeEventListener("inf:add-documents", onAdd);
  }, []);

  async function addDocument() {
    setNotice(null);
    setError(null);
    let path: string | null = null;
    try {
      path = await backend.pickDocument();
    } catch (e) {
      setError(String(e));
      return;
    }
    if (!path) return;
    setBusyPath(true);
    setProgress("Starting…");
    setPercent(0);
    try {
      const outcome = await backend.ingestDocument(path, (e) => {
        if (e.event === "progress") {
          setProgress(`${e.stage}: ${e.message}`);
          setPercent(e.percent);
        }
      });
      setNotice(
        outcome.status === "duplicate"
          ? `“${outcome.title}” is already in the index (same file contents).`
          : `Ingested “${outcome.title}” — ${outcome.chunks} chunks embedded locally.`,
      );
      await refresh();
    } catch (e) {
      setError(String(e));
    } finally {
      setBusyPath(false);
      setProgress(null);
      setPercent(null);
    }
  }

  addDocumentRef.current = addDocument;

  async function toggle(id: number, enabled: boolean) {
    await backend.setDocumentEnabled(id, enabled);
    await refresh();
  }

  async function remove(id: number) {
    await backend.deleteDocument(id);
    setConfirmDeleteId(null);
    if (expandedId === id) setExpandedId(null);
    await refresh();
  }

  async function preview(id: number) {
    if (expandedId === id) {
      setExpandedId(null);
      return;
    }
    setChunks(await backend.documentChunks(id));
    setExpandedId(id);
  }

  return (
    <div className="mx-auto w-full max-w-4xl p-5">
      <div className="flex items-center justify-between gap-3">
        <div>
          <h2 className="font-display text-2xl font-bold tracking-tight">Documents</h2>
          <div className="mt-2 h-1 w-16 rounded-full" style={{ background: "linear-gradient(90deg,#22d3ee,#0891b2)" }} />
          <p className="mt-1 text-sm text-zinc-600 dark:text-zinc-300">
            Your documents stay on this machine. Questions in “Ask my
            documents” mode answer only from these, with checked quotes.
          </p>
        </div>
        <button
          onClick={addDocument}
          disabled={busyPath}
          className="min-btn-primary flex shrink-0 items-center gap-1.5 px-4 py-2.5 text-sm disabled:opacity-50"
        >
          {busyPath ? <Loader2 size={15} className="animate-spin" /> : <FilePlus2 size={15} />}
          Add document
        </button>
      </div>

      <p className="mt-3 rounded-lg bg-zinc-100 p-3 text-xs text-zinc-600 dark:bg-zinc-900 dark:text-zinc-300">
        PDF and DOCX support isn't included yet — Markdown, plain text and HTML
        work today. Collections beyond this single library are coming in a
        later release.
      </p>

      {busyPath && (
        <div className="mt-3" role="status">
          <div className="text-sm text-zinc-600 dark:text-zinc-300">{progress}</div>
          <div className="mt-1 h-2 overflow-hidden rounded-full bg-zinc-200 dark:bg-zinc-800">
            <div
              className="h-full transition-all"
              style={{ width: `${percent ?? 0}%`, background: "linear-gradient(90deg,#0891b2,#22d3ee,#67e8f9)" }}
            />
          </div>
        </div>
      )}
      {notice && (
        <p className="mt-3 rounded-lg bg-emerald-50 p-3 text-sm text-emerald-800 dark:bg-emerald-950 dark:text-emerald-200">
          {notice}
        </p>
      )}
      {error && (
        <p className="mt-3 rounded-lg bg-red-50 p-3 text-sm text-red-800 dark:bg-red-950 dark:text-red-200">
          {error}
        </p>
      )}

      {docs === null && !error && (
        <p className="mt-6 flex items-center gap-2 text-sm text-zinc-500">
          <Loader2 size={15} className="animate-spin" /> Loading documents…
        </p>
      )}
      {docs !== null && docs.length === 0 && (
        <div className="mt-8 text-center text-sm text-zinc-600 dark:text-zinc-300">
          <span className="mx-auto mb-3 flex h-14 w-14 items-center justify-center rounded-2xl" style={{ background: "var(--min-accent-soft)", color: "var(--min-accent-bright)" }}>
            <FileText size={26} />
          </span>
          <span className="font-display block text-base font-semibold">No documents yet</span>
          Add a Markdown, text or HTML file to ask questions over it.
        </div>
      )}

      <ul className="mt-4 space-y-2">
        {(docs ?? []).map((d) => (
          <li
            key={d.id}
            className="min-card p-4"
          >
            <div className="flex flex-wrap items-center gap-3">
              <FileText size={18} className="shrink-0 text-zinc-400" />
              <div className="min-w-0 flex-1">
                <div className="truncate text-sm font-medium">{d.title}</div>
                <div className="truncate text-xs text-zinc-500">
                  {d.source_path} · {d.chunk_count} chunks · sha256 {d.sha256.slice(0, 12)}…
                </div>
              </div>
              <span className="rounded-full px-2 py-0.5 text-xs font-semibold uppercase" style={{ background: "var(--min-accent-soft)", color: "var(--min-accent-bright)" }}>
                
                {d.format}
              </span>
              <label className="flex items-center gap-1.5 text-xs text-zinc-600 dark:text-zinc-300">
                <input
                  type="checkbox"
                  role="switch"
                  aria-checked={d.enabled}
                  checked={d.enabled}
                  onChange={(e) => void toggle(d.id, e.target.checked)}
                />
                Enabled for retrieval
              </label>
              <button
                onClick={() => void preview(d.id)}
                className="rounded-md border border-zinc-300 px-2 py-1 text-xs dark:border-zinc-700"
              >
                {expandedId === d.id ? "Hide chunks" : "Preview chunks"}
              </button>
              {confirmDeleteId === d.id ? (
                <button
                  onClick={() => void remove(d.id)}
                  className="rounded-md bg-red-600 px-2 py-1 text-xs font-medium text-white"
                >
                  Confirm delete
                </button>
              ) : (
                <button
                  onClick={() => setConfirmDeleteId(d.id)}
                  aria-label={`Delete ${d.title}`}
                  className="rounded-md p-1.5 text-zinc-500 hover:bg-red-50 hover:text-red-700 dark:hover:bg-red-950"
                >
                  <Trash2 size={15} />
                </button>
              )}
            </div>
            {expandedId === d.id && (
              <div className="mt-3 space-y-2 border-t border-zinc-100 pt-3 dark:border-zinc-800">
                {chunks.map((c) => (
                  <div key={c.ordinal} className="rounded-lg bg-zinc-50 p-3 dark:bg-zinc-800/60">
                    <div className="text-xs font-medium text-zinc-500">
                      Chunk {c.ordinal} · {c.heading_path || "—"}
                    </div>
                    <div className="mt-1 max-h-32 overflow-y-auto">
                      <Markdown text={c.text} />
                    </div>
                  </div>
                ))}
                {chunks.length === 0 && (
                  <p className="text-sm text-zinc-500">No chunks stored for this document.</p>
                )}
              </div>
            )}
          </li>
        ))}
      </ul>
    </div>
  );
}
