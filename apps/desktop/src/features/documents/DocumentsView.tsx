import { useEffect, useRef, useState } from "react";
import { FilePlus2, FileText, Loader2, Trash2 } from "lucide-react";
import { backend } from "../../bridge";
import type { ChunkPreviewDto, DocumentDto } from "../../types";
import { Btn, Tag } from "../../components/ui";
import { Markdown } from "../chat/Markdown";

/** Documents manager: Markdown/Text/HTML only, ingest progress, chunk
 *  preview, enable/disable, delete. */
export function DocumentsView({ addNonce = 0 }: { addNonce?: number }) {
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

  // Keybinding `docs.add` intent from App state (consumed once per nonce).
  const consumedAddNonceRef = useRef(0);
  useEffect(() => {
    if (addNonce === 0 || consumedAddNonceRef.current === addNonce) return;
    consumedAddNonceRef.current = addNonce;
    void addDocumentRef.current?.();
  }, [addNonce]);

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
    <div className="mx-auto w-full max-w-4xl p-6">
      <div className="flex items-center justify-between gap-3">
        <div>
          <h2 className="font-display text-2xl font-bold">Documents</h2>
          <div className="mt-2 h-px w-16" style={{ background: "var(--min-accent)" }} />
          <p className="mt-2 max-w-xl text-sm" style={{ color: "var(--min-text-2)" }}>
            Your documents stay on this machine. Questions in “Ask my
            documents” mode answer only from these, with checked quotes.
          </p>
        </div>
        <Btn variant="primary" onClick={addDocument} disabled={busyPath} className="shrink-0 px-4 py-2.5 text-sm">
          {busyPath ? <Loader2 size={15} className="animate-spin" /> : <FilePlus2 size={15} />}
          Add document
        </Btn>
      </div>

      <p
        className="mt-4 rounded-xl p-3 text-xs leading-relaxed"
        style={{ background: "var(--min-surface)", border: "1px solid var(--min-border)", color: "var(--min-text-2)" }}
      >
        PDF and DOCX support isn’t included yet — Markdown, plain text and HTML
        work today. Collections beyond this single library are coming in a
        later release.
      </p>

      {busyPath && (
        <div className="mt-4" role="status">
          <div className="text-sm" style={{ color: "var(--min-text-2)" }}>{progress}</div>
          <div className="mt-1 h-2 overflow-hidden rounded-full" style={{ background: "var(--min-elevated)" }}>
            <div
              className="h-full transition-all"
              style={{ width: `${percent ?? 0}%`, background: "var(--min-accent)" }}
            />
          </div>
        </div>
      )}
      {notice && (
        <p className="mt-4 rounded-xl p-3 text-sm" style={{ background: "var(--min-accent-soft)", color: "var(--min-accent-soft-ink)" }}>
          {notice}
        </p>
      )}
      {error && (
        <p className="mt-4 rounded-xl bg-red-50 p-3 text-sm text-red-800 dark:bg-red-950 dark:text-red-200">{error}</p>
      )}

      {docs === null && !error && (
        <p className="mt-6 flex items-center gap-2 text-sm" style={{ color: "var(--min-text-3)" }}>
          <Loader2 size={15} className="animate-spin" /> Loading documents…
        </p>
      )}
      {docs !== null && docs.length === 0 && (
        <div className="mt-10 text-center text-sm" style={{ color: "var(--min-text-2)" }}>
          <span
            className="mx-auto mb-3 flex h-14 w-14 items-center justify-center rounded-xl"
            style={{ background: "var(--min-accent-soft)", color: "var(--min-accent-soft-ink)" }}
          >
            <FileText size={26} />
          </span>
          <span className="font-display block text-base font-bold">No documents yet</span>
          Add a Markdown, text or HTML file to ask questions over it.
        </div>
      )}

      <ul className="mt-5 space-y-3">
        {(docs ?? []).map((d) => (
          <li key={d.id} className="min-card p-4">
            <div className="flex flex-wrap items-center gap-3">
              <FileText size={18} className="shrink-0" style={{ color: "var(--min-text-3)" }} />
              <div className="min-w-0 flex-1">
                <div className="truncate text-sm font-semibold">{d.title}</div>
                <div className="truncate text-xs" style={{ color: "var(--min-text-3)" }}>
                  {d.source_path} · {d.chunk_count} chunks · sha256 {d.sha256.slice(0, 12)}…
                </div>
              </div>
              <Tag tone="accent">{d.format.toUpperCase()}</Tag>
              <label className="flex items-center gap-1.5 text-xs" style={{ color: "var(--min-text-2)" }}>
                <input
                  type="checkbox"
                  role="switch"
                  aria-checked={d.enabled}
                  checked={d.enabled}
                  onChange={(e) => void toggle(d.id, e.target.checked)}
                />
                Enabled for retrieval
              </label>
              <Btn onClick={() => void preview(d.id)} className="px-2.5 py-1 text-xs">
                {expandedId === d.id ? "Hide chunks" : "Preview chunks"}
              </Btn>
              {confirmDeleteId === d.id ? (
                <button onClick={() => void remove(d.id)} className="rounded-full bg-red-600 px-3 py-1 text-xs font-semibold text-white">
                  Confirm delete
                </button>
              ) : (
                <button
                  onClick={() => setConfirmDeleteId(d.id)}
                  aria-label={`Delete ${d.title}`}
                  className="rounded-full p-1.5 transition-colors hover:bg-[var(--min-elevated)]"
                  style={{ color: "var(--min-text-3)" }}
                >
                  <Trash2 size={15} />
                </button>
              )}
            </div>
            {expandedId === d.id && (
              <div className="mt-3 space-y-2 pt-3" style={{ borderTop: "1px solid var(--min-border)" }}>
                {chunks.map((c) => (
                  <div
                    key={c.ordinal}
                    className="rounded-xl p-3"
                    style={{ background: "var(--min-surface)" }}
                  >
                    <div className="text-xs font-semibold" style={{ color: "var(--min-text-3)" }}>
                      Chunk {c.ordinal} · {c.heading_path || "—"}
                    </div>
                    <div className="mt-1 max-h-32 overflow-y-auto">
                      <Markdown text={c.text} />
                    </div>
                  </div>
                ))}
                {chunks.length === 0 && (
                  <p className="text-sm" style={{ color: "var(--min-text-3)" }}>No chunks stored for this document.</p>
                )}
              </div>
            )}
          </li>
        ))}
      </ul>
    </div>
  );
}
