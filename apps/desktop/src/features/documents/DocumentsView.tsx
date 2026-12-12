import { useEffect, useRef, useState } from "react";
import { backend } from "../../bridge";
import type { ChunkPreviewDto, DocumentDto } from "../../types";
import { Btn } from "../../components/ui";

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
    <div className="grid min-h-0 w-full flex-1 overflow-y-auto max-[700px]:flex-none max-[700px]:overflow-visible" style={{ padding: 24, gap: 24, alignContent: "start" }}>
      <style>{`.doc-row{transition:background 120ms}.doc-row:hover{background:var(--sunken-hover)}`}</style>

      <div>
        <h2 className="font-mono text-[20px] font-semibold" style={{ color: "var(--ink)" }}>
          Documents
        </h2>
        <p className="mt-1 text-sm" style={{ color: "var(--muted)" }}>
          Indexed on this machine. Nothing is uploaded.
        </p>
      </div>

      <section
        style={{
          background: "var(--surface)",
          border: "1px solid var(--border)",
          borderRadius: 12,
          padding: 16,
        }}
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="text-sm font-semibold" style={{ color: "var(--ink)" }}>
              Documents
            </div>
            <div className="mt-0.5 text-xs" style={{ color: "var(--muted)" }}>
              Markdown, text or HTML — PDF/DOCX not yet supported
            </div>
          </div>
          <Btn variant="primary" onClick={addDocument} disabled={busyPath} className="shrink-0 px-4 py-2 text-sm">
            {busyPath ? "Adding…" : "Add document"}
          </Btn>
        </div>

        {busyPath && (
          <div className="mt-4" role="status">
            <div className="flex items-baseline justify-between gap-3">
              <div className="font-mono text-[12px]" style={{ color: "var(--muted)" }}>
                {progress}
              </div>
              <div className="font-mono text-[12px]" style={{ color: "var(--muted)" }}>
                {percent ?? 0}%
              </div>
            </div>
            <div
              className="mt-2 h-2 overflow-hidden"
              style={{ background: "var(--sunken)", borderRadius: 4 }}
              role="progressbar"
              aria-valuenow={percent ?? 0}
              aria-valuemin={0}
              aria-valuemax={100}
            >
              <div
                className="h-full transition-all"
                style={{ width: `${percent ?? 0}%`, background: "var(--ink)", borderRadius: 4 }}
              />
            </div>
          </div>
        )}
      </section>

      {notice && (
        <p
          className="text-sm"
          role="status"
          style={{ background: "var(--success-subtle)", color: "var(--ink)", borderRadius: 12, padding: 12 }}
        >
          {notice}
        </p>
      )}
      {error && (
        <p
          className="text-sm"
          role="alert"
          style={{ background: "var(--danger-subtle)", color: "var(--danger)", borderRadius: 12, padding: 12 }}
        >
          {error}
        </p>
      )}

      {docs === null && !error && (
        <p className="font-mono text-[12px]" style={{ color: "var(--muted)" }}>
          Loading documents…
        </p>
      )}
      {docs !== null && docs.length === 0 && (
        <div
          className="text-center"
          style={{ background: "var(--sunken)", borderRadius: 12, padding: 24 }}
        >
          <div className="text-sm font-semibold" style={{ color: "var(--ink)" }}>
            No documents indexed yet
          </div>
          <p className="mt-1 text-sm" style={{ color: "var(--muted)" }}>
            Add a Markdown, text or HTML file to ask questions over it.
          </p>
        </div>
      )}

      <ul className="grid" style={{ gap: 12 }}>
        {(docs ?? []).map((d) => (
          <li key={d.id} className="doc-row" style={{ borderRadius: 10, padding: 12 }}>
            <div className="flex flex-wrap items-center gap-3">
              <div className="min-w-0 flex-1">
                <div className="truncate text-sm font-semibold" style={{ color: "var(--ink)" }}>
                  {d.title}
                </div>
                <div className="truncate font-mono text-[12px]" style={{ color: "var(--muted)" }}>
                  {d.source_path} · {d.chunk_count} chunks · sha256 {d.sha256.slice(0, 12)}… ·{" "}
                  {d.format.toUpperCase()}
                </div>
              </div>

              <span className="flex items-center gap-1.5 text-xs" style={{ color: "var(--muted)" }}>
                Enabled
                <label className="switch-row">
                  <input
                    type="checkbox"
                    role="switch"
                    aria-checked={d.enabled}
                    aria-label={`Enabled for retrieval: ${d.title}`}
                    checked={d.enabled}
                    onChange={(e) => void toggle(d.id, e.target.checked)}
                  />
                  <span className="switch"><span className="thumb" /></span>
                </label>
              </span>

              <Btn onClick={() => void preview(d.id)} className="px-2.5 py-1 text-xs">
                {expandedId === d.id ? "Hide chunks" : "Preview chunks"}
              </Btn>

              {confirmDeleteId === d.id ? (
                <>
                  <button
                    onClick={() => void remove(d.id)}
                    className="px-3 py-1 text-xs font-semibold"
                    style={{ background: "var(--danger)", color: "#fff", borderRadius: 6 }}
                  >
                    Confirm delete
                  </button>
                  <Btn onClick={() => setConfirmDeleteId(null)} className="px-2.5 py-1 text-xs">
                    Cancel
                  </Btn>
                </>
              ) : (
                <button
                  onClick={() => setConfirmDeleteId(d.id)}
                  aria-label={`Delete ${d.title}`}
                  className="px-2.5 py-1 text-xs font-semibold"
                  style={{ background: "var(--danger-subtle)", color: "var(--danger)", borderRadius: 6 }}
                >
                  Delete
                </button>
              )}
            </div>

            {expandedId === d.id && (
              <div className="mt-3 grid" style={{ gap: 8 }}>
                {chunks.map((c) => (
                  <div
                    key={c.ordinal}
                    className="font-mono text-[12px]"
                    style={{ background: "var(--sunken)", borderRadius: 10, padding: 12 }}
                  >
                    <div className="font-semibold" style={{ color: "var(--muted)" }}>
                      Chunk {c.ordinal} · {c.heading_path || "—"}
                    </div>
                    <div
                      className="mt-1 max-h-32 overflow-y-auto whitespace-pre-wrap"
                      style={{ color: "var(--ink)" }}
                    >
                      {c.text}
                    </div>
                  </div>
                ))}
                {chunks.length === 0 && (
                  <p className="font-mono text-[12px]" style={{ color: "var(--muted)" }}>
                    No chunks stored for this document.
                  </p>
                )}
              </div>
            )}
          </li>
        ))}
      </ul>
    </div>
  );
}
