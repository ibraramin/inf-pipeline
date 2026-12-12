import { useState } from "react";
import { Loader2, ShieldCheck, Upload } from "lucide-react";
import { backend } from "../../bridge";
import { isChatCapableModel, modelRoleLabel, type DownloadEventDto, type ModelDto } from "../../types";

export interface DownloadProgress {
  id: string;
  fileName: string;
  downloaded: number;
  total: number;
}

/** Download/repair one model file. Resolves with the error text, or null on
 *  done. The real command rejects its invoke after emitting the terminal
 *  error event, so a settled terminal event always wins. Shared by the
 *  tutorial and this manager. */
export function downloadOneModel(
  m: ModelDto,
  onProgress: (p: DownloadProgress) => void,
): Promise<string | null> {
  return new Promise((resolve) => {
    let settled = false;
    let terminalError: string | null | undefined;
    const finish = (err: string | null) => {
      if (!settled) {
        settled = true;
        resolve(err);
      }
    };
    const onEvent = (ev: DownloadEventDto) => {
      onProgress({ id: ev.id, fileName: m.file_name, downloaded: ev.downloaded, total: ev.total });
      if (ev.error) {
        terminalError = ev.error;
        finish(ev.error);
      } else if (ev.done) {
        terminalError = null;
        finish(null);
      }
    };
    backend.downloadModel(m.id, onEvent).then(
      () => finish(terminalError ?? "Download ended without a completion signal."),
      (e) => finish(terminalError ?? String(e)),
    );
  });
}

function mb(bytes: number | null): string {
  return bytes === null ? "—" : `${(bytes / 1_000_000).toFixed(0)} MB`;
}

interface Props {
  models: ModelDto[] | null;
  modelsError: string | null;
  verifying: boolean;
  importing: boolean;
  currentDefault: string;
  onVerify: () => void;
  onImport: () => void;
  onUseDefault: (id: string) => void;
  onModelsRepaired: () => void;
}

const badgeBase = {
  display: "inline-flex",
  alignItems: "center",
  gap: 8,
  fontWeight: 600,
  fontSize: 12,
  borderRadius: 6,
  padding: "4px 10px",
  whiteSpace: "nowrap",
} as const;

/** Model manager (Settings → Engine & models): manifest list with verify
 *  status, prominent “Use your own GGUF” import, and download/repair for
 *  missing or damaged core files. The list stays unfiltered (it is a
 *  manager, not a chat selector) but non-chat entries are role-labelled
 *  and cannot be made the chat default. */
export function ModelManager({
  models,
  modelsError,
  verifying,
  importing,
  currentDefault,
  onVerify,
  onImport,
  onUseDefault,
  onModelsRepaired,
}: Props) {
  const [downloading, setDownloading] = useState(false);
  const [progress, setProgress] = useState<DownloadProgress | null>(null);
  const [downloadError, setDownloadError] = useState<string | null>(null);

  const core = (models ?? []).filter((m) => !m.id.includes("judge"));
  const needsDownload = core.filter((m) => !m.present || m.verified === false);

  async function downloadNeeded() {
    if (needsDownload.length === 0) return;
    setDownloading(true);
    setDownloadError(null);
    setProgress(null);
    for (const target of needsDownload) {
      const err = await downloadOneModel(target, setProgress);
      if (err) {
        setDownloading(false);
        setProgress(null);
        setDownloadError(`${target.file_name}: ${err}`);
        return;
      }
    }
    setDownloading(false);
    setProgress(null);
    onModelsRepaired();
  }

  const percent =
    progress && progress.total > 0
      ? Math.min(100, Math.round((progress.downloaded / progress.total) * 100))
      : 0;

  return (
    <section
      style={{
        background: "var(--surface)",
        borderRadius: "var(--radius-surface)",
        padding: 16,
        display: "grid",
        gap: 12,
      }}
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h4 style={{ fontFamily: "var(--font-mono)", fontSize: 14, fontWeight: 600 }}>Models</h4>
          <p style={{ color: "var(--muted)", fontSize: 14, marginTop: 2 }}>
            Model files on this machine — verify their checksums, or repair the missing ones.
          </p>
        </div>
        <span className="flex flex-wrap gap-2">
          {needsDownload.length > 0 && !downloading && (
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => void downloadNeeded()}
              disabled={importing || verifying}
            >
              Download / repair {needsDownload.length} file{needsDownload.length === 1 ? "" : "s"}
            </button>
          )}
          <button
            type="button"
            className="btn btn-soft"
            onClick={onVerify}
            disabled={verifying || downloading || importing}
          >
            {verifying ? <Loader2 size={14} className="animate-spin" /> : <ShieldCheck size={14} />} Verify all
            (SHA-256)
          </button>
        </span>
      </div>

      <div className="flex flex-wrap items-center gap-3">
        <button
          type="button"
          className="btn btn-primary"
          onClick={onImport}
          disabled={importing || downloading || verifying}
        >
          <Upload size={15} /> {importing ? "Importing…" : "Use your own GGUF"}
        </button>
        <p className="min-w-56 flex-1" style={{ color: "var(--muted)", fontSize: 14 }}>
          Bring any GGUF model file — it appears below with a “your GGUF” badge and in the chat model picker.
        </p>
      </div>

      {downloadError && (
        <p role="alert" style={{ color: "var(--danger-text)", fontSize: 14 }}>
          {downloadError}
        </p>
      )}
      {downloading && progress && (
        <div role="status" style={{ display: "grid", gap: 8 }}>
          <div className="flex items-center justify-between gap-3">
            <span
              className="truncate"
              style={{ fontFamily: "var(--font-mono)", fontSize: 12, color: "var(--muted)" }}
            >
              Downloading {progress.fileName}
              {progress.total > 0 ? ` — ${percent}%` : "…"}
            </span>
            <button
              type="button"
              className="btn btn-soft"
              onClick={() => void backend.cancelDownload(progress.id).catch(() => {})}
            >
              Cancel download
            </button>
          </div>
          <div
            role="progressbar"
            aria-label={`Downloading ${progress.fileName}`}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={percent}
            style={{
              height: 8,
              borderRadius: 4,
              background: "var(--sunken-hover)",
              overflow: "hidden",
            }}
          >
            <div style={{ height: "100%", width: `${percent}%`, background: "var(--ink)" }} />
          </div>
        </div>
      )}

      {modelsError && (
        <p role="alert" style={{ color: "var(--danger-text)", fontSize: 14 }}>
          Could not read the model manifest: {modelsError}
        </p>
      )}
      {models === null ? (
        <p className="flex items-center gap-2" style={{ color: "var(--muted)", fontSize: 14 }}>
          <Loader2 size={15} className="animate-spin" /> Checking models…
        </p>
      ) : (
        <ul style={{ display: "grid" }}>
          {models.map((m) => {
            const chatCapable = isChatCapableModel(m);
            const role = m.imported
              ? "your GGUF"
              : chatCapable
                ? "chat"
                : (modelRoleLabel(m) ?? "not a chat model");
            return (
              <li
                key={m.id}
                className="flex flex-wrap items-center gap-3"
                style={{ borderTop: "1px solid var(--line)", padding: "10px 0" }}
              >
                <div className="min-w-56 flex-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span
                      style={{
                        fontFamily: "var(--font-mono)",
                        fontSize: 14,
                        fontWeight: 600,
                        overflowWrap: "anywhere",
                      }}
                    >
                      {m.file_name}
                    </span>
                    <span className="tag-chip">{role}</span>
                    {currentDefault === m.id && (
                      <span
                        className="tag-chip"
                        style={{ background: "var(--ink)", color: "var(--on-ink)" }}
                      >
                        Current
                      </span>
                    )}
                  </div>
                  <div style={{ fontFamily: "var(--font-mono)", fontSize: 12, color: "var(--muted)" }}>
                    {m.id} · {mb(m.size_bytes)}
                  </div>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  {!m.present ? (
                    <span
                      style={{
                        ...badgeBase,
                        background: "var(--danger-subtle)",
                        color: "var(--danger-text)",
                      }}
                    >
                      Missing
                    </span>
                  ) : m.verified === true ? (
                    <span className="valid-badge" style={{ fontSize: 12 }}>
                      Verified
                    </span>
                  ) : m.verified === false ? (
                    <span
                      style={{
                        ...badgeBase,
                        background: "var(--danger-text)",
                        color: "var(--surface)",
                      }}
                    >
                      Checksum mismatch
                    </span>
                  ) : (
                    <span className="tag-chip">Not checked</span>
                  )}
                  {currentDefault !== m.id && chatCapable && (
                    <button
                      type="button"
                      className="btn btn-soft"
                      onClick={() => onUseDefault(m.id)}
                      disabled={downloading || verifying || importing}
                    >
                      Use as default
                    </button>
                  )}
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}
