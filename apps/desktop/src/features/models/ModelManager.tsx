import { useState } from "react";
import { BadgeCheck, BadgeX, Loader2, ShieldCheck, Upload } from "lucide-react";
import { backend } from "../../bridge";
import { isChatCapableModel, modelRoleLabel, type DownloadEventDto, type ModelDto } from "../../types";
import { Btn, Tag } from "../../components/ui";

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

/** Model manager (Settings → Engine & models): manifest list with verify
 *  status, prominent “Use your own GGUF” import card, and download/repair
 *  for missing or damaged core files. The table stays unfiltered (it is a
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
    <div className="mt-6 pt-5" style={{ borderTop: "1px solid var(--min-border)" }}>
      <div
        className="mb-5 flex flex-wrap items-center gap-3 rounded-xl p-4"
        style={{ background: "var(--min-accent-soft)", border: "1px solid var(--min-accent)" }}
      >
        <div className="min-w-56 flex-1">
          <div className="font-display text-sm font-bold" style={{ color: "var(--min-accent-soft-ink)" }}>
            Use your own GGUF
          </div>
          <p className="mt-0.5 text-xs leading-relaxed" style={{ color: "var(--min-text-2)" }}>
            Bring any GGUF model file — it appears below with a “your GGUF” badge
            and in the chat model picker.
          </p>
        </div>
        <Btn variant="primary" onClick={onImport} disabled={importing} className="px-4 py-2.5 text-sm">
          <Upload size={15} /> {importing ? "Importing…" : "Import GGUF…"}
        </Btn>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2">
        <h4 className="font-display text-sm font-bold">Models on this machine</h4>
        <span className="flex gap-2">
          {needsDownload.length > 0 && !downloading && (
            <Btn variant="primary" onClick={() => void downloadNeeded()} className="px-3 py-1.5 text-sm">
              Download / repair {needsDownload.length} file{needsDownload.length === 1 ? "" : "s"}
            </Btn>
          )}
          <Btn variant="primary" onClick={onVerify} disabled={verifying || downloading} className="px-3 py-1.5 text-sm">
            {verifying ? <Loader2 size={14} className="animate-spin" /> : <ShieldCheck size={14} />} Verify all (SHA-256)
          </Btn>
        </span>
      </div>

      {downloadError && (
        <p className="mt-3 rounded-xl bg-red-50 p-3 text-sm text-red-800 dark:bg-red-950 dark:text-red-200">{downloadError}</p>
      )}
      {downloading && progress && (
        <div className="mt-3" role="status">
          <div className="flex items-center justify-between gap-3 text-sm" style={{ color: "var(--min-text-2)" }}>
            <span className="truncate">
              Downloading {progress.fileName}
              {progress.total > 0 ? ` — ${percent}%` : "…"}
            </span>
            <Btn
              onClick={() => void backend.cancelDownload(progress.id).catch(() => {})}
              className="shrink-0 px-3 py-1.5 text-sm"
            >
              Cancel download
            </Btn>
          </div>
          <div
            role="progressbar"
            aria-label={`Downloading ${progress.fileName}`}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={percent}
            className="mt-2 h-2 overflow-hidden rounded-full"
            style={{ background: "var(--min-elevated)" }}
          >
            <div className="h-full transition-all" style={{ width: `${percent}%`, background: "var(--min-accent)" }} />
          </div>
        </div>
      )}

      {modelsError && (
        <p className="mt-3 rounded-xl bg-red-50 p-3 text-sm text-red-800 dark:bg-red-950 dark:text-red-200">
          Could not read the model manifest: {modelsError}
        </p>
      )}
      {models === null ? (
        <p className="mt-3 flex items-center gap-2 text-sm" style={{ color: "var(--min-text-3)" }}>
          <Loader2 size={15} className="animate-spin" /> Checking models…
        </p>
      ) : (
        <table className="mt-3 w-full text-left text-sm">
          <tbody>
            {models.map((m) => {
              const chatCapable = isChatCapableModel(m);
              return (
                <tr key={m.id} style={{ borderTop: "1px solid var(--min-border)" }}>
                  <td className="py-2.5 pr-3">
                    <div className="flex flex-wrap items-center gap-1.5 font-semibold">
                      {m.id}
                      {m.imported && <Tag tone="accent">your GGUF</Tag>}
                      {!chatCapable && (
                        <Tag>{modelRoleLabel(m) ?? "not a chat model"} · not for chat</Tag>
                      )}
                    </div>
                    <div className="font-mono text-xs" style={{ color: "var(--min-text-3)" }}>
                      {m.file_name} · {mb(m.size_bytes)}
                    </div>
                  </td>
                  <td className="py-2.5 text-right">
                    {!m.present ? (
                      <span className="font-semibold text-amber-700 dark:text-amber-400">missing</span>
                    ) : m.verified === true ? (
                      <span className="inline-flex items-center gap-1 font-semibold text-emerald-700 dark:text-emerald-400">
                        <BadgeCheck size={15} /> verified
                      </span>
                    ) : m.verified === false ? (
                      <span className="inline-flex items-center gap-1 font-semibold text-red-700 dark:text-red-300">
                        <BadgeX size={15} /> mismatch
                      </span>
                    ) : (
                      <span style={{ color: "var(--min-text-3)" }}>present · not checked</span>
                    )}
                    {currentDefault !== m.id && chatCapable && (
                      <Btn onClick={() => onUseDefault(m.id)} className="ml-2 px-2 py-0.5 text-xs">
                        Use
                      </Btn>
                    )}
                    {currentDefault === m.id && (
                      <span className="ml-2 text-xs" style={{ color: "var(--min-text-3)" }}>
                        current
                      </span>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}
    </div>
  );
}
