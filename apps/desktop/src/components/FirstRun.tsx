import { useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, Cpu, Loader2, ShieldCheck } from "lucide-react";
import { backend } from "../bridge";
import type { DownloadEventDto, ModelDto } from "../types";

const PROFILES = [
  {
    id: "cpu",
    label: "CPU",
    detail: "Runs everywhere. Slower, no GPU needed.",
  },
  {
    id: "gpu",
    label: "GPU",
    detail: "Uses your graphics card when available; falls back to CPU.",
  },
  {
    id: "balanced",
    label: "Balanced",
    detail: "GPU for chat when present, CPU for everything else.",
  },
];

type StatusWord = "verified" | "present" | "damaged" | "missing";

/** One status word per file. `listModels` leaves `verified` null, so a
 *  present-but-unchecked file reads "present"; only after a verify run
 *  (`hasVerified`) does verified===false mean "damaged". */
function statusWord(m: ModelDto, hasVerified: boolean): StatusWord {
  if (!m.present) return "missing";
  if (m.verified === true) return "verified";
  if (hasVerified && m.verified === false) return "damaged";
  return "present";
}

const STATUS_CLASS: Record<StatusWord, string> = {
  verified: "font-medium text-emerald-700 dark:text-emerald-400",
  present: "text-zinc-500 dark:text-zinc-400",
  damaged: "font-medium text-red-700 dark:text-red-400",
  missing: "font-medium text-amber-700 dark:text-amber-400",
};

function formatGb(bytes: number | null | undefined): string | null {
  if (!bytes || bytes <= 0) return null;
  return `${(bytes / 1e9).toFixed(1)} GB`;
}

interface DownloadProgress {
  id: string;
  fileName: string;
  downloaded: number;
  total: number;
}

interface DownloadError {
  id: string;
  fileName: string;
  message: string;
}

/** First-run wizard (spec §2 flow 1): models found, SHA-256 verified,
 *  missing/damaged models downloadable on an explicit press, profile
 *  chosen, then land in chat. */
export function FirstRun({ onFinish }: { onFinish: (profile: string) => void }) {
  const [models, setModels] = useState<ModelDto[] | null>(null);
  const [verifying, setVerifying] = useState(false);
  const [hasVerified, setHasVerified] = useState(false);
  const [profile, setProfile] = useState("balanced");
  const [downloading, setDownloading] = useState(false);
  const [progress, setProgress] = useState<DownloadProgress | null>(null);
  const [downloadError, setDownloadError] = useState<DownloadError | null>(null);

  useEffect(() => {
    backend
      .listModels()
      .then(setModels)
      .catch(() => setModels([]));
  }, []);

  async function verify() {
    setVerifying(true);
    try {
      setModels(await backend.verifyModels());
      setHasVerified(true);
    } catch {
      /* keep the last known list; the status words stay as they were */
    } finally {
      setVerifying(false);
    }
  }

  const core = (models ?? []).filter((m) => !m.id.includes("judge"));
  const allPresent = core.length > 0 && core.every((m) => m.present);
  const missingCore = core.filter((m) => statusWord(m, hasVerified) === "missing");
  const damagedCore = core.filter((m) => statusWord(m, hasVerified) === "damaged");
  const hasProblem = missingCore.length > 0 || damagedCore.length > 0;
  const downloadTargets = [...missingCore, ...damagedCore];
  const downloadLabel = downloadError
    ? missingCore.length && damagedCore.length
      ? "Retry download / repair"
      : damagedCore.length
        ? "Retry repair"
        : "Retry download"
    : missingCore.length && damagedCore.length
      ? "Download / repair models"
      : damagedCore.length
        ? "Repair damaged models"
        : "Download missing models";

  /** One file at a time. Resolves with the error text, or null on done.
   *  The real command rejects its invoke after emitting the terminal
   *  error event, so a settled terminal event always wins. */
  function downloadOne(m: ModelDto): Promise<string | null> {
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
        setProgress({
          id: ev.id,
          fileName: m.file_name,
          downloaded: ev.downloaded,
          total: ev.total,
        });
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

  async function downloadNeeded() {
    setDownloading(true);
    setDownloadError(null);
    setProgress(null);
    for (const target of downloadTargets) {
      const err = await downloadOne(target);
      if (err) {
        setDownloading(false);
        setProgress(null);
        setDownloadError({ id: target.id, fileName: target.file_name, message: err });
        return;
      }
    }
    setDownloading(false);
    setProgress(null);
    // Flip repaired/downloaded files to their verified status right away.
    await verify();
  }

  async function cancelCurrentDownload() {
    if (progress) {
      await backend.cancelDownload(progress.id).catch(() => {});
    }
  }

  const percent =
    progress && progress.total > 0
      ? Math.min(100, Math.round((progress.downloaded / progress.total) * 100))
      : 0;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-zinc-950/70 p-4">
      <div className="flex max-h-[92vh] w-full max-w-lg flex-col overflow-hidden rounded-2xl bg-white shadow-2xl dark:bg-zinc-900">
        <div className="min-h-0 flex-1 overflow-y-auto px-6 pt-5 pb-3">
        <h1 className="text-lg font-semibold">Welcome to Inf-Pipeline</h1>
        <p className="mt-1 text-sm text-zinc-600 dark:text-zinc-300">
          {hasProblem ? (
            <>
              Some bundled files are missing or damaged. You can download verified
              copies now — downloads only start when you press the button. Three
              quick checks, then you are in chat.
            </>
          ) : (
            <>
              Everything runs on this machine — no account, no network needed.
              Three quick checks, then you are in chat.
            </>
          )}
        </p>

        <div className="mt-4 space-y-2">
          <div className="rounded-xl border border-zinc-200 p-3 dark:border-zinc-800">
            <div className="flex items-center gap-2 text-sm font-medium">
              {models === null ? (
                <Loader2 size={16} className="animate-spin" />
              ) : allPresent ? (
                <CheckCircle2 size={16} className="text-emerald-600" />
              ) : (
                <AlertTriangle size={16} className="text-amber-600" />
              )}
              1 · Bundled models found
            </div>
            <ul className="mt-2 space-y-1 text-sm text-zinc-600 dark:text-zinc-300">
              {(core.length ? core : []).map((m) => {
                const word = statusWord(m, hasVerified);
                return (
                  <li key={m.id} className="flex justify-between gap-3">
                    <span className="truncate">{m.file_name}</span>
                    <span className={STATUS_CLASS[word]}>{word}</span>
                  </li>
                );
              })}
              {models !== null && core.length === 0 && <li>No model manifest found.</li>}
            </ul>

            {hasProblem && !downloading && (
              <div className="mt-2 border-t border-zinc-200 pt-2 dark:border-zinc-800">
                <p className="text-sm text-zinc-600 dark:text-zinc-300">
                  Downloads only start when you press the button. Each file is
                  checked against its pinned fingerprint before it is used, and
                  nothing is sent anywhere else.
                </p>
                <ul className="mt-2 space-y-1 text-sm text-zinc-600 dark:text-zinc-300">
                  {downloadTargets.map((m) => (
                    <li key={m.id} className="flex justify-between gap-3">
                      <span className="truncate">{m.file_name}</span>
                      {formatGb(m.size_bytes) && (
                        <span className="whitespace-nowrap text-zinc-500 dark:text-zinc-400">
                          {formatGb(m.size_bytes)}
                        </span>
                      )}
                    </li>
                  ))}
                </ul>
                {downloadError && (
                  <p className="mt-2 text-sm text-red-700 dark:text-red-400">
                    {downloadError.fileName}: {downloadError.message}
                  </p>
                )}
                <button
                  onClick={downloadNeeded}
                  disabled={verifying}
                  className="mt-3 rounded-lg bg-sky-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-sky-500 disabled:opacity-50"
                >
                  {downloadLabel}
                </button>
              </div>
            )}

            {downloading && progress && (
              <div className="mt-3 border-t border-zinc-200 pt-3 dark:border-zinc-800">
                <div className="flex items-center justify-between gap-3 text-sm text-zinc-600 dark:text-zinc-300">
                  <span className="truncate">
                    Downloading {progress.fileName}
                    {progress.total > 0 ? ` — ${percent}%` : "…"}
                  </span>
                  <button
                    onClick={cancelCurrentDownload}
                    className="shrink-0 rounded-lg border border-zinc-300 px-3 py-1.5 text-sm font-medium dark:border-zinc-700"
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
                  className="mt-2 h-2 overflow-hidden rounded-full bg-zinc-200 dark:bg-zinc-800"
                >
                  <div
                    className="h-full bg-sky-600 transition-all"
                    style={{ width: `${percent}%` }}
                  />
                </div>
              </div>
            )}
          </div>

          <div className="rounded-xl border border-zinc-200 p-3 dark:border-zinc-800">
            <div className="flex items-center gap-2 text-sm font-medium">
              <ShieldCheck size={16} className="text-sky-600" />
              2 · Verify files are intact (SHA-256)
            </div>
            <p className="mt-1 text-sm text-zinc-600 dark:text-zinc-300">
              Checks each file against its pinned fingerprint so a corrupted
              download is caught before first use.
            </p>
            <button
              onClick={verify}
              disabled={verifying || downloading || missingCore.length > 0}
              className="mt-2 rounded-lg bg-sky-600 px-3 py-1.5 text-sm font-medium text-white disabled:opacity-50"
            >
              {verifying ? "Verifying…" : "Verify models"}
            </button>
            {models?.some((m) => m.verified === true) && (
              <span className="ml-2 text-sm text-emerald-600 dark:text-emerald-400">
                Verified against the manifest pins.
              </span>
            )}
          </div>

          <div className="rounded-xl border border-zinc-200 p-3 dark:border-zinc-800">
            <div className="flex items-center gap-2 text-sm font-medium">
              <Cpu size={16} className="text-sky-600" />
              3 · Where should inference run?
            </div>
            <div className="mt-2 space-y-2">
              {PROFILES.map((p) => (
                <label key={p.id} className="flex cursor-pointer items-start gap-2 text-sm">
                  <input
                    type="radio"
                    name="profile"
                    className="mt-0.5"
                    checked={profile === p.id}
                    onChange={() => setProfile(p.id)}
                  />
                  <span>
                    <span className="font-medium">{p.label}</span>
                    <span className="block text-zinc-600 dark:text-zinc-300">{p.detail}</span>
                  </span>
                </label>
              ))}
            </div>
            <p className="mt-2 text-xs text-zinc-500 dark:text-zinc-400">
              Saved as your preference; engine routing uses config defaults. No
              performance is claimed for any profile here.
            </p>
          </div>
        </div>
        </div>

        <div className="sticky bottom-0 border-t border-zinc-200 bg-white px-6 py-3 dark:border-zinc-800 dark:bg-zinc-900">
          <button
            onClick={() => onFinish(profile)}
            className="w-full rounded-xl bg-sky-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-sky-500"
          >
            Open chat
          </button>
          {hasProblem && models !== null && (
            <p className="mt-2 text-center text-xs text-amber-700 dark:text-amber-400">
              Some models are missing or damaged — chat will report exactly what is
              needed.
            </p>
          )}
        </div>
      </div>
    </div>
  );
}
