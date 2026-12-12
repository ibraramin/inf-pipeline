import { useEffect, useState } from "react";
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  CheckCircle2,
  Cpu,
  FileText,
  Loader2,
  Lock,
  MessageCircle,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { backend } from "../bridge";
import type { DownloadEventDto, ModelDto } from "../types";
import { MinervaMark } from "./MinervaMark";

const PROFILES = [
  { id: "cpu", label: "CPU", detail: "Runs everywhere. Slower, no GPU needed." },
  { id: "gpu", label: "GPU", detail: "Uses your graphics card when available; falls back to CPU." },
  { id: "balanced", label: "Balanced", detail: "GPU for chat when present, CPU for everything else." },
];

const STEPS = ["Welcome", "Models", "Try it", "Documents", "Done"] as const;

const EXAMPLE_PROMPTS = [
  "What is Rust?",
  "Summarize my documents",
  "Write a haiku about autumn",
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
  verified: "font-semibold text-emerald-600 dark:text-emerald-400",
  present: "text-[var(--min-text-3)]",
  damaged: "font-semibold text-red-600 dark:text-red-400",
  missing: "font-semibold text-amber-600 dark:text-amber-400",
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

interface Props {
  onFinish: (profile: string) => void;
  onTryPrompt?: (prompt: string) => void;
  onOpenDocuments?: (profile: string) => void;
}

/** Minerva first-open tutorial: welcome → models → try it → documents →
 *  done. Model checks/downloads keep the P9 honesty rules (explicit press
 *  only, per-file sizes, progress + cancel, missing ≠ damaged). Finishing
 *  any step hands the chosen profile + first_run_done to App unchanged. */
export function FirstRun({ onFinish, onTryPrompt, onOpenDocuments }: Props) {
  const [step, setStep] = useState(0);
  const [models, setModels] = useState<ModelDto[] | null>(null);
  const [verifying, setVerifying] = useState(false);
  const [hasVerified, setHasVerified] = useState(false);
  const [profile, setProfile] = useState("balanced");
  const [downloading, setDownloading] = useState(false);
  const [progress, setProgress] = useState<DownloadProgress | null>(null);
  const [downloadError, setDownloadError] = useState<DownloadError | null>(null);
  const [triedPrompt, setTriedPrompt] = useState<string | null>(null);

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

  /** One file at a time. Resolves with the error text, or null on done. */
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
        setProgress({ id: ev.id, fileName: m.file_name, downloaded: ev.downloaded, total: ev.total });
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
    await verify();
  }

  async function cancelCurrentDownload() {
    if (progress) await backend.cancelDownload(progress.id).catch(() => {});
  }

  const percent =
    progress && progress.total > 0
      ? Math.min(100, Math.round((progress.downloaded / progress.total) * 100))
      : 0;

  const last = step === STEPS.length - 1;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-[#04090f]/80 p-4 backdrop-blur-sm">
      <div
        className="min-card flex max-h-[92vh] w-full max-w-xl flex-col overflow-hidden"
        role="dialog"
        aria-label="Welcome to Minerva"
      >
        {/* Header: wordmark, stepper, skip */}
        <div className="flex items-center gap-3 px-6 pt-5">
          <MinervaMark size={34} />
          <div className="font-display text-lg font-bold tracking-tight">Minerva</div>
          <button
            onClick={() => onFinish(profile)}
            className="ml-auto text-xs font-medium underline underline-offset-4"
            style={{ color: "var(--min-text-3)" }}
          >
            Skip tutorial
          </button>
        </div>
        <div className="flex items-center gap-1.5 px-6 pt-4" aria-label={`Step ${step + 1} of ${STEPS.length}: ${STEPS[step]}`}>
          {STEPS.map((label, i) => (
            <div key={label} className="flex flex-1 items-center gap-1.5">
              <button
                onClick={() => i < step && setStep(i)}
                aria-current={i === step ? "step" : undefined}
                className="h-2 rounded-full transition-all"
                style={{
                  flex: i === step ? "2 1 0%" : "1 1 0%",
                  background: i <= step ? "var(--min-accent-bright)" : "var(--min-border)",
                }}
                title={label}
              />
              <span
                className="hidden text-[10px] font-semibold tracking-wide uppercase sm:block"
                style={{ color: i === step ? "var(--min-accent-bright)" : "var(--min-text-3)" }}
              >
                {label}
              </span>
            </div>
          ))}
        </div>

        <div className="min-h-0 flex-1 overflow-y-auto px-6 pt-5 pb-24">
          {step === 0 && (
            <div className="min-rise">
              <h1 className="font-display text-2xl font-bold tracking-tight">Welcome to Minerva</h1>
              <p className="mt-2 text-sm leading-relaxed" style={{ color: "var(--min-text-2)" }}>
                A private AI assistant that lives entirely on this machine — chat,
                and ask questions over your own documents, with no account and
                nothing sent anywhere else.
              </p>
              <div className="mt-5 space-y-3">
                {[
                  {
                    icon: <Lock size={18} />,
                    title: "Private by design",
                    body: "Everything runs locally. Your chats and documents stay on this device.",
                  },
                  {
                    icon: <MessageCircle size={18} />,
                    title: "Chat, or ask your documents",
                    body: "Plain chat for everyday questions — or answers grounded in files you add, with checked quotes.",
                  },
                  {
                    icon: <ShieldCheck size={18} />,
                    title: "Honest about its limits",
                    body: "When your documents don't support an answer, Minerva says so instead of guessing.",
                  },
                ].map((f) => (
                  <div key={f.title} className="flex gap-3 rounded-2xl p-3.5" style={{ background: "var(--min-surface)", border: "1px solid var(--min-border)" }}>
                    <span style={{ color: "var(--min-accent-bright)" }}>{f.icon}</span>
                    <span>
                      <span className="block text-sm font-semibold">{f.title}</span>
                      <span className="mt-0.5 block text-sm" style={{ color: "var(--min-text-2)" }}>{f.body}</span>
                    </span>
                  </div>
                ))}
              </div>
              <p className="mt-4 text-xs" style={{ color: "var(--min-text-3)" }}>
                A two-minute tour, then you're in chat. You can re-run it any time from Settings.
              </p>
            </div>
          )}

          {step === 1 && (
            <div className="min-rise">
              <h2 className="font-display text-xl font-bold tracking-tight">Your models</h2>
              <p className="mt-1.5 text-sm leading-relaxed" style={{ color: "var(--min-text-2)" }}>
                {hasProblem
                  ? "Some bundled files are missing or damaged. You can download verified copies below — downloads only start when you press the button."
                  : "Minerva checks the bundled model files on this machine. Everything runs here — no account, no network needed."}
              </p>

              <div className="mt-4 rounded-2xl p-4" style={{ background: "var(--min-surface)", border: "1px solid var(--min-border)" }}>
                <div className="flex items-center gap-2 text-sm font-semibold">
                  {models === null ? (
                    <Loader2 size={16} className="animate-spin" />
                  ) : allPresent ? (
                    <CheckCircle2 size={16} className="text-emerald-500" />
                  ) : (
                    <AlertTriangle size={16} className="text-amber-500" />
                  )}
                  Bundled models
                  <button
                    onClick={verify}
                    disabled={verifying || downloading || missingCore.length > 0}
                    className="min-btn-ghost ml-auto px-3 py-1.5 text-xs font-semibold disabled:opacity-50"
                    style={{ color: "var(--min-text)" }}
                  >
                    {verifying ? "Verifying…" : "Verify files are intact"}
                  </button>
                </div>
                <p className="mt-1 text-xs" style={{ color: "var(--min-text-3)" }}>
                  Checks each file against its pinned fingerprint (SHA-256) so a corrupted download is caught before first use.
                </p>
                <ul className="mt-3 space-y-1.5 text-sm">
                  {core.map((m) => {
                    const word = statusWord(m, hasVerified);
                    return (
                      <li key={m.id} className="flex items-baseline justify-between gap-3">
                        <span className="truncate" style={{ color: "var(--min-text-2)" }}>{m.file_name}</span>
                        <span className="flex shrink-0 items-center gap-2">
                          {formatGb(m.size_bytes) && (
                            <span className="text-xs" style={{ color: "var(--min-text-3)" }}>{formatGb(m.size_bytes)}</span>
                          )}
                          <span className={STATUS_CLASS[word]}>{word}</span>
                        </span>
                      </li>
                    );
                  })}
                  {models !== null && core.length === 0 && (
                    <li style={{ color: "var(--min-text-2)" }}>No model manifest found.</li>
                  )}
                </ul>

                {hasProblem && !downloading && (
                  <div className="mt-3 pt-3" style={{ borderTop: "1px solid var(--min-border)" }}>
                    <p className="text-sm" style={{ color: "var(--min-text-2)" }}>
                      Downloads only start when you press the button. Each file is
                      checked against its pinned fingerprint before it is used, and
                      nothing is sent anywhere else. You can cancel mid-download;
                      an interrupted file can resume.
                    </p>
                    {downloadError && (
                      <p className="mt-2 text-sm text-red-600 dark:text-red-400">
                        {downloadError.fileName}: {downloadError.message}
                      </p>
                    )}
                    <button
                      onClick={downloadNeeded}
                      disabled={verifying}
                      className="min-btn-primary mt-3 px-4 py-2 text-sm disabled:opacity-50"
                    >
                      {downloadLabel}
                    </button>
                  </div>
                )}

                {downloading && progress && (
                  <div className="mt-3 pt-3" style={{ borderTop: "1px solid var(--min-border)" }}>
                    <div className="flex items-center justify-between gap-3 text-sm" style={{ color: "var(--min-text-2)" }}>
                      <span className="truncate">
                        Downloading {progress.fileName}
                        {progress.total > 0 ? ` — ${percent}%` : "…"}
                      </span>
                      <button
                        onClick={cancelCurrentDownload}
                        className="min-btn-ghost shrink-0 px-3 py-1.5 text-sm font-medium"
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
                      className="mt-2 h-2 overflow-hidden rounded-full"
                      style={{ background: "var(--min-border)" }}
                    >
                      <div
                        className="h-full rounded-full transition-all"
                        style={{ width: `${percent}%`, background: "linear-gradient(90deg,#0891b2,#22d3ee,#67e8f9)" }}
                      />
                    </div>
                  </div>
                )}
              </div>

              <div className="mt-4 rounded-2xl p-4" style={{ background: "var(--min-surface)", border: "1px solid var(--min-border)" }}>
                <div className="flex items-center gap-2 text-sm font-semibold">
                  <Cpu size={16} style={{ color: "var(--min-accent-bright)" }} />
                  Where should inference run?
                </div>
                <div className="mt-3 grid grid-cols-3 gap-2">
                  {PROFILES.map((p) => (
                    <button
                      key={p.id}
                      onClick={() => setProfile(p.id)}
                      aria-pressed={profile === p.id}
                      className="rounded-xl px-3 py-2.5 text-left text-sm"
                      style={
                        profile === p.id
                          ? { background: "var(--min-accent-soft)", border: "1px solid var(--min-accent-bright)", color: "var(--min-text)" }
                          : { background: "var(--min-panel)", border: "1px solid var(--min-border)", color: "var(--min-text-2)" }
                      }
                      title={p.detail}
                    >
                      <span className="block font-semibold">{p.label}</span>
                      <span className="mt-0.5 block text-xs leading-snug" style={{ color: "var(--min-text-3)" }}>{p.detail}</span>
                    </button>
                  ))}
                </div>
                <p className="mt-3 border-t pt-2.5 text-xs leading-relaxed" style={{ borderColor: "var(--min-border)", color: "var(--min-text-3)" }}>
                  Saved as your preference; engine routing uses config defaults. No performance is claimed for any profile here.
                </p>
              </div>
            </div>
          )}

          {step === 2 && (
            <div className="min-rise">
              <h2 className="font-display text-xl font-bold tracking-tight">Try it</h2>
              <p className="mt-1.5 text-sm leading-relaxed" style={{ color: "var(--min-text-2)" }}>
                Pick a starter question — it lands in the chat box, ready to send.
                Press <strong>Continue</strong>, finish the tour, then hit Send.
              </p>
              <div className="mt-4 flex flex-wrap gap-2">
                {EXAMPLE_PROMPTS.map((s) => (
                  <button
                    key={s}
                    onClick={() => {
                      setTriedPrompt(s);
                      onTryPrompt?.(s);
                    }}
                    className="min-chip flex items-center gap-2 px-4 py-2.5 text-sm"
                    style={
                      triedPrompt === s
                        ? { borderColor: "var(--min-accent-bright)", color: "var(--min-accent-bright)", background: "var(--min-accent-soft)" }
                        : undefined
                    }
                  >
                    <Sparkles size={14} />
                    {s}
                  </button>
                ))}
              </div>
              {triedPrompt && (
                <p className="mt-3 flex items-center gap-2 rounded-xl px-3.5 py-2.5 text-sm" style={{ background: "var(--min-accent-soft)", color: "var(--min-text-2)", border: "1px solid var(--min-border)" }}>
                  <CheckCircle2 size={16} className="shrink-0 text-emerald-500" />
                  “{triedPrompt}” is in the chat box behind this tour.
                </p>
              )}
              <div className="mt-5 rounded-2xl p-4 text-sm leading-relaxed" style={{ background: "var(--min-surface)", border: "1px solid var(--min-border)", color: "var(--min-text-2)" }}>
                <strong style={{ color: "var(--min-text)" }}>Two ways to ask:</strong> plain
                chat answers from the model itself; <strong style={{ color: "var(--min-text)" }}>Ask my documents</strong> answers
                only from files you add, and shows a checked quote for every claim —
                or says it can't support an answer.
              </div>
            </div>
          )}

          {step === 3 && (
            <div className="min-rise">
              <h2 className="font-display text-xl font-bold tracking-tight">Your documents</h2>
              <p className="mt-1.5 text-sm leading-relaxed" style={{ color: "var(--min-text-2)" }}>
                Add Markdown, text or HTML files and Minerva indexes them locally.
                Then “Ask my documents” answers from those files alone, with a
                verbatim quote you can open for every claim.
              </p>
              <div className="mt-4 space-y-2.5">
                {[
                  "Files never leave this machine — indexing happens on-device.",
                  "Unsupported formats (like PDF for now) are skipped, not silently mangled.",
                  "Turn a document off any time and it's excluded from answers.",
                ].map((line) => (
                  <p key={line} className="flex gap-2.5 text-sm" style={{ color: "var(--min-text-2)" }}>
                    <FileText size={16} className="mt-0.5 shrink-0" style={{ color: "var(--min-accent-bright)" }} />
                    {line}
                  </p>
                ))}
              </div>
              {onOpenDocuments && (
                <button
                  onClick={() => onOpenDocuments(profile)}
                  className="min-btn-ghost mt-5 flex items-center gap-2 px-4 py-2.5 text-sm font-semibold"
                >
                  <FileText size={16} /> Open Documents now
                </button>
              )}
              <p className="mt-2 text-xs" style={{ color: "var(--min-text-3)" }}>
                You can also add files later from the Documents tab or the + button in chat.
              </p>
            </div>
          )}

          {step === 4 && (
            <div className="min-rise text-center">
              <div className="flex justify-center">
                <MinervaMark size={64} />
              </div>
              <h2 className="font-display mt-4 text-xl font-bold tracking-tight">You're ready</h2>
              <p className="mx-auto mt-2 max-w-sm text-sm leading-relaxed" style={{ color: "var(--min-text-2)" }}>
                {hasProblem
                  ? "Some models still need attention — chat will tell you exactly what's missing when you try. Everything else is set."
                  : "Models are in place and checked. Open chat and ask Minerva anything."}
              </p>
              <div className="mx-auto mt-5 grid max-w-sm grid-cols-3 gap-2 text-center">
                {[
                  { label: "Chat", hint: "Ctrl+1" },
                  { label: "Documents", hint: "Ctrl+2" },
                  { label: "Settings", hint: "Ctrl+4" },
                ].map((s) => (
                  <div key={s.label} className="rounded-xl px-2 py-3" style={{ background: "var(--min-surface)", border: "1px solid var(--min-border)" }}>
                    <div className="text-sm font-semibold">{s.label}</div>
                    <kbd className="mt-1 inline-block rounded px-1.5 py-0.5 text-[10px]" style={{ background: "var(--min-elevated)", color: "var(--min-text-3)" }}>{s.hint}</kbd>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* Footer nav */}
        <div className="px-6 py-4" style={{ borderTop: "1px solid var(--min-border)", background: "var(--min-panel)" }}>
          {hasProblem && models !== null && step === 1 && (
            <p className="pb-3 text-center text-xs text-amber-600 dark:text-amber-400">
              Some models are missing or damaged — you can continue; chat will report exactly what is needed.
            </p>
          )}
          <div className="flex items-center gap-2">
          {step > 0 ? (
            <button
              onClick={() => setStep((s) => s - 1)}
              className="min-btn-ghost flex items-center gap-1.5 px-4 py-2.5 text-sm font-semibold"
            >
              <ArrowLeft size={15} /> Back
            </button>
          ) : (
            <span />
          )}
          <span className="mx-auto text-xs" style={{ color: "var(--min-text-3)" }}>
            {step + 1} of {STEPS.length}
          </span>
          {last ? (
            <button
              onClick={() => onFinish(profile)}
              className="min-btn-primary flex items-center gap-1.5 px-5 py-2.5 text-sm"
            >
              Open chat <ArrowRight size={15} />
            </button>
          ) : (
            <button
              onClick={() => setStep((s) => s + 1)}
              className="min-btn-primary flex items-center gap-1.5 px-5 py-2.5 text-sm"
            >
              Continue <ArrowRight size={15} />
            </button>
          )}
          </div>
        </div>
      </div>
    </div>
  );
}
