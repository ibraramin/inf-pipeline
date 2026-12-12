import { useEffect, useState } from "react";
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  CheckCircle2,
  FileText,
  Loader2,
  Lock,
  MessageCircle,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { backend } from "../../bridge";
import type { ModelDto } from "../../types";
import { Btn, MinervaMark } from "../../components/ui";
import { downloadOneModel, type DownloadProgress } from "../models/ModelManager";

const PROFILES = [
  { id: "cpu", label: "CPU", detail: "Runs everywhere. Slower, no GPU needed." },
  { id: "gpu", label: "GPU", detail: "Uses your graphics card when available; falls back to CPU." },
  { id: "balanced", label: "Balanced", detail: "GPU for chat when present, CPU for everything else." },
];

const STEPS = ["Welcome", "Models", "Try it", "Documents", "Done"] as const;
const EXAMPLE_PROMPTS = ["What is Rust?", "Summarize my documents", "Write a haiku about autumn"];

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

function formatGb(bytes: number | null | undefined): string | null {
  if (!bytes || bytes <= 0) return null;
  return `${(bytes / 1e9).toFixed(1)} GB`;
}

/* Broom tokens only (pre-broom token names are gone). */
const INK = "var(--ink)";
const MUTED = "var(--muted)";
const SURFACE = "var(--surface)";
const SUNKEN = "var(--sunken)";
const BORDER = "var(--line)";
const SEGMENT_IDLE = "var(--sunken-hover)";
const DANGER = "var(--danger)";
const WARNING = "var(--warning-text)";

interface Props {
  onFinish: (profile: string) => void;
  onTryPrompt?: (prompt: string) => void;
  onOpenDocuments?: (profile: string) => void;
}

/** Minerva first-open tutorial: welcome → models → try it → documents →
 *  done. Broom overlay card; model checks/downloads keep the honesty rules
 *  (explicit press only, GB sizes, progress + cancel, missing ≠ damaged).
 *  Every exit persists the chosen profile via App callbacks. */
export function FirstRun({ onFinish, onTryPrompt, onOpenDocuments }: Props) {
  const [step, setStep] = useState(0);
  const [models, setModels] = useState<ModelDto[] | null>(null);
  const [verifying, setVerifying] = useState(false);
  const [hasVerified, setHasVerified] = useState(false);
  const [profile, setProfile] = useState("balanced");
  const [downloading, setDownloading] = useState(false);
  const [progress, setProgress] = useState<DownloadProgress | null>(null);
  const [downloadError, setDownloadError] = useState<{ fileName: string; message: string } | null>(null);
  const [triedPrompt, setTriedPrompt] = useState<string | null>(null);

  useEffect(() => {
    backend.listModels().then(setModels).catch(() => setModels([]));
  }, []);

  async function verify() {
    setVerifying(true);
    try {
      setModels(await backend.verifyModels());
      setHasVerified(true);
    } catch {
      /* keep the last known list */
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

  async function downloadNeeded() {
    setDownloading(true);
    setDownloadError(null);
    setProgress(null);
    for (const target of downloadTargets) {
      const err = await downloadOneModel(target, setProgress);
      if (err) {
        setDownloading(false);
        setProgress(null);
        setDownloadError({ fileName: target.file_name, message: err });
        return;
      }
    }
    setDownloading(false);
    setProgress(null);
    await verify();
  }

  const percent =
    progress && progress.total > 0
      ? Math.min(100, Math.round((progress.downloaded / progress.total) * 100))
      : 0;
  const last = step === STEPS.length - 1;

  const titleSize = { fontSize: 17, lineHeight: 1.3 } as const;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4 backdrop-blur-sm"
      style={{ background: "rgba(20, 20, 20, 0.5)" }}
    >
      <div
        className="card grid w-full"
        role="dialog"
        aria-label="Welcome to Minerva"
        style={{
          background: SURFACE,
          color: INK,
          borderRadius: 16,
          maxWidth: 560,
          padding: 24,
          gap: 16,
          boxShadow: "none",
          maxHeight: "92vh",
          overflow: "hidden",
          gridTemplateRows: "auto auto minmax(0, 1fr) auto",
        }}
      >
        <div className="flex items-center gap-3">
          <MinervaMark size={34} />
          <button
            onClick={() => onFinish(profile)}
            className="ml-auto text-xs font-medium underline underline-offset-4"
            style={{ color: MUTED }}
          >
            Skip tutorial
          </button>
        </div>

        <div>
          <div className="flex items-end gap-2" aria-label={`Step ${step + 1} of ${STEPS.length}: ${STEPS[step]}`}>
            {STEPS.map((label, i) => (
              <button
                key={label}
                onClick={() => i < step && setStep(i)}
                aria-label={`Go to step ${i + 1}: ${label}`}
                aria-current={i === step ? "step" : undefined}
                className="h-1.5 transition-all"
                style={{
                  flex: i === step ? "2 1 0%" : "1 1 0%",
                  borderRadius: 6,
                  background: i === step ? INK : SEGMENT_IDLE,
                }}
                title={label}
              />
            ))}
          </div>
          <div className="mt-2 font-mono text-xs" style={{ color: MUTED }}>
            Step {step + 1} of {STEPS.length} · {STEPS[step]}
          </div>
        </div>

        <div className="min-h-0 overflow-y-auto">
          {step === 0 && (
            <div>
              <h1 className="font-mono font-bold" style={{ ...titleSize, color: INK }}>Welcome to Minerva</h1>
              <p className="mt-2 text-sm leading-relaxed">
                A private AI assistant that lives entirely on this machine — chat,
                and ask questions over your own documents, with no account and
                nothing sent anywhere else.
              </p>
              <div className="mt-4">
                {[
                  { icon: <Lock size={18} />, title: "Private by design", body: "Everything runs locally. Your chats and documents stay on this device." },
                  { icon: <MessageCircle size={18} />, title: "Chat, or ask your documents", body: "Plain chat for everyday questions — or answers grounded in files you add, with checked quotes." },
                  { icon: <ShieldCheck size={18} />, title: "Honest about its limits", body: "When your documents don't support an answer, Minerva says so instead of guessing." },
                ].map((f) => (
                  <div key={f.title} className="flex gap-3 py-3" style={{ borderBottom: `1px solid ${BORDER}` }}>
                    <span style={{ color: INK }}>{f.icon}</span>
                    <span>
                      <span className="block text-sm font-semibold" style={{ color: INK }}>{f.title}</span>
                      <span className="mt-0.5 block text-sm" style={{ color: MUTED }}>{f.body}</span>
                    </span>
                  </div>
                ))}
              </div>
              <p className="mt-3 text-xs" style={{ color: MUTED }}>
                A two-minute tour, then you’re in chat. You can re-run it any time from Settings.
              </p>
            </div>
          )}

          {step === 1 && (
            <div>
              <h2 className="font-mono font-bold" style={{ ...titleSize, color: INK }}>Your models</h2>
              <p className="mt-2 text-sm leading-relaxed">
                {hasProblem
                  ? "Some bundled files are missing or damaged. You can download verified copies below — downloads only start when you press the button."
                  : "Minerva checks the bundled model files on this machine. Everything runs here — no account, no network needed."}
              </p>

              <div className="mt-4" style={{ background: SUNKEN, borderRadius: 10, padding: 12 }}>
                <div className="flex items-center gap-2 text-sm font-semibold">
                  {models === null ? (
                    <Loader2 size={16} className="animate-spin" />
                  ) : allPresent ? (
                    <CheckCircle2 size={16} style={{ color: INK }} />
                  ) : (
                    <AlertTriangle size={16} style={{ color: WARNING }} />
                  )}
                  Bundled models
                  <Btn
                    onClick={verify}
                    disabled={verifying || downloading || missingCore.length > 0}
                    className="ml-auto px-3 py-1.5 text-xs"
                  >
                    {verifying ? "Verifying…" : "Verify files are intact"}
                  </Btn>
                </div>
                <p className="mt-1 text-xs" style={{ color: MUTED }}>
                  Checks each file against its pinned fingerprint (SHA-256) so a corrupted download is caught before first use.
                </p>
                <ul className="mt-3 grid gap-1.5 font-mono text-xs">
                  {core.map((m) => {
                    const word = statusWord(m, hasVerified);
                    return (
                      <li key={m.id} className="flex items-baseline justify-between gap-3">
                        <span className="truncate" style={{ color: MUTED }}>{m.file_name}</span>
                        <span className="flex shrink-0 items-center gap-2">
                          {formatGb(m.size_bytes) && (
                            <span style={{ color: MUTED }}>{formatGb(m.size_bytes)}</span>
                          )}
                          {word === "verified" ? (
                            <span className="valid-badge" style={{ borderRadius: 6, padding: "1px 6px" }}>verified</span>
                          ) : word === "present" ? (
                            <span style={{ color: MUTED }}>present</span>
                          ) : (
                            <span style={{ color: word === "missing" ? WARNING : DANGER }}>{word}</span>
                          )}
                        </span>
                      </li>
                    );
                  })}
                  {models !== null && core.length === 0 && (
                    <li style={{ color: MUTED }}>No model manifest found.</li>
                  )}
                </ul>

                {hasProblem && !downloading && (
                  <div className="mt-3 pt-3" style={{ borderTop: `1px solid ${BORDER}` }}>
                    <p className="text-sm leading-relaxed">
                      Downloads only start when you press the button. Each file is
                      checked against its pinned fingerprint before it is used, and
                      nothing is sent anywhere else. You can cancel mid-download;
                      an interrupted file can resume.
                    </p>
                    {downloadError && (
                      <p className="mt-2 text-sm" style={{ color: DANGER }}>
                        {downloadError.fileName}: {downloadError.message}
                      </p>
                    )}
                    <Btn variant="primary" onClick={downloadNeeded} disabled={verifying} className="mt-3 px-4 py-2 text-sm">
                      {downloadLabel}
                    </Btn>
                  </div>
                )}

                {downloading && progress && (
                  <div className="mt-3 pt-3" style={{ borderTop: `1px solid ${BORDER}` }}>
                    <div className="flex items-center justify-between gap-3 text-sm">
                      <span className="truncate">
                        Downloading {progress.fileName}
                        {progress.total > 0 ? ` — ${percent}%` : "…"}
                      </span>
                      <Btn onClick={() => void backend.cancelDownload(progress.id).catch(() => {})} className="shrink-0 px-3 py-1.5 text-sm">
                        Cancel download
                      </Btn>
                    </div>
                    <div
                      role="progressbar"
                      aria-label={`Downloading ${progress.fileName}`}
                      aria-valuemin={0}
                      aria-valuemax={100}
                      aria-valuenow={percent}
                      className="mt-2 overflow-hidden"
                      style={{ height: 6, borderRadius: 6, background: BORDER }}
                    >
                      <div className="h-full transition-all" style={{ width: `${percent}%`, background: INK }} />
                    </div>
                  </div>
                )}
              </div>

              <div className="mt-4 text-sm font-semibold">Where should inference run?</div>
              <div className="mt-2 grid gap-2" role="radiogroup" aria-label="Where should inference run?">
                {PROFILES.map((p) => {
                  const selected = profile === p.id;
                  return (
                    <label
                      key={p.id}
                      className="flex cursor-pointer items-start gap-3 text-sm"
                      style={{
                        background: selected ? SURFACE : SUNKEN,
                        border: `1px solid ${selected ? INK : "transparent"}`,
                        borderRadius: 10,
                        padding: 12,
                      }}
                      title={p.detail}
                    >
                      <input
                        type="radio"
                        name="profile"
                        value={p.id}
                        checked={selected}
                        onChange={() => setProfile(p.id)}
                        className="mt-0.5 shrink-0"
                        style={{ accentColor: INK }}
                      />
                      <span>
                        <span className="block font-semibold">{p.label}</span>
                        <span className="mt-0.5 block text-xs leading-snug" style={{ color: MUTED }}>{p.detail}</span>
                      </span>
                    </label>
                  );
                })}
              </div>
              <p className="mt-3 text-xs leading-relaxed" style={{ color: MUTED }}>
                Saved as your preference; engine routing uses config defaults. No performance is claimed for any profile here.
              </p>
            </div>
          )}

          {step === 2 && (
            <div>
              <h2 className="font-mono font-bold" style={{ ...titleSize, color: INK }}>Try it</h2>
              <p className="mt-2 text-sm leading-relaxed">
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
                    className="inline-flex items-center gap-2 px-3 py-2 text-sm transition hover:brightness-95"
                    style={{
                      borderRadius: 6,
                      padding: 12,
                      background: triedPrompt === s ? SURFACE : SUNKEN,
                      border: `1px solid ${triedPrompt === s ? INK : "transparent"}`,
                      color: INK,
                    }}
                  >
                    <Sparkles size={14} />
                    {s}
                  </button>
                ))}
              </div>
              {triedPrompt && (
                <p className="mt-3 flex items-center gap-2 text-sm" style={{ background: SUNKEN, borderRadius: 10, padding: 12 }}>
                  <CheckCircle2 size={16} className="shrink-0" />
                  “{triedPrompt}” is in the chat box behind this tour.
                </p>
              )}
              <div className="mt-4 text-sm leading-relaxed" style={{ background: SUNKEN, borderRadius: 10, padding: 12 }}>
                <strong>Two ways to ask:</strong> plain chat answers from the model
                itself; <strong>Ask my documents</strong> answers only from files
                you add, and shows a checked quote for every claim — or says it
                can’t support an answer.
              </div>
            </div>
          )}

          {step === 3 && (
            <div>
              <h2 className="font-mono font-bold" style={{ ...titleSize, color: INK }}>Your documents</h2>
              <p className="mt-2 text-sm leading-relaxed">
                Add Markdown, text or HTML files and Minerva indexes them locally.
                Then “Ask my documents” answers from those files alone, with a
                verbatim quote you can open for every claim.
              </p>
              <div className="mt-4">
                {[
                  "Files never leave this machine — indexing happens on-device.",
                  "Unsupported formats (like PDF for now) are skipped, not silently mangled.",
                  "Turn a document off any time and it's excluded from answers.",
                ].map((line) => (
                  <p key={line} className="flex gap-2.5 py-2.5 text-sm" style={{ borderBottom: `1px solid ${BORDER}` }}>
                    <FileText size={16} className="mt-0.5 shrink-0" style={{ color: INK }} />
                    {line}
                  </p>
                ))}
              </div>
              {onOpenDocuments && (
                <>
                  <Btn onClick={() => onOpenDocuments(profile)} className="mt-4 px-4 py-2.5 text-sm font-semibold">
                    <FileText size={16} /> Open Documents now
                  </Btn>
                  <p className="mt-2 text-xs" style={{ color: MUTED }}>
                    This ends the tour — you can rerun it anytime from Settings.
                  </p>
                </>
              )}
              <p className="mt-2 text-xs" style={{ color: MUTED }}>
                You can also add files later from the Documents tab or the + button in chat.
              </p>
            </div>
          )}

          {step === 4 && (
            <div className="text-center">
              <div className="flex justify-center">
                <MinervaMark size={64} />
              </div>
              <h2 className="mt-4 font-mono font-bold" style={{ ...titleSize, color: INK }}>You’re ready</h2>
              <p className="mx-auto mt-2 max-w-sm text-sm leading-relaxed">
                {hasProblem
                  ? "Some models still need attention — chat will tell you exactly what’s missing when you try. Everything else is set."
                  : "Models are in place and checked. Open chat and ask Minerva anything."}
              </p>
              <div className="mx-auto mt-4 grid max-w-sm grid-cols-3 gap-2 text-center">
                {[
                  { label: "Chat", hint: "Ctrl+1" },
                  { label: "Documents", hint: "Ctrl+2" },
                  { label: "Settings", hint: "Ctrl+4" },
                ].map((s) => (
                  <div key={s.label} style={{ background: SUNKEN, borderRadius: 10, padding: 12 }}>
                    <div className="text-sm font-semibold">{s.label}</div>
                    <kbd className="mt-1 inline-block text-[10px]" style={{ color: MUTED }}>{s.hint}</kbd>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        <div style={{ borderTop: `1px solid ${BORDER}`, paddingTop: 16 }}>
          {hasProblem && models !== null && step === 1 && (
            <p className="pb-3 text-center text-xs" style={{ color: WARNING }}>
              Some models are missing or damaged — you can continue; chat will report exactly what is needed.
            </p>
          )}
          <div className="flex items-center gap-2">
            {step > 0 ? (
              <Btn onClick={() => setStep((s) => s - 1)} className="px-4 py-2.5 text-sm font-semibold">
                <ArrowLeft size={15} /> Back
              </Btn>
            ) : (
              <span />
            )}
            <span className="mx-auto text-xs" style={{ color: MUTED }}>
              {step + 1} of {STEPS.length}
            </span>
            {last ? (
              <Btn variant="primary" onClick={() => onFinish(profile)} className="px-5 py-2.5 text-sm">
                Open chat <ArrowRight size={15} />
              </Btn>
            ) : (
              <Btn variant="primary" onClick={() => setStep((s) => s + 1)} className="px-5 py-2.5 text-sm">
                Continue <ArrowRight size={15} />
              </Btn>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
