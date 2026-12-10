import { useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, Cpu, Loader2, ShieldCheck } from "lucide-react";
import { backend } from "../bridge";
import type { ModelDto } from "../types";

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

/** First-run wizard (spec §2 flow 1): models found, SHA-256 verified,
 *  profile chosen, then land in chat. */
export function FirstRun({ onFinish }: { onFinish: (profile: string) => void }) {
  const [models, setModels] = useState<ModelDto[] | null>(null);
  const [verifying, setVerifying] = useState(false);
  const [profile, setProfile] = useState("balanced");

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
    } finally {
      setVerifying(false);
    }
  }

  const core = (models ?? []).filter((m) => !m.id.includes("judge"));
  const allPresent = core.length > 0 && core.every((m) => m.present);

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-zinc-950/70 p-4">
      <div className="max-h-[92vh] w-full max-w-lg overflow-y-auto rounded-2xl bg-white p-6 shadow-2xl dark:bg-zinc-900">
        <h1 className="text-lg font-semibold">Welcome to Inf-Pipeline</h1>
        <p className="mt-1 text-sm text-zinc-600 dark:text-zinc-300">
          Everything runs on this machine — no account, no network needed.
          Three quick checks, then you are in chat.
        </p>

        <div className="mt-5 space-y-3">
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
              {(core.length ? core : []).map((m) => (
                <li key={m.id} className="flex justify-between gap-3">
                  <span className="truncate">{m.file_name}</span>
                  <span>{m.present ? "present" : "missing"}</span>
                </li>
              ))}
              {models !== null && core.length === 0 && <li>No model manifest found.</li>}
            </ul>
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
              disabled={verifying || !allPresent}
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
            <p className="mt-2 text-xs text-zinc-500">
              Stored now; per-device engine wiring lands with packaging
              (P9). No performance is claimed for any profile here.
            </p>
          </div>
        </div>

        <button
          onClick={() => onFinish(profile)}
          className="mt-5 w-full rounded-xl bg-sky-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-sky-500"
        >
          Open chat
        </button>
        {!allPresent && models !== null && (
          <p className="mt-2 text-center text-xs text-amber-700 dark:text-amber-400">
            Some models are missing — chat will report exactly what is needed.
          </p>
        )}
      </div>
    </div>
  );
}
