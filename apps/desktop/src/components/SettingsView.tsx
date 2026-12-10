import { useEffect, useState } from "react";
import { BadgeCheck, BadgeX, Loader2, ShieldCheck } from "lucide-react";
import { backend } from "../bridge";
import type { ModelDto } from "../types";

interface Props {
  settings: Record<string, string>;
  onSetting: (key: string, value: string) => void;
  onRunFirstRun: () => void;
  onDeletedAll: () => void;
}

function mb(bytes: number | null): string {
  return bytes === null ? "—" : `${(bytes / 1_000_000).toFixed(0)} MB`;
}

/** Settings bound to persisted core settings. Full config.toml schema
 *  binding is P8 (roadmap); nothing here pretends to be wired if it is not. */
export function SettingsView({ settings, onSetting, onRunFirstRun, onDeletedAll }: Props) {
  const [models, setModels] = useState<ModelDto[] | null>(null);
  const [modelsError, setModelsError] = useState<string | null>(null);
  const [verifying, setVerifying] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);

  useEffect(() => {
    backend
      .listModels()
      .then(setModels)
      .catch((e) => {
        setModels([]);
        setModelsError(String(e));
      });
  }, []);

  async function verify() {
    setVerifying(true);
    setModelsError(null);
    try {
      setModels(await backend.verifyModels());
    } catch (e) {
      // Surface load/IO failures instead of swallowing them (fresh lane):
      // a read error is not the same signal as a hash mismatch.
      setModelsError(String(e));
      setModels((m) => m ?? []);
    } finally {
      setVerifying(false);
    }
  }

  const theme = settings.theme ?? "dark";

  return (
    <div className="mx-auto w-full max-w-3xl space-y-6 p-5">
      <h2 className="text-base font-semibold">Settings</h2>

      <section className="rounded-xl border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900">
        <h3 className="text-sm font-semibold">Appearance</h3>
        <div className="mt-2 flex gap-2" role="radiogroup" aria-label="Theme">
          {["light", "dark"].map((t) => (
            <button
              key={t}
              role="radio"
              aria-checked={theme === t}
              onClick={() => onSetting("theme", t)}
              className={`rounded-lg px-3 py-1.5 text-sm capitalize ${
                theme === t
                  ? "bg-sky-600 text-white"
                  : "border border-zinc-300 dark:border-zinc-700"
              }`}
            >
              {t}
            </button>
          ))}
        </div>
        <p className="mt-3 text-xs text-zinc-600 dark:text-zinc-400">
          Reasoning blocks are deferred: the engine stream carries no
          separate reasoning channel in P7, so there is no working toggle
          to offer yet (recorded in the changelog, not stubbed here).
        </p>
      </section>

      <section className="rounded-xl border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900">
        <h3 className="text-sm font-semibold">Inference profile</h3>
        <div className="mt-2 space-y-1.5">
          {[
            ["cpu", "CPU — runs everywhere, slower."],
            ["gpu", "GPU — graphics card when available, CPU fallback."],
            ["balanced", "Balanced — GPU for chat when present."],
          ].map(([id, label]) => (
            <label key={id} className="flex items-center gap-2 text-sm">
              <input
                type="radio"
                name="profile"
                checked={(settings.profile ?? "balanced") === id}
                onChange={() => onSetting("profile", id)}
              />
              {label}
            </label>
          ))}
        </div>
        <p className="mt-1 text-xs text-zinc-600 dark:text-zinc-400">
          Stored now; the engine wiring that honours it per-device lands with
          packaging (P9). No performance is claimed for it here.
        </p>
      </section>

      <section className="rounded-xl border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900">
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-semibold">Models on this machine</h3>
          <button
            onClick={verify}
            disabled={verifying}
            className="flex items-center gap-1.5 rounded-lg bg-sky-600 px-3 py-1.5 text-sm font-medium text-white disabled:opacity-50"
          >
            {verifying ? <Loader2 size={14} className="animate-spin" /> : <ShieldCheck size={14} />}
            Verify all (SHA-256)
          </button>
        </div>
        <p className="mt-1 text-xs text-zinc-600 dark:text-zinc-400">
          Backend:{" "}
          {backend.kind === "tauri"
            ? "desktop core (engine in-process)"
            : "browser preview (mock bridge — for UI review and screenshots only)"}
          .
        </p>
        {modelsError && (
          <p className="mt-3 rounded-lg bg-red-50 p-3 text-sm text-red-800 dark:bg-red-950 dark:text-red-200">
            Could not read the model manifest: {modelsError}
          </p>
        )}
        {models === null ? (
          <p className="mt-3 flex items-center gap-2 text-sm text-zinc-500">
            <Loader2 size={15} className="animate-spin" /> Checking models…
          </p>
        ) : (
          <table className="mt-3 w-full text-left text-sm">
            <tbody>
              {models.map((m) => (
                <tr key={m.id} className="border-t border-zinc-100 dark:border-zinc-800">
                  <td className="py-2 pr-3">
                    <div className="font-medium">{m.id}</div>
                    <div className="text-xs text-zinc-600 dark:text-zinc-400">{m.file_name} · {mb(m.size_bytes)}</div>
                  </td>
                  <td className="py-2 text-right">
                    {!m.present ? (
                      <span className="text-amber-700 dark:text-amber-400">missing</span>
                    ) : m.verified === true ? (
                      <span className="inline-flex items-center gap-1 text-emerald-700 dark:text-emerald-400">
                        <BadgeCheck size={15} /> verified
                      </span>
                    ) : m.verified === false ? (
                      <span className="inline-flex items-center gap-1 text-red-700 dark:text-red-300">
                        <BadgeX size={15} /> mismatch
                      </span>
                    ) : (
                      <span className="text-zinc-500">present · not checked</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        <button
          onClick={onRunFirstRun}
          className="mt-3 rounded-lg border border-zinc-300 px-3 py-1.5 text-sm dark:border-zinc-700"
        >
          Run first-run wizard again
        </button>
      </section>

      <section className="rounded-xl border border-red-200 bg-white p-4 dark:border-red-900/60 dark:bg-zinc-900">
        <h3 className="text-sm font-semibold text-red-800 dark:text-red-300">Danger zone</h3>
        <p className="mt-1 text-sm text-zinc-600 dark:text-zinc-300">
          Delete all conversations, messages and settings stored by the app.
          Documents in the library are not touched here.
        </p>
        {confirmDelete ? (
          <button
            onClick={async () => {
              await backend.deleteAllData();
              setConfirmDelete(false);
              onDeletedAll();
            }}
            className="mt-2 rounded-lg bg-red-600 px-3 py-1.5 text-sm font-medium text-white"
          >
            Confirm — delete all app data
          </button>
        ) : (
          <button
            onClick={() => setConfirmDelete(true)}
            className="mt-2 rounded-lg border border-red-300 px-3 py-1.5 text-sm text-red-700 dark:border-red-800 dark:text-red-300"
          >
            Delete all app data
          </button>
        )}
      </section>
    </div>
  );
}
