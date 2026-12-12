import { useEffect, useRef, useState } from "react";
import { BadgeCheck, BadgeX, Loader2, ShieldCheck, Upload } from "lucide-react";
import { backend } from "../bridge";
import {
  DEFAULT_CONFIG,
  KEYBINDING_ACTIONS,
  SETTINGS_BINDINGS,
  chordFromEvent,
  getDotted,
  parseChord,
  type Binding,
} from "../settingsBindings";
import { isChatCapableModel, modelRoleLabel } from "../types";
import type {
  ConfigDto,
  ModelDto,
  PersonaDto,
  RecipeListDto,
  ThemePackDto,
} from "../types";

interface Props {
  settings: Record<string, string>;
  onSetting: (key: string, value: string) => void;
  onRunFirstRun: () => void;
  onDeletedAll: () => void;
  config: ConfigDto | null;
  onConfigChange: (dto: ConfigDto) => void;
  onSetConfigKey: (key: string, value: string) => Promise<ConfigDto>;
  onResetConfig: (section?: string | null) => Promise<ConfigDto>;
  onPersonasChanged?: () => void;
}

const SECTIONS = [
  "Engine & models",
  "Sampling & chat",
  "Personas",
  "Retrieval",
  "Appearance",
  "Keybindings",
  "Server & privacy",
  "Dev mode",
  "Settings file",
] as const;
type Section = (typeof SECTIONS)[number];

const SECTION_RESETS: Partial<Record<Section, { label: string; backend: string }[]>> = {
  "Engine & models": [
    { label: "Reset engine", backend: "engine" },
    { label: "Reset models", backend: "models" },
  ],
  "Sampling & chat": [
    { label: "Reset sampling", backend: "sampling" },
    { label: "Reset chat", backend: "chat" },
  ],
  Personas: [{ label: "Reset personas", backend: "personas" }],
  Retrieval: [
    { label: "Reset retrieval (rag)", backend: "rag" },
    { label: "Reset rerank", backend: "rerank" },
  ],
  Appearance: [{ label: "Reset appearance (ui)", backend: "ui" }],
  "Server & privacy": [
    { label: "Reset server", backend: "server" },
    { label: "Reset updates", backend: "updates" },
    { label: "Reset privacy", backend: "privacy" },
  ],
};

const RELOAD_LABEL: Record<Binding["reload"], string> = {
  live: "Applies immediately",
  reload: "Reload required",
  restart: "Next launch",
};

function mb(bytes: number | null): string {
  return bytes === null ? "—" : `${(bytes / 1_000_000).toFixed(0)} MB`;
}

function slugify(name: string): string {
  const s = name
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
  return s || "persona";
}

function fmtVal(v: unknown): string {
  if (v === undefined) return "—";
  if (typeof v === "object") return JSON.stringify(v);
  return String(v);
}

export function SettingsView({
  config,
  onConfigChange,
  onSetConfigKey,
  onResetConfig,
  onRunFirstRun,
  onDeletedAll,
  onPersonasChanged,
}: Props) {
  const [section, setSection] = useState<Section>("Engine & models");
  const [search, setSearch] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [diagDismissedGen, setDiagDismissedGen] = useState<number | null>(null);
  const [models, setModels] = useState<ModelDto[] | null>(null);
  const [modelsError, setModelsError] = useState<string | null>(null);
  const [verifying, setVerifying] = useState(false);
  const [importingModel, setImportingModel] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [confirmResetAll, setConfirmResetAll] = useState(false);

  const [personas, setPersonas] = useState<PersonaDto[]>([]);
  const [personaWarnings, setPersonaWarnings] = useState<string[]>([]);
  const [personaForm, setPersonaForm] = useState<PersonaDto>({ id: "", name: "", system_prompt: "" });
  const [personaIsNew, setPersonaIsNew] = useState(false);
  const [personaSel, setPersonaSel] = useState<string | null>(null);

  const [packs, setPacks] = useState<ThemePackDto[]>([]);
  const [packWarnings, setPackWarnings] = useState<string[]>([]);
  const [pendingPackId, setPendingPackId] = useState<string | null>(null);

  const [recipes, setRecipes] = useState<RecipeListDto | null>(null);
  const [recipeError, setRecipeError] = useState<string | null>(null);
  const [recipeName, setRecipeName] = useState("my-recipe");

  const [copiedDebug, setCopiedDebug] = useState(false);
  const [mergeImport, setMergeImport] = useState(true);
  const importFileRef = useRef<HTMLInputElement>(null);

  const cfg = config?.config ?? null;

  async function refreshModels() {
    try {
      setModels(await backend.listModels());
      setModelsError(null);
    } catch (e) {
      setModels([]);
      setModelsError(String(e));
    }
  }

  async function refreshPersonas() {
    try {
      const dto = await backend.listPersonas();
      setPersonas(dto.personas);
      setPersonaWarnings(dto.warnings);
    } catch (e) {
      setError(`Could not load personas: ${String(e)}`);
    }
  }

  useEffect(() => {
    void refreshModels();
    void refreshPersonas();
    backend
      .listThemePacks()
      .then((dto) => {
        setPacks(dto.packs);
        setPackWarnings(dto.warnings);
      })
      .catch(() => {
        /* theme rows still work with built-ins */
      });
    backend
      .listRecipes()
      .then(setRecipes)
      .catch((e) => setRecipeError(String(e)));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function onSet(key: string, value: string) {
    setError(null);
    try {
      const dto = await onSetConfigKey(key, value);
      onConfigChange(dto);
    } catch (e) {
      setError(String(e instanceof Error ? e.message : e));
      throw e;
    }
  }

  async function onResetSection(backendSection: string) {
    setError(null);
    try {
      const dto = await onResetConfig(backendSection);
      onConfigChange(dto);
    } catch (e) {
      setError(String(e instanceof Error ? e.message : e));
    }
  }

  async function verify() {
    setVerifying(true);
    setModelsError(null);
    try {
      setModels(await backend.verifyModels());
    } catch (e) {
      setModelsError(String(e));
      setModels((m) => m ?? []);
    } finally {
      setVerifying(false);
    }
  }

  async function importModel() {
    setImportingModel(true);
    setError(null);
    try {
      const dto = await backend.importModel();
      if (dto) await refreshModels();
    } catch (e) {
      setError(String(e instanceof Error ? e.message : e));
    } finally {
      setImportingModel(false);
    }
  }

  async function savePersonaForm() {
    setError(null);
    const id = personaForm.id.trim();
    if (!id || !personaForm.system_prompt.trim()) {
      setError("A persona needs an id and instructions (system prompt) before it can be saved.");
      return;
    }
    try {
      await backend.savePersona({ ...personaForm, id });
      await refreshPersonas();
      setPersonaIsNew(false);
      setPersonaSel(id);
      onPersonasChanged?.();
    } catch (e) {
      setError(String(e instanceof Error ? e.message : e));
    }
  }

  async function exportSettings() {
    setError(null);
    try {
      const text = await backend.exportConfig();
      download("minerva-config.toml", text, "text/toml");
    } catch (e) {
      setError(String(e instanceof Error ? e.message : e));
    }
  }

  async function importSettingsFile(file: File) {
    setError(null);
    try {
      const text = await file.text();
      const dto = await backend.importConfig(text, mergeImport);
      onConfigChange(dto);
    } catch (e) {
      setError(
        `Import failed: ${String(e instanceof Error ? e.message : e)} (mock preview expects JSON; the desktop app imports TOML)`,
      );
    }
  }

  async function copyDebugBundle() {
    if (!cfg) return;
    const redacted = JSON.parse(JSON.stringify(cfg)) as typeof cfg;
    if (redacted.server.auth_token && redacted.server.auth_token !== "***") {
      redacted.server.auth_token = "***";
    }
    const bundle = {
      config: redacted,
      models: models ?? [],
      exportedAt: new Date().toISOString(),
    };
    try {
      await navigator.clipboard.writeText(JSON.stringify(bundle, null, 2));
      setCopiedDebug(true);
      window.setTimeout(() => setCopiedDebug(false), 2000);
    } catch (e) {
      setError(`Could not copy debug bundle: ${String(e)}`);
    }
  }

  function download(filename: string, text: string, type: string) {
    const blob = new Blob([text], { type });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  }

  const dynamicOptions = (b: Binding): { value: string; label: string; disabled?: boolean }[] | undefined => {
    if (b.key === "models.default" && models) {
      const opts: { value: string; label: string; disabled?: boolean }[] = models.filter(isChatCapableModel).map((m) => ({
        value: m.id,
        label: m.imported ? `${m.id} · your GGUF` : m.id,
      }));
      const cur = String(getDotted(cfg, b.key) ?? "");
      if (cur && !opts.some((o) => o.value === cur)) {
        // Legacy/current default that is not a chat model: shown for context
        // but DISABLED — never selectable through the generic commit (R1).
        const curModel = models.find((m) => m.id === cur);
        const chatCapable = curModel ? isChatCapableModel(curModel) : false;
        opts.unshift({
          value: cur,
          label: chatCapable ? cur : `${cur} (not a chat model)`,
          disabled: !chatCapable,
        });
      }
      return opts;
    }
    if (b.key === "personas.default") {
      const opts = personas.map((p) => ({ value: p.id, label: `${p.name} (${p.id})` }));
      const cur = String(getDotted(cfg, b.key) ?? "");
      if (cur && !opts.some((o) => o.value === cur)) opts.unshift({ value: cur, label: cur });
      return opts;
    }
    if (b.key === "ui.theme") {
      const opts = [...(b.options ?? [])];
      for (const p of packs) {
        if (!opts.some((o) => o.value === p.id)) opts.push({ value: p.id, label: `${p.name} (pack)` });
      }
      return opts;
    }
    return undefined;
  };

  const searching = search.trim().length > 0;
  const searchBindings = searching
    ? SETTINGS_BINDINGS.filter(
        (b) =>
          b.label.toLowerCase().includes(search.trim().toLowerCase()) ||
          b.key.toLowerCase().includes(search.trim().toLowerCase()),
      )
    : [];

  const sectionBindings = SETTINGS_BINDINGS.filter((b) => b.section === section);

  function renderBinding(b: Binding) {
    if (!cfg) return null;
    if (b.key === "ui.keybindings") {
      return (
        <div key={b.key} className="settings-row rounded-lg border border-zinc-200 p-3 dark:border-zinc-800">
          <BindingHead b={b} cfg={cfg} />
          <p className="mt-1 text-sm text-zinc-600 dark:text-zinc-300">
            Shortcuts are managed in the Keybindings section.
          </p>
        </div>
      );
    }
    if (b.key === "models.overrides") {
      return (
        <div key={b.key} className="settings-row rounded-lg border border-zinc-200 p-3 dark:border-zinc-800">
          <BindingHead b={b} cfg={cfg} />
          <p className="mt-1 rounded bg-zinc-50 px-2 py-1 text-xs text-zinc-600 dark:bg-zinc-800/60 dark:text-zinc-300">
            Per-model overrides are stored in the settings file (models.overrides) in config.toml.
            Stored in the settings file; not applied yet.
          </p>
        </div>
      );
    }
    if (b.key === "schema_version") {
      return (
        <div key={b.key} className="settings-row flex flex-wrap items-center gap-2 rounded-lg border border-zinc-200 p-3 dark:border-zinc-800">
          <BindingHead b={b} cfg={cfg} />
          <span className="ml-auto font-mono text-sm">{fmtVal(getDotted(cfg, b.key))}</span>
        </div>
      );
    }
    return (
      <BindingRow
        key={b.key}
        b={b}
        cfg={cfg}
        options={dynamicOptions(b)}
        onSet={onSet}
      />
    );
  }

  function footer(sectionId: Section) {
    const resets = SECTION_RESETS[sectionId] ?? [];
    if (resets.length === 0) return null;
    return (
      <div className="mt-4 flex flex-wrap gap-2 border-t border-zinc-100 pt-3 dark:border-zinc-800">
        {resets.map((r) => (
          <button
            key={r.backend}
            onClick={() => void onResetSection(r.backend)}
            className="rounded-lg border border-zinc-300 px-3 py-1.5 text-xs dark:border-zinc-700"
          >
            {r.label}
          </button>
        ))}
      </div>
    );
  }

  const pendingPack = packs.find((p) => p.id === pendingPackId) ?? null;

  return (
    <div className="mx-auto w-full max-w-6xl p-5">
      <h2 className="font-display text-2xl font-bold tracking-tight">Settings</h2>
      <div className="mt-2 h-1 w-16 rounded-full" style={{ background: "linear-gradient(90deg,#22d3ee,#0891b2)" }} />
      <p className="mt-1 text-xs text-zinc-600 dark:text-zinc-400">
        Backend:{" "}
        {backend.kind === "tauri"
          ? "desktop core (engine in-process)"
          : "browser preview (mock bridge — for UI review and screenshots only)"}
        . “Saved” / “Not yet” badges mean the value is stored but not yet effective — see each row.
      </p>

      {error && (
        <div role="alert" className="mt-3 flex items-center justify-between gap-3 rounded-lg bg-red-50 p-3 text-sm text-red-800 dark:bg-red-950 dark:text-red-200">
          <span>{error}</span>
          <button onClick={() => setError(null)} className="shrink-0 rounded px-1.5 py-0.5 font-medium hover:bg-red-100 dark:hover:bg-red-900">Dismiss</button>
        </div>
      )}
      {config?.diagnostics && diagDismissedGen !== config.generation && (
        <div role="alert" className="mt-3 flex items-center justify-between gap-3 rounded-lg bg-amber-50 p-3 text-sm text-amber-900 dark:bg-amber-950/60 dark:text-amber-200">
          <span>Settings file diagnostic: {config.diagnostics}</span>
          <button onClick={() => setDiagDismissedGen(config.generation)} className="shrink-0 rounded px-1.5 py-0.5 font-medium hover:bg-amber-100 dark:hover:bg-amber-900">Dismiss</button>
        </div>
      )}

      <div className="mt-4 flex flex-col gap-4 md:flex-row">
        <div className="shrink-0 self-start md:sticky md:top-4 md:w-52">
          <label className="block text-xs font-medium text-zinc-500 uppercase dark:text-zinc-400">
            Search settings
            <input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Label or key, e.g. rag.rrf_k"
              className="min-input mt-1 w-full px-3 py-2 text-sm normal-case"
            />
          </label>
          <nav className="mt-3 flex flex-row flex-wrap gap-1 md:flex-col" aria-label="Settings sections">
            {SECTIONS.map((s) => (
              <button
                key={s}
                onClick={() => setSection(s)}
                aria-current={!searching && section === s ? "page" : undefined}
                className={`rounded-lg px-2.5 py-1.5 text-left text-sm ${
                  !searching && section === s
                    ? "bg-cyan-400 text-slate-950 font-semibold shadow-lg shadow-cyan-500/20"
                    : "min-btn-ghost font-medium"
                }`}
              >
                {s}
              </button>
            ))}
          </nav>
        </div>

        <div className="min-w-0 flex-1">
          {!cfg ? (
            <p className="flex items-center gap-2 text-sm text-zinc-500 dark:text-zinc-400">
              <Loader2 size={15} className="animate-spin" /> Loading settings…
            </p>
          ) : searching ? (
            <section className="min-card p-5">
              <h3 className="text-sm font-semibold">Search results</h3>
              <div className="mt-3 space-y-3">
                {searchBindings.length === 0 && <p className="text-sm text-zinc-500 dark:text-zinc-400">No settings match “{search}”.</p>}
                {searchBindings.map(renderBinding)}
              </div>
            </section>
          ) : section === "Engine & models" ? (
            <section className="min-card p-5">
              <h3 className="text-sm font-semibold">Model &amp; engine</h3>
              <div className="mt-3 space-y-3">{sectionBindings.map(renderBinding)}</div>
              {footer(section)}
              <div className="mt-6 border-t border-zinc-100 pt-4 dark:border-zinc-800">
                <div
                  className="mb-4 flex flex-wrap items-center gap-3 rounded-2xl p-4"
                  style={{
                    background: "linear-gradient(135deg, rgb(34 211 238 / 0.16), rgb(8 145 178 / 0.06))",
                    border: "1px solid var(--min-accent-bright)",
                  }}
                >
                  <div className="min-w-56 flex-1">
                    <div className="font-display text-sm font-bold">Use your own GGUF</div>
                    <p className="mt-0.5 text-xs leading-relaxed" style={{ color: "var(--min-text-2)" }}>
                      Bring any GGUF model file — it appears below with a “your GGUF” badge
                      and in the chat model picker.
                    </p>
                  </div>
                  <button onClick={() => void importModel()} disabled={importingModel} className="min-btn-primary flex items-center gap-1.5 px-4 py-2.5 text-sm disabled:opacity-50">
                    <Upload size={15} /> {importingModel ? "Importing…" : "Import GGUF…"}
                  </button>
                </div>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h4 className="text-sm font-semibold">Models on this machine</h4>
                  <span className="flex gap-2">
                    <button onClick={verify} disabled={verifying} className="flex items-center gap-1.5 rounded-lg bg-cyan-400 px-3 py-1.5 text-sm font-semibold text-slate-950 disabled:opacity-50">
                      {verifying ? <Loader2 size={14} className="animate-spin" /> : <ShieldCheck size={14} />} Verify all (SHA-256)
                    </button>
                  </span>
                </div>
                {modelsError && (
                  <p className="mt-3 rounded-lg bg-red-50 p-3 text-sm text-red-800 dark:bg-red-950 dark:text-red-200">
                    Could not read the model manifest: {modelsError}
                  </p>
                )}
                {models === null ? (
                  <p className="mt-3 flex items-center gap-2 text-sm text-zinc-500 dark:text-zinc-400"><Loader2 size={15} className="animate-spin" /> Checking models…</p>
                ) : (
                  <table className="mt-3 w-full text-left text-sm">
                    <tbody>
                      {models.map((m) => (
                        <tr key={m.id} className="border-t border-zinc-100 dark:border-zinc-800">
                          <td className="py-2 pr-3">
                            <div className="font-medium">
                              {m.id}{" "}
                              {m.imported && <span className="rounded-full bg-cyan-100 px-1.5 py-0.5 text-[10px] font-medium text-cyan-800 dark:bg-cyan-950 dark:text-cyan-300">your GGUF</span>}
                              {!isChatCapableModel(m) && (
                                <span className="rounded-full bg-zinc-200 px-1.5 py-0.5 text-[10px] font-medium text-zinc-700 dark:bg-zinc-800 dark:text-zinc-300">
                                  {modelRoleLabel(m) ?? "not a chat model"} · not for chat
                                </span>
                              )}
                            </div>
                            <div className="text-xs text-zinc-600 dark:text-zinc-400">{m.file_name} · {mb(m.size_bytes)}</div>
                          </td>
                          <td className="py-2 text-right">
                            {!m.present ? (
                              <span className="text-amber-700 dark:text-amber-400">missing</span>
                            ) : m.verified === true ? (
                              <span className="inline-flex items-center gap-1 text-emerald-700 dark:text-emerald-400"><BadgeCheck size={15} /> verified</span>
                            ) : m.verified === false ? (
                              <span className="inline-flex items-center gap-1 text-red-700 dark:text-red-300"><BadgeX size={15} /> mismatch</span>
                            ) : (
                              <span className="text-zinc-500 dark:text-zinc-400">present · not checked</span>
                            )}
                            {cfg.models.default !== m.id && isChatCapableModel(m) && (
                              <button onClick={() => void onSet("models.default", m.id)} className="ml-2 rounded border border-zinc-300 px-2 py-0.5 text-xs dark:border-zinc-700">Use</button>
                            )}
                            {cfg.models.default === m.id && <span className="ml-2 text-xs text-zinc-500 dark:text-zinc-400">current</span>}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>
            </section>
          ) : section === "Personas" ? (
            <section className="min-card p-5">
              <h3 className="text-sm font-semibold">Personas</h3>
              <div className="mt-3 space-y-3">{sectionBindings.map(renderBinding)}</div>
              <div className="mt-6 border-t border-zinc-100 pt-4 dark:border-zinc-800">
                <div className="flex items-center justify-between">
                  <h4 className="text-sm font-semibold">Manage personas</h4>
                  <button
                    onClick={() => {
                      setPersonaIsNew(true);
                      setPersonaSel(null);
                      setPersonaForm({ id: "", name: "", system_prompt: "" });
                    }}
                    className="rounded-lg border border-zinc-300 px-3 py-1.5 text-sm dark:border-zinc-700"
                  >
                    New persona
                  </button>
                </div>
                {personaWarnings.map((w) => (
                  <p key={w} className="mt-2 text-xs text-amber-700 dark:text-amber-400">{w}</p>
                ))}
                <ul className="mt-3 space-y-1">
                  {personas.map((p) => (
                    <li key={p.id}>
                      <button
                        onClick={() => {
                          setPersonaSel(p.id);
                          setPersonaIsNew(false);
                          setPersonaForm({ ...p });
                        }}
                        className={`w-full rounded-lg px-3 py-1.5 text-left text-sm ${personaSel === p.id ? "bg-cyan-50 dark:bg-cyan-950" : "hover:bg-zinc-50 dark:hover:bg-zinc-800"}`}
                      >
                        <span className="font-medium">{p.name}</span>{" "}
                        <span className="font-mono text-xs text-zinc-500 dark:text-zinc-400">({p.id})</span>
                        {cfg.personas.default === p.id && <span className="ml-2 text-xs text-zinc-500 dark:text-zinc-400">default</span>}
                      </button>
                    </li>
                  ))}
                </ul>
                <div className="mt-4 space-y-3">
                  <label className="block text-xs font-medium text-zinc-500 uppercase dark:text-zinc-400">
                    Name
                    <input
                      value={personaForm.name}
                      onChange={(e) => {
                        const name = e.target.value;
                        setPersonaForm((f) => ({ ...f, name, id: personaIsNew ? slugify(name) : f.id }));
                      }}
                      className="min-input mt-1 w-full px-3 py-2 text-sm normal-case"
                    />
                  </label>
                  <label className="block text-xs font-medium text-zinc-500 uppercase dark:text-zinc-400">
                    Persona id
                    <input
                      value={personaForm.id}
                      disabled={!personaIsNew}
                      onChange={(e) => setPersonaForm((f) => ({ ...f, id: e.target.value }))}
                      className="mt-1 w-full rounded-lg border border-zinc-300 bg-white px-3 py-2 font-mono text-sm normal-case disabled:opacity-60 dark:border-zinc-700 dark:bg-zinc-900"
                    />
                  </label>
                  <details>
                    <summary className="cursor-pointer text-sm font-medium">Instructions this persona gives the model (system prompt)</summary>
                    <textarea
                      value={personaForm.system_prompt}
                      onChange={(e) => setPersonaForm((f) => ({ ...f, system_prompt: e.target.value }))}
                      rows={4}
                      className="min-input mt-2 w-full px-3 py-2 text-sm"
                    />
                  </details>
                  <button onClick={() => void savePersonaForm()} className="rounded-lg bg-cyan-400 px-3 py-1.5 text-sm font-semibold text-slate-950">
                    Save persona
                  </button>
                </div>
              </div>
              {footer(section)}
            </section>
          ) : section === "Retrieval" ? (
            <section className="min-card p-5">
              <h3 className="text-sm font-semibold">Documents &amp; retrieval</h3>
              <p className="mt-1 text-xs text-zinc-600 dark:text-zinc-400">
                Plain labels first; exact terms and keys are kept in each row’s “Explain this”. The
                reranker model needs a reload; chunk knobs below are not yet effective (see badges).
              </p>
              <details className="mt-3">
                <summary className="cursor-pointer text-sm font-medium">Advanced retrieval</summary>
                <div className="mt-3 space-y-3">{sectionBindings.map(renderBinding)}</div>
              </details>
              {footer(section)}
            </section>
          ) : section === "Appearance" ? (
            <section className="min-card p-5">
              <h3 className="text-sm font-semibold">Appearance</h3>
              <div className="mt-3 space-y-3">{sectionBindings.map(renderBinding)}</div>
              <div className="mt-6 border-t border-zinc-100 pt-4 dark:border-zinc-800">
                <h4 className="text-sm font-semibold">Theme packs</h4>
                {packWarnings.map((w) => (
                  <p key={w} className="mt-2 text-xs text-amber-700 dark:text-amber-400">{w}</p>
                ))}
                {packs.length === 0 && <p className="mt-2 text-sm text-zinc-500 dark:text-zinc-400">No theme packs found.</p>}
                <ul className="mt-3 space-y-2">
                  {packs.map((p) => (
                    <li key={p.id} className="flex flex-wrap items-center gap-2 rounded-lg border border-zinc-200 p-2 dark:border-zinc-800">
                      <span className="text-sm font-medium">{p.name}</span>
                      <span className="font-mono text-xs text-zinc-500 dark:text-zinc-400">{p.id}</span>
                      {cfg.ui.theme === p.id && <span className="text-xs text-zinc-500 dark:text-zinc-400">in use</span>}
                      <button onClick={() => setPendingPackId(p.id)} className="ml-auto rounded border border-zinc-300 px-2 py-1 text-xs dark:border-zinc-700">Preview</button>
                    </li>
                  ))}
                </ul>
                {pendingPack ? (
                  <div className="mt-4 rounded-xl border border-zinc-200 p-3 dark:border-zinc-800">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-sm font-semibold">Preview: {pendingPack.name}</span>
                      {pendingPack.id === cfg.ui.theme ? (
                        <span className="text-xs text-zinc-500 dark:text-zinc-400">in use</span>
                      ) : (
                        <button onClick={() => void onSet("ui.theme", pendingPack.id)} className="rounded-lg bg-cyan-400 px-3 py-1.5 text-sm font-semibold text-slate-950">Use this pack</button>
                      )}
                      <button onClick={() => setPendingPackId(null)} className="rounded border border-zinc-300 px-2 py-1 text-xs dark:border-zinc-700">Cancel preview</button>
                    </div>
                    <p className="mt-1 text-xs text-zinc-500 dark:text-zinc-400">Preview only — “Use this pack” applies it by setting ui.theme.</p>
                    <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-3">
                      {Object.entries(pendingPack.tokens).map(([name, value]) => (
                        <div key={name} className="flex items-center gap-2 rounded-lg border border-zinc-200 p-2 dark:border-zinc-800">
                          <span className="h-6 w-6 shrink-0 rounded border border-zinc-300" style={{ background: value }} />
                          <span className="min-w-0">
                            <span className="block truncate font-mono text-[11px]">{name}</span>
                            <span className="block truncate font-mono text-[11px] text-zinc-500 dark:text-zinc-400">{value}</span>
                          </span>
                        </div>
                      ))}
                    </div>
                    <details className="mt-3">
                      <summary className="cursor-pointer text-xs font-medium">Pack CSS</summary>
                      <pre className="mt-1 overflow-x-auto rounded bg-zinc-50 p-2 text-xs dark:bg-zinc-800/60">{pendingPack.css ?? "(none)"}</pre>
                    </details>
                  </div>
                ) : null}
              </div>
              {footer(section)}
            </section>
          ) : section === "Keybindings" ? (
            <section className="min-card p-5">
              <h3 className="text-sm font-semibold">Keybindings</h3>
              <p className="mt-1 text-xs text-zinc-600 dark:text-zinc-400">
                Click Capture, then press a combination — or type the exact chord (e.g. Ctrl+N).
                Conflicts block saving and name both actions.
              </p>
              <div className="mt-3 space-y-2">
                {KEYBINDING_ACTIONS.map((a) => (
                  <KeybindingRow
                    key={`${a.id}:${cfg.ui.keybindings[a.id] ?? a.def}`}
                    action={a}
                    current={cfg.ui.keybindings[a.id] ?? a.def}
                    allEffective={Object.fromEntries(
                      KEYBINDING_ACTIONS.map((x) => [x.id, cfg.ui.keybindings[x.id] ?? x.def]),
                    )}
                    onSet={onSet}
                  />
                ))}
              </div>
              <div className="mt-4 flex flex-wrap gap-2 border-t border-zinc-100 pt-3 dark:border-zinc-800">
                <button onClick={() => void onResetSection("ui.keybindings")} className="rounded-lg border border-zinc-300 px-3 py-1.5 text-xs dark:border-zinc-700">
                  Reset all keybindings
                </button>
              </div>
            </section>
          ) : section === "Dev mode" ? (
            <section className="min-card p-5">
              <h3 className="text-sm font-semibold">Developer tools</h3>
              <div className="mt-3 space-y-3">{sectionBindings.map(renderBinding)}</div>
              <div className="mt-6 border-t border-zinc-100 pt-4 dark:border-zinc-800">
                <h4 className="text-sm font-semibold">Debug bundle</h4>
                <p className="mt-1 text-sm text-zinc-600 dark:text-zinc-300">
                  Includes: effective config (token redacted), model list, theme/persona selection.
                  Does not include: server.auth_token value, documents, chat text.
                </p>
                <p className="mt-1 text-xs text-zinc-500 dark:text-zinc-400">
                  The server.auth_token value is always redacted and the bundle is never sent anywhere —
                  it is copied only when you press the button.
                </p>
                <button onClick={() => void copyDebugBundle()} className="mt-3 rounded-lg bg-cyan-400 px-3 py-1.5 text-sm font-semibold text-slate-950">
                  {copiedDebug ? "Copied" : "Copy debug bundle"}
                </button>
              </div>
              <div className="mt-4 border-t border-zinc-100 pt-3 dark:border-zinc-800">
                <button onClick={() => void onSet("ui.dev_mode", "false")} className="rounded-lg border border-zinc-300 px-3 py-1.5 text-xs dark:border-zinc-700">
                  Reset dev mode off
                </button>
              </div>
            </section>
          ) : section === "Settings file" ? (
            <div className="space-y-4">
              <section className="min-card p-5">
                <h3 className="text-sm font-semibold">Settings file</h3>
                <p className="mt-2 text-sm text-zinc-600 dark:text-zinc-300">
                  {config!.portable
                    ? <>Portable mode: On — using the settings file next to the app: <span className="font-mono text-xs">{config!.path}</span></>
                    : <>Portable mode: Off — using your usual settings folder: <span className="font-mono text-xs">{config!.path}</span></>}
                </p>
                <p className="mt-1 text-xs text-zinc-500 dark:text-zinc-400">
                  Put <span className="font-mono">config.toml</span> in the same folder as the app. The
                  app reads that file instead of your usual settings folder, and looks for models
                  beside it. Settings file loaded from: <span className="font-mono">{config!.path}</span>{" "}
                  <button onClick={() => void navigator.clipboard?.writeText(config!.path)} className="underline">Copy path</button>
                </p>
                <div className="mt-3">{sectionBindings.map(renderBinding)}</div>
                <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-zinc-100 pt-3 dark:border-zinc-800">
                  <button onClick={() => void exportSettings()} className="rounded-lg border border-zinc-300 px-3 py-1.5 text-sm dark:border-zinc-700">Export settings (.toml)</button>
                  <button onClick={() => importFileRef.current?.click()} className="rounded-lg border border-zinc-300 px-3 py-1.5 text-sm dark:border-zinc-700">Import settings…</button>
                  <label className="flex items-center gap-1.5 text-sm">
                    <input type="checkbox" checked={mergeImport} onChange={(e) => setMergeImport(e.target.checked)} /> Merge with current settings
                  </label>
                  <input
                    ref={importFileRef}
                    type="file"
                    accept=".toml,.txt"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) void importSettingsFile(f);
                      e.target.value = "";
                    }}
                  />
                </div>
                <div className="mt-4 border-t border-zinc-100 pt-3 dark:border-zinc-800">
                  {confirmResetAll ? (
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-sm">Reset all settings to defaults? This replaces your settings file (a backup is kept).</span>
                      <button
                        onClick={() => {
                          setConfirmResetAll(false);
                          void onResetConfig(null).then(onConfigChange).catch((e) => setError(String(e)));
                        }}
                        className="rounded-lg bg-red-600 px-3 py-1.5 text-sm font-medium text-white"
                      >
                        Confirm reset all
                      </button>
                      <button onClick={() => setConfirmResetAll(false)} className="rounded-lg border border-zinc-300 px-3 py-1.5 text-sm dark:border-zinc-700">Cancel</button>
                    </div>
                  ) : (
                    <button onClick={() => setConfirmResetAll(true)} className="rounded-lg border border-red-300 px-3 py-1.5 text-sm text-red-700 dark:border-red-800 dark:text-red-300">
                      Reset all settings
                    </button>
                  )}
                  <button onClick={onRunFirstRun} className="ml-2 rounded-lg border border-zinc-300 px-3 py-1.5 text-sm dark:border-zinc-700">
                    Run the welcome tutorial again
                  </button>
                </div>
              </section>

              <section className="min-card p-5">
                <h3 className="text-sm font-semibold">Shareable setup (recipe)</h3>
                <p className="mt-1 text-xs text-zinc-600 dark:text-zinc-400">
                  A recipe is a subset bundle (persona + theme + retrieval preset + model preferences),
                  not a settings backup. Preview before applying.
                </p>
                {recipeError && <p className="mt-2 text-sm text-red-700 dark:text-red-300">{recipeError}</p>}
                {recipes?.warnings.map((w) => (
                  <p key={w} className="mt-1 text-xs text-amber-700 dark:text-amber-400">{w}</p>
                ))}
                <ul className="mt-3 space-y-2">
                  {(recipes?.recipes ?? []).map((r, i) => {
                    const name = typeof r.name === "string" ? r.name : `recipe-${i + 1}`;
                    return (
                      <li key={name} className="rounded-lg border border-zinc-200 p-3 dark:border-zinc-800">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="text-sm font-medium">{name}</span>
                          <button
                            onClick={() => {
                              void backend
                                .applyRecipe(JSON.stringify(r))
                                .then(onConfigChange)
                                .catch((e) => setError(String(e instanceof Error ? e.message : e)));
                            }}
                            className="ml-auto rounded-lg bg-cyan-400 px-3 py-1.5 text-sm font-semibold text-slate-950"
                          >
                            Apply recipe
                          </button>
                        </div>
                        <details className="mt-2">
                          <summary className="cursor-pointer text-xs font-medium">Preview recipe values</summary>
                          <pre className="mt-1 max-h-48 overflow-auto rounded bg-zinc-50 p-2 text-xs dark:bg-zinc-800/60">{JSON.stringify(r, null, 2)}</pre>
                        </details>
                      </li>
                    );
                  })}
                  {recipes && recipes.recipes.length === 0 && <li className="text-sm text-zinc-500 dark:text-zinc-400">No recipes found.</li>}
                </ul>
                <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-zinc-100 pt-3 dark:border-zinc-800">
                  <label className="text-sm">
                    Recipe name{" "}
                    <input value={recipeName} onChange={(e) => setRecipeName(e.target.value)} className="rounded-lg border border-zinc-300 bg-white px-2 py-1.5 text-sm dark:border-zinc-700 dark:bg-zinc-900" />
                  </label>
                  <span className="font-mono text-xs text-zinc-500 dark:text-zinc-400">Suggested filename: {slugify(recipeName)}.json</span>
                  <button
                    onClick={() => {
                      void backend
                        .exportRecipe(recipeName.trim() || "my-recipe")
                        .then((text) => download(`${slugify(recipeName.trim() || "my-recipe")}.json`, text, "application/json"))
                        .catch((e) => setError(String(e instanceof Error ? e.message : e)));
                    }}
                    className="rounded-lg border border-zinc-300 px-3 py-1.5 text-sm dark:border-zinc-700"
                  >
                    Export current setup as recipe
                  </button>
                </div>
              </section>

              <section className="min-card p-5">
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
          ) : (
            <section className="min-card p-5">
              <h3 className="text-sm font-semibold">{section}</h3>
              <div className="mt-3 space-y-3">{sectionBindings.map(renderBinding)}</div>
              {footer(section)}
            </section>
          )}
        </div>
      </div>
    </div>
  );
}

function BindingHead({ b, cfg }: { b: Binding; cfg: ConfigDto["config"] }) {
  const tierBadge =
    b.tier === "stored" ? (
      <span className="rounded-full bg-amber-100 px-2 py-0.5 text-[11px] font-medium text-amber-800 dark:bg-amber-950 dark:text-amber-300">Saved</span>
    ) : b.tier === "not-effective" ? (
      <span className="rounded-full bg-zinc-200 px-2 py-0.5 text-[11px] font-medium text-zinc-700 dark:bg-zinc-800 dark:text-zinc-300">Not yet</span>
    ) : b.tier === "headless" ? (
      <span className="rounded-full bg-zinc-200 px-2 py-0.5 text-[11px] font-medium text-zinc-700 dark:bg-zinc-800 dark:text-zinc-300">Read-only</span>
    ) : null;
  return (
    <div>
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-sm font-medium">{b.label}</span>
        {tierBadge}
        <span className="rounded-full bg-zinc-100 px-2 py-0.5 text-[11px] text-zinc-600 dark:bg-zinc-800 dark:text-zinc-300">{RELOAD_LABEL[b.reload]}</span>
      </div>
      <div className="font-mono text-[11px] text-zinc-500 dark:text-zinc-400">{b.key}</div>
      <details>
        <summary className="mt-0.5 cursor-pointer text-xs text-zinc-500" title={b.help}>
          Explain this
        </summary>
        <p className="mt-0.5 text-xs text-zinc-600 dark:text-zinc-300">
          {b.help}
          {b.tier !== "effective" && b.reason ? <> {b.reason}</> : null}
          {b.tier === "effective" && b.reason ? <> {b.reason}</> : null}
        </p>
        <p className="text-xs text-zinc-500 dark:text-zinc-400">Default: {fmtVal(getDotted(DEFAULT_CONFIG, b.key))}</p>
      </details>
      {b.tier !== "effective" && b.reason && (
        <p className="mt-0.5 text-xs text-amber-700 dark:text-amber-400">{b.reason}</p>
      )}
      <span className="sr-only">{cfg ? "" : ""}</span>
    </div>
  );
}

function BindingRow({
  b,
  cfg,
  options,
  onSet,
}: {
  b: Binding;
  cfg: ConfigDto["config"];
  options?: { value: string; label: string; disabled?: boolean }[];
  onSet: (key: string, value: string) => Promise<void>;
}) {
  const value = getDotted(cfg, b.key);
  const def = getDotted(DEFAULT_CONFIG, b.key);
  const changed = JSON.stringify(value) !== JSON.stringify(def);
  const disabled = b.key === "privacy.telemetry";
  const valueStr = value === undefined ? "" : String(value);

  const commit = (v: string) => {
    void onSet(b.key, v).catch(() => {
      /* banner shown by SettingsView; value reverts via config round-trip */
    });
  };

  const inputCls =
    "min-input px-2.5 py-1.5 text-sm";

  let control: React.ReactNode;
  if (b.kind === "toggle") {
    control = (
      <input
        type="checkbox"
        role="switch"
        aria-checked={Boolean(value)}
        checked={Boolean(value)}
        disabled={disabled}
        onChange={(e) => commit(String(e.target.checked))}
        className="h-4 w-4"
      />
    );
  } else if (b.kind === "select") {
    control = (
      <select value={valueStr} disabled={disabled} onChange={(e) => commit(e.target.value)} className={inputCls}>
        {(options ?? b.options ?? []).map((o) => (
          <option key={o.value} value={o.value} disabled={Boolean((o as { disabled?: boolean }).disabled)}>{o.label}</option>
        ))}
        {valueStr && !(options ?? b.options ?? []).some((o) => o.value === valueStr) && (
          <option value={valueStr}>{valueStr}</option>
        )}
      </select>
    );
  } else if (b.kind === "slider") {
    control = (
      <span className="flex items-center gap-2">
        <input
          type="range"
          min={b.min}
          max={b.max}
          step={b.step}
          value={Number(value ?? def ?? 0)}
          disabled={disabled}
          onChange={(e) => commit(e.target.value)}
          aria-label={b.label}
        />
        <span className="w-14 font-mono text-sm">{valueStr}</span>
      </span>
    );
  } else if (b.kind === "number") {
    control = (
      <input
        key={valueStr}
        type="number"
        defaultValue={valueStr}
        min={b.min}
        max={b.max}
        step={b.step}
        disabled={disabled}
        onBlur={(e) => {
          if (e.target.value !== valueStr) commit(e.target.value);
        }}
        onKeyDown={(e) => {
          if (e.key === "Enter") (e.target as HTMLInputElement).blur();
        }}
        className={`${inputCls} w-36 font-mono`}
      />
    );
  } else if (b.kind === "multiline") {
    control = (
      <textarea
        key={valueStr}
        defaultValue={valueStr}
        rows={6}
        disabled={disabled}
        onBlur={(e) => {
          if (e.target.value !== valueStr) commit(e.target.value);
        }}
        className={`${inputCls} min-h-36 w-full flex-1 resize-y`}
      />
    );
  } else {
    control = (
      <input
        key={valueStr}
        type={b.kind === "password" ? "password" : "text"}
        placeholder={b.key === "server.auth_token" ? "Not set — leave empty for no auth" : undefined}
        defaultValue={valueStr}
        disabled={disabled}
        autoComplete="off"
        onBlur={(e) => {
          if (e.target.value !== valueStr) commit(e.target.value);
        }}
        onKeyDown={(e) => {
          if (e.key === "Enter") (e.target as HTMLInputElement).blur();
        }}
        className={`${inputCls} w-full max-w-xs font-mono`}
      />
    );
  }

  return (
    <div className="settings-row flex flex-wrap items-start gap-3 rounded-lg border border-zinc-200 p-3 dark:border-zinc-800">
      <div className={b.kind === "multiline" ? "min-w-48 basis-full" : "min-w-48 flex-1"}>
        <BindingHead b={b} cfg={cfg} />
      </div>
      <div className={b.kind === "multiline" ? "flex w-full items-start gap-2" : "flex items-center gap-2"}>
        {control}
        {b.kind === "slider" && <span className="sr-only">value</span>}
        {changed && !disabled && (
          <button
            onClick={() => commit(String(def ?? ""))}
            title={`Reset ${b.key} to default ${fmtVal(def)}`}
            className="rounded border border-zinc-300 px-2 py-1 text-xs dark:border-zinc-700"
          >
            Reset
          </button>
        )}
      </div>
      {(b.min !== undefined || b.max !== undefined) && (
        <div className="w-full text-[11px] text-zinc-500 dark:text-zinc-400">
          Range: {b.min ?? "—"}…{b.max ?? "—"} · Default: {fmtVal(def)}
        </div>
      )}
    </div>
  );
}

function KeybindingRow({
  action,
  current,
  allEffective,
  onSet,
}: {
  action: { id: string; label: string; def: string };
  current: string;
  allEffective: Record<string, string>;
  onSet: (key: string, value: string) => Promise<void>;
}) {
  const [draft, setDraft] = useState(current);
  const [capturing, setCapturing] = useState(false);
  const [conflict, setConflict] = useState<string | null>(null);
  const draftChord = parseChord(draft);
  const dirty = !capturing && draftChord !== "" && draftChord !== parseChord(current);

  useEffect(() => {
    if (!capturing) return;
    function onKey(e: KeyboardEvent) {
      e.preventDefault();
      e.stopPropagation();
      if (e.key === "Escape") {
        // For chat.stop, Esc is a legitimate chord to bind; for other
        // actions Escape still cancels the capture (the Capture/Cancel
        // button also cancels).
        if (action.id === "chat.stop") {
          setDraft("Esc");
          setConflict(null);
        }
        setCapturing(false);
        return;
      }
      const chord = chordFromEvent(e);
      if (chord) {
        setDraft(chord);
        setConflict(null);
        setCapturing(false);
      }
    }
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [capturing]);

  function save() {
    const chord = parseChord(draft);
    if (!chord || chord === parseChord(current)) {
      if (chord) void onSet(`ui.keybindings.${action.id}`, chord).catch(() => {});
      return;
    }
    for (const other of KEYBINDING_ACTIONS) {
      if (other.id === action.id) continue;
      if (parseChord(allEffective[other.id] ?? other.def) === chord) {
        setConflict(
          `${chord} is already used by ${other.label} (${other.id}). Pick a different combination.`,
        );
        return;
      }
    }
    setConflict(null);
    void onSet(`ui.keybindings.${action.id}`, chord).catch(() => {});
  }

  return (
    <div className="rounded-lg border border-zinc-200 p-3 dark:border-zinc-800">
      <div className="flex flex-wrap items-center gap-2">
        <div className="min-w-44 flex-1">
          <div className="text-sm font-medium">{action.label}</div>
          <div className="font-mono text-[11px] text-zinc-500 dark:text-zinc-400">ui.keybindings.{action.id}</div>
        </div>
        <input
          value={capturing ? "Press a key combination…" : draft}
          readOnly={capturing}
          onChange={(e) => {
            setDraft(e.target.value);
            setConflict(null);
          }}
          aria-label={`Chord for ${action.label}`}
          className="w-40 rounded-lg border border-zinc-300 bg-white px-2 py-1.5 font-mono text-sm dark:border-zinc-700 dark:bg-zinc-900"
        />
        <button
          onClick={() => setCapturing((c) => !c)}
          className={`rounded border px-2 py-1 text-xs ${capturing ? "bg-cyan-400 text-slate-950 font-semibold shadow-lg shadow-cyan-500/20" : "border-zinc-300 dark:border-zinc-700"}`}
        >
          {capturing ? "Cancel" : "Capture"}
        </button>
        <button
          onClick={save}
          disabled={!dirty}
          className={
            dirty
              ? "rounded bg-cyan-400 px-2 py-1 text-xs font-medium text-white"
              : "rounded border border-zinc-300 px-2 py-1 text-xs text-zinc-500 disabled:opacity-60 dark:border-zinc-700 dark:text-zinc-400"
          }
        >
          Save
        </button>
        <button
          onClick={() => {
            setConflict(null);
            void onSet(`ui.keybindings.${action.id}`, action.def).catch(() => {});
          }}
          className="rounded border border-zinc-300 px-2 py-1 text-xs dark:border-zinc-700"
        >
          Reset
        </button>
        <span className="text-[11px] text-zinc-500 dark:text-zinc-400">default {action.def}</span>
      </div>
      {conflict && (
        <p role="alert" className="mt-2 text-xs text-red-700 dark:text-red-300">
          {conflict}{" "}
          <button
            className="underline"
            onClick={() => document.getElementById(`kb-${action.id}`)?.scrollIntoView()}
          >
            Jump to the other action
          </button>
        </p>
      )}
      <span id={`kb-${action.id}`} className="sr-only">{action.id}</span>
    </div>
  );
}
