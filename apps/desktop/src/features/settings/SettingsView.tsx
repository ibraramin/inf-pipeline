import { useEffect, useRef, useState } from "react";
import { Loader2 } from "lucide-react";
import { backend } from "../../bridge";
import { saveTextExport } from "../../exportFile";
import {
  DEFAULT_CONFIG,
  KEYBINDING_ACTIONS,
  SETTINGS_BINDINGS,
  chordFromEvent,
  getDotted,
  parseChord,
  type Binding,
} from "../../settingsBindings";
import { isChatCapableModel as isChatCapable } from "../../types";
import type { ConfigDto, ModelDto, PersonaDto, RecipeListDto, ThemePackDto } from "../../types";
import { ModelManager } from "../models/ModelManager";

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

function slugify(name: string): string {
  const s = name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "");
  return s || "persona";
}

function fmtVal(v: unknown): string {
  if (v === undefined) return "—";
  if (typeof v === "object") return JSON.stringify(v);
  return String(v);
}

type Option = { value: string; label: string; disabled?: boolean };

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
  const [personaFormError, setPersonaFormError] = useState<string | null>(null);
  const personaNameRef = useRef<HTMLInputElement>(null);
  const personaInstructionsRef = useRef<HTMLTextAreaElement>(null);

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
    backend.listThemePacks().then((dto) => {
      setPacks(dto.packs);
      setPackWarnings(dto.warnings);
    }).catch(() => {});
    backend.listRecipes().then(setRecipes).catch((e) => setRecipeError(String(e)));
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
    const name = personaForm.name.trim();
    const id = personaForm.id.trim() || slugify(name);
    if (!name || !personaForm.system_prompt.trim()) {
      setPersonaFormError("Name and instructions are required.");
      if (!name) personaNameRef.current?.focus();
      else personaInstructionsRef.current?.focus();
      return;
    }
    setPersonaFormError(null);
    try {
      await backend.savePersona({ ...personaForm, name, id });
      await refreshPersonas();
      setPersonaIsNew(false);
      setPersonaSel(id);
      onPersonasChanged?.();
    } catch (e) {
      setError(String(e instanceof Error ? e.message : e));
    }
  }

  async function download(filename: string, text: string) {
    const result = await saveTextExport(filename, text);
    if (result.status === "copied") setError("Export copied to clipboard (file save unavailable)");
    return result;
  }

  async function exportSettings() {
    setError(null);
    try {
      await download("minerva-config.toml", await backend.exportConfig());
    } catch (e) {
      setError(String(e instanceof Error ? e.message : e));
    }
  }

  async function importSettingsFile(file: File) {
    setError(null);
    try {
      const dto = await backend.importConfig(await file.text(), mergeImport);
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
    const bundle = { config: redacted, models: models ?? [], exportedAt: new Date().toISOString() };
    try {
      await navigator.clipboard.writeText(JSON.stringify(bundle, null, 2));
      setCopiedDebug(true);
      window.setTimeout(() => setCopiedDebug(false), 2000);
    } catch (e) {
      setError(`Could not copy debug bundle: ${String(e)}`);
    }
  }

  const dynamicOptions = (b: Binding): Option[] | undefined => {
    if (b.key === "models.default" && models) {
      const opts: Option[] = models.filter(isChatCapable).map((m) => ({
        value: m.id,
        label: m.imported ? `${m.id} · your GGUF` : m.id,
      }));
      const cur = String(getDotted(cfg, b.key) ?? "");
      if (cur && !opts.some((o) => o.value === cur)) {
        const curModel = models.find((m) => m.id === cur);
        const chatCapable = curModel ? isChatCapable(curModel) : false;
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
      const opts: Option[] = [...(b.options ?? [])];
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
        <div key={b.key} className="settings-row" style={{ background: "var(--sunken)", borderRadius: 12, padding: 16 }}>
          <BindingHead b={b} cfg={cfg} />
          <p className="mt-1 text-sm" style={{ color: "var(--muted-strong)" }}>
            Shortcuts are managed in the Keybindings section.
          </p>
        </div>
      );
    }
    if (b.key === "models.overrides") {
      return (
        <div key={b.key} className="settings-row" style={{ background: "var(--sunken)", borderRadius: 12, padding: 16 }}>
          <BindingHead b={b} cfg={cfg} />
          <p className="mt-1 text-xs" style={{ background: "var(--surface)", color: "var(--muted-strong)", borderRadius: 6, padding: "4px 8px" }}>
            Per-model overrides are stored in the settings file (models.overrides) in config.toml.
            Stored in the settings file; not applied yet.
          </p>
        </div>
      );
    }
    if (b.key === "schema_version") {
      return (
        <div key={b.key} className="settings-row flex flex-wrap items-center gap-2" style={{ background: "var(--sunken)", borderRadius: 12, padding: 16 }}>
          <BindingHead b={b} cfg={cfg} />
          <span className="num ml-auto" style={{ fontSize: 14 }}>{fmtVal(getDotted(cfg, b.key))}</span>
        </div>
      );
    }
    return <BindingRow key={b.key} b={b} cfg={cfg} options={dynamicOptions(b)} onSet={onSet} />;
  }

  function footer(sectionId: Section) {
    const resets = SECTION_RESETS[sectionId] ?? [];
    if (resets.length === 0) return null;
    return (
      <div className="mt-4 flex flex-wrap gap-2 pt-3" style={{ borderTop: "1px solid var(--line)" }}>
        {resets.map((r) => (
          <button type="button" key={r.backend} onClick={() => void onResetSection(r.backend)} className="btn btn-soft px-3 text-xs">
            {r.label}
          </button>
        ))}
      </div>
    );
  }

  const pendingPack = packs.find((p) => p.id === pendingPackId) ?? null;
  const inputCls = "control-input";
  const cardStyle: React.CSSProperties = { background: "var(--surface)", borderRadius: 12, padding: 16, display: "grid", gap: 12 };
  const headStyle: React.CSSProperties = { fontSize: 14, fontWeight: 600 };
  const rowsStyle: React.CSSProperties = { display: "grid", gap: 12 };

  return (
    <div className="min-h-0 w-full flex-1 overflow-y-auto max-[700px]:flex-none max-[700px]:overflow-visible" style={{ padding: 24, display: "grid", gap: 24, alignContent: "start" }}>
      <div>
        <h2 className="font-mono" style={{ fontSize: 20, fontWeight: 600 }}>Settings</h2>
        <p className="mt-1 text-sm" style={{ color: "var(--muted)" }}>
          Stored in config.toml on this machine. Backend:{" "}
          {backend.kind === "tauri" ? "desktop core (engine in-process)" : "browser preview (mock bridge — for UI review and screenshots only)"}.{" "}
          “Saved” / “Not yet” badges mean the value is stored but not yet effective — see each row.
        </p>
      </div>

      {error && (
        <div role="alert" className="alert alert-error" style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 12 }}>
          <span>{error}</span>
          <button type="button" onClick={() => setError(null)} className="btn btn-ghost shrink-0 text-sm">Dismiss</button>
        </div>
      )}
      {config?.diagnostics && diagDismissedGen !== config.generation && (
        <div role="alert" className="alert" style={{ background: "var(--warn-subtle)", display: "flex", alignItems: "center", justifyContent: "space-between", gap: 12 }}>
          <span>Settings file diagnostic: {config.diagnostics}</span>
          <button type="button" onClick={() => setDiagDismissedGen(config.generation)} className="btn btn-ghost shrink-0 text-sm">Dismiss</button>
        </div>
      )}

      <div className="flex flex-col gap-6 md:flex-row">
        <div className="shrink-0 self-start md:sticky md:top-4 md:w-52" style={{ display: "grid", gap: 12 }}>
          <label className="block text-sm font-semibold" style={{ color: "var(--muted-strong)" }}>
            Search settings
            <input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Label or key, e.g. rag.rrf_k"
              className="control-input mt-1 w-full"
            />
          </label>
          <nav className="shell-nav" aria-label="Settings sections">
            <ul>
              {SECTIONS.map((s) => {
                const active = !searching && section === s;
                return (
                  <li key={s}>
                    <a
                      href={`#settings-${s.toLowerCase().replace(/[^a-z0-9]+/g, "-")}`}
                      onClick={(e) => {
                        e.preventDefault();
                        setSection(s);
                      }}
                      aria-current={active ? "page" : undefined}
                    >
                      {s}
                    </a>
                  </li>
                );
              })}
            </ul>
          </nav>
        </div>

        <div className="min-w-0 flex-1">
          {!cfg ? (
            <p className="flex items-center gap-2 text-sm" style={{ color: "var(--muted)" }}>
              <Loader2 size={15} className="animate-spin" /> Loading settings…
            </p>
          ) : searching ? (
            <section style={cardStyle}>
              <h3 style={headStyle}>Search results</h3>
              <div style={rowsStyle}>
                {searchBindings.length === 0 && <p className="text-sm" style={{ color: "var(--muted)" }}>No settings match “{search}”.</p>}
                {searchBindings.map(renderBinding)}
              </div>
            </section>
          ) : section === "Engine & models" ? (
            <section style={cardStyle}>
              <h3 style={headStyle}>Model &amp; engine</h3>
              <div style={rowsStyle}>{sectionBindings.map(renderBinding)}</div>
              {footer(section)}
              <ModelManager
                models={models}
                modelsError={modelsError}
                verifying={verifying}
                importing={importingModel}
                currentDefault={cfg.models.default}
                onVerify={() => void verify()}
                onImport={() => void importModel()}
                onUseDefault={(id) => void onSet("models.default", id)}
                onModelsRepaired={() => void verify()}
              />
            </section>
          ) : section === "Personas" ? (
            <section style={cardStyle}>
              <h3 style={headStyle}>Personas</h3>
              <div style={rowsStyle}>{sectionBindings.map(renderBinding)}</div>
              <div className="mt-6 pt-4" style={{ borderTop: "1px solid var(--line)", display: "grid", gap: 12 }}>
                <div className="flex items-center justify-between">
                  <h4 style={headStyle}>Manage personas</h4>
                  <button
                    type="button"
                    onClick={() => {
                      setPersonaIsNew(true);
                      setPersonaSel(null);
                      setPersonaFormError(null);
                      setPersonaForm({ id: "", name: "", system_prompt: "" });
                    }}
                    className="btn btn-soft text-sm"
                  >
                    New persona
                  </button>
                </div>
                {personaWarnings.map((w) => (
                  <p key={w} className="text-xs" style={{ background: "var(--warn-subtle)", color: "var(--ink)", borderRadius: 6, padding: "4px 8px" }}>{w}</p>
                ))}
                <ul style={{ display: "grid", gap: 4 }}>
                  {personas.map((p) => (
                    <li key={p.id}>
                      <button
                        type="button"
                        onClick={() => {
                          setPersonaSel(p.id);
                          setPersonaIsNew(false);
                          setPersonaFormError(null);
                          setPersonaForm({ ...p });
                        }}
                        className="w-full text-left text-sm"
                        style={{ background: personaSel === p.id ? "var(--soft)" : "var(--sunken)", borderRadius: 10, padding: "8px 12px", minHeight: 36, fontWeight: 600 }}
                      >
                        <span className="font-semibold">{p.name}</span>{" "}
                        <span className="font-mono text-xs" style={{ color: "var(--muted)" }}>({p.id})</span>
                        {cfg.personas.default === p.id && <span className="ml-2 text-xs" style={{ color: "var(--muted)" }}>default</span>}
                      </button>
                    </li>
                  ))}
                </ul>
                <div style={{ display: "grid", gap: 12 }}>
                  <label className="block text-sm font-semibold" style={{ color: "var(--muted-strong)" }}>
                    Name
                    <input
                      ref={personaNameRef}
                      value={personaForm.name}
                      onChange={(e) => {
                        const name = e.target.value;
                        setPersonaFormError(null);
                        setPersonaForm((f) => ({ ...f, name, id: personaIsNew ? slugify(name) : f.id }));
                      }}
                      className="control-input mt-1 w-full"
                    />
                  </label>
                  <label className="block text-sm font-semibold" style={{ color: "var(--muted-strong)" }}>
                    Persona id
                    <input
                      value={personaForm.id}
                      disabled={!personaIsNew}
                      onChange={(e) => setPersonaForm((f) => ({ ...f, id: e.target.value }))}
                      className="control-input mt-1 w-full font-mono"
                    />
                  </label>
                  <label className="block text-sm font-semibold" style={{ color: "var(--muted-strong)" }}>
                    Instructions this persona gives the model (system prompt)
                    <textarea
                      ref={personaInstructionsRef}
                      value={personaForm.system_prompt}
                      onChange={(e) => {
                        setPersonaFormError(null);
                        setPersonaForm((f) => ({ ...f, system_prompt: e.target.value }));
                      }}
                      rows={4}
                      className="control-textarea mt-1 w-full"
                    />
                  </label>
                  {personaFormError && (
                    <p role="alert" className="text-sm" style={{ color: "var(--danger-text)" }}>
                      {personaFormError}
                    </p>
                  )}
                  <div>
                    <button type="button" onClick={() => void savePersonaForm()} className="btn btn-primary text-sm">
                      Save persona
                    </button>
                  </div>
                </div>
              </div>
              {footer(section)}
            </section>
          ) : section === "Retrieval" ? (
            <section style={cardStyle}>
              <h3 style={headStyle}>Documents &amp; retrieval</h3>
              <p className="caption">
                Plain labels first; exact terms and keys are kept in each row’s “Explain this”. The
                reranker model needs a reload; chunk knobs below are not yet effective (see badges).
              </p>
              <details>
                <summary className="cursor-pointer text-sm font-semibold">Advanced retrieval</summary>
                <div className="mt-3" style={rowsStyle}>{sectionBindings.map(renderBinding)}</div>
              </details>
              {footer(section)}
            </section>
          ) : section === "Appearance" ? (
            <section style={cardStyle}>
              <h3 style={headStyle}>Appearance</h3>
              <div style={rowsStyle}>{sectionBindings.map(renderBinding)}</div>
              <div className="mt-6 pt-4" style={{ borderTop: "1px solid var(--line)", display: "grid", gap: 12 }}>
                <h4 style={headStyle}>Theme packs</h4>
                {packWarnings.map((w) => (
                  <p key={w} className="text-xs" style={{ background: "var(--warn-subtle)", color: "var(--ink)", borderRadius: 6, padding: "4px 8px" }}>{w}</p>
                ))}
                {packs.length === 0 && <p className="text-sm" style={{ color: "var(--muted)" }}>No theme packs found.</p>}
                <ul style={{ display: "grid", gap: 8 }}>
                  {packs.map((p) => (
                    <li key={p.id} className="flex flex-wrap items-center gap-2" style={{ background: "var(--sunken)", borderRadius: 12, padding: 12 }}>
                      <span className="text-sm font-semibold">{p.name}</span>
                      <span className="font-mono text-xs" style={{ color: "var(--muted)" }}>{p.id}</span>
                      {cfg.ui.theme === p.id && <span className="text-xs" style={{ color: "var(--muted)" }}>in use</span>}
                      <button type="button" onClick={() => setPendingPackId(p.id)} className="btn btn-soft ml-auto text-xs">Preview</button>
                    </li>
                  ))}
                </ul>
                {pendingPack ? (
                  <div style={{ background: "var(--sunken)", borderRadius: 12, padding: 16, display: "grid", gap: 12 }}>
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-sm font-bold">Preview: {pendingPack.name}</span>
                      {pendingPack.id === cfg.ui.theme ? (
                        <span className="text-xs" style={{ color: "var(--muted)" }}>in use</span>
                      ) : (
                        <button type="button" onClick={() => void onSet("ui.theme", pendingPack.id)} className="btn btn-primary text-sm">Use this pack</button>
                      )}
                      <button type="button" onClick={() => setPendingPackId(null)} className="btn btn-soft text-xs">Cancel preview</button>
                    </div>
                    <p className="caption">Preview only — “Use this pack” applies it by setting ui.theme.</p>
                    <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
                      {Object.entries(pendingPack.tokens).map(([name, value]) => (
                        <div key={name} className="flex items-center gap-2" style={{ background: "var(--surface)", borderRadius: 10, padding: 8 }}>
                          <span className="h-6 w-6 shrink-0" style={{ background: value, borderRadius: 6, border: "1px solid var(--line)" }} />
                          <span className="min-w-0">
                            <span className="block truncate font-mono text-[11px]">{name}</span>
                            <span className="block truncate font-mono text-[11px]" style={{ color: "var(--muted)" }}>{value}</span>
                          </span>
                        </div>
                      ))}
                    </div>
                    <details>
                      <summary className="cursor-pointer text-xs font-semibold">Pack CSS</summary>
                      <pre className="mt-1 overflow-x-auto text-xs" style={{ background: "var(--surface)", borderRadius: 10, padding: 8 }}>{pendingPack.css ?? "(none)"}</pre>
                    </details>
                  </div>
                ) : null}
              </div>
              {footer(section)}
            </section>
          ) : section === "Keybindings" ? (
            <section style={cardStyle}>
              <h3 style={headStyle}>Keybindings</h3>
              <p className="caption">
                Click Capture, then press a combination — or type the exact chord (e.g. Ctrl+N).
                Conflicts block saving and name both actions.
              </p>
              <div style={{ display: "grid", gap: 8 }}>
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
              <div className="mt-4 flex flex-wrap gap-2 pt-3" style={{ borderTop: "1px solid var(--line)" }}>
                <button type="button" onClick={() => void onResetSection("ui.keybindings")} className="btn btn-soft text-xs">
                  Reset all keybindings
                </button>
              </div>
            </section>
          ) : section === "Dev mode" ? (
            <section style={cardStyle}>
              <h3 style={headStyle}>Developer tools</h3>
              <div style={rowsStyle}>{sectionBindings.map(renderBinding)}</div>
              {cfg.ui.dev_mode && (
              <div className="mt-6 pt-4" style={{ borderTop: "1px solid var(--line)", display: "grid", gap: 8 }}>
                <h4 style={headStyle}>Debug bundle</h4>
                <p className="text-sm" style={{ color: "var(--muted-strong)" }}>
                  Includes: effective config (token redacted), model list, theme/persona selection.
                  Does not include: server.auth_token value, documents, chat text.
                </p>
                <p className="caption">
                  The server.auth_token value is always redacted and the bundle is never sent anywhere —
                  it is copied only when you press the button.
                </p>
                <div>
                  <button type="button" onClick={() => void copyDebugBundle()} className="btn btn-primary text-sm">
                    {copiedDebug ? "Copied" : "Copy debug bundle"}
                  </button>
                </div>
              </div>
              )}
              <div className="mt-4 pt-3" style={{ borderTop: "1px solid var(--line)" }}>
                <button type="button" onClick={() => void onSet("ui.dev_mode", "false")} className="btn btn-soft text-xs">
                  Reset dev mode off
                </button>
              </div>
            </section>
          ) : section === "Settings file" ? (
            <div style={{ display: "grid", gap: 24 }}>
              <section style={cardStyle}>
                <h3 style={headStyle}>Settings file</h3>
                <p className="text-sm" style={{ color: "var(--muted-strong)" }}>
                  {config!.portable
                    ? <>Portable mode: On — using the settings file next to the app: <span className="font-mono text-xs">{config!.path}</span></>
                    : <>Portable mode: Off — using your usual settings folder: <span className="font-mono text-xs">{config!.path}</span></>}
                </p>
                <p className="caption">
                  Put <span className="font-mono">config.toml</span> in the same folder as the app. The
                  app reads that file instead of your usual settings folder, and looks for models
                  beside it. Settings file loaded from: <span className="font-mono">{config!.path}</span>{" "}
                  <button type="button" onClick={() => void navigator.clipboard?.writeText(config!.path)} className="text-btn" style={{ minHeight: 0 }}>Copy path</button>
                </p>
                <div>{sectionBindings.map(renderBinding)}</div>
                <div className="mt-4 flex flex-wrap items-center gap-2 pt-3" style={{ borderTop: "1px solid var(--line)" }}>
                  <button type="button" onClick={() => void exportSettings()} className="btn btn-soft text-sm">Export settings (.toml)</button>
                  <button type="button" onClick={() => importFileRef.current?.click()} className="btn btn-soft text-sm">Import settings…</button>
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
                <div className="mt-4 pt-3" style={{ borderTop: "1px solid var(--line)" }}>
                  {confirmResetAll ? (
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-sm">Reset all settings to defaults? This replaces your settings file (a backup is kept).</span>
                      <button
                        type="button"
                        onClick={() => {
                          setConfirmResetAll(false);
                          void onResetConfig(null).then(onConfigChange).catch((e) => setError(String(e)));
                        }}
                        className="btn text-sm"
                        style={{ background: "var(--danger-text)", color: "var(--danger-subtle)" }}
                      >
                        Confirm reset all
                      </button>
                      <button type="button" onClick={() => setConfirmResetAll(false)} className="btn btn-soft text-sm">Cancel</button>
                    </div>
                  ) : (
                    <button type="button" onClick={() => setConfirmResetAll(true)} className="btn btn-danger-soft text-sm">
                      Reset all settings
                    </button>
                  )}
                  <button type="button" onClick={onRunFirstRun} className="btn btn-soft ml-2 text-sm">
                    Run the welcome tutorial again
                  </button>
                </div>
              </section>

              <section style={cardStyle}>
                <h3 style={headStyle}>Shareable setup (recipe)</h3>
                <p className="caption">
                  A recipe is a subset bundle (persona + theme + retrieval preset + model preferences),
                  not a settings backup. Preview before applying.
                </p>
                {recipeError && <p role="alert" className="text-sm" style={{ color: "var(--danger-text)" }}>{recipeError}</p>}
                {recipes?.warnings.map((w) => (
                  <p key={w} className="text-xs" style={{ background: "var(--warn-subtle)", color: "var(--ink)", borderRadius: 6, padding: "4px 8px" }}>{w}</p>
                ))}
                <ul style={{ display: "grid", gap: 8 }}>
                  {(recipes?.recipes ?? []).map((r, i) => {
                    const name = typeof r.name === "string" ? r.name : `recipe-${i + 1}`;
                    return (
                      <li key={name} style={{ background: "var(--sunken)", borderRadius: 12, padding: 12 }}>
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="text-sm font-semibold">{name}</span>
                          <button
                            type="button"
                            onClick={() => {
                              void backend
                                .applyRecipe(JSON.stringify(r))
                                .then(onConfigChange)
                                .catch((e) => setError(String(e instanceof Error ? e.message : e)));
                            }}
                            className="btn btn-primary ml-auto text-sm"
                          >
                            Apply recipe
                          </button>
                        </div>
                        <details className="mt-2">
                          <summary className="cursor-pointer text-xs font-semibold">Preview recipe values</summary>
                          <pre className="mt-1 max-h-48 overflow-auto text-xs" style={{ background: "var(--surface)", borderRadius: 10, padding: 8 }}>{JSON.stringify(r, null, 2)}</pre>
                        </details>
                      </li>
                    );
                  })}
                  {recipes && recipes.recipes.length === 0 && <li className="text-sm" style={{ color: "var(--muted)" }}>No recipes found.</li>}
                </ul>
                <div className="mt-4 flex flex-wrap items-center gap-2 pt-3" style={{ borderTop: "1px solid var(--line)" }}>
                  <label className="text-sm">
                    Recipe name{" "}
                    <span style={{ display: "inline-block", width: 180, verticalAlign: "middle" }}>
                      <input value={recipeName} onChange={(e) => setRecipeName(e.target.value)} className={`${inputCls} ml-1`} />
                    </span>
                  </label>
                  <span className="font-mono text-xs" style={{ color: "var(--muted)" }}>Suggested filename: {slugify(recipeName)}.json</span>
                  <button
                    type="button"
                    onClick={() => {
                      void backend
                        .exportRecipe(recipeName.trim() || "my-recipe")
                        .then((text) => download(`${slugify(recipeName.trim() || "my-recipe")}.json`, text))
                        .catch((e) => setError(String(e instanceof Error ? e.message : e)));
                    }}
                    className="btn btn-soft text-sm"
                  >
                    Export current setup as recipe
                  </button>
                </div>
              </section>

              <section className="alert alert-error">
                <h3 style={{ fontSize: 14 }}>Danger zone</h3>
                <p>
                  Delete all conversations, messages and settings stored by the app.
                  Documents in the library are not touched here.
                </p>
                {confirmDelete ? (
                  <button
                    type="button"
                    onClick={async () => {
                      await backend.deleteAllData();
                      setConfirmDelete(false);
                      onDeletedAll();
                    }}
                    className="btn text-sm"
                    style={{ background: "var(--danger-text)", color: "var(--danger-subtle)" }}
                  >
                    Confirm — delete all app data
                  </button>
                ) : (
                  <button type="button" onClick={() => setConfirmDelete(true)} className="btn btn-soft text-sm">
                    Delete all app data
                  </button>
                )}
              </section>
            </div>
          ) : (
            <section style={cardStyle}>
              <h3 style={headStyle}>{section}</h3>
              <div style={rowsStyle}>{sectionBindings.map(renderBinding)}</div>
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
    b.tier === "effective" ? (
      <span className="tag-chip"><span className="dot dot-ok" />Effective</span>
    ) : b.tier === "stored" ? (
      <span className="tag-chip">Saved</span>
    ) : b.tier === "not-effective" ? (
      <span className="tag-chip" style={{ background: "var(--warn-subtle)" }}>Not yet</span>
    ) : (
      <span className="tag-chip">Read-only</span>
    );
  return (
    <div>
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-sm font-semibold">{b.label}</span>
        {tierBadge}
        <span className="caption font-mono" style={{ fontSize: 11 }}>
          {RELOAD_LABEL[b.reload]}
        </span>
      </div>
      <div className="font-mono" style={{ fontSize: 11, color: "var(--muted)" }}>{b.key}</div>
      <details>
        <summary className="caption mt-0.5 cursor-pointer" title={b.help}>
          Explain this
        </summary>
        <p className="caption mt-0.5">
          {b.help}
          {b.reason ? <> {b.reason}</> : null}
        </p>
        <p className="caption">Default: {fmtVal(getDotted(DEFAULT_CONFIG, b.key))}</p>
      </details>
      {b.tier !== "effective" && b.reason && (
        <p className="mt-0.5 text-xs" style={{ color: b.tier === "not-effective" ? "var(--danger-text)" : "var(--muted)" }}>{b.reason}</p>
      )}
      <span className="sr-only">{cfg ? "" : ""}</span>
    </div>
  );
}

/** Data-driven binding row: one renderer per Binding.kind; multiline spans
 *  the full row width under the label. Tier/reload honesty comes from the
 *  binding record itself, never re-derived here. */
function BindingRow({
  b,
  cfg,
  options,
  onSet,
}: {
  b: Binding;
  cfg: ConfigDto["config"];
  options?: Option[];
  onSet: (key: string, value: string) => Promise<void>;
}) {
  const value = getDotted(cfg, b.key);
  const def = getDotted(DEFAULT_CONFIG, b.key);
  const changed = JSON.stringify(value) !== JSON.stringify(def);
  const disabled = b.key === "privacy.telemetry";
  const valueStr = value === undefined ? "" : String(value);
  const [rowError, setRowError] = useState<string | null>(null);
  const [resetNonce, setResetNonce] = useState(0);

  const commit = (v: string) => {
    void onSet(b.key, v).catch(() => {});
  };

  let control: React.ReactNode;
  if (b.kind === "toggle") {
    control = (
      <label className="switch-row">
        <input
          type="checkbox"
          role="switch"
          aria-checked={Boolean(value)}
          checked={Boolean(value)}
          disabled={disabled}
          onChange={(e) => commit(String(e.target.checked))}
        />
        <span className="switch"><span className="thumb" /></span>
      </label>
    );
  } else if (b.kind === "select") {
    control = (
      <span style={{ display: "inline-block", width: 224, flex: "none" }}>
        <select value={valueStr} disabled={disabled} onChange={(e) => commit(e.target.value)} className="control-select">
          {(options ?? b.options ?? []).map((o) => (
            <option key={o.value} value={o.value} disabled={Boolean((o as { disabled?: boolean }).disabled)}>
              {o.label}
            </option>
          ))}
          {valueStr && !(options ?? b.options ?? []).some((o) => o.value === valueStr) && (
            <option value={valueStr}>{valueStr}</option>
          )}
        </select>
      </span>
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
        <span className="num" style={{ minWidth: 56 }}>{valueStr}</span>
      </span>
    );
  } else if (b.kind === "number") {
    control = (
      <span style={{ display: "inline-block", width: 144, flex: "none" }}>
        <input
          key={`${valueStr}:${resetNonce}`}
          type="number"
          defaultValue={valueStr}
          min={b.min}
          max={b.max}
          step={b.step}
          disabled={disabled}
          onFocus={() => setRowError(null)}
          onChange={() => setRowError(null)}
          onBlur={(e) => {
            if (e.target.value === valueStr) return;
            const raw = e.target.value.trim();
            const parsed = raw === "" ? NaN : Number(raw);
            const outOfRange =
              Number.isNaN(parsed) ||
              (b.min !== undefined && parsed < b.min) ||
              (b.max !== undefined && parsed > b.max);
            if (outOfRange) {
              setRowError(
                b.min !== undefined && b.max !== undefined
                  ? `Enter a value between ${b.min} and ${b.max}.`
                  : b.min !== undefined
                    ? `Enter a value of at least ${b.min}.`
                    : `Enter a value of at most ${b.max}.`,
              );
              e.target.value = valueStr;
              setResetNonce((n) => n + 1);
              return;
            }
            commit(e.target.value);
          }}
          onKeyDown={(e) => {
            if (e.key === "Enter") (e.target as HTMLInputElement).blur();
          }}
          className="control-input font-mono"
        />
      </span>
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
        className="control-textarea min-h-36 w-full flex-1"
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
        className="control-input w-full max-w-xs font-mono"
      />
    );
  }

  return (
    <div className="settings-row flex flex-wrap items-start gap-3" style={{ background: "var(--sunken)", borderRadius: 12, padding: 16 }}>
      <div className={b.kind === "multiline" ? "min-w-48 basis-full" : "min-w-48 flex-1"}>
        <BindingHead b={b} cfg={cfg} />
      </div>
      <div className={b.kind === "multiline" ? "flex w-full items-start gap-2" : "flex items-center gap-2"}>
        {control}
        {b.kind === "slider" && <span className="sr-only">value</span>}
        {changed && !disabled && (
          <button
            type="button"
            onClick={() => commit(String(def ?? ""))}
            title={`Reset ${b.key} to default ${fmtVal(def)}`}
            className="btn btn-ghost text-xs"
          >
            Reset
          </button>
        )}
      </div>
      {rowError && (
        <p role="alert" className="caption w-full" style={{ color: "var(--danger-text)" }}>
          {rowError}
        </p>
      )}
      {(b.min !== undefined || b.max !== undefined) && (
        <div className="caption w-full font-mono" style={{ fontSize: 11 }}>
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
  }, [capturing, action.id]);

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
    <div style={{ background: "var(--sunken)", borderRadius: 12, padding: 16 }}>
      <div className="flex flex-wrap items-center gap-2">
        <div className="min-w-44 flex-1">
          <div className="text-sm font-semibold">{action.label}</div>
          <div className="font-mono" style={{ fontSize: 11, color: "var(--muted)" }}>ui.keybindings.{action.id}</div>
        </div>
        <span style={{ display: "inline-block", width: 176, flex: "none" }}>
          <input
            value={capturing ? "Press a key combination…" : draft}
            readOnly={capturing}
            onChange={(e) => {
              setDraft(e.target.value);
              setConflict(null);
            }}
            aria-label={`Chord for ${action.label}`}
            className="control-input font-mono text-sm"
          />
        </span>
        <button
          type="button"
          onClick={() => setCapturing((c) => !c)}
          className={`btn ${capturing ? "btn-primary" : "btn-ghost"} text-xs`}
        >
          {capturing ? "Cancel" : "Capture"}
        </button>
        <button type="button" onClick={save} disabled={!dirty} className="btn btn-primary text-xs">
          Save
        </button>
        <button
          type="button"
          onClick={() => {
            setConflict(null);
            void onSet(`ui.keybindings.${action.id}`, action.def).catch(() => {});
          }}
          className="btn btn-ghost text-xs"
        >
          Reset
        </button>
        <span className="caption font-mono" style={{ fontSize: 11 }}>default {action.def}</span>
      </div>
      {conflict && (
        <p role="alert" className="mt-2 text-xs" style={{ color: "var(--danger-text)" }}>
          {conflict}{" "}
          <button type="button" className="text-btn" style={{ minHeight: 0 }} onClick={() => document.getElementById(`kb-${action.id}`)?.scrollIntoView()}>
            Jump to the other action
          </button>
        </p>
      )}
      <span id={`kb-${action.id}`} className="sr-only">{action.id}</span>
    </div>
  );
}
