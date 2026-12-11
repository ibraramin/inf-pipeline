import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { CSSProperties } from "react";
import {
  Boxes,
  FileText,
  MessagesSquare,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  ScanSearch,
  Settings as SettingsIcon,
  Sun,
} from "lucide-react";
import { backend } from "./bridge";
import { ChatView } from "./components/ChatView";
import { DocumentsView } from "./components/DocumentsView";
import { FirstRun } from "./components/FirstRun";
import { InspectorView } from "./components/InspectorView";
import { SettingsView } from "./components/SettingsView";
import { SourceDrawer } from "./components/SourceDrawer";
import { KEYBINDING_ACTIONS, chordMatches } from "./settingsBindings";
import type { CitationDto, ConfigDto, PersonaDto, ThemePackDto } from "./types";

type View = "chat" | "documents" | "inspector" | "settings";

const NAV: { id: View; label: string; icon: typeof MessagesSquare; hint: string }[] = [
  { id: "chat", label: "Chat", icon: MessagesSquare, hint: "Ctrl+1" },
  { id: "documents", label: "Documents", icon: FileText, hint: "Ctrl+2" },
  { id: "inspector", label: "Inspector", icon: ScanSearch, hint: "Ctrl+3" },
  { id: "settings", label: "Settings", icon: SettingsIcon, hint: "Ctrl+4" },
];

const NAV_ACTION: Record<View, string> = {
  chat: "nav.chat",
  documents: "nav.documents",
  inspector: "nav.inspector",
  settings: "nav.settings",
};

// ui.accent palette (default "violet" in DEFAULT_CONFIG); names without a
// palette entry are a no-op in the accent effect below.
const ACCENT_PALETTE: Record<string, string> = {
  violet: "#7c3aed",
  sky: "#0284c7",
  amber: "#d97706",
  emerald: "#059669",
  rose: "#e11d48",
};

const PACK_TOKEN_RE = /^[a-z][a-z0-9-]*$/;
const PACK_VALUE_RE =
  /^(?:#[0-9a-fA-F]{3,8}|rgb\(\s*\d{1,3}\s*,\s*\d{1,3}\s*,\s*\d{1,3}\s*\)|[a-zA-Z]+)$/;

export default function App() {
  const [view, setView] = useState<View>("chat");
  const [settings, setSettings] = useState<Record<string, string>>({});
  const [settingsLoaded, setSettingsLoaded] = useState(false);
  const [citation, setCitation] = useState<CitationDto | null>(null);
  const [chatSeed, setChatSeed] = useState<string | null>(null);
  const [configDto, setConfigDto] = useState<ConfigDto | null>(null);
  const [packs, setPacks] = useState<ThemePackDto[]>([]);
  const [packsLoaded, setPacksLoaded] = useState(false);
  const [personas, setPersonas] = useState<PersonaDto[]>([]);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [configError, setConfigError] = useState<string | null>(null);
  const [packWarningDismissed, setPackWarningDismissed] = useState<string | null>(null);
  const sidebarInitRef = useRef(false);
  const rootRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    backend
      .getSettings()
      .then((s) => {
        setSettings(s);
        setSettingsLoaded(true);
      })
      .catch(() => setSettingsLoaded(true));
  }, []);

  const refreshConfig = useCallback(async () => {
    try {
      const dto = await backend.getConfig();
      setConfigDto(dto);
      return dto;
    } catch (e) {
      setConfigError(`Could not load settings: ${String(e instanceof Error ? e.message : e)}`);
      return null;
    }
  }, []);

  useEffect(() => {
    void refreshConfig();
    backend
      .listThemePacks()
      .then((dto) => setPacks(dto.packs))
      .catch(() => {})
      .finally(() => setPacksLoaded(true));
    backend
      .listPersonas()
      .then((dto) => setPersonas(dto.personas))
      .catch(() => {});
  }, [refreshConfig]);

  const refreshPersonas = useCallback(() => {
    backend
      .listPersonas()
      .then((dto) => setPersonas(dto.personas))
      .catch(() => {});
  }, []);

  const setConfigKey = useCallback(async (key: string, value: string): Promise<ConfigDto> => {
    setConfigError(null);
    try {
      const dto = await backend.setConfigKey(key, value);
      setConfigDto(dto);
      return dto;
    } catch (e) {
      setConfigError(String(e instanceof Error ? e.message : e));
      throw e;
    }
  }, []);

  const resetConfig = useCallback(
    async (section?: string | null): Promise<ConfigDto> => {
      setConfigError(null);
      try {
        const dto = await backend.resetConfig(section ?? null);
        setConfigDto(dto);
        return dto;
      } catch (e) {
        setConfigError(String(e instanceof Error ? e.message : e));
        throw e;
      }
    },
    [],
  );

  async function setSetting(key: string, value: string) {
    setSettings((s) => ({ ...s, [key]: value }));
    try {
      await backend.setSetting(key, value);
    } catch {
      /* preview instances persist to localStorage via the mock */
    }
  }

  const cfg = configDto?.config ?? null;
  const theme = cfg?.ui.theme ?? settings.theme ?? "dark";
  const activePackId =
    cfg && theme !== "dark" && theme !== "light" && theme !== "amoled" ? theme : null;
  const activePack = activePackId ? (packs.find((p) => p.id === activePackId) ?? null) : null;
  const packMissing =
    packsLoaded && activePackId !== null && activePack === null && cfg !== null;

  // Theme: light only for explicit "light"; dark/amoled/packs/unknown are dark.
  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme !== "light");
    document.documentElement.classList.toggle("reduce-motion", Boolean(cfg?.ui.reduce_motion));
  }, [theme, cfg?.ui.reduce_motion]);

  // Font size on the root element.
  useEffect(() => {
    if (!cfg) return;
    const prev = document.documentElement.style.fontSize;
    document.documentElement.style.fontSize = `${cfg.ui.font_size}px`;
    return () => {
      document.documentElement.style.fontSize = prev;
    };
  }, [cfg?.ui.font_size]); // eslint-disable-line react-hooks/exhaustive-deps

  // Sidebar initial state from config (once).
  useEffect(() => {
    if (cfg && !sidebarInitRef.current) {
      sidebarInitRef.current = true;
      setSidebarCollapsed(cfg.ui.sidebar === "collapsed");
    }
  }, [cfg]);

  // Pack CSS injection (backend-validated subset; mock fixture is ours).
  useEffect(() => {
    if (!activePack?.css) return;
    let el = document.getElementById("inf-theme-pack") as HTMLStyleElement | null;
    if (!el) {
      el = document.createElement("style");
      el.id = "inf-theme-pack";
      document.head.appendChild(el);
    }
    el.textContent = activePack.css;
    return () => {
      el?.remove();
    };
  }, [activePack]);

  // Pack body background (validated token); restored on theme change/unmount.
  useEffect(() => {
    if (!activePack) return;
    const prev = document.body.style.backgroundColor;
    const bg = activePack.tokens.background;
    if (bg && PACK_VALUE_RE.test(bg)) {
      document.body.style.backgroundColor = bg;
    }
    return () => {
      document.body.style.backgroundColor = prev;
    };
  }, [activePack]);

  // ui.accent drives --inf-accent only when no theme pack is active (pack
  // tokens/rules win while a pack is active). Cleanup removes both.
  const accentColor = !activePack && cfg ? ACCENT_PALETTE[cfg.ui.accent] : undefined;
  useEffect(() => {
    const el = rootRef.current;
    if (!el || !accentColor) return;
    el.style.setProperty("--inf-accent", accentColor);
    el.classList.add("accent-driven");
    return () => {
      el.style.removeProperty("--inf-accent");
      el.classList.remove("accent-driven");
    };
  }, [accentColor]);

  const packStyle = useMemo((): CSSProperties => {
    if (!activePack) return {};
    const style: Record<string, string> = {};
    for (const [token, value] of Object.entries(activePack.tokens)) {
      if (PACK_TOKEN_RE.test(token) && PACK_VALUE_RE.test(value)) {
        style[`--inf-${token}`] = value;
      }
    }
    return style as CSSProperties;
  }, [activePack]);

  const effectiveChords = useMemo(() => {
    const map: Record<string, string> = {};
    for (const a of KEYBINDING_ACTIONS) {
      map[a.id] = cfg?.ui.keybindings[a.id] ?? a.def;
    }
    return map;
  }, [cfg]);

  function toggleSidebar() {
    const next = !sidebarCollapsed;
    setSidebarCollapsed(next);
    void setConfigKey("ui.sidebar", next ? "collapsed" : "expanded").catch(() => {
      /* banner shown; local toggle already applied */
    });
  }

  async function toggleTheme() {
    // Packs/amoled flip to dark; dark flips to light; light flips to dark.
    const target = theme === "dark" ? "light" : "dark";
    try {
      await setConfigKey("ui.theme", target);
    } catch {
      /* configError banner surfaces it */
    }
  }

  // Config-driven keybindings.
  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      const target = e.target as HTMLElement | null;
      const typing =
        target instanceof HTMLInputElement ||
        target instanceof HTMLTextAreaElement ||
        target instanceof HTMLSelectElement;
      // Capture in Settings stops propagation (capture phase), so reaching
      // here means a normal keypress.
      if (typing) {
        // Esc still stops generation from the composer; other chords stay
        // with the field being edited.
        if (chordMatches(e, effectiveChords["chat.stop"] ?? "Esc") && e.key === "Escape") {
          e.preventDefault();
          window.dispatchEvent(new Event("inf:stop-generation"));
        }
        return;
      }
      const matched = KEYBINDING_ACTIONS.find((a) => chordMatches(e, effectiveChords[a.id] ?? a.def));
      if (!matched) return;
      e.preventDefault();
      switch (matched.id) {
        case "nav.chat":
          setView("chat");
          break;
        case "nav.documents":
          setView("documents");
          break;
        case "nav.inspector":
          setView("inspector");
          break;
        case "nav.settings":
          setView("settings");
          break;
        case "composer.focus":
          setView("chat");
          window.setTimeout(() => window.dispatchEvent(new Event("inf:focus-composer")), 30);
          break;
        case "chat.new":
          setView("chat");
          window.dispatchEvent(new Event("inf:new-chat"));
          break;
        case "chat.stop":
          window.dispatchEvent(new Event("inf:stop-generation"));
          break;
        case "chat.regenerate":
          setView("chat");
          window.dispatchEvent(new Event("inf:regenerate"));
          break;
        case "docs.add":
          setView("documents");
          window.setTimeout(() => window.dispatchEvent(new Event("inf:add-documents")), 80);
          break;
      }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [effectiveChords]);

  const showFirstRun = settingsLoaded && settings.first_run_done !== "1";

  function finishFirstRun(profile: string) {
    void setSetting("profile", profile);
    void setSetting("first_run_done", "1");
  }

  function onDeletedAll() {
    void backend
      .getSettings()
      .then((s) => setSettings(s))
      .catch(() => setSettings({ theme }));
  }

  const retrievalEffective = cfg
    ? {
        top_k: cfg.rag.top_k,
        candidates: cfg.rag.candidates,
        rrf_k: cfg.rag.rrf_k,
        // Mirror state.rs gating: rerank.model=none disables; else
        // rag.rerank on/off/auto (auto shows as its setting name here).
        rerank:
          cfg.rerank.model === "none"
            ? "off (rerank.model = none)"
            : cfg.rag.rerank === "auto"
              ? "auto (rerank.model = " + cfg.rerank.model + ")"
              : cfg.rag.rerank,
      }
    : undefined;

  return (
    <div
      ref={rootRef}
      className={`app-root app-shell flex h-screen overflow-hidden ${cfg?.ui.density === "compact" ? "density-compact" : ""} ${activePack ? "theme-pack-active" : ""}`}
      style={packStyle}
    >
      <aside
        className={`flex shrink-0 flex-col border-r border-zinc-200 bg-white dark:border-zinc-800 dark:bg-zinc-900 ${
          sidebarCollapsed ? "w-16" : "w-52"
        }`}
      >
        <div className="flex items-center gap-2 px-4 py-4">
          <Boxes size={20} className="shrink-0 text-sky-600" />
          {!sidebarCollapsed && (
            <div>
              <div className="text-sm leading-tight font-bold">Inf-Pipeline</div>
              <div className="text-[11px] text-zinc-600 dark:text-zinc-400">local AI workspace</div>
            </div>
          )}
          <button
            onClick={toggleSidebar}
            aria-label={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
            title={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
            className="ml-auto rounded-md p-1 text-zinc-500 hover:bg-zinc-100 dark:hover:bg-zinc-800"
          >
            {sidebarCollapsed ? <PanelLeftOpen size={16} /> : <PanelLeftClose size={16} />}
          </button>
        </div>
        <nav className="space-y-1 px-2" aria-label="Primary">
          {NAV.map((item) => (
            <button
              key={item.id}
              onClick={() => setView(item.id)}
              aria-current={view === item.id ? "page" : undefined}
              title={sidebarCollapsed ? item.label : undefined}
              className={`flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-sm ${
                view === item.id
                  ? "bg-sky-50 font-medium text-sky-700 dark:bg-sky-950 dark:text-sky-300"
                  : "text-zinc-600 hover:bg-zinc-100 dark:text-zinc-300 dark:hover:bg-zinc-800"
              }`}
            >
              <item.icon size={17} />
              {!sidebarCollapsed && <span className="flex-1 text-left">{item.label}</span>}
              {!sidebarCollapsed && (
                <kbd className="rounded bg-zinc-200 px-1 text-[10px] text-zinc-700 dark:bg-zinc-800 dark:text-zinc-300">
                  {effectiveChords[NAV_ACTION[item.id]] ?? item.hint}
                </kbd>
              )}
            </button>
          ))}
        </nav>
        <div className="mt-auto space-y-2 p-3">
          <button
            onClick={() => void toggleTheme()}
            className="flex w-full items-center gap-2 rounded-lg border border-zinc-200 px-2.5 py-1.5 text-xs dark:border-zinc-800"
            title={sidebarCollapsed ? (theme === "dark" ? "Light mode" : "Dark mode") : undefined}
          >
            {theme === "light" ? <Moon size={14} /> : <Sun size={14} />}
            {!sidebarCollapsed && (theme === "light" ? "Dark mode" : "Light mode")}
          </button>
          {!sidebarCollapsed && (
            <div className="rounded-lg bg-zinc-50 px-2.5 py-1.5 text-[11px] text-zinc-600 dark:bg-zinc-800/70 dark:text-zinc-400">
              {backend.kind === "tauri"
                ? "Desktop core · engine in-process"
                : "Browser preview (mock bridge)"}
            </div>
          )}
        </div>
      </aside>

      <main className="flex min-w-0 flex-1">
        <div className="flex min-w-0 flex-1 flex-col">
          {configError && (
            <div role="alert" className="flex items-center justify-between gap-3 border-b border-red-200 bg-red-50 px-4 py-2 text-xs text-red-900 dark:border-red-900/70 dark:bg-red-950/60 dark:text-red-200">
              <span>{configError}</span>
              <button onClick={() => setConfigError(null)} className="shrink-0 rounded px-1.5 py-0.5 font-medium hover:bg-red-100 dark:hover:bg-red-900">Dismiss</button>
            </div>
          )}
          {packMissing && packWarningDismissed !== theme && (
            <div role="alert" className="flex items-center justify-between gap-3 border-b border-amber-200 bg-amber-50 px-4 py-2 text-xs text-amber-900 dark:border-amber-900/70 dark:bg-amber-950/60 dark:text-amber-200">
              <span>
                Theme pack ‘{theme}’ not found — using dark; fix in Settings → Appearance
              </span>
              <span className="flex shrink-0 gap-2">
                <button onClick={() => setView("settings")} className="rounded px-1.5 py-0.5 font-medium hover:bg-amber-100 dark:hover:bg-amber-900">Open Settings</button>
                <button onClick={() => setPackWarningDismissed(theme)} className="rounded px-1.5 py-0.5 font-medium hover:bg-amber-100 dark:hover:bg-amber-900">Dismiss</button>
              </span>
            </div>
          )}
          {view === "chat" && (
            <ChatView
              seedPrompt={chatSeed}
              onSeedConsumed={() => setChatSeed(null)}
              onShowSource={setCitation}
              onShowInspector={() => setView("inspector")}
              personas={personas}
              personaId={cfg?.personas.default ?? "default"}
              onPersonaChange={(id) => void setConfigKey("personas.default", id).catch(() => {})}
              config={cfg}
            />
          )}
          {view !== "chat" && (
            <div className="min-h-0 flex-1 overflow-y-auto">
              {view === "documents" && <DocumentsView />}
              {view === "inspector" && (
                <InspectorView
                  devMode={Boolean(cfg?.ui.dev_mode)}
                  effective={retrievalEffective}
                  onAskInChat={(q) => {
                    setChatSeed(q);
                    setView("chat");
                  }}
                />
              )}
              {view === "settings" && (
                <SettingsView
                  settings={settings}
                  onSetting={setSetting}
                  onRunFirstRun={() => void setSetting("first_run_done", "0")}
                  onDeletedAll={onDeletedAll}
                  config={configDto}
                  onConfigChange={setConfigDto}
                  onSetConfigKey={setConfigKey}
                  onResetConfig={resetConfig}
                  onPersonasChanged={refreshPersonas}
                />
              )}
            </div>
          )}
        </div>
        <SourceDrawer citation={citation} onClose={() => setCitation(null)} />
      </main>

      {showFirstRun && <FirstRun onFinish={finishFirstRun} />}
    </div>
  );
}
