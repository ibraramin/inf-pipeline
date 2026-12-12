import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { CSSProperties } from "react";
import {
  FileText,
  MessagesSquare,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  Plus,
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
import { MinervaMark } from "./components/MinervaMark";
import { SourceDrawer } from "./components/SourceDrawer";
import { KEYBINDING_ACTIONS, chordMatches } from "./settingsBindings";
import type { CitationDto, ConfigDto, ConversationSummary, PersonaDto, ThemePackDto } from "./types";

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
  cyan: "#22d3ee",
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
  // Cross-view chat intents lifted into state (panel R1): fire-and-forget
  // window events dispatched before ChatView mounts are lost, so sidebar /
  // keybinding intents travel as props ChatView consumes on mount or change.
  const [pendingLoad, setPendingLoad] = useState<{ id: string; nonce: number } | null>(null);
  const [newChatNonce, setNewChatNonce] = useState(0);
  const [tutorialSeed, setTutorialSeed] = useState<{ prompt: string; nonce: number } | null>(null);
  const intentNonceRef = useRef(0);
  const [configDto, setConfigDto] = useState<ConfigDto | null>(null);
  const [packs, setPacks] = useState<ThemePackDto[]>([]);
  const [packsLoaded, setPacksLoaded] = useState(false);
  const [personas, setPersonas] = useState<PersonaDto[]>([]);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null);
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
          requestNewChat();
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

  const refreshConversations = useCallback(async () => {
    try {
      setConversations(await backend.listConversations());
    } catch {
      /* fresh install: empty history is correct */
    }
  }, []);

  useEffect(() => {
    void refreshConversations();
    const onChanged = () => void refreshConversations();
    const onActive = (e: Event) => {
      const id = (e as CustomEvent<{ id: string | null }>).detail?.id ?? null;
      setActiveConversationId(id);
    };
    window.addEventListener("inf:conversations-changed", onChanged);
    window.addEventListener("inf:active-conversation", onActive);
    return () => {
      window.removeEventListener("inf:conversations-changed", onChanged);
      window.removeEventListener("inf:active-conversation", onActive);
    };
  }, [refreshConversations]);

  const showFirstRun = settingsLoaded && settings.first_run_done !== "1";

  function nextIntentNonce(): number {
    intentNonceRef.current += 1;
    return intentNonceRef.current;
  }

  function requestLoadConversation(id: string) {
    setPendingLoad({ id, nonce: nextIntentNonce() });
    setActiveConversationId(id);
    setView("chat");
  }

  function requestNewChat() {
    setPendingLoad(null);
    setNewChatNonce(nextIntentNonce());
    setView("chat");
  }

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
        className={`theme-sidebar flex shrink-0 flex-col ${
          sidebarCollapsed ? "w-[68px]" : "w-64"
        }`}
        style={{
          background: "linear-gradient(180deg, var(--min-panel), var(--min-surface))",
          borderRight: "1px solid var(--min-border)",
        }}
      >
        <div className="flex items-center gap-2.5 px-4 pt-4 pb-3">
          <MinervaMark size={sidebarCollapsed ? 30 : 36} />
          {!sidebarCollapsed && (
            <div className="min-w-0">
              <div className="font-display text-[17px] leading-tight font-bold tracking-tight">Minerva</div>
              <div className="text-[11px] leading-tight" style={{ color: "var(--min-text-3)" }}>
                private local AI
              </div>
            </div>
          )}
          <button
            onClick={toggleSidebar}
            aria-label={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
            title={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
            className="ml-auto rounded-lg p-1.5"
            style={{ color: "var(--min-text-3)" }}
          >
            {sidebarCollapsed ? <PanelLeftOpen size={16} /> : <PanelLeftClose size={16} />}
          </button>
        </div>

        {!sidebarCollapsed && (
          <div className="px-3 pb-2">
            <button
              onClick={() => requestNewChat()}
              className="min-btn-primary flex w-full items-center justify-center gap-2 px-3 py-2.5 text-sm"
            >
              <Plus size={16} /> New chat
              <kbd className="rounded bg-black/15 px-1.5 py-0.5 text-[10px] font-semibold">
                {effectiveChords["chat.new"] ?? "Ctrl+N"}
              </kbd>
            </button>
          </div>
        )}

        <nav className="space-y-1 px-2.5" aria-label="Primary">
          {NAV.map((item) => {
            const active = view === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setView(item.id)}
                aria-current={active ? "page" : undefined}
                title={sidebarCollapsed ? item.label : undefined}
                className="flex w-full items-center gap-2.5 rounded-xl px-3 py-2.5 text-sm transition-all"
                style={
                  active
                    ? {
                        background: "var(--min-accent-soft)",
                        color: "var(--min-accent-bright)",
                        fontWeight: 600,
                        boxShadow: "inset 0 0 0 1px var(--min-border-strong), inset 3px 0 0 var(--min-accent-bright)",
                      }
                    : { color: "var(--min-text-2)" }
                }
              >
                <item.icon size={18} />
                {!sidebarCollapsed && <span className="flex-1 text-left">{item.label}</span>}
                {!sidebarCollapsed && (
                  <kbd
                    className="rounded-md px-1.5 py-0.5 text-[10px]"
                    style={{ background: "var(--min-elevated)", color: "var(--min-text-3)", border: "1px solid var(--min-border)" }}
                  >
                    {effectiveChords[NAV_ACTION[item.id]] ?? item.hint}
                  </kbd>
                )}
              </button>
            );
          })}
        </nav>

        {!sidebarCollapsed && (
          <div className="mt-5 flex min-h-0 flex-1 flex-col px-3">
            <div
              className="px-1 pb-2 text-[10px] font-semibold tracking-[0.18em] uppercase"
              style={{ color: "var(--min-text-3)" }}
            >
              Session history
            </div>
            <div className="min-h-0 flex-1 space-y-1 overflow-y-auto pr-1 pb-2">
              {conversations.length === 0 && (
                <p className="px-1 text-xs leading-relaxed" style={{ color: "var(--min-text-3)" }}>
                  No past conversations yet. Anything you send Minerva will appear here.
                </p>
              )}
              {conversations.map((c) => {
                const active = activeConversationId === c.id;
                return (
                  <button
                    key={c.id}
                    onClick={() => requestLoadConversation(c.id)}
                    className="w-full rounded-xl px-3 py-2 text-left transition-all"
                    style={
                      active
                        ? { background: "var(--min-elevated)", boxShadow: "inset 0 0 0 1px var(--min-border-strong)" }
                        : undefined
                    }
                    title={c.title}
                  >
                    <span className="block truncate text-[13px] font-medium" style={{ color: "var(--min-text)" }}>
                      {c.title || "Untitled conversation"}
                    </span>
                    <span className="mt-0.5 block text-[11px]" style={{ color: "var(--min-text-3)" }}>
                      {c.message_count} message{c.message_count === 1 ? "" : "s"}
                      {c.updated_at
                        ? ` · ${new Date(c.updated_at).toLocaleDateString(undefined, { month: "short", day: "numeric" })}`
                        : ""}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
        )}

        <div className="space-y-2 p-3">
          <button
            onClick={() => void toggleTheme()}
            className="min-btn-ghost flex w-full items-center gap-2 px-3 py-2 text-xs"
            title={sidebarCollapsed ? (theme === "dark" ? "Light mode" : "Dark mode") : undefined}
          >
            {theme === "light" ? <Moon size={15} /> : <Sun size={15} />}
            {!sidebarCollapsed && (theme === "light" ? "Dark mode" : "Light mode")}
          </button>
          {!sidebarCollapsed && (
            <div
              className="rounded-xl px-3 py-2 text-[11px] leading-relaxed"
              style={{ background: "var(--min-accent-soft)", color: "var(--min-text-2)", border: "1px solid var(--min-border)" }}
            >
              <span className="font-semibold" style={{ color: "var(--min-accent-bright)" }}>
                ● {backend.kind === "tauri" ? "On this machine" : "Browser preview"}
              </span>
              <span className="block">
                {backend.kind === "tauri"
                  ? "Runs locally — nothing leaves this device."
                  : "Mock bridge — for UI review and screenshots only."}
              </span>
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
              onModelChange={(id) => void setConfigKey("models.default", id).catch(() => {})}
              onOpenDocuments={() => setView("documents")}
              loadRequest={pendingLoad}
              onLoadConsumed={() => setPendingLoad(null)}
              newChatNonce={newChatNonce}
              onNewChatConsumed={(nonce) =>
                setNewChatNonce((cur) => (cur === nonce ? 0 : cur))
              }
              tutorialSeed={tutorialSeed}
              onTutorialSeedConsumed={() => setTutorialSeed(null)}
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

      {showFirstRun && (
        <FirstRun
          onFinish={finishFirstRun}
          onTryPrompt={(prompt) => {
            setTutorialSeed({ prompt, nonce: nextIntentNonce() });
            setView("chat");
          }}
          onOpenDocuments={(profile) => {
            finishFirstRun(profile);
            setView("documents");
          }}
        />
      )}
    </div>
  );
}
