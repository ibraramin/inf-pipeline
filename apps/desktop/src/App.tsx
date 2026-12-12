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
import { KeyHint } from "./components/ui";
import { ChatView } from "./features/chat/ChatView";
import { SourceDrawer } from "./features/chat/SourceDrawer";
import { DocumentsView } from "./features/documents/DocumentsView";
import { InspectorView } from "./features/inspector/InspectorView";
import { SettingsView } from "./features/settings/SettingsView";
import { FirstRun } from "./features/tutorial/FirstRun";
import { KEYBINDING_ACTIONS, chordMatches } from "./settingsBindings";
import type { CitationDto, ConfigDto, ConversationSummary, PersonaDto, ThemePackDto } from "./types";

type View = "chat" | "documents" | "inspector" | "settings";

const NAV: { id: View; label: string; icon: typeof MessagesSquare; hint: string }[] = [
  { id: "chat", label: "Chat", icon: MessagesSquare, hint: "Ctrl+1" },
  { id: "documents", label: "Documents", icon: FileText, hint: "Ctrl+2" },
  { id: "inspector", label: "Retrieval inspector", icon: ScanSearch, hint: "Ctrl+3" },
  { id: "settings", label: "Settings", icon: SettingsIcon, hint: "Ctrl+4" },
];

const NAV_ACTION: Record<View, string> = {
  chat: "nav.chat",
  documents: "nav.documents",
  inspector: "nav.inspector",
  settings: "nav.settings",
};

const PACK_TOKEN_RE = /^[a-z][a-z0-9-]*$/;
const PACK_VALUE_RE =
  /^(?:#[0-9a-fA-F]{3,8}|rgb\(\s*\d{1,3}\s*,\s*\d{1,3}\s*,\s*\d{1,3}\s*\)|[a-zA-Z]+)$/;

// Broom surfaces (Broom tokens are canonical now; no legacy fallbacks).
const PAGE_BG = "var(--page)";
const PAGE_SUBTLE = "var(--page-subtle)";
const SURFACE = "var(--surface)";
const BORDER = "var(--line)";
const TEXT = "var(--ink)";
const TEXT_2 = "var(--muted)";
const TEXT_3 = "var(--muted)";

// ui.accent palette (archived src.pre-broom/App.tsx names, Broom hexes).
// Drives --inf-accent only; never .btn-primary (see index.css header).
const ACCENT_PALETTE: Record<string, string> = {
  ink: "#191c21",
  cyan: "#0f766e",
  violet: "#7c5cd6",
  sky: "#0369a1",
  amber: "#b45309",
  emerald: "#047857",
  rose: "#be123c",
};

export default function App() {
  const [view, setView] = useState<View>("chat");
  const [settings, setSettings] = useState<Record<string, string>>({});
  const [settingsLoaded, setSettingsLoaded] = useState(false);
  const [citation, setCitation] = useState<CitationDto | null>(null);
  const [citationSiblings, setCitationSiblings] = useState<CitationDto[]>([]);
  const [chatSeed, setChatSeed] = useState<string | null>(null);
  const [configDto, setConfigDto] = useState<ConfigDto | null>(null);
  const [packs, setPacks] = useState<ThemePackDto[]>([]);
  const [packsLoaded, setPacksLoaded] = useState(false);
  const [personas, setPersonas] = useState<PersonaDto[]>([]);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [configError, setConfigError] = useState<string | null>(null);
  const [packWarningDismissed, setPackWarningDismissed] = useState<string | null>(null);
  const sidebarInitRef = useRef(false);

  // Cross-view intents as state, consumed once by ChatView (no window
  // CustomEvents — events fired before ChatView mounts were lost).
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null);
  const [pendingLoad, setPendingLoad] = useState<{ id: string; nonce: number } | null>(null);
  const [newChatNonce, setNewChatNonce] = useState(0);
  const [tutorialSeed, setTutorialSeed] = useState<{ prompt: string; nonce: number } | null>(null);
  const [focusNonce, setFocusNonce] = useState(0);
  const [stopNonce, setStopNonce] = useState(0);
  const [regenerateRequest, setRegenerateRequest] = useState<{ nonce: number; conversationId: string | null } | null>(null);
  const [chatStreaming, setChatStreaming] = useState(false);
  const [docsAddNonce, setDocsAddNonce] = useState(0);
  const intentNonceRef = useRef(0);
  const viewRef = useRef<View>("chat");
  viewRef.current = view;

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

  const resetConfig = useCallback(async (section?: string | null): Promise<ConfigDto> => {
    setConfigError(null);
    try {
      const dto = await backend.resetConfig(section ?? null);
      setConfigDto(dto);
      return dto;
    } catch (e) {
      setConfigError(String(e instanceof Error ? e.message : e));
      throw e;
    }
  }, []);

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

  // ui.accent sets --inf-accent on the document root only when no theme
  // pack is active; pack tokens (packStyle on the app root div + pack CSS)
  // win while a pack is active. --inf-accent never repaints .btn-primary.
  useEffect(() => {
    if (activePack) return;
    const color = cfg ? ACCENT_PALETTE[cfg.ui.accent] : undefined;
    if (!color) return;
    const el = document.documentElement;
    el.style.setProperty("--inf-accent", color);
    return () => {
      el.style.removeProperty("--inf-accent");
    };
  }, [activePack, cfg?.ui.accent]);

  useEffect(() => {
    if (!cfg) return;
    const prev = document.documentElement.style.fontSize;
    document.documentElement.style.fontSize = `${cfg.ui.font_size}px`;
    return () => {
      document.documentElement.style.fontSize = prev;
    };
  }, [cfg?.ui.font_size]);

  useEffect(() => {
    if (cfg && !sidebarInitRef.current) {
      sidebarInitRef.current = true;
      setSidebarCollapsed(cfg.ui.sidebar === "collapsed");
    }
  }, [cfg]);

  // Pack CSS injection (backend-validated subset; mock fixture is ours).
  useEffect(() => {
    if (!activePack?.css) return;
    let el = document.getElementById("minerva-theme-pack") as HTMLStyleElement | null;
    if (!el) {
      el = document.createElement("style");
      el.id = "minerva-theme-pack";
      document.head.appendChild(el);
    }
    el.textContent = activePack.css;
    return () => {
      el?.remove();
    };
  }, [activePack]);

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

  function toggleSidebar() {
    const next = !sidebarCollapsed;
    setSidebarCollapsed(next);
    void setConfigKey("ui.sidebar", next ? "collapsed" : "expanded").catch(() => {});
  }

  async function toggleTheme() {
    const target = theme === "dark" ? "light" : "dark";
    try {
      await setConfigKey("ui.theme", target);
    } catch {
      /* configError banner surfaces it */
    }
  }

  const refreshConversations = useCallback(async () => {
    try {
      setConversations(await backend.listConversations());
    } catch {
      /* fresh install: empty history is correct */
    }
  }, []);

  useEffect(() => {
    void refreshConversations();
  }, [refreshConversations]);

  // Config-driven keybindings. Cross-view actions ride intent state below.
  // Match every action first, regardless of typing target, so Ctrl+1..4 etc.
  // work from inputs/textareas too (Esc/chat.stop included). No guard for
  // FirstRun overlay (archived had none; view switches behind it are harmless)
  // and none for contentEditable (unused in this app).
  useEffect(() => {
    function onKey(e: KeyboardEvent) {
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
          setFocusNonce(nextIntentNonce());
          break;
        case "chat.new":
          requestNewChat();
          break;
        case "chat.stop":
          setStopNonce(nextIntentNonce());
          break;
        case "chat.regenerate":
          setView("chat");
          setRegenerateRequest({ nonce: nextIntentNonce(), conversationId: activeConversationId });
          break;
        case "docs.add":
          setView("documents");
          setDocsAddNonce(nextIntentNonce());
          break;
      }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [effectiveChords, activeConversationId]);

  // The source drawer belongs to the chat view: leaving chat closes it
  // (it must not consume a third of Documents/Settings width).
  useEffect(() => {
    if (view !== "chat") { setCitation(null); setCitationSiblings([]); }
  }, [view]);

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
    void refreshConversations();
  }

  const retrievalEffective = cfg
    ? {
        top_k: cfg.rag.top_k,
        candidates: cfg.rag.candidates,
        rrf_k: cfg.rag.rrf_k,
        rerank:
          cfg.rerank.model === "none"
            ? "off (rerank.model = none)"
            : cfg.rag.rerank === "auto"
              ? "auto (rerank.model = " + cfg.rerank.model + ")"
              : cfg.rag.rerank,
      }
    : undefined;

  const drawerOpen = view === "chat" && citation !== null;

  return (
    <div
      className={`page flex h-[100dvh] w-full flex-col overflow-hidden p-0 max-[700px]:h-auto max-[700px]:min-h-[100dvh] max-[700px]:overflow-y-auto ${
        cfg?.ui.density === "compact" ? "density-compact" : ""
      } ${activePack ? "theme-pack-active" : ""}`}
      style={{ background: PAGE_BG, color: TEXT, ...packStyle }}
    >
      <div
        className={`app grid min-h-0 w-full flex-1 overflow-hidden max-[700px]:flex max-[700px]:flex-col max-[700px]:flex-none max-[700px]:overflow-visible ${
          sidebarCollapsed ? "app-sidebar-collapsed" : ""
        } ${drawerOpen ? "app-drawer-open max-[1100px]:grid-rows-[minmax(0,1fr)_minmax(0,42dvh)]" : ""}`}
        style={{ background: SURFACE }}
      >
        <aside
          className={`app-shell flex min-h-0 flex-col overflow-y-auto max-[700px]:max-h-none max-[700px]:flex-none max-[700px]:overflow-visible ${
            sidebarCollapsed ? "sidebar-collapsed items-center" : ""
          }`}
          style={{ background: PAGE_SUBTLE, borderRight: `1px solid ${BORDER}` }}
        >
          <div className={`pt-5 pb-4 ${sidebarCollapsed ? "px-2 text-center" : "px-5"}`}>
            <div className="font-mono text-[20px] leading-tight font-semibold tracking-tight" style={{ color: TEXT }}>
              {sidebarCollapsed ? "M" : "Minerva"}
            </div>
            {!sidebarCollapsed && (
              <div className="mt-0.5 text-xs" style={{ color: TEXT_3 }}>
                Local AI workspace
              </div>
            )}
            {!sidebarCollapsed && (
              <div className="mt-3 flex items-start gap-2 text-xs leading-relaxed" style={{ color: TEXT_2 }}>
                <span
                  aria-hidden
                  className="mt-1.5 inline-block h-2 w-2 shrink-0 rounded-full"
                  style={{ background: "var(--success, #16a34a)" }}
                />
                <span>Offline mode. No account, no cloud, no telemetry.</span>
              </div>
            )}
          </div>

          <nav className={`space-y-1 max-[700px]:grid max-[700px]:grid-cols-2 max-[700px]:gap-1 max-[700px]:space-y-0 ${sidebarCollapsed ? "w-full px-2" : "px-3"}`} aria-label="Primary">
            {NAV.map((item) => {
              const active = view === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => setView(item.id)}
                  aria-current={active ? "page" : undefined}
                  aria-label={sidebarCollapsed ? item.label : undefined}
                  title={sidebarCollapsed ? item.label : undefined}
                  className={`flex min-h-[36px] w-full items-center gap-2.5 rounded-[10px] text-sm ${sidebarCollapsed ? "justify-center px-2" : "px-3"} ${
                    active ? "" : "sunken-hover"
                  }`}
                  style={
                    active
                      ? { background: SURFACE, color: TEXT, fontWeight: 600 }
                      : { color: TEXT_2 }
                  }
                >
                  <item.icon size={18} className="shrink-0" />
                  {!sidebarCollapsed && <span className="flex-1 text-left">{item.label}</span>}
                  {!sidebarCollapsed && (
                    <KeyHint>{effectiveChords[NAV_ACTION[item.id]] ?? item.hint}</KeyHint>
                  )}
                </button>
              );
            })}
          </nav>

          <div className={`flex flex-col pt-4 max-[700px]:items-stretch ${sidebarCollapsed ? "items-center px-2" : "items-start px-4"}`}>
            <button
              onClick={() => requestNewChat()}
              disabled={chatStreaming}
              aria-label="Start new conversation"
              title={chatStreaming ? "Wait for the current reply to finish" : sidebarCollapsed ? "Start new conversation" : undefined}
              className="btn-primary inline-flex min-h-[36px] w-auto items-center justify-center gap-1.5 justify-self-start px-3.5 py-2 text-sm max-[700px]:w-full"
              style={{ borderRadius: "var(--radius-control, 10px)" }}
            >
              <Plus size={16} />
              {!sidebarCollapsed && "Start new conversation"}
            </button>
          </div>

          {!sidebarCollapsed && (
            <div className="flex min-h-0 flex-1 flex-col px-4 pt-5 pb-2 max-[700px]:flex-none">
              <div
                className="pb-2 font-mono text-[11px] font-semibold tracking-[0.14em] uppercase"
                style={{ color: TEXT_3 }}
              >
                Conversations
              </div>
              <div className="min-h-0 flex-1 overflow-y-auto pb-2 max-[700px]:flex-none max-[700px]:overflow-visible">
                {conversations.length === 0 && (
                  <p className="px-2 pt-1 text-xs leading-relaxed" style={{ color: TEXT_3 }}>
                    No past conversations yet. Anything you send Minerva will appear here.
                  </p>
                )}
                {conversations.map((c) => {
                  const active = activeConversationId === c.id;
                  return (
                    <button
                      key={c.id}
                      disabled={chatStreaming}
                      title={chatStreaming ? "Wait for the current reply to finish" : c.title}
                      onClick={() => requestLoadConversation(c.id)}
                      className={`w-full rounded-[10px] px-3 py-2 text-left ${
                        active ? "" : "sunken-hover"
                      }`}
                      style={
                        active
                          ? { background: SURFACE, color: TEXT }
                          : { color: TEXT_2 }
                      }
                    >
                      <span className="block truncate text-sm font-semibold" style={{ color: TEXT }}>
                        {c.title || "Untitled conversation"}
                      </span>
                      <span className="mt-0.5 block text-xs" style={{ color: TEXT_3 }}>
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

          <div
            className={`mt-auto flex flex-col gap-1 py-3 ${sidebarCollapsed ? "items-center px-2" : "px-4"}`}
            style={{ borderTop: `1px solid ${BORDER}` }}
          >
            <div className={`flex items-center gap-2 ${sidebarCollapsed ? "flex-col" : "w-full"}`}>
              {!sidebarCollapsed && (
                <span className="text-xs" style={{ color: TEXT_3 }} title={backend.kind}>
                  {backend.kind === "tauri" ? "local" : "mock"}
                </span>
              )}
              <button
                onClick={() => void toggleTheme()}
                title={theme === "light" ? "Dark mode" : "Light mode"}
                aria-label={theme === "light" ? "Dark mode" : "Light mode"}
                className={`btn-ghost inline-flex min-h-[36px] items-center justify-center gap-1.5 px-2.5 text-xs ${sidebarCollapsed ? "" : "ml-auto"}`}
              >
                {theme === "light" ? <Moon size={15} /> : <Sun size={15} />}
                {!sidebarCollapsed && (theme === "light" ? "Dark" : "Light")}
              </button>
              <button
                onClick={toggleSidebar}
                aria-label={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
                title={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
                className="btn-ghost inline-flex min-h-[36px] items-center justify-center px-2"
                style={{ color: TEXT_3 }}
              >
                {sidebarCollapsed ? <PanelLeftOpen size={16} /> : <PanelLeftClose size={16} />}
              </button>
            </div>
            {!sidebarCollapsed && (
              <p className="text-[11px] leading-snug" style={{ color: TEXT_3 }}>
                Minerva runs fully on this machine. No accounts, no cloud, no telemetry.
              </p>
            )}
          </div>
        </aside>

        <main className="flex min-h-0 min-w-0 flex-col max-[700px]:flex-none">
          {configError && (
            <div
              role="alert"
              className="flex items-center justify-between gap-3 px-4 py-2 text-xs"
              style={{
                background: "var(--alert-bg, rgba(220, 38, 38, 0.08))",
                color: "var(--alert-text, #991b1b)",
                borderBottom: `1px solid ${BORDER}`,
              }}
            >
              <span>{configError}</span>
              <button onClick={() => setConfigError(null)} className="shrink-0 rounded-full px-2 py-0.5 font-medium">
                Dismiss
              </button>
            </div>
          )}
          {packMissing && packWarningDismissed !== theme && (
            <div
              role="alert"
              className="flex items-center justify-between gap-3 px-4 py-2 text-xs"
              style={{
                background: "var(--warning-bg, rgba(217, 119, 6, 0.10))",
                color: "var(--warning-text, #92400e)",
                borderBottom: `1px solid ${BORDER}`,
              }}
            >
              <span>Theme pack ‘{theme}’ not found — using dark; fix in Settings → Appearance</span>
              <span className="flex shrink-0 gap-2">
                <button onClick={() => setView("settings")} className="rounded-full px-2 py-0.5 font-medium">Open Settings</button>
                <button onClick={() => setPackWarningDismissed(theme)} className="rounded-full px-2 py-0.5 font-medium">Dismiss</button>
              </span>
            </div>
          )}
          <div
            className="flex min-h-0 min-w-0 w-full flex-1 flex-col max-[700px]:flex-none"
            style={{ display: view === "chat" ? "flex" : "none" }}
            aria-hidden={view !== "chat"}
          >
            <ChatView
              seedPrompt={chatSeed}
              onSeedConsumed={() => setChatSeed(null)}
              onShowSource={(c, sibs) => { setCitation(c); setCitationSiblings(sibs ?? []); }}
              onShowInspector={() => setView("inspector")}
              personas={personas}
              personaId={cfg?.personas.default ?? "default"}
              onPersonaChange={(id) => void setConfigKey("personas.default", id).catch(() => {})}
              onModelChange={(id) => void setConfigKey("models.default", id).catch(() => {})}
              onSetConfigKey={setConfigKey}
              currentCitation={citation}
              onOpenDocuments={() => setView("documents")}
              loadRequest={pendingLoad}
              onLoadConsumed={() => setPendingLoad(null)}
              newChatNonce={newChatNonce}
              onNewChatConsumed={(nonce) => setNewChatNonce((cur) => (cur === nonce ? 0 : cur))}
              tutorialSeed={tutorialSeed}
              onTutorialSeedConsumed={() => setTutorialSeed(null)}
              focusNonce={focusNonce}
              stopNonce={stopNonce}
              regenerateRequest={regenerateRequest}
              onRegenerateConsumed={(nonce) =>
                setRegenerateRequest((cur) => (cur && cur.nonce === nonce ? null : cur))
              }
              hidden={view !== "chat"}
              onStreamingChange={setChatStreaming}
              onActiveConversation={setActiveConversationId}
              onConversationsChanged={() => void refreshConversations()}
              config={cfg}
            />
          </div>
          {view !== "chat" && (
            <div className="flex min-h-0 min-w-0 w-full flex-1 flex-col max-[700px]:flex-none max-[700px]:overflow-visible">
              {view === "documents" && <DocumentsView addNonce={docsAddNonce} />}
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
        </main>

        {drawerOpen && (
          <div
            className="app-drawer-wrap min-h-0 min-w-0 overflow-y-auto max-[1100px]:col-span-full max-[700px]:col-span-full max-[700px]:overflow-visible"
            style={{ borderLeft: `1px solid ${BORDER}` }}
          >
            <SourceDrawer citation={citation} siblings={citationSiblings} onSelectSource={(c) => setCitation(c)} onClose={() => { setCitation(null); setCitationSiblings([]); }} />
          </div>
        )}
      </div>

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
