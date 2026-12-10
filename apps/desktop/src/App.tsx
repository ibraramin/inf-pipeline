import { useEffect, useState } from "react";
import {
  Boxes,
  FileText,
  MessagesSquare,
  Moon,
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
import type { CitationDto } from "./types";

type View = "chat" | "documents" | "inspector" | "settings";

const NAV: { id: View; label: string; icon: typeof MessagesSquare; hint: string }[] = [
  { id: "chat", label: "Chat", icon: MessagesSquare, hint: "Ctrl+1" },
  { id: "documents", label: "Documents", icon: FileText, hint: "Ctrl+2" },
  { id: "inspector", label: "Inspector", icon: ScanSearch, hint: "Ctrl+3" },
  { id: "settings", label: "Settings", icon: SettingsIcon, hint: "Ctrl+4" },
];

export default function App() {
  const [view, setView] = useState<View>("chat");
  const [settings, setSettings] = useState<Record<string, string>>({});
  const [settingsLoaded, setSettingsLoaded] = useState(false);
  const [citation, setCitation] = useState<CitationDto | null>(null);
  const [chatSeed, setChatSeed] = useState<string | null>(null);

  useEffect(() => {
    backend
      .getSettings()
      .then((s) => {
        setSettings(s);
        setSettingsLoaded(true);
      })
      .catch(() => setSettingsLoaded(true));
  }, []);

  const theme = settings.theme ?? "dark";
  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark");
  }, [theme]);

  async function setSetting(key: string, value: string) {
    setSettings((s) => ({ ...s, [key]: value }));
    try {
      await backend.setSetting(key, value);
    } catch {
      /* preview instances persist to localStorage via the mock */
    }
  }

  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      const target = e.target as HTMLElement | null;
      const typing =
        target instanceof HTMLInputElement ||
        target instanceof HTMLTextAreaElement ||
        target instanceof HTMLSelectElement;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setView("chat");
        window.dispatchEvent(new Event("inf:focus-composer"));
        return;
      }
      if (typing || !(e.ctrlKey || e.metaKey)) return;
      const idx = ["1", "2", "3", "4"].indexOf(e.key);
      if (idx >= 0) {
        e.preventDefault();
        setView(NAV[idx].id);
      }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const showFirstRun = settingsLoaded && settings.first_run_done !== "1";

  function finishFirstRun(profile: string) {
    void setSetting("profile", profile);
    void setSetting("first_run_done", "1");
  }

  return (
    <div className="flex h-screen overflow-hidden">
      <aside className="flex w-52 shrink-0 flex-col border-r border-zinc-200 bg-white dark:border-zinc-800 dark:bg-zinc-900">
        <div className="flex items-center gap-2 px-4 py-4">
          <Boxes size={20} className="text-sky-600" />
          <div>
            <div className="text-sm leading-tight font-bold">Inf-Pipeline</div>
            <div className="text-[11px] text-zinc-600 dark:text-zinc-400">local AI workspace</div>
          </div>
        </div>
        <nav className="space-y-1 px-2" aria-label="Primary">
          {NAV.map((item) => (
            <button
              key={item.id}
              onClick={() => setView(item.id)}
              aria-current={view === item.id ? "page" : undefined}
              className={`flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-sm ${
                view === item.id
                  ? "bg-sky-50 font-medium text-sky-700 dark:bg-sky-950 dark:text-sky-300"
                  : "text-zinc-600 hover:bg-zinc-100 dark:text-zinc-300 dark:hover:bg-zinc-800"
              }`}
            >
              <item.icon size={17} />
              <span className="flex-1 text-left">{item.label}</span>
              <kbd className="rounded bg-zinc-200 px-1 text-[10px] text-zinc-700 dark:bg-zinc-800 dark:text-zinc-300">
                {item.hint}
              </kbd>
            </button>
          ))}
        </nav>
        <div className="mt-auto space-y-2 p-3">
          <button
            onClick={() => void setSetting("theme", theme === "dark" ? "light" : "dark")}
            className="flex w-full items-center gap-2 rounded-lg border border-zinc-200 px-2.5 py-1.5 text-xs dark:border-zinc-800"
          >
            {theme === "dark" ? <Sun size={14} /> : <Moon size={14} />}
            {theme === "dark" ? "Light mode" : "Dark mode"}
          </button>
          <div className="rounded-lg bg-zinc-50 px-2.5 py-1.5 text-[11px] text-zinc-600 dark:bg-zinc-800/70 dark:text-zinc-400">
            {backend.kind === "tauri"
              ? "Desktop core · engine in-process"
              : "Browser preview (mock bridge)"}
          </div>
        </div>
      </aside>

      <main className="flex min-w-0 flex-1">
        <div className="flex min-w-0 flex-1 flex-col">
        {view === "chat" && (
          <ChatView
            seedPrompt={chatSeed}
            onSeedConsumed={() => setChatSeed(null)}
            onShowSource={setCitation}
            onShowInspector={() => setView("inspector")}
          />
        )}
        {view !== "chat" && (
          <div className="min-h-0 flex-1 overflow-y-auto">
            {view === "documents" && <DocumentsView />}
            {view === "inspector" && (
              <InspectorView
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
                onDeletedAll={() => setSettings({ theme })}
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
