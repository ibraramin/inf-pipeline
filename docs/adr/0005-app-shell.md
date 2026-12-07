# ADR 0005 — Tauri 2 desktop shell with the engine in-process

- **Status:** accepted (2026-12-08)
- **Deciders:** founder, orchestrator
- **Supersedes:** nothing

## Context

The app must feel like a real desktop product, stay lightweight (the pitch is
"runs on your hardware"), and stream tokens at interactive latency. The UI needs
chat, document management, retrieval inspection, settings and customization.

## Decision

- **Shell:** Tauri 2 (Rust host, system webview). Windows uses WebView2
  (preinstalled on Win 10/11); Linux uses webkit2gtk-4.1 (declared by the .deb,
  bundled by the AppImage).
- **Frontend:** React + TypeScript + Vite + Tailwind CSS + shadcn/ui;
  `react-markdown` with syntax highlighting and KaTeX, virtualized message list,
  streaming via Tauri channels.
- **Engine placement:** in-process in the Tauri Rust core. No sidecar process,
  no localhost dependency for the app. The same engine is exposed headlessly by
  `inf-server` for automation and OpenAI-client compatibility.
- **IPC:** typed commands for request/response operations; channels for token
  streams, ingest progress and benchmark updates. Cancellation is a command that
  flips an engine-side flag.
- **Persistence:** `rusqlite` owned by the core (conversations, messages,
  documents, chunks, settings history). Not `tauri-plugin-sql`: the core needs
  the same database for retrieval and evaluation, and one owner avoids
  cross-process locking.
- **Security:** no remote content in the webview; CSP locked to local assets;
  file access only through explicit dialogs; model/document paths validated
  against the configured roots.
- **Quality gate:** every UI change captures and inspects screenshots of the
  running app (per the global screenshot rule); a manual checklist covers
  keyboard-only use, 1280×720 and 1920×1080, light/dark, and reduced motion.

## Alternatives

1. **Engine-served browser UI.** Simplest packaging, but loses native window
   behavior, file dialogs, tray/updater integration and the "product" feel the
   portfolio needs.
2. **Electron.** Familiar, but a 150–250 MB shell contradicts the lightweight
   pitch and adds a second runtime to ship and sign.
3. **`tauri-plugin-sql` for storage.** Convenient, but splits database ownership
   between the frontend and the retrieval core.

## Consequences

- Positive: ~10 MB shell, one Rust core, native installers and updater path.
- Negative: webview differences across OSes (test both); Linux webkit packaging
  constraints; Tauri API churn (pin minor versions and upgrade deliberately).
- Mitigation: keep business logic out of the webview; exercise the UI against
  the same commands in a headless test harness where possible.
