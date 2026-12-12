import { backend } from "./bridge";

export type SaveTextExportResult =
  | { status: "saved"; path: string }
  | { status: "downloaded" }
  | { status: "cancelled" }
  | { status: "copied" };

function mimeFor(filename: string): string {
  const ext = filename.split(".").pop()?.toLowerCase();
  if (ext === "md") return "text/markdown";
  if (ext === "toml") return "text/toml";
  if (ext === "json") return "application/json";
  return "text/plain";
}

/** Save text to a user-chosen file (Tauri) or trigger a browser download.
 *  Tauri WebKitGTK: Blob+a.click() downloads are a no-op — use the fs plugin
 *  to write to the path the user picks in the save dialog. On any Tauri
 *  save error, fall back to clipboard (`copied`); if that also fails, throw
 *  a combined error. Browser/mock: Blob anchor download (`downloaded`). */
export async function saveTextExport(filename: string, text: string): Promise<SaveTextExportResult> {
  if (backend.kind === "tauri") {
    try {
      const [{ save }, { writeTextFile }] = await Promise.all([
        import("@tauri-apps/plugin-dialog"),
        import("@tauri-apps/plugin-fs"),
      ]);
      const ext = filename.split(".").pop()?.toLowerCase();
      const chosen = await save({
        defaultPath: filename,
        filters: ext ? [{ name: ext.toUpperCase(), extensions: [ext] }] : undefined,
      });
      if (!chosen) return { status: "cancelled" };
      await writeTextFile(chosen, text);
      return { status: "saved", path: chosen };
    } catch (e) {
      // File save unavailable (plugin/scope error): fall back to clipboard.
      try {
        await navigator.clipboard.writeText(text);
        return { status: "copied" };
      } catch (clipErr) {
        throw new Error(
          `${e instanceof Error ? e.message : String(e)}. Clipboard copy also failed: ${clipErr instanceof Error ? clipErr.message : String(clipErr)}`,
        );
      }
    }
  }
  // Mock/browser preview: Blob anchor download.
  const blob = new Blob([text], { type: mimeFor(filename) });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
  return { status: "downloaded" };
}
