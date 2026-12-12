import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

export function Markdown({ text }: { text: string }) {
  return (
    <div className="markdown-body text-sm leading-relaxed [&_code]:rounded [&_code]:bg-cyan-100 [&_code]:px-1 [&_code]:py-0.5 [&_code]:text-[0.85em] dark:[&_code]:bg-cyan-950 [&_pre]:overflow-x-auto [&_pre]:rounded-xl [&_pre]:bg-[#0a1626] [&_pre]:p-3 [&_pre_code]:bg-transparent [&_pre_code]:p-0 [&_pre_code]:text-cyan-50 [&_a]:font-medium [&_a]:text-cyan-700 [&_a]:underline dark:[&_a]:text-cyan-300 [&_h1]:mt-3 [&_h1]:text-base [&_h1]:font-semibold [&_h2]:mt-3 [&_h2]:font-semibold [&_h3]:mt-2 [&_h3]:font-semibold [&_p]:my-1.5 [&_ul]:my-1.5 [&_ul]:list-disc [&_ul]:pl-5 [&_ol]:my-1.5 [&_ol]:list-decimal [&_ol]:pl-5">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          // ADR 0005: no remote content in the webview. Links in documents
          // and model output render as inert text (href in the tooltip),
          // never as navigable anchors.
          a: ({ href, children }) => (
            <span title={href} className="text-cyan-700 underline dark:text-cyan-300">
              {children}
            </span>
          ),
        }}
      >
        {text}
      </ReactMarkdown>
    </div>
  );
}
