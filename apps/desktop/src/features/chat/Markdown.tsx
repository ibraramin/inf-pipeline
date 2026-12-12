import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

/** Markdown rendering. Code/link colours come from index.css
 *  (.markdown-body rules on hallmark tokens). ADR 0005: no remote content —
 *  links render as inert text with the href in the tooltip, never anchors. */
export function Markdown({ text }: { text: string }) {
  return (
    <div className="markdown-body text-sm leading-relaxed [&_pre]:overflow-x-auto [&_pre]:rounded-xl [&_pre]:p-3 [&_h1]:mt-3 [&_h1]:text-base [&_h1]:font-semibold [&_h2]:mt-3 [&_h2]:font-semibold [&_h3]:mt-2 [&_h3]:font-semibold [&_p]:my-1.5 [&_ul]:my-1.5 [&_ul]:list-disc [&_ul]:pl-5 [&_ol]:my-1.5 [&_ol]:list-decimal [&_ol]:pl-5">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          a: ({ href, children }) => (
            <span title={href} className="underline">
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
