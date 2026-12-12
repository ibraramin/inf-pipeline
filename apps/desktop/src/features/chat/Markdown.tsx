import type { CSSProperties } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

const MONO = 'var(--font-mono, ui-monospace, "SF Mono", Menlo, Consolas, monospace)';
const INK = "var(--ink, #191c21)";
const MUTED = "var(--muted-strong, var(--muted, #59616a))";
const SUNKEN = "var(--sunken, #f6f7f9)";
const LINE = "var(--line, #d8dade)";

const bodyStyle: CSSProperties = { fontSize: 17, lineHeight: 1.55, color: INK };
const codeStyle: CSSProperties = {
  fontFamily: MONO,
  fontSize: "0.85em",
  background: SUNKEN,
  border: `1px solid ${LINE}`,
  borderRadius: 6,
  padding: "0.1em 0.35em",
};
const preStyle: CSSProperties = {
  fontFamily: MONO,
  fontSize: 13,
  lineHeight: 1.5,
  background: SUNKEN,
  border: `1px solid ${LINE}`,
  borderRadius: 10,
  padding: 16,
  overflowX: "auto",
};
const linkStyle: CSSProperties = {
  color: INK,
  textDecoration: "underline",
  textUnderlineOffset: 3,
  cursor: "default",
};

/** Markdown rendering (ADR 0005): no remote content — links are inert
 *  (not anchors), href kept only as tooltip text. Broom text styles:
 *  answers inherit 17px; code is mono on sunken. */
export function Markdown({ text }: { text: string }) {
  return (
    <div className="markdown-body broom-markdown" style={bodyStyle}>
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          a: ({ href, children }) => (
            <span
              title={href}
              style={linkStyle}
              onClick={(e) => e.preventDefault()}
            >
              {children}
            </span>
          ),
          code: ({ className, children }) =>
            className ? <code className={className}>{children}</code> : <code style={codeStyle}>{children}</code>,
          pre: ({ children }) => <pre style={preStyle}>{children}</pre>,
          p: ({ children }) => <p style={{ margin: "0 0 12px" }}>{children}</p>,
          h1: ({ children }) => (
            <h1 style={{ fontSize: 22, lineHeight: 1.3, margin: "20px 0 8px" }}>{children}</h1>
          ),
          h2: ({ children }) => (
            <h2 style={{ fontSize: 19, lineHeight: 1.35, margin: "18px 0 8px" }}>{children}</h2>
          ),
          h3: ({ children }) => (
            <h3 style={{ fontSize: 17, lineHeight: 1.4, margin: "16px 0 6px" }}>{children}</h3>
          ),
          ul: ({ children }) => (
            <ul style={{ margin: "0 0 12px", paddingLeft: 24, listStyle: "disc" }}>{children}</ul>
          ),
          ol: ({ children }) => (
            <ol style={{ margin: "0 0 12px", paddingLeft: 24, listStyle: "decimal" }}>{children}</ol>
          ),
          li: ({ children }) => <li style={{ marginBottom: 4 }}>{children}</li>,
          blockquote: ({ children }) => (
            <blockquote
              style={{
                margin: "0 0 12px",
                paddingLeft: 16,
                borderLeft: `2px solid ${LINE}`,
                color: MUTED,
              }}
            >
              {children}
            </blockquote>
          ),
          table: ({ children }) => (
            <table style={{ borderCollapse: "collapse", margin: "0 0 12px", fontSize: 15 }}>{children}</table>
          ),
          th: ({ children }) => (
            <th style={{ border: `1px solid ${LINE}`, padding: "6px 10px", textAlign: "left", background: SUNKEN }}>
              {children}
            </th>
          ),
          td: ({ children }) => (
            <td style={{ border: `1px solid ${LINE}`, padding: "6px 10px" }}>{children}</td>
          ),
          hr: () => <hr style={{ border: "none", borderTop: `1px solid ${LINE}`, margin: "16px 0" }} />,
        }}
      >
        {text}
      </ReactMarkdown>
    </div>
  );
}
