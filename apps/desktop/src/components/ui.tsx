import type { ButtonHTMLAttributes, ReactNode } from "react";

/** Broom wordmark: mono text, no logomark SVG. `size` retained for call-site compatibility. */
export function MinervaMark({ size = 34 }: { size?: number }) {
  return (
    <span
      role="img"
      aria-label="Minerva"
      className="wordmark shrink-0 font-mono"
      style={{ fontSize: Math.max(11, Math.round(size * 0.45)), lineHeight: 1 }}
    >
      Minerva
    </span>
  );
}

interface BtnProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: "primary" | "quiet";
  /** r10 control radius, auto width, start-aligned — sidebar New chat only. */
  squircle?: boolean;
  children: ReactNode;
}

export function Btn({ variant = "quiet", squircle, className = "", style, children, ...rest }: BtnProps) {
  return (
    <button
      {...rest}
      className={`btn ${variant === "primary" ? "btn-primary" : "btn-ghost"} inline-flex items-center justify-center gap-1.5 ${className}`}
      style={squircle ? { borderRadius: "var(--radius-control, 10px)", width: "auto", justifySelf: "start", ...style } : style}
    >
      {children}
    </button>
  );
}

/** Broom tag: r6 chip (no pills); accent tone is a valid/verified badge. */
export function Tag({ tone = "plain", children }: { tone?: "plain" | "accent"; children: ReactNode }) {
  return (
    <span className={tone === "accent" ? "tag-chip valid-badge" : "tag-chip"} style={{ borderRadius: 6 }}>
      {children}
    </span>
  );
}

/** Flat Broom card: hairline border, no pill radii. */
export function Card({ title, children }: { title?: string; children: ReactNode }) {
  return (
    <section className="card p-5">
      {title && <h3 className="card-title font-mono text-base font-bold">{title}</h3>}
      {children}
    </section>
  );
}

export function Field({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
  return (
    <label className="field block text-xs font-semibold">
      {label}
      {children}
      {hint && <span className="field-hint mt-1 block text-xs font-normal">{hint}</span>}
    </label>
  );
}

export function KeyHint({ children }: { children: ReactNode }) {
  return <kbd className="kbd key-hint">{children}</kbd>;
}
