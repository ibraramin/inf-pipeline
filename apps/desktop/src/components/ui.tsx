import type { ButtonHTMLAttributes, ReactNode } from "react";

/** Minerva logomark: flat ink squircle with a paper "M" and teal owl eyes.
 *  Hallmark port: no gradient — ink field, accent signal only. */
export function MinervaMark({ size = 34 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 48 48" role="img" aria-label="Minerva" className="shrink-0">
      <rect x="2" y="2" width="44" height="44" rx="13" fill="var(--min-text)" />
      <path
        d="M11 34V15l7 9 6-8 6 8 7-9v19"
        fill="none"
        stroke="var(--min-bg)"
        strokeWidth="4"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx="18" cy="29" r="2.4" fill="var(--min-accent)" />
      <circle cx="30" cy="29" r="2.4" fill="var(--min-accent)" />
    </svg>
  );
}

interface BtnProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: "primary" | "quiet";
  /** 12px squircle — reserved for the sidebar New chat button only. */
  squircle?: boolean;
  children: ReactNode;
}

export function Btn({ variant = "quiet", squircle, className = "", style, children, ...rest }: BtnProps) {
  return (
    <button
      {...rest}
      className={`${variant === "primary" ? "min-btn-primary" : "min-btn-ghost"} inline-flex items-center justify-center gap-1.5 ${className}`}
      style={squircle ? { borderRadius: 12, ...style } : style}
    >
      {children}
    </button>
  );
}

/** Hallmark tag: quiet paper-3 pill, or accent-soft for verified/open states. */
export function Tag({ tone = "plain", children }: { tone?: "plain" | "accent"; children: ReactNode }) {
  return (
    <span
      className="inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-semibold"
      style={
        tone === "accent"
          ? { background: "var(--min-accent-soft)", color: "var(--min-accent-soft-ink)" }
          : { background: "var(--min-elevated)", color: "var(--min-text-2)" }
      }
    >
      {children}
    </span>
  );
}

/** Ruled section card (hallmark: hairline border, 12px radius, flat). */
export function Card({ title, children }: { title?: string; children: ReactNode }) {
  return (
    <section className="min-card p-5">
      {title && <h3 className="font-display text-base font-bold">{title}</h3>}
      {children}
    </section>
  );
}

export function Field({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
  return (
    <label className="block text-xs font-semibold" style={{ color: "var(--min-text-2)" }}>
      {label}
      {children}
      {hint && (
        <span className="mt-1 block text-xs font-normal" style={{ color: "var(--min-text-3)" }}>
          {hint}
        </span>
      )}
    </label>
  );
}

export function KeyHint({ children }: { children: ReactNode }) {
  return (
    <kbd
      className="rounded-md px-1.5 py-0.5 text-[10px]"
      style={{ background: "var(--min-elevated)", color: "var(--min-text-3)" }}
    >
      {children}
    </kbd>
  );
}
