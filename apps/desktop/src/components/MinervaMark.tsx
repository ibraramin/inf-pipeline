/** Minerva logomark: an owl-eyed "M" cut into a cyan rounded square.
 *  Pure SVG so it stays crisp at every size and needs no asset files. */
export function MinervaMark({ size = 34 }: { size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 48 48"
      role="img"
      aria-label="Minerva"
      className="shrink-0"
    >
      <defs>
        <linearGradient id="minerva-g" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor="#67e8f9" />
          <stop offset="55%" stopColor="#22d3ee" />
          <stop offset="100%" stopColor="#0891b2" />
        </linearGradient>
      </defs>
      <rect x="2" y="2" width="44" height="44" rx="13" fill="url(#minerva-g)" />
      <path
        d="M11 34V15l7 9 6-8 6 8 7-9v19"
        fill="none"
        stroke="#04222e"
        strokeWidth="4"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx="18" cy="29" r="2.4" fill="#04222e" />
      <circle cx="30" cy="29" r="2.4" fill="#04222e" />
    </svg>
  );
}
