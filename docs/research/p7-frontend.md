# P7 frontend research — viewer types, format, density, jargon

Owner: orchestrator · 2026-12-11 · Gate: research-first (AGENTS.md L4) — written
before any P7 UI/text code. Sources: `docs/specs/0001-product-spec.md` §1/§5/§6,
ADR 0005, ADR 0019. No external survey was run; findings derive from the
product spec's own user jobs and UX principles (local-first/honest,
transparent, reversible, fast-feeling, keyboard-first). Honesty note: this is
spec-derived research, not user testing — revisit after first-run feedback.

## Viewer types and what each surface owes them

| Viewer | Job (spec §1) | what they bring | format / density / jargon owed |
|---|---|---|---|
| Portfolio visitor | Install in minutes, chat offline, cited answers over own docs, grasp why it is impressive | No context on quantisation/retrieval terms; ~2 min attention | Low density. Plain words first ("your documents", "checked quote"), numbers only when measured. One obvious primary action per view. |
| Developer / reviewer | Read code, run gates, verify claims, inspect architecture and honest numbers | CLI-fluent; distrusts unlabelled estimates | High density available on demand (inspector). Every score labelled with its source (FTS rank, dense cosine, RRF, rerank), timings in ms/s with the measured/estimated distinction. |
| Power user | Import models, tune retrieval/sampling, themes, recipes, headless API | Knows TOK/s, top-k, MMR | Compact, shortcut-driven. Controls grouped by effect; advanced knobs one disclosure away, never hidden behind marketing copy. |

## Per-surface decisions (binding on P7 implementation)

- **Chat:** conversation-first, generous line length (max-w-3xl), streaming
  text with a visible thinking disclosure collapsed by default ("Reasoning"
  — visitor word; the block itself keeps the model's own text verbatim).
  Token/timing stats as a quiet footer line ("12.4 tok/s · 38 tokens ·
  measured"), never a dashboard. Stop is always visible while streaming.
- **Citations / source drawer:** inline `[n]` chips; hover is a preview,
  click opens the drawer with the *validated verbatim quote* highlighted in
  the exact passage and a "quote found in source" badge — spec §4 requires
  the quote be mechanically found; the badge must never render for an
  unvalidated claim. Abstention is a first-class state with the reason in
  plain words ("No documents match closely enough"), not an error tone.
- **Documents:** list-first, one row per document (title, format, chunks,
  enabled switch, delete). File picker filtered to Markdown/Text/HTML with
  a visible note: "PDF and DOCX arrive after P7 (ADR 0019)" — never offer
  formats the pipeline cannot ingest. Ingest progress as parse→chunk→embed
  steps with chunk counts, not a spinner.
- **Retrieval inspector:** developer density (table of hits: chunk,
  breadcrumb, FTS rank, dense rank+cosine, RRF score, rerank score if any),
  reached only on demand from a chat answer ("Show what the model saw").
  Visitor never lands here by default.
- **Settings / first run:** first run is a checklist, not a tour: models
  found/verified (SHA-256 wording for developer, "verified" for visitor,
  both shown), profile choice (CPU / GPU / balanced) in plain words with
  the measured consequence. Settings bind only to controls that persist;
  anything not yet wired (P8 config) is absent, not stubbed.
- **Jargon rule:** first use of a term carries a short gloss in the same
  view ("reranking — a second pass that re-orders the best matches");
  subsequent uses may stand alone. No term is used as decoration.

## Accessibility / layout constraints (from roadmap P7 gate)

Keyboard-only completion of every primary flow; visible focus; reduced
motion respected (streaming still updates text, no animated shimmer);
light and dark both first-class; 1280×720 must keep chat + composer +
source drawer reachable (drawer overlays, composer pinned).
