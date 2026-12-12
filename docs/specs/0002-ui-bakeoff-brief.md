# UI bake-off brief — Inf-Pipeline frontend, ground-up redo (shared facts)

Status: approved scope A (spec only) · Owner: orchestrator · 2026-12-12
Related: `docs/NORTH-STAR.md`, `docs/specs/0001-product-spec.md` §2–3,
`docs/plans/0001-roadmap.md` P7, `../Designing/skill-bakeoff/BRIEF.md` (pattern)

This document is deliberately minimal. It gives every variant the same true
facts and the same required anatomy — and nothing else. Colour, typography,
layout, density, shape, and motion are **not decided here**; they belong to
each variant's skill (or, for `default`, to the builder's default config).

## Context

- Inf-Pipeline has **no frontend yet** (P7 is future work). This is a
  ground-up redo/concept exercise, not a facelift: there is no existing UI
  to preserve. Builds are static prototypes for founder grading, not a
  wired Tauri app.
- Product (true facts only): fully local AI workspace; desktop app; works
  offline; no accounts, no cloud, no telemetry (`docs/NORTH-STAR.md`).
- Users: portfolio visitor (install, chat offline, cited answers over own
  documents), developer/reviewer (verify claims via gates), power user
  (import models, tune retrieval/sampling, themes, recipes)
  (`docs/specs/0001-product-spec.md` §1).

## Required anatomy (single app-window surface, same for every variant)

1. **App shell:** title/nav region + conversation list (history, new chat).
2. **Chat main area:** one user message; one assistant answer visibly
   *streaming*, with a collapsible thinking block (toggle present);
   message actions: stop, regenerate, edit/resend, copy.
3. **Composer:** text entry, model selector, thinking on/off toggle, send.
4. **Citation open state:** answer contains inline `[1]`/`[2]` citations and
   the source drawer/inspector is shown open once — highlighted quoted
   passage, source name, validity indicator. (Drawer vs inspector layout
   is the variant's choice.)
5. **One secondary screen** in the same build (variant picks exactly one,
   notes it in BUILDER-NOTES): Documents manager, Retrieval inspector,
   Settings, First-run wizard, or Model manager — true to spec §3.1
   feature names; no invented features.

States that must be visibly rendered: streaming, thinking, citation-open,
composer (incl. thinking toggle), plus one error or empty state of the
variant's choosing, labelled as such.

## Hard rules (every variant)

- Real facts as above. Sample chat text, document names, token counts, and
  scores are **illustrative placeholders** — never presented as measured
  results. No invented benchmarks, users, testimonials, prices, logos.
- Self-contained: `index.html` + CSS file(s) in the variant folder. No build
  step, no external requests except fonts if the skill demands them (note it).
- Works at 390px and 1440px, no horizontal overflow, visible focus,
  `prefers-reduced-motion` respected, text contrast AA.
- Screenshots: desktop 1440 + mobile 390 into `shots/` in the variant folder.
- BUILDER-NOTES.md (max ~40 lines): skill manual steps followed, variant
  decisions, secondary screen picked, gate results, known defects.
- Run the variant skill's own gate/check if it has one; report honestly.

## Variants (9) — founder grades all; no winner preselected

- `default` — our default config: no design skill loaded, builder defaults only.
- `frontend-design` — `../Designing/skill-bakeoff/vendor/anthropics-skills/skills/frontend-design/SKILL.md`
- `hallmark` — `../Designing/skill-bakeoff/vendor/hallmark/skills/hallmark/SKILL.md`
- `design-studio` — `../Designing/skill-bakeoff/vendor/design-studio/SKILL.md`
- `avoid-ai` — `../Designing/skill-bakeoff/vendor/avoid-ai-design/SKILL.md`
- `anti-slop` — `../Designing/skill-bakeoff/vendor/anti-slop/antislop.md`
- `taste` — `../Designing/skill-bakeoff/vendor/taste/skills/taste-skill/SKILL.md`
- `broom` — `../Designing/skill-bakeoff/vendor/broom/skills/broom/SKILL.md`
- `impeccable` — `../Designing/skill-bakeoff/vendor/impeccable/.agent/skills/impeccable/SKILL.md`

Builds (next burst, after this brief is approved): one folder per variant
under `design-bakeoff/<variant>/`, following the anatomy and hard rules
above, plus screenshots and a contact sheet for grading.
