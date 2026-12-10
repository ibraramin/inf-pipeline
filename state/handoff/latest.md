# Session handoff — 2026-12-10 (Session 18, P4 closeout via (c))

## Objective

P4 closeout via (c) renegotiate, steps 1–5: (1) founder-authorized
NORTH-STAR.md:50 edit renegotiating ≥100 tok/s GPU decode from a
v1.0 gate to stretch; (2) ADR 0017 closing P4 on parity + VRAM
with failure #1 retained, not erased; (3) roadmap/BENCHMARKS/
CHANGELOG updates; (4) task gate + parallel review panel
(non-blocking accuracy fixes applied in the follow-up round);
(5) phase-2 state/handoff/activeContext updates. No code change,
no new measurements, no second gated perf attempt.

## Phase

**P4 CLOSED via (c) renegotiate (ADR 0017, Session 18).**
Parity + VRAM retained/pass; ≥100 tok/s renegotiated to
stretch; failure #1 (GPU decode median 4.80 tok/s vs ≥100 tok/s
@2k, first gated attempt) retained, not retroactively passed.
Working tree: `/home/shafin/Opencode/Inf-Pipeline-Fixed`.
Alignment audit counter 8 (was 7; not due). P5 next on CPU
evidence, with no ≥100 tok/s GPU claim.

## Decisions made

- **Pick (c) renegotiate** — founder-delegated orchestrator pick
  at the ADR 0016 gate (recorded in `state/session-state.json`,
  commit `a8aa62b`): three kernel structures miss decode-shaped
  lines, Naga 31 blocks the subgroup lever, attention alone
  (27.0 ms) busts the 10 ms/token budget, and P5–P10 (the v1.0
  product surface) remained untouched at Session 17 of ~18
  nominal (ADR 0017 decision 3).
- **NORTH-STAR.md:50 edit founder-authorized, orchestrator-applied**
  (founder-owned file; one-time authorization 2026-12-10 via the
  question tool, after two verified misses — agents normally
  never edit founder-owned NORTH-STAR): target cell now reads
  `stretch: ≥100 tok/s (not a v1.0 gate; ADR 0017)`.
- **Failure #1 retained** in ADR 0017 / roadmap / BENCHMARKS /
  CHANGELOG, verbatim in substance (`docs/parity/p4b-b-gate.md`):
  not erased, not retroactively passed. P4 closed on parity
  (BF16 GPU 0.999994, Q4_K_M GPU 0.998785, top-1 5/5, fallback
  stamped 0; per-layer ≥0.999076, `first_divergence: none`) +
  VRAM PASS (1541 MiB per-process < 2 GB @8192 KV cap).
- **(d) subgroup-capable native-Vulkan = DEFERRED STRETCH**
  (not dropped; revisit only if schedule recovers after P5–P9;
  needs founder-owned NORTH-STAR:32 wgpu-contract clarification).
  **(b3-2) attention rewrite rejected as insufficient alone.**
- **Panel round 1:** R1/R2 APPROVE_WITH_NOTES, Q1/Q2 APPROVED,
  zero blockers. Non-blocking accuracy fixes applied: provenance
  wording (founder-authorized, orchestrator-applied) in ADR 0017 /
  CHANGELOG / roadmap; ADR 0012 small-shape rates corrected to
  15.8–31.5 GB/s (Q4_K attn_q 15.8–20.6, Q5_K attn 18.4–31.5);
  BENCHMARKS contract-table ≥100 tok/s GPU cell gained
  "(stretch since ADR 0017)".

## Verification

| Claim | Command | Observed |
|---|---|---|
| NORTH-STAR:50 exact stretch cell | `sed -n '50p' docs/NORTH-STAR.md` | `stretch: ≥100 tok/s (not a v1.0 gate; ADR 0017)` in the target cell |
| Workspace task gate green (no cargo run by this drafting lane) | `cat /var/tmp/opencode/p4-closeout/task-gate.txt` (orchestrator-run gate; passed counts summed from its `test result` lines) | `task gate: OK (3 command(s))`, 143 passed total, fmt/clippy PASS |
| Review panel round 1 | parallel panel (≥2 reviewer + ≥2 requirements lanes) over the closeout diff | R1/R2 APPROVE_WITH_NOTES, Q1/Q2 APPROVED, zero blockers; non-blocking accuracy fixes applied; fresh confirmation lanes over final diff APPROVED/APPROVE_WITH_NOTES, zero blockers |
| Docs/state-only scope, no code change | `git status --short` / `git diff --stat` | Only docs/state files differ (CHANGELOG, BENCHMARKS, NORTH-STAR:50, roadmap, session-state, handoff, activeContext + new ADR 0017 untracked); no code/Cargo/parity/ADR 0001–0016 changes |
| session-state.json valid, counters/append-only | `python3 -m json.tool state/session-state.json` | exit 0; sessions_completed 18, sessions_since_alignment_audit 8; decisions/open_risks/next_actions/artifacts appended, no existing entries rewritten (diff adds lines only beyond the 4 scalar fields) |
| No stale provenance wording in the 4 closeout docs | `grep -c founder-applied docs/adr/0017-p4-closeout-renegotiate.md CHANGELOG.md docs/plans/0001-roadmap.md docs/BENCHMARKS.md` | 0 in all four |

Screenshot gate: N/A — no user-facing/visual surface changed
(docs/state only).

## Risks and blockers

- **TTFT@2k still unmeasured/unclaimed** for this engine
  (ADR 0017 consequences); P5 must not claim it or the GPU gate.
- (d) revisit needs the founder-owned NORTH-STAR:32 wgpu-contract
  clarification; until then native-Vulkan stays deferred stretch.
- Schedule re-estimate for P5–P10 still owed (nominal ~18-session
  estimate exhausted at Session 18 with P4 just closed).
- Carried: embedding fetch before P6; AVX-512/NEON hardware; DX12
  untested; GPU KV 8192 cap.

## Uncommitted files

- `docs/adr/0017-p4-closeout-renegotiate.md` (new, untracked),
  `docs/plans/0001-roadmap.md`, `docs/BENCHMARKS.md`,
  `CHANGELOG.md`, `docs/NORTH-STAR.md` (:50 founder-authorized
  orchestrator-applied edit), `state/session-state.json`,
  `state/handoff/latest.md`, `docs/activeContext.md`.
  Committed at EOL (see git log after this session).

## Next actions

1. P5 (server/integration) start on CPU evidence — must not claim
   the ≥100 tok/s GPU gate (ADR 0017); roadmap P5 section.
2. Fetch Qwen3-Embedding-0.6B before P6.
3. Schedule re-estimate for P5–P10.
4. TTFT@2k remains unmeasured — do not claim until measured.

## Signposts for the next session

- Plan: `docs/plans/0001-roadmap.md` → **P5** (P4 closeout note at
  end of P4 section); spec `docs/specs/0001-product-spec.md`
- Gates/ADR: `docs/adr/0017-p4-closeout-renegotiate.md`,
  `docs/parity/p4b-b-gate.md` (failure #1 retained),
  `docs/BENCHMARKS.md` → "P4 closeout via (c)" section
- Closeout commit: Session 18 EOL commit (see git log);
  previous commit `a8aa62b` (Session 17/18 pick record)
- Read first: `state/session-state.json`, this file,
  `docs/activeContext.md`
- Evidence: `/var/tmp/opencode/p4-closeout/task-gate.txt`
  (gate OK 3/3, 143 tests)
