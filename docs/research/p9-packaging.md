# P9 Packaging — research note (research-first gate)

> Written 2026-12-11 (Session 24) **before** any P9 UI/text change, per the
> founder's research-first gate. Sources: ADR 0006 (packaging), ROADMAP P9,
> NORTH-STAR v1.0 definition, ADR 0005/0007, the P8 customization research
> note (`docs/research/p8-customization.md`), and the current code/UI
> (`apps/desktop/src/components/FirstRun.tsx`, `state.rs` `list_models` /
> `verify_models`). This is spec/code-derived research, not user testing —
> labelled as such; no user-testing claim is made.

## Who reads what, and what they need

| Viewer | Question they bring | Best format |
|---|---|---|
| First-run installer user (offline NSIS/deb) | "Did everything arrive? Can I just open chat?" | One status line per bundled file (present ✓ / missing / damaged), one primary action. No sizes/hashes needed when healthy. |
| Web-installer user (app-only download, founder pick A) | "Why is it asking for the network? How big? Can I stop it?" | Explicit consent sentence *before* any download ("only when you press Download"), per-file size in GB, progress + Cancel, resume noted for interrupted downloads. |
| Repair-after-tamper/corruption user | "Which file is bad and what fixes it?" | Name the exact file, distinguish **missing** vs **damaged** (fingerprint mismatch), one Repair action. Never show raw hashes/paths as the primary message; details collapsible. |
| Release auditor / support | "Which artifacts, which checksums, does the smoke pass?" | Published `SHA256SUMS`, `--selftest` output lines, smoke log. Machine-readable, in the release notes — not in the GUI. |

Density rule carried from P8 research: the wizard stays at reading level
"quick checks, then chat"; hashes, absolute paths, and byte counts live in
the Model Manager / details, not the first screen.

## Findings from current code (defects P9 UI work must fix)

1. **FirstRun (`FirstRun.tsx`) already lists present/missing and has a
   Verify step**, backed by the real `verify_models` command
   (`list_models(true)`, SHA-256 vs `models/manifest.json`). Good skeleton —
   P9 extends it, does not replace it.
2. **No repair path exists.** Verify is disabled when any file is missing
   (`disabled={verifying || !allPresent}`), and missing files only get
   "chat will report exactly what is needed". For the web installer this is
   a dead end: the user must be able to download from inside the app
   (explicit action only, per ADR 0006 privacy rule).
3. **Missing vs damaged are conflated on screen.** `ModelDto.verified`
   distinguishes match/mismatch server-side, but the wizard only renders
   present/missing plus one "Verified…" line. A damaged (present but
   mismatched) file must be labelled differently from a missing one.
4. **"no network needed" is false for the web variant.** The wizard header
   says "Everything runs on this machine — no account, no network needed."
   True for the offline installer; false when models must be downloaded.
   Wording must become conditional on actual state (all present → offline
   claim stands; missing → download offer with consent sentence).
5. **Stale P9 promise in profile step:** "Stored now; per-device engine
   wiring lands with packaging (P9)." P8 recorded `profile` as stored-only
   by design (orphaned settings KV); the wizard text must not promise P9
   wiring that P9 does not claim. Reword to the honest stored-only tier.
6. **No progress/cancel surface** exists for long operations in the wizard;
   verify already runs async (`spawn_blocking`). Download must follow the
   same pattern: cancellable, per-file progress, error line kept visible.

## Implementation directives for the P9 UI increment

1. Extend `FirstRun` step 1/2: per-file status word is exactly one of
   `present` (not yet verified), `verified`, `damaged`, `missing`.
2. Add a **Download missing models** / **Repair damaged models** primary
   button shown only when a file is missing/damaged, preceded by the
   consent sentence: downloads happen only on this press, each file is
   checked against its pinned fingerprint, nothing is sent anywhere else.
3. Show `size` per file in GB (1 decimal) next to Download; show progress
   bar + percent + Cancel while running; a failed download keeps the error
   inline and offers Retry (resume where the backend supports it).
4. Verify button stays enabled when files are present-but-unverified
   (including damaged); disabled only while verifying/downloading or when
   a needed file is missing.
5. Header copy becomes state-conditional (directive 4 above); profile
   footnote reworded to stored-only honesty (directive 5).
6. No new jargon in the wizard: "fingerprint" is introduced once
   ("pinned fingerprint (SHA-256)") as the current copy does; raw hex
   hashes appear only in Model Manager details.
7. Mock bridge (browser preview) must implement the new commands with the
   same DTO shapes and be visibly labelled mock, per P8 practice.
8. Screenshot gate: native packaged-app screenshots of (a) all-present
   verified state, (b) missing-models download offer, (c) damaged-file
   repair state — saved under `/var/tmp/opencode/shots/p9-*.png` and
   vision-checked before the increment is declared done.

## Backend contract implied (for the P9a core lane)

- `verify_models` already returns per-file present/verified — reuse.
- New: `download_model(id)` (explicit user action only): fetch manifest
  `url`, stream to `<models_dir>/<file>.part`, support resume via HTTP
  Range on the `.part`, SHA-256 verify on completion, atomic rename into
  place; cancel flag honoured between chunks. Progress via the existing
  Channel/event pattern or return-then-poll — implementer's choice, but
  cancellable and resumable are required by ADR 0006 ("with SHA-256
  verification and resume").
- Repair = download_model for the damaged/missing file (overwrite via
  `.part` + rename only after hash matches; a mismatched download deletes
  the `.part` and reports failure — never installs unverified bytes).
