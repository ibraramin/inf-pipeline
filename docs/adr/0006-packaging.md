# ADR 0006 — Packaging: offline bundle + small updater installer

- **Status:** accepted (2026-12-08); dual-artifact refinement approved by the founder in the Session 0 plan. The offline bundle remains the showcased download; the web installer exists for updates and small downloads.
- **Deciders:** founder, orchestrator
- **Supersedes:** nothing

## Context

The demo must work offline on a visitor's machine, install without a terminal,
and ship on Windows and Linux. The default model set is ~1.2 GB of weights. Tauri's
updater ships the whole installer per release, so a 1.3 GB bundle would make
every patch a 1.3 GB download; single-solid-block compression also slows builds
and trips antivirus scanners on first launch.

## Decision

Ship three artifacts per release:

| Artifact | Size (est.) | Purpose |
|---|---|---|
| Windows NSIS **offline** installer | ~1.4 GB | Demo/USB; bundles 0.8B + tokenizer + embedder; per-user install, no admin |
| Windows NSIS **web** installer | ~25 MB | **Updater target** and optional small download; fetches models on first run with SHA-256 verification and resume |
| Linux **.deb** (+ AppImage fallback) | ~1.4 GB / ~1.5 GB | deb declares `libwebkit2gtk-4.1` and installs the model data package; AppImage bundles webkit and weights for portability |

- Build Linux artifacts on **Ubuntu 22.04** (glibc floor), not `ubuntu-latest`.
- Model weights are staged outside the updater payload; the app verifies them at
  startup and offers a repair/download flow. Updates replace the app, not the
  weights.
- Versioned model manifest with SHA-256, size and license; first-run verifies
  and reports tampering instead of loading.
- Code signing: unsigned builds are documented (SmartScreen warning); the CI
  exposes `signCommand` hooks for Azure Artifact Signing / OV certificates.
  Sign executables, never the weight blob.
- Privacy: no telemetry, no analytics. The only **unsolicited/background**
  request is the optional update check (off by default, user-enabled); model
  downloads happen only when the user installs the web variant or explicitly
  requests an asset. Crash logs are local and opt-in to share.
- Updates are authenticated: the updater manifest is signed (Tauri updater /
  minisign) and verified before install; an unsigned or mismatched update is
  refused.
- Release CI: GitHub Actions matrix (`windows-latest`, `ubuntu-22.04`), artifact
  checksums, `--selftest` smoke runs, and a clean-VM install checklist
  (screenshots recorded in the handoff).

## Alternatives

1. **Bundle-only (one 1.4 GB installer).** Best offline story, worst update
   economics; rejected as the only artifact, kept as the demo artifact.
2. **Download-only.** Smallest installer, but first-run needs the network and
   weakens the "offline by design" claim.
3. **MSI.** WiX v3 build is Windows-only and adds no benefit over NSIS for a
   per-user install.
4. **AppImage only on Linux.** Bundles webkit (large, distro-fragile); the deb
   is the primary artifact with AppImage as fallback.

## Consequences

- Positive: demo works offline; updates stay small; weights are verifiable and
  replaceable independently.
- Negative: two Windows artifacts and a model-data package to maintain; larger
  release storage; Linux webkit compatibility testing.
- Guardrail: `scripts/smoke.sh` must pass on a clean Ubuntu container and a
  fresh Windows user profile before a release is declared done.

## Evidence

- Tauri 2 docs: NSIS default, `installMode: currentUser`; MSI Windows-only;
  AppImage bundles webkit (70+ MB); updater artifacts signed with minisign.
- HF release asset limit: 2 GB per file (GitHub Releases), so 1.4 GB is legal.
