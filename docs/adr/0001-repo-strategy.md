# ADR 0001 — New monorepo, reusing tiny-infer under MIT

- **Status:** accepted (2026-12-08)
- **Deciders:** founder (Ibrar Amin), orchestrator
- **Supersedes:** nothing

## Context

`tiny-infer` is a 3.8k-LOC, MIT-licensed, from-scratch CPU engine (Qwen2.5-0.5B,
GGUF, AVX2, SSE server, parity harness). The new project is a full local AI
pipeline: engine + RAG + desktop app + installers + customization. The engine is
the portfolio centerpiece and must evolve well beyond tiny-infer's scope
(Qwen3/Qwen3.5, quantized kernels, GPU, embeddings, MTP).

## Decision

Create a **new repository** (`Inf-Pipeline`) as a Cargo workspace. Port
tiny-infer's reusable seams into `crates/engine` — GGUF parser structure,
parity harness design, SSE framing, sampling — under the MIT notice, with a
per-file origin header and `THIRD-PARTY.md` attribution. Keep tiny-infer as the
published v0.1 ancestor rather than mutating its narrative.

## Alternatives

1. **Fork tiny-infer in place and grow it.** Preserves stars/history, but the
   Qwen2.5-only README, release notes and scope become misleading; the product
   needs workspace crates, a Tauri app and packaging that do not belong in the
   v0.1 artifact.
2. **Clean-room rewrite.** Best purity story, but wastes a proven parser,
   bounds-checking discipline and a parity harness that is already better than
   most portfolio projects; costs 1–2 sessions for no quality gain.

## Consequences

- Positive: faster start, honest lineage ("v0.1 proved parity; v1.0 builds the
  pipeline"), and the audit/PR trail demonstrates engineering maturity.
- Negative: two repositories to keep coherent; attribution headers required on
  derived files; reviewers must distinguish inherited defects from new ones
  (the 2026-12 audit is the reference).
- Neutral: tiny-infer's `byte-bpe` tokenizer and dequantize-to-f32 weight path
  are **not** reused; both are replaced for correctness/performance reasons
  (audit F3–F8).

## Evidence

- `https://github.com/ibraramin/tiny-infer` (MIT, v0.1.0)
- Audit report: `docs/RESEARCH.md` §1 and
  `https://github.com/ibraramin/tiny-infer/pull/2`
