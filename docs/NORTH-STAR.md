# North Star — Inf-Pipeline

> **Status: approved by the founder (2026-12-08).** This file is founder-owned:
> agents read it and may propose edits, but never rewrite it. Changes require the
> founder. `state/session-state.json` points here via `north_star_ref`.

## Goal

Ship **Inf-Pipeline**: a fully local AI workspace that demonstrates the entire
LLM pipeline built from scratch — a Rust inference engine for current-generation
small models running on CPU and GPU, a citation-grounded RAG pipeline, a
polished desktop chat application, and one-click Windows/Linux installers — with
every claim backed by a reproducible parity, benchmark or evaluation gate.

## What "done" means (v1.0)

A visitor downloads an offline installer per OS (with a small web installer as
the update channel), installs without a terminal, and within five minutes is
chatting with a current-generation model on their own hardware, grounding answers
in their own documents with verifiable citations, and can inspect, tune and
extend the whole stack — offline.

## Non-goals

- No hosted/cloud inference, accounts, or telemetry.
- No training or fine-tuning; inference and retrieval only.
- No multi-user server or tenancy; single-user desktop is the product.
- No mobile, web deployment, or browser-only build.
- No arbitrary model zoo: Qwen3/Qwen3.5 family plus the embedding/reranker
  models named in `models/manifest.json`.
- No vision/audio input in v1.0 (stretch only; the text path ships first).
- No CUDA-only backend: one portable GPU path (wgpu) is the contract.

## Current stage

**Phase 0 — research, specification, roadmap, scaffold.** Implementation starts
in Phase 1 (engine foundation). The roadmap, gates and decision records land
before code on purpose: this project sells evidence, not demos.

## Success metrics

Targets are directional until the Phase 1–2 baselines exist; each is measured by
the named gate and reported with provenance (hardware, quantization, context,
seed).

| Area | Metric | Target | Gate |
|---|---|---|---|
| Correctness | Logit parity vs pinned llama.cpp (Qwen3.5-0.8B, CPU and GPU, BF16 and Q4_K_M) | mean cosine ≥ 0.999; top-1 ≥ 4/5 prompts | `scripts/parity.sh` |
| Correctness | Tokenizer differential vs llama.cpp | 100% exact on the fuzz corpus (200+ strings) | `scripts/parity.sh` |
| Performance | Decode throughput, RTX 3050 Mobile 4 GB, Q4_K_M, 2k ctx | stretch: ≥100 tok/s (not a v1.0 gate; ADR 0017) | `scripts/bench.sh` |
| Performance | Decode throughput, CPU 16 threads AVX2, Q4_K_M | ≥ 30 tok/s | `scripts/bench.sh` |
| Performance | TTFT at 2k context, GPU | stretch: < 1 s (not a v1.0 gate; measured 426.343 s Session 20) | `scripts/bench.sh` |
| Memory | VRAM at 8k context | < 2 GB | `scripts/bench.sh` |
| RAG | recall@5 on the committed golden set | ≥ 0.85 | `inf eval` |
| RAG | Citation validity (quotes verified against retrieved text) | ≥ 0.95 | `inf eval` |
| RAG | Faithfulness (claim-level, 4B judge) | ≥ 0.85 | `inf eval` |
| RAG | Abstention on unanswerable questions | ≥ 0.80 | `inf eval` |
| Product | Clean install to first answer | < 5 minutes | `scripts/smoke.sh` |
| Product | Cold start to interactive UI | < 3 seconds | smoke checklist |
| Engineering | CI green on every push; parity + falsification + eval gates runnable in one command | 100% | CI |

## Constraints

- **Hardware:** development and primary benchmark machine is the founder's
  laptop — Ryzen 7 6800HS (8C/16T, AVX2), 16 GB RAM, RTX 3050 Mobile (4 GB,
  Vulkan/DX12), Radeon 680M iGPU. Everything must run on 4 GB of VRAM.
- **Time:** focused sessions (≈35 at the Session 20 planning
  midpoint, S0–S35+; P6–P10 re-estimated 13–17 sessions),
  sized by the roadmap.
- **Licensing:** MIT/Apache-2.0 only for code and weights; no copyleft assets in
  the shipped app (no MuPDF, no AGPL tooling).
- **Offline:** no network required after install; no telemetry, ever.
- **Evidence:** no completion claim without a command and an observed result.
