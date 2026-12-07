# ADR 0002 — Rust engine, CPU SIMD + one portable wgpu GPU backend

- **Status:** accepted (2026-12-08)
- **Deciders:** founder, orchestrator
- **Supersedes:** nothing

## Context

The engine must run on the founder's laptop (Ryzen 7 6800HS, RTX 3050 Mobile
4 GB, Radeon 680M iGPU) and on visitors' hardware: Windows and Linux, NVIDIA,
AMD and Intel GPUs, with a CPU fallback. The showcase priority is engine depth
(custom quantized kernels, KV cache, hybrid attention, speculative decoding),
not chasing llama.cpp's CUDA throughput.

## Decision

- **Language:** Rust (edition 2021, MSRV 1.92).
- **CPU:** hand-written `std::arch` kernels — AVX2+FMA initially, AVX-512
  compiled with runtime dispatch, NEON behind `cfg` — plus a scalar reference
  path. `std::simd` is nightly-only and is not used.
- **GPU:** a single **wgpu 31.0.1** (pinned `=31.0.1`) compute backend covering
  Vulkan (Linux) and DX12 (Windows). No CUDA dependency in v1.0; CUDA is the
  written fallback if the Phase 4 gate fails.
- **Support crates:** `tokenizers` (Apache-2.0) for byte-level BPE with the Qwen
  pre-tokenizer; `axum` for the OpenAI-compatible API; `rusqlite` (bundled) for
  storage; `memmap2`, `half`, `bytemuck` in the engine.
- **Purity boundary:** the *inference math* (GGUF, quantization, kernels,
  attention/GDN, sampling) is ours; infrastructure crates are allowed where
  re-implementing them adds risk without portfolio value.

## Alternatives

1. **C++ + CUDA-first.** Best NVIDIA throughput credibility, but two GPU
   backends for Linux/Windows, heavier packaging, and no shared core with the
   Tauri app; excludes AMD/Intel GPU users.
2. **Rust + `cudarc` (CUDA only).** Simpler GPU code than wgpu and faster on the
   3050M, but narrows hardware reach and loses the "runs on anything" story.
3. **`std::simd`.** Still nightly-only (RFC 2948 tracking issue open); not
   shippable for a stable-toolchain project.

## Consequences

- Positive: one GPU code path for all vendors; shared Rust core with the app;
  static binaries; strong memory-safety story.
- Negative: wgpu API churn (pin exact versions; budget a migration per release);
  wgpu compute is slower than CUDA (planning numbers: 60–110 tok/s vs 180–220
  for 0.8B Q4 on the 3050M); GDN compute shaders are unproven in wgpu (llama.cpp
  has a Vulkan reference to port).
- Mitigation: Phase 4 gate on measured throughput/parity; fallback contract in
  `docs/ARCHITECTURE.md`; buffer-limit handling (adapter limits + suballocation,
  since a 0.5 GB weight file exceeds default 256 MiB buffers).

## Evidence

- wgpu 31.0.1 release notes / `Limits` / feature matrix (docs.rs, 2026-12-05)
- llama.cpp Vulkan GDN kernels (`ggml-vulkan.cpp`, `gated_delta_net.comp`)
- wgpu LLM throughput anchors: wgpu-llm (RTX 3090, TinyLlama-1.1B f16 ≈ 66 t/s);
  llama.cpp CUDA RTX 3050M (Qwen2.5-1.5B Q4_K_M ≈ 114 t/s)
