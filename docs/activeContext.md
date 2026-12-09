# Active context

Updated: 2026-12-09 (Session 13, P4 a2 GEMV-rewrite spike done — milestone pass on mandatory tensors, gate not proven, founder pick a3/redesign/b/c pending)

## Current task

**P4 perf: a2 spike DONE (ADR 0011). P4 remains open on the perf
item only** (failure #1 stands; this spike was not a second gated
attempt). Work in `Inf-Pipeline-Fixed/` only.

## Recent decisions

- Founder picked option (a2) wgpu GEMV kernel-rewrite spike at the
  S13 approval gate; research-first lane ran before implementation
  (llama.cpp Vulkan superblock GEMV, wgpu 31 limits, 3050M peak
  192 GB/s). No CUDA toolkit on this machine (`nvcc` absent).
- gemv2 kernels (WG64, 16 threads/superblock, 8 rows/WG, SWAR
  decode; spike-only `matvec_gemv2`, production routing unchanged):
  batch **54.8–61.9 GB/s** embed Q6_K and **55.1–59.3 GB/s**
  attn_qkv Q5_K across 4 runs + per-dtype (current kernels 11.0–11.4 / 7.6–7.8),
  cosine 1.000000 — pre-stated ≥52 GB/s milestone PASS on both
  mandatory tensors. Bottleneck was kernel structure, not wgpu.
- Largest real Q4_K tensor: **48.29 GB/s** batch (below the line;
  Q4_K = 168,689,664 B/token, 32% of tensor bytes). Byte-weighted
  GEMV-only bound 9.30–9.87 ms/token ≈ **98.7–104.5 tok/s before**
  attention@2k/GDN/host time. ≥69 GB/s byte-weighted needed for a
  7.5 ms GEMV budget. 139 workspace tests PASS under
  `INF_REQUIRE_GPU=1`; fmt/clippy clean; task gate OK.

## In progress

- Nothing uncommitted except these EOL docs/state updates.

## Next

1. **Founder P4 perf pick (ADR 0011 §Consequences):** (a3) gemv2
   tuning round to ≤7.5 ms/token byte-weighted [orchestrator
   recommendation] vs device-resident redesign now vs (b) cudarc
   ADR+spike vs (c) renegotiate ≥100 tok/s @2k. Required before
   any second gated perf attempt or P5 GPU claim.
2. P5 (server/integration) on CPU evidence; fetch
   Qwen3-Embedding-0.6B before P6; AVX-512/NEON need hardware.
3. Schedule re-estimate for P5–P10 (audit follow-up, still owed;
   S13 of ~18 nominal).

## Blockers

- Perf path pick (above) blocks closing P4, not other work.
  Parity/VRAM from P4b-b unchanged (BF16 GPU 0.999994/5-5 strict,
  Q4_K_M GPU 0.998785/5-5, VRAM 1541 MiB PASS). Evidence:
  `/var/tmp/opencode/p4-a2-spike/`, `/var/tmp/opencode/p4b-b/evidence/`.
