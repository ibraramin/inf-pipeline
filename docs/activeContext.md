# Active context

Updated: 2026-12-09 (Session 9, P4a wgpu foundations done)

## Current task

**P4a — wgpu foundations: DONE** (`0a08206`, gate `docs/parity/p4a-gate.md`).
Backend trait + `WgpuBackend` (wgpu =31.0.1), slab weight upload, GPU KV,
WGSL GEMV (Q8_0/Q4_K/Q5_K/Q6_K/F32/BF16) + RMSNorm + partial RoPE,
`--backend` on CLI/dumper/parity.sh. Work happens in
`Inf-Pipeline-Fixed/` — the sibling `Inf-Pipeline/` is stale S1-partial.

## Recent decisions

- Founder-approved P4 split: P4a foundations now; attention/GDN/GEMM/
  GPU-prefill/per-layer dumps/perf+VRAM gates deferred to P4b (disclosed
  in `backend/mod.rs`, `parity.sh`, roadmap carve-out — not dropped).
- Only single-vector matvec routes via Backend. Unsupported dtypes and
  qwen3 prefill fall back to CPU **counted + logged** (`cpu_fallback_count`);
  flagship fallback count is 0 after Q5_K/BF16 shaders were added.
- Backend instance is single-model (composite cache key + invariant doc).
- Panel: round 1 all CHANGES_REQUESTED → fixes (cache key, reserve_kv
  ordering, binding/dispatch prevalidation, uncaptured-error drains,
  fallback labeling) → round 2 unanimous APPROVE/APPROVED + fresh APPROVE.

## In progress

- Nothing uncommitted except these EOL docs/state updates.

## Next

1. North-star alignment audit at session start (counter 9/10, due next).
2. P4b: attention + GDN recurrent kernels, chunked prefill (≤1e-4 item),
   RMSNorm/RoPE/KV engine wiring, GPU prefill GEMM, per-layer dumps.
3. P4b perf gate: ≥100 tok/s Q4_K_M @2k idle, VRAM <2 GB @8k (3050M);
   CUDA fallback decision if failed twice. P4a GPU speed is informative
   only (~13.8 tok/s).
4. Fetch Qwen3-Embedding-0.6B before P6; AVX-512/NEON need hardware.

## Blockers

- None for P4b planning. Parity evidence: BF16 GPU 0.999994/5-5 strict,
  Q4_K_M GPU 0.998880/4-5 (ADR 0009 floors), CPU bit-identical to P3.
  Artifacts: `/var/tmp/opencode/p4a/evidence/`,
  `/var/tmp/opencode/parity/qwen3.5-0.8b-{bf16,q4_k_m}-gpu-p4a-r3/`.
