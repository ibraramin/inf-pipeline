# Active context

Updated: 2026-12-09 (Session 10, P4b-a done; Session 10 ran inside the Session 9 session per founder instruction)

## Current task

**P4b-a — GPU attention + GDN decode: DONE** (`b0abd9e`, gate
`docs/parity/p4b-a-gate.md`). Attention-decode + GDN delta WGSL behind
`KvStore`/`GdnStore`; big norms/RoPE/GPU-KV wired in qwen35 + qwen3 decode.
Work in `Inf-Pipeline-Fixed/` only.

## Recent decisions

- Errors propagate on wired paths; only counted fallbacks are
  unsupported-dtype matvecs + qwen3 prefill `matvec_multi`. GDN mismatch
  protection is dev-time tolerance gates, not runtime detection.
- GDN reset zeroes unconditionally, then surfaces pending errors into a
  sticky session poison (`gpu_init_error`, never cleared by `reset()`).
- GPU KV sessions capped at 8192 positions; qwen3 prefill→decode syncs
  host KV rows into the GPU store before decode.
- Panel round 2 unanimous APPROVED (R1/R2/Q1/Q2/fresh) after fixing
  qwen3 `ffn_norm` routing + GDN reset stale-state + evidence persistence.

## In progress

- Nothing uncommitted except these EOL docs/state updates.

## Next

1. **North-star alignment audit at Session 11 start** (counter 10/10 due).
2. P4b-b: chunked GDN prefill (≤1e-4 item still open), GEMM/GPU prefill,
   per-layer dumps (INFL v2).
3. P4b-b perf gate: ≥100 tok/s Q4_K_M @2k idle, VRAM <2 GB @8k (3050M);
   P4b-a GPU is ~5 tok/s informative-only. CUDA decision if failed twice.
4. Fetch Qwen3-Embedding-0.6B before P6; AVX-512/NEON need hardware.

## Blockers

- None blocking P4b-b planning. Parity: BF16 GPU 0.999994/5-5 strict,
  Q4_K_M GPU 0.998785/5-5, CPU bit-identical to P3. Evidence:
  `/var/tmp/opencode/p4b/evidence/`,
  `/var/tmp/opencode/parity/qwen3.5-0.8b-{bf16,q4_k_m}-gpu-p4b*/`.
