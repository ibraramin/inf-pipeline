# Active context

Updated: 2026-12-09 (Session 11, P4b-b code landed; perf gate NOT met — founder decision pending)

## Current task

**P4b-b: code DONE, P4 perf item OPEN** (`3267b22` + `216982e` +
`c05b9e5`; audit `0699d0d` first; gate `docs/parity/p4b-b-gate.md`).
Work in `Inf-Pipeline-Fixed/` only.

## Recent decisions

- Alignment audit at S11 start (counter 10 due): no phase
  retired/reprioritised; founder wording flags recorded;
  counter reset, EOL now 1.
- Chunked GDN prefill is CPU-wired (chunk-64 triangular solve,
  f64); GPU sessions stay recurrent. Equivalence within
  `1e-4 · max(1, max|ref|)` on outputs + state.
- GPU GEMM = batched-token WGSL over the six GEMV shaders for
  qwen3 `matvec_multi` projections (fallback stamped 0);
  qwen3 prefill attention/norms/RoPE still host; `embed()`
  surfaces `gpu_init_error` via an internal session.
- Per-layer dumps: trace hooks + INFL v2 + `dump_layers` +
  `compare_layers.py`; CPU↔GPU no divergence at 0.999.
- `parity.sh` stamps `cpu_fallback_matvecs` (numbered line;
  `unknown` if fallback lines lack a count — never silent 0).
- Panel closed: all lanes APPROVE/APPROVED after fixes.

## In progress

- Nothing uncommitted except these EOL docs/state updates.

## Next

1. **Founder P4 perf decision (ADR):** wgpu sync-removal
   redesign vs cudarc fallback vs renegotiate. GPU decode
   median 4.80 tok/s vs ≥100 @2k = first gated failure (VRAM
   PASS at 1541 MiB). Required before P5 GPU claims or any
   second perf attempt.
2. P5 (server/integration) on CPU evidence; fetch
   Qwen3-Embedding-0.6B before P6; AVX-512/NEON need hardware.
3. Schedule re-estimate for P5–P10 (audit follow-up).

## Blockers

- Perf decision (above) blocks closing P4, not other work.
  Parity: BF16 GPU 0.999994/5-5 strict, Q4_K_M GPU
  0.998785/5-5, CPU (chunked) 0.998923/5-5, Qwen3 GPU
  (GEMM) 0.996688/5-5 — all PASS with fallback stamped 0.
  Evidence: `/var/tmp/opencode/p4b-b/evidence/`,
  `/var/tmp/opencode/parity/*p4bb*/`.
