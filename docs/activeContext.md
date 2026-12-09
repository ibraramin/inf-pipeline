# Active context

Updated: 2026-12-09 (Session 16, P4 comparator + (b2-wgpu) device spike KILL — founder pick (b3)/(c)/(b2-cuda) pending)

## Current task

**P4 perf: comparator DONE (ADR 0014), (b2-wgpu) device
spike DONE — KILL (ADR 0015). P4 remains open on the perf
item only** (failure #1 stands; spikes/comparator were not
gated attempts). Work in `Inf-Pipeline-Fixed/` only.

## Recent decisions

- Founder picked comparator-first at the ADR 0013 gate:
  pinned llama.cpp `5c28615` Vulkan build (separate
  `/var/tmp` tree, user-local headers, CPU build untouched)
  decodes the same GGUF at **140.95 tok/s tg128, 134.00
  tok/s @d2048** on the 3050M (CPU control 39.14) —
  plateau is kernel-structure-bound, not hardware-bound;
  (c) feasibility case withdrawn.
- Founder re-picked (b2-wgpu) spike-first. Decode-shaped
  device chain spike (one submit/token, persistent buffers,
  batched GDN 1 dispatch/layer, spike-only API + 2 shaders +
  example; production routing unchanged): **KILL both
  pre-stated lines in all 6 runs** — GEMV chain
  16.49–20.57 ms/token (25.2–31.5 GB/s; record ≤1.4 ms),
  GDN 5.52–6.07 + attention@2048 26.94–27.03 + norms/RoPE
  5.47–8.65 ms; projected 55.27–62.00 ms vs ≤10. Batch-tuned
  gemv2 does not transfer to single-token shapes.
  Correctness anchors incl. CPU `dot_row` ≥0.999991.
- Panel closed: R1/R2 APPROVE_WITH_NOTES + fresh
  APPROVE_WITH_NOTES; Q1/Q2 APPROVED after fixes
  (dot_row anchor, record split, printed margins,
  doc(hidden), per-chain act scratch, deferred KV len).
  Gate OK 3/3, 141 tests.

## In progress

- Nothing uncommitted except these EOL docs/state updates
  (committed at session close; see git log).

## Next

1. **Founder P4 perf next pick (ADR 0015 §Consequences):**
   (b3) single-token-shaped WGSL kernel spike vs
   (c) renegotiate ≥100 tok/s @2k (schedule grounds) vs
   (b2-cuda). Required before any second gated attempt
   or P5 GPU claim.
2. P5 (server/integration) on CPU evidence; fetch
   Qwen3-Embedding-0.6B before P6; AVX-512/NEON need hardware.
3. Schedule re-estimate for P5–P10 (audit follow-up, still
   owed; S16 of ~18 nominal).

## Blockers

- Perf path pick (above) blocks closing P4, not other work.
  Parity/VRAM from P4b-b unchanged (BF16 GPU 0.999994/5-5
  strict, Q4_K_M GPU 0.998785/5-5, VRAM 1541 MiB PASS).
  Evidence: `/var/tmp/opencode/p4-comparator/`,
  `/var/tmp/opencode/p4-device-spike/`,
  `/var/tmp/opencode/llama.cpp/build-vulkan/`.
