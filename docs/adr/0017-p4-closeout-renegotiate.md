# ADR 0017 — P4 closeout via (c) renegotiate (founder-delegated)

Status: accepted 2026-12-10 (Session 18). Founder-delegated
orchestrator pick (c) renegotiate at the ADR 0016 gate
(recorded in `state/session-state.json`, commit `a8aa62b`);
`docs/NORTH-STAR.md:50` is founder-authorized,
orchestrator-applied (founder-owned file; one-time
authorization 2026-12-10) so its target cell reads exactly
`stretch: ≥100 tok/s (not a v1.0 gate; ADR 0017)` — the metric
row and its `scripts/bench.sh` reference stay informational.

Context: P4's first gated perf attempt failed (`docs/parity/
p4b-b-gate.md`: GPU decode median 4.80 tok/s vs ≥100 tok/s @2k,
first gated attempt). ADR 0009 set the precedent for closing a
phase by disposition when the gate as written is not met on
disclosed items; this ADR applies the same form to P4. Failure
#1 is **retained verbatim in substance**: it is not erased and
not retroactively passed. P4 closes on its parity + VRAM items;
the ≥100 tok/s GPU decode item is renegotiated from a v1.0 gate
to a stretch target. No second gated perf attempt was made.

## Decisions

1. **Failure #1 retained.** The P4b-b record stands as written:
   RTX 3050M, `--backend wgpu`, Qwen3.5-0.8B Q4_K_M, seed 42,
   three repeats 4.86 / 3.73 / 4.80 tok/s, **median 4.80 tok/s**
   vs the ≥100 tok/s @2k gate (`docs/parity/p4b-b-gate.md`),
   first gated attempt (P4a/P4b-a numbers were
   informative-only). Failure #1 is neither erased nor
   retroactively passed by this closeout; the renegotiation
   changes the target's status for v1.0, not the historical
   result. The disclosed caveat also stands: those were
   25-token-prompt 128-token runs, not a 2k-context run, so the
   median is an upper-bound-style measurement for the @2k
   figure, not a substitute measurement of it.
2. **P4 closed on parity + VRAM.** Parity vs pinned llama.cpp
   `5c28615` (`docs/parity/p4b-b-gate.md`): Qwen3.5 BF16 GPU
   min final-position cosine **0.999994** (0.999 strict floor,
   top-1 5/5, fallback stamped 0); Qwen3.5 Q4_K_M GPU
   **0.998785** (0.99 ADR 0009 floor, top-1 5/5, fallback 0);
   Qwen3.5 Q4_K_M CPU (batched chunked prefill) **0.998923**
   (top-1 5/5); Qwen3-0.6B Q4_K_M GPU **0.996688** (top-1 5/5,
   fallback stamped 0). Per-layer dumps: all 24 layers cosine
   ≥ 0.999076 at the 0.999 floor, `first_divergence: none`.
   VRAM PASS: per-process `used_gpu_memory` **1541 MiB**
   (whole-GPU 1556 MiB) < 2 GB, with GPU KV reserved at the
   8192-position cap.
3. **Perf item renegotiated to stretch.** The ≥100 tok/s GPU
   decode target moves from a v1.0 gate to a stretch target
   (`stretch: ≥100 tok/s (not a v1.0 gate; ADR 0017)`,
   founder-authorized NORTH-STAR.md:50 edit). ADR 0016 offered
   (c) renegotiate /
   (b3-2) attention-rewrite spike / (d) subgroup-capable
   native-Vulkan stack spike; the founder-delegated pick is
   (c). Rationale, carried from the record in
   `state/session-state.json` (commit `a8aa62b`): three kernel
   structures miss decode-shaped lines, the subgroup lever is
   blocked in Naga 31, and P5–P10 (the v1.0 product surface)
   remain untouched at Session 17 of ~18 nominal, while the
   CPU ≥30 tok/s north-star metric was already met idle
   (32.84 tok/s median, ADR 0009 protocol).
4. **(d) subgroup-capable native-Vulkan: DEFERRED STRETCH.**
   Not dropped. Raw Vulkan (ash) or a Naga/wgpu version that
   accepts `enable subgroups;` is the only evidence-backed
   path to the stretch line (ADR 0014), but it leaves the
   pure-wgpu contract and needs a founder-owned north-star
   wgpu-contract clarification (`docs/NORTH-STAR.md:32`, "one
   portable GPU path (wgpu) is the contract" / "No CUDA-only
   backend"). Revisit only if schedule recovers after P5–P9.
5. **(b3-2) attention rewrite rejected as insufficient alone.**
   Attention alone is 27.0 ms/token (ADR 0015 Part C), exceeding
   the entire 10 ms/token PASS budget, so no GEMV-only result —
   and no attention-only rewrite without a GEMV lever — could
   close the gate (ADR 0016). It remains necessary work under
   any future perf effort, not a standalone pick.

## Evidence chain (summary, no new measurements)

- ADR 0010: sync-removal-only redesign rejected — batched-vs-
  sync ablation projects a **14.9 tok/s** upper bound
  (kernel throughput 7.7–11.1 GB/s effective, not readback
  latency, binds GEMV). Kill criterion fired.
- ADR 0011/0012: gemv2 superblock kernels — batch milestone
  passed and tuned to **61.9 GB/s** byte-weighted batch
  (median 8.38 ms/token), but small-shape/single-token sync
  rates are only 15.8–31.5 GB/s (Q4_K attn_q 15.8–20.6,
  Q5_K attn 18.4–31.5 per ADR 0012) and the ≤7.5 ms/token kill
  line fired; single-token decode fails at batch-tuned rates.
- ADR 0013: cudarc (CUDA warp-per-row, NVRTC) plateaus at
  **61.7 GB/s** (median 8.42 ms/token) — converging with the
  wgpu gemv2 plateau within noise; ≤7.5 ms milestone not met.
- ADR 0014: pinned llama.cpp Vulkan decodes the same GGUF
  at **134.00 tok/s @d2048** on the RTX 3050M — the hardware
  is capable; our stack is kernel-structure-bound, not
  hardware-bound.
- ADR 0015: decode-shaped device-resident chain spike —
  projected **55.27–62.00 ms/token** vs the ≤10 ms/token PASS
  budget; KILL on both pre-stated lines in all six runs.
- ADR 0016: (b3) Stage-1 llama-pattern single-token gemv1 —
  **13.392–18.496 ms/token**, every run ≥1.79× the unmoved
  ≤7.5 ms/token kill line; the RTX 3050M adapter advertises
  SUBGROUP (32/32) but Naga 31 rejects `enable subgroups;`,
  so the subgroup reduction llama relies on is unavailable
  through wgpu 31; attention alone (**27.0 ms**) exceeds the
  10 ms/token budget.

None of ADR 0010–0016 was a second gated perf attempt; each
records failure #1 standing. This ADR adds no measurements.

## Consequences

P4 closes under this disposition, on parity + VRAM, with the
perf item renegotiated to stretch. P5 (server/integration) may
proceed on CPU evidence; it must **not** claim the ≥100 tok/s
GPU gate. Production routing/code is unchanged by this
closeout (documents/state only). This engine's TTFT@2k remains
unmeasured and unclaimed. (d) is recorded as a deferred
stretch (decision 4), not silently dropped; (b3-2) is rejected
as insufficient alone (decision 5). Schedule re-estimate for
P5–P10 and the `NORTH-STAR.md:32` wgpu-contract clarification
(if (d) is ever revisited) remain founder/orchestrator items,
tracked in `state/session-state.json`.
