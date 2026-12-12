# ADR 0020 — Native-Vulkan GEMV spike: KILL (three tilings)

Status: accepted 2026-12-11 (Session 24, founder-directed post-P9
spike; founder picks at gates: spike → B (re-tile) → B (Stage-1c)).

Context: after the founder compared the packaged app against LM Studio
on the same Qwen3.5-0.8B Q4_K_M GGUF (ours CPU 29.20 tok/s, ours wgpu
4.92 tok/s, llama.cpp Vulkan tg128 136.74 tok/s on the RTX 3050M), the
founder approved a spike-first test of the ADR 0017 (d) hypothesis —
that a native Vulkan backend (ash, subgroup ops, device-resident
graph) could reach llama-class decode. Pre-stated kill lines (Session
24 gate): Stage-1 GEMV chain ≤7.5 ms/token (≈69 GB/s byte-weighted over
518,934,528 B/token, incl. activation quantize), Stage-2 remaining
≤2.5 ms, total ≤10 ms. Stage 2 was gated on Stage 1 and never ran.

Method: feature-gated example `crates/engine/examples/vulkan_chain_spike.rs`
(ash 0.38, `vulkan-spike` feature; GLSL→SPIR-V via glslangValidator
--target-env vulkan1.1, embedded). Same ADR 0015 census/chaining:
151 real Q4_K/Q5_K/Q6_K tensors in file order, persistent buffers, one
recorded command buffer (302 dispatches incl. quantize) re-submitted
per rep, host submit+fence timing, 3 warmups + ≥10 reps. Correctness
vs CPU `dot_row` on first tensor per dtype (64 rows) in every round.

Results (all KILL vs 7.5 ms):

| Round | Tiling | Median | Effective | Cosine (worst) |
|---|---|---:|---:|---:|
| 1a | warp-per-row, lane-strided superblocks, subgroupAdd | 31.581 ms | 16.43 GB/s | 0.999988 |
| 1b | lane-per-row, sequential K, shared activation | 59.131 ms | 8.78 GB/s | 0.999988 |
| 1c | warp-per-row, lane owns 8 contiguous elems/superblock | 37.795 ms | 13.73 GB/s | 0.999988 |

(1a prior run 32.013 ms corroborates. Evidence:
`/var/tmp/opencode/vulkan-spike/stage1.log`, `stage1b.log`,
`stage1c.log`.)

Diagnosis (measured + code-derived): 1a strided superblock reads are
uncoalesced; 1b touches 32 row cache-lines per warp step plus a
workgroup barrier per superblock step; 1c coalesces within the
superblock but pays per-element scale re-extraction and float math
with no int-dot grouping. None of the three first-cut tilings carries
the integer-dot/vectorized-load structure llama.cpp's mul_mat_vec
uses (their Vulkan build reports `int dot: 1`, `NV_coopmat2v` on this
GPU). The kill therefore falsifies *our first-cut kernel designs*, not
the Vulkan API hypothesis — llama.cpp's 136.74 tg128 on identical
hardware proves ≥69 GB/s single-token is physically available. Closing
that gap is kernel-engineering at llama.cpp maturity, multi-session,
with no certainty inside a spike timebox.

Decision:

1. **KILL stands for the spike as scoped.** No production routing
   changes; no Stage 2. The example/shaders remain in-tree behind the
   `vulkan-spike` feature as the evidence base (same retention form as
   the P4 spikes), default builds unaffected.
2. **Product stays CPU-first** (desktop CPU ~25–30 tok/s measured live
   Session 24; wgpu production path remains the ADR 0017 stretch at
   4.80 tok/s gated median). `engine.backend=gpu` now actually selects
   wgpu in the desktop (Session 24 wiring fix) — slower today, honest
   switch.
3. **Revisit only as a dedicated kernel project** post-v1.0: faithful
   port of llama-style mul_mat_vec tiling (contiguous vectorized
   loads, integer dot per scale group, coopmat where available) with
   its own spike-first kill lines, or acceptance of CPU-first as the
   shipped perf story. Embedding llama.cpp itself is rejected: the
   project thesis is a from-scratch engine (NORTH-STAR goal).

Consequences: GPU ≥100 tok/s remains a stretch (ADR 0017 unchanged);
no NORTH-STAR edit made or needed by this record. Next founder
decision (post-v1.0): dedicated GPU-kernel project vs CPU-first
closure of the perf story.

## Addendum (2026-12-12, founder-directed wrap-out item 2)

At the founder's request to target ≥50 tok/s, one further bounded
round (Stage-0) tested faithful llama-style tiling: shared-memory
tile (R=64 rows × one superblock column, cooperative loads, integer
dot per scale group). Result: **22.900 ms/token median, 22.66 GB/s**
(correctness cos ≥0.999988 unchanged) — best of the four designs and
still ~3× over the 7.5 ms line; GEMV-only implied ~43.7 tok/s, below
even the 50 tok/s *total* budget (20 ms). Verdict: KILL stands.
50 tok/s on the 3050M remains in the queued post-v1.0 GPU kernel
project (roadmap), whose Stage-0 should start from this shared-tile
design plus DP4A/coopmat vectorization. Evidence:
`/var/tmp/opencode/vulkan-spike/stage0.log`. Product guidance
unchanged: CPU-first (29.20 tok/s measured), `engine.backend=gpu`
selects the slower wgpu path honestly (4.92 tok/s).
