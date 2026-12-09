# ADR 0014 — P4 perf: llama.cpp Vulkan comparator — plateau is not hardware-bound

Status: accepted 2026-12-09 (Session 16). At the ADR 0013
decision gate the founder picked "comparator first" over
(c) renegotiate vs (b2) deeper CUDA redesign: measure the
pinned llama.cpp with GPU offload on this machine before
re-picking, testing the orchestrator's stated weakest
assumption (that the ≈62 GB/s plateau in ADR 0012/0013 is
workload/hardware-bound). This is a measurement of the
oracle binary, not a gated perf attempt on this engine;
the P4 gate remains failure #1 (`docs/parity/p4b-b-gate.md`),
VRAM PASS (1541 MiB) unchanged, and this engine's TTFT@2k
remains unmeasured.

## Method / environment

- llama.cpp at the pinned oracle commit `5c28615` (the same
  source as the existing CPU-only build in
  `/var/tmp/opencode/llama.cpp/build`, left untouched).
  A separate `build-vulkan` directory was configured with
  `-DGGML_VULKAN=ON` (Release, Ninja). No system install:
  `vulkan-headers`/`spirv-headers` packages are absent on
  this machine, so Khronos Vulkan-Headers and SPIRV-Headers
  were cloned user-local into `/var/tmp/opencode/p4-comparator/`
  (45 MB) and referenced via `-DVulkan_INCLUDE_DIR` and a
  tiny local `SPIRV-HeadersConfig.cmake`; `libvulkan.so`,
  `glslc`, and the NVIDIA Vulkan ICD were already present.
- Device selection forced with `GGML_VK_VISIBLE_DEVICES=1`
  (RTX 3050 Laptop GPU); `-ngl 99 -mg 0` on
  `models/Qwen3.5-0.8B-Q4_K_M.gguf`. A verbose run confirms
  `Vulkan0` is the NVIDIA device, all 25 layer assignments
  land on Vulkan0, and KV layers report `dev = Vulkan0`
  (`vulkan-verbose.txt`, 669 lines captured before pipe
  close).
- Runs: `llama-bench` (tg = decode tok/s, pp = prompt tok/s,
  `-d` = KV depth simulated before decode).

## Results

| Run | Result |
|---|---|
| Vulkan sanity, pp512/tg64, r1 | tg64 145.66 tok/s |
| Vulkan pp512/tg128, r5 | pp512 5523.65 ± 221.92; **tg128 140.95 ± 1.41 tok/s** |
| Vulkan pp512/tg128 @ d2048, r5 | **tg128 @d2048 134.00 ± 1.54 tok/s** |
| Vulkan pp2048/tg16, r3 | pp2048 5534.80 ± 109.85 tok/s (≈0.37 s prefill throughput, indicative only) |
| CPU control, same binary, `-ngl 0 -t 8`, r3 | tg128 39.14 ± 1.18 tok/s |

At the ADR 0012 byte total (518,934,528 quantized
bytes/token), 134.00 tok/s @d2048 implies ≈69.5 GB/s
end-to-end streaming equivalent — *including* attention,
GDN, and host work — above the ≥69 GB/s line our two
spike kernel stacks plateaued at (≈62 GB/s GEMV-only,
batch mode). Logs: `/var/tmp/opencode/p4-comparator/`
(`vulkan-{sanity,pp512-tg128-r5,depth2048-r5,pp2048-r3,verbose}.txt`,
`cpu-pp512-tg128-r3.txt`).

## Decision

**The plateau is kernel/graph-structure-bound, not a
hardware or workload ceiling on the 3050 Mobile.**
llama.cpp's Vulkan path (llama-style `mul_mat_vec` kernels
plus a fused device-resident graph) decodes the identical
GGUF at 134 tok/s at 2k KV depth, 3.4× its own CPU control.
The orchestrator's (c) recommendation — renegotiate on
feasibility grounds — was withdrawn on this evidence
(renegotiation remains available on schedule grounds).
At the re-pick gate the founder chose (b2-wgpu): a
spike-first wgpu device-resident redesign candidate
(ADR 0015), before any production commitment. Caveats
carried forward: `llama-bench` tg is not this project's
`scripts/bench.sh` gate, pp2048 throughput is not a TTFT
gate measurement, and transfer of llama's Vulkan advantage
through wgpu dispatch was unproven at this point — which
is exactly what ADR 0015 tested (KILL).

## Consequences

- The ≤7.5 ms GEMV-only budget line is no longer evidence
  that ≥100 tok/s is unattainable on this hardware; it is
  evidence about *our* kernel structures (ADR 0011–0013
  batch-mode rates and ADR 0015 decode-shaped rates).
- A Vulkan (not CUDA) comparator won, so the CUDA-specific
  (b2) received no support from this measurement; any
  redesign candidate should be wgpu-first, matching the
  north-star portable-backend contract (`docs/NORTH-STAR.md:32`
  unchanged, no edit needed).
- Comparator artifacts (Vulkan-Headers/SPIRV-Headers clones,
  build-vulkan tree, logs) live user-local under
  `/var/tmp/opencode/`; nothing was installed system-wide
  and the repo tree was untouched by this measurement.
