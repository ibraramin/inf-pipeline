# ADR 0013 — P4 perf: (b) cudarc spike — milestone not met

Status: accepted 2026-12-09 (Session 15). Founder picked option
(b) from ADR 0012 §Consequences at the Session 15 approval gate:
a cudarc fallback ADR + spike carrying the same pre-stated
byte-weighted GEMV ≤7.5 ms/token milestone (≥69 GB/s effective
over the 518,934,528 quantized bytes/token, incl. Q4_K) before
any redesign commitment. This is a spike measurement, not a
second gated perf attempt; the P4 gate remains failure #1
(`docs/parity/p4b-b-gate.md`), VRAM PASS (1541 MiB) unchanged,
and TTFT@2k remains unmeasured — not claimed.

## Target (stated before the measurement, carried from ADR 0012)

Byte-weighted GEMV time over the per-dtype byte totals
(Q6_K 246,435,840 B + Q4_K 168,689,664 B + Q5_K 103,809,024 B =
518,934,528 B/token, at each dtype's measured batched rate in
the *same* run) ≤7.5 ms/token. Method mirrors the wgpu spikes
(`gpu_gemv_spike.rs`): largest real tensors per dtype, batch
tokens=64 median-of-5 timing divided by tokens, single-token
sync timing (launch + synchronize + host copyback) as the
secondary metric. Correctness is checked against the CPU
`quant::dot_row` reference — a stronger check than the
GPU-vs-GPU comparisons of ADR 0011/0012.

## Method / environment

- Kernels: direct CUDA C++ (`crates/engine/examples/cuda_gemv_spike.cu`,
  Q4_K/Q5_K/Q6_K), packed layouts and scale unpacking mirroring
  `crates/engine/src/quant.rs` exactly. Warp-per-row final design:
  one warp per output, lane = 8 consecutive elements, u64 packed
  loads (Q6_K: u16 assembly, 210-byte stride), `__ldcs` weights /
  `__ldg` activations, shuffle broadcast/reduce, `#pragma unroll 4`.
- Compilation: NVRTC at runtime via cudarc 0.19.10 (`nvrtc`
  feature, `compile_ptx_with_opts` with ftz/fmad/`compute_86`),
  JIT-loaded by driver 620.85.02 on the RTX 3050 Mobile (sm_86).
  No CUDA toolkit was installed: `libnvrtc.so.12` comes from the
  user-local pip wheel `nvidia-cuda-nvrtc-cu12==12.9.86` in
  `/var/tmp/opencode/p4-cudarc/venv` (founder-approved at the
  Session 15 toolkit gate; the nvcc wheel was tried first and
  rejected — it ships only `ptxas`, no `nvcc` front-end).
  `libcuda.so` is the system driver library.
- Host: spike-only example behind the optional `cuda-spike`
  feature (`cudarc = "=0.19.10"`, std/driver/nvrtc/cuda-12090/
  fallback-dynamic-loading features only; no CUDA libraries
  needed at build time). Default builds never compile or link cudarc;
  production CPU/wgpu routing is bit-unchanged.

## Results (bounded sweep: 10 configurations, 11 measurements + confirmation runs)

| Config | byte-weighted batch ms/token (GB/s) |
|---|---|
| v1 thread-per-element, naive scales | 36.30 (14.3) — smoke |
| v1.5 scales hoisted to shared memory | 36.96 (14.0) — smoke, discarded |
| + NVRTC ftz/fmad/compute_86 options | 36.34 (14.3) — smoke, no change |
| Warp-per-row (block 256) | 10.25 (50.6) — smoke |
| + `#pragma unroll 4` (block 256) | 9.14 (56.8) — smoke |
| Block 128 / block 512 (unroll 4) | 8.40 (61.8) / 8.27 (62.7) — smoke |
| Block 512 full settings, no cache hints | 8.51 (61.0) |
| + `__ldcs`/`__ldg` cache hints (adopted) | 8.40 (61.8) |
| Unroll 2 instead of 4 | 8.99 (57.7) — discarded |
| Q6_K u32 fast path (aligned iterations) | 8.67 (59.9) — discarded |

Final config (warp-per-row · unroll 4 · cache hints · Q6_K u16
assembly · block 512), full settings (tokens=64, batch reps 5,
sync reps 12), five runs on the final/kernel-equivalent files:
**8.17–8.62 ms/token, median 8.42 ms (61.7 GB/s)** (median from
unrounded per-run values; runs: `full2-cachehints-block512.txt`,
`final1.txt`, `final2.txt`, `final3.txt`, `final4-postfix.txt`
in `/var/tmp/opencode/p4-cudarc-spike/`). Per-dtype
batch ranges across those runs: Q6_K 60.2–61.7, Q5_K 59.9–62.1,
Q4_K 59.1–68.6 GB/s. Byte-weighted sync (single-token): 9.79–10.39
ms/token. Cosine vs CPU `dot_row` printed 1.000000 in every run
(hard fail at ≤0.999; no run failed). Smoke = tokens=8, batch
reps 2, sync reps 3 (tuning only; verdict arithmetic uses the
full-settings runs).

## Decision

**The (b) spike milestone was not met: direct CUDA GEMV with
this kernel structure lands at the same ~62 GB/s plateau as
the tuned wgpu gemv2 (ADR 0012 median 61.9 GB/s), well short of
the ≥69 GB/s needed for a 7.5 ms GEMV budget.** Two independent
kernel stacks converging on the same plateau is evidence about
the workload/hardware pair (small-col GEMV streaming on the
3050 Mobile), not about a single implementation. No production
cudarc backend is committed by this spike; it remains
spike-only behind `cuda-spike`. P4 gate stays failure #1;
baseline decode unchanged. P5 may proceed on CPU evidence and
must not claim the ≥100 tok/s GPU gate. A production cudarc
path would additionally need the founder-owned north-star
clarification to "No CUDA-only backend" (`docs/NORTH-STAR.md:32`)
— not edited here, and not required for a spike while wgpu
remains the portable contract.

## Consequences / next decision for the founder

Pick one before any second gated perf attempt:

1. **(c) renegotiate** the ≥100 tok/s @2k target/scope
   (founder-owned north-star metric, `docs/NORTH-STAR.md:50`) —
   e.g. a lower GPU target, a CPU-profile target, or dropping
   the GPU perf gate while keeping VRAM/correctness gates
   (orchestrator recommendation on the two-backend evidence).
2. **(b2) commit a deeper CUDA redesign** — llama.cpp-style
   `mul_mat_vec` block kernels plus the device-resident work
   (batched GDN dispatch, persistent activation buffers,
   host-op removal, attention@2k/TTFT measurement from the
   ADR 0012 census). Larger commitment, still unproven against
   the same ≤7.5 ms GEMV-only line before host/attention time.

Deferred for either GPU path (unchanged): per-layer batched GDN
dispatch, persistent activation buffers, host-op inventory
removal, attention@2k measurement, TTFT@2k measurement. Any
production CUDA path must also pin/validate its
libnvrtc/libcuda libraries rather than trust `LD_LIBRARY_PATH`
search order (tolerable for this founder-run spike only).
