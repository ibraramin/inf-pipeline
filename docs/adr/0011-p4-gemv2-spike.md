# ADR 0011 — P4 perf: wgpu GEMV kernel-rewrite spike (milestone pass, gate not proven)

Status: accepted 2026-12-09 (Session 13). Founder picked option
(a2) from ADR 0010 §Consequences at the Session 13 approval gate:
a bounded wgpu GEMV kernel-rewrite spike with the milestone stated
before measurement, before any device-resident redesign commitment
and before triggering the cudarc fallback (b) or renegotiation (c).
This spike is a measurement, not a second gated perf attempt; the
P4 gate remains open at failure #1 (ADR 0010, `docs/parity/p4b-b-gate.md`).

## Milestone (stated before the measurement)

A rewritten WGSL GEMV kernel must prove **≥52 GB/s effective
weight-streaming** on the ADR 0010 spike tensors (token_embd Q6_K,
208,588,800 B; blk.0/blk.1 attn_qkv Q5_K, 4,325,376 B each) on the
RTX 3050M, at cosine >0.999 vs the current kernel. 52 GB/s is the
rate at which GEMV alone consumes the whole 10 ms/token budget
(521,555,200 tensor bytes/token at 100 tok/s); the primary metric
is the batched-token per-token rate (`matvec_multi`, tokens=64),
comparable to the ADR 0010 measurement, with single-token sync
rates reported alongside (host-overhead-bound on small tensors).
Research before implementation (Session 13 directive): llama.cpp
Vulkan `mul_mat_vec_q*_k` superblock organization, wgpu 31 limits,
3050M peak 192 GB/s (52 GB/s = 27% of peak).

## Spike method

`crates/engine/examples/gpu_gemv_spike.rs` (release, 3050M Vulkan)
times current vs gemv2 kernels on the largest real tensors per
dtype (top-3 plus, with `--per-dtype`, the largest Q4_K tensor),
median of 5 batched calls (64 tokens) and 12 single-token calls,
cosine hard-checked vs current on identical activations.
gemv2 kernels (`gemv2_q4_k/q5_k/q6_k.wgsl`, reachable only via the
spike-only `#[doc(hidden)] WgpuBackend::matvec_gemv2`; production
`matvec`/`matvec_multi` routing unchanged; gemv2 pipelines are
built opportunistically at backend init — if an adapter rejects
one, it is stored unavailable and `matvec_gemv2` errors, so
production init can never fail on a spike shader): workgroup 64, 16
threads per 256-element superblock, 8 rows per workgroup with
activations unpacked once per block and reused across rows, SWAR
decode of packed words, scales applied once per chunk, workgroup
reduction. Sweep before settling: WG128·2rows 34–35 GB/s →
WG64·2rows 48–54 → WG64·1row 40–44 → WG64·4rows 55–57 →
WG64·8rows final. Unit test `gemv2_matches_cpu` (Q4_K/Q5_K/Q6_K,
multi-shape incl. odd-row tails, cosine >0.99999 vs CPU; unsupported
dtype errors). Evidence: `/var/tmp/opencode/p4-a2-spike/`
(`gpu-gemv-spike{,-r2}.txt`, orchestrator rerun
`gpu-gemv-spike-orchestrator.txt`, `gpu-gemv-spike-perdtype.txt`,
`gpu-gemv-spike-postfix.txt` (post-panel-fix rerun),
`dtype-bytes.txt`, `byte-weighted.txt`).

## Results

| Tensor | gemv2 batch GB/s (4 runs + per-dtype) | gemv2 sync GB/s | current batch GB/s | cosine |
|---|---|---|---|---|
| token_embd Q6_K 208,588,800 B | 54.84–61.92 | 69–73 | 11.0–11.4 | 1.000000 |
| blk.0 attn_qkv Q5_K 4,325,376 B | 55.11–59.27 | 20–31 | 7.6–7.8 | 1.000000 |
| blk.1 attn_qkv Q5_K 4,325,376 B | 57.20–58.25 | 22–29 | 7.6–7.7 | 1.000000 |
| blk.3 attn_q Q4_K 2,359,296 B | **48.29** (1 run) | 13.74 | 6.92 | 1.000000 |

The pre-stated milestone **passes on both mandatory tensors** in
every run (batch metric). Top-3 median projection (the ADR 0010
method): 109.7–113.3 tok/s across the five final-config runs
(r1/r2/orchestrator/per-dtype/post-fix; kernel-sweep intermediates
excluded). But Q4_K — 168,689,664 B/token (32% of
tensor bytes; per-dtype totals Q6_K 246,435,840 B, Q5_K
103,809,024 B, F32+Q8_0 2,620,672 B with no gemv2 variant) —
streams at 48.29 GB/s, below the line. Byte-weighted GEMV-only
time (per-dtype batch rates): 9.30 ms/token in the per-dtype run
(107.5 tok/s quantized-only; 104.5 including F32/Q8_0 at an assumed
10 GB/s), 9.87 ms at cross-run conservative minima (101.3
quantized-only; 98.7 with the same small-dtype assumption). That
bound excludes attention at 2k context, GDN, norms/RoPE and all
host work, and single-token decode of the ~250 small projections
will not run at batched rates without the device-resident redesign.

## Decision

**The a2 milestone passes as pre-stated: the GEMV bottleneck was
kernel structure, not wgpu/Vulkan — a rewrite reaches 55–62 GB/s
where the current kernels stream 7–11 GB/s.** This spike does not
prove the ≥100 tok/s gate: at measured byte-weighted rates GEMV
alone takes ≈9.3–9.9 ms/token, leaving ≤1 ms for everything else,
and Q4_K is below 52 GB/s. No production dispatch changed; gemv2
is retained spike-only (pipelines + `matvec_gemv2` + example),
pending the next founder pick. P4 gate stays failure #1; VRAM
PASS (1541 MiB) unchanged.

## Consequences / next decision for the founder

Pick one before any second gated perf attempt (P5 may proceed on
CPU evidence and must not claim the GPU perf gate):

1. **(a3) gemv2 tuning round (orchestrator recommendation)** —
   bounded kernel work targeting byte-weighted GEMV ≤7.5 ms/token
   (≥69 GB/s effective over the 518,934,528 quantized bytes/token,
   incl. Q4_K and small-shape latency), leaving ~2.5 ms for
   attention/GDN/host. Kill criterion stated before measurement;
   failure goes to (b) vs (c) with evidence. Rationale: the
   redesign's expensive parts (persistent buffers, per-layer GDN
   batching, host-op inventory) should not be committed before the
   token-time arithmetic closes on paper.
2. **(a2-redesign) device-resident redesign now** on gemv2 —
   accepts a GEMV-only bound already at ~100 tok/s; high risk of a
   second gated failure at 2k (attention KV reads not yet costed),
   which triggers the roadmap's cudarc clause.
3. **(b) cudarc fallback ADR + spike** — highest kernel ceiling,
   but needs CUDA toolkit install (none present on this machine),
   north-star "no CUDA-only" clarification (founder-owned), and a
   second backend to maintain; gemv2's result removes the urgency
   argument that wgpu cannot stream.
4. **(c) renegotiate** the ≥100 tok/s @2k target/scope
   (founder-owned north-star metric).

Deferred for either GPU path (unchanged from ADR 0010): per-head
GDN steps must batch into one dispatch per layer (~94 ms/token
sync today); persistent activation buffers (fresh uploads +
per-readback staging today); host conv/L2-norm/gates inventory;
attention cost at 2k and TTFT@2k still unmeasured — do not claim.
