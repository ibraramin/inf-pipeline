# ADR 0010 — P4 perf: wgpu sync-removal spike (kill criterion fired)

Status: accepted 2026-12-09 (Session 12). Founder picked option (a)
wgpu sync-removal redesign from `docs/parity/p4b-b-gate.md`, in the
spike-first form proposed at the Session 12 approval gate: a bounded
measurement spike with a pre-agreed kill criterion, before committing
to the architectural redesign.

Context: P4 perf gate failure #1 (first gated attempt, Session 11):
GPU decode median 4.80 tok/s vs ≥100 tok/s @2k on the RTX 3050M;
VRAM PASS (1541 MiB < 2 GB @8k cap); TTFT@2k unmeasured. P4a/P4b-a
tok/s numbers were informative-only, so the roadmap's
"fails twice → cudarc" contract is not yet triggered.

## Kill criterion (stated before the measurement)

Sync-removal alone (the existing GEMV/attention/GDN kernels, chained
device-resident with batched submission instead of per-op blocking
readbacks) must credibly reach ≥100 tok/s. The spike estimates an
upper bound on that: time the batched-token GEMV path
(`matvec_multi`, one submit + one readback per projection, landed in
P4b-b) per weight byte on the largest real tensors, scale by the
total tensor bytes one decode token reads, and invert. The bound is
optimistic by construction (no host work between ops, possible
weight residency across batch tokens, all ops assumed at GEMV rate).
If even that bound is < 100 tok/s, sync-removal-only cannot meet the
gate and the redesign as scoped is rejected.

## Spike method

`crates/engine/examples/gpu_sync_spike.rs` (release build, RTX 3050M,
Vulkan): per tensor, warmup, then median of timed single-token
`matvec` calls (sync) vs median of `matvec_multi` batch calls
(tokens=64/128), cosine > 0.999 checked batched-token-0 vs sync.
`--ops-bench` times representative sync calls of the non-GEMV ops.
Evidence: `/var/tmp/opencode/p4-spike/` (`gpu-sync-spike{,-r2}.txt`,
`gpu-sync-spike-qwen3.txt`, baseline `decode.stderr` 4.79 tok/s
single run confirming the Session 11 baseline).

## Results

Qwen3.5-0.8B Q4_K_M (521,555,200 tensor bytes/token), two runs agree:

| Tensor | Sync ms/call | Batched ms/token | Projected upper tok/s |
|---|---|---|---|
| token_embd Q6_K 208,588,800 B | 18.24 / 18.35 | 18.78 / 18.86 | 21.3 / 21.2 |
| blk.0 attn_qkv Q5_K 4,325,376 B | 0.640 / 0.624 | 0.556 / 0.562 | 14.9 / 14.8 |
| blk.1 attn_qkv Q5_K 4,325,376 B | 0.650 / 0.641 | 0.553 / 0.557 | 15.0 / 14.9 |

Median projected upper bound: **14.9 tok/s** (run 1 median 15.0, run 2 median 14.9). Qwen3-0.6B Q4_K_M
corroborates: median **31.5 tok/s** (ffn_down Q6_K batched gains
~30–45% over sync, still far below 100).

Non-GEMV sync census (per call): rmsnorm1024 0.062 ms, rope
0.062 ms, attention_decode@127 0.205 ms, GDN step (one head)
0.326 ms. Per decode token that is ~94 ms of GDN step syncs alone
(≈18 GDN layers × 16 value heads, `qwen35.rs` per-head loop) plus
≈70 ms of GEMV syncs, consistent with the measured ~208 ms/token —
but removing every non-GEMV sync still leaves the GEMV bound above.

Reading: batched GEMV per-token time ≈ sync GEMV per-call time, so
for GEMV the bottleneck is kernel throughput (7.7–11.1 GB/s effective on the Qwen3.5 spike tensors, 13.8 GB/s best observed (Qwen3 ffn_down),
weight streaming), not readback latency. 100 tok/s needs
≥52 GB/s effective (521 MB/token in 10 ms). Sync removal on the
current kernels projects to roughly 13–21 tok/s, not 100.

## Decision

**The kill criterion fires: the wgpu sync-removal-only redesign
(option a as scoped) is rejected.** This spike is a measurement, not
a second gated perf attempt — no gate command was re-run as a gate
and the P4 gate remains open at failure #1. What the spike does not
falsify: a wgpu *kernel* rewrite (GEMV throughput is a kernel
property, not a wgpu property), or the cudarc backend (different
kernel stack, same throughput question to prove). Both are larger
than the scoped (a).

## Consequences / next decision for the founder

Pick one before any second gated attempt (P5 may proceed on CPU
evidence and must not claim the GPU perf gate):

1. **(b) cudarc fallback ADR + spike** — additional NVIDIA backend
   behind the existing `Backend` trait; needs the north-star
   "no CUDA-only backend" clarification (cudarc additional to wgpu,
   founder-owned wording). Same ≥52 GB/s effective-throughput
   criterion applies to its GEMV spike.
2. **(a2) wgpu GEMV kernel-rewrite spike** — keep one portable
   backend; first milestone is a GEMV kernel variant (multiple rows
   per workgroup / vectorized loads) proving ≥52 GB/s effective on
   the spike tensors before any chaining work.
3. **(c) renegotiate** the ≥100 tok/s @2k target/scope (founder-owned
   north-star metric) in light of the measured kernel rates.

Deferred design findings for either GPU path: per-head GDN steps
must batch into one dispatch per layer; rmsnorm/rope/attention/GDN
currently upload fresh buffers and allocate a staging buffer per
readback (`read_f32_buffer`), so persistent activation buffers are
required regardless of backend; host-side conv/L2-norm/gates between
GPU ops must be inventoried in the design (they are not in this
spike's bound, which is optimistic for exactly that reason).

VRAM (1541 MiB PASS) and all P4 correctness items are unaffected.
No production code changed by this spike (example + docs only);
138 workspace tests pass under `INF_REQUIRE_GPU=1`.
