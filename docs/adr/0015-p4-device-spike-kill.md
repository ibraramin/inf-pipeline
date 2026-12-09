# ADR 0015 — P4 perf: (b2-wgpu) device-resident spike — KILL

Status: accepted 2026-12-09 (Session 16).
Founder picked (b2-wgpu) at the re-pick gate after the
ADR 0014 comparator: a spike-first wgpu device-resident
redesign candidate (integrate gemv2, persistent buffers,
batched GDN, host-op removal), tested decode-shaped before
any production commitment. Pre-stated kill lines, agreed
at the approval gate: GEMV chain ≤7.5 ms/token AND
batched-GDN + attention@2k + RMSNorm/RoPE ≤2.5 ms/token
(projected ≤10 ms/token = PASS); either line missed ⇒
KILL. This is a spike measurement, not a second gated
perf attempt; the P4 gate remains failure #1
(`docs/parity/p4b-b-gate.md`), VRAM PASS unchanged, and
this engine's TTFT@2k remains unmeasured.

## Method

- New spike-only API in `crates/engine/src/backend/wgpu_backend.rs`
  (all `#[doc(hidden)]`): `DeviceChain` records one token's
  dependent ops into a single command encoder over persistent
  `SpikeBuffer` activations with cached bind groups, submitted
  once per rep; device-buffer variants of gemv2, RMSNorm,
  RoPE, attention-decode (existing shaders reused), `SpikeKvStore`,
  and `BatchedGdnStore` — `gdn_step_batched.wgsl` dispatches
  one workgroup per value head (18 layers × 16 heads in one
  dispatch per layer, concatenated `[heads][s·s]` state,
  `kv = head % groups`), replacing 288 sequential blocking
  head-steps/token (ADR 0012 census ≈93.9 ms).
- One addition the plan did not name: `quantize_q8k.wgsl`, a
  device f32→Q8_K activation quantizer. gemv2 kernels consume
  Q8_K activations; without it a device-resident f32 chain
  would need a host round-trip per GEMV. It mirrors
  `quant::quantize_q8_k` (WGSL `round()` and the host magic
  path are both round-half-to-even on the reachable range).
- Example `crates/engine/examples/gpu_device_spike.rs` over
  the real model file, four parts (median-of-7 after warmup 3;
  record phase timed separately from submit+drain, verdict
  uses the total):
  A. GEMV chain: all 151 Q4_K/Q5_K/Q6_K tensors (exactly
     518,934,528 B), previous output feeding the next GEMV
     when dims match, else a persistent per-dim input bucket;
     one encoder, one submit per rep.
  B. Batched GDN, 18 layers × 16 heads, correctness vs the
     current per-head step.
  C. Attention at KV depth 2048, 6 full-attention layers,
     device KV write for position 2048 inside the chain,
     correctness vs sync `attention_decode`.
  D. RMSNorm×397 + RoPE×12 device variants at real counts/dims,
     correctness vs sync ops.
- Correctness anchors (hard-fail): Part A device output vs
  sync `matvec_gemv2` **and** vs CPU `quant::dot_row` on the
  largest tensor per dtype (cosine >0.999 + rel-RMS printed);
  Parts B–D vs the current sync ops. Panel-found gaps
  (anchor vs CPU added post-panel, per-chain Q8_K scratch,
  KV-len advance deferred to submit) are in the code as
  reviewed. Production routing, trait APIs, `arch/qwen35.rs`,
  and NORTH-STAR are untouched; the one production-visible
  change is `WgpuKvStore.len: Arc<Mutex<usize>>` (deferred
  spike writes), semantics traced preserved by the fresh
  panel lane. Evidence: `/var/tmp/opencode/p4-device-spike/`
  (6 spike runs incl. orchestrator-committed verifies,
  `task-gate-final.txt` OK 3/3, 141 tests).

## Results (all 6 runs; ranges over runs)

| Part | Observed ms/token | Kill line |
|---|---|---|
| A GEMV chain (151 tensors) | 16.49–20.57 (25.2–31.5 GB/s); record 1.0–1.4 ms | ≤7.5 — **FAIL** |
| B Batched GDN (18×16) | 5.52–6.07 ms; record ~0.03 ms | — |
| C Attention @2048 (6 layers) | 26.94–27.03 ms; record ~0.03 ms | — |
| D RMSNorm+RoPE (397+12 ops) | 5.47–8.65 ms; record 0.28–0.38 ms | — |
| B+C+D combined | 38.02–41.42 ms | ≤2.5 — **FAIL** |
| **Projected total** | **55.27–62.00 ms/token** | ≤10 — **KILL** |

Correctness held everywhere: CPU `dot_row` anchors cosine
≥0.999991 (rel-RMS ≤4.2e-3, the expected Q8_K activation
quantization delta vs the f32 reference), sync-GPU anchors
1.000000 / ~1e-7, batched-GDN and attention and norms/rope
all printed 1.000000. Excluding recording entirely still
fails both lines by wide margins.

## Decision

**KILL. This kernel set does not transfer to decode-shaped
wgpu execution.** Batch-tuned gemv2 (61.9 GB/s at tokens=64,
ADR 0012) runs at only 25–32 GB/s in a single-token dependent
chain — consistent with ADR 0012's small-shape sync rates
(16–32 GB/s), i.e. the a2/a3 tuning optimized the wrong
shape for decode. The current attention kernel measures
~1.9 GB/s effective on its 48 MiB KV working set (naive
serial loop, ADR 0012 census), and norms/rope are bound by
dispatch count (397 dispatches/token). Recording overhead
is measured and small (≤1.4 ms), host sync is no longer the
explanation. This verdict is about **these kernels**, not
the wgpu ceiling: llama.cpp Vulkan decodes the same file
at 134 tok/s @d2048 (ADR 0014) with single-token-shaped
kernels and a fused graph. No production backend is
committed; the spike API/shaders/example remain spike-only
and production CPU/wgpu routing is unchanged. Panel:
round 1 R1/R2 APPROVE_WITH_NOTES, Q1/Q2
CHANGES_REQUESTED (non-blocking) → fixes → Q1/Q2
APPROVED reruns + fresh APPROVE_WITH_NOTES; zero
unresolved blockers. Residual notes: no unit test pins the
deferred-KV-len contract, spike caches are unbounded
(spike-only), `make_pipeline_optional` has no error scope,
the `s > 128` batched-GDN iteration is unexecuted, and
`record_quantize_q8k` lacks 65535-workgroup chunking
(unreachable at this model's dims).

## Consequences / next decision for the founder

Pick one before any second gated perf attempt:

1. **(b3) single-token-shaped WGSL kernel spike** —
   rewrite GEMV for n_tokens=1 decode shapes (llama.cpp
   `mul_mat_vec` pattern) plus a tiled/coalesced attention
   kernel, spike-first against the same ≤7.5 / ≤2.5 ms
   kill lines. ADR 0014 proves the headroom exists on
   this hardware; this is now a kernel-structure project,
   not an API/graph project.
2. **(c) renegotiate** the ≥100 tok/s @2k target/scope
   (founder-owned north-star metric, `docs/NORTH-STAR.md:50`)
   — now justifiable only on schedule grounds
   (Session 16 of ~18 nominal, P5–P10 remaining), not
   feasibility.
3. **(b2-cuda) deeper CUDA redesign** — the comparator
   gave CUDA no support (Vulkan won), and a CUDA build of
   the comparator would need a toolkit decision (no nvcc
   on this machine).

Deferred for any GPU path (unchanged): full device-resident
decode graph in production routing, host-op removal
(embedding/QK-norms/conv/gates/sampling), TTFT@2k
measurement on this engine, and pinning/validating any
production Vulkan header/library dependency (the
comparator's user-local clones are measurement-only).
