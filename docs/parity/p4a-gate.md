# P4a gate — wgpu foundations (Session 9)

Code commit: `0a08206` (`feat(engine): P4a wgpu foundations`).

Scope: the founder-approved P4 split lands the wgpu *foundations* in
P4a — backend trait, device selection, weight upload/suballocation,
quantized GEMV, trait-level RMSNorm/partial-RoPE/KV, and the parity
harness wiring. Everything that needs a full GPU graph (attention,
GDN kernels, GEMM/GPU prefill, per-layer dumps, the perf/VRAM gate)
is deferred to P4b; see "Deferred to P4b" below. P4a is therefore
not the P4 roadmap gate (≥100 tok/s @2k, VRAM < 2 GB @8k) — those
numbers are informative-only here and the gate itself is deferred.

Oracle: llama.cpp `5c28615b8266246ce5859320fad5ca622682e4aa` (CPU),
per-position methodology as in P3. Assets (SHA-256 verified by
`scripts/fetch-models.sh`, as in `docs/parity/p3-gate.md`):
`Qwen3.5-0.8B-Q4_K_M.gguf` (`bd258782…`), `Qwen3.5-0.8B-BF16.gguf`
(`cedf89af…`), tokenizer (`5f9e4d49…`, stored as
`models/Qwen3.5-0.8B-tokenizer.json`).

## What landed

- `crates/engine/src/backend/mod.rs`: the `Backend` and `KvStore`
  traits (matvec, RMSNorm, partial RoPE, `reserve_kv`, dtype support,
  `BackendInfo` accounting), the reference `CpuBackend` delegating to
  `ops`/`quant`, a `CpuKvStore`, and the shared shape validation plus
  CPU partial-RoPE reference the GPU path must agree with.
- `crates/engine/src/backend/wgpu_backend.rs`: `WgpuBackend`
  (`wgpu = "=31.0.1"` pinned in `crates/engine/Cargo.toml`, block-on
  via `pollster 0.4`). Adapter selection is discrete-GPU-first, then
  first adapter, on `wgpu::Backends::PRIMARY` (Vulkan/DX12 at
  runtime). Weights go through a slab suballocator: offsets are
  aligned to `max(256, min_storage_buffer_offset_alignment)`, GEMV
  chunking respects the adapter's storage-binding-size cap, dispatch
  is capped at 65535 workgroups, and uploads/activations/outputs are
  checked against `max_buffer_size`. The weight cache key is
  composite (`{key}|{dtype}|{n_rows}x{n_cols}|{len}`) under a
  single-model invariant: a backend instance serves one model and
  `data` for a given key never changes. The GPU KV store
  (`WgpuKvStore`) reserves two buffers per layer, accounts its
  reservation in `kv_reserved_bytes`, and releases it on `Drop`.
- `crates/engine/src/backend/shaders/*.wgsl`: GEMV for
  Q8_0/Q4_K/Q5_K/Q6_K/F32/BF16 (`gemv_q8_0.wgsl`, `gemv_q4_k.wgsl`,
  `gemv_q5_k.wgsl`, `gemv_q6_k.wgsl`, `gemv_f32.wgsl`,
  `gemv_bf16.wgsl`), plus `rmsnorm.wgsl` and `rope.wgsl` (partial
  RoPE). In P4a the engines still run RMSNorm, RoPE, KV, GDN and
  attention on CPU; RMSNorm/RoPE/KV exist at trait level only, and
  host-side sampling is unchanged.
- Engine routing (`arch/qwen3.rs`, `arch/qwen35.rs`, `model.rs`):
  only the single-vector matvec is routed through an attached
  backend. Unsupported dtypes and Qwen3's prefill `matvec_multi`
  fall back to CPU explicitly — counted in
  `Model::cpu_fallback_count` and logged once per kind. Q4_0/Q5_0/F16
  GEMV support is not in P4a (those dtypes take the counted fallback).
- `crates/engine/examples/gpu_check.rs`: synthetic Q4_K GEMV without
  args, or `--model <gguf>` to compare the backend against
  `ops::matvec` on up to 24 sampled real 2-D tensors; exit code is
  nonzero when any sampled cosine is ≤ 0.999.
- CLI and harness: `inf run --backend cpu|wgpu`
  (`crates/cli/src/main.rs`), `dump_logits --backend cpu|wgpu`
  (`crates/engine/examples/dump_logits.rs`), and `scripts/parity.sh`
  gained a `BACKEND` env var (validated `cpu|wgpu`) forwarded to both
  dump calls, with a `backend: $BACKEND` line stamped in the parity
  report header.

## Parity vs llama.cpp `5c28615`

| Run | Floor | Min final-position cosine | Top-1 | Chat case |
|---|---|---|---|---|
| BF16, GPU (`BACKEND=wgpu`) | 0.999 strict | **0.999994** | 5/5 | 0.999990 |
| Q4_K_M, GPU (`BACKEND=wgpu`) | 0.99 (ADR 0009) | **0.998880** | 4/5 | 0.998611 |
| Q4_K_M, CPU (P3 regression) | 0.99 (ADR 0009) | **0.998932** | 5/5 | 0.998750 |

Reading: BF16 on GPU clears the strict 0.999 floor with the same
value as the P3 CPU run (0.999994). GPU Q4_K_M clears the ADR 0009
floor (≥0.99, top-1 ≥4/5) at 0.998880 / 4/5; the one top-1 miss is
case 0 (GPU token 279 vs oracle 7172). The CPU Q4_K_M regression run
is identical to P3 (0.998932, 5/5, chat 0.998750), so the GPU path
did not regress the CPU baseline. Fallback count was 0 on both
flagship wgpu runs — see the evidence caveat under "Limits".

## gpu_check

`gpu_check` with `--model` sampled 24 real tensors from the flagship
GGUF and compared each against `ops::matvec`: worst cosine
**1.000000**, `gpu_check: PASS`
(`/var/tmp/opencode/p4a/evidence/gpu-check-full.txt`; the run header
identifies the adapter as the RTX 3050 Laptop GPU on Vulkan).

## Generation

wgpu CLI generation completed on the flagship model: 64 tokens at
11.97 tok/s (`/var/tmp/opencode/p4a/evidence/gpu-gen-r3-stderr.txt`)
and a 128-token run at 13.80 tok/s (see "Performance"). Sampling
stays on the host and is unchanged from P3, so generation exercises
the same sampler over GPU-produced logits. No separate
prose-quality gate is claimed for P4a.

## Tests and gates

| Check | Command | Result |
|---|---|---|
| Workspace tests | `INF_REQUIRE_GPU=1 cargo test --workspace` (GPU tests hard-fail without an adapter under `INF_REQUIRE_GPU=1`) | 121 passed, 0 failed, 3 ignored |
| Backend tests | included above | 18 backend tests (GPU tests hard-fail without adapter under `INF_REQUIRE_GPU=1`): 15 GPU-exercising tests (GEMV/RMSNorm/RoPE/KV/cache), the pure `dispatch_chunks` test, and 2 CPU trait tests in `backend/mod.rs` |
| Format / lint | `cargo fmt --check`, `cargo clippy -D warnings` | clean |
| GPU parity (BF16, strict floor) | `BACKEND=wgpu MODEL=models/Qwen3.5-0.8B-BF16.gguf COSINE_FLOOR=0.999 scripts/parity.sh` | min cosine 0.999994, top-1 5/5, chat 0.999990 → PASS |
| GPU parity (Q4_K_M, ADR 0009 floor) | `BACKEND=wgpu MODEL=models/Qwen3.5-0.8B-Q4_K_M.gguf COSINE_FLOOR=0.99 scripts/parity.sh` | min cosine 0.998880, top-1 4/5, chat 0.998611 → PASS |
| CPU parity regression (Q4_K_M) | `BACKEND=cpu MODEL=models/Qwen3.5-0.8B-Q4_K_M.gguf COSINE_FLOOR=0.99 scripts/parity.sh` | min cosine 0.998932, top-1 5/5, chat 0.998750 → PASS (identical to P3) |
| `gpu_check`, real tensors | `cargo run --release -p inf-engine --example gpu_check -- --model models/Qwen3.5-0.8B-Q4_K_M.gguf` | 24 tensors, worst cosine 1.000000 → PASS |
| Perf regression tripwire | `THREADS=16 scripts/perf-check.sh` | PASS (fused/dequant ratios within 50%) |

The workspace total is 121 passed / 0 failed / 3 ignored with
`INF_REQUIRE_GPU=1` set, so the GPU tests above exercised a real
adapter rather than skipping.

## Performance (informative only — gate deferred to P4b)

GPU numbers are **not gated** in P4a. The P4 roadmap gate
(≥100 tok/s decode Q4_K_M @2k on the 3050M; VRAM < 2 GB @8k) is
deferred to P4b with the full-GPU graph.

- CLI GPU decode (RTX 3050M): 13.80 tok/s at 128 tokens, 11.97 tok/s
  at 64 tokens. The per-matvec upload/readback synchronisation in
  the P4a trait path (fresh activation/output buffers and a blocking
  readback per matvec) dominates; prefill paths differ per
  architecture in P4a (Qwen3 `matvec_multi` stays on CPU, counted).
- CPU bench series (`/var/tmp/opencode/p4a/evidence/bench-series.txt`,
  CPU-only script, Qwen3-0.6B Q4_K_M, 128 tokens): 4T ~32–34 tok/s,
  8T ~32–34 tok/s, 16T ~25.5–27.4 tok/s (loaded-ish conditions).
- `perf-check` at `THREADS=16`: PASS (ratios within 50%).

## Review panel

Round 1: R1, R2, Q1 and Q2 all CHANGES_REQUESTED. Fixes landed, then
round 2: R1 APPROVE, R2 APPROVED, Q1 APPROVED, Q2 APPROVED, plus a
fresh APPROVE lane. Carried minors (non-blocking):

- The parity report does not stamp the fallback count; fallback
  evidence is stderr-only (see "Limits").
- KV write drain consistency.
- A `reserve_kv` magnitude-cap comment.

## Deferred to P4b

- Attention decode/prefill kernels.
- GDN recurrent and chunked kernels (the ≤1e-4 recurrent-vs-chunked
  equivalence item travels with them).
- GEMM / GPU prefill, including Qwen3 `matvec_multi`.
- Engine wiring of RMSNorm/RoPE/KV (trait-level only in P4a).
- Per-layer dumps (CPU↔GPU parity harness extension).
- The ≥100 tok/s @2k + VRAM < 2 GB @8k perf gate.
- The CUDA fallback decision (only if the perf gate fails twice).
- Q4_0/Q5_0/F16 GEMV support.

## Limits

- **Single-model backend lifetime.** The weight cache keys tensors
  by composite key and assumes `data` for a given key never changes
  for the backend instance's lifetime; a `WgpuBackend` must not be
  reused across models (`backend/mod.rs`, `wgpu_backend.rs` docs).
- **Per-call buffer uploads in trait ops.** RMSNorm and RoPE upload
  fresh buffers per call in P4a, and each GEMV allocates fresh
  activation/output buffers with a synchronous readback — acceptable
  for the foundations slice, not the P4b graph shape.
- **Vulkan only, DX12 untested here.** `Backends::PRIMARY` permits
  Vulkan/DX12 at runtime, but the P4a evidence (including
  `gpu_check`) is Vulkan on the RTX 3050 Laptop GPU; no DX12 run is
  recorded in this gate.
- **Fallback-0 evidence caveat.** The CLI and `dump_logits` print
  the fallback count only when it is > 0, and the parity report
  header stamps `backend:` but not the fallback count. "Fallback
  count 0 on both flagship wgpu runs" is therefore evidenced by the
  absence of a fallback line in stderr
  (`/var/tmp/opencode/p4a/evidence/gpu-gen-r3-stderr.txt`), not by a
  stamped report field. Unsupported-dtype and Qwen3-prefill
  fallbacks remain possible on other configurations and stay
  counted/logged.
