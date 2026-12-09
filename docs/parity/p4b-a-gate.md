# P4b-a gate — GPU attention + GDN decode (Session 10)

Code commit: `b0abd9e`.

Scope: the P4b-a slice of the founder-approved P4 split lands GPU
*decode* attention and the GDN recurrent delta step, and wires the
P4a trait-level RMSNorm/RoPE/KV into both engines. P4b-a is not the
P4b perf gate: chunked prefill, GEMM/GPU prefill, per-layer dumps,
and the ≥100 tok/s @2k + VRAM < 2 GB @8k gate remain deferred to
P4b-b (see "Deferred to P4b-b" below), so the GPU tok/s numbers here
are informative-only.

Oracle: llama.cpp `5c28615b8266246ce5859320fad5ca622682e4aa` (CPU),
per-position methodology as in P3/P4a. Assets (SHA-256 verified by
`scripts/fetch-models.sh`, as in `docs/parity/p3-gate.md`):
`Qwen3.5-0.8B-Q4_K_M.gguf` (`bd258782…`), `Qwen3.5-0.8B-BF16.gguf`
(`cedf89af…`), tokenizer (`5f9e4d49…`, stored as
`models/Qwen3.5-0.8B-tokenizer.json`).

## What landed

- `crates/engine/src/backend/shaders/attention_decode.wgsl` on the
  `KvStore` trait: one 128-thread workgroup per query head over the
  GPU KV store — strided Q·K scores with tree reduction, parallel
  softmax (max-reduce, exp, sum-reduce, divide) with probabilities
  stored back into a lazily grown scores scratch
  (`scores[head * scores_cap + t]`, recreated only when a call needs
  more room), then the weighted V sum per owned dim. Grouped heads
  map `kv_head = h / group` (`group = n_head / n_kv`); the optional
  sigmoid gate (`gate_offset`, `head_dim` for Qwen3.5's `[q | gate]`
  layout, `u32::MAX` for none) multiplies the head output per
  element in-kernel. `KvStore` gained `truncate(len)` (attention
  bound reset) and `attention_decode(...)`; `CpuKvStore` is the f32
  reference implementation of both, sharing `validate_attention`
  shape checks with the GPU store.
- `crates/engine/src/backend/shaders/gdn_step.wgsl` behind a new
  per-layer `GdnStore` trait (`Backend::reserve_gdn`): the recurrent
  delta step in CPU `delta_step` order — decay by `exp(gate)`,
  `delta = beta * (v - S^T k)`, rank-1 update `S += delta x k`
  (transposed row-major state), output `S^T q * scale` — as a single
  workgroup per head. The engine maps value heads to grouped q/k
  heads (`kv = head % groups`); only the v slice is per-head.
  Disclosed numerics difference: the GPU kernel accumulates dots in
  f32, the CPU path in f64 (`backend/mod.rs` `dot_f64`). One state
  buffer per head, zero-initialised at reserve, released from the
  VRAM counter on `Drop`; `state_dim > 256` errors (one delta row
  lives in workgroup memory). `CpuGdnStore` is the f64 reference.
- `Backend::rope` gained `head_stride` (heads may be strided wider
  than `head_dim`, e.g. Qwen3.5 queries at stride `2 * head_dim`);
  shared `check_rope`/`rope_partial_cpu` validation rejects
  `head_stride < head_dim` and `rope.wgsl` indexes by the stride.
- Engine wiring (errors propagate — no silent CPU fallback on the
  wired paths):
  - `arch/qwen35.rs` (full path, prefill included because it runs
    token-by-token): big RMSNorms through the backend
    (`attn_norm`, `post_norm`, `output_norm` via `backend_rmsnorm`),
    strided RoPE for q (stride `2 * head_dim`) and k, K/V mirrored
    into the GPU KV store each position, GPU `attention_decode`
    with the sigmoid gate, and per-recurrent-layer `GdnStore::step`
    in `gdn_block` (the host delta state is untouched in GPU mode).
    Session reserves KV + one GDN store per recurrent layer at
    `new`; failures land in `gpu_init_error`, returned at the first
    forward.
  - `arch/qwen3.rs` (decode): big RMSNorms through the backend
    (`attn_norm`, `ffn_norm`, `output_norm`), strided RoPE via the
    backend, K/V mirrored per decode step, GPU `attention_decode`
    (no gate). Prefill stays the host `block_forward` sweep with
    counted `matvec_multi` fallbacks (P4a behaviour); after prefill
    the host rows are synced into the GPU KV store
    (`sync_gpu_kv`) so decode attends over the prompt.
  - GPU KV sessions are capped at 8192 positions in both engines
    (`min(context_length, 8192)` at reserve; see "Limits").
  - `GdnStore::reset` zeroes every head buffer *first*,
    unconditionally, and only then drains pending uncaptured errors
    to the caller — a stale error can no longer leave the previous
    session's recurrent state in place. Session `reset()` in
    Qwen3.5 truncates the GPU KV bound and resets each GDN store,
    recording any failure into `gpu_init_error`, which is
    intentionally sticky across resets (a poisoned session stays
    poisoned instead of silently degrading to CPU).
- Still on the host when a backend is attached (disclosed, unchanged
  from the `backend/mod.rs` module doc): per-head QK RMSNorms,
  embedding-row dequantisation, GDN depthwise conv / sigmoid+softplus
  gates / L2-normalised q|k / gated RMSNorm output, Qwen3 prefill
  norms/RoPE/attention (its `matvec_multi` fallbacks stay counted),
  and sampling.

## Parity vs llama.cpp `5c28615`

| Run | Floor | Min final-position cosine | Top-1 | Chat case |
|---|---|---|---|---|
| BF16, GPU (`BACKEND=wgpu`) | 0.999 strict | **0.999994** | 5/5 | 0.999990 |
| Q4_K_M, GPU r2 (`BACKEND=wgpu`) | 0.99 (ADR 0009) | **0.998785** | 5/5 | 0.998978 |
| Q4_K_M, CPU (P4b r2 regression) | 0.99 (ADR 0009) | **0.998932** | 5/5 | 0.998750 |

Evidence dirs: `/var/tmp/opencode/parity/qwen3.5-0.8b-bf16-gpu-p4b/`,
`/var/tmp/opencode/parity/qwen3.5-0.8b-q4_k_m-gpu-p4b-r2/`, and
`/var/tmp/opencode/parity/qwen3.5-0.8b-q4_k_m-p4b-r2-cpu/`.

Reading: BF16 on GPU clears the strict 0.999 floor at the same
0.999994 as P3/P4a (chat 0.999990). GPU Q4_K_M clears the ADR 0009
floor (≥0.99, top-1 ≥4/5) at 0.998785 with top-1 **5/5** — the P4a
case-0 top-1 miss (GPU 279 vs oracle 7172) is not present in this
run; its case-0 cosine is 0.999669 with top-1 279 on both sides.
The CPU Q4_K_M regression run is again the P3/P4a value (0.998932,
5/5, chat 0.998750), so the GPU wiring did not regress the CPU
baseline. Fallback count 0 on the Qwen3.5 GPU path is deduced, not
stamped — see "Limits".

## Unit tolerances (GPU vs CPU reference stores)

- `attention_decode_matches_cpu_store`: GPU vs `CpuKvStore` cosine
  asserted > 0.99999 for grouped+gated, plain, and early-position
  calls (observed 1.0); also pins truncate rewind and
  `pos >= max_pos` errors.
- `gdn_step_matches_cpu_store_three_steps`: 3 steps × 2 heads,
  output and final state cosines asserted > 0.9999 vs `CpuGdnStore`
  (observed 1.0); oversized/degenerate `reserve_gdn` shapes error.
- `rope_stride_matches_cpu`: strided layout (`head_stride =
  2 * head_dim`) agrees with `rope_partial_cpu` elementwise to
  < 1e-4; `head_stride < head_dim` errors in `gpu_bad_shapes_err`.
- `reserve_kv_huge_errs_and_drop_releases`: absurd
  `reserve_kv` shapes error before allocation; `Drop` returns the
  reservation to the VRAM counter.
- `gdn_reset_zeroes_despite_pending_error`: dirty state + a pending
  uncaptured error → `reset()` still zeroes all heads and returns
  the drained error.

## Generation

wgpu CLI generation completed on the flagship model
(`/var/tmp/opencode/p4b/evidence/gpu-gen.txt` +
`gpu-gen-stderr.txt`): coherent output over GPU-produced logits,
sampling still on the host and unchanged. No separate prose-quality
gate is claimed for P4b-a.

## Tests and gates

| Check | Command | Result |
|---|---|---|
| Workspace tests | `INF_REQUIRE_GPU=1 cargo test --workspace` (GPU tests hard-fail without an adapter under `INF_REQUIRE_GPU=1`) | **127 passed**, 0 failed (119 lib tests; 24 backend tests) — log `/var/tmp/opencode/p4b/evidence/workspace-tests-full.txt` |
| Format / lint | `cargo fmt --check`, `cargo clippy -D warnings` | clean — log `/var/tmp/opencode/p4b/evidence/fmt-clippy.txt` |
| GPU parity (BF16, strict floor) | `BACKEND=wgpu MODEL=models/Qwen3.5-0.8B-BF16.gguf COSINE_FLOOR=0.999 scripts/parity.sh` | min cosine 0.999994, top-1 5/5, chat 0.999990 → PASS |
| GPU parity (Q4_K_M r2, ADR 0009 floor) | `BACKEND=wgpu MODEL=models/Qwen3.5-0.8B-Q4_K_M.gguf COSINE_FLOOR=0.99 scripts/parity.sh` | min cosine 0.998785, top-1 5/5, chat 0.998978 → PASS |
| CPU parity regression (Q4_K_M r2) | `BACKEND=cpu MODEL=models/Qwen3.5-0.8B-Q4_K_M.gguf COSINE_FLOOR=0.99 scripts/parity.sh` | min cosine 0.998932, top-1 5/5, chat 0.998750 → PASS (identical to P3/P4a) |
| CLI GPU generation | `inf run --backend wgpu` (64 tok / 32 tok) | completed; 5.00 / 4.96 tok/s — informative only, see "Performance" |

The workspace total is 127 passed under `INF_REQUIRE_GPU=1`, so the
GPU tests above exercised a real adapter rather than skipping.
Evidence logs: `/var/tmp/opencode/p4b/evidence/{workspace-tests-full.txt,fmt-clippy.txt,gpu-gen-stderr.txt,gpu-gen.txt}`.

## Performance (informative only — gate deferred to P4b-b)

GPU numbers are **not gated** in P4b-a. The P4 roadmap gate
(≥100 tok/s decode Q4_K_M @2k on the 3050M; VRAM < 2 GB @8k) is
deferred to P4b-b with chunked prefill/GEMM and graphed dispatches.

- CLI GPU decode (RTX 3050M): **5.00 tok/s at 64 tokens, 4.96 tok/s
  at 32 tokens** — informative only, and *below* the P4a numbers.
  Each attention/GDN step is a small per-head dispatch with fresh
  q/k/v/out buffer uploads and a blocking readback, on top of the
  P4a per-matvec uploads; that synchronisation, not the kernels'
  arithmetic, dominates. Removing it is the P4b-b perf work.
- CPU CLI reference (unchanged path): 32.79 tok/s at 32 tokens.

## Review panel

Round 1: R1 APPROVE; R2, Q1 and Fresh CHANGES_REQUESTED (Qwen3
decode `ffn_norm` still host-side, GDN reset leaving stale state
behind a pending error, evidence persistence), Q2 CHANGES_REQUESTED
(evidence). Fixes landed (backend `ffn_norm` in Qwen3 decode,
zero-first GDN reset, sticky `gpu_init_error`, persisted evidence
under `/var/tmp/opencode/p4b/evidence/`), then round 2: R1
APPROVED, R2 APPROVE, Q1 APPROVED, Q2 APPROVED, Fresh APPROVED.
Carried minors (non-blocking):

- The parity report does not stamp the fallback count; fallback-zero
  on the Qwen3.5 GPU path is deduced from CLI stderr (see "Limits").
- Qwen3 embedding mode bypasses the session `gpu_init_error` check:
  `embed()` drives `step_hidden(..., None)` directly without a
  session, so a deferred `reserve_kv` failure is never consulted
  there. Library-only: the CLI `inf embed` loads via
  `Qwen3Engine::load` with no backend attached, so it is unaffected
  (checked in `crates/cli/src/main.rs` `cmd_embed`).
- The scores-reuse unit test does not literally grow the scratch
  between its early-position calls (the first call in the test is
  already at the largest position), so the grow path is covered by
  code inspection, not by that assertion.

## Deferred to P4b-b

- Chunked GDN prefill and its ≤1e-4 recurrent-vs-chunked equivalence
  item (recurrent per-token prefill ships in both engines).
- GEMM / GPU prefill, including Qwen3 `matvec_multi` and Qwen3
  prefill attention/norms/RoPE on GPU.
- Per-layer dumps (CPU↔GPU parity harness extension).
- The ≥100 tok/s @2k + VRAM < 2 GB @8k perf gate, with the
  dispatch/readback reduction it needs.
- Wider GPU shape coverage: unit tests exercise `head_dim` 16
  (attention) / 64 (RoPE stride) and `state_dim` 128 (GDN);
  `head_dim > 128` and `state_dim ≠ 128` need unit coverage before
  they are claimed.

## Limits

- **8192-position GPU KV cap.** Both engines reserve
  `min(context_length, 8192)` positions for the GPU KV store; store
  writes/attention at or beyond the reserved `max_pos` return an
  error, which propagates (Qwen3.5 resets the session on a
  mid-forward error; Qwen3 rolls the step back). Sessions longer
  than 8192 positions on a backend-attached engine therefore fail
  at the cap instead of running — the CPU path is unaffected.
- **Fallback-0 evidence caveat (carried from P4a).** The CLI prints
  the fallback count only when it is > 0, and the parity report
  stamps `backend:` but not the fallback count. "Fallback zero on
  the Qwen3.5 GPU path" is deduced from the CLI stderr artifact
  (`/var/tmp/opencode/p4b/evidence/gpu-gen-stderr.txt`, 2 lines —
  backend banner + run summary, no fallback line) plus the sole
  dtype-gated count site in `arch/qwen35.rs` `matvec` (the only
  `note_backend_fallback_key` call; BF16/Q4_K_M weights are
  GPU-supported dtypes, so that branch never fires on these runs).
  The parity report itself does not stamp the count — same caveat
  as P4a. Unsupported-dtype matvecs and Qwen3 prefill `matvec_multi`
  remain counted/logged CPU fallbacks on their paths.
- **Vulkan only, DX12 untested here.** `Backends::PRIMARY` permits
  Vulkan/DX12 at runtime, but the P4b-a evidence is Vulkan on the
  RTX 3050 Laptop GPU (see `gpu-gen-stderr.txt`); no DX12 run is
  recorded in this gate.
- **f32 GPU delta accumulation.** GPU GDN dots accumulate in f32
  where the CPU reference accumulates in f64; the unit gate is
  cosine > 0.9999 over 3 steps, and end-to-end parity above is the
  evidence for the flagship shapes — long-horizon drift at other
  shapes/steps is not measured here.
- **Single-model backend lifetime (carried from P4a).** A
  `WgpuBackend` serves one model; weight-cache keys assume `data`
  for a given key never changes over the instance's lifetime.
