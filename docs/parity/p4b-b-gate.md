# P4b-b gate — chunked GDN, GPU GEMM, per-layer dumps, perf (Session 11)

Code commits: `3267b22` (feat) + `216982e` (INFL reader tests) on
`0699d0d` (Session 11 alignment audit, committed *before* any P4b-b
code, as required).

Scope: the remainder of P4 after the founder-approved P4a/P4b-a
splits. **Headline result: the P4 correctness items land (chunked
equivalence, GPU GEMM prefill, per-layer dumps, stamped fallback
counts), but the perf gate is NOT met** — decode is 4.80 tok/s
median against the ≥100 tok/s @2k target (first gated attempt;
VRAM component passes). Per the roadmap this needs a founder
decision (sync-removal redesign in wgpu vs the written cudarc
fallback vs renegotiation) before a second gated attempt. No
silent CPU-only flagship, and no perf pass is claimed anywhere.

Oracle: llama.cpp `5c28615b8266246ce5859320fad5ca622682e4aa` (CPU),
per-position methodology as in P3/P4a/P4b-a. Assets as in
`docs/parity/p4b-a-gate.md`, plus `Qwen3-0.6B-Q4_K_M.gguf` /
`Qwen3-0.6B-tokenizer.json` (symlinks into the sibling tree's
`models/`, SHA-256 verified in P1/P2).

## Session 11 alignment audit (before code)

Counter was 10 ≥ 10 (due). Compared roadmap P4–P10 against
`docs/NORTH-STAR.md` (founder-owned, **not edited**): no phase
retired or reprioritised — P4b-b serves the north-star GPU
correctness/perf/VRAM metrics and P5–P10 map to the v1.0
definition. Flagged for the founder (recorded in
`state/session-state.json` decision 73, no agent edit):
stale "Phase 0" stage wording; mean-cosine ≥0.999 metric vs the
ADR 0009 BF16-strict/Q4≥0.99 protocol; "no CUDA-only backend"
non-goal vs the roadmap's cudarc fallback clause. Schedule risk
recorded: Session 11 of ~18 nominal with P5–P10 remaining —
re-estimate at closeout. Counter reset to 0 in `0699d0d`;
decision/risk/next-action appended (arrays append-only).

## What landed

1. **Chunked GDN prefill (CPU) + equivalence** — `delta_step_chunked`
   (`arch/qwen35.rs`, `GDN_CHUNK_SIZE = 64`): per chunk, cumulative
   decay `gc`, strict-lower `L[i][j] = beta_i·(k_i·k_j)·exp(gc_i−gc_j)`,
   forward-substitution (triangular) solves for `U = (I+L)⁻¹(β·v)`
   and `W = (I+L)⁻¹(β·exp(gc)·k)`, `v' = U − W·S0`, chunk outputs
   from decayed `S0` plus intra-chunk `qk·v'` terms, whole-chunk
   decay + rank-1 state update — f64 throughout, transposed state
   layout identical to recurrent `delta_step` (chunk-1 reduces to
   it exactly). Wired in via `gdn_block_batched` (sequence conv on a
   cloned history with exact recurrent tap/shift order and
   write-back, per-head gather with `head % ssm_groups`) and a
   layer-wise CPU `forward_prefill_batched` used by
   `prefill`/`prefill_all` **only for CPU sessions**
   (`cpu_batched_eligible`: no backend or `reference_f32`, and no
   GPU KV/GDN stores). **Scope boundary:** GPU sessions keep the
   token-by-token recurrent prefill (GPU GDN store) — chunked GPU
   prefill is *not* implemented; CPU↔GPU parity below covers both
   paths end-to-end. Equivalence tests
   (`chunked_matches_recurrent_multi_chunk` C=130 chunk-64 +
   `chunked_edges_match_recurrent` C∈{1,5,63,64,65}, chunk=1,
   β=0/g=0) assert outputs and final state within
   `1e-4 · max(1, max|ref|)` of the recurrent loop — i.e. a 1e-4
   absolute floor for small magnitudes, relative beyond that
   (stricter than a pure-relative reading for |ref| < 1). The
   remaining roadmap item "chunked equals recurrent" is satisfied
   for the CPU kernel and CPU batched prefill at this tolerance
   form.
2. **GPU prefill GEMM** — `Backend::matvec_multi` (trait default =
   shape-checked per-token loop; `CpuBackend` overrides with
   `ops::matvec_multi`). `WgpuBackend::matvec_multi` generalises
   the six existing GEMV shaders with a token dimension
   (`n_tokens`, `act_stride`, `out_stride` params; workgroup y =
   token): one activation upload (per-token quantized activations
   concatenated), cached weights, one submit, one readback per
   projection for the whole prompt batch. Single-token `matvec`
   is a `n_tokens=1` wrapper — byte-identical path. Qwen3 engine
   routing: supported dtype + backend → GPU `matvec_multi`, errors
   propagate, **no fallback count**; unsupported dtype →
   counted fallback (counter increments per call, stderr line
   once per dtype/key) + CPU; `reference_f32` →
   dequant path, uncounted (as before). **Scope boundary:** Qwen3
   prefill *attention/norms/RoPE* stay host in `block_forward`
   (projections only are GEMM'd); post-prefill GPU-KV sync is
   unchanged. `embed()` now builds an internal `Qwen3Session` and
   surfaces `gpu_init_error` via `check_gpu_init()` instead of
   bypassing it (CPU/no-backend behaviour identical).
   `gpu_check` remains a matvec smoke check and is **not** claimed
   as per-layer evidence (see item 3).
3. **Per-layer dump harness** — trace hooks on both engines
   (post-FFN residual per layer: Qwen3 `step_hidden` `[n_embd]` +
   `block_forward` `[n_tokens, n_embd]`; Qwen3.5 `forward_token`
   `[n_embd]` + batched prefill `[T, n_embd]`),
   `Model::set_layer_trace`, INFL **v2** format in `parity.rs`
   (magic/version/n_records; per record u16 name, ndim+dims,
   n_elems, f32 data; reader rejects bad magic, version≠2,
   truncation, dims overflow, n_elems mismatch, trailing bytes;
   writer validates before writing), `examples/dump_layers.rs`
   (decode-driven, records for one chosen token position), and
   `scripts/parity/compare_layers.py` (per-record cosine/max-abs,
   `first_divergence` localisation, exit 0/1/2). CPU-vs-GPU
   Q4_K_M dump compare: all 24 layers cosine ≥ 0.999076 at floor
   0.999, `first_divergence: none` (evidence below).
4. **`scripts/parity.sh` fallback stamp** — both `dump_logits`
   invocations redirect stderr to `$OUT/rust.stderr` /
   `$OUT/chat-rust.stderr`; `report.txt` now stamps
   `cpu_fallback_matvecs: N` (and the chat-case count) parsed
   from the dumper's numbered final line (`backend: N CPU
   fallback matvec(s)`, printed iff N > 0), defaulting to 0 when
   absent — and to `unknown` if per-key fallback lines exist
   without a count line, so a non-zero fallback can never stamp
   a silent 0 (extraction tested on synthetic stderr samples:
   numbered → 7, per-key-only → unknown, clean → 0). This closes
   the P4a/P4b-a "deduced, not stamped" caveat on every run below.
5. **Perf gate attempt** — see Performance: tok/s **not met**,
   VRAM met, TTFT@2k unmeasured.

## Parity vs llama.cpp `5c28615`

| Run | Floor | Min final-position cosine | Top-1 | Chat case | Fallback (stamped) |
|---|---|---|---|---|---|
| Qwen3.5 BF16, GPU | 0.999 strict | **0.999994** | 5/5 | 0.999990 | 0 |
| Qwen3.5 Q4_K_M, GPU | 0.99 (ADR 0009) | **0.998785** | 5/5 | 0.998978 | 0 |
| Qwen3.5 Q4_K_M, CPU (batched chunked prefill) | 0.99 | **0.998923** | 5/5 | 0.998483 | 0 |
| Qwen3-0.6B Q4_K_M, GPU (GEMM prefill route) | 0.99 | **0.996688** | 5/5 | 0.998523 | **0** (was counted per projection) |

Evidence dirs: `/var/tmp/opencode/parity/qwen3.5-0.8b-{bf16-gpu,q4_k_m-gpu,q4_k_m}-p4bb*`,
`/var/tmp/opencode/parity/qwen3-0.6b-q4_k_m-gpu-p4bb/`.

Reading: GPU flagship numbers are identical to P4b-a. CPU Q4_K_M
moves 0.998932 → 0.998923 (chat 0.998750 → 0.998483) — the f64
chunked accumulation reorders rounding vs the f32 recurrent path;
both are far above the 0.99 floor with top-1 5/5, and this is the
model-level chunked-vs-recurrent equivalence observation. The
Qwen3 GPU run is the GEMM evidence: 0.996688/5-5 with stamped
fallback 0 (P4a/P4b-a counted one fallback per prefill projection
there).

## Per-layer dumps

`dump_layers --prompt "The capital of France is"` (token index 4,
the last prompt token) on Qwen3.5-0.8B Q4_K_M, CPU vs wgpu,
compared with `compare_layers.py --cosine-floor 0.999`: 24 records
(`layer_0`..`layer_23`, shape `[1024]`), cosines 1.000000 →
0.999076 (layer_23), `first_divergence: none`. Evidence:
`/var/tmp/opencode/p4b-b/evidence/dump-layers-{cpu,gpu}.bin`,
`compare-layers-cpu-vs-gpu.txt`. This is a last-prompt-token
(token index 4) decode trace (the harness's documented
semantics), not a
whole-prompt trace; batched-path hooks record `[T, n_embd]` and
must be compared like-for-like.

## Tests and gates

| Check | Result |
|---|---|
| `cargo fmt --all -- --check` | clean — `/var/tmp/opencode/p4b-b/evidence/fmt.txt` (empty, exit 0) |
| `cargo clippy --workspace --all-targets -- -D warnings` | clean — `clippy.txt` |
| `INF_REQUIRE_GPU=1 cargo test --workspace` | **138 passed**, 0 failed, 3 ignored (130 lib incl. chunked ×2, INFL v2 ×7 + trace_push ×1, gemv_multi ×1) — `workspace-tests-full.txt` |
| Parity (4 runs, table above) | PASS ×4, fallback stamped 0 |
| Per-layer compare | PASS, `first_divergence: none` |
| `scripts/modes-check.sh` | PASS (200 tok; embedding paraphrase 0.8902 > unrelated 0.7973 via the session-routed embed path) |
| `scripts/bench.sh --with-series` | PASS (kernel gate, Q4_K self-parity, 4T/8T/16T decode series) |
| `THREADS=16 scripts/perf-check.sh` | PASS — all ratios within 50% (no baseline re-record needed; CPU decode kernels unchanged) |

## Performance — gate NOT met (tok/s), VRAM met

- **Decode tok/s: FAIL.** RTX 3050M, `--backend wgpu`, Qwen3.5-0.8B
  Q4_K_M, seed 42, three repeats: 4.86 / 3.73 / 4.80 tok/s,
  **median 4.80 tok/s** (`gpu-gen-run{1,2,3}.stderr`) vs the
  ≥100 tok/s @2k gate. Caveat, stated plainly: these are
  25-token-prompt 128-token runs, not a 2k-context run — a 2k
  prefill at the same per-token sync cost would take minutes per
  repeat. The rate is dominated by per-op blocking readbacks
  (~10–12 synchronisations per layer per token in both engines,
  GEMM prefill notwithstanding — decode still stages every op
  through host buffers), so context length changes the attention
  kernel time, not the sync count; the short-prompt median is an
  upper-bound-style measurement for the @2k figure, not a
  substitute measurement of it. The gate as written is not met
  under either reading.
- **VRAM: PASS.** During a wgpu run (512-token generation sampled
  at ~15 s): per-process `used_gpu_memory` **1541 MiB**, whole-GPU
  1556 MiB (`vram-sample3.txt`) — < 2 GB, with GPU KV reserved at
  the 8192-position cap (the session cap, so the resident set is
  the @8k set plus weights).
- **TTFT @2k (< 1 s, north-star): unmeasured.** Not claimed. At
  the measured per-token cost it cannot be met by the current
  token-by-token GPU prefill; Qwen3 GEMM prefill improves
  projections only.
- **Counting the failures:** P4a (13.80 tok/s) and P4b-a
  (~5 tok/s) were explicitly informative-only under the
  founder-approved split, so this is the **first gated attempt**.
  Roadmap contract: fail twice → CUDA via cudarc fallback; if no
  GPU backend can run the hybrid within budget, stop and
  renegotiate with the founder. **Decision needed before P5:**
  (a) one more wgpu attempt scoped to removing per-op sync
  (device-resident residual stream / batched submission — an
  architectural redesign, not an incremental tweak), (b) trigger
  the cudarc fallback ADR (needs founder clarification against
  the north-star "no CUDA-only backend" non-goal — cudarc would
  be *additional* to wgpu, subject to that decision), or
  (c) renegotiate the perf target/scope. Until then P4 stays
  open on the perf item only; correctness items above are closed.

## Review panel

Round 1 (2 reviewers + 2 requirements lanes, `0699d0d..3267b22`):
R1 APPROVE (chunked math/batched semantics verified at
`qwen35.rs` lines), R2 APPROVED (WGSL uniform/strides/dispatch
limits, trait contract, INFL robustness verified; two
non-blocking notes), Q1 APPROVED (verbatim queue satisfied;
observations: chunked prefill is CPU-batched only, embed() is
stricter than the old bypass), Q2 CHANGES_REQUESTED on evidence
hygiene only (missing fmt artifact, INFL test sub-count, VRAM
number presentation, chunked-scope and tolerance wording, perf
disclosure). Fixes landed: fmt evidence captured
(`/var/tmp/opencode/p4b-b/evidence/fmt.txt`), bad-magic and
trailing-bytes INFL reader tests added (`216982e`, suite now
138), VRAM samples saved to file with per-process/whole-GPU
numbers distinguished, and this report's scope/perf wording.
Confirmation round: Q2 APPROVED (all round-1 evidence gaps
closed; numbers verified line-for-line against artifacts), R2
APPROVED (new INFL tests exercise the exact reader paths;
multi-token dispatch claim verified not overstated), fresh lane
APPROVE after its stamp finding was resolved on the evidence —
the dumper's numbered final line
(`dump_logits.rs:272-275`, printed iff fallbacks > 0) matches
the `parity.sh` regex, synthetic extraction tests
(numbered → 7, per-key-only → unknown, clean → 0) pass, and the
patched script re-stamps 0 correctly end-to-end; the lane
recorded its round-1 premise as incomplete. A second fresh
whole-diff lane also APPROVED with no findings. Panel closed:
zero unresolved blocking findings, ≥1 APPROVE per family.

## Deferred / limits (explicit)

- Perf gate tok/s unmet (above) — founder decision pending;
  second gated failure triggers the cudarc/renegotiate contract.
- GPU chunked GDN prefill (WGSL chunked kernel + GPU batched
  prefill for Qwen3.5) not implemented — GPU sessions prefill
  recurrent per token; CPU chunked path proven equivalent.
- Qwen3 prefill attention/norms/RoPE still host (GEMM covers
  projections); Qwen3.5 GPU prefill still token-by-token.
- Batched-token GEMM unit evidence covers Q4_K and Q8_0
  (`gemv_multi_q4_k_and_q8_0_match_cpu`, plus the Qwen3 Q4_K_M
  model run); Q5_K/Q6_K/F32/BF16 multi-token dispatch shares the
  identical host dispatch and per-shader token indexing verified
  in review, but has no dedicated multi-token unit test yet
  (their single-token paths are covered by the existing GEMV
  tests and BF16 GPU parity).
- TTFT @2k unmeasured; @2k-context decode rate unmeasured
  (short-prompt upper-bound argument disclosed above).
- GPU KV 8192-position cap unchanged; DX12 still untested
  (Vulkan evidence only); per-step sync root cause unchanged
  for decode (staging-buffer reuse and device-resident chaining
  both skipped as not trivially safe in this burst).
- Carried from before: embedding sanity still on the
  Qwen3-0.6B chat baseline (fetch Qwen3-Embedding-0.6B before
  P6); AVX-512/NEON blocked on hardware.
