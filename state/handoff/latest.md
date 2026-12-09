# Session handoff — 2026-12-09 (Session 16, P4 comparator + (b2-wgpu) device spike)

## Objective

Founder P4 perf decision execution after ADR 0013: first
the comparator-first pick (measure pinned llama.cpp GPU
offload on the 3050M before re-picking (c)/(b2)), then the
resulting (b2-wgpu) pick — a spike-first wgpu
device-resident redesign candidate with pre-stated kill
lines (GEMV chain ≤7.5 ms/token; batched-GDN +
attention@2k + norms/RoPE ≤2.5 ms/token) before any
production commitment. No production backend, no second
gated perf attempt, no P5 GPU claim, no TTFT claim for
this engine.

## Phase

**P4: perf item still OPEN, failure #1 stands; (b2-wgpu)
spike milestone KILLed.** Comparator (ADR 0014): llama.cpp
Vulkan decodes the flagship GGUF at 134.00 tok/s @d2048 —
the ≈62 GB/s plateau is kernel-structure-bound. Device
spike (ADR 0015): our wgpu kernel set in decode shape
projects 55.27–62.00 ms/token — both kill lines missed in
all six runs. Working tree:
`/home/shafin/Opencode/Inf-Pipeline-Fixed`. Alignment
audit counter 5 at start (not due), now 6. NORTH-STAR.md
untouched (founder-owned).

## Decisions made

- **Founder comparator-first pick** at the ADR 0013 gate
  (option 3 of the presented (c)/(b2)/comparator gate):
  test the weakest assumption behind the (c)
  recommendation. Pinned llama.cpp `5c28615` built
  separately with Vulkan in `/var/tmp` (user-local
  Khronos header clones, no sudo/install; existing CPU
  build untouched): **tg128 140.95 ± 1.41 tok/s, tg128
  @d2048 134.00 ± 1.54 tok/s** (r5), CPU control same
  binary 39.14 tok/s; verbose confirms NVIDIA device,
  all layers + KV on Vulkan0. ≈69.5 GB/s end-to-end
  equivalent at 518,934,528 B/token — above the 69 GB/s
  line our spikes plateaued at. (c) feasibility case
  withdrawn; comparator is Vulkan, so CUDA (b2) got no
  support.
- **Founder re-pick (b2-wgpu)** at the re-pick gate:
  spike-first wgpu device-resident candidate. Weakest
  assumption stated at the gate: llama's Vulkan advantage
  transfers through wgpu — **not borne out for this
  kernel set** (below).
- **Bounded device spike** (spike-only `DeviceChain` API
  in wgpu_backend.rs, `gdn_step_batched.wgsl` 1
  dispatch/layer for 18×16 GDN heads, `quantize_q8k.wgsl`
  device activation quantizer, `gpu_device_spike.rs`
  example; production routing/trait/arch unchanged —
  one production-visible change: `WgpuKvStore.len`
  `Arc<Mutex<usize>>` with submit-deferred spike writes,
  semantics panel-traced): Part A GEMV chain over all
  151 quantized tensors (exactly 518,934,528 B) **16.49–
  20.57 ms/token (25.2–31.5 GB/s)**, record 1.0–1.4 ms;
  Part B batched GDN **5.52–6.07 ms** (vs census 93.9 ms
  sequential); Part C attention@2048 **26.94–27.03 ms**
  (~1.9 GB/s effective — current kernel structure,
  correctly scoped at kv_dim=512×6 layers); Part D
  RMSNorm+RoPE **5.47–8.65 ms**; projected **55.27–
  62.00 ms/token vs ≤10 PASS — KILL both lines, all six
  runs**, record-excluded still fails (17.12 / 39.07 ms
  recomputed by Q2). Correctness: CPU `dot_row` anchors
  cosine ≥0.999991 (rel-RMS ≤4.2e-3), sync/batched/
  attention/norm anchors 1.000000.

## Verification

| Claim | Command | Observed |
|---|---|---|
| Comparator GPU decode | `GGML_VK_VISIBLE_DEVICES=1 llama-bench -m models/Qwen3.5-0.8B-Q4_K_M.gguf -ngl 99 -p 512 -n 128 -r 5 [-d 2048]` (build-vulkan @5c28615) | tg128 140.95 ± 1.41; @d2048 134.00 ± 1.54 tok/s; pp2048 5534.80 — `/var/tmp/opencode/p4-comparator/vulkan-{pp512-tg128-r5,depth2048-r5,pp2048-r3}.txt` |
| Comparator CPU control + offload proof | same binary `-ngl 0 -t 8 -r 3`; verbose `-v` run | CPU tg128 39.14 ± 1.18; 25/25 layer assignments + KV on Vulkan0 (NVIDIA) — `cpu-pp512-tg128-r3.txt`, `vulkan-verbose.txt` |
| Device spike verdict (6 runs) | `cargo run --release -p inf-engine --example gpu_device_spike -- --model models/Qwen3.5-0.8B-Q4_K_M.gguf --reps 7 --warmup 3` | GEMV 16.49–20.57 ms, other 38.02–41.42 ms, projected 55.27–62.00 → KILL ×6 — `/var/tmp/opencode/p4-device-spike/{spike-run1..3,spike-fix-run,orchestrator-verify,orchestrator-verify2}.log` |
| Recording not the cause | record_ms split printed per part (fix log + verify2) | A 1.04–1.39 ms of 18.16–20.57; B/C ~0.03; D 0.28–0.38 — Q2 recomputed record-excluded 17.12 + 39.07 ms still fails both lines |
| Workspace tests, GPU really runs | `INF_REQUIRE_GPU=1 cargo test --workspace` (in task gate) | 141 passed — `task-gate-final.txt` (gate OK 3/3) |
| Format / lints | `cargo fmt --all -- --check`; `cargo clippy --workspace --all-targets -- -D warnings` (in task gate) | PASS ×3 |
| Scope / production unchanged | `git status --short` / diff stat at gate time; grep spike API in arch/cli/server | 1 modified (wgpu_backend.rs) + 3 new (example, 2 shaders) code files; no arch/trait/routing/Cargo/NORTH-STAR changes; production matvec still routes gemv2=false; sibling trees untouched |

| Review panel | 2 reviewers + 2 requirements lanes (parallel, disjoint focuses) | Round 1: R1/R2 APPROVE_WITH_NOTES, Q1/Q2 CHANGES_REQUESTED (non-blocking). Fixes: CPU dot_row Part A anchors, printed numeric margins + Part B state lines, record/submit split + prose softened, #[doc(hidden)] spike types, per-chain act_q8k cache, submit-deferred KV len (Arc<Mutex>), quantize tie comment corrected; verdict unchanged. Reruns: Q1 APPROVED, Q2 APPROVED, fresh APPROVE_WITH_NOTES (production-safety of Arc<Mutex> len traced; KILL + spike-only survive). Zero unresolved blockers; ≥1 APPROVE per family. Residual non-blocking notes: no test pins deferred-KV contract, spike caches unbounded (spike-only), make_pipeline_optional lacks error scope, batched-GDN s>128 iteration unexecuted, quantize dispatch lacks 65535 chunking (unreachable at model dims). |

Parity/perf-check correctly not run (Q1/Q2-verified
pattern from ADR 0013): production routing untouched by
the spike-only API, so no per-layer or ratio claim
arises. No screenshot gate applies: no user-facing
visual surface changed (kernel spike + docs only).

## Risks and blockers

- **Founder P4 perf next pick pending** ((b3)
  single-token-shaped kernel spike vs (c) renegotiate
  on schedule grounds vs (b2-cuda), per ADR 0015) —
  blocks closing P4 and any second gated attempt / P5
  GPU claim, not other work.
- Evidence now splits cleanly: hardware/wgpu-API path
  can exceed the line (llama Vulkan 134 tok/s @d2048);
  our current kernels cannot in decode shape (gemv2
  batch-tuned at tokens=64 runs 25–32 GB/s single-token;
  attention kernel ~1.9 GB/s effective). A (b3) is a
  kernel-structure project (single-token GEMV shapes +
  tiled attention), larger than the graph/API work just
  killed.
- Carried: schedule re-estimate P5–P10 still owed (S16
  of ~18 nominal); embedding fetch before P6;
  AVX-512/NEON hardware; DX12 untested; GPU KV 8192
  cap; this engine TTFT@2k unmeasured (comparator
  pp2048 ≈0.37 s is llama.cpp's, indicative only).

## Uncommitted files

- Code + docs committed at EOL (see git log after this
  session); evidence logs under
  `/var/tmp/opencode/p4-comparator/` and
  `/var/tmp/opencode/p4-device-spike/`; llama.cpp
  build-vulkan tree + header clones under
  `/var/tmp/opencode/` (not in repo).

## Next actions

1. **Founder P4 perf next pick** — (b3) single-token-
   shaped WGSL kernel spike (same ≤7.5/≤2.5 ms kill
   lines) vs (c) renegotiate ≥100 tok/s @2k on schedule
   grounds vs (b2-cuda) (`docs/adr/0015-p4-device-spike-kill.md`
   §Consequences). Required before any second
   perf-gate attempt.
2. P5 (server/integration) may proceed on CPU parity
   evidence; it must not claim the ≥100 tok/s GPU gate.
3. Fetch Qwen3-Embedding-0.6B before P6; schedule
   re-estimate.

## Signposts for the next session

- Plan: `docs/plans/0001-roadmap.md` → **P4** (Session 16
  comparator + device-spike note); spec
  `docs/specs/0001-product-spec.md` §4/§6
- Gates/ADR: `docs/adr/0015-p4-device-spike-kill.md`,
  `docs/adr/0014-p4-llama-vulkan-comparator.md`,
  `docs/adr/0013-p4-cudarc-spike.md`,
  `docs/adr/0012-p4-a3-tuning-kill.md`,
  `docs/parity/p4b-b-gate.md` (failure #1),
  `docs/BENCHMARKS.md` → P4 comparator + device-spike sections
- Read first: `state/session-state.json`, this file,
  `docs/activeContext.md`
- Evidence: `/var/tmp/opencode/p4-comparator/` (llama-bench
  logs, verbose offload proof), `/var/tmp/opencode/p4-device-spike/`
  (6 spike runs, task-gate-final.txt OK 3/3 141 tests);
  build tree `/var/tmp/opencode/llama.cpp/build-vulkan`
- Gates to run: `INF_REQUIRE_GPU=1 cargo test --workspace`
  (141), `cargo fmt --all -- --check`,
  `cargo clippy --workspace --all-targets -- -D warnings`,
  spike rerun: `cargo run --release -p inf-engine --example gpu_device_spike -- --model models/Qwen3.5-0.8B-Q4_K_M.gguf --reps 7 --warmup 3`
