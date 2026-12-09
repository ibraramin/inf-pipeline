# Session handoff — 2026-12-09 (Session 9, P4a wgpu foundations)

## Objective

Land P4a (founder-approved split of P4): Backend trait + wgpu device
selection, slab weight upload under adapter limits, GPU KV buffers,
quantised GEMV / RMSNorm / RoPE WGSL kernels, and the CPU↔GPU parity
harness foundation — with attention/GDN/GEMM/perf gates deferred to P4b.

## Phase

**P4a — wgpu foundations: DONE** (code `0a08206`; gate report
`docs/parity/p4a-gate.md`). Session opened in the stale sibling
`Inf-Pipeline/` (S1 @ `a71c0fb`); ground-truth check found the P3-closed
base at `Inf-Pipeline-Fixed` @ `2a0e4a7` and the session was moved there.
P4b (attention/GDN kernels, chunked prefill ≤1e-4, per-layer dumps,
≥100 tok/s + VRAM<2 GB@8k gate) is next.

## Decisions made

- **Founder-approved P4 split** — P4a foundations now, remainder P4b;
  recorded in `backend/mod.rs` header, `scripts/parity.sh` header, and a
  roadmap P4 carve-out note. Carried items are disclosed, not dropped.
- **Explicit counted CPU fallback (never silent)** — engines route only
  single-vector `matvec` via `Backend`; unsupported dtypes and qwen3
  `matvec_multi` prefill fall back with a once-per-key log and
  `Model::cpu_fallback_count()` surfaced in CLI/dumper. Panel round 1
  exposed 1692 Q5_K fallbacks on Q4_K_M → Q5_K + BF16 GEMV shaders added;
  final flagship fallback count is 0.
- **Single-model backend lifetime** — weight cache keyed
  `name|dtype|shape|len`; documented invariant on the trait. Reuse across
  models is unsupported.
- **WGPU byte packing** — WGSL has no `u8` storage type; quantised shaders
  use byte-packed `array<u32>` with extraction helpers (semantics identical
  to the `quant.rs` layouts, verified line-by-line by R1 + fresh lanes).

## Verification

| Claim | Command | Observed |
|---|---|---|
| Workspace tests, GPU tests really run | `INF_REQUIRE_GPU=1 INF_THREADS=4 cargo test --workspace` | 121 passed, 0 failed, 3 ignored — `/var/tmp/opencode/p4a/evidence/workspace-tests-r3.txt` |
| Format / lints | `cargo fmt --all -- --check`; `cargo clippy --workspace --all-targets -- -D warnings` | clean (FMT_OK + Finished, `/var/tmp/opencode/p4a/evidence/fmt-clippy.txt`) |
| BF16 GPU parity (strict ≥0.999) | `BACKEND=wgpu MODEL=models/Qwen3.5-0.8B-BF16.gguf TOKENIZER=models/Qwen3.5-0.8B-tokenizer.json COSINE_FLOOR=0.999 OUT=/var/tmp/opencode/parity/qwen3.5-0.8b-bf16-gpu-p4a-r3 scripts/parity.sh` | min cosine 0.999994, top-1 5/5, chat 0.999990 PASS; header `backend: wgpu` |
| Q4_K_M GPU parity (≥0.99, ADR 0009) | `BACKEND=wgpu MODEL=models/Qwen3.5-0.8B-Q4_K_M.gguf TOKENIZER=models/Qwen3.5-0.8B-tokenizer.json COSINE_FLOOR=0.99 OUT=/var/tmp/opencode/parity/qwen3.5-0.8b-q4_k_m-gpu-p4a-r3 scripts/parity.sh` | min cosine 0.998880, top-1 4/5, chat 0.998611 PASS; fallback count 0 |
| CPU regression unchanged | `MODEL=models/Qwen3.5-0.8B-Q4_K_M.gguf TOKENIZER=models/Qwen3.5-0.8B-tokenizer.json COSINE_FLOOR=0.99 OUT=/var/tmp/opencode/parity/qwen3.5-0.8b-q4_k_m-p4a-final-cpu scripts/parity.sh` | 0.998932, top-1 5/5 — bit-identical per-case cosines to P3 |
| Real-tensor GPU verification | `cargo run -q -p inf-engine --example gpu_check -- --model models/Qwen3.5-0.8B-Q4_K_M.gguf` | checked 24 tensors, worst cosine 1.000000 PASS — `/var/tmp/opencode/p4a/evidence/gpu-check-full.txt` |
| GPU end-to-end generation | `inf run --backend wgpu --model models/Qwen3.5-0.8B-Q4_K_M.gguf --tokenizer models/Qwen3.5-0.8B-tokenizer.json --prompt 'Write a short paragraph about a lighthouse keeper and a storm.' --max-tokens 64 --seed 42` | coherent prose, 11.97 tok/s (128-token run: 13.80) — informative only, perf gate is P4b; stderr `/var/tmp/opencode/p4a/evidence/gpu-gen-r3-stderr.txt` |
| CPU bench series | `scripts/bench.sh --with-series` | PASS; 4T 32.07–34.10, 8T 31.95–34.41, 16T 25.50–27.38 tok/s — `/var/tmp/opencode/p4a/evidence/bench-series.txt` |
| Modes regression | `scripts/modes-check.sh --skip-build` (OUT=/var/tmp/opencode/modes/p4a-cpu-regression) | 200 tokens PASS; embedding 0.8902 > 0.7973 PASS |
| Perf tripwire | `THREADS=16 scripts/perf-check.sh` | PASS — all 6 ratios within 50% |
| Review panel | 2 reviewers + 2 requirements lanes + fresh confirmation | Round 1 all CHANGES_REQUESTED → fixes → Round 2 R1 APPROVE, R2 APPROVED, Q1 APPROVED, Q2 APPROVED, fresh APPROVE; zero unresolved blocking findings |
| CPU numerics / north star untouched | `git diff -- crates/engine/src/ops.rs crates/engine/src/quant.rs docs/NORTH-STAR.md` | empty |

No screenshot gate applies: this session changed no user-facing visual
surface (CLI flag only).

Artifacts: `/var/tmp/opencode/p4a/evidence/` (workspace-tests-r3,
parity-cpu-final, gpu-check-full, gpu-gen-r3, bench-series, modes-check,
perf-check), `/var/tmp/opencode/parity/qwen3.5-0.8b-{bf16,q4_k_m}-gpu-p4a-r3/`,
`/var/tmp/opencode/parity/qwen3.5-0.8b-q4_k_m-p4a-final-cpu/`.

## Risks and blockers

- **P4b perf risk stands**: GPU decode is 13.80 tok/s informative-only
  (per-matvec sync); ≥100 tok/s @2k + VRAM<2 GB@8k unmeasured. Two
  failures → CUDA/`cudarc` fallback decision per roadmap.
- GDN shaders unproven (no GDN kernel yet); chunk-64 ≤1e-4 item still open.
- Q4_K_M GPU top-1 exactly at the 4/5 floor (case 0 mismatch); BF16 strict
  oracle carries graph correctness per ADR 0009.
- Parity `report.txt` stamps backend but not fallback count (stderr only);
  DX12 evidence absent (Vulkan/3050M only).
- Alignment audit counter at 9/10 — next session start should run the
  periodic north-star audit before executing.

## Uncommitted files

- Docs/state updates from this session (`p4a-gate.md`, `BENCHMARKS.md`,
  `CHANGELOG.md`, roadmap carve-out, `session-state.json`, this handoff,
  `activeContext.md`) — committed with the closing docs commit.

## Next actions

1. **Session start**: north-star alignment audit (counter 9 → due at ≥10
   after this session; compare active plans, propose retire/re-prioritise).
2. **P4b**: attention decode/prefill + GDN recurrent kernels (match CPU),
   chunked prefill + ≤1e-4 equivalence, engine wiring for RMSNorm/RoPE/KV,
   GPU prefill GEMM; per-layer dump harness (INFL v2).
3. **P4b perf gate**: ≥100 tok/s Q4_K_M @2k idle-median + VRAM <2 GB @8k on
   the 3050M; CUDA fallback decision if failed twice.
4. Fetch Qwen3-Embedding-0.6B before P6 (embedding sanity still on chat
   baseline); AVX-512/NEON blocked on hardware.

## Signposts for the next session

- Plan: `docs/plans/0001-roadmap.md` → **P4 — wgpu backend** (P4a carve-out
  note; remainder is P4b)
- Spec: `docs/specs/0001-product-spec.md` §4; gate report
  `docs/parity/p4a-gate.md`; disposition `docs/adr/0009-p3-gate-disposition.md`
- Last commits: `0a08206` (P4a code) on `2a0e4a7` (P3 closeout)
- Read first: `state/session-state.json`, this file, `docs/activeContext.md`
- Working tree: `/home/shafin/Opencode/Inf-Pipeline-Fixed` (the stale
  `Inf-Pipeline/` sibling is S1-partial — do not work there)
- Gates: `BACKEND=wgpu scripts/parity.sh` (BF16 floor 0.999, Q4_K_M 0.99),
  `INF_REQUIRE_GPU=1 cargo test --workspace`, `THREADS=16 scripts/perf-check.sh`
