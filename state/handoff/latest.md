# Session handoff — 2026-12-09 (Session 10, P4b-a GPU attention + GDN)

## Objective

Land P4b-a (founder-approved full scope incl. GDN kernel): attention-decode
and GDN recurrent WGSL kernels behind `KvStore`/`GdnStore` traits, engine
wiring of big RMSNorms/RoPE/GPU-KV in qwen35 + qwen3 decode, with errors
propagating and only enumerated counted CPU fallbacks.

## Phase

**P4b-a: DONE** (code `b0abd9e`; gate `docs/parity/p4b-a-gate.md`).
Session 10 continued in the Session 9 session per founder instruction.
Working tree: `/home/shafin/Opencode/Inf-Pipeline-Fixed` (never the stale
`Inf-Pipeline/` sibling). Remainder of P4 (chunked prefill, GEMM prefill,
per-layer dumps, perf/VRAM gate) is P4b-b.

## Decisions made

- **GDN stores are per-layer** (mirrors host `GdnState`); single session
  store cannot address per-layer recurrent state.
- **"Counted fallback if mismatch" = dev-time tolerance gating** (unit
  tests vs CPU store + parity gates). Runtime mismatch detection would
  need dual-compute shadow state — not in scope; errors propagate instead
  (Q1 round 2 accepted this disposition with reasoning in the gate doc).
- **GDN reset: zero-first, then drain; session poisoning is sticky.**
  A reset-time store error sets `gpu_init_error` permanently rather than
  silently reusing stale delta state; `reset()` deliberately never clears
  it (init failures cannot be cured by reset).
- **GPU KV session cap 8192 positions** (`min(context, 8192)`); exceeding
  errors instead of falling back. VRAM evidence needed to raise it.
- **qwen3 prefill→decode KV sync**: host `block_forward` stays, then all
  rows are copied into the GPU store before decode attends.

## Verification

| Claim | Command | Observed |
|---|---|---|
| Workspace tests, GPU really runs | `INF_REQUIRE_GPU=1 INF_THREADS=4 cargo test --workspace` | 127 passed, 0 failed, 3 ignored (119 lib, 24 backend) — `/var/tmp/opencode/p4b/evidence/workspace-tests-full.txt` |
| Format / lints | `cargo fmt --all -- --check`; `cargo clippy --workspace --all-targets -- -D warnings` | clean — `/var/tmp/opencode/p4b/evidence/fmt-clippy.txt` |
| BF16 GPU parity (strict ≥0.999) | `BACKEND=wgpu MODEL=models/Qwen3.5-0.8B-BF16.gguf TOKENIZER=models/Qwen3.5-0.8B-tokenizer.json COSINE_FLOOR=0.999 OUT=/var/tmp/opencode/parity/qwen3.5-0.8b-bf16-gpu-p4b scripts/parity.sh` | min 0.999994, top-1 5/5, chat 0.999990 PASS |
| Q4_K_M GPU parity (≥0.99 ADR 0009) | `BACKEND=wgpu MODEL=models/Qwen3.5-0.8B-Q4_K_M.gguf TOKENIZER=models/Qwen3.5-0.8B-tokenizer.json COSINE_FLOOR=0.99 OUT=/var/tmp/opencode/parity/qwen3.5-0.8b-q4_k_m-gpu-p4b-r2 scripts/parity.sh` | min 0.998785, top-1 5/5, chat 0.998978 PASS |
| CPU regression unchanged | `MODEL=models/Qwen3.5-0.8B-Q4_K_M.gguf TOKENIZER=models/Qwen3.5-0.8B-tokenizer.json COSINE_FLOOR=0.99 OUT=/var/tmp/opencode/parity/qwen3.5-0.8b-q4_k_m-p4b-r2-cpu scripts/parity.sh` | 0.998932, 5/5 — identical to P3/P4a |
| Attention/GDN unit parity | `INF_REQUIRE_GPU=1 cargo test -p inf-engine backend` | 24 passed; attention cos >0.99999, GDN 3-step out/state >0.9999 vs CPU stores (observed 1.0); reset regression `gdn_reset_zeroes_despite_pending_error` ok |
| GPU generation (informative) | `inf run --backend wgpu --model models/Qwen3.5-0.8B-Q4_K_M.gguf --tokenizer models/Qwen3.5-0.8B-tokenizer.json --prompt 'Write a short paragraph about a lighthouse keeper and a storm.' --max-tokens 32 --seed 42` | coherent, 4.96 tok/s; stderr exactly 2 lines, no fallback line — `/var/tmp/opencode/p4b/evidence/gpu-gen-stderr.txt` (perf gate is P4b-b) |
| Review panel | 2 reviewers + 2 requirements + fresh | Round 1: R1 APPROVE, R2/Q1/Q2/Fresh CHANGES_REQUESTED → fixes → Round 2: R1 APPROVED, R2 APPROVE, Q1 APPROVED, Q2 APPROVED, fresh APPROVED; zero blockers |

No screenshot gate applies: no user-facing visual surface changed.

## Risks and blockers

- **Alignment audit DUE at Session 11 start** (counter 10 ≥ 10): compare
  active plans vs north-star, propose retire/re-prioritise, reset counter.
- P4b-b remainder open: chunked prefill ≤1e-4, GEMM prefill, per-layer
  dumps, ≥100 tok/s + VRAM<2 GB@8k gate (P4b-a GPU ~5 tok/s due to
  per-step sync; two failures → CUDA decision).
- GPU KV 8192 cap; parity report doesn't stamp fallback count (deduced
  from CLI stderr, same caveat as P4a); DX12 untested (Vulkan evidence).

## Uncommitted files

- Docs/state EOL updates from this session — committed with the closing
  docs commit.

## Next actions

1. **Session 11 start: north-star alignment audit** (counter due), then
   P4b-b: chunked GDN prefill + equivalence test.
2. P4b-b: GPU prefill GEMM (qwen3 `matvec_multi`) + prefill attention;
   per-layer dump harness (INFL v2).
3. P4b-b perf gate: ≥100 tok/s Q4_K_M @2k idle-median, VRAM <2 GB @8k;
   capture dumper stderr in `parity.sh` (fallback count in report).
4. Fetch Qwen3-Embedding-0.6B before P6; AVX-512/NEON blocked on hardware.

## Signposts for the next session

- Plan: `docs/plans/0001-roadmap.md` → **P4** (P4a/P4b-a carve-out notes;
  remainder = P4b-b); spec `docs/specs/0001-product-spec.md` §4
- Gates: `docs/parity/p4b-a-gate.md`, `docs/adr/0009-p3-gate-disposition.md`
- Last commits: `b0abd9e` (P4b-a code) on `79ac844` (P4a docs)
- Read first: `state/session-state.json`, this file, `docs/activeContext.md`
- Gates to run: `BACKEND=wgpu scripts/parity.sh` (BF16 0.999 / Q4 0.99),
  `INF_REQUIRE_GPU=1 cargo test --workspace`, `THREADS=16 scripts/perf-check.sh`
