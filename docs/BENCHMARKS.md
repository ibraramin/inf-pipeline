# Benchmark and parity methodology

Status: v0.1 (Phase 0) · Owner: orchestrator
Targets: `docs/NORTH-STAR.md` · Gate commands: `docs/plans/0001-roadmap.md`

The project reports three kinds of evidence, never mixed: **parity** (is the
math right?), **performance** (how fast, on which hardware?) and **quality**
(does RAG answer correctly?). Every number carries provenance.

## Machines

| Profile | Hardware | Role |
|---|---|---|
| `dev-laptop` | Ryzen 7 6800HS (8C/16T, AVX2), 16 GB RAM, RTX 3050 Mobile 4 GB (Vulkan/DX12), Radeon 680M iGPU | primary development and benchmark machine |
| `cpu-reference` | same laptop, GPU disabled | CPU baseline and parity |
| `ci-ubuntu` | GitHub Actions `ubuntu-latest` (no GPU) | correctness, tokenizer fuzz, synthetic parity |
| `visitor` | any x86-64 with AVX2, 8 GB RAM | install smoke test |

## Models and assets

Pinned in `models/manifest.json` with SHA-256: Qwen3.5-0.8B Q4_K_M, Qwen3.5-0.8B
BF16 (parity oracle), Qwen3-0.6B Q8_0 (bring-up), Qwen3-Embedding-0.6B Q8_0,
Qwen3-Reranker-0.6B Q8_0 (community quant, Session 20). No
benchmark may use an unpinned file.

## Oracle

- **llama.cpp** built at the pinned commit `5c28615b8266246ce5859320fad5ca622682e4aa`
  (≥ December 2026 for `qwen35`; recorded in `models/manifest.json` → `oracle`),
  CPU and Vulkan/CUDA as applicable, run with the same context, seed,
  quantization and thread count.
- Prompt set: five fixed prompts per model (short, long, code, multilingual,
  instruction), tokenized identically for the logit comparison.
- Parity compares **logits on identical token ids**, isolating transformer math
  from tokenization; a separate tokenizer differential compares ids on raw text.

## Metrics and thresholds

| Metric | Definition | Threshold |
|---|---|---|
| Cosine similarity | per-prompt mean over logits | ≥ 0.999 (BF16 oracle and Q8_0 parity); Q4_K_M oracle runs gate on top-1 ≥ 4/5 with a 0.99 cosine sanity floor (P2 gate, see `docs/parity/p2-gate.md`) |
| KL divergence | reference ‖ candidate, f32 | reported; no hard gate |
| Top-1 agreement | argmax equality | ≥ 4/5 prompts |
| Top-5 overlap | set overlap | ≥ 4/5 prompts |
| Tokenizer exactness | id-sequence equality on the fuzz corpus | 100% (200+ strings) |
| TTFT | request → first token | < 1 s GPU @ 2k |
| Prefill throughput | prompt tokens / prefill seconds | reported |
| Decode throughput | tokens / decode seconds, sustained 128 tokens | ≥ 100 tok/s GPU (stretch since ADR 0017), ≥ 30 tok/s CPU |
| Memory | RSS (CPU) / VRAM (GPU) at 2k, 8k, 32k | VRAM < 2 GB @ 8k |

Thresholds will live in code (`tools/parity.py`, Phase 1), not in the report; a
report cannot loosen its own gate.

## Reporting

- `results/parity.json` — machine-readable provenance + metrics (model SHA-256,
  quantization, backend, device, driver, threads, context, seed, prompt hashes).
- `results/bench-<date>.json` — per-run samples, median/min, thermal notes.
- `docs/BENCHMARKS.md` — human table, one row per (model, quant, backend,
  context), with the oracle row beside ours.
- `eval/reports/<date>.md` — RAG metrics and failure examples.

## Reproducibility rules

- Fixed seeds for greedy and sampled runs; greedy for parity.
- Same thread count for CPU comparisons; GPU runs report driver and adapter.
- Sustained runs (≥ 128 decode tokens after warmup) on battery-excluded power
  profile; laptop fan profile documented.
- Each report records the exact git commit and binary hash.
- A run without provenance is not evidence.

## Falsification

`tools/test_parity_check.py` (Phase 1) tampers with a copy of the report —
thresholds, provenance fields, metric values, missing prompts — and asserts the
checker rejects every case. A gate that cannot fail is not a gate.

## Current status

### P1 baseline (2026-12-08, Session 5)

- Qwen3-0.6B Q8_0 parity vs llama.cpp `5c28615`: min final cosine 0.999161,
  top-1 5/5; tokenizer 200/200 exact; chat-template case 0.999749.
- Qwen3-0.6B Q4_K_M generation: 5.80 tok/s (scalar f32-activation dots),
  200 tokens; embedding sanity 0.8876 vs 0.7942.
- GPU numbers land in Phase 4; RAG numbers in Phase 6. Empty tables are
  intentional: nothing is claimed before it is measured.

### P2 baseline (2026-12-09, Session 6)

Hardware: `dev-laptop` Ryzen 7 6800HS (8C/16T, AVX2+FMA, no AVX-512), 16 GB,
release build, `INF_THREADS=16` unless noted. Model: Qwen3-0.6B Q4_K_M
(396,705,472 B, SHA-256 `ac2d9771…524a`), 73-token prompt, 200-token
generation (`scripts/modes-check.sh`) or 128-token series, seed 42.

**End-to-end decode** (tok/s):

| Threads | Run series (128 tokens) | Median | Note |
|---|---|---|---|
| 4 | 29.07, 29.90, 32.36 | 29.90 | |
| 8 | 31.23, 32.41, 35.55 | 32.41 | most consistent on this SMT laptop |
| 16 | 22.21, 22.60, 25.42 | 22.60 | loaded session (open review agents) |
| 16 (200-token mode gate) | **26.30** | — | P1: 5.80 → **4.5×** |

Series log persisted at `/var/tmp/opencode/bench/p2/e2e-series.txt`. The
north-star CPU target (≥30 tok/s at 16 threads) is **not met on the recorded
series** (16T median 22.60; the 128-token bench run is 28.59 tok/s) and is a P3
gate for the 0.8B flagship; P2's own throughput gate is the kernel ratio below.

**Kernel gate** (`scripts/bench.sh`, 15-rep median, synthetic tensors at real
FFN shapes, fused AVX2 vs dequantize-to-f32, equal threads):

| Case | Fused | Dequant-f32 | Ratio | Cosine |
|---|---|---|---|---|
| Q4_K 3072×1024 | 0.035 ms | 0.433 ms | 12.28× | 1.000000 |
| Q6_K 1024×3072 | 0.048 ms | 0.518 ms | 10.82× | 0.999992 |
| Q8_0 3072×1024 | 0.111 ms | 0.443 ms | 4.01× | 0.999994 |
| Q4_K 1024×3072 | 0.046 ms | 0.474 ms | 10.34× | 1.000000 |

Single-thread ratios (`kernel-gate-1t.txt`): Q4_K 22.14–25.22×, Q6_K 28.57×,
Q8_0 7.27×. Q8_0 is the closest to the 3× floor (4.01×) and is the case to
watch in CI.

**Memory**: weights remain packed in the GGUF (396.7 MB); a dequantized f32
copy would be ≈2.4 GB, so the packed path is ≈6.05× smaller. Activation
quantization is per-matvec and temporary: Q8_K is 292 B / 256 values, Q8_0 is
34 B / 32 values.

**Parity** (details in `docs/parity/p2-gate.md`): Q8_0 final cosine 0.999505,
top-1 5/5 (improved from P1's 0.999161; worst position 0.999200 vs P1's 0.9387,
first positions 0.99987–0.99999). Q4_K_M top-1 5/5 with final cosine 0.996963; its
first-position cosines are 0.999937–0.999982 (`first_pos_cos` in
`compare_logits.py`), with later positions drifting from compounded f32
rounding as documented in the gate report. The Q4_K_M oracle run is gated on
top-1 with a 0.99 cosine sanity floor; the ≥0.999 threshold in the table above
remains the Q8_0/BF16 parity target.

### S7 additions (2026-12-09, Session 7)

Artifacts: `/var/tmp/opencode/bench/p2-s7-final/`, parity re-runs under
`/var/tmp/opencode/parity/*-final/`, modes report
`/var/tmp/opencode/modes/qwen3-0.6b-q4_k_m/modes-report.txt`, evidence logs
`/var/tmp/opencode/p2/s7-task-gate-final.txt`, `/var/tmp/opencode/perf-check.txt`.

**Kernel gate after the S7 kernels** (`scripts/bench.sh`, 16 threads):

| Case | Fused | Dequant-f32 | Ratio | Floor | Cosine |
|---|---|---|---|---|---|
| Q4_K 3072×1024 | 0.030 ms | 0.326 ms | 10.70× | 3× | 1.000000 |
| Q6_K 1024×3072 | 0.039 ms | 0.360 ms | 9.27× | 3× | 0.999992 |
| Q8_0 3072×1024 | 0.117 ms | 0.396 ms | 3.39× | 3× | 0.999994 |
| Q4_K 1024×3072 | 0.036 ms | 0.451 ms | 12.56× | 3× | 1.000000 |
| Q5_K 3072×1024 | 0.034 ms | 0.335 ms | 9.74× | 3× | 1.000000 |
| Q4_0 1024×3072 | 0.079 ms | 0.329 ms | 4.19× | 2.5× | 1.000000 |

Single-thread ratios: 21.28–28.91× for the K-quants, Q8_0 6.42×, Q4_0 7.39×.
Q4_0's floor is 2.5× because its dequant-f32 baseline is much cheaper per byte
(18 B per 32 values); measured 2.72–4.19× across the task-gate runs, so it is a regression
tripwire rather than a 3× target. The independent task-gate re-run measured
14.30× / 9.68× / 12.24× / 3.60× / 11.85× / 4.17× with the same verdict.

**Prefill** (`tests/prefill_batch.rs`, Q4_K_M, 16 threads): batched prefill is
**bit-identical** to token-by-token prefill (cosine 1.000000000 and exact
equality, 0 mismatches) and 3.21× faster on a 39-token prompt (779.0→242.9 ms),
2.67× on a 282-token prompt (8923.8→3339.6 ms); a second run measured 2.70× and
2.32×. The long-prompt ratio is lower because attention stays per-token O(N²)
and the projection kernels re-decode weights per token; a token-blocked
micro-kernel is the remaining lever.

**Decode** (128-token series, final run): 4T 31.24/31.96/28.90 (median 31.24),
8T 32.17/31.03/33.96 (median 32.17), 16T 29.20/26.66/30.17 (median 29.20); the
recorded bench run is 27.82 tok/s and the 200-token mode gate 29.21. The
north-star ≥30 tok/s CPU target at 16 threads is **not met** on the recorded
series; it is P3's gate for the 0.8B flagship. `ops::thread_count()` now
defaults to physical cores (`/proc/cpuinfo`, 8 on the 6800HS; verified by
`kernel gate: 8 threads` with `INF_THREADS` unset) so an unpinned run uses the
measured sweet spot; every gate script pins `INF_THREADS=16` for the
north-star comparison.

**Perf regression workflow**: `scripts/bench-baseline.sh` records the criterion
`decode_matvec` medians and fused/dequant ratios (12 cases, host, commit,
criterion args) to `benchmarks/criterion-baseline.json`; `scripts/perf-check.sh`
reruns the bench, refuses a host mismatch, adopts the baseline's criterion args
unless overridden, rejects stale or incomplete case sets (and validates the
baseline's ratios against its own medians), and fails when a fused/dequant ratio
drops more than 50%. The gate is
ratio-based because absolute times move with machine load: unchanged kernel
ratios changed −4.6%…+48.7% on this loaded laptop, and the A/B run showed
±20–23% drift in the unchanged dequant baselines. A failure therefore
means "investigate", not necessarily "regression"; the precise, load-immune
floors are the in-process kernel gate (≥3×/2.5×), which is what CI enforces
(machine-independent, `INF_THREADS=2`, plus baseline-schema validation).
Absolute-time trends live in the committed baseline JSON. The committed
baseline was recorded on the S7 working tree before its sign-off commit; the
JSON records that as `commit: "<parent> (dirty tree)"`, and re-record with
`scripts/bench-baseline.sh` after any kernel change.

**Micro-optimizations measured, no reproducible effect**: explicit
`_mm_prefetch` of the next weight block and four accumulator chains for
Q4_K/Q6_K were A/B-benchmarked against the shipped kernels; the fused deltas
(−20.2%…+1.1%) were indistinguishable from the drift in the deliberately
unchanged dequant baselines (−20.7%…+23.2%) between the two runs. Logs:
`/var/tmp/opencode/p2/s7-prefetch-ab-ship.txt` and `-variant.txt`. The shipped
kernels keep the S6-gated two-chain, hardware-prefetch form.

## P3 — Qwen3.5 hybrid (Session 8)

Gate report: `docs/parity/p3-gate.md`. Parity vs llama.cpp `5c28615`:
BF16 min final cosine 0.999994 (top-1 5/5); Q4_K_M min final cosine
0.998932 (top-1 5/5, tokenizer 200/200 exact on both files) — below the
roadmap's strict 0.999 floor by 0.00007, disclosed in the gate report.
Chunk-64 prefill and MTP are deferred (deferred items in `p3-gate.md`).

Decode on Qwen3.5-0.8B Q4_K_M (128 tokens, seed 42; idle log
`/var/tmp/opencode/p3/evidence/perf-series.txt`, loaded series transcribed
in `perf-loaded-transcript.txt`): loaded run 1T 14.83,
4T 25.82, 8T 29.07, 12T 21.45, 16T 19.42 tok/s; idle repeats at 16T
32.78–33.15 tok/s (median 32.84), so the ≥30 tok/s-at-16-threads gate is
load-sensitive — missed under load, met idle. llama.cpp on the identical
file (tg64, `llama-bench.txt`): 57.14 @4T, 60.58 @8T, 58.89 @12T,
36.50 @16T idle; 10.95 @16T loaded. One pool entry per token plus
parallel delta-rule heads are already in; the remaining gap is
projection dispatch / delta-rule vectorisation.

## P4a — wgpu foundations (Session 9)

Gate report: `docs/parity/p4a-gate.md` (code commit `0a08206`).
Parity vs llama.cpp `5c28615` (per-position methodology): GPU BF16
min final cosine 0.999994 (top-1 5/5, chat 0.999990; strict 0.999
floor); GPU Q4_K_M min 0.998880 (top-1 4/5 — case 0: 279 vs 7172 —
chat 0.998611; ADR 0009 floor 0.99); CPU Q4_K_M regression identical
to P3 (0.998932, 5/5, chat 0.998750). Fallback count 0 on both
flagship wgpu runs (stderr evidence; see the caveat in
`p4a-gate.md`). `gpu_check` sampled 24 real tensors, worst cosine
1.000000.

**VRAM accounting** is available but no @8k number is measured yet
(deferred to P4b with the perf gate): `BackendInfo` reports `kind`,
`device_name`, `backend`, `max_storage_buffer_binding_size`,
`max_buffer_size`, `vram_bytes` (reserved weight slabs plus the KV
reservation counter) and `live_tensor_bytes`; `Backend::vram_bytes()`
and `KvStore::bytes()` expose the same accounting, and the GPU KV
store releases its reservation on `Drop`. There is no measured
VRAM @8k figure in P4a — `vram_bytes` at 8k context is a P4b
measurement.

**GPU decode (informative only — the ≥100 tok/s @2k gate is
deferred to P4b):** CLI on the RTX 3050M with `--backend wgpu`:
13.80 tok/s at 128 tokens, 11.97 tok/s at 64 tokens. The P4a trait
path uploads/reads back per matvec (synchronous per-call
readback), and prefill paths differ per architecture (Qwen3
`matvec_multi` stays on CPU, counted), so these numbers are not
comparable to a graphed GPU decode.

**CPU bench series** (`/var/tmp/opencode/p4a/evidence/bench-series.txt`,
CPU-only script, Qwen3-0.6B Q4_K_M, 128 tokens, loaded-ish):
4T ~32–34 tok/s, 8T ~32–34 tok/s, 16T ~25.5–27.4 tok/s.
`scripts/perf-check.sh` with `THREADS=16`: PASS (fused/dequant
ratios within 50%).

## P4b-a — GPU attention + GDN decode (Session 10)

Gate report: `docs/parity/p4b-a-gate.md` (code commit `b0abd9e`).
Parity vs llama.cpp `5c28615` (per-position methodology): GPU BF16
min final cosine 0.999994 (top-1 5/5, chat 0.999990; strict 0.999
floor); GPU Q4_K_M r2 min 0.998785 (top-1 5/5, chat 0.998978; ADR
0009 floor 0.99); CPU Q4_K_M regression unchanged (0.998932, 5/5,
chat 0.998750). Fallback-zero on the Qwen3.5 GPU path is deduced
from CLI stderr, not stamped in the parity report (carried caveat;
see the gate report). Unit gates: GPU attention vs CPU store cosine
> 0.99999, GPU GDN 3-step out/state > 0.9999 (observed 1.0 for
both); 127 workspace tests passed under `INF_REQUIRE_GPU=1`.

**GPU decode (informative only — no perf gate claim):** CLI on the
RTX 3050M with `--backend wgpu`: 5.00 tok/s at 64 tokens, 4.96 tok/s
at 32 tokens (`/var/tmp/opencode/p4b/evidence/gpu-gen-stderr.txt`).
These numbers are *below* P4a's because each attention/GDN step is
a small per-head dispatch with fresh buffer uploads and a blocking
readback; reducing that synchronisation is the P4b-b perf work, and
the ≥100 tok/s @2k + VRAM < 2 GB @8k gate stays deferred to P4b-b.
No VRAM @8k figure is claimed here either (the 8192-position GPU KV
cap and its caveat are in the gate report).

**CPU numbers unchanged (reference):** CPU parity identical to
P3/P4a (above); CPU CLI 32.79 tok/s at 32 tokens. The CPU bench
series and perf-check results recorded under P2/P3/P4a above are
unmodified by P4b-a.

## P4b-b — chunked GDN, GPU GEMM, dumps, perf gate (Session 11)

Gate report: `docs/parity/p4b-b-gate.md` (code `3267b22` +
`216982e`; audit `0699d0d` first). Parity vs llama.cpp `5c28615`:
GPU BF16 0.999994 (5/5, strict floor), GPU Q4_K_M 0.998785 (5/5),
CPU Q4_K_M 0.998923 (5/5; batched chunked-f64 prefill path, was
0.998932 recurrent), Qwen3-0.6B Q4_K_M GPU 0.996688 (5/5) — all
with `cpu_fallback_matvecs: 0` now **stamped** in `report.txt`
(Qwen3 GPU prefill moves from counted CPU `matvec_multi` to the
batched-token WGSL GEMM). Per-layer CPU↔GPU dump compare: all 24
layers ≥ 0.999076 cosine, `first_divergence: none`. Tests: 138
workspace passed under `INF_REQUIRE_GPU=1`; fmt/clippy clean;
modes-check, bench series, and `THREADS=16` perf-check PASS (no
baseline re-record; CPU decode kernels unchanged). CPU flagship
16T spot runs this session: ~28–29 tok/s loaded (informative;
decode path unchanged, idle-protocol ADR 0009 measurement stands
at 32.84).

**Perf gate: tok/s NOT met (first gated attempt).** GPU decode
(3050M, Q4_K_M, seed 42, 128-token runs): 4.86 / 3.73 / 4.80
tok/s, median **4.80** vs ≥100 @2k — per-op blocking readbacks
dominate (~10–12 syncs/layer/token); short-prompt runs are an
upper-bound-style measurement for @2k, disclosed as such in the
gate report. **VRAM PASS:** per-process 1541 MiB (whole-GPU
1556 MiB) sampled during a wgpu run with the 8192-position KV
cap resident — < 2 GB. TTFT @2k unmeasured. Founder decision
pending (wgpu sync-removal redesign vs cudarc fallback ADR vs
renegotiate) before any second gated attempt; see the gate
report.

## P4 perf sync-removal spike (Session 12, ADR 0010)

Founder picked option (a) spike-first with a pre-agreed kill
criterion. `gpu_sync_spike` (release, 3050M Vulkan) times sync
single-token `matvec` vs batched `matvec_multi` on the largest real
tensors (cosine > 0.999 sanity), scaled by total tensor bytes per
decode token (521,555,200 B for Qwen3.5-0.8B Q4_K_M): projected sync-
removal upper bound **14.9–15.0 tok/s median** (run1 15.0, run2 14.9; embed Q6_K 21.2, attn_qkv
Q5_K 14.8–15.0; two runs agree), Qwen3-0.6B corroboration 31.5.
Batched GEMV ≈ sync GEMV per token (7.7–11.1 GB/s effective on Qwen3.5 tensors, 13.8 GB/s best observed (Qwen3 ffn_down); weight
streaming vs ≥52 GB/s needed for 100 tok/s), so the bottleneck is
kernel throughput, not readback latency; non-GEMV sync census:
rmsnorm 0.062 ms, rope 0.062 ms, attention@127 0.205 ms, GDN step
0.326 ms/call (≈94 ms/token over ~288 per-head steps). Baseline
decode re-confirmed 4.79 tok/s (single run). Kill criterion fired:
sync-removal-only redesign rejected; founder to pick cudarc ADR+
spike vs wgpu GEMV kernel-rewrite spike vs renegotiate. Evidence:
`/var/tmp/opencode/p4-spike/`. This spike is not a second gated
perf attempt; the P4 gate stays open at failure #1, VRAM PASS
unchanged.

## P4 a2 GEMV kernel-rewrite spike (Session 13, ADR 0011)

Founder picked (a2) at the Session 13 approval gate: bounded WGSL
GEMV rewrite, pre-stated milestone ≥52 GB/s effective streaming on
the ADR 0010 spike tensors. gemv2 kernels (superblock-cooperative:
WG64, 16 threads/superblock, 8 rows/workgroup, SWAR decode, scales
once per chunk; spike-only `matvec_gemv2`, production routing
unchanged) reach batch **54.8–61.9 GB/s** on token_embd Q6_K
(208,588,800 B; current 11.0–11.4) and **55.1–59.3 GB/s** on
attn_qkv Q5_K (4,325,376 B; current 7.6–7.8), cosine 1.000000,
across 4 runs + per-dtype — milestone PASS on both mandatory tensors. Largest
Q4_K tensor (blk.3 attn_q, 2,359,296 B): **48.29 GB/s** batch
(current 6.92), below the line. Per-dtype byte totals (script
cross-checked against the 521,555,200 B/token total): Q6_K
246,435,840 B, Q4_K 168,689,664 B, Q5_K 103,809,024 B,
F32+Q8_0 2,620,672 B (no gemv2 variant). Byte-weighted GEMV-only
bound at per-dtype batch rates: 9.30–9.87 ms/token ≈ 99–105 tok/s
*before* attention@2k/GDN/host time — the gate is not proven, and
reaching it with ~2.5 ms of non-GEMV headroom needs ≥69 GB/s
byte-weighted. Not a second gated attempt; P4 stays open at
failure #1, VRAM PASS unchanged. Next founder pick in ADR 0011
(orchestrator recommends a bounded tuning round (a3) first).
Evidence: `/var/tmp/opencode/p4-a2-spike/`.

## P4 a3 gemv2 tuning round (Session 14, ADR 0012)

Founder picked (a3) at the Session 14 approval gate: bounded
tuning to byte-weighted GEMV ≤7.5 ms/token (≥69 GB/s over the
518,934,528 quantized bytes/token incl. Q4_K), kill criterion
stated before measurement. Sweep (≈10 configs + repeats, batch
tokens=64, cosine 1.000000 in every retained run): shape sweeps
(WG 32/64/128 × ROWS 4/8/16: 9.58–13.19 ms weighted; ROWS=12
adopted post-optimization as the final config), packed
scales (9.00 ms), + integer dot (8.88 ms), + vec4 dm/sw and direct
Q6 loads (8.53 ms). Final config WG64 · ROWS 12 · packed scales ·
integer dot · vec4 dm/sw · direct Q6 loads, five runs:
**8.15–8.61 ms/token, median 8.38 ms (61.9 GB/s)**; orchestrator
reruns on the final files r1/r2 8.51/8.49 ms + post-fix r3
8.55 ms (≈61.0 GB/s; Q6 67.7–70.2, Q5_K 59.1–61.6, Q4_K
51.0–52.6 GB/s). Q4_K never reaches the line
(best observed 55.89 GB/s; final-config runs 53.08–55.80;
≈+12% weighted over the ADR 0011 baseline). Single-token sync
rates (small-shape latency, final config): embed Q6_K
82.5–87.6 GB/s, attn_qkv Q5_K 18.4–31.5, attn_q Q4_K 15.8–20.6 —
small projections are sync-bound well below batched rates.
**Kill criterion fired** — even the best single run (8.15 ms,
63.7 GB/s) misses ≤7.5 ms. A failed "fast f16 decode" variant
(cosine 0.108, root-caused and discarded) is recorded in the
persisted logs. Session 14 census (read-only): 288 blocking GDN
head-steps/token ≈93.9 ms, ≈542 blocking submit+readbacks/token,
host-resident conv/norms/gates/sampling, attention@2k ≈50.3 MB
KV/token unique-read estimate (unmeasured), TTFT@2k unmeasured.
Not a second gated attempt; P4 stays at failure #1, VRAM PASS
unchanged, production routing unchanged (gemv2 spike-only).
Next founder pick (ADR 0012): (b) cudarc ADR+spike vs
(c) renegotiate. Evidence: `/var/tmp/opencode/p4-a3-spike/`.

## P4 cudarc spike (Session 15, ADR 0013)

Founder picked (b) at the Session 15 approval gate: direct CUDA
GEMV kernels (Q4_K/Q5_K/Q6_K, packed layouts mirroring
`quant.rs`) compiled at runtime by NVRTC via cudarc 0.19.10
(spike-only behind the `cuda-spike` feature; libnvrtc 12.9 from
a user-local pip venv, no toolkit installed, no production
routing change), against the same ≤7.5 ms/token byte-weighted
milestone as ADR 0012, correctness vs CPU `dot_row`. Bounded
sweep (10 configurations, 11 measurements: naive thread-per-element 36.30 ms and
shared-scale hoist 36.96 ms smoke — both discarded; warp-per-row
redesign 10.25 ms smoke; + unroll 4 9.14 ms; block 128/512
smoke 8.40/8.27 ms; cache hints adopted at 8.40 ms full; unroll 2
discarded at 8.99 ms; Q6_K u32 path discarded at 8.67 ms).
Final config (warp-per-row · unroll 4 · `__ldcs`/`__ldg` · Q6_K
u16 assembly · block 512), full settings (tokens=64, batch 5,
sync 12), five runs: **8.17–8.62 ms/token, median 8.42 ms
(61.7 GB/s)**; per-dtype batch Q6_K 60.2–61.7, Q5_K 59.9–62.1,
Q4_K 59.1–68.6 GB/s; byte-weighted sync 9.79–10.39 ms/token;
cosine vs CPU printed 1.000000 in every run. **Milestone not
met** — CUDA converges with the tuned wgpu gemv2 plateau
(61.9 GB/s, ADR 0012) within noise. Not a second gated attempt;
P4 stays at failure #1, VRAM PASS unchanged. Next founder pick
(ADR 0013): (c) renegotiate vs (b2) deeper CUDA redesign
commitment. Evidence: `/var/tmp/opencode/p4-cudarc-spike/`.


## P4 llama.cpp Vulkan comparator (Session 16, ADR 0014)

Founder picked "comparator first" at the ADR 0013 gate over
(c) renegotiate vs (b2) deeper CUDA: measure pinned
llama.cpp `5c28615` with GPU offload on the 3050M before
re-picking (existing CPU build untouched; separate
`build-vulkan` tree, user-local Khronos header clones in
`/var/tmp`, no system install; `GGML_VK_VISIBLE_DEVICES=1`,
`-ngl 99`, verbose-confirmed NVIDIA device + KV on Vulkan0):
**tg128 140.95 ± 1.41 tok/s** (r5, pp512), **tg128 @d2048
134.00 ± 1.54 tok/s** (r5), pp2048 5534.80 ± 109.85 tok/s
(≈0.37 s prefill, indicative only), CPU control same binary
tg128 39.14 ± 1.18 tok/s. At 518,934,528 B/token, 134 tok/s
@2k implies ≈69.5 GB/s end-to-end streaming equivalent —
the ≈62 GB/s spike plateau is kernel/graph-structure-bound,
not hardware-bound. `llama-bench` tg is not this project's
`bench.sh` gate. Founder re-pick: (b2-wgpu) spike-first
(ADR 0015). Evidence: `/var/tmp/opencode/p4-comparator/`.

## P4 (b2-wgpu) device-resident spike (Session 16, ADR 0015)

Founder picked (b2-wgpu) after ADR 0014: spike-first test
of whether llama's Vulkan advantage transfers to wgpu,
decode-shaped (single-token dependent chain, one submit per
token, persistent buffers, cached bind groups; spike-only
`DeviceChain`/`SpikeKvStore`/`BatchedGdnStore` API + new
`gdn_step_batched.wgsl` — 18 layers × 16 heads in 1 dispatch
per layer — + device `quantize_q8k.wgsl`, production routing
unchanged). Pre-stated kill lines: GEMV chain ≤7.5 ms/token
and batched-GDN + attention@2k + norms/RoPE ≤2.5 ms/token.
Six runs (median-of-7, warmup 3; record phase timed
separately and included in verdict totals): Part A GEMV
chain (all 151 quantized tensors, exactly 518,934,528 B)
**16.49–20.57 ms/token (25.2–31.5 GB/s)**, record 1.0–1.4 ms;
Part B batched GDN 5.52–6.07 ms; Part C attention@2048
(6 layers) 26.94–27.03 ms (≈1.9 GB/s effective on the
48 MiB KV working set — current kernel structure, correctly
scoped); Part D RMSNorm+RoPE (397+12 ops) 5.47–8.65 ms;
projected total 55.27–62.00 ms/token. **KILL on both lines
in every run**, recording excluded still fails. Correctness:
CPU `dot_row` anchors cosine ≥0.999991 (rel-RMS ≤4.2e-3),
sync/batched/attention/norm anchors 1.000000. Batch-tuned
gemv2 (61.9 GB/s @tokens=64) does not transfer to
single-token shapes. Not a second gated attempt; P4 stays
at failure #1. Next founder pick (ADR 0015): (b3)
single-token-shaped kernel spike vs (c) renegotiate vs
(b2-cuda). Evidence: `/var/tmp/opencode/p4-device-spike/`.

## P4 (b3) Stage-1 gemv1 single-token spike (Session 17, ADR 0016)

Founder picked (b3) at the ADR 0015 gate; approved Stage-1
form was GEMV-first (attention staged after, gated on a
GEMV pass), same ≤7.5 ms/token kill line, identical Part A
chain harness. Research: llama.cpp Vulkan `mul_mat_vec`
(16 threads/superblock, block-group stride, subgroup-16,
NUM_ROWS=2 on NVIDIA) vs our gemv2 (WG64, ROWS=12).
Subgroup measured available on the adapter
(`SUBGROUP=true`, 32/32) but Naga 31 rejects
`enable subgroups;` — subgroup variant unusable through
wgpu 31; tree reduction shipped (a conditional SUBGROUP
device request added in-spike was reverted after panel).
Release smoke sweep: WG64·ROWS2·tree 18.075 ms/token,
WG128·ROWS4·tree 22.593 (discarded), WG64·ROWS8·tree
16.178 → final config (one debug-build 122.924 ms run
discarded, labeled in MANIFEST). Ten full runs
(518,934,528 B/token, record 0.92-1.35 ms): **gemv1
13.392-18.496 ms/token (28.1-38.8 GB/s) — every run
≥1.79× the kill line**; same-run deltas vs gemv2
+2.0..+28.1% (variants indistinguishable within the
13.39-18.50 same-config spread; Part A2 runs after Part A).
Correctness: CPU `dot_row` anchors cosine 0.999991-2
(rel-RMS 3.9e-3-4.2e-3), sync anchors 1.000000; new tests
`gemv1_matches_cpu` (incl. cols=2048) +
`gemv1_rows_per_wg_matches_shaders`. **KILL.** Attention
alone (27.0 ms, ADR 0015) exceeds the whole 10 ms/token
budget, so no GEMV-only pass could close P4 either. Not a
second gated attempt; failure #1 stands, production
routing unchanged. Next founder pick (ADR 0016):
(c) renegotiate vs (b3-2) attention spike (necessary,
not sufficient) vs (d) subgroup-capable native-Vulkan
stack spike. Evidence: `/var/tmp/opencode/p4-b3-spike/`
(MANIFEST.txt maps every artifact).

## P4 closeout via (c) (Session 18, ADR 0017)

No new measurements in this section — it records the ADR 0017
disposition only. Retained numbers, cited to
`docs/parity/p4b-b-gate.md` and ADR 0010–0016: **failure #1
stands** — GPU decode median **4.80 tok/s** (4.86 / 3.73 /
4.80) vs ≥100 tok/s @2k, first gated attempt, not erased and
not retroactively passed. Parity PASS: Qwen3.5 BF16 GPU
0.999994, Q4_K_M GPU 0.998785 (top-1 5/5, fallback stamped 0),
per-layer dumps ≥0.999076 with `first_divergence: none`.
VRAM PASS: **1541 MiB** per-process (1556 MiB whole-GPU) < 2 GB
with GPU KV at the 8192-position cap. Evidence chain:
ADR 0010 sync-removal bound 14.9 tok/s; ADR 0011/0012 gemv2
batch 61.9 GB/s but single-token fails (≤7.5 ms/token line
fired); ADR 0013 cudarc 61.7 GB/s plateau; ADR 0014 llama.cpp
Vulkan 134.00 tok/s @d2048 (hardware capable, our stack
bound); ADR 0015 device spike projected 55.27–62.00 ms/token;
ADR 0016 gemv1 13.392–18.496 ms/token (≥1.79× the kill line),
Naga 31 blocks `enable subgroups;`, attention 27.0 ms exceeds
the 10 ms/token budget. The ≥100 tok/s item is renegotiated
by ADR 0017 from a v1.0 gate to stretch
(`stretch: ≥100 tok/s (not a v1.0 gate; ADR 0017)`); (d)
native-Vulkan is a deferred stretch, (b3-2) attention alone
is insufficient. P5 must not claim the GPU gate; this
engine's TTFT@2k is still unmeasured.

## P5 — inf-server OpenAI-compatible API (Session 19)

`inf-server` built in `crates/server` (CPU only; no wgpu/backend
options, no GPU perf claim — ADR 0017). Endpoints:

| Route | Behavior |
|---|---|
| `GET /health` | Public (no auth): `{status:"ok", model}` |
| `GET /v1/models` | OpenAI list shape, one served model |
| `POST /v1/chat/completions` | Streaming SSE (`chat.completion.chunk` deltas, final `finish_reason` chunk, then `data: [DONE]`; cancelled → `[DONE]` only) or non-streaming `chat.completion` JSON with usage; unknown model 404, empty messages / `max_tokens:0` 400, defaults 256 tokens capped at 4096 |
| `POST /v1/embeddings` | Untagged `input`: single string or array of strings; OpenAI list shape |
| `POST /v1/rerank` | `{query, documents}` → `{model, results:[{index, relevance_score}]}` |

Auth/concurrency: optional bearer token
(`Authorization: Bearer <t>`, else 401 error envelope) on all
`/v1/*` routes when configured; a non-loopback bind without a
token is refused at startup (exit 2, per `docs/CONFIG.md`).
Tokens from `--auth-token` or `INF_SERVER_AUTH_TOKEN` are
trimmed and empty/whitespace values normalize to "no token"
before that guard (defense-in-depth in the auth middleware
too); the scheme match is case-insensitive and the comparison
is constant-time. One generation in flight at a time
(semaphore permit): a second
chat gets 429 instead of queueing. All real model operations
serialize on one internal mutex by design (single-session
engine). Errors use the OpenAI envelope
`{error:{message,type,code}}` (`BadRequest` → 400 with the
engine message, e.g. prompt ≥ context limit on the
non-streaming path; `NotSupported` → 501, fatal → 500 with
message). The envelope also covers axum JSON rejections
(wrong-type body → 422, malformed JSON → 400, missing JSON
content-type → 415; rejection status and message preserved).
Embeddings responses carry `usage:{prompt_tokens:0,
total_tokens:0}` placeholders — token counts are not tracked
for embeddings yet.

Pinned dependencies (Cargo.lock): axum 0.8.9, tokio 1.54.1,
tower 0.5.3 (dev, util), futures-util 0.3.34,
serde 1.0.229 / serde_json 1.0.157. The Tauri bridge is a
contract-only spike (`crates/server/src/bridge.rs`, typed
commands/events + in-memory handler, no tauri dependency);
the real Tauri shell is P7 (ADR 0005).

Evidence (real model, CPU): `scripts/api-smoke.sh` against
`models/Qwen3-0.6B-Q4_K_M.gguf` (chat GGUF) —
health ok; streaming chat `finish=stop`, text `Hello! 🌸`,
`[DONE]` seen; embeddings dims=1024; `/v1/models` lists
`Qwen3-0.6B-Q4_K_M`; cancellation probe (abort a 512-token
stream after the first chunk, poll a 1-token chat until the
permit frees) **36.9 ms** on the orchestrator run
(`/var/tmp/opencode/p5/api-smoke.txt`), <100 ms gate met;
writer-observed attempts were 32.0 ms and 43.6 ms.
`cargo test -p inf-server` (initial run): 17 passed (4 unit +
13 fake-engine API tests incl. concurrency-429 and
real-socket disconnect cancellation). Task gate OK 3/3:
workspace tests (**160 tests** initially, **169** after
panel-fix test additions), `cargo fmt --all -- --check`,
`cargo clippy --workspace --all-targets -- -D warnings`
(`/var/tmp/opencode/p5/task-gate.txt`; two server clippy
lints fixed by the orchestrator before the gate).

**Panel fix round (Session 19, round-1 verdicts: Q2 APPROVED;
Q1/R1/R2 CHANGES_REQUESTED — three blockers, all fixed):**
empty `--auth-token`/env token no longer defeats the
non-loopback guard (normalize + unit tests); axum JSON
rejections now return the error envelope (422/400/415
preserved, tested); smoke strengthened as below; plus
constant-time token compare + case-insensitive `Bearer`,
`BadRequest`→400 prompt-too-long mapping, decode-prefix
resync guard, bridge registry cleanup + unknown-id Cancel
error, embeddings usage-zeros, rerank-501 test. Updated
counts: `cargo test -p inf-server` **26 passed** (6 lib unit
+ 2 bin unit + 18 fake-engine API tests); workspace =
143 + 26 = **169**. `cargo clippy -p inf-server --all-targets
-- -D warnings` clean, `cargo fmt` applied. Smoke now runs
**curl checks** (health, models, one non-streaming chat;
bodies json-parsed) **plus the real OpenAI Python SDK** via
`/var/tmp/opencode/p5/smoke-venv` (`CLIENT_MODE=sdk:3.66.0`
printed; stdlib fallback `CLIENT_MODE=stdlib` when no SDK is
importable), a stale-server port pre-check, and a cancel
probe requiring **all 3 attempts <100 ms** (no best-of).
Writer-run values (writer-observed, no retained artifact):
SDK run 24.7 / 24.8 / 25.0 ms; stdlib fallback run
(`INF_SMOKE_PYTHON=python3`) 23.9 / 18.4 / 18.3 ms — all
PASS. Orchestrator SDK rerun
(`/var/tmp/opencode/p5/api-smoke-fix.txt`): 18.6 / 18.2 /
24.2 ms, all PASS.

**Limitations (explicit):**

- Cancellation is bounded to the decode phase: the flag is
  checked before each decode step, so a long blocking
  **prefill is not cancellable mid-prefill**; the <100 ms
  figure above is decode-phase permit-release latency on a
  short prompt.
- A mid-stream generation error closes the SSE stream with
  `[DONE]` and a server-side log line only (no in-band error
  chunk); the non-streaming path correctly returns 500 with
  the engine message. Prompt-too-long maps to 400 with the
  engine message on the non-streaming path; on the streaming
  path it (like any pre-token error) closes as an empty
  stream — peeking the first event before committing SSE was
  deliberately not implemented, as it would delay response
  headers until the first token.
- Generation holds the engine mutex across channel sends:
  a stalled/slow consumer can block other model ops until it
  drains or cancels (bounded by the 32-event channel and the
  4096-token cap).
- Rerank against the chat GGUF computes yes/no scores from
  chat weights — arithmetically real, semantically
  meaningless until a reranker GGUF is pinned/fetched (P6).
- Embeddings use `embed_text` (last-token pooled) **without**
  an instruction prefix.
- Qwen3.5 hybrid runtime: embeddings/rerank return 501
  (`embedding head unavailable for hybrid runtime`); arch is
  read safely from the loaded `Model` variant.
- The bridge is contract-only (see above); config-file
  loading is not yet wired — CLI flags mirror the
  `docs/CONFIG.md` server defaults (loopback 127.0.0.1:8765,
  empty token = no auth).

## P6 prep — embedding/reranker assets + TTFT@2k measurement (Session 20)

Assets (weights not committed; SHA-256 verified by
`scripts/fetch-models.sh` against `models/manifest.json`):

- `Qwen3-Embedding-0.6B-Q8_0.gguf` fetched (639,150,592 B,
  sha256 `06507c7b…`). Real-model embedding sanity via
  `inf embed` (official instruction prefix, Qwen3 tokenizer):
  paraphrase cosine **0.889857** vs unrelated **0.213960**
  (margin 0.676; modes-check floor 0.05), dims 1024, L2 norm
  1.0 (`/var/tmp/opencode/p6/embed-real.{txt,json}`). Chat
  baseline for comparison (modes-check rerun, Session 20):
  0.8902 vs 0.7973 — the dedicated embedding model separates
  unrelated text far better.
- Reranker pinned: no official `Qwen/Qwen3-Reranker-0.6B-GGUF`
  exists (HF API returns masked 401, checked 2026-12-10), so
  the community quant `mradermacher/Qwen3-Reranker-0.6B-GGUF`
  `Qwen3-Reranker-0.6B.Q8_0.gguf` (639,150,752 B, sha256
  `c525a744…`, Apache-2.0 quant of `Qwen/Qwen3-Reranker-0.6B`)
  is pinned in the manifest bundle set (THIRD-PARTY updated;
  re-pin if an official GGUF appears). Validated in-engine
  through `inf-server` `POST /v1/rerank` on the staged file:
  relevant sourdough passage **0.98746** vs irrelevant
  6.4e-06 (`/var/tmp/opencode/p6/rerank-real.json`) — rerank
  scores are now semantically meaningful, unlike the P5
  chat-weights placeholder.

TTFT@2k **measured** (single runs; exact 2048-token rendered
prompt, filler calibrated against the printed prompt-token
count; retained calibration log `ttft/calibration.txt`
(r10=282, r20=542 tokens); `inf run` now prints
`prefill`/`ttft` fields, timer from prefill start to first
sampled token — excludes model load and tokenization, the
CLI-local meaning of TTFT here (cf. the metrics table's
generic "request → first token"); Qwen3.5-0.8B
Q4_K_M, seed 42). Evidence: `/var/tmp/opencode/p6/ttft/`
(commands/provenance in `ttft/provenance.txt`).

| Path | prefill | TTFT | vs <1 s |
|---|---|---|---|
| CPU, 16 threads | 93.220 s | **93.227 s** | not a north-star row (GPU row is) |
| GPU (wgpu, RTX 3050 Mobile) | 426.322 s | **426.343 s** | **NOT met** (~426× over) |
| GPU @512 tokens (probe) | 95.686 s | 95.693 s | — |

The north-star GPU TTFT@2k <1 s gate is **not met**; it is no
longer unmeasured. Prefill is token-by-token recurrent on
GPU (CPU chunk-64 path exists for GDN but per-token
projections dominate); closing this needs prefill
restructuring, which is not in P6 scope unless the founder
reprioritises. Regression evidence for the CLI timing change:
unpiped task gate OK 3/3 (169 workspace tests in-log, fmt,
clippy) and
`scripts/modes-check.sh --skip-build` PASS on the Qwen3
baseline (`/var/tmp/opencode/p6/`).

## P6a — retrieval increments 1–3 (Session 21)

`scripts/rag-smoke.sh` (real pinned embedding + reranker
GGUFs, CPU, 3 authored fixture docs / 7 chunks) PASS across
three orchestrator runs: natural-language query top hit =
sourdough starter chunk (`vec #1, cos 0.7716`); keyword query
"Dutch oven bake" top hit = baking chunk with
`(fts #1, vec #1, cos 0.4978)` — both rankings contribute
(1/61 + 1/61 = 0.032787). Rerank (opt-in
`--rerank-model`, pool 30 default in CLI, pool 10 in smoke)
scored that chunk `rerank 0.579` and kept it rank 1 after
MMR (λ=0.7). **Rerank latency, single runs:** 12.204 s / 7
chunks and 5.516 s / 3 chunks (orchestrator), 12.625 s / 7
and 5.534 s / 3 (fixer) = **~1.7–1.9 s per chunk on CPU** —
at the default pool of 30 that is roughly a minute per
query, so reranking stays opt-in per ADR 0004's CPU caution.
No recall@5/MRR claim is made here; those are P6b `inf eval`
gate numbers on the golden set. Evidence:
`/var/tmp/opencode/p6a1/`, `p6a2/`, `p6a3/` (tests, smoke
logs, exit codes, workspace gates 210 → 229 → 246).

## P6b increment 1 — structured citations + `inf ask` (Session 21)

`inf ask` (Qwen3.5-0.8B generator, seed pinned 42) over the
P6a retrieval path with mechanical citation validation
(whitespace-normalised verbatim substring + minimum substance:
≥2 tokens or a digit; invalid inline ids stripped from kept
sentences; abstention when no validly-quoted source survives).
Real-model smoke outcomes (orchestrator reruns, structural
assertions only): the answerable sourdough query **abstains**
(model omitted inline citations / prefixed SUPPORT lines —
validation held, no unsupported answer printed); the
unanswerable 1820-chess query **answers incorrectly** with a
verbatim-but-irrelevant multi-word quote ("France is a
country in Western Europe whose capital is Paris.") — the
one-word-quote hole ("France") was closed by the
minimum-substance rule, but mechanical validation is not
entailment. Faithfulness/abstention quality is therefore
**not claimed** by this increment; it is measured by the
golden-set `inf eval` increment (judge-free metrics first,
4B judge dev-time). Evidence: `/var/tmp/opencode/p6b1/`
(tests 101 rag+cli, smoke-r2 both ask outcomes verbatim,
workspace gate 265).

## P6b increment 2 + P6 closeout — golden set, `inf eval`, judge, tuning round (Session 21)

Golden set: 25 authored docs (17 MD / 4 TXT / 4 HTML) + 45
questions (27 answerable / 9 multi_hop / 9 unanswerable, gold
chunk ordinals verified against dumped chunks). Retrieval
(macro over answerable+multi): recall@5 **0.9722**, MRR
**0.8542**, context precision@5 0.2389 (gold proxy, non-gated)
— identical in v1/v2 (retrieval unchanged by tuning).

**v1 full run** (single-run labelled; generation 2781 s,
judge 549 s): citation validity 1.0000 (21/21 answered),
abstention 0.6667 (3/9 unanswerable answered: q40/q42/q45),
faithfulness **0.7619** (16×1.0, 5×0.0; 21/21 scored, 0
unparsed) → verdict FAIL. Evidence:
`/var/tmp/opencode/p6b2/fullrun/` (unjudged) +
`/var/tmp/opencode/p6-closeout/report-v1-judged.*`.

**Judge pin (founder pick):** Qwen3.5-2B-Q4_K_M
(`qwen3.5-2b-chat`, 1,280,835,840 B, SHA-256 `aaf42c8b…`
pinned in `models/manifest.json`, fetch-verified) with the
pinned Qwen3.5-0.8B tokenizer (byte-identical to upstream
Qwen3.5-2B tokenizer.json, SHA `5f9e4d49…`). Dev-time only.

**Bounded tuning round (founder-approved, kill pre-stated):**
relevance gate `MIN_TOP_COSINE=0.54` over presented-hit dense
cosines (calibration `/var/tmp/opencode/p6-closeout/calib.txt`:
answerable+multi min 0.5809, unanswerable cluster ≤0.4997
except q37/q40 outliers — **dev-set calibrated on this golden
set, disclosed**) + prompt strengthening (quote-bound claims,
topic abstention, second few-shot abstention example).
Mini-golden smoke (8q: q01/q05/q08/q10/q18/q33/q40/q42,
1747 s incl. ingest): gate abstained q42 (`low_relevance`),
control q01 intact, q10 flipped to answered/1.0, q18/q33
flipped to abstained.

**v2 full run** (generation 3430 s, judge 313 s; official
committed report `eval/reports/report.json`): recall@5
0.9722 PASS, MRR 0.8542 PASS, citation validity 1.0000 PASS,
abstention **0.8889 PASS** (8/9; q42/q45 flipped to gated
`low_relevance` — 7 total incl. already-abstained
q38/q39/q41/q43/q44 — q40 sole answered-but-unanswerable), faithfulness **0.7500 FAIL**
(15/20; zeros q12/q13/q15/q34/q40; 20/20 scored, 0 unparsed,
all metrics independently recomputed from report rows) →
verdict **FAIL**. Errors 0 both runs. Per-question churn
v1→v2: +4 faith-1 flips, +3 faith-0 flips, −4 faith-1 lost to
format abstention, q34 degraded 1.0→0.0 — prompt wording is
not a reliable lever on the 0.8B generator; the residual is
entailment, which mechanical quote validation cannot catch.

**Disposition (ADR 0019):** P6 closed with faithfulness FAIL
retained and renegotiated to a post-v1.0 stretch item;
PDF/DOCX deferred post-P6 (MD/TXT/HTML ship). Evidence:
`/var/tmp/opencode/p6-closeout/` (calib, mini1, fullrun2,
judge logs, fetch-verify). No faithfulness claim is made for
the 0.8B RAG path.

## Post-P9 Vulkan GEMV spike (Session 24, ADR 0020)

Native-Vulkan (ash) single-token GEMV-chain spike on the RTX 3050M,
same Qwen3.5-0.8B Q4_K_M census as ADR 0015 (151 tensors,
518,934,528 B/token, one recorded command buffer, submit+fence
timing). Three tilings, all correct (cosine ≥0.999988 vs CPU dot_row),
all KILL vs the pre-stated ≤7.5 ms/token (≈69 GB/s) line: warp-per-row
lane-strided 31.581 ms (16.43 GB/s); lane-per-row shared-activation
59.131 ms (8.78 GB/s); coalesced element-range 37.795 ms (13.73 GB/s).
Comparators measured the same session (same GGUF, 128 tokens greedy):
ours CPU 29.20 tok/s (TTFT 0.684 s), ours wgpu 4.92 tok/s (TTFT
4.058 s), llama.cpp Vulkan tg128 136.74 tok/s (pp512 5605 tok/s).
Stage 2 (attention/GDN/norms) never unlocked. Evidence:
`/var/tmp/opencode/vulkan-spike/stage1{,b,c}.log`; record:
`docs/adr/0020-vulkan-gemv-spike-kill.md`.

**Stage-0 addendum (2026-12-12):** faithful shared-memory tiled GEMV
(R=64, cooperative loads, integer dot per group) measured **22.900 ms/token
(22.66 GB/s)** median — best of four Vulkan tilings, still KILL vs the
≤7.5 ms line and under the 50 tok/s total budget (~43.7 tok/s GEMV-only
implied). Evidence: `/var/tmp/opencode/vulkan-spike/stage0.log`.
