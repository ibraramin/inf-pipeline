# ADR 0012 — P4 perf: (a3) gemv2 tuning round — kill criterion fired

Status: accepted 2026-12-09 (Session 14). Founder picked option
(a3) from ADR 0011 §Consequences at the Session 14 approval gate:
a bounded gemv2 tuning round targeting byte-weighted GEMV
≤7.5 ms/token (≥69 GB/s effective over the 518,934,528 quantized
bytes/token, incl. Q4_K and small-shape latency), with the kill
criterion stated before measurement — failure goes to (b) cudarc
vs (c) renegotiate with evidence. This is a spike measurement, not
a second gated perf attempt; the P4 gate remains failure #1
(`docs/parity/p4b-b-gate.md`), VRAM PASS (1541 MiB) unchanged, and
TTFT@2k remains unmeasured — not claimed.

## Target (stated before the measurement)

Byte-weighted GEMV time over the ADR 0011 per-dtype byte totals
(Q6_K 246,435,840 B + Q4_K 168,689,664 B + Q5_K 103,809,024 B =
518,934,528 B/token, at each dtype's measured batched rate in the
*same* run) ≤7.5 ms/token, i.e. ≥69 GB/s effective, leaving
~2.5 ms/token for attention@2k/GDN/host within the 10 ms/token
budget at 100 tok/s. Primary metric: batched-token rate
(tokens=64, median of 5), single-command spike
(`gpu_gemv_spike --per-dtype`) on the RTX 3050M (Vulkan).

## Method

Bounded sweep (≈10 configs + repeats, serial GPU, every serious
run persisted to `/var/tmp/opencode/p4-a3-spike/`): shape sweeps
(WG 32/64/128 × ROWS_PER_WG 4/8/16; ROWS=12 was adopted after the
optimization configs at WG64 and repeated 5× as the final config),
packed scale decode
(one vec4 load for dm/dmin/scales + packed extraction), integer
dot domain (Sq/Sa integer sums, scales applied once per chunk),
vec4 header loads (Q4_K/Q5_K), direct word loads (Q6_K). Cosine
hard-checked vs the current kernel on identical activations in
every run. A multiply-based "fast f16 decode" variant was tried,
produced cosine 0.108, was root-caused (f16→f32 bitcast is not a
pure 2^-112 scaling) and discarded entirely — the failure is
recorded in the persisted logs, not hidden. No cross-config
maxima mixing: weighted times are computed per single run.

## Results

| Config (batch GB/s) | embed Q6_K | attn_qkv Q5_K blk0/blk1 | blk.3 attn_q Q4_K | weighted ms/token (eff. GB/s) |
|---|---|---|---|---|
| Baseline WG64·R8 (ADR 0011) | 56.42 | 58.77 / 56.70 | 49.36 | 9.584 (54.2) |
| WG64·R4 / R16 | 54.48 / 53.54 | 49.72–59.72 | 43.61 / 46.90 | 10.40 / 10.00 |
| WG128·R8 / WG32·R8 | 40.24 / 54.32 | ~42 / ~47 | 36.60 / 38.91 | 13.19 / 11.05 |
| + packed scales | 60.78 | 63.18 / 63.50 | 51.01 | 9.000 (57.7) |
| + integer dot | 57.87 | 66.77 / 63.15 | 55.89 | 8.876 (58.5) |
| + Q6 direct loads, vec4 dm/sw | 68.12 | 59.63 / 60.91 | 52.87 | 8.531 (60.8) |
| Final WG64·R12 (5 runs) | 62.85–74.05 | 57.77–63.61 | 53.08–55.80 | **8.15–8.61, median 8.38 (61.9)** |
| Orchestrator reruns r1/r2/r3 (final files; r3 post-fix) | 67.68–70.21 | 59.08–61.60 / 59.16–61.91 | 50.98–52.58 | **8.49–8.55 (≈61.0)** |

Cosine 1.000000 in every retained run. Improvement over the
ADR 0011 baseline ≈ +12% weighted, but Q4_K never reaches the
line in any configuration (best observed 55.89 GB/s in config 06;
final-config runs 53.08–55.80; orchestrator reruns on the final
files 50.98–52.58; sweep minimum 36.60 at WG128) and the best
single run anywhere (8.15 ms, 63.7 GB/s) still misses the line.
Run-to-run variance is large (final-config Q6_K batch repeats
62.85–74.05 GB/s, clock residency; 57.87 belongs to config 06);
all verdict arithmetic uses per-run weighted times.

Small-shape latency (single-token sync rates, final config,
5 fixer runs + 2 orchestrator reruns, persisted in
`small-shape-sync.txt`): the large embed tensor syncs at
82.5–87.6 GB/s, but the small per-layer projections are
sync-bound — attn_qkv Q5_K 18.4–31.5 GB/s and attn_q Q4_K
15.8–20.6 GB/s vs their 51–64 GB/s batched rates. The
byte-weighted target was defined on batched rates and already
misses; single-token decode of the ~250 small projections
would run slower still without the device-resident redesign.

## Census (what a device-resident path must also cover)

Read-only inventory this session (all `file:line` in the Session 14
handoff): 288 sequential blocking GDN head-steps/token
(18 recurrent layers of 24 trunk layers × 16 heads,
`arch/qwen35.rs:1147-1164`; one dispatch +
submit + blocking readback each, `backend/wgpu_backend.rs:1659-1727`)
≈93.9 ms/token at the S12 rate — must become one dispatch per
layer. Every non-persistent op allocates fresh buffers + a new
blocking staging readback per call (`wgpu_backend.rs:132-169`);
total ≈542 blocking submit+readbacks/token. Host-resident between
GPU ops: embedding dequant, per-head QK norms, GDN conv/SiLU/
L2-norm/gates/gated-RMSNorm (×18), residual adds, FFN activation,
sampling (`backend/mod.rs:13-15`). Attention@2k KV reads are
≈50.3 MB/token unique FP32 (6 layers × 2 KV-heads × 256 × 2048 ×
4 B × K+V; up to 192 MiB logical via GQA×4 reread) — an estimate
(~1.0 ms at 52 GB/s *if* served at GEMV rates), not a measurement;
the S12 attention census used head_dim 128 vs production 256 and
does not scale. TTFT@2k: no measurement exists (GPU prefill is
token-by-token today); do not claim.

## Decision

**The (a3) kill criterion fired: ≤7.5 ms/token byte-weighted is
unattainable with the gemv2 kernel structure on the 3050M after a
bounded sweep.** Median final-config GEMV-only time is
8.38 ms/token (orchestrator-confirmed 8.49–8.55 ms, r1/r2/r3, on the final
files), leaving ≤1.6 ms for attention@2k + batched GDN + all host
work — the census gives no reason to believe that fits. Per the
pre-stated a3 terms, the next founder pick is (b) vs (c) below;
the device-resident redesign on gemv2 was the alternative
rejected at the a3 gate and this evidence strengthens that
rejection (it would start at ~8.4 ms GEMV-only). gemv2 remains
spike-only at its tuned final config (WG64 · ROWS 12 · packed
scales · integer dot · vec4 dm/sw · direct Q6 loads; production
`matvec`/`matvec_multi` routing bit-unchanged, non-fatal optional
init preserved). P4 gate stays failure #1; baseline decode
4.79–4.80 tok/s unchanged. P5 may proceed on CPU evidence and
must not claim the ≥100 tok/s GPU gate.

## Consequences / next decision for the founder

Pick one before any second gated perf attempt (per the a3 kill
terms):

1. **(b) cudarc fallback ADR + spike** — highest kernel ceiling,
   but needs a CUDA toolkit install (none present on this
   machine), a founder-owned north-star "no CUDA-only backend"
   clarification (`docs/NORTH-STAR.md:32`), and a second backend
   to maintain. The spike should carry the same pre-stated
   byte-weighted ≤7.5 ms/token milestone before any redesign.
2. **(c) renegotiate** the ≥100 tok/s @2k target/scope
   (founder-owned north-star metric, `docs/NORTH-STAR.md:50`) —
   e.g. a lower GPU target, a CPU-profile target, or dropping the
   GPU perf gate while keeping VRAM/correctness gates.

Deferred for either GPU path (unchanged): per-layer batched GDN
dispatch, persistent activation buffers, host-op inventory
removal, attention@2k measurement, TTFT@2k measurement.
