# Roadmap — Inf-Pipeline v1.0

Status: active · Owner: orchestrator · 2026-12-08
North star: `docs/NORTH-STAR.md` · Spec: `docs/specs/0001-product-spec.md`

## Principles

1. **Evidence before claims.** Every phase ends with a runnable gate; a phase is
   not done because code exists.
2. **Bring-up before brilliance.** Qwen3 dense first, hybrid second, GPU third.
   Every step has a usable artifact and a fallback.
3. **One work-burst per session.** Read state, plan, approve, execute, gate,
   review panel, commit, handoff. Wrap at the context checkpoint.
4. **No silent scope.** Related ideas become follow-ups in the state file, not
   surprises in the diff.

## Phase map

Estimated total: **≈18 sessions (S0–S17), 1–2 months**
(original estimate — superseded for P6–P10 by the Session 20
re-estimate below: 13–17 sessions, v1.0 ≈S35).

| Phase | Sessions | Outcome | Gate (one line) |
|---|---|---|---|
| **P0** | S0 (bootstrap) | Research, spec, ADRs, roadmap, scaffold | `cargo test --workspace` + JSON/script checks + review panel |
| **P1** | S1–S2 | Engine foundations; Qwen3 dense end-to-end; tokenizer parity; embedding mode | `parity.sh` (CPU, Qwen3-0.6B Q8_0): cosine ≥ 0.999, top-1 ≥ 4/5; tokenizer fuzz 100% |
| **P2** | S3–S4 | Fused Q4_K/Q6_K/Q8_0/Q5_K/Q4_0 kernels, Q8 activations, blocked prefill, AVX2 + threading (AVX-512/NEON deferred until validating hardware) | `scripts/bench.sh`: ≥ 3× decode vs dequant-f32 (Q4_0 2.5×); Q4_K logits cosine ≥ 0.9995 vs f32 ref |
| **P3** | S5–S6 | Qwen3.5 hybrid: GDN, partial RoPE, zero-centered norms, thinking, MTP | `parity.sh` (Qwen3.5-0.8B, CPU): top-1 ≥ 4/5, cosine ≥ 0.999; GDN recurrent vs chunked ≤ 1e-4 |
| **P4** | S7–S8 | wgpu backend: quant GEMM/GEMV, attention, GDN, KV, parity + perf | `parity.sh --backend wgpu`; `bench.sh`: ≥ 100 tok/s on 3050M (renegotiated to stretch by ADR 0017, Session 18), VRAM < 2 GB at 8k |
| **P5** | S9 | OpenAI-compatible server, embeddings, cancellation, Tauri bridge spike | `api-smoke.sh`: streaming chat + embeddings via an OpenAI client; `cargo test -p inf-server` |
| **P6** | S10–S11 | RAG: ingest, contextual chunks, hybrid + RRF, rerank, citations, eval harness | `inf eval`: recall@5 ≥ 0.85, citation validity ≥ 0.95, faithfulness ≥ 0.85, abstention ≥ 0.80 |
| **P7** | S12–S13 | Tauri app: chat, thinking, citations, documents, inspector, settings, first run | `npm run build`; screenshot gate; manual UX checklist; interaction budgets |
| **P8** | S14 | Customization: schema, UI bindings, personas, themes, recipes, portable, import | schema↔UI coverage test; recipe round-trip; `inf config validate`; custom GGUF import |
| **P9** | S15–S16 | Packaging: NSIS offline + web, deb + AppImage, CI release, updater, smoke | `smoke.sh` on clean Ubuntu container; Windows install checklist with screenshots |
| **P10** | S17 | Hardening, docs, demo, final evidence pack, release | Full gate suite + parallel review panel + benchmark/eval reports committed |

## Phase details

### P0 — Research, specification, scaffold (S0)

Delivered in this session: cited research digest, north-star draft, architecture,
seven ADRs, product spec, this roadmap, config schema v0, benchmark methodology,
workspace skeleton, model manifest + fetch script, CI stub, state files, and the
tiny-infer audit PR.

**Gate:** `cargo check --workspace`; `cargo test --workspace`; JSON validation;
`bash -n scripts/fetch-models.sh`; review panel (≥ 2 reviewers, ≥ 2 requirements
reviewers); bootstrap commit.

### P1 — Engine foundations + Qwen3 dense (S1–S2)

**Status: complete (2026-12-08, Session 5).** Gate report:
`docs/parity/p1-gate.md` — tokenizer 200/200, logits min cosine 0.999161 /
top-1 5/5, chat-template case 0.999749, 200-token Q4_K_M generation, embedding
sanity, Q4_K/Q6_K fixtures bit-exact vs llama.cpp.

- Import tiny-infer seams with attribution: GGUF parser, sampling, SSE framing,
  parity harness.
- Rewrite the dtype layer against the current `ggml_type` table (audit F1/F2);
  add per-type block sizes, offset/overlap validation, real-file fixtures.
- Tokenizer: `tokenizers` crate + pinned `tokenizer.json`; Qwen pre-tokenizer;
  special tokens; native ChatML templates for Qwen3, with `enable_thinking`.
- Qwen3 architecture: config from GGUF metadata; QK-norm; GQA; RoPE; SwiGLU;
  tied embeddings; prefill + incremental decode; sampling suite.
- Embedding mode (last-token pooling, L2, instruction prefix) and reranker
  scoring (yes/no logits) on the same runtime.
- CLI: `inf run`, `inf embed`; `scripts/fetch-models.sh` exercised.

**Gate:** Qwen3-0.6B Q8_0 parity vs llama.cpp (cosine ≥ 0.999, top-1 ≥ 4/5);
tokenizer fuzz (200+ strings) 100% exact; embedding sanity (paraphrase > unrelated
by margin); coherent 200-token generation.

### P2 — Fused quantized kernels (S3–S4)

**Status (2026-12-09, Session 7): gate-critical path and S7 remainders landed
except the untestable SIMD paths.** Gate report: `docs/parity/p2-gate.md`.

Landed: Q8_0/Q8_K activation quantization with llama.cpp conventions; fused
AVX2+FMA kernels for Q8_0×Q8_0, Q4_K×Q8_K and Q6_K×Q8_K (runtime dispatch,
scalar fallback); `ops::matvec` on the fused path with the dequantize-to-f32
baseline behind `matvec_dequant_f32`; a persistent rayon pool (ADR 0008);
criterion benches; `crates/engine/tests/kernel_gate.rs` and
`crates/engine/tests/q4k_self_parity.rs`; Q4_K_M self-parity + llama.cpp
top-1 5/5; Q8_0 parity min 0.999505 (P2 and S7 re-run), chat 0.999768.

S7 additions: blocked prefill (`ops::matvec_multi` + `Qwen3Engine::block_forward`)
with a bit-identical logits gate (`tests/prefill_batch.rs`) and 3.21× faster
prefill at 39 tokens (2.67× at 282); fused Q4_0×Q8_0 and Q5_K×Q8_K kernels with
scalar references and Q5_K dequantization; per-dtype kernel-gate floors; a
committed criterion baseline (`benchmarks/criterion-baseline.json`) with
`scripts/bench-baseline.sh` / `scripts/perf-check.sh` (ratio tripwire) and the
machine-independent ratio gate in CI; the default worker count now follows
physical cores (8 on the 6800HS) while gates pin `INF_THREADS=16`.

Measured with no reproducible effect (recorded in the gate report): software
prefetch and four accumulator chains for Q4_K/Q6_K; the A/B is inconclusive
because unchanged dequant baselines drifted −20.7%…+23.2% between runs, so the
simpler two-chain form ships. Deferred with reasons: AVX-512 dispatch and NEON
kernels (no validating hardware in this workspace).

- Packed tensor registry (no dequantize-to-f32), per-tensor dtypes.
- Q4_K/Q6_K/Q8_0/Q4_0/Q5_K loaders; Q8_0/Q8_K activation quantization.
- Fused `vec_dot` microkernels: AVX2+FMA; thread pool over rows; blocked
  prefill over rows × prompt tokens.
- Criterion benches with a committed baseline; the in-process ratio floors run in
  CI, the absolute-time baseline comparison locally (`scripts/perf-check.sh`).

**Gate:** decode ≥ 3× the dequant-f32 baseline at equal threads (Q4_0, whose
dequant baseline is much cheaper, at 2.5×); Q4_K logits cosine ≥ 0.9995 vs the
f32 reference; llama.cpp Q4_K parity top-1 ≥ 4/5; memory reduction documented
in `docs/BENCHMARKS.md`.

### P3 — Qwen3.5 hybrid (S5–S6)

- GDN: q/k/v/z/b/a projections, depthwise conv state, fp32 gates, L2 norm,
  delta-rule recurrent decode, chunk-64 prefill with triangular solve, gated
  RMSNorm output.
- Full-attention layers: interleaved q/gate projection, zero-centered QK-norm,
  partial RoPE (first 64 dims), sigmoid output gate.
- Chat template + thinking mode; stop-token handling.
- MTP head: load, draft, batched verification, replay on reject (stretch within
  the phase; toggle default off until it clears its gate).

**Gate:** parity vs llama.cpp `qwen35` (BF16 and Q4_K_M): top-1 ≥ 4/5, cosine
≥ 0.999; recurrent vs chunked state ≤ 1e-4 relative; thinking-mode generation
sane; ≥ 30 tok/s CPU Q4_K_M on the 16-thread profile. MTP: acceptance ≥ 50% and
≥ 1.3× decode speedup, else the toggle stays off.

**Disposition (ADR 0009, Session 8):** BF16 keeps the strict ≥0.999 cosine
oracle; Q4_K_M is gated at top-1 ≥ 4/5 and cosine ≥ 0.99 (P2 precedent).
Chunk-64 prefill and its ≤1e-4 equivalence item are deferred (recurrent
prefill ships). MTP is cut for the 0.8B (no `nextn` tensors in the pinned
GGUF). The 30 tok/s @16T gate is measured idle, median of ≥3 repeats
(loaded runs are informational). P3 closes under this disposition.

### P4 — wgpu backend (S7–S8)

- Backend trait and device selection; weight upload with adapter limits and
  suballocation; KV cache buffers; quantized GEMV/GEMM; RMSNorm variants; RoPE;
  attention decode/prefill; GDN recurrent and chunked kernels; host-side
  sampling.
- CPU↔GPU parity harness with per-layer dumps; VRAM accounting.
- Bench matrix: CPU vs wgpu vs llama.cpp on identical files and contexts.

**Gate:** GPU logits cosine ≥ 0.999 vs CPU on 5 prompts; ≥ 100 tok/s decode
Q4_K_M @ 2k on the 3050M (renegotiated to stretch — `stretch: ≥100 tok/s
(not a v1.0 gate; ADR 0017)`, Session 18; failure #1 retained, see the P4
closeout note at the end of this section); VRAM < 2 GB @ 8k; GDN chunked
prefill equals
recurrent decode within tolerance. If the perf gate fails twice, execute the
fallback contract — CUDA via `cudarc` to keep the flagship GPU-accelerated; if
no GPU backend can run the hybrid model within budget, stop and renegotiate
scope with the founder (record the decision in an ADR).

**P4a carve-out (Session 9, founder-approved split):** P4a landed in
`0a08206` — backend trait, device selection, weight upload/slab
suballocation, quantized GEMV, trait-level RMSNorm/RoPE/KV, and the
`BACKEND=wgpu` parity harness (see `docs/parity/p4a-gate.md`).
The remainder — attention decode/prefill kernels, GDN recurrent +
chunked kernels, GEMM/GPU prefill, engine wiring of RMSNorm/RoPE/KV,
per-layer dumps, and the ≥100 tok/s @2k + VRAM < 2 GB @8k perf
gate — is P4b. The gate text above is unchanged. P4b-a then landed
attention decode + the GDN recurrent step in `b0abd9e` (see
`docs/parity/p4b-a-gate.md`); chunked prefill, GEMM/GPU prefill,
per-layer dumps, and the perf gate remain P4b-b. **P4b-b then
landed the code** (`3267b22` + `216982e`, Session 11, after the
due alignment audit `0699d0d`): CPU chunked GDN prefill wired
(GPU sessions recurrent — chunked ≤1e-4 equivalence proven for
the CPU kernel/path), batched-token WGSL GEMM for Qwen3 prefill
(fallback 0 stamped), per-layer INFL v2 dumps (no CPU↔GPU
divergence at 0.999), and `parity.sh` fallback stamping. **Perf
gate NOT met:** GPU decode median 4.80 tok/s vs ≥100 @2k (first
gated attempt; P4a/P4b-a numbers were informative-only), VRAM
PASS (1541 MiB < 2 GB @8k cap). P4 stays open on the perf item
only — founder decision required (wgpu sync-removal redesign vs
cudarc fallback ADR vs renegotiate) before a second gated
attempt. See `docs/parity/p4b-b-gate.md`. **Session 12 spike
(ADR 0010):** founder picked the sync-removal spike-first option;
batched-vs-sync GEMV ablation projects a 14.9–15.0 tok/s upper bound for
sync-removal-only (kernel throughput 7.7–11.1 GB/s effective on Qwen3.5 tensors, not
readback latency) — kill criterion fired, that redesign as scoped
is rejected (not a second gated attempt; gate still failure #1).
Next founder pick: cudarc ADR+spike vs wgpu GEMV kernel-rewrite
spike vs renegotiate. **Session 13 a2 spike (ADR 0011):** founder
picked the kernel-rewrite spike; gemv2 superblock kernels pass the
pre-stated ≥52 GB/s milestone on embed Q6_K (54.8–60.3 GB/s) and
attn_qkv Q5_K (56.7–59.3 GB/s) batch, cosine 1.000000 — but the
largest real Q4_K tensor streams 48.29 GB/s and the byte-weighted
GEMV-only bound is 9.3–9.8 ms/token (~99–105 tok/s before
attention@2k/GDN/host), so the gate is not proven (not a second
gated attempt; failure #1 stands). Next founder pick: (a3) gemv2
tuning to ≤7.5 ms/token byte-weighted vs device-resident redesign
now vs cudarc vs renegotiate. **Session 14 a3 tuning (ADR 0012):**
founder picked (a3); bounded sweep (WG/ROWS shapes, packed
scales, integer dot, vec4 dm/sw, direct Q6 loads) reaches median
8.38 ms/token byte-weighted (61.9 GB/s; orchestrator-confirmed
8.49–8.51 ms), Q4_K best 55.89 GB/s (final runs 51.0–55.8),
small-projection sync rates only 16–32 GB/s — the pre-stated
≤7.5 ms/token kill criterion fired (not a second gated attempt;
failure #1 stands). Census added: 288 blocking GDN head-steps/
token, ≈542 blocking submit+readbacks/token, host-op inventory,
attention@2k ≈50.3 MB KV/token estimate, TTFT@2k unmeasured.
Next founder pick: (b) cudarc ADR+spike vs (c) renegotiate
≥100 tok/s @2k. **Session 15 cudarc spike (ADR 0013):** founder
picked (b) (toolkit gate: user-local pip-venv libnvrtc 12.9, no
system install); direct CUDA Q4_K/Q5_K/Q6_K GEMV compiled at
runtime by NVRTC via cudarc 0.19.10 (spike-only, correctness vs
CPU `dot_row`) reaches byte-weighted median 8.42 ms/token
(61.7 GB/s; five full runs 8.17–8.62 ms) — the same ≤7.5 ms
milestone as (a3) is not met, converging with the wgpu gemv2
plateau within noise (not a second gated attempt; failure #1
stands). Next founder pick: (c) renegotiate ≥100 tok/s @2k vs
(b2) deeper CUDA redesign commitment. **Session 16
comparator + (b2-wgpu) device spike (ADR 0014/0015):**
founder picked comparator-first; pinned llama.cpp Vulkan
decodes the same GGUF at 134.00 ± 1.54 tok/s @d2048 on the
3050M (≈69.5 GB/s end-to-end equivalent), so the plateau is
kernel-structure-bound and the feasibility case for (c)
was withdrawn. Founder re-picked (b2-wgpu) spike-first; the
decode-shaped device-resident chain spike (single-token
dependent GEMV chain, batched GDN 1 dispatch/layer,
attention@2k, norms/RoPE; spike-only, production routing
unchanged) **KILLs both pre-stated lines in all six runs**
(GEMV 16.49–20.57 ms/token vs ≤7.5; other ops 38.02–41.42
vs ≤2.5; recording measured ≤1.4 ms and excluded still
fails; not a second gated attempt, failure #1 stands).
Next founder pick: (b3) single-token-shaped kernel spike
vs (c) renegotiate (schedule grounds) vs (b2-cuda).
**Session 17 (b3) Stage-1 gemv1 spike (ADR 0016):**
founder picked (b3), GEMV-first stage; llama-pattern
single-token kernels (WG64·ROWS8 final after a 3-variant
release sweep) reach 13.392-18.496 ms/token byte-weighted
over ten full runs in the identical chain harness —
every run ≥1.79× the unmoved ≤7.5 ms kill line, KILL
(not a second gated attempt; failure #1 stands).
Adapter SUBGROUP is advertised but Naga 31 rejects
`enable subgroups;`, so the subgroup reduction llama
relies on is unavailable through wgpu 31 (tree shipped;
conditional feature request reverted in panel fixes).
Attention alone (27.0 ms) exceeds the whole 10 ms/token
budget regardless. Next founder pick: (c) renegotiate
vs (b3-2) attention spike (necessary, not sufficient)
vs (d) subgroup-capable native-Vulkan stack spike.
**P4 closeout via (c) (Session 18, ADR 0017):** founder
delegated the ADR 0016 pick to the orchestrator, whose pick
is (c) renegotiate (recorded in `state/session-state.json`,
commit `a8aa62b`); founder-authorized, orchestrator-applied
(one-time authorization 2026-12-10) `docs/NORTH-STAR.md:50`
edit (target cell → `stretch: ≥100 tok/s (not a v1.0 gate;
ADR 0017)`). Failure #1 is retained verbatim in substance —
GPU decode median 4.80 tok/s vs ≥100 tok/s @2k, first gated
attempt (`docs/parity/p4b-b-gate.md`) — not erased and not
retroactively passed. P4 closes on parity + VRAM (BF16 GPU
0.999994, Q4_K_M GPU 0.998785, VRAM PASS 1541 MiB < 2 GB; see
ADR 0017), with the ≥100 tok/s item renegotiated from a v1.0
gate to stretch. (d) subgroup-capable native-Vulkan is a
deferred stretch (needs a founder-owned north-star
wgpu-contract clarification; revisit only if schedule recovers
after P5–P9); (b3-2) attention rewrite is rejected as
insufficient alone (attention 27.0 ms exceeds the whole
10 ms/token budget). P5 may proceed on CPU evidence and must
not claim the ≥100 tok/s GPU gate; production routing/code is
unchanged by this closeout; this engine's TTFT@2k is still
unmeasured. All Session 9–17 notes above stand unchanged.

### P5 — Server and integration (S9)

- `inf-server`: `POST /v1/chat/completions` (SSE), `/v1/embeddings`,
  `/v1/rerank`, `/v1/models`, `/health`; cancellation; concurrency limit;
  optional bearer token on loopback.
- Tauri bridge spike: typed commands + streaming channels; no sidecar.

**Gate:** `scripts/api-smoke.sh` passes with curl and an OpenAI-compatible
client; cancellation < 100 ms; `cargo test -p inf-server`.

**Closeout (Session 19):** gate met — `scripts/api-smoke.sh` PASS on
Qwen3-0.6B-Q4_K_M (CPU; streaming chat `finish=stop` + `[DONE]`,
embeddings dims=1024, models list correct, cancellation probe
36.9 ms <100 ms, orchestrator run; writer-observed 32.0 / 43.6 ms)
and `cargo test -p inf-server` 17 passed (task gate OK 3/3, 160
workspace tests initially, 169 after panel-fix tests; evidence
`/var/tmp/opencode/p5/`). Client form,
precisely (panel fix round): the smoke runs **curl** checks
(health/models/non-streaming chat, bodies json-parsed) plus the
**real OpenAI Python SDK** when importable via the smoke venv
(`/var/tmp/opencode/p5/smoke-venv`, `CLIENT_MODE=sdk:<version>`
printed), falling back to a stdlib client (`CLIENT_MODE=stdlib`)
otherwise; the cancel probe requires all 3 attempts <100 ms
(writer SDK run 24.7/24.8/25.0 ms; orchestrator SDK rerun
18.6/18.2/24.2 ms, `/var/tmp/opencode/p5/api-smoke-fix.txt`).
Panel round-1 blockers
(empty-token guard bypass, JSON-rejection envelope, smoke client
form) fixed; `cargo test -p inf-server` now 26 passed (workspace
143+26=169). Delivered:
`inf-server` with health/models/chat (SSE + non-stream)/embeddings/
rerank, optional bearer (non-loopback requires a token), 1
concurrent generation else 429, serialized model ops. Tauri spike
delivered as **contract-only** per founder pick A (typed
commands/events + in-memory handler, no tauri dependency); the
real Tauri shell remains P7. CPU evidence only — no GPU tok/s
claim (ADR 0017). Follow-ups carried: pin + fetch the reranker
GGUF and Qwen3-Embedding-0.6B before P6 (rerank on chat weights is
semantically meaningless meanwhile); wire `config.toml` loading
(CLI flags currently mirror `docs/CONFIG.md` defaults);
prefill-phase cancellation (today decode-phase only); in-band
mid-stream error chunk (today SSE closes with `[DONE]` + server
log). Detail: `docs/BENCHMARKS.md` P5 section. All Session 9–18
notes above stand unchanged.

### P6 — RAG (S10–S11)

- Ingestion: PDF/MD/TXT/HTML/DOCX, structure-aware chunking, metadata.
- Contextual prefixes (batch engine job), embeddings, SQLite schema, FTS5,
  vector table, index manifest.
- Retrieval: paraphrases, hybrid RRF, rerank, MMR, citation assembly, quote
  validation, optional single agentic retry.
- Golden set (30–60 questions, 25 documents) + `inf eval` with judge-free
  metrics first, then a 4B local judge (dev-time).

**Gate:** recall@5 ≥ 0.85, MRR ≥ 0.70, citation validity ≥ 0.95, faithfulness
≥ 0.85, abstention ≥ 0.80; report committed under `eval/reports/`.

**Prep (Session 20):** Qwen3-Embedding-0.6B-Q8_0 fetched and
SHA-verified (`scripts/fetch-models.sh --only
qwen3-embedding-0.6b`); real-model embedding sanity paraphrase
0.889857 vs unrelated 0.213960, dims 1024, L2 1.0 (chat
baseline was 0.8902/0.7973). Reranker pinned — no official
Qwen GGUF exists, so community quant
`mradermacher/Qwen3-Reranker-0.6B-GGUF` Q8_0 (sha256
`c525a744…`) is in the manifest bundle set and validated
in-engine (`/v1/rerank`: relevant 0.98746 vs irrelevant
~1e-05). TTFT@2k measured single-run: CPU 16T 93.227 s, GPU
wgpu 426.343 s vs north-star GPU <1 s — NOT met, no longer
unmeasured (`inf run` now prints prefill/ttft). Evidence:
`/var/tmp/opencode/p6/`, detail in `docs/BENCHMARKS.md`
P6-prep section. Founder approved Option A at the Session 20
gate ("Proceed with option A"); execution split P6a
(ingest + store + retrieval) / P6b (citations + golden set
+ `inf eval`) with the roadmap gate unchanged at P6 end,
starting after the Session 20 panel-close/commit and the
Session 21 alignment audit.

**Plan (Option A, approved by founder at the Session 20
gate):** P6a — MD/TXT/HTML ingest first (pure Rust), then
DOCX (zip+XML) and PDF (best-effort pure-Rust extractor; no
MuPDF/AGPL per NORTH-STAR constraints); structure-aware
chunking with heading-path contextual prefixes; SQLite
FTS5 + vector store on the pinned embedding model; hybrid
BM25+dense RRF retrieval, rerank + MMR (landed as P6a
increment 3 completing retrieval, Session 21 — label
reconciled here). P6b — structured
citations (generator selects chunk ids, quotes assembled
mechanically and verbatim-validated); golden set (25 docs,
30–60 questions + unanswerable set); `inf eval` judge-free
first, 4B local judge dev-time. **Weakest assumption:** the
0.8B generator sustains citation validity ≥0.95 / faithfulness
≥0.85, and a self-authored golden set does not inflate
recall — mitigated by structured (extractive) citations
decoupling validity from quote-copying. **Alternative if
that fails:** fully extractive answering (quotes + templated
synthesis). *Change-my-mind trigger:* P6a recall@5 <0.85
after tuning → fund LLM-generated contextual prefixes
(batch engine job) before P6b.

**Closeout (Session 21, ADR 0019):** P6 CLOSED under founder
disposition with one gate item failed and retained. Official
committed report (`eval/reports/`, v2 after the bounded tuning
round): recall@5 0.9722 PASS, MRR 0.8542 PASS, citation
validity 1.0000 PASS, abstention 0.8889 PASS (relevance gate
`MIN_TOP_COSINE=0.54`, dev-set calibrated on this golden set —
disclosed in ADR 0019), faithfulness 0.7500 FAIL (≥0.85; v1
pre-tuning 0.7619 also FAIL — prompt churn, generator
entailment residual). Judge pinned: Qwen3.5-2B-Q4_K_M
(`qwen3.5-2b-chat`, SHA `aaf42c8b…`), 21/21 then 20/20 scored,
0 unparsed both runs. PDF/DOCX ingestion deferred post-P6 by
ADR (MD/TXT/HTML ship; revisit at P7 documents manager).
Faithfulness renegotiated to a post-v1.0 stretch item; no
faithfulness claim is made for the 0.8B path. Detail:
`docs/BENCHMARKS.md` P6b closeout section.

### P7 — Frontend (S12–S13)

- Chat UI with streaming, thinking blocks, markdown/code/KaTeX, stop/regenerate/
  edit/branch, citations with hover + source drawer, token/timing stats.
- Documents manager, ingestion progress, chunk preview, collections.
- Retrieval inspector; settings bound to config; first-run wizard; model manager.
- Persistence via core SQLite; keyboard shortcuts; export; error states.

**Gate:** `npm run build`; screenshot gate for every major state; manual UX
checklist (keyboard-only, 1280×720/1920×1080, light/dark, reduced motion);
interaction budgets from the spec.

**Progress (Session 22):** P7 implemented in one burst — research note
(`docs/research/p7-frontend.md`), Tauri 2 shell with engine in-process
(`apps/desktop/`, separate workspace), streaming chat with stop +
regenerate/edit/branch/export, cited Q&A with source drawer and honest
abstention, documents manager (MD/TXT/HTML only per ADR 0019; ingest
progress, chunk preview, enable/disable, delete), retrieval inspector,
model manager + SHA-256 verify, first-run wizard, core-SQLite
persistence. Gate evidence: `npm run build` PASS (exit logged);
workspace task gate 291 tests OK; desktop crate 6 tests + clippy clean
(logs persisted); 16 screenshots at `/var/tmp/opencode/shots/p7-*.png`
(browser-preview mock bridge, labelled in-UI — native-window capture
deferred to P9), every major state vision-checked with defects fixed
and rechecked. Deferred stated in CHANGELOG: PDF/DOCX (ADR 0019),
thinking blocks (no engine reasoning channel in P7), collections +
config.toml binding (P8), packaged data-dir resolution (P9), KaTeX,
syntax highlighting, virtualized list, shadcn/ui init, desktop MMR.

### P8 — Customization (S14)

- `config.toml` schema + JSON schema + validation + hot reload + export/import/
  reset; portable mode.
- Personas, theme packs, recipes, keybindings, per-conversation overrides,
  advanced retrieval panel, dev mode, custom GGUF import.
- Schema↔UI coverage test; invalid-config diagnostics.

**Gate:** schema↔UI coverage test passes; config `export → import` round-trip;
recipe round-trip; custom GGUF import and chat; portable mode verified from a
different working directory; `docs/config.schema.json` published; at least one
theme pack and one recipe shipped.

**Progress (Session 23):** P8 implemented — `inf-config` crate (typed
schema, validation, precedence, hot-reload classes, export/import/reset),
`inf config` CLI, published `docs/config.schema.json`; desktop bound to
config.toml (SQLite settings migrated, mtime reload, effective sampling
incl. top_k/min_p, persona precedence, retrieval knobs incl. RRF k,
per-conversation overrides); custom GGUF import + registry + model
switching; personas, theme pack `midnight-amber` and recipe
`citation-research` shipped; keybindings, dev mode/redacted debug bundle,
portable mode. Tiering recorded honestly: 27/52 keys effective, 14 stored,
10 not-yet-effective (badged in UI with reasons), 1 headless — coverage
script `scripts/config-coverage.py` EXIT 0 (52/52). Evidence: workspace
gate 321 tests OK (`/var/tmp/opencode/p8/task-gate-final.txt`), desktop
21 tests + clippy EXIT 0, npm build EXIT 0, portable smoke PASS
(`scripts/portable-smoke.sh` from a different CWD), GGUF import chat
EXIT 0 (2 tokens from an imported copy), 14 screenshots
`/var/tmp/opencode/shots/p8-*.png` (mock bridge; vision FIXED on recheck).

### P9 — Packaging and release CI (S15–S16)

- NSIS offline + web installers; deb + AppImage; model data package; first-run
  verification and repair; updater with small payload; versioned manifests.
- GitHub Actions release matrix (`windows-latest`, `ubuntu-22.04`), checksums,
  signing hooks, `--selftest`.
- Clean-VM install checklist and screenshots (Windows and Linux).

**Gate:** `scripts/smoke.sh` passes in a clean Ubuntu container (install, selftest,
headless chat, uninstall); Windows install checklist passes on the founder's
laptop; artifacts and checksums published.

**Session 24 progress (2026-12-11):** Linux gate PASSED on 22.04-built
artifacts — `scripts/smoke.sh` run 3 exit 0 in a clean `ubuntu:22.04`
container (install, desktop+CLI `--selftest` with all bundle SHA-256
verified, 2-token headless chat at 37.91 tok/s container CPU, uninstall,
AppImage extract+selftest). Two caught-and-fixed blockers: host-built
artifacts require GLIBC_2.39 (fail on 22.04's 2.35) → artifacts must be
built on ubuntu-22.04 (`scripts/build-ubuntu2204.sh` locally, CI matrix
`release.yml` remotely; packaged binary ceiling measured GLIBC_2.34);
resources staged via `scripts/stage-bundle-models.sh` into
`src-tauri/resources/models/` so installers embed `/usr/lib/Inf-Pipeline/
resources/models/` instead of `_up_`-mangled escapes. Packaged
`Paths` resolution replaces the dev-checkout default (writable primary +
read-only bundled fallback; env/portable precedence preserved, portable
smoke + config coverage still PASS). First-run verify/repair/download
shipped (explicit-only, resumable, SHA-verified; research-first doc
`docs/research/p9-packaging.md`). Founder live-session UI feedback
(unstyled native controls, settings scroll affordance, FirstRun overflow,
chat empty state) fixed and vision-verified. **CI executed (Session 24
follow-up):** release workflow dry-run 48708125556 success on all legs;
tag `v0.1.0-alpha.2` run 48715492244 success incl. publish → draft
release published (deb/AppImage/NSIS offline/NSIS web +
`SHA256SUMS.txt`; alpha.1 publish failed on `gh` repo context, fixed).
**Pending-founder (not claimed):** Windows install checklist on the
founder's laptop against the alpha.2 draft; in-app updater client
deferred post-v1.0 (signing hooks + docs in place, no keypair yet).
Artifacts+checksums local: `/var/tmp/opencode/p9/bundle2204/` + `SHA256SUMS-bundle2204.txt`
(deb sha256 `514854cf…`, AppImage `f6af6d61…`).

### P10 — Hardening and release (S17)

- Performance tuning, memory limits, error UX, logging, accessibility pass.
- `README`, `docs/BENCHMARKS.md`, `docs/CONFIG.md`, demo video/GIF, release notes.
- Final full gate suite + parallel review panel; tag `v1.0.0`.

**Gate:** every gate from P1–P9 runnable in one command and green; final panel
approves; handoff verification table complete.

## Schedule re-estimate (Session 20)

The original per-phase estimates (P6 S10–S11 … P10 S17, ≈18
sessions S0–S17 total) are exhausted: P4 alone took Sessions
9–18 (parity/VRAM gates passed; the ≥100 tok/s @2k gate was
renegotiated to a stretch target, ADR 0017, failure #1
retained), and P5 closed at Session 19. Re-estimate from
actuals (P2/P3 ≈2 sessions each at reduced scope, P5 = 1
session as cut to a contract spike, P6 is the widest
remaining phase):

| Phase | Original | Re-estimate (Sessions 20+) |
|---|---|---|
| P6 RAG | 2 | 4–6 (5 ingest formats incl. no-copyleft PDF/DOCX parsing, chunking/contextual prefixes, FTS5+vector store, hybrid RRF+rerank+MMR, quote-validated citations, 25-doc/30–60-q golden set, `inf eval` + local judge) |
| P7 Frontend | 2 | 3–4 (Tauri shell, screenshot gate per major state) |
| P8 Customization | 1 | 2 (incl. wiring `config.toml` loading carried from P5) |
| P9 Packaging | 2 | 2–3 (Linux gates here; Windows checklist on founder laptop) |
| P10 Hardening | 1 | 2 |
| **Total P6–P10** | **8** | **13–17** |

Planning midpoint ≈15 sessions → v1.0 around Session 35
(counting P6 start at Session 21; no date promised;
alignment audits run inside sessions).
`docs/NORTH-STAR.md:67` ("≈18 sessions (S0–S17)") is now
stale — founder-owned, flagged for the Session 21 alignment
audit (counter reaches 10 at Session 20 close), not edited
by agents. Cut-line order below is unchanged.

## Cut-lines (if time runs short)

Ship in this order: engine parity + benchmarks → RAG eval + citations → app core
→ packaging smoke. Reduce, in order: plugin hooks (P8 stretch), branch
comparison/search (P7 stretch features), MTP (P3 stretch), AppImage (deb still ships),
in-app eval runner.

**Never cut:** parity/falsification gates, citation validation, tokenizer fuzz,
config schema, clean-install smoke test, screenshot gate.

### Queued post-v1.0 proposal — GPU kernel project (queued 2026-12-12)

Founder-queued after the Session 24 Vulkan spike (ADR 0020: three
first-cut tilings KILLed at 31.6/59.1/37.8 ms/token vs the ≤7.5 ms
GEMV line; llama.cpp Vulkan measured 136.74 tg128 tok/s on the same
RTX 3050M + GGUF). This does **not** jump P10; it queues behind the
v1.0 tag. Entry criteria: P10 hardening done + `v1.0.0` tagged +
founder re-approval at its own gate (it replaces the wgpu contract,
so it also needs an ADR superseding ADR 0002/0017(gpu-stretch) and a
founder NORTH-STAR backend-line decision).

- **Stage 0 (spike, ~1 session):** faithful llama-style `mul_mat_vec`
  port — contiguous `ulong4` weight streaming along K, integer dot
  per scale group (DP4A/int-dot units), activation in registers/shared
  without per-superblock barriers, optional `NV_coopmat2v`. Same
  ADR 0020 harness/census/correctness gates. **Kill line unchanged:**
  GEMV chain >7.5 ms/token median → stop, CPU-first stands.
- **Stage 1 (only on Stage-0 pass, multi-session):** production
  native-Vulkan `Backend` (ash) behind `engine.backend=gpu`, whole
  decode chain device-resident (attention@2k + batched GDN + norms,
  one submit/token), parity gates vs CPU/wgpu, VRAM <2 GB @8k,
  Windows Vulkan (driver) + Linux. Prefill GEMM after decode lands.
- **Explicit non-goal:** embedding/forking llama.cpp — from-scratch
  engine is the project thesis; their *tiling* may be ported (MIT),
  their binary may not be shipped as the engine.
- **Fallback if Stage 0 kills again:** accept CPU-first perf story
  (~29 tok/s CPU measured) and retire the GPU stretch target by ADR.

## Risks

| Risk | Likelihood | Impact | Mitigation / trigger |
|---|---|---|---|
| GDN numerics wrong or unstable | Medium | High | llama.cpp reference, recurrent↔chunked equivalence test, fp32 state; after 2 failed fix rounds, fall back to recurrent-only prefill and cap context |
| wgpu below perf target / API churn | Medium | High | Pin `=31.0.1`, measure at P4; fallback = CUDA via `cudarc`; if hybrid GPU is still infeasible, renegotiate scope (no silent CPU-only flagship) |
| 4 GB VRAM ceiling | Medium | Medium | Default 8k context, Q8 KV option, staged weight upload, clear OOM UX |
| Tokenizer divergence | Medium | Medium | 200+ string fuzz differential in CI, `tokenizers` crate rather than custom BPE |
| 0.8B answer quality in RAG | Medium | Medium | Rerank, quote validation, abstention, optional 2B download |
| Installer size/AV friction | Medium | Medium | Dual artifacts, sign executables, verify weights at startup |
| Scope creep | High | High | Phase gates, cut-lines, follow-ups in state instead of mid-phase work |
| Laptop thermals skew benchmarks | Low | Low | Sustained-run methodology, report min/median, document fan profile |

## Session protocol

1. Read `state/session-state.json`, `state/handoff/latest.md`,
   `docs/activeContext.md`, then the active phase in this file.
2. Restate goal + phase; run the north-star alignment check; flag drift.
3. Present the session plan (files, risks, weakest assumption, alternative,
   runnable DoD); wait for approval.
4. Execute in one work-burst; commit per task; keep context lean.
5. Run the phase gate via `scripts/gates/task-gate.sh`; then the parallel review
   panel (≥ 2 `@reviewer` + ≥ 2 `@requirements-reviewer` lanes, disjoint focus).
6. Fix blocking findings, re-run affected lanes plus one fresh confirmation.
7. Update state (append-only), handoff, `docs/activeContext.md`, `CHANGELOG`;
   commit; start a fresh session at the burst boundary.
