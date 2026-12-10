# Active context

Updated: 2026-12-10 (Session 21, alignment audit recorded — ADR 0018; P6a starting)

## Current task

**Session 20 prep committed (`dd5617b`, panel closed). Session 21
alignment audit recorded (ADR 0018: TTFT@2k → stretch, estimate
≈35 sessions, counter reset 0). P6a (Option A) starting:
ingest MD/TXT/HTML → contextual chunking → SQLite store →
hybrid retrieval.**

## Recent decisions

- Embedding fetched + SHA-verified (`scripts/fetch-models.sh
  --only qwen3-embedding-0.6b`); real-model sanity: paraphrase
  0.889857 vs unrelated 0.213960, dims 1024, L2 1.0 (chat
  baseline unchanged 0.8902/0.7973).
- Reranker pinned: no official Qwen GGUF exists (HF masked
  401) → community `mradermacher/Qwen3-Reranker-0.6B-GGUF`
  Q8_0 (sha `c525a744…`) in manifest bundle set; in-engine
  `/v1/rerank` relevant 0.98746 vs irrelevant ~1e-05.
- TTFT@2k measured (single runs, exact 2048-token prompt;
  `inf run` now prints prefill/ttft): CPU16T 93.227 s, GPU
  wgpu 426.343 s vs north-star GPU <1 s — NOT met, no longer
  unmeasured. Task gate OK 3/3, 169 tests; modes-check PASS.
- Schedule P6–P10 re-estimated: 13–17 sessions (was 8 nominal;
  ~18-session total exhausted Session 18). NORTH-STAR:67
  stale — founder audit item, not agent-edited.
- Alignment: counter was 9 at S20 start (<10, audit not due
  this session); now 10 → full audit due Session 21 start.

## In progress

- Option A approved by founder at the Session 20 gate
  ("Proceed with option A"): P6a ingest+store+retrieval /
  P6b citations+golden set+`inf eval`, roadmap gate
  unchanged. Panel-close + commit of prep diff, then the
  Session 21 alignment audit, then P6a.

## Next

1. Session 21 start: north-star alignment audit (counter 10)
   before executing; flag stale :67 estimate + TTFT miss.
2. Panel-close reruns, then Session 20 commit, then P6a
   (Option A approved).

## Blockers

- No blocker: founder approved Option A; P6a starts after
  panel-close/commit + Session 21 alignment audit.
- Carried limits unchanged: cancellation decode-phase only;
  mid-stream SSE errors log-only; config-file loading
  unwired (P8); TTFT@2k gate not met (needs prefill
  restructuring, out of P6 scope unless reprioritised);
  reranker is a community quant (re-pin if official GGUF
  appears).
- Evidence: `/var/tmp/opencode/p6/` (fetch, embed-real,
  rerank-real, ttft/, modes-qwen3/, task-gate.txt,
  workspace-tests.txt).
