# P3 gate — Qwen3.5 hybrid (Session 8)

Oracle: llama.cpp `5c28615b8266246ce5859320fad5ca622682e4aa` (CPU).
Assets (SHA-256 verified by `scripts/fetch-models.sh`):
`Qwen3.5-0.8B-Q4_K_M.gguf` (`bd258782…`), `Qwen3.5-0.8B-BF16.gguf`
(`cedf89af…`), tokenizer (`5f9e4d49…`, stored as
`models/Qwen3.5-0.8B-tokenizer.json`).

## Parity vs llama.cpp `qwen35`

| File | Gate run | Tokenizer differential | Final-position cosine (min) | Top-1 | Chat case (23 tok) |
|---|---|---|---|---|---|
| BF16 | `COSINE_FLOOR=0.999` | 200/200 exact | **0.999994** | 5/5 | 23 tok: final 0.999990, min-pos 0.999958 |
| Q4_K_M | `COSINE_FLOOR=0.99` | 200/200 exact | **0.998932** | 5/5 | 23 tok: final 0.998750, min-pos 0.994078 |

Artifacts: `/var/tmp/opencode/parity/qwen3.5-0.8b-bf16-fixed2/`,
`/var/tmp/opencode/parity/qwen3.5-0.8b-q4_k_m-fixed2/` (chat case rendered
with `--model`, so the qwen35 template is exercised: 23 tokens).

Reading: BF16 is effectively exact (the graph numerics — delta rule, conv,
partial RoPE, gated norms — are right). Q4_K_M final cosines
(0.998932–0.999714) sit just below the roadmap's strict 0.999 floor while
top-1 is 5/5; first-position cosines are 0.9968–0.9990, so this is the same
compounded quantisation rounding documented for P2's Q4_K_M (gate floor
0.99), not a graph defect. A 50-token prompt checks at 0.995370 final /
top-1 match (`/var/tmp/opencode/p3/evidence/50-token-compare.txt`).

## Generation

- Non-thinking mode-check (`SKIP_EMBED=1`, 200 tokens, seed 42): coherent
  prose — 173 words, unique ratio 0.64, top 5-gram 0.59%
  (`/var/tmp/opencode/modes/qwen3.5-0.8b-q4_k_m-fixed2/`). Note the older
  run predated a per-head scratch fix and produced token soup that still
  passed the diversity checks; the transcript was read, not just measured.
- Thinking mode: coherent structured reasoning that does not close the
  reasoning block within the token cap on either prompt tried — the
  computer prompt at a 1024 cap and a short 2+2 prompt at a 256 cap
  (full persisted runs: `/var/tmp/opencode/p3/evidence/thinking/` and
  `/var/tmp/opencode/p3/evidence/thinking-short/`; both end at
  `stop max_tokens`). An earlier "stop_token at 195" observation came
  from the pre-fix buggy build and is discarded. Qwen3.5's template
  opens the reasoning block in the prompt; Qwen3's does not —
  `ChatTemplate::thinking_opens_block` encodes the difference.

## Performance (Q4_K_M, 128 tokens, seed 42, story prompt)

Persisted logs: `/var/tmp/opencode/p3/evidence/perf-series.txt` (ours,
idle) and `/var/tmp/opencode/p3/evidence/llama-bench.txt` (oracle, tg64,
idle). The loaded series was not logged at the time; it is transcribed
with provenance in `/var/tmp/opencode/p3/evidence/perf-loaded-transcript.txt`.

| Threads | This engine (loaded, transcribed) | This engine (idle repeats, median of 3) | llama.cpp `llama-bench` (idle logged; loaded transcribed) |
|---:|---:|---:|---:|
| 1 | 14.83 tok/s | 18.30 tok/s (single) | — |
| 4 | 25.82 tok/s | 35.00 tok/s (single) | 57.14 ± 1.74 |
| 8 | 29.07 tok/s | 36.50 tok/s | 60.58 ± 1.73 |
| 12 | 21.45 tok/s | 34.42 tok/s (single) | 58.89 ± 1.92 |
| 16 | 19.42 tok/s | **32.84 tok/s** | 36.50 ± 11.04 |

The ≥30 tok/s-at-16-threads gate is **load-sensitive**: missed under the
loaded-laptop conditions of the first (transcribed) series (19.42 tok/s,
when a background `perfpal` process was consuming multiple cores), met on
the idle repeats (32.78–33.15 tok/s across three runs). Report both; do
not quote either without its conditions. llama.cpp shows the same load
sensitivity at 16T (10.95 loaded, transcribed, vs 36.50 ± 11.04 idle
logged) but remains
~1.7× faster at 8T, so projection dispatch / delta-rule vectorisation
is still the open perf item if the gap matters.

Optimisations already in this session: delta-rule heads run in parallel on
the persistent pool (serial decode was 21.9 tok/s at 8T before, 29.07 after
the per-head scratch fix — the earlier higher numbers were from a build
that silently skipped 15 of 16 heads and are discarded).

## Gate disposition (ADR 0009)

Founder-delegated dispositions recorded in `docs/adr/0009-p3-gate-disposition.md`:
Q4_K_M gated at cosine ≥ 0.99 (BF16 strict ≥ 0.999 stands); chunk-64
deferred with its equivalence item; MTP cut for the 0.8B; perf gate
measured idle as median of ≥3 repeats (met: 32.84 tok/s @16T). Under
this disposition P3 is closed; the Q1 lane's block is discharged by
ADR 0009 rather than by meeting the original wording.

## Deferred / not in this gate

- **Chunk-64 GDN prefill**: not implemented. Prefill is recurrent per token
  (llama.cpp's CPU path is also recurrent). The roadmap's ≤1e-4
  recurrent-vs-chunked item therefore remains open, recorded here rather
  than claimed.
- **MTP**: impossible on the pinned asset — the 0.8B GGUF has no `nextn`
  tensors (24 trunk layers). The manifest keeps the MTP source
  `pending-source`; no toggle is shipped.
- **Embedding/rerank modes** remain Qwen3-only; `modes-check.sh` gained
  `SKIP_EMBED=1` for the hybrid gate run.
