# P3 gate — Qwen3.5 hybrid (Session 8)

Oracle: llama.cpp `5c28615b8266246ce5859320fad5ca622682e4aa` (CPU).
Assets (SHA-256 verified by `scripts/fetch-models.sh`):
`Qwen3.5-0.8B-Q4_K_M.gguf` (`bd258782…`), `Qwen3.5-0.8B-BF16.gguf`
(`cedf89af…`), tokenizer (`5f9e4d49…`, stored as
`models/Qwen3.5-0.8B-tokenizer.json`).

## Parity vs llama.cpp `qwen35`

| File | Gate run | Tokenizer differential | Final-position cosine (min) | Top-1 | Chat case (44 tok) |
|---|---|---|---|---|---|
| BF16 | `COSINE_FLOOR=0.999` | 200/200 exact | **0.999994** | 5/5 | min-pos 0.999593, final 0.999991 |
| Q4_K_M | `COSINE_FLOOR=0.99` | 200/200 exact | **0.998932** | 5/5 | min-pos 0.985289, final 0.998705 |

Artifacts: `/var/tmp/opencode/parity/qwen3.5-0.8b-bf16-fixed/`,
`/var/tmp/opencode/parity/qwen3.5-0.8b-q4_k_m-fixed/`.

Reading: BF16 is effectively exact (the graph numerics — delta rule, conv,
partial RoPE, gated norms — are right). Q4_K_M final cosines
(0.998932–0.999714) sit just below the roadmap's strict 0.999 floor while
top-1 is 5/5; first-position cosines are 0.9968–0.9990, so this is the same
compounded quantisation rounding documented for P2's Q4_K_M (gate floor
0.99), not a graph defect. A 50-token prompt checks at 0.995370 final /
top-1 match (`/var/tmp/opencode/p3/debug2/`).

## Generation

- Non-thinking mode-check (`SKIP_EMBED=1`, 200 tokens, seed 42): coherent
  prose — 173 words, unique ratio 0.64, top 5-gram 0.59%
  (`/var/tmp/opencode/modes/qwen3.5-0.8b-q4_k_m-fixed2/`). Note the older
  run predated a per-head scratch fix and produced token soup that still
  passed the diversity checks; the transcript was read, not just measured.
- Thinking mode (same prompt, `--thinking`): coherent reasoning block,
  stops on the stop token at 195 tokens in one run. Qwen3.5's template
  opens the reasoning block in the prompt; Qwen3's does not —
  `ChatTemplate::thinking_opens_block` encodes the difference.

## Performance (Q4_K_M, 128 tokens, seed 42, story prompt)

| Threads | This engine | llama.cpp `llama-bench` (same file) |
|---:|---:|---:|
| 1 | 14.83 tok/s | — |
| 4 | 25.82 tok/s | 51.31 ± 1.65 (tg64) |
| 8 | 29.07 tok/s | 47.06 ± 4.76 (tg64) |
| 12 | 21.45 tok/s | 33.50 ± 5.87 (tg64) |
| 16 | **19.42 tok/s** | 10.95 ± 6.80 (tg64) |

**The ≥30 tok/s-at-16-threads gate is NOT met.** 16 SMT threads are the
worst profile for hybrid decode on this laptop for both implementations;
our engine beats llama.cpp at 16T but trails it ~1.6× at 8T. Closing that
gap (matmul projection dispatch / delta-rule vectorisation) is the open
perf item; it needs a founder decision if the 16-thread wording should
change, since the north star is founder-owned.

Optimisations already in this session: delta-rule heads run in parallel on
the persistent pool (serial decode was 21.9 tok/s at 8T before, 29.07 after
the per-head scratch fix — the earlier higher numbers were from a build
that silently skipped 15 of 16 heads and are discarded).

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
