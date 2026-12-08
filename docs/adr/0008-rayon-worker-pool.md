# ADR 0008 — `rayon` for the CPU worker pool

- **Status:** accepted (2026-12-09)
- **Deciders:** orchestrator
- **Supersedes:** nothing (amends the support-crate list in ADR 0002; ADR 0002's
  purity boundary explicitly allows infrastructure crates where re-implementing
  them adds risk without portfolio value)

## Context

P2 moved the Qwen3 dense runtime from scalar f32 dots to fused AVX2 kernels.
Decode issues ~200 matvec calls per token (28 layers × 7 projections plus the
lm_head), each row-parallel. The P1 implementation created a `std::thread`
scope per matvec; after the kernels got faster, thread spawn and join dominated
the step and made 16 threads *slower* than one (13.62 tok/s vs 23.94 tok/s in the same
64-token series; a 200-token run at 16 threads measured 12.09 tok/s). A persistent worker pool is required to reach the north-star CPU
throughput target, and the roadmap's P2 brief explicitly includes a thread pool
over rows and batches.

A hand-rolled pool with borrowed `&mut` output chunks needs either a
lifetime-erasing dispatch design or a per-call-owned result buffer and copy
back. Both add unsafe or copy overhead for no portfolio value.

## Decision

Use **`rayon` 1.12** as the engine's row-parallel executor.

- The pool is process-wide, built once via `OnceLock`, with
  `num_threads = ops::thread_count()` (honours `INF_THREADS`, capped at 64;
  the default is `min(cores, 16)`) and named workers.
- `ops::matvec`, `matvec_quantized`, `matvec_dequant_f32` and
  `matvec_dequant_weights` split output rows with `par_chunks_mut` inside
  `pool().install(...)`.
- `rayon` was already in the dependency graph through `tokenizers 0.23`
  (transitively via `rayon-cond`), so this adds **no new transitive code**; the
  license is MIT/Apache-2.0 and is recorded in `THIRD-PARTY.md`.

## Alternatives

1. **Hand-rolled scoped pool over `mpsc`** — safe in principle, but the job
   lifetime cannot be expressed for borrowed output chunks without either
   `unsafe` lifetime erasure (outside `simd`) or returning owned buffers and
   copying 4 KB–600 KB per matvec.
2. **Keep `std::thread::scope` per matvec** — measured slower than
   single-threaded decode at 8 and 16 threads; rejected on evidence.
3. **Thread only every N-th matvec** — leaves most calls unparallelized and
   still pays spawn cost per call; rejected.

## Consequences

- Positive: ~4.5× decode throughput on the dev laptop, one dependency that was
  already present, no *new* unsafe outside `simd` (the pre-existing read-only
  mmap allow in `gguf` remains).
- Negative: the engine's parallelism policy now depends on rayon's scheduler;
  per-call `install` is a synchronization point (~tens of microseconds), which
  matters for the smallest matvecs.
- Follow-up (S7): tune the default worker count for SMT/memory-bound decode
  (8 threads is consistently faster than 16 on the 6800HS, especially under
  load), and consider batching q/k/v and gate/up projections behind one
  dispatch.

## Evidence

- `scripts/bench.sh` (2026-12-09): kernel gate 4.01×–12.28× vs dequant-f32 at
  16 threads; 200-token generation 26.30 tok/s vs 5.80 tok/s in P1; 128-token
  series medians 29.90 / 32.41 / 22.60 tok/s for 4 / 8 / 16 threads on a loaded
  session.
- Pre-pool experiment (manual measurement during S6, not persisted):
  `INF_THREADS=1` 23.94 tok/s, `INF_THREADS=16` 13.62 tok/s with
  spawn-per-matvec (64-token series). After the pool, the persisted series
  medians are 29.90 / 32.41 / 22.60 tok/s for 4 / 8 / 16 threads on a loaded
  session.
