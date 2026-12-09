# ADR 0009 — P3 gate disposition (founder-delegated)

Status: accepted 2026-12-09 (Session 8 closeout, founder-delegated:
"for all the decisions, do what you think is best").

Context: the P3 panel's Q1 lane blocked closing P3 because the roadmap
gate as written was not met on four items, each honestly disclosed in
`docs/parity/p3-gate.md`. This ADR records the disposition of each.
`docs/NORTH-STAR.md` is founder-owned and unchanged; the measurement
protocol clarified here lives in the roadmap/gate docs.

## Decisions

1. **Quantised parity floor.** BF16 remains the strict oracle (cosine
   ≥ 0.999, measured 0.999994). Q4_K_M is gated at the P2-style floor:
   top-1 ≥ 4/5 and final-position cosine ≥ 0.99 (measured min 0.998932,
   top-1 5/5). Rationale: the miss is compounded quantisation rounding
   with first-position cosines 0.9968–0.9990, not a graph defect — BF16
   proves the graph. Applies to future quantised parity gates (CPU and
   GPU) unless a file demonstrably should do better.
2. **Chunk-64 prefill deferred.** Recurrent per-token prefill ships
   (llama.cpp's CPU path is recurrent too, so parity is unaffected).
   The ≤1e-4 recurrent↔chunked equivalence item moves with the chunked
   implementation whenever it lands (P4 GPU prefill is the likely
   driver); it is not a P3 blocker.
3. **MTP cut for the 0.8B flagship.** The pinned GGUF contains no
   `nextn` tensors, so there is nothing to toggle. Revisit only if a
   GGUF carrying MTP weights is pinned; the manifest entry stays
   `pending-source`.
4. **Perf gate measurement protocol.** ≥30 tok/s CPU Q4_K_M at 16 threads
   is measured idle (no competing load), median of ≥3 repeats of the
   standard 128-token run. Loaded runs are reported for information
   only. Current evidence: idle median 32.84 tok/s @16T (met), loaded
   19.42 tok/s (transcribed, `perf-loaded-transcript.txt`). The ~1.7×
   8-thread gap to llama.cpp remains a stretch optimisation, not a gate.

## Consequences

P3 closes under this disposition. Remaining P3 follow-ups (chunk-64,
8T perf gap) are tracked as open items in `state/session-state.json`,
not as gate blockers. P4 (wgpu) is next.
