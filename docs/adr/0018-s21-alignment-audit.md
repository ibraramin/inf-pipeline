# ADR 0018 — Session 21 alignment audit: TTFT@2k to stretch, estimate updated

Status: accepted 2026-12-10 (Session 21). Founder approved the
recommended audit options ("Proceed with the recommended
options"); the two `docs/NORTH-STAR.md` edits below are
founder-authorized, orchestrator-applied (founder-owned file;
same form as ADR 0017).

Context: Session 21 is the periodic north-star alignment audit
(`sessions_since_alignment_audit` reached 10 at Session 20
close). The audit compared `docs/plans/0001-roadmap.md`
P6–P10 against `docs/NORTH-STAR.md`: every remaining phase maps
to a v1.0 metric/constraint row (P6 RAG metrics, P7
desktop/cold-start, P8 config-first, P9 installers, P10
hardening/tag); no phase is retired or reprioritised, and the
cut-line order stands. The Session 11 audit's schedule
follow-up (re-estimate P5–P10) was discharged at Session 20
(roadmap re-estimate: P6–P10 = 13–17 sessions).

Decisions:

1. **TTFT@2k renegotiated v1.0-gate → stretch.**
   `docs/NORTH-STAR.md` Performance/TTFT target cell now reads
   `stretch: < 1 s (not a v1.0 gate; measured 426.343 s Session 20)`.
   The miss is retained, not erased: Session 20 single-run
   measurements (`docs/BENCHMARKS.md` P6-prep section,
   `/var/tmp/opencode/p6/ttft/`) — CPU 16T TTFT 93.227 s, GPU
   (wgpu, RTX 3050 Mobile) TTFT 426.343 s vs the former <1 s
   target. Closing it needs prefill restructuring (GPU prefill
   is token-by-token recurrent today); that work is deferred
   as a post-v1.0 stretch candidate together with the ADR
   0017 deferred native-Vulkan item, not scheduled in P6–P10.
2. **Time estimate updated.** The Constraints/Time line (was
   "1–2 months (≈18, S0–S17)") now reads ≈35 sessions at the
   Session 20 planning midpoint (S0–S35+; P6–P10 re-estimated
   13–17 sessions). No date is promised.
3. **Carried items unchanged (founder may reword anytime):**
   mean-cosine ≥0.999 row vs the ADR 0009 BF16-strict/Q4≥0.99
   protocol; stale "Phase 0" stage wording; "no CUDA-only
   backend" clarification only if the deferred (d) item is
   revisited. The S21 audit flags them; it does not edit them.
4. **Counter reset.** `sessions_since_alignment_audit` reset
   to 0; `last_alignment_audit` = 2026-12-10. Next audit due
   after 10 further sessions.

Consequences: P6a proceeds under Option A (roadmap P6 plan
paragraph) with the TTFT item explicitly out of P6 scope. The
≥100 tok/s stretch (ADR 0017) and this TTFT stretch share the
same deferred prefill/device-resident workstream.
