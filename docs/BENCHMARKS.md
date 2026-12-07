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
BF16 (parity oracle), Qwen3-0.6B Q8_0 (bring-up), Qwen3-Embedding-0.6B Q8_0. No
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
| Cosine similarity | per-prompt mean over logits | ≥ 0.999 (BF16 oracle and quantized) |
| KL divergence | reference ‖ candidate, f32 | reported; no hard gate |
| Top-1 agreement | argmax equality | ≥ 4/5 prompts |
| Top-5 overlap | set overlap | ≥ 4/5 prompts |
| Tokenizer exactness | id-sequence equality on the fuzz corpus | 100% (200+ strings) |
| TTFT | request → first token | < 1 s GPU @ 2k |
| Prefill throughput | prompt tokens / prefill seconds | reported |
| Decode throughput | tokens / decode seconds, sustained 128 tokens | ≥ 100 tok/s GPU, ≥ 30 tok/s CPU |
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

## Current status (Phase 0)

No measurements yet. Baselines land in Phase 1 (parity, CPU) and Phase 2
(kernels). GPU numbers land in Phase 4. RAG numbers land in Phase 6. Empty
tables are intentional: nothing is claimed before it is measured.
