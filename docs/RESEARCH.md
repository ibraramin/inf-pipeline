# Research digest — Phase 0 (2026-12-08)

Owner: orchestrator · Feeds: `docs/adr/*`, `docs/plans/0001-roadmap.md`
Rule: every claim here is tied to a source; numbers that were not measured are
labelled as estimates.

## 0. Method

Four research lanes ran in parallel: ancestor-code recon, model/engine internals
(HF + `transformers` + llama.cpp sources), GPU/packaging (wgpu + Tauri docs), and
RAG practice (papers, model cards, library docs). The public `websearch` tool
returned no results in this environment; findings come from direct fetches of
primary sources (Hugging Face APIs and raw files, GitHub raw sources, docs.rs,
tauri.app) and `gh_grep`. Every code claim about `tiny-infer` was re-read in the
cloned repository at commit `23b31ea`.

## 1. Ancestor audit (tiny-infer v0.1.0)

Read-only audit of `23b31ea` (67 tests passing). Full report:
`https://github.com/ibraramin/tiny-infer/pull/2`; archived locally at
`docs/audit/tiny-infer-2026-12-08.md`. The table below summarizes; the archive
carries the exact `file:line` evidence. Headline findings that shape this project:

| ID | Finding | Consequence here |
|---|---|---|
| F1 | GGML dtype table mismatches the current enum: id 6 (Q5_0) read as Q8_0; real Q8_0 (id 8) unsupported; IQ ids misread | rewrite the dtype layer against `ggml.h`; real-file fixtures |
| F2 | Unsupported dtypes get `&bytes[start..]` (no size/overlap validation) | parse-time rejection + offset validation |
| F3 | No special tokens / chat template | `tokenizers` crate + native ChatML templates |
| F4 | Numeric metadata arrays discarded (`token_type` unreadable) | typed metadata arrays |
| F5 | No pre-tokenizer regex; 5-prompt differential too narrow | 200+ string fuzz gate |
| F6 | Tokenizer serializes vocab to a temp file on every load | in-memory tokenizer |
| F7 | AVX2 matmul slower than scalar (300 µs vs 253 µs) | new microkernels + bench gate |
| F8 | All weights dequantized to f32 at load | packed tensors + fused `vec_dot` |
| F9–F12 | Duplicate RoPE, panicking KV cache, GET-only API, README drift | hygiene and API design |

What is reusable: the bounds-checked GGUF parser structure, the sampling module,
the dependency-free SSE framing, and — most importantly — the parity-harness
design with provenance pins and falsification tests (a model for this project).

## 2. Model landscape (December 2026)

- The Qwen small-model line is **Qwen3.5** (February 2026): 0.8B, 2B, 4B, 9B,
  27B, plus MoE (35B-A3B, 122B-A10B, 397B-A17B). The August 2026 flagship is
  **Qwen3.8-27B**; an experimental `Qwen3.8-Flash-Next` exists. There is no
  smaller Qwen3.8; **Qwen3.5-0.8B is the current small model**.
- Qwen3.5 models are natively multimodal (`image-text-to-text`), Apache-2.0.
  The text path is what this project ships; the vision tower is out of scope.
- GGUF availability is mature: `unsloth`, `bartowski`, `ggml-org`,
  `lmstudio-community` publish Qwen3.5-0.8B GGUFs. `ggml-org` ships BF16,
  Q4_0 and Q8_0; the 532,517,120-byte Q4_K_M from `unsloth` is the bundle file
  (SHA-256 pinned in `models/manifest.json`).
- Qwen3 (2025) remains the retrieval family: `Qwen3-Embedding-0.6B` (official
  Q8_0 GGUF, 639 MB) and `Qwen3-Reranker-0.6B` (Apache-2.0; official GGUF not
  found as of this date — community GGUFs exist, source pinned in Phase 6).
- Metric caution: no primary-source tokens/s figure for Qwen3.5-0.8B was found;
  all throughput numbers in planning are estimates derived from sibling models.

## 3. Qwen3.5-0.8B internals

Source of truth: `Qwen/Qwen3.5-0.8B/config.json`, `transformers`
`models/qwen3_5/modeling_qwen3_5.py`, llama.cpp `src/models/qwen35.cpp`.

**Config.** 24 layers, hidden 1024, FFN 3584, vocab 248,320, tied embeddings,
max positions 262,144, 1 MTP layer. Layer pattern 3:1 — 18 `linear_attention`
(Gated DeltaNet) layers, 6 `full_attention` layers (indices 3, 7, 11, 15, 19, 23).

**Gated DeltaNet.** `in_proj_qkv: 1024→6144` (q|k|v), `in_proj_z: 1024→2048`
(output gate), `in_proj_b/a: 1024→16`; depthwise causal conv (kernel 4, SiLU)
on q|k|v; 16 key heads and 16 value heads, head dim 128; `β = σ(b)`,
`g = −exp(A_log)·softplus(a + dt_bias)` in **fp32**; L2-normalized q/k (eps
1e-6), q scaled by `1/√128`; fp32 state `[16,128,128]`;
`S ← S·exp(g)`, `kv = S·k`, `δ = (v − kv)·β`, `S ← S + k δᵀ`, `o = S·q`;
output is gated RMSNorm (plain weight) then `out_proj`. Prefill uses the chunk-64
algorithm (cumulative decay, triangular solve); decode uses the recurrent step;
they must agree to ~1e-5.

**Full attention.** 8 q-heads / 2 KV-heads, head_dim 256; `q_proj` outputs
interleaved `[q | gate]` per head (stride 512); zero-centered QK-norm
(`norm(x)·(1+w)`, `w` init 0) **before** RoPE; partial RoPE on the first 64 dims
(factor 0.25, theta 1e7); sigmoid output gate after attention; no sliding window;
scaling `1/√256 = 0.0625`. For text-only inputs the 3-grid MRoPE degenerates to
plain RoPE, so the 3-section machinery is unnecessary.

**Norm trap.** All non-GDN norms are zero-centered (`x̂·(1+w)`, weights stored
zero-initialized); only `linear_attn.norm` (RMSNormGated) uses the weight
directly. Mixing them up produces plausible-but-degraded output, not garbage.

**MTP.** One extra block at layer index 24: `concat(enorm(embed(t)), hnorm(h))`
→ `eh_proj` → one dense gated-attention block + MLP → shared norm → tied LM head;
post-norm hidden state is used. Speculative decoding runs the MTP context against
the target KV; rejected drafts replay GDN state. llama.cpp exposes it as
`--spec-type draft-mtp`; only one MTP block is supported.

**Quantization constraints.** Even in Q4_K_M, `ssm_conv1d`, `ssm_a` and `ssm_dt`
remain F32. The loader needs per-tensor dtypes.

## 4. Tokenizer

`Qwen/Qwen3.5-0.8B/tokenizer.json` (12,807,982 bytes; SHA-256
`5f9e4d49…cb42` pinned): byte-level BPE, GPT-2 byte alphabet, NFC normalizer,
`Sequence[Split(regex), ByteLevel]` pre-tokenizer with the Qwen regex
(`(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|…|\s+(?!\S)|\s+`),
248,320 entries, no BOS/UNK, EOS `<|endoftext|>` (248044), chat stop
`<|im_end|>` (248046), added specials/tool/thinking tokens in 248044–248076.
Thinking is **off by default** for 0.8B.

`byte-bpe 0.1.1` cannot load this: it only reads its own training format, has no
pre-tokenizer regex, no added/special tokens, and its `0..=255` ids are raw bytes
rather than the GPT-2 unicode remap. Decision: `tokenizers` crate over the pinned
`tokenizer.json`, with our own chat-template layer.

## 5. llama.cpp support

- `qwen35` architecture in `conversion/qwen.py`; GGUF tensor names such as
  `blk.N.linear_attn.conv1d`; delta-net op landed in 2026; MTP matured through
  2026 (replay instead of rollback, `d2t` draft-vocab trim in December 2026).
- Practical oracle: a build **≥ December 2026**, CPU and Vulkan/CUDA parity runs.
- Ollama compatibility is reportedly broken (separate mmproj), which is not our
  target.

## 6. GPU: wgpu state and feasibility

- **wgpu 31.0.1** (2026-12-05), naga 31; pin `=31.0.1` — the API is not
  semver-stable and 31 removed/changed several APIs.
- Features: `SHADER_F16` on Vulkan/DX12/Metal (no f16 immediates); `SUBGROUP`
  on Vulkan/DX12/Metal; cooperative matrix is 8×8×8 f32 only and effectively
  unusable for Q4 tiles; timestamp queries available.
- Limits that matter: default `max_storage_buffer_binding_size` 128 MiB and
  `max_buffer_size` 256 MiB — a 0.5 GB weight file needs adapter limits and/or
  suballocation; 8 storage buffers per stage; 16 KiB workgroup storage.
- Performance anchors: wgpu-llm (RTX 3090, TinyLlama-1.1B f16) ≈ 66 tok/s;
  llama.cpp CUDA on an RTX 3050 Laptop (Qwen2.5-1.5B Q4_K_M) ≈ 114 tok/s.
  Derived planning estimates for Qwen3.5-0.8B Q4: **CUDA ≈ 180–220 tok/s,
  wgpu ≈ 60–110, CPU AVX2 ≈ 40–80, Radeon 680M ≈ 15–35** — measure, do not
  claim.
- GDN on GPU: llama.cpp's Vulkan backend already implements Gated DeltaNet
  (`gated_delta_net.comp`, subgroup reductions, replay buffer), including
  chunked prefill and persistent state. No shipped wgpu GDN was found:
  feasible, unproven. Keep state fp32, compute gates in log space, keep chunk
  boundaries replay-identical for CPU/GPU parity.
- Fallback contract if the Phase 4 gate fails: CUDA via `cudarc` for NVIDIA, or
  GPU for dense Qwen3 only with documented CPU-only hybrid support.

## 7. Packaging (Tauri 2, 2026)

- NSIS is the default Windows bundler and installs **per-user without admin**
  (`installMode: currentUser`); MSI/WiX builds only on Windows and adds nothing
  here. Signing hooks exist for Azure Artifact Signing / OV certificates; EV
  tokens are hostile to CI. Unsigned apps are blocked by Smart App Control.
- Linux: build on **Ubuntu 22.04** (glibc floor) with `libwebkit2gtk-4.1`;
  AppImage grows by ~70 MB because it bundles webkit; `.deb` declares webkit as
  a dependency. Prefer deb + AppImage fallback.
- **Updater:** Tauri ships the whole installer per release; a 1.3 GB bundle means
  1.3 GB per patch. Decision: offline installer for demos **plus** a small web
  installer as the updater target; weights verified at startup, updated
  independently of the app.
- CI matrix `windows-latest` + `ubuntu-22.04`; updater artifacts signed with a
  minisign key; GitHub Release asset limit 2 GB per file.

## 8. RAG (2026 practice)

- Spend retrieval compute before generation compute: hybrid dense + BM25 with
  RRF (`k=60`, Cormack et al., SIGIR 2009:
  <https://dl.acm.org/doi/10.1145/1571941.1572114>), rerank, contextual chunk
  prefixes, 2–3 query paraphrases. HyDE
  is mixed-to-negative in evidence and is not a default. Agentic retrieval is
  capped at one retry.
- Contextual retrieval evidence: failed top-20 retrievals 5.7% → 3.7%
  (contextual embeddings), → 2.9% with contextual BM25, → 1.9% with reranking
  (Anthropic, <https://www.anthropic.com/engineering/contextual-retrieval>).
- Embeddings: `Qwen3-Embedding-0.6B`, 1024 dims with MRL (32–1024, re-normalize
  after truncation), 32k context, last-token pooling, cosine; query prefix
  `Instruct: {task}\nQuery:{q}`, documents get no prefix.
- Reranker: `Qwen3-Reranker-0.6B` scores `P(yes)` from the final-position
  no/yes logits; ~1 s/doc on CPU → CPU default is fusion/MMR, GPU uses the
  0.6B reranker; a MiniLM-class cross-encoder is a candidate CPU default.
- Evaluation: judge-free recall@k/MRR first (gold chunk ids), then
  faithfulness/context precision/recall/citation validity with a 4B local judge.
  Golden set 30–60 questions over 20–50 docs, ~20% unanswerable.
- Storage: one SQLite file with FTS5 + `sqlite-vec` exact search is right below
  ~100k chunks; `usearch` only if scale demands ANN. `hnsw_rs` lacks deletes;
  LanceDB is heavy.
- Extraction: `pdf-extract`/`lopdf` (MIT) first, `docx-rs`, `html2text`; avoid
  MuPDF (AGPL) and treat pdfium's binary blob as optional.

## 9. Decisions this drove

| Decision | ADR |
|---|---|
| New monorepo, reuse tiny-infer under MIT | 0001 |
| Rust + CPU SIMD + single wgpu backend (no CUDA v1) | 0002 |
| Qwen3.5-0.8B flagship + Qwen3 retrieval family; tokenizer.json | 0003 |
| Hybrid retrieval + rerank + citations + local eval; no HyDE default | 0004 |
| Tauri 2, engine in-process, rusqlite-owned storage | 0005 |
| Offline bundle + small updater installer; deb + AppImage | 0006 |
| Config-first customization with schema and recipes | 0007 |

## 10. Open questions (tracked in state)

1. Pin the exact SHA-256 for Qwen3.5-2B Q4_K_M and the MTP/reranker GGUFs.
2. Measure wgpu vs CPU on the 3050M before committing to shader depth (P4 gate).
3. Decide the CPU reranker (fusion-only vs MiniLM in-engine) from measured
   latency and quality in P6.
4. Measure contextual-prefix ingest cost on the demo corpus (P6).
5. Confirm MTP acceptance rate and whether the default toggle stays off.

## References

- HF API/configs: `Qwen/Qwen3.5-0.8B`, `unsloth/Qwen3.5-0.8B-GGUF`,
  `Qwen/Qwen3-Embedding-0.6B-GGUF`, `Qwen/Qwen3-0.6B-GGUF`
- `transformers` `modeling_qwen3_5.py`; llama.cpp `src/models/qwen35.cpp`,
  `vulkan-shaders/gated_delta_net.comp`, `conversion/qwen.py`
- wgpu 31.0.1 docs.rs (features, limits) and release notes; wgpu-llm benchmarks
- Tauri 2 distribution docs (Windows installer, AppImage, signing, updater)
- Anthropic, *Contextual Retrieval* (<https://www.anthropic.com/engineering/contextual-retrieval>);
  Cormack et al., RRF, SIGIR 2009 (<https://dl.acm.org/doi/10.1145/1571941.1572114>);
  Qwen3-Embedding/Reranker model cards; RAGAS metric docs
- tiny-infer audit: `https://github.com/ibraramin/tiny-infer/pull/2`
