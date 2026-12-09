#!/usr/bin/env bash
# P1 parity gate: Qwen3-0.6B Q8_0 logits vs llama.cpp, plus the tokenizer
# differential over the generated 200-string corpus.
#
# Usage: scripts/parity.sh [--skip-oracle-build] [--allow-oracle-drift]
# Env:   MODEL TOKENIZER LLAMA_CPP OUT THREADS COSINE_FLOOR TOP1_MIN BACKEND
# P4b-a note: with BACKEND=wgpu, qwen35 attention decode + GDN recurrent
# steps run on GPU (no matvec fallbacks expected on that path); qwen3
# prefill (matvec_multi) and unsupported-dtype projections (e.g. Q4_0) may
# still run on CPU — those fallbacks are counted and printed to stderr by
# the engine/dumper. Chunked prefill, GEMM prefill, per-layer dumps and
# perf/VRAM gates remain deferred. Still host with a backend attached:
# per-head QK norms, embedding-row dequant, GDN conv/gates/L2/gated-norm,
# qwen3 prefill norms/RoPE/attention, and host sampling.
#
# Artifacts are written under /var/tmp/opencode/parity/<run>/ by default.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODEL="${MODEL:-models/Qwen3-0.6B-Q8_0.gguf}"
TOKENIZER="${TOKENIZER:-models/Qwen3-0.6B-tokenizer.json}"
LLAMA_CPP="${LLAMA_CPP:-/var/tmp/opencode/llama.cpp}"
# Default output directory follows the model, so Q8_0 and Q4_K_M runs cannot
# overwrite each other's report.
DEFAULT_RUN="$(basename "${MODEL%.gguf}" | tr '[:upper:]' '[:lower:]')"
OUT="${OUT:-/var/tmp/opencode/parity/$DEFAULT_RUN}"
THREADS="${THREADS:-16}"
COSINE_FLOOR="${COSINE_FLOOR:-0.999}"
TOP1_MIN="${TOP1_MIN:-4}"
BACKEND="${BACKEND:-cpu}"
case "$BACKEND" in
  cpu|wgpu) ;;
  *) echo "parity: BACKEND must be cpu or wgpu, got '$BACKEND'" >&2; exit 2 ;;
esac
EXPECTED_ORACLE_COMMIT="5c28615b8266246ce5859320fad5ca622682e4aa"
SKIP_BUILD=0
ALLOW_DRIFT=0

for arg in "$@"; do
  case "$arg" in
    --skip-oracle-build) SKIP_BUILD=1 ;;
    --allow-oracle-drift) ALLOW_DRIFT=1 ;;
    *)
      echo "parity: unknown argument $arg" >&2
      exit 2
      ;;
  esac
done

fail() {
  echo "parity: $*" >&2
  exit 1
}

[ -f "$MODEL" ] || fail "model not found: $MODEL"
[ -f "$TOKENIZER" ] || fail "tokenizer not found: $TOKENIZER"
[ -d "$LLAMA_CPP" ] || fail "llama.cpp checkout not found: $LLAMA_CPP"

COMMIT="$(git -C "$LLAMA_CPP" rev-parse HEAD 2>/dev/null || true)"
if [ "$COMMIT" != "$EXPECTED_ORACLE_COMMIT" ]; then
  if [ "$ALLOW_DRIFT" -eq 1 ]; then
    echo "parity: WARNING oracle commit '${COMMIT:-unknown}' does not match pinned $EXPECTED_ORACLE_COMMIT (allowed by --allow-oracle-drift)" >&2
  else
    fail "oracle commit '${COMMIT:-unknown}' does not match pinned $EXPECTED_ORACLE_COMMIT (pass --allow-oracle-drift to override)"
  fi
fi

mkdir -p "$OUT" tools/oracle/build
ORACLE_BIN="tools/oracle/build/logits"
export INF_THREADS="$THREADS"

if [ "$SKIP_BUILD" -eq 0 ]; then
  echo "parity: building oracle against $LLAMA_CPP"
  g++ -std=c++17 -O2 -o "$ORACLE_BIN" tools/oracle/logits.cpp \
    -I "$LLAMA_CPP/include" -I "$LLAMA_CPP/ggml/include" \
    -L "$LLAMA_CPP/build/bin" -lllama -lggml -lggml-base -lggml-cpu \
    -Wl,-rpath,"$LLAMA_CPP/build/bin"
fi
[ -x "$ORACLE_BIN" ] || fail "oracle binary missing: $ORACLE_BIN (rerun without --skip-oracle-build)"

echo "parity: building engine dump"
CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-6}" \
  cargo build --release -p inf-engine --example dump_logits --quiet

# 1. Tokenizer differential: 200 strings, byte-for-byte id equality.
python3 scripts/parity/gen_strings.py "$OUT/strings.txt"
"$ORACLE_BIN" --model "$MODEL" --strings-file "$OUT/strings.txt" --tokenize \
  --out "$OUT/tokens-oracle.txt"
target/release/examples/dump_logits --tokenizer "$TOKENIZER" \
  --strings-file "$OUT/strings.txt" --tokenize --out "$OUT/tokens-rust.txt"
python3 scripts/parity/compare_tokens.py "$OUT/tokens-oracle.txt" "$OUT/tokens-rust.txt" \
  | tee "$OUT/tokenizer-report.txt"

# 2. Logits parity: identical pre-tokenized prompts for both runtimes, so the
#    gate isolates model math from tokenizer differences (covered above).
"$ORACLE_BIN" --model "$MODEL" --strings-file scripts/parity/prompts.txt --tokenize \
  --out "$OUT/prompt-ids.txt"
"$ORACLE_BIN" --model "$MODEL" --ids-file "$OUT/prompt-ids.txt" \
  --out "$OUT/oracle.bin" --threads "$THREADS" --n-ctx 256
target/release/examples/dump_logits --model "$MODEL" --ids-file "$OUT/prompt-ids.txt" \
  --backend "$BACKEND" --out "$OUT/rust.bin" 2>"$OUT/rust.stderr"
FALLBACK_COUNT="$(grep -oE 'backend: [0-9]+ CPU fallback' "$OUT/rust.stderr" | grep -oE '[0-9]+' | head -n 1 || true)"
FALLBACK_COUNT="${FALLBACK_COUNT:-0}"
if [ "$FALLBACK_COUNT" = "0" ] && grep -q '(CPU fallback, counted)' "$OUT/rust.stderr"; then
  FALLBACK_COUNT="unknown (fallback lines present but no count line - see rust.stderr)"
fi

{
  echo "# parity report - $(basename "$MODEL")"
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "model: $MODEL"
  echo "tokenizer: $TOKENIZER"
  echo "oracle: llama.cpp $COMMIT ($LLAMA_CPP)"
  echo "threads: $THREADS"
  echo "backend: $BACKEND"
  echo "cpu_fallback_matvecs: $FALLBACK_COUNT (from rust.stderr; dumper prints the line only when > 0, so absent = 0)"
  echo "gate: final-position cosine >= $COSINE_FLOOR, top-1 >= $TOP1_MIN"
  echo
} > "$OUT/report.txt"
python3 scripts/parity/compare_logits.py "$OUT/oracle.bin" "$OUT/rust.bin" \
  --top1-min "$TOP1_MIN" --cosine-floor "$COSINE_FLOOR" \
  | tee -a "$OUT/report.txt"

# 3. Chat-template parity: the engine renders ChatML and encodes it; llama.cpp
#    tokenizes the same rendered bytes (special tokens parsed) and both runtimes
#    are scored on the engine's ids. This couples the template, the tokenizer
#    and the model math in one case.
CHAT_PROMPT="Explain in one sentence why the sky is blue."
target/release/examples/dump_logits --model "$MODEL" --tokenizer "$TOKENIZER" --render-chat \
  --prompt "$CHAT_PROMPT" --text-out "$OUT/chat-rendered.txt" \
  --out "$OUT/chat-ids-rust.txt"
"$ORACLE_BIN" --model "$MODEL" --strings-file "$OUT/chat-rendered.txt" --whole-file \
  --tokenize --out "$OUT/chat-ids-oracle.txt"
python3 scripts/parity/compare_tokens.py "$OUT/chat-ids-oracle.txt" "$OUT/chat-ids-rust.txt" \
  --min-strings 1 > "$OUT/chat-template-report.txt"
"$ORACLE_BIN" --model "$MODEL" --ids-file "$OUT/chat-ids-rust.txt" \
  --out "$OUT/chat-oracle.bin" --threads "$THREADS" --n-ctx 256
target/release/examples/dump_logits --model "$MODEL" --ids-file "$OUT/chat-ids-rust.txt" \
  --backend "$BACKEND" --out "$OUT/chat-rust.bin" 2>"$OUT/chat-rust.stderr"
CHAT_FALLBACK_COUNT="$(grep -oE 'backend: [0-9]+ CPU fallback' "$OUT/chat-rust.stderr" | grep -oE '[0-9]+' | head -n 1 || true)"
CHAT_FALLBACK_COUNT="${CHAT_FALLBACK_COUNT:-0}"
if [ "$CHAT_FALLBACK_COUNT" = "0" ] && grep -q '(CPU fallback, counted)' "$OUT/chat-rust.stderr"; then
  CHAT_FALLBACK_COUNT="unknown (fallback lines present but no count line - see chat-rust.stderr)"
fi
python3 scripts/parity/compare_logits.py "$OUT/chat-oracle.bin" "$OUT/chat-rust.bin" \
  --min-cases 1 --top1-min 1 --cosine-floor "$COSINE_FLOOR" >> "$OUT/chat-template-report.txt"

{
  echo
  echo "## Chat-template case (render ChatML, encode, score)"
  echo "chat_cpu_fallback_matvecs: $CHAT_FALLBACK_COUNT (from chat-rust.stderr)"
  echo
  echo '```'
  cat "$OUT/chat-template-report.txt"
  echo '```'
} >> "$OUT/report.txt"
cat "$OUT/chat-template-report.txt"

echo "parity: PASS - artifacts under $OUT"
