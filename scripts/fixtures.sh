#!/usr/bin/env bash
# Regenerate the committed real-file quant fixtures.
#
# Extracts raw super-blocks from the pinned Qwen3-0.6B Q4_K_M GGUF and asks
# llama.cpp's own `to_float` type traits for the f32 golden values, so
# crates/engine/tests/quant_fixtures.rs is a true differential test against the
# oracle rather than a reimplementation of it.
#
# Usage: scripts/fixtures.sh [--skip-oracle-build] [--allow-oracle-drift]
# Env:   MODEL LLAMA_CPP DATA_DIR
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODEL="${MODEL:-models/Qwen3-0.6B-Q4_K_M.gguf}"
LLAMA_CPP="${LLAMA_CPP:-/var/tmp/opencode/llama.cpp}"
DATA_DIR="${DATA_DIR:-crates/engine/tests/data}"
TMP="${TMP:-/var/tmp/opencode/fixtures}"
EXPECTED_ORACLE_COMMIT="5c28615b8266246ce5859320fad5ca622682e4aa"
SKIP_BUILD=0
ALLOW_DRIFT=0

for arg in "$@"; do
  case "$arg" in
    --skip-oracle-build) SKIP_BUILD=1 ;;
    --allow-oracle-drift) ALLOW_DRIFT=1 ;;
    *)
      echo "fixtures: unknown argument $arg" >&2
      exit 2
      ;;
  esac
done

fail() {
  echo "fixtures: $*" >&2
  exit 1
}

[ -f "$MODEL" ] || fail "model not found: $MODEL"
[ -d "$LLAMA_CPP" ] || fail "llama.cpp checkout not found: $LLAMA_CPP"

COMMIT="$(git -C "$LLAMA_CPP" rev-parse HEAD 2>/dev/null || true)"
if [ "$COMMIT" != "$EXPECTED_ORACLE_COMMIT" ]; then
  if [ "$ALLOW_DRIFT" -eq 1 ]; then
    echo "fixtures: WARNING oracle commit '${COMMIT:-unknown}' does not match pinned $EXPECTED_ORACLE_COMMIT (allowed by --allow-oracle-drift)" >&2
  else
    fail "oracle commit '${COMMIT:-unknown}' does not match pinned $EXPECTED_ORACLE_COMMIT (pass --allow-oracle-drift to override)"
  fi
fi

mkdir -p "$TMP" tools/oracle/build "$DATA_DIR"
DEQUANT_BIN="tools/oracle/build/dequant"

if [ "$SKIP_BUILD" -eq 0 ]; then
  echo "fixtures: building dequant tool against $LLAMA_CPP"
  g++ -std=c++17 -O2 -ffp-contract=off -o "$DEQUANT_BIN" tools/oracle/dequant.cpp \
    -I "$LLAMA_CPP/ggml/include" \
    -L "$LLAMA_CPP/build/bin" -lggml-base \
    -Wl,-rpath,"$LLAMA_CPP/build/bin"
fi
[ -x "$DEQUANT_BIN" ] || fail "dequant tool missing: $DEQUANT_BIN"

extract() {
  local tensor="$1" dtype="$2" blocks="$3" name="$4"
  python3 scripts/parity/extract_blocks.py "$MODEL" "$tensor" "$dtype" "$blocks" \
    "$TMP/$name.raw.bin"
  local values=$((blocks * 256))
  "$DEQUANT_BIN" --type "$dtype" --in "$TMP/$name.raw.bin" --n "$values" \
    --out "$TMP/$name.f32.bin"
  cp "$TMP/$name.raw.bin" "$DATA_DIR/$name.raw.bin"
  cp "$TMP/$name.f32.bin" "$DATA_DIR/$name.f32.bin"
  echo "fixtures: committed $DATA_DIR/$name.{raw,f32}.bin"
}

# 4 super-blocks = 1024 values. Q4_K from an FFN gate matrix, Q6_K from the tied
# token embedding (the two dtypes that make up Q4_K_M: 168 + 29 tensors).
extract blk.0.ffn_gate.weight q4_K 4 qwen3-0.6b-q4k-ffn-gate
extract token_embd.weight q6_K 4 qwen3-0.6b-q6k-token-embd

echo "fixtures: regenerated from $(basename "$MODEL") with llama.cpp ${COMMIT:-unknown}"
