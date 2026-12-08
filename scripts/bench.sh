#!/usr/bin/env bash
# P2 benchmark and evidence gate: fused quantized kernels vs the
# dequantize-to-f32 baseline (>= 3x at equal threads), the Q4_K self-parity
# gate, and end-to-end decode throughput on the pinned Qwen3-0.6B Q4_K_M image.
#
# Usage: scripts/bench.sh [--skip-build] [--with-criterion] [--with-series]
# Env:   MODEL TOKENIZER OUT INF THREADS MAX_TOKENS
#
# Artifacts: /var/tmp/opencode/bench/p2/ by default:
#   bench-report.txt      the full gate log
#   kernel-gate.txt       16-thread kernel gate
#   kernel-gate-1t.txt    single-thread kernel ratios (supplementary)
#   self-parity.txt       Q4_K logits vs the f32 reference
#   decode.stderr         128-token decode stats
#   e2e-series.txt        optional 4/8/16-thread decode series
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODEL="${MODEL:-models/Qwen3-0.6B-Q4_K_M.gguf}"
TOKENIZER="${TOKENIZER:-models/Qwen3-0.6B-tokenizer.json}"
OUT="${OUT:-/var/tmp/opencode/bench/p2}"
INF="${INF:-target/release/inf}"
THREADS="${THREADS:-16}"
MAX_TOKENS="${MAX_TOKENS:-128}"
SKIP_BUILD=0
WITH_CRITERION=0
WITH_SERIES=0

for arg in "$@"; do
  case "$arg" in
    --skip-build) SKIP_BUILD=1 ;;
    --with-criterion) WITH_CRITERION=1 ;;
    --with-series) WITH_SERIES=1 ;;
    *)
      echo "bench: unknown argument $arg" >&2
      exit 2
      ;;
  esac
done

fail() {
  echo "bench: $*" >&2
  exit 1
}

[ -f "$MODEL" ] || fail "model not found: $MODEL"
[ -f "$TOKENIZER" ] || fail "tokenizer not found: $TOKENIZER"
mkdir -p "$OUT"
REPORT="$OUT/bench-report.txt"
: > "$REPORT"

export INF_THREADS="$THREADS"

# Run a test binary gate, persist its log, and fail unless exactly one test
# passed (a renamed/filtered test must not turn into a silent PASS).
run_gate() {
  local name="$1"
  shift
  local log="$OUT/$name.txt"
  if ! "$@" >"$log" 2>&1; then
    cat "$log" >&2
    cat "$log" >>"$REPORT"
    fail "$name failed"
  fi
  cat "$log" | tee -a "$REPORT"
  grep -q "test result: ok. 1 passed" "$log" \
    || fail "$name did not report exactly one passing test"
}

if [ "$SKIP_BUILD" -eq 0 ]; then
  echo "bench: building engine + CLI (release)" | tee -a "$REPORT"
  CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-6}" \
    cargo build --release -p inf-engine --tests -p inf-cli --quiet
fi
[ -x "$INF" ] || fail "binary missing: $INF (rerun without --skip-build)"

{
  echo "# P2 benchmark report"
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "commit: $(git rev-parse --short HEAD)$(git diff --quiet || echo ' (dirty tree)')"
  echo "host: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ *//')"
  echo "threads: $THREADS (INF_THREADS)"
  echo "model: $MODEL"
  echo "inf sha256: $(sha256sum "$INF" | awk '{print $1}')"
  echo
} | tee -a "$REPORT"

echo "== kernel gate: fused matvec vs dequantize-f32 (floor 3x; Q4_0 2.5x, equal threads)" \
  | tee -a "$REPORT"
run_gate kernel-gate \
  cargo test --release -p inf-engine --test kernel_gate -- --ignored --nocapture

echo | tee -a "$REPORT"
echo "== single-thread kernel ratios (supplementary evidence)" | tee -a "$REPORT"
INF_THREADS=1 run_gate kernel-gate-1t \
  cargo test --release -p inf-engine --test kernel_gate -- --ignored --nocapture

echo | tee -a "$REPORT"
echo "== Q4_K self-parity: logits vs the dequantize-to-f32 reference" | tee -a "$REPORT"
run_gate self-parity \
  cargo test --release -p inf-engine --test q4k_self_parity -- --ignored --nocapture

echo | tee -a "$REPORT"
echo "== end-to-end decode: Qwen3-0.6B Q4_K_M, $MAX_TOKENS tokens" | tee -a "$REPORT"
PROMPT="Explain in plain language how a computer executes a program: how the CPU fetches an instruction, decodes it, and produces output. Keep it under two hundred words and do not use lists."
"$INF" run --model "$MODEL" --tokenizer "$TOKENIZER" --prompt "$PROMPT" \
  --max-tokens "$MAX_TOKENS" --seed 42 --text-out "$OUT/decode.txt" \
  >"$OUT/decode.stdout" 2>"$OUT/decode.stderr" || fail "inf run failed"
grep -E "^inf run: " "$OUT/decode.stderr" | tail -1 | tee -a "$REPORT"

if [ "$WITH_SERIES" -eq 1 ]; then
  echo | tee -a "$REPORT"
  echo "== decode series (4/8/16 threads x 3 runs)" | tee -a "$REPORT"
  SERIES="$OUT/e2e-series.txt"
  : > "$SERIES"
  for threads in 4 8 16; do
    for run in 1 2 3; do
      INF_THREADS="$threads" "$INF" run --model "$MODEL" --tokenizer "$TOKENIZER" \
        --prompt "$PROMPT" --max-tokens "$MAX_TOKENS" --seed 42 \
        2>&1 | grep '^inf run:' \
        | sed "s/^/threads=$threads run=$run /" | tee -a "$SERIES"
    done
  done
  echo "series: $SERIES" | tee -a "$REPORT"
fi

if [ "$WITH_CRITERION" -eq 1 ]; then
  echo | tee -a "$REPORT"
  echo "== criterion benches (report only)" | tee -a "$REPORT"
  cargo bench -p inf-engine --bench decode 2>&1 | tee "$OUT/criterion.txt"
  echo "criterion output: $OUT/criterion.txt" | tee -a "$REPORT"
fi

echo | tee -a "$REPORT"
echo "bench: PASS - $REPORT"
