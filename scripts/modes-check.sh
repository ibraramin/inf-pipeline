#!/usr/bin/env bash
# P1 mode gate: coherent 200-token generation + embedding sanity.
#
# 1. `inf run` generates 200 tokens on the pinned Q4_K_M image (deterministic
#    sampler seed) and the transcript must be non-degenerate: enough tokens,
#    lexical diversity, no dominating 5-gram, no leaked control tokens.
# 2. `inf embed` must rank a paraphrase above an unrelated query by a margin,
#    and a query against itself at ~1.0.
#
# Reranker scoring is unit-tested only until Qwen3-Reranker weights are pinned
# (Phase 6, see models/manifest.json).
#
# Usage: scripts/modes-check.sh [--skip-build]
# Env:   MODEL TOKENIZER OUT INF MIN_TOKENS MARGIN THREADS SKIP_EMBED
#
# SKIP_EMBED=1 runs the generation half only. Embedding/reranking are Qwen3
# dense modes; the Qwen3.5 hybrid runtime has no embedding head, so its gate
# run sets SKIP_EMBED=1 and the embedding sanity stays on the Qwen3 baseline
# until Qwen3-Embedding-0.6B is fetched (state/session-state.json).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODEL="${MODEL:-models/Qwen3-0.6B-Q4_K_M.gguf}"
TOKENIZER="${TOKENIZER:-models/Qwen3-0.6B-tokenizer.json}"
OUT="${OUT:-/var/tmp/opencode/modes/qwen3-0.6b-q4_k_m}"
INF="${INF:-target/release/inf}"
MIN_TOKENS="${MIN_TOKENS:-190}"
MARGIN="${MARGIN:-0.05}"
THREADS="${THREADS:-16}"
SKIP_EMBED="${SKIP_EMBED:-0}"
case "$SKIP_EMBED" in
  0 | 1) ;;
  *)
    echo "modes-check: SKIP_EMBED must be 0 or 1, got '$SKIP_EMBED'" >&2
    exit 2
    ;;
esac
SKIP_BUILD=0

for arg in "$@"; do
  case "$arg" in
    --skip-build) SKIP_BUILD=1 ;;
    *)
      echo "modes-check: unknown argument $arg" >&2
      exit 2
      ;;
  esac
done

fail() {
  echo "modes-check: $*" >&2
  exit 1
}

[ -f "$MODEL" ] || fail "model not found: $MODEL"
[ -f "$TOKENIZER" ] || fail "tokenizer not found: $TOKENIZER"
mkdir -p "$OUT"
REPORT="$OUT/modes-report.txt"
: > "$REPORT"

if [ "$SKIP_BUILD" -eq 0 ]; then
  echo "modes-check: building inf (release)"
  CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-6}" cargo build --release -p inf-cli --quiet
fi
[ -x "$INF" ] || fail "binary missing: $INF (rerun without --skip-build)"

export INF_THREADS="$THREADS"

# --- 1. Generation -------------------------------------------------------
PROMPT="Explain in plain language how a computer executes a program: how the CPU fetches an instruction, decodes it, and produces output. Keep it under two hundred words and do not use lists."

echo "modes-check: generating up to 200 tokens on $(basename "$MODEL")"
set +e
"$INF" run --model "$MODEL" --tokenizer "$TOKENIZER" --prompt "$PROMPT" \
  --max-tokens 200 --seed 42 --text-out "$OUT/generation.txt" \
  >"$OUT/generation.stdout" 2>"$OUT/generation.stderr"
GEN_STATUS=$?
set -e
[ "$GEN_STATUS" -eq 0 ] || {
  cat "$OUT/generation.stderr" >&2
  fail "inf run exited $GEN_STATUS"
}
grep -E "^inf run: " "$OUT/generation.stderr" | tail -1 | tee -a "$REPORT" || fail "missing generation stats"

python3 - "$OUT" "$MIN_TOKENS" <<'PY' | tee -a "$REPORT"
import re
import sys
from collections import Counter

out, min_tokens = sys.argv[1], int(sys.argv[2])
stats = open(f"{out}/generation.stderr", encoding="utf-8").read()
match = re.search(r"generated (\d+) tokens, stop (\w+)", stats)
if not match:
    raise SystemExit("FAIL: cannot parse generation stats")
generated, stop_reason = int(match.group(1)), match.group(2)
text = open(f"{out}/generation.txt", encoding="utf-8").read().strip()
if generated < min_tokens:
    raise SystemExit(f"FAIL: generated {generated} tokens, need >= {min_tokens}")
if not text:
    raise SystemExit("FAIL: empty transcript")
for leaked in ("<|im_start|>", "<|im_end|>", "<|endoftext|>"):
    if leaked in text:
        raise SystemExit(f"FAIL: transcript leaked the control token {leaked}")
words = text.split()
if len(words) < 60:
    raise SystemExit(f"FAIL: only {len(words)} words of output")
unique_ratio = len({w.lower() for w in words}) / len(words)
if unique_ratio < 0.35:
    raise SystemExit(f"FAIL: lexical diversity {unique_ratio:.2f} < 0.35")
shingles = Counter(tuple(w.lower() for w in words[i : i + 5]) for i in range(len(words) - 4))
top_shingle, top_count = shingles.most_common(1)[0]
share = top_count / max(1, len(words) - 4)
if share > 0.05:
    raise SystemExit(
        f"FAIL: repeated 5-gram share {share:.2%} > 5% ({' '.join(top_shingle)!r})"
    )
print(
    f"generation: {generated} tokens, stop {stop_reason}, {len(words)} words, "
    f"unique {unique_ratio:.2f}, top 5-gram {share:.2%} -> PASS"
)
PY

GUARD_BYTES=$(wc -c < "$OUT/generation.txt")
if [ "$GUARD_BYTES" -ge 4096 ]; then
  python3 scripts/agent/repetition_guard.py --check-file "$OUT/generation.txt" | tee -a "$REPORT" \
    || fail "repetition guard flagged the transcript"
else
  echo "repetition guard: not applicable (${GUARD_BYTES} B < 4096 B detection floor); diversity and 5-gram checks carry this gate" \
    | tee -a "$REPORT"
fi

# --- 2. Embedding sanity -------------------------------------------------
if [ "$SKIP_EMBED" -eq 0 ]; then
INSTRUCTION="Given a web search query, retrieve relevant passages that answer the query"
QUERY="How do I bake sourdough bread at home?"
PARAPHRASE="What is the process for making sourdough bread at home?"
UNRELATED="What is the capital of France?"

"$INF" embed --model "$MODEL" --tokenizer "$TOKENIZER" --text "$QUERY" \
  --instruction "$INSTRUCTION" --compare "$PARAPHRASE" --compare "$UNRELATED" \
  >"$OUT/embed.txt" 2>"$OUT/embed.stderr"

python3 - "$OUT" "$MARGIN" <<'PY' | tee -a "$REPORT"
import re
import sys

out, margin = sys.argv[1], float(sys.argv[2])
scores = []
for line in open(f"{out}/embed.txt", encoding="utf-8"):
    match = re.match(r"cosine (-?[0-9.]+)\t(.*)", line.rstrip("\n"))
    if not match:
        raise SystemExit(f"FAIL: bad embed line {line!r}")
    scores.append((float(match.group(1)), match.group(2)))
if len(scores) != 2:
    raise SystemExit(f"FAIL: expected 2 comparisons, got {len(scores)}")
paraphrase, unrelated = scores
if not paraphrase[0] > unrelated[0] + margin:
    raise SystemExit(
        f"FAIL: paraphrase {paraphrase[0]:.4f} is not > unrelated "
        f"{unrelated[0]:.4f} + {margin}"
    )
print(
    f"embedding: paraphrase {paraphrase[0]:.4f} > unrelated {unrelated[0]:.4f} "
    f"(margin {margin}) -> PASS"
)
PY

# The embedding-mode contract is last-token pooling + L2 normalization; check
# the raw vector's norm independently of the cosine comparisons.
"$INF" embed --model "$MODEL" --tokenizer "$TOKENIZER" --text "$QUERY" \
  --instruction "$INSTRUCTION" >"$OUT/embed.json" 2>"$OUT/embed-vector.stderr"

python3 - "$OUT" <<'PY' | tee -a "$REPORT"
import json
import math
import sys

out = sys.argv[1]
payload = json.load(open(f"{out}/embed.json", encoding="utf-8"))
vector = payload["vector"]
if payload["dims"] != len(vector) or len(vector) != 1024:
    raise SystemExit(f"FAIL: dims {payload['dims']} / {len(vector)} != 1024")
norm = math.sqrt(sum(v * v for v in vector))
if abs(norm - 1.0) > 1e-3:
    raise SystemExit(f"FAIL: embedding norm {norm:.6f} is not unit")
print(f"embedding: dims {len(vector)}, L2 norm {norm:.6f} -> PASS")
PY

else
  echo "embedding: SKIPPED (SKIP_EMBED=1; the hybrid runtime has no embedding head)" | tee -a "$REPORT"
fi

echo "modes-check: PASS - artifacts under $OUT (report: $REPORT)" | tee -a "$REPORT"
