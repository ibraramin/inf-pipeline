#!/usr/bin/env bash
# rag-smoke.sh — real-model smoke for inf ingest/search (P6a increment 2).
#
# Ingests three fixture docs (Markdown / plain text / HTML) with the pinned
# Qwen3 embedding model, re-ingests to prove sha256 dedupe skips, then
# searches and requires the top hit to be about sourdough.
#
# Usage: scripts/rag-smoke.sh [--skip-build]
# Env:   MODEL TOKENIZER OUT INF THREADS
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODEL="${MODEL:-models/Qwen3-Embedding-0.6B-Q8_0.gguf}"
TOKENIZER="${TOKENIZER:-models/Qwen3-0.6B-tokenizer.json}"
OUT="${OUT:-/var/tmp/opencode/rag-smoke}"
INF="${INF:-target/release/inf}"
THREADS="${THREADS:-16}"
SKIP_BUILD=0

for arg in "$@"; do
  case "$arg" in
    --skip-build) SKIP_BUILD=1 ;;
    *)
      echo "rag-smoke: unknown argument $arg" >&2
      exit 2
      ;;
  esac
done

fail() {
  echo "rag-smoke: FAIL $*" >&2
  exit 1
}

[ -f "$MODEL" ] || fail "model not found: $MODEL"
[ -f "$TOKENIZER" ] || fail "tokenizer not found: $TOKENIZER"
mkdir -p "$OUT"
DB="$OUT/rag.sqlite"
rm -f "$DB"

if [ "$SKIP_BUILD" -eq 0 ]; then
  echo "rag-smoke: building inf (release)"
  CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-6}" cargo build --release -p inf-cli --quiet
fi
[ -x "$INF" ] || fail "binary missing: $INF (rerun without --skip-build)"

export INF_THREADS="$THREADS"

# --- Fixtures ------------------------------------------------------------
cat > "$OUT/sourdough.md" <<'EOF'
# Sourdough Bread

Baking sourdough bread at home starts with a lively starter. Feed the starter with equal parts flour and water the night before you bake, and keep it somewhere warm so it doubles before you mix the dough.

## Mixing and Shaping

Stir flour, water, and salt into the starter until no dry pockets remain, then rest the dough for thirty minutes. Stretch and fold the dough a few times during bulk fermentation, shape it gently, and place it seam-side up in a floured basket.

## Baking at Home

Heat a Dutch oven in a hot oven, bake the loaf covered for twenty minutes, then uncover it and bake until the crust is deep brown. Let the sourdough bread cool completely before slicing so the crumb sets.
EOF

cat > "$OUT/photosynthesis.txt" <<'EOF'
Photosynthesis is the process by which green plants make food from sunlight, water, and carbon dioxide. Chlorophyll in the leaves absorbs light energy and drives the production of sugars that fuel growth.

Inside each chloroplast, light reactions split water molecules and release oxygen into the air. The plant then uses that stored energy to build carbohydrates in a second stage that continues in the leaf tissue through the day.
EOF

cat > "$OUT/france.html" <<'EOF'
<!DOCTYPE html>
<html>
<head><title>France</title></head>
<body>
<h1>France</h1>
<p>France is a country in Western Europe whose capital is Paris. Its landscapes range from Atlantic beaches and the Alps in the east to lavender fields in the south.</p>
<h2>Culture &amp; History</h2>
<p>France is known for its art, cuisine, and history, from medieval castles to modern museums. Millions of visitors travel to Paris each year for the Eiffel Tower and its boulevards.</p>
</body>
</html>
EOF

DOCS=("$OUT/sourdough.md" "$OUT/photosynthesis.txt" "$OUT/france.html")

# --- Ingest (twice: the second run must skip every duplicate) ------------
echo "rag-smoke: ingesting fixtures into $DB"
"$INF" ingest --embedding-model "$MODEL" --tokenizer "$TOKENIZER" --db "$DB" \
  "${DOCS[@]}" >"$OUT/ingest1.stdout" 2>"$OUT/ingest1.stderr" \
  || { cat "$OUT/ingest1.stderr" >&2; fail "first ingest failed"; }
cat "$OUT/ingest1.stdout"
INGESTED_COUNT="$(grep -c '^ingested ' "$OUT/ingest1.stdout" || true)"
[ "$INGESTED_COUNT" -eq 3 ] || fail "expected 3 ingested lines, got $INGESTED_COUNT"

echo "rag-smoke: re-ingesting (expect duplicate skips)"
"$INF" ingest --embedding-model "$MODEL" --tokenizer "$TOKENIZER" --db "$DB" \
  "${DOCS[@]}" >"$OUT/ingest2.stdout" 2>"$OUT/ingest2.stderr" \
  || { cat "$OUT/ingest2.stderr" >&2; fail "second ingest failed"; }
cat "$OUT/ingest2.stdout"
SKIP_COUNT="$(grep -c '^skip (duplicate sha256) ' "$OUT/ingest2.stdout" || true)"
[ "$SKIP_COUNT" -eq 3 ] || fail "expected 3 duplicate-skip lines, got $SKIP_COUNT"

# --- Search ---------------------------------------------------------------
echo "rag-smoke: searching"
"$INF" search --embedding-model "$MODEL" --tokenizer "$TOKENIZER" --db "$DB" \
  --query "How do I bake sourdough bread at home?" \
  >"$OUT/search.stdout" 2>"$OUT/search.stderr" \
  || { cat "$OUT/search.stderr" >&2; fail "search failed"; }
cat "$OUT/search.stdout"
TOP_HIT="$(head -n 1 "$OUT/search.stdout")"
if ! grep -Eqi '^1\. chunk [0-9]+ score .*Sourdough' <<<"$TOP_HIT"; then
  fail "rank-1 search hit is not a Sourdough hit: $TOP_HIT"
fi
echo "rag-smoke: top hit: $TOP_HIT"

# Keyword search exercises the hybrid fusion path: Dutch/oven/bake
# co-occur in the sourdough baking chunk (fts) and the dense ranking
# also puts it first (vec), so the rank-1 hit must carry both ranks.
echo "rag-smoke: keyword search (FTS path)"
"$INF" search --embedding-model "$MODEL" --tokenizer "$TOKENIZER" --db "$DB" \
  --query "Dutch oven bake" \
  >"$OUT/search-fts.stdout" 2>"$OUT/search-fts.stderr" \
  || { cat "$OUT/search-fts.stderr" >&2; fail "keyword search failed"; }
cat "$OUT/search-fts.stdout"
TOP_FTS_HIT="$(head -n 1 "$OUT/search-fts.stdout")"
if ! grep -q 'fts #' <<<"$TOP_FTS_HIT"; then
  fail "rank-1 keyword hit carries no fts rank: $TOP_FTS_HIT"
fi
if ! grep -q 'vec #' <<<"$TOP_FTS_HIT"; then
  fail "rank-1 keyword hit carries no vec rank: $TOP_FTS_HIT"
fi
echo "rag-smoke: keyword top hit: $TOP_FTS_HIT"

echo "PASS rag-smoke.sh"
