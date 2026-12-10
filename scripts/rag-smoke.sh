#!/usr/bin/env bash
# rag-smoke.sh — real-model smoke for inf ingest/search (P6a increment 2).
#
# Ingests three fixture docs (Markdown / plain text / HTML) with the pinned
# Qwen3 embedding model, re-ingests to prove sha256 dedupe skips, then
# searches and requires the top hit to be about sourdough.
#
# Usage: scripts/rag-smoke.sh [--skip-build]
# Env:   MODEL TOKENIZER RERANK_MODEL OUT INF THREADS
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODEL="${MODEL:-models/Qwen3-Embedding-0.6B-Q8_0.gguf}"
TOKENIZER="${TOKENIZER:-models/Qwen3-0.6B-tokenizer.json}"
RERANK_MODEL="${RERANK_MODEL:-models/Qwen3-Reranker-0.6B-Q8_0.gguf}"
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

# Rerank search: cross-encoder (pool 10) + MMR over the fused pool. The
# rank-1 line must carry a rerank score and still be the Sourdough chunk;
# the timing line goes to stderr.
[ -f "$RERANK_MODEL" ] || fail "rerank model not found: $RERANK_MODEL"
echo "rag-smoke: rerank search (pool 10)"
"$INF" search --embedding-model "$MODEL" --tokenizer "$TOKENIZER" --db "$DB" \
  --query "Dutch oven bake" \
  --rerank-model "$RERANK_MODEL" --rerank-pool 10 \
  >"$OUT/search-rerank.stdout" 2>"$OUT/search-rerank.stderr" \
  || { cat "$OUT/search-rerank.stderr" >&2; fail "rerank search failed"; }
cat "$OUT/search-rerank.stdout"
cat "$OUT/search-rerank.stderr"
if ! grep -Eq '^rerank: scored [0-9]+ chunks in [0-9]+\.[0-9]{3} s$' "$OUT/search-rerank.stderr"; then
  fail "rerank timing line missing or malformed in stderr: $(cat "$OUT/search-rerank.stderr")"
fi
TOP_RERANK_HIT="$(head -n 1 "$OUT/search-rerank.stdout")"
if ! grep -q 'rerank' <<<"$TOP_RERANK_HIT"; then
  fail "rank-1 rerank hit carries no rerank score: $TOP_RERANK_HIT"
fi
if ! grep -q 'Sourdough' <<<"$TOP_RERANK_HIT"; then
  fail "rank-1 rerank hit is not a Sourdough hit: $TOP_RERANK_HIT"
fi
echo "rag-smoke: rerank top hit: $TOP_RERANK_HIT"

# Pool binding: --rerank-pool 3 with --limit 1 must score exactly the
# 3-chunk pool (not the full fused result set) and still print one
# rerank-scored hit.
echo "rag-smoke: rerank search (pool binding, --limit 1 --rerank-pool 3)"
"$INF" search --embedding-model "$MODEL" --tokenizer "$TOKENIZER" --db "$DB" \
  --query "Dutch oven bake" \
  --rerank-model "$RERANK_MODEL" --rerank-pool 3 --limit 1 \
  >"$OUT/search-rerank-pool.stdout" 2>"$OUT/search-rerank-pool.stderr" \
  || { cat "$OUT/search-rerank-pool.stderr" >&2; fail "rerank pool search failed"; }
cat "$OUT/search-rerank-pool.stdout"
cat "$OUT/search-rerank-pool.stderr"
if ! grep -Eq '^rerank: scored 3 chunks in [0-9]+\.[0-9]{3} s$' "$OUT/search-rerank-pool.stderr"; then
  fail "expected 'rerank: scored 3 chunks' in stderr: $(cat "$OUT/search-rerank-pool.stderr")"
fi
TOP_RERANK_POOL_HIT="$(head -n 1 "$OUT/search-rerank-pool.stdout")"
if ! grep -q 'rerank' <<<"$TOP_RERANK_POOL_HIT"; then
  fail "rank-1 rerank pool hit carries no rerank score: $TOP_RERANK_POOL_HIT"
fi
POOL_LINE_COUNT="$(wc -l < "$OUT/search-rerank-pool.stdout")"
POOL_LINE_COUNT="${POOL_LINE_COUNT//[[:space:]]/}"
if [ "$POOL_LINE_COUNT" -ne 1 ]; then
  fail "expected exactly 1 hit line for --limit 1, got $POOL_LINE_COUNT"
fi
echo "rag-smoke: rerank pool top hit: $TOP_RERANK_POOL_HIT"

echo "PASS rag-smoke.sh"
