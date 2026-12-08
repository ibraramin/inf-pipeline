#!/usr/bin/env bash
# Download and verify the model assets pinned in models/manifest.json.
#
# Usage:
#   scripts/fetch-models.sh                 # bundle assets (offline installer set)
#   scripts/fetch-models.sh --all           # bundle + pinned optional assets
#   scripts/fetch-models.sh --only <id>     # one asset by id (bundle or optional)
#   scripts/fetch-models.sh --list          # list asset ids, roles and sizes
#
# Environment:
#   INF_MODELS_DIR   destination directory (default: <repo>/models)
#
# Every downloaded file is verified against its pinned SHA-256; a mismatch is a
# hard failure. Unpinned optional assets are skipped unless explicitly selected.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="$ROOT/models/manifest.json"
DEST="${INF_MODELS_DIR:-$ROOT/models}"

mode="bundle"
only=""

while (($#)); do
  case "$1" in
    --all)
      mode="all"
      ;;
    --only)
      if [[ -n "$only" ]]; then
        echo "error: --only may be given once; run the script once per asset" >&2
        exit 2
      fi
      only="${2:-}"
      if [[ -z "$only" ]]; then
        echo "error: --only requires an asset id" >&2
        exit 2
      fi
      shift
      ;;
    --list)
      mode="list"
      ;;
    --dest)
      DEST="${2:-}"
      if [[ -z "$DEST" ]]; then
        echo "error: --dest requires a directory" >&2
        exit 2
      fi
      shift
      ;;
    -h | --help)
      sed -n '2,14p' "$0"
      exit 0
      ;;
    *)
      echo "error: unknown argument: $1" >&2
      exit 2
      ;;
  esac
  shift
done

command -v python3 >/dev/null 2>&1 || {
  echo "error: 'python3' is required" >&2
  exit 1
}

if [[ ! -f "$MANIFEST" ]]; then
  echo "error: manifest not found: $MANIFEST" >&2
  exit 1
fi

if [[ "$mode" == "list" ]]; then
  python3 - "$MANIFEST" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as fh:
    data = json.load(fh)

for group in ("models", "optional"):
    for entry in data.get(group, []):
        sha = entry.get("sha256") or "unpinned"
        size = entry.get("size_bytes", 0)
        print(f'{entry["id"]:<28} {entry.get("role", ""):<14} {size:>12}  {sha[:12]}')
PY
  exit 0
fi

for bin in curl sha256sum; do
  command -v "$bin" >/dev/null 2>&1 || {
    echo "error: '$bin' is required" >&2
    exit 1
  }
done

mkdir -p "$DEST"
tsv="$DEST/.manifest.tsv"
trap 'rm -f "$tsv"' EXIT

python3 - "$MANIFEST" "$mode" "$only" >"$tsv" <<'PY'
import json
import sys

manifest, mode, only = sys.argv[1], sys.argv[2], sys.argv[3]
with open(manifest, encoding="utf-8") as fh:
    data = json.load(fh)

entries = list(data.get("models", []))
if mode == "all":
    entries += list(data.get("optional", []))
if only:
    entries = list(data.get("models", [])) + list(data.get("optional", []))
    entries = [entry for entry in entries if entry["id"] == only]
    if not entries:
        print(f"error: unknown asset id {only!r}", file=sys.stderr)
        sys.exit(2)

for entry in entries:
    file = entry["file"]
    if "/" in file or "\\" in file or file in ("", ".", "..") or file.startswith("."):
        print(f"error: asset {entry['id']} has an unsafe file name {file!r}", file=sys.stderr)
        sys.exit(4)
    if not entry.get("sha256"):
        if only:
            note = entry.get("note", "unpinned")
            print(f"error: asset {entry['id']} has no pinned SHA-256 ({note})", file=sys.stderr)
            sys.exit(3)
        continue
    print(
        "\t".join(
            [
                entry["id"],
                entry["url"],
                entry["file"],
                entry["sha256"],
                str(entry.get("size_bytes", 0)),
            ]
        )
    )
PY

count=0
while IFS=$'\t' read -r id url file sha size; do
  target="$DEST/$file"
  if [[ -f "$target" ]] && printf '%s  %s\n' "$sha" "$target" | sha256sum -c --status - 2>/dev/null; then
    echo "ok       $id"
    count=$((count + 1))
    continue
  fi

  human="$size bytes"
  if command -v numfmt >/dev/null 2>&1; then
    human="$(numfmt --to=iec-i --suffix=B "$size" 2>/dev/null || echo "$human")"
  fi

  echo "fetch    $id ($human)"
  curl -fL --proto '=https' --proto-redir '=https' --max-redirs 3 \
    --retry 3 --retry-delay 2 -C - -o "$target.part" "$url"
  if ! printf '%s  %s\n' "$sha" "$target.part" | sha256sum -c -; then
    rm -f "$target.part"
    echo "error: SHA-256 mismatch for $id; partial file discarded" >&2
    exit 1
  fi
  mv "$target.part" "$target"
  count=$((count + 1))
done <"$tsv"

echo "verified $count asset(s) in $DEST"
