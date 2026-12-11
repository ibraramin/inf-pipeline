#!/usr/bin/env bash
# Stage the manifest bundle models into the Tauri resources tree so the
# bundler embeds them at resources/models/* (Tauri resource_dir layout)
# instead of mangling ../../../ escapes into _up_ paths in installers.
#
# Usage: scripts/stage-bundle-models.sh [--src DIR] [--dest DIR]
# Defaults: src=models/, dest=apps/desktop/src-tauri/resources/models/
# Copies every bundle:true entry from models/manifest.json (plus the
# manifest itself) and verifies byte sizes against the pins. Staged copies
# are gitignored build artifacts; CI runs this after fetch-models.sh.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/models"
DEST="$ROOT/apps/desktop/src-tauri/resources/models"

while [ $# -gt 0 ]; do
  case "$1" in
    --src) SRC="$2"; shift 2 ;;
    --dest) DEST="$2"; shift 2 ;;
    *) echo "stage-bundle-models: unknown arg $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$DEST"
# Prune previously staged files so removed/unbundled assets never linger
# in the resources tree and get embedded by the bundler.
find "$DEST" -maxdepth 1 -type f -delete
python3 - "$SRC" "$DEST" <<'PY'
import hashlib, json, os, shutil, sys

src, dest = sys.argv[1], sys.argv[2]
with open(os.path.join(src, "manifest.json"), encoding="utf-8") as fh:
    manifest = json.load(fh)

entries = []
for key in ("models", "optional"):
    for entry in manifest.get(key, []):
        if entry.get("bundle"):
            entries.append(entry)
if not entries:
    print("stage-bundle-models: no bundle entries in manifest", file=sys.stderr)
    sys.exit(1)

for entry in entries:
    name = entry["file"]
    if name != os.path.basename(name):
        print(f"stage-bundle-models: unsafe file name {name!r}", file=sys.stderr)
        sys.exit(1)
    s = os.path.join(src, name)
    if not os.path.isfile(s):
        print(f"stage-bundle-models: missing {s} (run scripts/fetch-models.sh first)", file=sys.stderr)
        sys.exit(1)
    expected = entry.get("size_bytes")
    actual = os.path.getsize(s)
    if expected is not None and actual != expected:
        print(f"stage-bundle-models: size mismatch for {name}: {actual} != {expected}", file=sys.stderr)
        sys.exit(1)
    pin = entry.get("sha256")
    if pin:
        h = hashlib.sha256()
        with open(s, "rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        if h.hexdigest().lower() != pin.lower():
            print(f"stage-bundle-models: sha256 mismatch for {name}", file=sys.stderr)
            sys.exit(1)
    d = os.path.join(dest, name)
    if os.path.abspath(s) != os.path.abspath(d):
        shutil.copy2(s, d)
    print(f"staged {name} ({actual} bytes)")

shutil.copy2(os.path.join(src, "manifest.json"), os.path.join(dest, "manifest.json"))
print("staged manifest.json")
PY
echo "stage-bundle-models: OK -> $DEST"
ls -lh "$DEST"
