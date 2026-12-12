#!/usr/bin/env bash
# P9 clean-install smoke gate (ADR 0006 guardrail) — app-only edition.
#
# Installers no longer bundle model WEIGHTS (tauri.conf resources ship
# only the 6KB manifest.json, which the in-app downloader needs for its
# URLs/pins on a clean machine — panel fresh-lane critical fix):
# users fetch models in-app after launching. This proves, in a clean
# ubuntu:22.04 container with NO dev checkout env overrides baked in:
#   1. the (small) .deb installs (apt, resolving declared deps e.g.
#      webkit2gtk-4.1) and its file list carries NO model payload
#      (*.gguf/tokenizer) — manifest.json alone is allowed/expected
#   2. models are acquired INSIDE the container via the repo's own
#      scripts/fetch-models.sh (mounted read-only at /work; the script
#      reads /work/models/manifest.json and writes the verified bundle
#      to INF_MODELS_DIR=/tmp/inf-models)
#   3. the installed binaries pass --selftest against /tmp/inf-models
#      (desktop via INF_MODELS_DIR env override, which state.rs
#      resolve_base honors first; CLI via --models-dir)
#   4. a headless chat runs from /tmp/inf-models (2 tokens)
#   5. the package uninstalls cleanly
#
# Honest limitation: the GUI in-app downloader writes the platform data
# dir and needs a display/click; headless smoke proves packaged
# binaries + model acquisition/verification + chat, not the GUI click.
#
# Usage:
#   scripts/smoke.sh [--deb PATH] [--image IMAGE] [--keep] [--appimage PATH]
#
# Defaults: newest target/release/bundle/deb/*.deb (or apps/desktop
# src-tauri/target/release/bundle/deb/*.deb), image ubuntu:22.04.
# Exit 0 only if every step passes. Log: /var/tmp/opencode/p9/smoke.log
# (override with INF_SMOKE_LOG). Requires docker on PATH.
set -u

DEB=""
IMAGE="ubuntu:22.04"
APPIMAGE=""
LOG="${INF_SMOKE_LOG:-/var/tmp/opencode/p9/smoke.log}"
KEEP_CONTAINER=0
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

while [ $# -gt 0 ]; do
  case "$1" in
    --deb) DEB="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --appimage) APPIMAGE="$2"; shift 2 ;;
    --keep) KEEP_CONTAINER=1; shift ;;
    -h|--help) sed -n '2,28p' "$0"; exit 0 ;;
    *) echo "smoke.sh: unknown arg $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$(dirname "$LOG")"
# Everything observable goes to the log; stdout mirrors it.
exec > >(tee -a "$LOG") 2>&1
echo "=== smoke.sh $(date -Is) image=$IMAGE deb=${DEB:-auto} appimage=${APPIMAGE:-none} repo=$REPO ==="

if [ -z "$DEB" ]; then
  DEB=$(ls -t target/release/bundle/deb/*.deb \
            apps/desktop/src-tauri/target/release/bundle/deb/*.deb 2>/dev/null | head -1)
fi
if [ -z "$DEB" ] || [ ! -f "$DEB" ]; then
  echo "SMOKE FAIL: no .deb found (build first or pass --deb PATH)"
  exit 1
fi
DEB_ABS=$(cd "$(dirname "$DEB")" && pwd)/$(basename "$DEB")
echo "deb: $DEB_ABS ($(stat -c%s "$DEB_ABS") bytes)"
PKG_NAME=$(dpkg-deb -f "$DEB_ABS" Package 2>/dev/null || true)
echo "package: ${PKG_NAME:-unknown}"

command -v docker >/dev/null || { echo "SMOKE FAIL: docker not on PATH"; exit 1; }
[ -f "$REPO/scripts/fetch-models.sh" ] && [ -f "$REPO/models/manifest.json" ] \
  || { echo "SMOKE FAIL: repo scripts/fetch-models.sh or models/manifest.json missing (mount source)"; exit 1; }

CN="inf-smoke-$$"
cleanup() {
  if [ "$KEEP_CONTAINER" -eq 0 ]; then docker rm -f "$CN" >/dev/null 2>&1 || true; fi
}
trap cleanup EXIT

# --- in-container script (runs as root; repo mounted ro at /work) ---
read -r -d '' IN_CONTAINER <<'EOS' || true
set -u
export DEBIAN_FRONTEND=noninteractive
export INF_MODELS_DIR=/tmp/inf-models
fail() { echo "SMOKE FAIL: $1"; exit 1; }

echo "--- apt update + install deb (+ curl/python3 for in-container fetch) ---"
apt-get update -qq || exit 1
apt-get install -y -qq curl python3 /tmp/pkg.deb || fail "deb install"
echo "installed OK"
dpkg -s "$(dpkg-deb -f /tmp/pkg.deb Package)" | grep -E '^(Package|Version|Status):' || true

echo "--- locate installed binaries; assert NO bundled models ---"
DESKTOP_BIN=""
for c in /usr/bin/Minerva /usr/bin/minerva /usr/bin/Inf-Pipeline /usr/bin/inf-pipeline /usr/bin/inf-desktop; do
  [ -x "$c" ] && DESKTOP_BIN="$c" && break
done
CLI_BIN=""
[ -x /usr/bin/inf ] && CLI_BIN=/usr/bin/inf
echo "desktop bin: ${DESKTOP_BIN:-none}  cli bin: ${CLI_BIN:-none}"
[ -n "$DESKTOP_BIN" ] || fail "no desktop binary installed"
[ -n "$CLI_BIN" ] || fail "no /usr/bin/inf in package (CLI sidecar is required)"

PACKAGED_MANIFEST=$(find /usr/share /usr/lib -name manifest.json \
  \( -path '*Minerva*' -o -path '*minerva*' -o -path '*Inf-Pipeline*' -o -path '*inf-pipeline*' -o -path '*inf-desktop*' \) \
  2>/dev/null | head -1)
echo "packaged manifest: ${PACKAGED_MANIFEST:-none (acceptable only if dpkg-list check below also passes)}"

echo "--- acquire models inside container (repo fetch-models.sh, ro mount) ---"
unset INF_WORKSPACE_ROOT INF_CONFIG
bash /work/scripts/fetch-models.sh || fail "in-container fetch-models.sh"
MODELS_DIR=/tmp/inf-models
# fetch-models.sh downloads assets to INF_MODELS_DIR but does not copy the
# manifest there; the selftests read the manifest from the models dir.
cp /work/models/manifest.json "$MODELS_DIR/manifest.json"
# Strengthened app-only assertion (panel R2): the PACKAGE FILE LIST must
# carry no model payload anywhere — a manifest-only search false-passes a
# deb that ships .gguf files without manifest.json (any prefix).
PKG_NAME_NOW=$(dpkg-deb -f /tmp/pkg.deb Package)
if dpkg -L "$PKG_NAME_NOW" | grep -iE '\.(gguf|ggml)$|tokenizer\.json$'; then
  fail "deb package file list contains model payload (expected app-only)"
fi
echo "app-only assertion: no model payload in package file list"

# Clean-machine manifest discovery runs HOST-side in a second container
# WITHOUT the /work repo mount: the baked dev-checkout path (/work in
# container-built binaries) must not leak host models into the check.
echo "--- clean-machine manifest discovery: deferred to host second container ---"
[ -f "$MODELS_DIR/manifest.json" ] || fail "manifest.json not in $MODELS_DIR after copy"

echo "--- selftest (desktop; INF_MODELS_DIR override, verifies SHA-256 pins) ---"
env -u INF_WORKSPACE_ROOT -u INF_CONFIG INF_MODELS_DIR="$MODELS_DIR" \
  "$DESKTOP_BIN" --selftest || fail "desktop --selftest"

CHAT_MODEL="$MODELS_DIR/Qwen3.5-0.8B-Q4_K_M.gguf"
TOKENIZER="$MODELS_DIR/Qwen3.5-0.8B-tokenizer.json"

echo "--- selftest (cli; verify + tiny generation) ---"
env -u INF_WORKSPACE_ROOT -u INF_CONFIG \
  "$CLI_BIN" --selftest --models-dir "$MODELS_DIR" || fail "cli --selftest"
echo "--- headless chat (2 tokens, fetched layout) ---"
CHAT_OUT=$(env -u INF_WORKSPACE_ROOT -u INF_CONFIG \
  "$CLI_BIN" run --model "$CHAT_MODEL" --tokenizer "$TOKENIZER" \
    --prompt "Hello" --max-tokens 2 --seed 42 2>&1) || fail "headless chat"
echo "$CHAT_OUT"
echo "$CHAT_OUT" | grep -qE "generated [1-9][0-9]* tokens" || fail "headless chat generated 0 tokens"

echo "--- uninstall ---"
PKG=$(dpkg-deb -f /tmp/pkg.deb Package)
apt-get remove -y -qq "$PKG" || fail "apt remove"
if dpkg -s "$PKG" >/dev/null 2>&1 && dpkg -s "$PKG" | grep -q '^Status: install ok installed'; then
  fail "package still installed after remove"
fi
echo "uninstalled OK: $PKG"

if [ -n "${SMOKE_APPIMAGE:-}" ]; then
  echo "--- AppImage staged externally; container step skipped ---"
fi
echo "SMOKE PASS"
EOS

# Repo is bind-mounted read-only at /work so fetch-models.sh can read
# /work/models/manifest.json; its INF_MODELS_DIR=/tmp/inf-models keeps
# every write inside the container (host models/ tree untouched).
docker run -d --name "$CN" \
  -v "$DEB_ABS":/tmp/pkg.deb:ro \
  -v "$REPO":/work:ro "$IMAGE" sleep infinity >/dev/null \
  || { echo "SMOKE FAIL: container start"; exit 1; }

if ! docker exec "$CN" bash -c "$IN_CONTAINER"; then
  echo "SMOKE FAIL (container exit non-zero; log above)"
  exit 1
fi

# --- clean-machine manifest discovery (second container, NO repo mount) ---
# Proves the packaged manifest is found with no INF_* overrides and no
# dev checkout present: desktop --selftest must FAIL on missing weight
# files but MUST print the bundle entry ids (manifest parsed). A
# manifest-less app-only deb dead-ends the GUI downloader here.
echo "--- clean-machine manifest discovery (second container, deb only) ---"
CN2="${CN}-clean"
docker run -d --name "$CN2" -v "$DEB_ABS":/tmp/pkg.deb:ro "$IMAGE" sleep infinity >/dev/null \
  || { echo "SMOKE FAIL: clean container start"; exit 1; }
docker exec "$CN2" bash -c '
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq && apt-get install -y -qq /tmp/pkg.deb >/dev/null 2>&1 || { echo "SMOKE FAIL: clean-container deb install"; exit 1; }
  BIN=""
  for c in /usr/bin/Minerva /usr/bin/minerva /usr/bin/Inf-Pipeline /usr/bin/inf-pipeline /usr/bin/inf-desktop; do
    [ -x "$c" ] && BIN="$c" && break
  done
  [ -n "$BIN" ] || { echo "SMOKE FAIL: no desktop binary in clean container"; exit 1; }
  echo "clean desktop bin: $BIN"
  if OUT=$(env -u INF_MODELS_DIR -u INF_WORKSPACE_ROOT -u INF_CONFIG "$BIN" --selftest 2>&1); then
    echo "SMOKE FAIL: desktop --selftest without models unexpectedly passed"; exit 1
  fi
  echo "$OUT" | head -8
  echo "$OUT" | grep -q "qwen3.5-0.8b-chat" || { echo "SMOKE FAIL: packaged manifest not discovered without override (in-app download dead end)"; exit 1; }
  echo "clean-machine manifest discovery OK"
' || { docker rm -f "$CN2" >/dev/null 2>&1; echo "SMOKE FAIL: clean-machine manifest discovery"; exit 1; }
docker rm -f "$CN2" >/dev/null 2>&1 || true

# --- optional AppImage extract+selftest on the host (needs the file only) ---
# App-only AppImages ship no models, so point INF_MODELS_DIR at the host
# repo models/ (unix env is inherited by the extracted binary process;
# for a Windows binary under wine set vars likewise pass through).
if [ -n "$APPIMAGE" ]; then
  echo "--- AppImage: $APPIMAGE ---"
  [ -f "$APPIMAGE" ] || { echo "SMOKE FAIL: AppImage not found: $APPIMAGE"; exit 1; }
  if [ ! -f "$REPO/models/manifest.json" ]; then
    echo "SMOKE FAIL: $REPO/models/manifest.json missing for AppImage selftest models"
    exit 1
  fi
  AI_DIR=$(mktemp -d /var/tmp/opencode/p9-appimage.XXXXXX)
  (cd "$AI_DIR" && "$(cd "$(dirname "$APPIMAGE")" && pwd)/$(basename "$APPIMAGE")" --appimage-extract >/dev/null 2>&1) \
    || { echo "SMOKE FAIL: AppImage extract"; exit 1; }
  AI_BIN=$(find "$AI_DIR/squashfs-root" -maxdepth 3 -type f \( -name 'Minerva' -o -name 'minerva' -o -name 'Inf-Pipeline' -o -name 'inf-pipeline' -o -name 'inf-desktop' \) 2>/dev/null | head -1)
  echo "appimage binary: ${AI_BIN:-none}"
  [ -n "$AI_BIN" ] || { echo "SMOKE FAIL: AppImage binary not found after extract"; exit 1; }
  INF_MODELS_DIR="$REPO/models" "$AI_BIN" --selftest || { echo "SMOKE FAIL: AppImage --selftest"; exit 1; }
  echo "AppImage selftest OK"
  rm -rf "$AI_DIR"
fi

echo "=== SMOKE PASS (log: $LOG) ==="
exit 0
