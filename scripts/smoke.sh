#!/usr/bin/env bash
# P9 clean-install smoke gate (ADR 0006 guardrail).
#
# Proves, in a clean ubuntu:22.04 container with NO dev checkout and NO
# INF_* env overrides:
#   1. the .deb installs (apt, resolving declared deps e.g. webkit2gtk-4.1)
#   2. the installed binaries pass --selftest (bundled-model SHA-256
#      verification against the packaged manifest)
#   3. a headless chat runs from the packaged model layout (2 tokens)
#   4. the package uninstalls cleanly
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

while [ $# -gt 0 ]; do
  case "$1" in
    --deb) DEB="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --appimage) APPIMAGE="$2"; shift 2 ;;
    --keep) KEEP_CONTAINER=1; shift ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "smoke.sh: unknown arg $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$(dirname "$LOG")"
# Everything observable goes to the log; stdout mirrors it.
exec > >(tee -a "$LOG") 2>&1
echo "=== smoke.sh $(date -Is) image=$IMAGE deb=${DEB:-auto} appimage=${APPIMAGE:-none} ==="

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

CN="inf-smoke-$$"
cleanup() {
  if [ "$KEEP_CONTAINER" -eq 0 ]; then docker rm -f "$CN" >/dev/null 2>&1 || true; fi
}
trap cleanup EXIT

# --- in-container script (runs as root, no INF_* overrides set) ---
read -r -d '' IN_CONTAINER <<'EOS' || true
set -u
export DEBIAN_FRONTEND=noninteractive
fail() { echo "SMOKE FAIL: $1"; exit 1; }

echo "--- apt update + install deb ---"
apt-get update -qq || exit 1
apt-get install -y -qq /tmp/pkg.deb || fail "deb install"
echo "installed OK"
dpkg -s "$(dpkg-deb -f /tmp/pkg.deb Package)" | grep -E '^(Package|Version|Status):' || true

echo "--- locate installed binaries + packaged models ---"
DESKTOP_BIN=""
for c in /usr/bin/Inf-Pipeline /usr/bin/inf-pipeline /usr/bin/inf-desktop; do
  [ -x "$c" ] && DESKTOP_BIN="$c" && break
done
CLI_BIN=""
[ -x /usr/bin/inf ] && CLI_BIN=/usr/bin/inf
echo "desktop bin: ${DESKTOP_BIN:-none}  cli bin: ${CLI_BIN:-none}"
[ -n "$DESKTOP_BIN" ] || fail "no desktop binary installed"

MODELS_DIR=""
for d in /usr/lib/Inf-Pipeline/resources/models /usr/share/inf-pipeline/models \
         /usr/lib/inf-pipeline/resources/models \
         /usr/lib/Inf-Pipeline/resources /usr/share/Inf-Pipeline/models; do
  [ -f "$d/manifest.json" ] && MODELS_DIR="$d" && break
done
[ -n "$MODELS_DIR" ] || MODELS_DIR=$(find /usr/share /usr/lib -name manifest.json -path '*inf*' 2>/dev/null | head -1 | xargs -r dirname)
echo "models dir: ${MODELS_DIR:-none}"
[ -n "$MODELS_DIR" ] || fail "packaged manifest.json not found"

echo "--- selftest (desktop; verifies bundled SHA-256 pins) ---"
env -u INF_MODELS_DIR -u INF_WORKSPACE_ROOT -u INF_CONFIG \
  "$DESKTOP_BIN" --selftest || fail "desktop --selftest"

CHAT_MODEL="$MODELS_DIR/Qwen3.5-0.8B-Q4_K_M.gguf"
TOKENIZER="$MODELS_DIR/Qwen3.5-0.8B-tokenizer.json"

echo "--- selftest (cli; verify + tiny generation) ---"
[ -n "$CLI_BIN" ] || fail "no /usr/bin/inf in package (CLI sidecar is required)"
env -u INF_MODELS_DIR -u INF_WORKSPACE_ROOT -u INF_CONFIG \
  "$CLI_BIN" --selftest --models-dir "$MODELS_DIR" || fail "cli --selftest"
echo "--- headless chat (2 tokens, packaged layout) ---"
CHAT_OUT=$(env -u INF_MODELS_DIR -u INF_WORKSPACE_ROOT -u INF_CONFIG \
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

docker run -d --name "$CN" -v "$DEB_ABS":/tmp/pkg.deb:ro "$IMAGE" sleep infinity >/dev/null \
  || { echo "SMOKE FAIL: container start"; exit 1; }

if ! docker exec "$CN" bash -c "$IN_CONTAINER"; then
  echo "SMOKE FAIL (container exit non-zero; log above)"
  exit 1
fi

# --- optional AppImage extract+selftest on the host (needs the file only) ---
if [ -n "$APPIMAGE" ]; then
  echo "--- AppImage: $APPIMAGE ---"
  [ -f "$APPIMAGE" ] || { echo "SMOKE FAIL: AppImage not found: $APPIMAGE"; exit 1; }
  AI_DIR=$(mktemp -d /var/tmp/opencode/p9-appimage.XXXXXX)
  (cd "$AI_DIR" && "$(cd "$(dirname "$APPIMAGE")" && pwd)/$(basename "$APPIMAGE")" --appimage-extract >/dev/null 2>&1) \
    || { echo "SMOKE FAIL: AppImage extract"; exit 1; }
  AI_BIN=$(find "$AI_DIR/squashfs-root" -maxdepth 3 -type f \( -name 'Inf-Pipeline' -o -name 'inf-pipeline' -o -name 'inf-desktop' \) 2>/dev/null | head -1)
  echo "appimage binary: ${AI_BIN:-none}"
  [ -n "$AI_BIN" ] || { echo "SMOKE FAIL: AppImage binary not found after extract"; exit 1; }
  "$AI_BIN" --selftest || { echo "SMOKE FAIL: AppImage --selftest"; exit 1; }
  echo "AppImage selftest OK"
  rm -rf "$AI_DIR"
fi

echo "=== SMOKE PASS (log: $LOG) ==="
exit 0
