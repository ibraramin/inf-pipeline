#!/usr/bin/env bash
# Build the app-only Linux installers (.deb + AppImage; models no longer
# bundled — tauri.conf bundle.resources is [], users fetch models in-app
# after install, so no fetch-models/stage-bundle-models step is needed
# here) inside a clean ubuntu:22.04 container so the artifacts carry the
# glibc 2.35 floor (ADR 0006).
# Host-built binaries link the HOST glibc (e.g. 2.39+) and fail to start on
# Ubuntu 22.04 — scripts/smoke.sh caught exactly that. CI (release.yml)
# runs these same steps natively on an ubuntu-22.04 runner.
#
# Usage: scripts/build-ubuntu2204.sh [--bundles deb,appimage] [--keep-cache]
# Artifacts land in /var/tmp/opencode/p9/bundle2204/ (host-visible copy).
# A named docker volume caches cargo/rustup/node downloads between runs.
# Exit 0 only if tauri build finishes and both bundle files are collected.
set -u

BUNDLES="deb,appimage"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${INF_BUNDLE_OUT:-/var/tmp/opencode/p9/bundle2204}"
VOLUME="${INF_BUILD_VOLUME:-inf-p9-cache}"

while [ $# -gt 0 ]; do
  case "$1" in
    --bundles) BUNDLES="$2"; shift 2 ;;
    *) echo "build-ubuntu2204: unknown arg $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$OUT"
# Clear stale artifacts so an empty collection can never masquerade as a
# fresh build via last run's leftovers (panel R1/R2).
rm -f "$OUT"/*.deb "$OUT"/*.AppImage
echo "=== build-ubuntu2204 bundles=$BUNDLES out=$OUT $(date -Is) ==="

docker run --rm \
  -v "$ROOT":/work \
  -v "$VOLUME":/root/cache \
  -v "$OUT":/out \
  -e "HOST_UID=$(id -u)" -e "HOST_GID=$(id -g)" \
  -e "BUNDLES=$BUNDLES" \
  ubuntu:22.04 bash -euo pipefail -c '
    export DEBIAN_FRONTEND=noninteractive
    export CARGO_HOME=/root/cache/.cargo
    export RUSTUP_HOME=/root/cache/.rustup
    export CARGO_TARGET_DIR=/root/cache/target
    export PATH="$CARGO_HOME/bin:/opt/node/bin:$PATH"

    if ! dpkg -s libwebkit2gtk-4.1-dev >/dev/null 2>&1; then
      apt-get update -qq
      apt-get install -y -qq ca-certificates curl wget file build-essential \
        libwebkit2gtk-4.1-dev libgtk-3-dev libayatana-appindicator3-dev \
        librsvg2-dev libxdo-dev libssl-dev patchelf fakeroot python3 git xz-utils
    fi

    if ! command -v cargo >/dev/null 2>&1; then
      curl --proto "=https" --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
    fi
    rustc --version; cargo --version

    if ! command -v node >/dev/null 2>&1; then
      NODE_VER=v20.19.5
      curl -fsSL "https://nodejs.org/dist/${NODE_VER}/node-${NODE_VER}-linux-x64.tar.xz" -o /tmp/node.tar.xz
      mkdir -p /opt/node && tar -xJf /tmp/node.tar.xz -C /opt/node --strip-components=1
    fi
    node --version; npm --version

    cd /work
    # Sidecar must be the container-built (glibc 2.35) inf binary. With
    # CARGO_TARGET_DIR set it lands in the cache volume — NEVER copy from
    # /work/target (that is the stale host-built binary, GLIBC_2.44).
    cargo build --release -p inf-cli
    cp "$CARGO_TARGET_DIR/release/inf" apps/desktop/src-tauri/binaries/inf-x86_64-unknown-linux-gnu
    chmod +x apps/desktop/src-tauri/binaries/inf-x86_64-unknown-linux-gnu

    cd /work
    # Ship only the manifest as a resource (app-only installers): the
    # in-app downloader needs its URLs/pins on a clean machine.
    mkdir -p apps/desktop/src-tauri/resources/models
    cp models/manifest.json apps/desktop/src-tauri/resources/models/manifest.json

    cd /work/apps/desktop
    npm ci --no-audit --no-fund
    ./node_modules/.bin/tauri build --bundles "$BUNDLES"

    mkdir -p /out
    # Only the container build bundle output counts — never the host
    # src-tauri/target tree, whose stale bundles masked failures before.
    cp -v "$CARGO_TARGET_DIR"/release/bundle/deb/*.deb /out/ 2>/dev/null || true
    cp -v "$CARGO_TARGET_DIR"/release/bundle/appimage/*.AppImage /out/ 2>/dev/null || true
    ls -lh /out/

    # Leave host-usable ownership on tree files the container rewrote.
    chown -R "$HOST_UID:$HOST_GID" /work/apps/desktop/src-tauri/binaries /work/apps/desktop/node_modules /work/apps/desktop/dist 2>/dev/null || true
  '

STATUS=$?
ls -lh "$OUT" || true
if [ $STATUS -ne 0 ]; then
  echo "BUILD FAIL (container exit $STATUS)"
  exit 1
fi
# Container status alone is not proof: required bundles must be present.
case ",$BUNDLES," in
  *,deb,*) [ -n "$(ls "$OUT"/*.deb 2>/dev/null)" ] || { echo "BUILD FAIL: no .deb in $OUT"; exit 1; } ;;
esac
case ",$BUNDLES," in
  *,appimage,*) [ -n "$(ls "$OUT"/*.AppImage 2>/dev/null)" ] || { echo "BUILD FAIL: no .AppImage in $OUT"; exit 1; } ;;
esac
echo "BUILD OK: $OUT"
exit 0
