#!/usr/bin/env bash
# Portable-mode smoke (P8 gate): a config.toml beside the binary wins over
# the per-user config home, verified from a different working directory.
# Uses the `inf` CLI binary copied into a temp "portable" folder.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

cargo build -p inf-cli 2>&1 | tail -2
BIN_SRC="$ROOT/target/debug/inf"
test -x "$BIN_SRC" || { echo "FAIL: $BIN_SRC not built"; exit 1; }

WORK="$(mktemp -d /var/tmp/opencode/p8-portable.XXXXXX)"
PORTABLE="$WORK/portable"
OTHER_CWD="$WORK/elsewhere"
mkdir -p "$PORTABLE" "$OTHER_CWD" "$WORK/xdg/inf-pipeline"

cp "$BIN_SRC" "$PORTABLE/inf"
# Portable config beside the binary: marker theme + sampling temperature.
cat > "$PORTABLE/config.toml" <<'EOF'
schema_version = 1
[engine]
backend = "auto"
threads = 0
context_size = 8192
kv_cache = "f16"
mtp = false
seed = 42
[models]
default = "qwen3.5-0.8b-chat"
models_dir = "models"
[sampling]
temperature = 0.42
top_p = 0.9
top_k = 40
min_p = 0.05
repetition_penalty = 1.05
max_tokens = 1024
[chat]
system_prompt = "You are a helpful assistant."
thinking = false
citations = true
stream = true
[personas]
dir = "personas"
default = "default"
[rag]
enabled = true
chunk_tokens = 384
chunk_overlap = 48
contextual_prefixes = true
query_rewrites = 2
top_k = 8
candidates = 40
rrf_k = 60
mmr_lambda = 0.7
rerank = "auto"
agentic_retry = false
[rerank]
model = "auto"
top_n = 40
[ui]
theme = "light"
accent = "violet"
density = "comfortable"
font_size = 14
code_theme = "github-dark"
reduce_motion = false
sidebar = "expanded"
dev_mode = false
[ui.keybindings]
"chat.new" = "Ctrl+N"
[server]
enabled = false
bind = "127.0.0.1"
port = 8765
auth_token = ""
[updates]
channel = "stable"
auto_check = false
[privacy]
telemetry = false
log_level = "info"
EOF
# Decoy per-user config that must NOT win.
printf 'schema_version = 1\n[ui]\ntheme = "dark"\n' > "$WORK/xdg/inf-pipeline/config.toml"

echo "== run from a different working directory, no --file =="
OUT="$(cd "$OTHER_CWD" && XDG_CONFIG_HOME="$WORK/xdg" env -u INF_CONFIG "$PORTABLE/inf" config validate 2>&1)"
echo "$OUT"
case "$OUT" in
  *"$PORTABLE/config.toml"*) echo "PASS: exe-adjacent portable config resolved" ;;
  *) echo "FAIL: portable config not resolved (output above)"; exit 1 ;;
esac

echo "== effective values come from the portable file =="
TEMP_OUT="$(cd "$OTHER_CWD" && XDG_CONFIG_HOME="$WORK/xdg" env -u INF_CONFIG "$PORTABLE/inf" config get sampling.temperature 2>&1)"
echo "sampling.temperature=$TEMP_OUT (expect 0.42)"
[ "$TEMP_OUT" = "0.42" ] || { echo "FAIL: portable values not effective"; exit 1; }
THEME_OUT="$(cd "$OTHER_CWD" && XDG_CONFIG_HOME="$WORK/xdg" env -u INF_CONFIG "$PORTABLE/inf" config get ui.theme 2>&1)"
echo "ui.theme=$THEME_OUT (expect \"light\" from portable, not decoy dark)"
[ "$THEME_OUT" = '"light"' ] || { echo "FAIL: theme mismatch"; exit 1; }

echo "PORTABLE SMOKE PASS (workdir $WORK)"
