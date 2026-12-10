#!/usr/bin/env bash
# api-smoke.sh — real-model smoke for inf-server (P5).
#
# Boots the release binary against a local GGUF, then checks:
#   1. curl: /health, /v1/models, one non-streaming chat completion
#      (bodies saved and json-parsed by python);
#   2. a python client: streaming chat + embeddings via the real
#      OpenAI SDK when importable (CLIENT_MODE=sdk:<version>), else a
#      stdlib-only fallback (CLIENT_MODE=stdlib), plus /v1/models;
#   3. cancellation: abort a 512-token stream after its first chunk,
#      then poll a 1-token chat until the concurrency permit reports
#      free again. All 3 attempts must be < 100 ms.
# Python pick order: $INF_SMOKE_PYTHON, else the smoke venv at
# /var/tmp/opencode/p5/smoke-venv if `import openai` works there,
# else python3.
set -euo pipefail

MODEL="${INF_SMOKE_MODEL:-models/Qwen3-0.6B-Q4_K_M.gguf}"
TOKENIZER="${INF_SMOKE_TOKENIZER:-models/Qwen3-0.6B-tokenizer.json}"
PORT="${INF_SMOKE_PORT:-18765}"
BASE="http://127.0.0.1:$PORT"

command -v curl >/dev/null 2>&1 || {
  echo "api-smoke: FAIL curl is required but not found in PATH" >&2
  exit 1
}

asset_id_for() {
  # Print the manifest asset id whose `file` matches basename $1 (or empty).
  python3 - "$1" <<'PY'
import json
import os
import sys

target = os.path.basename(sys.argv[1])
try:
    with open("models/manifest.json", encoding="utf-8") as fh:
        data = json.load(fh)
except Exception:
    sys.exit(0)
for group in ("models", "optional"):
    for entry in data.get(group, []):
        if entry.get("file") == target:
            print(entry["id"])
            sys.exit(0)
PY
}

if [[ ! -f "$MODEL" || ! -f "$TOKENIZER" ]]; then
  echo "api-smoke: missing model or tokenizer files:" >&2
  echo "  MODEL=$MODEL TOKENIZER=$TOKENIZER" >&2
  model_asset=""
  tokenizer_asset=""
  if [[ ! -f "$MODEL" ]]; then
    model_asset="$(asset_id_for "$MODEL")"
    if [[ -n "$model_asset" ]]; then
      echo "Fetch the model with: scripts/fetch-models.sh --only $model_asset" >&2
    fi
  fi
  if [[ ! -f "$TOKENIZER" ]]; then
    tokenizer_asset="$(asset_id_for "$TOKENIZER")"
    if [[ -n "$tokenizer_asset" ]]; then
      echo "Fetch the tokenizer with: scripts/fetch-models.sh --only $tokenizer_asset" >&2
    fi
  fi
  if [[ -z "$model_asset" && -z "$tokenizer_asset" ]]; then
    echo "Fetch assets with: scripts/fetch-models.sh --list (then --only <id>)" >&2
  fi
  exit 2
fi

if curl -sf --max-time 3 "$BASE/health" >/dev/null 2>&1; then
  echo "api-smoke: FAIL $BASE/health already responds before startup;" >&2
  echo "  a stale server is likely running on port $PORT. Stop it or set INF_SMOKE_PORT." >&2
  exit 2
fi

pick_python() {
  if [[ -n "${INF_SMOKE_PYTHON:-}" ]]; then
    printf '%s' "$INF_SMOKE_PYTHON"
    return
  fi
  local venv_py="/var/tmp/opencode/p5/smoke-venv/bin/python"
  if [[ -x "$venv_py" ]] && "$venv_py" -c 'import openai' >/dev/null 2>&1; then
    printf '%s' "$venv_py"
    return
  fi
  printf 'python3'
}
PY="$(pick_python)"
echo "api-smoke: python=$PY"

cargo build --release -p inf-server

TMPD="$(mktemp -d)"
BIN="target/release/inf-server"
"$BIN" --model "$MODEL" --tokenizer "$TOKENIZER" --port "$PORT" &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true; rm -rf "$TMPD"' EXIT

echo "api-smoke: polling /health on port $PORT (<=120s)..."
BASE="$BASE" "$PY" - <<'PY'
import json, os, sys, time, urllib.request

base = os.environ["BASE"]
deadline = time.time() + 120
last_err = None
while time.time() < deadline:
    try:
        with urllib.request.urlopen(base + "/health", timeout=5) as r:
            body = json.loads(r.read().decode())
        if body.get("status") == "ok":
            print(f"PASS health: {body}")
            break
        last_err = body
    except Exception as e:  # server still loading the model
        last_err = e
    time.sleep(1)
else:
    print(f"FAIL health never became ok: {last_err}", file=sys.stderr)
    sys.exit(1)
PY

model_stem="$(basename "$MODEL")"
MODEL_ID="${model_stem%.*}"

echo "api-smoke: curl checks..."
curl -sf --max-time 30 "$BASE/health" -o "$TMPD/health.json" || {
  echo "FAIL curl /health" >&2; exit 1;
}
curl -sf --max-time 30 "$BASE/v1/models" -o "$TMPD/models.json" || {
  echo "FAIL curl /v1/models" >&2; exit 1;
}
curl -sf --max-time 120 -X POST "$BASE/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL_ID\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":16}" \
  -o "$TMPD/chat.json" || {
  echo "FAIL curl chat completion" >&2; exit 1;
}
"$PY" - "$TMPD" "$MODEL_ID" <<'PY'
import json
import os
import sys

tmpd, model_id = sys.argv[1], sys.argv[2]

def load(name):
    with open(os.path.join(tmpd, name), encoding="utf-8") as fh:
        return json.load(fh)

def fail(msg):
    print(f"FAIL curl check: {msg}", file=sys.stderr)
    sys.exit(1)

health = load("health.json")
if health.get("status") != "ok":
    fail(f"/health body {health}")
print(f"PASS curl health: {health}")

models = load("models.json")
ids = [m.get("id") for m in models.get("data", [])]
if model_id not in ids:
    fail(f"/v1/models {ids} does not contain {model_id!r}")
print(f"PASS curl models: {ids}")

chat = load("chat.json")
choices = chat.get("choices") or []
if not choices or not isinstance((choices[0].get("message") or {}).get("content"), str):
    fail(f"chat completion body {chat}")
print(f"PASS curl chat: finish={choices[0].get('finish_reason')} content={choices[0]['message']['content'][:40]!r}")
PY

MODEL="$MODEL" BASE="$BASE" "$PY" - <<'PY'
import http.client
import json
import os
import socket
import sys
import time
import urllib.request

base = os.environ["BASE"]
model_path = os.environ["MODEL"]
model_id = os.path.splitext(os.path.basename(model_path))[0]


def fail(msg):
    print(f"FAIL {msg}", file=sys.stderr)
    sys.exit(1)


try:
    import openai

    sdk = openai
except Exception:
    sdk = None

if sdk is not None:
    print(f"CLIENT_MODE=sdk:{sdk.__version__}", flush=True)
else:
    print("CLIENT_MODE=stdlib", flush=True)

messages = [{"role": "user", "content": "Say hello in three words."}]

if sdk is not None:
    # (1) SDK streaming chat: concatenate deltas, assert non-empty text.
    client = sdk.OpenAI(base_url=base + "/v1", api_key="inf-server-smoke", timeout=180.0)
    parts, finish = [], None
    stream = client.chat.completions.create(
        model=model_id, messages=messages, max_tokens=32, stream=True
    )
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta.content
        if delta:
            parts.append(delta)
        if chunk.choices[0].finish_reason:
            finish = chunk.choices[0].finish_reason
    text = "".join(parts)
    if not text.strip():
        fail("SDK streaming chat produced no text")
    print(f"PASS sdk streaming chat: finish={finish} text={text.strip()[:60]!r}")

    # (2) SDK embeddings.
    emb = client.embeddings.create(model=model_id, input="hello")
    dims = len(emb.data[0].embedding) if emb.data else 0
    if dims == 0:
        fail("SDK embeddings response has no vector")
    print(f"PASS sdk embeddings: dims={dims}")
else:
    # (1) Stdlib streaming chat: non-empty text and a terminating [DONE].
    chat = {
        "model": model_id,
        "messages": messages,
        "max_tokens": 32,
        "stream": True,
    }
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(chat).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    text_parts, saw_done, finish = [], False, None
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw in resp:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                saw_done = True
                break
            chunk = json.loads(data)
            delta = chunk["choices"][0].get("delta") or {}
            if delta.get("content"):
                text_parts.append(delta["content"])
            if chunk["choices"][0].get("finish_reason"):
                finish = chunk["choices"][0]["finish_reason"]
    text = "".join(text_parts)
    if not saw_done:
        fail("streaming chat ended without [DONE]")
    if not text.strip():
        fail("streaming chat produced no text")
    print(f"PASS streaming chat: finish={finish} text={text.strip()[:60]!r}")

    # (2) Stdlib embeddings.
    req = urllib.request.Request(
        base + "/v1/embeddings",
        data=json.dumps({"model": model_id, "input": "hello"}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        emb = json.loads(r.read().decode())
    rows = emb.get("data") or []
    if not rows or not rows[0].get("embedding"):
        fail(f"embeddings response has no vector: {emb}")
    print(f"PASS embeddings: dims={len(rows[0]['embedding'])}")

# (3) /v1/models contains the served id.
with urllib.request.urlopen(base + "/v1/models", timeout=30) as r:
    models = json.loads(r.read().decode())
ids = [m.get("id") for m in models.get("data", [])]
if model_id not in ids:
    fail(f"/v1/models {ids} does not contain {model_id!r}")
print(f"PASS models: {ids}")

# (4) Cancellation probe, 3 attempts: abort a long stream after its first
# chunk, then poll a 1-token streaming chat until it stops returning 429;
# measure from abort to the first non-429 response headers. Every attempt
# must be < 100 ms (no best-of).
probe = json.dumps({
    "model": model_id,
    "messages": [{"role": "user", "content": "Count upwards, slowly and at length."}],
    "max_tokens": 512,
    "stream": True,
}).encode()
host = base.split("//", 1)[1]
host, port_s = host.rsplit(":", 1)
port = int(port_s)

measured = []
for attempt in range(1, 4):
    sock = socket.create_connection((host, port), timeout=30)
    request = (
        b"POST /v1/chat/completions HTTP/1.1\r\n"
        + f"Host: {host}\r\nContent-Type: application/json\r\n"
          f"Content-Length: {len(probe)}\r\nConnection: close\r\n\r\n".encode()
        + probe
    )
    sock.sendall(request)
    buf = b""
    sock.settimeout(60)
    while b"data:" not in buf:
        chunk = sock.recv(4096)
        if not chunk:
            break
        buf += chunk
    if b"data:" not in buf:
        sock.close()
        fail(f"cancel probe attempt {attempt}: aborted stream never produced a chunk: {buf[:200]!r}")
    start = time.monotonic()
    sock.close()
    elapsed_ms = None
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        conn = http.client.HTTPConnection(host, port, timeout=10)
        try:
            conn.request(
                "POST", "/v1/chat/completions",
                body=json.dumps({
                    "model": model_id,
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 1,
                    "stream": True,
                }),
                headers={"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            if resp.status != 429:
                elapsed_ms = (time.monotonic() - start) * 1000
                # Drain the 1-token stream to completion so its generation
                # (and permit) fully settles before the next attempt.
                try:
                    resp.read()
                except Exception:
                    pass
                break
        finally:
            conn.close()
        time.sleep(0.005)
    if elapsed_ms is None:
        fail(f"cancel probe attempt {attempt}: permit never freed within 30s")
    measured.append(elapsed_ms)
    print(f"cancel probe attempt {attempt}: {elapsed_ms:.1f} ms")

if any(ms >= 100 for ms in measured):
    fail(f"cancel latency too high: {[round(ms, 1) for ms in measured]} ms (every attempt must be <100 ms)")
print(f"PASS cancellation: all attempts {[round(ms, 1) for ms in measured]} ms (<100 ms)")

print("PASS api-smoke: all checks succeeded")
PY

echo "PASS api-smoke.sh"
