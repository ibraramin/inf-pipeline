#!/usr/bin/env bash
# Record the criterion decode baseline that scripts/perf-check.sh compares
# against. The committed file is machine-specific evidence: it records the host,
# commit, criterion arguments and thread count so a regression threshold is never
# applied across different hardware or bench settings without noticing.
#
# Usage: scripts/bench-baseline.sh
# Env:   BASELINE (default benchmarks/criterion-baseline.json), THREADS (16),
#        CRITERION_ARGS (criterion args for the bench binary, default --quick),
#        LOG (default /var/tmp/opencode/bench-baseline.txt)
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

BASELINE="${BASELINE:-benchmarks/criterion-baseline.json}"
THREADS="${THREADS:-16}"
CRITERION_ARGS="${CRITERION_ARGS:---quick}"
LOG="${LOG:-/var/tmp/opencode/bench-baseline.txt}"

export INF_THREADS="$THREADS"
mkdir -p "$(dirname "$BASELINE")" "$(dirname "$LOG")"

# Delete previous estimates so a filtered run cannot bake ghost cases in.
python3 -c "import shutil; shutil.rmtree('target/criterion/decode_matvec', ignore_errors=True)"

echo "bench-baseline: criterion decode benches, $THREADS threads, args: $CRITERION_ARGS"
# shellcheck disable=SC2086
cargo bench -p inf-engine --bench decode -- $CRITERION_ARGS >"$LOG" 2>&1 \
  || { tail -40 "$LOG"; exit 1; }

python3 - "$BASELINE" "$THREADS" "$CRITERION_ARGS" <<'PY' 2>&1 | tee -a "$LOG"
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

baseline_path = Path(sys.argv[1])
threads = int(sys.argv[2])
criterion_args = sys.argv[3]

# Keep in sync with crates/engine/benches/decode.rs.
SHAPES = [
    "q4k_3072x1024",
    "q6k_1024x3072",
    "q8_0_3072x1024",
    "q4k_1024x3072",
    "q5k_3072x1024",
    "q4_0_1024x3072",
]
EXPECTED = {f"{group}/{name}" for group in ("fused", "dequant_f32") for name in SHAPES}

root = Path("target/criterion/decode_matvec")
cases = {}
for path in sorted(root.glob("*/*/new/estimates.json")):
    parts = path.relative_to(root).parts
    name = "/".join(parts[:-2])
    data = json.loads(path.read_text())
    cases[name] = {"median_ns": data["median"]["point_estimate"]}
missing = sorted(EXPECTED - set(cases))
unexpected = sorted(set(cases) - EXPECTED)
if missing or unexpected:
    sys.exit(
        f"bench-baseline: result set mismatch; missing={missing}, unexpected={unexpected} "
        "(update this script and perf-check.sh with decode.rs)"
    )

cpu = "unknown"
try:
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            cpu = line.split(":", 1)[1].strip()
            break
except OSError:
    cpu = platform.processor()

commit = subprocess.check_output(
    ["git", "rev-parse", "--short", "HEAD"], text=True
).strip()
dirty = bool(subprocess.run(
    ["git", "status", "--porcelain"], check=True, capture_output=True, text=True
).stdout.strip())
ratios = {
    name.split("/", 1)[1]: cases[f"dequant_f32/{name.split('/', 1)[1]}"]["median_ns"]
    / cases[f"fused/{name.split('/', 1)[1]}"]["median_ns"]
    for name in cases
    if name.startswith("fused/")
}
payload = {
    "schema_version": 1,
    "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "commit": commit + (" (dirty tree)" if dirty else ""),
    "host": {"cpu": cpu, "threads": threads, "os": platform.platform()},
    "criterion_args": criterion_args,
    "command": (
        f"cargo bench -p inf-engine --bench decode -- {criterion_args} "
        f"(INF_THREADS={threads})"
    ),
    "cases": cases,
    "ratios": {shape: round(ratio, 4) for shape, ratio in sorted(ratios.items())},
}
baseline_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
print(f"bench-baseline: wrote {baseline_path} ({len(cases)} cases)")
for name, entry in sorted(cases.items()):
    print(f"  {name}: {entry['median_ns'] / 1e3:.1f} us")
for shape, ratio in sorted(ratios.items()):
    print(f"  ratio {shape}: {ratio:.2f}x (dequant/fused)")
PY
