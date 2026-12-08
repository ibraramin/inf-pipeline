#!/usr/bin/env bash
# Perf-regression tripwire: rerun the criterion decode benches and fail when a
# fused-vs-dequant ratio drops more than TOLERANCE below the committed baseline.
#
# The gate compares the fused/dequant ratio, not absolute time, because a
# machine-wide slowdown moves both paths. Even so, the loaded dev laptop swings
# unchanged ratios by up to ~49% between runs (recorded in
# /var/tmp/opencode/perf-check.txt and the s7-prefetch-ab logs), so the default
# tolerance is 50%: this is a catastrophic-regression detector (dispatch
# disabled, scalar fallback, wrong kernel). The precise ratio floors are
# enforced in-process by crates/engine/tests/kernel_gate.rs, which is immune to
# cross-run load drift and is what CI runs.
#
# The baseline is host-specific: benchmarks/criterion-baseline.json records the
# CPU, thread count and criterion arguments. This gate refuses to run when those
# do not match (override with ALLOW_HOST_MISMATCH=1), deletes previous criterion
# estimates so stale results cannot satisfy the case check, asserts the exact
# expected case set, and persists its decision table.
#
# Absolute-time comparisons on shared CI runners are meaningless; CI enforces the
# machine-independent kernel ratio gate instead (see ci.yml).
#
# Usage: scripts/perf-check.sh
# Env:   BASELINE THREADS TOLERANCE CRITERION_ARGS CRITERION_LOG LOG
#        ALLOW_HOST_MISMATCH
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

BASELINE="${BASELINE:-benchmarks/criterion-baseline.json}"
THREADS="${THREADS:-16}"
TOLERANCE="${TOLERANCE:-0.5}"
CRITERION_ARGS="${CRITERION_ARGS:-}"
LOG="${LOG:-/var/tmp/opencode/perf-check.txt}"
ALLOW_HOST_MISMATCH="${ALLOW_HOST_MISMATCH:-0}"

[ -f "$BASELINE" ] || { echo "perf-check: missing baseline $BASELINE (run scripts/bench-baseline.sh)" >&2; exit 1; }
mkdir -p "$(dirname "$LOG")"

# Start from a clean estimate tree: a filtered/stale run must not pass the
# missing-case check below.
python3 -c "import shutil; shutil.rmtree('target/criterion/decode_matvec', ignore_errors=True)"

# Compare like-for-like: default to the criterion arguments the baseline used.
if [ -z "$CRITERION_ARGS" ]; then
  CRITERION_ARGS="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('criterion_args',''))" "$BASELINE")"
fi
CRITERION_LOG="${CRITERION_LOG:-${LOG%.txt}-criterion.txt}"

export INF_THREADS="$THREADS"
echo "perf-check: criterion decode benches, $THREADS threads, args: ${CRITERION_ARGS:-<none>}, ratio tolerance $TOLERANCE"
# shellcheck disable=SC2086
cargo bench -p inf-engine --bench decode -- $CRITERION_ARGS >"$CRITERION_LOG" 2>&1 \
  || { tail -40 "$CRITERION_LOG"; exit 1; }

python3 - "$BASELINE" "$TOLERANCE" "$THREADS" "$ALLOW_HOST_MISMATCH" <<'PY' | tee "$LOG"
import json
import platform
import sys
from pathlib import Path

baseline_path = Path(sys.argv[1])
tolerance = float(sys.argv[2])
threads = int(sys.argv[3])
allow_host_mismatch = sys.argv[4] == "1"

# Keep in sync with crates/engine/benches/decode.rs and bench-baseline.sh.
SHAPES = [
    "q4k_3072x1024",
    "q6k_1024x3072",
    "q8_0_3072x1024",
    "q4k_1024x3072",
    "q5k_3072x1024",
    "q4_0_1024x3072",
]
EXPECTED = {f"{group}/{name}" for group in ("fused", "dequant_f32") for name in SHAPES}

baseline = json.loads(baseline_path.read_text())
cases = baseline.get("cases") or {}
if set(cases) != EXPECTED:
    sys.exit(
        f"perf-check: baseline does not hold the expected case set; "
        f"missing={sorted(EXPECTED - set(cases))}, extra={sorted(set(cases) - EXPECTED)}"
    )
ratios = baseline.get("ratios") or {}
if set(ratios) != {name.split("/", 1)[1] for name in EXPECTED if name.startswith("fused/")}:
    sys.exit("perf-check: baseline is missing the fused-vs-dequant ratios; re-record it")

recorded = baseline.get("host", {})
cpu = "unknown"
try:
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            cpu = line.split(":", 1)[1].strip()
            break
except OSError:
    cpu = platform.processor()
problems = []
if recorded.get("threads") != threads:
    problems.append(f"threads: baseline {recorded.get('threads')} vs run {threads}")
if recorded.get("cpu") != cpu:
    problems.append(f"cpu: baseline {recorded.get('cpu')!r} vs run {cpu!r}")
if problems:
    message = "; ".join(problems)
    if not allow_host_mismatch:
        sys.exit(
            f"perf-check: baseline host mismatch ({message}); "
            "re-record with scripts/bench-baseline.sh or set ALLOW_HOST_MISMATCH=1 to compare anyway"
        )
    print(f"perf-check: WARNING host mismatch allowed ({message})", file=sys.stderr)

root = Path("target/criterion/decode_matvec")
current = {}
for path in sorted(root.glob("*/*/new/estimates.json")):
    parts = path.relative_to(root).parts
    name = "/".join(parts[:-2])
    current[name] = json.loads(path.read_text())["median"]["point_estimate"]

if set(current) != EXPECTED:
    sys.exit(
        "perf-check: current result set mismatch; "
        f"missing={sorted(EXPECTED - set(current))}, extra={sorted(set(current) - EXPECTED)}"
    )

# The baseline's ratios must be derivable from its own medians; otherwise the
# comparison is against an internally inconsistent file.
for shape, ratio in ratios.items():
    derived = cases[f"dequant_f32/{shape}"]["median_ns"] / cases[f"fused/{shape}"]["median_ns"]
    if abs(derived - ratio) > 1e-3 * max(1.0, abs(ratio)):
        sys.exit(
            f"perf-check: baseline ratio {shape}={ratio} does not match its medians "
            f"({derived:.4f}); re-record the baseline"
        )

# Gate on the fused-vs-dequant ratio, not absolute time: a machine-wide
# slowdown moves both paths and cancels out. Absolute medians are printed for
# the trend record.
failures = []
print(
    f"{'shape':<22} {'fused_us':>9} {'deq_us':>9} {'ratio':>7} "
    f"{'base':>7} {'change':>9}"
)
for shape in sorted(ratios):
    base_ratio = ratios[shape]
    now_ratio = current[f"dequant_f32/{shape}"] / current[f"fused/{shape}"]
    change = now_ratio / base_ratio - 1.0
    flag = ""
    if change < -tolerance:
        failures.append((shape, base_ratio, now_ratio, change))
        flag = "  REGRESSION"
    print(
        f"{shape:<22} {current[f'fused/{shape}'] / 1e3:>9.1f} "
        f"{current[f'dequant_f32/{shape}'] / 1e3:>9.1f} "
        f"{now_ratio:>6.2f}x {base_ratio:>6.2f}x {change * 100:>+8.1f}%{flag}"
    )

if failures:
    print(
        f"perf-check: FAIL - {len(failures)} shape(s) lost more than "
        f"{tolerance * 100:.0f}% of their fused-vs-dequant ratio",
        file=sys.stderr,
    )
    sys.exit(1)
print(f"perf-check: PASS - all {len(ratios)} ratios within {tolerance * 100:.0f}%")
PY
