#!/usr/bin/env bash
# Run a task's Definition-of-Done commands and fail if any of them fails.
#
# Usage:
#   scripts/gates/task-gate.sh "<command>" ["<command>" ...]
#
# Every command runs from the repository root. The gate prints PASS/FAIL per
# command and exits non-zero if any command failed, so it can be used directly as
# the final step of a session or in CI.
set -uo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

if (($# == 0)); then
  echo "usage: $0 \"<command>\" [\"<command>\" ...]" >&2
  exit 2
fi

failed=0
total=0
for cmd in "$@"; do
  total=$((total + 1))
  printf '==> %s\n' "$cmd"
  if bash -c "$cmd"; then
    printf 'PASS: %s\n' "$cmd"
  else
    printf 'FAIL: %s\n' "$cmd" >&2
    failed=$((failed + 1))
  fi
done

if ((failed > 0)); then
  printf 'task gate: FAILED (%d/%d command(s))\n' "$failed" "$total" >&2
  exit 1
fi

printf 'task gate: OK (%d command(s))\n' "$total"
