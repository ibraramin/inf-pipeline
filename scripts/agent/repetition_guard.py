#!/usr/bin/env python3
"""Runaway-output guard for OpenCode sessions.

Detects the degeneration loop seen on 2026-12-07/08 (a handful of short lines
repeated thousands of times, zlib ratio < 0.10) and interrupts the generating
session through the local API.

Usage:
    repetition_guard.py --check-file PATH      # exit 1 on runaway
    repetition_guard.py --check-stdin
    repetition_guard.py --watch --session ID [--baseline]

The default interrupt is `opencode api POST /api/session/<id>/interrupt`.
`--abort-cmd` overrides it; `{session}` is substituted.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sqlite3
import subprocess
import sys
import time
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

DEFAULT_DB = Path(os.environ.get("OPENCODE_DB", Path.home() / ".local/share/opencode/opencode.db"))
DEFAULT_ABORT = "opencode api POST /api/session/{session}/interrupt"
TAIL_CHARS = 16384
MIN_CHARS = 4096


@dataclass
class Verdict:
    runaway: bool
    reason: str
    length: int
    zlib_ratio: float
    max_line_repeat: int
    max_chunk_repeat: int


def analyze(text: str, tail_chars: int = TAIL_CHARS) -> Verdict:
    tail = text[-tail_chars:]
    lines = [line.strip() for line in tail.splitlines() if line.strip()]
    max_line = max(collections.Counter(lines).values(), default=0)
    raw = tail.encode("utf-8", "replace")
    ratio = len(zlib.compress(raw)) / max(1, len(raw))
    chunks = collections.Counter(tail[i : i + 64] for i in range(0, max(1, len(tail) - 63), 16))
    max_chunk = max(chunks.values(), default=0)
    reasons: list[str] = []
    if len(text) >= MIN_CHARS:
        if ratio < 0.25 and max_line >= 200:
            reasons.append(f"line-repeat {max_line} (zlib {ratio:.3f})")
        if ratio < 0.20 and max_chunk >= 10:
            reasons.append(f"chunk-repeat {max_chunk} (zlib {ratio:.3f})")
        if ratio < 0.08:
            reasons.append(f"near-zero entropy (zlib {ratio:.3f})")
    return Verdict(bool(reasons), "; ".join(reasons), len(text), round(ratio, 4), max_line, max_chunk)


def extract_text(raw: str) -> str:
    """Accept plain text or a serialized session part (`{"text": ...}`)."""
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    if isinstance(value, dict) and isinstance(value.get("text"), str):
        return value["text"]
    return raw


def latest_part(db: Path, session: str) -> tuple[int, int, str] | None:
    sql = """
        SELECT sm.seq AS seq, sp.ordinal AS ordinal, sp.data AS data
        FROM session_part sp
        JOIN session_message sm ON sm.id = sp.message_id
        WHERE sp.session_id = ? AND sp.type IN ('text', 'reasoning')
        ORDER BY sp.time_updated DESC, sm.seq DESC, sp.ordinal DESC
        LIMIT 1
    """
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        row = con.execute(sql, (session,)).fetchone()
        return (row[0], row[1], row[2]) if row else None
    finally:
        con.close()


def interrupt(session: str, template: str) -> int:
    command = template.replace("{session}", session)
    print(f"guard: interrupt: {command}", flush=True)
    proc = subprocess.run(command, shell=True, text=True, capture_output=True)
    if proc.stdout.strip():
        print(f"guard: out: {proc.stdout.strip()[:300]}", flush=True)
    if proc.stderr.strip():
        print(f"guard: err: {proc.stderr.strip()[:300]}", flush=True)
    return proc.returncode


def watch(session: str, db: Path, interval: float, strikes: int, abort_cmd: str, baseline: bool) -> int:
    print(f"guard: watching {session} (db={db})", flush=True)
    current: tuple[int, int] | None = None
    baseline_len = 0
    last_len = -1
    count = 0
    while True:
        try:
            part = latest_part(db, session)
        except sqlite3.Error as exc:
            print(f"guard: db error: {exc}", file=sys.stderr)
            return 2
        if part is not None:
            seq, ordinal, data = part
            text = extract_text(data or "")
            if (seq, ordinal) != current:
                current = (seq, ordinal)
                baseline_len = len(text) if baseline else 0
                last_len = -1
                count = 0
            if len(text) > last_len and len(text) > baseline_len:
                last_len = len(text)
                verdict = analyze(text)
                if verdict.runaway:
                    count += 1
                    print(f"guard: RUNAWAY {count}/{strikes}: {verdict.reason}", flush=True)
                    if count >= strikes:
                        return 0 if interrupt(session, abort_cmd) == 0 else 1
                else:
                    count = 0
        time.sleep(interval)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Detect and interrupt runaway agent output.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-file", metavar="PATH")
    mode.add_argument("--check-stdin", action="store_true")
    mode.add_argument("--watch", action="store_true")
    parser.add_argument("--session")
    parser.add_argument("--db", default=str(DEFAULT_DB))
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--strikes", type=int, default=2)
    parser.add_argument("--abort-cmd", default=DEFAULT_ABORT)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.check_file or args.check_stdin:
        raw = Path(args.check_file).read_text(encoding="utf-8", errors="replace") if args.check_file else sys.stdin.read()
        verdict = analyze(extract_text(raw))
        if args.json:
            print(json.dumps(asdict(verdict)))
        else:
            print(("RUNAWAY: " + verdict.reason) if verdict.runaway else f"clean (zlib {verdict.zlib_ratio})")
        return 1 if verdict.runaway else 0
    if args.watch:
        if not args.session:
            parser.error("--watch requires --session")
        return watch(args.session, Path(args.db), args.interval, args.strikes, args.abort_cmd, args.baseline)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
