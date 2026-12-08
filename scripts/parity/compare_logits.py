#!/usr/bin/env python3
"""Compare oracle and engine logit dumps and apply the P1 parity gate.

Binary format (little-endian), produced by tools/oracle/logits.cpp and
crates/engine/examples/dump_logits.rs:

    "INFL" u32 version=1 u32 n_cases
    per case: u32 n_pos, u32 n_vocab, f32[n_pos * n_vocab]

Gate: every final-position cosine >= 0.999 and top-1 agreement over the case
set >= 4 (with the 5-case prompt corpus).

Usage: compare_logits.py [--min-cases N] [--top1-min N] [--cosine-floor F] ORACLE_BIN ENGINE_BIN
"""

import math
import struct
import sys

COSINE_FLOOR = 0.999
TOP1_MIN = 4
MIN_CASES = 5


def read_dump(path):
    with open(path, "rb") as handle:
        data = handle.read()
    if data[:4] != b"INFL":
        raise SystemExit(f"{path}: bad magic")
    version, n_cases = struct.unpack_from("<II", data, 4)
    if version != 1:
        raise SystemExit(f"{path}: unsupported version {version}")
    offset = 12
    cases = []
    for _ in range(n_cases):
        n_pos, n_vocab = struct.unpack_from("<II", data, offset)
        offset += 8
        count = n_pos * n_vocab
        flat = struct.unpack_from(f"<{count}f", data, offset)
        offset += 4 * count
        rows = [flat[i * n_vocab : (i + 1) * n_vocab] for i in range(n_pos)]
        cases.append((n_pos, n_vocab, rows))
    if offset != len(data):
        raise SystemExit(f"{path}: {len(data) - offset} trailing bytes")
    return cases


def compare(reference, candidate):
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    max_diff = 0.0
    sq_diff = 0.0
    for left, right in zip(reference, candidate):
        dot += left * right
        norm_a += left * left
        norm_b += right * right
        diff = abs(left - right)
        max_diff = max(max_diff, diff)
        sq_diff += diff * diff
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0, float("inf"), max_diff
    cosine = dot / math.sqrt(norm_a * norm_b)
    return cosine, math.sqrt(sq_diff / len(reference)), max_diff


def argmax(values):
    best = 0
    best_value = -math.inf
    for index, value in enumerate(values):
        if value > best_value:
            best_value = value
            best = index
    return best


def main():
    argv = sys.argv[1:]
    min_cases = MIN_CASES
    top1_min = TOP1_MIN
    cosine_floor = COSINE_FLOOR
    try:
        if "--min-cases" in argv:
            index = argv.index("--min-cases")
            min_cases = int(argv[index + 1])
            del argv[index : index + 2]
        if "--top1-min" in argv:
            index = argv.index("--top1-min")
            top1_min = int(argv[index + 1])
            del argv[index : index + 2]
        if "--cosine-floor" in argv:
            index = argv.index("--cosine-floor")
            cosine_floor = float(argv[index + 1])
            del argv[index : index + 2]
    except (IndexError, ValueError):
        print(
            "compare_logits: --min-cases/--top1-min/--cosine-floor need numeric values",
            file=sys.stderr,
        )
        return 2
    if len(argv) != 2:
        print(
            "usage: compare_logits.py [--min-cases N] [--top1-min N] [--cosine-floor F] ORACLE_BIN ENGINE_BIN",
            file=sys.stderr,
        )
        return 2
    if min_cases < 1 or top1_min < 1 or not (0.0 <= cosine_floor <= 1.0):
        print(
            "compare_logits: options must satisfy min-cases>=1, top1-min>=1, "
            "0<=cosine-floor<=1",
            file=sys.stderr,
        )
        return 2
    oracle = read_dump(argv[0])
    engine = read_dump(argv[1])
    if len(oracle) != len(engine):
        print(f"FAIL: case count oracle {len(oracle)} vs engine {len(engine)}")
        return 1

    failures = 0
    matches = 0
    min_cosine = 1.0
    for index, ((n_pos_a, n_vocab_a, rows_a), (n_pos_b, n_vocab_b, rows_b)) in enumerate(
        zip(oracle, engine)
    ):
        if n_pos_a != n_pos_b or n_vocab_a != n_vocab_b:
            print(
                f"FAIL: case {index} shape oracle {n_pos_a}x{n_vocab_a} "
                f"vs engine {n_pos_b}x{n_vocab_b}"
            )
            return 1
        if n_pos_a == 0:
            print(f"FAIL: case {index} has zero positions")
            return 1
        position_cosines = [
            compare(rows_a[p], rows_b[p])[0] for p in range(n_pos_a)
        ]
        cosine, rmse, max_diff = compare(rows_a[-1], rows_b[-1])
        first_cosine = position_cosines[0]
        oracle_top1 = argmax(rows_a[-1])
        engine_top1 = argmax(rows_b[-1])
        top1_match = oracle_top1 == engine_top1
        matches += int(top1_match)
        min_cosine = min(min_cosine, cosine)
        ok = cosine >= cosine_floor
        failures += int(not ok)
        print(
            f"case {index}: n_pos {n_pos_a} cosine {cosine:.6f} rmse {rmse:.5f} "
            f"maxdiff {max_diff:.5f} top1 {oracle_top1} vs {engine_top1}"
            f"{'' if top1_match else '  MISMATCH'} "
            f"first_pos_cos {first_cosine:.6f} "
            f"min_pos_cos {min(position_cosines):.6f} {'ok' if ok else 'FAIL'}"
        )

    passed = (
        failures == 0
        and matches >= top1_min
        and len(oracle) >= min_cases
    )
    print(
        f"min cosine {min_cosine:.6f} (>= {cosine_floor}), "
        f"top-1 {matches}/{len(oracle)} (>= {top1_min}) -> "
        f"{'PASS' if passed else 'FAIL'}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
