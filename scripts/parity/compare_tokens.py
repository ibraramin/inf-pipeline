#!/usr/bin/env python3
"""Compare token-id dumps line by line: llama.cpp oracle vs the Rust engine.

Both inputs are one line of space-separated ids per corpus string, in the same
order. Exit 0 only when every line matches and the corpus has >= 200 strings.

Usage: compare_tokens.py ORACLE_IDS ENGINE_IDS
"""

import sys

MIN_STRINGS = 200


def load(path):
    with open(path, "r", encoding="utf-8") as handle:
        return [line.rstrip("\n") for line in handle]


def main():
    argv = sys.argv[1:]
    min_strings = MIN_STRINGS
    if "--min-strings" in argv:
        index = argv.index("--min-strings")
        min_strings = int(argv[index + 1])
        del argv[index : index + 2]
    if len(argv) != 2:
        print(
            "usage: compare_tokens.py [--min-strings N] ORACLE_IDS ENGINE_IDS",
            file=sys.stderr,
        )
        return 2
    oracle = load(argv[0])
    engine = load(argv[1])
    if len(oracle) != len(engine):
        print(f"FAIL: line count oracle {len(oracle)} vs engine {len(engine)}")
        return 1
    mismatches = [
        index
        for index, (left, right) in enumerate(zip(oracle, engine))
        if left.split() != right.split()
    ]
    if mismatches:
        print(f"FAIL: {len(mismatches)}/{len(oracle)} lines differ")
        for index in mismatches[:10]:
            print(f"  line {index}: oracle={oracle[index][:120]!r}")
            print(f"  line {index}: engine={engine[index][:120]!r}")
        return 1
    if len(oracle) < min_strings:
        print(f"FAIL: corpus has {len(oracle)} strings, need >= {min_strings}")
        return 1
    print(f"tokenizer differential: {len(oracle)}/{len(oracle)} exact")
    return 0


if __name__ == "__main__":
    sys.exit(main())
