#!/usr/bin/env python3
"""Schema<->UI coverage gate for P8 (ADR 0007 §2).

Every leaf key in docs/config.schema.json must have exactly one binding in
apps/desktop/src/settingsBindings.ts (SETTINGS_BINDINGS), and every binding
must name a real schema leaf. Bindings whose tier is not "effective" must
carry a human-readable reason (no silent stub controls).

Exit 0 = full coverage; exit 1 = mismatch (details on stdout).
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = ROOT / "docs" / "config.schema.json"
BINDINGS = ROOT / "apps" / "desktop" / "src" / "settingsBindings.ts"


def schema_leaves(node, prefix=""):
    props = node.get("properties")
    if not props:
        return [prefix] if prefix else []
    leaves = []
    for key, sub in props.items():
        path = f"{prefix}.{key}" if prefix else key
        leaves.extend(schema_leaves(sub, path))
    return leaves


def main() -> int:
    schema = json.loads(SCHEMA.read_text())
    leaves = schema_leaves(schema)
    text = BINDINGS.read_text()

    bindings = []  # (key, tier, has_reason)
    for line in text.splitlines():
        m = re.search(r'\{\s*key:\s*"([^"]+)"', line)
        if not m:
            continue
        tier_m = re.search(r'tier:\s*"([^"]+)"', line)
        reason_m = re.search(r'reason:\s*"([^"]+)"', line)
        bindings.append(
            (m.group(1), tier_m.group(1) if tier_m else "", bool(reason_m and reason_m.group(1).strip()))
        )

    leaf_set = set(leaves)
    bound = {}
    dupes = []
    for key, tier, has_reason in bindings:
        if key in bound:
            dupes.append(key)
        bound[key] = (tier, has_reason)

    missing = sorted(leaf_set - set(bound))
    extra = sorted(set(bound) - leaf_set)
    no_reason = sorted(k for k, (t, r) in bound.items() if t != "effective" and not r)
    no_tier = sorted(k for k, (t, r) in bound.items() if t not in
                     {"effective", "stored", "not-effective", "headless"})

    from collections import Counter
    tiers = Counter(t for t, _ in bound.values())
    print(f"schema leaves: {len(leaves)}")
    print(f"bindings:      {len(bindings)} ({len(bound)} unique)")
    print(f"tiers:         {dict(sorted(tiers.items()))}")
    ok = True
    for label, items in [
        ("MISSING in UI bindings", missing),
        ("EXTRA bindings (no schema leaf)", extra),
        ("DUPLICATE bindings", sorted(set(dupes))),
        ("non-effective without reason", no_reason),
        ("unknown/missing tier", no_tier),
    ]:
        if items:
            ok = False
            print(f"{label}: {items}")
    if ok:
        print("COVERAGE OK: every schema leaf has exactly one UI binding")
        return 0
    print("COVERAGE FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
