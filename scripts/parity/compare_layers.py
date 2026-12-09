#!/usr/bin/env python3
"""Compare two INFL v2 per-layer dumps and report first divergence.

Binary format (little-endian), per record:
    "INFL" u32 version=2 u32 n_records
    per record: u16 name_len, name bytes (UTF-8),
                u32 ndim, u32[ndim] dims, u32 n_elems, f32[n_elems] row-major

Usage: compare_layers.py A.bin B.bin [--cosine-floor 0.999] [--max-abs N]

Prints one line per record (name, shape, cosine, max_abs_diff) and a
first_divergence line. Exit 0 = no divergence, 1 = divergence,
2 = structural/usage error.
"""

import math
import struct
import sys

COSINE_FLOOR = 0.999


class StructuralError(Exception):
    """Malformed INFL v2 file or mismatched dump structure."""


def _need(data, offset, count, path, what):
    if offset + count > len(data):
        raise StructuralError(
            f"{path}: truncated data (need {count} bytes for {what} "
            f"at offset {offset}, file is {len(data)} bytes)"
        )


def read_dump(path):
    try:
        with open(path, "rb") as handle:
            data = handle.read()
    except OSError as exc:
        raise StructuralError(f"{path}: cannot read file: {exc}") from exc
    _need(data, 0, 12, path, "header")
    if data[:4] != b"INFL":
        raise StructuralError(f"{path}: bad magic (expected INFL)")
    version, n_records = struct.unpack_from("<II", data, 4)
    if version != 2:
        raise StructuralError(
            f"{path}: unsupported version {version}; INFL v1 has a different "
            "layout and is not readable by this reader"
        )
    offset = 12
    records = []
    for index in range(n_records):
        _need(data, offset, 2, path, f"record {index} name_len")
        (name_len,) = struct.unpack_from("<H", data, offset)
        offset += 2
        _need(data, offset, name_len, path, f"record {index} name")
        try:
            name = data[offset : offset + name_len].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise StructuralError(
                f"{path}: record {index} name is not valid UTF-8: {exc}"
            ) from exc
        offset += name_len
        _need(data, offset, 4, path, f"record {index} ndim")
        (ndim,) = struct.unpack_from("<I", data, offset)
        offset += 4
        if ndim < 1:
            raise StructuralError(
                f"{path}: record {index} ({name!r}) has ndim {ndim} (must be >= 1)"
            )
        _need(data, offset, 4 * ndim, path, f"record {index} dims")
        dims = list(struct.unpack_from(f"<{ndim}I", data, offset))
        offset += 4 * ndim
        product = 1
        for dim in dims:
            product *= dim
            if product > 0xFFFFFFFF:
                raise StructuralError(
                    f"{path}: record {index} ({name!r}) dims product overflow "
                    f"for shape {dims}"
                )
        _need(data, offset, 4, path, f"record {index} n_elems")
        (n_elems,) = struct.unpack_from("<I", data, offset)
        offset += 4
        if n_elems != product:
            raise StructuralError(
                f"{path}: record {index} ({name!r}) n_elems {n_elems} "
                f"!= product of shape {dims} ({product})"
            )
        _need(data, offset, 4 * n_elems, path, f"record {index} data")
        flat = struct.unpack_from(f"<{n_elems}f", data, offset) if n_elems else ()
        offset += 4 * n_elems
        records.append((name, dims, flat))
    if offset != len(data):
        raise StructuralError(f"{path}: {len(data) - offset} trailing bytes")
    return records


def compare(reference, candidate):
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    max_diff = 0.0
    for left, right in zip(reference, candidate):
        dot += left * right
        norm_a += left * left
        norm_b += right * right
        diff = abs(left - right)
        if diff > max_diff or math.isnan(diff):
            max_diff = diff
    if norm_a == 0.0 and norm_b == 0.0:
        # Identical (both zero / both empty): cosine 1 by convention.
        cosine = 1.0
    elif norm_a == 0.0 or norm_b == 0.0:
        cosine = 0.0
    else:
        cosine = dot / math.sqrt(norm_a * norm_b)
    return cosine, max_diff


def main():
    argv = sys.argv[1:]
    cosine_floor = COSINE_FLOOR
    max_abs = None
    try:
        if "--cosine-floor" in argv:
            index = argv.index("--cosine-floor")
            cosine_floor = float(argv[index + 1])
            del argv[index : index + 2]
        if "--max-abs" in argv:
            index = argv.index("--max-abs")
            max_abs = float(argv[index + 1])
            del argv[index : index + 2]
    except (IndexError, ValueError):
        print(
            "compare_layers: --cosine-floor/--max-abs need numeric values",
            file=sys.stderr,
        )
        return 2
    if len(argv) != 2:
        print(
            "usage: compare_layers.py A.bin B.bin [--cosine-floor F] [--max-abs N]",
            file=sys.stderr,
        )
        return 2
    if not (math.isfinite(cosine_floor) and 0.0 <= cosine_floor <= 1.0):
        print(
            "compare_layers: --cosine-floor must satisfy 0<=cosine-floor<=1",
            file=sys.stderr,
        )
        return 2
    if max_abs is not None and not (math.isfinite(max_abs) and max_abs >= 0.0):
        print("compare_layers: --max-abs must be a finite value >= 0", file=sys.stderr)
        return 2

    try:
        records_a = read_dump(argv[0])
        records_b = read_dump(argv[1])
    except StructuralError as exc:
        print(f"compare_layers: {exc}", file=sys.stderr)
        return 2

    if len(records_a) != len(records_b):
        print(
            f"compare_layers: record count mismatch: {argv[0]} has "
            f"{len(records_a)}, {argv[1]} has {len(records_b)}",
            file=sys.stderr,
        )
        return 2
    for index, ((name_a, shape_a, _), (name_b, shape_b, _)) in enumerate(
        zip(records_a, records_b)
    ):
        if name_a != name_b:
            print(
                f"compare_layers: record {index} name mismatch: "
                f"{name_a!r} vs {name_b!r}",
                file=sys.stderr,
            )
            return 2
        if shape_a != shape_b:
            print(
                f"compare_layers: record {index} ({name_a!r}) shape mismatch: "
                f"{shape_a} vs {shape_b}",
                file=sys.stderr,
            )
            return 2

    first_divergence = None
    for name, shape, data_a, data_b in (
        (a[0], a[1], a[2], b[2]) for a, b in zip(records_a, records_b)
    ):
        cosine, max_diff = compare(data_a, data_b)
        below = not math.isfinite(cosine) or cosine < cosine_floor
        above = max_abs is not None and (
            not math.isfinite(max_diff) or max_diff > max_abs
        )
        print(
            f"{name} shape {shape} cosine {cosine:.6f} "
            f"max_abs_diff {max_diff:.6f}"
        )
        if first_divergence is None and (below or above):
            if below:
                reason = f"cosine {cosine:.6f} < {cosine_floor:.6f}"
            else:
                reason = f"max_abs_diff {max_diff:.6f} > {max_abs:.6f}"
            first_divergence = f"first_divergence: {name} ({reason})"

    if first_divergence is not None:
        print(first_divergence)
        return 1
    print("first_divergence: none")
    return 0


if __name__ == "__main__":
    sys.exit(main())
