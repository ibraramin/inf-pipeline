#!/usr/bin/env python3
"""Extract a raw block slice from a GGUF tensor for the committed fixtures.

GGUF stores tensor data at `data_base + offset`, where `data_base` is the header
end aligned up to `general.alignment`. This script parses just enough of the
header to locate one tensor and copies `blocks` super-blocks of its bytes.

Usage: extract_blocks.py MODEL TENSOR DTYPE BLOCKS OUT
Example: extract_blocks.py models/Qwen3-0.6B-Q4_K_M.gguf \
             blk.0.ffn_gate.weight q4_K 4 /tmp/ffn_gate.bin
"""

import struct
import sys

# Only the dtypes the P1 fixtures need; block_size and type_size mirror
# src/gguf.rs and llama.cpp's ggml_type_traits.
DTYPES = {
    "q4_K": (256, 144),
    "q6_K": (256, 210),
}

SKIP_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


class Reader:
    def __init__(self, path):
        self.file = open(path, "rb")
        self.offset = 0

    def read(self, n):
        data = self.file.read(n)
        if len(data) != n:
            raise SystemExit("unexpected end of file")
        self.offset += n
        return data

    def u32(self):
        return struct.unpack("<I", self.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.read(8))[0]

    def string(self):
        return self.read(self.u64()).decode("utf-8", "replace")

    def skip_value(self, value_type):
        if value_type == 8:
            self.string()
        elif value_type == 9:
            item_type, count = struct.unpack("<IQ", self.read(12))
            if item_type == 8:
                for _ in range(count):
                    self.string()
            else:
                self.read(SKIP_SIZES[item_type] * count)
        else:
            self.read(SKIP_SIZES[value_type])


def main():
    if len(sys.argv) != 6:
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        return 2
    model_path, tensor_name, dtype_name, blocks_raw, out_path = sys.argv[1:]
    if dtype_name not in DTYPES:
        print(f"unsupported dtype {dtype_name}", file=sys.stderr)
        return 2
    block_size, type_size = DTYPES[dtype_name]
    blocks = int(blocks_raw)

    reader = Reader(model_path)
    magic = reader.read(4)
    if magic != b"GGUF":
        print(f"{model_path}: not a GGUF file", file=sys.stderr)
        return 1
    version = reader.u32()
    if version != 3:
        print(f"{model_path}: unsupported GGUF version {version}", file=sys.stderr)
        return 1
    n_tensors = reader.u64()
    n_kv = reader.u64()

    alignment = 32
    for _ in range(n_kv):
        key = reader.string()
        value_type = reader.u32()
        if key == "general.alignment" and value_type == 4:
            alignment = reader.u32()
        else:
            reader.skip_value(value_type)

    tensors = {}
    for _ in range(n_tensors):
        name = reader.string()
        n_dims = reader.u32()
        dims = struct.unpack("<" + "Q" * n_dims, reader.read(8 * n_dims))
        dtype = reader.u32()
        offset = reader.u64()
        tensors[name] = (dims, dtype, offset)

    header_end = reader.offset
    data_base = (header_end + alignment - 1) // alignment * alignment
    if tensor_name not in tensors:
        print(f"tensor {tensor_name} not found", file=sys.stderr)
        return 1
    dims, _, offset = tensors[tensor_name]
    n_elements = 1
    for dim in dims:
        n_elements *= dim
    if n_elements % block_size != 0:
        print(f"{tensor_name}: {n_elements} values is not a multiple of {block_size}",
              file=sys.stderr)
        return 1
    want = blocks * type_size
    first_block = 0
    start = data_base + offset + first_block * type_size
    reader.file.seek(start)
    data = reader.file.read(want)
    if len(data) != want:
        print(f"short read: {len(data)} of {want} bytes", file=sys.stderr)
        return 1
    with open(out_path, "wb") as out:
        out.write(data)
    print(f"{tensor_name}: {blocks} x {dtype_name} blocks ({want} bytes) -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
