// GEMV for Q8_0 weights x Q8_0 activations (34 B/block, 32 elems/block).
// One workgroup per row; each thread strides over columns.

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> act: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

struct Params {
    n_rows_chunk: u32,
    row_start: u32,
    n_cols: u32,
    blocks_per_row: u32,
    n_tokens: u32,
    act_stride: u32,
    out_stride: u32,
};
@group(0) @binding(3) var<uniform> params: Params;

fn byte_w(off: u32) -> u32 {
    let word = weights[off >> 2u];
    return (word >> ((off & 3u) * 8u)) & 0xffu;
}

fn byte_a(off: u32, tok_base: u32) -> u32 {
    let total = tok_base + off;
    let word = act[total >> 2u];
    return (word >> ((total & 3u) * 8u)) & 0xffu;
}

fn decode_f16(h: u32) -> f32 {
    let exp = (h >> 10u) & 0x1fu;
    let frac = h & 0x3ffu;
    if (exp == 31u) {
        return bitcast<f32>(((h & 0x8000u) << 16u) | 0x7f800000u | (frac << 13u));
    }
    if (exp == 0u) {
        let sign = select(1.0, -1.0, (h & 0x8000u) != 0u);
        // Subnormal/zero: frac * 2^-24 (frac/1024 * 2^-14).
        return sign * f32(frac) * 5.9604644775390625e-8;
    }
    return bitcast<f32>(((h & 0x8000u) << 16u) | ((exp + 112u) << 23u) | (frac << 13u));
}

fn rd_f16_weights(off: u32) -> f32 {
    let h = u32(byte_w(off)) | (u32(byte_w(off + 1u)) << 8u);
    return decode_f16(h);
}

fn rd_f16_act(off: u32, tok_base: u32) -> f32 {
    let h = u32(byte_a(off, tok_base)) | (u32(byte_a(off + 1u, tok_base)) << 8u);
    return decode_f16(h);
}

fn as_i8(v: u32) -> i32 {
    return select(i32(v), i32(v) - 256, v >= 128u);
}

fn w_elem(row: u32, col: u32) -> f32 {
    let blk = col / 32u;
    let base = row * (params.blocks_per_row * 34u) + blk * 34u;
    let d = rd_f16_weights(base);
    let q = as_i8(u32(byte_w(base + 2u + (col % 32u))));
    return d * f32(q);
}

fn a_elem(col: u32, tok_base: u32) -> f32 {
    let blk = col / 32u;
    let base = blk * 34u;
    let d = rd_f16_act(base, tok_base);
    let q = as_i8(u32(byte_a(base + 2u + (col % 32u), tok_base)));
    return d * f32(q);
}

var<workgroup> sh: array<f32, 128>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.x;
    if (row >= params.n_rows_chunk || wg.y >= params.n_tokens) { return; }
    let tid = lid.x;
    let tok_base = wg.y * params.act_stride * 4u;
    var partial = 0.0;
    var col = tid;
    loop {
        if (col >= params.n_cols) { break; }
        partial += w_elem(row, col) * a_elem(col, tok_base);
        col += 128u;
    }
    sh[tid] = partial;
    workgroupBarrier();
    var offset = 64u;
    loop {
        if (offset == 0u) { break; }
        if (tid < offset) {
            sh[tid] += sh[tid + offset];
        }
        workgroupBarrier();
        offset >>= 1u;
    }
    if (tid == 0u) {
        out[params.out_stride * wg.y + params.row_start + row] = sh[0];
    }
}
