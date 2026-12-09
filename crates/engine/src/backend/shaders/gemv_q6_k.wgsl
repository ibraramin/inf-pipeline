// GEMV for Q6_K weights (210 B/block, 256 elems) x Q8_K activations.
// Layout: ql[128] @0, qh[64] @128, sc[16] i8 @192, d:f16 @208.
// Two halves of 128; within a half, l in 0..32, is = l/16, quarters
// l, l+32, l+64, l+96 use scales sc[is], sc[is+2], sc[is+4], sc[is+6].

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
        return sign * f32(frac) * 5.9604644775390625e-8;
    }
    return bitcast<f32>(((h & 0x8000u) << 16u) | ((exp + 112u) << 23u) | (frac << 13u));
}

fn rd_f16_weights(off: u32) -> f32 {
    let h = u32(byte_w(off)) | (u32(byte_w(off + 1u)) << 8u);
    return decode_f16(h);
}

fn as_i8(v: u32) -> i32 {
    return select(i32(v), i32(v) - 256, v >= 128u);
}

fn w_elem(row: u32, col: u32) -> f32 {
    let blk = col / 256u;
    let sub = col % 256u;
    let base = row * (params.blocks_per_row * 210u) + blk * 210u;
    let d = rd_f16_weights(base + 208u);
    let half = sub / 128u;
    let within = sub % 128u;
    let quarter = within / 32u;
    let l = within % 32u;
    let is = l / 16u;
    // Half-local field offsets within the block.
    let ql_base = base + half * 64u;
    let qh_base = base + 128u + half * 32u;
    let sc_base = base + 192u + half * 8u;
    var q: u32;
    var sc_idx: u32;
    if (quarter == 0u) {
        q = (u32(byte_w(ql_base + l)) & 0x0fu) | ((u32(byte_w(qh_base + l)) & 3u) << 4u);
        sc_idx = is;
    } else if (quarter == 1u) {
        q = (u32(byte_w(ql_base + l + 32u)) & 0x0fu) | (((u32(byte_w(qh_base + l)) >> 2u) & 3u) << 4u);
        sc_idx = is + 2u;
    } else if (quarter == 2u) {
        q = (u32(byte_w(ql_base + l)) >> 4u) | (((u32(byte_w(qh_base + l)) >> 4u) & 3u) << 4u);
        sc_idx = is + 4u;
    } else {
        q = (u32(byte_w(ql_base + l + 32u)) >> 4u) | (((u32(byte_w(qh_base + l)) >> 6u) & 3u) << 4u);
        sc_idx = is + 6u;
    }
    let sc = as_i8(u32(byte_w(sc_base + sc_idx)));
    return d * f32(sc) * f32(i32(q) - 32);
}

fn a_elem(col: u32, tok_base: u32) -> f32 {
    let blk = col / 256u;
    let base = blk * 292u;
    let bits = u32(byte_a(base, tok_base)) | (u32(byte_a(base + 1u, tok_base)) << 8u) | (u32(byte_a(base + 2u, tok_base)) << 16u) | (u32(byte_a(base + 3u, tok_base)) << 24u);
    let d = bitcast<f32>(bits);
    let q = as_i8(u32(byte_a(base + 4u + (col % 256u), tok_base)));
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
