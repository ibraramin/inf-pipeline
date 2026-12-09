// GEMV for Q5_K weights (176 B/block, 256 elems) x Q8_K activations.
// Layout: d:f16@0, dmin:f16@2, scales[12]@4..16, qh[32]@16..48, qs[128]@48..176.
// Fifth quant bits come from qh: lo5=(qh[l]>>(2g))&1, hi5=(qh[l]>>(2g+1))&1.
// (292 B/block: f32 scale, 256 i8 quants, 16 i16 bsums unused here).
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

// scale_min_k4(j): scales live at block_base+4 .. +16.
fn scale_min_k4(block_base: u32, j: u32) -> vec2<u32> {
    let sbase = block_base + 4u;
    if (j < 4u) {
        return vec2<u32>(u32(byte_w(sbase + j)) & 63u, u32(byte_w(sbase + j + 4u)) & 63u);
    }
    let sc = (u32(byte_w(sbase + j + 4u)) & 0x0fu) | ((u32(byte_w(sbase + j - 4u)) >> 6u) << 4u);
    let mn = (u32(byte_w(sbase + j + 4u)) >> 4u) | ((u32(byte_w(sbase + j)) >> 6u) << 4u);
    return vec2<u32>(sc, mn);
}

fn w_elem(row: u32, col: u32) -> f32 {
    let blk = col / 256u;
    let sub = col % 256u;
    let base = row * (params.blocks_per_row * 176u) + blk * 176u;
    let d = rd_f16_weights(base);
    let dmin = rd_f16_weights(base + 2u);
    let group = sub / 64u;
    let within = sub % 64u;
    let l = within % 32u;
    let byte = byte_w(base + 48u + group * 32u + l);
    let qh = byte_w(base + 16u + l);
    var j: u32;
    var nib5: u32;
    if (within < 32u) {
        j = 2u * group;
        nib5 = (u32(byte) & 0x0fu) + 16u * ((qh >> (2u * group)) & 1u);
    } else {
        j = 2u * group + 1u;
        nib5 = (u32(byte) >> 4u) + 16u * ((qh >> (2u * group + 1u)) & 1u);
    }
    let sm = scale_min_k4(base, j);
    return d * f32(sm.x) * f32(nib5) - dmin * f32(sm.y);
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
