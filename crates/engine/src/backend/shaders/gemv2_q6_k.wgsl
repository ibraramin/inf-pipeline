// GEMV2 spike (ADR 0011 candidate): Q6_K (210 B/block) x Q8_K activations.
// Structure A (llama.cpp mul_mat_vec_q6_k analogue): 16 threads cooperate
// per 256-elem superblock, 4 groups per 64-thread workgroup stride over
// blocks, 12 rows per workgroup (rows looped inside the block loop so the
// activation words unpacked for a block are reused for all rows).
// SWAR nibble decode with integer-domain sub-sums (single f32 cast per
// combo); per-thread 4 quarter sub-sums scaled once per block. wword loads
// words directly without length clamping: every offset is in-block except
// the trailing byte pair of the d word in the chunk's last block, which
// only shifts bits above the masked-off low 16 bits (WGSL robustness
// permits 0 or a clamped in-bounds value for such reads; either is
// masked off here). Same bindings/Params as gemv_q6_k.wgsl.
// Spike-only: no production caller.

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

const WG_SIZE: u32 = 64u;
const ROWS_PER_WG: u32 = 12u;
const GROUPS: u32 = 4u; // WG_SIZE / 16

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

// Little-endian u32 formed by the 4 weight bytes at byte_off (unaligned
// block bases make this a combine of two words in half the blocks).
fn wword(byte_off: u32) -> u32 {
    let i = byte_off >> 2u;
    let s = (byte_off & 3u) * 8u;
    let w0 = weights[i];
    if (s == 0u) {
        return w0;
    }
    return (w0 >> s) | (weights[i + 1u] << (32u - s));
}

fn byte_in(w: u32, idx: u32) -> u32 {
    return (w >> (idx * 8u)) & 0xffu;
}

fn as_i8_from_byte(v: u32) -> f32 {
    return f32(i32(v << 24u) >> 24);
}

fn unpack_q(w: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(w & 0xffu) - 32.0,
        f32((w >> 8u) & 0xffu) - 32.0,
        f32((w >> 16u) & 0xffu) - 32.0,
        f32((w >> 24u) & 0xffu) - 32.0,
    );
}

fn unpack_a(w: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(i32(w << 24u) >> 24),
        f32(i32(w << 16u) >> 24),
        f32(i32(w << 8u) >> 24),
        f32(i32(w) >> 24),
    );
}


fn unpack_q_i(w: u32) -> vec4<i32> {
    return vec4<i32>(
        i32(w & 0xffu) - 32,
        i32((w >> 8u) & 0xffu) - 32,
        i32((w >> 16u) & 0xffu) - 32,
        i32(w >> 24u) - 32,
    );
}


fn unpack_u8_i(w: u32) -> vec4<i32> {
    return vec4<i32>(i32(w & 0xffu), i32((w >> 8u) & 0xffu), i32((w >> 16u) & 0xffu), i32(w >> 24u));
}

fn unpack_a_i(w: u32) -> vec4<i32> {
    return vec4<i32>(
        i32(w << 24u) >> 24,
        i32(w << 16u) >> 24,
        i32(w << 8u) >> 24,
        i32(w) >> 24,
    );
}

var<workgroup> sh: array<f32, 768>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    if (wg.y >= params.n_tokens) { return; }
    let tid = lid.x;
    let itid = tid & 15u;
    let ix = tid >> 4u;
    let tok_base = wg.y * params.act_stride; // in u32 words

    let v_im = itid >> 3u;          // half
    let v_in = itid & 7u;
    let l0 = 4u * v_in;             // first l of this thread's 4
    let is = v_in >> 2u;            // scale base within half
    let ql_off = 64u * v_im + l0;
    let qh_off = 128u + 32u * v_im + l0;

    var temp0 = 0.0;
    var temp1 = 0.0;
    var temp2 = 0.0;
    var temp3 = 0.0;
    var temp4 = 0.0;
    var temp5 = 0.0;
    var temp6 = 0.0;
    var temp7 = 0.0;
    var temp8 = 0.0;
    var temp9 = 0.0;
    var temp10 = 0.0;
    var temp11 = 0.0;

    var blk = ix;
    loop {
        if (blk >= params.blocks_per_row) { break; }
        // Activation block: unpack once, reuse for all rows.
        let ablock_word = tok_base + blk * 73u; // 292 B = 73 words
        let a_d = bitcast<f32>(act[ablock_word]);
        let y0 = 4u + 128u * v_im + l0; // byte offset of qs within act block
        let a0 = unpack_a_i(act[ablock_word + (y0 >> 2u)]);
        let a1 = unpack_a_i(act[ablock_word + ((y0 + 32u) >> 2u)]);
        let a2 = unpack_a_i(act[ablock_word + ((y0 + 64u) >> 2u)]);
        let a3 = unpack_a_i(act[ablock_word + ((y0 + 96u) >> 2u)]);

        for (var n = 0u; n < ROWS_PER_WG; n++) {
            let row = wg.x * ROWS_PER_WG + n;
            if (row < params.n_rows_chunk) {
                let base = row * (params.blocks_per_row * 210u) + blk * 210u;
                let d = decode_f16(wword(base + 208u) & 0xffffu);
                let scw0 = wword(base + 192u + 8u * v_im);
                let scw1 = wword(base + 192u + 8u * v_im + 4u);
                let sc0 = as_i8_from_byte(byte_in(scw0, is));
                let sc1 = as_i8_from_byte(byte_in(scw0, is + 2u));
                let sc2 = as_i8_from_byte(byte_in(scw1, is));
                let sc3 = as_i8_from_byte(byte_in(scw1, is + 2u));
                let ql0 = wword(base + ql_off);
                let ql32 = wword(base + ql_off + 32u);
                let qh = wword(base + qh_off);
                let q0 = (ql0 & 0x0f0f0f0fu) | ((qh & 0x03030303u) << 4u);
                let q1 = (ql32 & 0x0f0f0f0fu) | ((qh & 0x0c0c0c0cu) << 2u);
                let q2 = ((ql0 >> 4u) & 0x0f0f0f0fu) | (qh & 0x30303030u);
                let q3 = ((ql32 >> 4u) & 0x0f0f0f0fu) | ((qh & 0xc0c0c0c0u) >> 2u);
                let qq0 = unpack_q_i(q0);
                let s0 = f32(qq0.x * a0.x + qq0.y * a0.y + qq0.z * a0.z + qq0.w * a0.w);
                let qq1 = unpack_q_i(q1);
                let s1 = f32(qq1.x * a1.x + qq1.y * a1.y + qq1.z * a1.z + qq1.w * a1.w);
                let qq2 = unpack_q_i(q2);
                let s2 = f32(qq2.x * a2.x + qq2.y * a2.y + qq2.z * a2.z + qq2.w * a2.w);
                let qq3 = unpack_q_i(q3);
                let s3 = f32(qq3.x * a3.x + qq3.y * a3.y + qq3.z * a3.z + qq3.w * a3.w);
                let contrib = d * a_d * (s0 * sc0 + s1 * sc1 + s2 * sc2 + s3 * sc3);
                if (n == 0u) { temp0 += contrib; } else if (n == 1u) { temp1 += contrib; } else if (n == 2u) { temp2 += contrib; } else if (n == 3u) { temp3 += contrib; } else if (n == 4u) { temp4 += contrib; } else if (n == 5u) { temp5 += contrib; } else if (n == 6u) { temp6 += contrib; } else if (n == 7u) { temp7 += contrib; } else if (n == 8u) { temp8 += contrib; } else if (n == 9u) { temp9 += contrib; } else if (n == 10u) { temp10 += contrib; } else if (n == 11u) { temp11 += contrib; } else { temp11 += contrib; }
            }
        }
        blk += GROUPS;
    }

    sh[tid] = temp0;
    sh[WG_SIZE + tid] = temp1;
    sh[2*WG_SIZE + tid] = temp2;
    sh[3*WG_SIZE + tid] = temp3;
    sh[4*WG_SIZE + tid] = temp4;
    sh[5*WG_SIZE + tid] = temp5;
    sh[6*WG_SIZE + tid] = temp6;
    sh[7*WG_SIZE + tid] = temp7;
    sh[8*WG_SIZE + tid] = temp8;
    sh[9*WG_SIZE + tid] = temp9;
    sh[10*WG_SIZE + tid] = temp10;
    sh[11u * WG_SIZE + tid] = temp11;
    workgroupBarrier();
    var offset = 32u;
    loop {
        if (offset == 0u) { break; }
        if (tid < offset) {
            sh[tid] += sh[tid + offset];
            sh[1u * WG_SIZE + tid] += sh[1u * WG_SIZE + tid + offset];
            sh[2u * WG_SIZE + tid] += sh[2u * WG_SIZE + tid + offset];
            sh[3u * WG_SIZE + tid] += sh[3u * WG_SIZE + tid + offset];
            sh[4u * WG_SIZE + tid] += sh[4u * WG_SIZE + tid + offset];
            sh[5u * WG_SIZE + tid] += sh[5u * WG_SIZE + tid + offset];
            sh[6u * WG_SIZE + tid] += sh[6u * WG_SIZE + tid + offset];
            sh[7u * WG_SIZE + tid] += sh[7u * WG_SIZE + tid + offset];
            sh[8u * WG_SIZE + tid] += sh[8u * WG_SIZE + tid + offset];
            sh[9u * WG_SIZE + tid] += sh[9u * WG_SIZE + tid + offset];
            sh[10u * WG_SIZE + tid] += sh[10u * WG_SIZE + tid + offset];
            sh[11u * WG_SIZE + tid] += sh[11u * WG_SIZE + tid + offset];
        }
        workgroupBarrier();
        offset >>= 1u;
    }
    if (tid == 0u) {
        let r0 = wg.x * ROWS_PER_WG;
        if (r0 < params.n_rows_chunk) {
            out[params.out_stride * wg.y + params.row_start + r0] = sh[0];
        }
        if (r0 + 1u < params.n_rows_chunk) {
            out[params.out_stride * wg.y + params.row_start + r0 + 1u] = sh[1u * WG_SIZE];
        }
        if (r0 + 2u < params.n_rows_chunk) {
            out[params.out_stride * wg.y + params.row_start + r0 + 2u] = sh[2u * WG_SIZE];
        }
        if (r0 + 3u < params.n_rows_chunk) {
            out[params.out_stride * wg.y + params.row_start + r0 + 3u] = sh[3u * WG_SIZE];
        }
        if (r0 + 4u < params.n_rows_chunk) {
            out[params.out_stride * wg.y + params.row_start + r0 + 4u] = sh[4u * WG_SIZE];
        }
        if (r0 + 5u < params.n_rows_chunk) {
            out[params.out_stride * wg.y + params.row_start + r0 + 5u] = sh[5u * WG_SIZE];
        }
        if (r0 + 6u < params.n_rows_chunk) {
            out[params.out_stride * wg.y + params.row_start + r0 + 6u] = sh[6u * WG_SIZE];
        }
        if (r0 + 7u < params.n_rows_chunk) {
            out[params.out_stride * wg.y + params.row_start + r0 + 7u] = sh[7u * WG_SIZE];
        }
        if (r0 + 8u < params.n_rows_chunk) {
            out[params.out_stride * wg.y + params.row_start + r0 + 8u] = sh[8u * WG_SIZE];
        }
        if (r0 + 9u < params.n_rows_chunk) {
            out[params.out_stride * wg.y + params.row_start + r0 + 9u] = sh[9u * WG_SIZE];
        }
        if (r0 + 10u < params.n_rows_chunk) {
            out[params.out_stride * wg.y + params.row_start + r0 + 10u] = sh[10u * WG_SIZE];
        }
        if (r0 + 11u < params.n_rows_chunk) {
            out[params.out_stride * wg.y + params.row_start + r0 + 11u] = sh[11u * WG_SIZE];
        }
    }
}
