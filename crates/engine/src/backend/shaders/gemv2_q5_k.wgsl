// GEMV2 spike: Q5_K (176 B/block) x Q8_K activations.
// Structure A: 16 threads per 256-elem superblock, 4 groups per 64-thread
// workgroup stride over blocks, 12 rows per workgroup (activation unpacked
// once per block, reused for all rows). Thread (itid) covers l0=4*(itid&7)
// lanes in 4 combos: groups g0,g0+1 (g0 = 2*(itid>>3)) x hh=0,1, i.e.
// scale indices j = 2g+hh..2g+hh+3. SWAR nibble+fifth-bit decode with
// packed scale extraction (whole-word masks/unpacks below, top 2 bits of
// the low scale bytes masked off) and integer-domain Sq=Σq·a (single f32
// cast per combo); Sa=Σa also summed in integers once per block and cast
// once. Per-combo sums combined once per block as d·sc·Sq − dmin·mn·Sa.
// The d/dmin/scale words are one vec4 load (176 B blocks are 16 B aligned);
// other words go through wword_a over the vec4 binding. Same Params as
// gemv_q5_k.wgsl (binding 0 is array<vec4<u32>> here). Spike-only.

@group(0) @binding(0) var<storage, read> weights: array<vec4<u32>>;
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
const GROUPS: u32 = 4u;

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

// All block sizes/offsets in this dtype are 4-byte aligned, so a plain
// word load suffices (no combine of two words).
fn wword_a(byte_off: u32) -> u32 {
    let v = weights[byte_off >> 4u];
    let c = (byte_off >> 2u) & 3u;
    return select(select(v.x, v.y, c == 1u), select(v.z, v.w, c == 3u), c >= 2u);
}

fn byte_in(w: u32, idx: u32) -> u32 {
    return (w >> (idx * 8u)) & 0xffu;
}

fn unpack_u8(w: u32) -> vec4<f32> {
    return vec4<f32>(f32(w & 0xffu), f32((w >> 8u) & 0xffu), f32((w >> 16u) & 0xffu), f32((w >> 24u) & 0xffu));
}

fn unpack_a(w: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(i32(w << 24u) >> 24),
        f32(i32(w << 16u) >> 24),
        f32(i32(w << 8u) >> 24),
        f32(i32(w) >> 24),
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
    let tok_base = wg.y * params.act_stride;

    let l0 = 4u * (itid & 7u);
    let g0 = 2u * (itid >> 3u); // groups g0, g0+1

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
        let ablock_word = tok_base + blk * 73u;
        let a_d = bitcast<f32>(act[ablock_word]);
        // combos: (g0,hh0),(g0,hh1),(g0+1,hh0),(g0+1,hh1)
        let a0 = unpack_a_i(act[ablock_word + ((4u + g0 * 64u + l0) >> 2u)]);
        let a1 = unpack_a_i(act[ablock_word + ((4u + g0 * 64u + 32u + l0) >> 2u)]);
        let a2 = unpack_a_i(act[ablock_word + ((4u + (g0 + 1u) * 64u + l0) >> 2u)]);
        let a3 = unpack_a_i(act[ablock_word + ((4u + (g0 + 1u) * 64u + 32u + l0) >> 2u)]);
        let sa0 = f32(a0.x + a0.y + a0.z + a0.w);
        let sa1 = f32(a1.x + a1.y + a1.z + a1.w);
        let sa2 = f32(a2.x + a2.y + a2.z + a2.w);
        let sa3 = f32(a3.x + a3.y + a3.z + a3.w);

        for (var n = 0u; n < ROWS_PER_WG; n++) {
            let row = wg.x * ROWS_PER_WG + n;
            if (row < params.n_rows_chunk) {
                let base = row * (params.blocks_per_row * 176u) + blk * 176u;
                let dmsw = weights[base >> 4u];
                let d = decode_f16(dmsw.x & 0xffffu);
                let dmin = decode_f16((dmsw.x >> 16u) & 0xffffu);
                let sw0 = dmsw.y;
                let sw1 = dmsw.z;
                let sw2 = dmsw.w;
                let qh = wword_a(base + 16u + l0);
                let qs0 = wword_a(base + 48u + g0 * 32u + l0);
                let qs1 = wword_a(base + 48u + (g0 + 1u) * 32u + l0);
                let bit0 = 2u * g0;
                let bit1 = 2u * (g0 + 1u);
                let q0p = (qs0 & 0x0f0f0f0fu) + (((qh >> bit0) & 0x01010101u) << 4u);
                let q1p = ((qs0 >> 4u) & 0x0f0f0f0fu) + (((qh >> (bit0 + 1u)) & 0x01010101u) << 4u);
                let q2p = (qs1 & 0x0f0f0f0fu) + (((qh >> bit1) & 0x01010101u) << 4u);
                let q3p = ((qs1 >> 4u) & 0x0f0f0f0fu) + (((qh >> (bit1 + 1u)) & 0x01010101u) << 4u);
                var sm0 = vec2<f32>(0.0);
                var sm1 = vec2<f32>(0.0);
                var sm2 = vec2<f32>(0.0);
                var sm3 = vec2<f32>(0.0);
                if (g0 == 0u) {
                    // j = 0..3: sc bytes in sw0, mn bytes in sw1 (low 6 bits each;
                    // top 2 bits carry the high bits of sc/mn 4..7, masked off).
                    let scv = unpack_u8(sw0 & 0x3f3f3f3fu);
                    let mnv = unpack_u8(sw1 & 0x3f3f3f3fu);
                    sm0 = vec2<f32>(scv.x, mnv.x);
                    sm1 = vec2<f32>(scv.y, mnv.y);
                    sm2 = vec2<f32>(scv.z, mnv.z);
                    sm3 = vec2<f32>(scv.w, mnv.w);
                } else {
                    // j = 4..7 packed: sc bytes = (sw2&15)|((sw0>>6)&3)<<4 per byte,
                    // mn bytes = (sw2>>4)|((sw1>>6)&3)<<4 per byte.
                    let scp = (sw2 & 0x0f0f0f0fu) | (((sw0 >> 6u) & 0x03030303u) << 4u);
                    let mnp = ((sw2 >> 4u) & 0x0f0f0f0fu) | (((sw1 >> 6u) & 0x03030303u) << 4u);
                    let scv = unpack_u8(scp);
                    let mnv = unpack_u8(mnp);
                    sm0 = vec2<f32>(scv.x, mnv.x);
                    sm1 = vec2<f32>(scv.y, mnv.y);
                    sm2 = vec2<f32>(scv.z, mnv.z);
                    sm3 = vec2<f32>(scv.w, mnv.w);
                }
                let qq0 = unpack_u8_i(q0p);
                let sq0 = f32(qq0.x * a0.x + qq0.y * a0.y + qq0.z * a0.z + qq0.w * a0.w);
                let qq1 = unpack_u8_i(q1p);
                let sq1 = f32(qq1.x * a1.x + qq1.y * a1.y + qq1.z * a1.z + qq1.w * a1.w);
                let qq2 = unpack_u8_i(q2p);
                let sq2 = f32(qq2.x * a2.x + qq2.y * a2.y + qq2.z * a2.z + qq2.w * a2.w);
                let qq3 = unpack_u8_i(q3p);
                let sq3 = f32(qq3.x * a3.x + qq3.y * a3.y + qq3.z * a3.z + qq3.w * a3.w);
                let inner = d * (sm0.x * sq0 + sm1.x * sq1 + sm2.x * sq2 + sm3.x * sq3)
                    - dmin * (sm0.y * sa0 + sm1.y * sa1 + sm2.y * sa2 + sm3.y * sa3);
                let contrib = a_d * inner;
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
