// GEMV2 spike: Q5_K (176 B/block) x Q8_K activations.
// Structure A: 16 threads per 256-elem superblock, 4 groups per 64-thread
// workgroup stride over blocks, 8 rows per workgroup (activation unpacked
// once per block, reused for all rows). Thread (itid) covers l0=4*(itid&7)
// lanes in 4 combos: groups g0,g0+1 (g0 = 2*(itid>>3)) x hh=0,1, i.e.
// scale indices j = 2g+hh..2g+hh+3. SWAR nibble+fifth-bit decode; per-combo
// sums Sq=Σq·a and Sa=Σa combined once per block as d·sc·Sq − dmin·mn·Sa.
// Same bindings/Params as gemv_q5_k.wgsl. Spike-only.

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
const ROWS_PER_WG: u32 = 8u;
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
    return weights[byte_off >> 2u];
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

var<workgroup> sh: array<f32, 512>;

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

    var blk = ix;
    loop {
        if (blk >= params.blocks_per_row) { break; }
        let ablock_word = tok_base + blk * 73u;
        let a_d = bitcast<f32>(act[ablock_word]);
        // combos: (g0,hh0),(g0,hh1),(g0+1,hh0),(g0+1,hh1)
        let a0 = unpack_a(act[ablock_word + ((4u + g0 * 64u + l0) >> 2u)]);
        let a1 = unpack_a(act[ablock_word + ((4u + g0 * 64u + 32u + l0) >> 2u)]);
        let a2 = unpack_a(act[ablock_word + ((4u + (g0 + 1u) * 64u + l0) >> 2u)]);
        let a3 = unpack_a(act[ablock_word + ((4u + (g0 + 1u) * 64u + 32u + l0) >> 2u)]);
        let sa0 = a0.x + a0.y + a0.z + a0.w;
        let sa1 = a1.x + a1.y + a1.z + a1.w;
        let sa2 = a2.x + a2.y + a2.z + a2.w;
        let sa3 = a3.x + a3.y + a3.z + a3.w;

        for (var n = 0u; n < ROWS_PER_WG; n++) {
            let row = wg.x * ROWS_PER_WG + n;
            if (row < params.n_rows_chunk) {
                let base = row * (params.blocks_per_row * 176u) + blk * 176u;
                let dm = wword_a(base);
                let d = decode_f16(dm & 0xffffu);
                let dmin = decode_f16((dm >> 16u) & 0xffffu);
                let sw0 = wword_a(base + 4u);
                let sw1 = wword_a(base + 8u);
                let sw2 = wword_a(base + 12u);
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
                    // j = 0..3: sc from s0..s3 (sw0), mn from s4..s7 (sw1)
                    sm0 = vec2<f32>(f32(byte_in(sw0, 0u) & 63u), f32(byte_in(sw1, 0u) & 63u));
                    sm1 = vec2<f32>(f32(byte_in(sw0, 1u) & 63u), f32(byte_in(sw1, 1u) & 63u));
                    sm2 = vec2<f32>(f32(byte_in(sw0, 2u) & 63u), f32(byte_in(sw1, 2u) & 63u));
                    sm3 = vec2<f32>(f32(byte_in(sw0, 3u) & 63u), f32(byte_in(sw1, 3u) & 63u));
                } else {
                    // j = 4..7: sc=(s[j+4]&15)|((s[j-4]>>6)<<4) with s[j+4]=sw2 bytes,
                    // s[j-4]=sw0 bytes; mn=(s[j+4]>>4)|((s[j]>>6)<<4) with s[j]=sw1 bytes.
                    sm0 = vec2<f32>(f32((byte_in(sw2, 0u) & 15u) | ((byte_in(sw0, 0u) >> 6u) << 4u)), f32((byte_in(sw2, 0u) >> 4u) | ((byte_in(sw1, 0u) >> 6u) << 4u)));
                    sm1 = vec2<f32>(f32((byte_in(sw2, 1u) & 15u) | ((byte_in(sw0, 1u) >> 6u) << 4u)), f32((byte_in(sw2, 1u) >> 4u) | ((byte_in(sw1, 1u) >> 6u) << 4u)));
                    sm2 = vec2<f32>(f32((byte_in(sw2, 2u) & 15u) | ((byte_in(sw0, 2u) >> 6u) << 4u)), f32((byte_in(sw2, 2u) >> 4u) | ((byte_in(sw1, 2u) >> 6u) << 4u)));
                    sm3 = vec2<f32>(f32((byte_in(sw2, 3u) & 15u) | ((byte_in(sw0, 3u) >> 6u) << 4u)), f32((byte_in(sw2, 3u) >> 4u) | ((byte_in(sw1, 3u) >> 6u) << 4u)));
                }
                let sq0 = dot(unpack_u8(q0p), a0);
                let sq1 = dot(unpack_u8(q1p), a1);
                let sq2 = dot(unpack_u8(q2p), a2);
                let sq3 = dot(unpack_u8(q3p), a3);
                let inner = d * (sm0.x * sq0 + sm1.x * sq1 + sm2.x * sq2 + sm3.x * sq3)
                    - dmin * (sm0.y * sa0 + sm1.y * sa1 + sm2.y * sa2 + sm3.y * sa3);
                let contrib = a_d * inner;
                if (n == 0u) { temp0 += contrib; } else if (n == 1u) { temp1 += contrib; } else if (n == 2u) { temp2 += contrib; } else if (n == 3u) { temp3 += contrib; } else if (n == 4u) { temp4 += contrib; } else if (n == 5u) { temp5 += contrib; } else if (n == 6u) { temp6 += contrib; } else { temp7 += contrib; }
            }
        }
        blk += GROUPS;
    }

    sh[tid] = temp0;
    sh[WG_SIZE + tid] = temp1;
    sh[2u * WG_SIZE + tid] = temp2;
    sh[3u * WG_SIZE + tid] = temp3;
    sh[4u * WG_SIZE + tid] = temp4;
    sh[5u * WG_SIZE + tid] = temp5;
    sh[6u * WG_SIZE + tid] = temp6;
    sh[7u * WG_SIZE + tid] = temp7;
    workgroupBarrier();
    var offset = 32u;
    loop {
        if (offset == 0u) { break; }
        if (tid < offset) {
            sh[tid] += sh[tid + offset];
            sh[WG_SIZE + tid] += sh[WG_SIZE + tid + offset];
            sh[2u * WG_SIZE + tid] += sh[2u * WG_SIZE + tid + offset];
            sh[3u * WG_SIZE + tid] += sh[3u * WG_SIZE + tid + offset];
            sh[4u * WG_SIZE + tid] += sh[4u * WG_SIZE + tid + offset];
            sh[5u * WG_SIZE + tid] += sh[5u * WG_SIZE + tid + offset];
            sh[6u * WG_SIZE + tid] += sh[6u * WG_SIZE + tid + offset];
            sh[7u * WG_SIZE + tid] += sh[7u * WG_SIZE + tid + offset];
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
            out[params.out_stride * wg.y + params.row_start + r0 + 1u] = sh[WG_SIZE];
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
    }
}
