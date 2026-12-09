// Spike-only device-side Q8_K activation quantization for the
// gpu_device_spike chain: f32 input -> Q8_K super-blocks (292 B each:
// f32 delta, 256 i8 quants, 16 i16 bsums), mirroring
// quant::quantize_q8_k (d = 1/(-127/max_signed), q = round(iscale*v)
// clamped to [-127, 127]; zero block -> all zeros). One workgroup
// (256 threads) per superblock; output is u32 words (73 per block).
// Rounding: WGSL round() is round-half-to-even, and the host
// magic-number nearest_int is also round-half-to-even on the only
// reachable range (|iscale*v| <= 127 for the block's max element, all
// other elements smaller), so device and host quantize bit-exactly
// for finite inputs.

@group(0) @binding(0) var<storage, read> x_buf: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<u32>;

var<workgroup> red_abs: array<f32, 256>;
var<workgroup> red_val: array<f32, 256>;
var<workgroup> qs: array<i32, 256>;
var<workgroup> shared_d: f32;
var<workgroup> shared_iscale: f32;

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let block = wid.x;
    let v = x_buf[block * 256u + tid];
    red_abs[tid] = abs(v);
    red_val[tid] = v;
    workgroupBarrier();

    var offset = 128u;
    loop {
        if (offset == 0u) { break; }
        if (tid < offset) {
            if (red_abs[tid + offset] > red_abs[tid]) {
                red_abs[tid] = red_abs[tid + offset];
                red_val[tid] = red_val[tid + offset];
            }
        }
        workgroupBarrier();
        offset >>= 1u;
    }

    if (tid == 0u) {
        let amax = red_abs[0];
        if (amax == 0.0) {
            shared_d = 0.0;
            shared_iscale = 0.0;
        } else {
            let iscale = -127.0 / red_val[0];
            shared_iscale = iscale;
            shared_d = 1.0 / iscale;
        }
    }
    workgroupBarrier();

    var q = 0i;
    if (shared_iscale != 0.0) {
        q = clamp(i32(round(shared_iscale * v)), -127, 127);
    }
    qs[tid] = q;
    workgroupBarrier();

    if (tid < 73u) {
        var word = 0u;
        if (tid == 0u) {
            word = bitcast<u32>(shared_d);
        } else if (tid <= 64u) {
            let base = tid * 4u - 4u;
            word = u32(qs[base] & 0xff)
                | (u32(qs[base + 1u] & 0xff) << 8u)
                | (u32(qs[base + 2u] & 0xff) << 16u)
                | (u32(qs[base + 3u] & 0xff) << 24u);
        } else {
            let pair = (tid - 65u) * 2u;
            var s0 = 0i;
            var s1 = 0i;
            for (var i = 0u; i < 16u; i++) {
                s0 += qs[pair * 16u + i];
                s1 += qs[(pair + 1u) * 16u + i];
            }
            word = u32(s0 & 0xffff) | (u32(s1 & 0xffff) << 16u);
        }
        out_buf[block * 73u + tid] = word;
    }
}
