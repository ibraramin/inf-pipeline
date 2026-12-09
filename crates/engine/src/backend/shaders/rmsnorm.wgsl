// RMSNorm: out[i] = x[i] * w[i] / sqrt(mean(x^2) + eps).
// Single workgroup of 256; works for any n >= 1.

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

struct Params {
    n: u32,
    eps: f32,
    _pad0: u32,
    _pad1: u32,
};
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> sh: array<f32, 256>;
var<workgroup> scale_sh: f32;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let n = params.n;
    var partial = 0.0;
    var i = tid;
    loop {
        if (i >= n) { break; }
        let v = x[i];
        partial += v * v;
        i += 256u;
    }
    sh[tid] = partial;
    workgroupBarrier();
    var offset = 128u;
    loop {
        if (offset == 0u) { break; }
        if (tid < offset) {
            sh[tid] += sh[tid + offset];
        }
        workgroupBarrier();
        offset >>= 1u;
    }
    if (tid == 0u) {
        let mean_sq = sh[0] / f32(n);
        scale_sh = 1.0 / sqrt(mean_sq + params.eps);
    }
    workgroupBarrier();
    let scale = scale_sh;
    var j = tid;
    loop {
        if (j >= n) { break; }
        out[j] = x[j] * scale * w[j];
        j += 256u;
    }
}
