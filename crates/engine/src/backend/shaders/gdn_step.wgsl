// Gated delta-net recurrent step for one head, mirroring the CPU
// delta_step exactly (transposed row-major state, row j at j*s .. j*s+s):
//   decay = exp(gate); if decay != 1 multiply the whole state.
//   delta[j] = (v[j] - dot(state_row_j, k)) * beta
//   state[idx] += delta[row] * k[col]
//   out[j] = dot(state_row_j, q) * scale
// Single workgroup of 128 threads; state_dim s <= 256 (delta lives in
// workgroup memory). Dots use strided threads + tree reduction with a
// barrier per row; the CPU path accumulates in f64, this kernel in f32.

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(0) @binding(1) var<storage, read> k_buf: array<f32>;
@group(0) @binding(2) var<storage, read> v_buf: array<f32>;
@group(0) @binding(3) var<storage, read> q_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;

struct Params {
    s: u32,
    gate: f32,
    beta: f32,
    scale: f32,
};
@group(0) @binding(5) var<uniform> params: Params;

var<workgroup> red: array<f32, 128>;
var<workgroup> delta: array<f32, 256>;

fn tree_sum(tid: u32, partial: f32) -> f32 {
    red[tid] = partial;
    workgroupBarrier();
    var offset = 64u;
    loop {
        if (offset == 0u) { break; }
        if (tid < offset) {
            red[tid] += red[tid + offset];
        }
        workgroupBarrier();
        offset >>= 1u;
    }
    return red[0];
}

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let s = params.s;
    let total = s * s;

    // Decay.
    let decay = exp(params.gate);
    if (decay != 1.0) {
        var idx = tid;
        loop {
            if (idx >= total) { break; }
            state[idx] *= decay;
            idx += 128u;
        }
    }
    workgroupBarrier();

    // delta[j] = (v[j] - dot(row_j, k)) * beta
    for (var j = 0u; j < s; j++) {
        var partial = 0.0;
        var i = tid;
        loop {
            if (i >= s) { break; }
            partial += state[j * s + i] * k_buf[i];
            i += 128u;
        }
        let sum = tree_sum(tid, partial);
        if (tid == 0u) {
            delta[j] = (v_buf[j] - sum) * params.beta;
        }
        workgroupBarrier();
    }

    // Rank-1 update: state[row][col] += delta[row] * k[col].
    var idx = tid;
    loop {
        if (idx >= total) { break; }
        let row = idx / s;
        let col = idx % s;
        state[idx] += delta[row] * k_buf[col];
        idx += 128u;
    }
    workgroupBarrier();

    // out[j] = dot(row_j, q) * scale
    for (var j = 0u; j < s; j++) {
        var partial = 0.0;
        var i = tid;
        loop {
            if (i >= s) { break; }
            partial += state[j * s + i] * q_buf[i];
            i += 128u;
        }
        let sum = tree_sum(tid, partial);
        if (tid == 0u) {
            out_buf[j] = sum * params.scale;
        }
        workgroupBarrier();
    }
}
