// Spike-only batched gated delta-net step: one workgroup per VALUE head,
// dispatch (n_heads, 1, 1), adapted from gdn_step.wgsl (per-head body
// unchanged). Concatenated recurrent state [n_heads][s*s]; k/q are read
// from the grouped head kv = h % groups (arch/qwen35.rs decode maps value
// head h to q/k head h % groups), v/out are indexed by the value head h.
// Per-head gate/beta are storage arrays indexed by h.
@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(0) @binding(1) var<storage, read> k_buf: array<f32>;
@group(0) @binding(2) var<storage, read> v_buf: array<f32>;
@group(0) @binding(3) var<storage, read> q_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(5) var<storage, read> gates: array<f32>;
@group(0) @binding(6) var<storage, read> betas: array<f32>;

struct Params {
    s: u32,
    groups: u32,
    scale: f32,
    _pad: u32,
};
@group(0) @binding(7) var<uniform> params: Params;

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
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let h = wid.x;
    let s = params.s;
    let total = s * s;
    let state_base = h * total;
    let kv = h % params.groups;
    let kv_base = kv * s;
    let v_base = h * s;
    let gate = gates[h];
    let beta = betas[h];

    // Decay.
    let decay = exp(gate);
    if (decay != 1.0) {
        var idx = tid;
        loop {
            if (idx >= total) { break; }
            state[state_base + idx] *= decay;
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
            partial += state[state_base + j * s + i] * k_buf[kv_base + i];
            i += 128u;
        }
        let sum = tree_sum(tid, partial);
        if (tid == 0u) {
            delta[j] = (v_buf[v_base + j] - sum) * beta;
        }
        workgroupBarrier();
    }

    // Rank-1 update: state[row][col] += delta[row] * k[col].
    var idx = tid;
    loop {
        if (idx >= total) { break; }
        let row = idx / s;
        let col = idx % s;
        state[state_base + idx] += delta[row] * k_buf[kv_base + col];
        idx += 128u;
    }
    workgroupBarrier();

    // out[j] = dot(row_j, q) * scale
    for (var j = 0u; j < s; j++) {
        var partial = 0.0;
        var i = tid;
        loop {
            if (i >= s) { break; }
            partial += state[state_base + j * s + i] * q_buf[kv_base + i];
            i += 128u;
        }
        let sum = tree_sum(tid, partial);
        if (tid == 0u) {
            out_buf[v_base + j] = sum * params.scale;
        }
        workgroupBarrier();
    }
}
