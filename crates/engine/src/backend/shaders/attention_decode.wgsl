// Single-position attention decode over a GPU KV store layer.
// One workgroup (128 threads) per query head.
//   Phase 1: scores[t] = dot(q_head, K[t, kv_head]) * scale for t in 0..=pos
//            (strided dot + tree reduction per t).
//   Phase 2: parallel softmax (max-reduce, exp, sum-reduce, divide);
//            probabilities are stored back into the scores scratch.
//   Phase 3: out[dim] = sum_t probs[t] * V[t, kv_head, dim]; each thread
//            owns one dim (looping over 128-wide dim blocks), no
//            cross-thread reduction needed.
//   Phase 4: optional gate out *= sigmoid(gate_elem) per dim.
// scores scratch layout: scores[head * scores_cap + t].
// K/V buffers are the per-layer buffers: element t of head kv_head lives
// at t * kv_dim + kv_head * head_dim.

@group(0) @binding(0) var<storage, read> q_buf: array<f32>;
@group(0) @binding(1) var<storage, read> k_buf: array<f32>;
@group(0) @binding(2) var<storage, read> v_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> scores: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;

struct Params {
    pos: u32,
    head_dim: u32,
    kv_dim: u32,
    q_stride: u32,
    gate_offset: u32,
    scores_cap: u32,
    group: u32,
    scale: f32,
};
@group(0) @binding(5) var<uniform> params: Params;

var<workgroup> red: array<f32, 128>;
var<workgroup> shared_max: f32;
var<workgroup> shared_sum: f32;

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

fn tree_max(tid: u32, partial: f32) -> f32 {
    red[tid] = partial;
    workgroupBarrier();
    var offset = 64u;
    loop {
        if (offset == 0u) { break; }
        if (tid < offset) {
            red[tid] = max(red[tid], red[tid + offset]);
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
    let pos = params.pos;
    let head_dim = params.head_dim;
    let kv_dim = params.kv_dim;
    let kv_head = h / params.group;
    let q_base = h * params.q_stride;
    let score_base = h * params.scores_cap;
    let kv_base = kv_head * head_dim;

    // Phase 1: scores.
    for (var t = 0u; t <= pos; t++) {
        var partial = 0.0;
        var i = tid;
        loop {
            if (i >= head_dim) { break; }
            partial += q_buf[q_base + i] * k_buf[t * kv_dim + kv_base + i];
            i += 128u;
        }
        let total = tree_sum(tid, partial);
        if (tid == 0u) {
            scores[score_base + t] = total * params.scale;
        }
        workgroupBarrier();
    }

    // Phase 2a: max.
    var local_max = -3.4028235e38;
    var t = tid;
    loop {
        if (t > pos) { break; }
        local_max = max(local_max, scores[score_base + t]);
        t += 128u;
    }
    let m = tree_max(tid, local_max);
    if (tid == 0u) {
        shared_max = m;
    }
    workgroupBarrier();
    let max_val = shared_max;

    // Phase 2b: exp into probs, then sum-reduce.
    var partial_sum = 0.0;
    t = tid;
    loop {
        if (t > pos) { break; }
        let e = exp(scores[score_base + t] - max_val);
        scores[score_base + t] = e;
        partial_sum += e;
        t += 128u;
    }
    let ssum = tree_sum(tid, partial_sum);
    if (tid == 0u) {
        shared_sum = ssum;
    }
    workgroupBarrier();
    let inv_sum = 1.0 / shared_sum;
    t = tid;
    loop {
        if (t > pos) { break; }
        scores[score_base + t] *= inv_sum;
        t += 128u;
    }
    workgroupBarrier();

    // Phases 3+4: weighted V sum per owned dim, then gate.
    let has_gate = params.gate_offset != 4294967295u;
    var dim_block = 0u;
    loop {
        if (dim_block >= head_dim) { break; }
        let dim = dim_block + tid;
        if (dim < head_dim) {
            var acc = 0.0;
            for (var tt = 0u; tt <= pos; tt++) {
                acc += scores[score_base + tt] * v_buf[tt * kv_dim + kv_base + dim];
            }
            if (has_gate) {
                let g = q_buf[q_base + params.gate_offset + dim];
                acc *= 1.0 / (1.0 + exp(-g));
            }
            out_buf[h * head_dim + dim] = acc;
        }
        dim_block += 128u;
    }
}
