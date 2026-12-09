// GEMV for F32 weights x F32 activations. One workgroup per row.

@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read> act: array<f32>;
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

var<workgroup> sh: array<f32, 128>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.x;
    if (row >= params.n_rows_chunk || wg.y >= params.n_tokens) { return; }
    let tid = lid.x;
    var partial = 0.0;
    var col = tid;
    loop {
        if (col >= params.n_cols) { break; }
        partial += weights[row * params.n_cols + col] * act[wg.y * params.act_stride + col];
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
