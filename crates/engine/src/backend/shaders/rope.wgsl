// Partial (Neox-style) RoPE. Pairs (i, i + half_rot) for i < half_rot
// within each head's first rot_dim = 2*half_rot elements. Heads are
// head_stride apart (may exceed head_dim, e.g. qwen35 [q | gate] queries).
// Matches the CPU partial-RoPE semantics: cos/sin have length half_rot.

@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> cos_t: array<f32>;
@group(0) @binding(2) var<storage, read> sin_t: array<f32>;

struct Params {
    n_heads: u32,
    half_rot: u32,
    head_dim: u32,
    rot_dim: u32,
    pair_start: u32,
    head_stride: u32,
};
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = params.pair_start + gid.x;
    let total = params.n_heads * params.half_rot;
    if (idx >= total) { return; }
    let head = idx / params.half_rot;
    let i = idx % params.half_rot;
    let base = head * params.head_stride;
    let a = x[base + i];
    let b = x[base + params.half_rot + i];
    let c = cos_t[i];
    let s = sin_t[i];
    x[base + i] = a * c - b * s;
    x[base + params.half_rot + i] = a * s + b * c;
}
