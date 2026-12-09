//! Stage-1 (b2-wgpu) device-resident chain spike: decode-shaped,
//! single-token dependent ops recorded into ONE wgpu command encoder
//! and submitted once per token chain, proving or killing whether
//! wgpu transfer of llama.cpp's Vulkan advantage is viable.
//! Spike-only; production routing is unchanged and no wgpu types are
//! named here (all encoder handling lives in `WgpuBackend`'s
//! `#[doc(hidden)]` spike API).
//!
//! Pre-stated kill lines (this run is NOT a gated perf attempt):
//! * Part A GEMV chain (all real Q4_K/Q5_K/Q6_K projections of one
//!   token, dependent single-token chain, one submit): <= 7.5 ms/token
//!   over 518,934,528 B/token.
//! * Parts B+C+D combined (batched GDN 18 layers x 16 heads +
//!   attention@2048 over 6 layers + RMSNorm/RoPE device variants for
//!   one token): <= 2.5 ms/token.
//! * PASS only if both hold (projected <= 10 ms/token); else KILL.
//!
//! Part A chaining rule: tensors run in file order; persistent f32
//! activation buffers are bucketed by dimension. A tensor's input is
//! the previous tensor's output buffer when its element count equals
//! this tensor's `n_cols`, otherwise the fixed persistent input
//! buffer for that `n_cols` (seeded once, never rewritten per rep).
//! Each gemv2 record device-quantizes its f32 input to Q8_K first
//! (no host upload/readback inside the chain).
//!
//! Part D counts come from the `arch/qwen35.rs` decode path
//! (`forward_token` + the decode final norm): backend RMSNorm
//! (attn_norm + post_norm per layer = 2*24, plus output_norm = 49
//! of width n_embd), per-head QK RMSNorm ((n_head+n_head_kv) per
//! full-attention layer = 60 of width head_dim, CPU-inplace in arch
//! today), GDN gated RMSNorm (v_heads per GDN layer = 288 of width
//! ssm_state, CPU-inplace in arch today; the silu(z) multiply that
//! follows is host work not modelled here), and backend RoPE
//! (2 calls per full-attention layer = 12). Layer counts come from
//! `Qwen35Config.recurrent` (18 GDN / 6 full-attention for this model).
//!
//! Timing: each rep builds a fresh encoder, records the whole chain
//! (bind groups/params are cached in the backend; Q8_K activation
//! scratch is per-chain), submits once and waits for queue drain.
//! Timed totals INCLUDE host recording time; each part also prints
//! `record_ms` (median record-phase wall time, split from
//! submit+drain) so the recording share is measured, not assumed.
//! Verdicts use the total (record+submit+drain) against the kill
//! lines unchanged. Median of `--reps` timed reps after `--warmup`
//! warmups. Correctness anchors run before timing and hard-fail
//! (nonzero exit) on violation. The PASS/KILL verdict is printed,
//! not encoded in the exit code.

use std::collections::{HashMap, HashSet};
use std::process::ExitCode;
use std::time::Instant;

use inf_engine::backend::wgpu_backend::{
    BatchedGdnStore, SpikeBuffer, SpikeKvStore, GEMV1_GROUPS, GEMV1_ROWS_PER_WG, GEMV1_WG_SIZE,
};
use inf_engine::backend::{Backend, WgpuBackend};
use inf_engine::gguf::{DType, Gguf};
use inf_engine::parity;
use inf_engine::quant;
use inf_engine::Qwen35Config;

const GEMV_KILL_MS: f64 = 7.5;
const OTHER_KILL_MS: f64 = 2.5;
const EXPECTED_GEMV_BYTES: u64 = 518_934_528;

struct Lcg(u64);

impl Lcg {
    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = (self.0 >> 40) as u32;
        (u as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = values.len();
    if n == 0 {
        return f64::NAN;
    }
    if n % 2 == 1 {
        values[n / 2]
    } else {
        (values[n / 2 - 1] + values[n / 2]) / 2.0
    }
}

fn rel_rms(a: &[f32], b: &[f32]) -> f64 {
    let num: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| {
            let d = f64::from(x - y);
            d * d
        })
        .sum();
    let den: f64 = a
        .iter()
        .map(|x| {
            let v = f64::from(*x);
            v * v
        })
        .sum();
    if den == 0.0 {
        return if num == 0.0 { 0.0 } else { f64::INFINITY };
    }
    (num / den).sqrt()
}

fn check_pair(
    label: &str,
    want: &[f32],
    got: &[f32],
    cos_min: f32,
    rel_max: f64,
) -> Result<(f32, f64), String> {
    if !got.iter().all(|v| v.is_finite()) {
        return Err(format!("{label}: non-finite output"));
    }
    let cos = parity::cosine(want, got).map_err(|e| format!("{label}: cosine failed: {e}"))?;
    let rel = rel_rms(want, got);
    if cos <= cos_min || !cos.is_finite() {
        return Err(format!("{label}: cosine {cos:.6} <= {cos_min}"));
    }
    if rel >= rel_max {
        return Err(format!(
            "{label}: rel-RMS {rel:.3e} >= {rel_max:.1e} (cosine {cos:.6})"
        ));
    }
    Ok((cos, rel))
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("gpu_device_spike: {message}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let mut model: Option<String> = None;
    let mut reps: usize = 7;
    let mut warmup: usize = 3;
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--model" => {
                model = Some(
                    it.next()
                        .ok_or_else(|| "missing value for --model".to_string())?,
                );
            }
            "--reps" => {
                reps = it
                    .next()
                    .and_then(|v| v.parse().ok())
                    .filter(|v| *v > 0)
                    .ok_or_else(|| "--reps needs a positive integer".to_string())?;
            }
            "--warmup" => {
                warmup = it
                    .next()
                    .and_then(|v| v.parse().ok())
                    .filter(|v| *v > 0)
                    .ok_or_else(|| "--warmup needs a positive integer".to_string())?;
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    let path = model.ok_or_else(|| "missing required --model PATH".to_string())?;
    if reps < 5 {
        return Err(format!(
            "--reps must be >= 5 for a median verdict, got {reps}"
        ));
    }

    let gguf = Gguf::open(&path).map_err(|e| e.to_string())?;
    let cfg = Qwen35Config::from_meta(gguf.meta()).map_err(|e| e.to_string())?;
    let backend = WgpuBackend::new()?;
    let info = backend.info();
    println!(
        "backend: {} ({} / {}, vram {} B)",
        info.kind, info.device_name, info.backend, info.vram_bytes
    );
    println!("model: {path}");
    println!("reps: {reps} warmup: {warmup}");
    let gdn_layers = cfg.recurrent.iter().filter(|r| **r).count();
    let full_layers = cfg.n_layer - gdn_layers;
    println!(
        "config: n_layer={} gdn_layers={gdn_layers} full_layers={full_layers} n_embd={} n_head={} n_head_kv={} head_dim={} rot_dim={} ssm_groups={} ssm_v_heads={} ssm_state={}",
        cfg.n_layer, cfg.n_embd, cfg.n_head, cfg.n_head_kv, cfg.head_dim, cfg.rot_dim,
        cfg.ssm_groups, cfg.ssm_v_heads, cfg.ssm_state
    );

    // ------------------------------------------------------------------
    // Part A: GEMV chain over every real Q4_K/Q5_K/Q6_K 2-D tensor.
    // ------------------------------------------------------------------
    let bytes = gguf.bytes();
    struct Proj {
        name: String,
        dtype: DType,
        rows: usize,
        cols: usize,
        len: usize,
        weight: inf_engine::backend::wgpu_backend::GpuTensor,
    }
    let mut projs: Vec<Proj> = Vec::new();
    let mut total_gemv_bytes: u64 = 0;
    for t in gguf.meta().tensors.iter() {
        if t.dims.len() != 2
            || !matches!(t.dtype, DType::Q4K | DType::Q5K | DType::Q6K)
            || t.n_rows == 0
            || !t.n_cols.is_multiple_of(256)
        {
            continue;
        }
        let data = &bytes[t.start..t.start + t.len];
        let weight = backend.upload_cached(&t.name, t.dtype, t.n_rows, t.n_cols, data)?;
        total_gemv_bytes += t.len as u64;
        projs.push(Proj {
            name: t.name.clone(),
            dtype: t.dtype,
            rows: t.n_rows,
            cols: t.n_cols,
            len: t.len,
            weight,
        });
    }
    if projs.is_empty() {
        return Err("part A: no eligible Q4_K/Q5_K/Q6_K 2-D tensors".to_string());
    }
    println!(
        "part_a: tensors={} gemv_bytes={total_gemv_bytes} (expected {EXPECTED_GEMV_BYTES})",
        projs.len()
    );

    // Persistent activation buckets by dimension (created up front so
    // recording never allocates).
    let in_dims: HashSet<usize> = projs.iter().map(|p| p.cols).collect();
    let out_dims: HashSet<usize> = projs.iter().map(|p| p.rows).collect();
    let mut in_buckets: HashMap<usize, SpikeBuffer> = HashMap::new();
    for &dim in &in_dims {
        let buf = backend.spike_alloc_f32(dim)?;
        let mut lcg = Lcg(0xA11CE ^ (dim as u64).wrapping_mul(0x9E37_79B9));
        let x: Vec<f32> = (0..dim).map(|_| lcg.next_f32() * 0.01).collect();
        backend.spike_write_f32(&buf, &x)?;
        in_buckets.insert(dim, buf);
    }
    let mut out_buckets: HashMap<usize, SpikeBuffer> = HashMap::new();
    for &dim in &out_dims {
        out_buckets.insert(dim, backend.spike_alloc_f32(dim)?);
    }
    let record_part_a = |backend: &WgpuBackend,
                         projs: &[Proj],
                         in_buckets: &HashMap<usize, SpikeBuffer>,
                         out_buckets: &HashMap<usize, SpikeBuffer>|
     -> Result<inf_engine::backend::wgpu_backend::DeviceChain, String> {
        let mut chain = backend.spike_chain();
        let mut prev: Option<SpikeBuffer> = None;
        for p in projs {
            let input = match &prev {
                Some(prev_buf) if prev_buf.len_elems() == p.cols => prev_buf.clone(),
                _ => in_buckets
                    .get(&p.cols)
                    .ok_or_else(|| format!("part A: no input bucket for {} cols", p.cols))?
                    .clone(),
            };
            let out = out_buckets
                .get(&p.rows)
                .ok_or_else(|| format!("part A: no output bucket for {} rows", p.rows))?
                .clone();
            chain.record_gemv2(backend, &p.name, &p.weight, &input, &out)?;
            prev = Some(out);
        }
        Ok(chain)
    };

    // Correctness anchor: device gemv2 (with device quantize) vs the
    // sync host-quantized matvec_gemv2 on the largest tensor per dtype.
    for dtype in [DType::Q4K, DType::Q5K, DType::Q6K] {
        let Some(p) = projs
            .iter()
            .filter(|p| p.dtype == dtype)
            .max_by_key(|p| p.len)
        else {
            continue;
        };
        let data = &bytes[gguf
            .meta()
            .tensors
            .iter()
            .find(|t| t.name == p.name)
            .ok_or_else(|| format!("part A anchor: {} missing in meta", p.name))?
            .start
            ..gguf
                .meta()
                .tensors
                .iter()
                .find(|t| t.name == p.name)
                .expect("found above")
                .start
                + p.len];
        let mut lcg = Lcg(0xBEEF ^ (p.rows as u64) ^ ((p.cols as u64) << 17));
        let x: Vec<f32> = (0..p.cols).map(|_| lcg.next_f32() * 0.01).collect();
        let mut want = vec![0.0f32; p.rows];
        backend.matvec_gemv2(&p.name, p.dtype, data, p.rows, &x, 1, &mut want)?;
        let in_buf = backend.spike_alloc_f32(p.cols)?;
        backend.spike_write_f32(&in_buf, &x)?;
        let out_buf = backend.spike_alloc_f32(p.rows)?;
        let mut chain = backend.spike_chain();
        chain.record_gemv2(&backend, &p.name, &p.weight, &in_buf, &out_buf)?;
        backend.spike_submit_wait(chain)?;
        let got = backend.spike_read_f32(&out_buf)?;
        let (cos, rel) = check_pair(
            &format!("part A anchor {} ({})", p.name, p.dtype.name()),
            &want,
            &got,
            0.999,
            1e-2,
        )?;
        // CPU reference anchor: scalar quant::dot_row per row (f32
        // activations, dequantized weights) vs the device output.
        let row_bytes = (p.cols / 256) * p.dtype.type_size();
        let cpu_ref: Vec<f32> = (0..p.rows)
            .map(|r| quant::dot_row(p.dtype, &data[r * row_bytes..(r + 1) * row_bytes], &x))
            .collect::<Result<Vec<f32>, String>>()?;
        let (cpu_cos, cpu_rel) = check_pair(
            &format!("part A cpu anchor {} ({})", p.name, p.dtype.name()),
            &cpu_ref,
            &got,
            0.999,
            1e-2,
        )?;
        println!(
            "part_a_anchor: {} {} rows={} cols={} sync_gpu_cosine={cos:.6} sync_gpu_rel_rms={rel:.3e} cpu_cosine={cpu_cos:.6} cpu_rel_rms={cpu_rel:.3e}",
            p.name,
            p.dtype.name(),
            p.rows,
            p.cols
        );
    }

    for _ in 0..warmup {
        let chain = record_part_a(&backend, &projs, &in_buckets, &out_buckets)?;
        backend.spike_submit_wait(chain)?;
    }
    let mut times = Vec::new();
    let mut record_times = Vec::new();
    for _ in 0..reps {
        let start = Instant::now();
        let chain = record_part_a(&backend, &projs, &in_buckets, &out_buckets)?;
        record_times.push(start.elapsed().as_secs_f64());
        backend.spike_submit_wait(chain)?;
        times.push(start.elapsed().as_secs_f64());
    }
    let chain = record_part_a(&backend, &projs, &in_buckets, &out_buckets)?;
    backend.spike_submit_wait(chain)?;
    for (dim, buf) in &out_buckets {
        let v = backend.spike_read_f32(buf)?;
        if !v.iter().all(|x| x.is_finite()) {
            return Err(format!("part A: non-finite output in {dim}-elem bucket"));
        }
    }
    let part_a_ms = median(times) * 1e3;
    let part_a_record_ms = median(record_times) * 1e3;
    let part_a_gb_s = total_gemv_bytes as f64 / (part_a_ms / 1e3) / 1e9;
    println!(
        "part_a_gemv_chain_ms={part_a_ms:.3} record_ms={part_a_record_ms:.3} bytes={total_gemv_bytes} gb_s={part_a_gb_s:.2} tensors={}",
        projs.len()
    );

    // ------------------------------------------------------------------
    // Part A2 (b3-1 spike): identical Part A chain (same tensors, same
    // bucket chaining, one submit per rep) but through record_gemv1
    // (llama mul_mat_vec-style mapping). Pre-stated kill line: the same
    // <= 7.5 ms/token over EXPECTED_GEMV_BYTES. Spike-only.
    // Facts (measured unless labeled code-derived): Part A2 issues 305 dispatches per rep for
    // this model — code-derived count, not logged (151 quantize + 151
    // GEMV + 3 extra token_embd row-chunks at the 65,504-row cap).
    // Host record at that count: finals record_ms 0.966–1.299 ms →
    // ≈3.2–4.3 µs/dispatch, so GPU time dominates and
    // dispatch-vs-streaming overhead is NOT isolated by these logs.
    // Part A2 always runs after Part A, so GPU clock warm-up may bias
    // same-run gemv1-vs-gemv2 deltas toward gemv1 — across the ten
    // full runs listed in MANIFEST.txt (finals, fix, fix2, fix3,
    // orchestrator-verify1-4): +2.0%..+28.1% (+ = gemv1 faster);
    // smoke variants −10.8%..+14.2%.
    // ------------------------------------------------------------------
    println!(
        "part_a2_config: wg_size={} rows_per_wg={} groups={} reduction=tree profile={}",
        GEMV1_WG_SIZE,
        GEMV1_ROWS_PER_WG,
        GEMV1_GROUPS,
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        }
    );
    let record_part_a2 = |backend: &WgpuBackend,
                          projs: &[Proj],
                          in_buckets: &HashMap<usize, SpikeBuffer>,
                          out_buckets: &HashMap<usize, SpikeBuffer>|
     -> Result<inf_engine::backend::wgpu_backend::DeviceChain, String> {
        let mut chain = backend.spike_chain();
        let mut prev: Option<SpikeBuffer> = None;
        for p in projs {
            let input = match &prev {
                Some(prev_buf) if prev_buf.len_elems() == p.cols => prev_buf.clone(),
                _ => in_buckets
                    .get(&p.cols)
                    .ok_or_else(|| format!("part A2: no input bucket for {} cols", p.cols))?
                    .clone(),
            };
            let out = out_buckets
                .get(&p.rows)
                .ok_or_else(|| format!("part A2: no output bucket for {} rows", p.rows))?
                .clone();
            chain.record_gemv1(backend, &p.name, &p.weight, &input, &out)?;
            prev = Some(out);
        }
        Ok(chain)
    };

    // Correctness anchors (hard-fail): record_gemv1 vs CPU
    // quant::dot_row and vs sync matvec_gemv2, largest tensor per dtype.
    for dtype in [DType::Q4K, DType::Q5K, DType::Q6K] {
        let Some(p) = projs
            .iter()
            .filter(|p| p.dtype == dtype)
            .max_by_key(|p| p.len)
        else {
            continue;
        };
        let meta = gguf
            .meta()
            .tensors
            .iter()
            .find(|t| t.name == p.name)
            .ok_or_else(|| format!("part A2 anchor: {} missing in meta", p.name))?;
        let data = &bytes[meta.start..meta.start + p.len];
        let mut lcg = Lcg(0xBEEF ^ (p.rows as u64) ^ ((p.cols as u64) << 17));
        let x: Vec<f32> = (0..p.cols).map(|_| lcg.next_f32() * 0.01).collect();
        let mut want_gemv2 = vec![0.0f32; p.rows];
        backend.matvec_gemv2(&p.name, p.dtype, data, p.rows, &x, 1, &mut want_gemv2)?;
        let row_bytes = (p.cols / 256) * p.dtype.type_size();
        let cpu_ref: Vec<f32> = (0..p.rows)
            .map(|r| quant::dot_row(p.dtype, &data[r * row_bytes..(r + 1) * row_bytes], &x))
            .collect::<Result<Vec<f32>, String>>()?;
        let in_buf = backend.spike_alloc_f32(p.cols)?;
        backend.spike_write_f32(&in_buf, &x)?;
        let out_buf = backend.spike_alloc_f32(p.rows)?;
        let mut chain = backend.spike_chain();
        chain.record_gemv1(&backend, &p.name, &p.weight, &in_buf, &out_buf)?;
        backend.spike_submit_wait(chain)?;
        let got = backend.spike_read_f32(&out_buf)?;
        let (cpu_cos, cpu_rel) = check_pair(
            &format!("part A2 cpu anchor {} ({})", p.name, p.dtype.name()),
            &cpu_ref,
            &got,
            0.999,
            1e-2,
        )?;
        let (g2_cos, g2_rel) = check_pair(
            &format!("part A2 sync-gemv2 anchor {} ({})", p.name, p.dtype.name()),
            &want_gemv2,
            &got,
            0.999,
            1e-2,
        )?;
        println!(
            "part_a2_anchor: {} {} rows={} cols={} cpu_cosine={cpu_cos:.6} cpu_rel_rms={cpu_rel:.3e} sync_gemv2_cosine={g2_cos:.6} sync_gemv2_rel_rms={g2_rel:.3e}",
            p.name,
            p.dtype.name(),
            p.rows,
            p.cols
        );
    }

    for _ in 0..warmup {
        let chain = record_part_a2(&backend, &projs, &in_buckets, &out_buckets)?;
        backend.spike_submit_wait(chain)?;
    }
    let mut times_a2 = Vec::new();
    let mut record_times_a2 = Vec::new();
    for _ in 0..reps {
        let start = Instant::now();
        let chain = record_part_a2(&backend, &projs, &in_buckets, &out_buckets)?;
        record_times_a2.push(start.elapsed().as_secs_f64());
        backend.spike_submit_wait(chain)?;
        times_a2.push(start.elapsed().as_secs_f64());
    }
    let chain = record_part_a2(&backend, &projs, &in_buckets, &out_buckets)?;
    backend.spike_submit_wait(chain)?;
    for (dim, buf) in &out_buckets {
        let v = backend.spike_read_f32(buf)?;
        if !v.iter().all(|x| x.is_finite()) {
            return Err(format!("part A2: non-finite output in {dim}-elem bucket"));
        }
    }
    let part_a2_ms = median(times_a2) * 1e3;
    let part_a2_record_ms = median(record_times_a2) * 1e3;
    let part_a2_gb_s = total_gemv_bytes as f64 / (part_a2_ms / 1e3) / 1e9;
    println!(
        "part_a2_gemv1_chain_ms={part_a2_ms:.3} record_ms={part_a2_record_ms:.3} bytes={total_gemv_bytes} gb_s={part_a2_gb_s:.2} tensors={}",
        projs.len()
    );

    // ------------------------------------------------------------------
    // Part B: batched GDN (gdn_layers x v_heads, 1 dispatch/layer).
    // ------------------------------------------------------------------
    let s = cfg.ssm_state;
    let groups = cfg.ssm_groups;
    let v_heads = cfg.ssm_v_heads;
    let scale_gdn = 1.0 / (s as f32).sqrt();
    let mut batched_stores = Vec::new();
    for _ in 0..gdn_layers {
        batched_stores.push(backend.spike_reserve_gdn_batched(v_heads, groups, s)?);
    }
    let make_gdn_inputs = |seed: u64| {
        let mut lcg = Lcg(seed);
        let k: Vec<f32> = (0..groups * s).map(|_| lcg.next_f32() * 0.05).collect();
        let v: Vec<f32> = (0..v_heads * s).map(|_| lcg.next_f32() * 0.05).collect();
        let q: Vec<f32> = (0..groups * s).map(|_| lcg.next_f32() * 0.05).collect();
        let gates: Vec<f32> = (0..v_heads)
            .map(|_| -lcg.next_f32().abs() * 0.4 - 0.01)
            .collect();
        let betas: Vec<f32> = (0..v_heads).map(|_| lcg.next_f32().abs()).collect();
        (k, v, q, gates, betas)
    };
    // Correctness vs per-head step, 3 steps, on 2 layers.
    for (layer, batched_store) in batched_stores.iter().take(2).enumerate() {
        let reference = backend.reserve_gdn(v_heads, s)?;
        let mut ref_out = vec![0.0f32; v_heads * s];
        for step in 0..3u64 {
            let (k, v, q, gates, betas) =
                make_gdn_inputs(0x600D ^ ((layer as u64) << 32) ^ step.wrapping_mul(7919));
            let mut got = vec![0.0f32; v_heads * s];
            batched_store.step_batched_sync(&k, &v, &q, &gates, &betas, scale_gdn, &mut got)?;
            for h in 0..v_heads {
                let kv = h % groups;
                let mut one = vec![0.0f32; s];
                reference.step(
                    h,
                    &k[kv * s..(kv + 1) * s],
                    &v[h * s..(h + 1) * s],
                    &q[kv * s..(kv + 1) * s],
                    gates[h],
                    betas[h],
                    scale_gdn,
                    &mut one,
                )?;
                ref_out[h * s..(h + 1) * s].copy_from_slice(&one);
            }
            let (cos, rel) = check_pair(
                &format!("part B layer {layer} step {step}"),
                &ref_out,
                &got,
                0.9999,
                1e-4,
            )?;
            println!(
                "part_b_correctness: layer={layer} step={step} cosine={cos:.6} rel_rms={rel:.3e}"
            );
        }
        let ref_state = reference.read_state(0)?;
        let bat_state = batched_store.read_state(0)?;
        let (scos, srel) = check_pair(
            &format!("part B layer {layer} state head 0"),
            &ref_state,
            &bat_state,
            0.9999,
            1e-4,
        )?;
        println!(
            "part_b_state_correctness: layer={layer} head=0 cosine={scos:.6} rel_rms={srel:.3e}"
        );
    }
    // Timing buffers (persistent, reused for every layer/rep).
    let gdn_k = backend.spike_alloc_f32(groups * s)?;
    let gdn_v = backend.spike_alloc_f32(v_heads * s)?;
    let gdn_q = backend.spike_alloc_f32(groups * s)?;
    let gdn_gates = backend.spike_alloc_f32(v_heads)?;
    let gdn_betas = backend.spike_alloc_f32(v_heads)?;
    let gdn_out = backend.spike_alloc_f32(v_heads * s)?;
    {
        let (k, v, q, gates, betas) = make_gdn_inputs(0xC0FFEE);
        backend.spike_write_f32(&gdn_k, &k)?;
        backend.spike_write_f32(&gdn_v, &v)?;
        backend.spike_write_f32(&gdn_q, &q)?;
        backend.spike_write_f32(&gdn_gates, &gates)?;
        backend.spike_write_f32(&gdn_betas, &betas)?;
    }
    let record_part_b = |backend: &WgpuBackend,
                         stores: &[BatchedGdnStore]|
     -> Result<inf_engine::backend::wgpu_backend::DeviceChain, String> {
        let mut chain = backend.spike_chain();
        for store in stores {
            store.record_step(
                &mut chain, &gdn_k, &gdn_v, &gdn_q, &gdn_gates, &gdn_betas, &gdn_out, scale_gdn,
            )?;
        }
        Ok(chain)
    };
    for _ in 0..warmup {
        let chain = record_part_b(&backend, &batched_stores)?;
        backend.spike_submit_wait(chain)?;
    }
    let mut times = Vec::new();
    let mut record_times = Vec::new();
    for _ in 0..reps {
        let start = Instant::now();
        let chain = record_part_b(&backend, &batched_stores)?;
        record_times.push(start.elapsed().as_secs_f64());
        backend.spike_submit_wait(chain)?;
        times.push(start.elapsed().as_secs_f64());
    }
    let part_b_ms = median(times) * 1e3;
    let part_b_record_ms = median(record_times) * 1e3;
    println!(
        "part_b_gdn_batched_ms={part_b_ms:.3} record_ms={part_b_record_ms:.3} layers={gdn_layers} heads={v_heads}"
    );

    // ------------------------------------------------------------------
    // Part C: attention at depth 2048 (6 full-attention layers).
    // ------------------------------------------------------------------
    let pos_c = 2048usize;
    let kv_dim = cfg.n_head_kv * cfg.head_dim;
    let q_stride = 2 * cfg.head_dim;
    let attn_scale = 1.0 / (cfg.head_dim as f32).sqrt();
    let kv = backend.spike_reserve_kv(full_layers, kv_dim, pos_c + 1)?;
    // Fill positions 0..2048 with distinct per-(layer,pos) rows via
    // host writes to the device KV buffers; position 2048 itself is
    // written device-to-device inside the chain (below).
    for layer in 0..full_layers {
        for pos in 0..pos_c {
            let mut lcg = Lcg(0xCAFE ^ ((layer as u64) << 40) ^ ((pos as u64) << 12) ^ 0x51);
            let krow: Vec<f32> = (0..kv_dim).map(|_| lcg.next_f32() * 0.02).collect();
            kv.write(layer, true, pos, &krow)?;
            let vrow: Vec<f32> = (0..kv_dim).map(|_| lcg.next_f32() * 0.02).collect();
            kv.write(layer, false, pos, &vrow)?;
        }
    }
    let q_host: Vec<f32> = {
        let mut lcg = Lcg(0x9A17);
        (0..cfg.n_head * q_stride)
            .map(|_| lcg.next_f32() * 0.02)
            .collect()
    };
    let q_buf = backend.spike_alloc_f32(q_host.len())?;
    backend.spike_write_f32(&q_buf, &q_host)?;
    let (kcur_host, vcur_host) = {
        let mut lcg = Lcg(0x2048);
        let k: Vec<f32> = (0..kv_dim).map(|_| lcg.next_f32() * 0.02).collect();
        let v: Vec<f32> = (0..kv_dim).map(|_| lcg.next_f32() * 0.02).collect();
        (k, v)
    };
    let kcur = backend.spike_alloc_f32(kv_dim)?;
    backend.spike_write_f32(&kcur, &kcur_host)?;
    let vcur = backend.spike_alloc_f32(kv_dim)?;
    backend.spike_write_f32(&vcur, &vcur_host)?;
    let mut attn_outs: Vec<SpikeBuffer> = Vec::new();
    for _ in 0..full_layers {
        attn_outs.push(backend.spike_alloc_f32(cfg.n_head * cfg.head_dim)?);
    }
    let record_part_c = |backend: &WgpuBackend,
                         kv: &SpikeKvStore,
                         attn_outs: &[SpikeBuffer]|
     -> Result<inf_engine::backend::wgpu_backend::DeviceChain, String> {
        let mut chain = backend.spike_chain();
        for (layer, out_buf) in attn_outs.iter().enumerate() {
            chain.record_kv_write(kv, layer, true, pos_c, &kcur)?;
            chain.record_kv_write(kv, layer, false, pos_c, &vcur)?;
            chain.record_attention_decode(
                backend,
                kv,
                &q_buf,
                out_buf,
                layer,
                pos_c,
                cfg.n_head,
                cfg.n_head_kv,
                cfg.head_dim,
                q_stride,
                cfg.head_dim as u32,
                attn_scale,
            )?;
        }
        Ok(chain)
    };
    backend.spike_submit_wait(record_part_c(&backend, &kv, &attn_outs)?)?;
    for (layer, out_buf) in attn_outs.iter().enumerate() {
        let got = backend.spike_read_f32(out_buf)?;
        let mut want = vec![0.0f32; cfg.n_head * cfg.head_dim];
        kv.attention_decode_sync(
            &q_host,
            layer,
            pos_c,
            cfg.n_head,
            cfg.n_head_kv,
            cfg.head_dim,
            q_stride,
            cfg.head_dim as u32,
            attn_scale,
            &mut want,
        )?;
        let (cos, rel) = check_pair(&format!("part C layer {layer}"), &want, &got, 0.999, 1e-3)?;
        println!("part_c_correctness: layer={layer} pos={pos_c} cosine={cos:.6} rel_rms={rel:.3e}");
    }
    for _ in 0..warmup {
        backend.spike_submit_wait(record_part_c(&backend, &kv, &attn_outs)?)?;
    }
    let mut times = Vec::new();
    let mut record_times = Vec::new();
    for _ in 0..reps {
        let start = Instant::now();
        let chain = record_part_c(&backend, &kv, &attn_outs)?;
        record_times.push(start.elapsed().as_secs_f64());
        backend.spike_submit_wait(chain)?;
        times.push(start.elapsed().as_secs_f64());
    }
    let part_c_ms = median(times) * 1e3;
    let part_c_record_ms = median(record_times) * 1e3;
    println!(
        "part_c_attention_ms={part_c_ms:.3} record_ms={part_c_record_ms:.3} layers={full_layers} pos={pos_c} kv_dim={kv_dim}"
    );

    // ------------------------------------------------------------------
    // Part D: RMSNorm + RoPE device variants at one token's counts.
    // Count source: arch/qwen35.rs decode path (see module docs).
    // ------------------------------------------------------------------
    let rms1024_count = 2 * cfg.n_layer + 1;
    let rms_qk_count = full_layers * (cfg.n_head + cfg.n_head_kv);
    let rms_gdn_count = gdn_layers * v_heads;
    let rope_count = 2 * full_layers;
    let eps = cfg.rms_eps;
    let alloc_fill = |n: usize, seed: u64, scale: f32| -> Result<SpikeBuffer, String> {
        let buf = backend.spike_alloc_f32(n)?;
        let mut lcg = Lcg(seed);
        let x: Vec<f32> = (0..n).map(|_| lcg.next_f32() * scale).collect();
        backend.spike_write_f32(&buf, &x)?;
        Ok(buf)
    };
    let rms_in1024 = alloc_fill(cfg.n_embd, 0xD1024, 0.05)?;
    let rms_out1024 = backend.spike_alloc_f32(cfg.n_embd)?;
    let rms_w1024 = alloc_fill(cfg.n_embd, 0xD1025, 0.5)?;
    let rms_in_qk = alloc_fill(cfg.head_dim, 0xD1256, 0.05)?;
    let rms_out_qk = backend.spike_alloc_f32(cfg.head_dim)?;
    let rms_w_qk = alloc_fill(cfg.head_dim, 0xD1257, 0.5)?;
    let rms_in_gdn = alloc_fill(s, 0xD1128, 0.05)?;
    let rms_out_gdn = backend.spike_alloc_f32(s)?;
    let rms_w_gdn = alloc_fill(s, 0xD1129, 0.5)?;
    let rope_q = alloc_fill(cfg.n_head * q_stride, 0xD2048, 0.05)?;
    let rope_k = alloc_fill(cfg.n_head_kv * cfg.head_dim, 0xD2256, 0.05)?;
    let half_rot = cfg.rot_dim / 2;
    let cos_host: Vec<f32> = (0..half_rot).map(|i| (0.01 * i as f32).cos()).collect();
    let sin_host: Vec<f32> = (0..half_rot).map(|i| (0.01 * i as f32).sin()).collect();
    let cos_buf = backend.spike_alloc_f32(half_rot)?;
    backend.spike_write_f32(&cos_buf, &cos_host)?;
    let sin_buf = backend.spike_alloc_f32(half_rot)?;
    backend.spike_write_f32(&sin_buf, &sin_host)?;

    // Correctness of each device variant vs the sync backend op.
    for (label, n) in [
        ("rms1024", cfg.n_embd),
        ("rms_qk", cfg.head_dim),
        ("rms_gdn", s),
    ] {
        let (xin, wbuf, outbuf) = match label {
            "rms1024" => (&rms_in1024, &rms_w1024, &rms_out1024),
            "rms_qk" => (&rms_in_qk, &rms_w_qk, &rms_out_qk),
            _ => (&rms_in_gdn, &rms_w_gdn, &rms_out_gdn),
        };
        let x_host = backend.spike_read_f32(xin)?;
        let w_host = backend.spike_read_f32(wbuf)?;
        let want = backend.rmsnorm(&x_host, &w_host, eps)?;
        let mut chain = backend.spike_chain();
        chain.record_rmsnorm(&backend, xin, wbuf, outbuf, eps)?;
        backend.spike_submit_wait(chain)?;
        let got = backend.spike_read_f32(outbuf)?;
        let _ = n;
        let (cos, rel) = check_pair(&format!("part D {label}"), &want, &got, 0.9999, 1e-3)?;
        println!("part_d_correctness: {label} cosine={cos:.6} rel_rms={rel:.3e}");
    }
    {
        let mut x_host = backend.spike_read_f32(&rope_q)?;
        backend.rope(
            &mut x_host,
            &cos_host,
            &sin_host,
            cfg.n_head,
            cfg.head_dim,
            cfg.rot_dim,
            q_stride,
        )?;
        // The sync rope above mutated only the host copy; the device
        // buffer still holds the unrotated values, which this chain
        // now ropes in place.
        let mut chain = backend.spike_chain();
        chain.record_rope(
            &backend,
            &rope_q,
            &cos_buf,
            &sin_buf,
            cfg.n_head,
            cfg.head_dim,
            cfg.rot_dim,
            q_stride,
        )?;
        backend.spike_submit_wait(chain)?;
        let got = backend.spike_read_f32(&rope_q)?;
        let (cos, rel) = check_pair("part D rope_q", &x_host, &got, 0.9999, 1e-4)?;
        println!("part_d_correctness: rope_q cosine={cos:.6} rel_rms={rel:.3e}");
    }

    let record_part_d =
        |backend: &WgpuBackend| -> Result<inf_engine::backend::wgpu_backend::DeviceChain, String> {
            let mut chain = backend.spike_chain();
            for _ in 0..rms1024_count {
                chain.record_rmsnorm(backend, &rms_in1024, &rms_w1024, &rms_out1024, eps)?;
            }
            for _ in 0..rms_qk_count {
                chain.record_rmsnorm(backend, &rms_in_qk, &rms_w_qk, &rms_out_qk, eps)?;
            }
            for _ in 0..rms_gdn_count {
                chain.record_rmsnorm(backend, &rms_in_gdn, &rms_w_gdn, &rms_out_gdn, eps)?;
            }
            for _ in 0..full_layers {
                chain.record_rope(
                    backend,
                    &rope_q,
                    &cos_buf,
                    &sin_buf,
                    cfg.n_head,
                    cfg.head_dim,
                    cfg.rot_dim,
                    q_stride,
                )?;
                chain.record_rope(
                    backend,
                    &rope_k,
                    &cos_buf,
                    &sin_buf,
                    cfg.n_head_kv,
                    cfg.head_dim,
                    cfg.rot_dim,
                    cfg.head_dim,
                )?;
            }
            Ok(chain)
        };
    for _ in 0..warmup {
        backend.spike_submit_wait(record_part_d(&backend)?)?;
    }
    let mut times = Vec::new();
    let mut record_times = Vec::new();
    for _ in 0..reps {
        let start = Instant::now();
        let chain = record_part_d(&backend)?;
        record_times.push(start.elapsed().as_secs_f64());
        backend.spike_submit_wait(chain)?;
        times.push(start.elapsed().as_secs_f64());
    }
    let part_d_ms = median(times) * 1e3;
    let part_d_record_ms = median(record_times) * 1e3;
    println!(
        "part_d_rmsnorm_rope_ms={part_d_ms:.3} record_ms={part_d_record_ms:.3} rms1024={rms1024_count} rms_qk={rms_qk_count} rms_gdn={rms_gdn_count} rope={rope_count}"
    );

    // ------------------------------------------------------------------
    let other_ms = part_b_ms + part_c_ms + part_d_ms;
    let gemv_ok = part_a_ms <= GEMV_KILL_MS;
    let gemv1_ok = part_a2_ms <= GEMV_KILL_MS;
    let other_ok = other_ms <= OTHER_KILL_MS;
    println!(
        "verdict_gemv: {} (gemv_ms={part_a_ms:.3} <= {GEMV_KILL_MS}?)",
        if gemv_ok { "pass" } else { "fail" }
    );
    println!(
        "verdict_gemv1: {} (gemv1_ms={part_a2_ms:.3} <= {GEMV_KILL_MS}?)",
        if gemv1_ok { "pass" } else { "fail" }
    );
    println!(
        "verdict_other: {} (other_ms={other_ms:.3} <= {OTHER_KILL_MS}? b={part_b_ms:.3} c={part_c_ms:.3} d={part_d_ms:.3})",
        if other_ok { "pass" } else { "fail" }
    );
    if gemv_ok && gemv1_ok && other_ok {
        println!(
            "verdict: PASS (projected_gemv2based={:.3} ms/token projected_gemv1based={:.3} ms/token <= 10 ms/token)",
            part_a_ms + other_ms,
            part_a2_ms + other_ms
        );
    } else {
        println!(
            "verdict: KILL (projected_gemv2based={:.3} ms/token projected_gemv1based={:.3} ms/token; gemv_ok={gemv_ok} gemv1_ok={gemv1_ok} other_ok={other_ok})",
            part_a_ms + other_ms,
            part_a2_ms + other_ms
        );
    }
    Ok(())
}
