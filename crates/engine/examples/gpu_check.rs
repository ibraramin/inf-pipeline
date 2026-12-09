//! GPU smoke check: verify the wgpu backend against the CPU reference.
//!
//! Without `--model`, runs one synthetic Q4_K GEMV. With `--model`, samples
//! up to 24 two-dimensional tensors and compares wgpu vs `ops::matvec`.
//! Exit code is nonzero when any sampled tensor scores cosine <= 0.999.

use std::process::ExitCode;

use half::f16;
use inf_engine::backend::{Backend, WgpuBackend};
use inf_engine::gguf::Gguf;
use inf_engine::ops;
use inf_engine::parity;

struct Lcg(u64);

impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn next_f32(&mut self) -> f32 {
        let u = self.next_u32() >> 8;
        (u as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn byte(&mut self) -> u8 {
        (self.next_u32() & 0xff) as u8
    }
    fn small_scale(&mut self) -> f32 {
        0.001 + (self.next_u32() % 1000) as f32 * 1e-5
    }
}

fn build_q4_k(lcg: &mut Lcg, rows: usize, cols: usize) -> Vec<u8> {
    let mut data = Vec::new();
    for _ in 0..(rows * cols / 256) {
        data.extend_from_slice(&f16::from_f32(lcg.small_scale()).to_bits().to_le_bytes());
        data.extend_from_slice(
            &f16::from_f32(lcg.small_scale() * 0.5)
                .to_bits()
                .to_le_bytes(),
        );
        for _ in 0..12 {
            data.push(lcg.byte());
        }
        for _ in 0..128 {
            data.push(lcg.byte());
        }
    }
    data
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("gpu_check: {message}");
            ExitCode::FAILURE
        }
    }
}

fn cosine_str(a: &[f32], b: &[f32]) -> Result<f32, String> {
    parity::cosine(a, b).map_err(|e| e.to_string())
}

fn check_one(
    backend: &WgpuBackend,
    name: &str,
    dtype: inf_engine::DType,
    data: &[u8],
    rows: usize,
    cols: usize,
    seed: u64,
) -> Result<f32, String> {
    let mut lcg = Lcg(seed);
    let x: Vec<f32> = (0..cols).map(|_| lcg.next_f32()).collect();
    let mut cpu = vec![0.0f32; rows];
    ops::matvec(dtype, data, rows, &x, &mut cpu)?;
    let mut gpu = vec![0.0f32; rows];
    backend.matvec(name, dtype, data, rows, &x, &mut gpu)?;
    if !gpu.iter().all(|v| v.is_finite()) {
        return Err(format!("{name}: gpu output non-finite"));
    }
    cosine_str(&cpu, &gpu)
}

fn run() -> Result<(), String> {
    let mut model: Option<String> = None;
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--model" => {
                model = Some(
                    it.next()
                        .ok_or_else(|| "missing value for --model".to_string())?,
                );
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }

    let backend = WgpuBackend::new()?;
    let info = backend.info();
    println!(
        "backend: {} ({} / {}, max_binding {} B, max_buffer {} B, vram {} B)",
        info.kind,
        info.device_name,
        info.backend,
        info.max_storage_buffer_binding_size,
        info.max_buffer_size,
        info.vram_bytes
    );

    let mut all_pass = true;
    match model {
        None => {
            let mut lcg = Lcg(42);
            let (rows, cols) = (33usize, 1024usize);
            let data = build_q4_k(&mut lcg, rows, cols);
            let cos = check_one(
                &backend,
                "synthetic-q4k",
                inf_engine::DType::Q4K,
                &data,
                rows,
                cols,
                4242,
            )?;
            println!(
                "synthetic-q4k {} rows={rows} cols={cols} cosine={cos:.6}",
                inf_engine::DType::Q4K.name()
            );
            if cos <= 0.999 {
                all_pass = false;
            }
        }
        Some(path) => {
            let gguf = Gguf::open(&path).map_err(|e| e.to_string())?;
            let tensors: Vec<_> = gguf
                .meta()
                .tensors
                .iter()
                .filter(|t| {
                    t.dims.len() == 2
                        && backend.supports_dtype(t.dtype)
                        && t.n_cols.is_multiple_of(t.dtype.block_size())
                        && t.n_rows > 0
                })
                .collect();
            if tensors.is_empty() {
                return Err("no eligible 2-D tensors found in model".to_string());
            }
            // Prefer wide tensors (n_cols >= 128, real projections); fill
            // with narrower ones only when fewer than 24 wide candidates.
            let wide: Vec<_> = tensors
                .iter()
                .filter(|t| t.n_cols >= 128)
                .copied()
                .collect();
            let pool: &[&inf_engine::TensorInfo] = if wide.len() >= 24 { &wide } else { &tensors };
            let sampled: Vec<_> = if pool.len() <= 24 {
                pool.to_vec()
            } else {
                (0..24).map(|i| pool[i * pool.len() / 24]).collect()
            };
            let bytes = gguf.bytes();
            let mut worst = f32::INFINITY;
            for tensor in &sampled {
                let data = &bytes[tensor.start..tensor.start + tensor.len];
                let seed = (tensor.n_cols as u64)
                    .wrapping_mul(31)
                    .wrapping_add(tensor.n_rows as u64)
                    .wrapping_add(7);
                let cos = check_one(
                    &backend,
                    &tensor.name,
                    tensor.dtype,
                    data,
                    tensor.n_rows,
                    tensor.n_cols,
                    seed,
                )?;
                if cos < worst {
                    worst = cos;
                }
                println!(
                    "{} {} rows={} cols={} cosine={cos:.6}",
                    tensor.name,
                    tensor.dtype.name(),
                    tensor.n_rows,
                    tensor.n_cols
                );
                if cos <= 0.999 {
                    all_pass = false;
                }
            }
            println!("checked {} tensors, worst cosine={worst:.6}", sampled.len());
        }
    }
    if !all_pass {
        return Err("gpu_check: cosine at or below 0.999".to_string());
    }
    println!("gpu_check: PASS");
    Ok(())
}
