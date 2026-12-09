//! wgpu GPU backend (P4a): GEMV for Q8_0/Q4_K/Q5_K/Q6_K/F32/BF16 weights, RMSNorm,
//! partial RoPE and a GPU KV store.
//!
//! RMSNorm/RoPE upload fresh buffers per call in P4a (acceptable for the
//! foundations slice; persistent activations land with the graph work).
//! Weights go through a slab allocator with a per-key cache, so the engine
//! uploads each tensor once and reuses it across tokens.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};

use crate::backend::{check_matvec, check_rope, Backend, BackendInfo, KvStore};
use crate::gguf::DType;
use crate::quant::{self, Activation};

/// Floor for slab/chunk alignment; the effective alignment is
/// `max(256, limits.min_storage_buffer_offset_alignment)`.
const SLAB_ALIGNMENT: u64 = 256;
const MAX_DISPATCH_WORKGROUPS: u32 = 65535;
const MAX_SLICE_WRITE: usize = 16 << 20;
const DEFAULT_SLAB_CAP: u64 = 64 << 20;
const MIN_SLAB_BYTES: u64 = 1 << 20;

fn align_up(value: u64, alignment: u64) -> u64 {
    value.div_ceil(alignment) * alignment
}

/// Split `total` workgroups into (offset, count) dispatches of at most
/// 65535 workgroups each (the wgpu dispatch-dimension limit).
fn dispatch_chunks(total: u32) -> Vec<(u32, u32)> {
    let mut chunks = Vec::new();
    let mut offset = 0u32;
    while offset < total {
        let count = (total - offset).min(MAX_DISPATCH_WORKGROUPS);
        chunks.push((offset, count));
        offset += count;
    }
    chunks
}

/// Drain `list`, returning Err(first) when non-empty.
fn drain_error_list(list: &Arc<Mutex<Vec<String>>>) -> Result<(), String> {
    let mut errors = list.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if errors.is_empty() {
        Ok(())
    } else {
        let first = errors.first().cloned().unwrap_or_default();
        errors.clear();
        Err(format!("wgpu uncaptured error: {first}"))
    }
}

fn f32_slice_to_bytes(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() * 4);
    for v in x {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Write `data` into `buffer` at `offset` in <=16 MiB chunks.
fn write_chunks(queue: &wgpu::Queue, buffer: &wgpu::Buffer, offset: u64, data: &[u8]) {
    if data.is_empty() {
        return;
    }
    for (i, chunk) in data.chunks(MAX_SLICE_WRITE).enumerate() {
        queue.write_buffer(buffer, offset + (i * MAX_SLICE_WRITE) as u64, chunk);
    }
}

fn create_storage_buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    extra_usage: wgpu::BufferUsages,
) -> Result<wgpu::Buffer, String> {
    if size == 0 {
        return Err(format!("wgpu: empty buffer for {label}"));
    }
    Ok(device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra_usage,
        mapped_at_creation: false,
    }))
}

/// Read `n` f32 values back from `buffer` at `offset_bytes` (blocking).
fn read_f32_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
    offset_bytes: u64,
    n: usize,
) -> Result<Vec<f32>, String> {
    if n == 0 {
        return Ok(Vec::new());
    }
    let size = (n as u64)
        .checked_mul(4)
        .ok_or_else(|| "wgpu readback: size overflow".to_string())?;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("inf-readback"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("inf-readback"),
    });
    encoder.copy_buffer_to_buffer(buffer, offset_bytes, &staging, 0, size);
    queue.submit(std::iter::once(encoder.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = mpsc::channel::<Result<(), wgpu::BufferAsyncError>>();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    let map_result = match device.poll(wgpu::PollType::wait_indefinitely()) {
        Ok(_) => rx
            .recv()
            .map_err(|_| "wgpu readback: map callback dropped".to_string())?,
        Err(wgpu::PollError::CantWait) => {
            // Platform cannot block in poll; spin on Poll until callback.
            loop {
                match rx.recv_timeout(std::time::Duration::from_millis(1)) {
                    Ok(result) => break result,
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        let _ = device.poll(wgpu::PollType::Poll);
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => {
                        return Err("wgpu readback: map callback dropped".to_string());
                    }
                }
            }
        }
        Err(e) => return Err(format!("wgpu poll failed: {e}")),
    };
    map_result.map_err(|e| format!("wgpu readback map failed: {e}"))?;
    let data = slice
        .get_mapped_range()
        .map_err(|e| format!("wgpu readback: cannot get mapped range: {e}"))?;
    let mut out = Vec::with_capacity(n);
    for chunk in data.chunks_exact(4) {
        out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
    }
    drop(data);
    staging.unmap();
    Ok(out)
}

struct Slab {
    buffer: wgpu::Buffer,
    capacity: u64,
    used: u64,
}

#[derive(Clone)]
pub struct GpuTensor {
    pub buffer: wgpu::Buffer,
    pub offset: u64,
    pub len: usize,
    pub dtype: DType,
    pub n_rows: usize,
    pub n_cols: usize,
}

struct WeightStore {
    slabs: Vec<Slab>,
    cache: HashMap<String, GpuTensor>,
    live_bytes: u64,
    reserved_bytes: u64,
    slab_bytes: u64,
    max_buffer_size: u64,
    alignment: u64,
}

struct Pipelines {
    gemv_q8_0: wgpu::ComputePipeline,
    gemv_q4_k: wgpu::ComputePipeline,
    gemv_q5_k: wgpu::ComputePipeline,
    gemv_bf16: wgpu::ComputePipeline,
    gemv_q6_k: wgpu::ComputePipeline,
    gemv_f32: wgpu::ComputePipeline,
    rmsnorm: wgpu::ComputePipeline,
    rope: wgpu::ComputePipeline,
}

fn make_pipeline(
    device: &wgpu::Device,
    label: &str,
    wgsl: &str,
) -> Result<wgpu::ComputePipeline, String> {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let compilation = pollster::block_on(module.get_compilation_info());
    let mut errors = Vec::new();
    for message in &compilation.messages {
        if message.message_type == wgpu::CompilationMessageType::Error {
            let loc = message
                .location
                .map(|l| format!("{}:{}", l.line_number, l.line_position))
                .unwrap_or_else(|| "?".to_string());
            errors.push(format!("{loc} {}", message.message));
        } else {
            eprintln!("wgpu shader {label}: {}", message.message);
        }
    }
    if !errors.is_empty() {
        return Err(format!(
            "wgpu shader {label} failed to compile: {}",
            errors.join("; ")
        ));
    }
    Ok(
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        }),
    )
}

/// GPU backend handle.
///
/// Single-model: a `WgpuBackend` must not be reused across models. The
/// weight cache keys tensors by (name, dtype, shape, len), and `data` for a
/// given key must never change for the backend instance's lifetime.
pub struct WgpuBackend {
    device: wgpu::Device,
    queue: wgpu::Queue,
    device_name: String,
    backend_name: String,
    limits: wgpu::Limits,
    pipelines: Pipelines,
    store: Mutex<WeightStore>,
    kv_reserved_bytes: Arc<AtomicU64>,
    slab_alignment: u64,
    uncaptured: Arc<Mutex<Vec<String>>>,
}

impl WgpuBackend {
    /// Create a backend on the first discrete GPU adapter (else first adapter).
    pub fn new() -> Result<Self, String> {
        Self::new_inner(None)
    }

    /// Like [`Self::new`] but with a fixed weight-slab size (used by tests to
    /// force multiple slabs with small uploads).
    pub fn new_with_slab_bytes(slab_bytes: usize) -> Result<Self, String> {
        if slab_bytes == 0 {
            return Err("wgpu: slab_bytes must be positive".to_string());
        }
        Self::new_inner(Some(slab_bytes as u64))
    }

    fn new_inner(slab_override: Option<u64>) -> Result<Self, String> {
        let mut instance_desc = wgpu::InstanceDescriptor::new_without_display_handle();
        instance_desc.backends = wgpu::Backends::PRIMARY;
        let instance = wgpu::Instance::new(instance_desc);
        let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::PRIMARY));
        if adapters.is_empty() {
            return Err("wgpu: no adapter available".to_string());
        }
        let mut chosen: Option<wgpu::Adapter> = None;
        for adapter in &adapters {
            if adapter.get_info().device_type == wgpu::DeviceType::DiscreteGpu {
                chosen = Some(adapter.clone());
                break;
            }
        }
        let adapter = chosen.unwrap_or_else(|| adapters[0].clone());
        let info = adapter.get_info();
        let limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: "inf-engine".into(),
            required_features: wgpu::Features::empty(),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .map_err(|e| format!("wgpu: request_device failed: {e}"))?;

        let uncaptured: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        {
            let sink = Arc::clone(&uncaptured);
            device.on_uncaptured_error(Arc::new(move |error: wgpu::Error| {
                eprintln!("wgpu uncaptured error: {error}");
                sink.lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .push(format!("{error}"));
            }));
        }

        let pipelines = Pipelines {
            gemv_q8_0: make_pipeline(&device, "gemv_q8_0", include_str!("shaders/gemv_q8_0.wgsl"))?,
            gemv_q4_k: make_pipeline(&device, "gemv_q4_k", include_str!("shaders/gemv_q4_k.wgsl"))?,
            gemv_q5_k: make_pipeline(&device, "gemv_q5_k", include_str!("shaders/gemv_q5_k.wgsl"))?,
            gemv_bf16: make_pipeline(&device, "gemv_bf16", include_str!("shaders/gemv_bf16.wgsl"))?,
            gemv_q6_k: make_pipeline(&device, "gemv_q6_k", include_str!("shaders/gemv_q6_k.wgsl"))?,
            gemv_f32: make_pipeline(&device, "gemv_f32", include_str!("shaders/gemv_f32.wgsl"))?,
            rmsnorm: make_pipeline(&device, "rmsnorm", include_str!("shaders/rmsnorm.wgsl"))?,
            rope: make_pipeline(&device, "rope", include_str!("shaders/rope.wgsl"))?,
        };

        let max_buffer = limits.max_buffer_size;
        let slab_alignment = SLAB_ALIGNMENT.max(limits.min_storage_buffer_offset_alignment as u64);
        let slab_bytes = match slab_override {
            Some(n) => n.min(max_buffer.max(1)),
            None => {
                let dflt = DEFAULT_SLAB_CAP.min(max_buffer);
                dflt.max(MIN_SLAB_BYTES.min(max_buffer))
            }
        };

        Ok(Self {
            device,
            queue,
            device_name: info.name.clone(),
            backend_name: format!("{:?}", info.backend),
            limits,
            pipelines,
            store: Mutex::new(WeightStore {
                slabs: Vec::new(),
                cache: HashMap::new(),
                live_bytes: 0,
                reserved_bytes: 0,
                slab_bytes,
                max_buffer_size: max_buffer,
                alignment: slab_alignment,
            }),
            kv_reserved_bytes: Arc::new(AtomicU64::new(0)),
            slab_alignment,
            uncaptured,
        })
    }

    fn lock_store(&self) -> std::sync::MutexGuard<'_, WeightStore> {
        self.store
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Return (and clear) the first uncaptured wgpu error recorded since
    /// the last drain, if any. Sequential use is assumed: operations drain
    /// at entry (stale errors surface on the next call) and at exit.
    pub fn drain_uncaptured(&self) -> Result<(), String> {
        drain_error_list(&self.uncaptured)
    }

    fn check_binding(&self, what: &str, bytes: u64) -> Result<(), String> {
        let cap = self.limits.max_storage_buffer_binding_size;
        if bytes > cap {
            return Err(format!(
                "wgpu {what}: {bytes} bytes exceeds storage binding cap {cap}"
            ));
        }
        Ok(())
    }

    /// Number of weight slabs allocated so far.
    pub fn slab_count(&self) -> usize {
        self.lock_store().slabs.len()
    }

    /// Upload `data` under `key` (cache hit returns the existing tensor).
    ///
    /// The cache key is composite: `{key}|{dtype:?}|{n_rows}x{n_cols}|{len}`.
    /// `data` for a given key must never change (single-model backend).
    pub fn upload_cached(
        &self,
        key: &str,
        dtype: DType,
        n_rows: usize,
        n_cols: usize,
        data: &[u8],
    ) -> Result<GpuTensor, String> {
        if data.is_empty() {
            return Err(format!("wgpu upload: empty tensor {key:?}"));
        }
        let composite = format!("{key}|{dtype:?}|{n_rows}x{n_cols}|{}", data.len());
        let mut store = self.lock_store();
        let alignment = store.alignment;
        if let Some(existing) = store.cache.get(&composite) {
            if existing.dtype != dtype
                || existing.n_rows != n_rows
                || existing.n_cols != n_cols
                || existing.len != data.len()
            {
                return Err(format!(
                    "wgpu upload: cached tensor {composite:?} shape mismatch"
                ));
            }
            return Ok(existing.clone());
        }
        // Quantized shaders read the slab as u32 words, so reserve a
        // 4-byte-padded allocation (live_bytes still counts raw bytes).
        let alloc_len = align_up(data.len() as u64, 4);
        if alloc_len > store.max_buffer_size {
            return Err(format!(
                "wgpu upload: tensor {key:?} is {} bytes (alloc {alloc_len}), over max_buffer_size {}",
                data.len(),
                store.max_buffer_size
            ));
        }

        let aligned_len = align_up(alloc_len, alignment);
        // Fit into the current slab if possible.
        let needs_new = match store.slabs.last() {
            None => true,
            Some(slab) => align_up(slab.used, alignment) + alloc_len > slab.capacity,
        };
        if needs_new {
            let mut slab_size = aligned_len.max(store.slab_bytes);
            if slab_size > store.max_buffer_size {
                slab_size = alloc_len;
            }
            if slab_size == 0 {
                slab_size = alignment;
            }
            let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("inf-weights-slab"),
                size: slab_size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            store.reserved_bytes += slab_size;
            store.slabs.push(Slab {
                buffer,
                capacity: slab_size,
                used: 0,
            });
        }
        let (buffer, offset) = {
            let slab = store.slabs.last_mut().expect("slab just ensured");
            let offset = align_up(slab.used, alignment);
            slab.used = offset + alloc_len;
            (slab.buffer.clone(), offset)
        };
        // `queue.write_buffer` requires a 4-byte-multiple copy size; the
        // slab allocation is already 4-byte padded, so zero-pad the tail.
        let mut padded: Vec<u8>;
        let data_to_write: &[u8] = if !data.len().is_multiple_of(4) {
            padded = data.to_vec();
            padded.resize(alloc_len as usize, 0);
            &padded
        } else {
            data
        };
        write_chunks(&self.queue, &buffer, offset, data_to_write);
        let tensor = GpuTensor {
            buffer,
            offset,
            len: data.len(),
            dtype,
            n_rows,
            n_cols,
        };
        store.live_bytes += data.len() as u64;
        store.cache.insert(composite, tensor.clone());
        Ok(tensor)
    }

    fn gemv_pipeline(&self, dtype: DType) -> Option<&wgpu::ComputePipeline> {
        match dtype {
            DType::Q8_0 => Some(&self.pipelines.gemv_q8_0),
            DType::Q4K => Some(&self.pipelines.gemv_q4_k),
            DType::Q5K => Some(&self.pipelines.gemv_q5_k),
            DType::Q6K => Some(&self.pipelines.gemv_q6_k),
            DType::F32 => Some(&self.pipelines.gemv_f32),
            DType::BF16 => Some(&self.pipelines.gemv_bf16),
            _ => None,
        }
    }

    fn activation_bytes(dtype: DType, x: &[f32]) -> Result<(Vec<u8>, bool), String> {
        // Returns (bytes, is_f32_activation).
        match quant::quantize_activation(dtype, x) {
            Some(Activation::Q8_0(bytes)) | Some(Activation::Q8K(bytes)) => Ok((bytes, false)),
            None => {
                if matches!(dtype, DType::F32 | DType::BF16) {
                    Ok((f32_slice_to_bytes(x), true))
                } else {
                    Err(format!("wgpu gemv: unsupported dtype {}", dtype.name()))
                }
            }
        }
    }

    fn upload_fresh(
        &self,
        label: &str,
        data: &[u8],
        extra_usage: wgpu::BufferUsages,
    ) -> Result<wgpu::Buffer, String> {
        let buffer = create_storage_buffer(&self.device, label, data.len() as u64, extra_usage)?;
        write_chunks(&self.queue, &buffer, 0, data);
        Ok(buffer)
    }

    fn make_params_buffer(&self, words: &[u32]) -> wgpu::Buffer {
        let size = align_up((words.len() as u64) * 4, 16).max(16);
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("inf-params"),
            size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        self.queue.write_buffer(&buffer, 0, &bytes);
        buffer
    }
}

impl Backend for WgpuBackend {
    fn kind(&self) -> &'static str {
        "wgpu"
    }

    fn info(&self) -> BackendInfo {
        let store = self.lock_store();
        BackendInfo {
            kind: "wgpu".to_string(),
            device_name: self.device_name.clone(),
            backend: self.backend_name.clone(),
            max_storage_buffer_binding_size: self.limits.max_storage_buffer_binding_size,
            max_buffer_size: self.limits.max_buffer_size,
            vram_bytes: store.reserved_bytes + self.kv_reserved_bytes.load(Ordering::Relaxed),
            live_tensor_bytes: store.live_bytes,
        }
    }

    fn supports_dtype(&self, d: DType) -> bool {
        matches!(
            d,
            DType::Q8_0 | DType::Q4K | DType::Q5K | DType::Q6K | DType::F32 | DType::BF16
        )
    }

    fn matvec(
        &self,
        key: &str,
        dtype: DType,
        data: &[u8],
        n_rows: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        self.drain_uncaptured()?;
        let row_bytes = check_matvec(dtype, data, n_rows, x, out)?;
        if n_rows == 0 {
            return Ok(());
        }
        if x.is_empty() {
            for v in out.iter_mut() {
                *v = 0.0;
            }
            return Ok(());
        }
        if !self.supports_dtype(dtype) {
            return Err(format!(
                "wgpu gemv: unsupported dtype {} for {key:?}",
                dtype.name()
            ));
        }
        let Some(pipeline) = self.gemv_pipeline(dtype) else {
            return Err(format!("wgpu gemv: no pipeline for {}", dtype.name()));
        };

        self.check_binding("gemv: single row", row_bytes as u64)?;
        let tensor = self.upload_cached(key, dtype, n_rows, x.len(), data)?;
        let (mut act_bytes, is_f32_act) = Self::activation_bytes(dtype, x)?;
        if !is_f32_act {
            // Quantized shaders read activations as packed u32 words.
            let padded = align_up(act_bytes.len() as u64, 4) as usize;
            act_bytes.resize(padded, 0);
        }
        if (act_bytes.len() as u64) > self.limits.max_buffer_size {
            return Err("wgpu gemv: activation exceeds max_buffer_size".to_string());
        }
        if (n_rows as u64) * 4 > self.limits.max_buffer_size {
            return Err("wgpu gemv: output exceeds max_buffer_size".to_string());
        }
        self.check_binding("gemv activation", act_bytes.len() as u64)?;
        self.check_binding("gemv output", (n_rows as u64) * 4)?;
        let act_buffer =
            self.upload_fresh("inf-activation", &act_bytes, wgpu::BufferUsages::empty())?;
        let out_buffer = create_storage_buffer(
            &self.device,
            "inf-gemv-out",
            (n_rows as u64) * 4,
            wgpu::BufferUsages::COPY_SRC,
        )?;

        // Chunk rows so each weights binding fits the binding-size cap, and
        // so chunk start offsets stay 256-byte aligned (storage offset
        // alignment): chunk_rows is a multiple of the alignment quantum.
        let binding_cap = (self.limits.max_storage_buffer_binding_size.min(64 << 20)) as usize;
        let cap_rows = if binding_cap == 0 {
            1usize
        } else {
            (binding_cap / row_bytes).max(1)
        };
        let alignment = usize::try_from(self.slab_alignment)
            .map_err(|_| "wgpu gemv: slab alignment overflow".to_string())?;
        let quantum = alignment / gcd(row_bytes, alignment);
        // Dispatch x-dimension is capped at 65535 workgroups.
        let dispatch_cap = ((MAX_DISPATCH_WORKGROUPS as usize) / quantum).max(1) * quantum;
        let chunk_rows = (((cap_rows / quantum).max(1)) * quantum).min(dispatch_cap);
        let blocks_per_row = u32::try_from(x.len() / dtype.block_size())
            .map_err(|_| "wgpu gemv: blocks_per_row overflow".to_string())?;
        let n_cols_u32 =
            u32::try_from(x.len()).map_err(|_| "wgpu gemv: n_cols overflow".to_string())?;

        let bind_layout = pipeline.get_bind_group_layout(0);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("inf-gemv"),
            });
        let mut row_start = 0usize;
        while row_start < n_rows {
            let chunk = chunk_rows.min(n_rows - row_start);
            // Pad the binding to a 4-byte word boundary (allocation is padded).
            let chunk_bytes = align_up((chunk * row_bytes) as u64, 4);
            self.check_binding("gemv weights chunk", chunk_bytes)?;
            let chunk_offset = tensor.offset + (row_start * row_bytes) as u64;
            let chunk_u32 =
                u32::try_from(chunk).map_err(|_| "wgpu gemv: chunk rows overflow".to_string())?;
            let row_start_u32 = u32::try_from(row_start)
                .map_err(|_| "wgpu gemv: row_start overflow".to_string())?;
            let params =
                self.make_params_buffer(&[chunk_u32, row_start_u32, n_cols_u32, blocks_per_row]);
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("inf-gemv"),
                layout: &bind_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &tensor.buffer,
                            offset: chunk_offset,
                            size: wgpu::BufferSize::new(chunk_bytes),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: act_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: out_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: params.as_entire_binding(),
                    },
                ],
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("inf-gemv"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(chunk_u32, 1, 1);
            }
            row_start += chunk;
        }
        self.queue.submit(std::iter::once(encoder.finish()));

        let result = read_f32_buffer(&self.device, &self.queue, &out_buffer, 0, n_rows)?;
        if result.len() != out.len() {
            return Err(format!(
                "wgpu gemv: readback {} values, expected {}",
                result.len(),
                out.len()
            ));
        }
        out.copy_from_slice(&result);
        self.drain_uncaptured()?;
        Ok(())
    }

    fn rmsnorm(&self, x: &[f32], w: &[f32], eps: f32) -> Result<Vec<f32>, String> {
        self.drain_uncaptured()?;
        if x.is_empty() {
            return Err("rmsnorm: empty input".to_string());
        }
        if x.len() != w.len() {
            return Err(format!(
                "rmsnorm: x has {} values, w has {}",
                x.len(),
                w.len()
            ));
        }
        let n = x.len();
        let n_u32 = u32::try_from(n).map_err(|_| "rmsnorm: length overflow".to_string())?;
        let n_bytes = (n as u64) * 4;
        self.check_binding("rmsnorm x", n_bytes)?;
        self.check_binding("rmsnorm w", n_bytes)?;
        self.check_binding("rmsnorm out", n_bytes)?;
        let x_buffer = self.upload_fresh(
            "inf-rmsnorm-x",
            &f32_slice_to_bytes(x),
            wgpu::BufferUsages::empty(),
        )?;
        let w_buffer = self.upload_fresh(
            "inf-rmsnorm-w",
            &f32_slice_to_bytes(w),
            wgpu::BufferUsages::empty(),
        )?;
        let out_buffer = create_storage_buffer(
            &self.device,
            "inf-rmsnorm-out",
            (n as u64) * 4,
            wgpu::BufferUsages::COPY_SRC,
        )?;
        let mut param_bytes = Vec::with_capacity(16);
        param_bytes.extend_from_slice(&n_u32.to_le_bytes());
        param_bytes.extend_from_slice(&eps.to_le_bytes());
        param_bytes.extend_from_slice(&0u32.to_le_bytes());
        param_bytes.extend_from_slice(&0u32.to_le_bytes());
        let params = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("inf-rmsnorm-params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&params, 0, &param_bytes);

        let pipeline = &self.pipelines.rmsnorm;
        let bind_layout = pipeline.get_bind_group_layout(0);
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("inf-rmsnorm"),
            layout: &bind_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: x_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: w_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: out_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("inf-rmsnorm"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("inf-rmsnorm"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        self.queue.submit(std::iter::once(encoder.finish()));
        let result = read_f32_buffer(&self.device, &self.queue, &out_buffer, 0, n)?;
        self.drain_uncaptured()?;
        Ok(result)
    }

    fn rope(
        &self,
        x: &mut [f32],
        cos: &[f32],
        sin: &[f32],
        n_heads: usize,
        head_dim: usize,
        rot_dim: usize,
    ) -> Result<(), String> {
        self.drain_uncaptured()?;
        check_rope(x.len(), cos, sin, n_heads, head_dim, rot_dim)?;
        if x.is_empty() {
            return Ok(());
        }
        let half_rot = rot_dim / 2;
        self.check_binding("rope x", (x.len() as u64) * 4)?;
        self.check_binding("rope cos", (cos.len() as u64) * 4)?;
        self.check_binding("rope sin", (sin.len() as u64) * 4)?;
        let n_heads_u32 =
            u32::try_from(n_heads).map_err(|_| "rope: n_heads overflow".to_string())?;
        let half_rot_u32 =
            u32::try_from(half_rot).map_err(|_| "rope: half_rot overflow".to_string())?;
        let head_dim_u32 =
            u32::try_from(head_dim).map_err(|_| "rope: head_dim overflow".to_string())?;
        let rot_dim_u32 =
            u32::try_from(rot_dim).map_err(|_| "rope: rot_dim overflow".to_string())?;
        let total_pairs = n_heads
            .checked_mul(half_rot)
            .ok_or_else(|| "rope: pair count overflow".to_string())?;
        u32::try_from(total_pairs).map_err(|_| "rope: pair count overflow".to_string())?;
        let x_buffer = self.upload_fresh(
            "inf-rope-x",
            &f32_slice_to_bytes(x),
            wgpu::BufferUsages::COPY_SRC,
        )?;
        let cos_buffer = self.upload_fresh(
            "inf-rope-cos",
            &f32_slice_to_bytes(cos),
            wgpu::BufferUsages::empty(),
        )?;
        let sin_buffer = self.upload_fresh(
            "inf-rope-sin",
            &f32_slice_to_bytes(sin),
            wgpu::BufferUsages::empty(),
        )?;
        let pipeline = &self.pipelines.rope;
        let bind_layout = pipeline.get_bind_group_layout(0);
        let total_workgroups = total_pairs.div_ceil(256);
        let total_workgroups_u32 = u32::try_from(total_workgroups)
            .map_err(|_| "rope: workgroup count overflow".to_string())?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("inf-rope"),
            });
        for (wg_offset, wg_count) in dispatch_chunks(total_workgroups_u32) {
            let pair_start = wg_offset
                .checked_mul(256)
                .ok_or_else(|| "rope: pair offset overflow".to_string())?;
            let params = self.make_params_buffer(&[
                n_heads_u32,
                half_rot_u32,
                head_dim_u32,
                rot_dim_u32,
                pair_start,
            ]);
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("inf-rope"),
                layout: &bind_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: x_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: cos_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: sin_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: params.as_entire_binding(),
                    },
                ],
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("inf-rope"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(wg_count, 1, 1);
        }
        self.queue.submit(std::iter::once(encoder.finish()));
        let result = read_f32_buffer(&self.device, &self.queue, &x_buffer, 0, x.len())?;
        if result.len() != x.len() {
            return Err("wgpu rope: readback length mismatch".to_string());
        }
        x.copy_from_slice(&result);
        self.drain_uncaptured()?;
        Ok(())
    }

    fn reserve_kv(
        &self,
        n_layer: usize,
        kv_dim: usize,
        max_pos: usize,
    ) -> Result<Box<dyn KvStore>, String> {
        if n_layer == 0 || kv_dim == 0 || max_pos == 0 {
            return Err(format!(
                "reserve_kv: dimensions must be positive, got layer={n_layer} kv_dim={kv_dim} max_pos={max_pos}"
            ));
        }
        let per_buffer_elems = kv_dim
            .checked_mul(max_pos)
            .ok_or_else(|| "reserve_kv: size overflow".to_string())?;
        let per_buffer_bytes = (per_buffer_elems as u64)
            .checked_mul(4)
            .ok_or_else(|| "reserve_kv: size overflow".to_string())?;
        if per_buffer_bytes > self.limits.max_buffer_size {
            return Err(format!(
                "reserve_kv: per-layer buffer {per_buffer_bytes} bytes exceeds max_buffer_size {}",
                self.limits.max_buffer_size
            ));
        }
        // Checked total BEFORE any allocation, so absurd shapes Err out
        // without attempting a huge Vec/buffer allocation.
        let buffer_count = 2u64
            .checked_mul(n_layer as u64)
            .ok_or_else(|| "reserve_kv: size overflow".to_string())?;
        let total = per_buffer_bytes
            .checked_mul(buffer_count)
            .ok_or_else(|| "reserve_kv: size overflow".to_string())?;
        let capacity = usize::try_from(buffer_count)
            .map_err(|_| "reserve_kv: buffer count overflow".to_string())?;
        let mut buffers = Vec::with_capacity(capacity);
        for layer in 0..n_layer {
            for is_key in [true, false] {
                let label = format!("inf-kv-l{layer}-{}", if is_key { "k" } else { "v" });
                buffers.push(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&label),
                    size: per_buffer_bytes,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }));
            }
        }
        self.kv_reserved_bytes.fetch_add(total, Ordering::Relaxed);
        Ok(Box::new(WgpuKvStore {
            buffers,
            device: self.device.clone(),
            queue: self.queue.clone(),
            kv_dim,
            max_pos,
            n_layer,
            total_bytes: total as usize,
            total_u64: total,
            kv_counter: Arc::clone(&self.kv_reserved_bytes),
            uncaptured: Arc::clone(&self.uncaptured),
        }))
    }

    fn vram_bytes(&self) -> u64 {
        let store = self.lock_store();
        store.reserved_bytes + self.kv_reserved_bytes.load(Ordering::Relaxed)
    }
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    if a == 0 {
        1
    } else {
        a
    }
}

/// GPU KV store: two buffers per layer (K then V).
pub struct WgpuKvStore {
    buffers: Vec<wgpu::Buffer>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    kv_dim: usize,
    max_pos: usize,
    n_layer: usize,
    total_bytes: usize,
    total_u64: u64,
    kv_counter: Arc<AtomicU64>,
    uncaptured: Arc<Mutex<Vec<String>>>,
}

impl WgpuKvStore {
    fn buffer(&self, layer: usize, is_key: bool) -> Result<&wgpu::Buffer, String> {
        if layer >= self.n_layer {
            return Err(format!(
                "kv: layer {layer} out of range ({} layers)",
                self.n_layer
            ));
        }
        Ok(&self.buffers[layer * 2 + usize::from(!is_key)])
    }

    fn offset(&self, pos: usize) -> Result<u64, String> {
        if pos >= self.max_pos {
            return Err(format!(
                "kv: pos {pos} out of range ({} positions)",
                self.max_pos
            ));
        }
        Ok((pos * self.kv_dim * 4) as u64)
    }
}

impl KvStore for WgpuKvStore {
    fn write(&self, layer: usize, is_key: bool, pos: usize, data: &[f32]) -> Result<(), String> {
        drain_error_list(&self.uncaptured)?;
        if data.len() != self.kv_dim {
            return Err(format!(
                "kv write: {} values, expected kv_dim {}",
                data.len(),
                self.kv_dim
            ));
        }
        let buffer = self.buffer(layer, is_key)?;
        let offset = self.offset(pos)?;
        let bytes = f32_slice_to_bytes(data);
        write_chunks(&self.queue, buffer, offset, &bytes);
        Ok(())
    }

    fn read(&self, layer: usize, is_key: bool, pos: usize) -> Result<Vec<f32>, String> {
        drain_error_list(&self.uncaptured)?;
        let buffer = self.buffer(layer, is_key)?;
        let offset = self.offset(pos)?;
        let result = read_f32_buffer(&self.device, &self.queue, buffer, offset, self.kv_dim)?;
        drain_error_list(&self.uncaptured)?;
        Ok(result)
    }

    fn bytes(&self) -> usize {
        self.total_bytes
    }
}

impl Drop for WgpuKvStore {
    fn drop(&mut self) {
        let total = self.total_u64;
        let _ = self
            .kv_counter
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
                Some(current.saturating_sub(total))
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::rope_partial_cpu;
    use crate::ops;
    use crate::ops::RopeTable;
    use crate::parity;
    use half::f16;

    fn try_backend() -> Option<WgpuBackend> {
        match WgpuBackend::new() {
            Ok(b) => Some(b),
            Err(e) => {
                if std::env::var("INF_REQUIRE_GPU").ok().as_deref() == Some("1") {
                    panic!("INF_REQUIRE_GPU=1 but no GPU backend: {e}");
                }
                eprintln!("skipping GPU test (no backend): {e}");
                None
            }
        }
    }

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

    fn build_q8_0(lcg: &mut Lcg, rows: usize, cols: usize) -> Vec<u8> {
        let mut data = Vec::new();
        for _ in 0..(rows * cols / 32) {
            data.extend_from_slice(&f16::from_f32(lcg.small_scale()).to_bits().to_le_bytes());
            for _ in 0..32 {
                // Q8_0 quants live in [-127, 127] (the CPU fused kernel's
                // domain); -128 is out of domain for quantized weights.
                let q = (lcg.next_u32() % 255) as i32 - 127;
                data.push(q as i8 as u8);
            }
        }
        data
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

    fn build_q6_k(lcg: &mut Lcg, rows: usize, cols: usize) -> Vec<u8> {
        let mut data = Vec::new();
        for _ in 0..(rows * cols / 256) {
            for _ in 0..128 {
                data.push(lcg.byte());
            }
            for _ in 0..64 {
                data.push(lcg.byte());
            }
            for _ in 0..16 {
                data.push((lcg.next_f32() * 8.0) as i8 as u8);
            }
            data.extend_from_slice(&f16::from_f32(lcg.small_scale()).to_bits().to_le_bytes());
        }
        data
    }

    fn build_q5_k(lcg: &mut Lcg, rows: usize, cols: usize) -> Vec<u8> {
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
            for _ in 0..32 {
                data.push(lcg.byte());
            }
            for _ in 0..128 {
                data.push(lcg.byte());
            }
        }
        data
    }

    fn build_bf16(lcg: &mut Lcg, rows: usize, cols: usize) -> Vec<u8> {
        let mut data = Vec::with_capacity(rows * cols * 2);
        for _ in 0..rows * cols {
            // Finite f32 in [-2, 2], truncated to BF16 bits.
            let v = lcg.next_f32() * 2.0;
            let bits = (v.to_bits() >> 16) as u16;
            data.extend_from_slice(&bits.to_le_bytes());
        }
        data
    }

    fn build_f32(lcg: &mut Lcg, rows: usize, cols: usize) -> Vec<u8> {
        let mut data = Vec::with_capacity(rows * cols * 4);
        for _ in 0..rows * cols {
            data.extend_from_slice(&lcg.next_f32().to_le_bytes());
        }
        data
    }

    fn check_gemv(
        backend: &WgpuBackend,
        dtype: DType,
        key: &str,
        data: &[u8],
        rows: usize,
        cols: usize,
        seed: u64,
    ) {
        let mut lcg = Lcg(seed);
        let x: Vec<f32> = (0..cols).map(|_| lcg.next_f32()).collect();
        let mut cpu = vec![0.0f32; rows];
        ops::matvec(dtype, data, rows, &x, &mut cpu).unwrap();
        let mut gpu = vec![0.0f32; rows];
        backend
            .matvec(key, dtype, data, rows, &x, &mut gpu)
            .unwrap();
        assert!(gpu.iter().all(|v| v.is_finite()), "gpu output non-finite");
        let cos = parity::cosine(&cpu, &gpu).expect("cosine");
        assert!(
            cos > 0.99999,
            "{key} cosine {cos} too low\ncpu={cpu:?}\ngpu={gpu:?}"
        );
    }

    #[test]
    fn gemv_q8_0_matches_cpu() {
        let Some(backend) = try_backend() else { return };
        let mut lcg = Lcg(11);
        let data = build_q8_0(&mut lcg, 37, 512);
        check_gemv(&backend, DType::Q8_0, "test-q8_0", &data, 37, 512, 101);
    }

    #[test]
    fn gemv_q4_k_matches_cpu() {
        let Some(backend) = try_backend() else { return };
        let mut lcg = Lcg(22);
        let data = build_q4_k(&mut lcg, 65, 1024);
        check_gemv(&backend, DType::Q4K, "test-q4_k", &data, 65, 1024, 202);
    }

    #[test]
    fn gemv_q6_k_matches_cpu() {
        let Some(backend) = try_backend() else { return };
        let mut lcg = Lcg(33);
        let data = build_q6_k(&mut lcg, 33, 1024);
        check_gemv(&backend, DType::Q6K, "test-q6_k", &data, 33, 1024, 303);
    }

    #[test]
    fn gemv_f32_matches_cpu() {
        let Some(backend) = try_backend() else { return };
        let mut lcg = Lcg(44);
        let data = build_f32(&mut lcg, 17, 256);
        check_gemv(&backend, DType::F32, "test-f32", &data, 17, 256, 404);
    }

    #[test]
    fn gemv_q5_k_matches_cpu() {
        let Some(backend) = try_backend() else { return };
        let mut lcg = Lcg(55);
        let data = build_q5_k(&mut lcg, 33, 1024);
        check_gemv(&backend, DType::Q5K, "test-q5_k", &data, 33, 1024, 505);
        let mut lcg = Lcg(66);
        let data = build_q5_k(&mut lcg, 3, 256);
        check_gemv(&backend, DType::Q5K, "test-q5_k-edge", &data, 3, 256, 606);
    }

    #[test]
    fn gemv_bf16_matches_cpu() {
        let Some(backend) = try_backend() else { return };
        let mut lcg = Lcg(77);
        let data = build_bf16(&mut lcg, 17, 256);
        check_gemv(&backend, DType::BF16, "test-bf16", &data, 17, 256, 707);
    }

    #[test]
    fn rmsnorm_matches_cpu() {
        let Some(backend) = try_backend() else { return };
        for &n in &[1024usize, 37usize] {
            let mut lcg = Lcg(1000 + n as u64);
            let x: Vec<f32> = (0..n).map(|_| lcg.next_f32()).collect();
            let w: Vec<f32> = (0..n).map(|_| lcg.next_f32().abs() + 0.2).collect();
            let expected = ops::rmsnorm(&x, &w, 1e-5);
            let got = backend.rmsnorm(&x, &w, 1e-5).unwrap();
            for (i, (a, b)) in expected.iter().zip(&got).enumerate() {
                assert!((a - b).abs() < 1e-3, "n={n} i={i}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn rope_matches_cpu_partial() {
        let Some(backend) = try_backend() else { return };
        let (heads, head_dim, rot_dim, pos, theta) =
            (3usize, 128usize, 64usize, 7usize, 10000.0f32);
        let mut lcg = Lcg(777);
        let x0: Vec<f32> = (0..heads * head_dim).map(|_| lcg.next_f32()).collect();
        let half = rot_dim / 2;
        let (mut cos, mut sin) = (vec![0.0f32; half], vec![0.0f32; half]);
        for i in 0..half {
            let freq = 1.0 / theta.powf(2.0 * i as f32 / rot_dim as f32);
            let angle = pos as f32 * freq;
            cos[i] = angle.cos();
            sin[i] = angle.sin();
        }
        let mut expected = x0.clone();
        rope_partial_cpu(&mut expected, &cos, &sin, heads, head_dim, rot_dim).unwrap();
        // Manual expected (independent recomputation).
        for h in 0..heads {
            for i in 0..half {
                let freq = 1.0 / theta.powf(2.0 * i as f32 / rot_dim as f32);
                let angle = pos as f32 * freq;
                let a = x0[h * head_dim + i];
                let b = x0[h * head_dim + half + i];
                assert!(
                    (expected[h * head_dim + i] - (a * angle.cos() - b * angle.sin())).abs() < 1e-6
                );
            }
        }
        let mut got = x0.clone();
        backend
            .rope(&mut got, &cos, &sin, heads, head_dim, rot_dim)
            .unwrap();
        for (a, b) in expected.iter().zip(&got) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }

        // Full rotation (rot_dim == head_dim) vs ops::RopeTable.
        let table = RopeTable::new(head_dim, 64, theta);
        let mut expected2 = x0.clone();
        table.apply(&mut expected2, heads, pos);
        let half_full = head_dim / 2;
        // Extract cos/sin for this pos from the table semantics directly:
        let mut cos2 = vec![0.0f32; half_full];
        let mut sin2 = vec![0.0f32; half_full];
        for i in 0..half_full {
            let freq = 1.0 / theta.powf(2.0 * i as f32 / head_dim as f32);
            let angle = pos as f32 * freq;
            cos2[i] = angle.cos();
            sin2[i] = angle.sin();
        }
        // RopeTable uses (base + i, base + half + i): same as partial with rot=head_dim.
        let mut got2 = x0.clone();
        backend
            .rope(&mut got2, &cos2, &sin2, heads, head_dim, head_dim)
            .unwrap();
        for (a, b) in expected2.iter().zip(&got2) {
            assert!((a - b).abs() < 1e-4, "full: {a} vs {b}");
        }
    }

    #[test]
    fn kv_roundtrip() {
        let Some(backend) = try_backend() else { return };
        let kv = backend.reserve_kv(2, 8, 16).unwrap();
        let a: Vec<f32> = (0..8).map(|i| i as f32 * 0.5).collect();
        let b: Vec<f32> = (0..8).map(|i| -(i as f32)).collect();
        kv.write(0, true, 3, &a).unwrap();
        kv.write(1, false, 5, &b).unwrap();
        for (got, want) in [
            (kv.read(0, true, 3).unwrap(), a.clone()),
            (kv.read(1, false, 5).unwrap(), b.clone()),
        ] {
            for (x, y) in got.iter().zip(&want) {
                assert!((x - y).abs() < 1e-6, "{x} vs {y}");
            }
        }
        assert_eq!(kv.bytes(), 2 * 2 * 8 * 16 * 4);
        assert!(kv.write(2, true, 0, &a).is_err());
        assert!(kv.write(0, true, 16, &a).is_err());
    }

    #[test]
    fn upload_cache_and_slabs() {
        let backend = match WgpuBackend::new_with_slab_bytes(4096) {
            Ok(b) => b,
            Err(e) => {
                if std::env::var("INF_REQUIRE_GPU").ok().as_deref() == Some("1") {
                    panic!("INF_REQUIRE_GPU=1 but no GPU backend: {e}");
                }
                eprintln!("skipping GPU test (no backend): {e}");
                return;
            }
        };
        let d1 = vec![1u8; 3000];
        let d2 = vec![2u8; 3000];
        let d3 = vec![3u8; 3000];
        let t1 = backend
            .upload_cached("a", DType::Q8_0, 1, 600, &d1)
            .unwrap();
        let before_live = backend.info().live_tensor_bytes;
        let t1_again = backend
            .upload_cached("a", DType::Q8_0, 1, 600, &d1)
            .unwrap();
        assert_eq!(t1.offset, t1_again.offset);
        assert_eq!(t1.len, t1_again.len);
        assert_eq!(backend.info().live_tensor_bytes, before_live);
        backend
            .upload_cached("b", DType::Q8_0, 1, 600, &d2)
            .unwrap();
        backend
            .upload_cached("c", DType::Q8_0, 1, 600, &d3)
            .unwrap();
        assert!(backend.slab_count() >= 2, "slabs={}", backend.slab_count());
        assert_eq!(backend.info().live_tensor_bytes, 9000);
        // A different (dtype, shape, len) tuple under the same name is a
        // distinct cache entry (composite key), not a hit.
        let other = backend
            .upload_cached("a", DType::Q8_0, 1, 20, &[9u8; 10])
            .unwrap();
        assert_eq!(other.len, 10);
        assert_eq!(backend.info().live_tensor_bytes, 9010);
    }

    #[test]
    fn cache_key_distinguishes_dtype_and_shape() {
        let Some(backend) = try_backend() else { return };
        let d1 = vec![1u8; 3000];
        let d2 = vec![2u8; 3000];
        let before = backend.info().live_tensor_bytes;
        let t_q8 = backend
            .upload_cached("t", DType::Q8_0, 2, 100, &d1)
            .unwrap();
        let t_q4 = backend.upload_cached("t", DType::Q4K, 2, 100, &d2).unwrap();
        assert_eq!(backend.info().live_tensor_bytes, before + 6000);
        // Distinct entries (offset and/or buffer differ within the slab).
        assert!(t_q8.offset != t_q4.offset || backend.slab_count() > 1);
        // Exact same tuple twice -> cache hit, same offset, no growth.
        let t_q8_again = backend
            .upload_cached("t", DType::Q8_0, 2, 100, &d1)
            .unwrap();
        assert_eq!(t_q8.offset, t_q8_again.offset);
        assert_eq!(t_q8.dtype, t_q8_again.dtype);
        assert_eq!(backend.info().live_tensor_bytes, before + 6000);
        // Same name + dtype, different shape -> distinct entry.
        backend
            .upload_cached("t", DType::Q8_0, 3, 100, &d2)
            .unwrap();
        assert_eq!(backend.info().live_tensor_bytes, before + 9000);
    }

    #[test]
    fn reserve_kv_huge_errs_and_drop_releases() {
        let Some(backend) = try_backend() else { return };
        assert!(backend.reserve_kv(usize::MAX / 2, 1, 1).is_err());
        let before = backend.vram_bytes();
        {
            let kv = backend.reserve_kv(1, 4, 2).unwrap();
            assert_eq!(kv.bytes(), 64); // 2(K+V) * 1 layer * 4 dim * 2 pos * 4 B
            assert_eq!(backend.vram_bytes(), before + 64);
        }
        // Drop returns the KV reservation to the accounting counter.
        assert_eq!(backend.vram_bytes(), before);
        assert!(backend.reserve_kv(1, 1, 1).is_ok());
    }

    #[test]
    fn dispatch_chunks_pure() {
        assert_eq!(dispatch_chunks(0), Vec::<(u32, u32)>::new());
        assert_eq!(dispatch_chunks(1), vec![(0, 1)]);
        assert_eq!(dispatch_chunks(65535), vec![(0, 65535)]);
        assert_eq!(dispatch_chunks(65536), vec![(0, 65535), (65535, 1)]);
        let chunks = dispatch_chunks(200000);
        assert_eq!(chunks.iter().map(|(_, c)| *c as u64).sum::<u64>(), 200000);
        let mut offset = 0u32;
        for (off, count) in &chunks {
            assert_eq!(*off, offset);
            assert!(*count <= 65535 && *count > 0);
            offset += count;
        }
    }

    #[test]
    fn gemv_edge_shapes() {
        let Some(backend) = try_backend() else { return };
        let mut lcg = Lcg(55);
        let data = build_q8_0(&mut lcg, 3, 32);
        check_gemv(&backend, DType::Q8_0, "edge-q8-32", &data, 3, 32, 505);
        let mut lcg = Lcg(66);
        let data = build_q8_0(&mut lcg, 5, 96);
        check_gemv(&backend, DType::Q8_0, "edge-q8-96", &data, 5, 96, 606);
        let mut lcg = Lcg(77);
        let data = build_f32(&mut lcg, 7, 4);
        check_gemv(&backend, DType::F32, "edge-f32-4", &data, 7, 4, 707);
    }

    #[test]
    fn gpu_bad_shapes_err() {
        let Some(backend) = try_backend() else { return };
        let mut lcg = Lcg(88);
        let data = build_q8_0(&mut lcg, 2, 64);
        let x = vec![0.25f32; 64];
        let mut out = vec![0.0f32; 2];
        // Truncated weights.
        assert!(backend
            .matvec(
                "bad-trunc",
                DType::Q8_0,
                &data[..data.len() - 1],
                2,
                &x,
                &mut out
            )
            .is_err());
        // Unsupported dtype (shapes valid for Q4_0: block 32, 18 B/block).
        let q4_0_data = vec![0u8; 2 * (64 / 32) * 18];
        assert!(backend
            .matvec("bad-q4_0", DType::Q4_0, &q4_0_data, 2, &x, &mut out)
            .is_err());
        // Bad rope shapes: odd rot_dim, and rot_dim > head_dim.
        let mut xv = vec![0.5f32; 128];
        assert!(backend
            .rope(&mut xv, &[1.0; 31], &[0.0; 31], 1, 128, 63)
            .is_err());
        assert!(backend
            .rope(&mut xv, &[1.0; 128], &[0.0; 128], 1, 128, 256)
            .is_err());
    }

    #[test]
    fn q8_0_minus128_matches_scalar() {
        let Some(backend) = try_backend() else { return };
        // One Q8_0 row whose first quant is -128 (out of quantizer domain).
        // The CPU fused kernel's `_mm256_sign_epi8` abs wraps -128 back to
        // -128 (documented in simd.rs), so `ops::matvec` deviates here; the
        // GPU shader converts i8 exactly and matches the `quant.rs` scalar
        // reference. This pins that behavior.
        let mut weights = Vec::new();
        weights.extend_from_slice(&f16::from_f32(0.01).to_bits().to_le_bytes());
        weights.push((-128i8) as u8);
        for i in 1..32 {
            weights.push(((i * 37) % 255 - 127) as i8 as u8);
        }
        let mut lcg = Lcg(99);
        let x: Vec<f32> = (0..32).map(|_| lcg.next_f32()).collect();
        let act = crate::quant::quantize_q8_0(&x);
        let scalar = crate::quant::dot_q8_0_q8_0_scalar(&weights, &act);
        assert!(scalar.abs() > 1e-6, "degenerate scalar {scalar}");
        let mut out = vec![0.0f32; 1];
        backend
            .matvec("q8-neg128", DType::Q8_0, &weights, 1, &x, &mut out)
            .unwrap();
        let rel = (out[0] - scalar).abs() / scalar.abs().max(1e-9);
        assert!(rel < 1e-4, "gpu {} vs scalar {scalar} (rel {rel})", out[0]);
    }
}
