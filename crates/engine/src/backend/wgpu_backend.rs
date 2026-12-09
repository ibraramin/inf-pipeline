//! wgpu GPU backend: GEMV for Q8_0/Q4_K/Q5_K/Q6_K/F32/BF16 weights, RMSNorm,
//! partial RoPE, attention decode over the GPU KV store, and the gated
//! delta-net recurrent step.
//!
//! RMSNorm/RoPE upload fresh buffers per call (acceptable for now;
//! persistent activations land with the graph work). Weights go through a
//! slab allocator with a per-key cache, so the engine uploads each tensor
//! once and reuses it across tokens. Attention-decode scores scratch is
//! allocated lazily on first use and grown (recreated) only when a larger
//! position count arrives.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};

use crate::backend::{
    check_matvec, check_rope, validate_attention, Backend, BackendInfo, GdnStore, KvStore,
};
use crate::gguf::DType;
use crate::quant::{self, Activation};

/// Floor for slab/chunk alignment; the effective alignment is
/// `max(256, limits.min_storage_buffer_offset_alignment)`.
const SLAB_ALIGNMENT: u64 = 256;
const MAX_DISPATCH_WORKGROUPS: u32 = 65535;
/// Rows per workgroup in the spike-only gemv2 shaders (must match
/// `ROWS_PER_WG` in each `gemv2_*.wgsl`).
const GEMV2_ROWS_PER_WG: u32 = 12;
/// Rows per workgroup in the spike-only gemv1 shaders (must match
/// `ROWS_PER_WG` in each `gemv1_*.wgsl`; asserted by
/// `gemv1_rows_per_wg_matches_shaders`). b3-1 sweep finding: same-config
/// finals spread (WG64 r8 tree, full runs) is 13.39–18.50 ms/token;
/// smoke variants span 16.18–22.59 ms/token, incl. WG128-r4 at 22.593
/// lying outside the finals span. Logs print medians only (no
/// variance); variants are not ranked beyond these observed spreads.
/// Scoped ratios vs the 7.5 ms line: full-run gemv1 chains
/// 13.392–18.496 ms/token = 1.79–2.47× (best final-run2 13.392);
/// smoke variants 16.178–22.593 = 2.16–3.01×; every measured gemv1
/// chain (smoke + full) ≥1.79× the line. Same-run deltas across the
/// ten full runs listed in the spike MANIFEST (finals, fix, fix2,
/// fix3, orchestrator-verify1-4): +2.0%..+28.1% (+ = gemv1 faster);
/// smoke variants −10.8%..+14.2%.
/// Part A2 always runs after Part A so clock warm-up may bias deltas
/// toward gemv1. See /var/tmp/opencode/p4-b3-spike/MANIFEST.txt.
#[doc(hidden)]
pub const GEMV1_ROWS_PER_WG: u32 = 8;
/// Workgroup size in the spike-only gemv1 shaders (must match
/// `WG_SIZE`/`@workgroup_size` in each `gemv1_*.wgsl`).
#[doc(hidden)]
pub const GEMV1_WG_SIZE: u32 = 64;
/// 16-thread superblock groups per gemv1 workgroup (must match
/// `GROUPS` in each `gemv1_*.wgsl`).
#[doc(hidden)]
pub const GEMV1_GROUPS: u32 = GEMV1_WG_SIZE / 16;

/// Which GEMV pipeline family `gemv_batched` dispatches (production
/// kernels vs the gemv2/gemv1 spike kernels).
#[derive(Clone, Copy, PartialEq, Eq)]
enum SpikeGemvKind {
    Production,
    Gemv2,
    Gemv1,
}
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

/// Create a small uniform buffer holding `bytes` (16-byte aligned size).
fn make_uniform_buffer(device: &wgpu::Device, queue: &wgpu::Queue, bytes: &[u8]) -> wgpu::Buffer {
    let size = align_up(bytes.len() as u64, 16).max(16);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("inf-params"),
        size,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, bytes);
    buffer
}

fn u32_words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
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

/// Spike-only persistent device buffer handled by the gpu_device_spike
/// chain API. Callable only by the gpu_device_spike example (and the
/// GPU-gated backend tests); production routing never uses it. `elems`
/// counts f32 elements for f32 buffers.
#[doc(hidden)]
#[derive(Clone)]
pub struct SpikeBuffer {
    id: u64,
    buffer: wgpu::Buffer,
    elems: usize,
    bytes: u64,
}

impl SpikeBuffer {
    /// f32 element count (for Q8_K activation buffers: u32 word count).
    pub fn len_elems(&self) -> usize {
        self.elems
    }
    /// Unique id within the owning backend (bind-group cache keys).
    pub fn id(&self) -> u64 {
        self.id
    }
    /// Buffer size in bytes.
    pub fn byte_len(&self) -> u64 {
        self.bytes
    }
}

/// Spike-only caches: persistent bind groups / uniform params, reused
/// only on identical cache keys. Act-keyed entries are per-chain
/// (`act_q8k` buffers live on each `DeviceChain`), so new chains add
/// entries rather than hit across chains. Recording still does real
/// work per op (cache lock + key formatting + encoder calls), and the
/// spike's timed reps include that recording time — `record_ms` is
/// reported separately from submit+drain so the split is visible
/// rather than assumed away.
#[derive(Default)]
struct SpikeCache {
    next_id: u64,
    bind_groups: HashMap<String, wgpu::BindGroup>,
    params: HashMap<String, wgpu::Buffer>,
}

/// Spike-only device-resident command chain: records dependent ops
/// into one encoder; `WgpuBackend::spike_submit_wait` submits it once.
/// Callable only by the gpu_device_spike example.
///
/// Contract: a chain must be submitted (via `spike_submit_wait`) for
/// its recorded effects to be visible. In particular KV-length
/// advances from `record_kv_write` are deferred to submit time, so
/// dropping a chain without submitting leaves KV state untouched.
/// Q8_K activation scratch buffers are owned per-chain (keyed by
/// `n_cols`), so interleaved chains cannot alias each other's
/// activation storage.
#[doc(hidden)]
pub struct DeviceChain {
    encoder: wgpu::CommandEncoder,
    act_q8k: HashMap<usize, SpikeBuffer>,
    pending_kv_len: Vec<(Arc<Mutex<usize>>, usize)>,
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
    // GEMV2 spike only (ADR 0011 candidate); see `matvec_gemv2`. Optional:
    // spike shader failures must never gate production backend creation.
    gemv2_q4_k: Option<wgpu::ComputePipeline>,
    gemv2_q5_k: Option<wgpu::ComputePipeline>,
    gemv2_q6_k: Option<wgpu::ComputePipeline>,
    // GEMV1 spike only (b3-1, llama mul_mat_vec mapping); optional so
    // spike shader failures never gate production backend creation.
    // Caveat: a compile validation error can still land in the shared
    // uncaptured-error sink and surface once as Err on a later op
    // (demonstrated by the subgroup variant,
    // test-gemv1-v3subgroup.log). To scope that hazard synchronously,
    // `new_inner` drops uncaptured entries naming the gemv1 shaders
    // immediately after pipeline creation (entries stay reported via
    // the `make_pipeline_optional` eprintln); other entries are kept.
    // The gemv2/gdn_step_batched/quantize_q8k optional pipelines remain
    // exposed to the same uncaptured-sink hazard (pre-existing; the
    // filter scopes gemv1 only).
    gemv1_q4_k: Option<wgpu::ComputePipeline>,
    gemv1_q5_k: Option<wgpu::ComputePipeline>,
    gemv1_q6_k: Option<wgpu::ComputePipeline>,
    gemv_f32: wgpu::ComputePipeline,
    rmsnorm: wgpu::ComputePipeline,
    rope: wgpu::ComputePipeline,
    attention_decode: wgpu::ComputePipeline,
    gdn_step: wgpu::ComputePipeline,
    // b2-wgpu device-spike only (gpu_device_spike); optional so spike
    // shader failures never gate production backend creation.
    gdn_step_batched: Option<wgpu::ComputePipeline>,
    quantize_q8k: Option<wgpu::ComputePipeline>,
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

/// Non-fatal `make_pipeline` for spike-only shaders: log and return None
/// so an adapter rejecting a spike shader cannot fail production init.
fn make_pipeline_optional(
    device: &wgpu::Device,
    label: &str,
    wgsl: &str,
) -> Option<wgpu::ComputePipeline> {
    match make_pipeline(device, label, wgsl) {
        Ok(pipeline) => Some(pipeline),
        Err(e) => {
            eprintln!("wgpu: {label} pipeline unavailable (spike-only): {e}");
            None
        }
    }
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
    spike_cache: Mutex<SpikeCache>,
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
            gemv2_q4_k: make_pipeline_optional(
                &device,
                "gemv2_q4_k",
                include_str!("shaders/gemv2_q4_k.wgsl"),
            ),
            gemv2_q5_k: make_pipeline_optional(
                &device,
                "gemv2_q5_k",
                include_str!("shaders/gemv2_q5_k.wgsl"),
            ),
            gemv2_q6_k: make_pipeline_optional(
                &device,
                "gemv2_q6_k",
                include_str!("shaders/gemv2_q6_k.wgsl"),
            ),
            gemv1_q4_k: make_pipeline_optional(
                &device,
                "gemv1_q4_k",
                include_str!("shaders/gemv1_q4_k.wgsl"),
            ),
            gemv1_q5_k: make_pipeline_optional(
                &device,
                "gemv1_q5_k",
                include_str!("shaders/gemv1_q5_k.wgsl"),
            ),
            gemv1_q6_k: make_pipeline_optional(
                &device,
                "gemv1_q6_k",
                include_str!("shaders/gemv1_q6_k.wgsl"),
            ),
            gemv_f32: make_pipeline(&device, "gemv_f32", include_str!("shaders/gemv_f32.wgsl"))?,
            rmsnorm: make_pipeline(&device, "rmsnorm", include_str!("shaders/rmsnorm.wgsl"))?,
            rope: make_pipeline(&device, "rope", include_str!("shaders/rope.wgsl"))?,
            attention_decode: make_pipeline(
                &device,
                "attention_decode",
                include_str!("shaders/attention_decode.wgsl"),
            )?,
            gdn_step: make_pipeline(&device, "gdn_step", include_str!("shaders/gdn_step.wgsl"))?,
            gdn_step_batched: make_pipeline_optional(
                &device,
                "gdn_step_batched",
                include_str!("shaders/gdn_step_batched.wgsl"),
            ),
            quantize_q8k: make_pipeline_optional(
                &device,
                "quantize_q8k",
                include_str!("shaders/quantize_q8k.wgsl"),
            ),
        };
        // Scope the optional-gemv1 uncaptured-error hazard (see the
        // `Pipelines` field comment): validation errors naming a gemv1
        // shader were already reported by `make_pipeline_optional`'s
        // eprintln; drop them from the shared sink so they cannot
        // surface once as Err on a later production op. All other
        // entries are retained. Synchronous; construction is sequential.
        // Best-effort flush first: one non-blocking poll (same
        // `PollType::Poll` form used in `read_f32_buffer` above) so
        // errors delivered during construction land in the sink before
        // filtering — as demonstrated in test-gemv1-v3subgroup.log.
        // Late delivery after this point is not verified.
        let _ = device.poll(wgpu::PollType::Poll);
        {
            let mut sink = uncaptured
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            sink.retain(|entry| {
                !entry.contains("gemv1_q4_k")
                    && !entry.contains("gemv1_q5_k")
                    && !entry.contains("gemv1_q6_k")
            });
        }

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
            spike_cache: Mutex::new(SpikeCache::default()),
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

    /// GEMV2 spike pipelines (Q4_K/Q5_K/Q6_K only). Production routing in
    /// `gemv_pipeline` is unchanged; this is reachable only via
    /// `matvec_gemv2`.
    fn gemv2_pipeline(&self, dtype: DType) -> Option<&wgpu::ComputePipeline> {
        match dtype {
            DType::Q4K => self.pipelines.gemv2_q4_k.as_ref(),
            DType::Q5K => self.pipelines.gemv2_q5_k.as_ref(),
            DType::Q6K => self.pipelines.gemv2_q6_k.as_ref(),
            _ => None,
        }
    }

    /// GEMV1 spike pipelines (Q4_K/Q5_K/Q6_K only, b3-1 llama-style
    /// mapping). Production routing unchanged; reachable only via
    /// `matvec_gemv1` / `DeviceChain::record_gemv1`.
    fn gemv1_pipeline(&self, dtype: DType) -> Option<&wgpu::ComputePipeline> {
        match dtype {
            DType::Q4K => self.pipelines.gemv1_q4_k.as_ref(),
            DType::Q5K => self.pipelines.gemv1_q5_k.as_ref(),
            DType::Q6K => self.pipelines.gemv1_q6_k.as_ref(),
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

    /// Shared batched GEMV core for `matvec` (`n_tokens == 1`) and
    /// `matvec_multi`. `xs` is row-major (`n_tokens x n_cols`), `out` is
    /// row-major (`n_tokens x n_rows`). One concatenated activation upload,
    /// one output buffer, workgroup y = token. Token dispatches are chunked
    /// at the 65535 workgroup-y limit (rare; only then are act/out bindings
    /// sliced by token offset instead of entire-buffer).
    #[allow(clippy::too_many_arguments)]
    fn gemv_batched(
        &self,
        key: &str,
        dtype: DType,
        data: &[u8],
        n_rows: usize,
        xs: &[f32],
        n_tokens: usize,
        out: &mut [f32],
        spike_kind: SpikeGemvKind,
    ) -> Result<(), String> {
        if n_tokens == 0 {
            return if xs.is_empty() && out.is_empty() {
                Ok(())
            } else {
                Err("matvec_multi: zero tokens with non-empty buffers".to_string())
            };
        }
        if !xs.len().is_multiple_of(n_tokens) {
            return Err(format!(
                "matvec_multi: {} activation values do not split into {n_tokens} tokens",
                xs.len()
            ));
        }
        let n_cols = xs.len() / n_tokens;
        let expected_out = n_tokens
            .checked_mul(n_rows)
            .ok_or_else(|| "matvec_multi: output length overflow".to_string())?;
        if out.len() != expected_out {
            return Err(format!(
                "matvec_multi: out has {} values, expected {expected_out} ({n_tokens}x{n_rows})",
                out.len()
            ));
        }
        if n_rows == 0 {
            return Ok(());
        }
        let row_bytes = check_matvec(dtype, data, n_rows, &xs[..n_cols], &out[..n_rows])?;
        if n_cols == 0 {
            out.fill(0.0);
            return Ok(());
        }
        if !self.supports_dtype(dtype) {
            return Err(format!(
                "wgpu gemv: unsupported dtype {} for {key:?}",
                dtype.name()
            ));
        }
        let pipeline_opt = match spike_kind {
            SpikeGemvKind::Gemv2 => self.gemv2_pipeline(dtype),
            SpikeGemvKind::Gemv1 => self.gemv1_pipeline(dtype),
            SpikeGemvKind::Production => self.gemv_pipeline(dtype),
        };
        let Some(pipeline) = pipeline_opt else {
            return Err(format!("wgpu gemv: no pipeline for {}", dtype.name()));
        };

        self.check_binding("gemv: single row", row_bytes as u64)?;
        let tensor = self.upload_cached(key, dtype, n_rows, n_cols, data)?;

        // Quantize each token exactly as single-token matvec does, zero-pad
        // quantized tokens to a 4-byte boundary, and concatenate into one
        // upload. `act_stride` (shader units) is u32 words per token for
        // quantized activations and f32 elements (= n_cols) for f32/bf16.
        let mut act_bytes: Vec<u8> = Vec::new();
        let mut per_token_act_bytes: Option<usize> = None;
        let mut is_f32_act = false;
        for t in 0..n_tokens {
            let (mut bytes, f32_act) =
                Self::activation_bytes(dtype, &xs[t * n_cols..(t + 1) * n_cols])?;
            is_f32_act = f32_act;
            if !is_f32_act {
                let padded = align_up(bytes.len() as u64, 4) as usize;
                bytes.resize(padded, 0);
            }
            match per_token_act_bytes {
                Some(prev) => {
                    debug_assert_eq!(prev, bytes.len(), "per-token activation length varies")
                }
                None => per_token_act_bytes = Some(bytes.len()),
            }
            act_bytes.extend_from_slice(&bytes);
        }
        let per_token_act_bytes = per_token_act_bytes.unwrap_or(0);
        let act_stride: usize = if is_f32_act {
            n_cols
        } else {
            per_token_act_bytes / 4
        };
        let total_out_elems = out.len();
        let total_out_bytes = (total_out_elems as u64)
            .checked_mul(4)
            .ok_or_else(|| "wgpu gemv: output size overflow".to_string())?;
        if (act_bytes.len() as u64) > self.limits.max_buffer_size {
            return Err("wgpu gemv: activation exceeds max_buffer_size".to_string());
        }
        if total_out_bytes > self.limits.max_buffer_size {
            return Err("wgpu gemv: output exceeds max_buffer_size".to_string());
        }
        self.check_binding("gemv activation", act_bytes.len() as u64)?;
        self.check_binding("gemv output", total_out_bytes)?;
        let act_buffer =
            self.upload_fresh("inf-activation", &act_bytes, wgpu::BufferUsages::empty())?;
        let out_buffer = create_storage_buffer(
            &self.device,
            "inf-gemv-out",
            total_out_bytes,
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
        let blocks_per_row = u32::try_from(n_cols / dtype.block_size())
            .map_err(|_| "wgpu gemv: blocks_per_row overflow".to_string())?;
        let n_cols_u32 =
            u32::try_from(n_cols).map_err(|_| "wgpu gemv: n_cols overflow".to_string())?;
        let act_stride_u32 =
            u32::try_from(act_stride).map_err(|_| "wgpu gemv: act_stride overflow".to_string())?;
        let out_stride_u32 =
            u32::try_from(n_rows).map_err(|_| "wgpu gemv: out_stride overflow".to_string())?;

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
            // Workgroup y is the token dimension (limit 65535); chunk tokens
            // only when forced past it, slicing act/out bindings by offset.
            let mut token_start = 0usize;
            while token_start < n_tokens {
                let tok_count = (n_tokens - token_start).min(MAX_DISPATCH_WORKGROUPS as usize);
                let tok_count_u32 = u32::try_from(tok_count)
                    .map_err(|_| "wgpu gemv: token count overflow".to_string())?;
                let whole = token_start == 0 && tok_count == n_tokens;
                let act_binding: wgpu::BindingResource<'_> = if whole {
                    act_buffer.as_entire_binding()
                } else {
                    let offset = (token_start as u64) * (per_token_act_bytes as u64);
                    let size = (tok_count as u64) * (per_token_act_bytes as u64);
                    wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &act_buffer,
                        offset,
                        size: Some(
                            wgpu::BufferSize::new(size)
                                .ok_or_else(|| "wgpu gemv: activation binding size".to_string())?,
                        ),
                    })
                };
                let out_binding: wgpu::BindingResource<'_> = if whole {
                    out_buffer.as_entire_binding()
                } else {
                    let offset = (token_start as u64) * (n_rows as u64) * 4;
                    let size = (tok_count as u64) * (n_rows as u64) * 4;
                    wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &out_buffer,
                        offset,
                        size: Some(
                            wgpu::BufferSize::new(size)
                                .ok_or_else(|| "wgpu gemv: output binding size".to_string())?,
                        ),
                    })
                };
                let params = self.make_params_buffer(&[
                    chunk_u32,
                    row_start_u32,
                    n_cols_u32,
                    blocks_per_row,
                    tok_count_u32,
                    act_stride_u32,
                    out_stride_u32,
                ]);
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
                            resource: act_binding,
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: out_binding,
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
                    // Production kernels: one workgroup per row. Spike
                    // kernels: *_ROWS_PER_WG rows per workgroup (the
                    // shader guards the odd tail row). Chunking above still
                    // caps chunk_rows at the production dispatch cap, so the
                    // spike workgroup count stays within the 65535 limit.
                    let dispatch_x = match spike_kind {
                        SpikeGemvKind::Gemv2 => chunk_u32.div_ceil(GEMV2_ROWS_PER_WG),
                        SpikeGemvKind::Gemv1 => chunk_u32.div_ceil(GEMV1_ROWS_PER_WG),
                        SpikeGemvKind::Production => chunk_u32,
                    };
                    pass.dispatch_workgroups(dispatch_x, tok_count_u32, 1);
                }
                token_start += tok_count;
            }
            row_start += chunk;
        }
        self.queue.submit(std::iter::once(encoder.finish()));

        let result = read_f32_buffer(&self.device, &self.queue, &out_buffer, 0, total_out_elems)?;
        if result.len() != out.len() {
            return Err(format!(
                "wgpu gemv: readback {} values, expected {}",
                result.len(),
                out.len()
            ));
        }
        out.copy_from_slice(&result);
        Ok(())
    }
}

impl WgpuBackend {
    /// Spike-only batched GEMV using the gemv2 superblock-cooperative
    /// pipelines (Q4_K/Q5_K/Q6_K). Callable only by the gpu_gemv_spike
    /// example; production `matvec`/`matvec_multi` never route here.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_gemv2(
        &self,
        key: &str,
        dtype: DType,
        data: &[u8],
        n_rows: usize,
        xs: &[f32],
        n_tokens: usize,
        out: &mut [f32],
    ) -> Result<(), String> {
        self.drain_uncaptured()?;
        if matches!(dtype, DType::Q4K | DType::Q5K | DType::Q6K)
            && self.gemv2_pipeline(dtype).is_none()
        {
            return Err(format!(
                "wgpu gemv2: {} pipeline unavailable (gemv2 pipelines unavailable on this adapter)",
                dtype.name()
            ));
        }
        self.gemv_batched(
            key,
            dtype,
            data,
            n_rows,
            xs,
            n_tokens,
            out,
            SpikeGemvKind::Gemv2,
        )?;
        self.drain_uncaptured()?;
        Ok(())
    }

    /// Spike-only batched GEMV using the gemv1 llama-style pipelines
    /// (Q4_K/Q5_K/Q6_K, b3-1). Callable only by tests/spike examples;
    /// production `matvec`/`matvec_multi` never route here. Errs cleanly
    /// (never panics) when a gemv1 pipeline is unavailable.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_gemv1(
        &self,
        key: &str,
        dtype: DType,
        data: &[u8],
        n_rows: usize,
        xs: &[f32],
        n_tokens: usize,
        out: &mut [f32],
    ) -> Result<(), String> {
        self.drain_uncaptured()?;
        if matches!(dtype, DType::Q4K | DType::Q5K | DType::Q6K)
            && self.gemv1_pipeline(dtype).is_none()
        {
            return Err(format!(
                "wgpu gemv1: {} pipeline unavailable (gemv1 pipelines unavailable on this adapter)",
                dtype.name()
            ));
        }
        self.gemv_batched(
            key,
            dtype,
            data,
            n_rows,
            xs,
            n_tokens,
            out,
            SpikeGemvKind::Gemv1,
        )?;
        self.drain_uncaptured()?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// b2-wgpu device-spike chain API (Stage-1 spike only). Callable only by
// the gpu_device_spike example (and GPU-gated backend tests); production
// routing (`matvec`/`matvec_multi`/trait stores) is unchanged. All wgpu
// encoder handling is encapsulated here so the example never names wgpu
// types.

impl WgpuBackend {
    fn spike_cache_lock(&self) -> std::sync::MutexGuard<'_, SpikeCache> {
        self.spike_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn spike_params_cached(&self, key: &str, words: &[u32]) -> wgpu::Buffer {
        let mut cache = self.spike_cache_lock();
        if let Some(existing) = cache.params.get(key) {
            return existing.clone();
        }
        let buffer = self.make_params_buffer(words);
        cache.params.insert(key.to_string(), buffer.clone());
        buffer
    }

    fn spike_bind_group_cached<F>(&self, key: &str, make: F) -> wgpu::BindGroup
    where
        F: FnOnce() -> wgpu::BindGroup,
    {
        let mut cache = self.spike_cache_lock();
        if let Some(existing) = cache.bind_groups.get(key) {
            return existing.clone();
        }
        let group = make();
        cache.bind_groups.insert(key.to_string(), group.clone());
        group
    }

    /// Allocate a persistent f32 device buffer for the spike chain.
    #[doc(hidden)]
    pub fn spike_alloc_f32(&self, n_elems: usize) -> Result<SpikeBuffer, String> {
        if n_elems == 0 {
            return Err("spike_alloc_f32: empty buffer".to_string());
        }
        let bytes = (n_elems as u64)
            .checked_mul(4)
            .ok_or_else(|| "spike_alloc_f32: size overflow".to_string())?;
        if bytes > self.limits.max_buffer_size {
            return Err("spike_alloc_f32: exceeds max_buffer_size".to_string());
        }
        self.check_binding("spike_alloc_f32", bytes)?;
        let buffer = create_storage_buffer(
            &self.device,
            "inf-spike-f32",
            bytes,
            wgpu::BufferUsages::COPY_SRC,
        )?;
        let id = {
            let mut cache = self.spike_cache_lock();
            cache.next_id += 1;
            cache.next_id
        };
        Ok(SpikeBuffer {
            id,
            buffer,
            elems: n_elems,
            bytes,
        })
    }

    /// Host-write `data` into a spike f32 buffer (outside the chain).
    #[doc(hidden)]
    pub fn spike_write_f32(&self, buf: &SpikeBuffer, data: &[f32]) -> Result<(), String> {
        if data.len() != buf.elems {
            return Err(format!(
                "spike_write_f32: {} values for {}-elem buffer",
                data.len(),
                buf.elems
            ));
        }
        write_chunks(&self.queue, &buf.buffer, 0, &f32_slice_to_bytes(data));
        Ok(())
    }

    /// Blocking readback of a spike f32 buffer.
    #[doc(hidden)]
    pub fn spike_read_f32(&self, buf: &SpikeBuffer) -> Result<Vec<f32>, String> {
        self.drain_uncaptured()?;
        let out = read_f32_buffer(&self.device, &self.queue, &buf.buffer, 0, buf.elems)?;
        self.drain_uncaptured()?;
        Ok(out)
    }

    /// Start a fresh spike chain (new command encoder; buffers and
    /// bind groups are reused from the backend caches).
    #[doc(hidden)]
    pub fn spike_chain(&self) -> DeviceChain {
        DeviceChain {
            encoder: self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("inf-spike-chain"),
                }),
            act_q8k: HashMap::new(),
            pending_kv_len: Vec::new(),
        }
    }

    /// Submit the chain exactly once and wait for the queue to drain.
    #[doc(hidden)]
    pub fn spike_submit_wait(&self, chain: DeviceChain) -> Result<(), String> {
        self.drain_uncaptured()?;
        self.queue.submit(std::iter::once(chain.encoder.finish()));
        match self.device.poll(wgpu::PollType::wait_indefinitely()) {
            Ok(_) => {}
            Err(wgpu::PollError::CantWait) => {}
            Err(e) => return Err(format!("wgpu spike submit poll failed: {e}")),
        }
        // Deferred KV-length advances take effect only now that the
        // writes are submitted (see DeviceChain contract).
        for (len_arc, needed) in &chain.pending_kv_len {
            let mut len = len_arc.lock().unwrap_or_else(|p| p.into_inner());
            if *needed > *len {
                *len = *needed;
            }
        }
        self.drain_uncaptured()?;
        Ok(())
    }

    fn spike_create_act_q8k(&self, n_cols: usize) -> Result<SpikeBuffer, String> {
        if n_cols == 0 || !n_cols.is_multiple_of(256) {
            return Err(format!(
                "spike_act_q8k: n_cols {n_cols} is not a positive multiple of 256"
            ));
        }
        let bytes = ((n_cols / 256) as u64) * 292;
        if bytes > self.limits.max_buffer_size {
            return Err("spike_create_act_q8k: exceeds max_buffer_size".to_string());
        }
        self.check_binding("spike_create_act_q8k", bytes)?;
        let id = {
            let mut cache = self.spike_cache_lock();
            cache.next_id += 1;
            cache.next_id
        };
        let buffer = create_storage_buffer(
            &self.device,
            "inf-spike-act-q8k",
            bytes,
            wgpu::BufferUsages::empty(),
        )?;
        Ok(SpikeBuffer {
            id,
            buffer,
            elems: (bytes / 4) as usize,
            bytes,
        })
    }

    /// Reserve concatenated batched-GDN state for the spike.
    #[doc(hidden)]
    pub fn spike_reserve_gdn_batched(
        &self,
        n_heads: usize,
        groups: usize,
        state_dim: usize,
    ) -> Result<BatchedGdnStore, String> {
        let pipeline = self.pipelines.gdn_step_batched.clone().ok_or_else(|| {
            "spike_reserve_gdn_batched: gdn_step_batched pipeline unavailable".to_string()
        })?;
        if n_heads == 0 || groups == 0 || state_dim == 0 {
            return Err(format!(
                "spike_reserve_gdn_batched: dimensions must be positive, got heads={n_heads} groups={groups} state_dim={state_dim}"
            ));
        }
        if !n_heads.is_multiple_of(groups) {
            return Err(format!(
                "spike_reserve_gdn_batched: n_heads {n_heads} not a multiple of groups {groups}"
            ));
        }
        if state_dim > 256 {
            return Err(format!(
                "spike_reserve_gdn_batched: state_dim {state_dim} exceeds the supported 256"
            ));
        }
        let per_head = (state_dim as u64)
            .checked_mul(state_dim as u64)
            .ok_or_else(|| "spike_reserve_gdn_batched: size overflow".to_string())?;
        let total_elems = per_head
            .checked_mul(n_heads as u64)
            .ok_or_else(|| "spike_reserve_gdn_batched: size overflow".to_string())?;
        let total_bytes = total_elems
            .checked_mul(4)
            .ok_or_else(|| "spike_reserve_gdn_batched: size overflow".to_string())?;
        if total_bytes > self.limits.max_buffer_size {
            return Err("spike_reserve_gdn_batched: exceeds max_buffer_size".to_string());
        }
        self.check_binding("spike_reserve_gdn_batched state", total_bytes)?;
        let buffer = create_storage_buffer(
            &self.device,
            "inf-spike-gdn-batched-state",
            total_bytes,
            wgpu::BufferUsages::COPY_SRC,
        )?;
        let zeros = vec![0u8; total_bytes as usize];
        write_chunks(&self.queue, &buffer, 0, &zeros);
        self.kv_reserved_bytes
            .fetch_add(total_bytes, Ordering::Relaxed);
        let id = {
            let mut cache = self.spike_cache_lock();
            cache.next_id += 1;
            cache.next_id
        };
        Ok(BatchedGdnStore {
            id,
            buffer,
            device: self.device.clone(),
            queue: self.queue.clone(),
            n_heads,
            groups,
            state_dim,
            pipeline,
            uncaptured: Arc::clone(&self.uncaptured),
            total_u64: total_bytes,
            kv_counter: Arc::clone(&self.kv_reserved_bytes),
            bind_cache: Mutex::new(HashMap::new()),
        })
    }

    fn make_wgpu_kv(
        &self,
        n_layer: usize,
        kv_dim: usize,
        max_pos: usize,
    ) -> Result<WgpuKvStore, String> {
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
        Ok(WgpuKvStore {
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
            attn_pipeline: self.pipelines.attention_decode.clone(),
            len: Arc::new(Mutex::new(0)),
            scores: Mutex::new(None),
            max_binding: self.limits.max_storage_buffer_binding_size,
            max_buffer: self.limits.max_buffer_size,
        })
    }

    /// Reserve a concrete KV store handle the spike chain can record
    /// device writes / attention into (same buffers as `reserve_kv`).
    #[doc(hidden)]
    pub fn spike_reserve_kv(
        &self,
        n_layer: usize,
        kv_dim: usize,
        max_pos: usize,
    ) -> Result<SpikeKvStore, String> {
        let inner = self.make_wgpu_kv(n_layer, kv_dim, max_pos)?;
        let id = {
            let mut cache = self.spike_cache_lock();
            cache.next_id += 1;
            cache.next_id
        };
        Ok(SpikeKvStore { id, inner })
    }
}

impl DeviceChain {
    fn record_quantize_q8k(
        &mut self,
        backend: &WgpuBackend,
        input: &SpikeBuffer,
        act: &SpikeBuffer,
        n_cols: usize,
    ) -> Result<(), String> {
        if input.elems != n_cols {
            return Err(format!(
                "spike quantize: input {} elems for n_cols {n_cols}",
                input.elems
            ));
        }
        let pipeline = backend
            .pipelines
            .quantize_q8k
            .as_ref()
            .ok_or_else(|| "spike quantize: quantize_q8k pipeline unavailable".to_string())?;
        let key = format!("q8k|{}|{}", input.id, act.id);
        let layout = pipeline.get_bind_group_layout(0);
        let bind_group = backend.spike_bind_group_cached(&key, || {
            backend
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("inf-spike-q8k"),
                    layout: &layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: input.buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: act.buffer.as_entire_binding(),
                        },
                    ],
                })
        });
        let blocks = u32::try_from(n_cols / 256)
            .map_err(|_| "spike quantize: block count overflow".to_string())?;
        let mut pass = self
            .encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("inf-spike-q8k"),
                timestamp_writes: None,
            });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(blocks, 1, 1);
        Ok(())
    }

    /// Record one gemv2 projection: device-quantize `input` (f32) to
    /// Q8_K, then gemv2 `weight` x act -> `out` (f32), chunked exactly
    /// like `gemv_batched`. Q4_K/Q5_K/Q6_K only.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn record_gemv2(
        &mut self,
        backend: &WgpuBackend,
        key: &str,
        weight: &GpuTensor,
        input: &SpikeBuffer,
        out: &SpikeBuffer,
    ) -> Result<(), String> {
        let dtype = weight.dtype;
        if !matches!(dtype, DType::Q4K | DType::Q5K | DType::Q6K) {
            return Err(format!(
                "spike gemv2: unsupported dtype {} for {key:?}",
                dtype.name()
            ));
        }
        let pipeline = backend.gemv2_pipeline(dtype).cloned().ok_or_else(|| {
            format!(
                "spike gemv2: {} pipeline unavailable (gemv2 pipelines unavailable on this adapter)",
                dtype.name()
            )
        })?;
        let (n_rows, n_cols) = (weight.n_rows, weight.n_cols);
        if input.elems != n_cols {
            return Err(format!(
                "spike gemv2 {key:?}: input {} elems, weight n_cols {n_cols}",
                input.elems
            ));
        }
        if out.elems != n_rows {
            return Err(format!(
                "spike gemv2 {key:?}: out {} elems, weight n_rows {n_rows}",
                out.elems
            ));
        }
        if n_cols == 0 || !n_cols.is_multiple_of(256) {
            return Err(format!(
                "spike gemv2 {key:?}: n_cols {n_cols} not a positive multiple of 256"
            ));
        }
        let row_bytes = (n_cols / 256) * dtype.type_size();
        if weight.len != n_rows * row_bytes {
            return Err(format!(
                "spike gemv2 {key:?}: weight len {} != {n_rows}*{row_bytes}",
                weight.len
            ));
        }
        let act = match self.act_q8k.get(&n_cols) {
            Some(existing) => existing.clone(),
            None => {
                let created = backend.spike_create_act_q8k(n_cols)?;
                self.act_q8k.insert(n_cols, created.clone());
                created
            }
        };
        self.record_quantize_q8k(backend, input, &act, n_cols)?;
        let blocks_per_row = (n_cols / 256) as u32;
        let act_stride = blocks_per_row * 73;
        // Chunk rows exactly as gemv_batched (binding cap + dispatch cap,
        // 256-aligned chunk offsets).
        let binding_cap = (backend.limits.max_storage_buffer_binding_size.min(64 << 20)) as usize;
        let cap_rows = if binding_cap == 0 {
            1usize
        } else {
            (binding_cap / row_bytes).max(1)
        };
        let alignment = usize::try_from(backend.slab_alignment)
            .map_err(|_| "spike gemv2: slab alignment overflow".to_string())?;
        let quantum = alignment / gcd(row_bytes, alignment);
        let dispatch_cap = ((MAX_DISPATCH_WORKGROUPS as usize) / quantum).max(1) * quantum;
        let chunk_rows = (((cap_rows / quantum).max(1)) * quantum).min(dispatch_cap);
        let layout = pipeline.get_bind_group_layout(0);
        let mut row_start = 0usize;
        while row_start < n_rows {
            let chunk = chunk_rows.min(n_rows - row_start);
            let chunk_bytes = align_up((chunk * row_bytes) as u64, 4);
            backend.check_binding("spike gemv2 weights chunk", chunk_bytes)?;
            let base_key = format!(
                "gemv2s|{key}|{}|{}|{}|{}|{}|{}|{}",
                dtype.name(),
                weight.offset,
                weight.len,
                act.id,
                out.id,
                n_rows,
                n_cols
            );
            let params_key = format!("{base_key}|p|{row_start}");
            let params = backend.spike_params_cached(
                &params_key,
                &[
                    chunk as u32,
                    row_start as u32,
                    n_cols as u32,
                    blocks_per_row,
                    1,
                    act_stride,
                    n_rows as u32,
                ],
            );
            let chunk_offset = weight.offset + (row_start * row_bytes) as u64;
            let bind_key = format!("{base_key}|b|{row_start}");
            let bind_group = backend.spike_bind_group_cached(&bind_key, || {
                backend
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("inf-spike-gemv2"),
                        layout: &layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &weight.buffer,
                                    offset: chunk_offset,
                                    size: wgpu::BufferSize::new(chunk_bytes),
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: act.buffer.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: out.buffer.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: params.as_entire_binding(),
                            },
                        ],
                    })
            });
            let dispatch_x = (chunk as u32).div_ceil(GEMV2_ROWS_PER_WG);
            let mut pass = self
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("inf-spike-gemv2"),
                    timestamp_writes: None,
                });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(dispatch_x, 1, 1);
            row_start += chunk;
        }
        Ok(())
    }

    /// Record one gemv1 projection (b3-1 llama-style mapping): device-quantize `input` (f32) to
    /// Q8_K, then gemv1 `weight` x act -> `out` (f32), chunked exactly
    /// like `gemv_batched`. Quantization reuses the same chain-local
    /// Q8_K activation buffer (`act_q8k`) as `record_gemv2`.
    /// Q4_K/Q5_K/Q6_K only.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn record_gemv1(
        &mut self,
        backend: &WgpuBackend,
        key: &str,
        weight: &GpuTensor,
        input: &SpikeBuffer,
        out: &SpikeBuffer,
    ) -> Result<(), String> {
        let dtype = weight.dtype;
        if !matches!(dtype, DType::Q4K | DType::Q5K | DType::Q6K) {
            return Err(format!(
                "spike gemv1: unsupported dtype {} for {key:?}",
                dtype.name()
            ));
        }
        let pipeline = backend.gemv1_pipeline(dtype).cloned().ok_or_else(|| {
            format!(
                "spike gemv1: {} pipeline unavailable (gemv1 pipelines unavailable on this adapter)",
                dtype.name()
            )
        })?;
        let (n_rows, n_cols) = (weight.n_rows, weight.n_cols);
        if input.elems != n_cols {
            return Err(format!(
                "spike gemv1 {key:?}: input {} elems, weight n_cols {n_cols}",
                input.elems
            ));
        }
        if out.elems != n_rows {
            return Err(format!(
                "spike gemv1 {key:?}: out {} elems, weight n_rows {n_rows}",
                out.elems
            ));
        }
        if n_cols == 0 || !n_cols.is_multiple_of(256) {
            return Err(format!(
                "spike gemv1 {key:?}: n_cols {n_cols} not a positive multiple of 256"
            ));
        }
        let row_bytes = (n_cols / 256) * dtype.type_size();
        if weight.len != n_rows * row_bytes {
            return Err(format!(
                "spike gemv1 {key:?}: weight len {} != {n_rows}*{row_bytes}",
                weight.len
            ));
        }
        let act = match self.act_q8k.get(&n_cols) {
            Some(existing) => existing.clone(),
            None => {
                let created = backend.spike_create_act_q8k(n_cols)?;
                self.act_q8k.insert(n_cols, created.clone());
                created
            }
        };
        self.record_quantize_q8k(backend, input, &act, n_cols)?;
        let blocks_per_row = (n_cols / 256) as u32;
        let act_stride = blocks_per_row * 73;
        // Chunk rows exactly as gemv_batched (binding cap + dispatch cap,
        // 256-aligned chunk offsets).
        let binding_cap = (backend.limits.max_storage_buffer_binding_size.min(64 << 20)) as usize;
        let cap_rows = if binding_cap == 0 {
            1usize
        } else {
            (binding_cap / row_bytes).max(1)
        };
        let alignment = usize::try_from(backend.slab_alignment)
            .map_err(|_| "spike gemv1: slab alignment overflow".to_string())?;
        let quantum = alignment / gcd(row_bytes, alignment);
        let dispatch_cap = ((MAX_DISPATCH_WORKGROUPS as usize) / quantum).max(1) * quantum;
        let chunk_rows = (((cap_rows / quantum).max(1)) * quantum).min(dispatch_cap);
        let layout = pipeline.get_bind_group_layout(0);
        let mut row_start = 0usize;
        while row_start < n_rows {
            let chunk = chunk_rows.min(n_rows - row_start);
            let chunk_bytes = align_up((chunk * row_bytes) as u64, 4);
            backend.check_binding("spike gemv1 weights chunk", chunk_bytes)?;
            let base_key = format!(
                "gemv1s|{key}|{}|{}|{}|{}|{}|{}|{}",
                dtype.name(),
                weight.offset,
                weight.len,
                act.id,
                out.id,
                n_rows,
                n_cols
            );
            let params_key = format!("{base_key}|p|{row_start}");
            let params = backend.spike_params_cached(
                &params_key,
                &[
                    chunk as u32,
                    row_start as u32,
                    n_cols as u32,
                    blocks_per_row,
                    1,
                    act_stride,
                    n_rows as u32,
                ],
            );
            let chunk_offset = weight.offset + (row_start * row_bytes) as u64;
            let bind_key = format!("{base_key}|b|{row_start}");
            let bind_group = backend.spike_bind_group_cached(&bind_key, || {
                backend
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("inf-spike-gemv1"),
                        layout: &layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &weight.buffer,
                                    offset: chunk_offset,
                                    size: wgpu::BufferSize::new(chunk_bytes),
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: act.buffer.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: out.buffer.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: params.as_entire_binding(),
                            },
                        ],
                    })
            });
            let dispatch_x = (chunk as u32).div_ceil(GEMV1_ROWS_PER_WG);
            let mut pass = self
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("inf-spike-gemv1"),
                    timestamp_writes: None,
                });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(dispatch_x, 1, 1);
            row_start += chunk;
        }
        Ok(())
    }

    /// Record RMSNorm `x,w -> out` (all same length).
    #[doc(hidden)]
    pub fn record_rmsnorm(
        &mut self,
        backend: &WgpuBackend,
        x: &SpikeBuffer,
        w: &SpikeBuffer,
        out: &SpikeBuffer,
        eps: f32,
    ) -> Result<(), String> {
        let n = x.elems;
        if w.elems != n || out.elems != n {
            return Err(format!(
                "spike rmsnorm: lengths x={} w={} out={}",
                x.elems, w.elems, out.elems
            ));
        }
        if !eps.is_finite() {
            return Err("spike rmsnorm: non-finite eps".to_string());
        }
        let pipeline = &backend.pipelines.rmsnorm;
        let key = format!("rms|{}|{}|{}|{}|{}", x.id, w.id, out.id, n, eps.to_bits());
        let params =
            backend.spike_params_cached(&format!("{key}|p"), &[n as u32, eps.to_bits(), 0, 0]);
        let layout = pipeline.get_bind_group_layout(0);
        let bind_group = backend.spike_bind_group_cached(&key, || {
            backend
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("inf-spike-rmsnorm"),
                    layout: &layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: x.buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: w.buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: out.buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: params.as_entire_binding(),
                        },
                    ],
                })
        });
        let mut pass = self
            .encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("inf-spike-rmsnorm"),
                timestamp_writes: None,
            });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
        Ok(())
    }

    /// Record in-place partial RoPE on `x`.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn record_rope(
        &mut self,
        backend: &WgpuBackend,
        x: &SpikeBuffer,
        cos: &SpikeBuffer,
        sin: &SpikeBuffer,
        n_heads: usize,
        head_dim: usize,
        rot_dim: usize,
        head_stride: usize,
    ) -> Result<(), String> {
        if rot_dim == 0 || !rot_dim.is_multiple_of(2) {
            return Err(format!(
                "spike rope: rot_dim {rot_dim} must be a positive even number"
            ));
        }
        check_rope(
            x.elems,
            &vec![0.0f32; rot_dim / 2],
            &vec![0.0f32; rot_dim / 2],
            n_heads,
            head_dim,
            rot_dim,
            head_stride,
        )
        .map_err(|e| format!("spike rope: {e}"))?;
        if cos.elems != rot_dim / 2 || sin.elems != rot_dim / 2 {
            return Err(format!(
                "spike rope: cos/sin elems {}/{} != {}",
                cos.elems,
                sin.elems,
                rot_dim / 2
            ));
        }
        let pipeline = &backend.pipelines.rope;
        let half_rot = rot_dim / 2;
        let total_pairs = n_heads * half_rot;
        let total_workgroups = u32::try_from(total_pairs.div_ceil(256))
            .map_err(|_| "spike rope: workgroup count overflow".to_string())?;
        let layout = pipeline.get_bind_group_layout(0);
        for (wg_offset, wg_count) in dispatch_chunks(total_workgroups) {
            let pair_start = wg_offset * 256;
            let key = format!(
                "rope|{}|{}|{}|{}|{}|{}|{}|{}",
                x.id, cos.id, sin.id, n_heads, head_dim, rot_dim, head_stride, pair_start
            );
            let params = backend.spike_params_cached(
                &format!("{key}|p"),
                &[
                    n_heads as u32,
                    half_rot as u32,
                    head_dim as u32,
                    rot_dim as u32,
                    pair_start,
                    head_stride as u32,
                ],
            );
            let bind_group = backend.spike_bind_group_cached(&key, || {
                backend
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("inf-spike-rope"),
                        layout: &layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: x.buffer.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: cos.buffer.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: sin.buffer.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: params.as_entire_binding(),
                            },
                        ],
                    })
            });
            let mut pass = self
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("inf-spike-rope"),
                    timestamp_writes: None,
                });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(wg_count, 1, 1);
        }
        Ok(())
    }

    /// Record a device-to-device KV write: `src` (kv_dim f32) -> KV
    /// buffer of `layer` at `pos`.
    #[doc(hidden)]
    pub fn record_kv_write(
        &mut self,
        kv: &SpikeKvStore,
        layer: usize,
        is_key: bool,
        pos: usize,
        src: &SpikeBuffer,
    ) -> Result<(), String> {
        if src.elems != kv.inner.kv_dim {
            return Err(format!(
                "spike kv_write: src {} elems, kv_dim {}",
                src.elems, kv.inner.kv_dim
            ));
        }
        let buffer = kv.inner.buffer(layer, is_key)?;
        let offset = kv.inner.offset(pos)?;
        let bytes = (kv.inner.kv_dim as u64) * 4;
        self.encoder
            .copy_buffer_to_buffer(&src.buffer, 0, buffer, offset, bytes);
        // Deferred: the KV length advances in `spike_submit_wait`, so
        // an unsubmitted/dropped chain cannot corrupt the KV bound.
        self.pending_kv_len
            .push((Arc::clone(&kv.inner.len), pos + 1));
        Ok(())
    }

    /// Record attention decode for one layer at `pos` over the spike
    /// KV store, `q` device tensor -> `out` device tensor.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn record_attention_decode(
        &mut self,
        backend: &WgpuBackend,
        kv: &SpikeKvStore,
        q: &SpikeBuffer,
        out: &SpikeBuffer,
        layer: usize,
        pos: usize,
        n_head: usize,
        n_kv: usize,
        head_dim: usize,
        q_stride: usize,
        gate_offset: u32,
        scale: f32,
    ) -> Result<(), String> {
        validate_attention(
            layer,
            pos,
            n_head,
            n_kv,
            head_dim,
            q_stride,
            gate_offset,
            q.elems,
            out.elems,
        )?;
        if layer >= kv.inner.n_layer {
            return Err(format!(
                "kv attention: layer {layer} out of range ({} layers)",
                kv.inner.n_layer
            ));
        }
        if n_kv * head_dim != kv.inner.kv_dim {
            return Err(format!(
                "kv attention: n_kv*head_dim {} != kv_dim {}",
                n_kv * head_dim,
                kv.inner.kv_dim
            ));
        }
        if pos >= kv.inner.max_pos {
            return Err(format!(
                "kv attention: pos {pos} out of range ({} positions)",
                kv.inner.max_pos
            ));
        }
        {
            let mut bound = *kv.inner.len.lock().unwrap_or_else(|p| p.into_inner());
            for (len_arc, needed) in &self.pending_kv_len {
                if Arc::ptr_eq(len_arc, &kv.inner.len) {
                    bound = bound.max(*needed);
                }
            }
            if pos >= bound {
                return Err(format!(
                    "kv attention: pos {pos} beyond written length {bound}"
                ));
            }
        }
        let n_head_u32 =
            u32::try_from(n_head).map_err(|_| "kv attention: n_head overflow".to_string())?;
        if n_head_u32 > MAX_DISPATCH_WORKGROUPS {
            return Err(format!(
                "kv attention: n_head {n_head} exceeds dispatch limit {MAX_DISPATCH_WORKGROUPS}"
            ));
        }
        let (scores_buffer, scores_cap) = kv.inner.ensure_scores(n_head, pos + 1)?;
        let k_buffer = kv.inner.buffer(layer, true)?;
        let v_buffer = kv.inner.buffer(layer, false)?;
        let group = (n_head / n_kv) as u32;
        let key = format!(
            "attn|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
            kv.id,
            layer,
            pos,
            q.id,
            out.id,
            scores_cap,
            n_head,
            n_kv,
            head_dim,
            q_stride,
            gate_offset,
            scale.to_bits(),
            kv.inner.kv_dim,
            kv.inner.max_pos
        );
        let params = backend.spike_params_cached(
            &format!("{key}|p"),
            &[
                pos as u32,
                head_dim as u32,
                kv.inner.kv_dim as u32,
                q_stride as u32,
                gate_offset,
                scores_cap as u32,
                group,
                scale.to_bits(),
            ],
        );
        let pipeline = &kv.inner.attn_pipeline;
        let layout = pipeline.get_bind_group_layout(0);
        let bind_group = backend.spike_bind_group_cached(&key, || {
            backend
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("inf-spike-attention"),
                    layout: &layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: q.buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: k_buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: v_buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: scores_buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: out.buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: params.as_entire_binding(),
                        },
                    ],
                })
        });
        let mut pass = self
            .encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("inf-spike-attention"),
                timestamp_writes: None,
            });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(n_head_u32, 1, 1);
        Ok(())
    }
}

/// Spike-only concrete KV handle (wraps the production `WgpuKvStore`
/// buffers/scores scratch); callable only by the gpu_device_spike
/// example.
#[doc(hidden)]
pub struct SpikeKvStore {
    id: u64,
    inner: WgpuKvStore,
}

impl SpikeKvStore {
    pub fn kv_dim(&self) -> usize {
        self.inner.kv_dim
    }
    pub fn max_pos(&self) -> usize {
        self.inner.max_pos
    }
    pub fn n_layer(&self) -> usize {
        self.inner.n_layer
    }
    /// Host write through to the device KV buffers (fill path).
    pub fn write(
        &self,
        layer: usize,
        is_key: bool,
        pos: usize,
        data: &[f32],
    ) -> Result<(), String> {
        self.inner.write(layer, is_key, pos, data)
    }
    /// Sync attention decode over the same buffers (correctness anchor
    /// for the chain variant).
    #[allow(clippy::too_many_arguments)]
    pub fn attention_decode_sync(
        &self,
        q: &[f32],
        layer: usize,
        pos: usize,
        n_head: usize,
        n_kv: usize,
        head_dim: usize,
        q_stride: usize,
        gate_offset: u32,
        scale: f32,
        out: &mut [f32],
    ) -> Result<(), String> {
        self.inner.attention_decode(
            q,
            layer,
            pos,
            n_head,
            n_kv,
            head_dim,
            q_stride,
            gate_offset,
            scale,
            out,
        )
    }
    /// Current attention bound (written length).
    pub fn len_bound(&self) -> usize {
        *self.inner.len.lock().unwrap_or_else(|p| p.into_inner())
    }
    /// Unique id within the owning backend.
    pub fn id(&self) -> u64 {
        self.id
    }
}

/// Spike-only batched-GDN store: concatenated state, one dispatch per
/// layer step (16 workgroups). Callable only by the gpu_device_spike
/// example (and GPU-gated tests); production `reserve_gdn` unchanged.
#[doc(hidden)]
pub struct BatchedGdnStore {
    id: u64,
    buffer: wgpu::Buffer,
    device: wgpu::Device,
    queue: wgpu::Queue,
    n_heads: usize,
    groups: usize,
    state_dim: usize,
    pipeline: wgpu::ComputePipeline,
    uncaptured: Arc<Mutex<Vec<String>>>,
    total_u64: u64,
    kv_counter: Arc<AtomicU64>,
    bind_cache: Mutex<HashMap<String, (wgpu::BindGroup, wgpu::Buffer)>>,
}

impl BatchedGdnStore {
    pub fn n_heads(&self) -> usize {
        self.n_heads
    }
    pub fn groups(&self) -> usize {
        self.groups
    }
    pub fn state_dim(&self) -> usize {
        self.state_dim
    }

    fn validate_inputs(
        &self,
        k: &[f32],
        v: &[f32],
        q: &[f32],
        gates: &[f32],
        betas: &[f32],
        out_len: usize,
    ) -> Result<(), String> {
        let s = self.state_dim;
        if k.len() != self.groups * s || q.len() != self.groups * s {
            return Err(format!(
                "gdn batched step: k/q must have {} values (groups*s), got {}/{}",
                self.groups * s,
                k.len(),
                q.len()
            ));
        }
        if v.len() != self.n_heads * s || out_len != self.n_heads * s {
            return Err(format!(
                "gdn batched step: v/out must have {} values (heads*s), got {}/{out_len}",
                self.n_heads * s,
                v.len()
            ));
        }
        if gates.len() != self.n_heads || betas.len() != self.n_heads {
            return Err(format!(
                "gdn batched step: gates/betas must have {} values, got {}/{}",
                self.n_heads,
                gates.len(),
                betas.len()
            ));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_group_and_params(
        &self,
        k: &wgpu::Buffer,
        v: &wgpu::Buffer,
        q: &wgpu::Buffer,
        gates: &wgpu::Buffer,
        betas: &wgpu::Buffer,
        out: &wgpu::Buffer,
        scale: f32,
        key: &str,
    ) -> (wgpu::BindGroup, wgpu::Buffer) {
        let mut cache = self
            .bind_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some((group, params)) = cache.get(key) {
            return (group.clone(), params.clone());
        }
        let params_bytes = u32_words_to_bytes(&[
            self.state_dim as u32,
            self.groups as u32,
            scale.to_bits(),
            0,
        ]);
        let params = make_uniform_buffer(&self.device, &self.queue, &params_bytes);
        let layout = self.pipeline.get_bind_group_layout(0);
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("inf-spike-gdn-batched"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: k.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: v.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: q.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: out.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: gates.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: betas.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        cache.insert(key.to_string(), (group.clone(), params.clone()));
        (group, params)
    }

    /// Sync batched step (fresh uploads + one dispatch + readback),
    /// mirrors the per-head `WgpuGdnStore::step` contract for all heads.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn step_batched_sync(
        &self,
        k: &[f32],
        v: &[f32],
        q: &[f32],
        gates: &[f32],
        betas: &[f32],
        scale: f32,
        out: &mut [f32],
    ) -> Result<(), String> {
        drain_error_list(&self.uncaptured)?;
        self.validate_inputs(k, v, q, gates, betas, out.len())?;
        let upload = |label: &str, data: &[f32]| -> Result<wgpu::Buffer, String> {
            let buffer = create_storage_buffer(
                &self.device,
                label,
                (data.len() as u64) * 4,
                wgpu::BufferUsages::COPY_DST,
            )?;
            write_chunks(&self.queue, &buffer, 0, &f32_slice_to_bytes(data));
            Ok(buffer)
        };
        let k_buffer = upload("inf-spike-gdn-k", k)?;
        let v_buffer = upload("inf-spike-gdn-v", v)?;
        let q_buffer = upload("inf-spike-gdn-q", q)?;
        let gates_buffer = upload("inf-spike-gdn-gates", gates)?;
        let betas_buffer = upload("inf-spike-gdn-betas", betas)?;
        let out_buffer = create_storage_buffer(
            &self.device,
            "inf-spike-gdn-out",
            (out.len() as u64) * 4,
            wgpu::BufferUsages::COPY_SRC,
        )?;
        // Fresh buffers each call: build the group directly (no cache).
        let params_bytes = u32_words_to_bytes(&[
            self.state_dim as u32,
            self.groups as u32,
            scale.to_bits(),
            0,
        ]);
        let params = make_uniform_buffer(&self.device, &self.queue, &params_bytes);
        let layout = self.pipeline.get_bind_group_layout(0);
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("inf-spike-gdn-batched-sync"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: k_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: v_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: q_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: out_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: gates_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: betas_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("inf-spike-gdn-batched-sync"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("inf-spike-gdn-batched-sync"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(self.n_heads as u32, 1, 1);
        }
        self.queue.submit(std::iter::once(encoder.finish()));
        let result = read_f32_buffer(&self.device, &self.queue, &out_buffer, 0, out.len())?;
        out.copy_from_slice(&result);
        drain_error_list(&self.uncaptured)?;
        Ok(())
    }

    /// Record one batched step into a chain (device-resident inputs).
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn record_step(
        &self,
        chain: &mut DeviceChain,
        k: &SpikeBuffer,
        v: &SpikeBuffer,
        q: &SpikeBuffer,
        gates: &SpikeBuffer,
        betas: &SpikeBuffer,
        out: &SpikeBuffer,
        scale: f32,
    ) -> Result<(), String> {
        let s = self.state_dim;
        if k.elems != self.groups * s || q.elems != self.groups * s {
            return Err(format!(
                "gdn batched record: k/q elems {}/{} != groups*s {}",
                k.elems,
                q.elems,
                self.groups * s
            ));
        }
        if v.elems != self.n_heads * s || out.elems != self.n_heads * s {
            return Err(format!(
                "gdn batched record: v/out elems {}/{} != heads*s {}",
                v.elems,
                out.elems,
                self.n_heads * s
            ));
        }
        if gates.elems != self.n_heads || betas.elems != self.n_heads {
            return Err(format!(
                "gdn batched record: gates/betas elems {}/{} != heads {}",
                gates.elems, betas.elems, self.n_heads
            ));
        }
        let key = format!(
            "gdnb|{}|{}|{}|{}|{}|{}|{}|{}",
            self.id,
            k.id,
            v.id,
            q.id,
            gates.id,
            betas.id,
            out.id,
            scale.to_bits()
        );
        let (bind_group, _params) = self.bind_group_and_params(
            &k.buffer,
            &v.buffer,
            &q.buffer,
            &gates.buffer,
            &betas.buffer,
            &out.buffer,
            scale,
            &key,
        );
        let mut pass = chain
            .encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("inf-spike-gdn-batched"),
                timestamp_writes: None,
            });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(self.n_heads as u32, 1, 1);
        Ok(())
    }

    /// Zero the concatenated state.
    pub fn reset(&self) -> Result<(), String> {
        let zeros = vec![0u8; self.state_dim * self.state_dim * self.n_heads * 4];
        write_chunks(&self.queue, &self.buffer, 0, &zeros);
        drain_error_list(&self.uncaptured)
    }

    /// Raw state matrix for one value head (test/debug).
    pub fn read_state(&self, head: usize) -> Result<Vec<f32>, String> {
        if head >= self.n_heads {
            return Err(format!(
                "gdn batched read_state: head {head} out of range ({} heads)",
                self.n_heads
            ));
        }
        drain_error_list(&self.uncaptured)?;
        let elems = self.state_dim * self.state_dim;
        let result = read_f32_buffer(
            &self.device,
            &self.queue,
            &self.buffer,
            (head * elems * 4) as u64,
            elems,
        )?;
        drain_error_list(&self.uncaptured)?;
        Ok(result)
    }
}

impl Drop for BatchedGdnStore {
    fn drop(&mut self) {
        let total = self.total_u64;
        let _ = self
            .kv_counter
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
                Some(current.saturating_sub(total))
            });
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
        let _row_bytes = check_matvec(dtype, data, n_rows, x, out)?;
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
        self.gemv_batched(
            key,
            dtype,
            data,
            n_rows,
            x,
            1,
            out,
            SpikeGemvKind::Production,
        )?;
        self.drain_uncaptured()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn matvec_multi(
        &self,
        key: &str,
        dtype: DType,
        data: &[u8],
        n_rows: usize,
        xs: &[f32],
        n_tokens: usize,
        out: &mut [f32],
    ) -> Result<(), String> {
        self.drain_uncaptured()?;
        self.gemv_batched(
            key,
            dtype,
            data,
            n_rows,
            xs,
            n_tokens,
            out,
            SpikeGemvKind::Production,
        )?;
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

    #[allow(clippy::too_many_arguments)]
    fn rope(
        &self,
        x: &mut [f32],
        cos: &[f32],
        sin: &[f32],
        n_heads: usize,
        head_dim: usize,
        rot_dim: usize,
        head_stride: usize,
    ) -> Result<(), String> {
        self.drain_uncaptured()?;
        check_rope(x.len(), cos, sin, n_heads, head_dim, rot_dim, head_stride)?;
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
        let head_stride_u32 =
            u32::try_from(head_stride).map_err(|_| "rope: head_stride overflow".to_string())?;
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
                head_stride_u32,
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
        Ok(Box::new(self.make_wgpu_kv(n_layer, kv_dim, max_pos)?))
    }

    fn reserve_gdn(&self, n_heads: usize, state_dim: usize) -> Result<Box<dyn GdnStore>, String> {
        if n_heads == 0 || state_dim == 0 {
            return Err(format!(
                "reserve_gdn: dimensions must be positive, got n_heads={n_heads} state_dim={state_dim}"
            ));
        }
        // The WGSL kernel keeps one delta row in workgroup memory.
        if state_dim > 256 {
            return Err(format!(
                "reserve_gdn: state_dim {state_dim} exceeds the supported 256"
            ));
        }
        let per_head_elems = state_dim
            .checked_mul(state_dim)
            .ok_or_else(|| "reserve_gdn: size overflow".to_string())?;
        let per_head_bytes = (per_head_elems as u64)
            .checked_mul(4)
            .ok_or_else(|| "reserve_gdn: size overflow".to_string())?;
        if per_head_bytes > self.limits.max_buffer_size {
            return Err(format!(
                "reserve_gdn: per-head buffer {per_head_bytes} bytes exceeds max_buffer_size {}",
                self.limits.max_buffer_size
            ));
        }
        let total = per_head_bytes
            .checked_mul(n_heads as u64)
            .ok_or_else(|| "reserve_gdn: size overflow".to_string())?;
        let zeros = vec![0u8; per_head_bytes as usize];
        let mut buffers = Vec::with_capacity(n_heads);
        for head in 0..n_heads {
            let label = format!("inf-gdn-h{head}");
            let buffer = create_storage_buffer(
                &self.device,
                &label,
                per_head_bytes,
                wgpu::BufferUsages::COPY_SRC,
            )?;
            self.queue.write_buffer(&buffer, 0, &zeros);
            buffers.push(buffer);
        }
        self.kv_reserved_bytes.fetch_add(total, Ordering::Relaxed);
        Ok(Box::new(WgpuGdnStore {
            buffers,
            device: self.device.clone(),
            queue: self.queue.clone(),
            n_heads,
            state_dim,
            pipeline: self.pipelines.gdn_step.clone(),
            uncaptured: Arc::clone(&self.uncaptured),
            total_u64: total,
            kv_counter: Arc::clone(&self.kv_reserved_bytes),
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
    attn_pipeline: wgpu::ComputePipeline,
    /// Attention bound: positions `0..len` are valid.
    len: Arc<Mutex<usize>>,
    /// Lazily allocated scores scratch: (buffer, n_head, per-head cap).
    /// Grown (recreated) only when a call needs more room.
    scores: Mutex<Option<(wgpu::Buffer, usize, usize)>>,
    max_binding: u64,
    max_buffer: u64,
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

    /// Scores scratch: reuse when it fits, else (re)create at the exact
    /// size needed (grow-only recreation; shared by sync + spike chain).
    fn ensure_scores(
        &self,
        n_head: usize,
        per_head_needed: usize,
    ) -> Result<(wgpu::Buffer, usize), String> {
        let mut slot = self.scores.lock().unwrap_or_else(|p| p.into_inner());
        let reusable = match &*slot {
            Some((_, nh, cap)) => *nh == n_head && *cap >= per_head_needed,
            None => false,
        };
        if reusable {
            let (buffer, _, cap) = slot.as_ref().expect("reusable scores");
            return Ok((buffer.clone(), *cap));
        }
        let elems = n_head
            .checked_mul(per_head_needed)
            .ok_or_else(|| "kv attention: scores size overflow".to_string())?;
        let bytes = (elems as u64) * 4;
        if bytes > self.max_binding || bytes > self.max_buffer {
            return Err(format!(
                "kv attention: scores {bytes} bytes exceeds binding/buffer caps {}/{}",
                self.max_binding, self.max_buffer
            ));
        }
        let buffer = create_storage_buffer(
            &self.device,
            "inf-attention-scores",
            bytes,
            wgpu::BufferUsages::empty(),
        )?;
        *slot = Some((buffer.clone(), n_head, per_head_needed));
        Ok((buffer, per_head_needed))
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
        {
            let mut len = self.len.lock().unwrap_or_else(|p| p.into_inner());
            if pos >= *len {
                *len = pos + 1;
            }
        }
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

    fn truncate(&self, len: usize) -> Result<(), String> {
        if len > self.max_pos {
            return Err(format!(
                "kv truncate: len {len} exceeds {} positions",
                self.max_pos
            ));
        }
        let mut bound = self.len.lock().unwrap_or_else(|p| p.into_inner());
        *bound = len;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_decode(
        &self,
        q: &[f32],
        layer: usize,
        pos: usize,
        n_head: usize,
        n_kv: usize,
        head_dim: usize,
        q_stride: usize,
        gate_offset: u32,
        scale: f32,
        out: &mut [f32],
    ) -> Result<(), String> {
        drain_error_list(&self.uncaptured)?;
        validate_attention(
            layer,
            pos,
            n_head,
            n_kv,
            head_dim,
            q_stride,
            gate_offset,
            q.len(),
            out.len(),
        )?;
        if layer >= self.n_layer {
            return Err(format!(
                "kv attention: layer {layer} out of range ({} layers)",
                self.n_layer
            ));
        }
        if n_kv * head_dim != self.kv_dim {
            return Err(format!(
                "kv attention: n_kv*head_dim {} != kv_dim {}",
                n_kv * head_dim,
                self.kv_dim
            ));
        }
        if pos >= self.max_pos {
            return Err(format!(
                "kv attention: pos {pos} out of range ({} positions)",
                self.max_pos
            ));
        }
        {
            let bound = self.len.lock().unwrap_or_else(|p| p.into_inner());
            if pos >= *bound {
                return Err(format!(
                    "kv attention: pos {pos} beyond written length {bound}"
                ));
            }
        }
        let n_head_u32 =
            u32::try_from(n_head).map_err(|_| "kv attention: n_head overflow".to_string())?;
        if n_head_u32 > MAX_DISPATCH_WORKGROUPS {
            return Err(format!(
                "kv attention: n_head {n_head} exceeds dispatch limit {MAX_DISPATCH_WORKGROUPS}"
            ));
        }
        let per_head_needed = pos + 1;
        let layer_bytes = (self.kv_dim as u64)
            .checked_mul(self.max_pos as u64)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| "kv attention: size overflow".to_string())?;
        if layer_bytes > self.max_binding {
            return Err(format!(
                "kv attention: layer buffer {layer_bytes} bytes exceeds storage binding cap {}",
                self.max_binding
            ));
        }
        let q_bytes = (q.len() as u64) * 4;
        let out_bytes = (out.len() as u64) * 4;
        for (what, bytes) in [("q", q_bytes), ("out", out_bytes)] {
            if bytes > self.max_binding {
                return Err(format!(
                    "kv attention: {what} {bytes} bytes exceeds storage binding cap {}",
                    self.max_binding
                ));
            }
        }

        let (scores_buffer, scores_cap) = self.ensure_scores(n_head, per_head_needed)?;

        let q_buffer = create_storage_buffer(
            &self.device,
            "inf-attention-q",
            q_bytes.max(4),
            wgpu::BufferUsages::COPY_DST,
        )?;
        write_chunks(&self.queue, &q_buffer, 0, &f32_slice_to_bytes(q));
        let out_buffer = create_storage_buffer(
            &self.device,
            "inf-attention-out",
            out_bytes,
            wgpu::BufferUsages::COPY_SRC,
        )?;
        let group = (n_head / n_kv) as u32;
        let params_bytes = u32_words_to_bytes(&[
            pos as u32,
            head_dim as u32,
            self.kv_dim as u32,
            q_stride as u32,
            gate_offset,
            scores_cap as u32,
            group,
            scale.to_bits(),
        ]);
        let params = make_uniform_buffer(&self.device, &self.queue, &params_bytes);
        let k_buffer = self.buffer(layer, true)?;
        let v_buffer = self.buffer(layer, false)?;
        let bind_layout = self.attn_pipeline.get_bind_group_layout(0);
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("inf-attention"),
            layout: &bind_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: q_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: k_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: v_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: scores_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: out_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("inf-attention"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("inf-attention"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.attn_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(n_head_u32, 1, 1);
        }
        self.queue.submit(std::iter::once(encoder.finish()));
        let result = read_f32_buffer(&self.device, &self.queue, &out_buffer, 0, out.len())?;
        if result.len() != out.len() {
            return Err("wgpu attention: readback length mismatch".to_string());
        }
        out.copy_from_slice(&result);
        drain_error_list(&self.uncaptured)?;
        Ok(())
    }
}

/// GPU gated-delta-net store: one state buffer per head.
pub struct WgpuGdnStore {
    buffers: Vec<wgpu::Buffer>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    n_heads: usize,
    state_dim: usize,
    pipeline: wgpu::ComputePipeline,
    uncaptured: Arc<Mutex<Vec<String>>>,
    total_u64: u64,
    kv_counter: Arc<AtomicU64>,
}

impl WgpuGdnStore {
    fn buffer(&self, head: usize) -> Result<&wgpu::Buffer, String> {
        if head >= self.n_heads {
            return Err(format!(
                "gdn: head {head} out of range ({} heads)",
                self.n_heads
            ));
        }
        Ok(&self.buffers[head])
    }
}

impl GdnStore for WgpuGdnStore {
    fn step(
        &self,
        head: usize,
        k: &[f32],
        v: &[f32],
        q: &[f32],
        gate: f32,
        beta: f32,
        scale: f32,
        out: &mut [f32],
    ) -> Result<(), String> {
        drain_error_list(&self.uncaptured)?;
        let state_buffer = self.buffer(head)?;
        let s = self.state_dim;
        if k.len() != s || v.len() != s || q.len() != s || out.len() != s {
            return Err(format!(
                "gdn step: k/v/q/out must have {s} values, got {}/{}/{}/{}",
                k.len(),
                v.len(),
                q.len(),
                out.len()
            ));
        }
        let upload = |label: &str, data: &[f32]| -> Result<wgpu::Buffer, String> {
            let buffer = create_storage_buffer(
                &self.device,
                label,
                (data.len() as u64) * 4,
                wgpu::BufferUsages::COPY_DST,
            )?;
            write_chunks(&self.queue, &buffer, 0, &f32_slice_to_bytes(data));
            Ok(buffer)
        };
        let k_buffer = upload("inf-gdn-k", k)?;
        let v_buffer = upload("inf-gdn-v", v)?;
        let q_buffer = upload("inf-gdn-q", q)?;
        let out_buffer = create_storage_buffer(
            &self.device,
            "inf-gdn-out",
            (s as u64) * 4,
            wgpu::BufferUsages::COPY_SRC,
        )?;
        let params_bytes =
            u32_words_to_bytes(&[s as u32, gate.to_bits(), beta.to_bits(), scale.to_bits()]);
        let params = make_uniform_buffer(&self.device, &self.queue, &params_bytes);
        let bind_layout = self.pipeline.get_bind_group_layout(0);
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("inf-gdn-step"),
            layout: &bind_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: state_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: k_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: v_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: q_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: out_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("inf-gdn-step"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("inf-gdn-step"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        self.queue.submit(std::iter::once(encoder.finish()));
        let result = read_f32_buffer(&self.device, &self.queue, &out_buffer, 0, s)?;
        if result.len() != out.len() {
            return Err("wgpu gdn: readback length mismatch".to_string());
        }
        out.copy_from_slice(&result);
        drain_error_list(&self.uncaptured)?;
        Ok(())
    }

    fn reset(&self) -> Result<(), String> {
        // Zero FIRST, unconditionally: a stale uncaptured error must never
        // leave the previous session's recurrent state in the buffers.
        // The drain afterwards surfaces any pending error to the caller.
        let zeros = vec![0u8; self.state_dim * self.state_dim * 4];
        for buffer in &self.buffers {
            self.queue.write_buffer(buffer, 0, &zeros);
        }
        drain_error_list(&self.uncaptured)
    }

    fn read_state(&self, head: usize) -> Result<Vec<f32>, String> {
        drain_error_list(&self.uncaptured)?;
        let buffer = self.buffer(head)?;
        let result = read_f32_buffer(
            &self.device,
            &self.queue,
            buffer,
            0,
            self.state_dim * self.state_dim,
        )?;
        drain_error_list(&self.uncaptured)?;
        Ok(result)
    }

    fn state_dim(&self) -> usize {
        self.state_dim
    }

    fn n_heads(&self) -> usize {
        self.n_heads
    }
}

impl Drop for WgpuGdnStore {
    fn drop(&mut self) {
        let total = self.total_u64;
        let _ = self
            .kv_counter
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
                Some(current.saturating_sub(total))
            });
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
    fn gemv_multi_q4_k_and_q8_0_match_cpu() {
        let Some(backend) = try_backend() else { return };
        // Q4_K, n_tokens=3, row tail (65 rows).
        let mut lcg = Lcg(222);
        let (rows, cols, n_tokens) = (65usize, 1024usize, 3usize);
        let data = build_q4_k(&mut lcg, rows, cols);
        let mut lcg = Lcg(2024);
        let xs: Vec<f32> = (0..n_tokens * cols).map(|_| lcg.next_f32()).collect();
        let mut cpu = vec![0.0f32; n_tokens * rows];
        ops::matvec_multi(DType::Q4K, &data, rows, &xs, n_tokens, &mut cpu).unwrap();
        let mut gpu = vec![0.0f32; n_tokens * rows];
        backend
            .matvec_multi(
                "test-multi-q4_k",
                DType::Q4K,
                &data,
                rows,
                &xs,
                n_tokens,
                &mut gpu,
            )
            .unwrap();
        assert!(gpu.iter().all(|v| v.is_finite()), "gpu output non-finite");
        let cos = parity::cosine(&cpu, &gpu).expect("cosine");
        assert!(
            cos > 0.99999,
            "matvec_multi Q4_K cosine {cos} too low\ncpu={cpu:?}\ngpu={gpu:?}"
        );
        // Q8_0, n_tokens=3, row tail (37 rows).
        let mut lcg = Lcg(33);
        let (rows, cols) = (37usize, 512usize);
        let data = build_q8_0(&mut lcg, rows, cols);
        let mut lcg = Lcg(3030);
        let xs: Vec<f32> = (0..n_tokens * cols).map(|_| lcg.next_f32()).collect();
        let mut cpu = vec![0.0f32; n_tokens * rows];
        ops::matvec_multi(DType::Q8_0, &data, rows, &xs, n_tokens, &mut cpu).unwrap();
        let mut gpu = vec![0.0f32; n_tokens * rows];
        backend
            .matvec_multi(
                "test-multi-q8_0",
                DType::Q8_0,
                &data,
                rows,
                &xs,
                n_tokens,
                &mut gpu,
            )
            .unwrap();
        let cos = parity::cosine(&cpu, &gpu).expect("cosine");
        assert!(
            cos > 0.99999,
            "matvec_multi Q8_0 cosine {cos} too low\ncpu={cpu:?}\ngpu={gpu:?}"
        );
        // Bad shapes error (zero tokens with non-empty buffers, bad split).
        assert!(backend
            .matvec_multi("test-multi-bad", DType::Q8_0, &data, rows, &xs, 0, &mut gpu)
            .is_err());
        let mut short = vec![0.0f32; 2];
        assert!(backend
            .matvec_multi(
                "test-multi-bad",
                DType::Q8_0,
                &data,
                rows,
                &xs,
                n_tokens,
                &mut short
            )
            .is_err());
    }

    #[test]
    fn gemv2_matches_cpu() {
        let Some(backend) = try_backend() else { return };
        // (dtype, key, seed, rows, cols, n_tokens); odd rows + single-block
        // shapes exercise the ROWS_PER_WG-workgroup tail and block-loop
        // edges; rows=36 (exact multiple of 12) + n_tokens=1 cover the
        // no-tail and single-token paths.
        let cases: [(DType, &str, u64, usize, usize, usize); 8] = [
            (DType::Q6K, "test-gemv2-q6_k", 3301, 33, 1024, 3),
            (DType::Q6K, "test-gemv2-q6_k-edge", 3302, 3, 256, 2),
            (DType::Q5K, "test-gemv2-q5_k", 3303, 33, 1024, 3),
            (DType::Q5K, "test-gemv2-q5_k-edge", 3304, 5, 256, 2),
            (DType::Q4K, "test-gemv2-q4_k", 3305, 65, 1024, 3),
            (DType::Q4K, "test-gemv2-q4_k-edge", 3306, 3, 256, 2),
            (DType::Q4K, "test-gemv2-q4_k-mult12", 3307, 36, 1024, 1),
            (DType::Q6K, "test-gemv2-q6_k-mult12", 3308, 36, 256, 1),
        ];
        for (dtype, key, seed, rows, cols, n_tokens) in cases {
            let mut lcg = Lcg(seed);
            let data = match dtype {
                DType::Q6K => build_q6_k(&mut lcg, rows, cols),
                DType::Q5K => build_q5_k(&mut lcg, rows, cols),
                _ => build_q4_k(&mut lcg, rows, cols),
            };
            let mut lcg = Lcg(seed + 9000);
            let xs: Vec<f32> = (0..n_tokens * cols).map(|_| lcg.next_f32()).collect();
            let mut cpu = vec![0.0f32; n_tokens * rows];
            ops::matvec_multi(dtype, &data, rows, &xs, n_tokens, &mut cpu).unwrap();
            let mut gpu = vec![0.0f32; n_tokens * rows];
            backend
                .matvec_gemv2(key, dtype, &data, rows, &xs, n_tokens, &mut gpu)
                .unwrap();
            assert!(gpu.iter().all(|v| v.is_finite()), "gemv2 {key} non-finite");
            let cos = parity::cosine(&cpu, &gpu).expect("cosine");
            assert!(
                cos > 0.99999,
                "gemv2 {key} cosine {cos} too low\ncpu={cpu:?}\ngpu={gpu:?}"
            );
            // Cosine is scale-invariant: also bound the amplitude error so a
            // uniform multiplicative decode bug cannot pass unseen.
            let max_abs_cpu = cpu.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let max_abs_err = cpu
                .iter()
                .zip(&gpu)
                .fold(0.0f32, |m, (c, g)| m.max((c - g).abs()));
            let rel_err = max_abs_err / max_abs_cpu.max(1.0);
            assert!(
                rel_err < 0.01,
                "gemv2 {key} relative amplitude error {rel_err} too high (max_abs_err {max_abs_err}, max_abs_cpu {max_abs_cpu})\ncpu={cpu:?}\ngpu={gpu:?}"
            );
        }
        // Unsupported dtype for the spike path errors.
        let mut lcg = Lcg(3400);
        let data = build_q8_0(&mut lcg, 3, 256);
        let xs = vec![0.0f32; 256];
        let mut out = vec![0.0f32; 3];
        assert!(backend
            .matvec_gemv2("test-gemv2-bad", DType::Q8_0, &data, 3, &xs, 1, &mut out)
            .is_err());
        let mut lcg = Lcg(3401);
        let data = build_f32(&mut lcg, 3, 256);
        assert!(backend
            .matvec_gemv2("test-gemv2-bad-f32", DType::F32, &data, 3, &xs, 1, &mut out)
            .is_err());
        let mut lcg = Lcg(3402);
        let data = build_bf16(&mut lcg, 3, 256);
        assert!(backend
            .matvec_gemv2(
                "test-gemv2-bad-bf16",
                DType::BF16,
                &data,
                3,
                &xs,
                1,
                &mut out
            )
            .is_err());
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
        rope_partial_cpu(
            &mut expected,
            &cos,
            &sin,
            heads,
            head_dim,
            rot_dim,
            head_dim,
        )
        .unwrap();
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
            .rope(&mut got, &cos, &sin, heads, head_dim, rot_dim, head_dim)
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
            .rope(&mut got2, &cos2, &sin2, heads, head_dim, head_dim, head_dim)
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
            .rope(&mut xv, &[1.0; 31], &[0.0; 31], 1, 128, 63, 128)
            .is_err());
        assert!(backend
            .rope(&mut xv, &[1.0; 128], &[0.0; 128], 1, 128, 256, 128)
            .is_err());
        // head_stride smaller than head_dim errors.
        assert!(backend
            .rope(&mut xv, &[1.0; 32], &[0.0; 32], 1, 128, 64, 64)
            .is_err());
    }

    #[test]
    fn rope_stride_matches_cpu() {
        let Some(backend) = try_backend() else { return };
        let (heads, head_dim, rot_dim) = (4usize, 64usize, 32usize);
        let stride = 2 * head_dim;
        let half = rot_dim / 2;
        let mut lcg = Lcg(31337);
        let x0: Vec<f32> = (0..heads * stride).map(|_| lcg.next_f32()).collect();
        let (cos, sin): (Vec<f32>, Vec<f32>) = (0..half)
            .map(|i| {
                let angle = 3.0f32 * 1.0 / 10000f32.powf(2.0 * i as f32 / rot_dim as f32);
                (angle.cos(), angle.sin())
            })
            .unzip();
        let mut expected = x0.clone();
        rope_partial_cpu(&mut expected, &cos, &sin, heads, head_dim, rot_dim, stride).unwrap();
        let mut got = x0.clone();
        backend
            .rope(&mut got, &cos, &sin, heads, head_dim, rot_dim, stride)
            .unwrap();
        for (a, b) in expected.iter().zip(&got) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
    }

    #[test]
    fn attention_decode_matches_cpu_store() {
        let Some(backend) = try_backend() else { return };
        use crate::backend::CpuBackend;
        let (n_head, n_kv, head_dim, n_pos) = (8usize, 2usize, 16usize, 6usize);
        let kv_dim = n_kv * head_dim;
        let max_pos = 16usize;
        let mut lcg = Lcg(20240);
        let keys: Vec<Vec<f32>> = (0..n_pos)
            .map(|_| (0..kv_dim).map(|_| lcg.next_f32()).collect())
            .collect();
        let values: Vec<Vec<f32>> = (0..n_pos)
            .map(|_| (0..kv_dim).map(|_| lcg.next_f32()).collect())
            .collect();
        let gpu_kv = backend.reserve_kv(1, kv_dim, max_pos).unwrap();
        let cpu_kv = CpuBackend.reserve_kv(1, kv_dim, max_pos).unwrap();
        for t in 0..n_pos {
            gpu_kv.write(0, true, t, &keys[t]).unwrap();
            gpu_kv.write(0, false, t, &values[t]).unwrap();
            cpu_kv.write(0, true, t, &keys[t]).unwrap();
            cpu_kv.write(0, false, t, &values[t]).unwrap();
        }
        let pos = n_pos - 1;
        let scale = 1.0 / (head_dim as f32).sqrt();

        // Grouped heads (8/2) with gate (q_stride = 2*head_dim).
        let q_stride = 2 * head_dim;
        let q: Vec<f32> = (0..n_head * q_stride).map(|_| lcg.next_f32()).collect();
        let mut want = vec![0.0f32; n_head * head_dim];
        cpu_kv
            .attention_decode(
                &q,
                0,
                pos,
                n_head,
                n_kv,
                head_dim,
                q_stride,
                head_dim as u32,
                scale,
                &mut want,
            )
            .unwrap();
        let mut got = vec![0.0f32; n_head * head_dim];
        gpu_kv
            .attention_decode(
                &q,
                0,
                pos,
                n_head,
                n_kv,
                head_dim,
                q_stride,
                head_dim as u32,
                scale,
                &mut got,
            )
            .unwrap();
        let cos = parity::cosine(&want, &got).expect("cosine");
        eprintln!("attention gated cosine {cos}");
        assert!(
            cos > 0.99999,
            "gated attention cosine {cos} too low\ncpu={want:?}\ngpu={got:?}"
        );

        // No gate, plain stride.
        let q2: Vec<f32> = (0..n_head * head_dim).map(|_| lcg.next_f32()).collect();
        let mut want2 = vec![0.0f32; n_head * head_dim];
        cpu_kv
            .attention_decode(
                &q2,
                0,
                pos,
                n_head,
                n_kv,
                head_dim,
                head_dim,
                u32::MAX,
                scale,
                &mut want2,
            )
            .unwrap();
        let mut got2 = vec![0.0f32; n_head * head_dim];
        gpu_kv
            .attention_decode(
                &q2,
                0,
                pos,
                n_head,
                n_kv,
                head_dim,
                head_dim,
                u32::MAX,
                scale,
                &mut got2,
            )
            .unwrap();
        let cos2 = parity::cosine(&want2, &got2).expect("cosine");
        assert!(
            cos2 > 0.99999,
            "plain attention cosine {cos2} too low\ncpu={want2:?}\ngpu={got2:?}"
        );

        // Earlier position (scores scratch reuse), truncate rewinds bound.
        let mut early = vec![0.0f32; n_head * head_dim];
        gpu_kv
            .attention_decode(
                &q2,
                0,
                2,
                n_head,
                n_kv,
                head_dim,
                head_dim,
                u32::MAX,
                scale,
                &mut early,
            )
            .unwrap();
        // Saved early result must match the CPU reference at pos 2, and
        // must be reproduced exactly after a later larger-pos call reuses
        // (and potentially grows) the scores scratch.
        let early_first = early.clone();
        let mut want_early = vec![0.0f32; n_head * head_dim];
        cpu_kv
            .attention_decode(
                &q2,
                0,
                2,
                n_head,
                n_kv,
                head_dim,
                head_dim,
                u32::MAX,
                scale,
                &mut want_early,
            )
            .unwrap();
        let cos_early = parity::cosine(&want_early, &early_first).expect("cosine");
        assert!(
            cos_early > 0.99999,
            "early-pos attention cosine {cos_early} too low\ncpu={want_early:?}\ngpu={early_first:?}"
        );
        let mut got2b = vec![0.0f32; n_head * head_dim];
        gpu_kv
            .attention_decode(
                &q2,
                0,
                pos,
                n_head,
                n_kv,
                head_dim,
                head_dim,
                u32::MAX,
                scale,
                &mut got2b,
            )
            .unwrap();
        let mut early_again = vec![0.0f32; n_head * head_dim];
        gpu_kv
            .attention_decode(
                &q2,
                0,
                2,
                n_head,
                n_kv,
                head_dim,
                head_dim,
                u32::MAX,
                scale,
                &mut early_again,
            )
            .unwrap();
        assert_eq!(
            early_first, early_again,
            "early-pos result changed after larger-pos scratch reuse"
        );
        gpu_kv.truncate(0).unwrap();
        assert!(gpu_kv
            .attention_decode(
                &q2,
                0,
                0,
                n_head,
                n_kv,
                head_dim,
                head_dim,
                u32::MAX,
                scale,
                &mut early,
            )
            .is_err());
        // pos >= max_pos errors even after rewriting.
        gpu_kv.write(0, true, 0, &keys[0]).unwrap();
        assert!(gpu_kv
            .attention_decode(
                &q2,
                0,
                max_pos,
                n_head,
                n_kv,
                head_dim,
                head_dim,
                u32::MAX,
                scale,
                &mut early,
            )
            .is_err());
    }

    #[test]
    fn gdn_step_matches_cpu_store_three_steps() {
        let Some(backend) = try_backend() else { return };
        use crate::backend::CpuBackend;
        let (n_heads, s) = (2usize, 128usize);
        let gpu = backend.reserve_gdn(n_heads, s).unwrap();
        let cpu = CpuBackend.reserve_gdn(n_heads, s).unwrap();
        assert_eq!(gpu.n_heads(), n_heads);
        assert_eq!(gpu.state_dim(), s);
        let mut lcg = Lcg(7777);
        let scale = 1.0 / (s as f32).sqrt();
        for step in 0..3 {
            for head in 0..n_heads {
                let k: Vec<f32> = (0..s).map(|_| lcg.next_f32() * 0.5).collect();
                let v: Vec<f32> = (0..s).map(|_| lcg.next_f32()).collect();
                let q: Vec<f32> = (0..s).map(|_| lcg.next_f32() * 0.5).collect();
                let gate = -0.05 - 0.02 * step as f32;
                let beta = 0.3 + 0.1 * head as f32;
                let mut want = vec![0.0f32; s];
                cpu.step(head, &k, &v, &q, gate, beta, scale, &mut want)
                    .unwrap();
                let mut got = vec![0.0f32; s];
                gpu.step(head, &k, &v, &q, gate, beta, scale, &mut got)
                    .unwrap();
                let cos = parity::cosine(&want, &got).expect("cosine");
                eprintln!("gdn step {step} head {head} out cosine {cos}");
                assert!(
                    cos > 0.9999,
                    "gdn step {step} head {head} out cosine {cos} too low"
                );
            }
        }
        for head in 0..n_heads {
            let want = cpu.read_state(head).unwrap();
            let got = gpu.read_state(head).unwrap();
            let cos = parity::cosine(&want, &got).expect("state cosine");
            eprintln!("gdn state head {head} cosine {cos}");
            assert!(cos > 0.9999, "gdn state head {head} cosine {cos} too low");
        }
        gpu.reset().unwrap();
        let state = gpu.read_state(0).unwrap();
        assert!(state.iter().all(|v| *v == 0.0), "reset state not zero");
        // Oversized / degenerate reserves error.
        assert!(backend.reserve_gdn(1, 257).is_err());
        assert!(backend.reserve_gdn(0, 128).is_err());
        assert!(backend.reserve_gdn(1, 0).is_err());
        assert!(gpu
            .step(
                n_heads,
                &[0.0; 128],
                &[0.0; 128],
                &[0.0; 128],
                0.0,
                0.5,
                scale,
                &mut vec![0.0; 128]
            )
            .is_err());
    }

    #[test]
    fn gdn_reset_zeroes_despite_pending_error() {
        let Some(backend) = try_backend() else { return };
        // Concrete store (same-module access reaches the uncaptured list).
        let s = 8usize;
        let zeros = vec![0u8; s * s * 4];
        let buffers: Vec<wgpu::Buffer> = (0..2)
            .map(|h| {
                let buffer = create_storage_buffer(
                    &backend.device,
                    &format!("test-gdn-reset-h{h}"),
                    (s * s * 4) as u64,
                    wgpu::BufferUsages::COPY_SRC,
                )
                .unwrap();
                backend.queue.write_buffer(&buffer, 0, &zeros);
                buffer
            })
            .collect();
        let store = WgpuGdnStore {
            buffers,
            device: backend.device.clone(),
            queue: backend.queue.clone(),
            n_heads: 2,
            state_dim: s,
            pipeline: backend.pipelines.gdn_step.clone(),
            uncaptured: Arc::clone(&backend.uncaptured),
            total_u64: 0,
            kv_counter: Arc::clone(&backend.kv_reserved_bytes),
        };
        // Dirty both heads' state.
        let kvq = [0.5f32; 8];
        let mut out = [0.0f32; 8];
        for head in 0..2 {
            store
                .step(head, &kvq, &kvq, &kvq, -0.1, 0.5, 0.35, &mut out)
                .unwrap();
            let state = store.read_state(head).unwrap();
            assert!(
                state.iter().any(|v| *v != 0.0),
                "head {head} state should be dirty before reset"
            );
        }
        // Simulate a pending uncaptured GPU error, then reset: zeroing must
        // happen unconditionally, and reset must surface the drained error.
        store
            .uncaptured
            .lock()
            .unwrap()
            .push("fake pending error".to_string());
        let result = store.reset();
        assert!(result.is_err(), "reset must surface the pending error");
        assert!(
            result.unwrap_err().contains("fake pending error"),
            "reset error should name the drained error"
        );
        for head in 0..2 {
            let state = store.read_state(head).unwrap();
            assert!(
                state.iter().all(|v| *v == 0.0),
                "head {head} state must be zeroed despite the pending error"
            );
        }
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

    #[test]
    fn device_gemv2_matches_sync_gemv2() {
        let Some(backend) = try_backend() else { return };
        // Device chain (device Q8_K quantize + gemv2) vs sync
        // matvec_gemv2 (host quantize) on odd-tail shapes per dtype.
        let cases: [(DType, &str, u64, usize, usize); 3] = [
            (DType::Q4K, "test-dev-gemv2-q4_k", 7701, 65, 1024),
            (DType::Q5K, "test-dev-gemv2-q5_k", 7702, 33, 1024),
            (DType::Q6K, "test-dev-gemv2-q6_k", 7703, 33, 256),
        ];
        for (dtype, key, seed, rows, cols) in cases {
            let mut lcg = Lcg(seed);
            let data = match dtype {
                DType::Q6K => build_q6_k(&mut lcg, rows, cols),
                DType::Q5K => build_q5_k(&mut lcg, rows, cols),
                _ => build_q4_k(&mut lcg, rows, cols),
            };
            let mut lcg = Lcg(seed + 900);
            let x: Vec<f32> = (0..cols).map(|_| lcg.next_f32()).collect();
            let mut want = vec![0.0f32; rows];
            backend
                .matvec_gemv2(key, dtype, &data, rows, &x, 1, &mut want)
                .unwrap();
            let weight = backend
                .upload_cached(key, dtype, rows, cols, &data)
                .unwrap();
            let in_buf = backend.spike_alloc_f32(cols).unwrap();
            backend.spike_write_f32(&in_buf, &x).unwrap();
            let out_buf = backend.spike_alloc_f32(rows).unwrap();
            let mut chain = backend.spike_chain();
            chain
                .record_gemv2(&backend, key, &weight, &in_buf, &out_buf)
                .unwrap();
            backend.spike_submit_wait(chain).unwrap();
            let got = backend.spike_read_f32(&out_buf).unwrap();
            assert!(
                got.iter().all(|v| v.is_finite()),
                "device gemv2 {key} non-finite"
            );
            let cos = parity::cosine(&want, &got).expect("cosine");
            assert!(cos > 0.9999, "device gemv2 {key} cosine {cos} too low");
            // Amplitude check (cosine is scale-invariant), mirroring the
            // hardened gemv2_matches_cpu pattern.
            let max_abs_want = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let max_abs_err = want
                .iter()
                .zip(&got)
                .fold(0.0f32, |m, (w, g)| m.max((w - g).abs()));
            let rel_err = max_abs_err / max_abs_want.max(1.0);
            assert!(
                rel_err < 0.01,
                "device gemv2 {key} relative amplitude error {rel_err} too high"
            );
        }
    }

    #[test]
    fn gemv1_rows_per_wg_matches_shaders() {
        // Pure text linkage (no GPU): each gemv1 WGSL's ROWS_PER_WG /
        // WG_SIZE / GROUPS consts must equal the Rust consts the
        // dispatch math uses, or record_gemv1 would dispatch the
        // wrong workgroup count for the shader actually compiled.
        let shaders: [(&str, &str); 3] = [
            ("gemv1_q4_k", include_str!("shaders/gemv1_q4_k.wgsl")),
            ("gemv1_q5_k", include_str!("shaders/gemv1_q5_k.wgsl")),
            ("gemv1_q6_k", include_str!("shaders/gemv1_q6_k.wgsl")),
        ];
        let find_const = |text: &str, name: &str| -> Option<u32> {
            let pat = format!("const {name}: u32 = ");
            let start = text.find(&pat)? + pat.len();
            let digits: String = text[start..]
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            digits.parse().ok()
        };
        for (label, text) in shaders {
            assert_eq!(
                find_const(text, "ROWS_PER_WG"),
                Some(GEMV1_ROWS_PER_WG),
                "{label} ROWS_PER_WG != GEMV1_ROWS_PER_WG ({GEMV1_ROWS_PER_WG})"
            );
            assert_eq!(
                find_const(text, "WG_SIZE"),
                Some(GEMV1_WG_SIZE),
                "{label} WG_SIZE != GEMV1_WG_SIZE ({GEMV1_WG_SIZE})"
            );
            assert_eq!(
                find_const(text, "GROUPS"),
                Some(GEMV1_GROUPS),
                "{label} GROUPS != GEMV1_GROUPS ({GEMV1_GROUPS})"
            );
            // Pin the exact `@workgroup_size(N)` attribute form too:
            // the WGSL const alone does not fix the dispatched size.
            let attr = format!("@workgroup_size({GEMV1_WG_SIZE})");
            assert!(
                text.contains(&attr),
                "{label} missing exact `{attr}` (GEMV1_WG_SIZE={GEMV1_WG_SIZE})"
            );
        }
    }

    #[test]
    fn gemv1_matches_cpu() {
        let Some(backend) = try_backend() else { return };
        // Sync gemv1 vs CPU matvec_multi: single-token (n_tokens=1) and
        // multi-token, odd-row tails (GEMV1_ROWS_PER_WG=8 tail) and
        // single-superblock edges, per dtype. Amplitude bounded like
        // gemv2_matches_cpu (cosine alone is scale-invariant).
        let cases: [(DType, &str, u64, usize, usize, usize); 7] = [
            (DType::Q4K, "test-gemv1-q4_k", 4401, 65, 1024, 1),
            (DType::Q4K, "test-gemv1-q4_k-edge", 4402, 3, 256, 2),
            (DType::Q5K, "test-gemv1-q5_k", 4403, 33, 1024, 1),
            (DType::Q5K, "test-gemv1-q5_k-edge", 4404, 5, 256, 3),
            (DType::Q6K, "test-gemv1-q6_k", 4405, 33, 1024, 2),
            (DType::Q6K, "test-gemv1-q6_k-edge", 4406, 1, 256, 1),
            // cols=2048: blocks_per_row=8 > GROUPS=4, exercises the
            // `blk += GROUPS` stride loop past one block-group pass.
            (DType::Q4K, "test-gemv1-q4_k-wide", 4407, 17, 2048, 1),
        ];
        for (dtype, key, seed, rows, cols, n_tokens) in cases {
            let mut lcg = Lcg(seed);
            let data = match dtype {
                DType::Q6K => build_q6_k(&mut lcg, rows, cols),
                DType::Q5K => build_q5_k(&mut lcg, rows, cols),
                _ => build_q4_k(&mut lcg, rows, cols),
            };
            let mut lcg = Lcg(seed + 9000);
            let xs: Vec<f32> = (0..n_tokens * cols).map(|_| lcg.next_f32()).collect();
            let mut cpu = vec![0.0f32; n_tokens * rows];
            ops::matvec_multi(dtype, &data, rows, &xs, n_tokens, &mut cpu).unwrap();
            let mut gpu = vec![0.0f32; n_tokens * rows];
            backend
                .matvec_gemv1(key, dtype, &data, rows, &xs, n_tokens, &mut gpu)
                .unwrap();
            assert!(gpu.iter().all(|v| v.is_finite()), "gemv1 {key} non-finite");
            let cos = parity::cosine(&cpu, &gpu).expect("cosine");
            assert!(
                cos > 0.99999,
                "gemv1 {key} cosine {cos} too low\ncpu={cpu:?}\ngpu={gpu:?}"
            );
            let max_abs_cpu = cpu.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let max_abs_err = cpu
                .iter()
                .zip(&gpu)
                .fold(0.0f32, |m, (c, g)| m.max((c - g).abs()));
            let rel_err = max_abs_err / max_abs_cpu.max(1.0);
            assert!(
                rel_err < 0.01,
                "gemv1 {key} relative amplitude error {rel_err} too high (max_abs_err {max_abs_err}, max_abs_cpu {max_abs_cpu})\ncpu={cpu:?}\ngpu={gpu:?}"
            );
        }
        // Device chain (record_gemv1) vs sync gemv1, one case per dtype.
        let chain_cases: [(DType, &str, u64, usize, usize); 3] = [
            (DType::Q4K, "test-dev-gemv1-q4_k", 4411, 65, 1024),
            (DType::Q5K, "test-dev-gemv1-q5_k", 4412, 33, 1024),
            (DType::Q6K, "test-dev-gemv1-q6_k", 4413, 33, 256),
        ];
        for (dtype, key, seed, rows, cols) in chain_cases {
            let mut lcg = Lcg(seed);
            let data = match dtype {
                DType::Q6K => build_q6_k(&mut lcg, rows, cols),
                DType::Q5K => build_q5_k(&mut lcg, rows, cols),
                _ => build_q4_k(&mut lcg, rows, cols),
            };
            let mut lcg = Lcg(seed + 900);
            let x: Vec<f32> = (0..cols).map(|_| lcg.next_f32()).collect();
            let mut want = vec![0.0f32; rows];
            backend
                .matvec_gemv1(key, dtype, &data, rows, &x, 1, &mut want)
                .unwrap();
            let weight = backend
                .upload_cached(key, dtype, rows, cols, &data)
                .unwrap();
            let in_buf = backend.spike_alloc_f32(cols).unwrap();
            backend.spike_write_f32(&in_buf, &x).unwrap();
            let out_buf = backend.spike_alloc_f32(rows).unwrap();
            let mut chain = backend.spike_chain();
            chain
                .record_gemv1(&backend, key, &weight, &in_buf, &out_buf)
                .unwrap();
            backend.spike_submit_wait(chain).unwrap();
            let got = backend.spike_read_f32(&out_buf).unwrap();
            assert!(
                got.iter().all(|v| v.is_finite()),
                "device gemv1 {key} non-finite"
            );
            let cos = parity::cosine(&want, &got).expect("cosine");
            assert!(cos > 0.9999, "device gemv1 {key} cosine {cos} too low");
            let max_abs_want = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let max_abs_err = want
                .iter()
                .zip(&got)
                .fold(0.0f32, |m, (w, g)| m.max((w - g).abs()));
            let rel_err = max_abs_err / max_abs_want.max(1.0);
            assert!(
                rel_err < 0.01,
                "device gemv1 {key} relative amplitude error {rel_err} too high"
            );
        }
        // Unsupported dtype for the spike path errors cleanly.
        let mut lcg = Lcg(4500);
        let data = build_q8_0(&mut lcg, 3, 256);
        let xs = vec![0.0f32; 256];
        let mut out = vec![0.0f32; 3];
        assert!(backend
            .matvec_gemv1("test-gemv1-bad", DType::Q8_0, &data, 3, &xs, 1, &mut out)
            .is_err());
    }

    #[test]
    fn batched_gdn_matches_per_head() {
        let Some(backend) = try_backend() else { return };
        // groups=2 < heads=4 exercises the kv = head % groups mapping.
        let (n_heads, groups, s) = (4usize, 2usize, 8usize);
        let scale = 1.0 / (s as f32).sqrt();
        let batched = backend
            .spike_reserve_gdn_batched(n_heads, groups, s)
            .unwrap();
        let reference = backend.reserve_gdn(n_heads, s).unwrap();
        let mut lcg = Lcg(8801);
        for step in 0..3 {
            let k: Vec<f32> = (0..groups * s).map(|_| lcg.next_f32() * 0.1).collect();
            let v: Vec<f32> = (0..n_heads * s).map(|_| lcg.next_f32() * 0.1).collect();
            let q: Vec<f32> = (0..groups * s).map(|_| lcg.next_f32() * 0.1).collect();
            let gates: Vec<f32> = (0..n_heads)
                .map(|_| -lcg.next_f32().abs() * 0.3 - 0.01 * step as f32)
                .collect();
            let betas: Vec<f32> = (0..n_heads).map(|_| lcg.next_f32().abs()).collect();
            let mut got = vec![0.0f32; n_heads * s];
            batched
                .step_batched_sync(&k, &v, &q, &gates, &betas, scale, &mut got)
                .unwrap();
            let mut want = vec![0.0f32; n_heads * s];
            for h in 0..n_heads {
                let kv = h % groups;
                let mut one = vec![0.0f32; s];
                reference
                    .step(
                        h,
                        &k[kv * s..(kv + 1) * s],
                        &v[h * s..(h + 1) * s],
                        &q[kv * s..(kv + 1) * s],
                        gates[h],
                        betas[h],
                        scale,
                        &mut one,
                    )
                    .unwrap();
                want[h * s..(h + 1) * s].copy_from_slice(&one);
            }
            assert!(got.iter().all(|v| v.is_finite()), "batched gdn non-finite");
            let cos = parity::cosine(&want, &got).expect("cosine");
            assert!(cos > 0.9999, "step {step} batched gdn cosine {cos} too low");
            let num: f32 = want.iter().zip(&got).map(|(w, g)| (w - g) * (w - g)).sum();
            let den: f32 = want.iter().map(|w| w * w).sum();
            let rel_rms = (num / den.max(1e-30)).sqrt();
            assert!(
                rel_rms < 1e-4,
                "step {step} batched gdn rel-RMS {rel_rms} too high (cosine {cos})"
            );
        }
        // Chain-recorded step equals the sync batched step from reset.
        batched.reset().unwrap();
        let k = vec![0.05f32; groups * s];
        let v = vec![0.07f32; n_heads * s];
        let q = vec![0.06f32; groups * s];
        let gates = vec![-0.11f32; n_heads];
        let betas = vec![0.4f32; n_heads];
        let mut want = vec![0.0f32; n_heads * s];
        batched
            .step_batched_sync(&k, &v, &q, &gates, &betas, scale, &mut want)
            .unwrap();
        batched.reset().unwrap();
        let k_buf = backend.spike_alloc_f32(groups * s).unwrap();
        backend.spike_write_f32(&k_buf, &k).unwrap();
        let v_buf = backend.spike_alloc_f32(n_heads * s).unwrap();
        backend.spike_write_f32(&v_buf, &v).unwrap();
        let q_buf = backend.spike_alloc_f32(groups * s).unwrap();
        backend.spike_write_f32(&q_buf, &q).unwrap();
        let gates_buf = backend.spike_alloc_f32(n_heads).unwrap();
        backend.spike_write_f32(&gates_buf, &gates).unwrap();
        let betas_buf = backend.spike_alloc_f32(n_heads).unwrap();
        backend.spike_write_f32(&betas_buf, &betas).unwrap();
        let out_buf = backend.spike_alloc_f32(n_heads * s).unwrap();
        let mut chain = backend.spike_chain();
        batched
            .record_step(
                &mut chain, &k_buf, &v_buf, &q_buf, &gates_buf, &betas_buf, &out_buf, scale,
            )
            .unwrap();
        backend.spike_submit_wait(chain).unwrap();
        let got = backend.spike_read_f32(&out_buf).unwrap();
        let cos = parity::cosine(&want, &got).expect("cosine");
        assert!(cos > 0.9999, "chain batched gdn cosine {cos} too low");
    }
}
