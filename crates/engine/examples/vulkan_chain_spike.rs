//! Native-Vulkan GEMV-chain spike, FINAL Stage-0 shared-tile design
//! (ADR 0015/0020 discipline; Stages 1a/1b/1c naive tilings superseded).
//! Byte-weighted Q4_K/Q5_K/Q6_K chain incl. device Q8_K quantize,
//! one command buffer, shared-memory tiled loads (ash direct).
//! Kill line: median chain > 7.5 ms/token => KILL (no tuning chase).
//! Stage-1 only: no attention/grouped-linear_delta/norm ops here.

use std::collections::HashMap;
use std::ffi::CString;
use std::process::ExitCode;
use std::time::Instant;

use ash::vk;
use inf_engine::gguf::{DType, Gguf};
use inf_engine::quant;

const EXPECTED_GEMV_BYTES: u64 = 518_934_528;
const KILL_MS: f64 = 7.5;

fn spv_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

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

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (x, y) in a.iter().zip(b) {
        dot += f64::from(*x) * f64::from(*y);
        na += f64::from(*x) * f64::from(*x);
        nb += f64::from(*y) * f64::from(*y);
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn v<T>(r: Result<T, vk::Result>, what: &str) -> Result<T, String> {
    r.map_err(|e| format!("{what}: {e:?}"))
}

struct Holding {
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
}

struct Ctx {
    _entry: ash::Entry,
    _instance: ash::Instance,
    device: ash::Device,
    queue: vk::Queue,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    cmd_pool: vk::CommandPool,
    desc_pool: vk::DescriptorPool,
    quant_layout: vk::DescriptorSetLayout,
    gemv_layout: vk::DescriptorSetLayout,
    quant_pipe_layout: vk::PipelineLayout,
    gemv_pipe_layout: vk::PipelineLayout,
    pipe_quant: vk::Pipeline,
    pipe_q4k: vk::Pipeline,
    pipe_q5k: vk::Pipeline,
    pipe_q6k: vk::Pipeline,
    fence: vk::Fence,
}

fn find_mem(ctx: &Ctx, type_bits: u32, flags: vk::MemoryPropertyFlags) -> Result<u32, String> {
    for i in 0..ctx.mem_props.memory_type_count {
        let t = ctx.mem_props.memory_types[i as usize];
        if type_bits & (1 << i) != 0 && t.property_flags.contains(flags) {
            return Ok(i);
        }
    }
    Err("no suitable memory type".to_string())
}

impl Ctx {
    fn alloc_buf(&self, size: u64, local: bool) -> Result<Holding, String> {
        let size = size.max(4);
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::TRANSFER_SRC,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buf = v(
            unsafe { self.device.create_buffer(&info, None) },
            "create_buffer",
        )?;
        let req = unsafe { self.device.get_buffer_memory_requirements(buf) };
        let flags = if local {
            vk::MemoryPropertyFlags::DEVICE_LOCAL
        } else {
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
        };
        let mt = find_mem(self, req.memory_type_bits, flags)?;
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mt);
        let mem = v(
            unsafe { self.device.allocate_memory(&alloc, None) },
            "alloc",
        )?;
        v(
            unsafe { self.device.bind_buffer_memory(buf, mem, 0) },
            "bind_buffer_memory",
        )?;
        Ok(Holding { buf, mem })
    }

    fn alloc_cmd(&self) -> Result<vk::CommandBuffer, String> {
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let bufs = v(
            unsafe { self.device.allocate_command_buffers(&info) },
            "alloc_command_buffers",
        )?;
        Ok(bufs[0])
    }

    fn submit_wait(&self, cb: vk::CommandBuffer) -> Result<(), String> {
        let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cb));
        v(
            unsafe { self.device.queue_submit(self.queue, &[submit], self.fence) },
            "queue_submit",
        )?;
        v(
            unsafe { self.device.wait_for_fences(&[self.fence], true, u64::MAX) },
            "wait_fences",
        )?;
        v(
            unsafe { self.device.reset_fences(&[self.fence]) },
            "reset_fences",
        )?;
        Ok(())
    }

    fn upload(&self, data: &[u8]) -> Result<Holding, String> {
        let dev = self.alloc_buf(data.len() as u64, true)?;
        let staging = self.alloc_buf(data.len() as u64, false)?;
        // SAFETY: staging is host-visible/coherent and sized to data.
        unsafe {
            let ptr = self
                .device
                .map_memory(
                    staging.mem,
                    0,
                    data.len() as u64,
                    vk::MemoryMapFlags::empty(),
                )
                .map_err(|e| format!("map_memory: {e:?}"))?;
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast::<u8>(), data.len());
            self.device.unmap_memory(staging.mem);
        }
        let cb = self.alloc_cmd()?;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        v(
            unsafe { self.device.begin_command_buffer(cb, &begin) },
            "begin",
        )?;
        let region = vk::BufferCopy::default()
            .src_offset(0)
            .dst_offset(0)
            .size(data.len() as u64);
        // SAFETY: buffers alive, sizes match, one queue.
        unsafe {
            self.device
                .cmd_copy_buffer(cb, staging.buf, dev.buf, &[region]);
        }
        v(unsafe { self.device.end_command_buffer(cb) }, "end")?;
        self.submit_wait(cb)?;
        unsafe { self.device.free_command_buffers(self.cmd_pool, &[cb]) };
        self.destroy_holding(staging);
        Ok(dev)
    }

    fn destroy_holding(&self, h: Holding) {
        unsafe { self.device.destroy_buffer(h.buf, None) };
        unsafe { self.device.free_memory(h.mem, None) };
    }

    fn read_f32(&self, h: &Holding, n: usize) -> Result<Vec<f32>, String> {
        let bytes = (n * 4) as u64;
        let staging = self.alloc_buf(bytes, false)?;
        let cb = self.alloc_cmd()?;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        v(
            unsafe { self.device.begin_command_buffer(cb, &begin) },
            "begin",
        )?;
        let region = vk::BufferCopy::default()
            .src_offset(0)
            .dst_offset(0)
            .size(bytes);
        // SAFETY: sizes match element count.
        unsafe {
            self.device
                .cmd_copy_buffer(cb, h.buf, staging.buf, &[region]);
        }
        v(unsafe { self.device.end_command_buffer(cb) }, "end")?;
        self.submit_wait(cb)?;
        unsafe { self.device.free_command_buffers(self.cmd_pool, &[cb]) };
        let mut out = vec![0.0f32; n];
        // SAFETY: staging host-visible, copy complete after fence wait.
        unsafe {
            let ptr = self
                .device
                .map_memory(staging.mem, 0, bytes, vk::MemoryMapFlags::empty())
                .map_err(|e| format!("map_memory: {e:?}"))?;
            std::ptr::copy_nonoverlapping(ptr.cast::<f32>(), out.as_mut_ptr(), n);
            self.device.unmap_memory(staging.mem);
        }
        self.destroy_holding(staging);
        Ok(out)
    }

    fn make_set(
        &self,
        layout: vk::DescriptorSetLayout,
        buffers: &[vk::Buffer],
    ) -> Result<vk::DescriptorSet, String> {
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.desc_pool)
            .set_layouts(std::slice::from_ref(&layout));
        let sets = v(
            unsafe { self.device.allocate_descriptor_sets(&info) },
            "alloc_descriptor_sets",
        )?;
        let set = sets[0];
        let infos: Vec<vk::DescriptorBufferInfo> = buffers
            .iter()
            .map(|&b| {
                vk::DescriptorBufferInfo::default()
                    .buffer(b)
                    .offset(0)
                    .range(vk::WHOLE_SIZE)
            })
            .collect();
        let writes: Vec<vk::WriteDescriptorSet> = infos
            .iter()
            .enumerate()
            .map(|(i, inf)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(inf))
            })
            .collect();
        // SAFETY: infos/writes outlive the call.
        unsafe {
            self.device.update_descriptor_sets(&writes, &[]);
        }
        Ok(set)
    }
}

struct ChainItem {
    quant_set: vk::DescriptorSet,
    gemv_set: vk::DescriptorSet,
    rows: u32,
    cols: u32,
    n_sb: u32,
    grid_x: u32,
    grid_y: u32,
}

fn push_bytes(vals: &[u32; 8]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn barrier(ctx: &Ctx, cb: vk::CommandBuffer) {
    let mb = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
        .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
    // SAFETY: execution+memory dependency between dispatches.
    unsafe {
        ctx.device.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            std::slice::from_ref(&mb),
            &[],
            &[],
        );
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(m) => {
            eprintln!("vulkan_chain_spike: {m}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let mut model: Option<String> = None;
    let mut reps: usize = 11;
    let mut warmup: usize = 3;
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--reps" => {
                reps = it.next().and_then(|v| v.parse().ok()).unwrap_or(reps);
            }
            "--warmup" => {
                warmup = it.next().and_then(|v| v.parse().ok()).unwrap_or(warmup);
            }
            other if !other.starts_with("--") && model.is_none() => model = Some(other.to_string()),
            other => return Err(format!("unknown argument {other}")),
        }
    }
    let default_path = {
        let rel = std::path::Path::new("models/Qwen3.5-0.8B-Q4_K_M.gguf");
        if rel.exists() {
            rel.to_path_buf()
        } else {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../models/Qwen3.5-0.8B-Q4_K_M.gguf")
        }
    };
    let path = model.map_or_else(|| default_path.clone(), std::path::PathBuf::from);
    println!("model: {}", path.display());
    println!("reps: {reps} warmup: {warmup}");

    // Vulkan setup.
    let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("Entry::load: {e:?}"))?;
    let app_name = CString::new("vulkan_chain_spike").expect("static");
    let app_info = vk::ApplicationInfo::default()
        .application_name(&app_name)
        .api_version(vk::make_api_version(0, 1, 1, 0));
    let inst_info = vk::InstanceCreateInfo::default().application_info(&app_info);
    let instance = v(
        unsafe { entry.create_instance(&inst_info, None) },
        "create_instance",
    )?;

    let devices = v(
        unsafe { instance.enumerate_physical_devices() },
        "enumerate_physical_devices",
    )?;
    let mut chosen: Option<(vk::PhysicalDevice, String, bool)> = None;
    for pd in &devices {
        let props = unsafe { instance.get_physical_device_properties(*pd) };
        let name = props
            .device_name_as_c_str()
            .map(|c| c.to_string_lossy().into_owned())
            .unwrap_or_default();
        let mut sg = vk::PhysicalDeviceSubgroupProperties::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sg);
        unsafe {
            instance.get_physical_device_properties2(*pd, &mut props2);
        }
        let arith = sg
            .supported_operations
            .contains(vk::SubgroupFeatureFlags::ARITHMETIC);
        println!(
            "device candidate: {name} subgroup_size={} arithmetic={arith}",
            sg.subgroup_size
        );
        let is_nvidia = name.contains("NVIDIA");
        let is_amd = name.contains("AMD") || name.to_lowercase().contains("radeon");
        let score = (is_nvidia && !is_amd) as u8;
        if chosen.as_ref().is_none_or(|(_, _, s)| score > u8::from(*s)) {
            chosen = Some((*pd, name.clone(), score != 0));
        }
        if is_nvidia && name.contains("3050") {
            chosen = Some((
                *pd,
                props
                    .device_name_as_c_str()
                    .map(|c| c.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                true,
            ));
        }
    }
    let Some((pd, dev_name, _)) = chosen else {
        return Err("no physical device".to_string());
    };
    println!("device: {dev_name}");
    // Stage-1c: subgroupAdd is required again (endpoint reduction).
    {
        let mut sg = vk::PhysicalDeviceSubgroupProperties::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sg);
        unsafe {
            instance.get_physical_device_properties2(pd, &mut props2);
        }
        let arith = sg
            .supported_operations
            .contains(vk::SubgroupFeatureFlags::ARITHMETIC);
        if !arith || sg.subgroup_size != 32 {
            println!(
                "subgroup unavailable: size={} arithmetic={arith}",
                sg.subgroup_size
            );
            std::process::exit(2);
        }
        println!(
            "subgroup: size={} arithmetic={arith} -> subgroupAdd path",
            sg.subgroup_size
        );
    }
    let mem_props = unsafe { instance.get_physical_device_memory_properties(pd) };
    let queue_families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
    let qfi = queue_families
        .iter()
        .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
        .ok_or_else(|| "no compute queue family".to_string())? as u32;
    let ext_names_raw: Vec<String> = v(
        unsafe { instance.enumerate_device_extension_properties(pd) },
        "enumerate_device_extension_properties",
    )?
    .iter()
    .filter_map(|e| {
        e.extension_name_as_c_str()
            .ok()
            .map(|c| c.to_string_lossy().into_owned())
    })
    .collect();
    let mut enabled_exts: Vec<CString> = Vec::new();
    if ext_names_raw
        .iter()
        .any(|n| n == "VK_KHR_shader_subgroup_arithmetic")
    {
        enabled_exts.push(CString::new("VK_KHR_shader_subgroup_arithmetic").expect("static"));
    }
    let ext_ptrs: Vec<*const std::os::raw::c_char> =
        enabled_exts.iter().map(|c| c.as_ptr()).collect();
    let queue_prio = [1.0f32];
    let queue_info = vk::DeviceQueueCreateInfo::default()
        .queue_family_index(qfi)
        .queue_priorities(&queue_prio);
    let queue_infos = [queue_info];
    let dev_info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queue_infos)
        .enabled_extension_names(&ext_ptrs);
    let device = v(
        unsafe { instance.create_device(pd, &dev_info, None) },
        "create_device",
    )?;
    let queue = unsafe { device.get_device_queue(qfi, 0) };

    let cmd_pool = v(
        unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(qfi)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        },
        "create_command_pool",
    )?;
    let fence = v(
        unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) },
        "create_fence",
    )?;
    let desc_pool = v(
        unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1024)
                    .pool_sizes(&[vk::DescriptorPoolSize::default()
                        .ty(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(4096)]),
                None,
            )
        },
        "create_descriptor_pool",
    )?;

    let mk_layout = |bindings: &[u32]| -> Result<vk::DescriptorSetLayout, String> {
        let binds: Vec<vk::DescriptorSetLayoutBinding> = bindings
            .iter()
            .map(|&b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        v(
            unsafe {
                device.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds),
                    None,
                )
            },
            "create_descriptor_set_layout",
        )
    };
    let quant_layout = mk_layout(&[0, 1])?;
    let gemv_layout = mk_layout(&[0, 1, 2])?;
    let push_range = vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(32);
    let quant_pipe_layout = v(
        unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&quant_layout))
                    .push_constant_ranges(std::slice::from_ref(&push_range)),
                None,
            )
        },
        "create_pipeline_layout(quant)",
    )?;
    let gemv_pipe_layout = v(
        unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&gemv_layout))
                    .push_constant_ranges(std::slice::from_ref(&push_range)),
                None,
            )
        },
        "create_pipeline_layout(gemv)",
    )?;

    let mk_pipe = |bytes: &[u8], layout: vk::PipelineLayout| -> Result<vk::Pipeline, String> {
        let words = spv_words(bytes);
        let module = v(
            unsafe {
                device
                    .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
            },
            "create_shader_module",
        )?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let pipe_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout);
        let pipes = match unsafe {
            device.create_compute_pipelines(vk::PipelineCache::null(), &[pipe_info], None)
        } {
            Ok(p) => p,
            Err((e, _)) => return Err(format!("create_compute_pipelines: {e:?}")),
        };
        Ok(pipes[0])
    };
    let pipe_quant = mk_pipe(
        include_bytes!("vulkan_spike/quant_q8k.spv"),
        quant_pipe_layout,
    )?;
    let pipe_q4k = mk_pipe(
        include_bytes!("vulkan_spike/gemv_q4k.spv"),
        gemv_pipe_layout,
    )?;
    let pipe_q5k = mk_pipe(
        include_bytes!("vulkan_spike/gemv_q5k.spv"),
        gemv_pipe_layout,
    )?;
    let pipe_q6k = mk_pipe(
        include_bytes!("vulkan_spike/gemv_q6k.spv"),
        gemv_pipe_layout,
    )?;

    let ctx = Ctx {
        _entry: entry,
        _instance: instance,
        device,
        queue,
        mem_props,
        cmd_pool,
        desc_pool,
        quant_layout,
        gemv_layout,
        quant_pipe_layout,
        gemv_pipe_layout,
        pipe_quant,
        pipe_q4k,
        pipe_q5k,
        pipe_q6k,
        fence,
    };

    // Census (file order) + uploads.
    let gguf = Gguf::open(&path).map_err(|e| e.to_string())?;
    let bytes = gguf.bytes();
    struct Proj {
        name: String,
        dtype: DType,
        rows: usize,
        cols: usize,
        len: usize,
        weight_idx: usize,
        stride: u32,
        pipe: vk::Pipeline,
    }
    let mut projs: Vec<Proj> = Vec::new();
    let mut holdings: Vec<Holding> = Vec::new();
    let mut per_dtype: HashMap<&str, u64> = HashMap::new();
    let mut total: u64 = 0;
    for t in gguf.meta().tensors.iter() {
        if t.dims.len() != 2
            || !matches!(t.dtype, DType::Q4K | DType::Q5K | DType::Q6K)
            || t.n_rows == 0
            || !t.n_cols.is_multiple_of(256)
        {
            continue;
        }
        let data = &bytes[t.start..t.start + t.len];
        let h = ctx.upload(data)?;
        let idx = holdings.len();
        holdings.push(h);
        total += t.len as u64;
        *per_dtype.entry(t.dtype.name()).or_default() += t.len as u64;
        let pipe = match t.dtype {
            DType::Q4K => ctx.pipe_q4k,
            DType::Q5K => ctx.pipe_q5k,
            _ => ctx.pipe_q6k,
        };
        projs.push(Proj {
            name: t.name.clone(),
            dtype: t.dtype,
            rows: t.n_rows,
            cols: t.n_cols,
            len: t.len,
            weight_idx: idx,
            stride: ((t.n_cols / 256) * t.dtype.type_size()) as u32,
            pipe,
        });
    }
    if projs.is_empty() {
        return Err("no eligible tensors".to_string());
    }
    println!(
        "census: tensors={} gemv_bytes={total} expected={EXPECTED_GEMV_BYTES} match={}",
        projs.len(),
        total == EXPECTED_GEMV_BYTES
    );
    for (k, v) in &per_dtype {
        println!("bytes[{k}]={v}");
    }

    // Buckets.
    let mut in_bucket: HashMap<usize, usize> = HashMap::new();
    let mut out_bucket: HashMap<usize, usize> = HashMap::new();
    let mut q_bucket: HashMap<usize, usize> = HashMap::new();
    let in_dims: std::collections::HashSet<usize> = projs.iter().map(|p| p.cols).collect();
    let out_dims: std::collections::HashSet<usize> = projs.iter().map(|p| p.rows).collect();
    for &dim in &in_dims {
        let mut lcg = Lcg(0xA11CE ^ (dim as u64).wrapping_mul(0x9E37_79B9));
        let x: Vec<f32> = (0..dim).map(|_| lcg.next_f32() * 0.01).collect();
        let data: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let h = ctx.upload(&data)?;
        in_bucket.insert(dim, holdings.len());
        holdings.push(h);
        let qh = ctx.alloc_buf(((dim / 256) * 292) as u64, true)?;
        q_bucket.insert(dim, holdings.len());
        holdings.push(qh);
    }
    for &dim in &out_dims {
        let h = ctx.alloc_buf((dim * 4) as u64, true)?;
        out_bucket.insert(dim, holdings.len());
        holdings.push(h);
    }

    // Chain items with preassigned quant inputs (prev-output rule).
    let mut items: Vec<ChainItem> = Vec::new();
    let mut prev: Option<(usize, usize)> = None; // (holding idx, len elems)
    for p in &projs {
        let input_idx = match prev {
            Some((idx, len)) if len == p.cols => idx,
            _ => in_bucket[&p.cols],
        };
        let q_idx = q_bucket[&p.cols];
        let quant_set = ctx.make_set(
            ctx.quant_layout,
            &[holdings[input_idx].buf, holdings[q_idx].buf],
        )?;
        let out_idx = out_bucket[&p.rows];
        let gemv_set = ctx.make_set(
            ctx.gemv_layout,
            &[
                holdings[p.weight_idx].buf,
                holdings[q_idx].buf,
                holdings[out_idx].buf,
            ],
        )?;
        let grid_x = p.rows.div_ceil(64) as u32;
        let grid_y = 1u32;
        items.push(ChainItem {
            quant_set,
            gemv_set,
            rows: p.rows as u32,
            cols: p.cols as u32,
            n_sb: (p.cols / 256) as u32,
            grid_x,
            grid_y,
        });
        prev = Some((out_idx, p.rows));
    }

    let record_chain = |cb: vk::CommandBuffer| {
        // SAFETY: begin on freshly allocated/reset command buffer.
        unsafe {
            ctx.device
                .begin_command_buffer(
                    cb,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE),
                )
                .expect("begin chain");
        }
        for (item, p) in items.iter().zip(projs.iter()) {
            // quantize dispatch
            // SAFETY: sets/pipelines/buffers alive; barriers between.
            unsafe {
                ctx.device
                    .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, ctx.pipe_quant);
                ctx.device.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    ctx.quant_pipe_layout,
                    0,
                    &[item.quant_set],
                    &[],
                );
                let qp = push_bytes(&[item.cols / 256, 0, 0, 0, 0, 0, 0, 0]);
                ctx.device.cmd_push_constants(
                    cb,
                    ctx.quant_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    &qp,
                );
                ctx.device.cmd_dispatch(cb, item.cols / 256, 1, 1);
            }
            barrier(&ctx, cb);
            // SAFETY: as above.
            unsafe {
                ctx.device
                    .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p.pipe);
                ctx.device.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    ctx.gemv_pipe_layout,
                    0,
                    &[item.gemv_set],
                    &[],
                );
                let gp = push_bytes(&[
                    item.rows,
                    item.cols,
                    item.n_sb,
                    p.stride,
                    item.grid_x,
                    0,
                    0,
                    0,
                ]);
                ctx.device.cmd_push_constants(
                    cb,
                    ctx.gemv_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    &gp,
                );
                ctx.device.cmd_dispatch(cb, item.grid_x, item.grid_y, 1);
            }
            barrier(&ctx, cb);
        }
        // SAFETY: recording complete.
        unsafe {
            ctx.device.end_command_buffer(cb).expect("end chain");
        }
    };

    // Correctness probes: first tensor per dtype, CPU dot_row, first 64 rows.
    for dtype in [DType::Q4K, DType::Q5K, DType::Q6K] {
        let Some(pi) = projs.iter().position(|p| p.dtype == dtype) else {
            continue;
        };
        let p = &projs[pi];
        let meta = gguf
            .meta()
            .tensors
            .iter()
            .find(|t| t.name == p.name)
            .expect("in census");
        let data = &bytes[meta.start..meta.start + p.len];
        let mut lcg = Lcg(0xBEEF ^ (p.rows as u64) ^ ((p.cols as u64) << 17));
        let x: Vec<f32> = (0..p.cols).map(|_| lcg.next_f32() * 0.01).collect();
        let n_probe = p.rows.min(64);
        let row_bytes = (p.cols / 256) * p.dtype.type_size();
        let want: Vec<f32> = (0..n_probe)
            .map(|r| {
                quant::dot_row(p.dtype, &data[r * row_bytes..(r + 1) * row_bytes], &x)
                    .expect("dot_row")
            })
            .collect();
        let xdata: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let in_h = ctx.upload(&xdata)?;
        let q_h = ctx.alloc_buf(((p.cols / 256) * 292) as u64, true)?;
        let out_h = ctx.alloc_buf((p.rows * 4) as u64, true)?;
        let qset = ctx.make_set(ctx.quant_layout, &[in_h.buf, q_h.buf])?;
        let gset = ctx.make_set(
            ctx.gemv_layout,
            &[holdings[p.weight_idx].buf, q_h.buf, out_h.buf],
        )?;
        let cb = ctx.alloc_cmd()?;
        // SAFETY: one-shot probe recording.
        unsafe {
            ctx.device
                .begin_command_buffer(
                    cb,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .expect("begin probe");
            ctx.device
                .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, ctx.pipe_quant);
            ctx.device.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                ctx.quant_pipe_layout,
                0,
                &[qset],
                &[],
            );
            let qp = push_bytes(&[(p.cols / 256) as u32, 0, 0, 0, 0, 0, 0, 0]);
            ctx.device.cmd_push_constants(
                cb,
                ctx.quant_pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &qp,
            );
            ctx.device.cmd_dispatch(cb, (p.cols / 256) as u32, 1, 1);
        }
        barrier(&ctx, cb);
        let grid_x = p.rows.div_ceil(64) as u32;
        let grid_y = 1u32;
        // SAFETY: as above.
        unsafe {
            ctx.device
                .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p.pipe);
            ctx.device.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                ctx.gemv_pipe_layout,
                0,
                &[gset],
                &[],
            );
            let gp = push_bytes(&[
                p.rows as u32,
                p.cols as u32,
                (p.cols / 256) as u32,
                p.stride,
                grid_x,
                0,
                0,
                0,
            ]);
            ctx.device.cmd_push_constants(
                cb,
                ctx.gemv_pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &gp,
            );
            ctx.device.cmd_dispatch(cb, grid_x, grid_y, 1);
            ctx.device.end_command_buffer(cb).expect("end probe");
        }
        ctx.submit_wait(cb)?;
        unsafe { ctx.device.free_command_buffers(ctx.cmd_pool, &[cb]) };
        let got = ctx.read_f32(&out_h, p.rows)?;
        let cos = cosine(&want, &got[..n_probe]);
        println!(
            "correctness: {} {} rows={} cols={} probe_rows={} cosine={cos:.6}",
            p.name,
            p.dtype.name(),
            p.rows,
            p.cols,
            n_probe
        );
        if !matches!(
            cos.partial_cmp(&0.999),
            Some(std::cmp::Ordering::Greater | std::cmp::Ordering::Equal)
        ) {
            return Err(format!(
                "correctness FAIL {} {} cosine {cos:.6} < 0.999 (KILL-correctness)",
                p.name,
                p.dtype.name()
            ));
        }
        ctx.destroy_holding(in_h);
        ctx.destroy_holding(q_h);
        ctx.destroy_holding(out_h);
    }

    // Record chain once; submit per rep.
    let chain_cb = ctx.alloc_cmd()?;
    record_chain(chain_cb);
    for _ in 0..warmup {
        ctx.submit_wait(chain_cb)?;
    }
    let mut times_ms: Vec<f64> = Vec::new();
    for _ in 0..reps {
        let t0 = Instant::now();
        ctx.submit_wait(chain_cb)?;
        times_ms.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    // Final readback: finiteness of all out buckets.
    for (dim, &idx) in &out_bucket {
        let v = ctx.read_f32(&holdings[idx], *dim)?;
        if !v.iter().all(|x| x.is_finite()) {
            return Err(format!("non-finite output in {dim}-elem bucket"));
        }
    }
    println!("final_activation: all out buckets finite");
    let med = median(times_ms.clone());
    let mn = times_ms.iter().copied().fold(f64::INFINITY, f64::min);
    let mx = times_ms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let gb_s = total as f64 / (med / 1e3) / 1e9;
    println!(
        "timing: median_ms={med:.3} min_ms={mn:.3} max_ms={mx:.3} spread_ms={:.3} gb_s={gb_s:.2} bytes={total} reps={reps}",
        mx - mn
    );
    if med <= KILL_MS {
        println!("verdict: PASS (median {med:.3} ms <= {KILL_MS} ms)");
    } else {
        println!("verdict: KILL (median {med:.3} ms > {KILL_MS} ms)");
    }
    Ok(())
}
