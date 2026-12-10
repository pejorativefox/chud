package chud_vk

import "core:c"
import "core:dynlib"
import "core:fmt"
import "core:mem"
import "core:slice"
import "core:strings"
import vk "vendor:vulkan"

MAX_DESC_SETS_PER_POOL :: 16384
MAX_STORAGE_BUFS_PER_POOL :: 65536
STAGING_SLOTS :: 2
STAGING_BUF_BYTES :: 96 * 1024 * 1024   // 96 MiB host staging ring (2 x 48 MiB double-buffered DMA slots)
REBAR_RING_BYTES :: 32 * 1024 * 1024    // 32 MiB direct CPU->VRAM ReBAR ring
READBACK_BUF_BYTES :: 16 * 1024 * 1024  // 16 MiB cached host readback buffer

Context :: struct {
	vk_lib:                 dynlib.Library,
	instance:               vk.Instance,
	physical_device:        vk.PhysicalDevice,
	device:                 vk.Device,
	device_name:            string,
	api_version:            u32,
	vendor_id:              u32,
	device_id:              u32,

	// Queues: compute on qf[1].0, async transfer on qf[1].1 (same family -> zero ownership transfers)
	compute_queue_family:   u32,
	compute_queue:          vk.Queue,
	transfer_queue_family:  u32,
	transfer_queue:         vk.Queue,
	has_dedicated_transfer: bool,

	// Command pools & primary command buffers
	compute_cmd_pool:       vk.CommandPool,
	transfer_cmd_pool:      vk.CommandPool,
	compute_cmd:            vk.CommandBuffer,
	compute_cmd2:           vk.CommandBuffer,
	compute_cmd_moe:        vk.CommandBuffer,
	transfer_cmd:           vk.CommandBuffer,
	transfer_cmds:          [STAGING_SLOTS]vk.CommandBuffer,
	staging_slot_tl:        [STAGING_SLOTS]u64,
	staging_slot_cur:       u32,
	compute_fence:          vk.Fence,
	compute_fence2:         vk.Fence,
	compute_fence_moe:      vk.Fence,
	transfer_fence:         vk.Fence,

	// GPU-routed MoE: ping-pong aux command buffers + descriptor pools (layer L's aux cmd is recorded while
	// layer L-1's may still execute) and a compute-only timeline signalled mid-submission (end of dense L).
	aux_cmds:               [2]vk.CommandBuffer,
	aux_pools:              [2]vk.DescriptorPool,
	aux_idx:                u32,
	route_sem:              vk.Semaphore,
	route_val:              u64,

	// Timeline semaphore for async Transfer -> Compute handoffs
	timeline_sem:           vk.Semaphore,
	timeline_val:           u64,

	// Hardware limits & subgroup properties
	mem_props:              vk.PhysicalDeviceMemoryProperties,
	limits:                 vk.PhysicalDeviceLimits,
	default_subgroup_size:  u32,
	min_subgroup_size:      u32,
	max_subgroup_size:      u32,
	wave32_supported:       bool,

	// Verified memory type indices
	mem_vram_local:         u32,
	mem_rebar:              u32,
	mem_host_staging:       u32,
	mem_host_readback:      u32,
	has_rebar:              bool,
	vram_heap_bytes:        u64,
	rebar_heap_bytes:       u64,

	// Ping-pong descriptor pools: active `desc_pool` + dedicated `desc_pool_moe` so MoE L and Dense L+1 never stall each other
	desc_pool:              vk.DescriptorPool,
	desc_pool_dense:        vk.DescriptorPool,
	desc_pool_moe:          vk.DescriptorPool,

	// Built-in transfer & ReBAR buffers
	staging_buf:            Buffer,
	rebar_ring:             Buffer,
	rebar_cursor:           vk.DeviceSize,
	readback_buf:           Buffer,

	// Cached compute pipelines by shader name
	pipelines:              map[string]Compute_Pipeline,
	shader_dir:             string,
	validation_enabled:     bool,

	// GPU timestamp queries (profiling only; created lazily by ts_ensure)
	ts_pool:                vk.QueryPool,
	dprof:                  Dispatch_Prof,
}

TS_MAX_QUERIES :: 512

// ---- Per-dispatch GPU profiler ----
// A slot records one command buffer: a timestamp at its start, then a BOTTOM_OF_PIPE timestamp after every
// cmd_dispatch on it. Each dispatch is charged the time since the previous timestamp, so barrier waits and copies
// recorded before it count toward it. BOTTOM_OF_PIPE drains the GPU between dispatches, so totals run a bit high
// (no overlap between neighbouring dispatches): use it to rank kernels, not for absolute timings.
// Queries: slot 0 = 32..271, slot 1 = 272..511 (0..31 are used by the other profilers).
DPROF_SLOTS     :: 2
DPROF_FIRST     :: 32
DPROF_PER_SLOT  :: (TS_MAX_QUERIES - DPROF_FIRST) / DPROF_SLOTS

Dispatch_Key :: struct {
	name:       string,
	gx, gy, gz: u32,
}

Dispatch_Stat :: struct {
	us:    f64,
	calls: u64,
}

Dispatch_Slot :: struct {
	cmd:      vk.CommandBuffer, // recording target; nil = not recording
	by_shape: bool,             // key by grid shape too (else by kernel name only)
	n:        int,              // dispatch timestamps written after the start one
	overflow: bool,
	pending:  bool,             // recorded, not yet collected
	labels:   [DPROF_PER_SLOT]Dispatch_Key,
	stats:    map[Dispatch_Key]Dispatch_Stat,
}

Dispatch_Prof :: struct {
	slots: [DPROF_SLOTS]Dispatch_Slot,
}

dprof_slot_first :: #force_inline proc(slot: int) -> u32 {
	return u32(DPROF_FIRST + slot * DPROF_PER_SLOT)
}

// Start recording `cmd` into `slot` (the slot must have been collected). Call right after BeginCommandBuffer.
dprof_begin :: proc(ctx: ^Context, slot: int, cmd: vk.CommandBuffer, by_shape: bool) {
	s := &ctx.dprof.slots[slot]
	first := dprof_slot_first(slot)
	vk.CmdResetQueryPool(cmd, ctx.ts_pool, first, DPROF_PER_SLOT)
	vk.CmdWriteTimestamp(cmd, {.TOP_OF_PIPE}, ctx.ts_pool, first)
	s.cmd = cmd
	s.by_shape = by_shape
	s.n = 0
	s.overflow = false
	s.pending = true
}

@(private)
dprof_after_dispatch :: proc(ctx: ^Context, cmd: vk.CommandBuffer, name: string, gx, gy, gz: u32) {
	for slot in 0 ..< DPROF_SLOTS {
		s := &ctx.dprof.slots[slot]
		if s.cmd != cmd || cmd == nil do continue
		if s.n >= DPROF_PER_SLOT - 2 { // keep one query for the closing "<rest>" timestamp
			s.overflow = true
			return
		}
		s.labels[s.n] = Dispatch_Key{name, gx, gy, gz} if s.by_shape else Dispatch_Key{name = name}
		s.n += 1
		vk.CmdWriteTimestamp(cmd, {.BOTTOM_OF_PIPE}, ctx.ts_pool, dprof_slot_first(slot) + u32(s.n))
		return
	}
}

// Stop recording (call before EndCommandBuffer). Dispatches past the query budget are lumped into "<rest>".
dprof_end :: proc(ctx: ^Context, slot: int) {
	s := &ctx.dprof.slots[slot]
	if s.cmd == nil do return
	if s.overflow {
		s.labels[s.n] = Dispatch_Key{name = "<rest>"}
		s.n += 1
		vk.CmdWriteTimestamp(s.cmd, {.BOTTOM_OF_PIPE}, ctx.ts_pool, dprof_slot_first(slot) + u32(s.n))
	}
	s.cmd = nil
}

// Read a recorded slot once its command buffer has completed and add the per-dispatch times to its stats.
dprof_collect :: proc(ctx: ^Context, slot: int) {
	s := &ctx.dprof.slots[slot]
	if !s.pending do return
	s.pending = false
	t: [DPROF_PER_SLOT]f64
	if !ts_read_us(ctx, t[:s.n + 1], dprof_slot_first(slot)) do return
	for i in 0 ..< s.n {
		st := s.stats[s.labels[i]]
		st.us += t[i + 1] - t[i]
		st.calls += 1
		s.stats[s.labels[i]] = st
	}
}

dprof_reset_stats :: proc(ctx: ^Context) {
	for &s in ctx.dprof.slots do clear(&s.stats)
}

// Print a slot's kernels sorted by total time, per `per` units (e.g. per prefill chunk).
dprof_print :: proc(ctx: ^Context, slot: int, title: string, per: f64) {
	s := &ctx.dprof.slots[slot]
	if len(s.stats) == 0 do return
	Row :: struct { key: Dispatch_Key, st: Dispatch_Stat }
	rows := make([dynamic]Row, 0, len(s.stats), context.temp_allocator)
	total: f64 = 0
	for k, v in s.stats {
		append(&rows, Row{k, v})
		total += v.us
	}
	slice.sort_by(rows[:], proc(a, b: Row) -> bool { return a.st.us > b.st.us })
	fmt.printf("[prof] %s: %.1f ms per chunk across %d kernels (BOTTOM_OF_PIPE-serialized)\n", title, total / per / 1000.0, len(rows))
	for r, i in rows {
		if i >= 25 do break
		if r.key.gx > 0 {
			fmt.printf("[prof]   %6.1f ms %5.1f%% %6.1f calls  %s [%d,%d,%d]\n", r.st.us / per / 1000.0, 100.0 * r.st.us / total,
				f64(r.st.calls) / per, r.key.name, r.key.gx, r.key.gy, r.key.gz)
		} else {
			fmt.printf("[prof]   %6.1f ms %5.1f%% %6.1f calls  %s\n", r.st.us / per / 1000.0, 100.0 * r.st.us / total,
				f64(r.st.calls) / per, r.key.name)
		}
	}
}

// Lazily create the timestamp query pool. Returns false if timestamps are unsupported.
ts_ensure :: proc(ctx: ^Context) -> bool {
	if ctx.ts_pool != 0 do return true
	if ctx.limits.timestampPeriod <= 0 do return false
	qp_ci := vk.QueryPoolCreateInfo {
		sType      = .QUERY_POOL_CREATE_INFO,
		queryType  = .TIMESTAMP,
		queryCount = TS_MAX_QUERIES,
	}
	return vk_check(vk.CreateQueryPool(ctx.device, &qp_ci, nil, &ctx.ts_pool), "CreateQueryPool(timestamp)")
}

cmd_ts_reset :: proc(ctx: ^Context, cmd: vk.CommandBuffer, count: u32, first: u32 = 0) {
	vk.CmdResetQueryPool(cmd, ctx.ts_pool, first, count)
}

cmd_ts :: proc(ctx: ^Context, cmd: vk.CommandBuffer, idx: u32, stage: vk.PipelineStageFlags = {.COMPUTE_SHADER}) {
	vk.CmdWriteTimestamp(cmd, stage, ctx.ts_pool, idx)
}

// Read `len(out_us)` timestamps starting at query `first` (after the command buffer has completed), in microseconds.
// Every query in the range must have been written, or this waits forever.
ts_read_us :: proc(ctx: ^Context, out_us: []f64, first: u32 = 0) -> bool {
	raw: [TS_MAX_QUERIES]u64
	n := u32(len(out_us))
	if !vk_check(vk.GetQueryPoolResults(ctx.device, ctx.ts_pool, first, n, int(n) * size_of(u64), &raw[0], size_of(u64), {._64, .WAIT}), "GetQueryPoolResults") {
		return false
	}
	for i in 0 ..< int(n) {
		out_us[i] = f64(raw[i]) * f64(ctx.limits.timestampPeriod) / 1000.0
	}
	return true
}

vk_check :: proc(res: vk.Result, msg: string, loc := #caller_location) -> bool {
	if res != .SUCCESS {
		fmt.eprintf("[vk ERROR] %s failed with %v at %v\n", msg, res, loc)
		return false
	}
	return true
}

@(private)
find_memory_type :: proc(
	props: ^vk.PhysicalDeviceMemoryProperties,
	type_bits: u32,
	required: vk.MemoryPropertyFlags,
	preferred: vk.MemoryPropertyFlags = {},
	forbidden: vk.MemoryPropertyFlags = {},
) -> (u32, bool) {
	// Pass 1: required + preferred, without forbidden
	if preferred != {} {
		for i in u32(0) ..< props.memoryTypeCount {
			if (type_bits & (1 << i)) == 0 do continue
			flags := props.memoryTypes[i].propertyFlags
			if (flags & required) == required &&
			   (flags & preferred) == preferred &&
			   (flags & forbidden) == {} {
				return i, true
			}
		}
	}
	// Pass 2: required, without forbidden
	for i in u32(0) ..< props.memoryTypeCount {
		if (type_bits & (1 << i)) == 0 do continue
		flags := props.memoryTypes[i].propertyFlags
		if (flags & required) == required && (flags & forbidden) == {} {
			return i, true
		}
	}
	// Pass 3: required only
	for i in u32(0) ..< props.memoryTypeCount {
		if (type_bits & (1 << i)) == 0 do continue
		flags := props.memoryTypes[i].propertyFlags
		if (flags & required) == required {
			return i, true
		}
	}
	return 0, false
}

init_context :: proc(enable_validation := false, shader_dir := "shaders/spv") -> (ctx: Context, ok: bool) {
	ctx.shader_dir = strings.clone(shader_dir)
	ctx.pipelines = make(map[string]Compute_Pipeline)

	// 1. Dynamically load libvulkan.so.1
	lib, lib_ok := dynlib.load_library("libvulkan.so.1")
	if !lib_ok {
		lib, lib_ok = dynlib.load_library("/usr/lib64/libvulkan.so.1")
	}
	if !lib_ok {
		fmt.eprintln("[vk ERROR] Failed to load libvulkan.so.1")
		return ctx, false
	}
	ctx.vk_lib = lib

	get_inst_proc, sym_ok := dynlib.symbol_address(lib, "vkGetInstanceProcAddr")
	if !sym_ok {
		fmt.eprintln("[vk ERROR] Failed to resolve vkGetInstanceProcAddr")
		return ctx, false
	}
	vk.load_proc_addresses_global(get_inst_proc)

	// 2. Check optional validation layer
	layers: [dynamic]cstring
	defer delete(layers)
	if enable_validation {
		layer_cnt: u32
		vk.EnumerateInstanceLayerProperties(&layer_cnt, nil)
		avail := make([]vk.LayerProperties, layer_cnt)
		defer delete(avail)
		if layer_cnt > 0 {
			vk.EnumerateInstanceLayerProperties(&layer_cnt, raw_data(avail))
		}
		found_val := false
		for &lp in avail {
			name := cstring(&lp.layerName[0])
			if name == "VK_LAYER_KHRONOS_validation" {
				found_val = true
				break
			}
		}
		if found_val {
			append(&layers, cstring("VK_LAYER_KHRONOS_validation"))
			ctx.validation_enabled = true
		} else {
			fmt.eprintln("[vk WARN] --vk-validation requested, but VK_LAYER_KHRONOS_validation is not installed on this system; continuing without validation.")
		}
	}

	// 3. Create Vulkan 1.3 instance
	app_info := vk.ApplicationInfo {
		sType              = .APPLICATION_INFO,
		pApplicationName   = "chud",
		applicationVersion = vk.MAKE_VERSION(0, 1, 0),
		pEngineName        = "chud-rdna1",
		engineVersion      = vk.MAKE_VERSION(0, 1, 0),
		apiVersion         = vk.API_VERSION_1_3,
	}
	inst_ci := vk.InstanceCreateInfo {
		sType                   = .INSTANCE_CREATE_INFO,
		pApplicationInfo        = &app_info,
		enabledLayerCount       = u32(len(layers)),
		ppEnabledLayerNames     = raw_data(layers) if len(layers) > 0 else nil,
	}
	if !vk_check(vk.CreateInstance(&inst_ci, nil, &ctx.instance), "vkCreateInstance") {
		return ctx, false
	}
	vk.load_proc_addresses_instance(ctx.instance)

	// 4. Select best physical device (strongly prefer DISCRETE_GPU, AMD RX 5700 XT)
	dev_cnt: u32
	vk.EnumeratePhysicalDevices(ctx.instance, &dev_cnt, nil)
	if dev_cnt == 0 {
		fmt.eprintln("[vk ERROR] No Vulkan physical devices found")
		return ctx, false
	}
	devs := make([]vk.PhysicalDevice, dev_cnt)
	defer delete(devs)
	vk.EnumeratePhysicalDevices(ctx.instance, &dev_cnt, raw_data(devs))

	best_score := -1
	best_dev: vk.PhysicalDevice
	for d in devs {
		props: vk.PhysicalDeviceProperties
		vk.GetPhysicalDeviceProperties(d, &props)
		score := 0
		if props.deviceType == .DISCRETE_GPU {
			score += 1000
		} else if props.deviceType == .INTEGRATED_GPU {
			score += 100
		}
		if props.vendorID == 0x1002 {
			score += 200
		}
		if props.apiVersion >= vk.API_VERSION_1_3 {
			score += 500
		}
		if score > best_score {
			best_score = score
			best_dev = d
		}
	}
	ctx.physical_device = best_dev

	// 5. Query properties + subgroup properties + subgroup size control properties
	ssc_props := vk.PhysicalDeviceSubgroupSizeControlProperties {
		sType = .PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES,
	}
	sub_props := vk.PhysicalDeviceSubgroupProperties {
		sType = .PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
		pNext = &ssc_props,
	}
	props2 := vk.PhysicalDeviceProperties2 {
		sType = .PHYSICAL_DEVICE_PROPERTIES_2,
		pNext = &sub_props,
	}
	vk.GetPhysicalDeviceProperties2(ctx.physical_device, &props2)

	p := props2.properties
	ctx.device_name = strings.clone_from_cstring(cstring(&p.deviceName[0]))
	ctx.api_version = p.apiVersion
	ctx.vendor_id = p.vendorID
	ctx.device_id = p.deviceID
	ctx.limits = p.limits
	ctx.default_subgroup_size = sub_props.subgroupSize
	ctx.min_subgroup_size = ssc_props.minSubgroupSize
	ctx.max_subgroup_size = ssc_props.maxSubgroupSize
	ctx.wave32_supported = (.COMPUTE in ssc_props.requiredSubgroupSizeStages) &&
	                       (ssc_props.minSubgroupSize <= 32) &&
	                       (ssc_props.maxSubgroupSize >= 32)

	// 6. Verify required Vulkan 1.1 / 1.2 / 1.3 features
	avail_f13 := vk.PhysicalDeviceVulkan13Features {
		sType = .PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
	}
	avail_f12 := vk.PhysicalDeviceVulkan12Features {
		sType = .PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
		pNext = &avail_f13,
	}
	avail_f11 := vk.PhysicalDeviceVulkan11Features {
		sType = .PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
		pNext = &avail_f12,
	}
	avail_f2 := vk.PhysicalDeviceFeatures2 {
		sType = .PHYSICAL_DEVICE_FEATURES_2,
		pNext = &avail_f11,
	}
	vk.GetPhysicalDeviceFeatures2(ctx.physical_device, &avail_f2)

	if !avail_f11.storageBuffer16BitAccess ||
	   !avail_f12.storageBuffer8BitAccess ||
	   !avail_f12.shaderFloat16 ||
	   !avail_f12.shaderInt8 ||
	   !avail_f12.shaderSubgroupExtendedTypes ||
	   !avail_f12.timelineSemaphore ||
	   !avail_f12.bufferDeviceAddress ||
	   !avail_f13.subgroupSizeControl ||
	   !avail_f13.synchronization2 {
		fmt.eprintf(
			"[vk ERROR] Missing required Vulkan 1.3 RDNA1 feature on %s (f16=%v i8=%v ss16=%v ss8=%v sgExt=%v tl=%v bda=%v ssc=%v sync2=%v)\n",
			ctx.device_name,
			avail_f12.shaderFloat16,
			avail_f12.shaderInt8,
			avail_f11.storageBuffer16BitAccess,
			avail_f12.storageBuffer8BitAccess,
			avail_f12.shaderSubgroupExtendedTypes,
			avail_f12.timelineSemaphore,
			avail_f12.bufferDeviceAddress,
			avail_f13.subgroupSizeControl,
			avail_f13.synchronization2,
		)
		return ctx, false
	}

	// 7. Find dedicated COMPUTE|TRANSFER queue family (prefer non-graphics async compute family qf[1])
	qf_cnt: u32
	vk.GetPhysicalDeviceQueueFamilyProperties(ctx.physical_device, &qf_cnt, nil)
	qfs := make([]vk.QueueFamilyProperties, qf_cnt)
	defer delete(qfs)
	vk.GetPhysicalDeviceQueueFamilyProperties(ctx.physical_device, &qf_cnt, raw_data(qfs))

	compute_qf := max(u32)
	for i in u32(0) ..< qf_cnt {
		f := qfs[i].queueFlags
		if (.COMPUTE in f) && !(.GRAPHICS in f) {
			compute_qf = i
			break
		}
	}
	if compute_qf == max(u32) {
		for i in u32(0) ..< qf_cnt {
			if .COMPUTE in qfs[i].queueFlags {
				compute_qf = i
				break
			}
		}
	}
	if compute_qf == max(u32) {
		fmt.eprintln("[vk ERROR] No compute queue family found")
		return ctx, false
	}
	ctx.compute_queue_family = compute_qf
	ctx.transfer_queue_family = compute_qf
	num_queues: u32 = 1
	if qfs[compute_qf].queueCount >= 2 {
		num_queues = 2
		ctx.has_dedicated_transfer = true
	}

	// 8. Create logical device
	priorities := [2]f32{1.0, 0.8}
	q_ci := vk.DeviceQueueCreateInfo {
		sType            = .DEVICE_QUEUE_CREATE_INFO,
		queueFamilyIndex = compute_qf,
		queueCount       = num_queues,
		pQueuePriorities = &priorities[0],
	}

	req_f13 := vk.PhysicalDeviceVulkan13Features {
		sType               = .PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
		subgroupSizeControl = true,
		synchronization2    = true,
		maintenance4        = avail_f13.maintenance4,
	}
	req_f12 := vk.PhysicalDeviceVulkan12Features {
		sType                       = .PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
		pNext                       = &req_f13,
		storageBuffer8BitAccess     = true,
		shaderFloat16               = true,
		shaderInt8                  = true,
		shaderSubgroupExtendedTypes = true,
		timelineSemaphore           = true,
		bufferDeviceAddress         = true,
		scalarBlockLayout           = avail_f12.scalarBlockLayout,
	}
	req_f11 := vk.PhysicalDeviceVulkan11Features {
		sType                    = .PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
		pNext                    = &req_f12,
		storageBuffer16BitAccess = true,
	}
	req_f2 := vk.PhysicalDeviceFeatures2 {
		sType    = .PHYSICAL_DEVICE_FEATURES_2,
		pNext    = &req_f11,
		features = {
			shaderInt16 = avail_f2.features.shaderInt16,
			shaderInt64 = avail_f2.features.shaderInt64,
		},
	}

	dev_ci := vk.DeviceCreateInfo {
		sType                = .DEVICE_CREATE_INFO,
		pNext                = &req_f2,
		queueCreateInfoCount = 1,
		pQueueCreateInfos    = &q_ci,
	}
	if !vk_check(vk.CreateDevice(ctx.physical_device, &dev_ci, nil, &ctx.device), "vkCreateDevice") {
		return ctx, false
	}
	vk.load_proc_addresses_device(ctx.device)

	vk.GetDeviceQueue(ctx.device, compute_qf, 0, &ctx.compute_queue)
	if ctx.has_dedicated_transfer {
		vk.GetDeviceQueue(ctx.device, compute_qf, 1, &ctx.transfer_queue)
	} else {
		ctx.transfer_queue = ctx.compute_queue
	}

	// 9. Inspect memory heaps & detect full ReBAR
	vk.GetPhysicalDeviceMemoryProperties(ctx.physical_device, &ctx.mem_props)
	for h in u32(0) ..< ctx.mem_props.memoryHeapCount {
		if .DEVICE_LOCAL in ctx.mem_props.memoryHeaps[h].flags {
			if u64(ctx.mem_props.memoryHeaps[h].size) > ctx.vram_heap_bytes {
				ctx.vram_heap_bytes = u64(ctx.mem_props.memoryHeaps[h].size)
			}
		}
	}

	vram_idx, vram_ok := find_memory_type(&ctx.mem_props, max(u32), {.DEVICE_LOCAL}, {}, {.HOST_VISIBLE})
	if !vram_ok {
		vram_idx, vram_ok = find_memory_type(&ctx.mem_props, max(u32), {.DEVICE_LOCAL})
	}
	ctx.mem_vram_local = vram_idx

	// ReBAR: DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT on a >= 4 GiB heap
	best_rebar_size: u64 = 0
	for i in u32(0) ..< ctx.mem_props.memoryTypeCount {
		flags := ctx.mem_props.memoryTypes[i].propertyFlags
		if ({.DEVICE_LOCAL, .HOST_VISIBLE, .HOST_COHERENT} <= flags) {
			heap_sz := u64(ctx.mem_props.memoryHeaps[ctx.mem_props.memoryTypes[i].heapIndex].size)
			if heap_sz > best_rebar_size {
				best_rebar_size = heap_sz
				ctx.mem_rebar = i
			}
		}
	}
	ctx.rebar_heap_bytes = best_rebar_size
	ctx.has_rebar = best_rebar_size >= (4 * 1024 * 1024 * 1024)

	staging_idx, _ := find_memory_type(&ctx.mem_props, max(u32), {.HOST_VISIBLE, .HOST_COHERENT}, {}, {.DEVICE_LOCAL, .HOST_CACHED})
	readback_idx, _ := find_memory_type(&ctx.mem_props, max(u32), {.HOST_VISIBLE, .HOST_COHERENT}, {.HOST_CACHED}, {.DEVICE_LOCAL})
	ctx.mem_host_staging = staging_idx
	ctx.mem_host_readback = readback_idx

	// 10. Create command pools, primary command buffers, fences, timeline semaphore, descriptor pool
	cp_ci := vk.CommandPoolCreateInfo {
		sType            = .COMMAND_POOL_CREATE_INFO,
		flags            = {.RESET_COMMAND_BUFFER},
		queueFamilyIndex = compute_qf,
	}
	if !vk_check(vk.CreateCommandPool(ctx.device, &cp_ci, nil, &ctx.compute_cmd_pool), "CreateCommandPool(compute)") {
		return ctx, false
	}
	if !vk_check(vk.CreateCommandPool(ctx.device, &cp_ci, nil, &ctx.transfer_cmd_pool), "CreateCommandPool(transfer)") {
		return ctx, false
	}

	cb_ai := vk.CommandBufferAllocateInfo {
		sType              = .COMMAND_BUFFER_ALLOCATE_INFO,
		commandPool        = ctx.compute_cmd_pool,
		level              = .PRIMARY,
		commandBufferCount = 1,
	}
	if !vk_check(vk.AllocateCommandBuffers(ctx.device, &cb_ai, &ctx.compute_cmd), "AllocateCommandBuffers(compute)") {
		return ctx, false
	}
	if !vk_check(vk.AllocateCommandBuffers(ctx.device, &cb_ai, &ctx.compute_cmd2), "AllocateCommandBuffers(compute2)") {
		return ctx, false
	}
	if !vk_check(vk.AllocateCommandBuffers(ctx.device, &cb_ai, &ctx.compute_cmd_moe), "AllocateCommandBuffers(compute_moe)") {
		return ctx, false
	}
	for i in 0 ..< 2 {
		if !vk_check(vk.AllocateCommandBuffers(ctx.device, &cb_ai, &ctx.aux_cmds[i]), "AllocateCommandBuffers(aux)") {
			return ctx, false
		}
	}
	cb_ai.commandPool = ctx.transfer_cmd_pool
	if !vk_check(vk.AllocateCommandBuffers(ctx.device, &cb_ai, &ctx.transfer_cmd), "AllocateCommandBuffers(transfer)") {
		return ctx, false
	}
	for s in 0 ..< STAGING_SLOTS {
		if !vk_check(vk.AllocateCommandBuffers(ctx.device, &cb_ai, &ctx.transfer_cmds[s]), "AllocateCommandBuffers(transfer_slot)") {
			return ctx, false
		}
	}

	fence_ci := vk.FenceCreateInfo{sType = .FENCE_CREATE_INFO}
	if !vk_check(vk.CreateFence(ctx.device, &fence_ci, nil, &ctx.compute_fence), "CreateFence(compute)") {
		return ctx, false
	}
	if !vk_check(vk.CreateFence(ctx.device, &fence_ci, nil, &ctx.compute_fence2), "CreateFence(compute2)") {
		return ctx, false
	}
	if !vk_check(vk.CreateFence(ctx.device, &fence_ci, nil, &ctx.compute_fence_moe), "CreateFence(compute_moe)") {
		return ctx, false
	}
	if !vk_check(vk.CreateFence(ctx.device, &fence_ci, nil, &ctx.transfer_fence), "CreateFence(transfer)") {
		return ctx, false
	}

	tl_ci := vk.SemaphoreTypeCreateInfo {
		sType         = .SEMAPHORE_TYPE_CREATE_INFO,
		semaphoreType = .TIMELINE,
		initialValue  = 0,
	}
	sem_ci := vk.SemaphoreCreateInfo {
		sType = .SEMAPHORE_CREATE_INFO,
		pNext = &tl_ci,
	}
	if !vk_check(vk.CreateSemaphore(ctx.device, &sem_ci, nil, &ctx.timeline_sem), "CreateSemaphore(timeline)") {
		return ctx, false
	}
	if !vk_check(vk.CreateSemaphore(ctx.device, &sem_ci, nil, &ctx.route_sem), "CreateSemaphore(route)") {
		return ctx, false
	}

	pool_sizes := [1]vk.DescriptorPoolSize {
		{type = .STORAGE_BUFFER, descriptorCount = MAX_STORAGE_BUFS_PER_POOL},
	}
	dp_ci := vk.DescriptorPoolCreateInfo {
		sType         = .DESCRIPTOR_POOL_CREATE_INFO,
		maxSets       = MAX_DESC_SETS_PER_POOL,
		poolSizeCount = 1,
		pPoolSizes    = &pool_sizes[0],
	}
	if !vk_check(vk.CreateDescriptorPool(ctx.device, &dp_ci, nil, &ctx.desc_pool_dense), "CreateDescriptorPool(dense)") {
		return ctx, false
	}
	if !vk_check(vk.CreateDescriptorPool(ctx.device, &dp_ci, nil, &ctx.desc_pool_moe), "CreateDescriptorPool(moe)") {
		return ctx, false
	}
	aux_dp_ci := dp_ci
	aux_sizes := [1]vk.DescriptorPoolSize{{type = .STORAGE_BUFFER, descriptorCount = 1024}}
	aux_dp_ci.maxSets = 256
	aux_dp_ci.pPoolSizes = &aux_sizes[0]
	for i in 0 ..< 2 {
		if !vk_check(vk.CreateDescriptorPool(ctx.device, &aux_dp_ci, nil, &ctx.aux_pools[i]), "CreateDescriptorPool(aux)") {
			return ctx, false
		}
	}
	ctx.desc_pool = ctx.desc_pool_dense

	// 11. Allocate built-in staging, ReBAR ring, and cached readback buffers
	ok_buf: bool
	ctx.staging_buf, ok_buf = create_buffer(&ctx, STAGING_BUF_BYTES, .HOST_STAGING)
	if !ok_buf do return ctx, false

	rebar_pool: Memory_Pool = .REBAR if ctx.has_rebar else .HOST_STAGING
	ctx.rebar_ring, ok_buf = create_buffer(&ctx, REBAR_RING_BYTES, rebar_pool)
	if !ok_buf do return ctx, false

	ctx.readback_buf, ok_buf = create_buffer(&ctx, READBACK_BUF_BYTES, .HOST_READBACK)
	if !ok_buf do return ctx, false

	return ctx, true
}

destroy_context :: proc(ctx: ^Context) {
	if ctx.device != nil {
		vk.DeviceWaitIdle(ctx.device)
		for name, &pipe in ctx.pipelines {
			destroy_pipeline(ctx, &pipe)
			delete(name)
		}
		delete(ctx.pipelines)
		destroy_buffer(ctx, &ctx.staging_buf)
		destroy_buffer(ctx, &ctx.rebar_ring)
		destroy_buffer(ctx, &ctx.readback_buf)
		if ctx.desc_pool_dense != 0 do vk.DestroyDescriptorPool(ctx.device, ctx.desc_pool_dense, nil)
		if ctx.desc_pool_moe != 0 do vk.DestroyDescriptorPool(ctx.device, ctx.desc_pool_moe, nil)
		for p in ctx.aux_pools do if p != 0 do vk.DestroyDescriptorPool(ctx.device, p, nil)
		if ctx.route_sem != 0 do vk.DestroySemaphore(ctx.device, ctx.route_sem, nil)
		if ctx.ts_pool != 0 do vk.DestroyQueryPool(ctx.device, ctx.ts_pool, nil)
		if ctx.timeline_sem != 0 do vk.DestroySemaphore(ctx.device, ctx.timeline_sem, nil)
		if ctx.compute_fence != 0 do vk.DestroyFence(ctx.device, ctx.compute_fence, nil)
		if ctx.compute_fence2 != 0 do vk.DestroyFence(ctx.device, ctx.compute_fence2, nil)
		if ctx.compute_fence_moe != 0 do vk.DestroyFence(ctx.device, ctx.compute_fence_moe, nil)
		if ctx.transfer_fence != 0 do vk.DestroyFence(ctx.device, ctx.transfer_fence, nil)
		if ctx.compute_cmd_pool != 0 do vk.DestroyCommandPool(ctx.device, ctx.compute_cmd_pool, nil)
		if ctx.transfer_cmd_pool != 0 do vk.DestroyCommandPool(ctx.device, ctx.transfer_cmd_pool, nil)
		vk.DestroyDevice(ctx.device, nil)
	}
	if ctx.instance != nil {
		vk.DestroyInstance(ctx.instance, nil)
	}
	if ctx.vk_lib != nil {
		dynlib.unload_library(ctx.vk_lib)
	}
	delete(ctx.device_name)
	delete(ctx.shader_dir)
}

reset_descriptor_pool :: proc(ctx: ^Context) {
	ctx.desc_pool = ctx.desc_pool_dense
	vk.ResetDescriptorPool(ctx.device, ctx.desc_pool_dense, {})
}

reset_descriptor_pool_moe :: proc(ctx: ^Context) {
	ctx.desc_pool = ctx.desc_pool_moe
	vk.ResetDescriptorPool(ctx.device, ctx.desc_pool_moe, {})
}

reset_rebar_ring :: proc(ctx: ^Context) {
	ctx.rebar_cursor = 0
}

// Allocate an aligned slice from the ReBAR ring and copy host bytes directly into VRAM.
rebar_write :: proc(ctx: ^Context, data: rawptr, size: vk.DeviceSize) -> Buffer_Slice {
	aligned_sz := (size + 255) & ~vk.DeviceSize(255)
	if ctx.rebar_cursor + aligned_sz > ctx.rebar_ring.size {
		ctx.rebar_cursor = 0
	}
	off := ctx.rebar_cursor
	ctx.rebar_cursor += aligned_sz
	dst := rawptr(uintptr(ctx.rebar_ring.mapped) + uintptr(off))
	mem.copy(dst, data, int(size))
	return Buffer_Slice{buf = ctx.rebar_ring.handle, offset = off, range = size}
}
