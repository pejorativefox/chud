package chud_vk

import "core:fmt"
import "core:mem"
import vk "vendor:vulkan"

POOL_ALIGN :: vk.DeviceSize(256)
DEFAULT_SLAB_BYTES :: vk.DeviceSize(512 * 1024 * 1024) // 512 MiB per VkBuffer slab (safely under maxStorageBufferRange)

Memory_Pool :: enum {
	VRAM_LOCAL,
	REBAR,
	HOST_STAGING,
	HOST_READBACK,
}

Buffer :: struct {
	handle:      vk.Buffer,
	memory:      vk.DeviceMemory,
	size:        vk.DeviceSize,
	mapped:      rawptr,
	device_addr: vk.DeviceAddress,
	pool:        Memory_Pool,
}

Buffer_Slice :: struct {
	buf:         vk.Buffer,
	offset:      vk.DeviceSize,
	range:       vk.DeviceSize,
	mapped:      rawptr,
	device_addr: vk.DeviceAddress,
}

buffer_full_slice :: proc(b: ^Buffer) -> Buffer_Slice {
	return Buffer_Slice{buf = b.handle, offset = 0, range = b.size, mapped = b.mapped, device_addr = b.device_addr}
}

buffer_sub_slice :: proc(b: ^Buffer, offset: vk.DeviceSize, size: vk.DeviceSize) -> Buffer_Slice {
	m := rawptr(uintptr(b.mapped) + uintptr(offset)) if b.mapped != nil else nil
	da := (b.device_addr + vk.DeviceAddress(offset)) if b.device_addr != 0 else 0
	return Buffer_Slice{buf = b.handle, offset = offset, range = size, mapped = m, device_addr = da}
}

create_buffer :: proc(ctx: ^Context, size: vk.DeviceSize, pool: Memory_Pool) -> (buf: Buffer, ok: bool) {
	alloc_size := max(size, vk.DeviceSize(256))
	usage: vk.BufferUsageFlags = {.STORAGE_BUFFER, .TRANSFER_SRC, .TRANSFER_DST, .SHADER_DEVICE_ADDRESS, .INDIRECT_BUFFER}

	b_ci := vk.BufferCreateInfo {
		sType       = .BUFFER_CREATE_INFO,
		size        = alloc_size,
		usage       = usage,
		sharingMode = .EXCLUSIVE,
	}
	if !vk_check(vk.CreateBuffer(ctx.device, &b_ci, nil, &buf.handle), "vkCreateBuffer") {
		return buf, false
	}

	req: vk.MemoryRequirements
	vk.GetBufferMemoryRequirements(ctx.device, buf.handle, &req)

	mem_idx: u32
	found: bool
	switch pool {
	case .VRAM_LOCAL:
		mem_idx, found = find_memory_type(&ctx.mem_props, req.memoryTypeBits, {.DEVICE_LOCAL}, {}, {.HOST_VISIBLE})
		if !found {
			mem_idx, found = find_memory_type(&ctx.mem_props, req.memoryTypeBits, {.DEVICE_LOCAL})
		}
	case .REBAR:
		mem_idx, found = find_memory_type(&ctx.mem_props, req.memoryTypeBits, {.DEVICE_LOCAL, .HOST_VISIBLE, .HOST_COHERENT})
		if !found {
			mem_idx, found = find_memory_type(&ctx.mem_props, req.memoryTypeBits, {.HOST_VISIBLE, .HOST_COHERENT})
		}
	case .HOST_STAGING:
		mem_idx, found = find_memory_type(&ctx.mem_props, req.memoryTypeBits, {.HOST_VISIBLE, .HOST_COHERENT}, {}, {.DEVICE_LOCAL, .HOST_CACHED})
	case .HOST_READBACK:
		mem_idx, found = find_memory_type(&ctx.mem_props, req.memoryTypeBits, {.HOST_VISIBLE, .HOST_COHERENT}, {.HOST_CACHED}, {.DEVICE_LOCAL})
	}
	if !found {
		fmt.eprintf("[vk ERROR] No compatible memory type for pool=%v (bits=0x%x)\n", pool, req.memoryTypeBits)
		vk.DestroyBuffer(ctx.device, buf.handle, nil)
		return buf, false
	}

	alloc_flags := vk.MemoryAllocateFlagsInfo {
		sType = .MEMORY_ALLOCATE_FLAGS_INFO,
		flags = {.DEVICE_ADDRESS},
	}
	alloc_info := vk.MemoryAllocateInfo {
		sType           = .MEMORY_ALLOCATE_INFO,
		pNext           = &alloc_flags,
		allocationSize  = req.size,
		memoryTypeIndex = mem_idx,
	}
	if !vk_check(vk.AllocateMemory(ctx.device, &alloc_info, nil, &buf.memory), "vkAllocateMemory") {
		vk.DestroyBuffer(ctx.device, buf.handle, nil)
		return buf, false
	}
	if !vk_check(vk.BindBufferMemory(ctx.device, buf.handle, buf.memory, 0), "vkBindBufferMemory") {
		vk.FreeMemory(ctx.device, buf.memory, nil)
		vk.DestroyBuffer(ctx.device, buf.handle, nil)
		return buf, false
	}

	if pool != .VRAM_LOCAL {
		if !vk_check(vk.MapMemory(ctx.device, buf.memory, 0, alloc_size, {}, &buf.mapped), "vkMapMemory") {
			vk.FreeMemory(ctx.device, buf.memory, nil)
			vk.DestroyBuffer(ctx.device, buf.handle, nil)
			return buf, false
		}
	}

	addr_info := vk.BufferDeviceAddressInfo {
		sType  = .BUFFER_DEVICE_ADDRESS_INFO,
		buffer = buf.handle,
	}
	buf.device_addr = vk.GetBufferDeviceAddress(ctx.device, &addr_info)
	buf.size = alloc_size
	buf.pool = pool
	return buf, true
}

destroy_buffer :: proc(ctx: ^Context, buf: ^Buffer) {
	if buf.handle == 0 do return
	if buf.mapped != nil {
		vk.UnmapMemory(ctx.device, buf.memory)
		buf.mapped = nil
	}
	vk.DestroyBuffer(ctx.device, buf.handle, nil)
	vk.FreeMemory(ctx.device, buf.memory, nil)
	buf.handle = 0
	buf.memory = 0
	buf.size = 0
}

// Multi-slab VRAM bump allocator for pinned weights / KV / activations.
Slab_Allocator :: struct {
	pool:       Memory_Pool,
	slab_bytes: vk.DeviceSize,
	slabs:      [dynamic]Buffer,
	cursors:    [dynamic]vk.DeviceSize,
	total_used: vk.DeviceSize,
	// Bytes the owner still expects to allocate (0 = unknown). When set, a new slab is only as large as what
	// remains, so the last slab is not a full slab_bytes block that is mostly unused.
	reserve:    vk.DeviceSize,
}

slab_init :: proc(pool: Memory_Pool, slab_bytes := DEFAULT_SLAB_BYTES) -> Slab_Allocator {
	return Slab_Allocator {
		pool       = pool,
		slab_bytes = slab_bytes,
		slabs      = make([dynamic]Buffer),
		cursors    = make([dynamic]vk.DeviceSize),
	}
}

slab_destroy :: proc(ctx: ^Context, a: ^Slab_Allocator) {
	for &s in a.slabs {
		destroy_buffer(ctx, &s)
	}
	delete(a.slabs)
	delete(a.cursors)
	a.total_used = 0
}

slab_alloc :: proc(ctx: ^Context, a: ^Slab_Allocator, size: vk.DeviceSize) -> (slice: Buffer_Slice, ok: bool) {
	req := max(size, vk.DeviceSize(4))
	aligned := (req + POOL_ALIGN - 1) & ~(POOL_ALIGN - 1)

	for i in 0 ..< len(a.slabs) {
		if a.cursors[i] + aligned <= a.slabs[i].size {
			off := a.cursors[i]
			a.cursors[i] += aligned
			a.total_used += aligned
			a.reserve -= min(a.reserve, aligned)
			m := rawptr(uintptr(a.slabs[i].mapped) + uintptr(off)) if a.slabs[i].mapped != nil else nil
			da := (a.slabs[i].device_addr + vk.DeviceAddress(off)) if a.slabs[i].device_addr != 0 else 0
			return Buffer_Slice{buf = a.slabs[i].handle, offset = off, range = req, mapped = m, device_addr = da}, true
		}
	}

	new_sz := max(a.slab_bytes, aligned)
	if a.reserve > 0 do new_sz = max(min(a.slab_bytes, a.reserve), aligned)
	buf, buf_ok := create_buffer(ctx, new_sz, a.pool)
	if !buf_ok {
		return slice, false
	}
	append(&a.slabs, buf)
	append(&a.cursors, aligned)
	a.total_used += aligned
	a.reserve -= min(a.reserve, aligned)
	return Buffer_Slice{buf = buf.handle, offset = 0, range = req, mapped = buf.mapped, device_addr = buf.device_addr}, true
}

// Synchronous upload from host memory to any GPU Buffer_Slice via chunked staging DMA.
upload_bytes :: proc(ctx: ^Context, dst: Buffer_Slice, src: rawptr, size: vk.DeviceSize) -> bool {
	if size == 0 do return true
	if ctx.timeline_val > 0 {
		if !wait_timeline_host(ctx, ctx.timeline_val) do return false
	}
	chunk_max := ctx.staging_buf.size
	copied := vk.DeviceSize(0)

	for copied < size {
		chunk := min(size - copied, chunk_max)
		src_ptr := rawptr(uintptr(src) + uintptr(copied))
		mem.copy(ctx.staging_buf.mapped, src_ptr, int(chunk))

		if !vk_check(vk.ResetCommandBuffer(ctx.transfer_cmd, {}), "ResetCommandBuffer(upload)") do return false
		begin := vk.CommandBufferBeginInfo {
			sType = .COMMAND_BUFFER_BEGIN_INFO,
			flags = {.ONE_TIME_SUBMIT},
		}
		if !vk_check(vk.BeginCommandBuffer(ctx.transfer_cmd, &begin), "BeginCommandBuffer(upload)") do return false

		region := vk.BufferCopy {
			srcOffset = 0,
			dstOffset = dst.offset + copied,
			size      = chunk,
		}
		vk.CmdCopyBuffer(ctx.transfer_cmd, ctx.staging_buf.handle, dst.buf, 1, &region)
		if !vk_check(vk.EndCommandBuffer(ctx.transfer_cmd), "EndCommandBuffer(upload)") do return false

		if !vk_check(vk.ResetFences(ctx.device, 1, &ctx.transfer_fence), "ResetFences(upload)") do return false
		submit := vk.SubmitInfo {
			sType              = .SUBMIT_INFO,
			commandBufferCount = 1,
			pCommandBuffers    = &ctx.transfer_cmd,
		}
		if !vk_check(vk.QueueSubmit(ctx.transfer_queue, 1, &submit, ctx.transfer_fence), "QueueSubmit(upload)") do return false
		if !vk_check(vk.WaitForFences(ctx.device, 1, &ctx.transfer_fence, true, max(u64)), "WaitForFences(upload)") do return false

		copied += chunk
	}
	return true
}

// Synchronous download from GPU Buffer_Slice to host memory via cached readback buffer.
download_bytes :: proc(ctx: ^Context, src: Buffer_Slice, dst: rawptr, size: vk.DeviceSize) -> bool {
	if size == 0 do return true
	if ctx.timeline_val > 0 {
		if !wait_timeline_host(ctx, ctx.timeline_val) do return false
	}
	chunk_max := ctx.readback_buf.size
	copied := vk.DeviceSize(0)

	for copied < size {
		chunk := min(size - copied, chunk_max)

		if !vk_check(vk.ResetCommandBuffer(ctx.transfer_cmd, {}), "ResetCommandBuffer(download)") do return false
		begin := vk.CommandBufferBeginInfo {
			sType = .COMMAND_BUFFER_BEGIN_INFO,
			flags = {.ONE_TIME_SUBMIT},
		}
		if !vk_check(vk.BeginCommandBuffer(ctx.transfer_cmd, &begin), "BeginCommandBuffer(download)") do return false

		region := vk.BufferCopy {
			srcOffset = src.offset + copied,
			dstOffset = 0,
			size      = chunk,
		}
		vk.CmdCopyBuffer(ctx.transfer_cmd, src.buf, ctx.readback_buf.handle, 1, &region)
		if !vk_check(vk.EndCommandBuffer(ctx.transfer_cmd), "EndCommandBuffer(download)") do return false

		if !vk_check(vk.ResetFences(ctx.device, 1, &ctx.transfer_fence), "ResetFences(download)") do return false
		submit := vk.SubmitInfo {
			sType              = .SUBMIT_INFO,
			commandBufferCount = 1,
			pCommandBuffers    = &ctx.transfer_cmd,
		}
		if !vk_check(vk.QueueSubmit(ctx.transfer_queue, 1, &submit, ctx.transfer_fence), "QueueSubmit(download)") do return false
		if !vk_check(vk.WaitForFences(ctx.device, 1, &ctx.transfer_fence, true, max(u64)), "WaitForFences(download)") do return false

		dst_ptr := rawptr(uintptr(dst) + uintptr(copied))
		mem.copy(dst_ptr, ctx.readback_buf.mapped, int(chunk))
		copied += chunk
	}
	return true
}

// Asynchronous staging->VRAM copy on the dedicated Transfer Queue signaling timeline_sem.
// Returns the timeline value that compute submissions (or host waits) must wait on.
upload_async_timeline :: proc(ctx: ^Context, dst: Buffer_Slice, src: rawptr, size: vk.DeviceSize) -> (signal_val: u64, ok: bool) {
	if size > ctx.staging_buf.size {
		// Fall back to synchronous chunked upload if larger than staging buffer
		if !upload_bytes(ctx, dst, src, size) do return 0, false
		return ctx.timeline_val, true
	}
	// Ensure previous async transfer finished using staging_buf
	if ctx.timeline_val > 0 {
		wait_timeline_host(ctx, ctx.timeline_val)
	}
	mem.copy(ctx.staging_buf.mapped, src, int(size))

	if !vk_check(vk.ResetCommandBuffer(ctx.transfer_cmd, {}), "ResetCommandBuffer(async_up)") do return 0, false
	begin := vk.CommandBufferBeginInfo {
		sType = .COMMAND_BUFFER_BEGIN_INFO,
		flags = {.ONE_TIME_SUBMIT},
	}
	if !vk_check(vk.BeginCommandBuffer(ctx.transfer_cmd, &begin), "BeginCommandBuffer(async_up)") do return 0, false
	region := vk.BufferCopy {
		srcOffset = 0,
		dstOffset = dst.offset,
		size      = size,
	}
	vk.CmdCopyBuffer(ctx.transfer_cmd, ctx.staging_buf.handle, dst.buf, 1, &region)
	if !vk_check(vk.EndCommandBuffer(ctx.transfer_cmd), "EndCommandBuffer(async_up)") do return 0, false

	ctx.timeline_val += 1
	sig := ctx.timeline_val

	tl_info := vk.TimelineSemaphoreSubmitInfo {
		sType                     = .TIMELINE_SEMAPHORE_SUBMIT_INFO,
		signalSemaphoreValueCount = 1,
		pSignalSemaphoreValues    = &sig,
	}
	submit := vk.SubmitInfo {
		sType                = .SUBMIT_INFO,
		pNext                = &tl_info,
		commandBufferCount   = 1,
		pCommandBuffers      = &ctx.transfer_cmd,
		signalSemaphoreCount = 1,
		pSignalSemaphores    = &ctx.timeline_sem,
	}
	if !vk_check(vk.QueueSubmit(ctx.transfer_queue, 1, &submit, 0), "QueueSubmit(async_up)") {
		return 0, false
	}
	return sig, true
}

is_timeline_complete :: proc(ctx: ^Context, value: u64) -> bool {
	if value == 0 do return true
	cur: u64 = 0
	if vk.GetSemaphoreCounterValue(ctx.device, ctx.timeline_sem, &cur) != .SUCCESS {
		return false
	}
	return cur >= value
}

// Non-blocking async staging->VRAM copy: returns (0, false, true) if Transfer Queue is currently busy.
try_upload_async_timeline :: proc(ctx: ^Context, dst: Buffer_Slice, src: rawptr, size: vk.DeviceSize) -> (signal_val: u64, started: bool, ok: bool) {
	if size > ctx.staging_buf.size do return 0, false, true
	if ctx.timeline_val > 0 && !is_timeline_complete(ctx, ctx.timeline_val) {
		return 0, false, true
	}
	sig, up_ok := upload_async_timeline(ctx, dst, src, size)
	return sig, up_ok, up_ok
}

Staging_Copy_Op :: struct {
	dst_buf:    vk.Buffer,
	dst_offset: vk.DeviceSize,
	src_offset: vk.DeviceSize,
	size:       vk.DeviceSize,
}

// Acquire next double-buffered staging ring slot, waiting ONLY on that slot's prior DMA (zero stall across layers!).
acquire_staging_slot :: proc(ctx: ^Context) -> (slot_idx: u32, mapped_ptr: uintptr, base_offset: vk.DeviceSize, slot_bytes: vk.DeviceSize, ok: bool) {
	slot_idx = ctx.staging_slot_cur
	ctx.staging_slot_cur = (slot_idx + 1) % STAGING_SLOTS
	tl := ctx.staging_slot_tl[slot_idx]
	if tl > 0 && !is_timeline_complete(ctx, tl) {
		if !wait_timeline_host(ctx, tl) do return 0, 0, 0, 0, false
	}
	slot_bytes = ctx.staging_buf.size / STAGING_SLOTS
	base_offset = vk.DeviceSize(slot_idx) * slot_bytes
	mapped_ptr = uintptr(ctx.staging_buf.mapped) + uintptr(base_offset)
	return slot_idx, mapped_ptr, base_offset, slot_bytes, true
}

// Wait until any previous async transfer has finished reading ctx.staging_buf.
wait_staging_idle :: proc(ctx: ^Context) -> bool {
	if ctx.timeline_val > 0 {
		return wait_timeline_host(ctx, ctx.timeline_val)
	}
	return true
}

// Submit a batch of staging->VRAM DMA copies in ONE transfer command buffer signaling timeline_sem.
// Caller must acquire slot via acquire_staging_slot(ctx) (or wait_staging_idle when slot_idx < 0).
submit_staging_batch_async :: proc(ctx: ^Context, ops: []Staging_Copy_Op, slot_idx: int = -1) -> (signal_val: u64, ok: bool) {
	if len(ops) == 0 do return ctx.timeline_val, true
	tcmd := ctx.transfer_cmds[slot_idx] if (slot_idx >= 0 && slot_idx < STAGING_SLOTS) else ctx.transfer_cmd
	if !vk_check(vk.ResetCommandBuffer(tcmd, {}), "ResetCommandBuffer(batch_up)") do return 0, false
	begin := vk.CommandBufferBeginInfo {
		sType = .COMMAND_BUFFER_BEGIN_INFO,
		flags = {.ONE_TIME_SUBMIT},
	}
	if !vk_check(vk.BeginCommandBuffer(tcmd, &begin), "BeginCommandBuffer(batch_up)") do return 0, false

	// Group consecutive ops targeting the same VkBuffer into one vkCmdCopyBuffer call
	regions := make([dynamic]vk.BufferCopy, 0, len(ops), context.temp_allocator)
	i := 0
	for i < len(ops) {
		target_buf := ops[i].dst_buf
		clear(&regions)
		for i < len(ops) && ops[i].dst_buf == target_buf {
			append(&regions, vk.BufferCopy {
				srcOffset = ops[i].src_offset,
				dstOffset = ops[i].dst_offset,
				size      = ops[i].size,
			})
			i += 1
		}
		vk.CmdCopyBuffer(tcmd, ctx.staging_buf.handle, target_buf, u32(len(regions)), raw_data(regions))
	}

	if !vk_check(vk.EndCommandBuffer(tcmd), "EndCommandBuffer(batch_up)") do return 0, false

	ctx.timeline_val += 1
	sig := ctx.timeline_val
	if slot_idx >= 0 && slot_idx < STAGING_SLOTS {
		ctx.staging_slot_tl[slot_idx] = sig
	}

	tl_info := vk.TimelineSemaphoreSubmitInfo {
		sType                     = .TIMELINE_SEMAPHORE_SUBMIT_INFO,
		signalSemaphoreValueCount = 1,
		pSignalSemaphoreValues    = &sig,
	}
	submit := vk.SubmitInfo {
		sType                = .SUBMIT_INFO,
		pNext                = &tl_info,
		commandBufferCount   = 1,
		pCommandBuffers      = &tcmd,
		signalSemaphoreCount = 1,
		pSignalSemaphores    = &ctx.timeline_sem,
	}
	if !vk_check(vk.QueueSubmit(ctx.transfer_queue, 1, &submit, 0), "QueueSubmit(batch_up)") {
		return 0, false
	}
	return sig, true
}

wait_timeline_host :: proc(ctx: ^Context, value: u64) -> bool {
	if value == 0 do return true
	val := value
	wait_info := vk.SemaphoreWaitInfo {
		sType          = .SEMAPHORE_WAIT_INFO,
		semaphoreCount = 1,
		pSemaphores    = &ctx.timeline_sem,
		pValues        = &val,
	}
	return vk_check(vk.WaitSemaphores(ctx.device, &wait_info, max(u64)), "vkWaitSemaphores")
}

zero_buffer :: proc(ctx: ^Context, dst: Buffer_Slice) -> bool {
	if !vk_check(vk.ResetCommandBuffer(ctx.compute_cmd, {}), "ResetCommandBuffer(zero)") do return false
	begin := vk.CommandBufferBeginInfo {
		sType = .COMMAND_BUFFER_BEGIN_INFO,
		flags = {.ONE_TIME_SUBMIT},
	}
	if !vk_check(vk.BeginCommandBuffer(ctx.compute_cmd, &begin), "BeginCommandBuffer(zero)") do return false
	vk.CmdFillBuffer(ctx.compute_cmd, dst.buf, dst.offset, dst.range, 0)
	if !vk_check(vk.EndCommandBuffer(ctx.compute_cmd), "EndCommandBuffer(zero)") do return false
	return submit_and_wait_compute(ctx)
}
