package chud_vk

import "core:fmt"
import "core:os"
import "core:strings"
import vk "vendor:vulkan"

Compute_Pipeline :: struct {
	pipeline:      vk.Pipeline,
	layout:        vk.PipelineLayout,
	desc_layout:   vk.DescriptorSetLayout,
	num_bindings:  u32,
	push_size:     u32,
	wave32_locked: bool,
	name:          string, // shader name (set by get_pipeline; used by the dispatch profiler)
}

create_compute_pipeline :: proc(
	ctx: ^Context,
	spv_path: string,
	num_bindings: u32,
	push_size: u32,
	lock_wave32 := true,
) -> (p: Compute_Pipeline, ok: bool) {
	code_bytes, read_err := os.read_entire_file(spv_path, context.allocator)
	if read_err != nil {
		fmt.eprintf("[vk ERROR] Failed to read SPIR-V file '%s': %v\n", spv_path, read_err)
		return p, false
	}
	defer delete(code_bytes)

	if len(code_bytes) == 0 || (len(code_bytes) % 4) != 0 {
		fmt.eprintf("[vk ERROR] Invalid SPIR-V size (%d bytes) in '%s'\n", len(code_bytes), spv_path)
		return p, false
	}

	sm_ci := vk.ShaderModuleCreateInfo {
		sType    = .SHADER_MODULE_CREATE_INFO,
		codeSize = len(code_bytes),
		pCode    = cast([^]u32)raw_data(code_bytes),
	}
	shader_mod: vk.ShaderModule
	if !vk_check(vk.CreateShaderModule(ctx.device, &sm_ci, nil, &shader_mod), "CreateShaderModule") {
		return p, false
	}
	defer vk.DestroyShaderModule(ctx.device, shader_mod, nil)

	bindings := make([]vk.DescriptorSetLayoutBinding, num_bindings)
	defer delete(bindings)
	for i in u32(0) ..< num_bindings {
		bindings[i] = vk.DescriptorSetLayoutBinding {
			binding         = i,
			descriptorType  = .STORAGE_BUFFER,
			descriptorCount = 1,
			stageFlags      = {.COMPUTE},
		}
	}

	dsl_ci := vk.DescriptorSetLayoutCreateInfo {
		sType        = .DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		bindingCount = num_bindings,
		pBindings    = raw_data(bindings) if num_bindings > 0 else nil,
	}
	if !vk_check(vk.CreateDescriptorSetLayout(ctx.device, &dsl_ci, nil, &p.desc_layout), "CreateDescriptorSetLayout") {
		return p, false
	}

	pc_range := vk.PushConstantRange {
		stageFlags = {.COMPUTE},
		offset     = 0,
		size       = push_size,
	}
	pl_ci := vk.PipelineLayoutCreateInfo {
		sType                  = .PIPELINE_LAYOUT_CREATE_INFO,
		setLayoutCount         = 1,
		pSetLayouts            = &p.desc_layout,
		pushConstantRangeCount = 1 if push_size > 0 else 0,
		pPushConstantRanges    = &pc_range if push_size > 0 else nil,
	}
	if !vk_check(vk.CreatePipelineLayout(ctx.device, &pl_ci, nil, &p.layout), "CreatePipelineLayout") {
		vk.DestroyDescriptorSetLayout(ctx.device, p.desc_layout, nil)
		return p, false
	}

	req_sg := vk.PipelineShaderStageRequiredSubgroupSizeCreateInfo {
		sType                = .PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
		requiredSubgroupSize = 32,
	}
	stage_ci := vk.PipelineShaderStageCreateInfo {
		sType  = .PIPELINE_SHADER_STAGE_CREATE_INFO,
		stage  = {.COMPUTE},
		module = shader_mod,
		pName  = "main",
	}
	if lock_wave32 && ctx.wave32_supported {
		stage_ci.pNext = &req_sg
		stage_ci.flags = {.REQUIRE_FULL_SUBGROUPS}
		p.wave32_locked = true
	}

	cp_ci := vk.ComputePipelineCreateInfo {
		sType  = .COMPUTE_PIPELINE_CREATE_INFO,
		stage  = stage_ci,
		layout = p.layout,
	}
	if !vk_check(vk.CreateComputePipelines(ctx.device, 0, 1, &cp_ci, nil, &p.pipeline), "CreateComputePipelines") {
		vk.DestroyPipelineLayout(ctx.device, p.layout, nil)
		vk.DestroyDescriptorSetLayout(ctx.device, p.desc_layout, nil)
		return p, false
	}

	p.num_bindings = num_bindings
	p.push_size = push_size
	return p, true
}

get_pipeline :: proc(
	ctx: ^Context,
	name: string,
	num_bindings: u32,
	push_size: u32,
	lock_wave32 := true,
) -> (p: Compute_Pipeline, ok: bool) {
	if existing, found := ctx.pipelines[name]; found {
		return existing, true
	}
	spv_path := fmt.tprintf("%s/%s.spv", ctx.shader_dir, name)
	// CHUD_PIPE_LOG=1: name each pipeline as it is compiled (pairs with RADV_DEBUG=shaderstats output order)
	if _, found := os.lookup_env("CHUD_PIPE_LOG", context.temp_allocator); found {
		fmt.eprintf("\nPIPELINE %s\n", name)
	}
	pipe, p_ok := create_compute_pipeline(ctx, spv_path, num_bindings, push_size, lock_wave32)
	if !p_ok {
		return p, false
	}
	key := strings.clone(name)
	pipe.name = key
	ctx.pipelines[key] = pipe
	return pipe, true
}

destroy_pipeline :: proc(ctx: ^Context, p: ^Compute_Pipeline) {
	if p.pipeline != 0 do vk.DestroyPipeline(ctx.device, p.pipeline, nil)
	if p.layout != 0 do vk.DestroyPipelineLayout(ctx.device, p.layout, nil)
	if p.desc_layout != 0 do vk.DestroyDescriptorSetLayout(ctx.device, p.desc_layout, nil)
	p.pipeline = 0
	p.layout = 0
	p.desc_layout = 0
}

// Allocate descriptor set from ctx.desc_pool, bind storage buffer slices, push constants, and dispatch.
cmd_dispatch :: proc(
	ctx: ^Context,
	cmd: vk.CommandBuffer,
	pipe: Compute_Pipeline,
	buffers: []Buffer_Slice,
	push_data: rawptr,
	push_size: u32,
	gx: u32,
	gy: u32 = 1,
	gz: u32 = 1,
) -> bool {
	assert(u32(len(buffers)) == pipe.num_bindings)

	ds_layout := pipe.desc_layout
	ds_ai := vk.DescriptorSetAllocateInfo {
		sType              = .DESCRIPTOR_SET_ALLOCATE_INFO,
		descriptorPool     = ctx.desc_pool,
		descriptorSetCount = 1,
		pSetLayouts        = &ds_layout,
	}
	ds: vk.DescriptorSet
	if !vk_check(vk.AllocateDescriptorSets(ctx.device, &ds_ai, &ds), "AllocateDescriptorSets") {
		return false
	}

	buf_infos: [16]vk.DescriptorBufferInfo
	writes: [16]vk.WriteDescriptorSet
	assert(len(buffers) <= 16)
	for i in 0 ..< len(buffers) {
		buf_infos[i] = vk.DescriptorBufferInfo {
			buffer = buffers[i].buf,
			offset = buffers[i].offset,
			range  = buffers[i].range,
		}
		writes[i] = vk.WriteDescriptorSet {
			sType           = .WRITE_DESCRIPTOR_SET,
			dstSet          = ds,
			dstBinding      = u32(i),
			descriptorCount = 1,
			descriptorType  = .STORAGE_BUFFER,
			pBufferInfo     = &buf_infos[i],
		}
	}
	vk.UpdateDescriptorSets(ctx.device, u32(len(buffers)), &writes[0], 0, nil)

	vk.CmdBindPipeline(cmd, .COMPUTE, pipe.pipeline)
	vk.CmdBindDescriptorSets(cmd, .COMPUTE, pipe.layout, 0, 1, &ds, 0, nil)
	if push_size > 0 && push_data != nil {
		vk.CmdPushConstants(cmd, pipe.layout, {.COMPUTE}, 0, push_size, push_data)
	}
	vk.CmdDispatch(cmd, gx, gy, gz)
	dprof_after_dispatch(ctx, cmd, pipe.name, gx, gy, gz)
	return true
}

// cmd_dispatch with the workgroup counts read on the GPU from `args` (VkDispatchIndirectCommand: 3 x u32).
cmd_dispatch_indirect :: proc(
	ctx: ^Context,
	cmd: vk.CommandBuffer,
	pipe: Compute_Pipeline,
	buffers: []Buffer_Slice,
	push_data: rawptr,
	push_size: u32,
	args: Buffer_Slice,
) -> bool {
	assert(u32(len(buffers)) == pipe.num_bindings)
	ds_layout := pipe.desc_layout
	ds_ai := vk.DescriptorSetAllocateInfo {
		sType              = .DESCRIPTOR_SET_ALLOCATE_INFO,
		descriptorPool     = ctx.desc_pool,
		descriptorSetCount = 1,
		pSetLayouts        = &ds_layout,
	}
	ds: vk.DescriptorSet
	if !vk_check(vk.AllocateDescriptorSets(ctx.device, &ds_ai, &ds), "AllocateDescriptorSets(indirect)") {
		return false
	}
	buf_infos: [16]vk.DescriptorBufferInfo
	writes: [16]vk.WriteDescriptorSet
	for i in 0 ..< len(buffers) {
		buf_infos[i] = vk.DescriptorBufferInfo{buffer = buffers[i].buf, offset = buffers[i].offset, range = buffers[i].range}
		writes[i] = vk.WriteDescriptorSet {
			sType           = .WRITE_DESCRIPTOR_SET,
			dstSet          = ds,
			dstBinding      = u32(i),
			descriptorCount = 1,
			descriptorType  = .STORAGE_BUFFER,
			pBufferInfo     = &buf_infos[i],
		}
	}
	vk.UpdateDescriptorSets(ctx.device, u32(len(buffers)), &writes[0], 0, nil)
	vk.CmdBindPipeline(cmd, .COMPUTE, pipe.pipeline)
	vk.CmdBindDescriptorSets(cmd, .COMPUTE, pipe.layout, 0, 1, &ds, 0, nil)
	if push_size > 0 && push_data != nil {
		vk.CmdPushConstants(cmd, pipe.layout, {.COMPUTE}, 0, push_size, push_data)
	}
	vk.CmdDispatchIndirect(cmd, args.buf, args.offset)
	dprof_after_dispatch(ctx, cmd, pipe.name, 0, 0, 0)
	return true
}

// Barrier that also makes compute-shader writes visible to indirect-dispatch argument reads.
cmd_compute_indirect_barrier :: proc(cmd: vk.CommandBuffer) {
	mb := vk.MemoryBarrier2 {
		sType         = .MEMORY_BARRIER_2,
		srcStageMask  = {.COMPUTE_SHADER, .TRANSFER},
		srcAccessMask = {.SHADER_WRITE, .TRANSFER_WRITE},
		dstStageMask  = {.COMPUTE_SHADER, .TRANSFER, .DRAW_INDIRECT},
		dstAccessMask = {.SHADER_READ, .SHADER_WRITE, .TRANSFER_READ, .INDIRECT_COMMAND_READ},
	}
	dep := vk.DependencyInfo{sType = .DEPENDENCY_INFO, memoryBarrierCount = 1, pMemoryBarriers = &mb}
	vk.CmdPipelineBarrier2(cmd, &dep)
}

// Begin the next ping-pong aux command buffer; also makes its descriptor pool the active one.
begin_aux :: proc(ctx: ^Context) -> (vk.CommandBuffer, bool) {
	ctx.aux_idx ~= 1
	i := ctx.aux_idx
	vk.ResetDescriptorPool(ctx.device, ctx.aux_pools[i], {})
	ctx.desc_pool = ctx.aux_pools[i]
	if !vk_check(vk.ResetCommandBuffer(ctx.aux_cmds[i], {}), "ResetCommandBuffer(aux)") do return nil, false
	begin := vk.CommandBufferBeginInfo{sType = .COMMAND_BUFFER_BEGIN_INFO, flags = {.ONE_TIME_SUBMIT}}
	if !vk_check(vk.BeginCommandBuffer(ctx.aux_cmds[i], &begin), "BeginCommandBuffer(aux)") do return nil, false
	return ctx.aux_cmds[i], true
}

// Ends compute_cmd and the current aux cmd and submits them back to back in one vkQueueSubmit: compute_cmd
// signals route_sem = returned value when it completes (the aux cmd keeps running). No fence.
end_and_submit_compute_with_aux :: proc(ctx: ^Context, aux: vk.CommandBuffer) -> (route_val: u64, ok: bool) {
	if !vk_check(vk.EndCommandBuffer(aux), "EndCommandBuffer(aux)") do return 0, false
	if !vk_check(vk.EndCommandBuffer(ctx.compute_cmd), "EndCommandBuffer(compute)") do return 0, false
	ctx.route_val += 1
	sig := ctx.route_val
	tl_info := vk.TimelineSemaphoreSubmitInfo {
		sType                     = .TIMELINE_SEMAPHORE_SUBMIT_INFO,
		signalSemaphoreValueCount = 1,
		pSignalSemaphoreValues    = &sig,
	}
	c0 := ctx.compute_cmd
	c1 := aux
	submits := [2]vk.SubmitInfo {
		{
			sType                = .SUBMIT_INFO,
			pNext                = &tl_info,
			commandBufferCount   = 1,
			pCommandBuffers      = &c0,
			signalSemaphoreCount = 1,
			pSignalSemaphores    = &ctx.route_sem,
		},
		{sType = .SUBMIT_INFO, commandBufferCount = 1, pCommandBuffers = &c1},
	}
	// Two separate submits: within one vkQueueSubmit RADV signals route_sem only after the whole call's work.
	if !vk_check(vk.QueueSubmit(ctx.compute_queue, 1, &submits[0], 0), "QueueSubmit(compute)") do return 0, false
	if !vk_check(vk.QueueSubmit(ctx.compute_queue, 1, &submits[1], 0), "QueueSubmit(aux)") do return 0, false
	return sig, true
}

// Wait (spinning first, see wait_fence_spin) until route_sem reaches `value`.
wait_route :: proc(ctx: ^Context, value: u64) -> bool {
	if spin_wait_enabled() {
		for _ in 0 ..< 20000 {
			cur: u64
			r := vk.GetSemaphoreCounterValue(ctx.device, ctx.route_sem, &cur)
			if r != .SUCCESS do return vk_check(r, "GetSemaphoreCounterValue(route)")
			if cur >= value do return true
		}
	}
	val := value
	wi := vk.SemaphoreWaitInfo{sType = .SEMAPHORE_WAIT_INFO, semaphoreCount = 1, pSemaphores = &ctx.route_sem, pValues = &val}
	return vk_check(vk.WaitSemaphores(ctx.device, &wi, max(u64)), "vkWaitSemaphores(route)")
}

// Full compute-to-compute memory barrier (Synchronization2).
cmd_compute_barrier :: proc(cmd: vk.CommandBuffer) {
	mb := vk.MemoryBarrier2 {
		sType         = .MEMORY_BARRIER_2,
		srcStageMask  = {.COMPUTE_SHADER, .TRANSFER},
		srcAccessMask = {.SHADER_WRITE, .TRANSFER_WRITE},
		dstStageMask  = {.COMPUTE_SHADER, .TRANSFER},
		dstAccessMask = {.SHADER_READ, .SHADER_WRITE, .TRANSFER_READ},
	}
	dep := vk.DependencyInfo {
		sType              = .DEPENDENCY_INFO,
		memoryBarrierCount = 1,
		pMemoryBarriers    = &mb,
	}
	vk.CmdPipelineBarrier2(cmd, &dep)
}

begin_compute :: proc(ctx: ^Context) -> (vk.CommandBuffer, bool) {
	if !vk_check(vk.ResetCommandBuffer(ctx.compute_cmd, {}), "ResetCommandBuffer(compute)") {
		return nil, false
	}
	begin := vk.CommandBufferBeginInfo {
		sType = .COMMAND_BUFFER_BEGIN_INFO,
		flags = {.ONE_TIME_SUBMIT},
	}
	if !vk_check(vk.BeginCommandBuffer(ctx.compute_cmd, &begin), "BeginCommandBuffer(compute)") {
		return nil, false
	}
	return ctx.compute_cmd, true
}

begin_compute_moe :: proc(ctx: ^Context) -> (vk.CommandBuffer, bool) {
	if !vk_check(vk.ResetCommandBuffer(ctx.compute_cmd_moe, {}), "ResetCommandBuffer(compute_moe)") {
		return nil, false
	}
	begin := vk.CommandBufferBeginInfo {
		sType = .COMMAND_BUFFER_BEGIN_INFO,
		flags = {.ONE_TIME_SUBMIT},
	}
	if !vk_check(vk.BeginCommandBuffer(ctx.compute_cmd_moe, &begin), "BeginCommandBuffer(compute_moe)") {
		return nil, false
	}
	return ctx.compute_cmd_moe, true
}

begin_compute2 :: proc(ctx: ^Context) -> (vk.CommandBuffer, bool) {
	if !vk_check(vk.ResetCommandBuffer(ctx.compute_cmd2, {}), "ResetCommandBuffer(compute2)") {
		return nil, false
	}
	begin := vk.CommandBufferBeginInfo {
		sType = .COMMAND_BUFFER_BEGIN_INFO,
		flags = {.ONE_TIME_SUBMIT},
	}
	if !vk_check(vk.BeginCommandBuffer(ctx.compute_cmd2, &begin), "BeginCommandBuffer(compute2)") {
		return nil, false
	}
	return ctx.compute_cmd2, true
}

@(private)
submit_cmd_with_fence :: proc(ctx: ^Context, cmd: vk.CommandBuffer, fence: vk.Fence, wait_timeline_val: u64 = 0) -> bool {
	f := fence
	c := cmd
	if f != 0 {
		if !vk_check(vk.ResetFences(ctx.device, 1, &f), "ResetFences(compute)") {
			return false
		}
	}
	if wait_timeline_val > 0 && !is_timeline_complete(ctx, wait_timeline_val) {
		wait_val := wait_timeline_val
		wait_stage: vk.PipelineStageFlags = {.COMPUTE_SHADER}
		tl_info := vk.TimelineSemaphoreSubmitInfo {
			sType                   = .TIMELINE_SEMAPHORE_SUBMIT_INFO,
			waitSemaphoreValueCount = 1,
			pWaitSemaphoreValues    = &wait_val,
		}
		submit := vk.SubmitInfo {
			sType                = .SUBMIT_INFO,
			pNext                = &tl_info,
			waitSemaphoreCount   = 1,
			pWaitSemaphores      = &ctx.timeline_sem,
			pWaitDstStageMask    = &wait_stage,
			commandBufferCount   = 1,
			pCommandBuffers      = &c,
		}
		return vk_check(vk.QueueSubmit(ctx.compute_queue, 1, &submit, f), "QueueSubmit(compute+wait)")
	}
	submit := vk.SubmitInfo {
		sType              = .SUBMIT_INFO,
		commandBufferCount = 1,
		pCommandBuffers    = &c,
	}
	return vk_check(vk.QueueSubmit(ctx.compute_queue, 1, &submit, f), "QueueSubmit(compute)")
}

submit_compute_async :: proc(ctx: ^Context, wait_timeline_val: u64 = 0) -> bool {
	return submit_cmd_with_fence(ctx, ctx.compute_cmd, ctx.compute_fence, wait_timeline_val)
}

submit_compute_moe_async :: proc(ctx: ^Context, wait_timeline_val: u64 = 0, use_fence := true) -> bool {
	f: vk.Fence = ctx.compute_fence_moe if use_fence else 0
	return submit_cmd_with_fence(ctx, ctx.compute_cmd_moe, f, wait_timeline_val)
}

submit_compute2_async :: proc(ctx: ^Context, wait_timeline_val: u64 = 0, use_fence := true) -> bool {
	f: vk.Fence = ctx.compute_fence2 if use_fence else 0
	return submit_cmd_with_fence(ctx, ctx.compute_cmd2, f, wait_timeline_val)
}

// Spin on vkGetFenceStatus before blocking (the per-layer dense waits are on the decode critical path and a
// sleeping WaitForFences adds wake-up latency). Env CHUD_SPIN_WAIT=0 disables.
spin_wait_on: Maybe(bool)

spin_wait_enabled :: proc() -> bool {
	en, have := spin_wait_on.?
	if !have {
		v, found := os.lookup_env("CHUD_SPIN_WAIT", context.temp_allocator)
		en = !found || v != "0"
		spin_wait_on = en
		if !en do fmt.println("[vk] fence spin-wait disabled (CHUD_SPIN_WAIT=0)")
	}
	return en
}

wait_fence_spin :: proc(ctx: ^Context, f: ^vk.Fence, what: string) -> bool {
	if spin_wait_enabled() {
		for _ in 0 ..< 20000 { // ~bounded to a few ms, then fall back to a blocking wait
			r := vk.GetFenceStatus(ctx.device, f^)
			if r == .SUCCESS do return true
			if r != .NOT_READY do return vk_check(r, what)
		}
	}
	return vk_check(vk.WaitForFences(ctx.device, 1, f, true, max(u64)), what)
}

wait_compute :: proc(ctx: ^Context) -> bool {
	return wait_fence_spin(ctx, &ctx.compute_fence, "WaitForFences(compute)")
}

wait_compute_moe :: proc(ctx: ^Context) -> bool {
	return vk_check(vk.WaitForFences(ctx.device, 1, &ctx.compute_fence_moe, true, max(u64)), "WaitForFences(compute_moe)")
}

wait_compute_moe_both :: proc(ctx: ^Context) -> bool {
	fences := [2]vk.Fence{ctx.compute_fence_moe, ctx.compute_fence2}
	return vk_check(vk.WaitForFences(ctx.device, 2, &fences[0], true, max(u64)), "WaitForFences(compute_moe+2)")
}

submit_and_wait_compute :: proc(ctx: ^Context, wait_timeline_val: u64 = 0) -> bool {
	if !submit_compute_async(ctx, wait_timeline_val) do return false
	return wait_compute(ctx)
}

end_and_submit_compute :: proc(ctx: ^Context, wait_timeline_val: u64 = 0) -> bool {
	if !vk_check(vk.EndCommandBuffer(ctx.compute_cmd), "EndCommandBuffer(compute)") do return false
	return submit_and_wait_compute(ctx, wait_timeline_val)
}
