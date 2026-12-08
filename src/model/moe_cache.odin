package chud_model

import "core:fmt"
import "core:math"
import "core:mem"
import "core:time"
import vk "vendor:vulkan"

import "../cpu"
import "../quant"
import cvk "../vk"

Expert_Key :: struct {
	layer_idx: u16,
	expert_id: u16,
}

Expert_RAM_Desc :: struct {
	gate_ptr:   rawptr,
	up_ptr:     rawptr,
	down_ptr:   rawptr,
	gate_fmt:   quant.Quant_Format,
	up_fmt:     quant.Quant_Format,
	down_fmt:   quant.Quant_Format,
	gate_bytes: u64,
	up_bytes:   u64,
	down_bytes: u64,
}

Cache_Slot :: struct {
	key:            Expert_Key,
	valid:          bool,
	lru_prev:       int,
	lru_next:       int,
	gate_slice:     cvk.Buffer_Slice,
	up_slice:       cvk.Buffer_Slice,
	down_slice:     cvk.Buffer_Slice,
	gate_fmt:       quant.Quant_Format,
	up_fmt:         quant.Quant_Format,
	down_fmt:       quant.Quant_Format,
	ready_timeline: u64,
}

MoE_Cache_Stats :: struct {
	total_routed:      u64,
	gpu_hits:          u64,
	cpu_misses:        u64,
	promotions:        u64,
	evictions:         u64,
	gpu_time_us:       f64,
	cpu_time_us:       f64,
	overlap_wall_us:   f64,
	rebar_merge_us:    f64,
}

MAX_BATCH_EXPS :: 16

MoE_Cache :: struct {
	d_model:           u32,
	d_ff:              u32,
	max_gate_bytes:    vk.DeviceSize,
	max_up_bytes:      vk.DeviceSize,
	max_down_bytes:    vk.DeviceSize,
	slot_bytes:        vk.DeviceSize,
	num_slots:         int,
	promote_threshold: u8,

	slab_alloc:        cvk.Slab_Allocator,
	slots:             []Cache_Slot,
	lookup:            map[Expert_Key]int,
	freq:              map[Expert_Key]u8,
	lru_head:          int,
	lru_tail:          int,
	free_cursor:       int,

	// Batched scratch buffers for concurrent GPU expert execution (up to 16 active experts)
	tmp_gate:          cvk.Buffer, // [MAX_BATCH_EXPS * d_ff]
	tmp_up:            cvk.Buffer, // [MAX_BATCH_EXPS * d_ff]
	tmp_act:           cvk.Buffer, // [MAX_BATCH_EXPS * d_ff]

	// Batched scratch buffers for 2-barrier CPU miss execution
	cpu_gate:          []f32, // [MAX_BATCH_EXPS * d_ff]
	cpu_up:            []f32, // [MAX_BATCH_EXPS * d_ff]
	cpu_act:           []f32, // [MAX_BATCH_EXPS * d_ff]
	cpu_partial:       []f32, // [d_model]
	promo_buf:         []u8,

	stats:             MoE_Cache_Stats,
}

@(private)
align256 :: proc(n: vk.DeviceSize) -> vk.DeviceSize {
	return (n + 255) & ~vk.DeviceSize(255)
}

moe_cache_init :: proc(
	ctx: ^cvk.Context,
	budget_mib: int,
	d_model, d_ff: u32,
	max_gate_bytes, max_up_bytes, max_down_bytes: u64,
	promote_threshold: u8 = 2,
) -> (mc: MoE_Cache, ok: bool) {
	mc.d_model = d_model
	mc.d_ff = d_ff
	mc.max_gate_bytes = align256(vk.DeviceSize(max_gate_bytes))
	mc.max_up_bytes = align256(vk.DeviceSize(max_up_bytes))
	mc.max_down_bytes = align256(vk.DeviceSize(max_down_bytes))
	mc.slot_bytes = mc.max_gate_bytes + mc.max_up_bytes + mc.max_down_bytes
	mc.promote_threshold = promote_threshold

	budget_bytes := vk.DeviceSize(budget_mib) * 1024 * 1024
	num_slots := int(budget_bytes / mc.slot_bytes)
	if num_slots < 8 {
		fmt.eprintf("[moe_cache ERROR] Budget %d MiB too small for slot size %d bytes\n", budget_mib, mc.slot_bytes)
		return mc, false
	}
	mc.num_slots = num_slots

	slab_sz := min(budget_bytes, vk.DeviceSize(512 * 1024 * 1024))
	mc.slab_alloc = cvk.slab_init(.VRAM_LOCAL, slab_sz)
	mc.slots = make([]Cache_Slot, num_slots)
	mc.lookup = make(map[Expert_Key]int, num_slots * 2)
	mc.freq = make(map[Expert_Key]u8, num_slots * 4)
	mc.lru_head = -1
	mc.lru_tail = -1

	for i in 0 ..< num_slots {
		full_sl, s_ok := cvk.slab_alloc(ctx, &mc.slab_alloc, mc.slot_bytes)
		if !s_ok {
			fmt.eprintf("[moe_cache ERROR] Failed to allocate VRAM slot %d/%d\n", i, num_slots)
			moe_cache_destroy(ctx, &mc)
			return mc, false
		}
		mc.slots[i] = Cache_Slot {
			lru_prev   = -1,
			lru_next   = -1,
			gate_slice = cvk.Buffer_Slice{buf = full_sl.buf, offset = full_sl.offset, range = mc.max_gate_bytes},
			up_slice   = cvk.Buffer_Slice{buf = full_sl.buf, offset = full_sl.offset + mc.max_gate_bytes, range = mc.max_up_bytes},
			down_slice = cvk.Buffer_Slice{buf = full_sl.buf, offset = full_sl.offset + mc.max_gate_bytes + mc.max_up_bytes, range = mc.max_down_bytes},
		}
	}

	b_ok: bool
	batch_ff_bytes := vk.DeviceSize(MAX_BATCH_EXPS * d_ff * size_of(f32))
	mc.tmp_gate, b_ok = cvk.create_buffer(ctx, batch_ff_bytes, .VRAM_LOCAL)
	if !b_ok { moe_cache_destroy(ctx, &mc); return mc, false }
	mc.tmp_up, b_ok = cvk.create_buffer(ctx, batch_ff_bytes, .VRAM_LOCAL)
	if !b_ok { moe_cache_destroy(ctx, &mc); return mc, false }
	mc.tmp_act, b_ok = cvk.create_buffer(ctx, batch_ff_bytes, .VRAM_LOCAL)
	if !b_ok { moe_cache_destroy(ctx, &mc); return mc, false }

	mc.cpu_gate = make([]f32, MAX_BATCH_EXPS * d_ff)
	mc.cpu_up = make([]f32, MAX_BATCH_EXPS * d_ff)
	mc.cpu_act = make([]f32, MAX_BATCH_EXPS * d_ff)
	mc.cpu_partial = make([]f32, d_model)
	mc.promo_buf = make([]u8, int(mc.slot_bytes))

	return mc, true
}

moe_cache_destroy :: proc(ctx: ^cvk.Context, mc: ^MoE_Cache) {
	cvk.destroy_buffer(ctx, &mc.tmp_gate)
	cvk.destroy_buffer(ctx, &mc.tmp_up)
	cvk.destroy_buffer(ctx, &mc.tmp_act)
	cvk.slab_destroy(ctx, &mc.slab_alloc)
	delete(mc.slots)
	delete(mc.lookup)
	delete(mc.freq)
	delete(mc.cpu_gate)
	delete(mc.cpu_up)
	delete(mc.cpu_act)
	delete(mc.cpu_partial)
	delete(mc.promo_buf)
}

@(private)
lru_detach :: proc(mc: ^MoE_Cache, idx: int) {
	s := &mc.slots[idx]
	if s.lru_prev != -1 {
		mc.slots[s.lru_prev].lru_next = s.lru_next
	} else if mc.lru_head == idx {
		mc.lru_head = s.lru_next
	}
	if s.lru_next != -1 {
		mc.slots[s.lru_next].lru_prev = s.lru_prev
	} else if mc.lru_tail == idx {
		mc.lru_tail = s.lru_prev
	}
	s.lru_prev = -1
	s.lru_next = -1
}

@(private)
lru_push_front :: proc(mc: ^MoE_Cache, idx: int) {
	s := &mc.slots[idx]
	s.lru_prev = -1
	s.lru_next = mc.lru_head
	if mc.lru_head != -1 {
		mc.slots[mc.lru_head].lru_prev = idx
	}
	mc.lru_head = idx
	if mc.lru_tail == -1 {
		mc.lru_tail = idx
	}
}

@(private)
lru_touch :: proc(mc: ^MoE_Cache, idx: int) {
	if mc.lru_head == idx do return
	lru_detach(mc, idx)
	lru_push_front(mc, idx)
}

@(private)
promote_expert_async :: proc(mc: ^MoE_Cache, ctx: ^cvk.Context, key: Expert_Key, desc: Expert_RAM_Desc, non_blocking := true) -> (promoted: bool, ok: bool) {
	if _, exists := mc.lookup[key]; exists do return false, true
	if non_blocking && ctx.timeline_val > 0 && !cvk.is_timeline_complete(ctx, ctx.timeline_val) {
		return false, true
	}

	slot_idx: int
	if mc.free_cursor < mc.num_slots {
		slot_idx = mc.free_cursor
		mc.free_cursor += 1
	} else {
		// Evict LRU tail
		slot_idx = mc.lru_tail
		old_key := mc.slots[slot_idx].key
		delete_key(&mc.lookup, old_key)
		lru_detach(mc, slot_idx)
		mc.stats.evictions += 1
	}

	// Pack (gate, up, down) contiguously into promo_buf for a single DMA copy
	mem.copy(&mc.promo_buf[0], desc.gate_ptr, int(desc.gate_bytes))
	mem.copy(&mc.promo_buf[mc.max_gate_bytes], desc.up_ptr, int(desc.up_bytes))
	mem.copy(&mc.promo_buf[mc.max_gate_bytes + mc.max_up_bytes], desc.down_ptr, int(desc.down_bytes))

	dst_full := cvk.Buffer_Slice {
		buf    = mc.slots[slot_idx].gate_slice.buf,
		offset = mc.slots[slot_idx].gate_slice.offset,
		range  = mc.slot_bytes,
	}
	sig_val, up_ok := cvk.upload_async_timeline(ctx, dst_full, raw_data(mc.promo_buf), mc.slot_bytes)
	if !up_ok do return false, false

	s := &mc.slots[slot_idx]
	s.key = key
	s.valid = true
	s.gate_fmt = desc.gate_fmt
	s.up_fmt = desc.up_fmt
	s.down_fmt = desc.down_fmt
	s.gate_slice.range = vk.DeviceSize(desc.gate_bytes)
	s.up_slice.range = vk.DeviceSize(desc.up_bytes)
	s.down_slice.range = vk.DeviceSize(desc.down_bytes)
	s.ready_timeline = sig_val

	mc.lookup[key] = slot_idx
	lru_push_front(mc, slot_idx)
	mc.stats.promotions += 1
	return true, true
}

@(private)
CPU_Miss_Job :: struct {
	mc:          ^MoE_Cache,
	x_cpu:       []f32,
	ram_experts: []Expert_RAM_Desc,
	miss_ids:    [16]u16,
	miss_wts:    [16]f32,
	n_misses:    int,
}

@(private)
cpu_miss_gate_up_worker :: proc(ctx_raw: rawptr, start, end: int) {
	j := cast(^CPU_Miss_Job)ctx_raw
	d_ff := int(j.mc.d_ff)
	d_model := int(j.mc.d_model)
	cur := start
	for cur < end {
		m_i := cur / d_ff
		r0 := cur % d_ff
		r1 := min(d_ff, r0 + (end - cur))
		desc := j.ram_experts[j.miss_ids[m_i]]
		g_sl := j.mc.cpu_gate[m_i * d_ff : (m_i + 1) * d_ff]
		u_sl := j.mc.cpu_up[m_i * d_ff : (m_i + 1) * d_ff]
		a_sl := j.mc.cpu_act[m_i * d_ff : (m_i + 1) * d_ff]
		quant.avx2_gemv_row_range(desc.gate_fmt, desc.gate_ptr, j.x_cpu, g_sl, r0, r1, d_model, 1.0, false)
		quant.avx2_gemv_row_range(desc.up_fmt,   desc.up_ptr,   j.x_cpu, u_sl, r0, r1, d_model, 1.0, false)
		for r in r0 ..< r1 {
			gv := g_sl[r]
			a_sl[r] = (gv / (1.0 + math.exp(-gv))) * u_sl[r]
		}
		cur += (r1 - r0)
	}
}

@(private)
cpu_miss_down_worker :: proc(ctx_raw: rawptr, start, end: int) {
	j := cast(^CPU_Miss_Job)ctx_raw
	d_ff := int(j.mc.d_ff)
	for m_i in 0 ..< j.n_misses {
		desc := j.ram_experts[j.miss_ids[m_i]]
		a_sl := j.mc.cpu_act[m_i * d_ff : (m_i + 1) * d_ff]
		quant.avx2_gemv_row_range(desc.down_fmt, desc.down_ptr, a_sl, j.mc.cpu_partial, start, end, d_ff, j.miss_wts[m_i], m_i > 0)
	}
}

Shared_Expert_GPU :: struct {
	enabled: bool,
	gate:    quant.Tensor_View,
	up:      quant.Tensor_View,
	down:    quant.Tensor_View,
	scale:   f32,
}

// Execute top-K routed MoE experts + optional GPU shared expert for one layer with true GPU-hit / CPU-miss concurrency.
// If `fuse_rebar_out` is true, skips the separate add_residual dispatch and returns `rebar_partial` + `has_cpu_miss`
// so the caller can fuse the ReBAR partial sum directly into `hc_combine`!
moe_forward_layer_ext :: proc(
	mc: ^MoE_Cache,
	ctx: ^cvk.Context,
	qb: ^quant.Quant_Backend,
	pool: ^cpu.Thread_Pool,
	layer_idx: u16,
	x_gpu: cvk.Buffer_Slice,
	x_cpu: []f32,
	y_gpu: cvk.Buffer_Slice,
	expert_ids: []u16,
	expert_weights: []f32,
	ram_experts: []Expert_RAM_Desc,
	shexp: Shared_Expert_GPU,
	add_to_y := false,
	fuse_rebar_out := false,
	max_promotions := 2,
) -> (rebar_partial: cvk.Buffer_Slice, has_cpu_miss: bool, ok: bool) {
	t_start := time.now()

	Hit_Item :: struct {
		slot_idx: int,
		weight:   f32,
	}
	Miss_Item :: struct {
		expert_id: u16,
		weight:    f32,
	}

	hits: [16]Hit_Item
	misses: [16]Miss_Item
	n_hits := 0
	n_misses := 0
	max_wait_tl: u64 = 0

	for i in 0 ..< len(expert_ids) {
		eid := expert_ids[i]
		w := expert_weights[i]
		key := Expert_Key{layer_idx = layer_idx, expert_id = eid}
		mc.stats.total_routed += 1
		if slot_idx, found := mc.lookup[key]; found && mc.slots[slot_idx].valid {
			lru_touch(mc, slot_idx)
			hits[n_hits] = Hit_Item{slot_idx = slot_idx, weight = w}
			n_hits += 1
			mc.stats.gpu_hits += 1
			if mc.slots[slot_idx].ready_timeline > max_wait_tl {
				max_wait_tl = mc.slots[slot_idx].ready_timeline
			}
		} else {
			misses[n_misses] = Miss_Item{expert_id = eid, weight = w}
			n_misses += 1
			mc.stats.cpu_misses += 1
		}
	}

	// 1. Record & asynchronously submit shared_expert + GPU hit experts (runs while CPU evaluates misses!)
	t_gpu_sub := time.now()
	cvk.reset_descriptor_pool(ctx)
	cmd, c_ok := cvk.begin_compute(ctx)
	if !c_ok do return rebar_partial, false, false

	y_initialized := add_to_y
	if !y_initialized && !shexp.enabled && n_hits == 0 {
		vk.CmdFillBuffer(cmd, y_gpu.buf, y_gpu.offset, y_gpu.range, 0)
		cvk.cmd_compute_barrier(cmd)
		y_initialized = true
	}

	swiglu_pipe, sw_ok := cvk.get_pipeline(ctx, "swiglu", 3, size_of(u32), true)
	if !sw_ok do return rebar_partial, false, false
	add_pipe, ad_ok := cvk.get_pipeline(ctx, "add_residual", 3, 2 * size_of(u32), true)
	if !ad_ok do return rebar_partial, false, false

	// Batched GPU execution: ALL gate + up projections in parallel -> 1 barrier -> 1 swiglu -> 1 barrier -> down projections!
	ff_stride := vk.DeviceSize(mc.d_ff * size_of(f32))
	n_gpu_exps := n_hits + (1 if shexp.enabled else 0)
	if n_gpu_exps > 0 {
		exp_idx := 0
		if shexp.enabled {
			g_sl := cvk.buffer_sub_slice(&mc.tmp_gate, vk.DeviceSize(exp_idx) * ff_stride, ff_stride)
			u_sl := cvk.buffer_sub_slice(&mc.tmp_up,   vk.DeviceSize(exp_idx) * ff_stride, ff_stride)
			if !quant.gpu_gemv(qb, ctx, cmd, shexp.gate, x_gpu, g_sl, 1, 1.0, false) do return rebar_partial, false, false
			if !quant.gpu_gemv(qb, ctx, cmd, shexp.up,   x_gpu, u_sl, 1, 1.0, false) do return rebar_partial, false, false
			exp_idx += 1
		}
		for h_i in 0 ..< n_hits {
			slot := &mc.slots[hits[h_i].slot_idx]
			w_gate := quant.Tensor_View{format = slot.gate_fmt, slice = slot.gate_slice, rows = mc.d_ff, cols = mc.d_model}
			w_up   := quant.Tensor_View{format = slot.up_fmt,   slice = slot.up_slice,   rows = mc.d_ff, cols = mc.d_model}
			g_sl := cvk.buffer_sub_slice(&mc.tmp_gate, vk.DeviceSize(exp_idx) * ff_stride, ff_stride)
			u_sl := cvk.buffer_sub_slice(&mc.tmp_up,   vk.DeviceSize(exp_idx) * ff_stride, ff_stride)
			if !quant.gpu_gemv(qb, ctx, cmd, w_gate, x_gpu, g_sl, 1, 1.0, false) do return rebar_partial, false, false
			if !quant.gpu_gemv(qb, ctx, cmd, w_up,   x_gpu, u_sl, 1, 1.0, false) do return rebar_partial, false, false
			exp_idx += 1
		}
		cvk.cmd_compute_barrier(cmd)

		total_ff := u32(n_gpu_exps) * mc.d_ff
		sw_bufs := [3]cvk.Buffer_Slice {
			cvk.buffer_sub_slice(&mc.tmp_gate, 0, vk.DeviceSize(total_ff * size_of(f32))),
			cvk.buffer_sub_slice(&mc.tmp_up,   0, vk.DeviceSize(total_ff * size_of(f32))),
			cvk.buffer_sub_slice(&mc.tmp_act,  0, vk.DeviceSize(total_ff * size_of(f32))),
		}
		if !cvk.cmd_dispatch(ctx, cmd, swiglu_pipe, sw_bufs[:], &total_ff, size_of(u32), (total_ff + 255) / 256) do return rebar_partial, false, false
		cvk.cmd_compute_barrier(cmd)

		exp_idx = 0
		if shexp.enabled {
			a_sl := cvk.buffer_sub_slice(&mc.tmp_act, vk.DeviceSize(exp_idx) * ff_stride, ff_stride)
			if !quant.gpu_gemv(qb, ctx, cmd, shexp.down, a_sl, y_gpu, 1, shexp.scale, y_initialized) do return rebar_partial, false, false
			cvk.cmd_compute_barrier(cmd)
			y_initialized = true
			exp_idx += 1
		}
		for h_i in 0 ..< n_hits {
			slot := &mc.slots[hits[h_i].slot_idx]
			w_down := quant.Tensor_View{format = slot.down_fmt, slice = slot.down_slice, rows = mc.d_model, cols = mc.d_ff}
			a_sl := cvk.buffer_sub_slice(&mc.tmp_act, vk.DeviceSize(exp_idx) * ff_stride, ff_stride)
			if !quant.gpu_gemv(qb, ctx, cmd, w_down, a_sl, y_gpu, 1, hits[h_i].weight, y_initialized) do return rebar_partial, false, false
			cvk.cmd_compute_barrier(cmd)
			y_initialized = true
			exp_idx += 1
		}
	}

	if !cvk.vk_check(vk.EndCommandBuffer(cmd), "EndCommandBuffer(moe_hits)") do return rebar_partial, false, false
	if !cvk.submit_compute_async(ctx, max_wait_tl) do return rebar_partial, false, false

	// 2. CONCURRENTLY evaluate ALL CPU cache-miss experts in just 2 thread-pool barriers!
	t_cpu_start := time.now()
	if n_misses > 0 {
		job := CPU_Miss_Job {
			mc          = mc,
			x_cpu       = x_cpu,
			ram_experts = ram_experts,
			n_misses    = n_misses,
		}
		for m_i in 0 ..< n_misses {
			job.miss_ids[m_i] = misses[m_i].expert_id
			job.miss_wts[m_i] = misses[m_i].weight
		}
		cpu.parallel_for(pool, n_misses * int(mc.d_ff), rawptr(&job), cpu_miss_gate_up_worker, min_chunk = 32)
		cpu.parallel_for(pool, int(mc.d_model), rawptr(&job), cpu_miss_down_worker, min_chunk = 64)
	}
	mc.stats.cpu_time_us += time.duration_microseconds(time.since(t_cpu_start))

	// 3. Wait for GPU hit batch to finish
	if !cvk.wait_compute(ctx) do return rebar_partial, false, false
	mc.stats.gpu_time_us += time.duration_microseconds(time.since(t_gpu_sub))

	// 4. Write CPU miss partial sum directly to ReBAR VRAM (zero staging copy!)
	if n_misses > 0 {
		t_merge := time.now()
		rebar_partial = cvk.rebar_write(ctx, raw_data(mc.cpu_partial), vk.DeviceSize(mc.d_model * size_of(f32)))
		has_cpu_miss = true
		if !fuse_rebar_out {
			cvk.reset_descriptor_pool(ctx)
			cmd2, c2_ok := cvk.begin_compute(ctx)
			if !c2_ok do return rebar_partial, true, false
			Add_Push :: struct { n: u32, scale: f32 }
			ap := Add_Push{n = mc.d_model, scale = 1.0}
			add_bufs := [3]cvk.Buffer_Slice{y_gpu, rebar_partial, y_gpu}
			if !cvk.cmd_dispatch(ctx, cmd2, add_pipe, add_bufs[:], &ap, size_of(Add_Push), (mc.d_model + 255) / 256) do return rebar_partial, true, false
			if !cvk.end_and_submit_compute(ctx) do return rebar_partial, true, false
		}
		mc.stats.rebar_merge_us += time.duration_microseconds(time.since(t_merge))
	}

	// 5. Frequency-gated NON-BLOCKING async LRU promotion of hot misses on the Transfer Queue (zero PCIe stall!)
	promoted := 0
	for m_i in 0 ..< n_misses {
		eid := misses[m_i].expert_id
		key := Expert_Key{layer_idx = layer_idx, expert_id = eid}
		cnt := mc.freq[key]
		if cnt < 255 {
			cnt += 1
			mc.freq[key] = cnt
		}
		if cnt >= mc.promote_threshold && promoted < max_promotions {
			did_promo, p_ok := promote_expert_async(mc, ctx, key, ram_experts[eid], non_blocking = true)
			if !p_ok do return rebar_partial, has_cpu_miss, false
			if did_promo {
				promoted += 1
			} else {
				break // Transfer Queue busy; skip blocking and promote next layer!
			}
		}
	}

	mc.stats.overlap_wall_us += time.duration_microseconds(time.since(t_start))
	return rebar_partial, has_cpu_miss, true
}

// Backwards-compatible wrapper for MoE stress test.
moe_forward_layer :: proc(
	mc: ^MoE_Cache,
	ctx: ^cvk.Context,
	qb: ^quant.Quant_Backend,
	pool: ^cpu.Thread_Pool,
	layer_idx: u16,
	x_gpu: cvk.Buffer_Slice,
	x_cpu: []f32,
	y_gpu: cvk.Buffer_Slice,
	expert_ids: []u16,
	expert_weights: []f32,
	ram_experts: []Expert_RAM_Desc,
	add_to_y := false,
	max_promotions := 2,
) -> bool {
	_, _, ok := moe_forward_layer_ext(
		mc, ctx, qb, pool, layer_idx, x_gpu, x_cpu, y_gpu,
		expert_ids, expert_weights, ram_experts, Shared_Expert_GPU{},
		add_to_y = add_to_y, fuse_rebar_out = false, max_promotions = max_promotions,
	)
	return ok
}
