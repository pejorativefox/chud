package chud_model

import "core:fmt"
import "core:math"
import "core:mem"
import "core:os"
import "core:slice"
import "core:strconv"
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
	fetch_hits:        u64, // routed tokens served by an expert copied to VRAM on demand in the same call (not counted in gpu_hits)
	admit_rejects:     u64, // promotions skipped because the candidate was not hotter than the LRU victim
	gpu_time_us:       f64,
	cpu_time_us:       f64,
	overlap_wall_us:   f64,
	rebar_merge_us:    f64,
}

// moe_forward_prefill breakdown for small batches (2 <= B < 8, i.e. MTP verify)
MoE_SmallB_Prof :: struct {
	calls:        u64,
	direct_rebar: u64,  // calls whose promotions were direct ReBAR writes
	n_promo:      u64,
	n_hit_groups: u64,
	n_miss_grps:  u64,
	n_fused_disp: u64,  // fused dispatches per stage (one per slab x single/multi-token table)
	bucket_us:    f64,  // bucketing + lookup + promotion bookkeeping (excluding copies)
	promo_us:     f64,  // promotion memcpy (+ staging wait/submit)
	record_us:    f64,  // command recording + submit
	cpu_us:       f64,  // CPU miss compute + scatter
	wait_us:      f64,  // GPU wait after CPU work finished
	tail_us:      f64,  // post-wait (rebar write, freq promotion)
	// GPU timestamps of the MoE command buffer, split by whether the call waited on a promotion DMA.
	// Stages: 0 start->shexp done (incl. DMA wait), 1 gather+gate/up, 2 swiglu, 3 down, 4 scatter
	gpu_calls:    [2]u64,
	gpu_stage_us: [2][5]f64,
}

MAX_BATCH_EXPS :: 16
MAX_PREFILL_TOKENS :: 256
MAX_PREFILL_ASSIGNS :: MAX_PREFILL_TOKENS * 8 // 2048

MoE_Cache :: struct {
	d_model:           u32,
	d_ff:              u32,
	max_gate_bytes:    vk.DeviceSize,
	max_up_bytes:      vk.DeviceSize,
	max_down_bytes:    vk.DeviceSize,
	slot_bytes:        vk.DeviceSize,
	num_slots:         int,
	promote_threshold: u8,
	// Max misses per layer to pre-promote (and run on GPU) for small batches 2 <= B < 8 (MTP verify).
	// 0 = disabled (default). Set by the model loader; see moe_cache_set_small_b_promo.
	small_b_promo:     int,
	fused_small_b:     bool, // grouped gate/up/down dispatches for B < 8 (env CHUD_FUSED_MOE=0 disables)
	split_dma:         bool, // submit resident hits before promo copy+DMA on B < 8 (env CHUD_MOE_SPLIT_DMA=0 disables)

	slab_alloc:        cvk.Slab_Allocator,
	slots:             []Cache_Slot,
	lookup:            map[Expert_Key]int,
	// TinyLFU-style admission: decayed use counts for every routed expert (hits and misses).
	// When the cache is full a miss may only evict the LRU victim if it is strictly hotter.
	freq:              map[Expert_Key]u16,
	freq_events:       int,
	freq_window:       int,  // halve all counts after this many bumps (0 = admission disabled)
	lru_head:          int,
	lru_tail:          int,
	free_cursor:       int,
	layer_cached:      [64]int,

	// Batched scratch buffers for decode & prefill GPU expert execution
	tmp_gate:          cvk.Buffer, // [MAX_PREFILL_ASSIGNS * d_ff]
	tmp_up:            cvk.Buffer, // [MAX_PREFILL_ASSIGNS * d_ff]
	tmp_act:           cvk.Buffer, // [MAX_PREFILL_ASSIGNS * d_ff]
	hit_x_buf:         cvk.Buffer, // [MAX_PREFILL_ASSIGNS * d_model]
	hit_y_buf:         cvk.Buffer, // [MAX_PREFILL_ASSIGNS * d_model]

	// Batched scratch buffers for CPU miss execution (decode + grouped prefill)
	cpu_gate:          []f32, // [MAX_BATCH_EXPS * d_ff]
	cpu_up:            []f32, // [MAX_BATCH_EXPS * d_ff]
	cpu_act:           []f32, // [MAX_BATCH_EXPS * d_ff]
	cpu_partial:       []f32, // [MAX_PREFILL_TOKENS * d_model]
	miss_x_host:       []f32, // [MAX_PREFILL_ASSIGNS * d_model]
	miss_g_host:       []f32, // [MAX_PREFILL_ASSIGNS * d_ff]
	miss_u_host:       []f32, // [MAX_PREFILL_ASSIGNS * d_ff]
	miss_y_host:       []f32, // [MAX_PREFILL_ASSIGNS * d_model]
	promo_buf:         []u8,

	stats:             MoE_Cache_Stats,
	sb_prof:           MoE_SmallB_Prof,
}

@(private)
align256 :: proc(n: vk.DeviceSize) -> vk.DeviceSize {
	return (n + 255) & ~vk.DeviceSize(255)
}

// Enable small-batch pre-promotion (env CHUD_SMALLB_PROMO overrides `n`).
// On UD-IQ2_XS + MTP verify (B=4), promoting up to 2 misses/layer balances the CPU miss path against
// promotion copy + GPU time best (sweep 0/2/4/8/16: 38.3 / 49.2 / 47.9 / 45.6 / 35.6 tok/s).
moe_cache_set_small_b_promo :: proc(mc: ^MoE_Cache, n: int) {
	mc.small_b_promo = n
	if env, found := os.lookup_env("CHUD_SMALLB_PROMO", context.temp_allocator); found {
		if v, v_ok := strconv.parse_int(env); v_ok && v >= 0 {
			mc.small_b_promo = v
			fmt.printf("[moe] small_b_promo = %d (CHUD_SMALLB_PROMO)\n", v)
		}
	}
}

moe_cache_init :: proc(
	ctx: ^cvk.Context,
	budget_mib: int,
	d_model, d_ff: u32,
	max_gate_bytes, max_up_bytes, max_down_bytes: u64,
	promote_threshold: u8 = 2,
	max_prefill_tokens: int = MAX_PREFILL_TOKENS,
) -> (mc: MoE_Cache, ok: bool) {
	mc.d_model = d_model
	mc.d_ff = d_ff
	mc.max_gate_bytes = align256(vk.DeviceSize(max_gate_bytes))
	mc.max_up_bytes = align256(vk.DeviceSize(max_up_bytes))
	mc.max_down_bytes = align256(vk.DeviceSize(max_down_bytes))
	mc.slot_bytes = mc.max_gate_bytes + mc.max_up_bytes + mc.max_down_bytes
	mc.promote_threshold = promote_threshold
	mc.small_b_promo = 0
	mc.fused_small_b = true
	if env, found := os.lookup_env("CHUD_FUSED_MOE", context.temp_allocator); found {
		mc.fused_small_b = env != "0"
	}
	mc.split_dma = true
	if env, found := os.lookup_env("CHUD_MOE_SPLIT_DMA", context.temp_allocator); found {
		mc.split_dma = env != "0"
		fmt.printf("[moe] split_dma = %v (CHUD_MOE_SPLIT_DMA)\n", mc.split_dma)
	}

	budget_bytes := vk.DeviceSize(budget_mib) * 1024 * 1024
	num_slots := int(budget_bytes / mc.slot_bytes)
	if num_slots < 8 {
		fmt.eprintf("[moe_cache ERROR] Budget %d MiB too small for slot size %d bytes\n", budget_mib, mc.slot_bytes)
		return mc, false
	}
	mc.num_slots = num_slots

	// NOTE: keep 512 MiB slabs. A single ~3 GiB cache buffer (tried for fewer fused MoE dispatches) made
	// expert GEMVs ~5x slower and load ~4x slower on RADV/Navi10 -- the big BO likely lands (partly) in GTT.
	slab_sz := min(budget_bytes, vk.DeviceSize(512 * 1024 * 1024))
	// With full ReBAR, allocate expert slots host-visible so small-batch promotions are direct CPU writes
	// into VRAM (no staging copy + transfer-queue DMA wait on the critical path). Env CHUD_MOE_REBAR=0/1.
	slab_pool := cvk.Memory_Pool.VRAM_LOCAL
	if env, found := os.lookup_env("CHUD_MOE_REBAR", context.temp_allocator); found && env != "0" && ctx.has_rebar {
		slab_pool = .REBAR
		fmt.println("[moe] expert slots in ReBAR (CHUD_MOE_REBAR)")
	}
	mc.slab_alloc = cvk.slab_init(slab_pool, slab_sz)
	mc.slots = make([]Cache_Slot, num_slots)
	mc.lookup = make(map[Expert_Key]int, num_slots * 2)
	mc.freq = make(map[Expert_Key]u16, num_slots * 4)
	mc.freq_window = num_slots * 16
	if env, found := os.lookup_env("CHUD_MOE_ADMIT", context.temp_allocator); found && env == "0" {
		mc.freq_window = 0
		fmt.println("[moe] LFU admission disabled (CHUD_MOE_ADMIT=0)")
	}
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
			gate_slice = cvk.Buffer_Slice{buf = full_sl.buf, offset = full_sl.offset, range = mc.max_gate_bytes, mapped = full_sl.mapped},
			up_slice   = cvk.Buffer_Slice{buf = full_sl.buf, offset = full_sl.offset + mc.max_gate_bytes, range = mc.max_up_bytes},
			down_slice = cvk.Buffer_Slice{buf = full_sl.buf, offset = full_sl.offset + mc.max_gate_bytes + mc.max_up_bytes, range = mc.max_down_bytes},
		}
	}

	b_ok: bool
	max_assigns := max_prefill_tokens * 8
	batch_ff_bytes := vk.DeviceSize(max_assigns * int(d_ff) * size_of(f32))
	batch_dm_bytes := vk.DeviceSize(max_assigns * int(d_model) * size_of(f32))
	mc.tmp_gate,  b_ok = cvk.create_buffer(ctx, batch_ff_bytes, .VRAM_LOCAL); if !b_ok { moe_cache_destroy(ctx, &mc); return mc, false }
	mc.tmp_up,    b_ok = cvk.create_buffer(ctx, batch_ff_bytes, .VRAM_LOCAL); if !b_ok { moe_cache_destroy(ctx, &mc); return mc, false }
	mc.tmp_act,   b_ok = cvk.create_buffer(ctx, batch_ff_bytes, .VRAM_LOCAL); if !b_ok { moe_cache_destroy(ctx, &mc); return mc, false }
	mc.hit_x_buf, b_ok = cvk.create_buffer(ctx, batch_dm_bytes, .VRAM_LOCAL); if !b_ok { moe_cache_destroy(ctx, &mc); return mc, false }
	mc.hit_y_buf, b_ok = cvk.create_buffer(ctx, batch_dm_bytes, .VRAM_LOCAL); if !b_ok { moe_cache_destroy(ctx, &mc); return mc, false }

	mc.cpu_gate    = make([]f32, MAX_BATCH_EXPS * d_ff)
	mc.cpu_up      = make([]f32, MAX_BATCH_EXPS * d_ff)
	mc.cpu_act     = make([]f32, MAX_BATCH_EXPS * d_ff)
	mc.cpu_partial = make([]f32, max_prefill_tokens * int(d_model))
	mc.miss_x_host = make([]f32, max_assigns * int(d_model))
	mc.miss_g_host = make([]f32, max_assigns * int(d_ff))
	mc.miss_u_host = make([]f32, max_assigns * int(d_ff))
	mc.miss_y_host = make([]f32, max_assigns * int(d_model))
	mc.promo_buf   = make([]u8, int(mc.slot_bytes))

	return mc, true
}

moe_cache_destroy :: proc(ctx: ^cvk.Context, mc: ^MoE_Cache) {
	cvk.destroy_buffer(ctx, &mc.tmp_gate)
	cvk.destroy_buffer(ctx, &mc.tmp_up)
	cvk.destroy_buffer(ctx, &mc.tmp_act)
	cvk.destroy_buffer(ctx, &mc.hit_x_buf)
	cvk.destroy_buffer(ctx, &mc.hit_y_buf)
	cvk.slab_destroy(ctx, &mc.slab_alloc)
	delete(mc.slots)
	delete(mc.lookup)
	delete(mc.freq)
	delete(mc.cpu_gate)
	delete(mc.cpu_up)
	delete(mc.cpu_act)
	delete(mc.cpu_partial)
	delete(mc.miss_x_host)
	delete(mc.miss_g_host)
	delete(mc.miss_u_host)
	delete(mc.miss_y_host)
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
// Records n uses of key (n is clamped so a large prefill batch cannot swamp the history) and
// ages every count by half once freq_window uses have accumulated.
moe_freq_bump :: proc(mc: ^MoE_Cache, key: Expert_Key, n: int) -> u16 {
	inc := u16(clamp(n, 1, 4))
	c := mc.freq[key]
	c = c + inc if c <= 0xFFFF - inc else 0xFFFF
	mc.freq[key] = c
	mc.freq_events += int(inc)
	if mc.freq_window > 0 && mc.freq_events >= mc.freq_window {
		mc.freq_events = 0
		for _, &v in mc.freq {
			v >>= 1
		}
		c = mc.freq[key]
	}
	return c
}

// Whether key may take victim_slot's place. Free slots always admit.
moe_admit :: proc(mc: ^MoE_Cache, key: Expert_Key, victim_slot: int) -> bool {
	if mc.freq_window == 0 || victim_slot < 0 do return true
	if !mc.slots[victim_slot].valid do return true
	if mc.freq[key] > mc.freq[mc.slots[victim_slot].key] do return true
	mc.stats.admit_rejects += 1
	return false
}

promote_expert_async :: proc(mc: ^MoE_Cache, ctx: ^cvk.Context, key: Expert_Key, desc: Expert_RAM_Desc, non_blocking := true) -> (promoted: bool, ok: bool) {
	if _, exists := mc.lookup[key]; exists do return false, true
	if mc.free_cursor >= mc.num_slots && !moe_admit(mc, key, mc.lru_tail) do return false, true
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
		if int(old_key.layer_idx) < len(mc.layer_cached) {
			mc.layer_cached[old_key.layer_idx] -= 1
		}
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
	if int(key.layer_idx) < len(mc.layer_cached) {
		mc.layer_cached[key.layer_idx] += 1
	}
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
		moe_freq_bump(mc, key, 1)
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
		if mc.freq[key] < u16(mc.promote_threshold) || promoted >= max_promotions do continue
		if mc.free_cursor >= mc.num_slots && !moe_admit(mc, key, mc.lru_tail) do continue
		did_promo, p_ok := promote_expert_async(mc, ctx, key, ram_experts[eid], non_blocking = true)
		if !p_ok do return rebar_partial, has_cpu_miss, false
		if did_promo {
			promoted += 1
		} else {
			break // Transfer Queue busy; skip blocking and promote next layer!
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

@(private)
Prefill_Miss_Group :: struct {
	expert_id: u16,
	off:       int,
	cnt:       int,
}

@(private)
Prefill_CPU_Job :: struct {
	mc:          ^MoE_Cache,
	ram_experts: []Expert_RAM_Desc,
	groups:      []Prefill_Miss_Group,
}

@(private)
prefill_cpu_miss_worker :: proc(ctx_raw: rawptr, start, end: int) {
	j := cast(^Prefill_CPU_Job)ctx_raw
	d_model := int(j.mc.d_model)
	d_ff := int(j.mc.d_ff)
	for g_i in start ..< end {
		grp := j.groups[g_i]
		desc := j.ram_experts[grp.expert_id]
		x_sl := j.mc.miss_x_host[grp.off * d_model : (grp.off + grp.cnt) * d_model]
		g_sl := j.mc.miss_g_host[grp.off * d_ff    : (grp.off + grp.cnt) * d_ff]
		u_sl := j.mc.miss_u_host[grp.off * d_ff    : (grp.off + grp.cnt) * d_ff]
		y_sl := j.mc.miss_y_host[grp.off * d_model : (grp.off + grp.cnt) * d_model]

		quant.avx2_gemm_packed(desc.gate_fmt, desc.gate_ptr, x_sl, g_sl, d_ff, d_model, grp.cnt)
		quant.avx2_gemm_packed(desc.up_fmt,   desc.up_ptr,   x_sl, u_sl, d_ff, d_model, grp.cnt)
		for idx in 0 ..< grp.cnt * d_ff {
			gv := g_sl[idx]
			g_sl[idx] = (gv / (1.0 + math.exp(-gv))) * u_sl[idx]
		}
		quant.avx2_gemm_packed(desc.down_fmt, desc.down_ptr, g_sl, y_sl, d_model, d_ff, grp.cnt)
	}
}

// Row-parallel CPU miss workers for small batches (e.g. MTP B=4 verify where len(miss_groups) < 8!):
// Saturates ALL 8 Zen 3 cores even when only 1-4 experts miss in a layer!
@(private)
prefill_cpu_miss_gu_row_worker :: proc(ctx_raw: rawptr, start, end: int) {
	j := cast(^Prefill_CPU_Job)ctx_raw
	d_model := int(j.mc.d_model)
	d_ff := int(j.mc.d_ff)
	cur := start
	for cur < end {
		g_i := cur / d_ff
		r0 := cur % d_ff
		r1 := min(d_ff, r0 + (end - cur))
		grp := j.groups[g_i]
		desc := j.ram_experts[grp.expert_id]
		x_sl := j.mc.miss_x_host[grp.off * d_model : (grp.off + grp.cnt) * d_model]
		g_sl := j.mc.miss_g_host[grp.off * d_ff    : (grp.off + grp.cnt) * d_ff]
		u_sl := j.mc.miss_u_host[grp.off * d_ff    : (grp.off + grp.cnt) * d_ff]
		quant.avx2_gemm_packed_rows(desc.gate_fmt, desc.gate_ptr, x_sl, g_sl, d_ff, r0, r1, d_model, grp.cnt)
		quant.avx2_gemm_packed_rows(desc.up_fmt,   desc.up_ptr,   x_sl, u_sl, d_ff, r0, r1, d_model, grp.cnt)
		for t in 0 ..< grp.cnt {
			base := t * d_ff
			for r in r0 ..< r1 {
				gv := g_sl[base + r]
				g_sl[base + r] = (gv / (1.0 + math.exp(-gv))) * u_sl[base + r]
			}
		}
		cur += (r1 - r0)
	}
}

@(private)
prefill_cpu_miss_down_row_worker :: proc(ctx_raw: rawptr, start, end: int) {
	j := cast(^Prefill_CPU_Job)ctx_raw
	d_model := int(j.mc.d_model)
	d_ff := int(j.mc.d_ff)
	cur := start
	for cur < end {
		g_i := cur / d_model
		r0 := cur % d_model
		r1 := min(d_model, r0 + (end - cur))
		grp := j.groups[g_i]
		desc := j.ram_experts[grp.expert_id]
		g_sl := j.mc.miss_g_host[grp.off * d_ff    : (grp.off + grp.cnt) * d_ff]
		y_sl := j.mc.miss_y_host[grp.off * d_model : (grp.off + grp.cnt) * d_model]
		quant.avx2_gemm_packed_rows(desc.down_fmt, desc.down_ptr, g_sl, y_sl, d_model, r0, r1, d_ff, grp.cnt)
		cur += (r1 - r0)
	}
}

@(private)
Prefill_Promo_Item :: struct {
	expert_id:  u16,
	slot_idx:   int,
	cnt:        int,
	src_offset: vk.DeviceSize,
}

@(private)
Copy_Chunk :: struct {
	dst:  uintptr,
	src:  uintptr,
	size: int,
}

@(private)
copy_chunk_worker :: proc(ctx_raw: rawptr, start, end: int) {
	chunks := (cast(^[]Copy_Chunk)ctx_raw)^
	for i in start ..< end {
		c := chunks[i]
		mem.copy(rawptr(c.dst), rawptr(c.src), c.size)
	}
}

// Copy promoted experts' (gate, up, down) bytes into their slots (direct ReBAR when staging_ptr == 0) or
// into the staging buffer, split into 128 KiB chunks so all pool threads share even 1-2 experts.
@(private)
promo_copy_parallel :: proc(
	mc: ^MoE_Cache,
	pool: ^cpu.Thread_Pool,
	ram_experts: []Expert_RAM_Desc,
	items: []Prefill_Promo_Item,
	staging_ptr: uintptr,
) {
	CHUNK :: 128 * 1024
	chunks := make([dynamic]Copy_Chunk, 0, len(items) * 32, context.temp_allocator)
	for it in items {
		desc := ram_experts[it.expert_id]
		base := staging_ptr + uintptr(it.src_offset) if staging_ptr != 0 else uintptr(mc.slots[it.slot_idx].gate_slice.mapped)
		Seg :: struct { dst, src: uintptr, n: int }
		segs := [3]Seg {
			{base, uintptr(desc.gate_ptr), int(desc.gate_bytes)},
			{base + uintptr(mc.max_gate_bytes), uintptr(desc.up_ptr), int(desc.up_bytes)},
			{base + uintptr(mc.max_gate_bytes + mc.max_up_bytes), uintptr(desc.down_ptr), int(desc.down_bytes)},
		}
		for sg in segs {
			for off := 0; off < sg.n; off += CHUNK {
				append(&chunks, Copy_Chunk{dst = sg.dst + uintptr(off), src = sg.src + uintptr(off), size = min(CHUNK, sg.n - off)})
			}
		}
	}
	chunk_sl := chunks[:]
	cpu.parallel_for(pool, len(chunk_sl), rawptr(&chunk_sl), copy_chunk_worker, min_chunk = 1)
}

@(private)
Hit_Group :: struct { slot_idx: int, off: int, cnt: int }

// Fused grouped GPU path for small batches (MTP verify): every hit expert of the layer must share one
// gate/up format and one down format (true per-layer for the Qwen4 GGUFs). Env CHUD_FUSED_MOE=0 disables.
@(private)
moe_use_grouped :: proc(mc: ^MoE_Cache, qb: ^quant.Quant_Backend, hit_groups: []Hit_Group, batch_b: int) -> bool {
	if !mc.fused_small_b || batch_b >= 8 || len(hit_groups) == 0 do return false
	s0 := &mc.slots[hit_groups[0].slot_idx]
	if s0.up_fmt != s0.gate_fmt do return false
	if !quant.gpu_moe_grouped_supported(qb, s0.gate_fmt) || !quant.gpu_moe_grouped_supported(qb, s0.down_fmt) do return false
	for hg in hit_groups[1:] {
		s := &mc.slots[hg.slot_idx]
		if s.gate_fmt != s0.gate_fmt || s.up_fmt != s0.gate_fmt || s.down_fmt != s0.down_fmt do return false
	}
	return true
}

// Records gate+up+SwiGLU -> barrier -> down -> barrier for all hit groups (hit_x_buf -> tmp_act -> hit_y_buf),
// one dispatch per slab buffer per stage. Writes timestamps 2..4 when use_ts.
@(private)
moe_record_grouped :: proc(
	mc: ^MoE_Cache,
	ctx: ^cvk.Context,
	qb: ^quant.Quant_Backend,
	cmd: vk.CommandBuffer,
	hit_groups: []Hit_Group,
	use_ts: bool,
) -> bool {
	// One table per (slab buffer, single-token vs multi-token groups)
	Slab_Tab :: struct {
		w:       cvk.Buffer_Slice,
		multi:   bool,
		gu, dn:  [dynamic]u32,
		n:       u32,
		max_cnt: u32,
	}
	tabs := make([dynamic]Slab_Tab, 0, 8, context.temp_allocator)
	for hg in hit_groups {
		s := &mc.slots[hg.slot_idx]
		ti := -1
		multi := hg.cnt > 1
		for t, i in tabs {
			if t.w.buf == s.gate_slice.buf && t.multi == multi {
				ti = i
				break
			}
		}
		if ti < 0 {
			w_sl := cvk.Buffer_Slice{buf = s.gate_slice.buf}
			for sl in mc.slab_alloc.slabs {
				if sl.handle == s.gate_slice.buf {
					w_sl.range = sl.size
					break
				}
			}
			assert(w_sl.range > 0 && w_sl.range <= vk.DeviceSize(max(u32)))
			append(&tabs, Slab_Tab {
				w     = w_sl,
				multi = multi,
				gu = make([dynamic]u32, 0, 4 * len(hit_groups), context.temp_allocator),
				dn = make([dynamic]u32, 0, 4 * len(hit_groups), context.temp_allocator),
			})
			ti = len(tabs) - 1
		}
		t := &tabs[ti]
		append(&t.gu, u32(s.gate_slice.offset), u32(s.up_slice.offset), u32(hg.off), u32(hg.cnt))
		append(&t.dn, u32(s.down_slice.offset), 0, u32(hg.off), u32(hg.cnt))
		t.n += 1
		t.max_cnt = max(t.max_cnt, u32(hg.cnt))
	}

	mc.sb_prof.n_fused_disp += u64(len(tabs))
	s0 := &mc.slots[hit_groups[0].slot_idx]
	hit_x := cvk.buffer_full_slice(&mc.hit_x_buf)
	act   := cvk.buffer_full_slice(&mc.tmp_act)
	hit_y := cvk.buffer_full_slice(&mc.hit_y_buf)
	dn_tabs := make([]cvk.Buffer_Slice, len(tabs), context.temp_allocator)
	for &t, i in tabs {
		gu_sl := cvk.rebar_write(ctx, raw_data(t.gu), vk.DeviceSize(len(t.gu) * size_of(u32)))
		dn_tabs[i] = cvk.rebar_write(ctx, raw_data(t.dn), vk.DeviceSize(len(t.dn) * size_of(u32)))
		if !quant.gpu_moe_grouped(qb, ctx, cmd, s0.gate_fmt, true, t.w, hit_x, act, gu_sl, mc.d_ff, mc.d_model, t.n, t.max_cnt) do return false
	}
	cvk.cmd_compute_barrier(cmd)
	if use_ts {
		cvk.cmd_ts(ctx, cmd, 2)
		cvk.cmd_ts(ctx, cmd, 3) // SwiGLU is fused into gate/up
	}
	for &t, i in tabs {
		if !quant.gpu_moe_grouped(qb, ctx, cmd, s0.down_fmt, false, t.w, act, hit_y, dn_tabs[i], mc.d_model, mc.d_ff, t.n, t.max_cnt) do return false
	}
	cvk.cmd_compute_barrier(cmd)
	if use_ts do cvk.cmd_ts(ctx, cmd, 4)
	return true
}

// Records Gather -> Gate/Up/SwiGLU -> Down -> ScatterAdd into `y_gpu` for a set of hit groups.
@(private)
moe_record_hit_groups :: proc(
	mc: ^MoE_Cache,
	ctx: ^cvk.Context,
	qb: ^quant.Quant_Backend,
	cmd: vk.CommandBuffer,
	x_gpu: cvk.Buffer_Slice,
	y_gpu: cvk.Buffer_Slice,
	hit_groups: []Hit_Group,
	hit_tok_idx: []u32,
	tok_map: []u32,
	batch_b: int,
	swiglu_pipe: cvk.Compute_Pipeline,
	gather_pipe: cvk.Compute_Pipeline,
	scatter_pipe: cvk.Compute_Pipeline,
	use_ts: bool,
) -> bool {
	total_hits := len(hit_tok_idx)
	if total_hits == 0 do return true
	d_model := int(mc.d_model)
	d_ff := int(mc.d_ff)

	hit_idx_rebar := cvk.rebar_write(ctx, raw_data(hit_tok_idx), vk.DeviceSize(total_hits * size_of(u32)))
	tok_map_rebar := cvk.rebar_write(ctx, raw_data(tok_map), vk.DeviceSize(len(tok_map) * size_of(u32)))

	dm := mc.d_model
	hit_x_sl := cvk.buffer_sub_slice(&mc.hit_x_buf, 0, vk.DeviceSize(total_hits * d_model * size_of(f32)))
	hit_y_sl := cvk.buffer_sub_slice(&mc.hit_y_buf, 0, vk.DeviceSize(total_hits * d_model * size_of(f32)))
	g_b := [3]cvk.Buffer_Slice{x_gpu, hit_idx_rebar, hit_x_sl}
	if !cvk.cmd_dispatch(ctx, cmd, gather_pipe, g_b[:], &dm, size_of(u32), (mc.d_model + 255) / 256, u32(total_hits), 1) do return false
	cvk.cmd_compute_barrier(cmd)

	if moe_use_grouped(mc, qb, hit_groups, batch_b) {
		if !moe_record_grouped(mc, ctx, qb, cmd, hit_groups, use_ts) do return false
	} else {
		for hg in hit_groups {
			slot := &mc.slots[hg.slot_idx]
			w_gate := quant.Tensor_View{format = slot.gate_fmt, slice = slot.gate_slice, rows = mc.d_ff, cols = mc.d_model}
			w_up   := quant.Tensor_View{format = slot.up_fmt,   slice = slot.up_slice,   rows = mc.d_ff, cols = mc.d_model}
			gx_sl := cvk.buffer_sub_slice(&mc.hit_x_buf, vk.DeviceSize(hg.off * d_model * size_of(f32)), vk.DeviceSize(hg.cnt * d_model * size_of(f32)))
			gg_sl := cvk.buffer_sub_slice(&mc.tmp_gate,  vk.DeviceSize(hg.off * d_ff * size_of(f32)),    vk.DeviceSize(hg.cnt * d_ff * size_of(f32)))
			gu_sl := cvk.buffer_sub_slice(&mc.tmp_up,    vk.DeviceSize(hg.off * d_ff * size_of(f32)),    vk.DeviceSize(hg.cnt * d_ff * size_of(f32)))
			if !quant.gpu_gemv(qb, ctx, cmd, w_gate, gx_sl, gg_sl, u32(hg.cnt), 1.0, false) do return false
			if !quant.gpu_gemv(qb, ctx, cmd, w_up,   gx_sl, gu_sl, u32(hg.cnt), 1.0, false) do return false
		}
		cvk.cmd_compute_barrier(cmd)
		if use_ts do cvk.cmd_ts(ctx, cmd, 2)

		n_hit_ff := u32(total_hits * d_ff)
		sw_hit := [3]cvk.Buffer_Slice {
			cvk.buffer_sub_slice(&mc.tmp_gate, 0, vk.DeviceSize(n_hit_ff * size_of(f32))),
			cvk.buffer_sub_slice(&mc.tmp_up,   0, vk.DeviceSize(n_hit_ff * size_of(f32))),
			cvk.buffer_sub_slice(&mc.tmp_act,  0, vk.DeviceSize(n_hit_ff * size_of(f32))),
		}
		if !cvk.cmd_dispatch(ctx, cmd, swiglu_pipe, sw_hit[:], &n_hit_ff, size_of(u32), (n_hit_ff + 255) / 256) do return false
		cvk.cmd_compute_barrier(cmd)
		if use_ts do cvk.cmd_ts(ctx, cmd, 3)

		for hg in hit_groups {
			slot := &mc.slots[hg.slot_idx]
			w_down := quant.Tensor_View{format = slot.down_fmt, slice = slot.down_slice, rows = mc.d_model, cols = mc.d_ff}
			ga_sl := cvk.buffer_sub_slice(&mc.tmp_act,   vk.DeviceSize(hg.off * d_ff * size_of(f32)),    vk.DeviceSize(hg.cnt * d_ff * size_of(f32)))
			gy_sl := cvk.buffer_sub_slice(&mc.hit_y_buf, vk.DeviceSize(hg.off * d_model * size_of(f32)), vk.DeviceSize(hg.cnt * d_model * size_of(f32)))
			if !quant.gpu_gemv(qb, ctx, cmd, w_down, ga_sl, gy_sl, u32(hg.cnt), 1.0, false) do return false
		}
		cvk.cmd_compute_barrier(cmd)
		if use_ts do cvk.cmd_ts(ctx, cmd, 4)
	}

	Scatter_Push :: struct { dim, max_k: u32 }
	sp := Scatter_Push{dim = mc.d_model, max_k = 8}
	sc_bufs := [3]cvk.Buffer_Slice{y_gpu, hit_y_sl, tok_map_rebar}
	if !cvk.cmd_dispatch(ctx, cmd, scatter_pipe, sc_bufs[:], &sp, size_of(Scatter_Push), (mc.d_model + 255) / 256, u32(batch_b), 1) do return false
	cvk.cmd_compute_barrier(cmd)
	return true
}

// Expert-grouped batched Hybrid MoE prefill for B tokens (1 <= B <= MAX_PREFILL_TOKENS).
// Pre-promotes hottest uncached experts in ONE batched async Transfer Queue DMA copy so they execute
// as GPU hits, overlapping DMA + GPU compute with 8-thread AVX2 CPU cold misses!
moe_forward_prefill :: proc(
	mc: ^MoE_Cache,
	ctx: ^cvk.Context,
	qb: ^quant.Quant_Backend,
	pool: ^cpu.Thread_Pool,
	layer_idx: u16,
	batch_b: int,
	top_k: int,
	x_gpu: cvk.Buffer_Slice,
	x_cpu: []f32, // [batch_b * d_model]
	y_gpu: cvk.Buffer_Slice,
	shexp_gate_gpu: cvk.Buffer_Slice, // [batch_b] raw logits for shared expert gate
	expert_ids: []u16,   // [batch_b * top_k]
	expert_wts: []f32,   // [batch_b * top_k]
	ram_experts: []Expert_RAM_Desc,
	shexp: Shared_Expert_GPU,
) -> (rebar_partial: cvk.Buffer_Slice, has_cpu_miss: bool, ok: bool) {
	t_start := time.now()
	n_exp := len(ram_experts)
	d_model := int(mc.d_model)
	d_ff := int(mc.d_ff)
	sbp_on := batch_b >= 2 && batch_b < 8
	promo_acc_us: f64 = 0

	// 1. Bucket all B * top_k assignments by expert_id
	Assign :: struct { tok: u16, wt: f32 }
	counts := make([]int, n_exp, context.temp_allocator)
	for i in 0 ..< batch_b * top_k {
		counts[expert_ids[i]] += 1
	}

	hit_groups := make([dynamic]Hit_Group, 0, n_exp, context.temp_allocator)
	miss_groups := make([dynamic]Prefill_Miss_Group, 0, n_exp, context.temp_allocator)

	hit_tok_idx := make([dynamic]u32, 0, batch_b * top_k, context.temp_allocator)
	miss_assigns := make([dynamic]Assign, 0, batch_b * top_k, context.temp_allocator)

	// Per-token reverse map for race-free GPU scatter_add: up to 8 (packed_slot_k, wt_bits) pairs per token
	tok_map := make([]u32, batch_b * 16, context.temp_allocator)
	for i in 0 ..< len(tok_map) do tok_map[i] = 0xFFFFFFFF
	tok_map_cnt := make([]int, batch_b, context.temp_allocator)

	// Build CSR offsets for fast linear bucketing
	offsets := make([]int, n_exp, context.temp_allocator)
	running := 0
	for e in 0 ..< n_exp {
		offsets[e] = running
		running += counts[e]
	}
	buckets := make([]Assign, batch_b * top_k, context.temp_allocator)
	cursors := make([]int, n_exp, context.temp_allocator)
	copy(cursors, offsets)
	for b in 0 ..< batch_b {
		for k in 0 ..< top_k {
			eid := expert_ids[b * top_k + k]
			w := expert_wts[b * top_k + k]
			buckets[cursors[eid]] = Assign{tok = u16(b), wt = w}
			cursors[eid] += 1
		}
	}

	Miss_Cand :: struct { expert_id: u16, cnt: int }
	miss_cands := make([dynamic]Miss_Cand, 0, n_exp, context.temp_allocator)
	is_promoted := make([]bool, n_exp, context.temp_allocator)
	active_hit_slot := make([]bool, mc.num_slots, context.temp_allocator)

	max_wait_tl: u64 = 0
	for e in 0 ..< n_exp {
		cnt := counts[e]
		if cnt == 0 do continue
		key := Expert_Key{layer_idx = layer_idx, expert_id = u16(e)}
		mc.stats.total_routed += u64(cnt)
		moe_freq_bump(mc, key, cnt)
		if slot_idx, found := mc.lookup[key]; found && mc.slots[slot_idx].valid {
			lru_touch(mc, slot_idx)
			active_hit_slot[slot_idx] = true
			mc.stats.gpu_hits += u64(cnt)
			rt := mc.slots[slot_idx].ready_timeline
			if rt > 0 {
				if cvk.is_timeline_complete(ctx, rt) {
					mc.slots[slot_idx].ready_timeline = 0
				} else if rt > max_wait_tl {
					max_wait_tl = rt
				}
			}
			b_slice := buckets[offsets[e] : offsets[e] + cnt]
			off := len(hit_tok_idx)
			append(&hit_groups, Hit_Group{slot_idx = slot_idx, off = off, cnt = cnt})
			for a in b_slice {
				slot_k := u32(len(hit_tok_idx))
				append(&hit_tok_idx, u32(a.tok))
				c_t := tok_map_cnt[a.tok]
				tok_map[int(a.tok) * 16 + c_t * 2 + 0] = slot_k
				tok_map[int(a.tok) * 16 + c_t * 2 + 1] = transmute(u32)a.wt
				tok_map_cnt[a.tok] = c_t + 1
			}
		} else {
			append(&miss_cands, Miss_Cand{expert_id = u16(e), cnt = cnt})
		}
	}

	// 1b. Select pre-promotion candidates (for small-B split-DMA we defer the staging copy & DMA until AFTER
	// submitting shexp + already-resident hits, so the GPU runs with ZERO DMA stall!).
	promo_items := make([dynamic]Prefill_Promo_Item, 0, 16, context.temp_allocator)
	copy_ops := make([dynamic]cvk.Staging_Copy_Op, 0, 16, context.temp_allocator)
	promo_hit_groups := make([dynamic]Hit_Group, 0, 8, context.temp_allocator)
	promo_hit_tok_idx := make([dynamic]u32, 0, batch_b * top_k, context.temp_allocator)
	promo_tok_map: []u32
	do_split_dma := false

	small_promo := batch_b < 8 && mc.small_b_promo > 0
	if len(miss_cands) > 0 && (batch_b >= 8 || small_promo) {
		slice.sort_by(miss_cands[:], proc(a, b: Miss_Cand) -> bool {
			return a.cnt > b.cnt
		})

		staging_cap := int(ctx.staging_buf.size / mc.slot_bytes)
		layer_quota := max(8, mc.num_slots / 40)
		cur_layer_cnt := mc.layer_cached[layer_idx] if int(layer_idx) < len(mc.layer_cached) else 0

		max_promo := 0
		min_cnt := 2
		if mc.free_cursor < mc.num_slots {
			rem_quota := max(0, layer_quota - cur_layer_cnt)
			balanced_cap := max(16, (layer_quota * 7) / 10)
			max_promo = min(min(rem_quota, balanced_cap), min(staging_cap, mc.num_slots - mc.free_cursor))
			min_cnt = 2
			if small_promo {
				max_promo = min(mc.small_b_promo, min(staging_cap, mc.num_slots - mc.free_cursor))
				min_cnt = 1
			}
		} else if batch_b >= 24 {
			max_promo = min(max(layer_quota / 3, 16), staging_cap)
			min_cnt = 4
		} else if small_promo {
			max_promo = min(mc.small_b_promo, staging_cap)
			min_cnt = 1
		}

		evict_cur := mc.lru_tail
		for cand in miss_cands {
			if len(promo_items) >= max_promo || cand.cnt < min_cnt do break
			slot_idx := -1
			if mc.free_cursor < mc.num_slots {
				slot_idx = mc.free_cursor
				mc.free_cursor += 1
			} else {
				for evict_cur != -1 && active_hit_slot[evict_cur] {
					evict_cur = mc.slots[evict_cur].lru_prev
				}
				if evict_cur == -1 do break
				if !moe_admit(mc, Expert_Key{layer_idx = layer_idx, expert_id = cand.expert_id}, evict_cur) do continue
				slot_idx = evict_cur
				evict_cur = mc.slots[slot_idx].lru_prev
				old_key := mc.slots[slot_idx].key
				delete_key(&mc.lookup, old_key)
				if int(old_key.layer_idx) < len(mc.layer_cached) {
					mc.layer_cached[old_key.layer_idx] -= 1
				}
				lru_detach(mc, slot_idx)
				mc.stats.evictions += 1
			}

			active_hit_slot[slot_idx] = true
			src_off := vk.DeviceSize(len(promo_items)) * mc.slot_bytes
			append(&promo_items, Prefill_Promo_Item {
				expert_id  = cand.expert_id,
				slot_idx   = slot_idx,
				cnt        = cand.cnt,
				src_offset = src_off,
			})
			append(&copy_ops, cvk.Staging_Copy_Op {
				dst_buf    = mc.slots[slot_idx].gate_slice.buf,
				dst_offset = mc.slots[slot_idx].gate_slice.offset,
				src_offset = src_off,
				size       = mc.slot_bytes,
			})
		}

		if len(promo_items) > 0 {
			direct_rebar := (mc.slots[promo_items[0].slot_idx].gate_slice.mapped != nil)
			do_split_dma = mc.split_dma && sbp_on && !direct_rebar && (len(hit_groups) > 0 || shexp.enabled)

			tl_promo: u64 = 0
			if !do_split_dma {
				t_pc0 := time.now()
				if sbp_on {
					mc.sb_prof.n_promo += u64(len(promo_items))
					if direct_rebar do mc.sb_prof.direct_rebar += 1
				}
				if direct_rebar {
					promo_copy_parallel(mc, pool, ram_experts, promo_items[:], 0)
				} else {
					if !cvk.wait_staging_idle(ctx) do return rebar_partial, false, false
					promo_copy_parallel(mc, pool, ram_experts, promo_items[:], uintptr(ctx.staging_buf.mapped))

					p_ok: bool
					tl_promo, p_ok = cvk.submit_staging_batch_async(ctx, copy_ops[:])
					if !p_ok do return rebar_partial, false, false
					if tl_promo > max_wait_tl {
						max_wait_tl = tl_promo
					}
				}
				promo_acc_us += time.duration_microseconds(time.since(t_pc0))
			} else {
				promo_tok_map = make([]u32, batch_b * 16, context.temp_allocator)
				for i in 0 ..< len(promo_tok_map) do promo_tok_map[i] = 0xFFFFFFFF
			}

			promo_tok_cnt := make([]int, batch_b, context.temp_allocator)
			for it in promo_items {
				is_promoted[it.expert_id] = true
				key := Expert_Key{layer_idx = layer_idx, expert_id = it.expert_id}
				desc := ram_experts[it.expert_id]
				s := &mc.slots[it.slot_idx]
				s.key = key
				s.valid = true
				s.gate_fmt = desc.gate_fmt
				s.up_fmt = desc.up_fmt
				s.down_fmt = desc.down_fmt
				s.gate_slice.range = vk.DeviceSize(desc.gate_bytes)
				s.up_slice.range = vk.DeviceSize(desc.up_bytes)
				s.down_slice.range = vk.DeviceSize(desc.down_bytes)
				s.ready_timeline = tl_promo

				mc.lookup[key] = it.slot_idx
				if int(layer_idx) < len(mc.layer_cached) {
					mc.layer_cached[layer_idx] += 1
				}
				lru_push_front(mc, it.slot_idx)
				mc.stats.promotions += 1
				mc.stats.fetch_hits += u64(it.cnt)

				e := int(it.expert_id)
				b_slice := buckets[offsets[e] : offsets[e] + it.cnt]
				if do_split_dma {
					off := len(promo_hit_tok_idx)
					append(&promo_hit_groups, Hit_Group{slot_idx = it.slot_idx, off = off, cnt = it.cnt})
					for a in b_slice {
						slot_k := u32(len(promo_hit_tok_idx))
						append(&promo_hit_tok_idx, u32(a.tok))
						c_t := promo_tok_cnt[a.tok]
						promo_tok_map[int(a.tok) * 16 + c_t * 2 + 0] = slot_k
						promo_tok_map[int(a.tok) * 16 + c_t * 2 + 1] = transmute(u32)a.wt
						promo_tok_cnt[a.tok] = c_t + 1
					}
				} else {
					off := len(hit_tok_idx)
					append(&hit_groups, Hit_Group{slot_idx = it.slot_idx, off = off, cnt = it.cnt})
					for a in b_slice {
						slot_k := u32(len(hit_tok_idx))
						append(&hit_tok_idx, u32(a.tok))
						c_t := tok_map_cnt[a.tok]
						tok_map[int(a.tok) * 16 + c_t * 2 + 0] = slot_k
						tok_map[int(a.tok) * 16 + c_t * 2 + 1] = transmute(u32)a.wt
						tok_map_cnt[a.tok] = c_t + 1
					}
				}
			}
		}
	}

	// 2. Record & asynchronously submit Shared Expert + Resident GPU Hit Experts IMMEDIATELY!
	t_gpu_sub := time.now()
	if sbp_on {
		mc.sb_prof.calls += 1
		mc.sb_prof.n_hit_groups += u64(len(hit_groups) + len(promo_hit_groups))
	}

	cvk.reset_descriptor_pool(ctx)
	cmd, c_ok := cvk.begin_compute(ctx)
	if !c_ok do return rebar_partial, false, false

	// GPU timestamps for small-B profiling: T0 start, T1 shexp, T2 gate/up, T3 swiglu, T4 down, T5 scatter
	use_ts := sbp_on && cvk.ts_ensure(ctx)
	if use_ts {
		cvk.cmd_ts_reset(ctx, cmd, 6)
		cvk.cmd_ts(ctx, cmd, 0, {.TOP_OF_PIPE})
	}

	swiglu_pipe,  p1 := cvk.get_pipeline(ctx, "swiglu",            3, size_of(u32),     true); if !p1 do return rebar_partial, false, false
	scale_sh_p,   p2 := cvk.get_pipeline(ctx, "moe_scale_shexp",   2, size_of(u32),     true); if !p2 do return rebar_partial, false, false
	gather_pipe,  p3 := cvk.get_pipeline(ctx, "moe_gather_tokens", 3, size_of(u32),     true); if !p3 do return rebar_partial, false, false
	scatter_pipe, p4 := cvk.get_pipeline(ctx, "moe_scatter_add",   3, 2 * size_of(u32), true); if !p4 do return rebar_partial, false, false

	// 2a. Batched Shared Expert (M = batch_b) -> y_gpu[batch_b, d_model]
	if shexp.enabled {
		sh_g := cvk.buffer_sub_slice(&mc.tmp_gate, 0, vk.DeviceSize(batch_b * d_ff * size_of(f32)))
		sh_u := cvk.buffer_sub_slice(&mc.tmp_up,   0, vk.DeviceSize(batch_b * d_ff * size_of(f32)))
		sh_a := cvk.buffer_sub_slice(&mc.tmp_act,  0, vk.DeviceSize(batch_b * d_ff * size_of(f32)))
		if !quant.gpu_gemv(qb, ctx, cmd, shexp.gate, x_gpu, sh_g, u32(batch_b), 1.0, false) do return rebar_partial, false, false
		if !quant.gpu_gemv(qb, ctx, cmd, shexp.up,   x_gpu, sh_u, u32(batch_b), 1.0, false) do return rebar_partial, false, false
		cvk.cmd_compute_barrier(cmd)

		n_sh := u32(batch_b * d_ff)
		sw_b := [3]cvk.Buffer_Slice{sh_g, sh_u, sh_a}
		if !cvk.cmd_dispatch(ctx, cmd, swiglu_pipe, sw_b[:], &n_sh, size_of(u32), (n_sh + 255) / 256) do return rebar_partial, false, false
		cvk.cmd_compute_barrier(cmd)

		if !quant.gpu_gemv(qb, ctx, cmd, shexp.down, sh_a, y_gpu, u32(batch_b), 1.0, false) do return rebar_partial, false, false
		cvk.cmd_compute_barrier(cmd)

		dm := mc.d_model
		sc_b := [2]cvk.Buffer_Slice{y_gpu, shexp_gate_gpu}
		if !cvk.cmd_dispatch(ctx, cmd, scale_sh_p, sc_b[:], &dm, size_of(u32), (mc.d_model + 255) / 256, u32(batch_b), 1) do return rebar_partial, false, false
		cvk.cmd_compute_barrier(cmd)
	} else {
		vk.CmdFillBuffer(cmd, y_gpu.buf, y_gpu.offset, vk.DeviceSize(batch_b * d_model * size_of(f32)), 0)
		cvk.cmd_compute_barrier(cmd)
	}
	if use_ts do cvk.cmd_ts(ctx, cmd, 1)

	// 2b. Resident GPU Hit Experts
	total_hits := len(hit_tok_idx)
	if total_hits > 0 {
		if !moe_record_hit_groups(
			mc, ctx, qb, cmd, x_gpu, y_gpu,
			hit_groups[:], hit_tok_idx[:], tok_map, batch_b,
			swiglu_pipe, gather_pipe, scatter_pipe, use_ts,
		) {
			return rebar_partial, false, false
		}
	}
	use_ts = use_ts && total_hits > 0
	if use_ts do cvk.cmd_ts(ctx, cmd, 5)

	if !cvk.vk_check(vk.EndCommandBuffer(cmd), "EndCommandBuffer(moe_prefill)") do return rebar_partial, false, false
	if !cvk.submit_compute_async(ctx, max_wait_tl) do return rebar_partial, false, false

	// 2c. If split-DMA: while GPU is ALREADY chewing through shexp + resident hits, copy promoted experts to
	// staging, kick async DMA, and submit cmd2 (waiting on tl_promo) so DMA overlaps completely with GPU compute!
	submitted_cmd2 := false
	if do_split_dma {
		t_pc0 := time.now()
		if sbp_on do mc.sb_prof.n_promo += u64(len(promo_items))
		if !cvk.wait_staging_idle(ctx) do return rebar_partial, false, false
		promo_copy_parallel(mc, pool, ram_experts, promo_items[:], uintptr(ctx.staging_buf.mapped))
		tl_promo, p_ok := cvk.submit_staging_batch_async(ctx, copy_ops[:])
		if !p_ok do return rebar_partial, false, false
		for it in promo_items {
			mc.slots[it.slot_idx].ready_timeline = tl_promo
		}
		promo_acc_us += time.duration_microseconds(time.since(t_pc0))

		cmd2, c2_ok := cvk.begin_compute2(ctx)
		if !c2_ok do return rebar_partial, false, false
		cvk.cmd_compute_barrier(cmd2) // serialize after cmd's writes to hit_x/tmp_act/hit_y/y_gpu
		if !moe_record_hit_groups(
			mc, ctx, qb, cmd2, x_gpu, y_gpu,
			promo_hit_groups[:], promo_hit_tok_idx[:], promo_tok_map, batch_b,
			swiglu_pipe, gather_pipe, scatter_pipe, false,
		) {
			return rebar_partial, false, false
		}
		if !cvk.vk_check(vk.EndCommandBuffer(cmd2), "EndCommandBuffer(moe_promo)") do return rebar_partial, false, false
		if !cvk.submit_compute2_async(ctx, tl_promo) do return rebar_partial, false, false
		submitted_cmd2 = true
	}

	// 3. Pack and CONCURRENTLY evaluate ALL remaining miss expert groups on 8-thread Zen 3 AVX2 pool!
	t_cpu_start := time.now()
	if sbp_on {
		mc.sb_prof.promo_us += promo_acc_us
		mc.sb_prof.bucket_us += time.duration_microseconds(time.diff(t_start, t_gpu_sub)) - (0 if do_split_dma else promo_acc_us)
		mc.sb_prof.record_us += time.duration_microseconds(time.diff(t_gpu_sub, t_cpu_start)) - (promo_acc_us if do_split_dma else 0)
	}
	for cand in miss_cands {
		if is_promoted[cand.expert_id] do continue
		e := int(cand.expert_id)
		b_slice := buckets[offsets[e] : offsets[e] + cand.cnt]
		mc.stats.cpu_misses += u64(cand.cnt)
		off := len(miss_assigns)
		append(&miss_groups, Prefill_Miss_Group{expert_id = cand.expert_id, off = off, cnt = cand.cnt})
		for a in b_slice {
			src_x := x_cpu[int(a.tok) * d_model : (int(a.tok) + 1) * d_model]
			dst_x := mc.miss_x_host[len(miss_assigns) * d_model : (len(miss_assigns) + 1) * d_model]
			copy(dst_x, src_x)
			append(&miss_assigns, a)
		}
	}
	total_misses := len(miss_assigns)
	if sbp_on do mc.sb_prof.n_miss_grps += u64(len(miss_groups))

	if total_misses > 0 {
		job := Prefill_CPU_Job {
			mc          = mc,
			ram_experts = ram_experts,
			groups      = miss_groups[:],
		}
		if len(miss_groups) >= 16 {
			cpu.parallel_for(pool, len(miss_groups), rawptr(&job), prefill_cpu_miss_worker, min_chunk = 1)
		} else {
			cpu.parallel_for(pool, len(miss_groups) * d_ff,    rawptr(&job), prefill_cpu_miss_gu_row_worker,   min_chunk = 32)
			cpu.parallel_for(pool, len(miss_groups) * d_model, rawptr(&job), prefill_cpu_miss_down_row_worker, min_chunk = 64)
		}

		// Scatter-add weighted miss outputs into cpu_partial[0 .. batch_b * d_model)
		part_sl := mc.cpu_partial[:batch_b * d_model]
		mem.zero_slice(part_sl)
		for idx in 0 ..< total_misses {
			a := miss_assigns[idx]
			src := mc.miss_y_host[idx * d_model : (idx + 1) * d_model]
			dst := part_sl[int(a.tok) * d_model : (int(a.tok) + 1) * d_model]
			w := a.wt
			for c in 0 ..< d_model {
				dst[c] += w * src[c]
			}
		}
	}
	mc.stats.cpu_time_us += time.duration_microseconds(time.since(t_cpu_start))
	t_wait0 := time.now()
	if sbp_on do mc.sb_prof.cpu_us += time.duration_microseconds(time.diff(t_cpu_start, t_wait0))

	if submitted_cmd2 {
		if !cvk.wait_compute_both(ctx) do return rebar_partial, false, false
	} else {
		if !cvk.wait_compute(ctx) do return rebar_partial, false, false
	}
	mc.stats.gpu_time_us += time.duration_microseconds(time.since(t_gpu_sub))
	t_tail0 := time.now()
	if use_ts {
		ts: [6]f64
		if cvk.ts_read_us(ctx, ts[:]) {
			k := 1 if max_wait_tl > 0 else 0
			mc.sb_prof.gpu_calls[k] += 1
			for s in 0 ..< 5 do mc.sb_prof.gpu_stage_us[k][s] += ts[s + 1] - ts[s]
		}
	}
	if sbp_on {
		mc.sb_prof.wait_us += time.duration_microseconds(time.diff(t_wait0, t_tail0))
		defer mc.sb_prof.tail_us += time.duration_microseconds(time.since(t_tail0))
	}

	if total_misses > 0 {
		rebar_partial = cvk.rebar_write(ctx, raw_data(mc.cpu_partial), vk.DeviceSize(batch_b * d_model * size_of(f32)))
		has_cpu_miss = true
	}

	// 4. For small microbatches (< 8), update frequency and promote up to 2 frequent misses non-blocking
	// (Skipped when small-B pre-promotion already ran this call, so a layer never promotes twice.)
	if batch_b < 8 && !small_promo {
		promoted := 0
		for grp in miss_groups {
			if promoted >= 2 do break
			key := Expert_Key{layer_idx = layer_idx, expert_id = grp.expert_id}
			if mc.freq[key] < u16(mc.promote_threshold) do continue
			did_p, p_ok := promote_expert_async(mc, ctx, key, ram_experts[grp.expert_id], non_blocking = true)
			if !p_ok do return rebar_partial, has_cpu_miss, false
			if did_p { promoted += 1 } else if mc.free_cursor < mc.num_slots { break }
		}
	}

	mc.stats.overlap_wall_us += time.duration_microseconds(time.since(t_start))
	return rebar_partial, has_cpu_miss, true
}
