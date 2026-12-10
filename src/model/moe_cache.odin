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
	gate_ptr:           rawptr,
	up_ptr:             rawptr,
	down_ptr:           rawptr,
	gate_fmt:           quant.Quant_Format,
	up_fmt:             quant.Quant_Format,
	down_fmt:           quant.Quant_Format,
	gate_bytes:         u64, // total bytes in VRAM slot (for EXL3: align256(trellis)+align256(suh)+align256(svh))
	up_bytes:           u64,
	down_bytes:         u64,
	// Optional EXL3 metadata (nil/0 for GGUF)
	gate_suh_ptr:       rawptr,
	gate_svh_ptr:       rawptr,
	up_suh_ptr:         rawptr,
	up_svh_ptr:         rawptr,
	down_suh_ptr:       rawptr,
	down_svh_ptr:       rawptr,
	gate_trellis_bytes: u64,
	up_trellis_bytes:   u64,
	down_trellis_bytes: u64,
	gate_ka:            u8,
	up_ka:              u8,
	down_ka:            u8,
}

Layer_Expert_Bytes :: struct {
	gate_bytes: u64,
	up_bytes:   u64,
	down_bytes: u64,
}

MAX_CACHE_TIERS :: 8

Cache_Tier :: struct {
	gate_bytes:  vk.DeviceSize, // 256-byte aligned
	up_bytes:    vk.DeviceSize,
	down_bytes:  vk.DeviceSize,
	slot_bytes:  vk.DeviceSize,
	slot_start:  int, // inclusive index into mc.slots
	slot_end:    int, // exclusive index into mc.slots
	free_cursor: int, // [slot_start .. slot_end]
	lru_head:    int,
	lru_tail:    int,
}

Cache_Slot :: struct {
	key:            Expert_Key,
	valid:          bool,
	tier:           u8,
	lru_prev:       int,
	lru_next:       int,
	gate_slice:     cvk.Buffer_Slice,
	up_slice:       cvk.Buffer_Slice,
	down_slice:     cvk.Buffer_Slice,
	gate_fmt:       quant.Quant_Format,
	up_fmt:         quant.Quant_Format,
	down_fmt:       quant.Quant_Format,
	gate_suh_slice: cvk.Buffer_Slice,
	gate_svh_slice: cvk.Buffer_Slice,
	up_suh_slice:   cvk.Buffer_Slice,
	up_svh_slice:   cvk.Buffer_Slice,
	down_suh_slice: cvk.Buffer_Slice,
	down_svh_slice: cvk.Buffer_Slice,
	gate_ka:        u8,
	up_ka:          u8,
	down_ka:        u8,
	ready_timeline: u64,
}

@(private)
is_exl3_fmt :: proc(f: quant.Quant_Format) -> bool {
	return f == .EXL3_MCG || f == .EXL3_MUL1
}

@(private)
exl3_cb_of :: proc(f: quant.Quant_Format) -> quant.Exl3_Codebook {
	return .MUL1 if f == .EXL3_MUL1 else .MCG
}

@(private)
slot_bind_desc :: proc(s: ^Cache_Slot, desc: Expert_RAM_Desc, d_model, d_ff: u32) {
	s.gate_fmt = desc.gate_fmt
	s.up_fmt = desc.up_fmt
	s.down_fmt = desc.down_fmt
	s.gate_ka = desc.gate_ka
	s.up_ka = desc.up_ka
	s.down_ka = desc.down_ka
	if is_exl3_fmt(desc.gate_fmt) {
		gt := align256(vk.DeviceSize(desc.gate_trellis_bytes))
		gsu := align256(vk.DeviceSize(d_model * 2))
		gsv := vk.DeviceSize(d_ff * 2)
		s.gate_slice.range = vk.DeviceSize(desc.gate_trellis_bytes)
		s.gate_suh_slice = cvk.Buffer_Slice{buf = s.gate_slice.buf, offset = s.gate_slice.offset + gt, range = vk.DeviceSize(d_model * 2)}
		s.gate_svh_slice = cvk.Buffer_Slice{buf = s.gate_slice.buf, offset = s.gate_slice.offset + gt + gsu, range = gsv}

		ut := align256(vk.DeviceSize(desc.up_trellis_bytes))
		s.up_slice.range = vk.DeviceSize(desc.up_trellis_bytes)
		s.up_suh_slice = cvk.Buffer_Slice{buf = s.up_slice.buf, offset = s.up_slice.offset + ut, range = vk.DeviceSize(d_model * 2)}
		s.up_svh_slice = cvk.Buffer_Slice{buf = s.up_slice.buf, offset = s.up_slice.offset + ut + gsu, range = gsv}

		dt := align256(vk.DeviceSize(desc.down_trellis_bytes))
		dsu := align256(vk.DeviceSize(d_ff * 2))
		dsv := vk.DeviceSize(d_model * 2)
		s.down_slice.range = vk.DeviceSize(desc.down_trellis_bytes)
		s.down_suh_slice = cvk.Buffer_Slice{buf = s.down_slice.buf, offset = s.down_slice.offset + dt, range = vk.DeviceSize(d_ff * 2)}
		s.down_svh_slice = cvk.Buffer_Slice{buf = s.down_slice.buf, offset = s.down_slice.offset + dt + dsu, range = dsv}
	} else {
		s.gate_slice.range = vk.DeviceSize(desc.gate_bytes)
		s.up_slice.range = vk.DeviceSize(desc.up_bytes)
		s.down_slice.range = vk.DeviceSize(desc.down_bytes)
	}
}

@(private)
slot_tv_gate :: proc(s: ^Cache_Slot, d_model, d_ff: u32) -> quant.Tensor_View {
	return quant.Tensor_View{format = s.gate_fmt, slice = s.gate_slice, rows = d_ff, cols = d_model, exl3_suh = s.gate_suh_slice, exl3_svh = s.gate_svh_slice, exl3_ka = s.gate_ka}
}
@(private)
slot_tv_up :: proc(s: ^Cache_Slot, d_model, d_ff: u32) -> quant.Tensor_View {
	return quant.Tensor_View{format = s.up_fmt, slice = s.up_slice, rows = d_ff, cols = d_model, exl3_suh = s.up_suh_slice, exl3_svh = s.up_svh_slice, exl3_ka = s.up_ka}
}
@(private)
slot_tv_down :: proc(s: ^Cache_Slot, d_model, d_ff: u32) -> quant.Tensor_View {
	return quant.Tensor_View{format = s.down_fmt, slice = s.down_slice, rows = d_model, cols = d_ff, exl3_suh = s.down_suh_slice, exl3_svh = s.down_svh_slice, exl3_ka = s.down_ka}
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

// Prefill GPU timestamps (env CHUD_PREFILL_TS=1, B > 8 forward calls only). qwen4_forward_batch_ext owns the
// query ring and sets `base` per layer; moe_forward_prefill writes its two command buffers' start/end into it.
// Queries per layer: base+0/1 dense cmd, base+2/3 MoE cmd, base+4/5 split-DMA promo cmd (cmd2),
// base+6/7 the DeltaNet recurrent-step dispatch inside the dense cmd (DeltaNet layers only).
PF_TS_FIRST      :: 8  // queries 0..5 belong to the small-B CHUD_MOE_TS profiler
PF_TS_PER_LAYER  :: 8
PF_TS_HEAD       :: PF_TS_FIRST + 2 * PF_TS_PER_LAYER // head cmd start/end
Prefill_Gpu_Prof :: struct {
	enabled:  bool,
	dispatch: bool,    // CHUD_PREFILL_TS=2: also per-dispatch breakdown of the dense + MoE cmds (cvk dprof)
	base:     int,     // query base for the layer being recorded, -1 = off
	wrote:    [4]bool, // dense, MoE, cmd2, DeltaNet step written for the layer at `base`
	chunks:   u64,
	dense_us: f64,     // sum of dense (DeltaNet / QSA + router) cmd durations
	moe_us:   f64,     // sum of MoE + cmd2 durations
	head_us:  f64,
	dn_us:    f64,     // (subset of dense_us) DeltaNet recurrent-step dispatch
	busy_us:  f64,     // union of all intervals
	span_us:  f64,     // first dense start -> head end
}

// moe_forward_prefill breakdown for large prefill chunks (B >= 8)
MoE_Prefill_Prof :: struct {
	calls:        u64,
	n_promo:      u64,
	n_hit_groups: u64,
	n_miss_grps:  u64,
	n_hit_toks:   u64,
	n_miss_toks:  u64,
	bucket_us:    f64,
	promo_us:     f64,
	record_us:    f64,
	pack_us:      f64,
	cpu_us:       f64,
	scatter_us:   f64,
	wait_us:      f64,
	tail_us:      f64,
}

MAX_BATCH_EXPS :: 16
// Prefill microbatch ("chunk") size. Activation and MoE scratch buffers are sized for it at load, so it is
// read once per load: set `prefill_chunk` (--prefill-chunk / profile "prefill_chunk") before loading.
// Larger chunks give each missed expert more tokens per trellis/quant decode on the CPU and halve per-chunk
// overheads, at ~0.6 MiB of VRAM per extra token (qwen4exp: ~442 KiB activations + 176 KiB MoE scratch).
DEFAULT_PREFILL_CHUNK :: 256
MIN_PREFILL_CHUNK     :: 64
MAX_PREFILL_TOKENS    :: 1024 // upper bound for prefill_chunk
prefill_chunk: int = DEFAULT_PREFILL_CHUNK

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
	fused_small_b:     bool, // BDA-unified grouped gate/up/down dispatches for B < 8 (env CHUD_FUSED_MOE=0 disables)
	split_dma:         bool, // submit resident hits before promo copy+DMA (env CHUD_MOE_SPLIT_DMA=0 disables)
	// GPU-routed resident hits for 2 <= B <= 4 (default on; env CHUD_GPU_ROUTE=0 disables): moe_route_plan + an indirect hits cmd
	// run right after the dense cmd; the CPU only does bookkeeping, promotions and misses. slot_map mirrors `lookup`.
	gpu_route:         bool,
	slot_map:          []i32,      // [SLOT_MAP_LAYERS * 256] slot index of (layer, expert), -1 = not cached
	route_buf:         cvk.Buffer, // moe_route_plan output (ROUTE_BUF_BYTES)
	use_cpu_q8k:          bool, // Zen 3 AVX2 integer Q8_K dot products for CPU MoE misses (env CHUD_CPU_Q8K=0 disables)
	silu_skip_thresh:     f32,  // Skip CPU `up` row when gate <= thresh (env CHUD_SILU_SKIP; <= -99 disables)
	gpu_ts_enabled:    bool, // per-layer GPU timestamp queries (env CHUD_MOE_TS=1 enables; forces sync wait)
	pf_gpu:            Prefill_Gpu_Prof, // prefill GPU timestamps (env CHUD_PREFILL_TS=1)
	ephem_enabled:        bool, // ephemeral VRAM streaming for prefill & small-B misses (env CHUD_EPHEM_PREFILL=0 disables)
	prefill_evict:        bool, // legacy prefill persistent eviction + freq/LRU updates (env CHUD_PREFILL_EVICT=1 enables)
	ephem_in_flight:      bool,
	ephem_bank_in_flight: [2]bool,
	ephem_bank:           int,
	small_b_ephem:        int,  // max cold misses/layer streamed to ping-pong ephem_buf at 2<=B<8 (env CHUD_SMALLB_EPHEM)
	ephem_slots:          int,
	ephem_buf:            cvk.Buffer,

	slab_alloc:        cvk.Slab_Allocator,
	slots:             []Cache_Slot,
	tiers:             [MAX_CACHE_TIERS]Cache_Tier,
	num_tiers:         int,
	layer_tier:        [64]u8,
	lookup:            map[Expert_Key]int,
	// TinyLFU-style admission: decayed use counts for every routed expert (hits and misses).
	// When the cache is full a miss may only evict the LRU victim if it is strictly hotter.
	freq:              map[Expert_Key]u16,
	freq_events:       int,
	freq_window:       int,  // halve all counts after this many bumps (0 = admission disabled)
	layer_cached:      [64]int,

	// Batched scratch buffers for decode & prefill GPU expert execution
	tmp_gate:          cvk.Buffer, // [max_prefill_tokens * 8 * d_ff]
	tmp_up:            cvk.Buffer, // [max_prefill_tokens * 8 * d_ff]
	tmp_act:           cvk.Buffer, // [max_prefill_tokens * 8 * d_ff]
	hit_x_buf:         cvk.Buffer, // [max_prefill_tokens * 8 * d_model]
	hit_y_buf:         cvk.Buffer, // [max_prefill_tokens * 8 * d_model]

	// Batched scratch buffers for CPU miss execution (decode + grouped prefill)
	cpu_gate:          []f32, // [MAX_BATCH_EXPS * d_ff]
	cpu_up:            []f32, // [MAX_BATCH_EXPS * d_ff]
	cpu_act:           []f32, // [MAX_BATCH_EXPS * d_ff]
	cpu_partial:       []f32, // [max_prefill_tokens * d_model]
	miss_x_host:       []f32, // [max_prefill_tokens * 8 * d_model]
	miss_g_host:       []f32, // [max_prefill_tokens * 8 * d_ff]
	miss_u_host:       []f32, // [max_prefill_tokens * 8 * d_ff]
	miss_y_host:       []f32, // [max_prefill_tokens * 8 * d_model]
	cpu_x_q8:          []u8,  // [max_prefill_tokens * (d_model/256) * Q8_K_BLOCK_BYTES]
	cpu_act_q8:        []u8,  // [max_assigns * (d_ff/256) * Q8_K_BLOCK_BYTES]
	promo_buf:         []u8,

	stats:             MoE_Cache_Stats,
	sb_prof:           MoE_SmallB_Prof,
	pf_prof:           MoE_Prefill_Prof,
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
	max_prefill_tokens: int = DEFAULT_PREFILL_CHUNK,
	layer_specs: []Layer_Expert_Bytes = nil,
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
	mc.gpu_route = true
	if env, found := os.lookup_env("CHUD_GPU_ROUTE", context.temp_allocator); found {
		mc.gpu_route = env != "0"
		fmt.printf("[moe] GPU-routed small-B hits = %v (CHUD_GPU_ROUTE)\n", mc.gpu_route)
	}
	mc.split_dma = true
	if env, found := os.lookup_env("CHUD_MOE_SPLIT_DMA", context.temp_allocator); found {
		mc.split_dma = env != "0"
		fmt.printf("[moe] split_dma = %v (CHUD_MOE_SPLIT_DMA)\n", mc.split_dma)
	}
	mc.use_cpu_q8k = (d_model % 256 == 0) && (d_ff % 256 == 0)
	if env, found := os.lookup_env("CHUD_CPU_Q8K", context.temp_allocator); found {
		mc.use_cpu_q8k = (env != "0") && (d_model % 256 == 0) && (d_ff % 256 == 0)
		fmt.printf("[moe] use_cpu_q8k = %v (CHUD_CPU_Q8K)\n", mc.use_cpu_q8k)
	}
	mc.silu_skip_thresh = -3.0 // silu(-3.0) = -0.142; tunable via CHUD_SILU_SKIP (-100 disables)
	if env, found := os.lookup_env("CHUD_SILU_SKIP", context.temp_allocator); found {
		if v, v_ok := strconv.parse_f64(env); v_ok {
			mc.silu_skip_thresh = f32(v)
			fmt.printf("[moe] silu_skip_thresh = %.2f (CHUD_SILU_SKIP)\n", v)
		}
	}
	if env, found := os.lookup_env("CHUD_MOE_TS", context.temp_allocator); found && env != "0" {
		mc.gpu_ts_enabled = true
	}
	mc.pf_gpu.base = -1
	if env, found := os.lookup_env("CHUD_PREFILL_TS", context.temp_allocator); found && env != "0" {
		mc.pf_gpu.enabled = true
		mc.pf_gpu.dispatch = env == "2"
		fmt.printf("[moe] prefill GPU timestamps on (CHUD_PREFILL_TS=%s)\n", env)
	}
	mc.ephem_enabled = (budget_mib >= 512 && max_prefill_tokens >= 64)
	if env, found := os.lookup_env("CHUD_EPHEM_PREFILL", context.temp_allocator); found {
		mc.ephem_enabled = (env != "0") && (budget_mib >= 512 && max_prefill_tokens >= 64)
		fmt.printf("[moe] ephem_prefill = %v (CHUD_EPHEM_PREFILL)\n", mc.ephem_enabled)
	}
	mc.prefill_evict = false
	if env, found := os.lookup_env("CHUD_PREFILL_EVICT", context.temp_allocator); found {
		mc.prefill_evict = (env != "0")
		fmt.printf("[moe] prefill_evict = %v (CHUD_PREFILL_EVICT)\n", mc.prefill_evict)
	}
	mc.small_b_ephem = 0 // opt-in via CHUD_SMALLB_EPHEM=N (measured net-slower on DDR4+PCIe vs Zen 3 AVX2)
	if env, found := os.lookup_env("CHUD_SMALLB_EPHEM", context.temp_allocator); found {
		if v, v_ok := strconv.parse_int(env); v_ok && v >= 0 {
			mc.small_b_ephem = v
			fmt.printf("[moe] small_b_ephem = %d (CHUD_SMALLB_EPHEM)\n", v)
		}
	}

	budget_bytes := vk.DeviceSize(budget_mib) * 1024 * 1024

	// Group layers into exact-size VRAM tiers so smaller quant layers (e.g. IQ3_XXS 1224 KiB)
	// don't waste VRAM padded to the largest quant layer (e.g. Q4_K 1664 KiB).
	tier_layers: [MAX_CACHE_TIERS]int
	if len(layer_specs) > 0 && len(layer_specs) <= len(mc.layer_tier) {
		for spec, l in layer_specs {
			gb := align256(vk.DeviceSize(spec.gate_bytes))
			ub := align256(vk.DeviceSize(spec.up_bytes))
			db := align256(vk.DeviceSize(spec.down_bytes))
			found_t := -1
			for ti in 0 ..< mc.num_tiers {
				if mc.tiers[ti].gate_bytes == gb && mc.tiers[ti].up_bytes == ub && mc.tiers[ti].down_bytes == db {
					found_t = ti
					break
				}
			}
			if found_t < 0 {
				if mc.num_tiers < MAX_CACHE_TIERS {
					found_t = mc.num_tiers
					mc.tiers[found_t] = Cache_Tier {
						gate_bytes = gb,
						up_bytes   = ub,
						down_bytes = db,
						slot_bytes = gb + ub + db,
						lru_head   = -1,
						lru_tail   = -1,
					}
					mc.num_tiers += 1
				} else {
					// Fallback: collapse to single max-sized tier if > MAX_CACHE_TIERS distinct sizes
					mc.num_tiers = 0
					break
				}
			}
			mc.layer_tier[l] = u8(found_t)
			tier_layers[found_t] += 1
		}
	}
	if mc.num_tiers == 0 {
		mc.num_tiers = 1
		mc.tiers[0] = Cache_Tier {
			gate_bytes = mc.max_gate_bytes,
			up_bytes   = mc.max_up_bytes,
			down_bytes = mc.max_down_bytes,
			slot_bytes = mc.slot_bytes,
			lru_head   = -1,
			lru_tail   = -1,
		}
		tier_layers[0] = 1
		for l in 0 ..< len(mc.layer_tier) do mc.layer_tier[l] = 0
	}

	// Allocate slots across tiers within budget_bytes.
	// CHUD_TIER_BIAS controls per-layer slot weighting by (max_slot_bytes / slot_bytes)^bias:
	//   0.0 = equal slots/layer, +0.5 (default) = favor smaller tiers for more total VRAM slots,
	//   -0.5 = favor heavier Q4_K/IQ4_XS tiers with higher CPU miss cost.
	tier_bias: f64 = 0.5
	if env, found := os.lookup_env("CHUD_TIER_BIAS", context.temp_allocator); found {
		if v, v_ok := strconv.parse_f64(env); v_ok {
			tier_bias = v
			fmt.printf("[moe] tier_bias = %.2f (CHUD_TIER_BIAS)\n", v)
		}
	}
	max_tier_sz: vk.DeviceSize = 1
	for ti in 0 ..< mc.num_tiers {
		if mc.tiers[ti].slot_bytes > max_tier_sz do max_tier_sz = mc.tiers[ti].slot_bytes
	}
	tier_w: [MAX_CACHE_TIERS]f64
	weighted_bytes: f64 = 0.0
	for ti in 0 ..< mc.num_tiers {
		w := 1.0
		if tier_bias != 0.0 && mc.num_tiers > 1 {
			w = math.pow(f64(max_tier_sz) / f64(mc.tiers[ti].slot_bytes), tier_bias)
		}
		tier_w[ti] = f64(tier_layers[ti]) * w
		weighted_bytes += tier_w[ti] * f64(mc.tiers[ti].slot_bytes)
	}
	tier_slots: [MAX_CACHE_TIERS]int
	used_bytes: vk.DeviceSize = 0
	num_slots := 0
	for ti in 0 ..< mc.num_tiers {
		cnt := int((f64(budget_bytes) * tier_w[ti]) / weighted_bytes)
		if cnt < 1 do cnt = 1
		tier_slots[ti] = cnt
		used_bytes += vk.DeviceSize(cnt) * mc.tiers[ti].slot_bytes
		num_slots += cnt
	}
	// Trim if rounding exceeded budget_bytes, or spend leftover budget on smallest tier
	for used_bytes > budget_bytes {
		best_t := -1
		for ti in 0 ..< mc.num_tiers {
			if tier_slots[ti] > 1 && (best_t < 0 || mc.tiers[ti].slot_bytes > mc.tiers[best_t].slot_bytes) {
				best_t = ti
			}
		}
		if best_t < 0 do break
		tier_slots[best_t] -= 1
		used_bytes -= mc.tiers[best_t].slot_bytes
		num_slots -= 1
	}
	small_t := 0
	for ti in 1 ..< mc.num_tiers {
		if mc.tiers[ti].slot_bytes < mc.tiers[small_t].slot_bytes {
			small_t = ti
		}
	}
	for used_bytes + mc.tiers[small_t].slot_bytes <= budget_bytes {
		tier_slots[small_t] += 1
		used_bytes += mc.tiers[small_t].slot_bytes
		num_slots += 1
	}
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
	ephem_cap := 0
	if mc.ephem_enabled {
		ephem_bytes := min(vk.DeviceSize(48 * 1024 * 1024), ctx.staging_buf.size / cvk.STAGING_SLOTS)
		ephem_cap = int(ephem_bytes / mc.slot_bytes)
		if ephem_cap > 0 {
			e_ok: bool
			mc.ephem_buf, e_ok = cvk.create_buffer(ctx, vk.DeviceSize(ephem_cap) * mc.slot_bytes, .VRAM_LOCAL)
			if e_ok {
				mc.ephem_slots = ephem_cap
			} else {
				mc.ephem_enabled = false
				ephem_cap = 0
			}
		} else {
			mc.ephem_enabled = false
		}
	}

	mc.slab_alloc = cvk.slab_init(slab_pool, slab_sz)
	// Size the last slab to what is left: otherwise the configured budget is rounded up to whole 512 MiB slabs
	// (a 3712 MiB cache took 4096 MiB of VRAM).
	for ti in 0 ..< mc.num_tiers {
		aligned := (mc.tiers[ti].slot_bytes + cvk.POOL_ALIGN - 1) & ~(cvk.POOL_ALIGN - 1)
		mc.slab_alloc.reserve += vk.DeviceSize(tier_slots[ti]) * aligned
	}
	mc.slots = make([]Cache_Slot, num_slots + mc.ephem_slots)
	mc.lookup = make(map[Expert_Key]int, num_slots * 2)
	mc.slot_map = make([]i32, SLOT_MAP_LAYERS * 256)
	for i in 0 ..< len(mc.slot_map) do mc.slot_map[i] = -1
	mc.freq = make(map[Expert_Key]u16, num_slots * 4)
	mc.freq_window = num_slots * 16
	if env, found := os.lookup_env("CHUD_MOE_ADMIT", context.temp_allocator); found && env == "0" {
		mc.freq_window = 0
		fmt.println("[moe] LFU admission disabled (CHUD_MOE_ADMIT=0)")
	}

	slot_cur := 0
	for ti in 0 ..< mc.num_tiers {
		t := &mc.tiers[ti]
		t.slot_start = slot_cur
		t.free_cursor = slot_cur
		t.slot_end = slot_cur + tier_slots[ti]
		for _ in 0 ..< tier_slots[ti] {
			full_sl, s_ok := cvk.slab_alloc(ctx, &mc.slab_alloc, t.slot_bytes)
			if !s_ok {
				fmt.eprintf("[moe_cache ERROR] Failed to allocate VRAM slot %d/%d\n", slot_cur, num_slots)
				moe_cache_destroy(ctx, &mc)
				return mc, false
			}
			mc.slots[slot_cur] = Cache_Slot {
				tier       = u8(ti),
				lru_prev   = -1,
				lru_next   = -1,
				gate_slice = cvk.Buffer_Slice{buf = full_sl.buf, offset = full_sl.offset, range = t.gate_bytes, mapped = full_sl.mapped, device_addr = full_sl.device_addr},
				up_slice   = cvk.Buffer_Slice{buf = full_sl.buf, offset = full_sl.offset + t.gate_bytes, range = t.up_bytes, device_addr = full_sl.device_addr + vk.DeviceAddress(t.gate_bytes)},
				down_slice = cvk.Buffer_Slice{buf = full_sl.buf, offset = full_sl.offset + t.gate_bytes + t.up_bytes, range = t.down_bytes, device_addr = full_sl.device_addr + vk.DeviceAddress(t.gate_bytes + t.up_bytes)},
			}
			slot_cur += 1
		}
	}
	if mc.num_tiers > 1 {
		fmt.printf("[moe] Tiered VRAM cache: %d tiers -> %d total slots (", mc.num_tiers, num_slots)
		for ti in 0 ..< mc.num_tiers {
			if ti > 0 do fmt.print(", ")
			fmt.printf("%d×%.0fKiB", tier_slots[ti], f64(mc.tiers[ti].slot_bytes) / 1024.0)
		}
		fmt.println(")")
	}
	for j in 0 ..< mc.ephem_slots {
		off := vk.DeviceSize(j) * mc.slot_bytes
		addr := mc.ephem_buf.device_addr + vk.DeviceAddress(off)
		mc.slots[num_slots + j] = Cache_Slot {
			lru_prev   = -1,
			lru_next   = -1,
			gate_slice = cvk.Buffer_Slice{buf = mc.ephem_buf.handle, offset = off, range = mc.max_gate_bytes, device_addr = addr},
			up_slice   = cvk.Buffer_Slice{buf = mc.ephem_buf.handle, offset = off + mc.max_gate_bytes, range = mc.max_up_bytes, device_addr = addr + vk.DeviceAddress(mc.max_gate_bytes)},
			down_slice = cvk.Buffer_Slice{buf = mc.ephem_buf.handle, offset = off + mc.max_gate_bytes + mc.max_up_bytes, range = mc.max_down_bytes, device_addr = addr + vk.DeviceAddress(mc.max_gate_bytes + mc.max_up_bytes)},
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
	mc.cpu_x_q8    = make([]u8, max_prefill_tokens * max(int(d_model) / 256, 1) * quant.Q8_K_BLOCK_BYTES)
	mc.cpu_act_q8  = make([]u8, max_assigns * max(int(d_ff) / 256, 1) * quant.Q8_K_BLOCK_BYTES)
	mc.promo_buf   = make([]u8, int(mc.slot_bytes))

	return mc, true
}

moe_cache_mark_synced :: proc(mc: ^MoE_Cache) {
	mc.ephem_in_flight = false
	mc.ephem_bank_in_flight = {}
}

moe_cache_destroy :: proc(ctx: ^cvk.Context, mc: ^MoE_Cache) {
	cvk.destroy_buffer(ctx, &mc.ephem_buf)
	cvk.destroy_buffer(ctx, &mc.tmp_gate)
	cvk.destroy_buffer(ctx, &mc.tmp_up)
	cvk.destroy_buffer(ctx, &mc.tmp_act)
	cvk.destroy_buffer(ctx, &mc.hit_x_buf)
	cvk.destroy_buffer(ctx, &mc.hit_y_buf)
	cvk.destroy_buffer(ctx, &mc.route_buf)
	cvk.slab_destroy(ctx, &mc.slab_alloc)
	delete(mc.slots)
	delete(mc.lookup)
	delete(mc.slot_map)
	delete(mc.freq)
	delete(mc.cpu_gate)
	delete(mc.cpu_up)
	delete(mc.cpu_act)
	delete(mc.cpu_partial)
	delete(mc.miss_x_host)
	delete(mc.miss_g_host)
	delete(mc.miss_u_host)
	delete(mc.miss_y_host)
	delete(mc.cpu_x_q8)
	delete(mc.cpu_act_q8)
	delete(mc.promo_buf)
}

SLOT_MAP_LAYERS :: 64
ROUTE_BUF_BYTES :: 5120 // moe_route_plan output: args, assignments, tok_map @512, gu1/gu/dn1/dn tables @1024/2048/3072/4096

@(private)
lookup_set :: proc(mc: ^MoE_Cache, key: Expert_Key, slot_idx: int) {
	mc.lookup[key] = slot_idx
	if int(key.layer_idx) < SLOT_MAP_LAYERS && key.expert_id < 256 {
		mc.slot_map[int(key.layer_idx) * 256 + int(key.expert_id)] = i32(slot_idx)
	}
}

@(private)
lookup_del :: proc(mc: ^MoE_Cache, key: Expert_Key) {
	delete_key(&mc.lookup, key)
	if int(key.layer_idx) < SLOT_MAP_LAYERS && key.expert_id < 256 {
		mc.slot_map[int(key.layer_idx) * 256 + int(key.expert_id)] = -1
	}
}

// True if this layer's MoE can take the GPU-routed hit path for `batch_b` tokens.
moe_gpu_route_ok :: proc(mc: ^MoE_Cache, qb: ^quant.Quant_Backend, layer_idx: u16, batch_b, top_k, n_exp: int, ram_experts: []Expert_RAM_Desc) -> bool {
	if !mc.gpu_route || !mc.fused_small_b || mc.gpu_ts_enabled || mc.pf_gpu.base >= 0 do return false
	if batch_b < 2 || batch_b > 4 || top_k > 8 || n_exp != 256 || int(layer_idx) >= SLOT_MAP_LAYERS || len(ram_experts) == 0 do return false
	d := ram_experts[0]
	if d.gate_fmt != d.up_fmt do return false
	vg, f1 := qb.vtables[d.gate_fmt]
	vd, f2 := qb.vtables[d.down_fmt]
	return f1 && f2 && len(vg.moe_gu_shader) > 0 && len(vg.moe_gu1_shader) > 0 && len(vd.moe_dn_shader) > 0 && len(vd.moe_dn1_shader) > 0
}

// Records moe_route_plan for `layer_idx` into the dense cmd (router logits -> route_buf). The slot row only lists
// experts whose slot is valid and whose promotion DMA has completed; anything else is planned as a miss.
moe_record_route_plan :: proc(mc: ^MoE_Cache, ctx: ^cvk.Context, cmd: vk.CommandBuffer, layer_idx: u16, logits: cvk.Buffer_Slice, batch_b, top_k: int) -> bool {
	if mc.route_buf.handle == 0 {
		b, ok := cvk.create_buffer(ctx, ROUTE_BUF_BYTES, .VRAM_LOCAL)
		if !ok do return false
		mc.route_buf = b
	}
	row: [256 * 6]u32
	base := int(layer_idx) * 256
	for e in 0 ..< 256 {
		si := mc.slot_map[base + e]
		if si < 0 do continue
		s := &mc.slots[si]
		if !s.valid do continue
		if s.ready_timeline > 0 {
			if !cvk.is_timeline_complete(ctx, s.ready_timeline) do continue
			s.ready_timeline = 0
		}
		g := u64(s.gate_slice.device_addr)
		u := u64(s.up_slice.device_addr)
		d := u64(s.down_slice.device_addr)
		row[e * 6 + 0] = u32(g); row[e * 6 + 1] = u32(g >> 32)
		row[e * 6 + 2] = u32(u); row[e * 6 + 3] = u32(u >> 32)
		row[e * 6 + 4] = u32(d); row[e * 6 + 5] = u32(d >> 32)
	}
	slots_sl := cvk.rebar_write(ctx, &row[0], size_of(row))
	pipe := cvk.get_pipeline(ctx, "moe_route_plan", 3, 16, true) or_return
	Plan_Push :: struct { batch, top_k, gx_gu, gx_dn: u32 }
	pp := Plan_Push{u32(batch_b), u32(top_k), (mc.d_ff + 1) / 2, (mc.d_model + quant.MOE_DN_ROWS_PER_WG - 1) / quant.MOE_DN_ROWS_PER_WG}
	bufs := [3]cvk.Buffer_Slice{logits, slots_sl, cvk.buffer_full_slice(&mc.route_buf)}
	if !cvk.cmd_dispatch(ctx, cmd, pipe, bufs[:], &pp, size_of(Plan_Push), 1) do return false
	cvk.cmd_compute_indirect_barrier(cmd)
	return true
}

// Records the GPU-routed hits of one layer (shared expert + indirect moe_gu1/gu/dn1/dn over route_buf's tables +
// scatter): y = y_shexp * sigmoid(shg) + sum_hits w * expert(x). Valid in any order after moe_record_route_plan.
moe_record_gpu_hits :: proc(
	mc: ^MoE_Cache, ctx: ^cvk.Context, qb: ^quant.Quant_Backend, cmd: vk.CommandBuffer,
	gate_fmt, down_fmt: quant.Quant_Format,
	x_gpu, y_gpu, shexp_gate_gpu: cvk.Buffer_Slice, shexp: Shared_Expert_GPU, batch_b: int,
) -> bool {
	MAX_ROWS :: 32
	d_ff := int(mc.d_ff)
	d_model := int(mc.d_model)
	rb := &mc.route_buf
	args := proc(rb: ^cvk.Buffer, i: int) -> cvk.Buffer_Slice { return cvk.buffer_sub_slice(rb, vk.DeviceSize(16 * i), 16) }
	tab := proc(rb: ^cvk.Buffer, i: int) -> cvk.Buffer_Slice { return cvk.buffer_sub_slice(rb, vk.DeviceSize(1024 * (i + 1)), 1024) }
	tok_map := cvk.buffer_sub_slice(rb, 512, 256)
	act_sl := cvk.buffer_sub_slice(&mc.tmp_act, 0, vk.DeviceSize(MAX_ROWS * d_ff * size_of(f32)))
	hit_y_sl := cvk.buffer_sub_slice(&mc.hit_y_buf, 0, vk.DeviceSize(MAX_ROWS * d_model * size_of(f32)))
	sh_g := cvk.buffer_sub_slice(&mc.tmp_gate, 0, vk.DeviceSize(batch_b * d_ff * size_of(f32)))
	sh_u := cvk.buffer_sub_slice(&mc.tmp_up,   0, vk.DeviceSize(batch_b * d_ff * size_of(f32)))
	sh_a := cvk.buffer_sub_slice(&mc.tmp_act,  vk.DeviceSize(MAX_ROWS * d_ff * size_of(f32)), vk.DeviceSize(batch_b * d_ff * size_of(f32)))
	swiglu_pipe  := cvk.get_pipeline(ctx, "swiglu", 3, size_of(u32), true) or_return
	scatter_pipe := cvk.get_pipeline(ctx, "moe_scatter_add", 4, 4 * size_of(u32), true) or_return

	cvk.cmd_compute_barrier(cmd)
	if shexp.enabled {
		if !quant.gpu_gemv(qb, ctx, cmd, shexp.gate, x_gpu, sh_g, u32(batch_b), 1.0, false) do return false
		if !quant.gpu_gemv(qb, ctx, cmd, shexp.up,   x_gpu, sh_u, u32(batch_b), 1.0, false) do return false
	}
	if !quant.gpu_moe_grouped_indirect(qb, ctx, cmd, gate_fmt, true, true,  tab(rb, 0), x_gpu, act_sl, args(rb, 0), mc.d_ff, mc.d_model) do return false
	if !quant.gpu_moe_grouped_indirect(qb, ctx, cmd, gate_fmt, true, false, tab(rb, 1), x_gpu, act_sl, args(rb, 1), mc.d_ff, mc.d_model) do return false
	cvk.cmd_compute_barrier(cmd)
	if shexp.enabled {
		n_sh := u32(batch_b * d_ff)
		sw_b := [3]cvk.Buffer_Slice{sh_g, sh_u, sh_a}
		if !cvk.cmd_dispatch(ctx, cmd, swiglu_pipe, sw_b[:], &n_sh, size_of(u32), (n_sh + 255) / 256) do return false
	}
	if !quant.gpu_moe_grouped_indirect(qb, ctx, cmd, down_fmt, false, true,  tab(rb, 2), act_sl, hit_y_sl, args(rb, 2), mc.d_model, mc.d_ff) do return false
	if !quant.gpu_moe_grouped_indirect(qb, ctx, cmd, down_fmt, false, false, tab(rb, 3), act_sl, hit_y_sl, args(rb, 3), mc.d_model, mc.d_ff) do return false
	cvk.cmd_compute_barrier(cmd)
	scale_mode: u32 = 3
	if shexp.enabled {
		if !quant.gpu_gemv(qb, ctx, cmd, shexp.down, sh_a, y_gpu, u32(batch_b), 1.0, false) do return false
		cvk.cmd_compute_barrier(cmd)
		scale_mode = 1
	}
	Scatter_Push :: struct { dim, max_k, scale_mode: u32, const_scale: f32 }
	sp := Scatter_Push{dim = mc.d_model, max_k = 8, scale_mode = scale_mode, const_scale = 1.0}
	sc_bufs := [4]cvk.Buffer_Slice{y_gpu, hit_y_sl, tok_map, shexp_gate_gpu}
	if !cvk.cmd_dispatch(ctx, cmd, scatter_pipe, sc_bufs[:], &sp, size_of(Scatter_Push), (mc.d_model + 255) / 256, u32(batch_b), 1) do return false
	cvk.cmd_compute_barrier(cmd)
	return true
}

@(private)
layer_tier_ptr :: proc(mc: ^MoE_Cache, layer_idx: u16) -> ^Cache_Tier {
	ti := int(mc.layer_tier[layer_idx]) if int(layer_idx) < len(mc.layer_tier) else 0
	return &mc.tiers[ti]
}

@(private)
lru_detach :: proc(mc: ^MoE_Cache, idx: int) {
	s := &mc.slots[idx]
	t := &mc.tiers[s.tier]
	if s.lru_prev != -1 {
		mc.slots[s.lru_prev].lru_next = s.lru_next
	} else if t.lru_head == idx {
		t.lru_head = s.lru_next
	}
	if s.lru_next != -1 {
		mc.slots[s.lru_next].lru_prev = s.lru_prev
	} else if t.lru_tail == idx {
		t.lru_tail = s.lru_prev
	}
	s.lru_prev = -1
	s.lru_next = -1
}

@(private)
lru_push_front :: proc(mc: ^MoE_Cache, idx: int) {
	s := &mc.slots[idx]
	t := &mc.tiers[s.tier]
	s.lru_prev = -1
	s.lru_next = t.lru_head
	if t.lru_head != -1 {
		mc.slots[t.lru_head].lru_prev = idx
	}
	t.lru_head = idx
	if t.lru_tail == -1 {
		t.lru_tail = idx
	}
}

@(private)
lru_touch :: proc(mc: ^MoE_Cache, idx: int) {
	t := &mc.tiers[mc.slots[idx].tier]
	if t.lru_head == idx do return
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
	t := layer_tier_ptr(mc, key.layer_idx)
	if t.free_cursor >= t.slot_end && !moe_admit(mc, key, t.lru_tail) do return false, true
	if non_blocking && ctx.timeline_val > 0 && !cvk.is_timeline_complete(ctx, ctx.timeline_val) {
		return false, true
	}

	slot_idx: int
	if t.free_cursor < t.slot_end {
		slot_idx = t.free_cursor
		t.free_cursor += 1
	} else {
		// Evict LRU tail of this size tier
		slot_idx = t.lru_tail
		old_key := mc.slots[slot_idx].key
		lookup_del(mc, old_key)
		if int(old_key.layer_idx) < len(mc.layer_cached) {
			mc.layer_cached[old_key.layer_idx] -= 1
		}
		lru_detach(mc, slot_idx)
		mc.stats.evictions += 1
	}

	// Pack (gate, up, down) contiguously into promo_buf for a single DMA copy using tier's exact layout
	if is_exl3_fmt(desc.gate_fmt) {
		gt := align256(vk.DeviceSize(desc.gate_trellis_bytes))
		gsu := align256(vk.DeviceSize(mc.d_model * 2))
		mem.copy(&mc.promo_buf[0], desc.gate_ptr, int(desc.gate_trellis_bytes))
		mem.copy(&mc.promo_buf[gt], desc.gate_suh_ptr, int(mc.d_model * 2))
		mem.copy(&mc.promo_buf[gt + gsu], desc.gate_svh_ptr, int(mc.d_ff * 2))

		ut := align256(vk.DeviceSize(desc.up_trellis_bytes))
		mem.copy(&mc.promo_buf[t.gate_bytes], desc.up_ptr, int(desc.up_trellis_bytes))
		mem.copy(&mc.promo_buf[t.gate_bytes + ut], desc.up_suh_ptr, int(mc.d_model * 2))
		mem.copy(&mc.promo_buf[t.gate_bytes + ut + gsu], desc.up_svh_ptr, int(mc.d_ff * 2))

		dt := align256(vk.DeviceSize(desc.down_trellis_bytes))
		dsu := align256(vk.DeviceSize(mc.d_ff * 2))
		mem.copy(&mc.promo_buf[t.gate_bytes + t.up_bytes], desc.down_ptr, int(desc.down_trellis_bytes))
		mem.copy(&mc.promo_buf[t.gate_bytes + t.up_bytes + dt], desc.down_suh_ptr, int(mc.d_ff * 2))
		mem.copy(&mc.promo_buf[t.gate_bytes + t.up_bytes + dt + dsu], desc.down_svh_ptr, int(mc.d_model * 2))
	} else {
		mem.copy(&mc.promo_buf[0], desc.gate_ptr, int(desc.gate_bytes))
		mem.copy(&mc.promo_buf[t.gate_bytes], desc.up_ptr, int(desc.up_bytes))
		mem.copy(&mc.promo_buf[t.gate_bytes + t.up_bytes], desc.down_ptr, int(desc.down_bytes))
	}

	dst_full := cvk.Buffer_Slice {
		buf    = mc.slots[slot_idx].gate_slice.buf,
		offset = mc.slots[slot_idx].gate_slice.offset,
		range  = t.slot_bytes,
	}
	sig_val, up_ok := cvk.upload_async_timeline(ctx, dst_full, raw_data(mc.promo_buf), t.slot_bytes)
	if !up_ok do return false, false

	s := &mc.slots[slot_idx]
	s.key = key
	s.valid = true
	slot_bind_desc(s, desc, mc.d_model, mc.d_ff)
	s.ready_timeline = sig_val

	lookup_set(mc, key, slot_idx)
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
	use_q8k:     bool,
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
		if j.use_q8k && quant.avx2_q8k_supported(desc.gate_fmt) {
			quant.avx2_gemv_q8k_row_range(desc.gate_fmt, desc.gate_ptr, j.mc.cpu_x_q8, g_sl, r0, r1, d_model, 1.0, false)
		} else {
			quant.avx2_gemv_row_range(desc.gate_fmt, desc.gate_ptr, j.x_cpu, g_sl, r0, r1, d_model, 1.0, false)
		}
		if j.use_q8k && quant.avx2_q8k_supported(desc.up_fmt) {
			quant.avx2_gemv_q8k_row_range(desc.up_fmt, desc.up_ptr, j.mc.cpu_x_q8, u_sl, r0, r1, d_model, 1.0, false)
		} else {
			quant.avx2_gemv_row_range(desc.up_fmt, desc.up_ptr, j.x_cpu, u_sl, r0, r1, d_model, 1.0, false)
		}
		for r in r0 ..< r1 {
			gv := g_sl[r]
			a_sl[r] = (gv / (1.0 + math.exp(-gv))) * u_sl[r]
		}
		cur += (r1 - r0)
	}
}

@(private)
cpu_miss_exl3_b1_worker :: proc(ctx_raw: rawptr, start, end: int) {
	j := cast(^CPU_Miss_Job)ctx_raw
	d_model := int(j.mc.d_model)
	d_ff := int(j.mc.d_ff)
	xh_tmp: [2048]f32
	for m_i in start ..< end {
		desc := j.ram_experts[j.miss_ids[m_i]]
		g_sl := j.mc.cpu_gate[m_i * d_ff : (m_i + 1) * d_ff]
		u_sl := j.mc.cpu_up[m_i * d_ff : (m_i + 1) * d_ff]
		y_sl := j.mc.miss_y_host[m_i * d_model : (m_i + 1) * d_model]
		suh_g := (cast([^]u16)desc.gate_suh_ptr)[:d_model]
		svh_g := (cast([^]u16)desc.gate_svh_ptr)[:d_ff]
		quant.avx2_exl3_fwht_in(j.x_cpu, suh_g, xh_tmp[:d_model], d_model, 1)
		quant.avx2_exl3_gemm_cols(desc.gate_ptr, xh_tmp[:d_model], svh_g, g_sl, d_ff, d_model, 0, d_ff / 128, 1, int(desc.gate_ka), exl3_cb_of(desc.gate_fmt), 1.0, false)
		suh_u := (cast([^]u16)desc.up_suh_ptr)[:d_model]
		svh_u := (cast([^]u16)desc.up_svh_ptr)[:d_ff]
		quant.avx2_exl3_fwht_in(j.x_cpu, suh_u, xh_tmp[:d_model], d_model, 1)
		quant.avx2_exl3_gemm_cols(desc.up_ptr, xh_tmp[:d_model], svh_u, u_sl, d_ff, d_model, 0, d_ff / 128, 1, int(desc.up_ka), exl3_cb_of(desc.up_fmt), 1.0, false)
		quant.avx2_swiglu_f32(g_sl, u_sl)
		suh_d := (cast([^]u16)desc.down_suh_ptr)[:d_ff]
		svh_d := (cast([^]u16)desc.down_svh_ptr)[:d_model]
		quant.avx2_exl3_fwht_in(g_sl, suh_d, xh_tmp[:d_ff], d_ff, 1)
		quant.avx2_exl3_gemm_cols(desc.down_ptr, xh_tmp[:d_ff], svh_d, y_sl, d_model, d_ff, 0, d_model / 128, 1, int(desc.down_ka), exl3_cb_of(desc.down_fmt), 1.0, false)
	}
}

@(private)
cpu_miss_down_worker :: proc(ctx_raw: rawptr, start, end: int) {
	j := cast(^CPU_Miss_Job)ctx_raw
	d_ff := int(j.mc.d_ff)
	act_q8_stride := (d_ff / 256) * quant.Q8_K_BLOCK_BYTES
	for m_i in 0 ..< j.n_misses {
		desc := j.ram_experts[j.miss_ids[m_i]]
		if j.use_q8k && quant.avx2_q8k_supported(desc.down_fmt) {
			aq8 := j.mc.cpu_act_q8[m_i * act_q8_stride : (m_i + 1) * act_q8_stride]
			quant.avx2_gemv_q8k_row_range(desc.down_fmt, desc.down_ptr, aq8, j.mc.cpu_partial, start, end, d_ff, j.miss_wts[m_i], m_i > 0)
		} else {
			a_sl := j.mc.cpu_act[m_i * d_ff : (m_i + 1) * d_ff]
			quant.avx2_gemv_row_range(desc.down_fmt, desc.down_ptr, a_sl, j.mc.cpu_partial, start, end, d_ff, j.miss_wts[m_i], m_i > 0)
		}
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
	async_chain := false,
	cpu_ram_experts: []Expert_RAM_Desc = nil,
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
			rt := mc.slots[slot_idx].ready_timeline
			if rt > 0 {
				if cvk.is_timeline_complete(ctx, rt) {
					mc.slots[slot_idx].ready_timeline = 0
				} else if rt > max_wait_tl {
					max_wait_tl = rt
				}
			}
		} else {
			misses[n_misses] = Miss_Item{expert_id = eid, weight = w}
			n_misses += 1
			mc.stats.cpu_misses += 1
		}
	}

	// 1. Record & asynchronously submit shared_expert + GPU hit experts (runs while CPU evaluates misses!)
	t_gpu_sub := time.now()
	cvk.reset_descriptor_pool_moe(ctx)
	cmd, c_ok := cvk.begin_compute_moe(ctx)
	if !c_ok do return rebar_partial, false, false

	swiglu_pipe, sw_ok := cvk.get_pipeline(ctx, "swiglu", 3, size_of(u32), true)
	if !sw_ok do return rebar_partial, false, false
	add_pipe, ad_ok := cvk.get_pipeline(ctx, "add_residual", 3, 2 * size_of(u32), true)
	if !ad_ok do return rebar_partial, false, false
	scatter_pipe, sc_ok := cvk.get_pipeline(ctx, "moe_scatter_add", 4, 4 * size_of(u32), true)
	if !sc_ok do return rebar_partial, false, false

	// Check if all hit experts can run in ONE BDA-unified fused moe_gu1 + moe_dn1 dispatch (kills 9 serial barriers/layer!)
	can_bda := mc.fused_small_b && n_hits > 0
	if can_bda {
		s0 := &mc.slots[hits[0].slot_idx]
		if s0.up_fmt != s0.gate_fmt || !quant.gpu_moe_grouped_supported(qb, s0.gate_fmt) || !quant.gpu_moe_grouped_supported(qb, s0.down_fmt) {
			can_bda = false
		}
		for h_i in 1 ..< n_hits {
			s := &mc.slots[hits[h_i].slot_idx]
			if s.gate_fmt != s0.gate_fmt || s.up_fmt != s0.gate_fmt || s.down_fmt != s0.down_fmt {
				can_bda = false
				break
			}
		}
	}

	ff_stride := vk.DeviceSize(mc.d_ff * size_of(f32))
	if can_bda {
		s0 := &mc.slots[hits[0].slot_idx]
		gu_tab: [16]quant.Moe_Group_GPU
		dn_tab: [16]quant.Moe_Group_GPU
		tok_map: [16]u32
		for i in 0 ..< 16 do tok_map[i] = 0xFFFFFFFF
		for h_i in 0 ..< n_hits {
			s := &mc.slots[hits[h_i].slot_idx]
			gu_tab[h_i] = quant.Moe_Group_GPU{w0_addr = u64(s.gate_slice.device_addr), w1_addr = u64(s.up_slice.device_addr), tok_off = u32(h_i), cnt = 1, tok_pack = 0}
			dn_tab[h_i] = quant.Moe_Group_GPU{w0_addr = u64(s.down_slice.device_addr), w1_addr = 0, tok_off = u32(h_i), cnt = 1, tok_pack = 0xFFFFFFFF}
			tok_map[h_i * 2 + 0] = u32(h_i)
			tok_map[h_i * 2 + 1] = transmute(u32)hits[h_i].weight
		}
		gu_sl  := cvk.rebar_write(ctx, &gu_tab[0], vk.DeviceSize(n_hits * size_of(quant.Moe_Group_GPU)))
		dn_sl  := cvk.rebar_write(ctx, &dn_tab[0], vk.DeviceSize(n_hits * size_of(quant.Moe_Group_GPU)))
		tm_sl  := cvk.rebar_write(ctx, &tok_map[0], vk.DeviceSize(16 * size_of(u32)))
		act_sl := cvk.buffer_full_slice(&mc.tmp_act)
		hy_sl  := cvk.buffer_sub_slice(&mc.hit_y_buf, 0, vk.DeviceSize(u32(n_hits) * mc.d_model * size_of(f32)))

		// Stage 1 (parallel): shexp gate/up + ALL hit gate/up/SwiGLU directly from x_gpu!
		if shexp.enabled {
			sh_g := cvk.buffer_sub_slice(&mc.tmp_gate, 0, ff_stride)
			sh_u := cvk.buffer_sub_slice(&mc.tmp_up,   0, ff_stride)
			if !quant.gpu_gemv(qb, ctx, cmd, shexp.gate, x_gpu, sh_g, 1, 1.0, false) do return rebar_partial, false, false
			if !quant.gpu_gemv(qb, ctx, cmd, shexp.up,   x_gpu, sh_u, 1, 1.0, false) do return rebar_partial, false, false
		}
		if !quant.gpu_moe_grouped(qb, ctx, cmd, s0.gate_fmt, true, gu_sl, x_gpu, act_sl, mc.d_ff, mc.d_model, u32(n_hits), 1) do return rebar_partial, false, false
		cvk.cmd_compute_barrier(cmd)

		// Stage 2 (parallel): shexp SwiGLU + ALL hit down projections!
		if shexp.enabled {
			sh_a := cvk.buffer_sub_slice(&mc.tmp_act, vk.DeviceSize(n_hits) * ff_stride, ff_stride)
			sw_n := mc.d_ff
			sw_b := [3]cvk.Buffer_Slice{cvk.buffer_sub_slice(&mc.tmp_gate, 0, ff_stride), cvk.buffer_sub_slice(&mc.tmp_up, 0, ff_stride), sh_a}
			if !cvk.cmd_dispatch(ctx, cmd, swiglu_pipe, sw_b[:], &sw_n, size_of(u32), (sw_n + 255) / 256) do return rebar_partial, false, false
		}
		if !quant.gpu_moe_grouped(qb, ctx, cmd, s0.down_fmt, false, dn_sl, act_sl, hy_sl, mc.d_model, mc.d_ff, u32(n_hits), 1) do return rebar_partial, false, false
		cvk.cmd_compute_barrier(cmd)

		// Stage 3: shexp down (if enabled) -> Stage 4: fused scale + scatter_add all hits into y_gpu!
		scale_mode: u32 = 0 if add_to_y else 3
		const_sc: f32 = 1.0
		if shexp.enabled {
			sh_a := cvk.buffer_sub_slice(&mc.tmp_act, vk.DeviceSize(n_hits) * ff_stride, ff_stride)
			if !quant.gpu_gemv(qb, ctx, cmd, shexp.down, sh_a, y_gpu, 1, shexp.scale, add_to_y) do return rebar_partial, false, false
			cvk.cmd_compute_barrier(cmd)
			scale_mode = 0
		}
		Scatter_Push :: struct { dim, max_k, scale_mode: u32, const_scale: f32 }
		sp := Scatter_Push{dim = mc.d_model, max_k = 8, scale_mode = scale_mode, const_scale = const_sc}
		sc_bufs := [4]cvk.Buffer_Slice{y_gpu, hy_sl, tm_sl, y_gpu}
		if !cvk.cmd_dispatch(ctx, cmd, scatter_pipe, sc_bufs[:], &sp, size_of(Scatter_Push), (mc.d_model + 255) / 256, 1, 1) do return rebar_partial, false, false
		cvk.cmd_compute_barrier(cmd)
	} else {
		y_initialized := add_to_y
		if !y_initialized && !shexp.enabled && n_hits == 0 {
			vk.CmdFillBuffer(cmd, y_gpu.buf, y_gpu.offset, y_gpu.range, 0)
			cvk.cmd_compute_barrier(cmd)
			y_initialized = true
		}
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
				w_gate := slot_tv_gate(slot, mc.d_model, mc.d_ff)
				w_up   := slot_tv_up(slot, mc.d_model, mc.d_ff)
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
				w_down := slot_tv_down(slot, mc.d_model, mc.d_ff)
				a_sl := cvk.buffer_sub_slice(&mc.tmp_act, vk.DeviceSize(exp_idx) * ff_stride, ff_stride)
				if !quant.gpu_gemv(qb, ctx, cmd, w_down, a_sl, y_gpu, 1, hits[h_i].weight, y_initialized) do return rebar_partial, false, false
				cvk.cmd_compute_barrier(cmd)
				y_initialized = true
				exp_idx += 1
			}
		}
	}

	do_async := async_chain && fuse_rebar_out
	if !cvk.vk_check(vk.EndCommandBuffer(cmd), "EndCommandBuffer(moe_hits)") do return rebar_partial, false, false
	if !cvk.submit_compute_moe_async(ctx, max_wait_tl, use_fence = !do_async) do return rebar_partial, false, false

	// 2. CONCURRENTLY evaluate ALL CPU cache-miss experts in just 2 thread-pool barriers!
	t_cpu_start := time.now()
	if n_misses > 0 {
		cpu_exps := cpu_ram_experts if len(cpu_ram_experts) > 0 else ram_experts
		is_exl3_cpu := is_exl3_fmt(cpu_exps[misses[0].expert_id].gate_fmt)
		use_q8 := mc.use_cpu_q8k && !is_exl3_cpu
		if use_q8 {
			quant.avx2_quantize_q8_k(x_cpu, mc.cpu_x_q8, int(mc.d_model))
		}
		job := CPU_Miss_Job {
			mc          = mc,
			x_cpu       = x_cpu,
			ram_experts = cpu_exps,
			n_misses    = n_misses,
			use_q8k     = use_q8,
		}
		for m_i in 0 ..< n_misses {
			job.miss_ids[m_i] = misses[m_i].expert_id
			job.miss_wts[m_i] = misses[m_i].weight
		}
		if is_exl3_cpu {
			cpu.parallel_for(pool, n_misses, rawptr(&job), cpu_miss_exl3_b1_worker, min_chunk = 1)
			d_model := int(mc.d_model)
			mem.zero(raw_data(mc.cpu_partial), d_model * size_of(f32))
			for m_i in 0 ..< n_misses {
				y_sl := mc.miss_y_host[m_i * d_model : (m_i + 1) * d_model]
				quant.avx2_axpy_f32(mc.cpu_partial[:d_model], y_sl, misses[m_i].weight)
			}
		} else {
			cpu.parallel_for(pool, n_misses * int(mc.d_ff), rawptr(&job), cpu_miss_gate_up_worker, min_chunk = 32)
			if use_q8 {
				act_q8_stride := (int(mc.d_ff) / 256) * quant.Q8_K_BLOCK_BYTES
				for m_i in 0 ..< n_misses {
					a_sl := mc.cpu_act[m_i * int(mc.d_ff) : (m_i + 1) * int(mc.d_ff)]
					quant.avx2_quantize_q8_k(a_sl, mc.cpu_act_q8[m_i * act_q8_stride : (m_i + 1) * act_q8_stride], int(mc.d_ff))
				}
			}
			cpu.parallel_for(pool, int(mc.d_model), rawptr(&job), cpu_miss_down_worker, min_chunk = 64)
		}
	}
	mc.stats.cpu_time_us += time.duration_microseconds(time.since(t_cpu_start))

	// 3. Wait for GPU hit batch to finish (SKIPPED when async_chain is enabled -> MoE chains directly into Dense L+1!)
	if !do_async {
		if !cvk.wait_compute_moe(ctx) do return rebar_partial, false, false
	}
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
	t_layer := layer_tier_ptr(mc, layer_idx)
	for m_i in 0 ..< n_misses {
		eid := misses[m_i].expert_id
		key := Expert_Key{layer_idx = layer_idx, expert_id = eid}
		if mc.freq[key] < u16(mc.promote_threshold) || promoted >= max_promotions do continue
		if t_layer.free_cursor >= t_layer.slot_end && !moe_admit(mc, key, t_layer.lru_tail) do continue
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
	tok_ids:     []u16,
	use_q8k:     bool,
	exl3_xh_g:   []f32, // [total_misses * d_model] for parallel EXL3 gate/up block split
	exl3_xh_u:   []f32, // [total_misses * d_model]
	exl3_xh_d:   []f32, // [total_misses * d_ff]
}

@(private)
Quant_X_Job :: struct {
	x_cpu:     []f32,
	x_q8:      []u8,
	d_model:   int,
	q8_stride: int,
}

@(private)
quant_x_worker :: proc(ctx_raw: rawptr, start, end: int) {
	j := cast(^Quant_X_Job)ctx_raw
	for b in start ..< end {
		quant.avx2_quantize_q8_k(
			j.x_cpu[b * j.d_model : (b + 1) * j.d_model],
			j.x_q8[b * j.q8_stride : (b + 1) * j.q8_stride],
			j.d_model,
		)
	}
}

@(private)
Prefill_Scatter_Job :: struct {
	miss_y:    []f32,
	partial:   []f32,
	tok_slots: []u32, // [batch_b * 8]
	tok_wts:   []f32, // [batch_b * 8]
	tok_cnts:  []u8,  // [batch_b]
	d_model:   int,
}

@(private)
prefill_cpu_scatter_worker :: proc(ctx_raw: rawptr, start, end: int) {
	j := cast(^Prefill_Scatter_Job)ctx_raw
	dm := j.d_model
	for b in start ..< end {
		dst := j.partial[b * dm : (b + 1) * dm]
		mem.zero_slice(dst)
		cnt := int(j.tok_cnts[b])
		base := b * 8
		for k in 0 ..< cnt {
			idx := int(j.tok_slots[base + k])
			w := j.tok_wts[base + k]
			src := j.miss_y[idx * dm : (idx + 1) * dm]
			quant.avx2_axpy_f32(dst, src, w)
		}
	}
}

// Fine-grained 128-col block workers for EXL3 when len(miss_groups) < 16 (saturates all 8 cores even on 1 miss!)
@(private)
prefill_cpu_miss_exl3_gu_worker :: proc(ctx_raw: rawptr, start, end: int) {
	j := cast(^Prefill_CPU_Job)ctx_raw
	d_model := int(j.mc.d_model)
	d_ff := int(j.mc.d_ff)
	n_ff_blks := d_ff / 128
	tasks_per_grp := 2 * n_ff_blks
	for t in start ..< end {
		g_i := t / tasks_per_grp
		rem := t % tasks_per_grp
		is_up := rem >= n_ff_blks
		blk := rem - n_ff_blks if is_up else rem
		grp := j.groups[g_i]
		desc := j.ram_experts[grp.expert_id]
		if !is_up {
			xh := j.exl3_xh_g[grp.off * d_model : (grp.off + grp.cnt) * d_model]
			svh := (cast([^]u16)desc.gate_svh_ptr)[:d_ff]
			out := j.mc.miss_g_host[grp.off * d_ff : (grp.off + grp.cnt) * d_ff]
			quant.avx2_exl3_gemm_cols(desc.gate_ptr, xh, svh, out, d_ff, d_model, blk, blk + 1, grp.cnt, int(desc.gate_ka), exl3_cb_of(desc.gate_fmt), 1.0, false)
		} else {
			xh := j.exl3_xh_u[grp.off * d_model : (grp.off + grp.cnt) * d_model]
			svh := (cast([^]u16)desc.up_svh_ptr)[:d_ff]
			out := j.mc.miss_u_host[grp.off * d_ff : (grp.off + grp.cnt) * d_ff]
			quant.avx2_exl3_gemm_cols(desc.up_ptr, xh, svh, out, d_ff, d_model, blk, blk + 1, grp.cnt, int(desc.up_ka), exl3_cb_of(desc.up_fmt), 1.0, false)
		}
	}
}

@(private)
prefill_cpu_miss_exl3_dn_worker :: proc(ctx_raw: rawptr, start, end: int) {
	j := cast(^Prefill_CPU_Job)ctx_raw
	d_model := int(j.mc.d_model)
	d_ff := int(j.mc.d_ff)
	n_dm_blks := d_model / 128
	for t in start ..< end {
		g_i := t / n_dm_blks
		blk := t % n_dm_blks
		grp := j.groups[g_i]
		desc := j.ram_experts[grp.expert_id]
		xh := j.exl3_xh_d[grp.off * d_ff : (grp.off + grp.cnt) * d_ff]
		svh := (cast([^]u16)desc.down_svh_ptr)[:d_model]
		out := j.mc.miss_y_host[grp.off * d_model : (grp.off + grp.cnt) * d_model]
		quant.avx2_exl3_gemm_cols(desc.down_ptr, xh, svh, out, d_model, d_ff, blk, blk + 1, grp.cnt, int(desc.down_ka), exl3_cb_of(desc.down_fmt), 1.0, false)
	}
}

@(private)
prefill_cpu_miss_worker :: proc(ctx_raw: rawptr, start, end: int) {
	j := cast(^Prefill_CPU_Job)ctx_raw
	d_model := int(j.mc.d_model)
	d_ff := int(j.mc.d_ff)
	act_q8_stride := (d_ff / 256) * quant.Q8_K_BLOCK_BYTES
	for g_i in start ..< end {
		grp := j.groups[g_i]
		desc := j.ram_experts[grp.expert_id]
		g_sl := j.mc.miss_g_host[grp.off * d_ff    : (grp.off + grp.cnt) * d_ff]
		u_sl := j.mc.miss_u_host[grp.off * d_ff    : (grp.off + grp.cnt) * d_ff]
		y_sl := j.mc.miss_y_host[grp.off * d_model : (grp.off + grp.cnt) * d_model]

		if is_exl3_fmt(desc.gate_fmt) {
			x_sl := j.mc.miss_x_host[grp.off * d_model : (grp.off + grp.cnt) * d_model]
			xh_sl := make([]f32, grp.cnt * d_model, context.temp_allocator)
			suh_g := (cast([^]u16)desc.gate_suh_ptr)[:d_model]
			svh_g := (cast([^]u16)desc.gate_svh_ptr)[:d_ff]
			quant.avx2_exl3_fwht_in(x_sl, suh_g, xh_sl, d_model, grp.cnt)
			quant.avx2_exl3_gemm_cols(desc.gate_ptr, xh_sl, svh_g, g_sl, d_ff, d_model, 0, d_ff / 128, grp.cnt, int(desc.gate_ka), exl3_cb_of(desc.gate_fmt), 1.0, false)
			suh_u := (cast([^]u16)desc.up_suh_ptr)[:d_model]
			svh_u := (cast([^]u16)desc.up_svh_ptr)[:d_ff]
			quant.avx2_exl3_fwht_in(x_sl, suh_u, xh_sl, d_model, grp.cnt)
			quant.avx2_exl3_gemm_cols(desc.up_ptr, xh_sl, svh_u, u_sl, d_ff, d_model, 0, d_ff / 128, grp.cnt, int(desc.up_ka), exl3_cb_of(desc.up_fmt), 1.0, false)
			quant.avx2_swiglu_f32(g_sl[:grp.cnt * d_ff], u_sl[:grp.cnt * d_ff])
			ah_sl := xh_sl[:grp.cnt * d_ff]
			suh_d := (cast([^]u16)desc.down_suh_ptr)[:d_ff]
			svh_d := (cast([^]u16)desc.down_svh_ptr)[:d_model]
			quant.avx2_exl3_fwht_in(g_sl[:grp.cnt * d_ff], suh_d, ah_sl, d_ff, grp.cnt)
			quant.avx2_exl3_gemm_cols(desc.down_ptr, ah_sl, svh_d, y_sl, d_model, d_ff, 0, d_model / 128, grp.cnt, int(desc.down_ka), exl3_cb_of(desc.down_fmt), 1.0, false)
		} else if j.use_q8k {
			toks := j.tok_ids[grp.off : grp.off + grp.cnt]
			if desc.gate_fmt == desc.up_fmt {
				quant.avx2_gemm_q8k_gu_swiglu_indexed_rows(desc.gate_fmt, desc.gate_ptr, desc.up_ptr, j.mc.cpu_x_q8, toks, g_sl, u_sl, d_ff, 0, d_ff, d_model, grp.cnt, j.mc.silu_skip_thresh)
			} else {
				quant.avx2_gemm_q8k_indexed_rows(desc.gate_fmt, desc.gate_ptr, j.mc.cpu_x_q8, toks, g_sl, d_ff, 0, d_ff, d_model, grp.cnt)
				quant.avx2_gemm_q8k_indexed_rows(desc.up_fmt,   desc.up_ptr,   j.mc.cpu_x_q8, toks, u_sl, d_ff, 0, d_ff, d_model, grp.cnt)
				for t in 0 ..< grp.cnt {
					base := t * d_ff
					quant.avx2_swiglu_f32(g_sl[base : base + d_ff], u_sl[base : base + d_ff])
				}
			}
			act_q8 := j.mc.cpu_act_q8[grp.off * act_q8_stride : (grp.off + grp.cnt) * act_q8_stride]
			for t in 0 ..< grp.cnt {
				base := t * d_ff
				quant.avx2_quantize_q8_k(g_sl[base : base + d_ff], act_q8[t * act_q8_stride : (t + 1) * act_q8_stride], d_ff)
			}
			quant.avx2_gemm_q8k_indexed_rows(desc.down_fmt, desc.down_ptr, act_q8, nil, y_sl, d_model, 0, d_model, d_ff, grp.cnt)
		} else {
			x_sl := j.mc.miss_x_host[grp.off * d_model : (grp.off + grp.cnt) * d_model]
			quant.avx2_gemm_packed(desc.gate_fmt, desc.gate_ptr, x_sl, g_sl, d_ff, d_model, grp.cnt)
			quant.avx2_gemm_packed(desc.up_fmt,   desc.up_ptr,   x_sl, u_sl, d_ff, d_model, grp.cnt)
			quant.avx2_swiglu_f32(g_sl[:grp.cnt * d_ff], u_sl[:grp.cnt * d_ff])
			quant.avx2_gemm_packed(desc.down_fmt, desc.down_ptr, g_sl, y_sl, d_model, d_ff, grp.cnt)
		}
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
		g_sl := j.mc.miss_g_host[grp.off * d_ff    : (grp.off + grp.cnt) * d_ff]
		u_sl := j.mc.miss_u_host[grp.off * d_ff    : (grp.off + grp.cnt) * d_ff]
		if j.use_q8k {
			toks := j.tok_ids[grp.off : grp.off + grp.cnt]
			if desc.gate_fmt == desc.up_fmt {
				quant.avx2_gemm_q8k_gu_swiglu_indexed_rows(desc.gate_fmt, desc.gate_ptr, desc.up_ptr, j.mc.cpu_x_q8, toks, g_sl, u_sl, d_ff, r0, r1, d_model, grp.cnt, j.mc.silu_skip_thresh)
			} else {
				quant.avx2_gemm_q8k_indexed_rows(desc.gate_fmt, desc.gate_ptr, j.mc.cpu_x_q8, toks, g_sl, d_ff, r0, r1, d_model, grp.cnt)
				quant.avx2_gemm_q8k_indexed_rows(desc.up_fmt,   desc.up_ptr,   j.mc.cpu_x_q8, toks, u_sl, d_ff, r0, r1, d_model, grp.cnt)
				for t in 0 ..< grp.cnt {
					base := t * d_ff
					quant.avx2_swiglu_f32(g_sl[base + r0 : base + r1], u_sl[base + r0 : base + r1])
				}
			}
		} else {
			x_sl := j.mc.miss_x_host[grp.off * d_model : (grp.off + grp.cnt) * d_model]
			quant.avx2_gemm_packed_rows(desc.gate_fmt, desc.gate_ptr, x_sl, g_sl, d_ff, r0, r1, d_model, grp.cnt)
			quant.avx2_gemm_packed_rows(desc.up_fmt,   desc.up_ptr,   x_sl, u_sl, d_ff, r0, r1, d_model, grp.cnt)
			for t in 0 ..< grp.cnt {
				base := t * d_ff
				quant.avx2_swiglu_f32(g_sl[base + r0 : base + r1], u_sl[base + r0 : base + r1])
			}
		}
		cur += (r1 - r0)
	}
}

// 256-row-block fused gate + up + SwiGLU + inline Q8_K quantization worker:
// eliminates the mid-layer quant_x_worker thread-pool barrier when len(miss_groups)*(d_ff/256) >= 8!
@(private)
prefill_cpu_miss_gu_q8_blk_worker :: proc(ctx_raw: rawptr, start, end: int) {
	j := cast(^Prefill_CPU_Job)ctx_raw
	d_model := int(j.mc.d_model)
	d_ff := int(j.mc.d_ff)
	n_blks := d_ff / 256
	act_q8_stride := n_blks * quant.Q8_K_BLOCK_BYTES
	for idx in start ..< end {
		g_i := idx / n_blks
		blk_i := idx % n_blks
		r0 := blk_i * 256
		r1 := r0 + 256
		grp := j.groups[g_i]
		desc := j.ram_experts[grp.expert_id]
		g_sl := j.mc.miss_g_host[grp.off * d_ff : (grp.off + grp.cnt) * d_ff]
		u_sl := j.mc.miss_u_host[grp.off * d_ff : (grp.off + grp.cnt) * d_ff]
		toks := j.tok_ids[grp.off : grp.off + grp.cnt]
		if desc.gate_fmt == desc.up_fmt {
			quant.avx2_gemm_q8k_gu_swiglu_indexed_rows(desc.gate_fmt, desc.gate_ptr, desc.up_ptr, j.mc.cpu_x_q8, toks, g_sl, u_sl, d_ff, r0, r1, d_model, grp.cnt)
		} else {
			quant.avx2_gemm_q8k_indexed_rows(desc.gate_fmt, desc.gate_ptr, j.mc.cpu_x_q8, toks, g_sl, d_ff, r0, r1, d_model, grp.cnt)
			quant.avx2_gemm_q8k_indexed_rows(desc.up_fmt,   desc.up_ptr,   j.mc.cpu_x_q8, toks, u_sl, d_ff, r0, r1, d_model, grp.cnt)
			for t in 0 ..< grp.cnt {
				base := t * d_ff
				quant.avx2_swiglu_f32(g_sl[base + r0 : base + r1], u_sl[base + r0 : base + r1])
			}
		}
		for t in 0 ..< grp.cnt {
			base := t * d_ff
			dst_off := (grp.off + t) * act_q8_stride + blk_i * quant.Q8_K_BLOCK_BYTES
			quant.avx2_quantize_q8_k(g_sl[base + r0 : base + r1], j.mc.cpu_act_q8[dst_off : dst_off + quant.Q8_K_BLOCK_BYTES], 256)
		}
	}
}

@(private)
prefill_cpu_miss_down_row_worker :: proc(ctx_raw: rawptr, start, end: int) {
	j := cast(^Prefill_CPU_Job)ctx_raw
	d_model := int(j.mc.d_model)
	d_ff := int(j.mc.d_ff)
	act_q8_stride := (d_ff / 256) * quant.Q8_K_BLOCK_BYTES
	cur := start
	for cur < end {
		g_i := cur / d_model
		r0 := cur % d_model
		r1 := min(d_model, r0 + (end - cur))
		grp := j.groups[g_i]
		desc := j.ram_experts[grp.expert_id]
		y_sl := j.mc.miss_y_host[grp.off * d_model : (grp.off + grp.cnt) * d_model]
		if j.use_q8k {
			act_q8 := j.mc.cpu_act_q8[grp.off * act_q8_stride : (grp.off + grp.cnt) * act_q8_stride]
			quant.avx2_gemm_q8k_indexed_rows(desc.down_fmt, desc.down_ptr, act_q8, nil, y_sl, d_model, r0, r1, d_ff, grp.cnt)
		} else {
			g_sl := j.mc.miss_g_host[grp.off * d_ff : (grp.off + grp.cnt) * d_ff]
			quant.avx2_gemm_packed_rows(desc.down_fmt, desc.down_ptr, g_sl, y_sl, d_model, r0, r1, d_ff, grp.cnt)
		}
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
		s := &mc.slots[it.slot_idx]
		base := staging_ptr + uintptr(it.src_offset) if staging_ptr != 0 else uintptr(s.gate_slice.mapped)
		up_off := uintptr(s.up_slice.offset - s.gate_slice.offset)
		down_off := uintptr(s.down_slice.offset - s.gate_slice.offset)
		Seg :: struct { dst, src: uintptr, n: int }
		if is_exl3_fmt(desc.gate_fmt) {
			gt := uintptr(align256(vk.DeviceSize(desc.gate_trellis_bytes)))
			ut := uintptr(align256(vk.DeviceSize(desc.up_trellis_bytes)))
			dt := uintptr(align256(vk.DeviceSize(desc.down_trellis_bytes)))
			gsu := uintptr(align256(vk.DeviceSize(mc.d_model * 2)))
			dsu := uintptr(align256(vk.DeviceSize(mc.d_ff * 2)))
			segs := [9]Seg {
				{base, uintptr(desc.gate_ptr), int(desc.gate_trellis_bytes)},
				{base + gt, uintptr(desc.gate_suh_ptr), int(mc.d_model * 2)},
				{base + gt + gsu, uintptr(desc.gate_svh_ptr), int(mc.d_ff * 2)},
				{base + up_off, uintptr(desc.up_ptr), int(desc.up_trellis_bytes)},
				{base + up_off + ut, uintptr(desc.up_suh_ptr), int(mc.d_model * 2)},
				{base + up_off + ut + gsu, uintptr(desc.up_svh_ptr), int(mc.d_ff * 2)},
				{base + down_off, uintptr(desc.down_ptr), int(desc.down_trellis_bytes)},
				{base + down_off + dt, uintptr(desc.down_suh_ptr), int(mc.d_ff * 2)},
				{base + down_off + dt + dsu, uintptr(desc.down_svh_ptr), int(mc.d_model * 2)},
			}
			for sg in segs {
				for off := 0; off < sg.n; off += CHUNK {
					append(&chunks, Copy_Chunk{dst = sg.dst + uintptr(off), src = sg.src + uintptr(off), size = min(CHUNK, sg.n - off)})
				}
			}
		} else {
			segs := [3]Seg {
				{base, uintptr(desc.gate_ptr), int(desc.gate_bytes)},
				{base + up_off, uintptr(desc.up_ptr), int(desc.up_bytes)},
				{base + down_off, uintptr(desc.down_ptr), int(desc.down_bytes)},
			}
			for sg in segs {
				for off := 0; off < sg.n; off += CHUNK {
					append(&chunks, Copy_Chunk{dst = sg.dst + uintptr(off), src = sg.src + uintptr(off), size = min(CHUNK, sg.n - off)})
				}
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

// BDA-unified grouped GPU dispatch: ALL hit experts across ALL 512 MiB slabs run in at most 2 dispatches
// per stage (1 for cnt==1 via moe_gu1/dn1, 1 for cnt>1 via moe_gu/dn)!
// When direct_x is true (batch_b <= 4), MOE_GU reads directly from cur_buf (zero moe_gather_tokens!).
// When overlap_shexp is true, runs shexp gate/up alongside moe_gu and shexp swiglu alongside moe_dn!
@(private)
moe_record_grouped_bda :: proc(
	mc: ^MoE_Cache,
	ctx: ^cvk.Context,
	qb: ^quant.Quant_Backend,
	cmd: vk.CommandBuffer,
	x_gpu: cvk.Buffer_Slice,
	y_gpu: cvk.Buffer_Slice,
	shexp_gate_gpu: cvk.Buffer_Slice,
	shexp: Shared_Expert_GPU,
	overlap_shexp: bool,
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
	d_model := int(mc.d_model)
	d_ff := int(mc.d_ff)
	direct_x := (batch_b <= 4)

	gu_single := make([dynamic]quant.Moe_Group_GPU, 0, len(hit_groups), context.temp_allocator)
	dn_single := make([dynamic]quant.Moe_Group_GPU, 0, len(hit_groups), context.temp_allocator)
	gu_multi  := make([dynamic]quant.Moe_Group_GPU, 0, len(hit_groups), context.temp_allocator)
	dn_multi  := make([dynamic]quant.Moe_Group_GPU, 0, len(hit_groups), context.temp_allocator)
	max_multi_cnt: u32 = 0

	for hg in hit_groups {
		s := &mc.slots[hg.slot_idx]
		tok_pack: u32 = 0xFFFFFFFF
		if direct_x && hg.cnt <= 4 {
			tok_pack = 0
			for ti in 0 ..< hg.cnt {
				tok_pack |= (hit_tok_idx[hg.off + ti] & 0xFF) << u32(8 * ti)
			}
		}
		g_ent := quant.Moe_Group_GPU{w0_addr = u64(s.gate_slice.device_addr), w1_addr = u64(s.up_slice.device_addr), tok_off = u32(hg.off), cnt = u32(hg.cnt), tok_pack = tok_pack}
		d_ent := quant.Moe_Group_GPU{w0_addr = u64(s.down_slice.device_addr), w1_addr = 0, tok_off = u32(hg.off), cnt = u32(hg.cnt), tok_pack = 0xFFFFFFFF}
		if hg.cnt == 1 {
			append(&gu_single, g_ent)
			append(&dn_single, d_ent)
		} else {
			append(&gu_multi, g_ent)
			append(&dn_multi, d_ent)
			max_multi_cnt = max(max_multi_cnt, u32(hg.cnt))
		}
	}

	n_disp: u64 = (1 if len(gu_single) > 0 else 0) + (1 if len(gu_multi) > 0 else 0)
	mc.sb_prof.n_fused_disp += n_disp

	s0 := &mc.slots[hit_groups[0].slot_idx]
	act_sl   := cvk.buffer_full_slice(&mc.tmp_act)
	hit_y_sl := cvk.buffer_sub_slice(&mc.hit_y_buf, 0, vk.DeviceSize(total_hits * d_model * size_of(f32)))
	tok_map_rebar := cvk.rebar_write(ctx, raw_data(tok_map), vk.DeviceSize(len(tok_map) * size_of(u32)))

	in_x_sl := x_gpu
	if !direct_x {
		hit_idx_rebar := cvk.rebar_write(ctx, raw_data(hit_tok_idx), vk.DeviceSize(total_hits * size_of(u32)))
		dm := mc.d_model
		hit_x_sl := cvk.buffer_sub_slice(&mc.hit_x_buf, 0, vk.DeviceSize(total_hits * d_model * size_of(f32)))
		g_b := [3]cvk.Buffer_Slice{x_gpu, hit_idx_rebar, hit_x_sl}
		if !cvk.cmd_dispatch(ctx, cmd, gather_pipe, g_b[:], &dm, size_of(u32), (mc.d_model + 255) / 256, u32(total_hits), 1) do return false
		cvk.cmd_compute_barrier(cmd)
		in_x_sl = hit_x_sl
	}

	gu_s_sl, dn_s_sl, gu_m_sl, dn_m_sl: cvk.Buffer_Slice
	if len(gu_single) > 0 {
		gu_s_sl = cvk.rebar_write(ctx, raw_data(gu_single), vk.DeviceSize(len(gu_single) * size_of(quant.Moe_Group_GPU)))
		dn_s_sl = cvk.rebar_write(ctx, raw_data(dn_single), vk.DeviceSize(len(dn_single) * size_of(quant.Moe_Group_GPU)))
	}
	if len(gu_multi) > 0 {
		gu_m_sl = cvk.rebar_write(ctx, raw_data(gu_multi), vk.DeviceSize(len(gu_multi) * size_of(quant.Moe_Group_GPU)))
		dn_m_sl = cvk.rebar_write(ctx, raw_data(dn_multi), vk.DeviceSize(len(dn_multi) * size_of(quant.Moe_Group_GPU)))
	}

	// Stage 1 (parallel!): optional shexp gate/up + BDA-unified moe_gu across ALL slabs!
	if overlap_shexp && shexp.enabled {
		sh_g := cvk.buffer_sub_slice(&mc.tmp_gate, 0, vk.DeviceSize(batch_b * d_ff * size_of(f32)))
		sh_u := cvk.buffer_sub_slice(&mc.tmp_up,   0, vk.DeviceSize(batch_b * d_ff * size_of(f32)))
		if !quant.gpu_gemv(qb, ctx, cmd, shexp.gate, x_gpu, sh_g, u32(batch_b), 1.0, false) do return false
		if !quant.gpu_gemv(qb, ctx, cmd, shexp.up,   x_gpu, sh_u, u32(batch_b), 1.0, false) do return false
	}
	if len(gu_single) > 0 {
		if !quant.gpu_moe_grouped(qb, ctx, cmd, s0.gate_fmt, true, gu_s_sl, in_x_sl, act_sl, mc.d_ff, mc.d_model, u32(len(gu_single)), 1) do return false
	}
	if len(gu_multi) > 0 {
		if !quant.gpu_moe_grouped(qb, ctx, cmd, s0.gate_fmt, true, gu_m_sl, in_x_sl, act_sl, mc.d_ff, mc.d_model, u32(len(gu_multi)), max_multi_cnt) do return false
	}
	cvk.cmd_compute_barrier(cmd)
	if use_ts {
		cvk.cmd_ts(ctx, cmd, 2)
		cvk.cmd_ts(ctx, cmd, 3)
	}

	// Stage 2 (parallel!): optional shexp swiglu (into disjoint tmp_act[total_hits..]) + BDA-unified moe_dn!
	sh_a: cvk.Buffer_Slice
	if overlap_shexp && shexp.enabled {
		sh_g := cvk.buffer_sub_slice(&mc.tmp_gate, 0, vk.DeviceSize(batch_b * d_ff * size_of(f32)))
		sh_u := cvk.buffer_sub_slice(&mc.tmp_up,   0, vk.DeviceSize(batch_b * d_ff * size_of(f32)))
		sh_a  = cvk.buffer_sub_slice(&mc.tmp_act,  vk.DeviceSize(total_hits * d_ff * size_of(f32)), vk.DeviceSize(batch_b * d_ff * size_of(f32)))
		n_sh := u32(batch_b * d_ff)
		sw_b := [3]cvk.Buffer_Slice{sh_g, sh_u, sh_a}
		if !cvk.cmd_dispatch(ctx, cmd, swiglu_pipe, sw_b[:], &n_sh, size_of(u32), (n_sh + 255) / 256) do return false
	}
	if len(dn_single) > 0 {
		if !quant.gpu_moe_grouped(qb, ctx, cmd, s0.down_fmt, false, dn_s_sl, act_sl, hit_y_sl, mc.d_model, mc.d_ff, u32(len(dn_single)), 1) do return false
	}
	if len(dn_multi) > 0 {
		if !quant.gpu_moe_grouped(qb, ctx, cmd, s0.down_fmt, false, dn_m_sl, act_sl, hit_y_sl, mc.d_model, mc.d_ff, u32(len(dn_multi)), max_multi_cnt) do return false
	}
	cvk.cmd_compute_barrier(cmd)
	if use_ts do cvk.cmd_ts(ctx, cmd, 4)

	// Stage 3: optional shexp down -> Stage 4: fused shexp sigmoid scale + scatter_add!
	scale_mode: u32 = 0
	if overlap_shexp {
		if shexp.enabled {
			if !quant.gpu_gemv(qb, ctx, cmd, shexp.down, sh_a, y_gpu, u32(batch_b), 1.0, false) do return false
			cvk.cmd_compute_barrier(cmd)
			scale_mode = 1
		} else {
			scale_mode = 3
		}
	}
	Scatter_Push :: struct { dim, max_k, scale_mode: u32, const_scale: f32 }
	sp := Scatter_Push{dim = mc.d_model, max_k = 8, scale_mode = scale_mode, const_scale = 1.0}
	sc_bufs := [4]cvk.Buffer_Slice{y_gpu, hit_y_sl, tok_map_rebar, shexp_gate_gpu}
	if !cvk.cmd_dispatch(ctx, cmd, scatter_pipe, sc_bufs[:], &sp, size_of(Scatter_Push), (mc.d_model + 255) / 256, u32(batch_b), 1) do return false
	cvk.cmd_compute_barrier(cmd)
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
	shexp_gate_gpu: cvk.Buffer_Slice,
	scale_mode: u32,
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

	if moe_use_grouped(mc, qb, hit_groups, batch_b) {
		return moe_record_grouped_bda(
			mc, ctx, qb, cmd, x_gpu, y_gpu, shexp_gate_gpu, Shared_Expert_GPU{}, false,
			hit_groups, hit_tok_idx, tok_map, batch_b,
			swiglu_pipe, gather_pipe, scatter_pipe, use_ts,
		)
	}

	hit_idx_rebar := cvk.rebar_write(ctx, raw_data(hit_tok_idx), vk.DeviceSize(total_hits * size_of(u32)))
	tok_map_rebar := cvk.rebar_write(ctx, raw_data(tok_map), vk.DeviceSize(len(tok_map) * size_of(u32)))

	dm := mc.d_model
	hit_x_sl := cvk.buffer_sub_slice(&mc.hit_x_buf, 0, vk.DeviceSize(total_hits * d_model * size_of(f32)))
	hit_y_sl := cvk.buffer_sub_slice(&mc.hit_y_buf, 0, vk.DeviceSize(total_hits * d_model * size_of(f32)))
	g_b := [3]cvk.Buffer_Slice{x_gpu, hit_idx_rebar, hit_x_sl}
	if !cvk.cmd_dispatch(ctx, cmd, gather_pipe, g_b[:], &dm, size_of(u32), (mc.d_model + 255) / 256, u32(total_hits), 1) do return false
	cvk.cmd_compute_barrier(cmd)

	for hg in hit_groups {
		slot := &mc.slots[hg.slot_idx]
		w_gate := slot_tv_gate(slot, mc.d_model, mc.d_ff)
		w_up   := slot_tv_up(slot, mc.d_model, mc.d_ff)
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
		w_down := slot_tv_down(slot, mc.d_model, mc.d_ff)
		ga_sl := cvk.buffer_sub_slice(&mc.tmp_act,   vk.DeviceSize(hg.off * d_ff * size_of(f32)),    vk.DeviceSize(hg.cnt * d_ff * size_of(f32)))
		gy_sl := cvk.buffer_sub_slice(&mc.hit_y_buf, vk.DeviceSize(hg.off * d_model * size_of(f32)), vk.DeviceSize(hg.cnt * d_model * size_of(f32)))
		if !quant.gpu_gemv(qb, ctx, cmd, w_down, ga_sl, gy_sl, u32(hg.cnt), 1.0, false) do return false
	}
	cvk.cmd_compute_barrier(cmd)
	if use_ts do cvk.cmd_ts(ctx, cmd, 4)

	Scatter_Push :: struct { dim, max_k, scale_mode: u32, const_scale: f32 }
	sp := Scatter_Push{dim = mc.d_model, max_k = 8, scale_mode = scale_mode, const_scale = 1.0}
	sc_bufs := [4]cvk.Buffer_Slice{y_gpu, hit_y_sl, tok_map_rebar, shexp_gate_gpu}
	if !cvk.cmd_dispatch(ctx, cmd, scatter_pipe, sc_bufs[:], &sp, size_of(Scatter_Push), (mc.d_model + 255) / 256, u32(batch_b), 1) do return false
	cvk.cmd_compute_barrier(cmd)
	return true
}

// Expert-grouped batched Hybrid MoE prefill for B tokens (1 <= B <= the max_prefill_tokens given to moe_cache_init).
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
	async_chain := false,
	cpu_ram_experts: []Expert_RAM_Desc = nil,
	// GPU-routed mode (moe_record_route_plan + moe_record_gpu_hits already submitted): gpu_hit[e] = the plan ran
	// expert e as a resident hit. Those only get bookkeeping here; everything else is promoted (cmd2) or CPU.
	gpu_hit: []bool = nil,
) -> (rebar_partial: cvk.Buffer_Slice, has_cpu_miss: bool, ok: bool) {
	t_start := time.now()
	gpu_mode := gpu_hit != nil
	n_exp := len(ram_experts)
	d_model := int(mc.d_model)
	d_ff := int(mc.d_ff)
	sbp_on := batch_b >= 2 && batch_b < 8
	pfp_on := batch_b >= 8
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

	Miss_Cand :: struct { expert_id: u16, cnt: int, no_promo: bool }
	miss_cands := make([dynamic]Miss_Cand, 0, n_exp, context.temp_allocator)
	is_promoted := make([]bool, n_exp, context.temp_allocator)
	active_hit_slot := make([]bool, mc.num_slots, context.temp_allocator)

	update_policy := (batch_b < 8) || mc.prefill_evict
	max_wait_tl: u64 = 0
	for e in 0 ..< n_exp {
		cnt := counts[e]
		if cnt == 0 do continue
		key := Expert_Key{layer_idx = layer_idx, expert_id = u16(e)}
		mc.stats.total_routed += u64(cnt)
		if update_policy {
			moe_freq_bump(mc, key, cnt)
		}
		if gpu_mode {
			slot_idx, found := mc.lookup[key]
			if gpu_hit[e] {
				// Ran on the GPU: the plan only lists valid, DMA-complete slots of this layer.
				assert(found)
				if update_policy do lru_touch(mc, slot_idx)
				active_hit_slot[slot_idx] = true
				mc.stats.gpu_hits += u64(cnt)
			} else {
				// Not resident, or resident but its promotion DMA was still in flight when planned: CPU miss
				// (never re-promoted: it already has a slot).
				append(&miss_cands, Miss_Cand{expert_id = u16(e), cnt = cnt, no_promo = found})
			}
			continue
		}
		if slot_idx, found := mc.lookup[key]; found && mc.slots[slot_idx].valid {
			if update_policy {
				lru_touch(mc, slot_idx)
			}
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
	ephem_used := 0
	ephem_bank_used := -1

	small_promo := batch_b < 8 && (mc.small_b_promo > 0 || (mc.ephem_enabled && mc.small_b_ephem > 0 && mc.ephem_slots >= 2))
	t_layer := layer_tier_ptr(mc, layer_idx)
	if len(miss_cands) > 0 && (batch_b >= 8 || small_promo) {
		slice.sort_by(miss_cands[:], proc(a, b: Miss_Cand) -> bool {
			return a.cnt > b.cnt
		})

		staging_slot_bytes := ctx.staging_buf.size / cvk.STAGING_SLOTS
		staging_cap := int(staging_slot_bytes / t_layer.slot_bytes)
		layer_quota := max(8, mc.num_slots / 40)
		cur_layer_cnt := mc.layer_cached[layer_idx] if int(layer_idx) < len(mc.layer_cached) else 0

		max_promo := 0
		min_cnt := 2
		free_rem := t_layer.slot_end - t_layer.free_cursor
		if free_rem > 0 {
			rem_quota := max(0, layer_quota - cur_layer_cnt)
			balanced_cap := max(16, (layer_quota * 7) / 10)
			max_promo = min(min(rem_quota, balanced_cap), min(staging_cap, free_rem))
			min_cnt = 2
			if small_promo {
				max_promo = min(mc.small_b_promo, min(staging_cap, free_rem))
				min_cnt = 1
			}
		} else if batch_b >= 24 {
			if mc.prefill_evict {
				max_promo = min(max(layer_quota / 3, 16), staging_cap)
				min_cnt = 4
			}
		} else if small_promo {
			max_promo = min(mc.small_b_promo, staging_cap)
			min_cnt = 1
		}

		picked_cand := make([]bool, n_exp, context.temp_allocator)
		evict_cur := t_layer.lru_tail
		cur_src_off: vk.DeviceSize = 0
		for cand in miss_cands {
			if len(promo_items) >= max_promo || cand.cnt < min_cnt do break
			if cand.no_promo do continue
			slot_idx := -1
			if t_layer.free_cursor < t_layer.slot_end {
				slot_idx = t_layer.free_cursor
				t_layer.free_cursor += 1
			} else {
				cand_key := Expert_Key{layer_idx = layer_idx, expert_id = cand.expert_id}
				if small_promo && !mc.prefill_evict && mc.freq[cand_key] < u16(mc.promote_threshold) do continue
				for evict_cur != -1 && active_hit_slot[evict_cur] {
					evict_cur = mc.slots[evict_cur].lru_prev
				}
				if evict_cur == -1 do break
				if !moe_admit(mc, cand_key, evict_cur) do continue
				slot_idx = evict_cur
				evict_cur = mc.slots[slot_idx].lru_prev
				old_key := mc.slots[slot_idx].key
				lookup_del(mc, old_key)
				if int(old_key.layer_idx) < len(mc.layer_cached) {
					mc.layer_cached[old_key.layer_idx] -= 1
				}
				lru_detach(mc, slot_idx)
				mc.stats.evictions += 1
			}

			picked_cand[cand.expert_id] = true
			active_hit_slot[slot_idx] = true
			src_off := cur_src_off
			cur_src_off += t_layer.slot_bytes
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
				size       = t_layer.slot_bytes,
			})
		}

		// Ephemeral GPU streaming:
		//  - Prefill (B >= 24): stream top remaining miss experts (cnt >= 2) into all ephem_slots.
		//  - MTP verify (2 <= B < 8): ping-pong across 2 halves of ephem_buf to offload 1..small_b_ephem
		//    cold misses onto the GPU without evicting hot LRU slots or stalling between adjacent layers!
		if batch_b >= 24 && mc.ephem_enabled && mc.ephem_slots > 0 && cur_src_off + mc.slot_bytes <= staging_slot_bytes {
			for cand in miss_cands {
				if ephem_used >= mc.ephem_slots || cur_src_off + mc.slot_bytes > staging_slot_bytes || cand.cnt < 2 do break
				if picked_cand[cand.expert_id] do continue
				picked_cand[cand.expert_id] = true
				slot_idx := mc.num_slots + ephem_used
				ephem_used += 1
				src_off := cur_src_off
				cur_src_off += mc.slot_bytes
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
		} else if batch_b < 8 && mc.ephem_enabled && mc.small_b_ephem > 0 && mc.ephem_slots >= 2 && cur_src_off + mc.slot_bytes <= staging_slot_bytes {
			rem_misses := len(miss_cands) - len(promo_items)
			bank_slots := mc.ephem_slots / 2
			ephem_target := min(mc.small_b_ephem, min(bank_slots, max(0, rem_misses - 1)))
			if ephem_target > 0 {
				ephem_bank_used = mc.ephem_bank
				base_slot := mc.num_slots + ephem_bank_used * bank_slots
				for cand in miss_cands {
					if ephem_used >= ephem_target || cur_src_off + mc.slot_bytes > staging_slot_bytes do break
					if picked_cand[cand.expert_id] || cand.no_promo do continue
					picked_cand[cand.expert_id] = true
					slot_idx := base_slot + ephem_used
					ephem_used += 1
					src_off := cur_src_off
					cur_src_off += mc.slot_bytes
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
			}
		}

		if len(promo_items) > 0 {
			direct_rebar := (ephem_used == 0) && (mc.slots[promo_items[0].slot_idx].gate_slice.mapped != nil)
			do_split_dma = (mc.split_dma && !direct_rebar && (len(hit_groups) > 0 || shexp.enabled)) || gpu_mode

			tl_promo: u64 = 0
			if !do_split_dma {
				need_ephem_wait := ephem_used > 0 && (mc.ephem_in_flight || (ephem_bank_used >= 0 ? mc.ephem_bank_in_flight[ephem_bank_used] : (mc.ephem_bank_in_flight[0] || mc.ephem_bank_in_flight[1])))
				if need_ephem_wait {
					if !cvk.wait_compute_moe_both(ctx) do return rebar_partial, false, false
					mc.ephem_in_flight = false
					mc.ephem_bank_in_flight = {}
				}
				t_pc0 := time.now()
				if sbp_on {
					mc.sb_prof.n_promo += u64(len(promo_items))
					if direct_rebar do mc.sb_prof.direct_rebar += 1
				} else if pfp_on {
					mc.pf_prof.n_promo += u64(len(promo_items))
				}
				if direct_rebar {
					promo_copy_parallel(mc, pool, ram_experts, promo_items[:], 0)
				} else {
					st_slot, st_ptr, st_off, _, st_ok := cvk.acquire_staging_slot(ctx)
					if !st_ok do return rebar_partial, false, false
					promo_copy_parallel(mc, pool, ram_experts, promo_items[:], st_ptr)
					for &op in copy_ops do op.src_offset += st_off

					p_ok: bool
					tl_promo, p_ok = cvk.submit_staging_batch_async(ctx, copy_ops[:], int(st_slot))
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
				desc := ram_experts[it.expert_id]
				s := &mc.slots[it.slot_idx]
				slot_bind_desc(s, desc, mc.d_model, mc.d_ff)
				s.ready_timeline = tl_promo
				mc.stats.fetch_hits += u64(it.cnt)

				if it.slot_idx < mc.num_slots {
					key := Expert_Key{layer_idx = layer_idx, expert_id = it.expert_id}
					s.key = key
					s.valid = true
					lookup_set(mc, key, it.slot_idx)
					if int(layer_idx) < len(mc.layer_cached) {
						mc.layer_cached[layer_idx] += 1
					}
					lru_push_front(mc, it.slot_idx)
					mc.stats.promotions += 1
				}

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
	} else if pfp_on {
		mc.pf_prof.calls += 1
		mc.pf_prof.n_hit_groups += u64(len(hit_groups) + len(promo_hit_groups))
		mc.pf_prof.n_hit_toks += u64(len(hit_tok_idx) + len(promo_hit_tok_idx))
	}

	use_ts, moe_dprof, pf_ts := false, false, false
	total_hits := 0
	swiglu_pipe,  p1 := cvk.get_pipeline(ctx, "swiglu",            3, size_of(u32),     true); if !p1 do return rebar_partial, false, false
	scale_sh_p,   p2 := cvk.get_pipeline(ctx, "moe_scale_shexp",   2, size_of(u32),     true); if !p2 do return rebar_partial, false, false
	gather_pipe,  p3 := cvk.get_pipeline(ctx, "moe_gather_tokens", 3, size_of(u32),     true); if !p3 do return rebar_partial, false, false
	scatter_pipe, p4 := cvk.get_pipeline(ctx, "moe_scatter_add",   4, 4 * size_of(u32), true); if !p4 do return rebar_partial, false, false
	if !gpu_mode {
		cvk.reset_descriptor_pool_moe(ctx)
		cmd, c_ok := cvk.begin_compute_moe(ctx)
		if !c_ok do return rebar_partial, false, false

		// GPU timestamps for small-B profiling (opt-in CHUD_MOE_TS=1; disables async_chain for accurate reads)
		use_ts = sbp_on && mc.gpu_ts_enabled && cvk.ts_ensure(ctx)
		if use_ts {
			cvk.cmd_ts_reset(ctx, cmd, 6)
			cvk.cmd_ts(ctx, cmd, 0, {.TOP_OF_PIPE})
		}
		// CHUD_MOE_TS=1 + CHUD_DECODE_TS=1: per-dispatch table of the (synchronously waited) small-B MoE command buffer
		moe_dprof = use_ts && decode_ts_enabled()
		if moe_dprof do cvk.dprof_begin(ctx, 1, cmd, false)
		pf_ts = mc.pf_gpu.base >= 0
		if pf_ts do cvk.cmd_ts(ctx, cmd, u32(mc.pf_gpu.base + 2), {.TOP_OF_PIPE})
		if pf_ts && mc.pf_gpu.dispatch do cvk.dprof_begin(ctx, 1, cmd, false)


		// 2a+2b. Shared Expert + Resident GPU Hit Experts (overlapped with BDA when grouped!)
		total_hits = len(hit_tok_idx)
		if total_hits > 0 && moe_use_grouped(mc, qb, hit_groups[:], batch_b) {
			if use_ts do cvk.cmd_ts(ctx, cmd, 1)
			if !moe_record_grouped_bda(
				mc, ctx, qb, cmd, x_gpu, y_gpu, shexp_gate_gpu, shexp, true,
				hit_groups[:], hit_tok_idx[:], tok_map, batch_b,
				swiglu_pipe, gather_pipe, scatter_pipe, use_ts,
			) {
				return rebar_partial, false, false
			}
		} else {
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

				if total_hits == 0 {
					dm := mc.d_model
					sc_b := [2]cvk.Buffer_Slice{y_gpu, shexp_gate_gpu}
					if !cvk.cmd_dispatch(ctx, cmd, scale_sh_p, sc_b[:], &dm, size_of(u32), (mc.d_model + 255) / 256, u32(batch_b), 1) do return rebar_partial, false, false
					cvk.cmd_compute_barrier(cmd)
				}
			} else if total_hits == 0 {
				vk.CmdFillBuffer(cmd, y_gpu.buf, y_gpu.offset, vk.DeviceSize(batch_b * d_model * size_of(f32)), 0)
				cvk.cmd_compute_barrier(cmd)
			}
			if use_ts do cvk.cmd_ts(ctx, cmd, 1)

			if total_hits > 0 {
				sc_mode: u32 = 1 if shexp.enabled else 3
				if !moe_record_hit_groups(
					mc, ctx, qb, cmd, x_gpu, y_gpu, shexp_gate_gpu, sc_mode,
					hit_groups[:], hit_tok_idx[:], tok_map, batch_b,
					swiglu_pipe, gather_pipe, scatter_pipe, use_ts,
				) {
					return rebar_partial, false, false
				}
			}
		}
		if moe_dprof do cvk.dprof_end(ctx, 1)
		use_ts = use_ts && total_hits > 0
		if use_ts do cvk.cmd_ts(ctx, cmd, 5)
		if pf_ts {
			if mc.pf_gpu.dispatch do cvk.dprof_end(ctx, 1)
			cvk.cmd_ts(ctx, cmd, u32(mc.pf_gpu.base + 3), {.BOTTOM_OF_PIPE})
			mc.pf_gpu.wrote[1] = true
		}

		if !cvk.vk_check(vk.EndCommandBuffer(cmd), "EndCommandBuffer(moe_prefill)") do return rebar_partial, false, false
		if !cvk.submit_compute_moe_async(ctx, max_wait_tl, use_fence = !(async_chain && !use_ts)) do return rebar_partial, false, false
	} else {
		cvk.reset_descriptor_pool_moe(ctx) // cmd2 (promotions) records from the MoE pool
	}
	do_async := async_chain && !use_ts

	// 2c. If split-DMA: while GPU is ALREADY chewing through shexp + resident hits, copy promoted experts to
	// staging, kick async DMA, and submit cmd2 (waiting on tl_promo) so DMA overlaps completely with GPU compute!
	submitted_cmd2 := false
	if do_split_dma {
		need_ephem_wait := ephem_used > 0 && (mc.ephem_in_flight || (ephem_bank_used >= 0 ? mc.ephem_bank_in_flight[ephem_bank_used] : (mc.ephem_bank_in_flight[0] || mc.ephem_bank_in_flight[1])))
		if need_ephem_wait {
			if !cvk.wait_compute_moe_both(ctx) do return rebar_partial, false, false
			mc.ephem_in_flight = false
			mc.ephem_bank_in_flight = {}
		}
		t_pc0 := time.now()
		if sbp_on {
			mc.sb_prof.n_promo += u64(len(promo_items))
		} else if pfp_on {
			mc.pf_prof.n_promo += u64(len(promo_items))
		}
		st_slot, st_ptr, st_off, _, st_ok := cvk.acquire_staging_slot(ctx)
		if !st_ok do return rebar_partial, false, false
		promo_copy_parallel(mc, pool, ram_experts, promo_items[:], st_ptr)
		for &op in copy_ops do op.src_offset += st_off
		tl_promo, p_ok := cvk.submit_staging_batch_async(ctx, copy_ops[:], int(st_slot))
		if !p_ok do return rebar_partial, false, false
		for it in promo_items {
			mc.slots[it.slot_idx].ready_timeline = tl_promo
		}
		promo_acc_us += time.duration_microseconds(time.since(t_pc0))

		cmd2, c2_ok := cvk.begin_compute2(ctx)
		if !c2_ok do return rebar_partial, false, false
		if pf_ts do cvk.cmd_ts(ctx, cmd2, u32(mc.pf_gpu.base + 4), {.TOP_OF_PIPE})
		cvk.cmd_compute_barrier(cmd2) // serialize after cmd's writes to hit_x/tmp_act/hit_y/y_gpu
		if !moe_record_hit_groups(
			mc, ctx, qb, cmd2, x_gpu, y_gpu, shexp_gate_gpu, 0,
			promo_hit_groups[:], promo_hit_tok_idx[:], promo_tok_map, batch_b,
			swiglu_pipe, gather_pipe, scatter_pipe, false,
		) {
			return rebar_partial, false, false
		}
		if pf_ts {
			cvk.cmd_ts(ctx, cmd2, u32(mc.pf_gpu.base + 5), {.BOTTOM_OF_PIPE})
			mc.pf_gpu.wrote[2] = true
		}
		if !cvk.vk_check(vk.EndCommandBuffer(cmd2), "EndCommandBuffer(moe_promo)") do return rebar_partial, false, false
		if !cvk.submit_compute2_async(ctx, tl_promo, use_fence = !do_async) do return rebar_partial, false, false
		submitted_cmd2 = true
	}

	// 3. Pack and CONCURRENTLY evaluate ALL remaining miss expert groups on 8-thread Zen 3 AVX2 pool!
	t_cpu_start := time.now()
	if sbp_on {
		mc.sb_prof.promo_us += promo_acc_us
		mc.sb_prof.bucket_us += time.duration_microseconds(time.diff(t_start, t_gpu_sub)) - (0 if do_split_dma else promo_acc_us)
		mc.sb_prof.record_us += time.duration_microseconds(time.diff(t_gpu_sub, t_cpu_start)) - (promo_acc_us if do_split_dma else 0)
	} else if pfp_on {
		mc.pf_prof.promo_us += promo_acc_us
		mc.pf_prof.bucket_us += time.duration_microseconds(time.diff(t_start, t_gpu_sub)) - (0 if do_split_dma else promo_acc_us)
		mc.pf_prof.record_us += time.duration_microseconds(time.diff(t_gpu_sub, t_cpu_start)) - (promo_acc_us if do_split_dma else 0)
	}
	cpu_exps := cpu_ram_experts if len(cpu_ram_experts) > 0 else ram_experts
	use_q8 := mc.use_cpu_q8k && len(cpu_exps) > 0 &&
	          quant.avx2_q8k_supported(cpu_exps[0].gate_fmt) &&
	          quant.avx2_q8k_supported(cpu_exps[0].up_fmt) &&
	          quant.avx2_q8k_supported(cpu_exps[0].down_fmt)
	miss_tok_ids := make([dynamic]u16, 0, batch_b * top_k, context.temp_allocator)
	miss_tok_slots := make([]u32, batch_b * 8, context.temp_allocator)
	miss_tok_wts   := make([]f32, batch_b * 8, context.temp_allocator)
	miss_tok_cnts  := make([]u8,  batch_b, context.temp_allocator)

	for cand in miss_cands {
		if is_promoted[cand.expert_id] do continue
		e := int(cand.expert_id)
		b_slice := buckets[offsets[e] : offsets[e] + cand.cnt]
		mc.stats.cpu_misses += u64(cand.cnt)
		off := len(miss_assigns)
		append(&miss_groups, Prefill_Miss_Group{expert_id = cand.expert_id, off = off, cnt = cand.cnt})
		for a in b_slice {
			slot_idx := u32(len(miss_assigns))
			if !use_q8 {
				src_x := x_cpu[int(a.tok) * d_model : (int(a.tok) + 1) * d_model]
				dst_x := mc.miss_x_host[int(slot_idx) * d_model : (int(slot_idx) + 1) * d_model]
				copy(dst_x, src_x)
			}
			append(&miss_tok_ids, a.tok)
			append(&miss_assigns, a)
			c_t := int(miss_tok_cnts[a.tok])
			miss_tok_slots[int(a.tok) * 8 + c_t] = slot_idx
			miss_tok_wts[int(a.tok) * 8 + c_t]   = a.wt
			miss_tok_cnts[a.tok] = u8(c_t + 1)
		}
	}
	total_misses := len(miss_assigns)
	if total_misses > 0 && use_q8 {
		q8_stride := (d_model / 256) * quant.Q8_K_BLOCK_BYTES
		qjob := Quant_X_Job{x_cpu = x_cpu, x_q8 = mc.cpu_x_q8, d_model = d_model, q8_stride = q8_stride}
		if batch_b >= 16 {
			cpu.parallel_for(pool, batch_b, rawptr(&qjob), quant_x_worker, min_chunk = 4)
		} else {
			quant_x_worker(rawptr(&qjob), 0, batch_b)
		}
	}
	t_cpu_exec0 := time.now()
	if sbp_on {
		mc.sb_prof.n_miss_grps += u64(len(miss_groups))
	} else if pfp_on {
		mc.pf_prof.n_miss_grps += u64(len(miss_groups))
		mc.pf_prof.n_miss_toks += u64(total_misses)
		mc.pf_prof.pack_us += time.duration_microseconds(time.diff(t_cpu_start, t_cpu_exec0))
	}

	if total_misses > 0 {
		job := Prefill_CPU_Job {
			mc          = mc,
			ram_experts = cpu_exps,
			groups      = miss_groups[:],
			tok_ids     = miss_tok_ids[:],
			use_q8k     = use_q8,
		}
		is_exl3_layer := len(cpu_exps) > 0 && is_exl3_fmt(cpu_exps[0].gate_fmt)
		if len(miss_groups) >= 16 {
			cpu.parallel_for(pool, len(miss_groups), rawptr(&job), prefill_cpu_miss_worker, min_chunk = 1)
		} else if is_exl3_layer {
			job.exl3_xh_g = make([]f32, total_misses * d_model, context.temp_allocator)
			job.exl3_xh_u = make([]f32, total_misses * d_model, context.temp_allocator)
			job.exl3_xh_d = make([]f32, total_misses * d_ff, context.temp_allocator)
			for grp in miss_groups {
				desc := cpu_exps[grp.expert_id]
				x_sl := mc.miss_x_host[grp.off * d_model : (grp.off + grp.cnt) * d_model]
				quant.avx2_exl3_fwht_in(x_sl, (cast([^]u16)desc.gate_suh_ptr)[:d_model], job.exl3_xh_g[grp.off * d_model : (grp.off + grp.cnt) * d_model], d_model, grp.cnt)
				quant.avx2_exl3_fwht_in(x_sl, (cast([^]u16)desc.up_suh_ptr)[:d_model],   job.exl3_xh_u[grp.off * d_model : (grp.off + grp.cnt) * d_model], d_model, grp.cnt)
			}
			n_ff_blks := d_ff / 128
			cpu.parallel_for(pool, len(miss_groups) * (2 * n_ff_blks), rawptr(&job), prefill_cpu_miss_exl3_gu_worker, min_chunk = 1)
			for grp in miss_groups {
				desc := cpu_exps[grp.expert_id]
				g_sl := mc.miss_g_host[grp.off * d_ff : (grp.off + grp.cnt) * d_ff]
				u_sl := mc.miss_u_host[grp.off * d_ff : (grp.off + grp.cnt) * d_ff]
				quant.avx2_swiglu_f32(g_sl, u_sl)
				quant.avx2_exl3_fwht_in(g_sl, (cast([^]u16)desc.down_suh_ptr)[:d_ff], job.exl3_xh_d[grp.off * d_ff : (grp.off + grp.cnt) * d_ff], d_ff, grp.cnt)
			}
			n_dm_blks := d_model / 128
			cpu.parallel_for(pool, len(miss_groups) * n_dm_blks, rawptr(&job), prefill_cpu_miss_exl3_dn_worker, min_chunk = 1)
		} else {
			n_q8_blks := len(miss_groups) * (d_ff / 256)
			if use_q8 && n_q8_blks >= 8 {
				cpu.parallel_for(pool, n_q8_blks, rawptr(&job), prefill_cpu_miss_gu_q8_blk_worker, min_chunk = 1)
			} else {
				cpu.parallel_for(pool, len(miss_groups) * d_ff, rawptr(&job), prefill_cpu_miss_gu_row_worker, min_chunk = 32)
				if use_q8 {
					act_q8_stride := (d_ff / 256) * quant.Q8_K_BLOCK_BYTES
					qact := Quant_X_Job{x_cpu = mc.miss_g_host, x_q8 = mc.cpu_act_q8, d_model = d_ff, q8_stride = act_q8_stride}
					if total_misses >= 4 {
						cpu.parallel_for(pool, total_misses, rawptr(&qact), quant_x_worker, min_chunk = 1)
					} else {
						quant_x_worker(rawptr(&qact), 0, total_misses)
					}
				}
			}
			cpu.parallel_for(pool, len(miss_groups) * d_model, rawptr(&job), prefill_cpu_miss_down_row_worker, min_chunk = 64)
		}
		t_scat0 := time.now()
		if pfp_on do mc.pf_prof.cpu_us += time.duration_microseconds(time.diff(t_cpu_exec0, t_scat0))

		// Parallel AVX2 scatter-add weighted miss outputs into cpu_partial[0 .. batch_b * d_model)
		sjob := Prefill_Scatter_Job {
			miss_y    = mc.miss_y_host,
			partial   = mc.cpu_partial[:batch_b * d_model],
			tok_slots = miss_tok_slots,
			tok_wts   = miss_tok_wts,
			tok_cnts  = miss_tok_cnts,
			d_model   = d_model,
		}
		if batch_b >= 16 {
			cpu.parallel_for(pool, batch_b, rawptr(&sjob), prefill_cpu_scatter_worker, min_chunk = 8)
		} else {
			prefill_cpu_scatter_worker(rawptr(&sjob), 0, batch_b)
		}
		if pfp_on do mc.pf_prof.scatter_us += time.duration_microseconds(time.since(t_scat0))
	}
	mc.stats.cpu_time_us += time.duration_microseconds(time.since(t_cpu_start))
	t_wait0 := time.now()
	if sbp_on do mc.sb_prof.cpu_us += time.duration_microseconds(time.diff(t_cpu_start, t_wait0))

	if !do_async {
		if submitted_cmd2 {
			if !cvk.wait_compute_moe_both(ctx) do return rebar_partial, false, false
		} else {
			if !cvk.wait_compute_moe(ctx) do return rebar_partial, false, false
		}
		mc.ephem_in_flight = false
		mc.ephem_bank_in_flight = {}
	} else if ephem_used > 0 {
		if ephem_bank_used >= 0 {
			mc.ephem_bank_in_flight[ephem_bank_used] = true
			mc.ephem_bank = 1 - ephem_bank_used
		} else {
			mc.ephem_in_flight = true
		}
	}
	mc.stats.gpu_time_us += time.duration_microseconds(time.since(t_gpu_sub))
	t_tail0 := time.now()
	if moe_dprof do cvk.dprof_collect(ctx, 1)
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
	} else if pfp_on {
		mc.pf_prof.wait_us += time.duration_microseconds(time.diff(t_wait0, t_tail0))
		defer mc.pf_prof.tail_us += time.duration_microseconds(time.since(t_tail0))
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
			if did_p { promoted += 1 } else if t_layer.free_cursor < t_layer.slot_end { break }
		}
	}

	mc.stats.overlap_wall_us += time.duration_microseconds(time.since(t_start))
	return rebar_partial, has_cpu_miss, true
}
