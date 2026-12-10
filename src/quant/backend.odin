package chud_quant

import "core:fmt"
import "core:os"
import "core:strconv"
import vk "vendor:vulkan"

import "../cpu"
import cvk "../vk"

foreign import avx2 "../../build/libavx2_kernels.a"

@(default_calling_convention = "c")
foreign avx2 {
	chud_avx2_gemv_rows :: proc(
		format_id: u32,
		w_base: rawptr,
		x: [^]f32,
		y: [^]f32,
		row_start: u32,
		row_end: u32,
		cols: u32,
		scale: f32,
		accumulate: u32,
	) ---
	chud_avx2_dequant_row_iq4_nl :: proc(src: rawptr, dst: [^]f32, cols: u32) ---
	chud_avx2_gemm_packed :: proc(
		format_id: u32,
		w_base: rawptr,
		X: [^]f32,
		Y: [^]f32,
		rows: u32,
		cols: u32,
		batch_m: u32,
	) ---
	chud_avx2_gemm_packed_rows :: proc(
		format_id: u32,
		w_base: rawptr,
		X: [^]f32,
		Y: [^]f32,
		total_rows: u32,
		row_start: u32,
		row_end: u32,
		cols: u32,
		batch_m: u32,
	) ---
	chud_avx2_quantize_q8_k :: proc(x: [^]f32, y_out: rawptr, cols: u32) ---
	chud_avx2_q8k_supported :: proc(format_id: u32) -> u32 ---
	chud_avx2_gemv_q8k_rows :: proc(
		format_id: u32,
		w_base: rawptr,
		x_q8: rawptr,
		y: [^]f32,
		row_start: u32,
		row_end: u32,
		cols: u32,
		scale: f32,
		accumulate: u32,
	) ---
	chud_avx2_gemm_q8k_indexed_rows :: proc(
		format_id: u32,
		w_base: rawptr,
		x_q8_pool: rawptr,
		tok_indices: [^]u16,
		Y: [^]f32,
		total_rows: u32,
		row_start: u32,
		row_end: u32,
		cols: u32,
		batch_m: u32,
	) ---
	chud_avx2_gemm_q8k_gu_swiglu_indexed_rows :: proc(
		format_id: u32,
		gate_base: rawptr,
		up_base: rawptr,
		x_q8_pool: rawptr,
		tok_indices: [^]u16,
		G_out: [^]f32,
		U_tmp: [^]f32,
		total_rows: u32,
		row_start: u32,
		row_end: u32,
		cols: u32,
		batch_m: u32,
		gate_skip_thresh: f32,
	) ---
	chud_avx2_axpy_f32 :: proc(dst: [^]f32, src: [^]f32, weight: f32, n: u32) ---
	chud_avx2_swiglu_f32 :: proc(gate_io: [^]f32, up: [^]f32, n: u32) ---
	chud_avx2_exl3_fwht_in :: proc(x: [^]f32, suh_f16: [^]u16, xh_out: [^]f32, cols: u32, batch_m: u32) ---
	chud_avx2_exl3_set_wide_min_batch :: proc(min_b: u32) ---
	chud_avx2_exl3_gemm_cols :: proc(
		trellis_ptr: rawptr,
		xh: [^]f32,
		svh_f16: [^]u16,
		Y: [^]f32,
		rows: u32,
		cols: u32,
		nblk_start: u32,
		nblk_end: u32,
		batch_m: u32,
		ka: u32,
		half_rate: u32,
		cb_id: u32,
		scale: f32,
		accumulate: u32,
	) ---
}

Exl3_Codebook :: enum u8 {
	INST3 = 0,
	MCG   = 1,
	MUL1  = 2,
}

Q8_K_BLOCK_BYTES :: 320

Gemv_Push :: struct {
	rows:       u32,
	cols:       u32,
	batch_size: u32,
	add_to_y:   u32,
	scale:      f32,
}

Tensor_View :: struct {
	format:   Quant_Format,
	slice:    cvk.Buffer_Slice,
	rows:     u32,
	cols:     u32,
	exl3_suh: cvk.Buffer_Slice,
	exl3_svh: cvk.Buffer_Slice,
	exl3_ka:  u8,
}

Quant_Linear_VTable :: struct {
	format:       Quant_Format,
	shader_name:  string,
	gemv4_shader: string, // multi-token (4 tokens / workgroup) gemv variant, "" if none
	moe_gu_shader: string, // fused MoE gate+up+SwiGLU over all expert groups (shaders/gemv_main.glsl)
	moe_dn_shader: string, // fused MoE down over all expert groups
	moe_gu1_shader: string, // ... 1-token-per-group variants (GEMV_NB=1)
	moe_dn1_shader: string,
	gemm_shader:  string, // M_TILE=8 batched GEMM shader when batch_size > 1
	uses_iq_luts: bool,
	gpu_gemv:     proc(
		qb: ^Quant_Backend,
		ctx: ^cvk.Context,
		cmd: vk.CommandBuffer,
		w: Tensor_View,
		x, y: cvk.Buffer_Slice,
		batch_size: u32,
		scale: f32,
		add_to_y: bool,
	) -> bool,
	cpu_gemv:     proc(
		format: Quant_Format,
		w_ptr: rawptr,
		x: []f32,
		y: []f32,
		rows, cols: int,
		scale: f32,
		accumulate: bool,
		pool: ^cpu.Thread_Pool,
	),
}

Quant_Backend :: struct {
	iq_lut_buf:       cvk.Buffer,
	exl3_xh_buf:      cvk.Buffer, // lazily allocated scratch for EXL3 split-K partials
	exl3_xh_ring_idx: u32,
	vtables:     map[Quant_Format]Quant_Linear_VTable,
	// Smallest batch routed to the LDS-tiled gemm_* kernels (smaller batches use gemv4_*/gemv_*).
	// The 16-token gemm tiles waste most of their work at B < 8. Env CHUD_GEMM_MIN_B overrides.
	gemm_min_batch: u32,
	// Use gemv4_* (weight loaded once per 4 tokens) for 2 <= B < gemm_min_batch. Env CHUD_GEMV4=0 disables.
	use_gemv4:      bool,
	// Split-K for GGUF Q8_0 gemv/gemv4 with few rows and long rows (the 8192 -> 260 HC down-injects launch only
	// 65 workgroups otherwise). Env CHUD_GEMV_SPLITK=N (0/1 = off). Partials live in a 2-slot ring.
	gemv_split_k:   u32,
	gemv_sk_buf:    cvk.Buffer,
	gemv_sk_slot:   u32,
	// Q6_K gemv with K = 256 (HC up-projections) via gemv{,4}_k256_q6_k: x in VGPRs, 8 rows per wave.
	// Env CHUD_GEMV_K256=0 disables.
	gemv_k256:      bool,
	// Q5_K / Q6_K gemv via gemv{,4}_r4_<fmt>: 4 rows per wave, x in VGPRs, no LDS/barriers. Env CHUD_GEMV_RPW=0 disables.
	gemv_rpw:       bool,
}

GEMV_SK_SLOT_BYTES :: 256 * 1024

@(private)
CPU_Gemv_Job :: struct {
	format_id:  u32,
	w_ptr:      rawptr,
	x:          [^]f32,
	y:          [^]f32,
	cols:       u32,
	scale:      f32,
	accumulate: u32,
}

@(private)
cpu_gemv_worker :: proc(ctx_raw: rawptr, start, end: int) {
	j := cast(^CPU_Gemv_Job)ctx_raw
	chud_avx2_gemv_rows(j.format_id, j.w_ptr, j.x, j.y, u32(start), u32(end), j.cols, j.scale, j.accumulate)
}

@(private)
default_cpu_gemv :: proc(
	format: Quant_Format,
	w_ptr: rawptr,
	x: []f32,
	y: []f32,
	rows, cols: int,
	scale: f32,
	accumulate: bool,
	pool: ^cpu.Thread_Pool,
) {
	job := CPU_Gemv_Job {
		format_id  = u32(format),
		w_ptr      = w_ptr,
		x          = raw_data(x),
		y          = raw_data(y),
		cols       = u32(cols),
		scale      = scale,
		accumulate = 1 if accumulate else 0,
	}
	cpu.parallel_for(pool, rows, rawptr(&job), cpu_gemv_worker, min_chunk = 32)
}

@(private)
default_gpu_gemv :: proc(
	qb: ^Quant_Backend,
	ctx: ^cvk.Context,
	cmd: vk.CommandBuffer,
	w: Tensor_View,
	x, y: cvk.Buffer_Slice,
	batch_size: u32,
	scale: f32,
	add_to_y: bool,
) -> bool {
	vt, found := qb.vtables[w.format]
	if !found {
		fmt.eprintf("[quant ERROR] No GPU vtable registered for format %v\n", w.format)
		return false
	}
	num_bindings: u32 = 4 if vt.uses_iq_luts else 3
	use_gemm  := (batch_size >= qb.gemm_min_batch) && (len(vt.gemm_shader) > 0)
	use_gemv4 := !use_gemm && batch_size > 1 && qb.use_gemv4 && (len(vt.gemv4_shader) > 0)
	sname := vt.gemm_shader if use_gemm else (vt.gemv4_shader if use_gemv4 else vt.shader_name)
	pipe, ok := cvk.get_pipeline(ctx, sname, num_bindings, size_of(Gemv_Push), true)
	if !ok do return false

	pc := Gemv_Push {
		rows       = w.rows,
		cols       = w.cols,
		batch_size = batch_size,
		add_to_y   = 1 if add_to_y else 0,
		scale      = scale,
	}
	gx := ((w.rows + 7) / 8) if use_gemm else ((w.rows + 3) / 4)
	gz := ((batch_size + 31) / 32) if use_gemm else (((batch_size + 3) / 4) if use_gemv4 else batch_size)

	if part_sl, split_k, eligible, sk_ok := gemv_q8_splitk_partials(qb, ctx, cmd, w, x, batch_size, scale, use_gemv4); eligible {
		if !sk_ok do return false
		cvk.cmd_compute_barrier(cmd)
		p_red, r_ok := cvk.get_pipeline(ctx, "exl3_splitk_reduce", 2, 4 * size_of(u32), true)
		if !r_ok do return false
		Red_Push :: struct { rows, batch_size, split_k, add_to_y: u32 }
		rp := Red_Push{rows = w.rows, batch_size = batch_size, split_k = split_k, add_to_y = 1 if add_to_y else 0}
		rb := [2]cvk.Buffer_Slice{part_sl, y}
		return cvk.cmd_dispatch(ctx, cmd, p_red, rb[:], &rp, size_of(Red_Push), (w.rows + 255) / 256, batch_size, 1)
	}
	if !use_gemm && qb.gemv_k256 && w.format == .Q6_K && w.cols == 256 {
		k_pipe := cvk.get_pipeline(ctx, "gemv4_k256_q6_k" if use_gemv4 else "gemv_k256_q6_k", 3, size_of(Gemv_Push), true) or_return
		k_bufs := [3]cvk.Buffer_Slice{w.slice, x, y}
		return cvk.cmd_dispatch(ctx, cmd, k_pipe, k_bufs[:], &pc, size_of(Gemv_Push), (w.rows + 31) / 32, 1, gz)
	}
	if !use_gemm && qb.gemv_rpw && w.cols % 256 == 0 {
		r_name := ""
		#partial switch w.format {
		case .Q5_K: r_name = "gemv4_r4_q5_k" if use_gemv4 else "gemv_r4_q5_k"
		case .Q6_K: r_name = "gemv4_r4_q6_k" if use_gemv4 else "gemv_r4_q6_k"
		}
		if len(r_name) > 0 {
			r_pipe := cvk.get_pipeline(ctx, r_name, 3, size_of(Gemv_Push), true) or_return
			r_gx := (w.rows + 15) / 16
			r_bufs := [3]cvk.Buffer_Slice{w.slice, x, y}
			return cvk.cmd_dispatch(ctx, cmd, r_pipe, r_bufs[:], &pc, size_of(Gemv_Push), r_gx, 1, gz)
		}
	}
	if vt.uses_iq_luts {
		bufs := [4]cvk.Buffer_Slice{w.slice, x, y, cvk.buffer_full_slice(&qb.iq_lut_buf)}
		return cvk.cmd_dispatch(ctx, cmd, pipe, bufs[:], &pc, size_of(Gemv_Push), gx, 1, gz)
	}
	bufs := [3]cvk.Buffer_Slice{w.slice, x, y}
	return cvk.cmd_dispatch(ctx, cmd, pipe, bufs[:], &pc, size_of(Gemv_Push), gx, 1, gz)
}

// Split-K partials for GGUF Q8_0 with rows <= 512 and >= 4096 columns (>= 8 blocks per split): dispatches
// gemv{,4}_sk_q8_0 into the next 2-slot ring buffer. eligible = false -> nothing recorded, use the plain path.
@(private)
gemv_q8_splitk_partials :: proc(
	qb: ^Quant_Backend, ctx: ^cvk.Context, cmd: vk.CommandBuffer, w: Tensor_View, x: cvk.Buffer_Slice,
	batch_size: u32, scale: f32, use_gemv4: bool,
) -> (part_sl: cvk.Buffer_Slice, split_k: u32, eligible: bool, ok: bool) {
	split_k = qb.gemv_split_k
	if w.format != .Q8_0 || split_k <= 1 || w.rows > 512 || w.cols < 4096 || w.cols / 32 < split_k * 8 ||
	   u64(split_k) * u64(batch_size) * u64(w.rows) * size_of(f32) > GEMV_SK_SLOT_BYTES ||
	   batch_size >= qb.gemm_min_batch {
		return {}, 0, false, true
	}
	eligible = true
	if qb.gemv_sk_buf.handle == 0 {
		qb.gemv_sk_buf = cvk.create_buffer(ctx, 2 * GEMV_SK_SLOT_BYTES, .VRAM_LOCAL) or_return
	}
	part_bytes := vk.DeviceSize(u64(split_k) * u64(batch_size) * u64(w.rows) * size_of(f32))
	part_sl = cvk.buffer_sub_slice(&qb.gemv_sk_buf, vk.DeviceSize(qb.gemv_sk_slot) * GEMV_SK_SLOT_BYTES, part_bytes)
	qb.gemv_sk_slot ~= 1
	sk_pipe := cvk.get_pipeline(ctx, "gemv4_sk_q8_0" if use_gemv4 else "gemv_sk_q8_0", 3, size_of(Gemv_Push), true) or_return
	pc := Gemv_Push{rows = w.rows, cols = w.cols, batch_size = batch_size, add_to_y = 0, scale = scale}
	gz := ((batch_size + 3) / 4) if use_gemv4 else batch_size
	sk_bufs := [3]cvk.Buffer_Slice{w.slice, x, part_sl}
	ok = cvk.cmd_dispatch(ctx, cmd, sk_pipe, sk_bufs[:], &pc, size_of(Gemv_Push), (w.rows + 15) / 16, split_k, gz)
	return
}

// HC low-rank mix: y = (W @ x) * scale ([B, rows]) and lo = silu(y[:, :n_silu]) ([B, n_silu]) in split-K form,
// with the reduce and the SiLU fused into one dispatch. handled = false -> caller runs gemv + silu itself.
gpu_gemv_q8_splitk_silu :: proc(
	qb: ^Quant_Backend, ctx: ^cvk.Context, cmd: vk.CommandBuffer, w: Tensor_View, x, y, lo: cvk.Buffer_Slice,
	n_silu: u32, batch_size: u32, scale: f32,
) -> (handled: bool, ok: bool) {
	use_gemv4 := batch_size > 1 && qb.use_gemv4
	part_sl, split_k, eligible := gemv_q8_splitk_partials(qb, ctx, cmd, w, x, batch_size, scale, use_gemv4) or_return
	if !eligible do return false, true
	cvk.cmd_compute_barrier(cmd)
	p_red := cvk.get_pipeline(ctx, "splitk_reduce_silu", 3, 4 * size_of(u32), true) or_return
	Red_Push :: struct { rows, batch_size, split_k, n_silu: u32 }
	rp := Red_Push{rows = w.rows, batch_size = batch_size, split_k = split_k, n_silu = n_silu}
	rb := [3]cvk.Buffer_Slice{part_sl, y, lo}
	return true, cvk.cmd_dispatch(ctx, cmd, p_red, rb[:], &rp, size_of(Red_Push), (w.rows + 255) / 256, batch_size, 1)
}

@(private)
exl3_gpu_gemv :: proc(
	qb: ^Quant_Backend,
	ctx: ^cvk.Context,
	cmd: vk.CommandBuffer,
	w: Tensor_View,
	x, y: cvk.Buffer_Slice,
	batch_size: u32,
	scale: f32,
	add_to_y: bool,
) -> bool {
	cb := Exl3_Codebook.MUL1 if w.format == .EXL3_MUL1 else Exl3_Codebook.MCG
	split_k: u32 = 1
	if w.rows <= 512 && w.cols >= 4096 {
		split_k = 16
	} else if w.rows == 128 && w.cols >= 2048 {
		split_k = 8
	} else if w.rows == 2048 && w.cols >= 4096 {
		split_k = 2
	}
	part_sl: cvk.Buffer_Slice
	if split_k > 1 {
		need := vk.DeviceSize(u64(split_k) * u64(batch_size) * u64(w.rows) * size_of(f32))
		if qb.exl3_xh_buf.handle == 0 || qb.exl3_xh_buf.size < need {
			if qb.exl3_xh_buf.handle != 0 {
				cvk.destroy_buffer(ctx, &qb.exl3_xh_buf)
			}
			alloc_sz := max(need, vk.DeviceSize(2 * 1024 * 1024))
			ok: bool
			qb.exl3_xh_buf, ok = cvk.create_buffer(ctx, alloc_sz, .VRAM_LOCAL)
			if !ok do return false
		}
		part_sl = cvk.buffer_sub_slice(&qb.exl3_xh_buf, 0, need)
	}
	return gpu_exl3_matmul(
		ctx, cmd, w.slice, w.exl3_suh, w.exl3_svh, x, part_sl, y,
		w.rows, w.cols, batch_size, int(w.exl3_ka), cb, scale, add_to_y, split_k,
	)
}

backend_init :: proc(ctx: ^cvk.Context) -> (qb: Quant_Backend, ok: bool) {
	// Pack all IQ LUTs into a single 15,936-byte read-only VRAM buffer matching shaders/common.glsl offsets
	TOTAL_UINTS :: 16 + 128 + 256 + 512 + 1024 + 2048 // 3984 uint32s
	luts := make([]u32, TOTAL_UINTS, context.temp_allocator)

	off := 0
	for v in KVALUES_IQ4NL {
		luts[off] = transmute(u32)i32(v)
		off += 1
	}
	for v in KSIGNS_IQ2XS {
		luts[off] = u32(v)
		off += 1
	}
	for v in IQ3XXS_GRID {
		luts[off] = v
		off += 1
	}
	for v in IQ3S_GRID {
		luts[off] = v
		off += 1
	}
	for v in IQ2XS_GRID {
		luts[off + 0] = u32(v & 0xFFFFFFFF)
		luts[off + 1] = u32(v >> 32)
		off += 2
	}
	for v in IQ2S_GRID {
		luts[off + 0] = u32(v & 0xFFFFFFFF)
		luts[off + 1] = u32(v >> 32)
		off += 2
	}
	assert(off == TOTAL_UINTS)

	buf, buf_ok := cvk.create_buffer(ctx, vk.DeviceSize(TOTAL_UINTS * size_of(u32)), .VRAM_LOCAL)
	if !buf_ok do return qb, false
	if !cvk.upload_bytes(ctx, cvk.buffer_full_slice(&buf), raw_data(luts), vk.DeviceSize(TOTAL_UINTS * size_of(u32))) {
		cvk.destroy_buffer(ctx, &buf)
		return qb, false
	}
	qb.iq_lut_buf = buf
	qb.vtables = make(map[Quant_Format]Quant_Linear_VTable)
	qb.gemm_min_batch = 8
	qb.use_gemv4 = true
	if env, found := os.lookup_env("CHUD_GEMV4", context.temp_allocator); found {
		qb.use_gemv4 = env != "0"
		fmt.printf("[quant] use_gemv4 = %v (CHUD_GEMV4)\n", qb.use_gemv4)
	}
	qb.gemv_split_k = 8
	qb.gemv_k256 = true
	qb.gemv_rpw = true
	if env, found := os.lookup_env("CHUD_GEMV_RPW", context.temp_allocator); found {
		qb.gemv_rpw = env != "0"
		fmt.printf("[quant] gemv_rpw = %v (CHUD_GEMV_RPW)\n", qb.gemv_rpw)
	}
	if env, found := os.lookup_env("CHUD_GEMV_K256", context.temp_allocator); found {
		qb.gemv_k256 = env != "0"
		fmt.printf("[quant] gemv_k256 = %v (CHUD_GEMV_K256)\n", qb.gemv_k256)
	}
	if env, found := os.lookup_env("CHUD_GEMV_SPLITK", context.temp_allocator); found {
		if v, v_ok := strconv.parse_int(env); v_ok && v >= 0 {
			qb.gemv_split_k = u32(v)
			fmt.printf("[quant] gemv_split_k = %d (CHUD_GEMV_SPLITK)\n", v)
		}
	}
	if env, found := os.lookup_env("CHUD_EXL3_CPU_WIDE_MIN_B", context.temp_allocator); found {
		if v, v_ok := strconv.parse_int(env); v_ok && v >= 0 {
			avx2_exl3_set_wide_min_batch(u32(v))
			fmt.printf("[quant] EXL3 CPU wide-batch min = %d (CHUD_EXL3_CPU_WIDE_MIN_B, 0 = off)\n", v)
		}
	}
	if env, found := os.lookup_env("CHUD_EXL3_GEMM_MIN_B", context.temp_allocator); found {
		if v, v_ok := strconv.parse_int(env); v_ok && v >= 0 {
			exl3_gemm_min_batch = u32(v)
			fmt.printf("[quant] exl3_gemm_min_batch = %d (CHUD_EXL3_GEMM_MIN_B, 0 = off)\n", v)
		}
	}
	if env, found := os.lookup_env("CHUD_GEMM_MIN_B", context.temp_allocator); found {
		if v, v_ok := strconv.parse_int(env); v_ok && v >= 2 {
			qb.gemm_min_batch = u32(v)
			fmt.printf("[quant] gemm_min_batch = %d (CHUD_GEMM_MIN_B)\n", v)
		}
	}

	reg :: proc(qb: ^Quant_Backend, f: Quant_Format, shader: string, gemm: string, iq: bool, has_moe: bool) {
		qb.vtables[f] = Quant_Linear_VTable {
			format         = f,
			shader_name    = shader,
			gemv4_shader   = fmt.aprintf("gemv4_%s", shader[len("gemv_"):]),
			moe_gu_shader  = fmt.aprintf("moe_gu_%s", shader[len("gemv_"):]) if has_moe else "",
			moe_dn_shader  = fmt.aprintf("moe_dn_%s", shader[len("gemv_"):]) if has_moe else "",
			moe_gu1_shader = fmt.aprintf("moe_gu1_%s", shader[len("gemv_"):]) if has_moe else "",
			moe_dn1_shader = fmt.aprintf("moe_dn1_%s", shader[len("gemv_"):]) if has_moe else "",
			gemm_shader    = gemm,
			uses_iq_luts   = iq,
			gpu_gemv       = default_gpu_gemv,
			cpu_gemv       = default_cpu_gemv,
		}
	}
	reg(&qb, .F32,     "gemv_f32",     "gemm_f32",     false, false)
	reg(&qb, .F16,     "gemv_f16",     "",             false, false)
	reg(&qb, .BF16,    "gemv_bf16",    "gemm_bf16",    false, false)
	reg(&qb, .Q4_0,    "gemv_q4_0",    "",             false, false)
	reg(&qb, .Q8_0,    "gemv_q8_0",    "gemm_q8_0",    false, true)
	reg(&qb, .Q4_K,    "gemv_q4_k",    "gemm_q4_k",    false, true)
	reg(&qb, .Q5_K,    "gemv_q5_k",    "gemm_q5_k",    false, true)
	reg(&qb, .Q6_K,    "gemv_q6_k",    "gemm_q6_k",    false, true)
	reg(&qb, .IQ4_NL,  "gemv_iq4_nl",  "",             true,  false)
	reg(&qb, .IQ4_XS,  "gemv_iq4_xs",  "gemm_iq4_xs",  true,  true)
	reg(&qb, .IQ3_XXS, "gemv_iq3_xxs", "gemm_iq3_xxs", true,  true)
	reg(&qb, .IQ3_S,   "gemv_iq3_s",   "gemm_iq3_s",   true,  true)
	reg(&qb, .IQ2_XS,  "gemv_iq2_xs",  "gemm_iq2_xs",  true,  true)
	reg(&qb, .IQ2_S,   "gemv_iq2_s",   "gemm_iq2_s",   true,  true)

	qb.vtables[.EXL3_MCG] = Quant_Linear_VTable {
		format   = .EXL3_MCG,
		gpu_gemv = exl3_gpu_gemv,
	}
	qb.vtables[.EXL3_MUL1] = Quant_Linear_VTable {
		format   = .EXL3_MUL1,
		gpu_gemv = exl3_gpu_gemv,
	}

	return qb, true
}

backend_destroy :: proc(ctx: ^cvk.Context, qb: ^Quant_Backend) {
	cvk.destroy_buffer(ctx, &qb.iq_lut_buf)
	if qb.exl3_xh_buf.handle != 0 {
		cvk.destroy_buffer(ctx, &qb.exl3_xh_buf)
	}
	if qb.gemv_sk_buf.handle != 0 {
		cvk.destroy_buffer(ctx, &qb.gemv_sk_buf)
	}
	for _, vt in qb.vtables {
		delete(vt.gemv4_shader)
		delete(vt.moe_gu_shader)
		delete(vt.moe_dn_shader)
		delete(vt.moe_gu1_shader)
		delete(vt.moe_dn1_shader)
	}
	delete(qb.vtables)
}

// Matches GLSL MoeGroup in shaders/gemv_main.glsl (32 bytes, std430)
Moe_Group_GPU :: struct #align(8) {
	w0_addr:  u64,
	w1_addr:  u64,
	tok_off:  u32,
	cnt:      u32,
	tok_pack: u32, // for B<=4 direct-X: tok0|(tok1<<8)|(tok2<<16)|(tok3<<24); 0xFFFFFFFF = sequential
	_pad:     u32,
}

// gpu_moe_grouped with the workgroup counts (x, n_groups, token tiles) read from `args` on the GPU
// (written by moe_route_plan). `single` selects the 1-token-per-group moe_gu1/dn1 variants.
gpu_moe_grouped_indirect :: proc(
	qb: ^Quant_Backend,
	ctx: ^cvk.Context,
	cmd: vk.CommandBuffer,
	format: Quant_Format,
	gate_up: bool,
	single: bool,
	table, x, y, args: cvk.Buffer_Slice,
	rows, cols: u32,
) -> bool {
	vt, found := qb.vtables[format]
	if !found do return false
	sname: string
	if single {
		sname = vt.moe_gu1_shader if gate_up else vt.moe_dn1_shader
	} else {
		sname = vt.moe_gu_shader if gate_up else vt.moe_dn_shader
	}
	if len(sname) == 0 do return false
	num_bindings: u32 = 4 if vt.uses_iq_luts else 3
	pipe, ok := cvk.get_pipeline(ctx, sname, num_bindings, size_of(Gemv_Push), true)
	if !ok do return false
	pc := Gemv_Push{rows = rows, cols = cols, batch_size = 0, add_to_y = 0, scale = 1.0}
	if vt.uses_iq_luts {
		bufs := [4]cvk.Buffer_Slice{table, x, y, cvk.buffer_full_slice(&qb.iq_lut_buf)}
		return cvk.cmd_dispatch_indirect(ctx, cmd, pipe, bufs[:], &pc, size_of(Gemv_Push), args)
	}
	bufs := [3]cvk.Buffer_Slice{table, x, y}
	return cvk.cmd_dispatch_indirect(ctx, cmd, pipe, bufs[:], &pc, size_of(Gemv_Push), args)
}

// BDA-unified fused grouped MoE projection over ALL `n_groups` experts across ALL VRAM slabs in 1 dispatch!
//   gate_up = true : y[tok, rows] = silu(Wg . x) * (Wu . x)
//   gate_up = false: y[tok, rows] = Wd . x
// Bindings: 0 = table (Moe_Group_GPU[]), 1 = x, 2 = y, [3 = iq_lut_buf].
gpu_moe_grouped :: proc(
	qb: ^Quant_Backend,
	ctx: ^cvk.Context,
	cmd: vk.CommandBuffer,
	format: Quant_Format,
	gate_up: bool,
	table, x, y: cvk.Buffer_Slice,
	rows, cols: u32,
	n_groups, max_cnt: u32,
) -> bool {
	vt, found := qb.vtables[format]
	if !found do return false
	sname: string
	if max_cnt == 1 {
		sname = vt.moe_gu1_shader if gate_up else vt.moe_dn1_shader
	} else {
		sname = vt.moe_gu_shader if gate_up else vt.moe_dn_shader
	}
	if len(sname) == 0 do return false
	num_bindings: u32 = 4 if vt.uses_iq_luts else 3
	pipe, ok := cvk.get_pipeline(ctx, sname, num_bindings, size_of(Gemv_Push), true)
	if !ok do return false
	pc := Gemv_Push{rows = rows, cols = cols, batch_size = 0, add_to_y = 0, scale = 1.0}
	gx := ((rows + 1) / 2) if gate_up else ((rows + MOE_DN_ROWS_PER_WG - 1) / MOE_DN_ROWS_PER_WG) // gate_up: 2 rows x {gate, up} per workgroup
	gz := 1 if max_cnt == 1 else (max_cnt + 3) / 4
	if vt.uses_iq_luts {
		bufs := [4]cvk.Buffer_Slice{table, x, y, cvk.buffer_full_slice(&qb.iq_lut_buf)}
		return cvk.cmd_dispatch(ctx, cmd, pipe, bufs[:], &pc, size_of(Gemv_Push), gx, n_groups, gz)
	}
	bufs := [3]cvk.Buffer_Slice{table, x, y}
	return cvk.cmd_dispatch(ctx, cmd, pipe, bufs[:], &pc, size_of(Gemv_Push), gx, n_groups, gz)
}

// Output rows per moe_dn{,1} workgroup (4 waves x MOE_DN_RPW in gemv_main.glsl).
MOE_DN_ROWS_PER_WG :: 16

gpu_moe_grouped_supported :: proc(qb: ^Quant_Backend, format: Quant_Format) -> bool {
	vt, found := qb.vtables[format]
	return found && len(vt.moe_gu_shader) > 0
}

gpu_gemv :: proc(
	qb: ^Quant_Backend,
	ctx: ^cvk.Context,
	cmd: vk.CommandBuffer,
	w: Tensor_View,
	x, y: cvk.Buffer_Slice,
	batch_size: u32 = 1,
	scale: f32 = 1.0,
	add_to_y := false,
	trailing_barrier := true,
) -> bool {
	vt, found := qb.vtables[w.format]
	if !found {
		fmt.eprintf("[quant ERROR] Unsupported GPU quant format %v\n", w.format)
		return false
	}
	return vt.gpu_gemv(qb, ctx, cmd, w, x, y, batch_size, scale, add_to_y)
}

cpu_gemv :: proc(
	qb: ^Quant_Backend,
	format: Quant_Format,
	w_ptr: rawptr,
	x: []f32,
	y: []f32,
	rows, cols: int,
	scale: f32 = 1.0,
	accumulate := false,
	pool: ^cpu.Thread_Pool = nil,
) {
	vt, found := qb.vtables[format]
	if !found {
		fmt.eprintf("[quant ERROR] Unsupported CPU quant format %v\n", format)
		return
	}
	vt.cpu_gemv(format, w_ptr, x, y, rows, cols, scale, accumulate, pool)
}

cpu_dequant_row_iq4_nl :: proc(src: rawptr, dst: []f32) {
	chud_avx2_dequant_row_iq4_nl(src, raw_data(dst), u32(len(dst)))
}

avx2_gemm_packed :: proc(
	format: Quant_Format,
	w_ptr: rawptr,
	x: []f32,
	y: []f32,
	rows, cols, batch_m: int,
) {
	chud_avx2_gemm_packed(u32(format), w_ptr, raw_data(x), raw_data(y), u32(rows), u32(cols), u32(batch_m))
}

avx2_gemm_packed_rows :: proc(
	format: Quant_Format,
	w_ptr: rawptr,
	x: []f32,
	y: []f32,
	total_rows, row_start, row_end, cols, batch_m: int,
) {
	chud_avx2_gemm_packed_rows(u32(format), w_ptr, raw_data(x), raw_data(y), u32(total_rows), u32(row_start), u32(row_end), u32(cols), u32(batch_m))
}

avx2_gemv_row_range :: proc(
	format: Quant_Format,
	w_ptr: rawptr,
	x: []f32,
	y: []f32,
	row_start, row_end, cols: int,
	scale: f32 = 1.0,
	accumulate := false,
) {
	chud_avx2_gemv_rows(
		u32(format), w_ptr, raw_data(x), raw_data(y),
		u32(row_start), u32(row_end), u32(cols),
		scale, 1 if accumulate else 0,
	)
}

avx2_q8k_supported :: proc(format: Quant_Format) -> bool {
	return chud_avx2_q8k_supported(u32(format)) != 0
}

avx2_quantize_q8_k :: proc(x: []f32, y_q8: []u8, cols: int) {
	chud_avx2_quantize_q8_k(raw_data(x), raw_data(y_q8), u32(cols))
}

avx2_gemv_q8k_row_range :: proc(
	format: Quant_Format,
	w_ptr: rawptr,
	x_q8: []u8,
	y: []f32,
	row_start, row_end, cols: int,
	scale: f32 = 1.0,
	accumulate := false,
) {
	chud_avx2_gemv_q8k_rows(
		u32(format), w_ptr, raw_data(x_q8), raw_data(y),
		u32(row_start), u32(row_end), u32(cols),
		scale, 1 if accumulate else 0,
	)
}

avx2_gemm_q8k_indexed_rows :: proc(
	format: Quant_Format,
	w_ptr: rawptr,
	x_q8_pool: []u8,
	tok_indices: []u16,
	y: []f32,
	total_rows, row_start, row_end, cols, batch_m: int,
) {
	tptr: [^]u16 = raw_data(tok_indices) if len(tok_indices) > 0 else nil
	chud_avx2_gemm_q8k_indexed_rows(
		u32(format), w_ptr, raw_data(x_q8_pool), tptr, raw_data(y),
		u32(total_rows), u32(row_start), u32(row_end), u32(cols), u32(batch_m),
	)
}

avx2_gemm_q8k_gu_swiglu_indexed_rows :: proc(
	format: Quant_Format,
	gate_ptr, up_ptr: rawptr,
	x_q8_pool: []u8,
	tok_indices: []u16,
	g_out, u_tmp: []f32,
	total_rows, row_start, row_end, cols, batch_m: int,
	gate_skip_thresh: f32 = -100.0,
) {
	tptr: [^]u16 = raw_data(tok_indices) if len(tok_indices) > 0 else nil
	chud_avx2_gemm_q8k_gu_swiglu_indexed_rows(
		u32(format), gate_ptr, up_ptr, raw_data(x_q8_pool), tptr, raw_data(g_out), raw_data(u_tmp),
		u32(total_rows), u32(row_start), u32(row_end), u32(cols), u32(batch_m), gate_skip_thresh,
	)
}

avx2_axpy_f32 :: proc(dst, src: []f32, weight: f32) {
	chud_avx2_axpy_f32(raw_data(dst), raw_data(src), weight, u32(len(dst)))
}

avx2_swiglu_f32 :: proc(gate_io, up: []f32) {
	chud_avx2_swiglu_f32(raw_data(gate_io), raw_data(up), u32(len(gate_io)))
}

// Batches >= min_b decode each trellis tile once per 32 tokens (default 5); smaller ones, and min_b = 0,
// use the 1..4-token direct-dot kernels. For A/B timing in --test-exl3.
avx2_exl3_set_wide_min_batch :: proc(min_b: u32) {
	chud_avx2_exl3_set_wide_min_batch(min_b)
}

avx2_exl3_fwht_in :: proc(x: []f32, suh_f16: []u16, xh_out: []f32, cols, batch_m: int) {
	chud_avx2_exl3_fwht_in(raw_data(x), raw_data(suh_f16), raw_data(xh_out), u32(cols), u32(batch_m))
}

avx2_exl3_gemm_cols :: proc(
	trellis_ptr: rawptr,
	xh: []f32,
	svh_f16: []u16,
	y: []f32,
	rows, cols, nblk_start, nblk_end, batch_m: int,
	ka: int,
	cb: Exl3_Codebook,
	scale: f32 = 1.0,
	accumulate := false,
	half_rate := false,
) {
	chud_avx2_exl3_gemm_cols(
		trellis_ptr, raw_data(xh), raw_data(svh_f16), raw_data(y),
		u32(rows), u32(cols), u32(nblk_start), u32(nblk_end), u32(batch_m),
		u32(ka), 1 if half_rate else 0, u32(cb), scale, 1 if accumulate else 0,
	)
}

// Smallest batch routed to exl3_gemm_* (decodes each trellis tile once per 32 tokens; exl3_gemv4 decodes it
// once per 4). 0 = never. Env CHUD_EXL3_GEMM_MIN_B overrides (read in backend_init).
exl3_gemm_min_batch: u32 = 32
EXL3_GEMM_BT :: 32
// exl3_gemm runs one workgroup per 128 rows x 32 tokens (x split_k), each walking its whole K range, so with
// few workgroups it is latency-bound and loses to exl3_gemv4 (2048x2048: 0.16 ms vs 0.07 ms at B=16).
// --test-exl3 timing: it wins from ~32 workgroups up (1.4-1.7x at B=256).
EXL3_GEMM_MIN_WGS :: 32
exl3_gemm_force := false // tests/benchmarks: ignore EXL3_GEMM_MIN_WGS

gpu_exl3_matmul :: proc(
	ctx: ^cvk.Context,
	cmd: vk.CommandBuffer,
	trellis_sl: cvk.Buffer_Slice,
	suh_sl: cvk.Buffer_Slice,
	svh_sl: cvk.Buffer_Slice,
	x_sl: cvk.Buffer_Slice,
	part_sl: cvk.Buffer_Slice,
	y_sl: cvk.Buffer_Slice,
	rows, cols, batch_size: u32,
	ka: int,
	cb: Exl3_Codebook,
	scale: f32 = 1.0,
	add_to_y := false,
	split_k: u32 = 1,
	out_rows: u32 = 0, // optional prefix row count (multiple of 128, split_k==1) keeping full trellis stride `rows`
) -> bool {
	// Single fused Wave32 EXL3 dispatch: input WHT128(X*suh) + trellis GEMV/GEMV4/GEMM + output WHT128*(svh/128)
	disp_rows := out_rows if (out_rows > 0 && out_rows < rows && split_k == 1) else rows
	gemm_wgs := (disp_rows / 128) * ((batch_size + EXL3_GEMM_BT - 1) / EXL3_GEMM_BT) * split_k
	use_gemm := exl3_gemm_min_batch > 0 && batch_size >= exl3_gemm_min_batch && (gemm_wgs >= EXL3_GEMM_MIN_WGS || exl3_gemm_force)
	use_nb4 := !use_gemm && batch_size > 1
	cb_str := "mul1" if cb == .MUL1 else "mcg"
	kernel := "exl3_gemm" if use_gemm else ("exl3_gemv4" if use_nb4 else "exl3_gemv")
	sh_name := fmt.tprintf("%s_k%d_%s", kernel, ka, cb_str)
	p_gemv, g_ok := cvk.get_pipeline(ctx, sh_name, 5, 6 * size_of(u32), true)
	if !g_ok do return false

	Exl3_Push :: struct {
		rows:       u32,
		cols:       u32,
		batch_size: u32,
		add_to_y:   u32,
		scale:      f32,
		split_k:    u32,
	}
	ep := Exl3_Push {
		rows       = rows,
		cols       = cols,
		batch_size = batch_size,
		add_to_y   = 0 if split_k > 1 else (1 if add_to_y else 0),
		scale      = scale,
		split_k    = split_k,
	}
	nb: u32 = EXL3_GEMM_BT if use_gemm else (4 if use_nb4 else 1)
	gy := (batch_size + nb - 1) / nb
	out_sl := part_sl if split_k > 1 else y_sl
	gm_bufs := [5]cvk.Buffer_Slice{trellis_sl, x_sl, suh_sl, svh_sl, out_sl}
	if !cvk.cmd_dispatch(ctx, cmd, p_gemv, gm_bufs[:], &ep, size_of(Exl3_Push), disp_rows / 128, gy, split_k) do return false

	if split_k > 1 {
		cvk.cmd_compute_barrier(cmd)
		p_red, r_ok := cvk.get_pipeline(ctx, "exl3_splitk_reduce", 2, 4 * size_of(u32), true)
		if !r_ok do return false
		Red_Push :: struct { rows, batch_size, split_k, add_to_y: u32 }
		rp := Red_Push{rows = rows, batch_size = batch_size, split_k = split_k, add_to_y = 1 if add_to_y else 0}
		rb := [2]cvk.Buffer_Slice{part_sl, y_sl}
		if !cvk.cmd_dispatch(ctx, cmd, p_red, rb[:], &rp, size_of(Red_Push), (rows + 255) / 256, batch_size, 1) do return false
	}
	return true
}
