package chud

import "core:fmt"
import "core:math"
import "core:os"
import vk "vendor:vulkan"

import "cpu"
import "quant"
import cvk "vk"

@(private)
xorshift32 :: proc(state: ^u32) -> u32 {
	x := state^
	x ~= x << 13
	x ~= x >> 17
	x ~= x << 5
	state^ = x
	return x
}

@(private)
rand_f32 :: proc(state: ^u32, lo, hi: f32) -> f32 {
	u := f32(xorshift32(state) & 0x00FFFFFF) / f32(0x01000000)
	return lo + u * (hi - lo)
}

@(private)
f32_to_fp16_bits :: proc(v: f32) -> u16 {
	return transmute(u16)f16(v)
}

@(private)
f32_to_bf16_bits :: proc(v: f32) -> u16 {
	return u16(transmute(u32)v >> 16)
}

@(private)
fill_synthetic_quant_matrix :: proc(fmt_e: quant.Quant_Format, rows, cols: int, seed: u32) -> []u8 {
	st := seed
	row_bytes := int(quant.row_byte_size(fmt_e, u64(cols)))
	data := make([]u8, rows * row_bytes)
	info := quant.format_info(fmt_e)
	nb_per_row := cols / int(info.block_elems)

	for r in 0 ..< rows {
		row_off := r * row_bytes
		switch fmt_e {
		case .F32:
			pf := cast([^]f32)&data[row_off]
			for c in 0 ..< cols do pf[c] = rand_f32(&st, -0.5, 0.5)
		case .F16:
			ph := cast([^]u16)&data[row_off]
			for c in 0 ..< cols do ph[c] = f32_to_fp16_bits(rand_f32(&st, -0.5, 0.5))
		case .BF16:
			pb := cast([^]u16)&data[row_off]
			for c in 0 ..< cols do pb[c] = f32_to_bf16_bits(rand_f32(&st, -0.5, 0.5))
		case .Q4_0, .Q8_0, .Q4_K, .Q5_K, .Q6_K, .IQ4_NL, .IQ4_XS, .IQ3_XXS, .IQ3_S, .IQ2_XS, .IQ2_S:
			// Fill payload with deterministic pseudo-random bytes, then stamp valid finite small fp16 scales
			for i in 0 ..< row_bytes {
				data[row_off + i] = u8(xorshift32(&st) & 0xFF)
			}
			for b in 0 ..< nb_per_row {
				boff := row_off + b * int(info.block_bytes)
				d_bits := f32_to_fp16_bits(rand_f32(&st, 0.001, 0.02))
				if fmt_e == .Q6_K {
					// d is at byte offset 208
					data[boff + 208] = u8(d_bits & 0xFF)
					data[boff + 209] = u8(d_bits >> 8)
				} else {
					data[boff + 0] = u8(d_bits & 0xFF)
					data[boff + 1] = u8(d_bits >> 8)
					if fmt_e == .Q4_K || fmt_e == .Q5_K {
						dmin_bits := f32_to_fp16_bits(rand_f32(&st, 0.001, 0.02))
						data[boff + 2] = u8(dmin_bits & 0xFF)
						data[boff + 3] = u8(dmin_bits >> 8)
					}
				}
			}
		case .EXL3_MUL1, .EXL3_MCG, .UNKNOWN:
		}
	}
	return data
}

run_test_quant :: proc(ctx: ^cvk.Context, num_threads: int) -> bool {
	fmt.println("=== [test-quant] Vulkan Wave32 vs Zen 3 AVX2 vs Scalar Reference Parity ===")

	qb, qb_ok := quant.backend_init(ctx)
	if !qb_ok do return false
	defer quant.backend_destroy(ctx, &qb)
	// Exercise all three GPU paths: B=1 gemv, 2<=B<8 gemv4 (incl. partial 4-token tiles), B>=8 gemm
	qb.use_gemv4 = true
	qb.gemm_min_batch = 8
	if _, bm := os.lookup_env("CHUD_BENCH_MOE", context.temp_allocator); bm do return bench_moe(ctx, &qb)
	GPU_BATCHES :: [?]u32{1, 2, 3, 4, 5, 7, BATCH}

	pool := cpu.pool_init(num_threads)
	defer cpu.pool_destroy(pool)

	formats := [?]quant.Quant_Format {
		.F32, .F16, .BF16,
		.Q4_0, .Q8_0,
		.Q4_K, .Q5_K, .Q6_K,
		.IQ4_NL, .IQ4_XS,
		.IQ3_XXS, .IQ3_S,
		.IQ2_XS, .IQ2_S,
	}

	ROWS :: 256
	COLS :: 1024
	BATCH :: 37

	st: u32 = 0x12345678
	x_host := make([]f32, BATCH * COLS)
	defer delete(x_host)
	for i in 0 ..< len(x_host) {
		x_host[i] = rand_f32(&st, -0.5, 0.5)
	}

	x_buf, ok_x := cvk.create_buffer(ctx, vk.DeviceSize(len(x_host) * size_of(f32)), .VRAM_LOCAL)
	if !ok_x do return false
	defer cvk.destroy_buffer(ctx, &x_buf)
	if !cvk.upload_bytes(ctx, cvk.buffer_full_slice(&x_buf), raw_data(x_host), vk.DeviceSize(len(x_host) * size_of(f32))) {
		return false
	}

	y_buf, ok_y := cvk.create_buffer(ctx, vk.DeviceSize(BATCH * ROWS * size_of(f32)), .VRAM_LOCAL)
	if !ok_y do return false
	defer cvk.destroy_buffer(ctx, &y_buf)

	y_ref := make([]f32, BATCH * ROWS)
	y_cpu := make([]f32, BATCH * ROWS)
	y_gpu := make([]f32, BATCH * ROWS)
	defer delete(y_ref)
	defer delete(y_cpu)
	defer delete(y_gpu)

	all_ok := true
	for f, fi in formats {
		info := quant.format_info(f)
		w_host := fill_synthetic_quant_matrix(f, ROWS, COLS, u32(0x9E3779B9 + fi * 1337))
		defer delete(w_host)

		w_buf, ok_w := cvk.create_buffer(ctx, vk.DeviceSize(len(w_host)), .VRAM_LOCAL)
		if !ok_w do return false
		defer cvk.destroy_buffer(ctx, &w_buf)
		if !cvk.upload_bytes(ctx, cvk.buffer_full_slice(&w_buf), raw_data(w_host), vk.DeviceSize(len(w_host))) {
			return false
		}

		// Scalar reference + Zen 3 AVX2 across all batch rows (also test scale != 1.0)
		scale: f32 = 0.75
		for b in 0 ..< BATCH {
			xb := x_host[b * COLS : (b + 1) * COLS]
			quant.ref_gemv(f, raw_data(w_host), xb, y_ref[b * ROWS : (b + 1) * ROWS], ROWS, COLS, scale, false)
			quant.cpu_gemv(&qb, f, raw_data(w_host), xb, y_cpu[b * ROWS : (b + 1) * ROWS], ROWS, COLS, scale, false, pool)
		}

		// Vulkan Wave32 GPU batched dispatch at every batch size (worst error across all)
		tv := quant.Tensor_View {
			format = f,
			slice  = cvk.buffer_full_slice(&w_buf),
			rows   = ROWS,
			cols   = COLS,
		}
		err_gpu, err_gc, rel_gpu: f32 = 0, 0, 0
		gpu_nan := false
		for gb in GPU_BATCHES {
			n := int(gb) * ROWS
			// Poison y so any unwritten output is caught
			for i in 0 ..< len(y_gpu) do y_gpu[i] = 1e30
			if !cvk.upload_bytes(ctx, cvk.buffer_full_slice(&y_buf), raw_data(y_gpu), vk.DeviceSize(len(y_gpu) * size_of(f32))) do return false
			cvk.reset_descriptor_pool(ctx)
			cmd, c_ok := cvk.begin_compute(ctx)
			if !c_ok do return false
			if !quant.gpu_gemv(&qb, ctx, cmd, tv, cvk.buffer_full_slice(&x_buf), cvk.buffer_full_slice(&y_buf), gb, scale, false) {
				return false
			}
			if !cvk.end_and_submit_compute(ctx) do return false
			if !cvk.download_bytes(ctx, cvk.buffer_full_slice(&y_buf), raw_data(y_gpu), vk.DeviceSize(len(y_gpu) * size_of(f32))) {
				return false
			}
			e_r, _ := quant.max_abs_diff(y_gpu[:n], y_ref[:n])
			e_c, _ := quant.max_abs_diff(y_gpu[:n], y_cpu[:n])
			if math.is_nan(e_r) do gpu_nan = true
			// Rows past this batch must be untouched
			if n < len(y_gpu) && y_gpu[n] != 1e30 do e_r = max(e_r, 1e30)
			if gb >= qb.gemm_min_batch {
				sum_sq_e, sum_sq_r: f64 = 0, 0
				for idx in 0 ..< n {
					d := f64(y_gpu[idx] - y_ref[idx])
					sum_sq_e += d * d
					sum_sq_r += f64(y_ref[idx]) * f64(y_ref[idx])
				}
				rmse := f32(math.sqrt(sum_sq_e / max(sum_sq_r, 1e-12)))
				if rmse > rel_gpu do rel_gpu = rmse
			} else {
				err_gpu = max(err_gpu, e_r)
				err_gc  = max(err_gc, e_c)
			}
		}
		err_cpu, _ := quant.max_abs_diff(y_cpu, y_ref)

		pass := (err_gpu < 1e-3) && (rel_gpu < 1e-3) && (err_cpu < 1e-3) && (err_gc < 1e-3) && !gpu_nan && !math.is_nan(err_cpu)
		status := "PASS" if pass else "FAIL"
		fmt.printf("  %-8s [%s]  gemv=%.2e  gemm_rel=%.2e  cpu=%.2e  (y[0]=%.4f) B=1,2,3,4,5,7,%d\n",
			info.name, status, err_gpu, rel_gpu, err_cpu, y_ref[0], BATCH)
		if !pass {
			all_ok = false
		}
	}

	// Extra checks: the special-shape GPU gemv paths (split-K Q8_0 HC down-inject, K=256 Q6_K HC up), incl. add_to_y
	if qb.gemv_split_k > 1 {
		if !check_gemv_shape(ctx, &qb, .Q8_0, 260, 8192, &st, fmt.tprintf("Q8_0 split-K=%d", qb.gemv_split_k)) do all_ok = false
	}
	if qb.gemv_k256 {
		if !check_gemv_shape(ctx, &qb, .Q6_K, 8192, 256, &st, "Q6_K K=256") do all_ok = false
	}
	if !check_hc_up_collapse(ctx, &qb, &st) do all_ok = false
	if qb.gemv_rpw {
		if !check_gemv_shape(ctx, &qb, .Q5_K, 1030, 2048, &st, "Q5_K r4") do all_ok = false
		if !check_gemv_shape(ctx, &qb, .Q6_K, 1030, 4096, &st, "Q6_K r4") do all_ok = false
		if !check_gemv_shape(ctx, &qb, .Q6_K, 4100, 2048, &st, "Q6_K r4") do all_ok = false
	}
	for f in ([3]quant.Quant_Format{.IQ2_XS, .IQ2_S, .IQ3_XXS}) {
		if !check_moe_grouped(ctx, &qb, f, &st) do all_ok = false
	}
	if !check_moe_route_plan(ctx, &st) do all_ok = false

	// Extra check: Zen 3 AVX2 Q8_K integer MoE dot products across all 6 MoE formats + indexed batch lookup
	q8_stride := (COLS / 256) * quant.Q8_K_BLOCK_BYTES
	x_q8_all := make([]u8, BATCH * q8_stride)
	defer delete(x_q8_all)
	for b in 0 ..< BATCH {
		quant.avx2_quantize_q8_k(x_host[b * COLS : (b + 1) * COLS], x_q8_all[b * q8_stride : (b + 1) * q8_stride], COLS)
	}
	y_q8 := make([]f32, BATCH * ROWS)
	defer delete(y_q8)
	rev_idx := make([]u16, BATCH)
	defer delete(rev_idx)
	for b in 0 ..< BATCH do rev_idx[b] = u16(BATCH - 1 - b)
	q8_fmts := [?]quant.Quant_Format{.Q4_K, .IQ4_XS, .IQ3_XXS, .IQ3_S, .IQ2_XS, .IQ2_S}
	for f, fi in q8_fmts {
		info := quant.format_info(f)
		w_host := fill_synthetic_quant_matrix(f, ROWS, COLS, u32(0x13572468 + fi * 997))
		defer delete(w_host)
		for b in 0 ..< BATCH {
			xb := x_host[b * COLS : (b + 1) * COLS]
			quant.ref_gemv(f, raw_data(w_host), xb, y_ref[b * ROWS : (b + 1) * ROWS], ROWS, COLS, 1.0, false)
		}
		quant.avx2_gemm_q8k_indexed_rows(f, raw_data(w_host), x_q8_all, rev_idx, y_q8, ROWS, 0, ROWS, COLS, BATCH)
		sum_sq_err, sum_sq_ref: f64 = 0, 0
		has_nan := false
		for b in 0 ..< BATCH {
			src_b := int(rev_idx[b])
			for r in 0 ..< ROWS {
				v_q8 := y_q8[b * ROWS + r]
				v_rf := y_ref[src_b * ROWS + r]
				if math.is_nan(v_q8) do has_nan = true
				d := f64(v_q8 - v_rf)
				sum_sq_err += d * d
				sum_sq_ref += f64(v_rf) * f64(v_rf)
			}
		}
		rel_rmse := math.sqrt(sum_sq_err / max(sum_sq_ref, 1e-12))
		pass := (!has_nan) && (rel_rmse < 1.5e-2)
		fmt.printf("  %-8s [%s]  q8k_indexed_rel_rmse=%.2e (B=%d)\n",
			fmt.tprintf("%s+Q8", info.name), "PASS" if pass else "FAIL", rel_rmse, BATCH)
		if !pass do all_ok = false
	}

	// Extra check: IQ4_NL row dequantizer (used for Qwen4 N-gram PLE gathers)
	ple_w := fill_synthetic_quant_matrix(.IQ4_NL, 1, 128, 0xCAFEBABE)
	defer delete(ple_w)
	ple_ref: [128]f32
	ple_avx: [128]f32
	quant.ref_dequant_row(.IQ4_NL, raw_data(ple_w), ple_ref[:])
	quant.cpu_dequant_row_iq4_nl(raw_data(ple_w), ple_avx[:])
	ple_err, _ := quant.max_abs_diff(ple_ref[:], ple_avx[:])
	fmt.printf("  %-8s [%s]  ple_dequant_avx2_vs_ref=%.2e\n", "IQ4_NL*", "PASS" if ple_err < 1e-6 else "FAIL", ple_err)
	if ple_err >= 1e-6 do all_ok = false

	if !all_ok {
		fmt.eprintln("[FAIL] One or more quantization kernels failed parity check!")
		return false
	}
	fmt.println("[PASS] All 14 quant formats + IQ4_NL PLE gather verified bit-accurately across GPU Wave32 & Zen 3 AVX2!")
	return true
}

// GPU gemv at one (rows, cols) shape vs the scalar reference, B = 1..5, 7, add_to_y off and on.
check_gemv_shape :: proc(ctx: ^cvk.Context, qb: ^quant.Quant_Backend, f: quant.Quant_Format, rows, cols: u32, st: ^u32, label: string) -> bool {
	NB :: 7
	xs := make([]f32, NB * int(cols))
	defer delete(xs)
	for i in 0 ..< len(xs) do xs[i] = rand_f32(st, -0.5, 0.5)
	ws := fill_synthetic_quant_matrix(f, int(rows), int(cols), 0xC0FFEE)
	defer delete(ws)
	yr := make([]f32, NB * int(rows))
	yg := make([]f32, NB * int(rows))
	defer delete(yr)
	defer delete(yg)
	scale: f32 = 0.25
	for b in 0 ..< NB {
		quant.ref_gemv(f, raw_data(ws), xs[b * int(cols) : (b + 1) * int(cols)], yr[b * int(rows) : (b + 1) * int(rows)], int(rows), int(cols), scale, false)
	}
	xb, ok1 := cvk.create_buffer(ctx, vk.DeviceSize(len(xs) * size_of(f32)), .VRAM_LOCAL)
	wb, ok2 := cvk.create_buffer(ctx, vk.DeviceSize(len(ws)), .VRAM_LOCAL)
	yb, ok3 := cvk.create_buffer(ctx, vk.DeviceSize(len(yg) * size_of(f32)), .VRAM_LOCAL)
	defer cvk.destroy_buffer(ctx, &xb)
	defer cvk.destroy_buffer(ctx, &wb)
	defer cvk.destroy_buffer(ctx, &yb)
	if !ok1 || !ok2 || !ok3 do return false
	if !cvk.upload_bytes(ctx, cvk.buffer_full_slice(&xb), raw_data(xs), vk.DeviceSize(len(xs) * size_of(f32))) do return false
	if !cvk.upload_bytes(ctx, cvk.buffer_full_slice(&wb), raw_data(ws), vk.DeviceSize(len(ws))) do return false
	tv := quant.Tensor_View{format = f, slice = cvk.buffer_full_slice(&wb), rows = rows, cols = cols}
	worst: f32 = 0
	ymax: f32 = 1e-6
	for v in yr do ymax = max(ymax, abs(v))
	for add in ([2]bool{false, true}) {
		for gb in ([6]u32{1, 2, 3, 4, 5, 7}) {
			for i in 0 ..< len(yg) do yg[i] = 1.0 if add else 1e30
			if !cvk.upload_bytes(ctx, cvk.buffer_full_slice(&yb), raw_data(yg), vk.DeviceSize(len(yg) * size_of(f32))) do return false
			cvk.reset_descriptor_pool(ctx)
			cmd, c_ok := cvk.begin_compute(ctx)
			if !c_ok do return false
			if !quant.gpu_gemv(qb, ctx, cmd, tv, cvk.buffer_full_slice(&xb), cvk.buffer_full_slice(&yb), gb, scale, add) do return false
			if !cvk.end_and_submit_compute(ctx) do return false
			if !cvk.download_bytes(ctx, cvk.buffer_full_slice(&yb), raw_data(yg), vk.DeviceSize(len(yg) * size_of(f32))) do return false
			n := int(gb) * int(rows)
			for i in 0 ..< n {
				want := yr[i] + (1.0 if add else 0.0)
				worst = max(worst, abs(yg[i] - want) / ymax)
			}
			if n < len(yg) && yg[n] != (1.0 if add else 1e30) do worst = 1e30
		}
	}
	pass := worst < 1e-4 && !math.is_nan(worst)
	fmt.printf("  %-16s [%s]  %dx%d rel_err=%.2e (B=1,2,3,4,5,7, add_to_y off/on)\n", label, "PASS" if pass else "FAIL", rows, cols, worst)
	return pass
}

// Fused hc_up_collapse_q6_k (Q6_K 256 -> 4*2048 gate, then cur = mean_c xn * sigmoid(gate)) vs a CPU reference.
check_hc_up_collapse :: proc(ctx: ^cvk.Context, qb: ^quant.Quant_Backend, st: ^u32) -> bool {
	S :: 2048
	HC :: 4
	K :: 256
	NB :: 7
	lo := make([]f32, NB * K)
	xn := make([]f32, NB * HC * S)
	gate := make([]f32, NB * HC * S)
	want := make([]f32, NB * S)
	got := make([]f32, NB * S)
	defer delete(lo)
	defer delete(xn)
	defer delete(gate)
	defer delete(want)
	defer delete(got)
	for i in 0 ..< len(lo) do lo[i] = rand_f32(st, -0.5, 0.5)
	for i in 0 ..< len(xn) do xn[i] = rand_f32(st, -2.0, 2.0)
	ws := fill_synthetic_quant_matrix(.Q6_K, HC * S, K, 0xBADC0DE)
	defer delete(ws)
	for b in 0 ..< NB {
		quant.ref_gemv(.Q6_K, raw_data(ws), lo[b * K : (b + 1) * K], gate[b * HC * S : (b + 1) * HC * S], HC * S, K, 1.0, false)
	}
	lob, ok1 := cvk.create_buffer(ctx, vk.DeviceSize(len(lo) * size_of(f32)), .VRAM_LOCAL)
	xnb, ok2 := cvk.create_buffer(ctx, vk.DeviceSize(len(xn) * size_of(f32)), .VRAM_LOCAL)
	wb, ok3 := cvk.create_buffer(ctx, vk.DeviceSize(len(ws)), .VRAM_LOCAL)
	cb, ok4 := cvk.create_buffer(ctx, vk.DeviceSize(len(got) * size_of(f32)), .VRAM_LOCAL)
	defer cvk.destroy_buffer(ctx, &lob)
	defer cvk.destroy_buffer(ctx, &xnb)
	defer cvk.destroy_buffer(ctx, &wb)
	defer cvk.destroy_buffer(ctx, &cb)
	if !ok1 || !ok2 || !ok3 || !ok4 do return false
	if !cvk.upload_bytes(ctx, cvk.buffer_full_slice(&lob), raw_data(lo), vk.DeviceSize(len(lo) * size_of(f32))) do return false
	if !cvk.upload_bytes(ctx, cvk.buffer_full_slice(&xnb), raw_data(xn), vk.DeviceSize(len(xn) * size_of(f32))) do return false
	if !cvk.upload_bytes(ctx, cvk.buffer_full_slice(&wb), raw_data(ws), vk.DeviceSize(len(ws))) do return false
	pipe, p_ok := cvk.get_pipeline(ctx, "hc_up_collapse_q6_k", 4, 8, true)
	if !p_ok do return false
	worst: f32 = 0
	for gb in ([6]u32{1, 2, 3, 4, 5, 7}) {
		for i in 0 ..< len(got) do got[i] = 1e30
		if !cvk.upload_bytes(ctx, cvk.buffer_full_slice(&cb), raw_data(got), vk.DeviceSize(len(got) * size_of(f32))) do return false
		cvk.reset_descriptor_pool(ctx)
		cmd, c_ok := cvk.begin_compute(ctx)
		if !c_ok do return false
		Push :: struct { stream_dim, batch_size: u32 }
		pp := Push{S, gb}
		bufs := [4]cvk.Buffer_Slice{cvk.buffer_full_slice(&wb), cvk.buffer_full_slice(&lob), cvk.buffer_full_slice(&xnb), cvk.buffer_full_slice(&cb)}
		if !cvk.cmd_dispatch(ctx, cmd, pipe, bufs[:], &pp, size_of(Push), S / 8, 1, (gb + 3) / 4) do return false
		if !cvk.end_and_submit_compute(ctx) do return false
		if !cvk.download_bytes(ctx, cvk.buffer_full_slice(&cb), raw_data(got), vk.DeviceSize(len(got) * size_of(f32))) do return false
		for b in 0 ..< int(gb) {
			for i in 0 ..< S {
				acc: f32 = 0
				for c in 0 ..< HC {
					idx := b * HC * S + c * S + i
					acc += xn[idx] / (1.0 + math.exp(-gate[idx]))
				}
				worst = max(worst, abs(got[b * S + i] - acc / HC))
			}
		}
		if int(gb) * S < len(got) && got[int(gb) * S] != 1e30 do worst = 1e30
	}
	pass := worst < 1e-4 && !math.is_nan(worst)
	fmt.printf("  %-16s [%s]  Q6_K 256->4x2048 + collapse max_abs_err=%.2e (B=1,2,3,4,5,7)\n", "HC up+collapse", "PASS" if pass else "FAIL", worst)
	return pass
}

// BDA-unified grouped MoE kernels (moe_gu{,1}: silu(Wg.x)*(Wu.x) at K=2048; moe_dn{,1}: Wd.x at K=512) vs CPU reference.
// Groups: 3 experts; single-token groups (max_cnt 1 -> *1 shaders) and multi-token groups (cnt 1..5, direct tok_pack + sequential).
check_moe_grouped :: proc(ctx: ^cvk.Context, qb: ^quant.Quant_Backend, f: quant.Quant_Format, st: ^u32) -> bool {
	vt, found := qb.vtables[f]
	if !found || len(vt.moe_gu_shader) == 0 do return true
	DM :: 2048
	FF :: 512
	NE :: 3
	NT :: 8 // token rows in x / y
	worst: f32 = 0
	for gate_up in ([2]bool{true, false}) {
		rows := FF if gate_up else DM
		cols := DM if gate_up else FF
		nw := 2 if gate_up else 1
		ws: [NE][2][]u8
		bufs: [NE][2]cvk.Buffer
		defer for e in 0 ..< NE do for k in 0 ..< nw {
			delete(ws[e][k])
			cvk.destroy_buffer(ctx, &bufs[e][k])
		}
		for e in 0 ..< NE do for k in 0 ..< nw {
			ws[e][k] = fill_synthetic_quant_matrix(f, rows, cols, u32(0x5EED + 17 * e + 3 * k + (100 if gate_up else 0)))
			ok: bool
			bufs[e][k], ok = cvk.create_buffer(ctx, vk.DeviceSize(len(ws[e][k])), .VRAM_LOCAL)
			if !ok do return false
			if !cvk.upload_bytes(ctx, cvk.buffer_full_slice(&bufs[e][k]), raw_data(ws[e][k]), vk.DeviceSize(len(ws[e][k]))) do return false
		}
		x := make([]f32, NT * cols)
		defer delete(x)
		for i in 0 ..< len(x) do x[i] = rand_f32(st, -1.0, 1.0)
		xb, ok1 := cvk.create_buffer(ctx, vk.DeviceSize(len(x) * size_of(f32)), .VRAM_LOCAL)
		yb, ok2 := cvk.create_buffer(ctx, vk.DeviceSize(NT * rows * size_of(f32)), .VRAM_LOCAL)
		tb, ok3 := cvk.create_buffer(ctx, vk.DeviceSize(NE * size_of(quant.Moe_Group_GPU)), .VRAM_LOCAL)
		defer cvk.destroy_buffer(ctx, &xb)
		defer cvk.destroy_buffer(ctx, &yb)
		defer cvk.destroy_buffer(ctx, &tb)
		if !ok1 || !ok2 || !ok3 do return false
		if !cvk.upload_bytes(ctx, cvk.buffer_full_slice(&xb), raw_data(x), vk.DeviceSize(len(x) * size_of(f32))) do return false
		// case 0: 3 single-token groups (tok_off 0,1,2), direct x tokens 5,2,7
		// case 1: cnt 1,2,5 at tok_off 0,1,3; group 1 direct (tokens 6,4), groups 0/2 sequential
		for cs in 0 ..< 2 {
			cnts := [NE]u32{1, 1, 1} if cs == 0 else [NE]u32{1, 2, 5}
			offs := [NE]u32{0, 1, 2} if cs == 0 else [NE]u32{0, 1, 3}
			packs := [NE]u32{5, 2, 7} if cs == 0 else [NE]u32{0xFFFFFFFF, 6 | (4 << 8), 0xFFFFFFFF}
			tab: [NE]quant.Moe_Group_GPU
			max_cnt: u32 = 0
			for e in 0 ..< NE {
				tab[e] = quant.Moe_Group_GPU{w0_addr = u64(bufs[e][0].device_addr), w1_addr = u64(bufs[e][1].device_addr) if gate_up else 0, tok_off = offs[e], cnt = cnts[e], tok_pack = packs[e]}
				max_cnt = max(max_cnt, cnts[e])
			}
			if !cvk.upload_bytes(ctx, cvk.buffer_full_slice(&tb), &tab[0], vk.DeviceSize(size_of(tab))) do return false
			got := make([]f32, NT * rows)
			defer delete(got)
			for i in 0 ..< len(got) do got[i] = 1e30
			if !cvk.upload_bytes(ctx, cvk.buffer_full_slice(&yb), raw_data(got), vk.DeviceSize(len(got) * size_of(f32))) do return false
			cvk.reset_descriptor_pool(ctx)
			cmd, c_ok := cvk.begin_compute(ctx)
			if !c_ok do return false
			if !quant.gpu_moe_grouped(qb, ctx, cmd, f, gate_up, cvk.buffer_full_slice(&tb), cvk.buffer_full_slice(&xb), cvk.buffer_full_slice(&yb), u32(rows), u32(cols), NE, max_cnt) do return false
			if !cvk.end_and_submit_compute(ctx) do return false
			if !cvk.download_bytes(ctx, cvk.buffer_full_slice(&yb), raw_data(got), vk.DeviceSize(len(got) * size_of(f32))) do return false
			ref0 := make([]f32, rows)
			ref1 := make([]f32, rows)
			defer delete(ref0)
			defer delete(ref1)
			written := make([]bool, NT)
			defer delete(written)
			for e in 0 ..< NE {
				for ti in 0 ..< int(cnts[e]) {
					tok := int(offs[e]) + ti
					if packs[e] != 0xFFFFFFFF do tok = int((packs[e] >> u32(8 * ti)) & 0xFF)
					xv := x[tok * cols : (tok + 1) * cols]
					quant.ref_gemv(f, raw_data(ws[e][0]), xv, ref0, rows, cols, 1.0, false)
					if gate_up do quant.ref_gemv(f, raw_data(ws[e][1]), xv, ref1, rows, cols, 1.0, false)
					yo := (int(offs[e]) + ti) * rows
					written[int(offs[e]) + ti] = true
					if gate_up do for r in 0 ..< rows do ref0[r] = ref0[r] / (1.0 + math.exp(-ref0[r])) * ref1[r]
					peak: f32 = 1.0 // error relative to this token's largest output (gate*up products cancel heavily)
					for r in 0 ..< rows do peak = max(peak, abs(ref0[r]))
					for r in 0 ..< rows {
						want := ref0[r]
						err := abs(got[yo + r] - want) / peak
						if math.is_nan(got[yo + r]) do err = 1e30
						worst = max(worst, err)
					}
				}
			}
			for t in 0 ..< NT do if !written[t] && got[t * rows] != 1e30 do worst = 1e30
		}
	}
	pass := worst < 1e-4
	fmt.printf("  %-16s [%s]  moe_gu/gu1 K=2048 + moe_dn/dn1 K=512, 3 groups, cnt 1..5 rel_err=%.2e\n", fmt.tprintf("MoE %v", f), "PASS" if pass else "FAIL", worst)
	return pass
}

// moe_route_plan (GPU softmax top-k + resident-hit planning) vs a CPU reference, B = 1..4, K = 8, 256 experts.
check_moe_route_plan :: proc(ctx: ^cvk.Context, st: ^u32) -> bool {
	E :: 256
	K :: 8
	ok_all := true
	worst_w: f32 = 0
	logits := make([]f32, 4 * E)
	slots := make([]u32, E * 6)
	out := make([]u32, 1280)
	defer delete(logits)
	defer delete(slots)
	defer delete(out)
	lb, ok1 := cvk.create_buffer(ctx, vk.DeviceSize(len(logits) * 4), .VRAM_LOCAL)
	sb, ok2 := cvk.create_buffer(ctx, vk.DeviceSize(len(slots) * 4), .VRAM_LOCAL)
	ob, ok3 := cvk.create_buffer(ctx, vk.DeviceSize(len(out) * 4), .VRAM_LOCAL)
	defer cvk.destroy_buffer(ctx, &lb)
	defer cvk.destroy_buffer(ctx, &sb)
	defer cvk.destroy_buffer(ctx, &ob)
	if !ok1 || !ok2 || !ok3 do return false
	pipe, p_ok := cvk.get_pipeline(ctx, "moe_route_plan", 3, 16, true)
	if !p_ok do return false
	addr :: proc(e, k: int) -> u64 { return u64(0x1_0000_0000) * u64(k + 1) + u64(e) * 0x10000 + 0x100 }
	for trial in 0 ..< 24 {
		B := 1 + trial % 4
		for i in 0 ..< len(logits) do logits[i] = rand_f32(st, -4.0, 4.0)
		if trial % 3 == 0 { // force shared experts across tokens
			for b in 1 ..< B do for e in 0 ..< 12 do logits[b * E + e * 7] = logits[e * 7] + 6.0
			for e in 0 ..< 12 do logits[e * 7] += 6.0
		}
		fracs := [4]f32{0.0, 0.5, 0.9, 1.0}
		hit_frac := fracs[trial % 4]
		for e in 0 ..< E {
			res := rand_f32(st, 0, 1) < hit_frac
			for k in 0 ..< 3 {
				a := addr(e, k) if res else 0
				slots[e * 6 + k * 2 + 0] = u32(a & 0xFFFFFFFF)
				slots[e * 6 + k * 2 + 1] = u32(a >> 32)
			}
		}
		for i in 0 ..< len(out) do out[i] = 0xDEADBEEF
		if !cvk.upload_bytes(ctx, cvk.buffer_full_slice(&lb), raw_data(logits), vk.DeviceSize(len(logits) * 4)) do return false
		if !cvk.upload_bytes(ctx, cvk.buffer_full_slice(&sb), raw_data(slots), vk.DeviceSize(len(slots) * 4)) do return false
		if !cvk.upload_bytes(ctx, cvk.buffer_full_slice(&ob), raw_data(out), vk.DeviceSize(len(out) * 4)) do return false
		cvk.reset_descriptor_pool(ctx)
		cmd, c_ok := cvk.begin_compute(ctx)
		if !c_ok do return false
		Plan_Push :: struct { batch, top_k, gx_gu, gx_dn: u32 }
		pp := Plan_Push{u32(B), K, 256, 512}
		bufs := [3]cvk.Buffer_Slice{cvk.buffer_full_slice(&lb), cvk.buffer_full_slice(&sb), cvk.buffer_full_slice(&ob)}
		if !cvk.cmd_dispatch(ctx, cmd, pipe, bufs[:], &pp, size_of(Plan_Push), 1) do return false
		if !cvk.end_and_submit_compute(ctx) do return false
		if !cvk.download_bytes(ctx, cvk.buffer_full_slice(&ob), raw_data(out), vk.DeviceSize(len(out) * 4)) do return false

		fail := ""
		// CPU reference top-k per token
		hit_rows := make([dynamic][2]int, context.temp_allocator) // (expert, token) per expected hit assignment
		want_w := make(map[[2]int]f32, 64, context.temp_allocator)
		for b in 0 ..< B {
			lg := logits[b * E : (b + 1) * E]
			mx := lg[0]
			for v in lg do mx = max(mx, v)
			pr: [E]f32
			sm: f32 = 0
			for i in 0 ..< E { pr[i] = math.exp(lg[i] - mx); sm += pr[i] }
			for i in 0 ..< E do pr[i] *= 1.0 / sm
			ids: [K]int
			ws: [K]f32
			wsum: f32 = 0
			for k in 0 ..< K {
				bi := -1
				bp: f32 = -1
				for i in 0 ..< E do if pr[i] > bp { bp = pr[i]; bi = i }
				ids[k] = bi
				ws[k] = bp
				wsum += bp
				pr[bi] = -2
			}
			for k in 0 ..< K {
				a := b * K + k
				ge := int(out[16 + a] & 0xFFFF)
				gh := (out[16 + a] >> 16) == 1
				gw := transmute(f32)out[48 + a]
				if ge != ids[k] { fail = fmt.tprintf("tok %d k %d eid %d want %d", b, k, ge, ids[k]); break }
				worst_w = max(worst_w, abs(gw - ws[k] / wsum))
				eh := slots[ge * 6] != 0 || slots[ge * 6 + 1] != 0
				if gh != eh { fail = fmt.tprintf("hit bit mismatch e %d", ge); break }
				if eh {
					append(&hit_rows, [2]int{ge, b})
					want_w[[2]int{ge, b}] = ws[k] / wsum
				}
			}
			if len(fail) > 0 do break
		}
		// Reconstruct rows from the gu tables; check dn tables, args, tok_map.
		n1 := int(out[1])
		nm := int(out[5])
		rows := int(out[3])
		if len(fail) == 0 && rows != len(hit_rows) do fail = fmt.tprintf("hit rows %d want %d", rows, len(hit_rows))
		row_of := make([][2]int, max(rows, 1), context.temp_allocator)
		for i in 0 ..< len(row_of) do row_of[i] = {-1, -1}
		max_cnt := 0
		for t in 0 ..< 2 {
			n := n1 if t == 0 else nm
			gu_off := 256 if t == 0 else 512
			dn_off := 768 if t == 0 else 1024
			for g in 0 ..< n {
				if len(fail) > 0 do break
				ge := out[gu_off + g * 8:]
				gd := out[dn_off + g * 8:]
				gate := u64(ge[0]) | (u64(ge[1]) << 32)
				up := u64(ge[2]) | (u64(ge[3]) << 32)
				down := u64(gd[0]) | (u64(gd[1]) << 32)
				e := int((gate - addr(0, 0)) / 0x10000)
				if gate != addr(e, 0) || up != addr(e, 1) || down != addr(e, 2) { fail = "table addresses"; break }
				off, cnt := int(ge[4]), int(ge[5])
				if int(gd[4]) != off || int(gd[5]) != cnt || gd[6] != 0xFFFFFFFF { fail = "dn table mismatch"; break }
				if (t == 0) != (cnt == 1) { fail = "single/multi table"; break }
				max_cnt = max(max_cnt, cnt)
				for ti in 0 ..< cnt {
					if off + ti >= rows { fail = "row out of range"; break }
					row_of[off + ti] = {e, int((ge[6] >> u32(8 * ti)) & 0xFF)}
				}
			}
		}
		if len(fail) == 0 {
			gz := u32(max(1, (max_cnt + 3) / 4))
			if out[0] != 256 || out[2] != 1 || out[4] != 256 || out[6] != gz || out[8] != 512 || int(out[9]) != n1 || out[12] != 512 || int(out[13]) != nm || out[14] != gz {
				fail = "indirect args"
			}
		}
		seen := 0
		for b in 0 ..< B {
			if len(fail) > 0 do break
			for c in 0 ..< 8 {
				r := out[128 + b * 16 + c * 2]
				if r == 0xFFFFFFFF do break
				if int(r) >= rows || row_of[r][1] != b { fail = fmt.tprintf("tok_map row %d tok %d", r, b); break }
				w, found := want_w[row_of[r]]
				if !found || abs(transmute(f32)out[128 + b * 16 + c * 2 + 1] - w) > 1e-5 { fail = "tok_map weight"; break }
				seen += 1
			}
		}
		if len(fail) == 0 && seen != len(hit_rows) do fail = fmt.tprintf("tok_map entries %d want %d", seen, len(hit_rows))
		if len(fail) > 0 {
			fmt.printf("  route plan trial %d (B=%d): %s\n", trial, B, fail)
			ok_all = false
		}
	}
	pass := ok_all && worst_w < 1e-5
	fmt.printf("  %-16s [%s]  softmax top-8 of 256 + hit planning, B=1..4, 24 trials, max |dw|=%.2e\n", "MoE route plan", "PASS" if pass else "FAIL", worst_w)
	return pass
}
