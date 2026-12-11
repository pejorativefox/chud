package chud_model

import "core:fmt"
import "core:math"
import "core:mem"
import "core:os"
import "core:strings"
import "core:time"
import vk "vendor:vulkan"

import "../gguf"
import "../quant"
import "../safetensors"
import cvk "../vk"

@(private)
bf16_to_f32 :: proc(h: u16) -> f32 {
	bits := u32(h) << 16
	return transmute(f32)bits
}

@(private)
f32_to_f16 :: proc(v: f32) -> u16 {
	bits := transmute(u32)v
	sign := u16((bits >> 16) & 0x8000)
	exp  := int((bits >> 23) & 0xFF) - 127 + 15
	mant := (bits >> 13) & 0x3FF
	if exp <= 0 do return sign
	if exp >= 31 do return sign | 0x7C00
	return sign | u16(exp << 10) | u16(mant)
}

@(private)
sf_upload_f32_norm :: proc(
	ctx: ^cvk.Context,
	pool: ^cvk.Slab_Allocator,
	sf: ^safetensors.Safetensors_Model,
	name: string,
	add_one := true,
) -> (sl: cvk.Buffer_Slice, ok: bool) {
	ti, found := safetensors.get_tensor(sf, name)
	if !found {
		fmt.eprintf("[qwen4_exl3 ERROR] Missing tensor '%s'\n", name)
		return sl, false
	}
	n := int(ti.byte_size / (4 if ti.dtype == .F32 else 2))
	tmp := make([]f32, n, context.temp_allocator)
	if ti.dtype == .F32 {
		src := (cast([^]f32)ti.data_ptr)[:n]
		for i in 0 ..< n do tmp[i] = src[i] + (1.0 if add_one else 0.0)
	} else {
		src := (cast([^]u16)ti.data_ptr)[:n]
		for i in 0 ..< n do tmp[i] = bf16_to_f32(src[i]) + (1.0 if add_one else 0.0)
	}
	sz := vk.DeviceSize(n * size_of(f32))
	s, s_ok := cvk.slab_alloc(ctx, pool, sz)
	if !s_ok do return sl, false
	if !cvk.upload_bytes(ctx, s, raw_data(tmp), sz) do return sl, false
	return s, true
}

@(private)
sf_upload_neg_exp_a :: proc(
	ctx: ^cvk.Context,
	pool: ^cvk.Slab_Allocator,
	sf: ^safetensors.Safetensors_Model,
	name: string,
) -> (sl: cvk.Buffer_Slice, ok: bool) {
	ti, found := safetensors.get_tensor(sf, name)
	if !found {
		fmt.eprintf("[qwen4_exl3 ERROR] Missing tensor '%s'\n", name)
		return sl, false
	}
	n := int(ti.byte_size / (4 if ti.dtype == .F32 else 2))
	tmp := make([]f32, n, context.temp_allocator)
	if ti.dtype == .F32 {
		src := (cast([^]f32)ti.data_ptr)[:n]
		for i in 0 ..< n do tmp[i] = -math.exp(src[i])
	} else {
		src := (cast([^]u16)ti.data_ptr)[:n]
		for i in 0 ..< n do tmp[i] = -math.exp(bf16_to_f32(src[i]))
	}
	sz := vk.DeviceSize(n * size_of(f32))
	s, s_ok := cvk.slab_alloc(ctx, pool, sz)
	if !s_ok do return sl, false
	if !cvk.upload_bytes(ctx, s, raw_data(tmp), sz) do return sl, false
	return s, true
}

@(private)
sf_upload_f16_conv :: proc(
	ctx: ^cvk.Context,
	pool: ^cvk.Slab_Allocator,
	sf: ^safetensors.Safetensors_Model,
	name: string,
) -> (sl: cvk.Buffer_Slice, ok: bool) {
	ti, found := safetensors.get_tensor(sf, name)
	if !found {
		fmt.eprintf("[qwen4_exl3 ERROR] Missing tensor '%s'\n", name)
		return sl, false
	}
	n := int(ti.byte_size / 2)
	src := (cast([^]u16)ti.data_ptr)[:n]
	tmp := make([]u16, n, context.temp_allocator)
	for i in 0 ..< n {
		tmp[i] = f32_to_f16(bf16_to_f32(src[i]))
	}
	sz := vk.DeviceSize(n * size_of(u16))
	s, s_ok := cvk.slab_alloc(ctx, pool, sz)
	if !s_ok do return sl, false
	if !cvk.upload_bytes(ctx, s, raw_data(tmp), sz) do return sl, false
	return s, true
}

@(private)
sf_upload_bf16_tv :: proc(
	ctx: ^cvk.Context,
	pool: ^cvk.Slab_Allocator,
	sf: ^safetensors.Safetensors_Model,
	name: string,
) -> (tv: quant.Tensor_View, ok: bool) {
	ti, found := safetensors.get_tensor(sf, name)
	if !found {
		fmt.eprintf("[qwen4_exl3 ERROR] Missing tensor '%s'\n", name)
		return tv, false
	}
	sl, s_ok := cvk.slab_alloc(ctx, pool, vk.DeviceSize(ti.byte_size))
	if !s_ok do return tv, false
	if !cvk.upload_bytes(ctx, sl, ti.data_ptr, vk.DeviceSize(ti.byte_size)) do return tv, false
	fmt_q := quant.Quant_Format.F32 if ti.dtype == .F32 else quant.Quant_Format.BF16
	return quant.Tensor_View {
		format = fmt_q,
		slice  = sl,
		rows   = u32(ti.shape[0]),
		cols   = u32(ti.shape[1]),
	}, true
}

@(private)
sf_upload_ba_concat :: proc(
	ctx: ^cvk.Context,
	pool: ^cvk.Slab_Allocator,
	sf: ^safetensors.Safetensors_Model,
	b_name, a_name: string,
) -> (tv: quant.Tensor_View, ok: bool) {
	tb, fb := safetensors.get_tensor(sf, b_name)
	ta, fa := safetensors.get_tensor(sf, a_name)
	if !fb || !fa {
		fmt.eprintf("[qwen4_exl3 ERROR] Missing ba tensors '%s' / '%s'\n", b_name, a_name)
		return tv, false
	}
	tot := tb.byte_size + ta.byte_size
	tmp := make([]u8, int(tot), context.temp_allocator)
	mem.copy(&tmp[0], tb.data_ptr, int(tb.byte_size))
	mem.copy(&tmp[tb.byte_size], ta.data_ptr, int(ta.byte_size))
	sl, s_ok := cvk.slab_alloc(ctx, pool, vk.DeviceSize(tot))
	if !s_ok do return tv, false
	if !cvk.upload_bytes(ctx, sl, raw_data(tmp), vk.DeviceSize(tot)) do return tv, false
	return quant.Tensor_View {
		format = .BF16,
		slice  = sl,
		rows   = u32(tb.shape[0] + ta.shape[0]),
		cols   = u32(tb.shape[1]),
	}, true
}

@(private)
sf_upload_eh_concat :: proc(
	ctx: ^cvk.Context,
	pool: ^cvk.Slab_Allocator,
	sf: ^safetensors.Safetensors_Model,
	e_name, h_name: string,
) -> (tv: quant.Tensor_View, ok: bool) {
	te, fe := safetensors.get_tensor(sf, e_name)
	th, fh := safetensors.get_tensor(sf, h_name)
	if !fe || !fh {
		fmt.eprintf("[qwen4_exl3 ERROR] Missing MTP eh tensors '%s' / '%s'\n", e_name, h_name)
		return tv, false
	}
	rows := int(te.shape[0])
	cols_e := int(te.shape[1])
	cols_h := int(th.shape[1])
	row_b_e := cols_e * 2
	row_b_h := cols_h * 2
	tot := rows * (row_b_e + row_b_h)
	tmp := make([]u8, tot, context.temp_allocator)
	for r in 0 ..< rows {
		dst_off := r * (row_b_e + row_b_h)
		mem.copy(&tmp[dst_off], rawptr(uintptr(te.data_ptr) + uintptr(r * row_b_e)), row_b_e)
		mem.copy(&tmp[dst_off + row_b_e], rawptr(uintptr(th.data_ptr) + uintptr(r * row_b_h)), row_b_h)
	}
	sl, s_ok := cvk.slab_alloc(ctx, pool, vk.DeviceSize(tot))
	if !s_ok do return tv, false
	if !cvk.upload_bytes(ctx, sl, raw_data(tmp), vk.DeviceSize(tot)) do return tv, false
	return quant.Tensor_View {
		format = .BF16,
		slice  = sl,
		rows   = u32(rows),
		cols   = u32(cols_e + cols_h),
	}, true
}

@(private)
sf_upload_exl3_tv :: proc(
	ctx: ^cvk.Context,
	pool: ^cvk.Slab_Allocator,
	sf: ^safetensors.Safetensors_Model,
	prefix: string,
) -> (tv: quant.Tensor_View, ok: bool) {
	tt, ft := safetensors.get_tensor(sf, fmt.tprintf("%s.trellis", prefix))
	su, fu := safetensors.get_tensor(sf, fmt.tprintf("%s.suh", prefix))
	sv, fv := safetensors.get_tensor(sf, fmt.tprintf("%s.svh", prefix))
	if !ft || !fu || !fv {
		fmt.eprintf("[qwen4_exl3 ERROR] Missing EXL3 linear '%s'\n", prefix)
		return tv, false
	}
	_, is_mul1 := safetensors.get_tensor(sf, fmt.tprintf("%s.mul1", prefix))
	fmt_q := quant.Quant_Format.EXL3_MUL1 if is_mul1 else quant.Quant_Format.EXL3_MCG
	ka := u8(tt.shape[2] / 16)
	cols := u32(tt.shape[0] * 16)
	rows := u32(tt.shape[1] * 16)

	tsl, ok1 := cvk.slab_alloc(ctx, pool, vk.DeviceSize(tt.byte_size)); if !ok1 do return tv, false
	usl, ok2 := cvk.slab_alloc(ctx, pool, vk.DeviceSize(su.byte_size)); if !ok2 do return tv, false
	vsl, ok3 := cvk.slab_alloc(ctx, pool, vk.DeviceSize(sv.byte_size)); if !ok3 do return tv, false
	if !cvk.upload_bytes(ctx, tsl, tt.data_ptr, vk.DeviceSize(tt.byte_size)) do return tv, false
	if !cvk.upload_bytes(ctx, usl, su.data_ptr, vk.DeviceSize(su.byte_size)) do return tv, false
	if !cvk.upload_bytes(ctx, vsl, sv.data_ptr, vk.DeviceSize(sv.byte_size)) do return tv, false

	return quant.Tensor_View {
		format   = fmt_q,
		slice    = tsl,
		rows     = rows,
		cols     = cols,
		exl3_suh = usl,
		exl3_svh = vsl,
		exl3_ka  = ka,
	}, true
}

@(private)
sf_upload_exl3_split_qk :: proc(
	ctx: ^cvk.Context,
	pool: ^cvk.Slab_Allocator,
	sf: ^safetensors.Safetensors_Model,
	prefix: string,
	q_rows: u32,
	k_rows: u32,
) -> (q_tv, k_tv: quant.Tensor_View, ok: bool) {
	tt, ft := safetensors.get_tensor(sf, fmt.tprintf("%s.trellis", prefix))
	su, fu := safetensors.get_tensor(sf, fmt.tprintf("%s.suh", prefix))
	sv, fv := safetensors.get_tensor(sf, fmt.tprintf("%s.svh", prefix))
	if !ft || !fu || !fv {
		fmt.eprintf("[qwen4_exl3 ERROR] Missing EXL3 fused indexer '%s'\n", prefix)
		return q_tv, k_tv, false
	}
	_, is_mul1 := safetensors.get_tensor(sf, fmt.tprintf("%s.mul1", prefix))
	fmt_q := quant.Quant_Format.EXL3_MUL1 if is_mul1 else quant.Quant_Format.EXL3_MCG
	ka := u8(tt.shape[2] / 16)
	n_ktiles := int(tt.shape[0])
	n_ntiles := int(tt.shape[1])
	q_ntiles := int(q_rows / 16)
	k_ntiles := int(k_rows / 16)
	tile_bytes := int(tt.shape[2]) * 2
	cols := u32(n_ktiles * 16)

	q_bytes := n_ktiles * q_ntiles * tile_bytes
	k_bytes := n_ktiles * k_ntiles * tile_bytes
	q_buf := make([]u8, q_bytes, context.temp_allocator)
	k_buf := make([]u8, k_bytes, context.temp_allocator)
	for tk in 0 ..< n_ktiles {
		src_row := uintptr(tt.data_ptr) + uintptr(tk * n_ntiles * tile_bytes)
		mem.copy(&q_buf[tk * q_ntiles * tile_bytes], rawptr(src_row), q_ntiles * tile_bytes)
		mem.copy(&k_buf[tk * k_ntiles * tile_bytes], rawptr(src_row + uintptr(q_ntiles * tile_bytes)), k_ntiles * tile_bytes)
	}

	usl, ok0 := cvk.slab_alloc(ctx, pool, vk.DeviceSize(su.byte_size)); if !ok0 do return q_tv, k_tv, false
	if !cvk.upload_bytes(ctx, usl, su.data_ptr, vk.DeviceSize(su.byte_size)) do return q_tv, k_tv, false

	q_tsl, ok1 := cvk.slab_alloc(ctx, pool, vk.DeviceSize(q_bytes));    if !ok1 do return q_tv, k_tv, false
	q_vsl, ok2 := cvk.slab_alloc(ctx, pool, vk.DeviceSize(q_rows * 2)); if !ok2 do return q_tv, k_tv, false
	k_tsl, ok3 := cvk.slab_alloc(ctx, pool, vk.DeviceSize(k_bytes));    if !ok3 do return q_tv, k_tv, false
	k_vsl, ok4 := cvk.slab_alloc(ctx, pool, vk.DeviceSize(k_rows * 2)); if !ok4 do return q_tv, k_tv, false

	if !cvk.upload_bytes(ctx, q_tsl, raw_data(q_buf), vk.DeviceSize(q_bytes)) do return q_tv, k_tv, false
	if !cvk.upload_bytes(ctx, q_vsl, sv.data_ptr, vk.DeviceSize(q_rows * 2)) do return q_tv, k_tv, false
	if !cvk.upload_bytes(ctx, k_tsl, raw_data(k_buf), vk.DeviceSize(k_bytes)) do return q_tv, k_tv, false
	if !cvk.upload_bytes(ctx, k_vsl, rawptr(uintptr(sv.data_ptr) + uintptr(q_rows * 2)), vk.DeviceSize(k_rows * 2)) do return q_tv, k_tv, false

	q_tv = quant.Tensor_View{format = fmt_q, slice = q_tsl, rows = q_rows, cols = cols, exl3_suh = usl, exl3_svh = q_vsl, exl3_ka = ka}
	k_tv = quant.Tensor_View{format = fmt_q, slice = k_tsl, rows = k_rows, cols = cols, exl3_suh = usl, exl3_svh = k_vsl, exl3_ka = ka}
	return q_tv, k_tv, true
}

@(private)
sf_build_exl3_experts :: proc(
	sf: ^safetensors.Safetensors_Model,
	prefix: string,
	n_exp: int,
	d_model, d_ff: u32,
) -> (descs: []Expert_RAM_Desc, max_g, max_u, max_d: u64, ok: bool) {
	descs = make([]Expert_RAM_Desc, n_exp)
	gsu_pad := u64(align256(vk.DeviceSize(d_model * 2)))
	gsv_pad := u64(align256(vk.DeviceSize(d_ff * 2)))
	dsu_pad := u64(align256(vk.DeviceSize(d_ff * 2)))
	dsv_pad := u64(align256(vk.DeviceSize(d_model * 2)))

	for e in 0 ..< n_exp {
		gp := fmt.tprintf("%s.mlp.experts.%d.gate_proj", prefix, e)
		up := fmt.tprintf("%s.mlp.experts.%d.up_proj", prefix, e)
		dp := fmt.tprintf("%s.mlp.experts.%d.down_proj", prefix, e)
		gt, f1 := safetensors.get_tensor(sf, fmt.tprintf("%s.trellis", gp))
		gsu, f2 := safetensors.get_tensor(sf, fmt.tprintf("%s.suh", gp))
		gsv, f3 := safetensors.get_tensor(sf, fmt.tprintf("%s.svh", gp))
		ut, f4 := safetensors.get_tensor(sf, fmt.tprintf("%s.trellis", up))
		usu, f5 := safetensors.get_tensor(sf, fmt.tprintf("%s.suh", up))
		usv, f6 := safetensors.get_tensor(sf, fmt.tprintf("%s.svh", up))
		dt, f7 := safetensors.get_tensor(sf, fmt.tprintf("%s.trellis", dp))
		dsu, f8 := safetensors.get_tensor(sf, fmt.tprintf("%s.suh", dp))
		dsv, f9 := safetensors.get_tensor(sf, fmt.tprintf("%s.svh", dp))
		if !(f1 && f2 && f3 && f4 && f5 && f6 && f7 && f8 && f9) {
			fmt.eprintf("[qwen4_exl3 ERROR] Missing EXL3 expert %d under '%s'\n", e, prefix)
			delete(descs)
			return nil, 0, 0, 0, false
		}
		_, g_mul1 := safetensors.get_tensor(sf, fmt.tprintf("%s.mul1", gp))
		_, u_mul1 := safetensors.get_tensor(sf, fmt.tprintf("%s.mul1", up))
		_, d_mul1 := safetensors.get_tensor(sf, fmt.tprintf("%s.mul1", dp))

		gb := u64(align256(vk.DeviceSize(gt.byte_size))) + gsu_pad + gsv_pad
		ub := u64(align256(vk.DeviceSize(ut.byte_size))) + gsu_pad + gsv_pad
		db := u64(align256(vk.DeviceSize(dt.byte_size))) + dsu_pad + dsv_pad
		if gb > max_g do max_g = gb
		if ub > max_u do max_u = ub
		if db > max_d do max_d = db

		descs[e] = Expert_RAM_Desc {
			gate_ptr           = gt.data_ptr,
			up_ptr             = ut.data_ptr,
			down_ptr           = dt.data_ptr,
			gate_fmt           = .EXL3_MUL1 if g_mul1 else .EXL3_MCG,
			up_fmt             = .EXL3_MUL1 if u_mul1 else .EXL3_MCG,
			down_fmt           = .EXL3_MUL1 if d_mul1 else .EXL3_MCG,
			gate_bytes         = gb,
			up_bytes           = ub,
			down_bytes         = db,
			gate_suh_ptr       = gsu.data_ptr,
			gate_svh_ptr       = gsv.data_ptr,
			up_suh_ptr         = usu.data_ptr,
			up_svh_ptr         = usv.data_ptr,
			down_suh_ptr       = dsu.data_ptr,
			down_svh_ptr       = dsv.data_ptr,
			gate_trellis_bytes = gt.byte_size,
			up_trellis_bytes   = ut.byte_size,
			down_trellis_bytes = dt.byte_size,
			gate_ka            = u8(gt.shape[2] / 16),
			up_ka              = u8(ut.shape[2] / 16),
			down_ka            = u8(dt.shape[2] / 16),
		}
	}
	return descs, max_g, max_u, max_d, true
}

CPU_GGUF_Fallback_Mode :: enum {
	OFF,
	DECODE, // B=1 decode + small-B MTP verify (B < 8)
	ALL,    // decode + prefill (all CPU misses)
}

@(private)
resolve_cpu_gguf_mode :: proc(cli_enable: bool) -> CPU_GGUF_Fallback_Mode {
	mode := CPU_GGUF_Fallback_Mode.DECODE if cli_enable else CPU_GGUF_Fallback_Mode.OFF
	if env, found := os.lookup_env("CHUD_EXL3_CPU_GGUF", context.temp_allocator); found {
		v := strings.to_lower(strings.trim_space(env), context.temp_allocator)
		switch v {
		case "0", "off", "false", "no":
			mode = .OFF
		case "1", "decode", "true", "yes":
			mode = .DECODE
		case "all", "both", "prefill":
			mode = .ALL
		}
	}
	return mode
}

@(private)
gguf_build_ram_experts :: proc(
	g: ^gguf.GGUF_File,
	layer_idx: int,
	n_exp: int,
) -> (descs: []Expert_RAM_Desc, ok: bool) {
	g_ti, g_ok := gguf.get_tensor(g, fmt.tprintf("blk.%d.ffn_gate_exps.weight", layer_idx))
	u_ti, u_ok := gguf.get_tensor(g, fmt.tprintf("blk.%d.ffn_up_exps.weight", layer_idx))
	d_ti, d_ok := gguf.get_tensor(g, fmt.tprintf("blk.%d.ffn_down_exps.weight", layer_idx))
	if !(g_ok && u_ok && d_ok) do return nil, false
	eg_bytes := g_ti.byte_size / u64(n_exp)
	eu_bytes := u_ti.byte_size / u64(n_exp)
	ed_bytes := d_ti.byte_size / u64(n_exp)
	descs = make([]Expert_RAM_Desc, n_exp)
	for e in 0 ..< n_exp {
		descs[e] = Expert_RAM_Desc {
			gate_ptr   = rawptr(uintptr(g_ti.data_ptr) + uintptr(u64(e) * eg_bytes)),
			up_ptr     = rawptr(uintptr(u_ti.data_ptr) + uintptr(u64(e) * eu_bytes)),
			down_ptr   = rawptr(uintptr(d_ti.data_ptr) + uintptr(u64(e) * ed_bytes)),
			gate_fmt   = g_ti.format,
			up_fmt     = u_ti.format,
			down_fmt   = d_ti.format,
			gate_bytes = eg_bytes,
			up_bytes   = eu_bytes,
			down_bytes = ed_bytes,
		}
	}
	return descs, true
}

// Load Qwen4-35B-A3B EXL3 safetensors directory paired with an existing Qwen4 GGUF for the 11 GiB IQ4_NL PLE
// table (and layer 0 hc_norm.weight when shards 1-9 are omitted).
qwen4_load_exl3 :: proc(
	ctx: ^cvk.Context,
	sf: ^safetensors.Safetensors_Model,
	ple_g: ^gguf.GGUF_File,
	max_ctx: int,
	moe_cache_mib: int,
	kv_use_f16 := false,
	enable_mtp := false,
	cpu_gguf_fallback := false,
) -> (m: Qwen4_Model, ok: bool) {
	t0 := time.now()
	cpu_gguf_mode := resolve_cpu_gguf_mode(cpu_gguf_fallback)
	m.cpu_gguf_prefill = (cpu_gguf_mode == .ALL)
	cpu_gguf_layers := 0
	cpu_gguf_mtp := false
	m.hp = gguf.read_hparams(ple_g)
	m.n_layers = 40
	m.max_ctx = u32(max_ctx)
	m.prefill_chunk = clamp(prefill_chunk, MIN_PREFILL_CHUNK, MAX_PREFILL_TOKENS)
	m.kv_use_f16 = kv_use_f16
	m.hc_count = u32(max(m.hp.hc_count, 4))
	m.hc_low_rank = u32(max(m.hp.hc_low_rank, 256))
	m.hc_split_inj = true
	m.dn_repeat_mode = 1
	m.idx_kpool = 4
	m.idx_top_k = u32(max(m.hp.indexer_top_k, 2048))

	m.weight_pool = cvk.slab_init(.VRAM_LOCAL, 512 * 1024 * 1024)
	m.state_pool = cvk.slab_init(.VRAM_LOCAL, 256 * 1024 * 1024)
	m.ckpt_pool = cvk.slab_init(.VRAM_LOCAL, 144 * 1024 * 1024)
	_, has_mtp_head := safetensors.get_tensor(sf, "mtp.fc_embedding.weight")
	m.has_mtp = has_mtp_head
	m.mtp_enabled = enable_mtp && m.has_mtp
	defer if !ok {
		qwen4_destroy(ctx, &m)
	}

	// Compile/fetch all shared Qwen4 pipelines
	p_ok: bool
	m.p_hc_norm,        p_ok = cvk.get_pipeline(ctx, "hc_grouped_norm",  3, 3 * size_of(u32),  true); if !p_ok do return m, false
	m.p_silu_in,        p_ok = cvk.get_pipeline(ctx, "silu_inplace",     2, 2 * size_of(u32),  true); if !p_ok do return m, false
	m.p_hc_collapse,    p_ok = cvk.get_pipeline(ctx, "hc_gate_collapse", 3, 2 * size_of(u32),  true); if !p_ok do return m, false
	m.p_hc_combine,     p_ok = cvk.get_pipeline(ctx, "hc_combine",       4, 5 * size_of(u32),  true); if !p_ok do return m, false
	m.p_ple_gate,       p_ok = cvk.get_pipeline(ctx, "ple_gate",         4, 2 * size_of(u32),  true); if !p_ok do return m, false
	m.p_ple_conv,       p_ok = cvk.get_pipeline(ctx, "ple_conv_add",     6, 3 * size_of(u32),  true); if !p_ok do return m, false
	m.p_dn_conv,        p_ok = cvk.get_pipeline(ctx, "deltanet_conv1d",  5, 4 * size_of(u32),  true); if !p_ok do return m, false
	m.p_dn_step,        p_ok = cvk.get_pipeline(ctx, "deltanet_step",    10, 12 * size_of(u32), true); if !p_ok do return m, false
	m.p_qk_rope,        p_ok = cvk.get_pipeline(ctx, "qk_norm_rope",     8, 8 * size_of(u32),  true); if !p_ok do return m, false
	m.p_kv_write,       p_ok = cvk.get_pipeline(ctx, "kv_write",         4, 4 * size_of(u32),  true); if !p_ok do return m, false
	m.p_qsa_pool,       p_ok = cvk.get_pipeline(ctx, "qsa_pool_update",  6, 8 * size_of(u32),  true); if !p_ok do return m, false
	m.p_qsa_qnorm,      p_ok = cvk.get_pipeline(ctx, "qsa_q_norm_rope",  3, 6 * size_of(u32),  true); if !p_ok do return m, false
	m.p_qsa_index,      p_ok = cvk.get_pipeline(ctx, "qsa_index",        3, 4 * size_of(u32),  true); if !p_ok do return m, false
	m.p_qsa_topk,       p_ok = cvk.get_pipeline(ctx, "qsa_topk",         2, 5 * size_of(u32),  true); if !p_ok do return m, false
	m.p_qsa_attn,       p_ok = cvk.get_pipeline(ctx, "qsa_attn_decode",  6, 7 * size_of(u32),  true); if !p_ok do return m, false
	m.p_qsa_split,      p_ok = cvk.get_pipeline(ctx, "qsa_attn_split",   7, 8 * size_of(u32),  true); if !p_ok do return m, false
	m.p_qsa_prefill,    p_ok = cvk.get_pipeline(ctx, "qsa_attn_prefill", 5, 6 * size_of(u32),  true); if !p_ok do return m, false
	m.p_qsa_reduce,     p_ok = cvk.get_pipeline(ctx, "qsa_attn_reduce",  3, 2 * size_of(u32),  true); if !p_ok do return m, false
	m.p_mtp_fuse,       p_ok = cvk.get_pipeline(ctx, "mtp_eh_fuse",      5, 3 * size_of(u32),  true); if !p_ok do return m, false
	m.p_logits_argmax,  p_ok = cvk.get_pipeline(ctx, "logits_argmax",    2, size_of(u32),      true); if !p_ok do return m, false
	m.p_f16_to_f32,     p_ok = cvk.get_pipeline(ctx, "f16_to_f32",       2, size_of(u32),      true); if !p_ok do return m, false
	m.p_logits_topk,    p_ok = cvk.get_pipeline(ctx, "logits_topk",      2, 3 * size_of(u32),  true); if !p_ok do return m, false
	m.p_logits_penalty, p_ok = cvk.get_pipeline(ctx, "logits_penalty",   2, 4 * size_of(u32),  true); if !p_ok do return m, false

	// Token embedding (BF16 mmap from safetensors shard 10!)
	emb_t, emb_ok := safetensors.get_tensor(sf, "model.language_model.embed_tokens.weight")
	if !emb_ok { fmt.eprintln("[qwen4_exl3 ERROR] Missing model.language_model.embed_tokens.weight"); return m, false }
	m.tok_embd_ptr = emb_t.data_ptr
	m.tok_embd_fmt = .BF16
	m.tok_embd_stride = u64(emb_t.shape[1]) * 2
	m.vocab_size = u32(emb_t.shape[0])

	// Lazy IQ4_NL N-gram PLE table from paired GGUF shard 2!
	ple_ti, ple_ok := gguf.get_tensor(ple_g, "per_layer_token_embd.weight")
	if !ple_ok { fmt.eprintln("[qwen4_exl3 ERROR] Missing per_layer_token_embd.weight in paired GGUF"); return m, false }
	m.ple_embd_ptr = ple_ti.data_ptr
	m.ple_head_dim = u32(ple_ti.dims[0])
	m.ple_ngram_size = gguf.get_int(ple_g, "qwen4exp.ple.ngram_size", 3)
	m.ple_heads_per_ng = gguf.get_int(ple_g, "qwen4exp.ple.heads_per_ngram", 8)
	m.ple_eos_id = i32(gguf.get_int(ple_g, "tokenizer.ggml.eos_token_id", 248044))
	if mults, ok_m := gguf.get_u64_array(ple_g, "qwen4exp.ple.layer_multipliers"); ok_m {
		m.ple_multipliers = make([]u64, len(mults))
		for v, i in mults do m.ple_multipliers[i] = v
	}
	if offs, ok_o := gguf.get_u64_array(ple_g, "qwen4exp.ple.head_offsets"); ok_o {
		m.ple_head_offsets = make([]u64, len(offs))
		for v, i in offs do m.ple_head_offsets[i] = v
	}
	if vocs, ok_v := gguf.get_u64_array(ple_g, "qwen4exp.ple.head_vocab_sizes"); ok_v {
		m.ple_head_vocabs = make([]u64, len(vocs))
		for v, i in vocs do m.ple_head_vocabs[i] = v
	}
	m.ple_n_heads = len(m.ple_head_offsets)

	// Output Head (VRAM pinned)
	u_ok: bool
	m.out_hc_norm, u_ok = sf_upload_f32_norm(ctx, &m.weight_pool, sf, "model.language_model.hyper_connection_mixer.hc_norm.weight", true); if !u_ok do return m, false
	m.out_hc_down, u_ok = sf_upload_bf16_tv(ctx,  &m.weight_pool, sf, "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"); if !u_ok do return m, false
	m.out_hc_up,   u_ok = sf_upload_bf16_tv(ctx,  &m.weight_pool, sf, "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"); if !u_ok do return m, false
	m.output_w,    u_ok = sf_upload_exl3_tv(ctx,  &m.weight_pool, sf, "lm_head"); if !u_ok do return m, false

	// Allocate layers
	m.layers = make([]Qwen4_Layer, m.n_layers)
	kv_elem_bytes := u64(m.hp.head_count_kv * m.hp.key_length * 2) if kv_use_f16 else u64(m.hp.head_count_kv * (m.hp.key_length / 32) * 18)
	kv_cache_bytes := vk.DeviceSize(u64(max_ctx) * kv_elem_bytes)
	max_pools := u64((max_ctx + 3) / 4)
	idx_dim := u64(max(m.hp.indexer_key_length, 128))
	idx_pool_bytes := vk.DeviceSize(max_pools * idx_dim * 2)
	idx_ring_bytes := vk.DeviceSize(4 * idx_dim * size_of(f32))
	conv_channels := u64(m.hp.ssm_group_count * m.hp.ssm_state_size * 2 + m.hp.ssm_inner_size)
	dn_conv_bytes := vk.DeviceSize(u64(m.hp.ssm_conv_kernel - 1) * conv_channels * size_of(f32))
	dn_rec_bytes  := vk.DeviceSize(u64(m.hp.ssm_time_step_rank) * u64(m.hp.ssm_state_size) * u64(m.hp.ssm_state_size) * size_of(f32))
	hc_dim := u64(m.hc_count) * u64(m.hp.embedding_length)
	ple_conv_st_bytes := vk.DeviceSize(9 * hc_dim * size_of(f32))

	max_exp_gate, max_exp_up, max_exp_down: u64 = 0, 0, 0
	layer_specs := make([]Layer_Expert_Bytes, m.n_layers, context.temp_allocator)
	d_model_u := u32(m.hp.embedding_length)
	d_ff_u    := u32(m.hp.expert_ff_length)

	for l in 0 ..< m.n_layers {
		lyr := &m.layers[l]
		lyr.is_recurrent = ((l + 1) % m.hp.full_attention_interval) != 0
		lyr.has_ple = (l == 1)
		lp := fmt.tprintf("model.language_model.layers.%d", l)

		// Hyper-Connections (layer 0 attn hc_norm falls back to paired GGUF when shards 1-9 are omitted)
		attn_hc_norm_name := fmt.tprintf("%s.attn_hyper_connection.hc_norm.weight", lp)
		if _, found := safetensors.get_tensor(sf, attn_hc_norm_name); found {
			lyr.hc_attn_norm, u_ok = sf_upload_f32_norm(ctx, &m.weight_pool, sf, attn_hc_norm_name, true)
		} else {
			lyr.hc_attn_norm, u_ok = q4_upload_raw(ctx, &m.weight_pool, ple_g, fmt.tprintf("blk.%d.hc_attn_norm.weight", l))
		}
		if !u_ok do return m, false
		lyr.hc_attn_down_inj, u_ok = sf_upload_exl3_tv(ctx,  &m.weight_pool, sf, fmt.tprintf("%s.attn_hyper_connection.input_mix_weight_down", lp)); if !u_ok do return m, false
		lyr.hc_attn_inj,      u_ok = sf_upload_bf16_tv(ctx,  &m.weight_pool, sf, fmt.tprintf("%s.attn_hyper_connection.block_inject_weight.weight", lp)); if !u_ok do return m, false
		lyr.hc_attn_up,       u_ok = sf_upload_exl3_tv(ctx,  &m.weight_pool, sf, fmt.tprintf("%s.attn_hyper_connection.input_mix_weight_up", lp)); if !u_ok do return m, false

		lyr.hc_ffn_norm,      u_ok = sf_upload_f32_norm(ctx, &m.weight_pool, sf, fmt.tprintf("%s.mlp_hyper_connection.hc_norm.weight", lp), true); if !u_ok do return m, false
		lyr.hc_ffn_down_inj,  u_ok = sf_upload_exl3_tv(ctx,  &m.weight_pool, sf, fmt.tprintf("%s.mlp_hyper_connection.input_mix_weight_down", lp)); if !u_ok do return m, false
		lyr.hc_ffn_inj,       u_ok = sf_upload_bf16_tv(ctx,  &m.weight_pool, sf, fmt.tprintf("%s.mlp_hyper_connection.block_inject_weight.weight", lp)); if !u_ok do return m, false
		lyr.hc_ffn_up,        u_ok = sf_upload_exl3_tv(ctx,  &m.weight_pool, sf, fmt.tprintf("%s.mlp_hyper_connection.input_mix_weight_up", lp)); if !u_ok do return m, false

		if lyr.has_ple {
			lyr.ple_key,        u_ok = sf_upload_exl3_tv(ctx,  &m.weight_pool, sf, fmt.tprintf("%s.ple.key_proj", lp)); if !u_ok do return m, false
			lyr.ple_value,      u_ok = sf_upload_exl3_tv(ctx,  &m.weight_pool, sf, fmt.tprintf("%s.ple.value_proj", lp)); if !u_ok do return m, false
			lyr.ple_norm_key,   u_ok = sf_upload_f32_norm(ctx, &m.weight_pool, sf, fmt.tprintf("%s.ple.norm_key.weight", lp), true); if !u_ok do return m, false
			lyr.ple_norm_query, u_ok = sf_upload_f32_norm(ctx, &m.weight_pool, sf, fmt.tprintf("%s.ple.norm_query.weight", lp), true); if !u_ok do return m, false
			lyr.ple_norm_conv,  u_ok = sf_upload_f32_norm(ctx, &m.weight_pool, sf, fmt.tprintf("%s.ple.norm_conv.weight", lp), true); if !u_ok do return m, false
			lyr.ple_conv1d,     u_ok = sf_upload_f16_conv(ctx, &m.weight_pool, sf, fmt.tprintf("%s.ple.conv1d.weight", lp)); if !u_ok do return m, false
			lyr.ple_conv_st,    u_ok = cvk.slab_alloc(ctx, &m.state_pool, ple_conv_st_bytes); if !u_ok do return m, false
			if m.mtp_enabled {
				lyr.ple_conv_ckpt, u_ok = cvk.slab_alloc(ctx, &m.ckpt_pool, vk.DeviceSize(MTP_MAX_DRAFT) * ple_conv_st_bytes); if !u_ok do return m, false
			}
		}

		if lyr.is_recurrent {
			lyr.dn_qkv_gate,   u_ok = sf_upload_exl3_tv(ctx,   &m.weight_pool, sf, fmt.tprintf("%s.linear_attn.in_proj_qkv", lp)); if !u_ok do return m, false
			lyr.dn_in_z,       u_ok = sf_upload_exl3_tv(ctx,   &m.weight_pool, sf, fmt.tprintf("%s.linear_attn.in_proj_z", lp)); if !u_ok do return m, false
			lyr.dn_beta_alpha, u_ok = sf_upload_ba_concat(ctx, &m.weight_pool, sf, fmt.tprintf("%s.linear_attn.in_proj_b.weight", lp), fmt.tprintf("%s.linear_attn.in_proj_a.weight", lp)); if !u_ok do return m, false
			lyr.dn_conv1d,     u_ok = sf_upload_f32_norm(ctx,  &m.weight_pool, sf, fmt.tprintf("%s.linear_attn.conv1d.weight", lp), false); if !u_ok do return m, false
			lyr.dn_ssm_a,      u_ok = sf_upload_neg_exp_a(ctx, &m.weight_pool, sf, fmt.tprintf("%s.linear_attn.A_log", lp)); if !u_ok do return m, false
			lyr.dn_dt_bias,    u_ok = sf_upload_f32_norm(ctx,  &m.weight_pool, sf, fmt.tprintf("%s.linear_attn.dt_bias", lp), false); if !u_ok do return m, false
			lyr.dn_ssm_norm,   u_ok = sf_upload_f32_norm(ctx,  &m.weight_pool, sf, fmt.tprintf("%s.linear_attn.norm.weight", lp), false); if !u_ok do return m, false
			lyr.dn_ssm_out,    u_ok = sf_upload_exl3_tv(ctx,   &m.weight_pool, sf, fmt.tprintf("%s.linear_attn.out_proj", lp)); if !u_ok do return m, false
			lyr.dn_conv_st,    u_ok = cvk.slab_alloc(ctx, &m.state_pool, dn_conv_bytes); if !u_ok do return m, false
			lyr.dn_rec_st,     u_ok = cvk.slab_alloc(ctx, &m.state_pool, dn_rec_bytes);  if !u_ok do return m, false
			if m.mtp_enabled {
				lyr.dn_conv_ckpt, u_ok = cvk.slab_alloc(ctx, &m.ckpt_pool, vk.DeviceSize(MTP_MAX_DRAFT) * dn_conv_bytes); if !u_ok do return m, false
				lyr.dn_rec_ckpt,  u_ok = cvk.slab_alloc(ctx, &m.ckpt_pool, vk.DeviceSize(MTP_MAX_DRAFT) * (dn_rec_bytes / 2));  if !u_ok do return m, false
			}
		} else {
			lyr.attn_q,      u_ok = sf_upload_exl3_tv(ctx,  &m.weight_pool, sf, fmt.tprintf("%s.self_attn.q_proj", lp)); if !u_ok do return m, false
			lyr.attn_k,      u_ok = sf_upload_exl3_tv(ctx,  &m.weight_pool, sf, fmt.tprintf("%s.self_attn.k_proj", lp)); if !u_ok do return m, false
			lyr.attn_v,      u_ok = sf_upload_exl3_tv(ctx,  &m.weight_pool, sf, fmt.tprintf("%s.self_attn.v_proj", lp)); if !u_ok do return m, false
			lyr.attn_q_norm, u_ok = sf_upload_f32_norm(ctx, &m.weight_pool, sf, fmt.tprintf("%s.self_attn.q_norm.weight", lp), true); if !u_ok do return m, false
			lyr.attn_k_norm, u_ok = sf_upload_f32_norm(ctx, &m.weight_pool, sf, fmt.tprintf("%s.self_attn.k_norm.weight", lp), true); if !u_ok do return m, false
			lyr.attn_output, u_ok = sf_upload_exl3_tv(ctx,  &m.weight_pool, sf, fmt.tprintf("%s.self_attn.o_proj", lp)); if !u_ok do return m, false
			lyr.idx_q_proj, lyr.idx_k_proj, u_ok = sf_upload_exl3_split_qk(ctx, &m.weight_pool, sf, fmt.tprintf("%s.self_attn.indexer.index_qk_proj", lp), 512, 128); if !u_ok do return m, false
			lyr.idx_q_norm,  u_ok = sf_upload_f32_norm(ctx, &m.weight_pool, sf, fmt.tprintf("%s.self_attn.indexer.q_layernorm.weight", lp), true); if !u_ok do return m, false
			lyr.idx_k_norm,  u_ok = sf_upload_f32_norm(ctx, &m.weight_pool, sf, fmt.tprintf("%s.self_attn.indexer.k_layernorm.weight", lp), true); if !u_ok do return m, false
			lyr.k_cache,        u_ok = cvk.slab_alloc(ctx, &m.state_pool, kv_cache_bytes); if !u_ok do return m, false
			lyr.v_cache,        u_ok = cvk.slab_alloc(ctx, &m.state_pool, kv_cache_bytes); if !u_ok do return m, false
			lyr.idx_raw_ring,   u_ok = cvk.slab_alloc(ctx, &m.state_pool, idx_ring_bytes); if !u_ok do return m, false
			lyr.idx_pool_cache, u_ok = cvk.slab_alloc(ctx, &m.state_pool, idx_pool_bytes); if !u_ok do return m, false
			if m.mtp_enabled {
				lyr.idx_ring_ckpt, u_ok = cvk.slab_alloc(ctx, &m.ckpt_pool, vk.DeviceSize(MTP_MAX_DRAFT) * idx_ring_bytes); if !u_ok do return m, false
			}
		}

		// Router + Shared Expert (VRAM) + Routed Experts (RAM mmap)
		lyr.router_w,       u_ok = sf_upload_bf16_tv(ctx, &m.weight_pool, sf, fmt.tprintf("%s.mlp.gate.weight", lp)); if !u_ok do return m, false
		lyr.shexp_gate_inp, u_ok = sf_upload_bf16_tv(ctx, &m.weight_pool, sf, fmt.tprintf("%s.mlp.shared_expert_gate.weight", lp)); if !u_ok do return m, false
		lyr.shexp_gate,     u_ok = sf_upload_exl3_tv(ctx, &m.weight_pool, sf, fmt.tprintf("%s.mlp.shared_expert.gate_proj", lp)); if !u_ok do return m, false
		lyr.shexp_up,       u_ok = sf_upload_exl3_tv(ctx, &m.weight_pool, sf, fmt.tprintf("%s.mlp.shared_expert.up_proj", lp)); if !u_ok do return m, false
		lyr.shexp_down,     u_ok = sf_upload_exl3_tv(ctx, &m.weight_pool, sf, fmt.tprintf("%s.mlp.shared_expert.down_proj", lp)); if !u_ok do return m, false

		eg, eu, ed: u64
		lyr.ram_experts, eg, eu, ed, u_ok = sf_build_exl3_experts(sf, lp, m.hp.expert_count, d_model_u, d_ff_u)
		if !u_ok do return m, false
		if cpu_gguf_mode != .OFF {
			if c_exps, c_ok := gguf_build_ram_experts(ple_g, l, m.hp.expert_count); c_ok {
				lyr.cpu_ram_experts = c_exps
				cpu_gguf_layers += 1
			} else if l == 0 {
				fmt.eprintf("[qwen4_exl3 WARN] Paired GGUF missing blk.%d.ffn_*_exps.weight; CPU misses will use EXL3\n", l)
			}
		}
		layer_specs[l] = Layer_Expert_Bytes{gate_bytes = eg, up_bytes = eu, down_bytes = ed}
		if eg > max_exp_gate do max_exp_gate = eg
		if eu > max_exp_up   do max_exp_up   = eu
		if ed > max_exp_down do max_exp_down = ed
	}

	mc_ok: bool
	m.moe_cache, mc_ok = moe_cache_init(
		ctx, moe_cache_mib,
		d_model_u, d_ff_u,
		max_exp_gate, max_exp_up, max_exp_down,
		promote_threshold = 2,
		max_prefill_tokens = m.prefill_chunk,
		layer_specs = layer_specs,
	)
	if !mc_ok do return m, false
	moe_cache_set_small_b_promo(&m.moe_cache, 2)

	// Optional EXL3 MTP head (mtp.layers.0)
	if m.mtp_enabled {
		m.mtp_eh_proj,      u_ok = sf_upload_eh_concat(ctx, &m.weight_pool, sf, "mtp.fc_embedding.weight", "mtp.fc_hidden.weight"); if !u_ok do return m, false
		m.mtp_enorm,        u_ok = sf_upload_f32_norm(ctx,  &m.weight_pool, sf, "mtp.pre_fc_norm_embedding.weight", true); if !u_ok do return m, false
		m.mtp_hnorm,        u_ok = sf_upload_f32_norm(ctx,  &m.weight_pool, sf, "mtp.pre_fc_norm_hidden.weight", true); if !u_ok do return m, false
		m.mtp_hc_head_norm, u_ok = sf_upload_f32_norm(ctx,  &m.weight_pool, sf, "mtp.hyper_connection_mixer.hc_norm.weight", true); if !u_ok do return m, false
		m.mtp_hc_head_down, u_ok = sf_upload_bf16_tv(ctx,   &m.weight_pool, sf, "mtp.hyper_connection_mixer.input_mix_weight_down.weight"); if !u_ok do return m, false
		m.mtp_hc_head_up,   u_ok = sf_upload_bf16_tv(ctx,   &m.weight_pool, sf, "mtp.hyper_connection_mixer.input_mix_weight_up.weight"); if !u_ok do return m, false

		ml := &m.mtp_layer
		ml.is_recurrent = false
		ml.has_ple = false
		mp :: "mtp.layers.0"
		ml.hc_attn_norm,     u_ok = sf_upload_f32_norm(ctx, &m.weight_pool, sf, mp + ".attn_hyper_connection.hc_norm.weight", true); if !u_ok do return m, false
		ml.hc_attn_down_inj, u_ok = sf_upload_exl3_tv(ctx,  &m.weight_pool, sf, mp + ".attn_hyper_connection.input_mix_weight_down"); if !u_ok do return m, false
		ml.hc_attn_inj,      u_ok = sf_upload_bf16_tv(ctx,  &m.weight_pool, sf, mp + ".attn_hyper_connection.block_inject_weight.weight"); if !u_ok do return m, false
		ml.hc_attn_up,       u_ok = sf_upload_exl3_tv(ctx,  &m.weight_pool, sf, mp + ".attn_hyper_connection.input_mix_weight_up"); if !u_ok do return m, false
		ml.hc_ffn_norm,      u_ok = sf_upload_f32_norm(ctx, &m.weight_pool, sf, mp + ".mlp_hyper_connection.hc_norm.weight", true); if !u_ok do return m, false
		ml.hc_ffn_down_inj,  u_ok = sf_upload_exl3_tv(ctx,  &m.weight_pool, sf, mp + ".mlp_hyper_connection.input_mix_weight_down"); if !u_ok do return m, false
		ml.hc_ffn_inj,       u_ok = sf_upload_bf16_tv(ctx,  &m.weight_pool, sf, mp + ".mlp_hyper_connection.block_inject_weight.weight"); if !u_ok do return m, false
		ml.hc_ffn_up,        u_ok = sf_upload_exl3_tv(ctx,  &m.weight_pool, sf, mp + ".mlp_hyper_connection.input_mix_weight_up"); if !u_ok do return m, false

		ml.attn_q,      u_ok = sf_upload_exl3_tv(ctx,  &m.weight_pool, sf, mp + ".self_attn.q_proj"); if !u_ok do return m, false
		ml.attn_k,      u_ok = sf_upload_exl3_tv(ctx,  &m.weight_pool, sf, mp + ".self_attn.k_proj"); if !u_ok do return m, false
		ml.attn_v,      u_ok = sf_upload_exl3_tv(ctx,  &m.weight_pool, sf, mp + ".self_attn.v_proj"); if !u_ok do return m, false
		ml.attn_q_norm, u_ok = sf_upload_f32_norm(ctx, &m.weight_pool, sf, mp + ".self_attn.q_norm.weight", true); if !u_ok do return m, false
		ml.attn_k_norm, u_ok = sf_upload_f32_norm(ctx, &m.weight_pool, sf, mp + ".self_attn.k_norm.weight", true); if !u_ok do return m, false
		ml.attn_output, u_ok = sf_upload_exl3_tv(ctx,  &m.weight_pool, sf, mp + ".self_attn.o_proj"); if !u_ok do return m, false
		ml.idx_q_proj, ml.idx_k_proj, u_ok = sf_upload_exl3_split_qk(ctx, &m.weight_pool, sf, mp + ".self_attn.indexer.index_qk_proj", 512, 128); if !u_ok do return m, false
		ml.idx_q_norm,  u_ok = sf_upload_f32_norm(ctx, &m.weight_pool, sf, mp + ".self_attn.indexer.q_layernorm.weight", true); if !u_ok do return m, false
		ml.idx_k_norm,  u_ok = sf_upload_f32_norm(ctx, &m.weight_pool, sf, mp + ".self_attn.indexer.k_layernorm.weight", true); if !u_ok do return m, false
		ml.k_cache,        u_ok = cvk.slab_alloc(ctx, &m.state_pool, kv_cache_bytes); if !u_ok do return m, false
		ml.v_cache,        u_ok = cvk.slab_alloc(ctx, &m.state_pool, kv_cache_bytes); if !u_ok do return m, false
		ml.idx_raw_ring,   u_ok = cvk.slab_alloc(ctx, &m.state_pool, idx_ring_bytes); if !u_ok do return m, false
		ml.idx_pool_cache, u_ok = cvk.slab_alloc(ctx, &m.state_pool, idx_pool_bytes); if !u_ok do return m, false

		ml.router_w,       u_ok = sf_upload_bf16_tv(ctx, &m.weight_pool, sf, mp + ".mlp.gate.weight"); if !u_ok do return m, false
		ml.shexp_gate_inp, u_ok = sf_upload_bf16_tv(ctx, &m.weight_pool, sf, mp + ".mlp.shared_expert_gate.weight"); if !u_ok do return m, false
		ml.shexp_gate,     u_ok = sf_upload_exl3_tv(ctx, &m.weight_pool, sf, mp + ".mlp.shared_expert.gate_proj"); if !u_ok do return m, false
		ml.shexp_up,       u_ok = sf_upload_exl3_tv(ctx, &m.weight_pool, sf, mp + ".mlp.shared_expert.up_proj"); if !u_ok do return m, false
		ml.shexp_down,     u_ok = sf_upload_exl3_tv(ctx, &m.weight_pool, sf, mp + ".mlp.shared_expert.down_proj"); if !u_ok do return m, false

		meg, meu, med: u64
		ml.ram_experts, meg, meu, med, u_ok = sf_build_exl3_experts(sf, mp, m.hp.expert_count, d_model_u, d_ff_u)
		if !u_ok do return m, false
		if cpu_gguf_mode != .OFF {
			if c_exps, c_ok := gguf_build_ram_experts(ple_g, 40, m.hp.expert_count); c_ok {
				ml.cpu_ram_experts = c_exps
				cpu_gguf_mtp = true
			}
		}
		mtp_mc_ok: bool
		m.mtp_moe_cache, mtp_mc_ok = moe_cache_init(
			ctx, 128, d_model_u, d_ff_u, meg, meu, med,
			promote_threshold = 1, max_prefill_tokens = MTP_PREFILL_CHUNK,
		)
		if !mtp_mc_ok do return m, false

		d_model := u64(m.hp.embedding_length)
		mk_f32_m :: proc(ctx: ^cvk.Context, n: u64) -> (cvk.Buffer, bool) {
			return cvk.create_buffer(ctx, vk.DeviceSize(n * size_of(f32)), .VRAM_LOCAL)
		}
		m.mtp_emb_buf,           u_ok = mk_f32_m(ctx, u64(MTP_PREFILL_CHUNK) * d_model);            if !u_ok do return m, false
		m.mtp_h_in_buf,          u_ok = mk_f32_m(ctx, u64(MTP_PREFILL_CHUNK) * hc_dim);             if !u_ok do return m, false
		m.mtp_pending_h_buf,     u_ok = mk_f32_m(ctx, hc_dim);                                      if !u_ok do return m, false
		m.mtp_draft_h_buf,       u_ok = mk_f32_m(ctx, hc_dim);                                      if !u_ok do return m, false
		m.mtp_eh_buf,            u_ok = mk_f32_m(ctx, u64(MTP_PREFILL_CHUNK) * u64(m.hc_count) * 2 * d_model); if !u_ok do return m, false
		m.mtp_res_hc_buf,        u_ok = mk_f32_m(ctx, u64(MTP_PREFILL_CHUNK) * hc_dim);             if !u_ok do return m, false
		m.mtp_ring_save_buf,     u_ok = cvk.create_buffer(ctx, idx_ring_bytes, .VRAM_LOCAL);        if !u_ok do return m, false
		m.mtp_verify_logits_buf, u_ok = mk_f32_m(ctx, u64(MTP_MAX_DRAFT + 1) * u64(m.vocab_size));  if !u_ok do return m, false
		m.mtp_verify_logits_host = make([]f32, (MTP_MAX_DRAFT + 1) * int(m.vocab_size))
		m.mtp_emb_host           = make([]f32, MTP_PREFILL_CHUNK * int(d_model))
	}

	// Allocate shared activation scratch buffers (identical to qwen4_load)
	BMAX := u64(m.prefill_chunk)
	d_model := u64(m.hp.embedding_length)
	q_dim := u64(m.hp.head_count * m.hp.key_length)
	kv_dim := u64(m.hp.head_count_kv * m.hp.key_length)
	idx_q_dim := u64(max(m.hp.indexer_head_count, 4)) * idx_dim
	mk_f32 :: proc(ctx: ^cvk.Context, n: u64) -> (cvk.Buffer, bool) {
		return cvk.create_buffer(ctx, vk.DeviceSize(n * size_of(f32)), .VRAM_LOCAL)
	}
	m.res_hc_buf,        u_ok = mk_f32(ctx, BMAX * hc_dim);                                    if !u_ok do return m, false
	m.hc_xn_buf,         u_ok = mk_f32(ctx, BMAX * hc_dim);                                    if !u_ok do return m, false
	m.hc_lo_inj_buf,     u_ok = mk_f32(ctx, BMAX * u64(m.hc_low_rank + m.hc_count));           if !u_ok do return m, false
	m.hc_lo_buf,         u_ok = mk_f32(ctx, BMAX * u64(m.hc_low_rank));                        if !u_ok do return m, false
	m.hc_gate_buf,       u_ok = mk_f32(ctx, BMAX * hc_dim);                                    if !u_ok do return m, false
	m.cur_buf,           u_ok = mk_f32(ctx, BMAX * d_model);                                   if !u_ok do return m, false
	if !qwen4_mpos_alloc(ctx, &m) do return m, false
	m.block_out_buf,     u_ok = mk_f32(ctx, BMAX * d_model);                                   if !u_ok do return m, false
	m.ple_k_buf,         u_ok = mk_f32(ctx, BMAX * hc_dim);                                    if !u_ok do return m, false
	m.ple_q_buf,         u_ok = mk_f32(ctx, BMAX * hc_dim);                                    if !u_ok do return m, false
	m.ple_v_buf,         u_ok = mk_f32(ctx, BMAX * d_model);                                   if !u_ok do return m, false
	m.ple_gated_buf,     u_ok = mk_f32(ctx, BMAX * hc_dim);                                    if !u_ok do return m, false
	m.ple_cnorm_buf,     u_ok = mk_f32(ctx, BMAX * hc_dim);                                    if !u_ok do return m, false
	m.qkvz_buf,          u_ok = mk_f32(ctx, BMAX * (conv_channels + u64(m.hp.ssm_inner_size))); if !u_ok do return m, false
	m.qkv_conv_buf,      u_ok = mk_f32(ctx, BMAX * conv_channels);                             if !u_ok do return m, false
	m.ba_buf,            u_ok = mk_f32(ctx, BMAX * u64(m.hp.ssm_time_step_rank * 2));          if !u_ok do return m, false
	m.dn_out_buf,        u_ok = mk_f32(ctx, BMAX * u64(m.hp.ssm_inner_size));                  if !u_ok do return m, false
	m.qg_buf,            u_ok = mk_f32(ctx, BMAX * 2 * q_dim);                                 if !u_ok do return m, false
	m.q_buf,             u_ok = mk_f32(ctx, BMAX * q_dim);                                     if !u_ok do return m, false
	m.gate_buf,          u_ok = mk_f32(ctx, BMAX * q_dim);                                     if !u_ok do return m, false
	m.k_buf,             u_ok = mk_f32(ctx, BMAX * kv_dim);                                    if !u_ok do return m, false
	m.v_buf,             u_ok = mk_f32(ctx, BMAX * kv_dim);                                    if !u_ok do return m, false
	m.attn_out_buf,      u_ok = mk_f32(ctx, BMAX * q_dim);                                     if !u_ok do return m, false
	m.qsa_split_buf,     u_ok = mk_f32(ctx, u64(MTP_MAX_DRAFT + 1) * u64(m.hp.head_count) * 32 * 258); if !u_ok do return m, false
	m.idx_q_buf,         u_ok = mk_f32(ctx, BMAX * idx_q_dim);                                 if !u_ok do return m, false
	m.idx_k_raw_buf,     u_ok = mk_f32(ctx, BMAX * idx_dim);                                   if !u_ok do return m, false
	idx_sc_cap := min(BMAX * max(max_pools, 64), u64(4 * 1024 * 1024))
	m.idx_scores_buf,    u_ok = mk_f32(ctx, idx_sc_cap);                                       if !u_ok do return m, false
	m.sel_tokens_buf,    u_ok = cvk.create_buffer(ctx, vk.DeviceSize(BMAX * u64(m.idx_top_k + 8) * size_of(u32)), .VRAM_LOCAL); if !u_ok do return m, false
	m.router_logits_buf, u_ok = mk_f32(ctx, BMAX * u64(m.hp.expert_count));                    if !u_ok do return m, false
	m.shexp_gate_buf,    u_ok = mk_f32(ctx, BMAX);                                             if !u_ok do return m, false
	m.logits_buf,        u_ok = mk_f32(ctx, u64(m.vocab_size));                                if !u_ok do return m, false

	m.emb_host        = make([]f32, int(d_model))
	m.res_init_host   = make([]f32, int(BMAX * hc_dim))
	m.ple_emb_host    = make([]f32, int(BMAX) * int(m.ple_n_heads) * int(m.ple_head_dim))
	m.cur_host        = make([]f32, int(BMAX * d_model))
	m.router_host     = make([]f32, int(BMAX) * m.hp.expert_count)
	m.idx_scores_host = make([]f32, int(idx_sc_cap))
	m.sel_tokens_host = make([]u32, int(BMAX) * int(m.idx_top_k + 8))
	m.logits_host     = make([]f32, int(m.vocab_size))

	if !qwen4_reset_state(ctx, &m) do return m, false

	load_ms := time.duration_milliseconds(time.since(t0))
	total_vram := m.weight_pool.total_used + m.state_pool.total_used + m.ckpt_pool.total_used + m.moe_cache.slab_alloc.total_used
	fmt.printf("[qwen4_exl3] Loaded %d layers%s in %.0f ms | VRAM: weights=%.1f MiB, state=%.1f MiB, ckpt=%.1f MiB, moe_cache=%.1f MiB (%d slots) -> TOTAL=%.1f MiB | kv=%s ctx=%d\n",
		m.n_layers, " + MTP(blk.40)" if m.mtp_enabled else "", load_ms,
		f64(m.weight_pool.total_used) / (1024.0 * 1024.0),
		f64(m.state_pool.total_used) / (1024.0 * 1024.0),
		f64(m.ckpt_pool.total_used) / (1024.0 * 1024.0),
		f64(m.moe_cache.slab_alloc.total_used) / (1024.0 * 1024.0),
		m.moe_cache.num_slots,
		f64(total_vram) / (1024.0 * 1024.0),
		"F16" if kv_use_f16 else "Q4_0",
		max_ctx)
	if cpu_gguf_mode != .OFF {
		mode_s := "all (decode+prefill)" if cpu_gguf_mode == .ALL else "decode (B<8)"
		fmt.printf("[qwen4_exl3] CPU GGUF fallback: %s | %d/%d trunk layers%s -> paired GGUF IQ on CPU misses, EXL3 on GPU\n",
			mode_s, cpu_gguf_layers, m.n_layers, " + MTP(blk.40)" if cpu_gguf_mtp else "")
	}
	return m, true
}
