package chud_model

import "core:fmt"
import "core:math"
import "core:time"
import vk "vendor:vulkan"

import "../gguf"
import "../quant"
import cvk "../vk"

Qwen35_Layer :: struct {
	is_full_attn: bool,

	// Shared norms & FFN
	attn_norm:    cvk.Buffer_Slice,
	post_norm:    cvk.Buffer_Slice,
	ffn_gate:     quant.Tensor_View,
	ffn_up:       quant.Tensor_View,
	ffn_down:     quant.Tensor_View,

	// Gated DeltaNet weights & persistent state (when !is_full_attn)
	dn_qkv:       quant.Tensor_View,
	dn_gate:      quant.Tensor_View,
	dn_alpha:     quant.Tensor_View,
	dn_beta:      quant.Tensor_View,
	dn_conv1d:    cvk.Buffer_Slice,
	dn_ssm_a:     cvk.Buffer_Slice,
	dn_dt_bias:   cvk.Buffer_Slice,
	dn_ssm_norm:  cvk.Buffer_Slice,
	dn_ssm_out:   quant.Tensor_View,
	dn_conv_st:   cvk.Buffer_Slice, // [3 * 8192] F32
	dn_rec_st:    cvk.Buffer_Slice, // [32 * 128 * 128] F32

	// Gated Full Attention weights & KV cache (when is_full_attn)
	attn_q:       quant.Tensor_View, // [2560, 8192] (Q + Gate)
	attn_k:       quant.Tensor_View, // [2560, 1024]
	attn_v:       quant.Tensor_View, // [2560, 1024]
	attn_q_norm:  cvk.Buffer_Slice,  // [256] F32
	attn_k_norm:  cvk.Buffer_Slice,  // [256] F32
	attn_output:  quant.Tensor_View, // [4096, 2560]
	k_cache:      cvk.Buffer_Slice,
	v_cache:      cvk.Buffer_Slice,
}

Qwen35_Model :: struct {
	hp:          gguf.Model_HParams,
	vocab_size:  u32,
	max_ctx:     u32,
	kv_use_f16:  bool,
	repeat_mode: u32, // 0 = tiled (h % n_qk), 1 = interleaved (h / ratio)

	// VRAM allocators
	weight_pool: cvk.Slab_Allocator,
	state_pool:  cvk.Slab_Allocator,

	// Global weights
	token_embd:  quant.Tensor_View, // [vocab_size, d_model] Q6_K (tied lm_head)
	output_norm: cvk.Buffer_Slice,  // [d_model] F32
	layers:      []Qwen35_Layer,

	// Activation scratch buffers (single-token decode / sequential prefill)
	x_buf:       cvk.Buffer, // [d_model]
	norm_buf:    cvk.Buffer, // [d_model]
	qkv_buf:     cvk.Buffer, // [8192]
	qkv_conv:    cvk.Buffer, // [8192]
	dn_z_buf:    cvk.Buffer, // [4096]
	dn_alpha_b:  cvk.Buffer, // [32]
	dn_beta_b:   cvk.Buffer, // [32]
	dn_out_buf:  cvk.Buffer, // [4096]
	qg_buf:      cvk.Buffer, // [8192]
	q_buf:       cvk.Buffer, // [4096]
	gate_buf:    cvk.Buffer, // [4096]
	k_buf:       cvk.Buffer, // [1024]
	v_buf:       cvk.Buffer, // [1024]
	attn_out:    cvk.Buffer, // [4096]
	ffn_g_buf:   cvk.Buffer, // [d_ff]
	ffn_u_buf:   cvk.Buffer, // [d_ff]
	ffn_a_buf:   cvk.Buffer, // [d_ff]
	logits_buf:  cvk.Buffer, // [vocab_size]
	logits_host: []f32,

	// Cached pipelines
	p_rmsnorm:   cvk.Compute_Pipeline,
	p_embed:     cvk.Compute_Pipeline,
	p_conv1d:    cvk.Compute_Pipeline,
	p_deltanet:  cvk.Compute_Pipeline,
	p_qk_rope:   cvk.Compute_Pipeline,
	p_kv_write:  cvk.Compute_Pipeline,
	p_attn:      cvk.Compute_Pipeline,
	p_swiglu:    cvk.Compute_Pipeline,
}

@(private)
upload_tensor_view :: proc(ctx: ^cvk.Context, pool: ^cvk.Slab_Allocator, g: ^gguf.GGUF_File, name: string) -> (tv: quant.Tensor_View, ok: bool) {
	ti, found := gguf.get_tensor(g, name)
	if !found {
		fmt.eprintf("[qwen35 ERROR] Missing tensor '%s'\n", name)
		return tv, false
	}
	sl, s_ok := cvk.slab_alloc(ctx, pool, vk.DeviceSize(ti.byte_size))
	if !s_ok do return tv, false
	if !cvk.upload_bytes(ctx, sl, ti.data_ptr, vk.DeviceSize(ti.byte_size)) do return tv, false
	return quant.Tensor_View {
		format = ti.format,
		slice  = sl,
		cols   = u32(ti.dims[0]),
		rows   = u32(ti.dims[1]),
	}, true
}

@(private)
upload_raw_slice :: proc(ctx: ^cvk.Context, pool: ^cvk.Slab_Allocator, g: ^gguf.GGUF_File, name: string) -> (sl: cvk.Buffer_Slice, ok: bool) {
	ti, found := gguf.get_tensor(g, name)
	if !found {
		fmt.eprintf("[qwen35 ERROR] Missing tensor '%s'\n", name)
		return sl, false
	}
	s, s_ok := cvk.slab_alloc(ctx, pool, vk.DeviceSize(ti.byte_size))
	if !s_ok do return sl, false
	if !cvk.upload_bytes(ctx, s, ti.data_ptr, vk.DeviceSize(ti.byte_size)) do return sl, false
	return s, true
}

qwen35_load :: proc(
	ctx: ^cvk.Context,
	g: ^gguf.GGUF_File,
	max_ctx: int,
	kv_use_f16 := false,
	repeat_mode: u32 = 0,
) -> (m: Qwen35_Model, ok: bool) {
	t0 := time.now()
	m.hp = gguf.read_hparams(g)
	m.max_ctx = u32(max_ctx)
	m.kv_use_f16 = kv_use_f16
	m.repeat_mode = repeat_mode

	if m.hp.arch != "qwen35" {
		fmt.eprintf("[qwen35 ERROR] Expected arch 'qwen35', got '%s'\n", m.hp.arch)
		return m, false
	}

	// Pre-compile all needed compute pipelines once
	p_ok: bool
	m.p_rmsnorm,  p_ok = cvk.get_pipeline(ctx, "rmsnorm",         3, 2 * size_of(u32), true); if !p_ok do return m, false
	m.p_embed,    p_ok = cvk.get_pipeline(ctx, "embed_q6_k",      2, 2 * size_of(u32), true); if !p_ok do return m, false
	m.p_conv1d,   p_ok = cvk.get_pipeline(ctx, "deltanet_conv1d", 5, 4 * size_of(u32),  true); if !p_ok do return m, false
	m.p_deltanet, p_ok = cvk.get_pipeline(ctx, "deltanet_step",   10, 12 * size_of(u32), true); if !p_ok do return m, false
	m.p_qk_rope,  p_ok = cvk.get_pipeline(ctx, "qk_norm_rope",    8, 8 * size_of(u32), true); if !p_ok do return m, false
	m.p_kv_write, p_ok = cvk.get_pipeline(ctx, "kv_write",        4, 4 * size_of(u32), true); if !p_ok do return m, false
	m.p_attn,     p_ok = cvk.get_pipeline(ctx, "attn_decode",     5, 6 * size_of(u32), true); if !p_ok do return m, false
	m.p_swiglu,   p_ok = cvk.get_pipeline(ctx, "swiglu",          3, size_of(u32),     true); if !p_ok do return m, false

	// Use 768 MiB slabs so token_embd (~521 MiB) fits cleanly in a single slab
	m.weight_pool = cvk.slab_init(.VRAM_LOCAL, 768 * 1024 * 1024)
	m.state_pool = cvk.slab_init(.VRAM_LOCAL, 256 * 1024 * 1024)
	defer if !ok {
		qwen35_destroy(ctx, &m)
	}

	u_ok: bool
	m.token_embd, u_ok = upload_tensor_view(ctx, &m.weight_pool, g, "token_embd.weight")
	if !u_ok do return m, false
	m.vocab_size = m.token_embd.rows

	m.output_norm, u_ok = upload_raw_slice(ctx, &m.weight_pool, g, "output_norm.weight")
	if !u_ok do return m, false

	m.layers = make([]Qwen35_Layer, m.hp.block_count)

	kv_elem_bytes_per_tok := u64(m.hp.head_count_kv) * (
		u64(m.hp.key_length) * 2 if kv_use_f16 else u64(m.hp.key_length / 32) * 18
	)
	kv_cache_bytes := vk.DeviceSize(u64(max_ctx) * kv_elem_bytes_per_tok)
	conv_channels := u64(m.hp.ssm_group_count * m.hp.ssm_state_size * 2 + m.hp.ssm_inner_size) // 8192
	conv_state_bytes := vk.DeviceSize(u64(m.hp.ssm_conv_kernel - 1) * conv_channels * size_of(f32))
	rec_state_bytes := vk.DeviceSize(u64(m.hp.ssm_time_step_rank) * u64(m.hp.ssm_state_size) * u64(m.hp.ssm_state_size) * size_of(f32))

	for l in 0 ..< m.hp.block_count {
		lyr := &m.layers[l]
		lyr.is_full_attn = ((l + 1) % m.hp.full_attention_interval) == 0

		tn :: proc(l: int, s: string) -> string {
			return fmt.tprintf("blk.%d.%s", l, s)
		}

		lyr.attn_norm, u_ok = upload_raw_slice(ctx, &m.weight_pool, g, tn(l, "attn_norm.weight")); if !u_ok do return m, false
		lyr.post_norm, u_ok = upload_raw_slice(ctx, &m.weight_pool, g, tn(l, "post_attention_norm.weight")); if !u_ok do return m, false
		lyr.ffn_gate,  u_ok = upload_tensor_view(ctx, &m.weight_pool, g, tn(l, "ffn_gate.weight")); if !u_ok do return m, false
		lyr.ffn_up,    u_ok = upload_tensor_view(ctx, &m.weight_pool, g, tn(l, "ffn_up.weight")); if !u_ok do return m, false
		lyr.ffn_down,  u_ok = upload_tensor_view(ctx, &m.weight_pool, g, tn(l, "ffn_down.weight")); if !u_ok do return m, false

		if !lyr.is_full_attn {
			lyr.dn_qkv,      u_ok = upload_tensor_view(ctx, &m.weight_pool, g, tn(l, "attn_qkv.weight")); if !u_ok do return m, false
			lyr.dn_gate,     u_ok = upload_tensor_view(ctx, &m.weight_pool, g, tn(l, "attn_gate.weight")); if !u_ok do return m, false
			lyr.dn_alpha,    u_ok = upload_tensor_view(ctx, &m.weight_pool, g, tn(l, "ssm_alpha.weight")); if !u_ok do return m, false
			lyr.dn_beta,     u_ok = upload_tensor_view(ctx, &m.weight_pool, g, tn(l, "ssm_beta.weight")); if !u_ok do return m, false
			lyr.dn_conv1d,   u_ok = upload_raw_slice(ctx, &m.weight_pool, g, tn(l, "ssm_conv1d.weight")); if !u_ok do return m, false
			lyr.dn_ssm_a,    u_ok = upload_raw_slice(ctx, &m.weight_pool, g, tn(l, "ssm_a")); if !u_ok do return m, false
			lyr.dn_dt_bias,  u_ok = upload_raw_slice(ctx, &m.weight_pool, g, tn(l, "ssm_dt.bias")); if !u_ok do return m, false
			lyr.dn_ssm_norm, u_ok = upload_raw_slice(ctx, &m.weight_pool, g, tn(l, "ssm_norm.weight")); if !u_ok do return m, false
			lyr.dn_ssm_out,  u_ok = upload_tensor_view(ctx, &m.weight_pool, g, tn(l, "ssm_out.weight")); if !u_ok do return m, false

			lyr.dn_conv_st, u_ok = cvk.slab_alloc(ctx, &m.state_pool, conv_state_bytes); if !u_ok do return m, false
			lyr.dn_rec_st,  u_ok = cvk.slab_alloc(ctx, &m.state_pool, rec_state_bytes);  if !u_ok do return m, false
		} else {
			lyr.attn_q,      u_ok = upload_tensor_view(ctx, &m.weight_pool, g, tn(l, "attn_q.weight")); if !u_ok do return m, false
			lyr.attn_k,      u_ok = upload_tensor_view(ctx, &m.weight_pool, g, tn(l, "attn_k.weight")); if !u_ok do return m, false
			lyr.attn_v,      u_ok = upload_tensor_view(ctx, &m.weight_pool, g, tn(l, "attn_v.weight")); if !u_ok do return m, false
			lyr.attn_q_norm, u_ok = upload_raw_slice(ctx, &m.weight_pool, g, tn(l, "attn_q_norm.weight")); if !u_ok do return m, false
			lyr.attn_k_norm, u_ok = upload_raw_slice(ctx, &m.weight_pool, g, tn(l, "attn_k_norm.weight")); if !u_ok do return m, false
			lyr.attn_output, u_ok = upload_tensor_view(ctx, &m.weight_pool, g, tn(l, "attn_output.weight")); if !u_ok do return m, false

			lyr.k_cache, u_ok = cvk.slab_alloc(ctx, &m.state_pool, kv_cache_bytes); if !u_ok do return m, false
			lyr.v_cache, u_ok = cvk.slab_alloc(ctx, &m.state_pool, kv_cache_bytes); if !u_ok do return m, false
		}
	}

	// Allocate single-token activation scratch buffers
	d_model := u64(m.hp.embedding_length)
	d_ff := u64(m.hp.feed_forward_length)
	q_dim := u64(m.hp.head_count * m.hp.key_length)
	kv_dim := u64(m.hp.head_count_kv * m.hp.key_length)

	mk_f32 :: proc(ctx: ^cvk.Context, n: u64) -> (cvk.Buffer, bool) {
		return cvk.create_buffer(ctx, vk.DeviceSize(n * size_of(f32)), .VRAM_LOCAL)
	}
	m.x_buf,      u_ok = mk_f32(ctx, d_model);            if !u_ok do return m, false
	m.norm_buf,   u_ok = mk_f32(ctx, d_model);            if !u_ok do return m, false
	m.qkv_buf,    u_ok = mk_f32(ctx, conv_channels);      if !u_ok do return m, false
	m.qkv_conv,   u_ok = mk_f32(ctx, conv_channels);      if !u_ok do return m, false
	m.dn_z_buf,   u_ok = mk_f32(ctx, u64(m.hp.ssm_inner_size)); if !u_ok do return m, false
	m.dn_alpha_b, u_ok = mk_f32(ctx, u64(m.hp.ssm_time_step_rank)); if !u_ok do return m, false
	m.dn_beta_b,  u_ok = mk_f32(ctx, u64(m.hp.ssm_time_step_rank)); if !u_ok do return m, false
	m.dn_out_buf, u_ok = mk_f32(ctx, u64(m.hp.ssm_inner_size)); if !u_ok do return m, false
	m.qg_buf,     u_ok = mk_f32(ctx, 2 * q_dim);          if !u_ok do return m, false
	m.q_buf,      u_ok = mk_f32(ctx, q_dim);              if !u_ok do return m, false
	m.gate_buf,   u_ok = mk_f32(ctx, q_dim);              if !u_ok do return m, false
	m.k_buf,      u_ok = mk_f32(ctx, kv_dim);             if !u_ok do return m, false
	m.v_buf,      u_ok = mk_f32(ctx, kv_dim);             if !u_ok do return m, false
	m.attn_out,   u_ok = mk_f32(ctx, q_dim);              if !u_ok do return m, false
	m.ffn_g_buf,  u_ok = mk_f32(ctx, d_ff);               if !u_ok do return m, false
	m.ffn_u_buf,  u_ok = mk_f32(ctx, d_ff);               if !u_ok do return m, false
	m.ffn_a_buf,  u_ok = mk_f32(ctx, d_ff);               if !u_ok do return m, false
	m.logits_buf, u_ok = mk_f32(ctx, u64(m.vocab_size));  if !u_ok do return m, false
	m.logits_host = make([]f32, int(m.vocab_size))

	// Zero all persistent states (DeltaNet conv/recurrent + KV caches)
	if !qwen35_reset_state(ctx, &m) do return m, false

	load_ms := time.duration_milliseconds(time.since(t0))
	fmt.printf("[qwen35] Loaded %d layers into RX 5700 XT VRAM in %.0f ms (weights=%.1f MiB, state=%.1f MiB, kv=%s, ctx=%d)\n",
		m.hp.block_count, load_ms,
		f64(m.weight_pool.total_used) / (1024.0 * 1024.0),
		f64(m.state_pool.total_used) / (1024.0 * 1024.0),
		"F16" if kv_use_f16 else "Q4_0",
		max_ctx)
	return m, true
}

qwen35_destroy :: proc(ctx: ^cvk.Context, m: ^Qwen35_Model) {
	cvk.destroy_buffer(ctx, &m.x_buf)
	cvk.destroy_buffer(ctx, &m.norm_buf)
	cvk.destroy_buffer(ctx, &m.qkv_buf)
	cvk.destroy_buffer(ctx, &m.qkv_conv)
	cvk.destroy_buffer(ctx, &m.dn_z_buf)
	cvk.destroy_buffer(ctx, &m.dn_alpha_b)
	cvk.destroy_buffer(ctx, &m.dn_beta_b)
	cvk.destroy_buffer(ctx, &m.dn_out_buf)
	cvk.destroy_buffer(ctx, &m.qg_buf)
	cvk.destroy_buffer(ctx, &m.q_buf)
	cvk.destroy_buffer(ctx, &m.gate_buf)
	cvk.destroy_buffer(ctx, &m.k_buf)
	cvk.destroy_buffer(ctx, &m.v_buf)
	cvk.destroy_buffer(ctx, &m.attn_out)
	cvk.destroy_buffer(ctx, &m.ffn_g_buf)
	cvk.destroy_buffer(ctx, &m.ffn_u_buf)
	cvk.destroy_buffer(ctx, &m.ffn_a_buf)
	cvk.destroy_buffer(ctx, &m.logits_buf)
	delete(m.logits_host)
	delete(m.layers)
	cvk.slab_destroy(ctx, &m.state_pool)
	cvk.slab_destroy(ctx, &m.weight_pool)
}

qwen35_reset_state :: proc(ctx: ^cvk.Context, m: ^Qwen35_Model) -> bool {
	cmd, ok := cvk.begin_compute(ctx)
	if !ok do return false
	for &s in m.state_pool.slabs {
		vk.CmdFillBuffer(cmd, s.handle, 0, s.size, 0)
	}
	return cvk.end_and_submit_compute(ctx)
}

// Forward a single token at sequence position `pos`.
// If `compute_logits` is false (prompt prefill tokens before the last), skips final lm_head GEMV for speed!
qwen35_forward_token :: proc(
	ctx: ^cvk.Context,
	qb: ^quant.Quant_Backend,
	m: ^Qwen35_Model,
	token_id: u32,
	pos: u32,
	compute_logits: bool,
) -> bool {
	if pos >= m.max_ctx {
		fmt.eprintf("[qwen35 ERROR] Position %d exceeds max_ctx %d\n", pos, m.max_ctx)
		return false
	}

	cvk.reset_descriptor_pool(ctx)
	cmd, c_ok := cvk.begin_compute(ctx)
	if !c_ok do return false

	d_model := u32(m.hp.embedding_length)
	d_ff := u32(m.hp.feed_forward_length)
	n_heads := u32(m.hp.head_count)
	n_kv_heads := u32(m.hp.head_count_kv)
	head_dim := u32(m.hp.key_length)
	rope_dim := u32(m.hp.rope_dim_count)
	conv_ch := u32(m.hp.ssm_group_count * m.hp.ssm_state_size * 2 + m.hp.ssm_inner_size)

	x_sl      := cvk.buffer_full_slice(&m.x_buf)
	norm_sl   := cvk.buffer_full_slice(&m.norm_buf)
	qkv_sl    := cvk.buffer_full_slice(&m.qkv_buf)
	qkv_c_sl  := cvk.buffer_full_slice(&m.qkv_conv)
	dn_z_sl   := cvk.buffer_full_slice(&m.dn_z_buf)
	dn_a_sl   := cvk.buffer_full_slice(&m.dn_alpha_b)
	dn_b_sl   := cvk.buffer_full_slice(&m.dn_beta_b)
	dn_o_sl   := cvk.buffer_full_slice(&m.dn_out_buf)
	qg_sl     := cvk.buffer_full_slice(&m.qg_buf)
	q_sl      := cvk.buffer_full_slice(&m.q_buf)
	gate_sl   := cvk.buffer_full_slice(&m.gate_buf)
	k_sl      := cvk.buffer_full_slice(&m.k_buf)
	v_sl      := cvk.buffer_full_slice(&m.v_buf)
	attn_o_sl := cvk.buffer_full_slice(&m.attn_out)
	ffn_g_sl  := cvk.buffer_full_slice(&m.ffn_g_buf)
	ffn_u_sl  := cvk.buffer_full_slice(&m.ffn_u_buf)
	ffn_a_sl  := cvk.buffer_full_slice(&m.ffn_a_buf)
	logits_sl := cvk.buffer_full_slice(&m.logits_buf)

	// 1. Token embedding lookup (Q6_K -> x_buf)
	Embed_Push :: struct { token_id, dim: u32 }
	ep := Embed_Push{token_id = token_id, dim = d_model}
	emb_bufs := [2]cvk.Buffer_Slice{m.token_embd.slice, x_sl}
	if !cvk.cmd_dispatch(ctx, cmd, m.p_embed, emb_bufs[:], &ep, size_of(Embed_Push), d_model / 256) do return false
	cvk.cmd_compute_barrier(cmd)

	Rms_Push :: struct { dim: u32, eps: f32 }
	rms_pc := Rms_Push{dim = d_model, eps = m.hp.rms_eps}

	// 2. 32 transformer layers (3:1 Gated DeltaNet / Gated Full Attention)
	for l in 0 ..< len(m.layers) {
		lyr := &m.layers[l]

		// Pre-attention RMSNorm
		rn_bufs := [3]cvk.Buffer_Slice{x_sl, lyr.attn_norm, norm_sl}
		if !cvk.cmd_dispatch(ctx, cmd, m.p_rmsnorm, rn_bufs[:], &rms_pc, size_of(Rms_Push), 1) do return false
		cvk.cmd_compute_barrier(cmd)

		if !lyr.is_full_attn {
			// --- Gated DeltaNet ---
			if !quant.gpu_gemv(qb, ctx, cmd, lyr.dn_qkv,   norm_sl, qkv_sl,  1, 1.0, false) do return false
			if !quant.gpu_gemv(qb, ctx, cmd, lyr.dn_gate,  norm_sl, dn_z_sl, 1, 1.0, false) do return false
			if !quant.gpu_gemv(qb, ctx, cmd, lyr.dn_alpha, norm_sl, dn_a_sl, 1, 1.0, false) do return false
			if !quant.gpu_gemv(qb, ctx, cmd, lyr.dn_beta,  norm_sl, dn_b_sl, 1, 1.0, false) do return false
			cvk.cmd_compute_barrier(cmd)

			// Causal depthwise Conv1D (k=4) + SiLU
			Conv_Push :: struct { channels, batch_size, x_stride, save_ckpts: u32 }
			cp_dn := Conv_Push{channels = conv_ch, batch_size = 1, x_stride = conv_ch, save_ckpts = 0}
			conv_bufs := [5]cvk.Buffer_Slice{qkv_sl, lyr.dn_conv1d, lyr.dn_conv_st, qkv_c_sl, lyr.dn_conv_st}
			if !cvk.cmd_dispatch(ctx, cmd, m.p_conv1d, conv_bufs[:], &cp_dn, size_of(Conv_Push), (conv_ch + 255) / 256) do return false
			cvk.cmd_compute_barrier(cmd)

			// Fused DeltaNet recurrent step + Gated RMSNorm
			Delta_Push :: struct {
				n_qk, n_v, d_head, repeat_mode, gate_is_sigmoid, alpha_offset: u32,
				batch_size, z_stride, z_offset, ba_stride, save_ckpts: u32,
				eps: f32,
			}
			dp := Delta_Push {
				n_qk            = u32(m.hp.ssm_group_count),
				n_v             = u32(m.hp.ssm_time_step_rank),
				d_head          = u32(m.hp.ssm_state_size),
				repeat_mode     = m.repeat_mode,
				gate_is_sigmoid = 0,
				alpha_offset    = 0,
				batch_size      = 1,
				z_stride        = u32(m.hp.ssm_inner_size),
				z_offset        = 0,
				ba_stride       = u32(m.hp.ssm_time_step_rank),
				save_ckpts      = 0,
				eps             = m.hp.rms_eps,
			}
			dn_bufs := [10]cvk.Buffer_Slice {
				qkv_c_sl, dn_z_sl, dn_a_sl, dn_b_sl,
				lyr.dn_ssm_a, lyr.dn_dt_bias, lyr.dn_ssm_norm,
				lyr.dn_rec_st, dn_o_sl, lyr.dn_rec_st,
			}
			if !cvk.cmd_dispatch(ctx, cmd, m.p_deltanet, dn_bufs[:], &dp, size_of(Delta_Push), dp.n_v) do return false
			cvk.cmd_compute_barrier(cmd)

			// Output projection accumulated directly onto residual x_buf!
			if !quant.gpu_gemv(qb, ctx, cmd, lyr.dn_ssm_out, dn_o_sl, x_sl, 1, 1.0, true) do return false
			cvk.cmd_compute_barrier(cmd)
		} else {
			// --- Gated Full Attention ---
			if !quant.gpu_gemv(qb, ctx, cmd, lyr.attn_q, norm_sl, qg_sl, 1, 1.0, false) do return false
			if !quant.gpu_gemv(qb, ctx, cmd, lyr.attn_k, norm_sl, k_sl,  1, 1.0, false) do return false
			if !quant.gpu_gemv(qb, ctx, cmd, lyr.attn_v, norm_sl, v_sl,  1, 1.0, false) do return false
			cvk.cmd_compute_barrier(cmd)

			// Split Q+Gate, per-head QK RMSNorm, Partial NeoX RoPE (64 of 256 dims)
			Qk_Rope_Push :: struct { n_h, n_kv, head_dim, rope_dim, pos: u32, freq_base, eps: f32, mpos_base: u32 }
			qp := Qk_Rope_Push {
				n_h       = n_heads,
				n_kv      = n_kv_heads,
				head_dim  = head_dim,
				rope_dim  = rope_dim,
				pos       = pos,
				freq_base = m.hp.rope_freq_base,
				eps       = m.hp.rms_eps,
				mpos_base = MPOS_NONE, // 1-D positions; binding 7 is unused
			}
			qk_bufs := [8]cvk.Buffer_Slice{qg_sl, k_sl, lyr.attn_q_norm, lyr.attn_k_norm, q_sl, gate_sl, k_sl, k_sl}
			if !cvk.cmd_dispatch(ctx, cmd, m.p_qk_rope, qk_bufs[:], &qp, size_of(Qk_Rope_Push), n_heads + n_kv_heads) do return false
			cvk.cmd_compute_barrier(cmd)

			// Write K & V into cache at `pos`
			Kv_Write_Push :: struct { n_kv, head_dim, pos, use_f16: u32 }
			kwp := Kv_Write_Push{n_kv = n_kv_heads, head_dim = head_dim, pos = pos, use_f16 = 1 if m.kv_use_f16 else 0}
			kw_bufs := [4]cvk.Buffer_Slice{k_sl, v_sl, lyr.k_cache, lyr.v_cache}
			if !cvk.cmd_dispatch(ctx, cmd, m.p_kv_write, kw_bufs[:], &kwp, size_of(Kv_Write_Push), n_kv_heads * (head_dim / 32), 2, 1) do return false
			cvk.cmd_compute_barrier(cmd)

			// GQA Online-Softmax Attention + fused sigmoid(gate)
			Attn_Push :: struct { n_h, n_kv, head_dim, seq_len, use_f16: u32, scale: f32 }
			ap := Attn_Push {
				n_h      = n_heads,
				n_kv     = n_kv_heads,
				head_dim = head_dim,
				seq_len  = pos + 1,
				use_f16  = 1 if m.kv_use_f16 else 0,
				scale    = 1.0 / math.sqrt(f32(head_dim)),
			}
			at_bufs := [5]cvk.Buffer_Slice{q_sl, gate_sl, lyr.k_cache, lyr.v_cache, attn_o_sl}
			if !cvk.cmd_dispatch(ctx, cmd, m.p_attn, at_bufs[:], &ap, size_of(Attn_Push), n_heads) do return false
			cvk.cmd_compute_barrier(cmd)

			// Output projection accumulated directly onto residual x_buf!
			if !quant.gpu_gemv(qb, ctx, cmd, lyr.attn_output, attn_o_sl, x_sl, 1, 1.0, true) do return false
			cvk.cmd_compute_barrier(cmd)
		}

		// --- SwiGLU FFN ---
		pn_bufs := [3]cvk.Buffer_Slice{x_sl, lyr.post_norm, norm_sl}
		if !cvk.cmd_dispatch(ctx, cmd, m.p_rmsnorm, pn_bufs[:], &rms_pc, size_of(Rms_Push), 1) do return false
		cvk.cmd_compute_barrier(cmd)

		if !quant.gpu_gemv(qb, ctx, cmd, lyr.ffn_gate, norm_sl, ffn_g_sl, 1, 1.0, false) do return false
		if !quant.gpu_gemv(qb, ctx, cmd, lyr.ffn_up,   norm_sl, ffn_u_sl, 1, 1.0, false) do return false
		cvk.cmd_compute_barrier(cmd)

		n_ff := d_ff
		sw_bufs := [3]cvk.Buffer_Slice{ffn_g_sl, ffn_u_sl, ffn_a_sl}
		if !cvk.cmd_dispatch(ctx, cmd, m.p_swiglu, sw_bufs[:], &n_ff, size_of(u32), (d_ff + 255) / 256) do return false
		cvk.cmd_compute_barrier(cmd)

		if !quant.gpu_gemv(qb, ctx, cmd, lyr.ffn_down, ffn_a_sl, x_sl, 1, 1.0, true) do return false
		cvk.cmd_compute_barrier(cmd)
	}

	// 3. Final RMSNorm + tied lm_head (only when logits are needed!)
	if compute_logits {
		on_bufs := [3]cvk.Buffer_Slice{x_sl, m.output_norm, norm_sl}
		if !cvk.cmd_dispatch(ctx, cmd, m.p_rmsnorm, on_bufs[:], &rms_pc, size_of(Rms_Push), 1) do return false
		cvk.cmd_compute_barrier(cmd)

		if !quant.gpu_gemv(qb, ctx, cmd, m.token_embd, norm_sl, logits_sl, 1, 1.0, false) do return false
	}

	if !cvk.end_and_submit_compute(ctx) do return false

	if compute_logits {
		if !cvk.download_bytes(ctx, logits_sl, raw_data(m.logits_host), vk.DeviceSize(m.vocab_size * size_of(f32))) {
			return false
		}
	}
	return true
}
