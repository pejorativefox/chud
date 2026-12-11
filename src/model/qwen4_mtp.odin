package chud_model

import "core:fmt"
import "core:math"
import "core:mem"
import "core:os"
import "core:strconv"
import "core:time"
import vk "vendor:vulkan"

import "../cpu"
import "../gguf"
import "../quant"
import cvk "../vk"

MTP_MAX_DRAFT     :: 4
MTP_PREFILL_CHUNK :: 256

MTP_Stats :: struct {
	steps:          u64,
	total_drafted:  u64,
	total_accepted: u64,
	draft_us:       f64,
	verify_us:      f64,
	rollback_us:    f64,
	catchup_us:     f64,
}

MTP_Step_Result :: struct {
	// Committed tokens (cur_tok + accepted drafts, count = n_accepted + 1)
	committed:    [MTP_MAX_DRAFT + 1]u32,
	n_committed:  int,
	n_accepted:   int, // accepted drafts (0..actual_k)
	n_drafted:    int,
	next_cur_tok: u32, // bonus / correction token for next step (not yet fed into trunk)
}

qwen4_mtp_load_head :: proc(
	ctx: ^cvk.Context,
	g: ^gguf.GGUF_File,
	m: ^Qwen4_Model,
	kv_cache_bytes: vk.DeviceSize,
	idx_ring_bytes: vk.DeviceSize,
	idx_pool_bytes: vk.DeviceSize,
) -> bool {
	il := m.n_layers // 40
	tn :: proc(l: int, s: string) -> string {
		return fmt.tprintf("blk.%d.%s", l, s)
	}

	u_ok: bool
	m.mtp_eh_proj,      u_ok = q4_upload_tv(ctx,  &m.weight_pool, g, tn(il, "nextn.eh_proj.weight"));      if !u_ok do return false
	m.mtp_enorm,        u_ok = q4_upload_raw(ctx, &m.weight_pool, g, tn(il, "nextn.enorm.weight"));        if !u_ok do return false
	m.mtp_hnorm,        u_ok = q4_upload_raw(ctx, &m.weight_pool, g, tn(il, "nextn.hnorm.weight"));        if !u_ok do return false
	m.mtp_hc_head_norm, u_ok = q4_upload_raw(ctx, &m.weight_pool, g, tn(il, "nextn.hc_head_norm.weight")); if !u_ok do return false
	m.mtp_hc_head_down, u_ok = q4_upload_tv(ctx,  &m.weight_pool, g, tn(il, "nextn.hc_head_down.weight")); if !u_ok do return false
	m.mtp_hc_head_up,   u_ok = q4_upload_tv(ctx,  &m.weight_pool, g, tn(il, "nextn.hc_head_up.weight"));   if !u_ok do return false

	lyr := &m.mtp_layer
	lyr.is_recurrent = false
	lyr.has_ple = false

	// Hyper-Connections
	lyr.hc_attn_norm,     u_ok = q4_upload_raw(ctx, &m.weight_pool, g, tn(il, "hc_attn_norm.weight"));        if !u_ok do return false
	lyr.hc_attn_down_inj, u_ok = q4_upload_tv(ctx,  &m.weight_pool, g, tn(il, "hc_attn_down_inject.weight")); if !u_ok do return false
	lyr.hc_attn_up,       u_ok = q4_upload_tv(ctx,  &m.weight_pool, g, tn(il, "hc_attn_up.weight"));          if !u_ok do return false
	lyr.hc_ffn_norm,      u_ok = q4_upload_raw(ctx, &m.weight_pool, g, tn(il, "hc_ffn_norm.weight"));         if !u_ok do return false
	lyr.hc_ffn_down_inj,  u_ok = q4_upload_tv(ctx,  &m.weight_pool, g, tn(il, "hc_ffn_down_inject.weight"));  if !u_ok do return false
	lyr.hc_ffn_up,        u_ok = q4_upload_tv(ctx,  &m.weight_pool, g, tn(il, "hc_ffn_up.weight"));           if !u_ok do return false

	// QSA Full Attention + Block Indexer
	lyr.attn_q,      u_ok = q4_upload_tv(ctx,  &m.weight_pool, g, tn(il, "attn_q.weight"));      if !u_ok do return false
	lyr.attn_k,      u_ok = q4_upload_tv(ctx,  &m.weight_pool, g, tn(il, "attn_k.weight"));      if !u_ok do return false
	lyr.attn_v,      u_ok = q4_upload_tv(ctx,  &m.weight_pool, g, tn(il, "attn_v.weight"));      if !u_ok do return false
	lyr.attn_q_norm, u_ok = q4_upload_raw(ctx, &m.weight_pool, g, tn(il, "attn_q_norm.weight")); if !u_ok do return false
	lyr.attn_k_norm, u_ok = q4_upload_raw(ctx, &m.weight_pool, g, tn(il, "attn_k_norm.weight")); if !u_ok do return false
	lyr.attn_output, u_ok = q4_upload_tv(ctx,  &m.weight_pool, g, tn(il, "attn_output.weight")); if !u_ok do return false

	lyr.idx_q_proj,  u_ok = q4_upload_tv(ctx,  &m.weight_pool, g, tn(il, "indexer.q_proj.weight")); if !u_ok do return false
	lyr.idx_k_proj,  u_ok = q4_upload_tv(ctx,  &m.weight_pool, g, tn(il, "indexer.k_proj.weight")); if !u_ok do return false
	lyr.idx_q_norm,  u_ok = q4_upload_raw(ctx, &m.weight_pool, g, tn(il, "indexer.q_norm.weight")); if !u_ok do return false
	lyr.idx_k_norm,  u_ok = q4_upload_raw(ctx, &m.weight_pool, g, tn(il, "indexer.k_norm.weight")); if !u_ok do return false

	lyr.k_cache,        u_ok = cvk.slab_alloc(ctx, &m.state_pool, kv_cache_bytes); if !u_ok do return false
	lyr.v_cache,        u_ok = cvk.slab_alloc(ctx, &m.state_pool, kv_cache_bytes); if !u_ok do return false
	lyr.idx_raw_ring,   u_ok = cvk.slab_alloc(ctx, &m.state_pool, idx_ring_bytes); if !u_ok do return false
	lyr.idx_pool_cache, u_ok = cvk.slab_alloc(ctx, &m.state_pool, idx_pool_bytes); if !u_ok do return false

	// MoE Router + Shared Expert (VRAM) + Routed Experts (RAM mmap)
	lyr.router_w,       u_ok = q4_upload_tv(ctx, &m.weight_pool, g, tn(il, "ffn_gate_inp.weight"));       if !u_ok do return false
	lyr.shexp_gate_inp, u_ok = q4_upload_tv(ctx, &m.weight_pool, g, tn(il, "ffn_gate_inp_shexp.weight")); if !u_ok do return false
	lyr.shexp_gate,     u_ok = q4_upload_tv(ctx, &m.weight_pool, g, tn(il, "ffn_gate_shexp.weight"));     if !u_ok do return false
	lyr.shexp_up,       u_ok = q4_upload_tv(ctx, &m.weight_pool, g, tn(il, "ffn_up_shexp.weight"));       if !u_ok do return false
	lyr.shexp_down,     u_ok = q4_upload_tv(ctx, &m.weight_pool, g, tn(il, "ffn_down_shexp.weight"));     if !u_ok do return false

	g_ti, g_ok := gguf.get_tensor(g, tn(il, "ffn_gate_exps.weight")); if !g_ok do return false
	u_ti, up_ok := gguf.get_tensor(g, tn(il, "ffn_up_exps.weight"));  if !up_ok do return false
	d_ti, d_ok := gguf.get_tensor(g, tn(il, "ffn_down_exps.weight")); if !d_ok do return false

	n_exp := m.hp.expert_count
	eg_bytes := g_ti.byte_size / u64(n_exp)
	eu_bytes := u_ti.byte_size / u64(n_exp)
	ed_bytes := d_ti.byte_size / u64(n_exp)

	// Dedicated 128 MiB VRAM LRU cache for blk.40 (~75 Q4_K slots for 1 layer -> ~90% GPU hit rate without shrinking trunk cache!)
	mtp_mc_ok: bool
	m.mtp_moe_cache, mtp_mc_ok = moe_cache_init(
		ctx, 128,
		u32(m.hp.embedding_length), u32(m.hp.expert_ff_length),
		eg_bytes, eu_bytes, ed_bytes,
		promote_threshold = 1,
		max_prefill_tokens = MTP_PREFILL_CHUNK,
	)
	if !mtp_mc_ok do return false

	lyr.ram_experts = make([]Expert_RAM_Desc, n_exp)
	for e in 0 ..< n_exp {
		lyr.ram_experts[e] = Expert_RAM_Desc {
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

	// Allocate MTP scratch VRAM & host buffers
	d_model := u64(m.hp.embedding_length)
	hc_dim  := u64(m.hc_count) * d_model
	mk_f32 :: proc(ctx: ^cvk.Context, n: u64) -> (cvk.Buffer, bool) {
		return cvk.create_buffer(ctx, vk.DeviceSize(n * size_of(f32)), .VRAM_LOCAL)
	}
	m.mtp_emb_buf,           u_ok = mk_f32(ctx, u64(MTP_PREFILL_CHUNK) * d_model);            if !u_ok do return false
	m.mtp_h_in_buf,          u_ok = mk_f32(ctx, u64(MTP_PREFILL_CHUNK) * hc_dim);             if !u_ok do return false
	m.mtp_pending_h_buf,     u_ok = mk_f32(ctx, hc_dim);                                      if !u_ok do return false
	m.mtp_draft_h_buf,       u_ok = mk_f32(ctx, hc_dim);                                      if !u_ok do return false
	m.mtp_eh_buf,            u_ok = mk_f32(ctx, u64(MTP_PREFILL_CHUNK) * u64(m.hc_count) * 2 * d_model); if !u_ok do return false
	m.mtp_res_hc_buf,        u_ok = mk_f32(ctx, u64(MTP_PREFILL_CHUNK) * hc_dim);             if !u_ok do return false
	m.mtp_ring_save_buf,     u_ok = cvk.create_buffer(ctx, idx_ring_bytes, .VRAM_LOCAL);      if !u_ok do return false
	m.mtp_verify_logits_buf, u_ok = mk_f32(ctx, u64(MTP_MAX_DRAFT + 1) * u64(m.vocab_size));  if !u_ok do return false

	m.mtp_verify_logits_host = make([]f32, (MTP_MAX_DRAFT + 1) * int(m.vocab_size))
	m.mtp_emb_host           = make([]f32, MTP_PREFILL_CHUNK * int(d_model))
	return true
}

qwen4_mtp_destroy :: proc(ctx: ^cvk.Context, m: ^Qwen4_Model) {
	if m.mtp_moe_cache.num_slots > 0 {
		moe_cache_destroy(ctx, &m.mtp_moe_cache)
	}
	cvk.destroy_buffer(ctx, &m.mtp_emb_buf)
	cvk.destroy_buffer(ctx, &m.mtp_h_in_buf)
	cvk.destroy_buffer(ctx, &m.mtp_pending_h_buf)
	cvk.destroy_buffer(ctx, &m.mtp_draft_h_buf)
	cvk.destroy_buffer(ctx, &m.mtp_eh_buf)
	cvk.destroy_buffer(ctx, &m.mtp_res_hc_buf)
	cvk.destroy_buffer(ctx, &m.mtp_ring_save_buf)
	cvk.destroy_buffer(ctx, &m.mtp_verify_logits_buf)
	delete(m.mtp_layer.ram_experts)
	delete(m.mtp_layer.cpu_ram_experts)
	delete(m.mtp_verify_logits_host)
	delete(m.mtp_emb_host)
}

@(private)
cmd_hc_combine_into :: proc(
	ctx: ^cvk.Context,
	cmd: vk.CommandBuffer,
	m: ^Qwen4_Model,
	res_sl: cvk.Buffer_Slice,
	block_sl: cvk.Buffer_Slice,
	extra_sl: cvk.Buffer_Slice,
	extra_scale: f32,
	batch_b: u32,
) -> bool {
	d_model := u32(m.hp.embedding_length)
	Comb_Push :: struct { stream_dim, hc, inj_off, inj_stride: u32, extra_scale: f32 }
	cp := Comb_Push {
		stream_dim  = d_model,
		hc          = m.hc_count,
		inj_off     = 0 if m.hc_split_inj else m.hc_low_rank,
		inj_stride  = m.hc_count if m.hc_split_inj else (m.hc_low_rank + m.hc_count),
		extra_scale = extra_scale,
	}
	bufs := [4]cvk.Buffer_Slice {
		res_sl,
		block_sl,
		extra_sl,
		cvk.buffer_full_slice(&m.hc_lo_inj_buf),
	}
	if !cvk.cmd_dispatch(ctx, cmd, m.p_hc_combine, bufs[:], &cp, size_of(Comb_Push), (d_model / 4 + 255) / 256, batch_b, 1) do return false
	cvk.cmd_compute_barrier(cmd)
	return true
}

@(private)
reduce_argmax_readback :: proc(mapped: rawptr, batch_idx: int) -> u32 {
	Pair :: struct { val_bits: u32, idx: u32 }
	pairs := (cast([^]Pair)mapped)[batch_idx * 256 : (batch_idx + 1) * 256]
	best_v := transmute(f32)pairs[0].val_bits
	best_i := pairs[0].idx
	for i in 1 ..< 256 {
		v := transmute(f32)pairs[i].val_bits
		idx := pairs[i].idx
		if v > best_v || (v == best_v && idx < best_i) {
			best_v = v
			best_i = idx
		}
	}
	return best_i
}

// Run blk.40 MTP layer on `tokens` (len <= MTP_PREFILL_CHUNK) at `start_pos`,
// using hidden state `h_in_sl` ([len(tokens), 8192] in VRAM).
// Leaves blk.40 output residual in `m.mtp_res_hc_buf` (never touches trunk `m.res_hc_buf`!).
// If `compute_logits` is true (B==1 draft), computes nextn.hc_head_mix + output_w -> `m.logits_host`
// (or directly into `out_argmax` via GPU argmax when `greedy_argmax` is true).
@(private)
mtp_effective_draft_vocab :: proc(m: ^Qwen4_Model) -> u32 {
	if m.mtp_draft_vocab == 0 {
		dv: u32 = 65536
		if env, found := os.lookup_env("CHUD_MTP_DRAFT_VOCAB", context.temp_allocator); found {
			if v, ok := strconv.parse_int(env); ok {
				if v <= 0 {
					dv = m.vocab_size
				} else {
					dv = u32((v + 127) & ~int(127))
				}
				fmt.printf("[mtp] draft_vocab = %d (CHUD_MTP_DRAFT_VOCAB)\n", min(dv, m.vocab_size))
			}
		}
		if dv == 0 || dv > m.vocab_size do dv = m.vocab_size
		m.mtp_draft_vocab = dv
	}
	return m.mtp_draft_vocab
}

@(private)
qwen4_mtp_forward_block :: proc(
	ctx: ^cvk.Context,
	qb: ^quant.Quant_Backend,
	pool: ^cpu.Thread_Pool,
	m: ^Qwen4_Model,
	tokens: []u32,
	start_pos: u32,
	h_in_sl: cvk.Buffer_Slice,
	compute_logits: bool,
	save_ring_after := false,
	copy_h_to_draft := false,
	greedy_argmax := false,
	out_argmax: ^u32 = nil,
	topk_sampler: ^Sampler = nil,
	out_dist: ^Sampler_Dist = nil,
	pen_extra_toks: []u32 = nil,
) -> bool {
	batch_b := len(tokens)
	assert(batch_b >= 1 && batch_b <= MTP_PREFILL_CHUNK)
	bu := u32(batch_b)
	d_model := u32(m.hp.embedding_length)
	hc_dim := m.hc_count * d_model
	n_heads := u32(m.hp.head_count)
	n_kv_heads := u32(m.hp.head_count_kv)
	head_dim := u32(m.hp.key_length)
	rope_dim := u32(m.hp.rope_dim_count)
	idx_dim := u32(max(m.hp.indexer_key_length, 128))
	n_idx_h := u32(max(m.hp.indexer_head_count, 4))
	lyr := &m.mtp_layer

	// 1. Dequant token embeddings for `tokens` -> ReBAR
	cvk.reset_rebar_ring(ctx)
	for b in 0 ..< batch_b {
		qwen4_embed_row(m, tokens[b], m.mtp_emb_host[b * int(d_model) : (b + 1) * int(d_model)])
	}
	mpos_fill(m, tokens, int(start_pos))
	mpos_sl := cvk.buffer_full_slice(&m.mtp_mpos_buf)
	emb_rebar := cvk.rebar_write(ctx, raw_data(m.mtp_emb_host), vk.DeviceSize(bu * d_model * size_of(f32)))

	mtp_res_sl := cvk.buffer_full_slice(&m.mtp_res_hc_buf)
	eh_sl      := cvk.buffer_full_slice(&m.mtp_eh_buf)
	cur_sl     := cvk.buffer_full_slice(&m.cur_buf)
	blk_o_sl   := cvk.buffer_full_slice(&m.block_out_buf)
	qg_sl      := cvk.buffer_full_slice(&m.qg_buf)
	q_sl       := cvk.buffer_full_slice(&m.q_buf)
	gate_sl    := cvk.buffer_full_slice(&m.gate_buf)
	k_sl       := cvk.buffer_full_slice(&m.k_buf)
	v_sl       := cvk.buffer_full_slice(&m.v_buf)
	attn_o_sl  := cvk.buffer_full_slice(&m.attn_out_buf)
	idx_q_sl   := cvk.buffer_full_slice(&m.idx_q_buf)
	idx_kr_sl  := cvk.buffer_full_slice(&m.idx_k_raw_buf)
	idx_sc_sl  := cvk.buffer_full_slice(&m.idx_scores_buf)
	rtr_sl     := cvk.buffer_full_slice(&m.router_logits_buf)
	shg_sl     := cvk.buffer_full_slice(&m.shexp_gate_buf)
	logits_sl  := cvk.buffer_full_slice(&m.logits_buf)

	cvk.reset_descriptor_pool(ctx)
	cmd, c_ok := cvk.begin_compute(ctx)
	if !c_ok do return false
	mpos_base := cmd_mpos_upload(ctx, cmd, m, int(start_pos), batch_b, &m.mtp_mpos_buf) // read after the fuse barrier

	// 2. Fuse [enorm(e) ; hnorm(h)_s] -> eh_proj -> mtp_res_hc_buf[B, 8192]
	Mtp_Fuse_Push :: struct { d_model, hc: u32, eps: f32 }
	fp := Mtp_Fuse_Push{d_model = d_model, hc = m.hc_count, eps = m.hp.rms_eps}
	fuse_bufs := [5]cvk.Buffer_Slice{emb_rebar, h_in_sl, m.mtp_enorm, m.mtp_hnorm, eh_sl}
	if !cvk.cmd_dispatch(ctx, cmd, m.p_mtp_fuse, fuse_bufs[:], &fp, size_of(Mtp_Fuse_Push), bu, 1, 1) do return false
	cvk.cmd_compute_barrier(cmd)

	if !quant.gpu_gemv(qb, ctx, cmd, m.mtp_eh_proj, eh_sl, mtp_res_sl, bu * m.hc_count, 1.0, false) do return false
	cvk.cmd_compute_barrier(cmd)

	// 3. Pre-Attention HC Mix -> cur_buf
	if !cmd_hc_mix_batch(ctx, qb, cmd, m, mtp_res_sl, lyr.hc_attn_norm, lyr.hc_attn_down_inj, lyr.hc_attn_up, bu, lyr.hc_attn_inj) do return false

	// 4. QSA Attention (identical to trunk QSA layers, with pure-GPU sparse Top-K!)
	seq_len_b0 := start_pos + 1
	n_pool_b0  := seq_len_b0 / 4
	n_pool_max := (start_pos + bu) / 4
	top_pools  := m.idx_top_k / 4
	use_sparse := (n_pool_b0 > top_pools)

	if !quant.gpu_gemv(qb, ctx, cmd, lyr.idx_k_proj, cur_sl, idx_kr_sl, bu, 1.0, false) do return false
	if !quant.gpu_gemv(qb, ctx, cmd, lyr.attn_q,     cur_sl, qg_sl,     bu, 1.0, false) do return false
	if !quant.gpu_gemv(qb, ctx, cmd, lyr.attn_k,     cur_sl, k_sl,      bu, 1.0, false) do return false
	if !quant.gpu_gemv(qb, ctx, cmd, lyr.attn_v,     cur_sl, v_sl,      bu, 1.0, false) do return false
	if use_sparse {
		if !quant.gpu_gemv(qb, ctx, cmd, lyr.idx_q_proj, cur_sl, idx_q_sl, bu, 1.0, false) do return false
	}
	cvk.cmd_compute_barrier(cmd)

	Qsa_Pool_Push :: struct { idx_dim, rope_dim, pos, batch_size, save_ckpts: u32, freq_base, eps: f32, mpos_base: u32 }
	pp := Qsa_Pool_Push{idx_dim = idx_dim, rope_dim = rope_dim, pos = start_pos, batch_size = bu, save_ckpts = 0, freq_base = m.hp.rope_freq_base, eps = m.hp.rms_eps, mpos_base = mpos_base}
	pool_bufs := [6]cvk.Buffer_Slice{idx_kr_sl, lyr.idx_k_norm, lyr.idx_raw_ring, lyr.idx_pool_cache, lyr.idx_raw_ring, mpos_sl}
	if !cvk.cmd_dispatch(ctx, cmd, m.p_qsa_pool, pool_bufs[:], &pp, size_of(Qsa_Pool_Push), 1) do return false

	Qk_Rope_Push :: struct { n_h, n_kv, head_dim, rope_dim, pos: u32, freq_base, eps: f32, mpos_base: u32 }
	qp := Qk_Rope_Push{n_h = n_heads, n_kv = n_kv_heads, head_dim = head_dim, rope_dim = rope_dim, pos = start_pos, freq_base = m.hp.rope_freq_base, eps = m.hp.rms_eps, mpos_base = mpos_base}
	qk_bufs := [8]cvk.Buffer_Slice{qg_sl, k_sl, lyr.attn_q_norm, lyr.attn_k_norm, q_sl, gate_sl, k_sl, mpos_sl}
	if !cvk.cmd_dispatch(ctx, cmd, m.p_qk_rope, qk_bufs[:], &qp, size_of(Qk_Rope_Push), n_heads + n_kv_heads, bu, 1) do return false

	if use_sparse {
		Qsa_Q_Push :: struct { idx_dim, rope_dim, pos: u32, freq_base, eps: f32, mpos_base: u32 }
		iqp := Qsa_Q_Push{idx_dim = idx_dim, rope_dim = rope_dim, pos = start_pos, freq_base = m.hp.rope_freq_base, eps = m.hp.rms_eps, mpos_base = mpos_base}
		iq_bufs := [3]cvk.Buffer_Slice{idx_q_sl, lyr.idx_q_norm, mpos_sl}
		if !cvk.cmd_dispatch(ctx, cmd, m.p_qsa_qnorm, iq_bufs[:], &iqp, size_of(Qsa_Q_Push), n_idx_h, bu, 1) do return false
	}
	cvk.cmd_compute_barrier(cmd)

	Kv_Write_Push :: struct { n_kv, head_dim, pos, use_f16: u32 }
	kwp := Kv_Write_Push{n_kv = n_kv_heads, head_dim = head_dim, pos = start_pos, use_f16 = 1 if m.kv_use_f16 else 0}
	kw_bufs := [4]cvk.Buffer_Slice{k_sl, v_sl, lyr.k_cache, lyr.v_cache}
	if !cvk.cmd_dispatch(ctx, cmd, m.p_kv_write, kw_bufs[:], &kwp, size_of(Kv_Write_Push), n_kv_heads * (head_dim / 32), 2, bu) do return false

	sel_sl := idx_sc_sl
	n_steps := seq_len_b0

	if use_sparse {
		sel_stride := m.idx_top_k + 8
		sel_buf_sl := cvk.buffer_full_slice(&m.sel_tokens_buf)
		idx_sc_cap := u32(m.idx_scores_buf.size / size_of(f32))
		sub_max := max(u32(1), idx_sc_cap / max(n_pool_max, u32(1)))
		idx_q_tok_bytes := vk.DeviceSize(n_idx_h * idx_dim * size_of(f32))

		Qsa_Idx_Push :: struct { n_pool, idx_dim, batch_size: u32, scale: f32 }
		Qsa_Topk_Push :: struct { start_pos, n_pool_max, top_pools, sel_stride, out_b_off: u32 }

		b_off: u32 = 0
		for b_off < bu {
			sub_b := min(sub_max, bu - b_off)
			sub_q_sl := cvk.buffer_sub_slice(&m.idx_q_buf, vk.DeviceSize(b_off) * idx_q_tok_bytes, vk.DeviceSize(sub_b) * idx_q_tok_bytes)
			ip := Qsa_Idx_Push{n_pool = n_pool_max, idx_dim = idx_dim, batch_size = sub_b, scale = 1.0 / math.sqrt(f32(idx_dim))}
			ix_bufs := [3]cvk.Buffer_Slice{sub_q_sl, lyr.idx_pool_cache, idx_sc_sl}
			if !cvk.cmd_dispatch(ctx, cmd, m.p_qsa_index, ix_bufs[:], &ip, size_of(Qsa_Idx_Push), (n_pool_max + 3) / 4, (sub_b + 3) / 4, 1) do return false
			cvk.cmd_compute_barrier(cmd)

			tkp := Qsa_Topk_Push{start_pos = start_pos, n_pool_max = n_pool_max, top_pools = top_pools, sel_stride = sel_stride, out_b_off = b_off}
			tk_bufs := [2]cvk.Buffer_Slice{idx_sc_sl, sel_buf_sl}
			if !cvk.cmd_dispatch(ctx, cmd, m.p_qsa_topk, tk_bufs[:], &tkp, size_of(Qsa_Topk_Push), sub_b, 1, 1) do return false
			cvk.cmd_compute_barrier(cmd)
			b_off += sub_b
		}
		sel_sl = sel_buf_sl
		n_steps = sel_stride
	} else {
		cvk.cmd_compute_barrier(cmd)
	}

	split_sl := cvk.buffer_full_slice(&m.qsa_split_buf)
	n_splits: u32 = 1
	if batch_b <= MTP_MAX_DRAFT + 1 && head_dim == 256 {
		eff_steps := m.idx_top_k if use_sparse else seq_len_b0
		if eff_steps >= 512 {
			n_splits = 32 if batch_b == 1 else 16
		} else if eff_steps >= 128 {
			n_splits = 16 if batch_b == 1 else 8
		}
	}
	if !use_sparse && batch_b >= 8 && head_dim == 256 && (n_heads / n_kv_heads) <= 8 {
		Qsa_Prefill_Push :: struct { n_h, n_kv, start_pos, batch_size, use_f16: u32, scale: f32 }
		pfp := Qsa_Prefill_Push {
			n_h = n_heads, n_kv = n_kv_heads, start_pos = start_pos, batch_size = bu,
			use_f16 = 1 if m.kv_use_f16 else 0, scale = 1.0 / math.sqrt(f32(head_dim)),
		}
		pf_bufs := [5]cvk.Buffer_Slice{q_sl, gate_sl, lyr.k_cache, lyr.v_cache, attn_o_sl}
		if !cvk.cmd_dispatch(ctx, cmd, m.p_qsa_prefill, pf_bufs[:], &pfp, size_of(Qsa_Prefill_Push), n_kv_heads, (bu + 3) / 4, 1) do return false
		cvk.cmd_compute_barrier(cmd)
	} else {
		Qsa_Split_Push :: struct { n_h, n_kv, head_dim, n_steps, use_f16, use_sparse, n_splits: u32, scale: f32 }
		sp := Qsa_Split_Push {
			n_h = n_heads, n_kv = n_kv_heads, head_dim = head_dim, n_steps = n_steps,
			use_f16 = 1 if m.kv_use_f16 else 0, use_sparse = 1 if use_sparse else 0,
			n_splits = n_splits, scale = 1.0 / math.sqrt(f32(head_dim)),
		}
		at_bufs := [7]cvk.Buffer_Slice{q_sl, gate_sl, lyr.k_cache, lyr.v_cache, sel_sl, attn_o_sl, split_sl}
		if !cvk.cmd_dispatch(ctx, cmd, m.p_qsa_split, at_bufs[:], &sp, size_of(Qsa_Split_Push), n_kv_heads, n_splits, bu) do return false
		cvk.cmd_compute_barrier(cmd)
		if n_splits > 1 {
			Qsa_Red_Push :: struct { n_h, n_splits: u32 }
			rp := Qsa_Red_Push{n_h = n_heads, n_splits = n_splits}
			rd_bufs := [3]cvk.Buffer_Slice{split_sl, gate_sl, attn_o_sl}
			if !cvk.cmd_dispatch(ctx, cmd, m.p_qsa_reduce, rd_bufs[:], &rp, size_of(Qsa_Red_Push), n_heads, bu, 1) do return false
			cvk.cmd_compute_barrier(cmd)
		}
	}

	if !quant.gpu_gemv(qb, ctx, cmd, lyr.attn_output, attn_o_sl, blk_o_sl, bu, 1.0, false) do return false
	cvk.cmd_compute_barrier(cmd)

	// 5. Post-Attention HC Combine + Pre-FFN HC Mix + MoE Router
	if !cmd_hc_combine_into(ctx, cmd, m, mtp_res_sl, blk_o_sl, blk_o_sl, 0.0, bu) do return false
	if !cmd_hc_mix_batch(ctx, qb, cmd, m, mtp_res_sl, lyr.hc_ffn_norm, lyr.hc_ffn_down_inj, lyr.hc_ffn_up, bu, lyr.hc_ffn_inj) do return false
	if !quant.gpu_gemv(qb, ctx, cmd, lyr.router_w,       cur_sl, rtr_sl, bu, 1.0, false) do return false
	if !quant.gpu_gemv(qb, ctx, cmd, lyr.shexp_gate_inp, cur_sl, shg_sl, bu, 1.0, false) do return false
	cvk.cmd_compute_barrier(cmd)

	RB_CUR_OFF :: vk.DeviceSize(0)
	RB_RTR_OFF := vk.DeviceSize(bu * d_model * size_of(f32))
	RB_SHG_OFF := RB_RTR_OFF + vk.DeviceSize(bu * u32(m.hp.expert_count) * size_of(f32))
	c_cur := vk.BufferCopy{srcOffset = 0, dstOffset = RB_CUR_OFF, size = vk.DeviceSize(bu * d_model * size_of(f32))}
	c_rtr := vk.BufferCopy{srcOffset = 0, dstOffset = RB_RTR_OFF, size = vk.DeviceSize(bu * u32(m.hp.expert_count) * size_of(f32))}
	c_shg := vk.BufferCopy{srcOffset = 0, dstOffset = RB_SHG_OFF, size = vk.DeviceSize(bu * size_of(f32))}
	vk.CmdCopyBuffer(cmd, m.cur_buf.handle, ctx.readback_buf.handle, 1, &c_cur)
	vk.CmdCopyBuffer(cmd, m.router_logits_buf.handle, ctx.readback_buf.handle, 1, &c_rtr)
	vk.CmdCopyBuffer(cmd, m.shexp_gate_buf.handle, ctx.readback_buf.handle, 1, &c_shg)
	if !cvk.end_and_submit_compute(ctx) do return false

	rb_base := uintptr(ctx.readback_buf.mapped)
	cur_rb := (cast([^]f32)(rb_base + uintptr(RB_CUR_OFF)))[:int(bu * d_model)]
	rtr_rb := (cast([^]f32)(rb_base + uintptr(RB_RTR_OFF)))[:batch_b * m.hp.expert_count]

	top_k := m.hp.expert_used_count
	eids_batch := make([]u16, batch_b * top_k, context.temp_allocator)
	ewts_batch := make([]f32, batch_b * top_k, context.temp_allocator)
	for b in 0 ..< batch_b {
		r_sl := rtr_rb[b * m.hp.expert_count : (b + 1) * m.hp.expert_count]
		route_top_k(r_sl, top_k, eids_batch[b * top_k : (b + 1) * top_k], ewts_batch[b * top_k : (b + 1) * top_k])
	}

	rebar_miss: cvk.Buffer_Slice
	has_miss: bool
	moe_ok: bool
	if batch_b == 1 {
		shexp_logit := (cast(^f32)(rb_base + uintptr(RB_SHG_OFF)))^
		shexp_desc := Shared_Expert_GPU {
			enabled = true, gate = lyr.shexp_gate, up = lyr.shexp_up, down = lyr.shexp_down,
			scale = 1.0 / (1.0 + math.exp(-shexp_logit)),
		}
		rebar_miss, has_miss, moe_ok = moe_forward_layer_ext(
			&m.mtp_moe_cache, ctx, qb, pool, 0,
			cur_sl, cur_rb[:d_model], blk_o_sl,
			eids_batch[:top_k], ewts_batch[:top_k], lyr.ram_experts,
			shexp_desc,
			add_to_y = false, fuse_rebar_out = true, max_promotions = 2, async_chain = true,
			cpu_ram_experts = lyr.cpu_ram_experts,
		)
	} else {
		shexp_desc := Shared_Expert_GPU {
			enabled = true, gate = lyr.shexp_gate, up = lyr.shexp_up, down = lyr.shexp_down, scale = 1.0,
		}
		cpu_exps := lyr.cpu_ram_experts if (batch_b < 8 || m.cpu_gguf_prefill) else nil
		rebar_miss, has_miss, moe_ok = moe_forward_prefill(
			&m.mtp_moe_cache, ctx, qb, pool, 0,
			batch_b, top_k,
			cur_sl, cur_rb[:batch_b * int(d_model)], blk_o_sl,
			shg_sl, eids_batch, ewts_batch, lyr.ram_experts, shexp_desc,
			async_chain = true,
			cpu_ram_experts = cpu_exps,
		)
	}
	if !moe_ok do return false

	// 6. Final FFN HC Combine + optional MTP output head (nextn.hc_head_* + shared output_w)
	cvk.reset_descriptor_pool(ctx)
	cmd, c_ok = cvk.begin_compute(ctx)
	if !c_ok do return false
	cvk.cmd_compute_barrier(cmd) // serialize after async blk.40 MoE writes to blk_o_sl!

	extra_sl := rebar_miss if has_miss else blk_o_sl
	extra_sc: f32 = 1.0 if has_miss else 0.0
	if !cmd_hc_combine_into(ctx, cmd, m, mtp_res_sl, blk_o_sl, extra_sl, extra_sc, bu) do return false

	if save_ring_after || copy_h_to_draft {
		mb := vk.MemoryBarrier {
			sType         = .MEMORY_BARRIER,
			srcAccessMask = {.SHADER_WRITE},
			dstAccessMask = {.TRANSFER_READ},
		}
		vk.CmdPipelineBarrier(cmd, {.COMPUTE_SHADER}, {.TRANSFER}, {}, 1, &mb, 0, nil, 0, nil)
		if save_ring_after {
			cp_rng := vk.BufferCopy{srcOffset = m.mtp_layer.idx_raw_ring.offset, dstOffset = 0, size = m.mtp_layer.idx_raw_ring.range}
			vk.CmdCopyBuffer(cmd, m.mtp_layer.idx_raw_ring.buf, m.mtp_ring_save_buf.handle, 1, &cp_rng)
		}
		if copy_h_to_draft {
			last_off := vk.DeviceSize((bu - 1) * hc_dim * size_of(f32))
			cp_dh := vk.BufferCopy{srcOffset = last_off, dstOffset = 0, size = vk.DeviceSize(hc_dim * size_of(f32))}
			vk.CmdCopyBuffer(cmd, m.mtp_res_hc_buf.handle, m.mtp_draft_h_buf.handle, 1, &cp_dh)
		}
	}

	draft_vocab := mtp_effective_draft_vocab(m) if compute_logits else m.vocab_size
	use_gpu_topk := compute_logits && !greedy_argmax && topk_sampler != nil && out_dist != nil
	topk_k := sampler_gpu_topk_k(topk_sampler, draft_vocab) if use_gpu_topk else 0

	if compute_logits {
		last_off := vk.DeviceSize((bu - 1) * hc_dim * size_of(f32))
		last_sl  := cvk.buffer_sub_slice(&m.mtp_res_hc_buf, last_off, vk.DeviceSize(hc_dim * size_of(f32)))
		if !cmd_hc_mix_batch(ctx, qb, cmd, m, last_sl, m.mtp_hc_head_norm, m.mtp_hc_head_down, m.mtp_hc_head_up, 1) do return false
		if m.output_w.format == .EXL3_MCG || m.output_w.format == .EXL3_MUL1 {
			cb := quant.Exl3_Codebook.MUL1 if m.output_w.format == .EXL3_MUL1 else quant.Exl3_Codebook.MCG
			if !quant.gpu_exl3_matmul(
				ctx, cmd, m.output_w.slice, m.output_w.exl3_suh, m.output_w.exl3_svh,
				cur_sl, {}, logits_sl, m.output_w.rows, m.output_w.cols, 1, int(m.output_w.exl3_ka),
				cb, 1.0, false, 1, draft_vocab,
			) {
				return false
			}
		} else {
			out_w := m.output_w
			out_w.rows = draft_vocab
			if !quant.gpu_gemv(qb, ctx, cmd, out_w, cur_sl, logits_sl, 1, 1.0, false) do return false
		}
		cvk.cmd_compute_barrier(cmd)
		if !cmd_apply_logits_penalty(ctx, cmd, m, logits_sl, topk_sampler, 1, pen_extra_toks, false) do return false

		if greedy_argmax && out_argmax != nil {
			vs := draft_vocab
			am_bufs := [2]cvk.Buffer_Slice{logits_sl, cvk.buffer_sub_slice(&ctx.readback_buf, 0, vk.DeviceSize(256 * 2 * size_of(u32)))}
			if !cvk.cmd_dispatch(ctx, cmd, m.p_logits_argmax, am_bufs[:], &vs, size_of(u32), 256, 1, 1) do return false
		} else if use_gpu_topk && topk_k > 0 {
			Topk_Push :: struct { vocab_size, k_val, n_wgs: u32 }
			tp := Topk_Push{vocab_size = draft_vocab, k_val = u32(topk_k), n_wgs = GPU_TOPK_WGS}
			out_bytes := vk.DeviceSize(GPU_TOPK_WGS * u32(topk_k) * size_of(Logits_Topk_Pair))
			tk_bufs := [2]cvk.Buffer_Slice{logits_sl, cvk.buffer_sub_slice(&ctx.readback_buf, 0, out_bytes)}
			if !cvk.cmd_dispatch(ctx, cmd, m.p_logits_topk, tk_bufs[:], &tp, size_of(Topk_Push), GPU_TOPK_WGS, 1, 1) do return false
		} else {
			log_bytes := vk.DeviceSize(draft_vocab * size_of(f32))
			cp_log := vk.BufferCopy{srcOffset = 0, dstOffset = 0, size = log_bytes}
			vk.CmdCopyBuffer(cmd, m.logits_buf.handle, ctx.readback_buf.handle, 1, &cp_log)
		}
	}
	if !cvk.end_and_submit_compute(ctx) do return false

	if compute_logits {
		if greedy_argmax && out_argmax != nil {
			out_argmax^ = reduce_argmax_readback(ctx.readback_buf.mapped, 0)
		} else if use_gpu_topk && topk_k > 0 {
			pairs := (cast([^]Logits_Topk_Pair)ctx.readback_buf.mapped)[:GPU_TOPK_WGS * topk_k]
			out_dist^ = build_sampler_dist_from_topk(topk_sampler, pairs, topk_k)
		} else {
			mem.copy(raw_data(m.logits_host), ctx.readback_buf.mapped, int(draft_vocab * size_of(f32)))
			for i in int(draft_vocab) ..< int(m.vocab_size) {
				m.logits_host[i] = -1e30
			}
		}
	}
	return true
}

// Keep blk.40 KV cache + m.mtp_pending_h_buf in exact sync with trunk after a prefill/forward batch.
// Pairs token[0] with mtp_pending_h_buf and token[b] with trunk m.res_hc_buf[b-1], then saves m.res_hc_buf[B-1].
qwen4_mtp_sync_trunk_batch :: proc(
	ctx: ^cvk.Context,
	qb: ^quant.Quant_Backend,
	pool: ^cpu.Thread_Pool,
	m: ^Qwen4_Model,
	tokens: []u32,
	start_pos: u32,
) -> bool {
	total_b := len(tokens)
	hc_bytes := vk.DeviceSize(m.hc_count * u32(m.hp.embedding_length) * size_of(f32))

	off := 0
	for off < total_b {
		chunk := min(MTP_PREFILL_CHUNK, total_b - off)
		// Assemble mtp_h_in_buf[0..chunk-1] on GPU:
		//   row 0 = mtp_pending_h_buf (if off == 0) else res_hc_buf[off - 1]
		//   row 1..chunk-1 = res_hc_buf[off .. off + chunk - 2]
		cmd, c_ok := cvk.begin_compute(ctx)
		if !c_ok do return false
		if off == 0 {
			cp0 := vk.BufferCopy{srcOffset = 0, dstOffset = 0, size = hc_bytes}
			vk.CmdCopyBuffer(cmd, m.mtp_pending_h_buf.handle, m.mtp_h_in_buf.handle, 1, &cp0)
			if chunk > 1 {
				cp1 := vk.BufferCopy{srcOffset = 0, dstOffset = hc_bytes, size = vk.DeviceSize(chunk - 1) * hc_bytes}
				vk.CmdCopyBuffer(cmd, m.res_hc_buf.handle, m.mtp_h_in_buf.handle, 1, &cp1)
			}
		} else {
			cp := vk.BufferCopy{srcOffset = vk.DeviceSize(off - 1) * hc_bytes, dstOffset = 0, size = vk.DeviceSize(chunk) * hc_bytes}
			vk.CmdCopyBuffer(cmd, m.res_hc_buf.handle, m.mtp_h_in_buf.handle, 1, &cp)
		}
		if !cvk.end_and_submit_compute(ctx) do return false

		if !qwen4_mtp_forward_block(
			ctx, qb, pool, m,
			tokens[off : off + chunk],
			start_pos + u32(off),
			cvk.buffer_full_slice(&m.mtp_h_in_buf),
			compute_logits = false,
		) {
			return false
		}
		off += chunk
	}

	// Update mtp_pending_h_buf = trunk m.res_hc_buf[total_b - 1]
	cmd, c_ok := cvk.begin_compute(ctx)
	if !c_ok do return false
	cp_last := vk.BufferCopy{srcOffset = vk.DeviceSize(total_b - 1) * hc_bytes, dstOffset = 0, size = hc_bytes}
	vk.CmdCopyBuffer(cmd, m.res_hc_buf.handle, m.mtp_pending_h_buf.handle, 1, &cp_last)
	return cvk.end_and_submit_compute(ctx)
}

// Fast (~0.2 ms) GPU-to-GPU post-verify state finalize in ONE submit:
//   - Optional trunk recurrent state rollback to verify checkpoint `n_acc` (when need_rollback)
//   - Update m.mtp_pending_h_buf = trunk res_hc_buf[n_acc]
//   - Restore blk.40 idx_raw_ring to exact pos+0
@(private)
qwen4_mtp_finish_verify :: proc(ctx: ^cvk.Context, m: ^Qwen4_Model, n_acc: int, need_rollback: bool) -> bool {
	if need_rollback do cvk.reset_descriptor_pool(ctx)
	cmd, c_ok := cvk.begin_compute(ctx)
	if !c_ok do return false

	if need_rollback {
		for l in 0 ..< m.n_layers {
			lyr := &m.layers[l]
			if lyr.has_ple {
				sz := lyr.ple_conv_st.range
				cp := vk.BufferCopy{srcOffset = lyr.ple_conv_ckpt.offset + vk.DeviceSize(n_acc) * sz, dstOffset = lyr.ple_conv_st.offset, size = sz}
				vk.CmdCopyBuffer(cmd, lyr.ple_conv_ckpt.buf, lyr.ple_conv_st.buf, 1, &cp)
			}
			if lyr.is_recurrent {
				csz := lyr.dn_conv_st.range
				cp1 := vk.BufferCopy{srcOffset = lyr.dn_conv_ckpt.offset + vk.DeviceSize(n_acc) * csz, dstOffset = lyr.dn_conv_st.offset, size = csz}
				vk.CmdCopyBuffer(cmd, lyr.dn_conv_ckpt.buf, lyr.dn_conv_st.buf, 1, &cp1)

				rsz_f16 := lyr.dn_rec_st.range / 2
				src_sl := cvk.Buffer_Slice {
					buf    = lyr.dn_rec_ckpt.buf,
					offset = lyr.dn_rec_ckpt.offset + vk.DeviceSize(n_acc) * rsz_f16,
					range  = rsz_f16,
				}
				n_vec4 := u32(lyr.dn_rec_st.range / 16)
				f16_bufs := [2]cvk.Buffer_Slice{src_sl, lyr.dn_rec_st}
				if !cvk.cmd_dispatch(ctx, cmd, m.p_f16_to_f32, f16_bufs[:], &n_vec4, size_of(u32), (n_vec4 + 255) / 256, 1, 1) do return false
			} else {
				isz := lyr.idx_raw_ring.range
				cp := vk.BufferCopy{srcOffset = lyr.idx_ring_ckpt.offset + vk.DeviceSize(n_acc) * isz, dstOffset = lyr.idx_raw_ring.offset, size = isz}
				vk.CmdCopyBuffer(cmd, lyr.idx_ring_ckpt.buf, lyr.idx_raw_ring.buf, 1, &cp)
			}
		}
	}

	hc_bytes := vk.DeviceSize(m.hc_count * u32(m.hp.embedding_length) * size_of(f32))
	cp_ph := vk.BufferCopy{srcOffset = vk.DeviceSize(n_acc) * hc_bytes, dstOffset = 0, size = hc_bytes}
	vk.CmdCopyBuffer(cmd, m.res_hc_buf.handle, m.mtp_pending_h_buf.handle, 1, &cp_ph)
	cp_rr := vk.BufferCopy{srcOffset = 0, dstOffset = m.mtp_layer.idx_raw_ring.offset, size = m.mtp_layer.idx_raw_ring.range}
	vk.CmdCopyBuffer(cmd, m.mtp_ring_save_buf.handle, m.mtp_layer.idx_raw_ring.buf, 1, &cp_rr)
	return cvk.end_and_submit_compute(ctx)
}

// Flush any deferred blk.40 catchup tokens using trunk m.res_hc_buf[0 .. cnt-1] before m.res_hc_buf is overwritten.
qwen4_mtp_flush_catchup :: proc(
	ctx: ^cvk.Context,
	qb: ^quant.Quant_Backend,
	pool: ^cpu.Thread_Pool,
	m: ^Qwen4_Model,
) -> bool {
	if !m.mtp_enabled || m.mtp_catchup_cnt <= 0 do return true
	cnt := m.mtp_catchup_cnt
	cpos := m.mtp_catchup_pos
	m.mtp_catchup_cnt = 0
	return qwen4_mtp_forward_block(
		ctx, qb, pool, m,
		m.mtp_catchup_toks[:cnt],
		cpos,
		cvk.buffer_full_slice(&m.res_hc_buf),
		compute_logits = false,
	)
}

// Execute one full Qwen4 MTP speculative cycle (K <= MTP_MAX_DRAFT):
//   1. Draft K tokens via blk.40
//   2. Verify [cur_tok, d_0, ..., d_{K-1}] in ONE batched trunk forward pass (B = K + 1)
//   3. Accept longest lossless prefix + sample guaranteed bonus/correction token
//   4. Fast GPU-to-GPU state rollback (if n_acc < K) + blk.40 catch-up on accepted tokens
qwen4_mtp_step :: proc(
	ctx: ^cvk.Context,
	qb: ^quant.Quant_Backend,
	pool: ^cpu.Thread_Pool,
	m: ^Qwen4_Model,
	sampler: ^Sampler,
	cur_tok: u32,
	pos: u32,
	k_draft: int,
	eos_id: u32,
	im_end_id: u32,
	has_im_end: bool,
) -> (res: MTP_Step_Result, ok: bool) {
	max_k := min(k_draft, MTP_MAX_DRAFT)
	rem_ctx := int(m.max_ctx) - int(pos) - 1
	max_k = min(max_k, rem_ctx)

	// Avoid crossing QSA dense->sparse boundary (pos == idx_top_k + 4) inside a single verify batch
	sparse_start := m.idx_top_k + 4
	if pos < sparse_start && pos + u32(max_k) >= sparse_start {
		max_k = 0
	}

	if !m.mtp_enabled || max_k <= 0 {
		if m.mtp_enabled && m.mtp_catchup_cnt > 0 {
			if !qwen4_mtp_flush_catchup(ctx, qb, pool, m) do return res, false
		}
		if !qwen4_forward_token(ctx, qb, pool, m, cur_tok, pos, true) do return res, false
		sampler_accept_token(sampler, cur_tok)
		res.committed[0] = cur_tok
		res.n_committed = 1
		res.n_accepted = 0
		res.n_drafted = 0
		res.next_cur_tok = sample_logits(sampler, m.logits_host)
		return res, true
	}

	is_greedy := sampler.greedy || sampler.temp <= 0.0

	// 1. Draft K tokens via blk.40 (ring save + draft_h carry + greedy argmax/top-K + merged prev-step catchup!)
	t_d0 := time.now()
	draft_toks: [MTP_MAX_DRAFT]u32
	draft_hist: [MTP_MAX_DRAFT + 1]u32
	draft_hist[0] = cur_tok
	draft_dists: [MTP_MAX_DRAFT]Sampler_Dist
	actual_k := 0
	draft_in := cur_tok

	// Check whether we can merge deferred catchup tokens [mtp_catchup_pos .. pos-1] into draft d=0!
	merge_catchup := false
	if m.mtp_catchup_cnt > 0 {
		if m.mtp_catchup_pos + u32(m.mtp_catchup_cnt) == pos && !(m.mtp_catchup_pos < sparse_start && pos >= sparse_start) {
			merge_catchup = true
		} else {
			t_cf0 := time.now()
			if !qwen4_mtp_flush_catchup(ctx, qb, pool, m) do return res, false
			m.mtp_stats.catchup_us += time.duration_microseconds(time.since(t_cf0))
		}
	}

	for d in 0 ..< max_k {
		d_argmax: u32 = 0
		if d == 0 && merge_catchup {
			// Single causal blk.40 batch of B = cnt + 1: [accepted_drafts..., cur_tok] with contiguous trunk res_hc_buf[0..cnt]!
			merged_toks: [MTP_MAX_DRAFT + 1]u32
			cnt := m.mtp_catchup_cnt
			for k in 0 ..< cnt do merged_toks[k] = m.mtp_catchup_toks[k]
			merged_toks[cnt] = cur_tok
			cpos := m.mtp_catchup_pos
			m.mtp_catchup_cnt = 0
			if !qwen4_mtp_forward_block(
				ctx, qb, pool, m,
				merged_toks[:cnt + 1], cpos,
				cvk.buffer_full_slice(&m.res_hc_buf),
				compute_logits  = true,
				save_ring_after = true,
				copy_h_to_draft = (max_k > 1),
				greedy_argmax   = is_greedy,
				out_argmax      = &d_argmax,
				topk_sampler    = sampler,
				out_dist        = nil if is_greedy else &draft_dists[0],
				pen_extra_toks  = draft_hist[:1],
			) {
				return res, false
			}
		} else {
			in_arr := [1]u32{draft_in}
			h_in := cvk.buffer_full_slice(&m.mtp_pending_h_buf) if d == 0 else cvk.buffer_full_slice(&m.mtp_draft_h_buf)
			if !qwen4_mtp_forward_block(
				ctx, qb, pool, m,
				in_arr[:], pos + u32(d),
				h_in,
				compute_logits  = true,
				save_ring_after = (d == 0),
				copy_h_to_draft = (d + 1 < max_k),
				greedy_argmax   = is_greedy,
				out_argmax      = &d_argmax,
				topk_sampler    = sampler,
				out_dist        = nil if is_greedy else &draft_dists[d],
				pen_extra_toks  = draft_hist[:d + 1],
			) {
				return res, false
			}
		}

		d_tok: u32
		if is_greedy {
			d_tok = d_argmax
		} else {
			d_tok = sample_from_dist(sampler, &draft_dists[d])
		}
		draft_toks[d] = d_tok
		draft_hist[d + 1] = d_tok
		actual_k = d + 1

		if d_tok == eos_id || (has_im_end && d_tok == im_end_id) {
			break
		}
		draft_in = d_tok
	}

	m.mtp_stats.draft_us += time.duration_microseconds(time.since(t_d0))

	// 2. Batched trunk verify of B = actual_k + 1 tokens: [cur_tok, d_0, ..., d_{actual_k-1}]
	t_v0 := time.now()
	verify_toks: [MTP_MAX_DRAFT + 1]u32
	verify_toks[0] = cur_tok
	for d in 0 ..< actual_k {
		verify_toks[1 + d] = draft_toks[d]
	}
	verify_b := actual_k + 1
	saved_ple_prev := m.ple_prev_toks

	if !qwen4_forward_batch_ext(
		ctx, qb, pool, m,
		verify_toks[:verify_b], pos,
		compute_last_logits = false,
		compute_all_logits  = true,
		save_verify_ckpts   = true,
		run_mtp_sync        = false,
		greedy_argmax       = is_greedy,
		topk_sampler        = sampler,
	) {
		return res, false
	}

	// 3. Exact lossless acceptance verification
	n_acc := 0
	bonus_tok: u32 = 0
	all_accepted := true

	for i in 0 ..< actual_k {
		if is_greedy {
			t_tok := m.mtp_verify_argmax[i]
			if t_tok == draft_toks[i] {
				n_acc += 1
			} else {
				bonus_tok = t_tok
				all_accepted = false
				break
			}
		} else {
			acc, corr := verify_draft_probabilistic_dist(sampler, &m.mtp_verify_dists[i], draft_toks[i], &draft_dists[i])
			if acc {
				n_acc += 1
			} else {
				bonus_tok = corr
				all_accepted = false
				break
			}
		}
	}
	if all_accepted {
		if is_greedy {
			bonus_tok = m.mtp_verify_argmax[actual_k]
		} else {
			bonus_tok = sample_from_dist(sampler, &m.mtp_verify_dists[actual_k])
		}
	}
	m.mtp_stats.verify_us += time.duration_microseconds(time.since(t_v0))

	// 4. Fast fused GPU rollback (if n_acc < actual_k) + pending_h update + ring restore in ONE submit!
	t_r0 := time.now()
	need_rb := n_acc < actual_k
	if !qwen4_mtp_finish_verify(ctx, m, n_acc, need_rb) do return res, false
	if need_rb {
		// Recompute exact ple_prev_toks for accepted prefix verify_toks[0 .. n_acc]
		prev := saved_ple_prev
		for k in 0 ..= n_acc {
			tk := i32(verify_toks[k])
			if tk == m.ple_eos_id {
				prev = {-1, -1}
			} else {
				prev = {tk, prev[0]}
			}
		}
		m.ple_prev_toks = prev
	}
	m.mtp_stats.rollback_us += time.duration_microseconds(time.since(t_r0))

	// 6. Defer blk.40 catchup on accepted drafts [d_0 .. d_{n_acc-1}] so it merges into next step's draft d=0
	// as a single B = n_acc + 1 causal pass (m.res_hc_buf[0 .. n_acc] stays intact until next verify!).
	if n_acc >= 1 {
		m.mtp_catchup_cnt = n_acc
		m.mtp_catchup_pos = pos + 1
		for k in 0 ..< n_acc {
			m.mtp_catchup_toks[k] = draft_toks[k]
		}
	} else {
		m.mtp_catchup_cnt = 0
	}

	m.mtp_stats.steps += 1
	m.mtp_stats.total_drafted += u64(actual_k)
	m.mtp_stats.total_accepted += u64(n_acc)

	res.n_committed = n_acc + 1
	for k in 0 ..< res.n_committed {
		res.committed[k] = verify_toks[k]
		sampler_accept_token(sampler, verify_toks[k])
	}
	res.n_accepted = n_acc
	res.n_drafted = actual_k
	res.next_cur_tok = bonus_tok
	return res, true
}
