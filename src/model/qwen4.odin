package chud_model

import "base:runtime"
import "core:fmt"
import "core:math"
import "core:mem"
import "core:os"
import "core:slice"
import "core:sys/linux"
import "core:thread"
import "core:time"
import vk "vendor:vulkan"

import "../cpu"
import "../gguf"
import "../quant"
import cvk "../vk"

Qwen4_Layer :: struct {
	is_recurrent:     bool,
	has_ple:          bool,

	// Hyper-Connections (pre-attn & pre-ffn)
	hc_attn_norm:     cvk.Buffer_Slice,
	hc_attn_down_inj: quant.Tensor_View, // [260, 8192] (GGUF) or [256, 8192] (EXL3)
	hc_attn_inj:      quant.Tensor_View, // [4, 8192] (EXL3 split inject; rows==0 for GGUF)
	hc_attn_up:       quant.Tensor_View, // [8192, 256]
	hc_ffn_norm:      cvk.Buffer_Slice,
	hc_ffn_down_inj:  quant.Tensor_View, // [260, 8192] (GGUF) or [256, 8192] (EXL3)
	hc_ffn_inj:       quant.Tensor_View, // [4, 8192] (EXL3 split inject; rows==0 for GGUF)
	hc_ffn_up:        quant.Tensor_View, // [8192, 256]

	// PLE weights & rolling conv state (only blk.1)
	ple_key:          quant.Tensor_View, // [8192, 2048] BF16
	ple_value:        quant.Tensor_View, // [2048, 2048] BF16
	ple_norm_key:     cvk.Buffer_Slice,  // [8192] F32
	ple_norm_query:   cvk.Buffer_Slice,  // [8192] F32
	ple_norm_conv:    cvk.Buffer_Slice,  // [8192] F32
	ple_conv1d:       cvk.Buffer_Slice,  // [4, 8192] F16
	ple_conv_st:      cvk.Buffer_Slice,  // [9 * 8192] F32
	ple_conv_ckpt:    cvk.Buffer_Slice,  // [MTP_MAX_DRAFT * 9 * 8192] F32

	// Gated DeltaNet weights & state (when is_recurrent)
	dn_qkv_gate:      quant.Tensor_View, // [12288, 2048] (GGUF) or [8192, 2048] (EXL3 in_proj_qkv)
	dn_in_z:          quant.Tensor_View, // [4096, 2048] (EXL3 split in_proj_z; rows==0 for GGUF)
	dn_beta_alpha:    quant.Tensor_View, // [64, 2048]
	dn_conv1d:        cvk.Buffer_Slice,  // [4, 8192] F32
	dn_ssm_a:         cvk.Buffer_Slice,  // [32] F32
	dn_dt_bias:       cvk.Buffer_Slice,  // [32] F32
	dn_ssm_norm:      cvk.Buffer_Slice,  // [128] F32
	dn_ssm_out:       quant.Tensor_View, // [2048, 4096]
	dn_conv_st:       cvk.Buffer_Slice,  // [3 * 8192] F32
	dn_rec_st:        cvk.Buffer_Slice,  // [32 * 128 * 128] F32
	dn_conv_ckpt:     cvk.Buffer_Slice,  // [MTP_MAX_DRAFT * 3 * 8192] F32
	dn_rec_ckpt:      cvk.Buffer_Slice,  // [MTP_MAX_DRAFT * 32 * 128 * 128] F16

	// QSA Full Attention + Block Indexer weights & caches (when !is_recurrent)
	attn_q:           quant.Tensor_View, // [8192, 2048]
	attn_k:           quant.Tensor_View, // [512, 2048]
	attn_v:           quant.Tensor_View, // [512, 2048]
	attn_q_norm:      cvk.Buffer_Slice,  // [256] F32
	attn_k_norm:      cvk.Buffer_Slice,  // [256] F32
	attn_output:      quant.Tensor_View, // [2048, 4096]
	idx_q_proj:       quant.Tensor_View, // [512, 2048] BF16
	idx_k_proj:       quant.Tensor_View, // [128, 2048] BF16
	idx_q_norm:       cvk.Buffer_Slice,  // [128] F32
	idx_k_norm:       cvk.Buffer_Slice,  // [128] F32
	k_cache:          cvk.Buffer_Slice,
	v_cache:          cvk.Buffer_Slice,
	idx_raw_ring:     cvk.Buffer_Slice,  // [4 * 128] F32
	idx_ring_ckpt:    cvk.Buffer_Slice,  // [MTP_MAX_DRAFT * 4 * 128] F32
	idx_pool_cache:   cvk.Buffer_Slice,  // [max_pools * 128] F16

	// MoE Router + Shared Expert (VRAM pinned) + Routed Experts (RAM mmap)
	router_w:         quant.Tensor_View, // [256, 2048] F32
	shexp_gate_inp:   quant.Tensor_View, // [1, 2048] F32
	shexp_gate:       quant.Tensor_View, // [512, 2048]
	shexp_up:         quant.Tensor_View, // [512, 2048]
	shexp_down:       quant.Tensor_View, // [2048, 512]
	ram_experts:      []Expert_RAM_Desc, // [256] pointers into shard 1 mmap (or EXL3 safetensors)
	cpu_ram_experts:  []Expert_RAM_Desc, // optional paired GGUF IQ experts for CPU miss fallback on EXL3 models
}

Qwen4_Model :: struct {
	hp:                gguf.Model_HParams,
	n_layers:          int, // 40 (skips blk.40 MTP in v1)
	vocab_size:        u32,
	max_ctx:           u32,
	prefill_chunk:     int, // max tokens per forward batch; scratch buffers are sized for it at load
	kv_use_f16:        bool,
	hc_count:          u32,
	hc_low_rank:       u32,
	hc_split_inj:      bool, // true for EXL3 safetensors where block_inject_weight is separate from input_mix_weight_down
	dn_repeat_mode:    u32,  // 0 = tiled (GGUF), 1 = interleaved/grouped (HF safetensors)
	idx_kpool:         u32,
	idx_top_k:         u32,
	cpu_gguf_prefill:  bool, // when true, also use cpu_ram_experts for prefill (batch_b >= 8) CPU misses

	// RAM-resident embedding tables (zero-copy mmap)
	tok_embd_ptr:      rawptr,
	tok_embd_fmt:      quant.Quant_Format,
	tok_embd_stride:   u64,

	// CPU vision encoder (nil = text only) and the M-RoPE positions of the sequence (see qwen4_vision.odin)
	vision:            ^Vision_Model,
	mpos_host:         []u32,      // [max_ctx * 3] (t, h, w) per cache position
	mpos_valid:        int,        // leading rows of mpos_host that match the current sequence
	mpos_buf:          cvk.Buffer, // [(prefill_chunk + 3) * 3] u32, trunk forward rows [start - 3, start + B)
	mtp_mpos_buf:      cvk.Buffer, // [(MTP_PREFILL_CHUNK + 3) * 3] u32, MTP head

	// Shard 2 lazy N-gram PLE table (IQ4_NL, MADV_RANDOM)
	ple_embd_ptr:      rawptr,
	ple_head_dim:      u32,
	ple_ngram_size:    int,
	ple_heads_per_ng:  int,
	ple_n_heads:       int,
	ple_eos_id:        i32,
	ple_multipliers:   []u64,
	ple_head_offsets:  []u64,
	ple_head_vocabs:   []u64,
	ple_prev_toks:     [2]i32, // [pos-1, pos-2]

	// VRAM allocators + Hybrid MoE Cache
	weight_pool:       cvk.Slab_Allocator,
	state_pool:        cvk.Slab_Allocator,
	ckpt_pool:         cvk.Slab_Allocator,
	moe_cache:         MoE_Cache,

	// Optional blk.40 Multi-Token Prediction (MTP) head
	has_mtp:                bool,
	mtp_enabled:            bool,
	mtp_draft_vocab:        u32, // 0 = uninitialized; env CHUD_MTP_DRAFT_VOCAB (default 65536, 0 = full vocab)
	mtp_layer:              Qwen4_Layer,
	mtp_moe_cache:          MoE_Cache, // Dedicated 128 MiB cache for blk.40 Q4_K experts (preserves all 3001 trunk slots!)
	mtp_eh_proj:            quant.Tensor_View, // [2048, 4096]
	mtp_enorm:              cvk.Buffer_Slice,  // [2048] F32
	mtp_hnorm:              cvk.Buffer_Slice,  // [8192] F32
	mtp_hc_head_norm:       cvk.Buffer_Slice,  // [8192] F32
	mtp_hc_head_down:       quant.Tensor_View, // [256, 8192]
	mtp_hc_head_up:         quant.Tensor_View, // [8192, 256]
	mtp_emb_buf:            cvk.Buffer,        // [MTP_PREFILL_CHUNK * 2048]
	mtp_h_in_buf:           cvk.Buffer,        // [MTP_PREFILL_CHUNK * 8192]
	mtp_pending_h_buf:      cvk.Buffer,        // [8192] trunk residual h_{pos-1}
	mtp_draft_h_buf:        cvk.Buffer,        // [8192] carried h across draft steps
	mtp_eh_buf:             cvk.Buffer,        // [MTP_PREFILL_CHUNK * 4 * 4096]
	mtp_res_hc_buf:         cvk.Buffer,        // [MTP_PREFILL_CHUNK * 8192]
	mtp_ring_save_buf:      cvk.Buffer,        // [4 * 128] blk.40 idx_raw_ring save before draft step 1
	mtp_verify_logits_buf:  cvk.Buffer,        // [(MTP_MAX_DRAFT + 1) * vocab_size]
	mtp_verify_logits_host: []f32,
	mtp_verify_argmax:      [MTP_MAX_DRAFT + 1]u32,
	mtp_verify_dists:       [MTP_MAX_DRAFT + 1]Sampler_Dist,
	mtp_emb_host:           []f32,             // [MTP_PREFILL_CHUNK * 2048]
	mtp_catchup_cnt:        int,               // deferred accepted drafts waiting to merge into next draft d=0
	mtp_catchup_pos:        u32,
	mtp_catchup_toks:       [MTP_MAX_DRAFT]u32,
	mtp_stats:              MTP_Stats,
	fwd_prof:               Fwd_Prof,
	live:                   Live_Stats, // periodic [stats] log (live_stats.odin); interval 0 = off

	// Output Head (VRAM pinned)
	out_hc_norm:       cvk.Buffer_Slice,
	out_hc_down:       quant.Tensor_View, // [256, 8192]
	out_hc_up:         quant.Tensor_View, // [8192, 256]
	output_w:          quant.Tensor_View, // [vocab_size, 2048] Q6_K

	layers:            []Qwen4_Layer,

	// Activation scratch buffers (VRAM)
	res_hc_buf:        cvk.Buffer, // [B * 8192]
	hc_xn_buf:         cvk.Buffer, // [B * 8192]
	hc_lo_inj_buf:     cvk.Buffer, // [B * 260]
	hc_lo_buf:         cvk.Buffer, // [B * 256] (compact silu'd lo for w_up GEMM)
	hc_gate_buf:       cvk.Buffer, // [B * 8192]
	cur_buf:           cvk.Buffer, // [2048]
	block_out_buf:     cvk.Buffer, // [2048]
	ple_k_buf:         cvk.Buffer, // [8192]
	ple_q_buf:         cvk.Buffer, // [8192]
	ple_v_buf:         cvk.Buffer, // [2048]
	ple_gated_buf:     cvk.Buffer, // [8192]
	ple_cnorm_buf:     cvk.Buffer, // [8192]
	qkvz_buf:          cvk.Buffer, // [12288] (QKV[8192] + Z[4096])
	qkv_conv_buf:      cvk.Buffer, // [8192]
	ba_buf:            cvk.Buffer, // [64] (beta[32] + alpha[32])
	dn_out_buf:        cvk.Buffer, // [4096]
	qg_buf:            cvk.Buffer, // [8192]
	q_buf:             cvk.Buffer, // [4096]
	gate_buf:          cvk.Buffer, // [4096]
	k_buf:             cvk.Buffer, // [512]
	v_buf:             cvk.Buffer, // [512]
	attn_out_buf:      cvk.Buffer, // [4096]
	qsa_split_buf:     cvk.Buffer, // [16 * 32 * 258] FlashDecoding split-K scratch
	idx_q_buf:         cvk.Buffer, // [512]
	idx_k_raw_buf:     cvk.Buffer, // [128]
	idx_scores_buf:    cvk.Buffer, // [max_pools]
	sel_tokens_buf:    cvk.Buffer, // [BMAX * (idx_top_k + 8)] u32 GPU sparse QSA selection
	router_logits_buf: cvk.Buffer, // [256]
	shexp_gate_buf:    cvk.Buffer, // [4]
	logits_buf:        cvk.Buffer, // [vocab_size]

	// Host scratch buffers
	emb_host:          []f32, // [2048]
	res_init_host:     []f32, // [8192]
	ple_emb_host:      []f32, // [2048]
	cur_host:          []f32, // [2048]
	router_host:       []f32, // [256]
	idx_scores_host:   []f32, // [max_pools]
	sel_tokens_host:   []u32, // [2056]
	logits_host:       []f32, // [vocab_size]

	// Cached pipelines
	p_hc_norm:         cvk.Compute_Pipeline,
	p_silu_in:         cvk.Compute_Pipeline,
	p_hc_collapse:     cvk.Compute_Pipeline,
	p_hc_combine:      cvk.Compute_Pipeline,
	p_ple_gate:        cvk.Compute_Pipeline,
	p_ple_conv:        cvk.Compute_Pipeline,
	p_dn_conv:         cvk.Compute_Pipeline,
	p_dn_step:         cvk.Compute_Pipeline,
	p_qk_rope:         cvk.Compute_Pipeline,
	p_kv_write:        cvk.Compute_Pipeline,
	p_qsa_pool:        cvk.Compute_Pipeline,
	p_qsa_qnorm:       cvk.Compute_Pipeline,
	p_qsa_index:       cvk.Compute_Pipeline,
	p_qsa_topk:        cvk.Compute_Pipeline,
	p_qsa_attn:        cvk.Compute_Pipeline,
	p_qsa_split:       cvk.Compute_Pipeline,
	p_qsa_prefill:     cvk.Compute_Pipeline,
	p_qsa_reduce:      cvk.Compute_Pipeline,
	p_mtp_fuse:        cvk.Compute_Pipeline,
	p_logits_argmax:   cvk.Compute_Pipeline,
	p_f16_to_f32:      cvk.Compute_Pipeline,
	p_logits_topk:     cvk.Compute_Pipeline,
	p_logits_penalty:  cvk.Compute_Pipeline,
}

@(private)
q4_upload_tv :: proc(ctx: ^cvk.Context, pool: ^cvk.Slab_Allocator, g: ^gguf.GGUF_File, name: string) -> (tv: quant.Tensor_View, ok: bool) {
	ti, found := gguf.get_tensor(g, name)
	if !found {
		fmt.eprintf("[qwen4 ERROR] Missing tensor '%s'\n", name)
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
q4_upload_raw :: proc(ctx: ^cvk.Context, pool: ^cvk.Slab_Allocator, g: ^gguf.GGUF_File, name: string) -> (sl: cvk.Buffer_Slice, ok: bool) {
	ti, found := gguf.get_tensor(g, name)
	if !found {
		fmt.eprintf("[qwen4 ERROR] Missing tensor '%s'\n", name)
		return sl, false
	}
	s, s_ok := cvk.slab_alloc(ctx, pool, vk.DeviceSize(ti.byte_size))
	if !s_ok do return sl, false
	if !cvk.upload_bytes(ctx, s, ti.data_ptr, vk.DeviceSize(ti.byte_size)) do return sl, false
	return s, true
}

qwen4_load :: proc(
	ctx: ^cvk.Context,
	g: ^gguf.GGUF_File,
	max_ctx: int,
	moe_cache_mib: int,
	kv_use_f16 := false,
	enable_mtp := false,
) -> (m: Qwen4_Model, ok: bool) {
	t0 := time.now()
	m.hp = gguf.read_hparams(g)
	if m.hp.arch != "qwen4exp" {
		fmt.eprintf("[qwen4 ERROR] Expected arch 'qwen4exp', got '%s'\n", m.hp.arch)
		return m, false
	}

	nextn := gguf.get_int(g, "qwen4exp.nextn_predict_layers", 0)
	m.n_layers = m.hp.block_count - nextn
	m.max_ctx = u32(max_ctx)
	m.prefill_chunk = clamp(prefill_chunk, MIN_PREFILL_CHUNK, MAX_PREFILL_TOKENS)
	m.kv_use_f16 = kv_use_f16
	m.hc_count = u32(max(m.hp.hc_count, 4))
	m.hc_low_rank = u32(max(m.hp.hc_low_rank, 256))
	m.idx_kpool = 4
	m.idx_top_k = u32(max(m.hp.indexer_top_k, 2048))

	m.weight_pool = cvk.slab_init(.VRAM_LOCAL, 512 * 1024 * 1024)
	m.state_pool = cvk.slab_init(.VRAM_LOCAL, 256 * 1024 * 1024)
	m.ckpt_pool = cvk.slab_init(.VRAM_LOCAL, 144 * 1024 * 1024)
	m.has_mtp = (nextn >= 1)
	m.mtp_enabled = enable_mtp && m.has_mtp
	defer if !ok {
		qwen4_destroy(ctx, &m)
	}

	// Pre-compile all pipelines
	p_ok: bool
	m.p_hc_norm,     p_ok = cvk.get_pipeline(ctx, "hc_grouped_norm",  3, 3 * size_of(u32),  true); if !p_ok do return m, false
	m.p_silu_in,     p_ok = cvk.get_pipeline(ctx, "silu_inplace",     2, 2 * size_of(u32),  true); if !p_ok do return m, false
	m.p_hc_collapse, p_ok = cvk.get_pipeline(ctx, "hc_gate_collapse", 3, 2 * size_of(u32),  true); if !p_ok do return m, false
	m.p_hc_combine,  p_ok = cvk.get_pipeline(ctx, "hc_combine",       4, 5 * size_of(u32),  true); if !p_ok do return m, false
	m.p_ple_gate,    p_ok = cvk.get_pipeline(ctx, "ple_gate",         4, 2 * size_of(u32),  true); if !p_ok do return m, false
	m.p_ple_conv,    p_ok = cvk.get_pipeline(ctx, "ple_conv_add",     6, 3 * size_of(u32),  true); if !p_ok do return m, false
	m.p_dn_conv,     p_ok = cvk.get_pipeline(ctx, "deltanet_conv1d",  5, 4 * size_of(u32),  true); if !p_ok do return m, false
	m.p_dn_step,     p_ok = cvk.get_pipeline(ctx, "deltanet_step",    10, 12 * size_of(u32), true); if !p_ok do return m, false
	m.p_qk_rope,     p_ok = cvk.get_pipeline(ctx, "qk_norm_rope",     8, 8 * size_of(u32),  true); if !p_ok do return m, false
	m.p_kv_write,    p_ok = cvk.get_pipeline(ctx, "kv_write",         4, 4 * size_of(u32),  true); if !p_ok do return m, false
	m.p_qsa_pool,    p_ok = cvk.get_pipeline(ctx, "qsa_pool_update",  6, 8 * size_of(u32),  true); if !p_ok do return m, false
	m.p_qsa_qnorm,   p_ok = cvk.get_pipeline(ctx, "qsa_q_norm_rope",  3, 6 * size_of(u32),  true); if !p_ok do return m, false
	m.p_qsa_index,     p_ok = cvk.get_pipeline(ctx, "qsa_index",        3, 4 * size_of(u32),  true); if !p_ok do return m, false
	m.p_qsa_topk,      p_ok = cvk.get_pipeline(ctx, "qsa_topk",         2, 5 * size_of(u32),  true); if !p_ok do return m, false
	m.p_qsa_attn,      p_ok = cvk.get_pipeline(ctx, "qsa_attn_decode",  6, 7 * size_of(u32),  true); if !p_ok do return m, false
	m.p_qsa_split,     p_ok = cvk.get_pipeline(ctx, "qsa_attn_split",   7, 8 * size_of(u32),  true); if !p_ok do return m, false
	m.p_qsa_prefill,   p_ok = cvk.get_pipeline(ctx, "qsa_attn_prefill", 5, 6 * size_of(u32),  true); if !p_ok do return m, false
	m.p_qsa_reduce,    p_ok = cvk.get_pipeline(ctx, "qsa_attn_reduce",  3, 2 * size_of(u32),  true); if !p_ok do return m, false
	m.p_mtp_fuse,      p_ok = cvk.get_pipeline(ctx, "mtp_eh_fuse",      5, 3 * size_of(u32),  true); if !p_ok do return m, false
	m.p_logits_argmax,  p_ok = cvk.get_pipeline(ctx, "logits_argmax",    2, size_of(u32),      true); if !p_ok do return m, false
	m.p_f16_to_f32,     p_ok = cvk.get_pipeline(ctx, "f16_to_f32",       2, size_of(u32),      true); if !p_ok do return m, false
	m.p_logits_topk,    p_ok = cvk.get_pipeline(ctx, "logits_topk",      2, 3 * size_of(u32),  true); if !p_ok do return m, false
	m.p_logits_penalty, p_ok = cvk.get_pipeline(ctx, "logits_penalty",   2, 4 * size_of(u32),  true); if !p_ok do return m, false

	// RAM-resident token_embd (IQ4_NL, 273 MiB -> saves VRAM, 8 KB/tok over ReBAR!)
	tok_ti, tok_ok := gguf.get_tensor(g, "token_embd.weight")
	if !tok_ok { fmt.eprintln("[qwen4 ERROR] Missing token_embd.weight"); return m, false }
	m.tok_embd_ptr = tok_ti.data_ptr
	m.tok_embd_fmt = tok_ti.format
	m.tok_embd_stride = quant.row_byte_size(tok_ti.format, tok_ti.dims[0])
	m.vocab_size = u32(tok_ti.dims[1])

	// Shard 2 lazy per_layer_token_embd (IQ4_NL, 11 GB, MADV_RANDOM)
	ple_ti, ple_ok := gguf.get_tensor(g, "per_layer_token_embd.weight")
	if ple_ok {
		m.ple_embd_ptr = ple_ti.data_ptr
		m.ple_head_dim = u32(gguf.get_int(g, "qwen4exp.embedding_length_per_layer_input", 128))
		m.ple_ngram_size = gguf.get_int(g, "qwen4exp.ple.ngram_size", 3)
		m.ple_heads_per_ng = gguf.get_int(g, "qwen4exp.ple.heads_per_ngram", 8)
		m.ple_n_heads = (m.ple_ngram_size - 1) * m.ple_heads_per_ng
		m.ple_eos_id = i32(gguf.get_int(g, "qwen4exp.ple.eos_token_id", 248044))
		m.ple_multipliers, _ = gguf.get_u64_array(g, "qwen4exp.ple.layer_multipliers")
		m.ple_head_offsets, _ = gguf.get_u64_array(g, "qwen4exp.ple.head_offsets")
		m.ple_head_vocabs, _ = gguf.get_u64_array(g, "qwen4exp.ple.head_vocab_sizes")
	}

	// Upload final head weights
	u_ok: bool
	m.out_hc_norm, u_ok = q4_upload_raw(ctx, &m.weight_pool, g, "output_hc_norm.weight"); if !u_ok do return m, false
	m.out_hc_down, u_ok = q4_upload_tv(ctx, &m.weight_pool, g, "output_hc_down.weight");  if !u_ok do return m, false
	m.out_hc_up,   u_ok = q4_upload_tv(ctx, &m.weight_pool, g, "output_hc_up.weight");    if !u_ok do return m, false
	m.output_w,    u_ok = q4_upload_tv(ctx, &m.weight_pool, g, "output.weight");          if !u_ok do return m, false

	rec_arr, has_rec := gguf.get_u64_array(g, "qwen4exp.attention.recurrent_layers", context.temp_allocator)
	ple_layers, has_ple_l := gguf.get_u64_array(g, "qwen4exp.ple.layers", context.temp_allocator)

	m.layers = make([]Qwen4_Layer, m.n_layers)

	kv_elem_bytes_per_tok := u64(m.hp.head_count_kv) * (
		u64(m.hp.key_length) * 2 if kv_use_f16 else u64(m.hp.key_length / 32) * 18
	)
	kv_cache_bytes := vk.DeviceSize(u64(max_ctx) * kv_elem_bytes_per_tok)
	max_pools := u64((max_ctx + 3) / 4)
	idx_dim := u64(max(m.hp.indexer_key_length, 128))
	idx_pool_bytes := vk.DeviceSize(max_pools * idx_dim * 2) // F16
	idx_ring_bytes := vk.DeviceSize(4 * idx_dim * size_of(f32))

	conv_channels := u64(m.hp.ssm_group_count * m.hp.ssm_state_size * 2 + m.hp.ssm_inner_size)
	dn_conv_bytes := vk.DeviceSize(u64(m.hp.ssm_conv_kernel - 1) * conv_channels * size_of(f32))
	dn_rec_bytes  := vk.DeviceSize(u64(m.hp.ssm_time_step_rank) * u64(m.hp.ssm_state_size) * u64(m.hp.ssm_state_size) * size_of(f32))
	hc_dim := u64(m.hc_count) * u64(m.hp.embedding_length)
	ple_conv_st_bytes := vk.DeviceSize(9 * hc_dim * size_of(f32))

	max_exp_gate: u64 = 0
	max_exp_up: u64 = 0
	max_exp_down: u64 = 0
	layer_specs := make([]Layer_Expert_Bytes, m.n_layers, context.temp_allocator)

	for l in 0 ..< m.n_layers {
		lyr := &m.layers[l]
		if has_rec && l < len(rec_arr) {
			lyr.is_recurrent = (rec_arr[l] != 0)
		} else {
			lyr.is_recurrent = ((l + 1) % m.hp.full_attention_interval) != 0
		}
		if has_ple_l {
			for pl in ple_layers {
				if int(pl) == l { lyr.has_ple = true; break }
			}
		}

		tn :: proc(l: int, s: string) -> string {
			return fmt.tprintf("blk.%d.%s", l, s)
		}

		// Hyper-Connections
		lyr.hc_attn_norm,     u_ok = q4_upload_raw(ctx, &m.weight_pool, g, tn(l, "hc_attn_norm.weight"));        if !u_ok do return m, false
		lyr.hc_attn_down_inj, u_ok = q4_upload_tv(ctx,  &m.weight_pool, g, tn(l, "hc_attn_down_inject.weight")); if !u_ok do return m, false
		lyr.hc_attn_up,       u_ok = q4_upload_tv(ctx,  &m.weight_pool, g, tn(l, "hc_attn_up.weight"));          if !u_ok do return m, false
		lyr.hc_ffn_norm,      u_ok = q4_upload_raw(ctx, &m.weight_pool, g, tn(l, "hc_ffn_norm.weight"));         if !u_ok do return m, false
		lyr.hc_ffn_down_inj,  u_ok = q4_upload_tv(ctx,  &m.weight_pool, g, tn(l, "hc_ffn_down_inject.weight"));  if !u_ok do return m, false
		lyr.hc_ffn_up,        u_ok = q4_upload_tv(ctx,  &m.weight_pool, g, tn(l, "hc_ffn_up.weight"));           if !u_ok do return m, false

		// PLE (blk.1)
		if lyr.has_ple {
			lyr.ple_key,        u_ok = q4_upload_tv(ctx,  &m.weight_pool, g, tn(l, "ple_key.weight"));        if !u_ok do return m, false
			lyr.ple_value,      u_ok = q4_upload_tv(ctx,  &m.weight_pool, g, tn(l, "ple_value.weight"));      if !u_ok do return m, false
			lyr.ple_norm_key,   u_ok = q4_upload_raw(ctx, &m.weight_pool, g, tn(l, "ple_norm_key.weight"));   if !u_ok do return m, false
			lyr.ple_norm_query, u_ok = q4_upload_raw(ctx, &m.weight_pool, g, tn(l, "ple_norm_query.weight")); if !u_ok do return m, false
			lyr.ple_norm_conv,  u_ok = q4_upload_raw(ctx, &m.weight_pool, g, tn(l, "ple_norm_conv.weight"));  if !u_ok do return m, false
			lyr.ple_conv1d,     u_ok = q4_upload_raw(ctx, &m.weight_pool, g, tn(l, "ple_conv1d.weight"));     if !u_ok do return m, false
			lyr.ple_conv_st,    u_ok = cvk.slab_alloc(ctx, &m.state_pool, ple_conv_st_bytes);                 if !u_ok do return m, false
			if m.mtp_enabled {
				lyr.ple_conv_ckpt, u_ok = cvk.slab_alloc(ctx, &m.ckpt_pool, vk.DeviceSize(MTP_MAX_DRAFT) * ple_conv_st_bytes); if !u_ok do return m, false
			}
		}

		if lyr.is_recurrent {
			lyr.dn_qkv_gate,   u_ok = q4_upload_tv(ctx,  &m.weight_pool, g, tn(l, "attn_qkv_gate.weight"));  if !u_ok do return m, false
			lyr.dn_beta_alpha, u_ok = q4_upload_tv(ctx,  &m.weight_pool, g, tn(l, "ssm_beta_alpha.weight")); if !u_ok do return m, false
			lyr.dn_conv1d,     u_ok = q4_upload_raw(ctx, &m.weight_pool, g, tn(l, "ssm_conv1d.weight"));     if !u_ok do return m, false
			lyr.dn_ssm_a,      u_ok = q4_upload_raw(ctx, &m.weight_pool, g, tn(l, "ssm_a"));                 if !u_ok do return m, false
			lyr.dn_dt_bias,    u_ok = q4_upload_raw(ctx, &m.weight_pool, g, tn(l, "ssm_dt.bias"));           if !u_ok do return m, false
			lyr.dn_ssm_norm,   u_ok = q4_upload_raw(ctx, &m.weight_pool, g, tn(l, "ssm_norm.weight"));       if !u_ok do return m, false
			lyr.dn_ssm_out,    u_ok = q4_upload_tv(ctx,  &m.weight_pool, g, tn(l, "ssm_out.weight"));        if !u_ok do return m, false
			lyr.dn_conv_st,    u_ok = cvk.slab_alloc(ctx, &m.state_pool, dn_conv_bytes);                     if !u_ok do return m, false
			lyr.dn_rec_st,     u_ok = cvk.slab_alloc(ctx, &m.state_pool, dn_rec_bytes);                      if !u_ok do return m, false
			if m.mtp_enabled {
				lyr.dn_conv_ckpt, u_ok = cvk.slab_alloc(ctx, &m.ckpt_pool, vk.DeviceSize(MTP_MAX_DRAFT) * dn_conv_bytes); if !u_ok do return m, false
				lyr.dn_rec_ckpt,  u_ok = cvk.slab_alloc(ctx, &m.ckpt_pool, vk.DeviceSize(MTP_MAX_DRAFT) * (dn_rec_bytes / 2));  if !u_ok do return m, false
			}
		} else {
			lyr.attn_q,      u_ok = q4_upload_tv(ctx,  &m.weight_pool, g, tn(l, "attn_q.weight"));      if !u_ok do return m, false
			lyr.attn_k,      u_ok = q4_upload_tv(ctx,  &m.weight_pool, g, tn(l, "attn_k.weight"));      if !u_ok do return m, false
			lyr.attn_v,      u_ok = q4_upload_tv(ctx,  &m.weight_pool, g, tn(l, "attn_v.weight"));      if !u_ok do return m, false
			lyr.attn_q_norm, u_ok = q4_upload_raw(ctx, &m.weight_pool, g, tn(l, "attn_q_norm.weight")); if !u_ok do return m, false
			lyr.attn_k_norm, u_ok = q4_upload_raw(ctx, &m.weight_pool, g, tn(l, "attn_k_norm.weight")); if !u_ok do return m, false
			lyr.attn_output, u_ok = q4_upload_tv(ctx,  &m.weight_pool, g, tn(l, "attn_output.weight")); if !u_ok do return m, false

			lyr.idx_q_proj,  u_ok = q4_upload_tv(ctx,  &m.weight_pool, g, tn(l, "indexer.q_proj.weight")); if !u_ok do return m, false
			lyr.idx_k_proj,  u_ok = q4_upload_tv(ctx,  &m.weight_pool, g, tn(l, "indexer.k_proj.weight")); if !u_ok do return m, false
			lyr.idx_q_norm,  u_ok = q4_upload_raw(ctx, &m.weight_pool, g, tn(l, "indexer.q_norm.weight")); if !u_ok do return m, false
			lyr.idx_k_norm,  u_ok = q4_upload_raw(ctx, &m.weight_pool, g, tn(l, "indexer.k_norm.weight")); if !u_ok do return m, false

			lyr.k_cache,        u_ok = cvk.slab_alloc(ctx, &m.state_pool, kv_cache_bytes); if !u_ok do return m, false
			lyr.v_cache,        u_ok = cvk.slab_alloc(ctx, &m.state_pool, kv_cache_bytes); if !u_ok do return m, false
			lyr.idx_raw_ring,   u_ok = cvk.slab_alloc(ctx, &m.state_pool, idx_ring_bytes); if !u_ok do return m, false
			lyr.idx_pool_cache, u_ok = cvk.slab_alloc(ctx, &m.state_pool, idx_pool_bytes); if !u_ok do return m, false
			if m.mtp_enabled {
				lyr.idx_ring_ckpt, u_ok = cvk.slab_alloc(ctx, &m.ckpt_pool, vk.DeviceSize(MTP_MAX_DRAFT) * idx_ring_bytes); if !u_ok do return m, false
			}
		}

		// MoE Router + Shared Expert (VRAM pinned)
		lyr.router_w,       u_ok = q4_upload_tv(ctx, &m.weight_pool, g, tn(l, "ffn_gate_inp.weight"));       if !u_ok do return m, false
		lyr.shexp_gate_inp, u_ok = q4_upload_tv(ctx, &m.weight_pool, g, tn(l, "ffn_gate_inp_shexp.weight")); if !u_ok do return m, false
		lyr.shexp_gate,     u_ok = q4_upload_tv(ctx, &m.weight_pool, g, tn(l, "ffn_gate_shexp.weight"));     if !u_ok do return m, false
		lyr.shexp_up,       u_ok = q4_upload_tv(ctx, &m.weight_pool, g, tn(l, "ffn_up_shexp.weight"));       if !u_ok do return m, false
		lyr.shexp_down,     u_ok = q4_upload_tv(ctx, &m.weight_pool, g, tn(l, "ffn_down_shexp.weight"));     if !u_ok do return m, false

		// Routed MoE Experts stay zero-copy in Host RAM mmap!
		g_ti, g_ok := gguf.get_tensor(g, tn(l, "ffn_gate_exps.weight")); if !g_ok do return m, false
		u_ti, up_ok := gguf.get_tensor(g, tn(l, "ffn_up_exps.weight"));  if !up_ok do return m, false
		d_ti, d_ok := gguf.get_tensor(g, tn(l, "ffn_down_exps.weight")); if !d_ok do return m, false

		n_exp := m.hp.expert_count
		eg_bytes := g_ti.byte_size / u64(n_exp)
		eu_bytes := u_ti.byte_size / u64(n_exp)
		ed_bytes := d_ti.byte_size / u64(n_exp)
		layer_specs[l] = Layer_Expert_Bytes{gate_bytes = eg_bytes, up_bytes = eu_bytes, down_bytes = ed_bytes}
		if eg_bytes > max_exp_gate do max_exp_gate = eg_bytes
		if eu_bytes > max_exp_up   do max_exp_up   = eu_bytes
		if ed_bytes > max_exp_down do max_exp_down = ed_bytes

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
	}

	// Initialize Hybrid MoE VRAM LRU Cache for trunk (pure trunk slot size -> 3,001 slots on UD-IQ2_XS!)
	mc_ok: bool
	m.moe_cache, mc_ok = moe_cache_init(
		ctx, moe_cache_mib,
		u32(m.hp.embedding_length), u32(m.hp.expert_ff_length),
		max_exp_gate, max_exp_up, max_exp_down,
		promote_threshold = 2,
		max_prefill_tokens = m.prefill_chunk,
		layer_specs = layer_specs,
	)
	if !mc_ok do return m, false
	moe_cache_set_small_b_promo(&m.moe_cache, 2)

	// Load optional blk.40 MTP head AFTER trunk moe_cache_init with its own dedicated 128 MiB Q4_K cache!
	if m.mtp_enabled {
		if !qwen4_mtp_load_head(ctx, g, &m, kv_cache_bytes, idx_ring_bytes, idx_pool_bytes) {
			return m, false
		}
	}

	// Allocate VRAM activation scratch buffers (sized for m.prefill_chunk tokens)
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
	idx_sc_cap := min(BMAX * max(max_pools, 64), u64(4 * 1024 * 1024)) // <= 16 MiB (sub-batched on GPU for 256k ctx)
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
	fmt.printf("[qwen4] Loaded %d layers%s in %.0f ms | VRAM: weights=%.1f MiB, state=%.1f MiB, ckpt=%.1f MiB, moe_cache=%.1f MiB (%d slots) -> TOTAL=%.1f MiB | kv=%s ctx=%d\n",
		m.n_layers, " + MTP(blk.40)" if m.mtp_enabled else "", load_ms,
		f64(m.weight_pool.total_used) / (1024.0 * 1024.0),
		f64(m.state_pool.total_used) / (1024.0 * 1024.0),
		f64(m.ckpt_pool.total_used) / (1024.0 * 1024.0),
		f64(m.moe_cache.slab_alloc.total_used) / (1024.0 * 1024.0),
		m.moe_cache.num_slots,
		f64(total_vram) / (1024.0 * 1024.0),
		"F16" if kv_use_f16 else "Q4_0",
		max_ctx)
	return m, true
}

qwen4_destroy :: proc(ctx: ^cvk.Context, m: ^Qwen4_Model) {
	if ctx.timeline_val > 0 {
		cvk.wait_timeline_host(ctx, ctx.timeline_val)
	}
	cvk.destroy_buffer(ctx, &m.res_hc_buf)
	cvk.destroy_buffer(ctx, &m.hc_xn_buf)
	cvk.destroy_buffer(ctx, &m.hc_lo_inj_buf)
	cvk.destroy_buffer(ctx, &m.hc_lo_buf)
	cvk.destroy_buffer(ctx, &m.hc_gate_buf)
	cvk.destroy_buffer(ctx, &m.cur_buf)
	cvk.destroy_buffer(ctx, &m.mpos_buf)
	cvk.destroy_buffer(ctx, &m.mtp_mpos_buf)
	delete(m.mpos_host)
	cvk.destroy_buffer(ctx, &m.block_out_buf)
	cvk.destroy_buffer(ctx, &m.ple_k_buf)
	cvk.destroy_buffer(ctx, &m.ple_q_buf)
	cvk.destroy_buffer(ctx, &m.ple_v_buf)
	cvk.destroy_buffer(ctx, &m.ple_gated_buf)
	cvk.destroy_buffer(ctx, &m.ple_cnorm_buf)
	cvk.destroy_buffer(ctx, &m.qkvz_buf)
	cvk.destroy_buffer(ctx, &m.qkv_conv_buf)
	cvk.destroy_buffer(ctx, &m.ba_buf)
	cvk.destroy_buffer(ctx, &m.dn_out_buf)
	cvk.destroy_buffer(ctx, &m.qg_buf)
	cvk.destroy_buffer(ctx, &m.q_buf)
	cvk.destroy_buffer(ctx, &m.gate_buf)
	cvk.destroy_buffer(ctx, &m.k_buf)
	cvk.destroy_buffer(ctx, &m.v_buf)
	cvk.destroy_buffer(ctx, &m.attn_out_buf)
	cvk.destroy_buffer(ctx, &m.qsa_split_buf)
	cvk.destroy_buffer(ctx, &m.idx_q_buf)
	cvk.destroy_buffer(ctx, &m.idx_k_raw_buf)
	cvk.destroy_buffer(ctx, &m.idx_scores_buf)
	cvk.destroy_buffer(ctx, &m.sel_tokens_buf)
	cvk.destroy_buffer(ctx, &m.router_logits_buf)
	cvk.destroy_buffer(ctx, &m.shexp_gate_buf)
	cvk.destroy_buffer(ctx, &m.logits_buf)
	qwen4_mtp_destroy(ctx, m)

	moe_cache_destroy(ctx, &m.moe_cache)
	for &l in m.layers {
		delete(l.ram_experts)
		delete(l.cpu_ram_experts)
	}
	delete(m.layers)
	delete(m.ple_multipliers)
	delete(m.ple_head_offsets)
	delete(m.ple_head_vocabs)
	delete(m.emb_host)
	delete(m.res_init_host)
	delete(m.ple_emb_host)
	delete(m.cur_host)
	delete(m.router_host)
	delete(m.idx_scores_host)
	delete(m.sel_tokens_host)
	delete(m.logits_host)
	cvk.slab_destroy(ctx, &m.ckpt_pool)
	cvk.slab_destroy(ctx, &m.state_pool)
	cvk.slab_destroy(ctx, &m.weight_pool)
}

qwen4_reset_state :: proc(ctx: ^cvk.Context, m: ^Qwen4_Model) -> bool {
	m.ple_prev_toks = {-1, -1}
	m.mpos_valid = 0
	m.mtp_catchup_cnt = 0
	cmd, ok := cvk.begin_compute(ctx)
	if !ok do return false
	for &s in m.state_pool.slabs {
		vk.CmdFillBuffer(cmd, s.handle, 0, s.size, 0)
	}
	if m.mtp_enabled && m.mtp_pending_h_buf.handle != 0 {
		vk.CmdFillBuffer(cmd, m.mtp_pending_h_buf.handle, 0, m.mtp_pending_h_buf.size, 0)
	}
	return cvk.end_and_submit_compute(ctx)
}

@(private)
PLE_Gather_Job :: struct {
	ple_ptr:    uintptr,
	row_stride: u64,
	head_dim:   int,
	row_ids:    []u64,
	out_host:   []f32,
}

@(private)
ple_gather_worker :: proc(ctx_raw: rawptr, start, end: int) {
	j := cast(^PLE_Gather_Job)ctx_raw
	hd := j.head_dim
	for i in start ..< end {
		src := rawptr(j.ple_ptr + uintptr(j.row_ids[i] * j.row_stride))
		quant.cpu_dequant_row_iq4_nl(src, j.out_host[i * hd : (i + 1) * hd])
	}
}

// N-gram hash -> PLE table row ids for `tokens` ([len(tokens) * ple_n_heads]), advancing `prev` ([pos-1, pos-2])
// exactly as the forward pass does. Shared by the gather and the async prefetch so both hit the same rows.
@(private)
ple_row_ids :: proc(m: ^Qwen4_Model, tokens: []u32, prev: ^[2]i32, row_ids: []u64) {
	m0 := m.ple_multipliers[0]
	m1 := m.ple_multipliers[1]
	m2 := m.ple_multipliers[2]
	n_heads := m.ple_n_heads
	batch_b := len(tokens)
	for b in 0 ..< batch_b {
		token_id := mm_real_token(m, tokens[b])
		t0 := i64(token_id)
		t1: i64
		t2: i64
		cut := false
		if prev[0] < 0 || prev[0] == m.ple_eos_id {
			cut = true
			t1 = i64(m.ple_eos_id)
		} else {
			t1 = i64(prev[0])
		}
		if cut || prev[1] < 0 || prev[1] == m.ple_eos_id {
			t2 = i64(m.ple_eos_id)
		} else {
			t2 = i64(prev[1])
		}

		prev[1] = prev[0]
		prev[0] = i32(token_id)

		mix2 := (u64(t0) * m0) ~ (u64(t1) * m1)
		mix3 := mix2 ~ (u64(t2) * m2)
		base_h := b * n_heads

		for g in 0 ..< m.ple_heads_per_ng {
			h2 := g
			row_ids[base_h + h2] = (mix2 % m.ple_head_vocabs[h2]) + m.ple_head_offsets[h2]

			h3 := m.ple_heads_per_ng + g
			row_ids[base_h + h3] = (mix3 % m.ple_head_vocabs[h3]) + m.ple_head_offsets[h3]
		}
	}
}

// Async PLE page prefetch. The PLE table (shard 2, ~11 GB, MADV_RANDOM) mostly does not fit in page cache next to
// the expert weights, so each prefill chunk took ~4k random 4 KiB major faults inside gather_ple_rebar_batch
// (~89 ms of ~814 ms per 256-token chunk). The whole prompt is known up front, so a detached thread computes every
// row's page and issues MADV_WILLNEED (async readahead) in chunk order while earlier chunks run on the GPU/CPU.
PLE_Prefetch_Job :: struct {
	pages: []uintptr, // page-aligned addresses, in first-use order, deduplicated
}

ple_prefetch_proc :: proc(job: ^PLE_Prefetch_Job) {
	for p in job.pages {
		_ = linux.madvise(rawptr(p), 4096, .WILLNEED)
	}
	delete(job.pages)
	free(job)
}

// Env CHUD_PLE_PREFETCH=0 disables (A/B).
ple_prefetch_enabled: Maybe(bool)

ple_prefetch_start :: proc(m: ^Qwen4_Model, tokens: []u32) {
	if m.ple_embd_ptr == nil || len(tokens) < 64 do return
	en, have := ple_prefetch_enabled.?
	if !have {
		v, found := os.lookup_env("CHUD_PLE_PREFETCH", context.temp_allocator)
		en = !found || v != "0"
		ple_prefetch_enabled = en
		if !en do fmt.println("[ple] async page prefetch disabled (CHUD_PLE_PREFETCH=0)")
	}
	if !en do return

	n_heads := m.ple_n_heads
	row_ids := make([]u64, len(tokens) * n_heads, context.temp_allocator)
	prev := m.ple_prev_toks
	ple_row_ids(m, tokens, &prev, row_ids)

	row_stride := quant.row_byte_size(.IQ4_NL, u64(m.ple_head_dim))
	base := uintptr(m.ple_embd_ptr)
	seen := make(map[uintptr]struct{}, len(row_ids), context.temp_allocator)
	job := new(PLE_Prefetch_Job)
	pages := make([dynamic]uintptr, 0, len(row_ids))
	// Includes chunk 0: its gather starts right away, but WILLNEED queues all of its reads at once (deep NVMe
	// queue) instead of the gather's one-fault-per-pool-thread, so its faults mostly find pages already in flight.
	for id in row_ids {
		lo := (base + uintptr(id * row_stride)) & ~uintptr(4095)
		hi := (base + uintptr((id + 1) * row_stride) - 1) & ~uintptr(4095)
		for p := lo; p <= hi; p += 4096 {
			if p in seen do continue
			seen[p] = {}
			append(&pages, p)
		}
	}
	job.pages = pages[:]
	thread.create_and_start_with_poly_data(job, ple_prefetch_proc, self_cleanup = true)
}

ple_defer_on: Maybe(bool)

ple_defer_enabled :: proc() -> bool {
	en, have := ple_defer_on.?
	if !have {
		v, found := os.lookup_env("CHUD_PLE_DEFER", context.temp_allocator)
		en = !found || v != "0"
		ple_defer_on = en
		if !en do fmt.println("[ple] deferred gather disabled (CHUD_PLE_DEFER=0)")
	}
	return en
}

// Queue async readahead (MADV_WILLNEED) of the pages holding `tokens`' PLE rows; does not advance the n-gram state.
ple_readahead :: proc(m: ^Qwen4_Model, tokens: []u32) {
	row_ids := make([]u64, len(tokens) * m.ple_n_heads, context.temp_allocator)
	prev := m.ple_prev_toks
	ple_row_ids(m, tokens, &prev, row_ids)
	row_stride := quant.row_byte_size(.IQ4_NL, u64(m.ple_head_dim))
	base := uintptr(m.ple_embd_ptr)
	for id in row_ids {
		lo := (base + uintptr(id * row_stride)) & ~uintptr(4095)
		hi := (base + uintptr((id + 1) * row_stride) - 1) & ~uintptr(4095)
		_ = linux.madvise(rawptr(lo), uint(hi - lo + 4096), .WILLNEED)
	}
}

// Compute N-gram PLE rows on host for `batch_b` tokens from shard 2 mmap (IQ4_NL, MADV_RANDOM) and upload via ReBAR.
// Uses thread pool so random NVMe page faults run concurrently (QD=8) instead of serially!
@(private)
gather_ple_rebar_batch :: proc(ctx: ^cvk.Context, pool: ^cpu.Thread_Pool, m: ^Qwen4_Model, tokens: []u32) -> cvk.Buffer_Slice {
	batch_b := len(tokens)
	row_stride := quant.row_byte_size(.IQ4_NL, u64(m.ple_head_dim))
	n_heads := m.ple_n_heads
	tok_floats := n_heads * int(m.ple_head_dim)
	total_rows := batch_b * n_heads
	row_ids := make([]u64, total_rows, context.temp_allocator)

	ple_row_ids(m, tokens, &m.ple_prev_toks, row_ids)

	job := PLE_Gather_Job {
		ple_ptr    = uintptr(m.ple_embd_ptr),
		row_stride = row_stride,
		head_dim   = int(m.ple_head_dim),
		row_ids    = row_ids,
		out_host   = m.ple_emb_host,
	}
	if pool != nil && total_rows >= 16 {
		cpu.parallel_for(pool, total_rows, rawptr(&job), ple_gather_worker, min_chunk = 2)
	} else {
		ple_gather_worker(rawptr(&job), 0, total_rows)
	}

	return cvk.rebar_write(ctx, raw_data(m.ple_emb_host), vk.DeviceSize(batch_b * tok_floats * size_of(f32)))
}

// Record hc_mix on `cmd` for `batch_b` tokens: res_sl[B, 8192] -> cur_sl[B, 2048] (injects in hc_lo_inj_buf[B, 260]).
@(private)
cmd_hc_mix_batch :: proc(
	ctx: ^cvk.Context,
	qb: ^quant.Quant_Backend,
	cmd: vk.CommandBuffer,
	m: ^Qwen4_Model,
	res_sl: cvk.Buffer_Slice,
	w_norm: cvk.Buffer_Slice,
	w_down: quant.Tensor_View,
	w_up: quant.Tensor_View,
	batch_b: u32,
	w_inj: quant.Tensor_View = {},
) -> bool {
	d_model := u32(m.hp.embedding_length)
	xn_sl   := cvk.buffer_full_slice(&m.hc_xn_buf)
	li_sl   := cvk.buffer_full_slice(&m.hc_lo_inj_buf)
	lo_sl   := cvk.buffer_full_slice(&m.hc_lo_buf)
	gate_sl := cvk.buffer_full_slice(&m.hc_gate_buf)
	cur_sl  := cvk.buffer_full_slice(&m.cur_buf)

	// 1. Grouped RMSNorm over 4 streams of 2048 for all `batch_b` tokens
	Gnorm_Push :: struct { stream_dim, hc: u32, eps: f32 }
	gp := Gnorm_Push{stream_dim = d_model, hc = m.hc_count, eps = m.hp.rms_eps}
	gn_bufs := [3]cvk.Buffer_Slice{res_sl, w_norm, xn_sl}
	if !cvk.cmd_dispatch(ctx, cmd, m.p_hc_norm, gn_bufs[:], &gp, size_of(Gnorm_Push), m.hc_count, batch_b, 1) do return false
	cvk.cmd_compute_barrier(cmd)

	// 2. lo_inject = (w_down @ xn) * (1 / hc) -> [B, w_down.rows] (260 fused or 256+4 split)
	Silu_Push :: struct { n, in_stride: u32 }
	if w_inj.rows > 0 {
		if !quant.gpu_gemv(qb, ctx, cmd, w_down, xn_sl, lo_sl, batch_b, 1.0 / f32(m.hc_count), false) do return false
		if !quant.gpu_gemv(qb, ctx, cmd, w_inj,  xn_sl, li_sl, batch_b, 1.0 / f32(m.hc_count), false) do return false
		cvk.cmd_compute_barrier(cmd)
		sp := Silu_Push{n = m.hc_low_rank, in_stride = m.hc_low_rank}
		si_bufs := [2]cvk.Buffer_Slice{lo_sl, lo_sl}
		if !cvk.cmd_dispatch(ctx, cmd, m.p_silu_in, si_bufs[:], &sp, size_of(Silu_Push), (m.hc_low_rank + 255) / 256, batch_b, 1) do return false
		cvk.cmd_compute_barrier(cmd)
	} else {
		// Split-K Q8_0 path: one fused reduce + SiLU dispatch writes both li (260 wide) and lo (silu, 256)
		handled, sk_ok := quant.gpu_gemv_q8_splitk_silu(qb, ctx, cmd, w_down, xn_sl, li_sl, lo_sl, m.hc_low_rank, batch_b, 1.0 / f32(m.hc_count))
		if !sk_ok do return false
		if !handled {
			if !quant.gpu_gemv(qb, ctx, cmd, w_down, xn_sl, li_sl, batch_b, 1.0 / f32(m.hc_count), false) do return false
			cvk.cmd_compute_barrier(cmd)
			// 3. Compact & SiLU lo[0..255] -> hc_lo_buf[B, 256] (preserving inject[256..259] in hc_lo_inj_buf!)
			sp := Silu_Push{n = m.hc_low_rank, in_stride = w_down.rows}
			si_bufs := [2]cvk.Buffer_Slice{li_sl, lo_sl}
			if !cvk.cmd_dispatch(ctx, cmd, m.p_silu_in, si_bufs[:], &sp, size_of(Silu_Push), (m.hc_low_rank + 255) / 256, batch_b, 1) do return false
		}
		cvk.cmd_compute_barrier(cmd)
	}

	// 4+5 fused (B <= 8, Q6_K K=256 up, hc = 4): gate rows never leave VGPRs; collapse written straight to cur.
	if qb.gemv_k256 && batch_b <= 8 && w_up.format == .Q6_K && w_up.cols == 256 && m.hc_count == 4 &&
	   w_up.rows == 4 * d_model && d_model % 8 == 0 {
		Hc_Up_Push :: struct { stream_dim, batch_size: u32 }
		hp := Hc_Up_Push{stream_dim = d_model, batch_size = batch_b}
		fpipe := cvk.get_pipeline(ctx, "hc_up_collapse_q6_k", 4, size_of(Hc_Up_Push), true) or_return
		f_bufs := [4]cvk.Buffer_Slice{w_up.slice, lo_sl, xn_sl, cur_sl}
		if !cvk.cmd_dispatch(ctx, cmd, fpipe, f_bufs[:], &hp, size_of(Hc_Up_Push), d_model / 8, 1, (batch_b + 3) / 4) do return false
		cvk.cmd_compute_barrier(cmd)
		return true
	}

	// 4. gate = w_up @ hc_lo_buf[B, 256] -> [B, 8192]
	if !quant.gpu_gemv(qb, ctx, cmd, w_up, lo_sl, gate_sl, batch_b, 1.0, false) do return false
	cvk.cmd_compute_barrier(cmd)

	// 5. cur[b, i] = (1/hc) * sum_c xn[b, c, i] * sigmoid(gate[b, c, i]) (vec4-vectorized)
	Col_Push :: struct { stream_dim, hc: u32 }
	cp := Col_Push{stream_dim = d_model, hc = m.hc_count}
	col_bufs := [3]cvk.Buffer_Slice{xn_sl, gate_sl, cur_sl}
	if !cvk.cmd_dispatch(ctx, cmd, m.p_hc_collapse, col_bufs[:], &cp, size_of(Col_Push), (d_model / 4 + 255) / 256, batch_b, 1) do return false
	cvk.cmd_compute_barrier(cmd)
	return true
}

@(private)
cmd_hc_combine_batch :: proc(
	ctx: ^cvk.Context,
	cmd: vk.CommandBuffer,
	m: ^Qwen4_Model,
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
		cvk.buffer_full_slice(&m.res_hc_buf),
		block_sl,
		extra_sl,
		cvk.buffer_full_slice(&m.hc_lo_inj_buf),
	}
	if !cvk.cmd_dispatch(ctx, cmd, m.p_hc_combine, bufs[:], &cp, size_of(Comb_Push), (d_model / 4 + 255) / 256, batch_b, 1) do return false
	cvk.cmd_compute_barrier(cmd)
	return true
}

// Host softmax + top-K expert selection with probability normalization (norm_top_k_prob = true).
@(private)
route_top_k :: proc(logits: []f32, top_k: int, out_ids: []u16, out_wts: []f32) {
	n := len(logits)
	max_v := logits[0]
	for i in 1 ..< n {
		if logits[i] > max_v do max_v = logits[i]
	}
	probs := make([]f32, n, context.temp_allocator)
	sum_p: f32 = 0
	for i in 0 ..< n {
		e := math.exp(logits[i] - max_v)
		probs[i] = e
		sum_p += e
	}
	inv_sum := 1.0 / sum_p
	for i in 0 ..< n do probs[i] *= inv_sum

	for k in 0 ..< top_k {
		best_i := -1
		best_p: f32 = -1.0
		for i in 0 ..< n {
			if probs[i] > best_p {
				best_p = probs[i]
				best_i = i
			}
		}
		out_ids[k] = u16(best_i)
		out_wts[k] = best_p
		probs[best_i] = -2.0
	}

	wsum: f32 = 0
	for k in 0 ..< top_k do wsum += out_wts[k]
	if wsum > 0 {
		for k in 0 ..< top_k do out_wts[k] /= wsum
	}
}

@(private)
QSA_Pool_Pair :: struct { idx: u32, score: f32 }

// Select top-512 4-token pools + trailing partial pool tokens when seq_len > 2048.
// Writes [count, tok_0, tok_1, ...] into out_buf (len >= top_pools*4 + 5).
@(private)
select_qsa_tokens :: proc(scores: []f32, pairs: []QSA_Pool_Pair, n_pool: int, seq_len: int, top_pools: int, out_buf: []u32) -> int {
	for i in 0 ..< n_pool {
		pairs[i] = QSA_Pool_Pair{idx = u32(i), score = scores[i]}
	}
	slice.sort_by(pairs[:n_pool], proc(a, b: QSA_Pool_Pair) -> bool {
		return a.score > b.score
	})
	k := min(top_pools, n_pool)
	n_sel := 0
	for i in 0 ..< k {
		base := pairs[i].idx * 4
		out_buf[1 + n_sel + 0] = base + 0
		out_buf[1 + n_sel + 1] = base + 1
		out_buf[1 + n_sel + 2] = base + 2
		out_buf[1 + n_sel + 3] = base + 3
		n_sel += 4
	}
	for t := n_pool * 4; t < seq_len; t += 1 {
		out_buf[1 + n_sel] = u32(t)
		n_sel += 1
	}
	out_buf[0] = u32(n_sel)
	return n_sel
}

@(private)
QSA_Select_Job :: struct {
	scores_all:  []f32,
	pairs_all:   []QSA_Pool_Pair,
	sel_all:     []u32,
	start_pos:   int,
	n_pool_max:  int,
	top_pools:   int,
	sel_stride:  int,
}

@(private)
qsa_select_worker :: proc(ctx_raw: rawptr, start, end: int) {
	j := cast(^QSA_Select_Job)ctx_raw
	for b in start ..< end {
		seq_len_b := j.start_pos + b + 1
		n_pool_b  := seq_len_b / 4
		sc_sl     := j.scores_all[b * j.n_pool_max : b * j.n_pool_max + n_pool_b]
		pr_sl     := j.pairs_all[b * j.n_pool_max : (b + 1) * j.n_pool_max]
		out_sl    := j.sel_all[b * j.sel_stride : (b + 1) * j.sel_stride]
		select_qsa_tokens(sc_sl, pr_sl, n_pool_b, seq_len_b, j.top_pools, out_sl)
	}
}

// Unified forward pass supporting decode (B=1), batched prefill (B<=256), and MTP verification (B=K+1).
// Wall-clock breakdown of qwen4_forward_batch_ext (each per-layer submit is synchronous, so
// CPU wall time between submits == GPU execution + recording + host work for that segment).
// Bucket 0: B == 1, bucket 1: 2 <= B <= 8 (MTP verify), bucket 2: B > 8 (prefill).
FWD_PROF_BUCKETS :: 3
Fwd_Prof :: struct {
	calls:      [FWD_PROF_BUCKETS]u64,
	prep_us:    [FWD_PROF_BUCKETS]f64, // host embed dequant + PLE gather
	ple_us:     [FWD_PROF_BUCKETS]f64, // (subset of prep_us) PLE gather
	ple0_us:    [FWD_PROF_BUCKETS]f64, // (subset of ple_us) PLE gather of the first call in the bucket
	rec_us:     [FWD_PROF_BUCKETS]f64, // DeltaNet layers: HC mix -> DeltaNet -> HC -> router readback
	attn_us:    [FWD_PROF_BUCKETS]f64, // QSA layers: HC mix -> QSA -> HC -> router readback
	qsa_sel_us: [FWD_PROF_BUCKETS]f64, // (subset of attn_us) sparse index readback + CPU top-k select
	route_us:   [FWD_PROF_BUCKETS]f64, // (subset of rec/attn) host readback memcpy + top-k routing
	moe_us:     [FWD_PROF_BUCKETS]f64, // moe_forward_layer_ext / moe_forward_prefill
	head_us:    [FWD_PROF_BUCKETS]f64, // final hc_combine + output head + logits readback
	mtp_us:     [FWD_PROF_BUCKETS]f64, // blk.40 MTP KV / pending_h sync with the trunk (run_mtp_sync)
	// CHUD_DECODE_TS=1 (B <= 8): host split of each dense segment into command recording vs submit + fence wait
	dn_rec_us:  [FWD_PROF_BUCKETS]f64, // DeltaNet layers: begin_compute .. before submit
	dn_wait_us: [FWD_PROF_BUCKETS]f64, // DeltaNet layers: submit + wait
	at_rec_us:  [FWD_PROF_BUCKETS]f64,
	at_wait_us: [FWD_PROF_BUCKETS]f64,
	dec_ts_calls: u64,                 // forward calls recorded by the decode dispatch profiler
	total_us:   [FWD_PROF_BUCKETS]f64,
}

fwd_prof_bucket :: #force_inline proc(batch_b: int) -> int {
	if batch_b <= 1 do return 0
	if batch_b <= 8 do return 1
	return 2
}

// CHUD_DECODE_TS=1: per-kernel GPU timestamps of the dense (non-MoE) command buffers for B <= 8 forwards.
@(private = "file")
g_decode_ts: int = -1

decode_ts_enabled :: proc() -> bool {
	if g_decode_ts < 0 {
		g_decode_ts = 0
		if env, found := os.lookup_env("CHUD_DECODE_TS", context.temp_allocator); found && env != "0" {
			g_decode_ts = 1
			fmt.println("[prof] decode dense-kernel GPU timestamps on (CHUD_DECODE_TS)")
		}
	}
	return g_decode_ts == 1
}

// Per-kernel decode tables (CHUD_DECODE_TS=1): print per forward call, then clear.
qwen4_decode_dprof_print :: proc(ctx: ^cvk.Context, m: ^Qwen4_Model) {
	p := &m.fwd_prof
	if p.dec_ts_calls == 0 do return
	cvk.dprof_print(ctx, 0, "decode dense-cmd kernels (per forward call)", f64(p.dec_ts_calls))
	cvk.dprof_print(ctx, 1, "decode moe-cmd kernels (per forward call, needs CHUD_MOE_TS=1)", f64(p.dec_ts_calls))
	cvk.dprof_reset_stats(ctx)
}

qwen4_prof_reset :: proc(m: ^Qwen4_Model) {
	m.fwd_prof = {}
	m.moe_cache.sb_prof = {}
	m.moe_cache.pf_prof = {}
	m.moe_cache.pf_gpu = {enabled = m.moe_cache.pf_gpu.enabled, dispatch = m.moe_cache.pf_gpu.dispatch, base = -1}
}

// Per-kernel prefill tables (CHUD_PREFILL_TS=2): print per chunk, then clear. Call before qwen4_prof_reset.
qwen4_dprof_print :: proc(ctx: ^cvk.Context, m: ^Qwen4_Model) {
	pg := &m.moe_cache.pf_gpu
	if !pg.dispatch || pg.chunks == 0 do return
	cvk.dprof_print(ctx, 0, "dense-cmd kernels", f64(pg.chunks))
	cvk.dprof_print(ctx, 1, "moe-cmd kernels", f64(pg.chunks))
	cvk.dprof_reset_stats(ctx)
}

// One command buffer's GPU execution interval, in timestamp microseconds. kind: 0 dense, 1 MoE, 2 MoE cmd2,
// 3 DeltaNet step (nested in dense, kept out of the busy union), 4 head.
@(private)
Pf_Interval :: struct {
	t0, t1: f64,
	kind:   int,
}

// Read the intervals written for the layer whose queries start at `base` (its command buffers must have completed).
@(private)
pf_ts_collect :: proc(ctx: ^cvk.Context, base: int, wrote: [4]bool, iv: ^[dynamic]Pf_Interval) {
	for k in 0 ..< 4 {
		if !wrote[k] do continue
		t: [2]f64
		if cvk.ts_read_us(ctx, t[:], u32(base + 2 * k)) do append(iv, Pf_Interval{t[0], t[1], k})
	}
}

// Fold one forward call's intervals into the prefill GPU profile: per-kind sums, union (busy) and span.
@(private)
pf_ts_finish :: proc(p: ^Prefill_Gpu_Prof, iv: []Pf_Interval) {
	n := 0
	for x in iv { // DeltaNet step intervals are nested inside dense ones: sum them, keep them out of the union
		if x.kind == 3 {
			p.dn_us += x.t1 - x.t0
		} else {
			iv[n] = x
			n += 1
		}
	}
	iv := iv[:n]
	if len(iv) == 0 do return
	slice.sort_by(iv, proc(a, b: Pf_Interval) -> bool { return a.t0 < b.t0 })
	busy: f64 = 0
	cs, ce := iv[0].t0, iv[0].t1
	hi := iv[0].t1
	for x in iv {
		d := x.t1 - x.t0
		switch x.kind {
		case 0:    p.dense_us += d
		case 1, 2: p.moe_us += d
		case 4:    p.head_us += d
		}
		hi = max(hi, x.t1)
		if x.t0 > ce {
			busy += ce - cs
			cs, ce = x.t0, x.t1
		} else {
			ce = max(ce, x.t1)
		}
	}
	busy += ce - cs
	p.chunks += 1
	p.busy_us += busy
	p.span_us += hi - iv[0].t0
}

qwen4_prof_print :: proc(m: ^Qwen4_Model) {
	p := &m.fwd_prof
	names := [FWD_PROF_BUCKETS]string{"B=1", "B=2..8", "B>8"}
	for bk in 0 ..< FWD_PROF_BUCKETS {
		n := f64(p.calls[bk])
		if n == 0 do continue
		f := n * 1000.0
		fmt.printf("[prof] %-6s calls=%d | total=%.2fms : prep=%.2f (ple=%.2f, first=%.2f) rec=%.2f attn=%.2f (qsa_sel=%.2f) route=%.2f moe=%.2f head=%.2f ms/call\n",
			names[bk], p.calls[bk], p.total_us[bk] / f,
			p.prep_us[bk] / f, p.ple_us[bk] / f, p.ple0_us[bk] / 1000.0, p.rec_us[bk] / f, p.attn_us[bk] / f, p.qsa_sel_us[bk] / f,
			p.route_us[bk] / f, p.moe_us[bk] / f, p.head_us[bk] / f)
		if p.mtp_us[bk] > 0 do fmt.printf("[prof] %-6s mtp_sync=%.2f ms/call\n", names[bk], p.mtp_us[bk] / f)
		if p.dn_wait_us[bk] > 0 {
			fmt.printf("[prof] %-6s dense host split: deltanet record=%.2f submit+wait=%.2f | attn record=%.2f submit+wait=%.2f ms/call\n",
				names[bk], p.dn_rec_us[bk] / f, p.dn_wait_us[bk] / f, p.at_rec_us[bk] / f, p.at_wait_us[bk] / f)
		}
	}
	pg := &m.moe_cache.pf_gpu
	if pg.chunks > 0 {
		n := f64(pg.chunks) * 1000.0
		fmt.printf("[prof] gpu B>8 per chunk (%d chunks): busy=%.1f of span=%.1f ms (%.0f%% busy, idle=%.1f) | dense=%.1f (deltanet_step=%.1f) moe=%.1f head=%.1f ms\n",
			pg.chunks, pg.busy_us / n, pg.span_us / n, 100.0 * pg.busy_us / max(pg.span_us, 1),
			(pg.span_us - pg.busy_us) / n, pg.dense_us / n, pg.dn_us / n, pg.moe_us / n, pg.head_us / n)
	}
	sb := &m.moe_cache.sb_prof
	if sb.calls > 0 {
		n := f64(sb.calls)
		vf := f64(max(m.fwd_prof.calls[1], 1)) * 1000.0 // per verify call (40 layers)
		fmt.printf("[prof] moe B<8: %d layer-calls | per layer: promo=%.1f hitgrp=%.1f missgrp=%.1f fused_disp/stage=%.1f (direct_rebar %d/%d)\n",
			sb.calls, f64(sb.n_promo) / n, f64(sb.n_hit_groups) / n, f64(sb.n_miss_grps) / n, f64(sb.n_fused_disp) / n, sb.direct_rebar, sb.calls)
		fmt.printf("[prof] moe B<8 per verify: bucket=%.2f promo=%.2f record=%.2f cpu=%.2f wait=%.2f tail=%.2f ms\n",
			sb.bucket_us / vf, sb.promo_us / vf, sb.record_us / vf, sb.cpu_us / vf, sb.wait_us / vf, sb.tail_us / vf)
		lbl := [2]string{"no-DMA", "DMA-wait"}
		for k in 0 ..< 2 {
			gc := f64(sb.gpu_calls[k])
			if gc == 0 do continue
			g := &sb.gpu_stage_us[k]
			fmt.printf("[prof] moe gpu %-8s %4d layer-calls | us/layer: start->shexp=%.1f gate/up=%.1f swiglu=%.1f down=%.1f scatter=%.1f total=%.1f\n",
				lbl[k], sb.gpu_calls[k], g[0] / gc, g[1] / gc, g[2] / gc, g[3] / gc, g[4] / gc,
				(g[0] + g[1] + g[2] + g[3] + g[4]) / gc)
		}
	}
	pf := &m.moe_cache.pf_prof
	if pf.calls > 0 {
		n := f64(pf.calls)
		cf := f64(max(m.fwd_prof.calls[2], 1)) * 1000.0 // per prefill chunk (40 layers)
		fmt.printf("[prof] moe B>=8: %d layer-calls | per layer: promo=%.1f hitgrp=%.1f (%.0f tok) missgrp=%.1f (%.0f tok)\n",
			pf.calls, f64(pf.n_promo) / n, f64(pf.n_hit_groups) / n, f64(pf.n_hit_toks) / n,
			f64(pf.n_miss_grps) / n, f64(pf.n_miss_toks) / n)
		fmt.printf("[prof] moe B>=8 per chunk: bucket=%.2f promo=%.2f record=%.2f pack=%.2f cpu=%.2f scatter=%.2f wait=%.2f tail=%.2f ms\n",
			pf.bucket_us / cf, pf.promo_us / cf, pf.record_us / cf, pf.pack_us / cf,
			pf.cpu_us / cf, pf.scatter_us / cf, pf.wait_us / cf, pf.tail_us / cf)
	}
}

@(private)
cmd_apply_logits_penalty :: proc(
	ctx: ^cvk.Context,
	cmd: vk.CommandBuffer,
	m: ^Qwen4_Model,
	logits_sl: cvk.Buffer_Slice,
	sampler: ^Sampler,
	batch_b: int,
	extra_toks: []u32,
	is_verify_batch: bool,
) -> bool {
	if !sampler_has_penalties(sampler) do return true
	entries := sampler_build_penalty_entries(sampler, m.vocab_size, batch_b, extra_toks, is_verify_batch, context.temp_allocator)
	if len(entries) == 0 do return true

	pen_rebar := cvk.rebar_write(ctx, raw_data(entries), vk.DeviceSize(len(entries) * size_of(Logits_Penalty_Entry)))
	Pen_Push :: struct {
		n_entries:      u32,
		repeat_penalty: f32,
		freq_penalty:   f32,
		pres_penalty:   f32,
	}
	pp := Pen_Push {
		n_entries      = u32(len(entries)),
		repeat_penalty = sampler.repeat_penalty,
		freq_penalty   = sampler.frequency_penalty,
		pres_penalty   = sampler.presence_penalty,
	}
	bufs := [2]cvk.Buffer_Slice{logits_sl, pen_rebar}
	if !cvk.cmd_dispatch(ctx, cmd, m.p_logits_penalty, bufs[:], &pp, size_of(Pen_Push), (pp.n_entries + 255) / 256, 1, 1) do return false
	cvk.cmd_compute_barrier(cmd)
	return true
}

qwen4_forward_batch_ext :: proc(
	ctx: ^cvk.Context,
	qb: ^quant.Quant_Backend,
	pool: ^cpu.Thread_Pool,
	m: ^Qwen4_Model,
	tokens: []u32,
	start_pos: u32,
	compute_last_logits: bool,
	compute_all_logits := false,
	save_verify_ckpts := false,
	run_mtp_sync := true,
	greedy_argmax := false,
	topk_sampler: ^Sampler = nil,
) -> bool {
	batch_b := len(tokens)
	assert(batch_b >= 1 && batch_b <= m.prefill_chunk)
	if start_pos + u32(batch_b) > m.max_ctx {
		fmt.eprintf("[qwen4 ERROR] Position %d exceeds max_ctx %d\n", start_pos + u32(batch_b), m.max_ctx)
		return false
	}

	// If a deferred MTP catchup is still pending (e.g., entering a new prefill/turn or non-MTP call),
	// flush it before trunk overwrites m.res_hc_buf!
	if run_mtp_sync && m.mtp_enabled && m.mtp_catchup_cnt > 0 {
		if !qwen4_mtp_flush_catchup(ctx, qb, pool, m) do return false
	}

	// All scratch below (routing, MoE bucketing, QSA select pairs: up to B * n_pool entries per layer) is
	// temp-allocated and local to this call: roll the temp arena back on return / per layer, otherwise a
	// long prefill accumulates GBs (18.8k-token prompt peaked at 4.7 GiB anon RSS before this guard).
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()

	t_fwd0 := time.now()
	pbk := fwd_prof_bucket(batch_b)
	prof := &m.fwd_prof
	prof.calls[pbk] += 1
	defer prof.total_us[pbk] += time.duration_microseconds(time.since(t_fwd0))

	cvk.reset_rebar_ring(ctx)
	bu := u32(batch_b)
	d_model := u32(m.hp.embedding_length)
	hc_dim := m.hc_count * d_model
	n_heads := u32(m.hp.head_count)
	n_kv_heads := u32(m.hp.head_count_kv)
	head_dim := u32(m.hp.key_length)
	rope_dim := u32(m.hp.rope_dim_count)
	conv_ch := u32(m.hp.ssm_group_count * m.hp.ssm_state_size * 2 + m.hp.ssm_inner_size)
	idx_dim := u32(max(m.hp.indexer_key_length, 128))
	n_idx_h := u32(max(m.hp.indexer_head_count, 4))

	// 1. CPU dequant of token_embd for all `batch_b` tokens -> 4-stream ReBAR init
	for b in 0 ..< batch_b {
		qwen4_embed_row(m, tokens[b], m.emb_host)
		b_off := b * int(hc_dim)
		for c in 0 ..< int(m.hc_count) {
			copy(m.res_init_host[b_off + c * int(d_model) : b_off + (c + 1) * int(d_model)], m.emb_host)
		}
	}
	res_init_rebar := cvk.rebar_write(ctx, raw_data(m.res_init_host), vk.DeviceSize(bu * hc_dim * size_of(f32)))

	// M-RoPE (t, h, w) rows for this batch; uploaded with layer 0 when an image is in range (else 1-D rope)
	mpos_fill(m, tokens, int(start_pos))
	mpos_sl := cvk.buffer_full_slice(&m.mpos_buf)
	mpos_base := MPOS_NONE

	// N-gram PLE rows are gathered on host -> ReBAR when blk.1 (the PLE layer) is recorded, not here: a decode
	// step's few cold rows are NVMe major faults (~8 per MTP verify, ~1 ms), so they are only queued for async
	// readahead now (MADV_WILLNEED) and land while layer 0 runs on the GPU. Env CHUD_PLE_DEFER=0 gathers up front.
	ple_rebar: cvk.Buffer_Slice
	ple_done := false
	defer if m.ple_embd_ptr != nil && !ple_done { // no PLE layer recorded: still advance the n-gram state
		ids := make([]u64, len(tokens) * m.ple_n_heads, context.temp_allocator)
		ple_row_ids(m, tokens, &m.ple_prev_toks, ids)
	}
	if m.ple_embd_ptr != nil {
		t_ple0 := time.now()
		if batch_b <= 8 && ple_defer_enabled() {
			ple_readahead(m, tokens)
		} else {
			ple_rebar = gather_ple_rebar_batch(ctx, pool, m, tokens)
			ple_done = true
		}
		ple_dt := time.duration_microseconds(time.since(t_ple0))
		prof.ple_us[pbk] += ple_dt
		if prof.calls[pbk] == 1 do prof.ple0_us[pbk] = ple_dt
	}

	res_sl    := cvk.buffer_full_slice(&m.res_hc_buf)
	cur_sl    := cvk.buffer_full_slice(&m.cur_buf)
	blk_o_sl  := cvk.buffer_full_slice(&m.block_out_buf)
	qkvz_sl   := cvk.buffer_full_slice(&m.qkvz_buf)
	qkv_c_sl  := cvk.buffer_full_slice(&m.qkv_conv_buf)
	ba_sl     := cvk.buffer_full_slice(&m.ba_buf)
	dn_o_sl   := cvk.buffer_full_slice(&m.dn_out_buf)
	qg_sl     := cvk.buffer_full_slice(&m.qg_buf)
	q_sl      := cvk.buffer_full_slice(&m.q_buf)
	gate_sl   := cvk.buffer_full_slice(&m.gate_buf)
	k_sl      := cvk.buffer_full_slice(&m.k_buf)
	v_sl      := cvk.buffer_full_slice(&m.v_buf)
	attn_o_sl := cvk.buffer_full_slice(&m.attn_out_buf)
	idx_q_sl  := cvk.buffer_full_slice(&m.idx_q_buf)
	idx_kr_sl := cvk.buffer_full_slice(&m.idx_k_raw_buf)
	idx_sc_sl := cvk.buffer_full_slice(&m.idx_scores_buf)
	rtr_sl    := cvk.buffer_full_slice(&m.router_logits_buf)
	shg_sl    := cvk.buffer_full_slice(&m.shexp_gate_buf)
	logits_sl := cvk.buffer_full_slice(&m.logits_buf)

	prev_ffn_pending := false
	prev_rebar_miss: cvk.Buffer_Slice
	prev_has_miss := false

	// Readback layout inside ctx.readback_buf: [cur(B*8192B) | router(B*1024B) | shexp_gate(B*4B)]
	RB_CUR_OFF :: vk.DeviceSize(0)
	RB_RTR_OFF := vk.DeviceSize(bu * d_model * size_of(f32))
	RB_SHG_OFF := RB_RTR_OFF + vk.DeviceSize(bu * u32(m.hp.expert_count) * size_of(f32))
	RB_ROUTE_OFF := (RB_SHG_OFF + vk.DeviceSize(bu * size_of(f32)) + 255) & ~vk.DeviceSize(255) // GPU route: 32 eid|hit + 32 wts

	top_k := m.hp.expert_used_count
	eids_batch := make([]u16, batch_b * top_k, context.temp_allocator)
	ewts_batch := make([]f32, batch_b * top_k, context.temp_allocator)
	gpu_hit := make([]bool, m.hp.expert_count, context.temp_allocator)

	prof.prep_us[pbk] += time.duration_microseconds(time.since(t_fwd0))

	// 2. 40 Transformer Layers
	// Prefill GPU timestamps (CHUD_PREFILL_TS=1): two-layer query ring; layer L's queries are read once dense L+1
	// has completed, which (same queue, leading barrier) implies MoE L has too.
	pf_ts := batch_b > 8 && m.moe_cache.pf_gpu.enabled && cvk.ts_ensure(ctx)
	pf_iv := make([dynamic]Pf_Interval, 0, 3 * m.n_layers + 4) // heap: the per-layer temp guard must not own it
	defer delete(pf_iv)
	pf_prev_base := -1
	dec_ts := batch_b <= 8 && decode_ts_enabled() && cvk.ts_ensure(ctx)
	if dec_ts do prof.dec_ts_calls += 1

	for l in 0 ..< m.n_layers {
		runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
		lyr := &m.layers[l]
		t_lyr0 := time.now()

		cvk.reset_descriptor_pool(ctx)
		cmd, c_ok := cvk.begin_compute(ctx)
		if !c_ok do return false
		pf_base := PF_TS_FIRST + (l % 2) * PF_TS_PER_LAYER
		pf_dn_wrote := false
		if pf_ts {
			cvk.cmd_ts_reset(ctx, cmd, PF_TS_PER_LAYER, u32(pf_base))
			cvk.cmd_ts(ctx, cmd, u32(pf_base), {.TOP_OF_PIPE})
			if m.moe_cache.pf_gpu.dispatch do cvk.dprof_begin(ctx, 0, cmd, true)
		}
		if dec_ts do cvk.dprof_begin(ctx, 0, cmd, true)

		if l == 0 {
			copy_reg := vk.BufferCopy{srcOffset = res_init_rebar.offset, dstOffset = 0, size = vk.DeviceSize(bu * hc_dim * size_of(f32))}
			vk.CmdCopyBuffer(cmd, res_init_rebar.buf, m.res_hc_buf.handle, 1, &copy_reg)
			mpos_base = cmd_mpos_upload(ctx, cmd, m, int(start_pos), batch_b, &m.mpos_buf)
			cvk.cmd_compute_barrier(cmd)
		} else if prev_ffn_pending {
			cvk.cmd_compute_barrier(cmd) // serialize after async MoE L-1 writes to blk_o_sl!
			extra_sl := prev_rebar_miss if prev_has_miss else blk_o_sl
			extra_sc: f32 = 1.0 if prev_has_miss else 0.0
			if !cmd_hc_combine_batch(ctx, cmd, m, blk_o_sl, extra_sl, extra_sc, bu) do return false
			prev_ffn_pending = false
		}

		// Optional N-gram PLE injection (blk.1)
		if lyr.has_ple && m.ple_embd_ptr != nil {
			if !ple_done {
				t_g0 := time.now()
				ple_rebar = gather_ple_rebar_batch(ctx, pool, m, tokens)
				ple_done = true
				prof.ple_us[pbk] += time.duration_microseconds(time.since(t_g0))
			}
			ple_k_sl  := cvk.buffer_full_slice(&m.ple_k_buf)
			ple_q_sl  := cvk.buffer_full_slice(&m.ple_q_buf)
			ple_v_sl  := cvk.buffer_full_slice(&m.ple_v_buf)
			ple_g_sl  := cvk.buffer_full_slice(&m.ple_gated_buf)
			ple_c_sl  := cvk.buffer_full_slice(&m.ple_cnorm_buf)
			ple_kn_sl := cvk.buffer_full_slice(&m.hc_xn_buf)

			if !quant.gpu_gemv(qb, ctx, cmd, lyr.ple_key,   ple_rebar, ple_k_sl, bu, 1.0, false) do return false
			if !quant.gpu_gemv(qb, ctx, cmd, lyr.ple_value, ple_rebar, ple_v_sl, bu, 1.0, false) do return false
			cvk.cmd_compute_barrier(cmd)

			Gnorm_Push :: struct { stream_dim, hc: u32, eps: f32 }
			gp := Gnorm_Push{stream_dim = d_model, hc = m.hc_count, eps = m.hp.rms_eps}
			kn_bufs := [3]cvk.Buffer_Slice{ple_k_sl, lyr.ple_norm_key, ple_kn_sl}
			if !cvk.cmd_dispatch(ctx, cmd, m.p_hc_norm, kn_bufs[:], &gp, size_of(Gnorm_Push), m.hc_count, bu, 1) do return false
			qn_bufs := [3]cvk.Buffer_Slice{res_sl, lyr.ple_norm_query, ple_q_sl}
			if !cvk.cmd_dispatch(ctx, cmd, m.p_hc_norm, qn_bufs[:], &gp, size_of(Gnorm_Push), m.hc_count, bu, 1) do return false
			cvk.cmd_compute_barrier(cmd)

			Ple_Gate_Push :: struct { stream_dim, hc: u32 }
			pgp := Ple_Gate_Push{stream_dim = d_model, hc = m.hc_count}
			pg_bufs := [4]cvk.Buffer_Slice{ple_kn_sl, ple_q_sl, ple_v_sl, ple_g_sl}
			if !cvk.cmd_dispatch(ctx, cmd, m.p_ple_gate, pg_bufs[:], &pgp, size_of(Ple_Gate_Push), m.hc_count, bu, 1) do return false
			cvk.cmd_compute_barrier(cmd)

			cn_bufs := [3]cvk.Buffer_Slice{ple_g_sl, lyr.ple_norm_conv, ple_c_sl}
			if !cvk.cmd_dispatch(ctx, cmd, m.p_hc_norm, cn_bufs[:], &gp, size_of(Gnorm_Push), m.hc_count, bu, 1) do return false
			cvk.cmd_compute_barrier(cmd)

			Ple_Conv_Push :: struct { channels, batch_size, save_ckpts: u32 }
			pcp := Ple_Conv_Push{channels = hc_dim, batch_size = bu, save_ckpts = 1 if (save_verify_ckpts && m.mtp_enabled) else 0}
			ple_ck := lyr.ple_conv_ckpt if (save_verify_ckpts && m.mtp_enabled) else lyr.ple_conv_st
			pc_bufs := [6]cvk.Buffer_Slice{ple_c_sl, ple_g_sl, lyr.ple_conv1d, lyr.ple_conv_st, res_sl, ple_ck}
			if !cvk.cmd_dispatch(ctx, cmd, m.p_ple_conv, pc_bufs[:], &pcp, size_of(Ple_Conv_Push), (hc_dim + 255) / 256) do return false
			cvk.cmd_compute_barrier(cmd)
		}

		// Pre-Attention HC Mix
		if !cmd_hc_mix_batch(ctx, qb, cmd, m, res_sl, lyr.hc_attn_norm, lyr.hc_attn_down_inj, lyr.hc_attn_up, bu, lyr.hc_attn_inj) do return false

		if lyr.is_recurrent {
			// --- Gated DeltaNet ---
			z_sl := qkvz_sl
			qkv_x_stride := conv_ch + u32(m.hp.ssm_inner_size) // 12288 fused
			dn_z_stride  := qkv_x_stride
			dn_z_offset  := conv_ch
			if lyr.dn_in_z.rows > 0 {
				qkv_bytes := vk.DeviceSize(u64(bu) * u64(conv_ch) * size_of(f32))
				z_bytes   := vk.DeviceSize(u64(bu) * u64(m.hp.ssm_inner_size) * size_of(f32))
				qkv_only  := cvk.buffer_sub_slice(&m.qkvz_buf, 0, qkv_bytes)
				z_sl       = cvk.buffer_sub_slice(&m.qkvz_buf, qkv_bytes, z_bytes)
				if !quant.gpu_gemv(qb, ctx, cmd, lyr.dn_qkv_gate, cur_sl, qkv_only, bu, 1.0, false) do return false
				if !quant.gpu_gemv(qb, ctx, cmd, lyr.dn_in_z,     cur_sl, z_sl,     bu, 1.0, false) do return false
				qkv_x_stride = conv_ch
				dn_z_stride  = u32(m.hp.ssm_inner_size)
				dn_z_offset  = 0
			} else {
				if !quant.gpu_gemv(qb, ctx, cmd, lyr.dn_qkv_gate, cur_sl, qkvz_sl, bu, 1.0, false) do return false
			}
			if !quant.gpu_gemv(qb, ctx, cmd, lyr.dn_beta_alpha, cur_sl, ba_sl, bu, 1.0, false) do return false
			cvk.cmd_compute_barrier(cmd)

			do_ck: u32 = 1 if (save_verify_ckpts && m.mtp_enabled) else 0
			Conv_Push :: struct { channels, batch_size, x_stride, save_ckpts: u32 }
			cp_dn := Conv_Push{channels = conv_ch, batch_size = bu, x_stride = qkv_x_stride, save_ckpts = do_ck}
			dn_c_ck := lyr.dn_conv_ckpt if do_ck != 0 else lyr.dn_conv_st
			conv_bufs := [5]cvk.Buffer_Slice{qkvz_sl, lyr.dn_conv1d, lyr.dn_conv_st, qkv_c_sl, dn_c_ck}
			if !cvk.cmd_dispatch(ctx, cmd, m.p_dn_conv, conv_bufs[:], &cp_dn, size_of(Conv_Push), (conv_ch + 255) / 256) do return false
			cvk.cmd_compute_barrier(cmd)

			Delta_Push :: struct {
				n_qk, n_v, d_head, repeat_mode, gate_is_sigmoid, alpha_offset: u32,
				batch_size, z_stride, z_offset, ba_stride, save_ckpts: u32,
				eps: f32,
			}
			dp := Delta_Push {
				n_qk            = u32(m.hp.ssm_group_count),
				n_v             = u32(m.hp.ssm_time_step_rank),
				d_head          = u32(m.hp.ssm_state_size),
				repeat_mode     = m.dn_repeat_mode,
				gate_is_sigmoid = 1,
				alpha_offset    = u32(m.hp.ssm_time_step_rank),
				batch_size      = bu,
				z_stride        = dn_z_stride,
				z_offset        = dn_z_offset,
				ba_stride       = u32(m.hp.ssm_time_step_rank * 2),
				save_ckpts      = do_ck,
				eps             = m.hp.rms_eps,
			}
			dn_r_ck := lyr.dn_rec_ckpt if do_ck != 0 else lyr.dn_rec_st
			dn_bufs := [10]cvk.Buffer_Slice {
				qkv_c_sl, z_sl, ba_sl, ba_sl,
				lyr.dn_ssm_a, lyr.dn_dt_bias, lyr.dn_ssm_norm,
				lyr.dn_rec_st, dn_o_sl, dn_r_ck,
			}
			if pf_ts do cvk.cmd_ts(ctx, cmd, u32(pf_base + 6))
			if !cvk.cmd_dispatch(ctx, cmd, m.p_dn_step, dn_bufs[:], &dp, size_of(Delta_Push), dp.n_v) do return false
			cvk.cmd_compute_barrier(cmd)
			if pf_ts {
				cvk.cmd_ts(ctx, cmd, u32(pf_base + 7))
				pf_dn_wrote = true
			}

			if !quant.gpu_gemv(qb, ctx, cmd, lyr.dn_ssm_out, dn_o_sl, blk_o_sl, bu, 1.0, false) do return false
			cvk.cmd_compute_barrier(cmd)
		} else {
			// --- Qwen Sparse Attention (QSA) ---
			seq_len_b0 := start_pos + 1
			n_pool_b0  := seq_len_b0 / 4
			n_pool_max := (start_pos + bu) / 4
			top_pools  := m.idx_top_k / 4
			use_sparse := (n_pool_b0 > top_pools)

			// Wave 1 (parallel): Q/K/V + idx_k_proj + (if sparse) idx_q_proj!
			if !quant.gpu_gemv(qb, ctx, cmd, lyr.idx_k_proj, cur_sl, idx_kr_sl, bu, 1.0, false) do return false
			if !quant.gpu_gemv(qb, ctx, cmd, lyr.attn_q,     cur_sl, qg_sl,     bu, 1.0, false) do return false
			if !quant.gpu_gemv(qb, ctx, cmd, lyr.attn_k,     cur_sl, k_sl,      bu, 1.0, false) do return false
			if !quant.gpu_gemv(qb, ctx, cmd, lyr.attn_v,     cur_sl, v_sl,      bu, 1.0, false) do return false
			if use_sparse {
				if !quant.gpu_gemv(qb, ctx, cmd, lyr.idx_q_proj, cur_sl, idx_q_sl, bu, 1.0, false) do return false
			}
			cvk.cmd_compute_barrier(cmd)

			// Wave 2 (parallel): qsa_pool + qk_rope + (if sparse) qsa_qnorm!
			do_ck: u32 = 1 if (save_verify_ckpts && m.mtp_enabled) else 0
			Qsa_Pool_Push :: struct { idx_dim, rope_dim, pos, batch_size, save_ckpts: u32, freq_base, eps: f32, mpos_base: u32 }
			pp := Qsa_Pool_Push{idx_dim = idx_dim, rope_dim = rope_dim, pos = start_pos, batch_size = bu, save_ckpts = do_ck, freq_base = m.hp.rope_freq_base, eps = m.hp.rms_eps, mpos_base = mpos_base}
			ring_ck := lyr.idx_ring_ckpt if do_ck != 0 else lyr.idx_raw_ring
			pool_bufs := [6]cvk.Buffer_Slice{idx_kr_sl, lyr.idx_k_norm, lyr.idx_raw_ring, lyr.idx_pool_cache, ring_ck, mpos_sl}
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

			// Wave 3 (parallel): kv_write + first GPU sub-batch of qsa_index!
			Kv_Write_Push :: struct { n_kv, head_dim, pos, use_f16: u32 }
			kwp := Kv_Write_Push{n_kv = n_kv_heads, head_dim = head_dim, pos = start_pos, use_f16 = 1 if m.kv_use_f16 else 0}
			kw_bufs := [4]cvk.Buffer_Slice{k_sl, v_sl, lyr.k_cache, lyr.v_cache}
			if !cvk.cmd_dispatch(ctx, cmd, m.p_kv_write, kw_bufs[:], &kwp, size_of(Kv_Write_Push), n_kv_heads * (head_dim / 32), 2, bu) do return false

			sel_sl := idx_sc_sl
			n_steps := seq_len_b0

			if use_sparse {
				// Pure-GPU QSA Top-K selection: zero CPU sync, zero PCIe readback, full B=256 up to 256k+ ctx!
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
					n_h        = n_heads,
					n_kv       = n_kv_heads,
					start_pos  = start_pos,
					batch_size = bu,
					use_f16    = 1 if m.kv_use_f16 else 0,
					scale      = 1.0 / math.sqrt(f32(head_dim)),
				}
				pf_bufs := [5]cvk.Buffer_Slice{q_sl, gate_sl, lyr.k_cache, lyr.v_cache, attn_o_sl}
				if !cvk.cmd_dispatch(ctx, cmd, m.p_qsa_prefill, pf_bufs[:], &pfp, size_of(Qsa_Prefill_Push), n_kv_heads, (bu + 3) / 4, 1) do return false
				cvk.cmd_compute_barrier(cmd)
			} else if head_dim == 256 && (n_heads / n_kv_heads) <= 8 {
				Qsa_Split_Push :: struct { n_h, n_kv, head_dim, n_steps, use_f16, use_sparse, n_splits: u32, scale: f32 }
				sp := Qsa_Split_Push {
					n_h        = n_heads,
					n_kv       = n_kv_heads,
					head_dim   = head_dim,
					n_steps    = n_steps,
					use_f16    = 1 if m.kv_use_f16 else 0,
					use_sparse = 1 if use_sparse else 0,
					n_splits   = n_splits,
					scale      = 1.0 / math.sqrt(f32(head_dim)),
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
			} else {
				Qsa_Attn_Push :: struct { n_h, n_kv, head_dim, n_steps, use_f16, use_sparse: u32, scale: f32 }
				ap := Qsa_Attn_Push {
					n_h        = n_heads,
					n_kv       = n_kv_heads,
					head_dim   = head_dim,
					n_steps    = n_steps,
					use_f16    = 1 if m.kv_use_f16 else 0,
					use_sparse = 1 if use_sparse else 0,
					scale      = 1.0 / math.sqrt(f32(head_dim)),
				}
				at_bufs := [6]cvk.Buffer_Slice{q_sl, gate_sl, lyr.k_cache, lyr.v_cache, sel_sl, attn_o_sl}
				if !cvk.cmd_dispatch(ctx, cmd, m.p_qsa_attn, at_bufs[:], &ap, size_of(Qsa_Attn_Push), n_heads, bu, 1) do return false
				cvk.cmd_compute_barrier(cmd)
			}

			if !quant.gpu_gemv(qb, ctx, cmd, lyr.attn_output, attn_o_sl, blk_o_sl, bu, 1.0, false) do return false
			cvk.cmd_compute_barrier(cmd)
		}

		// Post-Attention HC Combine
		if !cmd_hc_combine_batch(ctx, cmd, m, blk_o_sl, blk_o_sl, 0.0, bu) do return false

		// Pre-FFN HC Mix -> cur_buf[B, 2048]
		if !cmd_hc_mix_batch(ctx, qb, cmd, m, res_sl, lyr.hc_ffn_norm, lyr.hc_ffn_down_inj, lyr.hc_ffn_up, bu, lyr.hc_ffn_inj) do return false

		// MoE Router logits [B, 256] + Shared Expert Gate [B]
		if !quant.gpu_gemv(qb, ctx, cmd, lyr.router_w,       cur_sl, rtr_sl, bu, 1.0, false) do return false
		if !quant.gpu_gemv(qb, ctx, cmd, lyr.shexp_gate_inp, cur_sl, shg_sl, bu, 1.0, false) do return false
		cvk.cmd_compute_barrier(cmd)

		// GPU-routed resident hits (CHUD_GPU_ROUTE=1, 2 <= B <= 4): plan here, hits on an aux cmd right behind.
		gpu_rt := moe_gpu_route_ok(&m.moe_cache, qb, u16(l), batch_b, top_k, m.hp.expert_count, lyr.ram_experts)
		if gpu_rt {
			if !moe_record_route_plan(&m.moe_cache, ctx, cmd, u16(l), rtr_sl, batch_b, top_k) do return false
			c_rt := vk.BufferCopy{srcOffset = 64, dstOffset = RB_ROUTE_OFF, size = 256}
			vk.CmdCopyBuffer(cmd, m.moe_cache.route_buf.handle, ctx.readback_buf.handle, 1, &c_rt)
		}

		// Copy cur_buf + router_logits + shexp_gate into HOST_CACHED readback_buf in one shot!
		c_cur := vk.BufferCopy{srcOffset = 0, dstOffset = RB_CUR_OFF, size = vk.DeviceSize(bu * d_model * size_of(f32))}
		c_rtr := vk.BufferCopy{srcOffset = 0, dstOffset = RB_RTR_OFF, size = vk.DeviceSize(bu * u32(m.hp.expert_count) * size_of(f32))}
		c_shg := vk.BufferCopy{srcOffset = 0, dstOffset = RB_SHG_OFF, size = vk.DeviceSize(bu * size_of(f32))}
		vk.CmdCopyBuffer(cmd, m.cur_buf.handle, ctx.readback_buf.handle, 1, &c_cur)
		vk.CmdCopyBuffer(cmd, m.router_logits_buf.handle, ctx.readback_buf.handle, 1, &c_rtr)
		vk.CmdCopyBuffer(cmd, m.shexp_gate_buf.handle, ctx.readback_buf.handle, 1, &c_shg)

		if pf_ts {
			if m.moe_cache.pf_gpu.dispatch do cvk.dprof_end(ctx, 0)
			cvk.cmd_ts(ctx, cmd, u32(pf_base + 1), {.BOTTOM_OF_PIPE})
		}
		if dec_ts do cvk.dprof_end(ctx, 0)
		t_sub0 := time.now()
		if gpu_rt {
			aux, a_ok := cvk.begin_aux(ctx)
			if !a_ok do return false
			sh := Shared_Expert_GPU{enabled = true, gate = lyr.shexp_gate, up = lyr.shexp_up, down = lyr.shexp_down, scale = 1.0}
			d0 := lyr.ram_experts[0]
			if !moe_record_gpu_hits(&m.moe_cache, ctx, qb, aux, d0.gate_fmt, d0.down_fmt, cur_sl, blk_o_sl, shg_sl, sh, batch_b) do return false
			rv, s_ok := cvk.end_and_submit_compute_with_aux(ctx, aux)
			if !s_ok || !cvk.wait_route(ctx, rv) do return false
		} else {
			if !cvk.end_and_submit_compute(ctx) do return false
		}
		moe_cache_mark_synced(&m.moe_cache)
		{
			t_sub1 := time.now()
			rec_us := time.duration_microseconds(time.diff(t_lyr0, t_sub0))
			wait_us := time.duration_microseconds(time.diff(t_sub0, t_sub1))
			if lyr.is_recurrent {
				prof.dn_rec_us[pbk] += rec_us
				prof.dn_wait_us[pbk] += wait_us
			} else {
				prof.at_rec_us[pbk] += rec_us
				prof.at_wait_us[pbk] += wait_us
			}
		}
		if dec_ts do cvk.dprof_collect(ctx, 0)
		if pf_ts {
			cvk.dprof_collect(ctx, 0) // dense L done
			cvk.dprof_collect(ctx, 1) // and therefore MoE L-1 too
			if pf_prev_base >= 0 do pf_ts_collect(ctx, pf_prev_base, m.moe_cache.pf_gpu.wrote, &pf_iv)
			pf_prev_base = pf_base
			m.moe_cache.pf_gpu.base = pf_base
			m.moe_cache.pf_gpu.wrote = {true, false, false, pf_dn_wrote}
		}
		t_route0 := time.now()
		// For l >= 1, both ple_rebar (consumed at l==1) and prev_rebar_miss (consumed in hc_combine above) are done!
		// Resetting the 32 MiB ReBAR ring here guarantees B=256 prefill never overflows ReBAR.
		if l >= 1 {
			cvk.reset_rebar_ring(ctx)
		}

		// Read directly from HOST_CACHED readback_buf (zero mem.copy of cur_host / router_host!)
		rb_base := uintptr(ctx.readback_buf.mapped)
		cur_rb := (cast([^]f32)(rb_base + uintptr(RB_CUR_OFF)))[:int(bu * d_model)]
		rtr_rb := (cast([^]f32)(rb_base + uintptr(RB_RTR_OFF)))[:batch_b * m.hp.expert_count]

		if gpu_rt {
			rt_rb := (cast([^]u32)(rb_base + uintptr(RB_ROUTE_OFF)))[:64]
			for i in 0 ..< len(gpu_hit) do gpu_hit[i] = false
			for a in 0 ..< batch_b * top_k {
				v := rt_rb[a]
				eids_batch[a] = u16(v & 0xFFFF)
				ewts_batch[a] = transmute(f32)rt_rb[32 + a]
				if (v >> 16) & 1 != 0 do gpu_hit[v & 0xFFFF] = true
			}
		} else {
			for b in 0 ..< batch_b {
				r_sl := rtr_rb[b * m.hp.expert_count : (b + 1) * m.hp.expert_count]
				route_top_k(r_sl, top_k, eids_batch[b * top_k : (b + 1) * top_k], ewts_batch[b * top_k : (b + 1) * top_k])
			}
		}

		t_moe0 := time.now()
		prof.route_us[pbk] += time.duration_microseconds(time.diff(t_route0, t_moe0))
		if lyr.is_recurrent {
			prof.rec_us[pbk] += time.duration_microseconds(time.diff(t_lyr0, t_moe0))
		} else {
			prof.attn_us[pbk] += time.duration_microseconds(time.diff(t_lyr0, t_moe0))
		}

		rebar_miss: cvk.Buffer_Slice
		has_miss: bool
		moe_ok: bool

		if batch_b == 1 {
			shexp_logit := (cast(^f32)(rb_base + uintptr(RB_SHG_OFF)))^
			shexp_desc := Shared_Expert_GPU {
				enabled = true,
				gate    = lyr.shexp_gate,
				up      = lyr.shexp_up,
				down    = lyr.shexp_down,
				scale   = 1.0 / (1.0 + math.exp(-shexp_logit)),
			}
			rebar_miss, has_miss, moe_ok = moe_forward_layer_ext(
				&m.moe_cache, ctx, qb, pool, u16(l),
				cur_sl, cur_rb[:d_model], blk_o_sl,
				eids_batch[:top_k], ewts_batch[:top_k], lyr.ram_experts,
				shexp_desc,
				add_to_y = false, fuse_rebar_out = true, max_promotions = 2, async_chain = true,
				cpu_ram_experts = lyr.cpu_ram_experts,
			)
		} else {
			shexp_desc := Shared_Expert_GPU {
				enabled = true,
				gate    = lyr.shexp_gate,
				up      = lyr.shexp_up,
				down    = lyr.shexp_down,
				scale   = 1.0,
			}
			cpu_exps := lyr.cpu_ram_experts if (batch_b < 8 || m.cpu_gguf_prefill) else nil
			rebar_miss, has_miss, moe_ok = moe_forward_prefill(
				&m.moe_cache, ctx, qb, pool, u16(l),
				batch_b, top_k,
				cur_sl, cur_rb[:batch_b * int(d_model)], blk_o_sl,
				shg_sl,
				eids_batch, ewts_batch, lyr.ram_experts,
				shexp_desc,
				async_chain = true,
				cpu_ram_experts = cpu_exps,
				gpu_hit = gpu_hit if gpu_rt else nil,
			)
		}
		if !moe_ok do return false
		prof.moe_us[pbk] += time.duration_microseconds(time.since(t_moe0))

		prev_ffn_pending = true
		prev_rebar_miss = rebar_miss
		prev_has_miss = has_miss
	}

	// 3. Final layer's FFN hc_combine + (optional) final-token output_hc_mix + output.weight (Q6_K) -> logits
	t_head0 := time.now()
	m.moe_cache.pf_gpu.base = -1
	cvk.reset_descriptor_pool(ctx)
	cmd, c_ok := cvk.begin_compute(ctx)
	if !c_ok do return false
	if pf_ts {
		cvk.cmd_ts_reset(ctx, cmd, 2, PF_TS_HEAD)
		cvk.cmd_ts(ctx, cmd, PF_TS_HEAD, {.TOP_OF_PIPE})
	}

	if prev_ffn_pending {
		cvk.cmd_compute_barrier(cmd) // serialize after async MoE 39 writes to blk_o_sl!
		extra_sl := prev_rebar_miss if prev_has_miss else blk_o_sl
		extra_sc: f32 = 1.0 if prev_has_miss else 0.0
		if !cmd_hc_combine_batch(ctx, cmd, m, blk_o_sl, extra_sl, extra_sc, bu) do return false
	}

	use_gpu_topk := compute_all_logits && m.mtp_enabled && !greedy_argmax && topk_sampler != nil
	topk_k := sampler_gpu_topk_k(topk_sampler, m.vocab_size) if use_gpu_topk else 0

	if compute_all_logits && m.mtp_enabled {
		// Batched output head for all B <= MTP_MAX_DRAFT+1 verify positions!
		all_log_sl := cvk.buffer_full_slice(&m.mtp_verify_logits_buf)
		if !cmd_hc_mix_batch(ctx, qb, cmd, m, res_sl, m.out_hc_norm, m.out_hc_down, m.out_hc_up, bu) do return false
		if !quant.gpu_gemv(qb, ctx, cmd, m.output_w, cur_sl, all_log_sl, bu, 1.0, false) do return false
		cvk.cmd_compute_barrier(cmd)
		if !cmd_apply_logits_penalty(ctx, cmd, m, all_log_sl, topk_sampler, batch_b, tokens, true) do return false

		if greedy_argmax {
			vs := m.vocab_size
			am_bufs := [2]cvk.Buffer_Slice{all_log_sl, cvk.buffer_sub_slice(&ctx.readback_buf, 0, vk.DeviceSize(bu * 256 * 2 * size_of(u32)))}
			if !cvk.cmd_dispatch(ctx, cmd, m.p_logits_argmax, am_bufs[:], &vs, size_of(u32), 256, bu, 1) do return false
		} else if use_gpu_topk && topk_k > 0 {
			Topk_Push :: struct { vocab_size, k_val, n_wgs: u32 }
			tp := Topk_Push{vocab_size = m.vocab_size, k_val = u32(topk_k), n_wgs = GPU_TOPK_WGS}
			out_bytes := vk.DeviceSize(bu * GPU_TOPK_WGS * u32(topk_k) * size_of(Logits_Topk_Pair))
			tk_bufs := [2]cvk.Buffer_Slice{all_log_sl, cvk.buffer_sub_slice(&ctx.readback_buf, 0, out_bytes)}
			if !cvk.cmd_dispatch(ctx, cmd, m.p_logits_topk, tk_bufs[:], &tp, size_of(Topk_Push), GPU_TOPK_WGS, bu, 1) do return false
		} else {
			log_bytes := vk.DeviceSize(bu * m.vocab_size * size_of(f32))
			cp_log := vk.BufferCopy{srcOffset = 0, dstOffset = 0, size = log_bytes}
			vk.CmdCopyBuffer(cmd, m.mtp_verify_logits_buf.handle, ctx.readback_buf.handle, 1, &cp_log)
		}
	} else if compute_last_logits {
		last_res_off := vk.DeviceSize((bu - 1) * hc_dim * size_of(f32))
		last_res_sl  := cvk.buffer_sub_slice(&m.res_hc_buf, last_res_off, vk.DeviceSize(hc_dim * size_of(f32)))
		if !cmd_hc_mix_batch(ctx, qb, cmd, m, last_res_sl, m.out_hc_norm, m.out_hc_down, m.out_hc_up, 1) do return false
		if !quant.gpu_gemv(qb, ctx, cmd, m.output_w, cur_sl, logits_sl, 1, 1.0, false) do return false
		cvk.cmd_compute_barrier(cmd)

		log_bytes := vk.DeviceSize(m.vocab_size * size_of(f32))
		cp_log := vk.BufferCopy{srcOffset = 0, dstOffset = 0, size = log_bytes}
		vk.CmdCopyBuffer(cmd, m.logits_buf.handle, ctx.readback_buf.handle, 1, &cp_log)
	}

	if pf_ts do cvk.cmd_ts(ctx, cmd, PF_TS_HEAD + 1, {.BOTTOM_OF_PIPE})
	if !cvk.end_and_submit_compute(ctx) do return false
	moe_cache_mark_synced(&m.moe_cache)
	if pf_ts {
		cvk.dprof_collect(ctx, 1) // last layer's MoE
		if pf_prev_base >= 0 do pf_ts_collect(ctx, pf_prev_base, m.moe_cache.pf_gpu.wrote, &pf_iv)
		t: [2]f64
		if cvk.ts_read_us(ctx, t[:], PF_TS_HEAD) do append(&pf_iv, Pf_Interval{t[0], t[1], 4})
		pf_ts_finish(&m.moe_cache.pf_gpu, pf_iv[:])
	}

	if compute_all_logits && m.mtp_enabled {
		if greedy_argmax {
			for b in 0 ..< batch_b {
				m.mtp_verify_argmax[b] = reduce_argmax_readback(ctx.readback_buf.mapped, b)
			}
		} else if use_gpu_topk && topk_k > 0 {
			per_tok := GPU_TOPK_WGS * topk_k
			pairs_all := (cast([^]Logits_Topk_Pair)ctx.readback_buf.mapped)[:batch_b * per_tok]
			for b in 0 ..< batch_b {
				m.mtp_verify_dists[b] = build_sampler_dist_from_topk(topk_sampler, pairs_all[b * per_tok : (b + 1) * per_tok], topk_k)
			}
		} else {
			mem.copy(raw_data(m.mtp_verify_logits_host), ctx.readback_buf.mapped, int(bu * m.vocab_size * size_of(f32)))
			copy(m.logits_host, m.mtp_verify_logits_host[int(bu - 1) * int(m.vocab_size) : int(bu) * int(m.vocab_size)])
		}
	} else if compute_last_logits {
		mem.copy(raw_data(m.logits_host), ctx.readback_buf.mapped, int(m.vocab_size * size_of(f32)))
	}
	prof.head_us[pbk] += time.duration_microseconds(time.since(t_head0))

	// Keep blk.40 MTP KV cache + pending_h in sync with trunk during prefill / non-verify steps!
	if run_mtp_sync && m.mtp_enabled {
		t_mtp0 := time.now()
		if !qwen4_mtp_sync_trunk_batch(ctx, qb, pool, m, tokens, start_pos) {
			return false
		}
		prof.mtp_us[pbk] += time.duration_microseconds(time.since(t_mtp0))
	}
	return true
}

qwen4_forward_batch :: proc(
	ctx: ^cvk.Context,
	qb: ^quant.Quant_Backend,
	pool: ^cpu.Thread_Pool,
	m: ^Qwen4_Model,
	tokens: []u32,
	start_pos: u32,
	compute_last_logits: bool,
) -> bool {
	return qwen4_forward_batch_ext(ctx, qb, pool, m, tokens, start_pos, compute_last_logits, false, false, true)
}

qwen4_forward_token :: proc(
	ctx: ^cvk.Context,
	qb: ^quant.Quant_Backend,
	pool: ^cpu.Thread_Pool,
	m: ^Qwen4_Model,
	token_id: u32,
	pos: u32,
	compute_logits: bool,
) -> bool {
	toks := [1]u32{token_id}
	return qwen4_forward_batch(ctx, qb, pool, m, toks[:], pos, compute_logits)
}

// Prefill an arbitrary-length prompt using B<=256 microbatches (both dense <=2052 and batched QSA sparse >2052!).
qwen4_prefill :: proc(
	ctx: ^cvk.Context,
	qb: ^quant.Quant_Backend,
	pool: ^cpu.Thread_Pool,
	m: ^Qwen4_Model,
	prompt_ids: []u32,
	start_pos: u32 = 0,
	compute_last_logits := true,
) -> bool {
	n := len(prompt_ids)
	live_stats_begin(m, .Prefill, n)
	ple_prefetch_start(m, prompt_ids)
	sparse_start := m.idx_top_k + 4 // first pos where (pos+1)/4 > idx_top_k/4
	i := 0
	for i < n {
		if abort_requested() do return false
		pos := start_pos + u32(i)
		rem := n - i
		chunk: int
		if pos < sparse_start {
			max_dense := int(sparse_start - pos)
			chunk = min(rem, min(m.prefill_chunk, max_dense))
		} else {
			// GPU qsa_index + qsa_topk sub-batches internally, so a full chunk works even at 256k+ ctx!
			chunk = min(rem, m.prefill_chunk)
		}
		is_last := (i + chunk == n) && compute_last_logits
		if !qwen4_forward_batch(ctx, qb, pool, m, prompt_ids[i : i + chunk], pos, is_last) {
			return false
		}
		i += chunk
		live_stats_tick(m, i, int(start_pos) + i)
	}
	return true
}

// Lightweight host snapshot of mutable recurrent state (~63 MiB: PLE conv + 30x DeltaNet + 10x QSA raw ring).
// KV cache and QSA pool cache are purely append-only by `pos`, so rewinding `pos` requires zero KV copying!
Qwen4_State_Snapshot :: struct {
	valid:         bool,
	tokens:        [dynamic]u32,
	ple_prev_toks: [2]i32,
	ple_conv_st:   []u8,
	dn_conv_st:    [][]u8,
	dn_rec_st:     [][]u8,
	idx_raw_ring:  [][]u8,
	mtp_pending_h: []u8,
	mtp_idx_ring:  []u8,
	logits_last:   []f32,
}

qwen4_snapshot_destroy :: proc(snap: ^Qwen4_State_Snapshot) {
	delete(snap.tokens)
	delete(snap.ple_conv_st)
	for s in snap.dn_conv_st do delete(s)
	delete(snap.dn_conv_st)
	for s in snap.dn_rec_st do delete(s)
	delete(snap.dn_rec_st)
	for s in snap.idx_raw_ring do delete(s)
	delete(snap.idx_raw_ring)
	delete(snap.mtp_pending_h)
	delete(snap.mtp_idx_ring)
	delete(snap.logits_last)
	snap^ = {} // clear the freed slices too: qwen4_save_snapshot reuses any buffer whose length is non-zero
}

qwen4_save_snapshot :: proc(ctx: ^cvk.Context, m: ^Qwen4_Model, tokens: []u32, snap: ^Qwen4_State_Snapshot) -> bool {
	if snap.valid {
		clear(&snap.tokens)
	} else {
		snap.tokens = make([dynamic]u32, 0, len(tokens))
		snap.dn_conv_st = make([][]u8, m.n_layers)
		snap.dn_rec_st = make([][]u8, m.n_layers)
		snap.idx_raw_ring = make([][]u8, m.n_layers)
		snap.logits_last = make([]f32, len(m.logits_host))
		for l in 0 ..< m.n_layers {
			lyr := &m.layers[l]
			if lyr.has_ple && len(snap.ple_conv_st) == 0 {
				snap.ple_conv_st = make([]u8, int(lyr.ple_conv_st.range))
			}
			if lyr.is_recurrent {
				snap.dn_conv_st[l] = make([]u8, int(lyr.dn_conv_st.range))
				snap.dn_rec_st[l]  = make([]u8, int(lyr.dn_rec_st.range))
			} else {
				snap.idx_raw_ring[l] = make([]u8, int(lyr.idx_raw_ring.range))
			}
		}
		if m.mtp_enabled {
			snap.mtp_pending_h = make([]u8, int(m.mtp_pending_h_buf.size))
			snap.mtp_idx_ring  = make([]u8, int(m.mtp_layer.idx_raw_ring.range))
		}
	}
	append(&snap.tokens, ..tokens)
	snap.ple_prev_toks = m.ple_prev_toks
	copy(snap.logits_last, m.logits_host)

	for l in 0 ..< m.n_layers {
		lyr := &m.layers[l]
		if lyr.has_ple {
			if !cvk.download_bytes(ctx, lyr.ple_conv_st, raw_data(snap.ple_conv_st), lyr.ple_conv_st.range) do return false
		}
		if lyr.is_recurrent {
			if !cvk.download_bytes(ctx, lyr.dn_conv_st, raw_data(snap.dn_conv_st[l]), lyr.dn_conv_st.range) do return false
			if !cvk.download_bytes(ctx, lyr.dn_rec_st,  raw_data(snap.dn_rec_st[l]),  lyr.dn_rec_st.range)  do return false
		} else {
			if !cvk.download_bytes(ctx, lyr.idx_raw_ring, raw_data(snap.idx_raw_ring[l]), lyr.idx_raw_ring.range) do return false
		}
	}
	if m.mtp_enabled {
		if !cvk.download_bytes(ctx, cvk.buffer_full_slice(&m.mtp_pending_h_buf), raw_data(snap.mtp_pending_h), m.mtp_pending_h_buf.size) do return false
		if !cvk.download_bytes(ctx, m.mtp_layer.idx_raw_ring, raw_data(snap.mtp_idx_ring), m.mtp_layer.idx_raw_ring.range) do return false
	}
	snap.valid = true
	return true
}

qwen4_restore_snapshot :: proc(ctx: ^cvk.Context, m: ^Qwen4_Model, snap: ^Qwen4_State_Snapshot) -> bool {
	if !snap.valid do return false
	m.ple_prev_toks = snap.ple_prev_toks
	m.mtp_catchup_cnt = 0
	copy(m.logits_host, snap.logits_last)
	for l in 0 ..< m.n_layers {
		lyr := &m.layers[l]
		if lyr.has_ple {
			if !cvk.upload_bytes(ctx, lyr.ple_conv_st, raw_data(snap.ple_conv_st), lyr.ple_conv_st.range) do return false
		}
		if lyr.is_recurrent {
			if !cvk.upload_bytes(ctx, lyr.dn_conv_st, raw_data(snap.dn_conv_st[l]), lyr.dn_conv_st.range) do return false
			if !cvk.upload_bytes(ctx, lyr.dn_rec_st,  raw_data(snap.dn_rec_st[l]),  lyr.dn_rec_st.range)  do return false
		} else {
			if !cvk.upload_bytes(ctx, lyr.idx_raw_ring, raw_data(snap.idx_raw_ring[l]), lyr.idx_raw_ring.range) do return false
		}
	}
	if m.mtp_enabled && len(snap.mtp_pending_h) > 0 {
		if !cvk.upload_bytes(ctx, cvk.buffer_full_slice(&m.mtp_pending_h_buf), raw_data(snap.mtp_pending_h), m.mtp_pending_h_buf.size) do return false
		if !cvk.upload_bytes(ctx, m.mtp_layer.idx_raw_ring, raw_data(snap.mtp_idx_ring), m.mtp_layer.idx_raw_ring.range) do return false
	}
	qwen4_mpos_sync(m, snap.tokens[:])
	return true
}
