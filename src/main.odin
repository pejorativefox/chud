package chud

import "core:fmt"
import "core:math"
import "core:os"
import "core:strconv"
import "core:strings"
import "core:time"
import vk "vendor:vulkan"

import "cpu"
import "gguf"
import "model"
import "quant"
import "server"
import "tokenizer"
import cvk "vk"

CLI_Args :: struct {
	test_vk:       bool,
	test_gguf:     bool,
	test_quant:    bool,
	test_moe:      bool,
	vk_validation: bool,
	model_path:    string,
	prompt:        string,
	max_tokens:    int,
	ctx_size:      int,
	moe_cache_mib:     int,
	moe_cache_mib_set: bool,
	threads:       int,
	greedy:        bool,
	kv_f16:        bool,
	chat:          bool,
	bench:         bool,
	temp:              f32,
	top_p:             f32,
	top_k:             int,
	presence_penalty:  f32,
	frequency_penalty: f32,
	repeat_penalty:    f32,
	repeat_last_n:     int,
	serve:             bool,
	host:          string,
	port:          int,
	alias:            string,
	mtp_draft:        int,
	parity_check:     bool,
	stats_interval:   f64,    // seconds; < 0 = default (3 s with --serve, off otherwise)
	reasoning_effort: string, // default Qwen4 --serve reasoning effort ("off", "low", "high", "xhigh")
}

parse_args :: proc() -> CLI_Args {
	a := CLI_Args {
		max_tokens    = 64,
		ctx_size      = 4096,
		moe_cache_mib = 256,
		threads       = 8,
		temp              = 0.7,
		top_p             = 0.95,
		top_k             = 20,
		presence_penalty  = 0.0,
		frequency_penalty = 0.0,
		repeat_penalty    = 1.0,
		repeat_last_n     = 256,
		host              = "127.0.0.1",
		port          = 8095,
		mtp_draft        = 3,
		stats_interval   = -1,
		reasoning_effort = "high",
	}
	args := os.args[1:]
	for i := 0; i < len(args); i += 1 {
		switch args[i] {
		case "--test-vk":
			a.test_vk = true
		case "--test-gguf":
			a.test_gguf = true
		case "--test-quant":
			a.test_quant = true
		case "--test-moe-cache":
			a.test_moe = true
		case "--parity-check":
			a.parity_check = true
		case "--vk-validation":
			a.vk_validation = true
		case "--greedy":
			a.greedy = true
		case "--kv-f16":
			a.kv_f16 = true
		case "--chat":
			a.chat = true
		case "--bench":
			a.bench = true
		case "--serve":
			a.serve = true
		case "--host":
			if i + 1 < len(args) { i += 1; a.host = args[i] }
		case "--port":
			if i + 1 < len(args) { i += 1; a.port, _ = strconv.parse_int(args[i]) }
		case "--alias":
			if i + 1 < len(args) { i += 1; a.alias = args[i] }
		case "--mtp":
			if i + 1 < len(args) { i += 1; a.mtp_draft, _ = strconv.parse_int(args[i]) }
		case "--stats-interval":
			if i + 1 < len(args) { i += 1; a.stats_interval, _ = strconv.parse_f64(args[i]) }
		case "--reasoning-effort":
			if i + 1 < len(args) { i += 1; a.reasoning_effort = args[i] }
		case "--model":
			if i + 1 < len(args) { i += 1; a.model_path = args[i] }
		case "--prompt":
			if i + 1 < len(args) { i += 1; a.prompt = args[i] }
		case "--max-tokens":
			if i + 1 < len(args) { i += 1; a.max_tokens, _ = strconv.parse_int(args[i]) }
		case "--ctx-size":
			if i + 1 < len(args) { i += 1; a.ctx_size, _ = strconv.parse_int(args[i]) }
		case "--moe-cache-mib":
			if i + 1 < len(args) { i += 1; a.moe_cache_mib, _ = strconv.parse_int(args[i]); a.moe_cache_mib_set = true }
		case "--threads":
			if i + 1 < len(args) { i += 1; a.threads, _ = strconv.parse_int(args[i]) }
		case "--temp":
			if i + 1 < len(args) { i += 1; v, _ := strconv.parse_f32(args[i]); a.temp = v }
		case "--top-p":
			if i + 1 < len(args) { i += 1; v, _ := strconv.parse_f32(args[i]); a.top_p = v }
		case "--top-k":
			if i + 1 < len(args) { i += 1; a.top_k, _ = strconv.parse_int(args[i]) }
		case "--presence-penalty":
			if i + 1 < len(args) { i += 1; v, _ := strconv.parse_f32(args[i]); a.presence_penalty = v }
		case "--frequency-penalty":
			if i + 1 < len(args) { i += 1; v, _ := strconv.parse_f32(args[i]); a.frequency_penalty = v }
		case "--repeat-penalty":
			if i + 1 < len(args) { i += 1; v, _ := strconv.parse_f32(args[i]); a.repeat_penalty = v }
		case "--repeat-last-n":
			if i + 1 < len(args) { i += 1; a.repeat_last_n, _ = strconv.parse_int(args[i]) }
		case "--help", "-h":
			print_usage()
			os.exit(0)
		case:
			fmt.eprintf("Unknown argument: %s\n", args[i])
			print_usage()
			os.exit(1)
		}
	}
	return a
}

print_usage :: proc() {
	fmt.println("chud — Odin + Vulkan 1.3 (RDNA 1 Wave32) + Zen 3 AVX2 LLM Inference Engine")
	fmt.println("Usage:")
	fmt.println("  ./chud --test-vk [--vk-validation]")
	fmt.println("  ./chud --test-quant")
	fmt.println("  ./chud --test-moe-cache [--moe-cache-mib 256] [--threads 8]")
	fmt.println("  ./chud --model <path.gguf> --prompt \"...\" [--max-tokens 64] [--greedy] [--temp 0.7] [--top-p 0.95] [--top-k 20] [--presence-penalty 0] [--frequency-penalty 0] [--repeat-penalty 1.0] [--repeat-last-n 256] [--kv-f16] [--ctx-size 4096] [--mtp 3] [--chat] [--bench] [--stats-interval 3]")
	fmt.println("  ./chud --model <path.gguf> --serve [--host 127.0.0.1] [--port 8095] [--alias qwen4-35b] [--ctx-size 131072] [--moe-cache-mib 3072] [--mtp 3] [--threads 8] [--temp 1.0] [--top-p 0.95] [--top-k 20] [--presence-penalty 0] [--frequency-penalty 0] [--repeat-penalty 1.0] [--repeat-last-n 256] [--reasoning-effort high] [--stats-interval 3]")
}

run_test_vk :: proc(ctx: ^cvk.Context) -> bool {
	fmt.println("=== [test-vk] Vulkan 1.3 RDNA 1 Runtime Verification ===")
	major := (ctx.api_version >> 22) & 0x7f
	minor := (ctx.api_version >> 12) & 0x3ff
	patch := ctx.api_version & 0xfff
	fmt.printf("Device:           %s (vendor=0x%04x, dev=0x%04x, Vulkan %d.%d.%d)\n",
		ctx.device_name, ctx.vendor_id, ctx.device_id, major, minor, patch)
	fmt.printf("Subgroups:        default=%d, range=[%d, %d], wave32_lock=%v\n",
		ctx.default_subgroup_size, ctx.min_subgroup_size, ctx.max_subgroup_size, ctx.wave32_supported)
	fmt.printf("VRAM / ReBAR:     VRAM=%d MiB, ReBAR=%v (%d MiB)\n",
		ctx.vram_heap_bytes / (1024 * 1024), ctx.has_rebar, ctx.rebar_heap_bytes / (1024 * 1024))
	fmt.printf("Queues:           compute_qf=%d, dedicated_transfer=%v\n",
		ctx.compute_queue_family, ctx.has_dedicated_transfer)
	fmt.printf("Limits:           maxComputeSharedMemorySize=%d KB, maxStorageBufferRange=%d MiB\n",
		ctx.limits.maxComputeSharedMemorySize / 1024, ctx.limits.maxStorageBufferRange / (1024 * 1024))

	if !ctx.wave32_supported {
		fmt.eprintln("[FAIL] Wave32 subgroup locking not supported!")
		return false
	}

	// Test 1: Async Transfer Queue -> Timeline Semaphore -> Compute Queue Wave32 Probe Shader
	N :: 32
	host_in: [N]f32
	expected_sum: f32 = 0
	for i in 0 ..< N {
		host_in[i] = f32(i + 1) * 0.5
		expected_sum += host_in[i]
	}

	in_buf, ok1 := cvk.create_buffer(ctx, N * size_of(f32), .VRAM_LOCAL)
	if !ok1 do return false
	defer cvk.destroy_buffer(ctx, &in_buf)

	Probe_Out :: struct {
		subgroup_size:  u32,
		workgroup_size: u32,
		num_subgroups:  u32,
		sum_val:        f32,
		f16_test:       f32,
	}
	out_buf, ok2 := cvk.create_buffer(ctx, size_of(Probe_Out), .VRAM_LOCAL)
	if !ok2 do return false
	defer cvk.destroy_buffer(ctx, &out_buf)

	sig_val, up_ok := cvk.upload_async_timeline(ctx, cvk.buffer_full_slice(&in_buf), &host_in[0], N * size_of(f32))
	if !up_ok {
		fmt.eprintln("[FAIL] Async timeline upload failed")
		return false
	}

	pipe, p_ok := cvk.get_pipeline(ctx, "probe_wave32", 2, size_of(u32), true)
	if !p_ok do return false

	cvk.reset_descriptor_pool(ctx)
	cmd, c_ok := cvk.begin_compute(ctx)
	if !c_ok do return false

	pc_n: u32 = N
	bufs := [2]cvk.Buffer_Slice{cvk.buffer_full_slice(&in_buf), cvk.buffer_full_slice(&out_buf)}
	if !cvk.cmd_dispatch(ctx, cmd, pipe, bufs[:], &pc_n, size_of(u32), 1, 1, 1) do return false
	if !cvk.end_and_submit_compute(ctx, sig_val) do return false

	res: Probe_Out
	if !cvk.download_bytes(ctx, cvk.buffer_full_slice(&out_buf), &res, size_of(Probe_Out)) do return false

	fmt.printf("Wave32 Probe:     gl_SubgroupSize=%d, wg_size=%d, num_sg=%d, sum=%.4f (exp %.4f), f16=%.2f (exp 14.00)\n",
		res.subgroup_size, res.workgroup_size, res.num_subgroups, res.sum_val, expected_sum, res.f16_test)

	if res.subgroup_size != 32 || res.num_subgroups != 1 || math.abs(res.sum_val - expected_sum) > 1e-4 || math.abs(res.f16_test - 14.0) > 1e-3 {
		fmt.eprintln("[FAIL] Wave32 probe mismatch!")
		return false
	}

	// Test 2: ReBAR direct-write -> Compute shader readback (zero staging copy!)
	cvk.reset_rebar_ring(ctx)
	host_in2: [N]f32
	expected_sum2: f32 = 0
	for i in 0 ..< N {
		host_in2[i] = f32(i + 1) * 1.25
		expected_sum2 += host_in2[i]
	}
	rebar_slice := cvk.rebar_write(ctx, &host_in2[0], N * size_of(f32))

	cvk.reset_descriptor_pool(ctx)
	cmd, c_ok = cvk.begin_compute(ctx)
	if !c_ok do return false
	bufs2 := [2]cvk.Buffer_Slice{rebar_slice, cvk.buffer_full_slice(&out_buf)}
	if !cvk.cmd_dispatch(ctx, cmd, pipe, bufs2[:], &pc_n, size_of(u32), 1, 1, 1) do return false
	if !cvk.end_and_submit_compute(ctx) do return false

	res2: Probe_Out
	if !cvk.download_bytes(ctx, cvk.buffer_full_slice(&out_buf), &res2, size_of(Probe_Out)) do return false
	fmt.printf("ReBAR Direct:     sum=%.4f (exp %.4f)\n", res2.sum_val, expected_sum2)
	if math.abs(res2.sum_val - expected_sum2) > 1e-4 {
		fmt.eprintln("[FAIL] ReBAR direct-write mismatch!")
		return false
	}

	fmt.println("[PASS] Vulkan 1.3 RDNA 1 Wave32 + ReBAR + Async Transfer Timeline verified!")
	return true
}

run_model :: proc(ctx: ^cvk.Context, args: CLI_Args) -> bool {
	g, g_ok := gguf.load(args.model_path)
	if !g_ok do return false
	defer gguf.unload(&g)

	tok, t_ok := tokenizer.load_from_gguf(&g)
	if !t_ok do return false
	defer tokenizer.destroy(&tok)

	qb, qb_ok := quant.backend_init(ctx)
	if !qb_ok do return false
	defer quant.backend_destroy(ctx, &qb)

	if g.arch == "qwen4exp" {
		return run_model_qwen4(ctx, &g, &tok, &qb, args)
	}
	if g.arch != "qwen35" {
		fmt.eprintf("[ERROR] Architecture '%s' is not yet supported.\n", g.arch)
		return false
	}

	m, m_ok := model.qwen35_load(ctx, &g, args.ctx_size, args.kv_f16)
	if !m_ok do return false
	defer model.qwen35_destroy(ctx, &m)

	if args.serve {
		alias := args.alias if len(args.alias) > 0 else "qwen35-4b"
		st := server.Server_State {
			cfg      = server.Server_Config{
				host        = args.host,
				port        = args.port,
				model_alias = alias,
				is_qwen4    = false,
				sampling    = server.Sampling_Defaults{
					temperature       = args.temp,
					top_p             = args.top_p,
					top_k             = args.top_k,
					greedy            = args.greedy,
					presence_penalty  = args.presence_penalty,
					frequency_penalty = args.frequency_penalty,
					repeat_penalty    = args.repeat_penalty,
					repeat_last_n     = args.repeat_last_n,
				},
			},
			ctx      = ctx,
			qb       = &qb,
			tok      = &tok,
			q35      = &m,
		}
		return server.run_http_server(&st)
	}

	prompt_text := args.prompt if len(args.prompt) > 0 else "The capital of France is"
	if args.chat {
		prompt_text = fmt.tprintf("<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", prompt_text)
	}
	prompt_ids := tokenizer.encode(&tok, prompt_text)
	defer delete(prompt_ids)
	if len(prompt_ids) == 0 {
		fmt.eprintln("[ERROR] Empty prompt after tokenization")
		return false
	}

	sampler := model.sampler_init(
		args.greedy, args.temp, args.top_p, args.top_k,
		presence_penalty  = args.presence_penalty,
		frequency_penalty = args.frequency_penalty,
		repeat_penalty    = args.repeat_penalty,
		repeat_last_n     = args.repeat_last_n,
	)
	defer model.sampler_destroy(&sampler)
	model.sampler_seed_tokens(&sampler, prompt_ids)

	// Prefill prompt tokens
	t_pre := time.now()
	for i in 0 ..< len(prompt_ids) {
		is_last := (i == len(prompt_ids) - 1)
		if !model.qwen35_forward_token(ctx, &qb, &m, prompt_ids[i], u32(i), is_last) {
			return false
		}
	}
	pre_ms := time.duration_milliseconds(time.since(t_pre))

	// Decode tokens
	if !args.bench {
		fmt.print(prompt_text)
	}
	gen_count := 0
	t_dec := time.now()
	next_id := model.sample_logits(&sampler, m.logits_host)
	pos := u32(len(prompt_ids))

	for gen_count < args.max_tokens {
		piece := tokenizer.decode_token(&tok, next_id)
		if !args.bench {
			fmt.print(piece)
		}
		gen_count += 1
		if next_id == tok.eos_id || (tok.has_im_tokens && next_id == tok.im_end_id) {
			break
		}
		if gen_count >= args.max_tokens || pos >= m.max_ctx {
			break
		}
		if !model.qwen35_forward_token(ctx, &qb, &m, next_id, pos, true) {
			return false
		}
		model.sampler_accept_token(&sampler, next_id)
		pos += 1
		next_id = model.sample_logits(&sampler, m.logits_host)
	}
	dec_ms := time.duration_milliseconds(time.since(t_dec))
	if !args.bench {
		fmt.println()
	}

	pre_tps := f64(len(prompt_ids)) / max(pre_ms / 1000.0, 1e-6)
	dec_toks := max(gen_count - 1, 1)
	dec_tps := f64(dec_toks) / max(dec_ms / 1000.0, 1e-6)
	fmt.printf("[perf] prefill: %d tok in %.1f ms (%.2f tok/s) | decode: %d tok in %.1f ms (%.2f tok/s)\n",
		len(prompt_ids), pre_ms, pre_tps, gen_count, dec_ms, dec_tps)
	return true
}

// Teacher-forced logit parity: B=1 decode (twice, to measure the run-to-run noise floor from MoE cache
// state, i.e. GPU-hit vs AVX2-miss evaluation) vs the batched B=MTP_MAX_DRAFT verify path, on the same tokens.
run_parity_check_qwen4 :: proc(
	ctx: ^cvk.Context,
	qb: ^quant.Quant_Backend,
	pool: ^cpu.Thread_Pool,
	m: ^model.Qwen4_Model,
	prompt_ids: []u32,
	max_tokens: int,
) -> bool {
	if !m.mtp_enabled {
		fmt.eprintln("[parity] needs MTP enabled (--mtp >= 1) for the batched all-logits verify path")
		return false
	}
	CHUNK :: model.MTP_MAX_DRAFT
	n := max(CHUNK, (max_tokens / CHUNK) * CHUNK)
	vocab := int(m.vocab_size)
	pos0 := u32(len(prompt_ids))

	argmax :: proc(l: []f32) -> int {
		best := 0
		for v, i in l do if v > l[best] do best = i
		return best
	}

	snap: model.Qwen4_State_Snapshot
	defer model.qwen4_snapshot_destroy(&snap)
	if !model.qwen4_save_snapshot(ctx, m, prompt_ids, &snap) do return false

	seq := make([]u32, n + 1)
	defer delete(seq)
	logits := [3][]f32{make([]f32, n * vocab), make([]f32, n * vocab), make([]f32, n * vocab)}
	defer for l in logits do delete(l)

	seq[0] = u32(argmax(m.logits_host))
	for pass in 0 ..< 3 {
		if pass > 0 {
			if !model.qwen4_restore_snapshot(ctx, m, &snap) do return false
		}
		if pass < 2 {
			for i in 0 ..< n {
				if !model.qwen4_forward_token(ctx, qb, pool, m, seq[i], pos0 + u32(i), true) do return false
				copy(logits[pass][i * vocab : (i + 1) * vocab], m.logits_host)
				if pass == 0 do seq[i + 1] = u32(argmax(m.logits_host))
			}
		} else {
			for i := 0; i < n; i += CHUNK {
				if !model.qwen4_forward_batch_ext(ctx, qb, pool, m, seq[i : i + CHUNK], pos0 + u32(i),
					compute_last_logits = false, compute_all_logits = true, save_verify_ckpts = false, run_mtp_sync = false) {
					return false
				}
				copy(logits[2][i * vocab : (i + CHUNK) * vocab], m.mtp_verify_logits_host[:CHUNK * vocab])
			}
		}
	}

	report :: proc(name: string, a, b: []f32, n, vocab: int) {
		worst, sum_max: f32 = 0, 0
		agree := 0
		min_flip_margin: f32 = 1e30
		for i in 0 ..< n {
			la := a[i * vocab : (i + 1) * vocab]
			lb := b[i * vocab : (i + 1) * vocab]
			mx: f32 = 0
			for v, k in la do mx = max(mx, abs(v - lb[k]))
			worst = max(worst, mx)
			sum_max += mx
			ia, ib := argmax(la), argmax(lb)
			if ia == ib {
				agree += 1
			} else {
				min_flip_margin = min(min_flip_margin, abs(la[ia] - la[ib]))
			}
		}
		fmt.printf("[parity] %-22s max|dlogit|=%.4f mean_pos_max=%.4f argmax_agree=%d/%d", name, worst, sum_max / f32(n), agree, n)
		if agree < n do fmt.printf(" (flipped top-2 margin in ref: %.4f)", min_flip_margin)
		fmt.println()
	}
	fmt.printf("[parity] %d teacher-forced tokens from pos %d, verify chunk B=%d\n", n, pos0, CHUNK)
	report("B=1 vs B=1 (noise)", logits[0], logits[1], n, vocab)
	report(fmt.tprintf("B=1 vs B=%d verify", CHUNK), logits[0], logits[2], n, vocab)
	return true
}

run_model_qwen4 :: proc(
	ctx: ^cvk.Context,
	g: ^gguf.GGUF_File,
	tok: ^tokenizer.Tokenizer,
	qb: ^quant.Quant_Backend,
	args: CLI_Args,
) -> bool {
	pool := cpu.pool_init(args.threads)
	defer cpu.pool_destroy(pool)

	cache_mib := args.moe_cache_mib if args.moe_cache_mib_set else 3072
	mtp_k := clamp(args.mtp_draft, 0, model.MTP_MAX_DRAFT)
	m, m_ok := model.qwen4_load(ctx, g, args.ctx_size, cache_mib, args.kv_f16, enable_mtp = (mtp_k > 0))
	if !m_ok do return false
	defer model.qwen4_destroy(ctx, &m)

	stats_s := args.stats_interval
	if stats_s < 0 do stats_s = 3.0 if args.serve else 0.0
	m.live.interval = time.Duration(stats_s * f64(time.Second))

	if args.serve {
		alias := args.alias if len(args.alias) > 0 else "qwen4-35b"
		st := server.Server_State {
			cfg         = server.Server_Config{
				host                     = args.host,
				port                     = args.port,
				model_alias              = alias,
				is_qwen4                 = true,
				mtp_draft                = mtp_k if m.mtp_enabled else 0,
				stats_interval_s         = stats_s,
				default_reasoning_effort = args.reasoning_effort,
				sampling                 = server.Sampling_Defaults{
					temperature       = args.temp,
					top_p             = args.top_p,
					top_k             = args.top_k,
					greedy            = args.greedy,
					presence_penalty  = args.presence_penalty,
					frequency_penalty = args.frequency_penalty,
					repeat_penalty    = args.repeat_penalty,
					repeat_last_n     = args.repeat_last_n,
				},
			},
			ctx         = ctx,
			qb          = qb,
			tok         = tok,
			pool        = pool,
			q4          = &m,
			live_tokens = make([dynamic]u32, 0, 8192),
		}
		defer {
			delete(st.live_tokens)
			model.qwen4_snapshot_destroy(&st.prev_prompt_snap)
			model.qwen4_snapshot_destroy(&st.sys_snap)
		}
		return server.run_http_server(&st)
	}

	prompt_text := args.prompt if len(args.prompt) > 0 else "The capital of France is"
	if args.chat {
		prompt_text = fmt.tprintf("<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", prompt_text)
	}
	prompt_ids := tokenizer.encode(tok, prompt_text)
	defer delete(prompt_ids)
	if len(prompt_ids) == 0 {
		fmt.eprintln("[ERROR] Empty prompt after tokenization")
		return false
	}

	sampler := model.sampler_init(
		args.greedy, args.temp, args.top_p, args.top_k,
		presence_penalty  = args.presence_penalty,
		frequency_penalty = args.frequency_penalty,
		repeat_penalty    = args.repeat_penalty,
		repeat_last_n     = args.repeat_last_n,
	)
	defer model.sampler_destroy(&sampler)
	model.sampler_seed_tokens(&sampler, prompt_ids)

	// Prefill prompt tokens (batched B=64 microbatches!)
	t_pre := time.now()
	if !model.qwen4_prefill(ctx, qb, pool, &m, prompt_ids) {
		return false
	}
	pre_ms := time.duration_milliseconds(time.since(t_pre))
	if args.bench {
		fmt.println("[prof] --- prefill ---")
		model.qwen4_prof_print(&m)
	}
	model.qwen4_prof_reset(&m)

	if args.parity_check {
		return run_parity_check_qwen4(ctx, qb, pool, &m, prompt_ids, args.max_tokens)
	}

	if !args.bench {
		fmt.print(prompt_text)
	}
	gen_count := 0
	t_dec := time.now()
	next_id := model.sample_logits(&sampler, m.logits_host)
	pos := u32(len(prompt_ids))
	model.live_stats_begin(&m, .Decode, args.max_tokens)

	for gen_count < args.max_tokens {
		piece := tokenizer.decode_token(tok, next_id)
		if !args.bench {
			fmt.print(piece)
		}
		gen_count += 1
		if next_id == tok.eos_id || (tok.has_im_tokens && next_id == tok.im_end_id) {
			break
		}
		if gen_count >= args.max_tokens || pos >= m.max_ctx {
			break
		}

		if m.mtp_enabled && mtp_k > 0 {
			rem_after := args.max_tokens - gen_count
			k_step := min(mtp_k, max(0, rem_after - 1))
			sres, sok := model.qwen4_mtp_step(
				ctx, qb, pool, &m, &sampler, next_id, pos, k_step,
				tok.eos_id, tok.im_end_id, tok.has_im_tokens,
			)
			if !sok do return false
			pos += u32(sres.n_committed)

			hit_stop := false
			for j in 1 ..< sres.n_committed {
				acc_id := sres.committed[j]
				acc_piece := tokenizer.decode_token(tok, acc_id)
				if !args.bench {
					fmt.print(acc_piece)
				}
				gen_count += 1
				if acc_id == tok.eos_id || (tok.has_im_tokens && acc_id == tok.im_end_id) || gen_count >= args.max_tokens {
					hit_stop = true
					break
				}
			}
			if hit_stop || pos >= m.max_ctx {
				break
			}
			next_id = sres.next_cur_tok
		} else {
			if !model.qwen4_forward_token(ctx, qb, pool, &m, next_id, pos, true) {
				return false
			}
			model.sampler_accept_token(&sampler, next_id)
			pos += 1
			next_id = model.sample_logits(&sampler, m.logits_host)
		}
		model.live_stats_tick(&m, gen_count, int(pos))
		// Per-step scratch (token pieces, MoE bucketing/group tables) lives in the temp arena; nothing
		// temp-allocated outlives one step here, so reset it to keep RSS flat during long decodes.
		free_all(context.temp_allocator)
	}
	dec_ms := time.duration_milliseconds(time.since(t_dec))
	if !args.bench {
		fmt.println()
	}

	st := m.moe_cache.stats
	hit_rate := 100.0 * f64(st.gpu_hits) / f64(max(st.total_routed, 1))
	pre_tps := f64(len(prompt_ids)) / max(pre_ms / 1000.0, 1e-6)
	dec_toks := max(gen_count - 1, 1)
	dec_tps := f64(dec_toks) / max(dec_ms / 1000.0, 1e-6)
	fmt.printf("[perf] prefill: %d tok in %.1f ms (%.2f tok/s) | decode: %d tok in %.1f ms (%.2f tok/s)\n",
		len(prompt_ids), pre_ms, pre_tps, gen_count, dec_ms, dec_tps)
	if m.mtp_enabled && m.mtp_stats.steps > 0 {
		ms := m.mtp_stats
		acc_pct := 100.0 * f64(ms.total_accepted) / f64(max(ms.total_drafted, 1))
		tok_per_step := f64(ms.total_accepted + ms.steps) / f64(ms.steps)
		sf := f64(ms.steps) * 1000.0
		fmt.printf("[mtp]  steps=%d | drafted=%d | accepted=%d (%.1f%%) | avg_tok/step=%.2f | draft=%.1fms verify=%.1fms rb=%.1fms catchup=%.1fms /step\n",
			ms.steps, ms.total_drafted, ms.total_accepted, acc_pct, tok_per_step,
			ms.draft_us / sf, ms.verify_us / sf, ms.rollback_us / sf, ms.catchup_us / sf)
	}
	model.qwen4_prof_print(&m)
	fmt.printf("[moe]  routed=%d | gpu_hits=%d (%.1f%%) | fetched=%d (%.1f%%) | cpu_misses=%d | promotions=%d | evictions=%d | admit_rej=%d | avg_gpu=%.1fms/tok avg_cpu=%.1fms/tok\n",
		st.total_routed, st.gpu_hits, hit_rate, st.fetch_hits, 100.0 * f64(st.fetch_hits) / f64(max(st.total_routed, 1)),
		st.cpu_misses, st.promotions, st.evictions, st.admit_rejects,
		(st.gpu_time_us / 1000.0) / f64(len(prompt_ids) + dec_toks),
		(st.cpu_time_us / 1000.0) / f64(len(prompt_ids) + dec_toks))
	return true
}

run_test_gguf :: proc(path: string, prompt: string) -> bool {
	fmt.printf("=== [test-gguf] Loading %s ===\n", path)
	g, ok := gguf.load(path)
	if !ok do return false
	defer gguf.unload(&g)

	hp := gguf.read_hparams(&g)
	fmt.printf("Shards: %d | Tensors: %d | Arch: %s | Layers: %d | Dim: %d | FF: %d\n",
		len(g.shards), len(g.tensors), hp.arch, hp.block_count, hp.embedding_length, hp.feed_forward_length)
	fmt.printf("Heads: Q=%d KV=%d Klen=%d Vlen=%d RoPE=%d (base=%.0f) FullAttnEvery=%d\n",
		hp.head_count, hp.head_count_kv, hp.key_length, hp.value_length, hp.rope_dim_count, hp.rope_freq_base, hp.full_attention_interval)
	fmt.printf("SSM: conv=%d state=%d groups=%d dt_rank=%d inner=%d | Experts=%d (top %d)\n",
		hp.ssm_conv_kernel, hp.ssm_state_size, hp.ssm_group_count, hp.ssm_time_step_rank, hp.ssm_inner_size, hp.expert_count, hp.expert_used_count)

	tok, t_ok := tokenizer.load_from_gguf(&g)
	if !t_ok do return false
	defer tokenizer.destroy(&tok)

	sample_prompt := prompt if len(prompt) > 0 else "The capital of France is"
	ids := tokenizer.encode(&tok, sample_prompt)
	defer delete(ids)
	roundtrip := tokenizer.decode(&tok, ids)
	defer delete(roundtrip)

	fmt.printf("Vocab: %d | EOS=%d | im_start=%d | im_end=%d\n",
		len(tok.tokens), tok.eos_id, tok.im_start_id, tok.im_end_id)
	fmt.printf("Prompt:    %q\n", sample_prompt)
	fmt.printf("Token IDs: %v\n", ids)
	fmt.printf("Roundtrip: %q\n", roundtrip)
	if roundtrip != sample_prompt {
		fmt.eprintln("[FAIL] Tokenizer roundtrip mismatch!")
		return false
	}
	fmt.println("[PASS] GGUF mmap loader + BPE tokenizer verified!")
	return true
}

main :: proc() {
	args := parse_args()

	if !args.test_vk && !args.test_gguf && !args.test_quant && !args.test_moe && len(args.model_path) == 0 {
		print_usage()
		return
	}

	if args.test_gguf {
		if len(args.model_path) == 0 {
			fmt.eprintln("--test-gguf requires --model <path>")
			os.exit(1)
		}
		if !run_test_gguf(args.model_path, args.prompt) {
			os.exit(1)
		}
		if !args.test_vk && !args.test_quant && !args.test_moe do return
	}

	ctx, vk_ok := cvk.init_context(args.vk_validation)
	if !vk_ok {
		os.exit(1)
	}
	defer cvk.destroy_context(&ctx)

	if args.test_vk {
		if !run_test_vk(&ctx) {
			os.exit(1)
		}
	}
	if args.test_quant {
		if !run_test_quant(&ctx, args.threads) {
			os.exit(1)
		}
	}
	if args.test_moe {
		if !run_test_moe_cache(&ctx, args.moe_cache_mib, args.threads) {
			os.exit(1)
		}
	}
	if len(args.model_path) > 0 {
		if !run_model(&ctx, args) {
			os.exit(1)
		}
	}
}
