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
import "safetensors"
import "server"
import "telemetry"
import "tokenizer"
import cvk "vk"

CLI_Args :: struct {
	test_vk:       bool,
	test_gguf:        bool,
	test_safetensors: bool,
	test_quant:       bool,
	test_exl3:        bool,
	test_moe:         bool,
	vk_validation:    bool,
	model_path:       string,
	ple_gguf:         string,
	cpu_gguf_fallback: bool,
	prompt:        string,
	max_tokens:    int,
	ctx_size:      int,
	moe_cache_mib:     int,
	moe_cache_mib_set: bool,
	prefill_chunk:     int, // tokens per prefill microbatch (model.DEFAULT_PREFILL_CHUNK); sizes VRAM scratch at load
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
	dashboard:        bool,   // --dashboard: interactive TUI that launches JSON profiles in-process
	profiles_dir:     string, // --profiles <dir> for the dashboard (default "profiles")
	vision:           bool,   // --vision: CPU vision encoder (EXL3 safetensors model.visual.*), images via the chat API
	image_max_tokens: int,    // --image-max-tokens: per-image cap (area <= N * 32 * 32 px)
	test_vision:      bool,   // --test-vision [image]: CPU-only encoder self-test + timing (no Vulkan)
	test_vision_img:  string,
}

default_args :: proc() -> CLI_Args {
	return CLI_Args {
		max_tokens    = 64,
		ctx_size      = 4096,
		moe_cache_mib = 256,
		prefill_chunk = model.DEFAULT_PREFILL_CHUNK,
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
		image_max_tokens = model.DEFAULT_IMAGE_MAX_TOKENS,
	}
}

parse_args :: proc() -> CLI_Args {
	a := default_args()
	args := os.args[1:]

	// --profile <file.json> supplies the base config (and env); any other flag overrides it.
	from_profile := false
	for i := 0; i + 1 < len(args); i += 1 {
		if args[i] != "--profile" do continue
		p := profile_load(args[i + 1])
		if p.err != "" {
			fmt.eprintf("[ERROR] Profile %s: %s\n", args[i + 1], p.err)
			os.exit(1)
		}
		profile_apply_env(&p)
		a = p.args
		a.serve = false // decided below: serve unless --prompt (or an explicit --serve)
		from_profile = true
		break
	}

	for i := 0; i < len(args); i += 1 {
		switch args[i] {
		case "--profile":
			i += 1
		case "--dashboard":
			a.dashboard = true
		case "--profiles":
			if i + 1 < len(args) { i += 1; a.profiles_dir = args[i] }
		case "--test-vk":
			a.test_vk = true
		case "--test-gguf":
			a.test_gguf = true
		case "--test-safetensors":
			a.test_safetensors = true
		case "--test-quant":
			a.test_quant = true
		case "--test-exl3":
			a.test_exl3 = true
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
		case "--ple-gguf":
			if i + 1 < len(args) { i += 1; a.ple_gguf = args[i] }
		case "--cpu-gguf-fallback":
			a.cpu_gguf_fallback = true
		case "--vision":
			a.vision = true
		case "--image-max-tokens":
			if i + 1 < len(args) { i += 1; a.image_max_tokens, _ = strconv.parse_int(args[i]) }
		case "--test-vision":
			a.test_vision = true
			if i + 1 < len(args) && !strings.has_prefix(args[i + 1], "--") { i += 1; a.test_vision_img = args[i] }
		case "--prompt":
			if i + 1 < len(args) { i += 1; a.prompt = args[i] }
		case "--max-tokens":
			if i + 1 < len(args) { i += 1; a.max_tokens, _ = strconv.parse_int(args[i]) }
		case "--ctx-size":
			if i + 1 < len(args) { i += 1; a.ctx_size, _ = strconv.parse_int(args[i]) }
		case "--prefill-chunk":
			if i + 1 < len(args) { i += 1; a.prefill_chunk, _ = strconv.parse_int(args[i]) }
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
	// A profile describes a server; it only runs as a one-shot CLI generation when given --prompt.
	a.serve = from_profile && len(a.prompt) == 0 || a.serve
	return a
}

print_usage :: proc() {
	fmt.println("chud — Odin + Vulkan 1.3 (RDNA 1 Wave32) + Zen 3 AVX2 LLM Inference Engine")
	fmt.println("Usage:")
	fmt.println("  ./chud --dashboard [--profiles profiles]   # TUI: launch/stop JSON profiles, live stats")
	fmt.println("  ./chud --profile profiles/<name>.json [any flag to override]")
	fmt.println("  ./chud --test-vk [--vk-validation]")
	fmt.println("  ./chud --test-quant")
	fmt.println("  ./chud --test-exl3")
	fmt.println("  ./chud --test-safetensors --model <exl3_dir>")
	fmt.println("  ./chud --test-vision [image.png|jpg] --model <exl3_dir> [--image-max-tokens 576] [--threads 8]   # CPU only")
	fmt.println("  ./chud --model <exl3_dir> --ple-gguf <shard1.gguf> --serve --vision [--image-max-tokens 576]   # images via image_url data: URLs")
	fmt.println("  ./chud --test-moe-cache [--moe-cache-mib 256] [--threads 8]")
	fmt.println("  ./chud --model <path.gguf> --prompt \"...\" [--max-tokens 64] [--greedy] [--temp 0.7] [--top-p 0.95] [--top-k 20] [--presence-penalty 0] [--frequency-penalty 0] [--repeat-penalty 1.0] [--repeat-last-n 256] [--kv-f16] [--ctx-size 4096] [--mtp 3] [--chat] [--bench] [--stats-interval 3]")
	fmt.println("  ./chud --model <path.gguf> --serve [--host 127.0.0.1] [--port 8095] [--alias qwen4-35b] [--ctx-size 131072] [--moe-cache-mib 3072] [--prefill-chunk 256] [--mtp 3] [--threads 8] [--temp 1.0] [--top-p 0.95] [--top-k 20] [--presence-penalty 0] [--frequency-penalty 0] [--repeat-penalty 1.0] [--repeat-last-n 256] [--reasoning-effort high] [--stats-interval 3]")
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
	if os.is_dir(args.model_path) {
		if len(args.ple_gguf) == 0 {
			fmt.eprintln("[ERROR] EXL3 safetensors directory requires --ple-gguf <qwen4-shard1.gguf> for IQ4_NL PLE + tokenizer")
			return false
		}
		sf, sf_ok := safetensors.load_dir(args.model_path)
		if !sf_ok do return false
		defer safetensors.unload(&sf)

		g, g_ok := gguf.load(args.ple_gguf)
		if !g_ok do return false
		defer gguf.unload(&g)

		tok, t_ok := tokenizer.load_from_gguf(&g)
		if !t_ok do return false
		defer tokenizer.destroy(&tok)

		qb, qb_ok := quant.backend_init(ctx)
		if !qb_ok do return false
		defer quant.backend_destroy(ctx, &qb)

		return run_model_qwen4(ctx, &g, &tok, &qb, args, &sf)
	}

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
	telemetry.set_loaded({
		alias = args.alias if len(args.alias) > 0 else "qwen35-4b", arch = "qwen35",
		kv = "F16" if args.kv_f16 else "Q4_0", host = args.host, port = args.port, ctx_max = int(m.max_ctx),
		vram = {weights = u64(m.weight_pool.total_used), state = u64(m.state_pool.total_used)},
	})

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
	sf: ^safetensors.Safetensors_Model = nil,
) -> bool {
	pool := cpu.pool_init(args.threads)
	defer cpu.pool_destroy(pool)

	cache_mib := args.moe_cache_mib if args.moe_cache_mib_set else 3072
	mtp_k := clamp(args.mtp_draft, 0, model.MTP_MAX_DRAFT)
	model.prefill_chunk = clamp(args.prefill_chunk, model.MIN_PREFILL_CHUNK, model.MAX_PREFILL_TOKENS)
	if model.prefill_chunk != model.DEFAULT_PREFILL_CHUNK {
		fmt.printf("[qwen4] prefill chunk = %d tokens\n", model.prefill_chunk)
	}
	m: model.Qwen4_Model
	m_ok: bool
	if sf != nil {
		m, m_ok = model.qwen4_load_exl3(ctx, sf, g, args.ctx_size, cache_mib, args.kv_f16, enable_mtp = (mtp_k > 0), cpu_gguf_fallback = args.cpu_gguf_fallback)
	} else {
		m, m_ok = model.qwen4_load(ctx, g, args.ctx_size, cache_mib, args.kv_f16, enable_mtp = (mtp_k > 0))
	}
	if !m_ok do return false
	defer model.qwen4_destroy(ctx, &m)

	if args.vision {
		if sf == nil {
			fmt.eprintln("[ERROR] --vision needs the EXL3 safetensors model (its model.visual.* tower); GGUF models are text only")
			return false
		}
		pad_id, has_pad := tok.token_to_id["<|image_pad|>"]
		if !has_pad {
			fmt.eprintln("[ERROR] tokenizer has no <|image_pad|> token")
			return false
		}
		m.vision = model.vision_load(sf, pool, pad_id, args.image_max_tokens)
		if m.vision == nil do return false
	}
	defer model.vision_destroy(m.vision)

	stats_s := args.stats_interval
	if stats_s < 0 do stats_s = 3.0 if args.serve else 0.0
	m.live.interval = time.Duration(stats_s * f64(time.Second))

	telemetry.set_loaded({
		alias     = args.alias if len(args.alias) > 0 else "qwen4-35b",
		arch      = "qwen4exp (EXL3)" if sf != nil else "qwen4exp",
		kv        = "F16" if args.kv_f16 else "Q4_0",
		host      = args.host,
		port      = args.port,
		ctx_max   = int(m.max_ctx),
		mtp_k     = mtp_k if m.mtp_enabled else 0,
		moe_slots = m.moe_cache.num_slots,
		mtp_slots = m.mtp_moe_cache.num_slots,
		vram      = {
			weights   = u64(m.weight_pool.total_used),
			state     = u64(m.state_pool.total_used),
			ckpt      = u64(m.ckpt_pool.total_used),
			moe_cache = u64(m.moe_cache.slab_alloc.total_used),
			mtp_cache = u64(m.mtp_moe_cache.slab_alloc.total_used),
		},
	})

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
		// Persistent system-prompt checkpoints, keyed by everything that changes the cached state's layout or meaning.
		fp := server.pc_fingerprint("qwen4-prefix-v1", args.model_path, args.ple_gguf, "kv_f16" if args.kv_f16 else "kv_q4_0")
		server.pc_init(&st.pcache, fp, model.qwen4_state_blob_size(&m))
		defer {
			delete(st.live_tokens)
			for &ts in st.turn_snaps do model.qwen4_snapshot_destroy(&ts.snap)
			server.pc_destroy(&st.pcache)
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
		model.qwen4_dprof_print(ctx, &m)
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
	model.qwen4_decode_dprof_print(ctx, &m)
	fmt.printf("[moe]  routed=%d | gpu_hits=%d (%.1f%%) | fetched=%d (%.1f%%) | cpu_misses=%d | promotions=%d | evictions=%d | admit_rej=%d | avg_gpu=%.1fms/tok avg_cpu=%.1fms/tok\n",
		st.total_routed, st.gpu_hits, hit_rate, st.fetch_hits, 100.0 * f64(st.fetch_hits) / f64(max(st.total_routed, 1)),
		st.cpu_misses, st.promotions, st.evictions, st.admit_rejects,
		(st.gpu_time_us / 1000.0) / f64(len(prompt_ids) + dec_toks),
		(st.cpu_time_us / 1000.0) / f64(len(prompt_ids) + dec_toks))
	return true
}

run_test_exl3 :: proc(ctx: ^cvk.Context) -> bool {
	fmt.println("=== [test-exl3] EXL3 Wave32 GPU vs Zen 3 AVX2 Parity (K=2,3,4,6,8 x mcg/mul1 x B=1,2,4,7,8,33,64 x split_k=1,2) ===")
	ROWS :: 256
	COLS :: 512
	MAX_B :: 64

	// Deterministic pseudo-random helper
	rng_state: u64 = 0x5EED1234CAFEBABE
	next_u32 :: proc(st: ^u64) -> u32 {
		x := st^
		x ~= x << 13
		x ~= x >> 7
		x ~= x << 17
		st^ = x
		return u32(x)
	}
	f32_to_f16_bits :: proc(v: f32) -> u16 {
		// Exact round-to-nearest-even for normal small values in [-2, 2]
		bits := transmute(u32)v
		sign := u16((bits >> 16) & 0x8000)
		exp  := int((bits >> 23) & 0xFF) - 127 + 15
		mant := (bits >> 13) & 0x3FF
		if exp <= 0 do return sign
		if exp >= 31 do return sign | 0x7C00
		return sign | u16(exp << 10) | u16(mant)
	}

	x_host  := make([]f32, MAX_B * COLS)
	xh_host := make([]f32, MAX_B * COLS)
	suh_f16 := make([]u16, COLS)
	svh_f16 := make([]u16, ROWS)
	y_cpu   := make([]f32, MAX_B * ROWS)
	y_gpu   := make([]f32, MAX_B * ROWS)
	defer { delete(x_host); delete(xh_host); delete(suh_f16); delete(svh_f16); delete(y_cpu); delete(y_gpu) }

	for i in 0 ..< MAX_B * COLS {
		x_host[i] = (f32(next_u32(&rng_state) & 0xFFFF) / 32768.0 - 1.0) * 0.5
	}
	for i in 0 ..< COLS {
		s := f32(1.0) if (next_u32(&rng_state) & 1) == 0 else f32(-1.0)
		suh_f16[i] = f32_to_f16_bits(s * (0.5 + f32(next_u32(&rng_state) & 0xFF) / 256.0))
	}
	for i in 0 ..< ROWS {
		s := f32(1.0) if (next_u32(&rng_state) & 1) == 0 else f32(-1.0)
		svh_f16[i] = f32_to_f16_bits(s * (0.5 + f32(next_u32(&rng_state) & 0xFF) / 256.0))
	}

	x_buf,   ok1 := cvk.create_buffer(ctx, vk.DeviceSize(MAX_B * COLS * size_of(f32)), .VRAM_LOCAL); if !ok1 do return false
	xh_buf,  ok2 := cvk.create_buffer(ctx, vk.DeviceSize(MAX_B * COLS * size_of(f32)), .VRAM_LOCAL); if !ok2 do return false
	suh_buf, ok3 := cvk.create_buffer(ctx, vk.DeviceSize(COLS * size_of(u16)), .VRAM_LOCAL);         if !ok3 do return false
	svh_buf, ok4 := cvk.create_buffer(ctx, vk.DeviceSize(ROWS * size_of(u16)), .VRAM_LOCAL);         if !ok4 do return false
	y_buf,   ok5 := cvk.create_buffer(ctx, vk.DeviceSize(MAX_B * ROWS * size_of(f32)), .VRAM_LOCAL); if !ok5 do return false
	defer {
		cvk.destroy_buffer(ctx, &x_buf); cvk.destroy_buffer(ctx, &xh_buf)
		cvk.destroy_buffer(ctx, &suh_buf); cvk.destroy_buffer(ctx, &svh_buf); cvk.destroy_buffer(ctx, &y_buf)
	}
	if !cvk.upload_bytes(ctx, cvk.buffer_full_slice(&x_buf),   raw_data(x_host),  x_buf.size)   do return false
	if !cvk.upload_bytes(ctx, cvk.buffer_full_slice(&suh_buf), raw_data(suh_f16), suh_buf.size) do return false
	if !cvk.upload_bytes(ctx, cvk.buffer_full_slice(&svh_buf), raw_data(svh_f16), svh_buf.size) do return false

	ks  := [5]int{2, 3, 4, 6, 8}
	cbs := [2]quant.Exl3_Codebook{.MCG, .MUL1}
	// B=1 gemv, 2..7 gemv4, >= 8 gemm (33: a partial second 32-token tile). These shapes are too small for
	// the routing heuristic to pick exl3_gemm, so force it.
	bs  := [7]int{1, 2, 4, 7, 8, 33, 64}
	saved_min_b := quant.exl3_gemm_min_batch
	quant.exl3_gemm_min_batch = 8
	quant.exl3_gemm_force = true
	all_pass := true

	for cb in cbs {
		cb_name := "mcg" if cb == .MCG else "mul1"
		for ka in ks {
			n_tiles := (COLS / 16) * (ROWS / 16)
			n_u32   := n_tiles * 8 * ka
			trellis := make([]u32, n_u32)
			for i in 0 ..< n_u32 do trellis[i] = next_u32(&rng_state)

			t_buf, tok := cvk.create_buffer(ctx, vk.DeviceSize(n_u32 * size_of(u32)), .VRAM_LOCAL)
			if !tok { delete(trellis); return false }
			if !cvk.upload_bytes(ctx, cvk.buffer_full_slice(&t_buf), raw_data(trellis), t_buf.size) {
				cvk.destroy_buffer(ctx, &t_buf); delete(trellis); return false
			}

			worst_err: f32 = 0
			for batch_b in bs {
				quant.avx2_exl3_fwht_in(x_host, suh_f16, xh_host, COLS, batch_b)
				quant.avx2_exl3_gemm_cols(
					raw_data(trellis), xh_host, svh_f16, y_cpu,
					ROWS, COLS, 0, ROWS / 128, batch_b, ka, cb, 1.0, false,
				)
				// The wide CPU path (B >= 5) against the 1..4-token kernels it replaces.
				if batch_b >= 5 {
					quant.avx2_exl3_set_wide_min_batch(0)
					quant.avx2_exl3_gemm_cols(
						raw_data(trellis), xh_host, svh_f16, y_gpu,
						ROWS, COLS, 0, ROWS / 128, batch_b, ka, cb, 1.0, false,
					)
					quant.avx2_exl3_set_wide_min_batch(5)
					for i in 0 ..< batch_b * ROWS {
						e := abs(y_gpu[i] - y_cpu[i])
						if e > worst_err do worst_err = e
					}
				}

				for split_k in u32(1) ..= 2 {
				cvk.reset_descriptor_pool(ctx)
				cmd, cok := cvk.begin_compute(ctx)
				if !cok { cvk.destroy_buffer(ctx, &t_buf); delete(trellis); return false }
				if !quant.gpu_exl3_matmul(
					ctx, cmd,
					cvk.buffer_full_slice(&t_buf), cvk.buffer_full_slice(&suh_buf), cvk.buffer_full_slice(&svh_buf),
					cvk.buffer_full_slice(&x_buf), cvk.buffer_full_slice(&xh_buf), cvk.buffer_full_slice(&y_buf),
					ROWS, COLS, u32(batch_b), ka, cb, 1.0, false, split_k,
				) {
					cvk.destroy_buffer(ctx, &t_buf); delete(trellis); return false
				}
				if !cvk.end_and_submit_compute(ctx) { cvk.destroy_buffer(ctx, &t_buf); delete(trellis); return false }
				if !cvk.download_bytes(ctx, cvk.buffer_full_slice(&y_buf), raw_data(y_gpu), vk.DeviceSize(batch_b * ROWS * size_of(f32))) {
					cvk.destroy_buffer(ctx, &t_buf); delete(trellis); return false
				}

				for i in 0 ..< batch_b * ROWS {
					e := abs(y_gpu[i] - y_cpu[i])
					if e > worst_err do worst_err = e
				}
				}
			}
			ok_k := worst_err < 1e-3
			if !ok_k do all_pass = false
			fmt.printf("  EXL3 %-4s K=%d  [%s]  max_abs_err=%.2e  (y[0]=%.4f)\n",
				cb_name, ka, "PASS" if ok_k else "FAIL", worst_err, y_cpu[0])
			cvk.destroy_buffer(ctx, &t_buf)
			delete(trellis)
		}
	}
	quant.exl3_gemm_min_batch = saved_min_b
	quant.exl3_gemm_force = false
	if all_pass {
		fmt.println("[PASS] All EXL3 Wave32 GPU vs Zen 3 AVX2 kernels verified!")
	}
	if all_pass && !bench_exl3_kernels(ctx) do return false
	if all_pass do bench_exl3_cpu_kernels()
	return all_pass
}

// Single-thread wall clock of the AVX2 EXL3 kernel: 1..4-token direct-dot (re-decodes per 4 tokens) vs the
// wide path (decodes once per 32 tokens), on expert shapes as hit by prefill CPU misses.
bench_exl3_cpu_kernels :: proc() {
	fmt.println("=== [test-exl3] CPU miss kernel timing (1 thread): direct-dot x4 vs wide (decode once / 32 tok) ===")
	Shape :: struct { rows, cols: int, name: string }
	shapes := [?]Shape{{512, 2048, "512x2048 (expert gate/up)"}, {2048, 512, "2048x512 (expert down)"}}
	Cfg :: struct { ka: int, cb: quant.Exl3_Codebook, name: string }
	cfgs := [?]Cfg{{2, .MCG, "mcg K=2"}, {3, .MCG, "mcg K=3"}, {3, .MUL1, "mul1 K=3"}}
	batches := [?]int{4, 5, 8, 16, 32, 64}
	defer quant.avx2_exl3_set_wide_min_batch(5)
	for sh in shapes {
		for c in cfgs {
			n_u32 := (sh.rows / 16) * (sh.cols / 16) * 8 * c.ka
			trellis := make([]u32, n_u32)
			xh := make([]f32, 64 * sh.cols)
			y := make([]f32, 64 * sh.rows)
			svh := make([]u16, sh.rows)
			defer { delete(trellis); delete(xh); delete(y); delete(svh) }
			st: u32 = 0x9E3779B9
			for i in 0 ..< n_u32 { st ~= st << 13; st ~= st >> 17; st ~= st << 5; trellis[i] = st }
			for i in 0 ..< len(xh) do xh[i] = 0.01 * f32(i % 97) - 0.48
			for i in 0 ..< len(svh) do svh[i] = 0x3C00
			for b in batches {
				us: [2]f64
				for mode in 0 ..< 2 {
					quant.avx2_exl3_set_wide_min_batch(0 if mode == 0 else 1)
					iters := max(4, 512 / b)
					quant.avx2_exl3_gemm_cols(raw_data(trellis), xh, svh, y, sh.rows, sh.cols, 0, sh.rows / 128, b, c.ka, c.cb, 1.0, false)
					t0 := time.tick_now()
					for _ in 0 ..< iters {
						quant.avx2_exl3_gemm_cols(raw_data(trellis), xh, svh, y, sh.rows, sh.cols, 0, sh.rows / 128, b, c.ka, c.cb, 1.0, false)
					}
					us[mode] = time.duration_microseconds(time.tick_since(t0)) / f64(iters)
				}
				fmt.printf("  %-26s %-8s B=%2d  direct %8.1f us  wide %8.1f us  (%.2fx)\n", sh.name, c.name, b, us[0], us[1], us[0] / us[1])
			}
		}
	}
}

// Wall-clock exl3_gemv4 vs exl3_gemm on prefill-sized shapes (random K=3 mcg trellis, 20 back-to-back dispatches).
bench_exl3_kernels :: proc(ctx: ^cvk.Context) -> bool {
	fmt.println("=== [test-exl3] prefill kernel timing: exl3_gemv4 vs exl3_gemm (K=3 mcg) ===")
	Shape :: struct { rows, cols: u32, name: string }
	shapes := [?]Shape{
		{2048, 2048, "2048x2048 (dense proj)"},
		{8192, 2048, "8192x2048 (wide in-proj)"},
		{2048, 4096, "2048x4096 (out-proj)"},
		{512, 2048, "512x2048 (expert gate/up)"},
		{2048, 512, "2048x512 (expert down)"},
	}
	batches := [?]u32{16, 32, 48, 64, 128, 256}
	ITERS :: 20
	KA :: 3
	saved := quant.exl3_gemm_min_batch
	defer quant.exl3_gemm_min_batch = saved

	for sh in shapes {
		n_u32 := (sh.rows / 16) * (sh.cols / 16) * 8 * KA
		maxb := batches[len(batches) - 1]
		t_buf, ok1 := cvk.create_buffer(ctx, vk.DeviceSize(n_u32 * 4), .VRAM_LOCAL)
		x_buf, ok2 := cvk.create_buffer(ctx, vk.DeviceSize(maxb * sh.cols * 4), .VRAM_LOCAL)
		y_buf, ok3 := cvk.create_buffer(ctx, vk.DeviceSize(maxb * sh.rows * 4), .VRAM_LOCAL)
		s_buf, ok4 := cvk.create_buffer(ctx, vk.DeviceSize(max(sh.rows, sh.cols) * 2), .VRAM_LOCAL)
		defer { cvk.destroy_buffer(ctx, &t_buf); cvk.destroy_buffer(ctx, &x_buf); cvk.destroy_buffer(ctx, &y_buf); cvk.destroy_buffer(ctx, &s_buf) }
		if !(ok1 && ok2 && ok3 && ok4) do return false
		// Contents only need to be finite: fill with a repeating pattern (fp16 0x3C00 = 1.0 for suh/svh).
		{
			host := make([]u32, int(max(n_u32, maxb * max(sh.rows, sh.cols))))
			defer delete(host)
			st: u32 = 0x9E3779B9
			for i in 0 ..< n_u32 { st ~= st << 13; st ~= st >> 17; st ~= st << 5; host[i] = st }
			if !cvk.upload_bytes(ctx, cvk.buffer_full_slice(&t_buf), raw_data(host), t_buf.size) do return false
			for i in 0 ..< maxb * sh.cols do host[i] = transmute(u32)f32(0.01 * f32(i % 97) - 0.48)
			if !cvk.upload_bytes(ctx, cvk.buffer_full_slice(&x_buf), raw_data(host), x_buf.size) do return false
			for i in 0 ..< max(sh.rows, sh.cols) / 2 do host[i] = 0x3C003C00
			if !cvk.upload_bytes(ctx, cvk.buffer_full_slice(&s_buf), raw_data(host), s_buf.size) do return false
		}
		s_sl := cvk.buffer_full_slice(&s_buf)
		for b in batches {
			ms: [3]f64 // gemv4, gemm (forced), default routing
			for kernel in 0 ..< 3 {
				quant.exl3_gemm_min_batch = 0 if kernel == 0 else (1 if kernel == 1 else saved)
				if kernel == 1 do quant.exl3_gemm_force = true
				defer quant.exl3_gemm_force = false
				for rep in 0 ..< 2 { // rep 0 warms up (pipeline creation)
					cvk.reset_descriptor_pool(ctx)
					cmd, cok := cvk.begin_compute(ctx)
					if !cok do return false
					t0 := time.tick_now()
					for _ in 0 ..< ITERS {
						if !quant.gpu_exl3_matmul(ctx, cmd, cvk.buffer_full_slice(&t_buf), s_sl, s_sl,
							cvk.buffer_full_slice(&x_buf), {}, cvk.buffer_full_slice(&y_buf), sh.rows, sh.cols, b, KA, .MCG) {
							return false
						}
						cvk.cmd_compute_barrier(cmd)
					}
					if !cvk.end_and_submit_compute(ctx) do return false
					ms[kernel] = time.duration_milliseconds(time.tick_since(t0)) / ITERS
				}
			}
			fmt.printf("  %-26s B=%3d  gemv4 %7.3f ms  gemm %7.3f ms  (%.2fx)  routed %7.3f ms\n", sh.name, b, ms[0], ms[1], ms[0] / ms[1], ms[2])
		}
	}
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

run_test_safetensors :: proc(dir_path: string) -> bool {
	fmt.printf("=== [test-safetensors] Loading %s ===\n", dir_path)
	t0 := time.now()
	sf, ok := safetensors.load_dir(dir_path)
	if !ok do return false
	defer safetensors.unload(&sf)
	ms := time.duration_milliseconds(time.since(t0))
	fmt.printf("Shards: %d | Tensors: %d | Loaded in %.1f ms\n", len(sf.shards), len(sf.tensors), ms)
	for name in ([?]string{"lm_head.trellis", "model.language_model.embed_tokens.weight", "model.language_model.layers.0.mlp.experts.0.gate_proj.trellis", "mtp.layers.0.self_attn.q_proj.trellis"}) {
		if t, found := safetensors.get_tensor(&sf, name); found {
			fmt.printf("  %-66s %v shape=%v (%d bytes)\n", name, t.dtype, t.shape[:t.n_dims], t.byte_size)
		} else {
			fmt.eprintf("[FAIL] Missing expected tensor '%s'\n", name)
			return false
		}
	}
	fmt.println("[PASS] Zero-copy safetensors mmap loader verified!")
	return true
}

// CPU only: never touches Vulkan.
run_test_vision :: proc(args: CLI_Args) -> bool {
	if !os.is_dir(args.model_path) {
		fmt.eprintln("--test-vision requires --model <exl3_dir>")
		return false
	}
	sf, sf_ok := safetensors.load_dir(args.model_path)
	if !sf_ok do return false
	defer safetensors.unload(&sf)
	pool := cpu.pool_init(args.threads)
	defer cpu.pool_destroy(pool)
	vis := model.vision_load(&sf, pool, 0, args.image_max_tokens)
	if vis == nil do return false
	defer model.vision_destroy(vis)
	return model.vision_self_test(vis, args.test_vision_img)
}

main :: proc() {
	args := parse_args()

	if args.dashboard {
		os.exit(0 if run_dashboard(args.profiles_dir if args.profiles_dir != "" else "profiles") else 1)
	}

	if !args.test_vk && !args.test_gguf && !args.test_safetensors && !args.test_quant && !args.test_exl3 && !args.test_moe && !args.test_vision && len(args.model_path) == 0 {
		print_usage()
		return
	}

	if args.test_vision {
		os.exit(0 if run_test_vision(args) else 1)
	}

	if args.test_safetensors {
		if len(args.model_path) == 0 {
			fmt.eprintln("--test-safetensors requires --model <exl3_dir>")
			os.exit(1)
		}
		if !run_test_safetensors(args.model_path) {
			os.exit(1)
		}
		if !args.test_vk && !args.test_gguf && !args.test_quant && !args.test_exl3 && !args.test_moe do return
	}

	if args.test_gguf {
		if len(args.model_path) == 0 {
			fmt.eprintln("--test-gguf requires --model <path>")
			os.exit(1)
		}
		if !run_test_gguf(args.model_path, args.prompt) {
			os.exit(1)
		}
		if !args.test_vk && !args.test_quant && !args.test_exl3 && !args.test_moe do return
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
	if args.test_exl3 {
		if !run_test_exl3(&ctx) {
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
