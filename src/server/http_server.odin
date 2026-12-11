package chud_server

import "core:fmt"
import "core:net"
import "core:strconv"
import "core:strings"
import "core:sync"
import "core:sys/linux"
import "core:time"

import "../cpu"
import "../model"
import "../quant"
import "../telemetry"
import "../tokenizer"
import cvk "../vk"

foreign import libc "system:c"
@(default_calling_convention = "c")
foreign libc {
	signal :: proc(sig: i32, handler: rawptr) -> rawptr ---
}

SIGPIPE :: i32(13)
SIG_IGN :: rawptr(uintptr(1))

Server_Config :: struct {
	host:                     string,
	port:                     int,
	model_alias:              string,
	is_qwen4:                 bool,
	mtp_draft:                int,
	stats_interval_s:         f64,    // periodic [stats] log interval during turns (0 = off)
	default_reasoning_effort: string, // fallback Qwen4 effort when omitted by client ("off", "low", "high", "xhigh")
	sampling:                 Sampling_Defaults,
}

Server_State :: struct {
	cfg:         Server_Config,
	ctx:         ^cvk.Context,
	qb:          ^quant.Quant_Backend,
	tok:         ^tokenizer.Tokenizer,
	pool:        ^cpu.Thread_Pool,
	q4:          ^model.Qwen4_Model,
	q35:         ^model.Qwen35_Model,

	// 3-level prefix cache for Qwen4 multi-turn agent sessions:
	//   L1: live_tokens (0 ms, append-only exact match)
	//   L2: turn_snaps (~4 ms, pre-generation-prompt boundaries -> hits on assistant drift AND post-abort user steering!)
	//       Several are kept so a side request that branches off the conversation (title, compaction check, ...)
	//       does not evict the main conversation's boundary: see snap_lookup.
	//   L3: pcache (persistent checkpoints inside each client's leading system block, see prefix_cache.odin)
	live_tokens: [dynamic]u32,
	turn_snaps:  [TURN_SNAP_SLOTS]Turn_Snap,
	snap_clock:  u64,
	pcache:      Prefix_Cache,
	req_counter: u64,
}

HTTP_Request :: struct {
	method: string,
	path:   string,
	body:   []u8,
}

@(private)
send_all :: proc(sock: net.TCP_Socket, data: []u8) -> bool {
	sent := 0
	for sent < len(data) {
		n, err := net.send_tcp(sock, data[sent:])
		if err != nil || n <= 0 {
			return false
		}
		sent += n
	}
	return true
}

@(private)
send_str :: proc(sock: net.TCP_Socket, s: string) -> bool {
	return send_all(sock, transmute([]u8)s)
}

@(private)
send_json_response :: proc(sock: net.TCP_Socket, status_code: int, status_text: string, body: string) {
	hdr := fmt.tprintf(
		"HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %d\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: close\r\n\r\n",
		status_code, status_text, len(body),
	)
	if send_str(sock, hdr) {
		_ = send_str(sock, body)
	}
}

@(private)
send_error_json :: proc(sock: net.TCP_Socket, status_code: int, status_text: string, msg: string) {
	b := strings.builder_make(context.temp_allocator)
	strings.write_string(&b, `{"error":{"message":`)
	write_json_string(&b, msg)
	strings.write_string(&b, `,"type":"invalid_request_error"}}`)
	send_json_response(sock, status_code, status_text, strings.to_string(b))
}

@(private)
decode_chunked_body :: proc(raw: []u8, allocator := context.allocator) -> (out: []u8, complete: bool) {
	res := make([dynamic]u8, 0, len(raw), allocator)
	i := 0
	for {
		nl := -1
		for k := i; k + 1 < len(raw); k += 1 {
			if raw[k] == '\r' && raw[k + 1] == '\n' {
				nl = k
				break
			}
		}
		if nl < 0 {
			delete(res)
			return nil, false
		}
		len_str := strings.trim_space(string(raw[i:nl]))
		if semi := strings.index_byte(len_str, ';'); semi >= 0 {
			len_str = strings.trim_space(len_str[:semi])
		}
		chunk_sz, ok := strconv.parse_uint(len_str, 16)
		if !ok {
			delete(res)
			return nil, false
		}
		i = nl + 2
		if chunk_sz == 0 {
			// Verify trailing CRLF
			if i + 2 <= len(raw) {
				return res[:], true
			}
			delete(res)
			return nil, false
		}
		if i + int(chunk_sz) + 2 > len(raw) {
			delete(res)
			return nil, false
		}
		append(&res, ..raw[i : i + int(chunk_sz)])
		i += int(chunk_sz) + 2
	}
}

@(private)
read_http_request :: proc(sock: net.TCP_Socket) -> (req: HTTP_Request, ok: bool) {
	raw := make([dynamic]u8, 0, 16384)
	defer delete(raw)
	tmp: [16384]u8

	hdr_end := -1
	content_len := -1
	is_chunked := false

	for {
		if hdr_end >= 0 {
			body_have := len(raw) - hdr_end
			if !is_chunked {
				need := max(content_len, 0)
				if body_have >= need do break
			} else {
				decoded, done := decode_chunked_body(raw[hdr_end:])
				if done {
					req.body = decoded
					return req, true
				}
			}
		}

		n, err := net.recv_tcp(sock, tmp[:])
		if err != nil || n <= 0 {
			break
		}
		append(&raw, ..tmp[:n])

		if hdr_end < 0 {
			s := string(raw[:])
			if idx := strings.index(s, "\r\n\r\n"); idx >= 0 {
				hdr_end = idx + 4
				hdr_text := s[:idx]
				lines := strings.split(hdr_text, "\r\n", context.temp_allocator)
				if len(lines) == 0 do return req, false
				parts := strings.split(lines[0], " ", context.temp_allocator)
				if len(parts) < 2 do return req, false
				req.method = strings.clone(parts[0])
				path := parts[1]
				if q := strings.index_byte(path, '?'); q >= 0 do path = path[:q]
				req.path = strings.clone(path)

				for line in lines[1:] {
					colon := strings.index_byte(line, ':')
					if colon < 0 do continue
					k := strings.to_lower(strings.trim_space(line[:colon]), context.temp_allocator)
					v := strings.trim_space(line[colon + 1:])
					if k == "content-length" {
						cl, cl_ok := strconv.parse_int(v)
						if cl_ok do content_len = cl
					} else if k == "transfer-encoding" {
						if strings.contains(strings.to_lower(v, context.temp_allocator), "chunked") {
							is_chunked = true
						}
					}
				}
			}
		}

		// Safety cap: 64 MiB request body
		if len(raw) > 64 * 1024 * 1024 {
			return req, false
		}
	}

	if hdr_end < 0 do return req, false
	if is_chunked {
		decoded, done := decode_chunked_body(raw[hdr_end:])
		if !done do return req, false
		req.body = decoded
		return req, true
	}

	if content_len > 0 && hdr_end + content_len <= len(raw) {
		body_copy := make([]u8, content_len)
		copy(body_copy, raw[hdr_end : hdr_end + content_len])
		req.body = body_copy
	} else if hdr_end < len(raw) {
		body_copy := make([]u8, len(raw) - hdr_end)
		copy(body_copy, raw[hdr_end:])
		req.body = body_copy
	}
	return req, true
}

@(private)
count_request_images :: proc(req: ^Chat_Request) -> (n: int) {
	for &m in req.messages {
		for pt in m.parts do n += 1 if pt.is_image else 0
	}
	return
}

has_image_tokens :: proc(toks: []u32) -> bool {
	for t in toks {
		if model.mm_is_token(t) do return true
	}
	return false
}

// Host snapshots of the recurrent state at pre-generation boundaries (~63 MiB each).
TURN_SNAP_SLOTS :: 4

Turn_Snap :: struct {
	snap:      model.Qwen4_State_Snapshot,
	last_used: u64,
}

// A snapshot is restorable while its tokens are still a prefix of live_tokens: the KV cache is append-only by
// position and live_tokens is exactly what positions [0, len) hold, so nothing below the snapshot was rewritten.
// A side request that extends the conversation keeps the main branch's boundary valid this way.
@(private)
snap_valid :: proc(st: ^Server_State, ts: ^Turn_Snap) -> bool {
	n := len(ts.snap.tokens)
	return ts.snap.valid && n <= len(st.live_tokens) && slices_equal_u32(ts.snap.tokens[:], st.live_tokens[:n])
}

// Deepest restorable snapshot that is a strict prefix of `prompt`, or nil.
@(private)
snap_lookup :: proc(st: ^Server_State, prompt: []u32) -> ^Turn_Snap {
	best: ^Turn_Snap
	for &ts in st.turn_snaps {
		n := len(ts.snap.tokens)
		if n >= len(prompt) || (best != nil && n <= len(best.snap.tokens)) do continue
		if !snap_valid(st, &ts) || !slices_equal_u32(ts.snap.tokens[:], prompt[:n]) do continue
		best = &ts
	}
	return best
}

// Snapshot the current state (live_tokens) into a free, stale or least recently used slot.
@(private)
snap_save :: proc(st: ^Server_State, q4: ^model.Qwen4_Model) {
	st.snap_clock += 1
	n := len(st.live_tokens)
	for &ts in st.turn_snaps {
		if ts.snap.valid && len(ts.snap.tokens) == n && slices_equal_u32(ts.snap.tokens[:], st.live_tokens[:]) {
			ts.last_used = st.snap_clock
			return
		}
	}
	victim: ^Turn_Snap
	for &ts in st.turn_snaps {
		if !snap_valid(st, &ts) {
			victim = &ts
			break
		}
	}
	if victim == nil {
		for &ts in st.turn_snaps {
			if victim == nil || ts.last_used < victim.last_used do victim = &ts
		}
	}
	if !model.qwen4_save_snapshot(st.ctx, q4, st.live_tokens[:], &victim.snap) {
		model.qwen4_snapshot_destroy(&victim.snap) // a partial copy must not stay marked valid
		return
	}
	victim.last_used = st.snap_clock
}

slices_equal_u32 :: proc(a, b: []u32) -> bool {
	if len(a) != len(b) do return false
	for i in 0 ..< len(a) {
		if a[i] != b[i] do return false
	}
	return true
}

@(private)
send_sse_chunk :: proc(sock: net.TCP_Socket, id_str: string, created: i64, model_name: string, delta_json: string, finish_reason: string, usage_json := "") -> bool {
	b := strings.builder_make(context.temp_allocator)
	strings.write_string(&b, `data: {"id":`)
	write_json_string(&b, id_str)
	fmt.sbprintf(&b, `,"object":"chat.completion.chunk","created":%d,"model":`, created)
	write_json_string(&b, model_name)
	strings.write_string(&b, `,"choices":[{"index":0,"delta":`)
	strings.write_string(&b, delta_json)
	strings.write_string(&b, `,"finish_reason":`)
	if len(finish_reason) == 0 {
		strings.write_string(&b, "null")
	} else {
		write_json_string(&b, finish_reason)
	}
	strings.write_string(&b, "}]")
	if len(usage_json) > 0 {
		strings.write_string(&b, `,"usage":`)
		strings.write_string(&b, usage_json)
	}
	strings.write_string(&b, "}\n\n")
	return send_str(sock, strings.to_string(b))
}

@(private)
emit_sse_event :: proc(sock: net.TCP_Socket, id_str: string, created: i64, model_name: string, ev: Stream_Event) -> bool {
	db := strings.builder_make(context.temp_allocator)
	switch ev.kind {
	case .REASONING:
		strings.write_string(&db, `{"reasoning_content":`)
		write_json_string(&db, ev.text)
		strings.write_byte(&db, '}')
	case .CONTENT:
		strings.write_string(&db, `{"content":`)
		write_json_string(&db, ev.text)
		strings.write_byte(&db, '}')
	case .TOOL_CALL:
		strings.write_string(&db, `{"tool_calls":[{"index":`)
		fmt.sbprintf(&db, "%d", ev.tool_idx)
		strings.write_string(&db, `,"id":`)
		write_json_string(&db, ev.tool_call.id)
		strings.write_string(&db, `,"type":"function","function":{"name":`)
		write_json_string(&db, ev.tool_call.name)
		strings.write_string(&db, `,"arguments":`)
		write_json_string(&db, ev.tool_call.arguments)
		strings.write_string(&db, `}}]}`)
	}
	return send_sse_chunk(sock, id_str, created, model_name, strings.to_string(db), "")
}

@(private)
handle_chat_completions :: proc(st: ^Server_State, sock: net.TCP_Socket, body: []u8) {
	req, perr, ok := parse_chat_request(body, st.cfg.sampling)
	if !ok {
		send_error_json(sock, 400, "Bad Request", perr)
		return
	}
	defer chat_request_destroy(&req)

	model_name := req.model if len(req.model) > 0 else st.cfg.model_alias
	vis := st.q4.vision if st.cfg.is_qwen4 && st.q4 != nil else nil
	model.vision_begin_request(vis)
	prompt_ids, sys_prefix_len, pre_gen_prefix_len, thinking_open, effort, sys_marks, enc_err := encode_qwen_chat_prompt(
		st.tok, &req, st.cfg.is_qwen4, st.cfg.default_reasoning_effort, vis = vis,
	)
	defer delete(prompt_ids)
	if enc_err != "" {
		fmt.eprintf("[server] request rejected: %s\n", enc_err)
		send_error_json(sock, 400, "Bad Request", enc_err)
		return
	}
	if n_img := count_request_images(&req); n_img > 0 {
		fmt.printf("[server] request carries %d image(s)\n", n_img)
	}

	if len(prompt_ids) == 0 {
		send_error_json(sock, 400, "Bad Request", "Prompt tokenized to 0 tokens")
		return
	}

	max_ctx := int(st.q4.max_ctx) if st.cfg.is_qwen4 else int(st.q35.max_ctx)
	if len(prompt_ids) >= max_ctx {
		send_error_json(sock, 400, "Bad Request", fmt.tprintf("Prompt length %d exceeds max context %d", len(prompt_ids), max_ctx))
		return
	}

	telemetry.request_begin(len(prompt_ids), effort, len(req.tools_raw_json), req.stream)
	defer telemetry.request_abandon("killed" if model.abort_requested() else "error")

	// 1. Prefill with 3-level Prefix Cache (L1 live -> L2 turn_snaps -> L3 pcache checkpoint -> Cold reset)
	t_pre := time.now()
	cached_prefix := 0
	new_prefill_toks := 0

	if st.cfg.is_qwen4 {
		q4 := st.q4
		cur_pos := 0
		if len(st.live_tokens) > 0 && len(prompt_ids) > len(st.live_tokens) && slices_equal_u32(prompt_ids[:len(st.live_tokens)], st.live_tokens[:]) {
			// L1 hit: exact append-only continuation (0 ms restore)
			cached_prefix = len(st.live_tokens)
			cur_pos = cached_prefix
			telemetry.request_cache("live", cached_prefix)
		} else if ts := snap_lookup(st, prompt_ids); ts != nil {
			// L2 hit: restore an earlier turn's pre-generation-prompt checkpoint (~4 ms)
			if !model.qwen4_restore_snapshot(st.ctx, q4, &ts.snap) {
				model.qwen4_snapshot_destroy(&ts.snap)
				send_error_json(sock, 500, "Internal Server Error", "Prev snapshot restore failed")
				return
			}
			st.snap_clock += 1
			ts.last_used = st.snap_clock
			clear(&st.live_tokens)
			append(&st.live_tokens, ..ts.snap.tokens[:])
			cached_prefix = len(st.live_tokens)
			cur_pos = cached_prefix
			telemetry.request_cache("prev", cached_prefix)
		} else {
			// L3: deepest system-block checkpoint matching this prompt (RAM or disk), else cold.
			// Image pseudo-token ids are per process, so the persistent cache only holds image-free system blocks.
			use_pc := st.pcache.enabled && sys_prefix_len >= 64 && sys_prefix_len < len(prompt_ids) && !has_image_tokens(prompt_ids[:sys_prefix_len])
			node: ^Prefix_Node
			if use_pc do node = pc_lookup(&st.pcache, prompt_ids, sys_prefix_len)
			// Positions from the restore point on are about to be rewritten: clearing live_tokens marks every L2
			// snapshot stale (snap_valid), and their buffers are reused by the next snap_save.
			clear(&st.live_tokens)
			if node != nil {
				t_rs := time.now()
				if pc_restore(&st.pcache, st.ctx, q4, node) {
					fmt.printf("[prefix] restored %d/%d system tokens in %.0f ms\n", node.pos, sys_prefix_len, time.duration_milliseconds(time.since(t_rs)))
				} else {
					fmt.eprintln("[prefix] restore failed; prefilling from scratch")
					node = nil
				}
			}
			if node != nil {
				model.qwen4_mpos_sync(q4, prompt_ids[:node.pos])
				append(&st.live_tokens, ..prompt_ids[:node.pos])
				cached_prefix = node.pos
				cur_pos = node.pos
				telemetry.request_cache("sys", cached_prefix)
			} else {
				if !model.qwen4_reset_state(st.ctx, q4) {
					send_error_json(sock, 500, "Internal Server Error", "State reset failed")
					return
				}
				telemetry.request_cache("cold", 0)
			}
			if use_pc {
				// Prefill the rest of the system block checkpoint by checkpoint.
				parent := node
				n_saved := 0
				save_ms: f64 = 0
				for t in pc_targets(&st.pcache, sys_marks, cur_pos, sys_prefix_len) {
					if !model.qwen4_prefill(st.ctx, st.qb, st.pool, q4, prompt_ids[cur_pos:t], u32(cur_pos), compute_last_logits = false) {
						send_prefill_error(sock)
						return
					}
					append(&st.live_tokens, ..prompt_ids[cur_pos:t])
					cur_pos = t
					t_sv := time.now()
					if n := pc_insert(&st.pcache, st.ctx, q4, prompt_ids[:t], parent); n != nil {
						parent = n
						n_saved += 1
					}
					save_ms += time.duration_milliseconds(time.since(t_sv))
				}
				if n_saved > 0 {
					fmt.printf("[prefix] saved %d checkpoint(s) up to %d tokens in %.0f ms | cache: %d nodes, ram %d MiB, disk %d MiB\n",
						n_saved, sys_prefix_len, save_ms, len(st.pcache.nodes), st.pcache.ram_bytes >> 20, st.pcache.disk_bytes >> 20)
				}
			}
		}

		new_prefill_toks = len(prompt_ids) - cached_prefix
		// Snapshot L2 right before the trailing assistant generation prompt (<|im_start|>assistant\n<think>)
		// so both post-abort user steering and assistant re-encoding drift hit L2 (~4 ms) instead of L3/cold!
		if pre_gen_prefix_len > cur_pos && pre_gen_prefix_len < len(prompt_ids) {
			if !model.qwen4_prefill(st.ctx, st.qb, st.pool, q4, prompt_ids[cur_pos:pre_gen_prefix_len], u32(cur_pos), compute_last_logits = false) {
				send_prefill_error(sock)
				return
			}
			append(&st.live_tokens, ..prompt_ids[cur_pos:pre_gen_prefix_len])
			snap_save(st, q4)
			cur_pos = pre_gen_prefix_len
		} else if pre_gen_prefix_len == cur_pos && cur_pos > 0 {
			snap_save(st, q4) // no-op when this boundary is already held
		}

		if cur_pos < len(prompt_ids) {
			if !model.qwen4_prefill(st.ctx, st.qb, st.pool, q4, prompt_ids[cur_pos:], u32(cur_pos), compute_last_logits = true) {
				send_prefill_error(sock)
				return
			}
			append(&st.live_tokens, ..prompt_ids[cur_pos:])
		}
	} else {
		// Qwen3.5 fallback
		if !model.qwen35_reset_state(st.ctx, st.q35) {
			send_error_json(sock, 500, "Internal Server Error", "State reset failed")
			return
		}
		new_prefill_toks = len(prompt_ids)
		for i in 0 ..< len(prompt_ids) {
			is_last := (i == len(prompt_ids) - 1)
			if model.abort_requested() || !model.qwen35_forward_token(st.ctx, st.qb, st.q35, prompt_ids[i], u32(i), is_last) {
				send_prefill_error(sock)
				return
			}
		}
	}
	pre_ms := time.duration_milliseconds(time.since(t_pre))

	// 2. Prepare streaming or non-streaming generation
	st.req_counter += 1
	now_s := time.to_unix_seconds(time.now())
	cmpl_id := fmt.aprintf("chatcmpl-chud-%d-%d", now_s, st.req_counter)
	defer delete(cmpl_id)
	seed := req.seed if req.has_seed else u64(time.now()._nsec ~ i64(st.req_counter * 0x9E3779B97F4A7C15))
	sampler := model.sampler_init(
		req.temperature <= 0.0,
		req.temperature,
		req.top_p,
		req.top_k,
		seed,
		req.presence_penalty,
		req.frequency_penalty,
		req.repeat_penalty,
		req.repeat_last_n,
	)
	defer model.sampler_destroy(&sampler)
	model.sampler_seed_tokens(&sampler, prompt_ids)

	parser := stream_parser_init(thinking_open, &req.tool_param_types)
	defer stream_parser_destroy(&parser)

	// Non-streaming accumulators
	acc_reasoning := strings.builder_make()
	defer strings.builder_destroy(&acc_reasoning)
	acc_content := strings.builder_make()
	defer strings.builder_destroy(&acc_content)
	acc_tools := make([dynamic]Tool_Call_Info)
	defer {
		for &tc in acc_tools {
			delete(tc.id)
			delete(tc.name)
			delete(tc.arguments)
		}
		delete(acc_tools)
	}

	if req.stream {
		sse_hdr := "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n"
		if !send_str(sock, sse_hdr) do return
		if !send_sse_chunk(sock, cmpl_id, now_s, model_name, `{"role":"assistant"}`, "") do return
	}

	t_dec := time.now()
	last_sse_send := t_dec
	logits := st.q4.logits_host if st.cfg.is_qwen4 else st.q35.logits_host
	pos := u32(len(prompt_ids))
	gen_count := 0
	last_temp_free := 0
	max_gen := min(req.max_tokens, max_ctx - int(pos))
	if st.cfg.is_qwen4 {
		model.live_stats_begin(st.q4, .Decode, max_gen)
	} else {
		telemetry.decode_begin(max_gen, {}, {})
	}
	finish_reason := "stop"
	client_alive := true
	killed := false // dashboard kill: abort mid-generation, send nothing more

	events := make([dynamic]Stream_Event, 0, 8, context.temp_allocator)

	// Rolling text tail for optional user stop sequences
	stop_tail := make([dynamic]u8, 0, 128)
	defer delete(stop_tail)
	max_stop_len := 0
	for s in req.stop {
		if len(s) > max_stop_len do max_stop_len = len(s)
	}

	next_id := model.sample_logits(&sampler, logits)
	for gen_count < max_gen {
		if model.abort_requested() {
			killed = true
			client_alive = false
			finish_reason = "killed"
			break
		}
		if next_id == st.tok.eos_id || (st.tok.has_im_tokens && next_id == st.tok.im_end_id) {
			finish_reason = "stop"
			break
		}

		piece := tokenizer.decode_token(st.tok, next_id, context.temp_allocator)
		gen_count += 1

		// Check user stop strings (if provided)
		hit_stop := false
		if max_stop_len > 0 {
			for i in 0 ..< len(piece) do append(&stop_tail, piece[i])
			ts := string(stop_tail[:])
			for stp in req.stop {
				if strings.contains(ts, stp) {
					hit_stop = true
					break
				}
			}
			if len(stop_tail) > max_stop_len * 2 {
				shift_buf(&stop_tail, len(stop_tail) - max_stop_len * 2)
			}
		}

		clear(&events)
		if !hit_stop {
			stream_parser_feed(&parser, piece, &events)
		}
		for ev in events {
			if req.stream {
				if !emit_sse_event(sock, cmpl_id, now_s, model_name, ev) {
					client_alive = false
					break
				}
				last_sse_send = time.now()
			} else {
				switch ev.kind {
				case .REASONING: strings.write_string(&acc_reasoning, ev.text)
				case .CONTENT:   strings.write_string(&acc_content, ev.text)
				case .TOOL_CALL:
					append(&acc_tools, Tool_Call_Info {
						id        = strings.clone(ev.tool_call.id),
						name      = strings.clone(ev.tool_call.name),
						arguments = strings.clone(ev.tool_call.arguments),
					})
				}
			}
		}
		if req.stream && client_alive && time.duration_seconds(time.since(last_sse_send)) >= 5.0 {
			if !send_str(sock, ": keepalive\n\n") {
				client_alive = false
			} else {
				last_sse_send = time.now()
			}
		}
		if !client_alive || hit_stop {
			break
		}
		if gen_count >= max_gen {
			finish_reason = "length"
			break
		}

		// Advance model state (using MTP speculative step when enabled!)
		if st.cfg.is_qwen4 && st.q4.mtp_enabled && st.cfg.mtp_draft > 0 {
			rem_after := max_gen - gen_count
			k_step := min(st.cfg.mtp_draft, max(0, rem_after - 1))
			sres, sok := model.qwen4_mtp_step(
				st.ctx, st.qb, st.pool, st.q4, &sampler, next_id, pos, k_step,
				st.tok.eos_id, st.tok.im_end_id, st.tok.has_im_tokens,
			)
			if !sok do break
			for ci in 0 ..< sres.n_committed {
				append(&st.live_tokens, sres.committed[ci])
			}
			pos += u32(sres.n_committed)

			stop_early := false
			for j in 1 ..< sres.n_committed {
				acc_id := sres.committed[j]
				if acc_id == st.tok.eos_id || (st.tok.has_im_tokens && acc_id == st.tok.im_end_id) {
					finish_reason = "stop"
					stop_early = true
					break
				}
				acc_piece := tokenizer.decode_token(st.tok, acc_id, context.temp_allocator)
				gen_count += 1

				acc_hit_stop := false
				if max_stop_len > 0 {
					for bi in 0 ..< len(acc_piece) do append(&stop_tail, acc_piece[bi])
					ts := string(stop_tail[:])
					for stp in req.stop {
						if strings.contains(ts, stp) {
							acc_hit_stop = true
							break
						}
					}
					if len(stop_tail) > max_stop_len * 2 {
						shift_buf(&stop_tail, len(stop_tail) - max_stop_len * 2)
					}
				}
				clear(&events)
				if !acc_hit_stop {
					stream_parser_feed(&parser, acc_piece, &events)
				}
				for ev in events {
					if req.stream {
						if !emit_sse_event(sock, cmpl_id, now_s, model_name, ev) {
							client_alive = false
							break
						}
						last_sse_send = time.now()
					} else {
						switch ev.kind {
						case .REASONING: strings.write_string(&acc_reasoning, ev.text)
						case .CONTENT:   strings.write_string(&acc_content, ev.text)
						case .TOOL_CALL:
							append(&acc_tools, Tool_Call_Info {
								id        = strings.clone(ev.tool_call.id),
								name      = strings.clone(ev.tool_call.name),
								arguments = strings.clone(ev.tool_call.arguments),
							})
						}
					}
				}
				if !client_alive || acc_hit_stop {
					stop_early = true
					break
				}
				if gen_count >= max_gen {
					finish_reason = "length"
					stop_early = true
					break
				}
			}
			if stop_early || pos >= u32(max_ctx) {
				break
			}
			next_id = sres.next_cur_tok
		} else if st.cfg.is_qwen4 {
			if !model.qwen4_forward_token(st.ctx, st.qb, st.pool, st.q4, next_id, pos, true) {
				break
			}
			append(&st.live_tokens, next_id)
			model.sampler_accept_token(&sampler, next_id)
			pos += 1
			next_id = model.sample_logits(&sampler, logits)
		} else {
			if !model.qwen35_forward_token(st.ctx, st.qb, st.q35, next_id, pos, true) {
				break
			}
			model.sampler_accept_token(&sampler, next_id)
			pos += 1
			next_id = model.sample_logits(&sampler, logits)
		}

		if st.cfg.is_qwen4 {
			model.live_stats_tick(st.q4, gen_count, int(pos))
		} else {
			telemetry.decode_tick(gen_count, int(pos), {}, {})
		}

		// Periodically reset temp allocator during long generations so memory stays flat.
		// (MTP steps advance gen_count by up to MTP_MAX_DRAFT + 1, so don't test for exact multiples.)
		if gen_count - last_temp_free >= 64 {
			last_temp_free = gen_count
			free_all(context.temp_allocator)
			events = make([dynamic]Stream_Event, 0, 8, context.temp_allocator)
		}
	}

	// Flush any buffered parser tail
	clear(&events)
	stream_parser_flush(&parser, &events)
	if client_alive {
		for ev in events {
			if req.stream {
				if !emit_sse_event(sock, cmpl_id, now_s, model_name, ev) {
					client_alive = false
					break
				}
				last_sse_send = time.now()
			} else {
				switch ev.kind {
				case .REASONING: strings.write_string(&acc_reasoning, ev.text)
				case .CONTENT:   strings.write_string(&acc_content, ev.text)
				case .TOOL_CALL:
					append(&acc_tools, Tool_Call_Info {
						id        = strings.clone(ev.tool_call.id),
						name      = strings.clone(ev.tool_call.name),
						arguments = strings.clone(ev.tool_call.arguments),
					})
				}
			}
		}
	}

	if parser.tool_count > 0 && finish_reason == "stop" {
		finish_reason = "tool_calls"
	}

	dec_ms := time.duration_milliseconds(time.since(t_dec))
	ub := strings.builder_make(context.temp_allocator)
	strings.write_string(&ub, `{"prompt_tokens":`)
	fmt.sbprintf(&ub, "%d", len(prompt_ids))
	strings.write_string(&ub, `,"completion_tokens":`)
	fmt.sbprintf(&ub, "%d", gen_count)
	strings.write_string(&ub, `,"total_tokens":`)
	fmt.sbprintf(&ub, "%d", len(prompt_ids) + gen_count)
	strings.write_byte(&ub, '}')
	usage_json := strings.to_string(ub)

	if req.stream {
		if client_alive {
			_ = send_sse_chunk(sock, cmpl_id, now_s, model_name, "{}", finish_reason, usage_json)
			_ = send_str(sock, "data: [DONE]\n\n")
		}
	} else if killed {
		send_error_json(sock, 503, "Service Unavailable", "The model was stopped before the request finished")
	} else {
		rb := strings.builder_make(context.temp_allocator)
		strings.write_string(&rb, `{"id":`)
		write_json_string(&rb, cmpl_id)
		fmt.sbprintf(&rb, `,"object":"chat.completion","created":%d,"model":`, now_s)
		write_json_string(&rb, model_name)
		strings.write_string(&rb, `,"choices":[{"index":0,"message":{"role":"assistant","content":`)
		c_str := strings.to_string(acc_content)
		if len(c_str) == 0 && len(acc_tools) > 0 {
			strings.write_string(&rb, "null")
		} else {
			write_json_string(&rb, c_str)
		}
		r_str := strings.to_string(acc_reasoning)
		if len(r_str) > 0 {
			strings.write_string(&rb, `,"reasoning_content":`)
			write_json_string(&rb, r_str)
		}
		if len(acc_tools) > 0 {
			strings.write_string(&rb, `,"tool_calls":[`)
			for tc, idx in acc_tools {
				if idx > 0 do strings.write_byte(&rb, ',')
				strings.write_string(&rb, `{"id":`)
				write_json_string(&rb, tc.id)
				strings.write_string(&rb, `,"type":"function","function":{"name":`)
				write_json_string(&rb, tc.name)
				strings.write_string(&rb, `,"arguments":`)
				write_json_string(&rb, tc.arguments)
				strings.write_string(&rb, `}}`)
			}
			strings.write_byte(&rb, ']')
		}
		strings.write_string(&rb, `},"finish_reason":`)
		write_json_string(&rb, finish_reason)
		strings.write_string(&rb, `}],"usage":`)
		strings.write_string(&rb, usage_json)
		strings.write_byte(&rb, '}')
		send_json_response(sock, 200, "OK", strings.to_string(rb))
	}

	telemetry.request_end(finish_reason, !client_alive, gen_count, pre_ms, dec_ms)

	pre_tps := f64(new_prefill_toks) / max(pre_ms / 1000.0, 1e-6)
	dec_tps := f64(max(gen_count - 1, 1)) / max(dec_ms / 1000.0, 1e-6)
	fmt.printf("[server] POST /v1/chat/completions | prompt=%d (cached=%d, new=%d in %.0fms, %.1f tok/s) | gen=%d/%d in %.0fms (%.1f tok/s) | effort=%s tools=%d finish=%s%s\n",
		len(prompt_ids), cached_prefix, new_prefill_toks, pre_ms, pre_tps,
		gen_count, max_gen, dec_ms, dec_tps, effort, parser.tool_count, finish_reason,
		" [KILLED]" if killed else ("" if client_alive else " [ABORTED]"))
}

@(private)
send_prefill_error :: proc(sock: net.TCP_Socket) {
	if model.abort_requested() {
		send_error_json(sock, 503, "Service Unavailable", "The model was stopped before the request finished")
	} else {
		send_error_json(sock, 500, "Internal Server Error", "Prefill failed")
	}
}

// Stop control for the in-process dashboard. `request_stop` may be called from any thread: the
// serve loop finishes the request in flight (if any), closes the listener and returns true so the
// caller unloads the model. A stop requested during model load takes effect as soon as it binds.
@(private) g_listen_fd: linux.Fd
@(private) g_listening: bool
@(private) g_stop: bool

request_stop :: proc() {
	sync.atomic_store(&g_stop, true)
	if sync.atomic_load(&g_listening) {
		// Wakes the blocked accept() with EINVAL on Linux.
		_ = linux.shutdown(sync.atomic_load(&g_listen_fd), .RDWR)
	}
}

stop_requested :: proc() -> bool {
	return sync.atomic_load(&g_stop)
}

reset_stop :: proc() {
	sync.atomic_store(&g_stop, false)
	model.clear_abort()
}

// Like request_stop, but also aborts the request in flight (prefill between chunks, decode between
// steps). Its client gets a closed stream (or a 503 when not streaming).
request_kill :: proc() {
	model.request_abort()
	request_stop()
}

run_http_server :: proc(st: ^Server_State) -> bool {
	signal(SIGPIPE, SIG_IGN)

	addr, a_ok := net.parse_ip4_address(st.cfg.host)
	if !a_ok {
		addr = net.IP4_Loopback
	}
	ep := net.Endpoint{address = addr, port = st.cfg.port}
	listen_sock, lerr := net.listen_tcp(ep)
	if lerr != nil {
		fmt.eprintf("[server ERROR] Failed to listen on %s:%d: %v\n", st.cfg.host, st.cfg.port, lerr)
		telemetry.set_failed(fmt.tprintf("Failed to listen on %s:%d", st.cfg.host, st.cfg.port))
		return false
	}
	sync.atomic_store(&g_listen_fd, linux.Fd(listen_sock))
	sync.atomic_store(&g_listening, true)
	defer {
		sync.atomic_store(&g_listening, false)
		net.close(listen_sock)
	}
	telemetry.set_serving()

	fmt.printf("[server] Listening on http://%s:%d/v1 (model=%s, arch=%s, ctx=%d, mtp=%d)\n",
		st.cfg.host, st.cfg.port, st.cfg.model_alias,
		"qwen4exp" if st.cfg.is_qwen4 else "qwen35",
		st.q4.max_ctx if st.cfg.is_qwen4 else st.q35.max_ctx,
		st.cfg.mtp_draft)

	for !stop_requested() {
		client, _, aerr := net.accept_tcp(listen_sock)
		if aerr != nil {
			if stop_requested() do break
			continue
		}

		free_all(context.temp_allocator)
		req, rok := read_http_request(client)
		if rok {
			if req.method == "OPTIONS" {
				send_json_response(client, 200, "OK", "")
			} else if req.method == "GET" && (req.path == "/health" || req.path == "/v1/health") {
				send_json_response(client, 200, "OK", `{"status":"ok"}`)
			} else if req.method == "GET" && req.path == "/v1/models" {
				// Input modalities in the shapes clients probe for: llama.cpp-style `capabilities` / `meta`,
				// OpenRouter-style `architecture.input_modalities`.
				vision := st.cfg.is_qwen4 && st.q4 != nil && st.q4.vision != nil
				mb := strings.builder_make(context.temp_allocator)
				strings.write_string(&mb, `{"object":"list","data":[{"id":`)
				write_json_string(&mb, st.cfg.model_alias)
				strings.write_string(&mb, `,"object":"model","owned_by":"chud"`)
				if vision {
					strings.write_string(&mb, `,"capabilities":["completion","vision"],"architecture":{"input_modalities":["text","image"],"output_modalities":["text"]},"meta":{"vision":true}`)
				} else {
					strings.write_string(&mb, `,"capabilities":["completion"],"architecture":{"input_modalities":["text"],"output_modalities":["text"]},"meta":{"vision":false}`)
				}
				strings.write_string(&mb, `}]}`)
				send_json_response(client, 200, "OK", strings.to_string(mb))
			} else if req.method == "GET" && (req.path == "/props" || req.path == "/v1/props") {
				// llama.cpp server /props: web UIs and agents read `modalities` to decide whether to send images
				vision := st.cfg.is_qwen4 && st.q4 != nil && st.q4.vision != nil
				pb := strings.builder_make(context.temp_allocator)
				strings.write_string(&pb, `{"model_alias":`)
				write_json_string(&pb, st.cfg.model_alias)
				fmt.sbprintf(&pb, `,"modalities":{"vision":%v,"audio":false},"n_ctx":%d}`, vision, int(st.q4.max_ctx) if st.cfg.is_qwen4 && st.q4 != nil else 0)
				send_json_response(client, 200, "OK", strings.to_string(pb))
			} else if req.method == "POST" && req.path == "/v1/chat/completions" {
				handle_chat_completions(st, client, req.body)
			} else {
				send_error_json(client, 404, "Not Found", fmt.tprintf("Unknown endpoint %s %s", req.method, req.path))
			}
			delete(req.method)
			delete(req.path)
			delete(req.body)
		}
		net.close(client)
		free_all(context.temp_allocator)
	}
	fmt.printf("[server] Stopped listening on %s:%d\n", st.cfg.host, st.cfg.port)
	return true
}
