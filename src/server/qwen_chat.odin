package chud_server

import "core:encoding/json"
import "core:fmt"
import "core:slice"
import "core:strconv"
import "core:strings"
import "core:unicode/utf8"

import "../model"
import "../tokenizer"

Param_Kind :: enum {
	STRING,
	INTEGER,
	NUMBER,
	BOOLEAN,
	OBJECT,
	ARRAY,
}

Tool_Call_Info :: struct {
	id:        string,
	name:      string,
	arguments: string, // JSON object string
}

// One piece of a multimodal message: text, or an image (data: URL / base64) in place.
Content_Part :: struct {
	is_image: bool,
	text:     string, // text, or the image URL
}

Chat_Message :: struct {
	role:              string,
	content:           string,
	parts:             [dynamic]Content_Part, // set only when the content array holds an image
	reasoning_content: string,
	tool_call_id:      string,
	tool_calls:        [dynamic]Tool_Call_Info,
}

Sampling_Defaults :: struct {
	temperature:       f32,
	top_p:             f32,
	top_k:             int,
	greedy:            bool,
	presence_penalty:  f32,
	frequency_penalty: f32,
	repeat_penalty:    f32,
	repeat_last_n:     int,
}

Chat_Request :: struct {
	model:             string,
	messages:          [dynamic]Chat_Message,
	tools_raw_json:    [dynamic]string,
	tool_param_types:  map[string]map[string]Param_Kind,
	stream:            bool,
	include_usage:     bool,
	max_tokens:        int,
	temperature:       f32,
	top_p:             f32,
	top_k:             int,
	presence_penalty:  f32,
	frequency_penalty: f32,
	repeat_penalty:    f32,
	repeat_last_n:     int,
	has_seed:          bool,
	seed:              u64,
	stop:              [dynamic]string,
	enable_thinking:   bool,
	has_thinking_flag: bool,
	reasoning_effort:  string, // "", "off", "low", "high", "xhigh"
	preserve_thinking: bool,
}

chat_request_destroy :: proc(req: ^Chat_Request) {
	delete(req.model)
	for &m in req.messages {
		delete(m.role)
		delete(m.content)
		for pt in m.parts do delete(pt.text)
		delete(m.parts)
		delete(m.reasoning_content)
		delete(m.tool_call_id)
		for &tc in m.tool_calls {
			delete(tc.id)
			delete(tc.name)
			delete(tc.arguments)
		}
		delete(m.tool_calls)
	}
	delete(req.messages)
	for t in req.tools_raw_json do delete(t)
	delete(req.tools_raw_json)
	for k, pm in req.tool_param_types {
		for pk in pm do delete(pk)
		delete(pm)
		delete(k)
	}
	delete(req.tool_param_types)
	for s in req.stop do delete(s)
	delete(req.stop)
	delete(req.reasoning_effort)
}

// The image URL of an OpenAI / Anthropic / HF style image content part, or "" if `it` is not an image.
@(private)
image_part_url :: proc(it: json.Object) -> (url: string, is_image: bool) {
	ts, _ := it["type"].(json.String)
	switch ts {
	case "image_url", "input_image", "image":
	case "file", "input_file":
		// {"type":"file","file":{"file_data":"data:image/png;base64,..."}} (OpenAI) / {"type":"input_file","file_data":...}
		fo := it
		if f, ok := it["file"].(json.Object); ok do fo = f
		for key in ([]string{"file_data", "data", "url"}) {
			if d, ok := fo[key].(json.String); ok && strings.has_prefix(d, "data:image/") do return d, true
		}
		return "", false
	case:
		return "", false
	}
	for key in ([]string{"image_url", "image", "url"}) {
		v, has := it[key]
		if !has do continue
		#partial switch iv in v {
		case json.String:
			return iv, true
		case json.Object:
			if u, ok := iv["url"].(json.String); ok do return u, true
		}
	}
	// Anthropic: {"type":"image","source":{"type":"base64","media_type":"image/png","data":"..."}}
	if src, ok := it["source"].(json.Object); ok {
		if d, dok := src["data"].(json.String); dok do return d, true
		if u, uok := src["url"].(json.String); uok do return u, true
	}
	return "", true
}

// Ordered text / image parts of a content array; empty when it holds no image.
@(private)
extract_content_parts :: proc(v: json.Value, out: ^[dynamic]Content_Part) {
	arr, is_arr := v.(json.Array)
	if !is_arr do return
	has_image := false
	for item in arr {
		if it, ok := item.(json.Object); ok {
			if _, img := image_part_url(it); img {
				has_image = true
			} else if ts, has_t := it["type"].(json.String); has_t && ts != "text" && ts != "input_text" {
				fmt.eprintf("[server] WARNING: ignoring content part of type %q\n", ts)
			}
		}
	}
	if !has_image do return
	for item in arr {
		#partial switch it in item {
		case json.String:
			append(out, Content_Part{text = strings.clone(it)})
		case json.Object:
			if url, img := image_part_url(it); img {
				append(out, Content_Part{is_image = true, text = strings.clone(url)})
			} else if tv, has_txt := it["text"]; has_txt {
				if txt, ok_s := tv.(json.String); ok_s do append(out, Content_Part{text = strings.clone(txt)})
			}
		}
	}
}

@(private)
extract_content_string :: proc(v: json.Value, allocator := context.allocator) -> string {
	#partial switch val in v {
	case json.String:
		return strings.clone(val, allocator)
	case json.Array:
		b := strings.builder_make(allocator)
		for item in val {
			#partial switch it in item {
			case json.String:
				strings.write_string(&b, it)
			case json.Object:
				t_val, has_t := it["type"]
				if has_t {
					if ts, is_s := t_val.(json.String); is_s && (ts == "text" || ts == "input_text") {
						if tv, has_txt := it["text"]; has_txt {
							if txt, ok_s := tv.(json.String); ok_s {
								strings.write_string(&b, txt)
							}
						}
					}
				} else if tv, has_txt := it["text"]; has_txt {
					if txt, ok_s := tv.(json.String); ok_s {
						strings.write_string(&b, txt)
					}
				}
			}
		}
		return strings.to_string(b)
	}
	return strings.clone("", allocator)
}

@(private)
write_canonical_json :: proc(b: ^strings.Builder, v: json.Value) {
	switch val in v {
	case json.Null:
		strings.write_string(b, "null")
	case json.Boolean:
		strings.write_string(b, "true" if val else "false")
	case json.Integer:
		fmt.sbprintf(b, "%d", val)
	case json.Float:
		fmt.sbprintf(b, "%g", val)
	case json.String:
		write_json_string(b, val)
	case json.Array:
		strings.write_byte(b, '[')
		for item, i in val {
			if i > 0 do strings.write_byte(b, ',')
			write_canonical_json(b, item)
		}
		strings.write_byte(b, ']')
	case json.Object:
		keys := make([dynamic]string, 0, len(val), context.temp_allocator)
		for k in val do append(&keys, k)
		slice.sort(keys[:])
		strings.write_byte(b, '{')
		for k, i in keys {
			if i > 0 do strings.write_byte(b, ',')
			write_json_string(b, k)
			strings.write_byte(b, ':')
			write_canonical_json(b, val[k])
		}
		strings.write_byte(b, '}')
	}
}

@(private)
json_value_to_string :: proc(v: json.Value, allocator := context.allocator) -> string {
	b := strings.builder_make(allocator)
	write_canonical_json(&b, v)
	return strings.to_string(b)
}

@(private)
get_f32_field :: proc(obj: json.Object, key: string, def: f32) -> f32 {
	v, ok := obj[key]
	if !ok do return def
	#partial switch n in v {
	case json.Float:   return f32(n)
	case json.Integer: return f32(n)
	}
	return def
}

@(private)
get_int_field :: proc(obj: json.Object, key: string, def: int) -> int {
	v, ok := obj[key]
	if !ok do return def
	#partial switch n in v {
	case json.Integer: return int(n)
	case json.Float:   return int(n)
	}
	return def
}

@(private)
parse_param_kind :: proc(t_val: json.Value) -> Param_Kind {
	#partial switch tv in t_val {
	case json.String:
		switch tv {
		case "integer": return .INTEGER
		case "number":  return .NUMBER
		case "boolean": return .BOOLEAN
		case "object":  return .OBJECT
		case "array":   return .ARRAY
		case:           return .STRING
		}
	case json.Array:
		// JSON Schema union e.g. ["integer", "null"]
		for elem in tv {
			if s, ok := elem.(json.String); ok && s != "null" {
				return parse_param_kind(elem)
			}
		}
	}
	return .STRING
}

parse_chat_request :: proc(body: []u8, defaults: Sampling_Defaults = Sampling_Defaults{temperature = 1.0, top_p = 0.95, top_k = 20, repeat_penalty = 1.0, repeat_last_n = 256}) -> (req: Chat_Request, err_msg: string, ok: bool) {
	def_temp := f32(0.0) if defaults.greedy else defaults.temperature
	def_top_p := defaults.top_p if defaults.top_p > 0.0 else 0.95
	def_top_k := defaults.top_k if defaults.top_k > 0 else 20
	def_rp := defaults.repeat_penalty if defaults.repeat_penalty > 0.0 else 1.0

	req.max_tokens = 4096
	req.temperature = def_temp
	req.top_p = def_top_p
	req.top_k = def_top_k
	req.presence_penalty = defaults.presence_penalty
	req.frequency_penalty = defaults.frequency_penalty
	req.repeat_penalty = def_rp
	req.repeat_last_n = defaults.repeat_last_n
	req.enable_thinking = true
	req.preserve_thinking = true
	req.tool_param_types = make(map[string]map[string]Param_Kind)

	root, perr := json.parse(body, .JSON, false, context.temp_allocator)
	if perr != .None {
		return req, fmt.tprintf("Invalid JSON body: %v", perr), false
	}
	obj, is_obj := root.(json.Object)
	if !is_obj {
		return req, "Request body must be a JSON object", false
	}

	if mv, mok := obj["model"]; mok {
		if ms, sok := mv.(json.String); sok {
			req.model = strings.clone(ms)
		}
	}
	if sv, sok := obj["stream"]; sok {
		if sb, bok := sv.(json.Boolean); bok do req.stream = sb
	}
	if so, sook := obj["stream_options"]; sook {
		if sobj, ook := so.(json.Object); ook {
			if iu, iok := sobj["include_usage"]; iok {
				if iub, bok := iu.(json.Boolean); bok do req.include_usage = iub
			}
		}
	}

	req.max_tokens = get_int_field(obj, "max_tokens", get_int_field(obj, "max_completion_tokens", 4096))
	if req.max_tokens <= 0 do req.max_tokens = 4096
	req.temperature = get_f32_field(obj, "temperature", def_temp)
	req.top_p = get_f32_field(obj, "top_p", def_top_p)
	req.top_k = get_int_field(obj, "top_k", def_top_k)
	req.presence_penalty = get_f32_field(obj, "presence_penalty", defaults.presence_penalty)
	req.frequency_penalty = get_f32_field(obj, "frequency_penalty", defaults.frequency_penalty)
	req.repeat_penalty = get_f32_field(obj, "repeat_penalty", get_f32_field(obj, "repetition_penalty", def_rp))
	req.repeat_last_n = get_int_field(obj, "repeat_last_n", defaults.repeat_last_n)
	if seed_v, ok_s := obj["seed"]; ok_s {
		#partial switch sn in seed_v {
		case json.Integer:
			req.has_seed = true
			req.seed = u64(sn)
		}
	}

	// Thinking controls (top-level + chat_template_kwargs)
	if re, rok := obj["reasoning_effort"]; rok {
		if rs, sok := re.(json.String); sok {
			req.reasoning_effort = strings.clone(rs)
		}
	}
	if et, eok := obj["enable_thinking"]; eok {
		if eb, bok := et.(json.Boolean); bok {
			req.enable_thinking = eb
			req.has_thinking_flag = true
		}
	}
	if kw, kok := obj["chat_template_kwargs"]; kok {
		if kw_obj, ook := kw.(json.Object); ook {
			if et, eok := kw_obj["enable_thinking"]; eok {
				if eb, bok := et.(json.Boolean); bok {
					req.enable_thinking = eb
					req.has_thinking_flag = true
				}
			}
			if re, rok := kw_obj["reasoning_effort"]; rok {
				if rs, sok := re.(json.String); sok {
					delete(req.reasoning_effort)
					req.reasoning_effort = strings.clone(rs)
				}
			}
			if pt, pok := kw_obj["preserve_thinking"]; pok {
				if pb, bok := pt.(json.Boolean); bok {
					req.preserve_thinking = pb
				}
			}
		}
	}

	// Stop sequences
	if st, stok := obj["stop"]; stok {
		#partial switch sv in st {
		case json.String:
			if len(sv) > 0 do append(&req.stop, strings.clone(sv))
		case json.Array:
			for it in sv {
				if s, sok := it.(json.String); sok && len(s) > 0 {
					append(&req.stop, strings.clone(s))
				}
			}
		}
	}

	// Tools & parameter type schemas
	if tv, tok := obj["tools"]; tok {
		if tarr, aok := tv.(json.Array); aok {
			for item in tarr {
				tobj, ook := item.(json.Object)
				if !ook do continue
				// Marshal canonical OpenAI tool JSON for <tools> block
				append(&req.tools_raw_json, json_value_to_string(item))

				fn_obj := tobj
				if fv, fok := tobj["function"]; fok {
					if fo, fook := fv.(json.Object); fook {
						fn_obj = fo
					}
				}
				fn_name := ""
				if nv, nok := fn_obj["name"]; nok {
					if ns, sok := nv.(json.String); sok do fn_name = ns
				}
				if len(fn_name) == 0 do continue

				pm := make(map[string]Param_Kind)
				if pv, pok := fn_obj["parameters"]; pok {
					if pobj, pook := pv.(json.Object); pook {
						if props_v, prok := pobj["properties"]; prok {
							if props, prook := props_v.(json.Object); prook {
								for pname, pval in props {
									kind := Param_Kind.STRING
									if pschema, pso := pval.(json.Object); pso {
										if pt, ptok := pschema["type"]; ptok {
											kind = parse_param_kind(pt)
										}
									}
									pm[strings.clone(pname)] = kind
								}
							}
						}
					}
				}
				req.tool_param_types[strings.clone(fn_name)] = pm
			}
		}
	}

	// Messages
	mv, has_msgs := obj["messages"]
	if !has_msgs {
		chat_request_destroy(&req)
		return req, "Missing required 'messages' array", false
	}
	marr, is_marr := mv.(json.Array)
	if !is_marr {
		chat_request_destroy(&req)
		return req, "'messages' must be an array", false
	}

	for item in marr {
		mobj, mook := item.(json.Object)
		if !mook do continue
		msg: Chat_Message
		if rv, rok := mobj["role"]; rok {
			if rs, sok := rv.(json.String); sok do msg.role = strings.clone(rs)
		}
		if cv, cok := mobj["content"]; cok {
			msg.content = extract_content_string(cv)
			extract_content_parts(cv, &msg.parts)
		}
		if rcv, rcok := mobj["reasoning_content"]; rcok {
			msg.reasoning_content = extract_content_string(rcv)
		} else if rcv2, rcok2 := mobj["reasoning"]; rcok2 {
			msg.reasoning_content = extract_content_string(rcv2)
		}
		if cid, cidok := mobj["tool_call_id"]; cidok {
			if cs, sok := cid.(json.String); sok do msg.tool_call_id = strings.clone(cs)
		}
		if tcv, tcok := mobj["tool_calls"]; tcok {
			if tcarr, aok := tcv.(json.Array); aok {
				for tci in tcarr {
					tcobj, tcook := tci.(json.Object)
					if !tcook do continue
					tc: Tool_Call_Info
					if idv, idok := tcobj["id"]; idok {
						if ids, sok := idv.(json.String); sok do tc.id = strings.clone(ids)
					}
					fn_o := tcobj
					if fv, fok := tcobj["function"]; fok {
						if fo, fook := fv.(json.Object); fook do fn_o = fo
					}
					if nv, nok := fn_o["name"]; nok {
						if ns, sok := nv.(json.String); sok do tc.name = strings.clone(ns)
					}
					if av, aok2 := fn_o["arguments"]; aok2 {
						#partial switch aval in av {
						case json.String:
							tc.arguments = strings.clone(aval)
						case json.Object:
							tc.arguments = json_value_to_string(av)
						}
					}
					append(&msg.tool_calls, tc)
				}
			}
		}
		append(&req.messages, msg)
	}

	return req, "", true
}

@(private)
normalize_qwen4_effort :: proc(raw: string) -> (effort: string, ok: bool) {
	switch raw {
	case "off", "low", "high", "xhigh":
		return raw, true
	case "none":
		return "off", true
	case "minimal":
		return "low", true
	case "medium":
		return "high", true
	case "max":
		return "xhigh", true
	}
	return "", false
}

@(private)
resolve_qwen4_effort :: proc(req: ^Chat_Request, default_effort := "high") -> string {
	if req.has_thinking_flag && !req.enable_thinking {
		return "off"
	}
	if len(req.reasoning_effort) > 0 {
		if eff, ok := normalize_qwen4_effort(req.reasoning_effort); ok {
			return eff
		}
	}
	if len(default_effort) > 0 {
		if eff, ok := normalize_qwen4_effort(default_effort); ok {
			return eff
		}
	}
	return "high"
}

@(private)
emit_tool_calls_xml :: proc(tok: ^tokenizer.Tokenizer, tcs: []Tool_Call_Info, out: ^[dynamic]u32) {
	for tc in tcs {
		tokenizer.encode_special(tok, "<tool_call>", out)
		tokenizer.encode_into(tok, "\n<function=", out, allow_special = false)
		tokenizer.encode_into(tok, tc.name, out, allow_special = false)
		tokenizer.encode_into(tok, ">\n", out, allow_special = false)

		if len(strings.trim_space(tc.arguments)) > 0 {
			parsed, perr := json.parse(transmute([]u8)tc.arguments, .JSON, false, context.temp_allocator)
			if perr == .None {
				if aobj, is_o := parsed.(json.Object); is_o {
					keys := make([dynamic]string, 0, len(aobj), context.temp_allocator)
					for k in aobj do append(&keys, k)
					slice.sort(keys[:])
					for k in keys {
						v := aobj[k]
						tokenizer.encode_into(tok, "<parameter=", out, allow_special = false)
						tokenizer.encode_into(tok, k, out, allow_special = false)
						tokenizer.encode_into(tok, ">\n", out, allow_special = false)
						if vs, is_s := v.(json.String); is_s {
							tokenizer.encode_into(tok, vs, out, allow_special = false)
						} else {
							vs_json := json_value_to_string(v, context.temp_allocator)
							tokenizer.encode_into(tok, vs_json, out, allow_special = false)
						}
						tokenizer.encode_into(tok, "\n</parameter>\n", out, allow_special = false)
					}
				}
			}
		}

		tokenizer.encode_into(tok, "</function>\n", out, allow_special = false)
		tokenizer.encode_special(tok, "</tool_call>", out)
	}
}

// Render OpenAI messages + tools directly to Qwen4 (or Qwen3.5) token IDs with allow_special=false on payloads.
// Returns `tokens` and `sys_prefix_len` (end of static system + tools header for snapshot caching).
// `sys_marks` (temp-allocated) lists the end of chud's header block and of every leading system message
// (the last one is `sys_prefix_len`): checkpoint positions for the prefix cache.
// Message content: plain text, or text and images in order. An image becomes
// <|vision_start|> + one pseudo-token per merged patch (model.mm_make_token) + <|vision_end|>, encoding it on the
// CPU vision tower unless it is cached.
@(private)
encode_message_content :: proc(tok: ^tokenizer.Tokenizer, m: ^Chat_Message, vis: ^model.Vision_Model, out: ^[dynamic]u32) -> (err: string) {
	if len(m.parts) == 0 {
		tokenizer.encode_into(tok, m.content, out, allow_special = false)
		return ""
	}
	for pt in m.parts {
		if !pt.is_image {
			tokenizer.encode_into(tok, pt.text, out, allow_special = false)
			continue
		}
		if vis == nil do return "this model was started without vision (enable it with --vision or \"vision\": true in the profile)"
		data, derr := model.vision_decode_data_url(pt.text)
		if derr != "" do return derr
		defer delete(data)
		tokenizer.encode_special(tok, "<|vision_start|>", out)
		if verr, ok := model.vision_image_tokens(vis, data, out); !ok do return verr
		tokenizer.encode_special(tok, "<|vision_end|>", out)
	}
	return ""
}

encode_qwen_chat_prompt :: proc(
	tok: ^tokenizer.Tokenizer,
	req: ^Chat_Request,
	is_qwen4: bool,
	default_effort := "high",
	allocator := context.allocator,
	vis: ^model.Vision_Model = nil,
) -> (tokens: []u32, sys_prefix_len: int, pre_gen_prefix_len: int, thinking_open: bool, effort: string, sys_marks: []int, err: string) {
	out := make([dynamic]u32, 0, 4096, allocator)
	marks := make([dynamic]int, 0, 8, context.temp_allocator)

	effort = resolve_qwen4_effort(req, default_effort)
	thinking_open = (effort != "off")

	// 1. Qwen4 leading system + tools block
	if is_qwen4 {
		tokenizer.encode_special(tok, "<|im_start|>", &out)
		tokenizer.encode_into(tok, fmt.tprintf("system\nReasoning effort is set to %s.", effort), &out, allow_special = false)
		if len(req.tools_raw_json) > 0 {
			tokenizer.encode_into(tok, "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n", &out, allow_special = false)
			for tjson in req.tools_raw_json {
				tokenizer.encode_into(tok, tjson, &out, allow_special = false)
				tokenizer.encode_into(tok, "\n", &out, allow_special = false)
			}
			tokenizer.encode_into(tok, "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>", &out, allow_special = false)
		}
		tokenizer.encode_special(tok, "<|im_end|>", &out)
		tokenizer.encode_into(tok, "\n", &out, allow_special = false)
	} else if len(req.tools_raw_json) > 0 {
		// Qwen3.5 fallback tool preamble
		tokenizer.encode_special(tok, "<|im_start|>", &out)
		tokenizer.encode_into(tok, "system\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n", &out, allow_special = false)
		for tjson in req.tools_raw_json {
			tokenizer.encode_into(tok, tjson, &out, allow_special = false)
			tokenizer.encode_into(tok, "\n", &out, allow_special = false)
		}
		tokenizer.encode_into(tok, "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>", &out, allow_special = false)
		tokenizer.encode_special(tok, "<|im_end|>", &out)
		tokenizer.encode_into(tok, "\n", &out, allow_special = false)
	}

	// Reorder consecutive tool-result runs to match the preceding assistant tool_calls[].id order
	ordered := make([dynamic]int, 0, len(req.messages), context.temp_allocator)
	{
		call_ids := make([dynamic]string, 0, 8, context.temp_allocator)
		Pending_Tool :: struct { msg_idx: int, pos: int }
		pending := make([dynamic]Pending_Tool, 0, 8, context.temp_allocator)
		unresolved := false

		flush_pending :: proc(ordered: ^[dynamic]int, pending: ^[dynamic]Pending_Tool, unresolved: bool) {
			if len(pending) == 0 do return
			if !unresolved {
				// Simple insertion sort by pos (stable, tiny N)
				for a in 1 ..< len(pending) {
					key := pending[a]
					b := a - 1
					for b >= 0 && pending[b].pos > key.pos {
						pending[b + 1] = pending[b]
						b -= 1
					}
					pending[b + 1] = key
				}
			}
			for it in pending do append(ordered, it.msg_idx)
			clear(pending)
		}

		for idx in 0 ..< len(req.messages) {
			m := &req.messages[idx]
			if m.role != "tool" {
				flush_pending(&ordered, &pending, unresolved)
				unresolved = false
				if m.role == "assistant" {
					clear(&call_ids)
					for tc in m.tool_calls {
						if len(tc.id) > 0 do append(&call_ids, tc.id)
					}
				}
				append(&ordered, idx)
			} else {
				pos := -1
				if len(m.tool_call_id) > 0 {
					for cid, ci in call_ids {
						if cid == m.tool_call_id {
							pos = ci
							break
						}
					}
				}
				if pos == -1 do unresolved = true
				append(&pending, Pending_Tool{msg_idx = idx, pos = pos})
			}
		}
		flush_pending(&ordered, &pending, unresolved)
	}

	last_user := -1
	for oi, pos_i in ordered {
		if req.messages[oi].role == "user" do last_user = pos_i
	}

	sys_prefix_len = len(out)
	if sys_prefix_len > 0 do append(&marks, sys_prefix_len)
	in_leading_sys := true

	for oi, pos_i in ordered {
		m := &req.messages[oi]
		role := "system" if m.role == "developer" else m.role
		if role != "system" {
			in_leading_sys = false
		}

		switch role {
		case "system", "user":
			tokenizer.encode_special(tok, "<|im_start|>", &out)
			tokenizer.encode_into(tok, role, &out, allow_special = false)
			tokenizer.encode_into(tok, "\n", &out, allow_special = false)
			if e := encode_message_content(tok, m, vis, &out); e != "" {
				delete(out)
				return nil, 0, 0, thinking_open, effort, nil, e
			}
			tokenizer.encode_special(tok, "<|im_end|>", &out)
			tokenizer.encode_into(tok, "\n", &out, allow_special = false)
			if in_leading_sys {
				sys_prefix_len = len(out)
				append(&marks, sys_prefix_len)
			}
		case "assistant":
			tokenizer.encode_special(tok, "<|im_start|>", &out)
			tokenizer.encode_into(tok, "assistant\n", &out, allow_special = false)
			reasoning := ""
			if req.preserve_thinking || pos_i >= last_user {
				reasoning = strings.trim_space(m.reasoning_content)
			}
			content := strings.trim_space(m.content)
			tokenizer.encode_special(tok, "<think>", &out)
			if len(reasoning) > 0 {
				tokenizer.encode_into(tok, reasoning, &out, allow_special = false)
			}
			tokenizer.encode_special(tok, "</think>", &out)
			if len(content) > 0 {
				tokenizer.encode_into(tok, content, &out, allow_special = false)
			}
			if len(m.tool_calls) > 0 {
				emit_tool_calls_xml(tok, m.tool_calls[:], &out)
			}
			tokenizer.encode_special(tok, "<|im_end|>", &out)
			tokenizer.encode_into(tok, "\n", &out, allow_special = false)
		case "tool":
			tokenizer.encode_special(tok, "<|im_start|>", &out)
			tokenizer.encode_into(tok, "tool\n", &out, allow_special = false)
			if e := encode_message_content(tok, m, vis, &out); e != "" {
				delete(out)
				return nil, 0, 0, thinking_open, effort, nil, e
			}
			tokenizer.encode_into(tok, "\n", &out, allow_special = false)
			tokenizer.encode_special(tok, "<|im_end|>", &out)
			tokenizer.encode_into(tok, "\n", &out, allow_special = false)
		}
	}

	// Boundary right before the trailing assistant generation prompt (<|im_start|>assistant\n<think>):
	// snapshotting L2 (turn_snaps) here lets post-abort user steering hit L2 (~4 ms) instead of cold re-prefill.
	pre_gen_prefix_len = len(out)

	// Generation prompt
	tokenizer.encode_special(tok, "<|im_start|>", &out)
	tokenizer.encode_into(tok, "assistant\n", &out, allow_special = false)
	tokenizer.encode_special(tok, "<think>", &out)
	if !thinking_open {
		tokenizer.encode_special(tok, "</think>", &out)
	}

	return out[:], sys_prefix_len, pre_gen_prefix_len, thinking_open, effort, marks[:], ""
}

// --- Streaming <think> / <tool_call> XML parser + UTF-8 accumulator ---

Parser_State :: enum {
	IN_THINK,
	IN_CONTENT,
	IN_TOOL_CALL,
}

Stream_Event_Kind :: enum {
	REASONING,
	CONTENT,
	TOOL_CALL,
}

Stream_Event :: struct {
	kind:      Stream_Event_Kind,
	text:      string,         // for REASONING or CONTENT
	tool_call: Tool_Call_Info, // for TOOL_CALL
	tool_idx:  int,            // 0, 1, 2... for OpenAI delta.tool_calls[i].index
}

Stream_Parser :: struct {
	state:            Parser_State,
	utf8_pending:     [dynamic]u8,
	buf:              [dynamic]u8,
	tool_param_types: ^map[string]map[string]Param_Kind,
	tool_count:       int,
	skip_next_nl:     bool,
}

stream_parser_init :: proc(thinking_open: bool, param_types: ^map[string]map[string]Param_Kind) -> Stream_Parser {
	return Stream_Parser {
		state            = .IN_THINK if thinking_open else .IN_CONTENT,
		utf8_pending     = make([dynamic]u8, 0, 16),
		buf              = make([dynamic]u8, 0, 512),
		tool_param_types = param_types,
	}
}

stream_parser_destroy :: proc(p: ^Stream_Parser) {
	delete(p.utf8_pending)
	delete(p.buf)
}

// Compute how many trailing bytes of `s` could be a prefix of `needle` (excluding full match).
@(private)
partial_suffix_match :: proc(s: string, needle: string) -> int {
	max_k := min(len(s), len(needle) - 1)
	for k := max_k; k >= 1; k -= 1 {
		if s[len(s) - k:] == needle[:k] {
			return k
		}
	}
	return 0
}

// Write a JSON-escaped string (with enclosing quotes) into builder `b`.
write_json_string :: proc(b: ^strings.Builder, s: string) {
	strings.write_byte(b, '"')
	for i in 0 ..< len(s) {
		c := s[i]
		switch c {
		case '"':  strings.write_string(b, `\"`)
		case '\\': strings.write_string(b, `\\`)
		case '\b': strings.write_string(b, `\b`)
		case '\f': strings.write_string(b, `\f`)
		case '\n': strings.write_string(b, `\n`)
		case '\r': strings.write_string(b, `\r`)
		case '\t': strings.write_string(b, `\t`)
		case:
			if c < 0x20 {
				fmt.sbprintf(b, "\\u%04x", u32(c))
			} else {
				strings.write_byte(b, c)
			}
		}
	}
	strings.write_byte(b, '"')
}

// Strip single Qwen4 template boundary newline after `<parameter=...>` and before `</parameter>`.
@(private)
strip_single_boundary_nl :: proc(s: string) -> string {
	res := s
	if len(res) > 0 && res[0] == '\n' {
		res = res[1:]
	} else if len(res) >= 2 && res[0] == '\r' && res[1] == '\n' {
		res = res[2:]
	}
	if len(res) > 0 && res[len(res) - 1] == '\n' {
		res = res[:len(res) - 1]
		if len(res) > 0 && res[len(res) - 1] == '\r' {
			res = res[:len(res) - 1]
		}
	}
	return res
}

@(private)
write_typed_param_value :: proc(b: ^strings.Builder, raw_val: string, kind: Param_Kind) {
	trimmed := strings.trim_space(raw_val)
	switch kind {
	case .INTEGER:
		if _, ok := strconv.parse_i64(trimmed); ok && len(trimmed) > 0 {
			strings.write_string(b, trimmed)
			return
		}
	case .NUMBER:
		if _, ok := strconv.parse_f64(trimmed); ok && len(trimmed) > 0 {
			strings.write_string(b, trimmed)
			return
		}
	case .BOOLEAN:
		if trimmed == "true" || trimmed == "false" {
			strings.write_string(b, trimmed)
			return
		}
	case .OBJECT, .ARRAY:
		if len(trimmed) >= 2 {
			_, perr := json.parse(transmute([]u8)trimmed, .JSON, false, context.temp_allocator)
			if perr == .None {
				strings.write_string(b, trimmed)
				return
			}
		}
	case .STRING:
		// Always quote strings verbatim
	}
	write_json_string(b, raw_val)
}

// Parse a Qwen4 `<function=NAME><parameter=K>V</parameter></function>` (or JSON fallback) body into Tool_Call_Info.
parse_qwen4_tool_call_body :: proc(
	body: string,
	call_idx: int,
	param_types: ^map[string]map[string]Param_Kind,
	allocator := context.temp_allocator,
) -> (tc: Tool_Call_Info, ok: bool) {
	trimmed := strings.trim_space(body)
	if len(trimmed) == 0 do return tc, false

	// Fallback: JSON tool call {"name": "...", "arguments": {...}}
	if trimmed[0] == '{' {
		val, perr := json.parse(transmute([]u8)trimmed, .JSON, false, context.temp_allocator)
		if perr == .None {
			if obj, is_o := val.(json.Object); is_o {
				if nv, nok := obj["name"]; nok {
					if ns, sok := nv.(json.String); sok {
						args_str := "{}"
						if av, aok := obj["arguments"]; aok {
							if as, asok := av.(json.String); asok {
								args_str = strings.clone(as, allocator)
							} else {
								args_str = json_value_to_string(av, allocator)
							}
						}
						return Tool_Call_Info {
							id        = fmt.aprintf("call_%d", call_idx, allocator = allocator),
							name      = strings.clone(ns, allocator),
							arguments = args_str,
						}, true
					}
				}
			}
		}
	}

	// Primary Qwen4 XML format: <function=NAME> ... <parameter=KEY>VALUE</parameter> ... </function>
	fn_tag :: "<function="
	fn_start := strings.index(trimmed, fn_tag)
	if fn_start < 0 do return tc, false
	name_start := fn_start + len(fn_tag)
	name_end_rel := strings.index_byte(trimmed[name_start:], '>')
	if name_end_rel < 0 do return tc, false
	fn_name := strings.trim_space(trimmed[name_start : name_start + name_end_rel])
	if len(fn_name) == 0 do return tc, false

	rest := trimmed[name_start + name_end_rel + 1:]
	if fn_close := strings.last_index(rest, "</function>"); fn_close >= 0 {
		rest = rest[:fn_close]
	}

	var_types: map[string]Param_Kind
	has_schema := false
	if param_types != nil {
		if pm, found := param_types^[fn_name]; found {
			var_types = pm
			has_schema = true
		}
	}

	jb := strings.builder_make(allocator)
	strings.write_byte(&jb, '{')
	first_param := true

	p_tag :: "<parameter="
	p_end_tag :: "</parameter>"
	cur := 0
	for cur < len(rest) {
		ps_rel := strings.index(rest[cur:], p_tag)
		if ps_rel < 0 do break
		pk_start := cur + ps_rel + len(p_tag)
		pk_end_rel := strings.index_byte(rest[pk_start:], '>')
		if pk_end_rel < 0 do break
		pname := strings.trim_space(rest[pk_start : pk_start + pk_end_rel])
		val_start := pk_start + pk_end_rel + 1

		ve_rel := strings.index(rest[val_start:], p_end_tag)
		val_end: int
		if ve_rel >= 0 {
			val_end = val_start + ve_rel
			cur = val_end + len(p_end_tag)
		} else {
			val_end = len(rest)
			cur = len(rest)
		}
		raw_val := strip_single_boundary_nl(rest[val_start:val_end])

		if !first_param do strings.write_byte(&jb, ',')
		first_param = false
		write_json_string(&jb, pname)
		strings.write_byte(&jb, ':')

		kind := Param_Kind.STRING
		if has_schema {
			if k, kfound := var_types[pname]; kfound {
				kind = k
			}
		}
		write_typed_param_value(&jb, raw_val, kind)
	}
	strings.write_byte(&jb, '}')

	return Tool_Call_Info {
		id        = fmt.aprintf("call_%d", call_idx, allocator = allocator),
		name      = strings.clone(fn_name, allocator),
		arguments = strings.to_string(jb),
	}, true
}

// Feed raw decoded token bytes into Stream_Parser; appends complete UTF-8 Stream_Events into `events` (allocated with temp_allocator).
stream_parser_feed :: proc(p: ^Stream_Parser, raw_bytes: string, events: ^[dynamic]Stream_Event) {
	// 1. Accumulate bytes until we have valid complete UTF-8 prefix
	for i in 0 ..< len(raw_bytes) {
		append(&p.utf8_pending, raw_bytes[i])
	}
	valid_len := 0
	for valid_len < len(p.utf8_pending) {
		b0 := p.utf8_pending[valid_len]
		need := 1
		if (b0 & 0x80) == 0 {
			need = 1
		} else if (b0 & 0xE0) == 0xC0 {
			need = 2
		} else if (b0 & 0xF0) == 0xE0 {
			need = 3
		} else if (b0 & 0xF8) == 0xF0 {
			need = 4
		} else {
			// Invalid continuation byte: emit replacement or advance 1
			need = 1
		}
		if valid_len + need > len(p.utf8_pending) do break
		_, sz := utf8.decode_rune(p.utf8_pending[valid_len : valid_len + need])
		if sz == 0 do break
		valid_len += need
	}
	if valid_len == 0 do return

	for i in 0 ..< valid_len {
		append(&p.buf, p.utf8_pending[i])
	}
	// Shift remaining partial UTF-8 bytes
	rem_u := len(p.utf8_pending) - valid_len
	for i in 0 ..< rem_u do p.utf8_pending[i] = p.utf8_pending[valid_len + i]
	resize(&p.utf8_pending, rem_u)

	// 2. Drive tag state machine
	for {
		s := string(p.buf[:])
		if len(s) == 0 do break

		switch p.state {
		case .IN_THINK:
			end_tag :: "</think>"
			if idx := strings.index(s, end_tag); idx >= 0 {
				if idx > 0 {
					append(events, Stream_Event{kind = .REASONING, text = strings.clone(s[:idx], context.temp_allocator)})
				}
				consume := idx + len(end_tag)
				shift_buf(&p.buf, consume)
				p.state = .IN_CONTENT
				p.skip_next_nl = true
				continue
			}
			hold := partial_suffix_match(s, end_tag)
			emit_n := len(s) - hold
			if emit_n > 0 {
				append(events, Stream_Event{kind = .REASONING, text = strings.clone(s[:emit_n], context.temp_allocator)})
				shift_buf(&p.buf, emit_n)
			}
			return

		case .IN_CONTENT:
			if p.skip_next_nl {
				if len(s) > 0 && s[0] == '\n' {
					shift_buf(&p.buf, 1)
					p.skip_next_nl = false
					continue
				}
				p.skip_next_nl = false
			}
			tc_tag :: "<tool_call>"
			if idx := strings.index(s, tc_tag); idx >= 0 {
				if idx > 0 {
					append(events, Stream_Event{kind = .CONTENT, text = strings.clone(s[:idx], context.temp_allocator)})
				}
				shift_buf(&p.buf, idx + len(tc_tag))
				p.state = .IN_TOOL_CALL
				continue
			}
			hold := partial_suffix_match(s, tc_tag)
			emit_n := len(s) - hold
			if emit_n > 0 {
				append(events, Stream_Event{kind = .CONTENT, text = strings.clone(s[:emit_n], context.temp_allocator)})
				shift_buf(&p.buf, emit_n)
			}
			return

		case .IN_TOOL_CALL:
			tc_end :: "</tool_call>"
			if idx := strings.index(s, tc_end); idx >= 0 {
				body := s[:idx]
				if tc, ok := parse_qwen4_tool_call_body(body, p.tool_count, p.tool_param_types, context.temp_allocator); ok {
					append(events, Stream_Event{kind = .TOOL_CALL, tool_call = tc, tool_idx = p.tool_count})
					p.tool_count += 1
				} else if len(strings.trim_space(body)) > 0 {
					// Malformed tool call fallback -> emit raw content so nothing is lost
					append(events, Stream_Event{kind = .CONTENT, text = strings.clone(fmt.tprintf("<tool_call>%s</tool_call>", body), context.temp_allocator)})
				}
				shift_buf(&p.buf, idx + len(tc_end))
				p.state = .IN_CONTENT
				p.skip_next_nl = true
				continue
			}
			return
		}
	}
}

stream_parser_flush :: proc(p: ^Stream_Parser, events: ^[dynamic]Stream_Event) {
	if len(p.utf8_pending) > 0 {
		for b in p.utf8_pending do append(&p.buf, b)
		clear(&p.utf8_pending)
	}
	if len(p.buf) == 0 do return
	s := string(p.buf[:])
	switch p.state {
	case .IN_THINK:
		append(events, Stream_Event{kind = .REASONING, text = strings.clone(s, context.temp_allocator)})
	case .IN_CONTENT:
		if p.skip_next_nl && len(s) > 0 && s[0] == '\n' {
			s = s[1:]
		}
		if len(s) > 0 {
			append(events, Stream_Event{kind = .CONTENT, text = strings.clone(s, context.temp_allocator)})
		}
	case .IN_TOOL_CALL:
		if tc, ok := parse_qwen4_tool_call_body(s, p.tool_count, p.tool_param_types, context.temp_allocator); ok {
			append(events, Stream_Event{kind = .TOOL_CALL, tool_call = tc, tool_idx = p.tool_count})
			p.tool_count += 1
		} else {
			append(events, Stream_Event{kind = .CONTENT, text = strings.clone(s, context.temp_allocator)})
		}
	}
	clear(&p.buf)
}

@(private)
shift_buf :: proc(buf: ^[dynamic]u8, n: int) {
	if n <= 0 do return
	if n >= len(buf^) {
		clear(buf)
		return
	}
	rem := len(buf^) - n
	for i in 0 ..< rem {
		buf^[i] = buf^[n + i]
	}
	resize(buf, rem)
}
