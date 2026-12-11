package chud

// JSON launch profiles: one file per profile in `profiles/` (JSON5, so comments are allowed).
// Every key maps onto a chud setting; anything not given keeps the CLI default. Unknown keys and
// wrong types are reported as errors, so a typo never silently falls back to a default.
//
//   {
//     "name": "Qwen4 35B · UD-IQ2_XS · 128k",
//     "notes": "~6.2 GiB VRAM + ~0.45 GiB scratch",
//     "model": "~/models/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf",
//     "ctx_size": 131072, "moe_cache_mib": 3072, "mtp": 3,
//     "env": {"CHUD_MOE_ADMIT": "1"}
//   }
//
// Paths may start with "~/" or be relative to the profile file.

import "core:encoding/json"
import "core:fmt"
import "core:os"
import "core:slice"
import "core:strings"

import "model"

Profile :: struct {
	id:    string, // file stem, e.g. "qwen4-iq2-128k"
	path:  string,
	name:  string,
	notes: string,
	args:  CLI_Args,
	env:   [dynamic]Profile_Env,
	err:   string, // non-empty = invalid profile, cannot be launched
}

Profile_Env :: struct {
	key, value: string,
}

PROFILE_KEYS :: []string {
	"name", "notes", "model", "ple_gguf", "cpu_gguf_fallback", "ctx_size", "moe_cache_mib", "prefill_chunk", "mtp", "threads", "kv_f16",
	"greedy", "temp", "top_p", "top_k", "presence_penalty", "frequency_penalty", "repeat_penalty",
	"repeat_last_n", "host", "port", "alias", "reasoning_effort", "stats_interval", "env", "vision", "image_max_tokens",
}

// Load one profile. All memory comes from `allocator` (the caller owns the whole set).
profile_load :: proc(path: string, allocator := context.allocator) -> (p: Profile) {
	context.allocator = allocator
	p.path = strings.clone(path)
	p.id = strings.clone(os.stem(path))
	p.name = p.id
	p.args = default_args()
	p.args.serve = true
	p.args.moe_cache_mib = 3072 // run_model_qwen4's default when --moe-cache-mib is not given
	p.env = make([dynamic]Profile_Env)

	data, rerr := os.read_entire_file(path, context.temp_allocator)
	if rerr != nil {
		p.err = fmt.aprintf("cannot read file: %v", rerr)
		return
	}
	root, perr := json.parse(data, json.DEFAULT_SPECIFICATION, true, context.temp_allocator)
	if perr != nil {
		p.err = fmt.aprintf("invalid JSON: %v", perr)
		return
	}
	obj, is_obj := root.(json.Object)
	if !is_obj {
		p.err = strings.clone("top level must be an object")
		return
	}

	base_dir := os.dir(path)
	keys := slice.map_keys(obj, context.temp_allocator) or_else nil
	slice.sort(keys)
	for k in keys {
		if p.err != "" do break
		if !slice.contains(PROFILE_KEYS, k) {
			p.err = fmt.aprintf("unknown key %q", k)
			break
		}
		v := obj[k]
		a := &p.args
		switch k {
		case "name":              p.name = profile_str(&p, k, v)
		case "notes":             p.notes = profile_str(&p, k, v)
		case "model":             a.model_path = profile_path(&p, k, v, base_dir)
		case "ple_gguf":          a.ple_gguf = profile_path(&p, k, v, base_dir)
		case "cpu_gguf_fallback": a.cpu_gguf_fallback = profile_bool(&p, k, v)
		case "ctx_size":          a.ctx_size = profile_int(&p, k, v)
		case "moe_cache_mib":     a.moe_cache_mib = profile_int(&p, k, v); a.moe_cache_mib_set = true
		case "prefill_chunk":     a.prefill_chunk = profile_int(&p, k, v)
		case "mtp":               a.mtp_draft = profile_int(&p, k, v)
		case "threads":           a.threads = profile_int(&p, k, v)
		case "kv_f16":            a.kv_f16 = profile_bool(&p, k, v)
		case "greedy":            a.greedy = profile_bool(&p, k, v)
		case "temp":              a.temp = f32(profile_num(&p, k, v))
		case "top_p":             a.top_p = f32(profile_num(&p, k, v))
		case "top_k":             a.top_k = profile_int(&p, k, v)
		case "presence_penalty":  a.presence_penalty = f32(profile_num(&p, k, v))
		case "frequency_penalty": a.frequency_penalty = f32(profile_num(&p, k, v))
		case "repeat_penalty":    a.repeat_penalty = f32(profile_num(&p, k, v))
		case "repeat_last_n":     a.repeat_last_n = profile_int(&p, k, v)
		case "host":              a.host = profile_str(&p, k, v)
		case "port":              a.port = profile_int(&p, k, v)
		case "alias":             a.alias = profile_str(&p, k, v)
		case "reasoning_effort":  a.reasoning_effort = profile_str(&p, k, v)
		case "stats_interval":    a.stats_interval = profile_num(&p, k, v)
		case "env":               profile_env(&p, v)
		case "vision":            a.vision = profile_bool(&p, k, v)
		case "image_max_tokens":  a.image_max_tokens = profile_int(&p, k, v)
		}
	}
	if p.err != "" do return

	a := &p.args
	switch {
	case a.model_path == "":
		p.err = strings.clone(`"model" is required`)
	case a.ctx_size <= 0:
		p.err = strings.clone(`"ctx_size" must be positive`)
	case a.prefill_chunk < model.MIN_PREFILL_CHUNK || a.prefill_chunk > model.MAX_PREFILL_TOKENS:
		p.err = fmt.aprintf(`"prefill_chunk" must be %d..%d`, model.MIN_PREFILL_CHUNK, model.MAX_PREFILL_TOKENS)
	case a.mtp_draft < 0 || a.mtp_draft > model.MTP_MAX_DRAFT:
		p.err = fmt.aprintf(`"mtp" must be 0..%d`, model.MTP_MAX_DRAFT)
	case a.port <= 0 || a.port > 65535:
		p.err = strings.clone(`"port" must be 1..65535`)
	case !slice.contains([]string{"off", "low", "high", "xhigh"}, a.reasoning_effort):
		p.err = strings.clone(`"reasoning_effort" must be off, low, high or xhigh`)
	}
	return
}

// All *.json files in `dir`, sorted by file name.
profiles_load_dir :: proc(dir: string, allocator := context.allocator) -> (list: [dynamic]Profile, err: string) {
	context.allocator = allocator
	list = make([dynamic]Profile)
	entries, derr := os.read_all_directory_by_path(dir, context.temp_allocator)
	if derr != nil {
		return list, fmt.aprintf("cannot read %s: %v", dir, derr)
	}
	paths := make([dynamic]string, context.temp_allocator)
	for e in entries {
		if e.type == .Regular && strings.has_suffix(e.name, ".json") {
			append(&paths, e.fullpath)
		}
	}
	slice.sort(paths[:])
	for path in paths {
		append(&list, profile_load(path))
	}
	return list, ""
}

// Export the profile's env vars into this process (read by the engine at load time).
profile_apply_env :: proc(p: ^Profile) {
	for e in p.env {
		_ = os.set_env(e.key, e.value)
	}
}

profile_clear_env :: proc(p: ^Profile) {
	for e in p.env {
		_ = os.unset_env(e.key)
	}
}

// Deep copy (every string), so a running profile survives a reload of the profile list.
profile_clone :: proc(p: Profile, allocator := context.allocator) -> (c: Profile) {
	context.allocator = allocator
	c = p
	c.id = strings.clone(p.id)
	c.path = strings.clone(p.path)
	c.name = strings.clone(p.name)
	c.notes = strings.clone(p.notes)
	c.err = strings.clone(p.err)
	c.args.model_path = strings.clone(p.args.model_path)
	c.args.ple_gguf = strings.clone(p.args.ple_gguf)
	c.args.host = strings.clone(p.args.host)
	c.args.alias = strings.clone(p.args.alias)
	c.args.reasoning_effort = strings.clone(p.args.reasoning_effort)
	c.args.prompt = strings.clone(p.args.prompt)
	c.env = make([dynamic]Profile_Env, 0, len(p.env))
	for e in p.env {
		append(&c.env, Profile_Env{strings.clone(e.key), strings.clone(e.value)})
	}
	return
}

// The equivalent command line, for display.
profile_command :: proc(p: ^Profile, allocator := context.allocator) -> string {
	b := strings.builder_make(allocator)
	for e in p.env {
		fmt.sbprintf(&b, "%s=%s ", e.key, e.value)
	}
	a := &p.args
	fmt.sbprintf(&b, "./chud --serve --model %s", a.model_path)
	if a.ple_gguf != "" do fmt.sbprintf(&b, " --ple-gguf %s", a.ple_gguf)
	if a.cpu_gguf_fallback do strings.write_string(&b, " --cpu-gguf-fallback")
	if a.vision do fmt.sbprintf(&b, " --vision --image-max-tokens %d", a.image_max_tokens)
	fmt.sbprintf(&b, " --host %s --port %d", a.host, a.port)
	if a.alias != "" do fmt.sbprintf(&b, " --alias %s", a.alias)
	fmt.sbprintf(&b, " --ctx-size %d --moe-cache-mib %d --mtp %d --threads %d", a.ctx_size, a.moe_cache_mib, a.mtp_draft, a.threads)
	if a.prefill_chunk != model.DEFAULT_PREFILL_CHUNK do fmt.sbprintf(&b, " --prefill-chunk %d", a.prefill_chunk)
	if a.kv_f16 do strings.write_string(&b, " --kv-f16")
	if a.greedy do strings.write_string(&b, " --greedy")
	fmt.sbprintf(&b, " --temp %g --top-p %g --top-k %d", a.temp, a.top_p, a.top_k)
	if a.presence_penalty != 0 do fmt.sbprintf(&b, " --presence-penalty %g", a.presence_penalty)
	if a.frequency_penalty != 0 do fmt.sbprintf(&b, " --frequency-penalty %g", a.frequency_penalty)
	if a.repeat_penalty != 1 do fmt.sbprintf(&b, " --repeat-penalty %g", a.repeat_penalty)
	if a.repeat_last_n != 256 do fmt.sbprintf(&b, " --repeat-last-n %d", a.repeat_last_n)
	if a.reasoning_effort != "high" do fmt.sbprintf(&b, " --reasoning-effort %s", a.reasoning_effort)
	if a.stats_interval >= 0 do fmt.sbprintf(&b, " --stats-interval %g", a.stats_interval)
	return strings.to_string(b)
}

@(private = "file")
profile_type_error :: proc(p: ^Profile, key, want: string) {
	if p.err == "" do p.err = fmt.aprintf("%q must be %s", key, want)
}

@(private = "file")
profile_str :: proc(p: ^Profile, key: string, v: json.Value) -> string {
	if s, ok := v.(json.String); ok do return strings.clone(s)
	profile_type_error(p, key, "a string")
	return ""
}

@(private = "file")
profile_num :: proc(p: ^Profile, key: string, v: json.Value) -> f64 {
	#partial switch n in v {
	case json.Integer: return f64(n)
	case json.Float:   return n
	}
	profile_type_error(p, key, "a number")
	return 0
}

@(private = "file")
profile_int :: proc(p: ^Profile, key: string, v: json.Value) -> int {
	if n, ok := v.(json.Integer); ok do return int(n)
	profile_type_error(p, key, "an integer")
	return 0
}

@(private = "file")
profile_bool :: proc(p: ^Profile, key: string, v: json.Value) -> bool {
	if b, ok := v.(json.Boolean); ok do return b
	profile_type_error(p, key, "true or false")
	return false
}

@(private = "file")
profile_path :: proc(p: ^Profile, key: string, v: json.Value, base_dir: string) -> string {
	s := profile_str(p, key, v)
	if s == "" do return s
	if strings.has_prefix(s, "~/") {
		home := os.get_env("HOME", context.temp_allocator)
		return strings.concatenate({home, s[1:]})
	}
	if !strings.has_prefix(s, "/") {
		joined, _ := os.join_path({base_dir, s}, context.allocator)
		return joined
	}
	return s
}

@(private = "file")
profile_env :: proc(p: ^Profile, v: json.Value) {
	obj, ok := v.(json.Object)
	if !ok {
		profile_type_error(p, "env", "an object of strings")
		return
	}
	keys := slice.map_keys(obj, context.temp_allocator) or_else nil
	slice.sort(keys)
	for k in keys {
		val: string
		#partial switch x in obj[k] {
		case json.String:  val = strings.clone(x)
		case json.Integer: val = fmt.aprintf("%d", x)
		case json.Float:   val = fmt.aprintf("%g", x)
		case json.Boolean: val = strings.clone("1" if x else "0")
		case:
			p.err = fmt.aprintf("env %q must be a string, number or boolean", k)
			return
		}
		append(&p.env, Profile_Env{strings.clone(k), val})
	}
}
