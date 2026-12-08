package chud_gguf

import "core:fmt"
import "core:mem"
import "core:slice"
import "core:strings"
import "core:sys/linux"

import q "../quant"

GGUF_MAGIC :: u32(0x46554747) // "GGUF" little-endian

KV_Type :: enum u32 {
	UINT8   = 0,
	INT8    = 1,
	UINT16  = 2,
	INT16   = 3,
	UINT32  = 4,
	INT32   = 5,
	FLOAT32 = 6,
	BOOL    = 7,
	STRING  = 8,
	ARRAY   = 9,
	UINT64  = 10,
	INT64   = 11,
	FLOAT64 = 12,
}

KV_Value :: struct {
	type:       KV_Type,
	elem_type:  KV_Type, // valid when type == .ARRAY
	u64_val:    u64,
	i64_val:    i64,
	f64_val:    f64,
	bool_val:   bool,
	str_val:    string, // slice into mmap
	arr_len:    u64,
	arr_ptr:    rawptr, // points into mmap (contiguous scalars or packed strings)
	arr_strs:   []string, // populated for string arrays (slices into mmap)
}

Tensor_Info :: struct {
	name:       string, // slice into mmap
	ndims:      u32,
	dims:       [4]u64, // GGML order: dims[0]=ne0 (cols), dims[1]=ne1 (rows), dims[2]=ne2 (experts)
	ggml_type:  u32,
	format:     q.Quant_Format,
	offset:     u64,    // relative to shard data_offset
	data_ptr:   rawptr, // direct pointer inside mmap
	byte_size:  u64,
	shard_idx:  int,
}

Shard :: struct {
	path:        string,
	base:        rawptr,
	size:        uint,
	data_offset: u64,
}

GGUF_File :: struct {
	shards:  [dynamic]Shard,
	kv:      map[string]KV_Value,
	tensors: map[string]Tensor_Info,
	arch:    string,
}

Model_HParams :: struct {
	arch:                   string,
	block_count:            int,
	context_length:         int,
	embedding_length:       int,
	feed_forward_length:    int,
	head_count:             int,
	head_count_kv:          int,
	key_length:             int,
	value_length:           int,
	rope_dim_count:         int,
	rope_freq_base:         f32,
	rms_eps:                f32,
	full_attention_interval: int,

	// Gated DeltaNet / SSM params
	ssm_conv_kernel:        int,
	ssm_state_size:         int,
	ssm_group_count:        int,
	ssm_time_step_rank:     int,
	ssm_inner_size:         int,

	// MoE / Qwen4 params
	expert_count:           int,
	expert_used_count:      int,
	expert_ff_length:       int,
	expert_shared_ff_length: int,
	hc_count:               int,
	hc_low_rank:            int,
	indexer_head_count:     int,
	indexer_key_length:     int,
	indexer_top_k:          int,
}

@(private)
Reader :: struct {
	base: [^]u8,
	pos:  u64,
	size: u64,
}

@(private)
r_u8 :: proc(r: ^Reader) -> u8 {
	v := r.base[r.pos]
	r.pos += 1
	return v
}

@(private)
r_u16 :: proc(r: ^Reader) -> u16 {
	v := (cast(^u16)&r.base[r.pos])^
	r.pos += 2
	return v
}

@(private)
r_u32 :: proc(r: ^Reader) -> u32 {
	v := (cast(^u32)&r.base[r.pos])^
	r.pos += 4
	return v
}

@(private)
r_u64 :: proc(r: ^Reader) -> u64 {
	v := (cast(^u64)&r.base[r.pos])^
	r.pos += 8
	return v
}

@(private)
r_f32 :: proc(r: ^Reader) -> f32 {
	v := (cast(^f32)&r.base[r.pos])^
	r.pos += 4
	return v
}

@(private)
r_f64 :: proc(r: ^Reader) -> f64 {
	v := (cast(^f64)&r.base[r.pos])^
	r.pos += 8
	return v
}

@(private)
r_string :: proc(r: ^Reader) -> string {
	n := r_u64(r)
	s := strings.string_from_ptr(&r.base[r.pos], int(n))
	r.pos += n
	return s
}

@(private)
scalar_byte_size :: proc(t: KV_Type) -> u64 {
	switch t {
	case .UINT8, .INT8, .BOOL: return 1
	case .UINT16, .INT16:      return 2
	case .UINT32, .INT32, .FLOAT32: return 4
	case .UINT64, .INT64, .FLOAT64: return 8
	case .STRING, .ARRAY:      return 0
	}
	return 0
}

@(private)
read_kv_value :: proc(r: ^Reader, t: KV_Type) -> (val: KV_Value, ok: bool) {
	val.type = t
	switch t {
	case .UINT8:
		v := r_u8(r)
		val.u64_val = u64(v); val.i64_val = i64(v); val.f64_val = f64(v)
	case .INT8:
		v := i8(r_u8(r))
		val.i64_val = i64(v); val.u64_val = u64(v); val.f64_val = f64(v)
	case .UINT16:
		v := r_u16(r)
		val.u64_val = u64(v); val.i64_val = i64(v); val.f64_val = f64(v)
	case .INT16:
		v := i16(r_u16(r))
		val.i64_val = i64(v); val.u64_val = u64(v); val.f64_val = f64(v)
	case .UINT32:
		v := r_u32(r)
		val.u64_val = u64(v); val.i64_val = i64(v); val.f64_val = f64(v)
	case .INT32:
		v := i32(r_u32(r))
		val.i64_val = i64(v); val.u64_val = u64(v); val.f64_val = f64(v)
	case .FLOAT32:
		v := r_f32(r)
		val.f64_val = f64(v)
	case .BOOL:
		v := r_u8(r) != 0
		val.bool_val = v; val.u64_val = 1 if v else 0
	case .STRING:
		val.str_val = r_string(r)
	case .UINT64:
		v := r_u64(r)
		val.u64_val = v; val.i64_val = i64(v); val.f64_val = f64(v)
	case .INT64:
		v := i64(r_u64(r))
		val.i64_val = v; val.u64_val = u64(v); val.f64_val = f64(v)
	case .FLOAT64:
		val.f64_val = r_f64(r)
	case .ARRAY:
		et := KV_Type(r_u32(r))
		cnt := r_u64(r)
		val.elem_type = et
		val.arr_len = cnt
		val.arr_ptr = &r.base[r.pos]
		if et == .STRING {
			strs := make([]string, int(cnt))
			for i in 0 ..< int(cnt) {
				strs[i] = r_string(r)
			}
			val.arr_strs = strs
		} else {
			sz := scalar_byte_size(et)
			if sz == 0 {
				fmt.eprintf("[gguf ERROR] Unsupported nested array elem type %v\n", et)
				return val, false
			}
			r.pos += cnt * sz
		}
	case:
		fmt.eprintf("[gguf ERROR] Unknown KV type %v\n", t)
		return val, false
	}
	return val, true
}

@(private)
load_single_shard :: proc(g: ^GGUF_File, path: string, parse_kv: bool) -> (split_count: int, ok: bool) {
	cpath := strings.clone_to_cstring(path, context.temp_allocator)
	fd, open_err := linux.open(cpath, {})
	if open_err != .NONE {
		fmt.eprintf("[gguf ERROR] Failed to open '%s': %v\n", path, open_err)
		return 0, false
	}
	defer linux.close(fd)

	st: linux.Stat
	if fstat_err := linux.fstat(fd, &st); fstat_err != .NONE {
		fmt.eprintf("[gguf ERROR] fstat failed on '%s': %v\n", path, fstat_err)
		return 0, false
	}
	file_size := uint(st.size)
	if file_size < 24 {
		fmt.eprintf("[gguf ERROR] File '%s' too small (%d bytes)\n", path, file_size)
		return 0, false
	}

	mapped, mmap_err := linux.mmap(0, file_size, {.READ}, {.PRIVATE}, fd, 0)
	if mmap_err != .NONE || mapped == nil {
		fmt.eprintf("[gguf ERROR] mmap failed on '%s': %v\n", path, mmap_err)
		return 0, false
	}

	shard_idx := len(g.shards)
	r := Reader{base = cast([^]u8)mapped, pos = 0, size = u64(file_size)}

	magic := r_u32(&r)
	if magic != GGUF_MAGIC {
		fmt.eprintf("[gguf ERROR] Bad magic in '%s': 0x%08x\n", path, magic)
		linux.munmap(mapped, file_size)
		return 0, false
	}
	ver := r_u32(&r)
	if ver < 2 || ver > 3 {
		fmt.eprintf("[gguf ERROR] Unsupported GGUF version %d in '%s'\n", ver, path)
		linux.munmap(mapped, file_size)
		return 0, false
	}

	n_tensors := r_u64(&r)
	n_kv := r_u64(&r)
	alignment: u64 = 32
	sc := 1

	for _ in u64(0) ..< n_kv {
		key := r_string(&r)
		vtype := KV_Type(r_u32(&r))
		val, v_ok := read_kv_value(&r, vtype)
		if !v_ok {
			linux.munmap(mapped, file_size)
			return 0, false
		}
		if key == "general.alignment" && val.u64_val > 0 {
			alignment = val.u64_val
		}
		if key == "split.count" {
			sc = int(val.u64_val)
		}
		if parse_kv {
			if prev, exists := g.kv[key]; exists && len(prev.arr_strs) > 0 {
				delete(prev.arr_strs)
			}
			g.kv[key] = val
		} else {
			if len(val.arr_strs) > 0 {
				delete(val.arr_strs)
			}
		}
	}

	// Read tensor headers first, then compute aligned data_offset
	temp_tensors := make([]Tensor_Info, int(n_tensors), context.temp_allocator)
	for i in 0 ..< int(n_tensors) {
		name := r_string(&r)
		ndims := r_u32(&r)
		dims: [4]u64 = {1, 1, 1, 1}
		for d in u32(0) ..< ndims {
			dim_v := r_u64(&r)
			if d < 4 {
				dims[d] = dim_v
			}
		}
		ggml_t := r_u32(&r)
		off := r_u64(&r)
		fmt_e := q.ggml_type_to_format(ggml_t)
		bsz := q.tensor_byte_size(fmt_e, dims, ndims)
		temp_tensors[i] = Tensor_Info {
			name      = name,
			ndims     = ndims,
			dims      = dims,
			ggml_type = ggml_t,
			format    = fmt_e,
			offset    = off,
			byte_size = bsz,
			shard_idx = shard_idx,
		}
	}

	data_offset := ((r.pos + alignment - 1) / alignment) * alignment
	append(&g.shards, Shard {
		path        = strings.clone(path),
		base        = mapped,
		size        = file_size,
		data_offset = data_offset,
	})

	for &t in temp_tensors {
		t.data_ptr = rawptr(uintptr(mapped) + uintptr(data_offset + t.offset))
		g.tensors[t.name] = t

		// Apply MADV_RANDOM on huge lazy embedding tables (e.g., shard 2 per_layer_token_embd 11 GB)
		if strings.contains(t.name, "per_layer_token_embd") && t.byte_size >= 64 * 1024 * 1024 {
			page_mask := uintptr(4095)
			p_start := uintptr(t.data_ptr) & ~page_mask
			p_len := uint((uintptr(t.data_ptr) - p_start) + uintptr(t.byte_size))
			linux.madvise(rawptr(p_start), p_len, .RANDOM)
		}
	}

	return sc, true
}

@(private)
derive_shard_path :: proc(first_path: string, idx_1based: int, total: int) -> (string, bool) {
	needle := fmt.tprintf("-00001-of-%05d.gguf", total)
	if !strings.contains(first_path, needle) {
		return "", false
	}
	repl := fmt.tprintf("-%05d-of-%05d.gguf", idx_1based, total)
	out, _ := strings.replace_all(first_path, needle, repl, context.temp_allocator)
	return out, true
}

load :: proc(path: string) -> (g: GGUF_File, ok: bool) {
	g.shards = make([dynamic]Shard)
	g.kv = make(map[string]KV_Value)
	g.tensors = make(map[string]Tensor_Info)

	split_count, s0_ok := load_single_shard(&g, path, true)
	if !s0_ok {
		unload(&g)
		return g, false
	}

	if split_count > 1 {
		for s in 2 ..= split_count {
			sp, p_ok := derive_shard_path(path, s, split_count)
			if !p_ok {
				fmt.eprintf("[gguf ERROR] Could not derive shard %d/%d path from '%s'\n", s, split_count, path)
				unload(&g)
				return g, false
			}
			if _, ok_s := load_single_shard(&g, sp, false); !ok_s {
				unload(&g)
				return g, false
			}
		}
	}

	g.arch = get_string(&g, "general.architecture", "")
	return g, true
}

unload :: proc(g: ^GGUF_File) {
	for _, val in g.kv {
		if len(val.arr_strs) > 0 {
			delete(val.arr_strs)
		}
	}
	delete(g.kv)
	delete(g.tensors)
	for &s in g.shards {
		if s.base != nil {
			linux.munmap(s.base, s.size)
		}
		delete(s.path)
	}
	delete(g.shards)
}

get_int :: proc(g: ^GGUF_File, key: string, def: int = 0) -> int {
	if v, ok := g.kv[key]; ok {
		return int(v.i64_val)
	}
	return def
}

get_u64 :: proc(g: ^GGUF_File, key: string, def: u64 = 0) -> u64 {
	if v, ok := g.kv[key]; ok {
		return v.u64_val
	}
	return def
}

get_f32 :: proc(g: ^GGUF_File, key: string, def: f32 = 0) -> f32 {
	if v, ok := g.kv[key]; ok {
		return f32(v.f64_val)
	}
	return def
}

get_bool :: proc(g: ^GGUF_File, key: string, def: bool = false) -> bool {
	if v, ok := g.kv[key]; ok {
		return v.bool_val
	}
	return def
}

get_string :: proc(g: ^GGUF_File, key: string, def: string = "") -> string {
	if v, ok := g.kv[key]; ok && v.type == .STRING {
		return v.str_val
	}
	return def
}

get_string_array :: proc(g: ^GGUF_File, key: string) -> ([]string, bool) {
	if v, ok := g.kv[key]; ok && v.type == .ARRAY && v.elem_type == .STRING {
		return v.arr_strs, true
	}
	return nil, false
}

get_i32_array :: proc(g: ^GGUF_File, key: string) -> ([]i32, bool) {
	if v, ok := g.kv[key]; ok && v.type == .ARRAY && v.elem_type == .INT32 {
		return slice.from_ptr(cast([^]i32)v.arr_ptr, int(v.arr_len)), true
	}
	return nil, false
}

// Generic integer/bool GGUF array reader (allocates a []u64 slice in allocator).
get_u64_array :: proc(g: ^GGUF_File, key: string, allocator := context.allocator) -> ([]u64, bool) {
	v, ok := g.kv[key]
	if !ok || v.type != .ARRAY do return nil, false
	n := int(v.arr_len)
	out := make([]u64, n, allocator)
	#partial switch v.elem_type {
	case .UINT8, .BOOL:
		p := cast([^]u8)v.arr_ptr
		for i in 0 ..< n do out[i] = u64(p[i])
	case .INT8:
		p := cast([^]i8)v.arr_ptr
		for i in 0 ..< n do out[i] = u64(p[i])
	case .UINT16:
		p := cast([^]u16)v.arr_ptr
		for i in 0 ..< n do out[i] = u64(p[i])
	case .INT16:
		p := cast([^]i16)v.arr_ptr
		for i in 0 ..< n do out[i] = u64(p[i])
	case .UINT32:
		p := cast([^]u32)v.arr_ptr
		for i in 0 ..< n do out[i] = u64(p[i])
	case .INT32:
		p := cast([^]i32)v.arr_ptr
		for i in 0 ..< n do out[i] = u64(p[i])
	case .UINT64:
		p := cast([^]u64)v.arr_ptr
		for i in 0 ..< n do out[i] = p[i]
	case .INT64:
		p := cast([^]i64)v.arr_ptr
		for i in 0 ..< n do out[i] = u64(p[i])
	case:
		delete(out, allocator)
		return nil, false
	}
	return out, true
}

get_tensor :: proc(g: ^GGUF_File, name: string) -> (Tensor_Info, bool) {
	t, ok := g.tensors[name]
	return t, ok
}

read_hparams :: proc(g: ^GGUF_File) -> Model_HParams {
	p := g.arch
	k :: proc(prefix, suffix: string) -> string {
		return fmt.tprintf("%s.%s", prefix, suffix)
	}
	hp := Model_HParams {
		arch                    = p,
		block_count             = get_int(g, k(p, "block_count")),
		context_length          = get_int(g, k(p, "context_length"), 4096),
		embedding_length        = get_int(g, k(p, "embedding_length")),
		feed_forward_length     = get_int(g, k(p, "feed_forward_length")),
		head_count              = get_int(g, k(p, "attention.head_count")),
		head_count_kv           = get_int(g, k(p, "attention.head_count_kv")),
		key_length              = get_int(g, k(p, "attention.key_length")),
		value_length            = get_int(g, k(p, "attention.value_length")),
		rope_dim_count          = get_int(g, k(p, "rope.dimension_count")),
		rope_freq_base          = get_f32(g, k(p, "rope.freq_base"), 10000.0),
		rms_eps                 = get_f32(g, k(p, "attention.layer_norm_rms_epsilon"), 1e-6),
		full_attention_interval = get_int(g, k(p, "full_attention_interval"), 1),

		ssm_conv_kernel         = get_int(g, k(p, "ssm.conv_kernel")),
		ssm_state_size          = get_int(g, k(p, "ssm.state_size")),
		ssm_group_count         = get_int(g, k(p, "ssm.group_count")),
		ssm_time_step_rank      = get_int(g, k(p, "ssm.time_step_rank")),
		ssm_inner_size          = get_int(g, k(p, "ssm.inner_size")),

		expert_count            = get_int(g, k(p, "expert_count")),
		expert_used_count       = get_int(g, k(p, "expert_used_count")),
		expert_ff_length        = get_int(g, k(p, "expert_feed_forward_length")),
		expert_shared_ff_length = get_int(g, k(p, "expert_shared_feed_forward_length")),
		hc_count                = get_int(g, k(p, "hyper_connection.count")),
		hc_low_rank             = get_int(g, k(p, "hyper_connection.low_rank")),
		indexer_head_count      = get_int(g, k(p, "attention.indexer.head_count")),
		indexer_key_length      = get_int(g, k(p, "attention.indexer.key_length")),
		indexer_top_k           = get_int(g, k(p, "attention.indexer.top_k")),
	}
	if hp.key_length == 0 && hp.head_count > 0 {
		hp.key_length = hp.embedding_length / hp.head_count
	}
	if hp.value_length == 0 {
		hp.value_length = hp.key_length
	}
	if hp.rope_dim_count == 0 {
		hp.rope_dim_count = hp.key_length
	}
	return hp
}
