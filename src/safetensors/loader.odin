package chud_safetensors

import "core:encoding/json"
import "core:fmt"
import "core:os"
import "core:slice"
import "core:strings"
import "core:sys/linux"

Safetensors_Dtype :: enum {
	UNKNOWN,
	F32,
	F16,
	BF16,
	I16,
	I32,
	I64,
	U8,
}

Safetensors_Tensor :: struct {
	name:      string,
	dtype:     Safetensors_Dtype,
	shape:     [4]u64,
	n_dims:    int,
	data_ptr:  rawptr,
	byte_size: u64,
}

Safetensors_Shard :: struct {
	path:     string,
	fd:       linux.Fd,
	map_ptr:  rawptr,
	map_size: uint,
}

Safetensors_Model :: struct {
	dir:     string,
	shards:  [dynamic]Safetensors_Shard,
	tensors: map[string]Safetensors_Tensor,
}

@(private)
parse_dtype :: proc(s: string) -> Safetensors_Dtype {
	switch s {
	case "F32":  return .F32
	case "F16":  return .F16
	case "BF16": return .BF16
	case "I16":  return .I16
	case "I32":  return .I32
	case "I64":  return .I64
	case "U8":   return .U8
	}
	return .UNKNOWN
}

load_dir :: proc(dir_path: string) -> (m: Safetensors_Model, ok: bool) {
	m.dir = strings.clone(dir_path)
	m.tensors = make(map[string]Safetensors_Tensor, 131072)
	defer if !ok {
		unload(&m)
	}

	d_handle, derr := os.open(dir_path)
	if derr != nil {
		fmt.eprintf("[safetensors ERROR] Failed to open directory '%s': %v\n", dir_path, derr)
		return m, false
	}
	entries, rerr := os.read_dir(d_handle, -1, context.temp_allocator)
	os.close(d_handle)
	if rerr != nil {
		fmt.eprintf("[safetensors ERROR] Failed to read directory '%s': %v\n", dir_path, rerr)
		return m, false
	}

	paths := make([dynamic]string, 0, 16)
	defer {
		for p in paths do delete(p)
		delete(paths)
	}
	for fi in entries {
		if strings.has_suffix(fi.name, ".safetensors") {
			append(&paths, fmt.aprintf("%s/%s", strings.trim_right(dir_path, "/"), fi.name))
		}
	}
	if len(paths) == 0 {
		fmt.eprintf("[safetensors ERROR] No .safetensors files found in '%s'\n", dir_path)
		return m, false
	}
	slice.sort(paths[:])

	for p in paths {
		cpath := strings.clone_to_cstring(p, context.temp_allocator)
		fd, oerr := linux.open(cpath, {})
		if oerr != .NONE {
			fmt.eprintf("[safetensors ERROR] Failed to open '%s': %v\n", p, oerr)
			return m, false
		}
		st: linux.Stat
		if serr := linux.fstat(fd, &st); serr != .NONE || st.size < 16 {
			linux.close(fd)
			fmt.eprintf("[safetensors ERROR] Invalid file size for '%s'\n", p)
			return m, false
		}
		fsize := uint(st.size)
		ptr, merr := linux.mmap(0, fsize, {.READ}, {.PRIVATE}, fd, 0)
		if merr != .NONE {
			linux.close(fd)
			fmt.eprintf("[safetensors ERROR] mmap failed for '%s': %v\n", p, merr)
			return m, false
		}

		append(&m.shards, Safetensors_Shard {
			path     = strings.clone(p),
			fd       = fd,
			map_ptr  = ptr,
			map_size = fsize,
		})

		hlen := (cast(^u64)ptr)^
		if 8 + uint(hlen) > fsize {
			fmt.eprintf("[safetensors ERROR] Header length %d exceeds file size %d in '%s'\n", hlen, fsize, p)
			return m, false
		}
		hdr_bytes := (cast([^]u8)(uintptr(ptr) + 8))[:int(hlen)]
		data_base := uintptr(ptr) + 8 + uintptr(hlen)

		root, jerr := json.parse(hdr_bytes, .JSON, true, context.temp_allocator)
		if jerr != .None {
			fmt.eprintf("[safetensors ERROR] JSON header parse failed for '%s': %v\n", p, jerr)
			return m, false
		}
		obj, is_obj := root.(json.Object)
		if !is_obj {
			fmt.eprintf("[safetensors ERROR] Header is not a JSON object in '%s'\n", p)
			return m, false
		}

		for tname, tval in obj {
			if tname == "__metadata__" do continue
			tobj, tok := tval.(json.Object)
			if !tok do continue

			dt := Safetensors_Dtype.UNKNOWN
			if dv, dok := tobj["dtype"]; dok {
				if ds, sok := dv.(json.String); sok {
					dt = parse_dtype(ds)
				}
			}

			shape: [4]u64
			nd := 0
			if sv, sok := tobj["shape"]; sok {
				if sarr, aok := sv.(json.Array); aok {
					for elem in sarr {
						if nd >= 4 do break
						if iv, iok := elem.(json.Integer); iok {
							shape[nd] = u64(iv)
							nd += 1
						}
					}
				}
			}

			o0, o1: u64
			if ov, ook := tobj["data_offsets"]; ook {
				if oarr, aok := ov.(json.Array); aok && len(oarr) == 2 {
					if v0, ok0 := oarr[0].(json.Integer); ok0 do o0 = u64(v0)
					if v1, ok1 := oarr[1].(json.Integer); ok1 do o1 = u64(v1)
				}
			}
			if o1 < o0 || 8 + uint(hlen) + uint(o1) > fsize {
				continue
			}

			key := strings.clone(tname)
			m.tensors[key] = Safetensors_Tensor {
				name      = key,
				dtype     = dt,
				shape     = shape,
				n_dims    = nd,
				data_ptr  = rawptr(data_base + uintptr(o0)),
				byte_size = o1 - o0,
			}
		}
		free_all(context.temp_allocator)
	}

	return m, true
}

unload :: proc(m: ^Safetensors_Model) {
	for k in m.tensors {
		delete(k)
	}
	delete(m.tensors)
	for &sh in m.shards {
		if sh.map_ptr != nil && sh.map_size > 0 {
			linux.munmap(sh.map_ptr, sh.map_size)
		}
		if sh.fd >= 0 {
			linux.close(sh.fd)
		}
		delete(sh.path)
	}
	delete(m.shards)
	delete(m.dir)
}

get_tensor :: proc(m: ^Safetensors_Model, name: string) -> (Safetensors_Tensor, bool) {
	t, ok := m.tensors[name]
	return t, ok
}
