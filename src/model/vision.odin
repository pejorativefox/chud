package chud_model

// CPU vision encoder for Qwen4 (Qwen3-VL style ViT, `model.visual.*` in the EXL3 safetensors).
//
//   image -> RGB8 -> smart_resize (sides multiple of 32, area <= image_max_tokens * 32*32) -> bicubic resize
//         -> 16x16 patches in 2x2-merge block order -> patch conv (+ bilinear learned pos-embed)
//         -> 27 x [LN -> qkv -> 2-D RoPE -> full attention -> proj ; LN -> fc1 -> gelu_tanh -> fc2]
//         -> LN -> 4 patches concat (4608) -> fc1 -> gelu -> fc2 -> 2048-d embedding per merged token
//
// Weights stay BF16 in the mmapped safetensors (~852 MiB of page cache, no VRAM); the AVX2 GEMMs pack them per
// task (src/cpu/avx2_vision.c). References: HF Qwen3VLVisionModel and llama.cpp mtmd qwen3vl.

import "core:encoding/base64"
import "core:fmt"
import "core:image"
import _ "core:image/bmp"
import _ "core:image/jpeg"
import _ "core:image/png"
import _ "core:image/qoi"
import _ "core:image/tga"
import "core:math"
import "core:os"
import "core:strings"
import "core:time"

import "../cpu"
import "../safetensors"

foreign import avx2v "../../build/libavx2_kernels.a"

@(default_calling_convention = "c")
foreign avx2v {
	chud_vis_gemm_task :: proc(A: [^]f32, lda: i32, B: rawptr, b_bf16: i32, ldb: i32, n_total: i32, bias: [^]f32, act: i32, C: [^]f32, ldc: i32, K: i32, m0, m1, n0, n1: i32, accum_c: i32) ---
	chud_vis_layernorm_rows :: proc(x: [^]f32, y: [^]f32, w: [^]f32, b: [^]f32, dim: i32, eps: f32, r0, r1: i32) ---
	chud_vis_rope_rows :: proc(qkv: [^]f32, n_head, head_dim: i32, cs, sn: [^]f32, r0, r1: i32) ---
	chud_vis_transpose_v :: proc(qkv: [^]f32, vt: [^]f32, n_tok, n_head, head_dim: i32, h0, h1: i32) ---
	chud_vis_attn_task :: proc(qkv: [^]f32, vt: [^]f32, out: [^]f32, n_tok, n_head, head_dim: i32, scale: f32, h, q0, q1: i32) ---
	chud_vis_gemm_ref :: proc(A: [^]f32, lda: i32, B: rawptr, b_bf16: i32, ldb: i32, bias: [^]f32, C: [^]f32, ldc: i32, M, N, K: i32) ---
}

VIS_ACT_NONE      :: 0
VIS_ACT_GELU_TANH :: 1
VIS_ACT_GELU_ERF  :: 2

VIS_PATCH  :: 16
VIS_MERGE  :: 2
VIS_FACTOR :: VIS_PATCH * VIS_MERGE // 32 px per merged token side
VIS_TM     :: 96                    // GEMM / attention rows per task (multiple of the 6-row micro-kernel)
VIS_TN     :: 128                   // GEMM columns per task (VIS_NB in the C kernels)

DEFAULT_IMAGE_MAX_TOKENS :: 576 // ~768x768: ~2,300 patches, a few seconds on 8 Zen 3 cores
DEFAULT_IMAGE_MIN_TOKENS :: 64  // HF Qwen3-VL shortest_edge 65536 px
VISION_CACHE_IMAGES      :: 16

Vision_Layer :: struct {
	norm1_w, norm1_b, norm2_w, norm2_b: []f32,
	qkv_b, proj_b, fc1_b, fc2_b:        []f32,
	qkv_w, proj_w, fc1_w, fc2_w:        rawptr, // BF16 [out][in], mmapped
}

Vision_Image :: struct {
	id:       u32,
	hash:     u64,
	nx, ny:   int, // merged grid (tokens per row / column)
	n_tok:    int,
	out_dim:  int,
	embd:     []f32, // [n_tok][out_dim]
	last_gen: u64,
}

Vision_Model :: struct {
	d, n_head, head_dim, ffn, n_layers, out_dim, merge_dim: int,
	eps:        f32,
	pos_side:   int,   // learned pos-embed grid side (48)
	patch_w:    []f32, // [d][3*16*16]: the two temporal conv kernels summed (an image is two identical frames)
	patch_b:    []f32,
	pos_embd:   []f32, // [pos_side^2][d]
	layers:     []Vision_Layer,
	mrg_norm_w, mrg_norm_b, mrg_fc1_b, mrg_fc2_b: []f32,
	mrg_fc1_w, mrg_fc2_w: rawptr,

	image_max_tokens: int,
	image_min_tokens: int,
	image_pad_id:     u32,
	pool:             ^cpu.Thread_Pool,

	images:     [dynamic]^Vision_Image,
	next_id:    u32,
	generation: u64,
	last_find:  ^Vision_Image,
}

// ---------------------------------------------------------------------------------------------------------------
// Loading

@(private = "file")
bf16_vec :: proc(sf: ^safetensors.Safetensors_Model, name: string, n: int, ok: ^bool) -> []f32 {
	t, found := safetensors.get_tensor(sf, name)
	if !found || t.dtype != .BF16 || int(t.byte_size) != n * 2 {
		fmt.eprintf("[vision] tensor %s missing or not BF16[%d]\n", name, n)
		ok^ = false
		return nil
	}
	src := ([^]u16)(t.data_ptr)
	out := make([]f32, n)
	for i in 0 ..< n do out[i] = bf16_to_f32(src[i])
	return out
}

@(private = "file")
bf16_mat :: proc(sf: ^safetensors.Safetensors_Model, name: string, rows, cols: int, ok: ^bool) -> rawptr {
	t, found := safetensors.get_tensor(sf, name)
	if !found || t.dtype != .BF16 || int(t.byte_size) != rows * cols * 2 {
		fmt.eprintf("[vision] tensor %s missing or not BF16[%d, %d]\n", name, rows, cols)
		ok^ = false
		return nil
	}
	return t.data_ptr
}

// Load the vision tower from the EXL3 safetensors directory. Shapes are those of Qwen4-35B-A3B (config.json
// vision_config); a checkpoint without `model.visual.*` returns nil.
vision_load :: proc(sf: ^safetensors.Safetensors_Model, pool: ^cpu.Thread_Pool, image_pad_id: u32, max_tokens: int) -> ^Vision_Model {
	if _, found := safetensors.get_tensor(sf, "model.visual.patch_embed.proj.weight"); !found {
		fmt.eprintln("[vision] checkpoint has no model.visual.* tensors")
		return nil
	}
	t0 := time.now()
	v := new(Vision_Model)
	v.d, v.n_head, v.ffn, v.out_dim = 1152, 16, 4304, 2048
	v.head_dim = v.d / v.n_head
	v.merge_dim = v.d * VIS_MERGE * VIS_MERGE
	v.eps = 1e-6
	v.pos_side = 48
	v.pool = pool
	v.image_pad_id = image_pad_id
	v.image_max_tokens = clamp(max_tokens, 16, MM_MAX_IMAGE_TOKENS)
	v.image_min_tokens = min(DEFAULT_IMAGE_MIN_TOKENS, v.image_max_tokens)
	v.next_id = 1

	// Count layers
	for {
		if _, found := safetensors.get_tensor(sf, fmt.tprintf("model.visual.blocks.%d.attn.qkv.weight", v.n_layers)); !found do break
		v.n_layers += 1
	}
	ok := v.n_layers > 0
	d, ffn := v.d, v.ffn
	kp := 3 * VIS_PATCH * VIS_PATCH

	if t, found := safetensors.get_tensor(sf, "model.visual.patch_embed.proj.weight"); found && t.dtype == .BF16 && int(t.byte_size) == d * 3 * 2 * VIS_PATCH * VIS_PATCH * 2 {
		// [d][3][2][16][16] -> [d][3*16*16] summing the temporal pair
		src := ([^]u16)(t.data_ptr)
		v.patch_w = make([]f32, d * kp)
		pp := VIS_PATCH * VIS_PATCH
		for o in 0 ..< d {
			for c in 0 ..< 3 {
				for i in 0 ..< pp {
					w0 := bf16_to_f32(src[((o * 3 + c) * 2 + 0) * pp + i])
					w1 := bf16_to_f32(src[((o * 3 + c) * 2 + 1) * pp + i])
					v.patch_w[o * kp + c * pp + i] = w0 + w1
				}
			}
		}
	} else {
		fmt.eprintln("[vision] patch_embed.proj.weight has an unexpected shape")
		ok = false
	}
	v.patch_b  = bf16_vec(sf, "model.visual.patch_embed.proj.bias", d, &ok)
	v.pos_embd = bf16_vec(sf, "model.visual.pos_embed.weight", v.pos_side * v.pos_side * d, &ok)

	v.layers = make([]Vision_Layer, v.n_layers)
	for l in 0 ..< v.n_layers {
		ly := &v.layers[l]
		pre := fmt.tprintf("model.visual.blocks.%d.", l)
		ly.norm1_w = bf16_vec(sf, strings.concatenate({pre, "norm1.weight"}, context.temp_allocator), d, &ok)
		ly.norm1_b = bf16_vec(sf, strings.concatenate({pre, "norm1.bias"}, context.temp_allocator), d, &ok)
		ly.norm2_w = bf16_vec(sf, strings.concatenate({pre, "norm2.weight"}, context.temp_allocator), d, &ok)
		ly.norm2_b = bf16_vec(sf, strings.concatenate({pre, "norm2.bias"}, context.temp_allocator), d, &ok)
		ly.qkv_w   = bf16_mat(sf, strings.concatenate({pre, "attn.qkv.weight"}, context.temp_allocator), 3 * d, d, &ok)
		ly.qkv_b   = bf16_vec(sf, strings.concatenate({pre, "attn.qkv.bias"}, context.temp_allocator), 3 * d, &ok)
		ly.proj_w  = bf16_mat(sf, strings.concatenate({pre, "attn.proj.weight"}, context.temp_allocator), d, d, &ok)
		ly.proj_b  = bf16_vec(sf, strings.concatenate({pre, "attn.proj.bias"}, context.temp_allocator), d, &ok)
		ly.fc1_w   = bf16_mat(sf, strings.concatenate({pre, "mlp.linear_fc1.weight"}, context.temp_allocator), ffn, d, &ok)
		ly.fc1_b   = bf16_vec(sf, strings.concatenate({pre, "mlp.linear_fc1.bias"}, context.temp_allocator), ffn, &ok)
		ly.fc2_w   = bf16_mat(sf, strings.concatenate({pre, "mlp.linear_fc2.weight"}, context.temp_allocator), d, ffn, &ok)
		ly.fc2_b   = bf16_vec(sf, strings.concatenate({pre, "mlp.linear_fc2.bias"}, context.temp_allocator), d, &ok)
	}
	v.mrg_norm_w = bf16_vec(sf, "model.visual.merger.norm.weight", d, &ok)
	v.mrg_norm_b = bf16_vec(sf, "model.visual.merger.norm.bias", d, &ok)
	v.mrg_fc1_w  = bf16_mat(sf, "model.visual.merger.linear_fc1.weight", v.merge_dim, v.merge_dim, &ok)
	v.mrg_fc1_b  = bf16_vec(sf, "model.visual.merger.linear_fc1.bias", v.merge_dim, &ok)
	v.mrg_fc2_w  = bf16_mat(sf, "model.visual.merger.linear_fc2.weight", v.out_dim, v.merge_dim, &ok)
	v.mrg_fc2_b  = bf16_vec(sf, "model.visual.merger.linear_fc2.bias", v.out_dim, &ok)

	if !ok {
		vision_destroy(v)
		return nil
	}
	fmt.printf("[vision] CPU encoder: %d layers, d=%d, %d heads, image cap %d tokens (%dx%d px max area) | %.0f ms\n",
		v.n_layers, v.d, v.n_head, v.image_max_tokens, int(math.sqrt(f64(v.image_max_tokens))) * VIS_FACTOR,
		int(math.sqrt(f64(v.image_max_tokens))) * VIS_FACTOR, time.duration_milliseconds(time.since(t0)))
	return v
}

vision_destroy :: proc(v: ^Vision_Model) {
	if v == nil do return
	delete(v.patch_w); delete(v.patch_b); delete(v.pos_embd)
	for &ly in v.layers {
		delete(ly.norm1_w); delete(ly.norm1_b); delete(ly.norm2_w); delete(ly.norm2_b)
		delete(ly.qkv_b); delete(ly.proj_b); delete(ly.fc1_b); delete(ly.fc2_b)
	}
	delete(v.layers)
	delete(v.mrg_norm_w); delete(v.mrg_norm_b); delete(v.mrg_fc1_b); delete(v.mrg_fc2_b)
	for img in v.images {
		delete(img.embd)
		free(img)
	}
	delete(v.images)
	free(v)
}

// ---------------------------------------------------------------------------------------------------------------
// Image cache / tokens

// Start of a request: images it references are pinned (not evicted) until the next request.
vision_begin_request :: proc(v: ^Vision_Model) {
	if v != nil do v.generation += 1
}

vision_find :: proc(v: ^Vision_Model, id: u32) -> ^Vision_Image {
	if v.last_find != nil && v.last_find.id == id do return v.last_find
	for img in v.images {
		if img.id == id {
			v.last_find = img
			return img
		}
	}
	return nil
}

@(private = "file")
fnv1a64 :: proc(data: []u8, seed: u64) -> u64 {
	h := u64(0xcbf29ce484222325) ~ seed
	for b in data {
		h = (h ~ u64(b)) * 0x100000001b3
	}
	return h
}

// Decode a data: URI / bare base64 string to image bytes.
vision_decode_data_url :: proc(url: string, allocator := context.allocator) -> (data: []u8, err: string) {
	s := strings.trim_space(url)
	if strings.has_prefix(s, "data:") {
		comma := strings.index_byte(s, ',')
		if comma < 0 do return nil, "malformed data: URL"
		if !strings.contains(s[:comma], ";base64") do return nil, "data: URL must be base64-encoded"
		s = s[comma + 1:]
	} else if strings.has_prefix(s, "http://") || strings.has_prefix(s, "https://") {
		return nil, "remote image URLs are not supported; send the image inline as a base64 data: URL"
	}
	// Tolerate whitespace / line breaks inside the base64 payload
	clean := s
	if strings.contains_any(s, " \r\n\t") {
		b := strings.builder_make(0, len(s), context.temp_allocator)
		for c in transmute([]u8)s {
			if c != ' ' && c != '\r' && c != '\n' && c != '\t' do strings.write_byte(&b, c)
		}
		clean = strings.to_string(b)
	}
	// URL-safe alphabet -> standard; restore missing padding
	if strings.contains_any(clean, "-_") || len(clean) % 4 != 0 {
		b := strings.builder_make(0, len(clean) + 3, context.temp_allocator)
		for c in transmute([]u8)clean {
			switch c {
			case '-': strings.write_byte(&b, '+')
			case '_': strings.write_byte(&b, '/')
			case:     strings.write_byte(&b, c)
			}
		}
		for strings.builder_len(b) % 4 != 0 do strings.write_byte(&b, '=')
		clean = strings.to_string(b)
	}
	out, derr := base64.decode(clean, allocator = allocator)
	if derr != nil || len(out) == 0 do return nil, "invalid base64 image data"
	return out, ""
}

// Encode `data` (PNG/JPEG/... bytes) if not cached and append its pseudo-tokens to `out`.
// The caller wraps them in <|vision_start|> ... <|vision_end|>.
vision_image_tokens :: proc(v: ^Vision_Model, data: []u8, out: ^[dynamic]u32) -> (err: string, ok: bool) {
	h := fnv1a64(data, u64(v.image_max_tokens))
	img: ^Vision_Image
	for e in v.images {
		if e.hash == h {
			img = e
			break
		}
	}
	if img == nil {
		img, err = vision_encode_bytes(v, data)
		if img == nil do return err, false
		img.hash = h
		img.id = v.next_id
		v.next_id = (v.next_id + 1) & MM_ID_MASK
		if v.next_id == 0 do v.next_id = 1
		vision_cache_insert(v, img)
	}
	img.last_gen = v.generation
	for r in 0 ..< img.n_tok do append(out, mm_make_token(img.id, u32(r)))
	return "", true
}

@(private = "file")
vision_cache_insert :: proc(v: ^Vision_Model, img: ^Vision_Image) {
	img.last_gen = v.generation
	append(&v.images, img)
	for len(v.images) > VISION_CACHE_IMAGES {
		// evict the least recently used image not referenced by the current request
		victim := -1
		for e, i in v.images {
			if e.last_gen >= v.generation do continue
			if victim < 0 || e.last_gen < v.images[victim].last_gen do victim = i
		}
		if victim < 0 do break
		e := v.images[victim]
		if v.last_find == e do v.last_find = nil
		delete(e.embd)
		free(e)
		ordered_remove(&v.images, victim)
	}
}

// ---------------------------------------------------------------------------------------------------------------
// Preprocessing

Vision_RGB :: struct {
	w, h: int,
	px:   []u8, // [h][w][3]
}

// Decode to RGB8; alpha is composited onto white (transformers convert_to_rgb).
vision_decode_rgb :: proc(data: []u8, allocator := context.allocator) -> (rgb: Vision_RGB, err: string) {
	img, ierr := image.load_from_bytes(data, {})
	defer image.destroy(img)
	if ierr != nil || img == nil {
		return {}, fmt.tprintf("could not decode image (%v); supported formats: PNG, JPEG, BMP, QOI, TGA", ierr)
	}
	if img.width <= 0 || img.height <= 0 || img.channels < 1 || img.channels > 4 || (img.depth != 8 && img.depth != 16) {
		return {}, fmt.tprintf("unsupported image layout (%dx%d, %d channels, %d-bit)", img.width, img.height, img.channels, img.depth)
	}
	rgb.w, rgb.h = img.width, img.height
	rgb.px = make([]u8, rgb.w * rgb.h * 3, allocator)
	nc := img.channels
	n := rgb.w * rgb.h
	src8 := img.pixels[:]
	src16 := ([^]u16)(raw_data(img.pixels))
	for i in 0 ..< n {
		ch: [4]f32
		for c in 0 ..< nc {
			ch[c] = f32(src8[i * nc + c]) if img.depth == 8 else f32(src16[i * nc + c]) / 257.0
		}
		r, g, b, a: f32
		switch nc {
		case 1: r, g, b, a = ch[0], ch[0], ch[0], 255
		case 2: r, g, b, a = ch[0], ch[0], ch[0], ch[1]
		case 3: r, g, b, a = ch[0], ch[1], ch[2], 255
		case 4: r, g, b, a = ch[0], ch[1], ch[2], ch[3]
		}
		if a < 255 {
			t := a / 255
			r = r * t + 255 * (1 - t)
			g = g * t + 255 * (1 - t)
			b = b * t + 255 * (1 - t)
		}
		rgb.px[i * 3 + 0] = u8(clamp(r + 0.5, 0, 255))
		rgb.px[i * 3 + 1] = u8(clamp(g + 0.5, 0, 255))
		rgb.px[i * 3 + 2] = u8(clamp(b + 0.5, 0, 255))
	}
	return rgb, ""
}

// Qwen2-VL / Qwen3-VL smart_resize: sides rounded to multiples of `factor`, area clamped to [min_px, max_px]
// keeping the aspect ratio.
vision_smart_resize :: proc(w, h: int, factor: int, min_px, max_px: int) -> (out_w, out_h: int) {
	fh, fw, ff := f64(h), f64(w), f64(factor)
	hb := int(math.round(fh / ff)) * factor
	wb := int(math.round(fw / ff)) * factor
	if hb * wb > max_px {
		beta := math.sqrt(fh * fw / f64(max_px))
		hb = int(math.floor(fh / beta / ff)) * factor
		wb = int(math.floor(fw / beta / ff)) * factor
	} else if hb * wb < min_px {
		beta := math.sqrt(f64(min_px) / (fh * fw))
		hb = int(math.ceil(fh * beta / ff)) * factor
		wb = int(math.ceil(fw * beta / ff)) * factor
	}
	return max(factor, wb), max(factor, hb)
}

// One axis of a PIL-style antialiased bicubic resample (a = -0.5; the filter widens by the downscale factor).
@(private = "file")
Resample_Axis :: struct {
	bounds:  []int, // [out][2] first source index, tap count
	weights: []f32, // [out][ksize]
	ksize:   int,
}

@(private = "file")
cubic :: proc(x: f64) -> f64 {
	a :: -0.5
	x := abs(x)
	if x < 1 do return ((a + 2) * x - (a + 3)) * x * x + 1
	if x < 2 do return (((x - 5) * x + 8) * x - 4) * a
	return 0
}

@(private = "file")
resample_axis :: proc(in_size, out_size: int) -> Resample_Axis {
	scale := f64(in_size) / f64(out_size)
	fscale := max(scale, 1.0)
	support := 2.0 * fscale
	ax: Resample_Axis
	ax.ksize = int(math.ceil(support)) * 2 + 1
	ax.bounds = make([]int, out_size * 2, context.temp_allocator)
	ax.weights = make([]f32, out_size * ax.ksize, context.temp_allocator)
	tmp := make([]f64, ax.ksize, context.temp_allocator)
	for o in 0 ..< out_size {
		center := (f64(o) + 0.5) * scale
		x0 := max(int(center - support + 0.5), 0)
		x1 := min(int(center + support + 0.5), in_size)
		n := x1 - x0
		total := 0.0
		for i in 0 ..< n {
			w := cubic((f64(x0 + i) - center + 0.5) / fscale)
			tmp[i] = w
			total += w
		}
		for i in 0 ..< n do ax.weights[o * ax.ksize + i] = f32(tmp[i] / total if total != 0 else 0)
		ax.bounds[o * 2 + 0] = x0
		ax.bounds[o * 2 + 1] = n
	}
	return ax
}

// Resize RGB8 to (ow, oh), horizontal pass then vertical, each rounded to u8 like PIL.
vision_resize_bicubic :: proc(src: Vision_RGB, ow, oh: int, allocator := context.allocator) -> Vision_RGB {
	hx := resample_axis(src.w, ow)
	hy := resample_axis(src.h, oh)
	mid := make([]u8, ow * src.h * 3, context.temp_allocator)
	for y in 0 ..< src.h {
		row := src.px[y * src.w * 3:]
		for o in 0 ..< ow {
			x0, n := hx.bounds[o * 2], hx.bounds[o * 2 + 1]
			wts := hx.weights[o * hx.ksize:]
			acc: [3]f32
			for i in 0 ..< n {
				p := row[(x0 + i) * 3:]
				acc[0] += wts[i] * f32(p[0]); acc[1] += wts[i] * f32(p[1]); acc[2] += wts[i] * f32(p[2])
			}
			for c in 0 ..< 3 do mid[(y * ow + o) * 3 + c] = u8(clamp(acc[c] + 0.5, 0, 255))
		}
	}
	dst := Vision_RGB{w = ow, h = oh, px = make([]u8, ow * oh * 3, allocator)}
	for o in 0 ..< oh {
		y0, n := hy.bounds[o * 2], hy.bounds[o * 2 + 1]
		wts := hy.weights[o * hy.ksize:]
		for x in 0 ..< ow {
			acc: [3]f32
			for i in 0 ..< n {
				p := mid[((y0 + i) * ow + x) * 3:]
				acc[0] += wts[i] * f32(p[0]); acc[1] += wts[i] * f32(p[1]); acc[2] += wts[i] * f32(p[2])
			}
			for c in 0 ..< 3 do dst.px[(o * ow + x) * 3 + c] = u8(clamp(acc[c] + 0.5, 0, 255))
		}
	}
	return dst
}

// ---------------------------------------------------------------------------------------------------------------
// Encoder

@(private = "file")
Gemm_Job :: struct {
	A:       [^]f32,
	lda:     int,
	B:       rawptr,
	b_bf16:  bool,
	ldb:     int,
	N, K, M: int,
	bias:    [^]f32,
	act:     int,
	C:       [^]f32,
	ldc:     int,
	accum_c: bool,
	n_mt:    int,
}

@(private = "file")
gemm_worker :: proc(ctx_raw: rawptr, start, end: int) {
	j := cast(^Gemm_Job)ctx_raw
	for t in start ..< end {
		mt := t % j.n_mt
		nt := t / j.n_mt
		m0 := mt * VIS_TM
		n0 := nt * VIS_TN
		chud_vis_gemm_task(j.A, i32(j.lda), j.B, 1 if j.b_bf16 else 0, i32(j.ldb), i32(j.N), j.bias, i32(j.act), j.C, i32(j.ldc), i32(j.K),
			i32(m0), i32(min(m0 + VIS_TM, j.M)), i32(n0), i32(min(n0 + VIS_TN, j.N)), 1 if j.accum_c else 0)
	}
}

// C[M][N] (+)= A[M][K] * B[N][K]^T + bias, then act.
@(private = "file")
vis_linear :: proc(v: ^Vision_Model, A: []f32, M, K: int, B: rawptr, b_bf16: bool, N: int, bias: []f32, act: int, C: []f32, accum_c := false) {
	j := Gemm_Job{
		A = raw_data(A), lda = K, B = B, b_bf16 = b_bf16, ldb = K, N = N, K = K, M = M,
		bias = raw_data(bias) if bias != nil else nil, act = act, C = raw_data(C), ldc = N, accum_c = accum_c,
		n_mt = (M + VIS_TM - 1) / VIS_TM,
	}
	n_tasks := j.n_mt * ((N + VIS_TN - 1) / VIS_TN)
	cpu.parallel_for(v.pool, n_tasks, rawptr(&j), gemm_worker, min_chunk = 1)
}

@(private = "file")
Rows_Job :: struct {
	v:      ^Vision_Model,
	kind:   int, // 0 layernorm, 1 rope, 2 transpose v (items = heads)
	x, y:   [^]f32,
	w, b:   [^]f32,
	dim:    int,
	cs, sn: [^]f32,
	n_tok:  int,
}

@(private = "file")
rows_worker :: proc(ctx_raw: rawptr, start, end: int) {
	j := cast(^Rows_Job)ctx_raw
	switch j.kind {
	case 0: chud_vis_layernorm_rows(j.x, j.y, j.w, j.b, i32(j.dim), j.v.eps, i32(start), i32(end))
	case 1: chud_vis_rope_rows(j.x, i32(j.v.n_head), i32(j.v.head_dim), j.cs, j.sn, i32(start), i32(end))
	case 2: chud_vis_transpose_v(j.x, j.y, i32(j.n_tok), i32(j.v.n_head), i32(j.v.head_dim), i32(start), i32(end))
	}
}

@(private = "file")
Attn_Job :: struct {
	v:     ^Vision_Model,
	qkv:   [^]f32,
	vt:    [^]f32,
	out:   [^]f32,
	n_tok: int,
	n_qt:  int,
}

@(private = "file")
attn_worker :: proc(ctx_raw: rawptr, start, end: int) {
	j := cast(^Attn_Job)ctx_raw
	v := j.v
	scale := 1.0 / math.sqrt(f32(v.head_dim))
	for t in start ..< end {
		h := t / j.n_qt
		q0 := (t % j.n_qt) * VIS_TM
		chud_vis_attn_task(j.qkv, j.vt, j.out, i32(j.n_tok), i32(v.n_head), i32(v.head_dim), scale, i32(h), i32(q0), i32(min(q0 + VIS_TM, j.n_tok)))
	}
}

// Run the encoder on a resized RGB image (sides multiples of 32). Returns [n_tok][out_dim] embeddings in raster
// order of the merged grid.
vision_encode_rgb :: proc(v: ^Vision_Model, rgb: Vision_RGB, allocator := context.allocator) -> (embd: []f32, nx, ny: int) {
	gw := rgb.w / VIS_PATCH
	gh := rgb.h / VIS_PATCH
	nx, ny = gw / VIS_MERGE, gh / VIS_MERGE
	M := gw * gh
	T := nx * ny
	d := v.d
	kp := 3 * VIS_PATCH * VIS_PATCH
	hd := v.head_dim
	half := hd / 2

	// Patches in merge-block order: index ((by * nx + bx) * 2 + dy) * 2 + dx; vector [c][ky][kx], pixel/127.5 - 1
	patches := make([]f32, M * kp)
	defer delete(patches)
	py_of := make([]int, M, context.temp_allocator)
	px_of := make([]int, M, context.temp_allocator)
	for by in 0 ..< ny do for bx in 0 ..< nx do for dy in 0 ..< 2 do for dx in 0 ..< 2 {
		pi := ((by * nx + bx) * 2 + dy) * 2 + dx
		py, px := by * 2 + dy, bx * 2 + dx
		py_of[pi], px_of[pi] = py, px
		dst := patches[pi * kp:]
		for c in 0 ..< 3 do for ky in 0 ..< VIS_PATCH do for kx in 0 ..< VIS_PATCH {
			pix := rgb.px[((py * VIS_PATCH + ky) * rgb.w + px * VIS_PATCH + kx) * 3 + c]
			dst[(c * VIS_PATCH + ky) * VIS_PATCH + kx] = f32(pix) / 127.5 - 1.0
		}
	}

	x   := make([]f32, M * d)
	xn  := make([]f32, M * d)
	qkv := make([]f32, M * 3 * d)
	vt  := make([]f32, M * d)
	hid := make([]f32, max(M * v.ffn, T * v.merge_dim))
	cs  := make([]f32, M * half)
	sn  := make([]f32, M * half)
	defer { delete(x); delete(xn); delete(qkv); delete(vt); delete(hid); delete(cs); delete(sn) }

	// Patch embedding
	vis_linear(v, patches, M, kp, raw_data(v.patch_w), false, d, v.patch_b, VIS_ACT_NONE, x)

	// + learned position embedding, bilinear (align_corners) from the 48x48 grid
	side := v.pos_side
	for pi in 0 ..< M {
		fy := f32(py_of[pi]) * f32(side - 1) / f32(max(gh - 1, 1)) if gh > 1 else 0
		fx := f32(px_of[pi]) * f32(side - 1) / f32(max(gw - 1, 1)) if gw > 1 else 0
		y0, x0 := int(fy), int(fx)
		y1, x1 := min(y0 + 1, side - 1), min(x0 + 1, side - 1)
		dy, dx := fy - f32(y0), fx - f32(x0)
		w00, w01, w10, w11 := (1 - dy) * (1 - dx), (1 - dy) * dx, dy * (1 - dx), dy * dx
		e00 := v.pos_embd[(y0 * side + x0) * d:]
		e01 := v.pos_embd[(y0 * side + x1) * d:]
		e10 := v.pos_embd[(y1 * side + x0) * d:]
		e11 := v.pos_embd[(y1 * side + x1) * d:]
		row := x[pi * d:]
		for i in 0 ..< d do row[i] += w00 * e00[i] + w01 * e01[i] + w10 * e10[i] + w11 * e11[i]
	}

	// 2-D rotary table: dims [0, half/2) rotate with the patch row, [half/2, half) with the column
	quarter := half / 2
	for pi in 0 ..< M {
		for i in 0 ..< half {
			j := i if i < quarter else i - quarter
			inv := math.pow(f32(10000.0), -f32(2 * j) / f32(half))
			p := f32(py_of[pi]) if i < quarter else f32(px_of[pi])
			cs[pi * half + i] = math.cos(p * inv)
			sn[pi * half + i] = math.sin(p * inv)
		}
	}

	rows_chunk := 16
	for l in 0 ..< v.n_layers {
		ly := &v.layers[l]
		ln := Rows_Job{v = v, kind = 0, x = raw_data(x), y = raw_data(xn), w = raw_data(ly.norm1_w), b = raw_data(ly.norm1_b), dim = d}
		cpu.parallel_for(v.pool, M, rawptr(&ln), rows_worker, rows_chunk)
		vis_linear(v, xn, M, d, ly.qkv_w, true, 3 * d, ly.qkv_b, VIS_ACT_NONE, qkv)
		rj := Rows_Job{v = v, kind = 1, x = raw_data(qkv), cs = raw_data(cs), sn = raw_data(sn)}
		cpu.parallel_for(v.pool, M, rawptr(&rj), rows_worker, rows_chunk)
		tj := Rows_Job{v = v, kind = 2, x = raw_data(qkv), y = raw_data(vt), n_tok = M}
		cpu.parallel_for(v.pool, v.n_head, rawptr(&tj), rows_worker, 1)
		aj := Attn_Job{v = v, qkv = raw_data(qkv), vt = raw_data(vt), out = raw_data(xn), n_tok = M, n_qt = (M + VIS_TM - 1) / VIS_TM}
		cpu.parallel_for(v.pool, v.n_head * aj.n_qt, rawptr(&aj), attn_worker, 1)
		vis_linear(v, xn, M, d, ly.proj_w, true, d, ly.proj_b, VIS_ACT_NONE, x, accum_c = true)

		ln2 := Rows_Job{v = v, kind = 0, x = raw_data(x), y = raw_data(xn), w = raw_data(ly.norm2_w), b = raw_data(ly.norm2_b), dim = d}
		cpu.parallel_for(v.pool, M, rawptr(&ln2), rows_worker, rows_chunk)
		vis_linear(v, xn, M, d, ly.fc1_w, true, v.ffn, ly.fc1_b, VIS_ACT_GELU_TANH, hid)
		vis_linear(v, hid, M, v.ffn, ly.fc2_w, true, d, ly.fc2_b, VIS_ACT_NONE, x, accum_c = true)
	}

	// Merger: LN per patch, 4 consecutive (block-ordered) patches -> one 4608-d row
	lnm := Rows_Job{v = v, kind = 0, x = raw_data(x), y = raw_data(xn), w = raw_data(v.mrg_norm_w), b = raw_data(v.mrg_norm_b), dim = d}
	cpu.parallel_for(v.pool, M, rawptr(&lnm), rows_worker, rows_chunk)
	vis_linear(v, xn, T, v.merge_dim, v.mrg_fc1_w, true, v.merge_dim, v.mrg_fc1_b, VIS_ACT_GELU_ERF, hid)
	embd = make([]f32, T * v.out_dim, allocator)
	vis_linear(v, hid, T, v.merge_dim, v.mrg_fc2_w, true, v.out_dim, v.mrg_fc2_b, VIS_ACT_NONE, embd)
	return embd, nx, ny
}

// Decode, resize under the token cap and encode one image.
vision_encode_bytes :: proc(v: ^Vision_Model, data: []u8) -> (img: ^Vision_Image, err: string) {
	t0 := time.now()
	rgb, derr := vision_decode_rgb(data)
	if derr != "" do return nil, derr
	defer delete(rgb.px)
	if max(rgb.w, rgb.h) > 200 * min(rgb.w, rgb.h) {
		return nil, fmt.tprintf("image aspect ratio %dx%d is too extreme (max 200:1)", rgb.w, rgb.h)
	}
	ow, oh := vision_smart_resize(rgb.w, rgb.h, VIS_FACTOR, v.image_min_tokens * VIS_FACTOR * VIS_FACTOR, v.image_max_tokens * VIS_FACTOR * VIS_FACTOR)
	resized := vision_resize_bicubic(rgb, ow, oh)
	defer delete(resized.px)
	t1 := time.now()
	embd, nx, ny := vision_encode_rgb(v, resized)
	img = new(Vision_Image)
	img.nx, img.ny = nx, ny
	img.n_tok = nx * ny
	img.out_dim = v.out_dim
	img.embd = embd
	fmt.printf("[vision] %dx%d -> %dx%d px, %d tokens (%dx%d) | decode+resize %.0f ms, encode %.0f ms\n",
		rgb.w, rgb.h, ow, oh, img.n_tok, nx, ny,
		time.duration_milliseconds(time.diff(t0, t1)), time.duration_milliseconds(time.since(t1)))
	return img, ""
}

// ---------------------------------------------------------------------------------------------------------------
// Self-test (CPU only): GEMM kernel vs reference, then a timed encode of a synthetic or given image.

vision_self_test :: proc(v: ^Vision_Model, image_path: string) -> bool {
	{
		// Odd shapes exercise the 6-row / 16-column edges and the k-blocking
		M, N, K := 37, 45, 300
		A := make([]f32, M * K, context.temp_allocator)
		Bf := make([]f32, N * K, context.temp_allocator)
		Bh := make([]u16, N * K, context.temp_allocator)
		bias := make([]f32, N, context.temp_allocator)
		seed := u32(12345)
		rnd :: proc(s: ^u32) -> f32 { s^ = s^ * 1664525 + 1013904223; return f32(s^ >> 8) / f32(1 << 24) - 0.5 }
		for &a in A do a = rnd(&seed)
		for i in 0 ..< N * K {
			Bf[i] = rnd(&seed)
			Bh[i] = u16(transmute(u32)Bf[i] >> 16)
			Bf[i] = transmute(f32)(u32(Bh[i]) << 16)
		}
		for &b in bias do b = rnd(&seed)
		C := make([]f32, M * N, context.temp_allocator)
		R := make([]f32, M * N, context.temp_allocator)
		for bf16 in ([]bool{true, false}) {
			Bp := rawptr(raw_data(Bh)) if bf16 else rawptr(raw_data(Bf))
			vis_linear(v, A, M, K, Bp, bf16, N, bias, VIS_ACT_NONE, C)
			chud_vis_gemm_ref(raw_data(A), i32(K), Bp, 1 if bf16 else 0, i32(K), raw_data(bias), raw_data(R), i32(N), i32(M), i32(N), i32(K))
			worst: f32 = 0
			for i in 0 ..< M * N do worst = max(worst, abs(C[i] - R[i]))
			fmt.printf("[vision-test] gemm %s %dx%dx%d max|err| = %.2e\n", "bf16" if bf16 else "f32", M, N, K, worst)
			if worst > 1e-3 do return false
		}
	}

	rgb: Vision_RGB
	if len(image_path) > 0 {
		data, rerr := read_file_bytes(image_path)
		if !rerr {
			fmt.eprintf("[vision-test] cannot read %s\n", image_path)
			return false
		}
		defer delete(data)
		dec, derr := vision_decode_rgb(data)
		if derr != "" {
			fmt.eprintf("[vision-test] %s\n", derr)
			return false
		}
		rgb = dec
	} else {
		// synthetic 1024x768 gradient
		rgb = Vision_RGB{w = 1024, h = 768, px = make([]u8, 1024 * 768 * 3)}
		for y in 0 ..< rgb.h do for x in 0 ..< rgb.w {
			rgb.px[(y * rgb.w + x) * 3 + 0] = u8(x * 255 / rgb.w)
			rgb.px[(y * rgb.w + x) * 3 + 1] = u8(y * 255 / rgb.h)
			rgb.px[(y * rgb.w + x) * 3 + 2] = u8((x + y) & 255)
		}
	}
	defer delete(rgb.px)
	ow, oh := vision_smart_resize(rgb.w, rgb.h, VIS_FACTOR, v.image_min_tokens * VIS_FACTOR * VIS_FACTOR, v.image_max_tokens * VIS_FACTOR * VIS_FACTOR)
	resized := vision_resize_bicubic(rgb, ow, oh)
	defer delete(resized.px)
	t0 := time.now()
	embd, nx, ny := vision_encode_rgb(v, resized)
	defer delete(embd)
	ms := time.duration_milliseconds(time.since(t0))
	sum, sum2: f64
	nan := 0
	for e in embd {
		if math.is_nan(e) || math.is_inf(e) { nan += 1; continue }
		sum += f64(e); sum2 += f64(e) * f64(e)
	}
	n := f64(len(embd))
	fmt.printf("[vision-test] %dx%d -> %dx%d px -> %d tokens (%dx%d) in %.0f ms | embd mean %.4f rms %.4f non-finite %d\n",
		rgb.w, rgb.h, ow, oh, nx * ny, nx, ny, ms, sum / n, math.sqrt(sum2 / n), nan)
	fmt.printf("[vision-test] token 0 [0:8] =")
	for i in 0 ..< 8 do fmt.printf(" %.4f", embd[i])
	fmt.println()
	return nan == 0
}

@(private = "file")
read_file_bytes :: proc(path: string) -> ([]u8, bool) {
	data, err := os.read_entire_file(path, context.allocator)
	return data, err == nil
}
