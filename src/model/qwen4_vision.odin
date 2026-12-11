package chud_model

import "core:fmt"
import vk "vendor:vulkan"

import "../quant"
import cvk "../vk"

// --- Image tokens in the token stream ---
//
// An image of nx * ny merged patches enters the prompt as nx * ny pseudo-tokens in raster order (row-major over the
// merged grid), between <|vision_start|> and <|vision_end|>:
//   MM_TOKEN_FLAG | image_id << MM_ROW_BITS | row
// The model reads the row's vision embedding instead of a token embedding, and treats the token as <|image_pad|>
// wherever a real id is needed (PLE n-gram hash). Ids are unique per distinct image (content hash) for the life
// of the process, so token-sequence prefix matching (live tokens, L2 snapshot) never confuses two images.

MM_TOKEN_FLAG :: u32(0x8000_0000)
MM_ROW_BITS   :: 13
MM_ROW_MASK   :: u32(1 << MM_ROW_BITS) - 1
MM_ID_MASK    :: u32(1 << (31 - MM_ROW_BITS)) - 1
MM_MAX_IMAGE_TOKENS :: 1 << MM_ROW_BITS

mm_is_token :: #force_inline proc "contextless" (t: u32) -> bool { return t & MM_TOKEN_FLAG != 0 }
mm_token_id  :: #force_inline proc "contextless" (t: u32) -> u32 { return (t >> MM_ROW_BITS) & MM_ID_MASK }
mm_token_row :: #force_inline proc "contextless" (t: u32) -> u32 { return t & MM_ROW_MASK }
mm_make_token :: #force_inline proc "contextless" (id, row: u32) -> u32 { return MM_TOKEN_FLAG | (id & MM_ID_MASK) << MM_ROW_BITS | row }

// The vocabulary id a token stands for (image pseudo-tokens -> <|image_pad|>).
mm_real_token :: #force_inline proc(m: ^Qwen4_Model, t: u32) -> u32 {
	if !mm_is_token(t) do return t
	return m.vision.image_pad_id if m.vision != nil else 0
}

// Input embedding row of `tok` (d_model floats): token table, or the vision encoder output for an image token.
qwen4_embed_row :: proc(m: ^Qwen4_Model, tok: u32, dst: []f32) {
	if mm_is_token(tok) {
		img := vision_find(m.vision, mm_token_id(tok)) if m.vision != nil else nil
		row := int(mm_token_row(tok))
		d := len(dst)
		if img == nil || row >= img.n_tok || img.out_dim != d {
			fmt.eprintf("[vision] WARNING: image token %08x has no cached embedding; using zeros\n", tok)
			for &v in dst do v = 0
			return
		}
		copy(dst, img.embd[row * d : (row + 1) * d])
		return
	}
	tok_src := rawptr(uintptr(m.tok_embd_ptr) + uintptr(u64(tok) * m.tok_embd_stride))
	if m.tok_embd_fmt == .IQ4_NL {
		quant.cpu_dequant_row_iq4_nl(tok_src, dst)
	} else {
		quant.ref_dequant_row(m.tok_embd_fmt, tok_src, dst)
	}
}

// --- M-RoPE positions ---
//
// Qwen4 ropes full-attention / indexer keys with interleaved M-RoPE (IMRoPE, sections [11, 11, 10]). Text token at
// cache position c: (p, p, p), p = 1 + max(row c-1) (0 at c = 0). Image token r of an image whose first token is at
// cache position a: (t0, t0 + r / nx, t0 + r % nx), t0 = 1 + max(row a-1). Text after an image therefore continues at
// t0 + max(nx, ny), behind the cache position. Without images every row is (c, c, c) and the shaders take the plain
// 1-D path (MPOS_NONE), bit-identical to the text-only engine.

MPOS_NONE :: u32(0xFFFF_FFFF)

qwen4_mpos_alloc :: proc(ctx: ^cvk.Context, m: ^Qwen4_Model) -> bool {
	m.mpos_host = make([]u32, int(m.max_ctx) * 3)
	m.mpos_valid = 0
	ok: bool
	m.mpos_buf, ok = cvk.create_buffer(ctx, vk.DeviceSize((m.prefill_chunk + 3) * 3 * size_of(u32)), .VRAM_LOCAL)
	if !ok do return false
	m.mtp_mpos_buf, ok = cvk.create_buffer(ctx, vk.DeviceSize((MTP_PREFILL_CHUNK + 3) * 3 * size_of(u32)), .VRAM_LOCAL)
	return ok
}

@(private = "file")
mpos_next :: #force_inline proc(m: ^Qwen4_Model, c: int) -> u32 {
	if c <= 0 do return 0
	r := m.mpos_host[(c - 1) * 3:][:3]
	return 1 + max(r[0], r[1], r[2])
}

@(private = "file")
mpos_row :: proc(m: ^Qwen4_Model, c: int, tok: u32) {
	r := m.mpos_host[c * 3:][:3]
	if !mm_is_token(tok) {
		p := mpos_next(m, c)
		r[0], r[1], r[2] = p, p, p
		return
	}
	row := int(mm_token_row(tok))
	t0 := mpos_next(m, c - row)
	nx := 1
	if m.vision != nil {
		if img := vision_find(m.vision, mm_token_id(tok)); img != nil do nx = max(img.nx, 1)
	}
	r[0] = t0
	r[1] = t0 + u32(row / nx)
	r[2] = t0 + u32(row % nx)
}

// Compute rows [start, start + len(tokens)) for the tokens at those cache positions.
mpos_fill :: proc(m: ^Qwen4_Model, tokens: []u32, start: int) {
	if m.mpos_valid < start {
		// Rows nobody computed (a restore without qwen4_mpos_sync): continue as text, which is right unless the
		// skipped range held an image.
		if m.vision != nil {
			fmt.eprintf("[vision] WARNING: M-RoPE rows %d..%d unknown; assuming text\n", m.mpos_valid, start)
		}
		for c in m.mpos_valid ..< start do mpos_row(m, c, 0)
	}
	for t, i in tokens do mpos_row(m, start + i, t)
	m.mpos_valid = start + len(tokens)
}

// Recompute the rows of a restored prefix (snapshot / prefix-cache checkpoint) from its tokens.
qwen4_mpos_sync :: proc(m: ^Qwen4_Model, tokens: []u32) {
	m.mpos_valid = 0
	mpos_fill(m, tokens, 0)
}

// Record the upload of rows [start - 3, start + n) into `dst` (a transfer; the caller's next compute barrier
// orders it). Returns the shaders' mpos_base: MPOS_NONE when every row in range is 1-D.
cmd_mpos_upload :: proc(ctx: ^cvk.Context, cmd: vk.CommandBuffer, m: ^Qwen4_Model, start, n: int, dst: ^cvk.Buffer) -> u32 {
	lo := max(start - 3, 0)
	hi := start + n
	identity := true
	for c in lo ..< hi {
		r := m.mpos_host[c * 3:][:3]
		if r[0] != u32(c) || r[1] != u32(c) || r[2] != u32(c) {
			identity = false
			break
		}
	}
	if identity do return MPOS_NONE
	size := vk.DeviceSize((hi - lo) * 3 * size_of(u32))
	sl := cvk.rebar_write(ctx, &m.mpos_host[lo * 3], size)
	region := vk.BufferCopy{srcOffset = sl.offset, dstOffset = 0, size = size}
	vk.CmdCopyBuffer(cmd, sl.buf, dst.handle, 1, &region)
	return u32(lo)
}
