package chud_model

// Host-side pieces of the Qwen4 decode state, for the server's persistent prefix cache.
//
// A prefix checkpoint at position `p` needs two things:
//   1. The recurrent / ring state at `p` (DeltaNet conv + recurrent state, PLE conv state, the 4-token QSA indexer
//      rings, MTP pending hidden + indexer ring): qwen4_state_* below, a fixed-size blob (~63 MiB for 35B-A3B).
//   2. Every position-indexed attention buffer for [0, p): the K/V cache and the completed pooled indexer keys of
//      the 10 QSA layers and the MTP layer. Those are append-only by position, so a checkpoint only has to store
//      the segment [parent_pos, p) its parent checkpoint does not already cover: qwen4_kv_seg_*.
// Pooled indexer keys are written only once a 4-token group is complete (the partial group lives in the indexer
// ring, which is part of the state blob), so a segment holds pools [p0 / 4, p1 / 4).

import vk "vendor:vulkan"

import cvk "../vk"

@(private = "file")
attn_layers :: proc(m: ^Qwen4_Model, out: ^[dynamic]^Qwen4_Layer) {
	for l in 0 ..< m.n_layers {
		lyr := &m.layers[l]
		if !lyr.is_recurrent do append(out, lyr)
	}
	if m.mtp_enabled do append(out, &m.mtp_layer)
}

@(private = "file")
kv_tok_bytes :: proc(m: ^Qwen4_Model, lyr: ^Qwen4_Layer) -> u64 {
	return u64(lyr.k_cache.range) / u64(m.max_ctx)
}

@(private = "file")
pool_bytes :: proc(m: ^Qwen4_Model) -> u64 {
	return u64(max(m.hp.indexer_key_length, 128)) * 2 // F16
}

@(private = "file")
sub :: proc(s: cvk.Buffer_Slice, off, size: u64) -> cvk.Buffer_Slice {
	return cvk.Buffer_Slice{buf = s.buf, offset = s.offset + vk.DeviceSize(off), range = vk.DeviceSize(size)}
}

// Bytes of the state blob (constant for a loaded model).
qwen4_state_blob_size :: proc(m: ^Qwen4_Model) -> int {
	n := size_of([2]i32)
	for l in 0 ..< m.n_layers {
		lyr := &m.layers[l]
		if lyr.has_ple do n += int(lyr.ple_conv_st.range)
		if lyr.is_recurrent {
			n += int(lyr.dn_conv_st.range) + int(lyr.dn_rec_st.range)
		} else {
			n += int(lyr.idx_raw_ring.range)
		}
	}
	if m.mtp_enabled do n += int(m.mtp_pending_h_buf.size) + int(m.mtp_layer.idx_raw_ring.range)
	return n
}

@(private = "file")
state_pieces :: proc(m: ^Qwen4_Model, out: ^[dynamic]cvk.Buffer_Slice) {
	for l in 0 ..< m.n_layers {
		lyr := &m.layers[l]
		if lyr.has_ple do append(out, lyr.ple_conv_st)
		if lyr.is_recurrent {
			append(out, lyr.dn_conv_st, lyr.dn_rec_st)
		} else {
			append(out, lyr.idx_raw_ring)
		}
	}
	if m.mtp_enabled do append(out, cvk.buffer_full_slice(&m.mtp_pending_h_buf), m.mtp_layer.idx_raw_ring)
}

// Copy the current state (after a prefill ending at some position) into `out` (qwen4_state_blob_size bytes).
qwen4_state_download :: proc(ctx: ^cvk.Context, m: ^Qwen4_Model, out: []u8) -> bool {
	assert(len(out) == qwen4_state_blob_size(m))
	pieces := make([dynamic]cvk.Buffer_Slice, 0, 2 * m.n_layers + 4, context.temp_allocator)
	state_pieces(m, &pieces)
	(cast(^[2]i32)raw_data(out))^ = m.ple_prev_toks
	off := size_of([2]i32)
	for p in pieces {
		if !cvk.download_bytes(ctx, p, raw_data(out[off:]), p.range) do return false
		off += int(p.range)
	}
	return true
}

// Load a state blob produced by qwen4_state_download. Pair with qwen4_kv_seg_upload for [0, pos).
qwen4_state_upload :: proc(ctx: ^cvk.Context, m: ^Qwen4_Model, data: []u8) -> bool {
	if len(data) != qwen4_state_blob_size(m) do return false
	pieces := make([dynamic]cvk.Buffer_Slice, 0, 2 * m.n_layers + 4, context.temp_allocator)
	state_pieces(m, &pieces)
	m.ple_prev_toks = (cast(^[2]i32)raw_data(data))^
	m.mtp_catchup_cnt = 0
	off := size_of([2]i32)
	for p in pieces {
		if !cvk.upload_bytes(ctx, p, raw_data(data[off:]), p.range) do return false
		off += int(p.range)
	}
	return true
}

// Bytes of the attention segment covering positions [p0, p1).
qwen4_kv_seg_size :: proc(m: ^Qwen4_Model, p0, p1: int) -> int {
	layers := make([dynamic]^Qwen4_Layer, 0, 16, context.temp_allocator)
	attn_layers(m, &layers)
	n: u64 = 0
	for lyr in layers {
		n += 2 * u64(p1 - p0) * kv_tok_bytes(m, lyr) + u64(p1 / 4 - p0 / 4) * pool_bytes(m)
	}
	return int(n)
}

@(private = "file")
kv_seg_pieces :: proc(m: ^Qwen4_Model, p0, p1: int, out: ^[dynamic]cvk.Buffer_Slice) {
	layers := make([dynamic]^Qwen4_Layer, 0, 16, context.temp_allocator)
	attn_layers(m, &layers)
	pb := pool_bytes(m)
	for lyr in layers {
		tb := kv_tok_bytes(m, lyr)
		append(out, sub(lyr.k_cache, u64(p0) * tb, u64(p1 - p0) * tb))
		append(out, sub(lyr.v_cache, u64(p0) * tb, u64(p1 - p0) * tb))
		if p1 / 4 > p0 / 4 {
			append(out, sub(lyr.idx_pool_cache, u64(p0 / 4) * pb, u64(p1 / 4 - p0 / 4) * pb))
		}
	}
}

// Copy positions [p0, p1) of every attention buffer into `out` (qwen4_kv_seg_size bytes).
qwen4_kv_seg_download :: proc(ctx: ^cvk.Context, m: ^Qwen4_Model, p0, p1: int, out: []u8) -> bool {
	assert(len(out) == qwen4_kv_seg_size(m, p0, p1))
	pieces := make([dynamic]cvk.Buffer_Slice, 0, 48, context.temp_allocator)
	kv_seg_pieces(m, p0, p1, &pieces)
	off := 0
	for p in pieces {
		if !cvk.download_bytes(ctx, p, raw_data(out[off:]), p.range) do return false
		off += int(p.range)
	}
	return true
}

// Write positions [p0, p1) of every attention buffer from a qwen4_kv_seg_download blob.
qwen4_kv_seg_upload :: proc(ctx: ^cvk.Context, m: ^Qwen4_Model, p0, p1: int, data: []u8) -> bool {
	if len(data) != qwen4_kv_seg_size(m, p0, p1) do return false
	pieces := make([dynamic]cvk.Buffer_Slice, 0, 48, context.temp_allocator)
	kv_seg_pieces(m, p0, p1, &pieces)
	off := 0
	for p in pieces {
		if !cvk.upload_bytes(ctx, p, raw_data(data[off:]), p.range) do return false
		off += int(p.range)
	}
	return true
}
