package chud_tokenizer

import "core:fmt"
import "core:slice"
import "core:strings"
import "core:unicode"
import "core:unicode/utf8"

import "../gguf"

Special_Token :: struct {
	text: string,
	id:   u32,
}

Tokenizer :: struct {
	tokens:         []string,
	token_types:    []i32,
	token_to_id:    map[string]u32,
	merge_ranks:    map[string]u32,
	special_tokens: [dynamic]Special_Token,
	eos_id:         u32,
	pad_id:         u32,
	im_start_id:    u32,
	im_end_id:      u32,
	has_im_tokens:  bool,

	byte_to_rune:   [256]rune,
	rune_to_byte:   map[rune]u8,
}

@(private)
init_gpt2_byte_tables :: proc(tok: ^Tokenizer) {
	is_direct :: proc(b: int) -> bool {
		return (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF)
	}
	n := 0
	for b in 0 ..< 256 {
		r: rune
		if is_direct(b) {
			r = rune(b)
		} else {
			r = rune(256 + n)
			n += 1
		}
		tok.byte_to_rune[b] = r
		tok.rune_to_byte[r] = u8(b)
	}
}

load_from_gguf :: proc(g: ^gguf.GGUF_File) -> (tok: Tokenizer, ok: bool) {
	tokens, t_ok := gguf.get_string_array(g, "tokenizer.ggml.tokens")
	if !t_ok {
		fmt.eprintln("[tokenizer ERROR] Missing tokenizer.ggml.tokens in GGUF")
		return tok, false
	}
	merges, _ := gguf.get_string_array(g, "tokenizer.ggml.merges")
	ttypes, _ := gguf.get_i32_array(g, "tokenizer.ggml.token_type")

	tok.tokens = tokens
	tok.token_types = ttypes
	tok.token_to_id = make(map[string]u32, len(tokens))
	tok.merge_ranks = make(map[string]u32, len(merges))
	tok.special_tokens = make([dynamic]Special_Token)
	tok.rune_to_byte = make(map[rune]u8, 256)
	init_gpt2_byte_tables(&tok)

	for s, i in tokens {
		id := u32(i)
		tok.token_to_id[s] = id
		if i < len(ttypes) && (ttypes[i] == 3 || ttypes[i] == 4) && len(s) > 0 {
			append(&tok.special_tokens, Special_Token{text = s, id = id})
		}
	}
	// Sort special tokens longest-first so greedy prefix match works cleanly
	slice.sort_by(tok.special_tokens[:], proc(a, b: Special_Token) -> bool {
		return len(a.text) > len(b.text)
	})

	for m, rank in merges {
		tok.merge_ranks[m] = u32(rank)
	}

	tok.eos_id = u32(gguf.get_int(g, "tokenizer.ggml.eos_token_id", 248046))
	tok.pad_id = u32(gguf.get_int(g, "tokenizer.ggml.padding_token_id", 248044))
	if id, found := tok.token_to_id["<|im_start|>"]; found {
		tok.im_start_id = id
		if eid, efound := tok.token_to_id["<|im_end|>"]; efound {
			tok.im_end_id = eid
			tok.has_im_tokens = true
		}
	}
	return tok, true
}

destroy :: proc(tok: ^Tokenizer) {
	delete(tok.token_to_id)
	delete(tok.merge_ranks)
	delete(tok.special_tokens)
	delete(tok.rune_to_byte)
}

@(private)
is_ascii_letter :: proc(r: rune) -> bool {
	return (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z')
}

@(private)
is_letter :: proc(r: rune) -> bool {
	return is_ascii_letter(r) || (r >= 0x80 && unicode.is_letter(r))
}

@(private)
is_number :: proc(r: rune) -> bool {
	return (r >= '0' && r <= '9') || (r >= 0x80 && unicode.is_number(r))
}

@(private)
is_space :: proc(r: rune) -> bool {
	return r == ' ' || r == '\t' || r == '\n' || r == '\r' || r == '\v' || r == '\f' || (r >= 0x80 && unicode.is_white_space(r))
}

@(private)
is_newline :: proc(r: rune) -> bool {
	return r == '\n' || r == '\r'
}

@(private)
match_contraction :: proc(s: string) -> int {
	if len(s) < 2 || s[0] != '\'' do return 0
	c1 := s[1]
	if c1 >= 'A' && c1 <= 'Z' do c1 += 32
	if c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd' {
		return 2
	}
	if len(s) >= 3 {
		c2 := s[2]
		if c2 >= 'A' && c2 <= 'Z' do c2 += 32
		if (c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l') {
			return 3
		}
	}
	return 0
}

// Qwen2 / Qwen3.5 / Qwen4 pre-tokenizer (matches cl100k + single-digit split):
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
@(private)
pretokenize_qwen :: proc(text: string, allocator := context.temp_allocator) -> [dynamic]string {
	out := make([dynamic]string, allocator)
	i := 0
	n := len(text)

	for i < n {
		// 1. Contractions
		if clen := match_contraction(text[i:]); clen > 0 {
			append(&out, text[i:i + clen])
			i += clen
			continue
		}

		r0, sz0 := utf8.decode_rune_in_string(text[i:])

		// 2. [^\r\n\p{L}\p{N}]?\p{L}+
		if is_letter(r0) {
			j := i + sz0
			for j < n {
				rj, szj := utf8.decode_rune_in_string(text[j:])
				if !is_letter(rj) do break
				j += szj
			}
			append(&out, text[i:j])
			i = j
			continue
		}
		if !is_newline(r0) && !is_number(r0) && i + sz0 < n {
			r1, sz1 := utf8.decode_rune_in_string(text[i + sz0:])
			if is_letter(r1) {
				j := i + sz0 + sz1
				for j < n {
					rj, szj := utf8.decode_rune_in_string(text[j:])
					if !is_letter(rj) do break
					j += szj
				}
				append(&out, text[i:j])
				i = j
				continue
			}
		}

		// 3. Single digit \p{N}
		if is_number(r0) {
			append(&out, text[i:i + sz0])
			i += sz0
			continue
		}

		// 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
		if r0 == ' ' && i + sz0 < n {
			r1, sz1 := utf8.decode_rune_in_string(text[i + sz0:])
			if !is_space(r1) && !is_letter(r1) && !is_number(r1) {
				j := i + sz0 + sz1
				for j < n {
					rj, szj := utf8.decode_rune_in_string(text[j:])
					if is_space(rj) || is_letter(rj) || is_number(rj) do break
					j += szj
				}
				for j < n && (text[j] == '\r' || text[j] == '\n') {
					j += 1
				}
				append(&out, text[i:j])
				i = j
				continue
			}
		}
		if !is_space(r0) && !is_letter(r0) && !is_number(r0) {
			j := i + sz0
			for j < n {
				rj, szj := utf8.decode_rune_in_string(text[j:])
				if is_space(rj) || is_letter(rj) || is_number(rj) do break
				j += szj
			}
			for j < n && (text[j] == '\r' || text[j] == '\n') {
				j += 1
			}
			append(&out, text[i:j])
			i = j
			continue
		}

		// 5. Whitespace rules: \s*[\r\n]+ | \s+(?!\S) | \s+
		if is_space(r0) {
			j := i
			last_nl := -1
			for j < n {
				rj, szj := utf8.decode_rune_in_string(text[j:])
				if !is_space(rj) do break
				j += szj
				if is_newline(rj) {
					last_nl = j
				}
			}
			if last_nl != -1 {
				append(&out, text[i:last_nl])
				i = last_nl
			} else if j < n {
				// \s+(?!\S): leave the final whitespace char attached to the following token if length > 1
				// Find start of last rune before j
				k := i
				prev_k := i
				for k < j {
					_, szk := utf8.decode_rune_in_string(text[k:])
					prev_k = k
					k += szk
				}
				if prev_k > i {
					append(&out, text[i:prev_k])
					i = prev_k
				} else {
					append(&out, text[i:j])
					i = j
				}
			} else {
				append(&out, text[i:j])
				i = j
			}
			continue
		}

		// Fallback: single rune
		append(&out, text[i:i + sz0])
		i += sz0
	}
	return out
}

@(private)
encode_piece_bpe :: proc(tok: ^Tokenizer, piece: string, out_ids: ^[dynamic]u32) {
	if len(piece) == 0 do return

	// Convert raw UTF-8 bytes -> GPT-2 byte-unicode symbols
	syms := make([dynamic]string, 0, len(piece), context.temp_allocator)
	for bi in 0 ..< len(piece) {
		r := tok.byte_to_rune[piece[bi]]
		buf, n := utf8.encode_rune(r)
		s := strings.clone(string(buf[:n]), context.temp_allocator)
		append(&syms, s)
	}

	// Fast path: single symbol or entire piece directly in vocab?
	if len(syms) > 1 {
		b := strings.builder_make(context.temp_allocator)
		for s in syms do strings.write_string(&b, s)
		whole := strings.to_string(b)
		if id, ok := tok.token_to_id[whole]; ok {
			append(out_ids, id)
			return
		}
	}

	// Standard greedy lowest-rank BPE merge loop
	for len(syms) > 1 {
		best_rank := max(u32)
		best_idx := -1
		for i in 0 ..< len(syms) - 1 {
			pair := fmt.tprintf("%s %s", syms[i], syms[i + 1])
			if rank, found := tok.merge_ranks[pair]; found {
				if rank < best_rank {
					best_rank = rank
					best_idx = i
				}
			}
		}
		if best_idx == -1 do break

		merged := fmt.tprintf("%s%s", syms[best_idx], syms[best_idx + 1])
		syms[best_idx] = merged
		ordered_remove(&syms, best_idx + 1)
	}

	for s in syms {
		if id, ok := tok.token_to_id[s]; ok {
			append(out_ids, id)
		} else {
			// Fallback byte-by-byte
			for bi in 0 ..< len(s) {
				bstr := fmt.tprintf("<0x%02X>", s[bi])
				if bid, bok := tok.token_to_id[bstr]; bok {
					append(out_ids, bid)
				}
			}
		}
	}
}

encode_into :: proc(tok: ^Tokenizer, text: string, out_ids: ^[dynamic]u32, allow_special := true) {
	if len(text) == 0 do return
	if !allow_special {
		pieces := pretokenize_qwen(text)
		for p in pieces {
			encode_piece_bpe(tok, p, out_ids)
		}
		return
	}

	i := 0
	seg_start := 0
	for i < len(text) {
		matched_sp := false
		if text[i] == '<' {
			for sp in tok.special_tokens {
				if len(sp.text) <= len(text) - i && text[i:i + len(sp.text)] == sp.text {
					if i > seg_start {
						pieces := pretokenize_qwen(text[seg_start:i])
						for p in pieces {
							encode_piece_bpe(tok, p, out_ids)
						}
					}
					append(out_ids, sp.id)
					i += len(sp.text)
					seg_start = i
					matched_sp = true
					break
				}
			}
		}
		if !matched_sp {
			i += 1
		}
	}
	if seg_start < len(text) {
		pieces := pretokenize_qwen(text[seg_start:])
		for p in pieces {
			encode_piece_bpe(tok, p, out_ids)
		}
	}
}

encode_special :: proc(tok: ^Tokenizer, name: string, out_ids: ^[dynamic]u32) {
	if id, ok := tok.token_to_id[name]; ok {
		append(out_ids, id)
	} else {
		encode_into(tok, name, out_ids, allow_special = true)
	}
}

encode :: proc(tok: ^Tokenizer, text: string, allocator := context.allocator, allow_special := true) -> []u32 {
	ids := make([dynamic]u32, allocator)
	encode_into(tok, text, &ids, allow_special)
	return ids[:]
}

decode_token :: proc(tok: ^Tokenizer, id: u32, allocator := context.temp_allocator) -> string {
	if int(id) >= len(tok.tokens) do return ""
	raw := tok.tokens[id]
	// Control / special tokens print literally (or empty if desired)
	if int(id) < len(tok.token_types) && (tok.token_types[id] == 3 || tok.token_types[id] == 4) {
		return strings.clone(raw, allocator)
	}
	bytes := make([dynamic]u8, 0, len(raw), allocator)
	for r in raw {
		if b, ok := tok.rune_to_byte[r]; ok {
			append(&bytes, b)
		} else {
			buf, n := utf8.encode_rune(r)
			for k in 0 ..< n do append(&bytes, buf[k])
		}
	}
	return string(bytes[:])
}

decode :: proc(tok: ^Tokenizer, ids: []u32, allocator := context.allocator) -> string {
	b := strings.builder_make(allocator)
	for id in ids {
		strings.write_string(&b, decode_token(tok, id, context.temp_allocator))
	}
	return strings.to_string(b)
}
