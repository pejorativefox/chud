package chud_model

import "core:math"
import "core:slice"

SAMPLER_MAX_PENALTY_TOKENS :: 4096

Logits_Penalty_Entry :: struct {
	flat_idx: u32,
	count:    u32,
}

Sampler :: struct {
	rng_state:         u64,
	temp:              f32,
	top_p:             f32,
	top_k:             int,
	greedy:            bool,
	presence_penalty:  f32,
	frequency_penalty: f32,
	repeat_penalty:    f32,
	repeat_last_n:     int,
	recent_tokens:     [dynamic]u32,
}

sampler_init :: proc(
	greedy: bool,
	temp: f32 = 0.7,
	top_p: f32 = 0.95,
	top_k: int = 20,
	seed: u64 = 0x123456789ABCDEF,
	presence_penalty: f32 = 0.0,
	frequency_penalty: f32 = 0.0,
	repeat_penalty: f32 = 1.0,
	repeat_last_n: int = 256,
) -> Sampler {
	rp := repeat_penalty if repeat_penalty > 0.0 else 1.0
	return Sampler {
		rng_state         = seed,
		temp              = temp,
		top_p             = top_p,
		top_k             = top_k,
		greedy            = greedy,
		presence_penalty  = presence_penalty,
		frequency_penalty = frequency_penalty,
		repeat_penalty    = rp,
		repeat_last_n     = repeat_last_n,
	}
}

sampler_destroy :: proc(s: ^Sampler) {
	delete(s.recent_tokens)
}

sampler_has_penalties :: proc(s: ^Sampler) -> bool {
	if s == nil || s.repeat_last_n == 0 do return false
	return s.presence_penalty != 0.0 || s.frequency_penalty != 0.0 || s.repeat_penalty != 1.0
}

@(private)
sampler_effective_window :: proc(s: ^Sampler) -> int {
	if s.repeat_last_n < 0 {
		return SAMPLER_MAX_PENALTY_TOKENS
	}
	return min(s.repeat_last_n, SAMPLER_MAX_PENALTY_TOKENS)
}

sampler_seed_tokens :: proc(s: ^Sampler, tokens: []u32) {
	if !sampler_has_penalties(s) do return
	clear(&s.recent_tokens)
	win := sampler_effective_window(s)
	if win <= 0 || len(tokens) == 0 do return
	start := max(0, len(tokens) - win)
	for t in tokens[start:] {
		if !mm_is_token(t) do append(&s.recent_tokens, t) // image pseudo-tokens are not vocabulary ids
	}
}

sampler_accept_token :: proc(s: ^Sampler, tok: u32) {
	if !sampler_has_penalties(s) do return
	win := sampler_effective_window(s)
	if win <= 0 do return
	append(&s.recent_tokens, tok)
	if len(s.recent_tokens) > win * 2 {
		keep_start := len(s.recent_tokens) - win
		copy(s.recent_tokens[:win], s.recent_tokens[keep_start:])
		resize(&s.recent_tokens, win)
	}
}

@(private)
append_window_penalty_entries :: proc(
	s: ^Sampler,
	vocab_size: u32,
	batch_idx: u32,
	extra_toks: []u32,
	counts: ^map[u32]u32,
	out: ^[dynamic]Logits_Penalty_Entry,
) {
	win := sampler_effective_window(s)
	if win <= 0 do return
	clear(counts)

	// Walk backwards through extra_toks then recent_tokens up to `win` tokens
	rem := win
	for i := len(extra_toks) - 1; i >= 0 && rem > 0; i -= 1 {
		tk := extra_toks[i]
		if tk < vocab_size {
			counts[tk] = counts[tk] + 1
		}
		rem -= 1
	}
	for i := len(s.recent_tokens) - 1; i >= 0 && rem > 0; i -= 1 {
		tk := s.recent_tokens[i]
		if tk < vocab_size {
			counts[tk] = counts[tk] + 1
		}
		rem -= 1
	}

	base := batch_idx * vocab_size
	for tk, cnt in counts^ {
		append(out, Logits_Penalty_Entry{flat_idx = base + tk, count = cnt})
	}
}

// Build sparse deduplicated GPU penalty entries for either:
//   - is_verify_batch == false (B==1): row 0 uses recent_tokens + extra_toks
//   - is_verify_batch == true  (B==len(extra_toks)): row b uses recent_tokens + extra_toks[:b+1]
sampler_build_penalty_entries :: proc(
	s: ^Sampler,
	vocab_size: u32,
	batch_b: int,
	extra_toks: []u32 = nil,
	is_verify_batch := false,
	allocator := context.temp_allocator,
) -> []Logits_Penalty_Entry {
	if !sampler_has_penalties(s) || batch_b <= 0 do return nil
	win := sampler_effective_window(s)
	if win <= 0 do return nil

	counts := make(map[u32]u32, min(win, 512), context.temp_allocator)
	out := make([dynamic]Logits_Penalty_Entry, 0, min(win, 256) * batch_b, allocator)
	if is_verify_batch {
		for b in 0 ..< batch_b {
			prefix := extra_toks[:min(b + 1, len(extra_toks))]
			append_window_penalty_entries(s, vocab_size, u32(b), prefix, &counts, &out)
		}
	} else {
		append_window_penalty_entries(s, vocab_size, 0, extra_toks, &counts, &out)
	}
	return out[:]
}

@(private)
Saved_Logit :: struct {
	idx: u32,
	val: f32,
}

@(private)
apply_penalties_cpu_temp :: proc(s: ^Sampler, logits: []f32) -> []Saved_Logit {
	if !sampler_has_penalties(s) || len(logits) == 0 do return nil
	entries := sampler_build_penalty_entries(s, u32(len(logits)), 1, nil, false, context.temp_allocator)
	if len(entries) == 0 do return nil
	saved := make([]Saved_Logit, len(entries), context.temp_allocator)
	rp := s.repeat_penalty
	fp := s.frequency_penalty
	pp := s.presence_penalty
	for e, i in entries {
		v := logits[e.flat_idx]
		saved[i] = Saved_Logit{idx = e.flat_idx, val = v}
		if rp != 1.0 {
			v = (v * rp) if v <= 0.0 else (v / rp)
		}
		v -= f32(e.count) * fp + pp
		logits[e.flat_idx] = v
	}
	return saved
}

@(private)
restore_penalties_cpu_temp :: proc(logits: []f32, saved: []Saved_Logit) {
	for sv in saved {
		logits[sv.idx] = sv.val
	}
}

@(private)
next_f32_01 :: proc(s: ^Sampler) -> f32 {
	x := s.rng_state
	x ~= x >> 12
	x ~= x << 25
	x ~= x >> 27
	s.rng_state = x
	u := (x * 0x2545F4914F6CDD1D) >> 40
	return f32(u) / f32(1 << 24)
}

sample_logits :: proc(s: ^Sampler, logits: []f32) -> u32 {
	n := len(logits)
	if n == 0 do return 0

	saved := apply_penalties_cpu_temp(s, logits)
	defer restore_penalties_cpu_temp(logits, saved)

	if s.greedy || s.temp <= 0.0 {
		best_i := 0
		best_v := logits[0]
		for i in 1 ..< n {
			if logits[i] > best_v {
				best_v = logits[i]
				best_i = i
			}
		}
		return u32(best_i)
	}

	Cand :: struct {
		id:   u32,
		prob: f32,
	}

	// Keep top_k candidates (default 20..64)
	k := s.top_k if s.top_k > 0 && s.top_k < n else min(n, 64)
	cands := make([dynamic]Cand, 0, k + 1, context.temp_allocator)

	// Single linear pass maintaining top-k highest logits
	min_idx := 0
	min_val: f32 = -1e30
	for i in 0 ..< n {
		v := logits[i]
		if len(cands) < k {
			append(&cands, Cand{id = u32(i), prob = v})
			if len(cands) == k {
				min_idx = 0
				min_val = cands[0].prob
				for j in 1 ..< k {
					if cands[j].prob < min_val {
						min_val = cands[j].prob
						min_idx = j
					}
				}
			}
		} else if v > min_val {
			cands[min_idx] = Cand{id = u32(i), prob = v}
			min_idx = 0
			min_val = cands[0].prob
			for j in 1 ..< k {
				if cands[j].prob < min_val {
					min_val = cands[j].prob
					min_idx = j
				}
			}
		}
	}

	slice.sort_by(cands[:], proc(a, b: Cand) -> bool {
		return a.prob > b.prob
	})

	max_l := cands[0].prob
	inv_t := 1.0 / s.temp
	sum_p: f32 = 0
	for &c in cands {
		c.prob = math.exp((c.prob - max_l) * inv_t)
		sum_p += c.prob
	}
	for &c in cands {
		c.prob /= sum_p
	}

	// Apply top_p nucleus cutoff
	cum: f32 = 0
	cutoff := len(cands)
	for i in 0 ..< len(cands) {
		cum += cands[i].prob
		if cum >= s.top_p {
			cutoff = i + 1
			break
		}
	}

	r := next_f32_01(s) * cum
	acc: f32 = 0
	for i in 0 ..< cutoff {
		acc += cands[i].prob
		if r <= acc {
			return cands[i].id
		}
	}
	return cands[cutoff - 1].id
}

SAMPLER_DIST_MAX_K :: 64
GPU_TOPK_WGS       :: 64

Logits_Topk_Pair :: struct {
	val_bits: u32,
	idx:      u32,
}

Sampler_Cand :: struct {
	id:   u32,
	prob: f32,
}

Sampler_Dist :: struct {
	cands: [SAMPLER_DIST_MAX_K]Sampler_Cand,
	count: int,
}

sampler_gpu_topk_k :: proc(s: ^Sampler, vocab_size: u32) -> int {
	n := int(vocab_size)
	if n == 0 do return 0
	return min(SAMPLER_DIST_MAX_K, s.top_k if s.top_k > 0 && s.top_k < n else min(n, 64))
}

@(private)
finalize_sampler_dist :: proc(s: ^Sampler, d: ^Sampler_Dist) {
	if d.count == 0 do return
	slice.sort_by(d.cands[:d.count], proc(a, b: Sampler_Cand) -> bool {
		return a.prob > b.prob
	})

	max_l := d.cands[0].prob
	inv_t := 1.0 / max(s.temp, 1e-6)
	sum_p: f32 = 0
	for i in 0 ..< d.count {
		d.cands[i].prob = math.exp((d.cands[i].prob - max_l) * inv_t)
		sum_p += d.cands[i].prob
	}
	inv_sum := 1.0 / max(sum_p, 1e-12)
	for i in 0 ..< d.count {
		d.cands[i].prob *= inv_sum
	}

	cum: f32 = 0
	cutoff := d.count
	for i in 0 ..< d.count {
		cum += d.cands[i].prob
		if cum >= s.top_p {
			cutoff = i + 1
			break
		}
	}
	d.count = cutoff
	inv_cum := 1.0 / max(cum, 1e-12)
	for i in 0 ..< d.count {
		d.cands[i].prob *= inv_cum
	}
}

// Reduce GPU Stage-1 top-K pairs (GPU_TOPK_WGS * k pairs) directly from HOST_CACHED readback into Sampler_Dist.
build_sampler_dist_from_topk :: proc(s: ^Sampler, pairs: []Logits_Topk_Pair, k_val: int) -> (d: Sampler_Dist) {
	k := min(SAMPLER_DIST_MAX_K, k_val)
	if k <= 0 || len(pairs) == 0 do return d

	min_idx := 0
	min_val: f32 = -1e30
	for p in pairs {
		if p.idx == 0xFFFFFFFF do continue
		v := transmute(f32)p.val_bits
		if d.count < k {
			d.cands[d.count] = Sampler_Cand{id = p.idx, prob = v}
			d.count += 1
			if d.count == k {
				min_idx = 0
				min_val = d.cands[0].prob
				for j in 1 ..< k {
					if d.cands[j].prob < min_val {
						min_val = d.cands[j].prob
						min_idx = j
					}
				}
			}
		} else if v > min_val {
			d.cands[min_idx] = Sampler_Cand{id = p.idx, prob = v}
			min_idx = 0
			min_val = d.cands[0].prob
			for j in 1 ..< k {
				if d.cands[j].prob < min_val {
					min_val = d.cands[j].prob
					min_idx = j
				}
			}
		}
	}
	finalize_sampler_dist(s, &d)
	return d
}

// Compute normalized top-k + top-p probability distribution over up to 64 candidates.
build_sampler_dist :: proc(s: ^Sampler, logits: []f32) -> (d: Sampler_Dist) {
	n := len(logits)
	if n == 0 do return d

	saved := apply_penalties_cpu_temp(s, logits)
	defer restore_penalties_cpu_temp(logits, saved)

	k := min(SAMPLER_DIST_MAX_K, s.top_k if s.top_k > 0 && s.top_k < n else min(n, 64))
	min_idx := 0
	min_val: f32 = -1e30

	for i in 0 ..< n {
		v := logits[i]
		if d.count < k {
			d.cands[d.count] = Sampler_Cand{id = u32(i), prob = v}
			d.count += 1
			if d.count == k {
				min_idx = 0
				min_val = d.cands[0].prob
				for j in 1 ..< k {
					if d.cands[j].prob < min_val {
						min_val = d.cands[j].prob
						min_idx = j
					}
				}
			}
		} else if v > min_val {
			d.cands[min_idx] = Sampler_Cand{id = u32(i), prob = v}
			min_idx = 0
			min_val = d.cands[0].prob
			for j in 1 ..< k {
				if d.cands[j].prob < min_val {
					min_val = d.cands[j].prob
					min_idx = j
				}
			}
		}
	}

	finalize_sampler_dist(s, &d)
	return d
}

sample_from_dist :: proc(s: ^Sampler, d: ^Sampler_Dist) -> u32 {
	if d.count == 0 do return 0
	r := next_f32_01(s)
	acc: f32 = 0
	for i in 0 ..< d.count {
		acc += d.cands[i].prob
		if r <= acc do return d.cands[i].id
	}
	return d.cands[d.count - 1].id
}

dist_prob_of :: proc(d: ^Sampler_Dist, id: u32) -> f32 {
	for i in 0 ..< d.count {
		if d.cands[i].id == id do return d.cands[i].prob
	}
	return 0.0
}

// Exact lossless speculative rejection sampling (Leviathan et al.):
// Accepts draft_tok with probability min(1, p(draft)/q(draft)); on reject, samples from norm(max(0, p - q)).
verify_draft_probabilistic_dist :: proc(s: ^Sampler, p_dist: ^Sampler_Dist, draft_tok: u32, draft_dist: ^Sampler_Dist) -> (accepted: bool, correction_tok: u32) {
	p_x := dist_prob_of(p_dist, draft_tok)
	q_x := dist_prob_of(draft_dist, draft_tok)

	if q_x <= 0.0 {
		if p_x > 0.0 do return true, draft_tok
	} else {
		accept_p := min(f32(1.0), p_x / q_x)
		if next_f32_01(s) < accept_p {
			return true, draft_tok
		}
	}

	// Rejected: sample from residual distribution norm(max(0, p - q))
	res_sum: f32 = 0
	res_probs: [SAMPLER_DIST_MAX_K]f32
	for i in 0 ..< p_dist.count {
		diff := max(f32(0.0), p_dist.cands[i].prob - dist_prob_of(draft_dist, p_dist.cands[i].id))
		res_probs[i] = diff
		res_sum += diff
	}
	if res_sum <= 1e-12 {
		return false, sample_from_dist(s, p_dist)
	}
	r := next_f32_01(s) * res_sum
	acc: f32 = 0
	for i in 0 ..< p_dist.count {
		acc += res_probs[i]
		if r <= acc do return false, p_dist.cands[i].id
	}
	return false, p_dist.cands[p_dist.count - 1].id
}

verify_draft_probabilistic :: proc(s: ^Sampler, target_logits: []f32, draft_tok: u32, draft_dist: ^Sampler_Dist) -> (accepted: bool, correction_tok: u32) {
	p_dist := build_sampler_dist(s, target_logits)
	return verify_draft_probabilistic_dist(s, &p_dist, draft_tok, draft_dist)
}
