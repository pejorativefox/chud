package chud_model

import "core:math"
import "core:slice"

Sampler :: struct {
	rng_state: u64,
	temp:      f32,
	top_p:     f32,
	top_k:     int,
	greedy:    bool,
}

sampler_init :: proc(greedy: bool, temp: f32 = 0.7, top_p: f32 = 0.95, top_k: int = 20, seed: u64 = 0x123456789ABCDEF) -> Sampler {
	return Sampler {
		rng_state = seed,
		temp      = temp,
		top_p     = top_p,
		top_k     = top_k,
		greedy    = greedy,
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
