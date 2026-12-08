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
