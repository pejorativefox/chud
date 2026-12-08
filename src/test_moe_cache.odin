package chud

import "core:fmt"
import "core:math"
import "core:mem"
import vk "vendor:vulkan"

import "cpu"
import "model"
import "quant"
import cvk "vk"

run_test_moe_cache :: proc(ctx: ^cvk.Context, cache_mib: int, num_threads: int) -> bool {
	fmt.printf("=== [test-moe-cache] Hybrid RAM-MoE + %d MiB VRAM LRU Cache Stress Test (%d threads) ===\n", cache_mib, num_threads)

	qb, qb_ok := quant.backend_init(ctx)
	if !qb_ok do return false
	defer quant.backend_destroy(ctx, &qb)

	pool := cpu.pool_init(num_threads)
	defer cpu.pool_destroy(pool)

	// Qwen4-35B-A3B exact expert dimensions: d_model=2048, d_ff=512
	// Mixed quant types across experts: IQ3_XXS / IQ3_S / IQ2_XS / IQ2_S / Q4_K
	D_MODEL :: u32(2048)
	D_FF :: u32(512)
	NUM_LAYERS :: 4
	EXPERTS_PER_LAYER :: 128 // 512 total experts (> 256 MiB if using larger slots, or force small slot budget!)
	TOP_K :: 8
	STEPS :: 80

	// Compute max slot bytes across our mixed formats (Q4_K is largest: 2048*512 -> 144*(2048/256)*512 = 589,824 B)
	max_gate := quant.row_byte_size(.Q4_K, u64(D_MODEL)) * u64(D_FF)
	max_up   := quant.row_byte_size(.Q4_K, u64(D_MODEL)) * u64(D_FF)
	max_down := quant.row_byte_size(.Q4_K, u64(D_FF))    * u64(D_MODEL)
	// Note: 1 slot = ~1.7 MiB -> 256 MiB holds ~148 slots vs 512 total experts (heavy eviction pressure!)

	mc, mc_ok := model.moe_cache_init(ctx, cache_mib, D_MODEL, D_FF, max_gate, max_up, max_down, promote_threshold = 2)
	if !mc_ok do return false
	defer model.moe_cache_destroy(ctx, &mc)

	fmt.printf("Cache geometry:   %d MiB VRAM -> %d expert slots (%.2f MiB/slot) vs %d RAM experts\n",
		cache_mib, mc.num_slots, f64(mc.slot_bytes) / (1024.0 * 1024.0), NUM_LAYERS * EXPERTS_PER_LAYER)

	// Allocate synthetic RAM-resident experts across 4 layers with mixed IQ3_XXS, IQ3_S, IQ2_XS, IQ2_S, Q4_K
	total_exp := NUM_LAYERS * EXPERTS_PER_LAYER
	ram_descs := make([][]model.Expert_RAM_Desc, NUM_LAYERS)
	alloc_chunks := make([dynamic][]u8)
	defer {
		for c in alloc_chunks do delete(c)
		delete(alloc_chunks)
		for l in 0 ..< NUM_LAYERS do delete(ram_descs[l])
		delete(ram_descs)
	}

	layer_fmts := [NUM_LAYERS][3]quant.Quant_Format {
		{.IQ3_XXS, .IQ3_XXS, .IQ3_S},
		{.IQ2_XS,  .IQ2_XS,  .IQ2_S},
		{.IQ3_S,   .IQ3_XXS, .IQ4_XS},
		{.Q4_K,    .Q4_K,    .IQ3_S},
	}

	seed: u32 = 0x55AA1234
	for l in 0 ..< NUM_LAYERS {
		ram_descs[l] = make([]model.Expert_RAM_Desc, EXPERTS_PER_LAYER)
		fg, fu, fd := layer_fmts[l][0], layer_fmts[l][1], layer_fmts[l][2]
		for e in 0 ..< EXPERTS_PER_LAYER {
			g_dat := fill_synthetic_quant_matrix(fg, int(D_FF), int(D_MODEL), seed); seed += 17
			u_dat := fill_synthetic_quant_matrix(fu, int(D_FF), int(D_MODEL), seed); seed += 31
			d_dat := fill_synthetic_quant_matrix(fd, int(D_MODEL), int(D_FF), seed); seed += 53
			append(&alloc_chunks, g_dat, u_dat, d_dat)
			ram_descs[l][e] = model.Expert_RAM_Desc {
				gate_ptr   = raw_data(g_dat),
				up_ptr     = raw_data(u_dat),
				down_ptr   = raw_data(d_dat),
				gate_fmt   = fg,
				up_fmt     = fu,
				down_fmt   = fd,
				gate_bytes = u64(len(g_dat)),
				up_bytes   = u64(len(u_dat)),
				down_bytes = u64(len(d_dat)),
			}
		}
	}

	x_buf, ok_x := cvk.create_buffer(ctx, vk.DeviceSize(D_MODEL * size_of(f32)), .VRAM_LOCAL)
	if !ok_x do return false
	defer cvk.destroy_buffer(ctx, &x_buf)

	y_buf, ok_y := cvk.create_buffer(ctx, vk.DeviceSize(D_MODEL * size_of(f32)), .VRAM_LOCAL)
	if !ok_y do return false
	defer cvk.destroy_buffer(ctx, &y_buf)

	x_host := make([]f32, D_MODEL)
	y_gpu := make([]f32, D_MODEL)
	y_ref := make([]f32, D_MODEL)
	ref_g := make([]f32, D_FF)
	ref_u := make([]f32, D_FF)
	ref_a := make([]f32, D_FF)
	defer {
		delete(x_host); delete(y_gpu); delete(y_ref)
		delete(ref_g); delete(ref_u); delete(ref_a)
	}

	rng: u32 = 0xBEEF0001
	worst_err: f32 = 0
	worst_rel: f32 = 0
	checked_steps := 0

	for step in 0 ..< STEPS {
		cvk.reset_rebar_ring(ctx)
		for i in 0 ..< int(D_MODEL) {
			x_host[i] = rand_f32(&rng, -0.05, 0.05)
		}
		if !cvk.upload_bytes(ctx, cvk.buffer_full_slice(&x_buf), raw_data(x_host), vk.DeviceSize(D_MODEL * size_of(f32))) {
			return false
		}

		for l in 0 ..< NUM_LAYERS {
			// Zipf-like routing: 5 hot experts from [0..39] + 3 cold experts from [40..127], forcing continuous hits, misses & evictions
			eids: [TOP_K]u16
			ewts: [TOP_K]f32
			wsum: f32 = 0
			for k in 0 ..< TOP_K {
				cand: u16
				for {
					if k < 5 {
						// Hot set shifts slowly over steps to trigger LRU evictions!
						hot_base := (step / 20) * 20
						cand = u16((hot_base + int(xorshift32(&rng) % 36)) % EXPERTS_PER_LAYER)
					} else {
						cand = u16(xorshift32(&rng) % EXPERTS_PER_LAYER)
					}
					dup := false
					for prev in 0 ..< k {
						if eids[prev] == cand { dup = true; break }
					}
					if !dup do break
				}
				eids[k] = cand
				ewts[k] = rand_f32(&rng, 0.05, 0.3)
				wsum += ewts[k]
			}
			for k in 0 ..< TOP_K do ewts[k] /= wsum

			if !model.moe_forward_layer(
				&mc, ctx, &qb, pool, u16(l),
				cvk.buffer_full_slice(&x_buf), x_host,
				cvk.buffer_full_slice(&y_buf),
				eids[:], ewts[:], ram_descs[l],
				add_to_y = false, max_promotions = 2,
			) {
				fmt.eprintln("[FAIL] moe_forward_layer failed")
				return false
			}

			// Verify exact numerical parity against pure scalar reference on selected steps (cold, warming, evicting!)
			if step == 0 || step == 5 || step == 25 || step == 55 || step == STEPS - 1 {
				if !cvk.download_bytes(ctx, cvk.buffer_full_slice(&y_buf), raw_data(y_gpu), vk.DeviceSize(D_MODEL * size_of(f32))) {
					return false
				}
				mem.zero_slice(y_ref)
				for k in 0 ..< TOP_K {
					d := ram_descs[l][eids[k]]
					quant.ref_gemv(d.gate_fmt, d.gate_ptr, x_host, ref_g, int(D_FF), int(D_MODEL), 1.0, false)
					quant.ref_gemv(d.up_fmt,   d.up_ptr,   x_host, ref_u, int(D_FF), int(D_MODEL), 1.0, false)
					for j in 0 ..< int(D_FF) {
						gv := ref_g[j]
						ref_a[j] = (gv / (1.0 + math.exp(-gv))) * ref_u[j]
					}
					quant.ref_gemv(d.down_fmt, d.down_ptr, ref_a, y_ref, int(D_MODEL), int(D_FF), ewts[k], true)
				}
				err, _ := quant.max_abs_diff(y_gpu, y_ref)
				sum_sq_err, sum_sq_ref: f64 = 0, 0
				rel: f32 = 0
				for j in 0 ..< int(D_MODEL) {
					d := f64(y_gpu[j] - y_ref[j])
					sum_sq_err += d * d
					sum_sq_ref += f64(y_ref[j]) * f64(y_ref[j])
					r := math.abs(y_gpu[j] - y_ref[j]) / max(f32(1.0), math.abs(y_ref[j]))
					if r > rel do rel = r
				}
				rel_rmse := f32(math.sqrt(sum_sq_err / max(sum_sq_ref, 1e-12)))
				if err > worst_err do worst_err = err
				if (rel_rmse if mc.use_cpu_q8k else rel) > worst_rel do worst_rel = (rel_rmse if mc.use_cpu_q8k else rel)
				checked_steps += 1
				if (mc.use_cpu_q8k ? (rel_rmse >= 2.5e-2) : (err >= 1e-3 || rel >= 1e-3)) || math.is_nan(err) {
					fmt.eprintf("[FAIL] MoE parity mismatch at step=%d layer=%d: max_abs_err=%.3e max_rel_err=%.3e\n", step, l, err, rel)
					fmt.eprintf("  eids=%v ewts=%v\n", eids, ewts)
					fmt.eprintf("  y_gpu[0..3]=%.4f %.4f %.4f %.4f\n", y_gpu[0], y_gpu[1], y_gpu[2], y_gpu[3])
					fmt.eprintf("  y_ref[0..3]=%.4f %.4f %.4f %.4f\n", y_ref[0], y_ref[1], y_ref[2], y_ref[3])
					for k in 0 ..< TOP_K {
						key := model.Expert_Key{layer_idx = u16(l), expert_id = eids[k]}
						slot_idx, is_hit := mc.lookup[key]
						fmt.eprintf("  k=%d eid=%d hit=%v slot=%d\n", k, eids[k], is_hit, slot_idx)
					}
					return false
				}
			}
		}
	}

	// Ensure any final async transfer completes cleanly before destroying cache
	cvk.wait_timeline_host(ctx, ctx.timeline_val)

	st := mc.stats
	hit_rate := 100.0 * f64(st.gpu_hits) / f64(max(st.total_routed, 1))
	n_calls := f64(STEPS * NUM_LAYERS)
	fmt.printf("Routed Experts:   %d total | GPU hits=%d (%.1f%%) | CPU misses=%d\n",
		st.total_routed, st.gpu_hits, hit_rate, st.cpu_misses)
	fmt.printf("Cache Activity:   promotions=%d | evictions=%d | parity_checks=%d | max_abs_err=%.2e | max_rel_err=%.2e\n",
		st.promotions, st.evictions, checked_steps, worst_err, worst_rel)
	fmt.printf("Avg Latency/Lyr:  wall=%.1f us | gpu_wait=%.1f us | cpu_miss=%.1f us | rebar_merge=%.1f us\n",
		st.overlap_wall_us / n_calls, st.gpu_time_us / n_calls, st.cpu_time_us / n_calls, st.rebar_merge_us / n_calls)
	fmt.println("[PASS] Hybrid RAM-MoE + VRAM LRU Cache concurrent GPU-hit / CPU-miss stress test verified!")
	return true
}
