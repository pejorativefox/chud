package chud

// Microbenchmark of the grouped MoE kernels on realistic MTP-verify shapes (env CHUD_BENCH_MOE=1 with --test-quant).

import "core:fmt"
import "core:os"
import vk "vendor:vulkan"
import "quant"
import cvk "vk"

bench_moe :: proc(ctx: ^cvk.Context, qb: ^quant.Quant_Backend) -> bool {
	if !cvk.ts_ensure(ctx) do return false
	NEXP :: 96 // distinct experts, rotated so weights mostly miss L2 (4 MiB)
	N1 :: 20   // single-token groups
	NM :: 4    // 3-token groups
	REPS :: 64
	for f in ([?]quant.Quant_Format{.IQ2_S, .IQ3_XXS, .IQ2_XS}) {
		for gate_up in ([2]bool{false, true}) {
			rows := 512 if gate_up else 2048
			cols := 2048 if gate_up else 512
			nw := 2 if gate_up else 1
			wbytes := len(fill_synthetic_quant_matrix(f, 4, cols, 1)) / 4 * rows
			wb, ok := cvk.create_buffer(ctx, vk.DeviceSize(wbytes * NEXP * nw), .VRAM_LOCAL)
			if !ok do return false
			defer cvk.destroy_buffer(ctx, &wb)
			// Synthetic weights: one matrix replicated (bench only measures speed)
			w := fill_synthetic_quant_matrix(f, rows, cols, 7)
			defer delete(w)
			for e in 0 ..< NEXP * nw {
				if !cvk.upload_bytes(ctx, cvk.buffer_sub_slice(&wb, vk.DeviceSize(e * wbytes), vk.DeviceSize(wbytes)), raw_data(w), vk.DeviceSize(wbytes)) do return false
			}
			xb, _ := cvk.create_buffer(ctx, vk.DeviceSize(64 * cols * 4), .VRAM_LOCAL)
			yb, _ := cvk.create_buffer(ctx, vk.DeviceSize(64 * rows * 4), .VRAM_LOCAL)
			defer cvk.destroy_buffer(ctx, &xb)
			defer cvk.destroy_buffer(ctx, &yb)
			tabs := make([]quant.Moe_Group_GPU, REPS * (N1 + NM))
			defer delete(tabs)
			for r in 0 ..< REPS {
				for g in 0 ..< N1 + NM {
					e := (r * (N1 + NM) + g) % NEXP
					a0 := u64(wb.device_addr) + u64(e * nw * wbytes)
					t := &tabs[r * (N1 + NM) + g]
					t^ = quant.Moe_Group_GPU{w0_addr = a0, w1_addr = a0 + u64(wbytes) if gate_up else 0}
					if g < N1 {
						t.tok_off = u32(g); t.cnt = 1; t.tok_pack = u32(g % 4) if gate_up else 0xFFFFFFFF
					} else {
						t.tok_off = u32(N1 + 3 * (g - N1)); t.cnt = 3
						t.tok_pack = (0 | 1 << 8 | 2 << 16) if gate_up else 0xFFFFFFFF
					}
				}
			}
			tb, _ := cvk.create_buffer(ctx, vk.DeviceSize(len(tabs) * size_of(quant.Moe_Group_GPU)), .VRAM_LOCAL)
			defer cvk.destroy_buffer(ctx, &tb)
			if !cvk.upload_bytes(ctx, cvk.buffer_full_slice(&tb), raw_data(tabs), vk.DeviceSize(len(tabs) * size_of(quant.Moe_Group_GPU))) do return false
			GS :: vk.DeviceSize(size_of(quant.Moe_Group_GPU))
			// modes: 0 = dn1/gu1 only, 1 = dn/gu only, 2 = both
			res: [3]f64
			for pass in 0 ..< 6 {
				mode := pass % 3
				cvk.reset_descriptor_pool(ctx)
				cmd, c_ok := cvk.begin_compute(ctx)
				if !c_ok do return false
				cvk.cmd_ts_reset(ctx, cmd, 2)
				cvk.cmd_ts(ctx, cmd, 0, {.BOTTOM_OF_PIPE})
				for r in 0 ..< REPS {
					base := vk.DeviceSize(r * (N1 + NM)) * GS
					if mode != 1 {
						if !quant.gpu_moe_grouped(qb, ctx, cmd, f, gate_up, cvk.buffer_sub_slice(&tb, base, N1 * GS), cvk.buffer_full_slice(&xb), cvk.buffer_full_slice(&yb), u32(rows), u32(cols), N1, 1) do return false
					}
					if mode != 0 {
						if !quant.gpu_moe_grouped(qb, ctx, cmd, f, gate_up, cvk.buffer_sub_slice(&tb, base + N1 * GS, NM * GS), cvk.buffer_full_slice(&xb), cvk.buffer_full_slice(&yb), u32(rows), u32(cols), NM, 3) do return false
					}
					cvk.cmd_compute_barrier(cmd)
				}
				cvk.cmd_ts(ctx, cmd, 1, {.BOTTOM_OF_PIPE})
				if !cvk.end_and_submit_compute(ctx) do return false
				t: [2]f64
				if !cvk.ts_read_us(ctx, t[:]) do return false
				res[mode] = (t[1] - t[0]) / REPS
			}
			mb := f64(wbytes * nw) / 1e6
			fmt.printf("[bench-moe] %-8v %s  single(20 grp)=%6.1f us (%5.0f GB/s)  multi(4x3)=%6.1f us  both=%6.1f us (%5.0f GB/s)\n",
				f, "gu" if gate_up else "dn", res[0], 20 * mb * 1e3 / res[0], res[1], res[2], 24 * mb * 1e3 / res[2])
		}
	}
	return true
}
