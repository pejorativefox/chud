package chud_quant

import "core:math"

fp16_to_f32 :: proc(h: u16) -> f32 {
	return f32(transmute(f16)h)
}

bf16_to_f32 :: proc(b: u16) -> f32 {
	return transmute(f32)(u32(b) << 16)
}

@(private)
rd_u16 :: proc(p: [^]u8, off: int) -> u16 {
	return u16(p[off]) | (u16(p[off + 1]) << 8)
}

@(private)
rd_u32 :: proc(p: [^]u8, off: int) -> u32 {
	return u32(p[off]) | (u32(p[off + 1]) << 8) | (u32(p[off + 2]) << 16) | (u32(p[off + 3]) << 24)
}

@(private)
get_scale_min_k4_ref :: proc(j: int, sc: [^]u8) -> (d, m: u8) {
	if j < 4 {
		return sc[j] & 63, sc[j + 4] & 63
	}
	return (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4), (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)
}

ref_dequant_row :: proc(fmt: Quant_Format, src: rawptr, dst: []f32) {
	n := len(dst)
	p := cast([^]u8)src

	switch fmt {
	case .F32:
		pf := cast([^]f32)src
		for i in 0 ..< n do dst[i] = pf[i]

	case .F16:
		ph := cast([^]u16)src
		for i in 0 ..< n do dst[i] = fp16_to_f32(ph[i])

	case .BF16:
		pb := cast([^]u16)src
		for i in 0 ..< n do dst[i] = bf16_to_f32(pb[i])

	case .Q4_0:
		nb := n / 32
		for b in 0 ..< nb {
			blk := p[b * 18:]
			d := fp16_to_f32(rd_u16(blk, 0))
			qs := blk[2:]
			for j in 0 ..< 16 {
				dst[b * 32 + j]      = d * (f32(qs[j] & 0xF) - 8.0)
				dst[b * 32 + j + 16] = d * (f32(qs[j] >>  4) - 8.0)
			}
		}

	case .Q8_0:
		nb := n / 32
		for b in 0 ..< nb {
			blk := p[b * 34:]
			d := fp16_to_f32(rd_u16(blk, 0))
			qs := cast([^]i8)&blk[2]
			for j in 0 ..< 32 {
				dst[b * 32 + j] = d * f32(qs[j])
			}
		}

	case .Q4_K:
		nb := n / 256
		for b in 0 ..< nb {
			blk := p[b * 144:]
			d := fp16_to_f32(rd_u16(blk, 0))
			dmin := fp16_to_f32(rd_u16(blk, 2))
			scales := blk[4:]
			qs := blk[16:]
			is := 0
			for j := 0; j < 256; j += 64 {
				sc0, m0 := get_scale_min_k4_ref(is + 0, scales)
				sc1, m1 := get_scale_min_k4_ref(is + 1, scales)
				d0, min0 := d * f32(sc0), dmin * f32(m0)
				d1, min1 := d * f32(sc1), dmin * f32(m1)
				for l in 0 ..< 32 {
					dst[b * 256 + j + l]      = d0 * f32(qs[l] & 0xF) - min0
					dst[b * 256 + j + 32 + l] = d1 * f32(qs[l] >>  4) - min1
				}
				qs = qs[32:]
				is += 2
			}
		}

	case .Q5_K:
		nb := n / 256
		for b in 0 ..< nb {
			blk := p[b * 176:]
			d := fp16_to_f32(rd_u16(blk, 0))
			dmin := fp16_to_f32(rd_u16(blk, 2))
			scales := blk[4:]
			qh := blk[16:]
			ql := blk[48:]
			is := 0
			u1: u8 = 1
			u2: u8 = 2
			for j := 0; j < 256; j += 64 {
				sc0, m0 := get_scale_min_k4_ref(is + 0, scales)
				sc1, m1 := get_scale_min_k4_ref(is + 1, scales)
				d0, min0 := d * f32(sc0), dmin * f32(m0)
				d1, min1 := d * f32(sc1), dmin * f32(m1)
				for l in 0 ..< 32 {
					h0 := 16 if (qh[l] & u1) != 0 else 0
					h1 := 16 if (qh[l] & u2) != 0 else 0
					dst[b * 256 + j + l]      = d0 * f32(int(ql[l] & 0xF) + h0) - min0
					dst[b * 256 + j + 32 + l] = d1 * f32(int(ql[l] >>  4) + h1) - min1
				}
				ql = ql[32:]
				is += 2
				u1 <<= 2
				u2 <<= 2
			}
		}

	case .Q6_K:
		nb := n / 256
		for b in 0 ..< nb {
			blk := p[b * 210:]
			ql := blk
			qh := blk[128:]
			sc := cast([^]i8)&blk[192]
			d := fp16_to_f32(rd_u16(blk, 208))
			for half := 0; half < 256; half += 128 {
				for l in 0 ..< 32 {
					is := l / 16
					q1 := i32((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32
					q2 := i32((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32
					q3 := i32((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32
					q4 := i32((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32
					dst[b * 256 + half +  0 + l] = d * f32(sc[is + 0]) * f32(q1)
					dst[b * 256 + half + 32 + l] = d * f32(sc[is + 2]) * f32(q2)
					dst[b * 256 + half + 64 + l] = d * f32(sc[is + 4]) * f32(q3)
					dst[b * 256 + half + 96 + l] = d * f32(sc[is + 6]) * f32(q4)
				}
				ql = ql[64:]
				qh = qh[32:]
				sc = sc[8:]
			}
		}

	case .IQ4_NL:
		nb := n / 32
		for b in 0 ..< nb {
			blk := p[b * 18:]
			d := fp16_to_f32(rd_u16(blk, 0))
			qs := blk[2:]
			for j in 0 ..< 16 {
				dst[b * 32 + j]      = d * f32(KVALUES_IQ4NL[qs[j] & 0xF])
				dst[b * 32 + j + 16] = d * f32(KVALUES_IQ4NL[qs[j] >>  4])
			}
		}

	case .IQ4_XS:
		nb := n / 256
		for b in 0 ..< nb {
			blk := p[b * 136:]
			d := fp16_to_f32(rd_u16(blk, 0))
			scales_h := rd_u16(blk, 2)
			scales_l := blk[4:]
			qs := blk[8:]
			for ib in 0 ..< 8 {
				ls := int((scales_l[ib / 2] >> uint(4 * (ib & 1))) & 0xF) | int(((scales_h >> uint(2 * ib)) & 3) << 4)
				dl := d * f32(ls - 32)
				q := qs[16 * ib:]
				for j in 0 ..< 16 {
					dst[b * 256 + 32 * ib + j]      = dl * f32(KVALUES_IQ4NL[q[j] & 0xF])
					dst[b * 256 + 32 * ib + j + 16] = dl * f32(KVALUES_IQ4NL[q[j] >>  4])
				}
			}
		}

	case .IQ3_XXS:
		nb := n / 256
		for b in 0 ..< nb {
			blk := p[b * 98:]
			d := fp16_to_f32(rd_u16(blk, 0))
			qs := blk[2:]
			sas := blk[2 + 64:]
			for ib32 in 0 ..< 8 {
				aux32 := rd_u32(sas, 4 * ib32)
				db := d * (0.5 + f32(aux32 >> 28)) * 0.5
				for l in 0 ..< 4 {
					signs := KSIGNS_IQ2XS[(aux32 >> uint(7 * l)) & 127]
					g1 := IQ3XXS_GRID[qs[8 * ib32 + 2 * l + 0]]
					g2 := IQ3XXS_GRID[qs[8 * ib32 + 2 * l + 1]]
					for j in 0 ..< 4 {
						v1 := f32((g1 >> uint(8 * j)) & 0xFF)
						v2 := f32((g2 >> uint(8 * j)) & 0xFF)
						s1: f32 = -1.0 if (signs & (1 << uint(j))) != 0 else 1.0
						s2: f32 = -1.0 if (signs & (1 << uint(j + 4))) != 0 else 1.0
						dst[b * 256 + 32 * ib32 + 8 * l + j]     = db * v1 * s1
						dst[b * 256 + 32 * ib32 + 8 * l + j + 4] = db * v2 * s2
					}
				}
			}
		}

	case .IQ3_S:
		nb := n / 256
		for b in 0 ..< nb {
			blk := p[b * 110:]
			d := fp16_to_f32(rd_u16(blk, 0))
			qs := blk[2:]
			qh := blk[66:]
			signs := blk[74:]
			scales := blk[106:]
			for ib32 := 0; ib32 < 8; ib32 += 2 {
				dbs := [2]f32 {
					d * f32(1 + 2 * int(scales[ib32 / 2] & 0xF)),
					d * f32(1 + 2 * int(scales[ib32 / 2] >>  4)),
				}
				for half in 0 ..< 2 {
					db := dbs[half]
					qhb := u32(qh[ib32 + half])
					for l in 0 ..< 4 {
						i1 := u32(qs[2 * l + 0]) | ((qhb << uint(8 - 2 * l)) & 256)
						i2 := u32(qs[2 * l + 1]) | ((qhb << uint(7 - 2 * l)) & 256)
						g1 := IQ3S_GRID[i1]
						g2 := IQ3S_GRID[i2]
						sg := signs[l]
						for j in 0 ..< 4 {
							v1 := f32((g1 >> uint(8 * j)) & 0xFF)
							v2 := f32((g2 >> uint(8 * j)) & 0xFF)
							s1: f32 = -1.0 if (sg & (1 << uint(j))) != 0 else 1.0
							s2: f32 = -1.0 if (sg & (1 << uint(j + 4))) != 0 else 1.0
							dst[b * 256 + 32 * (ib32 + half) + 8 * l + j]     = db * v1 * s1
							dst[b * 256 + 32 * (ib32 + half) + 8 * l + j + 4] = db * v2 * s2
						}
					}
					qs = qs[8:]
					signs = signs[4:]
				}
			}
		}

	case .IQ2_XS:
		nb := n / 256
		for b in 0 ..< nb {
			blk := p[b * 74:]
			d := fp16_to_f32(rd_u16(blk, 0))
			qs := blk[2:]
			scales := blk[66:]
			for ib32 in 0 ..< 8 {
				db := [2]f32 {
					d * (0.5 + f32(scales[ib32] & 0xF)) * 0.25,
					d * (0.5 + f32(scales[ib32] >>  4)) * 0.25,
				}
				for l in 0 ..< 4 {
					qv := rd_u16(qs, 2 * (4 * ib32 + l))
					g := IQ2XS_GRID[qv & 511]
					sg := KSIGNS_IQ2XS[qv >> 9]
					dl := db[l / 2]
					for j in 0 ..< 8 {
						v := f32((g >> uint(8 * j)) & 0xFF)
						s: f32 = -1.0 if (sg & (1 << uint(j))) != 0 else 1.0
						dst[b * 256 + 32 * ib32 + 8 * l + j] = dl * v * s
					}
				}
			}
		}

	case .IQ2_S:
		nb := n / 256
		for b in 0 ..< nb {
			blk := p[b * 82:]
			d := fp16_to_f32(rd_u16(blk, 0))
			qs := blk[2:]
			signs := blk[2 + 32:]
			qh := blk[66:]
			scales := blk[74:]
			for ib32 in 0 ..< 8 {
				db := [2]f32 {
					d * (0.5 + f32(scales[ib32] & 0xF)) * 0.25,
					d * (0.5 + f32(scales[ib32] >>  4)) * 0.25,
				}
				for l in 0 ..< 4 {
					idx := u32(qs[l]) | ((u32(qh[ib32]) << uint(8 - 2 * l)) & 0x300)
					g := IQ2S_GRID[idx]
					sg := signs[l]
					dl := db[l / 2]
					for j in 0 ..< 8 {
						v := f32((g >> uint(8 * j)) & 0xFF)
						s: f32 = -1.0 if (sg & (1 << uint(j))) != 0 else 1.0
						dst[b * 256 + 32 * ib32 + 8 * l + j] = dl * v * s
					}
				}
				qs = qs[4:]
				signs = signs[4:]
			}
		}

	case .EXL3_MUL1, .EXL3_MCG, .UNKNOWN:
		for i in 0 ..< n do dst[i] = 0
	}
}

ref_gemv :: proc(fmt: Quant_Format, w_ptr: rawptr, x: []f32, y: []f32, rows, cols: int, scale: f32 = 1.0, accumulate := false) {
	row_buf := make([]f32, cols, context.temp_allocator)
	stride := int(row_byte_size(fmt, u64(cols)))
	base := uintptr(w_ptr)
	for r in 0 ..< rows {
		ref_dequant_row(fmt, rawptr(base + uintptr(r * stride)), row_buf)
		sum: f64 = 0
		for c in 0 ..< cols {
			sum += f64(row_buf[c]) * f64(x[c])
		}
		v := f32(sum) * scale
		if accumulate {
			y[r] += v
		} else {
			y[r] = v
		}
	}
}

max_abs_diff :: proc(a, b: []f32) -> (max_err: f32, max_idx: int) {
	for i in 0 ..< len(a) {
		e := math.abs(a[i] - b[i])
		if e > max_err {
			max_err = e
			max_idx = i
		}
	}
	return max_err, max_idx
}
