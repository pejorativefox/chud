// Zen 3 AVX2 + FMA + F16C kernels for EXL3 (exllamav3) trellis matmul & WHT128.
// Exact bit-for-bit codebook parity with shaders/exl3_gemv.comp & shaders/exl3_fwht_in.comp.
#include <immintrin.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

static inline float exl3_fp16_to_fp32(uint16_t h) {
    return _cvtsh_ss(h);
}

static inline uint16_t exl3_fp32_to_fp16(float f) {
    return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}

static float EXL3_LUT_3INST[65536];
static float EXL3_LUT_MCG[65536];
static float EXL3_LUT_MUL1[65536];
static int   EXL3_LUTS_READY = 0;

static void exl3_init_luts(void) {
    if (EXL3_LUTS_READY) return;
    const float k_mul = exl3_fp16_to_fp32(0x1EEEu);
    const float k_add = exl3_fp16_to_fp32(0xC931u);
    for (uint32_t s = 0; s < 65536u; ++s) {
        // 3inst (CB = 0)
        {
            uint32_t x = s * 89226354u + 64248484u;
            x = (x & 0x8fff8fffu) ^ 0x3b603b60u;
            float v = exl3_fp16_to_fp32((uint16_t)(x & 0xffffu)) + exl3_fp16_to_fp32((uint16_t)(x >> 16u));
            EXL3_LUT_3INST[s] = exl3_fp16_to_fp32(exl3_fp32_to_fp16(v));
        }
        // mcg (CB = 1)
        {
            uint32_t x = s * 0xCBAC1FEDu;
            x = (x & 0x8fff8fffu) ^ 0x3b603b60u;
            float v = exl3_fp16_to_fp32((uint16_t)(x & 0xffffu)) + exl3_fp16_to_fp32((uint16_t)(x >> 16u));
            EXL3_LUT_MCG[s] = exl3_fp16_to_fp32(exl3_fp32_to_fp16(v));
        }
        // mul1 (CB = 2)
        {
            uint32_t x = s * 0x83DCD12Du;
            uint32_t t = (x & 0x00ff00ffu) + ((x >> 8u) & 0x00ff00ffu);
            t = (t + (t >> 16u)) & 0xffffu;
            float h = exl3_fp16_to_fp32((uint16_t)(0x6400u + t));
            float v = fmaf(h, k_mul, k_add);
            EXL3_LUT_MUL1[s] = exl3_fp16_to_fp32(exl3_fp32_to_fp16(v));
        }
    }
    EXL3_LUTS_READY = 1;
}

static inline const float *exl3_get_lut(uint32_t cb_id) {
    exl3_init_luts();
    if (cb_id == 0u) return EXL3_LUT_3INST;
    if (cb_id == 2u) return EXL3_LUT_MUL1;
    return EXL3_LUT_MCG;
}

// Unnormalized 128-point Sylvester Walsh-Hadamard transform (in-place, 16 YMM registers)
static inline void fwht128_avx2(float *v) {
    __m256 r[16];
    const __m256 sign1 = _mm256_setr_ps(1.f, -1.f, 1.f, -1.f, 1.f, -1.f, 1.f, -1.f);
    const __m256 sign2 = _mm256_setr_ps(1.f,  1.f, -1.f, -1.f, 1.f, 1.f, -1.f, -1.f);
    const __m256 sign4 = _mm256_setr_ps(1.f,  1.f,  1.f,  1.f, -1.f, -1.f, -1.f, -1.f);

    for (int i = 0; i < 16; ++i) {
        __m256 a = _mm256_loadu_ps(v + i * 8);
        // h = 1
        __m256 s1 = _mm256_permute_ps(a, 0xB1); // swap pairs (0,1)(2,3)(4,5)(6,7)
        a = _mm256_fmadd_ps(a, sign1, s1);
        // h = 2
        __m256 s2 = _mm256_permute_ps(a, 0x4E); // swap 2-elem halves (01,23)(45,67)
        a = _mm256_fmadd_ps(a, sign2, s2);
        // h = 4
        __m256 s4 = _mm256_permute2f128_ps(a, a, 0x01); // swap 128-bit halves
        r[i] = _mm256_fmadd_ps(a, sign4, s4);
    }
    // h = 8 (stride 1 in __m256)
    for (int i = 0; i < 16; i += 2) {
        __m256 a = r[i], b = r[i + 1];
        r[i]     = _mm256_add_ps(a, b);
        r[i + 1] = _mm256_sub_ps(a, b);
    }
    // h = 16 (stride 2)
    for (int i = 0; i < 16; i += 4) {
        for (int j = 0; j < 2; ++j) {
            __m256 a = r[i + j], b = r[i + j + 2];
            r[i + j]     = _mm256_add_ps(a, b);
            r[i + j + 2] = _mm256_sub_ps(a, b);
        }
    }
    // h = 32 (stride 4)
    for (int i = 0; i < 16; i += 8) {
        for (int j = 0; j < 4; ++j) {
            __m256 a = r[i + j], b = r[i + j + 4];
            r[i + j]     = _mm256_add_ps(a, b);
            r[i + j + 4] = _mm256_sub_ps(a, b);
        }
    }
    // h = 64 (stride 8)
    for (int j = 0; j < 8; ++j) {
        __m256 a = r[j], b = r[j + 8];
        _mm256_storeu_ps(v + j * 8,       _mm256_add_ps(a, b));
        _mm256_storeu_ps(v + (j + 8) * 8, _mm256_sub_ps(a, b));
    }
}

void chud_avx2_exl3_fwht_in(
    const float *x,
    const uint16_t *suh_f16,
    float *xh_out,
    uint32_t cols,
    uint32_t batch_m
) {
    const uint32_t n_blk = cols / 128u;
    for (uint32_t b = 0; b < batch_m; ++b) {
        const float *xb = x + (size_t)b * cols;
        float *ob = xh_out + (size_t)b * cols;
        for (uint32_t blk = 0; blk < n_blk; ++blk) {
            uint32_t k0 = blk * 128u;
            for (uint32_t i = 0; i < 128u; i += 8u) {
                __m256 xv = _mm256_loadu_ps(xb + k0 + i);
                __m256 sv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(suh_f16 + k0 + i)));
                _mm256_storeu_ps(ob + k0 + i, _mm256_mul_ps(xv, sv));
            }
            fwht128_avx2(ob + k0);
        }
    }
}

// Decode one 16x16 EXL3 tile into row-major float W[16][16] (W[r][c] = element (r, c))
static inline void exl3_decode_tile_f32(
    const uint32_t *tile,
    uint32_t ka,
    uint32_t half_rate,
    const float *lut,
    float W[16][16]
) {
    const uint32_t tile_u32  = 8u * ka + 4u * half_rate;
    const uint32_t tile_bits = 32u * tile_u32;
    const uint32_t span      = 7u * ka + 4u * half_rate + 16u;
    const uint32_t nal       = (span + 31u) / 32u;
    const uint32_t nwl       = nal + 1u;

    for (uint32_t lane = 0; lane < 32u; ++lane) {
        int bit_pos = (int)(8u * lane * ka + ka + 4u * lane * half_rate) - 16;
        if (bit_pos < 0) bit_pos += (int)tile_bits;
        const uint32_t w0 = (uint32_t)bit_pos >> 5u;
        const uint32_t sh = (uint32_t)bit_pos & 31u;

        uint32_t w[5];
        for (uint32_t i = 0; i < nwl; ++i) {
            uint32_t wi = w0 + i;
            if (wi >= tile_u32) wi -= tile_u32;
            w[i] = tile[wi];
        }
        uint32_t a[4];
        for (uint32_t i = 0; i < nal; ++i) {
            a[i] = (w[i] << sh) | ((w[i + 1u] >> 1u) >> (31u - sh));
        }

        const uint32_t r0 = (lane & 3u) * 2u;
        const uint32_t c0 = lane >> 2u;

        uint32_t st[8];
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint32_t o = j * ka + half_rate * ((j + 1u) >> 1u);
            const uint32_t q = o >> 5u;
            const uint32_t s = o & 31u;
            uint32_t v = (s <= 16u)
                ? (a[q] >> (16u - s))
                : ((a[q] << (s - 16u)) | (a[q + 1u] >> (48u - s)));
            st[j] = v & 0xffffu;
        }
        W[r0     ][c0     ] = lut[st[0]];
        W[r0 + 1u][c0     ] = lut[st[1]];
        W[r0 + 8u][c0     ] = lut[st[2]];
        W[r0 + 9u][c0     ] = lut[st[3]];
        W[r0     ][c0 + 8u] = lut[st[4]];
        W[r0 + 1u][c0 + 8u] = lut[st[5]];
        W[r0 + 8u][c0 + 8u] = lut[st[6]];
        W[r0 + 9u][c0 + 8u] = lut[st[7]];
    }
}

// Fast bm=1..4 direct-dot for K=2 (half_rate=0): zero W[16][16] staging, 1-word aligned window
static inline void exl3_dot_tile_bm_k2(
    const uint32_t *tile,
    const float *xh_b0,
    uint32_t cols,
    uint32_t bm,
    const float *lut,
    float acc[4][128],
    uint32_t co
) {
    for (uint32_t c0 = 0; c0 < 8u; ++c0) {
        float slo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float shi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t rl = 0; rl < 4u; ++rl) {
            const uint32_t lane = (c0 << 2u) | rl;
            int bp = (int)(16u * lane + 2u) - 16;
            if (bp < 0) bp += 512;
            const uint32_t w0 = (uint32_t)bp >> 5u;
            const uint32_t sh = (uint32_t)bp & 31u;
            const uint32_t w1 = (w0 + 1u) & 15u;
            const uint32_t a0 = (tile[w0] << sh) | ((tile[w1] >> 1u) >> (31u - sh));
            const float f0 = lut[(a0 >> 16u) & 0xffffu];
            const float f1 = lut[(a0 >> 14u) & 0xffffu];
            const float f2 = lut[(a0 >> 12u) & 0xffffu];
            const float f3 = lut[(a0 >> 10u) & 0xffffu];
            const float f4 = lut[(a0 >>  8u) & 0xffffu];
            const float f5 = lut[(a0 >>  6u) & 0xffffu];
            const float f6 = lut[(a0 >>  4u) & 0xffffu];
            const float f7 = lut[(a0 >>  2u) & 0xffffu];
            const uint32_t r0 = rl << 1u;
            for (uint32_t bt = 0; bt < bm; ++bt) {
                const float *xp = xh_b0 + (size_t)bt * cols;
                const float x0 = xp[r0], x1 = xp[r0 + 1u], x8 = xp[r0 + 8u], x9 = xp[r0 + 9u];
                slo[bt] += f0 * x0 + f1 * x1 + f2 * x8 + f3 * x9;
                shi[bt] += f4 * x0 + f5 * x1 + f6 * x8 + f7 * x9;
            }
        }
        for (uint32_t bt = 0; bt < bm; ++bt) {
            acc[bt][co + c0]      += slo[bt];
            acc[bt][co + c0 + 8u] += shi[bt];
        }
    }
}

// Fast bm=1..4 direct-dot for K=3 (half_rate=0): zero W[16][16] staging, 64-bit aligned window
static inline void exl3_dot_tile_bm_k3(
    const uint32_t *tile,
    const float *xh_b0,
    uint32_t cols,
    uint32_t bm,
    const float *lut,
    float acc[4][128],
    uint32_t co
) {
    for (uint32_t c0 = 0; c0 < 8u; ++c0) {
        float slo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float shi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t rl = 0; rl < 4u; ++rl) {
            const uint32_t lane = (c0 << 2u) | rl;
            int bp = (int)(24u * lane + 3u) - 16;
            if (bp < 0) bp += 768;
            const uint32_t w0 = (uint32_t)bp >> 5u;
            const uint32_t sh = (uint32_t)bp & 31u;
            uint32_t w1 = w0 + 1u; if (w1 >= 24u) w1 -= 24u;
            uint32_t w2 = w0 + 2u; if (w2 >= 24u) w2 -= 24u;
            const uint32_t a0 = (tile[w0] << sh) | ((tile[w1] >> 1u) >> (31u - sh));
            const uint32_t a1 = (tile[w1] << sh) | ((tile[w2] >> 1u) >> (31u - sh));
            const uint64_t bits = ((uint64_t)a0 << 32u) | (uint64_t)a1;
            const float f0 = lut[(uint32_t)(bits >> 48u) & 0xffffu];
            const float f1 = lut[(uint32_t)(bits >> 45u) & 0xffffu];
            const float f2 = lut[(uint32_t)(bits >> 42u) & 0xffffu];
            const float f3 = lut[(uint32_t)(bits >> 39u) & 0xffffu];
            const float f4 = lut[(uint32_t)(bits >> 36u) & 0xffffu];
            const float f5 = lut[(uint32_t)(bits >> 33u) & 0xffffu];
            const float f6 = lut[(uint32_t)(bits >> 30u) & 0xffffu];
            const float f7 = lut[(uint32_t)(bits >> 27u) & 0xffffu];
            const uint32_t r0 = rl << 1u;
            for (uint32_t bt = 0; bt < bm; ++bt) {
                const float *xp = xh_b0 + (size_t)bt * cols;
                const float x0 = xp[r0], x1 = xp[r0 + 1u], x8 = xp[r0 + 8u], x9 = xp[r0 + 9u];
                slo[bt] += f0 * x0 + f1 * x1 + f2 * x8 + f3 * x9;
                shi[bt] += f4 * x0 + f5 * x1 + f6 * x8 + f7 * x9;
            }
        }
        for (uint32_t bt = 0; bt < bm; ++bt) {
            acc[bt][co + c0]      += slo[bt];
            acc[bt][co + c0 + 8u] += shi[bt];
        }
    }
}

// AVX2 EXL3 GEMM over 128-column output blocks [nblk_start, nblk_end) with fused output WHT128 + svh/128.
// Expects xh already transformed by chud_avx2_exl3_fwht_in.
void chud_avx2_exl3_gemm_cols(
    const void *trellis_ptr,
    const float *xh,
    const uint16_t *svh_f16,
    float *Y,
    uint32_t rows,
    uint32_t cols,
    uint32_t nblk_start,
    uint32_t nblk_end,
    uint32_t batch_m,
    uint32_t ka,
    uint32_t half_rate,
    uint32_t cb_id,
    float scale,
    uint32_t accumulate
) {
    if (batch_m == 0 || nblk_start >= nblk_end) return;
    const uint32_t *trellis = (const uint32_t *)trellis_ptr;
    const float *lut = exl3_get_lut(cb_id);
    const uint32_t n_ntiles = rows >> 4u;
    const uint32_t n_ktiles = cols >> 4u;
    const uint32_t tile_u32 = 8u * ka + 4u * half_rate;
    const __m256 v_inv128_sc = _mm256_set1_ps(scale * (1.0f / 128.0f));

    for (uint32_t nblk = nblk_start; nblk < nblk_end; ++nblk) {
        const uint32_t tn0 = nblk * 8u;
        const uint32_t n0  = nblk * 128u;

        // Process batch in tiles of up to 4 tokens to keep accumulators in L1D
        for (uint32_t b0 = 0; b0 < batch_m; b0 += 4u) {
            uint32_t bm = batch_m - b0;
            if (bm > 4u) bm = 4u;

            float acc[4][128];
            memset(acc, 0, sizeof(float) * bm * 128u);

            for (uint32_t tk = 0; tk < n_ktiles; ++tk) {
                const uint32_t k0 = tk * 16u;
                const uint32_t tile_row = tk * n_ntiles + tn0;

                for (uint32_t ti = 0; ti < 8u; ++ti) {
                    const uint32_t *tptr = trellis + (size_t)(tile_row + ti) * tile_u32;
                    if (ti + 1u < 8u) {
                        _mm_prefetch((const char *)(tptr + tile_u32), _MM_HINT_T0);
                    }
                    const uint32_t co = ti * 16u;
                    if (half_rate == 0u && ka == 2u) {
                        exl3_dot_tile_bm_k2(tptr, xh + (size_t)b0 * cols + k0, cols, bm, lut, acc, co);
                    } else if (half_rate == 0u && ka == 3u) {
                        exl3_dot_tile_bm_k3(tptr, xh + (size_t)b0 * cols + k0, cols, bm, lut, acc, co);
                    } else {
                        float W[16][16];
                        exl3_decode_tile_f32(tptr, ka, half_rate, lut, W);
                        for (uint32_t bt = 0; bt < bm; ++bt) {
                            const float *xp = xh + (size_t)(b0 + bt) * cols + k0;
                            __m256 a0 = _mm256_loadu_ps(acc[bt] + co + 0u);
                            __m256 a1 = _mm256_loadu_ps(acc[bt] + co + 8u);
                            for (uint32_t r = 0; r < 16u; ++r) {
                                __m256 xv = _mm256_set1_ps(xp[r]);
                                a0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(W[r] + 0u), a0);
                                a1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(W[r] + 8u), a1);
                            }
                            _mm256_storeu_ps(acc[bt] + co + 0u, a0);
                            _mm256_storeu_ps(acc[bt] + co + 8u, a1);
                        }
                    }
                }
            }

            // Fuse output WHT128 + svh / 128.0 * scale
            for (uint32_t bt = 0; bt < bm; ++bt) {
                fwht128_avx2(acc[bt]);
                float *yp = Y + (size_t)(b0 + bt) * rows + n0;
                for (uint32_t i = 0; i < 128u; i += 8u) {
                    __m256 v  = _mm256_loadu_ps(acc[bt] + i);
                    __m256 sv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(svh_f16 + n0 + i)));
                    __m256 out = _mm256_mul_ps(_mm256_mul_ps(v, sv), v_inv128_sc);
                    if (accumulate) {
                        out = _mm256_add_ps(out, _mm256_loadu_ps(yp + i));
                    }
                    _mm256_storeu_ps(yp + i, out);
                }
            }
        }
    }
}
