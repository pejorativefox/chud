#include <immintrin.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "iq_tables.h"

// Must match Quant_Format enum values in src/quant/types.odin
enum {
    FMT_F32     = 1,
    FMT_F16     = 2,
    FMT_BF16    = 3,
    FMT_Q4_0    = 4,
    FMT_Q8_0    = 5,
    FMT_Q4_K    = 6,
    FMT_Q5_K    = 7,
    FMT_Q6_K    = 8,
    FMT_IQ4_NL  = 9,
    FMT_IQ4_XS  = 10,
    FMT_IQ3_XXS = 11,
    FMT_IQ3_S   = 12,
    FMT_IQ2_XS  = 13,
    FMT_IQ2_S   = 14,
};

static inline float fp16_to_fp32(uint16_t h) {
    return _cvtsh_ss(h);
}

static inline float bf16_to_fp32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, sizeof(float));
    return f;
}

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    s = _mm_add_ss(s, shuf);
    return _mm_cvtss_f32(s);
}

static inline __m256 load_8_i8_as_f32(const int8_t *p) {
    __m128i b8 = _mm_loadl_epi64((const __m128i *)p);
    __m256i i32 = _mm256_cvtepi8_epi32(b8);
    return _mm256_cvtepi32_ps(i32);
}

static inline __m256 load_8_u8_as_f32(const uint8_t *p) {
    __m128i b8 = _mm_loadl_epi64((const __m128i *)p);
    __m256i i32 = _mm256_cvtepu8_epi32(b8);
    return _mm256_cvtepi32_ps(i32);
}

static float dot_f32(const uint8_t *w, const float *x, uint32_t cols) {
    const float *wf = (const float *)w;
    __m256 acc = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 8 <= cols; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(wf + i), _mm256_loadu_ps(x + i), acc);
    }
    float s = hsum256_ps(acc);
    for (; i < cols; ++i) s += wf[i] * x[i];
    return s;
}

static float dot_f16(const uint8_t *w, const float *x, uint32_t cols) {
    const uint16_t *wh = (const uint16_t *)w;
    __m256 acc = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 8 <= cols; i += 8) {
        __m128i h8 = _mm_loadu_si128((const __m128i *)(wh + i));
        __m256 wf = _mm256_cvtph_ps(h8);
        acc = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x + i), acc);
    }
    float s = hsum256_ps(acc);
    for (; i < cols; ++i) s += fp16_to_fp32(wh[i]) * x[i];
    return s;
}

static float dot_bf16(const uint8_t *w, const float *x, uint32_t cols) {
    const uint16_t *wb = (const uint16_t *)w;
    __m256 acc = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 8 <= cols; i += 8) {
        __m128i b8 = _mm_loadu_si128((const __m128i *)(wb + i));
        __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b8), 16);
        __m256 wf = _mm256_castsi256_ps(u32);
        acc = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x + i), acc);
    }
    float s = hsum256_ps(acc);
    for (; i < cols; ++i) s += bf16_to_fp32(wb[i]) * x[i];
    return s;
}

static float dot_q4_0(const uint8_t *w, const float *x, uint32_t cols) {
    const uint32_t nb = cols / 32;
    const __m256 v8 = _mm256_set1_ps(8.0f);
    __m256 total = _mm256_setzero_ps();
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t *blk = w + (size_t)b * 18;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        __m256 vd = _mm256_set1_ps(fp16_to_fp32(dh));
        const uint8_t *qs = blk + 2;
        const float *xb = x + (size_t)b * 32;

        __m128i raw = _mm_loadu_si128((const __m128i *)qs);
        __m128i mask = _mm_set1_epi8(0x0F);
        __m128i lo = _mm_and_si128(raw, mask);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);

        __m256 q0 = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), v8);
        __m256 q1 = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8))), v8);
        __m256 q2 = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), v8);
        __m256 q3 = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8))), v8);

        __m256 s = _mm256_mul_ps(q0, _mm256_loadu_ps(xb + 0));
        s = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xb + 8), s);
        s = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xb + 16), s);
        s = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xb + 24), s);
        total = _mm256_fmadd_ps(vd, s, total);
    }
    return hsum256_ps(total);
}

static float dot_q8_0(const uint8_t *w, const float *x, uint32_t cols) {
    const uint32_t nb = cols / 32;
    __m256 total = _mm256_setzero_ps();
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t *blk = w + (size_t)b * 34;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        __m256 vd = _mm256_set1_ps(fp16_to_fp32(dh));
        const int8_t *qs = (const int8_t *)(blk + 2);
        const float *xb = x + (size_t)b * 32;

        __m256 s = _mm256_mul_ps(load_8_i8_as_f32(qs + 0), _mm256_loadu_ps(xb + 0));
        s = _mm256_fmadd_ps(load_8_i8_as_f32(qs + 8), _mm256_loadu_ps(xb + 8), s);
        s = _mm256_fmadd_ps(load_8_i8_as_f32(qs + 16), _mm256_loadu_ps(xb + 16), s);
        s = _mm256_fmadd_ps(load_8_i8_as_f32(qs + 24), _mm256_loadu_ps(xb + 24), s);
        total = _mm256_fmadd_ps(vd, s, total);
    }
    return hsum256_ps(total);
}

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

static float dot_q4_k(const uint8_t *w, const float *x, uint32_t cols) {
    const uint32_t nb = cols / 256;
    __m256 total = _mm256_setzero_ps();
    const __m128i mask0f = _mm_set1_epi8(0x0F);

    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t *blk = w + (size_t)b * 144;
        uint16_t dh, dminh;
        memcpy(&dh, blk, 2);
        memcpy(&dminh, blk + 2, 2);
        const float d = fp16_to_fp32(dh);
        const float dmin = fp16_to_fp32(dminh);
        const uint8_t *scales = blk + 4;
        const uint8_t *qs = blk + 16;
        const float *xb = x + (size_t)b * 256;

        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(is + 0, scales, &sc0, &m0);
            get_scale_min_k4(is + 1, scales, &sc1, &m1);
            const __m256 vd0 = _mm256_set1_ps(d * sc0);
            const __m256 vm0 = _mm256_set1_ps(-dmin * m0);
            const __m256 vd1 = _mm256_set1_ps(d * sc1);
            const __m256 vm1 = _mm256_set1_ps(-dmin * m1);

            for (int l = 0; l < 32; l += 16) {
                __m128i raw = _mm_loadu_si128((const __m128i *)(qs + l));
                __m128i lo = _mm_and_si128(raw, mask0f);
                __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);

                __m256 w0 = _mm256_fmadd_ps(vd0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), vm0);
                __m256 w1 = _mm256_fmadd_ps(vd0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8))), vm0);
                __m256 w2 = _mm256_fmadd_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), vm1);
                __m256 w3 = _mm256_fmadd_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8))), vm1);

                total = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb + j + l + 0), total);
                total = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + j + l + 8), total);
                total = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + j + 32 + l + 0), total);
                total = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + j + 32 + l + 8), total);
            }
            qs += 32;
            is += 2;
        }
    }
    return hsum256_ps(total);
}

static float dot_q5_k(const uint8_t *w, const float *x, uint32_t cols) {
    const uint32_t nb = cols / 256;
    __m256 total = _mm256_setzero_ps();

    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t *blk = w + (size_t)b * 176;
        uint16_t dh, dminh;
        memcpy(&dh, blk, 2);
        memcpy(&dminh, blk + 2, 2);
        const float d = fp16_to_fp32(dh);
        const float dmin = fp16_to_fp32(dminh);
        const uint8_t *scales = blk + 4;
        const uint8_t *qh = blk + 16;
        const uint8_t *ql = blk + 48;
        const float *xb = x + (size_t)b * 256;

        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(is + 0, scales, &sc0, &m0);
            get_scale_min_k4(is + 1, scales, &sc1, &m1);
            const float d0 = d * sc0, min0 = dmin * m0;
            const float d1 = d * sc1, min1 = dmin * m1;

            float buf0[32], buf1[32];
            for (int l = 0; l < 32; ++l) {
                buf0[l] = d0 * (float)((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - min0;
                buf1[l] = d1 * (float)((ql[l] >>  4) + ((qh[l] & u2) ? 16 : 0)) - min1;
            }
            for (int l = 0; l < 32; l += 8) {
                total = _mm256_fmadd_ps(_mm256_loadu_ps(buf0 + l), _mm256_loadu_ps(xb + j + l), total);
                total = _mm256_fmadd_ps(_mm256_loadu_ps(buf1 + l), _mm256_loadu_ps(xb + j + 32 + l), total);
            }
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    return hsum256_ps(total);
}

static float dot_q6_k(const uint8_t *w, const float *x, uint32_t cols) {
    const uint32_t nb = cols / 256;
    __m256 total = _mm256_setzero_ps();

    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t *blk = w + (size_t)b * 210;
        const uint8_t *ql = blk;
        const uint8_t *qh = blk + 128;
        const int8_t  *sc = (const int8_t *)(blk + 192);
        uint16_t dh;
        memcpy(&dh, blk + 208, 2);
        const float d = fp16_to_fp32(dh);
        const float *xb = x + (size_t)b * 256;

        for (int n = 0; n < 256; n += 128) {
            float b0[32], b1[32], b2[32], b3[32];
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t)((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t)((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                b0[l] = d * sc[is + 0] * q1;
                b1[l] = d * sc[is + 2] * q2;
                b2[l] = d * sc[is + 4] * q3;
                b3[l] = d * sc[is + 6] * q4;
            }
            for (int l = 0; l < 32; l += 8) {
                total = _mm256_fmadd_ps(_mm256_loadu_ps(b0 + l), _mm256_loadu_ps(xb + n +  0 + l), total);
                total = _mm256_fmadd_ps(_mm256_loadu_ps(b1 + l), _mm256_loadu_ps(xb + n + 32 + l), total);
                total = _mm256_fmadd_ps(_mm256_loadu_ps(b2 + l), _mm256_loadu_ps(xb + n + 64 + l), total);
                total = _mm256_fmadd_ps(_mm256_loadu_ps(b3 + l), _mm256_loadu_ps(xb + n + 96 + l), total);
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
    return hsum256_ps(total);
}

static float dot_iq4_nl(const uint8_t *w, const float *x, uint32_t cols) {
    const uint32_t nb = cols / 32;
    const __m128i lut = _mm_loadu_si128((const __m128i *)KVALUES_IQ4NL);
    const __m128i mask = _mm_set1_epi8(0x0F);
    __m256 total = _mm256_setzero_ps();

    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t *blk = w + (size_t)b * 18;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        __m256 vd = _mm256_set1_ps(fp16_to_fp32(dh));
        const float *xb = x + (size_t)b * 32;

        __m128i raw = _mm_loadu_si128((const __m128i *)(blk + 2));
        __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask));
        __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask));

        __m256 s = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), _mm256_loadu_ps(xb + 0));
        s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), _mm256_loadu_ps(xb + 8), s);
        s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), _mm256_loadu_ps(xb + 16), s);
        s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), _mm256_loadu_ps(xb + 24), s);
        total = _mm256_fmadd_ps(vd, s, total);
    }
    return hsum256_ps(total);
}

static float dot_iq4_xs(const uint8_t *w, const float *x, uint32_t cols) {
    const uint32_t nb = cols / 256;
    const __m128i lut = _mm_loadu_si128((const __m128i *)KVALUES_IQ4NL);
    const __m128i mask = _mm_set1_epi8(0x0F);
    __m256 total = _mm256_setzero_ps();

    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t *blk = w + (size_t)b * 136;
        uint16_t dh, scales_h;
        memcpy(&dh, blk, 2);
        memcpy(&scales_h, blk + 2, 2);
        const float d = fp16_to_fp32(dh);
        const uint8_t *scales_l = blk + 4;
        const uint8_t *qs = blk + 8;
        const float *xb = x + (size_t)b * 256;

        for (int ib = 0; ib < 8; ++ib) {
            int ls = ((scales_l[ib / 2] >> (4 * (ib & 1))) & 0xF) | (((scales_h >> (2 * ib)) & 3) << 4);
            __m256 vdl = _mm256_set1_ps(d * (float)(ls - 32));
            __m128i raw = _mm_loadu_si128((const __m128i *)(qs + 16 * ib));
            __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask));
            __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask));
            const float *xsub = xb + 32 * ib;

            __m256 s = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), _mm256_loadu_ps(xsub + 0));
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), _mm256_loadu_ps(xsub + 8), s);
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), _mm256_loadu_ps(xsub + 16), s);
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), _mm256_loadu_ps(xsub + 24), s);
            total = _mm256_fmadd_ps(vdl, s, total);
        }
    }
    return hsum256_ps(total);
}

static float SIGN_MASKS_F32[256][8] __attribute__((aligned(32)));
static int8_t SIGN_I8[256][8] __attribute__((aligned(32)));
static int8_t KSIGNS_IQ2XS_I8[128][8] __attribute__((aligned(32)));
// IQ2_XS / IQ2_S packed 4-bit scale pair -> int16 {1 + 2*lo (x8), 1 + 2*hi (x8)}: one load per 32 weights
static int16_t IQ2_SC16_LUT[256][16] __attribute__((aligned(32)));

__attribute__((constructor))
static void init_sign_masks(void) {
    for (int s = 0; s < 256; ++s) {
        for (int i = 0; i < 8; ++i) {
            IQ2_SC16_LUT[s][i]     = (int16_t)(1 + 2 * (s & 0xF));
            IQ2_SC16_LUT[s][8 + i] = (int16_t)(1 + 2 * (s >> 4));
        }
    }
    uint32_t *u = (uint32_t *)SIGN_MASKS_F32;
    for (int s = 0; s < 256; ++s) {
        for (int b = 0; b < 8; ++b) {
            u[s * 8 + b] = ((s >> b) & 1) ? 0x80000000u : 0u;
            SIGN_I8[s][b] = ((s >> b) & 1) ? (int8_t)-1 : (int8_t)1;
        }
    }
    for (int k = 0; k < 128; ++k) {
        uint8_t s = KSIGNS_IQ2XS[k];
        for (int b = 0; b < 8; ++b) {
            KSIGNS_IQ2XS_I8[k][b] = SIGN_I8[s][b];
        }
    }
}

static inline __m256 apply_8_signs(__m256 vals, uint8_t signs) {
    return _mm256_xor_ps(vals, _mm256_load_ps(SIGN_MASKS_F32[signs]));
}

static inline __m256 load_iq_u8x8_u64(const uint64_t *p, uint8_t signs) {
    __m128i v8 = _mm_loadl_epi64((const __m128i *)p);
    __m256 gf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v8));
    return apply_8_signs(gf, signs);
}

static inline __m256 load_iq_u8x8_2x32(const uint32_t *p0, const uint32_t *p1, uint8_t signs) {
    __m128i lo = _mm_loadu_si32(p0);
    __m128i hi = _mm_loadu_si32(p1);
    __m128i v8 = _mm_unpacklo_epi32(lo, hi);
    __m256 gf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v8));
    return apply_8_signs(gf, signs);
}

static float dot_iq3_xxs(const uint8_t *w, const float *x, uint32_t cols) {
    const uint32_t nb = cols / 256;
    __m256 tot0 = _mm256_setzero_ps();
    __m256 tot1 = _mm256_setzero_ps();

    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t *blk = w + (size_t)b * 98;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        const float d = fp16_to_fp32(dh);
        const uint8_t *qs = blk + 2;
        const uint8_t *sas = blk + 66;
        const float *xb = x + (size_t)b * 256;

        for (int ib32 = 0; ib32 < 8; ++ib32) {
            uint32_t aux32;
            memcpy(&aux32, sas + 4 * ib32, 4);
            __m256 vdb = _mm256_set1_ps(d * (0.5f + (float)(aux32 >> 28)) * 0.5f);
            const float *xp = xb + 32 * ib32;
            __m256 g0 = load_iq_u8x8_2x32(&IQ3XXS_GRID[qs[0]], &IQ3XXS_GRID[qs[1]], KSIGNS_IQ2XS[(aux32 >>  0) & 127]);
            __m256 g1 = load_iq_u8x8_2x32(&IQ3XXS_GRID[qs[2]], &IQ3XXS_GRID[qs[3]], KSIGNS_IQ2XS[(aux32 >>  7) & 127]);
            __m256 g2 = load_iq_u8x8_2x32(&IQ3XXS_GRID[qs[4]], &IQ3XXS_GRID[qs[5]], KSIGNS_IQ2XS[(aux32 >> 14) & 127]);
            __m256 g3 = load_iq_u8x8_2x32(&IQ3XXS_GRID[qs[6]], &IQ3XXS_GRID[qs[7]], KSIGNS_IQ2XS[(aux32 >> 21) & 127]);
            __m256 s0 = _mm256_fmadd_ps(g0, _mm256_loadu_ps(xp +  0), _mm256_mul_ps(g1, _mm256_loadu_ps(xp +  8)));
            __m256 s1 = _mm256_fmadd_ps(g2, _mm256_loadu_ps(xp + 16), _mm256_mul_ps(g3, _mm256_loadu_ps(xp + 24)));
            tot0 = _mm256_fmadd_ps(vdb, s0, tot0);
            tot1 = _mm256_fmadd_ps(vdb, s1, tot1);
            qs += 8;
        }
    }
    return hsum256_ps(_mm256_add_ps(tot0, tot1));
}

static float dot_iq3_s(const uint8_t *w, const float *x, uint32_t cols) {
    const uint32_t nb = cols / 256;
    __m256 tot0 = _mm256_setzero_ps();
    __m256 tot1 = _mm256_setzero_ps();

    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t *blk = w + (size_t)b * 110;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        const float d = fp16_to_fp32(dh);
        const uint8_t *qs = blk + 2;
        const uint8_t *qh = blk + 66;
        const uint8_t *signs = blk + 74;
        const uint8_t *scales = blk + 106;
        const float *xb = x + (size_t)b * 256;

        for (int ib32 = 0; ib32 < 8; ib32 += 2) {
            const float db[2] = {
                d * (float)(1 + 2 * (scales[ib32 / 2] & 0xF)),
                d * (float)(1 + 2 * (scales[ib32 / 2] >>  4)),
            };
            for (int half = 0; half < 2; ++half) {
                __m256 vdb = _mm256_set1_ps(db[half]);
                uint32_t qhb = qh[ib32 + half];
                const float *xp = xb + 32 * (ib32 + half);
                __m256 g0 = load_iq_u8x8_2x32(&IQ3S_GRID[qs[0] | ((qhb << 8) & 256u)], &IQ3S_GRID[qs[1] | ((qhb << 7) & 256u)], signs[0]);
                __m256 g1 = load_iq_u8x8_2x32(&IQ3S_GRID[qs[2] | ((qhb << 6) & 256u)], &IQ3S_GRID[qs[3] | ((qhb << 5) & 256u)], signs[1]);
                __m256 g2 = load_iq_u8x8_2x32(&IQ3S_GRID[qs[4] | ((qhb << 4) & 256u)], &IQ3S_GRID[qs[5] | ((qhb << 3) & 256u)], signs[2]);
                __m256 g3 = load_iq_u8x8_2x32(&IQ3S_GRID[qs[6] | ((qhb << 2) & 256u)], &IQ3S_GRID[qs[7] | ((qhb << 1) & 256u)], signs[3]);
                __m256 s0 = _mm256_fmadd_ps(g0, _mm256_loadu_ps(xp +  0), _mm256_mul_ps(g1, _mm256_loadu_ps(xp +  8)));
                __m256 s1 = _mm256_fmadd_ps(g2, _mm256_loadu_ps(xp + 16), _mm256_mul_ps(g3, _mm256_loadu_ps(xp + 24)));
                tot0 = _mm256_fmadd_ps(vdb, s0, tot0);
                tot1 = _mm256_fmadd_ps(vdb, s1, tot1);
                qs += 8;
                signs += 4;
            }
        }
    }
    return hsum256_ps(_mm256_add_ps(tot0, tot1));
}

static float dot_iq2_xs(const uint8_t *w, const float *x, uint32_t cols) {
    const uint32_t nb = cols / 256;
    __m256 tot0 = _mm256_setzero_ps();
    __m256 tot1 = _mm256_setzero_ps();

    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t *blk = w + (size_t)b * 74;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        const float d = fp16_to_fp32(dh) * 0.25f;
        const uint16_t *qs = (const uint16_t *)(blk + 2);
        const uint8_t *scales = blk + 66;
        const float *xb = x + (size_t)b * 256;

        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const float *xp = xb + 32 * ib32;
            uint8_t sc = scales[ib32];
            __m256 vdb0 = _mm256_set1_ps(d * (0.5f + (float)(sc & 0xF)));
            __m256 vdb1 = _mm256_set1_ps(d * (0.5f + (float)(sc >>  4)));
            uint16_t q0 = qs[4 * ib32 + 0], q1 = qs[4 * ib32 + 1];
            uint16_t q2 = qs[4 * ib32 + 2], q3 = qs[4 * ib32 + 3];
            __m256 g0 = load_iq_u8x8_u64(&IQ2XS_GRID[q0 & 511], KSIGNS_IQ2XS[q0 >> 9]);
            __m256 g1 = load_iq_u8x8_u64(&IQ2XS_GRID[q1 & 511], KSIGNS_IQ2XS[q1 >> 9]);
            __m256 g2 = load_iq_u8x8_u64(&IQ2XS_GRID[q2 & 511], KSIGNS_IQ2XS[q2 >> 9]);
            __m256 g3 = load_iq_u8x8_u64(&IQ2XS_GRID[q3 & 511], KSIGNS_IQ2XS[q3 >> 9]);
            __m256 s0 = _mm256_fmadd_ps(g0, _mm256_loadu_ps(xp +  0), _mm256_mul_ps(g1, _mm256_loadu_ps(xp +  8)));
            __m256 s1 = _mm256_fmadd_ps(g2, _mm256_loadu_ps(xp + 16), _mm256_mul_ps(g3, _mm256_loadu_ps(xp + 24)));
            tot0 = _mm256_fmadd_ps(vdb0, s0, tot0);
            tot1 = _mm256_fmadd_ps(vdb1, s1, tot1);
        }
    }
    return hsum256_ps(_mm256_add_ps(tot0, tot1));
}

static float dot_iq2_s(const uint8_t *w, const float *x, uint32_t cols) {
    const uint32_t nb = cols / 256;
    __m256 tot0 = _mm256_setzero_ps();
    __m256 tot1 = _mm256_setzero_ps();

    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t *blk = w + (size_t)b * 82;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        const float d = fp16_to_fp32(dh) * 0.25f;
        const uint8_t *qs = blk + 2;
        const uint8_t *signs = blk + 34;
        const uint8_t *qh = blk + 66;
        const uint8_t *scales = blk + 74;
        const float *xb = x + (size_t)b * 256;

        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const float *xp = xb + 32 * ib32;
            uint8_t sc = scales[ib32];
            __m256 vdb0 = _mm256_set1_ps(d * (0.5f + (float)(sc & 0xF)));
            __m256 vdb1 = _mm256_set1_ps(d * (0.5f + (float)(sc >>  4)));
            uint32_t qhb = qh[ib32];
            __m256 g0 = load_iq_u8x8_u64(&IQ2S_GRID[qs[0] | ((qhb << 8) & 0x300u)], signs[0]);
            __m256 g1 = load_iq_u8x8_u64(&IQ2S_GRID[qs[1] | ((qhb << 6) & 0x300u)], signs[1]);
            __m256 g2 = load_iq_u8x8_u64(&IQ2S_GRID[qs[2] | ((qhb << 4) & 0x300u)], signs[2]);
            __m256 g3 = load_iq_u8x8_u64(&IQ2S_GRID[qs[3] | ((qhb << 2) & 0x300u)], signs[3]);
            __m256 s0 = _mm256_fmadd_ps(g0, _mm256_loadu_ps(xp +  0), _mm256_mul_ps(g1, _mm256_loadu_ps(xp +  8)));
            __m256 s1 = _mm256_fmadd_ps(g2, _mm256_loadu_ps(xp + 16), _mm256_mul_ps(g3, _mm256_loadu_ps(xp + 24)));
            tot0 = _mm256_fmadd_ps(vdb0, s0, tot0);
            tot1 = _mm256_fmadd_ps(vdb1, s1, tot1);
            qs += 4;
            signs += 4;
        }
    }
    return hsum256_ps(_mm256_add_ps(tot0, tot1));
}

static size_t format_row_bytes(uint32_t fmt, uint32_t cols) {
    switch (fmt) {
        case FMT_F32:     return (size_t)cols * 4;
        case FMT_F16:     return (size_t)cols * 2;
        case FMT_BF16:    return (size_t)cols * 2;
        case FMT_Q4_0:    return (size_t)(cols / 32) * 18;
        case FMT_Q8_0:    return (size_t)(cols / 32) * 34;
        case FMT_Q4_K:    return (size_t)(cols / 256) * 144;
        case FMT_Q5_K:    return (size_t)(cols / 256) * 176;
        case FMT_Q6_K:    return (size_t)(cols / 256) * 210;
        case FMT_IQ4_NL:  return (size_t)(cols / 32) * 18;
        case FMT_IQ4_XS:  return (size_t)(cols / 256) * 136;
        case FMT_IQ3_XXS: return (size_t)(cols / 256) * 98;
        case FMT_IQ3_S:   return (size_t)(cols / 256) * 110;
        case FMT_IQ2_XS:  return (size_t)(cols / 256) * 74;
        case FMT_IQ2_S:   return (size_t)(cols / 256) * 82;
        default:          return 0;
    }
}

void chud_avx2_gemv_rows(
    uint32_t format_id,
    const void *w_base,
    const float *x,
    float *y,
    uint32_t row_start,
    uint32_t row_end,
    uint32_t cols,
    float scale,
    uint32_t accumulate
) {
    const uint8_t *base = (const uint8_t *)w_base;
    const size_t stride = format_row_bytes(format_id, cols);

    for (uint32_t r = row_start; r < row_end; ++r) {
        const uint8_t *row_ptr = base + (size_t)r * stride;
        float v = 0.0f;
        switch (format_id) {
            case FMT_F32:     v = dot_f32(row_ptr, x, cols); break;
            case FMT_F16:     v = dot_f16(row_ptr, x, cols); break;
            case FMT_BF16:    v = dot_bf16(row_ptr, x, cols); break;
            case FMT_Q4_0:    v = dot_q4_0(row_ptr, x, cols); break;
            case FMT_Q8_0:    v = dot_q8_0(row_ptr, x, cols); break;
            case FMT_Q4_K:    v = dot_q4_k(row_ptr, x, cols); break;
            case FMT_Q5_K:    v = dot_q5_k(row_ptr, x, cols); break;
            case FMT_Q6_K:    v = dot_q6_k(row_ptr, x, cols); break;
            case FMT_IQ4_NL:  v = dot_iq4_nl(row_ptr, x, cols); break;
            case FMT_IQ4_XS:  v = dot_iq4_xs(row_ptr, x, cols); break;
            case FMT_IQ3_XXS: v = dot_iq3_xxs(row_ptr, x, cols); break;
            case FMT_IQ3_S:   v = dot_iq3_s(row_ptr, x, cols); break;
            case FMT_IQ2_XS:  v = dot_iq2_xs(row_ptr, x, cols); break;
            case FMT_IQ2_S:   v = dot_iq2_s(row_ptr, x, cols); break;
        }
        v *= scale;
        if (accumulate) {
            y[r] += v;
        } else {
            y[r] = v;
        }
    }
}

void chud_avx2_dequant_row_iq4_nl(const void *src, float *dst, uint32_t cols) {
    const uint8_t *w = (const uint8_t *)src;
    const uint32_t nb = cols / 32;
    const __m128i lut = _mm_loadu_si128((const __m128i *)KVALUES_IQ4NL);
    const __m128i mask = _mm_set1_epi8(0x0F);

    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t *blk = w + (size_t)b * 18;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        __m256 vd = _mm256_set1_ps(fp16_to_fp32(dh));
        __m128i raw = _mm_loadu_si128((const __m128i *)(blk + 2));
        __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask));
        __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask));

        _mm256_storeu_ps(dst + b * 32 +  0, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo))));
        _mm256_storeu_ps(dst + b * 32 +  8, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)))));
        _mm256_storeu_ps(dst + b * 32 + 16, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi))));
        _mm256_storeu_ps(dst + b * 32 + 24, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)))));
    }
}

static void dequant_row_avx2(uint32_t fmt, const uint8_t *w, float *dst, uint32_t cols) {
    switch (fmt) {
        case FMT_F32:
            memcpy(dst, w, (size_t)cols * 4);
            return;
        case FMT_Q4_K: {
            const uint32_t nb = cols / 256;
            const __m128i mask0f = _mm_set1_epi8(0x0F);
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t *blk = w + (size_t)b * 144;
                uint16_t dh, dminh;
                memcpy(&dh, blk, 2); memcpy(&dminh, blk + 2, 2);
                const float d = fp16_to_fp32(dh), dmin = fp16_to_fp32(dminh);
                const uint8_t *scales = blk + 4;
                const uint8_t *qs = blk + 16;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc0, m0, sc1, m1;
                    get_scale_min_k4(is + 0, scales, &sc0, &m0);
                    get_scale_min_k4(is + 1, scales, &sc1, &m1);
                    const __m256 vd0 = _mm256_set1_ps(d * sc0), vm0 = _mm256_set1_ps(-dmin * m0);
                    const __m256 vd1 = _mm256_set1_ps(d * sc1), vm1 = _mm256_set1_ps(-dmin * m1);
                    for (int l = 0; l < 32; l += 16) {
                        __m128i raw = _mm_loadu_si128((const __m128i *)(qs + l));
                        __m128i lo = _mm_and_si128(raw, mask0f);
                        __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
                        _mm256_storeu_ps(dst + b*256 + j + l +  0, _mm256_fmadd_ps(vd0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), vm0));
                        _mm256_storeu_ps(dst + b*256 + j + l +  8, _mm256_fmadd_ps(vd0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8))), vm0));
                        _mm256_storeu_ps(dst + b*256 + j + 32 + l + 0, _mm256_fmadd_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), vm1));
                        _mm256_storeu_ps(dst + b*256 + j + 32 + l + 8, _mm256_fmadd_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8))), vm1));
                    }
                    qs += 32; is += 2;
                }
            }
            return;
        }
        case FMT_IQ4_XS: {
            const uint32_t nb = cols / 256;
            const __m128i lut = _mm_loadu_si128((const __m128i *)KVALUES_IQ4NL);
            const __m128i mask = _mm_set1_epi8(0x0F);
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t *blk = w + (size_t)b * 136;
                uint16_t dh, scales_h;
                memcpy(&dh, blk, 2); memcpy(&scales_h, blk + 2, 2);
                const float d = fp16_to_fp32(dh);
                const uint8_t *scales_l = blk + 4, *qs = blk + 8;
                for (int ib = 0; ib < 8; ++ib) {
                    int ls = ((scales_l[ib / 2] >> (4 * (ib & 1))) & 0xF) | (((scales_h >> (2 * ib)) & 3) << 4);
                    __m256 vdl = _mm256_set1_ps(d * (float)(ls - 32));
                    __m128i raw = _mm_loadu_si128((const __m128i *)(qs + 16 * ib));
                    __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask));
                    __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask));
                    float *out = dst + b*256 + 32*ib;
                    _mm256_storeu_ps(out +  0, _mm256_mul_ps(vdl, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo))));
                    _mm256_storeu_ps(out +  8, _mm256_mul_ps(vdl, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)))));
                    _mm256_storeu_ps(out + 16, _mm256_mul_ps(vdl, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi))));
                    _mm256_storeu_ps(out + 24, _mm256_mul_ps(vdl, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)))));
                }
            }
            return;
        }
        case FMT_IQ3_XXS: {
            const uint32_t nb = cols / 256;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t *blk = w + (size_t)b * 98;
                uint16_t dh; memcpy(&dh, blk, 2);
                const float d = fp16_to_fp32(dh);
                const uint8_t *qs = blk + 2, *sas = blk + 66;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    uint32_t aux32; memcpy(&aux32, sas + 4 * ib32, 4);
                    __m256 vdb = _mm256_set1_ps(d * (0.5f + (float)(aux32 >> 28)) * 0.5f);
                    for (int l = 0; l < 4; ++l) {
                        uint8_t signs = KSIGNS_IQ2XS[(aux32 >> (7 * l)) & 127];
                        uint64_t g64 = (uint64_t)IQ3XXS_GRID[qs[2*l]] | ((uint64_t)IQ3XXS_GRID[qs[2*l+1]] << 32);
                        __m256 gf = apply_8_signs(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)g64))), signs);
                        _mm256_storeu_ps(dst + b*256 + 32*ib32 + 8*l, _mm256_mul_ps(vdb, gf));
                    }
                    qs += 8;
                }
            }
            return;
        }
        case FMT_IQ3_S: {
            const uint32_t nb = cols / 256;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t *blk = w + (size_t)b * 110;
                uint16_t dh; memcpy(&dh, blk, 2);
                const float d = fp16_to_fp32(dh);
                const uint8_t *qs = blk + 2, *qh = blk + 66, *signs = blk + 74, *scales = blk + 106;
                for (int ib32 = 0; ib32 < 8; ib32 += 2) {
                    const float db[2] = { d * (float)(1 + 2*(scales[ib32/2] & 0xF)), d * (float)(1 + 2*(scales[ib32/2] >> 4)) };
                    for (int half = 0; half < 2; ++half) {
                        __m256 vdb = _mm256_set1_ps(db[half]);
                        uint8_t qhb = qh[ib32 + half];
                        for (int l = 0; l < 4; ++l) {
                            uint32_t i1 = qs[2*l]   | (((uint32_t)qhb << (8 - 2*l)) & 256u);
                            uint32_t i2 = qs[2*l+1] | (((uint32_t)qhb << (7 - 2*l)) & 256u);
                            uint64_t g64 = (uint64_t)IQ3S_GRID[i1] | ((uint64_t)IQ3S_GRID[i2] << 32);
                            __m256 gf = apply_8_signs(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)g64))), signs[l]);
                            _mm256_storeu_ps(dst + b*256 + 32*(ib32+half) + 8*l, _mm256_mul_ps(vdb, gf));
                        }
                        qs += 8; signs += 4;
                    }
                }
            }
            return;
        }
        case FMT_IQ2_XS: {
            const uint32_t nb = cols / 256;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t *blk = w + (size_t)b * 74;
                uint16_t dh; memcpy(&dh, blk, 2);
                const float d = fp16_to_fp32(dh);
                const uint16_t *qs = (const uint16_t *)(blk + 2);
                const uint8_t *scales = blk + 66;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const float db[2] = { d * (0.5f + (float)(scales[ib32] & 0xF)) * 0.25f, d * (0.5f + (float)(scales[ib32] >> 4)) * 0.25f };
                    for (int l = 0; l < 4; ++l) {
                        uint16_t qv = qs[4*ib32 + l];
                        uint64_t g64 = IQ2XS_GRID[qv & 511];
                        uint8_t signs = KSIGNS_IQ2XS[qv >> 9];
                        __m256 gf = apply_8_signs(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)g64))), signs);
                        _mm256_storeu_ps(dst + b*256 + 32*ib32 + 8*l, _mm256_mul_ps(_mm256_set1_ps(db[l/2]), gf));
                    }
                }
            }
            return;
        }
        case FMT_IQ2_S: {
            const uint32_t nb = cols / 256;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t *blk = w + (size_t)b * 82;
                uint16_t dh; memcpy(&dh, blk, 2);
                const float d = fp16_to_fp32(dh);
                const uint8_t *qs = blk + 2, *signs = blk + 34, *qh = blk + 66, *scales = blk + 74;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const float db[2] = { d * (0.5f + (float)(scales[ib32] & 0xF)) * 0.25f, d * (0.5f + (float)(scales[ib32] >> 4)) * 0.25f };
                    for (int l = 0; l < 4; ++l) {
                        uint32_t idx = qs[l] | (((uint32_t)qh[ib32] << (8 - 2*l)) & 0x300u);
                        uint64_t g64 = IQ2S_GRID[idx];
                        __m256 gf = apply_8_signs(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)g64))), signs[l]);
                        _mm256_storeu_ps(dst + b*256 + 32*ib32 + 8*l, _mm256_mul_ps(_mm256_set1_ps(db[l/2]), gf));
                    }
                    qs += 4; signs += 4;
                }
            }
            return;
        }
        default:
            memset(dst, 0, (size_t)cols * 4);
            return;
    }
}

#define DEF_IQ2_XS_M(M) \
static void dot_iq2_xs_m##M(const uint8_t *w, const float *X, uint32_t cols, float *out) { \
    const uint32_t nb = cols / 256; \
    __m256 tot[M]; \
    for (int t = 0; t < M; ++t) tot[t] = _mm256_setzero_ps(); \
    for (uint32_t b = 0; b < nb; ++b) { \
        const uint8_t *blk = w + (size_t)b * 74; \
        uint16_t dh; memcpy(&dh, blk, 2); \
        const float d = fp16_to_fp32(dh) * 0.25f; \
        const uint16_t *qs = (const uint16_t *)(blk + 2); \
        const uint8_t *scales = blk + 66; \
        for (int ib32 = 0; ib32 < 8; ++ib32) { \
            uint8_t sc = scales[ib32]; \
            __m256 vdb0 = _mm256_set1_ps(d * (0.5f + (float)(sc & 0xF))); \
            __m256 vdb1 = _mm256_set1_ps(d * (0.5f + (float)(sc >>  4))); \
            uint16_t q0 = qs[4*ib32+0], q1 = qs[4*ib32+1], q2 = qs[4*ib32+2], q3 = qs[4*ib32+3]; \
            __m256 g0 = load_iq_u8x8_u64(&IQ2XS_GRID[q0 & 511], KSIGNS_IQ2XS[q0 >> 9]); \
            __m256 g1 = load_iq_u8x8_u64(&IQ2XS_GRID[q1 & 511], KSIGNS_IQ2XS[q1 >> 9]); \
            __m256 g2 = load_iq_u8x8_u64(&IQ2XS_GRID[q2 & 511], KSIGNS_IQ2XS[q2 >> 9]); \
            __m256 g3 = load_iq_u8x8_u64(&IQ2XS_GRID[q3 & 511], KSIGNS_IQ2XS[q3 >> 9]); \
            const size_t xoff = (size_t)b * 256 + 32 * ib32; \
            for (int t = 0; t < M; ++t) { \
                const float *xp = X + (size_t)t * cols + xoff; \
                __m256 s0 = _mm256_fmadd_ps(g0, _mm256_loadu_ps(xp +  0), _mm256_mul_ps(g1, _mm256_loadu_ps(xp +  8))); \
                __m256 s1 = _mm256_fmadd_ps(g2, _mm256_loadu_ps(xp + 16), _mm256_mul_ps(g3, _mm256_loadu_ps(xp + 24))); \
                tot[t] = _mm256_fmadd_ps(vdb0, s0, _mm256_fmadd_ps(vdb1, s1, tot[t])); \
            } \
        } \
    } \
    for (int t = 0; t < M; ++t) out[t] = hsum256_ps(tot[t]); \
}

#define DEF_IQ2_S_M(M) \
static void dot_iq2_s_m##M(const uint8_t *w, const float *X, uint32_t cols, float *out) { \
    const uint32_t nb = cols / 256; \
    __m256 tot[M]; \
    for (int t = 0; t < M; ++t) tot[t] = _mm256_setzero_ps(); \
    for (uint32_t b = 0; b < nb; ++b) { \
        const uint8_t *blk = w + (size_t)b * 82; \
        uint16_t dh; memcpy(&dh, blk, 2); \
        const float d = fp16_to_fp32(dh) * 0.25f; \
        const uint8_t *qs = blk + 2, *signs = blk + 34, *qh = blk + 66, *scales = blk + 74; \
        for (int ib32 = 0; ib32 < 8; ++ib32) { \
            uint8_t sc = scales[ib32]; \
            __m256 vdb0 = _mm256_set1_ps(d * (0.5f + (float)(sc & 0xF))); \
            __m256 vdb1 = _mm256_set1_ps(d * (0.5f + (float)(sc >>  4))); \
            uint32_t qhb = qh[ib32]; \
            __m256 g0 = load_iq_u8x8_u64(&IQ2S_GRID[qs[0] | ((qhb << 8) & 0x300u)], signs[0]); \
            __m256 g1 = load_iq_u8x8_u64(&IQ2S_GRID[qs[1] | ((qhb << 6) & 0x300u)], signs[1]); \
            __m256 g2 = load_iq_u8x8_u64(&IQ2S_GRID[qs[2] | ((qhb << 4) & 0x300u)], signs[2]); \
            __m256 g3 = load_iq_u8x8_u64(&IQ2S_GRID[qs[3] | ((qhb << 2) & 0x300u)], signs[3]); \
            const size_t xoff = (size_t)b * 256 + 32 * ib32; \
            for (int t = 0; t < M; ++t) { \
                const float *xp = X + (size_t)t * cols + xoff; \
                __m256 s0 = _mm256_fmadd_ps(g0, _mm256_loadu_ps(xp +  0), _mm256_mul_ps(g1, _mm256_loadu_ps(xp +  8))); \
                __m256 s1 = _mm256_fmadd_ps(g2, _mm256_loadu_ps(xp + 16), _mm256_mul_ps(g3, _mm256_loadu_ps(xp + 24))); \
                tot[t] = _mm256_fmadd_ps(vdb0, s0, _mm256_fmadd_ps(vdb1, s1, tot[t])); \
            } \
            qs += 4; signs += 4; \
        } \
    } \
    for (int t = 0; t < M; ++t) out[t] = hsum256_ps(tot[t]); \
}

#define DEF_IQ3_XXS_M(M) \
static void dot_iq3_xxs_m##M(const uint8_t *w, const float *X, uint32_t cols, float *out) { \
    const uint32_t nb = cols / 256; \
    __m256 tot[M]; \
    for (int t = 0; t < M; ++t) tot[t] = _mm256_setzero_ps(); \
    for (uint32_t b = 0; b < nb; ++b) { \
        const uint8_t *blk = w + (size_t)b * 98; \
        uint16_t dh; memcpy(&dh, blk, 2); \
        const float d = fp16_to_fp32(dh); \
        const uint8_t *qs = blk + 2, *sas = blk + 66; \
        for (int ib32 = 0; ib32 < 8; ++ib32) { \
            uint32_t aux32; memcpy(&aux32, sas + 4 * ib32, 4); \
            __m256 vdb = _mm256_set1_ps(d * (0.5f + (float)(aux32 >> 28)) * 0.5f); \
            __m256 g0 = load_iq_u8x8_2x32(&IQ3XXS_GRID[qs[0]], &IQ3XXS_GRID[qs[1]], KSIGNS_IQ2XS[(aux32 >>  0) & 127]); \
            __m256 g1 = load_iq_u8x8_2x32(&IQ3XXS_GRID[qs[2]], &IQ3XXS_GRID[qs[3]], KSIGNS_IQ2XS[(aux32 >>  7) & 127]); \
            __m256 g2 = load_iq_u8x8_2x32(&IQ3XXS_GRID[qs[4]], &IQ3XXS_GRID[qs[5]], KSIGNS_IQ2XS[(aux32 >> 14) & 127]); \
            __m256 g3 = load_iq_u8x8_2x32(&IQ3XXS_GRID[qs[6]], &IQ3XXS_GRID[qs[7]], KSIGNS_IQ2XS[(aux32 >> 21) & 127]); \
            const size_t xoff = (size_t)b * 256 + 32 * ib32; \
            for (int t = 0; t < M; ++t) { \
                const float *xp = X + (size_t)t * cols + xoff; \
                __m256 s0 = _mm256_fmadd_ps(g0, _mm256_loadu_ps(xp +  0), _mm256_mul_ps(g1, _mm256_loadu_ps(xp +  8))); \
                __m256 s1 = _mm256_fmadd_ps(g2, _mm256_loadu_ps(xp + 16), _mm256_mul_ps(g3, _mm256_loadu_ps(xp + 24))); \
                tot[t] = _mm256_fmadd_ps(vdb, _mm256_add_ps(s0, s1), tot[t]); \
            } \
            qs += 8; \
        } \
    } \
    for (int t = 0; t < M; ++t) out[t] = hsum256_ps(tot[t]); \
}

#define DEF_IQ3_S_M(M) \
static void dot_iq3_s_m##M(const uint8_t *w, const float *X, uint32_t cols, float *out) { \
    const uint32_t nb = cols / 256; \
    __m256 tot[M]; \
    for (int t = 0; t < M; ++t) tot[t] = _mm256_setzero_ps(); \
    for (uint32_t b = 0; b < nb; ++b) { \
        const uint8_t *blk = w + (size_t)b * 110; \
        uint16_t dh; memcpy(&dh, blk, 2); \
        const float d = fp16_to_fp32(dh); \
        const uint8_t *qs = blk + 2, *qh = blk + 66, *signs = blk + 74, *scales = blk + 106; \
        for (int ib32 = 0; ib32 < 8; ib32 += 2) { \
            const float db[2] = { d * (float)(1 + 2*(scales[ib32/2] & 0xF)), d * (float)(1 + 2*(scales[ib32/2] >> 4)) }; \
            for (int half = 0; half < 2; ++half) { \
                __m256 vdb = _mm256_set1_ps(db[half]); \
                uint32_t qhb = qh[ib32 + half]; \
                __m256 g0 = load_iq_u8x8_2x32(&IQ3S_GRID[qs[0] | ((qhb << 8) & 256u)], &IQ3S_GRID[qs[1] | ((qhb << 7) & 256u)], signs[0]); \
                __m256 g1 = load_iq_u8x8_2x32(&IQ3S_GRID[qs[2] | ((qhb << 6) & 256u)], &IQ3S_GRID[qs[3] | ((qhb << 5) & 256u)], signs[1]); \
                __m256 g2 = load_iq_u8x8_2x32(&IQ3S_GRID[qs[4] | ((qhb << 4) & 256u)], &IQ3S_GRID[qs[5] | ((qhb << 3) & 256u)], signs[2]); \
                __m256 g3 = load_iq_u8x8_2x32(&IQ3S_GRID[qs[6] | ((qhb << 2) & 256u)], &IQ3S_GRID[qs[7] | ((qhb << 1) & 256u)], signs[3]); \
                const size_t xoff = (size_t)b * 256 + 32 * (ib32 + half); \
                for (int t = 0; t < M; ++t) { \
                    const float *xp = X + (size_t)t * cols + xoff; \
                    __m256 s0 = _mm256_fmadd_ps(g0, _mm256_loadu_ps(xp +  0), _mm256_mul_ps(g1, _mm256_loadu_ps(xp +  8))); \
                    __m256 s1 = _mm256_fmadd_ps(g2, _mm256_loadu_ps(xp + 16), _mm256_mul_ps(g3, _mm256_loadu_ps(xp + 24))); \
                    tot[t] = _mm256_fmadd_ps(vdb, _mm256_add_ps(s0, s1), tot[t]); \
                } \
                qs += 8; signs += 4; \
            } \
        } \
    } \
    for (int t = 0; t < M; ++t) out[t] = hsum256_ps(tot[t]); \
}

DEF_IQ2_XS_M(2)
DEF_IQ2_XS_M(3)
DEF_IQ2_XS_M(4)
DEF_IQ2_S_M(2)
DEF_IQ2_S_M(3)
DEF_IQ2_S_M(4)
DEF_IQ3_XXS_M(2)
DEF_IQ3_XXS_M(3)
DEF_IQ3_XXS_M(4)
DEF_IQ3_S_M(2)
DEF_IQ3_S_M(3)
DEF_IQ3_S_M(4)

// Multi-token AVX2 GEMM over row range [row_start, row_end):
// For batch_m = 2..4 on IQ2/IQ3 formats, fuses dequant + multi-token dot directly in YMM registers (zero w_row stack traffic).
// X layout: [batch_m, cols] contiguous. Y layout: [batch_m, total_rows] contiguous.
void chud_avx2_gemm_packed_rows(
    uint32_t format_id,
    const void *w_base,
    const float *X,
    float *Y,
    uint32_t total_rows,
    uint32_t row_start,
    uint32_t row_end,
    uint32_t cols,
    uint32_t batch_m
) {
    if (batch_m == 0 || row_start >= row_end) return;
    if (batch_m == 1) {
        chud_avx2_gemv_rows(format_id, w_base, X, Y, row_start, row_end, cols, 1.0f, 0);
        return;
    }
    const uint8_t *base = (const uint8_t *)w_base;
    const size_t stride = format_row_bytes(format_id, cols);

    if (batch_m <= 4 && (format_id == FMT_IQ2_XS || format_id == FMT_IQ2_S || format_id == FMT_IQ3_XXS || format_id == FMT_IQ3_S)) {
        float tmp[4];
        for (uint32_t r = row_start; r < row_end; ++r) {
            const uint8_t *rp = base + (size_t)r * stride;
            switch (format_id) {
                case FMT_IQ2_XS:
                    if (batch_m == 2) dot_iq2_xs_m2(rp, X, cols, tmp);
                    else if (batch_m == 3) dot_iq2_xs_m3(rp, X, cols, tmp);
                    else dot_iq2_xs_m4(rp, X, cols, tmp);
                    break;
                case FMT_IQ2_S:
                    if (batch_m == 2) dot_iq2_s_m2(rp, X, cols, tmp);
                    else if (batch_m == 3) dot_iq2_s_m3(rp, X, cols, tmp);
                    else dot_iq2_s_m4(rp, X, cols, tmp);
                    break;
                case FMT_IQ3_XXS:
                    if (batch_m == 2) dot_iq3_xxs_m2(rp, X, cols, tmp);
                    else if (batch_m == 3) dot_iq3_xxs_m3(rp, X, cols, tmp);
                    else dot_iq3_xxs_m4(rp, X, cols, tmp);
                    break;
                case FMT_IQ3_S:
                    if (batch_m == 2) dot_iq3_s_m2(rp, X, cols, tmp);
                    else if (batch_m == 3) dot_iq3_s_m3(rp, X, cols, tmp);
                    else dot_iq3_s_m4(rp, X, cols, tmp);
                    break;
            }
            for (uint32_t t = 0; t < batch_m; ++t) {
                Y[(size_t)t * total_rows + r] = tmp[t];
            }
        }
        return;
    }

    float w_row[4096]; // fits in L1D (up to cols=4096)

    for (uint32_t r = row_start; r < row_end; ++r) {
        dequant_row_avx2(format_id, base + (size_t)r * stride, w_row, cols);
        uint32_t t = 0;
        for (; t + 3 < batch_m; t += 4) {
            const float *x0 = X + (size_t)(t + 0) * cols;
            const float *x1 = X + (size_t)(t + 1) * cols;
            const float *x2 = X + (size_t)(t + 2) * cols;
            const float *x3 = X + (size_t)(t + 3) * cols;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (uint32_t c = 0; c < cols; c += 8) {
                __m256 wv = _mm256_loadu_ps(w_row + c);
                a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x0 + c), a0);
                a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x1 + c), a1);
                a2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x2 + c), a2);
                a3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x3 + c), a3);
            }
            Y[(size_t)(t + 0) * total_rows + r] = hsum256_ps(a0);
            Y[(size_t)(t + 1) * total_rows + r] = hsum256_ps(a1);
            Y[(size_t)(t + 2) * total_rows + r] = hsum256_ps(a2);
            Y[(size_t)(t + 3) * total_rows + r] = hsum256_ps(a3);
        }
        for (; t + 1 < batch_m; t += 2) {
            const float *x0 = X + (size_t)(t + 0) * cols;
            const float *x1 = X + (size_t)(t + 1) * cols;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            for (uint32_t c = 0; c < cols; c += 8) {
                __m256 wv = _mm256_loadu_ps(w_row + c);
                a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x0 + c), a0);
                a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x1 + c), a1);
            }
            Y[(size_t)(t + 0) * total_rows + r] = hsum256_ps(a0);
            Y[(size_t)(t + 1) * total_rows + r] = hsum256_ps(a1);
        }
        for (; t < batch_m; ++t) {
            const float *xt = X + (size_t)t * cols;
            __m256 a = _mm256_setzero_ps();
            for (uint32_t c = 0; c < cols; c += 8) {
                a = _mm256_fmadd_ps(_mm256_loadu_ps(w_row + c), _mm256_loadu_ps(xt + c), a);
            }
            Y[(size_t)t * total_rows + r] = hsum256_ps(a);
        }
    }
}

void chud_avx2_gemm_packed(
    uint32_t format_id,
    const void *w_base,
    const float *X,
    float *Y,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch_m
) {
    chud_avx2_gemm_packed_rows(format_id, w_base, X, Y, rows, 0, rows, cols, batch_m);
}

// =================================================================================================
// Zen 3 AVX2 Integer Q8_K Dot Products (vpmaddubsw + vpmaddwd: 32 weights per instruction!)
// =================================================================================================

typedef struct {
    int8_t  qs[256];   // quantized activations in [-127, +127] (never -128 -> vpsignb is overflow-free)
    int16_t bsums[16]; // sum of each 16-element sub-block (for Q4_K min term)
    float   d;         // single superblock scale (amax_256 / 127.0f) -> pure int32 accum across all 8 sub-blocks!
    float   _pad[7];   // pad to 320 bytes (32-byte aligned)
} chud_block_q8_k;

_Static_assert(sizeof(chud_block_q8_k) == 320, "chud_block_q8_k must be 320 bytes");

void chud_avx2_quantize_q8_k(const float *x, void *y_out, uint32_t cols) {
    chud_block_q8_k *out = (chud_block_q8_k *)y_out;
    const uint32_t nb = cols / 256;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256i v_min127 = _mm256_set1_epi32(-127);
    const __m256i v_max127 = _mm256_set1_epi32(127);

    for (uint32_t b = 0; b < nb; ++b) {
        const float *xb = x + (size_t)b * 256;
        __m256 vm0 = _mm256_setzero_ps();
        __m256 vm1 = _mm256_setzero_ps();
        for (int s = 0; s < 8; ++s) {
            const float *xs = xb + s * 32;
            __m256 a0 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xs +  0));
            __m256 a1 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xs +  8));
            __m256 a2 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xs + 16));
            __m256 a3 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xs + 24));
            vm0 = _mm256_max_ps(vm0, _mm256_max_ps(a0, a1));
            vm1 = _mm256_max_ps(vm1, _mm256_max_ps(a2, a3));
        }
        __m256 vm = _mm256_max_ps(vm0, vm1);
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vm), _mm256_extractf128_ps(vm, 1));
        m4 = _mm_max_ps(m4, _mm_movehdup_ps(m4));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        float amax = _mm_cvtss_f32(m4);

        if (amax == 0.0f) {
            out[b].d = 0.0f;
            memset(out[b].qs, 0, 256);
            memset(out[b].bsums, 0, sizeof(out[b].bsums));
            continue;
        }
        const float id = 127.0f / amax;
        out[b].d = amax / 127.0f;
        const __m256 vid = _mm256_set1_ps(id);

        for (int s = 0; s < 8; ++s) {
            const float *xs = xb + s * 32;
            __m256i i0 = _mm256_min_epi32(v_max127, _mm256_max_epi32(v_min127, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xs +  0), vid))));
            __m256i i1 = _mm256_min_epi32(v_max127, _mm256_max_epi32(v_min127, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xs +  8), vid))));
            __m256i i2 = _mm256_min_epi32(v_max127, _mm256_max_epi32(v_min127, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xs + 16), vid))));
            __m256i i3 = _mm256_min_epi32(v_max127, _mm256_max_epi32(v_min127, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xs + 24), vid))));

            __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
            __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
            __m128i p2 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
            __m128i p3 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));

            _mm_storeu_si128((__m128i *)(out[b].qs + s * 32 +  0), _mm_packs_epi16(p0, p1));
            _mm_storeu_si128((__m128i *)(out[b].qs + s * 32 + 16), _mm_packs_epi16(p2, p3));

            __m128i s01 = _mm_add_epi16(p0, p1);
            s01 = _mm_add_epi16(s01, _mm_srli_si128(s01, 8));
            s01 = _mm_add_epi16(s01, _mm_srli_si128(s01, 4));
            s01 = _mm_add_epi16(s01, _mm_srli_si128(s01, 2));
            out[b].bsums[2 * s + 0] = (int16_t)_mm_extract_epi16(s01, 0);

            __m128i s23 = _mm_add_epi16(p2, p3);
            s23 = _mm_add_epi16(s23, _mm_srli_si128(s23, 8));
            s23 = _mm_add_epi16(s23, _mm_srli_si128(s23, 4));
            s23 = _mm_add_epi16(s23, _mm_srli_si128(s23, 2));
            out[b].bsums[2 * s + 1] = (int16_t)_mm_extract_epi16(s23, 0);
        }
    }
}

static inline __m256i pack_4x64_u8(const void *p0, const void *p1, const void *p2, const void *p3) {
    __m128i lo = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)p0), _mm_loadl_epi64((const __m128i *)p1));
    __m128i hi = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)p2), _mm_loadl_epi64((const __m128i *)p3));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

// 4 sign bytes (bit set = negative) -> 32 x int8 {+1, -1} without table loads or 64-bit shuffles
static inline __m256i expand_signs_4x8(uint32_t s4) {
    const __m256i bshuf = _mm256_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i bitsel = _mm256_set1_epi64x(0x8040201008040201ll);
    __m256i sb = _mm256_shuffle_epi8(_mm256_set1_epi32((int)s4), bshuf);
    return _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(sb, bitsel), bitsel), _mm256_set1_epi8(1));
}

static inline __m256i gather_iq3xxs_grid8(const uint8_t *qs) {
    __m256i idx = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)qs));
    return _mm256_i32gather_epi32((const int *)IQ3XXS_GRID, idx, 4);
}

static inline __m256i gather_iq3s_grid8(const uint8_t *qs, uint32_t qhb) {
    const __m256i shifts = _mm256_setr_epi32(8, 7, 6, 5, 4, 3, 2, 1);
    __m256i idx = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)qs));
    __m256i hi  = _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32((int)qhb), shifts), _mm256_set1_epi32(256));
    return _mm256_i32gather_epi32((const int *)IQ3S_GRID, _mm256_or_si256(idx, hi), 4);
}

#define DEF_IQ2_XS_Q8K(M) \
static void dot_iq2_xs_q8k_m##M(const uint8_t *w, const chud_block_q8_k *const *X, uint32_t cols, float *out) { \
    const uint32_t nb = cols / 256; \
    __m256 acc[M]; \
    for (int t = 0; t < M; ++t) acc[t] = _mm256_setzero_ps(); \
    for (uint32_t b = 0; b < nb; ++b) { \
        const uint8_t *blk = w + (size_t)b * 74; \
        uint16_t dh; memcpy(&dh, blk, 2); \
        const float d = fp16_to_fp32(dh) * 0.125f; \
        const uint16_t *qs = (const uint16_t *)(blk + 2); \
        const uint8_t *scales = blk + 66; \
        __m256i sumi[M]; \
        for (int t = 0; t < M; ++t) sumi[t] = _mm256_setzero_si256(); \
        for (int ib32 = 0; ib32 < 8; ++ib32) { \
            __m256i sc16 = _mm256_load_si256((const __m256i *)IQ2_SC16_LUT[scales[ib32]]); \
            uint16_t q0 = qs[4*ib32+0], q1 = qs[4*ib32+1], q2 = qs[4*ib32+2], q3 = qs[4*ib32+3]; \
            __m256i g32 = pack_4x64_u8(&IQ2XS_GRID[q0 & 511], &IQ2XS_GRID[q1 & 511], &IQ2XS_GRID[q2 & 511], &IQ2XS_GRID[q3 & 511]); \
            __m256i sg32 = pack_4x64_u8(KSIGNS_IQ2XS_I8[q0 >> 9], KSIGNS_IQ2XS_I8[q1 >> 9], KSIGNS_IQ2XS_I8[q2 >> 9], KSIGNS_IQ2XS_I8[q3 >> 9]); \
            for (int t = 0; t < M; ++t) { \
                __m256i x32 = _mm256_loadu_si256((const __m256i *)(X[t][b].qs + 32 * ib32)); \
                __m256i p16 = _mm256_maddubs_epi16(g32, _mm256_sign_epi8(x32, sg32)); \
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(p16, sc16)); \
            } \
        } \
        for (int t = 0; t < M; ++t) { \
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * X[t][b].d), _mm256_cvtepi32_ps(sumi[t]), acc[t]); \
        } \
    } \
    for (int t = 0; t < M; ++t) out[t] = hsum256_ps(acc[t]); \
}

#define DEF_IQ2_S_Q8K(M) \
static void dot_iq2_s_q8k_m##M(const uint8_t *w, const chud_block_q8_k *const *X, uint32_t cols, float *out) { \
    const uint32_t nb = cols / 256; \
    __m256 acc[M]; \
    for (int t = 0; t < M; ++t) acc[t] = _mm256_setzero_ps(); \
    for (uint32_t b = 0; b < nb; ++b) { \
        const uint8_t *blk = w + (size_t)b * 82; \
        uint16_t dh; memcpy(&dh, blk, 2); \
        const float d = fp16_to_fp32(dh) * 0.125f; \
        const uint8_t *qs = blk + 2, *signs = blk + 34, *qh = blk + 66, *scales = blk + 74; \
        __m256i sumi[M]; \
        for (int t = 0; t < M; ++t) sumi[t] = _mm256_setzero_si256(); \
        for (int ib32 = 0; ib32 < 8; ++ib32) { \
            __m256i sc16 = _mm256_load_si256((const __m256i *)IQ2_SC16_LUT[scales[ib32]]); \
            uint32_t qhb = qh[ib32]; \
            __m256i g32 = pack_4x64_u8( \
                &IQ2S_GRID[qs[0] | ((qhb << 8) & 0x300u)], &IQ2S_GRID[qs[1] | ((qhb << 6) & 0x300u)], \
                &IQ2S_GRID[qs[2] | ((qhb << 4) & 0x300u)], &IQ2S_GRID[qs[3] | ((qhb << 2) & 0x300u)]); \
            uint32_t s4; memcpy(&s4, signs, 4); \
            __m256i sg32 = expand_signs_4x8(s4); \
            for (int t = 0; t < M; ++t) { \
                __m256i x32 = _mm256_loadu_si256((const __m256i *)(X[t][b].qs + 32 * ib32)); \
                __m256i p16 = _mm256_maddubs_epi16(g32, _mm256_sign_epi8(x32, sg32)); \
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(p16, sc16)); \
            } \
            qs += 4; signs += 4; \
        } \
        for (int t = 0; t < M; ++t) { \
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * X[t][b].d), _mm256_cvtepi32_ps(sumi[t]), acc[t]); \
        } \
    } \
    for (int t = 0; t < M; ++t) out[t] = hsum256_ps(acc[t]); \
}

#define DEF_IQ3_XXS_Q8K(M) \
static void dot_iq3_xxs_q8k_m##M(const uint8_t *w, const chud_block_q8_k *const *X, uint32_t cols, float *out) { \
    const uint32_t nb = cols / 256; \
    __m256 acc[M]; \
    for (int t = 0; t < M; ++t) acc[t] = _mm256_setzero_ps(); \
    for (uint32_t b = 0; b < nb; ++b) { \
        const uint8_t *blk = w + (size_t)b * 98; \
        uint16_t dh; memcpy(&dh, blk, 2); \
        const float d = fp16_to_fp32(dh) * 0.25f; \
        const uint8_t *qs = blk + 2, *sas = blk + 66; \
        __m256i sumi[M]; \
        for (int t = 0; t < M; ++t) sumi[t] = _mm256_setzero_si256(); \
        for (int ib32 = 0; ib32 < 8; ++ib32) { \
            uint32_t aux32; memcpy(&aux32, sas + 4 * ib32, 4); \
            __m256i sc16 = _mm256_set1_epi16((int16_t)(1 + 2 * (aux32 >> 28))); \
            __m256i g32 = gather_iq3xxs_grid8(qs); \
            __m256i sg32 = pack_4x64_u8( \
                KSIGNS_IQ2XS_I8[(aux32 >>  0) & 127], KSIGNS_IQ2XS_I8[(aux32 >>  7) & 127], \
                KSIGNS_IQ2XS_I8[(aux32 >> 14) & 127], KSIGNS_IQ2XS_I8[(aux32 >> 21) & 127]); \
            for (int t = 0; t < M; ++t) { \
                __m256i x32 = _mm256_loadu_si256((const __m256i *)(X[t][b].qs + 32 * ib32)); \
                __m256i p16 = _mm256_maddubs_epi16(g32, _mm256_sign_epi8(x32, sg32)); \
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(p16, sc16)); \
            } \
            qs += 8; \
        } \
        for (int t = 0; t < M; ++t) { \
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * X[t][b].d), _mm256_cvtepi32_ps(sumi[t]), acc[t]); \
        } \
    } \
    for (int t = 0; t < M; ++t) out[t] = hsum256_ps(acc[t]); \
}

#define DEF_IQ3_S_Q8K(M) \
static void dot_iq3_s_q8k_m##M(const uint8_t *w, const chud_block_q8_k *const *X, uint32_t cols, float *out) { \
    const uint32_t nb = cols / 256; \
    __m256 acc[M]; \
    for (int t = 0; t < M; ++t) acc[t] = _mm256_setzero_ps(); \
    for (uint32_t b = 0; b < nb; ++b) { \
        const uint8_t *blk = w + (size_t)b * 110; \
        uint16_t dh; memcpy(&dh, blk, 2); \
        const float d = fp16_to_fp32(dh); \
        const uint8_t *qs = blk + 2, *qh = blk + 66, *signs = blk + 74, *scales = blk + 106; \
        __m256i sumi[M]; \
        for (int t = 0; t < M; ++t) sumi[t] = _mm256_setzero_si256(); \
        for (int ib32 = 0; ib32 < 8; ib32 += 2) { \
            const int16_t sc_pair[2] = { \
                (int16_t)(1 + 2 * (scales[ib32 / 2] & 0xF)), \
                (int16_t)(1 + 2 * (scales[ib32 / 2] >>  4)), \
            }; \
            for (int half = 0; half < 2; ++half) { \
                __m256i sc16 = _mm256_set1_epi16(sc_pair[half]); \
                __m256i g32 = gather_iq3s_grid8(qs, qh[ib32 + half]); \
                __m256i sg32 = pack_4x64_u8(SIGN_I8[signs[0]], SIGN_I8[signs[1]], SIGN_I8[signs[2]], SIGN_I8[signs[3]]); \
                for (int t = 0; t < M; ++t) { \
                    __m256i x32 = _mm256_loadu_si256((const __m256i *)(X[t][b].qs + 32 * (ib32 + half))); \
                    __m256i p16 = _mm256_maddubs_epi16(g32, _mm256_sign_epi8(x32, sg32)); \
                    sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(p16, sc16)); \
                } \
                qs += 8; signs += 4; \
            } \
        } \
        for (int t = 0; t < M; ++t) { \
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * X[t][b].d), _mm256_cvtepi32_ps(sumi[t]), acc[t]); \
        } \
    } \
    for (int t = 0; t < M; ++t) out[t] = hsum256_ps(acc[t]); \
}

#define DEF_IQ4_XS_Q8K(M) \
static void dot_iq4_xs_q8k_m##M(const uint8_t *w, const chud_block_q8_k *const *X, uint32_t cols, float *out) { \
    const uint32_t nb = cols / 256; \
    const __m128i lut = _mm_loadu_si128((const __m128i *)KVALUES_IQ4NL); \
    const __m128i mask0f = _mm_set1_epi8(0x0F); \
    __m256 acc[M]; \
    for (int t = 0; t < M; ++t) acc[t] = _mm256_setzero_ps(); \
    for (uint32_t b = 0; b < nb; ++b) { \
        const uint8_t *blk = w + (size_t)b * 136; \
        uint16_t dh, scales_h; memcpy(&dh, blk, 2); memcpy(&scales_h, blk + 2, 2); \
        const float d = fp16_to_fp32(dh); \
        const uint8_t *scales_l = blk + 4, *qs = blk + 8; \
        __m256i sumi[M]; \
        for (int t = 0; t < M; ++t) sumi[t] = _mm256_setzero_si256(); \
        for (int ib = 0; ib < 8; ++ib) { \
            int ls = ((scales_l[ib / 2] >> (4 * (ib & 1))) & 0xF) | (((scales_h >> (2 * ib)) & 3) << 4); \
            __m256i sc16 = _mm256_set1_epi16((int16_t)(ls - 32)); \
            __m128i raw = _mm_loadu_si128((const __m128i *)(qs + 16 * ib)); \
            __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask0f)); \
            __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f)); \
            __m256i w32 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1); \
            __m256i aw32 = _mm256_abs_epi8(w32); \
            for (int t = 0; t < M; ++t) { \
                __m256i x32 = _mm256_loadu_si256((const __m256i *)(X[t][b].qs + 32 * ib)); \
                __m256i p16 = _mm256_maddubs_epi16(aw32, _mm256_sign_epi8(x32, w32)); \
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(p16, sc16)); \
            } \
        } \
        for (int t = 0; t < M; ++t) { \
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * X[t][b].d), _mm256_cvtepi32_ps(sumi[t]), acc[t]); \
        } \
    } \
    for (int t = 0; t < M; ++t) out[t] = hsum256_ps(acc[t]); \
}

#define DEF_Q4_K_Q8K(M) \
static void dot_q4_k_q8k_m##M(const uint8_t *w, const chud_block_q8_k *const *X, uint32_t cols, float *out) { \
    const uint32_t nb = cols / 256; \
    const __m256i mask0f = _mm256_set1_epi8(0x0F); \
    __m256 acc[M]; \
    float acc_min[M]; \
    for (int t = 0; t < M; ++t) { acc[t] = _mm256_setzero_ps(); acc_min[t] = 0.0f; } \
    for (uint32_t b = 0; b < nb; ++b) { \
        const uint8_t *blk = w + (size_t)b * 144; \
        uint16_t dh, dminh; memcpy(&dh, blk, 2); memcpy(&dminh, blk + 2, 2); \
        const float d = fp16_to_fp32(dh), dmin = fp16_to_fp32(dminh); \
        const uint8_t *scales = blk + 4, *qs = blk + 16; \
        __m256i sumi[M]; \
        int32_t smin[M]; \
        for (int t = 0; t < M; ++t) { sumi[t] = _mm256_setzero_si256(); smin[t] = 0; } \
        for (int j = 0; j < 4; ++j) { \
            uint8_t sc0, m0, sc1, m1; \
            get_scale_min_k4(2 * j + 0, scales, &sc0, &m0); \
            get_scale_min_k4(2 * j + 1, scales, &sc1, &m1); \
            __m256i vsc0 = _mm256_set1_epi16((int16_t)sc0); \
            __m256i vsc1 = _mm256_set1_epi16((int16_t)sc1); \
            __m256i raw = _mm256_loadu_si256((const __m256i *)(qs + 32 * j)); \
            __m256i q_lo = _mm256_and_si256(raw, mask0f); \
            __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f); \
            for (int t = 0; t < M; ++t) { \
                const chud_block_q8_k *xb = &X[t][b]; \
                __m256i x_lo = _mm256_loadu_si256((const __m256i *)(xb->qs + 64 * j +  0)); \
                __m256i x_hi = _mm256_loadu_si256((const __m256i *)(xb->qs + 64 * j + 32)); \
                __m256i p_lo = _mm256_maddubs_epi16(q_lo, x_lo); \
                __m256i p_hi = _mm256_maddubs_epi16(q_hi, x_hi); \
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(p_lo, vsc0)); \
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(p_hi, vsc1)); \
                smin[t] += (int32_t)m0 * ((int32_t)xb->bsums[4*j + 0] + (int32_t)xb->bsums[4*j + 1]) \
                         + (int32_t)m1 * ((int32_t)xb->bsums[4*j + 2] + (int32_t)xb->bsums[4*j + 3]); \
            } \
        } \
        for (int t = 0; t < M; ++t) { \
            const float xd = X[t][b].d; \
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * xd), _mm256_cvtepi32_ps(sumi[t]), acc[t]); \
            acc_min[t] -= (dmin * xd) * (float)smin[t]; \
        } \
    } \
    for (int t = 0; t < M; ++t) out[t] = hsum256_ps(acc[t]) + acc_min[t]; \
}

DEF_IQ2_XS_Q8K(1) DEF_IQ2_XS_Q8K(2) DEF_IQ2_XS_Q8K(3) DEF_IQ2_XS_Q8K(4)
DEF_IQ2_S_Q8K(1)  DEF_IQ2_S_Q8K(2)  DEF_IQ2_S_Q8K(3)  DEF_IQ2_S_Q8K(4)
DEF_IQ3_XXS_Q8K(1) DEF_IQ3_XXS_Q8K(2) DEF_IQ3_XXS_Q8K(3) DEF_IQ3_XXS_Q8K(4)
DEF_IQ3_S_Q8K(1)  DEF_IQ3_S_Q8K(2)  DEF_IQ3_S_Q8K(3)  DEF_IQ3_S_Q8K(4)
DEF_IQ4_XS_Q8K(1) DEF_IQ4_XS_Q8K(2) DEF_IQ4_XS_Q8K(3) DEF_IQ4_XS_Q8K(4)
DEF_Q4_K_Q8K(1)   DEF_Q4_K_Q8K(2)   DEF_Q4_K_Q8K(3)   DEF_Q4_K_Q8K(4)

uint32_t chud_avx2_q8k_supported(uint32_t format_id) {
    return (format_id == FMT_IQ2_XS || format_id == FMT_IQ2_S ||
            format_id == FMT_IQ3_XXS || format_id == FMT_IQ3_S ||
            format_id == FMT_IQ4_XS || format_id == FMT_Q4_K) ? 1u : 0u;
}

static inline void dispatch_q8k_tile(
    uint32_t format_id, const uint8_t *rp,
    const chud_block_q8_k *const *X_ptrs, uint32_t cols, uint32_t m, float *tmp
) {
    switch (format_id) {
        case FMT_IQ2_XS:
            if (m == 1) dot_iq2_xs_q8k_m1(rp, X_ptrs, cols, tmp);
            else if (m == 2) dot_iq2_xs_q8k_m2(rp, X_ptrs, cols, tmp);
            else if (m == 3) dot_iq2_xs_q8k_m3(rp, X_ptrs, cols, tmp);
            else dot_iq2_xs_q8k_m4(rp, X_ptrs, cols, tmp);
            break;
        case FMT_IQ2_S:
            if (m == 1) dot_iq2_s_q8k_m1(rp, X_ptrs, cols, tmp);
            else if (m == 2) dot_iq2_s_q8k_m2(rp, X_ptrs, cols, tmp);
            else if (m == 3) dot_iq2_s_q8k_m3(rp, X_ptrs, cols, tmp);
            else dot_iq2_s_q8k_m4(rp, X_ptrs, cols, tmp);
            break;
        case FMT_IQ3_XXS:
            if (m == 1) dot_iq3_xxs_q8k_m1(rp, X_ptrs, cols, tmp);
            else if (m == 2) dot_iq3_xxs_q8k_m2(rp, X_ptrs, cols, tmp);
            else if (m == 3) dot_iq3_xxs_q8k_m3(rp, X_ptrs, cols, tmp);
            else dot_iq3_xxs_q8k_m4(rp, X_ptrs, cols, tmp);
            break;
        case FMT_IQ3_S:
            if (m == 1) dot_iq3_s_q8k_m1(rp, X_ptrs, cols, tmp);
            else if (m == 2) dot_iq3_s_q8k_m2(rp, X_ptrs, cols, tmp);
            else if (m == 3) dot_iq3_s_q8k_m3(rp, X_ptrs, cols, tmp);
            else dot_iq3_s_q8k_m4(rp, X_ptrs, cols, tmp);
            break;
        case FMT_IQ4_XS:
            if (m == 1) dot_iq4_xs_q8k_m1(rp, X_ptrs, cols, tmp);
            else if (m == 2) dot_iq4_xs_q8k_m2(rp, X_ptrs, cols, tmp);
            else if (m == 3) dot_iq4_xs_q8k_m3(rp, X_ptrs, cols, tmp);
            else dot_iq4_xs_q8k_m4(rp, X_ptrs, cols, tmp);
            break;
        case FMT_Q4_K:
            if (m == 1) dot_q4_k_q8k_m1(rp, X_ptrs, cols, tmp);
            else if (m == 2) dot_q4_k_q8k_m2(rp, X_ptrs, cols, tmp);
            else if (m == 3) dot_q4_k_q8k_m3(rp, X_ptrs, cols, tmp);
            else dot_q4_k_q8k_m4(rp, X_ptrs, cols, tmp);
            break;
    }
}

// 2-row-simultaneous Q8_K dot products for m==1 and m==2 across all UD-IQ3_XXS MoE formats
// (IQ3_XXS, IQ3_S, IQ4_XS, Q4_K): reuses X[b] loads across two weight rows and unpacked weights
// across tokens, while hiding Zen 3 LUT gather + DDR4 latency.
#define DEF_IQ3_XXS_Q8K_R2(M) \
static void dot_iq3_xxs_q8k_r2_m##M(const uint8_t *w0, const uint8_t *w1, const chud_block_q8_k *const *X, uint32_t cols, float *o0, float *o1) { \
    const uint32_t nb = cols / 256; \
    __m256 acc0[M], acc1[M]; \
    for (int t = 0; t < M; ++t) { acc0[t] = _mm256_setzero_ps(); acc1[t] = _mm256_setzero_ps(); } \
    for (uint32_t b = 0; b < nb; ++b) { \
        const uint8_t *b0 = w0 + (size_t)b * 98, *b1 = w1 + (size_t)b * 98; \
        uint16_t dh0, dh1; memcpy(&dh0, b0, 2); memcpy(&dh1, b1, 2); \
        const float d0 = fp16_to_fp32(dh0) * 0.25f, d1 = fp16_to_fp32(dh1) * 0.25f; \
        const uint8_t *qs0 = b0 + 2, *sas0 = b0 + 66; \
        const uint8_t *qs1 = b1 + 2, *sas1 = b1 + 66; \
        __m256i sumi0[M], sumi1[M]; \
        for (int t = 0; t < M; ++t) { sumi0[t] = _mm256_setzero_si256(); sumi1[t] = _mm256_setzero_si256(); } \
        for (int ib32 = 0; ib32 < 8; ++ib32) { \
            uint32_t a0, a1; memcpy(&a0, sas0 + 4 * ib32, 4); memcpy(&a1, sas1 + 4 * ib32, 4); \
            __m256i sc0 = _mm256_set1_epi16((int16_t)(1 + 2 * (a0 >> 28))); \
            __m256i sc1 = _mm256_set1_epi16((int16_t)(1 + 2 * (a1 >> 28))); \
            __m256i g0 = gather_iq3xxs_grid8(qs0); \
            __m256i g1 = gather_iq3xxs_grid8(qs1); \
            __m256i sg0 = pack_4x64_u8(KSIGNS_IQ2XS_I8[(a0 >> 0) & 127], KSIGNS_IQ2XS_I8[(a0 >> 7) & 127], KSIGNS_IQ2XS_I8[(a0 >> 14) & 127], KSIGNS_IQ2XS_I8[(a0 >> 21) & 127]); \
            __m256i sg1 = pack_4x64_u8(KSIGNS_IQ2XS_I8[(a1 >> 0) & 127], KSIGNS_IQ2XS_I8[(a1 >> 7) & 127], KSIGNS_IQ2XS_I8[(a1 >> 14) & 127], KSIGNS_IQ2XS_I8[(a1 >> 21) & 127]); \
            for (int t = 0; t < M; ++t) { \
                __m256i x32 = _mm256_loadu_si256((const __m256i *)(X[t][b].qs + 32 * ib32)); \
                sumi0[t] = _mm256_add_epi32(sumi0[t], _mm256_madd_epi16(_mm256_maddubs_epi16(g0, _mm256_sign_epi8(x32, sg0)), sc0)); \
                sumi1[t] = _mm256_add_epi32(sumi1[t], _mm256_madd_epi16(_mm256_maddubs_epi16(g1, _mm256_sign_epi8(x32, sg1)), sc1)); \
            } \
            qs0 += 8; qs1 += 8; \
        } \
        for (int t = 0; t < M; ++t) { \
            const float xd = X[t][b].d; \
            acc0[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * xd), _mm256_cvtepi32_ps(sumi0[t]), acc0[t]); \
            acc1[t] = _mm256_fmadd_ps(_mm256_set1_ps(d1 * xd), _mm256_cvtepi32_ps(sumi1[t]), acc1[t]); \
        } \
    } \
    for (int t = 0; t < M; ++t) { o0[t] = hsum256_ps(acc0[t]); o1[t] = hsum256_ps(acc1[t]); } \
}

#define DEF_IQ3_S_Q8K_R2(M) \
static void dot_iq3_s_q8k_r2_m##M(const uint8_t *w0, const uint8_t *w1, const chud_block_q8_k *const *X, uint32_t cols, float *o0, float *o1) { \
    const uint32_t nb = cols / 256; \
    __m256 acc0[M], acc1[M]; \
    for (int t = 0; t < M; ++t) { acc0[t] = _mm256_setzero_ps(); acc1[t] = _mm256_setzero_ps(); } \
    for (uint32_t b = 0; b < nb; ++b) { \
        const uint8_t *b0 = w0 + (size_t)b * 110, *b1 = w1 + (size_t)b * 110; \
        uint16_t dh0, dh1; memcpy(&dh0, b0, 2); memcpy(&dh1, b1, 2); \
        const float d0 = fp16_to_fp32(dh0), d1 = fp16_to_fp32(dh1); \
        const uint8_t *qs0 = b0 + 2, *qh0 = b0 + 66, *sgp0 = b0 + 74, *scp0 = b0 + 106; \
        const uint8_t *qs1 = b1 + 2, *qh1 = b1 + 66, *sgp1 = b1 + 74, *scp1 = b1 + 106; \
        __m256i sumi0[M], sumi1[M]; \
        for (int t = 0; t < M; ++t) { sumi0[t] = _mm256_setzero_si256(); sumi1[t] = _mm256_setzero_si256(); } \
        for (int ib32 = 0; ib32 < 8; ib32 += 2) { \
            const int16_t sp0[2] = {(int16_t)(1 + 2 * (scp0[ib32/2] & 0xF)), (int16_t)(1 + 2 * (scp0[ib32/2] >> 4))}; \
            const int16_t sp1[2] = {(int16_t)(1 + 2 * (scp1[ib32/2] & 0xF)), (int16_t)(1 + 2 * (scp1[ib32/2] >> 4))}; \
            for (int half = 0; half < 2; ++half) { \
                __m256i sc0 = _mm256_set1_epi16(sp0[half]), sc1 = _mm256_set1_epi16(sp1[half]); \
                __m256i g0 = gather_iq3s_grid8(qs0, qh0[ib32 + half]); \
                __m256i g1 = gather_iq3s_grid8(qs1, qh1[ib32 + half]); \
                __m256i sg0 = pack_4x64_u8(SIGN_I8[sgp0[0]], SIGN_I8[sgp0[1]], SIGN_I8[sgp0[2]], SIGN_I8[sgp0[3]]); \
                __m256i sg1 = pack_4x64_u8(SIGN_I8[sgp1[0]], SIGN_I8[sgp1[1]], SIGN_I8[sgp1[2]], SIGN_I8[sgp1[3]]); \
                for (int t = 0; t < M; ++t) { \
                    __m256i x32 = _mm256_loadu_si256((const __m256i *)(X[t][b].qs + 32 * (ib32 + half))); \
                    sumi0[t] = _mm256_add_epi32(sumi0[t], _mm256_madd_epi16(_mm256_maddubs_epi16(g0, _mm256_sign_epi8(x32, sg0)), sc0)); \
                    sumi1[t] = _mm256_add_epi32(sumi1[t], _mm256_madd_epi16(_mm256_maddubs_epi16(g1, _mm256_sign_epi8(x32, sg1)), sc1)); \
                } \
                qs0 += 8; sgp0 += 4; qs1 += 8; sgp1 += 4; \
            } \
        } \
        for (int t = 0; t < M; ++t) { \
            const float xd = X[t][b].d; \
            acc0[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * xd), _mm256_cvtepi32_ps(sumi0[t]), acc0[t]); \
            acc1[t] = _mm256_fmadd_ps(_mm256_set1_ps(d1 * xd), _mm256_cvtepi32_ps(sumi1[t]), acc1[t]); \
        } \
    } \
    for (int t = 0; t < M; ++t) { o0[t] = hsum256_ps(acc0[t]); o1[t] = hsum256_ps(acc1[t]); } \
}

#define DEF_IQ4_XS_Q8K_R2(M) \
static void dot_iq4_xs_q8k_r2_m##M(const uint8_t *w0, const uint8_t *w1, const chud_block_q8_k *const *X, uint32_t cols, float *o0, float *o1) { \
    const uint32_t nb = cols / 256; \
    const __m128i lut = _mm_loadu_si128((const __m128i *)KVALUES_IQ4NL); \
    const __m128i mask0f = _mm_set1_epi8(0x0F); \
    __m256 acc0[M], acc1[M]; \
    for (int t = 0; t < M; ++t) { acc0[t] = _mm256_setzero_ps(); acc1[t] = _mm256_setzero_ps(); } \
    for (uint32_t b = 0; b < nb; ++b) { \
        const uint8_t *b0 = w0 + (size_t)b * 136, *b1 = w1 + (size_t)b * 136; \
        uint16_t dh0, sh0, dh1, sh1; \
        memcpy(&dh0, b0, 2); memcpy(&sh0, b0 + 2, 2); \
        memcpy(&dh1, b1, 2); memcpy(&sh1, b1 + 2, 2); \
        const float d0 = fp16_to_fp32(dh0), d1 = fp16_to_fp32(dh1); \
        const uint8_t *sl0 = b0 + 4, *qs0 = b0 + 8; \
        const uint8_t *sl1 = b1 + 4, *qs1 = b1 + 8; \
        __m256i sumi0[M], sumi1[M]; \
        for (int t = 0; t < M; ++t) { sumi0[t] = _mm256_setzero_si256(); sumi1[t] = _mm256_setzero_si256(); } \
        for (int ib = 0; ib < 8; ++ib) { \
            int ls0 = ((sl0[ib / 2] >> (4 * (ib & 1))) & 0xF) | (((sh0 >> (2 * ib)) & 3) << 4); \
            int ls1 = ((sl1[ib / 2] >> (4 * (ib & 1))) & 0xF) | (((sh1 >> (2 * ib)) & 3) << 4); \
            __m256i sc0 = _mm256_set1_epi16((int16_t)(ls0 - 32)); \
            __m256i sc1 = _mm256_set1_epi16((int16_t)(ls1 - 32)); \
            __m128i r0 = _mm_loadu_si128((const __m128i *)(qs0 + 16 * ib)); \
            __m128i r1 = _mm_loadu_si128((const __m128i *)(qs1 + 16 * ib)); \
            __m256i wv0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_shuffle_epi8(lut, _mm_and_si128(r0, mask0f))), _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(r0, 4), mask0f)), 1); \
            __m256i wv1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_shuffle_epi8(lut, _mm_and_si128(r1, mask0f))), _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(r1, 4), mask0f)), 1); \
            __m256i aw0 = _mm256_abs_epi8(wv0), aw1 = _mm256_abs_epi8(wv1); \
            for (int t = 0; t < M; ++t) { \
                __m256i x32 = _mm256_loadu_si256((const __m256i *)(X[t][b].qs + 32 * ib)); \
                sumi0[t] = _mm256_add_epi32(sumi0[t], _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, _mm256_sign_epi8(x32, wv0)), sc0)); \
                sumi1[t] = _mm256_add_epi32(sumi1[t], _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, _mm256_sign_epi8(x32, wv1)), sc1)); \
            } \
        } \
        for (int t = 0; t < M; ++t) { \
            const float xd = X[t][b].d; \
            acc0[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * xd), _mm256_cvtepi32_ps(sumi0[t]), acc0[t]); \
            acc1[t] = _mm256_fmadd_ps(_mm256_set1_ps(d1 * xd), _mm256_cvtepi32_ps(sumi1[t]), acc1[t]); \
        } \
    } \
    for (int t = 0; t < M; ++t) { o0[t] = hsum256_ps(acc0[t]); o1[t] = hsum256_ps(acc1[t]); } \
}

#define DEF_Q4_K_Q8K_R2(M) \
static void dot_q4_k_q8k_r2_m##M(const uint8_t *w0, const uint8_t *w1, const chud_block_q8_k *const *X, uint32_t cols, float *o0, float *o1) { \
    const uint32_t nb = cols / 256; \
    const __m256i mask0f = _mm256_set1_epi8(0x0F); \
    __m256 acc0[M], acc1[M]; \
    float acc_min0[M], acc_min1[M]; \
    for (int t = 0; t < M; ++t) { \
        acc0[t] = _mm256_setzero_ps(); acc1[t] = _mm256_setzero_ps(); \
        acc_min0[t] = 0.0f; acc_min1[t] = 0.0f; \
    } \
    for (uint32_t b = 0; b < nb; ++b) { \
        const uint8_t *b0 = w0 + (size_t)b * 144, *b1 = w1 + (size_t)b * 144; \
        uint16_t dh0, dminh0, dh1, dminh1; \
        memcpy(&dh0, b0, 2); memcpy(&dminh0, b0 + 2, 2); \
        memcpy(&dh1, b1, 2); memcpy(&dminh1, b1 + 2, 2); \
        const float d0 = fp16_to_fp32(dh0), dmin0 = fp16_to_fp32(dminh0); \
        const float d1 = fp16_to_fp32(dh1), dmin1 = fp16_to_fp32(dminh1); \
        const uint8_t *scales0 = b0 + 4, *qs0 = b0 + 16; \
        const uint8_t *scales1 = b1 + 4, *qs1 = b1 + 16; \
        __m256i sumi0[M], sumi1[M]; \
        int32_t smin0[M], smin1[M]; \
        for (int t = 0; t < M; ++t) { \
            sumi0[t] = _mm256_setzero_si256(); sumi1[t] = _mm256_setzero_si256(); \
            smin0[t] = 0; smin1[t] = 0; \
        } \
        for (int j = 0; j < 4; ++j) { \
            uint8_t sc0a, m0a, sc0b, m0b, sc1a, m1a, sc1b, m1b; \
            get_scale_min_k4(2 * j + 0, scales0, &sc0a, &m0a); \
            get_scale_min_k4(2 * j + 1, scales0, &sc0b, &m0b); \
            get_scale_min_k4(2 * j + 0, scales1, &sc1a, &m1a); \
            get_scale_min_k4(2 * j + 1, scales1, &sc1b, &m1b); \
            __m256i vsc0a = _mm256_set1_epi16((int16_t)sc0a), vsc0b = _mm256_set1_epi16((int16_t)sc0b); \
            __m256i vsc1a = _mm256_set1_epi16((int16_t)sc1a), vsc1b = _mm256_set1_epi16((int16_t)sc1b); \
            __m256i raw0 = _mm256_loadu_si256((const __m256i *)(qs0 + 32 * j)); \
            __m256i raw1 = _mm256_loadu_si256((const __m256i *)(qs1 + 32 * j)); \
            __m256i q0_lo = _mm256_and_si256(raw0, mask0f); \
            __m256i q0_hi = _mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask0f); \
            __m256i q1_lo = _mm256_and_si256(raw1, mask0f); \
            __m256i q1_hi = _mm256_and_si256(_mm256_srli_epi16(raw1, 4), mask0f); \
            for (int t = 0; t < M; ++t) { \
                const chud_block_q8_k *xb = &X[t][b]; \
                __m256i x_lo = _mm256_loadu_si256((const __m256i *)(xb->qs + 64 * j +  0)); \
                __m256i x_hi = _mm256_loadu_si256((const __m256i *)(xb->qs + 64 * j + 32)); \
                sumi0[t] = _mm256_add_epi32(sumi0[t], _mm256_madd_epi16(_mm256_maddubs_epi16(q0_lo, x_lo), vsc0a)); \
                sumi0[t] = _mm256_add_epi32(sumi0[t], _mm256_madd_epi16(_mm256_maddubs_epi16(q0_hi, x_hi), vsc0b)); \
                sumi1[t] = _mm256_add_epi32(sumi1[t], _mm256_madd_epi16(_mm256_maddubs_epi16(q1_lo, x_lo), vsc1a)); \
                sumi1[t] = _mm256_add_epi32(sumi1[t], _mm256_madd_epi16(_mm256_maddubs_epi16(q1_hi, x_hi), vsc1b)); \
                int32_t bs_lo = (int32_t)xb->bsums[4 * j + 0] + (int32_t)xb->bsums[4 * j + 1]; \
                int32_t bs_hi = (int32_t)xb->bsums[4 * j + 2] + (int32_t)xb->bsums[4 * j + 3]; \
                smin0[t] += (int32_t)m0a * bs_lo + (int32_t)m0b * bs_hi; \
                smin1[t] += (int32_t)m1a * bs_lo + (int32_t)m1b * bs_hi; \
            } \
        } \
        for (int t = 0; t < M; ++t) { \
            const float xd = X[t][b].d; \
            acc0[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * xd), _mm256_cvtepi32_ps(sumi0[t]), acc0[t]); \
            acc1[t] = _mm256_fmadd_ps(_mm256_set1_ps(d1 * xd), _mm256_cvtepi32_ps(sumi1[t]), acc1[t]); \
            acc_min0[t] -= (dmin0 * xd) * (float)smin0[t]; \
            acc_min1[t] -= (dmin1 * xd) * (float)smin1[t]; \
        } \
    } \
    for (int t = 0; t < M; ++t) { \
        o0[t] = hsum256_ps(acc0[t]) + acc_min0[t]; \
        o1[t] = hsum256_ps(acc1[t]) + acc_min1[t]; \
    } \
}

DEF_IQ3_XXS_Q8K_R2(1) DEF_IQ3_XXS_Q8K_R2(2)
DEF_IQ3_S_Q8K_R2(1)   DEF_IQ3_S_Q8K_R2(2)
DEF_IQ4_XS_Q8K_R2(1)  DEF_IQ4_XS_Q8K_R2(2)
DEF_Q4_K_Q8K_R2(1)    DEF_Q4_K_Q8K_R2(2)

// 4-row-simultaneous Q8_K dot products for m==1: reuses each X[b] load across 4 weight rows
// (used for 4-row down/B=1 GEMV AND fused 2-gate + 2-up single-pass SwiGLU!).
static void dot_iq3_xxs_q8k_r4(const uint8_t *w[4], const chud_block_q8_k *X, uint32_t cols, float out[4]) {
    const uint32_t nb = cols / 256;
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (uint32_t b = 0; b < nb; ++b) {
        const chud_block_q8_k *xb = &X[b];
        const float xd = xb->d;
        const uint8_t *qs[4], *sas[4];
        float d[4];
        for (int k = 0; k < 4; ++k) {
            const uint8_t *bk = w[k] + (size_t)b * 98;
            uint16_t dh; memcpy(&dh, bk, 2);
            d[k] = fp16_to_fp32(dh) * 0.25f;
            qs[k] = bk + 2; sas[k] = bk + 66;
        }
        __m256i sumi[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256()};
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            __m256i x32 = _mm256_loadu_si256((const __m256i *)(xb->qs + 32 * ib32));
            for (int k = 0; k < 4; ++k) {
                uint32_t a; memcpy(&a, sas[k] + 4 * ib32, 4);
                __m256i sc = _mm256_set1_epi16((int16_t)(1 + 2 * (a >> 28)));
                __m256i g  = gather_iq3xxs_grid8(qs[k]);
                __m256i sg = pack_4x64_u8(KSIGNS_IQ2XS_I8[(a >> 0) & 127], KSIGNS_IQ2XS_I8[(a >> 7) & 127], KSIGNS_IQ2XS_I8[(a >> 14) & 127], KSIGNS_IQ2XS_I8[(a >> 21) & 127]);
                sumi[k] = _mm256_add_epi32(sumi[k], _mm256_madd_epi16(_mm256_maddubs_epi16(g, _mm256_sign_epi8(x32, sg)), sc));
                qs[k] += 8;
            }
        }
        for (int k = 0; k < 4; ++k) {
            acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(d[k] * xd), _mm256_cvtepi32_ps(sumi[k]), acc[k]);
        }
    }
    for (int k = 0; k < 4; ++k) out[k] = hsum256_ps(acc[k]);
}

static void dot_iq3_s_q8k_r4(const uint8_t *w[4], const chud_block_q8_k *X, uint32_t cols, float out[4]) {
    const uint32_t nb = cols / 256;
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (uint32_t b = 0; b < nb; ++b) {
        const chud_block_q8_k *xb = &X[b];
        const float xd = xb->d;
        const uint8_t *qs[4], *qh[4], *sgp[4], *scp[4];
        float d[4];
        for (int k = 0; k < 4; ++k) {
            const uint8_t *bk = w[k] + (size_t)b * 110;
            uint16_t dh; memcpy(&dh, bk, 2);
            d[k] = fp16_to_fp32(dh);
            qs[k] = bk + 2; qh[k] = bk + 66; sgp[k] = bk + 74; scp[k] = bk + 106;
        }
        __m256i sumi[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256()};
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            __m256i x32 = _mm256_loadu_si256((const __m256i *)(xb->qs + 32 * ib32));
            const int sc_idx = ib32 >> 1;
            const int sc_sh  = (ib32 & 1) * 4;
            for (int k = 0; k < 4; ++k) {
                int16_t scv = (int16_t)(1 + 2 * ((scp[k][sc_idx] >> sc_sh) & 0xF));
                __m256i sc = _mm256_set1_epi16(scv);
                __m256i g  = gather_iq3s_grid8(qs[k], qh[k][ib32]);
                __m256i sg = pack_4x64_u8(SIGN_I8[sgp[k][0]], SIGN_I8[sgp[k][1]], SIGN_I8[sgp[k][2]], SIGN_I8[sgp[k][3]]);
                sumi[k] = _mm256_add_epi32(sumi[k], _mm256_madd_epi16(_mm256_maddubs_epi16(g, _mm256_sign_epi8(x32, sg)), sc));
                qs[k] += 8; sgp[k] += 4;
            }
        }
        for (int k = 0; k < 4; ++k) {
            acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(d[k] * xd), _mm256_cvtepi32_ps(sumi[k]), acc[k]);
        }
    }
    for (int k = 0; k < 4; ++k) out[k] = hsum256_ps(acc[k]);
}

static void dot_iq4_xs_q8k_r4(const uint8_t *w[4], const chud_block_q8_k *X, uint32_t cols, float out[4]) {
    const uint32_t nb = cols / 256;
    const __m128i lut = _mm_loadu_si128((const __m128i *)KVALUES_IQ4NL);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (uint32_t b = 0; b < nb; ++b) {
        const chud_block_q8_k *xb = &X[b];
        const float xd = xb->d;
        const uint8_t *sl[4], *qs[4];
        uint16_t sh[4];
        float d[4];
        for (int k = 0; k < 4; ++k) {
            const uint8_t *bk = w[k] + (size_t)b * 136;
            uint16_t dh; memcpy(&dh, bk, 2); memcpy(&sh[k], bk + 2, 2);
            d[k] = fp16_to_fp32(dh);
            sl[k] = bk + 4; qs[k] = bk + 8;
        }
        __m256i sumi[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256()};
        for (int ib = 0; ib < 8; ++ib) {
            __m256i x32 = _mm256_loadu_si256((const __m256i *)(xb->qs + 32 * ib));
            for (int k = 0; k < 4; ++k) {
                int ls = ((sl[k][ib / 2] >> (4 * (ib & 1))) & 0xF) | (((sh[k] >> (2 * ib)) & 3) << 4);
                __m128i r = _mm_loadu_si128((const __m128i *)(qs[k] + 16 * ib));
                __m256i wv = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_shuffle_epi8(lut, _mm_and_si128(r, mask0f))),
                    _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(r, 4), mask0f)), 1);
                sumi[k] = _mm256_add_epi32(sumi[k], _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(wv), _mm256_sign_epi8(x32, wv)), _mm256_set1_epi16((int16_t)(ls - 32))));
            }
        }
        for (int k = 0; k < 4; ++k) {
            acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(d[k] * xd), _mm256_cvtepi32_ps(sumi[k]), acc[k]);
        }
    }
    for (int k = 0; k < 4; ++k) out[k] = hsum256_ps(acc[k]);
}

static void dot_q4_k_q8k_r4(const uint8_t *w[4], const chud_block_q8_k *X, uint32_t cols, float out[4]) {
    const uint32_t nb = cols / 256;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    float acc_min[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t b = 0; b < nb; ++b) {
        const chud_block_q8_k *xb = &X[b];
        const float xd = xb->d;
        const uint8_t *scales[4], *qs[4];
        float d[4], dmin[4];
        for (int k = 0; k < 4; ++k) {
            const uint8_t *bk = w[k] + (size_t)b * 144;
            uint16_t dh, dminh; memcpy(&dh, bk, 2); memcpy(&dminh, bk + 2, 2);
            d[k] = fp16_to_fp32(dh); dmin[k] = fp16_to_fp32(dminh);
            scales[k] = bk + 4; qs[k] = bk + 16;
        }
        __m256i sumi[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256()};
        int32_t smin[4] = {0, 0, 0, 0};
        for (int j = 0; j < 4; ++j) {
            __m256i x_lo = _mm256_loadu_si256((const __m256i *)(xb->qs + 64 * j +  0));
            __m256i x_hi = _mm256_loadu_si256((const __m256i *)(xb->qs + 64 * j + 32));
            int32_t bs_lo = (int32_t)xb->bsums[4 * j + 0] + (int32_t)xb->bsums[4 * j + 1];
            int32_t bs_hi = (int32_t)xb->bsums[4 * j + 2] + (int32_t)xb->bsums[4 * j + 3];
            for (int k = 0; k < 4; ++k) {
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4(2 * j + 0, scales[k], &sc0, &m0);
                get_scale_min_k4(2 * j + 1, scales[k], &sc1, &m1);
                __m256i raw = _mm256_loadu_si256((const __m256i *)(qs[k] + 32 * j));
                __m256i q_lo = _mm256_and_si256(raw, mask0f);
                __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f);
                sumi[k] = _mm256_add_epi32(sumi[k], _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, x_lo), _mm256_set1_epi16((int16_t)sc0)));
                sumi[k] = _mm256_add_epi32(sumi[k], _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, x_hi), _mm256_set1_epi16((int16_t)sc1)));
                smin[k] += (int32_t)m0 * bs_lo + (int32_t)m1 * bs_hi;
            }
        }
        for (int k = 0; k < 4; ++k) {
            acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(d[k] * xd), _mm256_cvtepi32_ps(sumi[k]), acc[k]);
            acc_min[k] -= (dmin[k] * xd) * (float)smin[k];
        }
    }
    for (int k = 0; k < 4; ++k) out[k] = hsum256_ps(acc[k]) + acc_min[k];
}

static inline void dispatch_q8k_r4(
    uint32_t format_id, const uint8_t *w[4], const chud_block_q8_k *X, uint32_t cols, float out[4]
) {
    if (format_id == FMT_IQ3_XXS)      dot_iq3_xxs_q8k_r4(w, X, cols, out);
    else if (format_id == FMT_IQ3_S)   dot_iq3_s_q8k_r4(w, X, cols, out);
    else if (format_id == FMT_IQ4_XS)  dot_iq4_xs_q8k_r4(w, X, cols, out);
    else                               dot_q4_k_q8k_r4(w, X, cols, out);
}

static inline int format_has_q8k_r2(uint32_t format_id) {
    return (format_id == FMT_IQ3_XXS || format_id == FMT_IQ3_S ||
            format_id == FMT_IQ4_XS  || format_id == FMT_Q4_K);
}

static inline void dispatch_q8k_r2(
    uint32_t format_id, const uint8_t *rp0, const uint8_t *rp1,
    const chud_block_q8_k *const *X_ptrs, uint32_t cols, uint32_t m, float *o0, float *o1
) {
    if (m == 1) {
        if (format_id == FMT_IQ3_XXS)      dot_iq3_xxs_q8k_r2_m1(rp0, rp1, X_ptrs, cols, o0, o1);
        else if (format_id == FMT_IQ3_S)   dot_iq3_s_q8k_r2_m1(rp0, rp1, X_ptrs, cols, o0, o1);
        else if (format_id == FMT_IQ4_XS)  dot_iq4_xs_q8k_r2_m1(rp0, rp1, X_ptrs, cols, o0, o1);
        else                               dot_q4_k_q8k_r2_m1(rp0, rp1, X_ptrs, cols, o0, o1);
    } else {
        if (format_id == FMT_IQ3_XXS)      dot_iq3_xxs_q8k_r2_m2(rp0, rp1, X_ptrs, cols, o0, o1);
        else if (format_id == FMT_IQ3_S)   dot_iq3_s_q8k_r2_m2(rp0, rp1, X_ptrs, cols, o0, o1);
        else if (format_id == FMT_IQ4_XS)  dot_iq4_xs_q8k_r2_m2(rp0, rp1, X_ptrs, cols, o0, o1);
        else                               dot_q4_k_q8k_r2_m2(rp0, rp1, X_ptrs, cols, o0, o1);
    }
}

// Single-token Q8_K GEMV over [row_start, row_end) with optional scale + accumulate (B=1 decode misses!)
void chud_avx2_gemv_q8k_rows(
    uint32_t format_id,
    const void *w_base,
    const void *x_q8,
    float *y,
    uint32_t row_start,
    uint32_t row_end,
    uint32_t cols,
    float scale,
    uint32_t accumulate
) {
    const uint8_t *base = (const uint8_t *)w_base;
    const size_t stride = format_row_bytes(format_id, cols);
    const chud_block_q8_k *xp = (const chud_block_q8_k *)x_q8;
    uint32_t r = row_start;
    if (format_has_q8k_r2(format_id)) {
        for (; r + 3 < row_end; r += 4) {
            const uint8_t *rp0 = base + (size_t)r * stride;
            const uint8_t *w4[4] = {rp0, rp0 + stride, rp0 + 2 * stride, rp0 + 3 * stride};
            if (r + 7 < row_end) {
                for (int k = 0; k < 4; ++k) {
                    const uint8_t *pf = rp0 + (size_t)(4 + k) * stride;
                    _mm_prefetch((const char *)(pf), _MM_HINT_T0);
                    _mm_prefetch((const char *)(pf + 128), _MM_HINT_T0);
                }
            }
            float v4[4];
            dispatch_q8k_r4(format_id, w4, xp, cols, v4);
            if (accumulate) {
                for (int k = 0; k < 4; ++k) y[r + k] += v4[k] * scale;
            } else {
                for (int k = 0; k < 4; ++k) y[r + k]  = v4[k] * scale;
            }
        }
        for (; r + 1 < row_end; r += 2) {
            const uint8_t *rp0 = base + (size_t)r * stride;
            const uint8_t *rp1 = rp0 + stride;
            if (r + 3 < row_end) {
                const uint8_t *pf0 = rp0 + 2 * stride;
                const uint8_t *pf1 = rp0 + 3 * stride;
                _mm_prefetch((const char *)(pf0), _MM_HINT_T0);
                _mm_prefetch((const char *)(pf0 + 128), _MM_HINT_T0);
                _mm_prefetch((const char *)(pf1), _MM_HINT_T0);
                _mm_prefetch((const char *)(pf1 + 128), _MM_HINT_T0);
            }
            float v0 = 0.0f, v1 = 0.0f;
            dispatch_q8k_r2(format_id, rp0, rp1, &xp, cols, 1, &v0, &v1);
            v0 *= scale; v1 *= scale;
            if (accumulate) { y[r] += v0; y[r + 1] += v1; }
            else            { y[r]  = v0; y[r + 1]  = v1; }
        }
    }
    for (; r < row_end; ++r) {
        const uint8_t *rp = base + (size_t)r * stride;
        if (r + 2 < row_end) {
            const uint8_t *pf = rp + 2 * stride;
            _mm_prefetch((const char *)(pf), _MM_HINT_T0);
            _mm_prefetch((const char *)(pf + 64), _MM_HINT_T0);
            _mm_prefetch((const char *)(pf + 128), _MM_HINT_T0);
            _mm_prefetch((const char *)(pf + 192), _MM_HINT_T0);
        }
        float v = 0.0f;
        dispatch_q8k_tile(format_id, rp, &xp, cols, 1, &v);
        v *= scale;
        if (accumulate) y[r] += v;
        else y[r] = v;
    }
}

// Indexed multi-token Q8_K GEMM over [row_start, row_end):
// If tok_indices != NULL, token t reads x_q8_pool[tok_indices[t] * (cols/256)] (zero copy!).
// If tok_indices == NULL, token t reads contiguous x_q8_pool[t * (cols/256)].
// Y layout: [batch_m, total_rows] contiguous.
void chud_avx2_gemm_q8k_indexed_rows(
    uint32_t format_id,
    const void *w_base,
    const void *x_q8_pool,
    const uint16_t *tok_indices,
    float *Y,
    uint32_t total_rows,
    uint32_t row_start,
    uint32_t row_end,
    uint32_t cols,
    uint32_t batch_m
) {
    if (batch_m == 0 || row_start >= row_end) return;
    const uint8_t *base = (const uint8_t *)w_base;
    const size_t stride = format_row_bytes(format_id, cols);
    const chud_block_q8_k *pool = (const chud_block_q8_k *)x_q8_pool;
    const size_t nb = (size_t)(cols / 256);

    if ((batch_m == 1 || batch_m == 2) && format_has_q8k_r2(format_id)) {
        const chud_block_q8_k *ptrs[2];
        ptrs[0] = pool + (tok_indices ? (size_t)tok_indices[0] : (size_t)0) * nb;
        if (batch_m == 2) {
            ptrs[1] = pool + (tok_indices ? (size_t)tok_indices[1] : (size_t)1) * nb;
        }
        uint32_t r = row_start;
        if (batch_m == 1) {
            for (; r + 3 < row_end; r += 4) {
                const uint8_t *rp0 = base + (size_t)r * stride;
                const uint8_t *w4[4] = {rp0, rp0 + stride, rp0 + 2 * stride, rp0 + 3 * stride};
                if (r + 7 < row_end) {
                    for (int k = 0; k < 4; ++k) {
                        const uint8_t *pf = rp0 + (size_t)(4 + k) * stride;
                        _mm_prefetch((const char *)(pf), _MM_HINT_T0);
                        _mm_prefetch((const char *)(pf + 128), _MM_HINT_T0);
                    }
                }
                float y4[4];
                dispatch_q8k_r4(format_id, w4, ptrs[0], cols, y4);
                Y[r + 0] = y4[0]; Y[r + 1] = y4[1]; Y[r + 2] = y4[2]; Y[r + 3] = y4[3];
            }
        }
        for (; r + 1 < row_end; r += 2) {
            const uint8_t *rp0 = base + (size_t)r * stride;
            const uint8_t *rp1 = rp0 + stride;
            if (r + 3 < row_end) {
                const uint8_t *pf0 = rp0 + 2 * stride;
                const uint8_t *pf1 = rp0 + 3 * stride;
                _mm_prefetch((const char *)(pf0), _MM_HINT_T0);
                _mm_prefetch((const char *)(pf0 + 128), _MM_HINT_T0);
                _mm_prefetch((const char *)(pf1), _MM_HINT_T0);
                _mm_prefetch((const char *)(pf1 + 128), _MM_HINT_T0);
            }
            float y0[2] = {0.0f, 0.0f}, y1[2] = {0.0f, 0.0f};
            dispatch_q8k_r2(format_id, rp0, rp1, ptrs, cols, batch_m, y0, y1);
            Y[r]     = y0[0];
            Y[r + 1] = y1[0];
            if (batch_m == 2) {
                Y[(size_t)total_rows + r]     = y0[1];
                Y[(size_t)total_rows + r + 1] = y1[1];
            }
        }
        if (r < row_end) {
            float tmp[2] = {0.0f, 0.0f};
            dispatch_q8k_tile(format_id, base + (size_t)r * stride, ptrs, cols, batch_m, tmp);
            Y[r] = tmp[0];
            if (batch_m == 2) Y[(size_t)total_rows + r] = tmp[1];
        }
        return;
    }

    for (uint32_t r = row_start; r < row_end; ++r) {
        const uint8_t *rp = base + (size_t)r * stride;
        if (r + 2 < row_end) {
            const uint8_t *pf = rp + 2 * stride;
            _mm_prefetch((const char *)(pf), _MM_HINT_T0);
            _mm_prefetch((const char *)(pf + 64), _MM_HINT_T0);
            _mm_prefetch((const char *)(pf + 128), _MM_HINT_T0);
            _mm_prefetch((const char *)(pf + 192), _MM_HINT_T0);
        }
        uint32_t t = 0;
        while (t < batch_m) {
            uint32_t m = batch_m - t;
            if (m > 4) m = 4;
            const chud_block_q8_k *ptrs[4];
            for (uint32_t k = 0; k < m; ++k) {
                size_t tid = tok_indices ? (size_t)tok_indices[t + k] : (size_t)(t + k);
                ptrs[k] = pool + tid * nb;
            }
            float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            dispatch_q8k_tile(format_id, rp, ptrs, cols, m, tmp);
            for (uint32_t k = 0; k < m; ++k) {
                Y[(size_t)(t + k) * total_rows + r] = tmp[k];
            }
            t += m;
        }
    }
}

// Fast 8-wide AVX2 expf(x) (Cody-Waite range reduction + degree-5 polynomial, max rel err < 1e-6)
static inline __m256 avx2_expf_ps(__m256 x) {
    const __m256 lo = _mm256_set1_ps(-88.3762626647949f);
    const __m256 hi = _mm256_set1_ps( 88.3762626647949f);
    x = _mm256_max_ps(lo, _mm256_min_ps(hi, x));
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    __m256i emm0 = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(emm0));
}

// AVX2 in-place SwiGLU: gate[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]
void chud_avx2_swiglu_f32(float *gate_io, const float *up, uint32_t n) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg0 = _mm256_set1_ps(-0.0f);
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 g = _mm256_loadu_ps(gate_io + i);
        __m256 u = _mm256_loadu_ps(up + i);
        __m256 e = avx2_expf_ps(_mm256_xor_ps(g, neg0));
        __m256 silu = _mm256_div_ps(g, _mm256_add_ps(one, e));
        _mm256_storeu_ps(gate_io + i, _mm256_mul_ps(silu, u));
    }
    for (; i < n; ++i) {
        float gv = gate_io[i];
        gate_io[i] = (gv / (1.0f + expf(-gv))) * up[i];
    }
}

// Fused gate + up + SwiGLU over [row_start, row_end) with optional SiLU-gated `up` row skipping:
// When gate_skip_thresh > -99.0f:
//   1. Computes gate[row_start..row_end) with 4-row/2-row AVX2 Q8_K.
//   2. Any row where all tokens have gate <= gate_skip_thresh (silu(gate) ~ 0) is zeroed and skipped
//      in `up` completely — saving DDR4 weight reads for dead SwiGLU rows!
//   3. Evaluates `up` ONLY on active rows using packed 4-row/2-row AVX2 Q8_K, then runs AVX2 SwiGLU.
void chud_avx2_gemm_q8k_gu_swiglu_indexed_rows(
    uint32_t format_id,
    const void *gate_base,
    const void *up_base,
    const void *x_q8_pool,
    const uint16_t *tok_indices,
    float *G_out,
    float *U_tmp,
    uint32_t total_rows,
    uint32_t row_start,
    uint32_t row_end,
    uint32_t cols,
    uint32_t batch_m,
    float gate_skip_thresh
) {
    if (batch_m == 0 || row_start >= row_end) return;
    const uint32_t n_rows = row_end - row_start;
    if (gate_skip_thresh > -99.0f && n_rows <= 1024 && (batch_m == 1 || batch_m == 2)) {
        // 1. Compute gate rows
        chud_avx2_gemm_q8k_indexed_rows(format_id, gate_base, x_q8_pool, tok_indices, G_out, total_rows, row_start, row_end, cols, batch_m);
        // 2. Collect rows where at least one token survives the SiLU gate threshold
        uint32_t act_rows[1024];
        uint32_t n_act = 0;
        if (batch_m == 1) {
            for (uint32_t r = row_start; r < row_end; ++r) {
                if (G_out[r] > gate_skip_thresh) {
                    act_rows[n_act++] = r;
                } else {
                    G_out[r] = 0.0f;
                    U_tmp[r] = 0.0f;
                }
            }
        } else {
            for (uint32_t r = row_start; r < row_end; ++r) {
                if (G_out[r] > gate_skip_thresh || G_out[(size_t)total_rows + r] > gate_skip_thresh) {
                    act_rows[n_act++] = r;
                } else {
                    G_out[r] = 0.0f; G_out[(size_t)total_rows + r] = 0.0f;
                    U_tmp[r] = 0.0f; U_tmp[(size_t)total_rows + r] = 0.0f;
                }
            }
        }
        // 3. Evaluate `up` ONLY on active rows
        if (n_act > 0) {
            const uint8_t *ub = (const uint8_t *)up_base;
            const size_t stride = format_row_bytes(format_id, cols);
            const chud_block_q8_k *pool = (const chud_block_q8_k *)x_q8_pool;
            const size_t nb = (size_t)(cols / 256);
            const chud_block_q8_k *ptrs[2];
            ptrs[0] = pool + (tok_indices ? (size_t)tok_indices[0] : (size_t)0) * nb;
            if (batch_m == 2) {
                ptrs[1] = pool + (tok_indices ? (size_t)tok_indices[1] : (size_t)1) * nb;
            }
            uint32_t k = 0;
            if (format_has_q8k_r2(format_id)) {
                if (batch_m == 1) {
                    for (; k + 3 < n_act; k += 4) {
                        const uint8_t *w4[4] = {
                            ub + (size_t)act_rows[k + 0] * stride,
                            ub + (size_t)act_rows[k + 1] * stride,
                            ub + (size_t)act_rows[k + 2] * stride,
                            ub + (size_t)act_rows[k + 3] * stride,
                        };
                        if (k + 7 < n_act) {
                            for (int p = 0; p < 4; ++p) {
                                const uint8_t *pf = ub + (size_t)act_rows[k + 4 + p] * stride;
                                _mm_prefetch((const char *)(pf), _MM_HINT_T0);
                                _mm_prefetch((const char *)(pf + 128), _MM_HINT_T0);
                            }
                        }
                        float u4[4];
                        dispatch_q8k_r4(format_id, w4, ptrs[0], cols, u4);
                        U_tmp[act_rows[k + 0]] = u4[0];
                        U_tmp[act_rows[k + 1]] = u4[1];
                        U_tmp[act_rows[k + 2]] = u4[2];
                        U_tmp[act_rows[k + 3]] = u4[3];
                    }
                }
                for (; k + 1 < n_act; k += 2) {
                    const uint8_t *rp0 = ub + (size_t)act_rows[k + 0] * stride;
                    const uint8_t *rp1 = ub + (size_t)act_rows[k + 1] * stride;
                    if (k + 3 < n_act) {
                        _mm_prefetch((const char *)(ub + (size_t)act_rows[k + 2] * stride), _MM_HINT_T0);
                        _mm_prefetch((const char *)(ub + (size_t)act_rows[k + 3] * stride), _MM_HINT_T0);
                    }
                    float u0[2] = {0.0f, 0.0f}, u1[2] = {0.0f, 0.0f};
                    dispatch_q8k_r2(format_id, rp0, rp1, ptrs, cols, batch_m, u0, u1);
                    U_tmp[act_rows[k + 0]] = u0[0];
                    U_tmp[act_rows[k + 1]] = u1[0];
                    if (batch_m == 2) {
                        U_tmp[(size_t)total_rows + act_rows[k + 0]] = u0[1];
                        U_tmp[(size_t)total_rows + act_rows[k + 1]] = u1[1];
                    }
                }
            }
            for (; k < n_act; ++k) {
                float tmp[2] = {0.0f, 0.0f};
                dispatch_q8k_tile(format_id, ub + (size_t)act_rows[k] * stride, ptrs, cols, batch_m, tmp);
                U_tmp[act_rows[k]] = tmp[0];
                if (batch_m == 2) U_tmp[(size_t)total_rows + act_rows[k]] = tmp[1];
            }
        }
        // 4. Vectorized SwiGLU (skipped rows have G=0, U=0 -> exact 0)
        for (uint32_t t = 0; t < batch_m; ++t) {
            chud_avx2_swiglu_f32(G_out + (size_t)t * total_rows + row_start, U_tmp + (size_t)t * total_rows + row_start, n_rows);
        }
        return;
    }

    if ((batch_m == 1 || batch_m == 2) && format_has_q8k_r2(format_id)) {
        const uint8_t *gb = (const uint8_t *)gate_base;
        const uint8_t *ub = (const uint8_t *)up_base;
        const size_t stride = format_row_bytes(format_id, cols);
        const chud_block_q8_k *pool = (const chud_block_q8_k *)x_q8_pool;
        const size_t nb = (size_t)(cols / 256);
        const chud_block_q8_k *ptrs[2];
        ptrs[0] = pool + (tok_indices ? (size_t)tok_indices[0] : (size_t)0) * nb;
        if (batch_m == 2) {
            ptrs[1] = pool + (tok_indices ? (size_t)tok_indices[1] : (size_t)1) * nb;
        }
        uint32_t r = row_start;
        if (batch_m == 1) {
            for (; r + 1 < row_end; r += 2) {
                const uint8_t *gp0 = gb + (size_t)r * stride;
                const uint8_t *up0 = ub + (size_t)r * stride;
                if (r + 3 < row_end) {
                    _mm_prefetch((const char *)(gp0 + 2 * stride), _MM_HINT_T0);
                    _mm_prefetch((const char *)(gp0 + 3 * stride), _MM_HINT_T0);
                    _mm_prefetch((const char *)(up0 + 2 * stride), _MM_HINT_T0);
                    _mm_prefetch((const char *)(up0 + 3 * stride), _MM_HINT_T0);
                }
                const uint8_t *w4[4] = {gp0, gp0 + stride, up0, up0 + stride};
                float o4[4];
                dispatch_q8k_r4(format_id, w4, ptrs[0], cols, o4);
                G_out[r]     = o4[0]; G_out[r + 1] = o4[1];
                U_tmp[r]     = o4[2]; U_tmp[r + 1] = o4[3];
            }
            if (r < row_end) {
                float gv = 0.0f, uv = 0.0f;
                dispatch_q8k_r2(format_id, gb + (size_t)r * stride, ub + (size_t)r * stride, ptrs, cols, 1, &gv, &uv);
                G_out[r] = gv; U_tmp[r] = uv;
            }
            chud_avx2_swiglu_f32(G_out + row_start, U_tmp + row_start, row_end - row_start);
            return;
        } else {
            for (; r < row_end; ++r) {
                const uint8_t *gp = gb + (size_t)r * stride;
                const uint8_t *up = ub + (size_t)r * stride;
                if (r + 2 < row_end) {
                    _mm_prefetch((const char *)(gp + 2 * stride), _MM_HINT_T0);
                    _mm_prefetch((const char *)(up + 2 * stride), _MM_HINT_T0);
                }
                float gv[2] = {0.0f, 0.0f}, uv[2] = {0.0f, 0.0f};
                dispatch_q8k_r2(format_id, gp, up, ptrs, cols, 2, gv, uv);
                G_out[r] = gv[0]; G_out[(size_t)total_rows + r] = gv[1];
                U_tmp[r] = uv[0]; U_tmp[(size_t)total_rows + r] = uv[1];
            }
            chud_avx2_swiglu_f32(G_out + row_start, U_tmp + row_start, row_end - row_start);
            chud_avx2_swiglu_f32(G_out + total_rows + row_start, U_tmp + total_rows + row_start, row_end - row_start);
            return;
        }
    }
    chud_avx2_gemm_q8k_indexed_rows(format_id, gate_base, x_q8_pool, tok_indices, G_out, total_rows, row_start, row_end, cols, batch_m);
    chud_avx2_gemm_q8k_indexed_rows(format_id, up_base,   x_q8_pool, tok_indices, U_tmp, total_rows, row_start, row_end, cols, batch_m);
    for (uint32_t t = 0; t < batch_m; ++t) {
        chud_avx2_swiglu_f32(G_out + (size_t)t * total_rows + row_start, U_tmp + (size_t)t * total_rows + row_start, row_end - row_start);
    }
}

// AVX2 weighted accumulate: dst[0..n) += weight * src[0..n)
void chud_avx2_axpy_f32(float *dst, const float *src, float weight, uint32_t n) {
    const __m256 vw = _mm256_set1_ps(weight);
    uint32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 d0 = _mm256_loadu_ps(dst + i);
        __m256 d1 = _mm256_loadu_ps(dst + i + 8);
        d0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + i), d0);
        d1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + i + 8), d1);
        _mm256_storeu_ps(dst + i, d0);
        _mm256_storeu_ps(dst + i + 8, d1);
    }
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + i), _mm256_loadu_ps(dst + i)));
    }
    for (; i < n; ++i) dst[i] += weight * src[i];
}
