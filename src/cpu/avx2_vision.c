// Zen 3 AVX2 kernels for the CPU vision encoder (Qwen3-VL style ViT + 2x2 patch merger).
//
// Everything is FP32 math on BF16 weights. The weights stay in the mmapped safetensors in their native
// PyTorch [out][in] layout; each GEMM task packs the slice of rows it needs into 16-wide FP32 panels in a
// thread-local scratch buffer (BLIS-style "pack B"), so no repacked copy of the 850 MiB tower is kept in RAM.
//
//   C[m][n] = sum_k A[m][k] * B[n][k]  (+ bias[n], optional GELU)
//
// One task computes a rectangle C[m0:m1, n0:n1] with n1 - n0 <= VIS_NB. The caller splits the output into
// tasks and runs them on its thread pool.

#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define VIS_KC 256  // k-block: a 16-wide panel slice is 16 KiB, the 6-row A slice 6 KiB
#define VIS_NB 128  // max output columns per task (8 panels -> 128 KiB packed per k-block)
#define VIS_MR 6
#define VIS_NR 16

enum { VIS_ACT_NONE = 0, VIS_ACT_GELU_TANH = 1, VIS_ACT_GELU_ERF = 2 };

// ---- thread-local scratch ----

static __thread float *tls_buf[2];
static __thread size_t tls_cap[2];

static float *scratch(int slot, size_t n_floats) {
    if (tls_cap[slot] < n_floats) {
        free(tls_buf[slot]);
        size_t cap = n_floats + (n_floats >> 2);
        tls_buf[slot] = (float *)aligned_alloc(64, ((cap * sizeof(float)) + 63) & ~(size_t)63);
        tls_cap[slot] = tls_buf[slot] ? cap : 0;
    }
    return tls_buf[slot];
}

// ---- vector math ----

// exp(x) for x in roughly [-88, 88] (Cephes polynomial, ~1 ulp in the useful range).
static inline __m256 exp256(__m256 x) {
    const __m256 hi = _mm256_set1_ps(88.3762626647949f);
    const __m256 lo = _mm256_set1_ps(-88.3762626647949f);
    x = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
    __m256 fx = _mm256_fmadd_ps(x, _mm256_set1_ps(1.44269504088896341f), _mm256_set1_ps(0.5f));
    fx = _mm256_floor_ps(fx);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), x);
    __m256 y = _mm256_set1_ps(1.9875691500E-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894E-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459E-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201E-1f));
    __m256 x2 = _mm256_mul_ps(x, x);
    y = _mm256_fmadd_ps(y, x2, _mm256_add_ps(x, _mm256_set1_ps(1.0f)));
    __m256i e = _mm256_add_epi32(_mm256_cvttps_epi32(fx), _mm256_set1_epi32(127));
    e = _mm256_slli_epi32(e, 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(e));
}

// gelu_pytorch_tanh(x) = 0.5 x (1 + tanh(u)) = x * sigmoid(2u),  u = sqrt(2/pi) (x + 0.044715 x^3)
static inline __m256 gelu_tanh256(__m256 x) {
    __m256 x3 = _mm256_mul_ps(_mm256_mul_ps(x, x), x);
    __m256 u2 = _mm256_mul_ps(_mm256_fmadd_ps(x3, _mm256_set1_ps(0.044715f), x), _mm256_set1_ps(-1.5957691216057308f));
    __m256 den = _mm256_add_ps(_mm256_set1_ps(1.0f), exp256(u2));
    return _mm256_div_ps(x, den);
}

static inline float gelu_tanh1(float x) {
    float u = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(u));
}

static inline float gelu_erf1(float x) { return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f)); }

static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// ---- 6x16 micro-kernel ----

// C[6][16] (+)= A[6][kc] * P[kc][16]
static inline void ukern_6x16(int kc, const float *a, int lda, const float *p, float *c, int ldc, int accum) {
    __m256 c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
    if (accum) {
        c00 = _mm256_loadu_ps(c + 0 * ldc); c01 = _mm256_loadu_ps(c + 0 * ldc + 8);
        c10 = _mm256_loadu_ps(c + 1 * ldc); c11 = _mm256_loadu_ps(c + 1 * ldc + 8);
        c20 = _mm256_loadu_ps(c + 2 * ldc); c21 = _mm256_loadu_ps(c + 2 * ldc + 8);
        c30 = _mm256_loadu_ps(c + 3 * ldc); c31 = _mm256_loadu_ps(c + 3 * ldc + 8);
        c40 = _mm256_loadu_ps(c + 4 * ldc); c41 = _mm256_loadu_ps(c + 4 * ldc + 8);
        c50 = _mm256_loadu_ps(c + 5 * ldc); c51 = _mm256_loadu_ps(c + 5 * ldc + 8);
    } else {
        c00 = c01 = c10 = c11 = c20 = c21 = c30 = c31 = c40 = c41 = c50 = c51 = _mm256_setzero_ps();
    }
    const float *a0 = a, *a1 = a + lda, *a2 = a + 2 * lda, *a3 = a + 3 * lda, *a4 = a + 4 * lda, *a5 = a + 5 * lda;
    for (int k = 0; k < kc; ++k) {
        __m256 b0 = _mm256_load_ps(p);
        __m256 b1 = _mm256_load_ps(p + 8);
        p += 16;
        __m256 t;
        t = _mm256_broadcast_ss(a0 + k); c00 = _mm256_fmadd_ps(t, b0, c00); c01 = _mm256_fmadd_ps(t, b1, c01);
        t = _mm256_broadcast_ss(a1 + k); c10 = _mm256_fmadd_ps(t, b0, c10); c11 = _mm256_fmadd_ps(t, b1, c11);
        t = _mm256_broadcast_ss(a2 + k); c20 = _mm256_fmadd_ps(t, b0, c20); c21 = _mm256_fmadd_ps(t, b1, c21);
        t = _mm256_broadcast_ss(a3 + k); c30 = _mm256_fmadd_ps(t, b0, c30); c31 = _mm256_fmadd_ps(t, b1, c31);
        t = _mm256_broadcast_ss(a4 + k); c40 = _mm256_fmadd_ps(t, b0, c40); c41 = _mm256_fmadd_ps(t, b1, c41);
        t = _mm256_broadcast_ss(a5 + k); c50 = _mm256_fmadd_ps(t, b0, c50); c51 = _mm256_fmadd_ps(t, b1, c51);
    }
    _mm256_storeu_ps(c + 0 * ldc, c00); _mm256_storeu_ps(c + 0 * ldc + 8, c01);
    _mm256_storeu_ps(c + 1 * ldc, c10); _mm256_storeu_ps(c + 1 * ldc + 8, c11);
    _mm256_storeu_ps(c + 2 * ldc, c20); _mm256_storeu_ps(c + 2 * ldc + 8, c21);
    _mm256_storeu_ps(c + 3 * ldc, c30); _mm256_storeu_ps(c + 3 * ldc + 8, c31);
    _mm256_storeu_ps(c + 4 * ldc, c40); _mm256_storeu_ps(c + 4 * ldc + 8, c41);
    _mm256_storeu_ps(c + 5 * ldc, c50); _mm256_storeu_ps(c + 5 * ldc + 8, c51);
}

// Partial tile (mr < 6 rows and/or nr < 16 columns): run the full kernel on zero-padded copies.
static void ukern_edge(int mr, int nr, int kc, const float *a, int lda, const float *p, float *c, int ldc, int accum) {
    float abuf[VIS_MR * VIS_KC];
    float cbuf[VIS_MR * VIS_NR];
    memset(abuf, 0, sizeof(abuf));
    memset(cbuf, 0, sizeof(cbuf));
    for (int i = 0; i < mr; ++i) {
        memcpy(abuf + i * kc, a + (size_t)i * lda, (size_t)kc * sizeof(float));
        if (accum) memcpy(cbuf + i * VIS_NR, c + (size_t)i * ldc, (size_t)nr * sizeof(float));
    }
    ukern_6x16(kc, abuf, kc, p, cbuf, VIS_NR, accum);
    for (int i = 0; i < mr; ++i) memcpy(c + (size_t)i * ldc, cbuf + i * VIS_NR, (size_t)nr * sizeof(float));
}

// Pack rows [n0, n0+nb) x cols [k0, k0+kc) of B ([N][ldb], row n = output column) into panels
// out[p][k][j] = B[n0 + 16p + j][k0 + k], zero for n >= n_total.
static void pack_panels(const void *B, int b_bf16, int ldb, int n0, int nb, int n_total, int k0, int kc, float *out) {
    int n_panels = (nb + VIS_NR - 1) / VIS_NR;
    for (int pi = 0; pi < n_panels; ++pi) {
        float *dst = out + (size_t)pi * kc * VIS_NR;
        for (int j = 0; j < VIS_NR; ++j) {
            int n = n0 + pi * VIS_NR + j;
            if (n >= n0 + nb || n >= n_total) {
                for (int k = 0; k < kc; ++k) dst[k * VIS_NR + j] = 0.0f;
                continue;
            }
            if (b_bf16) {
                const uint16_t *src = (const uint16_t *)B + (size_t)n * ldb + k0;
                int k = 0;
                for (; k + 8 <= kc; k += 8) {
                    __m128i h = _mm_loadu_si128((const __m128i *)(src + k));
                    __m256 f = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
                    float tmp[8];
                    _mm256_storeu_ps(tmp, f);
                    for (int t = 0; t < 8; ++t) dst[(k + t) * VIS_NR + j] = tmp[t];
                }
                for (; k < kc; ++k) dst[k * VIS_NR + j] = bf16_to_f32(src[k]);
            } else {
                const float *src = (const float *)B + (size_t)n * ldb + k0;
                for (int k = 0; k < kc; ++k) dst[k * VIS_NR + j] = src[k];
            }
        }
    }
}

static void apply_epilogue(float *C, int ldc, int m0, int m1, int n0, int n1, const float *bias, int act) {
    for (int m = m0; m < m1; ++m) {
        float *row = C + (size_t)m * ldc;
        int n = n0;
        if (act == VIS_ACT_GELU_TANH) {
            for (; n + 8 <= n1; n += 8) {
                __m256 v = _mm256_loadu_ps(row + n);
                if (bias) v = _mm256_add_ps(v, _mm256_loadu_ps(bias + n));
                _mm256_storeu_ps(row + n, gelu_tanh256(v));
            }
            for (; n < n1; ++n) row[n] = gelu_tanh1(row[n] + (bias ? bias[n] : 0.0f));
        } else if (act == VIS_ACT_GELU_ERF) {
            for (; n < n1; ++n) row[n] = gelu_erf1(row[n] + (bias ? bias[n] : 0.0f));
        } else if (bias) {
            for (; n + 8 <= n1; n += 8) _mm256_storeu_ps(row + n, _mm256_add_ps(_mm256_loadu_ps(row + n), _mm256_loadu_ps(bias + n)));
            for (; n < n1; ++n) row[n] += bias[n];
        }
    }
}

// C[m0:m1, n0:n1] = A[m0:m1, :K] * B[n0:n1, :K]^T (+ bias, act).  n1 - n0 <= VIS_NB.
// B is BF16 (b_bf16 = 1) or FP32, row stride ldb elements; n_total bounds the valid rows of B.
// accum_c: add to the existing C (fused residual) instead of overwriting it.
void chud_vis_gemm_task(const float *A, int lda, const void *B, int b_bf16, int ldb, int n_total, const float *bias,
                        int act, float *C, int ldc, int K, int m0, int m1, int n0, int n1, int accum_c) {
    int nb = n1 - n0;
    if (nb <= 0 || m1 <= m0) return;
    if (nb > VIS_NB) nb = VIS_NB;
    int n_panels = (nb + VIS_NR - 1) / VIS_NR;
    float *pk = scratch(0, (size_t)n_panels * VIS_KC * VIS_NR);
    if (!pk) return;
    for (int k0 = 0; k0 < K; k0 += VIS_KC) {
        int kc = K - k0 < VIS_KC ? K - k0 : VIS_KC;
        int accum = k0 > 0 || accum_c;
        pack_panels(B, b_bf16, ldb, n0, nb, n_total, k0, kc, pk);
        for (int pi = 0; pi < n_panels; ++pi) {
            const float *p = pk + (size_t)pi * kc * VIS_NR;
            int nc0 = n0 + pi * VIS_NR;
            int nr = n0 + nb - nc0;
            if (nr > VIS_NR) nr = VIS_NR;
            for (int m = m0; m < m1; m += VIS_MR) {
                int mr = m1 - m < VIS_MR ? m1 - m : VIS_MR;
                const float *a = A + (size_t)m * lda + k0;
                float *c = C + (size_t)m * ldc + nc0;
                if (mr == VIS_MR && nr == VIS_NR) {
                    ukern_6x16(kc, a, lda, p, c, ldc, accum);
                } else {
                    ukern_edge(mr, nr, kc, a, lda, p, c, ldc, accum);
                }
            }
        }
    }
    apply_epilogue(C, ldc, m0, m1, n0, n0 + nb, bias, act);
}

// ---- row ops ----

// y = LayerNorm(x) * w + b over `dim`, rows [r0, r1). x and y may alias.
void chud_vis_layernorm_rows(const float *x, float *y, const float *w, const float *b, int dim, float eps, int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
        const float *xr = x + (size_t)r * dim;
        float *yr = y + (size_t)r * dim;
        __m256 s = _mm256_setzero_ps(), s2 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 8 <= dim; i += 8) {
            __m256 v = _mm256_loadu_ps(xr + i);
            s = _mm256_add_ps(s, v);
            s2 = _mm256_fmadd_ps(v, v, s2);
        }
        float sa[8], sb[8];
        _mm256_storeu_ps(sa, s);
        _mm256_storeu_ps(sb, s2);
        double sum = 0, sum2 = 0;
        for (int t = 0; t < 8; ++t) { sum += sa[t]; sum2 += sb[t]; }
        for (; i < dim; ++i) { sum += xr[i]; sum2 += (double)xr[i] * xr[i]; }
        double mean = sum / dim;
        double var = sum2 / dim - mean * mean;
        if (var < 0) var = 0;
        float inv = (float)(1.0 / sqrt(var + eps));
        float mu = (float)mean;
        for (i = 0; i < dim; ++i) yr[i] = (xr[i] - mu) * inv * w[i] + b[i];
    }
}

// 2-D vision RoPE (NeoX halves over the full head) on q and k of the fused qkv rows [r0, r1).
// cs[r][d] / sn[r][d], d < head_dim/2, hold cos/sin of the angle for pair (d, d + head_dim/2).
void chud_vis_rope_rows(float *qkv, int n_head, int head_dim, const float *cs, const float *sn, int r0, int r1) {
    int half = head_dim / 2;
    int d_model = n_head * head_dim;
    for (int r = r0; r < r1; ++r) {
        float *row = qkv + (size_t)r * 3 * d_model;
        const float *c = cs + (size_t)r * half;
        const float *s = sn + (size_t)r * half;
        for (int qk = 0; qk < 2; ++qk) {
            for (int h = 0; h < n_head; ++h) {
                float *v = row + qk * d_model + h * head_dim;
                for (int d = 0; d < half; ++d) {
                    float x0 = v[d], x1 = v[d + half];
                    v[d] = x0 * c[d] - x1 * s[d];
                    v[d + half] = x1 * c[d] + x0 * s[d];
                }
            }
        }
    }
}

// vt[h][d][t] = v of token t, head h, dim d (V transposed per head so P*V is a B^T GEMM). Heads [h0, h1).
void chud_vis_transpose_v(const float *qkv, float *vt, int n_tok, int n_head, int head_dim, int h0, int h1) {
    int d_model = n_head * head_dim;
    for (int h = h0; h < h1; ++h) {
        for (int t = 0; t < n_tok; ++t) {
            const float *v = qkv + (size_t)t * 3 * d_model + 2 * d_model + h * head_dim;
            for (int d = 0; d < head_dim; ++d) vt[((size_t)h * head_dim + d) * n_tok + t] = v[d];
        }
    }
}

// Full (non-causal) attention of one head for queries [q0, q1):
//   out[q][h*hd : (h+1)*hd] = softmax(scale * Q K^T) V
void chud_vis_attn_task(const float *qkv, const float *vt, float *out, int n_tok, int n_head, int head_dim, float scale,
                        int h, int q0, int q1) {
    int d_model = n_head * head_dim;
    int ld_qkv = 3 * d_model;
    int nq = q1 - q0;
    float *S = scratch(1, (size_t)nq * n_tok);
    if (!S) return;
    const float *Q = qkv + (size_t)q0 * ld_qkv + h * head_dim;
    const float *Kh = qkv + d_model + h * head_dim;
    for (int n0 = 0; n0 < n_tok; n0 += VIS_NB) {
        int n1 = n0 + VIS_NB < n_tok ? n0 + VIS_NB : n_tok;
        chud_vis_gemm_task(Q, ld_qkv, Kh, 0, ld_qkv, n_tok, NULL, VIS_ACT_NONE, S, n_tok, head_dim, 0, nq, n0, n1, 0);
    }
    const __m256 vscale = _mm256_set1_ps(scale);
    for (int i = 0; i < nq; ++i) {
        float *row = S + (size_t)i * n_tok;
        __m256 vm = _mm256_set1_ps(-INFINITY);
        int j = 0;
        for (; j + 8 <= n_tok; j += 8) vm = _mm256_max_ps(vm, _mm256_loadu_ps(row + j));
        float mt[8];
        _mm256_storeu_ps(mt, vm);
        float mx = mt[0];
        for (int t = 1; t < 8; ++t) mx = mt[t] > mx ? mt[t] : mx;
        for (; j < n_tok; ++j) mx = row[j] > mx ? row[j] : mx;
        __m256 vmx = _mm256_set1_ps(mx * scale);
        __m256 vs = _mm256_setzero_ps();
        j = 0;
        for (; j + 8 <= n_tok; j += 8) {
            __m256 e = exp256(_mm256_fmsub_ps(_mm256_loadu_ps(row + j), vscale, vmx));
            _mm256_storeu_ps(row + j, e);
            vs = _mm256_add_ps(vs, e);
        }
        float st[8];
        _mm256_storeu_ps(st, vs);
        float sum = 0;
        for (int t = 0; t < 8; ++t) sum += st[t];
        for (; j < n_tok; ++j) { row[j] = expf(row[j] * scale - mx * scale); sum += row[j]; }
        __m256 vinv = _mm256_set1_ps(1.0f / sum);
        j = 0;
        for (; j + 8 <= n_tok; j += 8) _mm256_storeu_ps(row + j, _mm256_mul_ps(_mm256_loadu_ps(row + j), vinv));
        for (; j < n_tok; ++j) row[j] *= 1.0f / sum;
    }
    const float *Vt = vt + (size_t)h * head_dim * n_tok;
    float *O = out + (size_t)q0 * d_model + h * head_dim;
    for (int n0 = 0; n0 < head_dim; n0 += VIS_NB) {
        int n1 = n0 + VIS_NB < head_dim ? n0 + VIS_NB : head_dim;
        chud_vis_gemm_task(S, n_tok, Vt, 0, n_tok, head_dim, NULL, VIS_ACT_NONE, O, d_model, n_tok, 0, nq, n0, n1, 0);
    }
}

// Plain reference GEMM for self-tests: C = A * B^T + bias (B BF16 or FP32).
void chud_vis_gemm_ref(const float *A, int lda, const void *B, int b_bf16, int ldb, const float *bias, float *C, int ldc,
                       int M, int N, int K) {
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double acc = bias ? bias[n] : 0.0;
            for (int k = 0; k < K; ++k) {
                float b = b_bf16 ? bf16_to_f32(((const uint16_t *)B)[(size_t)n * ldb + k]) : ((const float *)B)[(size_t)n * ldb + k];
                acc += (double)A[(size_t)m * lda + k] * b;
            }
            C[(size_t)m * ldc + n] = (float)acc;
        }
    }
}
