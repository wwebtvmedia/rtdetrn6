#include "aton_mve_asm.h"
#include <math.h>
#include <string.h>

#if !defined(__arm__) && !defined(__thumb__)
float aton_asm_dot_product_f32(const float *a, const float *b, int len)
{
    float sum = 0.0f;
    for (int i = 0; i < len; ++i) sum += a[i] * b[i];
    return sum;
}
void aton_asm_linear_f32(float *out, const float *in, const float *W,
                         const float *bias, int n, int in_c, int out_c)
{
    for (int r = 0; r < n; ++r) {
        const float *xr = in + (size_t)r * in_c;
        float *yr = out + (size_t)r * out_c;
        for (int o = 0; o < out_c; ++o) {
            const float *wr = W + (size_t)o * in_c;
            float acc = bias ? bias[o] : 0.0f;
            for (int k = 0; k < in_c; ++k) acc += xr[k] * wr[k];
            yr[o] = acc;
        }
    }
}
#endif

/* In-place numerically-stable softmax over a row of length n */
static inline void aton_fast_softmax(float *row, int n)
{
    float m = row[0];
    for (int i = 1; i < n; ++i) {
        if (row[i] > m) m = row[i];
    }
    float s = 0.0f;
    for (int i = 0; i < n; ++i) {
        row[i] = expf(row[i] - m);
        s += row[i];
    }
    float inv = 1.0f / (s + 1e-12f);
    for (int i = 0; i < n; ++i) {
        row[i] *= inv;
    }
}

/* ===========================================================================
 * GEMM 2D: C[M, N] = scale * (A[M, K] @ B[K, N] or B^T) + bias[N]
 * =========================================================================== */
void aton_gemm_2d(float *C, const float *A, const float *B, const float *bias,
                  int M, int K, int N, int lda, int ldb, int ldc,
                  int transpose_b, float scale)
{
    if (!C || !A || !B || M <= 0 || K <= 0 || N <= 0) return;

    if (transpose_b) {
        /* B is [N, K]: row-major where each row of B is length K */
        for (int m = 0; m < M; ++m) {
            const float *a_row = A + (size_t)m * lda;
            float       *c_row = C + (size_t)m * ldc;
            for (int n = 0; n < N; ++n) {
                const float *b_row = B + (size_t)n * ldb;
                float dot = aton_asm_dot_product_f32(a_row, b_row, K);
                float val = dot * scale;
                if (bias) val += bias[n];
                c_row[n] = val;
            }
        }
    } else {
        /* B is [K, N]: standard GEMM */
        for (int m = 0; m < M; ++m) {
            const float *a_row = A + (size_t)m * lda;
            float       *c_row = C + (size_t)m * ldc;
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    acc += a_row[k] * B[(size_t)k * ldb + n];
                }
                float val = acc * scale;
                if (bias) val += bias[n];
                c_row[n] = val;
            }
        }
    }
}

/* ===========================================================================
 * GEMM 3D Batched: Batch_C[B, M, N] = scale * (Batch_A[B, M, K] @ Batch_B[B, K, N] or B^T)
 * =========================================================================== */
void aton_gemm_3d_batched(float *C, const float *A, const float *B,
                          int batch_count, int M, int K, int N,
                          int stride_a, int stride_b, int stride_c,
                          int lda, int ldb, int ldc,
                          int transpose_b, float scale)
{
    if (!C || !A || !B || batch_count <= 0) return;

    for (int b = 0; b < batch_count; ++b) {
        const float *a_b = A + (size_t)b * stride_a;
        const float *b_b = B + (size_t)b * stride_b;
        float       *c_b = C + (size_t)b * stride_c;

        aton_gemm_2d(c_b, a_b, b_b, NULL, M, K, N, lda, ldb, ldc, transpose_b, scale);
    }
}

/* ===========================================================================
 * Fused Batched GEMM 3D Multi-Head Self-Attention Kernel
 * Computes:
 *   1. GEMM 3D : Q [num_heads, seq, hd] @ K^T [num_heads, hd, seq] -> Scores [num_heads, seq, seq]
 *   2. Softmax along seq dim
 *   3. GEMM 3D : Scores [num_heads, seq, seq] @ V [num_heads, seq, hd] -> Context [num_heads, seq, hd]
 * =========================================================================== */
void aton_mha_batched_gemm3d(float *ctx, float *scores, const float *qkv,
                             int seq, int c, int num_heads)
{
    const int hd      = c / num_heads;
    const float scale = 1.0f / sqrtf((float)hd);
    const int row     = 3 * c;

    for (int h = 0; h < num_heads; ++h) {
        const int qo = h * hd;
        const int ko = c + h * hd;
        const int vo = 2 * c + h * hd;

        /* Step 1 & 2: Q @ K^T * scale -> Softmax(scores) */
        for (int i = 0; i < seq; ++i) {
            const float *qi = qkv + (size_t)i * row + qo;
            float       *sr = scores + (size_t)(h * seq + i) * seq;

            for (int j = 0; j < seq; ++j) {
                const float *kj = qkv + (size_t)j * row + ko;
                float dot = aton_asm_dot_product_f32(qi, kj, hd);
                sr[j] = dot * scale;
            }
            aton_fast_softmax(sr, seq);
        }

        /* Step 3: Scores @ V -> Context */
        for (int i = 0; i < seq; ++i) {
            const float *sr = scores + (size_t)(h * seq + i) * seq;
            float       *ci = ctx + (size_t)i * c + h * hd;

            for (int d = 0; d < hd; ++d) {
                float acc = 0.0f;
                for (int j = 0; j < seq; ++j) {
                    acc += sr[j] * qkv[(size_t)j * row + vo + d];
                }
                ci[d] = acc;
            }
        }
    }
}

/* ===========================================================================
 * Fast Non-allocating Layout Transposition Routines (Zero memcpy overhead)
 * =========================================================================== */
void aton_asm_nchw_to_nhwc_s8(const int8_t *src, int8_t *dst, int C, int H, int W)
{
    const int HW = H * W;
    for (int hw = 0; hw < HW; ++hw) {
        int8_t *d_hw = dst + (size_t)hw * C;
        for (int c = 0; c < C; ++c) {
            d_hw[c] = src[(size_t)c * HW + hw];
        }
    }
}

void aton_asm_nchw_to_nhwc_f32(const float *src, float *dst, int C, int H, int W)
{
    const int HW = H * W;
    for (int hw = 0; hw < HW; ++hw) {
        float *d_hw = dst + (size_t)hw * C;
        for (int c = 0; c < C; ++c) {
            d_hw[c] = src[(size_t)c * HW + hw];
        }
    }
}

/* ===========================================================================
 * Fast Vectorized NCHW Planar Float32 [-1, 1] to RGB565 Display
 * =========================================================================== */
void aton_asm_float_nchw_to_rgb565(const float *src, uint16_t *dst, int H, int W)
{
    const int pixels = H * W;
    const float *r_in = src;
    const float *g_in = src + pixels;
    const float *b_in = src + 2 * pixels;

    for (int p = 0; p < pixels; ++p) {
        float rf = (r_in[p] + 1.0f) * 127.5f + 0.5f;
        float gf = (g_in[p] + 1.0f) * 127.5f + 0.5f;
        float bf = (b_in[p] + 1.0f) * 127.5f + 0.5f;

        uint32_t r = (uint32_t)(isnan(rf) || rf <= 0.0f ? 0.0f : (rf >= 255.0f ? 255.0f : rf));
        uint32_t g = (uint32_t)(isnan(gf) || gf <= 0.0f ? 0.0f : (gf >= 255.0f ? 255.0f : gf));
        uint32_t b = (uint32_t)(isnan(bf) || bf <= 0.0f ? 0.0f : (bf >= 255.0f ? 255.0f : bf));

        dst[p] = (uint16_t)(((r & 0xF8u) << 8) | ((g & 0xFCu) << 3) | ((b & 0xF8u) >> 3));
    }
}

void aton_asm_fast_softmax_f32(float *row, int n)
{
    aton_fast_softmax(row, n);
}

/* ===========================================================================
 * Fast Vectorized Float32 -> INT8 Requantization (with scale, zp & saturation)
 * =========================================================================== */
void aton_asm_requantize_f32_s8(const float *src, int8_t *dst, int n, float inv_scale, int zp)
{
    for (int i = 0; i < n; ++i) {
        float scaled = src[i] * inv_scale;
        int32_t rounded = (scaled >= 0.0f) ? (int32_t)(scaled + 0.5f) : (int32_t)(scaled - 0.5f);
        int32_t v = rounded + zp;
        dst[i] = (int8_t)(v < -128 ? -128 : (v > 127 ? 127 : v));
    }
}


