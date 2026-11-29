/*
 * aton_mve_asm.h — Prototypes for optimized Cortex-M55 assembly microcode, MPU routines,
 * and GEMM 2D / GEMM 3D matrix multiplication kernels.
 */
#ifndef ATON_MVE_ASM_H
#define ATON_MVE_ASM_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Direct ARMv8-M PMSAv8 MPU hardware configuration in pure assembly */
void aton_asm_mpu_setup(void);

/* Full hardware memory barrier for ATON NPU DMA coherency */
void aton_asm_npu_sync_barrier(void);

/* L1 D-Cache Clean by address range in ASM */
void aton_asm_dcache_clean_range(void *addr, uint32_t bytes);

/* L1 D-Cache Invalidate by address range in ASM */
void aton_asm_dcache_inv_range(void *addr, uint32_t bytes);

/* L1 D-Cache Clean & Invalidate in ASM */
void aton_asm_dcache_clean_inv_range(void *addr, uint32_t bytes);

/* Vectorized elementwise addition (vadd.f32 / MVE) */
void aton_asm_vec_add_f32(float *out, const float *a, const float *b, int n);

/* Vectorized dot product (vfma.f32 / MVE) */
float aton_asm_dot_product_f32(const float *a, const float *b, int len);

/* Vectorized Matrix-Vector & Linear projection: out[n,out_c] = in[n,in_c] @ W[out_c,in_c]^T + bias[out_c] */
void aton_asm_linear_f32(float *out, const float *in, const float *W,
                         const float *bias, int n, int in_c, int out_c);

/* Helium MVE vectorized Float32 -> INT8 requantization with scale, zp, and saturation */
void aton_asm_requantize_f32_s8(const float *src, int8_t *dst, int n, float inv_scale, int zp);

/* Fast non-allocating NCHW to NHWC layout transpose for INT8 */
void aton_asm_nchw_to_nhwc_s8(const int8_t *src, int8_t *dst, int C, int H, int W);

/* Fast non-allocating NCHW to NHWC layout transpose for Float32 */
void aton_asm_nchw_to_nhwc_f32(const float *src, float *dst, int C, int H, int W);

/* Vectorized NCHW planar Float32 [-1, 1] to RGB565 display buffer */
void aton_asm_float_nchw_to_rgb565(const float *src, uint16_t *dst, int H, int W);

/* Fast vector softmax */
void aton_asm_fast_softmax_f32(float *row, int n);

/* ===========================================================================
 * GEMM 2D Kernel: C[M, N] = scale * (A[M, K] @ B[K, N] or B^T) + bias[N]
 * =========================================================================== */
void aton_gemm_2d(float *C, const float *A, const float *B, const float *bias,
                  int M, int K, int N, int lda, int ldb, int ldc,
                  int transpose_b, float scale);

/* ===========================================================================
 * GEMM 3D Batched Kernel: Batch_C[B, M, N] = scale * (Batch_A[B, M, K] @ Batch_B[B, K, N] or B^T)
 * =========================================================================== */
void aton_gemm_3d_batched(float *C, const float *A, const float *B,
                          int batch_count, int M, int K, int N,
                          int stride_a, int stride_b, int stride_c,
                          int lda, int ldb, int ldc,
                          int transpose_b, float scale);

/* ===========================================================================
 * Fused Batched GEMM 3D Multi-Head Self-Attention Kernel
 * =========================================================================== */
void aton_mha_batched_gemm3d(float *ctx, float *scores, const float *qkv,
                             int seq, int c, int num_heads);

#ifdef __cplusplus
}
#endif


/* acc[i] += s * v[i], n elements — Helium vectorized (attention ctx GEMM) */
void aton_asm_vfma_row_f32(float *acc, const float *v, float s, int n);

#endif /* ATON_MVE_ASM_H */
