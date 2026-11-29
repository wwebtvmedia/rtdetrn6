/*
 * aton_mve_asm.s — Optimized ARM Cortex-M55 (ARMv8.1-M Mainline + Helium MVE)
 * assembly microcode for ATON NPU/MPU hardware control & neural operators.
 *
 * Provides accelerated vector microcode & hardware control kernels for:
 *   1. aton_asm_mpu_setup          : Direct ARMv8-M PMSAv8 MPU hardware configuration in ASM
 *   2. aton_asm_npu_sync_barrier   : Complete NPU memory coherency barrier (DSB + ISB)
 *   3. aton_asm_dcache_clean_range : L1 D-Cache Clean by address range in ASM
 *   4. aton_asm_dcache_inv_range   : L1 D-Cache Invalidate by address range in ASM
 *   5. aton_asm_dcache_clean_inv_range : L1 D-Cache Clean & Invalidate in ASM
 *   6. aton_asm_vec_add_f32        : Vectorized elementwise addition (vadd.f32 / MVE)
 *   7. aton_asm_dot_product_f32    : Vectorized F32 dot product with horizontal reduction
 *   8. aton_asm_linear_f32         : Vectorized Matrix-Vector & GEMM inner product (vfma.f32 / MVE)
 */

    .syntax unified
    .arch armv8.1-m.main
    .arch_extension mve.fp
    .thumb

    .text
    .align 4

/* ===========================================================================
 * MPU Registers for ARMv8.1-M (PMSAv8)
 * Base: 0xE000ED90
 * =========================================================================== */
#define MPU_TYPE      0xE000ED90
#define MPU_CTRL      0xE000ED94
#define MPU_RNR       0xE000ED98
#define MPU_RBAR      0xE000ED9C
#define MPU_RLAR      0xE000EDA0
#define MPU_MAIR0     0xE000EDC0
#define MPU_MAIR1     0xE000EDC4

/*
 * void aton_asm_npu_sync_barrier(void);
 * Full hardware memory and pipeline barrier for ATON NPU DMA synchronization
 */
    .global aton_asm_npu_sync_barrier
    .type aton_asm_npu_sync_barrier, %function
aton_asm_npu_sync_barrier:
    dsb     sy
    isb     sy
    bx      lr
    .size aton_asm_npu_sync_barrier, .-aton_asm_npu_sync_barrier


/* Cortex-M55 (ARMv8.1-M) SCB cache maintenance registers (no CP15 on M-profile!) */
#define SCB_DCIMVAC   0xE000EF5C
#define SCB_DCCMVAC   0xE000EF68
#define SCB_DCCIMVAC  0xE000EF70

/*
 * void aton_asm_dcache_clean_range(void *addr, uint32_t bytes);
 * Cleans D-Cache lines covering [addr, addr + bytes) using SCB->DCCMVAC
 * r0 = addr, r1 = bytes
 */
    .global aton_asm_dcache_clean_range
    .type aton_asm_dcache_clean_range, %function
aton_asm_dcache_clean_range:
    cbz     r1, .Lclean_exit
    dsb     sy
    add     r1, r0, r1         /* r1 = end address */
    bic     r0, r0, #31        /* Align down to 32-byte cache line */
    ldr     r2, =SCB_DCCMVAC
.Lclean_loop:
    str     r0, [r2]
    add     r0, r0, #32
    cmp     r0, r1
    blo     .Lclean_loop
    dsb     sy
    isb     sy
.Lclean_exit:
    bx      lr
    .size aton_asm_dcache_clean_range, .-aton_asm_dcache_clean_range


/*
 * void aton_asm_dcache_inv_range(void *addr, uint32_t bytes);
 * Invalidates D-Cache lines covering [addr, addr + bytes) using SCB->DCIMVAC
 * r0 = addr, r1 = bytes
 */
    .global aton_asm_dcache_inv_range
    .type aton_asm_dcache_inv_range, %function
aton_asm_dcache_inv_range:
    cbz     r1, .Linv_exit
    dsb     sy
    add     r1, r0, r1
    bic     r0, r0, #31
    ldr     r2, =SCB_DCIMVAC
.Linv_loop:
    str     r0, [r2]
    add     r0, r0, #32
    cmp     r0, r1
    blo     .Linv_loop
    dsb     sy
    isb     sy
.Linv_exit:
    bx      lr
    .size aton_asm_dcache_inv_range, .-aton_asm_dcache_inv_range


/*
 * void aton_asm_dcache_clean_inv_range(void *addr, uint32_t bytes);
 * Cleans and invalidates D-Cache lines using SCB->DCCIMVAC
 * r0 = addr, r1 = bytes
 */
    .global aton_asm_dcache_clean_inv_range
    .type aton_asm_dcache_clean_inv_range, %function
aton_asm_dcache_clean_inv_range:
    cbz     r1, .Lcinv_exit
    dsb     sy
    add     r1, r0, r1
    bic     r0, r0, #31
    ldr     r2, =SCB_DCCIMVAC
.Lcinv_loop:
    str     r0, [r2]
    add     r0, r0, #32
    cmp     r0, r1
    blo     .Lcinv_loop
    dsb     sy
    isb     sy
.Lcinv_exit:
    bx      lr
    .size aton_asm_dcache_clean_inv_range, .-aton_asm_dcache_clean_inv_range


/*
 * void aton_asm_mpu_setup(void);
 * Configures Cortex-M55 ARMv8-M Memory Protection Unit (MPU) for ATON NPU/PSRAM/Flash.
 */
    .global aton_asm_mpu_setup
    .type aton_asm_mpu_setup, %function
aton_asm_mpu_setup:
    push    {r4-r7, lr}

    /* 1. Disable MPU */
    ldr     r4, =MPU_CTRL
    mov     r5, #0
    str     r5, [r4]
    dsb     sy
    isb     sy

    /* 2. Configure MAIR0:
     * Attr 0 = 0xFF (Normal Memory, Outer Write-Back RW-Allocate, Inner Write-Back RW-Allocate)
     * Attr 1 = 0x00 (Device-nGnRnE)
     */
    ldr     r4, =MPU_MAIR0
    mov     r5, #0xFF
    str     r5, [r4]

    /* 3. Region 0: External NOR Flash (0x70000000 - 0x77FFFFFF, 128 MB, Executable, Read-Only/RW, Attr 0) */
    ldr     r4, =MPU_RNR
    mov     r5, #0
    str     r5, [r4]

    ldr     r4, =MPU_RBAR
    ldr     r5, =0x70000000
    /* SH=0 (Non-shareable), AP=0b01 (Read-Write Any Privilege), XN=0 (Executable) -> 0x70000002 */
    orr     r5, r5, #0x02
    str     r5, [r4]

    ldr     r4, =MPU_RLAR
    ldr     r5, =0x77FFFFE0
    /* AttrIndx=0 (bits 3:1 = 0), Enable=1 (bit 0 = 1) -> +1 */
    orr     r5, r5, #0x01
    str     r5, [r4]

    /* 4. Region 1: External PSRAM (0x90000000 - 0x91FFFFFF, 32 MB, Non-Executable, Read-Write, Attr 0) */
    ldr     r4, =MPU_RNR
    mov     r5, #1
    str     r5, [r4]

    ldr     r4, =MPU_RBAR
    ldr     r5, =0x90000000
    /* SH=0, AP=0b01 (RW), XN=1 (bit 0 = 1) -> 0x90000003 */
    orr     r5, r5, #0x03
    str     r5, [r4]

    ldr     r4, =MPU_RLAR
    ldr     r5, =0x91FFFFE0
    orr     r5, r5, #0x01
    str     r5, [r4]

    /* 5. Region 2: AXISRAM (0x34000000 - 0x341FFFFF, 2 MB, Non-Executable, Read-Write, Attr 0) */
    ldr     r4, =MPU_RNR
    mov     r5, #2
    str     r5, [r4]

    ldr     r4, =MPU_RBAR
    ldr     r5, =0x34000000
    orr     r5, r5, #0x03
    str     r5, [r4]

    ldr     r4, =MPU_RLAR
    ldr     r5, =0x341FFFE0
    orr     r5, r5, #0x01
    str     r5, [r4]

    /* 6. Enable MPU with PRIVDEFENA=1 (bit 2), ENABLE=1 (bit 0) -> 0x05 */
    ldr     r4, =MPU_CTRL
    mov     r5, #0x05
    str     r5, [r4]

    dsb     sy
    isb     sy

    pop     {r4-r7, pc}
    .size aton_asm_mpu_setup, .-aton_asm_mpu_setup


/* ===========================================================================
 * void aton_asm_vec_add_f32(float *out, const float *a, const float *b, int n);
 * r0 = out, r1 = a, r2 = b, r3 = n
 * =========================================================================== */
    .global aton_asm_vec_add_f32
    .type aton_asm_vec_add_f32, %function
aton_asm_vec_add_f32:
    push    {lr}
    cmp     r3, #0
    beq     .Ladd_done

    wlstp.32 lr, r3, .Ladd_done
.Ladd_mve_step:
    vldrw.32    q0, [r1], #16
    vldrw.32    q1, [r2], #16
    vadd.f32    q0, q0, q1
    vstrw.32    q0, [r0], #16
    letp        lr, .Ladd_mve_step

.Ladd_done:
    pop     {pc}
    .size aton_asm_vec_add_f32, .-aton_asm_vec_add_f32


/* ===========================================================================
 * float aton_asm_dot_product_f32(const float *a, const float *b, int len);
 * r0 = a, r1 = b, r2 = len
 * Returns dot product in s0
 * =========================================================================== */
    .global aton_asm_dot_product_f32
    .type aton_asm_dot_product_f32, %function
aton_asm_dot_product_f32:
    push        {lr}
    vmov.i32    q0, #0
    cmp         r2, #0
    beq         .Ldot_done

    wlstp.32    lr, r2, .Ldot_mve_end
.Ldot_mve_step:
    vldrw.32    q1, [r0], #16
    vldrw.32    q2, [r1], #16
    vfma.f32    q0, q1, q2
    letp        lr, .Ldot_mve_step

.Ldot_mve_end:
    /* Horizontal reduction of q0 = [s0, s1, s2, s3] into s0 */
    vadd.f32    s0, s0, s1
    vadd.f32    s2, s2, s3
    vadd.f32    s0, s0, s2

.Ldot_done:
    pop         {pc}
    .size aton_asm_dot_product_f32, .-aton_asm_dot_product_f32


/* ===========================================================================
 * void aton_asm_linear_f32(float *out, const float *in, const float *W,
 *                          const float *bias, int n, int in_c, int out_c);
 * Parameters:
 *   r0: out
 *   r1: in
 *   r2: W
 *   r3: bias
 *   sp[0]: n
 *   sp[4]: in_c
 *   sp[8]: out_c
 * =========================================================================== */
    .global aton_asm_linear_f32
    .type aton_asm_linear_f32, %function
aton_asm_linear_f32:
    push    {r4-r11, lr}
    ldr     r4, [sp, #36]      /* r4 = n */
    ldr     r5, [sp, #40]      /* r5 = in_c */
    ldr     r6, [sp, #44]      /* r6 = out_c */

    cmp     r4, #0
    beq     .Llinear_done
    cmp     r6, #0
    beq     .Llinear_done

    mov     r7, #0             /* row index r = 0 */

.Llinear_row_loop:
    cmp     r7, r4
    bge     .Llinear_done

    /* xr = in + r * in_c */
    mul     r8, r7, r5
    lsl     r8, r8, #2
    add     r8, r1, r8         /* r8 = xr base */

    /* yr = out + r * out_c */
    mul     r9, r7, r6
    lsl     r9, r9, #2
    add     r9, r0, r9         /* r9 = yr base */

    mov     r10, #0            /* out_col o = 0 */

.Llinear_col_loop:
    cmp     r10, r6
    bge     .Llinear_next_row

    /* wr = W + o * in_c */
    mul     r11, r10, r5
    lsl     r11, r11, #2
    add     r11, r2, r11        /* r11 = wr base */

    /* Vectorized dot product between xr and wr of length in_c */
    vmov.i32 q0, #0            /* q0 accumulator */
    mov      r12, r8           /* xr copy in r12 */
    mov      lr, r5            /* in_c length */

    wlstp.32 lr, lr, .Llinear_mve_acc_end
.Llinear_mve_acc_step:
    vldrw.32 q1, [r12], #16
    vldrw.32 q2, [r11], #16
    vfma.f32 q0, q1, q2
    letp     lr, .Llinear_mve_acc_step

.Llinear_mve_acc_end:
    /* Horizontal reduction of q0 */
    vadd.f32 s4, s0, s1
    vadd.f32 s5, s2, s3
    vadd.f32 s4, s4, s5

    /* Add bias if present */
    cmp     r3, #0
    beq     .Llinear_store_acc
    add     r12, r3, r10, lsl #2
    vldr.32 s6, [r12]
    vadd.f32 s4, s4, s6

.Llinear_store_acc:
    /* Store result into yr[o] */
    add     r12, r9, r10, lsl #2
    vstr.32 s4, [r12]

    add     r10, r10, #1
    b       .Llinear_col_loop

.Llinear_next_row:
    add     r7, r7, #1
    b       .Llinear_row_loop

.Llinear_done:
    pop     {r4-r11, pc}
    .size aton_asm_linear_f32, .-aton_asm_linear_f32



/* ===========================================================================
 * void aton_asm_vfma_row_f32(float *acc, const float *v, float s, int n);
 * acc[i] += s * v[i]  — Helium vectorized row-scale-accumulate used by the
 * attention context GEMM (ctx_row += scores[j] * v_row).
 * AAPCS hard-float: r0 = acc, r1 = v, s0 = s, r2 = n (NOT r3!)
 * ===========================================================================
 */
    .global aton_asm_vfma_row_f32
    .type aton_asm_vfma_row_f32, %function
aton_asm_vfma_row_f32:
    push    {lr}
    cmp     r2, #0
    beq     .Lvrow_done

    vmov    r12, s0                 /* broadcast scalar into a vector */
    vdup.32 q3, r12

    wlstp.32 lr, r2, .Lvrow_done
.Lvrow_step:
    vldrw.32    q0, [r0]
    vldrw.32    q1, [r1], #16
    vfma.f32    q0, q1, q3
    vstrw.32    q0, [r0], #16
    letp        lr, .Lvrow_step

.Lvrow_done:
    pop     {pc}
    .size aton_asm_vfma_row_f32, .-aton_asm_vfma_row_f32

