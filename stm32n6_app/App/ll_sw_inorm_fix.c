/**
 * ll_sw_inorm_fix.c — Workaround for STEdgeAI 4.0 / atonn 1.1.3 3D InstanceNormalization bug.
 *
 * PyTorch GroupNorm(num_groups=8, num_channels=C) is exported to ONNX as:
 *   Reshape([1, 8, L]) -> InstanceNormalization(C=8, eps=1e-5) -> Reshape([1, C, H, W])
 *
 * When compiling 3D InstanceNormalization to SW fallback, atonn 1.1.3 emits:
 *   input.dim  = {b=1, h=8, w=L, c=1}, stride = {b=8*L*4, h=L*4, w=4, c=4}
 *   output.dim = {b=1, h=8, w=L, c=1}, stride = {b=8*L*4, h=L*4, w=4, c=4}
 *   scale.dim  = {b=1, h=1, w=1, c=8}
 *   bias.dim   = {b=1, h=1, w=1, c=8}
 *
 * ST's ll_sw_forward_instance_normalization() forwards (h, w, c, b) directly to
 * EmbedNets' forward_instanceNormalization(), which iterates over AI_SHAPE_CHANNEL
 * (= tensor_c = 1) and computes ONE global mean/variance across all 8*L elements
 * (collapsing GroupNorm(8) into 1-group LayerNorm and shifting netC RGB output by
 * +70..+130 px / +1.0 logit).
 *
 * Linked via -Wl,--wrap=ll_sw_forward_instance_normalization so neither the ST
 * SDK nor STEdgeAI-generated net*.c files need patching.
 */
#include "ll_sw.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>

extern void __real_ll_sw_forward_instance_normalization(Instance_normalization_sw_info *sw_info);

void __wrap_ll_sw_forward_instance_normalization(Instance_normalization_sw_info *sw_info)
{
    const uint32_t B   = sw_info->general.input.dim.tensor_b;
    const uint32_t H   = sw_info->general.input.dim.tensor_h;
    const uint32_t W   = sw_info->general.input.dim.tensor_w;
    const uint32_t C   = sw_info->general.input.dim.tensor_c;
    const uint32_t S_C = sw_info->scale.dim.tensor_c;

    /* Handle the 3D [B, G, L] -> (b=B, h=G, w=L, c=1) lowering bug */
    if (C == 1U && H > 1U && H == S_C &&
        W > 0U &&
        sw_info->general.input.stride.w  == sizeof(float) &&
        sw_info->general.output.stride.w == sizeof(float) &&
        sw_info->general.input.stride.h  == W * sizeof(float) &&
        sw_info->general.output.stride.h == W * sizeof(float))
    {
        const float *in_base    = (const float *)sw_info->general.input.mem.start_offset;
        float       *out_base   = (float *)sw_info->general.output.mem.start_offset;
        const float *scale_ptr  = (const float *)sw_info->scale.mem.start_offset;
        const float *bias_ptr   = (const float *)sw_info->bias.mem.start_offset;
        const float  eps        = (sw_info->epsilon > 0.0f) ? sw_info->epsilon : 1e-5f;
        const double inv_W      = 1.0 / (double)W;
        const size_t batch_el   = (size_t)H * (size_t)W;

        for (uint32_t b = 0; b < B; b++) {
            for (uint32_t g = 0; g < H; g++) {
                const float *x = in_base  + (size_t)b * batch_el + (size_t)g * (size_t)W;
                float       *y = out_base + (size_t)b * batch_el + (size_t)g * (size_t)W;

                /* Two-pass double-precision accumulation avoids cancellation for W=73728 */
                double sum = 0.0;
                for (uint32_t i = 0; i < W; i++) {
                    sum += (double)x[i];
                }
                const double mean_d = sum * inv_W;

                double var_sum = 0.0;
                for (uint32_t i = 0; i < W; i++) {
                    double d = (double)x[i] - mean_d;
                    var_sum += d * d;
                }
                const float mean    = (float)mean_d;
                const float var     = (float)(var_sum * inv_W);
                const float inv_std = 1.0f / sqrtf(var + eps);
                const float sc      = scale_ptr ? scale_ptr[g] : 1.0f;
                const float bi      = bias_ptr  ? bias_ptr[g]  : 0.0f;
                const float mul     = sc * inv_std;

                for (uint32_t i = 0; i < W; i++) {
                    y[i] = (x[i] - mean) * mul + bi;
                }
            }
        }
        return;
    }

    __real_ll_sw_forward_instance_normalization(sw_info);
}
