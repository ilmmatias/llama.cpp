#pragma once

#include "common-context.cuh"

#define CUDA_ROPE_BLOCK_SIZE 256

struct rope_corr_dims {
    float v[2];
};

struct mrope_sections {
    int v[4];
};

static __device__ __forceinline__ float rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / max(0.001f, high - low);
    return 1.0f - min(1.0f, max(0.0f, y));
}

template<bool forward>
static __device__ __forceinline__ void rope_yarn(
        const float theta_extrap, const float freq_scale, const rope_corr_dims corr_dims, const int64_t i0, const float ext_factor,
        float mscale, float & cos_theta, float & sin_theta) {
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix = rope_yarn_ramp(corr_dims.v[0], corr_dims.v[1], i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    cos_theta = cosf(theta) * mscale;
    sin_theta = sinf(theta) * mscale;
    if (!forward) {
        sin_theta *= -1.0f;
    }
}

static __device__ __forceinline__ int rope_mrope_pos_idx(
        const int iw, const int channel, const int nchannels,
        const mrope_sections sections, const bool is_imrope) {
    const int sect_dims = sections.v[0] + sections.v[1] + sections.v[2] + sections.v[3];
    const int sec_w     = sections.v[1] + sections.v[0];
    const int sector    = (iw / 2) % sect_dims;

    if (is_imrope) {
        if (sector % 3 == 1 && sector < 3 * sections.v[1]) {
            return channel + nchannels * 1;
        } else if (sector % 3 == 2 && sector < 3 * sections.v[2]) {
            return channel + nchannels * 2;
        } else if (sector % 3 == 0 && sector < 3 * sections.v[0]) {
            return channel;
        } else {
            return channel + nchannels * 3;
        }
    } else {
        if (sector < sections.v[0]) {
            return channel;
        } else if (sector < sec_w) {
            return channel + nchannels * 1;
        } else if (sector < sec_w + sections.v[2]) {
            return channel + nchannels * 2;
        } else {
            return channel + nchannels * 3;
        }
    }
}

void ggml_cuda_op_rope(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rope_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// out: the SET_ROWS or CPY that takes the rope result
void ggml_cuda_op_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * out);

void ggml_cuda_op_rms_norm_mul_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * rms_norm, ggml_tensor * mul, ggml_tensor * rope, ggml_tensor * out);
