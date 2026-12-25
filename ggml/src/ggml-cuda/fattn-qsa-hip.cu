#include "fattn-qsa-hip.cuh"
#include "fattn-tile.cuh"

#include <cstring>

#ifdef GGML_USE_HIP

template <int D>
extern void ggml_cuda_flash_attn_ext_qsa_hip_launch(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        int ncols2, ggml_type eff_k, ggml_type eff_v,
        bool use_prefill, int ncols1_prefill, bool use_sparse, bool use_paged,
        bool need_f16_K, bool need_f16_V);

namespace {

static bool qsa_hip_supported_pair(ggml_type tk, ggml_type tv) {
    if (tk == GGML_TYPE_F16) {
        if (tv == GGML_TYPE_F16)    { return ggml_cuda_fa_tile_pair_compiled<GGML_TYPE_F16, GGML_TYPE_F16>(); }
        if (tv == GGML_TYPE_Q8_0)   { return ggml_cuda_fa_tile_pair_compiled<GGML_TYPE_F16, GGML_TYPE_Q8_0>(); }
        if (tv == GGML_TYPE_ZNQ7_L) { return ggml_cuda_fa_tile_pair_compiled<GGML_TYPE_F16, GGML_TYPE_ZNQ7_L>(); }
    } else if (tk == GGML_TYPE_Q8_0) {
        if (tv == GGML_TYPE_F16)    { return ggml_cuda_fa_tile_pair_compiled<GGML_TYPE_Q8_0, GGML_TYPE_F16>(); }
        if (tv == GGML_TYPE_Q8_0)   { return ggml_cuda_fa_tile_pair_compiled<GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(); }
        if (tv == GGML_TYPE_ZNQ7_L) { return ggml_cuda_fa_tile_pair_compiled<GGML_TYPE_Q8_0, GGML_TYPE_ZNQ7_L>(); }
    } else if (tk == GGML_TYPE_ZNQ7_L) {
        if (tv == GGML_TYPE_F16)    { return ggml_cuda_fa_tile_pair_compiled<GGML_TYPE_ZNQ7_L, GGML_TYPE_F16>(); }
        if (tv == GGML_TYPE_Q8_0)   { return ggml_cuda_fa_tile_pair_compiled<GGML_TYPE_ZNQ7_L, GGML_TYPE_Q8_0>(); }
        if (tv == GGML_TYPE_ZNQ7_L) { return ggml_cuda_fa_tile_pair_compiled<GGML_TYPE_ZNQ7_L, GGML_TYPE_ZNQ7_L>(); }
    }
    return false;
}

static int qsa_hip_select_ncols2(const ggml_tensor * dst, float max_bias) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];
    const int gqa_ratio = Q->ne[2] / K->ne[2];
    if (max_bias != 0.0f || (mask && mask->ne[2] != 1)) {
        return 1;
    }
    if (gqa_ratio % 12 == 0) { return 12; }
    if (gqa_ratio %  8 == 0) { return  8; }
    if (gqa_ratio %  4 == 0) { return  4; }
    if (gqa_ratio %  2 == 0) { return  2; }
    return 1;
}

}  // namespace

#endif // GGML_USE_HIP

bool ggml_cuda_flash_attn_ext_qsa_hip_supported(const ggml_tensor * dst) {
#if !defined(GGML_USE_HIP)
    GGML_UNUSED(dst);
    return false;
#else
    const int device    = ggml_cuda_get_device();
    const int cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    if (warp_size != 32 || !GGML_CUDA_CC_IS_AMD(cc) || cc < GGML_CUDA_CC_RDNA2 || GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        return false;
    }

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    if (dst->src[5] != nullptr || dst->src[6] != nullptr || K->ne[0] != V->ne[0] || (K->ne[0] != 256 && K->ne[0] != 128)) {
        return false;
    }
    if (Q->ne[2] % K->ne[2] != 0) {
        return false;
    }

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    if (mask && mask->ne[2] != 1 && mask->ne[2] != Q->ne[2]) {
        return false;
    }

    const bool use_paged = ggml_cuda_fattn_use_paged(dst);
    const bool staged    = ggml_cuda_sparse_kv_is_paged(K) && !use_paged;
    const bool dense_m   = ggml_cuda_fattn_dense_mask(dst);

    if (use_paged) {
        return qsa_hip_supported_pair(K->type, V->type);
    }

    const int ncols2 = qsa_hip_select_ncols2(dst, max_bias);
    const int full_c1 = (ncols2 == 12 || ncols2 == 8) ? 2 : (ncols2 == 4 ? 4 : 8);
    const int sparse_c1 = (dst->src[8] == nullptr && ggml_cuda_flash_attn_ext_tile_shall_use_sparse(dst, 2)) ? 2 : full_c1;
    const bool use_sparse = (Q->ne[1] <= 8)
        ? ggml_cuda_flash_attn_ext_tile_shall_use_sparse(dst, 1)
        : ggml_cuda_flash_attn_ext_tile_shall_use_sparse(dst, sparse_c1);

    if (use_sparse) {
        return qsa_hip_supported_pair(K->type, V->type);
    }

    // Dense path: Q8_0/Q8_0 is read natively unless dense_mask falls back to F16;
    // avoid staged + Q8_0 + dense_mask assert by letting flash_attn_tile handle it.
    if (staged && dense_m && (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16)) {
        return false;
    }
    return true;
#endif
}

void ggml_cuda_flash_attn_ext_qsa_hip(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if !defined(GGML_USE_HIP)
    GGML_UNUSED_VARS(ctx, dst);
    GGML_ABORT("ggml_cuda_flash_attn_ext_qsa_hip is only supported on HIP");
#else
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));

    const int  ncols2      = qsa_hip_select_ncols2(dst, max_bias);
    const bool use_prefill = Q->ne[1] >= 9;
    const int  full_c1     = (ncols2 == 12 || ncols2 == 8) ? 2 : (ncols2 == 4 ? 4 : 8);
    const int  c1_prefill  = !use_prefill ? 1 :
        ((dst->src[8] == nullptr && ggml_cuda_flash_attn_ext_tile_shall_use_sparse(dst, 2)) ? 2 : full_c1);

    const bool use_paged  = ggml_cuda_fattn_use_paged(dst);
    const bool use_sparse = ggml_cuda_flash_attn_ext_tile_shall_use_sparse(dst, use_prefill ? c1_prefill : 1);
    const bool dense_m    = ggml_cuda_fattn_dense_mask(dst);

    const bool native_kv = qsa_hip_supported_pair(K->type, V->type);
    const bool need_f16_K = !(use_sparse || (native_kv && (use_paged || !dense_m)));
    const bool need_f16_V = need_f16_K;

    const ggml_type eff_k = need_f16_K ? GGML_TYPE_F16 : K->type;
    const ggml_type eff_v = need_f16_V ? GGML_TYPE_F16 : V->type;

    if (K->ne[0] == 256) {
        ggml_cuda_flash_attn_ext_qsa_hip_launch<256>(ctx, dst, ncols2, eff_k, eff_v, use_prefill, c1_prefill, use_sparse, use_paged, need_f16_K, need_f16_V);
    } else {
        ggml_cuda_flash_attn_ext_qsa_hip_launch<128>(ctx, dst, ncols2, eff_k, eff_v, use_prefill, c1_prefill, use_sparse, use_paged, need_f16_K, need_f16_V);
    }
#endif
}
