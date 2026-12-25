#include "fattn-qsa-hip-impl.cuh"

#ifdef GGML_USE_HIP
template void ggml_cuda_flash_attn_ext_qsa_hip_launch<128>(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        int ncols2, ggml_type eff_k, ggml_type eff_v,
        bool use_prefill, int ncols1_prefill, bool use_sparse, bool use_paged,
        bool need_f16_K, bool need_f16_V);
#endif
