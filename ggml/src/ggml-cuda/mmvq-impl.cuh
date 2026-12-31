#pragma once
#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "mmvq.cuh"
#include "convert.cuh"
#include "quantize.cuh"
#include "fusion.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <cstdint>
#include <type_traits>

// only enabled on DGX Spark, where it is a gain on every type below. On the higher-bandwidth parts the kernel
// has little exposed latency left to hide and the extra requests cost more than they save.
// For perf data, see https://github.com/ggml-org/llama.cpp/pull/26705#issuecomment-5569335031
#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
// returns true only for those quants that benefit from prefetch and false otherwise
static constexpr __host__ __device__ bool mmvq_should_prefetch(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}
#endif

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

// RDNA2 local-book formats use different dot widths to balance unpacking and register pressure.
static constexpr __host__ __device__ int get_vdr_znq_rdna2(ggml_type type, int fallback = VDR_ZNQ_Q8_1_MMVQ) {
    switch (type) {
        case GGML_TYPE_ZNQ6_M: return 8;
        case GGML_TYPE_ZNQ6_L: return 4;
        default: return fallback;
    }
}

static constexpr __host__ __device__ int get_vdr_znq(ggml_type type) {
#if defined(RDNA2)
    return get_vdr_znq_rdna2(type);
#else
    GGML_UNUSED(type);
    return VDR_ZNQ_Q8_1_MMVQ;
#endif
}

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1;
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;
        case GGML_TYPE_TQ1_0:   return vec_dot_tq1_0_q8_1;
        case GGML_TYPE_TQ2_0:   return vec_dot_tq2_0_q8_1;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_ZNQ2_M:    return vec_dot_znq_q8_1<2, get_vdr_znq(GGML_TYPE_ZNQ2_M)>;
        case GGML_TYPE_ZNQ2_L:    return vec_dot_znq_q8_1<2, get_vdr_znq(GGML_TYPE_ZNQ2_L), 8>;
        case GGML_TYPE_ZNQ3_S:    return vec_dot_znq_q8_1<2, get_vdr_znq(GGML_TYPE_ZNQ3_S), 4>;
        case GGML_TYPE_ZNQ3_M:    return vec_dot_znq_q8_1<3, get_vdr_znq(GGML_TYPE_ZNQ3_M)>;
        case GGML_TYPE_ZNQ3_L:    return vec_dot_znq_q8_1<3, get_vdr_znq(GGML_TYPE_ZNQ3_L), 8>;
        case GGML_TYPE_ZNQ4_S:    return vec_dot_znq_q8_1<3, get_vdr_znq(GGML_TYPE_ZNQ4_S), 4>;
        case GGML_TYPE_ZNQ4_M:    return vec_dot_znq_q8_1<4, get_vdr_znq(GGML_TYPE_ZNQ4_M)>;
        case GGML_TYPE_ZNQ4_L:    return vec_dot_znq_q8_1<4, get_vdr_znq(GGML_TYPE_ZNQ4_L), 8>;
        case GGML_TYPE_ZNQ5_S:    return vec_dot_znq_q8_1<4, get_vdr_znq(GGML_TYPE_ZNQ5_S), 4>;
        case GGML_TYPE_ZNQ5_M:    return vec_dot_znq_q8_1<5, get_vdr_znq(GGML_TYPE_ZNQ5_M)>;
        case GGML_TYPE_ZNQ5_L:    return vec_dot_znq_q8_1<5, get_vdr_znq(GGML_TYPE_ZNQ5_L), 8>;
        case GGML_TYPE_ZNQ6_S:    return vec_dot_znq_q8_1<5, get_vdr_znq(GGML_TYPE_ZNQ6_S), 4>;
        case GGML_TYPE_ZNQ6_M:    return vec_dot_znq_q8_1<6, get_vdr_znq(GGML_TYPE_ZNQ6_M)>;
        case GGML_TYPE_ZNQ6_L:    return vec_dot_znq_q8_1<6, get_vdr_znq(GGML_TYPE_ZNQ6_L), 8>;
        case GGML_TYPE_ZNQ7_S:    return vec_dot_znq_q8_1<6, get_vdr_znq(GGML_TYPE_ZNQ7_S), 4>;
        case GGML_TYPE_ZNQ7_M:    return vec_dot_znq_q8_1<7, get_vdr_znq(GGML_TYPE_ZNQ7_M)>;
        case GGML_TYPE_ZNQ7_L:    return vec_dot_znq_q8_1<7, get_vdr_znq(GGML_TYPE_ZNQ7_L), 8>;
        case GGML_TYPE_ZNQ2_S:    return vec_dot_znq_q8_1<1, get_vdr_znq(GGML_TYPE_ZNQ2_S), 4, 3>;
        case GGML_TYPE_ZNQ2_SM:    return vec_dot_znq_q8_1<1, get_vdr_znq(GGML_TYPE_ZNQ2_SM), 4, 4>;
        case GGML_TYPE_ZNQ3_SM:    return vec_dot_znq_q8_1<2, get_vdr_znq(GGML_TYPE_ZNQ3_SM), 4, 4>;
        case GGML_TYPE_ZNQ4_SM:    return vec_dot_znq_q8_1<3, get_vdr_znq(GGML_TYPE_ZNQ4_SM), 4, 4>;
        case GGML_TYPE_ZNQ5_SM:    return vec_dot_znq_q8_1<4, get_vdr_znq(GGML_TYPE_ZNQ5_SM), 4, 4>;
        case GGML_TYPE_ZNQ6_SM:    return vec_dot_znq_q8_1<5, get_vdr_znq(GGML_TYPE_ZNQ6_SM), 4, 4>;
        case GGML_TYPE_ZNQ7_SM:    return vec_dot_znq_q8_1<6, get_vdr_znq(GGML_TYPE_ZNQ7_SM), 4, 4>;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        default:                return nullptr;
    }
}

template <ggml_type type, int vdr>
static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda() {
    if constexpr (znq_bits_cuda(type) != 0) {
        return vec_dot_znq_q8_1<znq_bits_cuda(type), vdr, znq_group_cuda(type), znq_selector_bits_cuda(type)>;
    } else {
        return get_vec_dot_q_cuda(type);
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_TQ1_0:   return VDR_TQ1_0_Q8_1_MMVQ;
        case GGML_TYPE_TQ2_0:   return VDR_TQ2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_ZNQ2_M:
        case GGML_TYPE_ZNQ2_L:
        case GGML_TYPE_ZNQ3_S:
        case GGML_TYPE_ZNQ3_M:
        case GGML_TYPE_ZNQ3_L:
        case GGML_TYPE_ZNQ4_S:
        case GGML_TYPE_ZNQ4_M:
        case GGML_TYPE_ZNQ4_L:
        case GGML_TYPE_ZNQ5_S:
        case GGML_TYPE_ZNQ5_M:
        case GGML_TYPE_ZNQ5_L:
        case GGML_TYPE_ZNQ6_S:
        case GGML_TYPE_ZNQ6_M:
        case GGML_TYPE_ZNQ6_L:
        case GGML_TYPE_ZNQ7_S:
        case GGML_TYPE_ZNQ7_M:
        case GGML_TYPE_ZNQ2_S:
        case GGML_TYPE_ZNQ2_SM:
        case GGML_TYPE_ZNQ3_SM:
        case GGML_TYPE_ZNQ4_SM:
        case GGML_TYPE_ZNQ5_SM:
        case GGML_TYPE_ZNQ6_SM:
        case GGML_TYPE_ZNQ7_SM:
        case GGML_TYPE_ZNQ7_L:    return get_vdr_znq(type);
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_PASCAL_DP4A,
    MMVQ_PARAMETERS_TURING,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA1,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA3_5, // RDNA3.5 and RDNA4_M: default parameters
    MMVQ_PARAMETERS_RDNA4,
    MMVQ_PARAMETERS_GB10,
    MMVQ_PARAMETERS_ORIN
};

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA3_5)
    return MMVQ_PARAMETERS_RDNA3_5;
#elif defined(RDNA1)
    return MMVQ_PARAMETERS_RDNA1;
#elif defined(RDNA2)
    return MMVQ_PARAMETERS_RDNA2;
#elif defined(RDNA3_5) || defined(RDNA4_M)
    return MMVQ_PARAMETERS_RDNA3_5;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
    return MMVQ_PARAMETERS_TURING;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    return MMVQ_PARAMETERS_GB10;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_ORIN
    return MMVQ_PARAMETERS_ORIN;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA
    return MMVQ_PARAMETERS_PASCAL_DP4A;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        return MMVQ_PARAMETERS_RDNA3_5;
    }
    if (GGML_CUDA_CC_IS_RDNA1(cc)) {
        return MMVQ_PARAMETERS_RDNA1;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc)) {
        return MMVQ_PARAMETERS_RDNA2;
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
        return MMVQ_PARAMETERS_RDNA3_5;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return MMVQ_PARAMETERS_TURING;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_GB10) {
        return MMVQ_PARAMETERS_GB10;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_ORIN) {
        return MMVQ_PARAMETERS_ORIN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_DP4A && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_VOLTA) {
        return MMVQ_PARAMETERS_PASCAL_DP4A;
    }
    return MMVQ_PARAMETERS_GENERIC;
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 4;
        case GGML_TYPE_NVFP4:   return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 6;
        case GGML_TYPE_Q4_1:    return 6;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_0:    return 6;
        case GGML_TYPE_Q5_1:    return 6;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 6;
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 7;
        case GGML_TYPE_NVFP4:   return 8;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 7;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 5;
        case GGML_TYPE_NVFP4:   return 5;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 5;
        case GGML_TYPE_Q8_0:    return 7;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

#ifdef MMVQ_DEFINE_HOST_API
// Host function: returns the max batch size for the current arch+type at runtime.
int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
    // NVIDIA: P100, Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        cc = ggml_cuda_highest_compiled_arch(cc);
        if (cc == GGML_CUDA_CC_PASCAL || cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return get_mmvq_mmid_max_batch_turing_plus(type);
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (!ggml_is_quantized(type)) {
        return false;
    }
    // k-quants cost more to decode and mvq redoes that per column, so MMQ wins sooner.
    // Only list quant-types MMQ supports, others would fall back to cuBLAS.
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ADA_LOVELACE) {
        switch (type) { // tuned on RTX 4090
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_BLACKWELL) {
        switch (type) { // tuned on RTX 5090
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        switch (type) { // tuned on DGX Spark GB10
            case GGML_TYPE_Q2_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ORIN) {
        switch (type) { // tuned for Jetson Orin
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
                return ne11 <= 1;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_VOLTA) {
        switch (type) {
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        switch (type) { // tuned on Radeon 8060S (gfx1151)
            case GGML_TYPE_Q8_0:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc)) {
        switch (type) { // tuned on Radeon RX 6600M (gfx1032) and RX 6750 XT (gfx1031)
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q8_0:
                return ne11 <= 4;
            case GGML_TYPE_Q6_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_MXFP4:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q5_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q8_0:
                    return ne11 <= 6;
                case GGML_TYPE_Q2_K:
                    return ne11 <= 4;
                case GGML_TYPE_Q3_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q4_K:
                    return ne11 <= 2;
                case GGML_TYPE_Q5_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q6_K:
                    return ne11 <= 4;
                case GGML_TYPE_IQ1_S:
                    return ne11 <= 5;
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_XS:
                    return ne11 <= 6;
                default:
                    return ne11 <= MMVQ_MAX_BATCH_SIZE;
            }
        }
        switch (type) { // tuned for CDNA2
            case GGML_TYPE_Q2_K:
                return ne11 <= 5;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 3;
            case GGML_TYPE_Q6_K:
                return ne11 <= 5;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    // VEGA20 devices are the only devices with dense MMQ -> ggml_cuda_should_use_mmq()
    if (cc == GGML_CUDA_CC_VEGA20) {
        switch (type) { // tuned on MI50 (gfx906)
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_Q8_0:
                return ne11 <= 5;
            case GGML_TYPE_NVFP4:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    return ne11 <= MMVQ_MAX_BATCH_SIZE;
}
#endif // MMVQ_DEFINE_HOST_API

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
#if defined(RDNA4)
    return get_mmvq_mmid_max_batch_rdna4(type);
#elif defined(RDNA3) || defined(RDNA4_M)
    return get_mmvq_mmid_max_batch_rdna3(type);
#elif defined(RDNA2) || defined(RDNA1)
    return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
#elif defined(CDNA)
    return get_mmvq_mmid_max_batch_cdna(type);
#elif defined(GCN)
    return get_mmvq_mmid_max_batch_gcn(type);
#elif !defined(GGML_USE_MUSA) && (__CUDA_ARCH__ == GGML_CUDA_CC_PASCAL || __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_BATCH_SIZE;
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return get_mmvq_mmid_max_batch_turing_plus(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, bool small_k = false, bool halve_iters = false) {
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A) {
        // Pascal cc 6.1/6.2 decode is bandwidth-bound on small SMs: 2 warps beat 4 for single-token.
        if (table_id == MMVQ_PARAMETERS_PASCAL_DP4A && ncols_dst == 1) {
            return 2;
        }
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
                return 2;
            case 2:
            case 3:
                return type == GGML_TYPE_Q3_K ? 1 : 2;
            case 4:
                return type == GGML_TYPE_Q6_K? 1 : 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA2 && ncols_dst == 1) {
        switch (type) {
            case GGML_TYPE_Q8_0:
                return small_k ? (halve_iters ? 2 : 1) : (halve_iters ? 8 : 4);
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                    return 8;
                case GGML_TYPE_Q6_K:
                    return 2;
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                return 1;
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_TURING) {
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_TQ1_0:
                    return 2;
                default:
                    return 4;
            }
        }
        switch (ncols_dst) {
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GB10) {
        const int generic = calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
        // Only worth the wider block when it actually retires the K loop in half the trips (Observation)
        if (ncols_dst == 1 && !small_k && halve_iters) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return 2 * generic;
                default:
                    break;
            }
        }
        return generic;
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        return calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
    }
    return 1;
}

// Low bit types load few weight bytes per thread, a second row per block shares the q8_1 loads and adds memory parallelism.
static constexpr __host__ __device__ bool mmvq_two_rows_ncols1(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
            return true;
        default:
            return false;
    }
}

static constexpr __host__ __device__ int calc_rows_per_block(ggml_type type, int ncols_dst, int table_id, bool small_k = false, int nwarps = 1) {
    if (table_id == MMVQ_PARAMETERS_RDNA2) {
        if (ncols_dst == 1 && small_k) {
            return type == GGML_TYPE_ZNQ4_M ? 2 : 4;
        }
        switch (ncols_dst) { // tuned on Radeon RX 6600M (gfx1032)
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_GCN || table_id == MMVQ_PARAMETERS_TURING || table_id == MMVQ_PARAMETERS_GB10 || table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                if (table_id == MMVQ_PARAMETERS_GB10) {
                    return type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_S ? 2 : 1;
                }
                if (table_id == MMVQ_PARAMETERS_TURING && (type == GGML_TYPE_TQ1_0 || type == GGML_TYPE_TQ2_0)) {
                    return 4;
                }
                return (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_RDNA1) && mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                // One row per warp (more rows per block, more loads in flight) for these types, measured on Jetson Orin Nano.
                // Other types are faster in isolated mat-vec too, but gained at most 2 % end to end.
                switch (type) {
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ4_NL:
                        return nwarps;
                    default:
                        break;
                }
                return mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    return 1;
}

template <ggml_type type, int ncols_dst = 1>
static __device__ __forceinline__ const int8_t * mmvq_init_znq_lds(int8_t * znq_table_lds) {
#if defined(GGML_USE_HIP)
    if constexpr (ncols_dst > 1 && znq_lds_table_nbytes_cuda(type) > 0) {
        znq_load_table_lds_cuda<type>(
            znq_table_lds, threadIdx.y * blockDim.x + threadIdx.x, blockDim.y * blockDim.x);
        __syncthreads();
        return znq_table_lds;
    }
#endif
    GGML_UNUSED(znq_table_lds);
    return nullptr;
}

template <ggml_type type, int vdr>
static __device__ __forceinline__ float mmvq_vec_dot(
        vec_dot_q_cuda_t vec_dot_q_cuda, const void * __restrict__ vx, const block_q8_1 * __restrict__ y,
        const int kbx, const int kqs, const int8_t * znq_table) {
    if constexpr (znq_bits_cuda(type) != 0) {
        return vec_dot_znq_q8_1_lds<znq_bits_cuda(type), vdr, znq_group_cuda(type), znq_selector_bits_cuda(type)>(
            vx, y, kbx, kqs, znq_table);
    } else {
        GGML_UNUSED(znq_table);
        return vec_dot_q_cuda(vx, y, kbx, kqs);
    }
}

// The type of dst is a runtime value: as a template parameter it would double the number of compiled kernels.
template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false, int rows_override = 0, int subgroups = 1, int vdr_override = 0>
__launch_bounds__(((get_device_table_id() == MMVQ_PARAMETERS_RDNA2 && subgroups > 1) ? 1 : calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters))*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, void * dst_ptr,
        const ggml_type type_dst, const uint32_t ncols_x, const uint32_t nrows_dst, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride, const uint32_t nrows_x) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    void          * GGML_CUDA_RESTRICT dst = dst_ptr; // of type type_dst

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int rows_per_warp = table_id == MMVQ_PARAMETERS_RDNA2 ? subgroups : 1;
    constexpr int vdr = vdr_override ? vdr_override : get_vdr_mmvq(type);
    constexpr int nwarps = rows_per_warp > 1 ? 1 : calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    constexpr int rows_per_thread = rows_per_warp > 1 ? 1 : rows_override ? rows_override : calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size() / rows_per_warp;
    static_assert(rows_per_warp == 1 || nwarps == 1, "subgroup rows require one physical wave");
    static_assert(rows_per_warp == 1 || (znq_bits_cuda(type) != 0 && qi % vdr == 0 && warp_size >= qi/vdr), "subgroups must cover a complete ZNQ block");

    // a gate costs a second dot product and reduction buffer per column, so wider kernels fuse only the epilogue
    constexpr bool supports_gate = ncols_dst == 1;

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda<type, vdr>();

    constexpr int znq_lds_bytes = ncols_dst > 1 ? znq_lds_table_nbytes_cuda(type) : 0;
    __shared__ alignas(4) int8_t znq_table_lds[znq_lds_bytes > 0 ? znq_lds_bytes : 1];
    const int8_t * znq_table = mmvq_init_znq_lds<type, ncols_dst>(znq_table_lds);

    const     int lane = threadIdx.x % warp_size;
    const     int tid = warp_size*threadIdx.y + lane;
    const     int row0 = rows_per_warp > 1 ? rows_per_warp*blockIdx.x + threadIdx.x / warp_size : rows_per_thread*blockIdx.x;
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    ggml_cuda_pdl_sync();
    if constexpr (rows_per_warp > 1) {
        if (uint32_t(row0) >= nrows_x) {
            return;
        }
    }
    sample_dst = blockIdx.z;
    if (ncols_dst == 1 && ids) {
        const int32_t id = shared_expert ? 0 : ids[channel_dst];
        if (id < 0) {
            // a negative id skips the expert, its rows of the result are zero
            auto write_zero = [&](const int64_t i_dst) {
                switch (type_dst) {
                    case GGML_TYPE_F32:
                        ((float *) dst)[i_dst] = 0.0f;
                        break;
                    case GGML_TYPE_BF16:
                        ((nv_bfloat16 *) dst)[i_dst] = ggml_cuda_cast<nv_bfloat16>(0.0f);
                        break;
                    default:
                        __trap(); // the host code allows F32 and BF16 results only
                }
            };
            if constexpr (rows_per_warp > 1) {
                if (lane == 0) {
                    write_zero(sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0);
                }
            } else if (threadIdx.y == 0 && threadIdx.x < rows_per_thread && (rows_per_thread == 1 || uint32_t(row0 + threadIdx.x) < nrows_dst)) {
                write_zero(sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0 + threadIdx.x);
            }
            return;
        }
        channel_x = id;
        channel_y = fastmodulo(channel_dst, nchannels_y);
    } else {
        channel_x = shared_expert ? 0 : fastdiv(channel_dst, channel_ratio);
        channel_y = channel_dst;
    }

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op active_glu;
    float glu_limit = 0.0f;

    if constexpr (has_fusion) {
        use_gate      = supports_gate && fusion.gate != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            use_scale      = fusion.x_scale    != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
            x_scale        = (const float *) fusion.x_scale;
            gate_scale     = (const float *) fusion.gate_scale;
        }
    }


    [[maybe_unused]] float x_biases[ncols_dst]    = { 0.0f };
    [[maybe_unused]] float gate_biases[ncols_dst] = { 0.0f };
    [[maybe_unused]] float x_scales = 1.0f;
    [[maybe_unused]] float gate_scales = 1.0f;
    if constexpr (has_fusion) {
        // 1. Hide latency by prefetching bias, gates and scales here
        // 2. load only on threads that won't die after partial sum calculation
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (lane < rows_per_thread && threadIdx.y == 0 &&
            (rows_per_thread == 1 || uint32_t(row0 + lane) < nrows_x)) {
            if (use_bias) {
                // an F32 bias, or a BF16 one of a BF16 result
                if (fusion.x_bias_type == GGML_TYPE_BF16) {
                    const nv_bfloat16 * x_bias_bf16 = (const nv_bfloat16 *) fusion.x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        x_biases[j] = ggml_cuda_cast<float>(x_bias_bf16[j * stride_col_dst + lane]);
                    }
                } else {
                    x_bias = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        x_biases[j] = x_bias[j * stride_col_dst + lane];
                    }
                }
            }
            if constexpr (supports_gate) {
                if (use_gate_bias) {
                    gate_bias = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        gate_biases[j] = gate_bias[j * stride_col_dst + lane];
                    }
                }
            }
            if constexpr (type == GGML_TYPE_NVFP4) {
                if (use_scale) {
                    x_scales = x_scale[ids ? channel_x : 0];
                }
                if constexpr (supports_gate) {
                    if (use_gate_scale) {
                        gate_scales = gate_scale[ids ? channel_x : 0];
                    }
                }
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_thread] = {{0.0f}};
    [[maybe_unused]] float tmp_gate[supports_gate ? ncols_dst : 1][rows_per_thread] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
        // start the next iterations' weight loads early
        if constexpr (mmvq_should_prefetch(type)) {
            // loop iterations, not blocks; q3_K and q6_K keep the distance in blocks they had with vdr 1
            constexpr int pf_dist = type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K ? 1 : 2;
            const int kbx_pf = kbx + pf_dist*blocks_per_iter;
            if (kbx_pf < blocks_per_row_x) {
#pragma unroll
                for (int i = 0; i < rows_per_thread; ++i) {
                    const size_t off = (size_t)(kbx_offset + i*stride_row_x + kbx_pf) * ggml_cuda_type_traits<type>::bs;
                    ggml_cuda_prefetch_l2((const char *) vx + off);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_prefetch_l2((const char *) vgate + off);
                        }
                    }
                }
            }
        }
#endif

        if constexpr (table_id == MMVQ_PARAMETERS_RDNA2 && znq_bits_cuda(type) != 0 && ncols_dst > 1) {
#pragma unroll
            for (int i = 0; i < rows_per_thread; ++i) {
                if (rows_per_thread > 1 && uint32_t(row0 + i) >= nrows_x) {
                    continue;
                }
                float sums[ncols_dst];
                vec_dot_znq_q8_1_multi<type, vdr>(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs, stride_col_y, sums, znq_table);
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    tmp[j][i] += sums[j];
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                for (int i = 0; i < rows_per_thread; ++i) {
                    if (rows_per_thread > 1 && uint32_t(row0 + i) >= nrows_x) {
                        continue;
                    }
                    tmp[j][i] += mmvq_vec_dot<type, vdr>(
                        vec_dot_q_cuda, vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs, znq_table);
                    if constexpr (has_fusion && supports_gate && !small_k) {
                        if (use_gate) {
                            tmp_gate[j][i] += mmvq_vec_dot<type, vdr>(
                                vec_dot_q_cuda, vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs, znq_table);
                        }
                    }
                }
            }
        }
    }

    // With several rows per block (small_k), it is faster to read the gate weights in a separate loop
    if constexpr (has_fusion && supports_gate && small_k) {
        if (use_gate) {
            for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                const int kby = kbx * (qk/QK8_1);
                const int kqs = vdr * (tid % (qi/vdr));
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                    for (int i = 0; i < rows_per_thread; ++i) {
                        if (rows_per_thread > 1 && uint32_t(row0 + i) >= nrows_x) {
                            continue;
                        }
                        tmp_gate[j][i] += mmvq_vec_dot<type, vdr>(
                            vec_dot_q_cuda, vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs, znq_table);
                    }
                }
            }
        }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_thread][warp_size];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(has_fusion && supports_gate && (nwarps-1 > 0)) ? nwarps-1 : 1][supports_gate ? ncols_dst : 1][rows_per_thread][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_thread; ++i) {
                tmp_shared[threadIdx.y-1][j][i][lane] = tmp[j][i];
                if constexpr (has_fusion && supports_gate) {
                    if (use_gate) {
                        tmp_shared_gate[threadIdx.y-1][j][i][lane] = tmp_gate[j][i];
                    }
                }
            }
        }
    }
    if constexpr (nwarps > 1) {
        __syncthreads();
    }
    if (threadIdx.y > 0) {
        return;
    }

    const int64_t offset_dst = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result, dst_row0 is of the type of dst
    const auto write_back = [&](auto * dst_row0) {
        typedef std::remove_pointer_t<decltype(dst_row0)> dst_t;
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_thread; ++i) {
#pragma unroll
                for (int l = 0; l < nwarps-1; ++l) {
                    tmp[j][i] += tmp_shared[l][j][i][lane];
                    if constexpr (has_fusion && supports_gate) {
                        if (use_gate) {
                            tmp_gate[j][i] += tmp_shared_gate[l][j][i][lane];
                        }
                    }
                }

                tmp[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[j][i]) : warp_reduce_sum<warp_size>(tmp[j][i]);
                if constexpr (has_fusion && supports_gate) {
                    if (use_gate) {
                        tmp_gate[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[j][i]) : warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                    }
                }

                if (lane == i && (rows_per_thread == 1 || uint32_t(row0 + i) < nrows_x)) {
                    float result = tmp[j][i];
                    if constexpr (has_fusion) {
                        if constexpr (type == GGML_TYPE_NVFP4) {
                            result *= x_scales;
                        }
                        result += x_biases[j];
                        if constexpr (supports_gate) {
                            if (use_gate) {
                                float gate_value = tmp_gate[j][i];
                                if constexpr (type == GGML_TYPE_NVFP4) {
                                    gate_value *= gate_scales;
                                }
                                gate_value += gate_biases[j];
                                switch (active_glu) {
                                    case GGML_GLU_OP_SWIGLU:
                                        result *= ggml_cuda_op_silu_single(gate_value);
                                        break;
                                    case GGML_GLU_OP_GEGLU:
                                        result *= ggml_cuda_op_gelu_single(gate_value);
                                        break;
                                    case GGML_GLU_OP_SWIGLU_OAI:
                                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                        break;
                                    case GGML_GLU_OP_SWIGLU_CLAMP:
                                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                        break;
                                    default:
                                        result = result * gate_value;
                                        break;
                                }
                            }
                        }
                    }
                    dst_row0[j*stride_col_dst + i] = ggml_cuda_cast<dst_t>(result);
                }
            }
        }
    };
    switch (type_dst) {
        case GGML_TYPE_F32:
            write_back((float *) dst + offset_dst);
            break;
        case GGML_TYPE_BF16:
            write_back((nv_bfloat16 *) dst + offset_dst);
            break;
        default:
            __trap(); // the host code allows F32 and BF16 results only
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale, tmp_gate);
    }
    if constexpr (!supports_gate) {
        GGML_UNUSED_VARS(use_gate, use_gate_bias, use_gate_scale, active_glu, glu_limit, vgate, gate_bias, gate_scale,
                         gate_biases, gate_scales, tmp_gate);
    }
    if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scales, gate_scales);
    }
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
// This kernel has few compiled configurations, so the type of dst is a template parameter.
template <ggml_type type, int c_rows_per_block, bool has_fusion, ggml_type type_dst>
#if defined(GGML_USE_HIP) && defined(RDNA2)
__launch_bounds__(ggml_cuda_get_physical_warp_size(), 1)
#else
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type>()*ggml_cuda_get_physical_warp_size(), 1)
#endif
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        ggml_cuda_float_type_t<type_dst> * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    dst_t         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    constexpr int znq_lds_bytes = znq_lds_table_nbytes_cuda(type);
    __shared__ alignas(4) int8_t znq_table_lds[znq_lds_bytes > 0 ? znq_lds_bytes : 1];
    const int8_t * znq_table = mmvq_init_znq_lds<type, 2>(znq_table_lds);

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = (dst_t *) fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    // fuse gate, bias, scales, and glu_op into the up projection
    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            x_scale    = (const float *) fusion.x_scale;
            gate_scale = (const float *) fusion.gate_scale;
        }
    }

#if defined(GGML_USE_HIP) && defined(RDNA2)
    const uint32_t token_idx   = blockIdx.z;
#else
    const uint32_t token_idx   = threadIdx.y;
#endif
    const int      row0        = c_rows_per_block*blockIdx.x;
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;

    if (token_idx >= ncols_dst) {
        return;
    }

    ggml_cuda_pdl_sync();
    const int32_t id = shared_expert ? 0 : ids[channel_dst + token_idx * ids_stride];
    if (id < 0) {
        // a negative id skips the expert, its rows of the result are zero
        if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = ggml_cuda_cast<dst_t>(0.0f);
        }
        return;
    }
    const uint32_t channel_x = id;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            if (c_rows_per_block > 1 && uint32_t(row0 + i) >= nrows_x) {
                continue;
            }
            tmp[i] += mmvq_vec_dot<type, vdr>(vec_dot_q_cuda, vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs, znq_table);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[i] += mmvq_vec_dot<type, vdr>(vec_dot_q_cuda, vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs, znq_table);
                }
            }
        }
    }

    ggml_cuda_pdl_lc();

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[i]) : warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = tmp[threadIdx.x];
        if constexpr (has_fusion) {
            const uint32_t bias_idx = channel_x*stride_channel_dst + row0 + threadIdx.x;

            if constexpr (type == GGML_TYPE_NVFP4) {
                if (x_scale) {
                    result *= x_scale[channel_x];
                }
            }
            if (x_bias) {
                result += x_bias[bias_idx];
            }
            if (use_gate) {
                float gate_value = tmp_gate[threadIdx.x];
                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (gate_scale) {
                        gate_value *= gate_scale[channel_x];
                    }
                }
                if (gate_bias) {
                    gate_value += gate_bias[bias_idx];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                        break;
                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
        }
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = ggml_cuda_cast<dst_t>(result);
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
}

template<ggml_type type>
static std::pair<dim3, dim3> calc_launch_params(
        const int ncols_dst, const int nrows_x, const int nchannels_dst, const int nsamples_or_ntokens,
        const int warp_size, const mmvq_parameter_table_id table_id, const bool small_k = false, const bool halve_iters = false, const int rows_override = 0, const bool force_1warp = false) {
    const int nwarps = force_1warp ? 1 : calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    const int rpb = rows_override ? rows_override : calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    const int64_t nblocks = (nrows_x + rpb - 1) / rpb;
    const dim3 block_nums(nblocks, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(warp_size, nwarps, 1);
    return {block_nums, block_dims};
}

template<ggml_type type, int c_ncols_dst, bool small_k = false, bool halve_iters = false, int rows_override = 0, int subgroups = 1, int vdr_override = 0>
static void mul_mat_vec_q_switch_fusion(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const uint32_t ncols_x, const uint32_t nrows_dst, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const int nbytes_shared,
        const uint32_t ids_stride, cudaStream_t stream, const uint32_t nrows_x) {

    GGML_ASSERT(nrows_x > 0);
    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
    if constexpr (c_ncols_dst <= MMVQ_DENSE_FUSION_MAX_COLS) {
        if (has_fusion) {
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters, rows_override, subgroups, vdr_override>, launch_params,
                 vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, nrows_x);
            return;
        }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst <= MMVQ_DENSE_FUSION_MAX_COLS");

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters, rows_override, subgroups, vdr_override>, launch_params,
        vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, nrows_x);
}

#if defined(GGML_USE_HIP)
extern thread_local const uint4 * g_mmvq_moe_groups;

template <ggml_type type, int c_rows_per_block, int C>
static __device__ __forceinline__ void mmvq_moe_group_dot_block(
        const void * __restrict__ vx,
        const block_q8_1 * const (&y_ptrs)[C],
        const int kbx_offset,
        const int kbx,
        const int kby,
        const int kqs,
        const uint32_t nrows_x,
        const int row0,
        const uint32_t stride_row_x,
        const int8_t * znq_table,
        float (&acc)[C][c_rows_per_block]) {
    constexpr int vdr = get_vdr_mmvq(type);
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        if (c_rows_per_block > 1 && uint32_t(row0 + i) >= nrows_x) {
            continue;
        }
        if constexpr (type == GGML_TYPE_MXFP4) {
            const block_mxfp4 * bq4 = (const block_mxfp4 *) vx + kbx_offset + i * stride_row_x + kbx;
            const float dx = ggml_cuda_e8m0_to_fp32(bq4->e) * 0.5f;
            int sumi[C] = {};
#pragma unroll
            for (int l = 0; l < VDR_MXFP4_Q8_1_MMVQ; ++l) {
                const int aux_q4 = get_int_b1(bq4->qs, kqs + l);
                const int2 v = get_int_from_table_16(aux_q4, kvalues_mxfp4);
#pragma unroll
                for (int m = 0; m < C; ++m) {
                    const int * q8 = (const int *) y_ptrs[m][kby].qs + kqs;
                    sumi[m] = ggml_cuda_dp4a(v.x, q8[l + 0], sumi[m]);
                    sumi[m] = ggml_cuda_dp4a(v.y, q8[l + 4], sumi[m]);
                }
            }
#pragma unroll
            for (int m = 0; m < C; ++m) {
                acc[m][i] += dx * __low2float(y_ptrs[m][kby].ds) * sumi[m];
            }
        } else {
            constexpr int bits = znq_bits_cuda(type);
            constexpr int group = znq_group_cuda(type);
            constexpr int selector_bits = znq_selector_bits_cuda(type);
            const uint8_t * block = (const uint8_t *) vx +
                int64_t(kbx_offset + i * stride_row_x + kbx) * (znq_header_cuda<bits, group, selector_bits>() + 4 * bits);
            const float dx = znq_scale_cuda(block[0]);
            int sumi[C] = {};
#pragma unroll
            for (int l = 0; l < vdr; ++l) {
                const int qv = znq_pack4_cuda<bits, (vdr > 1), group, selector_bits>(block, 4 * (kqs + l), znq_table);
#pragma unroll
                for (int m = 0; m < C; ++m) {
                    sumi[m] = ggml_cuda_dp4a(qv, get_int_b2(y_ptrs[m][kby].qs, kqs + l), sumi[m]);
                }
            }
#pragma unroll
            for (int m = 0; m < C; ++m) {
                acc[m][i] += dx * __low2float(y_ptrs[m][kby].ds) * sumi[m];
            }
        }
    }
}

template <ggml_type type, int c_rows_per_block, bool has_fusion, ggml_type type_dst, int C>
static __device__ __forceinline__ void mmvq_moe_group_run(
        const void * __restrict__ vx,
        const void * __restrict__ vy,
        const uint4 g,
        const ggml_cuda_mm_fusion_args_device & fusion,
        ggml_cuda_float_type_t<type_dst> * __restrict__ dst,
        const uint32_t ncols_x,
        const uint3 nchannels_y,
        const uint32_t nrows_x,
        const uint32_t stride_row_x,
        const uint32_t stride_col_y,
        const uint32_t stride_col_dst,
        const uint32_t stride_channel_x,
        const uint32_t stride_channel_y,
        const uint32_t stride_channel_dst,
        const int8_t * znq_table) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    const uint32_t channel_x = uint32_t(g.x);
    const int row0 = c_rows_per_block * blockIdx.x;
    const int blocks_per_row_x = ncols_x / qk;
    const int kbx_offset = channel_x * stride_channel_x + row0 * stride_row_x;

    uint32_t ch[C];
    uint32_t tok[C];
    const block_q8_1 * y_ptrs[C];
#pragma unroll
    for (int m = 0; m < C; ++m) {
        const uint32_t route = (m == 0) ? (g.z & 0xffffu) : (m == 1) ? (g.z >> 16) : (m == 2) ? (g.w & 0xffffu) : (g.w >> 16);
        ch[m]  = route & 0xffu;
        tok[m] = route >> 8;
        const uint32_t cy = fastmodulo(ch[m], nchannels_y);
        y_ptrs[m] = ((const block_q8_1 *) vy) + cy * stride_channel_y + tok[m] * stride_col_y;
    }

    const bool use_gate = has_fusion && fusion.gate != nullptr;
    const void * vgate = use_gate ? fusion.gate : nullptr;

    float acc[C][c_rows_per_block] = {};
    float acc_gate[C][c_rows_per_block] = {};

    for (int kbx = threadIdx.x / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi / vdr));
        mmvq_moe_group_dot_block<type, c_rows_per_block, C>(
            vx, y_ptrs, kbx_offset, kbx, kby, kqs, nrows_x, row0, stride_row_x, znq_table, acc);
        if constexpr (has_fusion) {
            if (use_gate) {
                mmvq_moe_group_dot_block<type, c_rows_per_block, C>(
                    vgate, y_ptrs, kbx_offset, kbx, kby, kqs, nrows_x, row0, stride_row_x, znq_table, acc_gate);
            }
        }
    }

    ggml_cuda_pdl_lc();

#pragma unroll
    for (int m = 0; m < C; ++m) {
#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            acc[m][i] = (m == 0 && i == 0) ? warp_reduce_sum<warp_size, true>(acc[m][i]) : warp_reduce_sum<warp_size>(acc[m][i]);
            if constexpr (has_fusion) {
                if (use_gate) {
                    acc_gate[m][i] = warp_reduce_sum<warp_size>(acc_gate[m][i]);
                }
            }
        }
    }

    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        const float * x_bias    = has_fusion ? (const float *) fusion.x_bias : nullptr;
        const float * gate_bias = has_fusion ? (const float *) fusion.gate_bias : nullptr;
        const uint32_t bias_idx = channel_x * stride_channel_dst + row0 + threadIdx.x;
        const float xb = x_bias ? x_bias[bias_idx] : 0.0f;
        const float gb = (use_gate && gate_bias) ? gate_bias[bias_idx] : 0.0f;
#pragma unroll
        for (int m = 0; m < C; ++m) {
            float result = acc[m][threadIdx.x];
            if constexpr (has_fusion) {
                result += xb;
                if (use_gate) {
                    float gate_value = acc_gate[m][threadIdx.x] + gb;
                    switch (fusion.glu_op) {
                        case GGML_GLU_OP_SWIGLU:       result *= ggml_cuda_op_silu_single(gate_value); break;
                        case GGML_GLU_OP_GEGLU:        result *= ggml_cuda_op_gelu_single(gate_value); break;
                        case GGML_GLU_OP_SWIGLU_OAI:   result = ggml_cuda_op_swiglu_oai_single(gate_value, result); break;
                        case GGML_GLU_OP_SWIGLU_CLAMP: result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, fusion.glu_limit); break;
                        default:                       result *= gate_value; break;
                    }
                }
            }
            dst[ch[m] * stride_channel_dst + tok[m] * stride_col_dst + row0 + threadIdx.x] = ggml_cuda_cast<dst_t>(result);
        }
    }
}

template <ggml_type type, int c_rows_per_block, bool has_fusion, ggml_type type_dst>
__launch_bounds__(ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe_grouped(
        const void * vx_ptr, const void * vy_ptr, const uint4 * __restrict__ moe_groups,
        const ggml_cuda_mm_fusion_args_device fusion,
        ggml_cuda_float_type_t<type_dst> * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst) {
    if constexpr (type == GGML_TYPE_MXFP4 || znq_bits_cuda(type) != 0) {
        typedef ggml_cuda_float_type_t<type_dst> dst_t;
        const uint32_t gid = blockIdx.z * gridDim.y + blockIdx.y;
        const uint4 g = moe_groups[gid];
        const uint32_t cnt = g.y;
        if (cnt == 0u) {
            return;
        }
        const int32_t id = int32_t(g.x);
        const int row0 = c_rows_per_block * blockIdx.x;
        if (id < 0) {
            if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
                const uint32_t route = g.z & 0xffffu;
                const uint32_t ch = route & 0xffu;
                const uint32_t tok = route >> 8;
                dst_ptr[ch * stride_channel_dst + tok * stride_col_dst + row0 + threadIdx.x] = ggml_cuda_cast<dst_t>(0.0f);
            }
            return;
        }

        constexpr int znq_lds_bytes = znq_lds_table_nbytes_cuda(type);
        __shared__ alignas(4) int8_t znq_table_lds[znq_lds_bytes > 0 ? znq_lds_bytes : 1];
        const int8_t * znq_table = mmvq_init_znq_lds<type, 2>(znq_table_lds);

        ggml_cuda_pdl_sync();

        switch (cnt) {
            case 1:
                mmvq_moe_group_run<type, c_rows_per_block, has_fusion, type_dst, 1>(
                    vx_ptr, vy_ptr, g, fusion, dst_ptr, ncols_x, nchannels_y, nrows_x,
                    stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, znq_table);
                break;
            case 2:
                mmvq_moe_group_run<type, c_rows_per_block, has_fusion, type_dst, 2>(
                    vx_ptr, vy_ptr, g, fusion, dst_ptr, ncols_x, nchannels_y, nrows_x,
                    stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, znq_table);
                break;
            case 3:
                mmvq_moe_group_run<type, c_rows_per_block, has_fusion, type_dst, 3>(
                    vx_ptr, vy_ptr, g, fusion, dst_ptr, ncols_x, nchannels_y, nrows_x,
                    stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, znq_table);
                break;
            default:
                mmvq_moe_group_run<type, c_rows_per_block, has_fusion, type_dst, 4>(
                    vx_ptr, vy_ptr, g, fusion, dst_ptr, ncols_x, nchannels_y, nrows_x,
                    stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, znq_table);
                break;
        }
    }
}
#endif

template <ggml_type type>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream) {

    constexpr int rows_per_block = 2; // 2 gives best perf based on tuning
    const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    // On RDNA2, map tokens to gridDim.z so each 32-thread wave retires immediately on padded id==-1
    // routes and unrelated expert rows do not share a 256-thread workgroup.
    const bool split_tokens_z = GGML_CUDA_CC_IS_RDNA2(cc);
    const dim3 block_nums(nblocks_rows, nchannels_dst + (fusion.shared_up != nullptr), split_tokens_z ? ncols_dst : 1);
    const dim3 block_dims(warp_size, split_tokens_z ? 1 : ncols_dst);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;

#if defined(GGML_USE_HIP)
    if constexpr (type == GGML_TYPE_MXFP4 || znq_bits_cuda(type) != 0) {
        if (split_tokens_z && g_mmvq_moe_groups != nullptr && fusion.shared_up == nullptr &&
                fusion.x_scale == nullptr && fusion.gate_scale == nullptr) {
            const auto launch_g = [&](auto kernel, auto * dst_d) {
                ggml_cuda_kernel_launch(kernel, launch_params,
                    vx, vy, g_mmvq_moe_groups, fusion, dst_d, ncols_x, nchannels_y, nrows_x,
                    stride_row_x, stride_col_y, stride_col_dst,
                    stride_channel_x, stride_channel_y, stride_channel_dst);
            };
            switch (type_dst) {
                case GGML_TYPE_F32:
                    if (has_fusion) {
                        launch_g(mul_mat_vec_q_moe_grouped<type, rows_per_block, true,  GGML_TYPE_F32>, (float *) dst);
                    } else {
                        launch_g(mul_mat_vec_q_moe_grouped<type, rows_per_block, false, GGML_TYPE_F32>, (float *) dst);
                    }
                    return;
                case GGML_TYPE_BF16:
                    if (has_fusion) {
                        launch_g(mul_mat_vec_q_moe_grouped<type, rows_per_block, true,  GGML_TYPE_BF16>, (nv_bfloat16 *) dst);
                    } else {
                        launch_g(mul_mat_vec_q_moe_grouped<type, rows_per_block, false, GGML_TYPE_BF16>, (nv_bfloat16 *) dst);
                    }
                    return;
                default:
                    GGML_ABORT("fatal error");
            }
        }
    }
#endif

    const auto launch = [&](auto kernel, auto * dst_d) {
        ggml_cuda_kernel_launch(kernel, launch_params,
            vx, vy, ids, fusion, dst_d, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride);
    };

    switch (type_dst) {
        case GGML_TYPE_F32:
            if (has_fusion) {
                launch(mul_mat_vec_q_moe<type, rows_per_block, true,  GGML_TYPE_F32>, (float *) dst);
            } else {
                launch(mul_mat_vec_q_moe<type, rows_per_block, false, GGML_TYPE_F32>, (float *) dst);
            }
            break;
        case GGML_TYPE_BF16:
            if (has_fusion) {
                launch(mul_mat_vec_q_moe<type, rows_per_block, true,  GGML_TYPE_BF16>, (nv_bfloat16 *) dst);
            } else {
                launch(mul_mat_vec_q_moe<type, rows_per_block, false, GGML_TYPE_BF16>, (nv_bfloat16 *) dst);
            }
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

template <ggml_type type>
void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const int nrows_x, const int ncols_dst, const int nrows_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE);

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    const bool has_ids = ids != nullptr;

    // How the K loop divides up at the baseline block width, both decisions below use these.
    constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
    constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
    const int vdr = GGML_CUDA_CC_IS_RDNA2(cc) ? get_vdr_znq_rdna2(type, get_vdr_mmvq(type)) : get_vdr_mmvq(type);
    const int     blocks_per_row_x      = ncols_x / qk;
    const int     blocks_per_iter_1warp = vdr * warp_size / qi;

    const auto should_use_small_k = [&](int c_ncols_dst) {
        if (table_id == MMVQ_PARAMETERS_RDNA2 && c_ncols_dst == 1 && type == GGML_TYPE_ZNQ4_M) {
            return !has_ids && !fusion.shared_up && nrows_x >= 4096 && ncols_x >= 2048;
        }
        if (table_id == MMVQ_PARAMETERS_RDNA2 && c_ncols_dst == 1 &&
                (type == GGML_TYPE_ZNQ4_L || type == GGML_TYPE_ZNQ6_M)) {
            // Dense ZNQ6_M is dispatched separately; keep the routed/shared grouped policy.
            // Four-row groups need enough output rows to populate the device.
            return nrows_x >= 4096 && ncols_x >= (type == GGML_TYPE_ZNQ6_M ? 2048 : 4096);
        }
        if (table_id == MMVQ_PARAMETERS_RDNA2 && c_ncols_dst == 1 && type == GGML_TYPE_Q8_0) {
            // Group medium-K rows only when enough rows remain to populate the device.
            const int grouped_k_limit = nrows_x >= 128 ? 16 : 4;
            return nrows_x >= 1024 || blocks_per_row_x < grouped_k_limit * blocks_per_iter_1warp;
        }
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration.
        const int  nwarps = calc_nwarps(type, c_ncols_dst, table_id);
        bool       use    = nwarps > 1 && blocks_per_row_x <= nwarps * blocks_per_iter_1warp;

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            if (ncols_dst == 1 &&
                    std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if ((ncols_dst == 1 && std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end()) ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                GGML_CUDA_CC_IS_RDNA(cc)) {
            use = false;
        }

        return use;
    };

    // Whether doubling nwarps pays off on the ncols_dst == 1 path, where K sets the K loop trip count.
    const auto should_halve_iters = [&] {
        if (table_id == MMVQ_PARAMETERS_RDNA2) {
            // Very thin, medium-K Q8 projections need more waves to hide dot-product latency.
            return type == GGML_TYPE_Q8_0 && nrows_x < 128 &&
                   blocks_per_row_x < 16 * blocks_per_iter_1warp;
        }
        if (table_id != MMVQ_PARAMETERS_GB10) {
            return false;
        }

        // Expert rows are gathered per token, so a wider block adds reduction work without reuse.
        if (has_ids) {
            return false;
        }

        const int blocks_per_iter = calc_nwarps(type, 1, table_id) * blocks_per_iter_1warp;
        const int iters           = (blocks_per_row_x + blocks_per_iter - 1) /  blocks_per_iter;
        const int iters_wide      = (blocks_per_row_x + blocks_per_iter * 2 - 1) / (blocks_per_iter * 2);

        // An odd trip count leaves half the wider block idle for its last iteration, that tail is
        // only affordable once the loop is long enough to dilute it to an eighth of the work (observation).
        const int idle = iters_wide * 2 - iters;

        return idle * 8 <= iters_wide * 2;
    };

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path - dedicated MoE kernel
        mul_mat_vec_q_moe_launch<type>(
            vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst, stream);
        return;
    }

#if defined(GGML_USE_HIP)
    if constexpr (znq_bits_cuda(type) != 0) {
        // ZNQ6_M benefits from full-block (vdr=8) 4-quad decode per lane on RDNA2.
        constexpr int dense_vdr = get_vdr_znq_rdna2(type);
        const bool dense_rdna2 = table_id == MMVQ_PARAMETERS_RDNA2 && ncols_dst == 1 && !has_ids && !fusion.shared_up;

        // Developer overrides isolate row grouping and dot width in the same binary.
        static const int rows_override = []() {
            const char * value = std::getenv("GGML_CUDA_ZNQ_MMVQ_ROWS");
            if (!value || !value[0]) {
                return 0;
            }
            if (value[1] == '\0' && (value[0] == '0' || value[0] == '1' || value[0] == '2' || value[0] == '4')) {
                return int(value[0] - '0');
            }
            GGML_ABORT("GGML_CUDA_ZNQ_MMVQ_ROWS must be 0, 1, 2, or 4");
        }();
        static const int vdr_override = []() {
            const char * value = std::getenv("GGML_CUDA_ZNQ_MMVQ_VDR");
            if (!value || !value[0]) {
                return 0;
            }
            if (value[1] == '\0' && (value[0] == '0' || value[0] == '2' || value[0] == '4' || value[0] == '8')) {
                return int(value[0] - '0');
            }
            GGML_ABORT("GGML_CUDA_ZNQ_MMVQ_VDR must be 0, 2, 4, or 8");
        }();
        if ((rows_override || vdr_override) && dense_rdna2) {
            const auto launch_vdr = [&](auto vdr_tag) {
                constexpr int dot_width = decltype(vdr_tag)::value;
                const auto launch_rows = [&](auto rows_tag) {
                    constexpr int rows = decltype(rows_tag)::value;
                    const auto dims = calc_launch_params<type>(1, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id, false, false, rows);
                    mul_mat_vec_q_switch_fusion<type, 1, false, false, rows, 1, dot_width>(
                        vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                        channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                        stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride, stream, nrows_x);
                };
                // A manual dot width without a row override uses one row per wave.
                switch (rows_override) {
                    case 0:
                    case 1: launch_rows(std::integral_constant<int, 1>{}); break;
                    case 2: launch_rows(std::integral_constant<int, 2>{}); break;
                    case 4: launch_rows(std::integral_constant<int, 4>{}); break;
                }
            };
            switch (vdr_override) {
                case 0: launch_vdr(std::integral_constant<int, dense_vdr>{}); break;
                case 2: launch_vdr(std::integral_constant<int, 2>{}); break;
                case 4: launch_vdr(std::integral_constant<int, 4>{}); break;
                case 8: launch_vdr(std::integral_constant<int, 8>{}); break;
            }
            return;
        }

        // Short rows leave at least half a wave idle. Four subgroups share the wave across rows.
        constexpr int subgroups = 4;
        const int dense_blocks_per_iter = dense_vdr * warp_size / qi;
        const bool dense_short_rdna2 = table_id == MMVQ_PARAMETERS_RDNA2 && ncols_dst <= 8 && !has_ids && !fusion.shared_up;
        if (dense_short_rdna2 && nrows_x >= 1024 && blocks_per_row_x <= dense_blocks_per_iter / 2) {
            constexpr int subgroup_vdr = type == GGML_TYPE_ZNQ6_M ? dense_vdr : 0;
            const auto launch_subgroup = [&](auto cols_tag) {
                constexpr int c_cols = decltype(cols_tag)::value;
                const auto dims = calc_launch_params<type>(c_cols, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id, false, false, subgroups, true);
                mul_mat_vec_q_switch_fusion<type, c_cols, false, false, 0, subgroups, subgroup_vdr>(
                    vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride, stream, nrows_x);
            };
            switch (ncols_dst) {
                case 1: launch_subgroup(std::integral_constant<int, 1>{}); break;
                case 2: launch_subgroup(std::integral_constant<int, 2>{}); break;
                case 3: launch_subgroup(std::integral_constant<int, 3>{}); break;
                case 4: launch_subgroup(std::integral_constant<int, 4>{}); break;
                case 5: launch_subgroup(std::integral_constant<int, 5>{}); break;
                case 6: launch_subgroup(std::integral_constant<int, 6>{}); break;
                case 7: launch_subgroup(std::integral_constant<int, 7>{}); break;
                case 8: launch_subgroup(std::integral_constant<int, 8>{}); break;
            }
            return;
        }

        if constexpr (type == GGML_TYPE_ZNQ6_M) {
            if (dense_rdna2) {
                const auto dims = calc_launch_params<type>(1, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id, false, true, 1);
                mul_mat_vec_q_switch_fusion<type, 1, false, false, 1, 1, dense_vdr>(
                    vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride, stream, nrows_x);
                return;
            }
        }
    }
#endif // defined(GGML_USE_HIP)

    switch (ncols_dst) {
        case 1: {
            // static, else MSVC lambda capture breaks the constexpr uses below
            static constexpr int c_ncols_dst = 1;

            // Tag types keep the flags compile-time, so __launch_bounds__ matches what is launched.
            const auto launch = [&](auto small_k_tag, auto halve_iters_tag) {
                constexpr bool c_small_k = decltype(small_k_tag)::value;
                // Types the table does not promote would compile a second, identical kernel.
                constexpr bool c_promoted =
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, true) !=
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, false) ||
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_RDNA2, false, true) !=
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_RDNA2, false, false);

                constexpr bool c_halve_iters = decltype(halve_iters_tag)::value && c_promoted;

                const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst + (fusion.shared_up != nullptr),
                                                                              nsamples_dst, warp_size, table_id, c_small_k, c_halve_iters);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst, c_small_k, c_halve_iters>(
                    vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    stream, nrows_x);
            };

            if (should_use_small_k(c_ncols_dst)) {
                if (table_id == MMVQ_PARAMETERS_RDNA2 && type == GGML_TYPE_Q8_0 && nrows_x < 1024 &&
                        blocks_per_row_x >= 2 * blocks_per_iter_1warp) {
                    launch(std::true_type{}, std::true_type{});
                } else {
                    launch(std::true_type{}, std::false_type{});
                }
            } else if (should_halve_iters()) {
                launch(std::false_type{}, std::true_type{});
            } else {
                launch(std::false_type{}, std::false_type{});
            }
        } break;
        case 2: {
            constexpr int c_ncols_dst = 2;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream, nrows_x);
        } break;
        case 3: {
            constexpr int c_ncols_dst = 3;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream, nrows_x);
        } break;
        case 4: {
            constexpr int c_ncols_dst = 4;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream, nrows_x);
        } break;
        case 5: {
            constexpr int c_ncols_dst = 5;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream, nrows_x);
        } break;
        case 6: {
            constexpr int c_ncols_dst = 6;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream, nrows_x);
        } break;
        case 7: {
            constexpr int c_ncols_dst = 7;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream, nrows_x);
        } break;
        case 8: {
            constexpr int c_ncols_dst = 8;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream, nrows_x);
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}

// The ordinary MMVQ+GLU fusion produces one F32 row at a time. The down
// projection immediately quantizes those rows back to Q8_1, so for the
// single-token cached-MoE path it is cheaper to group 32 output rows in one
// workgroup and emit the native Q8_1 block directly.
template <ggml_type type, int nwarps>
__launch_bounds__(nwarps * ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_glu_q8_1(
        const void * gate_ptr, const void * up_ptr, const block_q8_1 * y, const int32_t * ids,
        block_q8_1 * dst,
        const uint32_t ncols_x, const uint32_t stride_row_x, const uint32_t stride_channel_x,
        const uint32_t stride_sample_y, const uint32_t ids_stride, const uint32_t routes_per_token,
        const ggml_glu_op glu_op, const float glu_limit) {
    const void * GGML_CUDA_RESTRICT gate = gate_ptr;
    const void * GGML_CUDA_RESTRICT up   = up_ptr;

    constexpr int qk        = ggml_cuda_type_traits<type>::qk;
    constexpr int qi        = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr       = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    constexpr int znq_lds_bytes = znq_lds_table_nbytes_cuda(type);
    __shared__ alignas(4) int8_t znq_table_lds[znq_lds_bytes > 0 ? znq_lds_bytes : 1];
    const int8_t * znq_table = mmvq_init_znq_lds<type, 2>(znq_table_lds);

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int route = blockIdx.y;
    const int token = route / routes_per_token;
    const int id = route - token*routes_per_token;
    const int row_base = blockIdx.x * QK8_1;
    const int expert = ids[token*ids_stride + id];
    if (expert < 0) {
        if (warp == 0) {
            const int64_t blocks_per_route = gridDim.x;
            block_q8_1 & out = dst[(int64_t) route * blocks_per_route + blockIdx.x];
            out.qs[lane] = 0;
            if (lane == 0) {
                out.ds = make_half2(0.0f, 0.0f);
            }
        }
        return;
    }
    const int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    const block_q8_1 * y_token = y + token*stride_sample_y;

    __shared__ float values[QK8_1];

    // Each wave computes several complete gate/up rows. Keeping a whole Q8_1
    // block inside one workgroup gives us the cross-row reduction needed for
    // the Q8_1 scale without ever materializing the F32 GLU tensor.
    for (int r = warp; r < QK8_1; r += nwarps) {
        const int row = row_base + r;
        const int kbx_offset = expert * stride_channel_x + row * stride_row_x;
        float tmp_up = 0.0f;
        float tmp_gate = 0.0f;

        for (int kbx = lane / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk / QK8_1);
            const int kqs = vdr * (lane % (qi / vdr));
            tmp_up   += mmvq_vec_dot<type, vdr>(vec_dot_q_cuda, up,   &y_token[kby], kbx_offset + kbx, kqs, znq_table);
            tmp_gate += mmvq_vec_dot<type, vdr>(vec_dot_q_cuda, gate, &y_token[kby], kbx_offset + kbx, kqs, znq_table);
        }

        tmp_up   = warp_reduce_sum<warp_size>(tmp_up);
        tmp_gate = warp_reduce_sum<warp_size>(tmp_gate);

        if (lane == 0) {
            float result = tmp_up;
            switch (glu_op) {
                case GGML_GLU_OP_SWIGLU:
                    result *= ggml_cuda_op_silu_single(tmp_gate);
                    break;
                case GGML_GLU_OP_GEGLU:
                    result *= ggml_cuda_op_gelu_single(tmp_gate);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    result = ggml_cuda_op_swiglu_oai_single(tmp_gate, result);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    result = ggml_cuda_op_swiglu_clamp_single(tmp_gate, result, glu_limit);
                    break;
                default:
                    result *= tmp_gate;
                    break;
            }
            values[r] = result;
        }
    }

    __syncthreads();

    // Native MMVQ Q8_1 has 32 values per block. On this fast path we require
    // a physical wave size of 32, so the first wave exactly matches one block
    // and uses the same amax/sum definition as quantize_row_q8_1_cuda().
    if (warp == 0) {
        const float value = values[lane];
        float amax = warp_reduce_max<QK8_1>(fabsf(value));
        float sum  = warp_reduce_sum<QK8_1>(value);
        const float d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : roundf(value / d);

        const int64_t blocks_per_route = gridDim.x;
        block_q8_1 & out = dst[(int64_t) route * blocks_per_route + blockIdx.x];
        out.qs[lane] = q;
        if (lane == 0) {
            out.ds = make_half2(d, sum);
        }
    }
}

template <ggml_type type>
void mul_mat_vec_q_glu_q8_1_launch(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * src1, const ggml_tensor * ids,
        ggml_tensor * dst_q8, const ggml_glu_op glu_op, const float glu_limit) {
    constexpr int nwarps = 8;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    const int64_t blocks_per_route = dst_q8->ne[0] / QK8_1;
    const int64_t n_routes = ids->ne[0]*ids->ne[1];
    const dim3 block_nums(blocks_per_route, n_routes, 1);
    const dim3 block_dims(warp_size, nwarps, 1);
    const ggml_cuda_kernel_launch_params launch_params(block_nums, block_dims, 0, ctx.stream());

    const size_t ts = ggml_type_size(type);
    const uint32_t stride_row_x = up->nb[1] / ts;
    const uint32_t stride_channel_x = up->nb[2] / ts;
    const uint32_t stride_sample_y = src1->nb[2] / sizeof(block_q8_1);
    const uint32_t ids_stride = ids->nb[1] / sizeof(int32_t);

    ggml_cuda_kernel_launch(mul_mat_vec_q_glu_q8_1<type, nwarps>, launch_params,
        gate->data, up->data, (const block_q8_1 *) src1->data, (const int32_t *) ids->data,
        (block_q8_1 *) dst_q8->data,
        (uint32_t) up->ne[0], stride_row_x, stride_channel_x,
        stride_sample_y, ids_stride, (uint32_t) ids->ne[0], glu_op, glu_limit);
}

#define DECL_MMVQ_SWITCH_CASE(type) \
    template void mul_mat_vec_q_switch_ncols_dst<type>( \
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst, \
        const ggml_type type_dst, const int ncols_x, const int nrows_x, const int ncols_dst, const int nrows_dst, \
        const int stride_row_x, const int stride_col_y, const int stride_col_dst, \
        const int nchannels_x, const int nchannels_y, const int nchannels_dst, \
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst, \
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst, \
        const int ids_stride, cudaStream_t stream)

#define DECL_MMVQ_GLU_Q8_1_CASE(type) \
    template void mul_mat_vec_q_glu_q8_1_launch<type>( \
        ggml_backend_cuda_context & ctx, \
        const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * src1, const ggml_tensor * ids, \
        ggml_tensor * dst_q8, const ggml_glu_op glu_op, const float glu_limit)

#define DECL_MMVQ_CASE(type) \
    DECL_MMVQ_SWITCH_CASE(type); \
    DECL_MMVQ_GLU_Q8_1_CASE(type)
