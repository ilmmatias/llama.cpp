#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "fattn-common.cuh"
#include "znq.cuh"

// nbatch_fa == number of KQ rows to process per iteration
// nbatch_K == number of K columns to load in parallel for KQ calculation

// TODO optimize kernel parameters for FP16 NVIDIA (P100)
// TODO optimize kernel parameters for head sizes 40, 72, 80, 96, 112

// The ROCm compiler cannot handle templating in __launch_bounds__.
// As a workaround, define a macro to package the kernel parameters as uint32_t:
#define GGML_CUDA_FATTN_TILE_CONFIG_CASE(type_K_, type_V_, DKQ_, DV_, ncols_, nthreads, occupancy, nbatch_fa, nbatch_K) \
    if (type_K == GGML_TYPE_##type_K_ && type_V == GGML_TYPE_##type_V_ &&                                           \
            DKQ == (DKQ_) && DV == (DV_) && ncols == (ncols_)) {                                                    \
        static_assert((nthreads)          <= 512, "bad nthreads");                                                  \
        static_assert((occupancy)         <=   8, "bad occupancy");                                                 \
        static_assert((nbatch_fa)         <= 256, "bad nbatch_fa");                                                 \
        static_assert((nbatch_K)          <= 256, "bad nbatch_K");                                                  \
        return ((nthreads) << 0) | ((occupancy) << 10) | ((nbatch_fa) << 14) | ((nbatch_K) << 23);                  \
    }                                                                                                               \

static constexpr __host__ __device__ uint32_t ggml_cuda_fattn_tile_get_config_nvidia_fp16_impl(
        const ggml_type type_K, const ggml_type type_V, const int DKQ, const int DV, const int ncols) {
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  40,  40,  2, 128, 3, 128,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  40,  40,  4, 128, 2, 128,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  40,  40,  8, 128, 3, 128,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  40,  40, 16, 256, 2,  64,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  40,  40, 32, 256, 2,  64,  40)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  64,  64,  2,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  64,  64,  4, 128, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  64,  64,  8, 256, 3, 128,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  64,  64, 16, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  64,  64, 32, 256, 2,  64,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  72,  72,  2, 128, 2,  64,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  72,  72,  4, 128, 3, 128,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  72,  72,  8, 256, 2,  64,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  72,  72, 16, 256, 2,  64,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  72,  72, 32, 256, 2,  64,  72)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  80,  80,  2, 128, 2,  64,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  80,  80,  4, 128, 2,  64,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  80,  80,  8, 256, 2,  64,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  80,  80, 16, 256, 2,  64,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  80,  80, 32, 256, 2, 128,  40)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  96,  96,  2,  64, 2,  64,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  96,  96,  4, 128, 2,  64,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  96,  96,  8, 256, 2,  64,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  96,  96, 16, 256, 2,  64,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  96,  96, 32, 256, 2, 128,  24)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 112, 112,  2, 128, 3,  64,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 112, 112,  4, 128, 2,  64,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 112, 112,  8, 256, 3,  64, 112)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 112, 112, 16, 256, 2,  32, 112)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 112, 112, 32, 256, 2, 128,  56)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 128, 128,  2,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 128, 128,  4, 128, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 128, 128,  8, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 128, 128, 16, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 128, 128, 32, 256, 2,  64,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 192, 128,  2,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 192, 128,  4, 128, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 192, 128,  8, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 192, 128, 16, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 192, 128, 32, 256, 2,  64,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 256, 256,  2,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 256, 256,  4, 128, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 256, 256,  8, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 256, 256, 16, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 256, 256, 32, 256, 2,  64,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 320, 256, 16, 256, 2,  64,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 512, 512,  2,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 512, 512,  4, 128, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 512, 512,  8, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 512, 512, 16, 256, 2,  64,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 576, 512,  4, 128, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 576, 512,  8, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 576, 512, 16, 256, 2,  64,  64)

    // ncols == 1 (used by sparse attention)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  40,  40,  1,  64, 2,  64,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  64,  64,  1,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  72,  72,  1,  64, 2,  64,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  80,  80,  1,  64, 2,  64,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  96,  96,  1,  64, 2,  64,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 112, 112,  1,  64, 2,  64,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 128, 128,  1,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 192, 128,  1,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 256, 256,  1,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 320, 256,  1,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 512, 512,  1,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 576, 512,  1,  64, 2,  64,  64)

    return 0;
}

static constexpr __host__ __device__ uint32_t ggml_cuda_fattn_tile_get_config_nvidia_fp32_impl(
        const ggml_type type_K, const ggml_type type_V, const int DKQ, const int DV, const int ncols) {
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  40,  40,  2,  64, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  40,  40,  4, 128, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  40,  40,  8, 256, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  40,  40, 16, 256, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  40,  40, 32, 256, 2,  32,  40)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  64,  64,  2, 128, 3,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  64,  64,  4, 128, 3,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  64,  64,  8, 128, 3,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  64,  64, 16, 128, 3,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  64,  64, 32, 256, 2,  64,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  72,  72,  2,  64, 2,  32,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  72,  72,  4, 128, 2,  32,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  72,  72,  8, 256, 2,  32,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  72,  72, 16, 256, 2,  32,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  72,  72, 32, 256, 2,  32,  72)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  80,  80,  2,  64, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  80,  80,  4, 128, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  80,  80,  8, 256, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  80,  80, 16, 256, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  80,  80, 32, 256, 2,  32,  40)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  96,  96,  2,  64, 2,  32,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  96,  96,  4, 128, 2,  32,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  96,  96,  8, 256, 2,  32,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  96,  96, 16, 256, 2,  32,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  96,  96, 32, 256, 2,  32,  48)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 112, 112,  2,  64, 2,  32,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 112, 112,  4, 128, 2,  32,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 112, 112,  8, 256, 2,  32,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 112, 112, 16, 256, 2,  32,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 112, 112, 32, 256, 2,  32,  56)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 128, 128,  2, 128, 3,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 128, 128,  4, 128, 3,  32, 128)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 128, 128,  8, 128, 3,  64, 128)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 128, 128, 16, 128, 3,  32, 128)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 128, 128, 32, 256, 2,  64,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 192, 128,  2, 128, 3,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 192, 128,  4, 128, 3,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 192, 128,  8, 256, 2,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 192, 128, 16, 256, 2,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 192, 128, 32, 256, 2,  32,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 256, 256,  2, 128, 3,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 256, 256,  4, 128, 3,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 256, 256,  8, 256, 2,  32, 256)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 256, 256, 16, 256, 2,  32, 128)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 256, 256, 32, 256, 2,  32,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 320, 256, 16, 256, 2,  32,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 512, 512,  2,  64, 2,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 512, 512,  4, 128, 2,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 512, 512,  8, 256, 2,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 512, 512, 16, 256, 2,  32,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 576, 512,  4, 128, 2,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 576, 512,  8, 256, 2,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 576, 512, 16, 256, 2,  32,  64)

    // ncols == 1 (used by sparse attention)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  40,  40,  1,  64, 2,  64,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  64,  64,  1,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  72,  72,  1,  64, 2,  64,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  80,  80,  1,  64, 2,  64,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  96,  96,  1,  64, 2,  64,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 112, 112,  1,  64, 2,  64,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 128, 128,  1,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 192, 128,  1,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 256, 256,  1,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 320, 256,  1,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 512, 512,  1,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 576, 512,  1,  64, 2,  64,  64)

    return 0;
}

static constexpr __host__ __device__ uint32_t ggml_cuda_fattn_tile_get_config_amd_impl(
        const ggml_type type_K, const ggml_type type_V, const int DKQ, const int DV, const int ncols) {
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  40,  40,  2,  64, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  40,  40,  4, 128, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  40,  40,  8, 256, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  40,  40, 16, 256, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  40,  40, 32, 256, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  40,  40, 64, 256, 2,  32,  40)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  64,  64,  2,  64, 3,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  64,  64,  4, 128, 3,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  64,  64,  8, 128, 2,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  64,  64, 16, 256, 2, 128,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  64,  64, 32, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  64,  64, 64, 256, 2,  64,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  72,  72,  2,  64, 2,  32,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  72,  72,  4, 128, 2,  32,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  72,  72,  8, 256, 2,  32,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  72,  72, 16, 256, 2,  32,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  72,  72, 32, 256, 2,  32,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  72,  72, 64, 256, 2,  32,  72)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  80,  80,  2,  64, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  80,  80,  4, 128, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  80,  80,  8, 256, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  80,  80, 16, 256, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  80,  80, 32, 256, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  80,  80, 64, 256, 2,  32,  40)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  96,  96,  2,  64, 2,  32,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  96,  96,  4, 128, 2,  32,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  96,  96,  8, 256, 2,  32,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  96,  96, 16, 256, 2,  32,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  96,  96, 32, 256, 2,  32,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  96,  96, 64, 256, 2,  32,  48)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 112, 112,  2,  64, 2,  32,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 112, 112,  4, 128, 2,  32,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 112, 112,  8, 256, 2,  32,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 112, 112, 16, 256, 2,  32,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 112, 112, 32, 256, 2,  32,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 112, 112, 64, 256, 2,  32,  56)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 128, 128,  2, 256, 2, 128,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 128, 128,  4, 128, 2,  64, 128)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 128, 128,  8, 256, 2,  64, 128)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 128, 128, 16, 256, 2,  64, 128)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 128, 128, 32, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 128, 128, 64, 256, 2,  64,  32)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 192, 128,  2, 256, 2, 128,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 192, 128,  4, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 192, 128,  8, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 192, 128, 16, 256, 2,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 192, 128, 32, 256, 2,  32,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 256, 256,  2, 256, 2, 128,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 256, 256,  4, 256, 2,  64, 128)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 256, 256,  8, 256, 2,  64, 128)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 256, 256, 16, 256, 2,  32, 128)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 256, 256, 32, 256, 2,  32, 128)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 320, 256, 32, 512, 1, 128,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 512, 512,  2,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 512, 512,  4, 128, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 512, 512,  8, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 512, 512, 16, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 512, 512, 32, 512, 1, 128,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 576, 512,  4, 128, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 576, 512,  8, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 576, 512, 16, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 576, 512, 32, 512, 1, 128,  64)

    // ncols == 1 (used by sparse attention)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  40,  40,  1,  64, 2,  64,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  64,  64,  1,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  72,  72,  1,  64, 2,  64,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  80,  80,  1,  64, 2,  64,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  96,  96,  1,  64, 2,  64,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 112, 112,  1,  64, 2,  64,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 128, 128,  1,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 192, 128,  1,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 256, 256,  1,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 320, 256,  1,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 512, 512,  1,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 576, 512,  1,  64, 2,  64,  64)

    return 0;
}

static constexpr __host__ __device__ uint32_t ggml_cuda_fattn_tile_get_config_amd_rdna_impl(
        const ggml_type type_K, const ggml_type type_V, const int DKQ, const int DV, const int ncols) {
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  40,  40,  2,  64, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  40,  40,  4, 128, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  40,  40,  8, 256, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  40,  40, 16, 256, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  40,  40, 32, 256, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  40,  40, 64, 256, 2,  32,  40)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  64,  64,  2,  64, 8,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  64,  64,  4,  64, 8,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  64,  64,  8, 128, 5, 128,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  64,  64, 16, 128, 5, 128,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  64,  64, 32, 128, 4,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  64,  64, 64, 128, 5,  64,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  72,  72,  2,  64, 2,  32,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  72,  72,  4, 128, 2,  32,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  72,  72,  8, 256, 2,  32,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  72,  72, 16, 256, 2,  32,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  72,  72, 32, 256, 2,  32,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  72,  72, 64, 256, 2,  32,  72)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  80,  80,  2,  64, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  80,  80,  4, 128, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  80,  80,  8, 256, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  80,  80, 16, 256, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  80,  80, 32, 256, 2,  32,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  80,  80, 64, 256, 2,  32,  40)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  96,  96,  2,  64, 2,  32,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  96,  96,  4, 128, 2,  32,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  96,  96,  8, 256, 2,  32,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  96,  96, 16, 256, 2,  32,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  96,  96, 32, 256, 2,  32,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  96,  96, 64, 256, 2,  32,  48)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 112, 112,  2,  64, 2,  32,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 112, 112,  4, 128, 2,  32,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 112, 112,  8, 256, 2,  32,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 112, 112, 16, 256, 2,  32,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 112, 112, 32, 256, 2,  32,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 112, 112, 64, 256, 2,  32,  56)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 128, 128,  2,  64, 8,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 128, 128,  4, 128, 8,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 128, 128,  8, 128, 8,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 128, 128, 16, 256, 3, 128, 128)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 128, 128, 32, 256, 3, 128,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 128, 128, 64, 256, 3,  64,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 192, 128,  2,  64, 8,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 192, 128,  4, 128, 6,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 192, 128,  8, 128, 6,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 192, 128, 16, 256, 5,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 192, 128, 32, 256, 3,  64,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 256, 256,  2,  64, 8,  32,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 256, 256,  4, 128, 6,  32, 256)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 256, 256,  8, 128, 6,  32, 256)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 256, 256, 16, 256, 5,  32, 256)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 256, 256, 32, 256, 3,  64, 128)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 320, 256, 32, 256, 2, 128,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 512, 512,  2,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 512, 512,  4, 128, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 512, 512,  8, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 512, 512, 16, 256, 4,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 512, 512, 32, 256, 2, 128,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 576, 512,  4, 128, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 576, 512,  8, 256, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 576, 512, 16, 256, 4,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 576, 512, 32, 256, 2, 128,  64)

    // Tuned on gfx1201.
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(Q4_0, Q4_0,  64,  64,  4, 128, 6, 128,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(Q4_0, Q4_0, 128, 128,  4, 128, 6,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(Q4_0, Q4_0, 128, 128,  8, 128, 6,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(Q4_0, Q4_0, 128, 128, 16, 256, 3,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(Q4_0, Q4_0, 128, 128, 32, 256, 3,  64,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(Q4_0, Q4_0, 256, 256,  4, 128, 6,  32, 128)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(Q4_0, Q4_0, 256, 256,  8, 128, 6,  32, 128)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(Q4_0, Q4_0, 256, 256, 16, 256, 5,  32, 128)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(Q4_0, Q4_0, 256, 256, 32, 256, 2,  64,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(Q8_0, Q8_0,  64,  64,  4, 128, 6, 128,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(Q8_0, Q8_0, 128, 128,  4, 128, 6,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(Q8_0, Q8_0, 128, 128,  8, 128, 6,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(Q8_0, Q8_0, 128, 128, 16, 256, 3,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(Q8_0, Q8_0, 128, 128, 32, 256, 3,  64,  64)

    GGML_CUDA_FATTN_TILE_CONFIG_CASE(Q8_0, Q8_0, 256, 256,  4, 128, 6,  32, 128)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(Q8_0, Q8_0, 256, 256,  8, 128, 6,  32, 128)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(Q8_0, Q8_0, 256, 256, 16, 256, 5,  32, 128)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(Q8_0, Q8_0, 256, 256, 32, 256, 2,  64,  64)

    // ncols == 1 (used by sparse attention)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  40,  40,  1,  64, 2,  64,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  64,  64,  1,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  72,  72,  1,  64, 2,  64,  72)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  80,  80,  1,  64, 2,  64,  40)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  96,  96,  1,  64, 2,  64,  48)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 112, 112,  1,  64, 2,  64,  56)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 128, 128,  1,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 192, 128,  1,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 256, 256,  1,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 320, 256,  1,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 512, 512,  1,  64, 2,  64,  64)
    GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16, 576, 512,  1,  64, 2,  64,  64)

    return 0;
}

static __host__ uint32_t ggml_cuda_fattn_tile_get_config_impl(
        const ggml_type type_K, const ggml_type type_V, const int DKQ, const int DV, const int ncols, const int cc) {
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA(cc)) {
            return ggml_cuda_fattn_tile_get_config_amd_rdna_impl(type_K, type_V, DKQ, DV, ncols);
        }
        return ggml_cuda_fattn_tile_get_config_amd_impl(type_K, type_V, DKQ, DV, ncols);
    }
    if (fast_fp16_available(cc)) {
        return ggml_cuda_fattn_tile_get_config_nvidia_fp16_impl(type_K, type_V, DKQ, DV, ncols);
    }
    return ggml_cuda_fattn_tile_get_config_nvidia_fp32_impl(type_K, type_V, DKQ, DV, ncols);
}

static constexpr __device__ uint32_t ggml_cuda_fattn_tile_get_config_impl(
        const ggml_type type_K, const ggml_type type_V, const int DKQ, const int DV, const int ncols) {
#ifdef GGML_USE_HIP
#ifdef RDNA
    return ggml_cuda_fattn_tile_get_config_amd_rdna_impl(type_K, type_V, DKQ, DV, ncols);
#else
    return ggml_cuda_fattn_tile_get_config_amd_impl(type_K, type_V, DKQ, DV, ncols);
#endif // RDNA
#else
#ifdef FAST_FP16_AVAILABLE
    return ggml_cuda_fattn_tile_get_config_nvidia_fp16_impl(type_K, type_V, DKQ, DV, ncols);
#else
    return ggml_cuda_fattn_tile_get_config_nvidia_fp32_impl(type_K, type_V, DKQ, DV, ncols);
#endif // FAST_FP16_AVAILABLE
#endif // GGML_USE_HIP
}

// K/V types without a config of their own use the config for FP16.
static __host__ uint32_t ggml_cuda_fattn_tile_get_config(
        const ggml_type type_K, const ggml_type type_V, const int DKQ, const int DV, const int ncols, const int cc) {
    const uint32_t config = ggml_cuda_fattn_tile_get_config_impl(type_K, type_V, DKQ, DV, ncols, cc);
    return config != 0 ? config : ggml_cuda_fattn_tile_get_config_impl(GGML_TYPE_F16, GGML_TYPE_F16, DKQ, DV, ncols, cc);
}

static constexpr __device__ uint32_t ggml_cuda_fattn_tile_get_config(
        const ggml_type type_K, const ggml_type type_V, const int DKQ, const int DV, const int ncols) {
    const uint32_t config = ggml_cuda_fattn_tile_get_config_impl(type_K, type_V, DKQ, DV, ncols);
    return config != 0 ? config : ggml_cuda_fattn_tile_get_config_impl(GGML_TYPE_F16, GGML_TYPE_F16, DKQ, DV, ncols);
}

static __host__ int ggml_cuda_fattn_tile_get_nthreads(
        const ggml_type type_K, const ggml_type type_V, const int DKQ, const int DV, const int ncols, const int cc) {
    return (ggml_cuda_fattn_tile_get_config(type_K, type_V, DKQ, DV, ncols, cc) >> 0) & ((1 << 10) - 1);
}

static constexpr __device__ int ggml_cuda_fattn_tile_get_nthreads(
        const ggml_type type_K, const ggml_type type_V, const int DKQ, const int DV, const int ncols) {
    return (ggml_cuda_fattn_tile_get_config(type_K, type_V, DKQ, DV, ncols) >> 0) & ((1 << 10) - 1);
}

static __host__ int ggml_cuda_fattn_tile_get_occupancy(
        const ggml_type type_K, const ggml_type type_V, const int DKQ, const int DV, const int ncols, const int cc) {
    return (ggml_cuda_fattn_tile_get_config(type_K, type_V, DKQ, DV, ncols, cc) >> 10) & ((1 << 4) - 1);
}

static constexpr __device__ int ggml_cuda_fattn_tile_get_occupancy(
        const ggml_type type_K, const ggml_type type_V, const int DKQ, const int DV, const int ncols) {
    return (ggml_cuda_fattn_tile_get_config(type_K, type_V, DKQ, DV, ncols) >> 10) & ((1 << 4) - 1);
}

static __host__ int ggml_cuda_fattn_tile_get_nbatch_fa(
        const ggml_type type_K, const ggml_type type_V, const int DKQ, const int DV, const int ncols, const int cc) {
    return (ggml_cuda_fattn_tile_get_config(type_K, type_V, DKQ, DV, ncols, cc) >> 14) & ((1 << 9) - 1);
}

static constexpr __device__ int ggml_cuda_fattn_tile_get_nbatch_fa(
        const ggml_type type_K, const ggml_type type_V, const int DKQ, const int DV, const int ncols) {
    return (ggml_cuda_fattn_tile_get_config(type_K, type_V, DKQ, DV, ncols) >> 14) & ((1 << 9) - 1);
}

static __host__ int ggml_cuda_fattn_tile_get_nbatch_K(
        const ggml_type type_K, const ggml_type type_V, const int DKQ, const int DV, const int ncols, const int cc) {
    return (ggml_cuda_fattn_tile_get_config(type_K, type_V, DKQ, DV, ncols, cc) >> 23) & ((1 << 9) - 1);
}

static constexpr __device__ int ggml_cuda_fattn_tile_get_nbatch_K(
        const ggml_type type_K, const ggml_type type_V, const int DKQ, const int DV, const int ncols) {
    return (ggml_cuda_fattn_tile_get_config(type_K, type_V, DKQ, DV, ncols) >> 23) & ((1 << 9) - 1);
}

// TODO: deduplicate with mma-f16
template<int warp_size, int nwarps, int I, int J, int J_padding, bool oob_check, bool use_sparse>
static __device__ __forceinline__ void flash_attn_tile_load_tile(
        const half2 * const __restrict__ KV, half2 * const __restrict__ tile_KV, const int stride_KV, const int i_sup,
        const int32_t * const __restrict__ indices, const ggml_cuda_sparse_kv_view & cache) {
    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    auto load = [&] __device__ (const int n) {
        const int stride_j = warp_size >> n;

        if (stride_j == 0) {
            return;
        }

        const int j0_start = stride_j == warp_size ? 0 : ((J/2)/cpy_ne) - ((J/2)/cpy_ne) % (2*stride_j);
        const int j0_stop  =                             ((J/2)/cpy_ne) - ((J/2)/cpy_ne) % (1*stride_j);
        const int stride_i = warp_size / stride_j;

        if (j0_start == j0_stop) {
            return;
        }

#pragma unroll
        for (int i0 = 0; i0 < I; i0 += nwarps*stride_i) {
            const int i = i0 + threadIdx.y*stride_i + (stride_j == warp_size ? 0 : threadIdx.x / stride_j);

            if (i0 + nwarps*stride_i <= I || i < I) {
                const int row = oob_check && i >= i_sup ? -1 : (use_sparse ? indices[i] : i);
                const char * row_ptr = row >= 0 ? ggml_cuda_sparse_kv_address(
                    reinterpret_cast<const char *>(KV + int64_t(row)*stride_KV), cache) : nullptr;
#pragma unroll
                for (int j0 = j0_start; j0 < j0_stop; j0 += stride_j) {
                    const int j = j0*cpy_ne + (stride_j == warp_size ? threadIdx.x : threadIdx.x % stride_j)*cpy_ne;

                    const __align__(16) half2 zero[cpy_ne] = {{0.0f, 0.0f}};
                    ggml_cuda_memcpy_1<cpy_nb>(
                        tile_KV + i*(J/2 + J_padding) + j,
                        row_ptr ? reinterpret_cast<const half2 *>(row_ptr) + j : zero);
                }
            }
        }
    };
    // 1: max 64*16=512 bytes, 512 half
    // 2: max 32*16=512 bytes, 256 half
    // 3: max 16*16=256 bytes, 128 half
    // 4: max  8*16=128 bytes,  64 half
    // 5: max  4*16= 64 bytes,  32 half
    // 6: max  2*16= 32 bytes,  16 half
    // 7: max  1*16= 16 bytes,   8 half
    static_assert(J % 8 == 0, "bad J");
    static_assert((J/2) % cpy_ne == 0, "bad J");
    ggml_cuda_unroll<7>{}(load);
}

template<int warp_size, int nwarps, int I, int J, int J_padding, bool oob_check, bool use_sparse>
static __device__ __forceinline__ void flash_attn_tile_load_tile(
        const half2 * const __restrict__ KV, float * const __restrict__ tile_KV, const int stride_KV, const int i_sup,
        const int32_t * const __restrict__ indices, const ggml_cuda_sparse_kv_view & cache) {
    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    auto load = [&] __device__ (const int n) {
        const int stride_j = warp_size >> n;

        if (stride_j == 0) {
            return;
        }

        const int j0_start = stride_j == warp_size ? 0 : (J/cpy_ne) - (J/cpy_ne) % (2*stride_j);
        const int j0_stop  =                             (J/cpy_ne) - (J/cpy_ne) % (1*stride_j);
        const int stride_i = warp_size / stride_j;

        if (j0_start == j0_stop) {
            return;
        }

#pragma unroll
        for (int i0 = 0; i0 < I; i0 += nwarps*stride_i) {
            const int i = i0 + threadIdx.y*stride_i + (stride_j == warp_size ? 0 : threadIdx.x / stride_j);

            if (i0 + nwarps*stride_i <= I || i < I) {
                const int row = oob_check && i >= i_sup ? -1 : (use_sparse ? indices[i] : i);
                const char * row_ptr = row >= 0 ? ggml_cuda_sparse_kv_address(
                    reinterpret_cast<const char *>(KV + int64_t(row)*stride_KV), cache) : nullptr;
#pragma unroll
                for (int j0 = j0_start; j0 < j0_stop; j0 += stride_j) {
                    const int j = j0*(cpy_ne/2) + (stride_j == warp_size ? threadIdx.x : threadIdx.x % stride_j)*(cpy_ne/2);

                    const half2 zero[cpy_ne/2] = {{0.0f, 0.0f}};
                    __align__(16) half2 tmp_h2[cpy_ne/2];
                    ggml_cuda_memcpy_1<sizeof(tmp_h2)>(
                        tmp_h2, row_ptr ? reinterpret_cast<const half2 *>(row_ptr) + j : zero);

                    __align__(16) float2 tmp_f2[cpy_ne/2];
#pragma unroll
                    for (int l = 0; l < cpy_ne/2; ++l) {
                        tmp_f2[l] = __half22float2(tmp_h2[l]);
                    }
                    ggml_cuda_memcpy_1<sizeof(tmp_f2)>(tile_KV + i*(J + J_padding) + 2*j, tmp_f2);
                }
            }
        }
    };
    // 1: max 32*16=512 bytes, 128 float
    // 2: max 16*16=256 bytes,  64 float
    // 3: max  8*16=128 bytes,  32 float
    // 4: max  4*16= 64 bytes,  16 float
    // 5: max  2*16= 32 bytes,   8 float
    static_assert(J % 8 == 0, "bad J");
    static_assert(J % cpy_ne == 0, "bad J");
    ggml_cuda_unroll<5>{}(load);
}

#ifdef GGML_USE_HIP
// The sparse launch pins ncols1 == 1, so the ncols2 parameter is the total number of Q columns per block.
// Sparse attention is only implemented for FP16 data.
static constexpr bool ggml_cuda_flash_attn_ext_tile_may_use_sparse(
        const ggml_type type_K, const ggml_type type_V, const int DKQ, const int DV, const int ncols2, const bool use_logit_softcap) {
    return type_K == GGML_TYPE_F16 && type_V == GGML_TYPE_F16 && DKQ > 64 && ncols2 > 1 && !use_logit_softcap &&
           ggml_cuda_fattn_tile_get_config_amd_impl(type_K, type_V, DKQ, DV, ncols2) != 0 &&
           ggml_cuda_fattn_tile_get_config_amd_rdna_impl(type_K, type_V, DKQ, DV, ncols2) != 0;
}

bool ggml_cuda_flash_attn_ext_tile_shall_use_sparse(const int cc, const ggml_tensor * dst, const int DKQ, const int DV);
#endif // GGML_USE_HIP

// Decode only the gathered tile; cache strides remain in their native storage type.
template<ggml_type type, int warp_size, int nwarps, int I, int J, int J_padding,
         bool oob_check, bool use_sparse, typename T>
static __device__ __forceinline__ void flash_attn_tile_load_native(
        const char * const __restrict__ KV, T * const __restrict__ tile_KV,
        const int stride_KV, const int i_sup, const int column,
        const int32_t * const __restrict__ indices, const ggml_cuda_sparse_kv_view & cache) {
    if constexpr (type == GGML_TYPE_F16) {
        flash_attn_tile_load_tile<warp_size, nwarps, I, J, J_padding, oob_check, use_sparse>(
            (const half2 *) (KV + column*sizeof(half)), tile_KV, stride_KV/sizeof(half2), i_sup, indices, cache);
    } else {
        static_assert(type == GGML_TYPE_BF16 || type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_ZNQ7_S, "unsupported cache type");
        static_assert(J % 4 == 0, "bad J");
        constexpr int groups_per_row = J/4;
        const int tid = threadIdx.y*warp_size + threadIdx.x;
#pragma unroll
        for (int ig0 = 0; ig0 < I*groups_per_row; ig0 += warp_size*nwarps) {
            const int ig = ig0 + tid;
            if (ig0 + warp_size*nwarps <= I*groups_per_row || ig < I*groups_per_row) {
            const int i = ig/groups_per_row;
            const int j = (ig % groups_per_row)*4;
            const int row = oob_check && i >= i_sup ? -1 : (use_sparse ? indices[i] : i);
            __align__(16) float v[4] = {};
            half2 h[2] = {};
            if (row >= 0) {
                const char * data = ggml_cuda_sparse_kv_address(KV + int64_t(row)*stride_KV, cache);
                if constexpr (type == GGML_TYPE_Q4_0) {
                    const int col = column + j;
                    const block_q4_0 & block = ((const block_q4_0 *) data)[col/QK4_0];
                    const int k0 = col % QK4_0;
                    int q4[4];
                    if (k0 < QK4_0/2) {
                        q4[0] = (block.qs[k0 + 0] & 0x0F) - 8;
                        q4[1] = (block.qs[k0 + 1] & 0x0F) - 8;
                        q4[2] = (block.qs[k0 + 2] & 0x0F) - 8;
                        q4[3] = (block.qs[k0 + 3] & 0x0F) - 8;
                    } else {
                        const int k1 = k0 - QK4_0/2;
                        q4[0] = (block.qs[k1 + 0] >> 4) - 8;
                        q4[1] = (block.qs[k1 + 1] >> 4) - 8;
                        q4[2] = (block.qs[k1 + 2] >> 4) - 8;
                        q4[3] = (block.qs[k1 + 3] >> 4) - 8;
                    }
                    if constexpr (std::is_same_v<T, half2>) {
                        const half2 d = __half2half2(block.d);
                        h[0] = d*make_half2(q4[0], q4[1]);
                        h[1] = d*make_half2(q4[2], q4[3]);
                    } else {
                        const float d = __half2float(block.d);
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            v[k] = d*q4[k];
                        }
                    }
                } else if constexpr (type == GGML_TYPE_Q8_0) {
                    const int col = column + j;
                    const block_q8_0 & block = ((const block_q8_0 *) data)[col/QK8_0];
                    int q;
                    ggml_cuda_memcpy_1<sizeof(q), 2>(&q, block.qs + col % QK8_0);
                    const int8_t * q8 = (const int8_t *) &q;
                    if constexpr (std::is_same_v<T, half2>) {
                        const half2 d = __half2half2(block.d);
                        h[0] = d*make_half2(q8[0], q8[1]);
                        h[1] = d*make_half2(q8[2], q8[3]);
                    } else {
                        const float d = __half2float(block.d);
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            v[k] = d*q8[k];
                        }
                    }
                } else if constexpr (type == GGML_TYPE_ZNQ7_S) {
                    const int col = column + j;
                    const int blk = col / QK_ZNQ;
                    const int sub = (col % QK_ZNQ) >> 2;
                    const uint8_t * bp = reinterpret_cast<const uint8_t *>(data) + size_t(blk) * sizeof(block_znq7_s);
                    uint32_t hdr;
                    ggml_cuda_memcpy_1<4, 4>(&hdr, bp);
                    const float d = znq_scale_cuda(hdr & 0xffu);
                    const int book = (hdr >> (8 + 3 * sub)) & 7;
                    const uint32_t * qs_u32 = reinterpret_cast<const uint32_t *>(bp + 4);
                    const int word_idx = (3 * sub) >> 2;
                    const int shift    = ((3 * sub) & 3) * 8;
                    uint32_t codes = qs_u32[word_idx] >> shift;
                    if (shift > 8) {
                        codes |= qs_u32[word_idx + 1] << (32 - shift);
                    }
                    const int q = znq6_pack4_codes_cuda<4, 3>(codes, book, nullptr);
                    const int8_t * q8 = (const int8_t *) &q;
                    if constexpr (std::is_same_v<T, half2>) {
                        const half2 dh2 = __half2half2(__float2half_rn(d));
                        h[0] = dh2 * make_half2(q8[0], q8[1]);
                        h[1] = dh2 * make_half2(q8[2], q8[3]);
                    } else {
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            v[k] = d * q8[k];
                        }
                    }
                } else {
                    static_assert(std::is_same_v<T, float>, "BF16 must retain its exponent range");
                    uint16_t bits[4];
                    ggml_cuda_memcpy_1<sizeof(bits), 2>(bits, data + (column + j)*sizeof(uint16_t));
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        v[k] = __uint_as_float(uint32_t(bits[k]) << 16);
                    }
                }
            }
            if constexpr (std::is_same_v<T, half2>) {
                tile_KV[i*(J/2 + J_padding) + j/2 + 0] = h[0];
                tile_KV[i*(J/2 + J_padding) + j/2 + 1] = h[1];
            } else {
                ggml_cuda_memcpy_1<sizeof(v)>(tile_KV + i*(J + J_padding) + j, v);
            }
            }
        }
    }
}

// Function that performs a single iteration in for the KQ matrix multiplication:
template <int warp_size, int nwarps, int ncols1, int ncols2, int DKQ, int nbatch_fa, int nbatch_K,
    bool use_logit_softcap, bool oob_check, ggml_type type_K, bool use_sparse, bool use_kv_rows, typename T_vec_dot>
static __device__ __forceinline__ void flash_attn_tile_iter_KQ(
        T_vec_dot   * const Q_tmp,
        const char  * const __restrict__ K_data,
        T_vec_dot   * const KV_tmp,
        const int stride_K,
        const int k_VKQ_0,
        const int k_VKQ_sup,
        const int k_KQ_0,
        float * KQ_acc,
        const int32_t * const __restrict__ indices, const ggml_cuda_sparse_kv_view & cache) {
    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    constexpr int ncols = ncols1*ncols2;
    constexpr int cpw   = ncols > nwarps ? ncols/nwarps : 1; // Q columns per warp
    constexpr int np    = nwarps > ncols ? nwarps/ncols : 1; // number of parallel warps per Q column

    constexpr bool use_indices = use_sparse || use_kv_rows;
    flash_attn_tile_load_native<type_K, warp_size, nwarps, nbatch_fa, nbatch_K, cpy_ne, oob_check, use_indices>(
        K_data + (use_indices ? 0 : int64_t(k_VKQ_0)*stride_K),
        KV_tmp, stride_K, k_VKQ_sup, k_KQ_0, use_indices ? indices + k_VKQ_0 : nullptr, cache);
    __syncthreads();

    constexpr int vec_ne = std::is_same_v<T_vec_dot, half2> ? 2 : 1;
    static_assert((nbatch_K/vec_ne) % cpy_ne == 0, "bad nbatch_K");
#pragma unroll
    for (int k_KQ_1 = 0; k_KQ_1 < nbatch_K/vec_ne; k_KQ_1 += cpy_ne) {
        __align__(16) T_vec_dot K_k[nbatch_fa/(np*warp_size)][cpy_ne];
        __align__(16) T_vec_dot Q_k[cpw][cpy_ne];

#pragma unroll
        for (int i_KQ_0 = 0; i_KQ_0 < nbatch_fa; i_KQ_0 += np*warp_size) {
            const int i_KQ = i_KQ_0 + (threadIdx.y % np)*warp_size + threadIdx.x;

            ggml_cuda_memcpy_1<cpy_nb>(&K_k[i_KQ_0/(np*warp_size)], &KV_tmp[i_KQ*(nbatch_K/vec_ne + cpy_ne) + k_KQ_1]);
        }
#pragma unroll
        for (int jc0 = 0; jc0 < cpw; ++jc0) {
            const int jc = jc0 + (threadIdx.y / np)*cpw;

            ggml_cuda_memcpy_1<cpy_nb>(&Q_k[jc0], &Q_tmp[jc*(DKQ/vec_ne) + k_KQ_0/vec_ne + k_KQ_1]);
        }

#pragma unroll
        for (int i_KQ_0 = 0; i_KQ_0 < nbatch_fa; i_KQ_0 += np*warp_size) {
#pragma unroll
            for (int jc0 = 0; jc0 < cpw; ++jc0) {
#pragma unroll
                for (int k = 0; k < cpy_ne; ++k) {
                    ggml_cuda_mad(KQ_acc[i_KQ_0/(np*warp_size)*cpw + jc0], K_k[i_KQ_0/(np*warp_size)][k], Q_k[jc0][k]);
                }
            }
        }
    }

    if (k_KQ_0 + nbatch_K < DKQ) {
        __syncthreads(); // Sync not needed on last iteration.
    }
}

template<typename T_acc>
static __device__ __forceinline__ void flash_attn_tile_scale(T_acc & acc, const float scale) {
    if constexpr (std::is_same_v<T_acc, half2>) {
        acc *= make_half2(scale, scale);
    } else {
        acc.x *= scale;
        acc.y *= scale;
    }
}

// Function that performs a single iteration of the main loop over up to nbatch_fa tokens.
template <int warp_size, int nwarps, int ncols1, int ncols2, int DKQ, int DV, int nbatch_fa, int nbatch_K,
    bool use_logit_softcap, bool oob_check, bool bias_indexed, ggml_type type_K, ggml_type type_V, bool use_sparse, bool use_kv_rows,
    typename T_vec_dot, typename T_KQ, typename T_acc>
static __device__ __forceinline__ void flash_attn_tile_iter(
        T_vec_dot * const Q_tmp,
        const char  * const __restrict__ K_data,
        const char  * const __restrict__ V_data,
        const half  * const __restrict__ mask,
        const uint3 ne01,
        const float logit_softcap,
        const float slope,
        T_KQ      * const KQ,
        T_vec_dot * const KV_tmp,
        const int stride_K,
        const int stride_V,
        const int stride_mask,
        float * const KQ_max,
        float * const KQ_sum,
        T_acc * const VKQ,
        const int k_VKQ_0,
        const int k_VKQ_max,
        const int col_Q_0,
        const int32_t * const __restrict__ indices,
        const ggml_cuda_sparse_kv_view & K_cache, const ggml_cuda_sparse_kv_view & V_cache,
        const fattn_bias_indexed bias,
        const ggml_cuda_fattn_visibility & visibility) {
    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    constexpr int ncols = ncols1*ncols2;
    constexpr int cpw   = ncols > nwarps ? ncols/nwarps : 1; // Q columns per warp
    constexpr int np    = nwarps > ncols ? nwarps/ncols : 1; // number of parallel warps per Q column

    constexpr int DVp = (DV + 2*warp_size - 1) & ~(2*warp_size - 1); // DV padded to multiple of 2*warp_size.

    // KQ_cs == KQ chunk size, number of KQ values in j direction to store as one contiguous chunk in memory.
    // KQ is originally 2D but uses a Z-shaped 3D memory pattern like KQ[ncols/KQ_cs][DVp][KQ_cs].
    constexpr int KQ_cpy_ne = cpy_nb / sizeof(T_KQ);
    constexpr int KQ_cs = cpw < KQ_cpy_ne ? cpw : KQ_cpy_ne;
    static_assert(cpw % KQ_cs == 0, "bad KQ_cs");
    const int k_VKQ_sup = k_VKQ_max - k_VKQ_0; // k supremum, only smaller k values have valid KV data

    float KQ_max_new[cpw];
#pragma unroll
    for (int jc0 = 0; jc0 < cpw; ++jc0) {
        KQ_max_new[jc0] = KQ_max[jc0];
    }

    float KQ_acc[nbatch_fa/(np*warp_size) * cpw] = {0.0f}; // Accumulators for KQ matrix multiplication.

    // KQ = K @ Q matrix multiplication:
    constexpr int nbatch_K_last = DKQ % nbatch_K;
#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < DKQ - nbatch_K_last; k_KQ_0 += nbatch_K) {
        flash_attn_tile_iter_KQ<warp_size, nwarps, ncols1, ncols2, DKQ, nbatch_fa, nbatch_K, use_logit_softcap, oob_check, type_K, use_sparse, use_kv_rows>(
            Q_tmp, K_data, KV_tmp, stride_K, k_VKQ_0, k_VKQ_sup, k_KQ_0, KQ_acc, indices, K_cache);
    }
    if constexpr (nbatch_K_last > 0) {
        constexpr int k_KQ_0 = DKQ - nbatch_K_last;
        flash_attn_tile_iter_KQ<warp_size, nwarps, ncols1, ncols2, DKQ, nbatch_fa, nbatch_K_last, use_logit_softcap, oob_check, type_K, use_sparse, use_kv_rows>(
            Q_tmp, K_data, KV_tmp, stride_K, k_VKQ_0, k_VKQ_sup, k_KQ_0, KQ_acc, indices, K_cache);
    }

    // Apply logit softcap + mask, update KQ_max:
#pragma unroll
    for (int jc0 = 0; jc0 < cpw; ++jc0) {
        const int j_local = (jc0 + (threadIdx.y / np)*cpw)/ncols2;
        const int j = fastmodulo(col_Q_0 + j_local, ne01);

#pragma unroll
        for (int i_KQ_0 = 0; i_KQ_0 < nbatch_fa; i_KQ_0 += np*warp_size) {
            const int i_KQ = i_KQ_0 + (threadIdx.y % np)*warp_size + threadIdx.x;

#if defined(FAST_FP16_AVAILABLE) && !defined(V_DOT2_F32_F16_AVAILABLE)
            // Without the v_dot2_f32_f16 instruction there is a higher risk of numerical overflow in the KQ calculation.
            // Therefore, scale down Q values and apply the inverse scale the FP32 KQ values afterwards again.
            if constexpr (std::is_same_v<T_vec_dot, half2>) {
                KQ_acc[i_KQ_0/(np*warp_size)*cpw + jc0] *= 4.0f;
            }
#endif // defined(FAST_FP16_AVAILABLE) && !defined(V_DOT2_F32_F16_AVAILABLE)

            if (use_logit_softcap) {
                KQ_acc[(i_KQ_0/(np*warp_size))*cpw + jc0] = logit_softcap * tanhf(KQ_acc[(i_KQ_0/(np*warp_size))*cpw + jc0]);
            }

            if (!oob_check || i_KQ < k_VKQ_sup) {
                const int row = use_sparse ? indices[k_VKQ_0 + i_KQ] : k_VKQ_0 + i_KQ;
                if constexpr (use_sparse) {
                    if (visibility.sparse_qmask) {
                        if (!((visibility.sparse_qmask[k_VKQ_0 + i_KQ] >> j_local) & 1u)) {
                            KQ_acc[(i_KQ_0/(np*warp_size))*cpw + jc0] = -INFINITY;
                        } else if (!visibility.positions && mask) {
                            const int source_row = visibility.row_map ? visibility.row_map[row] : row;
                            KQ_acc[(i_KQ_0/(np*warp_size))*cpw + jc0] += slope * __half2float(mask[int64_t(j)*stride_mask + source_row]);
                        }
                    } else {
                        const int source_row = visibility.row_map ? visibility.row_map[row] : row;
                        const float mask_val = visibility.positions ?
                            (ggml_qsa_is_visible(visibility.positions, visibility.n_kv, source_row + visibility.row_offset, j) ? 0.0f : -INFINITY) :
                            (mask ? __half2float(mask[int64_t(j)*stride_mask + source_row]) : 0.0f);
                        if (!isfinite(mask_val)) {
                            KQ_acc[(i_KQ_0/(np*warp_size))*cpw + jc0] = -INFINITY;
                        } else {
                            KQ_acc[(i_KQ_0/(np*warp_size))*cpw + jc0] += slope*mask_val;
                        }
                    }
                } else {
                    const int source_row = visibility.row_map ? visibility.row_map[row] : row;
                    const float mask_val = visibility.positions ?
                        (ggml_qsa_is_visible(visibility.positions, visibility.n_kv, source_row + visibility.row_offset, j) ? 0.0f : -INFINITY) :
                        (mask ? __half2float(mask[int64_t(j)*stride_mask + source_row]) : 0.0f);
                    KQ_acc[(i_KQ_0/(np*warp_size))*cpw + jc0] += slope*(bias_indexed ? bias.add(mask_val, j, source_row) : mask_val);
                }

                KQ_max_new[jc0] = fmaxf(KQ_max_new[jc0], KQ_acc[(i_KQ_0/(np*warp_size))*cpw + jc0] + FATTN_KQ_MAX_OFFSET);
            }
        }

        KQ_max_new[jc0] = warp_reduce_max<warp_size>(KQ_max_new[jc0]);
    }

    if constexpr (np == 1) {
        __syncthreads();
    } else {
        static_assert(cpw == 1, "bad cpw");
        __shared__ float KQ_max_new_shared[nwarps];
        if (threadIdx.x == 0) {
            KQ_max_new_shared[threadIdx.y] = KQ_max_new[0];
        }
        __syncthreads();
        KQ_max_new[0] = KQ_max_new_shared[(threadIdx.y & ~(np-1)) + threadIdx.x % np];
        KQ_max_new[0] = warp_reduce_max<np>(KQ_max_new[0]);
    }

    // Calculate KQ softmax, write to shared KQ buffer, re-scale VKQ accumulators:
#pragma unroll
    for (int jc0 = 0; jc0 < cpw; jc0 += KQ_cs) {
        __align__(16) T_KQ tmp[nbatch_fa/(np*warp_size)][KQ_cs];

#pragma unroll
        for (int jc1 = 0; jc1 < KQ_cs; ++jc1) {
            const int jc = jc0 + jc1;

            const float KQ_max_scale = expf(KQ_max[jc] - KQ_max_new[jc]);
            KQ_max[jc] = KQ_max_new[jc];

            float KQ_sum_add = 0.0f;
#pragma unroll
            for (int i0 = 0; i0 < nbatch_fa; i0 += np*warp_size) {
                const float val = !oob_check || i0 + (threadIdx.y % np)*warp_size + threadIdx.x < static_cast<uint32_t>(k_VKQ_sup) ?
                    expf(KQ_acc[(i0/(np*warp_size))*cpw + jc] - KQ_max[jc]) : 0.0f;
                KQ_sum_add += val;
                tmp[i0/(np*warp_size)][jc1] = val;
            }
            KQ_sum[jc] = KQ_sum[jc]*KQ_max_scale + KQ_sum_add;

#pragma unroll
            for (int i0 = 0; i0 < DVp/2; i0 += warp_size) {
                flash_attn_tile_scale(VKQ[jc*((DVp/2)/warp_size) + i0/warp_size], KQ_max_scale);
            }
        }

#pragma unroll
        for (int i0 = 0; i0 < nbatch_fa; i0 += np*warp_size) {
            const int i = i0 + (threadIdx.y % np)*warp_size + threadIdx.x;

            ggml_cuda_memcpy_1<sizeof(tmp[0])>(
                KQ + (jc0/KQ_cs + (threadIdx.y / np)*(cpw/KQ_cs))*(nbatch_fa*KQ_cs) + i*KQ_cs,
                tmp[i0/(np*warp_size)]);
        }
    }

    // VKQ = V @ KQ matrix multiplication:
    static_assert(DV <= DKQ, "bad DV");
    static_assert(DV % nbatch_K == 0 || (nbatch_K % 3 == 0 && DV % (nbatch_K*2/3) == 0), "bad nbatch_K");
    constexpr int nbatch_V = (DV % nbatch_K == 0 ? nbatch_K : nbatch_K*2/3) * nbatch_fa / DV; // Number of V columns that fit in SRAM for K.
    static_assert(nbatch_fa % nbatch_V == 0, "bad nbatch_V");
    static_assert(nbatch_V % np == 0, "bad nbatch_V");
    constexpr int stride_tile_V = std::is_same_v<T_vec_dot, half2> ? DV/2 : DV;
#pragma unroll
    for (int k0 = 0; k0 < nbatch_fa; k0 += nbatch_V) {
        if (use_sparse && oob_check && k0 >= k_VKQ_sup) {
            break;
        }
        constexpr bool use_indices = use_sparse || use_kv_rows;
        flash_attn_tile_load_native<type_V, warp_size, nwarps, nbatch_V, DV, 0, oob_check, use_indices>(
            V_data + (use_indices ? 0 : int64_t(k_VKQ_0 + k0)*stride_V),
            KV_tmp, stride_V, k_VKQ_sup - k0, 0, use_indices ? indices + k_VKQ_0 + k0 : nullptr, V_cache);
        __syncthreads();

#pragma unroll
        for (int k1 = 0; k1 < nbatch_V; k1 += np) {
            __align__(16) T_acc V_k[(DVp/2)/warp_size];
            using T_KQ_vec = std::conditional_t<std::is_same_v<T_acc, half2>, half2, float>;
            __align__(16) T_KQ_vec KQ_k[cpw];

            if constexpr (std::is_same_v<T_vec_dot, half2>) {
                constexpr int cpy_ne_D = cpy_ne/2 < (DVp/2)/warp_size ? cpy_ne/2 : (DVp/2)/warp_size;
#pragma unroll
                for (int i0 = 0; i0 < DVp/2; i0 += warp_size*cpy_ne_D) {
                    __align__(16) half2 tmp[cpy_ne_D];
                    ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, &KV_tmp[(k1 + threadIdx.y % np)*(DV/2) + i0 + threadIdx.x*cpy_ne_D]);
#pragma unroll
                    for (int i1 = 0; i1 < cpy_ne_D; ++i1) {
                        if constexpr (std::is_same_v<T_acc, half2>) {
                            V_k[i0/warp_size + i1] = tmp[i1];
                        } else {
                            V_k[i0/warp_size + i1] = __half22float2(tmp[i1]);
                        }
                    }
                }
            } else {
                constexpr int cpy_ne_D = cpy_ne < DVp/warp_size ? cpy_ne : DVp/warp_size;
#pragma unroll
                for (int i0 = 0; i0 < DVp; i0 += warp_size*cpy_ne_D) {
                    ggml_cuda_memcpy_1<cpy_ne_D*4>(&V_k[i0/(2*warp_size)], &KV_tmp[(k1 + threadIdx.y % np)*DV + i0 + threadIdx.x*cpy_ne_D]);
                }
            }
#pragma unroll
            for (int jc_VKQ_0 = 0; jc_VKQ_0 < cpw; jc_VKQ_0 += KQ_cs) {
                const int jc_KQ = jc_VKQ_0/KQ_cs + (threadIdx.y / np)*(cpw/KQ_cs);

                __align__(16) T_KQ tmp[KQ_cs];
                ggml_cuda_memcpy_1<sizeof(tmp)>(
                    tmp, KQ + jc_KQ*(nbatch_fa*KQ_cs) + (k0 + k1 + threadIdx.y % np)*KQ_cs);
#pragma unroll
                for (int jc_VKQ_1 = 0; jc_VKQ_1 < KQ_cs; ++jc_VKQ_1) {
                    if constexpr (std::is_same_v<T_acc, half2>) {
                        KQ_k[jc_VKQ_0+jc_VKQ_1] = __half2half2(tmp[jc_VKQ_1]);
                    } else {
                        KQ_k[jc_VKQ_0+jc_VKQ_1] = tmp[jc_VKQ_1];
                    }
                }
            }

#pragma unroll
            for (int i0 = 0; i0 < DVp/2; i0 += warp_size) {
#pragma unroll
                for (int jc_VKQ_0 = 0; jc_VKQ_0 < cpw; ++jc_VKQ_0) {
                    if constexpr (std::is_same_v<T_acc, half2>) {
                        VKQ[jc_VKQ_0*((DVp/2)/warp_size) + i0/warp_size] += V_k[i0/warp_size]*KQ_k[jc_VKQ_0];
                    } else {
                        VKQ[jc_VKQ_0*((DVp/2)/warp_size) + i0/warp_size].x += V_k[i0/warp_size].x*KQ_k[jc_VKQ_0];
                        VKQ[jc_VKQ_0*((DVp/2)/warp_size) + i0/warp_size].y += V_k[i0/warp_size].y*KQ_k[jc_VKQ_0];
                    }
                }
            }
        }

        __syncthreads();
    }
}

static constexpr __host__ __device__ int flash_attn_tile_native_nbatch(
        int DKQ, int ncols, bool bf16, bool use_sparse, int nbatch_fa) {
    // FP32 query/KV/probability tiles leave too little LDS on RDNA when ncols == 32.
    if (bf16 && ncols == 32) {
        if (DKQ == 320 || (use_sparse && DKQ == 256)) {
            return nbatch_fa < 32 ? nbatch_fa : 32;
        }
        if (use_sparse && DKQ == 128) {
            return nbatch_fa < 64 ? nbatch_fa : 64;
        }
    }
    return nbatch_fa;
}

template<int DKQ, int DV, int ncols1, int ncols2, bool use_logit_softcap, bool bias_indexed, ggml_type type_K, ggml_type type_V,
    bool use_kv_rows, bool use_sparse = false, bool use_paged = false>
__launch_bounds__(ggml_cuda_fattn_tile_get_nthreads(type_K, type_V, DKQ, DV, ncols1*ncols2), ggml_cuda_fattn_tile_get_occupancy(type_K, type_V, DKQ, DV, ncols1*ncols2))
static __global__ void flash_attn_tile(
        const float2 * Q_ptr,
        const char   * K_ptr,
        const char   * V_ptr,
        const half   * mask_ptr,
        const float * sinks_ptr,
        const int   * KV_max_ptr,
        const int   * KV_rows_ptr,
        float       * dst_ptr,
        float2      * dst_meta_ptr,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t s01,  const int32_t s02,  const int32_t s03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t s11,  const int32_t s12,  const int64_t s13,
                            const int32_t s21,  const int32_t s22,  const int64_t s23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t s31,  const int64_t s32,  const int64_t s33,
        const fattn_bias_indexed bias,
        ggml_cuda_sparse_kv_view K_cache, ggml_cuda_sparse_kv_view V_cache,
        ggml_cuda_fattn_visibility visibility) {
#ifdef FLASH_ATTN_AVAILABLE
    const float2 * GGML_CUDA_RESTRICT Q        = Q_ptr;
    const char   * GGML_CUDA_RESTRICT K        = K_ptr;
    const char   * GGML_CUDA_RESTRICT V        = V_ptr;
    const half   * GGML_CUDA_RESTRICT mask     = mask_ptr;
    const float  * GGML_CUDA_RESTRICT sinks    = sinks_ptr;
    const int    * GGML_CUDA_RESTRICT KV_max   = KV_max_ptr;
    float        * GGML_CUDA_RESTRICT dst      = dst_ptr;
    float2       * GGML_CUDA_RESTRICT dst_meta = dst_meta_ptr;

    // Skip unused kernel variants for faster compilation:

    static_assert(!use_sparse || (!bias_indexed && !use_kv_rows), "bad sparse configuration");

    if ((use_logit_softcap && !(DV == 128 || DV == 256 || DV == 512))) {
        GGML_UNUSED_VARS(Q, K, V, mask, sinks, KV_max, dst, dst_meta, scale,
            max_bias, m0, m1, n_head_log2, logit_softcap,
            ne00, ne01, ne02, ne03,
                  s01,  s02,  s03,
            ne10, ne11, ne12, ne13,
                  s11,  s12,  s13,
                  s21,  s22,  s23,
                  ne31, ne32, ne33,
                  s31,  s32,  s33);
        NO_DEVICE_CODE;
        return;
    }
#ifdef AMD_MFMA_AVAILABLE
    if (ncols1 == 64 && ncols2 == 1) {
        // The tile kernel is suffering from register spills for ncols1 == 64 && ncols2 == 1.
        NO_DEVICE_CODE;
        return;
    }
    if constexpr ((type_K != GGML_TYPE_F16 || type_V != GGML_TYPE_F16) && !bias_indexed && ncols2 == 1 &&
            ((DKQ == 64 && ncols1 > 8) || ((DKQ == 96 || DKQ == 128) && ncols1 > 16))) {
        NO_DEVICE_CODE;
        return;
    }
#endif // AMD_MFMA_AVAILABLE
#ifdef AMD_WMMA_AVAILABLE
    if constexpr ((type_K != GGML_TYPE_F16 || type_V != GGML_TYPE_F16) && DKQ == 192 && ncols1 * ncols2 > 16) {
        NO_DEVICE_CODE;
        return;
    }
#endif // AMD_WMMA_AVAILABLE
#ifdef VOLTA_MMA_AVAILABLE
    if constexpr ((type_K != GGML_TYPE_F16 || type_V != GGML_TYPE_F16) && (DKQ == 192 || DKQ == 576) && ncols1 * ncols2 > 16) {
        NO_DEVICE_CODE;
        return;
    }
#endif // VOLTA_MMA_AVAILABLE
#ifdef TURING_MMA_AVAILABLE
    if constexpr ((type_K != GGML_TYPE_F16 || type_V != GGML_TYPE_F16) && !bias_indexed) {
        NO_DEVICE_CODE;
        return;
    }
#endif // TURING_MMA_AVAILABLE

    static_assert(ggml_cuda_fattn_tile_get_config(type_K, type_V, DKQ, DV, ncols1*ncols2) != 0, "kernel config not defined");

    constexpr int ncols     = ncols1*ncols2;
    constexpr int warp_size = 32;
    constexpr int nwarps    = ggml_cuda_fattn_tile_get_nthreads (type_K, type_V, DKQ, DV, ncols1*ncols2) / warp_size;
    constexpr int nbatch_fa = flash_attn_tile_native_nbatch(DKQ, ncols,
        type_K == GGML_TYPE_BF16 || type_V == GGML_TYPE_BF16, use_sparse,
        ggml_cuda_fattn_tile_get_nbatch_fa(type_K, type_V, DKQ, DV, ncols));
    constexpr int nbatch_K  = ggml_cuda_fattn_tile_get_nbatch_K (type_K, type_V, DKQ, DV, ncols1*ncols2);

    // In this kernel Q, K, V are matrices while i, j, k are matrix indices.

    const int col_Q_0 = blockIdx.x * ncols1; // Index of the first Q column for this CUDA block to work on.

    const int sequence = blockIdx.z / (ne02/ncols2);
    const int head0 = blockIdx.z*ncols2 - sequence*ne02; // == blockIdx.z % (ne02/ncols2)
    // For sparse attention, ne11 is the capacity of each index list, not the KV cache length.
    const int64_t list = use_sparse ? int64_t(sequence % ne33)*gridDim.x + blockIdx.x : 0;
    const int32_t * rows = use_sparse ? KV_max + list*ne11 :
        use_kv_rows ? KV_rows_ptr + int64_t(sequence)*ne11 : nullptr;
    __builtin_assume(!use_kv_rows || rows != nullptr);
    const fattn_bias_indexed head_bias = bias_indexed ? bias.for_head(int64_t(sequence)*ne01.z, head0) : bias;
    const int gqa_ratio = ne02 / ne12; // With grouped query attention there are > 1 Q matrices per K, V matrix.
    const float2 * Q_f2   = Q + s03*sequence + s02* head0;
    const char   * K_data = K + s13*sequence + s12*(head0 / gqa_ratio);
    const char   * V_data = V + s23*sequence + s22*(head0 / gqa_ratio);

    const half * maskh = bias_indexed || mask ? mask + s33*(sequence % ne33) + s32*(head0 % ne32) : nullptr;

    const int stride_mask = s31;

    const float slope = ncols2 == 1 ? get_alibi_slope(max_bias, head0, n_head_log2, m0, m1) : 1.0f;

    constexpr int cpy_nb = 16;
    constexpr int cpy_ne = cpy_nb / 4;

    constexpr int cpw = ncols > nwarps ? ncols/nwarps : 1; // Q columns per warp.
    constexpr int np  = nwarps > ncols ? nwarps/ncols : 1; // Number of parallel warps per Q column.
    static_assert(cpw == 1 || np == 1, "bad cpw / np");
    static_assert(nbatch_fa % (np*warp_size) == 0, "nbatch_fa % (np*warp_size) != 0");

    constexpr int DKQp = (DKQ + 2*warp_size - 1) & ~(2*warp_size - 1); // DKQ padded to multiple of 2*warp_size.
    constexpr int DVp  = (DV  + 2*warp_size - 1) & ~(2*warp_size - 1); // DV  padded to multiple of 2*warp_size.

    // Q_tmp == SRAM buffer to hold Q data for the entire lifetime of the kernel.
    // KV_tmp == SRAM buffer to hold fragments of K/V data while iterating over ne11.
    //     KV_tmp is padded to avoid memory conflicts for K (cpy_ne) and OOB accesses for V (DVp-DV).
    // KQ == SRAM buffer to hold KQ fragments between KQ and VKQ matrix multiplications.
    // VKQ == Accumulators in registers for the final VKQ result.
#ifdef FAST_FP16_AVAILABLE
    // BF16 retains its exponent range in FP32, including with an unequal cache type.
    using T_vec_dot = std::conditional_t<type_K == GGML_TYPE_BF16 || type_V == GGML_TYPE_BF16, float, half2>;
    using T_acc = std::conditional_t<use_sparse, float2, half2>;
    constexpr int vec_ne = std::is_same_v<T_vec_dot, half2> ? 2 : 1;
#else
    using T_vec_dot = float;
    using T_acc = float2;
    constexpr int vec_ne = 1;
#endif // FAST_FP16_AVAILABLE
    using T_KQ = std::conditional_t<std::is_same_v<T_acc, half2>, half, float>;
    constexpr int KV_tmp_ne = nbatch_fa * (nbatch_K/vec_ne + cpy_ne) + DVp-DV;
    constexpr int combine_ne = np > 1 ? nwarps * (DVp/2) * sizeof(T_acc)/sizeof(T_vec_dot) : 0;

    __shared__ T_vec_dot Q_tmp[ncols * DKQ/vec_ne];
    __shared__ T_vec_dot KV_tmp[KV_tmp_ne > combine_ne ? KV_tmp_ne : combine_ne];
    __shared__ T_KQ KQ[ncols * nbatch_fa];
    __align__(16) T_acc VKQ[cpw * ((DVp/2)/warp_size)] = {{0.0f, 0.0f}};

    float KQ_max[cpw];
#pragma unroll
    for (int j0 = 0; j0 < ncols; j0 += nwarps) {
        KQ_max[j0/nwarps] = -FLT_MAX/2.0f;
    }
    float KQ_sum[cpw] = {0.0f};

    ggml_cuda_pdl_sync();

    // Load Q data, convert to FP16 if fast:
#pragma unroll
    for (int jc0 = 0; jc0 < cpw; ++jc0) {
        const int jc = jc0 + (threadIdx.y / np)*cpw;

        const int j = jc / ncols2;
        const int c = jc % ncols2;

        constexpr int cpy_ne_D = cpy_ne < DKQp/warp_size ? cpy_ne : DKQp/warp_size;

#pragma unroll
        for (int i0 = 0; i0 < DKQp; i0 += np*warp_size*cpy_ne_D) {
            if (i0 + np*warp_size*cpy_ne_D <= DKQ || i0 + (threadIdx.y % np)*(warp_size*cpy_ne_D) + threadIdx.x*cpy_ne_D < DKQ) {
                __align__(16) float tmp_f[cpy_ne_D] = {0.0f};
                ggml_cuda_memcpy_1<sizeof(tmp_f)>
                    (tmp_f, Q_f2 + c*s02 + fastmodulo(col_Q_0 + j, ne01)*s01 + i0/2 + (threadIdx.y % np)*(warp_size*(cpy_ne_D/2)) + threadIdx.x*(cpy_ne_D/2));

#pragma unroll
                for (int i1 = 0; i1 < cpy_ne_D; ++i1) {
                    tmp_f[i1] *= scale;
                }

                if constexpr (std::is_same_v<T_vec_dot, half2>) {
                    __align__(16) half2 tmp_h2[cpy_ne_D/2];
#pragma unroll
                    for (int i1 = 0; i1 < cpy_ne_D; i1 += 2) {
                        tmp_h2[i1/2] = make_half2(tmp_f[i1 + 0], tmp_f[i1 + 1]);
#if defined(FAST_FP16_AVAILABLE) && !defined(V_DOT2_F32_F16_AVAILABLE)
                        // Compensated after KQ accumulation on devices without FP32 dot2.
                        tmp_h2[i1/2] *= make_half2(0.25f, 0.25f);
#endif
                    }
                    ggml_cuda_memcpy_1<sizeof(tmp_h2)>(
                        &Q_tmp[jc*(DKQ/2) + i0/2 + (threadIdx.y % np)*(warp_size*cpy_ne_D/2) + threadIdx.x*(cpy_ne_D/2)],
                        tmp_h2);
                } else {
                    ggml_cuda_memcpy_1<sizeof(tmp_f)>(
                        &Q_tmp[jc*DKQ + i0 + (threadIdx.y % np)*(warp_size*cpy_ne_D) + threadIdx.x*cpy_ne_D],
                        tmp_f);
                }
            }
        }
    }

    __syncthreads();

    // Main loop over KV cache:
    const int32_t * indices = nullptr;
    int k_VKQ_max;
    ggml_cuda_fattn_visibility tile_visibility = visibility;
    if constexpr (use_sparse) {
        const int64_t list = int64_t(sequence % ne33)*gridDim.x + blockIdx.x;
        indices = KV_max + list*ne11;
        const int32_t * counts = KV_max + int64_t(ne33)*gridDim.x*ne11;
        k_VKQ_max = counts[list];
        if (tile_visibility.sparse_qmask) {
            tile_visibility.sparse_qmask += list*ne11;
        }
    } else {
        indices = use_kv_rows ? KV_rows_ptr + int64_t(sequence)*ne11 : nullptr;
        k_VKQ_max = KV_max ? KV_max[sequence*gridDim.x + blockIdx.x] : ne11;
    }
    if (ncols2 == 1 || use_sparse) {
        // Branch with out-of-bounds checks.
        int k_VKQ_0 = blockIdx.y*nbatch_fa;
        while (k_VKQ_0 <= k_VKQ_max - nbatch_fa) {
            constexpr bool oob_check = false;
            flash_attn_tile_iter<warp_size, nwarps, ncols1, ncols2, DKQ, DV, nbatch_fa, nbatch_K, use_logit_softcap, oob_check, bias_indexed, type_K, type_V, use_sparse, use_kv_rows>
                (Q_tmp, K_data, V_data, maskh, ne01, logit_softcap, slope, KQ, KV_tmp,
                s11, s21, stride_mask, KQ_max, KQ_sum, VKQ, k_VKQ_0, k_VKQ_max, col_Q_0, indices,
                use_paged ? K_cache : ggml_cuda_sparse_kv_view{}, use_paged ? V_cache : ggml_cuda_sparse_kv_view{}, head_bias, tile_visibility);
            k_VKQ_0 += gridDim.y*nbatch_fa;
        }
        if (k_VKQ_0 < k_VKQ_max) {
            constexpr bool oob_check = true;
            flash_attn_tile_iter<warp_size, nwarps, ncols1, ncols2, DKQ, DV, nbatch_fa, nbatch_K, use_logit_softcap, oob_check, bias_indexed, type_K, type_V, use_sparse, use_kv_rows>
                (Q_tmp, K_data, V_data, maskh, ne01, logit_softcap, slope, KQ, KV_tmp,
                s11, s21, stride_mask, KQ_max, KQ_sum, VKQ, k_VKQ_0, k_VKQ_max, col_Q_0, indices,
                use_paged ? K_cache : ggml_cuda_sparse_kv_view{}, use_paged ? V_cache : ggml_cuda_sparse_kv_view{}, head_bias, tile_visibility);
        }
    } else {
        // Branch without out-of-bounds checks.
        for (int k_VKQ_0 = blockIdx.y*nbatch_fa; k_VKQ_0 < k_VKQ_max; k_VKQ_0 += gridDim.y*nbatch_fa) {
            constexpr bool oob_check = false;
            flash_attn_tile_iter<warp_size, nwarps, ncols1, ncols2, DKQ, DV, nbatch_fa, nbatch_K, use_logit_softcap, oob_check, bias_indexed, type_K, type_V, use_sparse, use_kv_rows>
                (Q_tmp, K_data, V_data, maskh, ne01, logit_softcap, slope, KQ, KV_tmp,
                s11, s21, stride_mask, KQ_max, KQ_sum, VKQ, k_VKQ_0, k_VKQ_max, col_Q_0, indices,
                use_paged ? K_cache : ggml_cuda_sparse_kv_view{}, use_paged ? V_cache : ggml_cuda_sparse_kv_view{}, head_bias, tile_visibility);
        }
    }

#pragma unroll
    for (int jc0 = 0; jc0 < cpw; ++jc0) {
        KQ_sum[jc0] = warp_reduce_sum<warp_size>(KQ_sum[jc0]);
    }

    if constexpr (np > 1) {
        static_assert(cpw == 1, "bad cpw");
        static_assert(sizeof(KV_tmp) >= nwarps*(DVp/2)*sizeof(T_acc), "KV_tmp too small");

        using T_combine = std::conditional_t<std::is_same_v<T_acc, half2>, half2, float>;
        constexpr int DV_combine = (DVp/2) * sizeof(T_acc)/sizeof(T_combine);
        constexpr int cpy_ne_D = cpy_ne < DV_combine/warp_size ? cpy_ne : DV_combine/warp_size;
        T_combine * VKQ_combine = (T_combine *) KV_tmp;
        float * KQ_sum_combine = (float *) Q_tmp;

        if (threadIdx.y % np != 0) {
#pragma unroll
            for (int i0 = 0; i0 < DV_combine; i0 += warp_size*cpy_ne_D) {
                ggml_cuda_memcpy_1<cpy_ne_D*sizeof(T_combine)>(
                    &VKQ_combine[threadIdx.y*DV_combine + i0 + threadIdx.x*cpy_ne_D], ((const T_combine *) VKQ) + i0/warp_size);
            }

            if (threadIdx.x == 0) {
                KQ_sum_combine[threadIdx.y] = KQ_sum[0];
            }

            return;
        }

        __syncthreads();

#pragma unroll
        for (int ip = 1; ip < np; ++ip) {
#pragma unroll
            for (int i0 = 0; i0 < DV_combine; i0 += warp_size*cpy_ne_D) {
                __align__(16) T_combine tmp[cpy_ne_D];
                ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, &VKQ_combine[(threadIdx.y + ip)*DV_combine + i0 + threadIdx.x*cpy_ne_D]);
#pragma unroll
                for (int i1 = 0; i1 < cpy_ne_D; ++i1) {
                    ((T_combine *) VKQ)[i0/warp_size + i1] += tmp[i1];
                }
            }

            KQ_sum[0] += KQ_sum_combine[threadIdx.y + ip];
        }
    }

    // Attention sink: adjust KQ max and sum only for the first of all parallel blocks:
    if (sinks && blockIdx.y == 0) {
#pragma unroll
        for (int jc0 = 0; jc0 < cpw; ++jc0) {
            const int jc = jc0 + (threadIdx.y/np)*cpw;
            const float sink = sinks[head0 + jc % ncols2];

            float KQ_max_new_j = fmaxf(KQ_max[jc0], sink);
            const float KQ_max_scale = expf(KQ_max[jc0] - KQ_max_new_j);
            KQ_max[jc0] = KQ_max_new_j;

            const float val = expf(sink - KQ_max[jc0]);
            KQ_sum[jc0] = KQ_sum[jc0]*KQ_max_scale + val;

#pragma unroll
            for (int i0 = 0; i0 < DVp/2; i0 += warp_size) {
                flash_attn_tile_scale(VKQ[jc0*((DVp/2)/warp_size) + i0/warp_size], KQ_max_scale);
            }
        }
    }

    // Write back results:
#pragma unroll
    for (int jc0 = 0; jc0 < cpw; ++jc0) {
        const int jc = jc0 + (threadIdx.y/np)*cpw;

        const int j = jc / ncols2;
        const int c = jc % ncols2;

        if (ncols1 > 1 && col_Q_0 + j >= int(ne01.z)) {
            return;
        }

        const float rowsum = gridDim.y == 1 ? KQ_sum[jc0] : 1.0f;

        const int j_dst_unrolled = ((sequence*int(ne01.z) + col_Q_0 + j)*ne02 + head0 + c)*gridDim.y + blockIdx.y;

        constexpr int cpy_ne_D = cpy_ne/2 < (DVp/2)/warp_size ? cpy_ne/2 : (DVp/2)/warp_size;
#pragma unroll
        for (int i0 = 0; i0 < DVp/2; i0 += warp_size*cpy_ne_D) {
            __align__(16) float2 tmp[cpy_ne_D];
#pragma unroll
            for (int i1 = 0; i1 < cpy_ne_D; ++i1) {
                if constexpr (std::is_same_v<T_acc, half2>) {
                    tmp[i1] = __half22float2(VKQ[jc0*((DVp/2)/warp_size) + i0/warp_size + i1]);
                } else {
                    tmp[i1] = VKQ[jc0*((DVp/2)/warp_size) + i0/warp_size + i1];
                }
                tmp[i1].x = fattn_normalize(tmp[i1].x, rowsum);
                tmp[i1].y = fattn_normalize(tmp[i1].y, rowsum);
            }
            if (i0 + warp_size*cpy_ne_D <= DV/2 || i0 + threadIdx.x*cpy_ne_D < DV/2) {
                ggml_cuda_memcpy_1<sizeof(tmp)>(&dst[j_dst_unrolled*DV + 2*i0 + threadIdx.x*(2*cpy_ne_D)], tmp);
            }
        }

        if (gridDim.y != 1 && threadIdx.x == 0) {
            dst_meta[j_dst_unrolled] = make_float2(KQ_max[jc0], KQ_sum[jc0]);
        }
    }
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, mask_ptr, sinks_ptr, KV_max_ptr, KV_rows_ptr, dst_ptr, dst_meta_ptr, scale,
        max_bias, m0, m1, n_head_log2, logit_softcap,
        ne00, ne01, ne02, ne03,
              s01,  s02,  s03,
        ne10, ne11, ne12, ne13,
              s11,  s12,  s13,
              s21,  s22,  s23,
              ne31, ne32, ne33,
              s31,  s32,  s33, bias);
    NO_DEVICE_CODE;
#endif // FLASH_ATTN_AVAILABLE
}

static bool ggml_cuda_flash_attn_ext_tile_supported_type(ggml_type type) {
#ifdef GGML_USE_HIP
    return type == GGML_TYPE_F16 || type == GGML_TYPE_BF16 || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_ZNQ7_S;
#else
    return type == GGML_TYPE_F16;
#endif
}

static bool ggml_cuda_flash_attn_ext_tile_shall_use_sparse(const ggml_tensor * dst, const int ncols1) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(dst, ncols1);
    return false;
#else
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);

    if (dst->src[5] || ggml_flash_attn_ext_has_bias(dst)) {
        return false;
    }

    if (dst->src[8]) {
        return !ggml_cuda_fattn_dense_mask(dst) && ncols1 <= 8 &&
            ggml_cuda_flash_attn_ext_tile_supported_type(K->type) &&
            ggml_cuda_flash_attn_ext_tile_supported_type(V->type) &&
            (mask != nullptr || dst->src[9] != nullptr);
    }
    return ncols1 <= 2 && n_kv_max > 0 &&
        ggml_cuda_flash_attn_ext_tile_supported_type(K->type) &&
        ggml_cuda_flash_attn_ext_tile_supported_type(V->type) &&
        mask != nullptr && mask->type == GGML_TYPE_F16 && mask->nb[0] == sizeof(half) &&
        mask->ne[0] == K->ne[1] && mask->ne[1] >= Q->ne[1] && mask->ne[2] == 1 &&
        mask->ne[3] > 0 && Q->ne[3] % mask->ne[3] == 0 &&
        K->ne[1] >= std::max<int64_t>(1024, 2*int64_t(ncols1)*n_kv_max);
#endif // GGML_USE_MUSA
}

template <ggml_type type_K, ggml_type type_V>
static constexpr bool ggml_cuda_fa_tile_pair_compiled() {
#define GGML_CUDA_FA_PAIR_CHECK(TK, TV, DEF) \
    if constexpr (type_K == GGML_TYPE_##TK && type_V == GGML_TYPE_##TV) { return (DEF) != 0; }
#ifndef GGML_CUDA_FA_F16_F16
#define GGML_CUDA_FA_F16_F16 1
#endif
#ifndef GGML_CUDA_FA_F16_BF16
#define GGML_CUDA_FA_F16_BF16 1
#endif
#ifndef GGML_CUDA_FA_F16_Q8_0
#define GGML_CUDA_FA_F16_Q8_0 1
#endif
#ifndef GGML_CUDA_FA_F16_ZNQ7_S
#define GGML_CUDA_FA_F16_ZNQ7_S 1
#endif
#ifndef GGML_CUDA_FA_BF16_F16
#define GGML_CUDA_FA_BF16_F16 1
#endif
#ifndef GGML_CUDA_FA_BF16_BF16
#define GGML_CUDA_FA_BF16_BF16 1
#endif
#ifndef GGML_CUDA_FA_BF16_Q8_0
#define GGML_CUDA_FA_BF16_Q8_0 1
#endif
#ifndef GGML_CUDA_FA_BF16_ZNQ7_S
#define GGML_CUDA_FA_BF16_ZNQ7_S 1
#endif
#ifndef GGML_CUDA_FA_Q8_0_F16
#define GGML_CUDA_FA_Q8_0_F16 1
#endif
#ifndef GGML_CUDA_FA_Q8_0_BF16
#define GGML_CUDA_FA_Q8_0_BF16 1
#endif
#ifndef GGML_CUDA_FA_Q8_0_Q8_0
#define GGML_CUDA_FA_Q8_0_Q8_0 1
#endif
#ifndef GGML_CUDA_FA_Q8_0_ZNQ7_S
#define GGML_CUDA_FA_Q8_0_ZNQ7_S 1
#endif
#ifndef GGML_CUDA_FA_ZNQ7_S_F16
#define GGML_CUDA_FA_ZNQ7_S_F16 1
#endif
#ifndef GGML_CUDA_FA_ZNQ7_S_BF16
#define GGML_CUDA_FA_ZNQ7_S_BF16 1
#endif
#ifndef GGML_CUDA_FA_ZNQ7_S_Q8_0
#define GGML_CUDA_FA_ZNQ7_S_Q8_0 1
#endif
#ifndef GGML_CUDA_FA_ZNQ7_S_ZNQ7_S
#define GGML_CUDA_FA_ZNQ7_S_ZNQ7_S 1
#endif
    GGML_CUDA_FA_PAIR_CHECK(F16,    F16,    GGML_CUDA_FA_F16_F16)
    GGML_CUDA_FA_PAIR_CHECK(F16,    BF16,   GGML_CUDA_FA_F16_BF16)
    GGML_CUDA_FA_PAIR_CHECK(F16,    Q8_0,   GGML_CUDA_FA_F16_Q8_0)
    GGML_CUDA_FA_PAIR_CHECK(F16,    ZNQ7_S, GGML_CUDA_FA_F16_ZNQ7_S)
    GGML_CUDA_FA_PAIR_CHECK(BF16,   F16,    GGML_CUDA_FA_BF16_F16)
    GGML_CUDA_FA_PAIR_CHECK(BF16,   BF16,   GGML_CUDA_FA_BF16_BF16)
    GGML_CUDA_FA_PAIR_CHECK(BF16,   Q8_0,   GGML_CUDA_FA_BF16_Q8_0)
    GGML_CUDA_FA_PAIR_CHECK(BF16,   ZNQ7_S, GGML_CUDA_FA_BF16_ZNQ7_S)
    GGML_CUDA_FA_PAIR_CHECK(Q8_0,   F16,    GGML_CUDA_FA_Q8_0_F16)
    GGML_CUDA_FA_PAIR_CHECK(Q8_0,   BF16,   GGML_CUDA_FA_Q8_0_BF16)
    GGML_CUDA_FA_PAIR_CHECK(Q8_0,   Q8_0,   GGML_CUDA_FA_Q8_0_Q8_0)
    GGML_CUDA_FA_PAIR_CHECK(Q8_0,   ZNQ7_S, GGML_CUDA_FA_Q8_0_ZNQ7_S)
    GGML_CUDA_FA_PAIR_CHECK(ZNQ7_S, F16,    GGML_CUDA_FA_ZNQ7_S_F16)
    GGML_CUDA_FA_PAIR_CHECK(ZNQ7_S, BF16,   GGML_CUDA_FA_ZNQ7_S_BF16)
    GGML_CUDA_FA_PAIR_CHECK(ZNQ7_S, Q8_0,   GGML_CUDA_FA_ZNQ7_S_Q8_0)
    GGML_CUDA_FA_PAIR_CHECK(ZNQ7_S, ZNQ7_S, GGML_CUDA_FA_ZNQ7_S_ZNQ7_S)
#undef GGML_CUDA_FA_PAIR_CHECK
    return false;
}

template <int DKQ, int DV, int ncols1, int ncols2, bool use_logit_softcap, ggml_type type_K>
static fattn_kernel_t flash_attn_tile_sparse_kernel(const ggml_type type_V) {
    switch (type_V) {
        case GGML_TYPE_F16:
            if constexpr (ggml_cuda_fa_tile_pair_compiled<type_K, GGML_TYPE_F16>()) {
                return flash_attn_tile<DKQ, DV, ncols1, ncols2, use_logit_softcap, false, type_K, GGML_TYPE_F16, false, true, false>;
            }
            break;
#ifdef GGML_USE_HIP
        case GGML_TYPE_BF16:
            if constexpr (ggml_cuda_fa_tile_pair_compiled<type_K, GGML_TYPE_BF16>()) {
                return flash_attn_tile<DKQ, DV, ncols1, ncols2, use_logit_softcap, false, type_K, GGML_TYPE_BF16, false, true, false>;
            }
            break;
        case GGML_TYPE_Q8_0:
            // Same-type Q8_0-Q8_0 is compiled in its own fattn-tile-instance-q8_0-q8_0-* TU.
            if constexpr (DV % QK8_0 == 0 && type_K != GGML_TYPE_Q8_0 && ggml_cuda_fa_tile_pair_compiled<type_K, GGML_TYPE_Q8_0>()) {
                return flash_attn_tile<DKQ, DV, ncols1, ncols2, use_logit_softcap, false, type_K, GGML_TYPE_Q8_0, false, true, false>;
            }
            break;
        case GGML_TYPE_ZNQ7_S:
            // Same-type ZNQ7_S-ZNQ7_S is compiled in its own fattn-tile-instance-znq7_s-znq7_s-* TU.
            if constexpr (DV % QK_ZNQ == 0 && type_K != GGML_TYPE_ZNQ7_S && ggml_cuda_fa_tile_pair_compiled<type_K, GGML_TYPE_ZNQ7_S>()) {
                return flash_attn_tile<DKQ, DV, ncols1, ncols2, use_logit_softcap, false, type_K, GGML_TYPE_ZNQ7_S, false, true, false>;
            }
            break;
#endif
        default:
            break;
    }
    GGML_ABORT("unsupported sparse V cache type");
}

template <int DKQ, int DV, int ncols1, int ncols2, bool use_logit_softcap, bool bias_indexed = false, ggml_type type_K = GGML_TYPE_F16, ggml_type type_V = GGML_TYPE_F16, bool use_kv_rows = false>
static void launch_fattn_tile_case(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const int nwarps, const int nbatch_fa, const int warp_size) {
    constexpr size_t nbytes_shared = 0;
    fattn_kernel_t fattn_kernel;

    constexpr bool is_native_sparse_kv =
        (type_K == GGML_TYPE_F16 && type_V == GGML_TYPE_F16)
#ifdef GGML_USE_HIP
        || (type_K == GGML_TYPE_Q8_0   && type_V == GGML_TYPE_Q8_0   && DKQ % QK8_0  == 0 && DV % QK8_0  == 0)
        || (type_K == GGML_TYPE_ZNQ7_S && type_V == GGML_TYPE_ZNQ7_S && DKQ % QK_ZNQ == 0 && DV % QK_ZNQ == 0)
#endif
        ;

    if constexpr (is_native_sparse_kv && !bias_indexed && !use_kv_rows && (ncols1 == 1 || (ncols1 == 2 && ncols2 == 1 && DKQ != 320 && DKQ != 576) ||
            (ncols1 <= 8 && DKQ <= 256 && DV <= 256 && ncols1*ncols2 <= 8))) {
        if (ggml_cuda_flash_attn_ext_tile_shall_use_sparse(dst, ncols1)) {
            if constexpr (DKQ == 256 && DV == 256) {
                if (ggml_cuda_fattn_use_paged(dst)) {
                    GGML_ASSERT(dst->src[1]->type == type_K && dst->src[2]->type == type_V);
                    fattn_kernel = flash_attn_tile<DKQ, DV, ncols1, ncols2, use_logit_softcap, false,
                            type_K, type_V, false, true, true>;
                    const int native_nbatch = (type_K == GGML_TYPE_F16 && type_V == GGML_TYPE_F16)
                        ? nbatch_fa
                        : flash_attn_tile_native_nbatch(DKQ, ncols1*ncols2, false, true, nbatch_fa);
                    launch_fattn<DV, ncols1, ncols2, char, char>
                        (ctx, dst, fattn_kernel, nwarps, nbytes_shared, native_nbatch, false, false, false, true, warp_size, true);
                    return;
                }
            }

            if constexpr (type_K == GGML_TYPE_F16 && type_V == GGML_TYPE_F16) {
                switch (dst->src[1]->type) {
                    case GGML_TYPE_F16:
                        fattn_kernel = flash_attn_tile_sparse_kernel<DKQ, DV, ncols1, ncols2, use_logit_softcap, GGML_TYPE_F16>(dst->src[2]->type);
                        break;
#ifdef GGML_USE_HIP
                    case GGML_TYPE_BF16:
                        fattn_kernel = flash_attn_tile_sparse_kernel<DKQ, DV, ncols1, ncols2, use_logit_softcap, GGML_TYPE_BF16>(dst->src[2]->type);
                        break;
                    case GGML_TYPE_Q8_0:
                        if constexpr (DKQ % QK8_0 == 0) {
                            fattn_kernel = flash_attn_tile_sparse_kernel<DKQ, DV, ncols1, ncols2, use_logit_softcap, GGML_TYPE_Q8_0>(dst->src[2]->type);
                        } else {
                            GGML_ABORT("unsupported sparse K cache head size");
                        }
                        break;
                    case GGML_TYPE_ZNQ7_S:
                        if constexpr (DKQ % QK_ZNQ == 0) {
                            fattn_kernel = flash_attn_tile_sparse_kernel<DKQ, DV, ncols1, ncols2, use_logit_softcap, GGML_TYPE_ZNQ7_S>(dst->src[2]->type);
                        } else {
                            GGML_ABORT("unsupported sparse K cache head size");
                        }
                        break;
#endif
                    default:
                        GGML_ABORT("unsupported sparse K cache type");
                }
            } else {
                GGML_ASSERT(dst->src[1]->type == type_K && dst->src[2]->type == type_V);
                fattn_kernel = flash_attn_tile<DKQ, DV, ncols1, ncols2, use_logit_softcap, false,
                        type_K, type_V, false, true, false>;
            }
            const int native_nbatch = flash_attn_tile_native_nbatch(DKQ, ncols1*ncols2,
                dst->src[1]->type == GGML_TYPE_BF16 || dst->src[2]->type == GGML_TYPE_BF16, true, nbatch_fa);
            launch_fattn<DV, ncols1, ncols2, char, char>
                (ctx, dst, fattn_kernel, nwarps, nbytes_shared, native_nbatch, false, false, false, true, warp_size);
            return;
        }
    }

    if constexpr (is_native_sparse_kv && !bias_indexed && !use_kv_rows && DKQ == 256 && DV == 256) {
        if (ggml_cuda_fattn_use_paged(dst)) {
            // Keep the normal dense reduction at short contexts. Forcing a
            // sparse reduction here changes the model's numerical behavior.
            GGML_ASSERT(dst->src[1]->type == type_K && dst->src[2]->type == type_V);
            fattn_kernel = flash_attn_tile<DKQ, DV, ncols1, ncols2, use_logit_softcap, false,
                    type_K, type_V, false, false, true>;
            launch_fattn<DV, ncols1, ncols2, char, char>
                (ctx, dst, fattn_kernel, nwarps, nbytes_shared, nbatch_fa, false, false, false, false, warp_size, true);
            return;
        }
    }

#ifdef GGML_USE_HIP
    // Keep row lookups out of the ordinary contiguous kernels.
    fattn_kernel = (use_kv_rows || dst->src[5])
        ? flash_attn_tile<DKQ, DV, ncols1, ncols2, use_logit_softcap, bias_indexed, type_K, type_V, true, false, false>
        : flash_attn_tile<DKQ, DV, ncols1, ncols2, use_logit_softcap, bias_indexed, type_K, type_V, false, false, false>;
#else
    fattn_kernel = flash_attn_tile<DKQ, DV, ncols1, ncols2, use_logit_softcap, bias_indexed, type_K, type_V, use_kv_rows, false, false>;
#endif // GGML_USE_HIP
    launch_fattn<DV, ncols1, ncols2, char, char>
        (ctx, dst, fattn_kernel, nwarps, nbytes_shared, nbatch_fa, type_K == GGML_TYPE_F16, type_V == GGML_TYPE_F16, false, false, warp_size);
}

template <int DKQ, int DV, int ncols2, bool use_logit_softcap, ggml_type type_K, ggml_type type_V, bool bias_indexed, bool use_kv_rows>
static void launch_fattn_tile_switch_ncols1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    using T_K = decltype(ggml_cuda_fattn_kv_dtype<type_K>());
    using T_V = decltype(ggml_cuda_fattn_kv_dtype<type_V>());

    const ggml_tensor * Q = dst->src[0];

    const int id        = ggml_cuda_get_device();
    const int cc        = ggml_cuda_info().devices[id].cc;
    const int warp_size = 32;

    constexpr size_t nbytes_shared = 0;

    // Share one deduplicated index union per ncols1-query tile without inflating register pressure.
    if (dst->src[8] && !ggml_cuda_fattn_dense_mask(dst)) {
        int sparse_c1 = 1;
        if constexpr (DKQ <= 256 && DV <= 256) {
            const int max_c1 = Q->ne[1] >= 16 ? 8 : (Q->ne[1] >= 8 ? 4 : (Q->ne[1] >= 4 ? 2 : 1));
            for (int c1 = max_c1; c1 >= 2; c1 >>= 1) {
                if (c1 * ncols2 <= 8 && ggml_cuda_fattn_tile_get_config(type_K, type_V, DKQ, DV, c1 * ncols2, cc) != 0) {
                    sparse_c1 = c1;
                    break;
                }
            }
        }
        auto launch_sparse = [&](auto c1_tag) {
            constexpr int c1 = decltype(c1_tag)::value;
            constexpr int cols_per_block = c1 * ncols2;
            const int nwarps    = ggml_cuda_fattn_tile_get_nthreads (type_K, type_V, DKQ, DV, cols_per_block, cc) / warp_size;
            const int nbatch_fa = ggml_cuda_fattn_tile_get_nbatch_fa(type_K, type_V, DKQ, DV, cols_per_block, cc);
            launch_fattn_tile_case<DKQ, DV, c1, ncols2, use_logit_softcap, bias_indexed, type_K, type_V, use_kv_rows>
                (ctx, dst, nwarps, nbatch_fa, warp_size);
        };
        if constexpr (2 * ncols2 <= 8) {
            if (sparse_c1 == 2) { launch_sparse(std::integral_constant<int, 2>{}); return; }
        }
        if constexpr (4 * ncols2 <= 8) {
            if (sparse_c1 == 4) { launch_sparse(std::integral_constant<int, 4>{}); return; }
        }
        if constexpr (8 * ncols2 <= 8) {
            if (sparse_c1 == 8) { launch_sparse(std::integral_constant<int, 8>{}); return; }
        }
        launch_sparse(std::integral_constant<int, 1>{});
        return;
    }

    // Keep sparse unions small; GQA heads share the same mask and index list.
    constexpr int sparse_ncols1 = ncols2 == 1 ? 2 : 1;
    if (ggml_cuda_flash_attn_ext_tile_shall_use_sparse(dst, sparse_ncols1)) {
        constexpr int cols_per_block = sparse_ncols1*ncols2;
        const int nwarps    = ggml_cuda_fattn_tile_get_nthreads (type_K, type_V, DKQ, DV, cols_per_block, cc) / warp_size;
        const int nbatch_fa = ggml_cuda_fattn_tile_get_nbatch_fa(type_K, type_V, DKQ, DV, cols_per_block, cc);
        launch_fattn_tile_case<DKQ, DV, sparse_ncols1, ncols2, use_logit_softcap, bias_indexed, type_K, type_V, use_kv_rows>
            (ctx, dst, nwarps, nbatch_fa, warp_size);
        return;
    }

#ifdef GGML_USE_HIP
    if constexpr (!bias_indexed && !use_kv_rows && ggml_cuda_flash_attn_ext_tile_may_use_sparse(type_K, type_V, DKQ, DV, ncols2, use_logit_softcap)) {
        if (ggml_cuda_flash_attn_ext_tile_shall_use_sparse(cc, dst, DKQ, DV)) {
            const int nwarps = ggml_cuda_fattn_tile_get_nthreads(type_K, type_V, DKQ, DV, ncols2, cc) / warp_size;
            const int nbatch_fa = ggml_cuda_fattn_tile_get_nbatch_fa(type_K, type_V, DKQ, DV, ncols2, cc);
            fattn_kernel_t fattn_kernel = flash_attn_tile<DKQ, DV, 1, ncols2, use_logit_softcap, false, type_K, type_V, false, true, false>;
            launch_fattn<DV, 1, ncols2, char, char>
                (ctx, dst, fattn_kernel, nwarps, nbytes_shared, nbatch_fa, true, true, false, true, warp_size);
            return;
        }
    }

    // Limit indexed bias tile widths to avoid spilling registers on AMD.
    // TODO: select the tile width in one function.
    constexpr int max_cols = !bias_indexed ? 64 : DKQ == 64 ? 32 : use_kv_rows ? 16 : 8;
    if constexpr (DKQ <= 128 && max_cols >= 64) {
        if (!(amd_mfma_available(cc) && ncols2 == 1) && Q->ne[1] > 32/ncols2) {
            constexpr int cols_per_block = 64;
            const int nwarps    = ggml_cuda_fattn_tile_get_nthreads (type_K, type_V, DKQ, DV, cols_per_block, cc) / warp_size;
            const int nbatch_fa = ggml_cuda_fattn_tile_get_nbatch_fa(type_K, type_V, DKQ, DV, cols_per_block, cc);
            launch_fattn_tile_case<DKQ, DV, cols_per_block/ncols2, ncols2, use_logit_softcap, bias_indexed, type_K, type_V, use_kv_rows>
                (ctx, dst, nwarps, nbatch_fa, warp_size);
            return;
        }
    }
#else
    constexpr int max_cols = DKQ <= 256 ? 32 : 16;
#endif // GGML_USE_HIP

    if constexpr (max_cols >= 32) {
        if (Q->ne[1] > 16/ncols2) {
            constexpr int cols_per_block = 32;
            const int nwarps    = ggml_cuda_fattn_tile_get_nthreads (type_K, type_V, DKQ, DV, cols_per_block, cc) / warp_size;
            const int nbatch_fa = ggml_cuda_fattn_tile_get_nbatch_fa(type_K, type_V, DKQ, DV, cols_per_block, cc);
            launch_fattn_tile_case<DKQ, DV, cols_per_block/ncols2, ncols2, use_logit_softcap, bias_indexed, type_K, type_V, use_kv_rows>
                (ctx, dst, nwarps, nbatch_fa, warp_size);
            return;
        }
    }

    if constexpr (ncols2 <= 16 && max_cols >= 16) {
        if (Q->ne[1] > 8/ncols2) {
            constexpr int cols_per_block = 16;
            const int nwarps    = ggml_cuda_fattn_tile_get_nthreads (type_K, type_V, DKQ, DV, cols_per_block, cc) / warp_size;
            const int nbatch_fa = ggml_cuda_fattn_tile_get_nbatch_fa(type_K, type_V, DKQ, DV, cols_per_block, cc);
            launch_fattn_tile_case<DKQ, DV, cols_per_block/ncols2, ncols2, use_logit_softcap, bias_indexed, type_K, type_V, use_kv_rows>
                (ctx, dst, nwarps, nbatch_fa, warp_size);
            return;
        }
    }

    if constexpr (ncols2 <= 8) {
        if (Q->ne[1] > 4/ncols2) {
            constexpr int cols_per_block = 8;
            const int nwarps    = ggml_cuda_fattn_tile_get_nthreads (type_K, type_V, DKQ, DV, cols_per_block, cc) / warp_size;
            const int nbatch_fa = ggml_cuda_fattn_tile_get_nbatch_fa(type_K, type_V, DKQ, DV, cols_per_block, cc);
            launch_fattn_tile_case<DKQ, DV, cols_per_block/ncols2, ncols2, use_logit_softcap, bias_indexed, type_K, type_V, use_kv_rows>
                (ctx, dst, nwarps, nbatch_fa, warp_size);
            return;
        }
    }

    if constexpr (ncols2 <= 4) {
        if (Q->ne[1] > 2/ncols2) {
            constexpr int cols_per_block = 4;
            const int nwarps    = ggml_cuda_fattn_tile_get_nthreads (type_K, type_V, DKQ, DV, cols_per_block, cc) / warp_size;
            const int nbatch_fa = ggml_cuda_fattn_tile_get_nbatch_fa(type_K, type_V, DKQ, DV, cols_per_block, cc);
            launch_fattn_tile_case<DKQ, DV, cols_per_block/ncols2, ncols2, use_logit_softcap, bias_indexed, type_K, type_V, use_kv_rows>
                (ctx, dst, nwarps, nbatch_fa, warp_size);
            return;
        }
    }

    if constexpr (ncols2 <= 2) {
        constexpr int cols_per_block = 2;
        const int nwarps    = ggml_cuda_fattn_tile_get_nthreads (type_K, type_V, DKQ, DV, cols_per_block, cc) / warp_size;
        const int nbatch_fa = ggml_cuda_fattn_tile_get_nbatch_fa(type_K, type_V, DKQ, DV, cols_per_block, cc);
        launch_fattn_tile_case<DKQ, DV, cols_per_block/ncols2, ncols2, use_logit_softcap, bias_indexed, type_K, type_V, use_kv_rows>
            (ctx, dst, nwarps, nbatch_fa, warp_size);
        return;
    }

    GGML_ABORT("fatal error");
}

template <int DKQ, int DV, bool use_logit_softcap, ggml_type type_K, ggml_type type_V>
void launch_fattn_tile_switch_ncols2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
    const int gqa_ratio = Q->ne[2] / K->ne[2];

    // On NVIDIA (Pascal and older) the GQA optimizations seem to be detrimental in some cases.
    // However, for DKQ == 576, DV == 512 only the kernel variant with GQA optimizations is implemented.
    const bool nvidia = GGML_CUDA_CC_IS_NVIDIA(ggml_cuda_info().devices[ggml_cuda_get_device()].cc);
    const int gqa_limit = nvidia && gqa_ratio <= 4 && DV <= 256 ? 16 : INT_MAX;
    const bool use_gqa_opt = ((mask && mask->ne[2] == 1) || (!mask && dst->src[9])) && max_bias == 0.0f &&
        Q->ne[1] <= gqa_limit && (dst->src[5] ? dst->src[5]->ne[0] : K->ne[1]) % FATTN_KQ_STRIDE == 0;

    if constexpr (DKQ == 64 || DKQ == 128) {
        if (ggml_flash_attn_ext_bias_is_indexed(dst)) {
            if (dst->src[5]) {
                launch_fattn_tile_switch_ncols1<DKQ, DV, 1, use_logit_softcap, type_K, type_V, true, true>(ctx, dst);
            } else {
                launch_fattn_tile_switch_ncols1<DKQ, DV, 1, use_logit_softcap, type_K, type_V, true, false>(ctx, dst);
            }
            return;
        }
    }

    if constexpr (DKQ == 320) {
        // This branch is only used for Mistral Small 4 which has a GQA ratio of 32.
        // On AMD, simply use that GQA ratio with 32 columns / block since we always have enough SRAM.
        // On NVIDIA however, the tile kernel is only used for GPUs that can't use the mma kernel (Pascal and older).
        // Therefore, use a GQA ratio of 16 with 16 columns / block to stay below 48 kiB of SRAM / block.
#ifdef GGML_USE_HIP
        if (use_gqa_opt && gqa_ratio % 32 == 0) {
            launch_fattn_tile_switch_ncols1<DKQ, DV, 32, use_logit_softcap, type_K, type_V, false, false>(ctx, dst);
            return;
        }
#else
        if (use_gqa_opt && gqa_ratio % 16 == 0) {
            launch_fattn_tile_switch_ncols1<DKQ, DV, 16, use_logit_softcap, type_K, type_V, false, false>(ctx, dst);
            return;
        }
#endif // GGML_USE_HIP
        GGML_ABORT("flash-attn tile (320/256): expected GQA ratio multiple of 32");
    }

    if constexpr (DKQ == 576) {
        if (use_gqa_opt && gqa_ratio % 16 == 0) {
            launch_fattn_tile_switch_ncols1<DKQ, DV, 16, use_logit_softcap, type_K, type_V, false, false>(ctx, dst);
            return;
        }
        if (use_gqa_opt && gqa_ratio % 4 == 0) {
            launch_fattn_tile_switch_ncols1<DKQ, DV, 4, use_logit_softcap, type_K, type_V, false, false>(ctx, dst);
            return;
        }
    }

    if constexpr (DKQ == 192) {
        // MiMo-V2.5 / V2.5-Pro / V2-Flash: gqa_ratio is 8 (SWA) or 16 (full attn)
        if (use_gqa_opt && gqa_ratio % 16 == 0) {
            launch_fattn_tile_switch_ncols1<DKQ, DV, 16, use_logit_softcap, type_K, type_V, false, false>(ctx, dst);
            return;
        }
        if (use_gqa_opt && gqa_ratio % 8 == 0) {
            launch_fattn_tile_switch_ncols1<DKQ, DV,  8, use_logit_softcap, type_K, type_V, false, false>(ctx, dst);
            return;
        }
        GGML_ABORT("flash-attn tile (192/128): expected GQA ratio multiple of 8");
    }

    if constexpr (DKQ <= 512 && DKQ != 320 && DKQ != 192) {
        if (use_gqa_opt && gqa_ratio % 8 == 0) {
            launch_fattn_tile_switch_ncols1<DKQ, DV, 8, use_logit_softcap, type_K, type_V, false, false>(ctx, dst);
            return;
        }

        if (use_gqa_opt && gqa_ratio % 4 == 0) {
            launch_fattn_tile_switch_ncols1<DKQ, DV, 4, use_logit_softcap, type_K, type_V, false, false>(ctx, dst);
            return;
        }

        if (use_gqa_opt && gqa_ratio % 2 == 0) {
            launch_fattn_tile_switch_ncols1<DKQ, DV, 2, use_logit_softcap, type_K, type_V, false, false>(ctx, dst);
            return;
        }

        if constexpr (DV <= 256) {
            launch_fattn_tile_switch_ncols1<DKQ, DV, 1, use_logit_softcap, type_K, type_V, false, false>(ctx, dst);
            return;
        }
    }
    if (dst->src[8]) {
        const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        const int warp_size = 32;
        const int nwarps    = ggml_cuda_fattn_tile_get_nthreads (type_K, type_V, DKQ, DV, 1, cc) / warp_size;
        const int nbatch_fa = ggml_cuda_fattn_tile_get_nbatch_fa(type_K, type_V, DKQ, DV, 1, cc);
        launch_fattn_tile_case<DKQ, DV, 1, 1, use_logit_softcap, false, type_K, type_V, false>
            (ctx, dst, nwarps, nbatch_fa, warp_size);
        return;
    }
    GGML_ABORT("fatal error");
}

void ggml_cuda_flash_attn_ext_tile(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Whether the tile kernel reads the K/V data as it is, otherwise the data is converted to FP16 on the host.
bool ggml_cuda_flash_attn_ext_tile_can_use_quant(const int cc, const ggml_tensor * dst);

// Whether the tile kernel for quantized K/V data is preferred over the other kernels.
bool ggml_cuda_flash_attn_ext_tile_shall_use_quant(const int cc, const ggml_tensor * dst);

#define DECL_FATTN_TILE_CASE_SOFTCAP(DKQ, DV, use_logit_softcap, type_K, type_V) \
    template void launch_fattn_tile_switch_ncols2                                \
    <DKQ, DV, use_logit_softcap, type_K, type_V>(ggml_backend_cuda_context & ctx, ggml_tensor * dst)

#define DECL_FATTN_TILE_CASE(DKQ, DV, type_K, type_V)                         \
    DECL_FATTN_TILE_CASE_SOFTCAP(DKQ, DV, false, type_K, type_V)

#define EXTERN_FATTN_TILE_CASE_NOSOFTCAP(DKQ, DV, type_K, type_V)             \
    extern DECL_FATTN_TILE_CASE_SOFTCAP(DKQ, DV, false, type_K, type_V)

#define EXTERN_FATTN_TILE_CASE_BOTH(DKQ, DV, type_K, type_V)                  \
    extern DECL_FATTN_TILE_CASE_SOFTCAP(DKQ, DV, false, type_K, type_V);      \
    extern DECL_FATTN_TILE_CASE_SOFTCAP(DKQ, DV, true,  type_K, type_V)

EXTERN_FATTN_TILE_CASE_NOSOFTCAP( 40,  40, GGML_TYPE_F16, GGML_TYPE_F16);
EXTERN_FATTN_TILE_CASE_NOSOFTCAP( 64,  64, GGML_TYPE_F16, GGML_TYPE_F16);
EXTERN_FATTN_TILE_CASE_NOSOFTCAP( 72,  72, GGML_TYPE_F16, GGML_TYPE_F16);
EXTERN_FATTN_TILE_CASE_NOSOFTCAP( 80,  80, GGML_TYPE_F16, GGML_TYPE_F16);
EXTERN_FATTN_TILE_CASE_NOSOFTCAP( 96,  96, GGML_TYPE_F16, GGML_TYPE_F16);
EXTERN_FATTN_TILE_CASE_NOSOFTCAP(112, 112, GGML_TYPE_F16, GGML_TYPE_F16);
EXTERN_FATTN_TILE_CASE_BOTH     (128, 128, GGML_TYPE_F16, GGML_TYPE_F16);
EXTERN_FATTN_TILE_CASE_BOTH     (192, 128, GGML_TYPE_F16, GGML_TYPE_F16);
EXTERN_FATTN_TILE_CASE_BOTH     (256, 256, GGML_TYPE_F16, GGML_TYPE_F16);
EXTERN_FATTN_TILE_CASE_BOTH     (320, 256, GGML_TYPE_F16, GGML_TYPE_F16);
EXTERN_FATTN_TILE_CASE_BOTH     (512, 512, GGML_TYPE_F16, GGML_TYPE_F16);
EXTERN_FATTN_TILE_CASE_BOTH     (576, 512, GGML_TYPE_F16, GGML_TYPE_F16);

EXTERN_FATTN_TILE_CASE_NOSOFTCAP( 64,  64, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0);
EXTERN_FATTN_TILE_CASE_NOSOFTCAP( 96,  96, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0);
EXTERN_FATTN_TILE_CASE_BOTH     (128, 128, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0);
EXTERN_FATTN_TILE_CASE_BOTH     (192, 128, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0);
EXTERN_FATTN_TILE_CASE_BOTH     (256, 256, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0);
EXTERN_FATTN_TILE_CASE_BOTH     (320, 256, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0);
EXTERN_FATTN_TILE_CASE_BOTH     (512, 512, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0);
EXTERN_FATTN_TILE_CASE_BOTH     (576, 512, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0);

EXTERN_FATTN_TILE_CASE_NOSOFTCAP( 64,  64, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
EXTERN_FATTN_TILE_CASE_NOSOFTCAP( 96,  96, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
EXTERN_FATTN_TILE_CASE_BOTH     (128, 128, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
EXTERN_FATTN_TILE_CASE_BOTH     (192, 128, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
EXTERN_FATTN_TILE_CASE_BOTH     (256, 256, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
EXTERN_FATTN_TILE_CASE_BOTH     (320, 256, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
EXTERN_FATTN_TILE_CASE_BOTH     (512, 512, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
EXTERN_FATTN_TILE_CASE_BOTH     (576, 512, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);

EXTERN_FATTN_TILE_CASE_NOSOFTCAP( 64,  64, GGML_TYPE_ZNQ7_S, GGML_TYPE_ZNQ7_S);
EXTERN_FATTN_TILE_CASE_NOSOFTCAP( 96,  96, GGML_TYPE_ZNQ7_S, GGML_TYPE_ZNQ7_S);
EXTERN_FATTN_TILE_CASE_BOTH     (128, 128, GGML_TYPE_ZNQ7_S, GGML_TYPE_ZNQ7_S);
EXTERN_FATTN_TILE_CASE_BOTH     (192, 128, GGML_TYPE_ZNQ7_S, GGML_TYPE_ZNQ7_S);
EXTERN_FATTN_TILE_CASE_BOTH     (256, 256, GGML_TYPE_ZNQ7_S, GGML_TYPE_ZNQ7_S);
EXTERN_FATTN_TILE_CASE_BOTH     (320, 256, GGML_TYPE_ZNQ7_S, GGML_TYPE_ZNQ7_S);
EXTERN_FATTN_TILE_CASE_BOTH     (512, 512, GGML_TYPE_ZNQ7_S, GGML_TYPE_ZNQ7_S);
EXTERN_FATTN_TILE_CASE_BOTH     (576, 512, GGML_TYPE_ZNQ7_S, GGML_TYPE_ZNQ7_S);

template <int DKQ, int DV, ggml_type type_K, ggml_type type_V>
static inline void ggml_cuda_flash_attn_ext_tile_case(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * KQV = dst;

    float logit_softcap;
    memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

    if (logit_softcap == 0.0f) {
        launch_fattn_tile_switch_ncols2<DKQ, DV, false, type_K, type_V>(ctx, dst);
    } else if constexpr (DV == 128 || DV == 256 || DV == 512) {
        launch_fattn_tile_switch_ncols2<DKQ, DV, true, type_K, type_V>(ctx, dst);
    } else {
        GGML_ABORT("flash-attn tile: logit_softcap not supported for DV=%d", DV);
    }
}
