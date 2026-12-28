#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>

// GPU-accelerated ZNQ Hessian quantization (Woodbury Block-32 GPTQ + Block-32 CD + Elementwise CD).
// Returns true if the entire [first_row, first_row + nrows) slice was quantized on GPU and written to dst.
// Returns false to fall back to the CPU implementation (e.g. non-ZNQ type, no HIP GPU, LLAMA_QUANTIZE_NO_GPU=1,
// or degenerate cov_factors).
#ifdef LLAMA_QUANT_USE_HIP
bool llama_quantize_znq_hip(
        ggml_type     new_type,
        const float * f32_data,
        void        * new_data,
        int64_t       first_row,
        int64_t       nrows,
        int64_t       nrows_per_expert,
        int64_t       n_per_row,
        const float * imatrix,
        const float * cov_factors,
        int32_t       cov_rank,
        int           nthread,
        size_t      * out_size,
        bool          allow_scale_restore = true);
#else
static inline bool llama_quantize_znq_hip(
        ggml_type, const float *, void *, int64_t, int64_t, int64_t, int64_t,
        const float *, const float *, int32_t, int, size_t *, bool = true) {
    return false;
}
#endif
