#pragma once

#include <cstddef>
#include <cstdint>

#ifdef IMATRIX_USE_HIP

struct IMatrixGpuState;

struct IMatrixGpuTensor {
    float *   d_values      = nullptr;
    float *   d_activations = nullptr;
    float *   d_cov         = nullptr;
    uint8_t * d_cov_orth    = nullptr;
    int64_t * d_counts      = nullptr;
    int64_t   n_as          = 0;
    int64_t   ne0           = 0;
    int32_t   cov_rank            = 0;
    int       device_id           = -1;
    bool      has_act             = false;
    bool      track_counts_on_gpu = false;
};

IMatrixGpuState * imatrix_hip_create();
void              imatrix_hip_destroy(IMatrixGpuState * st);

// Allocates GPU buffers for a tensor if sufficient free VRAM remains (leaves >= 4 GiB headroom)
// and uploads any existing host stats (e.g. from --in-file).
bool imatrix_hip_init_tensor(
        IMatrixGpuState * st,
        IMatrixGpuTensor & gt,
        const void * d_src1_ptr,
        int64_t n_as, int64_t ne0, int32_t cov_rank, bool has_act,
        const float * h_values, const float * h_activations,
        const float * h_cov, const uint8_t * h_cov_orth, const int64_t * h_counts);

void imatrix_hip_free_tensor(IMatrixGpuTensor & gt);

// Collect dense MUL_MAT stats + Frequent Directions covariance sketch directly on GPU.
// Returns false if unsupported (e.g. cov_rank > 32 or scratch OOM) so caller falls back to CPU.
bool imatrix_hip_collect_dense(
        IMatrixGpuState * st,
        IMatrixGpuTensor & gt,
        const void * d_src1,
        const int64_t ne[4], const size_t nb[4],
        int64_t src0_ne2, int64_t src0_ne3);

// Collect MoE MUL_MAT_ID stats + Frequent Directions covariance sketch directly on GPU.
// Returns false if unsupported (e.g. cov_rank > 32 or scratch OOM) so caller falls back to CPU.
bool imatrix_hip_collect_moe(
        IMatrixGpuState * st,
        IMatrixGpuTensor & gt,
        const void * d_src1, int64_t ne11, int64_t n_tokens, size_t nb11, size_t nb12,
        const void * d_ids, int64_t n_ids, size_t ids_nb0, size_t ids_nb1);

// Synchronize and copy GPU stats back to host vectors (before save_imatrix / finalize).
void imatrix_hip_download_tensor(
        IMatrixGpuState * st,
        const IMatrixGpuTensor & gt,
        float * h_values, float * h_activations,
        float * h_cov, uint8_t * h_cov_orth, int64_t * h_counts);

#endif // IMATRIX_USE_HIP
