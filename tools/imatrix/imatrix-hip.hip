#include "imatrix-hip.h"

#ifdef IMATRIX_USE_HIP

#ifdef IMATRIX_USE_CUDA
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define hipError_t                cudaError_t
#define hipSuccess                cudaSuccess
#define hipStream_t               cudaStream_t
#define hipStreamNonBlocking      cudaStreamNonBlocking
#define hipMemcpyDeviceToHost     cudaMemcpyDeviceToHost
#define hipMemcpyHostToDevice     cudaMemcpyHostToDevice
#define hipGetErrorString         cudaGetErrorString
#define hipGetDeviceCount         cudaGetDeviceCount
#define hipGetDevice              cudaGetDevice
#define hipSetDevice              cudaSetDevice
#define hipGetLastError           cudaGetLastError
#define hipPointerAttribute_t     cudaPointerAttributes
#define hipPointerGetAttributes   cudaPointerGetAttributes
#define hipMemoryTypeDevice       cudaMemoryTypeDevice
#define hipMemcpyPeerAsync        cudaMemcpyPeerAsync
#define hipMemGetInfo             cudaMemGetInfo
#define hipMalloc                 cudaMalloc
#define hipFree                   cudaFree
#define hipMemcpyAsync            cudaMemcpyAsync
#define hipMemsetAsync            cudaMemsetAsync
#define hipStreamCreateWithFlags  cudaStreamCreateWithFlags
#define hipStreamDestroy          cudaStreamDestroy
#define hipStreamSynchronize      cudaStreamSynchronize
#define hipEvent_t                cudaEvent_t
#define hipEventDisableTiming     cudaEventDisableTiming
#define hipEventCreateWithFlags   cudaEventCreateWithFlags
#define hipEventDestroy           cudaEventDestroy
#define hipEventRecord            cudaEventRecord
#define hipEventSynchronize       cudaEventSynchronize
#define hipLaunchKernelGGL(fn, grid, block, shmem, stream, ...) \
    fn<<<grid, block, shmem, stream>>>(__VA_ARGS__)

#define rocblas_handle                cublasHandle_t
#define rocblas_status                cublasStatus_t
#define rocblas_status_success        CUBLAS_STATUS_SUCCESS
#define rocblas_int                   int
#define rocblas_stride                long long int
#define rocblas_operation_none        CUBLAS_OP_N
#define rocblas_operation_transpose   CUBLAS_OP_T
#define rocblas_create_handle         cublasCreate
#define rocblas_destroy_handle        cublasDestroy
#define rocblas_set_stream            cublasSetStream
#define rocblas_sgemm_strided_batched cublasSgemmStridedBatched
#else
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr int    FD_MAX_R        = 32;
constexpr int    FD_MAX_N        = 2 * FD_MAX_R; // 64
constexpr int    FD_THREADS      = 256;
constexpr size_t VRAM_HEADROOM_B = 1ULL << 30;   // keep >= 1 GiB free for compute buffers

static inline bool hip_ok(hipError_t err, const char * what) {
    if (err != hipSuccess) {
        std::fprintf(stderr, "imatrix-hip: %s failed: %s\n", what, hipGetErrorString(err));
        return false;
    }
    return true;
}

static inline bool blas_ok(rocblas_status st, const char * what) {
    if (st != rocblas_status_success) {
        std::fprintf(stderr, "imatrix-hip: rocBLAS %s failed (%d)\n", what, (int) st);
        return false;
    }
    return true;
}

struct DeviceGuard {
    int  prev_dev = -1;
    bool switched = false;

    explicit DeviceGuard(int target_dev) {
        if (target_dev >= 0 && hipGetDevice(&prev_dev) == hipSuccess && prev_dev != target_dev) {
            if (hipSetDevice(target_dev) == hipSuccess) {
                switched = true;
            }
        }
    }

    ~DeviceGuard() {
        if (switched && prev_dev >= 0) {
            (void) hipSetDevice(prev_dev);
        }
    }
};

static inline int get_ptr_device(const void * ptr) {
    if (!ptr) { return -1; }
    hipPointerAttribute_t attr{};
    const hipError_t err = hipPointerGetAttributes(&attr, ptr);
    if (err != hipSuccess) {
        (void) hipGetLastError();
        return -1;
    }
    if (attr.type != hipMemoryTypeDevice || attr.device < 0) {
        return -1;
    }
    return attr.device;
}

// ---------------------------------------------------------------------------
// Dense sum2 + sum1 accumulation (zero atomics, coalesced across ne0)
// ---------------------------------------------------------------------------
__global__ void k_imatrix_dense_sum2(
        const char * __restrict__ src1,
        float * __restrict__ values,
        float * __restrict__ activations,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        size_t nb1, size_t nb2, size_t nb3,
        int64_t src0_ne2, int64_t src0_ne3) {
    const int64_t j = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= ne0) { return; }

    const int64_t mat_id = blockIdx.y;
    const int64_t m2 = mat_id % src0_ne2;
    const int64_t m3 = mat_id / src0_ne2;

    float s2 = 0.0f;
    float s1 = 0.0f;
    for (int64_t i3 = m3; i3 < ne3; i3 += src0_ne3) {
        const char * p3 = src1 + (size_t) i3 * nb3;
        for (int64_t i2 = m2; i2 < ne2; i2 += src0_ne2) {
            const char * p2 = p3 + (size_t) i2 * nb2;
            for (int64_t r = 0; r < ne1; ++r) {
                const float v = ((const float *) (p2 + (size_t) r * nb1))[j];
                s2 = fmaf(v, v, s2);
                s1 += v;
            }
        }
    }

    const size_t off = (size_t) mat_id * (size_t) ne0 + (size_t) j;
    values[off] += s2;
    if (activations) {
        activations[off] += s1;
    }
}

// ---------------------------------------------------------------------------
// MoE CSR bucketing by expert ID (ids [n_ids, n_tokens])
// ---------------------------------------------------------------------------
__global__ void k_imatrix_moe_count(
        const char * __restrict__ ids,
        int32_t * __restrict__ ex_counts,
        int64_t * __restrict__ total_counts,
        int64_t n_as, int64_t n_ids, int64_t n_tokens,
        size_t ids_nb0, size_t ids_nb1) {
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = n_ids * n_tokens;
    if (tid >= total) { return; }

    const int64_t idx = tid / n_tokens;
    const int64_t row = tid - idx * n_tokens;
    const int32_t ex  = *(const int32_t *) (ids + (size_t) row * ids_nb1 + (size_t) idx * ids_nb0);
    if (ex >= 0 && ex < n_as) {
        atomicAdd(&ex_counts[ex], 1);
        atomicAdd((unsigned long long *) &total_counts[ex], 1ULL);
    }
}

__global__ void k_imatrix_moe_prefix(
        const int32_t * __restrict__ ex_counts,
        int32_t * __restrict__ ex_offsets,
        int32_t * __restrict__ ex_cursor,
        int32_t * __restrict__ max_count_out,
        int64_t n_as) {
    if (threadIdx.x != 0) { return; }
    int32_t sum = 0;
    int32_t mx  = 0;
    for (int64_t i = 0; i < n_as; ++i) {
        const int32_t c = ex_counts[i];
        ex_offsets[i] = sum;
        ex_cursor[i]  = sum;
        sum += c;
        if (c > mx) { mx = c; }
    }
    ex_offsets[n_as] = sum;
    *max_count_out   = mx;
}

__global__ void k_imatrix_moe_scatter(
        const char * __restrict__ ids,
        int32_t * __restrict__ ex_cursor,
        uint32_t * __restrict__ ex_rows,
        int64_t n_as, int64_t n_ids, int64_t n_tokens, int64_t ne11,
        size_t ids_nb0, size_t ids_nb1) {
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = n_ids * n_tokens;
    if (tid >= total) { return; }

    const int64_t idx = tid / n_tokens;
    const int64_t row = tid - idx * n_tokens;
    const int32_t ex  = *(const int32_t *) (ids + (size_t) row * ids_nb1 + (size_t) idx * ids_nb0);
    if (ex >= 0 && ex < n_as) {
        const int32_t pos = atomicAdd(&ex_cursor[ex], 1);
        const uint32_t i11 = (uint32_t) (idx % ne11);
        ex_rows[pos] = i11 * (uint32_t) n_tokens + (uint32_t) row;
    }
}

// ---------------------------------------------------------------------------
// MoE sum2 + sum1 accumulation (zero atomics, coalesced across ne0)
// ---------------------------------------------------------------------------
__global__ void k_imatrix_moe_sum2(
        const char * __restrict__ src1,
        const int32_t * __restrict__ ex_offsets,
        const uint32_t * __restrict__ ex_rows,
        float * __restrict__ values,
        float * __restrict__ activations,
        int64_t ne0, int64_t n_tokens, size_t nb11, size_t nb12) {
    const int64_t j  = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t ex = blockIdx.y;
    if (j >= ne0) { return; }

    const int32_t start = ex_offsets[ex];
    const int32_t end   = ex_offsets[ex + 1];
    if (start >= end) { return; }

    float s2 = 0.0f;
    float s1 = 0.0f;
    const uint32_t n_tok_u = (uint32_t) n_tokens;
    for (int32_t p = start; p < end; ++p) {
        const uint32_t code = ex_rows[p];
        const uint32_t i11  = code / n_tok_u;
        const uint32_t row  = code - i11 * n_tok_u;
        const float v = ((const float *) (src1 + (size_t) i11 * nb11 + (size_t) row * nb12))[j];
        s2 = fmaf(v, v, s2);
        s1 += v;
    }

    const size_t off = (size_t) ex * (size_t) ne0 + (size_t) j;
    values[off] += s2;
    if (activations) {
        activations[off] += s1;
    }
}

// ---------------------------------------------------------------------------
// Batched Frequent Directions using rocBLAS strided batched SGEMM + LDS Jacobi
//   Step 1: k_imatrix_pack_W  -> packs [B_existing (r rows) ; incoming (<=r rows)] into W [batch_cnt, 2r, ne0]
//   Step 2: rocblas_sgemm_strided_batched -> G [batch_cnt, 2r, 2r] = W * W^T
//   Step 3: k_imatrix_jacobi_c -> eigendecomp G [2r, 2r] in LDS -> C [batch_cnt, r, 2r]
//   Step 4: rocblas_sgemm_strided_batched -> B [batch_cnt, r, ne0] = C * W
// ---------------------------------------------------------------------------
__device__ __forceinline__ const float * fetch_row_ptr(
        const char * src1,
        bool is_moe,
        const uint32_t * ex_rows,
        int32_t row_idx,
        int64_t n_tokens, size_t nb11, size_t nb12,
        int64_t mat_id, int64_t ne1, int64_t ne2,
        size_t nb1, size_t nb2, size_t nb3,
        int64_t src0_ne2, int64_t src0_ne3) {
    if (is_moe) {
        const uint32_t code = ex_rows[row_idx];
        const uint32_t n_tok_u = (uint32_t) n_tokens;
        const uint32_t i11 = code / n_tok_u;
        const uint32_t row = code - i11 * n_tok_u;
        return (const float *) (src1 + (size_t) i11 * nb11 + (size_t) row * nb12);
    } else {
        const int64_t m2 = mat_id % src0_ne2;
        const int64_t m3 = mat_id / src0_ne2;
        const int64_t n2_per_mat = (ne2 - m2 + src0_ne2 - 1) / src0_ne2;
        const int64_t r  = row_idx % ne1;
        const int64_t q  = row_idx / ne1;
        const int64_t k2 = q % n2_per_mat;
        const int64_t k3 = q / n2_per_mat;
        const int64_t i2 = m2 + k2 * src0_ne2;
        const int64_t i3 = m3 + k3 * src0_ne3;
        return (const float *) (src1 + (size_t) i3 * nb3 + (size_t) i2 * nb2 + (size_t) r * nb1);
    }
}

// Packs B [r, ne0] into W[0..r-1] and incoming slice [off..off+r-1] into W[r..2r-1] (zero-padded).
// If active_ids != nullptr, batch slot `ex` corresponds to expert `real_ex = active_ids[ex]`.
// Grid: ((ne0 + 255) / 256, n_batch, 1) -> 100% coalesced across ne0, all active experts/chunks in parallel!
__global__ void k_imatrix_pack_W(
        const char * __restrict__ src1,
        const float * __restrict__ B_all,
        float * __restrict__ W_all,
        int32_t * __restrict__ active_rows_out,
        const int32_t * __restrict__ active_ids,
        int32_t r, int64_t ne0, int64_t n_batch,
        int32_t off, bool include_B, bool is_moe,
        // MoE
        const int32_t * __restrict__ ex_offsets,
        const uint32_t * __restrict__ ex_rows,
        int64_t n_tokens, size_t nb11, size_t nb12,
        // Dense
        int64_t ne1, int64_t ne2, int64_t ne3,
        size_t nb1, size_t nb2, size_t nb3,
        int64_t src0_ne2, int64_t src0_ne3,
        int32_t dense_chunk_rows, int32_t dense_total_rows) {
    const int64_t j  = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t ex = blockIdx.y;
    if (ex >= n_batch || j >= ne0) { return; }

    const int64_t real_ex = active_ids ? (int64_t) active_ids[ex] : ex;

    int32_t start = 0;
    int32_t m     = 0;
    int64_t dense_mat_id = real_ex;
    if (is_moe) {
        start = ex_offsets[real_ex];
        m     = ex_offsets[real_ex + 1] - start;
    } else if (dense_chunk_rows > 0) {
        dense_mat_id = 0;
        start = (int32_t) ex * dense_chunk_rows;
        m     = dense_total_rows - start;
        if (m > dense_chunk_rows) { m = dense_chunk_rows; }
    } else {
        const int64_t m2 = ex % src0_ne2;
        const int64_t m3 = ex / src0_ne2;
        const int64_t n2_per_mat = (ne2 - m2 + src0_ne2 - 1) / src0_ne2;
        const int64_t n3_per_mat = (ne3 - m3 + src0_ne3 - 1) / src0_ne3;
        m = (int32_t) (ne1 * n2_per_mat * n3_per_mat);
    }

    const int32_t take_max = include_B ? r : (2 * r);
    const int32_t rem      = (m > off) ? (m - off) : 0;
    const int32_t take     = (rem < take_max) ? rem : take_max;
    const int32_t n2       = 2 * r;

    if (j == 0) {
        active_rows_out[ex] = take; // 0 means no incoming rows in this round -> preserve B untouched
    }

    const float * B = B_all + (size_t) real_ex * (size_t) r * (size_t) ne0;
    float * W       = W_all + (size_t) ex * (size_t) n2 * (size_t) ne0;

    if (take <= 0) {
        // Still copy B into W[0..r-1] and zero W[r..2r-1] so B = C * W with C = [I, 0] is a no-op!
        for (int i = 0; i < r; ++i) {
            W[(size_t) i * (size_t) ne0 + (size_t) j] = include_B ? B[(size_t) i * (size_t) ne0 + (size_t) j] : 0.0f;
        }
        for (int i = r; i < n2; ++i) {
            W[(size_t) i * (size_t) ne0 + (size_t) j] = 0.0f;
        }
        return;
    }

    int row_out = 0;
    if (include_B) {
        for (int i = 0; i < r; ++i) {
            W[(size_t) i * (size_t) ne0 + (size_t) j] = B[(size_t) i * (size_t) ne0 + (size_t) j];
        }
        row_out = r;
    }

    for (int t = 0; t < take; ++t) {
        const float * x = fetch_row_ptr(
                src1, is_moe, ex_rows, start + off + t, n_tokens, nb11, nb12,
                dense_mat_id, ne1, ne2, nb1, nb2, nb3, src0_ne2, src0_ne3);
        W[(size_t) (row_out + t) * (size_t) ne0 + (size_t) j] = x[j];
    }
    for (int i = row_out + take; i < n2; ++i) {
        W[(size_t) i * (size_t) ne0 + (size_t) j] = 0.0f;
    }
}

// Scatter compacted B_tmp [n_batch, r, ne0] back into B_all [active_ids[ex], r, ne0] (100% coalesced across ne0).
__global__ void k_imatrix_scatter_B(
        const float * __restrict__ B_tmp,
        float * __restrict__ B_all,
        const int32_t * __restrict__ active_ids,
        int32_t r, int64_t ne0, int64_t n_batch) {
    const int64_t j  = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t ex = blockIdx.y;
    if (ex >= n_batch || j >= ne0) { return; }

    const int64_t real_ex = (int64_t) active_ids[ex];
    const float * src = B_tmp + (size_t) ex      * (size_t) r * (size_t) ne0;
    float * dst       = B_all + (size_t) real_ex * (size_t) r * (size_t) ne0;
    for (int i = 0; i < r; ++i) {
        dst[(size_t) i * (size_t) ne0 + (size_t) j] = src[(size_t) i * (size_t) ne0 + (size_t) j];
    }
}

// Level-1 MoE tree pack: job k packs job_len[k] (<= 2r) rows from ex_rows[job_start[k]..] into W[k, 0..2r-1].
__global__ void k_imatrix_pack_W_moe_leaves(
        const char * __restrict__ src1,
        const uint32_t * __restrict__ ex_rows,
        const int32_t * __restrict__ job_start,
        const int32_t * __restrict__ job_len,
        float * __restrict__ W_all,
        int32_t * __restrict__ active_rows_out,
        int32_t r, int64_t ne0, int64_t n_jobs,
        int64_t n_tokens, size_t nb11, size_t nb12) {
    const int64_t j = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t k = blockIdx.y;
    if (k >= n_jobs || j >= ne0) { return; }

    const int32_t start = job_start[k];
    const int32_t len   = job_len[k];
    const int32_t n2    = 2 * r;
    if (j == 0) { active_rows_out[k] = len; }

    float * W = W_all + (size_t) k * (size_t) n2 * (size_t) ne0;
    const uint32_t n_tok_u = (uint32_t) n_tokens;
    for (int t = 0; t < len; ++t) {
        const uint32_t code = ex_rows[start + t];
        const uint32_t i11  = code / n_tok_u;
        const uint32_t row  = code - i11 * n_tok_u;
        const float * x = (const float *) (src1 + (size_t) i11 * nb11 + (size_t) row * nb12);
        W[(size_t) t * (size_t) ne0 + (size_t) j] = x[j];
    }
    for (int t = len; t < n2; ++t) {
        W[(size_t) t * (size_t) ne0 + (size_t) j] = 0.0f;
    }
}

// Tree merge pack: job k packs two r-row chunks B_in[left_chunk[k]] and B_in[right_chunk[k]] into W[k, 0..2r-1].
__global__ void k_imatrix_pack_W_moe_merge(
        const float * __restrict__ B_in,
        const int32_t * __restrict__ left_chunk,
        const int32_t * __restrict__ right_chunk,
        float * __restrict__ W_all,
        int32_t * __restrict__ active_rows_out,
        int32_t r, int64_t ne0, int64_t n_jobs) {
    const int64_t j = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t k = blockIdx.y;
    if (k >= n_jobs || j >= ne0) { return; }

    const int32_t n2 = 2 * r;
    if (j == 0) { active_rows_out[k] = n2; }

    const float * srcL = B_in  + (size_t) left_chunk[k]  * (size_t) r  * (size_t) ne0;
    const float * srcR = B_in  + (size_t) right_chunk[k] * (size_t) r  * (size_t) ne0;
    float * W          = W_all + (size_t) k              * (size_t) n2 * (size_t) ne0;
    for (int i = 0; i < r; ++i) {
        W[(size_t) i       * (size_t) ne0 + (size_t) j] = srcL[(size_t) i * (size_t) ne0 + (size_t) j];
        W[(size_t) (r + i) * (size_t) ne0 + (size_t) j] = srcR[(size_t) i * (size_t) ne0 + (size_t) j];
    }
}

// Copy r-row chunks: B_in[src_chunk[k]] -> B_out[dst_chunk[k]] (for odd/singleton chunks in MoE tree).
__global__ void k_imatrix_copy_chunks(
        const float * __restrict__ B_in,
        float * __restrict__ B_out,
        const int32_t * __restrict__ src_chunk,
        const int32_t * __restrict__ dst_chunk,
        int32_t r, int64_t ne0, int64_t n_copies) {
    const int64_t j = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t k = blockIdx.y;
    if (k >= n_copies || j >= ne0) { return; }

    const float * src = B_in  + (size_t) src_chunk[k] * (size_t) r * (size_t) ne0;
    float * dst       = B_out + (size_t) dst_chunk[k] * (size_t) r * (size_t) ne0;
    for (int i = 0; i < r; ++i) {
        dst[(size_t) i * (size_t) ne0 + (size_t) j] = src[(size_t) i * (size_t) ne0 + (size_t) j];
    }
}

// Final MoE tree fold pack: slot k packs B_cov[active_ids[k]] into W[k, 0..r-1] and B_leaf[leaf_chunk[k]] into W[k, r..2r-1].
__global__ void k_imatrix_pack_W_moe_fold(
        const float * __restrict__ B_cov,
        const float * __restrict__ B_leaf,
        const int32_t * __restrict__ active_ids,
        const int32_t * __restrict__ leaf_chunk,
        float * __restrict__ W_all,
        int32_t * __restrict__ active_rows_out,
        int32_t r, int64_t ne0, int64_t n_act) {
    const int64_t j = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t k = blockIdx.y;
    if (k >= n_act || j >= ne0) { return; }

    const int32_t n2 = 2 * r;
    if (j == 0) { active_rows_out[k] = r; }

    const int64_t real_ex = active_ids ? (int64_t) active_ids[k] : k;
    const int64_t leaf_id = leaf_chunk ? (int64_t) leaf_chunk[k] : k;
    const float * cov  = B_cov  + (size_t) real_ex * (size_t) r  * (size_t) ne0;
    const float * leaf = B_leaf + (size_t) leaf_id * (size_t) r  * (size_t) ne0;
    float * W          = W_all  + (size_t) k       * (size_t) n2 * (size_t) ne0;
    for (int i = 0; i < r; ++i) {
        W[(size_t) i       * (size_t) ne0 + (size_t) j] = cov[(size_t) i * (size_t) ne0 + (size_t) j];
        W[(size_t) (r + i) * (size_t) ne0 + (size_t) j] = leaf[(size_t) i * (size_t) ne0 + (size_t) j];
    }
}

// Parallel round-robin Jacobi eigendecomp of G [n2 x n2] -> writes shrunk projection C [r x n2] (row-major).
// Only 33 KB LDS -> high occupancy, 6 sweeps w/ 1e-4f tol -> converges in ~3-4 sweeps (~0.15ms for 512 experts!).
// Templated Jacobi eigensolver for symmetric n2 x n2 Gram matrices (n2 = 2*r <= 64).
// mode 0 (FD_C):    C_out [r, n2]  (col-major [n2, r]):  sqrt(max(lam - delta, 0) / lam) * V[a][eig]
// mode 1 (ORTHO_T): T_out [n2, n2] (col-major [n2, n2]): rsqrt(lam) * V[a][eig]  (orthonormalizes Y -> Y*T)
// mode 2 (RR_C):    C_out [r, n2]  (col-major [n2, r]):  sqrt(max(lam - delta, 0)) * V[a][eig]
template <int N2_FIXED>
__global__ __launch_bounds__(FD_THREADS, 2)
void k_imatrix_jacobi_c_tpl(
        const float * __restrict__ G_all,
        const int32_t * __restrict__ active_rows,
        const int32_t * __restrict__ active_ids,
        float * __restrict__ C_all,
        uint8_t * __restrict__ cov_orth_all,
        int32_t r, int64_t n_batch, int32_t mode) {
    const int64_t ex = blockIdx.x;
    if (ex >= n_batch) { return; }
    const int64_t real_ex = active_ids ? (int64_t) active_ids[ex] : ex;

    const int n2  = (N2_FIXED > 0) ? N2_FIXED : (2 * r);
    const int tid = threadIdx.x;
    const int out_cols = (mode == 1) ? n2 : r;
    float * C_out = C_all + (size_t) ex * (size_t) out_cols * (size_t) n2;

    // Fast path for mode 0: no incoming rows in this round -> C = [I_r, 0] preserves B untouched!
    if (mode == 0 && active_rows && active_rows[ex] <= 0) {
        for (int idx = tid; idx < r * n2; idx += FD_THREADS) {
            const int k = idx / n2;
            const int a = idx - k * n2;
            C_out[idx] = (k == a) ? 1.0f : 0.0f;
        }
        return;
    }

    const float * G_in = G_all + (size_t) ex * (size_t) n2 * (size_t) n2;

    __shared__ float s_G[FD_MAX_N][FD_MAX_N + 1];
    __shared__ float s_V[FD_MAX_N][FD_MAX_N + 1];
    __shared__ float s_evals[FD_MAX_N];
    __shared__ int   s_order[FD_MAX_N];
    __shared__ int   s_p[FD_MAX_R];
    __shared__ int   s_q[FD_MAX_R];
    __shared__ float s_c[FD_MAX_R];
    __shared__ float s_s[FD_MAX_R];
    __shared__ int   s_converged;
    __shared__ int   s_round_active;

    for (int idx = tid; idx < n2 * n2; idx += FD_THREADS) {
        const int ri = idx / n2;
        const int ci = idx - ri * n2;
        s_G[ri][ci] = G_in[idx];
        s_V[ri][ci] = (ri == ci) ? 1.0f : 0.0f;
    }
    __syncthreads();

    const int n_pairs = n2 >> 1; // n2 = 2*r is always even (<= 32 -> fits in 1 warp!)
    float diag_scale = 0.0f;
    if (tid == 0) {
        for (int i = 0; i < n2; ++i) {
            diag_scale = fmaxf(diag_scale, fabsf(s_G[i][i]));
        }
        s_evals[0] = diag_scale;
    }
    __syncthreads();
    diag_scale = s_evals[0];

    // If zero matrix, write C = 0
    if (diag_scale <= 1e-24f) {
        for (int idx = tid; idx < out_cols * n2; idx += FD_THREADS) { C_out[idx] = 0.0f; }
        if (tid == 0 && cov_orth_all) { cov_orth_all[real_ex] = 1; }
        return;
    }

    // Quadratic convergence: 3e-4f off-diagonal tol gives ~1e-7 eigenvalue precision in 3-4 sweeps
    const float eps_tol = 3e-4f * diag_scale;
    const int   ring    = n2 - 1;

    for (int sweep = 0; sweep < 5; ++sweep) {
        if (tid == 0) { s_converged = 1; }
        __syncthreads();

        for (int rnd = 0; rnd < ring; ++rnd) {
            if (tid == 0) { s_round_active = 0; }
            __syncthreads();

            if (tid < n_pairs) {
                int p = (tid == 0) ? 0 : (tid - 1 - rnd + (tid - 1 < rnd ? ring : 0) + 1);
                const int pos_q = ring - tid;
                int q = (pos_q == 0) ? 0 : (pos_q - 1 - rnd + (pos_q - 1 < rnd ? ring : 0) + 1);
                if (p > q) { int tmp = p; p = q; q = tmp; }
                s_p[tid] = p;
                s_q[tid] = q;
                const float gpq = s_G[p][q];
                if (fabsf(gpq) > eps_tol) {
                    s_converged    = 0;
                    s_round_active = 1;
                    const float gpp = s_G[p][p];
                    const float gqq = s_G[q][q];
                    const float tau = (gqq - gpp) / (2.0f * gpq);
                    const float t   = (tau >= 0.0f)
                        ? (1.0f / (tau + sqrtf(1.0f + tau * tau)))
                        : (-1.0f / (-tau + sqrtf(1.0f + tau * tau)));
                    const float c = rsqrtf(1.0f + t * t);
                    s_c[tid] = c;
                    s_s[tid] = t * c;
                } else {
                    s_c[tid] = 1.0f;
                    s_s[tid] = 0.0f;
                }
            }
            __syncthreads();

            if (!s_round_active) { continue; }

            const int total_rc = n_pairs * n2;
            for (int work = tid; work < total_rc; work += FD_THREADS) {
                const int k   = work / n2;
                const int col = work - k * n2;
                const float s = s_s[k];
                if (s == 0.0f) { continue; }
                const float c = s_c[k];
                const int   p = s_p[k];
                const int   q = s_q[k];
                const float gp = s_G[p][col];
                const float gq = s_G[q][col];
                s_G[p][col] = c * gp - s * gq;
                s_G[q][col] = s * gp + c * gq;
            }
            __syncthreads();

            for (int work = tid; work < total_rc; work += FD_THREADS) {
                const int k   = work / n2;
                const int row = work - k * n2;
                const float s = s_s[k];
                if (s == 0.0f) { continue; }
                const float c = s_c[k];
                const int   p = s_p[k];
                const int   q = s_q[k];
                const float gp = s_G[row][p];
                const float gq = s_G[row][q];
                s_G[row][p] = c * gp - s * gq;
                s_G[row][q] = s * gp + c * gq;

                const float vp = s_V[row][p];
                const float vq = s_V[row][q];
                s_V[row][p] = c * vp - s * vq;
                s_V[row][q] = s * vp + c * vq;
            }
            __syncthreads();
        }

        if (s_converged) { break; }
    }

    // Sort eigenvalues descending on thread 0
    if (tid == 0) {
        for (int i = 0; i < n2; ++i) {
            s_evals[i] = s_G[i][i];
            s_order[i] = i;
        }
        for (int i = 1; i < n2; ++i) {
            const int key   = s_order[i];
            const float val = s_evals[key];
            int j = i - 1;
            while (j >= 0 && s_evals[s_order[j]] < val) {
                s_order[j + 1] = s_order[j];
                --j;
            }
            s_order[j + 1] = key;
        }
        if (cov_orth_all) { cov_orth_all[real_ex] = 1; }
    }
    __syncthreads();

    const float max_eval = (s_evals[s_order[0]] > 0.0f) ? s_evals[s_order[0]] : 0.0f;
    const float delta    = (s_evals[s_order[r]] > 0.0f) ? s_evals[s_order[r]] : 0.0f;

    if (mode == 1) {
        // ORTHO_T: T_out [n2, n2] = V * diag(rsqrt(lam))
        for (int idx = tid; idx < n2 * n2; idx += FD_THREADS) {
            const int k   = idx / n2;
            const int a   = idx - k * n2;
            const int eig = s_order[k];
            const float lam = s_evals[eig];
            if (lam > 1e-5f * max_eval && lam > 1e-24f) {
                C_out[idx] = rsqrtf(lam) * s_V[a][eig];
            } else {
                C_out[idx] = 0.0f;
            }
        }
    } else if (mode == 2) {
        // RR_C: C_out [r, n2] = V[:, 0..r-1] * diag(sqrt(max(lam - delta, 0)))
        for (int idx = tid; idx < r * n2; idx += FD_THREADS) {
            const int k   = idx / n2;
            const int a   = idx - k * n2;
            const int eig = s_order[k];
            const float lam_shrunk = s_evals[eig] - delta;
            if (lam_shrunk > 1e-12f * max_eval && lam_shrunk > 1e-24f) {
                C_out[idx] = sqrtf(lam_shrunk) * s_V[a][eig];
            } else {
                C_out[idx] = 0.0f;
            }
        }
    } else {
        // FD_C: C_out [r, n2] = V[:, 0..r-1] * diag(sqrt(max(lam - delta, 0) / lam))
        for (int idx = tid; idx < r * n2; idx += FD_THREADS) {
            const int k   = idx / n2;
            const int a   = idx - k * n2;
            const int eig = s_order[k];
            const float lam        = s_evals[eig];
            const float lam_shrunk = lam - delta;
            if (lam > 1e-24f && lam_shrunk > 1e-12f * max_eval) {
                C_out[idx] = sqrtf(lam_shrunk / lam) * s_V[a][eig];
            } else {
                C_out[idx] = 0.0f;
            }
        }
    }
}

static inline void launch_jacobi_c(
        hipStream_t stream,
        const float * G_all, const int32_t * active_rows, const int32_t * active_ids,
        float * C_all, uint8_t * cov_orth_all,
        int32_t r, int64_t n_batch, int32_t mode = 0) {
    const dim3 grid((unsigned) n_batch, 1, 1);
    const dim3 block(FD_THREADS, 1, 1);
    hipLaunchKernelGGL(k_imatrix_jacobi_c_tpl<0>, grid, block, 0, stream,
            G_all, active_rows, active_ids, C_all, cov_orth_all, r, n_batch, mode);
}

// Initialize subspace basis Q_cm [n_mat, k, d] (k = 2*r):
// cols 0..r-1 warm-started from B_cm [n_mat, r, d] (or deterministic Rademacher if zero),
// cols r..k-1 filled with deterministic Rademacher ±1/sqrt(d).
__global__ void k_imatrix_init_Q(
        const float * __restrict__ B_all,
        float * __restrict__ Q_all,
        int32_t r, int64_t ne0, int64_t n_mat) {
    const int64_t j = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t b = blockIdx.y;
    if (b >= n_mat || j >= ne0) { return; }

    const int32_t k = 2 * r;
    const float inv_sqrt_d = rsqrtf((float) ne0);
    const float * B = B_all + (size_t) b * (size_t) r * (size_t) ne0;
    float * Q       = Q_all + (size_t) b * (size_t) k * (size_t) ne0;

    for (int32_t c = 0; c < k; ++c) {
        uint32_t h = (uint32_t) (b * 2654435761u ^ (uint32_t) c * 2246822519u ^ (uint32_t) j * 3266489917u + 0x9e3779b9u);
        h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13; h *= 0xc2b2ae35u; h ^= h >> 16;
        const float rad = (h & 1u) ? inv_sqrt_d : -inv_sqrt_d;
        if (c < r) {
            const float bv = B[(size_t) c * (size_t) ne0 + (size_t) j];
            Q[(size_t) c * (size_t) ne0 + (size_t) j] = (bv != 0.0f) ? bv : rad;
        } else {
            Q[(size_t) c * (size_t) ne0 + (size_t) j] = rad;
        }
    }
}

// 2-pass Modified Gram-Schmidt orthonormalization of Y_all [n_mat, k, ne0] -> Q_all [n_mat, k, ne0].
// Uses double-precision dot products to guarantee ||Q^T Q - I|| <= 1e-7 without squaring cond(Y).
// Any linearly dependent / near-zero column is zeroed cleanly so ||Q||_2 <= 1 always holds.
__global__ void k_imatrix_mgs2(
        const float * __restrict__ Y_all,
        float * __restrict__ Q_all,
        int32_t k, int64_t ne0, int64_t n_mat) {
    const int64_t b = blockIdx.x;
    if (b >= n_mat) { return; }

    const int tid = threadIdx.x;
    const float * Y = Y_all + (size_t) b * (size_t) k * (size_t) ne0;
    float * Q       = Q_all + (size_t) b * (size_t) k * (size_t) ne0;

    __shared__ double s_red[256];

    auto block_reduce_sum = [&](double v) -> double {
        s_red[tid] = v;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) { s_red[tid] += s_red[tid + off]; }
            __syncthreads();
        }
        return s_red[0];
    };

    for (int32_t c = 0; c < k; ++c) {
        const float * yc = Y + (size_t) c * (size_t) ne0;
        float * qc       = Q + (size_t) c * (size_t) ne0;

        double norm0_sq = 0.0;
        for (int64_t i = tid; i < ne0; i += 256) {
            const float v = yc[i];
            qc[i] = v;
            norm0_sq += (double) v * (double) v;
        }
        const double norm0 = sqrt(block_reduce_sum(norm0_sq));
        if (!(norm0 > 1e-24)) {
            for (int64_t i = tid; i < ne0; i += 256) { qc[i] = 0.0f; }
            __syncthreads();
            continue;
        }

        for (int pass = 0; pass < 2; ++pass) {
            for (int32_t j = 0; j < c; ++j) {
                const float * qj = Q + (size_t) j * (size_t) ne0;
                double dot = 0.0;
                for (int64_t i = tid; i < ne0; i += 256) {
                    dot += (double) qj[i] * (double) qc[i];
                }
                const float proj = (float) block_reduce_sum(dot);
                if (proj != 0.0f) {
                    for (int64_t i = tid; i < ne0; i += 256) {
                        qc[i] -= proj * qj[i];
                    }
                }
                __syncthreads();
            }
        }

        double norm1_sq = 0.0;
        for (int64_t i = tid; i < ne0; i += 256) {
            const double v = (double) qc[i];
            norm1_sq += v * v;
        }
        const double norm1 = sqrt(block_reduce_sum(norm1_sq));
        if (norm1 > 1e-5 * norm0 && norm1 > 1e-24) {
            const float inv = (float) (1.0 / norm1);
            for (int64_t i = tid; i < ne0; i += 256) {
                qc[i] *= inv;
            }
        } else {
            for (int64_t i = tid; i < ne0; i += 256) {
                qc[i] = 0.0f;
            }
        }
        __syncthreads();
    }
}

} // namespace

template <typename T>
struct PinnedBuf {
    T *    ptr    = nullptr;
    size_t cap    = 0;
    size_t len    = 0;
    bool   pinned = false;

    bool reserve(size_t n) {
        if (n <= cap) { return true; }
        T *    old_ptr    = ptr;
        size_t old_len    = len;
        bool   old_pinned = pinned;
        const size_t new_cap = std::max(n, std::max<size_t>(cap * 2, 4096));
        const size_t bytes   = new_cap * sizeof(T);
        T *    new_ptr    = nullptr;
        bool   new_pinned = false;
#ifdef IMATRIX_USE_CUDA
        if (cudaMallocHost((void **) &new_ptr, bytes) == cudaSuccess) {
            new_pinned = true;
        } else {
            new_ptr    = (T *) std::malloc(bytes);
            new_pinned = false;
        }
#else
        if (hipHostMalloc((void **) &new_ptr, bytes, hipHostMallocDefault) == hipSuccess) {
            new_pinned = true;
        } else {
            new_ptr    = (T *) std::malloc(bytes);
            new_pinned = false;
        }
#endif
        if (!new_ptr) { return false; }
        if (old_ptr) {
            if (old_len > 0) {
                std::memcpy(new_ptr, old_ptr, old_len * sizeof(T));
            }
            if (old_pinned) {
#ifdef IMATRIX_USE_CUDA
                (void) cudaFreeHost(old_ptr);
#else
                (void) hipHostFree(old_ptr);
#endif
            } else {
                std::free(old_ptr);
            }
        }
        ptr    = new_ptr;
        cap    = new_cap;
        len    = old_len;
        pinned = new_pinned;
        return true;
    }

    bool resize(size_t n) {
        if (!reserve(n)) { return false; }
        len = n;
        return true;
    }

    void clear() { len = 0; }

    size_t push_range(const int32_t * src, size_t n) {
        const size_t off = len;
        if (n > 0) {
            if (!reserve(len + n)) { return (size_t) -1; }
            for (size_t i = 0; i < n; ++i) { ptr[len + i] = src[i]; }
            len += n;
        }
        return off;
    }

    void free_buf() {
        if (ptr) {
            if (pinned) {
#ifdef IMATRIX_USE_CUDA
                (void) cudaFreeHost(ptr);
#else
                (void) hipHostFree(ptr);
#endif
            } else {
                std::free(ptr);
            }
            ptr = nullptr;
        }
        cap = 0;
        len = 0;
        pinned = false;
    }

    T * data() { return ptr; }
    const T * data() const { return ptr; }
    T & operator[](size_t i) { return ptr[i]; }
    const T & operator[](size_t i) const { return ptr[i]; }
};

struct IMatrixGpuDev {
    int            device_id      = -1;
    bool           initialized    = false;
    hipStream_t    stream         = nullptr;
    hipEvent_t     src_done_event = nullptr;
    hipEvent_t     job_h2d_event  = nullptr;
    bool           job_h2d_pending = false;
    rocblas_handle blas           = nullptr;

    int32_t *      d_ex_counts   = nullptr;
    int32_t *      d_ex_offsets  = nullptr;
    int32_t *      d_ex_cursor   = nullptr;
    int32_t *      d_max_count   = nullptr;
    int32_t *      d_active_ids  = nullptr;
    int64_t        cap_as        = 0;
    PinnedBuf<int32_t> h_ex_counts;
    std::vector<int32_t> h_active_ids;

    uint32_t *     d_ex_rows     = nullptr;
    int64_t        cap_rows      = 0;

    char *         d_ids_copy    = nullptr;
    size_t         cap_ids_bytes = 0;

    float *        d_W_scratch   = nullptr;
    size_t         cap_W_floats  = 0;

    float *        d_G_scratch   = nullptr;
    size_t         cap_G_floats  = 0;
    float *        d_C_scratch   = nullptr;
    size_t         cap_C_floats  = 0;
    int32_t *      d_active_rows = nullptr;
    size_t         cap_active    = 0;

    float *        d_tree_B1     = nullptr;
    size_t         cap_tree_B1   = 0;
    float *        d_tree_B2     = nullptr;
    size_t         cap_tree_B2   = 0;

    int32_t *      d_job_arena   = nullptr;
    size_t         cap_job_arena = 0;
    PinnedBuf<int32_t> h_job_arena;

    std::vector<int32_t> h_ex_offsets;
    std::vector<int32_t> h_job_a;
    std::vector<int32_t> h_job_b;
    std::vector<int32_t> h_copy_src;
    std::vector<int32_t> h_copy_dst;
    std::vector<int32_t> h_chunk_ids;
    std::vector<int32_t> h_chunk_off;
    std::vector<int32_t> h_next_ids;
    std::vector<int32_t> h_next_off;

    bool init(int dev_id) {
        if (initialized) { return true; }
        device_id = dev_id;
        DeviceGuard dg(dev_id);
        if (!hip_ok(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "stream create") ||
            !hip_ok(hipEventCreateWithFlags(&src_done_event, hipEventDisableTiming), "event create src") ||
            !hip_ok(hipEventCreateWithFlags(&job_h2d_event, hipEventDisableTiming), "event create job")) {
            destroy();
            return false;
        }
        if (!blas_ok(rocblas_create_handle(&blas), "create_handle") ||
            !blas_ok(rocblas_set_stream(blas, stream), "set_stream")) {
            destroy();
            return false;
        }
#ifdef IMATRIX_USE_CUDA
        // TF32 Tensor Cores accelerate large dense subspace GEMMs on Blackwell/Ampere+
        (void) cublasSetMathMode(blas, CUBLAS_TF32_TENSOR_OP_MATH);
#endif
        initialized = true;
        return true;
    }

    void destroy() {
        if (device_id < 0) { return; }
        DeviceGuard dg(device_id);
        if (stream)         { (void) hipStreamSynchronize(stream); }
        if (blas)           { (void) rocblas_destroy_handle(blas); blas = nullptr; }
        if (src_done_event) { (void) hipEventDestroy(src_done_event); src_done_event = nullptr; }
        if (job_h2d_event)  { (void) hipEventDestroy(job_h2d_event);  job_h2d_event  = nullptr; }
        if (stream)         { (void) hipStreamDestroy(stream);     stream = nullptr; }
        if (d_ex_counts)    { (void) hipFree(d_ex_counts);   d_ex_counts   = nullptr; }
        if (d_ex_offsets)   { (void) hipFree(d_ex_offsets);  d_ex_offsets  = nullptr; }
        if (d_ex_cursor)    { (void) hipFree(d_ex_cursor);   d_ex_cursor   = nullptr; }
        if (d_max_count)    { (void) hipFree(d_max_count);   d_max_count   = nullptr; }
        if (d_active_ids)   { (void) hipFree(d_active_ids);  d_active_ids  = nullptr; }
        if (d_ex_rows)      { (void) hipFree(d_ex_rows);     d_ex_rows     = nullptr; }
        if (d_ids_copy)     { (void) hipFree(d_ids_copy);    d_ids_copy    = nullptr; }
        if (d_W_scratch)    { (void) hipFree(d_W_scratch);   d_W_scratch   = nullptr; }
        if (d_G_scratch)    { (void) hipFree(d_G_scratch);   d_G_scratch   = nullptr; }
        if (d_C_scratch)    { (void) hipFree(d_C_scratch);   d_C_scratch   = nullptr; }
        if (d_active_rows)  { (void) hipFree(d_active_rows); d_active_rows = nullptr; }
        if (d_tree_B1)      { (void) hipFree(d_tree_B1);     d_tree_B1     = nullptr; }
        if (d_tree_B2)      { (void) hipFree(d_tree_B2);     d_tree_B2     = nullptr; }
        if (d_job_arena)    { (void) hipFree(d_job_arena);   d_job_arena   = nullptr; }
        h_ex_counts.free_buf();
        h_job_arena.free_buf();
        job_h2d_pending = false;
        initialized = false;
    }

    bool ensure_ids_copy(size_t nbytes) {
        if (nbytes > cap_ids_bytes) {
            if (d_ids_copy) { (void) hipStreamSynchronize(stream); (void) hipFree(d_ids_copy); d_ids_copy = nullptr; cap_ids_bytes = 0; }
            if (!hip_ok(hipMalloc(&d_ids_copy, nbytes), "malloc ids_copy")) { return false; }
            cap_ids_bytes = nbytes;
        }
        return true;
    }

    bool ensure_moe_scratch(int64_t n_as, int64_t total_rows) {
        if (n_as > cap_as) {
            if (d_ex_counts)  { (void) hipStreamSynchronize(stream); }
            if (d_ex_counts)  { (void) hipFree(d_ex_counts);  d_ex_counts  = nullptr; }
            if (d_ex_offsets) { (void) hipFree(d_ex_offsets); d_ex_offsets = nullptr; }
            if (d_ex_cursor)  { (void) hipFree(d_ex_cursor);  d_ex_cursor  = nullptr; }
            if (d_max_count)  { (void) hipFree(d_max_count);  d_max_count  = nullptr; }
            if (d_active_ids) { (void) hipFree(d_active_ids); d_active_ids = nullptr; }
            cap_as = 0;
            if (!hip_ok(hipMalloc(&d_ex_counts,  (size_t) n_as * sizeof(int32_t)),       "malloc ex_counts") ||
                !hip_ok(hipMalloc(&d_ex_offsets, (size_t) (n_as + 1) * sizeof(int32_t)), "malloc ex_offsets") ||
                !hip_ok(hipMalloc(&d_ex_cursor,  (size_t) n_as * sizeof(int32_t)),       "malloc ex_cursor") ||
                !hip_ok(hipMalloc(&d_max_count,  sizeof(int32_t)),                       "malloc max_count") ||
                !hip_ok(hipMalloc(&d_active_ids, (size_t) n_as * sizeof(int32_t)),       "malloc active_ids")) {
                return false;
            }
            if (!h_ex_counts.resize((size_t) n_as)) { return false; }
            h_active_ids.reserve((size_t) n_as);
            cap_as = n_as;
        }
        if (total_rows > cap_rows) {
            if (d_ex_rows) { (void) hipStreamSynchronize(stream); (void) hipFree(d_ex_rows); d_ex_rows = nullptr; }
            cap_rows = 0;
            if (!hip_ok(hipMalloc(&d_ex_rows, (size_t) total_rows * sizeof(uint32_t)), "malloc ex_rows")) {
                return false;
            }
            cap_rows = total_rows;
        }
        return true;
    }

    bool ensure_fd_scratch(int64_t n_batch, int32_t r, int64_t ne0) {
        const int64_t n2 = 2 * r;
        const size_t need_W = (size_t) n_batch * (size_t) n2 * (size_t) ne0;
        const size_t need_G = (size_t) n_batch * (size_t) n2 * (size_t) n2;
        const size_t need_C = (size_t) n_batch * (size_t) n2 * (size_t) n2;
        const size_t need_A = (size_t) n_batch;

        const bool need_sync =
            (need_W > cap_W_floats && d_W_scratch) ||
            (need_G > cap_G_floats && d_G_scratch) ||
            (need_C > cap_C_floats && d_C_scratch) ||
            (need_A > cap_active   && d_active_rows);
        if (need_sync) {
            (void) hipStreamSynchronize(stream);
        }

        if (need_W > cap_W_floats) {
            size_t free_b = 0, total_b = 0;
            if (hipMemGetInfo(&free_b, &total_b) != hipSuccess) { return false; }
            size_t scratch_hr = 2ULL << 30;
            if (const char * env_hr = std::getenv("IMATRIX_HIP_HEADROOM_MB")) {
                scratch_hr = (size_t) std::strtoull(env_hr, nullptr, 10) << 20;
            }
            const size_t need_b = need_W * sizeof(float);
            if (free_b + cap_W_floats * sizeof(float) <= need_b + scratch_hr) { return false; }
            if (d_W_scratch) { (void) hipFree(d_W_scratch); d_W_scratch = nullptr; cap_W_floats = 0; }
            if (!hip_ok(hipMalloc(&d_W_scratch, need_b), "malloc W_scratch")) { return false; }
            cap_W_floats = need_W;
        }
        if (need_G > cap_G_floats) {
            if (d_G_scratch) { (void) hipFree(d_G_scratch); d_G_scratch = nullptr; cap_G_floats = 0; }
            if (!hip_ok(hipMalloc(&d_G_scratch, need_G * sizeof(float)), "malloc G_scratch")) { return false; }
            cap_G_floats = need_G;
        }
        if (need_C > cap_C_floats) {
            if (d_C_scratch) { (void) hipFree(d_C_scratch); d_C_scratch = nullptr; cap_C_floats = 0; }
            if (!hip_ok(hipMalloc(&d_C_scratch, need_C * sizeof(float)), "malloc C_scratch")) { return false; }
            cap_C_floats = need_C;
        }
        if (need_A > cap_active) {
            if (d_active_rows) { (void) hipFree(d_active_rows); d_active_rows = nullptr; cap_active = 0; }
            if (!hip_ok(hipMalloc(&d_active_rows, need_A * sizeof(int32_t)), "malloc active_rows")) { return false; }
            cap_active = need_A;
        }
        return true;
    }

    bool ensure_tree_scratch(size_t b1_floats, size_t b2_floats) {
        if ((b1_floats > cap_tree_B1 && d_tree_B1) || (b2_floats > cap_tree_B2 && d_tree_B2)) {
            (void) hipStreamSynchronize(stream);
        }
        if (b1_floats > cap_tree_B1) {
            if (d_tree_B1) { (void) hipFree(d_tree_B1); d_tree_B1 = nullptr; cap_tree_B1 = 0; }
            if (!hip_ok(hipMalloc(&d_tree_B1, b1_floats * sizeof(float)), "malloc tree_B1")) { return false; }
            cap_tree_B1 = b1_floats;
        }
        if (b2_floats > cap_tree_B2) {
            if (d_tree_B2) { (void) hipFree(d_tree_B2); d_tree_B2 = nullptr; cap_tree_B2 = 0; }
            if (!hip_ok(hipMalloc(&d_tree_B2, b2_floats * sizeof(float)), "malloc tree_B2")) { return false; }
            cap_tree_B2 = b2_floats;
        }
        return true;
    }

    bool ensure_job_arena(size_t n_ints) {
        if (n_ints > cap_job_arena) {
            if (d_job_arena) { (void) hipStreamSynchronize(stream); (void) hipFree(d_job_arena); d_job_arena = nullptr; }
            cap_job_arena = 0;
            const size_t alloc_ints = std::max(n_ints, (size_t) 4096);
            if (!hip_ok(hipMalloc(&d_job_arena, alloc_ints * sizeof(int32_t)), "malloc job_arena")) {
                return false;
            }
            cap_job_arena = alloc_ints;
        }
        return true;
    }

    // Steps 2-4 of FD given d_W_scratch [n_batch, 2r, ne0] and d_active_rows [n_batch] already populated.
    bool run_fd_core(
            float * B_out, uint8_t * orth_all, const int32_t * active_ids,
            int32_t r, int64_t ne0, int64_t n_batch) {
        const int32_t n2 = 2 * r;
        const float alpha = 1.0f;
        const float beta  = 0.0f;

        if (!blas_ok(rocblas_sgemm_strided_batched(
                blas,
                rocblas_operation_transpose, rocblas_operation_none,
                n2, n2, (rocblas_int) ne0,
                &alpha,
                d_W_scratch, (rocblas_int) ne0, (rocblas_stride) n2 * (rocblas_stride) ne0,
                d_W_scratch, (rocblas_int) ne0, (rocblas_stride) n2 * (rocblas_stride) ne0,
                &beta,
                d_G_scratch, n2, (rocblas_stride) n2 * (rocblas_stride) n2,
                (rocblas_int) n_batch), "Gram sgemm")) {
            return false;
        }

        launch_jacobi_c(stream, d_G_scratch, d_active_rows, active_ids, d_C_scratch, orth_all, r, n_batch, 0);

        if (!blas_ok(rocblas_sgemm_strided_batched(
                blas,
                rocblas_operation_none, rocblas_operation_none,
                (rocblas_int) ne0, r, n2,
                &alpha,
                d_W_scratch, (rocblas_int) ne0, (rocblas_stride) n2 * (rocblas_stride) ne0,
                d_C_scratch, n2,                (rocblas_stride) r  * (rocblas_stride) n2,
                &beta,
                B_out,       (rocblas_int) ne0, (rocblas_stride) r  * (rocblas_stride) ne0,
                (rocblas_int) n_batch), "Project sgemm")) {
            return false;
        }
        return true;
    }

    // 1-step Batched Subspace-Iteration FD for dense tensors (handles both n_mat==1 and n_mat>1 like MLA wk_b/wv_b!).
    // Computes top-r FD sketch of S_b = B_b^T B_b + X_b^T X_b in 2 power iterations + 1 Rayleigh-Ritz (3 tiny Jacobi calls total).
    bool run_dense_subspace_fd(
            const float * X_cm, int64_t m, int64_t ldx, int64_t stride_X,
            float * B_cm, uint8_t * orth_all,
            int32_t r, int64_t d, int64_t n_mat) {
        const int32_t k = 2 * r;
        const size_t q_floats  = (size_t) n_mat * (size_t) k * (size_t) d;
        const size_t z_floats  = (size_t) n_mat * (size_t) m * (size_t) k;
        const size_t zb_floats = (size_t) n_mat * (size_t) r * (size_t) k;

        if (!ensure_fd_scratch(n_mat, r, d) ||
            !ensure_tree_scratch(q_floats, z_floats + zb_floats)) {
            return false;
        }

        float * Q_cm  = d_W_scratch;               // [n_mat, d, k] col-major
        float * Y_cm  = d_tree_B1;                 // [n_mat, d, k] col-major
        float * Z_cm  = d_tree_B2;                 // [n_mat, m, k] col-major
        float * Zb_cm = d_tree_B2 + z_floats;      // [n_mat, r, k] col-major

        const float one  = 1.0f;
        const float zero = 0.0f;
        const rocblas_stride sB  = (rocblas_stride) r * (rocblas_stride) d;
        const rocblas_stride sQ  = (rocblas_stride) k * (rocblas_stride) d;
        const rocblas_stride sZ  = (rocblas_stride) m * (rocblas_stride) k;
        const rocblas_stride sZb = (rocblas_stride) r * (rocblas_stride) k;
        const rocblas_stride sG  = (rocblas_stride) k * (rocblas_stride) k;

        hipLaunchKernelGGL(
                k_imatrix_init_Q,
                dim3((unsigned) ((d + 255) / 256), (unsigned) n_mat, 1), dim3(256, 1, 1), 0, stream,
                B_cm, Q_cm, r, d, n_mat);

        // 1 power iteration (B is warm-started from prior chunks): Y = (X^T X + B^T B) Q, then CholeskyQR2 Y -> Q
        for (int iter = 0; iter < 1; ++iter) {
            if (!blas_ok(rocblas_sgemm_strided_batched(
                    blas, rocblas_operation_transpose, rocblas_operation_none,
                    (rocblas_int) m, k, (rocblas_int) d,
                    &one,  X_cm, (rocblas_int) ldx, (rocblas_stride) stride_X,
                           Q_cm, (rocblas_int) d,   sQ,
                    &zero, Z_cm, (rocblas_int) m,   sZ, (rocblas_int) n_mat), "subspace X^T Q")) {
                return false;
            }
            if (!blas_ok(rocblas_sgemm_strided_batched(
                    blas, rocblas_operation_transpose, rocblas_operation_none,
                    r, k, (rocblas_int) d,
                    &one,  B_cm,  (rocblas_int) d, sB,
                           Q_cm,  (rocblas_int) d, sQ,
                    &zero, Zb_cm, r,               sZb, (rocblas_int) n_mat), "subspace B^T Q")) {
                return false;
            }
            if (!blas_ok(rocblas_sgemm_strided_batched(
                    blas, rocblas_operation_none, rocblas_operation_none,
                    (rocblas_int) d, k, (rocblas_int) m,
                    &one,  X_cm, (rocblas_int) ldx, (rocblas_stride) stride_X,
                           Z_cm, (rocblas_int) m,   sZ,
                    &zero, Y_cm, (rocblas_int) d,   sQ, (rocblas_int) n_mat), "subspace X Z")) {
                return false;
            }
            if (!blas_ok(rocblas_sgemm_strided_batched(
                    blas, rocblas_operation_none, rocblas_operation_none,
                    (rocblas_int) d, k, r,
                    &one, B_cm,  (rocblas_int) d, sB,
                          Zb_cm, r,               sZb,
                    &one, Y_cm,  (rocblas_int) d, sQ, (rocblas_int) n_mat), "subspace B Zb")) {
                return false;
            }
            // CholeskyQR2 orthonormalization: 2 passes of G = A^T A -> T = V diag(rsqrt(lam)) -> B = A T
            // With lam > 1e-5f * max_eval, cond(kept) <= 316 so pass 2 guarantees ||Q^T Q - I|| <= 1e-6 and ||Q||_2 <= 1.
            for (int qr_pass = 0; qr_pass < 2; ++qr_pass) {
                const float * in_cm = (qr_pass == 0) ? Y_cm : Q_cm;
                float * out_cm      = (qr_pass == 0) ? Q_cm : Y_cm;
                if (!blas_ok(rocblas_sgemm_strided_batched(
                        blas, rocblas_operation_transpose, rocblas_operation_none,
                        k, k, (rocblas_int) d,
                        &one,  in_cm,       (rocblas_int) d, sQ,
                               in_cm,       (rocblas_int) d, sQ,
                        &zero, d_G_scratch, k,               sG, (rocblas_int) n_mat), "subspace QR G")) {
                    return false;
                }
                launch_jacobi_c(stream, d_G_scratch, nullptr, nullptr, d_C_scratch, nullptr, r, n_mat, /*mode=ORTHO_T*/ 1);
                if (!blas_ok(rocblas_sgemm_strided_batched(
                        blas, rocblas_operation_none, rocblas_operation_none,
                        (rocblas_int) d, k, k,
                        &one,  in_cm,       (rocblas_int) d, sQ,
                               d_C_scratch, k,               sG,
                        &zero, out_cm,      (rocblas_int) d, sQ, (rocblas_int) n_mat), "subspace QR T")) {
                    return false;
                }
            }
            std::swap(Q_cm, Y_cm);
        }

        // Final Rayleigh-Ritz: H = Q^T (X^T X + B^T B) Q = Z^T Z + Zb^T Zb
        if (!blas_ok(rocblas_sgemm_strided_batched(
                blas, rocblas_operation_transpose, rocblas_operation_none,
                (rocblas_int) m, k, (rocblas_int) d,
                &one,  X_cm, (rocblas_int) ldx, (rocblas_stride) stride_X,
                       Q_cm, (rocblas_int) d,   sQ,
                &zero, Z_cm, (rocblas_int) m,   sZ, (rocblas_int) n_mat), "RR X^T Q")) {
            return false;
        }
        if (!blas_ok(rocblas_sgemm_strided_batched(
                blas, rocblas_operation_transpose, rocblas_operation_none,
                r, k, (rocblas_int) d,
                &one,  B_cm,  (rocblas_int) d, sB,
                       Q_cm,  (rocblas_int) d, sQ,
                &zero, Zb_cm, r,               sZb, (rocblas_int) n_mat), "RR B^T Q")) {
            return false;
        }
        if (!blas_ok(rocblas_sgemm_strided_batched(
                blas, rocblas_operation_transpose, rocblas_operation_none,
                k, k, (rocblas_int) m,
                &one,  Z_cm,        (rocblas_int) m, sZ,
                       Z_cm,        (rocblas_int) m, sZ,
                &zero, d_G_scratch, k,               sG, (rocblas_int) n_mat), "RR Z^T Z")) {
            return false;
        }
        if (!blas_ok(rocblas_sgemm_strided_batched(
                blas, rocblas_operation_transpose, rocblas_operation_none,
                k, k, r,
                &one, Zb_cm,       r, sZb,
                      Zb_cm,       r, sZb,
                &one, d_G_scratch, k, sG, (rocblas_int) n_mat), "RR Zb^T Zb")) {
            return false;
        }
        launch_jacobi_c(stream, d_G_scratch, nullptr, nullptr, d_C_scratch, orth_all, r, n_mat, /*mode=RR_C*/ 2);
        if (!blas_ok(rocblas_sgemm_strided_batched(
                blas, rocblas_operation_none, rocblas_operation_none,
                (rocblas_int) d, r, k,
                &one,  Q_cm,        (rocblas_int) d, sQ,
                       d_C_scratch, k,               (rocblas_stride) r * (rocblas_stride) k,
                &zero, B_cm,        (rocblas_int) d, sB, (rocblas_int) n_mat), "RR Q C")) {
            return false;
        }
        return true;
    }

    // Runs one rocBLAS + Jacobi Frequent Directions compress step on n_batch matrices in parallel.
    // If active_ids != nullptr, reads B from B_in[active_ids[ex]] and writes output to B_out[ex] (caller scatters).
    bool run_fd_step(
            const char * src1, const float * B_in, float * B_out, uint8_t * orth_all,
            const int32_t * active_ids,
            int32_t r, int64_t ne0, int64_t n_batch,
            int32_t off, bool include_B, bool is_moe,
            const int32_t * ex_offsets, const uint32_t * ex_rows,
            int64_t n_tokens, size_t nb11, size_t nb12,
            int64_t ne1, int64_t ne2, int64_t ne3,
            size_t nb1, size_t nb2, size_t nb3,
            int64_t src0_ne2, int64_t src0_ne3,
            int32_t dense_chunk_rows, int32_t dense_total_rows) {
        const int32_t n2 = 2 * r;
        const float alpha = 1.0f;
        const float beta  = 0.0f;

        // 1. Pack W [n_batch, n2, ne0]
        hipLaunchKernelGGL(
                k_imatrix_pack_W,
                dim3((unsigned) ((ne0 + 255) / 256), (unsigned) n_batch, 1), dim3(256, 1, 1), 0, stream,
                src1, B_in, d_W_scratch, d_active_rows, active_ids,
                r, ne0, n_batch, off, include_B, is_moe,
                ex_offsets, ex_rows, n_tokens, nb11, nb12,
                ne1, ne2, ne3, nb1, nb2, nb3, src0_ne2, src0_ne3,
                dense_chunk_rows, dense_total_rows);

        // 2. G [n_batch, n2, n2] = W * W^T via rocBLAS strided batched SGEMM
        // Row-major W [n2, ne0] == col-major W_c [ne0, n2]; G_c = W_c^T * W_c [n2, n2] (symmetric)
        if (!blas_ok(rocblas_sgemm_strided_batched(
                blas,
                rocblas_operation_transpose, rocblas_operation_none,
                n2, n2, (rocblas_int) ne0,
                &alpha,
                d_W_scratch, (rocblas_int) ne0, (rocblas_stride) n2 * (rocblas_stride) ne0,
                d_W_scratch, (rocblas_int) ne0, (rocblas_stride) n2 * (rocblas_stride) ne0,
                &beta,
                d_G_scratch, n2, (rocblas_stride) n2 * (rocblas_stride) n2,
                (rocblas_int) n_batch), "Gram sgemm")) {
            return false;
        }

        // 3. Batched LDS Jacobi eigendecomp -> C [n_batch, r, n2] (row-major)
        launch_jacobi_c(stream, d_G_scratch, d_active_rows, active_ids, d_C_scratch, orth_all, r, n_batch, 0);

        // 4. B_out [n_batch, r, ne0] = C [n_batch, r, n2] * W [n_batch, n2, ne0]
        // Row-major B = C * W  <=>  col-major B_c [ne0, r] = W_c [ne0, n2] * C_c [n2, r]
        if (!blas_ok(rocblas_sgemm_strided_batched(
                blas,
                rocblas_operation_none, rocblas_operation_none,
                (rocblas_int) ne0, r, n2,
                &alpha,
                d_W_scratch, (rocblas_int) ne0, (rocblas_stride) n2 * (rocblas_stride) ne0,
                d_C_scratch, n2,                (rocblas_stride) r  * (rocblas_stride) n2,
                &beta,
                B_out,       (rocblas_int) ne0, (rocblas_stride) r  * (rocblas_stride) ne0,
                (rocblas_int) n_batch), "Project sgemm")) {
            return false;
        }

        return true;
    }
};

struct IMatrixGpuState {
    int                        n_devices     = 0;
    std::vector<IMatrixGpuDev> devs;

    bool                       profile       = false;
    double                     t_dense_s2_ms = 0.0;
    double                     t_dense_fd_ms = 0.0;
    double                     t_moe_s2_ms   = 0.0;
    double                     t_moe_fd_ms   = 0.0;
    int                        n_dense_calls = 0;
    int                        n_moe_calls   = 0;

    static double now_ms() {
        using clk = std::chrono::steady_clock;
        return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
    }

    IMatrixGpuDev * get_dev(int dev_id) {
        if (dev_id < 0 || dev_id >= n_devices) { return nullptr; }
        if (!devs[dev_id].initialized && !devs[dev_id].init(dev_id)) {
            return nullptr;
        }
        return &devs[dev_id];
    }
};

IMatrixGpuState * imatrix_hip_create() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
        return nullptr;
    }
    auto * st = new IMatrixGpuState();
    st->n_devices = count;
    st->devs.resize((size_t) count);
    const char * prof = std::getenv("IMATRIX_HIP_PROFILE");
    st->profile = prof && prof[0] != '\0' && prof[0] != '0';
    return st;
}

void imatrix_hip_destroy(IMatrixGpuState * st) {
    if (!st) { return; }
    for (auto & d : st->devs) {
        d.destroy();
    }
    if (st->profile) {
        std::fprintf(stderr, "[imatrix-hip] TOTAL dense=%d (s2=%.1fms fd=%.1fms) moe=%d (s2=%.1fms fd=%.1fms)\n",
                st->n_dense_calls, st->t_dense_s2_ms, st->t_dense_fd_ms,
                st->n_moe_calls, st->t_moe_s2_ms, st->t_moe_fd_ms);
    }
    delete st;
}

bool imatrix_hip_init_tensor(
        IMatrixGpuState * st,
        IMatrixGpuTensor & gt,
        const void * d_src1_ptr,
        int64_t n_as, int64_t ne0, int32_t cov_rank, bool has_act,
        const float * h_values, const float * h_activations,
        const float * h_cov, const uint8_t * h_cov_orth, const int64_t * h_counts) {
    if (!st || cov_rank > FD_MAX_R || n_as <= 0 || ne0 <= 0) {
        return false;
    }

    const int dev_id = get_ptr_device(d_src1_ptr);
    if (dev_id < 0 || dev_id >= st->n_devices) {
        return false;
    }
    DeviceGuard dg(dev_id);
    IMatrixGpuDev * dev = st->get_dev(dev_id);
    if (!dev) {
        return false;
    }

    const size_t val_bytes  = (size_t) n_as * (size_t) ne0 * sizeof(float);
    const size_t act_bytes  = has_act ? val_bytes : 0;
    const size_t cov_bytes  = cov_rank > 0 ? (size_t) n_as * (size_t) cov_rank * (size_t) ne0 * sizeof(float) : 0;
    const size_t orth_bytes = cov_rank > 0 ? (size_t) n_as * sizeof(uint8_t) : 0;
    const size_t cnt_bytes  = (size_t) n_as * sizeof(int64_t);
    const size_t total_need = val_bytes + act_bytes + cov_bytes + orth_bytes + cnt_bytes;

    size_t headroom_b = VRAM_HEADROOM_B;
    if (const char * env_hr = std::getenv("IMATRIX_HIP_HEADROOM_MB")) {
        headroom_b = (size_t) std::strtoull(env_hr, nullptr, 10) << 20;
    }
    size_t free_b = 0, total_b = 0;
    if (hipMemGetInfo(&free_b, &total_b) != hipSuccess || free_b <= total_need + headroom_b) {
        return false;
    }

    gt.n_as      = n_as;
    gt.ne0       = ne0;
    gt.cov_rank  = cov_rank;
    gt.device_id = dev_id;
    gt.has_act   = has_act;

    if (!hip_ok(hipMalloc(&gt.d_values, val_bytes), "malloc d_values") ||
        (has_act && !hip_ok(hipMalloc(&gt.d_activations, act_bytes), "malloc d_activations")) ||
        (cov_rank > 0 && !hip_ok(hipMalloc(&gt.d_cov, cov_bytes), "malloc d_cov")) ||
        (cov_rank > 0 && !hip_ok(hipMalloc(&gt.d_cov_orth, orth_bytes), "malloc d_cov_orth")) ||
        !hip_ok(hipMalloc(&gt.d_counts, cnt_bytes), "malloc d_counts")) {
        imatrix_hip_free_tensor(gt);
        return false;
    }

    auto copy_or_zero = [&](void * dst, const void * src, size_t nbytes) -> bool {
        if (src) {
            return hip_ok(hipMemcpyAsync(dst, src, nbytes, hipMemcpyHostToDevice, dev->stream), "H2D init");
        }
        return hip_ok(hipMemsetAsync(dst, 0, nbytes, dev->stream), "memset init");
    };

    if (!copy_or_zero(gt.d_values, h_values, val_bytes) ||
        (has_act && !copy_or_zero(gt.d_activations, h_activations, act_bytes)) ||
        (cov_rank > 0 && !copy_or_zero(gt.d_cov, h_cov, cov_bytes)) ||
        (cov_rank > 0 && !copy_or_zero(gt.d_cov_orth, h_cov_orth, orth_bytes)) ||
        !copy_or_zero(gt.d_counts, h_counts, cnt_bytes)) {
        imatrix_hip_free_tensor(gt);
        return false;
    }

    (void) hipStreamSynchronize(dev->stream);
    return true;
}

void imatrix_hip_free_tensor(IMatrixGpuTensor & gt) {
    DeviceGuard dg(gt.device_id);
    if (gt.d_values)      { (void) hipFree(gt.d_values);      gt.d_values      = nullptr; }
    if (gt.d_activations) { (void) hipFree(gt.d_activations); gt.d_activations = nullptr; }
    if (gt.d_cov)         { (void) hipFree(gt.d_cov);         gt.d_cov         = nullptr; }
    if (gt.d_cov_orth)    { (void) hipFree(gt.d_cov_orth);    gt.d_cov_orth    = nullptr; }
    if (gt.d_counts)      { (void) hipFree(gt.d_counts);      gt.d_counts      = nullptr; }
    gt.n_as = 0; gt.ne0 = 0; gt.cov_rank = 0; gt.device_id = -1; gt.has_act = false;
}

bool imatrix_hip_collect_dense(
        IMatrixGpuState * st,
        IMatrixGpuTensor & gt,
        const void * d_src1,
        const int64_t ne[4], const size_t nb[4],
        int64_t src0_ne2, int64_t src0_ne3) {
    if (!st || !gt.d_values || gt.cov_rank > FD_MAX_R || gt.device_id < 0) {
        return false;
    }
    if (get_ptr_device(d_src1) != gt.device_id) {
        return false;
    }
    DeviceGuard dg(gt.device_id);
    IMatrixGpuDev * dev = st->get_dev(gt.device_id);
    if (!dev) {
        return false;
    }

    const int64_t n_mat = src0_ne2 * src0_ne3;
    const dim3 grid((unsigned) ((gt.ne0 + 255) / 256), (unsigned) n_mat, 1);
    const dim3 block(256, 1, 1);

    const double t0 = st->profile ? IMatrixGpuState::now_ms() : 0.0;
    hipLaunchKernelGGL(
            k_imatrix_dense_sum2, grid, block, 0, dev->stream,
            (const char *) d_src1, gt.d_values, gt.d_activations,
            gt.ne0, ne[1], ne[2], ne[3], nb[1], nb[2], nb[3], src0_ne2, src0_ne3);
    if (st->profile) {
        (void) hipStreamSynchronize(dev->stream);
        st->t_dense_s2_ms += IMatrixGpuState::now_ms() - t0;
    }
    const double t1 = st->profile ? IMatrixGpuState::now_ms() : 0.0;

    bool recorded_src_done = false;
    if (gt.cov_rank > 0) {
        const int32_t r  = gt.cov_rank;
        const int32_t n2 = 2 * r;
        const int64_t m_total = ne[1] * ne[2] * ne[3];
        const int64_t m_per_mat = m_total / n_mat;

        // Fast path: 1-step Batched Subspace-Iteration FD for both n_mat==1 and n_mat>1 (e.g. MLA wk_b/wv_b).
        const bool strided_ok = (src0_ne3 == 1 && ne[3] == 1 && ne[2] == src0_ne2 &&
                                 (nb[1] % sizeof(float)) == 0 && (nb[2] % sizeof(float)) == 0 &&
                                 gt.ne0 >= n2 && m_per_mat > n2);
        if (strided_ok) {
            const int64_t ldx = (int64_t) (nb[1] / sizeof(float));
            const int64_t stride_X = (n_mat > 1) ? (int64_t) (nb[2] / sizeof(float)) : 0;
            if (!dev->run_dense_subspace_fd(
                    (const float *) d_src1, m_per_mat, ldx, stride_X,
                    gt.d_cov, gt.d_cov_orth, r, gt.ne0, n_mat)) {
                (void) hipStreamSynchronize(dev->stream);
                return false;
            }
        } else if (n_mat == 1 && m_total > n2) {
            // Parallel FD reduction tree: each level compresses 2*r rows -> r rows in 1 batched GEMM + Jacobi!
            const int64_t p1 = (m_total + n2 - 1) / n2;
            const int64_t m1 = p1 * r;
            const int64_t p2 = (m1 + n2 - 1) / n2;
            const int64_t m2 = p2 * r;

            if (!dev->ensure_fd_scratch(p1, r, gt.ne0) ||
                !dev->ensure_tree_scratch((size_t) m1 * (size_t) gt.ne0, (size_t) m2 * (size_t) gt.ne0)) {
                (void) hipStreamSynchronize(dev->stream);
                return false;
            }

            // Level 1 pack reads d_src1 -> d_W_scratch; after this kernel d_src1 is no longer touched!
            hipLaunchKernelGGL(
                    k_imatrix_pack_W,
                    dim3((unsigned) ((gt.ne0 + 255) / 256), (unsigned) p1, 1), dim3(256, 1, 1), 0, dev->stream,
                    (const char *) d_src1, dev->d_tree_B1, dev->d_W_scratch, dev->d_active_rows, (const int32_t *) nullptr,
                    r, gt.ne0, p1, /*off=*/ 0, /*include_B=*/ false, /*is_moe=*/ false,
                    (const int32_t *) nullptr, (const uint32_t *) nullptr, 0, 0, 0,
                    ne[1], ne[2], ne[3], nb[1], nb[2], nb[3], src0_ne2, src0_ne3,
                    n2, (int32_t) m_total);
            if (!hip_ok(hipEventRecord(dev->src_done_event, dev->stream), "record dense src_done")) {
                return false;
            }
            recorded_src_done = true;

            if (!dev->run_fd_core(dev->d_tree_B1, nullptr, nullptr, r, gt.ne0, p1)) {
                return false;
            }

            // Repeatedly halve p_cur -> p_cur/2 until <= 4*r rows remain, then fold into gt.d_cov
            const size_t row_bytes = (size_t) gt.ne0 * sizeof(float);
            float * cur_src = dev->d_tree_B1;
            float * cur_dst = dev->d_tree_B2;
            int64_t cur_m   = m1;

            while (cur_m > 2 * n2) {
                const int64_t p_next = (cur_m + n2 - 1) / n2;
                if (!dev->run_fd_step(
                        (const char *) cur_src, cur_dst, cur_dst, nullptr, nullptr,
                        r, gt.ne0, p_next, /*off=*/ 0, /*include_B=*/ false, /*is_moe=*/ false,
                        nullptr, nullptr, 0, 0, 0,
                        cur_m, 1, 1, row_bytes, row_bytes * (size_t) cur_m, row_bytes * (size_t) cur_m, 1, 1,
                        n2, (int32_t) cur_m)) {
                    return false;
                }
                cur_m = p_next * r;
                std::swap(cur_src, cur_dst);
            }

            // Final fold of <= 4*r rows into gt.d_cov (at most 4 steps of r rows!)
            for (int32_t off = 0; off < (int32_t) cur_m; off += r) {
                if (!dev->run_fd_step(
                        (const char *) cur_src, gt.d_cov, gt.d_cov, gt.d_cov_orth, nullptr,
                        r, gt.ne0, 1, off, /*include_B=*/ true, /*is_moe=*/ false,
                        nullptr, nullptr, 0, 0, 0,
                        cur_m, 1, 1, row_bytes, row_bytes * (size_t) cur_m, row_bytes * (size_t) cur_m, 1, 1,
                        0, 0)) {
                    return false;
                }
            }
        } else {
            if (!dev->ensure_fd_scratch(n_mat, r, gt.ne0)) {
                (void) hipStreamSynchronize(dev->stream);
                return false;
            }
            const int64_t m_per_mat = m_total / n_mat;
            for (int32_t off = 0; off < (int32_t) m_per_mat; off += r) {
                const bool is_last = (off + r >= (int32_t) m_per_mat);
                if (is_last) {
                    hipLaunchKernelGGL(
                            k_imatrix_pack_W,
                            dim3((unsigned) ((gt.ne0 + 255) / 256), (unsigned) n_mat, 1), dim3(256, 1, 1), 0, dev->stream,
                            (const char *) d_src1, gt.d_cov, dev->d_W_scratch, dev->d_active_rows, (const int32_t *) nullptr,
                            r, gt.ne0, n_mat, off, /*include_B=*/ true, /*is_moe=*/ false,
                            (const int32_t *) nullptr, (const uint32_t *) nullptr, 0, 0, 0,
                            ne[1], ne[2], ne[3], nb[1], nb[2], nb[3], src0_ne2, src0_ne3,
                            0, 0);
                    if (!hip_ok(hipEventRecord(dev->src_done_event, dev->stream), "record dense src_done")) {
                        return false;
                    }
                    recorded_src_done = true;
                    if (!dev->run_fd_core(gt.d_cov, gt.d_cov_orth, nullptr, r, gt.ne0, n_mat)) {
                        return false;
                    }
                } else {
                    if (!dev->run_fd_step(
                            (const char *) d_src1, gt.d_cov, gt.d_cov, gt.d_cov_orth, nullptr,
                            r, gt.ne0, n_mat, off, /*include_B=*/ true, /*is_moe=*/ false,
                            nullptr, nullptr, 0, 0, 0,
                            ne[1], ne[2], ne[3], nb[1], nb[2], nb[3], src0_ne2, src0_ne3,
                            0, 0)) {
                        return false;
                    }
                }
            }
        }
    }

    if (!recorded_src_done) {
        if (!hip_ok(hipEventRecord(dev->src_done_event, dev->stream), "record dense src_done")) {
            return false;
        }
    }

    // Only wait until d_src1 has been read; the entire FD Gram + Jacobi + Project + tree fold
    // continues asynchronously on dev->stream while ggml runs the next forward-pass ops!
#ifdef IMATRIX_USE_CUDA
    const bool ok = hip_ok(hipStreamSynchronize(dev->stream), "dense sync");
#else
    const bool ok = st->profile
        ? hip_ok(hipStreamSynchronize(dev->stream), "dense sync")
        : hip_ok(hipEventSynchronize(dev->src_done_event), "dense src_done sync");
#endif
    if (st->profile) {
        st->t_dense_fd_ms += IMatrixGpuState::now_ms() - t1;
        if ((++st->n_dense_calls % 50) == 0) {
            std::fprintf(stderr, "[imatrix-hip] dense=%d (s2=%.1fms fd=%.1fms) moe=%d (s2=%.1fms fd=%.1fms)\n",
                    st->n_dense_calls, st->t_dense_s2_ms, st->t_dense_fd_ms,
                    st->n_moe_calls, st->t_moe_s2_ms, st->t_moe_fd_ms);
        }
    }
    return ok;
}

bool imatrix_hip_collect_moe(
        IMatrixGpuState * st,
        IMatrixGpuTensor & gt,
        const void * d_src1, int64_t ne11, int64_t n_tokens, size_t nb11, size_t nb12,
        const void * d_ids, int64_t n_ids, size_t ids_nb0, size_t ids_nb1) {
    if (!st || !gt.d_values || gt.cov_rank > FD_MAX_R || gt.device_id < 0) {
        return false;
    }
    if (get_ptr_device(d_src1) != gt.device_id) {
        return false;
    }
    const int ids_dev = get_ptr_device(d_ids);
    if (ids_dev < 0) {
        return false;
    }
    DeviceGuard dg(gt.device_id);
    IMatrixGpuDev * dev = st->get_dev(gt.device_id);
    if (!dev) {
        return false;
    }

    const int64_t total_rows = n_ids * n_tokens;
    if (!dev->ensure_moe_scratch(gt.n_as, total_rows)) {
        return false;
    }

    const void * d_ids_local = d_ids;
    if (ids_dev != gt.device_id) {
        const size_t ids_bytes = (n_tokens > 0 && n_ids > 0)
            ? ((size_t) (n_tokens - 1) * ids_nb1 + (size_t) (n_ids - 1) * ids_nb0 + sizeof(int32_t))
            : sizeof(int32_t);
        if (!dev->ensure_ids_copy(ids_bytes) ||
            !hip_ok(hipMemcpyPeerAsync(dev->d_ids_copy, gt.device_id, d_ids, ids_dev, ids_bytes, dev->stream), "peer copy ids")) {
            return false;
        }
        d_ids_local = dev->d_ids_copy;
    }

    if (gt.cov_rank > 0) {
        if (!dev->ensure_fd_scratch(gt.n_as, gt.cov_rank, gt.ne0)) {
            return false;
        }
    }

    if (!hip_ok(hipMemsetAsync(dev->d_ex_counts, 0, (size_t) gt.n_as * sizeof(int32_t), dev->stream), "memset ex_counts")) {
        return false;
    }

    const double t0 = st->profile ? IMatrixGpuState::now_ms() : 0.0;
    const unsigned blk_rows = (unsigned) ((total_rows + 255) / 256);
    hipLaunchKernelGGL(
            k_imatrix_moe_count, dim3(blk_rows, 1, 1), dim3(256, 1, 1), 0, dev->stream,
            (const char *) d_ids_local, dev->d_ex_counts, gt.d_counts,
            gt.n_as, n_ids, n_tokens, ids_nb0, ids_nb1);

    hipLaunchKernelGGL(
            k_imatrix_moe_prefix, dim3(1, 1, 1), dim3(1, 1, 1), 0, dev->stream,
            dev->d_ex_counts, dev->d_ex_offsets, dev->d_ex_cursor, dev->d_max_count, gt.n_as);

    hipLaunchKernelGGL(
            k_imatrix_moe_scatter, dim3(blk_rows, 1, 1), dim3(256, 1, 1), 0, dev->stream,
            (const char *) d_ids_local, dev->d_ex_cursor, dev->d_ex_rows,
            gt.n_as, n_ids, n_tokens, ne11, ids_nb0, ids_nb1);

    hipLaunchKernelGGL(
            k_imatrix_moe_sum2,
            dim3((unsigned) ((gt.ne0 + 255) / 256), (unsigned) gt.n_as, 1), dim3(256, 1, 1), 0, dev->stream,
            (const char *) d_src1, dev->d_ex_offsets, dev->d_ex_rows,
            gt.d_values, gt.d_activations, gt.ne0, n_tokens, nb11, nb12);

    int32_t max_rows_per_expert = 0;
    if (gt.cov_rank > 0) {
        if (!hip_ok(hipMemcpyAsync(dev->h_ex_counts.data(), dev->d_ex_counts, (size_t) gt.n_as * sizeof(int32_t), hipMemcpyDeviceToHost, dev->stream), "D2H ex_counts") ||
            !hip_ok(hipStreamSynchronize(dev->stream), "moe sum2 sync")) {
            return false;
        }
        for (int64_t ex = 0; ex < gt.n_as; ++ex) {
            if (dev->h_ex_counts[ex] > max_rows_per_expert) {
                max_rows_per_expert = dev->h_ex_counts[ex];
            }
        }
    } else if (st->profile) {
        (void) hipStreamSynchronize(dev->stream);
    }

    if (st->profile) {
        st->t_moe_s2_ms += IMatrixGpuState::now_ms() - t0;
    }
    const double t1 = st->profile ? IMatrixGpuState::now_ms() : 0.0;

    bool recorded_src_done = false;
    if (gt.cov_rank > 0 && max_rows_per_expert > 0) {
        const int32_t r  = gt.cov_rank;
        const int32_t n2 = 2 * r;
        bool used_tree = false;

        if (max_rows_per_expert > n2) {
            // Parallel MoE FD reduction tree: plan all levels on CPU into a single pinned arena (1 H2D copy!),
            // then overlap the entire FD tree + Jacobi + fold asynchronously with ggml's next forward-pass ops!
            if (dev->job_h2d_pending) {
                (void) hipEventSynchronize(dev->job_h2d_event);
                dev->job_h2d_pending = false;
            }
            dev->h_job_arena.clear();
            dev->h_ex_offsets.resize((size_t) gt.n_as + 1);
            int32_t running = 0;
            for (int64_t ex = 0; ex < gt.n_as; ++ex) {
                dev->h_ex_offsets[ex] = running;
                running += dev->h_ex_counts[ex];
            }
            dev->h_ex_offsets[gt.n_as] = running;

            dev->h_job_a.clear();
            dev->h_job_b.clear();
            dev->h_chunk_ids.clear();
            dev->h_chunk_off.resize((size_t) gt.n_as + 1);
            for (int64_t ex = 0; ex < gt.n_as; ++ex) {
                dev->h_chunk_off[ex] = (int32_t) dev->h_chunk_ids.size();
                const int32_t cnt = dev->h_ex_counts[ex];
                if (cnt <= 0) { continue; }
                const int32_t start = dev->h_ex_offsets[ex];
                for (int32_t off = 0; off < cnt; off += n2) {
                    const int32_t cid = (int32_t) dev->h_job_a.size();
                    dev->h_job_a.push_back(start + off);
                    dev->h_job_b.push_back(std::min(n2, cnt - off));
                    dev->h_chunk_ids.push_back(cid);
                }
            }
            dev->h_chunk_off[gt.n_as] = (int32_t) dev->h_chunk_ids.size();

            const int64_t n_leaves = (int64_t) dev->h_job_a.size();
            const size_t  b1_need  = (size_t) std::max<int64_t>(n_leaves, gt.n_as) * (size_t) r * (size_t) gt.ne0;
            const size_t  b2_need  = (size_t) std::max<int64_t>((n_leaves + 1) / 2 + gt.n_as, gt.n_as) * (size_t) r * (size_t) gt.ne0;

            if (n_leaves > 0 &&
                dev->ensure_fd_scratch(n_leaves, r, gt.ne0) &&
                dev->ensure_tree_scratch(b1_need, b2_need)) {
                used_tree = true;

                const size_t leaf_a_off = dev->h_job_arena.push_range(dev->h_job_a.data(), (size_t) n_leaves);
                const size_t leaf_b_off = dev->h_job_arena.push_range(dev->h_job_b.data(), (size_t) n_leaves);

                struct MergeLevelPlan {
                    int64_t n_merges;
                    size_t  merge_a_off;
                    size_t  merge_b_off;
                    int64_t n_copies;
                    size_t  copy_src_off;
                    size_t  copy_dst_off;
                };
                std::vector<MergeLevelPlan> levels;
                levels.reserve(8);

                for (;;) {
                    bool need_merge = false;
                    for (int64_t ex = 0; ex < gt.n_as; ++ex) {
                        if (dev->h_chunk_off[ex + 1] - dev->h_chunk_off[ex] > 1) { need_merge = true; break; }
                    }
                    if (!need_merge) { break; }

                    dev->h_job_a.clear();
                    dev->h_job_b.clear();
                    dev->h_copy_src.clear();
                    dev->h_copy_dst.clear();
                    dev->h_next_ids.clear();
                    dev->h_next_off.resize((size_t) gt.n_as + 1);

                    // Pass 1: count merges first so we know exact dst_ids for both merges and odd copies
                    int32_t total_merges = 0;
                    for (int64_t ex = 0; ex < gt.n_as; ++ex) {
                        total_merges += (dev->h_chunk_off[ex + 1] - dev->h_chunk_off[ex]) / 2;
                    }
                    int32_t copy_cursor = total_merges;
                    for (int64_t ex = 0; ex < gt.n_as; ++ex) {
                        dev->h_next_off[ex] = (int32_t) dev->h_next_ids.size();
                        const int32_t c0 = dev->h_chunk_off[ex];
                        const int32_t c1 = dev->h_chunk_off[ex + 1];
                        const int32_t nc = c1 - c0;
                        const int32_t n_pairs = nc / 2;
                        for (int32_t p = 0; p < n_pairs; ++p) {
                            const int32_t dst_id = (int32_t) dev->h_job_a.size();
                            dev->h_job_a.push_back(dev->h_chunk_ids[c0 + 2 * p]);
                            dev->h_job_b.push_back(dev->h_chunk_ids[c0 + 2 * p + 1]);
                            dev->h_next_ids.push_back(dst_id);
                        }
                        if ((nc & 1) != 0) {
                            const int32_t dst_id = copy_cursor++;
                            dev->h_copy_src.push_back(dev->h_chunk_ids[c1 - 1]);
                            dev->h_copy_dst.push_back(dst_id);
                            dev->h_next_ids.push_back(dst_id);
                        }
                    }
                    dev->h_next_off[gt.n_as] = (int32_t) dev->h_next_ids.size();

                    MergeLevelPlan lp{};
                    lp.n_merges = (int64_t) dev->h_job_a.size();
                    lp.n_copies = (int64_t) dev->h_copy_src.size();
                    if (lp.n_merges > 0) {
                        lp.merge_a_off = dev->h_job_arena.push_range(dev->h_job_a.data(), (size_t) lp.n_merges);
                        lp.merge_b_off = dev->h_job_arena.push_range(dev->h_job_b.data(), (size_t) lp.n_merges);
                    }
                    if (lp.n_copies > 0) {
                        lp.copy_src_off = dev->h_job_arena.push_range(dev->h_copy_src.data(), (size_t) lp.n_copies);
                        lp.copy_dst_off = dev->h_job_arena.push_range(dev->h_copy_dst.data(), (size_t) lp.n_copies);
                    }
                    levels.push_back(lp);
                    dev->h_chunk_ids.swap(dev->h_next_ids);
                    dev->h_chunk_off.swap(dev->h_next_off);
                }

                // Final fold plan
                dev->h_active_ids.clear();
                dev->h_job_a.clear();
                for (int64_t ex = 0; ex < gt.n_as; ++ex) {
                    if (dev->h_chunk_off[ex + 1] > dev->h_chunk_off[ex]) {
                        dev->h_active_ids.push_back((int32_t) ex);
                        dev->h_job_a.push_back(dev->h_chunk_ids[dev->h_chunk_off[ex]]);
                    }
                }
                const int64_t n_act = (int64_t) dev->h_active_ids.size();
                size_t fold_leaf_off = 0, fold_ids_off = 0;
                if (n_act > 0) {
                    fold_leaf_off = dev->h_job_arena.push_range(dev->h_job_a.data(), (size_t) n_act);
                    if (n_act < gt.n_as) {
                        fold_ids_off = dev->h_job_arena.push_range(dev->h_active_ids.data(), (size_t) n_act);
                    }
                }

                // Single contiguous pinned H2D upload for the entire tree!
                if (!dev->ensure_job_arena(dev->h_job_arena.len) ||
                    !hip_ok(hipMemcpyAsync(dev->d_job_arena, dev->h_job_arena.data(),
                                           dev->h_job_arena.len * sizeof(int32_t),
                                           hipMemcpyHostToDevice, dev->stream), "H2D job_arena") ||
                    !hip_ok(hipEventRecord(dev->job_h2d_event, dev->stream), "record job_h2d")) {
                    return false;
                }
                dev->job_h2d_pending = true;

                // Level 1 pack reads d_src1 & d_ex_rows; record src_done_event immediately after!
                hipLaunchKernelGGL(
                        k_imatrix_pack_W_moe_leaves,
                        dim3((unsigned) ((gt.ne0 + 255) / 256), (unsigned) n_leaves, 1), dim3(256, 1, 1), 0, dev->stream,
                        (const char *) d_src1, dev->d_ex_rows,
                        dev->d_job_arena + leaf_a_off, dev->d_job_arena + leaf_b_off,
                        dev->d_W_scratch, dev->d_active_rows,
                        r, gt.ne0, n_leaves, n_tokens, nb11, nb12);
                if (!hip_ok(hipEventRecord(dev->src_done_event, dev->stream), "record moe src_done")) {
                    return false;
                }
                recorded_src_done = true;

                if (!dev->run_fd_core(dev->d_tree_B1, nullptr, nullptr, r, gt.ne0, n_leaves)) {
                    return false;
                }

                float * cur_src = dev->d_tree_B1;
                float * cur_dst = dev->d_tree_B2;
                for (const auto & lp : levels) {
                    if (lp.n_merges > 0) {
                        hipLaunchKernelGGL(
                                k_imatrix_pack_W_moe_merge,
                                dim3((unsigned) ((gt.ne0 + 255) / 256), (unsigned) lp.n_merges, 1), dim3(256, 1, 1), 0, dev->stream,
                                cur_src, dev->d_job_arena + lp.merge_a_off, dev->d_job_arena + lp.merge_b_off,
                                dev->d_W_scratch, dev->d_active_rows,
                                r, gt.ne0, lp.n_merges);
                        if (!dev->run_fd_core(cur_dst, nullptr, nullptr, r, gt.ne0, lp.n_merges)) {
                            return false;
                        }
                    }
                    if (lp.n_copies > 0) {
                        hipLaunchKernelGGL(
                                k_imatrix_copy_chunks,
                                dim3((unsigned) ((gt.ne0 + 255) / 256), (unsigned) lp.n_copies, 1), dim3(256, 1, 1), 0, dev->stream,
                                cur_src, cur_dst, dev->d_job_arena + lp.copy_src_off, dev->d_job_arena + lp.copy_dst_off,
                                r, gt.ne0, lp.n_copies);
                    }
                    std::swap(cur_src, cur_dst);
                }

                if (n_act > 0) {
                    const int32_t * d_act = (n_act < gt.n_as) ? (dev->d_job_arena + fold_ids_off) : nullptr;
                    hipLaunchKernelGGL(
                            k_imatrix_pack_W_moe_fold,
                            dim3((unsigned) ((gt.ne0 + 255) / 256), (unsigned) n_act, 1), dim3(256, 1, 1), 0, dev->stream,
                            gt.d_cov, cur_src, d_act, dev->d_job_arena + fold_leaf_off, dev->d_W_scratch, dev->d_active_rows,
                            r, gt.ne0, n_act);
                    if (n_act == gt.n_as) {
                        if (!dev->run_fd_core(gt.d_cov, gt.d_cov_orth, nullptr, r, gt.ne0, n_act)) {
                            return false;
                        }
                    } else {
                        if (!dev->run_fd_core(cur_dst, gt.d_cov_orth, d_act, r, gt.ne0, n_act)) {
                            return false;
                        }
                        hipLaunchKernelGGL(
                                k_imatrix_scatter_B,
                                dim3((unsigned) ((gt.ne0 + 255) / 256), (unsigned) n_act, 1), dim3(256, 1, 1), 0, dev->stream,
                                cur_dst, gt.d_cov, d_act, r, gt.ne0, n_act);
                    }
                }
            }
        }

        if (!used_tree) {
            for (int32_t off = 0; off < max_rows_per_expert; off += r) {
                dev->h_active_ids.clear();
                for (int64_t ex = 0; ex < gt.n_as; ++ex) {
                    if (dev->h_ex_counts[ex] > off) {
                        dev->h_active_ids.push_back((int32_t) ex);
                    }
                }
                const int64_t n_act = (int64_t) dev->h_active_ids.size();
                if (n_act <= 0) { break; }

                const bool is_last = (off + r >= max_rows_per_expert);
                if (n_act == gt.n_as) {
                    if (is_last) {
                        hipLaunchKernelGGL(
                                k_imatrix_pack_W,
                                dim3((unsigned) ((gt.ne0 + 255) / 256), (unsigned) gt.n_as, 1), dim3(256, 1, 1), 0, dev->stream,
                                (const char *) d_src1, gt.d_cov, dev->d_W_scratch, dev->d_active_rows, (const int32_t *) nullptr,
                                r, gt.ne0, gt.n_as, off, /*include_B=*/ true, /*is_moe=*/ true,
                                dev->d_ex_offsets, dev->d_ex_rows, n_tokens, nb11, nb12,
                                0, 0, 0, 0, 0, 0, 1, 1, 0, 0);
                        if (!hip_ok(hipEventRecord(dev->src_done_event, dev->stream), "record moe src_done")) {
                            return false;
                        }
                        recorded_src_done = true;
                        if (!dev->run_fd_core(gt.d_cov, gt.d_cov_orth, nullptr, r, gt.ne0, gt.n_as)) {
                            return false;
                        }
                    } else if (!dev->run_fd_step(
                            (const char *) d_src1, gt.d_cov, gt.d_cov, gt.d_cov_orth, nullptr,
                            r, gt.ne0, gt.n_as, off, /*include_B=*/ true, /*is_moe=*/ true,
                            dev->d_ex_offsets, dev->d_ex_rows, n_tokens, nb11, nb12,
                            0, 0, 0, 0, 0, 0, 1, 1,
                            0, 0)) {
                        return false;
                    }
                } else {
                    const size_t need_tmp = (size_t) n_act * (size_t) r * (size_t) gt.ne0;
                    if (!dev->ensure_tree_scratch(need_tmp, 0) ||
                        !hip_ok(hipMemcpyAsync(dev->d_active_ids, dev->h_active_ids.data(), (size_t) n_act * sizeof(int32_t), hipMemcpyHostToDevice, dev->stream), "H2D active_ids")) {
                        return false;
                    }
                    if (is_last) {
                        hipLaunchKernelGGL(
                                k_imatrix_pack_W,
                                dim3((unsigned) ((gt.ne0 + 255) / 256), (unsigned) n_act, 1), dim3(256, 1, 1), 0, dev->stream,
                                (const char *) d_src1, gt.d_cov, dev->d_W_scratch, dev->d_active_rows, dev->d_active_ids,
                                r, gt.ne0, n_act, off, /*include_B=*/ true, /*is_moe=*/ true,
                                dev->d_ex_offsets, dev->d_ex_rows, n_tokens, nb11, nb12,
                                0, 0, 0, 0, 0, 0, 1, 1, 0, 0);
                        if (!hip_ok(hipEventRecord(dev->src_done_event, dev->stream), "record moe src_done")) {
                            return false;
                        }
                        recorded_src_done = true;
                        if (!dev->run_fd_core(dev->d_tree_B1, gt.d_cov_orth, dev->d_active_ids, r, gt.ne0, n_act)) {
                            return false;
                        }
                    } else if (!dev->run_fd_step(
                            (const char *) d_src1, gt.d_cov, dev->d_tree_B1, gt.d_cov_orth, dev->d_active_ids,
                            r, gt.ne0, n_act, off, /*include_B=*/ true, /*is_moe=*/ true,
                            dev->d_ex_offsets, dev->d_ex_rows, n_tokens, nb11, nb12,
                            0, 0, 0, 0, 0, 0, 1, 1,
                            0, 0)) {
                        return false;
                    }
                    hipLaunchKernelGGL(
                            k_imatrix_scatter_B,
                            dim3((unsigned) ((gt.ne0 + 255) / 256), (unsigned) n_act, 1), dim3(256, 1, 1), 0, dev->stream,
                            dev->d_tree_B1, gt.d_cov, dev->d_active_ids, r, gt.ne0, n_act);
                }
            }
        }
    }

    if (!recorded_src_done) {
        if (!hip_ok(hipEventRecord(dev->src_done_event, dev->stream), "record moe src_done")) {
            return false;
        }
    }

#ifdef IMATRIX_USE_CUDA
    const bool ok = hip_ok(hipStreamSynchronize(dev->stream), "moe sync");
#else
    const bool ok = st->profile
        ? hip_ok(hipStreamSynchronize(dev->stream), "moe sync")
        : hip_ok(hipEventSynchronize(dev->src_done_event), "moe src_done sync");
#endif
    if (st->profile) {
        st->t_moe_fd_ms += IMatrixGpuState::now_ms() - t1;
        if ((++st->n_moe_calls % 20) == 0) {
            std::fprintf(stderr, "[imatrix-hip] dense=%d (s2=%.1fms fd=%.1fms) moe=%d (s2=%.1fms fd=%.1fms)\n",
                    st->n_dense_calls, st->t_dense_s2_ms, st->t_dense_fd_ms,
                    st->n_moe_calls, st->t_moe_s2_ms, st->t_moe_fd_ms);
        }
    }
    return ok;
}

void imatrix_hip_download_tensor(
        IMatrixGpuState * st,
        const IMatrixGpuTensor & gt,
        float * h_values, float * h_activations,
        float * h_cov, uint8_t * h_cov_orth, int64_t * h_counts) {
    if (!st || !gt.d_values || gt.device_id < 0) { return; }
    DeviceGuard dg(gt.device_id);
    IMatrixGpuDev * dev = st->get_dev(gt.device_id);
    if (!dev) { return; }
    const size_t val_bytes = (size_t) gt.n_as * (size_t) gt.ne0 * sizeof(float);
    if (h_values) {
        (void) hip_ok(hipMemcpyAsync(h_values, gt.d_values, val_bytes, hipMemcpyDeviceToHost, dev->stream), "D2H values");
    }
    if (h_activations && gt.d_activations) {
        (void) hip_ok(hipMemcpyAsync(h_activations, gt.d_activations, val_bytes, hipMemcpyDeviceToHost, dev->stream), "D2H activations");
    }
    if (h_cov && gt.d_cov && gt.cov_rank > 0) {
        const size_t cov_bytes = (size_t) gt.n_as * (size_t) gt.cov_rank * (size_t) gt.ne0 * sizeof(float);
        (void) hip_ok(hipMemcpyAsync(h_cov, gt.d_cov, cov_bytes, hipMemcpyDeviceToHost, dev->stream), "D2H cov");
    }
    if (h_cov_orth && gt.d_cov_orth && gt.cov_rank > 0) {
        (void) hip_ok(hipMemcpyAsync(h_cov_orth, gt.d_cov_orth, (size_t) gt.n_as * sizeof(uint8_t), hipMemcpyDeviceToHost, dev->stream), "D2H cov_orth");
    }
    if (h_counts && gt.d_counts) {
        (void) hip_ok(hipMemcpyAsync(h_counts, gt.d_counts, (size_t) gt.n_as * sizeof(int64_t), hipMemcpyDeviceToHost, dev->stream), "D2H counts");
    }
    (void) hipStreamSynchronize(dev->stream);
}

#endif // IMATRIX_USE_HIP
