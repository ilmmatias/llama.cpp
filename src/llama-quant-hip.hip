#include "llama-quant-hip.h"

#ifdef LLAMA_QUANT_USE_HIP

#ifdef LLAMA_QUANT_USE_CUDA
#include <cuda_runtime.h>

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
#define hipMalloc                 cudaMalloc
#define hipFree                   cudaFree
#define hipMemcpyAsync            cudaMemcpyAsync
#define hipStreamCreateWithFlags  cudaStreamCreateWithFlags
#define hipStreamDestroy          cudaStreamDestroy
#define hipStreamSynchronize      cudaStreamSynchronize
#define hipLaunchKernelGGL(fn, grid, block, shmem, stream, ...) \
    fn<<<grid, block, shmem, stream>>>(__VA_ARGS__)
#else
#include <hip/hip_runtime.h>
#endif

extern "C" bool ggml_znq_get_spec(
        enum ggml_type type, int * group, int * bits, int * sbits, const int8_t ** values);
extern "C" int ggml_znq_get_scale_mode(void);

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace {

constexpr int ZNQ_QK            = 32;
constexpr int ZNQ_MAX_RANK      = 64;
constexpr int ZNQ_ROWS_PER_BLK  = 8;
constexpr int ZNQ_BLOCK_THREADS = 32 * ZNQ_ROWS_PER_BLK; // 256 threads = 8 independent 32-lane rows sharing 10 KB LDS!

static inline bool hip_ok(hipError_t err, const char * what) {
    if (err != hipSuccess) {
        std::fprintf(stderr, "llama-quant-hip: %s failed: %s\n", what, hipGetErrorString(err));
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Host helpers (exact replicas of ggml-quants.c for per-expert Woodbury precomp)
// ---------------------------------------------------------------------------
static void znq_local_init_host(int nbooks, int nlevels, const int8_t * values, int8_t * nearest) {
    std::memset(nearest, 0, 512 * 16);
    for (int book = 0; book < nbooks; ++book) {
        int code = 0;
        for (int i = 0; i < 512; ++i) {
            while (code < nlevels - 1 && i - 256 >= values[nlevels * book + code] + values[nlevels * book + code + 1]) {
                ++code;
            }
            nearest[16 * i + book] = values[nlevels * book + code];
        }
    }
}

static void znq_spd_invert_host(int n, const double * A, double * invA, double * L) {
    if (n == 1) {
        invA[0] = A[0] > 1e-18 ? 1.0 / A[0] : 1.0;
        return;
    }

    std::memset(L, 0, (size_t) n * (size_t) n * sizeof(double));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = A[i * n + j];
            for (int k = 0; k < j; ++k) {
                sum -= L[i * n + k] * L[j * n + k];
            }
            if (i == j) {
                L[i * n + j] = std::sqrt(sum > 1e-18 ? sum : 1e-18);
            } else {
                L[i * n + j] = sum / L[j * n + j];
            }
        }
    }

    double col[ZNQ_MAX_RANK];
    for (int c = 0; c < n; ++c) {
        for (int i = 0; i < n; ++i) {
            double sum = (i == c) ? 1.0 : 0.0;
            for (int k = 0; k < i; ++k) {
                sum -= L[i * n + k] * col[k];
            }
            col[i] = sum / L[i * n + i];
        }
        for (int i = n - 1; i >= 0; --i) {
            double sum = col[i];
            for (int k = i + 1; k < n; ++k) {
                sum -= L[k * n + i] * invA[k * n + c];
            }
            invA[i * n + c] = sum / L[i * n + i];
        }
    }
}

// ---------------------------------------------------------------------------
// Device helpers (width-32 shuffles: identical semantics on Wave32 & Wave64)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float shfl_xor32(float v, int mask) {
#ifdef LLAMA_QUANT_USE_CUDA
    return __shfl_xor_sync(0xffffffffu, v, mask, 32);
#else
    return __shfl_xor(v, mask, 32);
#endif
}

__device__ __forceinline__ float shfl32(float v, int src_lane) {
#ifdef LLAMA_QUANT_USE_CUDA
    return __shfl_sync(0xffffffffu, v, src_lane, 32);
#else
    return __shfl(v, src_lane, 32);
#endif
}

__device__ __forceinline__ int shfl32_i(int v, int src_lane) {
#ifdef LLAMA_QUANT_USE_CUDA
    return __shfl_sync(0xffffffffu, v, src_lane, 32);
#else
    return __shfl(v, src_lane, 32);
#endif
}

__device__ __forceinline__ float warp32_sum(float v) {
    v += shfl_xor32(v, 16);
    v += shfl_xor32(v, 8);
    v += shfl_xor32(v, 4);
    v += shfl_xor32(v, 2);
    v += shfl_xor32(v, 1);
    return shfl32(v, 0);
}

__device__ __forceinline__ float warp32_max(float v) {
    v = fmaxf(v, shfl_xor32(v, 16));
    v = fmaxf(v, shfl_xor32(v, 8));
    v = fmaxf(v, shfl_xor32(v, 4));
    v = fmaxf(v, shfl_xor32(v, 2));
    v = fmaxf(v, shfl_xor32(v, 1));
    return shfl32(v, 0);
}

__device__ __forceinline__ float znq_ufp8_to_fp32_dev(uint8_t code) {
    const uint32_t e = code >> 3;
    const uint32_t m = code & 7u;
    if (e == 0) {
        return (float) m * (1.0f / 131072.0f);
    }
    const uint32_t bits = ((e + 112u) << 23) | (m << 20);
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint8_t znq_fp32_to_ufp8_dev(float x) {
    if (!(x > 0.0f)) {
        return 0;
    }
    int lo = 0;
    int hi = 255;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        const float boundary = 0.5f * (znq_ufp8_to_fp32_dev((uint8_t) mid) + znq_ufp8_to_fp32_dev((uint8_t) (mid + 1)));
        if (x >= boundary) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return (uint8_t) lo;
}

__device__ __forceinline__ int best_index_int8_dev(int n, const int8_t * val, float x) {
    if (x <= (float) val[0])     { return 0; }
    if (x >= (float) val[n - 1]) { return n - 1; }
    int ml = 0, mu = n - 1;
    while (mu - ml > 1) {
        const int mav = (ml + mu) >> 1;
        if (x < (float) val[mav]) { mu = mav; } else { ml = mav; }
    }
    return (x - (float) val[mu - 1] < (float) val[mu] - x) ? (mu - 1) : mu;
}

// Cooperative 32-lane evaluation of candidate scale `sc`.
// Returns total weighted squared error (identical across all 32 lanes) and outputs
// lane's winning group book selector (`sel_out`) and quantized int8 level (`q_out`).
__device__ __forceinline__ float znq_eval_scale_32(
        int lane,
        float x_j,
        float w_j,
        uint8_t sc,
        int group_eff,
        int nbooks_eff,
        const int8_t * __restrict__ s_nearest,
        int & sel_out,
        int8_t & q_out) {
    const float scale = znq_ufp8_to_fp32_dev(sc);
    const float norm  = x_j / scale;
    const int idx_j   = (norm >= 127.5f) ? 511 : ((norm >= -128.0f) ? ((int) floorf(2.0f * norm) + 256) : 0);

    float  best_g_err  = 3.402823466e+38f;
    int    best_g_book = 0;
    int8_t best_g_q    = 0;

    const int base = 16 * idx_j;
    // Load all 16 int8 nearest levels in one 128-bit LDS vector load
    const int4 packed4 = *(const int4 *) (s_nearest + base);
    const int32_t words[4] = { packed4.x, packed4.y, packed4.z, packed4.w };

    for (int book = 0; book < nbooks_eff; ++book) {
        const int8_t lv    = (int8_t) ((words[book >> 2] >> ((book & 3) * 8)) & 0xFF);
        const float  delta = fmaf(-scale, (float) lv, x_j);
        float err = w_j * delta * delta;
        err += shfl_xor32(err, 1);
        err += shfl_xor32(err, 2);
        if (group_eff >= 8)  { err += shfl_xor32(err, 4); }
        if (group_eff >= 16) { err += shfl_xor32(err, 8); }
        err = shfl32(err, lane & ~(group_eff - 1));
        if (err < best_g_err) {
            best_g_err  = err;
            best_g_book = book;
            best_g_q    = lv;
        }
    }

    sel_out = best_g_book;
    q_out   = best_g_q;

    const float rep = ((lane & (group_eff - 1)) == 0) ? best_g_err : 0.0f;
    return warp32_sum(rep);
}

// Cooperative 32-lane replica of znq_local_scale_range.
__device__ __forceinline__ uint8_t znq_local_scale_range_32(
        int lane,
        float x_j,
        float w_j,
        uint8_t initial,
        int seed,
        int group_eff,
        int nbooks_eff,
        int max_delta,
        const int8_t * __restrict__ s_nearest) {
    uint64_t evaluated[4] = {0, 0, 0, 0};
    evaluated[initial >> 6] |= (uint64_t(1) << (initial & 63));

    int    cur_sel = 0;
    int8_t cur_q   = 0;
    float  best    = znq_eval_scale_32(lane, x_j, w_j, initial, group_eff, nbooks_eff, s_nearest, cur_sel, cur_q);
    uint8_t best_sc = initial;

    if (seed > 0 && seed != (int) initial) {
        const uint8_t s_u8 = (uint8_t) seed;
        evaluated[s_u8 >> 6] |= (uint64_t(1) << (s_u8 & 63));
        int    s_sel = 0;
        int8_t s_q   = 0;
        const float s_err = znq_eval_scale_32(lane, x_j, w_j, s_u8, group_eff, nbooks_eff, s_nearest, s_sel, s_q);
        if (s_err < best) {
            best    = s_err;
            best_sc = s_u8;
            cur_q   = s_q;
        }
    }

    uint8_t current = best_sc;
    for (int it = 0; it < 4; ++it) {
        const float qf  = (float) cur_q;
        const float num = warp32_sum(w_j * x_j * qf);
        const float den = warp32_sum(w_j * qf * qf);
        int next = (den > 0.0f) ? (int) znq_fp32_to_ufp8_dev(fmaxf(num / den, 0.0f)) : (int) current;
        if (next == 0) { next = 1; }
        if (next == (int) current) { break; }

        const uint8_t n_u8 = (uint8_t) next;
        evaluated[n_u8 >> 6] |= (uint64_t(1) << (n_u8 & 63));
        const float n_err = znq_eval_scale_32(lane, x_j, w_j, n_u8, group_eff, nbooks_eff, s_nearest, cur_sel, cur_q);
        if (n_err < best) {
            best    = n_err;
            best_sc = n_u8;
        }
        current = n_u8;
    }

    const int center = (int) best_sc;
    for (int delta = 1; delta <= max_delta; ++delta) {
        for (int sign = -1; sign <= 1; sign += 2) {
            int c_int = center + sign * delta;
            if (c_int < 1)   { c_int = 1; }
            if (c_int > 255) { c_int = 255; }
            const uint8_t cand = (uint8_t) c_int;
            const uint64_t bit = uint64_t(1) << (cand & 63);
            if (evaluated[cand >> 6] & bit) { continue; }
            evaluated[cand >> 6] |= bit;

            int    tmp_sel = 0;
            int8_t tmp_q   = 0;
            const float c_err = znq_eval_scale_32(lane, x_j, w_j, cand, group_eff, nbooks_eff, s_nearest, tmp_sel, tmp_q);
            if (c_err < best) {
                best    = c_err;
                best_sc = cand;
            }
        }
    }

    return best_sc;
}

// Cooperative 32-lane replica of znq_quantize_single_block.
__device__ __forceinline__ void znq_quantize_single_block_32(
        int lane,
        float x_j,
        float w_j,
        int group, int bits, int sbits,
        const int8_t * __restrict__ s_values,
        const int8_t * __restrict__ s_nearest,
        uint8_t hint_sc,
        uint8_t & sc_out,
        int & sel_out,
        uint8_t & code_out,
        int8_t & q_out) {
    const float amax = warp32_max(fabsf(x_j));
    if (amax == 0.0f) {
        sc_out   = 0;
        sel_out  = 0;
        code_out = 0;
        q_out    = 0;
        return;
    }

    const int nbooks  = 1 << sbits;
    const int nlevels = 1 << bits;
    uint8_t initial   = znq_fp32_to_ufp8_dev(amax / 127.0f);
    if (initial == 0) { initial = 1; }

    uint8_t sc;
    if (hint_sc > 0) {
        sc = znq_local_scale_range_32(lane, x_j, w_j, hint_sc, (int) initial, group, nbooks, 4, s_nearest);
    } else {
        int seed = 0;
        if (group == 8) {
            seed = (int) znq_local_scale_range_32(lane, x_j, w_j, initial, 0, 16, nbooks, 8, s_nearest);
        } else if (group == 4 && sbits == 4) {
            seed = (int) znq_local_scale_range_32(lane, x_j, w_j, initial, 0, 4, 8, 8, s_nearest);
        }
        sc = znq_local_scale_range_32(lane, x_j, w_j, initial, seed, group, nbooks, 8, s_nearest);
    }

    int    win_sel = 0;
    int8_t win_q   = 0;
    const float win_err = znq_eval_scale_32(lane, x_j, w_j, sc, group, nbooks, s_nearest, win_sel, win_q);

    if (bits >= 4) {
        const float zero_err = warp32_sum(w_j * x_j * x_j);
        if (zero_err <= win_err) {
            sc_out   = 0;
            sel_out  = 0;
            code_out = 0;
            q_out    = 0;
            return;
        }
    }

    sc_out  = sc;
    sel_out = win_sel;

    const int8_t * levels = s_values + nlevels * win_sel;
    int lo = 0, hi = nlevels - 1;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (levels[mid] < win_q) { lo = mid + 1; } else { hi = mid; }
    }
    code_out = (uint8_t) lo;
    q_out    = levels[lo];
}

// Cooperative 32-lane pack into dst block (lane 0 packs in registers and writes once; all 32 lanes participate in shuffles).
__device__ __forceinline__ void znq_pack_block_32(
        int lane,
        uint8_t * blk,
        int group, int bits, int sbits,
        int header, int block_size,
        uint8_t sc, int sel_j, uint8_t code_j) {
    uint8_t tmp[36];
    if (lane == 0) {
        for (int b = 0; b < block_size; ++b) { tmp[b] = 0; }
        tmp[0] = sc;
    }
    if (sc != 0) {
        const int ng = ZNQ_QK / group;
        for (int g = 0; g < ng; ++g) {
            const int s = shfl32_i(sel_j, g * group);
            if (lane == 0) {
                const int shift = sbits * g;
                tmp[1 + (shift >> 3)] |= (uint8_t) (s << (shift & 7));
                if ((shift & 7) + sbits > 8) {
                    tmp[2 + (shift >> 3)] |= (uint8_t) (s >> (8 - (shift & 7)));
                }
            }
        }

        const uint32_t cmask = (1u << bits) - 1u;
        for (int j = 0; j < ZNQ_QK; ++j) {
            const uint32_t c = (uint32_t) shfl32_i((int) code_j, j) & cmask;
            if (lane == 0) {
                const int bit   = bits * j;
                const int byte  = bit >> 3;
                const int shift = bit & 7;
                tmp[header + byte] |= (uint8_t) (c << shift);
                if (shift + bits > 8) {
                    tmp[header + byte + 1] |= (uint8_t) (c >> (8 - shift));
                }
            }
        }
    }
    if (lane == 0) {
        for (int b = 0; b < block_size; ++b) { blk[b] = tmp[b]; }
    }
}

// Parallel 32-lane unpack from dst block (each lane extracts its own sel_j and code_j).
__device__ __forceinline__ void znq_unpack_block_32(
        int lane,
        const uint8_t * blk,
        int group, int bits, int sbits, int header,
        uint8_t & sc_out, int & sel_out, uint8_t & code_out) {
    const uint8_t sc = blk[0];
    sc_out = sc;
    if (sc == 0) {
        sel_out  = 0;
        code_out = 0;
        return;
    }
    const int g = lane / group;
    const int shift_s = sbits * g;
    uint16_t raw = blk[1 + (shift_s >> 3)] >> (shift_s & 7);
    if ((shift_s & 7) + sbits > 8) {
        raw |= (uint16_t) blk[2 + (shift_s >> 3)] << (8 - (shift_s & 7));
    }
    sel_out = (int) (raw & ((1u << sbits) - 1u));

    const uint8_t * qs = blk + header;
    const int bit   = bits * lane;
    const int byte  = bit >> 3;
    const int shift = bit & 7;
    uint16_t v = qs[byte] >> shift;
    if (shift + bits > 8) {
        v |= (uint16_t) qs[byte + 1] << (8 - shift);
    }
    code_out = (uint8_t) (v & ((1u << bits) - 1u));
}

static int znq_get_scale_mode_host() {
    return ggml_znq_get_scale_mode();
}

__device__ __forceinline__ void znq_block_moments_32(
        int lane,
        const uint8_t * blk,
        const float   * x_row,
        const float   * h_diag,
        int64_t ib,
        int group, int bits, int sbits, int header, int nlevels,
        const int8_t * __restrict__ s_values,
        uint8_t & sc_out,
        float   & ww_out,
        float   & qq_out,
        float   & wq_out) {
    const uint8_t sc = (uint8_t) shfl32_i(lane == 0 ? (int) (*(const volatile uint8_t *) blk) : 0, 0);
    sc_out = sc;
    if (sc == 0) {
        ww_out = qq_out = wq_out = 0.0f;
        return;
    }
    uint8_t unused_sc;
    int     sel_j;
    uint8_t code_j;
    znq_unpack_block_32(lane, blk, group, bits, sbits, header, unused_sc, sel_j, code_j);

    const int64_t k  = ib * ZNQ_QK + lane;
    const float   wj = h_diag[k];
    const float   xj = x_row[k];
    const float   qj = (float) s_values[sel_j * nlevels + code_j];
    ww_out = warp32_sum(wj * xj * xj);
    qq_out = warp32_sum(wj * qj * qj);
    wq_out = warp32_sum(wj * xj * qj);
}

// ---------------------------------------------------------------------------
// Main GPU Kernel: 1 workgroup (256 threads) = 8 independent 32-lane rows.
// Templated on HasHi (r > 32) and ExactR32 (r == 32) to eliminate dead registers
// and branches for the common r == 32 case, with coalesced u_col_t [nb, r, 32]!
// ---------------------------------------------------------------------------
template <bool HasHi, bool ExactR32>
__global__ __launch_bounds__(ZNQ_BLOCK_THREADS, 2)
void k_znq_hessian_quantize(
        const float * __restrict__ src_all,       // [n_rows_total, n_per_row]
        uint8_t     * __restrict__ dst_all,       // [n_rows_total, row_size]
        const int32_t * __restrict__ row_to_exp,  // [n_rows_total] local expert index in batch
        const float * __restrict__ v_eff_all,     // [n_exp_batch, n_per_row]
        const float * __restrict__ inv_v_all,     // [n_exp_batch, n_per_row]
        const float * __restrict__ h_diag_all,    // [n_exp_batch, n_per_row]
        const float * __restrict__ inv_h_all,     // [n_exp_batch, n_per_row]
        const float * __restrict__ diag_uu_all,   // [n_exp_batch, n_per_row]
        const float * __restrict__ u_col_all,     // [n_exp_batch, n_per_row, r]
        const float * __restrict__ u_col_t_all,   // [n_exp_batch, nb, r, 32] (coalesced across lane!)
        const float * __restrict__ m_block_all,   // [n_exp_batch, nb, r, r] (symmetric)
        const float * __restrict__ a_suffix_all,  // [n_exp_batch, nb, r, r] (symmetric)
        const int8_t * __restrict__ d_values,     // [nbooks * nlevels]
        const int8_t * __restrict__ d_nearest,    // [512 * 16]
        int64_t n_rows_total,
        int64_t n_per_row,
        int64_t nb,
        int32_t r_arg,
        int group, int bits, int sbits,
        int header, int block_size, size_t row_size, int scale_mode) {
    // Load lookup tables into LDS once per workgroup (shared by all 8 rows)
    __shared__ alignas(16) int8_t s_nearest[512 * 16];
    __shared__ int8_t s_values[16 * 128];

    const int tid     = (int) threadIdx.x;
    const int nbooks  = 1 << sbits;
    const int nlevels = 1 << bits;
    const int n_val   = nbooks * nlevels;

    for (int i = tid; i < 512 * 16; i += ZNQ_BLOCK_THREADS) {
        s_nearest[i] = d_nearest[i];
    }
    for (int i = tid; i < n_val; i += ZNQ_BLOCK_THREADS) {
        s_values[i] = d_values[i];
    }
    __syncthreads();

    const int sub  = tid >> 5;   // 0..ZNQ_ROWS_PER_BLK-1
    const int lane = tid & 31;   // 0..31
    const int64_t row = (int64_t) blockIdx.x * ZNQ_ROWS_PER_BLK + sub;
    if (row >= n_rows_total) { return; }

    const int32_t ex = row_to_exp[row];
    if (ex < 0) { return; } // degenerate expert handled on CPU

    const int32_t r          = ExactR32 ? 32 : r_arg;
    const size_t  exp_k_off  = (size_t) ex * (size_t) n_per_row;
    const size_t  exp_u_off  = exp_k_off * (size_t) r;
    const size_t  rr         = (size_t) r * (size_t) r;
    const size_t  exp_m_off  = (size_t) ex * (size_t) nb * rr;

    const float * x_row     = src_all      + (size_t) row * (size_t) n_per_row;
    uint8_t     * y_row     = dst_all      + (size_t) row * row_size;
    const float * v_eff     = v_eff_all    + exp_k_off;
    const float * inv_v     = inv_v_all    + exp_k_off;
    const float * h_diag    = h_diag_all   + exp_k_off;
    const float * inv_h     = inv_h_all    + exp_k_off;
    const float * diag_uu   = diag_uu_all  + exp_k_off;
    const float * u_col     = u_col_all    + exp_u_off;
    const float * u_col_t   = u_col_t_all  + exp_u_off;
    const float * m_block   = m_block_all  + exp_m_off;
    const float * a_suffix  = a_suffix_all + exp_m_off;

    const int r0 = ExactR32 ? 32 : (HasHi ? 32 : r);
    const int r1 = HasHi ? (r - 32) : 0;

    // Register-resident S[p] and g_acc[p] (lane owns p = lane, and p = lane + 32 when HasHi)
    float S0 = 0.0f, S1 = 0.0f;
    float g0 = 0.0f, g1 = 0.0f;

    // =========================================================================
    // Stage 1: Exact O(K * r) Woodbury Block-32 GPTQ
    // =========================================================================
    for (int64_t ib = 0; ib < nb; ++ib) {
        const int64_t k  = ib * ZNQ_QK + lane;
        const float   xk = x_row[k];
        const float   iv = inv_v[k];
        const float * ut_blk = u_col_t + (size_t) ib * (size_t) r * (size_t) ZNQ_QK;

        float dot = 0.0f;
        if constexpr (ExactR32) {
            #pragma unroll 8
            for (int p = 0; p < 32; ++p) {
                dot = fmaf(ut_blk[p * ZNQ_QK + lane], shfl32(g0, p), dot);
            }
        } else {
            for (int p = 0; p < r0; ++p) {
                dot = fmaf(ut_blk[p * ZNQ_QK + lane], shfl32(g0, p), dot);
            }
            if constexpr (HasHi) {
                for (int p = 0; p < r1; ++p) {
                    dot = fmaf(ut_blk[(32 + p) * ZNQ_QK + lane], shfl32(g1, p), dot);
                }
            }
        }
        const float target_j = xk - iv * dot;

        uint8_t sc;
        int     sel_j;
        uint8_t code_j;
        int8_t  q_j;
        znq_quantize_single_block_32(
                lane, target_j, h_diag[k], group, bits, sbits,
                s_values, s_nearest, 0, sc, sel_j, code_j, q_j);

        znq_pack_block_32(lane, y_row + (size_t) ib * (size_t) block_size,
                group, bits, sbits, header, block_size, sc, sel_j, code_j);

        const float d     = sc ? znq_ufp8_to_fp32_dev(sc) : 0.0f;
        const float nw    = d * (float) q_j;
        const float e_tot = nw - xk;
        const float e_inc = nw - target_j;

        float e_inc_u0 = 0.0f, e_inc_u1 = 0.0f;
        const float * u_blk = u_col + (size_t) (ib * ZNQ_QK) * (size_t) r;
        #pragma unroll 4
        for (int j = 0; j < ZNQ_QK; ++j) {
            const float et = shfl32(e_tot, j);
            const float ei = shfl32(e_inc, j);
            const float * uj = u_blk + (size_t) j * (size_t) r;
            if (ExactR32 || lane < r0) {
                const float uval = uj[lane];
                S0       = fmaf(uval, et, S0);
                e_inc_u0 = fmaf(uval, ei, e_inc_u0);
            }
            if constexpr (HasHi) {
                if (lane < r1) {
                    const float uval = uj[32 + lane];
                    S1       = fmaf(uval, et, S1);
                    e_inc_u1 = fmaf(uval, ei, e_inc_u1);
                }
            }
        }

        if (ib + 1 < nb) {
            const float * a_mat = a_suffix + (size_t) ib * rr;
            // a_mat is symmetric, so a_mat[q * r + p] == a_mat[p * r + q] (100% coalesced across lane=p!)
            if constexpr (ExactR32) {
                #pragma unroll 8
                for (int q = 0; q < 32; ++q) {
                    const float eq = shfl32(e_inc_u0, q);
                    g0 = fmaf(a_mat[q * 32 + lane], eq, g0);
                }
            } else {
                for (int q = 0; q < r0; ++q) {
                    const float eq = shfl32(e_inc_u0, q);
                    const float * a_row = a_mat + (size_t) q * (size_t) r;
                    if (lane < r0) { g0 = fmaf(a_row[lane], eq, g0); }
                    if constexpr (HasHi) {
                        if (lane < r1) { g1 = fmaf(a_row[32 + lane], eq, g1); }
                    }
                }
                if constexpr (HasHi) {
                    for (int q = 0; q < r1; ++q) {
                        const float eq = shfl32(e_inc_u1, q);
                        const float * a_row = a_mat + (size_t) (32 + q) * (size_t) r;
                        if (lane < r0) { g0 = fmaf(a_row[lane], eq, g0); }
                        if (lane < r1) { g1 = fmaf(a_row[32 + lane], eq, g1); }
                    }
                }
            }
        }
    }

    // =========================================================================
    // Stage 2: Block-32 Coordinate Descent (2 sweeps)
    // =========================================================================
    for (int sweep = 0; sweep < 2; ++sweep) {
        int any_changed = 0;
        for (int64_t ib = 0; ib < nb; ++ib) {
            uint8_t * blk = y_row + (size_t) ib * (size_t) block_size;
            uint8_t old_sc;
            int     old_sel;
            uint8_t old_code;
            znq_unpack_block_32(lane, blk, group, bits, sbits, header, old_sc, old_sel, old_code);

            const int64_t k  = ib * ZNQ_QK + lane;
            const float   xk = x_row[k];
            const float   ve = v_eff[k];
            const float   old_d = old_sc ? znq_ufp8_to_fp32_dev(old_sc) : 0.0f;
            const float   old_w = old_sc ? (old_d * (float) s_values[old_sel * nlevels + old_code]) : 0.0f;
            const float   old_e = old_w - xk;

            float s_other0 = S0, s_other1 = S1;
            const float old_s2 = warp32_sum(
                    ((ExactR32 || lane < r0) ? (S0 * S0) : 0.0f) +
                    ((HasHi && lane < r1) ? (S1 * S1) : 0.0f));
            const float old_diag_loss = warp32_sum(ve * old_e * old_e);
            const float old_loss      = old_diag_loss + old_s2;

            const float * u_blk = u_col + (size_t) (ib * ZNQ_QK) * (size_t) r;
            #pragma unroll 4
            for (int j = 0; j < ZNQ_QK; ++j) {
                const float oe = shfl32(old_e, j);
                const float * uj = u_blk + (size_t) j * (size_t) r;
                if (ExactR32 || lane < r0) { s_other0 = fmaf(-uj[lane], oe, s_other0); }
                if constexpr (HasHi) {
                    if (lane < r1) { s_other1 = fmaf(-uj[32 + lane], oe, s_other1); }
                }
            }

            // t_vec = M_B * s_other (m_block is symmetric -> coalesced across lane!)
            const float * m_mat = m_block + (size_t) ib * rr;
            float t0 = 0.0f, t1 = 0.0f;
            if constexpr (ExactR32) {
                #pragma unroll 8
                for (int q = 0; q < 32; ++q) {
                    const float sq = shfl32(s_other0, q);
                    t0 = fmaf(m_mat[q * 32 + lane], sq, t0);
                }
            } else {
                for (int q = 0; q < r0; ++q) {
                    const float sq = shfl32(s_other0, q);
                    const float * m_row = m_mat + (size_t) q * (size_t) r;
                    if (lane < r0) { t0 = fmaf(m_row[lane], sq, t0); }
                    if constexpr (HasHi) {
                        if (lane < r1) { t1 = fmaf(m_row[32 + lane], sq, t1); }
                    }
                }
                if constexpr (HasHi) {
                    for (int q = 0; q < r1; ++q) {
                        const float sq = shfl32(s_other1, q);
                        const float * m_row = m_mat + (size_t) (32 + q) * (size_t) r;
                        if (lane < r0) { t0 = fmaf(m_row[lane], sq, t0); }
                        if (lane < r1) { t1 = fmaf(m_row[32 + lane], sq, t1); }
                    }
                }
            }

            const float * ut_blk = u_col_t + (size_t) ib * (size_t) r * (size_t) ZNQ_QK;
            float dot = 0.0f;
            if constexpr (ExactR32) {
                #pragma unroll 8
                for (int p = 0; p < 32; ++p) {
                    dot = fmaf(ut_blk[p * ZNQ_QK + lane], shfl32(t0, p), dot);
                }
            } else {
                for (int p = 0; p < r0; ++p) {
                    dot = fmaf(ut_blk[p * ZNQ_QK + lane], shfl32(t0, p), dot);
                }
                if constexpr (HasHi) {
                    for (int p = 0; p < r1; ++p) {
                        dot = fmaf(ut_blk[(32 + p) * ZNQ_QK + lane], shfl32(t1, p), dot);
                    }
                }
            }
            const float target_j = xk - inv_v[k] * dot;

            uint8_t cand_sc;
            int     cand_sel;
            uint8_t cand_code;
            int8_t  cand_q;
            znq_quantize_single_block_32(
                    lane, target_j, h_diag[k], group, bits, sbits,
                    s_values, s_nearest, old_sc, cand_sc, cand_sel, cand_code, cand_q);

            const float cand_d = cand_sc ? znq_ufp8_to_fp32_dev(cand_sc) : 0.0f;
            float cand_e = (cand_sc ? (cand_d * (float) cand_q) : 0.0f) - xk;

            float s_cand0 = s_other0, s_cand1 = s_other1;
            #pragma unroll 4
            for (int j = 0; j < ZNQ_QK; ++j) {
                const float ce = shfl32(cand_e, j);
                const float * uj = u_blk + (size_t) j * (size_t) r;
                if (ExactR32 || lane < r0) { s_cand0 = fmaf(uj[lane], ce, s_cand0); }
                if constexpr (HasHi) {
                    if (lane < r1) { s_cand1 = fmaf(uj[32 + lane], ce, s_cand1); }
                }
            }

            // 1 in-block elementwise code-refinement pass on the candidate
            if (cand_sc != 0) {
                const float inv_d = 1.0f / cand_d;
                for (int j = 0; j < ZNQ_QK; ++j) {
                    const float * uj  = u_blk + (size_t) j * (size_t) r;
                    const float dot_s = warp32_sum(
                            ((ExactR32 || lane < r0) ? (uj[lane] * s_cand0) : 0.0f) +
                            ((HasHi && lane < r1) ? (uj[32 + lane] * s_cand1) : 0.0f));
                    float de_bcast = 0.0f;
                    if (lane == j) {
                        const int8_t * lv = s_values + cand_sel * nlevels;
                        const float oe = cand_d * (float) lv[cand_code] - xk;
                        const float uu = diag_uu[k];
                        const float dot_other = dot_s - uu * oe;
                        const float nw_star   = xk - dot_other * inv_h[k];
                        const int   nc        = best_index_int8_dev(nlevels, lv, nw_star * inv_d);
                        if (nc != (int) cand_code) {
                            const float ne    = cand_d * (float) lv[nc] - xk;
                            const float de    = ne - oe;
                            const float dloss = de * (ve * (ne + oe) + 2.0f * dot_s + de * uu);
                            if (dloss < 0.0f) {
                                cand_code = (uint8_t) nc;
                                cand_q    = lv[nc];
                                cand_e    = ne;
                                de_bcast  = de;
                            }
                        }
                    }
                    const float de = shfl32(de_bcast, j);
                    if (de != 0.0f) {
                        if (ExactR32 || lane < r0) { s_cand0 = fmaf(uj[lane], de, s_cand0); }
                        if constexpr (HasHi) {
                            if (lane < r1) { s_cand1 = fmaf(uj[32 + lane], de, s_cand1); }
                        }
                    }
                }
            }

            const float cand_diag_loss = warp32_sum(ve * cand_e * cand_e);
            const float cand_s2 = warp32_sum(
                    ((ExactR32 || lane < r0) ? (s_cand0 * s_cand0) : 0.0f) +
                    ((HasHi && lane < r1) ? (s_cand1 * s_cand1) : 0.0f));
            const float cand_loss = cand_diag_loss + cand_s2;

            if (cand_loss < old_loss) {
                S0 = s_cand0;
                if constexpr (HasHi) { S1 = s_cand1; }
                znq_pack_block_32(lane, blk, group, bits, sbits, header, block_size, cand_sc, cand_sel, cand_code);
                any_changed = 1;
            }
        }
        if (!any_changed) { break; }
    }

    // =========================================================================
    // Stage 3: Elementwise rank-r coordinate descent over codes (3 sweeps)
    // =========================================================================
    for (int sweep = 0; sweep < 3; ++sweep) {
        int changed = 0;
        for (int64_t ib = 0; ib < nb; ++ib) {
            uint8_t * blk = y_row + (size_t) ib * (size_t) block_size;
            uint8_t sc;
            int     sel_j;
            uint8_t code_j;
            znq_unpack_block_32(lane, blk, group, bits, sbits, header, sc, sel_j, code_j);
            if (sc == 0) { continue; }

            const int64_t k   = ib * ZNQ_QK + lane;
            const float   xk  = x_row[k];
            const float   ve  = v_eff[k];
            const float   d   = znq_ufp8_to_fp32_dev(sc);
            const float   inv_d = 1.0f / d;
            const float * u_blk = u_col + (size_t) (ib * ZNQ_QK) * (size_t) r;
            int blk_changed = 0;

            for (int j = 0; j < ZNQ_QK; ++j) {
                const float * uj  = u_blk + (size_t) j * (size_t) r;
                const float dot_s = warp32_sum(
                        ((ExactR32 || lane < r0) ? (uj[lane] * S0) : 0.0f) +
                        ((HasHi && lane < r1) ? (uj[32 + lane] * S1) : 0.0f));
                float de_bcast = 0.0f;
                if (lane == j) {
                    const int8_t * lv = s_values + sel_j * nlevels;
                    const float oe = d * (float) lv[code_j] - xk;
                    const float uu = diag_uu[k];
                    const float dot_other = dot_s - uu * oe;
                    const float nw_star   = xk - dot_other * inv_h[k];
                    const int   nc        = best_index_int8_dev(nlevels, lv, nw_star * inv_d);
                    if (nc != (int) code_j) {
                        const float ne    = d * (float) lv[nc] - xk;
                        const float de    = ne - oe;
                        const float dloss = de * (ve * (ne + oe) + 2.0f * dot_s + de * uu);
                        if (dloss < 0.0f) {
                            code_j   = (uint8_t) nc;
                            de_bcast = de;
                        }
                    }
                }
                const float de = shfl32(de_bcast, j);
                if (de != 0.0f) {
                    if (ExactR32 || lane < r0) { S0 = fmaf(uj[lane], de, S0); }
                    if constexpr (HasHi) {
                        if (lane < r1) { S1 = fmaf(uj[32 + lane], de, S1); }
                    }
                    blk_changed = 1;
                    changed     = 1;
                }
            }

            if (blk_changed) {
                znq_pack_block_32(lane, blk, group, bits, sbits, header, block_size, sc, sel_j, code_j);
            }
        }
        if (!changed) { break; }
    }

    // =========================================================================
    // Stage 3b: Signal/norm restoration for low-bit ZNQ (bits <= 2)
    //   scale_mode: 0 = ls (off), 1 = row nm, 2 = row sp, 3 = legacy per-block sp
    // =========================================================================
    if (bits <= 2 && scale_mode == 3) {
        for (int64_t ib = 0; ib < nb; ++ib) {
            uint8_t * blk = y_row + (size_t) ib * (size_t) block_size;
            uint8_t sc;
            float   ww, qq, wq;
            znq_block_moments_32(lane, blk, x_row, h_diag, ib, group, bits, sbits, header, nlevels, s_values,
                    sc, ww, qq, wq);
            if (sc == 0) { continue; }
            if (lane == 0 && wq > 0.0f && qq > 0.0f && ww > 0.0f) {
                const float   d_ls  = wq / qq;
                const float   d_sp  = ww / wq;
                const uint8_t sp_sc = znq_fp32_to_ufp8_dev(d_sp < 1.20f * d_ls ? d_sp : 1.20f * d_ls);
                if (sp_sc > sc) {
                    *(volatile uint8_t *) blk = sp_sc;
                }
            }
        }
    } else if (bits <= 2 && (scale_mode == 1 || scale_mode == 2)) {
        const bool is_sp = (scale_mode == 2);
        float goal = 0.0f;

        for (int round = 0; round < 2; ++round) {
            float row_ww   = 0.0f;
            float cur_base = 0.0f;
            float all_gain = 0.0f;
            float row_ee0  = 0.0f;
            float row_we0  = 0.0f;

            for (int64_t ib = 0; ib < nb; ++ib) {
                uint8_t sc;
                float   ww, qq, wq;
                znq_block_moments_32(lane, y_row + (size_t) ib * (size_t) block_size,
                        x_row, h_diag, ib, group, bits, sbits, header, nlevels, s_values,
                        sc, ww, qq, wq);
                if (sc == 0) { continue; }
                const float d  = znq_ufp8_to_fp32_dev(sc);
                const float ee = d * d * qq;
                const float we = d * wq;
                row_ww   += ww;
                row_ee0  += ee;
                row_we0  += we;
                cur_base += is_sp ? we : ee;

                if (sc == 255 || !(wq > 0.0f && qq > 0.0f)) { continue; }
                const float d_next = znq_ufp8_to_fp32_dev((uint8_t) (sc + 1));
                const float d_ls   = wq / qq;
                if (!(d_ls > 0.0f) || d_next > 1.20f * d_ls) { continue; }
                const float dgain = is_sp ? ((d_next - d) * wq) : ((d_next * d_next - d * d) * qq);
                if (isfinite(dgain) && dgain > 0.0f) {
                    all_gain += dgain;
                }
            }

            if (round == 0) {
                if (!(row_ww > 0.0f && row_ee0 > 0.0f && row_we0 > 0.0f)) { break; }
                goal = is_sp ? fminf(row_ww, 1.20f * row_we0) : fminf(row_ww, 1.44f * row_ee0);
            }
            if (cur_base >= goal || all_gain <= 0.0f) {
                break;
            }

            if (cur_base + all_gain <= goal) {
                for (int64_t ib = 0; ib < nb; ++ib) {
                    uint8_t * blk = y_row + (size_t) ib * (size_t) block_size;
                    uint8_t sc;
                    float   ww, qq, wq;
                    znq_block_moments_32(lane, blk, x_row, h_diag, ib, group, bits, sbits, header, nlevels, s_values,
                            sc, ww, qq, wq);
                    if (sc == 0 || sc == 255 || !(wq > 0.0f && qq > 0.0f)) { continue; }
                    const float d_next = znq_ufp8_to_fp32_dev((uint8_t) (sc + 1));
                    const float d_ls   = wq / qq;
                    if (lane == 0 && d_ls > 0.0f && d_next <= 1.20f * d_ls) {
                        *(volatile uint8_t *) blk = (uint8_t) (sc + 1);
                    }
                }
                continue;
            }

            float lo     = 0.0f;
            float hi     = 2.401f;
            float cur_lo = cur_base;
            for (int it = 0; it < 12; ++it) {
                const float mid = 0.5f * (lo + hi);
                float s = cur_base;
                for (int64_t ib = 0; ib < nb; ++ib) {
                    uint8_t sc;
                    float   ww, qq, wq;
                    znq_block_moments_32(lane, y_row + (size_t) ib * (size_t) block_size,
                            x_row, h_diag, ib, group, bits, sbits, header, nlevels, s_values,
                            sc, ww, qq, wq);
                    if (sc == 0 || sc == 255 || !(wq > 0.0f && qq > 0.0f)) { continue; }
                    const float d      = znq_ufp8_to_fp32_dev(sc);
                    const float d_next = znq_ufp8_to_fp32_dev((uint8_t) (sc + 1));
                    const float d_ls   = wq / qq;
                    if (!(d_ls > 0.0f) || d_next > 1.20f * d_ls) { continue; }
                    const float ratio = (d + d_next) / d_ls;
                    if (isfinite(ratio) && ratio <= mid) {
                        const float dgain = is_sp ? ((d_next - d) * wq) : ((d_next * d_next - d * d) * qq);
                        if (isfinite(dgain) && dgain > 0.0f) {
                            s += dgain;
                        }
                    }
                }
                if (s < goal) {
                    lo     = mid;
                    cur_lo = s;
                } else {
                    hi = mid;
                }
            }

            float acc = cur_lo;
            for (int64_t ib = 0; ib < nb; ++ib) {
                uint8_t * blk = y_row + (size_t) ib * (size_t) block_size;
                uint8_t sc;
                float   ww, qq, wq;
                znq_block_moments_32(lane, blk, x_row, h_diag, ib, group, bits, sbits, header, nlevels, s_values,
                        sc, ww, qq, wq);
                if (sc == 0 || sc == 255 || !(wq > 0.0f && qq > 0.0f)) { continue; }
                const float d      = znq_ufp8_to_fp32_dev(sc);
                const float d_next = znq_ufp8_to_fp32_dev((uint8_t) (sc + 1));
                const float d_ls   = wq / qq;
                if (!(d_ls > 0.0f) || d_next > 1.20f * d_ls) { continue; }
                const float ratio = (d + d_next) / d_ls;
                if (!isfinite(ratio)) { continue; }
                const float dgain = is_sp ? ((d_next - d) * wq) : ((d_next * d_next - d * d) * qq);
                if (!isfinite(dgain) || !(dgain > 0.0f)) { continue; }
                if (ratio <= lo) {
                    if (lane == 0) { *(volatile uint8_t *) blk = (uint8_t) (sc + 1); }
                } else if (ratio <= hi && acc + 0.5f * dgain < goal) {
                    if (lane == 0) { *(volatile uint8_t *) blk = (uint8_t) (sc + 1); }
                    acc += dgain;
                }
            }
            break;
        }
    }
}

static inline void launch_znq_hessian_quantize(
        unsigned grid_x, hipStream_t stream,
        const float * d_src, uint8_t * d_dst, const int32_t * d_row_to_exp,
        const float * d_ve, const float * d_iv, const float * d_hd, const float * d_ih,
        const float * d_uu, const float * d_u, const float * d_ut, const float * d_m, const float * d_a,
        const int8_t * d_values, const int8_t * d_nearest,
        int64_t batch_rows, int64_t n_per_row, int64_t nb, int32_t r,
        int group, int bits, int sbits, int header, int block_size, size_t row_size, int scale_mode) {
    if (r == 32) {
        hipLaunchKernelGGL(
                (k_znq_hessian_quantize<false, true>),
                dim3(grid_x, 1, 1), dim3(ZNQ_BLOCK_THREADS, 1, 1), 0, stream,
                d_src, d_dst, d_row_to_exp, d_ve, d_iv, d_hd, d_ih, d_uu, d_u, d_ut, d_m, d_a,
                d_values, d_nearest, batch_rows, n_per_row, nb, r, group, bits, sbits, header, block_size, row_size, scale_mode);
    } else if (r < 32) {
        hipLaunchKernelGGL(
                (k_znq_hessian_quantize<false, false>),
                dim3(grid_x, 1, 1), dim3(ZNQ_BLOCK_THREADS, 1, 1), 0, stream,
                d_src, d_dst, d_row_to_exp, d_ve, d_iv, d_hd, d_ih, d_uu, d_u, d_ut, d_m, d_a,
                d_values, d_nearest, batch_rows, n_per_row, nb, r, group, bits, sbits, header, block_size, row_size, scale_mode);
    } else {
        hipLaunchKernelGGL(
                (k_znq_hessian_quantize<true, false>),
                dim3(grid_x, 1, 1), dim3(ZNQ_BLOCK_THREADS, 1, 1), 0, stream,
                d_src, d_dst, d_row_to_exp, d_ve, d_iv, d_hd, d_ih, d_uu, d_u, d_ut, d_m, d_a,
                d_values, d_nearest, batch_rows, n_per_row, nb, r, group, bits, sbits, header, block_size, row_size, scale_mode);
    }
}

// ---------------------------------------------------------------------------
// Persistent multi-GPU workspace (reused across all tensors in llama-quantize)
// ---------------------------------------------------------------------------
struct QuantDeviceGuard {
    int prev = 0;
    bool active = false;
    explicit QuantDeviceGuard(int dev) {
        if (dev >= 0 && hipGetDevice(&prev) == hipSuccess) {
            if (prev != dev) {
                (void) hipSetDevice(dev);
                active = true;
            }
        }
    }
    ~QuantDeviceGuard() {
        if (active) { (void) hipSetDevice(prev); }
    }
};

template <typename T>
struct QuantPinnedBuf {
    T *    ptr    = nullptr;
    size_t cap    = 0;
    size_t len    = 0;
    bool   pinned = false;

    bool resize(size_t n) {
        if (n > cap) {
            free_buf();
            const size_t new_cap = std::max(n, cap * 2);
            const size_t bytes   = new_cap * sizeof(T);
#ifdef LLAMA_QUANT_USE_CUDA
            if (cudaMallocHost((void **) &ptr, bytes) == cudaSuccess) {
                pinned = true;
            } else {
                ptr    = (T *) std::malloc(bytes);
                pinned = false;
            }
#else
            if (hipHostMalloc((void **) &ptr, bytes, hipHostMallocPortable) == hipSuccess) {
                pinned = true;
            } else {
                ptr    = (T *) std::malloc(bytes);
                pinned = false;
            }
#endif
            if (!ptr) { cap = 0; len = 0; return false; }
            cap = new_cap;
        }
        len = n;
        return true;
    }

    void free_buf() {
        if (ptr) {
            if (pinned) {
#ifdef LLAMA_QUANT_USE_CUDA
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
    size_t size() const { return len; }
    T & operator[](size_t i) { return ptr[i]; }
};

struct QuantHipDev {
    int         device_id    = -1;
    bool        ok_init      = false;
    hipStream_t stream       = nullptr;

    int8_t  * d_values       = nullptr;
    int8_t  * d_nearest      = nullptr;

    float   * d_src          = nullptr;
    size_t    cap_src        = 0;
    uint8_t * d_dst          = nullptr;
    size_t    cap_dst        = 0;
    int32_t * d_row_to_exp   = nullptr;
    size_t    cap_rows       = 0;

    float   * d_exp_flt      = nullptr; // packed [v_eff, inv_v, h_diag, inv_h, diag_uu, u_col, u_col_t, m_block, a_suffix]
    size_t    cap_exp_flt    = 0;

    QuantPinnedBuf<float>   h_exp_flt;
    QuantPinnedBuf<int32_t> h_row_to_exp;

    bool init(int dev_id) {
        device_id = dev_id;
        QuantDeviceGuard dg(dev_id);
        if (!hip_ok(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "stream create") ||
            !hip_ok(hipMalloc(&d_values, 16 * 128), "malloc d_values") ||
            !hip_ok(hipMalloc(&d_nearest, 512 * 16), "malloc d_nearest")) {
            destroy();
            return false;
        }
        ok_init = true;
        return true;
    }

    bool ensure_buffers(size_t src_floats, size_t dst_bytes, size_t n_rows, size_t exp_floats) {
        if (src_floats > cap_src) {
            if (d_src) { (void) hipFree(d_src); d_src = nullptr; cap_src = 0; }
            if (!hip_ok(hipMalloc(&d_src, src_floats * sizeof(float)), "malloc d_src")) { return false; }
            cap_src = src_floats;
        }
        if (dst_bytes > cap_dst) {
            if (d_dst) { (void) hipFree(d_dst); d_dst = nullptr; cap_dst = 0; }
            if (!hip_ok(hipMalloc(&d_dst, dst_bytes), "malloc d_dst")) { return false; }
            cap_dst = dst_bytes;
        }
        if (n_rows > cap_rows) {
            if (d_row_to_exp) { (void) hipFree(d_row_to_exp); d_row_to_exp = nullptr; cap_rows = 0; }
            if (!hip_ok(hipMalloc(&d_row_to_exp, n_rows * sizeof(int32_t)), "malloc d_row_to_exp")) { return false; }
            cap_rows = n_rows;
        }
        if (exp_floats > cap_exp_flt) {
            if (d_exp_flt) { (void) hipFree(d_exp_flt); d_exp_flt = nullptr; cap_exp_flt = 0; }
            if (!hip_ok(hipMalloc(&d_exp_flt, exp_floats * sizeof(float)), "malloc d_exp_flt")) { return false; }
            cap_exp_flt = exp_floats;
        }
        return true;
    }

    void destroy() {
        if (device_id < 0) { return; }
        QuantDeviceGuard dg(device_id);
        if (stream)       { (void) hipStreamSynchronize(stream); (void) hipStreamDestroy(stream); stream = nullptr; }
        if (d_values)     { (void) hipFree(d_values);     d_values     = nullptr; }
        if (d_nearest)    { (void) hipFree(d_nearest);    d_nearest    = nullptr; }
        if (d_src)        { (void) hipFree(d_src);        d_src        = nullptr; }
        if (d_dst)        { (void) hipFree(d_dst);        d_dst        = nullptr; }
        if (d_row_to_exp) { (void) hipFree(d_row_to_exp); d_row_to_exp = nullptr; }
        if (d_exp_flt)    { (void) hipFree(d_exp_flt);    d_exp_flt    = nullptr; }
        h_exp_flt.free_buf();
        h_row_to_exp.free_buf();
        ok_init = false;
    }
};

struct QuantHipPool {
    std::mutex               mu;
    bool                     inited    = false;
    bool                     available = false;
    std::vector<QuantHipDev> devs;

    bool init_once() {
        if (inited) { return available; }
        inited = true;
        const char * env_no = std::getenv("LLAMA_QUANTIZE_NO_GPU");
        if (env_no && env_no[0] != '\0' && env_no[0] != '0') {
            available = false;
            return false;
        }
        int count = 0;
        if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
            available = false;
            return false;
        }
        devs.resize((size_t) count);
        int ok_count = 0;
        for (int d = 0; d < count; ++d) {
            if (devs[d].init(d)) { ++ok_count; }
        }
        // Keep only initialized devices
        std::vector<QuantHipDev> good;
        good.reserve((size_t) ok_count);
        for (int d = 0; d < count; ++d) {
            if (devs[d].ok_init) { good.push_back(devs[d]); }
        }
        // Prevent double-destroy from moved raw pointers by clearing devs without destroying
        for (auto & dv : devs) { dv.device_id = -1; }
        devs.swap(good);
        available = !devs.empty();
        return available;
    }

    ~QuantHipPool() {
        for (auto & dv : devs) { dv.destroy(); }
    }
};

static QuantHipPool & get_quant_hip_pool() {
    static QuantHipPool pool;
    return pool;
}

// Compute Woodbury tables for a single expert into caller-provided output buffers.
// When par_threads > 1 (e.g. dense tensor with b_cnt == 1), parallelizes per-block
// S_ib accumulation, m_block Cholesky, and a_suffix Cholesky across CPU threads (exact FP64).
static bool precomp_single_expert(
        const float * im_e,
        const float * uf_e,
        int64_t n_per_row, int64_t nb, int32_t r,
        float * ve_e, float * iv_e, float * hd_e, float * ih_e, float * uu_e,
        float * u_e, float * ut_e, float * m_e, float * a_e,
        int par_threads) {
    const size_t rr = (size_t) r * (size_t) r;
    double sum_ex2 = 0.0;
    double sum_u2  = 0.0;
    for (int64_t j = 0; j < n_per_row; ++j) {
        const float ex2 = std::isfinite(im_e[j]) ? std::fmax(im_e[j], 0.0f) : 0.0f;
        sum_ex2 += (double) ex2;
    }
    for (int p = 0; p < r; ++p) {
        const float * up = uf_e + (size_t) p * (size_t) n_per_row;
        for (int64_t j = 0; j < n_per_row; ++j) {
            const float u = std::isfinite(up[j]) ? up[j] : 0.0f;
            sum_u2 += (double) u * (double) u;
        }
    }
    if (sum_ex2 <= 0.0 || sum_u2 <= 1e-4 * sum_ex2) {
        return false;
    }

    const double mean_ex2  = sum_ex2 / (double) n_per_row;
    const float  var_floor = (float) (1e-8 * mean_ex2);
    const float  tikhonov  = (float) (0.01 * mean_ex2);

    for (int64_t j = 0; j < n_per_row; ++j) {
        const float ex2 = std::isfinite(im_e[j]) ? std::fmax(im_e[j], 0.0f) : 0.0f;
        float diag_uu = 0.0f;
        const int64_t ib = j / ZNQ_QK;
        const int64_t jl = j - ib * ZNQ_QK;
        for (int p = 0; p < r; ++p) {
            const float raw_u = uf_e[(size_t) p * (size_t) n_per_row + (size_t) j];
            const float u = std::isfinite(raw_u) ? raw_u : 0.0f;
            u_e[(size_t) j * (size_t) r + (size_t) p] = u;
            ut_e[(size_t) ib * (size_t) r * (size_t) ZNQ_QK + (size_t) p * (size_t) ZNQ_QK + (size_t) jl] = u;
            diag_uu += u * u;
        }
        const float var = std::fmax(var_floor, ex2 - diag_uu);
        const float ve  = var + 0.05f * ex2 + tikhonov;
        const float hd  = ve + diag_uu;
        ve_e[j] = ve;
        iv_e[j] = 1.0f / ve;
        hd_e[j] = hd;
        ih_e[j] = 1.0f / hd;
        uu_e[j] = diag_uu;
    }

    if (par_threads <= 1 || nb < 8) {
        std::vector<double> tmp_mat(rr);
        std::vector<double> suffix_s(rr, 0.0);
        std::vector<double> chol_l(rr);
        std::vector<double> inv_tmp(rr);

        for (int64_t ib = nb - 1; ib >= 0; --ib) {
            if (ib < nb - 1) {
                for (size_t idx = 0; idx < rr; ++idx) { tmp_mat[idx] = suffix_s[idx]; }
                for (int p = 0; p < r; ++p) { tmp_mat[(size_t) p * (size_t) r + (size_t) p] += 1.0; }
                znq_spd_invert_host(r, tmp_mat.data(), inv_tmp.data(), chol_l.data());
                float * a_dst = a_e + (size_t) ib * rr;
                for (size_t idx = 0; idx < rr; ++idx) { a_dst[idx] = (float) inv_tmp[idx]; }
            } else {
                std::memset(a_e + (size_t) ib * rr, 0, rr * sizeof(float));
            }

            std::fill(tmp_mat.begin(), tmp_mat.end(), 0.0);
            for (int j = 0; j < ZNQ_QK; ++j) {
                const int64_t k = ib * ZNQ_QK + j;
                const double iv = (double) iv_e[k];
                const float * uk = u_e + (size_t) k * (size_t) r;
                for (int p = 0; p < r; ++p) {
                    const double up = iv * (double) uk[p];
                    for (int q = p; q < r; ++q) {
                        tmp_mat[(size_t) p * (size_t) r + (size_t) q] += up * (double) uk[q];
                    }
                }
            }
            for (int p = 0; p < r; ++p) {
                for (int q = 0; q < p; ++q) {
                    tmp_mat[(size_t) p * (size_t) r + (size_t) q] = tmp_mat[(size_t) q * (size_t) r + (size_t) p];
                }
                for (int q = 0; q < r; ++q) {
                    suffix_s[(size_t) p * (size_t) r + (size_t) q] += tmp_mat[(size_t) p * (size_t) r + (size_t) q];
                }
                tmp_mat[(size_t) p * (size_t) r + (size_t) p] += 1.0;
            }
            znq_spd_invert_host(r, tmp_mat.data(), inv_tmp.data(), chol_l.data());
            float * m_dst = m_e + (size_t) ib * rr;
            for (size_t idx = 0; idx < rr; ++idx) { m_dst[idx] = (float) inv_tmp[idx]; }
        }
    } else {
        // Parallel per-block S_ib + m_block, then exact backward suffix sum, then parallel a_suffix Cholesky!
        const int nt = (int) std::min<int64_t>(par_threads, nb);
        std::vector<double> all_s((size_t) nb * rr, 0.0);

        auto phase1 = [&](int tid) {
            std::vector<double> tmp_mat(rr), chol_l(rr), inv_tmp(rr);
            for (int64_t ib = tid; ib < nb; ib += nt) {
                double * s_ib = all_s.data() + (size_t) ib * rr;
                for (int j = 0; j < ZNQ_QK; ++j) {
                    const int64_t k = ib * ZNQ_QK + j;
                    const double iv = (double) iv_e[k];
                    const float * uk = u_e + (size_t) k * (size_t) r;
                    for (int p = 0; p < r; ++p) {
                        const double up = iv * (double) uk[p];
                        for (int q = p; q < r; ++q) {
                            s_ib[(size_t) p * (size_t) r + (size_t) q] += up * (double) uk[q];
                        }
                    }
                }
                for (int p = 0; p < r; ++p) {
                    for (int q = 0; q < p; ++q) {
                        s_ib[(size_t) p * (size_t) r + (size_t) q] = s_ib[(size_t) q * (size_t) r + (size_t) p];
                    }
                }
                for (size_t idx = 0; idx < rr; ++idx) { tmp_mat[idx] = s_ib[idx]; }
                for (int p = 0; p < r; ++p) { tmp_mat[(size_t) p * (size_t) r + (size_t) p] += 1.0; }
                znq_spd_invert_host(r, tmp_mat.data(), inv_tmp.data(), chol_l.data());
                float * m_dst = m_e + (size_t) ib * rr;
                for (size_t idx = 0; idx < rr; ++idx) { m_dst[idx] = (float) inv_tmp[idx]; }
            }
        };
        {
            std::vector<std::thread> ths;
            ths.reserve((size_t) (nt - 1));
            for (int t = 1; t < nt; ++t) { ths.emplace_back(phase1, t); }
            phase1(0);
            for (auto & th : ths) { th.join(); }
        }

        // Exact backward suffix scan (same summation order as serial loop -> bit-exact!)
        std::vector<double> suffix_all((size_t) nb * rr, 0.0);
        for (int64_t ib = nb - 2; ib >= 0; --ib) {
            const double * prev_suf = (ib + 1 < nb - 1) ? (suffix_all.data() + (size_t) (ib + 1) * rr) : nullptr;
            const double * s_next   = all_s.data() + (size_t) (ib + 1) * rr;
            double * cur_suf        = suffix_all.data() + (size_t) ib * rr;
            if (prev_suf) {
                for (size_t idx = 0; idx < rr; ++idx) { cur_suf[idx] = prev_suf[idx] + s_next[idx]; }
            } else {
                for (size_t idx = 0; idx < rr; ++idx) { cur_suf[idx] = s_next[idx]; }
            }
        }
        std::memset(a_e + (size_t) (nb - 1) * rr, 0, rr * sizeof(float));

        auto phase2 = [&](int tid) {
            std::vector<double> tmp_mat(rr), chol_l(rr), inv_tmp(rr);
            for (int64_t ib = tid; ib < nb - 1; ib += nt) {
                const double * cur_suf = suffix_all.data() + (size_t) ib * rr;
                for (size_t idx = 0; idx < rr; ++idx) { tmp_mat[idx] = cur_suf[idx]; }
                for (int p = 0; p < r; ++p) { tmp_mat[(size_t) p * (size_t) r + (size_t) p] += 1.0; }
                znq_spd_invert_host(r, tmp_mat.data(), inv_tmp.data(), chol_l.data());
                float * a_dst = a_e + (size_t) ib * rr;
                for (size_t idx = 0; idx < rr; ++idx) { a_dst[idx] = (float) inv_tmp[idx]; }
            }
        };
        {
            std::vector<std::thread> ths;
            ths.reserve((size_t) (nt - 1));
            for (int t = 1; t < nt; ++t) { ths.emplace_back(phase2, t); }
            phase2(0);
            for (auto & th : ths) { th.join(); }
        }
    }
    return true;
}

} // namespace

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
        bool          allow_scale_restore) {
    if (!f32_data || !new_data || !imatrix || !cov_factors || cov_rank <= 0 || nrows <= 0 || n_per_row <= 0 || (n_per_row % ZNQ_QK) != 0) {
        return false;
    }

    int group = 0, bits = 0, sbits = 0;
    const int8_t * values = nullptr;
    if (!ggml_znq_get_spec(new_type, &group, &bits, &sbits, &values)) {
        return false;
    }

    QuantHipPool & pool = get_quant_hip_pool();
    std::lock_guard<std::mutex> lock(pool.mu);
    if (!pool.init_once()) {
        return false;
    }

    const int32_t r          = (cov_rank > ZNQ_MAX_RANK) ? ZNQ_MAX_RANK : cov_rank;
    const int64_t nb         = n_per_row / ZNQ_QK;
    const int     ng         = ZNQ_QK / group;
    const int     header     = 1 + ng * sbits / 8;
    const int     block_size = header + bits * ZNQ_QK / 8;
    const size_t  row_size   = (size_t) nb * (size_t) block_size;
    const int     nbooks     = 1 << sbits;
    const int     nlevels    = 1 << bits;
    const size_t  rr         = (size_t) r * (size_t) r;
    const int     scale_mode = (bits <= 2 && allow_scale_restore) ? znq_get_scale_mode_host() : 0;

    int8_t h_nearest[512 * 16];
    znq_local_init_host(nbooks, nlevels, values, h_nearest);

    struct ExpSlice {
        int64_t exp_id;
        int64_t row_off;  // offset into f32_data / new_data
        int64_t n_rows;
    };
    std::vector<ExpSlice> slices;
    for (int64_t row = 0; row < nrows; ) {
        const int64_t row_global = first_row + row;
        const int64_t exp_id     = row_global / nrows_per_expert;
        const int64_t this_nrow  = std::min(nrows - row, nrows_per_expert - (row_global % nrows_per_expert));
        slices.push_back({ exp_id, row, this_nrow });
        row += this_nrow;
    }

    // Per-expert float count: 5 * n_per_row + 2 * n_per_row * r (u_col + u_col_t) + 2 * nb * r * r
    const size_t flt_per_exp = (size_t) (5 + 2 * r) * (size_t) n_per_row + 2u * (size_t) nb * rr;
    const int    n_cpu       = std::max(1, nthread);
    const int    n_gpus_all  = (int) pool.devs.size();

    const bool prof = std::getenv("LLAMA_QUANT_HIP_PROFILE") && std::getenv("LLAMA_QUANT_HIP_PROFILE")[0] != '0';
    auto now_ms = []() {
        using clk = std::chrono::steady_clock;
        return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
    };

    // Fast multi-GPU path for single-expert (dense) tensors: compute Woodbury tables ONCE on CPU,
    // then shard [0, nrows) across all available GPUs concurrently!
    if (slices.size() == 1 && n_gpus_all > 1 && nrows >= 1024) {
        const double tp0 = prof ? now_ms() : 0.0;
        QuantHipDev & d0 = pool.devs[0];
        if (!d0.h_exp_flt.resize(flt_per_exp)) { return false; }
        const size_t off_ve = 0;
        const size_t off_iv = off_ve + (size_t) n_per_row;
        const size_t off_hd = off_iv + (size_t) n_per_row;
        const size_t off_ih = off_hd + (size_t) n_per_row;
        const size_t off_uu = off_ih + (size_t) n_per_row;
        const size_t off_u  = off_uu + (size_t) n_per_row;
        const size_t off_ut = off_u  + (size_t) n_per_row * (size_t) r;
        const size_t off_m  = off_ut + (size_t) n_per_row * (size_t) r;
        const size_t off_a  = off_m  + (size_t) nb * rr;

        const int64_t exp_id = slices[0].exp_id;
        const bool valid = precomp_single_expert(
                imatrix + exp_id * n_per_row,
                cov_factors + exp_id * (int64_t) cov_rank * n_per_row,
                n_per_row, nb, r,
                d0.h_exp_flt.data() + off_ve, d0.h_exp_flt.data() + off_iv,
                d0.h_exp_flt.data() + off_hd, d0.h_exp_flt.data() + off_ih,
                d0.h_exp_flt.data() + off_uu, d0.h_exp_flt.data() + off_u,
                d0.h_exp_flt.data() + off_ut, d0.h_exp_flt.data() + off_m,
                d0.h_exp_flt.data() + off_a, n_cpu);
        const double t_pre_ms = prof ? (now_ms() - tp0) : 0.0;

        if (!valid) {
            ggml_quantize_chunk(new_type, f32_data, new_data, 0, nrows, n_per_row, imatrix + exp_id * n_per_row);
            if (out_size) { *out_size = (size_t) nrows * row_size; }
            return true;
        }

        const int used_gpus = std::min<int>(n_gpus_all, (int) ((nrows + 255) / 256));
        std::vector<uint8_t> gpu_ok((size_t) used_gpus, 0);
        auto dense_gpu_worker = [&](int g) {
            QuantHipDev & dv = pool.devs[(size_t) g];
            QuantDeviceGuard dg(dv.device_id);
            const int64_t r0 = (nrows * g) / used_gpus;
            const int64_t r1 = (nrows * (g + 1)) / used_gpus;
            const int64_t nr = r1 - r0;
            if (nr <= 0) { gpu_ok[g] = 1; return; }
            if (!hip_ok(hipMemcpyAsync(dv.d_values, values, (size_t) nbooks * (size_t) nlevels, hipMemcpyHostToDevice, dv.stream), "H2D values") ||
                !hip_ok(hipMemcpyAsync(dv.d_nearest, h_nearest, 512 * 16, hipMemcpyHostToDevice, dv.stream), "H2D nearest") ||
                !dv.h_row_to_exp.resize((size_t) nr)) {
                return;
            }
            for (int64_t k = 0; k < nr; ++k) { dv.h_row_to_exp[(size_t) k] = 0; }
            const size_t src_floats = (size_t) nr * (size_t) n_per_row;
            const size_t dst_bytes  = (size_t) nr * row_size;
            if (!dv.ensure_buffers(src_floats, dst_bytes, (size_t) nr, flt_per_exp) ||
                !hip_ok(hipMemcpyAsync(dv.d_src, f32_data + r0 * n_per_row, src_floats * sizeof(float), hipMemcpyHostToDevice, dv.stream), "H2D src") ||
                !hip_ok(hipMemcpyAsync(dv.d_row_to_exp, dv.h_row_to_exp.data(), (size_t) nr * sizeof(int32_t), hipMemcpyHostToDevice, dv.stream), "H2D row_to_exp") ||
                !hip_ok(hipMemcpyAsync(dv.d_exp_flt, d0.h_exp_flt.data(), flt_per_exp * sizeof(float), hipMemcpyHostToDevice, dv.stream), "H2D exp_flt")) {
                return;
            }
            const unsigned grid_x = (unsigned) ((nr + ZNQ_ROWS_PER_BLK - 1) / ZNQ_ROWS_PER_BLK);
            launch_znq_hessian_quantize(
                    grid_x, dv.stream,
                    dv.d_src, dv.d_dst, dv.d_row_to_exp,
                    dv.d_exp_flt + off_ve, dv.d_exp_flt + off_iv, dv.d_exp_flt + off_hd,
                    dv.d_exp_flt + off_ih, dv.d_exp_flt + off_uu, dv.d_exp_flt + off_u,
                    dv.d_exp_flt + off_ut, dv.d_exp_flt + off_m,  dv.d_exp_flt + off_a,
                    dv.d_values, dv.d_nearest,
                    nr, n_per_row, nb, r, group, bits, sbits, header, block_size, row_size, scale_mode);
            if (!hip_ok(hipMemcpyAsync((uint8_t *) new_data + (size_t) r0 * row_size, dv.d_dst, dst_bytes, hipMemcpyDeviceToHost, dv.stream), "D2H dst") ||
                !hip_ok(hipStreamSynchronize(dv.stream), "sync dense multi-gpu")) {
                return;
            }
            gpu_ok[g] = 1;
        };

        const double tg0 = prof ? now_ms() : 0.0;
        std::vector<std::thread> gthreads;
        gthreads.reserve((size_t) (used_gpus - 1));
        for (int g = 1; g < used_gpus; ++g) { gthreads.emplace_back(dense_gpu_worker, g); }
        dense_gpu_worker(0);
        for (auto & th : gthreads) { th.join(); }
        for (int g = 0; g < used_gpus; ++g) { if (!gpu_ok[g]) { return false; } }
        if (prof) {
            std::fprintf(stderr, "[quant-hip] %s nrows=%lld k=%lld r=%d exps=1 (%d GPUs): pre=%.1fms gpu=%.1fms\n",
                    ggml_type_name(new_type), (long long) nrows, (long long) n_per_row, (int) r, used_gpus,
                    t_pre_ms, now_ms() - tg0);
        }
        if (out_size) { *out_size = (size_t) nrows * row_size; }
        return true;
    }

    // Multi-GPU (or single-GPU) worker over a contiguous sub-range of slices[s_begin .. s_end)
    const int used_gpus = (int) std::min<size_t>((size_t) n_gpus_all, slices.size());
    std::vector<uint8_t> gpu_ok((size_t) used_gpus, 0);
    std::vector<double>  prof_pre((size_t) used_gpus, 0.0), prof_h2d((size_t) used_gpus, 0.0),
                         prof_kern((size_t) used_gpus, 0.0), prof_d2h((size_t) used_gpus, 0.0);

    auto run_gpu_range = [&](int g) {
        QuantHipDev & dv = pool.devs[(size_t) g];
        QuantDeviceGuard dg(dv.device_id);

        const size_t s_begin = (slices.size() * (size_t) g) / (size_t) used_gpus;
        const size_t s_end   = (slices.size() * (size_t) (g + 1)) / (size_t) used_gpus;
        const size_t s_cnt   = s_end - s_begin;
        if (s_cnt == 0) { gpu_ok[g] = 1; return; }

        if (!hip_ok(hipMemcpyAsync(dv.d_values, values, (size_t) nbooks * (size_t) nlevels, hipMemcpyHostToDevice, dv.stream), "H2D values") ||
            !hip_ok(hipMemcpyAsync(dv.d_nearest, h_nearest, 512 * 16, hipMemcpyHostToDevice, dv.stream), "H2D nearest")) {
            return;
        }

        const size_t target_bytes = 512ULL << 20;
        size_t max_batch_exps = 1;
        {
            const size_t bytes_per_exp =
                flt_per_exp * sizeof(float) +
                (size_t) slices[s_begin].n_rows * ((size_t) n_per_row * sizeof(float) + row_size + sizeof(int32_t));
            if (bytes_per_exp > 0 && target_bytes > bytes_per_exp) {
                max_batch_exps = std::min<size_t>(s_cnt, std::max<size_t>(1, target_bytes / bytes_per_exp));
            }
        }

        const int local_cpu = std::max(1, n_cpu / used_gpus);
        std::vector<uint8_t> h_exp_valid;

        for (size_t b0 = s_begin; b0 < s_end; b0 += max_batch_exps) {
            const size_t b_cnt = std::min(max_batch_exps, s_end - b0);

            int64_t batch_rows = 0;
            for (size_t i = 0; i < b_cnt; ++i) { batch_rows += slices[b0 + i].n_rows; }
            const int64_t batch_row_off = slices[b0].row_off;

            if (!dv.h_exp_flt.resize(b_cnt * flt_per_exp) ||
                !dv.h_row_to_exp.resize((size_t) batch_rows)) {
                return;
            }
            h_exp_valid.assign(b_cnt, 0);

            const size_t off_ve = 0;
            const size_t off_iv = off_ve + b_cnt * (size_t) n_per_row;
            const size_t off_hd = off_iv + b_cnt * (size_t) n_per_row;
            const size_t off_ih = off_hd + b_cnt * (size_t) n_per_row;
            const size_t off_uu = off_ih + b_cnt * (size_t) n_per_row;
            const size_t off_u  = off_uu + b_cnt * (size_t) n_per_row;
            const size_t off_ut = off_u  + b_cnt * (size_t) n_per_row * (size_t) r;
            const size_t off_m  = off_ut + b_cnt * (size_t) n_per_row * (size_t) r;
            const size_t off_a  = off_m  + b_cnt * (size_t) nb * rr;

            const double tp0 = prof ? now_ms() : 0.0;
            if (b_cnt == 1) {
                const int64_t exp_id = slices[b0].exp_id;
                h_exp_valid[0] = precomp_single_expert(
                        imatrix + exp_id * n_per_row,
                        cov_factors + exp_id * (int64_t) cov_rank * n_per_row,
                        n_per_row, nb, r,
                        dv.h_exp_flt.data() + off_ve, dv.h_exp_flt.data() + off_iv,
                        dv.h_exp_flt.data() + off_hd, dv.h_exp_flt.data() + off_ih,
                        dv.h_exp_flt.data() + off_uu, dv.h_exp_flt.data() + off_u,
                        dv.h_exp_flt.data() + off_ut, dv.h_exp_flt.data() + off_m,
                        dv.h_exp_flt.data() + off_a, local_cpu) ? 1 : 0;
            } else {
                const int used_threads = (int) std::min<size_t>((size_t) local_cpu, b_cnt);
                auto precomp_worker = [&](int tid) {
                    for (size_t i = (size_t) tid; i < b_cnt; i += (size_t) used_threads) {
                        const int64_t exp_id = slices[b0 + i].exp_id;
                        h_exp_valid[i] = precomp_single_expert(
                                imatrix + exp_id * n_per_row,
                                cov_factors + exp_id * (int64_t) cov_rank * n_per_row,
                                n_per_row, nb, r,
                                dv.h_exp_flt.data() + off_ve + i * (size_t) n_per_row,
                                dv.h_exp_flt.data() + off_iv + i * (size_t) n_per_row,
                                dv.h_exp_flt.data() + off_hd + i * (size_t) n_per_row,
                                dv.h_exp_flt.data() + off_ih + i * (size_t) n_per_row,
                                dv.h_exp_flt.data() + off_uu + i * (size_t) n_per_row,
                                dv.h_exp_flt.data() + off_u  + i * (size_t) n_per_row * (size_t) r,
                                dv.h_exp_flt.data() + off_ut + i * (size_t) n_per_row * (size_t) r,
                                dv.h_exp_flt.data() + off_m  + i * (size_t) nb * rr,
                                dv.h_exp_flt.data() + off_a  + i * (size_t) nb * rr,
                                1) ? 1 : 0;
                    }
                };
                if (used_threads <= 1) {
                    precomp_worker(0);
                } else {
                    std::vector<std::thread> threads;
                    threads.reserve((size_t) (used_threads - 1));
                    for (int t = 1; t < used_threads; ++t) { threads.emplace_back(precomp_worker, t); }
                    precomp_worker(0);
                    for (auto & th : threads) { th.join(); }
                }
            }
            if (prof) { prof_pre[g] += now_ms() - tp0; }

            int64_t rpos = 0;
            bool any_valid = false;
            for (size_t i = 0; i < b_cnt; ++i) {
                const int32_t tag = h_exp_valid[i] ? (int32_t) i : -1;
                if (tag >= 0) { any_valid = true; }
                for (int64_t k = 0; k < slices[b0 + i].n_rows; ++k) {
                    dv.h_row_to_exp[(size_t) (rpos++)] = tag;
                }
            }

            const size_t src_floats = (size_t) batch_rows * (size_t) n_per_row;
            const size_t dst_bytes  = (size_t) batch_rows * row_size;
            if (any_valid) {
                if (!dv.ensure_buffers(src_floats, dst_bytes, (size_t) batch_rows, dv.h_exp_flt.size())) {
                    return;
                }
                const double th0 = prof ? now_ms() : 0.0;
                if (!hip_ok(hipMemcpyAsync(dv.d_src, f32_data + batch_row_off * n_per_row, src_floats * sizeof(float), hipMemcpyHostToDevice, dv.stream), "H2D src") ||
                    !hip_ok(hipMemcpyAsync(dv.d_row_to_exp, dv.h_row_to_exp.data(), (size_t) batch_rows * sizeof(int32_t), hipMemcpyHostToDevice, dv.stream), "H2D row_to_exp") ||
                    !hip_ok(hipMemcpyAsync(dv.d_exp_flt, dv.h_exp_flt.data(), dv.h_exp_flt.size() * sizeof(float), hipMemcpyHostToDevice, dv.stream), "H2D exp_flt")) {
                    return;
                }
                if (prof) { (void) hipStreamSynchronize(dv.stream); prof_h2d[g] += now_ms() - th0; }

                const double tk0 = prof ? now_ms() : 0.0;
                const unsigned grid_x = (unsigned) ((batch_rows + ZNQ_ROWS_PER_BLK - 1) / ZNQ_ROWS_PER_BLK);
                launch_znq_hessian_quantize(
                        grid_x, dv.stream,
                        dv.d_src, dv.d_dst, dv.d_row_to_exp,
                        dv.d_exp_flt + off_ve, dv.d_exp_flt + off_iv, dv.d_exp_flt + off_hd,
                        dv.d_exp_flt + off_ih, dv.d_exp_flt + off_uu, dv.d_exp_flt + off_u,
                        dv.d_exp_flt + off_ut, dv.d_exp_flt + off_m,  dv.d_exp_flt + off_a,
                        dv.d_values, dv.d_nearest,
                        batch_rows, n_per_row, nb, r, group, bits, sbits, header, block_size, row_size, scale_mode);
                if (prof) { (void) hipStreamSynchronize(dv.stream); prof_kern[g] += now_ms() - tk0; }

                const double td0 = prof ? now_ms() : 0.0;
                if (!hip_ok(hipMemcpyAsync((uint8_t *) new_data + (size_t) batch_row_off * row_size, dv.d_dst, dst_bytes, hipMemcpyDeviceToHost, dv.stream), "D2H dst") ||
                    !hip_ok(hipStreamSynchronize(dv.stream), "sync quant")) {
                    return;
                }
                if (prof) { prof_d2h[g] += now_ms() - td0; }
            }

            // Handle any degenerate experts (sum_u2 <= 1e-4 * sum_ex2) on CPU via standard fallback
            for (size_t i = 0; i < b_cnt; ++i) {
                if (!h_exp_valid[i]) {
                    const auto & sl = slices[b0 + i];
                    const float * im_e = imatrix + sl.exp_id * n_per_row;
                    ggml_quantize_chunk(new_type,
                            f32_data + sl.row_off * n_per_row,
                            (uint8_t *) new_data + (size_t) sl.row_off * row_size,
                            0, sl.n_rows, n_per_row, im_e);
                }
            }
        }
        gpu_ok[g] = 1;
    };

    if (used_gpus <= 1) {
        run_gpu_range(0);
    } else {
        std::vector<std::thread> gthreads;
        gthreads.reserve((size_t) (used_gpus - 1));
        for (int g = 1; g < used_gpus; ++g) { gthreads.emplace_back(run_gpu_range, g); }
        run_gpu_range(0);
        for (auto & th : gthreads) { th.join(); }
    }
    for (int g = 0; g < used_gpus; ++g) { if (!gpu_ok[g]) { return false; } }

    if (prof) {
        std::fprintf(stderr, "[quant-hip] %s nrows=%lld k=%lld r=%d exps=%zu (%d GPUs): pre=%.1fms h2d=%.1fms kern=%.1fms d2h=%.1fms\n",
                ggml_type_name(new_type), (long long) nrows, (long long) n_per_row, (int) r, slices.size(), used_gpus,
                prof_pre[0], prof_h2d[0], prof_kern[0], prof_d2h[0]);
    }
    if (out_size) {
        *out_size = (size_t) nrows * row_size;
    }
    return true;
}

#else

bool llama_quantize_znq_hip(
        ggml_type, const float *, void *, int64_t, int64_t, int64_t, int64_t,
        const float *, const float *, int32_t, int, size_t *, bool) {
    return false;
}

#endif // LLAMA_QUANT_USE_HIP
