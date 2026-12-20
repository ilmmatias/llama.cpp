#include "top-k-hip.cuh"
#include "common-reduce.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {

static __device__ __forceinline__ uint32_t top_k_hip_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    return (bits & 0x80000000U) != 0 ? ~bits : bits | 0x80000000U;
}

static __device__ __forceinline__ float top_k_hip_ordered_to_float(uint32_t ord) {
    const uint32_t bits = (ord & 0x80000000U) != 0 ? (ord & 0x7FFFFFFFU) : ~ord;
    return __uint_as_float(bits);
}

template <int BLOCK_SIZE, int NWARPS>
static __device__ __forceinline__ void top_k_reduce_hist_pass(
        const uint32_t * __restrict__ hist,
        uint32_t * __restrict__ warp_sums,
        uint32_t * __restrict__ warp_offs,
        uint32_t & win_bin_s,
        uint32_t & win_gt_cnt_s,
        uint32_t & win_bin_cnt_s,
        int pass,
        uint32_t rem_rank,
        int tid,
        int warp,
        int lane) {
    const int n_active = (pass == 2) ? 1024 : 2048;
    const int bpt      = n_active / BLOCK_SIZE;
    uint32_t c[8] = {};
    uint32_t t_sum = 0;
    const int top_bin = n_active - 1;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j < bpt) {
            const uint32_t cnt = hist[top_bin - (tid * bpt + j)];
            c[j] = cnt;
            t_sum += cnt;
        }
    }

    const uint32_t w_inc = warp_prefix_inclusive_sum<uint32_t, 32>(t_sum);
    if (lane == 31) {
        warp_sums[warp] = w_inc;
    }
    __syncthreads();

    if (warp == 0) {
        const uint32_t ws = (lane < NWARPS) ? warp_sums[lane] : 0U;
        const uint32_t ws_inc = warp_prefix_inclusive_sum<uint32_t, NWARPS>(ws);
        if (lane < NWARPS) {
            warp_offs[lane] = ws_inc - ws;
        }
    }
    __syncthreads();

    const uint32_t base = warp_offs[warp] + (w_inc - t_sum);
    if (base < rem_rank && base + t_sum >= rem_rank) {
        uint32_t run = base;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < bpt && run + c[j] >= rem_rank) {
                win_bin_s     = (uint32_t) (top_bin - (tid * bpt + j));
                win_gt_cnt_s  = run;
                win_bin_cnt_s = c[j];
                break;
            }
            run += c[j];
        }
    }
    __syncthreads();
}

template <bool WRITE_VALS, bool HAS_MAP, int NWARPS>
static __device__ __forceinline__ void top_k_emit_chunk_ord(
        const uint32_t ords[4],
        const int64_t lcols[4],
        int n_valid,
        uint32_t thresh_gt,
        bool need_ties,
        int greater_total,
        uint32_t rem_rank,
        int64_t col_begin,
        const int * __restrict__ idx_map,
        float * __restrict__ out_v,
        int * __restrict__ out_i,
        uint32_t * __restrict__ warp_sums,
        uint32_t * __restrict__ warp_offs,
        uint32_t & gt_written_s,
        uint32_t & eq_written_s,
        uint32_t & tile_gt_base_s,
        uint32_t & tile_eq_base_s,
        int warp,
        int lane) {
    bool is_gt[4] = {false, false, false, false};
    bool is_eq[4] = {false, false, false, false};
    int c_gt = 0;
    int c_eq = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j < n_valid) {
            const uint32_t ord = ords[j];
            const bool gt = need_ties ? (ord > thresh_gt) : (ord >= thresh_gt);
            const bool eq = need_ties && (ord == thresh_gt);
            is_gt[j] = gt;
            is_eq[j] = eq;
            c_gt += gt ? 1 : 0;
            c_eq += eq ? 1 : 0;
        }
    }

    const uint32_t packed = ((uint32_t) c_gt << 16) | (uint32_t) c_eq;
    const uint32_t w_inc  = warp_prefix_inclusive_sum<uint32_t, 32>(packed);
    if (lane == 31) {
        warp_sums[warp] = w_inc;
    }
    __syncthreads();

    if (warp == 0) {
        const uint32_t ws = (lane < NWARPS) ? warp_sums[lane] : 0U;
        const uint32_t ws_inc = warp_prefix_inclusive_sum<uint32_t, NWARPS>(ws);
        if (lane < NWARPS) {
            warp_offs[lane] = ws_inc - ws;
        }
        if (lane == NWARPS - 1) {
            tile_gt_base_s  = gt_written_s;
            tile_eq_base_s  = eq_written_s;
            gt_written_s   += (ws_inc >> 16);
            eq_written_s   += (ws_inc & 0xFFFFU);
        }
    }
    __syncthreads();

    const uint32_t my_base = warp_offs[warp] + (w_inc - packed);
    int gt_pos = (int) tile_gt_base_s + (int) (my_base >> 16);
    int eq_pos = (int) tile_eq_base_s + (int) (my_base & 0xFFFFU);

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (is_gt[j]) {
            if (gt_pos < greater_total) {
                const int64_t lc = lcols[j];
                if constexpr (WRITE_VALS) {
                    out_v[gt_pos] = top_k_hip_ordered_to_float(ords[j]);
                }
                out_i[gt_pos] = HAS_MAP ? idx_map[lc] : (int) (col_begin + lc);
            }
            ++gt_pos;
        } else if (is_eq[j]) {
            if (eq_pos < (int) rem_rank) {
                const int out_slot = greater_total + eq_pos;
                const int64_t lc = lcols[j];
                if constexpr (WRITE_VALS) {
                    out_v[out_slot] = top_k_hip_ordered_to_float(ords[j]);
                }
                out_i[out_slot] = HAS_MAP ? idx_map[lc] : (int) (col_begin + lc);
            }
            ++eq_pos;
        }
    }
}

// Register-cached 3-pass (11+11+10 bit) radix select for slices with len <= BLOCK_SIZE * 16.
// Reads global memory once total; Pass 1, Pass 2, and Gather operate entirely from VGPRs.
template <bool WRITE_VALS, bool HAS_MAP, int BLOCK_SIZE>
static __global__ void __launch_bounds__(BLOCK_SIZE, BLOCK_SIZE == 256 ? 4 : 1) top_k_rdna2_reg_kernel(
        const float * __restrict__ src,
        const int * __restrict__ idx_map_all,
        float * __restrict__ dst_vals,
        int * __restrict__ dst_idxs,
        int64_t ncols,
        int64_t k,
        int parts_per_row) {
    constexpr int NBINS  = 2048;
    constexpr int NWARPS = BLOCK_SIZE / 32;
    constexpr int MAX_T  = (BLOCK_SIZE == 1024) ? 5 : 4;

    const int64_t bid = (int64_t) blockIdx.x;
    const int64_t row = (parts_per_row == 1) ? bid : (bid / parts_per_row);
    const int part    = (parts_per_row == 1) ? 0   : (int) (bid % parts_per_row);

    const int64_t col_begin = (parts_per_row == 1) ? 0     : (((ncols * part) / parts_per_row) & ~3LL);
    const int64_t col_end   = (parts_per_row == 1 || part + 1 == parts_per_row) ? ncols : (((ncols * (part + 1)) / parts_per_row) & ~3LL);
    const int64_t len       = col_end - col_begin;
    const float * ptr       = src + row * ncols + col_begin;
    const int * idx_map     = HAS_MAP ? (idx_map_all + row * ncols + col_begin) : nullptr;

    float * out_v = WRITE_VALS ? (dst_vals + bid * k) : nullptr;
    int *   out_i = dst_idxs + bid * k;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (len <= k) {
        for (int64_t c = tid; c < len; c += BLOCK_SIZE) {
            if constexpr (WRITE_VALS) {
                out_v[c] = ptr[c];
            }
            out_i[c] = HAS_MAP ? idx_map[c] : (int) (col_begin + c);
        }
        return;
    }

    __shared__ uint32_t hist[NBINS];
    __shared__ uint32_t warp_sums[NWARPS];
    __shared__ uint32_t warp_offs[NWARPS];
    __shared__ uint32_t win_bin_s;
    __shared__ uint32_t win_gt_cnt_s;
    __shared__ uint32_t win_bin_cnt_s;
    __shared__ uint32_t gt_written_s;
    __shared__ uint32_t eq_written_s;
    __shared__ uint32_t tile_gt_base_s;
    __shared__ uint32_t tile_eq_base_s;

    uint32_t reg_ord[MAX_T][4];
    uint8_t  reg_n[MAX_T];
    const int n_tiles = (int) ((len + (int64_t) BLOCK_SIZE * 4 - 1) / ((int64_t) BLOCK_SIZE * 4));
    const bool aligned16 = ((uintptr_t) ptr & 15U) == 0;

    for (int idx = tid; idx < 2048; idx += BLOCK_SIZE) {
        hist[idx] = 0;
    }
    __syncthreads();

    for (int t = 0; t < n_tiles; ++t) {
        const int64_t c0 = ((int64_t) t * BLOCK_SIZE + tid) * 4;
        int nv = 0;
        uint32_t o0 = 0, o1 = 0, o2 = 0, o3 = 0;
        if (c0 + 4 <= len) {
            nv = 4;
            if (aligned16) {
                const float4 v = *reinterpret_cast<const float4 *>(ptr + c0);
                o0 = top_k_hip_float_to_ordered(v.x);
                o1 = top_k_hip_float_to_ordered(v.y);
                o2 = top_k_hip_float_to_ordered(v.z);
                o3 = top_k_hip_float_to_ordered(v.w);
            } else {
                o0 = top_k_hip_float_to_ordered(ptr[c0 + 0]);
                o1 = top_k_hip_float_to_ordered(ptr[c0 + 1]);
                o2 = top_k_hip_float_to_ordered(ptr[c0 + 2]);
                o3 = top_k_hip_float_to_ordered(ptr[c0 + 3]);
            }
        } else if (c0 < len) {
            nv = (int) (len - c0);
            if (nv > 0) o0 = top_k_hip_float_to_ordered(ptr[c0 + 0]);
            if (nv > 1) o1 = top_k_hip_float_to_ordered(ptr[c0 + 1]);
            if (nv > 2) o2 = top_k_hip_float_to_ordered(ptr[c0 + 2]);
        }
        reg_ord[t][0] = o0;
        reg_ord[t][1] = o1;
        reg_ord[t][2] = o2;
        reg_ord[t][3] = o3;
        reg_n[t]      = (uint8_t) nv;

        const uint32_t b0 = o0 >> 21;
        const uint32_t b1 = o1 >> 21;
        const uint32_t b2 = o2 >> 21;
        const uint32_t b3 = o3 >> 21;
        const uint32_t r0 = __shfl(b0, 0);
        if (__all(nv == 4 && b0 == r0 && b1 == r0 && b2 == r0 && b3 == r0)) {
            if (lane == 0) {
                atomicAdd(&hist[r0], 128U);
            }
        } else {
            if (nv > 0) { atomicAdd(&hist[b0], 1U); }
            if (nv > 1) { atomicAdd(&hist[b1], 1U); }
            if (nv > 2) { atomicAdd(&hist[b2], 1U); }
            if (nv > 3) { atomicAdd(&hist[b3], 1U); }
        }
    }
    __syncthreads();

    uint32_t rem_rank      = (uint32_t) k;
    uint32_t prefix        = 0;
    uint32_t thresh_gt     = 0;
    bool     need_ties     = false;
    int      greater_total = (int) k;

    top_k_reduce_hist_pass<BLOCK_SIZE, NWARPS>(
            hist, warp_sums, warp_offs, win_bin_s, win_gt_cnt_s, win_bin_cnt_s,
            0, rem_rank, tid, warp, lane);
    prefix    = win_bin_s;
    rem_rank -= win_gt_cnt_s;

    if (rem_rank == win_bin_cnt_s) {
        thresh_gt     = prefix << 21;
        need_ties     = false;
        greater_total = (int) k;
    } else {
        for (int pass = 1; pass < 3; ++pass) {
            const int shift      = (pass == 1) ? 10 : 0;
            const int mask_shift = (pass == 1) ? 21 : 10;
            const int n_active   = (pass == 2) ? 1024 : 2048;
            const uint32_t target_parent = prefix;
            const uint32_t bin_mask      = (uint32_t) (n_active - 1);

            for (int idx = tid; idx < n_active; idx += BLOCK_SIZE) {
                hist[idx] = 0;
            }
            __syncthreads();

            for (int t = 0; t < n_tiles; ++t) {
                const int nv = reg_n[t];
                const bool m0 = (nv > 0) && ((reg_ord[t][0] >> mask_shift) == target_parent);
                const bool m1 = (nv > 1) && ((reg_ord[t][1] >> mask_shift) == target_parent);
                const bool m2 = (nv > 2) && ((reg_ord[t][2] >> mask_shift) == target_parent);
                const bool m3 = (nv > 3) && ((reg_ord[t][3] >> mask_shift) == target_parent);
                if (__all(!m0 && !m1 && !m2 && !m3)) {
                    continue;
                }
                if (m0) { atomicAdd(&hist[(reg_ord[t][0] >> shift) & bin_mask], 1U); }
                if (m1) { atomicAdd(&hist[(reg_ord[t][1] >> shift) & bin_mask], 1U); }
                if (m2) { atomicAdd(&hist[(reg_ord[t][2] >> shift) & bin_mask], 1U); }
                if (m3) { atomicAdd(&hist[(reg_ord[t][3] >> shift) & bin_mask], 1U); }
            }
            __syncthreads();

            top_k_reduce_hist_pass<BLOCK_SIZE, NWARPS>(
                    hist, warp_sums, warp_offs, win_bin_s, win_gt_cnt_s, win_bin_cnt_s,
                    pass, rem_rank, tid, warp, lane);
            const int bits_this_pass = (pass == 2) ? 10 : 11;
            prefix    = (prefix << bits_this_pass) | win_bin_s;
            rem_rank -= win_gt_cnt_s;

            if (rem_rank == win_bin_cnt_s) {
                thresh_gt     = prefix << shift;
                need_ties     = false;
                greater_total = (int) k;
                break;
            }
            if (pass == 2) {
                thresh_gt     = prefix;
                need_ties     = true;
                greater_total = (int) k - (int) rem_rank;
            }
        }
    }

    if (tid == 0) {
        gt_written_s = 0;
        eq_written_s = 0;
    }
    __syncthreads();

    for (int t = 0; t < n_tiles; ++t) {
        const int64_t c0 = ((int64_t) t * BLOCK_SIZE + tid) * 4;
        const int64_t lcols[4] = { c0, c0 + 1, c0 + 2, c0 + 3 };
        top_k_emit_chunk_ord<WRITE_VALS, HAS_MAP, NWARPS>(
                reg_ord[t], lcols, reg_n[t], thresh_gt, need_ties, greater_total, rem_rank,
                col_begin, idx_map, out_v, out_i, warp_sums, warp_offs,
                gt_written_s, eq_written_s, tile_gt_base_s, tile_eq_base_s, warp, lane);
        if (gt_written_s >= (uint32_t) greater_total && (!need_ties || eq_written_s >= rem_rank)) {
            return;
        }
    }
}

// Low-VGPR streaming 3-pass (11+11+10 bit) radix select for larger slices (keeps 4 WGs/CU occupancy).
template <bool WRITE_VALS, bool HAS_MAP>
static __global__ void __launch_bounds__(256, 4) top_k_rdna2_11_11_10_kernel(
        const float * __restrict__ src,
        const int * __restrict__ idx_map_all,
        float * __restrict__ dst_vals,
        int * __restrict__ dst_idxs,
        int64_t ncols,
        int64_t k,
        int parts_per_row) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int NBINS      = 2048;
    constexpr int NWARPS     = 8;

    const int64_t bid = (int64_t) blockIdx.x;
    const int64_t row = (parts_per_row == 1) ? bid : (bid / parts_per_row);
    const int part    = (parts_per_row == 1) ? 0   : (int) (bid % parts_per_row);

    const int64_t col_begin = (parts_per_row == 1) ? 0     : (((ncols * part) / parts_per_row) & ~3LL);
    const int64_t col_end   = (parts_per_row == 1 || part + 1 == parts_per_row) ? ncols : (((ncols * (part + 1)) / parts_per_row) & ~3LL);
    const int64_t len       = col_end - col_begin;
    const float * ptr       = src + row * ncols + col_begin;
    const int * idx_map     = HAS_MAP ? (idx_map_all + row * ncols + col_begin) : nullptr;

    float * out_v = WRITE_VALS ? (dst_vals + bid * k) : nullptr;
    int *   out_i = dst_idxs + bid * k;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (len <= k) {
        for (int64_t c = tid; c < len; c += BLOCK_SIZE) {
            if constexpr (WRITE_VALS) {
                out_v[c] = ptr[c];
            }
            out_i[c] = HAS_MAP ? idx_map[c] : (int) (col_begin + c);
        }
        return;
    }

    int head = ((16 - (int) ((uintptr_t) ptr & 15)) >> 2) & 3;
    if (head > len) {
        head = (int) len;
    }
    const int64_t body_len  = len - head;
    const int64_t n4        = body_len >> 2;
    const float4 * ptr4     = reinterpret_cast<const float4 *>(ptr + head);
    const int tail          = (int) (body_len & 3);
    const int64_t tail_base = head + n4 * 4;

    __shared__ uint32_t hist[NBINS];
    __shared__ uint32_t warp_sums[NWARPS];
    __shared__ uint32_t warp_offs[NWARPS];
    __shared__ uint32_t win_bin_s;
    __shared__ uint32_t win_gt_cnt_s;
    __shared__ uint32_t win_bin_cnt_s;
    __shared__ uint32_t gt_written_s;
    __shared__ uint32_t eq_written_s;
    __shared__ uint32_t tile_gt_base_s;
    __shared__ uint32_t tile_eq_base_s;

    uint32_t rem_rank      = (uint32_t) k;
    uint32_t prefix        = 0;
    uint32_t thresh_gt     = 0;
    bool     need_ties     = false;
    int      greater_total = (int) k;

    for (int pass = 0; pass < 3; ++pass) {
        const int shift      = (pass == 0) ? 21 : ((pass == 1) ? 10 : 0);
        const int mask_shift = (pass == 1) ? 21 : 10;
        const int n_active   = (pass == 2) ? 1024 : 2048;
        const uint32_t target_parent = prefix;

#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int idx = tid + j * BLOCK_SIZE;
            if (idx < n_active) {
                hist[idx] = 0;
            }
        }
        __syncthreads();

        if (tid < head) {
            const uint32_t ord = top_k_hip_float_to_ordered(ptr[tid]);
            if (pass == 0 || (ord >> mask_shift) == target_parent) {
                const uint32_t bin = (ord >> shift) & (uint32_t) (n_active - 1);
                atomicAdd(&hist[bin], 1U);
            }
        }

        for (int64_t i4 = tid; i4 < n4; i4 += BLOCK_SIZE) {
            const float4 v = ptr4[i4];
            const uint32_t o0 = top_k_hip_float_to_ordered(v.x);
            const uint32_t o1 = top_k_hip_float_to_ordered(v.y);
            const uint32_t o2 = top_k_hip_float_to_ordered(v.z);
            const uint32_t o3 = top_k_hip_float_to_ordered(v.w);
            const bool full_wave = (i4 - lane + 31) < n4;

            if (pass == 0) {
                const uint32_t b0 = o0 >> 21;
                const uint32_t b1 = o1 >> 21;
                const uint32_t b2 = o2 >> 21;
                const uint32_t b3 = o3 >> 21;
                const uint32_t r0 = __shfl(b0, 0);
                if (full_wave && __all(b0 == r0 && b1 == r0 && b2 == r0 && b3 == r0)) {
                    if (lane == 0) {
                        atomicAdd(&hist[r0], 128U);
                    }
                } else {
                    atomicAdd(&hist[b0], 1U);
                    atomicAdd(&hist[b1], 1U);
                    atomicAdd(&hist[b2], 1U);
                    atomicAdd(&hist[b3], 1U);
                }
            } else {
                const bool m0 = (o0 >> mask_shift) == target_parent;
                const bool m1 = (o1 >> mask_shift) == target_parent;
                const bool m2 = (o2 >> mask_shift) == target_parent;
                const bool m3 = (o3 >> mask_shift) == target_parent;
                if (full_wave && __all(!m0 && !m1 && !m2 && !m3)) {
                    continue;
                }
                const uint32_t bin_mask = (uint32_t) (n_active - 1);
                if (m0) { atomicAdd(&hist[(o0 >> shift) & bin_mask], 1U); }
                if (m1) { atomicAdd(&hist[(o1 >> shift) & bin_mask], 1U); }
                if (m2) { atomicAdd(&hist[(o2 >> shift) & bin_mask], 1U); }
                if (m3) { atomicAdd(&hist[(o3 >> shift) & bin_mask], 1U); }
            }
        }

        if (tid < tail) {
            const uint32_t ord = top_k_hip_float_to_ordered(ptr[tail_base + tid]);
            if (pass == 0 || (ord >> mask_shift) == target_parent) {
                const uint32_t bin = (ord >> shift) & (uint32_t) (n_active - 1);
                atomicAdd(&hist[bin], 1U);
            }
        }
        __syncthreads();

        top_k_reduce_hist_pass<BLOCK_SIZE, NWARPS>(
                hist, warp_sums, warp_offs, win_bin_s, win_gt_cnt_s, win_bin_cnt_s,
                pass, rem_rank, tid, warp, lane);

        const int bits_this_pass = (pass == 2) ? 10 : 11;
        prefix    = (prefix << bits_this_pass) | win_bin_s;
        rem_rank -= win_gt_cnt_s;

        if (rem_rank == win_bin_cnt_s) {
            thresh_gt     = prefix << shift;
            need_ties     = false;
            greater_total = (int) k;
            break;
        }
        if (pass == 2) {
            thresh_gt     = prefix;
            need_ties     = true;
            greater_total = (int) k - (int) rem_rank;
        }
    }

    if (tid == 0) {
        gt_written_s = 0;
        eq_written_s = 0;
    }
    __syncthreads();

    if (head > 0) {
        uint32_t ords[4]  = {};
        int64_t  lcols[4] = {};
        int      n_valid  = 0;
        if (tid < head) {
            ords[0]  = top_k_hip_float_to_ordered(ptr[tid]);
            lcols[0] = tid;
            n_valid  = 1;
        }
        top_k_emit_chunk_ord<WRITE_VALS, HAS_MAP, NWARPS>(
                ords, lcols, n_valid, thresh_gt, need_ties, greater_total, rem_rank,
                col_begin, idx_map, out_v, out_i, warp_sums, warp_offs,
                gt_written_s, eq_written_s, tile_gt_base_s, tile_eq_base_s, warp, lane);
        if (gt_written_s >= (uint32_t) greater_total && (!need_ties || eq_written_s >= rem_rank)) {
            return;
        }
    }

    for (int64_t b4 = 0; b4 < n4; b4 += BLOCK_SIZE) {
        const int64_t i4 = b4 + tid;
        uint32_t ords[4]  = {};
        int64_t  lcols[4] = {};
        int      n_valid  = 0;
        if (i4 < n4) {
            const float4 v = ptr4[i4];
            const int64_t c0 = (int64_t) head + i4 * 4;
            ords[0] = top_k_hip_float_to_ordered(v.x);
            ords[1] = top_k_hip_float_to_ordered(v.y);
            ords[2] = top_k_hip_float_to_ordered(v.z);
            ords[3] = top_k_hip_float_to_ordered(v.w);
            lcols[0] = c0; lcols[1] = c0 + 1; lcols[2] = c0 + 2; lcols[3] = c0 + 3;
            n_valid = 4;
        }
        top_k_emit_chunk_ord<WRITE_VALS, HAS_MAP, NWARPS>(
                ords, lcols, n_valid, thresh_gt, need_ties, greater_total, rem_rank,
                col_begin, idx_map, out_v, out_i, warp_sums, warp_offs,
                gt_written_s, eq_written_s, tile_gt_base_s, tile_eq_base_s, warp, lane);
        if (gt_written_s >= (uint32_t) greater_total && (!need_ties || eq_written_s >= rem_rank)) {
            return;
        }
    }

    if (tail > 0) {
        uint32_t ords[4]  = {};
        int64_t  lcols[4] = {};
        int      n_valid  = 0;
        if (tid < tail) {
            ords[0]  = top_k_hip_float_to_ordered(ptr[tail_base + tid]);
            lcols[0] = tail_base + tid;
            n_valid  = 1;
        }
        top_k_emit_chunk_ord<WRITE_VALS, HAS_MAP, NWARPS>(
                ords, lcols, n_valid, thresh_gt, need_ties, greater_total, rem_rank,
                col_begin, idx_map, out_v, out_i, warp_sums, warp_offs,
                gt_written_s, eq_written_s, tile_gt_base_s, tile_eq_base_s, warp, lane);
    }
}

} // namespace

bool ggml_cuda_top_k_hip(
        ggml_backend_cuda_context & ctx,
        const float * src,
        int * dst,
        int64_t ncols,
        int64_t nrows,
        int64_t k,
        ggml_cuda_pool & pool,
        cudaStream_t stream) {
#if !defined(GGML_USE_HIP)
    GGML_UNUSED(ctx);
    GGML_UNUSED(src);
    GGML_UNUSED(dst);
    GGML_UNUSED(ncols);
    GGML_UNUSED(nrows);
    GGML_UNUSED(k);
    GGML_UNUSED(pool);
    GGML_UNUSED(stream);
    return false;
#else
    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    if (warp_size != 32 || GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        return false;
    }

    if (k <= 1 || ncols <= 1024 || k >= ncols || nrows <= 0) {
        return false;
    }

    // Single-launch 1024-thread register-cached radix select for low-row decode up to 20480 cols
    // (covers padded 64k QSA context where n_blocks = 16448): eliminates Split-K Stage-2 overhead.
    if (nrows <= 4 && ncols >= 2048 && ncols <= 20480 && (ncols <= 8192 || k >= 64)) {
        top_k_rdna2_reg_kernel<false, false, 1024><<<(unsigned) nrows, 1024, 0, stream>>>(
            src, nullptr, nullptr, dst, ncols, k, 1);
        return true;
    }

    // Small-nrows decode/low-batch Split-K (2 launches total instead of 6-8 nary launches).
    if (nrows < 40 && ncols >= 4096) {
        const bool    wide_s2   = nrows <= 4;
        const int64_t min_slice = std::max<int64_t>(2 * k, 1024);
        const int64_t max_parts = ncols / min_slice;
        const int64_t target_p  = std::max<int64_t>(1, 160 / nrows);
        const int64_t reg_s2_p  = wide_s2 ? std::max<int64_t>(4, 20480 / k) : 32LL;
        const int64_t bal_p     = std::max<int64_t>(4, (int64_t) std::sqrt((double) ((wide_s2 ? 4 : 1) * ncols) / (double) k));
        const int     parts     = (int) std::min<int64_t>({32LL, max_parts, target_p, reg_s2_p, bal_p});

        if (parts >= 4) {
            const int64_t tmp_elems = nrows * parts * k;
            ggml_cuda_pool_alloc<float> tmp_vals(pool, tmp_elems);
            ggml_cuda_pool_alloc<int>   tmp_idxs(pool, tmp_elems);

            const int64_t stage1_blocks    = nrows * parts;
            const int64_t max_stage1_slice = (ncols + parts - 1) / parts + 4;
            if (max_stage1_slice <= 4096) {
                top_k_rdna2_reg_kernel<true, false, 256><<<(unsigned) stage1_blocks, 256, 0, stream>>>(
                    src, nullptr, tmp_vals.get(), tmp_idxs.get(), ncols, k, parts);
            } else {
                top_k_rdna2_11_11_10_kernel<true, false><<<(unsigned) stage1_blocks, 256, 0, stream>>>(
                    src, nullptr, tmp_vals.get(), tmp_idxs.get(), ncols, k, parts);
            }

            const int64_t stage2_ncols = (int64_t) parts * k;
            if (wide_s2 && stage2_ncols >= 1024 && stage2_ncols <= 20480) {
                top_k_rdna2_reg_kernel<false, true, 1024><<<(unsigned) nrows, 1024, 0, stream>>>(
                    tmp_vals.get(), tmp_idxs.get(), nullptr, dst, stage2_ncols, k, 1);
            } else if (stage2_ncols <= 4096) {
                top_k_rdna2_reg_kernel<false, true, 256><<<(unsigned) nrows, 256, 0, stream>>>(
                    tmp_vals.get(), tmp_idxs.get(), nullptr, dst, stage2_ncols, k, 1);
            } else {
                top_k_rdna2_11_11_10_kernel<false, true><<<(unsigned) nrows, 256, 0, stream>>>(
                    tmp_vals.get(), tmp_idxs.get(), nullptr, dst, stage2_ncols, k, 1);
            }
            return true;
        }
    }

    // Single-launch row-per-block radix select for prefill / high-nrows / small-ratio slices.
    if (nrows >= 16 || ncols >= 2048) {
        if (ncols <= 4096) {
            top_k_rdna2_reg_kernel<false, false, 256><<<(unsigned) nrows, 256, 0, stream>>>(
                src, nullptr, nullptr, dst, ncols, k, 1);
        } else {
            top_k_rdna2_11_11_10_kernel<false, false><<<(unsigned) nrows, 256, 0, stream>>>(
                src, nullptr, nullptr, dst, ncols, k, 1);
        }
        return true;
    }

    return false;
#endif
}
