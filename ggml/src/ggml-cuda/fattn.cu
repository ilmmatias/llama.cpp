#include "common.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "fattn-tile.cuh"
#include "fattn-vec.cuh"
#include "fattn.cuh"
#include "fill.cuh"

#ifdef GGML_USE_HIP
#    include <hipcub/hipcub.hpp>
namespace fattn_cub = hipcub;
#elif defined(GGML_CUDA_USE_CUB)
#    include <cub/cub.cuh>
namespace fattn_cub = cub;
#endif // GGML_USE_HIP

template <typename index_t, bool has_selected>
static __global__ void flash_attn_scatter_selection_mask(
        const char * selected,
        const half * mask,
        const int32_t * positions,
        half * dst,
        const int n_kv,
        const int width,
        const int first,
        const size_t column_stride_selected,
        const size_t query_stride_selected,
        const size_t query_stride_mask,
        const size_t query_stride_dst) {
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    const int query = first + blockIdx.y;

    if (column >= width) {
        return;
    }

    index_t row = column;
    if constexpr (has_selected) {
        row = *(const index_t *) (selected + query * query_stride_selected + column * column_stride_selected);
    }
    if (row < 0 || row >= n_kv) {
        return;
    }

    half value;
    if (positions) {
        const bool visible = ggml_qsa_is_visible(positions, n_kv, row, query);
        value = __float2half(visible ? 0.0f : -INFINITY);
    } else {
        value = mask[query * query_stride_mask + row];
    }

    dst[blockIdx.y * query_stride_dst + row] = value;
}

void ggml_cuda_flash_attn_ext_materialize_mask(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * dst,
        ggml_tensor * mask,
        int first,
        int n_queries) {
    const ggml_tensor * selected  = dst->src[8];
    const ggml_tensor * base_mask = dst->src[3];
    const int32_t * positions = nullptr;
    const half * mask_data = nullptr;
    size_t query_stride_mask = 0;

    if (dst->src[9]) {
        positions = (const int32_t *) dst->src[9]->data;
    }
    if (base_mask) {
        mask_data = (const half *) base_mask->data;
        query_stride_mask = base_mask->nb[1] / sizeof(half);
    }

    mask->ne[1] = GGML_PAD(n_queries, GGML_CUDA_QSA_MASK_QUERY_PAD);
    mask->nb[2] = mask->ne[1] * mask->nb[1];
    mask->nb[3] = mask->nb[2];

    ggml_set_op_params_f32(mask, 0, -INFINITY);
    ggml_cuda_op_fill(ctx, mask);

    auto kernel = flash_attn_scatter_selection_mask<int32_t, false>;
    if (selected) {
        if (selected->type == GGML_TYPE_I64) {
            kernel = flash_attn_scatter_selection_mask<int64_t, true>;
        } else {
            kernel = flash_attn_scatter_selection_mask<int32_t, true>;
        }
    }

    const int width = selected ? selected->ne[0] : dst->src[1]->ne[1];
    const dim3 block_dim(256, 1, 1);
    const dim3 blocks_num((width + block_dim.x - 1) / block_dim.x, n_queries, 1);
    const ggml_cuda_kernel_launch_params launch_params(blocks_num, block_dim, 0, ctx.stream());

    ggml_cuda_kernel_launch(kernel, launch_params,
            selected ? (const char *) selected->data : nullptr, mask_data, positions, (half *) mask->data,
            (int) dst->src[1]->ne[1], width, first,
            selected ? selected->nb[0] : 0, selected ? selected->nb[1] : 0,
            query_stride_mask, mask->nb[1] / sizeof(half));
    CUDA_CHECK(cudaGetLastError());
}

#if defined(GGML_USE_HIP) || defined(GGML_CUDA_USE_CUB)
// Preserve the dense-mask traversal order and SET_ROWS semantics for repeated indices.
template <typename index_t, int items_per_thread>
__launch_bounds__(256, 1)
static __global__ void flash_attn_prepare_selected_indices(
        const half * mask, const int32_t * positions, const index_t * selected, int32_t * indices, int32_t * counts,
        const int n_kv, const int n_selected, const int64_t ms1, const int64_t ms3,
        const int64_t is1, const int64_t is2) {
    ggml_cuda_pdl_sync();

    using sort_t = fattn_cub::BlockRadixSort<int32_t, 256, items_per_thread>;
    using scan_t = fattn_cub::BlockScan<int, 256>;
    __shared__ union {
        typename sort_t::TempStorage sort;
        typename scan_t::TempStorage scan;
    } temp;
    __shared__ int32_t last[256];

    const int     tid  = threadIdx.x;
    const int64_t list = int64_t(blockIdx.y)*gridDim.x + blockIdx.x;
    if (mask) {
        mask += blockIdx.y*ms3 + blockIdx.x*ms1;
    }
    selected += blockIdx.y*is2 + blockIdx.x*is1;
    indices  += list*n_selected;

    int32_t rows[items_per_thread];
    // Load in blocked order so we can detect already-sorted QSA top-k outputs in O(1) and skip BlockRadixSort.
#pragma unroll
    for (int j = 0; j < items_per_thread; ++j) {
        const int i   = tid * items_per_thread + j;
        index_t   row = i < n_selected ? selected[i] : INT_MAX;
        if (row < 0 || row >= n_kv || (positions ?
                !ggml_qsa_is_visible(positions, n_kv, row, blockIdx.x) : !isfinite(__half2float(mask[row])))) {
            row = INT_MAX;
        }
        rows[j] = int32_t(row);
    }

    last[tid] = rows[items_per_thread - 1];
    __syncthreads();

    bool already_sorted = true;
#pragma unroll
    for (int j = 0; j < items_per_thread; ++j) {
        const int prev = j > 0 ? rows[j - 1] : (tid > 0 ? last[tid - 1] : -1);
        if (rows[j] < prev) {
            already_sorted = false;
        }
    }

    if (!__syncthreads_and(already_sorted)) {
        // Keep INT_MAX above every valid row in the sorted bit range.
        const int end_bit = 32 - __clz(uint32_t(n_kv));
        sort_t(temp.sort).Sort(rows, 0, end_bit);
        last[tid] = rows[items_per_thread - 1];
        __syncthreads();
    }

    bool keep[items_per_thread];
    int  count = 0;
#pragma unroll
    for (int j = 0; j < items_per_thread; ++j) {
        const int prev = j > 0 ? rows[j - 1] : (tid > 0 ? last[tid - 1] : -1);
        keep[j] = rows[j] != INT_MAX && rows[j] != prev;
        count += keep[j];
    }

    int offset, total;
    scan_t(temp.scan).ExclusiveSum(count, offset, total);
#pragma unroll
    for (int j = 0; j < items_per_thread; ++j) {
        if (keep[j]) {
            indices[offset++] = rows[j];
        }
    }
    for (int i = total + tid; i < n_selected; i += 256) {
        indices[i] = -1;
    }
    if (tid == 0) {
        counts[list] = total;
    }
}

template <typename index_t>
static __global__ void flash_attn_filter_selected_indices(
        const half * mask, const int32_t * positions, const index_t * selected, int32_t * rows, int32_t * offsets,
        const int n_kv, const int n_selected, const int n_queries, const int64_t first_list,
        const int64_t ms1, const int64_t ms3, const int64_t is1, const int64_t is2) {
    ggml_cuda_pdl_sync();

    const int64_t list = first_list + blockIdx.x;
    const int64_t q    = list % n_queries;
    const int64_t s    = list / n_queries;
    if (mask) {
        mask += s*ms3 + q*ms1;
    }
    selected += s*is2 + q*is1;
    rows     += int64_t(blockIdx.x)*n_selected;

    for (int i = threadIdx.x; i < n_selected; i += blockDim.x) {
        const index_t row = selected[i];
        rows[i] = row >= 0 && row < n_kv && (positions ?
            ggml_qsa_is_visible(positions, n_kv, row, q) : isfinite(__half2float(mask[row]))) ? int32_t(row) : INT_MAX;
    }
    if (threadIdx.x == 0) {
        offsets[blockIdx.x] = blockIdx.x*n_selected;
        if (blockIdx.x + 1 == gridDim.x) {
            offsets[gridDim.x] = gridDim.x*n_selected;
        }
    }
}

static __global__ void flash_attn_unique_selected_indices(
        const int32_t * rows, int32_t * indices, int32_t * counts, const int n_selected) {
    ggml_cuda_pdl_sync();

    using scan_t = fattn_cub::BlockScan<int, 256>;
    __shared__ typename scan_t::TempStorage temp;

    const int tid = threadIdx.x;
    rows    += int64_t(blockIdx.x)*n_selected;
    indices += int64_t(blockIdx.x)*n_selected;

    int written = 0;
    for (int i0 = 0; i0 < n_selected; i0 += 256) {
        const int i    = i0 + tid;
        const int row  = i < n_selected ? rows[i] : INT_MAX;
        const int keep = row != INT_MAX && (i == 0 || row != rows[i - 1]);
        int offset, total;
        scan_t(temp).ExclusiveSum(keep, offset, total);
        if (keep) {
            indices[written + offset] = row;
        }
        written += total;
        __syncthreads();
    }
    for (int i = written + tid; i < n_selected; i += 256) {
        indices[i] = -1;
    }
    if (tid == 0) {
        counts[blockIdx.x] = written;
    }
}

template <int shift>
__launch_bounds__(256, 2)
static __global__ void flash_attn_merge_sparse_pairs(
        const int32_t * __restrict__ in_idx,
        const uint8_t * __restrict__ in_qmask,
        const int32_t * __restrict__ in_counts,
        int32_t * __restrict__ out_idx,
        uint8_t * __restrict__ out_qmask,
        int32_t * __restrict__ out_counts,
        const int n_in_per_stream,
        const int n_out_per_stream,
        const int in_width,
        const int out_width) {
    ggml_cuda_pdl_sync();

    using scan_t = fattn_cub::BlockScan<int, 256>;
    __shared__ typename scan_t::TempStorage scan_temp;
    __shared__ int32_t sA[256];
    __shared__ int32_t sB[256];
    __shared__ uint8_t sMA[256];
    __shared__ uint8_t sMB[256];
    __shared__ int32_t s_val[256];
    __shared__ uint8_t s_mask[256];
    __shared__ int     tile_adv_a;
    __shared__ int     tile_adv_b;
    __shared__ int32_t next_prev_val;

    const int tid   = threadIdx.x;
    const int out_q = blockIdx.x;
    const int s     = blockIdx.y;

    const int64_t list_a = int64_t(s) * n_in_per_stream + 2 * out_q;
    const int64_t list_b = list_a + 1;
    const bool    has_b  = 2 * out_q + 1 < n_in_per_stream;

    const int len_a = in_counts[list_a];
    const int len_b = has_b ? in_counts[list_b] : 0;

    const int32_t * ptr_a  = in_idx + list_a * in_width;
    const int32_t * ptr_b  = has_b ? in_idx + list_b * in_width : nullptr;
    const uint8_t * mask_a = in_qmask ? in_qmask + list_a * in_width : nullptr;
    const uint8_t * mask_b = (in_qmask && has_b) ? in_qmask + list_b * in_width : nullptr;

    const int64_t out_list = int64_t(s) * n_out_per_stream + out_q;
    int32_t * dst_idx  = out_idx + out_list * out_width;
    uint8_t * dst_mask = out_qmask + out_list * out_width;

    int a0 = 0;
    int b0 = 0;
    int written = 0;
    int32_t prev_tile_val = -1;

    while (a0 < len_a || b0 < len_b) {
        const int rem_a  = min(256, len_a - a0);
        const int rem_b  = min(256, len_b - b0);
        const int n_tile = min(256, rem_a + rem_b);

        if (tid < rem_a) {
            sA[tid]  = ptr_a[a0 + tid];
            sMA[tid] = mask_a ? mask_a[a0 + tid] : uint8_t(1);
        }
        if (tid < rem_b) {
            sB[tid]  = ptr_b[b0 + tid];
            sMB[tid] = mask_b ? uint8_t(mask_b[b0 + tid] << shift) : uint8_t(1u << shift);
        }
        __syncthreads();

        int32_t my_val  = INT_MAX;
        uint8_t my_mask = 0;
        if (tid < n_tile) {
            int lo = max(0, tid - rem_b);
            int hi = min(tid, rem_a);
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                const int j = tid - 1 - mid;
                if (sA[mid] <= sB[j]) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            const int ia = lo;
            const int ib = tid - lo;
            const bool take_a = (ia < rem_a) && (ib >= rem_b || sA[ia] <= sB[ib]);
            my_val  = take_a ? sA[ia]  : sB[ib];
            my_mask = take_a ? sMA[ia] : sMB[ib];
            s_val[tid]  = my_val;
            s_mask[tid] = my_mask;
            if (tid == n_tile - 1) {
                tile_adv_a    = ia + (take_a ? 1 : 0);
                tile_adv_b    = ib + (take_a ? 0 : 1);
                next_prev_val = my_val;
            }
        }
        __syncthreads();

        int keep = 0;
        if (tid < n_tile) {
            const bool dup_of_prev =
                (tid > 0 && my_val == s_val[tid - 1]) ||
                (tid == 0 && my_val == prev_tile_val);
            if (dup_of_prev) {
                if (tid == 0) {
                    dst_mask[written - 1] |= my_mask;
                }
            } else {
                if (tid + 1 < n_tile && my_val == s_val[tid + 1]) {
                    my_mask |= s_mask[tid + 1];
                }
                keep = 1;
            }
        }

        int offset, total;
        scan_t(scan_temp).ExclusiveSum(keep, offset, total);
        if (keep) {
            dst_idx[written + offset]  = my_val;
            dst_mask[written + offset] = my_mask;
        }
        written += total;
        a0 += tile_adv_a;
        b0 += tile_adv_b;
        prev_tile_val = next_prev_val;
        __syncthreads();
    }

    for (int i = written + tid; i < out_width; i += 256) {
        dst_idx[i]  = -1;
        dst_mask[i] = 0;
    }
    if (tid == 0) {
        out_counts[out_list] = written;
    }
}

template <typename index_t>
static void ggml_cuda_flash_attn_ext_prepare_indices_t(
        ggml_cuda_pool & pool, const ggml_tensor * mask, const ggml_tensor * selected,
        int32_t * indices, int32_t * counts, const int n_queries, cudaStream_t stream) {
    const int     n_selected = selected->ne[0];
    const bool compact = mask->type == GGML_TYPE_I32;
    const half * dense_mask = compact ? nullptr : (const half *) mask->data;
    const int32_t * positions = compact ? (const int32_t *) mask->data : nullptr;
    const int n_kv = compact ? mask->ne[1] - n_queries : mask->ne[0];
    const int n_stream = compact ? 1 : mask->ne[3];
    const int64_t ms1 = compact ? 0 : mask->nb[1]/sizeof(half);
    const int64_t ms3 = compact ? 0 : mask->nb[3]/sizeof(half);
    const int64_t is1        = selected->nb[1]/sizeof(index_t);
    const int64_t is2        = selected->nb[2]/sizeof(index_t);

    if (n_selected <= 4096) {
        const auto kernel = n_selected <=  256 ? flash_attn_prepare_selected_indices<index_t,  1> :
                            n_selected <=  512 ? flash_attn_prepare_selected_indices<index_t,  2> :
                            n_selected <= 1024 ? flash_attn_prepare_selected_indices<index_t,  4> :
                            n_selected <= 2048 ? flash_attn_prepare_selected_indices<index_t,  8> :
                            n_selected <= 2304 ? flash_attn_prepare_selected_indices<index_t,  9> :
                                                 flash_attn_prepare_selected_indices<index_t, 16>;
        const ggml_cuda_kernel_launch_params launch_params(dim3(n_queries, n_stream, 1), dim3(256, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(kernel, launch_params, dense_mask, positions, (const index_t *) selected->data,
            indices, counts, n_kv, n_selected, ms1, ms3, is1, is2);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // Bound scratch space and keep segmented-sort offsets within int32_t.
    const int64_t n_lists = int64_t(n_queries)*n_stream;
    const int64_t max_lists   = std::max<int64_t>(1, (1 << 26)/(2*sizeof(int32_t)*n_selected));
    const int     chunk_lists = std::min(n_lists, max_lists);
    ggml_cuda_pool_alloc<int32_t> rows(pool, size_t(chunk_lists)*n_selected);
    ggml_cuda_pool_alloc<int32_t> sorted(pool, size_t(chunk_lists)*n_selected);
    ggml_cuda_pool_alloc<int32_t> offsets(pool, chunk_lists + 1);

    for (int64_t first = 0; first < n_lists; first += chunk_lists) {
        const int batch = std::min<int64_t>(chunk_lists, n_lists - first);
        const ggml_cuda_kernel_launch_params launch_params(dim3(batch, 1, 1), dim3(256, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(flash_attn_filter_selected_indices<index_t>, launch_params,
            dense_mask, positions, (const index_t *) selected->data, rows.get(), offsets.get(),
            n_kv, n_selected, n_queries, first, ms1, ms3, is1, is2);
        CUDA_CHECK(cudaGetLastError());

        size_t temp_bytes = 0;
        CUDA_CHECK(fattn_cub::DeviceSegmentedRadixSort::SortKeys(nullptr, temp_bytes, rows.get(), sorted.get(),
            batch*n_selected, batch, offsets.get(), offsets.get() + 1, 0, 32, stream));
        ggml_cuda_pool_alloc<uint8_t> temp(pool, temp_bytes);
        CUDA_CHECK(fattn_cub::DeviceSegmentedRadixSort::SortKeys(temp.get(), temp_bytes, rows.get(), sorted.get(),
            batch*n_selected, batch, offsets.get(), offsets.get() + 1, 0, 32, stream));

        ggml_cuda_kernel_launch(flash_attn_unique_selected_indices, launch_params,
            sorted.get(), indices + first*n_selected, counts + first, n_selected);
        CUDA_CHECK(cudaGetLastError());
    }
}
template <typename index_t>
static void ggml_cuda_flash_attn_ext_prepare_indices_dispatch(
        ggml_cuda_pool & pool, const ggml_tensor * mask, const ggml_tensor * selected,
        int32_t * indices, int32_t * counts, uint8_t * qmask,
        const int32_t n_queries, const int32_t ncols1, cudaStream_t stream) {
    if (ncols1 == 1) {
        ggml_cuda_flash_attn_ext_prepare_indices_t<index_t>(pool, mask, selected, indices, counts, n_queries, stream);
        return;
    }

    GGML_ASSERT(ncols1 == 2 || ncols1 == 4 || ncols1 == 8);
    GGML_ASSERT(qmask != nullptr);

    const bool compact = mask->type == GGML_TYPE_I32;
    const int n_selected = selected->ne[0];
    const int n_kv       = compact ? mask->ne[1] - n_queries : mask->ne[0];
    const int n_stream   = compact ? 1 : mask->ne[3];

    ggml_cuda_pool_alloc<int32_t> q_indices(pool, size_t(n_queries) * n_stream * n_selected);
    ggml_cuda_pool_alloc<int32_t> q_counts(pool, size_t(n_queries) * n_stream);
    ggml_cuda_flash_attn_ext_prepare_indices_t<index_t>(
        pool, mask, selected, q_indices.ptr, q_counts.ptr, n_queries, stream);

    const int n_stages = ncols1 == 2 ? 1 : (ncols1 == 4 ? 2 : 3);
    ggml_cuda_pool_alloc<int32_t> buf_idx[2];
    ggml_cuda_pool_alloc<uint8_t> buf_qmask[2];
    ggml_cuda_pool_alloc<int32_t> buf_cnt[2];

    const int32_t * cur_idx   = q_indices.ptr;
    const uint8_t * cur_qmask = nullptr;
    const int32_t * cur_cnt   = q_counts.ptr;
    int cur_per_stream = n_queries;
    int cur_width      = n_selected;

    for (int stage = 0; stage < n_stages; ++stage) {
        const int shift          = 1 << stage;
        const int nxt_per_stream = (cur_per_stream + 1) / 2;
        const int nxt_width      = std::min<int64_t>(n_kv, int64_t(1 << (stage + 1)) * n_selected);
        const bool is_last       = stage + 1 == n_stages;

        int32_t * dst_idx   = indices;
        uint8_t * dst_qmask = qmask;
        int32_t * dst_cnt   = counts;
        if (!is_last) {
            const int b = stage & 1;
            const size_t n_elems = size_t(nxt_per_stream) * n_stream * nxt_width;
            buf_idx[b].alloc(pool, n_elems);
            buf_qmask[b].alloc(pool, n_elems);
            buf_cnt[b].alloc(pool, size_t(nxt_per_stream) * n_stream);
            dst_idx   = buf_idx[b].ptr;
            dst_qmask = buf_qmask[b].ptr;
            dst_cnt   = buf_cnt[b].ptr;
        }

        const ggml_cuda_kernel_launch_params merge_params(dim3(nxt_per_stream, n_stream, 1), dim3(256, 1, 1), 0, stream);
        if (shift == 1) {
            ggml_cuda_kernel_launch(flash_attn_merge_sparse_pairs<1>, merge_params,
                cur_idx, cur_qmask, cur_cnt, dst_idx, dst_qmask, dst_cnt,
                cur_per_stream, nxt_per_stream, cur_width, nxt_width);
        } else if (shift == 2) {
            ggml_cuda_kernel_launch(flash_attn_merge_sparse_pairs<2>, merge_params,
                cur_idx, cur_qmask, cur_cnt, dst_idx, dst_qmask, dst_cnt,
                cur_per_stream, nxt_per_stream, cur_width, nxt_width);
        } else {
            ggml_cuda_kernel_launch(flash_attn_merge_sparse_pairs<4>, merge_params,
                cur_idx, cur_qmask, cur_cnt, dst_idx, dst_qmask, dst_cnt,
                cur_per_stream, nxt_per_stream, cur_width, nxt_width);
        }
        CUDA_CHECK(cudaGetLastError());

        cur_idx        = dst_idx;
        cur_qmask      = dst_qmask;
        cur_cnt        = dst_cnt;
        cur_per_stream = nxt_per_stream;
        cur_width      = nxt_width;
    }
}
#endif // GGML_USE_HIP || GGML_CUDA_USE_CUB

void ggml_cuda_flash_attn_ext_prepare_indices(
        ggml_cuda_pool & pool, const ggml_tensor * mask, const ggml_tensor * selected,
        int32_t * indices, int32_t * counts, uint8_t * qmask, int32_t n_queries, int32_t ncols1, cudaStream_t stream) {
#if defined(GGML_USE_HIP) || defined(GGML_CUDA_USE_CUB)
    if (selected->type == GGML_TYPE_I64) {
        ggml_cuda_flash_attn_ext_prepare_indices_dispatch<int64_t>(pool, mask, selected, indices, counts, qmask, n_queries, ncols1, stream);
    } else {
        GGML_ASSERT(selected->type == GGML_TYPE_I32);
        ggml_cuda_flash_attn_ext_prepare_indices_dispatch<int32_t>(pool, mask, selected, indices, counts, qmask, n_queries, ncols1, stream);
    }
#else
    GGML_UNUSED_VARS(pool, mask, selected, indices, counts, qmask, n_queries, ncols1, stream);
    GGML_ABORT("direct sparse attention indices require CUB or hipCUB");
#endif // GGML_USE_HIP || GGML_CUDA_USE_CUB
}

#ifndef GGML_USE_MUSA
// one list per group of ncols1 queries: a column is selected if any query of the group can see it
template <int ncols1, bool oob>
__launch_bounds__(256, 1)
static __global__ void flash_attn_mask_to_sparse_indices(
        const half * mask_ptr, int32_t * indices_ptr, int32_t * counts_ptr, const int ne30, const int n_queries,
        const int n_kv_max, const int64_t s31, const int64_t s33) {
    ggml_cuda_pdl_sync();

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int values_per_lane = 8;
    const int tid      = threadIdx.x;
    const int warp     = tid / warp_size;
    const int lane     = tid % warp_size;
    const int sequence = blockIdx.y;
    const int group    = blockIdx.x;

    const int q0 = group*ncols1;
    const int q1 = min(q0 + ncols1, n_queries);

    const half * mask = mask_ptr + sequence*s33 + q0*s31;
    int32_t * indices = indices_ptr + (int64_t(sequence)*gridDim.x + group)*n_kv_max;

    __shared__ int warp_offsets[256/warp_size];
    __shared__ int row_count;
    __shared__ int chunk_count;

    if (tid == 0) {
        row_count = 0;
    }
    __syncthreads();

    for (int i0 = 0; i0 < ne30; i0 += blockDim.x*values_per_lane) {
        ggml_cuda_thread_mask_t selected_warp[values_per_lane];
        int warp_count = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*warp_size + lane;
            bool selected = false;
            if (i < ne30) {
#pragma unroll
                for (int q = 0; q < ncols1; ++q) {
                    selected |= (!oob || q < q1 - q0) && isfinite(__half2float(mask[q*s31 + i]));
                }
            }
            selected_warp[item] = ggml_cuda_ballot((int) selected);
            warp_count += ggml_cuda_popc(selected_warp[item]);
        }

        if (lane == 0) {
            warp_offsets[warp] = warp_count;
        }
        __syncthreads();

        if (tid == 0) {
            int offset = 0;
#pragma unroll
            for (int iw = 0; iw < 256/warp_size; ++iw) {
                const int count = warp_offsets[iw];
                warp_offsets[iw] = offset;
                offset += count;
            }
            chunk_count = offset;
        }
        __syncthreads();

        const ggml_cuda_thread_mask_t lane_mask = lane == 0 ? 0 : ((ggml_cuda_thread_mask_t)1 << lane) - 1;
        int warp_item_offset = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*warp_size + lane;
            const int dst = row_count + warp_offsets[warp] + warp_item_offset + ggml_cuda_popc(selected_warp[item] & lane_mask);
            if ((selected_warp[item] & ((ggml_cuda_thread_mask_t)1 << lane)) && dst < n_kv_max) {
                indices[dst] = i;
            }
            warp_item_offset += ggml_cuda_popc(selected_warp[item]);
        }
        __syncthreads();

        if (tid == 0) {
            row_count += chunk_count;
        }
        __syncthreads();
    }

    const int count = min(row_count, n_kv_max);
    for (int i = count + tid; i < n_kv_max; i += blockDim.x) {
        indices[i] = -1;
    }
    if (tid == 0) {
        counts_ptr[int64_t(sequence)*gridDim.x + group] = count;
    }
    __syncthreads();

    // the dependent grid reads indices, signal once the row is complete
    ggml_cuda_pdl_lc();
}
#endif // !GGML_USE_MUSA

void ggml_cuda_flash_attn_ext_compact_mask(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, int32_t n_queries, int32_t ncols1, int32_t n_kv_max, cudaStream_t stream) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(mask, indices, counts, n_queries, ncols1, n_kv_max, stream);
    GGML_ABORT("sparse flash attention is not supported on MUSA");
#else
    const int64_t s31 = mask->nb[1] / sizeof(half);
    const int64_t s33 = mask->nb[3] / sizeof(half);
    const dim3 blocks_num((n_queries + ncols1 - 1)/ncols1, mask->ne[3], 1);
    const dim3 block_dim(256, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(blocks_num, block_dim, 0, stream);
    // the last group of queries is partial only if ncols1 does not divide n_queries
    GGML_ASSERT(ncols1 == 1 || ncols1 == 2 || ncols1 == 8);
    const auto kernel = ncols1 == 1                       ? flash_attn_mask_to_sparse_indices<1, false> :
                        ncols1 == 2 && n_queries % 2 != 0 ? flash_attn_mask_to_sparse_indices<2, true>  :
                        ncols1 == 2                       ? flash_attn_mask_to_sparse_indices<2, false> :
                        n_queries % 8 != 0               ? flash_attn_mask_to_sparse_indices<8, true>  :
                                                           flash_attn_mask_to_sparse_indices<8, false>;
    ggml_cuda_kernel_launch(kernel, launch_params,
        (const half *) mask->data, indices, counts, int(mask->ne[0]), n_queries, n_kv_max, s31, s33);
    CUDA_CHECK(cudaGetLastError());
#endif // GGML_USE_MUSA
}

#ifdef GGML_USE_HIP
bool ggml_cuda_flash_attn_ext_tile_shall_use_sparse(const int cc, const ggml_tensor * dst, const int DKQ, const int DV) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];

    const int n_kv_max = ggml_get_op_params_i32(dst, 4);
    const int64_t n_kv = K->ne[1];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));

    if (!mask || mask->ne[0] != n_kv || mask->ne[1] < Q->ne[1] ||
        mask->ne[2] != 1 || dst->src[5] || n_kv_max <= 0 || max_bias != 0.0f) {
        return false;
    }

    if (GGML_CUDA_CC_IS_GCN(cc)) {
        // Sparse compaction is not beneficial when the selected positions exceed 25% of the KV cache.
        if (n_kv_max > n_kv/4) {
            return false;
        }

        const int gqa_ratio = Q->ne[2] / K->ne[2];

        if (DKQ == 72 && DV == 72) {
            return n_kv >= 8192;
        }
        if (DKQ == 80 && DV == 80) {
            return n_kv >= 16384;
        }
        if (DKQ == 96 && DV == 96) {
            return n_kv >= 16384;
        }
        if (DKQ == 112 && DV == 112) {
            return n_kv >= 16384;
        }
        if (DKQ == 128 && DV == 128) {
            return n_kv >= 8192;
        }
        if (DKQ == 192 && DV == 128) {
            return n_kv >= 16384;
        }
        if (DKQ == 256 && DV == 256) {
            if (gqa_ratio == 2) {
                return (n_kv_max <= DKQ && n_kv >= 16384) ||
                       (n_kv >= 32768 && (Q->ne[1] == 1 || n_kv_max <= 2*DKQ));
            }
            return n_kv >= 4096 && (Q->ne[1] == 1 || n_kv_max < n_kv/8);
        }
        if (DKQ == 320 && DV == 256) {
            return n_kv >= 65536 && gqa_ratio >= 64;
        }
        if (DKQ == 512 && DV == 512) {
            return n_kv >= 16384 && gqa_ratio >= 16;
        }
        if (DKQ == 576 && DV == 512) {
            return n_kv >= 32768 && gqa_ratio >= 32;
        }
    }

    return false;
}
#endif // GGML_USE_HIP

bool ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(const int cc, const ggml_tensor * dst, const int ncols1, const int ncols2) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(cc, dst, ncols1, ncols2);
    return false;
#else
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    // On CDNA only the DKQ=576 kernel variant with ncols2=16 is compiled with sparse support.
    if (amd_mfma_available(cc) && !ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(int(Q->ne[0]), int(V->ne[0]), 1, 16)) {
        return false;
    }

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);

    // the dense kernel handles up to 64/ncols2 queries per K/V pass, the single-query gather has to beat that
    const int64_t n_gather = (ncols1 == 1 ? std::min<int64_t>(Q->ne[1], 64/ncols2) : ncols1) * (int64_t) n_kv_max;

    return ((GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc)) || amd_mfma_available(cc)) &&
        dst->src[5] == nullptr &&
        mask != nullptr && n_kv_max > 0 && max_bias == 0.0f && logit_softcap == 0.0f &&
        mask->ne[0] == K->ne[1] && mask->ne[1] >= Q->ne[1] && mask->ne[2] == 1 &&
        K->ne[1] >= std::max<int64_t>(4096, GGML_CUDA_CC_IS_NVIDIA(cc) ? 2*n_gather : 2LL*n_kv_max);
#endif // !defined(GGML_USE_MUSA)
}

template <int DKQ, int DV, int ncols2, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * Q = dst->src[0];

#if !defined(GGML_USE_MUSA)
    if constexpr (ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 1, ncols2)) {
        // a sparse variant at the full tile width gathers the union of its queries once, prefer it for large batches
        constexpr bool has_wide_sparse = ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 64/ncols2, ncols2);
        if (!(has_wide_sparse && Q->ne[1] > 32/ncols2) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, ncols2)) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 1, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }
#endif // !defined(GGML_USE_MUSA)

    if constexpr (ncols2 <= 8) {
        if (turing_mma_available(cc) && Q->ne[1] <= 8/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 8/ncols2, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }

    if constexpr (ncols2 <= 16) {
        if (Q->ne[1] <= 16/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 16/ncols2, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }

    if (Q->ne[1] <= 32/ncols2 || (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING) ||
            (GGML_CUDA_CC_IS_AMD(cc) && DKQ > 256)) {
        ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 32/ncols2, ncols2, type_K, type_V>(ctx, dst);
        return;
    }

    ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 64/ncols2, ncols2, type_K, type_V>(ctx, dst);
}

static int ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(const int cc, const ggml_tensor * dst) {
    const ggml_tensor * KQV     = dst;
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // Edge cases like no mask, ALiBi, unpadded K/V, or misaligned addresses for large data transfers
    //     are put into the template specialization without GQA optimizations.
    // a mask with a head dimension is not shared by the Q heads of a K/V head
    bool use_gqa_opt = mask && mask->ne[2] == 1 && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                use_gqa_opt = false;
                break;
            }
        }
    }

    if (!use_gqa_opt) {
        return 1;
    }

    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
    const int gqa_ratio = Q->ne[2] / K->ne[2];

    const int ncols2_max = Q->ne[0] == 320 ? 32 : ((Q->ne[0] == 576 || Q->ne[0] == 192) ? 16 : 8);

    // On Volta and RDNA it is preferable to minimize wasted compute vs. duplicate I/O for the mask:
    if (cc == GGML_CUDA_CC_VOLTA || (amd_wmma_available(cc) && gqa_ratio % 2 == 0)) {
        int ncols2 = 1;
        while (gqa_ratio % (2*ncols2) == 0 && ncols2 < ncols2_max) {
            ncols2 *= 2;
        }
        return ncols2;
    }

    int ncols2 = 1;
    while (gqa_ratio > ncols2 && ncols2 < ncols2_max) {
        ncols2 *= 2;
    }
    return ncols2;
}

template <int DKQ, int DV, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    const int ncols2 = ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst);

    switch (ncols2) {
        case 8:
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8, type_K, type_V>(ctx, dst);
            break;
        case 4:
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4, type_K, type_V>(ctx, dst);
            break;
        case 2:
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2, type_K, type_V>(ctx, dst);
            break;
        case 1:
            if constexpr (DKQ <= 256) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1, type_K, type_V>(ctx, dst);
                break;
            } else {
                GGML_ABORT("fatal error");
            }
        default:
            GGML_ABORT("fatal error");
    }
}

template <ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_head_size(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    switch (Q->ne[0]) {
        case 40:
            GGML_ASSERT(V->ne[0] == 40);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 40,  40, type_K, type_V>(ctx, dst);
            break;
        case 64:
            GGML_ASSERT(V->ne[0] == 64);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 64,  64, type_K, type_V>(ctx, dst);
            break;
        case 72:
            GGML_ASSERT(V->ne[0] == 72);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 72,  72, type_K, type_V>(ctx, dst);
            break;
        case 80:
            GGML_ASSERT(V->ne[0] == 80);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 80,  80, type_K, type_V>(ctx, dst);
            break;
        case 96:
            GGML_ASSERT(V->ne[0] == 96);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 96,  96, type_K, type_V>(ctx, dst);
            break;
        case 112:
            GGML_ASSERT(V->ne[0] == 112);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<112, 112, type_K, type_V>(ctx, dst);
            break;
        case 128:
            GGML_ASSERT(V->ne[0] == 128);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<128, 128, type_K, type_V>(ctx, dst);
            break;
        case 192: {
            // MiMo-V2.5 / V2.5-Pro / V2-Flash: gqa_ratio is 8 (SWA) or 16 (full attn)
            GGML_ASSERT(V->ne[0] == 128);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));
            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);
            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128, 16, type_K, type_V>(ctx, dst);
            } else {
                GGML_ASSERT(gqa_ratio % 8 == 0);
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128,  8, type_K, type_V>(ctx, dst);
            }
        } break;
        case 256:
            GGML_ASSERT(V->ne[0] == 256);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<256, 256, type_K, type_V>(ctx, dst);
            break;
        case 320:
            // For Mistral Small 4, go straight to the ncols1 switch (ncols2=32-only build).
            GGML_ASSERT(V->ne[0] == 256);
            {
                float max_bias = 0.0f;
                memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

                const bool use_gqa_opt = mask && max_bias == 0.0f;
                GGML_ASSERT(use_gqa_opt);
                GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
                const int gqa_ratio = Q->ne[2] / K->ne[2];
                GGML_ASSERT(gqa_ratio % 32 == 0);

                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<320, 256, 32, type_K, type_V>(ctx, dst);
            }
            break;
        case 512:
            GGML_ASSERT(V->ne[0] == 512);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<512, 512, type_K, type_V>(ctx, dst);
            break;
        case 576: {
            // For Deepseek, go straight to the ncols1 switch to avoid compiling unnecessary kernels.
            GGML_ASSERT(V->ne[0] == 512);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);

            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
            } else if (gqa_ratio == 20 && GGML_CUDA_CC_IS_NVIDIA(cc)) { // GLM 4.7 Flash
                if (cc >= GGML_CUDA_CC_GB10) {
                    if (Q->ne[1] <= 8) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_BLACKWELL) {
                    if (Q->ne[1] <= 4 && K->ne[1] >= 65536) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 4) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    if (Q->ne[1] <= 4) {
                        if (K->ne[1] <= 16384) {
                            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                            break;
                        }
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 32, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                // Volta:
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
            } else if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512,  4, type_K, type_V>(ctx, dst);
            }
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}

static void ggml_cuda_flash_attn_ext_mma_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    if constexpr (GGML_CUDA_FA_F16_F16) {
        if (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
            return;
        }
    }

    // Fallback: convert K and V to F16.
    ggml_cuda_flash_attn_ext_mma_f16_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
}

#define FATTN_VEC_CASE(D, type_K_case, type_V_case)                                                                                \
    if constexpr (GGML_CUDA_FA_##type_K_case##_##type_V_case) {                                                                    \
        if (head_size == (D) && type_K == GGML_TYPE_##type_K_case && type_V == GGML_TYPE_##type_V_case) {                          \
            return ggml_cuda_flash_attn_ext_vec_case<D, GGML_TYPE_##type_K_case, GGML_TYPE_##type_V_case>;                         \
        }                                                                                                                          \
    }                                                                                                                              \

#define FATTN_VEC_CASES_ALL_D(type_K_case, type_V_case) \
    FATTN_VEC_CASE( 64, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(128, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(256, type_K_case, type_V_case)       \

typedef void (* fattn_vec_case_t)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Vector kernel for the given head size and K/V types, nullptr if its template instance was not compiled:
static fattn_vec_case_t ggml_cuda_get_fattn_vec_case(const int64_t head_size, const ggml_type type_K_in, const ggml_type type_V_in) {
    const ggml_type type_K = type_K_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_K_in;
    const ggml_type type_V = type_V_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_V_in;
    FATTN_VEC_CASES_ALL_D(F16,  F16)
    FATTN_VEC_CASES_ALL_D(Q4_0, F16)
    FATTN_VEC_CASES_ALL_D(Q4_1, F16)
    FATTN_VEC_CASES_ALL_D(Q5_0, F16)
    FATTN_VEC_CASES_ALL_D(Q5_1, F16)
    FATTN_VEC_CASES_ALL_D(Q8_0, F16)
    FATTN_VEC_CASES_ALL_D(BF16, F16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F16)
    FATTN_VEC_CASES_ALL_D(ZNQ7_S, F16)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_0)
    FATTN_VEC_CASES_ALL_D(ZNQ7_S, Q4_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_1)
    FATTN_VEC_CASES_ALL_D(ZNQ7_S, Q4_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_0)
    FATTN_VEC_CASES_ALL_D(ZNQ7_S, Q5_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_1)
    FATTN_VEC_CASES_ALL_D(ZNQ7_S, Q5_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q8_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q8_0)
    FATTN_VEC_CASES_ALL_D(ZNQ7_S, Q8_0)

    FATTN_VEC_CASES_ALL_D(F16,  BF16)
    FATTN_VEC_CASES_ALL_D(Q4_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q4_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q8_0, BF16)
    FATTN_VEC_CASES_ALL_D(BF16, BF16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, BF16)
    FATTN_VEC_CASES_ALL_D(ZNQ7_S, BF16)

    FATTN_VEC_CASES_ALL_D(F16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q8_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(BF16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(ZNQ7_S, F8_E4M3)

    FATTN_VEC_CASES_ALL_D(F16,  ZNQ7_S)
    FATTN_VEC_CASES_ALL_D(Q4_0, ZNQ7_S)
    FATTN_VEC_CASES_ALL_D(Q4_1, ZNQ7_S)
    FATTN_VEC_CASES_ALL_D(Q5_0, ZNQ7_S)
    FATTN_VEC_CASES_ALL_D(Q5_1, ZNQ7_S)
    FATTN_VEC_CASES_ALL_D(Q8_0, ZNQ7_S)
    FATTN_VEC_CASES_ALL_D(BF16, ZNQ7_S)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, ZNQ7_S)
    FATTN_VEC_CASES_ALL_D(ZNQ7_S, ZNQ7_S)

    return nullptr;
}

static void ggml_cuda_flash_attn_ext_vec(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    fattn_vec_case_t vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type);
    if (vec_case == nullptr) {
        static bool warned = false;
        if (!warned) {
            GGML_LOG_WARN("%s: no FlashAttention vector kernel compiled for K/V types %s-%s, converting K and V to f16 instead (slow). "
                "Add \"%s-%s\" to GGML_CUDA_FA_QUANTS to compile it.\n",
                __func__, ggml_type_name(K->type), ggml_type_name(V->type), ggml_type_name(K->type), ggml_type_name(V->type));
            warned = true;
        }
        vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], GGML_TYPE_F16, GGML_TYPE_F16);
    }
    GGML_ASSERT(vec_case != nullptr);
    vec_case(ctx, dst);
}

// Best FlashAttention kernel for a specific GPU:
enum best_fattn_kernel {
    BEST_FATTN_KERNEL_NONE    =   0,
    BEST_FATTN_KERNEL_TILE    = 200,
    BEST_FATTN_KERNEL_VEC     = 100,
    BEST_FATTN_KERNEL_MMA_F16 = 400,
};

// K/V types for which there is a vector kernel template instance, other kernels convert these to f16:
static bool ggml_cuda_fattn_kv_type_supported(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_ZNQ7_S:
        case GGML_TYPE_F8_E4M3:
            return true;
        default:
            return false;
    }
}

static bool ggml_cuda_fattn_tile_q8_0_KV_supported(const ggml_tensor * dst) {
#ifdef GGML_USE_HIP
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const bool same_q_pair =
        (K->type == GGML_TYPE_Q8_0   && V->type == GGML_TYPE_Q8_0) ||
        (K->type == GGML_TYPE_ZNQ7_S && V->type == GGML_TYPE_ZNQ7_S);
    return same_q_pair &&
        Q->ne[0] == K->ne[0] && K->ne[0] == V->ne[0] &&
        (Q->ne[0] == 64 || Q->ne[0] == 128 || Q->ne[0] == 256);
#else
    GGML_UNUSED(dst);
    return false;
#endif // GGML_USE_HIP
}

static best_fattn_kernel ggml_cuda_get_best_fattn_kernel(const int device, const ggml_tensor * dst) {
#ifndef FLASH_ATTN_AVAILABLE
    GGML_UNUSED(device); GGML_UNUSED(dst);
    return BEST_FATTN_KERNEL_NONE;
#endif// FLASH_ATTN_AVAILABLE

    const ggml_tensor * KQV   = dst;
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    if (ggml_flash_attn_ext_has_bias(dst) && !ggml_flash_attn_ext_bias_is_indexed(dst)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    const int gqa_ratio = Q->ne[2] / K->ne[2];
    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // The effective batch size for the kernel can be increased by gqa_ratio.
    // Disable this optimization for ALiBi, absent visibility data, or unpadded KV columns.
    bool gqa_opt_applies = gqa_ratio >= 2 && ((mask && mask->ne[2] == 1) || (!mask && dst->src[9])) &&
        max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                gqa_opt_applies = false;
                break;
            }
        }
    }

    const int cc = ggml_cuda_info().devices[device].cc;
    if (kv_rows && (ggml_cuda_sparse_kv_is_paged(K) || ggml_cuda_sparse_kv_is_paged(V))) {
        return BEST_FATTN_KERNEL_NONE;
    }
    if (dst->src[8] || dst->src[9]) {
#if !defined(GGML_USE_HIP) && !defined(GGML_CUDA_USE_CUB)
        if (dst->src[8]) {
            return BEST_FATTN_KERNEL_NONE;
        }
#endif
        const bool supported_kv = dst->src[8] ?
            ggml_cuda_flash_attn_ext_tile_supported_type(K->type) &&
            ggml_cuda_flash_attn_ext_tile_supported_type(V->type) &&
            (mask || dst->src[9]) :
            ((K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16) ||
             ggml_cuda_fattn_tile_q8_0_KV_supported(dst));
        const bool supported_head = dst->src[9] ? K->ne[0] == 256 :
            K->ne[0] == 64 || K->ne[0] == 128 || K->ne[0] == 256;

        return supported_head && K->ne[0] == V->ne[0] && Q->ne[3] == 1 && supported_kv && max_bias == 0.0f ?
            BEST_FATTN_KERNEL_TILE : BEST_FATTN_KERNEL_NONE;
    }

    if (K->ne[0] == 256 && V->ne[0] == 256 &&
            (ggml_cuda_sparse_kv_is_paged(K) || ggml_cuda_sparse_kv_is_paged(V))) {
        return BEST_FATTN_KERNEL_TILE;
    }

    switch (K->ne[0]) {
        case  40:
        case  64:
        case  72:
        case  80:
        case  96:
        case 128:
        case 112:
        case 256:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 192:
            if (V->ne[0] != 128 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 8 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 320:
            if (V->ne[0] != 256 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 32 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 512:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 576:
            if (V->ne[0] != 512) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        default:
            return BEST_FATTN_KERNEL_NONE;
    }

    if (!ggml_cuda_fattn_kv_type_supported(K->type) || !ggml_cuda_fattn_kv_type_supported(V->type)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // the tile and vec kernels implement the indexed bias, the mma kernel does not
    if (ggml_flash_attn_ext_bias_is_indexed(dst)) {
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (Q->ne[0] != 128 && !(Q->ne[0] == 64 && logit_softcap == 0.0f)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        if (logit_softcap == 0.0f && Q->ne[1] == 1 && n_kv % FATTN_KQ_STRIDE == 0 &&
                ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type)) {
            return BEST_FATTN_KERNEL_VEC;
        }
        return BEST_FATTN_KERNEL_TILE;
    }

    if (mask && mask->ne[2] != 1) {
        // the kv_rows mask is compacted per sequence, it has no head dimension
        if (kv_rows) {
            return BEST_FATTN_KERNEL_NONE;
        }
        // the logit softcap kernels are compiled for these head sizes only
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (logit_softcap != 0.0f && Q->ne[0] != 128 && Q->ne[0] != 256) {
            return BEST_FATTN_KERNEL_NONE;
        }
    }

    // HIP can gather rows in vector, tile, and AMD matrix kernels; on CUDA use MMA/vec.
    if (kv_rows) {
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc) && mask) {
            float logit_softcap = 0.0f;
            memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

            const bool vec_rows = n_kv % FATTN_KQ_STRIDE == 0 &&
                (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) && K->type != GGML_TYPE_F32 && V->type != GGML_TYPE_F32 &&
                Q->ne[1] == 1 && logit_softcap == 0.0f && ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) != nullptr;
            if (vec_rows) {
                return BEST_FATTN_KERNEL_VEC;
            }
            return Q->ne[0] != 40 && Q->ne[0] != 72 ? BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_NONE;
        }
#ifndef GGML_USE_HIP
        return BEST_FATTN_KERNEL_NONE;
#endif
    }

    // For small batch sizes the vector kernel may be preferable over the kernels optimized for large batch sizes:
    // 192 satisfies % 64 == 0 but has no vec instance (DKQ != DV); force it onto the MMA path.
    const bool can_use_vector_kernel = Q->ne[0] <= 256 && Q->ne[0] % 64 == 0 && Q->ne[0] != 192 && n_kv % FATTN_KQ_STRIDE == 0;

    // If Turing tensor cores are available, use them:
    if (turing_mma_available(cc)) {
        if (can_use_vector_kernel) {
            const bool quantized = ggml_is_quantized(K->type) || ggml_is_quantized(V->type);

            // the sparse gather exists only in the MMA kernel: (DKQ, DV, 1, 8) with GQA > 4, a quantized K/V needs a row converter
            const bool sparse_decode = gqa_opt_applies && gqa_ratio > 4 &&
                (!quantized || (ggml_get_to_fp16_rows_cuda(K->type) && ggml_get_to_fp16_rows_cuda(V->type))) &&
                ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(K->ne[0], V->ne[0], 1, 8) &&
                ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 8);
            if (!quantized) {
                if (!sparse_decode && cc >= GGML_CUDA_CC_ADA_LOVELACE && Q->ne[1] == 1 && Q->ne[3] == 1 &&
                        !(gqa_ratio > 4 && (Q->ne[0] >= 256 || K->ne[1] >= 8192))) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            } else if (!sparse_decode) {
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 2) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                } else {
                    if (Q->ne[1] == 1) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                }
            }
            if (!gqa_opt_applies && Q->ne[1] == 1) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // Grouped heads share one query's selection; only ungrouped tiles need a two-query union.
    const int sparse_ncols1 = gqa_opt_applies && gqa_ratio % 2 == 0 ? 1 : 2;
    if (ggml_cuda_flash_attn_ext_tile_shall_use_sparse(dst, sparse_ncols1)) {
        return BEST_FATTN_KERNEL_TILE;
    }

    const int ncols2 = ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst);

    // the tile kernel for DKQ=576 only has the ncols2 = 4 and 16 variants
    const best_fattn_kernel tile_kernel = Q->ne[0] == 576 && gqa_ratio % 4 != 0 ? BEST_FATTN_KERNEL_NONE : BEST_FATTN_KERNEL_TILE;

    if (ggml_cuda_fattn_tile_q8_0_KV_supported(dst)) {
        return BEST_FATTN_KERNEL_TILE;
    }

    if (volta_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if (can_use_vector_kernel && Q->ne[1] * ncols2 <= 2) {
            return BEST_FATTN_KERNEL_VEC;
        }
        if (Q->ne[1] * ncols2 <= 16) {
            return tile_kernel; // On Volta tensor cores are only faster for sufficiently large matrices.
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // On CDNA, the sparse MMA kernel is used for DKQ=576 regardless of the head size heuristics.
    if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // AMD MFMA needs a certain minimum batch size to outscale the tile kernel for large head sizes.
    if (amd_mfma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if ((Q->ne[0] <= 64 && Q->ne[1] * ncols2 > 8)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 128 && Q->ne[1] * ncols2 > 16)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 256 && Q->ne[1] * ncols2 > 64)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if (Q->ne[0] > 256 && gqa_opt_applies && Q->ne[1] * ncols2 > 128) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
    }

    // AMD WMMA is faster than the tile kernel if the wide tiles with high arithmetic intensity can be utilized.
    if ((amd_wmma_available(cc) && gqa_opt_applies && Q->ne[0] <= 256) && Q->ne[0] != 40 && Q->ne[0] != 72 &&
            Q->ne[1] * ncols2 > (Q->ne[0] <= 128 ? 8 : 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // Mask-less attention with many queries (e.g. vision encoders) cannot use the GQA tiles above.
    // The WMMA kernel is still much faster than the tile kernel for this case:
    if (amd_wmma_available(cc) && !mask && Q->ne[0] <= 256 && Q->ne[1] >= 128) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // If there are no tensor cores available, use the generic tile kernel:
    if (can_use_vector_kernel) {
        if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
            if (Q->ne[1] == 1) {
                if (!gqa_opt_applies) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            }
        } else {
            if (Q->ne[1] <= 2) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
    }
    return tile_kernel;
}

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst) {
    GGML_ASSERT(dst->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    GGML_ASSERT(K != nullptr);
    GGML_ASSERT(V != nullptr);

    const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel(device, dst);

    const int gqa_ratio = Q->ne[2]/K->ne[2];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));

    const bool gqa_opt_applies =
        gqa_ratio >= 2 && (dst->src[3] || dst->src[9]) &&
        max_bias == 0.0f && K->ne[1] % FATTN_KQ_STRIDE == 0;

    const int sparse_ncols1 =
        dst->src[8] ? 1 : (gqa_opt_applies && gqa_ratio % 2 == 0 ? 1 : 2);

    const bool native_sparse =
        ggml_cuda_flash_attn_ext_tile_shall_use_sparse(dst, sparse_ncols1);

#ifdef GGML_USE_HIP
    auto is_native_hip_kv = [](ggml_type t) {
        return t == GGML_TYPE_F16 || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_ZNQ7_S;
    };
    const bool native_paged_q8 =
        ggml_cuda_fattn_use_paged(dst) &&
        is_native_hip_kv(K->type) && is_native_hip_kv(V->type);
#else
    const bool native_paged_q8 = false;
#endif

    bool need_f16_K = false;
    bool need_f16_V = false;

    switch (kernel) {
        case BEST_FATTN_KERNEL_TILE:
            if (!ggml_cuda_fattn_dense_mask(dst) &&
                    (native_sparse || native_paged_q8 || ggml_cuda_fattn_tile_q8_0_KV_supported(dst))) {
                break;
            }
            need_f16_K = true;
            need_f16_V = true;
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            need_f16_K = true;
            need_f16_V = true;
            break;
        case BEST_FATTN_KERNEL_VEC: {
            const bool f16_fallback = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) == nullptr;
            need_f16_K = K->type == GGML_TYPE_F32 || f16_fallback;
            need_f16_V = V->type == GGML_TYPE_F32 || f16_fallback;
        } break;
        case BEST_FATTN_KERNEL_NONE:
            break;
    }

    const ggml_cuda_flash_attn_ext_extra_data extra =
        ggml_cuda_flash_attn_ext_get_extra_data(dst, need_f16_K, need_f16_V);

    return extra.end - (uintptr_t) dst->data;
}

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_set_device(ctx.device);
    switch (ggml_cuda_get_best_fattn_kernel(ggml_cuda_get_device(), dst)) {
        case BEST_FATTN_KERNEL_NONE:
            GGML_ABORT("fatal error");
        case BEST_FATTN_KERNEL_TILE:
            ggml_cuda_flash_attn_ext_tile(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_VEC:
            ggml_cuda_flash_attn_ext_vec(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
            break;
    }
}

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst) {
    return ggml_cuda_get_best_fattn_kernel(device, dst) != BEST_FATTN_KERNEL_NONE;
}

bool ggml_cuda_flash_attn_ext_indices_supported(
        int device, const ggml_tensor * dst, const ggml_tensor * mask, const ggml_tensor * indices) {
#if defined(GGML_USE_HIP) || defined(GGML_CUDA_USE_CUB)
    const ggml_tensor * Q = dst->src[0];

    // Keep dense fallbacks on the original graph's allocated mask.
    return !dst->src[8] && ggml_cuda_get_best_fattn_kernel(device, dst) == BEST_FATTN_KERNEL_TILE &&
        !ggml_cuda_fattn_dense_mask(dst, indices) && ggml_cuda_flash_attn_ext_tile_shall_use_sparse(dst, 1) &&
        mask->type == GGML_TYPE_F16 && ggml_are_same_shape(mask, dst->src[3]) && mask->nb[0] == sizeof(half) &&
        (indices->type == GGML_TYPE_I32 || indices->type == GGML_TYPE_I64) &&
        indices->nb[0] == ggml_type_size(indices->type) && indices->ne[0] == ggml_get_op_params_i32(dst, 4) &&
        indices->ne[1] == Q->ne[1] && indices->ne[2] == mask->ne[3] && indices->ne[3] == 1;
#else
    GGML_UNUSED_VARS(device, dst, mask, indices);
    return false;
#endif // GGML_USE_HIP || GGML_CUDA_USE_CUB
}

void ggml_cuda_flash_attn_ext_indices(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mask, ggml_tensor * indices) {
    GGML_ASSERT(ggml_cuda_flash_attn_ext_indices_supported(ctx.device, dst, mask, indices));
    ggml_cuda_set_device(ctx.device);
    // The public FLASH_ATTN_EXT operation and the scheduled graph stay unchanged.
    ggml_tensor fused = *dst;
    fused.src[3] = mask;
    fused.src[8] = indices;
    ggml_cuda_flash_attn_ext_tile(ctx, &fused);
}
