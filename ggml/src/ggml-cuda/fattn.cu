#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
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

template <int ncols1>
__launch_bounds__(FATTN_KQ_STRIDE/2, 1)
static __global__ void flash_attn_mask_to_KV_max(
        const half2 * mask_ptr, int * KV_max_ptr, const int ne30, const int64_t s31, const uint3 ne33, const int64_t s33) {
    const half2 * GGML_CUDA_RESTRICT mask   = mask_ptr;
    int         * GGML_CUDA_RESTRICT KV_max = KV_max_ptr;

    const int ne31     = gridDim.x;
    const int tid      = threadIdx.x;
    const int sequence = blockIdx.y;
    const int jt       = blockIdx.x;

    mask += fastmodulo(sequence, ne33)*s33 + jt*ncols1*s31;

    __shared__ int buf_iw[WARP_SIZE];
    if (tid < WARP_SIZE) {
        buf_iw[tid] = 1;
    }
    ggml_cuda_pdl_sync();
    __syncthreads();

    int KV_max_sj = (ne30 - 1) * FATTN_KQ_STRIDE;
    for (; KV_max_sj >= 0; KV_max_sj -= FATTN_KQ_STRIDE) {
        int all_inf = 1;

#pragma unroll
        for (int j = 0; j < ncols1; ++j) {
            const float2 tmp = __half22float2(mask[j*s31 + KV_max_sj/2 + tid]);
            all_inf = all_inf && int(isinf(tmp.x)) && int(isinf(tmp.y));
        }

        all_inf = warp_reduce_all(all_inf);
        if (tid % WARP_SIZE == 0) {
            buf_iw[tid / WARP_SIZE] = all_inf;
        }
        __syncthreads();
        all_inf = buf_iw[tid % WARP_SIZE];
        __syncthreads();
        all_inf = warp_reduce_all(all_inf);

        if (!all_inf) {
            break;
        }
    }

    // If the break in the loop was not triggered, KV_max_sj is now -FATTN_KQ_STRIDE.
    // If the break was triggered it's the lower edge of the tile with the first non-masked values.
    // In either case, walk back the decrementation by FATTN_KQ_STRIDE.
    KV_max_sj += FATTN_KQ_STRIDE;

    if (threadIdx.x != 0) {
        return;
    }

    KV_max[sequence*ne31 + jt] = KV_max_sj;
}

template <int ncols1>
void launch_fattn_mask_to_KV_max(const ggml_cuda_kernel_launch_params & params, const half2 * mask, int * KV_max, int iter_k, int64_t s31, uint3 ne33, int64_t s33) {
    ggml_cuda_kernel_launch(flash_attn_mask_to_KV_max<ncols1>, params, mask, KV_max, iter_k, s31, ne33, s33);
}

#define DECL_FATTN_MASK(ncols1) \
    template void launch_fattn_mask_to_KV_max<ncols1>(const ggml_cuda_kernel_launch_params &, const half2 *, int *, int, int64_t, uint3, int64_t)

DECL_FATTN_MASK(1);
DECL_FATTN_MASK(2);
DECL_FATTN_MASK(4);
DECL_FATTN_MASK(8);
DECL_FATTN_MASK(16);
DECL_FATTN_MASK(32);
DECL_FATTN_MASK(64);

#undef DECL_FATTN_MASK

template<int D> // D == head size
__launch_bounds__(D, 1)
static __global__ void flash_attn_combine_results(
        const float  * VKQ_parts_ptr,
        const float2 * VKQ_meta_ptr,
        float * dst_ptr,
        const int parallel_blocks) {
    ggml_cuda_pdl_lc();
    const float  * GGML_CUDA_RESTRICT VKQ_parts = VKQ_parts_ptr;
    const float2 * GGML_CUDA_RESTRICT VKQ_meta  = VKQ_meta_ptr;
    float        * GGML_CUDA_RESTRICT dst       = dst_ptr;
    // Dimension 0: threadIdx.x
    // Dimension 1: blockIdx.x
    // Dimension 2: blockIdx.y
    // Dimension 3: blockIdx.z
    // Memory layout is permuted with [0, 2, 1, 3]

    const int ne01 = gridDim.x;
    const int ne02 = gridDim.y;

    const int col      = blockIdx.x;
    const int head     = blockIdx.y;
    const int sequence = blockIdx.z;

    const int j_dst_unrolled = (sequence*ne01 + col)*ne02 + head;

    VKQ_parts += j_dst_unrolled * parallel_blocks*D;
    VKQ_meta  += j_dst_unrolled * parallel_blocks;
    dst       += j_dst_unrolled *                 D;

    const int tid = threadIdx.x;
    __builtin_assume(tid < D);

    extern __shared__ float2 meta[];
    ggml_cuda_pdl_sync();
    for (int i = tid; i < 2*parallel_blocks; i += D) {
        ((float *) meta)[i] = ((const float *)VKQ_meta) [i];
    }

    __syncthreads();

    float kqmax = meta[0].x;
    for (int l = 1; l < parallel_blocks; ++l) {
        kqmax = max(kqmax, meta[l].x);
    }

    float VKQ_numerator   = 0.0f;
    float VKQ_denominator = 0.0f;
#if defined(GCN) || defined(CDNA)
    // compute the scales once in shared memory, the unrolled loop then needs few registers and keeps the occupancy
    __syncthreads();
    for (int l = tid; l < parallel_blocks; l += D) {
        meta[l].x = expf(meta[l].x - kqmax);
    }
    __syncthreads();
#pragma unroll 4
    for (int l = 0; l < parallel_blocks; ++l) {
        VKQ_denominator += meta[l].x * meta[l].y;
    }
#pragma unroll 8
    for (int l = 0; l < parallel_blocks; ++l) {
        VKQ_numerator += meta[l].x * VKQ_parts[(int64_t) l*D + tid];
    }
#else
#ifdef GGML_USE_HIP
#pragma unroll 8
#endif // GGML_USE_HIP
    for (int l = 0; l < parallel_blocks; ++l) {
        const float KQ_max_scale = expf(meta[l].x - kqmax);

        VKQ_numerator   += KQ_max_scale * VKQ_parts[l*D + tid];
        VKQ_denominator += KQ_max_scale * meta[l].y;
    }
#endif // defined(GCN) || defined(CDNA)

    dst[tid] = fattn_normalize(VKQ_numerator, VKQ_denominator);
}

template <int DV>
void launch_fattn_combine_results(const ggml_cuda_kernel_launch_params & params, const float * parts, const float2 * meta, float * dst, int parallel_blocks) {
    ggml_cuda_kernel_launch(flash_attn_combine_results<DV>, params, parts, meta, dst, parallel_blocks);
}

#define DECL_FATTN_COMBINE(DV) \
    template void launch_fattn_combine_results<DV>(const ggml_cuda_kernel_launch_params &, const float *, const float2 *, float *, int)

DECL_FATTN_COMBINE(40);
DECL_FATTN_COMBINE(64);
DECL_FATTN_COMBINE(72);
DECL_FATTN_COMBINE(80);
DECL_FATTN_COMBINE(96);
DECL_FATTN_COMBINE(112);
DECL_FATTN_COMBINE(128);
DECL_FATTN_COMBINE(256);
DECL_FATTN_COMBINE(512);

#undef DECL_FATTN_COMBINE

#if !defined(GGML_USE_MUSA)

// columns per thread and pass of flash_attn_mask_to_sparse_indices, fewer for 8 queries to limit the registers for the loads
static constexpr __host__ __device__ int flash_attn_mask_to_sparse_indices_cpt(const int ncols1) {
    return ncols1 == 1 ? 64 : 16;
}

// one list per group of ncols1 queries: a column is selected if any query of the group can see it
// coalesced loads of 8 columns, a thread then compacts cpt contiguous columns
// aligned: ne30, s31, s33 are multiples of 8 and the mask is 16 byte aligned, else the 8 columns are loaded one by one
template <int ncols1, bool oob, bool aligned, int nthreads>
__launch_bounds__(nthreads, 1)
static __global__ void flash_attn_mask_to_sparse_indices(
        const half * mask_ptr, int32_t * indices_ptr, int32_t * counts_ptr, const int ne30, const int n_queries,
        const int n_kv_max, const int64_t s31, const int64_t s33) {
    ggml_cuda_pdl_sync();

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = nthreads/warp_size;
    constexpr int cpt       = flash_attn_mask_to_sparse_indices_cpt(ncols1);
    constexpr int nload     = cpt/8;
    using sel_t = std::conditional_t<nload == 8, uint64_t, std::conditional_t<nload == 4, uint32_t, uint16_t>>;
    static_assert(nload == 8 || nload == 4 || nload == 2, "bad nload");

    const int tid      = threadIdx.x;
    const int warp     = tid / warp_size;
    const int lane     = tid % warp_size;
    const int sequence = blockIdx.y;
    const int group    = blockIdx.x;

    const int q0 = group*ncols1;
    const int q1 = min(q0 + ncols1, n_queries);

    const half * mask = mask_ptr + sequence*s33 + q0*s31;
    int32_t * indices = indices_ptr + (int64_t(sequence)*gridDim.x + group)*n_kv_max;

    __shared__ int warp_counts[nwarps];
    // one byte per 8 columns: bit e is set if column 8*c + e is selected
    __shared__ __align__(8) uint8_t sel_lds[nthreads*nload];

    int row_count = 0;
    for (int i0 = 0; i0 < ne30; i0 += nthreads*cpt) {
        // -inf has all exponent bits set, as does any other non-finite value
        int4 tmp[ncols1][nload];
#pragma unroll
        for (int q = 0; q < ncols1; ++q) {
#pragma unroll
            for (int l = 0; l < nload; ++l) {
                const int i = i0 + 8*(l*nthreads + tid);
                tmp[q][l] = make_int4(0x7c007c00, 0x7c007c00, 0x7c007c00, 0x7c007c00);
                if (oob && q >= q1 - q0) {
                    continue;
                }
                if constexpr (aligned) {
                    if (i < ne30) {
                        ggml_cuda_memcpy_1<16>(&tmp[q][l], mask + q*s31 + i);
                    }
                } else {
                    __align__(16) half h[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        h[e] = i + e < ne30 ? mask[q*s31 + i + e] : __ushort_as_half(0x7c00);
                    }
                    ggml_cuda_memcpy_1<16>(&tmp[q][l], h);
                }
            }
        }
#pragma unroll
        for (int l = 0; l < nload; ++l) {
            uint32_t sel_l = 0;
#pragma unroll
            for (int q = 0; q < ncols1; ++q) {
                const int w[4] = {tmp[q][l].x, tmp[q][l].y, tmp[q][l].z, tmp[q][l].w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    sel_l |= uint32_t((w[k] & 0x00007c00) != 0x00007c00) << (2*k + 0);
                    sel_l |= uint32_t((w[k] & 0x7c000000) != 0x7c000000) << (2*k + 1);
                }
            }
            sel_lds[l*nthreads + tid] = sel_l;
        }
        __syncthreads();

        const int i_t = i0 + tid*cpt;
        sel_t sel_bits;
        memcpy(&sel_bits, sel_lds + tid*nload, sizeof(sel_bits));
        uint64_t sel = sel_bits;

        const int cnt  = __popcll(sel);
        const int incl = warp_prefix_inclusive_sum<int, warp_size>(cnt);
        if (lane == warp_size - 1) {
            warp_counts[warp] = incl;
        }
        __syncthreads();

        int dst   = row_count + incl - cnt;
        int total = 0;
#pragma unroll
        for (int w = 0; w < nwarps; ++w) {
            const int c = warp_counts[w];
            dst   += w < warp ? c : 0;
            total += c;
        }
        while (sel != 0 && dst < n_kv_max) {
            indices[dst++] = i_t + __ffsll((unsigned long long) sel) - 1;
            sel &= sel - 1;
        }
        row_count += total;
        __syncthreads();
    }

    const int count = min(row_count, n_kv_max);
    for (int i = count + tid; i < n_kv_max; i += nthreads) {
        indices[i] = -1;
    }
    if (tid == 0) {
        counts_ptr[int64_t(sequence)*gridDim.x + group] = count;
    }
    __syncthreads();

    // the dependent grid reads indices, signal once the row is complete
    ggml_cuda_pdl_lc();
}
template <bool aligned, int nthreads>
static void launch_mask_to_sparse_indices(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, const int32_t n_queries, const int32_t ncols1, const int32_t n_kv_max,
        const int64_t s31, const int64_t s33, const dim3 blocks_num, cudaStream_t stream) {
    const ggml_cuda_kernel_launch_params launch_params(blocks_num, dim3(nthreads, 1, 1), 0, stream);
    const auto kernel = ncols1 == 1                       ? flash_attn_mask_to_sparse_indices<1, false, aligned, nthreads> :
                        ncols1 == 2 && n_queries % 2 != 0 ? flash_attn_mask_to_sparse_indices<2, true,  aligned, nthreads> :
                        ncols1 == 2                       ? flash_attn_mask_to_sparse_indices<2, false, aligned, nthreads> :
                        n_queries % 8 != 0                ? flash_attn_mask_to_sparse_indices<8, true,  aligned, nthreads> :
                                                            flash_attn_mask_to_sparse_indices<8, false, aligned, nthreads>;
    ggml_cuda_kernel_launch(kernel, launch_params,
        (const half *) mask->data, indices, counts, int(mask->ne[0]), n_queries, n_kv_max, s31, s33);
    CUDA_CHECK(cudaGetLastError());
}

template <bool aligned>
static void launch_mask_to_sparse_indices(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, const int32_t n_queries, const int32_t ncols1, const int32_t n_kv_max,
        const int64_t s31, const int64_t s33, const dim3 blocks_num, cudaStream_t stream) {
    // the smallest block that scans the row in one pass
    const int64_t cpt = flash_attn_mask_to_sparse_indices_cpt(ncols1);
    if (mask->ne[0] <= 256*cpt) {
        launch_mask_to_sparse_indices<aligned, 256>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    } else if (mask->ne[0] <= 512*cpt) {
        launch_mask_to_sparse_indices<aligned, 512>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    } else {
        launch_mask_to_sparse_indices<aligned, 1024>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    }
}
#endif // !defined(GGML_USE_MUSA)

void ggml_cuda_flash_attn_ext_compact_mask(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, int32_t n_queries, int32_t ncols1, int32_t n_kv_max, cudaStream_t stream) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(mask, indices, counts, n_queries, ncols1, n_kv_max, stream);
    GGML_ABORT("sparse flash attention is not supported on MUSA");
#else
    const int64_t s31 = mask->nb[1] / sizeof(half);
    const int64_t s33 = mask->nb[3] / sizeof(half);
    const dim3 blocks_num((n_queries + ncols1 - 1)/ncols1, mask->ne[3], 1);
    // the last group of queries is partial only if ncols1 does not divide n_queries
    GGML_ASSERT(ncols1 == 1 || ncols1 == 2 || ncols1 == 8);

    if (mask->ne[0] % 8 == 0 && s31 % 8 == 0 && s33 % 8 == 0 && (uintptr_t) mask->data % 16 == 0) {
        launch_mask_to_sparse_indices<true>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    } else {
        launch_mask_to_sparse_indices<false>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    }
#endif // !defined(GGML_USE_MUSA)
}

#ifdef GGML_USE_HIP
bool ggml_cuda_flash_attn_ext_tile_shall_use_sparse(const int cc, const ggml_tensor * dst, const int DKQ, const int DV) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];

    const int n_kv_max = ggml_get_op_params_i32(dst, 4);
    const int64_t n_kv = K->ne[1];

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    // the sparse tile variants are compiled without logit softcap, see ggml_cuda_flash_attn_ext_tile_may_use_sparse
    if (!mask || mask->ne[0] != n_kv || mask->ne[1] < Q->ne[1] ||
        mask->ne[2] != 1 || dst->src[5] || n_kv_max <= 0 || max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    // CDNA and RDNA: the cost of the sparse kernel grows with the number of gathered rows nq*n_kv_max,
    // the break even depends on the fraction of selected positions n_kv_max/n_kv. Tuned on gfx908, gfx1100 and gfx1201.
    const int64_t n_gather = Q->ne[1]*int64_t(n_kv_max);
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (4*int64_t(n_kv_max) > n_kv) {
            return 2*n_gather <= n_kv;
        }
        return n_gather <= (8*int64_t(n_kv_max) > n_kv ? 4 : 8)*n_kv;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc) || GGML_CUDA_CC_IS_RDNA3(cc)) {
        if (2*int64_t(n_kv_max) > n_kv) {
            return false;
        }
        return 4*int64_t(n_kv_max) > n_kv ? n_gather <= 4*n_kv : true;
    }
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        if (2*int64_t(n_kv_max) > n_kv) {
            return false;
        }
        if (4*int64_t(n_kv_max) > n_kv) {
            return n_gather <= n_kv;
        }
        return 8*int64_t(n_kv_max) > n_kv ? n_gather <= 2*n_kv : true;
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
    // a mask with a head dimension is not shared by the Q heads of a K/V head, an indexed bias is read per Q head (grouping it is slower on RDNA3)
    bool use_gqa_opt = mask && mask->ne[2] == 1 && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0 &&
        !(ggml_flash_attn_ext_bias_is_indexed(dst) && GGML_CUDA_CC_IS_RDNA3(cc));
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
    // on Ampere and newer the bias bins of grouped Q heads are staged in shared memory with 16 byte copies
    if (ggml_flash_attn_ext_bias_is_indexed(dst) && cp_async_available(cc) && ((uintptr_t) dst->src[7]->data) % 16 != 0) {
        use_gqa_opt = false;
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
    FATTN_VEC_CASES_ALL_D(ZNQ7_L, F16)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_0)
    FATTN_VEC_CASES_ALL_D(ZNQ7_L, Q4_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_1)
    FATTN_VEC_CASES_ALL_D(ZNQ7_L, Q4_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_0)
    FATTN_VEC_CASES_ALL_D(ZNQ7_L, Q5_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_1)
    FATTN_VEC_CASES_ALL_D(ZNQ7_L, Q5_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q8_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q8_0)
    FATTN_VEC_CASES_ALL_D(ZNQ7_L, Q8_0)

    FATTN_VEC_CASES_ALL_D(F16,  BF16)
    FATTN_VEC_CASES_ALL_D(Q4_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q4_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q8_0, BF16)
    FATTN_VEC_CASES_ALL_D(BF16, BF16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, BF16)
    FATTN_VEC_CASES_ALL_D(ZNQ7_L, BF16)

    FATTN_VEC_CASES_ALL_D(F16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q8_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(BF16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(ZNQ7_L, F8_E4M3)

    FATTN_VEC_CASES_ALL_D(F16,  ZNQ7_L)
    FATTN_VEC_CASES_ALL_D(Q4_0, ZNQ7_L)
    FATTN_VEC_CASES_ALL_D(Q4_1, ZNQ7_L)
    FATTN_VEC_CASES_ALL_D(Q5_0, ZNQ7_L)
    FATTN_VEC_CASES_ALL_D(Q5_1, ZNQ7_L)
    FATTN_VEC_CASES_ALL_D(Q8_0, ZNQ7_L)
    FATTN_VEC_CASES_ALL_D(BF16, ZNQ7_L)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, ZNQ7_L)
    FATTN_VEC_CASES_ALL_D(ZNQ7_L, ZNQ7_L)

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
        case GGML_TYPE_ZNQ7_L:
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
        (K->type == GGML_TYPE_ZNQ7_L && V->type == GGML_TYPE_ZNQ7_L);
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

    const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));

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

    const bool bias_indexed = ggml_flash_attn_ext_bias_is_indexed(dst);
    if (bias_indexed) {
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (Q->ne[0] != 128 && !(Q->ne[0] == 64 && logit_softcap == 0.0f)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        if (logit_softcap == 0.0f && Q->ne[1] == 1 && n_kv % FATTN_KQ_STRIDE == 0 &&
                ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type)) {
            return BEST_FATTN_KERNEL_VEC;
        }
        // before Turing and on AMD the mma kernel does not read K/V through kv_rows
        if (kv_rows && !turing_mma_available(cc)) {
            return BEST_FATTN_KERNEL_TILE;
        }
        // tensor cores are only faster for sufficiently large matrices, from 64 columns, grouped Q heads count as columns
        if (volta_mma_available(cc) || turing_mma_available(cc)) {
            return Q->ne[1]*ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst) >= 64 ? BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_TILE;
        }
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

    // the MMA kernel for DKQ=576 (MLA) reads V from the K data, a separate V needs the tile kernel,
    // which has only the ncols2 = 4 and 16 variants for DKQ=576 and does not read K/V through kv_rows
    if (K->ne[0] == 576 && !V_is_K_view) {
        return kv_rows || gqa_ratio % 4 != 0 ? BEST_FATTN_KERNEL_NONE : BEST_FATTN_KERNEL_TILE;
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

    // On RDNA4 and RDNA3 the tile kernel is used for q4_0 and q8_0 K/V with GQA and few Q columns, its configs were tuned on RDNA4.
    if ((GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_RDNA3(cc)) && ggml_cuda_flash_attn_ext_tile_shall_use_quant(cc, dst)) {
        return BEST_FATTN_KERNEL_TILE;
    }

    // For small batch sizes the vector kernel may be preferable over the kernels optimized for large batch sizes:
    // 192 satisfies % 64 == 0 but has no vec instance (DKQ != DV); force it onto the MMA path.
    // the vec kernel cases with an indexed bias are selected above
    const bool can_use_vector_kernel = !bias_indexed && Q->ne[0] <= 256 && Q->ne[0] % 64 == 0 && Q->ne[0] != 192 && n_kv % FATTN_KQ_STRIDE == 0;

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

#ifdef GGML_USE_HIP
    // the sparse tile kernel needs ncols2 > 1, it also handles quantized K/V by converting them to f16
    // the conversion of all of K/V is slower than the vector kernel at small batch sizes unless the GQA ratio is large,
    // K/V are contiguous (fast conversion) and, on RDNA, the context is long
    const bool quantized_kv = ggml_is_quantized(K->type) || ggml_is_quantized(V->type);
    const bool fast_convert = ggml_is_contiguously_allocated(K) && ggml_is_contiguously_allocated(V) &&
        (!GGML_CUDA_CC_IS_RDNA(cc) || n_kv >= 8192);
    if (tile_kernel != BEST_FATTN_KERNEL_NONE &&
            gqa_opt_applies && gqa_ratio % 2 == 0 && (!quantized_kv || Q->ne[1] > 2 || (gqa_ratio >= 12 && fast_convert)) &&
            ggml_cuda_flash_attn_ext_tile_shall_use_sparse(cc, dst, Q->ne[0], V->ne[0])) {
        return BEST_FATTN_KERNEL_TILE;
    }
#endif // GGML_USE_HIP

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
        return t == GGML_TYPE_F16 || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_ZNQ7_L;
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
            need_f16_K = !ggml_cuda_flash_attn_ext_tile_can_use_quant(ggml_cuda_info().devices[device].cc, dst);
            need_f16_V = need_f16_K;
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

    size_t size = extra.end - (uintptr_t) dst->data;

    // For sparse/compact-mask attention, sched_reserve() runs at full n_ctx where
    // ggml_cuda_fattn_dense_mask(dst) is false. At smaller runtime n_kv < sparse_min_rows,
    // dense_mask flips to true and allocates selection_mask (and potentially F16 K/V copies).
    // Include the worst-case dense_mask allocation size so ggml_gallocr never grows mid-prefill.
    if ((dst->src[8] != nullptr || dst->src[9] != nullptr) && Q->ne[1] > 8 && Q->ne[3] == 1 && !ggml_cuda_fattn_dense_mask(dst)) {
        bool dense_possible = true;
#ifdef GGML_USE_HIP
        if (is_native_hip_kv(K->type) && is_native_hip_kv(V->type) &&
                (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) &&
                ((ggml_cuda_sparse_kv_is_paged(K) && ggml_cuda_sparse_kv_is_paged(V)) ||
                 (!dst->src[8] && (K->ne[0] == 128 || K->ne[0] == 256)))) {
            dense_possible = false;
        }
#endif
        if (dense_possible) {
            const int64_t mask_kv_cap = (int64_t) (GGML_CUDA_QSA_MASK_BYTES / (GGML_CUDA_QSA_MASK_QUERY_PAD * sizeof(half)));
            int64_t max_dense_kv = 0;
            if (dst->src[8] != nullptr) {
                const int ncols1 = (gqa_ratio % 2 == 0) ? 1 : 2;
                const int64_t sparse_min_rows = std::max<int64_t>(1024, 2 * ncols1 * dst->src[8]->ne[0]);
                max_dense_kv = std::min<int64_t>({K->ne[1], sparse_min_rows, mask_kv_cap});
            } else {
                const int64_t q_pad = GGML_PAD(Q->ne[1], GGML_CUDA_QSA_MASK_QUERY_PAD);
                max_dense_kv = std::min<int64_t>(K->ne[1], (int64_t) (GGML_CUDA_QSA_MASK_BYTES / (q_pad * sizeof(half))));
            }

            if (max_dense_kv > 0) {
                const size_t selection_mask_bytes = std::min<size_t>(
                    GGML_CUDA_QSA_MASK_BYTES,
                    (size_t) max_dense_kv * GGML_PAD(Q->ne[1], GGML_CUDA_QSA_MASK_QUERY_PAD) * sizeof(half));

                bool dense_need_f16_K = need_f16_K;
                bool dense_need_f16_V = need_f16_V;
                if (kernel == BEST_FATTN_KERNEL_TILE) {
                    dense_need_f16_K = !ggml_cuda_flash_attn_ext_tile_can_use_quant(ggml_cuda_info().devices[device].cc, dst);
                    dense_need_f16_V = dense_need_f16_K;
                }

                const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));

                size_t dense_size = ggml_nbytes(dst);
                dense_size = GGML_PAD(dense_size, 128) + selection_mask_bytes;

                if (dense_need_f16_K && K->type != GGML_TYPE_F16) {
                    dense_size = GGML_PAD(dense_size, 128) +
                        (size_t) K->ne[0] * max_dense_kv * K->ne[2] * K->ne[3] * ggml_type_size(GGML_TYPE_F16);
                }
                if (dense_need_f16_V && V->type != GGML_TYPE_F16 && !V_is_K_view) {
                    dense_size = GGML_PAD(dense_size, 128) +
                        (size_t) V->ne[0] * max_dense_kv * V->ne[2] * V->ne[3] * ggml_type_size(GGML_TYPE_F16);
                }

                const bool K_paged = ggml_cuda_sparse_kv_is_paged(K);
                const bool V_paged = ggml_cuda_sparse_kv_is_paged(V);
                if (K_paged || V_paged) {
                    const int64_t staging_rows = std::min<int64_t>(max_dense_kv, ggml_cuda_qsa_staging_rows(K, V));
                    if (K_paged) {
                        dense_size = GGML_PAD(dense_size, 128) +
                            (size_t) staging_rows * ggml_cuda_fattn_row_bytes(K) * K->ne[2] * K->ne[3];
                    }
                    if (V_paged) {
                        dense_size = GGML_PAD(dense_size, 128) +
                            (size_t) staging_rows * ggml_cuda_fattn_row_bytes(V) * V->ne[2] * V->ne[3];
                    }
                    if (staging_rows < max_dense_kv) {
                        dense_size = GGML_PAD(dense_size, 128);
                        dense_size += GGML_CUDA_QSA_STAGING_PARTS * ggml_nbytes(dst);
                        dense_size += (GGML_CUDA_QSA_STAGING_PARTS + 1) * ggml_nrows(dst) * sizeof(float2);
                    }
                }

                size = std::max(size, dense_size);
            }
        }
    }

    return size;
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
