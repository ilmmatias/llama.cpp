#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "fwht.cuh"
#include "sparse-kv.cuh"
#include "rope.cuh"
#include "znq.cuh"

// wide FWHT blocks use one row per thread block with this many threads
#define GGML_CUDA_FWHT_BLOCK_NT 256

template <int N, typename T>
__launch_bounds__(4*ggml_cuda_get_physical_warp_size(), 1)
__global__ void fwht_cuda(const T * src, float * dst, const int64_t n_rows, const float scale) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;

    if (r >= n_rows) {
        return;
    }

    src += r * N;
    dst += r * N;

    static constexpr int el_w = N / warp_size;
    float     reg[el_w];
    const int lane = threadIdx.x;

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        reg[i] = ggml_cuda_cast<float>(src[i * warp_size + lane]) * scale;
    }

#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; j++) {
            const float val  = reg[j];
            const float val2 = ggml_cuda_shfl_xor_sync<warp_size>(val, h);

            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

#pragma unroll
    for (int h = warp_size; h < N; h *= 2) {
        const int step = h / warp_size;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; k++) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];

                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        dst[i * warp_size + lane] = reg[i];
    }
}

// Wide blocks: one row per thread block instead of per warp, so each thread keeps N/NT
// values rather than N/32. Stages below the warp width still shuffle, those up to the
// block width go through shared memory, and the rest stay in registers.
template <int N, int NT, typename T>
__launch_bounds__(NT, 1)
__global__ void fwht_cuda_block(const T * src, float * dst, const int64_t n_rows, const float scale) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int NE        = N / NT;
    static_assert(NE >= 1 && N % NT == 0 && NT % warp_size == 0, "bad FWHT block shape");

    __shared__ float s[N];

    const int64_t r = blockIdx.x;
    if (r >= n_rows) {
        return;
    }

    src += r * N;
    dst += r * N;

    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;

    ggml_cuda_pdl_sync();

    float reg[NE];
#pragma unroll
    for (int i = 0; i < NE; ++i) {
        reg[i] = ggml_cuda_cast<float>(src[i * NT + tid]) * scale;
    }

    // stages within a warp: partner differs in the lane bits
#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = ggml_cuda_shfl_xor(val, h, warp_size);
            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

    // stages across warps: partner differs in the thread-index bits above the lane
#pragma unroll
    for (int h = warp_size; h < NT; h *= 2) {
#pragma unroll
        for (int j = 0; j < NE; j++) {
            s[j * NT + tid] = reg[j];
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = s[j * NT + (tid ^ h)];
            reg[j] = (tid & h) == 0 ? val + val2 : val2 - val;
        }
        __syncthreads();
    }

    // stages above the block width: partner is another register of the same thread
#pragma unroll
    for (int h = NT; h < N; h *= 2) {
        const int step = h / NT;
#pragma unroll
        for (int j = 0; j < NE; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; k++) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < NE; ++i) {
        dst[i * NT + tid] = reg[i];
    }
}

template <typename T>
static bool ggml_cuda_op_fwht_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst) {
    const int     n    = src->ne[0];
    const int64_t rows = ggml_nrows(src);

    const T *     src_d = (const T *) src->data;
    float *       dst_d = (float *) dst->data;

    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int rows_per_block = 4;

    const int64_t num_blocks = (rows + rows_per_block - 1) / rows_per_block;

    cudaStream_t                         stream = ctx.stream();
    dim3                                 grid_dims(num_blocks, 1, 1);
    dim3                                 block_dims(warp_size, rows_per_block, 1);
    const ggml_cuda_kernel_launch_params launch_params =
        ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);

    const float scale = 1 / sqrtf(n);

    switch (n) {
        case 64:
            ggml_cuda_kernel_launch(fwht_cuda<64, T>, launch_params, src_d, dst_d, rows, scale);
            return true;
        case 128:
            ggml_cuda_kernel_launch(fwht_cuda<128, T>, launch_params, src_d, dst_d, rows, scale);
            return true;
        case 256:
            ggml_cuda_kernel_launch(fwht_cuda<256, T>, launch_params, src_d, dst_d, rows, scale);
            return true;
        case 512:
            ggml_cuda_kernel_launch(fwht_cuda<512, T>, launch_params, src_d, dst_d, rows, scale);
            return true;
        default:
            break;
    }

    // wide blocks: one row per thread block
    {
        constexpr int nt = GGML_CUDA_FWHT_BLOCK_NT;

        dim3 grid_dims_w(rows, 1, 1);
        dim3 block_dims_w(nt, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params_w =
            ggml_cuda_kernel_launch_params(grid_dims_w, block_dims_w, 0, stream);

        switch (n) {
            case 1024:
                ggml_cuda_kernel_launch(fwht_cuda_block<1024, nt, T>, launch_params_w, src_d, dst_d, rows, scale);
                return true;
            case 2048:
                ggml_cuda_kernel_launch(fwht_cuda_block<2048, nt, T>, launch_params_w, src_d, dst_d, rows, scale);
                return true;
            case 4096:
                ggml_cuda_kernel_launch(fwht_cuda_block<4096, nt, T>, launch_params_w, src_d, dst_d, rows, scale);
                return true;
#if !defined(GGML_USE_MUSA)
            // 32 KB of shared memory, above the MUSA limit; falls back there
            case 8192:
                ggml_cuda_kernel_launch(fwht_cuda_block<8192, nt, T>, launch_params_w, src_d, dst_d, rows, scale);
                return true;
#endif // !defined(GGML_USE_MUSA)
            default:
                return false;
        }
    }
}

bool ggml_cuda_op_mul_mat_use_fwht(const struct ggml_tensor * op) {
    const struct ggml_tensor * a = op->src[0];
    const struct ggml_tensor * b = op->src[1];

    return op->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
           a->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
           (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_F16) && ggml_is_contiguous(b) && ggml_is_contiguous(op) &&
           ggml_are_same_shape(b, op);
}

bool ggml_cuda_op_fwht(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_shape(src, dst));
    if (!ggml_is_contiguous(src) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32) {
        return false;
    }

    switch (src->type) {
        case GGML_TYPE_F32:
            return ggml_cuda_op_fwht_impl<float>(ctx, src, dst);
        case GGML_TYPE_F16:
            return ggml_cuda_op_fwht_impl<half>(ctx, src, dst);
        default:
            return false;
    }
}

void * ggml_cuda_sparse_host_device_ptr(const ggml_tensor * tensor);

struct fwht_rope_params {
    const int32_t * pos;
    const float *   freq_factors;
    int64_t         s01;
    int64_t         s02;
    int32_t         ne01;
    int32_t         ne02;
    int32_t         n_dims;
    int32_t         n_offs;
    float           freq_scale;
    float           ext_factor;
    float           attn_factor;
    float           theta_scale;
    rope_corr_dims  corr_dims;
    mrope_sections  sections;
    bool            is_neox;
    bool            is_mrope;
    bool            is_imrope;
};

template <int N, typename T, typename idx_t, ggml_type DST_TYPE, bool USE_LDS_TABLES, bool HAS_ROPE>
__launch_bounds__(128, 2)
static __global__ void fwht_set_rows_cuda(
        const T * __restrict__ src,
        const idx_t * __restrict__ idxs,
        char * __restrict__ dst,
        const int64_t n_rows,
        const int64_t fwhts_per_tok,
        const int64_t dst_row_stride,
        const float scale,
        const fwht_rope_params rp) {
    constexpr int WARPS = 4;
    constexpr int warp_size = 32;
    constexpr int el_w = N / warp_size;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;

    const uint2 * nv_tbl = nullptr;
    const uint2 * nc_tbl = nullptr;
    if constexpr (DST_TYPE == GGML_TYPE_ZNQ7_S && USE_LDS_TABLES) {
        __shared__ uint2 val_lds[512];
        __shared__ uint2 code_lds[512];
        const int tid = warp * warp_size + lane;
        const uint4 * src_val4  = reinterpret_cast<const uint4 *>(znq7_s_nearest_val);
        const uint4 * src_code4 = reinterpret_cast<const uint4 *>(znq7_s_nearest_code);
        uint4 * dst_val4  = reinterpret_cast<uint4 *>(val_lds);
        uint4 * dst_code4 = reinterpret_cast<uint4 *>(code_lds);
        for (int idx = tid; idx < 256; idx += WARPS * warp_size) {
            dst_val4[idx]  = src_val4[idx];
            dst_code4[idx] = src_code4[idx];
        }
        __syncthreads();
        nv_tbl = val_lds;
        nc_tbl = code_lds;
    } else if constexpr (DST_TYPE == GGML_TYPE_ZNQ7_S) {
        nv_tbl = znq7_s_nearest_val;
        nc_tbl = znq7_s_nearest_code;
    }

    constexpr int SMEM_COLS = HAS_ROPE ? N : (N == 64 ? 64 : 128);
    __shared__ float row_smem[WARPS][(HAS_ROPE || DST_TYPE == GGML_TYPE_ZNQ7_S) ? SMEM_COLS : 1];

    const int64_t r = int64_t(blockIdx.x) * WARPS + warp;
    if (r >= n_rows) {
        return;
    }

    float reg[el_w];
    ggml_cuda_pdl_sync();

    if constexpr (HAS_ROPE) {
        const int64_t i2 = r / rp.ne01;
        const int64_t i1 = r - i2 * rp.ne01;
        const T * src_row = src + i1 * rp.s01 + i2 * rp.s02;
#pragma unroll
        for (int i = 0; i < el_w; ++i) {
            row_smem[warp][i * warp_size + lane] = ggml_cuda_cast<float>(src_row[i * warp_size + lane]);
        }
        __syncwarp();

#pragma unroll
        for (int i = 0; i < el_w; ++i) {
            const int c = i * warp_size + lane;
            if (c < rp.n_offs || c >= rp.n_offs + rp.n_dims) {
                reg[i] = row_smem[warp][c] * scale;
            } else {
                const int rel = c - rp.n_offs;
                int c0, c1, iw;
                bool is_hi;
                if (!rp.is_neox && !rp.is_mrope) {
                    iw = rel & ~1;
                    is_hi = (rel & 1) != 0;
                    c0 = rp.n_offs + iw;
                    c1 = c0 + 1;
                } else {
                    const int half_d = rp.n_dims >> 1;
                    is_hi = rel >= half_d;
                    const int half_off = is_hi ? (rel - half_d) : rel;
                    iw = half_off << 1;
                    c0 = rp.n_offs + half_off;
                    c1 = c0 + half_d;
                }

                const int32_t pos_val = rp.is_mrope
                    ? rp.pos[rope_mrope_pos_idx(iw, int(i2), rp.ne02, rp.sections, rp.is_imrope)]
                    : rp.pos[i2];
                const float theta_base = float(pos_val) * powf(rp.theta_scale, float(iw >> 1));
                const float freq_factor = rp.freq_factors ? rp.freq_factors[iw >> 1] : 1.0f;
                float cos_theta, sin_theta;
                rope_yarn<true>(theta_base / freq_factor, rp.freq_scale, rp.corr_dims, iw,
                        rp.ext_factor, rp.attn_factor, cos_theta, sin_theta);

                const float x0 = row_smem[warp][c0];
                const float x1 = row_smem[warp][c1];
                reg[i] = (is_hi ? (x0 * sin_theta + x1 * cos_theta) : (x0 * cos_theta - x1 * sin_theta)) * scale;
            }
        }
        __syncwarp();
    } else {
        const T * src_row = src + r * N;
#pragma unroll
        for (int i = 0; i < el_w; ++i) {
            reg[i] = ggml_cuda_cast<float>(src_row[i * warp_size + lane]) * scale;
        }
    }

#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; j++) {
            const float val  = reg[j];
            const float val2 = ggml_cuda_shfl_xor_sync<warp_size>(val, h);
            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

#pragma unroll
    for (int h = warp_size; h < N; h *= 2) {
        const int step = h / warp_size;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; k++) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

    if constexpr (DST_TYPE == GGML_TYPE_F32) {
        float * out = reinterpret_cast<float *>(dst) + r * N;
#pragma unroll
        for (int i = 0; i < el_w; ++i) {
            out[i * warp_size + lane] = reg[i];
        }
        return;
    } else {
        const int64_t tok_idx  = r / fwhts_per_tok;
        const int64_t blk_base = (r % fwhts_per_tok) * el_w;
        const int64_t dst_row  = idxs[tok_idx];
        char * dst_row_p = dst + dst_row * dst_row_stride;

        if constexpr (DST_TYPE == GGML_TYPE_F16) {
            half * out = reinterpret_cast<half *>(dst_row_p) + blk_base * 32;
#pragma unroll
            for (int b = 0; b < el_w; ++b) {
                out[b * 32 + lane] = __float2half_rn(reg[b]);
            }
        } else if constexpr (DST_TYPE == GGML_TYPE_Q8_0) {
            __shared__ uint16_t q8_smem[WARPS][17];
#pragma unroll
            for (int b = 0; b < el_w; ++b) {
                const float x = reg[b];
                float amax = fabsf(x);
                amax = fmaxf(amax, znq_shfl_xor_f32<16>(amax));
                amax = fmaxf(amax, znq_shfl_xor_f32<8>(amax));
                amax = fmaxf(amax, znq_shfl_xor_f32<4>(amax));
                amax = fmaxf(amax, znq_shfl_xor_f32<2>(amax));
                amax = fmaxf(amax, znq_shfl_xor_f32<1>(amax));
                const float d  = amax / 127.0f;
                const float id = d > 0.0f ? 1.0f / d : 0.0f;
                const uint8_t q = uint8_t(int8_t(roundf(x * id)));
                uint8_t * q8_bytes = reinterpret_cast<uint8_t *>(&q8_smem[warp][1]);
                if (lane == 0) {
                    const half dh = __float2half_rn(d);
                    q8_smem[warp][0] = *reinterpret_cast<const uint16_t *>(&dh);
                }
                q8_bytes[lane] = q;
                __syncwarp();
                uint16_t * dst_u16 = reinterpret_cast<uint16_t *>(dst_row_p + size_t(blk_base + b) * sizeof(block_q8_0));
                if (lane < 17) {
                    dst_u16[lane] = q8_smem[warp][lane];
                }
                __syncwarp();
            }
        } else {
            static_assert(DST_TYPE == GGML_TYPE_ZNQ7_S);
            __shared__ uint32_t pack_smem[WARPS][N == 64 ? 14 : 28];
            if constexpr (N == 64) {
                row_smem[warp][0 * 32 + lane] = reg[0];
                row_smem[warp][1 * 32 + lane] = reg[1];
                __syncwarp();
                if (lane < 16) {
                    const float4 v = reinterpret_cast<const float4 *>(row_smem[warp])[lane];
                    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                    amax = fmaxf(amax, znq_shfl_xor_f32<4>(amax));
                    amax = fmaxf(amax, znq_shfl_xor_f32<2>(amax));
                    amax = fmaxf(amax, znq_shfl_xor_f32<1>(amax));
                    uint8_t  sc = 0;
                    int      best_book = 0;
                    uint32_t packed24 = 0;
                    znq7_s_quantize_block_wave32_cuda(v, amax, nv_tbl, nc_tbl, sc, best_book, packed24);
                    znq7_s_pack_block_smem_8lanes(lane & 7, sc, best_book, packed24, &pack_smem[warp][(lane >> 3) * 7]);
                }
                __syncwarp();
                uint32_t * dst_u32 = reinterpret_cast<uint32_t *>(dst_row_p + size_t(blk_base) * sizeof(block_znq7_s));
                if (lane < 14) {
                    dst_u32[lane] = pack_smem[warp][lane];
                }
            } else {
#pragma unroll
                for (int b0 = 0; b0 < el_w; b0 += 4) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        row_smem[warp][k * 32 + lane] = reg[b0 + k];
                    }
                    __syncwarp();
                    const float4 v = reinterpret_cast<const float4 *>(row_smem[warp])[lane];
                    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                    amax = fmaxf(amax, znq_shfl_xor_f32<4>(amax));
                    amax = fmaxf(amax, znq_shfl_xor_f32<2>(amax));
                    amax = fmaxf(amax, znq_shfl_xor_f32<1>(amax));
                    uint8_t  sc = 0;
                    int      best_book = 0;
                    uint32_t packed24 = 0;
                    znq7_s_quantize_block_wave32_cuda(v, amax, nv_tbl, nc_tbl, sc, best_book, packed24);
                    znq7_s_pack_block_smem_8lanes(lane & 7, sc, best_book, packed24, &pack_smem[warp][(lane >> 3) * 7]);
                    __syncwarp();
                    uint32_t * dst_u32 = reinterpret_cast<uint32_t *>(dst_row_p + size_t(blk_base + b0) * sizeof(block_znq7_s));
                    if (lane < 28) {
                        dst_u32[lane] = pack_smem[warp][lane];
                    }
                    __syncwarp();
                }
            }
        }
    }
}

template <int N, typename T, typename idx_t, bool HAS_ROPE>
static void launch_fwht_set_rows_type(
        const T * src_d, const idx_t * idxs_d, char * dst_d,
        int64_t rows, int64_t fwhts_per_tok, int64_t dst_row_stride,
        float scale, ggml_type dst_type, const fwht_rope_params & rp, cudaStream_t stream) {
    constexpr int WARPS = 4;
    const int64_t num_blocks = (rows + WARPS - 1) / WARPS;
    dim3 grid_dims(num_blocks, 1, 1);
    dim3 block_dims(32, WARPS, 1);
    const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, 0, stream);

    if (dst_type == GGML_TYPE_F32) {
        ggml_cuda_kernel_launch(fwht_set_rows_cuda<N, T, idx_t, GGML_TYPE_F32, false, HAS_ROPE>, launch_params,
                src_d, idxs_d, dst_d, rows, fwhts_per_tok, dst_row_stride, scale, rp);
    } else if (dst_type == GGML_TYPE_F16) {
        ggml_cuda_kernel_launch(fwht_set_rows_cuda<N, T, idx_t, GGML_TYPE_F16, false, HAS_ROPE>, launch_params,
                src_d, idxs_d, dst_d, rows, fwhts_per_tok, dst_row_stride, scale, rp);
    } else if (dst_type == GGML_TYPE_Q8_0) {
        ggml_cuda_kernel_launch(fwht_set_rows_cuda<N, T, idx_t, GGML_TYPE_Q8_0, false, HAS_ROPE>, launch_params,
                src_d, idxs_d, dst_d, rows, fwhts_per_tok, dst_row_stride, scale, rp);
    } else {
        GGML_ASSERT(dst_type == GGML_TYPE_ZNQ7_S);
        if (rows <= 8) {
            ggml_cuda_kernel_launch(fwht_set_rows_cuda<N, T, idx_t, GGML_TYPE_ZNQ7_S, false, HAS_ROPE>, launch_params,
                    src_d, idxs_d, dst_d, rows, fwhts_per_tok, dst_row_stride, scale, rp);
        } else {
            ggml_cuda_kernel_launch(fwht_set_rows_cuda<N, T, idx_t, GGML_TYPE_ZNQ7_S, true, HAS_ROPE>, launch_params,
                    src_d, idxs_d, dst_d, rows, fwhts_per_tok, dst_row_stride, scale, rp);
        }
    }
}

template <typename T, typename idx_t, bool HAS_ROPE>
static void launch_fwht_set_rows_n(
        int n, const T * src_d, const idx_t * idxs_d, char * dst_d,
        int64_t rows, int64_t fwhts_per_tok, int64_t dst_row_stride,
        float scale, ggml_type dst_type, const fwht_rope_params & rp, cudaStream_t stream) {
    switch (n) {
        case 64:  launch_fwht_set_rows_type<64 , T, idx_t, HAS_ROPE>(src_d, idxs_d, dst_d, rows, fwhts_per_tok, dst_row_stride, scale, dst_type, rp, stream); break;
        case 128: launch_fwht_set_rows_type<128, T, idx_t, HAS_ROPE>(src_d, idxs_d, dst_d, rows, fwhts_per_tok, dst_row_stride, scale, dst_type, rp, stream); break;
        case 256: launch_fwht_set_rows_type<256, T, idx_t, HAS_ROPE>(src_d, idxs_d, dst_d, rows, fwhts_per_tok, dst_row_stride, scale, dst_type, rp, stream); break;
        case 512: launch_fwht_set_rows_type<512, T, idx_t, HAS_ROPE>(src_d, idxs_d, dst_d, rows, fwhts_per_tok, dst_row_stride, scale, dst_type, rp, stream); break;
        default: GGML_ABORT("unsupported FWHT+SET_ROWS size");
    }
}

static fwht_rope_params make_fwht_rope_params(const ggml_tensor * rope) {
    const ggml_tensor * src = rope->src[0];
    const ggml_tensor * pos = rope->src[1];
    const ggml_tensor * ff  = rope->src[2];

    const int32_t n_dims     = ((const int32_t *) rope->op_params)[1];
    const int32_t mode       = ((const int32_t *) rope->op_params)[2];
    const int32_t n_ctx_orig = ((const int32_t *) rope->op_params)[4];
    const int32_t n_offs     = ((const int32_t *) rope->op_params)[15];

    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    mrope_sections sections;
    memcpy(&freq_base,   (const int32_t *) rope->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) rope->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) rope->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (const int32_t *) rope->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) rope->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) rope->op_params + 10, sizeof(float));
    memcpy(&sections.v,  (const int32_t *) rope->op_params + 11, sizeof(int) * 4);

    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, ggml_rope_get_truncate(rope), corr_dims.v);

    const size_t el_sz = ggml_type_size(src->type);
    return fwht_rope_params {
        /* .pos          = */ (const int32_t *) pos->data,
        /* .freq_factors = */ ff ? (const float *) ff->data : nullptr,
        /* .s01          = */ int64_t(src->nb[1] / el_sz),
        /* .s02          = */ int64_t(src->nb[2] / el_sz),
        /* .ne01         = */ int32_t(src->ne[1]),
        /* .ne02         = */ int32_t(src->ne[2]),
        /* .n_dims       = */ n_dims,
        /* .n_offs       = */ n_offs,
        /* .freq_scale   = */ freq_scale,
        /* .ext_factor   = */ ext_factor,
        /* .attn_factor  = */ attn_factor,
        /* .theta_scale  = */ powf(freq_base, -2.0f / n_dims),
        /* .corr_dims    = */ corr_dims,
        /* .sections     = */ sections,
        /* .is_neox      = */ (mode & GGML_ROPE_TYPE_NEOX) != 0,
        /* .is_mrope     = */ (mode & GGML_ROPE_TYPE_MROPE) != 0,
        /* .is_imrope    = */ mode == GGML_ROPE_TYPE_IMROPE,
    };
}

static bool fwht_set_rows_target_supported(const ggml_tensor * fwht, const ggml_tensor * set_rows) {
    const ggml_tensor * idxs = set_rows->src[1];
    const int64_t n = fwht->ne[0];
    if (set_rows->ne[2] != 1 || set_rows->ne[3] != 1 || idxs->ne[1] != 1 || idxs->ne[2] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(set_rows->src[0]) || set_rows->src[0]->ne[1] != idxs->ne[0]) {
        return false;
    }
    if (!ggml_is_contiguous(idxs) || (idxs->type != GGML_TYPE_I64 && idxs->type != GGML_TYPE_I32)) {
        return false;
    }
    if (set_rows->ne[0] % n != 0 || ggml_nelements(fwht) != set_rows->src[0]->ne[0] * set_rows->src[0]->ne[1]) {
        return false;
    }
    if (set_rows->type == GGML_TYPE_F16 || set_rows->type == GGML_TYPE_Q8_0) {
        return (set_rows->nb[1] & 1) == 0;
    }
    if (set_rows->type == GGML_TYPE_ZNQ7_S) {
        return (set_rows->nb[1] & 3) == 0;
    }
    return false;
}

bool ggml_cuda_op_fwht_set_rows_supported(const ggml_tensor * fwht, const ggml_tensor * set_rows) {
    if (!ggml_cuda_op_mul_mat_use_fwht(fwht) || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    if (ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size != 32) {
        return false;
    }
    const ggml_tensor * src = fwht->src[1];
    const int64_t n = src->ne[0];
    if (n != 64 && n != 128 && n != 256 && n != 512) {
        return false;
    }
    return fwht_set_rows_target_supported(fwht, set_rows);
}

void ggml_cuda_op_fwht_set_rows_fused(ggml_backend_cuda_context & ctx, const ggml_tensor * fwht, ggml_tensor * set_rows) {
    GGML_ASSERT(ggml_cuda_op_fwht_set_rows_supported(fwht, set_rows));
    const ggml_tensor * src  = fwht->src[1];
    const ggml_tensor * idxs = set_rows->src[1];

    const int     n              = (int) src->ne[0];
    const int64_t rows           = ggml_nrows(src);
    const int64_t fwhts_per_tok  = set_rows->ne[0] / n;
    const float   scale          = 1.0f / sqrtf(float(n));
    char *        dst_d          = reinterpret_cast<char *>(ggml_cuda_sparse_host_device_ptr(set_rows));
    cudaStream_t  stream         = ctx.stream();
    const fwht_rope_params rp{};

    if (src->type == GGML_TYPE_F32) {
        if (idxs->type == GGML_TYPE_I64) {
            launch_fwht_set_rows_n<float, int64_t, false>(n, (const float *) src->data, (const int64_t *) idxs->data, dst_d,
                    rows, fwhts_per_tok, set_rows->nb[1], scale, set_rows->type, rp, stream);
        } else {
            launch_fwht_set_rows_n<float, int32_t, false>(n, (const float *) src->data, (const int32_t *) idxs->data, dst_d,
                    rows, fwhts_per_tok, set_rows->nb[1], scale, set_rows->type, rp, stream);
        }
    } else {
        GGML_ASSERT(src->type == GGML_TYPE_F16);
        if (idxs->type == GGML_TYPE_I64) {
            launch_fwht_set_rows_n<half, int64_t, false>(n, (const half *) src->data, (const int64_t *) idxs->data, dst_d,
                    rows, fwhts_per_tok, set_rows->nb[1], scale, set_rows->type, rp, stream);
        } else {
            launch_fwht_set_rows_n<half, int32_t, false>(n, (const half *) src->data, (const int32_t *) idxs->data, dst_d,
                    rows, fwhts_per_tok, set_rows->nb[1], scale, set_rows->type, rp, stream);
        }
    }

    ggml_cuda_sparse_kv_sync_rows(ctx, set_rows, idxs);
}

bool ggml_cuda_op_rope_fwht_supported(const ggml_tensor * rope, const ggml_tensor * fwht) {
    if (rope->op != GGML_OP_ROPE || !ggml_cuda_op_mul_mat_use_fwht(fwht)) {
        return false;
    }
    if (ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size != 32) {
        return false;
    }
    if (fwht->src[1] != rope || fwht->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * src = rope->src[0];
    const ggml_tensor * pos = rope->src[1];
    const ggml_tensor * ff  = rope->src[2];
    if (src->type != GGML_TYPE_F32 && src->type != GGML_TYPE_F16) {
        return false;
    }
    if (src->ne[3] != 1 || src->nb[0] != ggml_type_size(src->type)) {
        return false;
    }
    const int64_t n = src->ne[0];
    if (n != 64 && n != 128 && n != 256 && n != 512) {
        return false;
    }
    if (rope->ne[0] != n || fwht->ne[0] != n || !ggml_is_contiguous(rope) || !ggml_is_contiguous(fwht)) {
        return false;
    }
    if (pos->type != GGML_TYPE_I32 || (ff != nullptr && ff->type != GGML_TYPE_F32)) {
        return false;
    }
    const int32_t n_dims = ((const int32_t *) rope->op_params)[1];
    const int32_t mode   = ((const int32_t *) rope->op_params)[2];
    const int32_t n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_dims <= 0 || (n_dims & 1) != 0 || n_offs < 0 || n_offs + n_dims > n) {
        return false;
    }
    const bool is_neox   = (mode & GGML_ROPE_TYPE_NEOX) != 0;
    const bool is_mrope  = (mode & GGML_ROPE_TYPE_MROPE) != 0;
    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;
    const bool is_vision = mode == GGML_ROPE_TYPE_VISION;
    if (is_vision || (is_neox && is_mrope && !is_imrope)) {
        return false;
    }
    if (is_mrope) {
        mrope_sections sections;
        memcpy(&sections.v, (const int32_t *) rope->op_params + 11, sizeof(int) * 4);
        if (sections.v[0] <= 0 && sections.v[1] <= 0 && sections.v[2] <= 0 && sections.v[3] <= 0) {
            return false;
        }
    }
    return true;
}

void ggml_cuda_op_rope_fwht_fused(ggml_backend_cuda_context & ctx, const ggml_tensor * rope, ggml_tensor * fwht) {
    GGML_ASSERT(ggml_cuda_op_rope_fwht_supported(rope, fwht));
    const ggml_tensor * src = rope->src[0];
    const int     n     = (int) src->ne[0];
    const int64_t rows  = ggml_nrows(src);
    const float   scale = 1.0f / sqrtf(float(n));
    const fwht_rope_params rp = make_fwht_rope_params(rope);
    cudaStream_t  stream = ctx.stream();

    if (src->type == GGML_TYPE_F32) {
        launch_fwht_set_rows_n<float, int64_t, true>(n, (const float *) src->data, nullptr, (char *) fwht->data,
                rows, 1, 0, scale, GGML_TYPE_F32, rp, stream);
    } else {
        launch_fwht_set_rows_n<half, int64_t, true>(n, (const half *) src->data, nullptr, (char *) fwht->data,
                rows, 1, 0, scale, GGML_TYPE_F32, rp, stream);
    }
}

bool ggml_cuda_op_rope_fwht_set_rows_supported(const ggml_tensor * rope, const ggml_tensor * fwht, const ggml_tensor * set_rows) {
    if (!ggml_cuda_op_rope_fwht_supported(rope, fwht) || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    if (rope->src[0]->ne[1] != set_rows->ne[0] / fwht->ne[0]) {
        return false;
    }
    return fwht_set_rows_target_supported(fwht, set_rows);
}

void ggml_cuda_op_rope_fwht_set_rows_fused(
        ggml_backend_cuda_context & ctx, const ggml_tensor * rope, const ggml_tensor * fwht, ggml_tensor * set_rows) {
    GGML_ASSERT(ggml_cuda_op_rope_fwht_set_rows_supported(rope, fwht, set_rows));
    const ggml_tensor * src  = rope->src[0];
    const ggml_tensor * idxs = set_rows->src[1];
    const int     n              = (int) src->ne[0];
    const int64_t rows           = ggml_nrows(src);
    const int64_t fwhts_per_tok  = set_rows->ne[0] / n;
    const float   scale          = 1.0f / sqrtf(float(n));
    char *        dst_d          = reinterpret_cast<char *>(ggml_cuda_sparse_host_device_ptr(set_rows));
    const fwht_rope_params rp    = make_fwht_rope_params(rope);
    cudaStream_t  stream         = ctx.stream();

    if (src->type == GGML_TYPE_F32) {
        if (idxs->type == GGML_TYPE_I64) {
            launch_fwht_set_rows_n<float, int64_t, true>(n, (const float *) src->data, (const int64_t *) idxs->data, dst_d,
                    rows, fwhts_per_tok, set_rows->nb[1], scale, set_rows->type, rp, stream);
        } else {
            launch_fwht_set_rows_n<float, int32_t, true>(n, (const float *) src->data, (const int32_t *) idxs->data, dst_d,
                    rows, fwhts_per_tok, set_rows->nb[1], scale, set_rows->type, rp, stream);
        }
    } else {
        if (idxs->type == GGML_TYPE_I64) {
            launch_fwht_set_rows_n<half, int64_t, true>(n, (const half *) src->data, (const int64_t *) idxs->data, dst_d,
                    rows, fwhts_per_tok, set_rows->nb[1], scale, set_rows->type, rp, stream);
        } else {
            launch_fwht_set_rows_n<half, int32_t, true>(n, (const half *) src->data, (const int32_t *) idxs->data, dst_d,
                    rows, fwhts_per_tok, set_rows->nb[1], scale, set_rows->type, rp, stream);
        }
    }

    ggml_cuda_sparse_kv_sync_rows(ctx, set_rows, idxs);
}
