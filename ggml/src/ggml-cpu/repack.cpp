#define GGML_COMMON_IMPL_CPP
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "ggml-backend-impl.h"

#include "ggml-impl.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "simd-mappings.h"
#include "traits.h"

#include "arch-fallback.h"
#include "expert-cache.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cassert>
#include <cstdio>  // for GGML_ASSERT
#include <cstdlib>
#include <thread>
#include <type_traits>
#include <vector>

#include "repack.h"

#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Woverlength-strings"
#endif

#define UNUSED GGML_UNUSED

static inline int nearest_int(float fval) {
    assert(fabsf(fval) <= 4194303.f);
    float val = fval + 12582912.f;
    int i; memcpy(&i, &val, sizeof(int));
    return (i & 0x007fffff) - 0x00400000;
}

// Functions to create the interleaved data layout formats

// interleave 4 block_q4_0s in blocks of blck_size_interleave
// returns an interleaved block_q4_0x4
// in the interleaved block_q4_0x4, place deltas for 4 block_q4_0 blocks
// first, then interleave quants from 4 block_q4_0s in blocks of blck_size_interleave
//
// - in                  : an array of block_q4_0 pointers
// - blck_size_interleave : the block_q4_0 quants bytes are interleaved in blocks of
//                         blck_size_interleave bytes
// - xor_mask            : the mask to convert the nibbles in block_q4_0 quants bytes
//                         from bias offset form to pure sign form (this saves subtract
//                         operations durin unpacking)
//

extern "C" {

#if defined __riscv_zvfh
void ggml_quantize_mat_q8_0_4x1_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(QK8_0 == 32);
    assert(k % QK8_0 == 0);
    const int nb = k / QK8_0;

    block_q8_0x4 * GGML_RESTRICT y = (block_q8_0x4 *) vy;

    // scalar
    const int blck_size_interleave = 1;
    float srcv[4][QK8_0];
    float id[4];

    for (int i = 0; i < nb; i++) {
        for (int row_iter = 0; row_iter < 4; row_iter++) {
            float amax = 0.0f; // absolute max

            for (int j = 0; j < QK8_0; j++) {
                srcv[row_iter][j] = x[row_iter * k + i * QK8_0 + j];
                amax = MAX(amax, fabsf(srcv[row_iter][j]));
            }

            const float d = amax / ((1 << 7) - 1);
            id[row_iter] = d ? 1.0f / d : 0.0f;

            y[i].d[row_iter] = GGML_CPU_FP32_TO_FP16(d);
        }

        for (int j = 0; j < QK8_0 * 4; j++) {
            int src_offset = (j / (4 * blck_size_interleave)) * blck_size_interleave;
            int src_id = (j % (4 * blck_size_interleave)) / blck_size_interleave;
            src_offset += (j % blck_size_interleave);

            float x0 = srcv[src_id][src_offset] * id[src_id];
            y[i].qs[j] = roundf(x0);
        }
    }
}

void ggml_quantize_mat_q8_K_4x1_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(QK_K == 256);
    assert(k % QK_K == 0);
    const int nb = k / QK_K;

    block_q8_Kx4 * GGML_RESTRICT y = (block_q8_Kx4 *) vy;

    float srcv[4][QK_K];
    float iscale[4];

    for (int i = 0; i < nb; i++) {
        for (int row_iter = 0; row_iter < 4; row_iter++) {
            float amax = 0.0f; // absolute max
            float max = 0;

            for (int j = 0; j < QK_K; j++) {
                srcv[row_iter][j] = x[row_iter * k + i * QK_K + j];
                // Update the maximum value of the corresponding super block
                if(amax < fabsf(srcv[row_iter][j])) {
                    amax = fabsf(srcv[row_iter][j]);
                    max = srcv[row_iter][j];
                }
            }

            iscale[row_iter] = amax ? -127.f/max : 0;
            y[i].d[row_iter] = amax ? 1/iscale[row_iter] : 0;
        }

        for (int j = 0; j < QK_K / 4; j++) {
            y[i].bsums[j] = 0;
        }
        for (int j = 0; j < QK_K * 4; j++) {
            int src_id = j % 4;
            int src_offset = j / 4;
            int index = ((j >> 6) << 2) + (j & 3);

            float x0 = srcv[src_id][src_offset] * iscale[src_id];
            y[i].qs[j] = nearest_int(x0);
            y[i].bsums[index] += y[i].qs[j];
        }
    }
}
#endif

void ggml_quantize_mat_q8_0_4x4_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(QK8_0 == 32);
    assert(k % QK8_0 == 0);
    const int nb = k / QK8_0;

    block_q8_0x4 * GGML_RESTRICT y = (block_q8_0x4 *) vy;

    // scalar
    const int blck_size_interleave = 4;
    float srcv[4][QK8_0];
    float id[4];

    for (int i = 0; i < nb; i++) {
        for (int row_iter = 0; row_iter < 4; row_iter++) {
            float amax = 0.0f; // absolute max

            for (int j = 0; j < QK8_0; j++) {
                srcv[row_iter][j] = x[row_iter * k + i * QK8_0 + j];
                amax = MAX(amax, fabsf(srcv[row_iter][j]));
            }

            const float d = amax / ((1 << 7) - 1);
            id[row_iter] = d ? 1.0f / d : 0.0f;

            y[i].d[row_iter] = GGML_CPU_FP32_TO_FP16(d);
        }

        for (int j = 0; j < QK8_0 * 4; j++) {
            int src_offset = (j / (4 * blck_size_interleave)) * blck_size_interleave;
            int src_id = (j % (4 * blck_size_interleave)) / blck_size_interleave;
            src_offset += (j % blck_size_interleave);

            float x0 = srcv[src_id][src_offset] * id[src_id];
            y[i].qs[j] = roundf(x0);
        }
    }
}

void ggml_quantize_mat_q8_0_4x8_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(QK8_0 == 32);
    assert(k % QK8_0 == 0);
    const int nb = k / QK8_0;

    block_q8_0x4 * GGML_RESTRICT y = (block_q8_0x4 *) vy;

    // scalar
    const int blck_size_interleave = 8;
    float srcv[4][QK8_0];
    float id[4];

    for (int i = 0; i < nb; i++) {
        for (int row_iter = 0; row_iter < 4; row_iter++) {
            float amax = 0.0f; // absolute max

            for (int j = 0; j < QK8_0; j++) {
                srcv[row_iter][j] = x[row_iter * k + i * QK8_0 + j];
                amax = MAX(amax, fabsf(srcv[row_iter][j]));
            }

            const float d = amax / ((1 << 7) - 1);
            id[row_iter] = d ? 1.0f / d : 0.0f;

            y[i].d[row_iter] = GGML_CPU_FP32_TO_FP16(d);
        }

        for (int j = 0; j < QK8_0 * 4; j++) {
            int src_offset = (j / (4 * blck_size_interleave)) * blck_size_interleave;
            int src_id = (j % (4 * blck_size_interleave)) / blck_size_interleave;
            src_offset += (j % blck_size_interleave);

            float x0 = srcv[src_id][src_offset] * id[src_id];
            y[i].qs[j] = roundf(x0);
        }
    }
}

void ggml_quantize_mat_q8_K_4x4_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(QK_K == 256);
    assert(k % QK_K == 0);
    const int nb = k / QK_K;

    block_q8_Kx4 * GGML_RESTRICT y = (block_q8_Kx4 *) vy;

    // scalar
    const int blck_size_interleave = 4;
    float srcv[4][QK_K];
    float iscale[4];

    for (int i = 0; i < nb; i++) {
        for (int row_iter = 0; row_iter < 4; row_iter++) {
            float amax = 0.0f; // absolute max
            float max = 0;

            for (int j = 0; j < QK_K; j++) {
                srcv[row_iter][j] = x[row_iter * k + i * QK_K + j];
                // Update the maximum value of the corresponding super block
                if(amax < fabsf(srcv[row_iter][j])) {
                    amax = fabsf(srcv[row_iter][j]);
                    max = srcv[row_iter][j];
                }
            }

            iscale[row_iter] = amax ? -127.f/max : 0;

            y[i].d[row_iter] = amax ? 1/iscale[row_iter] : 0;
        }

        for (int j = 0; j < QK_K / 4; j++) {
            y[i].bsums[j] = 0;
        }

        // Quants values are interleaved in sequence of four bytes from corresponding super blocks
        // Bsums values are interleaved in sequence of four bsums from each super block taken for interleaving
        // i.e first four bsums from the first super block, followed by first four bsums from second super block and so on
        for (int j = 0; j < QK_K * 4; j++) {
            int src_offset = (j / (4 * blck_size_interleave)) * blck_size_interleave;
            int src_id     = (j % (4 * blck_size_interleave)) / blck_size_interleave;
            src_offset += (j % blck_size_interleave);
            int index = (((j & 15) >> 2) << 2) + ((j >> 8) << 4) + ((j >> 6) & 3);

            float x0 = srcv[src_id][src_offset] * iscale[src_id];
            y[i].qs[j] = nearest_int(x0);
            y[i].bsums[index] += y[i].qs[j];
        }
    }
}

void ggml_quantize_mat_q8_K_4x8_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(QK_K == 256);
    assert(k % QK_K == 0);
    const int nb = k / QK_K;

    block_q8_Kx4 * GGML_RESTRICT y = (block_q8_Kx4 *) vy;

    // scalar
    const int blck_size_interleave = 8;
    float srcv[4][QK_K];
    float iscale[4];

    for (int i = 0; i < nb; i++) {
        for (int row_iter = 0; row_iter < 4; row_iter++) {
            float amax = 0.0f; // absolute max
            float max = 0;

            for (int j = 0; j < QK_K; j++) {
                srcv[row_iter][j] = x[row_iter * k + i * QK_K + j];
                // Update the maximum value of the corresponding super block
                if(amax < fabsf(srcv[row_iter][j])) {
                    amax = fabsf(srcv[row_iter][j]);
                    max = srcv[row_iter][j];
                }
            }

            iscale[row_iter] = amax ? -127.f/max : 0;

            y[i].d[row_iter] = amax ? 1/iscale[row_iter] : 0;
        }

        for (int j = 0; j < QK_K / 4; j++) {
            y[i].bsums[j] = 0;
        }

        // Quants values are interleaved in sequence of eight bytes from corresponding super blocks
        // Bsums values are interleaved in sequence of four bsums from each super block taken for interleaving
        // i.e first four bsums from the first super block, followed by first four bsums from second super block and so on
        for (int j = 0; j < QK_K * 4; j++) {
            int src_offset = (j / (4 * blck_size_interleave)) * blck_size_interleave;
            int src_id     = (j % (4 * blck_size_interleave)) / blck_size_interleave;
            src_offset += (j % blck_size_interleave);
            int index = (((j & 31) >> 3) << 2) + ((j >> 8) << 4) + ((j >> 6) & 3);

            float x0 = srcv[src_id][src_offset] * iscale[src_id];
            y[i].qs[j] = nearest_int(x0);
            y[i].bsums[index] += y[i].qs[j];
        }
    }
}

} // extern "C"

template <int64_t INTER_SIZE, ggml_type PARAM_TYPE>
void ggml_quantize_mat_t(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t nrow, int64_t n_per_row);

template <> void ggml_quantize_mat_t<4, GGML_TYPE_Q8_0>(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t nrow, int64_t n_per_row) {
    assert(nrow == 4);
    UNUSED(nrow);
    ggml_quantize_mat_q8_0_4x4(x, vy, n_per_row);
}

template <> void ggml_quantize_mat_t<8, GGML_TYPE_Q8_0>(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t nrow, int64_t n_per_row) {
    assert(nrow == 4);
    UNUSED(nrow);
    ggml_quantize_mat_q8_0_4x8(x, vy, n_per_row);
}

template <> void ggml_quantize_mat_t<4, GGML_TYPE_Q8_K>(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t nrow, int64_t n_per_row) {
    assert(nrow == 4);
    UNUSED(nrow);
    ggml_quantize_mat_q8_K_4x4(x, vy, n_per_row);
}

template <> void ggml_quantize_mat_t<8, GGML_TYPE_Q8_K>(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t nrow, int64_t n_per_row) {
    assert(nrow == 4);
    UNUSED(nrow);
    ggml_quantize_mat_q8_K_4x8(x, vy, n_per_row);
}

#if defined __riscv_zvfh
template <> void ggml_quantize_mat_t<1, GGML_TYPE_Q8_0>(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t nrow, int64_t n_per_row) {
    assert(nrow == 4);
    UNUSED(nrow);
    ggml_quantize_mat_q8_0_4x1(x, vy, n_per_row);
}

template <> void ggml_quantize_mat_t<1, GGML_TYPE_Q8_K>(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t nrow, int64_t n_per_row) {
    assert(nrow == 4);
    UNUSED(nrow);
    ggml_quantize_mat_q8_K_4x1(x, vy, n_per_row);
}
#endif

template <int M, int N>
static void ggml_gemv_q6_K_NxM_q8_K_generic_impl(int                        n,
                                                 float * GGML_RESTRICT      s,
                                                 size_t                     bs,
                                                 const void * GGML_RESTRICT vx,
                                                 const void * GGML_RESTRICT vy,
                                                 int                        nr,
                                                 int                        nc) {
    constexpr int blocklen          = M;
    constexpr int ncols_interleaved = N;
    const int     qk                = QK_K;
    const int     nb                = n / qk;
    const int     blocks_per_half   = 64 / blocklen;

    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[8];

    const block_q8_K * a_ptr = (const block_q8_K *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q6_Kx8 * b_ptr = (const block_q6_Kx8 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) {
            sumf[j] = 0.0f;
        }

        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                const int base_l = (k / blocks_per_half) * 128 + (k % blocks_per_half) * blocklen;
                const int base_h = base_l + 64;

                const int scale_idx_l = base_l / 16;
                const int scale_idx_h = base_h / 16;

                const int qh_shift_l = ((base_l % 128) / 32) * 2;
                const int qh_shift_h = ((base_h % 128) / 32) * 2;

                const int qh_half_l = (base_l / 128) * 32;
                const int qh_half_h = (base_h / 128) * 32;

                for (int j = 0; j < ncols_interleaved; j++) {
                    const int8_t scale_l = b_ptr[l].scales[scale_idx_l * ncols_interleaved + j];
                    const int8_t scale_h = b_ptr[l].scales[scale_idx_h * ncols_interleaved + j];

                    int sumi_l = 0;
                    int sumi_h = 0;

                    for (int i = 0; i < blocklen; i++) {
                        const int ql_pos = k * ncols_interleaved * blocklen + j * blocklen + i;
                        const int l_4    = b_ptr[l].ql[ql_pos] & 0xF;
                        const int hi_4   = (b_ptr[l].ql[ql_pos] >> 4) & 0xF;

                        const int qh_idx_l    = qh_half_l + ((base_l + i) % 32);
                        const int qh_chunk_l  = qh_idx_l / blocklen;
                        const int qh_pos_l    = qh_idx_l % blocklen;
                        const int qh_offset_l = qh_chunk_l * (blocklen * ncols_interleaved) + j * blocklen + qh_pos_l;
                        const int hi_2_l      = (b_ptr[l].qh[qh_offset_l] >> qh_shift_l) & 0x3;

                        const int qh_idx_h    = qh_half_h + ((base_h + i) % 32);
                        const int qh_chunk_h  = qh_idx_h / blocklen;
                        const int qh_pos_h    = qh_idx_h % blocklen;
                        const int qh_offset_h = qh_chunk_h * (blocklen * ncols_interleaved) + j * blocklen + qh_pos_h;
                        const int hi_2_h      = (b_ptr[l].qh[qh_offset_h] >> qh_shift_h) & 0x3;

                        const int q_l = ((hi_2_l << 4) | l_4) - 32;
                        const int q_h = ((hi_2_h << 4) | hi_4) - 32;

                        const int8_t a_l = a_ptr[l].qs[base_l + i];
                        const int8_t a_h = a_ptr[l].qs[base_h + i];

                        sumi_l += q_l * a_l;
                        sumi_h += q_h * a_h;
                    }

                    sumf[j] +=
                        (sumi_l * scale_l + sumi_h * scale_h) * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d;
                }
            }
        }

        for (int j = 0; j < ncols_interleaved; j++) {
            s[x * ncols_interleaved + j] = sumf[j];
        }
    }
}

template <int M, int N>
static void ggml_gemm_q6_K_NxM_q8_K_generic_impl(int                        n,
                                                 float * GGML_RESTRICT      s,
                                                 size_t                     bs,
                                                 const void * GGML_RESTRICT vx,
                                                 const void * GGML_RESTRICT vy,
                                                 int                        nr,
                                                 int                        nc) {
    constexpr int blocklen          = M;
    constexpr int ncols_interleaved = N;
    const int     qk                = QK_K;
    const int     nb                = n / qk;
    const int     blocks_per_half   = 64 / blocklen;
    const int     q8_half_stride    = 512;
    const int     q8_low_high_step  = 256;

    assert(n % qk == 0);
    assert(nr % 4 == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);

    float sumf[4][8];

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_Kx4 * a_ptr = (const block_q8_Kx4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q6_Kx8 * b_ptr = (const block_q6_Kx8 *) vx + (x * nb);

            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumf[m][j] = 0.0f;
                }
            }

            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                    const int base_l = (k / blocks_per_half) * 128 + (k % blocks_per_half) * blocklen;
                    const int base_h = base_l + 64;

                    const int scale_idx_l = base_l / 16;
                    const int scale_idx_h = base_h / 16;

                    const int qh_shift_l = ((base_l % 128) / 32) * 2;
                    const int qh_shift_h = ((base_h % 128) / 32) * 2;

                    const int qh_half_l = (base_l / 128) * 32;
                    const int qh_half_h = (base_h / 128) * 32;

                    const int q8_base = (k / blocks_per_half) * q8_half_stride + (k % blocks_per_half) * (blocklen * 4);

                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            const int8_t scale_l = b_ptr[l].scales[scale_idx_l * ncols_interleaved + j];
                            const int8_t scale_h = b_ptr[l].scales[scale_idx_h * ncols_interleaved + j];

                            int sumi_l = 0;
                            int sumi_h = 0;

                            for (int i = 0; i < blocklen; i++) {
                                const int ql_pos = k * ncols_interleaved * blocklen + j * blocklen + i;
                                const int l_4    = b_ptr[l].ql[ql_pos] & 0xF;
                                const int hi_4   = (b_ptr[l].ql[ql_pos] >> 4) & 0xF;

                                const int qh_idx_l   = qh_half_l + ((base_l + i) % 32);
                                const int qh_chunk_l = qh_idx_l / blocklen;
                                const int qh_pos_l   = qh_idx_l % blocklen;
                                const int qh_offset_l =
                                    qh_chunk_l * (blocklen * ncols_interleaved) + j * blocklen + qh_pos_l;
                                const int hi_2_l = (b_ptr[l].qh[qh_offset_l] >> qh_shift_l) & 0x3;

                                const int qh_idx_h   = qh_half_h + ((base_h + i) % 32);
                                const int qh_chunk_h = qh_idx_h / blocklen;
                                const int qh_pos_h   = qh_idx_h % blocklen;
                                const int qh_offset_h =
                                    qh_chunk_h * (blocklen * ncols_interleaved) + j * blocklen + qh_pos_h;
                                const int hi_2_h = (b_ptr[l].qh[qh_offset_h] >> qh_shift_h) & 0x3;

                                const int q_l = ((hi_2_l << 4) | l_4) - 32;
                                const int q_h = ((hi_2_h << 4) | hi_4) - 32;

                                const int8_t q8_l = a_ptr[l].qs[q8_base + m * blocklen + i];
                                const int8_t q8_h = a_ptr[l].qs[q8_base + m * blocklen + i + q8_low_high_step];

                                sumi_l += q_l * q8_l;
                                sumi_h += q_h * q8_h;
                            }

                            sumf[m][j] += (sumi_l * scale_l + sumi_h * scale_h) * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) *
                                          a_ptr[l].d[m];
                        }
                    }
                }
            }

            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
                }
            }
        }
    }
}

template <int M, int N>
static void ggml_gemv_q5_K_NxM_q8_K_generic_impl(int                        n,
                                                 float * GGML_RESTRICT      s,
                                                 size_t                     bs,
                                                 const void * GGML_RESTRICT vx,
                                                 const void * GGML_RESTRICT vy,
                                                 int                        nr,
                                                 int                        nc) {
    constexpr int         blocklen          = M;
    constexpr int         ncols_interleaved = N;
    const int             qk                = QK_K;
    const int             nb                = n / qk;
    static const uint32_t kmask1            = 0x3f3f3f3f;
    static const uint32_t kmask2            = 0x0f0f0f0f;
    static const uint32_t kmask3            = 0x03030303;

    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float    sumf[ncols_interleaved];
    float    sum_minf[ncols_interleaved];
    uint32_t utmp[32];
    int      sumi1;
    int      sumi2;
    int      sumi;

    const block_q8_K * a_ptr = (const block_q8_K *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q5_Kx8 * b_ptr = (const block_q5_Kx8 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) {
            sumf[j]     = 0.0;
            sum_minf[j] = 0.0;
        }
        for (int l = 0; l < nb; l++) {
            for (int sb = 0; sb < 8; sb++) {
                memcpy(utmp + sb * 4, b_ptr[l].scales + sb * K_SCALE_SIZE, K_SCALE_SIZE);
                utmp[sb * 4 + 3]      = ((utmp[sb * 4 + 2] >> 4) & kmask2) | (((utmp[sb * 4 + 1] >> 6) & kmask3) << 4);
                const uint32_t uaux_0 = utmp[sb * 4 + 1] & kmask1;
                utmp[sb * 4 + 1]      = (utmp[sb * 4 + 2] & kmask2) | (((utmp[sb * 4 + 0] >> 6) & kmask3) << 4);
                utmp[sb * 4 + 2]      = uaux_0;
                utmp[sb * 4 + 0] &= kmask1;
            }
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                constexpr int scale_stride = 32;
                uint8_t *     scales_0     = (uint8_t *) utmp + (k / (32 / blocklen)) * scale_stride;
                uint8_t *     scales_1     = (uint8_t *) utmp + (k / (32 / blocklen)) * scale_stride + 16;

                const int qh_shift = (k / (32 / blocklen)) * 2;
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi1 = 0;
                    sumi2 = 0;
                    sumi  = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int b_qs_offset = k * ncols_interleaved * blocklen + j * blocklen + i;

                        const int qh_idx      = (k * blocklen + i) % 32;
                        const int qh_chunk    = qh_idx / blocklen;
                        const int qh_pos      = qh_idx % blocklen;
                        const int b_qh_offset = qh_chunk * (blocklen * ncols_interleaved) + j * blocklen + qh_pos;

                        const uint8_t qh_val = b_ptr[l].qh[b_qh_offset];
                        const uint8_t h0     = (qh_val >> qh_shift) & 1;
                        const uint8_t h1     = (qh_val >> (qh_shift + 1)) & 1;

                        const int v0 = (int8_t) ((b_ptr[l].qs[b_qs_offset] & 0xF) | (h0 << 4));
                        const int v1 = (int8_t) ((b_ptr[l].qs[b_qs_offset] >> 4) | (h1 << 4));

                        const int q8_offset = (k / (32 / blocklen)) * 64 + (k % (32 / blocklen)) * blocklen + i;

                        sumi1 = (v0 * a_ptr[l].qs[q8_offset]);
                        sumi2 = (v1 * a_ptr[l].qs[q8_offset + 32]);
                        sumi1 = sumi1 * scales_0[j];
                        sumi2 = sumi2 * scales_1[j];
                        sumi += sumi1 + sumi2;
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d;
                }
            }
            for (int sb = 0; sb < 8; sb++) {
                uint8_t * mins = (uint8_t *) utmp + 8 + sb * 16;
                for (int j = 0; j < ncols_interleaved; j++) {
                    sum_minf[j] += mins[j] * (a_ptr[l].bsums[sb * 2] + a_ptr[l].bsums[sb * 2 + 1]) *
                                   GGML_CPU_FP16_TO_FP32(b_ptr[l].dmin[j]) * a_ptr[l].d;
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) {
            s[x * ncols_interleaved + j] = sumf[j] - sum_minf[j];
        }
    }
}

template <int M, int N>
static void ggml_gemm_q5_K_NxM_q8_K_generic_impl(int                        n,
                                                 float * GGML_RESTRICT      s,
                                                 size_t                     bs,
                                                 const void * GGML_RESTRICT vx,
                                                 const void * GGML_RESTRICT vy,
                                                 int                        nr,
                                                 int                        nc) {
    constexpr int         blocklen          = M;
    constexpr int         ncols_interleaved = N;
    const int             qk                = QK_K;
    const int             nb                = n / qk;
    static const uint32_t kmask1            = 0x3f3f3f3f;
    static const uint32_t kmask2            = 0x0f0f0f0f;
    static const uint32_t kmask3            = 0x03030303;

    assert(n % qk == 0);
    assert(nr % 4 == 0);
    assert(nc % ncols_interleaved == 0);

    float    sumf[4][ncols_interleaved];
    float    sum_minf[4][ncols_interleaved];
    uint32_t utmp[32];
    int      sumi1;
    int      sumi2;
    int      sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_Kx4 * a_ptr = (const block_q8_Kx4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q5_Kx8 * b_ptr = (const block_q5_Kx8 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumf[m][j]     = 0.0;
                    sum_minf[m][j] = 0.0;
                }
            }
            for (int l = 0; l < nb; l++) {
                for (int sb = 0; sb < 8; sb++) {
                    memcpy(utmp + sb * 4, b_ptr[l].scales + sb * K_SCALE_SIZE, K_SCALE_SIZE);
                    utmp[sb * 4 + 3] = ((utmp[sb * 4 + 2] >> 4) & kmask2) | (((utmp[sb * 4 + 1] >> 6) & kmask3) << 4);
                    const uint32_t uaux_0 = utmp[sb * 4 + 1] & kmask1;
                    utmp[sb * 4 + 1]      = (utmp[sb * 4 + 2] & kmask2) | (((utmp[sb * 4 + 0] >> 6) & kmask3) << 4);
                    utmp[sb * 4 + 2]      = uaux_0;
                    utmp[sb * 4 + 0] &= kmask1;
                }
                for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                    constexpr int scale_stride = 32;
                    uint8_t *     scales_0     = (uint8_t *) utmp + (k / (32 / blocklen)) * scale_stride;
                    uint8_t *     scales_1     = (uint8_t *) utmp + (k / (32 / blocklen)) * scale_stride + 16;

                    const int qh_shift = (k / (32 / blocklen)) * 2;
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi1 = 0;
                            sumi2 = 0;
                            sumi  = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int b_qs_offset = k * ncols_interleaved * blocklen + j * blocklen + i;

                                const int qh_idx   = (k * blocklen + i) % 32;
                                const int qh_chunk = qh_idx / blocklen;
                                const int qh_pos   = qh_idx % blocklen;
                                const int b_qh_offset =
                                    qh_chunk * (blocklen * ncols_interleaved) + j * blocklen + qh_pos;

                                const uint8_t qh_val = b_ptr[l].qh[b_qh_offset];
                                const uint8_t h0     = (qh_val >> qh_shift) & 1;
                                const uint8_t h1     = (qh_val >> (qh_shift + 1)) & 1;

                                const int v0 = (int8_t) ((b_ptr[l].qs[b_qs_offset] & 0xF) | (h0 << 4));
                                const int v1 = (int8_t) ((b_ptr[l].qs[b_qs_offset] >> 4) | (h1 << 4));

                                const int q8_offset = (k / (32 / blocklen)) * 256 +
                                                      (k % (32 / blocklen)) * 4 * blocklen + m * blocklen + i;

                                sumi1 = (v0 * a_ptr[l].qs[q8_offset]);
                                sumi2 = (v1 * a_ptr[l].qs[q8_offset + 128]);
                                sumi1 = sumi1 * scales_0[j];
                                sumi2 = sumi2 * scales_1[j];
                                sumi += sumi1 + sumi2;
                            }
                            sumf[m][j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d[m];
                        }
                    }
                }
                for (int sb = 0; sb < 8; sb++) {
                    uint8_t * mins = (uint8_t *) utmp + 8 + sb * 16;
                    for (int m = 0; m < 4; m++) {
                        const int16_t * bsums = a_ptr[l].bsums + (sb * 8) + (m * 4) - ((sb % 2) * 6);
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sum_minf[m][j] += mins[j] * (bsums[0] + bsums[1]) *
                                              GGML_CPU_FP16_TO_FP32(b_ptr[l].dmin[j]) * a_ptr[l].d[m];
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j] - sum_minf[m][j];
                }
            }
        }
    }
}

extern "C" {

void ggml_gemv_q4_0_4x4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen = 4;

    assert(nr == 1);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    float sumf[4];
    int sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q4_0x4 * b_ptr = (const block_q4_0x4 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) sumf[j] = 0.0;
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] << 4);
                        const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF0);
                        sumi += ((v0 * a_ptr[l].qs[k * blocklen + i]) + (v1 * a_ptr[l].qs[k * blocklen + i + qk / 2])) >> 4;
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) s[x * ncols_interleaved + j] = sumf[j];
    }
}

void ggml_gemv_q4_0_4x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen = 8;

    assert (n % qk == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    float sumf[4];
    int sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q4_0x4 * b_ptr = (const block_q4_0x4 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) sumf[j] = 0.0;
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] << 4);
                        const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF0);
                        sumi += ((v0 * a_ptr[l].qs[k * blocklen + i]) + (v1 * a_ptr[l].qs[k * blocklen + i + qk / 2])) >> 4;
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) s[x * ncols_interleaved + j] = sumf[j];
    }
}

void ggml_gemv_q4_0_8x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 8;

    assert (n % qk == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    float sumf[8];
    int sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q4_0x8 * b_ptr = (const block_q4_0x8 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) sumf[j] = 0.0;
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] << 4);
                        const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF0);
                        sumi += ((v0 * a_ptr[l].qs[k * blocklen + i]) + (v1 * a_ptr[l].qs[k * blocklen + i + qk / 2])) >> 4;
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) s[x * ncols_interleaved + j] = sumf[j];
    }
}

void ggml_gemv_q4_K_8x4_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK_K;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 4;
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    assert (n % qk == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[8];
    float sum_minf[8];
    uint32_t utmp[32];
    int sumi1;
    int sumi2;
    int sumi;

    const block_q8_K * a_ptr = (const block_q8_K *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q4_Kx8 * b_ptr = (const block_q4_Kx8 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) {
            sumf[j] = 0.0;
            sum_minf[j] = 0.0;
        }
        for (int l = 0; l < nb; l++) {
            for (int sb = 0; sb < 8; sb++) {
                memcpy(utmp + sb * 4, b_ptr[l].scales + sb * 12, 12);
                utmp[sb * 4 + 3] = ((utmp[sb * 4 + 2] >> 4) & kmask2) | (((utmp[sb * 4 + 1] >> 6) & kmask3) << 4);
                const uint32_t uaux_0 = utmp[sb * 4 + 1] & kmask1;
                utmp[sb * 4 + 1] = (utmp[sb * 4 + 2] & kmask2) | (((utmp[sb * 4 + 0] >> 6) & kmask3) << 4);
                utmp[sb * 4 + 2] = uaux_0;
                utmp[sb * 4 + 0] &= kmask1;
            }
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                uint8_t * scales_0 = (uint8_t *) utmp + (k / 8) * 32;
                uint8_t * scales_1 = (uint8_t *) utmp + (k / 8) * 32 + 16;
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi1 = 0;
                    sumi2 = 0;
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF);
                        const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4);
                        sumi1 = (v0 * a_ptr[l].qs[(k / 8) * 64 + (k % 8) * blocklen + i]);
                        sumi2 = (v1 * a_ptr[l].qs[(k / 8) * 64 + (k % 8) * blocklen + i + 32]);
                        sumi1 = sumi1 * scales_0[j];
                        sumi2 = sumi2 * scales_1[j];
                        sumi += sumi1 + sumi2;
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d;
                }
            }
            for (int sb = 0; sb < 8; sb++) {
                uint8_t * mins = (uint8_t *) utmp + 8 + sb * 16;
                for (int j = 0; j < ncols_interleaved; j++) {
                    sum_minf[j] += mins[j] * (a_ptr[l].bsums[sb * 2] + a_ptr[l].bsums[sb * 2 + 1]) * GGML_CPU_FP16_TO_FP32(b_ptr[l].dmin[j]) * a_ptr[l].d;
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) {
            s[x * ncols_interleaved + j] = sumf[j] - sum_minf[j];
        }
    }
}

void ggml_gemv_q4_K_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK_K;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 8;
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    assert (n % qk == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[8];
    float sum_minf[8];
    uint32_t utmp[32];
    int sumi1;
    int sumi2;
    int sumi;

    const block_q8_K * a_ptr = (const block_q8_K *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q4_Kx8 * b_ptr = (const block_q4_Kx8 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) {
            sumf[j] = 0.0;
            sum_minf[j] = 0.0;
        }
        for (int l = 0; l < nb; l++) {
            for (int sb = 0; sb < 8; sb++) {
                memcpy(utmp + sb * 4, b_ptr[l].scales + sb * 12, 12);
                utmp[sb * 4 + 3] = ((utmp[sb * 4 + 2] >> 4) & kmask2) | (((utmp[sb * 4 + 1] >> 6) & kmask3) << 4);
                const uint32_t uaux_0 = utmp[sb * 4 + 1] & kmask1;
                utmp[sb * 4 + 1] = (utmp[sb * 4 + 2] & kmask2) | (((utmp[sb * 4 + 0] >> 6) & kmask3) << 4);
                utmp[sb * 4 + 2] = uaux_0;
                utmp[sb * 4 + 0] &= kmask1;
            }
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                uint8_t *scales_0 = (uint8_t*) utmp + (k / 4) * 32;
                uint8_t *scales_1 = (uint8_t*) utmp + (k / 4) * 32 + 16;
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi1 = 0;
                    sumi2 = 0;
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF);
                        const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4);
                        sumi1 = (v0 * a_ptr[l].qs[(k >> 2) * 64 + (k % 4) * blocklen + i]);
                        sumi2 = (v1 * a_ptr[l].qs[(k >> 2) * 64 + (k % 4) * blocklen + i + 32]);
                        sumi1 = sumi1 * scales_0[j];
                        sumi2 = sumi2 * scales_1[j];
                        sumi += sumi1 + sumi2;
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d;
                }
            }
            for (int sb = 0; sb < 8; sb++) {
                uint8_t *mins = (uint8_t*) utmp + 8 + sb * 16;
                for (int j = 0; j < ncols_interleaved; j++) {
                    sum_minf[j] += mins[j] * (a_ptr[l].bsums[sb * 2] + a_ptr[l].bsums[sb * 2 + 1]) * GGML_CPU_FP16_TO_FP32(b_ptr[l].dmin[j]) * a_ptr[l].d;
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) {
            s[x * ncols_interleaved + j] = sumf[j] - sum_minf[j];
        }
    }
}

void ggml_gemv_q2_K_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK_K;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 8;

    assert (n % qk == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    float sumf[8];
    float sum_minf[8];
    int sumi1,sumi2,sumi3,sumi4;
    int sumi;

    const block_q8_K * a_ptr = (const block_q8_K *)vy;
    for(int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q2_Kx8 * b_ptr = (const block_q2_Kx8 *) vx + (x * nb);
        for (int j = 0; j < ncols_interleaved; j++) {
            sumf[j] = 0.0;
            sum_minf[j] = 0.0;
        }
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / (4 * blocklen)); k++) {
                const uint8_t *scales_0 = b_ptr[l].scales + (k / 4) * 64 ;
                const uint8_t *scales_1 = b_ptr[l].scales + (k / 4) * 64 + 16;
                const uint8_t *scales_2 = b_ptr[l].scales + (k / 4) * 64 + 32;
                const uint8_t *scales_3 = b_ptr[l].scales + (k / 4) * 64 + 48;
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi1 = 0;
                    sumi2 = 0;
                    sumi3 = 0;
                    sumi4 = 0;
                    sumi = 0;
                    int offset = ((k / 2) % 2) + j * 2;
                    for (int i = 0; i < blocklen; ++i){
                        const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 3);
                        const int v1 = (int8_t) ((b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 2 ) & 3);
                        const int v2 = (int8_t) ((b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4 ) & 3);
                        const int v3 = (int8_t) ((b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 6 ) & 3);
                        sumi1 = (v0 * a_ptr[l].qs[(k >> 2) * 128 + (k % 4) * blocklen + i]);
                        sumi2 = (v1 * a_ptr[l].qs[(k >> 2) * 128 + (k % 4) * blocklen + i + 32]);
                        sumi3 = (v2 * a_ptr[l].qs[(k >> 2) * 128 + (k % 4) * blocklen + i + 64]);
                        sumi4 = (v3 * a_ptr[l].qs[(k >> 2) * 128 + (k % 4) * blocklen + i + 96]);

                        sumi1 = sumi1 * (scales_0[offset] & 0xF);
                        sumi2 = sumi2 * (scales_1[offset] & 0xF);
                        sumi3 = sumi3 * (scales_2[offset] & 0xF);
                        sumi4 = sumi4 * (scales_3[offset] & 0xF);
                        sumi += sumi1 + sumi2 + sumi3 + sumi4;
                    }
                    sumf[j] += sumi * GGML_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d;
                }
            }
            for(int sb = 0; sb < 8; sb++) {
                const uint8_t *mins = b_ptr[l].scales + sb * 16;
                for(int j = 0; j < ncols_interleaved; j++){
                    sum_minf[j] += ((mins[j * 2] >> 4) * a_ptr[l].bsums[sb * 2] + (mins[(j * 2)+ 1] >> 4) * a_ptr[l].bsums[sb * 2 + 1]) * GGML_FP16_TO_FP32(b_ptr[l].dmin[j]) * a_ptr[l].d;
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) {
            s[x * ncols_interleaved + j] = sumf[j] - sum_minf[j];
        }
    }
}

void ggml_gemv_q5_K_8x4_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    ggml_gemv_q5_K_NxM_q8_K_generic_impl<4, 8>(n, s, bs, vx, vy, nr, nc);
}

void ggml_gemv_q5_K_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    ggml_gemv_q5_K_NxM_q8_K_generic_impl<8, 8>(n, s, bs, vx, vy, nr, nc);
}


void ggml_gemv_q6_K_8x4_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    ggml_gemv_q6_K_NxM_q8_K_generic_impl<4, 8>(n, s, bs, vx, vy, nr, nc);
}

void ggml_gemv_q6_K_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    ggml_gemv_q6_K_NxM_q8_K_generic_impl<8, 8>(n, s, bs, vx, vy, nr, nc);
}

void ggml_gemv_iq4_nl_4x4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen = 4;

    assert(nr == 1);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[4];
    int sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_iq4_nlx4 * b_ptr = (const block_iq4_nlx4 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) sumf[j] = 0.0;
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0x0F];
                        const int v1 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4];
                        sumi += ((v0 * a_ptr[l].qs[k * blocklen + i]) + (v1 * a_ptr[l].qs[k * blocklen + i + qk / 2]));
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) s[x * ncols_interleaved + j] = sumf[j];
    }
}

void ggml_gemv_iq4_nl_8x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 8;

    assert(nr == 1);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[8];
    int sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_iq4_nlx8 * b_ptr = (const block_iq4_nlx8 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) sumf[j] = 0.0;
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0x0F];
                        const int v1 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4];
                        sumi += ((v0 * a_ptr[l].qs[k * blocklen + i]) + (v1 * a_ptr[l].qs[k * blocklen + i + qk / 2]));
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) s[x * ncols_interleaved + j] = sumf[j];
    }
}

void ggml_gemv_mxfp4_4x4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen = 4;

    assert(nr == 1);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[4];
    int sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_mxfp4x4 * b_ptr = (const block_mxfp4x4 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) sumf[j] = 0.0;
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = kvalues_mxfp4[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0x0F];
                        const int v1 = kvalues_mxfp4[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4];
                        sumi += ((v0 * a_ptr[l].qs[k * blocklen + i]) + (v1 * a_ptr[l].qs[k * blocklen + i + qk / 2]));
                    }
                    sumf[j] += sumi * GGML_CPU_E8M0_TO_FP32_HALF(b_ptr[l].e[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) s[x * ncols_interleaved + j] = sumf[j];
    }
}

void ggml_gemv_mxfp4_8x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 8;

    assert(nr == 1);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[8];
    int sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_mxfp4x8 * b_ptr = (const block_mxfp4x8 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) sumf[j] = 0.0;
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = kvalues_mxfp4[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0x0F];
                        const int v1 = kvalues_mxfp4[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4];
                        sumi += ((v0 * a_ptr[l].qs[k * blocklen + i]) + (v1 * a_ptr[l].qs[k * blocklen + i + qk / 2]));
                    }
                    sumf[j] += sumi * GGML_CPU_E8M0_TO_FP32_HALF(b_ptr[l].e[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) s[x * ncols_interleaved + j] = sumf[j];
    }
}

void ggml_gemv_q8_0_4x4_q8_0_generic(int                        n,
                                     float * GGML_RESTRICT      s,
                                     size_t                     bs,
                                     const void * GGML_RESTRICT vx,
                                     const void * GGML_RESTRICT vy,
                                     int                        nr,
                                     int                        nc) {
    const int qk                = QK8_0;
    const int nb                = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen          = 4;

    assert(nr == 1);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[4];
    int   sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q8_0x4 * b_ptr = (const block_q8_0x4 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) {
            sumf[j] = 0.0;
        }
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / blocklen); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i];
                        sumi += v0 * a_ptr[l].qs[k * blocklen + i];
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) {
            s[x * ncols_interleaved + j] = sumf[j];
        }
    }
}

void ggml_gemv_q8_0_4x8_q8_0_generic(int                        n,
                                     float * GGML_RESTRICT      s,
                                     size_t                     bs,
                                     const void * GGML_RESTRICT vx,
                                     const void * GGML_RESTRICT vy,
                                     int                        nr,
                                     int                        nc) {
    const int qk                = QK8_0;
    const int nb                = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen          = 8;

    assert(nr == 1);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[4];
    int   sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q8_0x4 * b_ptr = (const block_q8_0x4 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) {
            sumf[j] = 0.0;
        }
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / blocklen); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i];
                        sumi += v0 * a_ptr[l].qs[k * blocklen + i];
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) {
            s[x * ncols_interleaved + j] = sumf[j];
        }
    }
}

void ggml_gemv_q1_0_4x4_q8_0_generic(int                        n,
                                     float * GGML_RESTRICT      s,
                                     size_t                     bs,
                                     const void * GGML_RESTRICT vx,
                                     const void * GGML_RESTRICT vy,
                                     int                        nr,
                                     int                        nc) {
    const int qk                = QK1_0;
    const int nb                = n / qk;
    const int ncols_interleaved = 4;

    assert(nr == 1);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[4];

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q1_0x4 * b_ptr = (const block_q1_0x4 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) {
            sumf[j] = 0.0;
        }

        for (int l = 0; l < nb; l++) {
            const float d0[4] = {
                GGML_CPU_FP16_TO_FP32(b_ptr[l].d[0]),
                GGML_CPU_FP16_TO_FP32(b_ptr[l].d[1]),
                GGML_CPU_FP16_TO_FP32(b_ptr[l].d[2]),
                GGML_CPU_FP16_TO_FP32(b_ptr[l].d[3]),
            };

            for (int k = 0; k < QK1_0 / QK8_0; ++k) {
                const block_q8_0 * GGML_RESTRICT a_blk = a_ptr + l * (QK1_0 / QK8_0) + k;
                const float d1 = GGML_CPU_FP16_TO_FP32(a_blk->d);
                const float scale[4] = { d0[0] * d1, d0[1] * d1, d0[2] * d1, d0[3] * d1 };

                for (int tile = 0; tile < QK8_0 / 4; ++tile) {
                    const uint8_t bits_lo = b_ptr[l].qs[k * 16 + 2 * tile + 0];
                    const uint8_t bits_hi = b_ptr[l].qs[k * 16 + 2 * tile + 1];

                    for (int p = 0; p < 4; ++p) {
                        const float q = (float) a_blk->qs[tile * 4 + p];

                        sumf[0] += ((bits_lo & (1u << p))       ? scale[0] : -scale[0]) * q;
                        sumf[1] += ((bits_lo & (1u << (4 + p))) ? scale[1] : -scale[1]) * q;
                        sumf[2] += ((bits_hi & (1u << p))       ? scale[2] : -scale[2]) * q;
                        sumf[3] += ((bits_hi & (1u << (4 + p))) ? scale[3] : -scale[3]) * q;
                    }
                }
            }
        }

        for (int j = 0; j < ncols_interleaved; j++) {
            s[x * ncols_interleaved + j] = sumf[j];
        }
    }
}

void ggml_gemv_q1_0_4x8_q8_0_generic(int                        n,
                                     float * GGML_RESTRICT      s,
                                     size_t                     bs,
                                     const void * GGML_RESTRICT vx,
                                     const void * GGML_RESTRICT vy,
                                     int                        nr,
                                     int                        nc) {
    const int qk                = QK1_0;
    const int nb                = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen          = 8;

    assert(nr == 1);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[4];

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q1_0x4 * b_ptr = (const block_q1_0x4 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) {
            sumf[j] = 0.0f;
        }

        for (int l = 0; l < nb; l++) {
            const float d0[4] = {
                GGML_CPU_FP16_TO_FP32(b_ptr[l].d[0]),
                GGML_CPU_FP16_TO_FP32(b_ptr[l].d[1]),
                GGML_CPU_FP16_TO_FP32(b_ptr[l].d[2]),
                GGML_CPU_FP16_TO_FP32(b_ptr[l].d[3]),
            };

            for (int k = 0; k < qk / blocklen; ++k) {
                const block_q8_0 * GGML_RESTRICT a_blk = a_ptr + l * (qk / QK8_0) + k / (QK8_0 / blocklen);
                const float d1 = GGML_CPU_FP16_TO_FP32(a_blk->d);
                const float scale[4] = { d0[0] * d1, d0[1] * d1, d0[2] * d1, d0[3] * d1 };
                const uint8_t bits0 = b_ptr[l].qs[k * ncols_interleaved + 0];
                const uint8_t bits1 = b_ptr[l].qs[k * ncols_interleaved + 1];
                const uint8_t bits2 = b_ptr[l].qs[k * ncols_interleaved + 2];
                const uint8_t bits3 = b_ptr[l].qs[k * ncols_interleaved + 3];
                const int q_offset = (k % (QK8_0 / blocklen)) * blocklen;

                for (int p = 0; p < blocklen; ++p) {
                    const float q = (float) a_blk->qs[q_offset + p];

                    sumf[0] += ((bits0 & (1u << p)) ? scale[0] : -scale[0]) * q;
                    sumf[1] += ((bits1 & (1u << p)) ? scale[1] : -scale[1]) * q;
                    sumf[2] += ((bits2 & (1u << p)) ? scale[2] : -scale[2]) * q;
                    sumf[3] += ((bits3 & (1u << p)) ? scale[3] : -scale[3]) * q;
                }
            }
        }

        for (int j = 0; j < ncols_interleaved; j++) {
            s[x * ncols_interleaved + j] = sumf[j];
        }
    }
}

// Only enable these for RISC-V.
#if defined __riscv_zvfh
void ggml_gemv_q4_0_16x1_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 16;
    const int blocklen = 1;

    assert (n % qk == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    float sumf[16];
    int sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q4_0x16 * b_ptr = (const block_q4_0x16 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) sumf[j] = 0.0;
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] << 4);
                        const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF0);
                        sumi += ((v0 * a_ptr[l].qs[k * blocklen + i]) + (v1 * a_ptr[l].qs[k * blocklen + i + qk / 2])) >> 4;
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) s[x * ncols_interleaved + j] = sumf[j];
    }
}

void ggml_gemv_q4_K_16x1_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK_K;
    const int nb = n / qk;
    const int ncols_interleaved = 16;
    const int blocklen = 1;
    assert (n % qk == 0);
    assert (nc % ncols_interleaved == 0);
    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);
    float sumf[16];
    float sum_minf[16];
    uint8_t scales[128];
    uint8_t mins[128];
    int sumi1;
    int sumi2;
    int sumi;
    const block_q8_K * a_ptr = (const block_q8_K *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q4_Kx16 * b_ptr = (const block_q4_Kx16 *) vx + (x * nb);
        for (int j = 0; j < ncols_interleaved; j++) {
            sumf[j] = 0.0f;
            sum_minf[j] = 0.0f;
        }
        for (int l = 0; l < nb; l++) {
            for (int i = 0; i < 128; i++) {
                scales[i] = b_ptr[l].scales[i] & 0x0F;
                mins[i] = b_ptr[l].scales[i] >> 4;
            }
            for (int i = 0; i < 64; i++) {
                scales[i] |= (b_ptr[l].scales[128 + i] & 0x03) << 4;
                mins[i] |= (b_ptr[l].scales[128 + i] & 0x0C) << 2;
                scales[i + 64] |= (b_ptr[l].scales[128 + i] & 0x30);
                mins[i + 64] |= (b_ptr[l].scales[128 + i] & 0xC0) >> 2;
            }
            for (int sb = 0; sb < 8; sb++) {
                uint8_t *min = &mins[sb * 16];
                for (int j = 0; j < ncols_interleaved; j++) {
                    sum_minf[j] += min[j] * (a_ptr[l].bsums[sb * 2] + a_ptr[l].bsums[sb * 2 + 1]) * GGML_CPU_FP16_TO_FP32(b_ptr[l].dmin[j]) * a_ptr[l].d;
                }
            }
            for (int sb = 0; sb < 8; sb += 2) {
                uint8_t *scales_0 = &scales[sb * 16];
                uint8_t *scales_1 = &scales[(sb + 1) * 16];
                for (int i = 0; i < QK4_0; i++) {
                    for (int j = 0; j < ncols_interleaved; j++) {
                        sumi1 = 0;
                        sumi2 = 0;
                        sumi = 0;
                        const int v0 = (int8_t) (b_ptr[l].qs[sb * 256 + i * 16 + j] & 0xF);
                        const int v1 = (int8_t) (b_ptr[l].qs[sb * 256 + i * 16 + j] >> 4);
                        sumi1 = (v0 * a_ptr[l].qs[sb * 32 + i]);
                        sumi2 = (v1 * a_ptr[l].qs[sb * 32 + 32 + i]);
                        sumi1 = sumi1 * scales_0[j];
                        sumi2 = sumi2 * scales_1[j];
                        sumi += sumi1 + sumi2;
                        sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d;
                    }
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) {
            s[x * ncols_interleaved + j] = sumf[j] - sum_minf[j];
        }
    }
}

void ggml_gemv_iq4_nl_16x1_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 16;
    const int blocklen = 1;

    assert(nr == 1);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[16];
    int sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_iq4_nlx16 * b_ptr = (const block_iq4_nlx16 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) sumf[j] = 0.0;
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0x0F];
                        const int v1 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4];
                        sumi += ((v0 * a_ptr[l].qs[k * blocklen + i]) + (v1 * a_ptr[l].qs[k * blocklen + i + qk / 2]));
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) s[x * ncols_interleaved + j] = sumf[j];
    }
}

void ggml_gemv_q8_0_16x1_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk                = QK8_0;
    const int nb                = n / qk;
    const int ncols_interleaved = 16;
    const int blocklen          = 1;

    assert(nr == 1);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[16];
    int   sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q8_0x16 * b_ptr = (const block_q8_0x16 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) {
            sumf[j] = 0.0;
        }
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / blocklen); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i];
                        sumi += v0 * a_ptr[l].qs[k * blocklen + i];
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) {
            s[x * ncols_interleaved + j] = sumf[j];
        }
    }
}

void ggml_gemv_q2_K_16x1_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    assert(n % QK_K == 0);
    assert(nr == 1);
    assert(nc % 16 == 0);

    UNUSED(bs);
    UNUSED(nr);

    const int nb = n / QK_K;
    const block_q2_Kx16 * x = (const block_q2_Kx16 *)vx;
    const block_q8_K    * y = (const block_q8_K *)vy;

    // Layout: Even-Low(0,2,4,6), Odd-Low(1,3,5,7), Even-High(8...), Odd-High(9...)
    const int sb_perm[16] = {
        0, 4, 1, 5, 2, 6, 3, 7,  // 0-7
        8, 12, 9, 13, 10, 14, 11, 15 // 8-15
    };

    for (int col_tile = 0; col_tile < nc; col_tile += 16) {
        const block_q2_Kx16 * x_ptr = x + (col_tile / 16) * nb;
        const block_q8_K    * y_ptr = y;

        float sumf[16] = {0};

        // Loop over K-blocks
        for (int k_block = 0; k_block < nb; ++k_block) {
            int32_t isum[16]  = {0};
            int32_t summs[16] = {0};

            const uint8_t * qs_rhs = x_ptr[k_block].qs;
            const uint8_t * sc_rhs = x_ptr[k_block].scales;
            const int8_t  * qs_lhs = y_ptr[k_block].qs;
            const int16_t * bs_lhs = y_ptr[k_block].bsums;

            // Iterate over sub-blocks 0..15
            for (int sb = 0; sb < 16; ++sb) {
                // Correction Term
                int16_t bsum = bs_lhs[sb];
                int scale_offset = sb_perm[sb] * 16;

                for (int col = 0; col < 16; ++col) {
                    uint8_t sc_val = sc_rhs[scale_offset + col];
                    summs[col] += bsum * (sc_val >> 4); // Min is high 4 bits
                }

                // Main Dot Product
                // Calculate base offsets for Q2 unpacking based on SB
                int byte_base;
                if (sb < 8) byte_base = (sb % 2 == 0) ? 0 : 16;
                else        byte_base = (sb % 2 == 0) ? 32 : 48;

                int shift = ((sb / 2) % 4) * 2;

                for (int col = 0; col < 16; ++col) {
                    uint8_t sc_val = sc_rhs[scale_offset + col];
                    int32_t d_sb = sc_val & 0xF; // Scale is low 4 bits

                    // Process 16 elements (l=0..15)
                    for (int l = 0; l < 16; ++l) {
                        // Q2: Interleaved by column. Byte `l` contains 4 k-values.
                        int qs_idx = (byte_base + l) * 16 + col;
                        uint8_t q2_val = (qs_rhs[qs_idx] >> shift) & 3;

                        // Q8: Linear access
                        int k = sb * 16 + l;
                        int8_t q8_val = qs_lhs[k];

                        isum[col] += q8_val * q2_val * d_sb;
                    }
                }
            }

            // Finalize K-Block
            for (int col = 0; col < 16; ++col) {
                float d_lhs = y_ptr[k_block].d;
                float d_rhs = GGML_FP16_TO_FP32(x_ptr[k_block].d[col]);
                float dm_rhs = GGML_FP16_TO_FP32(x_ptr[k_block].dmin[col]);

                float d_all = d_lhs * d_rhs;
                float d_min = d_lhs * dm_rhs;

                sumf[col] += (isum[col] * d_all) - (summs[col] * d_min);
            }
        }

        for (int col = 0; col < 16; ++col) {
            s[col_tile + col] = sumf[col];
        }
    }
}
#endif

void ggml_gemm_q4_0_4x4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen = 4;

    assert (n % qk == 0);
    assert (nr % 4 == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    {
        float sumf[4][4];
        int sumi;

        for (int y = 0; y < nr / 4; y++) {
            const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
            for (int x = 0; x < nc / ncols_interleaved; x++) {
                const block_q4_0x4 * b_ptr = (const block_q4_0x4 *) vx + (x * nb);
                for (int m = 0; m < 4; m++) {
                    for (int j = 0; j < ncols_interleaved; j++) sumf[m][j] = 0.0;
                }
                for (int l = 0; l < nb; l++) {
                    for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                        for (int m = 0; m < 4; m++) {
                            for (int j = 0; j < ncols_interleaved; j++) {
                                sumi = 0;
                                for (int i = 0; i < blocklen; ++i) {
                                    const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] << 4);
                                    const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF0);
                                    sumi += ((v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i]) +
                                            (v1 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i + qk / 2 * 4])) >> 4;
                                }
                                sumf[m][j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                            }
                        }
                    }
                }
                for (int m = 0; m < 4; m++) {
                    for (int j = 0; j < ncols_interleaved; j++)
                        s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
                }
            }
        }
    }
}

void ggml_gemm_q4_0_4x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen = 8;

    assert (n % qk == 0);
    assert (nr % 4 == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    float sumf[4][4];
    int sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q4_0x4 * b_ptr = (const block_q4_0x4 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) sumf[m][j] = 0.0;
            }
            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] << 4);
                                const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF0);
                                sumi += ((v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i]) +
                                        (v1 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i + qk / 2 * 4])) >> 4;
                            }
                            sumf[m][j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++)
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
            }
        }
    }
}

void ggml_gemm_q4_0_8x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 8;

    assert (n % qk == 0);
    assert (nr % 4 == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    float sumf[4][8];
    int sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q4_0x8 * b_ptr = (const block_q4_0x8 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) sumf[m][j] = 0.0;
            }
            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] << 4);
                                const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF0);
                                sumi += ((v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i]) +
                                         (v1 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i + qk / 2 * 4])) >> 4;
                            }
                            sumf[m][j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++)
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
            }
        }
    }
}

void ggml_gemm_q4_K_8x4_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK_K;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 4;
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    assert (n % qk == 0);
    assert (nr % 4 == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    float sumf[4][8];
    float sum_minf[4][8];
    uint32_t utmp[32];
    int sumi1;
    int sumi2;
    int sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_Kx4 * a_ptr = (const block_q8_Kx4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q4_Kx8 * b_ptr = (const block_q4_Kx8 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumf[m][j] = 0.0;
                    sum_minf[m][j] = 0.0;
                }
            }
            for (int l = 0; l < nb; l++) {
                for (int sb = 0; sb < 8; sb++) {
                    memcpy(utmp + sb * 4, b_ptr[l].scales + sb * 12, 12);
                    utmp[sb * 4 + 3] = ((utmp[sb * 4 + 2] >> 4) & kmask2) | (((utmp[sb * 4 + 1] >> 6) & kmask3) << 4);
                    const uint32_t uaux_0 = utmp[sb * 4 + 1] & kmask1;
                    utmp[sb * 4 + 1] = (utmp[sb * 4 + 2] & kmask2) | (((utmp[sb * 4 + 0] >> 6) & kmask3) << 4);
                    utmp[sb * 4 + 2] = uaux_0;
                    utmp[sb * 4 + 0] &= kmask1;
                }
                for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                    uint8_t * scales_0 = (uint8_t *) utmp + (k / 8) * 32;
                    uint8_t * scales_1 = (uint8_t *) utmp + (k / 8) * 32 + 16;
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi1 = 0;
                            sumi2 = 0;
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF);
                                const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4);
                                sumi1 = (v0 * a_ptr[l].qs[(k / 8) * 256 + (k % 8) * 4 * blocklen + m * blocklen + i]);
                                sumi2 = (v1 * a_ptr[l].qs[(k / 8) * 256 + (k % 8) * 4 * blocklen + m * blocklen + i + 128]);
                                sumi1 = sumi1 * scales_0[j];
                                sumi2 = sumi2 * scales_1[j];
                                sumi += sumi1 + sumi2;
                            }
                            sumf[m][j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d[m];
                        }
                    }
                }
                for (int sb = 0; sb < 8; sb++) {
                    uint8_t * mins = (uint8_t *) utmp + 8 + sb * 16;
                    for(int m = 0; m < 4; m++) {
                        const int16_t * bsums = a_ptr[l].bsums + (sb * 8) + (m * 4) - ((sb % 2) * 6);
                        for(int j = 0; j < ncols_interleaved; j++) {
                            sum_minf[m][j] += mins[j] * (bsums[0] + bsums[1]) * GGML_CPU_FP16_TO_FP32(b_ptr[l].dmin[j]) * a_ptr[l].d[m];
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j] - sum_minf[m][j];
                }
            }
        }
    }
}

void ggml_gemm_q4_K_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK_K;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 8;
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    assert (n % qk == 0);
    assert (nr % 4 == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(bs);

    float sumf[4][8];
    float sum_minf[4][8];
    uint32_t utmp[32];
    int sumi1;
    int sumi2;
    int sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_Kx4 * a_ptr = (const block_q8_Kx4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q4_Kx8 * b_ptr = (const block_q4_Kx8 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumf[m][j] = 0.0;
                    sum_minf[m][j] = 0.0;
                }
            }
            for (int l = 0; l < nb; l++) {
                for (int sb = 0; sb < 8; sb++) {
                    memcpy(utmp + sb * 4, b_ptr[l].scales + sb * 12, 12);
                    utmp[sb * 4 + 3] = ((utmp[sb * 4 + 2] >> 4) & kmask2) | (((utmp[sb * 4 + 1] >> 6) & kmask3) << 4);
                    const uint32_t uaux_0 = utmp[sb * 4 + 1] & kmask1;
                    utmp[sb * 4 + 1] = (utmp[sb * 4 + 2] & kmask2) | (((utmp[sb * 4 + 0] >> 6) & kmask3) << 4);
                    utmp[sb * 4 + 2] = uaux_0;
                    utmp[sb * 4 + 0] &= kmask1;
                }
                for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                    uint8_t *scales_0 = (uint8_t*) utmp + (k / 4) * 32;
                    uint8_t *scales_1 = (uint8_t*) utmp + (k / 4) * 32 + 16;
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi1 = 0;
                            sumi2 = 0;
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF);
                                const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4);
                                sumi1 = (v0 * a_ptr[l].qs[(k >> 2) * 256 + (k % 4) * 4 * blocklen + m * blocklen + i]);
                                sumi2 = (v1 * a_ptr[l].qs[(k >> 2) * 256 + (k % 4) * 4 * blocklen + m * blocklen + i + 128]);
                                sumi1 = sumi1 * scales_0[j];
                                sumi2 = sumi2 * scales_1[j];
                                sumi += sumi1 + sumi2;
                            }
                            sumf[m][j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d[m];
                        }
                    }
                }
                for (int sb = 0; sb < 8; sb++) {
                    uint8_t *mins = (uint8_t*) utmp + 8 + sb * 16;
                    for(int m = 0; m < 4; m++) {
                        const int16_t *bsums = a_ptr[l].bsums + (sb * 8) + (m * 4) - ((sb % 2) * 6);
                        for(int j = 0; j < ncols_interleaved; j++) {
                            sum_minf[m][j] += mins[j] * (bsums[0] + bsums[1]) * GGML_CPU_FP16_TO_FP32(b_ptr[l].dmin[j]) * a_ptr[l].d[m];
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j] - sum_minf[m][j];
                }
            }
        }
    }
}

void ggml_gemm_q2_K_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK_K;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 8;

    assert (n % qk == 0);
    assert (nr % 4 == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    float sumf[4][8];
    float sum_minf[4][8];
    int sumi1, sumi2, sumi3, sumi4;
    int sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_Kx4 * a_ptr = (const block_q8_Kx4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q2_Kx8 * b_ptr = (const block_q2_Kx8 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumf[m][j] = 0.0;
                    sum_minf[m][j] = 0.0;
                }
            }
            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / (4 * blocklen)); k++) {

                    const uint8_t *scales_0 = b_ptr[l].scales + (k / 4) * 64 ;
                    const uint8_t *scales_1 = b_ptr[l].scales + (k / 4) * 64 + 16;
                    const uint8_t *scales_2 = b_ptr[l].scales + (k / 4) * 64 + 32;
                    const uint8_t *scales_3 = b_ptr[l].scales + (k / 4) * 64 + 48;
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi1 = 0;
                            sumi2 = 0;
                            sumi3 = 0;
                            sumi4 = 0;
                            sumi = 0;
                            int offset = ((k / 2) % 2) + j * 2;
                            for (int i = 0; i < blocklen; ++i){
                                const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 3);
                                const int v1 = (int8_t) ((b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 2 ) & 3);
                                const int v2 = (int8_t) ((b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4 ) & 3);
                                const int v3 = (int8_t) ((b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 6 ) & 3);
                                sumi1 = (v0 * a_ptr[l].qs[(k >> 2) * 512 + (k % 4) * 4 * blocklen + m * blocklen + i]);
                                sumi2 = (v1 * a_ptr[l].qs[(k >> 2) * 512  + (k % 4) * 4 * blocklen + m * blocklen + i + 128]);
                                sumi3 = (v2 * a_ptr[l].qs[(k >> 2) * 512  + (k % 4) * 4 * blocklen + m * blocklen + i + 256]);
                                sumi4 = (v3 * a_ptr[l].qs[(k >> 2) * 512  + (k % 4) * 4 * blocklen + m * blocklen + i + 384]);
                                sumi1 = sumi1 * (scales_0[offset] & 0xF);
                                sumi2 = sumi2 * (scales_1[offset] & 0xF);
                                sumi3 = sumi3 * (scales_2[offset] & 0xF);
                                sumi4 = sumi4 * (scales_3[offset] & 0xF);
                                sumi += sumi1 + sumi2 + sumi3 + sumi4;
                            }
                            sumf[m][j] += sumi * GGML_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d[m];
                        }
                    }
                }
                for(int sb = 0; sb < 8; sb++) {
                    const uint8_t *mins = b_ptr[l].scales + sb * 16;
                    for(int m = 0; m < 4; m++) {
                        const int16_t *bsums = a_ptr[l].bsums + (sb * 8) + (m * 4) - ((sb % 2) *  6);
                        for(int j = 0; j < ncols_interleaved; j++) {
                            int mins_prod = ((mins[j * 2] >> 4) * bsums[0] + (mins[(j * 2)+ 1] >> 4) * bsums[1]);
                            sum_minf[m][j] += (mins_prod) * GGML_FP16_TO_FP32(b_ptr[l].dmin[j]) * a_ptr[l].d[m];
                        }
                    }
                }
            }

            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j] - sum_minf[m][j];
                }
            }
        }
    }
}

void ggml_gemm_q5_K_8x4_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    ggml_gemm_q5_K_NxM_q8_K_generic_impl<4, 8>(n, s, bs, vx, vy, nr, nc);
}

void ggml_gemm_q5_K_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    ggml_gemm_q5_K_NxM_q8_K_generic_impl<8, 8>(n, s, bs, vx, vy, nr, nc);
}

void ggml_gemm_q6_K_8x4_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    ggml_gemm_q6_K_NxM_q8_K_generic_impl<4, 8>(n, s, bs, vx, vy, nr, nc);
}

void ggml_gemm_q6_K_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
   ggml_gemm_q6_K_NxM_q8_K_generic_impl<8, 8>(n, s, bs, vx, vy, nr, nc);
}

void ggml_gemm_iq4_nl_4x4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen = 4;

    assert (n % qk == 0);
    assert (nr % 4 == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    {
        float sumf[4][4];
        int sumi;

        for (int y = 0; y < nr / 4; y++) {
            const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
            for (int x = 0; x < nc / ncols_interleaved; x++) {
                const block_iq4_nlx4 * b_ptr = (const block_iq4_nlx4 *) vx + (x * nb);
                for (int m = 0; m < 4; m++) {
                    for (int j = 0; j < ncols_interleaved; j++) sumf[m][j] = 0.0;
                }
                for (int l = 0; l < nb; l++) {
                    for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                        for (int m = 0; m < 4; m++) {
                            for (int j = 0; j < ncols_interleaved; j++) {
                                sumi = 0;
                                for (int i = 0; i < blocklen; ++i) {
                                    const int v0 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0x0F];
                                    const int v1 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4];
                                    sumi += ((v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i]) +
                                            (v1 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i + qk / 2 * 4]));
                                }
                                sumf[m][j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                            }
                        }
                    }
                }
                for (int m = 0; m < 4; m++) {
                    for (int j = 0; j < ncols_interleaved; j++)
                        s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
                }
            }
        }
    }
}

void ggml_gemm_iq4_nl_8x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 8;

    assert(n % qk == 0);
    assert(nr % 4 == 0);
    assert(nc % ncols_interleaved == 0);

    float sumf[4][8];
    int sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_iq4_nlx8 * b_ptr = (const block_iq4_nlx8 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) sumf[m][j] = 0.0;
            }
            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0x0F];
                                const int v1 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4];
                                sumi += ((v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i]) +
                                         (v1 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i + qk / 2 * 4]));
                            }
                            sumf[m][j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++)
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
            }
        }
    }
}

void ggml_gemm_mxfp4_4x4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen = 4;

    assert(n % qk == 0);
    assert(nr % 4 == 0);
    assert(nc % ncols_interleaved == 0);

    float sumf[4][4];
    int sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_mxfp4x4 * b_ptr = (const block_mxfp4x4 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) sumf[m][j] = 0.0;
            }
            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = kvalues_mxfp4[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0x0F];
                                const int v1 = kvalues_mxfp4[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4];
                                sumi += ((v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i]) +
                                         (v1 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i + qk / 2 * 4]));
                            }
                            sumf[m][j] += sumi * GGML_CPU_E8M0_TO_FP32_HALF(b_ptr[l].e[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++)
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
            }
        }
    }
}

void ggml_gemm_mxfp4_8x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 8;

    assert(n % qk == 0);
    assert(nr % 4 == 0);
    assert(nc % ncols_interleaved == 0);

    float sumf[4][8];
    int sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_mxfp4x8 * b_ptr = (const block_mxfp4x8 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) sumf[m][j] = 0.0;
            }
            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = kvalues_mxfp4[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0x0F];
                                const int v1 = kvalues_mxfp4[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4];
                                sumi += ((v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i]) +
                                         (v1 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i + qk / 2 * 4]));
                            }
                            sumf[m][j] += sumi * GGML_CPU_E8M0_TO_FP32_HALF(b_ptr[l].e[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++)
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
            }
        }
    }
}

void ggml_gemm_q8_0_4x4_q8_0_generic(int                        n,
                                     float * GGML_RESTRICT      s,
                                     size_t                     bs,
                                     const void * GGML_RESTRICT vx,
                                     const void * GGML_RESTRICT vy,
                                     int                        nr,
                                     int                        nc) {
    const int qk                = QK8_0;
    const int nb                = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen          = 4;

    assert(n % qk == 0);
    assert(nr % 4 == 0);
    assert(nc % ncols_interleaved == 0);

    float sumf[4][4];
    int   sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q8_0x4 * b_ptr = (const block_q8_0x4 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumf[m][j] = 0.0;
                }
            }
            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / blocklen); k++) {
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i];
                                sumi += v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i];
                            }
                            sumf[m][j] +=
                                sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
                }
            }
        }
    }
}



void ggml_gemm_q8_0_4x8_q8_0_generic(int                        n,
                                     float * GGML_RESTRICT      s,
                                     size_t                     bs,
                                     const void * GGML_RESTRICT vx,
                                     const void * GGML_RESTRICT vy,
                                     int                        nr,
                                     int                        nc) {
    const int qk                = QK8_0;
    const int nb                = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen          = 8;

    assert(n % qk == 0);
    assert(nr % 4 == 0);
    assert(nc % ncols_interleaved == 0);

    float sumf[4][4];
    int   sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q8_0x4 * b_ptr = (const block_q8_0x4 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumf[m][j] = 0.0;
                }
            }
            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / blocklen); k++) {
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i];
                                sumi += v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i];
                            }
                            sumf[m][j] +=
                                sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
                }
            }
        }
    }
}

void ggml_gemm_q1_0_4x4_q8_0_generic(int                        n,
                                     float * GGML_RESTRICT      s,
                                     size_t                     bs,
                                     const void * GGML_RESTRICT vx,
                                     const void * GGML_RESTRICT vy,
                                     int                        nr,
                                     int                        nc) {
    const int qk                = QK1_0;
    const int nb                = n / qk;
    const int ncols_interleaved = 4;

    assert(n % qk == 0);
    assert(nr % 4 == 0);
    assert(nc % ncols_interleaved == 0);

    float sumf[4][4];

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (4 * y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q1_0x4 * b_ptr = (const block_q1_0x4 *) vx + (x * nb);

            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumf[m][j] = 0.0;
                }
            }

            for (int l = 0; l < nb; l++) {
                const float d0[4] = {
                    GGML_CPU_FP16_TO_FP32(b_ptr[l].d[0]),
                    GGML_CPU_FP16_TO_FP32(b_ptr[l].d[1]),
                    GGML_CPU_FP16_TO_FP32(b_ptr[l].d[2]),
                    GGML_CPU_FP16_TO_FP32(b_ptr[l].d[3]),
                };

                for (int k = 0; k < QK1_0 / QK8_0; ++k) {
                    const block_q8_0x4 * GGML_RESTRICT a_blk = a_ptr + 4 * l + k;
                    const float a_d[4] = {
                        GGML_CPU_FP16_TO_FP32(a_blk->d[0]),
                        GGML_CPU_FP16_TO_FP32(a_blk->d[1]),
                        GGML_CPU_FP16_TO_FP32(a_blk->d[2]),
                        GGML_CPU_FP16_TO_FP32(a_blk->d[3]),
                    };

                    for (int tile = 0; tile < QK8_0 / 4; ++tile) {
                        const uint8_t bits_lo = b_ptr[l].qs[k * 16 + 2 * tile + 0];
                        const uint8_t bits_hi = b_ptr[l].qs[k * 16 + 2 * tile + 1];
                        const int tile_offset = tile * 16;

                        for (int p = 0; p < 4; ++p) {
                            const int8_t q_row[4] = {
                                a_blk->qs[tile_offset + 0 * 4 + p],
                                a_blk->qs[tile_offset + 1 * 4 + p],
                                a_blk->qs[tile_offset + 2 * 4 + p],
                                a_blk->qs[tile_offset + 3 * 4 + p],
                            };
                            const int sign[4] = {
                                (bits_lo & (1u << p))       ? 1 : -1,
                                (bits_lo & (1u << (4 + p))) ? 1 : -1,
                                (bits_hi & (1u << p))       ? 1 : -1,
                                (bits_hi & (1u << (4 + p))) ? 1 : -1,
                            };

                            for (int m = 0; m < 4; ++m) {
                                const float row_scale = a_d[m];
                                sumf[m][0] += sign[0] * q_row[m] * d0[0] * row_scale;
                                sumf[m][1] += sign[1] * q_row[m] * d0[1] * row_scale;
                                sumf[m][2] += sign[2] * q_row[m] * d0[2] * row_scale;
                                sumf[m][3] += sign[3] * q_row[m] * d0[3] * row_scale;
                            }
                        }
                    }
                }
            }

            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
                }
            }
        }
    }
}

void ggml_gemm_q1_0_4x8_q8_0_generic(int                        n,
                                     float * GGML_RESTRICT      s,
                                     size_t                     bs,
                                     const void * GGML_RESTRICT vx,
                                     const void * GGML_RESTRICT vy,
                                     int                        nr,
                                     int                        nc) {
    const int qk                = QK1_0;
    const int nb                = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen          = 8;

    assert(n % qk == 0);
    assert(nr % 4 == 0);
    assert(nc % ncols_interleaved == 0);

    float sumf[4][4];

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (4 * y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q1_0x4 * b_ptr = (const block_q1_0x4 *) vx + (x * nb);

            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumf[m][j] = 0.0f;
                }
            }

            for (int l = 0; l < nb; l++) {
                const float d0[4] = {
                    GGML_CPU_FP16_TO_FP32(b_ptr[l].d[0]),
                    GGML_CPU_FP16_TO_FP32(b_ptr[l].d[1]),
                    GGML_CPU_FP16_TO_FP32(b_ptr[l].d[2]),
                    GGML_CPU_FP16_TO_FP32(b_ptr[l].d[3]),
                };

                for (int k = 0; k < qk / blocklen; ++k) {
                    const block_q8_0x4 * GGML_RESTRICT a_blk = a_ptr + 4 * l + k / (QK8_0 / blocklen);
                    const float a_d[4] = {
                        GGML_CPU_FP16_TO_FP32(a_blk->d[0]),
                        GGML_CPU_FP16_TO_FP32(a_blk->d[1]),
                        GGML_CPU_FP16_TO_FP32(a_blk->d[2]),
                        GGML_CPU_FP16_TO_FP32(a_blk->d[3]),
                    };
                    const uint8_t bits0 = b_ptr[l].qs[k * ncols_interleaved + 0];
                    const uint8_t bits1 = b_ptr[l].qs[k * ncols_interleaved + 1];
                    const uint8_t bits2 = b_ptr[l].qs[k * ncols_interleaved + 2];
                    const uint8_t bits3 = b_ptr[l].qs[k * ncols_interleaved + 3];
                    const int q_offset = (k % (QK8_0 / blocklen)) * 4 * blocklen;

                    for (int p = 0; p < blocklen; ++p) {
                        const int8_t q_row[4] = {
                            a_blk->qs[q_offset + 0 * blocklen + p],
                            a_blk->qs[q_offset + 1 * blocklen + p],
                            a_blk->qs[q_offset + 2 * blocklen + p],
                            a_blk->qs[q_offset + 3 * blocklen + p],
                        };
                        const int sign[4] = {
                            (bits0 & (1u << p)) ? 1 : -1,
                            (bits1 & (1u << p)) ? 1 : -1,
                            (bits2 & (1u << p)) ? 1 : -1,
                            (bits3 & (1u << p)) ? 1 : -1,
                        };

                        for (int m = 0; m < 4; ++m) {
                            const float row_scale = a_d[m];
                            sumf[m][0] += sign[0] * q_row[m] * d0[0] * row_scale;
                            sumf[m][1] += sign[1] * q_row[m] * d0[1] * row_scale;
                            sumf[m][2] += sign[2] * q_row[m] * d0[2] * row_scale;
                            sumf[m][3] += sign[3] * q_row[m] * d0[3] * row_scale;
                        }
                    }
                }
            }

            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
                }
            }
        }
    }
}

// Only enable these for RISC-V.
#if defined __riscv_zvfh
void ggml_gemm_q4_0_16x1_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 16;
    const int blocklen = 1;

    assert (n % qk == 0);
    assert (nr % 4 == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    float sumf[4][16];
    int sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q4_0x16 * b_ptr = (const block_q4_0x16 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) sumf[m][j] = 0.0;
            }
            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] << 4);
                                const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF0);
                                sumi += ((v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i]) +
                                         (v1 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i + qk / 2 * 4])) >> 4;
                            }
                            sumf[m][j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++)
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
            }
        }
    }
}

void ggml_gemm_q4_K_16x1_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK_K;
    const int nb = n / qk;
    const int ncols_interleaved = 16;
    const int blocklen = 1;

    assert (n % qk == 0);
    assert (nr % 4 == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    float sumf[4][16];
    float sum_minf[4][16];
    uint8_t scales[128];
    uint8_t mins[128];
    int sumi1;
    int sumi2;
    int sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_Kx4 * a_ptr = (const block_q8_Kx4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q4_Kx16 * b_ptr = (const block_q4_Kx16 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumf[m][j] = 0.0;
                    sum_minf[m][j] = 0.0;
                }
            }
            for (int l = 0; l < nb; l++) {
                for (int i = 0; i < 128; i++) {
                    scales[i] = b_ptr[l].scales[i] & 0x0F;
                    mins[i] = b_ptr[l].scales[i] >> 4;
                }
                for (int i = 0; i < 64; i++) {
                    scales[i] |= (b_ptr[l].scales[128 + i] & 0x03) << 4;
                    mins[i] |= (b_ptr[l].scales[128 + i] & 0x0C) << 2;
                    scales[i + 64] |= (b_ptr[l].scales[128 + i] & 0x30);
                    mins[i + 64] |= (b_ptr[l].scales[128 + i] & 0xC0) >> 2;
                }

                for (int sb = 0; sb < 8; sb++) {
                    uint8_t *min = &mins[sb * 16];
                    for(int m = 0; m < 4; m++) {
                        const int16_t bsums = a_ptr[l].bsums[sb * 8 + m] + a_ptr[l].bsums[sb * 8 + m + 4];
                        for(int j = 0; j < ncols_interleaved; j++) {
                            sum_minf[m][j] += min[j] * bsums * GGML_CPU_FP16_TO_FP32(b_ptr[l].dmin[j]) * a_ptr[l].d[m];
                        }
                    }
                }

                for (int sb = 0; sb < 8; sb += 2) {
                    uint8_t *scales_0 = &scales[sb * 16];
                    uint8_t *scales_1 = &scales[(sb + 1) * 16];

                    for (int i = 0; i < QK4_0; i++) {
                        for (int m = 0; m < 4; m++) {
                            for (int j = 0; j < ncols_interleaved; j++) {
                                sumi1 = 0;
                                sumi2 = 0;
                                sumi = 0;

                                const int v0 = (int8_t) (b_ptr[l].qs[sb * 256 + i * 16 + j] & 0xF);
                                const int v1 = (int8_t) (b_ptr[l].qs[sb * 256 + i * 16 + j] >> 4);
                                sumi1 = (v0 * a_ptr[l].qs[sb * 4 * 32 + i * 4 + m]);
                                sumi2 = (v1 * a_ptr[l].qs[sb * 4 * 32 + 32 * 4 + i * 4 + m]);
                                sumi1 = sumi1 * scales_0[j];
                                sumi2 = sumi2 * scales_1[j];
                                sumi += sumi1 + sumi2;

                                sumf[m][j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d[m];
                            }
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j] - sum_minf[m][j];
                }
            }
        }
    }
}

void ggml_gemm_iq4_nl_16x1_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 16;
    const int blocklen = 1;

    assert(n % qk == 0);
    assert(nr % 4 == 0);
    assert(nc % ncols_interleaved == 0);

    float sumf[4][16];
    int sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_iq4_nlx16 * b_ptr = (const block_iq4_nlx16 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) sumf[m][j] = 0.0;
            }
            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0x0F];
                                const int v1 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4];
                                sumi += ((v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i]) +
                                         (v1 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i + (qk / 2) * 4]));
                            }
                            sumf[m][j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++)
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
            }
        }
    }
}

void ggml_gemm_q8_0_16x1_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk                = QK8_0;
    const int nb                = n / qk;
    const int ncols_interleaved = 16;
    const int blocklen          = 1;

    assert(n % qk == 0);
    assert(nr % 4 == 0);
    assert(nc % ncols_interleaved == 0);

    float sumf[4][16];
    int   sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q8_0x16 * b_ptr = (const block_q8_0x16 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumf[m][j] = 0.0;
                }
            }
            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / blocklen); k++) {
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i];
                                sumi += v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i];
                            }
                            sumf[m][j] +=
                                sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
                }
            }
        }
    }
}


void ggml_gemm_q2_K_16x1_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    assert(n % QK_K == 0);
    assert(nr % 4 == 0);
    assert(nc % 16 == 0);
    const int nb = n / QK_K;
    const block_q2_Kx16 * x = (const block_q2_Kx16 *)vx;
    const block_q8_Kx4  * y = (const block_q8_Kx4 *)vy;

    const int sb_perm[16] = {
        0, 4, 1, 5, 2, 6, 3, 7,
        8, 12, 9, 13, 10, 14, 11, 15
    };

    // Iterate Rows in tiles of 4
    for (int row_tile = 0; row_tile < nr; row_tile += 4) {
        // Iterate Columns in tiles of 16
        for (int col_tile = 0; col_tile < nc; col_tile += 16) {

            const block_q2_Kx16 * x_ptr = x + (col_tile / 16) * nb;
            const block_q8_Kx4  * y_ptr = y + (row_tile / 4) * nb;

            float sumf[4][16];
            memset(sumf, 0, sizeof(sumf));

            for (int k_block = 0; k_block < nb; ++k_block) {
                int32_t isum[4][16];
                int32_t summs[4][16];
                memset(isum, 0, sizeof(isum));
                memset(summs, 0, sizeof(summs));

                const uint8_t * qs_rhs = x_ptr[k_block].qs;
                const uint8_t * sc_rhs = x_ptr[k_block].scales;
                const int8_t  * qs_lhs = y_ptr[k_block].qs;
                const int16_t * bs_lhs = y_ptr[k_block].bsums;

                for (int sb = 0; sb < 16; ++sb) {
                    int scale_offset = sb_perm[sb] * 16;

                    int byte_base;
                    if (sb < 8) byte_base = (sb % 2 == 0) ? 0 : 16;
                    else        byte_base = (sb % 2 == 0) ? 32 : 48;
                    int shift = ((sb / 2) % 4) * 2;

                    for (int col = 0; col < 16; ++col) {
                        uint8_t sc_val = sc_rhs[scale_offset + col];
                        int32_t d_sb = sc_val & 0xF;
                        int32_t m_sb = sc_val >> 4;

                        // Correction Term
                        for (int r = 0; r < 4; ++r) {
                            int bsum_idx = (sb / 4) * 16 + r * 4 + (sb % 4);
                            summs[r][col] += bs_lhs[bsum_idx] * m_sb;
                        }

                        // Main Dot Product
                        for (int l = 0; l < 16; ++l) {
                            int qs_idx = (byte_base + l) * 16 + col;
                            uint8_t q2_val = (qs_rhs[qs_idx] >> shift) & 3;

                            // Calculate Q8 index for this specific k and row
                            int k = sb * 16 + l;
                            int q8_idx = (k / 4) * 16 + (k % 4);

                            for (int r = 0; r < 4; ++r) {
                                // Add r*4 to jump to the correct row within the 4x4 chunk
                                int8_t q8_val = qs_lhs[q8_idx + r * 4];
                                isum[r][col] += q8_val * q2_val * d_sb;
                            }
                        }
                    }
                }

                // Finalize K-Block
                for (int col = 0; col < 16; ++col) {
                    float d_rhs = GGML_FP16_TO_FP32(x_ptr[k_block].d[col]);
                    float dm_rhs = GGML_FP16_TO_FP32(x_ptr[k_block].dmin[col]);

                    for (int r = 0; r < 4; ++r) {
                        float d_lhs = y_ptr[k_block].d[r];
                        float d_all = d_lhs * d_rhs;
                        float d_min = d_lhs * dm_rhs;
                        sumf[r][col] += (isum[r][col] * d_all) - (summs[r][col] * d_min);
                    }
                }
            }

            for (int r = 0; r < 4; ++r) {
                for (int col = 0; col < 16; ++col) {
                    s[(row_tile + r) * bs + (col_tile + col)] = sumf[r][col];
                }
            }
        }
    }
}
#endif

// Q8-panel generic kernels. vx contains eight interleaved rows; vy contains
// ordinary block_q8_K rows.
void ggml_gemv_iqp_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int nb                = n / QK_K;
    const int ncols_interleaved = 8;

    assert (n % QK_K == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    const block_iqp_x8 * b_ptr_start = (const block_iqp_x8 *) vx;
    const block_q8_K   * a_ptr       = (const block_q8_K *) vy;

    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_iqp_x8 * b_ptr = b_ptr_start + x * nb;

        float sumf[8] = { 0 };

        for (int l = 0; l < nb; l++) {
            int32_t sumi[8] = { 0 };

            for (int sb = 0; sb < IQP_NSB; sb++) {
                int32_t isum[8] = { 0 };

                for (int g = 0; g < 4; g++) {
                    for (int j = 0; j < ncols_interleaved; j++) {
                        for (int k = 0; k < 4; k++) {
                            isum[j] += b_ptr[l].qs[sb * 128 + g * 32 + j * 4 + k] * a_ptr[l].qs[sb * 16 + g * 4 + k];
                        }
                    }
                }

                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi[j] += isum[j] * b_ptr[l].iscales[sb * 8 + j];
                }
            }

            for (int j = 0; j < ncols_interleaved; j++) {
                sumf[j] += (float) sumi[j] * (b_ptr[l].dfac[j] * a_ptr[l].d);
            }
        }

        for (int j = 0; j < ncols_interleaved; j++) {
            s[x * ncols_interleaved + j] = sumf[j];
        }
    }
}

// Four independent activation rows; output rows are bs floats apart.
static void iqp_gemm_tile_4_generic(int nb, float * GGML_RESTRICT s, size_t bs, const block_iqp_x8 * GGML_RESTRICT b_ptr_start, const block_q8_K * const a_ptr[4], int nc) {
    const int ncols_interleaved = 8;

    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_iqp_x8 * b_ptr = b_ptr_start + x * nb;

        float sumf[4][8];
        for (int m = 0; m < 4; m++) {
            for (int j = 0; j < ncols_interleaved; j++) {
                sumf[m][j] = 0.0f;
            }
        }

        for (int l = 0; l < nb; l++) {
            for (int m = 0; m < 4; m++) {
                int32_t sumi[8] = { 0 };

                for (int sb = 0; sb < IQP_NSB; sb++) {
                    int32_t isum[8] = { 0 };

                    for (int g = 0; g < 4; g++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            for (int k = 0; k < 4; k++) {
                                isum[j] +=
                                    b_ptr[l].qs[sb * 128 + g * 32 + j * 4 + k] * a_ptr[m][l].qs[sb * 16 + g * 4 + k];
                            }
                        }
                    }

                    for (int j = 0; j < ncols_interleaved; j++) {
                        sumi[j] += isum[j] * b_ptr[l].iscales[sb * 8 + j];
                    }
                }

                for (int j = 0; j < ncols_interleaved; j++) {
                    sumf[m][j] += (float) sumi[j] * (b_ptr[l].dfac[j] * a_ptr[m][l].d);
                }
            }
        }

        for (int m = 0; m < 4; m++) {
            for (int j = 0; j < ncols_interleaved; j++) {
                s[m * bs + x * ncols_interleaved + j] = sumf[m][j];
            }
        }
    }
}

void ggml_gemm_iqp_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int nb = n / QK_K;

    assert (n % QK_K == 0);
    assert (nr % 4 == 0);
    assert (nc % 8 == 0);

    const block_iqp_x8 * b_ptr_start = (const block_iqp_x8 *) vx;
    const block_q8_K   * a_ptr_start = (const block_q8_K *) vy;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_K * a_ptr[4];
        for (int m = 0; m < 4; m++) {
            a_ptr[m] = a_ptr_start + (y * 4 + m) * nb;
        }

        iqp_gemm_tile_4_generic(nb, s + y * 4 * bs, bs, b_ptr_start, a_ptr, nc);
    }
}

void ggml_gemm_iqp_8x8_q8_K_p4_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy, int nc) {
    const int nb = n / QK_K;

    assert (n % QK_K == 0);
    assert (nc % 8 == 0);

    const block_q8_K * a_ptr[4];
    for (int m = 0; m < 4; m++) {
        a_ptr[m] = (const block_q8_K *) vy[m];
    }

    iqp_gemm_tile_4_generic(nb, s, bs, (const block_iqp_x8 *) vx, a_ptr, nc);
}

static uint32_t znq_local_load32(const void * p) {
    uint32_t value;
    memcpy(&value, p, sizeof(value));

    return value;
}

static float znq_local_scale(uint8_t code) {
    return code < 8 ? float(code) * 0x1p-17f : std::ldexp(1.0f + float(code & 7) * 0.125f, (code >> 3) - 15);
}

static float * znq_local_dst(float * s, size_t bs, const int32_t * map, size_t bs1, size_t bs2, int row) {
    return map ? s + size_t(map[2 * row]) * bs1 + size_t(map[2 * row + 1]) * bs2 : s + size_t(row) * bs;
}

void ggml_znq_local_prepare_sums(int n, int nr, bool packed, const void * vy, int32_t * sums) {
    GGML_ASSERT(n % QK_ZNQ == 0 && (!packed || nr % 4 == 0));

    const int nb = n / QK_ZNQ;
    const auto * y = (const block_q8_0 *) vy;
    const auto * y4 = (const block_q8_0x4 *) vy;

    if (packed) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX2__)
        const __m512i bias80 = _mm512_set1_epi8((char) 0x80);
        const __m512i zero = _mm512_setzero_si512();
        const __m256i offset4096 = _mm256_set1_epi32(4096);
        const __m256i perm_idx = _mm256_set_epi32(0, 0, 0, 0, 6, 4, 2, 0);
        for (int r4 = 0; r4 < nr / 4; ++r4) {
            int32_t * dst0 = sums + size_t(r4 * 4 + 0) * nb;
            int32_t * dst1 = sums + size_t(r4 * 4 + 1) * nb;
            int32_t * dst2 = sums + size_t(r4 * 4 + 2) * nb;
            int32_t * dst3 = sums + size_t(r4 * 4 + 3) * nb;
            for (int ib = 0; ib < nb; ++ib) {
                const int8_t * qs = y4[size_t(r4) * nb + ib].qs;
                const __m512i u01 = _mm512_xor_si512(_mm512_loadu_si512((const void *) qs), bias80);
                const __m512i u23 = _mm512_xor_si512(_mm512_loadu_si512((const void *) (qs + 64)), bias80);
                const __m512i sum64 = _mm512_add_epi64(_mm512_sad_epu8(u01, zero), _mm512_sad_epu8(u23, zero));
                const __m256i s256 = _mm256_add_epi32(
                        _mm512_castsi512_si256(sum64), _mm512_extracti64x4_epi64(sum64, 1));
                const __m256i corr = _mm256_slli_epi32(_mm256_sub_epi32(s256, offset4096), 7);
                const __m128i v = _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(corr, perm_idx));
                int32_t tmp[4];
                _mm_storeu_si128((__m128i *) tmp, v);
                dst0[ib] = tmp[0];
                dst1[ib] = tmp[1];
                dst2[ib] = tmp[2];
                dst3[ib] = tmp[3];
            }
        }
#else
        for (int r4 = 0; r4 < nr / 4; ++r4) {
            for (int ib = 0; ib < nb; ++ib) {
                const auto & a = y4[size_t(r4) * nb + ib];

                for (int t = 0; t < 4; ++t) {
                    int sum = 0;

                    for (int chunk = 0; chunk < 4; ++chunk) {
                        for (int j = 0; j < 8; ++j) {
                            sum += a.qs[chunk * 32 + t * 8 + j];
                        }
                    }

                    sums[size_t(r4 * 4 + t) * nb + ib] = 128 * sum;
                }
            }
        }
#endif
    } else {
#if defined(__AVX2__)
        const __m256i bias80 = _mm256_set1_epi8((char) 0x80);
        const __m256i zero = _mm256_setzero_si256();
        for (int row = 0; row < nr; ++row) {
            const auto * yr = y + size_t(row) * nb;
            int32_t * dst_row = sums + size_t(row) * nb;
            for (int ib = 0; ib < nb; ++ib) {
                const __m256i u = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) yr[ib].qs), bias80);
                const __m256i s64 = _mm256_sad_epu8(u, zero);
                const __m128i s2 = _mm_add_epi32(_mm256_castsi256_si128(s64), _mm256_extracti128_si256(s64, 1));
                const int32_t sum_u8 = _mm_cvtsi128_si32(s2) + _mm_extract_epi32(s2, 2);
                dst_row[ib] = (sum_u8 - 4096) * 128;
            }
        }
#else
        for (int row = 0; row < nr; ++row) {
            for (int ib = 0; ib < nb; ++ib) {
                int sum = 0;
                const auto & a = y[size_t(row) * nb + ib];

                for (int j = 0; j < QK_ZNQ; ++j) {
                    sum += a.qs[j];
                }

                sums[size_t(row) * nb + ib] = 128 * sum;
            }
        }
#endif
    }
}

static void znq_local_scalar(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc,
        int group, bool packed, const int32_t * map, size_t bs1, size_t bs2, int index_bits, int selector_bits) {
    const int nb = n / QK_ZNQ;
    const int sbits = selector_bits ? selector_bits : (group == 4 ? 3 : 4);
    const int header = 1 + (QK_ZNQ / group) * sbits / 8;
    const int stride = 8 * (header + 4 * index_bits);
    const auto * x = (const uint8_t *) vx;
    const auto * y = (const block_q8_0 *) vy;
    const auto * y4 = (const block_q8_0x4 *) vy;
    const int8_t * values = group == 4 && sbits == 4 ?
                           (index_bits == 1 ? kvalues_znq2_sm : index_bits == 2 ? kvalues_znq3_sm :
                            index_bits == 3 ? kvalues_znq4_sm : index_bits == 4 ? kvalues_znq5_sm :
                            index_bits == 5 ? kvalues_znq6_sm : kvalues_znq7_sm) :
                           index_bits == 1 ? kvalues_znq2_s : index_bits == 2 ? (group == 4 ? kvalues_znq3_s : kvalues_znq2_l) :
                           index_bits == 3 ? (group == 4 ? kvalues_znq4_s : kvalues_znq3_l) :
                           index_bits == 4 ? (group == 4 ? kvalues_znq5_s : kvalues_znq4_l) :
                           index_bits == 5 ? (group == 16 ? kvalues_znq5_m : group == 8 ? kvalues_znq5_l : kvalues_znq6_s) :
                           index_bits == 6 ? (group == 16 ? kvalues_znq6_m : group == 8 ? kvalues_znq6_l : kvalues_znq7_s) :
                           (group == 16 ? kvalues_znq7_m : kvalues_znq7_l);

    for (int row = 0; row < nr; ++row) {
        for (int col = 0; col < nc; ++col) {
            float acc = 0;

            for (int ib = 0; ib < nb; ++ib) {
                const uint8_t * p = x + (size_t(col / 8) * nb + ib) * stride;
                const int r = col % 8;
                uint32_t selectors = 0;

                for (int b = 1; b < header; ++b) {
                    selectors |= uint32_t(p[group == 4 ? (sbits == 4 ? 8 + 4 * r + b - 1 : r * 4 + b) : b * 8 + r]) << (8 * (b - 1));
                }

                int dot = 0;

                for (int j = 0; j < QK_ZNQ; ++j) {
                    const int book = (selectors >> (sbits * (j / group))) & ((1 << sbits) - 1);
                    int code;
                    if (index_bits == 1) {
                        code = (znq_local_load32(p + 8 * header + 4 * (j / 4)) >> (4 * r + j % 4)) & 1;
                    } else if (index_bits == 2) {
                        code = (p[(header + j / 4) * 8 + r] >> (2 * (j % 4))) & 3;
                    } else if (index_bits == 4) {
                        code = (p[8 * header + 16 * (j / 4) + 2 * r + (j % 4) / 2] >> (4 * (j % 2))) & 15;
                    } else if (index_bits == 7) {
                        const uint8_t * codes = p + 8 * header + 28 * r;
                        const int bit = 7 * j;
                        code = codes[bit / 8] >> (bit % 8);
                        if (bit % 8 + 7 > 8) {
                            code |= unsigned(codes[bit / 8 + 1]) << (8 - bit % 8);
                        }

                        code &= 127;
                    } else if (index_bits == 6) {
                        const uint8_t * quad = p + 8 * header + 24 * (j / 4);
                        code = (quad[2 * r + (j % 4) / 2] >> (4 * (j % 2))) & 15;
                        code |= ((znq_local_load32(quad + 16) >> (4 * r + j % 4)) & 1) << 4;
                        code |= ((znq_local_load32(quad + 20) >> (4 * r + j % 4)) & 1) << 5;
                    } else if (index_bits == 5) {
                        const uint8_t * quad = p + 8 * header + 20 * (j / 4);
                        code = (quad[2 * r + (j % 4) / 2] >> (4 * (j % 2))) & 15;
                        code |= ((znq_local_load32(quad + 16) >> (4 * r + j % 4)) & 1) << 4;
                    } else {
                        code = 0;

                        for (int b = 0; b < 3; ++b) {
                            code |= ((znq_local_load32(p + 8 * header + 12 * (j / 4) + 4 * b) >> (4 * r + j % 4)) & 1) << b;
                        }
                    }

                    const int a = packed ? y4[size_t(row / 4) * nb + ib].qs[(j / 8) * 32 + (row % 4) * 8 + j % 8] : y[size_t(row) * nb + ib].qs[j];
                    dot += values[(1 << index_bits) * book + code] * a;
                }

                const float ad = GGML_CPU_FP16_TO_FP32(packed ? y4[size_t(row / 4) * nb + ib].d[row % 4] : y[size_t(row) * nb + ib].d);
                acc += dot * znq_local_scale(p[group == 4 && sbits == 3 ? r * 4 : r]) * ad;
            }

            znq_local_dst(s, bs, map, bs1, bs2, row)[col] = acc;
        }
    }
}

void ggml_gemm_znq_panel_generic(const ggml_znq_gemm_panel * panel, const void * activations,
        const int32_t * sums, int sum_stride, int count, bool accumulate, int width,
        float * out0, float * out1, float * out2, float * out3) {
    GGML_ASSERT(width >= 8 && width <= 32 && width % 8 == 0);

    const auto * a = (const block_q8_0x4 *) activations;
    float * out[4] = {out0, out1, out2, out3};

    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < width; ++col) {
            float acc = accumulate ? out[row][col] : 0;

            for (int ib = 0; ib < count; ++ib) {
                int dot = -sums[row * sum_stride + ib];

                for (int j = 0; j < QK_ZNQ; ++j) {
                    dot += panel[ib].weights[col / 16][j / 4][4 * (col % 16) + j % 4] *
                        a[ib].qs[(j / 8) * 32 + row * 8 + j % 8];
                }

                const float d = panel[ib].scale[col / 16][col % 16] * GGML_CPU_FP16_TO_FP32(a[ib].d[row]);
                acc += dot * d;
            }

            out[row][col] = acc;
        }
    }
}

void ggml_gemv_znq_local_generic(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc, int group, const int32_t * prepared_sums, int index_bits, int selector_bits) {
    GGML_ASSERT(n % QK_ZNQ == 0 && nc % 8 == 0 && (group == 4 || group == 8 || (group == 16 && index_bits >= 5)) && (index_bits >= 1 && index_bits <= 7) && (index_bits != 1 || group == 4) && (index_bits != 7 || group != 4));
    GGML_UNUSED(prepared_sums);

    znq_local_scalar(n, s, bs, vx, vy, nr, nc, group, false, nullptr, 0, 0, index_bits, selector_bits);
}

void ggml_gemm_znq_local_generic(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc,
        int group, const int32_t * map, size_t bs1, size_t bs2, const int32_t * prepared_sums, int index_bits, int selector_bits) {
    GGML_ASSERT(n % QK_ZNQ == 0 && nc % 8 == 0 && nr % 4 == 0 && (group == 4 || group == 8 || (group == 16 && index_bits >= 5)) && (index_bits >= 1 && index_bits <= 7) && (index_bits != 1 || group == 4) && (index_bits != 7 || group != 4));
    GGML_UNUSED(prepared_sums);

    znq_local_scalar(n, s, bs, vx, vy, nr, nc, group, true, map, bs1, bs2, index_bits, selector_bits);
}

} // extern "C"

static block_q8_0x4 make_block_q8_0x4(block_q8_0 * in, unsigned int blck_size_interleave) {
    block_q8_0x4 out;

    for (int i = 0; i < 4; i++) {
        out.d[i] = in[i].d;
    }

    const int end = QK8_0 * 4 / blck_size_interleave;
    for (int i = 0; i < end; ++i) {
        int src_id     = i % 4;
        int src_offset = (i / 4) * blck_size_interleave;
        int dst_offset = i * blck_size_interleave;
        memcpy(&out.qs[dst_offset], &in[src_id].qs[src_offset], blck_size_interleave);
    }
    return out;
}

static block_q1_0x4 make_block_q1_0x4(block_q1_0 * in, unsigned int blck_size_interleave) {
    block_q1_0x4 out;

    for (int i = 0; i < 4; i++) {
        out.d[i] = in[i].d;
    }

    GGML_ASSERT(blck_size_interleave == 4 || blck_size_interleave == 8);

    if (blck_size_interleave == 4) {
        for (int k = 0; k < QK1_0 / QK8_0; ++k) {
            for (int tile = 0; tile < QK8_0 / 4; ++tile) {
                uint8_t packed_lo = 0;
                uint8_t packed_hi = 0;

                const int weight_base = k * QK8_0 + tile * 4;
                for (int pos = 0; pos < 4; ++pos) {
                    const int weight_idx = weight_base + pos;
                    const int byte_idx   = weight_idx / 8;
                    const int bit_idx    = weight_idx % 8;

                    packed_lo |= ((in[0].qs[byte_idx] >> bit_idx) & 1u) << pos;
                    packed_lo |= ((in[1].qs[byte_idx] >> bit_idx) & 1u) << (4 + pos);
                    packed_hi |= ((in[2].qs[byte_idx] >> bit_idx) & 1u) << pos;
                    packed_hi |= ((in[3].qs[byte_idx] >> bit_idx) & 1u) << (4 + pos);
                }

                out.qs[k * 16 + 2 * tile + 0] = packed_lo;
                out.qs[k * 16 + 2 * tile + 1] = packed_hi;
            }
        }
        return out;
    }

    for (int byte_idx = 0; byte_idx < QK1_0 / 8; ++byte_idx) {
        out.qs[byte_idx * 4 + 0] = in[0].qs[byte_idx];
        out.qs[byte_idx * 4 + 1] = in[1].qs[byte_idx];
        out.qs[byte_idx * 4 + 2] = in[2].qs[byte_idx];
        out.qs[byte_idx * 4 + 3] = in[3].qs[byte_idx];
    }

    return out;
}

static block_q4_0x4 make_block_q4_0x4(block_q4_0 * in, int blck_size_interleave) {
    block_q4_0x4 out;

    for (int i = 0; i < 4; i++) {
        out.d[i] = in[i].d;
    }

    const int end = QK4_0 * 2 / blck_size_interleave;

    if (blck_size_interleave == 8) {
        const uint64_t xor_mask = 0x8888888888888888ULL;
        for (int i = 0; i < end; ++i) {
            int src_id = i % 4;
            int src_offset = (i / 4) * blck_size_interleave;
            int dst_offset = i * blck_size_interleave;

            uint64_t elems;
            // Using memcpy to avoid unaligned memory accesses
            memcpy(&elems, &in[src_id].qs[src_offset], sizeof(uint64_t));
            elems ^= xor_mask;
            memcpy(&out.qs[dst_offset], &elems, sizeof(uint64_t));
        }
    } else if (blck_size_interleave == 4) {
        const uint32_t xor_mask = 0x88888888;
        for (int i = 0; i < end; ++i) {
            int src_id = i % 4;
            int src_offset = (i / 4) * blck_size_interleave;
            int dst_offset = i * blck_size_interleave;

            uint32_t elems;
            memcpy(&elems, &in[src_id].qs[src_offset], sizeof(uint32_t));
            elems ^= xor_mask;
            memcpy(&out.qs[dst_offset], &elems, sizeof(uint32_t));
        }
    } else {
        GGML_ASSERT(false);
    }

    return out;
}

// interleave 8 block_q4_0s in blocks of blck_size_interleave
// returns an interleaved block_q4_0x8
// in the interleaved block_q4_0x8, place deltas for 8 block_q4_0 blocks
// first, then interleave quants from 8 block_q4_0s in blocks of blck_size_interleave
static block_q4_0x8 make_block_q4_0x8(block_q4_0 * in, unsigned int blck_size_interleave) {
    block_q4_0x8 out;

    for (int i = 0; i < 8; i++) {
        out.d[i] = in[i].d;
    }

    const int end = QK4_0 * 4 / blck_size_interleave;
    const uint64_t xor_mask = 0x8888888888888888ULL;

    for (int i = 0; i < end; ++i) {
        int src_id = i % 8;
        int src_offset = (i / 8) * blck_size_interleave;
        int dst_offset = i * blck_size_interleave;

        uint64_t elems;
        memcpy(&elems, &in[src_id].qs[src_offset], sizeof(uint64_t));
        elems ^= xor_mask;
        memcpy(&out.qs[dst_offset], &elems, sizeof(uint64_t));
    }

    return out;
}

static block_q4_0x16 make_block_q4_0x16(block_q4_0 * in, unsigned int blck_size_interleave) {
    block_q4_0x16 out;

    for (int i = 0; i < 16; i++) {
        out.d[i] = in[i].d;
    }

    const int end = QK4_0 * 8 / blck_size_interleave;

    if (blck_size_interleave == 1) {
        const uint8_t xor_mask = 0x88;
        for (int i = 0; i < end; ++i) {
            int src_id = i % 16;
            int src_offset = i / 16;
            int dst_offset = i;

            out.qs[dst_offset] = in[src_id].qs[src_offset] ^ xor_mask;
        }
    } else {
        GGML_ASSERT(false);
    }

    return out;
}

static block_q4_Kx8 make_block_q4_Kx8(block_q4_K * in, unsigned int blck_size_interleave) {
    block_q4_Kx8 out;
    //Delta(scale) and dmin values of the eight Q4_K structures are copied onto the output interleaved structure
    for (int i = 0; i < 8; i++) {
        out.d[i] = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d;
    }

    for (int i = 0; i < 8; i++) {
        out.dmin[i] = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin;
    }

    const int end = QK_K * 4 / blck_size_interleave;

    // Interleave Q4_K quants by taking 8 bytes at a time
    for (int i = 0; i < end; ++i) {
        int src_id = i % 8;
        int src_offset = (i / 8) * blck_size_interleave;
        int dst_offset = i * blck_size_interleave;

        // buffer large enough for the max interleave block size (8 bytes)
        uint64_t elems;
        memcpy(&elems, &in[src_id].qs[src_offset], blck_size_interleave);
        memcpy(&out.qs[dst_offset], &elems, blck_size_interleave);
    }

    // The below logic is designed so as to unpack and rearrange scales and mins values in Q4_K
    // Currently the Q4_K structure has 8 scales and 8 mins packed in 12 bytes ( 6 bits for each value)
    // The output Q4_Kx8 structure has 96 bytes
    // Every 12 byte is packed such that it contains scales and mins for corresponding sub blocks from Q4_K structure
    // For eg - First 12 bytes contains 8 scales and 8 mins - each of first sub block from different Q4_K structures
    uint8_t s[8], m[8];

    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 8; j++) {
            s[j] = in[j].scales[i] & 63;
            m[j] = in[j].scales[i + 4] & 63;
        }

        out.scales[i * 12]      = (s[0] & 63) + ((s[4] & 48) << 2);
        out.scales[i * 12 + 1]  = (s[1] & 63) + ((s[5] & 48) << 2);
        out.scales[i * 12 + 2]  = (s[2] & 63) + ((s[6] & 48) << 2);
        out.scales[i * 12 + 3]  = (s[3] & 63) + ((s[7] & 48) << 2);
        out.scales[i * 12 + 4]  = (m[0] & 63) + ((m[4] & 48) << 2);
        out.scales[i * 12 + 5]  = (m[1] & 63) + ((m[5] & 48) << 2);
        out.scales[i * 12 + 6]  = (m[2] & 63) + ((m[6] & 48) << 2);
        out.scales[i * 12 + 7]  = (m[3] & 63) + ((m[7] & 48) << 2);
        out.scales[i * 12 + 8]  = (s[4] & 15) + ((m[4] & 15) << 4);
        out.scales[i * 12 + 9]  = (s[5] & 15) + ((m[5] & 15) << 4);
        out.scales[i * 12 + 10] = (s[6] & 15) + ((m[6] & 15) << 4);
        out.scales[i * 12 + 11] = (s[7] & 15) + ((m[7] & 15) << 4);

    }

    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 8; j++) {
            s[j] = ((in[j].scales[i] & 192) >> 2) | (in[j].scales[i+8] & 15);
            m[j] = ((in[j].scales[i + 4] & 192) >> 2) | ((in[j].scales[i+8] & 240) >> 4);
        }

        out.scales[i * 12 + 48] = (s[0] & 63) + ((s[4] & 48) << 2);
        out.scales[i * 12 + 49] = (s[1] & 63) + ((s[5] & 48) << 2);
        out.scales[i * 12 + 50] = (s[2] & 63) + ((s[6] & 48) << 2);
        out.scales[i * 12 + 51] = (s[3] & 63) + ((s[7] & 48) << 2);
        out.scales[i * 12 + 52] = (m[0] & 63) + ((m[4] & 48) << 2);
        out.scales[i * 12 + 53] = (m[1] & 63) + ((m[5] & 48) << 2);
        out.scales[i * 12 + 54] = (m[2] & 63) + ((m[6] & 48) << 2);
        out.scales[i * 12 + 55] = (m[3] & 63) + ((m[7] & 48) << 2);
        out.scales[i * 12 + 56] = (s[4] & 15) + ((m[4] & 15) << 4);
        out.scales[i * 12 + 57] = (s[5] & 15) + ((m[5] & 15) << 4);
        out.scales[i * 12 + 58] = (s[6] & 15) + ((m[6] & 15) << 4);
        out.scales[i * 12 + 59] = (s[7] & 15) + ((m[7] & 15) << 4);

    }

    return out;
}

static block_q4_Kx16 make_block_q4_Kx16(block_q4_K * in, unsigned int blck_size_interleave) {
    block_q4_Kx16 out;
    //Delta(scale) and dmin values of the 16 Q4_K structures are copied onto the output interleaved structure
    for (int i = 0; i < 16; i++) {
        out.d[i] = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d;
    }

    for (int i = 0; i < 16; i++) {
        out.dmin[i] = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin;
    }

    const int end = QK_K * 8 / blck_size_interleave;

    if (blck_size_interleave == 1) {
        for (int i = 0; i < end; ++i) {
            int src_id = i % 16;
            int src_offset = i / 16;
            int dst_offset = i;

            out.qs[dst_offset] = in[src_id].qs[src_offset];
        }

        // RVV repacking.
        //
        // Extract sums and mins for all 8 sub-blocks for each block of Q4_K.
        uint8_t s[128], m[128];
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 16; j++) {
                s[i * 16 + j] = in[j].scales[i] & 63;
                m[i * 16 + j] = in[j].scales[i + 4] & 63;
            }
        }
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 16; j++) {
                s[64 + i * 16 + j] = ((in[j].scales[i] & 192) >> 2) | (in[j].scales[i+8] & 15);
                m[64 + i * 16 + j] = ((in[j].scales[i + 4] & 192) >> 2) | ((in[j].scales[i+8] & 240) >> 4);
            }
        }

        for (int i = 0; i < 128; i++) {
            out.scales[i] = (s[i] & 15) | ((m[i] & 15) << 4);
        }
        for (int i = 0; i < 64; i++) {
            out.scales[128 + i] = ((s[i] & 48) >> 4) | ((m[i] & 48) >> 2) | (s[64 + i] & 48) | ((m[64 + i] & 48) << 2);
        }
    } else {
        GGML_ASSERT(false);
    }

    return out;
}

static block_q2_Kx8 make_block_q2_Kx8(block_q2_K * in, unsigned int blck_size_interleave) {
    block_q2_Kx8 out;

    // Delta(scale) and dmin values of the eight Q2_K structures are copied onto the output interleaved structure
    for (int i = 0; i < 8; i++) {
        out.d[i] = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d;
    }

    for (int i = 0; i < 8; i++) {
        out.dmin[i] = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin;
    }

    const int end = QK_K * 2 / blck_size_interleave;

    // Interleave Q2_K quants by taking 8 bytes at a time
    for (int i = 0; i < end; ++i) {
        int src_id = i % 8;
        int src_offset = (i / 8) * blck_size_interleave;
        int dst_offset = i * blck_size_interleave;

        uint64_t elems;
        memcpy(&elems, &in[src_id].qs[src_offset], sizeof(uint64_t));
        memcpy(&out.qs[dst_offset], &elems, sizeof(uint64_t));
    }

    // The below logic is designed so as to unpack and rearrange scales and mins values in Q2_K
    // Currently the Q2_K structure has 16 scales and 16 mins packed in 16 bytes ( 4 bits for each value)
    // The output Q2_Kx8 structure has 128 bytes for storing scales and mins
    // Every 16 byte is packed such that it contains scales and mins for corresponding sub blocks from Q2_K structure
    // For eg - First 16 bytes contains 16 scales and 16 mins - each of first and second sub blocks from different Q2_K structures

    for (int i = 0; i < 128; i++) {
        // Index for selecting which q2k super block
        int src1 = (i % 16) / 2;
        // Index for selecting scale
        int src2 = ((i / 16) * 2) + (i % 2);

        out.scales[i] = in[src1].scales[src2];
    }
    return out;
}

static block_q5_Kx8 make_block_q5_Kx8(block_q5_K * in, unsigned int blck_size_interleave) {
    block_q5_Kx8 out;
    //Delta(scale) and dmin values of the eight Q5_K structures are copied onto the output interleaved structure
    for (int i = 0; i < 8; i++) {
        out.d[i] = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d;
    }

    for (int i = 0; i < 8; i++) {
        out.dmin[i] = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin;
    }

    const int end = QK_K * 4 / blck_size_interleave;

    // Interleave Q5_K quants by taking blck_size_interleave bytes at a time
    for (int i = 0; i < end; ++i) {
        int src_id     = i % 8;
        int src_offset = (i / 8) * blck_size_interleave;
        int dst_offset = i * blck_size_interleave;

        memcpy(&out.qs[dst_offset], &in[src_id].qs[src_offset], blck_size_interleave);
    }

    // Repeat for high bits with the same chunk size, since
    // the high bits are interleaved in Q5_K and the index is
    // qh_idx = (qs_idx % 32);
    // qh_val = qh[qh_idx] >> (qs_idx / 32);
    for (int i = 0; i < end / 4; ++i) {
        int src_id     = i % 8;
        int src_offset = (i / 8) * blck_size_interleave;
        int dst_offset = i * blck_size_interleave;

        memcpy(&out.qh[dst_offset], &in[src_id].qh[src_offset], blck_size_interleave);
    }

    // The below logic is copied over from Q4_K
    // The point is to unpack all the scales and mins for each sub block every time we load 12 bytes.
    // Currently the Q5_K structure has 8 scales and 8 mins packed in 12 bytes ( 6 bits for each value)
    // The output Q5_Kx8 structure has 96 bytes
    // Every 12 byte is packed such that it contains scales and mins for corresponding sub blocks from Q5_K structure
    // For eg - First 12 bytes contains 8 scales and 8 mins - each of first sub block from different Q5_K structures
    uint8_t s[8], m[8];

    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 8; j++) {
            s[j] = in[j].scales[i] & 63;
            m[j] = in[j].scales[i + 4] & 63;
        }

        out.scales[i * 12]      = (s[0] & 63) + ((s[4] & 48) << 2);
        out.scales[i * 12 + 1]  = (s[1] & 63) + ((s[5] & 48) << 2);
        out.scales[i * 12 + 2]  = (s[2] & 63) + ((s[6] & 48) << 2);
        out.scales[i * 12 + 3]  = (s[3] & 63) + ((s[7] & 48) << 2);
        out.scales[i * 12 + 4]  = (m[0] & 63) + ((m[4] & 48) << 2);
        out.scales[i * 12 + 5]  = (m[1] & 63) + ((m[5] & 48) << 2);
        out.scales[i * 12 + 6]  = (m[2] & 63) + ((m[6] & 48) << 2);
        out.scales[i * 12 + 7]  = (m[3] & 63) + ((m[7] & 48) << 2);
        out.scales[i * 12 + 8]  = (s[4] & 15) + ((m[4] & 15) << 4);
        out.scales[i * 12 + 9]  = (s[5] & 15) + ((m[5] & 15) << 4);
        out.scales[i * 12 + 10] = (s[6] & 15) + ((m[6] & 15) << 4);
        out.scales[i * 12 + 11] = (s[7] & 15) + ((m[7] & 15) << 4);
    }

    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 8; j++) {
            s[j] = ((in[j].scales[i] & 192) >> 2) | (in[j].scales[i + 8] & 15);
            m[j] = ((in[j].scales[i + 4] & 192) >> 2) | ((in[j].scales[i + 8] & 240) >> 4);
        }

        out.scales[i * 12 + 48] = (s[0] & 63) + ((s[4] & 48) << 2);
        out.scales[i * 12 + 49] = (s[1] & 63) + ((s[5] & 48) << 2);
        out.scales[i * 12 + 50] = (s[2] & 63) + ((s[6] & 48) << 2);
        out.scales[i * 12 + 51] = (s[3] & 63) + ((s[7] & 48) << 2);
        out.scales[i * 12 + 52] = (m[0] & 63) + ((m[4] & 48) << 2);
        out.scales[i * 12 + 53] = (m[1] & 63) + ((m[5] & 48) << 2);
        out.scales[i * 12 + 54] = (m[2] & 63) + ((m[6] & 48) << 2);
        out.scales[i * 12 + 55] = (m[3] & 63) + ((m[7] & 48) << 2);
        out.scales[i * 12 + 56] = (s[4] & 15) + ((m[4] & 15) << 4);
        out.scales[i * 12 + 57] = (s[5] & 15) + ((m[5] & 15) << 4);
        out.scales[i * 12 + 58] = (s[6] & 15) + ((m[6] & 15) << 4);
        out.scales[i * 12 + 59] = (s[7] & 15) + ((m[7] & 15) << 4);
    }

    return out;
}

static block_q6_Kx8 make_block_q6_Kx8(block_q6_K * in, unsigned int blck_size_interleave) {
    block_q6_Kx8  out;
    constexpr int n_blocks = 8;  // Kx8
    for (int i = 0; i < n_blocks; i++) {
        out.d[i] = in[i].d;
    }

    const int end_ls = QK_K * 4 / blck_size_interleave;
    // Interleave Q6_K quants by taking blck_size_interleave bytes at a time
    for (int i = 0; i < end_ls; ++i) {
        int src_id     = i % n_blocks;
        int src_offset = (i / n_blocks) * blck_size_interleave;
        int dst_offset = i * blck_size_interleave;

        uint64_t elem_ls;
        memcpy(&elem_ls, &in[src_id].ql[src_offset], blck_size_interleave);
        memcpy(&out.ql[dst_offset], &elem_ls, blck_size_interleave);
    }

    // Interleave high bits using same chunk size as low bits
    const int end_hs = end_ls / 2;
    for (int i = 0; i < end_hs; ++i) {
        int src_id     = i % n_blocks;
        int src_offset = (i / n_blocks) * blck_size_interleave;
        int dst_offset = i * blck_size_interleave;

        uint64_t elem_hs;
        memcpy(&elem_hs, &in[src_id].qh[src_offset], blck_size_interleave);
        memcpy(&out.qh[dst_offset], &elem_hs, blck_size_interleave);
    }

    // The below logic is designed so as to unpack and rearrange scales in Q6_K
    // The output Q6_Kx8 structure interleaves the 8 bit scales in the same fashion as the quants
    // Q6_K structure has an 8-bit scale per 16 elements -> 16 scales
    // scales: [0 bl0 0 bl1 ... 0 bl7][1 bl0 ... 1 bl7] ... [15 bl0 ... 15 bl7]  (bl = block)
    constexpr int n_scales = QK_K / 16;

    for (int i = 0; i < n_blocks; i++) {
        for (int j = 0; j < n_scales; j++) {
            out.scales[j * n_blocks + i] = in[i].scales[j];
        }
    }

    return out;
}

static block_q2_Kx16 make_block_q2_Kx16(const block_q2_K * in, unsigned int blck_size_interleave) {
    block_q2_Kx16 out;
    constexpr int N_COLS = 16;

    // 1. Copy Super-Scales (d) and Super-Mins (dmin)
    for (int i = 0; i < N_COLS; i++) {
        out.d[i]    = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d;
        out.dmin[i] = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin;
    }

    // 2. Interleave Q2_K Data
    const int bytes_per_col = 64;
    const int total_bytes = N_COLS * bytes_per_col;
    const int end = total_bytes / blck_size_interleave;

    for (int i = 0; i < end; ++i) {
        int src_col_id = i % N_COLS;
        int src_offset = (i / N_COLS) * blck_size_interleave;
        int dst_offset = i * blck_size_interleave;
        memcpy(&out.qs[dst_offset], &in[src_col_id].qs[src_offset], blck_size_interleave);
    }

    // 3. Repack Scales into the Optimized "Sequential-Parallel" Layout
    int out_idx = 0;

    // Arrays define the sub-block order for each group
    const int even_low_sbs[]  = {0, 2, 4, 6};
    const int odd_low_sbs[]   = {1, 3, 5, 7};
    const int even_high_sbs[] = {8, 10, 12, 14};
    const int odd_high_sbs[]  = {9, 11, 13, 15};

    // Pack Group 1: Even-Low
    for (int sb : even_low_sbs) {
        for (int col = 0; col < N_COLS; col++) {
            out.scales[out_idx++] = in[col].scales[sb];
        }
    }

    // Pack Group 2: Odd-Low
    for (int sb : odd_low_sbs) {
        for (int col = 0; col < N_COLS; col++) {
            out.scales[out_idx++] = in[col].scales[sb];
        }
    }

    // Pack Group 3: Even-High
    for (int sb : even_high_sbs) {
        for (int col = 0; col < N_COLS; col++) {
            out.scales[out_idx++] = in[col].scales[sb];
        }
    }

    // Pack Group 4: Odd-High
    for (int sb : odd_high_sbs) {
        for (int col = 0; col < N_COLS; col++) {
            out.scales[out_idx++] = in[col].scales[sb];
        }
    }

    return out;
}

template <int nrows_interleaved, typename block_t, typename block_xN_t, typename make_fn_t>
static void repack_interleaved_bl_parallel(
        const block_t * src,
        block_xN_t * dst,
        int64_t nrow,
        int64_t nblocks,
        size_t data_size,
        int interleave_block,
        make_fn_t make_block) {
    GGML_ASSERT(nrow % nrows_interleaved == 0);

    const int64_t n_groups = nrow / nrows_interleaved;
    if (n_groups == 0) {
        return;
    }

    constexpr size_t min_bytes_per_thread = 16ull * 1024 * 1024;

    size_t n_threads = std::thread::hardware_concurrency();
    if (n_threads == 0) {
        n_threads = 1;
    }

    const size_t max_threads_by_work = std::max<size_t>(1, (data_size + min_bytes_per_thread - 1) / min_bytes_per_thread);
    n_threads = std::min(n_threads, (size_t) n_groups);
    n_threads = std::min(n_threads, max_threads_by_work);

    auto run_range = [&](size_t tid) {
        const int64_t begin = n_groups * (int64_t) tid       / (int64_t) n_threads;
        const int64_t end   = n_groups * (int64_t) (tid + 1) / (int64_t) n_threads;

        const bool in_place = ((const void *) src == (const void *) dst);
        std::vector<block_t> row_buf;
        if (in_place) {
            row_buf.resize((size_t) (nrows_interleaved * nblocks));
        }

        block_t tmp[nrows_interleaved];
        for (int64_t g = begin; g < end; ++g) {
            const block_t * src_g = src + g * nrows_interleaved * nblocks;
            block_xN_t * dst_g = dst + g * nblocks;
            if (in_place) {
                memcpy(row_buf.data(), src_g, (size_t) (nrows_interleaved * nblocks) * sizeof(block_t));
                src_g = row_buf.data();
            }

            for (int64_t x = 0; x < nblocks; ++x) {
                for (int i = 0; i < nrows_interleaved; ++i) {
                    tmp[i] = src_g[x + (int64_t) i * nblocks];
                }
                dst_g[x] = make_block(tmp, interleave_block);
            }
        }
    };

    std::vector<std::thread> workers;
    workers.reserve(n_threads > 0 ? n_threads - 1 : 0);
    for (size_t tid = 1; tid < n_threads; ++tid) {
        workers.emplace_back(run_range, tid);
    }
    run_range(0);
    for (auto & worker : workers) {
        worker.join();
    }
}

static int repack_q4_0_to_q4_0_4_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q4_0);
    GGML_ASSERT(interleave_block == 4 || interleave_block == 8);
    constexpr int nrows_interleaved = 4;

    block_q4_0x4 * dst = (block_q4_0x4 *)t->data;
    const block_q4_0 * src = (const block_q4_0 *)data;
    int nrow = ggml_nrows(t);
    int nblocks = t->ne[0] / QK4_0;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q4_0));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    repack_interleaved_bl_parallel<nrows_interleaved>(src, dst, nrow, nblocks, data_size, interleave_block, make_block_q4_0x4);
    return 0;
}

static int repack_q4_K_to_q4_K_8_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q4_K);
    GGML_ASSERT(interleave_block == 8 || interleave_block == 4);
    constexpr int nrows_interleaved = 8;

    block_q4_Kx8 * dst = (block_q4_Kx8*)t->data;
    const block_q4_K * src = (const block_q4_K*) data;
    int nrow = ggml_nrows(t);
    int nblocks = t->ne[0] / QK_K;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q4_K));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    repack_interleaved_bl_parallel<nrows_interleaved>(src, dst, nrow, nblocks, data_size, interleave_block, make_block_q4_Kx8);
    return 0;
}

static int repack_q4_K_to_q4_K_16_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q4_K);
    constexpr int nrows_interleaved = 16;

    block_q4_Kx16 * dst = (block_q4_Kx16*)t->data;
    const block_q4_K * src = (const block_q4_K*) data;
    int nrow = ggml_nrows(t);
    int nblocks = t->ne[0] / QK_K;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q4_K));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    repack_interleaved_bl_parallel<nrows_interleaved>(src, dst, nrow, nblocks, data_size, interleave_block, make_block_q4_Kx16);
    return 0;
}

static int repack_q2_K_to_q2_K_8_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q2_K);
    GGML_ASSERT(interleave_block == 8);
    constexpr int nrows_interleaved = 8;

    block_q2_Kx8 * dst = (block_q2_Kx8*)t->data;
    const block_q2_K * src = (const block_q2_K*) data;
    int nrow = ggml_nrows(t);
    int nblocks = t->ne[0] / QK_K;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q2_K));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    repack_interleaved_bl_parallel<nrows_interleaved>(src, dst, nrow, nblocks, data_size, interleave_block, make_block_q2_Kx8);
    return 0;
}

static int repack_q2_K_to_q2_K_16_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q2_K);
    constexpr int nrows_interleaved = 16;

    block_q2_Kx16 * dst = (block_q2_Kx16*)t->data;
    const block_q2_K * src = (const block_q2_K*) data;
    int nrow = ggml_nrows(t);
    int nblocks = t->ne[0] / QK_K;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q2_K));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    repack_interleaved_bl_parallel<nrows_interleaved>(src, dst, nrow, nblocks, data_size, interleave_block, make_block_q2_Kx16);
    return 0;
}

static int repack_q4_0_to_q4_0_16_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q4_0);
    constexpr int nrows_interleaved = 16;

    block_q4_0x16 * dst = (block_q4_0x16*)t->data;
    const block_q4_0 * src = (const block_q4_0*) data;
    int nrow = ggml_nrows(t);
    int nblocks = t->ne[0] / QK4_0;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q4_0));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    repack_interleaved_bl_parallel<nrows_interleaved>(src, dst, nrow, nblocks, data_size, interleave_block, make_block_q4_0x16);
    return 0;
}

static int repack_q5_K_to_q5_K_8_bl(struct ggml_tensor *       t,
                                    int                        interleave_block,
                                    const void * GGML_RESTRICT data,
                                    size_t                     data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q5_K);
    GGML_ASSERT(interleave_block == 4 || interleave_block == 8);
    constexpr int nrows_interleaved = 8;

    block_q5_Kx8 *     dst = (block_q5_Kx8 *) t->data;
    const block_q5_K * src = (const block_q5_K *) data;
    int                nrow    = ggml_nrows(t);
    int                nblocks = t->ne[0] / QK_K;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q5_K));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    repack_interleaved_bl_parallel<nrows_interleaved>(src, dst, nrow, nblocks, data_size, interleave_block, make_block_q5_Kx8);
    return 0;
}

static int repack_q6_K_to_q6_K_8_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q6_K);
    GGML_ASSERT(interleave_block == 4 || interleave_block == 8);
    constexpr int nrows_interleaved = 8;

    block_q6_Kx8 * dst = (block_q6_Kx8 *)t->data;
    const block_q6_K * src = (const block_q6_K *) data;
    int nrow = ggml_nrows(t);
    int nblocks = t->ne[0] / QK_K;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q6_K));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    repack_interleaved_bl_parallel<nrows_interleaved>(src, dst, nrow, nblocks, data_size, interleave_block, make_block_q6_Kx8);
    return 0;
}

static int repack_q4_0_to_q4_0_8_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q4_0);
    GGML_ASSERT(interleave_block == 8);
    constexpr int nrows_interleaved = 8;

    block_q4_0x8 * dst = (block_q4_0x8*)t->data;
    const block_q4_0 * src = (const block_q4_0*) data;
    int nrow = ggml_nrows(t);
    int nblocks = t->ne[0] / QK4_0;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q4_0));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    repack_interleaved_bl_parallel<nrows_interleaved>(src, dst, nrow, nblocks, data_size, interleave_block, make_block_q4_0x8);
    return 0;
}

static int repack_q8_0_to_q8_0_4_bl(struct ggml_tensor *       t,
                                    int                        interleave_block,
                                    const void * GGML_RESTRICT data,
                                    size_t                     data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q8_0);
    GGML_ASSERT(interleave_block == 4 || interleave_block == 8);
    constexpr int nrows_interleaved = 4;

    block_q8_0x4 *     dst = (block_q8_0x4 *) t->data;
    const block_q8_0 * src = (const block_q8_0 *) data;
    int                nrow    = ggml_nrows(t);
    int                nblocks = t->ne[0] / QK8_0;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q8_0));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    repack_interleaved_bl_parallel<nrows_interleaved>(src, dst, nrow, nblocks, data_size, interleave_block, make_block_q8_0x4);
    return 0;
}

static int repack_q1_0_to_q1_0_4_bl(struct ggml_tensor *       t,
                                    int                        interleave_block,
                                    const void * GGML_RESTRICT data,
                                    size_t                     data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q1_0);
    GGML_ASSERT(interleave_block == 4 || interleave_block == 8);
    constexpr int nrows_interleaved = 4;

    block_q1_0x4 *     dst = (block_q1_0x4 *) t->data;
    const block_q1_0 * src = (const block_q1_0 *) data;
    int                nrow    = ggml_nrows(t);
    int                nblocks = t->ne[0] / QK1_0;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q1_0));

    if (t->ne[1] % nrows_interleaved != 0) {
        return -1;
    }

    repack_interleaved_bl_parallel<nrows_interleaved>(src, dst, nrow, nblocks, data_size, interleave_block, make_block_q1_0x4);
    return 0;
}

static block_q8_0x16 make_block_q8_0x16(block_q8_0 * in, unsigned int blck_size_interleave) {
    block_q8_0x16 out;

    for (int i = 0; i < 16; i++) {
        out.d[i] = in[i].d;
    }

    const int end = QK8_0 * 16 / blck_size_interleave;

    if (blck_size_interleave == 1) {
        for (int i = 0; i < end; ++i) {
            int src_id     = i % 16;
            int src_offset = i / 16;
            int dst_offset = i;
            out.qs[dst_offset] = in[src_id].qs[src_offset];
        }
    } else {
        GGML_ASSERT(false);
    }

    return out;
}

static int repack_q8_0_to_q8_0_16_bl(struct ggml_tensor *       t,
                                    int                        interleave_block,
                                    const void * GGML_RESTRICT data,
                                    size_t                     data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q8_0);
    constexpr int nrows_interleaved = 16;

    block_q8_0x16 *    dst = (block_q8_0x16 *) t->data;
    const block_q8_0 * src = (const block_q8_0 *) data;
    int                nrow    = ggml_nrows(t);
    int                nblocks = t->ne[0] / QK8_0;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q8_0));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    repack_interleaved_bl_parallel<nrows_interleaved>(src, dst, nrow, nblocks, data_size, interleave_block, make_block_q8_0x16);
    return 0;
}

static block_iq4_nlx4 make_block_iq4_nlx4(block_iq4_nl * in, unsigned int blck_size_interleave) {
    block_iq4_nlx4 out;

    for (int i = 0; i < 4; i++) {
        out.d[i] = in[i].d;
    }

    const int end = QK4_NL * 2 / blck_size_interleave;

    if (blck_size_interleave == 4) {
        for (int i = 0; i < end; ++i) {
            int src_id = i % 4;
            int src_offset = (i / 4) * blck_size_interleave;
            int dst_offset = i * blck_size_interleave;

            memcpy(&out.qs[dst_offset], &in[src_id].qs[src_offset], sizeof(uint32_t));
        }
    } else {
        GGML_ASSERT(false);
    }

    return out;
}

static int repack_iq4_nl_to_iq4_nl_4_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_IQ4_NL);
    GGML_ASSERT(interleave_block == 4);

    const block_iq4_nl   * src = (const block_iq4_nl   *)data;
          block_iq4_nlx4 * dst = (      block_iq4_nlx4 *)t->data;

    int nrow = ggml_nrows(t);
    constexpr int nrows_interleaved = 4;
    int nblocks = t->ne[0] / QK4_NL;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_iq4_nl));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    repack_interleaved_bl_parallel<nrows_interleaved>(src, dst, nrow, nblocks, data_size, interleave_block, make_block_iq4_nlx4);
    return 0;
}

static block_iq4_nlx8 make_block_iq4_nlx8(block_iq4_nl * in, unsigned int blck_size_interleave) {
    block_iq4_nlx8 out;

    for (int i = 0; i < 8; i++) {
        out.d[i] = in[i].d;
    }

    const int end = QK4_NL * 4 / blck_size_interleave;

    if (blck_size_interleave == 8) {
        for (int i = 0; i < end; ++i) {
            int src_id = i % 8;
            int src_offset = (i / 8) * blck_size_interleave;
            int dst_offset = i * blck_size_interleave;

            memcpy(&out.qs[dst_offset], &in[src_id].qs[src_offset], sizeof(uint64_t));
        }
    } else {
        GGML_ASSERT(false);
    }

    return out;
}

static int repack_iq4_nl_to_iq4_nl_8_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_IQ4_NL);
    GGML_ASSERT(interleave_block == 8);

    const block_iq4_nl   * src = (const block_iq4_nl   *)data;
          block_iq4_nlx8 * dst = (      block_iq4_nlx8 *)t->data;

    int nrow = ggml_nrows(t);
    constexpr int nrows_interleaved = 8;
    int nblocks = t->ne[0] / QK4_NL;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_iq4_nl));

    if (t->ne[1] % nrows_interleaved != 0) {
        return -1;
    }

    repack_interleaved_bl_parallel<nrows_interleaved>(src, dst, nrow, nblocks, data_size, interleave_block, make_block_iq4_nlx8);
    return 0;
}

template <typename block_t, typename block_x8_t>
static void repack_znq_8_bl_parallel(
        const block_t * src,
        block_x8_t * dst,
        int64_t nrow,
        int64_t nblocks,
        size_t data_size,
        block_x8_t (*make_block)(const block_t *)) {
    GGML_ASSERT(nrow % 8 == 0);

    const int64_t n_groups = nrow / 8;
    if (n_groups == 0) {
        return;
    }

    // Thread creation is cheap compared to repacking a large expert tensor, but
    // not compared to small matrices. Keep the chunks coarse enough that this
    // remains a win outside the giant-MoE case too.
    constexpr size_t min_bytes_per_thread = 16ull * 1024 * 1024;

    size_t n_threads = std::thread::hardware_concurrency();
    if (n_threads == 0) {
        n_threads = 1;
    }

    const size_t max_threads_by_work = std::max<size_t>(1, (data_size + min_bytes_per_thread - 1) / min_bytes_per_thread);
    n_threads = std::min(n_threads, (size_t) n_groups);
    n_threads = std::min(n_threads, max_threads_by_work);

    auto run_range = [&](size_t tid) {
        const int64_t begin = n_groups * (int64_t) tid       / (int64_t) n_threads;
        const int64_t end   = n_groups * (int64_t) (tid + 1) / (int64_t) n_threads;

        const bool in_place = ((const void *) src == (const void *) dst);
        std::vector<block_t> row_buf;
        if (in_place) {
            row_buf.resize((size_t) (8 * nblocks));
        }

        block_t tmp[8];
        for (int64_t g = begin; g < end; ++g) {
            const block_t * src_g = src + g * 8 * nblocks;
            block_x8_t * dst_g = dst + g * nblocks;
            if (in_place) {
                memcpy(row_buf.data(), src_g, (size_t) (8 * nblocks) * sizeof(block_t));
                src_g = row_buf.data();
            }

            for (int64_t x = 0; x < nblocks; ++x) {
                for (int r = 0; r < 8; ++r) {
                    tmp[r] = src_g[x + (int64_t) r * nblocks];
                }
                dst_g[x] = make_block(tmp);
            }
        }
    };

    std::vector<std::thread> workers;
    workers.reserve(n_threads > 0 ? n_threads - 1 : 0);
    for (size_t tid = 1; tid < n_threads; ++tid) {
        workers.emplace_back(run_range, tid);
    }
    run_range(0);
    for (auto & worker : workers) {
        worker.join();
    }
}

template <typename block_t>
static inline void repack_znq_1bit_qs_8(const block_t * in, uint8_t * out_qs) {
#if defined(__BMI2__) && defined(__x86_64__)
    constexpr uint64_t md = 0x0000000F0000000FULL;
    uint64_t p[4] = { 0, 0, 0, 0 };
    for (int r = 0; r < 8; ++r) {
        uint32_t w = 0;
        memcpy(&w, in[r].qs, sizeof(uint32_t));
        const int sh = 4 * r;
        p[0] |= _pdep_u64(w,       md) << sh;
        p[1] |= _pdep_u64(w >> 8,  md) << sh;
        p[2] |= _pdep_u64(w >> 16, md) << sh;
        p[3] |= _pdep_u64(w >> 24, md) << sh;
    }
    memcpy(out_qs, p, sizeof(p));
#else
    for (int r = 0; r < 8; ++r) {
        uint32_t w = 0;
        memcpy(&w, in[r].qs, sizeof(uint32_t));
        for (int q = 0; q < 8; ++q) {
            const uint8_t nib = (uint8_t) ((w >> (4 * q)) & 0xFU);
            out_qs[4 * q + (r >> 1)] |= (uint8_t) (nib << (4 * (r & 1)));
        }
    }
#endif
}

template <typename block_t>
static inline void repack_znq_3bit_planes_8(const block_t * in, uint32_t planes[QK_ZNQ / 4][3]);

template <typename block_t>
static inline void repack_znq_5bit_qs_8(const block_t * in, uint8_t out_qs[8][20]) {
#if defined(__BMI2__) && defined(__x86_64__)
    for (int q = 0; q < 8; ++q) {
        const int bit_off = 20 * q;
        const int byte_off = std::min(16, bit_off / 8);
        const int shift = bit_off - 8 * byte_off;
        uint32_t high = 0;
        for (int r = 0; r < 8; ++r) {
            uint32_t v = 0;
            memcpy(&v, in[r].qs + byte_off, sizeof(uint32_t));
            v >>= shift;
            const uint16_t lo16 = (uint16_t) _pext_u32(v, 0x07BDEFU);
            const uint32_t hi4  = _pext_u32(v, 0x084210U);
            memcpy(out_qs[q] + 2 * r, &lo16, sizeof(uint16_t));
            high |= hi4 << (4 * r);
        }
        memcpy(out_qs[q] + 16, &high, sizeof(high));
    }
#else
    for (int r = 0; r < 8; ++r) {
        for (int q = 0; q < 8; ++q) {
            uint32_t high = 0;
            memcpy(&high, out_qs[q] + 16, sizeof(high));
            for (int j = 0; j < 4; ++j) {
                const int bit = 5 * (4 * q + j);
                unsigned code = in[r].qs[bit / 8] >> (bit % 8);
                if (bit % 8 > 3) {
                    code |= unsigned(in[r].qs[bit / 8 + 1]) << (8 - bit % 8);
                }
                out_qs[q][2 * r + j / 2] |= (code & 15) << (4 * (j % 2));
                high |= uint32_t((code >> 4) & 1) << (4 * r + j);
            }
            memcpy(out_qs[q] + 16, &high, sizeof(high));
        }
    }
#endif
}

template <typename block_t>
static inline void repack_znq_6bit_qs_8(const block_t * in, uint8_t out_qs[8][24]) {
#if defined(__BMI2__) && defined(__x86_64__)
    for (int q = 0; q < 8; ++q) {
        const int byte_off = std::min(20, 3 * q);
        const int shift = (3 * q - byte_off) * 8;
        uint32_t high[2] = { 0, 0 };
        for (int r = 0; r < 8; ++r) {
            uint32_t v = 0;
            memcpy(&v, in[r].qs + byte_off, sizeof(uint32_t));
            v >>= shift;
            const uint16_t lo16 = (uint16_t) _pext_u32(v, 0x3CF3CFU);
            const uint32_t hi0  = _pext_u32(v, 0x410410U);
            const uint32_t hi1  = _pext_u32(v, 0x820820U);
            memcpy(out_qs[q] + 2 * r, &lo16, sizeof(uint16_t));
            high[0] |= hi0 << (4 * r);
            high[1] |= hi1 << (4 * r);
        }
        memcpy(out_qs[q] + 16, high, sizeof(high));
    }
#else
    for (int r = 0; r < 8; ++r) {
        for (int q = 0; q < 8; ++q) {
            uint32_t high[2] = { 0, 0 };
            memcpy(high, out_qs[q] + 16, sizeof(high));
            for (int j = 0; j < 4; ++j) {
                const int bit = 6 * (4 * q + j);
                unsigned code = in[r].qs[bit / 8] >> (bit % 8);
                if (bit % 8 > 2) {
                    code |= unsigned(in[r].qs[bit / 8 + 1]) << (8 - bit % 8);
                }
                out_qs[q][2 * r + j / 2] |= (code & 15) << (4 * (j % 2));
                high[0] |= uint32_t((code >> 4) & 1) << (4 * r + j);
                high[1] |= uint32_t((code >> 5) & 1) << (4 * r + j);
            }
            memcpy(out_qs[q] + 16, high, sizeof(high));
        }
    }
#endif
}

template<typename block_t, typename block_x8_t, int bits, int sbits>
static block_x8_t make_block_znq_g4x8(const block_t * in) {
    block_x8_t out = {};
    for (int r = 0; r < 8; ++r) {
        if constexpr (sbits == 4) {
            out.header[r] = in[r].d;
            memcpy(out.header + 8 + 4 * r, in[r].books, 4);
        } else {
            memcpy(out.header + 4 * r, &in[r], 4);
        }
    }
    if constexpr (bits == 1) {
        repack_znq_1bit_qs_8(in, out.qs);
    } else if constexpr (bits == 2) {
        for (int r = 0; r < 8; ++r) {
            for (int q = 0; q < 8; ++q) {
                out.qs[8 * q + r] = in[r].qs[q];
            }
        }
    } else if constexpr (bits == 3) {
        uint32_t planes[QK_ZNQ / 4][3] = {};
        repack_znq_3bit_planes_8(in, planes);
        memcpy(out.qs, planes, sizeof(planes));
    } else if constexpr (bits == 4) {
        for (int r = 0; r < 8; ++r) {
            for (int q = 0; q < 8; ++q) {
                memcpy(out.qs + 16 * q + 2 * r, in[r].qs + 2 * q, 2);
            }
        }
    } else if constexpr (bits == 5) {
        repack_znq_5bit_qs_8(in, reinterpret_cast<uint8_t (*)[20]>(out.qs));
    } else if constexpr (bits == 6) {
        repack_znq_6bit_qs_8(in, reinterpret_cast<uint8_t (*)[24]>(out.qs));
    }
    return out;
}

template<typename block_t, typename block_x8_t, int bits, int sbits>
static int repack_znq_g4x8(ggml_tensor * t, const void * data, size_t size) {
    static_assert(sizeof(block_x8_t) == 8 * sizeof(block_t), "wrong group-4 repack size");
    GGML_ASSERT(t->ne[0] % QK_ZNQ == 0 && size == ggml_nbytes(t));
    if (t->ne[1] % 8 != 0) {
        return -1;
    }
    repack_znq_8_bl_parallel((const block_t *) data, (block_x8_t *) t->data,
            ggml_nrows(t), t->ne[0] / QK_ZNQ, size, make_block_znq_g4x8<block_t, block_x8_t, bits, sbits>);
    return 0;
}

static block_znq2_mx8 make_block_znq2_mx8(const block_znq2_m * in) {
    block_znq2_mx8 out = {};

    for (int r = 0; r < 8; ++r) {
        out.d[r] = in[r].d;
        out.books[r] = in[r].books;
    }

    // Interleave four-weight groups so one qword broadcast loads all eight rows.
    for (int g = 0; g < QK_ZNQ / 4; ++g) {
        for (int r = 0; r < 8; ++r) {
            out.qs[g][r] = in[r].qs[g];
        }
    }

    return out;
}

static int repack_znq2_m_to_znq2_m_8_bl(ggml_tensor * t, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_ZNQ2_M);

    const block_znq2_m * src = (const block_znq2_m *) data;
          block_znq2_mx8 * dst = (block_znq2_mx8 *) t->data;

    const int nrow = ggml_nrows(t);
    const int nblocks = t->ne[0] / QK_ZNQ;

    GGML_ASSERT(t->ne[0] % QK_ZNQ == 0);
    GGML_ASSERT(data_size == (size_t) nrow * nblocks * sizeof(block_znq2_m));

    if (t->ne[1] % 8 != 0) {
        return -1;
    }

    repack_znq_8_bl_parallel(src, dst, nrow, nblocks, data_size, make_block_znq2_mx8);

    return 0;
}

static block_znq2_lx8 make_block_znq2_lx8(const block_znq2_l * in) {
    block_znq2_lx8 out = {};

    for (int r = 0; r < 8; ++r) {
        const uint8_t * src = (const uint8_t *) &in[r];

        for (int b = 0; b < 3; ++b) {
            out.header[b * 8 + r] = src[b];
        }

        for (int q = 0; q < 8; ++q) {
            out.qs[q][r] = in[r].qs[q];
        }
    }

    return out;
}

static int repack_znq2_l_to_znq2_l_8_bl(ggml_tensor * t, const void * data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_ZNQ2_L);

    const block_znq2_l * src = (const block_znq2_l *) data;
          block_znq2_lx8 * dst = (block_znq2_lx8 *) t->data;

    const int64_t nrow = ggml_nrows(t);
    const int64_t nblocks = t->ne[0] / QK_ZNQ;

    GGML_ASSERT(t->ne[0] % QK_ZNQ == 0);

    if (t->ne[1] % 8 != 0) {
        return -1;
    }

    GGML_ASSERT(data_size == ggml_nbytes(t));

    repack_znq_8_bl_parallel(src, dst, nrow, nblocks, data_size, make_block_znq2_lx8);

    return 0;
}

static block_znq3_sx8 make_block_znq3_sx8(const block_znq3_s * in) {
    block_znq3_sx8 out = {};

    for (int r = 0; r < 8; ++r) {
        const uint8_t * src = (const uint8_t *) &in[r];

        for (int b = 0; b < 4; ++b) {
            out.header[r * 4 + b] = src[b];
        }

        for (int q = 0; q < 8; ++q) {
            out.qs[q][r] = in[r].qs[q];
        }
    }

    return out;
}

static int repack_znq3_s_to_znq3_s_8_bl(ggml_tensor * t, const void * data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_ZNQ3_S);

    const block_znq3_s * src = (const block_znq3_s *) data;
          block_znq3_sx8 * dst = (block_znq3_sx8 *) t->data;

    const int64_t nrow = ggml_nrows(t);
    const int64_t nblocks = t->ne[0] / QK_ZNQ;

    GGML_ASSERT(t->ne[0] % QK_ZNQ == 0);

    if (t->ne[1] % 8 != 0) {
        return -1;
    }

    GGML_ASSERT(data_size == ggml_nbytes(t));

    repack_znq_8_bl_parallel(src, dst, nrow, nblocks, data_size, make_block_znq3_sx8);

    return 0;
}

static inline uint8_t znq3_m_repack_code(const uint8_t * qs, int j) {
    const int bit = 3*j;
    const int byte = bit >> 3;
    const int shift = bit & 7;
    uint16_t v = (uint16_t) qs[byte] >> shift;
    if (shift > 5) {
        v |= (uint16_t) qs[byte + 1] << (8 - shift);
    }
    return (uint8_t) (v & 7u);
}

template <typename block_t>
static inline void repack_znq_3bit_planes_8(const block_t * in, uint32_t planes[QK_ZNQ / 4][3]) {
#if defined(__BMI2__) && defined(__x86_64__)
    constexpr uint64_t m0 = 0x249249249249ULL;
    constexpr uint64_t m1 = 0x492492492492ULL;
    constexpr uint64_t m2 = 0x924924924924ULL;
    constexpr uint64_t md = 0x0000000F0000000FULL;

    uint64_t p0[4] = { 0, 0, 0, 0 };
    uint64_t p1[4] = { 0, 0, 0, 0 };
    uint64_t p2[4] = { 0, 0, 0, 0 };

    for (int r = 0; r < 8; ++r) {
        uint64_t w0 = 0;
        uint32_t w1_hi = 0;
        memcpy(&w0, in[r].qs, sizeof(uint64_t));
        memcpy(&w1_hi, in[r].qs + 8, sizeof(uint32_t));
        const uint64_t w1 = (w0 >> 48) | ((uint64_t) w1_hi << 16);
        const int sh = 4 * r;

        const uint64_t b0_lo = _pext_u64(w0, m0);
        const uint64_t b1_lo = _pext_u64(w0, m1);
        const uint64_t b2_lo = _pext_u64(w0, m2);
        const uint64_t b0_hi = _pext_u64(w1, m0);
        const uint64_t b1_hi = _pext_u64(w1, m1);
        const uint64_t b2_hi = _pext_u64(w1, m2);

        p0[0] |= _pdep_u64(b0_lo,      md) << sh;
        p0[1] |= _pdep_u64(b0_lo >> 8, md) << sh;
        p0[2] |= _pdep_u64(b0_hi,      md) << sh;
        p0[3] |= _pdep_u64(b0_hi >> 8, md) << sh;

        p1[0] |= _pdep_u64(b1_lo,      md) << sh;
        p1[1] |= _pdep_u64(b1_lo >> 8, md) << sh;
        p1[2] |= _pdep_u64(b1_hi,      md) << sh;
        p1[3] |= _pdep_u64(b1_hi >> 8, md) << sh;

        p2[0] |= _pdep_u64(b2_lo,      md) << sh;
        p2[1] |= _pdep_u64(b2_lo >> 8, md) << sh;
        p2[2] |= _pdep_u64(b2_hi,      md) << sh;
        p2[3] |= _pdep_u64(b2_hi >> 8, md) << sh;
    }

    for (int k = 0; k < 4; ++k) {
        planes[2 * k + 0][0] = (uint32_t) p0[k];
        planes[2 * k + 1][0] = (uint32_t) (p0[k] >> 32);
        planes[2 * k + 0][1] = (uint32_t) p1[k];
        planes[2 * k + 1][1] = (uint32_t) (p1[k] >> 32);
        planes[2 * k + 0][2] = (uint32_t) p2[k];
        planes[2 * k + 1][2] = (uint32_t) (p2[k] >> 32);
    }
#else
    for (int g = 0; g < QK_ZNQ / 4; ++g) {
        uint32_t p0 = 0;
        uint32_t p1 = 0;
        uint32_t p2 = 0;
        for (int r = 0; r < 8; ++r) {
            for (int j = 0; j < 4; ++j) {
                const uint8_t code = znq3_m_repack_code(in[r].qs, 4*g + j);
                const int pos = 4*r + j;
                p0 |= (uint32_t) ((code >> 0) & 1u) << pos;
                p1 |= (uint32_t) ((code >> 1) & 1u) << pos;
                p2 |= (uint32_t) ((code >> 2) & 1u) << pos;
            }
        }
        planes[g][0] = p0;
        planes[g][1] = p1;
        planes[g][2] = p2;
    }
#endif
}

static block_znq3_mx8 make_block_znq3_mx8(const block_znq3_m * in) {
    block_znq3_mx8 out = {};

    for (int r = 0; r < 8; ++r) {
        out.d[r] = in[r].d;
        out.books[r] = in[r].books;
    }

    repack_znq_3bit_planes_8(in, out.planes);

    return out;
}

static int repack_znq3_m_to_znq3_m_8_bl(ggml_tensor * t, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_ZNQ3_M);

    const block_znq3_m * src = (const block_znq3_m *) data;
          block_znq3_mx8 * dst = (block_znq3_mx8 *) t->data;

    const int nrow = ggml_nrows(t);
    const int nblocks = t->ne[0] / QK_ZNQ;

    GGML_ASSERT(t->ne[0] % QK_ZNQ == 0);
    GGML_ASSERT(data_size == (size_t) nrow * nblocks * sizeof(block_znq3_m));

    if (t->ne[1] % 8 != 0) {
        return -1;
    }

    repack_znq_8_bl_parallel(src, dst, nrow, nblocks, data_size, make_block_znq3_mx8);

    return 0;
}

static block_znq3_lx8 make_block_znq3_lx8(const block_znq3_l * in) {
    block_znq3_lx8 out = {};

    for (int r = 0; r < 8; ++r) {
        out.header[r] = in[r].d;
        out.header[8 + r] = in[r].books[0];
        out.header[16 + r] = in[r].books[1];
    }

    repack_znq_3bit_planes_8(in, out.planes);

    return out;
}

static int repack_znq3_l_to_znq3_l_8_bl(ggml_tensor * t, const void * data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_ZNQ3_L);

    const block_znq3_l * src = (const block_znq3_l *) data;
          block_znq3_lx8 * dst = (block_znq3_lx8 *) t->data;

    const int64_t nrow = ggml_nrows(t);
    const int64_t nblocks = t->ne[0] / QK_ZNQ;

    GGML_ASSERT(t->ne[0] % QK_ZNQ == 0);
    GGML_ASSERT(data_size == ggml_nbytes(t));

    if (t->ne[1] % 8 != 0) {
        return -1;
    }

    repack_znq_8_bl_parallel(src, dst, nrow, nblocks, data_size, make_block_znq3_lx8);

    return 0;
}

static block_znq4_sx8 make_block_znq4_sx8(const block_znq4_s * in) {
    block_znq4_sx8 out = {};

    for (int r = 0; r < 8; ++r) {
        out.header[4 * r] = in[r].d;
        memcpy(out.header + 4 * r + 1, in[r].books, 3);
    }

    repack_znq_3bit_planes_8(in, out.planes);

    return out;
}

static int repack_znq4_s_to_znq4_s_8_bl(ggml_tensor * t, const void * data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_ZNQ4_S);

    const block_znq4_s * src = (const block_znq4_s *) data;
          block_znq4_sx8 * dst = (block_znq4_sx8 *) t->data;

    const int64_t nrow = ggml_nrows(t);
    const int64_t nblocks = t->ne[0] / QK_ZNQ;

    GGML_ASSERT(t->ne[0] % QK_ZNQ == 0);
    GGML_ASSERT(data_size == ggml_nbytes(t));

    if (t->ne[1] % 8 != 0) {
        return -1;
    }

    repack_znq_8_bl_parallel(src, dst, nrow, nblocks, data_size, make_block_znq4_sx8);

    return 0;
}

static block_znq4_mx8 make_block_znq4_mx8(const block_znq4_m * in) {
    block_znq4_mx8 out = {};

    for (int r = 0; r < 8; ++r) {
        out.d[r] = in[r].d;
        out.books[r] = in[r].books;
    }

    // Two packed bytes are four weights. Store those two-byte groups across
    // eight rows so a 16-byte load expands directly to 8 rows x 4 weights.
    for (int g = 0; g < QK_ZNQ / 4; ++g) {
        for (int r = 0; r < 8; ++r) {
            memcpy(out.qs + g * 16 + r * 2, in[r].qs + g * 2, 2);
        }
    }

    return out;
}

static int repack_znq4_m_to_znq4_m_8_bl(ggml_tensor * t, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_ZNQ4_M);

    const block_znq4_m * src = (const block_znq4_m *) data;
          block_znq4_mx8 * dst = (block_znq4_mx8 *) t->data;

    const int nrow = ggml_nrows(t);
    const int nblocks = t->ne[0] / QK_ZNQ;

    GGML_ASSERT(t->ne[0] % QK_ZNQ == 0);
    GGML_ASSERT(data_size == (size_t) nrow * nblocks * sizeof(block_znq4_m));

    if (t->ne[1] % 8 != 0) {
        return -1;
    }

    repack_znq_8_bl_parallel(src, dst, nrow, nblocks, data_size, make_block_znq4_mx8);

    return 0;
}

static block_znq4_lx8 make_block_znq4_lx8(const block_znq4_l * in) {
    block_znq4_lx8 out = {};

    for (int r = 0; r < 8; ++r) {
        const uint8_t * src = (const uint8_t *) &in[r];

        for (int b = 0; b < 3; ++b) {
            out.header[b * 8 + r] = src[b];
        }

        for (int q = 0; q < 8; ++q) {
            memcpy(out.qs[q] + 2 * r, in[r].qs + 2 * q, 2);
        }
    }

    return out;
}

static int repack_znq4_l_to_znq4_l_8_bl(ggml_tensor * t, const void * data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_ZNQ4_L);

    const block_znq4_l * src = (const block_znq4_l *) data;
          block_znq4_lx8 * dst = (block_znq4_lx8 *) t->data;

    const int64_t nrow = ggml_nrows(t);
    const int64_t nblocks = t->ne[0] / QK_ZNQ;

    GGML_ASSERT(t->ne[0] % QK_ZNQ == 0);
    GGML_ASSERT(data_size == ggml_nbytes(t));

    if (t->ne[1] % 8 != 0) {
        return -1;
    }

    repack_znq_8_bl_parallel(src, dst, nrow, nblocks, data_size, make_block_znq4_lx8);

    return 0;
}

static block_znq5_sx8 make_block_znq5_sx8(const block_znq5_s * in) {
    block_znq5_sx8 out = {};

    for (int r = 0; r < 8; ++r) {
        const uint8_t * src = (const uint8_t *) &in[r];

        for (int b = 0; b < 4; ++b) {
            out.header[r * 4 + b] = src[b];
        }

        for (int q = 0; q < 8; ++q) {
            memcpy(out.qs[q] + 2 * r, in[r].qs + 2 * q, 2);
        }
    }

    return out;
}

static int repack_znq5_s_to_znq5_s_8_bl(ggml_tensor * t, const void * data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_ZNQ5_S);

    const block_znq5_s * src = (const block_znq5_s *) data;
          block_znq5_sx8 * dst = (block_znq5_sx8 *) t->data;

    const int64_t nrow = ggml_nrows(t);
    const int64_t nblocks = t->ne[0] / QK_ZNQ;

    GGML_ASSERT(t->ne[0] % QK_ZNQ == 0);
    GGML_ASSERT(data_size == ggml_nbytes(t));

    if (t->ne[1] % 8 != 0) {
        return -1;
    }

    repack_znq_8_bl_parallel(src, dst, nrow, nblocks, data_size, make_block_znq5_sx8);

    return 0;
}

static block_znq5_mx8 make_block_znq5_mx8(const block_znq5_m * in) {
    block_znq5_mx8 out = {};

    for (int r = 0; r < 8; ++r) {
        const uint8_t * src = (const uint8_t *) &in[r];
        for (int b = 0; b < 2; ++b) {
            out.header[b * 8 + r] = src[b];
        }
    }
    repack_znq_5bit_qs_8(in, out.qs);
    return out;
}

static int repack_znq5_m_to_znq5_m_8_bl(ggml_tensor * t, const void * data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_ZNQ5_M);

    const block_znq5_m * src = (const block_znq5_m *) data;
          block_znq5_mx8 * dst = (block_znq5_mx8 *) t->data;

    const int64_t nrow = ggml_nrows(t);
    const int64_t nblocks = t->ne[0] / QK_ZNQ;

    GGML_ASSERT(t->ne[0] % QK_ZNQ == 0);
    GGML_ASSERT(data_size == ggml_nbytes(t));

    if (t->ne[1] % 8 != 0) {
        return -1;
    }

    repack_znq_8_bl_parallel(src, dst, nrow, nblocks, data_size, make_block_znq5_mx8);

    return 0;
}

static block_znq5_lx8 make_block_znq5_lx8(const block_znq5_l * in) {
    block_znq5_lx8 out = {};

    for (int r = 0; r < 8; ++r) {
        const uint8_t * src = (const uint8_t *) &in[r];
        for (int b = 0; b < 3; ++b) {
            out.header[b * 8 + r] = src[b];
        }
    }
    repack_znq_5bit_qs_8(in, out.qs);
    return out;
}

static int repack_znq5_l_to_znq5_l_8_bl(ggml_tensor * t, const void * data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_ZNQ5_L);

    const block_znq5_l * src = (const block_znq5_l *) data;
          block_znq5_lx8 * dst = (block_znq5_lx8 *) t->data;

    const int64_t nrow = ggml_nrows(t);
    const int64_t nblocks = t->ne[0] / QK_ZNQ;

    GGML_ASSERT(t->ne[0] % QK_ZNQ == 0);
    GGML_ASSERT(data_size == ggml_nbytes(t));

    if (t->ne[1] % 8 != 0) {
        return -1;
    }

    repack_znq_8_bl_parallel(src, dst, nrow, nblocks, data_size, make_block_znq5_lx8);

    return 0;
}

static block_znq6_sx8 make_block_znq6_sx8(const block_znq6_s * in) {
    block_znq6_sx8 out = {};

    for (int r = 0; r < 8; ++r) {
        const uint8_t * src = (const uint8_t *) &in[r];
        for (int b = 0; b < 4; ++b) {
            out.header[r * 4 + b] = src[b];
        }
    }
    repack_znq_5bit_qs_8(in, out.qs);
    return out;
}

static int repack_znq6_s_to_znq6_s_8_bl(ggml_tensor * t, const void * data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_ZNQ6_S);

    const block_znq6_s * src = (const block_znq6_s *) data;
          block_znq6_sx8 * dst = (block_znq6_sx8 *) t->data;

    const int64_t nrow = ggml_nrows(t);
    const int64_t nblocks = t->ne[0] / QK_ZNQ;

    GGML_ASSERT(t->ne[0] % QK_ZNQ == 0);
    GGML_ASSERT(data_size == ggml_nbytes(t));

    if (t->ne[1] % 8 != 0) {
        return -1;
    }

    repack_znq_8_bl_parallel(src, dst, nrow, nblocks, data_size, make_block_znq6_sx8);

    return 0;
}

static block_znq6_mx8 make_block_znq6_mx8(const block_znq6_m * in) {
    block_znq6_mx8 out = {};

    for (int r = 0; r < 8; ++r) {
        const uint8_t * src = (const uint8_t *) &in[r];
        for (int b = 0; b < 2; ++b) {
            out.header[b * 8 + r] = src[b];
        }
    }
    repack_znq_6bit_qs_8(in, out.qs);
    return out;
}

static int repack_znq6_m_to_znq6_m_8_bl(ggml_tensor * t, const void * data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_ZNQ6_M);

    const block_znq6_m * src = (const block_znq6_m *) data;
          block_znq6_mx8 * dst = (block_znq6_mx8 *) t->data;

    const int64_t nrow = ggml_nrows(t);
    const int64_t nblocks = t->ne[0] / QK_ZNQ;

    GGML_ASSERT(t->ne[0] % QK_ZNQ == 0);
    GGML_ASSERT(data_size == ggml_nbytes(t));

    if (t->ne[1] % 8 != 0) {
        return -1;
    }

    repack_znq_8_bl_parallel(src, dst, nrow, nblocks, data_size, make_block_znq6_mx8);

    return 0;
}

static block_znq6_lx8 make_block_znq6_lx8(const block_znq6_l * in) {
    block_znq6_lx8 out = {};

    for (int r = 0; r < 8; ++r) {
        const uint8_t * src = (const uint8_t *) &in[r];
        for (int b = 0; b < 3; ++b) {
            out.header[b * 8 + r] = src[b];
        }
    }
    repack_znq_6bit_qs_8(in, out.qs);
    return out;
}

static int repack_znq6_l_to_znq6_l_8_bl(ggml_tensor * t, const void * data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_ZNQ6_L);

    const block_znq6_l * src = (const block_znq6_l *) data;
          block_znq6_lx8 * dst = (block_znq6_lx8 *) t->data;

    const int64_t nrow = ggml_nrows(t);
    const int64_t nblocks = t->ne[0] / QK_ZNQ;

    GGML_ASSERT(t->ne[0] % QK_ZNQ == 0);
    GGML_ASSERT(data_size == ggml_nbytes(t));

    if (t->ne[1] % 8 != 0) {
        return -1;
    }

    repack_znq_8_bl_parallel(src, dst, nrow, nblocks, data_size, make_block_znq6_lx8);

    return 0;
}

static block_znq7_sx8 make_block_znq7_sx8(const block_znq7_s * in) {
    block_znq7_sx8 out = {};

    for (int r = 0; r < 8; ++r) {
        const uint8_t * src = (const uint8_t *) &in[r];
        for (int b = 0; b < 4; ++b) {
            out.header[r * 4 + b] = src[b];
        }
    }
    repack_znq_6bit_qs_8(in, out.qs);
    return out;
}

static int repack_znq7_s_to_znq7_s_8_bl(ggml_tensor * t, const void * data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_ZNQ7_S);

    const block_znq7_s * src = (const block_znq7_s *) data;
          block_znq7_sx8 * dst = (block_znq7_sx8 *) t->data;

    const int64_t nrow = ggml_nrows(t);
    const int64_t nblocks = t->ne[0] / QK_ZNQ;

    GGML_ASSERT(t->ne[0] % QK_ZNQ == 0);
    GGML_ASSERT(data_size == ggml_nbytes(t));

    if (t->ne[1] % 8 != 0) {
        return -1;
    }

    repack_znq_8_bl_parallel(src, dst, nrow, nblocks, data_size, make_block_znq7_sx8);

    return 0;
}

static block_znq7_mx8 make_block_znq7_mx8(const block_znq7_m * in) {
    block_znq7_mx8 out = {};

    for (int r = 0; r < 8; ++r) {
        const uint8_t * src = (const uint8_t *) &in[r];

        for (int b = 0; b < 2; ++b) {
            out.header[b * 8 + r] = src[b];
        }

        memcpy(out.qs[r], in[r].qs, sizeof(in[r].qs));
    }

    return out;
}

static int repack_znq7_m_to_znq7_m_8_bl(ggml_tensor * t, const void * data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_ZNQ7_M);

    const block_znq7_m * src = (const block_znq7_m *) data;
          block_znq7_mx8 * dst = (block_znq7_mx8 *) t->data;

    const int64_t nrow = ggml_nrows(t);
    const int64_t nblocks = t->ne[0] / QK_ZNQ;

    GGML_ASSERT(t->ne[0] % QK_ZNQ == 0);
    GGML_ASSERT(data_size == ggml_nbytes(t));

    if (t->ne[1] % 8 != 0) {
        return -1;
    }

    repack_znq_8_bl_parallel(src, dst, nrow, nblocks, data_size, make_block_znq7_mx8);

    return 0;
}

static block_znq7_lx8 make_block_znq7_lx8(const block_znq7_l * in) {
    block_znq7_lx8 out = {};

    for (int r = 0; r < 8; ++r) {
        const uint8_t * src = (const uint8_t *) &in[r];

        for (int b = 0; b < 3; ++b) {
            out.header[b * 8 + r] = src[b];
        }

        memcpy(out.qs[r], in[r].qs, sizeof(in[r].qs));
    }

    return out;
}

static int repack_znq7_l_to_znq7_l_8_bl(ggml_tensor * t, const void * data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_ZNQ7_L);

    const block_znq7_l * src = (const block_znq7_l *) data;
          block_znq7_lx8 * dst = (block_znq7_lx8 *) t->data;

    const int64_t nrow = ggml_nrows(t);
    const int64_t nblocks = t->ne[0] / QK_ZNQ;

    GGML_ASSERT(t->ne[0] % QK_ZNQ == 0);
    GGML_ASSERT(data_size == ggml_nbytes(t));

    if (t->ne[1] % 8 != 0) {
        return -1;
    }

    repack_znq_8_bl_parallel(src, dst, nrow, nblocks, data_size, make_block_znq7_lx8);

    return 0;
}

static block_iq4_nlx16 make_block_iq4_nlx16(block_iq4_nl * in, unsigned int blck_size_interleave) {
    block_iq4_nlx16 out;

    for (int i = 0; i < 16; i++) {
        out.d[i] = in[i].d;
    }

    const int end = QK4_NL * 8 / blck_size_interleave;

    if (blck_size_interleave == 1) {
        for (int i = 0; i < end; ++i) {
            int src_id = i % 16;
            int src_offset = i / 16;
            int dst_offset = i;

            out.qs[dst_offset] = in[src_id].qs[src_offset];
        }
    } else {
        GGML_ASSERT(false);
    }

    return out;
}

static int repack_iq4_nl_to_iq4_nl_16_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_IQ4_NL);
    GGML_ASSERT(interleave_block == 1);

    const block_iq4_nl    * src = (const block_iq4_nl   *)data;
          block_iq4_nlx16 * dst = (      block_iq4_nlx16 *)t->data;

    int nrow = ggml_nrows(t);
    constexpr int nrows_interleaved = 16;
    int nblocks = t->ne[0] / QK4_NL;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_iq4_nl));

    if (t->ne[1] % nrows_interleaved != 0) {
        return -1;
    }

    repack_interleaved_bl_parallel<nrows_interleaved>(src, dst, nrow, nblocks, data_size, interleave_block, make_block_iq4_nlx16);
    return 0;
}

static block_mxfp4x4 make_block_mxfp4x4(block_mxfp4 * in, unsigned int blck_size_interleave) {
    block_mxfp4x4 out;

    for (int i = 0; i < 4; i++) {
        out.e[i] = in[i].e;
    }

    const int end = QK_MXFP4 * 2 / blck_size_interleave;

    if (blck_size_interleave == 4) {
        for (int i = 0; i < end; ++i) {
            int src_id = i % 4;
            int src_offset = (i / 4) * blck_size_interleave;
            int dst_offset = i * blck_size_interleave;

            memcpy(&out.qs[dst_offset], &in[src_id].qs[src_offset], sizeof(uint32_t));
        }
    } else {
        GGML_ASSERT(false);
    }

    return out;
}

static int repack_mxfp4_to_mxfp4_4_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_MXFP4);
    GGML_ASSERT(interleave_block == 4);

    const block_mxfp4   * src = (const block_mxfp4   *)data;
          block_mxfp4x4 * dst = (      block_mxfp4x4 *)t->data;

    int nrow = ggml_nrows(t);
    constexpr int nrows_interleaved = 4;
    int nblocks = t->ne[0] / QK_MXFP4;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_mxfp4));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    repack_interleaved_bl_parallel<nrows_interleaved>(src, dst, nrow, nblocks, data_size, interleave_block, make_block_mxfp4x4);
    return 0;
}

static block_mxfp4x8 make_block_mxfp4x8(block_mxfp4 * in, unsigned int blck_size_interleave) {
    block_mxfp4x8 out;

    for (int i = 0; i < 8; i++) {
        out.e[i] = in[i].e;
    }

    const int end = QK_MXFP4 * 4 / blck_size_interleave;

    if (blck_size_interleave == 8) {
        for (int i = 0; i < end; ++i) {
            int src_id = i % 8;
            int src_offset = (i / 8) * blck_size_interleave;
            int dst_offset = i * blck_size_interleave;

            memcpy(&out.qs[dst_offset], &in[src_id].qs[src_offset], sizeof(uint64_t));
        }
    } else {
        GGML_ASSERT(false);
    }

    return out;
}

static int repack_mxfp4_to_mxfp4_8_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_MXFP4);
    GGML_ASSERT(interleave_block == 8);

    const block_mxfp4   * src = (const block_mxfp4   *)data;
          block_mxfp4x8 * dst = (      block_mxfp4x8 *)t->data;

    int nrow = ggml_nrows(t);
    constexpr int nrows_interleaved = 8;
    int nblocks = t->ne[0] / QK_MXFP4;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_mxfp4));

    if (t->ne[1] % nrows_interleaved != 0) {
        return -1;
    }

    repack_interleaved_bl_parallel<nrows_interleaved>(src, dst, nrow, nblocks, data_size, interleave_block, make_block_mxfp4x8);
    return 0;
}

namespace ggml::cpu::repack {
// repack
template <typename BLOC_TYPE, int64_t INTER_SIZE, int64_t NB_COLS>
int repack(struct ggml_tensor *, const void *, size_t);

// TODO: generalise.
template <> int repack<block_q1_0, 4, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q1_0_to_q1_0_4_bl(t, 4, data, data_size);
}

template <> int repack<block_q1_0, 8, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q1_0_to_q1_0_4_bl(t, 8, data, data_size);
}

template <> int repack<block_q4_0, 4, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q4_0_to_q4_0_4_bl(t, 4, data, data_size);
}

template <> int repack<block_q4_0, 8, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q4_0_to_q4_0_4_bl(t, 8, data, data_size);
}

template <> int repack<block_q4_0, 8, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q4_0_to_q4_0_8_bl(t, 8, data, data_size);
}

template <> int repack<block_q4_K, 8, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q4_K_to_q4_K_8_bl(t, 8, data, data_size);
}

template <> int repack<block_q4_K, 4, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q4_K_to_q4_K_8_bl(t, 4, data, data_size);
}

template <> int repack<block_q2_K, 8, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q2_K_to_q2_K_8_bl(t, 8, data, data_size);
}

template <> int repack<block_q5_K, 4, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q5_K_to_q5_K_8_bl(t, 4, data, data_size);
}

template <> int repack<block_q5_K, 8, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q5_K_to_q5_K_8_bl(t, 8, data, data_size);
}

template <> int repack<block_q6_K, 4, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q6_K_to_q6_K_8_bl(t, 4, data, data_size);
}

template <> int repack<block_q6_K, 8, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q6_K_to_q6_K_8_bl(t, 8, data, data_size);
}

template <> int repack<block_iq4_nl, 4, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_iq4_nl_to_iq4_nl_4_bl(t, 4, data, data_size);
}

// TODO: needs to be revisited
//template <> int repack<block_iq4_nl, 8, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
//    return repack_iq4_nl_to_iq4_nl_4_bl(t, 8, data, data_size);
//}

template <> int repack<block_iq4_nl, 8, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_iq4_nl_to_iq4_nl_8_bl(t, 8, data, data_size);
}

#if defined(__x86_64__) || defined(__i386__) || defined(_M_IX86) || defined(_M_X64)
template <> int repack<block_znq2_s, 8, 8>(ggml_tensor * t, const void * data, size_t size) {
    GGML_ASSERT(t->type == GGML_TYPE_ZNQ2_S);
    return repack_znq_g4x8<block_znq2_s, block_znq2_sx8, 1, 3>(t, data, size);
}

template <> int repack<block_znq2_sm, 8, 8>(ggml_tensor * t, const void * data, size_t size) {
    GGML_ASSERT(t->type == GGML_TYPE_ZNQ2_SM);
    return repack_znq_g4x8<block_znq2_sm, block_znq2_smx8, 1, 4>(t, data, size);
}

template <> int repack<block_znq3_sm, 8, 8>(ggml_tensor * t, const void * data, size_t size) {
    GGML_ASSERT(t->type == GGML_TYPE_ZNQ3_SM);
    return repack_znq_g4x8<block_znq3_sm, block_znq3_smx8, 2, 4>(t, data, size);
}

template <> int repack<block_znq4_sm, 8, 8>(ggml_tensor * t, const void * data, size_t size) {
    GGML_ASSERT(t->type == GGML_TYPE_ZNQ4_SM);
    return repack_znq_g4x8<block_znq4_sm, block_znq4_smx8, 3, 4>(t, data, size);
}

template <> int repack<block_znq5_sm, 8, 8>(ggml_tensor * t, const void * data, size_t size) {
    GGML_ASSERT(t->type == GGML_TYPE_ZNQ5_SM);
    return repack_znq_g4x8<block_znq5_sm, block_znq5_smx8, 4, 4>(t, data, size);
}

template <> int repack<block_znq6_sm, 8, 8>(ggml_tensor * t, const void * data, size_t size) {
    GGML_ASSERT(t->type == GGML_TYPE_ZNQ6_SM);
    return repack_znq_g4x8<block_znq6_sm, block_znq6_smx8, 5, 4>(t, data, size);
}

template <> int repack<block_znq7_sm, 8, 8>(ggml_tensor * t, const void * data, size_t size) {
    GGML_ASSERT(t->type == GGML_TYPE_ZNQ7_SM);
    return repack_znq_g4x8<block_znq7_sm, block_znq7_smx8, 6, 4>(t, data, size);
}

template <> int repack<block_znq2_m, 8, 8>(ggml_tensor * t, const void * data, size_t data_size) {
    return repack_znq2_m_to_znq2_m_8_bl(t, data, data_size);
}

template <> int repack<block_znq2_l, 8, 8>(ggml_tensor * t, const void * data, size_t size) {
    return repack_znq2_l_to_znq2_l_8_bl(t, data, size);
}

template <> int repack<block_znq3_s, 8, 8>(ggml_tensor * t, const void * data, size_t size) {
    return repack_znq3_s_to_znq3_s_8_bl(t, data, size);
}

template <> int repack<block_znq3_m, 8, 8>(ggml_tensor * t, const void * data, size_t data_size) {
    return repack_znq3_m_to_znq3_m_8_bl(t, data, data_size);
}

template <> int repack<block_znq3_l, 8, 8>(ggml_tensor * t, const void * data, size_t size) {
    return repack_znq3_l_to_znq3_l_8_bl(t, data, size);
}

template <> int repack<block_znq4_s, 8, 8>(ggml_tensor * t, const void * data, size_t size) {
    return repack_znq4_s_to_znq4_s_8_bl(t, data, size);
}

template <> int repack<block_znq4_m, 8, 8>(ggml_tensor * t, const void * data, size_t data_size) {
    return repack_znq4_m_to_znq4_m_8_bl(t, data, data_size);
}

template <> int repack<block_znq4_l, 8, 8>(ggml_tensor * t, const void * data, size_t size) {
    return repack_znq4_l_to_znq4_l_8_bl(t, data, size);
}

template <> int repack<block_znq5_s, 8, 8>(ggml_tensor * t, const void * data, size_t size) {
    return repack_znq5_s_to_znq5_s_8_bl(t, data, size);
}

template <> int repack<block_znq5_m, 8, 8>(ggml_tensor * t, const void * data, size_t size) {
    return repack_znq5_m_to_znq5_m_8_bl(t, data, size);
}

template <> int repack<block_znq5_l, 8, 8>(ggml_tensor * t, const void * data, size_t size) {
    return repack_znq5_l_to_znq5_l_8_bl(t, data, size);
}

template <> int repack<block_znq6_s, 8, 8>(ggml_tensor * t, const void * data, size_t size) {
    return repack_znq6_s_to_znq6_s_8_bl(t, data, size);
}

template <> int repack<block_znq6_m, 8, 8>(ggml_tensor * t, const void * data, size_t size) {
    return repack_znq6_m_to_znq6_m_8_bl(t, data, size);
}

template <> int repack<block_znq6_l, 8, 8>(ggml_tensor * t, const void * data, size_t size) {
    return repack_znq6_l_to_znq6_l_8_bl(t, data, size);
}

template <> int repack<block_znq7_s, 8, 8>(ggml_tensor * t, const void * data, size_t size) {
    return repack_znq7_s_to_znq7_s_8_bl(t, data, size);
}

template <> int repack<block_znq7_m, 8, 8>(ggml_tensor * t, const void * data, size_t size) {
    return repack_znq7_m_to_znq7_m_8_bl(t, data, size);
}

template <> int repack<block_znq7_l, 8, 8>(ggml_tensor * t, const void * data, size_t size) {
    return repack_znq7_l_to_znq7_l_8_bl(t, data, size);
}
#endif

template <> int repack<block_mxfp4, 4, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_mxfp4_to_mxfp4_4_bl(t, 4, data, data_size);
}

template <> int repack<block_mxfp4, 8, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_mxfp4_to_mxfp4_8_bl(t, 8, data, data_size);
}

template <> int repack<block_q8_0, 4, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q8_0_to_q8_0_4_bl(t, 4, data, data_size);
}

template <> int repack<block_q8_0, 8, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q8_0_to_q8_0_4_bl(t, 8, data, data_size);
}

#if defined __riscv_zvfh
template <> int repack<block_q4_0, 1, 16>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q4_0_to_q4_0_16_bl(t, 1, data, data_size);
}

template <> int repack<block_q4_K, 1, 16>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q4_K_to_q4_K_16_bl(t, 1, data, data_size);
}

template <> int repack<block_iq4_nl, 1, 16>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_iq4_nl_to_iq4_nl_16_bl(t, 1, data, data_size);
}

template <> int repack<block_q8_0, 1, 16>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q8_0_to_q8_0_16_bl(t, 1, data, data_size);
}

template <> int repack<block_q2_K, 1, 16>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q2_K_to_q2_K_16_bl(t, 1, data, data_size);
}
#endif

// gemv
template <typename BLOC_TYPE, int64_t INTER_SIZE, int64_t NB_COLS, ggml_type PARAM_TYPE>
void gemv(int, float *, size_t, const void *, const void *, int, int);

template <> void gemv<block_q1_0, 4, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q1_0_4x4_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q1_0, 8, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q1_0_4x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q4_0, 4, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q4_0_4x4_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q4_0, 8, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q4_0_4x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q4_0, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q4_0_8x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <>
void gemv<block_q2_K, 8, 8, GGML_TYPE_Q8_K>(int          n,
                                            float *      s,
                                            size_t       bs,
                                            const void * vx,
                                            const void * vy,
                                            int          nr,
                                            int          nc) {
    ggml_gemv_q2_K_8x8_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q4_K, 4, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q4_K_8x4_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q4_K, 8, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q4_K_8x8_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q5_K, 4, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q5_K_8x4_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q5_K, 8, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q5_K_8x8_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q6_K, 4, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q6_K_8x4_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q6_K, 8, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q6_K_8x8_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_iq4_nl, 4, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_iq4_nl_4x4_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_iq4_nl, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_iq4_nl_8x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

#if defined(__x86_64__) || defined(__i386__) || defined(_M_IX86) || defined(_M_X64)
template <> void gemv<block_znq2_s, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_znq_local(n, s, bs, vx, vy, nr, nc, 4, nullptr, 1, 3);
}

template <> void gemv<block_znq2_sm, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_znq_local(n, s, bs, vx, vy, nr, nc, 4, nullptr, 1, 4);
}

template <> void gemv<block_znq3_sm, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_znq_local(n, s, bs, vx, vy, nr, nc, 4, nullptr, 2, 4);
}

template <> void gemv<block_znq4_sm, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_znq_local(n, s, bs, vx, vy, nr, nc, 4, nullptr, 3, 4);
}

template <> void gemv<block_znq5_sm, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_znq_local(n, s, bs, vx, vy, nr, nc, 4, nullptr, 4, 4);
}

template <> void gemv<block_znq6_sm, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_znq_local(n, s, bs, vx, vy, nr, nc, 4, nullptr, 5, 4);
}

template <> void gemv<block_znq7_sm, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_znq_local(n, s, bs, vx, vy, nr, nc, 4, nullptr, 6, 4);
}

template <> void gemv<block_znq2_m, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_znq2_m_8x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_znq2_l, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_znq_local(n, s, bs, vx, vy, nr, nc, 8);
}

template <> void gemv<block_znq3_s, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_znq_local(n, s, bs, vx, vy, nr, nc, 4);
}

template <> void gemv<block_znq3_m, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_znq3_m_8x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_znq3_l, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_znq_local(n, s, bs, vx, vy, nr, nc, 8, nullptr, 3);
}

template <> void gemv<block_znq4_s, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_znq_local(n, s, bs, vx, vy, nr, nc, 4, nullptr, 3);
}

template <> void gemv<block_znq4_m, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_znq4_m_8x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_znq4_l, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_znq_local(n, s, bs, vx, vy, nr, nc, 8, nullptr, 4);
}

template <> void gemv<block_znq5_s, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_znq_local(n, s, bs, vx, vy, nr, nc, 4, nullptr, 4);
}

template <> void gemv<block_znq5_m, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_znq_local(n, s, bs, vx, vy, nr, nc, 16, nullptr, 5);
}

template <> void gemv<block_znq5_l, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_znq_local(n, s, bs, vx, vy, nr, nc, 8, nullptr, 5);
}

template <> void gemv<block_znq6_s, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_znq_local(n, s, bs, vx, vy, nr, nc, 4, nullptr, 5);
}

template <> void gemv<block_znq6_m, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_znq_local(n, s, bs, vx, vy, nr, nc, 16, nullptr, 6);
}

template <> void gemv<block_znq6_l, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_znq_local(n, s, bs, vx, vy, nr, nc, 8, nullptr, 6);
}

template <> void gemv<block_znq7_s, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_znq_local(n, s, bs, vx, vy, nr, nc, 4, nullptr, 6);
}

template <> void gemv<block_znq7_m, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_znq_local(n, s, bs, vx, vy, nr, nc, 16, nullptr, 7);
}

template <> void gemv<block_znq7_l, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_znq_local(n, s, bs, vx, vy, nr, nc, 8, nullptr, 7);
}
#endif

template <> void gemv<block_mxfp4, 4, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_mxfp4_4x4_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_mxfp4, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_mxfp4_8x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q8_0, 4, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q8_0_4x4_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q8_0, 8, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q8_0_4x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

#if defined __riscv_zvfh
template <> void gemv<block_q4_0, 1, 16, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q4_0_16x1_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q4_K, 1, 16, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q4_K_16x1_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_iq4_nl, 1, 16, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_iq4_nl_16x1_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q8_0, 1, 16, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q8_0_16x1_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q2_K, 1, 16, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q2_K_16x1_q8_K(n, s, bs, vx, vy, nr, nc);
}
#endif

// gemm
template <typename BLOC_TYPE, int64_t INTER_SIZE, int64_t NB_COLS, ggml_type PARAM_TYPE>
void gemm(int, float *, size_t, const void *, const void *, int, int);

template <> void gemm<block_q1_0, 4, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q1_0_4x4_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q1_0, 8, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q1_0_4x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q4_0, 4, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q4_0_4x4_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q4_0, 8, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q4_0_4x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <>
void gemm<block_q4_0, 8, 8, GGML_TYPE_Q8_0>(int          n,
                                            float *      s,
                                            size_t       bs,
                                            const void * vx,
                                            const void * vy,
                                            int          nr,
                                            int          nc) {
    ggml_gemm_q4_0_8x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q2_K, 8, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q2_K_8x8_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q4_K, 4, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q4_K_8x4_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q4_K, 8, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q4_K_8x8_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q5_K, 4, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q5_K_8x4_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q5_K, 8, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q5_K_8x8_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q6_K, 4, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q6_K_8x4_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q6_K, 8, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q6_K_8x8_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_iq4_nl, 4, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_iq4_nl_4x4_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_iq4_nl, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_iq4_nl_8x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

#if defined(__x86_64__) || defined(__i386__) || defined(_M_IX86) || defined(_M_X64)
template <> void gemm<block_znq2_s, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_znq_local(n, s, bs, vx, vy, nr, nc, 4, nullptr, 0, 0, nullptr, 1, 3);
}

template <> void gemm<block_znq2_sm, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_znq_local(n, s, bs, vx, vy, nr, nc, 4, nullptr, 0, 0, nullptr, 1, 4);
}

template <> void gemm<block_znq3_sm, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_znq_local(n, s, bs, vx, vy, nr, nc, 4, nullptr, 0, 0, nullptr, 2, 4);
}

template <> void gemm<block_znq4_sm, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_znq_local(n, s, bs, vx, vy, nr, nc, 4, nullptr, 0, 0, nullptr, 3, 4);
}

template <> void gemm<block_znq5_sm, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_znq_local(n, s, bs, vx, vy, nr, nc, 4, nullptr, 0, 0, nullptr, 4, 4);
}

template <> void gemm<block_znq6_sm, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_znq_local(n, s, bs, vx, vy, nr, nc, 4, nullptr, 0, 0, nullptr, 5, 4);
}

template <> void gemm<block_znq7_sm, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_znq_local(n, s, bs, vx, vy, nr, nc, 4, nullptr, 0, 0, nullptr, 6, 4);
}

template <> void gemm<block_znq2_m, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_znq2_m_8x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_znq2_l, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_znq_local(n, s, bs, vx, vy, nr, nc, 8, nullptr, 0, 0);
}

template <> void gemm<block_znq3_s, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_znq_local(n, s, bs, vx, vy, nr, nc, 4, nullptr, 0, 0);
}

template <> void gemm<block_znq3_m, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_znq3_m_8x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_znq3_l, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_znq_local(n, s, bs, vx, vy, nr, nc, 8, nullptr, 0, 0, nullptr, 3);
}

template <> void gemm<block_znq4_s, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_znq_local(n, s, bs, vx, vy, nr, nc, 4, nullptr, 0, 0, nullptr, 3);
}

template <> void gemm<block_znq4_m, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_znq4_m_8x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_znq4_l, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_znq_local(n, s, bs, vx, vy, nr, nc, 8, nullptr, 0, 0, nullptr, 4);
}

template <> void gemm<block_znq5_s, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_znq_local(n, s, bs, vx, vy, nr, nc, 4, nullptr, 0, 0, nullptr, 4);
}

template <> void gemm<block_znq5_m, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_znq_local(n, s, bs, vx, vy, nr, nc, 16, nullptr, 0, 0, nullptr, 5);
}

template <> void gemm<block_znq5_l, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_znq_local(n, s, bs, vx, vy, nr, nc, 8, nullptr, 0, 0, nullptr, 5);
}

template <> void gemm<block_znq6_s, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_znq_local(n, s, bs, vx, vy, nr, nc, 4, nullptr, 0, 0, nullptr, 5);
}

template <> void gemm<block_znq6_m, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_znq_local(n, s, bs, vx, vy, nr, nc, 16, nullptr, 0, 0, nullptr, 6);
}

template <> void gemm<block_znq6_l, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_znq_local(n, s, bs, vx, vy, nr, nc, 8, nullptr, 0, 0, nullptr, 6);
}

template <> void gemm<block_znq7_s, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_znq_local(n, s, bs, vx, vy, nr, nc, 4, nullptr, 0, 0, nullptr, 6);
}

template <> void gemm<block_znq7_m, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_znq_local(n, s, bs, vx, vy, nr, nc, 16, nullptr, 0, 0, nullptr, 7);
}

template <> void gemm<block_znq7_l, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_znq_local(n, s, bs, vx, vy, nr, nc, 8, nullptr, 0, 0, nullptr, 7);
}
#endif

template <> void gemm<block_mxfp4, 4, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_mxfp4_4x4_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_mxfp4, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_mxfp4_8x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q8_0, 4, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q8_0_4x4_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q8_0, 8, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q8_0_4x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

#if defined __riscv_zvfh
template <> void gemm<block_q4_0, 1, 16, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q4_0_16x1_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q4_K, 1, 16, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q4_K_16x1_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_iq4_nl, 1, 16, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_iq4_nl_16x1_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q8_0, 1, 16, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q8_0_16x1_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q2_K, 1, 16, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q2_K_16x1_q8_K(n, s, bs, vx, vy, nr, nc);
}
#endif

class tensor_traits_base : public ggml::cpu::tensor_traits {
  public:
    virtual int repack(struct ggml_tensor * t, const void * data, size_t data_size) = 0;
};

template <int64_t INTER_SIZE, ggml_type TYPE>
static void repack_activation_rows(const void * const rows[4], void * dst, int64_t n) {
    using block_type = std::conditional_t<TYPE == GGML_TYPE_Q8_0, block_q8_0, block_q8_K>;
    using packed_type = std::conditional_t<TYPE == GGML_TYPE_Q8_0, block_q8_0x4, block_q8_Kx4>;
    constexpr int block_size = TYPE == GGML_TYPE_Q8_0 ? QK8_0 : QK_K;
    auto * out = static_cast<packed_type *>(dst);
    for (int64_t b = 0; b < n / block_size; ++b) {
        for (int r = 0; r < 4; ++r) {
            const auto & in = static_cast<const block_type *>(rows[r])[b];
            out[b].d[r] = in.d;
            for (int j = 0; j < block_size; j += INTER_SIZE) {
                memcpy(out[b].qs + j*4 + r*INTER_SIZE, in.qs + j, INTER_SIZE);
            }
            if constexpr (TYPE == GGML_TYPE_Q8_K) {
                for (int j = 0; j < QK_K / 16; ++j) {
                    const int index = INTER_SIZE == 1 ? j*4 + r : (j/4)*16 + r*4 + j%4;
                    out[b].bsums[index] = in.bsums[j];
                }
            }
        }
    }
}

template <typename BLOC_TYPE, int64_t INTER_SIZE, int64_t NB_COLS, ggml_type PARAM_TYPE> class tensor_traits : public tensor_traits_base {
    static constexpr bool sm_znq = std::is_same_v<BLOC_TYPE, block_znq2_sm> ||
        std::is_same_v<BLOC_TYPE, block_znq3_sm> ||
        std::is_same_v<BLOC_TYPE, block_znq4_sm> ||
        std::is_same_v<BLOC_TYPE, block_znq5_sm> ||
        std::is_same_v<BLOC_TYPE, block_znq6_sm> ||
        std::is_same_v<BLOC_TYPE, block_znq7_sm>;
    static constexpr bool onebit_znq = std::is_same_v<BLOC_TYPE, block_znq2_s> || std::is_same_v<BLOC_TYPE, block_znq2_sm>;
    static constexpr bool local_znq = sm_znq || onebit_znq || std::is_same_v<BLOC_TYPE, block_znq2_l> || std::is_same_v<BLOC_TYPE, block_znq3_s> ||
        std::is_same_v<BLOC_TYPE, block_znq3_l> || std::is_same_v<BLOC_TYPE, block_znq4_s> ||
        std::is_same_v<BLOC_TYPE, block_znq4_l> || std::is_same_v<BLOC_TYPE, block_znq5_s> ||
        std::is_same_v<BLOC_TYPE, block_znq5_m> || std::is_same_v<BLOC_TYPE, block_znq5_l> || std::is_same_v<BLOC_TYPE, block_znq6_s> ||
        std::is_same_v<BLOC_TYPE, block_znq6_m> || std::is_same_v<BLOC_TYPE, block_znq6_l> ||
        std::is_same_v<BLOC_TYPE, block_znq7_s> || std::is_same_v<BLOC_TYPE, block_znq7_m> || std::is_same_v<BLOC_TYPE, block_znq7_l>;
    static constexpr int local_group = (sm_znq || onebit_znq || std::is_same_v<BLOC_TYPE, block_znq3_s> || std::is_same_v<BLOC_TYPE, block_znq4_s> || std::is_same_v<BLOC_TYPE, block_znq5_s> || std::is_same_v<BLOC_TYPE, block_znq6_s> || std::is_same_v<BLOC_TYPE, block_znq7_s>) ? 4 :
        (std::is_same_v<BLOC_TYPE, block_znq5_m> || std::is_same_v<BLOC_TYPE, block_znq6_m> || std::is_same_v<BLOC_TYPE, block_znq7_m>) ? 16 : 8;
    static constexpr int local_bits = onebit_znq ? 1 : (std::is_same_v<BLOC_TYPE, block_znq7_m> || std::is_same_v<BLOC_TYPE, block_znq7_l>) ? 7 :
        (std::is_same_v<BLOC_TYPE, block_znq7_sm> || std::is_same_v<BLOC_TYPE, block_znq6_m> || std::is_same_v<BLOC_TYPE, block_znq6_l> || std::is_same_v<BLOC_TYPE, block_znq7_s>) ? 6 :
        (std::is_same_v<BLOC_TYPE, block_znq6_sm> || std::is_same_v<BLOC_TYPE, block_znq5_m> || std::is_same_v<BLOC_TYPE, block_znq5_l> || std::is_same_v<BLOC_TYPE, block_znq6_s>) ? 5 :
        (std::is_same_v<BLOC_TYPE, block_znq5_sm> || std::is_same_v<BLOC_TYPE, block_znq4_l> || std::is_same_v<BLOC_TYPE, block_znq5_s>) ? 4 :
        (std::is_same_v<BLOC_TYPE, block_znq4_sm> || std::is_same_v<BLOC_TYPE, block_znq3_l> || std::is_same_v<BLOC_TYPE, block_znq4_s>) ? 3 : 2;
    static constexpr int local_selector_bits = sm_znq ? 4 : (local_group == 4 ? 3 : 4);
#if defined(__AVX512VBMI__) && defined(__AVX512VNNI__) && defined(__AVX512VL__) && defined(__AVX512BW__) && defined(__AVX2__)
    static constexpr bool group16_znq = std::is_same_v<BLOC_TYPE, block_znq2_m> || std::is_same_v<BLOC_TYPE, block_znq3_m> || std::is_same_v<BLOC_TYPE, block_znq4_m>;
#else
    static constexpr bool group16_znq = false;
#endif
    static bool prepare_sums(const ggml_tensor * input) {
        return local_znq || (group16_znq && input->ne[1] >= 20);
    }

    bool work_size(int /* n_threads */, const struct ggml_tensor * op, size_t & size) override {
        // not realy a GGML_TYPE_Q8_0 but same size.
        switch (op->op) {
            case GGML_OP_MUL_MAT:
                {
                    const auto * input = op->src[1];
                    const int64_t rows = input->type == PARAM_TYPE ? input->ne[1] - input->ne[1] % 4 : input->ne[1];
                    size = ggml_row_size(PARAM_TYPE, input->ne[0]) * rows * input->ne[2];
                    if (prepare_sums(input)) {
                        size = GGML_PAD(size, sizeof(int32_t)) + sizeof(int32_t) *
                            (input->ne[0] / QK_ZNQ) * input->ne[1] * input->ne[2];
                    }
                    return true;
                }
            case GGML_OP_MUL_MAT_ID:
                {
                    const int64_t ne02 = op->src[0]->ne[2]; // n_as, n_expert
                    const int64_t ne12 = op->src[1]->ne[2]; // n_tokens

                    // ZNQ MoE stores routed activation rows in expert order.
                    size_t activation_size = op->src[1]->type == PARAM_TYPE ? 0 :
                        ggml_row_size(PARAM_TYPE, ggml_nelements(op->src[1]));
                    size_t sums_size = 0;

#if defined(__x86_64__) || defined(__i386__) || defined(_M_IX86) || defined(_M_X64)
                    if constexpr (PARAM_TYPE == GGML_TYPE_Q8_0 && INTER_SIZE == 8 && NB_COLS == 8) {
                        const ggml_type src0_type = op->src[0]->type;
                        if ((src0_type == GGML_TYPE_ZNQ2_S || src0_type == GGML_TYPE_ZNQ2_SM || src0_type == GGML_TYPE_ZNQ3_SM || src0_type == GGML_TYPE_ZNQ4_SM || src0_type == GGML_TYPE_ZNQ5_SM || src0_type == GGML_TYPE_ZNQ6_SM || src0_type == GGML_TYPE_ZNQ7_SM || src0_type == GGML_TYPE_ZNQ2_M || src0_type == GGML_TYPE_ZNQ2_L || src0_type == GGML_TYPE_ZNQ3_S || src0_type == GGML_TYPE_ZNQ3_M || src0_type == GGML_TYPE_ZNQ3_L ||
                             src0_type == GGML_TYPE_ZNQ4_S ||
                             src0_type == GGML_TYPE_ZNQ4_M || src0_type == GGML_TYPE_ZNQ4_L || src0_type == GGML_TYPE_ZNQ5_S || src0_type == GGML_TYPE_ZNQ5_M || src0_type == GGML_TYPE_ZNQ5_L || src0_type == GGML_TYPE_ZNQ6_S || src0_type == GGML_TYPE_ZNQ6_M || src0_type == GGML_TYPE_ZNQ6_L || src0_type == GGML_TYPE_ZNQ7_S || src0_type == GGML_TYPE_ZNQ7_M || src0_type == GGML_TYPE_ZNQ7_L || src0_type == GGML_TYPE_MXFP4) && ne12 > 1) {
                            const int64_t n_ids = op->src[2]->ne[0];
                            const size_t row_size = ggml_row_size(PARAM_TYPE, op->src[1]->ne[0]);
                            const size_t routed_size = row_size * (size_t) n_ids * (size_t) ne12;
                            activation_size = MAX(activation_size, routed_size);
                            const bool reuse_input = op->src[1]->type == GGML_TYPE_F32 && op->src[1]->ne[1] == 1 && n_ids >= 4;
                            if (reuse_input) {
                                activation_size += row_size * (size_t) ne12;
                            }
                            if constexpr (local_znq) {
                                sums_size = sizeof(int32_t) * (op->src[1]->ne[0] / QK_ZNQ) *
                                    (size_t) ne12 * ((size_t) n_ids + (reuse_input ? 1 : 0));
                            }
                        }
                    }
#endif

                    size = GGML_PAD(GGML_PAD(activation_size, sizeof(int32_t)) + sums_size, sizeof(int64_t));

                    const size_t sizeof_mmid_row_mapping = sizeof(int64_t);

                    size += sizeof_mmid_row_mapping*ne02*(ne12 + 1);
                    size += (ne02 + 1)*sizeof(int32_t);
                    size = GGML_PAD(size, sizeof(void *)) + sizeof(void *);

                    return true;
                }
            default:
                // GGML_ABORT("fatal error");
                break;
        }
        return false;
    }

    bool compute_forward(struct ggml_compute_params * params, struct ggml_tensor * op) override {
        switch (op->op) {
            case GGML_OP_MUL_MAT:
                forward_mul_mat(params, op);
                return true;
            case GGML_OP_MUL_MAT_ID:
                forward_mul_mat_id(params, op);
                return true;
            default:
                // GGML_ABORT("fatal error");
                break;
        }
        return false;
    }

    void forward_mul_mat_one_chunk(ggml_compute_params * params,
                                   ggml_tensor *         op,
                                   int64_t               src0_start,
                                   int64_t               src0_end,
                                   int64_t               src1_start,
                                   int64_t               src1_end) {
        const ggml_tensor * src0 = op->src[0];
        const ggml_tensor * src1 = op->src[1];
        ggml_tensor *       dst  = op;

        GGML_TENSOR_BINARY_OP_LOCALS

        const size_t src1_col_stride = ggml_row_size(PARAM_TYPE, ne10);

        GGML_ASSERT(ne03 == 1 && ne13 == 1);
        GGML_ASSERT(ne12 % ne02 == 0);
        const int64_t r2 = ne12 / ne02;

        const int64_t i12 = src1_start / ne1;
        const int64_t i11 = src1_start - i12 * ne1;

        // Determine batch index
        const int64_t i02 = i12 / r2;

        const int64_t i1 = i11;
        const int64_t i2 = i12;

        const char * src0_ptr = (const char *) src0->data + i02 * nb02;
        const int64_t packed_rows = src1->type == PARAM_TYPE ? ne11 - ne11 % 4 : ne11;
        const char * src1_ptr = packed_rows ? (const char *) params->wdata + (i11 + i12 * packed_rows) * src1_col_stride : nullptr;
        char *       dst_ptr  = ((char *) dst->data + (i1 * nb1 + i2 * nb2));

        const int64_t nrows = src1_end - src1_start;
        const int64_t ncols = src0_end - src0_start;

        const int32_t * sums = nullptr;
        if (prepare_sums(src1)) {
            const size_t offset = GGML_PAD(src1_col_stride * packed_rows * ne12, sizeof(int32_t));
            sums = (const int32_t *) ((const char *) params->wdata + offset) + (i12*ne11 + i11)*(ne10/QK_ZNQ);
        }

        // If there are more than three rows in src1, use gemm; otherwise, use gemv.
        if (nrows > 3) {
            GGML_ASSERT(src1_ptr + src1_col_stride * (nrows - nrows % 4) <= (const char *) params->wdata + params->wsize);
            if constexpr (local_znq) {
                ggml_gemm_znq_local(ne00, (float *) dst_ptr + src0_start, nb1 / nb0,
                                    src0_ptr + src0_start * nb01, src1_ptr, nrows - nrows % 4, ncols,
                                    local_group, nullptr, 0, 0, sums, local_bits, local_selector_bits);
            } else {
                bool done = false;
                if constexpr (group16_znq) {
                    if (sums) {
                        done = ggml_gemm_znq_prepared(ne00, (float *) dst_ptr + src0_start, nb1 / nb0,
                            src0_ptr + src0_start*nb01, src1_ptr, nrows - nrows % 4, ncols, src0->type, sums);
                    }
                }
                if (!done) {
                    gemm<BLOC_TYPE, INTER_SIZE, NB_COLS, PARAM_TYPE>(ne00, (float *) dst_ptr + src0_start, nb1 / nb0,
                        src0_ptr + src0_start*nb01, src1_ptr, nrows - nrows % 4, ncols);
                }
            }
        }
        const int tail_start = nrows - nrows % 4;
        if constexpr (local_znq) {
            if (nrows % 4 > 1 && (src1->type != PARAM_TYPE || nb11 == src1_col_stride)) {
                const void * row = src1->type == PARAM_TYPE
                    ? (const char *) src1->data + (i11 + tail_start)*nb11 + i12*nb12
                    : src1_ptr + src1_col_stride*tail_start;
                ggml_gemv_znq_local(ne00, (float *) (dst_ptr + tail_start*nb1) + src0_start, nb1 / nb0,
                                    src0_ptr + src0_start*nb01, row, nrows % 4, ncols,
                                    local_group, sums + tail_start*(ne10/QK_ZNQ), local_bits, local_selector_bits);
                return;
            }
        }
        for (int iter = tail_start; iter < nrows; iter++) {
            const void * row = src1->type == PARAM_TYPE
                ? (const char *) src1->data + (i11 + iter)*nb11 + i12*nb12
                : src1_ptr + src1_col_stride*iter;
            if constexpr (local_znq) {
                ggml_gemv_znq_local(ne00, (float *) (dst_ptr + iter*nb1) + src0_start, ne01,
                                    src0_ptr + src0_start * nb01, row, 1, ncols, local_group, sums + iter*(ne10/QK_ZNQ), local_bits, local_selector_bits);
            } else {
                gemv<BLOC_TYPE, INTER_SIZE, NB_COLS, PARAM_TYPE>(ne00, (float *) (dst_ptr + (iter * nb1)) + src0_start,
                                                                 ne01, src0_ptr + src0_start * nb01,
                                                                 row, 1 /* nrows */, ncols);
            }
        }
    }

    void forward_mul_mat(ggml_compute_params * params, ggml_tensor * op) {
        const ggml_tensor * src0 = op->src[0];
        const ggml_tensor * src1 = op->src[1];
        ggml_tensor *       dst  = op;

        GGML_TENSOR_BINARY_OP_LOCALS

        const int ith = params->ith;
        const int nth = params->nth;

        GGML_ASSERT(ne0 == ne01);
        GGML_ASSERT(ne1 == ne11);
        GGML_ASSERT(ne2 == ne12);
        GGML_ASSERT(ne3 == ne13);

        // dst cannot be transposed or permuted
        GGML_ASSERT(nb0 == sizeof(float));
        GGML_ASSERT(nb0 <= nb1);
        GGML_ASSERT(nb1 <= nb2);
        GGML_ASSERT(nb2 <= nb3);

        // TODO: General batched mul mat for 4D tensors
        // Currently only supports 3D tensors
        GGML_ASSERT(ne03 == 1);
        GGML_ASSERT(ne13 == 1);
        GGML_ASSERT(ne3 == 1);

        GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == PARAM_TYPE);

        GGML_ASSERT(ggml_n_dims(op->src[0]) == 2);
        // GGML_ASSERT(ggml_n_dims(op->src[1]) == 2);

        char *       wdata = static_cast<char *>(params->wdata);
        const size_t nbw1  = ggml_row_size(PARAM_TYPE, ne10);
        const int64_t packed_rows = src1->type == PARAM_TYPE ? ne11 - ne11 % 4 : ne11;
        const size_t nbw2  = nbw1 * packed_rows;

        assert(params->wsize >= nbw2 * ne12);

        int32_t * sums = nullptr;
        if (prepare_sums(src1)) {
            const size_t offset = GGML_PAD(nbw2 * ne12, sizeof(int32_t));
            GGML_ASSERT(params->wsize >= offset + sizeof(int32_t)*(ne10/QK_ZNQ)*ne11*ne12);
            sums = (int32_t *) (wdata + offset);
        }

        const ggml_from_float_t from_float = ggml_get_type_traits_cpu(PARAM_TYPE)->from_float;

        // INFO: Quantization is done in planes to avoid extra complexity in chunking.
        // Flattening dimensions not multiple of INTER_SIZE would require extra handling depending on how
        // the planes are broadcast.
        for (int64_t i12 = 0; i12 < ne12; i12++) {
            char * data_ptr  = (char *) src1->data + i12 * nb12;
            char * wdata_ptr = nbw2 ? wdata + i12 * nbw2 : nullptr;

            for (int64_t i11 = ith * 4; i11 < ne11 - ne11 % 4; i11 += nth * 4) {
                if (src1->type == PARAM_TYPE) {
                    const void * rows[4];
                    for (int r = 0; r < 4; ++r) {
                        rows[r] = data_ptr + (i11 + r)*nb11;
                    }
                    repack_activation_rows<INTER_SIZE, PARAM_TYPE>(rows, wdata_ptr + i11*nbw1, ne10);
                } else {
                    ggml_quantize_mat_t<INTER_SIZE, PARAM_TYPE>((float *) (data_ptr + i11 * nb11),
                                                              (void *) (wdata_ptr + i11 * nbw1), 4, ne10);
                }
                if (prepare_sums(src1)) {
                    ggml_znq_local_prepare_sums(ne10, 4, true, wdata_ptr + i11*nbw1, sums + (i12*ne11 + i11)*(ne10/QK_ZNQ));
                }
            }

            const int64_t i11_processed = ne11 - ne11 % 4;
            for (int64_t i11 = i11_processed + ith; i11 < ne11; i11 += nth) {
                if (src1->type == GGML_TYPE_F32) {
                    from_float((float *) (data_ptr + i11 * nb11), (void *) (wdata_ptr + i11 * nbw1), ne10);
                }
                if (prepare_sums(src1)) {
                    const void * row = src1->type == PARAM_TYPE ? data_ptr + i11*nb11 : wdata_ptr + i11*nbw1;
                    ggml_znq_local_prepare_sums(ne10, 1, false, row, sums + (i12*ne11 + i11)*(ne10/QK_ZNQ));
                }
            }
        }

        // disable for NUMA
        const bool disable_chunking = ggml_is_numa();

        // 4x chunks per thread
        const int64_t nr0 = ggml_nrows(op->src[0]);

        int     nth_scaled  = nth * 4;
        int64_t chunk_size0 = (nr0 + nth_scaled - 1) / nth_scaled;
        int64_t nchunk0     = (nr0 + chunk_size0 - 1) / chunk_size0;

        // src1 is chunked only by full planes.
        // When we flatten we need to address dimensions not multiple of the q8 INTER_SIZE
        // to route them thorugh GEMV.
        // nchunk1 = ne12 also avoids messing the chunking for models with no 3d tensors
        // to avoid affecting their performance
        int64_t nchunk1 = ne12;

        // Ensure minimum chunk size to avoid alignment issues with high thread counts
        // Minimum chunk size should be at least NB_COLS to prevent overlapping chunks after alignment
        const int64_t min_chunk_size = NB_COLS;
        if (nchunk0 > 0 && (nr0 / nchunk0) < min_chunk_size && nr0 >= min_chunk_size) {
            nchunk0 = (nr0 + min_chunk_size - 1) / min_chunk_size;
        }

        int64_t dr0 = (nr0 + nchunk0 - 1) / nchunk0;
        // Only increase nchunk0 to nth if it won't make chunks too small
        if (nth == 1 || ((nchunk0 < nth || disable_chunking) && (nr0 + nth - 1) / nth >= min_chunk_size)) {
            nchunk0 = nth;
            dr0 = (nr0 + nchunk0 - 1) / nchunk0;
        }

        // Ensure nchunk doesn't exceed the number of rows divided by minimum chunk size
        // This prevents creating too many tiny chunks that could overlap after alignment
        const int64_t max_nchunk = (nr0 + min_chunk_size - 1) / min_chunk_size;
        nchunk0                  = MIN(nchunk0, max_nchunk);

        if (ith == 0) {
            // Every thread starts at ith, so the first unprocessed chunk is nth.  This save a bit of coordination right at the start.
            ggml_threadpool_chunk_set(params->threadpool, nth);
        }

        ggml_barrier(params->threadpool);

        // The first chunk comes from our thread_id, the rest will get auto-assigned.
        int current_chunk = ith;

        while (current_chunk < nchunk0 * nchunk1) {
            const int64_t ith0 = current_chunk % nchunk0;
            const int64_t ith1 = current_chunk / nchunk0;

            int64_t src0_start = dr0 * ith0;
            int64_t src0_end   = MIN(src0_start + dr0, nr0);

            // full-plane range for src1
            int64_t src1_start = ith1 * ne11;
            int64_t src1_end = (ith1 + 1) * ne11;

            // Align boundaries to NB_COLS - round up to ensure all data is included
            // The chunk size limiting above ensures chunks are large enough to prevent overlaps
            src0_start = (src0_start % NB_COLS) ? src0_start + NB_COLS - (src0_start % NB_COLS) : src0_start;
            src0_end   = (src0_end % NB_COLS) ? src0_end + NB_COLS - (src0_end % NB_COLS) : src0_end;
            src0_end   = MIN(src0_end, ne01);

            // Make sure current plane is the last one before exiting
            if (src0_start >= src0_end) {
                current_chunk = ggml_threadpool_chunk_add(params->threadpool, 1);
                continue;
            }

            forward_mul_mat_one_chunk(params, dst, src0_start, src0_end, src1_start, src1_end);

            current_chunk = ggml_threadpool_chunk_add(params->threadpool, 1);
        }
    }

    void forward_mul_mat_id(ggml_compute_params * params, ggml_tensor * op) {
        const ggml_tensor * src0 = op->src[0];
        const ggml_tensor * src1 = op->src[1];
        const ggml_tensor * ids  = op->src[2];
        ggml_tensor *       dst  = op;

        GGML_TENSOR_BINARY_OP_LOCALS

        const int ith = params->ith;
        const int nth = params->nth;

        const ggml_from_float_t from_float = ggml_get_type_traits_cpu(PARAM_TYPE)->from_float;

        // we don't support permuted src0 or src1
        GGML_ASSERT(nb00 == ggml_type_size(src0->type));
        GGML_ASSERT(nb10 == ggml_type_size(src1->type));

        // dst cannot be transposed or permuted
        GGML_ASSERT(nb0 == sizeof(float));
        GGML_ASSERT(nb0 <= nb1);
        GGML_ASSERT(nb1 <= nb2);
        GGML_ASSERT(nb2 <= nb3);

        GGML_ASSERT(ne03 == 1);
        GGML_ASSERT(ne13 == 1);
        GGML_ASSERT(ne3  == 1);

        GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == PARAM_TYPE);

        // row groups
        const int n_ids = ids->ne[0]; // n_expert_used
        const int n_as  = ne02;       // n_expert
        const bool use_expert_cache = params->expert_cache != nullptr && ggml_cpu_expert_cache_supports_ids(ids);

        // Thread 0 freezes the batch's hits and launches cached expert work.
        const uint64_t * cached_route_masks = nullptr;
        if (use_expert_cache && ith == 0) {
            cached_route_masks = ggml_backend_cpu_expert_cache_begin(params->expert_cache, op);
            if (cached_route_masks != nullptr && ids->ne[1] <= 1) {
                for (int64_t token = 0; token < ids->ne[1]; ++token) {
                    for (int id = 0; id < n_ids; ++id) {
                        if (cached_route_masks[token] & (UINT64_C(1) << id)) {
                            memset((char *) dst->data + token * nb2 + (size_t) id * nb1, 0, (size_t) ne01 * sizeof(float));
                        }
                    }
                }
            }
        }

        bool use_znq_moe = false;
#if defined(__x86_64__) || defined(__i386__) || defined(_M_IX86) || defined(_M_X64)
        if constexpr (PARAM_TYPE == GGML_TYPE_Q8_0 && INTER_SIZE == 8 && NB_COLS == 8) {
            use_znq_moe = (src0->type == GGML_TYPE_ZNQ2_S || src0->type == GGML_TYPE_ZNQ2_SM || src0->type == GGML_TYPE_ZNQ3_SM || src0->type == GGML_TYPE_ZNQ4_SM || src0->type == GGML_TYPE_ZNQ5_SM || src0->type == GGML_TYPE_ZNQ6_SM || src0->type == GGML_TYPE_ZNQ7_SM || src0->type == GGML_TYPE_ZNQ2_M || src0->type == GGML_TYPE_ZNQ2_L || src0->type == GGML_TYPE_ZNQ3_S || src0->type == GGML_TYPE_ZNQ3_M || src0->type == GGML_TYPE_ZNQ3_L ||
                            src0->type == GGML_TYPE_ZNQ4_S ||
                            src0->type == GGML_TYPE_ZNQ4_M || src0->type == GGML_TYPE_ZNQ4_L || src0->type == GGML_TYPE_ZNQ5_S || src0->type == GGML_TYPE_ZNQ5_M || src0->type == GGML_TYPE_ZNQ5_L || src0->type == GGML_TYPE_ZNQ6_S || src0->type == GGML_TYPE_ZNQ6_M || src0->type == GGML_TYPE_ZNQ6_L || src0->type == GGML_TYPE_ZNQ7_S || src0->type == GGML_TYPE_ZNQ7_M || src0->type == GGML_TYPE_ZNQ7_L || src0->type == GGML_TYPE_MXFP4) && ne12 > 1;
        }
#endif

        const size_t nbw1 = ggml_row_size(PARAM_TYPE, ne10);
        const size_t nbw2 = nbw1*ne11;
        const size_t nbw3 = nbw2*ne12;

        struct mmid_row_mapping {
            int32_t i1;
            int32_t i2;
        };
        static_assert(sizeof(mmid_row_mapping) == 2 * sizeof(int32_t), "unexpected MUL_MAT_ID row-map padding");

        // Reserve the expert-grouped activation stream separately from the row map.
        const size_t routed_q8_size = nbw1 * (size_t) n_ids * (size_t) ne12;
        const bool reuse_znq_input = use_znq_moe && src1->type == GGML_TYPE_F32 && ne11 == 1 && n_ids >= 4;
        const size_t activation_size = (use_znq_moe ? MAX(nbw3, routed_q8_size) :
                                       src1->type == PARAM_TYPE ? 0 : nbw3) +
                                      (reuse_znq_input ? nbw3 : 0);
        const size_t sums_stride = ne10 / QK_ZNQ;
        const size_t sums_size = local_znq && use_znq_moe ?
            sizeof(int32_t) * sums_stride * (size_t) ne12 * ((size_t) n_ids + (reuse_znq_input ? 1 : 0)) : 0;
        const size_t sums_offset = GGML_PAD(activation_size, sizeof(int32_t));
        const size_t mapping_offset = GGML_PAD(sums_offset + sums_size, sizeof(int64_t));
        const size_t active_offset = mapping_offset + (size_t) n_as*(ne12 + 1)*sizeof(mmid_row_mapping);
        const size_t mask_slot_offset = GGML_PAD(active_offset + (size_t) (n_as + 1)*sizeof(int32_t), sizeof(void *));

        GGML_ASSERT(params->wsize >= mask_slot_offset + sizeof(void *));

        auto * wdata          = (char *)params->wdata;
        auto * wdata_src1_end = wdata + mapping_offset;
        auto * routed_sums = sums_size ? (int32_t *) (wdata + sums_offset) : nullptr;
        auto * shared_sums = routed_sums && reuse_znq_input ? routed_sums + (size_t) n_ids * ne12 * sums_stride : nullptr;

        // total of [n_as][ne12 + 1] elements of type mmid_row_mapping (2*int32_t = int64_t)
        auto * matrix_row_counts = (int64_t *) (wdata_src1_end);                                        // [n_as]
        struct mmid_row_mapping * matrix_rows = (struct mmid_row_mapping *) (matrix_row_counts + n_as); // [n_as][ne12]

        auto * active_experts = (int32_t *) (matrix_rows + n_as*ne12); // [n_as], followed by count
        const uint64_t ** cached_mask_slot = (const uint64_t **) (wdata + mask_slot_offset);

        // Broadcast gate/up inputs are shared by all selected experts.
        char * shared_q8 = reuse_znq_input ? wdata + routed_q8_size : nullptr;
        if (reuse_znq_input) {
            for (int64_t i12 = ith; i12 < ne12; i12 += nth) {
                from_float((const float *) ((const char *) src1->data + i12*nb12),
                           shared_q8 + i12*nbw1, ne10);
                if (shared_sums) {
                    ggml_znq_local_prepare_sums(ne10, 1, false, shared_q8 + i12*nbw1, shared_sums + i12*sums_stride);
                }
            }
        }

        const bool defer_decode_quant = use_expert_cache && ids->ne[1] == 1 && !use_znq_moe && src1->type == GGML_TYPE_F32;

        // ZNQ MoE routes activations before packing them into expert-grouped Q8_0 rows.
        if (!use_znq_moe && src1->type == GGML_TYPE_F32 && !defer_decode_quant) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = ith; i11 < ne11; i11 += nth) {
                    from_float((float *)((char *) src1->data + i12 * nb12 + i11 * nb11),
                               (void *)               (wdata + i12 * nbw2 + i11 * nbw1),
                               ne10);
                }
            }
        }

#define MMID_MATRIX_ROW(row_id, i1) matrix_rows[(row_id) * ne12 + (i1)]

        if (ith == 0) {
            int n_active = 0;
            if (ids->ne[1] == 1 && !use_znq_moe) {
                // Decode fast path: skip O(n_as) zeroing/scan for <= n_ids routed experts.
                const uint64_t hit_mask = cached_route_masks != nullptr ? cached_route_masks[0] : 0;
                for (int32_t id = 0; id < n_ids; ++id) {
                    if (hit_mask & (UINT64_C(1) << id)) {
                        continue;
                    }
                    const int32_t i02 =
                        *(const int32_t *) ((const char *) ids->data + id * ids->nb[0]);

                    GGML_ASSERT(i02 == -1 || (i02 >= 0 && i02 < n_as));

                    if (i02 == -1) {
                        memset((char *) dst->data + id*nb1, 0, ne0*sizeof(float));
                        continue;
                    }

                    int found = 0;
                    for (int a = 0; a < n_active; ++a) {
                        if (active_experts[a] == i02) {
                            found = 1;
                            break;
                        }
                    }
                    if (!found) {
                        matrix_row_counts[i02] = 0;
                        active_experts[n_active++] = i02;
                    }
                    MMID_MATRIX_ROW(i02, matrix_row_counts[i02]) = { id, 0 };
                    matrix_row_counts[i02] += 1;
                }
                if (defer_decode_quant && n_active > 0) {
                    if (ne11 == 1) {
                        from_float((float *) src1->data, (void *) wdata, ne10);
                    } else if (ne11 == n_ids && n_active == 1 && matrix_row_counts[active_experts[0]] == 1) {
                        const int i11 = MMID_MATRIX_ROW(active_experts[0], 0).i1;
                        from_float((float *)((char *) src1->data + i11 * nb11),
                                   (void *)               (wdata + i11 * nbw1),
                                   ne10);
                    }
                }
            } else {
                // initialize matrix_row_counts
                memset(matrix_row_counts, 0, n_as * sizeof(int64_t));

                // group rows by src0 matrix
                for (int32_t iid1 = 0; iid1 < ids->ne[1]; ++iid1) {
                    for (int32_t id = 0; id < n_ids; ++id) {
                        if (cached_route_masks != nullptr && (cached_route_masks[iid1] & (UINT64_C(1) << id))) {
                            continue;
                        }
                        const int32_t i02 =
                            *(const int32_t *) ((const char *) ids->data + iid1 * ids->nb[1] + id * ids->nb[0]);

                        GGML_ASSERT(i02 == -1 || (i02 >= 0 && i02 < n_as));

                        if (i02 == -1) {
                            memset((char *) dst->data + id*nb1 + iid1*nb2, 0, ne0*sizeof(float));
                            continue;
                        }

                        MMID_MATRIX_ROW(i02, matrix_row_counts[i02]) = { id, iid1 };
                        matrix_row_counts[i02] += 1;
                    }
                }

                int64_t row_offset = 0;
                for (int cur_a = 0; cur_a < n_as; ++cur_a) {
                    const int64_t count = matrix_row_counts[cur_a];
                    if (count != 0) {
                        active_experts[n_active++] = cur_a;
                    }
                    if (use_znq_moe) {
                        // End offsets serve both activation packing and GEMM scheduling.
                        row_offset += count;
                        matrix_row_counts[cur_a] = row_offset;
                    }
                }
            }
            active_experts[n_as] = n_active;
            *cached_mask_slot = (ids->ne[1] > 1 || defer_decode_quant) ? cached_route_masks : nullptr;

            if (use_znq_moe) {
                // Seed one task per worker before publishing the route map.
                ggml_threadpool_chunk_set(params->threadpool, nth);
            }
        }

        ggml_barrier(params->threadpool);
        const int n_active = active_experts[n_as];

        if (defer_decode_quant) {
            if (n_active == 0) {
                if (ith == 0) {
                    ggml_backend_cpu_expert_cache_end(params->expert_cache, op);
                }
                return;
            }
            const bool already_quantized = (ne11 == 1) ||
                (ne11 == n_ids && n_active == 1 && matrix_row_counts[active_experts[0]] == 1);
            if (!already_quantized) {
                const uint64_t * decode_masks = *cached_mask_slot;
                const uint64_t hit_mask = decode_masks != nullptr ? decode_masks[0] : 0;
                for (int64_t i11 = ith; i11 < ne11; i11 += nth) {
                    if (ne11 == n_ids && (hit_mask & (UINT64_C(1) << i11))) {
                        continue;
                    }
                    from_float((float *)((char *) src1->data + i11 * nb11),
                               (void *)               (wdata + i11 * nbw1),
                               ne10);
                }
                ggml_barrier(params->threadpool);
            }
        }

        const uint64_t * shared_cached_masks = ids->ne[1] > 1 ? *cached_mask_slot : nullptr;
        const bool skip_down_zero = ne11 > 1 && ids->ne[1] > GGML_CPU_EXPERT_CACHE_MAX_TOKENS;
        if (shared_cached_masks != nullptr && !skip_down_zero) {
            for (int64_t token = ith; token < ids->ne[1]; token += nth) {
                const uint64_t mask = shared_cached_masks[token];
                if (mask == 0) {
                    continue;
                }
                for (int id = 0; id < n_ids; ++id) {
                    if (mask & (UINT64_C(1) << id)) {
                        memset((char *) dst->data + token * nb2 + (size_t) id * nb1, 0, (size_t) ne01 * sizeof(float));
                    }
                }
            }
            if (!use_znq_moe) {
                ggml_barrier(params->threadpool);
            }
        }

#if defined(__x86_64__) || defined(__i386__) || defined(_M_IX86) || defined(_M_X64)
        if (use_znq_moe) {
            static_assert(QK8_0 == 32, "ZNQ MoE Q8 packing assumes QK8_0 == 32");
            GGML_ASSERT(ne00 % QK8_0 == 0);

            // Pack routed activation rows directly in expert order.
            int64_t qtask = 0;
            int64_t expert_row_base = 0;
            for (int a = 0; a < n_active; ++a) {
                const int cur_a = active_experts[a];
                const int64_t cne1 = matrix_row_counts[cur_a] - expert_row_base;
                int64_t ir1 = 0;
                for (; ir1 + 3 < cne1; ir1 += 4) {
                    const int64_t task = qtask++;
                    if (task % nth != ith) {
                        continue;
                    }

                    if (reuse_znq_input) {
                        const void * rows[4];
                        for (int r = 0; r < 4; ++r) {
                            const mmid_row_mapping row = MMID_MATRIX_ROW(cur_a, ir1 + r);
                            rows[r] = shared_q8 + row.i2*nbw1;
                            if (routed_sums) {
                                memcpy(routed_sums + (expert_row_base + ir1 + r)*sums_stride,
                                       shared_sums + row.i2*sums_stride, sums_stride*sizeof(int32_t));
                            }
                        }
                        ggml_repack_q8_0_4x8(rows, wdata + (expert_row_base + ir1)*nbw1, ne10);
                        continue;
                    }

                    if (src1->type == PARAM_TYPE) {
                        const void * rows[4];
                        for (int r = 0; r < 4; ++r) {
                            const mmid_row_mapping row = MMID_MATRIX_ROW(cur_a, ir1 + r);
                            rows[r] = (const char *) src1->data + row.i2*nb12 + (row.i1 % ne11)*nb11;
                        }
                        repack_activation_rows<INTER_SIZE, PARAM_TYPE>(rows, wdata + (expert_row_base + ir1)*nbw1, ne10);
                        if (routed_sums) {
                            ggml_znq_local_prepare_sums(ne10, 4, true, wdata + (expert_row_base + ir1)*nbw1,
                                                       routed_sums + (expert_row_base + ir1)*sums_stride);
                        }
                        continue;
                    }

                    const float * xr[4];
                    for (int r = 0; r < 4; ++r) {
                        const mmid_row_mapping row = MMID_MATRIX_ROW(cur_a, ir1 + r);
                        const int64_t i11 = row.i1 % ne11;
                        const int64_t i12 = row.i2;
                        xr[r] = (const float *) ((const char *) src1->data + i12*nb12 + i11*nb11);
                    }
                    ggml_quantize_mat_znq4_m_q8_0_4x8(
                        xr[0], xr[1], xr[2], xr[3],
                        wdata + (expert_row_base + ir1)*nbw1, ne10);
                    if (routed_sums) {
                        ggml_znq_local_prepare_sums(ne10, 4, true, wdata + (expert_row_base + ir1)*nbw1,
                                                   routed_sums + (expert_row_base + ir1)*sums_stride);
                    }
                }
                // Shared-input tails are read directly by GEMV.
                for (; !reuse_znq_input && ir1 < cne1; ++ir1) {
                    const int64_t task = qtask++;
                    if (task % nth != ith) {
                        continue;
                    }
                    const mmid_row_mapping row = MMID_MATRIX_ROW(cur_a, ir1);
                    const int64_t i11 = row.i1 % ne11;
                    const int64_t i12 = row.i2;
                    const auto * row_data = (const char *) src1->data + i12*nb12 + i11*nb11;
                    if (src1->type == PARAM_TYPE) {
                        memcpy(wdata + (expert_row_base + ir1)*nbw1, row_data, nbw1);
                    } else {
                        from_float((const float *) row_data, wdata + (expert_row_base + ir1)*nbw1, ne10);
                    }
                    if (routed_sums) {
                        ggml_znq_local_prepare_sums(ne10, 1, false, wdata + (expert_row_base + ir1)*nbw1,
                                                   routed_sums + (expert_row_base + ir1)*sums_stride);
                    }
                }
                expert_row_base += cne1;
            }

            // All consumers must see the expert-grouped packed rows before GEMM.
            ggml_barrier(params->threadpool);

        }
#endif

#if defined(__x86_64__) || defined(__i386__) || defined(_M_IX86) || defined(_M_X64)
        auto znq_moe_gemm = [&](int n, float * out, size_t dst_bs1, size_t dst_bs2,
                                const int32_t * row_map, const void * weights,
                                const void * activations, int nr, int nc, const int32_t * sums) {
            if constexpr (local_znq) {
                ggml_gemm_znq_local(n, out, 0, weights, activations, nr, nc,
                                    local_group, row_map, dst_bs1, dst_bs2, sums, local_bits, local_selector_bits);
            } else {
                switch (src0->type) {
                    case GGML_TYPE_ZNQ2_M:
                        ggml_gemm_znq2_m_8x8_q8_0_moe(n, out, dst_bs1, dst_bs2, row_map, weights, activations, nr, nc);
                        break;
                    case GGML_TYPE_ZNQ3_M:
                        ggml_gemm_znq3_m_8x8_q8_0_moe(n, out, dst_bs1, dst_bs2, row_map, weights, activations, nr, nc);
                        break;
                    case GGML_TYPE_ZNQ4_M:
                        ggml_gemm_znq4_m_8x8_q8_0_moe(n, out, dst_bs1, dst_bs2, row_map, weights, activations, nr, nc);
                        break;
                    case GGML_TYPE_MXFP4:
                        ggml_gemm_mxfp4_8x8_q8_0_moe(n, out, dst_bs1, dst_bs2, row_map, weights, activations, nr, nc);
                        break;
                    default:
                        GGML_ABORT("invalid ZNQ MoE type");
                }
            }
        };

        if (use_znq_moe) {
            // Schedule work by expert and output tile. Keep a 24-column tail as
            // 16 + 8 so both pieces use the larger kernels.
            constexpr int64_t znq_moe_task_cols = 256;
            GGML_ASSERT(ne01 > 0 && ne01 % NB_COLS == 0);
            GGML_ASSERT(ids->ne[1] == ne12);

            const int64_t n_full_tiles = ne01 / znq_moe_task_cols;
            const int64_t tail_cols = ne01 % znq_moe_task_cols;
            const int64_t tail_tasks = tail_cols == 0 ? 0 : (tail_cols == 24 ? 2 : 1);
            const int64_t tasks_per_expert = n_full_tiles + tail_tasks;

            const size_t dst_bs1 = nb1 / sizeof(float);
            const size_t dst_bs2 = nb2 / sizeof(float);
            const int64_t total_tasks = (int64_t) n_active * tasks_per_expert;

            // Use tile-major ordering for large expert counts.
            const bool znq_tile_major = n_active >= 256;

            int64_t current_task = ith;
            while (current_task < total_tasks) {
                const int active_a = znq_tile_major
                    ? (int) (current_task % n_active)
                    : (int) (current_task / tasks_per_expert);
                const int cur_a = active_experts[active_a];
                const int64_t local_task = znq_tile_major
                    ? current_task / n_active
                    : current_task - (int64_t) active_a * tasks_per_expert;

                int64_t col;
                int tile;
                if (local_task < n_full_tiles) {
                    col = local_task * znq_moe_task_cols;
                    tile = (int) znq_moe_task_cols;
                } else {
                    const int64_t tail_task = local_task - n_full_tiles;
                    col = n_full_tiles * znq_moe_task_cols;
                    if (tail_cols == 24) {
                        tile = tail_task == 0 ? 16 : 8;
                        if (tail_task != 0) {
                            col += 16;
                        }
                    } else {
                        GGML_ASSERT(tail_task == 0 && tail_cols > 0);
                        tile = (int) tail_cols;
                    }
                }

                const int64_t expert_row_begin = cur_a > 0 ? matrix_row_counts[cur_a - 1] : 0;
                const int64_t expert_row_end = matrix_row_counts[cur_a];
                const int64_t nr1 = expert_row_end - expert_row_begin;

                if (nr1 > 0) {
                    const char * src0_cur = (const char *) src0->data + cur_a*nb02;
                    const char * expert_q8 = wdata + expert_row_begin*nbw1;
                    const int64_t gemm_rows = nr1 - nr1 % 4;

                    if (gemm_rows > 0) {
                        const int32_t * row_map =
                            reinterpret_cast<const int32_t *>(&MMID_MATRIX_ROW(cur_a, 0));
                        znq_moe_gemm(
                            ne00, (float *) dst->data + col, dst_bs1, dst_bs2, row_map,
                            src0_cur + col*nb01, expert_q8, (int) gemm_rows, tile,
                            routed_sums ? routed_sums + expert_row_begin*sums_stride : nullptr);
                    }

                    // Reuse weight decoding across the unpacked two/three-row tail.
                    int64_t ir1 = gemm_rows;
                    if constexpr (local_znq) {
                        if (reuse_znq_input && ir1 < nr1) {
                            const int32_t * row_map =
                                reinterpret_cast<const int32_t *>(&MMID_MATRIX_ROW(cur_a, ir1));
                            ggml_gemv_znq_local_moe(ne00, (float *) dst->data + col, dst_bs1, dst_bs2, row_map,
                                src0_cur + col*nb01, shared_q8, nr1 - ir1, tile, local_group, shared_sums, local_bits, local_selector_bits);
                            ir1 = nr1;
                        }
                    }
                    if (src0->type == GGML_TYPE_ZNQ3_M && reuse_znq_input && ir1 < nr1) {
                        const int32_t * row_map =
                            reinterpret_cast<const int32_t *>(&MMID_MATRIX_ROW(cur_a, ir1));
                        ggml_gemv_znq3_m_8x8_q8_0_moe(
                            ne00, (float *) dst->data + col, dst_bs1, dst_bs2, row_map,
                            src0_cur + col*nb01, shared_q8, (int) (nr1 - ir1), tile);
                        ir1 = nr1;
                    } else if ((local_znq || src0->type == GGML_TYPE_ZNQ3_M) && nr1 - ir1 > 1 && tile >= 16) {
                        float tail[3 * znq_moe_task_cols];
                        const int tail_rows = (int) (nr1 - ir1);
                        if constexpr (local_znq) {
                            ggml_gemv_znq_local(ne00, tail, tile, src0_cur + col*nb01, expert_q8 + ir1*nbw1,
                                tail_rows, tile, local_group, routed_sums + (expert_row_begin + ir1)*sums_stride, local_bits, local_selector_bits);
                        } else {
                            ggml_gemv_znq3_m_8x8_q8_0(
                                ne00, tail, tile, src0_cur + col*nb01, expert_q8 + ir1*nbw1, tail_rows, tile);
                        }
                        for (int r = 0; r < tail_rows; ++r) {
                            const mmid_row_mapping row = MMID_MATRIX_ROW(cur_a, ir1 + r);
                            float * out = (float *) ((char *) dst->data + row.i1*nb1 + row.i2*nb2);
                            memcpy(out + col, tail + r*tile, tile*sizeof(float));
                        }
                        ir1 = nr1;
                    }

                    // Up to three rows remain outside block_q8_0x4.
                    for (; ir1 < nr1; ++ir1) {
                        const mmid_row_mapping row = MMID_MATRIX_ROW(cur_a, ir1);
                        const char * src1_col = reuse_znq_input ? shared_q8 + row.i2*nbw1 : expert_q8 + ir1*nbw1;
                        float * out = (float *) ((char *) dst->data + row.i1*nb1 + row.i2*nb2);
                        if constexpr (local_znq) {
                            const int32_t * sums = reuse_znq_input ? shared_sums + row.i2*sums_stride :
                                routed_sums + (expert_row_begin + ir1)*sums_stride;
                            ggml_gemv_znq_local(ne00, out + col, ne01, src0_cur + col*nb01, src1_col,
                                                1, tile, local_group, sums, local_bits, local_selector_bits);
                        } else {
                            gemv<BLOC_TYPE, INTER_SIZE, NB_COLS, PARAM_TYPE>(
                                ne00, out + col, ne01,
                                src0_cur + col*nb01, src1_col, 1, tile);
                        }
                    }
                }

                current_task = ggml_threadpool_chunk_add(params->threadpool, 1);
            }

            if (use_expert_cache) {
                ggml_barrier(params->threadpool);
                if (ids->ne[1] > GGML_CPU_EXPERT_CACHE_MAX_TOKENS) {
                    if (ith == 0) {
                        ggml_backend_cpu_expert_cache_wait(params->expert_cache, op);
                    }
                    ggml_barrier(params->threadpool);
                    ggml_backend_cpu_expert_cache_scatter(params->expert_cache, op, ith, nth);
                    ggml_barrier(params->threadpool);
                }
                if (ith == 0) {
                    ggml_backend_cpu_expert_cache_end(params->expert_cache, op);
                }
            }
            return;
        }
#endif

        // compute each matrix multiplication in sequence
        int64_t expert_row_base = 0;
        for (int a = 0; a < n_active; ++a) {
            const int cur_a = active_experts[a];
            const int64_t cne1 = matrix_row_counts[cur_a];

            const auto * src0_cur = (const char *) src0->data + cur_a*nb02;

            //const int64_t nr0 = ne01; // src0 rows
            const int64_t nr1 = cne1; // src1 rows

            const char * expert_q8 = use_znq_moe ? wdata + expert_row_base*nbw1 : nullptr;

            int64_t src0_cur_start = (ith * ne01) / nth;
            int64_t src0_cur_end   = ((ith + 1) * ne01) / nth;

            // Align boundaries to NB_COLS - round up to ensure all data is included
            src0_cur_start = (src0_cur_start % NB_COLS) ? src0_cur_start + NB_COLS - (src0_cur_start % NB_COLS) : src0_cur_start;
            src0_cur_end   = (src0_cur_end   % NB_COLS) ? src0_cur_end   + NB_COLS - (src0_cur_end   % NB_COLS) : src0_cur_end;
            if (src0_cur_end > ne01) {
                src0_cur_end = ne01;
            }

            if (src0_cur_start >= src0_cur_end) {
                break;
            }

            int64_t ir1 = 0;

#if defined(__x86_64__) || defined(__i386__) || defined(_M_IX86) || defined(_M_X64)
            if (use_znq_moe) {
                const int64_t gemm_rows = nr1 - nr1 % 4;

                if (gemm_rows > 0) {
                    // Store GEMM results directly in routed destination rows.
                    const int32_t * row_map = reinterpret_cast<const int32_t *>(&MMID_MATRIX_ROW(cur_a, 0));
                    const size_t dst_bs1 = nb1 / sizeof(float);
                    const size_t dst_bs2 = nb2 / sizeof(float);

                    for (int64_t col = src0_cur_start; col < src0_cur_end; ) {
                        const int64_t remaining = src0_cur_end - col;
                        const int tile = remaining >= 32 ? 32 : remaining >= 16 ? 16 : 8;
                        GGML_ASSERT(tile <= remaining && tile % NB_COLS == 0);

                        znq_moe_gemm(
                            ne00, (float *) dst->data + col, dst_bs1, dst_bs2, row_map,
                            src0_cur + col*nb01, expert_q8, (int) gemm_rows, tile, nullptr);
                        col += tile;
                    }
                    ir1 = gemm_rows;
                }
            }
#endif

            // The expert-grouped tail remains ordinary Q8_0 blocks.
            for (; ir1 < nr1; ++ir1) {
                struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, ir1);

                const int id = row_mapping.i1;  // selected expert index

                const int64_t i11 = id % ne11;
                const int64_t i12 = row_mapping.i2;  // row index in src1

                const int64_t i1 = id;               // selected expert index
                const int64_t i2 = i12;              // row

                const auto * src1_col = use_znq_moe
                    ? expert_q8 + ir1*nbw1
                    : src1->type == PARAM_TYPE
                        ? (const char *) src1->data + i11*nb11 + i12*nb12
                        : (const char *) wdata + (i11*nbw1 + i12*nbw2);

                gemv<BLOC_TYPE, INTER_SIZE, NB_COLS, PARAM_TYPE>(
                    ne00, (float *) ((char *) dst->data + (i1 * nb1 + i2 * nb2)) + src0_cur_start, ne01,
                    src0_cur + src0_cur_start * nb01, src1_col, 1, src0_cur_end - src0_cur_start);
            }

            expert_row_base += cne1;
        }

        if (use_expert_cache) {
            ggml_barrier(params->threadpool);
            if (ids->ne[1] > GGML_CPU_EXPERT_CACHE_MAX_TOKENS) {
                if (ith == 0) {
                    ggml_backend_cpu_expert_cache_wait(params->expert_cache, op);
                }
                ggml_barrier(params->threadpool);
                ggml_backend_cpu_expert_cache_scatter(params->expert_cache, op, ith, nth);
                ggml_barrier(params->threadpool);
            }
            if (ith == 0) {
                ggml_backend_cpu_expert_cache_end(params->expert_cache, op);
            }
        }

#undef MMID_MATRIX_ROW
    }

    int repack(struct ggml_tensor * t, const void * data, size_t data_size) override {
        GGML_LOG_DEBUG("%s: repack tensor %s with %s_%dx%d\n", __func__, t->name, ggml_type_name(t->type),
                       (int) NB_COLS, (int) INTER_SIZE);
        return ggml::cpu::repack::repack<BLOC_TYPE, INTER_SIZE, NB_COLS>(t, data, data_size);
    }

    int repack_col_align() const override {
        return NB_COLS;
    }

    int repack_one(struct ggml_tensor * t, const void * data, size_t data_size) const override {
        return ggml::cpu::repack::repack<BLOC_TYPE, INTER_SIZE, NB_COLS>(t, data, data_size);
    }

    bool gemv_one(const struct ggml_tensor * src0, const void * expert_data, bool is_repacked, bool repack_in_place,
                  const void * src1_q, enum ggml_type src1_q_type,
                  float * dst_row, int64_t col_start, int64_t col_end) const override {
        if (src1_q_type != PARAM_TYPE) {
            return false;
        }
        if (col_start >= col_end) {
            return true;
        }
        const int64_t nc = col_end - col_start;
        if ((nc % NB_COLS) != 0) {
            return false;
        }
        const char * vx = (const char *) expert_data + col_start * src0->nb[1];
        thread_local std::vector<uint8_t> tl_rep;
        if (!is_repacked) {
            const size_t slice_bytes = (size_t) nc * src0->nb[1];
            if (!repack_in_place && tl_rep.size() < slice_bytes) {
                tl_rep.resize(slice_bytes);
            }
            struct ggml_tensor slice = *src0;
            slice.ne[1] = nc;
            slice.ne[2] = 1;
            slice.ne[3] = 1;
            slice.nb[2] = slice_bytes;
            slice.nb[3] = slice_bytes;
            slice.data  = repack_in_place ? const_cast<char *>(vx) : (void *) tl_rep.data();
            if (ggml::cpu::repack::repack<BLOC_TYPE, INTER_SIZE, NB_COLS>(&slice, vx, slice_bytes) != 0) {
                return false;
            }
            if (!repack_in_place) {
                vx = (const char *) tl_rep.data();
            }
        }
        gemv<BLOC_TYPE, INTER_SIZE, NB_COLS, PARAM_TYPE>(
            (int) src0->ne[0], dst_row + col_start, (size_t) src0->ne[1],
            vx, src1_q, 1, (int) nc);
        return true;
    }

    bool gemm_rows(const struct ggml_tensor * src0, const void * expert_data, bool is_repacked, bool repack_in_place,
                   const void * src1_q_base, size_t nb11_q, size_t nb12_q, int64_t ne11,
                   enum ggml_type src1_q_type, const int32_t * row_map, int64_t cne1,
                   float * dst_data, size_t dst_nb1, size_t dst_nb2,
                   int64_t col_start, int64_t col_end) const override {
        if (src1_q_type != PARAM_TYPE) {
            return false;
        }
        if (col_start >= col_end || cne1 <= 0) {
            return true;
        }
        const int64_t nc = col_end - col_start;
        if ((nc % NB_COLS) != 0) {
            return false;
        }

        const char * vx = (const char *) expert_data + col_start * src0->nb[1];
        thread_local std::vector<uint8_t> tl_rep;
        if (!is_repacked) {
            const size_t slice_bytes = (size_t) nc * src0->nb[1];
            if (!repack_in_place && tl_rep.size() < slice_bytes) {
                tl_rep.resize(slice_bytes);
            }
            struct ggml_tensor slice = *src0;
            slice.ne[1] = nc;
            slice.ne[2] = 1;
            slice.ne[3] = 1;
            slice.nb[2] = slice_bytes;
            slice.nb[3] = slice_bytes;
            slice.data  = repack_in_place ? const_cast<char *>(vx) : (void *) tl_rep.data();
            if (ggml::cpu::repack::repack<BLOC_TYPE, INTER_SIZE, NB_COLS>(&slice, vx, slice_bytes) != 0) {
                return false;
            }
            if (!repack_in_place) {
                vx = (const char *) tl_rep.data();
            }
        }

        int64_t ir1 = 0;
        using packed_act_t = std::conditional_t<PARAM_TYPE == GGML_TYPE_Q8_0, block_q8_0x4, block_q8_Kx4>;
        constexpr int act_block_k = (PARAM_TYPE == GGML_TYPE_Q8_0) ? QK8_0 : QK_K;
        thread_local std::vector<uint8_t> tl_vy;
        thread_local std::vector<float>   tl_out;
        thread_local std::vector<int32_t> tl_sums;
        const size_t vy_stride   = (size_t) (src0->ne[0] / act_block_k) * sizeof(packed_act_t);
        const size_t sums_stride = (size_t) (src0->ne[0] / QK_ZNQ);
        const size_t dst_bs1     = dst_nb1 / sizeof(float);
        const size_t dst_bs2     = dst_nb2 / sizeof(float);
        const int64_t gemm_nr    = cne1 - (cne1 % 4);

        if (gemm_nr >= 4) {
            const size_t total_vy = (size_t) (gemm_nr / 4) * vy_stride;
            if (tl_vy.size() < total_vy) {
                tl_vy.resize(total_vy);
            }
#if defined(__x86_64__) || defined(__i386__) || defined(_M_IX86) || defined(_M_X64)
            if constexpr (local_znq) {
                if (tl_sums.size() < (size_t) gemm_nr * sums_stride) {
                    tl_sums.resize((size_t) gemm_nr * sums_stride);
                }
            }
#endif
            for (int64_t r0 = 0; r0 < gemm_nr; r0 += 4) {
                const void * ptrs[4];
                for (int r = 0; r < 4; ++r) {
                    const int32_t i1  = row_map[2 * (r0 + r) + 0];
                    const int32_t i12 = row_map[2 * (r0 + r) + 1];
                    const int64_t i11 = i1 % ne11;
                    ptrs[r] = (const char *) src1_q_base + i11 * nb11_q + i12 * nb12_q;
                }
                uint8_t * vy_chunk = tl_vy.data() + (size_t) (r0 / 4) * vy_stride;
#if defined(__x86_64__) || defined(__i386__) || defined(_M_IX86) || defined(_M_X64)
                if constexpr (PARAM_TYPE == GGML_TYPE_Q8_0 && INTER_SIZE == 8) {
                    ggml_repack_q8_0_4x8(ptrs, vy_chunk, src0->ne[0]);
                } else {
                    repack_activation_rows<INTER_SIZE, PARAM_TYPE>(ptrs, vy_chunk, src0->ne[0]);
                }
                if constexpr (local_znq) {
                    ggml_znq_local_prepare_sums(src0->ne[0], 4, true, vy_chunk, tl_sums.data() + (size_t) r0 * sums_stride);
                }
#else
                repack_activation_rows<INTER_SIZE, PARAM_TYPE>(ptrs, vy_chunk, src0->ne[0]);
#endif
            }

            bool handled_direct = false;
#if defined(__x86_64__) || defined(__i386__) || defined(_M_IX86) || defined(_M_X64)
            if constexpr (PARAM_TYPE == GGML_TYPE_Q8_0 && INTER_SIZE == 8) {
                const bool is_znq_m = (src0->type == GGML_TYPE_ZNQ2_M || src0->type == GGML_TYPE_ZNQ3_M || src0->type == GGML_TYPE_ZNQ4_M || src0->type == GGML_TYPE_MXFP4);
                if (local_znq || is_znq_m) {
                    float * out_tile = dst_data + col_start;
                    if constexpr (local_znq) {
                        ggml_gemm_znq_local((int) src0->ne[0], out_tile, 0, vx, tl_vy.data(),
                                            (int) gemm_nr, (int) nc, local_group, row_map, dst_bs1, dst_bs2,
                                            tl_sums.data(), local_bits, local_selector_bits);
                    } else if (src0->type == GGML_TYPE_ZNQ2_M) {
                        ggml_gemm_znq2_m_8x8_q8_0_moe((int) src0->ne[0], out_tile, dst_bs1, dst_bs2,
                                                      row_map, vx, tl_vy.data(), (int) gemm_nr, (int) nc);
                    } else if (src0->type == GGML_TYPE_ZNQ3_M) {
                        ggml_gemm_znq3_m_8x8_q8_0_moe((int) src0->ne[0], out_tile, dst_bs1, dst_bs2,
                                                      row_map, vx, tl_vy.data(), (int) gemm_nr, (int) nc);
                    } else if (src0->type == GGML_TYPE_MXFP4) {
                        ggml_gemm_mxfp4_8x8_q8_0_moe((int) src0->ne[0], out_tile, dst_bs1, dst_bs2,
                                                     row_map, vx, tl_vy.data(), (int) gemm_nr, (int) nc);
                    } else {
                        ggml_gemm_znq4_m_8x8_q8_0_moe((int) src0->ne[0], out_tile, dst_bs1, dst_bs2,
                                                      row_map, vx, tl_vy.data(), (int) gemm_nr, (int) nc);
                    }
                    handled_direct = true;
                }
            }
#endif
            if (!handled_direct) {
                if (tl_out.size() < (size_t) (gemm_nr * nc)) {
                    tl_out.resize((size_t) (gemm_nr * nc));
                }
                gemm<BLOC_TYPE, INTER_SIZE, NB_COLS, PARAM_TYPE>(
                    (int) src0->ne[0], tl_out.data(), (size_t) nc,
                    vx, tl_vy.data(), (int) gemm_nr, (int) nc);
                for (int64_t r = 0; r < gemm_nr; ++r) {
                    const int32_t i1  = row_map[2 * r + 0];
                    const int32_t i12 = row_map[2 * r + 1];
                    float * dst_row = (float *) ((char *) dst_data + (size_t) i1 * dst_nb1 + (size_t) i12 * dst_nb2);
                    memcpy(dst_row + col_start, tl_out.data() + (size_t) r * (size_t) nc, (size_t) nc * sizeof(float));
                }
            }
            ir1 = gemm_nr;
        }

#if defined(__x86_64__) || defined(__i386__) || defined(_M_IX86) || defined(_M_X64)
        if constexpr (PARAM_TYPE == GGML_TYPE_Q8_0 && INTER_SIZE == 8) {
            // Multi-row tail (2 or 3 remaining rows): decode weights ONCE across all tail rows
            const int64_t tail_rows = cne1 - ir1;
            if (src0->type == GGML_TYPE_ZNQ3_M && ne11 == 1 && tail_rows > 1 && nc >= 16) {
                ggml_gemv_znq3_m_8x8_q8_0_moe(
                    (int) src0->ne[0], dst_data + col_start, dst_bs1, dst_bs2,
                    row_map + 2 * ir1, vx, src1_q_base, (int) tail_rows, (int) nc);
                ir1 = cne1;
            } else if ((local_znq || src0->type == GGML_TYPE_ZNQ3_M) && tail_rows > 1 && nc >= 16) {
                const size_t row_q8_bytes = (size_t) (src0->ne[0] / QK8_0) * sizeof(block_q8_0);
                if (tl_vy.size() < (size_t) tail_rows * row_q8_bytes) {
                    tl_vy.resize((size_t) tail_rows * row_q8_bytes);
                }
                if (tl_out.size() < (size_t) (tail_rows * nc)) {
                    tl_out.resize((size_t) (tail_rows * nc));
                }
                for (int64_t r = 0; r < tail_rows; ++r) {
                    const int32_t i1  = row_map[2 * (ir1 + r) + 0];
                    const int32_t i12 = row_map[2 * (ir1 + r) + 1];
                    const int64_t i11 = i1 % ne11;
                    const void * src1_col = (const char *) src1_q_base + i11 * nb11_q + i12 * nb12_q;
                    memcpy(tl_vy.data() + (size_t) r * row_q8_bytes, src1_col, row_q8_bytes);
                }
                if constexpr (local_znq) {
                    if (tl_sums.size() < (size_t) tail_rows * sums_stride) {
                        tl_sums.resize((size_t) tail_rows * sums_stride);
                    }
                    ggml_znq_local_prepare_sums(src0->ne[0], (int) tail_rows, false, tl_vy.data(), tl_sums.data());
                    ggml_gemv_znq_local((int) src0->ne[0], tl_out.data(), (int) nc, vx, tl_vy.data(),
                                        (int) tail_rows, (int) nc, local_group, tl_sums.data(), local_bits, local_selector_bits);
                } else {
                    ggml_gemv_znq3_m_8x8_q8_0((int) src0->ne[0], tl_out.data(), (int) nc, vx, tl_vy.data(), (int) tail_rows, (int) nc);
                }
                for (int64_t r = 0; r < tail_rows; ++r) {
                    const int32_t i1  = row_map[2 * (ir1 + r) + 0];
                    const int32_t i12 = row_map[2 * (ir1 + r) + 1];
                    float * dst_row = (float *) ((char *) dst_data + (size_t) i1 * dst_nb1 + (size_t) i12 * dst_nb2);
                    memcpy(dst_row + col_start, tl_out.data() + (size_t) r * (size_t) nc, (size_t) nc * sizeof(float));
                }
                ir1 = cne1;
            }
        }
#endif
        for (; ir1 < cne1; ++ir1) {
            const int32_t i1  = row_map[2 * ir1 + 0];
            const int32_t i12 = row_map[2 * ir1 + 1];
            const int64_t i11 = i1 % ne11;
            const void * src1_col = (const char *) src1_q_base + i11 * nb11_q + i12 * nb12_q;
            float * dst_row = (float *) ((char *) dst_data + (size_t) i1 * dst_nb1 + (size_t) i12 * dst_nb2);
            gemv<BLOC_TYPE, INTER_SIZE, NB_COLS, PARAM_TYPE>(
                (int) src0->ne[0], dst_row + col_start, (size_t) src0->ne[1],
                vx, src1_col, 1, (int) nc);
        }
        return true;
    }
};

}  // namespace ggml::cpu::repack

static const ggml::cpu::tensor_traits * ggml_repack_get_optimal_repack_type(const struct ggml_tensor * cur) {
    // instance for Q1_0
    static const ggml::cpu::repack::tensor_traits<block_q1_0, 4, 4, GGML_TYPE_Q8_0> q1_0_4x4_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_q1_0, 8, 4, GGML_TYPE_Q8_0> q1_0_4x8_q8_0;

    // instance for Q4
    static const ggml::cpu::repack::tensor_traits<block_q4_0, 4, 4, GGML_TYPE_Q8_0> q4_0_4x4_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_q4_0, 8, 4, GGML_TYPE_Q8_0> q4_0_4x8_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_q4_0, 8, 8, GGML_TYPE_Q8_0> q4_0_8x8_q8_0;

    // instance for Q4_K
    static const ggml::cpu::repack::tensor_traits<block_q4_K, 4, 8, GGML_TYPE_Q8_K> q4_K_8x4_q8_K;
    static const ggml::cpu::repack::tensor_traits<block_q4_K, 8, 8, GGML_TYPE_Q8_K> q4_K_8x8_q8_K;

    // instance for Q5_K
    static const ggml::cpu::repack::tensor_traits<block_q5_K, 4, 8, GGML_TYPE_Q8_K> q5_K_8x4_q8_K;
    static const ggml::cpu::repack::tensor_traits<block_q5_K, 8, 8, GGML_TYPE_Q8_K> q5_K_8x8_q8_K;

    // instance for Q6_K
    static const ggml::cpu::repack::tensor_traits<block_q6_K, 4, 8, GGML_TYPE_Q8_K> q6_K_8x4_q8_K;
    static const ggml::cpu::repack::tensor_traits<block_q6_K, 8, 8, GGML_TYPE_Q8_K> q6_K_8x8_q8_K;

    // instance for Q2
    static const ggml::cpu::repack::tensor_traits<block_q2_K, 8, 8, GGML_TYPE_Q8_K> q2_K_8x8_q8_K;

    // instance for IQ4
    static const ggml::cpu::repack::tensor_traits<block_iq4_nl, 4, 4, GGML_TYPE_Q8_0> iq4_nl_4x4_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_iq4_nl, 8, 8, GGML_TYPE_Q8_0> iq4_nl_8x8_q8_0;

#if defined(__x86_64__) || defined(__i386__) || defined(_M_IX86) || defined(_M_X64)
    static const ggml::cpu::repack::tensor_traits<block_znq2_s, 8, 8, GGML_TYPE_Q8_0> znq2_s_8x8_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_znq2_sm, 8, 8, GGML_TYPE_Q8_0> znq2_sm_8x8_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_znq3_sm, 8, 8, GGML_TYPE_Q8_0> znq3_sm_8x8_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_znq4_sm, 8, 8, GGML_TYPE_Q8_0> znq4_sm_8x8_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_znq5_sm, 8, 8, GGML_TYPE_Q8_0> znq5_sm_8x8_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_znq6_sm, 8, 8, GGML_TYPE_Q8_0> znq6_sm_8x8_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_znq7_sm, 8, 8, GGML_TYPE_Q8_0> znq7_sm_8x8_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_znq2_m, 8, 8, GGML_TYPE_Q8_0> znq2_m_8x8_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_znq2_l, 8, 8, GGML_TYPE_Q8_0> znq2_l_8x8_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_znq3_s, 8, 8, GGML_TYPE_Q8_0> znq3_s_8x8_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_znq3_m, 8, 8, GGML_TYPE_Q8_0> znq3_m_8x8_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_znq3_l, 8, 8, GGML_TYPE_Q8_0> znq3_l_8x8_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_znq4_s, 8, 8, GGML_TYPE_Q8_0> znq4_s_8x8_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_znq4_m, 8, 8, GGML_TYPE_Q8_0> znq4_m_8x8_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_znq4_l, 8, 8, GGML_TYPE_Q8_0> znq4_l_8x8_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_znq5_s, 8, 8, GGML_TYPE_Q8_0> znq5_s_8x8_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_znq5_m, 8, 8, GGML_TYPE_Q8_0> znq5_m_8x8_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_znq5_l, 8, 8, GGML_TYPE_Q8_0> znq5_l_8x8_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_znq6_s, 8, 8, GGML_TYPE_Q8_0> znq6_s_8x8_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_znq6_m, 8, 8, GGML_TYPE_Q8_0> znq6_m_8x8_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_znq6_l, 8, 8, GGML_TYPE_Q8_0> znq6_l_8x8_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_znq7_s, 8, 8, GGML_TYPE_Q8_0> znq7_s_8x8_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_znq7_m, 8, 8, GGML_TYPE_Q8_0> znq7_m_8x8_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_znq7_l, 8, 8, GGML_TYPE_Q8_0> znq7_l_8x8_q8_0;
#endif

    // instance for MXFP4
    static const ggml::cpu::repack::tensor_traits<block_mxfp4, 4, 4, GGML_TYPE_Q8_0> mxfp4_4x4_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_mxfp4, 8, 8, GGML_TYPE_Q8_0> mxfp4_8x8_q8_0;

    // instance for Q8_0
    static const ggml::cpu::repack::tensor_traits<block_q8_0, 4, 4, GGML_TYPE_Q8_0> q8_0_4x4_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_q8_0, 8, 4, GGML_TYPE_Q8_0> q8_0_4x8_q8_0;

    // instances for RISC-V
    //
    // These implement outer-product style matrix multiplication kernels with
    // an interleave of 1.
#if defined __riscv_zvfh
    static const ggml::cpu::repack::tensor_traits<block_q4_0, 1, 16, GGML_TYPE_Q8_0> q4_0_16x1_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_q4_K, 1, 16, GGML_TYPE_Q8_K> q4_K_16x1_q8_K;
    static const ggml::cpu::repack::tensor_traits<block_iq4_nl, 1, 16, GGML_TYPE_Q8_0> iq4_nl_16x1_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_q8_0, 1, 16, GGML_TYPE_Q8_0> q8_0_16x1_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_q2_K, 1, 16, GGML_TYPE_Q8_K> q2_K_16x1_q8_K;
#endif

    if (cur->type == GGML_TYPE_Q4_0) {
        if (ggml_cpu_has_avx2() || (ggml_cpu_has_sve() && ggml_cpu_has_matmul_int8() && ggml_cpu_get_sve_cnt() == QK8_0)) {
            if (cur->ne[1] % 8 == 0) {
                return &q4_0_8x8_q8_0;
            }
        }
        if (ggml_cpu_has_neon() && ggml_cpu_has_matmul_int8()) {
            if (cur->ne[1] % 4 == 0) {
                return &q4_0_4x8_q8_0;
            }
        }
        if (ggml_cpu_has_neon() && ggml_cpu_has_dotprod()) {
            if (cur->ne[1] % 4 == 0) {
                return &q4_0_4x4_q8_0;
            }
        }
#if defined(__aarch64__) && !defined(__APPLE__)
        // no dotprod (e.g. Cortex-A53): AArch64 only, on 32-bit ARM the 4x8 kernels run scalar code
        // not on Apple: repacked weights cannot go to BLAS (Accelerate), which is faster there for large batches
        if (ggml_cpu_has_neon() && !ggml_cpu_has_dotprod()) {
            if (cur->ne[1] % 4 == 0) {
                return &q4_0_4x8_q8_0;
            }
        }
#endif
        if (ggml_cpu_has_vxe()) {
            if (cur->ne[1] % 4 == 0) {
                return &q4_0_4x4_q8_0;
            }
        }
        if (ggml_cpu_has_riscv_v()) {
            #if defined __riscv_zvfh
            switch (__riscv_vlenb() * 8) {
                case 128:  { break; } // TODO
                case 256:  { if (cur->ne[1] % 16 == 0) { return &q4_0_16x1_q8_0; } break; }
                case 512:  { break; } // TODO
                case 1024: { break; } // TODO
                default:   { return nullptr; }
            }
            #endif
        }
    } else if (cur->type == GGML_TYPE_Q4_K) {
        if (ggml_cpu_has_avx2()) {
            if (cur->ne[1] % 8 == 0) {
                return &q4_K_8x8_q8_K;
            }
        }
        if (ggml_cpu_has_neon() && ggml_cpu_has_matmul_int8()) {
            if (cur->ne[1] % 8 == 0) {
                return &q4_K_8x8_q8_K;
            }
        }
        if (ggml_cpu_has_neon() && ggml_cpu_has_dotprod()) {
            if (cur->ne[1] % 8 == 0) {
                return &q4_K_8x4_q8_K;
            }
        }
        if (ggml_cpu_has_riscv_v()) {
            #if defined __riscv_zvfh
            switch (__riscv_vlenb() * 8) {
                case 128:  { break; } // TODO
                case 256:  { if (cur->ne[1] % 16 == 0) { return &q4_K_16x1_q8_K; } break; }
                case 512:  { break; } // TODO
                case 1024: { break; } // TODO
                default:   { return nullptr; }
            }
            #endif
        }
    } else if (cur->type == GGML_TYPE_Q2_K) {
        if (ggml_cpu_has_avx512()) {
            if (cur->ne[1] % 8 == 0) {
                return &q2_K_8x8_q8_K;
            }
        }
        if (ggml_cpu_has_riscv_v()) {
            #if defined __riscv_zvfh
            switch (__riscv_vlenb() * 8) {
                case 128:  { break; } // TODO
                case 256:  { if (cur->ne[1] % 16 == 0) { return &q2_K_16x1_q8_K; } break; }
                case 512:  { break; } // TODO
                case 1024: { break; } // TODO
                default:   { return nullptr; }
            }
            #endif
        }
    } else if (cur->type == GGML_TYPE_Q5_K) {
        if (ggml_cpu_has_neon() && ggml_cpu_has_matmul_int8()) {
            if (cur->ne[1] % 8 == 0) {
                return &q5_K_8x8_q8_K;
            }
        }
        if (ggml_cpu_has_neon() && ggml_cpu_has_dotprod()) {
            if (cur->ne[1] % 8 == 0) {
                return &q5_K_8x4_q8_K;
            }
        }
    } else if (cur->type == GGML_TYPE_Q6_K) {
        if (ggml_cpu_has_neon() && ggml_cpu_has_matmul_int8()) {
            if (cur->ne[1] % 8 == 0) {
                return &q6_K_8x8_q8_K;
            }
        }
        if (ggml_cpu_has_neon() && ggml_cpu_has_dotprod()) {
            if (cur->ne[1] % 8 == 0) {
                return &q6_K_8x4_q8_K;
            }
        }
    } else if (cur->type == GGML_TYPE_IQ4_NL) {
        if (ggml_cpu_has_avx2()) {
            if (cur->ne[1] % 8 == 0) {
                return &iq4_nl_8x8_q8_0;
            }
        }
        if (ggml_cpu_has_neon() && ggml_cpu_has_dotprod()) {
            if (cur->ne[1] % 4 == 0) {
                return &iq4_nl_4x4_q8_0;
            }
        }
        if (ggml_cpu_has_riscv_v()) {
            #if defined __riscv_zvfh
            switch (__riscv_vlenb() * 8) {
                case 128:  { break; } // TODO
                case 256:  { if (cur->ne[1] % 16 == 0) { return &iq4_nl_16x1_q8_0; } break; }
                case 512:  { break; } // TODO
                case 1024: { break; } // TODO
                default:   { return nullptr; }
            }
            #endif
        }
#if defined(__x86_64__) || defined(__i386__) || defined(_M_IX86) || defined(_M_X64)
    } else if (cur->type == GGML_TYPE_ZNQ2_M || cur->type == GGML_TYPE_ZNQ2_L || cur->type == GGML_TYPE_ZNQ3_S || cur->type == GGML_TYPE_ZNQ3_L || cur->type == GGML_TYPE_ZNQ4_S) {
        if (ggml_cpu_has_avx512_vbmi() && ggml_cpu_has_avx512_vnni()) {
            if (cur->ne[1] % 8 == 0) {
                if (cur->type == GGML_TYPE_ZNQ2_L) {
                    return &znq2_l_8x8_q8_0;
                }
                if (cur->type == GGML_TYPE_ZNQ3_L) {
                    return &znq3_l_8x8_q8_0;
                }
                if (cur->type == GGML_TYPE_ZNQ3_S) {
                    return &znq3_s_8x8_q8_0;
                }
                if (cur->type == GGML_TYPE_ZNQ4_S) {
                    return &znq4_s_8x8_q8_0;
                }
                return &znq2_m_8x8_q8_0;
            }
        }
    } else if (cur->type == GGML_TYPE_ZNQ2_S) {
        if (ggml_cpu_has_avx512_vbmi() && ggml_cpu_has_avx512_vnni() && cur->ne[1] % 8 == 0) {
            return &znq2_s_8x8_q8_0;
        }
    } else if (cur->type == GGML_TYPE_ZNQ2_SM) {
        if (ggml_cpu_has_avx512_vbmi() && ggml_cpu_has_avx512_vnni() && cur->ne[1] % 8 == 0) {
            return &znq2_sm_8x8_q8_0;
        }
    } else if (cur->type == GGML_TYPE_ZNQ3_SM) {
        if (ggml_cpu_has_avx512_vbmi() && ggml_cpu_has_avx512_vnni() && cur->ne[1] % 8 == 0) {
            return &znq3_sm_8x8_q8_0;
        }
    } else if (cur->type == GGML_TYPE_ZNQ4_SM) {
        if (ggml_cpu_has_avx512_vbmi() && ggml_cpu_has_avx512_vnni() && cur->ne[1] % 8 == 0) {
            return &znq4_sm_8x8_q8_0;
        }
    } else if (cur->type == GGML_TYPE_ZNQ5_SM) {
        if (ggml_cpu_has_avx512_vbmi() && ggml_cpu_has_avx512_vnni() && cur->ne[1] % 8 == 0) {
            return &znq5_sm_8x8_q8_0;
        }
    } else if (cur->type == GGML_TYPE_ZNQ6_SM) {
        if (ggml_cpu_has_avx512_vbmi() && ggml_cpu_has_avx512_vnni() && cur->ne[1] % 8 == 0) {
            return &znq6_sm_8x8_q8_0;
        }
    } else if (cur->type == GGML_TYPE_ZNQ7_SM) {
        if (ggml_cpu_has_avx512_vbmi() && ggml_cpu_has_avx512_vnni() && cur->ne[1] % 8 == 0) {
            return &znq7_sm_8x8_q8_0;
        }
    } else if (cur->type == GGML_TYPE_ZNQ3_M) {
        if (ggml_cpu_has_avx512_vbmi() && ggml_cpu_has_avx512_vnni()) {
            if (cur->ne[1] % 8 == 0) {
                return &znq3_m_8x8_q8_0;
            }
        }
    } else if (cur->type == GGML_TYPE_ZNQ4_M) {
        if (ggml_cpu_has_avx512_vbmi() && ggml_cpu_has_avx512_vnni()) {
            if (cur->ne[1] % 8 == 0) {
                return &znq4_m_8x8_q8_0;
            }
        }
    } else if (cur->type == GGML_TYPE_ZNQ4_L || cur->type == GGML_TYPE_ZNQ5_S) {
        if (ggml_cpu_has_avx512_vbmi() && ggml_cpu_has_avx512_vnni() && cur->ne[1] % 8 == 0) {
            if (cur->type == GGML_TYPE_ZNQ4_L) {
                return &znq4_l_8x8_q8_0;
            }
            return &znq5_s_8x8_q8_0;
        }
    } else if (cur->type == GGML_TYPE_ZNQ5_M) {
        if (ggml_cpu_has_avx512_vbmi() && ggml_cpu_has_avx512_vnni() && cur->ne[1] % 8 == 0) {
            return &znq5_m_8x8_q8_0;
        }
    } else if (cur->type == GGML_TYPE_ZNQ5_L) {
        if (ggml_cpu_has_avx512_vbmi() && ggml_cpu_has_avx512_vnni() && cur->ne[1] % 8 == 0) {
            return &znq5_l_8x8_q8_0;
        }
    } else if (cur->type == GGML_TYPE_ZNQ6_S) {
        if (ggml_cpu_has_avx512_vbmi() && ggml_cpu_has_avx512_vnni() && cur->ne[1] % 8 == 0) {
            return &znq6_s_8x8_q8_0;
        }
    } else if (cur->type == GGML_TYPE_ZNQ6_M) {
        if (ggml_cpu_has_avx512_vbmi() && ggml_cpu_has_avx512_vnni() && cur->ne[1] % 8 == 0) {
            return &znq6_m_8x8_q8_0;
        }
    } else if (cur->type == GGML_TYPE_ZNQ6_L) {
        if (ggml_cpu_has_avx512_vbmi() && ggml_cpu_has_avx512_vnni() && cur->ne[1] % 8 == 0) {
            return &znq6_l_8x8_q8_0;
        }
    } else if (cur->type == GGML_TYPE_ZNQ7_S) {
        if (ggml_cpu_has_avx512_vbmi() && ggml_cpu_has_avx512_vnni() && cur->ne[1] % 8 == 0) {
            return &znq7_s_8x8_q8_0;
        }
    } else if (cur->type == GGML_TYPE_ZNQ7_M) {
        if (ggml_cpu_has_avx512_vbmi() && ggml_cpu_has_avx512_vnni() && cur->ne[1] % 8 == 0) {
            return &znq7_m_8x8_q8_0;
        }
    } else if (cur->type == GGML_TYPE_ZNQ7_L) {
        if (ggml_cpu_has_avx512_vbmi() && ggml_cpu_has_avx512_vnni() && cur->ne[1] % 8 == 0) {
            return &znq7_l_8x8_q8_0;
        }
#endif
    } else if (cur->type == GGML_TYPE_MXFP4) {
        if (ggml_cpu_has_avx2()) {
            if (cur->ne[1] % 8 == 0) {
                return &mxfp4_8x8_q8_0;
            }
        }
        if (ggml_cpu_has_neon() && ggml_cpu_has_dotprod()) {
            if (cur->ne[1] % 4 == 0) {
                return &mxfp4_4x4_q8_0;
            }
        }
    } else if (cur->type == GGML_TYPE_Q8_0) {
        if (ggml_cpu_has_neon() && ggml_cpu_has_matmul_int8()) {
            if (cur->ne[1] % 4 == 0) {
                return &q8_0_4x8_q8_0;
            }
        }
        if (ggml_cpu_has_neon() && ggml_cpu_has_dotprod()) {
            if (cur->ne[1] % 4 == 0) {
                return &q8_0_4x4_q8_0;
            }
        }
#if defined(__aarch64__) && !defined(__APPLE__)
        // no dotprod (e.g. Cortex-A53): AArch64 only, on 32-bit ARM the 4x8 kernels run scalar code
        // not on Apple: repacked weights cannot go to BLAS (Accelerate), which is faster there for large batches
        if (ggml_cpu_has_neon() && !ggml_cpu_has_dotprod()) {
            if (cur->ne[1] % 4 == 0) {
                return &q8_0_4x8_q8_0;
            }
        }
#endif
        if (ggml_cpu_has_riscv_v()) {
            #if defined __riscv_zvfh
            switch (__riscv_vlenb() * 8) {
                case 128:  { break; } // TODO
                case 256:  { if (cur->ne[1] % 16 == 0) { return &q8_0_16x1_q8_0; } break; }
                case 512:  { break; } // TODO
                case 1024: { break; } // TODO
                default:   { return nullptr; }
            }
            #endif
        }
    } else if (cur->type == GGML_TYPE_Q1_0) {
        if (ggml_cpu_has_neon() && ggml_cpu_has_matmul_int8()) {
            if (cur->ne[1] % 4 == 0) {
                return &q1_0_4x8_q8_0;
            }
        }
        if (ggml_cpu_has_neon() && ggml_cpu_has_dotprod()) {
            if (cur->ne[1] % 4 == 0) {
                return &q1_0_4x4_q8_0;
            }
        }
    }

    return nullptr;
}

static enum ggml_status ggml_backend_cpu_repack_buffer_init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
    tensor->extra = (void *) const_cast<ggml::cpu::tensor_traits *>(ggml_repack_get_optimal_repack_type(tensor));

    GGML_UNUSED(buffer);
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cpu_repack_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor,
                                                       const void * data, size_t offset, size_t size) {
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(size == ggml_nbytes(tensor));

    auto tensor_traits = (ggml::cpu::repack::tensor_traits_base *) tensor->extra;
    auto OK            = tensor_traits->repack(tensor, data, size);

    GGML_ASSERT(OK == 0);
    GGML_UNUSED(buffer);
}

static const char * ggml_backend_cpu_repack_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU_REPACK";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_t ggml_backend_cpu_repack_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);

    if (buffer == nullptr) {
        return nullptr;
    }

    buffer->buft              = buft;
    buffer->iface.init_tensor = ggml_backend_cpu_repack_buffer_init_tensor;
    buffer->iface.set_tensor  = ggml_backend_cpu_repack_buffer_set_tensor;
    buffer->iface.get_tensor  = nullptr;
    buffer->iface.cpy_tensor  = nullptr;
    return buffer;
}

static size_t ggml_backend_cpu_repack_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return TENSOR_ALIGNMENT;

    GGML_UNUSED(buft);
}

namespace ggml::cpu::repack {
class extra_buffer_type : ggml::cpu::extra_buffer_type {
    bool supports_op(ggml_backend_dev_t, const struct ggml_tensor * op) override {
        if (    op->op == GGML_OP_MUL_MAT &&
                op->src[0]->buffer &&
                (ggml_n_dims(op->src[0]) == 2) &&
                op->src[0]->buffer->buft == ggml_backend_cpu_repack_buffer_type() &&
                ggml_repack_get_optimal_repack_type(op->src[0])
                ) {
            if (op->src[1]->buffer && !ggml_backend_buft_is_host(op->src[1]->buffer->buft)) {
                return false;
            }
            return op->type == GGML_TYPE_F32 &&
                   (op->src[1]->type == GGML_TYPE_F32 ||
                    op->src[1]->type == ggml_get_type_traits_cpu(op->src[0]->type)->vec_dot_type);
        } else if (op->op == GGML_OP_MUL_MAT_ID
                && op->src[0]->buffer
                && (ggml_n_dims(op->src[0]) == 3)
                && op->src[0]->buffer->buft == ggml_backend_cpu_repack_buffer_type()
                && ggml_repack_get_optimal_repack_type(op->src[0])
                ) {
            if (op->src[1]->buffer && !ggml_backend_buft_is_host(op->src[1]->buffer->buft)) {
                return false;
            }
            return op->type == GGML_TYPE_F32 &&
                   (op->src[1]->type == GGML_TYPE_F32 ||
                    op->src[1]->type == ggml_get_type_traits_cpu(op->src[0]->type)->vec_dot_type);
        }
        return false;
    }

    ggml::cpu::tensor_traits * get_tensor_traits(const struct ggml_tensor * op) override {
        if (op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_MUL_MAT_ID) {
            if (op->src[0]->buffer && op->src[0]->buffer->buft == ggml_backend_cpu_repack_buffer_type()) {
                return (ggml::cpu::tensor_traits *) op->src[0]->extra;
            }
        }
        return nullptr;
    }
};
}  // namespace ggml::cpu::repack

ggml_backend_buffer_type_t ggml_backend_cpu_repack_buffer_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type_repack = {
        /* .iface    = */ {
                           /* .get_name             = */ ggml_backend_cpu_repack_buffer_type_get_name,
                           /* .alloc_buffer         = */ ggml_backend_cpu_repack_buffer_type_alloc_buffer,
                           /* .alloc_buffer_n       = */ nullptr,
                           /* .get_alignment        = */ ggml_backend_cpu_repack_buffer_type_get_alignment,
                           /* .get_max_size         = */ nullptr,  // defaults to SIZE_MAX
                           /* .get_alloc_size       = */ nullptr,  // defaults to ggml_nbytes
                           /* .get_alloc_size_n     = */ NULL,
                           /* .is_host              = */ nullptr,
                           },
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ new ggml::cpu::repack::extra_buffer_type(),
    };

    return &ggml_backend_cpu_buffer_type_repack;
}

extern "C" bool ggml_cpu_nvme_can_repack(const struct ggml_tensor * t) {
    return t != nullptr && ggml_repack_get_optimal_repack_type(t) != nullptr;
}

extern "C" int ggml_cpu_nvme_repack_col_align(const struct ggml_tensor * t) {
    if (t == nullptr) {
        return 0;
    }
    const auto * traits = ggml_repack_get_optimal_repack_type(t);
    return traits != nullptr ? traits->repack_col_align() : 0;
}

extern "C" bool ggml_cpu_nvme_repack_expert(const struct ggml_tensor * t, const void * native_src, void * repacked_dst, size_t expert_bytes) {
    if (t == nullptr || native_src == nullptr || repacked_dst == nullptr) {
        return false;
    }
    const auto * traits = ggml_repack_get_optimal_repack_type(t);
    if (traits == nullptr) {
        return false;
    }
    struct ggml_tensor slice = *t;
    slice.ne[2] = 1;
    slice.ne[3] = 1;
    slice.nb[3] = slice.nb[2];
    slice.data  = repacked_dst;
    return traits->repack_one(&slice, native_src, expert_bytes) == 0;
}

extern "C" bool ggml_cpu_nvme_repack_gemv(const struct ggml_tensor * src0, const void * repacked_expert, bool is_repacked, bool repack_in_place,
        const void * src1_q, enum ggml_type src1_q_type, float * dst_row, int64_t col_start, int64_t col_end) {
    if (src0 == nullptr || repacked_expert == nullptr || src1_q == nullptr || dst_row == nullptr) {
        return false;
    }
    const auto * traits = ggml_repack_get_optimal_repack_type(src0);
    if (traits == nullptr) {
        return false;
    }
    return traits->gemv_one(src0, repacked_expert, is_repacked, repack_in_place, src1_q, src1_q_type, dst_row, col_start, col_end);
}

extern "C" bool ggml_cpu_nvme_repack_gemm_rows(const struct ggml_tensor * src0, const void * expert_data, bool is_repacked, bool repack_in_place,
        const void * src1_q_base, size_t nb11_q, size_t nb12_q, int64_t ne11,
        enum ggml_type src1_q_type, const int32_t * row_map, int64_t cne1,
        float * dst_data, size_t dst_nb1, size_t dst_nb2, int64_t col_start, int64_t col_end) {
    if (src0 == nullptr || expert_data == nullptr || src1_q_base == nullptr || row_map == nullptr || dst_data == nullptr) {
        return false;
    }
    const auto * traits = ggml_repack_get_optimal_repack_type(src0);
    if (traits == nullptr) {
        return false;
    }
    return traits->gemm_rows(src0, expert_data, is_repacked, repack_in_place, src1_q_base, nb11_q, nb12_q, ne11,
            src1_q_type, row_map, cne1, dst_data, dst_nb1, dst_nb2, col_start, col_end);
}
