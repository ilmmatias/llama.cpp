#include "expert-cache.h"
#include "nvme-expert-cache.h"

#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"
#include "quants.h"
#include "repack.h"

#include <algorithm>
#include <chrono>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX2__)
#include <immintrin.h>
#endif

namespace {
static bool supports_input(const ggml_tensor * op) {
    const ggml_type type = op->src[1]->type;
    return type == GGML_TYPE_F32 ||
           (type == ggml_get_type_traits_cpu(op->src[0]->type)->vec_dot_type &&
            ggml_get_type_traits(type)->to_float != nullptr);
}

static void pack_input_q8_1(const void * input, ggml_type type, void * output, int64_t n) {
    if (type == GGML_TYPE_F32) {
        quantize_row_q8_1(static_cast<const float *>(input), output, n);
    } else if (type == GGML_TYPE_Q8_0) {
        const auto * in = static_cast<const block_q8_0 *>(input);
        auto * out = static_cast<block_q8_1 *>(output);
        for (int64_t b = 0; b < n / QK8_0; ++b) {
            out[b].d = in[b].d;
            memcpy(out[b].qs, in[b].qs, QK8_0);
            int sum = 0;
            for (int j = 0; j < QK8_0; ++j) {
                sum += in[b].qs[j];
            }
            out[b].s = GGML_FP32_TO_FP16(GGML_FP16_TO_FP32(in[b].d) * sum);
        }
    } else {
        GGML_ASSERT(type == GGML_TYPE_Q8_K);
        const auto * in = static_cast<const block_q8_K *>(input);
        auto * out = static_cast<block_q8_1 *>(output);
        float values[QK_K];
        for (int64_t b = 0; b < n / QK_K; ++b) {
            dequantize_row_q8_K(in + b, values, QK_K);
            quantize_row_q8_1(values, out + b * (QK_K / QK8_1), QK_K);
        }
    }
}

static void pack_input_f32(const void * input, ggml_type type, void * output, int64_t n) {
    if (type == GGML_TYPE_F32) {
        memcpy(output, input, n * sizeof(float));
    } else {
        const auto * traits = ggml_get_type_traits(type);
        GGML_ASSERT(traits->to_float != nullptr);
        traits->to_float(input, static_cast<float *>(output), n);
    }
}

enum class expert_cache_part {
    none,
    gate,
    up,
    gate_up,
    down,
};

static expert_cache_part expert_cache_parse_tensor(const char * name, int & layer) {
    int consumed = 0;
    layer = -1;

#define MATCH_EXPERT_CACHE_PART(suffix, value) \
    do { \
        consumed = 0; \
        if (sscanf(name, "blk.%d." suffix "%n", &layer, &consumed) == 1 && name[consumed] == '\0') { \
            return value; \
        } \
    } while (0)

    MATCH_EXPERT_CACHE_PART("ffn_gate_exps.weight",    expert_cache_part::gate);
    MATCH_EXPERT_CACHE_PART("ffn_up_exps.weight",      expert_cache_part::up);
    MATCH_EXPERT_CACHE_PART("ffn_gate_up_exps.weight", expert_cache_part::gate_up);
    MATCH_EXPERT_CACHE_PART("ffn_down_exps.weight",    expert_cache_part::down);

#undef MATCH_EXPERT_CACHE_PART

    layer = -1;
    return expert_cache_part::none;
}

struct expert_cache_template {
    ggml_context * ctx = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_tensor * input = nullptr;
    ggml_tensor * ids = nullptr;
    ggml_tensor * output = nullptr;
    bool input_q8 = false;
    uint64_t workspace_generation = 0;
};

struct expert_cache_merge {
    ggml_context * ctx = nullptr;
    ggml_tensor * get_rows = nullptr;
    void * saved_ids_data = nullptr;
    ggml_gallocr_t allocator = nullptr;
    ggml_backend_event_t copied = nullptr;
    ggml_backend_event_t dst_ready = nullptr;
    int64_t output_capacity = 0;
    int64_t expert_capacity = 0;
    int64_t token_capacity = 1;
    ggml_cgraph * graph = nullptr;
    ggml_tensor * packed = nullptr;
    ggml_tensor * ids = nullptr;
    ggml_tensor * misses = nullptr;
    ggml_tensor * output = nullptr;
    ggml_tensor * direct_output = nullptr;
    std::vector<int32_t> miss_routes;
    bool all_cached = false;

    void build(int64_t output_dim, int64_t n_expert_used, int64_t n_tokens) {
        ggml_reset(ctx);
        direct_output = nullptr;
        miss_routes.clear();
        const int64_t rows = n_expert_used * n_tokens;
        packed = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, output_dim, 2 * rows);
        ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, rows);
        misses = ggml_view_3d(ctx, packed, output_dim, n_expert_used, n_tokens,
                packed->nb[1], packed->nb[1] * n_expert_used, rows * packed->nb[1]);
        get_rows = ggml_get_rows(ctx, packed, ids);
        output = ggml_reshape_3d(ctx, get_rows, output_dim, n_expert_used, n_tokens);
        graph = ggml_new_graph_custom(ctx, 8, false);
        ggml_build_forward_expand(graph, output);
    }

    ~expert_cache_merge() {
        ggml_backend_event_free(dst_ready);
        ggml_backend_event_free(copied);
        ggml_gallocr_free(allocator);
        ggml_free(ctx);
    }
};

static constexpr int EXPERT_CACHE_BATCH_SIZES = 4;

struct expert_cache_batch {
    expert_cache_template * t;
    size_t route_offset;
    size_t input_offset;
};

struct expert_cache_layer {
    const ggml_tensor * gate    = nullptr;
    const ggml_tensor * up      = nullptr;
    const ggml_tensor * gate_up = nullptr;
    const ggml_tensor * down    = nullptr;

    std::vector<const ggml_tensor *> parts;
    std::vector<ggml_tensor *> cache_parts;
    std::vector<size_t> part_bytes;

    ggml_tensor * cache_gate = nullptr;
    ggml_tensor * cache_up   = nullptr;
    ggml_tensor * cache_gate_up = nullptr;
    ggml_tensor * cache_down = nullptr;

    int64_t n_expert = 0;
    size_t bundle_bytes = 0;

    ggml_context * cache_ctx = nullptr;
    ggml_backend_buffer_t cache_buffer = nullptr;

    std::vector<int32_t> expert_to_slot;
    std::vector<int32_t> slot_to_expert;
    std::vector<uint64_t> slot_stamp;
    std::vector<uint64_t> slot_generation;
    std::vector<uint8_t> slot_ready;
    std::chrono::steady_clock::time_point dprof_op_start {};
    std::vector<uint8_t> slot_cold;
    std::vector<int64_t> last_seen;
    std::vector<float> expert_heat;
    std::vector<int32_t> admissions;
    std::vector<int32_t> cold_admissions;
    std::vector<uint8_t> admission_pending;

    uint32_t next_free_slot = 0;
    uint64_t stamp = 0;
    int64_t observed_tokens = 0;
    int64_t decay_tokens = 0;
    bool disabled = false;

    bool checked = false;
    bool compatible = false;
    bool projection_only = false;
    bool force_projection = false;
    int64_t n_expert_used = 0;
    int64_t input_dim = 0;
    int64_t ffn_dim = 0;
    int64_t output_dim = 0;
    enum ggml_glu_op glu_op = GGML_GLU_OP_COUNT;
    bool is_relu_sqr = false;
    float relu_clamp = 0.0f;
    std::array<uint8_t, GGML_MAX_OP_PARAMS> glu_params = {};
    std::array<uint8_t, GGML_MAX_OP_PARAMS> gate_params = {};
    std::array<uint8_t, GGML_MAX_OP_PARAMS> gate_up_params = {};
    std::array<uint8_t, GGML_MAX_OP_PARAMS> up_params = {};
    std::array<uint8_t, GGML_MAX_OP_PARAMS> down_params = {};

    std::vector<std::unique_ptr<expert_cache_template>> templates;
    std::vector<uint8_t> template_failed;
    std::array<std::vector<std::unique_ptr<expert_cache_template>>, 5> projection_templates;
    std::array<std::vector<uint8_t>, 5> projection_failed;

    // Freeze all token routes until down finishes. New admissions become
    // visible only to the next batch.
    bool active = false;
    expert_cache_part active_part = expert_cache_part::none;
    const ggml_tensor * active_ids = nullptr;
    std::vector<uint64_t> active_ready_masks;
    std::vector<int32_t> active_slots;
    std::vector<int32_t> active_route_positions;
    std::vector<int32_t> active_route_slots;
    std::vector<expert_cache_batch> active_batches;
    int active_hits = 0;
    bool active_gpu_launched = false;
    bool active_deferred = false;
    bool active_prefill_async = false;
    bool active_prefill_native_hits = false;
    bool active_prefill_hits_f16 = false;
    bool active_prefill_waited = false;
    bool active_prefill_scattered = false;
    bool active_prefill_capture_act = false;
    int64_t active_prefill_n_tokens = 0;
    int64_t active_prefill_n_ids = 0;
    size_t active_prefill_hit_act_byte_base = 0;
    size_t active_prefill_miss_act_byte_base = 0;
    std::vector<uint64_t> active_hit_masks;
    std::vector<int32_t> merge_routes;
    ggml_backend_event_t reads_done = nullptr;
    bool reads_recorded = false;
    uint64_t reads_epoch = 0;
    uint64_t reads_waited_epoch = 0;
};

struct expert_cache_request {
    int layer;
    int32_t expert;
    int32_t slot;
    uint64_t generation;
    bool is_cold = false;
    bool is_warmup = false;
};


struct expert_cache_converted_request {
    expert_cache_request req;
    uint32_t staging_index;
};

struct expert_cache_staging {
    ggml_backend_buffer_t buffer = nullptr;
    ggml_backend_event_t upload_done = nullptr;
    void * ptr = nullptr;
    size_t size = 0;
    std::vector<uint8_t> fallback;
};

static bool is_cpu_repack_tensor(const ggml_tensor * tensor) {
    return tensor != nullptr && tensor->buffer != nullptr &&
        ggml_backend_buffer_get_type(tensor->buffer) == ggml_backend_cpu_repack_buffer_type();
}

static constexpr uint16_t znq3_m_spread4(uint16_t x) {
    return (uint16_t) (((x & 0x1u) << 0) |
                       ((x & 0x2u) << 2) |
                       ((x & 0x4u) << 4) |
                       ((x & 0x8u) << 6));
}

static constexpr uint16_t znq3_m_spread4_table[16] = {
    znq3_m_spread4(0x0), znq3_m_spread4(0x1), znq3_m_spread4(0x2), znq3_m_spread4(0x3),
    znq3_m_spread4(0x4), znq3_m_spread4(0x5), znq3_m_spread4(0x6), znq3_m_spread4(0x7),
    znq3_m_spread4(0x8), znq3_m_spread4(0x9), znq3_m_spread4(0xa), znq3_m_spread4(0xb),
    znq3_m_spread4(0xc), znq3_m_spread4(0xd), znq3_m_spread4(0xe), znq3_m_spread4(0xf),
};

static void unpack_znq3_planes(const uint32_t planes[QK_ZNQ / 4][3], uint8_t * dst, size_t row_stride) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX2__)
    const __m512i table = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *) znq3_m_spread4_table));
    const __m512i shifts = _mm512_set_epi32(28, 24, 20, 16, 12, 8, 4, 0, 28, 24, 20, 16, 12, 8, 4, 0);
    for (int pair = 0; pair < QK_ZNQ / 8; ++pair) {
        const auto spread = [&](int plane) {
            const __m512i words = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_set1_epi32(planes[2 * pair][plane])),
                    _mm256_set1_epi32(planes[2 * pair + 1][plane]), 1);
            const __m512i indices = _mm512_and_si512(_mm512_srlv_epi32(words, shifts), _mm512_set1_epi32(15));
            return _mm512_permutexvar_epi32(indices, table);
        };
        const __m512i codes = _mm512_ternarylogic_epi32(spread(0), _mm512_slli_epi32(spread(1), 1), _mm512_slli_epi32(spread(2), 2), 0xfe);
        const __m256i packed = _mm256_or_si256(_mm512_castsi512_si256(codes), _mm256_slli_epi32(_mm512_extracti64x4_epi64(codes, 1), 12));
        alignas(32) uint32_t rows[8];
        _mm256_store_si256((__m256i *) rows, packed);
        for (int r = 0; r < 8; ++r) {
            memcpy(dst + r * row_stride + 3 * pair, rows + r, 3);
        }
    }
#else
    for (int r = 0; r < 8; ++r) {
        for (int pair = 0; pair < QK_ZNQ / 8; ++pair) {
            uint32_t packed = 0;
            for (int group = 0; group < 2; ++group) {
                for (int plane = 0; plane < 3; ++plane) {
                    const uint32_t nibble = (planes[2 * pair + group][plane] >> (4 * r)) & 15;
                    packed |= (uint32_t) znq3_m_spread4_table[nibble] << (12 * group + plane);
                }
            }
            auto * out = dst + r * row_stride + 3 * pair;
            out[0] = packed;
            out[1] = packed >> 8;
            out[2] = packed >> 16;
        }
    }
#endif
}

template<int bits>
static void unpack_znq_high_bits(const uint8_t * qs, uint8_t * dst, size_t row_stride) {
    static_assert(bits == 5 || bits == 6, "unsupported ZNQ code width");
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX2__)
    const __m512i shifts = _mm512_set_epi32(28, 24, 20, 16, 12, 8, 4, 0, 28, 24, 20, 16, 12, 8, 4, 0);
#endif
    for (int pair = 0; pair < QK_ZNQ / 8; ++pair) {
        const uint8_t * q0 = qs + (2 * pair) * (4 * bits);
        const uint8_t * q1 = q0 + 4 * bits;
        uint32_t h0[bits - 4], h1[bits - 4];
        memcpy(h0, q0 + 16, sizeof(h0));
        memcpy(h1, q1 + 16, sizeof(h1));
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX2__)
        const __m256i low = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *) q0)), _mm_loadu_si128((const __m128i *) q1), 1);
        const __m512i nibbles = _mm512_cvtepu16_epi32(low);
        __m512i codes = _mm512_or_si512(
                _mm512_and_si512(nibbles, _mm512_set1_epi32(0x000f)),
                _mm512_slli_epi32(_mm512_and_si512(nibbles, _mm512_set1_epi32(0x00f0)), bits - 4));
        codes = _mm512_or_si512(codes, _mm512_slli_epi32(_mm512_and_si512(nibbles, _mm512_set1_epi32(0x0f00)), 2 * (bits - 4)));
        codes = _mm512_or_si512(codes, _mm512_slli_epi32(_mm512_and_si512(nibbles, _mm512_set1_epi32(0xf000)), 3 * (bits - 4)));
        for (int plane = 0; plane < bits - 4; ++plane) {
            const __m512i high = _mm512_srlv_epi32(_mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_set1_epi32(h0[plane])), _mm256_set1_epi32(h1[plane]), 1), shifts);
            __m512i spread = _mm512_or_si512(
                    _mm512_and_si512(high, _mm512_set1_epi32(1)),
                    _mm512_slli_epi32(_mm512_and_si512(high, _mm512_set1_epi32(2)), bits - 1));
            spread = _mm512_or_si512(spread, _mm512_slli_epi32(_mm512_and_si512(high, _mm512_set1_epi32(4)), 2 * (bits - 1)));
            spread = _mm512_or_si512(spread, _mm512_slli_epi32(_mm512_and_si512(high, _mm512_set1_epi32(8)), 3 * (bits - 1)));
            codes = _mm512_or_si512(codes, _mm512_sllv_epi32(spread, _mm512_set1_epi32(4 + plane)));
        }
        const __m512i packed = _mm512_or_si512(_mm512_cvtepu32_epi64(_mm512_castsi512_si256(codes)),
                _mm512_slli_epi64(_mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64(codes, 1)), 4 * bits));
        alignas(64) uint64_t rows[8];
        _mm512_store_si512((__m512i *) rows, packed);
        for (int r = 0; r < 8; ++r) {
            memcpy(dst + r * row_stride + pair * bits, rows + r, bits);
        }
#else
        for (int r = 0; r < 8; ++r) {
            uint64_t packed = 0;
            for (int group = 0; group < 2; ++group) {
                const uint8_t * q = group == 0 ? q0 : q1;
                const uint32_t * high = group == 0 ? h0 : h1;
                const uint32_t low = q[2 * r] | ((uint32_t) q[2 * r + 1] << 8);
                uint32_t codes = (low & 0x000f) | ((low & 0x00f0) << (bits - 4)) |
                    ((low & 0x0f00) << (2 * (bits - 4))) | ((low & 0xf000) << (3 * (bits - 4)));
                for (int plane = 0; plane < bits - 4; ++plane) {
                    const uint32_t h = high[plane] >> (4 * r);
                    const uint32_t spread = (h & 1) | ((h & 2) << (bits - 1)) |
                        ((h & 4) << (2 * (bits - 1))) | ((h & 8) << (3 * (bits - 1)));
                    codes |= spread << (4 + plane);
                }
                packed |= (uint64_t) codes << (4 * bits * group);
            }
            for (int i = 0; i < bits; ++i) {
                dst[r * row_stride + pair * bits + i] = packed >> (8 * i);
            }
        }
#endif
    }
}

template<typename block_t, typename block_x8_t, int bits, int sbits>
static bool unpack_znq_g4_expert(const uint8_t * src_base, void * dst, size_t dst_size,
        int64_t row_groups, int64_t nblocks) {
    if (dst_size != size_t(row_groups * 8) * size_t(nblocks) * sizeof(block_t)) {
        return false;
    }
    const auto * src = (const block_x8_t *) src_base;
    auto * out = (block_t *) dst;
    const size_t row_stride = nblocks * sizeof(block_t);
    for (int64_t rg = 0; rg < row_groups; ++rg) {
        for (int64_t ib = 0; ib < nblocks; ++ib) {
            const auto & in = src[rg * nblocks + ib];
            for (int r = 0; r < 8; ++r) {
                auto & b = out[(rg * 8 + r) * nblocks + ib];
                if constexpr (sbits == 4) {
                    b.d = in.header[r];
                    memcpy(b.books, in.header + 8 + 4 * r, 4);
                } else {
                    memcpy(&b, in.header + 4 * r, 4);
                }
                if constexpr (bits == 1) {
                    for (int pair = 0; pair < 4; ++pair) {
                        uint32_t lo, hi;
                        memcpy(&lo, in.qs + 8 * pair, 4);
                        memcpy(&hi, in.qs + 8 * pair + 4, 4);
                        b.qs[pair] = ((lo >> (4 * r)) & 15) | (((hi >> (4 * r)) & 15) << 4);
                    }
                } else if constexpr (bits == 2) {
                    for (int q = 0; q < 8; ++q) {
                        b.qs[q] = in.qs[8 * q + r];
                    }
                } else if constexpr (bits == 4) {
                    for (int q = 0; q < 8; ++q) {
                        memcpy(b.qs + 2 * q, in.qs + 16 * q + 2 * r, 2);
                    }
                }
            }
            if constexpr (bits == 3) {
                uint32_t planes[8][3];
                memcpy(planes, in.qs, sizeof(planes));
                unpack_znq3_planes(planes, out[rg * 8 * nblocks + ib].qs, row_stride);
            } else if constexpr (bits >= 5) {
                unpack_znq_high_bits<bits>(in.qs, out[rg * 8 * nblocks + ib].qs, row_stride);
            }
        }
    }
    return true;
}

static bool unpack_repacked_znq_expert(const ggml_tensor * tensor, int32_t expert, void * dst, size_t dst_size) {
    if (tensor == nullptr || tensor->data == nullptr || dst == nullptr || expert < 0 || expert >= tensor->ne[2] ||
        !ggml_is_contiguous(tensor) || tensor->ne[3] != 1 || tensor->ne[1] % 8 != 0) {
        return false;
    }

    if (tensor->type == GGML_TYPE_MXFP4) {
        if (tensor->ne[0] % QK_MXFP4 != 0) {
            return false;
        }
        const int64_t nblocks = tensor->ne[0] / QK_MXFP4;
        const int64_t row_groups = tensor->ne[1] / 8;
        if (dst_size != (size_t) tensor->ne[1] * (size_t) nblocks * sizeof(block_mxfp4)) {
            return false;
        }
        const auto * src = (const block_mxfp4x8 *) ((const uint8_t *) tensor->data + (size_t) expert * tensor->nb[2]);
        auto * out = (block_mxfp4 *) dst;
        for (int64_t rg = 0; rg < row_groups; ++rg) {
            for (int64_t ib = 0; ib < nblocks; ++ib) {
                const auto & in = src[rg * nblocks + ib];
                for (int r = 0; r < 8; ++r) {
                    auto & b = out[(rg * 8 + r) * nblocks + ib];
                    b.e = in.e[r];
                    memcpy(&b.qs[0], &in.qs[r * 8], sizeof(uint64_t));
                    memcpy(&b.qs[8], &in.qs[(r + 8) * 8], sizeof(uint64_t));
                }
            }
        }
        return true;
    }

    if (tensor->ne[0] % QK_ZNQ != 0) {
        return false;
    }

    const int64_t nblocks = tensor->ne[0] / QK_ZNQ;
    const int64_t row_groups = tensor->ne[1] / 8;
    const uint8_t * src_base = (const uint8_t *) tensor->data + (size_t) expert * tensor->nb[2];

    switch (tensor->type) {
        case GGML_TYPE_ZNQ2_S:
            return unpack_znq_g4_expert<block_znq2_s, block_znq2_sx8, 1, 3>(src_base, dst, dst_size, row_groups, nblocks);
        case GGML_TYPE_ZNQ2_SM:
            return unpack_znq_g4_expert<block_znq2_sm, block_znq2_smx8, 1, 4>(src_base, dst, dst_size, row_groups, nblocks);
        case GGML_TYPE_ZNQ3_SM:
            return unpack_znq_g4_expert<block_znq3_sm, block_znq3_smx8, 2, 4>(src_base, dst, dst_size, row_groups, nblocks);
        case GGML_TYPE_ZNQ4_SM:
            return unpack_znq_g4_expert<block_znq4_sm, block_znq4_smx8, 3, 4>(src_base, dst, dst_size, row_groups, nblocks);
        case GGML_TYPE_ZNQ5_SM:
            return unpack_znq_g4_expert<block_znq5_sm, block_znq5_smx8, 4, 4>(src_base, dst, dst_size, row_groups, nblocks);
        case GGML_TYPE_ZNQ6_SM:
            return unpack_znq_g4_expert<block_znq6_sm, block_znq6_smx8, 5, 4>(src_base, dst, dst_size, row_groups, nblocks);
        case GGML_TYPE_ZNQ7_SM:
            return unpack_znq_g4_expert<block_znq7_sm, block_znq7_smx8, 6, 4>(src_base, dst, dst_size, row_groups, nblocks);
        case GGML_TYPE_ZNQ2_M: {
            if (dst_size != (size_t) tensor->ne[1] * (size_t) nblocks * sizeof(block_znq2_m)) {
                return false;
            }
            const auto * src = (const block_znq2_mx8 *) src_base;
            auto * out = (block_znq2_m *) dst;
            for (int64_t rg = 0; rg < row_groups; ++rg) {
                for (int64_t ib = 0; ib < nblocks; ++ib) {
                    const auto & in = src[rg*nblocks + ib];
                    for (int r = 0; r < 8; ++r) {
                        auto & b = out[(rg*8 + r)*nblocks + ib];
                        b.d = in.d[r];
                        b.books = in.books[r];
                        for (int g = 0; g < QK_ZNQ/4; ++g) {
                            b.qs[g] = in.qs[g][r];
                        }
                    }
                }
            }
            return true;
        }
        case GGML_TYPE_ZNQ2_L: {
            if (dst_size != (size_t) tensor->ne[1] * (size_t) nblocks * 11) {
                return false;
            }

            const auto * src = (const block_znq2_lx8 *) src_base;
            auto * out = (uint8_t *) dst;

            for (int64_t rg = 0; rg < row_groups; ++rg) {
                for (int64_t ib = 0; ib < nblocks; ++ib) {
                    const auto & in = src[rg * nblocks + ib];

                    for (int r = 0; r < 8; ++r) {
                        uint8_t * b = out + ((rg * 8 + r) * nblocks + ib) * 11;

                        for (int j = 0; j < 3; ++j) {
                            b[j] = in.header[j * 8 + r];
                        }

                        for (int q = 0; q < 8; ++q) {
                            b[3 + q] = in.qs[q][r];
                        }
                    }
                }
            }

            return true;
        }
        case GGML_TYPE_ZNQ3_S: {
            if (dst_size != (size_t) tensor->ne[1] * (size_t) nblocks * 12) {
                return false;
            }

            const auto * src = (const block_znq3_sx8 *) src_base;
            auto * out = (uint8_t *) dst;

            for (int64_t rg = 0; rg < row_groups; ++rg) {
                for (int64_t ib = 0; ib < nblocks; ++ib) {
                    const auto & in = src[rg * nblocks + ib];

                    for (int r = 0; r < 8; ++r) {
                        uint8_t * b = out + ((rg * 8 + r) * nblocks + ib) * 12;

                        for (int j = 0; j < 4; ++j) {
                            b[j] = in.header[r * 4 + j];
                        }

                        for (int q = 0; q < 8; ++q) {
                            b[4 + q] = in.qs[q][r];
                        }
                    }
                }
            }

            return true;
        }
        case GGML_TYPE_ZNQ3_M: {
            if (dst_size != (size_t) tensor->ne[1] * (size_t) nblocks * sizeof(block_znq3_m)) {
                return false;
            }
            const auto * src = (const block_znq3_mx8 *) src_base;
            auto * out = (block_znq3_m *) dst;
            for (int64_t rg = 0; rg < row_groups; ++rg) {
                for (int64_t ib = 0; ib < nblocks; ++ib) {
                    const auto & in = src[rg*nblocks + ib];
                    for (int r = 0; r < 8; ++r) {
                        auto & b = out[(rg*8 + r)*nblocks + ib];
                        b.d = in.d[r];
                        b.books = in.books[r];
                    }
                    unpack_znq3_planes(in.planes, out[rg * 8 * nblocks + ib].qs, nblocks * sizeof(block_znq3_m));
                }
            }
            return true;
        }
        case GGML_TYPE_ZNQ3_L: {
            if (dst_size != (size_t) tensor->ne[1] * (size_t) nblocks * sizeof(block_znq3_l)) {
                return false;
            }
            const auto * src = (const block_znq3_lx8 *) src_base;
            auto * out = (block_znq3_l *) dst;
            for (int64_t rg = 0; rg < row_groups; ++rg) {
                for (int64_t ib = 0; ib < nblocks; ++ib) {
                    const auto & in = src[rg * nblocks + ib];
                    for (int r = 0; r < 8; ++r) {
                        auto & b = out[(rg * 8 + r) * nblocks + ib];
                        auto * header = (uint8_t *) &b;
                        for (int j = 0; j < 3; ++j) {
                            header[j] = in.header[j * 8 + r];
                        }
                    }
                    unpack_znq3_planes(in.planes, (uint8_t *) &out[rg * 8 * nblocks + ib] + 3, nblocks * sizeof(block_znq3_l));
                }
            }
            return true;
        }
        case GGML_TYPE_ZNQ4_S: {
            if (dst_size != (size_t) tensor->ne[1] * (size_t) nblocks * sizeof(block_znq4_s)) {
                return false;
            }
            const auto * src = (const block_znq4_sx8 *) src_base;
            auto * out = (block_znq4_s *) dst;
            for (int64_t rg = 0; rg < row_groups; ++rg) {
                for (int64_t ib = 0; ib < nblocks; ++ib) {
                    const auto & in = src[rg * nblocks + ib];
                    for (int r = 0; r < 8; ++r) {
                        auto & b = out[(rg * 8 + r) * nblocks + ib];
                        auto * header = (uint8_t *) &b;
                        for (int j = 0; j < 4; ++j) {
                            header[j] = in.header[r * 4 + j];
                        }
                    }
                    unpack_znq3_planes(in.planes, (uint8_t *) &out[rg * 8 * nblocks + ib] + 4, nblocks * sizeof(block_znq4_s));
                }
            }
            return true;
        }
        case GGML_TYPE_ZNQ4_M: {
            if (dst_size != (size_t) tensor->ne[1] * (size_t) nblocks * sizeof(block_znq4_m)) {
                return false;
            }
            const auto * src = (const block_znq4_mx8 *) src_base;
            auto * out = (block_znq4_m *) dst;
            for (int64_t rg = 0; rg < row_groups; ++rg) {
                for (int64_t ib = 0; ib < nblocks; ++ib) {
                    const auto & in = src[rg*nblocks + ib];
                    for (int r = 0; r < 8; ++r) {
                        auto & b = out[(rg*8 + r)*nblocks + ib];
                        b.d = in.d[r];
                        b.books = in.books[r];
                        for (int g = 0; g < QK_ZNQ/4; ++g) {
                            memcpy(b.qs + 2*g, in.qs + 16*g + 2*r, 2);
                        }
                    }
                }
            }
            return true;
        }
        case GGML_TYPE_ZNQ4_L: {
            if (dst_size != (size_t) tensor->ne[1] * (size_t) nblocks * sizeof(block_znq4_l)) {
                return false;
            }

            const auto * src = (const block_znq4_lx8 *) src_base;
            auto * out = (block_znq4_l *) dst;

            for (int64_t rg = 0; rg < row_groups; ++rg) {
                for (int64_t ib = 0; ib < nblocks; ++ib) {
                    const auto & in = src[rg * nblocks + ib];

                    for (int r = 0; r < 8; ++r) {
                        auto & b = out[(rg * 8 + r) * nblocks + ib];
                        uint8_t * header = (uint8_t *) &b;

                        for (int j = 0; j < 3; ++j) {
                            header[j] = in.header[j * 8 + r];
                        }

                        for (int q = 0; q < 8; ++q) {
                            memcpy(b.qs + 2 * q, in.qs[q] + 2 * r, 2);
                        }
                    }
                }
            }

            return true;
        }
        case GGML_TYPE_ZNQ5_S: {
            if (dst_size != (size_t) tensor->ne[1] * (size_t) nblocks * sizeof(block_znq5_s)) {
                return false;
            }

            const auto * src = (const block_znq5_sx8 *) src_base;
            auto * out = (block_znq5_s *) dst;

            for (int64_t rg = 0; rg < row_groups; ++rg) {
                for (int64_t ib = 0; ib < nblocks; ++ib) {
                    const auto & in = src[rg * nblocks + ib];

                    for (int r = 0; r < 8; ++r) {
                        auto & b = out[(rg * 8 + r) * nblocks + ib];
                        uint8_t * header = (uint8_t *) &b;

                        for (int j = 0; j < 4; ++j) {
                            header[j] = in.header[r * 4 + j];
                        }

                        for (int q = 0; q < 8; ++q) {
                            memcpy(b.qs + 2 * q, in.qs[q] + 2 * r, 2);
                        }
                    }
                }
            }

            return true;
        }
        case GGML_TYPE_ZNQ5_M: {
            if (dst_size != (size_t) tensor->ne[1] * (size_t) nblocks * sizeof(block_znq5_m)) {
                return false;
            }
            const auto * src = (const block_znq5_mx8 *) src_base;
            auto * out = (block_znq5_m *) dst;
            for (int64_t rg = 0; rg < row_groups; ++rg) {
                for (int64_t ib = 0; ib < nblocks; ++ib) {
                    const auto & in = src[rg * nblocks + ib];
                    for (int r = 0; r < 8; ++r) {
                        auto & b = out[(rg * 8 + r) * nblocks + ib];
                        auto * header = (uint8_t *) &b;
                        for (int j = 0; j < 2; ++j) {
                            header[j] = in.header[j * 8 + r];
                        }
                    }
                    unpack_znq_high_bits<5>(&in.qs[0][0], out[rg * 8 * nblocks + ib].qs, nblocks * sizeof(block_znq5_m));
                }
            }
            return true;
        }
        case GGML_TYPE_ZNQ5_L: {
            if (dst_size != (size_t) tensor->ne[1] * (size_t) nblocks * sizeof(block_znq5_l)) {
                return false;
            }
            const auto * src = (const block_znq5_lx8 *) src_base;
            auto * out = (block_znq5_l *) dst;
            for (int64_t rg = 0; rg < row_groups; ++rg) {
                for (int64_t ib = 0; ib < nblocks; ++ib) {
                    const auto & in = src[rg * nblocks + ib];
                    for (int r = 0; r < 8; ++r) {
                        auto & b = out[(rg * 8 + r) * nblocks + ib];
                        auto * header = (uint8_t *) &b;
                        for (int j = 0; j < 3; ++j) {
                            header[j] = in.header[j * 8 + r];
                        }
                    }
                    unpack_znq_high_bits<5>(&in.qs[0][0], out[rg * 8 * nblocks + ib].qs, nblocks * sizeof(block_znq5_l));
                }
            }
            return true;
        }
        case GGML_TYPE_ZNQ6_S: {
            if (dst_size != (size_t) tensor->ne[1] * (size_t) nblocks * sizeof(block_znq6_s)) {
                return false;
            }
            const auto * src = (const block_znq6_sx8 *) src_base;
            auto * out = (block_znq6_s *) dst;
            for (int64_t rg = 0; rg < row_groups; ++rg) {
                for (int64_t ib = 0; ib < nblocks; ++ib) {
                    const auto & in = src[rg * nblocks + ib];
                    for (int r = 0; r < 8; ++r) {
                        auto & b = out[(rg * 8 + r) * nblocks + ib];
                        auto * header = (uint8_t *) &b;
                        for (int j = 0; j < 4; ++j) {
                            header[j] = in.header[r * 4 + j];
                        }
                    }
                    unpack_znq_high_bits<5>(&in.qs[0][0], out[rg * 8 * nblocks + ib].qs, nblocks * sizeof(block_znq6_s));
                }
            }
            return true;
        }
        case GGML_TYPE_ZNQ6_M: {
            if (dst_size != (size_t) tensor->ne[1] * (size_t) nblocks * sizeof(block_znq6_m)) {
                return false;
            }
            const auto * src = (const block_znq6_mx8 *) src_base;
            auto * out = (block_znq6_m *) dst;
            for (int64_t rg = 0; rg < row_groups; ++rg) {
                for (int64_t ib = 0; ib < nblocks; ++ib) {
                    const auto & in = src[rg * nblocks + ib];
                    for (int r = 0; r < 8; ++r) {
                        auto & b = out[(rg * 8 + r) * nblocks + ib];
                        auto * header = (uint8_t *) &b;
                        for (int j = 0; j < 2; ++j) {
                            header[j] = in.header[j * 8 + r];
                        }
                    }
                    unpack_znq_high_bits<6>(&in.qs[0][0], out[rg * 8 * nblocks + ib].qs, nblocks * sizeof(block_znq6_m));
                }
            }
            return true;
        }
        case GGML_TYPE_ZNQ6_L: {
            if (dst_size != (size_t) tensor->ne[1] * (size_t) nblocks * sizeof(block_znq6_l)) {
                return false;
            }
            const auto * src = (const block_znq6_lx8 *) src_base;
            auto * out = (block_znq6_l *) dst;
            for (int64_t rg = 0; rg < row_groups; ++rg) {
                for (int64_t ib = 0; ib < nblocks; ++ib) {
                    const auto & in = src[rg * nblocks + ib];
                    for (int r = 0; r < 8; ++r) {
                        auto & b = out[(rg * 8 + r) * nblocks + ib];
                        auto * header = (uint8_t *) &b;
                        for (int j = 0; j < 3; ++j) {
                            header[j] = in.header[j * 8 + r];
                        }
                    }
                    unpack_znq_high_bits<6>(&in.qs[0][0], out[rg * 8 * nblocks + ib].qs, nblocks * sizeof(block_znq6_l));
                }
            }
            return true;
        }
        case GGML_TYPE_ZNQ7_S: {
            if (dst_size != (size_t) tensor->ne[1] * (size_t) nblocks * sizeof(block_znq7_s)) {
                return false;
            }
            const auto * src = (const block_znq7_sx8 *) src_base;
            auto * out = (block_znq7_s *) dst;
            for (int64_t rg = 0; rg < row_groups; ++rg) {
                for (int64_t ib = 0; ib < nblocks; ++ib) {
                    const auto & in = src[rg * nblocks + ib];
                    for (int r = 0; r < 8; ++r) {
                        auto & b = out[(rg * 8 + r) * nblocks + ib];
                        auto * header = (uint8_t *) &b;
                        for (int j = 0; j < 4; ++j) {
                            header[j] = in.header[r * 4 + j];
                        }
                    }
                    unpack_znq_high_bits<6>(&in.qs[0][0], out[rg * 8 * nblocks + ib].qs, nblocks * sizeof(block_znq7_s));
                }
            }
            return true;
        }
        case GGML_TYPE_ZNQ7_M: {
            if (dst_size != (size_t) tensor->ne[1] * (size_t) nblocks * sizeof(block_znq7_m)) {
                return false;
            }

            const auto * src = (const block_znq7_mx8 *) src_base;
            auto * out = (block_znq7_m *) dst;

            for (int64_t rg = 0; rg < row_groups; ++rg) {
                for (int64_t ib = 0; ib < nblocks; ++ib) {
                    const auto & in = src[rg * nblocks + ib];

                    for (int r = 0; r < 8; ++r) {
                        auto & b = out[(rg * 8 + r) * nblocks + ib];
                        uint8_t * header = (uint8_t *) &b;

                        for (int j = 0; j < 2; ++j) {
                            header[j] = in.header[j * 8 + r];
                        }

                        memcpy(b.qs, in.qs[r], sizeof(b.qs));
                    }
                }
            }

            return true;
        }
        case GGML_TYPE_ZNQ7_L: {
            if (dst_size != (size_t) tensor->ne[1] * (size_t) nblocks * sizeof(block_znq7_l)) {
                return false;
            }

            const auto * src = (const block_znq7_lx8 *) src_base;
            auto * out = (block_znq7_l *) dst;

            for (int64_t rg = 0; rg < row_groups; ++rg) {
                for (int64_t ib = 0; ib < nblocks; ++ib) {
                    const auto & in = src[rg * nblocks + ib];

                    for (int r = 0; r < 8; ++r) {
                        auto & b = out[(rg * 8 + r) * nblocks + ib];
                        uint8_t * header = (uint8_t *) &b;

                        for (int j = 0; j < 3; ++j) {
                            header[j] = in.header[j * 8 + r];
                        }

                        memcpy(b.qs, in.qs[r], sizeof(b.qs));
                    }
                }
            }

            return true;
        }
        default:
            return false;
    }
}

static bool copy_native_expert(const ggml_tensor * tensor, int32_t expert, void * dst, size_t bytes) {
    if (tensor == nullptr || tensor->data == nullptr || expert < 0 || expert >= tensor->ne[2]) {
        return false;
    }
    if (is_cpu_repack_tensor(tensor)) {
        return ggml_cpu_expert_cache_unpack(tensor, expert, dst, bytes);
    }
    memcpy(dst, (const uint8_t *) tensor->data + (size_t) expert * tensor->nb[2], bytes);
    return true;
}

class expert_cache {
public:
    expert_cache(uint32_t slots, uint32_t admit_window, uint32_t convert_workers, ggml_backend_dev_t device) :
        slots(slots), admit_window(admit_window), convert_workers(std::max<uint32_t>(1, convert_workers)) {
        upload_backend  = ggml_backend_dev_init(device, nullptr);
        compute_backend = ggml_backend_dev_init(device, nullptr);
        device_buft = ggml_backend_dev_buffer_type(device);
        host_buft = ggml_backend_dev_host_buffer_type(device);

        if (upload_backend == nullptr || compute_backend == nullptr || device_buft == nullptr) {
            fprintf(stderr, "%s: failed to initialize expert cache on %s\n", __func__, ggml_backend_dev_name(device));
            valid = false;
            return;
        }

        if (ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(device)) {
            using mapped_alloc_fn_t = bool (*)(ggml_backend_dev_t, size_t, void **, void **);
            auto alloc_fn = (mapped_alloc_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_mapped_host_alloc");
            mapped_free_fn = (mapped_free_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_mapped_host_free");
            if (alloc_fn != nullptr && mapped_free_fn != nullptr) {
                half_events[0] = ggml_backend_event_new(device);
                half_events[1] = ggml_backend_event_new(device);
                if (half_events[0] != nullptr && half_events[1] != nullptr &&
                        alloc_fn(device, MAPPED_RING_BYTES, &mapped_host, &mapped_dev)) {
                    mapped_half = 0;
                    mapped_off  = 0;
                } else {
                    for (int i = 0; i < 2; ++i) {
                        if (half_events[i] != nullptr) {
                            ggml_backend_event_free(half_events[i]);
                            half_events[i] = nullptr;
                        }
                    }
                    if (mapped_host != nullptr) {
                        mapped_free_fn(mapped_host);
                        mapped_host = nullptr;
                        mapped_dev  = nullptr;
                    }
                }
            }
        }

        if (const char * env = std::getenv("LLAMA_EXPERT_CACHE_PREFILL_STREAM")) {
            const int v = std::atoi(env);
            prefill_stream_min = v > 0 ? v : 0;
        }
        bool manual_prefill_pct = false;
        if (const char * env = std::getenv("LLAMA_EXPERT_CACHE_PREFILL_GPU_PCT")) {
            const int v = std::atoi(env);
            prefill_gpu_miss_pct = std::max(0, std::min(100, v));
            manual_prefill_pct = true;
        }
        if (const char * env = std::getenv("LLAMA_EXPERT_CACHE_PREFILL_HIT_PCT")) {
            const int v = std::atoi(env);
            prefill_hit_pct = std::max(0, std::min(100, v));
            manual_prefill_pct = true;
        }
        if (const char * env = std::getenv("LLAMA_EXPERT_CACHE_PREFILL_AUTO")) {
            prefill_auto_tune = std::atoi(env) != 0;
        } else {
            prefill_auto_tune = !manual_prefill_pct;
        }
        if (prefill_auto_tune) {
            prefill_auto_load = 50.0;
            prefill_hit_pct = 50;
            prefill_gpu_miss_pct = 0;
        }
        if (const char * env = std::getenv("LLAMA_EXPERT_CACHE_PREFILL_F16")) {
            prefill_hits_f16 = std::atoi(env) != 0;
        }
        if (const char * env = std::getenv("LLAMA_EXPERT_CACHE_PREFILL_PROFILE")) {
            prefill_profile = std::atoi(env) != 0;
        }
        if (const char * env = std::getenv("LLAMA_EXPERT_CACHE_DECODE_PROFILE")) {
            decode_profile = std::atoi(env) != 0;
        }

        valid = true;
        const uint32_t staging_count = std::min<uint32_t>(std::max<uint32_t>(this->convert_workers + 1, 2), 4);
        staging.reserve(staging_count);
        convert_threads.reserve(this->convert_workers);
        for (uint32_t i = 0; i < staging_count; ++i) {
            auto s = std::make_unique<expert_cache_staging>();
            s->upload_done = ggml_backend_event_new(device);
            staging.push_back(std::move(s));
            free_staging.push_back(i);
        }
        for (uint32_t i = 0; i < this->convert_workers; ++i) {
            convert_threads.emplace_back([this]() { worker_main_convert(); });
        }
        upload_thread = std::thread([this]() { worker_main_upload(); });
    }


    ~expert_cache() {
        if (valid) {
            {
                std::lock_guard<std::mutex> lock(queue_mutex);
                stop = true;
            }
            {
                std::lock_guard<std::mutex> lock(staging_free_mutex);
                staging_stop = true;
            }
            queue_cv.notify_all();
            staging_free_cv.notify_all();

            for (auto & t : convert_threads) {
                if (t.joinable()) {
                    t.join();
                }
            }
            {
                std::lock_guard<std::mutex> lock(converted_mutex);
                converters_done = true;
            }
            converted_cv.notify_all();
            if (upload_thread.joinable()) {
                upload_thread.join();
            }
        }

        shutdown_prefill_ring();
        if (decode_profile && dprof_layers > 0) {
            fprintf(stderr,
                    "expert_cache decode profile (%llu layers): begin=%.1fms end=%.1fms copy=%.1fms cpu=%.1fms (avg hit_routes=%.2f/%.1f all_hit=%llu partial=%llu zero=%llu admits=%llu cold=%llu)\n",
                    (unsigned long long) dprof_layers,
                    (double) dprof_begin_us / 1000.0,
                    (double) dprof_end_us / 1000.0,
                    (double) dprof_copy_us / 1000.0,
                    (double) dprof_cpu_us / 1000.0,
                    (double) dprof_hit_routes / (double) dprof_layers,
                    (double) dprof_total_routes / (double) dprof_layers,
                    (unsigned long long) dprof_all_hit,
                    (unsigned long long) dprof_partial,
                    (unsigned long long) dprof_zero_hit,
                    (unsigned long long) dprof_admits,
                    (unsigned long long) dprof_cold_admits);
        }
        if (prefill_profile && prof_layers > 0) {
            fprintf(stderr,
                    "expert_cache prefill profile (%llu layers): begin=%.1fms gpu=%.1fms wait=%.1fms scatter=%.1fms obs=%.1fms (avg hit_routes=%.1f/%.1f n_ids=%.0f miss_exp=%.1f hit_pct=%d gpu_pct=%d%s)\n",
                    (unsigned long long) prof_layers,
                    (double) prof_begin_us / 1000.0,
                    (double) prof_gpu_us / 1000.0,
                    (double) prof_wait_us / 1000.0,
                    (double) prof_scatter_us / 1000.0,
                    (double) prof_obs_us / 1000.0,
                    (double) prof_hit_routes / (double) prof_layers,
                    (double) prof_total_routes / (double) prof_layers,
                    (double) prof_n_ids / (double) prof_layers,
                    (double) prof_miss_experts / (double) prof_layers,
                    prefill_hit_pct,
                    prefill_gpu_miss_pct,
                    prefill_auto_tune ? " [auto]" : "");
        }
        if (compute_backend != nullptr) {
            ggml_backend_synchronize(compute_backend);
        }
        for (int i = 0; i < 2; ++i) {
            if (half_events[i] != nullptr) {
                ggml_backend_event_free(half_events[i]);
                half_events[i] = nullptr;
            }
        }
        if (mapped_host != nullptr && mapped_free_fn != nullptr) {
            mapped_free_fn(mapped_host);
            mapped_host = nullptr;
            mapped_dev  = nullptr;
        }
        for (auto & s : staging) {
            if (s) {
                if (s->upload_done != nullptr) {
                    ggml_backend_event_free(s->upload_done);
                    s->upload_done = nullptr;
                }
                if (s->buffer != nullptr) {
                    ggml_backend_buffer_free(s->buffer);
                    s->buffer = nullptr;
                }
            }
        }
        if (input_buffer != nullptr) {
            ggml_backend_buffer_free(input_buffer);
        }
        if (output_buffer != nullptr) {
            ggml_backend_buffer_free(output_buffer);
        }
        if (route_buffer != nullptr) {
            ggml_backend_buffer_free(route_buffer);
        }
        for (auto & layer : layers) {
            free_layer(*layer.second);
        }
        if (workspace != nullptr) {
            ggml_gallocr_free(workspace);
            workspace = nullptr;
        }
        merge.reset();
        if (compute_backend != nullptr) {
            ggml_backend_free(compute_backend);
        }
        if (upload_backend != nullptr) {
            ggml_backend_free(upload_backend);
        }
    }

    bool is_valid() const { return valid; }
    void set_nvme_store(nvme_expert_cache * store) { nvme_store = store; }
    void set_capture_act(bool value) {
        std::lock_guard<std::mutex> lock(state_mutex);
        capture_act = value;
    }
    ggml_backend_dev_t get_device() const { return ggml_backend_get_device(compute_backend); }
    uint64_t hits() const { return gpu_hits.load(std::memory_order_relaxed); }

    void register_weights(const ggml_tensor * weights) {
        int layer_id = -1;
        const auto part = expert_cache_parse_tensor(weights->name, layer_id);
        if (part != expert_cache_part::none && layer_id >= 0) {
            registered.insert(weights);
            register_part(get_layer(layer_id), part, weights);
        }
    }

    void warmup(uint64_t & out_filled, uint64_t & out_total, size_t & out_bytes) {
        if (!valid) {
            return;
        }

        std::vector<expert_cache_request> reqs;
        {
            std::lock_guard<std::mutex> lock(state_mutex);
            std::vector<int> layer_ids;
            layer_ids.reserve(layers.size());
            for (const auto & kv : layers) {
                layer_ids.push_back(kv.first);
            }
            std::sort(layer_ids.begin(), layer_ids.end());

            for (int layer_id : layer_ids) {
                auto & layer = *layers[layer_id];
                if (!prepare_layer(layer, layer_id)) {
                    continue;
                }
                bool has_nvme_part = false;
                if (nvme_store != nullptr) {
                    for (const auto * part : layer.parts) {
                        if (nvme_store->has_tensor(part)) {
                            has_nvme_part = true;
                            break;
                        }
                    }
                }
                if (has_nvme_part) {
                    continue;
                }

                const uint32_t target = (uint32_t) std::min<int64_t>(slots, layer.n_expert);
                out_total += target;
                if (layer.next_free_slot > 0 || target == 0) {
                    continue;
                }

                for (uint32_t s = 0; s < target; ++s) {
                    const int32_t e = (int32_t) s;
                    layer.slot_to_expert[s] = e;
                    layer.expert_to_slot[(size_t) e] = (int32_t) s;
                    layer.slot_stamp[s] = ++layer.stamp;
                    layer.slot_ready[s] = 0;
                    layer.slot_cold[s] = 0;
                    const uint64_t generation = ++layer.slot_generation[s];
                    reqs.push_back({ layer_id, e, (int32_t) s, generation, false, true });
                }
                layer.next_free_slot = target;
                out_filled += target;
                out_bytes += (size_t) target * layer.bundle_bytes;
            }
        }

        if (reqs.empty()) {
            return;
        }

        {
            std::lock_guard<std::mutex> lock(warmup_mutex);
            warmup_inflight += reqs.size();
        }
        {
            std::lock_guard<std::mutex> lock(queue_mutex);
            for (const auto & req : reqs) {
                cold_queue.push_back(req);
            }
        }
        queue_cv.notify_all();

        {
            std::unique_lock<std::mutex> lock(warmup_mutex);
            warmup_cv.wait(lock, [this]() { return warmup_inflight == 0; });
        }
        ggml_backend_synchronize(upload_backend);
    }

    size_t memory() {
        std::lock_guard<std::mutex> lock(state_mutex);
        size_t bytes = workspace ? ggml_gallocr_get_buffer_size(workspace, 0) : 0;
        if (merge) {
            bytes += ggml_gallocr_get_buffer_size(merge->allocator, 0);
        }
        if (prefill_ring.vram_buffer) {
            bytes += ggml_backend_buffer_get_size(prefill_ring.vram_buffer);
        }
        if (prefill_ring.x_vram_buffer) {
            bytes += ggml_backend_buffer_get_size(prefill_ring.x_vram_buffer);
        }
        if (prefill_ring.graph_alloc) {
            bytes += ggml_gallocr_get_buffer_size(prefill_ring.graph_alloc, 0);
        }
        if (prefill_ring.hits_graph_alloc) {
            bytes += ggml_gallocr_get_buffer_size(prefill_ring.hits_graph_alloc, 0);
        }
        for (const auto & layer : layers) {
            if (layer.second->cache_buffer) {
                bytes += ggml_backend_buffer_get_size(layer.second->cache_buffer);
            }
        }
        return bytes;
    }

    ggml_backend_dev_t device(const ggml_tensor * op) const {
        if (!valid || op == nullptr || op->op != GGML_OP_MUL_MAT_ID ||
            registered.count(op->src[0]) == 0) {
            return nullptr;
        }
        return ggml_backend_get_device(compute_backend);
    }

    ggml_backend_dev_t offload_device(const ggml_tensor * op) const {
        if (op == nullptr || !ggml_cpu_expert_cache_supports_ids(op->src[2]) ||
            op->src[2]->ne[1] > GGML_CPU_EXPERT_CACHE_MAX_TOKENS ||
            op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) {
            return nullptr;
        }
        return device(op);
    }

    void prepare(ggml_backend_sched_t sched, ggml_cgraph * graph) {
        if (!valid) {
            return;
        }

        wait_prefill_dispatch();
        ggml_backend_synchronize(compute_backend);
        std::lock_guard<std::mutex> lock(state_mutex);
        pending_output = nullptr;
        host_intermediates = graph == nullptr;

        if (graph == nullptr) {
            deferred_starts.clear();
            return;
        }

        const auto root = [](const ggml_tensor * t) {
            while (t != nullptr && t->view_src != nullptr) {
                t = t->view_src;
            }

            return t;
        };

        const auto is_view = [](const ggml_tensor * t) {
            return t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
                   t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
        };

        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            const auto * down = ggml_graph_node(graph, i);
            const auto dev = (down != nullptr && ggml_cpu_expert_cache_supports_ids(down->src[2]) &&
                              down->type == GGML_TYPE_F32 && ggml_is_contiguous(down))
                ? device(down) : nullptr;
            if (dev == nullptr) {
                continue;
            }
            int discovered_id = -1;
            if (expert_cache_parse_tensor(down->src[0]->name, discovered_id) != expert_cache_part::down) {
                continue;
            }
            for (auto it = deferred_starts.begin(); it != deferred_starts.end();) {
                it = it->second == discovered_id ? deferred_starts.erase(it) : std::next(it);
            }
            auto & layer = get_layer(discovered_id);
            layer.force_projection = false;
            const auto * act = down->src[1];
            if (act && act->op == GGML_OP_GLU) {
                std::array<const ggml_tensor *, 5> intermediates = { act, act->src[0], act->src[1] };
                for (int j = 0; j < 2; ++j) {
                    const auto * input = act->src[j];
                    if (input && input->op == GGML_OP_VIEW) {
                        intermediates[3 + j] = input->src[0];
                    }
                }
                const auto internal = [&](const ggml_tensor * t) {
                    return t && std::find(intermediates.begin(), intermediates.end(), t) != intermediates.end();
                };
                for (int j = 0; j < ggml_graph_n_nodes(graph); ++j) {
                    const auto * node = ggml_graph_node(graph, j);
                    if (internal(node)) {
                        layer.force_projection |= (node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0;
                    } else if (node != down) {
                        for (const auto * src : node->src) {
                            layer.force_projection |= internal(src);
                        }
                    }
                }
            }
            discover_locked(layer, down);
            if (capture_act) {
                continue;
            }
            if (down->src[2]->ne[1] > GGML_CPU_EXPERT_CACHE_MAX_TOKENS) {
                continue;
            }
            ggml_backend_dev_props props;
            ggml_backend_dev_get_props(dev, &props);
            if (!props.caps.events || (down->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                continue;
            }

            bool eligible = true;
            bool consumer = false;
            bool next = true;

            for (int j = 0; j < ggml_graph_n_nodes(graph); ++j) {
                auto * node = ggml_graph_node(graph, j);
                if (node != down && node->op == GGML_OP_MUL_MAT_ID && node->src[0] == down->src[0]) {
                    eligible = false;
                }

                if (root(node) == down && (node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                    eligible = false;
                }

                if (is_view(node)) {
                    continue;
                }

                const auto backend = ggml_backend_sched_get_tensor_backend(sched, node);
                if (j > i && next) {
                    bool consumes_down = false;
                    for (const auto * src : node->src) {
                        consumes_down |= root(src) == down;
                    }
                    eligible &= consumes_down && backend != nullptr && ggml_backend_get_device(backend) == dev;
                    next = false;
                }

                for (const auto * src : node->src) {
                    if (root(src) == down) {
                        consumer = true;
                        eligible &= backend != nullptr && ggml_backend_get_device(backend) == dev;
                    }
                }
            }

            if (!eligible || !consumer) {
                continue;
            }

            int layer_id = -1;
            expert_cache_parse_tensor(down->src[0]->name, layer_id);

            for (int j = 0; j < i; ++j) {
                const auto * node = ggml_graph_node(graph, j);
                if (node->op != GGML_OP_MUL_MAT_ID || registered.count(node->src[0]) == 0) {
                    continue;
                }

                int id = -1;
                const auto part = expert_cache_parse_tensor(node->src[0]->name, id);
                if (id == layer_id && part != expert_cache_part::none && part != expert_cache_part::down) {
                    deferred_starts[node] = layer_id;
                }
            }
        }
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst) {
        const auto t_copy0 = decode_profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        std::lock_guard<std::mutex> lock(state_mutex);

        if (src != pending_output ||
            ggml_backend_get_device(backend) != ggml_backend_get_device(compute_backend)) {
            return false;
        }

        GGML_ASSERT(merge != nullptr);
        auto & m = *merge;
        if (backend != compute_backend && m.dst_ready != nullptr) {
            ggml_backend_event_record(m.dst_ready, backend);
            ggml_backend_event_wait(compute_backend, m.dst_ready);
        }
        if (m.direct_output != nullptr && ggml_nbytes(m.direct_output) == ggml_nbytes(dst) && ggml_is_contiguous(dst)) {
            ggml_backend_tensor_copy_async(compute_backend, compute_backend, m.direct_output, dst);
        } else {
            if (!m.all_cached && !m.miss_routes.empty()) {
                const size_t row_bytes = (size_t) m.output->ne[0] * sizeof(float);
                const size_t n_miss    = m.miss_routes.size();
                const size_t bytes     = n_miss * row_bytes;
                if (ggml_is_contiguous(src) && ggml_nbytes(src) == (size_t) m.ids->ne[0] * row_bytes) {
                    void * miss_host = nullptr;
                    void * miss_dev  = nullptr;
                    if (bytes <= MAPPED_INLINE_MAX && alloc_mapped_ring(bytes, miss_host, miss_dev)) {
                        for (size_t k = 0; k < n_miss; ++k) {
                            memcpy((uint8_t *) miss_host + k * row_bytes,
                                   (const uint8_t *) src->data + (size_t) m.miss_routes[k] * row_bytes,
                                   row_bytes);
                        }
                        ggml_backend_tensor_set_async(compute_backend, m.misses, miss_host, 0, bytes);
                    } else {
                        for (size_t k = 0; k < n_miss; ++k) {
                            ggml_backend_tensor_set_async(compute_backend, m.misses,
                                    (const uint8_t *) src->data + (size_t) m.miss_routes[k] * row_bytes,
                                    k * row_bytes, row_bytes);
                        }
                    }
                } else {
                    for (size_t k = 0; k < n_miss; ++k) {
                        const int32_t r = m.miss_routes[k];
                        const size_t id  = (size_t) r % (size_t) src->ne[1];
                        const size_t tok = (size_t) r / (size_t) src->ne[1];
                        ggml_backend_tensor_set_async(compute_backend, m.misses,
                                (const uint8_t *) src->data + id * src->nb[1] + tok * src->nb[2],
                                k * row_bytes, row_bytes);
                    }
                }
            }

            void * saved_get_rows_data = m.get_rows != nullptr ? m.get_rows->data : nullptr;
            void * saved_output_data   = m.output != nullptr ? m.output->data : nullptr;
            ggml_backend_buffer_t saved_get_rows_buf = m.get_rows != nullptr ? m.get_rows->buffer : nullptr;
            ggml_backend_buffer_t saved_output_buf   = m.output != nullptr ? m.output->buffer : nullptr;
            ggml_backend_buffer_t dst_buf = dst->view_src != nullptr ? dst->view_src->buffer : dst->buffer;
            const bool direct_dst =
                m.get_rows != nullptr &&
                m.output != nullptr &&
                m.get_rows->data == m.output->data &&
                dst_buf != nullptr &&
                ggml_backend_buffer_get_type(dst_buf) == device_buft &&
                ggml_is_contiguous(dst) &&
                m.get_rows->ne[0] == dst->ne[0] &&
                m.get_rows->ne[1] == ggml_nrows(dst) &&
                ggml_nbytes(m.output) == ggml_nbytes(dst);
            if (direct_dst) {
                m.get_rows->data   = dst->data;
                m.get_rows->buffer = dst_buf;
                m.output->data     = dst->data;
                m.output->buffer   = dst_buf;
            }
            const auto status = ggml_backend_graph_compute_async(compute_backend, m.graph);
            if (direct_dst) {
                m.get_rows->data   = saved_get_rows_data;
                m.get_rows->buffer = saved_get_rows_buf;
                m.output->data     = saved_output_data;
                m.output->buffer   = saved_output_buf;
            }
            if (m.saved_ids_data != nullptr) {
                m.ids->data      = m.saved_ids_data;
                m.saved_ids_data = nullptr;
            }
            GGML_ASSERT(status == GGML_STATUS_SUCCESS);
            if (!direct_dst) {
                ggml_backend_tensor_copy_async(compute_backend, compute_backend, m.output, dst);
            }
        }

        // Copy on the compute stream before reusing the shared output or template workspace.
        if (backend != compute_backend) {
            ggml_backend_event_record(m.copied, compute_backend);
            ggml_backend_event_wait(backend, m.copied);
        }
        m.direct_output = nullptr;
        pending_output = nullptr;
        if (decode_profile) {
            const auto t_copy1 = std::chrono::steady_clock::now();
            dprof_copy_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(t_copy1 - t_copy0).count();
        }
        return true;
    }

    const uint64_t * begin(ggml_tensor * op) {
        if (!valid || op == nullptr || op->op != GGML_OP_MUL_MAT_ID ||
            op->src[0] == nullptr || op->src[2] == nullptr || registered.count(op->src[0]) == 0) {
            return nullptr;
        }
        const bool is_decode_prof = decode_profile && op->src[2]->ne[1] == 1;
        const auto t_beg0 = is_decode_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

        int layer_id = -1;
        const auto part = expert_cache_parse_tensor(op->src[0]->name, layer_id);
        if (part == expert_cache_part::none || layer_id < 0 || !ggml_cpu_expert_cache_supports_ids(op->src[2])) {
            return nullptr;
        }

        std::lock_guard<std::mutex> lock(state_mutex);
        auto & layer = get_layer(layer_id);
        register_part(layer, part, op->src[0]);
        if (host_intermediates) {
            layer.projection_only = true;
        }

        if (part != expert_cache_part::down && layer.checked && layer.compatible && layer.cache_buffer == nullptr) {
            if (!prepare_layer(layer, layer_id)) {
                layer.compatible = false;
                return nullptr;
            }
        }
        if (part == expert_cache_part::down && (!layer.checked || layer.cache_buffer == nullptr)) {
            discover_locked(layer, op);
            if (!layer.compatible || !prepare_layer(layer, layer_id)) {
                layer.compatible = false;
                return nullptr;
            }
            // Gate/up have already executed, so the discovery batch stays on CPU.
            start_active_locked(layer, op->src[2], /*allow_gpu=*/ false, op);
            return nullptr;
        }
        if (!layer.compatible || layer.cache_buffer == nullptr) {
            return nullptr;
        }

        if (!layer.active) {
            if (is_decode_prof) {
                layer.dprof_op_start = t_beg0;
            }
            if (layer.projection_only) {
                start_projection_locked(layer, part, op);
            } else if (part == expert_cache_part::down) {
                start_active_locked(layer, op->src[2], /*allow_gpu=*/ false, op);
                return nullptr;
            } else {
                start_active_locked(layer, op->src[2], /*allow_gpu=*/ true, op);
            }
        } else if (layer.active_ids != op->src[2]) {
            return nullptr;
        }

        if (is_decode_prof) {
            const auto t_beg1 = std::chrono::steady_clock::now();
            dprof_begin_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(t_beg1 - t_beg0).count();
        }
        return layer.active_gpu_launched ? layer.active_ready_masks.data() : nullptr;
    }

    bool wait_op(ggml_tensor * op) {
        if (!valid || op == nullptr || op->op != GGML_OP_MUL_MAT_ID ||
            op->src[0] == nullptr || op->src[2] == nullptr) {
            return false;
        }
        int layer_id = -1;
        const auto part = expert_cache_parse_tensor(op->src[0]->name, layer_id);
        if (part != expert_cache_part::down || layer_id < 0 || !ggml_cpu_expert_cache_supports_ids(op->src[2])) {
            return false;
        }
        expert_cache_layer * layer_ptr = nullptr;
        bool need_wait = false;
        {
            std::lock_guard<std::mutex> lock(state_mutex);
            auto lit = layers.find(layer_id);
            if (lit == layers.end()) {
                return false;
            }
            layer_ptr = lit->second.get();
            auto & layer = *layer_ptr;
            if (!layer.compatible || !layer.active || layer.active_ids != op->src[2] ||
                !layer.active_gpu_launched || !layer.active_prefill_async || layer.active_deferred) {
                return false;
            }
            need_wait = !layer.active_prefill_waited;
        }
        if (need_wait) {
            const bool measure = prefill_profile || prefill_auto_tune;
            const auto t0 = measure ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            wait_prefill_dispatch();
            if (prefill_profile) {
                const auto t1 = std::chrono::steady_clock::now();
                prof_wait_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
            }
            if (prefill_auto_tune) {
                auto & r = prefill_ring;
                if (r.last_has_hits && !r.last_alloc_spike && r.last_n_tokens >= 64) {
                    const double cpu_us = (double) std::chrono::duration_cast<std::chrono::microseconds>(t0 - r.last_dispatch_start).count();
                    const double gpu_us = (double) std::chrono::duration_cast<std::chrono::microseconds>(r.last_gpu_done - r.last_dispatch_start).count();
                    const double max_us = std::max(cpu_us, gpu_us);
                    if (max_us >= 200.0) {
                        const double err = (cpu_us - gpu_us) / max_us;
                        if (std::fabs(err) >= 0.05) {
                            std::lock_guard<std::mutex> lock(state_mutex);
                            ++prefill_auto_steps;
                            const double gain = prefill_auto_steps <= 28 ? 35.0 : 12.0;
                            const double max_step = prefill_auto_steps <= 28 ? 20.0 : 5.0;
                            double step = std::max(-max_step, std::min(max_step, err * gain));
                            if (prefill_auto_load > 100.0 || (prefill_auto_load >= 100.0 && step > 0.0)) {
                                step *= 0.5;
                            }
                            prefill_auto_load = std::max(10.0, std::min(160.0, prefill_auto_load + step));
                            if (prefill_auto_load <= 100.0) {
                                prefill_hit_pct = (int) std::lround(prefill_auto_load);
                                prefill_gpu_miss_pct = 0;
                            } else {
                                prefill_hit_pct = 100;
                                prefill_gpu_miss_pct = (int) std::lround(prefill_auto_load - 100.0);
                            }
                        }
                    }
                }
            }
            layer_ptr->active_prefill_waited = true;
        }
        return true;
    }

    void scatter_op(ggml_tensor * op, int ith, int nth) {
        if (!valid || op == nullptr || op->op != GGML_OP_MUL_MAT_ID ||
            op->src[0] == nullptr || op->src[2] == nullptr) {
            return;
        }
        int layer_id = -1;
        const auto part = expert_cache_parse_tensor(op->src[0]->name, layer_id);
        if (part != expert_cache_part::down || layer_id < 0) {
            return;
        }
        auto lit = layers.find(layer_id);
        if (lit == layers.end()) {
            return;
        }
        auto & layer = *lit->second;
        if (!layer.compatible || !layer.active || layer.active_ids != op->src[2] ||
            !layer.active_gpu_launched || !layer.active_prefill_async || layer.active_deferred ||
            !layer.active_prefill_waited) {
            return;
        }

        const auto t0 = (ith == 0 && prefill_profile) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const int64_t out_dim = op->ne[0];
        const size_t output_row_bytes = (size_t) out_dim * sizeof(float);
        const int64_t n_tokens = layer.active_prefill_n_tokens;
        const int64_t n_ids    = layer.active_prefill_n_ids;
        const uint8_t * src_base = (const uint8_t *) output_ptr;
        uint8_t * dst_base = (uint8_t *) op->data;
        const size_t nb1_out = op->nb[1];
        const size_t nb2_out = op->nb[2];

        const auto copy_f16_to_f32 = [](float * __restrict__ dst, const uint16_t * __restrict__ src, int64_t n) {
            int64_t k = 0;
#if defined(__AVX512F__)
            for (; k + 15 < n; k += 16) {
                const __m256i h = _mm256_loadu_si256((const __m256i *) (src + k));
                _mm512_storeu_ps(dst + k, _mm512_cvtph_ps(h));
            }
#elif defined(__F16C__)
            for (; k + 7 < n; k += 8) {
                const __m128i h = _mm_loadu_si128((const __m128i *) (src + k));
                _mm256_storeu_ps(dst + k, _mm256_cvtph_ps(h));
            }
#endif
            for (; k < n; ++k) {
                dst[k] = ggml_fp16_to_fp32((ggml_fp16_t) src[k]);
            }
        };

        const bool do_capture_act =
            layer.active_prefill_capture_act &&
            op->src[1] != nullptr &&
            op->src[1]->type == GGML_TYPE_F32 &&
            op->src[1]->ne[0] == layer.ffn_dim &&
            op->src[1]->ne[1] == n_ids &&
            op->src[1]->ne[2] == n_tokens;
        const size_t act_row_bytes = (size_t) layer.ffn_dim * sizeof(float);
        const uint8_t * act_hit_base  = do_capture_act ? src_base + layer.active_prefill_hit_act_byte_base  : nullptr;
        const uint8_t * act_miss_base = do_capture_act ? src_base + layer.active_prefill_miss_act_byte_base : nullptr;
        uint8_t * act_dst_base = do_capture_act ? (uint8_t *) op->src[1]->data : nullptr;
        const size_t act_nb1 = do_capture_act ? op->src[1]->nb[1] : 0;
        const size_t act_nb2 = do_capture_act ? op->src[1]->nb[2] : 0;

        size_t miss_src_byte_base = 0;
        if (layer.active_prefill_native_hits) {
            const bool hits_f16 = layer.active_prefill_hits_f16;
            const size_t hit_row_bytes = hits_f16 ? (size_t) out_dim * sizeof(uint16_t) : output_row_bytes;
            const uint64_t all_mask = n_ids >= 64 ? ~UINT64_C(0) : ((UINT64_C(1) << n_ids) - 1);
            const bool contiguous_slots = nb1_out == output_row_bytes;
            const bool contiguous_act_slots = do_capture_act && act_nb1 == act_row_bytes;
            const size_t tok_src_bytes = (size_t) n_ids * hit_row_bytes;
            const size_t act_tok_src_bytes = (size_t) n_ids * act_row_bytes;
            for (int64_t token = ith; token < n_tokens; token += nth) {
                const uint64_t mask = layer.active_hit_masks[(size_t) token];
                if (mask == 0) {
                    continue;
                }
                const uint8_t * tok_src = src_base + (size_t) token * tok_src_bytes;
                uint8_t * tok_dst = dst_base + (size_t) token * nb2_out;
                if (hits_f16) {
                    if (contiguous_slots && mask == all_mask) {
                        copy_f16_to_f32((float *) tok_dst, (const uint16_t *) tok_src, n_ids * out_dim);
                    } else {
                        uint64_t m = mask;
                        while (m != 0) {
                            const int id = __builtin_ctzll(m);
                            m &= m - 1;
                            copy_f16_to_f32(
                                (float *) (tok_dst + (size_t) id * nb1_out),
                                (const uint16_t *) (tok_src + (size_t) id * hit_row_bytes),
                                out_dim);
                        }
                    }
                } else if (contiguous_slots && mask == all_mask) {
                    memcpy(tok_dst, tok_src, tok_src_bytes);
                } else {
                    uint64_t m = mask;
                    while (m != 0) {
                        const int id = __builtin_ctzll(m);
                        m &= m - 1;
                        memcpy(tok_dst + (size_t) id * nb1_out,
                               tok_src + (size_t) id * hit_row_bytes, hit_row_bytes);
                    }
                }
                if (do_capture_act) {
                    const uint8_t * act_tok_src = act_hit_base + (size_t) token * act_tok_src_bytes;
                    uint8_t * act_tok_dst = act_dst_base + (size_t) token * act_nb2;
                    if (contiguous_act_slots && mask == all_mask) {
                        memcpy(act_tok_dst, act_tok_src, act_tok_src_bytes);
                    } else {
                        uint64_t m = mask;
                        while (m != 0) {
                            const int id = __builtin_ctzll(m);
                            m &= m - 1;
                            memcpy(act_tok_dst + (size_t) id * act_nb1,
                                   act_tok_src + (size_t) id * act_row_bytes, act_row_bytes);
                        }
                    }
                }
            }
            miss_src_byte_base = (size_t) n_tokens * tok_src_bytes;
        }

        const size_t n_miss_rows = layer.active_route_positions.size();
        for (size_t i = (size_t) ith; i < n_miss_rows; i += (size_t) nth) {
            const int32_t route = layer.active_route_positions[i];
            if (route < 0) {
                continue;
            }
            const size_t token = (size_t) route / (size_t) op->ne[1];
            const size_t id    = (size_t) route % (size_t) op->ne[1];
            memcpy(dst_base + id * nb1_out + token * nb2_out,
                   src_base + miss_src_byte_base + i * output_row_bytes, output_row_bytes);
            if (do_capture_act) {
                memcpy(act_dst_base + id * act_nb1 + token * act_nb2,
                       act_miss_base + i * act_row_bytes, act_row_bytes);
            }
        }

        if (ith == 0) {
            layer.active_prefill_scattered = true;
            if (prefill_profile) {
                const auto t1 = std::chrono::steady_clock::now();
                prof_scatter_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
            }
        }
    }

    void end(ggml_tensor * op) {
        if (!valid || op == nullptr || op->op != GGML_OP_MUL_MAT_ID ||
            op->src[0] == nullptr || op->src[2] == nullptr) {
            return;
        }

        int layer_id = -1;
        const auto part = expert_cache_parse_tensor(op->src[0]->name, layer_id);
        if (part == expert_cache_part::none || layer_id < 0 || !ggml_cpu_expert_cache_supports_ids(op->src[2])) {
            return;
        }

        const bool is_decode_prof = decode_profile && op->src[2]->ne[1] == 1;
        const auto t_end0 = is_decode_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        expert_cache_layer * layer_ptr = nullptr;
        bool launched = false;
        bool prefill_async = false;
        int output_rows = 0;
        const std::vector<int32_t> * route_positions = nullptr;
        size_t output_row_bytes = 0;

        {
            std::lock_guard<std::mutex> lock(state_mutex);
            auto lit = layers.find(layer_id);
            if (lit == layers.end()) {
                return;
            }
            layer_ptr = lit->second.get();
            auto & layer = *layer_ptr;
            if (part != expert_cache_part::down && !layer.projection_only) {
                return;
            }
            if (!layer.compatible || !layer.active || layer.active_ids != op->src[2]) {
                return;
            }
            launched = layer.active_gpu_launched;
            const bool deferred = launched && layer.active_deferred;
            if (deferred) {
                ggml_backend_event_record(layer_ptr->reads_done, compute_backend);
                layer_ptr->reads_recorded = true;
                ++layer_ptr->reads_epoch;
                pending_output = op;
                if (is_decode_prof) {
                    ++dprof_layers;
                    if (layer_ptr->dprof_op_start != std::chrono::steady_clock::time_point{}) {
                        dprof_cpu_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(t_end0 - layer_ptr->dprof_op_start).count();
                        layer_ptr->dprof_op_start = {};
                    }
                    dprof_hit_routes += (uint64_t) layer_ptr->active_hits;
                    dprof_total_routes += (uint64_t) op->src[2]->ne[0];
                    if (layer_ptr->active_hits == op->src[2]->ne[0]) {
                        ++dprof_all_hit;
                    } else if (layer_ptr->active_hits == 0) {
                        ++dprof_zero_hit;
                    } else {
                        ++dprof_partial;
                    }
                }
                observe_locked(*layer_ptr, layer_id, op->src[2]);
                clear_active_locked(*layer_ptr);
                if (is_decode_prof) {
                    const auto t_end1 = std::chrono::steady_clock::now();
                    dprof_end_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(t_end1 - t_end0).count();
                }
                return;
            }
            prefill_async = launched && layer.active_prefill_async;
            route_positions = &layer.active_route_positions;
            output_rows = (int) route_positions->size();
            output_row_bytes = (size_t) op->ne[0] * sizeof(float);
        }

        if (launched) {
            if (prefill_async) {
                if (!layer_ptr->active_prefill_waited) {
                    wait_op(op);
                }
                if (!layer_ptr->active_prefill_scattered) {
                    scatter_op(op, 0, 1);
                }
            } else {
                ggml_backend_synchronize(compute_backend);
                const uint8_t * src = (const uint8_t *) output_ptr;
                const int64_t n_ids_out = op->ne[1];
                const size_t nb1_out = op->nb[1];
                const size_t nb2_out = op->nb[2];
                uint8_t * dst_base = (uint8_t *) op->data;
                for (int i = 0; i < output_rows; ++i) {
                    const int32_t route = (*route_positions)[(size_t) i];
                    if (route < 0) {
                        continue;
                    }
                    const size_t token = (size_t) route / (size_t) n_ids_out;
                    const size_t id = (size_t) route % (size_t) n_ids_out;
                    memcpy(dst_base + id * nb1_out + token * nb2_out,
                           src + (size_t) i * output_row_bytes, output_row_bytes);
                }
            }
        }

        {
            const auto t0 = prefill_async && prefill_profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            std::lock_guard<std::mutex> lock(state_mutex);
            // Layer storage stays valid until the workers stop.
            if (part == expert_cache_part::down) {
                observe_locked(*layer_ptr, layer_id, op->src[2]);
            }
            clear_active_locked(*layer_ptr);
            if (prefill_async && prefill_profile) {
                const auto t1 = std::chrono::steady_clock::now();
                prof_obs_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
            }
        }
    }

private:

    expert_cache_layer & get_layer(int layer_id) {
        auto & ptr = layers[layer_id];
        if (!ptr) {
            ptr = std::make_unique<expert_cache_layer>();
        }
        return *ptr;
    }

    static void register_part(expert_cache_layer & layer, expert_cache_part part, const ggml_tensor * weights) {
        switch (part) {
            case expert_cache_part::gate:    layer.gate    = weights; break;
            case expert_cache_part::up:      layer.up      = weights; break;
            case expert_cache_part::gate_up: layer.gate_up = weights; break;
            case expert_cache_part::down:    layer.down    = weights; break;
            case expert_cache_part::none:                         break;
        }
    }

    void free_template(expert_cache_template & t) {
        if (t.ctx != nullptr) {
            ggml_free(t.ctx);
            t.ctx = nullptr;
        }
    }

    void free_layer(expert_cache_layer & layer) {
        if (layer.reads_done != nullptr) {
            ggml_backend_event_free(layer.reads_done);
            layer.reads_done = nullptr;
        }
        for (auto & t : layer.templates) {
            if (t) {
                free_template(*t);
            }
        }
        for (auto & templates : layer.projection_templates) {
            for (auto & t : templates) {
                if (t) {
                    free_template(*t);
                }
            }
        }
        if (layer.cache_buffer != nullptr) {
            ggml_backend_buffer_free(layer.cache_buffer);
            layer.cache_buffer = nullptr;
        }
        if (layer.cache_ctx != nullptr) {
            ggml_free(layer.cache_ctx);
            layer.cache_ctx = nullptr;
        }
    }

    bool prepare_layer(expert_cache_layer & layer, int layer_id) {
        if (layer.disabled) {
            return false;
        }
        if (layer.cache_buffer != nullptr) {
            return true;
        }

        layer.parts.clear();
        if (layer.gate_up != nullptr) {
            if (layer.down == nullptr) {
                return false;
            }
            layer.parts = { layer.gate_up, layer.down };
        } else {
            if (layer.up == nullptr || layer.down == nullptr) {
                return false;
            }
            layer.parts = { layer.up, layer.down };
            if (layer.gate != nullptr) {
                layer.parts.insert(layer.parts.begin(), layer.gate);
            }
        }

        layer.n_expert = layer.down->ne[2];
        if (layer.n_expert <= 0) {
            layer.disabled = true;
            return false;
        }

        layer.bundle_bytes = 0;
        layer.part_bytes.clear();
        for (const auto * tensor : layer.parts) {
            if (tensor == nullptr || (tensor->data == nullptr && (nvme_store == nullptr || !nvme_store->has_tensor(tensor))) ||
                tensor->ne[2] != layer.n_expert || tensor->ne[3] != 1) {
                layer.disabled = true;
                return false;
            }
            const size_t bytes = ggml_nbytes(tensor) / (size_t) layer.n_expert;
            if (bytes == 0 || tensor->nb[2] != bytes) {
                fprintf(stderr, "expert_cache: layer %d has non-contiguous expert slices in %s; disabling cache for layer\n",
                        layer_id, tensor->name);
                layer.disabled = true;
                return false;
            }
            if (is_cpu_repack_tensor(tensor) &&
                tensor->type != GGML_TYPE_ZNQ2_S && tensor->type != GGML_TYPE_ZNQ2_SM && tensor->type != GGML_TYPE_ZNQ3_SM && tensor->type != GGML_TYPE_ZNQ4_SM && tensor->type != GGML_TYPE_ZNQ5_SM && tensor->type != GGML_TYPE_ZNQ6_SM && tensor->type != GGML_TYPE_ZNQ7_SM && tensor->type != GGML_TYPE_ZNQ2_M && tensor->type != GGML_TYPE_ZNQ2_L && tensor->type != GGML_TYPE_ZNQ3_S && tensor->type != GGML_TYPE_ZNQ3_M && tensor->type != GGML_TYPE_ZNQ3_L && tensor->type != GGML_TYPE_ZNQ4_S && tensor->type != GGML_TYPE_ZNQ4_M && tensor->type != GGML_TYPE_ZNQ4_L && tensor->type != GGML_TYPE_ZNQ5_S && tensor->type != GGML_TYPE_ZNQ5_M && tensor->type != GGML_TYPE_ZNQ5_L && tensor->type != GGML_TYPE_ZNQ6_S && tensor->type != GGML_TYPE_ZNQ6_M && tensor->type != GGML_TYPE_ZNQ6_L && tensor->type != GGML_TYPE_ZNQ7_S && tensor->type != GGML_TYPE_ZNQ7_M && tensor->type != GGML_TYPE_ZNQ7_L && tensor->type != GGML_TYPE_MXFP4) {
                fprintf(stderr, "expert_cache: layer %d CPU_REPACK type %s is not convertible to native GPU layout\n",
                        layer_id, ggml_type_name(tensor->type));
                layer.disabled = true;
                return false;
            }
            layer.part_bytes.push_back(bytes);
            layer.bundle_bytes += bytes;
        }


        ggml_init_params ctx_params = {
            /*.mem_size   =*/ (layer.parts.size() + 4) * ggml_tensor_overhead() + 1024,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        layer.cache_ctx = ggml_init(ctx_params);
        if (layer.cache_ctx == nullptr) {
            layer.disabled = true;
            return false;
        }

        layer.cache_parts.clear();
        for (const auto * src : layer.parts) {
            auto * cached = ggml_new_tensor_3d(layer.cache_ctx, src->type, src->ne[0], src->ne[1], (int64_t) slots);
            layer.cache_parts.push_back(cached);
        }

        const size_t alignment = ggml_backend_buft_get_alignment(device_buft);
        std::vector<size_t> offsets(layer.cache_parts.size());
        size_t cache_bytes = 0;
        for (size_t i = 0; i < layer.cache_parts.size(); ++i) {
            cache_bytes = GGML_PAD(cache_bytes, alignment);
            offsets[i] = cache_bytes;
            cache_bytes += GGML_PAD(ggml_backend_buft_get_alloc_size(device_buft, layer.cache_parts[i]), alignment);
        }

        layer.cache_buffer = ggml_backend_buft_alloc_buffer(device_buft, cache_bytes);
        if (layer.cache_buffer == nullptr) {
            fprintf(stderr, "expert_cache: failed to allocate %.1f MiB for layer %d cache\n",
                    (double) cache_bytes / (1024.0 * 1024.0), layer_id);
            ggml_free(layer.cache_ctx);
            layer.cache_ctx = nullptr;
            layer.disabled = true;
            return false;
        }
        ggml_backend_buffer_set_usage(layer.cache_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        auto * base = (uint8_t *) ggml_backend_buffer_get_base(layer.cache_buffer);
        for (size_t i = 0; i < layer.cache_parts.size(); ++i) {
            if (ggml_backend_tensor_alloc(layer.cache_buffer, layer.cache_parts[i], base + offsets[i]) != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "expert_cache: failed to bind layer %d cache tensor\n", layer_id);
                ggml_backend_buffer_free(layer.cache_buffer);
                layer.cache_buffer = nullptr;
                ggml_free(layer.cache_ctx);
                layer.cache_ctx = nullptr;
                layer.cache_parts.clear();
                layer.disabled = true;
                return false;
            }
        }

        for (size_t i = 0; i < layer.parts.size(); ++i) {
            const auto * src = layer.parts[i];
            auto * cached = layer.cache_parts[i];
            if (src == layer.gate)    { layer.cache_gate = cached; }
            if (src == layer.up)      { layer.cache_up = cached; }
            if (src == layer.gate_up) { layer.cache_gate_up = cached; }
            if (src == layer.down)    { layer.cache_down = cached; }
        }

        layer.expert_to_slot.assign((size_t) layer.n_expert, -1);
        layer.slot_to_expert.assign(slots, -1);
        layer.slot_stamp.assign(slots, 0);
        layer.slot_generation.assign(slots, 0);
        layer.slot_ready.assign(slots, 0);
        layer.slot_cold.assign(slots, 0);
        layer.last_seen.assign((size_t) layer.n_expert, -1);
        layer.expert_heat.assign((size_t) layer.n_expert, 0.0f);
        layer.decay_tokens = 0;
        layer.admissions.reserve((size_t) layer.n_expert);
        layer.cold_admissions.reserve((size_t) layer.n_expert);
        layer.admission_pending.assign((size_t) layer.n_expert, 0);
        layer.next_free_slot = 0;

        return true;
    }

    void discover_locked(expert_cache_layer & layer, const ggml_tensor * down_op) {
        const bool checked = layer.checked;
        const bool projection = layer.projection_only;
        const auto dimensions = std::array<int64_t, 4>{ layer.n_expert_used, layer.input_dim, layer.ffn_dim, layer.output_dim };
        const bool was_relu_sqr = layer.is_relu_sqr;
        const float was_relu_clamp = layer.relu_clamp;
        const auto glu_params = layer.glu_params;
        const auto gate_params = layer.gate_params;
        const auto up_params = layer.up_params;
        const auto gate_up_params = layer.gate_up_params;
        const auto down_params = layer.down_params;
        detect_locked(layer, down_op);
        layer.projection_only = host_intermediates || layer.force_projection || !layer.compatible;
        if (layer.projection_only && layer.down && (layer.up || layer.gate_up)) {
            layer.n_expert_used = down_op->src[2]->ne[0];
            layer.input_dim = layer.gate_up ? layer.gate_up->ne[0] : layer.up->ne[0];
            layer.ffn_dim = layer.down->ne[0];
            layer.output_dim = layer.down->ne[1];
            layer.compatible = true;
        }
        const auto new_dimensions = std::array<int64_t, 4>{ layer.n_expert_used, layer.input_dim, layer.ffn_dim, layer.output_dim };
        if (!checked || projection != layer.projection_only || dimensions != new_dimensions ||
            was_relu_sqr != layer.is_relu_sqr || was_relu_clamp != layer.relu_clamp ||
            glu_params != layer.glu_params || gate_params != layer.gate_params || up_params != layer.up_params ||
            gate_up_params != layer.gate_up_params || down_params != layer.down_params) {
            for (auto & t : layer.templates) {
                if (t) {
                    free_template(*t);
                }
            }
            layer.templates.clear();
            for (auto & templates : layer.projection_templates) {
                for (auto & t : templates) {
                    if (t) {
                        free_template(*t);
                    }
                }
                templates.clear();
            }
            const size_t count = ((size_t) layer.n_expert_used + 1) * EXPERT_CACHE_BATCH_SIZES;
            layer.templates.resize(count);
            layer.template_failed.assign(count, 0);
            for (size_t i = 0; i < layer.projection_templates.size(); ++i) {
                layer.projection_templates[i].resize(count);
                layer.projection_failed[i].assign(count, 0);
            }
        }
    }

    static ggml_tensor * apply_relu_sqr(ggml_context * ctx, ggml_tensor * x, float limit) {
        if (limit > 0.0f) {
            x = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, x, 1.0f / limit)), limit);
        }
        return ggml_sqr(ctx, ggml_relu(ctx, x));
    }

    void detect_locked(expert_cache_layer & layer, const ggml_tensor * down_op) {
        layer.checked = true;
        layer.compatible = false;
        layer.is_relu_sqr = false;
        layer.relu_clamp = 0.0f;

        if (layer.down == nullptr) {
            return;
        }
        if (down_op->src[0] != layer.down || down_op->src[1] == nullptr || down_op->src[2] == nullptr) {
            return;
        }

        const ggml_tensor * act = down_op->src[1];
        if (act->op == GGML_OP_SQR &&
            layer.gate_up == nullptr && layer.gate == nullptr && layer.up != nullptr) {
            const ggml_tensor * relu_op = act->src[0];
            if (relu_op == nullptr || relu_op->op != GGML_OP_UNARY || ggml_get_unary_op(relu_op) != GGML_UNARY_OP_RELU) {
                return;
            }
            const ggml_tensor * up_op = relu_op->src[0];
            float clamp_limit = 0.0f;
            if (up_op != nullptr && up_op->op == GGML_OP_SCALE) {
                float limit = 0.0f;
                memcpy(&limit, up_op->op_params, sizeof(limit));
                const ggml_tensor * tanh_op = up_op->src[0];
                if (limit <= 0.0f || tanh_op == nullptr || tanh_op->op != GGML_OP_UNARY ||
                    ggml_get_unary_op(tanh_op) != GGML_UNARY_OP_TANH) {
                    return;
                }
                const ggml_tensor * scale_in = tanh_op->src[0];
                if (scale_in == nullptr || scale_in->op != GGML_OP_SCALE) {
                    return;
                }
                float inv_limit = 0.0f;
                memcpy(&inv_limit, scale_in->op_params, sizeof(inv_limit));
                const float prod = inv_limit * limit;
                if (prod < 0.9999f || prod > 1.0001f) {
                    return;
                }
                clamp_limit = limit;
                up_op = scale_in->src[0];
            }
            if (up_op == nullptr || up_op->op != GGML_OP_MUL_MAT_ID ||
                up_op->src[0] != layer.up || up_op->src[1] == nullptr ||
                up_op->src[2] != down_op->src[2] ||
                !supports_input(up_op) || !ggml_is_contiguous(up_op->src[1])) {
                return;
            }
            const ggml_tensor * input = up_op->src[1];
            if (input->ne[1] != 1 || input->ne[2] != down_op->src[2]->ne[1] || input->ne[3] != 1 ||
                up_op->ne[2] != input->ne[2] || down_op->ne[2] != input->ne[2] ||
                act->ne[0] != up_op->ne[0] || act->ne[1] != up_op->ne[1] ||
                down_op->ne[1] != down_op->src[2]->ne[0]) {
                return;
            }
            layer.n_expert_used = down_op->src[2]->ne[0];
            if (layer.n_expert_used <= 0 || layer.n_expert_used > 64) {
                return;
            }
            layer.input_dim = input->ne[0];
            layer.ffn_dim = act->ne[0];
            layer.output_dim = down_op->ne[0];
            layer.is_relu_sqr = true;
            layer.relu_clamp = clamp_limit;
            memcpy(layer.up_params.data(), up_op->op_params, GGML_MAX_OP_PARAMS);
            memcpy(layer.down_params.data(), down_op->op_params, GGML_MAX_OP_PARAMS);
            layer.compatible = true;
            return;
        }

        if (act->op != GGML_OP_GLU || act->src[0] == nullptr || act->src[1] == nullptr) {
            return;
        }

        const ggml_tensor * input = nullptr;

        if (layer.gate_up != nullptr) {
            const ggml_tensor * gate_view = act->src[0];
            const ggml_tensor * up_view   = act->src[1];

            if (gate_view->op != GGML_OP_VIEW || up_view->op != GGML_OP_VIEW ||
                gate_view->src[0] == nullptr || gate_view->src[0] != up_view->src[0]) {
                return;
            }

            const ggml_tensor * gate_up_op = gate_view->src[0];
            if (gate_up_op->op != GGML_OP_MUL_MAT_ID ||
                gate_up_op->src[0] != layer.gate_up ||
                gate_up_op->src[1] == nullptr ||
                gate_up_op->src[2] != down_op->src[2] ||
                !supports_input(gate_up_op) ||
                !ggml_is_contiguous(gate_up_op->src[1])) {
                return;
            }

            if (gate_view->view_offs != 0 || up_view->view_offs != gate_view->ne[0] * gate_up_op->nb[0] ||
                gate_view->ne[3] != 1 || up_view->ne[3] != 1) {
                return;
            }
            for (int dim = 0; dim < GGML_MAX_DIMS; ++dim) {
                if (gate_view->nb[dim] != gate_up_op->nb[dim] || up_view->nb[dim] != gate_up_op->nb[dim]) {
                    return;
                }
            }

            input = gate_up_op->src[1];
            if (input->ne[1] != 1 || input->ne[2] != down_op->src[2]->ne[1] || input->ne[3] != 1 ||
                gate_up_op->ne[2] != input->ne[2] || gate_view->ne[2] != input->ne[2] ||
                up_view->ne[2] != input->ne[2] || down_op->ne[2] != input->ne[2]) {
                return;
            }
            if (gate_view->ne[0] != up_view->ne[0] ||
                gate_view->ne[1] != up_view->ne[1] ||
                gate_up_op->ne[0] != 2 * gate_view->ne[0] ||
                gate_up_op->ne[1] != gate_view->ne[1] ||
                act->ne[0] != gate_view->ne[0] ||
                act->ne[1] != gate_view->ne[1] ||
                down_op->ne[1] != down_op->src[2]->ne[0]) {
                return;
            }

            memcpy(layer.gate_up_params.data(), gate_up_op->op_params, GGML_MAX_OP_PARAMS);
        } else {
            if (layer.gate == nullptr || layer.up == nullptr) {
                return;
            }

            const ggml_tensor * gate_op = act->src[0];
            const ggml_tensor * up_op   = act->src[1];
            if (gate_op->op != GGML_OP_MUL_MAT_ID || up_op->op != GGML_OP_MUL_MAT_ID ||
                gate_op->src[0] != layer.gate || up_op->src[0] != layer.up ||
                gate_op->src[1] == nullptr || gate_op->src[1] != up_op->src[1] ||
                gate_op->src[2] != down_op->src[2] || up_op->src[2] != down_op->src[2] ||
                !supports_input(gate_op) || !supports_input(up_op) || !ggml_is_contiguous(gate_op->src[1])) {
                return;
            }

            input = gate_op->src[1];
            if (input->ne[1] != 1 || input->ne[2] != down_op->src[2]->ne[1] || input->ne[3] != 1 ||
                gate_op->ne[2] != input->ne[2] || up_op->ne[2] != input->ne[2] || down_op->ne[2] != input->ne[2]) {
                return;
            }
            if (gate_op->ne[0] != up_op->ne[0] || gate_op->ne[1] != up_op->ne[1] ||
                act->ne[0] != gate_op->ne[0] || act->ne[1] != gate_op->ne[1] ||
                down_op->ne[1] != down_op->src[2]->ne[0]) {
                return;
            }

            memcpy(layer.gate_params.data(), gate_op->op_params, GGML_MAX_OP_PARAMS);
            memcpy(layer.up_params.data(), up_op->op_params, GGML_MAX_OP_PARAMS);
        }

        layer.n_expert_used = down_op->src[2]->ne[0];
        if (layer.n_expert_used <= 0 || layer.n_expert_used > 64) {
            return;
        }
        layer.input_dim = input->ne[0];
        layer.ffn_dim = act->ne[0];
        layer.output_dim = down_op->ne[0];
        layer.glu_op = ggml_get_glu_op(act);
        memcpy(layer.glu_params.data(), act->op_params, GGML_MAX_OP_PARAMS);
        memcpy(layer.down_params.data(), down_op->op_params, GGML_MAX_OP_PARAMS);
        layer.compatible = true;
    }

    bool allocate_template(expert_cache_template & t) {
        if (t.workspace_generation != 0 && t.workspace_generation == workspace_generation) {
            return true;
        }
        ggml_backend_synchronize(compute_backend);
        if (t.workspace_generation != 0) {
            const auto begin = reinterpret_cast<uintptr_t>(ggml_get_mem_buffer(t.ctx));
            const auto end = begin + ggml_get_mem_size(t.ctx);
            for (auto * tensor = ggml_get_first_tensor(t.ctx); tensor; tensor = ggml_get_next_tensor(t.ctx, tensor)) {
                const auto * root = tensor;
                while (root->view_src) {
                    root = root->view_src;
                }
                const auto address = reinterpret_cast<uintptr_t>(root);
                if (address < begin || address >= end) {
                    continue;
                }
                tensor->data = nullptr;
                tensor->buffer = nullptr;
            }
        }
        if (workspace == nullptr) {
            workspace = ggml_gallocr_new(device_buft);
        }
        const size_t before = ggml_gallocr_get_buffer_size(workspace, 0);
        if (!ggml_gallocr_alloc_graph(workspace, t.graph)) {
            return false;
        }
        if (before != ggml_gallocr_get_buffer_size(workspace, 0)) {
            ++workspace_generation;
        }
        t.workspace_generation = workspace_generation;
        return true;
    }

    expert_cache_template * get_template_locked(expert_cache_layer & layer, int hit_count, int batch_size) {
        int batch_idx = 0;
        while ((1 << batch_idx) < batch_size) {
            ++batch_idx;
        }
        GGML_ASSERT(batch_idx < EXPERT_CACHE_BATCH_SIZES && batch_size == (1 << batch_idx));
        const size_t key = (size_t) hit_count * EXPERT_CACHE_BATCH_SIZES + batch_idx;
        if (hit_count <= 0 || hit_count > layer.n_expert_used ||
            key >= layer.templates.size() || layer.template_failed[key]) {
            return nullptr;
        }
        if (layer.templates[key]) {
            return allocate_template(*layer.templates[key]) ? layer.templates[key].get() : nullptr;
        }

        auto t = std::make_unique<expert_cache_template>();
        const size_t graph_size = 24;
        ggml_init_params params = {
            /*.mem_size   =*/ 32 * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false) + 4096,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        t->ctx = ggml_init(params);
        if (t->ctx == nullptr) {
            layer.template_failed[key] = 1;
            return nullptr;
        }

        t->ids = ggml_new_tensor_2d(t->ctx, GGML_TYPE_I32, hit_count, batch_size);
        t->input_q8 = layer.input_dim % ggml_blck_size(GGML_TYPE_Q8_1) == 0;
        t->input = ggml_new_tensor_3d(t->ctx, t->input_q8 ? GGML_TYPE_Q8_1 : GGML_TYPE_F32, layer.input_dim, 1, batch_size);

        if (t->input_q8) {
            const auto supports_q8 = [&](ggml_tensor * weights, const std::array<uint8_t, GGML_MAX_OP_PARAMS> & op_params) {
                auto * probe = ggml_mul_mat_id(t->ctx, weights, t->input, t->ids);
                memcpy(probe->op_params, op_params.data(), GGML_MAX_OP_PARAMS);
                return ggml_backend_supports_op(compute_backend, probe);
            };
            t->input_q8 = layer.cache_gate_up ? supports_q8(layer.cache_gate_up, layer.gate_up_params) :
                layer.is_relu_sqr ? supports_q8(layer.cache_up, layer.up_params) :
                supports_q8(layer.cache_gate, layer.gate_params) && supports_q8(layer.cache_up, layer.up_params);
            if (!t->input_q8) {
                t->input = ggml_new_tensor_3d(t->ctx, GGML_TYPE_F32, layer.input_dim, 1, batch_size);
            }
        }

        t->graph = ggml_new_graph_custom(t->ctx, graph_size, false);
        ggml_tensor * act = nullptr;

        if (layer.cache_gate_up != nullptr && t->input_q8) {
            auto * weights = layer.cache_gate_up;
            const int64_t n_ff = weights->ne[1] / 2;
            auto * gate_weights = ggml_view_3d(t->ctx, weights,
                    weights->ne[0], n_ff, weights->ne[2], weights->nb[1], weights->nb[2], 0);
            auto * up_weights = ggml_view_3d(t->ctx, weights,
                    weights->ne[0], n_ff, weights->ne[2], weights->nb[1], weights->nb[2], n_ff * weights->nb[1]);

            // Keep weight views before both matmuls so the native Q8_1 GLU/down fusion can match.
            ggml_build_forward_expand(t->graph, gate_weights);
            ggml_build_forward_expand(t->graph, up_weights);
            auto * gate = ggml_mul_mat_id(t->ctx, gate_weights, t->input, t->ids);
            auto * up   = ggml_mul_mat_id(t->ctx, up_weights,   t->input, t->ids);
            memcpy(gate->op_params, layer.gate_up_params.data(), GGML_MAX_OP_PARAMS);
            memcpy(up->op_params,   layer.gate_up_params.data(), GGML_MAX_OP_PARAMS);
            act = ggml_glu_split(t->ctx, gate, up, layer.glu_op);
        } else if (layer.cache_gate_up != nullptr) {
            auto * gate_up = ggml_mul_mat_id(t->ctx, layer.cache_gate_up, t->input, t->ids);
            memcpy(gate_up->op_params, layer.gate_up_params.data(), GGML_MAX_OP_PARAMS);

            GGML_ASSERT(gate_up->ne[0] % 2 == 0);
            const int64_t n_ff = gate_up->ne[0] / 2;

            auto * gate = ggml_view_3d(
                    t->ctx, gate_up,
                    n_ff, gate_up->ne[1], gate_up->ne[2],
                    gate_up->nb[1], gate_up->nb[2], 0);

            auto * up = ggml_view_3d(
                    t->ctx, gate_up,
                    n_ff, gate_up->ne[1], gate_up->ne[2],
                    gate_up->nb[1], gate_up->nb[2],
                    n_ff * gate_up->nb[0]);

            act = ggml_glu_split(t->ctx, gate, up, layer.glu_op);
        } else if (layer.is_relu_sqr) {
            auto * up = ggml_mul_mat_id(t->ctx, layer.cache_up, t->input, t->ids);
            memcpy(up->op_params, layer.up_params.data(), GGML_MAX_OP_PARAMS);
            act = apply_relu_sqr(t->ctx, up, layer.relu_clamp);
        } else {
            auto * gate = ggml_mul_mat_id(t->ctx, layer.cache_gate, t->input, t->ids);
            auto * up   = ggml_mul_mat_id(t->ctx, layer.cache_up,   t->input, t->ids);
            memcpy(gate->op_params, layer.gate_params.data(), GGML_MAX_OP_PARAMS);
            memcpy(up->op_params,   layer.up_params.data(),   GGML_MAX_OP_PARAMS);

            act = ggml_glu_split(t->ctx, gate, up, layer.glu_op);
        }

        if (!layer.is_relu_sqr) {
            memcpy(act->op_params, layer.glu_params.data(), GGML_MAX_OP_PARAMS);
        }

        t->output = ggml_mul_mat_id(t->ctx, layer.cache_down, act, t->ids);
        memcpy(t->output->op_params, layer.down_params.data(), GGML_MAX_OP_PARAMS);
        ggml_build_forward_expand(t->graph, t->output);

        if (!allocate_template(*t)) {
            free_template(*t);
            layer.template_failed[key] = 1;
            return nullptr;
        }

        for (int i = 0; i < ggml_graph_n_nodes(t->graph); ++i) {
            if (!ggml_backend_supports_op(compute_backend, ggml_graph_node(t->graph, i))) {
                free_template(*t);
                layer.template_failed[key] = 1;
                return nullptr;
            }
        }

        auto * ret = t.get();
        layer.templates[key] = std::move(t);
        return ret;
    }

    expert_cache_template * get_projection_template_locked(
            expert_cache_layer & layer, expert_cache_part part, const ggml_tensor * op, int hit_count, int batch_size) {
        size_t batch_idx = 0;
        while ((1 << batch_idx) < batch_size) {
            ++batch_idx;
        }
        const size_t key = hit_count * EXPERT_CACHE_BATCH_SIZES + batch_idx;
        auto & templates = layer.projection_templates[(size_t) part];
        auto & failed = layer.projection_failed[(size_t) part];
        if (key >= templates.size() || failed[key]) {
            return nullptr;
        }
        if (templates[key] && memcmp(templates[key]->output->op_params, op->op_params, GGML_MAX_OP_PARAMS) != 0) {
            free_template(*templates[key]);
            templates[key].reset();
        }
        if (templates[key]) {
            return allocate_template(*templates[key]) ? templates[key].get() : nullptr;
        }
        ggml_tensor * weights = nullptr;
        switch (part) {
            case expert_cache_part::gate:    weights = layer.cache_gate; break;
            case expert_cache_part::up:      weights = layer.cache_up; break;
            case expert_cache_part::gate_up: weights = layer.cache_gate_up; break;
            case expert_cache_part::down:    weights = layer.cache_down; break;
            case expert_cache_part::none: return nullptr;
        }
        if (!weights) {
            return nullptr;
        }
        auto t = std::make_unique<expert_cache_template>();
        t->ctx = ggml_init({ 4 * ggml_tensor_overhead() + ggml_graph_overhead_custom(8, false), nullptr, true });
        if (!t->ctx) {
            return nullptr;
        }
        t->input = ggml_new_tensor_3d(t->ctx, GGML_TYPE_F32, weights->ne[0], hit_count, batch_size);
        t->ids = ggml_new_tensor_2d(t->ctx, GGML_TYPE_I32, hit_count, batch_size);
        t->output = ggml_mul_mat_id(t->ctx, weights, t->input, t->ids);
        memcpy(t->output->op_params, op->op_params, GGML_MAX_OP_PARAMS);
        t->graph = ggml_new_graph_custom(t->ctx, 8, false);
        ggml_build_forward_expand(t->graph, t->output);
        if (!ggml_backend_supports_op(compute_backend, t->output) || !allocate_template(*t)) {
            free_template(*t);
            failed[key] = 1;
            return nullptr;
        }
        auto * result = t.get();
        templates[key] = std::move(t);
        return result;
    }

    bool prepare_merge_locked(expert_cache_layer & layer, const ggml_tensor * ids) {
        GGML_ASSERT(pending_output == nullptr);
        if (!merge) {
            auto m = std::make_unique<expert_cache_merge>();
            ggml_init_params params = {
                /*.mem_size   =*/ 8 * ggml_tensor_overhead() + ggml_graph_overhead_custom(8, false),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            m->ctx = ggml_init(params);
            m->allocator = ggml_gallocr_new(device_buft);
            m->copied = ggml_backend_event_new(ggml_backend_get_device(compute_backend));
            m->dst_ready = ggml_backend_event_new(ggml_backend_get_device(compute_backend));
            if (m->ctx == nullptr || m->allocator == nullptr || m->copied == nullptr || m->dst_ready == nullptr) {
                return false;
            }
            merge = std::move(m);
        }

        auto & m = *merge;
        if (layer.output_dim > m.output_capacity || layer.n_expert_used > m.expert_capacity || ids->ne[1] > m.token_capacity) {
            ggml_backend_synchronize(compute_backend);
            const int64_t output_capacity = std::max(m.output_capacity, layer.output_dim);
            const int64_t expert_capacity = std::max(m.expert_capacity, layer.n_expert_used);
            int64_t token_capacity = m.token_capacity;
            while (token_capacity < ids->ne[1]) {
                token_capacity *= 2;
            }
            m.build(output_capacity, expert_capacity, token_capacity);
            if (!ggml_gallocr_reserve(m.allocator, m.graph)) {
                return false;
            }
            m.output_capacity = output_capacity;
            m.expert_capacity = expert_capacity;
            m.token_capacity = token_capacity;
        }

        if (m.output->ne[0] != layer.output_dim || m.output->ne[1] != layer.n_expert_used || m.output->ne[2] != ids->ne[1]) {
            m.build(layer.output_dim, layer.n_expert_used, ids->ne[1]);
        }
        if (m.output->buffer == nullptr) {
            for (int i = 0; i < ggml_graph_n_nodes(m.graph); ++i) {
                if (!ggml_backend_supports_op(compute_backend, ggml_graph_node(m.graph, i))) {
                    return false;
                }
            }
            if (!ggml_gallocr_alloc_graph(m.allocator, m.graph) ||
                ggml_backend_view_init(m.misses) != GGML_STATUS_SUCCESS) {
                return false;
            }
        }

        if (layer.reads_done == nullptr) {
            layer.reads_done = ggml_backend_event_new(ggml_backend_get_device(compute_backend));
            if (layer.reads_done == nullptr) {
                return false;
            }
        }

        const size_t rows = (size_t) layer.n_expert_used * ids->ne[1];
        layer.merge_routes.resize(rows);
        GGML_ASSERT(layer.active_route_positions.size() <= rows);
        for (size_t i = 0; i < rows; ++i) {
            layer.merge_routes[i] = rows + i;
        }
        for (size_t i = 0; i < layer.active_route_positions.size(); ++i) {
            const int32_t route = layer.active_route_positions[i];
            if (route >= 0) {
                layer.merge_routes[route] = i;
            }
        }
        m.all_cached = (size_t) layer.active_hits == rows;
        m.miss_routes.clear();
        if (!m.all_cached) {
            for (size_t i = 0; i < rows; ++i) {
                if (layer.merge_routes[i] >= (int32_t) rows) {
                    layer.merge_routes[i] = (int32_t) (rows + m.miss_routes.size());
                    m.miss_routes.push_back((int32_t) i);
                }
            }
        }
        m.direct_output = nullptr;
        if (m.all_cached && layer.active_batches.size() == 1) {
            auto * out = layer.active_batches[0].t->output;
            if (out != nullptr && out->ne[0] == layer.output_dim &&
                out->ne[1] == layer.n_expert_used && out->ne[2] == ids->ne[1] &&
                ggml_is_contiguous(out)) {
                m.direct_output = out;
            }
        }

        return true;
    }

    bool ensure_input(size_t size) {
        if (input_size >= size) {
            return true;
        }
        if (input_buffer != nullptr) {
            ggml_backend_buffer_free(input_buffer);
            input_buffer = nullptr;
            input_ptr = nullptr;
        }
        input_fallback.clear();

        if (host_buft != nullptr) {
            input_buffer = ggml_backend_buft_alloc_buffer(host_buft, size);
            if (input_buffer != nullptr) {
                input_ptr = ggml_backend_buffer_get_base(input_buffer);
                input_size = size;
                return true;
            }
        }
        input_fallback.resize(size);
        input_ptr = input_fallback.data();
        input_size = size;
        return input_ptr != nullptr;
    }

    bool ensure_output(size_t size) {
        if (output_size >= size) {
            return true;
        }
        if (output_buffer != nullptr) {
            ggml_backend_buffer_free(output_buffer);
            output_buffer = nullptr;
            output_ptr = nullptr;
        }
        output_fallback.clear();

        if (host_buft != nullptr) {
            output_buffer = ggml_backend_buft_alloc_buffer(host_buft, size);
            if (output_buffer != nullptr) {
                output_ptr = ggml_backend_buffer_get_base(output_buffer);
                output_size = size;
                return true;
            }
        }
        output_fallback.resize(size);
        output_ptr = output_fallback.data();
        output_size = size;
        return output_ptr != nullptr;
    }

    bool ensure_routes(size_t size, size_t preserve_bytes = 0) {
        if (route_size >= size) {
            return true;
        }
        const size_t copy_bytes = route_ptr != nullptr ? std::min(preserve_bytes, route_size) : 0;
        std::vector<uint8_t> saved;
        if (copy_bytes > 0) {
            saved.resize(copy_bytes);
            memcpy(saved.data(), route_ptr, copy_bytes);
        }
        if (route_buffer != nullptr) {
            ggml_backend_buffer_free(route_buffer);
            route_buffer = nullptr;
            route_ptr = nullptr;
        }
        route_fallback.clear();

        if (host_buft != nullptr) {
            route_buffer = ggml_backend_buft_alloc_buffer(host_buft, size);
            if (route_buffer != nullptr) {
                route_ptr = ggml_backend_buffer_get_base(route_buffer);
                route_size = size;
                if (copy_bytes > 0) {
                    memcpy(route_ptr, saved.data(), copy_bytes);
                }
                return true;
            }
        }
        route_fallback.resize(size);
        route_ptr = route_fallback.data();
        route_size = size;
        if (copy_bytes > 0) {
            memcpy(route_ptr, saved.data(), copy_bytes);
        }
        return route_ptr != nullptr;
    }

    void start_projection_locked(expert_cache_layer & layer, expert_cache_part part, ggml_tensor * op) {
        layer.active_part = part;
        start_active_locked(layer, op->src[2], true, op);
    }

    void start_active_locked(expert_cache_layer & layer, const ggml_tensor * ids, bool allow_gpu, ggml_tensor * op) {
        layer.active = true;

        layer.active_deferred = !layer.projection_only && deferred_starts.count(op) != 0;
        layer.active_ids = ids;
        layer.active_ready_masks.assign((size_t) ids->ne[1], 0);
        layer.active_slots.clear();
        layer.active_route_positions.clear();
        layer.active_route_slots.assign((size_t) ids->ne[0] * ids->ne[1], -1);
        layer.active_batches.clear();
        layer.active_hits = 0;
        layer.active_gpu_launched = false;
        layer.active_prefill_async = false;
        layer.active_prefill_native_hits = false;
        layer.active_prefill_hits_f16 = false;
        layer.active_prefill_waited = false;
        layer.active_prefill_scattered = false;
        layer.active_prefill_capture_act = false;
        layer.active_prefill_n_tokens = 0;
        layer.active_prefill_n_ids = 0;
        layer.active_prefill_hit_act_byte_base = 0;
        layer.active_prefill_miss_act_byte_base = 0;
        layer.active_hit_masks.clear();

        const bool projection = layer.projection_only;
        if (allow_gpu && !projection && prefill_stream_min > 0 &&
            ids->ne[1] >= prefill_stream_min && op != nullptr && op->src[1] != nullptr &&
            supports_input(op) && op->src[1]->ne[1] == 1 &&
            op->src[1]->ne[2] == ids->ne[1] && op->src[1]->ne[3] == 1) {
            if (run_prefill_stream_locked(layer, ids, op)) {
                return;
            }
        }
        if (capture_act) {
            // Small-batch GPU template path does not capture down->src[1] activations;
            // fall back to CPU so host intermediates stay exact.
            return;
        }

        for (int64_t token = 0; token < ids->ne[1]; ++token) {
            for (int64_t i = 0; i < ids->ne[0]; ++i) {
                const size_t route = (size_t) token * ids->ne[0] + i;
                const int32_t expert = *(const int32_t *) ((const char *) ids->data + token * ids->nb[1] + i * ids->nb[0]);
                if (expert < 0 || expert >= layer.n_expert) {
                    continue;
                }
                const int32_t slot = layer.expert_to_slot[(size_t) expert];
                if (slot >= 0) {
                    layer.active_route_slots[route] = slot;
                    if (layer.slot_ready[(size_t) slot]) {
                        layer.active_ready_masks[(size_t) token] |= UINT64_C(1) << i;
                        layer.active_slots.push_back(slot);
                        layer.active_route_positions.push_back((int32_t) route);
                    }
                }
            }
        }
        layer.active_hits = (int) layer.active_slots.size();
        if (ids->ne[1] > GGML_CPU_EXPERT_CACHE_MAX_TOKENS) {
            return;
        }
        if (!allow_gpu || layer.active_hits == 0 || op == nullptr || op->src[1] == nullptr ||
            !supports_input(op) || (op->src[1]->ne[1] != 1 && (!projection || op->src[1]->ne[1] != ids->ne[0])) ||
            op->src[1]->ne[2] != ids->ne[1] || op->src[1]->ne[3] != 1) {
            return;
        }

        const int64_t input_dim = projection ? op->src[0]->ne[0] : layer.input_dim;
        const int64_t output_dim = projection ? op->ne[0] : layer.output_dim;
        const size_t output_row_bytes = (size_t) output_dim * sizeof(float);
        const size_t input_row_bytes = (size_t) input_dim * sizeof(float);
        const size_t per_tok_bytes = GGML_PAD(input_row_bytes * (projection ? ids->ne[0] : 1), 64);
        if (!ensure_input(per_tok_bytes * (size_t) ids->ne[1] + 64 * (size_t) ids->ne[0] * EXPERT_CACHE_BATCH_SIZES)) {
            return;
        }

        const auto get_template = [&](int hits, int batch) {
            return projection ? get_projection_template_locked(layer, layer.active_part, op, hits, batch) :
                get_template_locked(layer, hits, batch);
        };
        const int n_ids = (int) ids->ne[0];
        if (ids->ne[1] == 1) {
            expert_cache_template * t = get_template(layer.active_hits, 1);
            if (t == nullptr) {
                return;
            }
            const auto * input_data = (const uint8_t *) op->src[1]->data;
            auto * packed = (uint8_t *) input_ptr;
            if (!projection) {
                if (t->input_q8) {
                    pack_input_q8_1(input_data, op->src[1]->type, packed, input_dim);
                } else {
                    pack_input_f32(input_data, op->src[1]->type, packed, input_dim);
                }
            } else {
                const uint64_t mask = layer.active_ready_masks[0];
                int hit_idx = 0;
                for (int id = 0; id < n_ids; ++id) {
                    if (mask & (UINT64_C(1) << id)) {
                        const auto * row = input_data + (id % op->src[1]->ne[1]) * op->src[1]->nb[1];
                        pack_input_f32(row, op->src[1]->type, packed + hit_idx * t->input->nb[1], input_dim);
                        ++hit_idx;
                    }
                }
            }
            layer.active_batches.push_back({ t, 0, 0 });
        } else {
            const int max_batch = 1 << (EXPERT_CACHE_BATCH_SIZES - 1);
            int check_batch = 1;
            while (check_batch < max_batch && check_batch * 2 <= ids->ne[1]) {
                check_batch *= 2;
            }
            if (get_template(layer.n_expert_used, check_batch) == nullptr) {
                return;
            }
            std::array<int, 65> bucket_counts = {};
            std::array<int, 65> bucket_starts = {};
            std::array<int, 65> bucket_write = {};
            std::vector<int> token_hits((size_t) ids->ne[1], 0);
            int total_hit_tokens = 0;
            for (int64_t token = 0; token < ids->ne[1]; ++token) {
                int hits = 0;
                for (int id = 0; id < n_ids; ++id) {
                    hits += (layer.active_ready_masks[(size_t) token] >> id) & 1;
                }
                token_hits[(size_t) token] = hits;
                if (hits != 0) {
                    ++bucket_counts[(size_t) hits];
                    ++total_hit_tokens;
                }
            }

            std::vector<int64_t> tokens((size_t) total_hit_tokens);
            int running_off = 0;
            for (int h = 1; h <= n_ids; ++h) {
                bucket_starts[(size_t) h] = running_off;
                bucket_write[(size_t) h] = running_off;
                running_off += bucket_counts[(size_t) h];
            }
            for (int64_t token = 0; token < ids->ne[1]; ++token) {
                const int h = token_hits[(size_t) token];
                if (h != 0) {
                    tokens[(size_t) bucket_write[(size_t) h]++] = token;
                }
            }

            layer.active_slots.clear();
            layer.active_route_positions.clear();
            size_t input_offset = 0;

            // Pack tokens descending by hit count into power-of-2 batches padded with sentinel -1
            // so a single decode step avoids launching one full graph per distinct hit count.
            std::vector<int64_t> packed_tokens;
            packed_tokens.reserve((size_t) total_hit_tokens);
            for (int h = n_ids; h >= 1; --h) {
                const size_t start = (size_t) bucket_starts[(size_t) h];
                const size_t end   = start + (size_t) bucket_counts[(size_t) h];
                for (size_t k = start; k < end; ++k) {
                    packed_tokens.push_back(tokens[k]);
                }
            }

            const size_t n_packed = packed_tokens.size();
            for (size_t first = 0; first < n_packed;) {
                int batch_size = 1;
                while (batch_size < max_batch && first + 2 * (size_t) batch_size <= n_packed) {
                    batch_size *= 2;
                }

                // packed_tokens is sorted descending by hit count, so first has the max hit count in the batch.
                const int padded_hits = token_hits[(size_t) packed_tokens[first]];
                expert_cache_template * t = nullptr;
                while (true) {
                    t = get_template(padded_hits, batch_size);
                    if (t != nullptr || batch_size == 1) {
                        break;
                    }
                    batch_size /= 2;
                }
                if (t == nullptr) {
                    return;
                }

                const size_t route_offset = layer.active_slots.size();
                for (int i = 0; i < batch_size; ++i) {
                    const int64_t token = packed_tokens[first + i];
                    const auto * input_data = (const uint8_t *) op->src[1]->data + token * op->src[1]->nb[2];
                    auto * packed = (uint8_t *) input_ptr + input_offset + i * t->input->nb[2];
                    if (!projection) {
                        if (t->input_q8) {
                            pack_input_q8_1(input_data, op->src[1]->type, packed, input_dim);
                        } else {
                            pack_input_f32(input_data, op->src[1]->type, packed, input_dim);
                        }
                    }

                    int hits = 0;
                    for (int id = 0; id < n_ids; ++id) {
                        if (layer.active_ready_masks[(size_t) token] & (UINT64_C(1) << id)) {
                            const size_t route = (size_t) token * ids->ne[0] + id;
                            const int32_t slot = layer.active_route_slots[route];
                            layer.active_slots.push_back(slot);
                            layer.active_route_positions.push_back((int32_t) route);
                            if (projection) {
                                const auto * row = input_data + (id % op->src[1]->ne[1]) * op->src[1]->nb[1];
                                pack_input_f32(row, op->src[1]->type, packed + hits * t->input->nb[1], input_dim);
                            }
                            ++hits;
                        }
                    }

                    while (hits < padded_hits) {
                        layer.active_slots.push_back(-1);
                        layer.active_route_positions.push_back(-1);
                        ++hits;
                    }

                    GGML_ASSERT(hits == padded_hits);
                }

                layer.active_batches.push_back({ t, route_offset, input_offset });
                input_offset += GGML_PAD(ggml_nbytes(t->input), 64);
                first += batch_size;
            }
        }

        GGML_ASSERT(layer.active_slots.size() == layer.active_route_positions.size());
        if (layer.active_deferred && !prepare_merge_locked(layer, ids)) {
            layer.active_deferred = false;
        }

        if (!layer.active_deferred && !ensure_output(output_row_bytes * layer.active_route_positions.size())) {
            return;
        }

        const bool direct_deferred = layer.active_deferred && merge->direct_output != nullptr;
        const size_t slots_bytes = layer.active_slots.size() * sizeof(int32_t);
        const size_t merge_bytes = (layer.active_deferred && !direct_deferred) ? ggml_nbytes(merge->ids) : 0;
        const size_t pinned_slots_off = 0;
        const size_t pinned_merge_off = GGML_PAD(slots_bytes, 64);
        const bool pinned_routes = ensure_routes(pinned_merge_off + merge_bytes);
        if (pinned_routes) {
            if (slots_bytes > 0) {
                memcpy((uint8_t *) route_ptr + pinned_slots_off, layer.active_slots.data(), slots_bytes);
            }
            if (merge_bytes > 0) {
                memcpy((uint8_t *) route_ptr + pinned_merge_off, layer.merge_routes.data(), merge_bytes);
            }
        }

        // Templates and host buffers are complete before any asynchronous use.
        if (layer.active_deferred && !direct_deferred) {
            const void * merge_src = pinned_routes ? (const uint8_t *) route_ptr + pinned_merge_off :
                (const uint8_t *) layer.merge_routes.data();
            void * m_host = nullptr;
            void * m_dev  = nullptr;
            if (merge_bytes > 0 && merge_bytes <= MAPPED_INLINE_MAX && alloc_mapped_ring(merge_bytes, m_host, m_dev)) {
                memcpy(m_host, merge_src, merge_bytes);
                merge->saved_ids_data = merge->ids->data;
                merge->ids->data      = m_dev;
            } else {
                merge->saved_ids_data = nullptr;
                ggml_backend_tensor_set_async(compute_backend, merge->ids, merge_src, 0, merge_bytes);
            }
        }

        for (const auto & batch : layer.active_batches) {
            auto * t = batch.t;
            void * saved_in_data   = t->input->data;
            void * saved_ids_data  = t->ids->data;
            void * saved_out_data  = t->output->data;
            ggml_backend_buffer_t saved_out_buf = t->output->buffer;

            const size_t t_in_bytes = ggml_nbytes(t->input);
            void * in_host = nullptr;
            void * in_dev  = nullptr;
            if (t_in_bytes > 0 && t_in_bytes <= MAPPED_INLINE_MAX && alloc_mapped_ring(t_in_bytes, in_host, in_dev)) {
                memcpy(in_host, (const uint8_t *) input_ptr + batch.input_offset, t_in_bytes);
                t->input->data = in_dev;
            } else {
                ggml_backend_tensor_set_async(compute_backend, t->input,
                        (const uint8_t *) input_ptr + batch.input_offset, 0, t_in_bytes);
            }

            const size_t t_ids_bytes = ggml_nbytes(t->ids);
            const void * ids_src = pinned_routes ? (const uint8_t *) route_ptr + pinned_slots_off + batch.route_offset * sizeof(int32_t) :
                (const void *) (layer.active_slots.data() + batch.route_offset);
            void * ids_host = nullptr;
            void * ids_dev  = nullptr;
            if (t_ids_bytes > 0 && t_ids_bytes <= MAPPED_INLINE_MAX && alloc_mapped_ring(t_ids_bytes, ids_host, ids_dev)) {
                memcpy(ids_host, ids_src, t_ids_bytes);
                t->ids->data = ids_dev;
            } else {
                ggml_backend_tensor_set_async(compute_backend, t->ids, ids_src, 0, t_ids_bytes);
            }

            bool direct_packed_out = false;
            if (layer.active_deferred && !direct_deferred && merge->packed != nullptr && merge->packed->data != nullptr &&
                    ggml_is_contiguous(t->output) &&
                    ggml_backend_buffer_get_type(merge->packed->buffer) == device_buft) {
                const size_t t_out_bytes = ggml_nbytes(t->output);
                const size_t packed_off  = batch.route_offset * output_row_bytes;
                if (packed_off + t_out_bytes <= ggml_nbytes(merge->packed)) {
                    t->output->data   = (uint8_t *) merge->packed->data + packed_off;
                    t->output->buffer = merge->packed->buffer;
                    direct_packed_out = true;
                }
            }

            const enum ggml_status status = ggml_backend_graph_compute_async(compute_backend, t->graph);
            t->input->data   = saved_in_data;
            t->ids->data     = saved_ids_data;
            t->output->data  = saved_out_data;
            t->output->buffer = saved_out_buf;
            if (status != GGML_STATUS_SUCCESS) {
                if (merge->saved_ids_data != nullptr) {
                    merge->ids->data      = merge->saved_ids_data;
                    merge->saved_ids_data = nullptr;
                }
                ggml_backend_synchronize(compute_backend);
                return;
            }

            if (layer.active_deferred) {
                if (!direct_deferred && !direct_packed_out) {
                    auto slice = *t->output;
                    slice.buffer = merge->packed->buffer;
                    slice.data = (uint8_t *) merge->packed->data + batch.route_offset * output_row_bytes;
                    ggml_backend_tensor_copy_async(compute_backend, compute_backend, t->output, &slice);
                }
            } else {
                ggml_backend_tensor_get_async(compute_backend, t->output,
                        (uint8_t *) output_ptr + batch.route_offset * output_row_bytes, 0, ggml_nbytes(t->output));
            }
        }
        layer.active_gpu_launched = true;
        gpu_hits.fetch_add(layer.active_hits, std::memory_order_relaxed);
    }

    static void clear_active_locked(expert_cache_layer & layer) {
        layer.active = false;
        layer.active_ids = nullptr;
        if (!layer.active_deferred) {
            layer.active_ready_masks.clear();
            layer.active_slots.clear();
            layer.active_route_positions.clear();
            layer.active_route_slots.clear();
            layer.active_batches.clear();
        }
        layer.active_hits = 0;
        layer.active_gpu_launched = false;
        layer.active_prefill_async = false;
        layer.active_prefill_native_hits = false;
        layer.active_prefill_hits_f16 = false;
        layer.active_prefill_waited = false;
        layer.active_prefill_scattered = false;
        layer.active_prefill_n_tokens = 0;
        layer.active_prefill_n_ids = 0;
        layer.active_hit_masks.clear();
    }

    static void decay_heat_locked(expert_cache_layer & layer, int64_t n_tokens) {
        static constexpr int64_t HEAT_DECAY_PERIOD = 16;
        static constexpr float   HEAT_DECAY_FACTOR = 0.75f;
        layer.decay_tokens += n_tokens;
        if (layer.decay_tokens < HEAT_DECAY_PERIOD) {
            return;
        }
        int steps = (int) (layer.decay_tokens / HEAT_DECAY_PERIOD);
        layer.decay_tokens %= HEAT_DECAY_PERIOD;
        if (steps > 4) {
            steps = 4;
        }
        float scale = 1.0f;
        for (int s = 0; s < steps; ++s) {
            scale *= HEAT_DECAY_FACTOR;
        }
        for (float & h : layer.expert_heat) {
            h *= scale;
        }
    }

    void observe_locked(expert_cache_layer & layer, int layer_id, const ggml_tensor * ids) {
        const int64_t first_token = layer.observed_tokens;
        const bool is_decode = ids->ne[1] == 1;
        layer.observed_tokens += ids->ne[1];
        decay_heat_locked(layer, ids->ne[1]);
        layer.admissions.clear();
        layer.cold_admissions.clear();

        if (ids->ne[1] > 8) {
            std::vector<uint32_t> miss_freq((size_t) layer.n_expert, 0);
            std::vector<uint32_t> chunk_freq((size_t) layer.n_expert, 0);
            for (int64_t t = 0; t < ids->ne[1]; ++t) {
                const int64_t token = first_token + t;
                for (int64_t i = 0; i < ids->ne[0]; ++i) {
                    const int32_t expert = *(const int32_t *) ((const char *) ids->data + t * ids->nb[1] + i * ids->nb[0]);
                    if (expert < 0 || expert >= layer.n_expert) {
                        continue;
                    }
                    ++chunk_freq[(size_t) expert];
                    const int32_t slot_at_begin = layer.active_route_slots[(size_t) t * ids->ne[0] + i];
                    if (slot_at_begin >= 0) {
                        if ((size_t) slot_at_begin < layer.slot_stamp.size() &&
                            layer.slot_to_expert[(size_t) slot_at_begin] == expert) {
                            layer.slot_stamp[(size_t) slot_at_begin] = ++layer.stamp;
                        }
                    } else {
                        ++miss_freq[(size_t) expert];
                    }
                    layer.last_seen[(size_t) expert] = token;
                }
            }
            // Keep prefill heat below a single decode hit (<= 0.80f vs 1.0f) so decode misses
            // can immediately replace prefill-only experts without waiting for decay.
            for (int32_t e = 0; e < layer.n_expert; ++e) {
                if (chunk_freq[(size_t) e] > 0) {
                    layer.expert_heat[(size_t) e] = std::min<float>(
                        6.0f, layer.expert_heat[(size_t) e] + std::min<float>((float) chunk_freq[(size_t) e], 4.0f) * 0.20f);
                }
            }

            size_t pp_depth = 0;
            {
                std::lock_guard<std::mutex> qlock(queue_mutex);
                pp_depth = pp_queue.size();
            }
            const uint32_t free_slots = layer.next_free_slot < slots ? slots - layer.next_free_slot : 0;
            uint32_t cold_warmed = 0;
            if (free_slots == 0) {
                for (uint32_t s = 0; s < slots; ++s) {
                    const int32_t e = layer.slot_to_expert[s];
                    if (e >= 0 && (size_t) e < layer.expert_heat.size() && layer.expert_heat[(size_t) e] == 0.0f) {
                        ++cold_warmed;
                    }
                }
            }
            const uint32_t avail_slots = free_slots + cold_warmed;
            if (prefill_stream_min > 0 && ids->ne[1] >= prefill_stream_min && avail_slots == 0) {
                return;
            }
            const uint32_t min_freq = avail_slots > 0 ? 1 : 2;
            const uint32_t budget = avail_slots > 0 ?
                avail_slots :
                (pp_depth < 64 ? std::min<uint32_t>(std::max<uint32_t>(1, slots / 8), 8) : 0);
            if (budget == 0 || pp_depth >= 256) {
                return;
            }

            std::vector<std::pair<uint32_t, int32_t>> candidates;
            candidates.reserve((size_t) layer.n_expert);
            for (int32_t e = 0; e < layer.n_expert; ++e) {
                if (miss_freq[(size_t) e] >= min_freq && layer.expert_to_slot[(size_t) e] < 0) {
                    candidates.emplace_back(miss_freq[(size_t) e], e);
                }
            }
            const size_t n_admit = std::min<size_t>(budget, candidates.size());
            if (n_admit > 0) {
                std::partial_sort(candidates.begin(), candidates.begin() + n_admit, candidates.end(),
                        [&](const auto & a, const auto & b) {
                            if (a.first != b.first) {
                                return a.first > b.first;
                            }
                            const float ha = layer.expert_heat[(size_t) a.second];
                            const float hb = layer.expert_heat[(size_t) b.second];
                            if (std::fabs(ha - hb) > 1e-4f) {
                                return ha > hb;
                            }
                            return layer.last_seen[(size_t) a.second] > layer.last_seen[(size_t) b.second];
                        });
                for (size_t k = 0; k < n_admit; ++k) {
                    const int32_t expert = candidates[k].second;
                    if (layer.expert_to_slot[(size_t) expert] < 0) {
                        admit_expert_locked(layer, layer_id, expert, false, false);
                    }
                }
            }
            return;
        }

        // Classify all routes before admissions can replace any frozen slot.
        for (int64_t t = 0; t < ids->ne[1]; ++t) {
            const int64_t token = first_token + t;
            const bool allow_cold = (is_decode || t + 1 == ids->ne[1]) && layer.next_free_slot < slots;
            for (int64_t i = 0; i < ids->ne[0]; ++i) {
                const int32_t expert = *(const int32_t *) ((const char *) ids->data + t * ids->nb[1] + i * ids->nb[0]);
                if (expert < 0 || expert >= layer.n_expert) {
                    continue;
                }

                layer.expert_heat[(size_t) expert] = std::min<float>(6.0f, layer.expert_heat[(size_t) expert] + 1.0f);
                const int32_t slot_at_begin = layer.active_route_slots[(size_t) t * ids->ne[0] + i];

                if (slot_at_begin >= 0) {
                    if ((size_t) slot_at_begin < layer.slot_stamp.size() &&
                        layer.slot_to_expert[(size_t) slot_at_begin] == expert) {
                        layer.slot_stamp[(size_t) slot_at_begin] = ++layer.stamp;
                        // Promote an unstarted cold-queue entry if it hits again within admit_window.
                        if (!layer.slot_ready[(size_t) slot_at_begin] && layer.slot_cold[(size_t) slot_at_begin]) {
                            const int64_t prev = layer.last_seen[(size_t) expert];
                            const bool admit = admit_window == 0 ||
                                (prev >= 0 && token >= prev && (uint64_t) (token - prev) <= admit_window);
                            if (admit) {
                                layer.slot_cold[(size_t) slot_at_begin] = 0;
                                enqueue_urgent_request(
                                    { layer_id, expert, slot_at_begin, layer.slot_generation[(size_t) slot_at_begin], false },
                                    is_decode);
                            }
                        }
                    }
                } else if (!layer.admission_pending[(size_t) expert]) {
                    const int64_t prev = layer.last_seen[(size_t) expert];
                    const bool admit = admit_window == 0 ||
                        (prev >= 0 && token >= prev && (uint64_t) (token - prev) <= admit_window);
                    if (admit) {
                        layer.admission_pending[(size_t) expert] = 1;
                        layer.admissions.push_back(expert);
                    } else if (allow_cold) {
                        layer.admission_pending[(size_t) expert] = 1;
                        layer.cold_admissions.push_back(expert);
                    }
                }

                layer.last_seen[(size_t) expert] = token;
            }
        }

        for (const int32_t expert : layer.admissions) {
            layer.admission_pending[(size_t) expert] = 0;
            if (layer.expert_to_slot[(size_t) expert] < 0) {
                if (decode_profile && is_decode) {
                    ++dprof_admits;
                }
                admit_expert_locked(layer, layer_id, expert, false, is_decode);
            }
        }
        for (const int32_t expert : layer.cold_admissions) {
            layer.admission_pending[(size_t) expert] = 0;
            if (layer.next_free_slot >= slots) {
                continue;
            }
            if (layer.expert_to_slot[(size_t) expert] < 0) {
                if (decode_profile && is_decode) {
                    ++dprof_cold_admits;
                }
                admit_expert_locked(layer, layer_id, expert, true, is_decode);
            }
        }
    }


    void enqueue_urgent_request(const expert_cache_request & req, bool is_decode) {
        {
            std::lock_guard<std::mutex> qlock(queue_mutex);
            if (is_decode) {
                queue.push_back(req);
            } else {
                pp_queue.push_back(req);
            }
        }
        queue_cv.notify_one();
    }

    void admit_expert_locked(
            expert_cache_layer & layer, int layer_id, int32_t expert, bool is_cold, bool is_decode) {
        static constexpr size_t COLD_QUEUE_CAP = 512;

        if (is_cold) {
            if (layer.next_free_slot >= slots) {
                return;
            }
            std::lock_guard<std::mutex> qlock(queue_mutex);
            if (cold_queue.size() >= COLD_QUEUE_CAP) {
                return;
            }
            const int32_t slot = (int32_t) layer.next_free_slot++;
            layer.slot_to_expert[(size_t) slot] = expert;
            layer.expert_to_slot[(size_t) expert] = slot;
            layer.slot_stamp[(size_t) slot] = ++layer.stamp;
            layer.slot_ready[(size_t) slot] = 0;
            layer.slot_cold[(size_t) slot] = 1;
            const uint64_t generation = ++layer.slot_generation[(size_t) slot];
            cold_queue.push_back({ layer_id, expert, slot, generation, true });
            queue_cv.notify_one();
            return;
        }

        int32_t slot = -1;
        if (layer.next_free_slot < slots) {
            slot = (int32_t) layer.next_free_slot++;
        } else {
            // Decayed-heat (LFU-decay) victim selection with LRU tiebreaker; avoid evicting in-flight uploads.
            int32_t best_ready = -1;
            float best_ready_heat = std::numeric_limits<float>::max();
            uint64_t best_ready_stamp = std::numeric_limits<uint64_t>::max();
            int32_t best_any = 0;
            float best_any_heat = std::numeric_limits<float>::max();
            uint64_t best_any_stamp = std::numeric_limits<uint64_t>::max();

            for (uint32_t s = 0; s < slots; ++s) {
                const int32_t e = layer.slot_to_expert[s];
                const float h = (e >= 0 && (size_t) e < layer.expert_heat.size()) ? layer.expert_heat[(size_t) e] : 0.0f;
                const uint64_t st = layer.slot_stamp[s];
                if (h + 1e-4f < best_any_heat || (std::fabs(h - best_any_heat) <= 1e-4f && st < best_any_stamp)) {
                    best_any = (int32_t) s;
                    best_any_heat = h;
                    best_any_stamp = st;
                }
                if (layer.slot_ready[s] != 0) {
                    if (h + 1e-4f < best_ready_heat || (std::fabs(h - best_ready_heat) <= 1e-4f && st < best_ready_stamp)) {
                        best_ready = (int32_t) s;
                        best_ready_heat = h;
                        best_ready_stamp = st;
                    }
                }
            }

            slot = best_ready >= 0 ? best_ready : best_any;
        }

        const int32_t old_expert = layer.slot_to_expert[(size_t) slot];
        if (old_expert >= 0) {
            layer.expert_to_slot[(size_t) old_expert] = -1;
        }

        layer.slot_to_expert[(size_t) slot] = expert;
        layer.expert_to_slot[(size_t) expert] = slot;
        layer.slot_stamp[(size_t) slot] = ++layer.stamp;
        layer.slot_ready[(size_t) slot] = 0;
        layer.slot_cold[(size_t) slot] = 0;
        const uint64_t generation = ++layer.slot_generation[(size_t) slot];

        enqueue_urgent_request({ layer_id, expert, slot, generation, false }, is_decode);
    }



    bool ensure_staging(uint32_t index, size_t size) {
        GGML_ASSERT(index < staging.size() && staging[index]);
        auto & s = *staging[index];
        if (s.size >= size) {
            return s.ptr != nullptr;
        }
        if (s.buffer != nullptr) {
            ggml_backend_buffer_free(s.buffer);
            s.buffer = nullptr;
            s.ptr = nullptr;
        }
        s.fallback.clear();

        if (host_buft != nullptr) {
            s.buffer = ggml_backend_buft_alloc_buffer(host_buft, size);
            if (s.buffer != nullptr) {
                s.ptr = ggml_backend_buffer_get_base(s.buffer);
                s.size = size;
                return s.ptr != nullptr;
            }
        }

        s.fallback.resize(size);
        s.ptr = s.fallback.data();
        s.size = size;
        return s.ptr != nullptr;
    }

    bool acquire_staging(uint32_t & out_index) {
        std::unique_lock<std::mutex> lock(staging_free_mutex);
        staging_free_cv.wait(lock, [this]() { return !free_staging.empty() || staging_stop; });
        if (staging_stop || free_staging.empty()) {
            return false;
        }
        out_index = free_staging.front();
        free_staging.pop_front();
        return true;
    }

    void release_staging(uint32_t index) {
        GGML_ASSERT(index < staging.size() && staging[index]);
        {
            std::lock_guard<std::mutex> lock(staging_free_mutex);
            free_staging.push_back(index);
        }
        staging_free_cv.notify_one();
    }

    void finish_warmup_request(const expert_cache_request & req) {
        if (!req.is_warmup) {
            return;
        }
        std::lock_guard<std::mutex> lock(warmup_mutex);
        if (warmup_inflight > 0) {
            --warmup_inflight;
            if (warmup_inflight == 0) {
                warmup_cv.notify_all();
            }
        }
    }

    void worker_main_convert() {
        struct warmup_guard {
            expert_cache * self;
            const expert_cache_request * req;
            bool active;
            ~warmup_guard() {
                if (active) {
                    self->finish_warmup_request(*req);
                }
            }
        };
        for (;;) {
            expert_cache_request req;
            {
                std::unique_lock<std::mutex> lock(queue_mutex);
                queue_cv.wait(lock, [this]() {
                    return stop || !queue.empty() || !pp_queue.empty() || !cold_queue.empty();
                });
                if (queue.empty() && pp_queue.empty() && (stop || cold_queue.empty())) {
                    if (stop) {
                        break;
                    }
                    continue;
                }
                if (!queue.empty()) {
                    req = queue.front();
                    queue.pop_front();
                } else if (!pp_queue.empty()) {
                    req = pp_queue.front();
                    pp_queue.pop_front();
                } else {
                    req = cold_queue.front();
                    cold_queue.pop_front();
                }
            }

            warmup_guard wguard{ this, &req, req.is_warmup };

            size_t bundle_bytes = 0;
            std::vector<const ggml_tensor *> parts;
            std::vector<size_t> part_bytes;
            {
                std::lock_guard<std::mutex> lock(state_mutex);
                auto lit = layers.find(req.layer);
                if (lit == layers.end()) {
                    continue;
                }
                auto & layer = *lit->second;
                if (req.slot < 0 || (size_t) req.slot >= layer.slot_generation.size() ||
                    layer.slot_generation[(size_t) req.slot] != req.generation ||
                    layer.slot_to_expert[(size_t) req.slot] != req.expert ||
                    layer.slot_ready[(size_t) req.slot] != 0 ||
                    (req.is_cold && !layer.slot_cold[(size_t) req.slot])) {
                    continue;
                }
                layer.slot_cold[(size_t) req.slot] = 0;
                bundle_bytes = layer.bundle_bytes;
                parts = layer.parts;
                part_bytes = layer.part_bytes;
            }

            uint32_t staging_index = 0;
            if (!acquire_staging(staging_index)) {
                break;
            }
            if (!ensure_staging(staging_index, bundle_bytes)) {
                release_staging(staging_index);
                continue;
            }
            auto & s = *staging[staging_index];

            uint8_t * dst = (uint8_t *) s.ptr;
            bool converted = true;
            for (size_t i = 0; i < parts.size(); ++i) {
                const bool ok = (nvme_store != nullptr && nvme_store->has_tensor(parts[i]))
                    ? nvme_store->copy_expert_to_staging(parts[i], req.expert, dst, part_bytes[i])
                    : copy_native_expert(parts[i], req.expert, dst, part_bytes[i]);
                if (!ok) {
                    converted = false;
                    break;
                }
                dst += part_bytes[i];
            }
            if (!converted) {
                release_staging(staging_index);
                continue;
            }

            {
                std::lock_guard<std::mutex> lock(converted_mutex);
                wguard.active = false;
                converted_queue.push_back({ req, staging_index });
            }
            converted_cv.notify_one();
        }
    }

    void worker_main_upload() {
        std::deque<expert_cache_converted_request> in_flight;

        auto retire_oldest = [&]() {
            if (in_flight.empty()) {
                return;
            }
            const auto done = in_flight.front();
            in_flight.pop_front();
            auto & s = *staging[done.staging_index];
            if (s.upload_done != nullptr) {
                ggml_backend_event_synchronize(s.upload_done);
            } else {
                ggml_backend_synchronize(upload_backend);
            }
            {
                std::lock_guard<std::mutex> lock(state_mutex);
                auto lit = layers.find(done.req.layer);
                if (lit != layers.end()) {
                    auto & layer = *lit->second;
                    if (done.req.slot >= 0 && (size_t) done.req.slot < layer.slot_generation.size() &&
                        layer.slot_generation[(size_t) done.req.slot] == done.req.generation &&
                        layer.slot_to_expert[(size_t) done.req.slot] == done.req.expert) {
                        layer.slot_ready[(size_t) done.req.slot] = 1;
                    }
                }
            }
            release_staging(done.staging_index);
            finish_warmup_request(done.req);
        };

        for (;;) {
            expert_cache_converted_request job;
            bool have_job = false;
            {
                std::unique_lock<std::mutex> lock(converted_mutex);
                if (in_flight.empty()) {
                    converted_cv.wait(lock, [this]() { return converters_done || !converted_queue.empty(); });
                }
                if (!converted_queue.empty() && in_flight.size() < std::min<size_t>(staging.size(), 2)) {
                    job = converted_queue.front();
                    converted_queue.pop_front();
                    have_job = true;
                } else if (converted_queue.empty() && converters_done && in_flight.empty()) {
                    break;
                }
            }

            if (!have_job) {
                retire_oldest();
                continue;
            }

            const auto & req = job.req;
            GGML_ASSERT(job.staging_index < staging.size() && staging[job.staging_index]);
            auto & s = *staging[job.staging_index];

            std::vector<ggml_tensor *> cache_parts;
            std::vector<size_t> part_bytes;
            bool current = false;
            {
                std::lock_guard<std::mutex> lock(state_mutex);
                auto lit = layers.find(req.layer);
                if (lit != layers.end()) {
                    auto & layer = *lit->second;
                    if (req.slot >= 0 && (size_t) req.slot < layer.slot_generation.size() &&
                        layer.slot_generation[(size_t) req.slot] == req.generation &&
                        layer.slot_to_expert[(size_t) req.slot] == req.expert) {
                        cache_parts = layer.cache_parts;
                        part_bytes = layer.part_bytes;
                        current = true;
                        if (layer.reads_recorded && layer.reads_waited_epoch != layer.reads_epoch) {
                            ggml_backend_event_wait(upload_backend, layer.reads_done);
                            layer.reads_waited_epoch = layer.reads_epoch;
                        }
                    }
                }
            }

            if (!current || cache_parts.size() != part_bytes.size()) {
                release_staging(job.staging_index);
                finish_warmup_request(req);
                continue;
            }

            size_t staging_offset = 0;
            for (size_t i = 0; i < part_bytes.size(); ++i) {
                const size_t bytes = part_bytes[i];
                const size_t slot_offset = (size_t) req.slot * cache_parts[i]->nb[2];
                ggml_backend_tensor_set_async(upload_backend, cache_parts[i],
                        (const uint8_t *) s.ptr + staging_offset, slot_offset, bytes);
                staging_offset += bytes;
            }
            if (s.upload_done != nullptr) {
                ggml_backend_event_record(s.upload_done, upload_backend);
            }
            in_flight.push_back(job);
            if (s.upload_done == nullptr) {
                retire_oldest();
            }
        }

        while (!in_flight.empty()) {
            retire_oldest();
        }
    }


    struct prefill_dispatch_job {
        expert_cache_layer * layer = nullptr;
        bool has_hits = false;
        bool hits_f16 = false;
        bool capture_act = false;
        int64_t n_tokens = 0;
        int64_t n_ids = 0;
        int64_t hits_chunk_tokens = 256;
        size_t input_row_bytes = 0;
        size_t output_row_bytes = 0;
        size_t act_row_bytes = 0;
        size_t hit_act_byte_base = 0;
        size_t miss_act_byte_base = 0;
        const int32_t * pinned_hit_slot_ids = nullptr;

        std::vector<int32_t> miss_experts;
        std::vector<int32_t> counts;
        std::vector<size_t>  miss_row_start;
        std::vector<size_t>  part_offsets;
        size_t layer_slot_bytes = 0;
        size_t x_total_bytes = 0;
        size_t miss_out_byte_base = 0;
        size_t idx_gate_up = SIZE_MAX;
        size_t idx_gate = SIZE_MAX;
        size_t idx_up = SIZE_MAX;
        size_t idx_down = SIZE_MAX;
        const int32_t * pinned_miss_tok_ids = nullptr;
    };

    struct prefill_ring_state {
        static constexpr int VRAM_SLOTS  = 4;
        static constexpr int HOST_SLOTS  = 8;
        static constexpr int MAX_CHUNK_K = 128;

        bool failed = false;
        ggml_backend_t dma_backend = nullptr;

        ggml_backend_buffer_t vram_buffer = nullptr;
        void * vram_base = nullptr;
        ggml_context * vram_ctx = nullptr;
        ggml_tensor * vram_bytes_tensor = nullptr;
        size_t slot_bytes = 0;
        size_t alignment = 256;

        ggml_backend_event_t vram_copied[VRAM_SLOTS] = {};
        ggml_backend_event_t vram_used[VRAM_SLOTS]   = {};
        bool vram_used_recorded[VRAM_SLOTS]          = {};

        ggml_backend_buffer_t host_buffer = nullptr;
        void * host_base = nullptr;
        std::vector<uint8_t> host_fallback;
        ggml_backend_event_t host_dma_done[HOST_SLOTS] = {};
        bool host_dma_recorded[HOST_SLOTS]             = {};

        ggml_backend_buffer_t x_vram_buffer = nullptr;
        size_t x_vram_bytes = 0;
        ggml_context * x_ctx = nullptr;
        ggml_tensor * x_all = nullptr;

        ggml_gallocr_t graph_alloc = nullptr;
        ggml_context * graph_ctx = nullptr;
        int64_t reserved_input_dim = 0;
        int64_t reserved_ffn_dim = 0;
        int64_t reserved_output_dim = 0;
        ggml_type reserved_gate_type = GGML_TYPE_COUNT;
        ggml_type reserved_down_type = GGML_TYPE_COUNT;
        bool reserved_has_gate_up = false;
        bool reserved_is_relu_sqr = false;
        bool reserved_capture_act = false;

        ggml_gallocr_t hits_graph_alloc = nullptr;
        ggml_context * hits_graph_ctx = nullptr;
        int64_t hits_reserved_input_dim = 0;
        int64_t hits_reserved_ffn_dim = 0;
        int64_t hits_reserved_output_dim = 0;
        int64_t hits_reserved_n_ids = 0;
        int64_t hits_reserved_chunk_tokens = 0;
        ggml_type hits_reserved_gate_type = GGML_TYPE_COUNT;
        ggml_type hits_reserved_down_type = GGML_TYPE_COUNT;
        bool hits_reserved_has_gate_up = false;
        bool hits_reserved_is_relu_sqr = false;
        bool hits_reserved_f16 = false;
        bool hits_reserved_capture_act = false;

        std::thread dispatch_thread;
        std::mutex dispatch_mutex;
        std::condition_variable dispatch_cv;
        std::condition_variable dispatch_done_cv;
        bool dispatch_stop = false;
        bool dispatch_busy = false;
        prefill_dispatch_job dispatch_job;
        std::chrono::steady_clock::time_point last_dispatch_start{};
        std::chrono::steady_clock::time_point last_gpu_done{};
        int64_t last_n_tokens = 0;
        bool last_has_hits = false;
        bool last_alloc_spike = false;

        std::vector<std::thread> unpack_threads;
        std::mutex unpack_mutex;
        std::condition_variable unpack_cv;
        std::condition_variable unpack_done_cv;
        bool unpack_stop = false;
        uint64_t unpack_epoch = 0;
        size_t unpack_total = 0;
        size_t unpack_next = 0;
        size_t unpack_limit = 0;
        int unpack_active_workers = 0;
        bool unpack_failed = false;
        int64_t host_slot_ready[HOST_SLOTS] = {};

        const std::vector<const ggml_tensor *> * job_parts = nullptr;
        const std::vector<size_t> * job_part_bytes = nullptr;
        const std::vector<size_t> * job_part_offsets = nullptr;
        const std::vector<int32_t> * job_miss_experts = nullptr;
    };

    static int64_t prefill_hits_chunk_tokens(int64_t n_ids, bool hits_f16) {
        const int64_t k = std::max<int64_t>(1, n_ids);
        const int64_t cap = hits_f16 ? 1024 : 512;
        int64_t c = (hits_f16 ? 10240 : 5120) / k;
        c = (c / 16) * 16;
        return std::max<int64_t>(16, std::min<int64_t>(cap, c));
    }

    void wait_prefill_dispatch() {
        auto & r = prefill_ring;
        if (!r.dispatch_thread.joinable()) {
            return;
        }
        std::unique_lock<std::mutex> lock(r.dispatch_mutex);
        r.dispatch_done_cv.wait(lock, [&]() { return !r.dispatch_busy; });
    }

    void shutdown_prefill_ring() {
        auto & r = prefill_ring;
        if (r.dispatch_thread.joinable()) {
            {
                std::lock_guard<std::mutex> lock(r.dispatch_mutex);
                r.dispatch_stop = true;
            }
            r.dispatch_cv.notify_all();
            r.dispatch_thread.join();
        }
        if (!r.unpack_threads.empty()) {
            {
                std::lock_guard<std::mutex> lock(r.unpack_mutex);
                r.unpack_stop = true;
            }
            r.unpack_cv.notify_all();
            for (auto & t : r.unpack_threads) {
                if (t.joinable()) {
                    t.join();
                }
            }
            r.unpack_threads.clear();
        }
        if (r.dma_backend != nullptr) {
            ggml_backend_synchronize(r.dma_backend);
        }
        if (compute_backend != nullptr) {
            ggml_backend_synchronize(compute_backend);
        }
        for (int i = 0; i < prefill_ring_state::VRAM_SLOTS; ++i) {
            if (r.vram_copied[i] != nullptr) {
                ggml_backend_event_free(r.vram_copied[i]);
                r.vram_copied[i] = nullptr;
            }
            if (r.vram_used[i] != nullptr) {
                ggml_backend_event_free(r.vram_used[i]);
                r.vram_used[i] = nullptr;
            }
            r.vram_used_recorded[i] = false;
        }
        for (int i = 0; i < prefill_ring_state::HOST_SLOTS; ++i) {
            if (r.host_dma_done[i] != nullptr) {
                ggml_backend_event_free(r.host_dma_done[i]);
                r.host_dma_done[i] = nullptr;
            }
            r.host_dma_recorded[i] = false;
        }
        if (r.hits_graph_alloc != nullptr) {
            ggml_gallocr_free(r.hits_graph_alloc);
            r.hits_graph_alloc = nullptr;
        }
        if (r.hits_graph_ctx != nullptr) {
            ggml_free(r.hits_graph_ctx);
            r.hits_graph_ctx = nullptr;
        }
        if (r.graph_alloc != nullptr) {
            ggml_gallocr_free(r.graph_alloc);
            r.graph_alloc = nullptr;
        }
        if (r.graph_ctx != nullptr) {
            ggml_free(r.graph_ctx);
            r.graph_ctx = nullptr;
        }
        if (r.x_ctx != nullptr) {
            ggml_free(r.x_ctx);
            r.x_ctx = nullptr;
            r.x_all = nullptr;
        }
        if (r.x_vram_buffer != nullptr) {
            ggml_backend_buffer_free(r.x_vram_buffer);
            r.x_vram_buffer = nullptr;
            r.x_vram_bytes = 0;
        }
        if (r.vram_ctx != nullptr) {
            ggml_free(r.vram_ctx);
            r.vram_ctx = nullptr;
            r.vram_bytes_tensor = nullptr;
        }
        if (r.vram_buffer != nullptr) {
            ggml_backend_buffer_free(r.vram_buffer);
            r.vram_buffer = nullptr;
            r.vram_base = nullptr;
        }
        if (r.host_buffer != nullptr) {
            ggml_backend_buffer_free(r.host_buffer);
            r.host_buffer = nullptr;
            r.host_base = nullptr;
        }
        r.host_fallback.clear();
        r.slot_bytes = 0;
        if (r.dma_backend != nullptr) {
            ggml_backend_free(r.dma_backend);
            r.dma_backend = nullptr;
        }
    }

    size_t compute_layer_slot_layout(const expert_cache_layer & layer, size_t alignment, std::vector<size_t> & offsets) const {
        offsets.resize(layer.part_bytes.size());
        size_t total = 0;
        for (size_t i = 0; i < layer.part_bytes.size(); ++i) {
            total = GGML_PAD(total, alignment);
            offsets[i] = total;
            total += GGML_PAD(layer.part_bytes[i], alignment);
        }
        return total;
    }

    void prefill_unpack_worker_main() {
        auto & r = prefill_ring;
        uint64_t seen_epoch = 0;
        for (;;) {
            size_t idx = 0;
            {
                std::unique_lock<std::mutex> lock(r.unpack_mutex);
                r.unpack_cv.wait(lock, [&]() {
                    return r.unpack_stop ||
                           (r.unpack_epoch > seen_epoch && r.unpack_next < r.unpack_total &&
                            r.unpack_next < r.unpack_limit && !r.unpack_failed);
                });
                if (r.unpack_stop) {
                    return;
                }
                if (r.unpack_next >= r.unpack_total || r.unpack_failed) {
                    seen_epoch = r.unpack_epoch;
                    continue;
                }
                idx = r.unpack_next++;
                ++r.unpack_active_workers;
            }

            const int hs = (int) (idx % prefill_ring_state::HOST_SLOTS);
            const int32_t expert = (*r.job_miss_experts)[idx];
            uint8_t * dst_slot = (uint8_t *) r.host_base + (size_t) hs * r.slot_bytes;
            bool ok = true;
            for (size_t p = 0; p < r.job_parts->size(); ++p) {
                const ggml_tensor * part_tensor = (*r.job_parts)[p];
                const size_t bytes = (*r.job_part_bytes)[p];
                uint8_t * dst = dst_slot + (*r.job_part_offsets)[p];
                const bool part_ok = (nvme_store != nullptr && nvme_store->has_tensor(part_tensor))
                    ? nvme_store->copy_expert_to_staging(part_tensor, expert, dst, bytes)
                    : copy_native_expert(part_tensor, expert, dst, bytes);
                if (!part_ok) {
                    ok = false;
                    break;
                }
            }

            {
                std::lock_guard<std::mutex> lock(r.unpack_mutex);
                if (!ok) {
                    r.unpack_failed = true;
                } else {
                    r.host_slot_ready[hs] = (int64_t) idx;
                }
                --r.unpack_active_workers;
                if (r.unpack_next >= r.unpack_total || r.unpack_failed) {
                    seen_epoch = r.unpack_epoch;
                }
            }
            r.unpack_done_cv.notify_all();
        }
    }

    ggml_cgraph * build_prefill_hits_graph(
            const expert_cache_layer & layer,
            ggml_context * ctx,
            int64_t n_ids,
            int64_t n_chunk_tokens,
            bool cast_f16,
            bool want_act,
            ggml_tensor * & out_input,
            ggml_tensor * & out_ids,
            ggml_tensor * & out_act,
            ggml_tensor * & out_result) {
        ggml_reset(ctx);
        out_ids   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_ids, n_chunk_tokens);
        out_input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, layer.input_dim, 1, n_chunk_tokens);

        ggml_tensor * act = nullptr;
        if (layer.cache_gate_up != nullptr) {
            ggml_tensor * gate_up = ggml_mul_mat_id(ctx, layer.cache_gate_up, out_input, out_ids);
            memcpy(gate_up->op_params, layer.gate_up_params.data(), GGML_MAX_OP_PARAMS);
            const int64_t n_ff = gate_up->ne[0] / 2;
            ggml_tensor * gate = ggml_view_3d(ctx, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2],
                    gate_up->nb[1], gate_up->nb[2], 0);
            ggml_tensor * up   = ggml_view_3d(ctx, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2],
                    gate_up->nb[1], gate_up->nb[2], n_ff * gate_up->nb[0]);
            act = ggml_glu_split(ctx, gate, up, layer.glu_op);
        } else if (layer.is_relu_sqr) {
            ggml_tensor * up = ggml_mul_mat_id(ctx, layer.cache_up, out_input, out_ids);
            memcpy(up->op_params, layer.up_params.data(), GGML_MAX_OP_PARAMS);
            act = apply_relu_sqr(ctx, up, layer.relu_clamp);
        } else {
            ggml_tensor * gate = ggml_mul_mat_id(ctx, layer.cache_gate, out_input, out_ids);
            ggml_tensor * up   = ggml_mul_mat_id(ctx, layer.cache_up,   out_input, out_ids);
            memcpy(gate->op_params, layer.gate_params.data(), GGML_MAX_OP_PARAMS);
            memcpy(up->op_params,   layer.up_params.data(),   GGML_MAX_OP_PARAMS);
            act = ggml_glu_split(ctx, gate, up, layer.glu_op);
        }
        if (!layer.is_relu_sqr) {
            memcpy(act->op_params, layer.glu_params.data(), GGML_MAX_OP_PARAMS);
        }
        out_act = act;
        if (want_act) {
            ggml_set_output(act);
        }

        ggml_tensor * down_out = ggml_mul_mat_id(ctx, layer.cache_down, act, out_ids);
        memcpy(down_out->op_params, layer.down_params.data(), GGML_MAX_OP_PARAMS);
        out_result = cast_f16 ? ggml_cast(ctx, down_out, GGML_TYPE_F16) : down_out;

        ggml_cgraph * graph = ggml_new_graph_custom(ctx, 24, false);
        ggml_build_forward_expand(graph, out_result);
        return graph;
    }

    ggml_cgraph * build_prefill_expert_graph(
            const expert_cache_layer & layer,
            ggml_context * ctx,
            ggml_tensor * x_all,
            int64_t k_tokens,
            bool want_act,
            void * w_gate_up_data, ggml_backend_buffer_t w_gate_up_buf,
            void * w_gate_data,    ggml_backend_buffer_t w_gate_buf,
            void * w_up_data,      ggml_backend_buffer_t w_up_buf,
            void * w_down_data,    ggml_backend_buffer_t w_down_buf,
            ggml_tensor * & out_tok_ids,
            ggml_tensor * & out_act,
            ggml_tensor * & out_result) {
        ggml_reset(ctx);
        out_tok_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, k_tokens);
        ggml_tensor * x = ggml_get_rows(ctx, x_all, out_tok_ids);

        ggml_tensor * act = nullptr;
        if (layer.gate_up != nullptr) {
            ggml_tensor * w_gu = ggml_new_tensor_2d(ctx, layer.gate_up->type, layer.gate_up->ne[0], layer.gate_up->ne[1]);
            w_gu->data   = w_gate_up_data;
            w_gu->buffer = w_gate_up_buf;
            ggml_tensor * gate_up = ggml_mul_mat(ctx, w_gu, x);
            memcpy(gate_up->op_params, layer.gate_up_params.data(), GGML_MAX_OP_PARAMS);
            const int64_t n_ff = gate_up->ne[0] / 2;
            ggml_tensor * gate = ggml_view_2d(ctx, gate_up, n_ff, k_tokens, gate_up->nb[1], 0);
            ggml_tensor * up   = ggml_view_2d(ctx, gate_up, n_ff, k_tokens, gate_up->nb[1], n_ff * gate_up->nb[0]);
            act = ggml_glu_split(ctx, gate, up, layer.glu_op);
        } else if (layer.is_relu_sqr) {
            ggml_tensor * w_u = ggml_new_tensor_2d(ctx, layer.up->type, layer.up->ne[0], layer.up->ne[1]);
            w_u->data   = w_up_data;
            w_u->buffer = w_up_buf;
            ggml_tensor * up = ggml_mul_mat(ctx, w_u, x);
            memcpy(up->op_params, layer.up_params.data(), GGML_MAX_OP_PARAMS);
            act = apply_relu_sqr(ctx, up, layer.relu_clamp);
        } else {
            ggml_tensor * w_g = ggml_new_tensor_2d(ctx, layer.gate->type, layer.gate->ne[0], layer.gate->ne[1]);
            w_g->data   = w_gate_data;
            w_g->buffer = w_gate_buf;
            ggml_tensor * w_u = ggml_new_tensor_2d(ctx, layer.up->type, layer.up->ne[0], layer.up->ne[1]);
            w_u->data   = w_up_data;
            w_u->buffer = w_up_buf;
            ggml_tensor * gate = ggml_mul_mat(ctx, w_g, x);
            ggml_tensor * up   = ggml_mul_mat(ctx, w_u, x);
            memcpy(gate->op_params, layer.gate_params.data(), GGML_MAX_OP_PARAMS);
            memcpy(up->op_params,   layer.up_params.data(),   GGML_MAX_OP_PARAMS);
            act = ggml_glu_split(ctx, gate, up, layer.glu_op);
        }
        if (!layer.is_relu_sqr) {
            memcpy(act->op_params, layer.glu_params.data(), GGML_MAX_OP_PARAMS);
        }
        out_act = act;
        if (want_act) {
            ggml_set_output(act);
        }

        ggml_tensor * w_d = ggml_new_tensor_2d(ctx, layer.down->type, layer.down->ne[0], layer.down->ne[1]);
        w_d->data   = w_down_data;
        w_d->buffer = w_down_buf;
        out_result = ggml_mul_mat(ctx, w_d, act);
        memcpy(out_result->op_params, layer.down_params.data(), GGML_MAX_OP_PARAMS);

        ggml_cgraph * graph = ggml_new_graph_custom(ctx, 24, false);
        ggml_build_forward_expand(graph, out_result);
        return graph;
    }

    bool run_prefill_expert_locked(
            const expert_cache_layer & layer,
            const int32_t * pinned_tok_ids,
            int64_t n_toks,
            size_t out_byte_base,
            size_t out_row_offset,
            size_t output_row_bytes,
            bool want_act,
            size_t act_byte_base,
            size_t act_row_bytes,
            void * w_gate_up_data, ggml_backend_buffer_t w_gate_up_buf,
            void * w_gate_data,    ggml_backend_buffer_t w_gate_buf,
            void * w_up_data,      ggml_backend_buffer_t w_up_buf,
            void * w_down_data,    ggml_backend_buffer_t w_down_buf) {
        auto & r = prefill_ring;
        for (int64_t off = 0; off < n_toks; off += prefill_ring_state::MAX_CHUNK_K) {
            const int64_t k = std::min<int64_t>(prefill_ring_state::MAX_CHUNK_K, n_toks - off);
            ggml_tensor * tok_ids = nullptr;
            ggml_tensor * out_act = nullptr;
            ggml_tensor * out_res = nullptr;
            ggml_cgraph * graph = build_prefill_expert_graph(
                    layer, r.graph_ctx, r.x_all, k, want_act,
                    w_gate_up_data, w_gate_up_buf,
                    w_gate_data,    w_gate_buf,
                    w_up_data,      w_up_buf,
                    w_down_data,    w_down_buf,
                    tok_ids, out_act, out_res);
            if (!ggml_gallocr_alloc_graph(r.graph_alloc, graph)) {
                return false;
            }

            const size_t ids_bytes = (size_t) k * sizeof(int32_t);
            void * saved_ids_data = tok_ids->data;
            void * m_host = nullptr;
            void * m_dev  = nullptr;
            if (ids_bytes <= MAPPED_INLINE_MAX && alloc_mapped_ring(ids_bytes, m_host, m_dev)) {
                memcpy(m_host, pinned_tok_ids + off, ids_bytes);
                tok_ids->data = m_dev;
            } else {
                ggml_backend_tensor_set_async(compute_backend, tok_ids, pinned_tok_ids + off, 0, ids_bytes);
            }

            const enum ggml_status status = ggml_backend_graph_compute_async(compute_backend, graph);
            tok_ids->data = saved_ids_data;
            if (status != GGML_STATUS_SUCCESS) {
                return false;
            }

            const size_t row_off = out_row_offset + (size_t) off;
            ggml_backend_tensor_get_async(compute_backend, out_res,
                    (uint8_t *) output_ptr + out_byte_base + row_off * output_row_bytes, 0, (size_t) k * output_row_bytes);
            if (want_act && out_act != nullptr) {
                ggml_backend_tensor_get_async(compute_backend, out_act,
                        (uint8_t *) output_ptr + act_byte_base + row_off * act_row_bytes, 0, (size_t) k * act_row_bytes);
            }
        }
        return true;
    }

    void prefill_dispatch_worker_main() {
        auto & r = prefill_ring;
        for (;;) {
            {
                std::unique_lock<std::mutex> lock(r.dispatch_mutex);
                r.dispatch_cv.wait(lock, [&]() { return r.dispatch_stop || r.dispatch_busy; });
                if (r.dispatch_stop && !r.dispatch_busy) {
                    return;
                }
            }

            const auto t_gpu0 = prefill_profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            auto & job = r.dispatch_job;
            auto & layer = *job.layer;
            const size_t n_misses = job.miss_experts.size();

            if (n_misses > 0) {
                for (int hs = 0; hs < prefill_ring_state::HOST_SLOTS; ++hs) {
                    if (r.host_dma_recorded[hs]) {
                        ggml_backend_event_synchronize(r.host_dma_done[hs]);
                        r.host_dma_recorded[hs] = false;
                    }
                    r.host_slot_ready[hs] = -1;
                }
                {
                    std::lock_guard<std::mutex> lock(r.unpack_mutex);
                    r.job_parts        = &layer.parts;
                    r.job_part_bytes   = &layer.part_bytes;
                    r.job_part_offsets = &job.part_offsets;
                    r.job_miss_experts = &job.miss_experts;
                    r.unpack_total     = n_misses;
                    r.unpack_next      = 0;
                    r.unpack_limit     = std::min<size_t>(n_misses, prefill_ring_state::HOST_SLOTS);
                    r.unpack_failed    = false;
                    ++r.unpack_epoch;
                }
                r.unpack_cv.notify_all();
            }

            bool ok = true;

            if (job.has_hits) {
                for (int64_t tok_off = 0; ok && tok_off < job.n_tokens; tok_off += job.hits_chunk_tokens) {
                    const int64_t chunk = std::min<int64_t>(job.hits_chunk_tokens, job.n_tokens - tok_off);
                    ggml_tensor * hits_x   = nullptr;
                    ggml_tensor * hits_ids = nullptr;
                    ggml_tensor * hits_act = nullptr;
                    ggml_tensor * hits_out = nullptr;
                    ggml_cgraph * graph = build_prefill_hits_graph(
                            layer, r.hits_graph_ctx, job.n_ids, chunk, job.hits_f16, job.capture_act, hits_x, hits_ids, hits_act, hits_out);
                    if (!ggml_gallocr_alloc_graph(r.hits_graph_alloc, graph)) {
                        ok = false;
                        break;
                    }
                    ggml_backend_tensor_set_async(compute_backend, hits_x,
                            (const uint8_t *) input_ptr + (size_t) tok_off * job.input_row_bytes,
                            0, (size_t) chunk * job.input_row_bytes);
                    const size_t ids_off = (size_t) tok_off * (size_t) job.n_ids;
                    const size_t ids_bytes = (size_t) chunk * (size_t) job.n_ids * sizeof(int32_t);
                    void * saved_ids_data = hits_ids->data;
                    void * m_host = nullptr;
                    void * m_dev  = nullptr;
                    if (ids_bytes <= MAPPED_INLINE_MAX && alloc_mapped_ring(ids_bytes, m_host, m_dev)) {
                        memcpy(m_host, job.pinned_hit_slot_ids + ids_off, ids_bytes);
                        hits_ids->data = m_dev;
                    } else {
                        ggml_backend_tensor_set_async(compute_backend, hits_ids,
                                job.pinned_hit_slot_ids + ids_off, 0, ids_bytes);
                    }
                    const enum ggml_status status = ggml_backend_graph_compute_async(compute_backend, graph);
                    hits_ids->data = saved_ids_data;
                    if (status != GGML_STATUS_SUCCESS) {
                        ok = false;
                        break;
                    }
                    const size_t hit_row_bytes = job.hits_f16 ? (size_t) layer.output_dim * sizeof(uint16_t) : job.output_row_bytes;
                    ggml_backend_tensor_get_async(compute_backend, hits_out,
                            (uint8_t *) output_ptr + ids_off * hit_row_bytes,
                            0, (size_t) chunk * (size_t) job.n_ids * hit_row_bytes);
                    if (job.capture_act && hits_act != nullptr) {
                        ggml_backend_tensor_get_async(compute_backend, hits_act,
                                (uint8_t *) output_ptr + job.hit_act_byte_base + ids_off * job.act_row_bytes,
                                0, (size_t) chunk * (size_t) job.n_ids * job.act_row_bytes);
                    }
                }
                if (ok) {
                    std::lock_guard<std::mutex> lock(state_mutex);
                    if (layer.reads_done == nullptr) {
                        layer.reads_done = ggml_backend_event_new(ggml_backend_get_device(compute_backend));
                    }
                    if (layer.reads_done != nullptr) {
                        ggml_backend_event_record(layer.reads_done, compute_backend);
                        layer.reads_recorded = true;
                        ++layer.reads_epoch;
                    }
                }
            }

            if (ok && n_misses > 0) {
                ggml_backend_tensor_set_async(compute_backend, r.x_all, input_ptr, 0, job.x_total_bytes);

                for (size_t m = 0; ok && m < n_misses; ++m) {
                    const int hs = (int) (m % prefill_ring_state::HOST_SLOTS);
                    const int vs = (int) (m % prefill_ring_state::VRAM_SLOTS);
                    {
                        std::unique_lock<std::mutex> lock(r.unpack_mutex);
                        r.unpack_done_cv.wait(lock, [&]() {
                            return r.host_slot_ready[hs] == (int64_t) m || r.unpack_failed;
                        });
                        if (r.unpack_failed) {
                            ok = false;
                            break;
                        }
                    }

                    if (r.vram_used_recorded[vs]) {
                        ggml_backend_event_wait(r.dma_backend, r.vram_used[vs]);
                    }
                    const uint8_t * host_slot_ptr = (const uint8_t *) r.host_base + (size_t) hs * r.slot_bytes;
                    const size_t vram_slot_off = (size_t) vs * r.slot_bytes;
                    ggml_backend_tensor_set_async(r.dma_backend, r.vram_bytes_tensor, host_slot_ptr, vram_slot_off, job.layer_slot_bytes);
                    ggml_backend_event_record(r.vram_copied[vs], r.dma_backend);
                    ggml_backend_event_record(r.host_dma_done[hs], r.dma_backend);
                    r.host_dma_recorded[hs] = true;

                    ggml_backend_event_wait(compute_backend, r.vram_copied[vs]);

                    uint8_t * vram_slot_base = (uint8_t *) r.vram_base + vram_slot_off;
                    void * w_gu = job.idx_gate_up != SIZE_MAX ? vram_slot_base + job.part_offsets[job.idx_gate_up] : nullptr;
                    void * w_g  = job.idx_gate    != SIZE_MAX ? vram_slot_base + job.part_offsets[job.idx_gate]    : nullptr;
                    void * w_u  = job.idx_up      != SIZE_MAX ? vram_slot_base + job.part_offsets[job.idx_up]      : nullptr;
                    void * w_d  = vram_slot_base + job.part_offsets[job.idx_down];

                    const int32_t e = job.miss_experts[m];
                    const size_t row_off = job.miss_row_start[(size_t) e];
                    if (!run_prefill_expert_locked(
                            layer, job.pinned_miss_tok_ids + row_off, job.counts[(size_t) e],
                            job.miss_out_byte_base, row_off, job.output_row_bytes,
                            job.capture_act, job.miss_act_byte_base, job.act_row_bytes,
                            w_gu, r.vram_buffer,
                            w_g,  r.vram_buffer,
                            w_u,  r.vram_buffer,
                            w_d,  r.vram_buffer)) {
                        ok = false;
                        break;
                    }
                    ggml_backend_event_record(r.vram_used[vs], compute_backend);
                    r.vram_used_recorded[vs] = true;

                    if (m + 1 >= (size_t) prefill_ring_state::VRAM_SLOTS) {
                        const size_t retire_m = m + 1 - (size_t) prefill_ring_state::VRAM_SLOTS;
                        const int retire_hs = (int) (retire_m % prefill_ring_state::HOST_SLOTS);
                        if (r.host_dma_recorded[retire_hs]) {
                            ggml_backend_event_synchronize(r.host_dma_done[retire_hs]);
                            r.host_dma_recorded[retire_hs] = false;
                        }
                        {
                            std::lock_guard<std::mutex> lock(r.unpack_mutex);
                            r.unpack_limit = std::min<size_t>(n_misses, retire_m + 1 + prefill_ring_state::HOST_SLOTS);
                        }
                        r.unpack_cv.notify_all();
                    }
                }
            }

            if (n_misses > 0) {
                std::unique_lock<std::mutex> lock(r.unpack_mutex);
                if (!ok) {
                    r.unpack_failed = true;
                    r.unpack_cv.notify_all();
                }
                r.unpack_done_cv.wait(lock, [&]() {
                    return r.unpack_active_workers == 0 && (r.unpack_next >= r.unpack_total || r.unpack_failed);
                });
                r.job_parts        = nullptr;
                r.job_part_bytes   = nullptr;
                r.job_part_offsets = nullptr;
                r.job_miss_experts = nullptr;
            }

            ggml_backend_synchronize(compute_backend);
            if (prefill_profile || prefill_auto_tune) {
                const auto t_gpu1 = std::chrono::steady_clock::now();
                r.last_gpu_done = t_gpu1;
                if (prefill_profile) {
                    prof_gpu_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(t_gpu1 - t_gpu0).count();
                }
            }

            {
                std::lock_guard<std::mutex> lock(r.dispatch_mutex);
                r.dispatch_busy = false;
            }
            r.dispatch_done_cv.notify_all();
        }
    }

    bool ensure_prefill_ring_locked(const expert_cache_layer & layer, int64_t n_tokens, bool need_miss_ring) {
        auto & r = prefill_ring;
        if (r.failed) {
            return false;
        }
        ggml_backend_dev_t dev = ggml_backend_get_device(compute_backend);
        if (dev == nullptr) {
            r.failed = true;
            return false;
        }
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        if (!props.caps.events) {
            r.failed = true;
            return false;
        }
        r.alignment = std::max<size_t>(256, ggml_backend_buft_get_alignment(device_buft));

        if (need_miss_ring) {
            if (r.dma_backend == nullptr) {
                r.dma_backend = ggml_backend_dev_init(dev, nullptr);
                if (r.dma_backend == nullptr) {
                    r.failed = true;
                    return false;
                }
                for (int i = 0; i < prefill_ring_state::VRAM_SLOTS; ++i) {
                    r.vram_copied[i] = ggml_backend_event_new(dev);
                    r.vram_used[i]   = ggml_backend_event_new(dev);
                    if (r.vram_copied[i] == nullptr || r.vram_used[i] == nullptr) {
                        r.failed = true;
                        return false;
                    }
                }
                for (int i = 0; i < prefill_ring_state::HOST_SLOTS; ++i) {
                    r.host_dma_done[i] = ggml_backend_event_new(dev);
                    if (r.host_dma_done[i] == nullptr) {
                        r.failed = true;
                        return false;
                    }
                }
            }

            std::vector<size_t> tmp_offsets;
            size_t max_slot = compute_layer_slot_layout(layer, r.alignment, tmp_offsets);
            for (const auto & kv : layers) {
                if (kv.second && !kv.second->part_bytes.empty()) {
                    max_slot = std::max(max_slot, compute_layer_slot_layout(*kv.second, r.alignment, tmp_offsets));
                }
            }
            max_slot = GGML_PAD(max_slot, r.alignment);
            if (max_slot == 0) {
                return false;
            }

            if (r.vram_buffer == nullptr || r.slot_bytes < max_slot) {
                ggml_backend_synchronize(r.dma_backend);
                ggml_backend_synchronize(compute_backend);
                for (int i = 0; i < prefill_ring_state::VRAM_SLOTS; ++i) {
                    r.vram_used_recorded[i] = false;
                }
                for (int i = 0; i < prefill_ring_state::HOST_SLOTS; ++i) {
                    r.host_dma_recorded[i] = false;
                }
                if (r.vram_ctx != nullptr) {
                    ggml_free(r.vram_ctx);
                    r.vram_ctx = nullptr;
                    r.vram_bytes_tensor = nullptr;
                }
                if (r.vram_buffer != nullptr) {
                    ggml_backend_buffer_free(r.vram_buffer);
                    r.vram_buffer = nullptr;
                    r.vram_base = nullptr;
                }
                if (r.host_buffer != nullptr) {
                    ggml_backend_buffer_free(r.host_buffer);
                    r.host_buffer = nullptr;
                    r.host_base = nullptr;
                }
                r.host_fallback.clear();

                const size_t total_vram = max_slot * (size_t) prefill_ring_state::VRAM_SLOTS;
                r.vram_buffer = ggml_backend_buft_alloc_buffer(device_buft, total_vram);
                if (r.vram_buffer == nullptr) {
                    fprintf(stderr, "expert_cache: failed to allocate %.1f MiB prefill ring in VRAM; falling back to CPU prefill\n",
                            (double) total_vram / (1024.0 * 1024.0));
                    r.failed = true;
                    return false;
                }
                ggml_backend_buffer_set_usage(r.vram_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                r.vram_base = ggml_backend_buffer_get_base(r.vram_buffer);
                r.vram_ctx = ggml_init({ 2 * ggml_tensor_overhead() + 512, nullptr, true });
                if (r.vram_ctx == nullptr) {
                    r.failed = true;
                    return false;
                }
                r.vram_bytes_tensor = ggml_new_tensor_1d(r.vram_ctx, GGML_TYPE_I8, (int64_t) total_vram);
                if (ggml_backend_tensor_alloc(r.vram_buffer, r.vram_bytes_tensor, r.vram_base) != GGML_STATUS_SUCCESS) {
                    r.failed = true;
                    return false;
                }

                const size_t total_host = max_slot * (size_t) prefill_ring_state::HOST_SLOTS;
                if (host_buft != nullptr) {
                    r.host_buffer = ggml_backend_buft_alloc_buffer(host_buft, total_host);
                    if (r.host_buffer != nullptr) {
                        r.host_base = ggml_backend_buffer_get_base(r.host_buffer);
                    }
                }
                if (r.host_base == nullptr) {
                    r.host_fallback.resize(total_host);
                    r.host_base = r.host_fallback.data();
                }
                r.slot_bytes = max_slot;
            }

            if (r.x_ctx == nullptr) {
                r.x_ctx = ggml_init({ 2 * ggml_tensor_overhead() + 512, nullptr, true });
                if (r.x_ctx == nullptr) {
                    r.failed = true;
                    return false;
                }
            }
            ggml_reset(r.x_ctx);
            r.x_all = ggml_new_tensor_2d(r.x_ctx, GGML_TYPE_F32, layer.input_dim, n_tokens);
            const size_t need_x_bytes = GGML_PAD(ggml_backend_buft_get_alloc_size(device_buft, r.x_all), r.alignment);
            if (r.x_vram_buffer == nullptr || r.x_vram_bytes < need_x_bytes) {
                ggml_backend_synchronize(compute_backend);
                if (r.x_vram_buffer != nullptr) {
                    ggml_backend_buffer_free(r.x_vram_buffer);
                    r.x_vram_buffer = nullptr;
                    r.x_vram_bytes = 0;
                }
                r.x_vram_buffer = ggml_backend_buft_alloc_buffer(device_buft, need_x_bytes);
                if (r.x_vram_buffer == nullptr) {
                    r.failed = true;
                    return false;
                }
                r.x_vram_bytes = need_x_bytes;
            }
            if (ggml_backend_tensor_alloc(r.x_vram_buffer, r.x_all, ggml_backend_buffer_get_base(r.x_vram_buffer)) != GGML_STATUS_SUCCESS) {
                r.failed = true;
                return false;
            }

            if (r.unpack_threads.empty()) {
                const uint32_t n_workers = std::min<uint32_t>(std::max<uint32_t>(this->convert_workers, 1), 2);
                r.unpack_threads.reserve(n_workers);
                for (uint32_t i = 0; i < n_workers; ++i) {
                    r.unpack_threads.emplace_back([this]() { prefill_unpack_worker_main(); });
                }
            }
        }

        if (!r.dispatch_thread.joinable()) {
            r.dispatch_thread = std::thread([this]() { prefill_dispatch_worker_main(); });
        }

        return true;
    }

    bool ensure_prefill_hits_graph_locked(const expert_cache_layer & layer, int64_t n_ids, int64_t max_chunk_tokens, bool cast_f16, bool want_act) {
        auto & r = prefill_ring;
        const bool has_gu = layer.cache_gate_up != nullptr;
        const ggml_type gtype = has_gu ? layer.cache_gate_up->type : (layer.cache_gate ? layer.cache_gate->type : layer.cache_up->type);
        const ggml_type dtype = layer.cache_down->type;
        if (r.hits_graph_alloc != nullptr && r.hits_graph_ctx != nullptr &&
            r.hits_reserved_input_dim >= layer.input_dim &&
            r.hits_reserved_ffn_dim >= layer.ffn_dim &&
            r.hits_reserved_output_dim >= layer.output_dim &&
            r.hits_reserved_n_ids >= n_ids &&
            r.hits_reserved_chunk_tokens >= max_chunk_tokens &&
            r.hits_reserved_has_gate_up == has_gu &&
            r.hits_reserved_is_relu_sqr == layer.is_relu_sqr &&
            r.hits_reserved_gate_type == gtype &&
            r.hits_reserved_down_type == dtype &&
            r.hits_reserved_f16 == cast_f16 &&
            r.hits_reserved_capture_act == want_act) {
            return true;
        }
        if (r.hits_graph_ctx == nullptr) {
            r.hits_graph_ctx = ggml_init({ 32 * ggml_tensor_overhead() + ggml_graph_overhead_custom(24, false) + 2048, nullptr, true });
            if (r.hits_graph_ctx == nullptr) {
                return false;
            }
        }
        if (r.hits_graph_alloc == nullptr) {
            r.hits_graph_alloc = ggml_gallocr_new(device_buft);
            if (r.hits_graph_alloc == nullptr) {
                return false;
            }
        }
        ggml_backend_synchronize(compute_backend);
        ggml_tensor * hits_x   = nullptr;
        ggml_tensor * hits_ids = nullptr;
        ggml_tensor * hits_act = nullptr;
        ggml_tensor * hits_out = nullptr;
        ggml_cgraph * graph = build_prefill_hits_graph(
                layer, r.hits_graph_ctx, n_ids, max_chunk_tokens, cast_f16, want_act, hits_x, hits_ids, hits_act, hits_out);
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            if (!ggml_backend_supports_op(compute_backend, ggml_graph_node(graph, i))) {
                return false;
            }
        }
        if (!ggml_gallocr_reserve(r.hits_graph_alloc, graph)) {
            return false;
        }
        r.hits_reserved_input_dim    = std::max(r.hits_reserved_input_dim,    layer.input_dim);
        r.hits_reserved_ffn_dim      = std::max(r.hits_reserved_ffn_dim,      layer.ffn_dim);
        r.hits_reserved_output_dim   = std::max(r.hits_reserved_output_dim,   layer.output_dim);
        r.hits_reserved_n_ids        = std::max(r.hits_reserved_n_ids,        n_ids);
        r.hits_reserved_chunk_tokens = std::max(r.hits_reserved_chunk_tokens, max_chunk_tokens);
        r.hits_reserved_has_gate_up  = has_gu;
        r.hits_reserved_is_relu_sqr  = layer.is_relu_sqr;
        r.hits_reserved_gate_type    = gtype;
        r.hits_reserved_down_type    = dtype;
        r.hits_reserved_f16          = cast_f16;
        r.hits_reserved_capture_act  = want_act;
        return true;
    }

    bool ensure_prefill_graph_locked(const expert_cache_layer & layer, bool want_act) {
        auto & r = prefill_ring;
        const bool has_gu = layer.gate_up != nullptr;
        const ggml_type gtype = has_gu ? layer.gate_up->type : (layer.gate ? layer.gate->type : layer.up->type);
        const ggml_type dtype = layer.down->type;
        if (r.graph_alloc != nullptr && r.graph_ctx != nullptr &&
            r.reserved_input_dim >= layer.input_dim &&
            r.reserved_ffn_dim >= layer.ffn_dim &&
            r.reserved_output_dim >= layer.output_dim &&
            r.reserved_has_gate_up == has_gu &&
            r.reserved_is_relu_sqr == layer.is_relu_sqr &&
            r.reserved_gate_type == gtype &&
            r.reserved_down_type == dtype &&
            r.reserved_capture_act == want_act) {
            return true;
        }
        if (r.graph_ctx == nullptr) {
            r.graph_ctx = ggml_init({ 32 * ggml_tensor_overhead() + ggml_graph_overhead_custom(24, false) + 2048, nullptr, true });
            if (r.graph_ctx == nullptr) {
                return false;
            }
        }
        if (r.graph_alloc == nullptr) {
            r.graph_alloc = ggml_gallocr_new(device_buft);
            if (r.graph_alloc == nullptr) {
                return false;
            }
        }
        ggml_backend_synchronize(compute_backend);
        ggml_tensor * tok_ids = nullptr;
        ggml_tensor * out_act = nullptr;
        ggml_tensor * out_res = nullptr;
        ggml_cgraph * graph = build_prefill_expert_graph(
                layer, r.graph_ctx, r.x_all, prefill_ring_state::MAX_CHUNK_K, want_act,
                layer.cache_gate_up ? layer.cache_gate_up->data : nullptr, layer.cache_gate_up ? layer.cache_gate_up->buffer : nullptr,
                layer.cache_gate    ? layer.cache_gate->data    : nullptr, layer.cache_gate    ? layer.cache_gate->buffer    : nullptr,
                layer.cache_up      ? layer.cache_up->data      : nullptr, layer.cache_up      ? layer.cache_up->buffer      : nullptr,
                layer.cache_down->data, layer.cache_down->buffer,
                tok_ids, out_act, out_res);
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            if (!ggml_backend_supports_op(compute_backend, ggml_graph_node(graph, i))) {
                return false;
            }
        }
        if (!ggml_gallocr_reserve(r.graph_alloc, graph)) {
            return false;
        }
        r.reserved_input_dim   = std::max(r.reserved_input_dim,  layer.input_dim);
        r.reserved_ffn_dim     = std::max(r.reserved_ffn_dim,    layer.ffn_dim);
        r.reserved_output_dim  = std::max(r.reserved_output_dim, layer.output_dim);
        r.reserved_has_gate_up = has_gu;
        r.reserved_is_relu_sqr = layer.is_relu_sqr;
        r.reserved_gate_type   = gtype;
        r.reserved_down_type   = dtype;
        r.reserved_capture_act = want_act;
        return true;
    }

    bool run_prefill_stream_locked(expert_cache_layer & layer, const ggml_tensor * ids, ggml_tensor * op) {
        if (layer.down == nullptr || (layer.gate_up == nullptr && (layer.up == nullptr || (!layer.is_relu_sqr && layer.gate == nullptr)))) {
            return false;
        }
        const int64_t n_tokens = ids->ne[1];
        const int64_t n_ids    = ids->ne[0];
        const int64_t n_expert = layer.n_expert;
        if (n_tokens <= 0 || n_ids <= 0 || n_expert <= 0) {
            return false;
        }

        const auto t_beg0 = prefill_profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        wait_prefill_dispatch();

        const bool want_misses  = prefill_gpu_miss_pct > 0;
        const bool cap_hits     = prefill_hit_pct < 100;
        const bool need_counts  = want_misses || cap_hits;
        std::vector<int32_t> counts;
        if (need_counts) {
            counts.assign((size_t) n_expert, 0);
        }

        const size_t total_routes = (size_t) n_tokens * (size_t) n_ids;
        const size_t input_row_bytes  = (size_t) layer.input_dim * sizeof(float);
        const size_t output_row_bytes = (size_t) layer.output_dim * sizeof(float);
        const size_t x_total_bytes    = (size_t) n_tokens * input_row_bytes;

        std::vector<uint8_t> allow_hit_slot;
        if (cap_hits) {
            allow_hit_slot.assign(slots, 0);
            for (int64_t token = 0; token < n_tokens; ++token) {
                const char * id_row = (const char *) ids->data + token * ids->nb[1];
                for (int64_t id = 0; id < n_ids; ++id) {
                    const int32_t expert = *(const int32_t *) (id_row + id * ids->nb[0]);
                    if (expert >= 0 && expert < n_expert) {
                        ++counts[(size_t) expert];
                    }
                }
            }
            if (prefill_hit_pct > 0) {
                std::vector<std::pair<int32_t, int32_t>> ready_hits;
                ready_hits.reserve(slots);
                for (uint32_t s = 0; s < slots; ++s) {
                    const int32_t e = layer.slot_to_expert[s];
                    if (e >= 0 && layer.slot_ready[s] && counts[(size_t) e] > 0) {
                        ready_hits.emplace_back(counts[(size_t) e], (int32_t) s);
                    }
                }
                const size_t keep = std::min(ready_hits.size(),
                        (ready_hits.size() * (size_t) prefill_hit_pct + 99) / 100);
                if (keep > 0) {
                    if (keep < ready_hits.size()) {
                        std::nth_element(ready_hits.begin(), ready_hits.begin() + (ptrdiff_t) keep, ready_hits.end(),
                                [](const auto & a, const auto & b) { return a.first > b.first; });
                    }
                    for (size_t i = 0; i < keep; ++i) {
                        allow_hit_slot[(size_t) ready_hits[i].second] = 1;
                    }
                }
            }
        }

        const bool hits_f16 = prefill_hits_f16;
        int64_t chunk_tokens = prefill_hits_chunk_tokens(n_ids, hits_f16);
        if (capture_act) {
            // Keeping F32 act [ffn_dim, n_ids, chunk] alive as a graph output uses much more VRAM
            // than F16 down_out; cap chunk_tokens to 256 (~40 MiB at ffn_dim=4096, n_ids=10).
            chunk_tokens = std::min<int64_t>(chunk_tokens, 256);
        }
        const size_t hit_ids_bytes = total_routes * sizeof(int32_t);
        const size_t init_routes_bytes = want_misses ? (GGML_PAD(hit_ids_bytes, 64) + hit_ids_bytes) : hit_ids_bytes;
        if (!ensure_routes(init_routes_bytes)) {
            return false;
        }
        auto * pinned_hit_slot_ids = (int32_t *) route_ptr;

        layer.active_ready_masks.assign((size_t) n_tokens, 0);
        layer.active_hit_masks.assign((size_t) n_tokens, 0);
        size_t hit_routes = 0;

        for (int64_t token = 0; token < n_tokens; ++token) {
            uint64_t mask = 0;
            const char * id_row = (const char *) ids->data + token * ids->nb[1];
            int32_t * dst_ids = pinned_hit_slot_ids + (size_t) token * (size_t) n_ids;
            for (int64_t id = 0; id < n_ids; ++id) {
                const int32_t expert = *(const int32_t *) (id_row + id * ids->nb[0]);
                const size_t route = (size_t) token * (size_t) n_ids + (size_t) id;
                if (expert < 0 || expert >= n_expert) {
                    dst_ids[id] = -1;
                    continue;
                }
                const int32_t slot = layer.expert_to_slot[(size_t) expert];
                if (slot >= 0) {
                    layer.active_route_slots[route] = slot;
                    if (layer.slot_ready[(size_t) slot] && (!cap_hits || allow_hit_slot[(size_t) slot])) {
                        dst_ids[id] = slot;
                        mask |= UINT64_C(1) << id;
                        ++hit_routes;
                    } else {
                        dst_ids[id] = -1;
                        if (want_misses && !cap_hits) {
                            ++counts[(size_t) expert];
                        }
                    }
                } else {
                    dst_ids[id] = -1;
                    if (want_misses && !cap_hits) {
                        ++counts[(size_t) expert];
                    }
                }
            }
            layer.active_ready_masks[(size_t) token] = mask;
            layer.active_hit_masks[(size_t) token]   = mask;
        }

        std::vector<int32_t> gpu_misses;
        std::vector<uint8_t> is_gpu_miss;
        std::vector<size_t>  miss_row_start;
        size_t miss_routes = 0;
        if (want_misses) {
            std::vector<int32_t> all_misses;
            all_misses.reserve((size_t) n_expert);
            for (int32_t e = 0; e < (int32_t) n_expert; ++e) {
                const int32_t slot = layer.expert_to_slot[(size_t) e];
                const bool is_ready_hit = slot >= 0 && layer.slot_ready[(size_t) slot];
                if (!is_ready_hit && counts[(size_t) e] > 0) {
                    all_misses.push_back(e);
                }
            }
            if (!all_misses.empty()) {
                const size_t n_gpu_misses = std::min(all_misses.size(),
                        (all_misses.size() * (size_t) prefill_gpu_miss_pct + 99) / 100);
                if (n_gpu_misses > 0) {
                    if (n_gpu_misses < all_misses.size()) {
                        std::nth_element(all_misses.begin(), all_misses.begin() + (ptrdiff_t) n_gpu_misses, all_misses.end(),
                                [&](int32_t a, int32_t b) { return counts[(size_t) a] > counts[(size_t) b]; });
                    }
                    gpu_misses.assign(all_misses.begin(), all_misses.begin() + (ptrdiff_t) n_gpu_misses);
                    is_gpu_miss.assign((size_t) n_expert, 0);
                    miss_row_start.assign((size_t) n_expert, 0);
                    for (int32_t e : gpu_misses) {
                        is_gpu_miss[(size_t) e] = 1;
                        miss_row_start[(size_t) e] = miss_routes;
                        miss_routes += (size_t) counts[(size_t) e];
                    }
                }
            }
        }

        const bool has_hits = hit_routes > 0;
        const bool need_miss_ring = miss_routes > 0;
        if (!has_hits && !need_miss_ring) {
            return false;
        }

        const bool had_miss_ring  = prefill_ring.vram_buffer != nullptr;
        const bool had_hits_alloc = prefill_ring.hits_graph_alloc != nullptr;
        if (!ensure_prefill_ring_locked(layer, n_tokens, need_miss_ring)) {
            return false;
        }
        const bool want_act = capture_act;
        if (has_hits) {
            while (!ensure_prefill_hits_graph_locked(layer, n_ids, chunk_tokens, hits_f16, want_act)) {
                if (chunk_tokens <= 256) {
                    return false;
                }
                chunk_tokens = std::max<int64_t>(256, chunk_tokens / 2);
            }
        }
        if (need_miss_ring && !ensure_prefill_graph_locked(layer, want_act)) {
            return false;
        }

        const size_t miss_ids_offset = GGML_PAD(hit_ids_bytes, 64);
        const size_t miss_ids_bytes  = miss_routes * sizeof(int32_t);
        const size_t hit_row_bytes     = hits_f16 ? (size_t) layer.output_dim * sizeof(uint16_t) : output_row_bytes;
        const size_t hit_out_bytes     = has_hits ? total_routes * hit_row_bytes : 0;
        const size_t out_end_bytes     = hit_out_bytes + miss_routes * output_row_bytes;
        const size_t act_row_bytes     = (size_t) layer.ffn_dim * sizeof(float);
        const size_t hit_act_byte_base  = want_act ? GGML_PAD(out_end_bytes, 64) : 0;
        const size_t hit_act_bytes      = (want_act && has_hits) ? total_routes * act_row_bytes : 0;
        const size_t miss_act_byte_base = want_act ? GGML_PAD(hit_act_byte_base + hit_act_bytes, 64) : 0;
        const size_t miss_act_bytes     = want_act ? miss_routes * act_row_bytes : 0;
        const size_t total_out_bytes    = want_act ? (miss_act_byte_base + miss_act_bytes) : out_end_bytes;

        if (!ensure_input(x_total_bytes) ||
            !ensure_output(total_out_bytes) ||
            (need_miss_ring && !ensure_routes(miss_ids_offset + miss_ids_bytes, hit_ids_bytes))) {
            return false;
        }
        pinned_hit_slot_ids = (int32_t *) route_ptr;

        layer.active_deferred = false;
        layer.active_batches.clear();
        layer.active_slots.clear();
        layer.active_route_positions.assign(miss_routes, -1);
        layer.active_hits = (int) (hit_routes + miss_routes);
        layer.active_prefill_native_hits = has_hits;
        layer.active_prefill_hits_f16 = hits_f16;
        layer.active_prefill_capture_act = want_act;
        layer.active_prefill_n_tokens = n_tokens;
        layer.active_prefill_n_ids = n_ids;
        layer.active_prefill_hit_act_byte_base  = hit_act_byte_base;
        layer.active_prefill_miss_act_byte_base = miss_act_byte_base;

        const bool src1_is_f32 = op->src[1]->type == GGML_TYPE_F32;
        const uint8_t * src1_base = (const uint8_t *) op->src[1]->data;
        const size_t src1_nb2 = op->src[1]->nb[2];
        if (src1_is_f32 && src1_nb2 == input_row_bytes) {
            memcpy(input_ptr, src1_base, x_total_bytes);
        } else {
            for (int64_t token = 0; token < n_tokens; ++token) {
                const uint8_t * src_row = src1_base + (size_t) token * src1_nb2;
                uint8_t * dst_row = (uint8_t *) input_ptr + (size_t) token * input_row_bytes;
                if (src1_is_f32) {
                    memcpy(dst_row, src_row, input_row_bytes);
                } else {
                    pack_input_f32(src_row, op->src[1]->type, dst_row, layer.input_dim);
                }
            }
        }

        int32_t * pinned_miss_tok_ids = nullptr;
        if (need_miss_ring) {
            pinned_miss_tok_ids = (int32_t *) ((uint8_t *) route_ptr + miss_ids_offset);
            std::vector<size_t> miss_row_write = miss_row_start;
            for (int64_t token = 0; token < n_tokens; ++token) {
                uint64_t mask = layer.active_ready_masks[(size_t) token];
                const char * id_row = (const char *) ids->data + token * ids->nb[1];
                for (int64_t id = 0; id < n_ids; ++id) {
                    const int32_t expert = *(const int32_t *) (id_row + id * ids->nb[0]);
                    if (expert >= 0 && expert < n_expert && is_gpu_miss[(size_t) expert]) {
                        const size_t pos = miss_row_write[(size_t) expert]++;
                        layer.active_route_positions[pos] = (int32_t) ((size_t) token * (size_t) n_ids + (size_t) id);
                        pinned_miss_tok_ids[pos] = (int32_t) token;
                        mask |= UINT64_C(1) << id;
                    }
                }
                layer.active_ready_masks[(size_t) token] = mask;
            }
        }

        auto & r = prefill_ring;
        auto & job = r.dispatch_job;
        job.layer               = &layer;
        job.has_hits            = has_hits;
        job.hits_f16            = hits_f16;
        job.capture_act         = want_act;
        job.n_tokens            = n_tokens;
        job.n_ids               = n_ids;
        job.hits_chunk_tokens   = chunk_tokens;
        job.input_row_bytes     = input_row_bytes;
        job.output_row_bytes    = output_row_bytes;
        job.act_row_bytes       = act_row_bytes;
        job.hit_act_byte_base   = hit_act_byte_base;
        job.miss_act_byte_base  = miss_act_byte_base;
        job.pinned_hit_slot_ids = pinned_hit_slot_ids;
        job.miss_experts        = std::move(gpu_misses);
        job.counts              = std::move(counts);
        job.miss_row_start      = std::move(miss_row_start);
        job.layer_slot_bytes    = need_miss_ring ? compute_layer_slot_layout(layer, r.alignment, job.part_offsets) : 0;
        job.x_total_bytes       = x_total_bytes;
        job.miss_out_byte_base  = hit_out_bytes;
        job.pinned_miss_tok_ids = pinned_miss_tok_ids;
        job.idx_gate_up = job.idx_gate = job.idx_up = job.idx_down = SIZE_MAX;
        for (size_t i = 0; i < layer.parts.size(); ++i) {
            if (layer.parts[i] == layer.gate_up) { job.idx_gate_up = i; }
            if (layer.parts[i] == layer.gate)    { job.idx_gate    = i; }
            if (layer.parts[i] == layer.up)      { job.idx_up      = i; }
            if (layer.parts[i] == layer.down)    { job.idx_down    = i; }
        }

        if (prefill_profile) {
            const auto t_beg1 = std::chrono::steady_clock::now();
            ++prof_layers;
            prof_begin_us     += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(t_beg1 - t_beg0).count();
            prof_hit_routes   += hit_routes;
            prof_total_routes += total_routes;
            prof_n_ids        += (uint64_t) n_ids;
            prof_miss_experts += job.miss_experts.size();
        }

        if (prefill_auto_tune) {
            r.last_dispatch_start = std::chrono::steady_clock::now();
            r.last_n_tokens       = n_tokens;
            r.last_has_hits       = has_hits;
            r.last_alloc_spike    = (need_miss_ring && !had_miss_ring) || (has_hits && !had_hits_alloc);
        }
        {
            std::lock_guard<std::mutex> lock(r.dispatch_mutex);
            r.dispatch_busy = true;
        }
        r.dispatch_cv.notify_one();

        layer.active_gpu_launched  = true;
        layer.active_prefill_async = true;
        gpu_hits.fetch_add(hit_routes + miss_routes, std::memory_order_relaxed);
        return true;
    }

private:
    int prefill_gpu_miss_pct = 0;
    int prefill_hit_pct = 35;
    bool prefill_auto_tune = true;
    double prefill_auto_load = 50.0;
    uint64_t prefill_auto_steps = 0;
    bool prefill_hits_f16 = true;
    bool prefill_profile = false;
    bool decode_profile = false;
    uint64_t dprof_layers = 0;
    uint64_t dprof_begin_us = 0;
    uint64_t dprof_end_us = 0;
    uint64_t dprof_copy_us = 0;
    uint64_t dprof_cpu_us = 0;
    uint64_t dprof_hit_routes = 0;
    uint64_t dprof_total_routes = 0;
    uint64_t dprof_all_hit = 0;
    uint64_t dprof_partial = 0;
    uint64_t dprof_zero_hit = 0;
    uint64_t dprof_admits = 0;
    uint64_t dprof_cold_admits = 0;
    uint64_t prof_layers = 0;
    uint64_t prof_begin_us = 0;
    uint64_t prof_gpu_us = 0;
    uint64_t prof_wait_us = 0;
    uint64_t prof_scatter_us = 0;
    uint64_t prof_obs_us = 0;
    uint64_t prof_hit_routes = 0;
    uint64_t prof_total_routes = 0;
    uint64_t prof_n_ids = 0;
    uint64_t prof_miss_experts = 0;
    const uint32_t slots;
    int prefill_stream_min = 32;
    prefill_ring_state prefill_ring;
    const uint32_t admit_window;
    const uint32_t convert_workers;
    nvme_expert_cache * nvme_store = nullptr;
    ggml_backend_t upload_backend = nullptr;
    ggml_backend_t compute_backend = nullptr;
    ggml_backend_buffer_type_t device_buft = nullptr;
    ggml_backend_buffer_type_t host_buft = nullptr;
    ggml_gallocr_t workspace = nullptr;
    uint64_t workspace_generation = 1;
    std::unique_ptr<expert_cache_merge> merge;
    bool valid = false;
    bool host_intermediates = false;
    bool capture_act = false;
    std::atomic<uint64_t> gpu_hits{0};
    std::unordered_set<const ggml_tensor *> registered;

    std::mutex state_mutex;
    std::unordered_map<int, std::unique_ptr<expert_cache_layer>> layers;
    std::unordered_map<const ggml_tensor *, int> deferred_starts;
    const ggml_tensor * pending_output = nullptr;

    std::mutex queue_mutex;
    std::condition_variable queue_cv;
    std::deque<expert_cache_request> queue;
    std::deque<expert_cache_request> pp_queue;
    std::deque<expert_cache_request> cold_queue;
    bool stop = false;

    std::vector<std::unique_ptr<expert_cache_staging>> staging;
    std::mutex staging_free_mutex;
    std::condition_variable staging_free_cv;
    std::deque<uint32_t> free_staging;
    bool staging_stop = false;
    std::vector<std::thread> convert_threads;
    std::mutex converted_mutex;
    std::condition_variable converted_cv;
    std::deque<expert_cache_converted_request> converted_queue;
    bool converters_done = false;
    std::thread upload_thread;

    std::mutex warmup_mutex;
    std::condition_variable warmup_cv;
    uint64_t warmup_inflight = 0;


    ggml_backend_buffer_t input_buffer = nullptr;
    void * input_ptr = nullptr;
    size_t input_size = 0;
    std::vector<uint8_t> input_fallback;

    ggml_backend_buffer_t output_buffer = nullptr;
    void * output_ptr = nullptr;
    size_t output_size = 0;
    std::vector<uint8_t> output_fallback;

    ggml_backend_buffer_t route_buffer = nullptr;
    void * route_ptr = nullptr;
    size_t route_size = 0;
    std::vector<uint8_t> route_fallback;

    static constexpr size_t MAPPED_HALF_BYTES   = 2u * 1024u * 1024u;
    static constexpr size_t MAPPED_RING_BYTES   = 2u * MAPPED_HALF_BYTES;
    static constexpr size_t MAPPED_INLINE_MAX   = 64u * 1024u;
    using mapped_free_fn_t = void (*)(void *);
    mapped_free_fn_t mapped_free_fn = nullptr;
    void * mapped_host = nullptr;
    void * mapped_dev  = nullptr;
    int    mapped_half = 0;
    size_t mapped_off  = 0;
    ggml_backend_event_t half_events[2] = { nullptr, nullptr };
    bool half_busy[2] = { false, false };

    bool alloc_mapped_ring(size_t bytes, void * & out_host, void * & out_dev) {
        if (mapped_host == nullptr || mapped_dev == nullptr || bytes == 0 || bytes > MAPPED_INLINE_MAX) {
            return false;
        }
        const size_t aligned = GGML_PAD(bytes, 128);
        if (aligned > MAPPED_HALF_BYTES) {
            return false;
        }
        if (mapped_off + aligned > MAPPED_HALF_BYTES) {
            ggml_backend_event_record(half_events[mapped_half], compute_backend);
            half_busy[mapped_half] = true;
            mapped_half = 1 - mapped_half;
            if (half_busy[mapped_half]) {
                ggml_backend_event_synchronize(half_events[mapped_half]);
                half_busy[mapped_half] = false;
            }
            mapped_off = 0;
        }
        const size_t pos = (size_t) mapped_half * MAPPED_HALF_BYTES + mapped_off;
        out_host = static_cast<uint8_t *>(mapped_host) + pos;
        out_dev  = static_cast<uint8_t *>(mapped_dev) + pos;
        mapped_off += aligned;
        return true;
    }


};


} // namespace

extern "C" bool ggml_cpu_expert_cache_unpack(const ggml_tensor * tensor, int32_t expert, void * dst, size_t size) {
    return is_cpu_repack_tensor(tensor) && unpack_repacked_znq_expert(tensor, expert, dst, size);
}

extern "C" bool ggml_cpu_nvme_unpack_znq_expert(const ggml_tensor * tensor, const void * repacked_src, void * dst, size_t dst_size) {
    if (tensor == nullptr || repacked_src == nullptr || dst == nullptr) {
        return false;
    }
    ggml_tensor slice = *tensor;
    slice.ne[2] = 1;
    slice.ne[3] = 1;
    slice.data  = const_cast<void *>(repacked_src);
    return unpack_repacked_znq_expert(&slice, 0, dst, dst_size);
}


struct ggml_backend_cpu_expert_cache {
    std::unique_ptr<nvme_expert_cache> nvme;
    std::vector<std::unique_ptr<expert_cache>> devices;
    std::unordered_map<const ggml_tensor *, expert_cache *> weights;

    ~ggml_backend_cpu_expert_cache() {
        devices.clear();
        weights.clear();
        nvme.reset();
    }

    expert_cache * find(const ggml_tensor * op) const {
        if (!op || op->op != GGML_OP_MUL_MAT_ID) {
            return nullptr;
        }
        const auto it = weights.find(op->src[0]);
        return it == weights.end() ? nullptr : it->second;
    }
};

extern "C" ggml_backend_cpu_expert_cache_t ggml_backend_cpu_expert_cache_create() {
    return new ggml_backend_cpu_expert_cache;
}

extern "C" void ggml_backend_cpu_expert_cache_free(ggml_backend_cpu_expert_cache_t cache) {
    delete cache;
}

extern "C" bool ggml_backend_cpu_expert_cache_add_device(
        ggml_backend_cpu_expert_cache_t cache, uint32_t slots, uint32_t admit_window,
        uint32_t convert_workers, ggml_backend_dev_t device) {
    if (!cache || !device || !slots || !convert_workers) {
        return false;
    }
    for (const auto & entry : cache->devices) {
        if (entry->get_device() == device) {
            return false;
        }
    }
    auto entry = std::make_unique<expert_cache>(slots, admit_window, convert_workers, device);
    if (!entry->is_valid()) {
        return false;
    }
    entry->set_nvme_store(cache->nvme.get());
    cache->devices.push_back(std::move(entry));
    return true;
}

extern "C" void ggml_backend_cpu_expert_cache_register(
        ggml_backend_cpu_expert_cache_t cache, ggml_backend_dev_t device, const ggml_tensor * weights) {
    if (!cache || !weights) {
        return;
    }
    for (const auto & entry : cache->devices) {
        if (entry->get_device() == device) {
            entry->register_weights(weights);
            cache->weights[weights] = entry.get();
            return;
        }
    }
}

extern "C" size_t ggml_backend_cpu_expert_cache_memory(
        ggml_backend_cpu_expert_cache_t cache, ggml_backend_dev_t device) {
    if (cache) {
        for (const auto & entry : cache->devices) {
            if (entry->get_device() == device) {
                return entry->memory();
            }
        }
    }
    return 0;
}

extern "C" uint64_t ggml_backend_cpu_expert_cache_hits(ggml_backend_cpu_expert_cache_t cache) {
    uint64_t hits = 0;
    if (cache) {
        for (const auto & entry : cache->devices) {
            hits += entry->hits();
        }
    }
    return hits;
}

extern "C" size_t ggml_backend_cpu_expert_cache_get_buffer_size(
        ggml_backend_dev_t device, int64_t input_dim, int64_t ffn_dim, int64_t output_dim, int64_t n_expert_used) {
    if (input_dim <= 0 || ffn_dim <= 0 || output_dim <= 0 || n_expert_used <= 0 || n_expert_used > 64) {
        return 0;
    }

    expert_cache_merge m;
    m.ctx = ggml_init({ 8 * ggml_tensor_overhead() + ggml_graph_overhead_custom(8, false), nullptr, true });
    GGML_ASSERT(m.ctx != nullptr);
    const auto buft = ggml_backend_dev_buffer_type(device);
    m.allocator = ggml_gallocr_new(buft);
    m.build(output_dim, n_expert_used, GGML_CPU_EXPERT_CACHE_MAX_TOKENS);
    size_t merge_bytes = 0;
    ggml_backend_dev_props props;
    ggml_backend_dev_get_props(device, &props);
    if (props.caps.events) {
        ggml_gallocr_reserve_n_size(m.allocator, m.graph, nullptr, nullptr, &merge_bytes);
    }

    // Bound the largest template, including separate gate/up and F32 input.
    ggml_reset(m.ctx);
    const int batch_size = 1 << (EXPERT_CACHE_BATCH_SIZES - 1);
    ggml_new_tensor_3d(m.ctx, GGML_TYPE_F32, input_dim, 1, batch_size);
    ggml_new_tensor_2d(m.ctx, GGML_TYPE_I32, n_expert_used, batch_size);
    ggml_new_tensor_3d(m.ctx, GGML_TYPE_F32, 3 * ffn_dim, n_expert_used, batch_size);
    ggml_new_tensor_3d(m.ctx, GGML_TYPE_F32, output_dim, n_expert_used, batch_size);
    size_t workspace_bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(m.ctx, buft);
    ggml_reset(m.ctx);
    ggml_new_tensor_3d(m.ctx, GGML_TYPE_F32, std::max(input_dim + 2 * ffn_dim, ffn_dim + output_dim), n_expert_used, batch_size);
    ggml_new_tensor_2d(m.ctx, GGML_TYPE_I32, n_expert_used, batch_size);
    workspace_bytes = std::max(workspace_bytes, ggml_backend_alloc_ctx_tensors_from_buft_size(m.ctx, buft));
    return merge_bytes + workspace_bytes;
}


extern "C" const uint64_t * ggml_backend_cpu_expert_cache_begin(ggml_backend_cpu_expert_cache_t cache, ggml_tensor * op) {
    auto * entry = cache ? cache->find(op) : nullptr;
    return entry ? entry->begin(op) : nullptr;
}

extern "C" bool ggml_backend_cpu_expert_cache_wait(ggml_backend_cpu_expert_cache_t cache, ggml_tensor * op) {
    auto * entry = cache ? cache->find(op) : nullptr;
    return entry ? entry->wait_op(op) : false;
}

extern "C" void ggml_backend_cpu_expert_cache_scatter(ggml_backend_cpu_expert_cache_t cache, ggml_tensor * op, int ith, int nth) {
    if (auto * entry = cache ? cache->find(op) : nullptr) {
        entry->scatter_op(op, ith, nth);
    }
}

extern "C" void ggml_backend_cpu_expert_cache_end(ggml_backend_cpu_expert_cache_t cache, ggml_tensor * op) {
    if (auto * entry = cache ? cache->find(op) : nullptr) {
        entry->end(op);
    }
}

extern "C" ggml_backend_dev_t ggml_backend_cpu_expert_cache_device(
        ggml_backend_cpu_expert_cache_t cache, const ggml_tensor * op) {
    auto * entry = cache ? cache->find(op) : nullptr;
    if (entry != nullptr) {
        return entry->device(op);
    }
    if (cache && cache->nvme && op && op->op == GGML_OP_MUL_MAT_ID && cache->nvme->has_tensor(op->src[0])) {
        return ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    }
    return nullptr;
}

extern "C" ggml_backend_dev_t ggml_backend_cpu_expert_cache_offload_device(
        ggml_backend_cpu_expert_cache_t cache, const ggml_tensor * op) {
    auto * entry = cache ? cache->find(op) : nullptr;
    return entry ? entry->offload_device(op) : nullptr;
}

extern "C" void ggml_backend_cpu_expert_cache_prepare(
        ggml_backend_cpu_expert_cache_t cache, ggml_backend_sched_t sched, ggml_cgraph * graph) {
    if (cache) {
        for (const auto & entry : cache->devices) {
            entry->prepare(sched, graph);
        }
    }
}

extern "C" void ggml_backend_cpu_expert_cache_set_capture_act(
        ggml_backend_cpu_expert_cache_t cache, bool value) {
    if (cache) {
        for (const auto & entry : cache->devices) {
            entry->set_capture_act(value);
        }
    }
}

extern "C" bool ggml_backend_cpu_expert_cache_copy(
        ggml_backend_cpu_expert_cache_t cache, ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst) {
    if (cache) {
        for (const auto & entry : cache->devices) {
            if (entry->copy(backend, src, dst)) {
                return true;
            }
        }
    }
    return false;
}

extern "C" void ggml_backend_cpu_expert_cache_warmup(
        ggml_backend_cpu_expert_cache_t cache, uint64_t * filled, uint64_t * total, size_t * bytes) {
    uint64_t f = 0;
    uint64_t t = 0;
    size_t b = 0;
    if (cache) {
        for (const auto & entry : cache->devices) {
            entry->warmup(f, t, b);
        }
    }
    if (filled) { *filled = f; }
    if (total)  { *total  = t; }
    if (bytes)  { *bytes  = b; }
}

extern "C" bool ggml_backend_cpu_expert_cache_enable_nvme(
        ggml_backend_cpu_expert_cache_t cache, size_t ram_budget_bytes, uint32_t admit_window) {
    if (!cache || ram_budget_bytes == 0) {
        return false;
    }
    auto store = std::make_unique<nvme_expert_cache>(ram_budget_bytes, admit_window);
    if (!store->is_valid()) {
        return false;
    }
    cache->nvme = std::move(store);
    for (const auto & entry : cache->devices) {
        entry->set_nvme_store(cache->nvme.get());
    }
    return true;
}

extern "C" void ggml_backend_cpu_expert_cache_register_nvme(
        ggml_backend_cpu_expert_cache_t cache, const ggml_tensor * weights, const char * file_path, uint64_t file_offset) {
    if (cache && cache->nvme && weights && file_path) {
        cache->nvme->register_tensor(weights, file_path, file_offset);
    }
}

extern "C" void ggml_backend_cpu_expert_cache_register_nvme_router(
        ggml_backend_cpu_expert_cache_t cache, int layer_id, const ggml_tensor * gate_inp, const ggml_tensor * exp_probs_b) {
    if (cache && cache->nvme && gate_inp) {
        cache->nvme->register_router(layer_id, gate_inp, exp_probs_b);
    }
}

extern "C" size_t ggml_backend_cpu_expert_cache_nvme_memory(ggml_backend_cpu_expert_cache_t cache) {
    return (cache && cache->nvme) ? cache->nvme->memory_bytes() : 0;
}

extern "C" bool ggml_backend_cpu_expert_cache_is_nvme(
        ggml_backend_cpu_expert_cache_t cache, const ggml_tensor * op) {
    return cache && cache->nvme && op && op->op == GGML_OP_MUL_MAT_ID && cache->nvme->has_tensor(op->src[0]);
}

extern "C" void ggml_backend_cpu_expert_cache_nvme_begin(
        ggml_backend_cpu_expert_cache_t cache, ggml_tensor * op, const uint64_t * l1_ready_masks) {
    if (cache && cache->nvme) {
        cache->nvme->begin_op(op, l1_ready_masks);
    }
}

extern "C" void ggml_backend_cpu_expert_cache_nvme_end(
        ggml_backend_cpu_expert_cache_t cache, ggml_tensor * op) {
    if (cache && cache->nvme) {
        cache->nvme->end_op(op);
    }
}

extern "C" const void * ggml_backend_cpu_expert_cache_nvme_get_expert(
        ggml_backend_cpu_expert_cache_t cache, const ggml_tensor * op, int32_t expert, bool wait) {
    return (cache && cache->nvme) ? cache->nvme->get_expert(op, expert, wait) : nullptr;
}

extern "C" int ggml_backend_cpu_expert_cache_nvme_is_repacked(
        ggml_backend_cpu_expert_cache_t cache, const ggml_tensor * op, int32_t expert) {
    return (cache && cache->nvme) ? cache->nvme->is_expert_repacked(op, expert) : 0;
}

extern "C" const void * ggml_backend_cpu_expert_cache_nvme_pp_prepare(
        ggml_backend_cpu_expert_cache_t cache, const ggml_tensor * op,
        const int32_t * active_experts, int active_idx, int n_active) {
    return (cache && cache->nvme) ? cache->nvme->pp_prepare_expert(op, active_experts, active_idx, n_active) : nullptr;
}

extern "C" void ggml_backend_cpu_expert_cache_nvme_pp_release(
        ggml_backend_cpu_expert_cache_t cache, const ggml_tensor * op, int32_t expert) {
    if (cache && cache->nvme) {
        cache->nvme->pp_release_expert(op, expert);
    }
}

