#pragma once

#include "common.cuh"
#include "znq7_l_tables.cuh"

static __host__ __device__ constexpr int znq_bits_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_ZNQ2_S:
        case GGML_TYPE_ZNQ2_SM: return 1;
        case GGML_TYPE_ZNQ3_SM:
        case GGML_TYPE_ZNQ2_M:
        case GGML_TYPE_ZNQ2_L:
        case GGML_TYPE_ZNQ3_S: return 2;
        case GGML_TYPE_ZNQ4_SM:
        case GGML_TYPE_ZNQ3_M:
        case GGML_TYPE_ZNQ3_L:
        case GGML_TYPE_ZNQ4_S: return 3;
        case GGML_TYPE_ZNQ5_SM:
        case GGML_TYPE_ZNQ4_M:
        case GGML_TYPE_ZNQ4_L:
        case GGML_TYPE_ZNQ5_S: return 4;
        case GGML_TYPE_ZNQ6_SM:
        case GGML_TYPE_ZNQ5_M:
        case GGML_TYPE_ZNQ5_L:
        case GGML_TYPE_ZNQ6_S: return 5;
        case GGML_TYPE_ZNQ7_SM:
        case GGML_TYPE_ZNQ6_M:
        case GGML_TYPE_ZNQ6_L:
        case GGML_TYPE_ZNQ7_S: return 6;
        case GGML_TYPE_ZNQ7_M:
        case GGML_TYPE_ZNQ7_L: return 7;
        default: return 0;
    }
}

static __host__ __device__ constexpr int znq_group_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_ZNQ2_L:
        case GGML_TYPE_ZNQ3_L:
        case GGML_TYPE_ZNQ4_L:
        case GGML_TYPE_ZNQ5_L:
        case GGML_TYPE_ZNQ6_L:
        case GGML_TYPE_ZNQ7_L: return 8;
        case GGML_TYPE_ZNQ2_S:
        case GGML_TYPE_ZNQ2_SM:
        case GGML_TYPE_ZNQ3_SM:
        case GGML_TYPE_ZNQ4_SM:
        case GGML_TYPE_ZNQ5_SM:
        case GGML_TYPE_ZNQ6_SM:
        case GGML_TYPE_ZNQ7_SM:
        case GGML_TYPE_ZNQ3_S:
        case GGML_TYPE_ZNQ4_S:
        case GGML_TYPE_ZNQ5_S:
        case GGML_TYPE_ZNQ6_S:
        case GGML_TYPE_ZNQ7_S: return 4;
        default: return 16;
    }
}

static __host__ __device__ constexpr int znq_selector_bits_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_ZNQ2_SM:
        case GGML_TYPE_ZNQ3_SM:
        case GGML_TYPE_ZNQ4_SM:
        case GGML_TYPE_ZNQ5_SM:
        case GGML_TYPE_ZNQ6_SM:
        case GGML_TYPE_ZNQ7_SM: return 4;
        default: return znq_group_cuda(type) == 4 ? 3 : 4;
    }
}

static __device__ __forceinline__ float znq_scale_cuda(uint8_t code) {
    const uint32_t e = code >> 3;
    const uint32_t m = code & 7;

    return e == 0 ? float(m) * (1.0f / 131072.0f) : __uint_as_float(((e + 112u) << 23) | (m << 20));
}

template <int bits, int group = 16, int selector_bits = group == 4 ? 3 : 4>
static __host__ __device__ constexpr int znq_header_cuda() {
    return 1 + (QK_ZNQ/group)*selector_bits/8;
}

static __host__ __device__ constexpr int znq_lds_table_nbytes_cuda(ggml_type type) {
    GGML_UNUSED(type);
    return 0;
}

template <int bits, int group, int selector_bits = group == 4 ? 3 : 4>
static __device__ __forceinline__ const int8_t * znq_values_cuda() {
    if constexpr (group == 4 && selector_bits == 4) {
        return bits == 1 ? kvalues_znq2_sm : bits == 2 ? kvalues_znq3_sm : bits == 3 ? kvalues_znq4_sm : bits == 4 ? kvalues_znq5_sm : bits == 5 ? kvalues_znq6_sm : kvalues_znq7_sm;
    } else if constexpr (group == 4) {
        return bits == 1 ? kvalues_znq2_s : bits == 2 ? kvalues_znq3_s : bits == 3 ? kvalues_znq4_s : bits == 4 ? kvalues_znq5_s : bits == 5 ? kvalues_znq6_s : kvalues_znq7_s;
    } else if constexpr (group == 8) {
        return bits == 2 ? kvalues_znq2_l : bits == 3 ? kvalues_znq3_l : bits == 4 ? kvalues_znq4_l : bits == 5 ? kvalues_znq5_l : bits == 6 ? kvalues_znq6_l : kvalues_znq7_l;
    } else if constexpr (bits == 2) {
        return kvalues_znq2_m;
    } else if constexpr (bits == 3) {
        return kvalues_znq3_m;
    } else {
        return bits == 4 ? kvalues_znq4_m : bits == 5 ? kvalues_znq5_m : bits == 6 ? kvalues_znq6_m : kvalues_znq7_m;
    }
}

template <int group, int selector_bits = group == 4 ? 3 : 4>
static __device__ __forceinline__ int znq_book_cuda(const uint8_t * block, int j) {
    if constexpr (group == 16) {
        return (block[1] >> (4 * (j / 16))) & 15;
    } else if constexpr (group == 8) {
        return ((uint32_t(block[1]) | (uint32_t(block[2]) << 8)) >> (4 * (j / 8))) & 15;
    } else if constexpr (selector_bits == 4) {
        return (block[1 + j/8] >> (4*((j/4) % 2))) & 15;
    } else {
        // The scale and eight three-bit selectors occupy four bytes.
        uint32_t header;
        memcpy(&header, block, sizeof(header));

        return (header >> (8 + 3 * (j / 4))) & 7;
    }
}

template <int bits, int group = 16, int selector_bits = group == 4 ? 3 : 4>
static __device__ __forceinline__ int znq_value_cuda(const uint8_t * block, int j) {
    const int offset = bits * j;
    const int shift = offset % 8;
    unsigned code = block[znq_header_cuda<bits, group, selector_bits>() + offset / 8] >> shift;
    if constexpr (bits == 3 || bits >= 5) {
        if (shift + bits > 8) {
            code |= unsigned(block[znq_header_cuda<bits, group, selector_bits>() + 1 + offset / 8]) << (8 - shift);
        }
    }

    code &= (1u << bits) - 1;
    const int book = znq_book_cuda<group, selector_bits>(block, j);
    if constexpr (bits == 2) {
        return znq_values_cuda<bits, group, selector_bits>()[book * 4 + code];
    } else if constexpr (bits == 3) {
        return znq_values_cuda<bits, group, selector_bits>()[book * 8 + code];
    } else {
        return znq_values_cuda<bits, group, selector_bits>()[book * (1 << bits) + code];
    }
}

template <int bits, bool reuse_book = false, int group = 16, int selector_bits = group == 4 ? 3 : 4>
static __device__ __forceinline__ int znq_pack4_cuda(
        const uint8_t * block, int j, const int8_t * table_lds = nullptr) {
    uint32_t codes;
    if constexpr (bits == 1) {
        // Four-aligned indices select one nibble of a one-bit payload byte.
        codes = block[znq_header_cuda<bits, group, selector_bits>() + j/8] >> (j % 8);
    } else if constexpr (bits == 2) {
        // Callers pass four-aligned indices, so one quad fits in one payload byte.
        codes = block[znq_header_cuda<bits, group, selector_bits>() + j / 4];
    } else if constexpr (bits == 3) {
        const int offset = 3 * j;
        codes = (uint32_t(block[znq_header_cuda<bits, group, selector_bits>() + offset / 8]) | (uint32_t(block[znq_header_cuda<bits, group, selector_bits>() + 1 + offset / 8]) << 8)) >> (offset % 8);
    } else if constexpr (bits >= 5) {
        const int offset = bits * j;
#if defined(GGML_USE_HIP)
        // Keep the final word inside the payload, including an unpadded last block.
        const int last_word = 4*bits - int(sizeof(codes));
        const int word_offset = offset/8 < last_word ? offset/8 : last_word;
        memcpy(&codes, block + znq_header_cuda<bits, group, selector_bits>() + word_offset, sizeof(codes));
        codes >>= offset - 8*word_offset;
#else
        const uint8_t * qs = block + znq_header_cuda<bits, group, selector_bits>() + offset / 8;
        codes = uint32_t(qs[0]) | (uint32_t(qs[1]) << 8) | (uint32_t(qs[2]) << 16);
        if constexpr (bits == 7) {
            codes |= uint32_t(qs[3]) << 24;
        }
        codes >>= offset % 8;
#endif
    } else {
        codes = uint32_t(block[znq_header_cuda<bits, group, selector_bits>() + j / 2]) | (uint32_t(block[znq_header_cuda<bits, group, selector_bits>() + 1 + j / 2]) << 8);
    }

    const int book = znq_book_cuda<group, selector_bits>(block, j);

#if defined(GGML_USE_HIP)
    // Loading a whole book pays off when one lane reuses it across several quads.
    // MMQ's single-quad lanes keep direct lookups for books larger than four bytes.
    if constexpr (bits <= 2 || (reuse_book && bits < 6 && (bits != 5 || group != 4))) {
        uint32_t indices = 0;
        if constexpr (bits == 4) {
            // Selectors 0, 4, 1, 5 put the four nibble codes in separate bytes.
            indices = ggml_hip_perm(codes >> 4, codes, 0x05010400) & 0x0f0f0f0f;
        } else if constexpr (bits == 5) {
            indices = (codes & 0x000003ff) | ((codes & 0x000ffc00) << 6);
            indices = (indices & 0x001f001f) | ((indices & 0x03e003e0) << 3);
        } else if constexpr (bits == 3) {
            // Spread four 3-bit codes into separate byte selectors.
            indices = (codes | (codes << 10)) & 0x003f003f;
            indices = (indices | (indices << 5)) & 0x07070707;
        } else if constexpr (bits == 2) {
            indices = (codes | (codes << 12)) & 0x000f000f;
            indices = (indices | (indices << 6)) & 0x03030303;
        } else {
            // Spread the payload nibble into the low bit of each byte.
            indices = ((codes & 0x0f) * 0x00204081u) & 0x01010101;
        }

        if constexpr (bits == 1) {
            if constexpr (selector_bits == 3) {
                // The complete 16-byte table fits in four constant registers.
                const int8_t * table = znq_values_cuda<bits, group, selector_bits>();
                uint32_t words[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    memcpy(&words[i], table + 4*i, sizeof(words[i]));
                }
                const uint32_t all_indices = indices | (book * 0x02020202u);
                const uint32_t in_octet = all_indices & 0x07070707;
                const uint32_t lo = ggml_hip_perm(words[1], words[0], in_octet);
                const uint32_t hi = ggml_hip_perm(words[3], words[2], in_octet);
                return ggml_hip_perm(hi, lo, 0x03020100 | ((all_indices & 0x08080808) >> 1));
            } else {
                // Load only the two selected bytes, including the unpadded final book.
                uint16_t values;
                memcpy(&values, znq_values_cuda<bits, group, selector_bits>() + 2*book, sizeof(values));
                return ggml_hip_perm(0, uint32_t(values), indices);
            }
        } else if constexpr (bits == 2) {
            const uint32_t * table = (const uint32_t *) (znq_values_cuda<bits, group, selector_bits>() + 4 * book);

            return ggml_hip_perm(0, table[0], indices);
        } else if constexpr (bits == 3) {
            const uint32_t * table = (const uint32_t *) (znq_values_cuda<bits, group, selector_bits>() + 8 * book);

            return ggml_hip_perm(table[1], table[0], indices);
        } else if constexpr (bits == 5) {
            const uint32_t * table = (const uint32_t *) (znq_values_cuda<bits, group, selector_bits>() + 32 * book);
            const uint32_t select = 0x03020100 | ((indices & 0x08080808) >> 1);
            const uint32_t lo0 = ggml_hip_perm(table[1], table[0], indices & 0x07070707);
            const uint32_t lo1 = ggml_hip_perm(table[3], table[2], indices & 0x07070707);
            const uint32_t hi0 = ggml_hip_perm(table[5], table[4], indices & 0x07070707);
            const uint32_t hi1 = ggml_hip_perm(table[7], table[6], indices & 0x07070707);
            const uint32_t lo = ggml_hip_perm(lo1, lo0, select);
            const uint32_t hi = ggml_hip_perm(hi1, hi0, select);

            return ggml_hip_perm(hi, lo, 0x03020100 | ((indices & 0x10101010) >> 2));
        } else {
            const uint32_t * table = (const uint32_t *) (znq_values_cuda<bits, group, selector_bits>() + 16 * book);
            const uint32_t lo = ggml_hip_perm(table[1], table[0], indices & 0x07070707);
            const uint32_t hi = ggml_hip_perm(table[3], table[2], indices & 0x07070707);

            return ggml_hip_perm(hi, lo, 0x03020100 | ((indices & 0x08080808) >> 1));
        }
    }
#endif
    uint32_t packed = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int code = (codes >> (bits * k)) & ((1u << bits) - 1);
        if constexpr (bits == 2) {
            packed |= uint32_t(uint8_t(znq_values_cuda<bits, group, selector_bits>()[book * 4 + code])) << (8 * k);
        } else if constexpr (bits == 3) {
            packed |= uint32_t(uint8_t(znq_values_cuda<bits, group, selector_bits>()[book * 8 + code])) << (8 * k);
        } else if (table_lds) {
            packed |= uint32_t(uint8_t(table_lds[book * (1 << bits) + code])) << (8 * k);
        } else {
            packed |= uint32_t(uint8_t(znq_values_cuda<bits, group, selector_bits>()[book * (1 << bits) + code])) << (8 * k);
        }
    }

    return int(packed);
}

template <ggml_type type>
static __device__ __forceinline__ void znq_load_table_lds_cuda(int8_t * dst_lds, int tid, int nthreads) {
    constexpr int bits = znq_bits_cuda(type);
    constexpr int group = znq_group_cuda(type);
    constexpr int selector_bits = znq_selector_bits_cuda(type);
    constexpr int nwords = ((1 << selector_bits) << bits) / int(sizeof(uint32_t));
    const uint32_t * src = (const uint32_t *) znq_values_cuda<bits, group, selector_bits>();
    uint32_t * dst = (uint32_t *) dst_lds;
    for (int i = tid; i < nwords; i += nthreads) {
        dst[i] = src[i];
    }
}

template <int group, int selector_bits>
static __device__ __forceinline__ uint32_t znq6_load_books_cuda(const uint8_t * block) {
    if constexpr (group == 16) {
        return block[1];
    } else if constexpr (group == 8) {
        return uint32_t(block[1]) | (uint32_t(block[2]) << 8);
    } else if constexpr (selector_bits == 4) {
        uint32_t books;
        memcpy(&books, block + 1, sizeof(books));
        return books;
    } else {
        uint32_t hdr;
        memcpy(&hdr, block, sizeof(hdr));
        return hdr >> 8;
    }
}

template <int group, int selector_bits>
static __device__ __forceinline__ int znq6_select_book_cuda(uint32_t books, int q) {
    if constexpr (group == 16) {
        return (books >> (4 * (q >> 2))) & 15;
    } else if constexpr (group == 8) {
        return (books >> (4 * (q >> 1))) & 15;
    } else if constexpr (selector_bits == 4) {
        return (books >> (4 * q)) & 15;
    } else {
        return (books >> (3 * q)) & 7;
    }
}

template <int group, int selector_bits>
static __device__ __forceinline__ int znq6_pack4_codes_cuda(
        uint32_t codes, int book, const int8_t * table_lds) {
    uint32_t packed = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int code = (codes >> (6 * k)) & 63;
        if (table_lds) {
            packed |= uint32_t(uint8_t(table_lds[(book << 6) + code])) << (8 * k);
        } else {
            packed |= uint32_t(uint8_t(znq_values_cuda<6, group, selector_bits>()[(book << 6) + code])) << (8 * k);
        }
    }
    return int(packed);
}

template <ggml_type type>
static __device__ __forceinline__ void znq_load_half_table_lds_cuda(half * dst_lds, int tid, int nthreads) {
    constexpr int bits = znq_bits_cuda(type);
    constexpr int group = znq_group_cuda(type);
    constexpr int selector_bits = znq_selector_bits_cuda(type);
    constexpr int nentries = (1 << selector_bits) << bits;
    const int8_t * src = znq_values_cuda<bits, group, selector_bits>();
    for (int i = tid; i < nentries; i += nthreads) {
        dst_lds[i] = __int2half_rn(int(src[i]));
    }
}

static __device__ __forceinline__ void znq6_decode_quad_h2_cuda(
        uint32_t codes, int book, const half * table_lds, half2 dh2, half2 & h0, half2 & h1) {
    const half * tbl = table_lds + (book << 6);
    const half v0 = tbl[(codes >>  0) & 63u];
    const half v1 = tbl[(codes >>  6) & 63u];
    const half v2 = tbl[(codes >> 12) & 63u];
    const half v3 = tbl[(codes >> 18) & 63u];
    h0 = __hmul2(dh2, __halves2half2(v0, v1));
    h1 = __hmul2(dh2, __halves2half2(v2, v3));
}

static __device__ __forceinline__ void znq7_decode_quad_h2_cuda(
        uint32_t codes, int book, const half * table_lds, half2 dh2, half2 & h0, half2 & h1) {
    const half * tbl = table_lds + (book << 7);
    const half v0 = tbl[(codes >>  0) & 127u];
    const half v1 = tbl[(codes >>  7) & 127u];
    const half v2 = tbl[(codes >> 14) & 127u];
    const half v3 = tbl[(codes >> 21) & 127u];
    h0 = __hmul2(dh2, __halves2half2(v0, v1));
    h1 = __hmul2(dh2, __halves2half2(v2, v3));
}

// Decode four consecutive 6-bit quads starting at quad index q0 (0 or 4) from 3 uint32 payload words.
template <int group, int selector_bits>
static __device__ __forceinline__ void znq6_decode_4quads_cuda(
        const uint8_t * block, uint32_t books, int q0, const int8_t * table_lds, int (&out)[4]) {
    uint32_t w[3];
    memcpy(w, block + znq_header_cuda<6, group, selector_bits>() + 3 * q0, sizeof(w));
    const uint32_t c0 = w[0];
    const uint32_t c1 = (w[0] >> 24) | (w[1] << 8);
    const uint32_t c2 = (w[1] >> 16) | (w[2] << 16);
    const uint32_t c3 = w[2] >> 8;
    out[0] = znq6_pack4_codes_cuda<group, selector_bits>(c0, znq6_select_book_cuda<group, selector_bits>(books, q0 + 0), table_lds);
    out[1] = znq6_pack4_codes_cuda<group, selector_bits>(c1, znq6_select_book_cuda<group, selector_bits>(books, q0 + 1), table_lds);
    out[2] = znq6_pack4_codes_cuda<group, selector_bits>(c2, znq6_select_book_cuda<group, selector_bits>(books, q0 + 2), table_lds);
    out[3] = znq6_pack4_codes_cuda<group, selector_bits>(c3, znq6_select_book_cuda<group, selector_bits>(books, q0 + 3), table_lds);
}

#if defined(GGML_USE_HIP)
// Decode four consecutive 5-bit quads (one 16-weight group) sharing a single 32-byte codebook.
template <int group, int selector_bits>
static __device__ __forceinline__ void znq5_decode_4quads_g16_cuda(
        const uint8_t * block, int q0, int (&out)[4]) {
    static_assert(group == 16, "znq5_decode_4quads_g16_cuda requires group == 16");
    const uint8_t * src = block + znq_header_cuda<5, group, selector_bits>() + (5 * q0) / 2;
    uint32_t w0, w1;
    uint16_t w2;
    memcpy(&w0, src + 0, sizeof(w0));
    memcpy(&w1, src + 4, sizeof(w1));
    memcpy(&w2, src + 8, sizeof(w2));
    const uint32_t codes[4] = {
        w0 & 0x000fffffu,
        ((w0 >> 20) | (w1 << 12)) & 0x000fffffu,
        (w1 >> 8) & 0x000fffffu,
        (w1 >> 28) | (uint32_t(w2) << 4),
    };
    const int book = znq_book_cuda<group, selector_bits>(block, 4 * q0);
    const uint32_t * table = (const uint32_t *) (znq_values_cuda<5, group, selector_bits>() + 32 * book);
    const uint32_t t0 = table[0], t1 = table[1], t2 = table[2], t3 = table[3];
    const uint32_t t4 = table[4], t5 = table[5], t6 = table[6], t7 = table[7];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint32_t indices = (codes[k] & 0x000003ffu) | ((codes[k] & 0x000ffc00u) << 6);
        indices = (indices & 0x001f001fu) | ((indices & 0x03e003e0u) << 3);
        const uint32_t lo_idx = indices & 0x07070707u;
        const uint32_t select = 0x03020100u | ((indices & 0x08080808u) >> 1);
        const uint32_t lo0 = ggml_hip_perm(t1, t0, lo_idx);
        const uint32_t lo1 = ggml_hip_perm(t3, t2, lo_idx);
        const uint32_t hi0 = ggml_hip_perm(t5, t4, lo_idx);
        const uint32_t hi1 = ggml_hip_perm(t7, t6, lo_idx);
        const uint32_t lo = ggml_hip_perm(lo1, lo0, select);
        const uint32_t hi = ggml_hip_perm(hi1, hi0, select);
        out[k] = int(ggml_hip_perm(hi, lo, 0x03020100u | ((indices & 0x10101010u) >> 2)));
    }
}
#endif // defined(GGML_USE_HIP)

template <int mask>
static __device__ __forceinline__ uint32_t znq_shfl_xor_u32(uint32_t val) {
#if defined(GGML_USE_HIP) && defined(RDNA)
    if constexpr (mask < 16) {
        return __builtin_amdgcn_update_dpp(0, val, 0x160 | mask, 0xf, 0xf, true);
    } else {
        const uint32_t swapped = __builtin_amdgcn_permlanex16(
                val, val, 0x76543210, 0xFEDCBA98, true, false);
        if constexpr (mask == 24) {
            return znq_shfl_xor_u32<8>(swapped);
        }
        return swapped;
    }
#else
    return __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, val, mask, 32);
#endif
}

template <int mask>
static __device__ __forceinline__ float znq_shfl_xor_f32(float val) {
    return __int_as_float(int(znq_shfl_xor_u32<mask>(uint32_t(__float_as_int(val)))));
}

static __device__ __forceinline__ uint8_t znq_fp32_to_ufp8_cuda(float x) {
    if (!(x > 0.0f)) {
        return 0;
    }
    if (x <= 7.5f / 131072.0f) {
        const int sc = int(roundf(x * 131072.0f));
        return uint8_t(sc < 1 ? 1 : (sc > 7 ? 7 : sc));
    }
    const uint32_t u = __float_as_uint(x) + 0x00080000u;
    const int e = int((u >> 23) & 0xffu) - 112;
    if (e >= 32) {
        return 255;
    }
    const int m = int((u >> 20) & 7u);
    return uint8_t((e << 3) | m);
}

static __device__ __forceinline__ void znq7_l_accum_quad_err_cuda(
        const float (&xf)[4],
        const uint4 * nearest_val,
        float (&err)[16], int (&bins)[4]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float nv = xf[j];
        const int b = nv >= 127.5f ? 511 : (nv >= -128.0f ? int(floorf(2.0f * nv)) + 256 : 0);
        bins[j] = b;
        const uint4 pv = nearest_val[b];
        const int8_t q[16] = {
            int8_t(pv.x & 0xffu), int8_t((pv.x >> 8) & 0xffu), int8_t((pv.x >> 16) & 0xffu), int8_t(pv.x >> 24),
            int8_t(pv.y & 0xffu), int8_t((pv.y >> 8) & 0xffu), int8_t((pv.y >> 16) & 0xffu), int8_t(pv.y >> 24),
            int8_t(pv.z & 0xffu), int8_t((pv.z >> 8) & 0xffu), int8_t((pv.z >> 16) & 0xffu), int8_t(pv.z >> 24),
            int8_t(pv.w & 0xffu), int8_t((pv.w >> 8) & 0xffu), int8_t((pv.w >> 16) & 0xffu), int8_t(pv.w >> 24),
        };
#pragma unroll
        for (int book = 0; book < 16; ++book) {
            const float diff = nv - float(q[book]);
            err[book] = fmaf(diff, diff, err[book]);
        }
    }
}

static __device__ __forceinline__ uint32_t znq7_l_encode_quad_cuda(
        const int (&bins)[4], int best_book, const uint4 * nearest_code) {
    const int word_sel   = best_book >> 2;
    const int byte_shift = (best_book & 3) * 8;
    uint32_t packed28 = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint4 pc = nearest_code[bins[j]];
        const uint32_t word = word_sel == 0 ? pc.x : (word_sel == 1 ? pc.y : (word_sel == 2 ? pc.z : pc.w));
        const uint32_t c = (word >> byte_shift) & 127u;
        packed28 |= (c << (7 * j));
    }
    return packed28;
}

static __device__ __forceinline__ void znq7_l_quantize_block_wave32_cuda(
        float4 v, float amax,
        const uint4 * nearest_val, const uint4 * nearest_code,
        uint8_t & best_sc, int & best_book, uint32_t & packed28) {
    const uint8_t sc_mid_u8 = znq_fp32_to_ufp8_cuda(amax * (1.0f / 116.0f));
    if (sc_mid_u8 == 0) {
        best_sc = 0;
        best_book = 0;
        packed28 = 0;
        return;
    }

    const int sub    = threadIdx.x & 7;
    const int sc_mid = int(sc_mid_u8);
    float   min_blk_e = 1e38f;
    uint8_t win_sc    = sc_mid_u8;
    int     win_book  = 0;
    int     win_bins[4] = { 0, 0, 0, 0 };

#pragma unroll
    for (int delta = -1; delta <= 1; ++delta) {
        const int cand_i = sc_mid + delta;
        const uint8_t cand_sc = uint8_t(cand_i < 1 ? 1 : (cand_i > 255 ? 255 : cand_i));
        const float d = znq_scale_cuda(cand_sc);
        const float inv_d = 1.0f / d;
        const float xf[4] = { v.x * inv_d, v.y * inv_d, v.z * inv_d, v.w * inv_d };

        float err[16] = {};
        int cand_bins[4];
        znq7_l_accum_quad_err_cuda(xf, nearest_val, err, cand_bins);

        // Combine adjacent 4-element lanes into each 8-element group (xor 1).
        int cand_book = 0;
        float group_e = err[0] + znq_shfl_xor_f32<1>(err[0]);
#pragma unroll
        for (int book = 1; book < 16; ++book) {
            const float e = err[book] + znq_shfl_xor_f32<1>(err[book]);
            if (e < group_e) {
                group_e   = e;
                cand_book = book;
            }
        }

        // Only even lanes contribute group_e to avoid double-counting each 8-element group.
        float blk_e = ((sub & 1) == 0 ? group_e : 0.0f) * (d * d);
        blk_e += znq_shfl_xor_f32<4>(blk_e);
        blk_e += znq_shfl_xor_f32<2>(blk_e);
        blk_e += znq_shfl_xor_f32<1>(blk_e);

        if (blk_e < min_blk_e) {
            min_blk_e   = blk_e;
            win_sc      = cand_sc;
            win_book    = cand_book;
            win_bins[0] = cand_bins[0];
            win_bins[1] = cand_bins[1];
            win_bins[2] = cand_bins[2];
            win_bins[3] = cand_bins[3];
        }
    }

    best_sc   = win_sc;
    best_book = win_book;
    packed28  = znq7_l_encode_quad_cuda(win_bins, win_book, nearest_code);
}

static __device__ __forceinline__ void znq7_l_pack_block_smem_8lanes(
        int sub, uint8_t sc, int best_book, uint32_t packed28, uint8_t * b_smem) {
    if (sc == 0) {
        best_book = 0;
        packed28  = 0;
    }

    const int g = sub >> 1;
    uint32_t books = ((sub & 1) == 0) ? (uint32_t(best_book) << (4 * g)) : 0u;
    books |= znq_shfl_xor_u32<4>(books);
    books |= znq_shfl_xor_u32<2>(books);
    books |= znq_shfl_xor_u32<1>(books);

    if (sub == 0) {
        b_smem[0] = sc;
        b_smem[1] = uint8_t(books & 0xffu);
        b_smem[2] = uint8_t((books >> 8) & 0xffu);
    }

    const uint32_t p_hi = znq_shfl_xor_u32<1>(packed28);
    if ((sub & 1) == 0) {
        const uint64_t g56 = uint64_t(packed28) | (uint64_t(p_hi) << 28);
        uint8_t * dst = b_smem + 3 + 7 * g;
#pragma unroll
        for (int b = 0; b < 7; ++b) {
            dst[b] = uint8_t((g56 >> (8 * b)) & 0xffu);
        }
    }
}

static __device__ __forceinline__ void quantize_f32_znq7_l_block(
        const float * __restrict__ x, block_znq7_l * __restrict__ y) {
    float amax = 0.0f;
    for (int j = 0; j < QK_ZNQ; ++j) {
        amax = fmaxf(amax, fabsf(x[j]));
    }
    const uint8_t sc_mid_u8 = znq_fp32_to_ufp8_cuda(amax * (1.0f / 116.0f));
    if (sc_mid_u8 == 0) {
        memset(y, 0, sizeof(block_znq7_l));
        return;
    }
    const int sc_mid = int(sc_mid_u8);
    uint8_t win_sc = sc_mid_u8;
    float min_blk_e = 1e38f;
    int win_books[4] = { 0 };
    int win_bins[8][4] = { { 0 } };

    for (int delta = -1; delta <= 1; ++delta) {
        const int cand_i = sc_mid + delta;
        const uint8_t cand_sc = uint8_t(cand_i < 1 ? 1 : (cand_i > 255 ? 255 : cand_i));
        const float d = znq_scale_cuda(cand_sc);
        const float inv_d = 1.0f / d;
        float blk_e = 0.0f;
        int cand_books[4];
        int cand_bins[8][4];
        for (int g = 0; g < 4; ++g) {
            float err[16] = {};
            const float xf0[4] = { x[8 * g + 0] * inv_d, x[8 * g + 1] * inv_d, x[8 * g + 2] * inv_d, x[8 * g + 3] * inv_d };
            const float xf1[4] = { x[8 * g + 4] * inv_d, x[8 * g + 5] * inv_d, x[8 * g + 6] * inv_d, x[8 * g + 7] * inv_d };
            znq7_l_accum_quad_err_cuda(xf0, znq7_l_nearest_val, err, cand_bins[2 * g + 0]);
            znq7_l_accum_quad_err_cuda(xf1, znq7_l_nearest_val, err, cand_bins[2 * g + 1]);
            int best_book = 0;
            float best_e = err[0];
            for (int book = 1; book < 16; ++book) {
                if (err[book] < best_e) {
                    best_e = err[book];
                    best_book = book;
                }
            }
            cand_books[g] = best_book;
            blk_e += best_e;
        }
        blk_e *= (d * d);
        if (blk_e < min_blk_e) {
            min_blk_e = blk_e;
            win_sc = cand_sc;
            memcpy(win_books, cand_books, sizeof(cand_books));
            memcpy(win_bins, cand_bins, sizeof(cand_bins));
        }
    }

    y->d = win_sc;
    y->books[0] = uint8_t(win_books[0] | (win_books[1] << 4));
    y->books[1] = uint8_t(win_books[2] | (win_books[3] << 4));

    for (int g = 0; g < 4; ++g) {
        const uint32_t p0 = znq7_l_encode_quad_cuda(win_bins[2 * g + 0], win_books[g], znq7_l_nearest_code);
        const uint32_t p1 = znq7_l_encode_quad_cuda(win_bins[2 * g + 1], win_books[g], znq7_l_nearest_code);
        const uint64_t g56 = uint64_t(p0) | (uint64_t(p1) << 28);
        for (int b = 0; b < 7; ++b) {
            y->qs[7 * g + b] = uint8_t((g56 >> (8 * b)) & 0xffu);
        }
    }
}
