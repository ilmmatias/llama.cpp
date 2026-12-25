#include "fusion-rtc.h"
#include "graph.cuh"
#include "ggml-fusion.h"
#include "ggml-backend-impl.h"
#ifdef GGML_USE_HIP
#include <hip/hiprtc.h>
#else
#include <cuda.h>
#include <nvrtc.h>
#endif

#include <algorithm>
#include <climits>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

struct ggml_cuda_rtc_binding {
    const unsigned char * inputs[GGML_FUSION_MAX_INPUTS] = {};
    float params[GGML_FUSION_MAX_PARAMS] = {};
    unsigned char * outputs[GGML_FUSION_MAX_OUTPUTS] = {};
    unsigned long long n = 0;
};

static bool rtc_tensor_valid(const ggml_tensor * tensor, int device) {
    const auto * original = tensor;
    const uintptr_t address = reinterpret_cast<uintptr_t>(tensor ? tensor->data : nullptr);
    size_t original_span = 0;
    int depth = 0;
    for (; tensor; tensor = tensor->view_src) {
        if (++depth > 64 || (tensor->type != GGML_TYPE_F32 && tensor->type != GGML_TYPE_F16 && tensor->type != GGML_TYPE_BF16) ||
            !tensor->data || !tensor->buffer ||
            ggml_backend_buffer_get_type(tensor->buffer) != ggml_backend_cuda_buffer_type(device)) {
            return false;
        }

        const size_t element = ggml_type_size(tensor->type);
        size_t span = element;
        uint64_t n = 1;
        for (int d = 0; d < 4; ++d) {
            if (tensor->ne[d] <= 0 || n > uint64_t(INT64_MAX) / uint64_t(tensor->ne[d]) ||
                (tensor->nb[d] % element) != 0 || (tensor->ne[d] > 1 && !tensor->nb[d]) ||
                uint64_t(tensor->ne[d] - 1) > (SIZE_MAX - span) / (tensor->nb[d] ? tensor->nb[d] : 1)) {
                return false;
            }

            n *= uint64_t(tensor->ne[d]);
            span += size_t(tensor->ne[d] - 1) * tensor->nb[d];
        }

        if (n > SIZE_MAX / element) {
            return false;
        }

        const uintptr_t data = reinterpret_cast<uintptr_t>(tensor->data);
        const uintptr_t base = reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(tensor->buffer));
        const size_t size = ggml_backend_buffer_get_size(tensor->buffer);
        if (data % element || base > UINTPTR_MAX - size || data < base ||
            data > UINTPTR_MAX - span || data + span > base + size) {
            return false;
        }

        if (tensor == original) {
            original_span = span;
        } else if (address < data || address > data + span || original_span > data + span - address) {
            return false;
        }
    }

    return depth != 0;
}

static bool rtc_bind(const ggml_cgraph * graph, int device, const ggml_fusion_region & region,
                     const ggml_fusion_program & program, ggml_cuda_rtc_binding & binding) {
    binding = {};

    for (int i = 0; i < region.count; ++i) {
        if (!rtc_tensor_valid(graph->nodes[region.members[i]], device)) {
            return false;
        }
    }

    binding.n = region.n;
    for (int o = 0; o < program.outputs; ++o) {
        const auto * output = region.outputs[o];
        const size_t output_bytes = size_t(ggml_nelements(output)) * ggml_type_size(output->type);
        const uintptr_t output_address = reinterpret_cast<uintptr_t>(output->data);

        for (int j = 0; j < o; ++j) {
            const uintptr_t other_address = reinterpret_cast<uintptr_t>(region.outputs[j]->data);
            const size_t other_bytes = size_t(ggml_nelements(region.outputs[j])) * ggml_type_size(region.outputs[j]->type);
            if (output_address < other_address + other_bytes && other_address < output_address + output_bytes) {
                return false;
            }
        }

        for (int k = 0; k < program.inputs; ++k) {
            const auto * input = region.inputs[k];
            if (!rtc_tensor_valid(input, device)) {
                return false;
            }

            const uintptr_t input_address = reinterpret_cast<uintptr_t>(input->data);
            size_t span = ggml_type_size(input->type);
            for (int d = 0; d < 4; ++d) {
                span += size_t(input->ne[d] - 1) * input->nb[d];
            }

            const bool overlaps = output_address < input_address + span && input_address < output_address + output_bytes;
            const bool scalar_reduction = program.reduction.count > 0 &&
                program.values[program.reduction.values[0]].op != GGML_OP_RMS_NORM &&
                program.values[program.reduction.values[0]].op != GGML_OP_L2_NORM &&
                program.values[program.reduction.values[0]].op != GGML_OP_NORM &&
                !program.values[program.reduction.values[0]].row_scalar;
            if (overlaps && (scalar_reduction || output_address != input_address ||
                             !ggml_are_same_layout(output, input) || program.accesses[k].repeat)) {
                return false;
            }

            if (output_address == input_address) {
                if (program.reduction.count > 1) {
                    const uint8_t d_out = program.stores[o].domain;
                    const uint8_t d_in  = program.accesses[k].domain;
                    if (d_out <= uint8_t(program.reduction.count)) {
                        const int red_val = program.reduction.values[d_out - 1];
                        if (d_in != d_out || program.roots[o] != program.values[red_val].src[0]) {
                            return false;
                        }
                    }
                }
                // Ordinary execution stores this output before later nodes read the aliased input.
                for (int j = program.roots[o] + 1; j < program.count; ++j) {
                    if (program.values[j].src[0] == -1 - k || program.values[j].src[1] == -1 - k) {
                        return false;
                    }
                }
            }

            binding.inputs[k] = static_cast<const unsigned char *>(input->data);
        }

        binding.outputs[o] = static_cast<unsigned char *>(output->data);
    }

    for (int p = 0; p < program.params; ++p) {
        binding.params[p] = region.params[p];
    }

    return true;
}

static std::string rtc_value(int reference) {
    return reference < 0 ? "x" + std::to_string(-1 - reference) : "v" + std::to_string(reference);
}

static std::string rtc_vector_type(ggml_type type) {
    return "vec" + std::to_string(type);
}

static bool rtc_is_norm_op(ggml_op op) {
    return op == GGML_OP_RMS_NORM || op == GGML_OP_L2_NORM || op == GGML_OP_NORM;
}

static bool rtc_has_row_broadcast(const ggml_fusion_program & program) {
    return program.reduction.count == 1 &&
           (program.values[program.reduction.values[0]].op == GGML_OP_SUM_ROWS ||
            program.values[program.reduction.values[0]].op == GGML_OP_MEAN) &&
           program.values[program.reduction.values[0]].row_scalar;
}

static bool rtc_normalizes(const ggml_fusion_program & program) {
    return program.reduction.count > 0 &&
           (rtc_is_norm_op(program.values[program.reduction.values[0]].op) || rtc_has_row_broadcast(program));
}

static bool rtc_is_reduction_value(const ggml_fusion_program & program, int j) {
    for (int r = 0; r < program.reduction.count; ++r) {
        if (program.reduction.values[r] == j) {
            return true;
        }
    }
    return false;
}

static uint32_t rtc_rows_per_block(const ggml_fusion_schedule & schedule) {
    return schedule.kind == GGML_FUSION_SCHEDULE_REDUCE_ROWS || schedule.kind == GGML_FUSION_SCHEDULE_NORMALIZE_ROWS ?
        std::max(schedule.tile, 1U) : 1;
}

static bool rtc_reduction_preferred(const ggml_cgraph * graph, const ggml_fusion_region & region, const ggml_fusion_program & program) {
    if (!rtc_normalizes(program) || program.count != 3 || program.outputs != 1 || program.reduction.value != 0) {
        return false;
    }

    const auto prefix = program.values[1].op;
    const int last = region.members[region.count - 1];
    const auto * output = graph->nodes[last];
    if ((prefix != GGML_OP_MUL && prefix != GGML_OP_SCALE) || output->op != GGML_OP_MUL || last + 1 >= graph->n_nodes) {
        return false;
    }

    // Keep the multiply available for the next row reduction.
    const auto * next = graph->nodes[last + 1];
    return (next->op == GGML_OP_SUM_ROWS || next->op == GGML_OP_MEAN) && next->src[0] == output && !(output->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(graph, last) == 1;
}

static bool rtc_index32(const ggml_fusion_program & program) {
    uint64_t n = 1;

    for (const int64_t extent : program.ne) {
        if (extent <= 0 || uint64_t(extent) > UINT32_MAX / n) {
            return false;
        }

        n *= uint64_t(extent);
    }

    return true;
}

static bool rtc_flat_access(const ggml_fusion_access & access) {
    if (access.repeat) {
        return false;
    }

    uint64_t stride = ggml_type_size(access.type);
    for (int d = 0; d < 4; ++d) {
        if (access.ne[d] > 1 && access.nb[d] != stride) {
            return false;
        }

        stride *= uint64_t(access.ne[d]);
    }

    return true;
}

static void rtc_row_coordinates(std::string & source, const ggml_fusion_program & program) {
    if (!program.indexed || program.reduction.axes != 1) {
        return;
    }

    int last = 3;
    while (last > 0 && program.ne[last] == 1) {
        --last;
    }

    if (last == 0) {
        return;
    }

    const bool narrow = rtc_index32(program);
    const char * type = narrow ? "unsigned int" : "unsigned long long";
    const char * suffix = narrow ? "U" : "ULL";
    source += "    " + std::string(type) + " row_index = " + (narrow ? "(unsigned int)row" : "row") + ";\n";

    for (int d = 1; d <= last; ++d) {
        if (program.ne[d] > 1) {
            source += "    " + std::string(type) + " r" + std::to_string(d) + " = row_index";
            if (d < last) {
                source += " % " + std::to_string(program.ne[d]) + suffix;
            }
            source += ";\n";

            if (d < last) {
                source += "    row_index /= " + std::to_string(program.ne[d]) + suffix + ";\n";
            }
        }
    }
}

static const char * rtc_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
            return "float";
        case GGML_TYPE_F16:
#ifdef GGML_USE_HIP
            return "_Float16";
#else
            return "rtc_f16";
#endif
        case GGML_TYPE_BF16:
#ifdef GGML_USE_HIP
            return "__bf16";
#else
            return "rtc_bf16";
#endif
        default:
            GGML_ABORT("unsupported RTC type");
    }
}

static std::string rtc_preamble() {
#ifdef GGML_USE_HIP
    return "";
#else
    return
        "struct alignas(2) rtc_f16 {\n"
        "    unsigned short bits;\n"
        "    __device__ __forceinline__ rtc_f16() = default;\n"
        "    __device__ __forceinline__ rtc_f16(float f) {\n"
        "        unsigned short h;\n"
        "        asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(h) : \"f\"(f));\n"
        "        bits = h;\n"
        "    }\n"
        "    __device__ __forceinline__ operator float() const {\n"
        "        float f;\n"
        "        asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(f) : \"h\"(bits));\n"
        "        return f;\n"
        "    }\n"
        "};\n"
        "struct alignas(2) rtc_bf16 {\n"
        "    unsigned short bits;\n"
        "    __device__ __forceinline__ rtc_bf16() = default;\n"
        "    __device__ __forceinline__ rtc_bf16(float f) {\n"
        "        unsigned int u = __float_as_uint(f);\n"
        "        if ((u & 0x7fffffffu) > 0x7f800000u) {\n"
        "            bits = (unsigned short)((u >> 16) | 0x0040u);\n"
        "        } else {\n"
        "            u += 0x7fffu + ((u >> 16) & 1u);\n"
        "            bits = (unsigned short)(u >> 16);\n"
        "        }\n"
        "    }\n"
        "    __device__ __forceinline__ operator float() const {\n"
        "        return __uint_as_float(((unsigned int)bits) << 16);\n"
        "    }\n"
        "};\n"
        "template <typename T, int N>\n"
        "struct alignas(alignof(T)) rtc_vec {\n"
        "    T v[N];\n"
        "    __device__ __forceinline__ T & operator[](int i) { return v[i]; }\n"
        "    __device__ __forceinline__ const T & operator[](int i) const { return v[i]; }\n"
        "};\n";
#endif
}

static void rtc_instructions(std::string & source, const ggml_fusion_program & program, uint8_t domain, bool only_row_scalar = false) {
    for (int j = 0; j < program.count; ++j) {
        const auto & instruction = program.values[j];
        if (instruction.domain != domain || rtc_is_reduction_value(program, j) ||
            instruction.row_scalar != only_row_scalar) {
            continue;
        }

        const auto a = rtc_value(instruction.src[0]);
        const auto b = rtc_value(instruction.src[1]);
        std::string expression;
        switch (instruction.op) {
            case GGML_OP_CONT:
            case GGML_OP_RESHAPE:
                expression = a;
                break;
            case GGML_OP_ADD:
                expression = a + " + " + b;
                break;
            case GGML_OP_SUB:
                expression = a + " - " + b;
                break;
            case GGML_OP_MUL:
                expression = a + " * " + b;
                break;
            case GGML_OP_DIV:
                expression = a + " / " + b;
                break;
            case GGML_OP_SQR:
                expression = a + " * " + a;
                break;
            case GGML_OP_SQRT:
                expression = "sqrtf(" + a + ")";
                break;
            case GGML_OP_LOG:
                expression = "logf(" + a + ")";
                break;
            case GGML_OP_SIN:
                expression = "sinf(" + a + ")";
                break;
            case GGML_OP_COS:
                expression = "cosf(" + a + ")";
                break;
            case GGML_OP_LEAKY_RELU:
                expression = "(" + a + " > 0.0f ? " + a + " : p" + std::to_string(instruction.param) + " * " + a + ")";
                break;
            case GGML_OP_GLU:
                switch (instruction.glu) {
                    case GGML_GLU_OP_REGLU:
                        expression = "fmaxf(" + a + ", 0.0f) * " + b;
                        break;
                    case GGML_GLU_OP_GEGLU:
                        expression = "(0.5f * " + a + " * (1.0f + tanhf(0.79788456080286535587989211986876f * " + a + " * (1.0f + 0.044715f * " + a + " * " + a + ")))) * " + b;
                        break;
                    case GGML_GLU_OP_SWIGLU:
                        expression = "(" + a + " / (1.0f + expf(-" + a + "))) * " + b;
                        break;
                    case GGML_GLU_OP_GEGLU_ERF:
                        expression = "(" + a + " < -5.5f ? 0.5f * " + a + " * erfcf(-" + a + " * 0.70710678118654752440084436210484f) : 0.5f * " + a + " * (1.0f + erff(" + a + " * 0.70710678118654752440084436210484f))) * " + b;
                        break;
                    case GGML_GLU_OP_GEGLU_QUICK:
                        expression = "(" + a + " / (1.0f + expf(-1.702f * " + a + "))) * " + b;
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI: {
                        const std::string al = "p" + std::to_string(instruction.param);
                        const std::string lm = "p" + std::to_string(instruction.param + 1);
                        const std::string g  = "fminf(" + a + ", " + lm + ")";
                        const std::string u  = "fmaxf(fminf(" + b + ", " + lm + "), -" + lm + ")";
                        expression = "(" + g + " / (1.0f + expf(-" + g + " * " + al + ")) * (1.0f + " + u + "))";
                        break;
                    }
                    case GGML_GLU_OP_SWIGLU_CLAMP: {
                        const std::string lm = "p" + std::to_string(instruction.param);
                        const std::string g  = "fminf(" + a + ", " + lm + ")";
                        const std::string u  = "fmaxf(fminf(" + b + ", " + lm + "), -" + lm + ")";
                        expression = "(" + g + " / (1.0f + expf(-" + g + ")) * " + u + ")";
                        break;
                    }
                    default:
                        GGML_ABORT("unsupported RTC GLU");
                }
                break;
            case GGML_OP_CLAMP: {
                const std::string lower = "p" + std::to_string(instruction.param);
                const std::string upper = "p" + std::to_string(instruction.param + 1);
                const std::string cast = instruction.type == GGML_TYPE_F16 ? ("(float)(" + std::string(rtc_type(GGML_TYPE_F16)) + ")") : "";
                expression = "fminf(fmaxf(" + a + ", " + cast + lower + "), " + cast + upper + ")";
                break;
            }
            case GGML_OP_SCALE:
                expression = "fmaf(p" + std::to_string(instruction.param) + ", " + a + ", p" + std::to_string(instruction.param + 1) + ")";
                break;
            case GGML_OP_UNARY:
                switch (instruction.unary) {
                    case GGML_UNARY_OP_NEG:
                        expression = "-" + a;
                        break;
                    case GGML_UNARY_OP_RELU:
                        expression = "fmaxf(" + a + ", 0.0f)";
                        break;
                    case GGML_UNARY_OP_SILU:
                        expression = a + " / (1.0f + expf(-" + a + "))";
                        break;
                    case GGML_UNARY_OP_SIGMOID:
                        expression = "1.0f / (1.0f + expf(-" + a + "))";
                        break;
                    case GGML_UNARY_OP_SOFTPLUS:
                        expression = "(" + a + " > 20.0f ? " + a + " : logf(1.0f + expf(" + a + ")))";
                        break;
                    case GGML_UNARY_OP_ABS:
                        expression = "fabsf(" + a + ")";
                        break;
                    case GGML_UNARY_OP_SGN:
                        expression = "(" + a + " > 0.0f ? 1.0f : (" + a + " < 0.0f ? -1.0f : 0.0f))";
                        break;
                    case GGML_UNARY_OP_STEP:
                        expression = "(" + a + " > 0.0f ? 1.0f : 0.0f)";
                        break;
                    case GGML_UNARY_OP_EXP:
                        expression = "expf(" + a + ")";
                        break;
                    case GGML_UNARY_OP_EXPM1:
                        expression = "expm1f(" + a + ")";
                        break;
                    case GGML_UNARY_OP_ELU:
                        expression = "(" + a + " > 0.0f ? " + a + " : expm1f(" + a + "))";
                        break;
                    case GGML_UNARY_OP_HARDSWISH:
                        expression = "(" + a + " * fminf(1.0f, fmaxf(0.0f, (" + a + " + 3.0f) / 6.0f)))";
                        break;
                    case GGML_UNARY_OP_HARDSIGMOID:
                        expression = "fminf(1.0f, fmaxf(0.0f, (" + a + " + 3.0f) / 6.0f))";
                        break;
                    case GGML_UNARY_OP_TANH:
                        expression = "tanhf(" + a + ")";
                        break;
                    case GGML_UNARY_OP_GELU:
                        expression = "0.5f * " + a + " * (1.0f + tanhf(0.79788456080286535587989211986876f * " + a + " * (1.0f + 0.044715f * " + a + " * " + a + ")))";
                        break;
                    case GGML_UNARY_OP_GELU_ERF:
                        expression = "(" + a + " < -5.5f ? 0.5f * " + a + " * erfcf(-" + a + " * 0.70710678118654752440084436210484f) : 0.5f * " + a + " * (1.0f + erff(" + a + " * 0.70710678118654752440084436210484f)))";
                        break;
                    case GGML_UNARY_OP_GELU_QUICK:
                        expression = a + " / (1.0f + expf(-1.702f * " + a + "))";
                        break;
                    default:
                        GGML_ABORT("unsupported RTC unary");
                }
                break;
            default:
                GGML_ABORT("unsupported RTC operation");
        }

        if (instruction.type != GGML_TYPE_F32) {
            expression = "(float)(" + std::string(rtc_type(instruction.type)) + ")(" + expression + ")";
        }

        source += "        float v" + std::to_string(j) + " = " + expression + ";\n";
    }
}

static bool rtc_parameter_domain(const ggml_fusion_program & program, int slot, uint8_t domain) {
    for (int i = 0; i < program.count; ++i) {
        const auto & value = program.values[i];
        const int params = (rtc_is_norm_op(value.op) || value.op == GGML_OP_LEAKY_RELU ||
                            (value.op == GGML_OP_GLU && value.glu == GGML_GLU_OP_SWIGLU_CLAMP)) ? 1 : 2;
        if (value.domain == domain && value.param >= 0 && slot >= value.param && slot < value.param + params) {
            return true;
        }
    }

    return false;
}

static std::string rtc_reduce_signature(const ggml_fusion_program & program, const char * name, int stage) {
    std::string source = "extern \"C\" __global__ void " + std::string(name) + "(";

    if (stage == 1) {
        source += "float * partial";
    } else {
        for (int k = 0; k < program.outputs; ++k) {
            source += (k ? ", " : "") + std::string(rtc_type(program.stores[k].type)) + " * out" + std::to_string(k);
        }
    }

    for (int k = 0; k < program.inputs; ++k) {
        if (!stage || program.accesses[k].domain == stage) {
            source += ", const unsigned char * in" + std::to_string(k);
        }
    }

    if (stage == 2) {
        source += ", const float * partial, unsigned long long parts, unsigned long long columns";
    } else if (stage == 1) {
        source += program.reduction.axes == 1 ? ", unsigned long long columns" : ", unsigned long long n";
    } else {
        source += ", unsigned long long rows, unsigned long long columns";
    }

    for (int k = 0; k < program.params; ++k) {
        if (!stage || rtc_parameter_domain(program, k, stage)) {
            source += ", float p" + std::to_string(k);
        }
    }

    return source + ") {\n";
}

static uint32_t rtc_normalization_width(const ggml_fusion_program & program, const ggml_fusion_schedule & schedule) {
    uint32_t width = 4;
    while (width > 1 && uint64_t(width) * schedule.threads > uint64_t(program.ne[0])) {
        width /= 2;
    }

    for (int k = 0; k < program.inputs; ++k) {
        const auto & access = program.accesses[k];
        if (rtc_flat_access(access) || access.ne[0] == 1) {
            continue;
        }

        if (access.nb[0] != ggml_type_size(access.type)) {
            return 1;
        }

        if (access.repeat & 1) {
            while (access.ne[0] % width) {
                width /= 2;
            }
        }
    }

    return width;
}

static void rtc_reduce_loads(std::string & source, const ggml_fusion_program & program, uint8_t domain, uint32_t width = 1) {
    const bool narrow = rtc_index32(program);
    const char * suffix = narrow ? "U" : "ULL";
    const char * index = narrow ? "(unsigned int)i" : "i";

    for (int k = 0; k < program.inputs; ++k) {
        const auto & access = program.accesses[k];
        if (access.domain != domain) {
            continue;
        }

        const size_t elem_bytes = ggml_type_size(access.type);
        std::string offset = "i * " + std::to_string(elem_bytes) + "ULL";
        if (program.indexed && !rtc_flat_access(access)) {
            offset = "0ULL";
            uint64_t divisor = 1;
            for (int d = 0; d < 4; ++d) {
                const uint64_t extent = domain == 2 && !rtc_normalizes(program) && (program.reduction.axes & (1 << d)) ? 1 : program.ne[d];
                if (access.ne[d] > 1) {
                    std::string coordinate;
                    if (program.reduction.axes == 1) {
                        coordinate = d == 0 ? "column" : "r" + std::to_string(d);
                    } else {
                        coordinate = "((" + std::string(index) + " / " + std::to_string(divisor) + suffix + ") % " + std::to_string(extent) + suffix + ")";
                    }

                    if (access.repeat & (1 << d)) {
                        coordinate = "(" + coordinate + " % " + std::to_string(access.ne[d]) + suffix + ")";
                    }

                    offset += " + " + coordinate + " * " + std::to_string(access.nb[d]) + "ULL";
                }

                divisor *= extent;
            }
        }

        const bool broadcast = width > 1 && !rtc_flat_access(access) && access.ne[0] == 1;
        const std::string scalar_type = rtc_type(access.type);
        if (width == 1 || broadcast) {
            const std::string name = width == 1 ? "x" : "a";
            const std::string load_expr = "*(const " + scalar_type + " *)(in" + std::to_string(k) + " + " + offset + ")";
            source += "        float " + name + std::to_string(k) + " = " + (access.type == GGML_TYPE_F32 ? load_expr : "(float)(" + load_expr + ")") + ";\n";
        } else {
            const std::string vtype = rtc_vector_type(access.type);
            source += "        " + vtype + " a" + std::to_string(k) + " = *(const " + vtype + " *)(in" + std::to_string(k) + " + " + offset + ");\n";
        }
    }
}

static std::string rtc_emit_reduction(const ggml_fusion_program & program, const ggml_fusion_schedule & schedule) {
    const auto & reduction = program.values[program.reduction.value];
    const std::string wave = std::to_string(schedule.wave);
    const bool wave_only = schedule.threads <= schedule.wave;
    const uint32_t row_tile = rtc_rows_per_block(schedule);
    const std::string tile = std::to_string(row_tile);
    const std::string row_guard = row_tile > 1 ? "row < rows && " : "";
    std::string source = rtc_preamble() +
        "__device__ float rtc_wave_sum(float value) {\n"
#ifdef GGML_USE_HIP
        "    union { float f; unsigned int u; } bits;\n"
        "    unsigned int lane = threadIdx.x % " + wave + ";\n"
        "    for (unsigned int offset = " + wave + " / 2; offset; offset /= 2) {\n"
        "        bits.f = value;\n"
        "        unsigned int other = __builtin_amdgcn_ds_bpermute((lane + offset) * 4, bits.u);\n"
        "        bits.u = other;\n"
        "        if (lane + offset < " + wave + ") value += bits.f;\n"
        "    }\n"
#else
        "    for (unsigned int offset = " + wave + " / 2; offset; offset /= 2) {\n"
        "        value += __shfl_down_sync(0xffffffffu, value, offset);\n"
        "    }\n"
#endif
        "    return value;\n"
        "}\n"
        "__device__ float rtc_block_sum(float value, float * shared) {\n"
        "    value = rtc_wave_sum(value);\n"
        "    unsigned int lane = threadIdx.x % " + wave + ";\n"
        "    unsigned int wave = threadIdx.x / " + wave + ";\n"
        "    if (lane == 0) shared[wave] = value;\n"
        "    __syncthreads();\n"
        "    value = threadIdx.x < blockDim.x / " + wave + " ? shared[lane] : 0.0f;\n"
        "    if (wave == 0) value = rtc_wave_sum(value);\n"
        "    return value;\n"
        "}\n";

    const bool two_stage = schedule.stages == 2;
    const bool split_rows = two_stage && program.reduction.axes == 1;
    const char * kernel_name = rtc_normalizes(program) ? "ggml_fused_normalize_rows" : two_stage ? "ggml_fused_reduce_partial" : "ggml_fused_reduce_rows";

    source += rtc_reduce_signature(program, kernel_name, two_stage ? 1 : 0);
    const uint32_t vector_width = rtc_normalizes(program) ? rtc_normalization_width(program, schedule) : 1;
    if (vector_width > 1) {
        for (ggml_type t : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
            bool used = (t == GGML_TYPE_F32);
            for (int k = 0; !used && k < program.inputs; ++k) {
                used |= program.accesses[k].type == t;
            }
            for (int k = 0; !used && k < program.outputs; ++k) {
                used |= program.stores[k].type == t;
            }
            if (!used) {
                continue;
            }
#ifdef GGML_USE_HIP
            source += "    typedef " + std::string(rtc_type(t)) + " " + rtc_vector_type(t) + " __attribute__((ext_vector_type(" +
                std::to_string(vector_width) + "), aligned(" + std::to_string(ggml_type_size(t)) + "), may_alias));\n";
#else
            source += "    typedef rtc_vec<" + std::string(rtc_type(t)) + ", " + std::to_string(vector_width) + "> " + rtc_vector_type(t) + ";\n";
#endif
        }
    }
    if (!wave_only) {
        source += "    __shared__ float row_shared[8 * " + tile + "];\n"
                  "    float * shared = row_shared + threadIdx.y * 8;\n";
    }
    if (two_stage) {
        if (split_rows) {
            source += "    unsigned long long parts = (columns - 1) / " + std::to_string(schedule.tile) + "ULL + 1;\n"
                      "    unsigned long long row = blockIdx.y;\n"
                      "    unsigned long long begin = row * columns;\n"
                      "    unsigned long long first_column = (unsigned long long)blockIdx.x * " + std::to_string(schedule.tile) + "ULL;\n"
                      "    unsigned long long end_column = columns - first_column < " + std::to_string(schedule.tile) + "ULL ? columns : first_column + " + std::to_string(schedule.tile) + "ULL;\n";
            rtc_row_coordinates(source, program);
        } else {
            source += "    unsigned long long begin = (unsigned long long)blockIdx.x * " + std::to_string(schedule.tile) + "ULL;\n"
                      "    unsigned long long columns = n - begin < " + std::to_string(schedule.tile) + "ULL ? n - begin : " + std::to_string(schedule.tile) + "ULL;\n";
        }
    } else {
        source += "    for (unsigned long long base_row = (unsigned long long)blockIdx.x * " + tile + "; base_row < rows; base_row += (unsigned long long)gridDim.x * " + tile + ") {\n"
                  "    unsigned long long row = base_row + threadIdx.y;\n"
                  "    unsigned long long begin = row * columns;\n";
        rtc_row_coordinates(source, program);
    }

    if (rtc_normalizes(program)) {
        const int K = program.reduction.count;
        bool any_layernorm = false;
        for (int r = 0; r < K; ++r) {
            any_layernorm |= program.values[program.reduction.values[r]].op == GGML_OP_NORM;
        }

        if (!wave_only && any_layernorm) {
            source += "    __shared__ float row_shared_mean[8 * " + tile + "];\n"
                      "    float * shared_mean = row_shared_mean + threadIdx.y * 8;\n";
        }

        // Detect live-out outputs that directly cache the input of reduction r (r >= 1),
        // allowing subsequent passes to read out{o}[i] (L1-hot) instead of recomputing earlier stages.
        int cached_out[GGML_FUSION_MAX_REDUCTIONS];
        for (int r = 0; r < K; ++r) {
            cached_out[r] = -1;
        }
        for (int r = 1; r < K; ++r) {
            const int red_val = program.reduction.values[r];
            const int red_src = program.values[red_val].src[0];
            if (red_src < 0) {
                continue;
            }
            int found_out = -1;
            for (int o = 0; o < program.outputs; ++o) {
                if (program.roots[o] == red_src && program.stores[o].domain == uint8_t(r + 1) &&
                    program.stores[o].type == GGML_TYPE_F32) {
                    found_out = o;
                    break;
                }
            }
            if (found_out < 0) {
                continue;
            }
            bool clean = true;
            for (int j = 0; j < program.count && clean; ++j) {
                if (j == red_val || program.values[j].domain <= uint8_t(r + 1)) {
                    continue;
                }
                const auto & val = program.values[j];
                const int nsrc = (val.op == GGML_OP_ADD || val.op == GGML_OP_SUB || val.op == GGML_OP_MUL || val.op == GGML_OP_DIV || val.op == GGML_OP_GLU) ? 2 : 1;
                for (int s = 0; s < nsrc; ++s) {
                    if (val.src[s] >= 0 && program.values[val.src[s]].domain <= uint8_t(r + 1)) {
                        clean = false;
                    }
                }
            }
            if (clean) {
                cached_out[r] = found_out;
            }
        }

        auto emit_apply_norm = [&](int r) {
            const int red_val = program.reduction.values[r];
            const auto & rv = program.values[red_val];
            if (rv.row_scalar) {
                return;
            }
            const std::string in_expr = rtc_value(rv.src[0]);
            if (rv.op == GGML_OP_NORM) {
                source += "        float v" + std::to_string(red_val) + " = (" + in_expr + " - mean_" + std::to_string(r) + ") * inv_" + std::to_string(r) + ";\n";
            } else {
                source += "        float v" + std::to_string(red_val) + " = " + in_expr + " * inv_" + std::to_string(r) + ";\n";
            }
        };

        auto emit_broadcast_scalar = [&](const std::string & var, const std::string & expr, const std::string & sh_ptr) {
            if (wave_only) {
#ifdef GGML_USE_HIP
                source += "    { union { float f; unsigned int u; } tmp; tmp.f = threadIdx.x == 0 ? (" + expr + ") : 0.0f; "
                          "tmp.u = __builtin_amdgcn_ds_bpermute(0, tmp.u); " + var + " = tmp.f; }\n";
#else
                source += "    { float tmp = threadIdx.x == 0 ? (" + expr + ") : 0.0f; " + var + " = __shfl_sync(0xffffffffu, tmp, 0); }\n";
#endif
            } else {
                source += "    if (threadIdx.x == 0) " + sh_ptr + "[0] = (" + expr + ");\n"
                          "    __syncthreads();\n"
                          "    " + var + " = " + sh_ptr + "[0];\n"
                          "    __syncthreads();\n";
            }
        };

        // Passes 0 .. K-1: compute each reduction stage's statistics (and store intermediate live-out outputs).
        for (int r = 0; r < K; ++r) {
            const int red_val = program.reduction.values[r];
            const auto & rv = program.values[red_val];
            const bool is_ln = rv.op == GGML_OP_NORM;
            const bool is_l2 = rv.op == GGML_OP_L2_NORM;
            const bool is_sum_bcast = rv.row_scalar;
            const std::string red_in = rtc_value(rv.src[0]);
            const std::string eps_s = rv.param >= 0 ? ("p" + std::to_string(rv.param)) : "";

            int start_stage = 0;
            for (int c = r - 1; c >= 1; --c) {
                if (cached_out[c] >= 0) {
                    start_stage = c;
                    break;
                }
            }

            source += "    float sum_" + std::to_string(r) + " = 0.0f;\n";
            if (is_ln) {
                source += "    float sum_m_" + std::to_string(r) + " = 0.0f;\n";
            }
            source += "    for (unsigned long long column = threadIdx.x; " + row_guard + "column < columns; column += blockDim.x) {\n"
                      "        unsigned long long i = begin + column;\n";

            if (start_stage > 0) {
                const int c_src = program.values[program.reduction.values[start_stage]].src[0];
                source += "        float v" + std::to_string(c_src) + " = out" + std::to_string(cached_out[start_stage]) + "[i];\n";
                for (int s = start_stage; s < r; ++s) {
                    emit_apply_norm(s);
                    rtc_reduce_loads(source, program, uint8_t(s + 2));
                    rtc_instructions(source, program, uint8_t(s + 2));
                }
            } else {
                rtc_reduce_loads(source, program, 1);
                rtc_instructions(source, program, 1);
                if (r == 1) {
                    for (int o = 0; o < program.outputs; ++o) {
                        if (program.stores[o].domain == 1) {
                            const std::string v = "v" + std::to_string(program.roots[o]);
                            source += "        out" + std::to_string(o) + "[i] = " +
                                (program.stores[o].type == GGML_TYPE_F32 ? v : "(" + std::string(rtc_type(program.stores[o].type)) + ")(" + v + ")") + ";\n";
                        }
                    }
                }
                for (int s = 0; s < r; ++s) {
                    emit_apply_norm(s);
                    rtc_reduce_loads(source, program, uint8_t(s + 2));
                    rtc_instructions(source, program, uint8_t(s + 2));
                }
            }

            if (r >= 1) {
                for (int o = 0; o < program.outputs; ++o) {
                    if (program.stores[o].domain == uint8_t(r + 1)) {
                        const std::string v = "v" + std::to_string(program.roots[o]);
                        source += "        out" + std::to_string(o) + "[i] = " +
                            (program.stores[o].type == GGML_TYPE_F32 ? v : "(" + std::string(rtc_type(program.stores[o].type)) + ")(" + v + ")") + ";\n";
                    }
                }
            }

            if (is_sum_bcast) {
                source += "        sum_" + std::to_string(r) + " += " + red_in + ";\n";
            } else {
                source += "        sum_" + std::to_string(r) + " = fmaf(" + red_in + ", " + red_in + ", sum_" + std::to_string(r) + ");\n";
            }
            if (is_ln) {
                source += "        sum_m_" + std::to_string(r) + " += " + red_in + ";\n";
            }
            source += "    }\n";

            if (schedule.threads > 1) {
                source += wave_only ?
                    "    sum_" + std::to_string(r) + " = rtc_wave_sum(sum_" + std::to_string(r) + ");\n" :
                    "    sum_" + std::to_string(r) + " = rtc_block_sum(sum_" + std::to_string(r) + ", shared);\n";
                if (is_ln) {
                    source += wave_only ?
                        "    sum_m_" + std::to_string(r) + " = rtc_wave_sum(sum_m_" + std::to_string(r) + ");\n" :
                        "    sum_m_" + std::to_string(r) + " = rtc_block_sum(sum_m_" + std::to_string(r) + ", shared_mean);\n";
                }
            }

            if (is_sum_bcast) {
                source += "    float v" + std::to_string(red_val) + ";\n";
                emit_broadcast_scalar("v" + std::to_string(red_val),
                    rv.op == GGML_OP_MEAN ? ("sum_" + std::to_string(r) + " / (float)columns") : ("sum_" + std::to_string(r)), "shared");
                rtc_instructions(source, program, 2, /*only_row_scalar=*/true);
            } else if (is_ln) {
                source += "    float mean_" + std::to_string(r) + ", inv_" + std::to_string(r) + ";\n";
                emit_broadcast_scalar("mean_" + std::to_string(r), "sum_m_" + std::to_string(r) + " / (float)columns", "shared_mean");
                emit_broadcast_scalar("inv_" + std::to_string(r),
                    "rsqrtf(sum_" + std::to_string(r) + " / (float)columns - mean_" + std::to_string(r) + " * mean_" + std::to_string(r) + " + " + eps_s + ")", "shared");
            } else if (is_l2) {
                source += "    float inv_" + std::to_string(r) + ";\n";
                emit_broadcast_scalar("inv_" + std::to_string(r), "rsqrtf(fmaxf(sum_" + std::to_string(r) + ", " + eps_s + " * " + eps_s + "))", "shared");
            } else {
                source += "    float inv_" + std::to_string(r) + ";\n";
                emit_broadcast_scalar("inv_" + std::to_string(r), "rsqrtf(sum_" + std::to_string(r) + " / (float)columns + " + eps_s + ")", "shared");
            }
        }

        // Final pass K: compute and store domain K + 1 outputs (and domain 1 outputs if K == 1).
        int final_start = 0;
        for (int c = K - 1; c >= 1; --c) {
            if (cached_out[c] >= 0) {
                final_start = c;
                break;
            }
        }

        auto output_stored_in_final = [&](int o) {
            return program.stores[o].domain == uint8_t(K + 1) || (K == 1 && program.stores[o].domain == 1);
        };

        auto emit_body = [&](bool vectorized) {
            source += "        unsigned long long i = begin + column;\n";
            if (vectorized) {
                if (final_start > 0) {
                    source += "        " + rtc_vector_type(GGML_TYPE_F32) + " ac = *(const " + rtc_vector_type(GGML_TYPE_F32) + " *)(out" + std::to_string(cached_out[final_start]) + " + i);\n";
                    for (int d = final_start + 2; d <= K + 1; ++d) {
                        rtc_reduce_loads(source, program, uint8_t(d), vector_width);
                    }
                } else {
                    for (int d = 1; d <= K + 1; ++d) {
                        rtc_reduce_loads(source, program, uint8_t(d), vector_width);
                    }
                }
                for (int o = 0; o < program.outputs; ++o) {
                    if (output_stored_in_final(o)) {
                        source += "        " + rtc_vector_type(program.stores[o].type) + " b" + std::to_string(o) + ";\n";
                    }
                }
                source += "        #pragma unroll\n"
                          "        for (unsigned int lane = 0; lane < " + std::to_string(vector_width) + "; ++lane) {\n";
                auto unpack_domain = [&](uint8_t d) {
                    for (int k = 0; k < program.inputs; ++k) {
                        if (program.accesses[k].domain == d) {
                            const bool bcast = !rtc_flat_access(program.accesses[k]) && program.accesses[k].ne[0] == 1;
                            const std::string elem = "a" + std::to_string(k) + (bcast ? "" : "[lane]");
                            source += "        float x" + std::to_string(k) + " = " +
                                (bcast || program.accesses[k].type == GGML_TYPE_F32 ? elem : "(float)(" + elem + ")") + ";\n";
                        }
                    }
                };
                if (final_start > 0) {
                    const int c_src = program.values[program.reduction.values[final_start]].src[0];
                    source += "        float v" + std::to_string(c_src) + " = ac[lane];\n";
                    for (int s = final_start; s < K; ++s) {
                        emit_apply_norm(s);
                        unpack_domain(uint8_t(s + 2));
                        rtc_instructions(source, program, uint8_t(s + 2));
                    }
                } else {
                    unpack_domain(1);
                    rtc_instructions(source, program, 1);
                    for (int s = 0; s < K; ++s) {
                        emit_apply_norm(s);
                        unpack_domain(uint8_t(s + 2));
                        rtc_instructions(source, program, uint8_t(s + 2));
                    }
                }
                for (int o = 0; o < program.outputs; ++o) {
                    if (output_stored_in_final(o)) {
                        const std::string v = "v" + std::to_string(program.roots[o]);
                        source += "        b" + std::to_string(o) + "[lane] = " +
                            (program.stores[o].type == GGML_TYPE_F32 ? v : "(" + std::string(rtc_type(program.stores[o].type)) + ")(" + v + ")") + ";\n";
                    }
                }
                source += "        }\n";
                for (int o = 0; o < program.outputs; ++o) {
                    if (output_stored_in_final(o)) {
                        source += "        *(" + rtc_vector_type(program.stores[o].type) + " *)(out" + std::to_string(o) + " + i) = b" + std::to_string(o) + ";\n";
                    }
                }
            } else {
                if (final_start > 0) {
                    const int c_src = program.values[program.reduction.values[final_start]].src[0];
                    source += "        float v" + std::to_string(c_src) + " = out" + std::to_string(cached_out[final_start]) + "[i];\n";
                    for (int s = final_start; s < K; ++s) {
                        emit_apply_norm(s);
                        rtc_reduce_loads(source, program, uint8_t(s + 2));
                        rtc_instructions(source, program, uint8_t(s + 2));
                    }
                } else {
                    rtc_reduce_loads(source, program, 1);
                    rtc_instructions(source, program, 1);
                    for (int s = 0; s < K; ++s) {
                        emit_apply_norm(s);
                        rtc_reduce_loads(source, program, uint8_t(s + 2));
                        rtc_instructions(source, program, uint8_t(s + 2));
                    }
                }
                for (int o = 0; o < program.outputs; ++o) {
                    if (output_stored_in_final(o)) {
                        const std::string v = "v" + std::to_string(program.roots[o]);
                        source += "        out" + std::to_string(o) + "[i] = " +
                            (program.stores[o].type == GGML_TYPE_F32 ? v : "(" + std::string(rtc_type(program.stores[o].type)) + ")(" + v + ")") + ";\n";
                    }
                }
            }
        };

        if (vector_width > 1) {
            const std::string width = std::to_string(vector_width);
            source += "    unsigned long long column = (unsigned long long)threadIdx.x * " + width + ";\n"
                      "    for (; " + row_guard + "column < columns && columns - column >= " + width + "; column += (unsigned long long)blockDim.x * " + width + ") {\n";
            emit_body(true);
            source += "    }\n"
                      "    for (unsigned int tail = 0; " + row_guard + "column < columns && tail < " + width + "; ++tail, ++column) {\n";
            emit_body(false);
            source += "    }\n";
        } else {
            source += "    for (unsigned long long column = threadIdx.x; " + row_guard + "column < columns; column += blockDim.x) {\n";
            emit_body(false);
            source += "    }\n";
        }
        if (!wave_only) {
            source += "    __syncthreads();\n";
        }
        return source + "    }\n}\n";
    }

    source += "    float sum = 0.0f;\n";
    source += split_rows ?
        "    for (unsigned long long column = first_column + threadIdx.x; column < end_column; column += blockDim.x) {\n" :
        "    for (unsigned long long column = threadIdx.x; " + row_guard + "column < columns; column += blockDim.x) {\n";
    source += "        unsigned long long i = begin + column;\n";
    rtc_reduce_loads(source, program, 1);
    rtc_instructions(source, program, 1);

    const std::string input = rtc_value(reduction.src[0]);
    source += "        sum += " + input + ";\n";
    source += schedule.threads == 1 ? "    }\n" : wave_only ? "    }\n    sum = rtc_wave_sum(sum);\n" : "    }\n    sum = rtc_block_sum(sum, shared);\n";

    source += "    if (" + row_guard + "threadIdx.x == 0) {\n";
    if (two_stage) {
        source += "        partial[" + std::string(split_rows ? "row * parts + blockIdx.x" : "blockIdx.x") + "] = sum;\n    }\n}\n";
        source += rtc_reduce_signature(program, "ggml_fused_reduce_finalize", 2);
        source += "    __shared__ float shared[8];\n"
                  "    unsigned long long row = blockIdx.x;\n";
        rtc_row_coordinates(source, program);
        source += "    float sum = 0.0f;\n"
                  "    for (unsigned long long part = threadIdx.x; part < parts; part += blockDim.x) sum += partial[row * parts + part];\n"
                  "    sum = rtc_block_sum(sum, shared);\n"
                  "    if (threadIdx.x == 0) {\n"
                  "        unsigned long long i = row;\n";
    } else {
        source += "        unsigned long long i = row;\n";
    }

    source += "        float v" + std::to_string(program.reduction.value) +
        (reduction.op == GGML_OP_MEAN ? " = sum / (float)columns;\n" : " = sum;\n");
    rtc_reduce_loads(source, program, 2);
    rtc_instructions(source, program, 2);

    for (int k = 0; k < program.outputs; ++k) {
        source += "        out" + std::to_string(k) + "[i] = v" + std::to_string(program.roots[k]) + ";\n";
    }

    source += "    }\n";
    if (!two_stage) {
        if (!wave_only) {
            source += "    __syncthreads();\n";
        }
        source += "    }\n";
    }

    return source + "}\n";
}

static void rtc_pointwise_coordinates(std::string & source, const ggml_fusion_program & program) {
    if (!program.indexed) {
        return;
    }

    const bool narrow = rtc_index32(program);
    const char * type = narrow ? "unsigned int" : "unsigned long long";
    const char * suffix = narrow ? "U" : "ULL";
    int last = 3;
    while (last > 0 && program.ne[last] == 1) {
        --last;
    }

    source += "        " + std::string(type) + " remaining = " + (narrow ? "(unsigned int)i" : "i") + ";\n";
    for (int d = 0; d < 4; ++d) {
        if (program.ne[d] > 1) {
            source += "        " + std::string(type) + " q" + std::to_string(d) + " = remaining";
            if (d < last) {
                source += " % " + std::to_string(program.ne[d]) + suffix;
            }
            source += ";\n";
            if (d < last) {
                source += "        remaining /= " + std::to_string(program.ne[d]) + suffix + ";\n";
            }
        }
    }

    for (int k = 0; k < program.inputs; ++k) {
        const auto & access = program.accesses[k];
        for (int d = 0; d < 4; ++d) {
            if (!(access.repeat & (1 << d)) || access.ne[d] == 1) {
                continue;
            }

            bool emitted = false;
            for (int j = 0; j < k; ++j) {
                emitted |= (program.accesses[j].repeat & (1 << d)) && program.accesses[j].ne[d] == access.ne[d];
            }

            if (!emitted) {
                source += "        " + std::string(type) + " r" + std::to_string(d) + "_" + std::to_string(access.ne[d]) + " = q" + std::to_string(d) + " % " + std::to_string(access.ne[d]) + suffix + ";\n";
            }
        }
    }
}

static std::string rtc_pointwise_offset(const ggml_fusion_program & program, int input) {
    const auto & access = program.accesses[input];
    if (!program.indexed || rtc_flat_access(access)) {
        return "i * " + std::to_string(ggml_type_size(access.type)) + "ULL";
    }

    std::string offset = "0ULL";
    for (int d = 0; d < 4; ++d) {
        if (access.ne[d] == 1) {
            continue;
        }

        const std::string coordinate = access.repeat & (1 << d) ?
            "r" + std::to_string(d) + "_" + std::to_string(access.ne[d]) : "q" + std::to_string(d);
        offset += " + " + coordinate + " * " + std::to_string(access.nb[d]) + "ULL";
    }

    return offset;
}

static std::string rtc_emit_pointwise(const ggml_fusion_program & program, const ggml_fusion_schedule & schedule) {
    std::string source = rtc_preamble() + "extern \"C\" __global__ void ggml_fused_elementwise(";

    for (int k = 0; k < program.outputs; ++k) {
        source += (k ? ", " : "") + std::string("unsigned char * out") + std::to_string(k);
    }

    for (int k = 0; k < program.inputs; ++k) {
        source += ", const unsigned char * in" + std::to_string(k);
    }

    source += ", unsigned long long n";
    for (int k = 0; k < program.params; ++k) {
        source += ", float p" + std::to_string(k);
    }

    const bool vectorized = schedule.tile > 1;
    const std::string width = std::to_string(schedule.tile);
    source += ") {\n";
    if (vectorized) {
        for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
#ifdef GGML_USE_HIP
            source += "    typedef " + std::string(rtc_type(type)) + " " + rtc_vector_type(type) +
                " __attribute__((ext_vector_type(" + width + "), aligned(" + std::to_string(ggml_type_size(type)) + "), may_alias));\n";
#else
            source += "    typedef rtc_vec<" + std::string(rtc_type(type)) + ", " + width + "> " + rtc_vector_type(type) + ";\n";
#endif
        }
    }
    source += "    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;\n"
              "    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;\n\n";

    if (vectorized) {
        source += "    i *= " + width + ";\n"
                  "    stride *= " + width + ";\n"
                  "    while (i < n && n - i >= " + width + ") {\n";
        rtc_pointwise_coordinates(source, program);
        for (int k = 0; k < program.inputs; ++k) {
            const auto & access = program.accesses[k];
            const std::string type = rtc_type(access.type);
            const bool broadcast = program.indexed && access.ne[0] == 1;
            const std::string storage = broadcast ? type : rtc_vector_type(access.type);
            source += "        " + storage + " a" + std::to_string(k) + " = *(const " + storage + " *)(in" +
                std::to_string(k) + " + " + rtc_pointwise_offset(program, k) + ");\n";
        }
        for (int k = 0; k < program.outputs; ++k) {
            source += "        " + rtc_vector_type(program.stores[k].type) + " b" + std::to_string(k) + ";\n";
        }
        source += "        #pragma unroll\n"
                  "        for (int lane = 0; lane < " + width + "; ++lane) {\n";
        for (int k = 0; k < program.inputs; ++k) {
            const bool broadcast = program.indexed && program.accesses[k].ne[0] == 1;
            source += "        float x" + std::to_string(k) + " = (float)a" + std::to_string(k) + (broadcast ? "" : "[lane]") + ";\n";
        }
        rtc_instructions(source, program, 0);
        for (int k = 0; k < program.outputs; ++k) {
            source += "        b" + std::to_string(k) + "[lane] = (" + rtc_type(program.stores[k].type) + ")v" +
                std::to_string(program.roots[k]) + ";\n";
        }
        source += "        }\n";
        for (int k = 0; k < program.outputs; ++k) {
            source += "        *(" + rtc_vector_type(program.stores[k].type) + " *)(out" + std::to_string(k) + " + i * " +
                std::to_string(ggml_type_size(program.stores[k].type)) + "ULL) = b" + std::to_string(k) + ";\n";
        }
        source += "        if (n - i <= stride) return;\n"
                  "        i += stride;\n"
                  "    }\n";
    }

    source += vectorized ? "    for (unsigned int tail = 0; tail < " + width + " && i < n; ++tail, ++i) {\n" : "    while (i < n) {\n";
    rtc_pointwise_coordinates(source, program);
    for (int k = 0; k < program.inputs; ++k) {
        source += "        float x" + std::to_string(k) + " = (float)*(const " + rtc_type(program.accesses[k].type) +
            " *)(in" + std::to_string(k) + " + " + rtc_pointwise_offset(program, k) + ");\n";
    }

    source += "\n";
    rtc_instructions(source, program, 0);
    source += "\n";
    for (int k = 0; k < program.outputs; ++k) {
        const std::string type = rtc_type(program.stores[k].type);
        source += "        ((" + type + " *)out" + std::to_string(k) + ")[i] = (" + type + ")v" +
            std::to_string(program.roots[k]) + ";\n";
    }

    if (!vectorized) {
        source += "\n        if (n - i <= stride) break;\n"
                  "        i += stride;\n";
    }
    source += "    }\n}\n";

    return source;
}

bool ggml_cuda_rtc_fusion_enabled() {
    static const bool enabled = !(getenv("GGML_CUDA_DISABLE_FUSION") && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION")));

    return enabled;
}

struct rtc_key_hash {
    size_t operator()(const ggml_fusion_cache_key & key) const {
        uint64_t hash = 14695981039346656037ULL;
        for (size_t i = 0; i < key.size; ++i) {
            hash = (hash ^ key.bytes[i]) * 1099511628211ULL;
        }

        return size_t(hash);
    }
};

struct rtc_key_equal {
    bool operator()(const ggml_fusion_cache_key & a, const ggml_fusion_cache_key & b) const {
        return a.size == b.size && std::memcmp(a.bytes, b.bytes, a.size) == 0;
    }
};

static constexpr size_t RTC_CACHE_BYTES = 64 * 1024 * 1024;

enum rtc_compile_state {
    GGML_CUDA_RTC_COMPILE_COMPILING,
    GGML_CUDA_RTC_COMPILE_READY,
    GGML_CUDA_RTC_COMPILE_FAILED,
};

struct rtc_artifact {
    std::atomic<rtc_compile_state> state{GGML_CUDA_RTC_COMPILE_COMPILING};
    std::condition_variable changed;
    std::vector<char> code;
};

static std::mutex rtc_artifact_mutex;
static size_t rtc_artifact_bytes = 0;
static std::unordered_map<ggml_fusion_cache_key, std::shared_ptr<rtc_artifact>, rtc_key_hash, rtc_key_equal> rtc_artifacts;

static bool rtc_key_integer(ggml_fusion_cache_key & key, uint32_t value) {
    if (sizeof(key.bytes) - key.size < 4) {
        return false;
    }

    for (int i = 0; i < 4; ++i) {
        key.bytes[key.size++] = uint8_t(value >> (8 * i));
    }

    return true;
}

static bool rtc_key_string(ggml_fusion_cache_key & key, const char * value) {
    const size_t size = std::strlen(value);
    if (size > UINT32_MAX || !rtc_key_integer(key, uint32_t(size)) || size > sizeof(key.bytes) - key.size) {
        return false;
    }

    std::memcpy(key.bytes + key.size, value, size);
    key.size += size;

    return true;
}

static bool rtc_make_key(ggml_fusion_program & program, const ggml_fusion_schedule & schedule, ggml_fusion_cache_key & key) {
    const bool normalize = rtc_normalizes(program);
    const uint32_t width = normalize ? rtc_normalization_width(program, schedule) : 1;
    if (!program.indexed) {
        return ggml_fusion_make_key(program, schedule, key) && (!normalize || rtc_key_integer(key, width));
    }

    const bool narrow = rtc_index32(program);

    // Normalize only the key. Binding and code generation need the original layouts.
    int64_t original_ne[4];
    unsigned char original_accesses[sizeof(program.accesses)];
    const size_t access_bytes = program.inputs * sizeof(program.accesses[0]);
    std::memcpy(original_ne, program.ne, sizeof(original_ne));
    std::memcpy(original_accesses, program.accesses, access_bytes);

    const bool row_coordinates = program.reduction.value >= 0 && program.reduction.axes == 1;
    const int first = row_coordinates ? 1 : 0;
    int required = first - 1;
    for (int k = 0; k < program.inputs; ++k) {
        auto & access = program.accesses[k];
        const bool flat = rtc_flat_access(access);
        for (int d = 0; d < 4; ++d) {
            if (flat) {
                access.ne[d] = 0;
                access.nb[d] = 0;
            } else if (access.ne[d] == 1) {
                access.nb[d] = 0;
                access.repeat &= ~(1 << d);
            } else {
                if (d >= first) {
                    required = std::max(required, d);
                }

                if (!(access.repeat & (1 << d))) {
                    access.ne[d] = 2;
                }
            }
        }
    }

    if (program.reduction.value < 0 || row_coordinates) {
        int last = 3;
        while (last > first && original_ne[last] == 1) {
            --last;
        }

        for (int d = 0; d < 4; ++d) {
            if (d < first || d > required) {
                program.ne[d] = 1;
            } else if (d == required && d == last) {
                program.ne[d] = 2;
            }
        }

        if (required >= first && required < last) {
            program.ne[required + 1] = 2;
        }
    }

    const bool result = ggml_fusion_make_key(program, schedule, key);
    std::memcpy(program.ne, original_ne, sizeof(original_ne));
    std::memcpy(program.accesses, original_accesses, access_bytes);
    return result && rtc_key_integer(key, narrow) && (!normalize || rtc_key_integer(key, width));
}

#ifdef GGML_USE_HIP
using rtc_drv_module_t   = hipModule_t;
using rtc_drv_function_t = hipFunction_t;
using rtc_drv_result_t   = hipError_t;
using rtc_prog_t         = hiprtcProgram;
using rtc_result_t       = hiprtcResult;
static constexpr rtc_drv_result_t RTC_DRV_SUCCESS = hipSuccess;
static constexpr rtc_result_t     RTC_SUCCESS     = HIPRTC_SUCCESS;
static const char * rtc_drv_error_string(rtc_drv_result_t err) { return hipGetErrorString(err); }
static const char * rtc_compiler_error_string(rtc_result_t err) { return hiprtcGetErrorString(err); }
static void rtc_drv_check(rtc_drv_result_t err) { CUDA_CHECK(err); }
static constexpr const char * RTC_LOG_TAG = "HIPRTC fusion";
#else
using rtc_drv_module_t   = CUmodule;
using rtc_drv_function_t = CUfunction;
using rtc_drv_result_t   = CUresult;
using rtc_prog_t         = nvrtcProgram;
using rtc_result_t       = nvrtcResult;
static constexpr rtc_drv_result_t RTC_DRV_SUCCESS = CUDA_SUCCESS;
static constexpr rtc_result_t     RTC_SUCCESS     = NVRTC_SUCCESS;
static const char * rtc_drv_error_string(rtc_drv_result_t err) {
    const char * s = nullptr;
    return (cuGetErrorString(err, &s) == CUDA_SUCCESS && s) ? s : "unknown CUDA driver error";
}
static const char * rtc_compiler_error_string(rtc_result_t err) { return nvrtcGetErrorString(err); }
static void rtc_drv_check(rtc_drv_result_t err) {
    if (err != CUDA_SUCCESS) {
        GGML_ABORT("NVRTC fusion: CUDA driver error: %s", rtc_drv_error_string(err));
    }
}
static constexpr const char * RTC_LOG_TAG = "NVRTC fusion";
#endif

struct rtc_module {
    rtc_drv_module_t module = nullptr;
    rtc_drv_function_t function = nullptr;
    rtc_drv_function_t finalize = nullptr;

    ~rtc_module() {
        if (module) {
#ifdef GGML_USE_HIP
            rtc_drv_check(hipModuleUnload(module));
#else
            rtc_drv_check(cuModuleUnload(module));
#endif
        }
    }
};

struct rtc_node_reference {
    int node = -1;
    int slot = -1;
};

struct rtc_action {
    int start = 0;
    int stream = 0;
    int members[GGML_FUSION_MAX_VALUES] = {};
    int outputs[GGML_FUSION_MAX_OUTPUTS] = {};
    rtc_node_reference inputs[GGML_FUSION_MAX_INPUTS];
    rtc_node_reference parameters[GGML_FUSION_MAX_PARAMS];
    ggml_fusion_program program;
    ggml_fusion_schedule schedule;
    ggml_fusion_cache_key key;
    std::shared_ptr<rtc_module> module;
};

struct ggml_cuda_rtc_plan {
    std::vector<uint64_t> signature;
    std::vector<rtc_action> actions;
    std::vector<std::shared_ptr<const rtc_artifact>> pending;
    bool retry = false;
    const float * scratch[GGML_CUDA_MAX_STREAMS] = {};

    size_t bytes() const {
        return sizeof(*this) + signature.capacity() * sizeof(uint64_t) + actions.capacity() * sizeof(rtc_action) + pending.capacity() * sizeof(pending[0]);
    }
};

static constexpr size_t RTC_PLAN_BYTES = 128 * 1024 * 1024;

struct rtc_compiler_program {
    rtc_prog_t program = nullptr;

    ~rtc_compiler_program() {
        if (program) {
#ifdef GGML_USE_HIP
            const auto error = hiprtcDestroyProgram(&program);
#else
            const auto error = nvrtcDestroyProgram(&program);
#endif
            if (error != RTC_SUCCESS) {
                GGML_LOG_WARN("%s: destroy program: %s\n", RTC_LOG_TAG, rtc_compiler_error_string(error));
            }
        }
    }
};

struct rtc_compiler;

struct ggml_cuda_rtc_fusion {
    std::string target;
    ggml_fusion_cache_key identity;
    bool ready = false;
    bool initialization_attempted = false;

    std::shared_ptr<rtc_compiler> compiler;

    int physical_device = -1;
    std::unordered_map<ggml_fusion_cache_key, std::shared_ptr<rtc_module>, rtc_key_hash, rtc_key_equal> cache;
    size_t code_bytes = 0;

    int max_threads = 0;
    size_t max_shared = 0;
    float * partial[GGML_CUDA_MAX_STREAMS] = {};
    bool scratch_attempted[GGML_CUDA_MAX_STREAMS] = {};

    bool recording = false;
    // signature_count is the active prefix; keep the workspace size between graphs.
    std::vector<uint64_t> signature;
    size_t signature_count = 0;
    std::vector<ggml_bitset_t> seen;
    std::vector<rtc_action> actions;
    std::vector<std::shared_ptr<const rtc_artifact>> pending;
    bool retry = false;
    int pending_until = 0;
    std::vector<ggml_cuda_rtc_binding> bindings;

    std::shared_ptr<const ggml_cuda_rtc_plan> direct_plan;
    std::shared_ptr<const ggml_cuda_rtc_plan> capture_plan;
    size_t capture_action = 0;

    ~ggml_cuda_rtc_fusion() {
        capture_plan.reset();
        direct_plan.reset();
        actions.clear();
        cache.clear();

        for (float * scratch : partial) {
            if (scratch) {
                CUDA_CHECK(cudaFree(scratch));
            }
        }
    }
};

static bool rtc_signature_matches(const ggml_cuda_rtc_fusion & state, const ggml_cuda_rtc_plan & plan) {
    return plan.signature.size() == state.signature_count && std::memcmp(plan.signature.data(), state.signature.data(), state.signature_count * sizeof(uint64_t)) == 0;
}

static size_t rtc_metadata_bytes(const ggml_backend_cuda_context & ctx) {
    const auto & state = *ctx.rtc_fusion;
    size_t bytes = state.signature.capacity() * sizeof(uint64_t) +
        state.seen.capacity() * sizeof(ggml_bitset_t) +
        state.actions.capacity() * sizeof(rtc_action) + state.bindings.capacity() * sizeof(ggml_cuda_rtc_binding) +
        state.pending.capacity() * sizeof(state.pending[0]);
    bool direct_retained = false;

#ifdef USE_CUDA_GRAPH
    for (const auto & entry : ctx.cuda_graphs) {
        const auto & plan = entry.second->rtc_plan;
        if (plan) {
            bytes += plan->bytes();
            direct_retained |= plan == state.direct_plan;
        }
    }
#endif

    if (state.direct_plan && !direct_retained) {
        bytes += state.direct_plan->bytes();
    }

    return bytes;
}

template <typename T>
static bool rtc_reserve(ggml_backend_cuda_context & ctx, std::vector<T> & values, size_t count) {
    if (count <= values.capacity()) {
        return true;
    }

    const size_t capacity = std::max(count, std::max(size_t(8), values.capacity() * 2));
    const size_t bytes = rtc_metadata_bytes(ctx);
    if (capacity > RTC_PLAN_BYTES / sizeof(T) || bytes > RTC_PLAN_BYTES ||
        (capacity - values.capacity()) * sizeof(T) > RTC_PLAN_BYTES - bytes) {
        return false;
    }

    values.reserve(capacity);

    return true;
}

static bool rtc_signature_add(ggml_backend_cuda_context & ctx, uint64_t value) {
    auto & state = *ctx.rtc_fusion;
    auto & signature = state.signature;
    if (!rtc_reserve(ctx, signature, state.signature_count + 1)) {
        return false;
    }

    if (state.signature_count == signature.size()) {
        signature.push_back(value);
    } else {
        signature[state.signature_count] = value;
    }

    ++state.signature_count;

    return true;
}

static bool rtc_signature_tensor(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, const ggml_tensor * tensor) {
    auto & state = *ctx.rtc_fusion;
    auto & signature = state.signature;
    int depth = 0;

    do {
        const size_t count = tensor ? 11 + 2 * GGML_MAX_DIMS + GGML_MAX_OP_PARAMS / sizeof(int32_t) + GGML_MAX_SRC : 1;
        const size_t start = state.signature_count;
        if (!rtc_reserve(ctx, signature, start + count)) {
            return false;
        }

        if (signature.size() < start + count) {
            signature.resize(start + count);
        }

        state.signature_count = start + count;
        uint64_t * value = signature.data() + start;
        *value++ = reinterpret_cast<uintptr_t>(tensor);

        if (!tensor) {
            return true;
        }

        if (++depth > 64) {
            return false;
        }

        const size_t hash = ggml_hash_find(&graph->visited_hash_set, tensor);
        *value++ = ggml_bitset_get(graph->visited_hash_set.used, hash) ? graph->use_counts[hash] : 0;
        *value++ = tensor->op;
        *value++ = tensor->type;
        *value++ = tensor->flags & (GGML_TENSOR_FLAG_COMPUTE | GGML_TENSOR_FLAG_OUTPUT);
        *value++ = reinterpret_cast<uintptr_t>(tensor->data);
        *value++ = reinterpret_cast<uintptr_t>(tensor->buffer);
        *value++ = reinterpret_cast<uintptr_t>(tensor->buffer ? ggml_backend_buffer_get_type(tensor->buffer) : nullptr);
        *value++ = reinterpret_cast<uintptr_t>(tensor->buffer ? ggml_backend_buffer_get_base(tensor->buffer) : nullptr);
        *value++ = tensor->buffer ? ggml_backend_buffer_get_size(tensor->buffer) : 0;
        *value++ = tensor->view_offs;

        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            *value++ = uint64_t(tensor->ne[d]);
            *value++ = tensor->nb[d];
        }

        for (int p = 0; p < GGML_MAX_OP_PARAMS / int(sizeof(int32_t)); ++p) {
            *value++ = uint32_t(tensor->op_params[p]);
        }

        for (const auto * source : tensor->src) {
            *value++ = reinterpret_cast<uintptr_t>(source);
        }

        tensor = tensor->view_src;
    } while (true);
}

static bool rtc_signature_streams(ggml_backend_cuda_context & ctx) {
    const auto & events = ctx.stream_context().concurrent_events;
    if (!rtc_signature_add(ctx, events.size())) {
        return false;
    }

    for (const auto & entry : events) {
        const auto & event = entry.second;
        if (!rtc_signature_add(ctx, reinterpret_cast<uintptr_t>(entry.first)) ||
            !rtc_signature_add(ctx, reinterpret_cast<uintptr_t>(event.join_node)) ||
            !rtc_signature_add(ctx, reinterpret_cast<uintptr_t>(event.fork_event)) ||
            !rtc_signature_add(ctx, event.n_streams) ||
            !rtc_signature_add(ctx, event.join_events.size())) {
            return false;
        }

        for (const auto join : event.join_events) {
            if (!rtc_signature_add(ctx, reinterpret_cast<uintptr_t>(join))) {
                return false;
            }
        }

        if (!rtc_signature_add(ctx, event.stream_mapping.size())) {
            return false;
        }

        for (const auto & mapping : event.stream_mapping) {
            if (!rtc_signature_add(ctx, reinterpret_cast<uintptr_t>(mapping.first)) ||
                !rtc_signature_add(ctx, mapping.second)) {
                return false;
            }
        }

        if (!rtc_signature_add(ctx, event.original_order.size())) {
            return false;
        }

        for (const auto * node : event.original_order) {
            if (!rtc_signature_add(ctx, reinterpret_cast<uintptr_t>(node))) {
                return false;
            }
        }
    }

    return true;
}

static bool rtc_action_bind(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph,
                            const rtc_action & action, ggml_cuda_rtc_binding & binding) {
    ggml_fusion_region region;
    const auto & program = action.program;
    region.count = program.count;
    region.n = 1;
    for (const int64_t extent : program.ne) {
        region.n *= uint64_t(extent);
    }

    for (int i = 0; i < program.count; ++i) {
        region.members[i] = action.members[i];
    }

    for (int o = 0; o < program.outputs; ++o) {
        region.outputs[o] = graph->nodes[action.outputs[o]];
    }

    for (int i = 0; i < program.inputs; ++i) {
        region.inputs[i] = graph->nodes[action.inputs[i].node]->src[action.inputs[i].slot];
    }

    for (int p = 0; p < program.params; ++p) {
        region.params[p] = ggml_get_op_params_f32(graph->nodes[action.parameters[p].node], action.parameters[p].slot);
    }

    return rtc_bind(graph, ctx.device, region, program, binding);
}

bool ggml_cuda_rtc_fusion_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph,
                                  ggml_cuda_graph * capture_graph, bool graph_compatible) {
    if (ctx.rtc_fusion) {
        ctx.rtc_fusion->recording = false;
        ctx.rtc_fusion->capture_plan.reset();
        ctx.rtc_fusion->capture_action = 0;
        ctx.rtc_fusion->actions.clear();
        ctx.rtc_fusion->bindings.clear();
        ctx.rtc_fusion->pending.clear();
        ctx.rtc_fusion->retry = false;
        ctx.rtc_fusion->pending_until = 0;
    }

#ifdef USE_CUDA_GRAPH
    ggml_cuda_graph permission;
    permission.disable_due_to_gpu_arch = ggml_cuda_info().devices[ctx.device].cc < GGML_CUDA_CC_VOLTA;

    if (!ggml_cuda_rtc_fusion_enabled() || !permission.is_enabled() || graph->n_nodes == 0) {
        return false;
    }

    if (!graph_compatible || ctx.curr_stream_no != 0) {
        static const bool logged = [] {
            GGML_LOG_INFO("HIPRTC fusion: capture unsupported for this graph; using direct execution\n");
            return true;
        }();
        GGML_UNUSED(logged);

        if (ctx.rtc_fusion) {
            ctx.rtc_fusion->direct_plan.reset();
        }

        return false;
    }

    if (!ctx.rtc_fusion) {
        ctx.rtc_fusion = new ggml_cuda_rtc_fusion;
    }

    auto & state = *ctx.rtc_fusion;
    state.signature_count = 0;
    if (!rtc_signature_add(ctx, uint64_t(graph->n_nodes)) || !rtc_signature_streams(ctx)) {
        state.direct_plan.reset();
        return false;
    }

    const size_t words = ggml_bitset_size(graph->visited_hash_set.size);
    if (!rtc_reserve(ctx, state.seen, words)) {
        state.direct_plan.reset();
        return false;
    }

    state.seen.assign(words, 0);
    for (int i = 0; i < graph->n_nodes; ++i) {
        const size_t hash = ggml_hash_find(&graph->visited_hash_set, graph->nodes[i]);
        if (ggml_bitset_get(graph->visited_hash_set.used, hash)) {
            ggml_bitset_set(state.seen.data(), hash);
        }
    }

    for (int i = 0; i < graph->n_nodes; ++i) {
        const auto * node = graph->nodes[i];
        if (!rtc_signature_tensor(ctx, graph, node)) {
            state.direct_plan.reset();
            return false;
        }

        for (const auto * source : node->src) {
            if (!source) {
                continue;
            }

            const size_t hash = ggml_hash_find(&graph->visited_hash_set, source);
            const bool visited = ggml_bitset_get(graph->visited_hash_set.used, hash);
            if (visited && ggml_bitset_get(state.seen.data(), hash)) {
                continue;
            }

            if (!rtc_signature_tensor(ctx, graph, source)) {
                state.direct_plan.reset();
                return false;
            }

            if (visited) {
                ggml_bitset_set(state.seen.data(), hash);
            }
        }
    }

    state.recording = true;
    const auto plan = capture_graph && capture_graph->rtc_plan ? capture_graph->rtc_plan : state.direct_plan;
    if (!plan || !rtc_signature_matches(state, *plan)) {
        state.direct_plan.reset();
        return false;
    }

    for (int stream = 0; stream < GGML_CUDA_MAX_STREAMS; ++stream) {
        if (plan->scratch[stream] && plan->scratch[stream] != state.partial[stream]) {
            state.direct_plan.reset();
            return false;
        }
    }

    if (plan->retry || std::any_of(plan->pending.begin(), plan->pending.end(), [](const std::shared_ptr<const rtc_artifact> & artifact) {
            return artifact->state.load(std::memory_order_acquire) == GGML_CUDA_RTC_COMPILE_READY;
        })) {
        state.direct_plan.reset();
        return false;
    }

    if (!capture_graph || capture_graph->instances.empty()) {
        if (!rtc_reserve(ctx, state.bindings, plan->actions.size())) {
            state.direct_plan.reset();
            return false;
        }

        state.bindings.resize(plan->actions.size());
        for (size_t i = 0; i < plan->actions.size(); ++i) {
            const auto & action = plan->actions[i];
            const auto entry = state.cache.find(action.key);
            if (entry == state.cache.end() || entry->second != action.module ||
                !rtc_action_bind(ctx, graph, action, state.bindings[i])) {
                state.direct_plan.reset();
                return false;
            }
        }
    }

    state.direct_plan = plan;
    state.capture_plan = plan;

    if (capture_graph) {
        capture_graph->rtc_plan = plan;
    }

    return true;
#else
    GGML_UNUSED(graph);
    GGML_UNUSED(capture_graph);
    GGML_UNUSED(graph_compatible);
    return false;
#endif
}

bool ggml_cuda_rtc_fusion_can_fast_reuse(const ggml_backend_cuda_context & ctx, const ggml_cuda_graph * capture_graph) {
#ifdef USE_CUDA_GRAPH
    if (!ggml_cuda_rtc_fusion_enabled() || ctx.curr_stream_no != 0 || !ctx.rtc_fusion || !ctx.rtc_fusion->ready) {
        return false;
    }
    if (!capture_graph || !capture_graph->rtc_plan || capture_graph->instances.empty()) {
        return false;
    }
    const auto & state = *ctx.rtc_fusion;
    const auto & plan = *capture_graph->rtc_plan;
    for (int stream = 0; stream < GGML_CUDA_MAX_STREAMS; ++stream) {
        if (plan.scratch[stream] && plan.scratch[stream] != state.partial[stream]) {
            return false;
        }
    }
    if (plan.retry) {
        return false;
    }
    return std::none_of(plan.pending.begin(), plan.pending.end(),
                        [](const std::shared_ptr<const rtc_artifact> & artifact) {
                            return artifact->state.load(std::memory_order_acquire) == GGML_CUDA_RTC_COMPILE_READY;
                        });
#else
    GGML_UNUSED(ctx);
    GGML_UNUSED(capture_graph);
    return false;
#endif
}

void ggml_cuda_rtc_fusion_record(ggml_backend_cuda_context & ctx, ggml_cuda_graph * capture_graph) {
    if (!ctx.rtc_fusion || !ctx.rtc_fusion->recording) {
        return;
    }

    auto & state = *ctx.rtc_fusion;
    if (capture_graph && !capture_graph->rtc_plan && state.capture_plan && state.actions.empty()) {
        capture_graph->rtc_plan = state.capture_plan;
        return;
    }

    state.capture_plan.reset();
    const auto previous = capture_graph && capture_graph->rtc_plan ? capture_graph->rtc_plan : state.direct_plan;
    bool unchanged = previous && rtc_signature_matches(state, *previous) && previous->actions.size() == state.actions.size() &&
        previous->pending == state.pending && previous->retry == state.retry;

    for (size_t i = 0; unchanged && i < state.actions.size(); ++i) {
        const auto & before = previous->actions[i];
        const auto & after = state.actions[i];
        unchanged = before.start == after.start && before.module == after.module &&
            before.key.size == after.key.size && std::memcmp(before.key.bytes, after.key.bytes, after.key.size) == 0;
    }

    if (unchanged) {
        state.direct_plan = previous;
    } else {
        state.direct_plan.reset();

        const size_t bytes = sizeof(ggml_cuda_rtc_plan) + state.signature_count * sizeof(uint64_t) + state.actions.size() * sizeof(rtc_action) + state.pending.size() * sizeof(state.pending[0]);
        const size_t retained = rtc_metadata_bytes(ctx);
        if (retained > RTC_PLAN_BYTES || bytes > RTC_PLAN_BYTES - retained) {
            state.recording = false;
            state.actions.clear();
            return;
        }

        auto plan = std::make_shared<ggml_cuda_rtc_plan>();
        plan->signature.assign(state.signature.begin(), state.signature.begin() + state.signature_count);
        plan->actions = state.actions;
        plan->pending = state.pending;
        plan->retry = state.retry;

        for (const auto & action : plan->actions) {
            if (action.schedule.scratch) {
                plan->scratch[action.stream] = state.partial[action.stream];
            }
        }

        state.direct_plan = std::move(plan);
    }

    if (capture_graph) {
        capture_graph->rtc_plan = state.direct_plan;
    }

    state.actions.clear();
}

static void rtc_record_action(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph,
                              const ggml_fusion_region & region, const ggml_fusion_program & program,
                              const ggml_fusion_schedule & schedule, const ggml_fusion_cache_key & key,
                              const std::shared_ptr<rtc_module> & module) {
    auto & state = *ctx.rtc_fusion;
    if (!state.recording) {
        return;
    }

    if (!rtc_reserve(ctx, state.actions, state.actions.size() + 1)) {
        state.recording = false;
        state.actions.clear();
        return;
    }

    state.actions.emplace_back();
    auto & action = state.actions.back();
    action.start = region.members[0];
    action.stream = ctx.curr_stream_no;
    action.program = program;
    action.schedule = schedule;
    action.key = key;
    action.module = module;

    for (int i = 0; i < region.count; ++i) {
        action.members[i] = region.members[i];
    }

    for (int o = 0; o < program.outputs; ++o) {
        action.outputs[o] = region.output_indices[o];
    }

    for (int input = 0; input < program.inputs; ++input) {
        for (int i = 0; i < region.count && action.inputs[input].node < 0; ++i) {
            const int member = region.members[i];
            for (int source = 0; source < GGML_MAX_SRC; ++source) {
                if (graph->nodes[member]->src[source] == region.inputs[input]) {
                    action.inputs[input] = {member, source};
                    break;
                }
            }
        }

        GGML_ASSERT(action.inputs[input].node >= 0);
    }

    for (int parameter = 0; parameter < program.params; ++parameter) {
        for (int i = 0; i < region.count; ++i) {
            if (graph->nodes[region.members[i]] == region.parameters[parameter]) {
                action.parameters[parameter] = {region.members[i], region.parameter_slots[parameter]};
                break;
            }
        }
    }
}

static bool rtc_initialize(ggml_backend_cuda_context & ctx) {
    if (!ctx.rtc_fusion) {
        ctx.rtc_fusion = new ggml_cuda_rtc_fusion;
    }

    auto & state = *ctx.rtc_fusion;
    state.initialization_attempted = true;

    ggml_cuda_rtc_setup_guard setup;
    ggml_cuda_set_device(ctx.device);
    state.physical_device = ggml_cuda_info().devices[ctx.device].physical_device;

    int major = 0;
    int minor = 0;
    int runtime = 0;
    int driver = 0;

#ifdef GGML_USE_HIP
    hipDeviceProp_t properties;
    const auto device_error = hipGetDeviceProperties(&properties, state.physical_device);
    const auto compiler_error = hiprtcVersion(&major, &minor);
    const auto runtime_error = hipRuntimeGetVersion(&runtime);
    const auto driver_error = hipDriverGetVersion(&driver);
    if (device_error != hipSuccess || compiler_error != HIPRTC_SUCCESS ||
        runtime_error != hipSuccess || driver_error != hipSuccess) {
        GGML_LOG_WARN("%s: initialization failed: device %s, compiler %s, runtime %s, driver %s\n",
                      RTC_LOG_TAG,
                      hipGetErrorString(device_error), hiprtcGetErrorString(compiler_error),
                      hipGetErrorString(runtime_error), hipGetErrorString(driver_error));
        return false;
    }

    state.target = properties.gcnArchName;
    state.max_threads = properties.maxThreadsPerBlock;
    state.max_shared = properties.sharedMemPerBlock;

    auto & identity = state.identity;
    if (!rtc_key_string(identity, "hiprtc") || !rtc_key_integer(identity, major) ||
        !rtc_key_integer(identity, minor) || !rtc_key_integer(identity, HIP_VERSION) ||
        !rtc_key_integer(identity, runtime) || !rtc_key_integer(identity, driver) ||
        !rtc_key_string(identity, properties.gcnArchName) || !rtc_key_integer(identity, properties.warpSize) ||
        !rtc_key_string(identity, "--gpu-architecture=") || !rtc_key_string(identity, properties.gcnArchName) ||
        !rtc_key_string(identity, "-std=c++17") || !rtc_key_string(identity, "-O3") ||
        !rtc_key_string(identity, "-ffp-contract=off")) {
        return false;
    }

    GGML_LOG_DEBUG("%s: target=%s wave=%d hiprtc=%d.%d header=%d runtime=%d driver=%d\n",
                   RTC_LOG_TAG, state.target.c_str(), properties.warpSize, major, minor, HIP_VERSION, runtime, driver);
#else
    cudaDeviceProp properties;
    const auto device_error = cudaGetDeviceProperties(&properties, state.physical_device);
    const auto compiler_error = nvrtcVersion(&major, &minor);
    const auto runtime_error = cudaRuntimeGetVersion(&runtime);
    const auto driver_error = cudaDriverGetVersion(&driver);
    if (device_error != cudaSuccess || compiler_error != NVRTC_SUCCESS ||
        runtime_error != cudaSuccess || driver_error != cudaSuccess) {
        GGML_LOG_WARN("%s: initialization failed: device %s, compiler %s, runtime %s, driver %s\n",
                      RTC_LOG_TAG,
                      cudaGetErrorString(device_error), nvrtcGetErrorString(compiler_error),
                      cudaGetErrorString(runtime_error), cudaGetErrorString(driver_error));
        return false;
    }

    state.target = "compute_" + std::to_string(properties.major * 10 + properties.minor);
    state.max_threads = properties.maxThreadsPerBlock;
    state.max_shared = properties.sharedMemPerBlock;

    auto & identity = state.identity;
    if (!rtc_key_string(identity, "nvrtc") || !rtc_key_integer(identity, major) ||
        !rtc_key_integer(identity, minor) || !rtc_key_integer(identity, CUDART_VERSION) ||
        !rtc_key_integer(identity, runtime) || !rtc_key_integer(identity, driver) ||
        !rtc_key_string(identity, state.target.c_str()) || !rtc_key_integer(identity, properties.warpSize) ||
        !rtc_key_string(identity, "--gpu-architecture=") || !rtc_key_string(identity, state.target.c_str()) ||
        !rtc_key_string(identity, "-std=c++17") || !rtc_key_string(identity, "--fmad=false")) {
        return false;
    }

    GGML_LOG_DEBUG("%s: target=%s wave=%d nvrtc=%d.%d header=%d runtime=%d driver=%d\n",
                   RTC_LOG_TAG, state.target.c_str(), properties.warpSize, major, minor, CUDART_VERSION, runtime, driver);
#endif
    state.ready = true;

    return true;
}

static std::vector<char> rtc_compile(const std::string & architecture, const std::string & source, int count, int64_t source_us) {
    const int64_t start = ggml_time_us();
    if (source.size() > 64 * 1024) {
        GGML_LOG_WARN("%s: source exceeds 64 KiB\n", RTC_LOG_TAG);
        return {};
    }

    const std::string target = "--gpu-architecture=" + architecture;
#ifdef GGML_USE_HIP
    const char * options[] = {target.c_str(), "-std=c++17", "-O3", "-ffp-contract=off"};
    constexpr int num_options = 4;
#else
    const char * options[] = {target.c_str(), "-std=c++17", "--fmad=false"};
    constexpr int num_options = 3;
#endif
    rtc_compiler_program compiler;
    std::vector<char> log;
    auto check = [&](rtc_result_t error, const char * stage) {
        if (error == RTC_SUCCESS) {
            return true;
        }

        GGML_LOG_WARN("%s: %s %s: %s\n%s\n", RTC_LOG_TAG, architecture.c_str(), stage,
                      rtc_compiler_error_string(error), log.empty() ? "" : log.data());
        return false;
    };

#ifdef GGML_USE_HIP
    if (!check(hiprtcCreateProgram(&compiler.program, source.c_str(), "fusion.cpp", 0, nullptr, nullptr), "create")) {
        return {};
    }

    const auto result = hiprtcCompileProgram(compiler.program, num_options, options);
    size_t size = 0;
    if (!check(hiprtcGetProgramLogSize(compiler.program, &size), "log size")) {
        return {};
    }

    if (size > 1024 * 1024) {
        GGML_LOG_WARN("%s: compiler log unavailable: exceeds 1 MiB\n", RTC_LOG_TAG);
    } else if (size) {
        log.resize(size);
        if (!check(hiprtcGetProgramLog(compiler.program, log.data()), "log")) {
            return {};
        }

        log.back() = '\0';
    }

    if (!check(result, "compile") || !check(hiprtcGetCodeSize(compiler.program, &size), "code size")) {
        return {};
    }

    if (!size || size > 4 * 1024 * 1024) {
        GGML_LOG_WARN("%s: code object exceeds size limit or is empty\n", RTC_LOG_TAG);
        return {};
    }

    std::vector<char> code(size);
    if (!check(hiprtcGetCode(compiler.program, code.data()), "code") ||
        !check(hiprtcDestroyProgram(&compiler.program), "destroy program")) {
        return {};
    }
#else
    if (!check(nvrtcCreateProgram(&compiler.program, source.c_str(), "fusion.cu", 0, nullptr, nullptr), "create")) {
        return {};
    }

    const auto result = nvrtcCompileProgram(compiler.program, num_options, options);
    size_t size = 0;
    if (!check(nvrtcGetProgramLogSize(compiler.program, &size), "log size")) {
        return {};
    }

    if (size > 1024 * 1024) {
        GGML_LOG_WARN("%s: compiler log unavailable: exceeds 1 MiB\n", RTC_LOG_TAG);
    } else if (size) {
        log.resize(size);
        if (!check(nvrtcGetProgramLog(compiler.program, log.data()), "log")) {
            return {};
        }

        log.back() = '\0';
    }

    if (!check(result, "compile") || !check(nvrtcGetPTXSize(compiler.program, &size), "ptx size")) {
        return {};
    }

    if (!size || size > 4 * 1024 * 1024) {
        GGML_LOG_WARN("%s: code object exceeds size limit or is empty\n", RTC_LOG_TAG);
        return {};
    }

    std::vector<char> code(size);
    if (!check(nvrtcGetPTX(compiler.program, code.data()), "ptx") ||
        !check(nvrtcDestroyProgram(&compiler.program), "destroy program")) {
        return {};
    }
#endif

    // RTC does not clear the destroyed handle.
    compiler.program = nullptr;

    GGML_LOG_DEBUG("%s: compiled %d ops for %s source_us=%lld compile_us=%lld code_bytes=%zu\n",
                   RTC_LOG_TAG, count, architecture.c_str(), (long long) source_us,
                   (long long) (ggml_time_us() - start), code.size());

    return code;
}

struct rtc_compile_job {
    std::shared_ptr<rtc_artifact> artifact;
    std::string architecture;
    std::string source;
    int count;
    int64_t source_us;
};

struct rtc_compiler {
    static constexpr size_t max_pending = 32;
    std::deque<rtc_compile_job> jobs;
    std::condition_variable changed;
    bool stopping = false;
    std::thread worker;

    rtc_compiler() : worker([this] { run(); }) {}

    ~rtc_compiler() {
        {
            std::lock_guard<std::mutex> lock(rtc_artifact_mutex);
            stopping = true;
        }

        changed.notify_one();
        worker.join();
    }

    void run() {
        for (;;) {
            std::unique_lock<std::mutex> lock(rtc_artifact_mutex);
            changed.wait(lock, [&] { return stopping || !jobs.empty(); });
            if (stopping && jobs.empty()) {
                return;
            }

            auto job = std::move(jobs.front());
            jobs.pop_front();
            lock.unlock();

            std::vector<char> code;
            try {
                code = rtc_compile(job.architecture, job.source, job.count, job.source_us);
            } catch (const std::exception & error) {
                GGML_LOG_WARN("HIPRTC fusion: compiler setup: %s\n", error.what());
            } catch (...) {
                GGML_LOG_WARN("HIPRTC fusion: compiler setup: unknown exception\n");
            }

            lock.lock();
            if (!code.empty() && code.size() <= RTC_CACHE_BYTES - rtc_artifact_bytes) {
                rtc_artifact_bytes += code.size();
                job.artifact->code = std::move(code);
                job.artifact->state.store(GGML_CUDA_RTC_COMPILE_READY, std::memory_order_release);
            } else {
                job.artifact->state.store(GGML_CUDA_RTC_COMPILE_FAILED, std::memory_order_release);
            }
            lock.unlock();
            job.artifact->changed.notify_all();
        }
    }
};

static bool rtc_async() {
    static const bool enabled = !getenv("GGML_HIP_RTC_FUSION_ASYNC") || std::atoi(getenv("GGML_HIP_RTC_FUSION_ASYNC"));

    return enabled;
}

static std::shared_ptr<const rtc_artifact> rtc_artifact_get(ggml_cuda_rtc_fusion & state,
                                                          const ggml_fusion_cache_key & key,
                                                          const ggml_fusion_program & program,
                                                          const ggml_fusion_schedule & schedule,
                                                          bool & retry) {
    std::unique_lock<std::mutex> lock(rtc_artifact_mutex);
    static std::weak_ptr<rtc_compiler> shared_compiler;
    if (!state.compiler) {
        state.compiler = shared_compiler.lock();
    }
    auto found = rtc_artifacts.find(key);
    std::shared_ptr<rtc_artifact> artifact;
    if (found != rtc_artifacts.end()) {
        artifact = found->second;
    } else {
        if (rtc_artifacts.size() >= 256 || rtc_artifact_bytes >= RTC_CACHE_BYTES) {
            return nullptr;
        }

        if (!state.compiler) {
            state.compiler = std::make_shared<rtc_compiler>();
            shared_compiler = state.compiler;
        }
        auto & compiler = *state.compiler;
        if (compiler.jobs.size() >= rtc_compiler::max_pending) {
            retry = true;
            return nullptr;
        }

        const int64_t start = ggml_time_us();
        auto source = program.reduction.value >= 0 ? rtc_emit_reduction(program, schedule) : rtc_emit_pointwise(program, schedule);
        const int64_t source_us = ggml_time_us() - start;
        artifact = std::make_shared<rtc_artifact>();
        rtc_artifacts.emplace(key, artifact);

        try {
            compiler.jobs.push_back({artifact, state.target, std::move(source), program.count, source_us});
        } catch (...) {
            rtc_artifacts.erase(key);
            throw;
        }

        compiler.changed.notify_one();
    }

    if (!rtc_async()) {
        artifact->changed.wait(lock, [&] {
            return artifact->state.load(std::memory_order_acquire) != GGML_CUDA_RTC_COMPILE_COMPILING;
        });
    }

    return artifact;
}

static bool rtc_force() {
    static const bool force = getenv("GGML_HIP_RTC_FUSION_FORCE") && std::atoi(getenv("GGML_HIP_RTC_FUSION_FORCE"));

    return force;
}

static std::shared_ptr<rtc_module> rtc_load(const ggml_cuda_rtc_fusion & state, const rtc_artifact & artifact,
                                           const ggml_fusion_program & program, const ggml_fusion_schedule & schedule) {
    ggml_cuda_rtc_setup_guard setup;
    const int64_t start = ggml_time_us();

    auto module = std::make_shared<rtc_module>();
#ifdef GGML_USE_HIP
    auto error = hipModuleLoadData(&module->module, artifact.code.data());
#else
    auto error = cuModuleLoadData(&module->module, artifact.code.data());
#endif
    const char * stage = "load";
    if (error == RTC_DRV_SUCCESS) {
        stage = "function";
        const char * name;
        if (program.reduction.value < 0) {
            name = "ggml_fused_elementwise";
        } else if (rtc_normalizes(program)) {
            name = "ggml_fused_normalize_rows";
        } else if (schedule.stages == 2) {
            name = "ggml_fused_reduce_partial";
        } else {
            name = "ggml_fused_reduce_rows";
        }

#ifdef GGML_USE_HIP
        error = hipModuleGetFunction(&module->function, module->module, name);
        if (error == RTC_DRV_SUCCESS && schedule.stages == 2) {
            error = hipModuleGetFunction(&module->finalize, module->module, "ggml_fused_reduce_finalize");
        }
#else
        error = cuModuleGetFunction(&module->function, module->module, name);
        if (error == RTC_DRV_SUCCESS && schedule.stages == 2) {
            error = cuModuleGetFunction(&module->finalize, module->module, "ggml_fused_reduce_finalize");
        }
#endif
    }

    if (error != RTC_DRV_SUCCESS) {
        GGML_LOG_WARN("%s: %s %s: %s\n", RTC_LOG_TAG, state.target.c_str(), stage, rtc_drv_error_string(error));
        return nullptr;
    }

    const uint32_t block_threads = schedule.threads * rtc_rows_per_block(schedule);
    for (auto function : {module->function, module->finalize}) {
        if (!function) {
            continue;
        }

        int registers = -1;
        int local = -1;
        int shared = -1;
        int threads = -1;
        int blocks = -1;

#ifdef GGML_USE_HIP
        const auto reg_error = hipFuncGetAttribute(&registers, HIP_FUNC_ATTRIBUTE_NUM_REGS, function);
        const auto local_error = hipFuncGetAttribute(&local, HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, function);
        const auto shared_error = hipFuncGetAttribute(&shared, HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, function);
        const auto thread_error = hipFuncGetAttribute(&threads, HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, function);
        const auto occupancy_error = hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, function, block_threads, 0);
#else
        const auto reg_error = cuFuncGetAttribute(&registers, CU_FUNC_ATTRIBUTE_NUM_REGS, function);
        const auto local_error = cuFuncGetAttribute(&local, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, function);
        const auto shared_error = cuFuncGetAttribute(&shared, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, function);
        const auto thread_error = cuFuncGetAttribute(&threads, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, function);
        const auto occupancy_error = cuOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, function, block_threads, 0);
#endif
        if (reg_error != RTC_DRV_SUCCESS || local_error != RTC_DRV_SUCCESS || shared_error != RTC_DRV_SUCCESS ||
            thread_error != RTC_DRV_SUCCESS || occupancy_error != RTC_DRV_SUCCESS) {
            GGML_LOG_WARN("%s: resource query unavailable; using static limits\n", RTC_LOG_TAG);
        }

        if (block_threads > uint32_t(state.max_threads) ||
            (thread_error == RTC_DRV_SUCCESS && threads < int(block_threads)) ||
            (shared_error == RTC_DRV_SUCCESS && (shared < 0 || size_t(shared) > state.max_shared)) ||
            (occupancy_error == RTC_DRV_SUCCESS && blocks <= 0)) {
            GGML_LOG_WARN("%s: unsafe kernel resources\n", RTC_LOG_TAG);
            return nullptr;
        }

        GGML_LOG_DEBUG("%s: loaded %s load_us=%lld registers=%d local=%d shared=%d max_threads=%d blocks=%d\n",
                       RTC_LOG_TAG, state.target.c_str(), (long long) (ggml_time_us() - start), registers, local, shared, threads, blocks);

        if (!rtc_force() && ((local_error == RTC_DRV_SUCCESS && local > 0) ||
            (program.reduction.value < 0 && occupancy_error == RTC_DRV_SUCCESS && blocks < 2))) {
            return nullptr;
        }
    }

    return module;
}

static bool rtc_costly_producer(const ggml_fusion_program & program) {
    int count = 0;
    bool silu = false;
    for (int i = 0; i < program.count; ++i) {
        if (program.values[i].domain == 1) {
            ++count;
            silu |= program.values[i].op == GGML_OP_UNARY && program.values[i].unary == GGML_UNARY_OP_SILU;
        }
    }

    return silu || count > 4;
}

static bool rtc_profitable(const ggml_fusion_program & program, uint64_t n, bool costly, const ggml_fusion_schedule & schedule) {
    if (rtc_force()) {
        return true;
    }

    if (program.reduction.value >= 0) {
        if (rtc_normalizes(program)) {
            if (program.reduction.count >= 2 || rtc_has_row_broadcast(program)) {
                return true;
            }
            if (program.count < 3 && program.outputs < 2 && program.values[program.count - 1].op != GGML_OP_SCALE) {
                return false;
            }
        }

        return !costly || (!rtc_normalizes(program) && (schedule.stages == 2 || program.ne[0] <= 256));
    }

    if (program.count < 2) {
        return false;
    }

    if (program.count == 2 && program.values[0].op == GGML_OP_UNARY && program.values[1].op == GGML_OP_MUL) {
        const auto unary = program.values[0].unary;
        if (unary == GGML_UNARY_OP_SILU || unary == GGML_UNARY_OP_SIGMOID || unary == GGML_UNARY_OP_SOFTPLUS ||
            unary == GGML_UNARY_OP_GELU || unary == GGML_UNARY_OP_GELU_ERF || unary == GGML_UNARY_OP_GELU_QUICK) {
            return true;
        }
    }

    if (!program.indexed || program.count >= 3) {
        return true;
    }

    uint64_t bytes = 0;
    for (int i = 0; i < program.count; ++i) {
        bool stored = false;
        for (int o = 0; o < program.outputs; ++o) {
            stored |= program.roots[o] == i;
        }

        if (!stored) {
            const uint64_t size = ggml_type_size(program.values[i].type);
            if (n > (UINT64_MAX - bytes) / size) {
                return true;
            }

            bytes += n * size;
        }
    }

    return bytes >= 65536;
}

static bool rtc_select_schedule(const ggml_fusion_program & program, uint64_t n, int device, ggml_fusion_schedule & schedule) {
    schedule.kind = program.indexed ? GGML_FUSION_SCHEDULE_POINTWISE_INDEXED : GGML_FUSION_SCHEDULE_POINTWISE_FLAT;
    uint64_t columns = n;
    uint64_t rows = 1;
    bool costly = false;

    if (program.reduction.value >= 0) {
        schedule.wave = ggml_cuda_info().devices[device].warp_size;
        if (schedule.wave != 32 && schedule.wave != 64) {
            return false;
        }

        if (program.reduction.axes == 1) {
            columns = program.ne[0];
            rows = n / columns;
        }

        costly = program.reduction.axes == 1 && rows < uint64_t(ggml_cuda_info().devices[device].nsm) &&
            rtc_costly_producer(program);

        schedule.kind = rtc_normalizes(program) ? GGML_FUSION_SCHEDULE_NORMALIZE_ROWS : GGML_FUSION_SCHEDULE_REDUCE_ROWS;
        schedule.threads = columns <= 256 ? schedule.wave : 256;
        if (program.reduction.axes == 1 && schedule.threads == schedule.wave) {
            schedule.tile = 128 / schedule.wave;
            while (schedule.tile > rows) {
                schedule.tile /= 2;
            }
        }

        if (!rtc_normalizes(program) && costly) {
            if (columns <= 256) {
                while (schedule.threads < columns) {
                    schedule.threads *= 2;
                }
                schedule.tile = 1;
            } else if (rows <= 4096 / ((columns - 1) / 128 + 1)) {
                schedule.kind = GGML_FUSION_SCHEDULE_REDUCE_TWO_STAGE;
                schedule.threads = 128;
                schedule.tile = 128;
                schedule.stages = 2;
                schedule.scratch = 16384;
            }
        }

        if (program.reduction.axes == 15 && n > 4096) {
            schedule.kind = GGML_FUSION_SCHEDULE_REDUCE_TWO_STAGE;
            schedule.tile = 4096;
            schedule.stages = 2;
            schedule.scratch = 16384;
        }

        if (!rtc_normalizes(program) && program.reduction.axes == 1 && columns <= 32) {
            // Keep adjacent rows in adjacent lanes for transposed inputs.
            for (int k = 0; k < program.inputs; ++k) {
                const auto & access = program.accesses[k];
                if (access.domain == 1 && access.ne[0] > 1 && access.ne[1] > 1 &&
                    access.nb[1] == sizeof(float) && access.nb[0] >= access.ne[1]*sizeof(float)) {
                    schedule.threads = 1;
                    schedule.tile = 128;
                    break;
                }
            }
        }
    }

    if (program.reduction.value < 0) {
        schedule.tile = 4;
        if (!program.indexed) {
            bool f32 = true;
            for (int k = 0; k < program.inputs; ++k) {
                f32 &= program.accesses[k].type == GGML_TYPE_F32;
            }
            for (int k = 0; k < program.outputs; ++k) {
                f32 &= program.stores[k].type == GGML_TYPE_F32;
            }
            if (f32 && (program.inputs > 2 || (program.inputs == 2 && n < (1 << 21)))) {
                schedule.tile = 2;
            }
        } else {
            while (program.ne[0] % schedule.tile) {
                schedule.tile /= 2;
            }
            for (int k = 0; k < program.inputs; ++k) {
                const auto & access = program.accesses[k];
                if (access.ne[0] == 1) {
                    continue;
                }
                if (access.nb[0] != ggml_type_size(access.type)) {
                    schedule.tile = 1;
                    break;
                }
                while (access.ne[0] % schedule.tile) {
                    schedule.tile /= 2;
                }
            }
        }
    }

    return rtc_profitable(program, n, costly, schedule);
}

static int rtc_launch(ggml_backend_cuda_context & ctx, const ggml_fusion_program & program,
                      const ggml_fusion_schedule & schedule, ggml_cuda_rtc_binding & binding, const rtc_module & module) {
    auto & state = *ctx.rtc_fusion;
    float * & partial = state.partial[ctx.curr_stream_no];

    if (program.reduction.value >= 0) {
        unsigned long long columns = program.reduction.axes == 1 ? uint64_t(program.ne[0]) : binding.n;
        unsigned long long rows = binding.n / columns;
        unsigned long long partials = schedule.stages == 2 ? (columns - 1) / schedule.tile + 1 : 0;

        void * args[3 + GGML_FUSION_MAX_OUTPUTS + GGML_FUSION_MAX_INPUTS + GGML_FUSION_MAX_PARAMS];
        const int first_stage = schedule.stages == 2 ? 1 : 0;
        const int last_stage = schedule.stages == 2 ? 2 : 0;

        for (int stage = first_stage; stage <= last_stage; ++stage) {
            int arg = 0;
            if (stage == 1) {
                args[arg++] = &partial;
            } else {
                for (int k = 0; k < program.outputs; ++k) {
                    args[arg++] = &binding.outputs[k];
                }
            }

            for (int k = 0; k < program.inputs; ++k) {
                if (!stage || program.accesses[k].domain == stage) {
                    args[arg++] = &binding.inputs[k];
                }
            }

            if (stage == 2) {
                args[arg++] = &partial;
                args[arg++] = &partials;
                args[arg++] = &columns;
            } else if (stage == 1) {
                args[arg++] = program.reduction.axes == 1 ? &columns : &binding.n;
            } else {
                args[arg++] = &rows;
                args[arg++] = &columns;
            }

            for (int k = 0; k < program.params; ++k) {
                if (!stage || rtc_parameter_domain(program, k, stage)) {
                    args[arg++] = &binding.params[k];
                }
            }

            unsigned int blocks;
            unsigned int grid_rows = 1;
            if (stage == 1) {
                blocks = unsigned(partials);
                grid_rows = unsigned(rows);
            } else if (stage == 2) {
                blocks = unsigned(rows);
            } else {
                blocks = unsigned(std::min((rows - 1) / rtc_rows_per_block(schedule) + 1, 65535ULL));
            }

            const rtc_drv_function_t function = stage == 2 ? module.finalize : module.function;
            const uint32_t row_tile = stage ? 1 : rtc_rows_per_block(schedule);
#ifdef GGML_USE_HIP
            rtc_drv_check(hipModuleLaunchKernel(function, blocks, grid_rows, 1, schedule.threads, row_tile, 1, 0, ctx.stream(), args, nullptr));
#else
            rtc_drv_check(cuLaunchKernel(function, blocks, grid_rows, 1, schedule.threads, row_tile, 1, 0, (CUstream) ctx.stream(), args, nullptr));
#endif
        }

        return program.count - 1;
    }

    void * args[1 + GGML_FUSION_MAX_OUTPUTS + GGML_FUSION_MAX_INPUTS + GGML_FUSION_MAX_PARAMS];
    int arg = 0;
    for (int k = 0; k < program.outputs; ++k) {
        args[arg++] = &binding.outputs[k];
    }

    for (int k = 0; k < program.inputs; ++k) {
        args[arg++] = &binding.inputs[k];
    }

    args[arg++] = &binding.n;
    for (int k = 0; k < program.params; ++k) {
        args[arg++] = &binding.params[k];
    }

    const uint64_t elements_per_block = uint64_t(schedule.threads) * std::max(schedule.tile, 1U);
    const unsigned int blocks = unsigned(std::min((binding.n - 1) / elements_per_block + 1, 65535ULL));
#ifdef GGML_USE_HIP
    rtc_drv_check(hipModuleLaunchKernel(module.function, blocks, 1, 1, schedule.threads, 1, 1, 0, ctx.stream(), args, nullptr));
#else
    rtc_drv_check(cuLaunchKernel(module.function, blocks, 1, 1, schedule.threads, 1, 1, 0, (CUstream) ctx.stream(), args, nullptr));
#endif

    return program.count - 1;
}

int ggml_cuda_rtc_fusion_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, int node_idx, bool allow_compile, int min_count, int max_count) {
    if (!ggml_cuda_rtc_fusion_enabled()) {
        return 0;
    }

    if (!allow_compile) {
        if (!ctx.rtc_fusion || !ctx.rtc_fusion->capture_plan) {
            return 0;
        }

        auto & state = *ctx.rtc_fusion;
        const auto & actions = state.capture_plan->actions;
        while (state.capture_action < actions.size() && actions[state.capture_action].start < node_idx) {
            ++state.capture_action;
        }

        if (state.capture_action == actions.size() || actions[state.capture_action].start != node_idx) {
            return 0;
        }

        const size_t index = state.capture_action;
        const auto & action = actions[index];
        if (action.program.count < min_count || action.stream != ctx.curr_stream_no) {
            return 0;
        }

        ++state.capture_action;
        return rtc_launch(ctx, action.program, action.schedule, state.bindings[index], *action.module);
    }

    if (ctx.rtc_fusion && node_idx < ctx.rtc_fusion->pending_until) {
        return 0;
    }

    ggml_fusion_region region;
    ggml_fusion_program program;
    ggml_cuda_rtc_binding binding;
    ggml_cgraph slice = *graph;
    int available = std::min(graph->n_nodes - node_idx, GGML_FUSION_MAX_VALUES);
    if (max_count > 0) {
        available = std::min(available, max_count);
    }
    slice.n_nodes = ggml_cuda_fusion_stream_end(ctx, graph, node_idx, node_idx + available - 1);

    for (;;) {
        if (!ggml_fusion_build(&slice, node_idx, region, program) || program.count < min_count) {
            return 0;
        }

        if (rtc_reduction_preferred(graph, region, program)) {
            return 0;
        }

        if (rtc_bind(graph, ctx.device, region, program, binding)) {
            break;
        }

        slice.n_nodes = node_idx + region.count - 1;
    }

    ggml_fusion_schedule schedule;
    if (!rtc_select_schedule(program, binding.n, ctx.device, schedule)) {
        return 0;
    }

    ggml_fusion_cache_key key;
    if (!rtc_make_key(program, schedule, key)) {
        return 0;
    }

    try {
        if ((!ctx.rtc_fusion || !ctx.rtc_fusion->initialization_attempted) && !rtc_initialize(ctx)) {
            return 0;
        }
    } catch (const std::exception & error) {
        GGML_LOG_WARN("HIPRTC fusion: initialization: %s\n", error.what());
        return 0;
    }

    auto & state = *ctx.rtc_fusion;
    if (!state.ready) {
        return 0;
    }

    if (state.identity.size > sizeof(key.bytes) - key.size) {
        return 0;
    }

    std::memcpy(key.bytes + key.size, state.identity.bytes, state.identity.size);
    key.size += state.identity.size;

    ggml_cuda_set_device(ctx.device);
    auto entry = state.cache.find(key);
    if (entry == state.cache.end()) {
        if (state.cache.size() >= 256 || state.code_bytes >= RTC_CACHE_BYTES) {
            return 0;
        }

        try {
            auto artifact = rtc_artifact_get(state, key, program, schedule, state.retry);
            if (!artifact) {
                state.pending_until = region.members[region.count - 1] + 1;
                return 0;
            }

            const auto status = artifact->state.load(std::memory_order_acquire);
            if (status == GGML_CUDA_RTC_COMPILE_COMPILING) {
                state.pending_until = region.members[region.count - 1] + 1;
                if (state.recording && std::find(state.pending.begin(), state.pending.end(), artifact) == state.pending.end()) {
                    if (!rtc_reserve(ctx, state.pending, state.pending.size() + 1)) {
                        state.recording = false;
                    } else {
                        state.pending.push_back(artifact);
                    }
                }

                return 0;
            }

            entry = state.cache.emplace(key, nullptr).first;
            if (status == GGML_CUDA_RTC_COMPILE_READY && artifact->code.size() <= RTC_CACHE_BYTES - state.code_bytes) {
                entry->second = rtc_load(state, *artifact, program, schedule);
                if (entry->second) {
                    state.code_bytes += artifact->code.size();
                }
            }
        } catch (const std::exception & error) {
            GGML_LOG_WARN("HIPRTC fusion: module setup: %s\n", error.what());
            return 0;
        }
    }

    if (!entry->second) {
        state.pending_until = region.members[region.count - 1] + 1;
        return 0;
    }

    const int stream = ctx.curr_stream_no;
    if (schedule.stages == 2 && !state.scratch_attempted[stream]) {
        ggml_cuda_rtc_setup_guard setup;
        state.scratch_attempted[stream] = true;
        const auto error = cudaMalloc(&state.partial[stream], size_t(schedule.scratch));
        if (error != cudaSuccess) {
            GGML_LOG_WARN("%s: reduction scratch: %s\n", RTC_LOG_TAG, cudaGetErrorString(error));
        }
    }

    if (schedule.stages == 2 && !state.partial[stream]) {
        return 0;
    }

    const int skipped = rtc_launch(ctx, program, schedule, binding, *entry->second);

    try {
        rtc_record_action(ctx, graph, region, program, schedule, key, entry->second);
    } catch (const std::exception & error) {
        GGML_LOG_WARN("HIPRTC fusion: capture plan: %s\n", error.what());
        state.recording = false;
        state.actions.clear();
    }

    return skipped;
}

void ggml_cuda_rtc_fusion_alloc_deps(const ggml_cgraph * graph, ggml_backend_graph_optimize_params * params) {
    if (!ggml_cuda_rtc_fusion_enabled()) {
        return;
    }

    for (int i = 0; i < graph->n_nodes; ++i) {
        ggml_fusion_region region;
        ggml_fusion_program program;
        if (!ggml_fusion_build(graph, i, region, program) || program.count < 2 || !rtc_normalizes(program) ||
            (program.count == 2 && program.values[1].op != GGML_OP_SCALE) || rtc_reduction_preferred(graph, region, program)) {
            continue;
        }

        auto * until = graph->nodes[region.members[region.count - 1]];
        for (int k = 0; k < program.inputs; ++k) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(region.inputs[k]), until);
        }

        i += region.count - 1;
    }
}

void ggml_cuda_rtc_fusion_free(ggml_backend_cuda_context & ctx) {
    delete ctx.rtc_fusion;
    ctx.rtc_fusion = nullptr;
}
