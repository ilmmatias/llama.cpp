#include "ggml-fusion.h"
#include "ggml-impl.h"

#include <climits>
#include <cstring>

static bool fusion_binary(ggml_op op) {
    return op == GGML_OP_ADD || op == GGML_OP_SUB || op == GGML_OP_MUL || op == GGML_OP_DIV || op == GGML_OP_GLU;
}

static bool fusion_normalizes_op(ggml_op op) {
    return op == GGML_OP_RMS_NORM || op == GGML_OP_L2_NORM || op == GGML_OP_NORM;
}

static bool fusion_reduces(const ggml_tensor * node) {
    return node->op == GGML_OP_SUM_ROWS || node->op == GGML_OP_MEAN || node->op == GGML_OP_SUM || fusion_normalizes_op(node->op);
}

static bool fusion_reshape(const ggml_tensor * node) {
    return node->op == GGML_OP_RESHAPE && node->src[0] && !node->src[1] &&
           node->view_src == node->src[0] && node->view_offs == 0 &&
           node->type == node->src[0]->type &&
           ggml_is_contiguous(node) && ggml_is_contiguous(node->src[0]) &&
           ggml_nelements(node) == ggml_nelements(node->src[0]);
}

static int fusion_sources(const ggml_tensor * node) {
    switch (node->op) {
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV: return 2;
        case GGML_OP_GLU:
            if (!node->src[1]) {
                return 0;
            }
            switch (ggml_get_glu_op(node)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP: return 2;
                default: return 0;
            }
        case GGML_OP_RESHAPE:
        case GGML_OP_SCALE:
        case GGML_OP_CONT:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_CLAMP:
        case GGML_OP_RMS_NORM:
        case GGML_OP_L2_NORM:
        case GGML_OP_NORM:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
        case GGML_OP_SUM: return 1;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(node)) {
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK: return 1;
                default: return 0;
            }
        default: return 0;
    }
}

static bool fusion_layout(const ggml_tensor * tensor, uint64_t & n) {
    if (!tensor || (tensor->type != GGML_TYPE_F32 && tensor->type != GGML_TYPE_F16 && tensor->type != GGML_TYPE_BF16)) {
        return false;
    }

    const size_t element = ggml_type_size(tensor->type);

    n = 1;
    size_t span = element;
    int order[4] = {0, 1, 2, 3};
    for (int d = 0; d < 4; ++d) {
        if (tensor->ne[d] <= 0 || n > uint64_t(INT64_MAX) / uint64_t(tensor->ne[d]) ||
            tensor->nb[d] % element || (tensor->ne[d] > 1 && !tensor->nb[d]) ||
            uint64_t(tensor->ne[d] - 1) > (SIZE_MAX - span) / (tensor->nb[d] ? tensor->nb[d] : 1)) {
            return false;
        }

        n *= uint64_t(tensor->ne[d]);
        span += size_t(tensor->ne[d] - 1) * tensor->nb[d];
    }

    if (n > SIZE_MAX / element) {
        return false;
    }

    for (int d = 1; d < 4; ++d) {
        for (int j = d; j > 0 && tensor->nb[order[j]] < tensor->nb[order[j - 1]]; --j) {
            const int previous = order[j - 1];
            order[j - 1] = order[j];
            order[j] = previous;
        }
    }

    span = element;
    for (int d : order) {
        if (tensor->ne[d] > 1) {
            if (tensor->nb[d] < span) {
                return false;
            }

            span += size_t(tensor->ne[d] - 1) * tensor->nb[d];
        }
    }

    return true;
}

static bool fusion_dense(const ggml_tensor * tensor, const ggml_tensor * shape, uint64_t & n) {
    return fusion_layout(tensor, n) && ggml_are_same_shape(tensor, shape) && ggml_is_contiguous(tensor);
}

static bool fusion_reduction_input(const ggml_tensor * node, const ggml_tensor * shape, uint64_t & n) {
    const auto * input = node->src[0];

    if (fusion_normalizes_op(node->op)) {
        return fusion_layout(input, n) && ggml_are_same_shape(input, shape) && input->nb[0] == sizeof(float);
    }

    return fusion_dense(input, shape, n);
}

static ggml_fusion_access fusion_access(const ggml_tensor * tensor) {
    ggml_fusion_access access;
    access.type = tensor->type;

    for (int d = 0; d < 4; ++d) {
        access.ne[d] = tensor->ne[d];
        access.nb[d] = tensor->nb[d];
    }

    return access;
}

static bool fusion_source(const ggml_tensor * source, const ggml_tensor * node, int slot, uint64_t & n, bool allow_src0_broadcast = false) {
    if (!fusion_layout(source, n)) {
        return false;
    }

    if (node->op == GGML_OP_RESHAPE) {
        return fusion_reshape(node);
    }

    if (node->op == GGML_OP_GLU) {
        return ggml_are_same_shape(source, node) && ggml_is_contiguous(source);
    }

    if (fusion_binary(node->op) && (slot == 1 || allow_src0_broadcast)) {
        for (int d = 0; d < 4; ++d) {
            if (node->ne[d] % source->ne[d]) {
                return false;
            }
        }

        return true;
    }
    return ggml_are_same_shape(source, node) && (fusion_binary(node->op) || node->op == GGML_OP_CONT ||
        (node->op == GGML_OP_UNARY && ggml_is_contiguous_1(source)) || ggml_is_contiguous(source));
}

static bool fusion_types(const ggml_tensor * node) {
    const auto a = node->src[0]->type;

    if (node->op == GGML_OP_GLU) {
        return a == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32;
    }

    if (fusion_binary(node->op)) {
        const auto b = node->src[1]->type;
        return (a == GGML_TYPE_F32 && b != GGML_TYPE_BF16 && node->type == GGML_TYPE_F32) ||
            (a == GGML_TYPE_F16 && (b == GGML_TYPE_F16 || b == GGML_TYPE_F32) &&
                (node->type == GGML_TYPE_F16 || (b == GGML_TYPE_F32 && node->type == GGML_TYPE_F32))) ||
            (a == GGML_TYPE_BF16 && (b == GGML_TYPE_BF16 || b == GGML_TYPE_F32) && node->type == GGML_TYPE_BF16);
    }

    return node->type == a && (node->op != GGML_OP_SCALE || a != GGML_TYPE_F16) &&
        (node->op != GGML_OP_CLAMP || a != GGML_TYPE_BF16);
}

static int fusion_member(const ggml_cgraph * graph, int start, int count, const ggml_tensor * tensor) {
    for (int i = 0; i < count; ++i) {
        if (graph->nodes[start + i] == tensor) {
            return i;
        }
    }

    return -1;
}

struct fusion_builder {
    const ggml_cgraph * graph;
    int start;
    int count;
    ggml_fusion_region & region;
    ggml_fusion_program & program;
    int references[GGML_FUSION_MAX_VALUES];
    bool visiting[GGML_FUSION_MAX_VALUES] = {};
    const uint8_t * domains = nullptr;
    const bool * row_scalars = nullptr;

    int visit(int member) {
        if (references[member] >= 0) {
            return references[member];
        }

        if (visiting[member]) {
            return -1;
        }

        visiting[member] = true;

        const auto * node = graph->nodes[start + member];
        ggml_fusion_value value;
        value.op = node->op;
        value.type = node->type;
        value.domain = domains ? domains[member] : 0;
        value.row_scalar = row_scalars ? row_scalars[member] : false;
        if (node->op == GGML_OP_UNARY) {
            value.unary = ggml_get_unary_op(node);
        } else if (node->op == GGML_OP_GLU) {
            value.glu = ggml_get_glu_op(node);
        }

        const bool glu_swapped = node->op == GGML_OP_GLU && ggml_get_op_params_i32(node, 1) != 0;
        for (int s = 0; s < fusion_sources(node); ++s) {
            const auto * source = node->src[glu_swapped ? (1 - s) : s];
            const int internal = fusion_member(graph, start, count, source);
            if (internal >= 0) {
                if (internal >= member) {
                    return -1;
                }

                value.src[s] = visit(internal);
                if (value.src[s] < 0) {
                    return -1;
                }

                continue;
            }

            int depth = 0;
            for (const auto * ancestor = source->view_src; ancestor; ancestor = ancestor->view_src) {
                if (++depth > 64 || fusion_member(graph, start, count, ancestor) >= 0) {
                    return -1;
                }
            }

            auto access = fusion_access(source);
            access.domain = fusion_reduces(node) ? uint8_t(value.domain > 1 ? value.domain - 1 : 1) : value.domain;
            const auto * shape = fusion_reduces(node) ? source : node;
            for (int d = 0; d < 4; ++d) {
                if (source->ne[d] != shape->ne[d]) {
                    access.repeat |= 1 << d;
                }
            }

            int slot = 0;
            while (slot < program.inputs &&
                   (region.inputs[slot] != source || program.accesses[slot].repeat != access.repeat ||
                    program.accesses[slot].domain != access.domain)) {
                ++slot;
            }

            if (slot == program.inputs) {
                if (slot == GGML_FUSION_MAX_INPUTS) {
                    return -1;
                }

                region.inputs[slot] = source;
                program.accesses[slot] = access;
                program.indexed |= access.repeat || !ggml_is_contiguous(source);
                ++program.inputs;
            }

            value.src[s] = -1 - slot;
        }

        int params = 0;
        int param_offset = 0;
        if (fusion_normalizes_op(node->op) || node->op == GGML_OP_LEAKY_RELU) {
            params = 1;
        } else if (node->op == GGML_OP_SCALE || node->op == GGML_OP_CLAMP) {
            params = 2;
        } else if (node->op == GGML_OP_GLU) {
            if (value.glu == GGML_GLU_OP_SWIGLU_OAI) {
                params = 2;
                param_offset = 2;
            } else if (value.glu == GGML_GLU_OP_SWIGLU_CLAMP) {
                params = 1;
                param_offset = 3;
            }
        }
        if (params) {
            if (program.params + params > GGML_FUSION_MAX_PARAMS) {
                return -1;
            }

            value.param = program.params;
            for (int p = 0; p < params; ++p) {
                region.parameters[program.params] = node;
                region.parameter_slots[program.params] = param_offset + p;
                region.params[program.params++] = ggml_get_op_params_f32(node, param_offset + p);
            }
        }

        const int reference = program.count++;
        program.values[reference] = value;
        references[member] = reference;
        visiting[member] = false;

        return reference;
    }
};

static bool fusion_connected(const uint32_t * connections, int count) {
    static_assert(GGML_FUSION_MAX_VALUES < 32, "fusion connectivity needs one bit per value");
    const uint32_t mask = (UINT32_C(1) << count) - 1;
    uint32_t reached = 1;
    uint32_t pending = 1;
    while (pending && reached != mask) {
        uint32_t next = 0;
        for (int i = 0; i < count; ++i) {
            if (pending & (UINT32_C(1) << i)) {
                next |= connections[i];
            }
        }
        pending = next & mask & ~reached;
        reached |= pending;
    }
    return reached == mask;
}

static bool fusion_liveness(const ggml_fusion_program & program) {
    int input_last[GGML_FUSION_MAX_INPUTS] = {};
    int value_last[GGML_FUSION_MAX_VALUES] = {};

    for (int i = 0; i < program.count; ++i) {
        const auto & value = program.values[i];
        const int sources = fusion_binary(value.op) ? 2 : 1;
        value_last[i] = i;
        for (int s = 0; s < sources; ++s) {
            const int reference = value.src[s];
            if (reference < 0) {
                input_last[-1 - reference] = i;
            } else {
                value_last[reference] = i;
            }
        }
    }

    for (int i = 0; i < program.outputs; ++i) {
        value_last[program.roots[i]] = program.count;
    }

    if (program.inputs > 24) {
        return false;
    }

    for (int i = 0; i < program.count; ++i) {
        int live = 1;
        for (int k = 0; k < program.inputs; ++k) {
            live += input_last[k] >= i;
        }

        for (int j = 0; j < i; ++j) {
            live += value_last[j] >= i;
        }

        if (live > 24) {
            return false;
        }
    }

    return true;
}

static bool fusion_mark_domain(const ggml_cgraph * graph, int start, int count, int member,
                               int reduction, uint8_t domain, uint8_t * domains) {
    if (member == reduction && domain == 2) {
        domains[member] = 2;
        return true;
    }

    if (domains[member]) {
        return domains[member] == domain;
    }

    domains[member] = domain;
    const auto * node = graph->nodes[start + member];
    for (int s = 0; s < fusion_sources(node); ++s) {
        const int source = fusion_member(graph, start, count, node->src[s]);
        if (source >= member || (source >= 0 && !fusion_mark_domain(graph, start, count, source, reduction, domain, domains))) {
            return false;
        }
    }

    return true;
}

bool ggml_fusion_build(const ggml_cgraph * graph, int start, ggml_fusion_region & region, ggml_fusion_program & program) {
    region = {};
    program = {};
    if (!graph || start < 0 || start >= graph->n_nodes) {
        return false;
    }

    ggml_op ops[GGML_FUSION_MAX_VALUES];
    int count = 0;
    uint64_t n;
    const ggml_tensor * row_shape = fusion_reduces(graph->nodes[start]) ? graph->nodes[start]->src[0] : graph->nodes[start];
    const ggml_tensor * shape = row_shape;
    int reductions[GGML_FUSION_MAX_REDUCTIONS] = {};
    int n_reductions = 0;
    bool row_broadcast = false;
    while (count < GGML_FUSION_MAX_VALUES && count < graph->n_nodes - start) {
        const auto * node = graph->nodes[start + count];
        const int sources = fusion_sources(node);
        if (node->op == GGML_OP_RESHAPE) {
            if (count == 0 || !fusion_reshape(node) || !(node->flags & GGML_TENSOR_FLAG_COMPUTE) ||
                fusion_member(graph, start, count, node->src[0]) < 0 ||
                ggml_nelements(node) != ggml_nelements(shape) ||
                (n_reductions > 0 && node->ne[0] != shape->ne[0])) {
                break;
            }
            if (n_reductions == 0) {
                row_shape = node;
            }
            shape = node;
            ops[count++] = node->op;
            continue;
        }

        if (fusion_reduces(node)) {
            uint64_t elements;
            const bool norm = fusion_normalizes_op(node->op);
            if (n_reductions >= GGML_FUSION_MAX_REDUCTIONS || row_broadcast ||
                (n_reductions > 0 && (!norm || !fusion_normalizes_op(graph->nodes[start + reductions[0]]->op))) ||
                node->type != GGML_TYPE_F32 || !node->src[0] ||
                node->src[0]->type != GGML_TYPE_F32 || !fusion_reduction_input(node, shape, elements) ||
                (node->op == GGML_OP_SUM ? elements > 16777216 : node->src[0]->ne[0] > (norm ? 32768 : 4096))) {
                break;
            }

            if (!norm && fusion_sources(node->src[0]) &&
                fusion_member(graph, start, count, node->src[0]) < 0) {
                break;
            }

            reductions[n_reductions++] = count;
            shape = node;
        }

        bool allow_src0_bcast = false;
        if (!row_broadcast && n_reductions == 1 &&
            (graph->nodes[start + reductions[0]]->op == GGML_OP_SUM_ROWS ||
             graph->nodes[start + reductions[0]]->op == GGML_OP_MEAN) &&
            fusion_binary(node->op) && node->op != GGML_OP_GLU &&
            row_shape->ne[0] > 1 && node->type == GGML_TYPE_F32 &&
            fusion_dense(node, row_shape, n)) {
            const int s0 = fusion_member(graph, start, count, node->src[0]);
            const int s1 = fusion_member(graph, start, count, node->src[1]);
            const bool has_scalar_src = (s0 >= reductions[0] && node->src[0]->ne[0] == 1) ||
                                        (s1 >= reductions[0] && node->src[1]->ne[0] == 1);
            if (has_scalar_src) {
                row_broadcast = true;
                shape = node;
                allow_src0_bcast = (s0 >= reductions[0] && node->src[0]->ne[0] == 1);
            }
        }

        const bool inplace_view = node->view_src && node->view_offs == 0 && node->view_src == node->src[0];
        if (!sources || !(node->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            (node->view_src && !fusion_normalizes_op(node->op) && !inplace_view) ||
            !fusion_dense(node, shape, n)) {
            break;
        }

        bool valid = true;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (s < sources) {
                valid = valid && (fusion_reduces(node) ? s == 0 : fusion_source(node->src[s], node, s, n, allow_src0_bcast));
            } else {
                valid = valid && node->src[s] == nullptr;
            }
        }

        if (!valid || !fusion_types(node)) {
            break;
        }

        ops[count++] = node->op;
    }

    // Reuse topology while shorter prefixes are tried; excluded nodes cannot connect a prefix.
    const int candidates = count;
    uint32_t connections[GGML_FUSION_MAX_VALUES] = {};
    int uses[GGML_FUSION_MAX_VALUES] = {};
    for (int i = 0; i < candidates; ++i) {
        const auto * a = graph->nodes[start + i];
        for (int j = 0; j < i; ++j) {
            const auto * b = graph->nodes[start + j];
            bool connected = false;
            for (int s = 0; s < fusion_sources(a); ++s) {
                if (a->src[s] == b) {
                    ++uses[j];
                    connected = true;
                }
                for (int t = 0; t < fusion_sources(b); ++t) {
                    connected |= b->src[t] == a || b->src[t] == a->src[s];
                }
            }
            if (connected) {
                connections[i] |= UINT32_C(1) << j;
                connections[j] |= UINT32_C(1) << i;
            }
        }
    }

    for (; count >= 2; --count) {
        if (count < candidates) {
            const auto * removed = graph->nodes[start + count];
            for (int i = 0; i < count; ++i) {
                for (int s = 0; s < fusion_sources(removed); ++s) {
                    uses[i] -= removed->src[s] == graph->nodes[start + i];
                }
            }
        }
        const int last = start + count - 1;
        int real_ops = 0;
        for (int i = 0; i < count; ++i) {
            real_ops += graph->nodes[start + i]->op != GGML_OP_RESHAPE;
        }
        if (real_ops < 2) {
            continue;
        }

        int n_red = 0;
        while (n_red < n_reductions && reductions[n_red] < count) {
            ++n_red;
        }
        const int reduced = n_red > 0 ? reductions[0] : -1;
        bool has_row_broadcast = false;
        if (n_red == 1 && (graph->nodes[start + reduced]->op == GGML_OP_SUM_ROWS ||
                           graph->nodes[start + reduced]->op == GGML_OP_MEAN)) {
            for (int i = reduced + 1; i < count; ++i) {
                if (graph->nodes[start + i]->ne[0] == row_shape->ne[0] && row_shape->ne[0] > 1) {
                    has_row_broadcast = true;
                    break;
                }
            }
        }
        const bool is_norm_like = n_red > 0 && (fusion_normalizes_op(graph->nodes[start + reduced]->op) || has_row_broadcast);

        // Allow horizontal multi-branch fusion for pure pointwise and pure row-normalization regions;
        // keep connectivity required for scalar/row SUM/MEAN reductions.
        if (n_red > 0 && !is_norm_like && !fusion_connected(connections, count)) {
            continue;
        }

        region = {};
        program = {};
        region.count = count;
        for (int i = 0; i < count; ++i) {
            region.members[i] = start + i;
            region.uses[i] = uses[i];
        }

        bool valid = true;
        for (int i = 0; i < count; ++i) {
            const auto * node = graph->nodes[start + i];
            const bool is_reshape = node->op == GGML_OP_RESHAPE;
            if ((node->flags & GGML_TENSOR_FLAG_OUTPUT) || (node->view_src && !is_reshape) ||
                ggml_node_get_use_count(graph, start + i) > region.uses[i] || region.uses[i] == 0) {
                // Deduplicate zero-copy RESHAPE alias of an already-recorded output.
                int dup = -1;
                if (is_reshape) {
                    for (int o = 0; o < program.outputs; ++o) {
                        if (region.outputs[o] == node->src[0]) {
                            dup = o;
                            break;
                        }
                    }
                }
                if (dup >= 0) {
                    region.outputs[dup] = node;
                    region.output_indices[dup] = start + i;
                    program.stores[dup] = fusion_access(node);
                    continue;
                }
                if (program.outputs == GGML_FUSION_MAX_OUTPUTS) {
                    valid = false;
                    break;
                }

                const int slot = program.outputs++;
                region.outputs[slot] = node;
                region.output_indices[slot] = start + i;
                program.stores[slot] = fusion_access(node);
            }
        }

        uint8_t domains[GGML_FUSION_MAX_VALUES] = {};
        bool row_scalars[GGML_FUSION_MAX_VALUES] = {};
        if (valid && n_red > 0) {
            const auto * first_reduce = graph->nodes[start + reductions[0]];
            if (has_row_broadcast) {
                // Row-reduce (SUM_ROWS / MEAN) -> per-row scalar ops -> broadcast back to full row.
                for (int i = 0; valid && i < count; ++i) {
                    const auto * node = graph->nodes[start + i];
                    if (i < reduced) {
                        domains[i] = 1;
                    } else if (i == reduced) {
                        domains[i] = 2;
                        row_scalars[i] = true;
                    } else if (node->ne[0] == 1) {
                        domains[i] = 2;
                        row_scalars[i] = true;
                        // Per-row scalar ops must only depend on internal row_scalar values (no external loads).
                        for (int s = 0; s < fusion_sources(node); ++s) {
                            const int src_m = fusion_member(graph, start, count, node->src[s]);
                            if (src_m < 0 || !row_scalars[src_m]) {
                                valid = false;
                            }
                        }
                    } else {
                        domains[i] = 2;
                        row_scalars[i] = false;
                    }
                }
                for (int k = 0; valid && k < program.outputs; ++k) {
                    const int m = region.output_indices[k] - start;
                    if (row_scalars[m]) {
                        valid = false;
                    }
                    program.stores[k].domain = domains[m];
                }
                uint64_t elements;
                valid = valid && fusion_reduction_input(first_reduce, first_reduce->src[0], elements);
            } else if (fusion_normalizes_op(first_reduce->op)) {
                // Multi-stage row normalization: assign domains 1 .. n_red + 1.
                // Live-out outputs and F16/BF16 pointwise inputs/outputs are permitted.
                for (int i = 0; valid && i < count; ++i) {
                    const auto * node = graph->nodes[start + i];
                    int red_idx = -1;
                    for (int r = 0; r < n_red; ++r) {
                        if (reductions[r] == i) {
                            red_idx = r;
                            break;
                        }
                    }
                    if (red_idx >= 0) {
                        valid = node->type == GGML_TYPE_F32;
                        domains[i] = uint8_t(red_idx + 2);
                        const int src_m = fusion_member(graph, start, count, node->src[0]);
                        valid = valid && (src_m < 0 || domains[src_m] <= uint8_t(red_idx + 1));
                    } else {
                        uint8_t d = 1;
                        for (int s = 0; s < fusion_sources(node); ++s) {
                            const int src_m = fusion_member(graph, start, count, node->src[s]);
                            if (src_m >= 0) {
                                if (src_m >= i) {
                                    valid = false;
                                } else if (domains[src_m] > d) {
                                    d = domains[src_m];
                                }
                            }
                        }
                        domains[i] = d;
                    }
                }
                // Backward domain sinking: push non-reduction nodes not feeding an earlier reduction
                // to the latest safe domain (e.g. SIGMOID(gate) in RMS_NORM->MUL->SIGMOID->MUL
                // sinks from domain 1 to domain 2 so Pass 0 never computes it).
                for (int i = count - 1; valid && i >= 0; --i) {
                    bool is_red = false;
                    for (int r = 0; r < n_red; ++r) {
                        if (reductions[r] == i) {
                            is_red = true;
                            break;
                        }
                    }
                    if (is_red) {
                        continue;
                    }
                    uint8_t min_cons = uint8_t(n_red + 1);
                    for (int c = i + 1; c < count; ++c) {
                        const auto * cons = graph->nodes[start + c];
                        bool uses_i = false;
                        for (int s = 0; s < fusion_sources(cons); ++s) {
                            if (cons->src[s] == graph->nodes[start + i]) {
                                uses_i = true;
                                break;
                            }
                        }
                        if (!uses_i) {
                            continue;
                        }
                        uint8_t req = domains[c];
                        for (int r = 0; r < n_red; ++r) {
                            if (reductions[r] == c) {
                                req = uint8_t(r + 1);
                                break;
                            }
                        }
                        if (req < min_cons) {
                            min_cons = req;
                        }
                    }
                    if (min_cons > domains[i]) {
                        domains[i] = min_cons;
                    }
                }
                for (int k = 0; valid && k < program.outputs; ++k) {
                    program.stores[k].domain = domains[region.output_indices[k] - start];
                }
                for (int r = 0; valid && r < n_red; ++r) {
                    uint64_t elements;
                    const auto * red_node = graph->nodes[start + reductions[r]];
                    valid = fusion_reduction_input(red_node, red_node->src[0], elements);
                }
            } else {
                const int producer = fusion_member(graph, start, count, first_reduce->src[0]);
                valid = producer < 0 || fusion_mark_domain(graph, start, count, producer, reduced, 1, domains);
                for (int k = 0; valid && k < program.outputs; ++k) {
                    valid = fusion_mark_domain(graph, start, count, region.output_indices[k] - start, reduced, 2, domains);
                    program.stores[k].domain = 2;
                }

                int producers = 0;
                for (int i = 0; valid && i < count; ++i) {
                    const auto * node = graph->nodes[start + i];
                    valid = domains[i] && node->type == GGML_TYPE_F32;
                    if (domains[i] == 1) {
                        ++producers;
                        valid = valid && !(node->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                            ggml_node_get_use_count(graph, start + i) == region.uses[i] && region.uses[i] > 0;
                    }
                }

                uint64_t elements;
                valid = valid && fusion_reduction_input(first_reduce, first_reduce->src[0], elements);
                if (valid && first_reduce->op == GGML_OP_SUM && elements > 4096 && producers < 2) {
                    valid = false;
                }
            }
        }

        if (!valid || !ggml_can_fuse_subgraph_ext(graph, region.members, count, ops,
                                                region.output_indices, program.outputs)) {
            continue;
        }

        const auto * domain_shape = reduced >= 0 ? graph->nodes[start + reduced]->src[0] : graph->nodes[last];
        fusion_layout(domain_shape, region.n);
        for (int d = 0; d < 4; ++d) {
            program.ne[d] = domain_shape->ne[d];
        }

        fusion_builder builder {graph, start, count, region, program, {}, {}, reduced >= 0 ? domains : nullptr, has_row_broadcast ? row_scalars : nullptr};
        for (int & reference : builder.references) {
            reference = -1;
        }

        for (int k = 0; k < program.outputs; ++k) {
            const int root = builder.visit(region.output_indices[k] - start);
            if (root < 0) {
                valid = false;
                break;
            }

            program.roots[k] = root;
        }

        // If any RESHAPE changed ne[0..3], ensure indexed accesses are shape-invariant.
        if (valid && program.indexed) {
            bool reshaped = false;
            for (int i = 0; i < count; ++i) {
                if (!row_scalars[i] && !ggml_are_same_shape(graph->nodes[start + i], domain_shape)) {
                    reshaped = true;
                    break;
                }
            }
            if (reshaped) {
                if (n_red == 0) {
                    valid = false;
                } else {
                    for (int k = 0; k < program.inputs; ++k) {
                        const auto & acc = program.accesses[k];
                        const bool flat = !acc.repeat && acc.ne[0] == domain_shape->ne[0] &&
                                          ggml_is_contiguous(region.inputs[k]);
                        const bool col_only = (acc.ne[0] == 1 || acc.ne[0] == domain_shape->ne[0]) &&
                                              acc.ne[1] == 1 && acc.ne[2] == 1 && acc.ne[3] == 1;
                        if (!flat && !col_only) {
                            valid = false;
                            break;
                        }
                    }
                }
            }
        }

        if (valid && n_red > 0) {
            program.reduction.count = n_red;
            for (int r = 0; r < n_red; ++r) {
                const int ref = builder.references[reductions[r]];
                if (ref < 0) {
                    valid = false;
                    break;
                }
                program.reduction.values[r] = ref;
            }
            program.reduction.value = program.reduction.values[0];
            program.reduction.axes = graph->nodes[start + reductions[0]]->op == GGML_OP_SUM ? 15 : 1;
            if (!is_norm_like) {
                for (int k = 0; k < program.inputs; ++k) {
                    const auto & access = program.accesses[k];
                    if (access.type != GGML_TYPE_F32) {
                        valid = false;
                    }
                }
            }
        }

        if (valid && program.count == count && fusion_liveness(program)) {
            return true;
        }
    }

    return false;
}

bool ggml_fusion_make_key(const ggml_fusion_program & program, const ggml_fusion_schedule & schedule, ggml_fusion_cache_key & key) {
    key = {};
    bool valid = true;
    auto put = [&](uint64_t value, size_t bytes) {
        if (bytes > sizeof(key.bytes) - key.size) {
            valid = false;
            return;
        }

        for (size_t i = 0; i < bytes; ++i) {
            key.bytes[key.size++] = uint8_t(value >> (8 * i));
        }
    };

    if (program.count < 2 || program.count > GGML_FUSION_MAX_VALUES ||
        program.inputs < 0 || program.inputs > GGML_FUSION_MAX_INPUTS ||
        program.outputs < 1 || program.outputs > GGML_FUSION_MAX_OUTPUTS ||
        program.params < 0 || program.params > GGML_FUSION_MAX_PARAMS) {
        return false;
    }

    put(6, 4);
    put(program.count, 4);
    put(program.inputs, 4);
    put(program.outputs, 4);
    put(program.params, 4);
    put(program.indexed, 1);
    if (program.indexed) {
        for (int d = 0; d < 4; ++d) {
            put(program.ne[d], 8);
        }
    }

    for (int i = 0; i < program.count; ++i) {
        const auto & value = program.values[i];
        put(value.op, 4);
        if (value.op == GGML_OP_UNARY) {
            put(value.unary, 4);
        } else if (value.op == GGML_OP_GLU) {
            put(value.glu, 4);
        }
        put(value.type, 4);
        put(value.src[0], 4);
        if (fusion_binary(value.op)) {
            put(value.src[1], 4);
        }

        if (value.param >= 0) {
            put(value.param, 4);
        }

        put(value.domain, 1);
        put(value.row_scalar, 1);
    }

    for (int i = 0; i < program.inputs; ++i) {
        const auto & access = program.accesses[i];
        put(access.type, 4);
        put(access.repeat, 1);
        put(access.domain, 1);
        if (program.indexed) {
            for (int d = 0; d < 4; ++d) {
                put(access.ne[d], 8);
                put(access.nb[d], 8);
            }
        }
    }

    for (int i = 0; i < program.outputs; ++i) {
        put(program.roots[i], 4);
        put(program.stores[i].type, 4);
        put(program.stores[i].domain, 1);
    }

    put(program.reduction.count, 4);
    for (int r = 0; r < program.reduction.count; ++r) {
        put(program.reduction.values[r], 4);
    }
    put(program.reduction.axes, 1);
    put(program.reduction.accumulator, 4);

    put(schedule.kind, 4);
    put(schedule.threads, 4);
    put(schedule.wave, 4);
    put(schedule.tile, 4);
    put(schedule.stages, 4);
    put(schedule.scratch, 8);

    return valid;
}
