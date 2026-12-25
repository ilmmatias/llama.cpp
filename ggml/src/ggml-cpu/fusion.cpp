#include "fusion.h"
#include "ggml-fusion.h"
#include "ggml-impl.h"

#include <llvm/Config/llvm-config.h>
#include <llvm/ExecutionEngine/ObjectCache.h>
#include <llvm/ExecutionEngine/Orc/CompileUtils.h>
#include <llvm/ExecutionEngine/Orc/ExecutionUtils.h>
#include <llvm/ExecutionEngine/Orc/LLJIT.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/MD5.h>
#include <llvm/Support/Path.h>
#include <llvm/Support/TargetSelect.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace {

// Emit vector IR without relying on C++ auto-vectorization.
constexpr unsigned fusion_width          = 8;
constexpr size_t   fusion_cache_capacity = 128;

using fusion_kernel = void (*)(const float * const *, float * const *, const float *, uint64_t, uint64_t);

bool fusion_is_norm_op(ggml_op op) {
    return op == GGML_OP_RMS_NORM || op == GGML_OP_L2_NORM || op == GGML_OP_NORM;
}

bool fusion_has_row_broadcast(const ggml_fusion_program & program) {
    return program.reduction.count == 1 &&
           (program.values[program.reduction.values[0]].op == GGML_OP_SUM_ROWS ||
            program.values[program.reduction.values[0]].op == GGML_OP_MEAN) &&
           program.values[program.reduction.values[0]].row_scalar;
}

bool fusion_normalizes(const ggml_fusion_program & program) {
    return program.reduction.count > 0 &&
           (fusion_is_norm_op(program.values[program.reduction.values[0]].op) || fusion_has_row_broadcast(program));
}

bool fusion_is_reduction_value(const ggml_fusion_program & program, int j) {
    for (int r = 0; r < program.reduction.count; ++r) {
        if (program.reduction.values[r] == j) {
            return true;
        }
    }
    return false;
}

bool fusion_supported_op(ggml_op op, ggml_unary_op unary) {
    switch (op) {
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_GLU:
        case GGML_OP_SCALE:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_CLAMP:
        case GGML_OP_CONT:
        case GGML_OP_RESHAPE:
        case GGML_OP_RMS_NORM:
        case GGML_OP_L2_NORM:
        case GGML_OP_NORM:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
            return true;
        case GGML_OP_UNARY:
            return unary == GGML_UNARY_OP_NEG || unary == GGML_UNARY_OP_ABS || unary == GGML_UNARY_OP_RELU ||
                   unary == GGML_UNARY_OP_SILU || unary == GGML_UNARY_OP_SIGMOID || unary == GGML_UNARY_OP_SOFTPLUS ||
                   unary == GGML_UNARY_OP_SGN || unary == GGML_UNARY_OP_STEP || unary == GGML_UNARY_OP_EXP ||
                   unary == GGML_UNARY_OP_EXPM1 || unary == GGML_UNARY_OP_ELU || unary == GGML_UNARY_OP_HARDSWISH ||
                   unary == GGML_UNARY_OP_HARDSIGMOID || unary == GGML_UNARY_OP_TANH ||
                   unary == GGML_UNARY_OP_GELU || unary == GGML_UNARY_OP_GELU_ERF || unary == GGML_UNARY_OP_GELU_QUICK;
        default:
            return false;
    }
}

bool fusion_supported(const ggml_fusion_program & program) {
    if (program.reduction.count > 0 && !fusion_normalizes(program)) {
        return false;
    }

    for (int i = 0; i < program.inputs; ++i) {
        if (program.accesses[i].type != GGML_TYPE_F32) {
            return false;
        }
    }

    for (int i = 0; i < program.count; ++i) {
        const auto & value = program.values[i];

        if (value.type != GGML_TYPE_F32 || !fusion_supported_op(value.op, value.unary)) {
            return false;
        }
    }

    return true;
}

// Each iteration loads all inputs before storing, so matching flat in-place bindings are safe.
// Shifted overlaps can create dependencies between iterations.
bool fusion_bindings_valid(const ggml_fusion_region & region, const ggml_fusion_program & program) {
    if (!region.n || region.n > std::numeric_limits<size_t>::max() / sizeof(float)) {
        return false;
    }

    auto valid = [](const ggml_tensor * tensor) {
        return tensor->type == GGML_TYPE_F32 &&
               tensor->data &&
               uintptr_t(tensor->data) % alignof(float) == 0 &&
               uintptr_t(tensor->data) <= std::numeric_limits<uintptr_t>::max() - ggml_nbytes(tensor);
    };

    auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const uintptr_t x = uintptr_t(a->data);
        const uintptr_t y = uintptr_t(b->data);

        return x < y + ggml_nbytes(b) && y < x + ggml_nbytes(a);
    };

    for (int i = 0; i < program.inputs; ++i) {
        if (!valid(region.inputs[i])) {
            return false;
        }
    }

    for (int i = 0; i < program.outputs; ++i) {
        const auto * output = region.outputs[i];
        if (!valid(output) || !ggml_is_contiguous(output) || uint64_t(ggml_nelements(output)) != region.n) {
            return false;
        }

        for (int j = 0; j < program.inputs; ++j) {
            const auto * input = region.inputs[j];
            if (overlaps(output, input)) {
                if (output->data != input->data || !ggml_is_contiguous(input) || !ggml_are_same_shape(output, input)) {
                    return false;
                }
                if (program.reduction.count > 1) {
                    const uint8_t d_out = program.stores[i].domain;
                    const uint8_t d_in  = program.accesses[j].domain;
                    if (d_out <= uint8_t(program.reduction.count)) {
                        const int red_val = program.reduction.values[d_out - 1];
                        if (d_in != d_out || program.roots[i] != program.values[red_val].src[0]) {
                            return false;
                        }
                    }
                }
                for (int v = program.roots[i] + 1; v < program.count; ++v) {
                    if (program.values[v].src[0] == -1 - j || program.values[v].src[1] == -1 - j) {
                        return false;
                    }
                }
            }
        }

        for (int j = 0; j < i; ++j) {
            if (overlaps(region.outputs[i], region.outputs[j])) {
                return false;
            }
        }
    }

    return true;
}

bool fusion_flat_access(const ggml_fusion_access & access) {
    size_t stride = sizeof(float);
    for (int d = 0; d < 4; ++d) {
        if (access.ne[d] > 1 && access.nb[d] != stride) {
            return false;
        }
        stride *= size_t(access.ne[d]);
    }
    return access.repeat == 0;
}

ggml_fusion_program fusion_kernel_program(const ggml_fusion_program & program) {
    if (fusion_normalizes(program)) {
        return program;
    }

    bool periodic = false;
    for (int i = 0; i < program.inputs; ++i) {
        const auto & access = program.accesses[i];
        if (fusion_flat_access(access)) {
            continue;
        }
        if (access.ne[1] != 1 || access.ne[2] != 1 || access.ne[3] != 1) {
            return program;
        }
        periodic |= access.ne[0] > 1;
    }

    // Flat, scalar and repeated-row addressing does not depend on the number of rows.
    // Bindings are checked against the original layouts before this code-only normalization.
    auto normalized = program;
    normalized.indexed = periodic;
    normalized.ne[0] = periodic ? program.ne[0] : 1;
    for (int d = 1; d < 4; ++d) {
        normalized.ne[d] = 1;
    }
    for (int i = 0; i < program.inputs; ++i) {
        const auto & source = program.accesses[i];
        auto & access = normalized.accesses[i];
        const bool flat = fusion_flat_access(source);
        access.repeat = flat ? 0 : 1;
        access.ne[0] = flat ? 1 : source.ne[0];
        access.nb[0] = flat || source.ne[0] == 1 ? sizeof(float) : source.nb[0];
        for (int d = 1; d < 4; ++d) {
            access.ne[d] = 1;
            access.nb[d] = sizeof(float);
        }
    }
    return normalized;
}

std::pair<uint64_t, size_t> fusion_linear_access(const ggml_fusion_access & access, const int64_t * ne) {
    uint64_t span = 1;
    size_t step = 0;
    bool first = true;
    for (int d = 0; d < 4; ++d) {
        if (ne[d] == 1) {
            continue;
        }
        const size_t current = access.ne[d] == 1 ? 0 : access.nb[d] / sizeof(float);
        if (!first && ((step != 0 && span > std::numeric_limits<size_t>::max() / step) || current != step * span)) {
            break;
        }
        if (first) {
            step = current;
            first = false;
        }
        span *= uint64_t(access.ne[d] == 1 ? ne[d] : access.ne[d]);
        if (access.ne[d] > 1 && access.ne[d] != ne[d]) {
            break;
        }
    }
    return {span, step};
}

llvm::PointerType * fusion_pointer_type(llvm::Type * element) {
#if LLVM_VERSION_MAJOR >= 15
    return llvm::PointerType::getUnqual(element->getContext());
#else
    return llvm::PointerType::getUnqual(element);
#endif
}

std::unique_ptr<llvm::Module> fusion_module(const ggml_fusion_program & program, llvm::LLVMContext & context, const llvm::DataLayout & layout, const std::string & name) {
    auto module = std::make_unique<llvm::Module>(name, context);
    module->setDataLayout(layout);

    llvm::IRBuilder<> b(context);

    auto * f32      = b.getFloatTy();
    auto * fp       = fusion_pointer_type(f32);
    auto * fpp      = fusion_pointer_type(fp);
    auto * type     = llvm::FunctionType::get(b.getVoidTy(), {fpp, fpp, fp, b.getInt64Ty(), b.getInt64Ty()}, false);
    auto * function = llvm::Function::Create(type, llvm::Function::ExternalLinkage, name, *module);

    auto * entry       = llvm::BasicBlock::Create(context, "entry",       function);
    auto * vector_test = llvm::BasicBlock::Create(context, "vector.test", function);
    auto * vector_body = llvm::BasicBlock::Create(context, "vector.body", function);
    auto * scalar_test = llvm::BasicBlock::Create(context, "scalar.test", function);
    auto * scalar_body = llvm::BasicBlock::Create(context, "scalar.body", function);
    auto * done        = llvm::BasicBlock::Create(context, "done",        function);

    b.SetInsertPoint(entry);

    std::vector<llvm::Value *> inputs, outputs, params;

    for (int i = 0; i < program.inputs; ++i) {
        inputs.push_back(b.CreateLoad(fp, b.CreateInBoundsGEP(fp, function->getArg(0), b.getInt64(i))));
    }

    for (int i = 0; i < program.outputs; ++i) {
        outputs.push_back(b.CreateLoad(fp, b.CreateInBoundsGEP(fp, function->getArg(1), b.getInt64(i))));
    }

    for (int i = 0; i < program.params; ++i) {
        params.push_back(b.CreateLoad(f32, b.CreateInBoundsGEP(f32, function->getArg(2), b.getInt64(i))));
    }

    auto emit_unary_libm = [&](const char * fn_name, llvm::Value * x, unsigned width) -> llvm::Value * {
        auto * fn_ty = llvm::FunctionType::get(f32, {f32}, false);
        auto fn = module->getOrInsertFunction(fn_name, fn_ty);
        if (width == 1) {
            return b.CreateCall(fn, {x});
        }
        llvm::Value * res = llvm::UndefValue::get(llvm::FixedVectorType::get(f32, width));
        for (unsigned lane = 0; lane < width; ++lane) {
            auto * elem = b.CreateExtractElement(x, b.getInt64(lane));
            auto * call = b.CreateCall(fn, {elem});
            res = b.CreateInsertElement(res, call, b.getInt64(lane));
        }
        return res;
    };

    auto emit_op = [&](const ggml_fusion_value & op, llvm::Value * x, llvm::Value * y, unsigned width) -> llvm::Value * {
        llvm::Type * value_type = width == 1 ? f32 : llvm::FixedVectorType::get(f32, width);
        auto splat = [&](llvm::Value * value) -> llvm::Value * {
            return width == 1 ? value : b.CreateVectorSplat(width, value);
        };
        auto fconst = [&](float c) -> llvm::Value * {
            return splat(llvm::ConstantFP::get(f32, c));
        };

        switch (op.op) {
            case GGML_OP_ADD: return b.CreateFAdd(x, y);
            case GGML_OP_SUB:  return b.CreateFSub(x, y);
            case GGML_OP_MUL:  return b.CreateFMul(x, y);
            case GGML_OP_DIV:  return b.CreateFDiv(x, y);
            case GGML_OP_SCALE: {
                auto * product = b.CreateFMul(x, splat(params[op.param]));
                auto * bias    = params[op.param + 1];
                return b.CreateSelect(b.CreateFCmpOEQ(bias, llvm::ConstantFP::get(f32, 0)), product, b.CreateFAdd(product, splat(bias)));
            }
            case GGML_OP_CLAMP: {
                auto * lo    = splat(params[op.param]);
                auto * hi    = splat(params[op.param + 1]);
                auto * upper = b.CreateSelect(b.CreateFCmpOLT(x, hi), x, hi);
                return b.CreateSelect(b.CreateFCmpOGT(upper, lo), upper, lo);
            }
            case GGML_OP_SQR:  return b.CreateFMul(x, x);
            case GGML_OP_SQRT: return b.CreateUnaryIntrinsic(llvm::Intrinsic::sqrt, x);
            case GGML_OP_LOG:  return emit_unary_libm("logf", x, width);
            case GGML_OP_SIN:  return emit_unary_libm("sinf", x, width);
            case GGML_OP_COS:  return emit_unary_libm("cosf", x, width);
            case GGML_OP_LEAKY_RELU: {
                auto * zero = llvm::Constant::getNullValue(value_type);
                return b.CreateSelect(b.CreateFCmpOGT(x, zero), x, b.CreateFMul(splat(params[op.param]), x));
            }
            case GGML_OP_GLU: {
                auto * zero = llvm::Constant::getNullValue(value_type);
                switch (op.glu) {
                    case GGML_GLU_OP_REGLU:
                        return b.CreateFMul(b.CreateSelect(b.CreateFCmpOGT(x, zero), x, zero), y);
                    case GGML_GLU_OP_GEGLU: {
                        auto * x2 = b.CreateFMul(x, x);
                        auto * inner = b.CreateFMul(fconst(0.79788456080286535587989211986876f),
                            b.CreateFMul(x, b.CreateFAdd(fconst(1.0f), b.CreateFMul(fconst(0.044715f), x2))));
                        auto * g = b.CreateFMul(b.CreateFMul(fconst(0.5f), x), b.CreateFAdd(fconst(1.0f), emit_unary_libm("tanhf", inner, width)));
                        return b.CreateFMul(g, y);
                    }
                    case GGML_GLU_OP_SWIGLU: {
                        auto * e = emit_unary_libm("expf", b.CreateFNeg(x), width);
                        return b.CreateFMul(b.CreateFDiv(x, b.CreateFAdd(fconst(1.0f), e)), y);
                    }
                    case GGML_GLU_OP_GEGLU_ERF: {
                        auto * s = fconst(0.70710678118654752440084436210484f);
                        auto * pos = b.CreateFMul(b.CreateFMul(fconst(0.5f), x),
                            b.CreateFAdd(fconst(1.0f), emit_unary_libm("erff", b.CreateFMul(x, s), width)));
                        auto * neg = b.CreateFMul(b.CreateFMul(fconst(0.5f), x),
                            emit_unary_libm("erfcf", b.CreateFMul(b.CreateFNeg(x), s), width));
                        return b.CreateFMul(b.CreateSelect(b.CreateFCmpOLT(x, fconst(-5.5f)), neg, pos), y);
                    }
                    case GGML_GLU_OP_GEGLU_QUICK: {
                        auto * e = emit_unary_libm("expf", b.CreateFMul(fconst(-1.702f), x), width);
                        return b.CreateFMul(b.CreateFDiv(x, b.CreateFAdd(fconst(1.0f), e)), y);
                    }
                    case GGML_GLU_OP_SWIGLU_OAI: {
                        auto * alpha = splat(params[op.param]);
                        auto * lim   = splat(params[op.param + 1]);
                        auto * nlim  = b.CreateFNeg(lim);
                        auto * gx = b.CreateSelect(b.CreateFCmpOLT(x, lim), x, lim);
                        auto * uy = b.CreateSelect(b.CreateFCmpOLT(y, lim), y, lim);
                        uy = b.CreateSelect(b.CreateFCmpOGT(uy, nlim), uy, nlim);
                        auto * e = emit_unary_libm("expf", b.CreateFMul(b.CreateFNeg(gx), alpha), width);
                        return b.CreateFMul(b.CreateFDiv(gx, b.CreateFAdd(fconst(1.0f), e)), b.CreateFAdd(fconst(1.0f), uy));
                    }
                    case GGML_GLU_OP_SWIGLU_CLAMP: {
                        auto * lim  = splat(params[op.param]);
                        auto * nlim = b.CreateFNeg(lim);
                        auto * gx = b.CreateSelect(b.CreateFCmpOLT(x, lim), x, lim);
                        auto * uy = b.CreateSelect(b.CreateFCmpOLT(y, lim), y, lim);
                        uy = b.CreateSelect(b.CreateFCmpOGT(uy, nlim), uy, nlim);
                        auto * e = emit_unary_libm("expf", b.CreateFNeg(gx), width);
                        return b.CreateFMul(b.CreateFDiv(gx, b.CreateFAdd(fconst(1.0f), e)), uy);
                    }
                    default: GGML_ABORT("unsupported CPU fusion GLU op");
                }
            }
            case GGML_OP_CONT:
            case GGML_OP_RESHAPE: return x;
            case GGML_OP_UNARY:
                switch (op.unary) {
                    case GGML_UNARY_OP_NEG: return b.CreateFNeg(x);
                    case GGML_UNARY_OP_ABS: return b.CreateUnaryIntrinsic(llvm::Intrinsic::fabs, x);
                    case GGML_UNARY_OP_RELU: {
                        auto * zero = llvm::Constant::getNullValue(value_type);
                        return b.CreateSelect(b.CreateFCmpOGT(x, zero), x, zero);
                    }
                    case GGML_UNARY_OP_SGN: {
                        auto * zero = llvm::Constant::getNullValue(value_type);
                        auto * neg1 = fconst(-1.0f);
                        auto * pos1 = fconst(1.0f);
                        return b.CreateSelect(b.CreateFCmpOGT(x, zero), pos1, b.CreateSelect(b.CreateFCmpOLT(x, zero), neg1, zero));
                    }
                    case GGML_UNARY_OP_STEP: {
                        auto * zero = llvm::Constant::getNullValue(value_type);
                        return b.CreateSelect(b.CreateFCmpOGT(x, zero), fconst(1.0f), zero);
                    }
                    case GGML_UNARY_OP_EXP: return emit_unary_libm("expf", x, width);
                    case GGML_UNARY_OP_EXPM1: return emit_unary_libm("expm1f", x, width);
                    case GGML_UNARY_OP_ELU: {
                        auto * zero = llvm::Constant::getNullValue(value_type);
                        return b.CreateSelect(b.CreateFCmpOGT(x, zero), x, emit_unary_libm("expm1f", x, width));
                    }
                    case GGML_UNARY_OP_HARDSIGMOID: {
                        auto * zero = llvm::Constant::getNullValue(value_type);
                        auto * t = b.CreateFDiv(b.CreateFAdd(x, fconst(3.0f)), fconst(6.0f));
                        t = b.CreateSelect(b.CreateFCmpOGT(t, zero), t, zero);
                        return b.CreateSelect(b.CreateFCmpOLT(t, fconst(1.0f)), t, fconst(1.0f));
                    }
                    case GGML_UNARY_OP_HARDSWISH: {
                        auto * zero = llvm::Constant::getNullValue(value_type);
                        auto * t = b.CreateFDiv(b.CreateFAdd(x, fconst(3.0f)), fconst(6.0f));
                        t = b.CreateSelect(b.CreateFCmpOGT(t, zero), t, zero);
                        t = b.CreateSelect(b.CreateFCmpOLT(t, fconst(1.0f)), t, fconst(1.0f));
                        return b.CreateFMul(x, t);
                    }
                    case GGML_UNARY_OP_TANH: return emit_unary_libm("tanhf", x, width);
                    case GGML_UNARY_OP_SIGMOID: {
                        auto * e = emit_unary_libm("expf", b.CreateFNeg(x), width);
                        return b.CreateFDiv(fconst(1.0f), b.CreateFAdd(fconst(1.0f), e));
                    }
                    case GGML_UNARY_OP_SILU: {
                        auto * e = emit_unary_libm("expf", b.CreateFNeg(x), width);
                        return b.CreateFDiv(x, b.CreateFAdd(fconst(1.0f), e));
                    }
                    case GGML_UNARY_OP_SOFTPLUS: {
                        auto * e = emit_unary_libm("expf", x, width);
                        auto * sp = emit_unary_libm("logf", b.CreateFAdd(fconst(1.0f), e), width);
                        return b.CreateSelect(b.CreateFCmpOGT(x, fconst(20.0f)), x, sp);
                    }
                    case GGML_UNARY_OP_GELU: {
                        auto * x2 = b.CreateFMul(x, x);
                        auto * inner = b.CreateFMul(fconst(0.79788456080286535587989211986876f),
                            b.CreateFMul(x, b.CreateFAdd(fconst(1.0f), b.CreateFMul(fconst(0.044715f), x2))));
                        auto * th = emit_unary_libm("tanhf", inner, width);
                        return b.CreateFMul(b.CreateFMul(fconst(0.5f), x), b.CreateFAdd(fconst(1.0f), th));
                    }
                    case GGML_UNARY_OP_GELU_QUICK: {
                        auto * e = emit_unary_libm("expf", b.CreateFMul(fconst(-1.702f), x), width);
                        return b.CreateFDiv(x, b.CreateFAdd(fconst(1.0f), e));
                    }
                    case GGML_UNARY_OP_GELU_ERF: {
                        auto * s = fconst(0.70710678118654752440084436210484f);
                        auto * pos = b.CreateFMul(b.CreateFMul(fconst(0.5f), x),
                            b.CreateFAdd(fconst(1.0f), emit_unary_libm("erff", b.CreateFMul(x, s), width)));
                        auto * neg = b.CreateFMul(b.CreateFMul(fconst(0.5f), x),
                            emit_unary_libm("erfcf", b.CreateFMul(b.CreateFNeg(x), s), width));
                        return b.CreateSelect(b.CreateFCmpOLT(x, fconst(-5.5f)), neg, pos);
                    }
                    default: GGML_ABORT("unsupported CPU fusion unary op");
                }
            default: GGML_ABORT("unsupported CPU fusion op");
        }
    };

    auto load_input = [&](int i, llvm::Value * index, unsigned width) -> llvm::Value * {
        llvm::Type * value_type = width == 1 ? f32 : llvm::FixedVectorType::get(f32, width);
        auto splat = [&](llvm::Value * value) -> llvm::Value * {
            return width == 1 ? value : b.CreateVectorSplat(width, value);
        };
        auto * input = inputs[i];
        const auto & access = program.accesses[i];
        if (fusion_flat_access(access)) {
            auto * pointer = b.CreateInBoundsGEP(f32, input, index);
            pointer = b.CreateBitCast(pointer, fusion_pointer_type(value_type));
            return b.CreateAlignedLoad(value_type, pointer, llvm::Align(alignof(float)));
        }
        if (access.ne[0] == 1 && access.ne[1] == 1 && access.ne[2] == 1 && access.ne[3] == 1) {
            return splat(b.CreateAlignedLoad(f32, input, llvm::Align(alignof(float))));
        }
        auto offset_for = [&](llvm::Value * position, bool vector) {
            auto constant = [&](uint64_t value) -> llvm::Value * {
                return vector ? splat(b.getInt64(value)) : b.getInt64(value);
            };
            llvm::Value * offset = constant(0);
            for (int d = 0; d < 4; ++d) {
                if (access.ne[d] > 1) {
                    auto * coordinate = b.CreateURem(position, constant(program.ne[d]));
                    if (access.ne[d] != program.ne[d]) {
                        coordinate = b.CreateURem(coordinate, constant(access.ne[d]));
                    }
                    offset = b.CreateAdd(offset, b.CreateMul(coordinate, constant(access.nb[d] / sizeof(float))));
                }
                if (d != 3) {
                    position = b.CreateUDiv(position, constant(program.ne[d]));
                }
            }
            return offset;
        };
        if (width == 1) {
            auto * pointer = b.CreateInBoundsGEP(f32, input, offset_for(index, false));
            return b.CreateAlignedLoad(f32, pointer, llvm::Align(alignof(float)));
        }
        std::vector<llvm::Constant *> lane_values;
        for (unsigned lane = 0; lane < width; ++lane) {
            lane_values.push_back(b.getInt64(lane));
        }
        auto * lanes = llvm::ConstantVector::get(lane_values);
        auto gather = [&](llvm::Value * offset) {
            auto * pointer = b.CreateInBoundsGEP(f32, input, offset);
            auto * mask = llvm::Constant::getAllOnesValue(llvm::FixedVectorType::get(b.getInt1Ty(), width));
            return b.CreateMaskedGather(value_type, pointer, llvm::Align(alignof(float)), mask);
        };
        auto indexed = [&] {
            return gather(offset_for(b.CreateAdd(splat(index), lanes), true));
        };
        const auto linear = fusion_linear_access(access, program.ne);
        if (linear.first < width) {
            return indexed();
        }
        auto * fast  = llvm::BasicBlock::Create(context, "access.linear", function);
        auto * slow  = llvm::BasicBlock::Create(context, "access.indexed", function);
        auto * merge = llvm::BasicBlock::Create(context, "access.merge", function);
        auto * position = b.CreateURem(index, b.getInt64(linear.first));
        b.CreateCondBr(b.CreateICmpULE(position, b.getInt64(linear.first - width)), fast, slow);

        b.SetInsertPoint(fast);
        auto * offset = offset_for(index, false);
        llvm::Value * loaded;
        if (linear.second == 0) {
            auto * pointer = b.CreateInBoundsGEP(f32, input, offset);
            loaded = splat(b.CreateAlignedLoad(f32, pointer, llvm::Align(alignof(float))));
        } else if (linear.second == 1) {
            auto * pointer = b.CreateInBoundsGEP(f32, input, offset);
            pointer = b.CreateBitCast(pointer, fusion_pointer_type(value_type));
            loaded = b.CreateAlignedLoad(value_type, pointer, llvm::Align(alignof(float)));
        } else {
            loaded = gather(b.CreateAdd(splat(offset), b.CreateMul(lanes, splat(b.getInt64(linear.second)))));
        }
        b.CreateBr(merge);

        b.SetInsertPoint(slow);
        auto * boundary = indexed();
        b.CreateBr(merge);

        b.SetInsertPoint(merge);
        auto * value = b.CreatePHI(value_type, 2);
        value->addIncoming(loaded, fast);
        value->addIncoming(boundary, slow);
        return value;
    };

    if (fusion_normalizes(program)) {
        // Multi-stage row normalization: arg3 = begin_row, arg4 = end_row.
        const int K = program.reduction.count;
        const uint64_t cols = uint64_t(program.ne[0]);
        auto * cols_i64 = b.getInt64(cols);
        auto * cols_f32 = llvm::ConstantFP::get(f32, float(cols));

        int cached_out[GGML_FUSION_MAX_REDUCTIONS];
        for (int r = 0; r < K; ++r) { cached_out[r] = -1; }
        for (int r = 1; r < K; ++r) {
            const int red_val = program.reduction.values[r];
            const int red_src = program.values[red_val].src[0];
            if (red_src < 0) continue;
            int found_out = -1;
            for (int o = 0; o < program.outputs; ++o) {
                if (program.roots[o] == red_src && program.stores[o].domain == uint8_t(r + 1)) {
                    found_out = o;
                    break;
                }
            }
            if (found_out < 0) continue;
            bool clean = true;
            for (int j = 0; j < program.count && clean; ++j) {
                if (j == red_val || program.values[j].domain <= uint8_t(r + 1)) continue;
                const auto & val = program.values[j];
                const int nsrc = (val.op == GGML_OP_ADD || val.op == GGML_OP_SUB || val.op == GGML_OP_MUL || val.op == GGML_OP_DIV || val.op == GGML_OP_GLU) ? 2 : 1;
                for (int s = 0; s < nsrc; ++s) {
                    if (val.src[s] >= 0 && program.values[val.src[s]].domain <= uint8_t(r + 1)) {
                        clean = false;
                    }
                }
            }
            if (clean) cached_out[r] = found_out;
        }

        auto * row_test = llvm::BasicBlock::Create(context, "row.test", function);
        auto * row_body = llvm::BasicBlock::Create(context, "row.body", function);
        b.CreateBr(row_test);

        b.SetInsertPoint(row_test);
        auto * row = b.CreatePHI(b.getInt64Ty(), 2);
        row->addIncoming(function->getArg(3), entry);
        b.CreateCondBr(b.CreateICmpULT(row, function->getArg(4)), row_body, done);

        b.SetInsertPoint(row_body);
        auto * row_base = b.CreateMul(row, cols_i64);

        llvm::Value * inv_vals[GGML_FUSION_MAX_REDUCTIONS]  = {};
        llvm::Value * mean_vals[GGML_FUSION_MAX_REDUCTIONS] = {};
        std::vector<llvm::Value *> row_scalar_vals(program.count, nullptr);

        auto emit_stage_values = [&](int start_stage, int max_stage, llvm::Value * idx, unsigned width,
                                     std::vector<llvm::Value *> & values) {
            llvm::Type * value_type = width == 1 ? f32 : llvm::FixedVectorType::get(f32, width);
            auto splat = [&](llvm::Value * v) -> llvm::Value * {
                return width == 1 ? v : b.CreateVectorSplat(width, v);
            };
            std::vector<llvm::Value *> sources(program.inputs, nullptr);
            auto get_src = [&](int ref) -> llvm::Value * {
                if (ref < 0) return sources[-1 - ref];
                if (program.values[ref].row_scalar) return splat(row_scalar_vals[ref]);
                return values[ref];
            };
            auto eval_domain = [&](uint8_t d) {
                for (int k = 0; k < program.inputs; ++k) {
                    if (program.accesses[k].domain == d) {
                        sources[k] = load_input(k, idx, width);
                    }
                }
                for (int j = 0; j < program.count; ++j) {
                    const auto & op = program.values[j];
                    if (op.domain != d || op.row_scalar || fusion_is_reduction_value(program, j)) continue;
                    auto * x = get_src(op.src[0]);
                    const bool bin = op.op == GGML_OP_ADD || op.op == GGML_OP_SUB || op.op == GGML_OP_MUL || op.op == GGML_OP_DIV || op.op == GGML_OP_GLU;
                    auto * y = bin ? get_src(op.src[1]) : nullptr;
                    values[j] = emit_op(op, x, y, width);
                }
            };
            auto apply_norm = [&](int s) {
                const int rv = program.reduction.values[s];
                const auto & op = program.values[rv];
                if (op.row_scalar) return;
                auto * x = get_src(op.src[0]);
                if (op.op == GGML_OP_NORM) {
                    values[rv] = b.CreateFMul(b.CreateFSub(x, splat(mean_vals[s])), splat(inv_vals[s]));
                } else {
                    values[rv] = b.CreateFMul(x, splat(inv_vals[s]));
                }
            };

            if (start_stage > 0) {
                const int c_src = program.values[program.reduction.values[start_stage]].src[0];
                auto * ptr = b.CreateBitCast(b.CreateInBoundsGEP(f32, outputs[cached_out[start_stage]], idx), fusion_pointer_type(value_type));
                values[c_src] = b.CreateAlignedLoad(value_type, ptr, llvm::Align(alignof(float)));
                for (int s = start_stage; s < max_stage; ++s) {
                    apply_norm(s);
                    eval_domain(uint8_t(s + 2));
                }
            } else {
                eval_domain(1);
                for (int s = 0; s < max_stage; ++s) {
                    apply_norm(s);
                    eval_domain(uint8_t(s + 2));
                }
            }
        };

        auto store_output = [&](int o, llvm::Value * val, llvm::Value * idx, unsigned width) {
            llvm::Type * value_type = width == 1 ? f32 : llvm::FixedVectorType::get(f32, width);
            auto * ptr = b.CreateBitCast(b.CreateInBoundsGEP(f32, outputs[o], idx), fusion_pointer_type(value_type));
            b.CreateAlignedStore(val, ptr, llvm::Align(alignof(float)));
        };

        // Passes 0 .. K-1: reduce each norm stage
        auto * vec_ty = llvm::FixedVectorType::get(f32, fusion_width);
        auto * zero_v = llvm::Constant::getNullValue(vec_ty);
        auto * zero_s = llvm::ConstantFP::get(f32, 0.0f);

        for (int r = 0; r < K; ++r) {
            const int red_val = program.reduction.values[r];
            const auto & rv = program.values[red_val];
            const bool is_ln = rv.op == GGML_OP_NORM;
            const bool is_l2 = rv.op == GGML_OP_L2_NORM;
            const bool is_sum_bcast = rv.row_scalar;

            int start_stage = 0;
            for (int c = r - 1; c >= 1; --c) {
                if (cached_out[c] >= 0) {
                    start_stage = c;
                    break;
                }
            }

            auto * pre_bb = b.GetInsertBlock();
            auto * vt = llvm::BasicBlock::Create(context, "red.vtest", function);
            auto * vb = llvm::BasicBlock::Create(context, "red.vbody", function);
            auto * st = llvm::BasicBlock::Create(context, "red.stest", function);
            auto * sb = llvm::BasicBlock::Create(context, "red.sbody", function);
            auto * rd = llvm::BasicBlock::Create(context, "red.done", function);
            b.CreateBr(vt);

            b.SetInsertPoint(vt);
            auto * col_v = b.CreatePHI(b.getInt64Ty(), 2);
            auto * sum_v = b.CreatePHI(vec_ty, 2);
            llvm::PHINode * sm_v = is_ln ? b.CreatePHI(vec_ty, 2) : nullptr;
            col_v->addIncoming(b.getInt64(0), pre_bb);
            sum_v->addIncoming(zero_v, pre_bb);
            if (is_ln) sm_v->addIncoming(zero_v, pre_bb);
            b.CreateCondBr(b.CreateICmpUGE(b.CreateSub(cols_i64, col_v), b.getInt64(fusion_width)), vb, st);

            b.SetInsertPoint(vb);
            auto * idx_v = b.CreateAdd(row_base, col_v);
            std::vector<llvm::Value *> vals_v(program.count, nullptr);
            emit_stage_values(start_stage, r, idx_v, fusion_width, vals_v);
            if (r == 1 && start_stage == 0) {
                for (int o = 0; o < program.outputs; ++o) {
                    if (program.stores[o].domain == 1) store_output(o, vals_v[program.roots[o]], idx_v, fusion_width);
                }
            }
            if (r >= 1) {
                for (int o = 0; o < program.outputs; ++o) {
                    if (program.stores[o].domain == uint8_t(r + 1)) store_output(o, vals_v[program.roots[o]], idx_v, fusion_width);
                }
            }
            llvm::Value * in_v = rv.src[0] < 0 ? load_input(-1 - rv.src[0], idx_v, fusion_width) : vals_v[rv.src[0]];
            auto * next_sum_v = b.CreateFAdd(sum_v, is_sum_bcast ? in_v : b.CreateFMul(in_v, in_v));
            llvm::Value * next_sm_v = is_ln ? b.CreateFAdd(sm_v, in_v) : nullptr;
            auto * next_col_v = b.CreateAdd(col_v, b.getInt64(fusion_width));
            auto * vb_end = b.GetInsertBlock();
            b.CreateBr(vt);
            col_v->addIncoming(next_col_v, vb_end);
            sum_v->addIncoming(next_sum_v, vb_end);
            if (is_ln) sm_v->addIncoming(next_sm_v, vb_end);

            b.SetInsertPoint(st);
            // Horizontal sum of sum_v (and sm_v)
            llvm::Value * init_sum_s = zero_s;
            llvm::Value * init_sm_s  = zero_s;
            for (unsigned lane = 0; lane < fusion_width; ++lane) {
                init_sum_s = b.CreateFAdd(init_sum_s, b.CreateExtractElement(sum_v, b.getInt64(lane)));
                if (is_ln) init_sm_s = b.CreateFAdd(init_sm_s, b.CreateExtractElement(sm_v, b.getInt64(lane)));
            }
            auto * st_pre = b.GetInsertBlock();
            auto * st_loop = llvm::BasicBlock::Create(context, "red.sloop", function);
            b.CreateBr(st_loop);

            b.SetInsertPoint(st_loop);
            auto * col_s = b.CreatePHI(b.getInt64Ty(), 2);
            auto * sum_s = b.CreatePHI(f32, 2);
            llvm::PHINode * sm_s = is_ln ? b.CreatePHI(f32, 2) : nullptr;
            col_s->addIncoming(col_v, st_pre);
            sum_s->addIncoming(init_sum_s, st_pre);
            if (is_ln) sm_s->addIncoming(init_sm_s, st_pre);
            b.CreateCondBr(b.CreateICmpULT(col_s, cols_i64), sb, rd);

            b.SetInsertPoint(sb);
            auto * idx_s = b.CreateAdd(row_base, col_s);
            std::vector<llvm::Value *> vals_s(program.count, nullptr);
            emit_stage_values(start_stage, r, idx_s, 1, vals_s);
            if (r == 1 && start_stage == 0) {
                for (int o = 0; o < program.outputs; ++o) {
                    if (program.stores[o].domain == 1) store_output(o, vals_s[program.roots[o]], idx_s, 1);
                }
            }
            if (r >= 1) {
                for (int o = 0; o < program.outputs; ++o) {
                    if (program.stores[o].domain == uint8_t(r + 1)) store_output(o, vals_s[program.roots[o]], idx_s, 1);
                }
            }
            llvm::Value * in_s = rv.src[0] < 0 ? load_input(-1 - rv.src[0], idx_s, 1) : vals_s[rv.src[0]];
            auto * next_sum_s = b.CreateFAdd(sum_s, is_sum_bcast ? in_s : b.CreateFMul(in_s, in_s));
            llvm::Value * next_sm_s = is_ln ? b.CreateFAdd(sm_s, in_s) : nullptr;
            auto * next_col_s = b.CreateAdd(col_s, b.getInt64(1));
            auto * sb_end = b.GetInsertBlock();
            b.CreateBr(st_loop);
            col_s->addIncoming(next_col_s, sb_end);
            sum_s->addIncoming(next_sum_s, sb_end);
            if (is_ln) sm_s->addIncoming(next_sm_s, sb_end);

            b.SetInsertPoint(rd);
            if (is_sum_bcast) {
                row_scalar_vals[red_val] = rv.op == GGML_OP_MEAN ? b.CreateFDiv(sum_s, cols_f32) : sum_s;
                for (int j = 0; j < program.count; ++j) {
                    const auto & sop = program.values[j];
                    if (!sop.row_scalar || j == red_val) continue;
                    auto * sx = row_scalar_vals[sop.src[0]];
                    const bool sbin = sop.op == GGML_OP_ADD || sop.op == GGML_OP_SUB || sop.op == GGML_OP_MUL || sop.op == GGML_OP_DIV || sop.op == GGML_OP_GLU;
                    auto * sy = sbin ? row_scalar_vals[sop.src[1]] : nullptr;
                    row_scalar_vals[j] = emit_op(sop, sx, sy, 1);
                }
            } else {
                auto * eps = params[rv.param];
                auto * one = llvm::ConstantFP::get(f32, 1.0f);
                if (is_ln) {
                    mean_vals[r] = b.CreateFDiv(sm_s, cols_f32);
                    auto * var = b.CreateFSub(b.CreateFDiv(sum_s, cols_f32), b.CreateFMul(mean_vals[r], mean_vals[r]));
                    inv_vals[r] = b.CreateFDiv(one, b.CreateUnaryIntrinsic(llvm::Intrinsic::sqrt, b.CreateFAdd(var, eps)));
                } else if (is_l2) {
                    auto * eps2 = b.CreateFMul(eps, eps);
                    auto * denom = b.CreateSelect(b.CreateFCmpOGT(sum_s, eps2), sum_s, eps2);
                    inv_vals[r] = b.CreateFDiv(one, b.CreateUnaryIntrinsic(llvm::Intrinsic::sqrt, denom));
                } else {
                    inv_vals[r] = b.CreateFDiv(one, b.CreateUnaryIntrinsic(llvm::Intrinsic::sqrt, b.CreateFAdd(b.CreateFDiv(sum_s, cols_f32), eps)));
                }
            }
        }

        // Final Pass K: apply final norm & store outputs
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

        auto * fin_pre = b.GetInsertBlock();
        auto * fvt = llvm::BasicBlock::Create(context, "fin.vtest", function);
        auto * fvb = llvm::BasicBlock::Create(context, "fin.vbody", function);
        auto * fst = llvm::BasicBlock::Create(context, "fin.stest", function);
        auto * fsb = llvm::BasicBlock::Create(context, "fin.sbody", function);
        auto * rnext = llvm::BasicBlock::Create(context, "row.next", function);
        b.CreateBr(fvt);

        b.SetInsertPoint(fvt);
        auto * fcol_v = b.CreatePHI(b.getInt64Ty(), 2);
        fcol_v->addIncoming(b.getInt64(0), fin_pre);
        b.CreateCondBr(b.CreateICmpUGE(b.CreateSub(cols_i64, fcol_v), b.getInt64(fusion_width)), fvb, fst);

        b.SetInsertPoint(fvb);
        auto * fidx_v = b.CreateAdd(row_base, fcol_v);
        std::vector<llvm::Value *> fvals_v(program.count, nullptr);
        emit_stage_values(final_start, K, fidx_v, fusion_width, fvals_v);
        for (int o = 0; o < program.outputs; ++o) {
            if (output_stored_in_final(o)) store_output(o, fvals_v[program.roots[o]], fidx_v, fusion_width);
        }
        auto * fnext_v = b.CreateAdd(fcol_v, b.getInt64(fusion_width));
        auto * fvb_end = b.GetInsertBlock();
        b.CreateBr(fvt);
        fcol_v->addIncoming(fnext_v, fvb_end);

        b.SetInsertPoint(fst);
        auto * fcol_s = b.CreatePHI(b.getInt64Ty(), 2);
        fcol_s->addIncoming(fcol_v, fvt);
        b.CreateCondBr(b.CreateICmpULT(fcol_s, cols_i64), fsb, rnext);

        b.SetInsertPoint(fsb);
        auto * fidx_s = b.CreateAdd(row_base, fcol_s);
        std::vector<llvm::Value *> fvals_s(program.count, nullptr);
        emit_stage_values(final_start, K, fidx_s, 1, fvals_s);
        for (int o = 0; o < program.outputs; ++o) {
            if (output_stored_in_final(o)) store_output(o, fvals_s[program.roots[o]], fidx_s, 1);
        }
        auto * fnext_s = b.CreateAdd(fcol_s, b.getInt64(1));
        auto * fsb_end = b.GetInsertBlock();
        b.CreateBr(fst);
        fcol_s->addIncoming(fnext_s, fsb_end);

        b.SetInsertPoint(rnext);
        auto * next_row = b.CreateAdd(row, b.getInt64(1));
        b.CreateBr(row_test);
        row->addIncoming(next_row, rnext);

        // Remove unused pointwise blocks so LLVM verifier is happy
        vector_test->eraseFromParent();
        vector_body->eraseFromParent();
        scalar_test->eraseFromParent();
        scalar_body->eraseFromParent();

        b.SetInsertPoint(done);
        b.CreateRetVoid();
        return module;
    }

    auto emit = [&](llvm::Value * index, unsigned width) {
        llvm::Type * value_type = width == 1 ? f32 : llvm::FixedVectorType::get(f32, width);
        std::vector<llvm::Value *> sources;
        for (int i = 0; i < program.inputs; ++i) {
            sources.push_back(load_input(i, index, width));
        }

        std::vector<llvm::Value *> values;
        auto source = [&](int ref) { return ref < 0 ? sources[-1 - ref] : values[ref]; };

        for (int i = 0; i < program.count; ++i) {
            const auto & op = program.values[i];
            auto * x = source(op.src[0]);
            const bool bin = op.op == GGML_OP_ADD || op.op == GGML_OP_SUB || op.op == GGML_OP_MUL || op.op == GGML_OP_DIV || op.op == GGML_OP_GLU;
            auto * y = bin ? source(op.src[1]) : nullptr;
            values.push_back(emit_op(op, x, y, width));
        }

        for (int i = 0; i < program.outputs; ++i) {
            auto * pointer = b.CreateInBoundsGEP(f32, outputs[i], index);
            pointer = b.CreateBitCast(pointer, fusion_pointer_type(value_type));
            b.CreateAlignedStore(values[program.roots[i]], pointer, llvm::Align(alignof(float)));
        }
    };

    b.CreateBr(vector_test);

    b.SetInsertPoint(vector_test);
    auto * vi = b.CreatePHI(b.getInt64Ty(), 2);
    vi->addIncoming(function->getArg(3), entry);
    b.CreateCondBr(b.CreateICmpUGE(b.CreateSub(function->getArg(4), vi), b.getInt64(fusion_width)), vector_body, scalar_test);

    b.SetInsertPoint(vector_body);
    emit(vi, fusion_width);
    auto * next_vector = b.CreateAdd(vi, b.getInt64(fusion_width));
    auto * vector_end = b.GetInsertBlock();
    b.CreateBr(vector_test);
    vi->addIncoming(next_vector, vector_end);

    b.SetInsertPoint(scalar_test);
    auto * si = b.CreatePHI(b.getInt64Ty(), 2);
    si->addIncoming(vi, vector_test);
    b.CreateCondBr(b.CreateICmpULT(si, function->getArg(4)), scalar_body, done);

    b.SetInsertPoint(scalar_body);
    emit(si, 1);
    auto * next_scalar = b.CreateAdd(si, b.getInt64(1));
    b.CreateBr(scalar_test);
    si->addIncoming(next_scalar, scalar_body);

    b.SetInsertPoint(done);
    b.CreateRetVoid();

    return module;
}

std::string fusion_digest(llvm::StringRef bytes) {
    llvm::MD5 hash;
    llvm::MD5::MD5Result result;
    llvm::SmallString<32> text;

    hash.update(bytes);
    hash.final(result);
    llvm::MD5::stringifyResult(result, text);
    return text.str().str();
}

class fusion_object_cache : public llvm::ObjectCache {
    static constexpr size_t max_bytes = 1024 * 1024;
    llvm::SmallString<256> directory;

    std::string path(const llvm::Module * module) const {
        auto result = directory;
        llvm::sys::path::append(result, module->getModuleIdentifier() + ".o");
        return result.str().str();
    }

public:
    fusion_object_cache() {
        const char * value = std::getenv("GGML_CPU_FUSION_CACHE_DIR");
        if (value && std::string(value) == "0") {
            return;
        }

        if (value && *value) {
            directory = value;
        } else if (llvm::sys::path::cache_directory(directory)) {
            llvm::sys::path::append(directory, "llama.cpp", "cpu-fusion");
        }

        if (!directory.empty() && llvm::sys::fs::create_directories(directory, true, llvm::sys::fs::owner_all)) {
            GGML_LOG_WARN("CPU fusion: cannot create cache directory %s\n", directory.c_str());
            directory.clear();
        }
    }

    std::unique_ptr<llvm::MemoryBuffer> getObject(const llvm::Module * module) override {
        if (directory.empty()) {
            return nullptr;
        }

        std::ifstream file(std::filesystem::u8path(path(module)), std::ios::binary | std::ios::ate);
        const std::string header = module->getModuleIdentifier() + "\n";
        const auto size = file.tellg();
        if (!file || size <= std::streamoff(header.size() + 32) || size > std::streamoff(max_bytes)) {
            return nullptr;
        }

        std::string bytes(size_t(size), '\0');
        file.seekg(0);
        if (!file.read(&bytes[0], size)) {
            return nullptr;
        }

        llvm::StringRef code(bytes.data() + header.size() + 32, bytes.size() - header.size() - 32);
        if (bytes.compare(0, header.size(), header) != 0 || bytes.compare(header.size(), 32, fusion_digest(code)) != 0) {
            return nullptr;
        }

        GGML_LOG_DEBUG("CPU fusion: loaded object %s\n", module->getModuleIdentifier().c_str());
        return llvm::MemoryBuffer::getMemBufferCopy(code, module->getModuleIdentifier());
    }

    void notifyObjectCompiled(const llvm::Module * module, llvm::MemoryBufferRef object) override {
        const std::string header = module->getModuleIdentifier() + "\n" + fusion_digest(object.getBuffer());
        if (directory.empty() || object.getBufferSize() > max_bytes - header.size()) {
            return;
        }

        const std::string destination = path(module);
        llvm::SmallString<256> temporary;
        int fd;
        if (llvm::sys::fs::createUniqueFile(destination + ".tmp-%%%%%%", fd, temporary, llvm::sys::fs::OF_None, llvm::sys::fs::owner_read | llvm::sys::fs::owner_write)) {
            return;
        }

        llvm::raw_fd_ostream file(fd, true);
        file << header << object.getBuffer();
        file.close();
        if (file.has_error() || llvm::sys::fs::rename(temporary, destination)) {
            file.clear_error();
            llvm::sys::fs::remove(temporary);
        }
    }
};

class fusion_cache {
    std::mutex                           mutex;
    fusion_object_cache                  objects;
    std::unique_ptr<llvm::orc::LLJIT>    jit;
    std::map<std::string, fusion_kernel> kernels;
    std::string                          target;

public:
    fusion_cache() {
        if (llvm::InitializeNativeTarget() || llvm::InitializeNativeTargetAsmPrinter()) {
            return;
        }

        auto machine = llvm::orc::JITTargetMachineBuilder::detectHost();
        if (!machine) {
            GGML_LOG_WARN("CPU fusion: %s\n", llvm::toString(machine.takeError()).c_str());
            return;
        }

        target = std::string(LLVM_VERSION_STRING) + "\n" + machine->getCPU() + "\n" + machine->getFeatures().getString();

        auto result = llvm::orc::LLJITBuilder()
            .setJITTargetMachineBuilder(std::move(*machine))
            .setCompileFunctionCreator([this](llvm::orc::JITTargetMachineBuilder machine) -> llvm::Expected<std::unique_ptr<llvm::orc::IRCompileLayer::IRCompiler>> {
                auto target = machine.createTargetMachine();
                if (!target) {
                    return target.takeError();
                }

                return std::make_unique<llvm::orc::TMOwningSimpleCompiler>(std::move(*target), &objects);
            }).create();
        if (result) {
            jit = std::move(*result);
            auto gen = llvm::orc::DynamicLibrarySearchGenerator::GetForCurrentProcess(
                jit->getDataLayout().getGlobalPrefix());
            if (gen) {
                jit->getMainJITDylib().addGenerator(std::move(*gen));
            } else {
                GGML_LOG_WARN("CPU fusion: %s\n", llvm::toString(gen.takeError()).c_str());
            }
        } else {
            GGML_LOG_WARN("CPU fusion: %s\n", llvm::toString(result.takeError()).c_str());
        }
    }

    fusion_kernel get(const ggml_fusion_program & program) {
        const auto normalized = fusion_kernel_program(program);
        ggml_fusion_schedule schedule;
        schedule.kind    = fusion_normalizes(normalized) ? GGML_FUSION_SCHEDULE_NORMALIZE_ROWS
                         : normalized.indexed ? GGML_FUSION_SCHEDULE_POINTWISE_INDEXED
                         : GGML_FUSION_SCHEDULE_POINTWISE_FLAT;
        schedule.threads = 1;
        schedule.tile    = fusion_width;

        ggml_fusion_cache_key key;
        if (!ggml_fusion_make_key(normalized, schedule, key)) {
            return nullptr;
        }

        std::string bytes(reinterpret_cast<const char *>(key.bytes), key.size);
        std::lock_guard<std::mutex> lock(mutex);

        const auto found = kernels.find(bytes);
        if (found != kernels.end()) {
            return found->second;
        }

        // Bound executable memory; existing kernels remain valid for active plans.
        if (!jit || kernels.size() == fusion_cache_capacity) {
            return nullptr;
        }

        auto inserted = kernels.emplace(std::move(bytes), nullptr).first;
        auto context  = std::make_unique<llvm::LLVMContext>();
        auto module   = fusion_module(normalized, *context, jit->getDataLayout(), "ggml_cpu_fusion");
#if LLVM_VERSION_MAJOR >= 21
        module->setTargetTriple(jit->getTargetTriple());
#else
        module->setTargetTriple(jit->getTargetTriple().str());
#endif

        // Hash unoptimized IR. Bump the namespace when the ABI or compiler options change.
        std::string ir;
        llvm::raw_string_ostream stream(ir);
        module->print(stream, nullptr);
        stream.flush();

        const std::string name = "ggml_cpu_fusion_" + fusion_digest("cpu-fusion-v4\n" + target + "\n" + inserted->first + "\n" + ir);
        module->getFunction("ggml_cpu_fusion")->setName(name);
        module->setModuleIdentifier(name);

        if (auto object = objects.getObject(module.get())) {
            if (auto error = jit->addObjectFile(std::move(object))) {
                GGML_LOG_WARN("CPU fusion: %s\n", llvm::toString(std::move(error)).c_str());
                return nullptr;
            }
        } else {
            if (llvm::verifyModule(*module, &llvm::errs())) {
                return nullptr;
            }

            llvm::LoopAnalysisManager     loops;
            llvm::FunctionAnalysisManager functions;
            llvm::CGSCCAnalysisManager    cgscc;
            llvm::ModuleAnalysisManager   modules;
            llvm::PassBuilder             passes;

            passes.registerModuleAnalyses(modules);
            passes.registerCGSCCAnalyses(cgscc);
            passes.registerFunctionAnalyses(functions);
            passes.registerLoopAnalyses(loops);
            passes.crossRegisterProxies(loops, functions, cgscc, modules);

            auto pipeline = passes.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O2);
            pipeline.run(*module, modules);

            if (auto error = jit->addIRModule(llvm::orc::ThreadSafeModule(std::move(module), std::move(context)))) {
                GGML_LOG_WARN("CPU fusion: %s\n", llvm::toString(std::move(error)).c_str());
                return nullptr;
            }
        }

        auto symbol = jit->lookup(name);
        if (!symbol) {
            GGML_LOG_WARN("CPU fusion: %s\n", llvm::toString(symbol.takeError()).c_str());
            return nullptr;
        }

#if LLVM_VERSION_MAJOR >= 15
        inserted->second = symbol->toPtr<fusion_kernel>();
#else
        inserted->second = reinterpret_cast<fusion_kernel>(uintptr_t(symbol->getAddress()));
#endif

        return inserted->second;
    }
};

struct fusion_binding {
    fusion_kernel kernel = nullptr;

    std::array<const float *, GGML_FUSION_MAX_INPUTS> inputs  = {};
    std::array<float *, GGML_FUSION_MAX_OUTPUTS>      outputs = {};
    std::array<float, GGML_FUSION_MAX_PARAMS>         params  = {};

    uint64_t n    = 0;
    int      skip = 0;
};

} // namespace

struct ggml_cpu_fusion_plan {
    std::vector<int>            nodes;
    std::vector<fusion_binding> bindings;
};

ggml_cpu_fusion_plan * ggml_cpu_fusion_plan_create(const ggml_cgraph * graph) {
    if (!graph || graph->n_nodes < 2) {
        return nullptr;
    }

    try {
        auto plan = std::make_unique<ggml_cpu_fusion_plan>();
        plan->nodes.resize(graph->n_nodes, -1);

        for (int i = 0; i < graph->n_nodes; ++i) {
            int end = i;
            while (end < graph->n_nodes && end - i < GGML_FUSION_MAX_VALUES) {
                const auto * node = graph->nodes[end];

                if (node->type != GGML_TYPE_F32 || !fusion_supported_op(node->op, node->op == GGML_OP_UNARY ? ggml_get_unary_op(node) : GGML_UNARY_OP_NEG)) {
                    break;
                }

                ++end;
            }

            if (end - i < 2) {
                continue;
            }

            // Keep use counts for consumers outside the candidate window.
            auto window = *graph;
            window.n_nodes = end;

            ggml_fusion_region region;
            ggml_fusion_program program;

            if (!ggml_fusion_build(&window, i, region, program) || !fusion_supported(program) || !fusion_bindings_valid(region, program)) {
                continue;
            }

            static fusion_cache cache;
            auto kernel = cache.get(program);

            if (!kernel) {
                continue;
            }

            fusion_binding binding;
            binding.kernel = kernel;
            binding.n      = fusion_normalizes(program) ? (region.n / uint64_t(program.ne[0])) : region.n;
            binding.skip   = region.count - 1;

            for (int j = 0; j < program.inputs; ++j) {
                binding.inputs[j] = static_cast<const float *>(region.inputs[j]->data);
            }

            for (int j = 0; j < program.outputs; ++j) {
                binding.outputs[j] = static_cast<float *>(region.outputs[j]->data);
            }

            std::copy_n(region.params, program.params, binding.params.begin());
            plan->nodes[i] = int(plan->bindings.size());
            plan->bindings.push_back(binding);

            i += binding.skip;
        }

        return plan->bindings.empty() ? nullptr : plan.release();
    } catch (const std::exception & error) {
        GGML_LOG_WARN("CPU fusion: %s\n", error.what());
        return nullptr;
    }
}

void ggml_cpu_fusion_plan_free(ggml_cpu_fusion_plan * plan) {
    delete plan;
}

int ggml_cpu_fusion_compute(const ggml_cpu_fusion_plan * plan, int node, int ith, int nth) {
    if (!plan || node < 0 || size_t(node) >= plan->nodes.size() || plan->nodes[node] < 0) {
        return 0;
    }

    const auto & binding = plan->bindings[plan->nodes[node]];
    GGML_ASSERT(nth > 0 && ith >= 0 && ith < nth);

    const uint64_t chunk = binding.n / uint64_t(nth);
    const uint64_t extra = binding.n % uint64_t(nth);
    const uint64_t begin = chunk * uint64_t(ith) + std::min(uint64_t(ith), extra);
    const uint64_t end   = begin + chunk + (uint64_t(ith) < extra);

    if (begin != end) {
        binding.kernel(binding.inputs.data(), binding.outputs.data(), binding.params.data(), begin, end);
    }

    return binding.skip;
}
