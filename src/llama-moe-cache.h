#pragma once

#include "ggml-backend.h"

#include <map>
#include <memory>
#include <vector>

struct llama_model;

// Context-owned CPU-miss/GPU-hit cache, explicitly shared with same-model MTP contexts.
struct llm_graph_context;

struct llama_moe_cache_layer {
    int32_t       il;
    ggml_tensor * up_exps;
    ggml_tensor * gate_exps;
    ggml_tensor * down_exps;
    ggml_tensor * gate_up_exps;
    bool          weight_before_ffn;
};

struct llama_moe_cache_lookup {
    int32_t       il      = -1;
    ggml_tensor * slots   = nullptr;
    ggml_tensor * cpu_ids = nullptr;
};

using llama_moe_cache_build_experts_t = ggml_tensor * (*)(ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, void * user_data);

enum llama_moe_cache_scale {
    LLAMA_MOE_CACHE_SCALE_WEIGHT,
    LLAMA_MOE_CACHE_SCALE_INPUT,
    LLAMA_MOE_CACHE_SCALE_COUNT,
};

class llama_moe_cache {
public:
    llama_moe_cache(
            const llama_model & model, bool no_alloc,
            const std::vector<ggml_backend_t> & backends,
            uint32_t slots, uint32_t admit_window, uint32_t workers, size_t size);
    llama_moe_cache(const llama_moe_cache & cache, ggml_backend_t backend_cpu);
    llama_moe_cache(const llama_moe_cache &) = delete;
    llama_moe_cache & operator=(const llama_moe_cache &) = delete;
    ~llama_moe_cache();

    ggml_backend_dev_t device(const ggml_tensor * op) const;
    ggml_backend_dev_t offload_device(const ggml_tensor * op) const;
    void prepare(ggml_backend_sched_t sched, ggml_cgraph * graph);
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    ggml_tensor * get_experts(const ggml_tensor *) const { return nullptr; }
    ggml_tensor * get_scales(const ggml_tensor *, llama_moe_cache_scale) const { return nullptr; }
    llama_moe_cache_lookup build_lookup(const llm_graph_context &, const llama_moe_cache_layer &, ggml_tensor *) const { return {}; }
    ggml_tensor * build_experts(const llm_graph_context &, const llama_moe_cache_lookup &, ggml_tensor *, ggml_tensor *, llama_moe_cache_build_experts_t, void *) const { return nullptr; }

private:
    struct impl;
    ggml_backend_t backend_cpu = nullptr;
    bool owns_memory = true;
    std::shared_ptr<impl> pimpl;
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;
