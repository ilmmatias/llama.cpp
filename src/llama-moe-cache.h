#pragma once

#include "ggml-backend.h"

#include <map>
#include <memory>
#include <vector>

struct llama_model;

// Context-owned CPU-miss/GPU-hit cache, explicitly shared with same-model MTP contexts.
struct llm_graph_context;
struct llama_test_moe_cache_borrow_info;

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
    ggml_tensor * slots   = nullptr; // [n_expert_used, n_tokens] slots of the selected experts in the MoE cache, nullptr if the layer does not read the cache
    ggml_tensor * cpu_ids = nullptr; // [n_expert_used, n_tokens] misses computed from the host experts, -1 for the other experts, or nullptr

    // two passes: slots has -1 for the experts that are copied to the cache within the graph, slots_miss has their slots and -1 for the others
    // the first pass reads the cache while the experts are copied, the second pass follows the copies
    ggml_tensor * slots_miss = nullptr;

    // [n_expert_used, n_tokens] misses of a lookup within the graph that the cache computes from the host experts while the graph runs,
    // -1 for the other experts, or nullptr
    ggml_tensor * host_ids = nullptr;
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
    void set_capture_act(bool value);
    bool capture_act() const;
    // Fill empty expert cache slots once after reservation (disable with LLAMA_MOE_CACHE_WARMUP=0).
    void warmup();
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst);
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // Compatibility interface for upstream graph-level MoE cache hooks
    static bool required(const llama_model & model);

    ggml_tensor * get_experts(const ggml_tensor * w, int32_t il = -1) const;
    std::vector<ggml_tensor *> get_experts_all(const ggml_tensor * w) const;
    void set_matmul_backend(const llm_graph_context & g, ggml_tensor * mm, const ggml_tensor * w, int32_t il) const;
    llama_moe_cache_lookup build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const;
    ggml_tensor * build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
            ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const;
    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind, int32_t il = -1) const;

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last);
    bool upload_experts(const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size);
    void flush_uploads(ggml_backend_t backend);

    uint32_t borrow_n_tokens() const;
    static uint32_t borrow_n_tokens(const llama_model & model, ggml_backend_dev_t dev);
    std::vector<ggml_backend_t> borrow_backends() const;
    void borrow(ggml_backend_t backend, size_t size, bool plan_only = false);
    bool borrow_active() const;
    size_t borrow_size(ggml_backend_dev_t dev) const;
    void borrow_invalidate();
    void build_borrow(const llm_graph_context & g, bool decoder) const;
    llama_test_moe_cache_borrow_info borrow_info(ggml_backend_dev_t dev) const;

private:
    struct impl;
    ggml_backend_t backend_cpu = nullptr;
    bool owns_memory = true;
    std::shared_ptr<impl> pimpl;
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;
