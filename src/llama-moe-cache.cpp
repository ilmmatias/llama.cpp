#include "llama-moe-cache.h"

#include "llama-ext.h"
#include "llama-impl.h"
#include "llama-model.h"

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cinttypes>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <unistd.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {

template<typename T>
T llama_moe_cache_proc(ggml_backend_reg_t reg, const char * name) {
    auto fn = reinterpret_cast<T>(ggml_backend_reg_get_proc_address(reg, name));
    if (fn == nullptr) {
        throw std::runtime_error(std::string("CPU backend does not provide ") + name);
    }
    return fn;
}

ggml_backend_t llama_moe_cache_cpu_backend(const std::vector<ggml_backend_t> & backends) {
    for (auto backend : backends) {
        if (ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            return backend;
        }
    }
    return nullptr;
}

// memory the page cache of the model files can use: MemAvailable, or less under a cgroup memory limit, 0 if unknown
size_t llama_moe_cache_mem_available() {
#if defined(__linux__)
    size_t avail = 0;
    {
        std::ifstream f("/proc/meminfo");
        std::string key;
        size_t kib;
        std::string unit;
        while (f >> key >> kib) {
            std::getline(f, unit);
            if (key == "MemAvailable:") {
                avail = kib*1024;
                break;
            }
        }
    }
    std::string cg;
    {
        std::ifstream f("/proc/self/cgroup");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("0::", 0) == 0) {
                cg = line.substr(3);
            }
        }
    }
    auto read_file = [](const std::string & path) {
        std::ifstream f(path);
        std::stringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };
    // the limits of the cgroup and of its parents, the file pages charged to them can be reclaimed
    while (!cg.empty()) {
        const std::string dir = "/sys/fs/cgroup" + cg;
        const std::string max = read_file(dir + "/memory.max");
        if (!max.empty() && max.rfind("max", 0) != 0) {
            const size_t limit   = std::strtoull(max.c_str(), nullptr, 10);
            const size_t current = std::strtoull(read_file(dir + "/memory.current").c_str(), nullptr, 10);
            size_t file = 0;
            std::istringstream stat(read_file(dir + "/memory.stat"));
            std::string key;
            size_t val;
            while (stat >> key >> val) {
                if (key == "file") {
                    file = val;
                    break;
                }
            }
            const size_t used     = current > file ? current - file : 0;
            const size_t cg_avail = limit > used ? limit - used : 0;
            avail = avail == 0 ? cg_avail : std::min(avail, cg_avail);
        }
        const size_t pos = cg.find_last_of('/');
        cg = pos == std::string::npos || pos == 0 ? "" : cg.substr(0, pos);
    }
    return avail;
#elif defined(__APPLE__)
    // free pages, plus the file pages and purgeable pages that can be reclaimed
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vm, &count) != KERN_SUCCESS) {
        return 0;
    }
    const size_t pages = (size_t) vm.free_count + vm.speculative_count + vm.external_page_count + vm.purgeable_count;
    return pages*(size_t) sysconf(_SC_PAGESIZE);
#elif defined(_WIN32)
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    return GlobalMemoryStatusEx(&st) ? (size_t) st.ullAvailPhys : 0;
#else
    return 0;
#endif
}

}

struct llama_moe_cache::impl {
    struct device {
        ggml_backend_dev_t dev;
        ggml_backend_buffer_type_t buft;
        std::vector<const ggml_tensor *> weights;
        size_t host_bytes = 0;
        size_t reservation = 0;
        uint32_t slots = 0;
    };

    std::vector<device> devices;
    ggml_backend_cpu_set_expert_cache_t set_cache = nullptr;
    ggml_backend_cpu_expert_cache_device_t cache_device = nullptr;
    ggml_backend_cpu_expert_cache_device_t cache_offload_device = nullptr;
    ggml_backend_cpu_expert_cache_prepare_t cache_prepare = nullptr;
    ggml_backend_cpu_expert_cache_set_capture_act_t cache_set_capture_act = nullptr;
    ggml_backend_cpu_expert_cache_copy_t cache_copy = nullptr;
    ggml_backend_cpu_expert_cache_warmup_t cache_warmup = nullptr;
    ggml_backend_cpu_expert_cache_memory_t cache_memory = nullptr;
    ggml_backend_cpu_expert_cache_nvme_memory_t cache_nvme_memory = nullptr;
    bool has_nvme = false;
    bool warmup_done = false;
    bool capture_act_enabled = false;
    std::unique_ptr<ggml_backend_cpu_expert_cache, ggml_backend_cpu_expert_cache_free_t> root{nullptr, nullptr};

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, ggml_backend_t backend_cpu,
            uint32_t slots, uint32_t admit_window, uint32_t workers, size_t size) {
        // Fit estimation reserves the cache separately and must not start workers or allocate GPU buffers.
        if (no_alloc) {
            return;
        }
        const bool want_gpu_cache = (slots != 0 || size != 0);
        const bool want_nvme = (model.expert_ram_cache_size() != 0 && !model.nvme_expert_weights().empty());
        if (!want_gpu_cache && !want_nvme) {
            return;
        }
        if (slots != 0 && size != 0) {
            throw std::invalid_argument("expert cache slots and byte size are mutually exclusive");
        }
        if (want_gpu_cache && workers == 0) {
            throw std::invalid_argument("expert cache requires at least one conversion worker");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("expert cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || model.hparams.n_expert_used_max() == 0) {
            throw std::runtime_error("expert cache requires a MoE model");
        }
        for (auto backend : backends) {
            auto dev = ggml_backend_get_device(backend);
            const auto type = ggml_backend_dev_type(dev);
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                devices.push_back({dev, ggml_backend_dev_buffer_type(dev), {}});
            }
        }
        if (backend_cpu == nullptr || (want_gpu_cache && devices.empty())) {
            throw std::runtime_error("expert cache requires CPU and GPU backends");
        }

        size_t host_bytes = 0;
        if (want_gpu_cache) {
            for (size_t il = 0; il < model.layers.size(); ++il) {
                auto it = std::find_if(devices.begin(), devices.end(), [&](const device & d) {
                    return d.dev == model.dev_layer(il);
                });
                if (it == devices.end()) {
                    continue;
                }
                const auto & layer = model.layers[il];
                for (const auto * tensor : {layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps}) {
                    if (llama_model_expert_cache_is_host_weight(tensor)) {
                        it->weights.push_back(tensor);
                        const size_t bytes = ggml_nbytes(tensor);
                        it->host_bytes += bytes;
                        host_bytes += bytes;
                    }
                }
            }
            if (host_bytes == 0 && !want_nvme) {
                LLAMA_LOG_WARN("%s: no host-resident experts are assigned to a GPU, expert cache is disabled\n", __func__);
                return;
            }
        }

        const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        const auto create = llama_moe_cache_proc<ggml_backend_cpu_expert_cache_create_t>(reg, "ggml_backend_cpu_expert_cache_create");
        const auto free_cache = llama_moe_cache_proc<ggml_backend_cpu_expert_cache_free_t>(reg, "ggml_backend_cpu_expert_cache_free");
        const auto add_device = llama_moe_cache_proc<ggml_backend_cpu_expert_cache_add_device_t>(reg, "ggml_backend_cpu_expert_cache_add_device");
        const auto register_weight = llama_moe_cache_proc<ggml_backend_cpu_expert_cache_register_t>(reg, "ggml_backend_cpu_expert_cache_register");
        const auto enable_nvme = llama_moe_cache_proc<ggml_backend_cpu_expert_cache_enable_nvme_t>(reg, "ggml_backend_cpu_expert_cache_enable_nvme");
        const auto register_nvme = llama_moe_cache_proc<ggml_backend_cpu_expert_cache_register_nvme_t>(reg, "ggml_backend_cpu_expert_cache_register_nvme");
        const auto register_nvme_router = llama_moe_cache_proc<ggml_backend_cpu_expert_cache_register_nvme_router_t>(reg, "ggml_backend_cpu_expert_cache_register_nvme_router");
        set_cache = llama_moe_cache_proc<ggml_backend_cpu_set_expert_cache_t>(reg, "ggml_backend_cpu_set_expert_cache");
        cache_device = llama_moe_cache_proc<ggml_backend_cpu_expert_cache_device_t>(reg, "ggml_backend_cpu_expert_cache_device");
        cache_offload_device = llama_moe_cache_proc<ggml_backend_cpu_expert_cache_device_t>(reg, "ggml_backend_cpu_expert_cache_offload_device");
        cache_prepare = llama_moe_cache_proc<ggml_backend_cpu_expert_cache_prepare_t>(reg, "ggml_backend_cpu_expert_cache_prepare");
        cache_set_capture_act = llama_moe_cache_proc<ggml_backend_cpu_expert_cache_set_capture_act_t>(reg, "ggml_backend_cpu_expert_cache_set_capture_act");
        cache_copy = llama_moe_cache_proc<ggml_backend_cpu_expert_cache_copy_t>(reg, "ggml_backend_cpu_expert_cache_copy");
        cache_warmup = llama_moe_cache_proc<ggml_backend_cpu_expert_cache_warmup_t>(reg, "ggml_backend_cpu_expert_cache_warmup");
        cache_memory = llama_moe_cache_proc<ggml_backend_cpu_expert_cache_memory_t>(reg, "ggml_backend_cpu_expert_cache_memory");
        cache_nvme_memory = llama_moe_cache_proc<ggml_backend_cpu_expert_cache_nvme_memory_t>(reg, "ggml_backend_cpu_expert_cache_nvme_memory");

        bool enabled = false;
        if (want_gpu_cache && host_bytes > 0) {
            for (auto & d : devices) {
                if (d.weights.empty()) {
                    continue;
                }
                d.slots = slots;
                if (size != 0) {
                    // Split by the model's host expert placement, independent of transient free memory.
                    const size_t budget = (size_t) ((long double) size * d.host_bytes / host_bytes);
                    uint32_t lo = 0;
                    uint32_t hi = model.hparams.n_expert;
                    while (lo < hi) {
                        const uint32_t mid = lo + (hi - lo) / 2 + 1;
                        if (llama_model_expert_cache_get_cache_size(&model, d.dev, mid) <= budget) {
                            lo = mid;
                        } else {
                            hi = mid - 1;
                        }
                    }
                    d.slots = lo;
                }
                if (d.slots == 0) {
                    continue;
                }
                d.reservation = llama_model_expert_cache_get_cache_size(&model, d.dev, d.slots) +
                    llama_model_expert_cache_get_buffer_size(&model, d.dev);
                enabled = true;
                LLAMA_LOG_INFO("%s: %s: %u expert cache slots, reserving %.2f MiB including workspace\n",
                        __func__, ggml_backend_dev_name(d.dev), d.slots, d.reservation / (1024.0 * 1024.0));
            }
            if (!enabled && !want_nvme) {
                throw std::runtime_error("expert cache byte size is too small to hold one expert slot");
            }
        }

        root = decltype(root)(create(), free_cache);
        if (!root) {
            throw std::runtime_error("failed to create expert cache");
        }
        if (want_nvme) {
            const uint32_t nvme_admit_win = admit_window > 0 ? std::max<uint32_t>(admit_window, 16) : 16;
            if (!enable_nvme(root.get(), model.expert_ram_cache_size(), nvme_admit_win)) {
                throw std::runtime_error("failed to initialize NVMe L2 expert cache");
            }
            for (const auto & w : model.nvme_expert_weights()) {
                register_nvme(root.get(), w.tensor, w.file_path.c_str(), w.file_offset);
            }
            for (size_t il = 0; il < model.layers.size(); ++il) {
                const auto & layer = model.layers[il];
                if (layer.ffn_gate_inp != nullptr) {
                    register_nvme_router(root.get(), (int) il, layer.ffn_gate_inp, layer.ffn_exp_probs_b);
                }
            }
            has_nvme = true;
        }
        for (const auto & d : devices) {
            if (d.slots == 0) {
                continue;
            }
            if (!add_device(root.get(), d.slots, admit_window, workers, d.dev)) {
                throw std::runtime_error(std::string("failed to initialize expert cache on ") + ggml_backend_dev_name(d.dev));
            }
            for (const auto * tensor : d.weights) {
                register_weight(root.get(), d.dev, tensor);
            }
        }
    }
};

llama_moe_cache::llama_moe_cache(
        const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends,
        uint32_t slots, uint32_t admit_window, uint32_t workers, size_t size) :
    backend_cpu(llama_moe_cache_cpu_backend(backends)),
    pimpl(std::make_shared<impl>(model, no_alloc, backends, backend_cpu, slots, admit_window, workers, size)) {
    if (pimpl->root) {
        pimpl->set_cache(backend_cpu, pimpl->root.get());
    }
}

llama_moe_cache::llama_moe_cache(const llama_moe_cache & cache, ggml_backend_t backend_cpu) :
    backend_cpu(backend_cpu),
    owns_memory(false),
    pimpl(cache.pimpl) {
    if (pimpl->root) {
        pimpl->set_cache(backend_cpu, pimpl->root.get());
    }
}

llama_moe_cache::~llama_moe_cache() {
    if (pimpl->root) {
        pimpl->set_cache(backend_cpu, nullptr);
    }
}

ggml_backend_dev_t llama_moe_cache::device(const ggml_tensor * op) const {
    return pimpl->root ? pimpl->cache_device(pimpl->root.get(), op) : nullptr;
}

ggml_backend_dev_t llama_moe_cache::offload_device(const ggml_tensor * op) const {
    return pimpl->root ? pimpl->cache_offload_device(pimpl->root.get(), op) : nullptr;
}

void llama_moe_cache::prepare(ggml_backend_sched_t sched, ggml_cgraph * graph) {
    if (pimpl->root) {
        pimpl->cache_prepare(pimpl->root.get(), sched, graph);
    }
}

void llama_moe_cache::set_capture_act(bool value) {
    pimpl->capture_act_enabled = value;
    if (pimpl->root && pimpl->cache_set_capture_act) {
        pimpl->cache_set_capture_act(pimpl->root.get(), value);
    }
}

bool llama_moe_cache::capture_act() const {
    return pimpl->capture_act_enabled;
}

void llama_moe_cache::warmup() {
    if (!pimpl->root || !pimpl->cache_warmup || pimpl->warmup_done) {
        return;
    }
    pimpl->warmup_done = true;

    const char * env = std::getenv("LLAMA_MOE_CACHE_WARMUP");
    if (env != nullptr && env[0] != '\0' && std::atoi(env) == 0) {
        LLAMA_LOG_INFO("%s: disabled by LLAMA_MOE_CACHE_WARMUP=0\n", __func__);
        return;
    }

    const int64_t t0 = ggml_time_us();
    uint64_t filled = 0;
    uint64_t total  = 0;
    size_t   bytes  = 0;
    pimpl->cache_warmup(pimpl->root.get(), &filled, &total, &bytes);
    if (filled > 0) {
        const double dt_s = (ggml_time_us() - t0) / 1e6;
        LLAMA_LOG_INFO("%s: populated %" PRIu64 "/%" PRIu64 " expert cache slots (%.2f GiB) in %.2f s\n",
                __func__, filled, total, bytes / (1024.0 * 1024.0 * 1024.0), dt_s);
    }
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst) {
    return pimpl->root && pimpl->cache_copy(pimpl->root.get(), backend, src, dst);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * /*graph*/) {
    return copy(backend, src, dst);
}

bool llama_moe_cache::required(const llama_model & /*model*/) {
    return false;
}

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * /*w*/, int32_t /*il*/) const {
    return nullptr;
}

std::vector<ggml_tensor *> llama_moe_cache::get_experts_all(const ggml_tensor * /*w*/) const {
    return {};
}

void llama_moe_cache::set_matmul_backend(const llm_graph_context & /*g*/, ggml_tensor * /*mm*/, const ggml_tensor * /*w*/, int32_t /*il*/) const {
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & /*g*/, const llama_moe_cache_layer & /*layer*/, ggml_tensor * /*selected_experts*/) const {
    return {};
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & /*g*/, const llama_moe_cache_lookup & /*lookup*/,
        ggml_tensor * /*cur*/, ggml_tensor * /*selected_experts*/, llama_moe_cache_build_experts_t /*build*/, void * /*user_data*/) const {
    return nullptr;
}

ggml_tensor * llama_moe_cache::get_scales(const ggml_tensor * /*w*/, llama_moe_cache_scale /*kind*/, int32_t /*il*/) const {
    return nullptr;
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t /*backend*/, const ggml_tensor * /*w*/, ggml_tensor * /*dst*/, int64_t /*e*/, int64_t /*last*/) {
    return 0;
}

bool llama_moe_cache::upload_experts(const ggml_tensor * /*w*/, ggml_tensor * /*dst*/, size_t /*offset*/, size_t /*size*/) {
    return false;
}

void llama_moe_cache::flush_uploads(ggml_backend_t /*backend*/) {
}

uint32_t llama_moe_cache::borrow_n_tokens() const {
    return 0;
}

uint32_t llama_moe_cache::borrow_n_tokens(const llama_model & /*model*/, ggml_backend_dev_t /*dev*/) {
    return 0;
}

std::vector<ggml_backend_t> llama_moe_cache::borrow_backends() const {
    return {};
}

void llama_moe_cache::borrow(ggml_backend_t /*backend*/, size_t /*size*/, bool /*plan_only*/) {
}

size_t llama_moe_cache::borrow_size(ggml_backend_dev_t /*dev*/) const {
    return 0;
}

bool llama_moe_cache::borrow_active() const {
    return false;
}

void llama_moe_cache::borrow_invalidate() {
}

void llama_moe_cache::build_borrow(const llm_graph_context & /*g*/, bool /*decoder*/) const {
}

llama_test_moe_cache_borrow_info llama_moe_cache::borrow_info(ggml_backend_dev_t /*dev*/) const {
    return {};
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> result;
    if (owns_memory && pimpl->root) {
        for (const auto & d : pimpl->devices) {
            if (d.slots != 0) {
                // The cache allocates lazily; count the planned total or the actual total, never both.
                result[d.buft] += std::max(d.reservation, pimpl->cache_memory(pimpl->root.get(), d.dev));
            }
        }
        if (pimpl->has_nvme && pimpl->cache_nvme_memory != nullptr) {
            const size_t nvme_mem = pimpl->cache_nvme_memory(pimpl->root.get());
            if (nvme_mem > 0) {
                result[ggml_backend_cpu_buffer_type()] += nvme_mem;
            }
        }
    }
    return result;
}

size_t llama_get_memory_available() {
    return llama_moe_cache_mem_available();
}

uint32_t llama_model_moe_cache_borrow_n_tokens(const llama_model * model, ggml_backend_dev_t dev) {
    return llama_moe_cache::borrow_n_tokens(*model, dev);
}
