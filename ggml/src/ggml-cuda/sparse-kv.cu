#include "ggml-backend-impl.h"
#include "sparse-kv.cuh"
#include "common-reduce.cuh"

#include <climits>
#include <cstdlib>
#include <map>
#include <mutex>
#include <tuple>

namespace {

constexpr int resolve_threads = 1024;
constexpr int control_ints    = 16;

struct cache_state {
    char * host;
    char * device_host;
    char * cache = nullptr;

    int * storage = nullptr;
    int * pages;
    int * owners;
    int * referenced;
    int * needed;
    int * misses;
    // [0] CLOCK hand, [1] placed misses, [2] selection epoch,
    // [3] latest hits, [4] latest misses, [5] latest evictions,
    // [6] latest overlap with prev epoch, [7] latest unique selected,
    // [8] latest misses in prev epoch, [9] latest misses seen before,
    // [10..15] cumulative totals for hits, misses, evictions, overlap_prev, coherence_denom, miss_in_prev.
    int * control;

    size_t   bytes;
    size_t   page_bytes;
    uint32_t page_shift = 0;
    int      n_pages;
    int      n_slots;

    cache_state * paired_peer    = nullptr;
    cache_state * paired_primary = nullptr;
    int           pool_pair_id   = -1;
};

struct pool_view {
    int *  owner_pair  = nullptr;
    int *  owner_page  = nullptr;
    int *  referenced  = nullptr;
    int *  hand        = nullptr;
    int ** pair_pages  = nullptr;
    int    total_slots = 0;
    int    pair_id     = -1;
};

struct shared_pool {
    bool   attempted     = false;
    bool   active        = false;
    char * cache_k       = nullptr;
    char * cache_v       = nullptr;
    int *  storage       = nullptr;
    int *  owner_pair    = nullptr;
    int *  owner_page    = nullptr;
    int *  referenced    = nullptr;
    int *  hand          = nullptr;
    int ** pair_pages    = nullptr;
    size_t page_bytes    = 0;
    int    n_pages       = 0;
    int    slot_per_pair = 0;
    int    total_slots   = 0;
    int    max_pairs     = 0;
    int    n_enrolled    = 0;
    std::vector<cache_state *> primaries;

    pool_view view(int pair_id) const {
        return { owner_pair, owner_page, referenced, hand, pair_pages, total_slots, pair_id };
    }
};

struct buffer_context {
    void *   host        = nullptr;
    void *   device_host = nullptr;
    int      device;
    uint32_t resident_tokens;
    uint32_t page_tokens;

    std::vector<std::unique_ptr<cache_state>> tensors;
    shared_pool pool;
};

struct type_context {
    std::string name;
    int         device;
    uint32_t    resident_tokens;
    uint32_t    page_tokens;
};

static bool sparse_kv_shared_pool_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_SPARSE_KV_SHARED_POOL");
        return env ? atoi(env) != 0 : true;
    }();
    return enabled;
}

static bool sparse_kv_prefill_admit_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_SPARSE_KV_PREFILL_ADMIT");
        return env ? atoi(env) != 0 : true;
    }();
    return enabled;
}

static bool stream_is_capturing(cudaStream_t stream) {
#ifdef GGML_USE_HIP
    hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
    return hipStreamIsCapturing(stream, &cap_status) == hipSuccess && cap_status != hipStreamCaptureStatusNone;
#else
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone;
#endif
}

static const char * type_name(ggml_backend_buffer_type_t buft) {
    return static_cast<type_context *>(buft->context)->name.c_str();
}

static buffer_context & context(ggml_backend_buffer_t buffer) {
    return *static_cast<buffer_context *>(buffer->context);
}

static cache_state * find_cache(const ggml_tensor * tensor) {
    if (!ggml_cuda_sparse_kv_is_paged(tensor)) {
        return nullptr;
    }

    const uintptr_t address = reinterpret_cast<uintptr_t>(tensor->data);

    for (const auto & state : context(tensor->buffer).tensors) {
        const uintptr_t start = reinterpret_cast<uintptr_t>(state->host);

        if (address >= start && address < start + state->bytes) {
            return state.get();
        }
    }

    return nullptr;
}

static size_t cache_metadata_size(size_t n_pages, size_t n_slots) {
    return (2*n_pages + 3*n_slots + control_ints)*sizeof(int);
}

static __device__ __forceinline__ int cache_page_for_byte(const cache_state & state, size_t byte) {
    return state.page_shift ? int(byte >> state.page_shift) : int(byte / state.page_bytes);
}

template <typename T>
static __device__ __forceinline__ bool same_page_as_prev(
        const cache_state & state, const T * indices, int i, size_t offset, size_t row_bytes, int page) {
    if (i <= 0) {
        return false;
    }
    const int64_t prev_row = indices ? int64_t(indices[i - 1]) : int64_t(i - 1);
    if (prev_row < 0) {
        return false;
    }
    const size_t prev_byte = offset + size_t(prev_row) * row_bytes;
    return prev_byte < state.bytes && cache_page_for_byte(state, prev_byte) == page;
}

static __global__ void release_pool_pair_kernel(pool_view pool) {
    for (int s = blockIdx.x * blockDim.x + threadIdx.x; s < pool.total_slots; s += blockDim.x * gridDim.x) {
        if (pool.owner_pair[s] == pool.pair_id) {
            pool.owner_pair[s] = -1;
            pool.owner_page[s] = -1;
            pool.referenced[s] = 0;
        }
    }
}

static void reset_cache(cache_state & state) {
    CUDA_CHECK(cudaMemset(state.pages, 0xff, (state.n_pages + state.n_slots) * sizeof(int)));
    CUDA_CHECK(cudaMemset(state.referenced, 0, state.n_slots * sizeof(int)));
    CUDA_CHECK(cudaMemset(state.control, 0, control_ints*sizeof(int)));
}

static void reset_cache_async(cache_state & state, cudaStream_t stream) {
    CUDA_CHECK(cudaMemsetAsync(state.pages, 0xff, (state.n_pages + state.n_slots) * sizeof(int), stream));
    CUDA_CHECK(cudaMemsetAsync(state.referenced, 0, state.n_slots * sizeof(int), stream));
    CUDA_CHECK(cudaMemsetAsync(state.control, 0, control_ints*sizeof(int), stream));
}

static void reset_pool_sync(shared_pool & pool) {
    if (!pool.active) {
        return;
    }
    CUDA_CHECK(cudaMemset(pool.owner_pair, 0xff, 2 * size_t(pool.total_slots) * sizeof(int)));
    CUDA_CHECK(cudaMemset(pool.referenced, 0, (size_t(pool.total_slots) + 1) * sizeof(int)));
}

static void release_pool_pair_async(const shared_pool & pool, int pair_id, cudaStream_t stream) {
    if (!pool.active || pair_id < 0) {
        return;
    }
    const int blocks = std::min(64, (pool.total_slots + 255) / 256);
    release_pool_pair_kernel<<<blocks, 256, 0, stream>>>(pool.view(pair_id));
}

static void unpair_state_sync(cache_state & state) {
    if (state.paired_peer) {
        cache_state * peer   = state.paired_peer;
        state.paired_peer    = nullptr;
        state.paired_primary = nullptr;
        peer->paired_peer    = nullptr;
        peer->paired_primary = nullptr;
        reset_cache(*peer);
    }
}

static void unpair_state_async(cache_state * state, cudaStream_t stream) {
    if (state && state->paired_peer) {
        cache_state * peer    = state->paired_peer;
        state->paired_peer    = nullptr;
        state->paired_primary = nullptr;
        peer->paired_peer     = nullptr;
        peer->paired_primary  = nullptr;
        reset_cache_async(*state, stream);
        reset_cache_async(*peer, stream);
    }
}

static void try_activate_shared_pool(buffer_context & ctx, cudaStream_t stream) {
    if (ctx.pool.attempted || !sparse_kv_shared_pool_enabled()) {
        return;
    }
    if (stream_is_capturing(stream)) {
        return;
    }
    ctx.pool.attempted = true;

    const size_t n_tensors = ctx.tensors.size();
    if (n_tensors < 4 || (n_tensors & 1u) != 0) {
        return;
    }

    const auto & ref = *ctx.tensors[0];
    for (size_t i = 1; i < n_tensors; ++i) {
        const auto & t = *ctx.tensors[i];
        if (t.bytes != ref.bytes || t.page_bytes != ref.page_bytes ||
            t.n_pages != ref.n_pages || t.n_slots != ref.n_slots) {
            return;
        }
    }

    const int max_pairs   = int(n_tensors / 2);
    const int total_slots = max_pairs * ref.n_slots;
    if (total_slots <= ref.n_slots) {
        return;
    }

    ggml_cuda_set_device(ctx.device);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Free per-tensor caches first so peak VRAM stays unchanged when allocating the two shared slabs.
    for (auto & state : ctx.tensors) {
        if (state->cache) {
            CUDA_CHECK(cudaFree(state->cache));
            state->cache = nullptr;
        }
    }

    const size_t slab_bytes = size_t(total_slots) * ref.page_bytes;
    const size_t meta_bytes = (3 * size_t(total_slots) + 1) * sizeof(int);
    const size_t ptrs_bytes = size_t(max_pairs) * sizeof(int *);

    cudaError_t err = cudaMalloc(reinterpret_cast<void **>(&ctx.pool.cache_k), slab_bytes);
    if (err == cudaSuccess) {
        err = cudaMalloc(reinterpret_cast<void **>(&ctx.pool.cache_v), slab_bytes);
    }
    if (err == cudaSuccess) {
        err = cudaMalloc(reinterpret_cast<void **>(&ctx.pool.storage), meta_bytes);
    }
    if (err == cudaSuccess) {
        err = cudaMalloc(reinterpret_cast<void **>(&ctx.pool.pair_pages), ptrs_bytes);
    }

    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        if (ctx.pool.cache_k)    { CUDA_CHECK(cudaFree(ctx.pool.cache_k));    ctx.pool.cache_k    = nullptr; }
        if (ctx.pool.cache_v)    { CUDA_CHECK(cudaFree(ctx.pool.cache_v));    ctx.pool.cache_v    = nullptr; }
        if (ctx.pool.storage)    { CUDA_CHECK(cudaFree(ctx.pool.storage));    ctx.pool.storage    = nullptr; }
        if (ctx.pool.pair_pages) { CUDA_CHECK(cudaFree(ctx.pool.pair_pages)); ctx.pool.pair_pages = nullptr; }

        // Restore per-tensor caches on allocation failure.
        for (auto & state : ctx.tensors) {
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&state->cache), size_t(state->n_slots) * state->page_bytes));
            reset_cache(*state);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        return;
    }

    ctx.pool.owner_pair    = ctx.pool.storage;
    ctx.pool.owner_page    = ctx.pool.owner_pair + total_slots;
    ctx.pool.referenced    = ctx.pool.owner_page + total_slots;
    ctx.pool.hand          = ctx.pool.referenced + total_slots;
    ctx.pool.page_bytes    = ref.page_bytes;
    ctx.pool.n_pages       = ref.n_pages;
    ctx.pool.slot_per_pair = ref.n_slots;
    ctx.pool.total_slots   = total_slots;
    ctx.pool.max_pairs     = max_pairs;
    ctx.pool.n_enrolled    = 0;
    ctx.pool.primaries.assign(max_pairs, nullptr);
    ctx.pool.active = true;

    reset_pool_sync(ctx.pool);
    for (auto & state : ctx.tensors) {
        state->paired_peer    = nullptr;
        state->paired_primary = nullptr;
        state->pool_pair_id   = -1;
        reset_cache(*state);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
}

static bool can_pair_kv(const cache_state * state_k, const cache_state * state_v,
        const ggml_tensor * K, const ggml_tensor * V, size_t offset_k, size_t offset_v) {
    return state_k != state_v &&
           state_k->bytes == state_v->bytes &&
           state_k->page_bytes == state_v->page_bytes &&
           state_k->n_pages == state_v->n_pages &&
           state_k->n_slots == state_v->n_slots &&
           offset_k == offset_v &&
           K->nb[1] == V->nb[1];
}

static cache_state * ensure_paired_internal(
        buffer_context & buf_ctx, cache_state * state_k, cache_state * state_v, cudaStream_t stream) {
    if (state_k->paired_peer == state_v) {
        return state_k->paired_primary ? state_k->paired_primary : state_k;
    }

    try_activate_shared_pool(buf_ctx, stream);

    if (buf_ctx.pool.active) {
        if (state_k->pool_pair_id >= 0) {
            release_pool_pair_async(buf_ctx.pool, state_k->pool_pair_id, stream);
        }
        if (state_v->pool_pair_id >= 0 && state_v->pool_pair_id != state_k->pool_pair_id) {
            release_pool_pair_async(buf_ctx.pool, state_v->pool_pair_id, stream);
        }
        reset_cache_async(*state_k, stream);
        reset_cache_async(*state_v, stream);

        int pair_id = state_k->pool_pair_id;
        if (pair_id < 0) {
            GGML_ASSERT(buf_ctx.pool.n_enrolled < buf_ctx.pool.max_pairs);
            pair_id = buf_ctx.pool.n_enrolled++;
        }

        state_k->paired_peer    = state_v;
        state_k->paired_primary = nullptr;
        state_v->paired_peer    = state_k;
        state_v->paired_primary = state_k;
        state_k->pool_pair_id   = pair_id;
        state_v->pool_pair_id   = pair_id;
        state_k->cache          = buf_ctx.pool.cache_k;
        state_v->cache          = buf_ctx.pool.cache_v;
        buf_ctx.pool.primaries[pair_id] = state_k;

        int * pages_ptr = state_k->pages;
        CUDA_CHECK(cudaMemcpy(buf_ctx.pool.pair_pages + pair_id, &pages_ptr, sizeof(int *), cudaMemcpyHostToDevice));
        return state_k;
    }

    unpair_state_async(state_k, stream);
    unpair_state_async(state_v, stream);
    reset_cache_async(*state_k, stream);
    reset_cache_async(*state_v, stream);
    state_k->paired_peer    = state_v;
    state_k->paired_primary = nullptr;
    state_v->paired_peer    = state_k;
    state_v->paired_primary = state_k;
    return state_k;
}

static void before_host_write(ggml_backend_buffer_t buffer, const ggml_tensor * tensor = nullptr) {
    auto & ctx = context(buffer);
    ggml_cuda_set_device(ctx.device);
    CUDA_CHECK(cudaDeviceSynchronize());

    if (tensor) {
        cache_state * state = find_cache(tensor);
        GGML_ASSERT(state);
        if (ctx.pool.active && state->pool_pair_id >= 0) {
            cache_state * primary = state->paired_primary ? state->paired_primary : state;
            release_pool_pair_async(ctx.pool, state->pool_pair_id, 0);
            reset_cache(*primary);
            if (primary->paired_peer) {
                reset_cache(*primary->paired_peer);
            }
        } else {
            unpair_state_sync(*state);
            reset_cache(*state);
        }
    } else {
        if (ctx.pool.active) {
            reset_pool_sync(ctx.pool);
            for (auto & state : ctx.tensors) {
                reset_cache(*state);
            }
        } else {
            for (auto & state : ctx.tensors) {
                state->paired_peer    = nullptr;
                state->paired_primary = nullptr;
                reset_cache(*state);
            }
        }
    }

    // Backend compute streams are non-blocking and need not wait for these
    // default-stream memsets. Finish invalidation before returning to callers.
    CUDA_CHECK(cudaDeviceSynchronize());
}

static int sparse_kv_stats_level() {
    static const int level = [] {
        const char * env = getenv("LLAMA_SPARSE_KV_STATS");
        return env ? atoi(env) : 0;
    }();
    return level;
}

static void free_buffer(ggml_backend_buffer_t buffer) {
    auto & ctx = context(buffer);
    ggml_cuda_set_device(ctx.device);

    if (sparse_kv_stats_level() > 0 && !ctx.tensors.empty()) {
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<int> owned_counts;
        if (ctx.pool.active) {
            owned_counts.assign(ctx.pool.max_pairs, 0);
            std::vector<int> owners(ctx.pool.total_slots, -1);
            CUDA_CHECK(cudaMemcpy(owners.data(), ctx.pool.owner_pair, size_t(ctx.pool.total_slots) * sizeof(int), cudaMemcpyDeviceToHost));
            for (int op : owners) {
                if (op >= 0 && op < ctx.pool.max_pairs) {
                    owned_counts[op]++;
                }
            }
        }
        int idx = 0;
        for (const auto & state : ctx.tensors) {
            int ctrl[control_ints] = {};
            CUDA_CHECK(cudaMemcpy(ctrl, state->control, control_ints * sizeof(int), cudaMemcpyDeviceToHost));
            if (ctrl[2] > 0 && (ctrl[10] > 0 || ctrl[11] > 0)) {
                const int64_t total_req = int64_t(ctrl[10]) + int64_t(ctrl[11]);
                const double  hit_pct   = total_req > 0 ? 100.0 * double(ctrl[10]) / double(total_req) : 0.0;
                const double  coh       = ctrl[14] > 0 ? 100.0 * double(ctrl[13]) / double(ctrl[14]) : 0.0;
                const int     owned     = (ctx.pool.active && state->pool_pair_id >= 0) ? owned_counts[state->pool_pair_id] : state->n_slots;
                fprintf(stderr, "sparse_kv[%02d] pages=%d slots=%d%s | epochs=%d | last(hit=%d miss=%d evict=%d uniq=%d coh=%.1f%% miss_prev=%d miss_seen=%d) | tot(hits=%d misses=%d evict=%d hit=%.2f%% coh=%.2f%% [%d/%d] miss_prev=%d)\n",
                    idx, state->n_pages, owned, ctx.pool.active ? "(shared)" : "", ctrl[2],
                    ctrl[3], ctrl[4], ctrl[5], ctrl[7],
                    ctrl[7] > 0 ? 100.0 * double(ctrl[6]) / double(ctrl[7]) : 0.0,
                    ctrl[8], ctrl[9],
                    ctrl[10], ctrl[11], ctrl[12], hit_pct, coh, ctrl[13], ctrl[14], ctrl[15]);
            }
            ++idx;
        }
    }

    if (ctx.pool.active) {
        CUDA_CHECK(cudaFree(ctx.pool.cache_k));
        CUDA_CHECK(cudaFree(ctx.pool.cache_v));
        CUDA_CHECK(cudaFree(ctx.pool.storage));
        CUDA_CHECK(cudaFree(ctx.pool.pair_pages));
        for (auto & state : ctx.tensors) {
            CUDA_CHECK(cudaFree(state->storage));
        }
    } else {
        for (auto & state : ctx.tensors) {
            CUDA_CHECK(cudaFree(state->cache));
            CUDA_CHECK(cudaFree(state->storage));
        }
    }

    if (ctx.host) {
        CUDA_CHECK(cudaFreeHost(ctx.host));
    }

    delete &ctx;
}

static void * get_base(ggml_backend_buffer_t buffer) {
    return context(buffer).host;
}

static ggml_status init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    if (tensor->view_src) {
        return GGML_STATUS_SUCCESS;
    }

    auto & ctx = context(buffer);
    ggml_cuda_set_device(ctx.device);

    const uint32_t page_tokens = ctx.page_tokens;
    GGML_ASSERT(ggml_backend_cuda_sparse_kv_type_supported(tensor->type) && ggml_is_contiguous(tensor));
    GGML_ASSERT(tensor->ne[2] == 1 && tensor->ne[3] == 1 && page_tokens >= 1 && (size_t(page_tokens) * tensor->nb[1]) % 16 == 0);

    auto state         = std::make_unique<cache_state>();
    state->host        = static_cast<char *>(tensor->data);
    state->device_host = static_cast<char *>(ctx.device_host) + (state->host - static_cast<char *>(ctx.host));
    state->bytes       = ggml_nbytes(tensor);
    state->page_bytes  = size_t(page_tokens) * tensor->nb[1];
    state->n_pages     = int((tensor->ne[1] + page_tokens - 1) / page_tokens);
    state->n_slots     = std::min<int>(state->n_pages, int(ctx.resident_tokens / page_tokens));

    GGML_ASSERT(state->n_slots > 0);

    state->page_shift = 0;
    if ((state->page_bytes & (state->page_bytes - 1)) == 0) {
        for (size_t bytes = state->page_bytes; bytes > 1; bytes >>= 1) {
            ++state->page_shift;
        }
    }

    const size_t metadata_size = cache_metadata_size(state->n_pages, state->n_slots);
    cudaError_t  err = cudaMalloc(reinterpret_cast<void **>(&state->cache), size_t(state->n_slots) * state->page_bytes);
    if (err == cudaSuccess) {
        err = cudaMalloc(reinterpret_cast<void **>(&state->storage), metadata_size);
    }

    if (err != cudaSuccess) {
        (void) cudaGetLastError();

        if (state->cache) {
            CUDA_CHECK(cudaFree(state->cache));
        }

        return GGML_STATUS_ALLOC_FAILED;
    }

    state->pages      = state->storage;
    state->owners     = state->pages + state->n_pages;
    state->referenced = state->owners + state->n_slots;
    state->needed     = state->referenced + state->n_slots;
    state->misses     = state->needed + state->n_pages;
    state->control    = state->misses + state->n_slots;

    reset_cache(*state);
    CUDA_CHECK(cudaDeviceSynchronize());
    ctx.tensors.push_back(std::move(state));

    return GGML_STATUS_SUCCESS;
}

static void memset_tensor(
        ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    before_host_write(buffer, tensor);
    memset(static_cast<char *>(tensor->data) + offset, value, size);
}

static void set_tensor(
        ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    before_host_write(buffer, tensor);
    memcpy(static_cast<char *>(tensor->data) + offset, data, size);
}

static void get_tensor(
        ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_cuda_set_device(context(buffer).device);
    CUDA_CHECK(cudaDeviceSynchronize());
    memcpy(data, static_cast<const char *>(tensor->data) + offset, size);
}

static void clear_buffer(ggml_backend_buffer_t buffer, uint8_t value) {
    before_host_write(buffer);

    if (buffer->size) {
        memset(context(buffer).host, value, buffer->size);
    }
}

static ggml_backend_buffer_t alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    const auto & type    = *static_cast<type_context *>(buft->context);
    auto         ctx     = std::make_unique<buffer_context>();
    ctx->device          = type.device;
    ctx->resident_tokens = type.resident_tokens;
    ctx->page_tokens     = type.page_tokens;

    ggml_cuda_set_device(ctx->device);
    if (size) {
        cudaError_t err = cudaHostAlloc(&ctx->host, size, cudaHostAllocMapped | cudaHostAllocPortable);

        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            GGML_LOG_ERROR("%s: pinned KV allocation failed: %s\n", __func__, cudaGetErrorString(err));
            return nullptr;
        }

        CUDA_CHECK(cudaHostGetDevicePointer(&ctx->device_host, ctx->host, 0));
    }

    ggml_backend_buffer_i iface = {};
    iface.free_buffer           = free_buffer;
    iface.get_base              = get_base;
    iface.init_tensor           = init_tensor;
    iface.memset_tensor         = memset_tensor;
    iface.set_tensor            = set_tensor;
    iface.get_tensor            = get_tensor;
    iface.clear                 = clear_buffer;

    return ggml_backend_buffer_init(buft, iface, ctx.release(), size);
}

static __device__ __forceinline__ void record_resolve_stats(
        const cache_state & state, int epoch,
        int n_protected, int n_misses, int n_evictions,
        int n_overlap_prev, int n_miss_in_prev, int n_miss_seen) {
    const int uniq    = n_protected + n_misses;
    state.control[3]  = n_protected;
    state.control[4]  = n_misses;
    state.control[5]  = n_evictions;
    state.control[6]  = n_overlap_prev;
    state.control[7]  = uniq;
    state.control[8]  = n_miss_in_prev;
    state.control[9]  = n_miss_seen;
    state.control[10] += n_protected;
    state.control[11] += n_misses;
    state.control[12] += n_evictions;
    if (epoch > 1) {
        state.control[13] += n_overlap_prev;
        state.control[14] += uniq;
        state.control[15] += n_miss_in_prev;
    }
}

static __device__ __forceinline__ int clock_place_evictions(
        const cache_state & state, int epoch, int need) {
    __shared__ int cut;
    __shared__ int warp_sums[resolve_threads / WARP_SIZE];
    __shared__ int n_evictions;

    if (threadIdx.x == 0) {
        n_evictions = 0;
    }

    __syncthreads();

    const int scan_width = min(resolve_threads, state.n_slots);
    const int lane       = threadIdx.x % WARP_SIZE;
    const int warp       = threadIdx.x / WARP_SIZE;

    int hand   = state.control[0];
    int placed = 0;

    for (int scanned = 0; placed < need && scanned < 2*state.n_slots; scanned += scan_width) {
        int slot = hand + threadIdx.x;

        if (slot >= state.n_slots) {
            slot -= state.n_slots;
        }

        const bool active         = threadIdx.x < scan_width;
        const int  old            = active ? state.owners[slot] : -1;
        const bool protected_page = old >= 0 && state.needed[old] == epoch;
        const bool candidate      = active && !protected_page && (old < 0 || state.referenced[slot] == 0);
        const int  inclusive      = warp_prefix_inclusive_sum(int(candidate));

        if (threadIdx.x == 0) {
            cut = scan_width;
        }
        if (lane == WARP_SIZE - 1) {
            warp_sums[warp] = inclusive;
        }

        __syncthreads();

        if (warp == 0) {
            warp_sums[lane] = warp_prefix_inclusive_sum(warp_sums[lane]);
        }

        __syncthreads();

        const int rank      = inclusive - int(candidate) + (warp > 0 ? warp_sums[warp - 1] : 0);
        const int total     = warp_sums[resolve_threads / WARP_SIZE - 1];
        const int remaining = need - placed;

        if (candidate && rank == remaining - 1) {
            cut = threadIdx.x + 1;
        }

        __syncthreads();

        if (candidate && rank < remaining) {
            const int page = state.misses[placed + rank];

            if (old >= 0) {
                state.pages[old] = -1;
                atomicAdd(&n_evictions, 1);
            }

            state.owners[slot]     = page;
            state.referenced[slot] = 1;
            state.pages[page]      = slot;
        } else if (active && threadIdx.x < cut && !protected_page) {
            state.referenced[slot] = 0;
        }

        placed += min(total, remaining);
        hand   += cut;

        if (hand >= state.n_slots) {
            hand -= state.n_slots;
        }

        __syncthreads();
    }

    if (threadIdx.x == 0) {
        state.control[0] = hand;
        state.control[1] = placed;
    }

    return n_evictions;
}

static __device__ __forceinline__ int clock_place_evictions_shared(
        const cache_state & state, const pool_view & pool, int epoch, int need) {
    __shared__ int cut;
    __shared__ int warp_sums[resolve_threads / WARP_SIZE];
    __shared__ int n_evictions;

    if (threadIdx.x == 0) {
        n_evictions = 0;
    }

    __syncthreads();

    const int scan_width = min(resolve_threads, pool.total_slots);
    const int lane       = threadIdx.x % WARP_SIZE;
    const int warp       = threadIdx.x / WARP_SIZE;

    int hand   = pool.hand[0];
    int placed = 0;

    // Scan-resistant 2-bit CLOCK: newly admitted pages enter at ref=0 while hits promote
    // up to ref=3, so streaming/low-locality layers recycle their own 1-hit pages before
    // evicting warm working sets belonging to high-locality layers.
    for (int scanned = 0; placed < need && scanned < 4*pool.total_slots; scanned += scan_width) {
        int slot = hand + threadIdx.x;

        if (slot >= pool.total_slots) {
            slot -= pool.total_slots;
        }

        const bool active         = threadIdx.x < scan_width;
        const int  op             = active ? pool.owner_pair[slot] : -1;
        const int  old_page       = active ? pool.owner_page[slot] : -1;
        const bool protected_page = (op == pool.pair_id) && (old_page >= 0) && (state.needed[old_page] == epoch);
        const bool candidate      = active && !protected_page && (op < 0 || pool.referenced[slot] == 0);
        const int  inclusive      = warp_prefix_inclusive_sum(int(candidate));

        if (threadIdx.x == 0) {
            cut = scan_width;
        }
        if (lane == WARP_SIZE - 1) {
            warp_sums[warp] = inclusive;
        }

        __syncthreads();

        if (warp == 0) {
            warp_sums[lane] = warp_prefix_inclusive_sum(warp_sums[lane]);
        }

        __syncthreads();

        const int rank      = inclusive - int(candidate) + (warp > 0 ? warp_sums[warp - 1] : 0);
        const int total     = warp_sums[resolve_threads / WARP_SIZE - 1];
        const int remaining = need - placed;

        if (candidate && rank == remaining - 1) {
            cut = threadIdx.x + 1;
        }

        __syncthreads();

        if (candidate && rank < remaining) {
            const int page = state.misses[placed + rank];

            if (op >= 0 && old_page >= 0) {
                pool.pair_pages[op][old_page] = -1;
                atomicAdd(&n_evictions, 1);
            }

            pool.owner_pair[slot] = pool.pair_id;
            pool.owner_page[slot] = page;
            pool.referenced[slot] = 0;
            state.pages[page]     = slot;
        } else if (active && threadIdx.x < cut && !protected_page) {
            const int r = pool.referenced[slot];
            if (r > 0) {
                pool.referenced[slot] = r - 1;
            }
        }

        placed += min(total, remaining);
        hand   += cut;

        if (hand >= pool.total_slots) {
            hand -= pool.total_slots;
        }

        __syncthreads();
    }

    if (threadIdx.x == 0) {
        pool.hand[0]     = hand;
        state.control[1] = placed;
    }

    return n_evictions;
}

static __global__ void resolve_pages(
        cache_state state_k, cache_state state_v, const int32_t * indices, int n_indices,
        size_t offset_k, size_t offset_v, size_t row_bytes_k, size_t row_bytes_v) {
    const cache_state & state = blockIdx.x == 0 ? state_k : state_v;
    const size_t offset       = blockIdx.x == 0 ? offset_k : offset_v;
    const size_t row_bytes    = blockIdx.x == 0 ? row_bytes_k : row_bytes_v;

    __shared__ int n_protected;
    __shared__ int n_misses;
    __shared__ int n_overlap_prev;
    __shared__ int n_miss_in_prev;
    __shared__ int n_miss_seen;
    __shared__ int epoch;

    if (threadIdx.x == 0) {
        n_protected    = 0;
        n_misses       = 0;
        n_overlap_prev = 0;
        n_miss_in_prev = 0;
        n_miss_seen    = 0;

        epoch = state.control[2] == INT_MAX ? 1 : state.control[2] + 1;
        state.control[2] = epoch;
    }

    __syncthreads();

    if (epoch == 1) {
        for (int p = threadIdx.x; p < state.n_pages; p += blockDim.x) {
            state.needed[p] = 0;
        }
    }

    __syncthreads();

    int loc_prot   = 0;
    int loc_ov     = 0;
    int loc_m_prev = 0;
    int loc_m_seen = 0;

    for (int i = threadIdx.x; i < n_indices; i += blockDim.x) {
        const int row = indices ? indices[i] : i;

        if (row < 0) {
            continue;
        }

        const size_t byte = offset + size_t(row)*row_bytes;

        if (byte >= state.bytes) {
            continue;
        }

        const int page = cache_page_for_byte(state, byte);
        if (same_page_as_prev(state, indices, i, offset, row_bytes, page)) {
            continue;
        }
        const int prev = atomicExch(state.needed + page, epoch);

        if (prev != epoch) {
            const bool in_prev = epoch > 1 && prev == epoch - 1;
            if (in_prev) {
                ++loc_ov;
            }

            const int slot = state.pages[page];

            if (slot >= 0) {
                state.referenced[slot] = 1;
                ++loc_prot;
            } else {
                if (in_prev) {
                    ++loc_m_prev;
                }
                if (epoch > 1 && prev > 0) {
                    ++loc_m_seen;
                }
                const int miss = atomicAdd(&n_misses, 1);

                if (miss < state.n_slots) {
                    state.misses[miss] = page;
                }
            }
        }
    }

    if (loc_prot > 0) {
        atomicAdd(&n_protected, loc_prot);
    }
    if (loc_ov > 0) {
        atomicAdd(&n_overlap_prev, loc_ov);
    }
    if (loc_m_prev > 0) {
        atomicAdd(&n_miss_in_prev, loc_m_prev);
    }
    if (loc_m_seen > 0) {
        atomicAdd(&n_miss_seen, loc_m_seen);
    }

    __syncthreads();

    const int need = min(n_misses, state.n_slots - n_protected);
    if (need <= 0) {
        if (threadIdx.x == 0) {
            state.control[1] = 0;
            record_resolve_stats(
                state, epoch, n_protected, n_misses, 0,
                n_overlap_prev, n_miss_in_prev, n_miss_seen);
        }
        return;
    }

    const int n_evictions = clock_place_evictions(state, epoch, need);

    if (threadIdx.x == 0) {
        record_resolve_stats(
            state, epoch, n_protected, n_misses, n_evictions,
            n_overlap_prev, n_miss_in_prev, n_miss_seen);
    }
}

static __global__ void resolve_pages_shared(
        cache_state state, pool_view pool, const int32_t * indices, int n_indices,
        size_t offset, size_t row_bytes) {
    __shared__ int n_protected;
    __shared__ int n_misses;
    __shared__ int n_overlap_prev;
    __shared__ int n_miss_in_prev;
    __shared__ int n_miss_seen;
    __shared__ int epoch;

    if (threadIdx.x == 0) {
        n_protected    = 0;
        n_misses       = 0;
        n_overlap_prev = 0;
        n_miss_in_prev = 0;
        n_miss_seen    = 0;

        epoch = state.control[2] == INT_MAX ? 1 : state.control[2] + 1;
        state.control[2] = epoch;
    }

    __syncthreads();

    if (epoch == 1) {
        for (int p = threadIdx.x; p < state.n_pages; p += blockDim.x) {
            state.needed[p] = 0;
        }
    }

    __syncthreads();

    int loc_prot   = 0;
    int loc_ov     = 0;
    int loc_m_prev = 0;
    int loc_m_seen = 0;

    for (int i = threadIdx.x; i < n_indices; i += blockDim.x) {
        const int row = indices ? indices[i] : i;

        if (row < 0) {
            continue;
        }

        const size_t byte = offset + size_t(row)*row_bytes;

        if (byte >= state.bytes) {
            continue;
        }

        const int page = cache_page_for_byte(state, byte);
        if (same_page_as_prev(state, indices, i, offset, row_bytes, page)) {
            continue;
        }
        const int prev = atomicExch(state.needed + page, epoch);

        if (prev != epoch) {
            const bool in_prev = epoch > 1 && prev == epoch - 1;
            if (in_prev) {
                ++loc_ov;
            }

            const int slot = state.pages[page];

            if (slot >= 0) {
                const int r = pool.referenced[slot];
                if (r < 3) {
                    pool.referenced[slot] = r + 1;
                }
                ++loc_prot;
            } else {
                if (in_prev) {
                    ++loc_m_prev;
                }
                if (epoch > 1 && prev > 0) {
                    ++loc_m_seen;
                }
                const int miss = atomicAdd(&n_misses, 1);

                if (miss < state.n_slots) {
                    state.misses[miss] = page;
                }
            }
        }
    }

    if (loc_prot > 0) {
        atomicAdd(&n_protected, loc_prot);
    }
    if (loc_ov > 0) {
        atomicAdd(&n_overlap_prev, loc_ov);
    }
    if (loc_m_prev > 0) {
        atomicAdd(&n_miss_in_prev, loc_m_prev);
    }
    if (loc_m_seen > 0) {
        atomicAdd(&n_miss_seen, loc_m_seen);
    }

    __syncthreads();

    const int need = min(min(n_misses, state.n_slots), pool.total_slots - n_protected);
    if (need <= 0) {
        if (threadIdx.x == 0) {
            state.control[1] = 0;
            record_resolve_stats(
                state, epoch, n_protected, n_misses, 0,
                n_overlap_prev, n_miss_in_prev, n_miss_seen);
        }
        return;
    }

    const int n_evictions = clock_place_evictions_shared(state, pool, epoch, need);

    if (threadIdx.x == 0) {
        record_resolve_stats(
            state, epoch, n_protected, n_misses, n_evictions,
            n_overlap_prev, n_miss_in_prev, n_miss_seen);
    }
}

static __global__ void resolve_begin(cache_state state_k, cache_state state_v) {
    const cache_state & state = blockIdx.x == 0 ? state_k : state_v;
    __shared__ int epoch;

    if (threadIdx.x == 0) {
        epoch            = state.control[2] == INT_MAX ? 1 : state.control[2] + 1;
        state.control[1] = 0;
        state.control[2] = epoch;
        state.control[3] = 0;
        state.control[4] = 0;
        state.control[5] = 0;
        state.control[6] = 0;
        state.control[7] = 0;
        state.control[8] = 0;
        state.control[9] = 0;
    }

    __syncthreads();

    if (epoch == 1) {
        for (int p = threadIdx.x; p < state.n_pages; p += blockDim.x) {
            state.needed[p] = 0;
        }
    }
}

static __global__ void resolve_mark_needed(
        cache_state state_k, cache_state state_v, const int32_t * indices, int n_indices,
        size_t offset_k, size_t offset_v, size_t row_bytes_k, size_t row_bytes_v) {
    const cache_state & state = blockIdx.y == 0 ? state_k : state_v;
    const size_t offset       = blockIdx.y == 0 ? offset_k : offset_v;
    const size_t row_bytes    = blockIdx.y == 0 ? row_bytes_k : row_bytes_v;
    const int    epoch        = state.control[2];

    __shared__ int sh_prot;
    __shared__ int sh_ov;
    __shared__ int sh_m_prev;
    __shared__ int sh_m_seen;
    if (threadIdx.x == 0) {
        sh_prot   = 0;
        sh_ov     = 0;
        sh_m_prev = 0;
        sh_m_seen = 0;
    }
    __syncthreads();

    int loc_prot   = 0;
    int loc_ov     = 0;
    int loc_m_prev = 0;
    int loc_m_seen = 0;

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_indices; i += gridDim.x * blockDim.x) {
        const int row = indices ? indices[i] : i;
        if (row < 0) {
            continue;
        }
        const size_t byte = offset + size_t(row) * row_bytes;
        if (byte >= state.bytes) {
            continue;
        }

        const int page = cache_page_for_byte(state, byte);
        if (same_page_as_prev(state, indices, i, offset, row_bytes, page)) {
            continue;
        }
        const int prev = atomicExch(state.needed + page, epoch);

        if (prev != epoch) {
            const bool in_prev = epoch > 1 && prev == epoch - 1;
            if (in_prev) {
                ++loc_ov;
            }
            const int slot = state.pages[page];
            if (slot >= 0) {
                state.referenced[slot] = 1;
                ++loc_prot;
            } else {
                if (in_prev) {
                    ++loc_m_prev;
                }
                if (epoch > 1 && prev > 0) {
                    ++loc_m_seen;
                }
                const int miss = atomicAdd(state.control + 4, 1);
                if (miss < state.n_slots) {
                    state.misses[miss] = page;
                }
            }
        }
    }

    if (loc_prot > 0) {
        atomicAdd(&sh_prot, loc_prot);
    }
    if (loc_ov > 0) {
        atomicAdd(&sh_ov, loc_ov);
    }
    if (loc_m_prev > 0) {
        atomicAdd(&sh_m_prev, loc_m_prev);
    }
    if (loc_m_seen > 0) {
        atomicAdd(&sh_m_seen, loc_m_seen);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        if (sh_prot > 0) {
            atomicAdd(state.control + 3, sh_prot);
        }
        if (sh_ov > 0) {
            atomicAdd(state.control + 6, sh_ov);
        }
        if (sh_m_prev > 0) {
            atomicAdd(state.control + 8, sh_m_prev);
        }
        if (sh_m_seen > 0) {
            atomicAdd(state.control + 9, sh_m_seen);
        }
    }
}

static __global__ void resolve_mark_needed_shared(
        cache_state state, pool_view pool, const int32_t * indices, int n_indices,
        size_t offset, size_t row_bytes) {
    const int epoch = state.control[2];

    __shared__ int sh_prot;
    __shared__ int sh_ov;
    __shared__ int sh_m_prev;
    __shared__ int sh_m_seen;
    if (threadIdx.x == 0) {
        sh_prot   = 0;
        sh_ov     = 0;
        sh_m_prev = 0;
        sh_m_seen = 0;
    }
    __syncthreads();

    int loc_prot   = 0;
    int loc_ov     = 0;
    int loc_m_prev = 0;
    int loc_m_seen = 0;

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_indices; i += gridDim.x * blockDim.x) {
        const int row = indices ? indices[i] : i;
        if (row < 0) {
            continue;
        }
        const size_t byte = offset + size_t(row) * row_bytes;
        if (byte >= state.bytes) {
            continue;
        }

        const int page = cache_page_for_byte(state, byte);
        if (same_page_as_prev(state, indices, i, offset, row_bytes, page)) {
            continue;
        }
        const int prev = atomicExch(state.needed + page, epoch);

        if (prev != epoch) {
            const bool in_prev = epoch > 1 && prev == epoch - 1;
            if (in_prev) {
                ++loc_ov;
            }
            const int slot = state.pages[page];
            if (slot >= 0) {
                const int r = pool.referenced[slot];
                if (r < 3) {
                    pool.referenced[slot] = r + 1;
                }
                ++loc_prot;
            } else {
                if (in_prev) {
                    ++loc_m_prev;
                }
                if (epoch > 1 && prev > 0) {
                    ++loc_m_seen;
                }
                const int miss = atomicAdd(state.control + 4, 1);
                if (miss < state.n_slots) {
                    state.misses[miss] = page;
                }
            }
        }
    }

    if (loc_prot > 0) {
        atomicAdd(&sh_prot, loc_prot);
    }
    if (loc_ov > 0) {
        atomicAdd(&sh_ov, loc_ov);
    }
    if (loc_m_prev > 0) {
        atomicAdd(&sh_m_prev, loc_m_prev);
    }
    if (loc_m_seen > 0) {
        atomicAdd(&sh_m_seen, loc_m_seen);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        if (sh_prot > 0) {
            atomicAdd(state.control + 3, sh_prot);
        }
        if (sh_ov > 0) {
            atomicAdd(state.control + 6, sh_ov);
        }
        if (sh_m_prev > 0) {
            atomicAdd(state.control + 8, sh_m_prev);
        }
        if (sh_m_seen > 0) {
            atomicAdd(state.control + 9, sh_m_seen);
        }
    }
}

static __global__ void resolve_evictions(cache_state state_k, cache_state state_v) {
    const cache_state & state = blockIdx.x == 0 ? state_k : state_v;
    const int epoch          = state.control[2];
    const int n_protected    = state.control[3];
    const int n_misses       = state.control[4];
    const int n_overlap_prev = state.control[6];
    const int n_miss_in_prev = state.control[8];
    const int n_miss_seen    = state.control[9];

    const int need = min(n_misses, state.n_slots - n_protected);
    if (need <= 0) {
        if (threadIdx.x == 0) {
            state.control[1] = 0;
            record_resolve_stats(
                state, epoch, n_protected, n_misses, 0,
                n_overlap_prev, n_miss_in_prev, n_miss_seen);
        }
        return;
    }

    const int n_evictions = clock_place_evictions(state, epoch, need);
    if (threadIdx.x == 0) {
        record_resolve_stats(
            state, epoch, n_protected, n_misses, n_evictions,
            n_overlap_prev, n_miss_in_prev, n_miss_seen);
    }
}

static __global__ void resolve_evictions_shared(cache_state state, pool_view pool) {
    const int epoch          = state.control[2];
    const int n_protected    = state.control[3];
    const int n_misses       = state.control[4];
    const int n_overlap_prev = state.control[6];
    const int n_miss_in_prev = state.control[8];
    const int n_miss_seen    = state.control[9];

    const int need = min(min(n_misses, state.n_slots), pool.total_slots - n_protected);
    if (need <= 0) {
        if (threadIdx.x == 0) {
            state.control[1] = 0;
            record_resolve_stats(
                state, epoch, n_protected, n_misses, 0,
                n_overlap_prev, n_miss_in_prev, n_miss_seen);
        }
        return;
    }

    const int n_evictions = clock_place_evictions_shared(state, pool, epoch, need);
    if (threadIdx.x == 0) {
        record_resolve_stats(
            state, epoch, n_protected, n_misses, n_evictions,
            n_overlap_prev, n_miss_in_prev, n_miss_seen);
    }
}

template <typename T, bool USE_POOL>
static __global__ void admit_written_pages(
        cache_state state, pool_view pool, const T * indices, int n,
        size_t offset, size_t row_bytes) {
    __shared__ int n_protected;
    __shared__ int n_misses;
    __shared__ int epoch;

    if (threadIdx.x == 0) {
        n_protected = 0;
        n_misses    = 0;
        epoch = state.control[2] == INT_MAX ? 1 : state.control[2] + 1;
        state.control[2] = epoch;
    }
    __syncthreads();

    if (epoch == 1) {
        for (int p = threadIdx.x; p < state.n_pages; p += blockDim.x) {
            state.needed[p] = 0;
        }
    }
    __syncthreads();

    int loc_prot = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int64_t row = int64_t(indices[i]);
        if (row < 0) {
            continue;
        }
        const size_t byte = offset + size_t(row) * row_bytes;
        if (byte >= state.bytes) {
            continue;
        }
        const int page = cache_page_for_byte(state, byte);
        if (same_page_as_prev(state, indices, i, offset, row_bytes, page)) {
            continue;
        }
        const int prev = atomicExch(state.needed + page, epoch);
        if (prev != epoch) {
            const int slot = state.pages[page];
            if (slot >= 0) {
                if constexpr (!USE_POOL) {
                    state.referenced[slot] = 1;
                }
                ++loc_prot;
            } else {
                const int miss = atomicAdd(&n_misses, 1);
                if (miss < state.n_slots) {
                    state.misses[miss] = page;
                }
            }
        }
    }

    if (loc_prot > 0) {
        atomicAdd(&n_protected, loc_prot);
    }
    __syncthreads();

    const int capacity = USE_POOL ? pool.total_slots : state.n_slots;
    const int need     = min(min(n_misses, state.n_slots), capacity - n_protected);
    if (need <= 0) {
        if (threadIdx.x == 0) {
            state.control[1] = 0;
        }
        return;
    }

    if constexpr (USE_POOL) {
        (void) clock_place_evictions_shared(state, pool, epoch, need);
    } else {
        (void) clock_place_evictions(state, epoch, need);
    }
}

static __global__ void copy_pages(cache_state state_k, cache_state state_v, cache_state meta_k, cache_state meta_v) {
    const cache_state & data = blockIdx.y == 0 ? state_k : state_v;
    const cache_state & meta = blockIdx.y == 0 ? meta_k  : meta_v;
    const int n_misses = meta.control[1];
    if (n_misses <= 0) {
        return;
    }

    for (int i = blockIdx.x; i < n_misses; i += gridDim.x) {
        const int     page   = meta.misses[i];
        const int     slot   = meta.pages[page];
        const size_t  offset = size_t(page) * data.page_bytes;
        const size_t  bytes  = min(data.page_bytes, data.bytes - offset);
        const uint4 * src    = reinterpret_cast<const uint4 *>(data.device_host + offset);
        uint4 *       dst    = reinterpret_cast<uint4 *>(data.cache + size_t(slot) * data.page_bytes);

        const size_t  n16     = bytes / sizeof(uint4);
        const size_t  stride4 = size_t(blockDim.x) * 4;
        size_t j = threadIdx.x;
        // Unroll 4x load-then-store to keep multiple PCIe reads in flight per wave.
        for (; j + size_t(blockDim.x) * 3 < n16; j += stride4) {
            const uint4 v0 = src[j];
            const uint4 v1 = src[j + blockDim.x];
            const uint4 v2 = src[j + size_t(blockDim.x) * 2];
            const uint4 v3 = src[j + size_t(blockDim.x) * 3];
            dst[j]                         = v0;
            dst[j + blockDim.x]            = v1;
            dst[j + size_t(blockDim.x) * 2] = v2;
            dst[j + size_t(blockDim.x) * 3] = v3;
        }
        for (; j < n16; j += blockDim.x) {
            dst[j] = src[j];
        }
        if (bytes % sizeof(uint4) != 0) {
            const char * s = data.device_host + offset;
            char *       d = data.cache + size_t(slot) * data.page_bytes;
            for (size_t k = n16 * sizeof(uint4) + threadIdx.x; k < bytes; k += blockDim.x) {
                d[k] = s[k];
            }
        }
    }
}

template <typename T, bool USE_POOL>
static __global__ void sync_rows(
        cache_state state, cache_state meta, pool_view pool, const T * indices, int n,
        size_t offset, size_t row_bytes) {
    for (int i = blockIdx.x; i < n; i += gridDim.x) {
        const int64_t row = int64_t(indices[i]);
        if (row < 0) {
            continue;
        }

        const size_t byte = offset + size_t(row) * row_bytes;
        if (byte >= state.bytes) {
            continue;
        }

        const int page = cache_page_for_byte(state, byte);
        const int slot = meta.pages[page];
        if (slot < 0) {
            continue;
        }

        const size_t in_page = byte - size_t(page) * state.page_bytes;
        const size_t nbytes  = min(row_bytes, state.bytes - byte);
        if (in_page + nbytes > state.page_bytes) {
            if (threadIdx.x == 0) {
                const int evicted = atomicExch(meta.pages + page, -1);
                if (evicted >= 0) {
                    if constexpr (USE_POOL) {
                        pool.owner_pair[evicted] = -1;
                        pool.owner_page[evicted] = -1;
                    } else {
                        meta.owners[evicted] = -1;
                    }
                }
            }
            continue;
        }

        const char * src = state.device_host + byte;
        char *       dst = state.cache + size_t(slot) * state.page_bytes + in_page;
        const uintptr_t align_mask = reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst);
        if ((align_mask & 15u) == 0) {
            const size_t  n16 = nbytes / sizeof(uint4);
            const uint4 * s16 = reinterpret_cast<const uint4 *>(src);
            uint4 *       d16 = reinterpret_cast<uint4 *>(dst);
            for (size_t j = threadIdx.x; j < n16; j += blockDim.x) {
                d16[j] = s16[j];
            }
            for (size_t j = n16 * sizeof(uint4) + threadIdx.x; j < nbytes; j += blockDim.x) {
                dst[j] = src[j];
            }
        } else if ((align_mask & 7u) == 0) {
            const size_t  n8 = nbytes / sizeof(uint2);
            const uint2 * s8 = reinterpret_cast<const uint2 *>(src);
            uint2 *       d8 = reinterpret_cast<uint2 *>(dst);
            for (size_t j = threadIdx.x; j < n8; j += blockDim.x) {
                d8[j] = s8[j];
            }
            for (size_t j = n8 * sizeof(uint2) + threadIdx.x; j < nbytes; j += blockDim.x) {
                dst[j] = src[j];
            }
        } else if ((align_mask & 3u) == 0) {
            const size_t     n4 = nbytes / sizeof(uint32_t);
            const uint32_t * s4 = reinterpret_cast<const uint32_t *>(src);
            uint32_t *       d4 = reinterpret_cast<uint32_t *>(dst);
            for (size_t j = threadIdx.x; j < n4; j += blockDim.x) {
                d4[j] = s4[j];
            }
            for (size_t j = n4 * sizeof(uint32_t) + threadIdx.x; j < nbytes; j += blockDim.x) {
                dst[j] = src[j];
            }
        } else {
            for (size_t j = threadIdx.x; j < nbytes; j += blockDim.x) {
                dst[j] = src[j];
            }
        }
    }
}

template <typename T, bool USE_POOL>
static __global__ void invalidate_rows(
        cache_state state, pool_view pool, const T * indices, int n, size_t offset, size_t row_bytes) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        const size_t byte = offset + size_t(indices[i]) * row_bytes;

        if (byte < state.bytes) {
            const int slot = atomicExch(state.pages + cache_page_for_byte(state, byte), -1);

            if (slot >= 0) {
                if constexpr (USE_POOL) {
                    pool.owner_pair[slot] = -1;
                    pool.owner_page[slot] = -1;
                } else {
                    state.owners[slot] = -1;
                }
            }
        }
    }
}

}  // namespace

bool ggml_backend_buft_is_cuda_sparse_kv(ggml_backend_buffer_type_t buft) {
    return buft && buft->iface.get_name == type_name;
}

bool ggml_cuda_sparse_kv_is_paged(const ggml_tensor * tensor) {
    while (tensor && !tensor->buffer && tensor->view_src) {
        tensor = tensor->view_src;
    }
    return tensor && tensor->buffer && ggml_backend_buft_is_cuda_sparse_kv(ggml_backend_buffer_get_type(tensor->buffer));
}

bool ggml_cuda_sparse_kv_fits(const ggml_tensor * tensor) {
    const ggml_tensor * storage = tensor;
    size_t offset = 0;
    while (storage->view_src) {
        offset += storage->view_offs;
        storage = storage->view_src;
    }

    const ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(storage->buffer);
    const auto & type = *static_cast<type_context *>(buft->context);
    const uint32_t page_tokens = type.page_tokens;
    const size_t page_bytes = size_t(page_tokens) * storage->nb[1];
    const size_t n_pages = (storage->ne[1] + page_tokens - 1) / page_tokens;
    const size_t n_slots = std::min<size_t>(n_pages, type.resident_tokens / page_tokens);
    const size_t first_page = offset / page_bytes;
    const size_t last_page = (offset + ggml_nbytes(tensor) - 1) / page_bytes;

    return last_page - first_page + 1 <= n_slots;
}

ggml_backend_buffer_type_t ggml_backend_cuda_sparse_kv_buffer_type(
        ggml_backend_dev_t dev, uint32_t resident_tokens, uint32_t page_tokens) {
    GGML_ASSERT(page_tokens >= 1 && resident_tokens >= page_tokens);

    static std::mutex mutex;
    static std::map<std::tuple<ggml_backend_dev_t, uint32_t, uint32_t>, std::unique_ptr<ggml_backend_buffer_type>> types;

    std::lock_guard<std::mutex> lock(mutex);
    auto & buft = types[{ dev, resident_tokens, page_tokens }];

    if (!buft) {
        auto reg    = ggml_backend_dev_backend_reg(dev);
        int  device = 0;

        while (ggml_backend_reg_dev_get(reg, device) != dev) {
            ++device;
        }

        buft                     = std::make_unique<ggml_backend_buffer_type>();
        buft->iface              = ggml_backend_cpu_buffer_type()->iface;
        buft->iface.get_name     = type_name;
        buft->iface.alloc_buffer = alloc_buffer;
        buft->device             = dev;
        buft->context =
            new type_context{ std::string(ggml_backend_dev_name(dev)) + "_SPARSE_KV", device, resident_tokens, page_tokens };
    }

    return buft.get();
}

size_t ggml_backend_cuda_sparse_kv_tensor_device_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    if (!ggml_backend_buft_is_cuda_sparse_kv(buft) || tensor->view_src) {
        return 0;
    }

    const auto & type = *static_cast<type_context *>(buft->context);
    const uint32_t page_tokens = type.page_tokens;
    const size_t n_pages = (tensor->ne[1] + page_tokens - 1) / page_tokens;
    const size_t n_slots = std::min<size_t>(n_pages, type.resident_tokens / page_tokens);
    return n_slots * size_t(page_tokens) * tensor->nb[1] + cache_metadata_size(n_pages, n_slots);
}

bool ggml_backend_cuda_sparse_kv_q8_supported() {
#ifdef GGML_USE_HIP
    return true;
#else
    return false;
#endif
}

bool ggml_backend_cuda_sparse_kv_type_supported(ggml_type type) {
#ifdef GGML_USE_HIP
    return type == GGML_TYPE_F16 || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_ZNQ7_L;
#else
    return type == GGML_TYPE_F16;
#endif
}

void * ggml_cuda_sparse_kv_device_ptr(const ggml_tensor * tensor) {
    auto & ctx = context(tensor->buffer);
    return static_cast<char *>(ctx.device_host) +
           (static_cast<const char *>(tensor->data) - static_cast<const char *>(ctx.host));
}

bool ggml_cuda_sparse_kv_get_view(const ggml_tensor * tensor, ggml_cuda_sparse_kv_view & view) {
    cache_state * state = find_cache(tensor);
    if (!state || !state->cache) {
        return false;
    }

    cache_state * meta = state->paired_primary ? state->paired_primary : state;
    view = { state->device_host, state->cache, meta->pages, state->page_bytes, state->page_shift };
    return true;
}

void ggml_cuda_sparse_kv_ensure_paired(
        ggml_backend_cuda_context & ctx, const ggml_tensor * K, const ggml_tensor * V) {
    cache_state * state_k = find_cache(K);
    cache_state * state_v = find_cache(V);
    if (!state_k || !state_v || K->buffer != V->buffer) {
        return;
    }
    const size_t offset_k = static_cast<const char *>(K->data) - state_k->host;
    const size_t offset_v = static_cast<const char *>(V->data) - state_v->host;
    if (can_pair_kv(state_k, state_v, K, V, offset_k, offset_v)) {
        (void) ensure_paired_internal(context(K->buffer), state_k, state_v, ctx.stream());
    }
}

static void launch_resolve_pages(
        cudaStream_t stream,
        const cache_state & state_0, const cache_state & state_1, int n_resolve,
        const int32_t * indices, int n_indices,
        size_t offset_0, size_t offset_1, size_t row_bytes_0, size_t row_bytes_1) {
    if (n_indices <= 4096) {
        resolve_pages<<<n_resolve, resolve_threads, 0, stream>>>(
                state_0, state_1, indices, n_indices, offset_0, offset_1, row_bytes_0, row_bytes_1);
    } else {
        const int mark_blocks = std::min(64, (n_indices + 1023) / 1024);
        resolve_begin<<<n_resolve, 256, 0, stream>>>(state_0, state_1);
        resolve_mark_needed<<<dim3(mark_blocks, n_resolve), 256, 0, stream>>>(
                state_0, state_1, indices, n_indices, offset_0, offset_1, row_bytes_0, row_bytes_1);
        resolve_evictions<<<n_resolve, resolve_threads, 0, stream>>>(state_0, state_1);
    }
}

static void launch_resolve_pages_shared(
        cudaStream_t stream,
        const cache_state & state, const pool_view & pool,
        const int32_t * indices, int n_indices,
        size_t offset, size_t row_bytes) {
    if (n_indices <= 4096) {
        resolve_pages_shared<<<1, resolve_threads, 0, stream>>>(
                state, pool, indices, n_indices, offset, row_bytes);
    } else {
        const int mark_blocks = std::min(64, (n_indices + 1023) / 1024);
        resolve_begin<<<1, 256, 0, stream>>>(state, state);
        resolve_mark_needed_shared<<<mark_blocks, 256, 0, stream>>>(
                state, pool, indices, n_indices, offset, row_bytes);
        resolve_evictions_shared<<<1, resolve_threads, 0, stream>>>(state, pool);
    }
}

void ggml_cuda_sparse_kv_prepare(
        ggml_backend_cuda_context & ctx, const ggml_tensor * K, const ggml_tensor * V,
        const int32_t * indices, int n_indices, ggml_cuda_sparse_kv_view & K_cache, ggml_cuda_sparse_kv_view & V_cache) {
    cache_state * state_k = find_cache(K);
    cache_state * state_v = find_cache(V);
    GGML_ASSERT(state_k && state_v);

    auto & buf_ctx = context(K->buffer);
    const size_t offset_k = static_cast<const char *>(K->data) - state_k->host;
    const size_t offset_v = static_cast<const char *>(V->data) - state_v->host;
    const int copy_blocks = n_indices <= 4096 ? 32 : 96;

    const bool want_pair = K->buffer == V->buffer && can_pair_kv(state_k, state_v, K, V, offset_k, offset_v);

    cache_state * stats_state = state_k;

    if (want_pair) {
        cache_state * primary = ensure_paired_internal(buf_ctx, state_k, state_v, ctx.stream());
        stats_state = primary;

        if (buf_ctx.pool.active && primary->pool_pair_id >= 0) {
            launch_resolve_pages_shared(ctx.stream(), *primary, buf_ctx.pool.view(primary->pool_pair_id),
                    indices, n_indices, offset_k, K->nb[1]);
        } else {
            launch_resolve_pages(ctx.stream(), *primary, *primary, 1, indices, n_indices, offset_k, offset_k, K->nb[1], K->nb[1]);
        }
        copy_pages<<<dim3(copy_blocks, 2), 256, 0, ctx.stream()>>>(*state_k, *state_v, *primary, *primary);

        K_cache = { state_k->device_host, state_k->cache, primary->pages, state_k->page_bytes, state_k->page_shift };
        V_cache = { state_v->device_host, state_v->cache, primary->pages, state_v->page_bytes, state_v->page_shift };
    } else {
        GGML_ASSERT(!buf_ctx.pool.active && "unpaired/aliased sparse KV views not supported after shared pool activation");
        unpair_state_async(state_k, ctx.stream());
        if (state_v != state_k) {
            unpair_state_async(state_v, ctx.stream());
        }

        const int n_caches = state_k == state_v ? 1 : 2;
        launch_resolve_pages(ctx.stream(), *state_k, *state_v, n_caches, indices, n_indices, offset_k, offset_v, K->nb[1], V->nb[1]);
        copy_pages<<<dim3(copy_blocks, n_caches), 256, 0, ctx.stream()>>>(*state_k, *state_v, *state_k, *state_v);

        if (n_caches == 1 && (offset_k != offset_v || K->nb[1] != V->nb[1])) {
            launch_resolve_pages(ctx.stream(), *state_v, *state_v, 1, indices, n_indices, offset_v, offset_v, V->nb[1], V->nb[1]);
            copy_pages<<<copy_blocks, 256, 0, ctx.stream()>>>(*state_v, *state_v, *state_v, *state_v);
        }

        K_cache = { state_k->device_host, state_k->cache, state_k->pages, state_k->page_bytes, state_k->page_shift };
        V_cache = { state_v->device_host, state_v->cache, state_v->pages, state_v->page_bytes, state_v->page_shift };
    }

    CUDA_CHECK(cudaGetLastError());

    if (sparse_kv_stats_level() >= 2 && !stream_is_capturing(ctx.stream())) {
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        int ctrl[control_ints] = {};
        CUDA_CHECK(cudaMemcpy(ctrl, stats_state->control, control_ints * sizeof(int), cudaMemcpyDeviceToHost));
        fprintf(stderr, "sparse_kv_step K=%p epoch=%d n_idx=%d | hit=%d miss=%d placed=%d evict=%d uniq=%d coh=%.1f%% (%d/%d) miss_prev=%d miss_seen=%d\n",
            (const void *) stats_state, ctrl[2], n_indices, ctrl[3], ctrl[4], ctrl[1], ctrl[5], ctrl[7],
            ctrl[7] > 0 ? 100.0 * double(ctrl[6]) / double(ctrl[7]) : 0.0, ctrl[6], ctrl[7], ctrl[8], ctrl[9]);
    }
}

void ggml_cuda_sparse_kv_sync_rows(
        ggml_backend_cuda_context & ctx, const ggml_tensor * tensor, const ggml_tensor * indices) {
    cache_state * state = find_cache(tensor);

    if (!state || !state->cache) {
        return;
    }

    auto & buf_ctx = context(tensor->buffer);
    cache_state * meta = state->paired_primary ? state->paired_primary : state;
    const bool use_pool = buf_ctx.pool.active && meta->pool_pair_id >= 0;
    const pool_view pv = use_pool ? buf_ctx.pool.view(meta->pool_pair_id) : pool_view{};

    GGML_ASSERT(ggml_is_contiguous(indices));
    const int    n      = ggml_nelements(indices);
    const size_t offset = static_cast<const char *>(tensor->data) - state->host;

    if (n <= 0) {
        return;
    }

    auto launch_sync = [&](int blocks) {
        if (indices->type == GGML_TYPE_I64) {
            if (use_pool) {
                sync_rows<int64_t, true><<<blocks, 256, 0, ctx.stream()>>>(
                        *state, *meta, pv, static_cast<const int64_t *>(indices->data), n, offset, tensor->nb[1]);
            } else {
                sync_rows<int64_t, false><<<blocks, 256, 0, ctx.stream()>>>(
                        *state, *meta, pv, static_cast<const int64_t *>(indices->data), n, offset, tensor->nb[1]);
            }
        } else {
            GGML_ASSERT(indices->type == GGML_TYPE_I32);
            if (use_pool) {
                sync_rows<int32_t, true><<<blocks, 256, 0, ctx.stream()>>>(
                        *state, *meta, pv, static_cast<const int32_t *>(indices->data), n, offset, tensor->nb[1]);
            } else {
                sync_rows<int32_t, false><<<blocks, 256, 0, ctx.stream()>>>(
                        *state, *meta, pv, static_cast<const int32_t *>(indices->data), n, offset, tensor->nb[1]);
            }
        }
    };

    if (n <= 64) {
        launch_sync(n);
    } else if (sparse_kv_prefill_admit_enabled() && state->paired_peer != nullptr) {
        // Keep already-mapped pages fresh on prefill writes, and when V (the second half
        // of the K/V pair) finishes writing, admit newly written pages into VRAM so both
        // prefill staging and decode token 0 get immediate VRAM hits.
        launch_sync(std::min(n, 256));
        if (state->paired_primary != nullptr) {
            cache_state * primary = state->paired_primary;
            if (indices->type == GGML_TYPE_I64) {
                if (use_pool) {
                    admit_written_pages<int64_t, true><<<1, resolve_threads, 0, ctx.stream()>>>(
                            *primary, pv, static_cast<const int64_t *>(indices->data), n, offset, tensor->nb[1]);
                } else {
                    admit_written_pages<int64_t, false><<<1, resolve_threads, 0, ctx.stream()>>>(
                            *primary, pv, static_cast<const int64_t *>(indices->data), n, offset, tensor->nb[1]);
                }
            } else {
                GGML_ASSERT(indices->type == GGML_TYPE_I32);
                if (use_pool) {
                    admit_written_pages<int32_t, true><<<1, resolve_threads, 0, ctx.stream()>>>(
                            *primary, pv, static_cast<const int32_t *>(indices->data), n, offset, tensor->nb[1]);
                } else {
                    admit_written_pages<int32_t, false><<<1, resolve_threads, 0, ctx.stream()>>>(
                            *primary, pv, static_cast<const int32_t *>(indices->data), n, offset, tensor->nb[1]);
                }
            }
            const int copy_blocks = std::min(96, std::max(32, (n + 3) / 4));
            copy_pages<<<dim3(copy_blocks, 2), 256, 0, ctx.stream()>>>(*primary, *state, *primary, *primary);
        }
    } else if (indices->type == GGML_TYPE_I64) {
        if (use_pool) {
            invalidate_rows<int64_t, true><<<(n + 255) / 256, 256, 0, ctx.stream()>>>(
                    *meta, pv, static_cast<const int64_t *>(indices->data), n, offset, tensor->nb[1]);
        } else {
            invalidate_rows<int64_t, false><<<(n + 255) / 256, 256, 0, ctx.stream()>>>(
                    *meta, pv, static_cast<const int64_t *>(indices->data), n, offset, tensor->nb[1]);
        }
    } else {
        GGML_ASSERT(indices->type == GGML_TYPE_I32);
        if (use_pool) {
            invalidate_rows<int32_t, true><<<(n + 255) / 256, 256, 0, ctx.stream()>>>(
                    *meta, pv, static_cast<const int32_t *>(indices->data), n, offset, tensor->nb[1]);
        } else {
            invalidate_rows<int32_t, false><<<(n + 255) / 256, 256, 0, ctx.stream()>>>(
                    *meta, pv, static_cast<const int32_t *>(indices->data), n, offset, tensor->nb[1]);
        }
    }

    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_sparse_kv_invalidate(ggml_backend_cuda_context & ctx, const ggml_tensor * tensor) {
    cache_state * state = find_cache(tensor);

    if (!state) {
        return;
    }

    auto & buf_ctx = context(tensor->buffer);
    cache_state * meta = state->paired_primary ? state->paired_primary : state;

    if (buf_ctx.pool.active && meta->pool_pair_id >= 0) {
        CUDA_CHECK(cudaMemsetAsync(meta->pages, 0xff, meta->n_pages * sizeof(int), ctx.stream()));
        release_pool_pair_async(buf_ctx.pool, meta->pool_pair_id, ctx.stream());
    } else {
        CUDA_CHECK(cudaMemsetAsync(meta->pages, 0xff, (meta->n_pages + meta->n_slots)*sizeof(int), ctx.stream()));
        CUDA_CHECK(cudaMemsetAsync(meta->referenced, 0, meta->n_slots*sizeof(int), ctx.stream()));
    }
}
