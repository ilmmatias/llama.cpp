#include "models.h"
#include "llama-impl.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"

#include <algorithm>
#include <cinttypes>
#include <cstdlib>
#include <cstring>

// bad metadata must be catchable: GGML_ASSERT aborts the whole process
static void qwen4exp_require_nonzero(const llama_model_loader & ml, llm_kv kid, uint32_t value) {
    if (value == 0) {
        throw std::runtime_error(format("%s must be greater than zero, got %u", ml.llm_kv(kid).c_str(), value));
    }
}

// get_arr() copies a short array as-is, leaving a zero tail the n-gram hash silently drops
static void qwen4exp_require_arr_len(llama_model_loader & ml, llm_kv kid, uint32_t n_min) {
    uint32_t n_arr = 0;
    ml.get_arr_n(kid, n_arr, true);
    if (n_arr < n_min) {
        throw std::runtime_error(format("%s has %u entries, but at least %u are required",
                                        ml.llm_kv(kid).c_str(), n_arr, n_min));
    }
}

void llama_model_qwen4exp::load_arch_hparams(llama_model_loader & ml) {
    GGML_ASSERT(hparams.n_layer_nextn < hparams.n_layer_all && "n_layer_nextn must be < block_count");

    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // HC; low_rank is qwen4exp-specific, DeepSeek-V4 leaves it absent (full rank)
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,    hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    // a count of 1 has nothing to mix: transformers configuration_qwen4_exp.py:196, vLLM
    // config.py:49 and SGLang configs/qwen4_exp.py:38 all raise on hc_count <= 1
    if (hparams.dsv4_hc_mult <= 1) {
        throw std::runtime_error(format("%s must be greater than one, got %u",
                                        ml.llm_kv(LLM_KV_HYPER_CONNECTION_COUNT).c_str(), hparams.dsv4_hc_mult));
    }
    qwen4exp_require_nonzero(ml, LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    hparams.n_embd_out_impl   = hparams.n_embd;
    hparams.n_embd_nextn_impl = hparams.dsv4_hc_mult * hparams.n_embd;

    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key_or_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, hparams.n_layer_all, false);

    // Qwen4Exp shares one configured indexer ratio across its full-attention blocks.
    // Older converters wrote zero for MTP to select dense attention, even though
    // its indexer uses the same ratio. Dense MTP is selected by the context, not
    // by discarding the head's block geometry.
    if (hparams.n_layer_nextn > 0 && std::any_of(
            hparams.dsv4_compress_ratios.begin() + hparams.n_layer(),
            hparams.dsv4_compress_ratios.begin() + hparams.n_layer_all,
            [](uint32_t ratio) { return ratio == 0; })) {
        uint32_t shared_ratio = 0;

        for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
            const uint32_t ratio = hparams.dsv4_compress_ratios[il];
            if (ratio == 0) {
                continue;
            }

            if (shared_ratio != 0 && shared_ratio != ratio) {
                shared_ratio = 0;
                break;
            }

            shared_ratio = ratio;
        }

        for (uint32_t il = hparams.n_layer(); il < hparams.n_layer_all; ++il) {
            if (hparams.dsv4_compress_ratios[il] == 0) {
                hparams.dsv4_compress_ratios[il] = shared_ratio;
            }
        }
    }

    // PLE n-gram hash embeddings; if the key group is absent every field stays zero
    hparams.is_ple_impl.reset();
    hparams.ple_n_heads = 0;

    uint32_t n_ple = 0;
    ml.get_arr_n(LLM_KV_PLE_LAYERS, n_ple, false);
    if (n_ple > 0) {
        std::vector<uint32_t> ple_layers;
        ml.get_arr(LLM_KV_PLE_LAYERS, ple_layers);
        if (n_ple != 1) {
            // hparams holds one set of hash constants, so several PLE modules cannot be represented
            throw std::runtime_error(format("%s lists %u layers, but only one PLE layer is supported",
                                            ml.llm_kv(LLM_KV_PLE_LAYERS).c_str(), n_ple));
        }
        for (uint32_t il : ple_layers) {
            if (il >= hparams.n_layer_all) {
                throw std::runtime_error(format("PLE layer %u is out of range", il));
            }
            hparams.is_ple_impl.set(il);
        }

        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,      hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM, hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_PLE_CONV_KERNEL,     hparams.ple_conv_kernel);
        ml.get_key(LLM_KV_PLE_EOS_TOKEN_ID,    hparams.ple_eos_token_id);
        // optional: files written before this key fall back to the EOS token
        ml.get_key(LLM_KV_PLE_IMAGE_TOKEN_ID,  hparams.ple_image_token_id, false);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.n_embd_per_layer);
        qwen4exp_require_nonzero(ml, LLM_KV_PLE_CONV_KERNEL,             hparams.ple_conv_kernel);
        qwen4exp_require_nonzero(ml, LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  hparams.n_embd_per_layer);

        hparams.ple_embd_token = hparams.ple_image_token_id != 0
            ? (llama_token) hparams.ple_image_token_id
            : (llama_token) hparams.ple_eos_token_id;
        if (hparams.ple_ngram_size < 2 || hparams.ple_ngram_size > LLAMA_MAX_PLE_NGRAM) {
            throw std::runtime_error(format("PLE n-gram size %u is out of range", hparams.ple_ngram_size));
        }
        const uint64_t ple_n_heads = (uint64_t)(hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
        if (ple_n_heads == 0 || ple_n_heads > LLAMA_MAX_PLE_HEADS) {
            throw std::runtime_error(format("PLE head count %" PRIu64 " is out of range", ple_n_heads));
        }
        hparams.ple_n_heads  = (uint32_t) ple_n_heads;
        hparams.ple_head_dim = hparams.n_embd_per_layer;

        qwen4exp_require_arr_len(ml, LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_ngram_size);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_OFFSETS,      hparams.ple_n_heads);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_VOCAB_SIZES,  hparams.ple_n_heads);

        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_layer_multipliers);

        // the file stores the head ranges as uint64, so read at that width and narrow to the int32 the gather uses
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_offsets     = {};
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_vocab_sizes = {};
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,     head_offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES, head_vocab_sizes);
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            if (head_vocab_sizes[h] == 0 ||
                head_offsets[h]     > INT32_MAX ||
                head_vocab_sizes[h] > INT32_MAX ||
                head_offsets[h] + head_vocab_sizes[h] > INT32_MAX) {
                throw std::runtime_error(format("PLE head %u range does not fit the int32 row index", h));
            }
            hparams.ple_head_offsets[h]     = (uint32_t) head_offsets[h];
            hparams.ple_head_vocab_sizes[h] = (uint32_t) head_vocab_sizes[h];
        }

        // each head owns its own rows; overlap means corrupt metadata (e.g. values rounded to bf16 by the converter)
        for (uint32_t a = 0; a < hparams.ple_n_heads; ++a) {
            for (uint32_t b = a + 1; b < hparams.ple_n_heads; ++b) {
                if (head_offsets[a] < head_offsets[b] + head_vocab_sizes[b] &&
                    head_offsets[b] < head_offsets[a] + head_vocab_sizes[a]) {
                    throw std::runtime_error(format(
                        "PLE heads %u and %u have overlapping row ranges [%" PRIu64 ", %" PRIu64 ") and [%" PRIu64 ", %" PRIu64 "); "
                        "the PLE metadata is corrupt (integers rounded through a float type during conversion?)",
                        a, b, head_offsets[a], head_offsets[a] + head_vocab_sizes[a],
                        head_offsets[b], head_offsets[b] + head_vocab_sizes[b]));
                }
            }
        }
    }

    // linear attention everywhere except every full_attention_interval-th layer
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        qwen4exp_require_nonzero(ml, LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    // the PLE conv history is a row of the recurrent cache, which linear layers alone have
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        if (hparams.is_ple(i) && !hparams.is_recr(i)) {
            throw std::runtime_error(format("PLE layer %u is not a linear attention layer", i));
        }
    }

    switch (hparams.n_layer()) {
        case 40: type = LLM_TYPE_35B_A3B; break;
        case 48: type = LLM_TYPE_A6B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }

    // optional recurrent depth (Open-Channel v4 loop): loop.count passes over the core [loop.start, loop.end)
    // (override with --override-kv qwen4exp.loop.count=int:N, 1 = the plain model)
    hparams_file = hparams;
    n_phys       = hparams.n_layer();
    loop_passes  = 1;

    // loop files given as a separate GGUF (--loop-file / --shard) carry their settings in the small tensor
    // loop.info = [start, end, default pass count, LoopCD omega for 2 passes, 3 passes, ..., 8 passes];
    // keys in the model file and --override-kv / --loop / --loop-cd win
    float loop_info[3 + 7] = { 0.0f };
    bool  has_info = false;
    if (const auto * w = ml.get_weight(tn(LLM_TENSOR_LOOP_INFO, "weight").str().c_str())) {
        const int64_t n = ggml_nelements(w->tensor);
        if (w->tensor->type != GGML_TYPE_F32 || n < 4 || n > 10) {
            throw std::runtime_error("qwen4exp loop: loop.info.weight must hold 4 to 10 F32 values");
        }
        ml.files.at(w->idx)->seek(w->offs, SEEK_SET);
        ml.files.at(w->idx)->read_raw(loop_info, n*sizeof(float));
        loop_start  = (uint32_t) loop_info[0];
        loop_end    = (uint32_t) loop_info[1];
        loop_passes = (uint32_t) loop_info[2];
        has_info    = n == 10;
    }

    ml.get_key(LLM_KV_LOOP_COUNT,    loop_passes,   false);
    ml.get_key(LLM_KV_LOOP_START,    loop_start,    false);
    ml.get_key(LLM_KV_LOOP_END,      loop_end,      false);
    // LoopCD default per pass count (the publisher's settings: 0.20 at 2 passes, 0.15 at 3), else the key
    if (has_info && loop_passes >= 2 && loop_passes <= 8) {
        loop_cd_omega = loop_info[3 + loop_passes - 2];
    }
    ml.get_key(LLM_KV_LOOP_CD_OMEGA, loop_cd_omega, false);
    if (loop_passes <= 1) {
        loop_passes = 1;
        return;
    }
    if (ml.get_weight(tn(LLM_TENSOR_LOOP_ENTRY_A, "weight", (int) loop_passes).str().c_str()) == nullptr) {
        throw std::runtime_error(format("qwen4exp loop: the file has no loop files for %u passes (run: looped-qwen4 gguf-add-loop)", loop_passes));
    }
    if (loop_start == 0 || loop_start >= loop_end || loop_end > (uint32_t) n_phys) {
        throw std::runtime_error(format("qwen4exp loop: invalid core [%u, %u) for %d layers", loop_start, loop_end, n_phys));
    }
    if (ml.load_mtp) {
        throw std::runtime_error("qwen4exp loop: MTP is not supported while looping, load without MTP or set loop.count to 1");
    }

    const uint32_t width  = loop_end - loop_start;
    const size_t   n_slot = n_phys + (size_t) (loop_passes - 1)*width;
    if (n_slot > LLAMA_MAX_LAYERS) {
        throw std::runtime_error(format("qwen4exp loop: %zu cache slots exceed the maximum of %d", n_slot, LLAMA_MAX_LAYERS));
    }
    LLAMA_LOG_WARN("%s: qwen4exp loop: %u passes over layers [%u, %u), LoopCD omega %.3f, %zu cache slots\n",
            __func__, loop_passes, loop_start, loop_end, loop_cd_omega, n_slot);
    // the MTP block (if any) stays unused, its slot indices go to the extra passes
    hparams.n_layer_nextn = 0;
    hparams.n_layer_all   = n_slot;
    for (int il = n_phys; il < (int) n_slot; ++il) {
        const int p = layer_phys(il);
        hparams.n_head_arr[il]            = hparams.n_head_arr[p];
        hparams.n_head_kv_arr[il]         = hparams.n_head_kv_arr[p];
        hparams.n_ff_arr[il]              = hparams.n_ff_arr[p];
        hparams.n_ff_exp_arr[il]          = hparams.n_ff_exp_arr[p];
        hparams.n_expert_used_arr[il]     = hparams.n_expert_used_arr[p];
        hparams.is_swa_impl[il]           = hparams.is_swa_impl[p];
        hparams.is_recr_impl[il]          = hparams.is_recr_impl[p];
        hparams.is_indexer_full_impl[il]  = hparams.is_indexer_full_impl[p];
        hparams.dsv4_compress_ratios[il]  = hparams.dsv4_compress_ratios[p];
        hparams.rope_pattern[il]          = hparams.rope_pattern[p];
        hparams.swiglu_clamp_exp[il]      = hparams.swiglu_clamp_exp[p];
        hparams.swiglu_clamp_shexp[il]    = hparams.swiglu_clamp_shexp[p];
        hparams.swiglu_clamp[il]          = hparams.swiglu_clamp[p];
        hparams.is_ple_impl.set(il, hparams.is_ple_impl.test(p));
    }
}

void llama_model_qwen4exp::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr  = hparams.hc_low_rank;

    const auto nf = nextn_flags(ml, LLM_TENSOR_HC_ATTN_NORM);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;
    const bool mtp_only  = (trunk_flags & TENSOR_NOT_REQUIRED) != 0;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // there is no output_norm: the final hyper-connection mixer carries it
    // the gammas load as [n_embd, hc] so the grouped norm multiplies them without a graph reshape
    hc_head_norm = create_tensor(tn(LLM_TENSOR_HC_HEAD_NORM, "weight"), { n_embd, hc }, trunk_flags | TENSOR_ALLOW_RESHAPE);
    hc_head_down = create_tensor(tn(LLM_TENSOR_HC_HEAD_DOWN, "weight"), { hc_dim, hc_lr }, trunk_flags);
    hc_head_up   = create_tensor(tn(LLM_TENSOR_HC_HEAD_UP,   "weight"), { hc_lr, hc_dim }, trunk_flags);

    if (has_lm_head()) {
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
        if (output == nullptr) {
            output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
        }
    }

    // flat [ple_head_dim, n_rows] gather target; n_rows is padded, so read it back.
    // The PLE layer is in the trunk, so a detached head describes no table and carries none.
    if (hparams.ple_n_heads > 0 && !mtp_only) {
        int64_t ple_rows = 0;
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            ple_rows = std::max(ple_rows, (int64_t) hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h]);
        }

        // the converter pads the table; a model synthesised from metadata has no tensor to ask
        const std::string ple_name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        if (const auto * ple_w = ml.get_weight(ple_name.c_str())) {
            if (ple_w->tensor->ne[1] < ple_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the PLE head ranges (%" PRId64 ")",
                                                ple_name.c_str(), ple_w->tensor->ne[1], ple_rows));
            }
            ple_rows = ple_w->tensor->ne[1];
        }

        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
                                           { hparams.ple_head_dim, ple_rows }, TENSOR_READ_LAZY);
        // an FP8 table keeps its checkpoint bytes, so its per-tensor scale is applied after the gather
        per_layer_tok_embd_s = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "scale"), { 1 }, TENSOR_NOT_REQUIRED);
        if (per_layer_tok_embd_s && per_layer_tok_embd_s->type != GGML_TYPE_F32) {
            throw std::runtime_error(format("%s must be F32", per_layer_tok_embd_s->name));
        }
    }


    for (int il = 0; il < n_phys + (int) hparams.n_layer_nextn; ++il) {
        auto & layer = layers[il];

        // the MTP block is structurally a trunk block: is_recr()/is_ple() are both false past
        // the trunk, so it takes the full-attention + MoE path below with no special casing
        const int flags = il < n_layer ? trunk_flags : mtp_flags;

        const int64_t n_ff_exp   = hparams.n_ff_exp(il) ? hparams.n_ff_exp(il) : n_ff / std::max<int64_t>(n_expert_used, 1);
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        // matmuls that read the same input: try the merged [a | b] weight the converter writes, else the separate ones
        auto create_merged = [&](llm_tensor t_merged, llm_tensor t_a, llm_tensor t_b, int64_t n_in, int64_t n_a, int64_t n_b,
                ggml_tensor *& merged, ggml_tensor *& a, ggml_tensor *& b) {
            if (flags & TENSOR_SKIP) {
                const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;
                create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, skip | TENSOR_SKIP_IF_VIRTUAL);
                create_tensor(tn(t_a,      "weight", il), { n_in, n_a }, skip);
                create_tensor(tn(t_b,      "weight", il), { n_in, n_b }, skip);
                return;
            }
            merged = create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!merged) {
                a = create_tensor(tn(t_a, "weight", il), { n_in, n_a }, flags);
                b = create_tensor(tn(t_b, "weight", il), { n_in, n_b }, flags);
            }
        };

        // two HC modules per layer: before the token mixer, before the MoE
        layer.hc_attn_norm   = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_attn_up     = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,     "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_ATTN_DOWN_INJECT, LLM_TENSOR_HC_ATTN_DOWN, LLM_TENSOR_HC_ATTN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_attn_down_inject, layer.hc_attn_down, layer.hc_attn_inject);
        layer.hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,    "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_ffn_up      = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,      "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_FFN_DOWN_INJECT, LLM_TENSOR_HC_FFN_DOWN, LLM_TENSOR_HC_FFN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_ffn_down_inject, layer.hc_ffn_down, layer.hc_ffn_inject);

        if (!hparams.is_recr(il)) {
            // full attention: wq holds [q|gate] interleaved per head
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);

            const int64_t idx_dim = hparams.indexer_head_size;
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * idx_dim }, flags);
            layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, flags);
            layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), { idx_dim }, flags);
            layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), { idx_dim }, flags);
        } else {
            create_merged(LLM_TENSOR_ATTN_QKV_GATE, LLM_TENSOR_ATTN_QKV, LLM_TENSOR_ATTN_GATE, n_embd, key_dim * 2 + value_dim, value_dim,
                    layer.wqkv_z, layer.wqkv, layer.wqkv_gate);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { hparams.ssm_dt_rank }, flags);
            create_merged(LLM_TENSOR_SSM_BETA_ALPHA_CAT, LLM_TENSOR_SSM_BETA, LLM_TENSOR_SSM_ALPHA, n_embd, n_v_heads, n_v_heads,
                    layer.ssm_beta_alpha_cat, layer.ssm_beta, layer.ssm_alpha);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, flags);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, n_embd }, flags);
        }

        if (hparams.is_ple(il)) {
            layer.ple_key        = create_tensor(tn(LLM_TENSOR_PLE_KEY,        "weight", il), { n_embd, hc_dim }, flags);
            layer.ple_value      = create_tensor(tn(LLM_TENSOR_PLE_VALUE,      "weight", il), { n_embd, n_embd }, flags);
            layer.ple_norm_key   = create_tensor(tn(LLM_TENSOR_PLE_NORM_KEY,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_query = create_tensor(tn(LLM_TENSOR_PLE_NORM_QUERY, "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_conv  = create_tensor(tn(LLM_TENSOR_PLE_NORM_CONV,  "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_conv1d     = create_tensor(tn(LLM_TENSOR_PLE_CONV1D,     "weight", il), { hparams.ple_conv_kernel, 1, hc_dim }, flags | TENSOR_ALLOW_RESHAPE);
        }

        if (n_expert == 0) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), { hparams.n_ff(il), n_embd }, flags);
            return;
        }

        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);

        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
        create_tensor_gate_up_shexp(layer, il, n_embd, n_ff_shexp, flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);

        if (il < n_layer) {
            continue;
        }

        // NextN/MTP head. enorm/hnorm gate the two inputs; eh_proj is the checkpoint's
        // fc_embedding and fc_hidden fused side by side, so one matmul over
        // concat(e, h) computes fc_embedding@e + fc_hidden@h.
        layer.nextn.enorm   = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,   "weight", il), { n_embd }, flags);
        layer.nextn.hnorm   = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,   "weight", il), { hc_dim }, flags);
        layer.nextn.eh_proj = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ, "weight", il), { 2 * n_embd, n_embd }, flags);

        // the head's own output mixer, mirroring the trunk's hc_head_*: it collapses the
        // hc streams and stands in for the output norm, of which qwen4exp has none.
        // it is unindexed in the checkpoint (mtp.hyper_connection_mixer.*), so a detached-head
        // export -- which has no trunk mixer to collide with -- writes it to the model-level
        // hc_head_* names instead. accept either spelling.
        layer.nextn.hc_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_NORM, "weight", il), { n_embd, hc }, flags | TENSOR_NOT_REQUIRED | TENSOR_ALLOW_RESHAPE);
        layer.nextn.hc_head_down = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_DOWN, "weight", il), { hc_dim, hc_lr }, flags | TENSOR_NOT_REQUIRED);
        layer.nextn.hc_head_up   = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_UP,   "weight", il), { hc_lr, hc_dim }, flags | TENSOR_NOT_REQUIRED);

        // eh_proj is required whenever the head is loaded at all, so it tells the two apart
        if (layer.nextn.eh_proj && !layer.nextn.hc_head_norm) {
            if (!hc_head_norm) {
                throw std::runtime_error(format("qwen4exp MTP head %d has no output mixer: "
                        "neither blk.%d.nextn.hc_head_norm nor output_hc_norm is present", il, il));
            }
            layer.nextn.hc_head_norm = hc_head_norm;
            layer.nextn.hc_head_down = hc_head_down;
            layer.nextn.hc_head_up   = hc_head_up;
        }

        // qwen4exp sets mtp_use_dedicated_embeddings=false, so these are absent and the
        // head falls back to the trunk's embedding table and LM head
        layer.nextn.embed_tokens     = create_tensor(tn(LLM_TENSOR_NEXTN_EMBED_TOKENS,     "weight", il), { n_embd, n_vocab }, flags | TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_head = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", il), { n_embd, n_vocab }, flags | TENSOR_NOT_REQUIRED);
    }

    load_phys_tensors(ml);
}

void llama_model_qwen4exp::load_phys_tensors(llama_model_loader & ml) {
    // the physical layers load with the file's layout, the extra cache slots get no tensors of their own
    const llama_hparams looped = hparams;
    hparams = hparams_file;
    hparams = looped;

    const int64_t n_embd = hparams.n_embd;
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;

    auto file_ne = [&](const std::string & name, int dim) -> int64_t {
        const auto * w = ml.get_weight(name.c_str());
        return w ? w->tensor->ne[dim] : 0;
    };

    if (ml.get_weight(tn(LLM_TENSOR_LOOP_INFO, "weight").str().c_str())) {
        // read at load time from the file (see load_arch_hparams), not used by the graph
        create_tensor(tn(LLM_TENSOR_LOOP_INFO, "weight"),
                { ml.get_weight(tn(LLM_TENSOR_LOOP_INFO, "weight").str().c_str())->tensor->ne[0] }, TENSOR_NOT_REQUIRED | TENSOR_SKIP);
    }
    // a file can hold loop files for several pass counts, only the selected one is used
    for (int T = 2; T <= 8; ++T) {
        const std::string name_a = tn(LLM_TENSOR_LOOP_ENTRY_A, "weight", T).str();
        if (!ml.get_weight(name_a.c_str())) {
            continue;
        }
        const bool use   = (uint32_t) T == loop_passes;
        const int  flags = use ? 0 : (TENSOR_NOT_REQUIRED | TENSOR_SKIP);
        const int64_t rank = file_ne(name_a, 1);
        auto * norm_s = create_tensor(tn(LLM_TENSOR_LOOP_ENTRY_NORM_S, "weight", T), { n_embd, hc }, flags);
        auto * norm_a = create_tensor(tn(LLM_TENSOR_LOOP_ENTRY_NORM_A, "weight", T), { n_embd, hc }, flags);
        auto * ent_a  = create_tensor(tn(LLM_TENSOR_LOOP_ENTRY_A,      "weight", T), { 2*hc_dim, rank }, flags);
        auto * ent_b  = create_tensor(tn(LLM_TENSOR_LOOP_ENTRY_B,      "weight", T), { rank, hc_dim }, flags);
        auto * gs     = create_tensor(tn(LLM_TENSOR_LOOP_ENTRY_GS,     "weight", T), { n_embd, hc, T - 1 }, flags);
        auto * gm     = create_tensor(tn(LLM_TENSOR_LOOP_ENTRY_GM,     "weight", T), { n_embd, hc, T - 1 }, flags);
        std::vector<loop_mixer> mixers;
        for (int il = 0; il < n_phys; ++il) {
            const std::string name_m = tn(LLM_TENSOR_LOOP_MIX_A, "weight", il, T).str();
            if (!ml.get_weight(name_m.c_str())) {
                continue;
            }
            if (use && (il < (int) loop_start || il >= (int) loop_end)) {
                throw std::runtime_error(format("qwen4exp loop: mixer at layer %d is outside the core", il));
            }
            const int64_t mrank = file_ne(name_m, 1);
            loop_mixer mx;
            mx.il    = il;
            mx.norm  = create_tensor(tn(LLM_TENSOR_LOOP_MIX_NORM,  "weight", il, T), { n_embd, hc }, flags);
            mx.mix_a = create_tensor(tn(LLM_TENSOR_LOOP_MIX_A,     "weight", il, T), { hc_dim, mrank }, flags);
            mx.mix_b = create_tensor(tn(LLM_TENSOR_LOOP_MIX_B,     "weight", il, T), { mrank, hc_dim }, flags);
            mx.gamma = create_tensor(tn(LLM_TENSOR_LOOP_MIX_GAMMA, "weight", il, T), { n_embd, hc, T - 1 }, flags);
            mx.opd   = create_tensor(tn(LLM_TENSOR_LOOP_MIX_OPD,   "weight", il, T), { n_embd, hc, T - 1 }, flags);
            mixers.push_back(mx);
        }
        if (use) {
            loop_norm_s  = norm_s;
            loop_norm_a  = norm_a;
            loop_entry_a = ent_a;
            loop_entry_b = ent_b;
            loop_gs      = gs;
            loop_gm      = gm;
            loop_mixers  = std::move(mixers);
        }
    }
}

void llama_model_qwen4exp::post_arch_tensors(llama_model_loader &) {
    if (loop_passes <= 1) {
        return;
    }
    // share the physical weights, each cache slot keeps its own KV, indexer and recurrent state
    for (int il = n_phys; il < (int) hparams.n_layer_all; ++il) {
        layers[il] = layers[layer_phys(il)];
    }
}

llama_model::memory_layers llama_model_qwen4exp::get_memory_layers(const llama_memory_params & params, const llama_cparams &) const {
    memory_layers res = get_memory_layers_trunk();

    if (hparams.indexer_head_size > 0) {
        // QSA runs on the dense-attention layers only
        res.idx = [this](uint32_t il) { return il < hparams.n_layer() && !hparams.is_recr(il); };
    }

    // the MTP draft context holds the MTP block alone: its attention and indexer, no recurrent layer
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        res.attn = [this](uint32_t il) { return il >= hparams.n_layer(); };
        res.recr = [](uint32_t)        { return false; };
        if (res.idx) {
            res.idx = [this](uint32_t il) { return il >= hparams.n_layer(); };
        }
    }

    // a null idx filter means the GGUF has no indexer tensors
    res.use_idx = true;

    return res;
}

std::unique_ptr<llm_graph_context> llama_model_qwen4exp::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        GGML_ASSERT(loop_passes <= 1 && "qwen4exp: MTP is not supported while looping");
        return std::make_unique<graph_mtp>(params);
    }
    if (loop_passes > 1) {
        return std::make_unique<graph_loop>(params);
    }
    return std::make_unique<graph>(params);
}

// DFlash drafters read the layer inputs as [n_embd, T] rows, so collapse the streams
static ggml_tensor * hc_stream_mean(ggml_context * ctx, ggml_tensor * x) {
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];

    ggml_tensor * acc = ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], s*x->nb[1]));
    }

    return ggml_scale(ctx, acc, 1.0f / (float) hc);
}

// Hyper-connections keep hc parallel residual streams [n_embd, hc, T] in place of layer norms.
// build_hc_mix returns the mixed [n_embd, T] stream and the [hc, T] injection logits.
llama_model_qwen4exp::graph::hc_mix
llama_model_qwen4exp::graph::build_hc_mix(
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor *  w_down_inject,
        ggml_tensor *  w_down_inject_s,
        int            il) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    // grouped RMSNorm: reduce over one stream, then scale all streams with the [n_embd, hc] gamma
    // the converter folded each gamma to (1 + w)
    ggml_tensor * xn = ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps);
    // "norm" keeps the first op of the layer on the layer's device, so only the residual crosses a device boundary
    cb(xn, "norm", il);
    xn = ggml_mul(ctx0, xn, w_norm);
    xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    cb(xn, "hc_norm", il);

    ggml_tensor * lo = nullptr;
    ggml_tensor * inject = nullptr;
    if (w_down_inject) {
        const int64_t n_lo = w_down_inject->ne[1] - hc;
        ggml_tensor * lo_inject = build_lora_mm(w_down_inject, xn);
        lo     = ggml_view_2d(ctx0, lo_inject, n_lo, nt, lo_inject->nb[1], 0);
        inject = ggml_view_2d(ctx0, lo_inject, hc, nt, lo_inject->nb[1], ggml_row_size(lo_inject->type, n_lo));
        if (!ggml_is_contiguous(lo)) {
            lo     = ggml_cont(ctx0, lo);
            inject = ggml_cont(ctx0, inject);
        }
        cb(inject, "hc_inject", il);
    } else {
        lo = build_lora_mm(w_down, xn);
    }
    lo = ggml_silu(ctx0, ggml_scale(ctx0, lo, 1.0f / (float) hc));
    ggml_tensor * gate = build_lora_mm(w_up, lo);
    cb(gate, "hc_gate", il);

    ggml_tensor * mixed = nullptr;
    if (cparams.fused_dsv4_hc_pre && il >= 0) {
        // sigmoid gate and mean over the streams in one op
        mixed = ggml_dsv4_hc_pre_gated(ctx0,
                ggml_reshape_3d(ctx0, xn,   n_embd, hc, nt),
                ggml_reshape_3d(ctx0, gate, n_embd, hc, nt), 1.0f / (float) hc);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, mixed, il});
    } else {
        ggml_tensor * gated = ggml_mul(ctx0, xn, ggml_sigmoid(ctx0, gate));
        gated = ggml_reshape_3d(ctx0, gated, n_embd, hc, nt);

        // collapse the streams by their mean
        mixed = ggml_view_2d(ctx0, gated, n_embd, nt,
                ggml_row_size(gated->type, n_embd) * hc, 0);
        mixed = ggml_cont(ctx0, mixed);
        for (int64_t c = 1; c < hc; ++c) {
            ggml_tensor * s = ggml_view_2d(ctx0, gated, n_embd, nt,
                    ggml_row_size(gated->type, n_embd) * hc,
                    ggml_row_size(gated->type, n_embd) * c);
            mixed = ggml_add(ctx0, mixed, s);
        }
        mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);
    }
    cb(mixed, "hc_mixed", il);

    if (!w_down_inject && w_inject) {
        inject = build_lora_mm(w_inject, xn);
        cb(inject, "hc_inject", il);
    }

    return { mixed, inject };
}

ggml_tensor * llama_model_qwen4exp::graph::build_hc_combine(
        ggml_tensor * residual,
        ggml_tensor * block_out,
        ggml_tensor * inject,
        int           il) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];

    // Fold 2*sigmoid(inject/hc) into the identity HC-post kernel. At tg1 this
    // otherwise launches three kernels to transform only hc=4 floats per mixer.
    static const bool fuse_post_gate = [] {
        const char * e = std::getenv("QWEN4EXP_HC_POST_GATE_FUSE");
        return e == nullptr || std::atoi(e) != 0;
    }();

    ggml_tensor * cur = nullptr;
    if (cparams.fused_dsv4_hc_post && il >= 0 && fuse_post_gate) {
        cur = ggml_dsv4_hc_post_gated(ctx0, block_out, residual, inject, 1.0f / (float) hc);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, cur, il});
    } else {
        // Reference/#28901 path. Keeping this intact gives a same-binary A/B with
        // QWEN4EXP_HC_POST_GATE_FUSE=0 when the ordinary identity post is supported.
        ggml_tensor * w = ggml_sigmoid(ctx0, ggml_scale(ctx0, inject, 1.0f / (float) hc));
        w = ggml_scale(ctx0, w, 2.0f);

        if (cparams.fused_dsv4_hc_post && il >= 0) {
            cur = ggml_dsv4_hc_post(ctx0, block_out, residual, w, nullptr);
            res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, cur, il});
        } else {
            w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

            ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);
            b = ggml_repeat_4d(ctx0, b, n_embd, hc, nt, 1);

            cur = ggml_add(ctx0, residual, ggml_mul(ctx0, b, w));
        }
    }
    cb(cur, "hc_combine", il);

    return cur;
}

llama_model_qwen4exp::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const int64_t hc = hparams.dsv4_hc_mult;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    // QSA reads the KQ mask of the whole cache
    auto * inp = build_inp_mem_hybrid(false);
    if (inp->get_attn() != nullptr && inp->get_attn()->self_attn_mask.raw != nullptr) {
        // Schedule any incremental GPU kq_mask update ahead of layer 0 QSA so it does not
        // split the first QSA gather-refine subgraph and block kernel fusion.
        ggml_build_forward_expand(gf, inp->get_attn()->self_attn_mask.raw);
    }

    // qwen4exp always builds llama_memory_hybrid_idx, so this downcast is safe
    // the indexer cache inside it is absent when the GGUF has no indexer tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);

    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    ggml_tensor * ple_emb = nullptr;
    if (hparams.ple_n_heads > 0) {
        ple_emb = build_inp_ple(mctx_hyb);
        // make sure ple_emb and build_inp_embd are in the same graph split
        ggml_build_forward_expand(gf, ple_emb);
    }

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);
    ggml_build_forward_expand(gf, inpL);


    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // the wide residual starts as hc identical copies of the embedding
    ggml_tensor * res_hc = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(res_hc, "hc_init", -1);
    // make sure hc_init is in the same graph split as the first layer (-sm tensor)
    ggml_build_forward_expand(gf, res_hc);

    for (int il = 0; il < n_layer; ++il) {
        const bool tap_layer_inp = (size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il];

        if (tap_layer_inp && !cparams.embeddings_layer_inp_attn) {
            res->t_layer_inp[il] = hc_stream_mean(ctx0, res_hc);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        if (hparams.is_ple(il)) {
            res_hc = build_ple(inp->get_recr(), ple_emb, res_hc, il);
        }

        hc_mix attn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_attn_norm,
                model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,
                model.layers[il].hc_attn_inject,
                model.layers[il].hc_attn_down_inject,
                model.layers[il].hc_attn_down_inject_s,
                il);
        ggml_tensor * cur = attn_mix.cur;

        if (tap_layer_inp && cparams.embeddings_layer_inp_attn) {
            res->t_layer_inp[il] = cur;
            cb(res->t_layer_inp[il], "layer_inp", il);
        }

        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), mctx_hyb, cur, inp_pos, sections, il);
        }

        if (il == n_layer - 1 && crop_before_nextn(inp_out_ids)) {
            // everything below is per token, so drop the rows that produce no output
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            attn_mix.inject = ggml_get_rows(ctx0, attn_mix.inject, inp_out_ids);

            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        }

        res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

        hc_mix ffn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_ffn_norm,
                model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,
                model.layers[il].hc_ffn_inject,
                model.layers[il].hc_ffn_down_inject,
                model.layers[il].hc_ffn_down_inject_s,
                il);
        cur = ffn_mix.cur;

        cur = build_layer_ffn(cur, il);
        cb(cur, "ffn_out", il);

        res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);

        res_hc = build_cvec(res_hc, il);
        cb(res_hc, "l_last", il);
    }

    // Export the compute tensor so hidden-state readback retains its backend assignment.
    if (cparams.embeddings_nextn) {
        cb(res_hc, "h_nextn", -1);
        res->t_h_nextn = res_hc;
    }

    if (crop_after_nextn(inp_out_ids)) {
        res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    // the final mixer is the output norm: there is no separate one
    hc_mix head_mix = build_hc_mix(res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, nullptr, -1);
    ggml_tensor * cur = head_mix.cur;

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

// LLM_GRAPH_TYPE_DECODER_MTP draft head for qwen4exp.
//
// The head folds the next token's embedding into the trunk's wide hyper-connection residual,
// runs one trunk-style block over it, and collapses the result with its own mixer before
// reusing the trunk's LM head. The wide post-block residual is exported as t_h_nextn so the
// speculative driver can feed it straight back in for the next draft step.
//
// Dense attention remains the default; LLAMA_QWEN4EXP_MTP_QSA opts into the
// trunk's block indexer and sparse selection for long-context draft attention.
llama_model_qwen4exp::graph_mtp::graph_mtp(const llm_graph_params & params) :
    graph(params, no_build{}) {
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "qwen4exp MTP has a single block");
    ASSERT_EMBD_OR_TOKEN(ubatch);

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    GGML_ASSERT(hparams.n_embd_nextn() == (uint32_t) hc_dim && "QWEN4EXP MTP hidden width mismatch");

    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj     && "MTP block missing nextn.eh_proj");
    GGML_ASSERT(layer.nextn.enorm       && "MTP block missing nextn.enorm");
    GGML_ASSERT(layer.nextn.hnorm       && "MTP block missing nextn.hnorm");
    // resolved at load time to either blk.%d.nextn.hc_head_* or the model-level hc_head_*
    GGML_ASSERT(layer.nextn.hc_head_norm && "MTP block missing its output mixer");

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd_nextn());

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd_nextn());

    ggml_tensor * tok_embd;
    if (ubatch.token) {
        ggml_tensor * tok_embd_w = layer.nextn.embed_tokens ? layer.nextn.embed_tokens : model.tok_embd;
        tok_embd = ggml_get_rows(ctx0, tok_embd_w, inp->tokens);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    ggml_tensor * h_state = ggml_reshape_3d(ctx0, inp->h, n_embd, hc, n_tokens);
    cb(h_state, "mtp_h_state", il);

    res->add_input(std::move(inp));

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const auto * mctx_hyb = cparams.mtp_qsa ?
        static_cast<const llama_memory_hybrid_idx_context *>(mctx) : nullptr;

    auto * inp_attn = build_attn_inp_kv(mctx_hyb ? mctx_hyb->get_attn() : nullptr);

    // grouped RMSNorm over the wide stream: normalise each hc stream, then scale the flattened
    // [hc_dim] vector with the head's gamma, exactly as build_hc_mix does
    ggml_tensor * h_norm = ggml_rms_norm(ctx0, h_state, hparams.f_norm_rms_eps);
    h_norm = ggml_reshape_2d(ctx0, h_norm, hc_dim, n_tokens);
    h_norm = ggml_mul(ctx0, h_norm, layer.nextn.hnorm);
    h_norm = ggml_reshape_3d(ctx0, h_norm, n_embd, hc, n_tokens);
    cb(h_norm, "mtp_hnorm", il);

    // the token embedding is shared across the streams, so broadcast it to hc copies
    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    e_norm = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(e_norm, "mtp_enorm", il);

    // one matmul over all hc*n_tokens rows: a 3D input runs as n_tokens matmuls of hc columns each
    ggml_tensor * eh_in = ggml_concat(ctx0, e_norm, h_norm, /*dim=*/ 0); // [2*n_embd, hc, n_tokens]
    cb(eh_in, "mtp_concat", il);

    ggml_tensor * res_hc = build_lora_mm(layer.nextn.eh_proj, ggml_reshape_2d(ctx0, eh_in, 2*n_embd, hc*n_tokens));
    res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, n_tokens);
    cb(res_hc, "mtp_eh_proj", il);

    hc_mix attn_mix = build_hc_mix(res_hc,
            layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up, layer.hc_attn_inject,
            layer.hc_attn_down_inject, layer.hc_attn_down_inject_s, il);
    ggml_tensor * cur = attn_mix.cur;
    cb(cur, "mtp_hc_attn_pre", il);

    cur = build_layer_attn(inp_attn, mctx_hyb, cur, inp_pos, sections, il);
    cb(cur, "mtp_attn_out", il);

    if (crop_before_nextn(inp_out_ids)) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
        attn_mix.inject = ggml_get_rows(ctx0, attn_mix.inject, inp_out_ids);

        res_hc = ggml_reshape_2d(ctx0, res_hc, hc_dim, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }
    res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);
    cb(res_hc, "mtp_hc_attn_post", il);

    // ---- MoE, identical to the trunk's build_layer_ffn ----
    hc_mix ffn_mix = build_hc_mix(res_hc,
            layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up, layer.hc_ffn_inject,
            layer.hc_ffn_down_inject, layer.hc_ffn_down_inject_s, il);
    cur = ffn_mix.cur;
    cb(cur, "mtp_hc_ffn_pre", il);

    cur = build_layer_ffn(cur, il);
    cb(cur, "mtp_ffn_out", il);

    res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);
    cb(res_hc, "mtp_hc_ffn_post", il);

    // The next draft step re-enters here, so export the wide stream before it is collapsed.
    // As in the trunk, export the combine result rather than a reshape view of it.
    cb(res_hc, "h_nextn", -1);
    res->t_h_nextn = res_hc;

    if (crop_after_nextn(inp_out_ids)) {
        res_hc = ggml_reshape_2d(ctx0, res_hc, hc_dim, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    // the head's own mixer collapses the streams and doubles as the output norm
    hc_mix head_mix = build_hc_mix(res_hc,
            layer.nextn.hc_head_norm, layer.nextn.hc_head_down, layer.nextn.hc_head_up,
            nullptr, nullptr, nullptr, -1);
    cur = head_mix.cur;
    cb(cur, "mtp_hc_head", -1);

    res->t_embd = cur;

    ggml_tensor * head_w = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model.output;
    cur = build_lora_mm(head_w, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_qkvz(
                ggml_tensor * input,
                    int64_t   n_seq_tokens,
                    int64_t   n_seqs,
                        int   il) {
    if (model.layers[il].wqkv_z) {
        ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv_z, input);
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;
        ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs,
                qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs,
                qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        cb(z, "z", il);
        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen4exp::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    // Keep the independent gate producer before the contiguous normalization tail.
    ggml_build_forward_expand(gf, gate);
    // the one numerical difference from Qwen3.5's GDN: sigmoid output gate, not silu
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated = ggml_sigmoid(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated);
}

static bool qwen4exp_qsa_select(int64_t n_kv, uint32_t top_k, uint32_t ratio) {
    return n_kv > (int64_t) top_k + ratio - 1 && n_kv >= 2*(int64_t) top_k;
}

// Compact QSA inputs shared by layers with the same compression ratio.
class llama_model_qwen4exp::llm_graph_input_qsa : public llm_graph_input_i {
public:
    llm_graph_input_qsa(const llama_memory_hybrid_idx_context * mctx, uint32_t ratio, uint32_t top_k,
            bool qsa_select, bool blk_bias, bool compact_select) :
        mctx(mctx), ratio(ratio), top_k(top_k), qsa_select(qsa_select), blk_bias(blk_bias), compact_select(compact_select) {}
    virtual ~llm_graph_input_qsa() = default;

    void set_input(const llama_ubatch * ubatch) override {
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
        if (!qsa_select) {
            // Dense batches keep raw keys only; rebuild derived keys when selection resumes.
            mctx->reset_qsa(ratio);
            return;
        }
        mctx->set_input_qsa(
                cell_blk,
                meta_cells ? nullptr : block_cells,
                meta_cells ? nullptr : block_cell_bias,
                bias,
                meta_cells ? nullptr : block_key_cells,
                update_cells, update_pos, update_idxs, ubatch, ratio, blk_bias,
                meta_cells, meta_cell_bias, meta_key_cells, meta_idxs,
                meta_base_bias, blk_bounds);
    }


    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }

        const int64_t n_kv     = idx->get_n_kv();
        const int64_t n_stream = mctx->get_n_stream();
        const int64_t n_blocks = (n_kv + ratio - 1)/ratio;

        if (qsa_select != qwen4exp_qsa_select(n_kv, top_k, ratio) ||
                k_idxs->ne[0] != params.ubatch.n_tokens || params.ubatch.n_tokens % n_stream != 0) {
            return false;
        }
        if (!qsa_select) {
            return true;
        }

        const int64_t n_updates = mctx->get_qsa_update_capacity(params.ubatch, ratio, n_blocks);
        bool res = true;

        res &= params.ubatch.n_tokens % n_stream == 0;

        res &= k_idxs->ne[0]    == params.ubatch.n_tokens;
        if (compact_select) {
            res &= params.ubatch.n_seqs_unq == 1;
            res &= cell_blk == nullptr;
            res &= block_cells != nullptr && block_cell_bias != nullptr;
            res &= block_cells->ne[0] == (int64_t) ratio;
            res &= block_cells->ne[1] == n_blocks;
            res &= block_cells->ne[2] == n_stream;
            res &= ggml_are_same_shape(block_cells, block_cell_bias);
        } else {
            res &= block_cells == nullptr && block_cell_bias == nullptr;
            res &= cell_blk != nullptr;
            res &= cell_blk->ne[0] == n_kv;
            res &= cell_blk->ne[1] == n_stream;
        }
        if (blk_bounds != nullptr) {
            res &= !mctx->qsa_has_2d_pos(params.ubatch);
            res &= bias == nullptr && base_blk_bias != nullptr;
            res &= base_blk_bias->ne[0] == n_blocks;
            res &= blk_bounds->ne[0] == 2;
            res &= blk_bounds->ne[1] == params.ubatch.n_tokens/n_stream;
            res &= blk_bounds->ne[2] == n_stream;
        } else {
            res &= bias != nullptr && blk_bounds == nullptr;
            res &= bias->ne[0]      == (blk_bias ? n_blocks : n_kv);
            res &= bias->ne[1]      == params.ubatch.n_tokens/n_stream;
        }

        res &= block_key_cells->ne[0] == n_blocks;
        res &= block_key_cells->ne[1] == n_stream;
        res &= update_cells->ne[0] == (int64_t) ratio;
        res &= update_cells->ne[1] == n_updates;
        res &= update_pos->ne[0] == 4*n_updates;
        res &= update_idxs->ne[0] == n_updates;
        res &= mctx->can_reuse_qsa_meta(meta_cells, params.ubatch, ratio, n_blocks);


        return res;
    }

    // per stream: a cell index names a different token in each stream
    ggml_tensor * k_idxs    = nullptr;   // I32 [n_tokens]
    ggml_tensor * cell_blk  = nullptr;   // I32 [n_kv, n_stream]
    ggml_tensor * block_cells     = nullptr;   // I32 [ratio, n_blocks, 1], compact decode only
    ggml_tensor * block_cell_bias = nullptr;   // F32 same shape, -inf for unfilled tail slots
    ggml_tensor * bias            = nullptr;   // F32 [n_blocks or n_kv, n_tokens/n_stream, n_stream]
    ggml_tensor * base_blk_bias   = nullptr;   // F32 [n_blocks, 1], per-block static bias (-inf/0)
    ggml_tensor * blk_bounds      = nullptr;   // I32 [2, n_tokens/n_stream, n_stream], (n_base, n_tail)
    ggml_tensor * block_key_cells = nullptr;   // I32 [n_blocks, n_stream], slots in compact QSA block cache
    ggml_tensor * update_cells    = nullptr;   // I32 [ratio, n_updates], global rows in indexer K
    ggml_tensor * update_pos      = nullptr;   // I32 [4*n_updates]
    ggml_tensor * update_idxs     = nullptr;   // I64 [n_updates], slots in compact QSA block cache
    ggml_tensor * meta_cells      = nullptr;   // I32 [ratio, n_meta_updates], incremental GPU meta rows
    ggml_tensor * meta_cell_bias  = nullptr;   // F32 [ratio, n_meta_updates]
    ggml_tensor * meta_key_cells  = nullptr;   // I32 [1, n_meta_updates]
    ggml_tensor * meta_base_bias  = nullptr;   // F32 [1, n_meta_updates]
    ggml_tensor * meta_idxs       = nullptr;   // I32 [n_meta_updates]

    const llama_memory_hybrid_idx_context * mctx;
    const uint32_t ratio;
    const uint32_t top_k;
    const bool qsa_select;

    // the per-cell half of the bias is the attention mask, so only the per-block half is uploaded
    const bool blk_bias;
    const bool compact_select;
};




// QSA attends to the top blocks of compress_ratio cells plus the incomplete tail, like the glm5-next k-pool indexer
// a block is scored by one pooled key: the mean of its raw indexer keys, normed and rotated to its first member
// returns the selection mask over the n_kv cells, or with row lists (inp_kpool->n_group > 0) the mask of each row
// over its group's list, and sets *sel_rows to the lists
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_sel(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        ggml_tensor *                           cur,
        ggml_tensor *                           inp_pos,
        ggml_tensor *                           kq_mask,
        int *                                   sections,

        int                                     il) {
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t r = hparams.dsv4_compress_ratios[il];
    const int64_t n_kv = mctx_idx->get_n_kv();


    const int64_t n_blocks = (n_kv + r - 1)/r;

    // build_attn_qsa and the KQ mask need the tokens to divide evenly across the streams
    const int64_t n_stream = mctx_hyb->get_n_stream();
    GGML_ASSERT(n_tokens % n_stream == 0);
    const int64_t n_tps = n_tokens/n_stream;

    // only the "which block is visible" half of the bias varies per block
    // the rest is the visible/not test the attention mask already carries, so upload the per-block half only: 1/ratio of the cells
    // alibi writes distances instead of a mask and non-causal keeps future cells, so both opt out
    // the mask also holds an mrope rule for the query's own position, but only 2d image positions can differ there
    const bool compact_mask = kq_mask != nullptr && kq_mask->type == GGML_TYPE_I32;
    const bool blk_bias = kq_mask != nullptr &&
        (compact_mask || (kq_mask->ne[0] == n_kv && kq_mask->ne[1] == n_tps && kq_mask->ne[3] == n_stream)) &&
        cparams.causal_attn && !hparams.use_alibi;

    // Keep the legacy fixed cell width, but only materialize the full cell surface
    // when the compact block-first selection would not be worthwhile.
    const int64_t width = std::min<int64_t>(n_kv, (int64_t) hparams.indexer_top_k + r - 1);
    const int64_t n_block_top = std::min<int64_t>(n_blocks, (width + r - 1)/r + 1);
    const bool qsa_select = qwen4exp_qsa_select(n_kv, hparams.indexer_top_k, r);
    const int64_t n_updates = qsa_select ? mctx_hyb->get_qsa_update_capacity(ubatch, r, n_blocks) : 0;
    const bool compact_select = blk_bias && n_stream == 1 && ubatch.n_seqs_unq == 1 && cparams.flash_attn &&
        qsa_select && (compact_mask || n_block_top < n_blocks);

    // nothing above depends on the layer, so the layers sharing a ratio share one input set
    llm_graph_input_qsa * inp = nullptr;

    const auto it = qsa_inps.find((uint32_t) r);
    if (it != qsa_inps.end()) {
        inp = it->second;
    } else {
        auto qsa = std::make_unique<llm_graph_input_qsa>(mctx_hyb, (uint32_t) r, hparams.indexer_top_k,
                qsa_select, blk_bias, compact_select);

        qsa->k_idxs    = mctx_idx->build_input_k_idxs(ctx0, ubatch);
        if (qsa_select) {
            const auto * meta_dev = compact_select ? mctx_hyb->get_qsa_meta_dev((uint32_t) r, (uint32_t) n_blocks) : nullptr;
            const int64_t n_meta_updates = meta_dev ? mctx_hyb->get_qsa_meta_update_capacity(ubatch, (uint32_t) r, (uint32_t) n_blocks) : 0;
            const bool use_fused_lid = cparams.fused_lid &&
                mctx_hyb->get_qsa_block_storage(il)->type == GGML_TYPE_F32 &&
                idx_dim == 128 && n_idx_h == 4 && n_stream == 1 && n_blocks >= 4096 && n_tps >= 128;
            const bool use_compact_bounds = compact_select && meta_dev != nullptr && n_meta_updates > 0 &&
                !mctx_hyb->qsa_has_2d_pos(ubatch) && !use_fused_lid;
            if (compact_select && meta_dev != nullptr && n_meta_updates > 0) {
                qsa->meta_cells     = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, r, n_meta_updates);
                qsa->meta_cell_bias = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, r, n_meta_updates);
                qsa->meta_key_cells = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 1, n_meta_updates);
                qsa->meta_idxs      = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_meta_updates);
                ggml_set_input(qsa->meta_cells);
                ggml_set_input(qsa->meta_cell_bias);
                ggml_set_input(qsa->meta_key_cells);
                ggml_set_input(qsa->meta_idxs);

                ggml_tensor * up_cells  = ggml_set_rows(ctx0, meta_dev->d_block_cells, qsa->meta_cells, qsa->meta_idxs);
                ggml_tensor * up_bias   = ggml_set_rows(ctx0, meta_dev->d_block_cell_bias, qsa->meta_cell_bias, qsa->meta_idxs);
                ggml_tensor * up_kcells = ggml_set_rows(ctx0, meta_dev->d_block_key_cells, qsa->meta_key_cells, qsa->meta_idxs);

                qsa->block_cells     = ggml_view_2d(ctx0, up_cells,  r, n_blocks, up_cells->nb[1],  0);
                qsa->block_cell_bias = ggml_view_2d(ctx0, up_bias,   r, n_blocks, up_bias->nb[1],   0);
                ggml_tensor * kv_kcells = ggml_view_2d(ctx0, up_kcells, 1, n_blocks, up_kcells->nb[1], 0);
                qsa->block_key_cells = ggml_reshape_2d(ctx0, kv_kcells, n_blocks, 1);

                if (use_compact_bounds) {
                    qsa->meta_base_bias = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_meta_updates);
                    ggml_set_input(qsa->meta_base_bias);
                    ggml_tensor * up_base = ggml_set_rows(ctx0, meta_dev->d_base_blk_bias, qsa->meta_base_bias, qsa->meta_idxs);
                    ggml_tensor * kv_base = ggml_view_2d(ctx0, up_base, 1, n_blocks, up_base->nb[1], 0);
                    qsa->base_blk_bias = ggml_reshape_2d(ctx0, kv_base, n_blocks, 1);
                    qsa->blk_bounds    = ggml_new_tensor_3d(ctx0, GGML_TYPE_I32, 2, n_tps, n_stream);
                    ggml_set_input(qsa->blk_bounds);
                }
            } else {
                if (compact_select) {
                    qsa->block_cells = ggml_new_tensor_3d(ctx0, GGML_TYPE_I32, r, n_blocks, n_stream);
                    qsa->block_cell_bias = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, r, n_blocks, n_stream);
                } else {
                    qsa->cell_blk = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_kv, n_stream);
                }
                qsa->block_key_cells = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_blocks, n_stream);
                if (compact_select) {
                    ggml_set_input(qsa->block_cells);
                    ggml_set_input(qsa->block_cell_bias);
                } else {
                    ggml_set_input(qsa->cell_blk);
                }
                ggml_set_input(qsa->block_key_cells);
            }
            if (qsa->blk_bounds == nullptr) {
                qsa->bias = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, blk_bias ? n_blocks : n_kv, n_tps, n_stream);
                ggml_set_input(qsa->bias);
            }
            qsa->update_cells = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, r, n_updates);
            qsa->update_pos   = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*n_updates);
            qsa->update_idxs  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_updates);
            ggml_set_input(qsa->update_cells);
            ggml_set_input(qsa->update_pos);
            ggml_set_input(qsa->update_idxs);
        }
        inp = qsa.get();
        res->add_input(std::move(qsa));
        qsa_inps.emplace((uint32_t) r, inp);
    }
    // Raw indexer keys remain in the token-sized K cache. Only blocks whose physical
    // member rows changed are pooled, normalized and rotated; their derived F32 keys
    // persist in a separate compact one-row-per-block cache.
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    cb(k_raw, "indexer_k_raw", il);
    k_raw = ggml_reshape_3d(ctx0, k_raw, idx_dim, 1, n_tokens);

    ggml_tensor * k_storage = mctx_idx->cpy_k(ctx0, k_raw, inp->k_idxs, il);
    ggml_build_forward_expand(gf, k_storage);
    if (!qsa_select) {
        return nullptr;
    }
    k_storage = ggml_reshape_2d(ctx0, k_storage, idx_dim, k_storage->ne[1]*k_storage->ne[2]);

    ggml_tensor * members = ggml_get_rows(ctx0, k_storage,
            ggml_reshape_1d(ctx0, inp->update_cells, r*n_updates));
    members = ggml_reshape_3d(ctx0, members, idx_dim, r, n_updates);

    // Add strided member views directly, preserving the summation order without
    // materializing a contiguous copy of each member before pooling.
    ggml_tensor * update_keys = nullptr;
    for (int64_t i = 0; i < r; ++i) {
        ggml_tensor * slice = ggml_view_2d(ctx0, members, idx_dim, n_updates,
                members->nb[2], i*members->nb[1]);
        update_keys = update_keys ? ggml_add(ctx0, update_keys, slice) : slice;
    }
    update_keys = ggml_scale(ctx0, update_keys, 1.0f/(float) r);
    cb(update_keys, "indexer_k_pooled_update", il);

    update_keys = ggml_reshape_3d(ctx0, update_keys, idx_dim, 1, n_updates);
    update_keys = build_norm(update_keys, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);
    update_keys = ggml_rope_multi(ctx0, update_keys, inp->update_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    cb(update_keys, "indexer_k_update", il);

    if (ggml_row_size(update_keys->type, idx_dim) == update_keys->nb[2]) {
        update_keys = ggml_reshape_2d(ctx0, update_keys, idx_dim, n_updates);
    } else {
        update_keys = ggml_cont_2d(ctx0, update_keys, idx_dim, n_updates);
    }

    ggml_tensor * k_blocks = mctx_hyb->get_qsa_block_storage(il);
    k_blocks = ggml_reshape_2d(ctx0, k_blocks, idx_dim, k_blocks->ne[1]*k_blocks->ne[2]);
    k_blocks = ggml_set_rows(ctx0, k_blocks, update_keys, inp->update_idxs);
    ggml_build_forward_expand(gf, k_blocks);


    ggml_tensor * q = build_lora_mm(model.layers[il].index_q_proj, cur);
    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);
    q = build_norm(q, model.layers[il].index_q_norm, nullptr, LLM_NORM_RMS, il);
    q = build_rope(q, inp_pos, il);
    cb(q, "indexer_q", il);

    // rectify each head dot product before the sum, as in the DeepSeek lightning indexer
    ggml_tensor * score = nullptr;

    // Keep indexed scoring for decode and small batches. Large batches amortize
    // the pooled-key gather and benefit from lightning's key reuse across queries.
    if (blk_bias && q->type == GGML_TYPE_F32) {
        ggml_tensor * q_score = ggml_reshape_4d(ctx0, ggml_is_contiguous(q) ? q : ggml_cont(ctx0, q),
                idx_dim, n_idx_h, n_tps, n_stream);
        if (cparams.fused_lid && inp->bias != nullptr && k_blocks->type == GGML_TYPE_F32 &&
                idx_dim == 128 && n_idx_h == 4 &&
                n_stream == 1 && n_blocks >= 4096 && n_tps >= 128) {
            ggml_tensor * pooled = ggml_get_rows(ctx0, k_blocks,
                    ggml_reshape_1d(ctx0, inp->block_key_cells, n_blocks));
            pooled = ggml_reshape_4d(ctx0, pooled, idx_dim, 1, n_blocks, n_stream);
            cb(pooled, "indexer_k", il);

            ggml_tensor * weights = ggml_fill(ctx0,
                    ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, n_idx_h, n_tps, 1, n_stream), 1.0f);
            // Visibility is applied by the F32 bias below. Broadcast one zero
            // row instead of retaining a context-by-batch mask for every layer.
            ggml_tensor * mask = ggml_fill(ctx0,
                    ggml_new_tensor_1d(ctx0, GGML_TYPE_F16, n_blocks), 0.0f);
            // The view constructor checks the dense size before setting strides,
            // so expand the query dimension only after creating the zero-stride view.
            mask = ggml_view_4d(ctx0, mask, n_blocks, 1, 1, n_stream, 0, 0, 0, 0);
            mask->ne[1] = n_tps;
            score = ggml_lightning_indexer(ctx0, q_score, pooled, weights, mask);
            res->add_fused_node({LLM_FUSED_OP_LIGHTNING_INDEXER, score, il});

            // Tail-forcing bias is finite 1e9: casting it to F16 would make
            // +inf, which becomes NaN when an invisible candidate adds -inf.
            score = ggml_add(ctx0,
                    ggml_are_same_shape(score, inp->bias) ? score : ggml_reshape_3d(ctx0, score, n_blocks, n_tps, n_stream),
                    inp->bias);
        } else if (inp->blk_bounds != nullptr) {
            score = ggml_qsa_block_score_compact(ctx0, q_score, k_blocks,
                    inp->block_key_cells, inp->base_blk_bias, inp->blk_bounds, 1.0f);
        } else {
            score = ggml_qsa_block_score(ctx0, q_score, k_blocks,
                    inp->block_key_cells, inp->bias, 1.0f);
        }
        cb(score, "indexer_score", il);
    } else {
        ggml_tensor * pooled = ggml_get_rows(ctx0, k_blocks,
                ggml_reshape_1d(ctx0, inp->block_key_cells, n_blocks*n_stream));
        pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, n_blocks, n_stream);
        cb(pooled, "indexer_k", il);


        // mul_mat matches ne[2], so the queries of stream s only meet the blocks of stream s
        score = ggml_mul_mat(ctx0, pooled,
                ggml_reshape_3d(ctx0, ggml_is_contiguous(q) ? q : ggml_cont(ctx0, q), idx_dim, n_idx_h*n_tps, n_stream));
        score = ggml_reshape_4d(ctx0, score, n_blocks, n_idx_h, n_tps, n_stream);
        score = ggml_relu(ctx0, score);

        // the heads sit side by side on ne[1] and there are few of them, so summing slices beats a
        // transpose that would carry the whole block by token surface twice over
        ggml_tensor * summed = nullptr;
        for (int64_t h = 0; h < n_idx_h; ++h) {
            ggml_tensor * slice = ggml_view_3d(ctx0, score, n_blocks, n_tps, n_stream,
                    score->nb[2], score->nb[3], h*score->nb[1]);
            summed = summed ? ggml_add(ctx0, summed, slice) : ggml_cont(ctx0, slice);
        }

        score = summed;
        cb(score, "indexer_score", il);

        // one value per block, so it is cheaper to bias here than after the cells are expanded
        if (blk_bias) {
            score = ggml_add(ctx0, score, inp->bias);
        }
    }

    ggml_tensor * top_k = nullptr;

    if (compact_select) {
        // View [n_blocks, n_tps] as per-query row banks before top_blocks so the
        // fused refine subgraph contains no view with an external source and
        // already-contiguous scores skip an extra 256 MiB-class copy.
        ggml_tensor * score_cont = ggml_is_contiguous(score) && score->view_src == nullptr ?
            score : ggml_cont(ctx0, score);
        ggml_tensor * score_rows = ggml_reshape_3d(ctx0, score_cont, 1, n_blocks, n_tps);
        ggml_build_forward_expand(gf, score_rows);

        // Rank blocks per query before expanding to cells. The extra block covers
        // the worst-case partial tail while preserving the legacy fixed width.
        ggml_tensor * top_blocks = ggml_cont(ctx0, ggml_top_k(ctx0, score, n_block_top));
        cb(top_blocks, "indexer_top_blocks", il);

        const int64_t n_candidates = r*n_block_top;
        ggml_tensor * top_blocks_flat = ggml_reshape_1d(ctx0, top_blocks, n_block_top*n_tps);

        // Gather the physical cells and tail-slot bias for every selected block.
        // Flattening [block, query] first keeps this gather compact; reshaping then
        // restores a per-query candidate surface of only ~the attention budget.
        ggml_tensor * candidate_cells = ggml_get_rows(ctx0, inp->block_cells, top_blocks_flat);
        ggml_tensor * candidate_slot_bias = ggml_get_rows(ctx0, inp->block_cell_bias, top_blocks_flat);
        candidate_cells = ggml_reshape_2d(ctx0, candidate_cells, n_candidates, n_tps);
        candidate_slot_bias = ggml_reshape_3d(ctx0, candidate_slot_bias, r, n_block_top, n_tps);

        // score_rows is [1, n_blocks, n_tps], so get_rows selects each query's own
        // block ids without a dense cell expansion.
        ggml_tensor * candidate_scores = ggml_get_rows(ctx0, score_rows, top_blocks);
        candidate_scores = ggml_repeat_4d(ctx0, candidate_scores, r, n_block_top, n_tps, 1);
        candidate_scores = ggml_add(ctx0, candidate_scores, candidate_slot_bias);

        ggml_tensor * candidate_mask;
        if (compact_mask) {
            candidate_mask = ggml_qsa_mask(ctx0, kq_mask, candidate_cells, n_kv);
        } else {
            // get_rows converts only candidate mask entries from F16 to F32.
            GGML_ASSERT(kq_mask->nb[3] == kq_mask->nb[1]*n_tps);

            ggml_tensor * mask_cells = ggml_view_3d(ctx0, kq_mask, 1, n_kv, n_tps,
                    kq_mask->nb[0], kq_mask->nb[1], 0);
            candidate_mask = ggml_get_rows(ctx0, mask_cells, candidate_cells);
        }

        candidate_mask = ggml_reshape_3d(ctx0, candidate_mask, r, n_block_top, n_tps);
        candidate_scores = ggml_add(ctx0, candidate_scores, candidate_mask);
        cb(candidate_scores, "indexer_score_candidates", il);

        // The second top-k is only ~2050 cells per query. Translate those
        // candidate-relative indices back to physical KV-cell ids per query.
        candidate_scores = ggml_reshape_2d(ctx0, candidate_scores, n_candidates, n_tps);
        ggml_tensor * candidate_top = ggml_cont(ctx0, ggml_top_k(ctx0, candidate_scores, width));

        ggml_tensor * candidate_rows = ggml_reshape_3d(ctx0, candidate_cells, 1, n_candidates, n_tps);
        top_k = ggml_get_rows(ctx0, candidate_rows, candidate_top);
        top_k = ggml_reshape_4d(ctx0, top_k, width, n_tps, 1, 1);
        cb(top_k, "indexer_top_k", il);
        // Finish block/cell selection before building Q/K/V so the 256 MiB score
        // buffer is freed before wqkv/Qcur allocate.
        ggml_build_forward_expand(gf, top_k);
    } else {
        // every token of a block gets the block score; the budget is whole blocks, so top-k cuts on a block boundary
        ggml_tensor * expanded = ggml_get_rows(ctx0,
                ggml_cont(ctx0, ggml_permute(ctx0, score, 1, 0, 2, 3)), inp->cell_blk);
        expanded = ggml_cont(ctx0, ggml_permute(ctx0, expanded, 1, 0, 2, 3));

        if (blk_bias) {
            // flash attention keeps the mask in f16; the scores are f32
            ggml_tensor * mask = kq_mask->type == GGML_TYPE_F32 ? kq_mask : ggml_cast(ctx0, kq_mask, GGML_TYPE_F32);
            expanded = ggml_add(ctx0, expanded, ggml_reshape_3d(ctx0, mask, n_kv, n_tps, n_stream));
        } else {
            expanded = ggml_add(ctx0, expanded, inp->bias);
        }
        cb(expanded, "indexer_score_tokens", il);

        top_k = ggml_cont(ctx0, ggml_top_k(ctx0, expanded, width));

        // build_attn_qsa reads [n_top_k, n_batch, 1, n_stream], matching the KQ mask.
        top_k = ggml_reshape_4d(ctx0, top_k, width, n_tps, 1, n_stream);
        cb(top_k, "indexer_top_k", il);
    }

    return top_k;
}

// Dense GQA self-attention restricted to the cells that top_k names.
// Flash attention consumes explicit indices without a dense selection mask.
ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        ggml_tensor *             top_k,

        float                     kq_scale,
        int                       il) {
    // rotate q/k/v before they reach a quantized cache, as the dense path does. the indexer
    // has already scored with its own query in build_qsa_sel, so the selection is unaffected.
    if (inp->self_k_rot[il]) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot[il]);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot[il]);
    }

    if (inp->self_v_rot[il]) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot[il]);
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand each projection tensor immediately before its KV store so FWHT/ROPE+SET_ROWS fuse.
    ggml_build_forward_expand(gf, q_cur);

    const auto * mctx_cur = inp->mctx;

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();
        const auto & v_idxs = inp->get_v_idxs();

        ggml_build_forward_expand(gf, k_cur);
        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
        ggml_build_forward_expand(gf, v_cur);
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    // the selection already carries the causal mask, and it comes in the mask layout
    ggml_tensor * kq_mask = inp->self_attn_mask.raw;

    ggml_tensor * selected = nullptr;
    ggml_tensor * kq_mask_top_k = kq_mask;

    if (cparams.flash_attn && top_k->ne[3] == 1) {
        selected = ggml_reshape_2d(ctx0, top_k, top_k->ne[0], top_k->ne[1]);
        ggml_build_forward_expand(gf, selected);
    } else if (cparams.fused_top_k_mask) {
        kq_mask_top_k = build_fused_top_k_mask(kq_mask, top_k, il);
    } else {
        ggml_tensor * kq_mask_all = ggml_fill(ctx0, kq_mask, -INFINITY);
        kq_mask_all = ggml_view_4d(ctx0, kq_mask_all, 1, kq_mask_all->ne[0], kq_mask_all->ne[1],
                kq_mask_all->ne[3], kq_mask_all->nb[0], kq_mask_all->nb[1], kq_mask_all->nb[2], 0);

        ggml_tensor * top_k_3d = ggml_view_4d(ctx0, top_k, top_k->ne[0], top_k->ne[1], top_k->ne[3],
                1, top_k->nb[1], top_k->nb[2], top_k->ne[3]*top_k->nb[3], 0);
        ggml_build_forward_expand(gf, top_k_3d);

        ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, top_k_3d->ne[0],
                top_k_3d->ne[1], top_k_3d->ne[2]);
        zeros = ggml_fill(ctx0, zeros, 0.0f);

        kq_mask_top_k = ggml_set_rows(ctx0, kq_mask_all, zeros, top_k_3d);
        kq_mask_top_k = ggml_view_4d(ctx0, kq_mask_top_k, kq_mask_top_k->ne[1], kq_mask_top_k->ne[2],
                1, kq_mask_top_k->ne[3], kq_mask_top_k->nb[2], kq_mask_top_k->nb[3], kq_mask_top_k->nb[3], 0);
        kq_mask_top_k = ggml_add(ctx0, kq_mask_top_k, kq_mask);
    }

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_mask_top_k, nullptr, nullptr, nullptr, nullptr, nullptr,
            top_k->ne[0], kq_scale, il, nullptr, nullptr, selected);

    cb(cur, "kqv_out", il);

    // the rotation is its own inverse, so undo it on the value side of the output
    if (inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int *                     sections,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // indexer reads the same block input as q/k/v; no cache or no ratio means dense
    const bool qsa = mctx_hyb != nullptr && mctx_hyb->get_idx() != nullptr &&
        hparams.dsv4_compress_ratios[il] > 0;

    ggml_tensor * sel = qsa ? build_qsa_sel(mctx_hyb, cur, inp_pos, inp->self_attn_mask.raw, sections, il) : nullptr;


    // Each query head packs the query and gate together.
    auto [Qcur_full, Kcur, Vcur] = build_qkv(model.layers[il], cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);
    cb(Qcur_full, "Qcur_full", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);


    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply IMRoPE
    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (sel) {
        cur = build_attn_qsa(inp, Qcur, Kcur, Vcur, sel, kq_scale, il);

    } else {
        cur = build_attn(inp,
                    nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "attn_pregate", il);

    // the sigmoid reads the strided gate view in place: gate the attention output per head
    cur = ggml_reshape_3d(ctx0, cur, n_embd_head, n_head, n_tokens);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cur = ggml_reshape_2d(ctx0, cur, n_embd_head * n_head, n_tokens);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp ? inp->mctx : nullptr;

    // without memory, the ubatch is one sequence that starts from a zero state
    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = inp ? ubatch.n_seqs : 1;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = hparams.ssm_d_state;
    const int64_t n_seq_tokens = inp ? ubatch.n_seq_tokens : ubatch.n_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(!inp || ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);
    GGML_ASSERT(head_v_dim * num_v_heads == d_inner);

    auto qkvz = build_qkvz(cur, n_seq_tokens, n_seqs, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    if (model.layers[il].ssm_beta_alpha_cat) {
        ggml_tensor * ba = build_lora_mm(model.layers[il].ssm_beta_alpha_cat, cur);
        cb(ba, "beta_alpha", il);
        beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
        alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs,
                ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
    } else {
        beta = build_lora_mm(model.layers[il].ssm_beta, cur);
        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);

        alpha = build_lora_mm(model.layers[il].ssm_alpha, cur);
        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    }
    cb(beta, "beta", il);
    cb(alpha, "alpha", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur ? mctx_cur->get_r_l(il) : nullptr;
    ggml_tensor * ssm_states_all  = mctx_cur ? mctx_cur->get_s_l(il) : nullptr;

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];

    // the channels must match how load_arch_tensors sizes wqkv, not ssm_d_inner
    const int64_t conv_channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

    ggml_tensor * conv_input = build_conv_state_at(inp, conv_states_all, qkv_mixed,
            conv_kernel_size - 1, conv_channels, true, il);

    ggml_tensor * state = nullptr;
    if (inp) {
        state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    } else {
        state = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, hparams.n_embd_s()*n_seqs), 0.0f);
    }
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_output_proper = ggml_ssm_conv_channels_major(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);


    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = nullptr;
    if (inp) {
        output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);
    } else {
        output = build_delta_net(q_conv, k_conv, v_conv, gate, beta, state).first;
    }

    ggml_tensor * z_2d = ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0);

    // gated normalization, as self.norm(core_attn_out, z) in the reference
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    cur = build_lora_mm(model.layers[il].ssm_out, final_output);
    cb(cur, "linear_attn_out", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    if (model.layers[il].ffn_gate_inp == nullptr) {
        cur = build_ffn(cur,
            model.layers[il].ffn_up,   NULL,
            model.layers[il].ffn_gate, NULL,
            model.layers[il].ffn_down, NULL,
            NULL,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);
        return cur;
    }

    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            model.layers[il].ffn_gate_inp,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            nullptr, model.layers[il].ffn_gate_up_exps);
    cb(moe_out, "ffn_moe_out", il);

    // shared experts, as in the Qwen3Next reference
    if (model.layers[il].ffn_up_shexp != nullptr || model.layers[il].ffn_gate_up_shexp != nullptr) {
        ggml_tensor * ffn_shexp =
            build_ffn(cur,
                model.layers[il].ffn_up_shexp, NULL,
                model.layers[il].ffn_gate_shexp, NULL,
                model.layers[il].ffn_down_shexp, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il,
                model.layers[il].ffn_gate_up_shexp);
        cb(ffn_shexp, "ffn_shexp", il);

        // shared expert has its own sigmoided gate (ffn_gate_inp_shexp, one value per token)
        ggml_tensor * shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
        cb(shared_gate, "shared_expert_gate", il);

        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }

    return cur;
}

// PLE n-gram hash embedding: each token gathers ple_n_heads rows of a shared table.
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// The hash runs host-side because ggml has no int64 and no xor. EOS resets the window.

class llm_graph_input_qwen4exp_ple : public llm_graph_input_i {
public:
    llm_graph_input_qwen4exp_ple(const llama_model & model,
                        const llama_kv_cache_context * mctx) : model(model), mctx(mctx) {}
    virtual ~llm_graph_input_qwen4exp_ple() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx = params.mctx ? static_cast<const llama_memory_hybrid_idx_context *>(params.mctx)->get_attn() : nullptr;
        return rows->ne[0] == (int64_t) model.hparams.ple_n_heads * params.ubatch.n_tokens;
    }

    ggml_tensor * rows = nullptr;   // I32 [ple_n_heads * n_tokens]

    const llama_model & model;

    // the predecessor tokens live in the attention KV cells (ext.tok), or in the ubatch if there is no memory
    const llama_kv_cache_context * mctx;

    // scratch, reused across set_input() calls
    std::vector<llama_token> prev;
};

void llm_graph_input_qwen4exp_ple::set_input(const llama_ubatch * ubatch) {
    const auto & hparams = model.hparams;

    // an image arrives as an embd batch, so ubatch->token is null, but every position still needs a row for ggml_get_rows
    // stand in the image token id that the reference hashes, or EOS if the file has no such key
    // gemma3n and gemma4 do the same with a hardcoded row 0 of per_layer_token_embd.
    const llama_token img_tok = hparams.ple_image_token_id != 0
        ? (llama_token) hparams.ple_image_token_id
        : (llama_token) hparams.ple_eos_token_id;
    auto tok_of = [&](int64_t k) -> llama_token {
        const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[k]);
        return is_embd ? img_tok : ubatch->token[k];
    };

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t n_heads  = hparams.ple_n_heads;
    const int64_t per_gram = hparams.ple_heads_per_ngram;
    const int64_t eos      = hparams.ple_eos_token_id;
    const int64_t n_prev   = n_gram - 1;

    std::vector<int32_t> idx(n_heads * n_tokens);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // the preceding tokens would be ambiguous, see get_prev_tokens()
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "PLE n-gram embeddings do not support tokens shared by multiple sequences");
    }

    if (mctx) {
        // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch, so its own tokens count too
        mctx->get_prev_tokens(*ubatch, n_prev, prev);
    } else {
        // the ubatch holds the whole sequences, in order
        prev.assign(n_tokens*n_prev, LLAMA_TOKEN_NULL);
        std::map<llama_seq_id, std::vector<llama_token>> hist;
        for (int64_t i = 0; i < n_tokens; ++i) {
            auto & h = hist[ubatch->seq_id[i][0]];
            std::copy(h.begin(), h.end(), prev.begin() + i*n_prev + (n_prev - (int64_t) h.size()));
            h.push_back(tok_of(i));
            if ((int64_t) h.size() > n_prev) {
                h.erase(h.begin());
            }
        }
    }

    for (int64_t i = 0; i < n_tokens; ++i) {
        // an EOS in the window resets everything at or before it
        // a missing predecessor (before the sequence start, or no cached cell) reads as EOS
        // the EOS of the token itself does not cut its own context, as in the reference
        std::vector<int64_t> ctx(n_gram);
        ctx[0] = tok_of(i);
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            // predecessor s positions back; prev[] is oldest-first, missing entries are LLAMA_TOKEN_NULL
            const llama_token t = cut ? LLAMA_TOKEN_NULL : prev[i*n_prev + (n_prev - s)];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }

        for (int64_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * hparams.ple_layer_multipliers[0];
            for (int64_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t) ctx[j] * hparams.ple_layer_multipliers[j];
            }
            const int64_t base = (n - 2) * per_gram;
            for (int64_t g = 0; g < per_gram; ++g) {
                const int64_t h_i = base + g;
                idx[i * n_heads + h_i] =
                    (int32_t) (mixed % hparams.ple_head_vocab_sizes[h_i] + hparams.ple_head_offsets[h_i]);
            }
        }
    }

    // TENSOR_READ_LAZY keeps the PLE table file-backed and marks its range random-access.
    // Queue all pages this ubatch will gather before the graph starts so NVMe latency overlaps
    // instead of becoming one synchronous mmap fault per row.
    model.prefetch_rows(model.per_layer_tok_embd, idx.data(), idx.size());

    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
}

// Read a conv history out of its own recurrent row and write the new tail back.
// The shared build_conv_state cannot do this: qwen4exp has two such rows per layer.
ggml_tensor * llama_model_qwen4exp::graph::build_conv_state_at(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              state_cols,
        int64_t              channels,
        bool                 channels_major,
        int                  il) {
    // without memory, the history is zero
    if (inp == nullptr) {
        ggml_tensor * state = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, state_cols, channels, x->ne[2]), 0.0f);
        return ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);
    }

    if (cparams.rs_replay) {
        return build_conv_state_replay(inp, conv_states_all, x, state_cols, channels, il);
    }

    const auto * mctx_cur = inp->mctx;

    const auto kv_head = mctx_cur->get_head();

    const int64_t n_seqs    = ubatch.n_seqs;
    const int64_t row_total = conv_states_all->ne[0];

    // the row is exactly this convolution's state, so the gather is reused as a whole
    GGML_ASSERT(state_cols * channels == row_total);

    auto it = rs_rows.find(conv_states_all);
    if (it == rs_rows.end()) {
        it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, n_seqs)).first;
    }
    ggml_tensor * rows = it->second;

    ggml_tensor * state = channels_major
        ? ggml_reshape_3d(ctx0, rows, channels, state_cols, n_seqs)
        : ggml_reshape_3d(ctx0, rows, state_cols, channels, n_seqs);
    cb(state, "conv_state_at", il);

    ggml_tensor * conv_input = channels_major
        ? ggml_concat(ctx0, state, x, 1)
        : ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);

    // [TAG_RECURRENT_ROLLBACK_SPLITS] keep the last state_cols columns once per rollback slot,
    // slot s ending s tokens earlier so a rollback of s tokens reads a history that never saw them
    const size_t row_size = ggml_row_size(conv_states_all->type, row_total);
    const uint32_t mem_size = mctx_cur->get_size();

    const int64_t n_slots = std::min<int64_t>((int64_t) cparams.n_rs_seq + 1, ubatch.n_seq_tokens + 1);

    for (int64_t slot = 0; slot < n_slots; ++slot) {
        const int64_t s_idx = channels_major
            ? std::max<int64_t>(0, conv_input->ne[1] - state_cols - slot)
            : std::max<int64_t>(0, conv_input->ne[0] - state_cols - slot);

        ggml_tensor * tail = channels_major
            ? ggml_view_3d(ctx0, conv_input,
                    channels, state_cols, n_seqs,
                    conv_input->nb[1], conv_input->nb[2],
                    s_idx * conv_input->nb[1])
            : ggml_view_3d(ctx0, conv_input,
                    state_cols, channels, n_seqs,
                    conv_input->nb[1], conv_input->nb[2],
                    ggml_row_size(conv_input->type, s_idx));

        ggml_tensor * dst = ggml_view_2d(ctx0, conv_states_all,
                state_cols * channels, n_seqs,
                conv_states_all->nb[1],
                (slot * mem_size + kv_head) * row_size);

        ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_cont(ctx0, tail), dst));
    }

    return conv_input;
}

ggml_tensor * llama_model_qwen4exp::graph::build_inp_ple(
        const llama_memory_hybrid_idx_context * mctx_hyb) {
    const int64_t n_heads = hparams.ple_n_heads;

    // the attention cells see every ubatch regardless of the layer types
    auto ple_inp = std::make_unique<llm_graph_input_qwen4exp_ple>(model, mctx_hyb ? mctx_hyb->get_attn() : nullptr);

    ple_inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
    ggml_set_input(ple_inp->rows);
    ggml_tensor * rows = ple_inp->rows;
    res->add_input(std::move(ple_inp));

    // gather then flatten the heads: get_rows lays the head dimension out slowest, as the reference does
    ggml_tensor * emb = ggml_get_rows(ctx0, model.per_layer_tok_embd, rows);
    if (model.per_layer_tok_embd_s) {
        emb = ggml_scale(ctx0, emb, model.per_layer_tok_embd_scale);
    }
    emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
    cb(emb, "ple_embd", -1);

    return emb;
}

ggml_tensor * llama_model_qwen4exp::graph::build_ple(
        llm_graph_input_rs * inp,
        ggml_tensor *        emb,
        ggml_tensor *        hidden,
        int                  il) {
    const int64_t hc      = hparams.dsv4_hc_mult;
    const int64_t hc_dim  = hc * n_embd;

    ggml_tensor * key   = build_lora_mm(model.layers[il].ple_key,   emb);
    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb);

    // both norms group over one hc stream, with a [n_embd, hc] weight
    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * t = ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens);
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, t, hparams.f_norm_rms_eps), w);
    };

    key = grouped_norm(key, model.layers[il].ple_norm_key);
    ggml_tensor * query = grouped_norm(hidden, model.layers[il].ple_norm_query);

    // per-stream dot product, then a signed square root before the sigmoid
    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query));
    s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) n_embd));

    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    // [n_embd, 1, T] value broadcast across the hc streams, scaled by the gate
    ggml_tensor * v3 = ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens);
    v3 = ggml_repeat_4d(ctx0, v3, n_embd, hc, n_tokens, 1);

    ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
    cb(gated, "ple_gated_value", il);

    ggml_tensor * normalized = grouped_norm(
            ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens),
            model.layers[il].ple_norm_conv);
    normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    // depthwise causal conv, dilated by the n-gram size:
    //   out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
    // The history of the earlier ubatches is prepended, so a chunked prefill matches a single-shot one.
    const int64_t kern = hparams.ple_conv_kernel;
    const int64_t dil  = hparams.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    // the conv history is per sequence, so the input carries the sequence axis too
    // without memory, the ubatch is one sequence
    const int64_t n_seqs       = inp ? ubatch.n_seqs : 1;
    const int64_t n_seq_tokens = inp ? ubatch.n_seq_tokens : ubatch.n_tokens;

    // [hist + n_seq_tokens, hc_dim, n_seqs], tokens on ne[0]
    ggml_tensor * padded = build_conv_state_at(inp, inp ? inp->mctx->get_p_l(il) : nullptr,
            ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs),
            hist, hc_dim, false, il);

    ggml_tensor * w = model.layers[il].ple_conv1d;

    ggml_tensor * conv_out;
    if (cparams.fused_conv_2d_dw) {
        // each channel is an image of one row, so the direct depthwise conv does the whole convolution in one op
        ggml_tensor * img = ggml_reshape_4d(ctx0, padded, padded->ne[0], 1, hc_dim, n_seqs);
        ggml_tensor * knl = ggml_reshape_4d(ctx0, w, kern, 1, 1, hc_dim);
        ggml_tensor * y   = ggml_conv_2d_dw_direct(ctx0, knl, img, 1, 1, 0, 0, dil, 1);
        res->add_fused_node({LLM_FUSED_OP_CONV_2D_DW, y, il});

        // [n_seq_tokens, hc_dim, n_seqs] -> [hc_dim, n_seq_tokens, n_seqs]
        conv_out = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_3d(ctx0, y, n_seq_tokens, hc_dim, n_seqs)));
    } else {
        // some backends have no dilated depthwise conv, so they keep the im2col + mul_mat form
        ggml_tensor * padded2 = ggml_reshape_3d(ctx0, padded, padded->ne[0], 1, hc_dim * n_seqs);
        ggml_tensor * kshape = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, kern, 1);
        ggml_tensor * im = ggml_im2col(ctx0, kshape, padded2, 1, 0, 0, 0, dil, 0, false, GGML_TYPE_F32);
        ggml_tensor * x = ggml_reshape_4d(ctx0, im, kern, n_seq_tokens, hc_dim, n_seqs);
        ggml_tensor * y = ggml_mul_mat(ctx0, w, x);
        y = ggml_cont(ctx0, ggml_permute(ctx0, y, 2, 1, 0, 3));
        conv_out = ggml_reshape_3d(ctx0, y, hc_dim, n_seq_tokens, n_seqs);
    }

    conv_out = ggml_silu(ctx0, conv_out);
    conv_out = ggml_reshape_3d(ctx0, conv_out, n_embd, hc, n_tokens);
    cb(conv_out, "ple_conv_out", il);

    return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
}

//
// recurrent depth (Open-Channel v4 loop, zero-LoRA sidecar): the loop math follows looped_qwen_next.mlx_sidecar (MIT)
//

static constexpr float QWEN4EXP_LOOP_EPS = 1e-6f;

// per-stream RMS of [n_embd, hc, T] -> [1, hc, T]
static ggml_tensor * qwen4exp_loop_rms(ggml_context * ctx, ggml_tensor * x) {
    return ggml_sqrt(ctx, ggml_scale_bias(ctx, ggml_mean(ctx, ggml_sqr(ctx, x)), 1.0f, QWEN4EXP_LOOP_EPS));
}

// src rescaled to the per-stream RMS of ref
static ggml_tensor * qwen4exp_loop_rms_match(ggml_context * ctx, ggml_tensor * src, ggml_tensor * ref) {
    return ggml_mul(ctx, src, ggml_div(ctx, qwen4exp_loop_rms(ctx, ref), qwen4exp_loop_rms(ctx, src)));
}

// per-stream RMS norm times (1 + w), the converter stores 1 + w
static ggml_tensor * qwen4exp_loop_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w1) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, QWEN4EXP_LOOP_EPS), w1);
}

// pass slot p (1-based) of a [n_embd, hc, passes - 1] gate
static ggml_tensor * qwen4exp_loop_pass(ggml_context * ctx, ggml_tensor * g, int p) {
    return ggml_view_2d(ctx, g, g->ne[0], g->ne[1], g->nb[1], (size_t) (p - 1)*g->nb[2]);
}

// two low-rank matmuls: [n_in, T] -> [n_embd, hc, T]
static ggml_tensor * qwen4exp_loop_lowrank(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b, ggml_tensor * x,
        int64_t n_embd, int64_t hc, int64_t nt) {
    ggml_tensor * y = ggml_mul_mat(ctx, b, ggml_mul_mat(ctx, a, x));
    return ggml_reshape_3d(ctx, y, n_embd, hc, nt);
}

llama_model_qwen4exp::graph_loop::graph_loop(const llm_graph_params & params) : graph(params, no_build{}) {
    const auto & m = static_cast<const llama_model_qwen4exp &>(model);
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int     start  = m.loop_start;
    const int     end    = m.loop_end;
    const int     width  = end - start;
    const int     n_phys = m.n_phys;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());
    GGML_ASSERT(n_layer == n_phys + (int) (m.loop_passes - 1)*width);

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    auto * inp = build_inp_mem_hybrid(false);
    if (inp->get_attn() != nullptr && inp->get_attn()->self_attn_mask.raw != nullptr) {
        ggml_build_forward_expand(gf, inp->get_attn()->self_attn_mask.raw);
    }

    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);

    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    ggml_tensor * ple_emb = nullptr;
    if (hparams.ple_n_heads > 0) {
        ple_emb = build_inp_ple(mctx_hyb);
        ggml_build_forward_expand(gf, ple_emb);
    }

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);
    ggml_build_forward_expand(gf, inpL);

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    ggml_tensor * res_hc = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(res_hc, "hc_init", -1);
    ggml_build_forward_expand(gf, res_hc);

    // one decoder layer on cache slot il (weights of physical layer layer_phys(il))
    auto block = [&](ggml_tensor * x, int il) -> ggml_tensor * {
        const auto & layer = model.layers[il];
        if (hparams.is_ple(il)) {
            x = build_ple(inp->get_recr(), ple_emb, x, il);
        }

        hc_mix attn_mix = build_hc_mix(x, layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up,
                layer.hc_attn_inject, layer.hc_attn_down_inject, layer.hc_attn_down_inject_s, il);
        ggml_tensor * cur = attn_mix.cur;
        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), mctx_hyb, cur, inp_pos, sections, il);
        }

        if (il == n_phys - 1 && crop_before_nextn(inp_out_ids)) {
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            attn_mix.inject = ggml_get_rows(ctx0, attn_mix.inject, inp_out_ids);

            x = ggml_reshape_2d(ctx0, x, n_embd*hc, x->ne[2]);
            x = ggml_get_rows(ctx0, x, inp_out_ids);
            x = ggml_reshape_3d(ctx0, x, n_embd, hc, x->ne[1]);
        }

        x = build_hc_combine(x, cur, attn_mix.inject, il);

        hc_mix ffn_mix = build_hc_mix(x, layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up,
                layer.hc_ffn_inject, layer.hc_ffn_down_inject, layer.hc_ffn_down_inject_s, il);
        cur = build_layer_ffn(ffn_mix.cur, il);
        cb(cur, "ffn_out", il);

        x = build_hc_combine(x, cur, ffn_mix.inject, il);
        cb(x, "l_last", il);
        return x;
    };

    // prelude
    for (int il = 0; il < start; ++il) {
        res_hc = block(res_hc, il);
    }
    ggml_tensor * anchor = res_hc;

    // pass 0 on the physical slots
    for (int il = start; il < end; ++il) {
        res_hc = block(res_hc, il);
    }
    ggml_tensor * s0     = res_hc;
    ggml_tensor * s_prev = res_hc;

    // workspace entry: anchor + gs*(s_hat - anchor) + gm*rms_match(delta, anchor)
    ggml_tensor * na = qwen4exp_loop_norm(ctx0, anchor, m.loop_norm_a);
    for (int p = 1; p < (int) m.loop_passes; ++p) {
        ggml_tensor * ns    = qwen4exp_loop_norm(ctx0, s_prev, m.loop_norm_s);
        ggml_tensor * s_hat = qwen4exp_loop_rms_match(ctx0, ns, anchor);
        ggml_tensor * cat   = ggml_concat(ctx0,
                ggml_reshape_2d(ctx0, ns, n_embd*hc, n_tokens),
                ggml_reshape_2d(ctx0, na, n_embd*hc, n_tokens), 0);
        ggml_tensor * delta = qwen4exp_loop_lowrank(ctx0, m.loop_entry_a, m.loop_entry_b, cat, n_embd, hc, n_tokens);
        delta = qwen4exp_loop_rms_match(ctx0, delta, anchor);

        ggml_tensor * x = ggml_add(ctx0, anchor,
                ggml_mul(ctx0, ggml_sub(ctx0, s_hat, anchor), qwen4exp_loop_pass(ctx0, m.loop_gs, p)));
        x = ggml_add(ctx0, x, ggml_mul(ctx0, delta, qwen4exp_loop_pass(ctx0, m.loop_gm, p)));
        cb(x, "loop_entry", p);

        const int base = n_phys + (p - 1)*width;
        for (int ip = start; ip < end; ++ip) {
            for (const auto & mx : m.loop_mixers) {
                if (mx.il != ip) {
                    continue;
                }
                // cross-pass mixer: opd*x + gamma*rms_match(lowrank(norm(s_prev)), x)
                ggml_tensor * u = ggml_reshape_2d(ctx0, qwen4exp_loop_norm(ctx0, s_prev, mx.norm), n_embd*hc, n_tokens);
                ggml_tensor * d = qwen4exp_loop_lowrank(ctx0, mx.mix_a, mx.mix_b, u, n_embd, hc, n_tokens);
                d = qwen4exp_loop_rms_match(ctx0, d, x);
                x = ggml_add(ctx0,
                        ggml_mul(ctx0, x, qwen4exp_loop_pass(ctx0, mx.opd, p)),
                        ggml_mul(ctx0, d, qwen4exp_loop_pass(ctx0, mx.gamma, p)));
                cb(x, "loop_mix", ip);
            }
            x = block(x, base + (ip - start));
        }
        s_prev = x;
    }
    res_hc = s_prev;

    // LoopCD-Hidden (per stream, from the first pass), off when omega is 0
    if (m.loop_cd_omega != 0.0f) {
        ggml_tensor * ext = ggml_add(ctx0, res_hc, ggml_scale(ctx0, ggml_sub(ctx0, res_hc, s0), m.loop_cd_omega));
        res_hc = qwen4exp_loop_rms_match(ctx0, ext, res_hc);
        cb(res_hc, "loop_cd", -1);
    }

    // coda
    for (int il = end; il < n_phys; ++il) {
        res_hc = block(res_hc, il);
    }

    if (crop_after_nextn(inp_out_ids)) {
        res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    hc_mix head_mix = build_hc_mix(res_hc, model.hc_head_norm, model.hc_head_down, model.hc_head_up, nullptr, nullptr, nullptr, -1);
    ggml_tensor * cur = head_mix.cur;
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
