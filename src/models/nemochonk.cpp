#include "models.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"

void llama_model_nemochonk::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,      hparams.f_norm_eps);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,              hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,               hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,               hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK,           hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,              hparams.ssm_n_group);
    ml.get_key(LLM_KV_SSM_DECAY_MIN,                hparams.ssm_decay_min, false);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,       hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_MOE_LATENT_SIZE,              hparams.moe_latent_size);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,          hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,         hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,          hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,           hparams.expert_gating_func);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    hparams.ssm_householder_count = 3;
    hparams.relu_clamp            = 16.0f;

    std::string bias;
    ml.get_key(LLM_KV_ROUTER_BIAS_SPACE, bias);
    if (bias != "score" && bias != "logit") {
        throw std::runtime_error("unsupported NemoChonk router bias space");
    }
    hparams.router_bias_on_logits = bias == "logit";
    if (hparams.ssm_d_state != 128 || hparams.ssm_dt_rank != hparams.ssm_n_group ||
        hparams.ssm_n_group == 0 || hparams.ssm_n_group > 256 ||
        hparams.ssm_d_inner != 64*hparams.ssm_n_group ||
        hparams.ssm_d_conv != 4 || hparams.dsv4_hc_mult != 3 ||
        hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID ||
        hparams.n_expert_shared != 1 || hparams.indexer_top_k == 0) {
        throw std::runtime_error("unsupported NemoChonk configuration");
    }
    if (hparams.n_embd == 0 || hparams.n_embd > INT32_MAX) {
        throw std::runtime_error("invalid NemoChonk embedding length");
    }
    const uint64_t max_elements = INT64_MAX / sizeof(float);
    const uint64_t max_width    = std::min<uint64_t>(INT32_MAX, max_elements / hparams.n_embd);
    if (hparams.indexer_head_size == 0 || hparams.indexer_n_head == 0 ||
            hparams.indexer_n_head > max_width / hparams.indexer_head_size) {
        throw std::runtime_error("invalid NemoChonk indexer dimensions");
    }
    if (hparams.n_head() == 0 || hparams.n_embd_head_k() == 0 ||
            hparams.n_embd_head_k() != hparams.n_embd_head_v() ||
            hparams.n_head() > max_width / hparams.n_embd_head_k()) {
        throw std::runtime_error("invalid NemoChonk attention dimensions");
    }
    if (hparams.n_layer_nextn > 1 || hparams.n_layer() == 0) {
        throw std::runtime_error("invalid NemoChonk layer count");
    }
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        hparams.is_recr_impl[i] = hparams.n_head_kv(i) == 0;
        if (i >= hparams.n_layer() && (hparams.is_recr(i) || !hparams.n_ff_exp(i) || hparams.n_ff(i))) {
            throw std::runtime_error("expected a NemoChonk MTP attention and MoE layer");
        }
        if (!hparams.is_recr(i) && (hparams.n_head_kv(i) != 1 || hparams.n_head(i) != hparams.n_head())) {
            throw std::runtime_error(format("invalid NemoChonk attention head counts in layer %u", i));
        }
        if (hparams.n_ff(i) > max_width) {
            throw std::runtime_error(format("invalid NemoChonk FFN size in layer %u", i));
        }
        if (hparams.n_ff_exp(i) == 0) {
            continue;
        }
        if (hparams.n_expert_used(i) == 0 || hparams.n_expert_used(i) > hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk active expert count in layer %u", i));
        }
        if (hparams.moe_latent_size == 0 || hparams.moe_latent_size > max_width ||
                hparams.n_ff_exp(i) > max_width ||
                hparams.n_ff_exp(i) > max_elements / hparams.moe_latent_size / hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk expert dimensions in layer %u", i));
        }
    }
}

void llama_model_nemochonk::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_stream = hparams.dsv4_hc_mult;

    tok_embd     = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,   "weight"), {n_embd, n_vocab}, 0);
    output       = create_tensor(tn(LLM_TENSOR_OUTPUT,       "weight"), {n_embd, n_vocab}, 0);
    const auto nf = nextn_flags(ml);
    if (nf.trunk && !ml.load_mtp) {
        throw std::runtime_error("load the NemoChonk MTP head as a draft model");
    }
    if (!nf.trunk) {
        output_norm  = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,  "weight"), {n_embd}, 0);
        hc_head_read = create_tensor(tn(LLM_TENSOR_HC_HEAD_READ, "weight"), {n_stream}, 0);
    }

    for (int i = nf.trunk ? n_layer : 0; i < n_layer_all; ++i) {
        auto & l = layers[i];
        const bool draft = i >= n_layer;
        const int flags = draft ? nf.mtp : 0;

        l.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, flags);
        if (draft) {
            l.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", i), {2*n_embd, n_embd}, flags);
            l.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", i), {n_embd}, flags);
            l.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", i), {n_embd}, flags);
            l.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", i), {n_embd}, flags);
        } else {
            l.hc_attn_read  = create_tensor(tn(LLM_TENSOR_HC_ATTN_READ,  "weight", i), {n_stream}, 0);
            l.hc_attn_write = create_tensor(tn(LLM_TENSOR_HC_ATTN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_attn_mix   = create_tensor(tn(LLM_TENSOR_HC_ATTN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (hparams.is_recr(i)) {
            const int64_t h = hparams.ssm_n_group;
            const int64_t d = hparams.ssm_d_state*h;
            const int64_t v = hparams.ssm_d_inner;
            const int64_t r = hparams.ssm_householder_count;
            const int64_t k = hparams.ssm_d_conv;

            l.wqkv_z     = create_tensor(tn(LLM_TENSOR_ATTN_QKV_GATE, "weight", i), {n_embd, d + r*(d + v) + v}, TENSOR_NOT_REQUIRED);
            if (!l.wqkv_z) {
                l.wqkv   = create_tensor(tn(LLM_TENSOR_ATTN_QKV,     "weight", i), {n_embd, d + r*(d + v)}, TENSOR_NOT_REQUIRED);
                if (!l.wqkv) {
                    l.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,       "weight", i), {n_embd, d}, 0);
                    l.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,       "weight", i), {n_embd, d*r}, 0);
                    l.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,       "weight", i), {n_embd, v*r}, 0);
                }
                l.wg     = create_tensor(tn(LLM_TENSOR_ATTN_GATE,    "weight", i), {n_embd, v}, 0);
            }
            l.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT,     "weight", i), {v, n_embd}, 0);
            l.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,   "weight", i), {k, d + r*(d + v)}, 0);
            l.ssm_beta_alpha_cat = create_tensor(tn(LLM_TENSOR_SSM_BETA_ALPHA_CAT, "weight", i), {n_embd, h*(r + 1)}, TENSOR_NOT_REQUIRED);
            if (!l.ssm_beta_alpha_cat) {
                l.ssm_alpha = create_tensor(tn(LLM_TENSOR_SSM_ALPHA, "weight", i), {n_embd, h}, 0);
                l.ssm_beta  = create_tensor(tn(LLM_TENSOR_SSM_BETA,  "weight", i), {n_embd, h*r}, 0);
            }
            l.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, "weight", i), {h}, 0);
            l.ssm_dt_b   = create_tensor(tn(LLM_TENSOR_SSM_DT,       "bias",   i), {h}, 0);
            l.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,     "weight", i), {v}, 0);
        } else {
            const int64_t h = hparams.indexer_n_head;
            const int64_t d = hparams.indexer_head_size;

            const int64_t qkv_dim = n_embd_head_k*n_head + hparams.n_embd_k_gqa(i) + hparams.n_embd_v_gqa(i);
            l.wqkv = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "weight", i), {n_embd, qkv_dim}, flags | TENSOR_NOT_REQUIRED);
            if (!l.wqkv) {
                l.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q, "weight", i), {n_embd, n_embd_head_k*n_head}, flags);
                l.wk = create_tensor(tn(LLM_TENSOR_ATTN_K, "weight", i), {n_embd, hparams.n_embd_k_gqa(i)}, flags);
                l.wv = create_tensor(tn(LLM_TENSOR_ATTN_V, "weight", i), {n_embd, hparams.n_embd_v_gqa(i)}, flags);
            }
            l.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_v*n_head, n_embd}, flags);

            l.indexer_q_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "weight", i), {n_embd}, flags);
            l.indexer_q_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "bias",   i), {n_embd}, flags);
            l.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", i), {d}, flags);
            l.indexer_k_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "bias",   i), {d}, flags);
            l.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {n_embd, d*h}, flags);
            l.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", i), {n_embd, d}, flags);
            l.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, h}, flags);
        }

        if (!hparams.n_ff(i) && !hparams.n_ff_exp(i)) {
            continue;
        }

        l.ffn_norm     = create_tensor(tn(LLM_TENSOR_FFN_NORM,     "weight", i), {n_embd}, flags);
        if (!draft) {
            l.hc_ffn_read  = create_tensor(tn(LLM_TENSOR_HC_FFN_READ,  "weight", i), {n_stream}, 0);
            l.hc_ffn_write = create_tensor(tn(LLM_TENSOR_HC_FFN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_ffn_mix   = create_tensor(tn(LLM_TENSOR_HC_FFN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (!hparams.n_ff_exp(i)) {
            l.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, hparams.n_ff(i)}, 0);
            l.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {hparams.n_ff(i), n_embd}, 0);
        } else {
            const int64_t d = hparams.moe_latent_size;
            const int64_t f = hparams.n_ff_exp(i);

            if (!draft) {
                l.hc_moe_read = create_tensor(tn(LLM_TENSOR_HC_MOE_READ, "weight", i), {n_stream}, 0);
            }
            l.ffn_pre_exp_norm = create_tensor(tn(LLM_TENSOR_FFN_PRE_EXP_NORM, "weight", i), {n_embd}, draft ? flags | TENSOR_NOT_REQUIRED : 0);
            l.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, flags);
            l.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, flags);
            l.ffn_latent_down  = create_tensor(tn(LLM_TENSOR_FFN_LATENT_DOWN,  "weight", i), {n_embd, d}, flags);
            l.ffn_latent_up    = create_tensor(tn(LLM_TENSOR_FFN_LATENT_UP,    "weight", i), {d, n_embd}, flags);
            l.ffn_routed_norm  = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_NORM,  "weight", i), {d}, flags);
            l.ffn_up_exps      = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", i), {d, f, n_expert}, flags);
            l.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {f, d, n_expert}, flags);
            l.ffn_up_shexp     = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,     "weight", i), {n_embd, f}, flags);
            l.ffn_down_shexp   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,   "weight", i), {f, n_embd}, flags);
        }
    }
}

llama_model::memory_layers llama_model_nemochonk::get_memory_layers(const llama_memory_params & params, const llama_cparams &) const {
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
std::unique_ptr<llm_graph_context> llama_model_nemochonk::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_nemochonk::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const bool draft = params.gtype == LLM_GRAPH_TYPE_DECODER_MTP;
    if (draft ? !hparams.n_layer_nextn || !model.layers[n_layer].nextn.eh_proj : !model.output_norm) {
        throw std::runtime_error("missing NemoChonk weights for the requested context");
    }
    auto * inp = build_inp_mem_hybrid();
    auto * ids = build_inp_out_ids();
    auto * x = draft ? build_mtp(inp) : build_trunk(inp);
    if (crop_before_nextn(ids)) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    res->t_h_nextn = x;
    if (crop_after_nextn(ids)) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    cb(x, "result_norm", -1);
    res->t_embd = x;
    res->t_logits = build_lora_mm(model.output, x);
    cb(res->t_logits, "result_output", -1);
}

ggml_tensor * llama_model_nemochonk::graph::build_trunk(llm_graph_input_mem_hybrid * inp) {
    auto * x = build_inp_embd(model.tok_embd);

    const int64_t n_stream = hparams.dsv4_hc_mult;
    auto * streams = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, x, 1, n_embd*n_tokens), n_stream, n_embd*n_tokens, 1, 1);
    auto read = [&](ggml_tensor * weights, ggml_tensor * norm, int il) {
        auto * sum = build_lora_mm(weights, streams);
        return build_norm(ggml_reshape_2d(ctx0, sum, n_embd, n_tokens), norm, nullptr, LLM_NORM_RMS, il);
    };
    auto write = [&](ggml_tensor * mix, ggml_tensor * weights, ggml_tensor * update) {
        ggml_build_forward_expand(gf, update);

        auto * w = ggml_reshape_2d(ctx0, weights, 1, n_stream);
        auto * u = ggml_reshape_2d(ctx0, update, 1, n_embd*n_tokens);
        streams = ggml_add(ctx0, build_lora_mm(mix, streams), build_lora_mm(w, u));
    };

    for (int il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];
        auto * cur      = read(l.hc_attn_read, l.attn_norm, il);
        auto * shortcut = l.hc_moe_read ? read(l.hc_moe_read, l.ffn_pre_exp_norm, il) : nullptr;
        cb(cur, "attn_norm", il);
        ggml_build_forward_expand(gf, cur);
        // Schedule routed MoE before GDP/MQA when shortcut is present:
        // routed experts depend only on `shortcut`, allowing the scheduler to overlap
        // CPU routed experts with GPU GDP/MQA + HC + shared expert via can_overlap_prev_cpu.
        ggml_tensor * routed_latent = nullptr;
        if (shortcut && l.ffn_norm) {
            auto * logits = build_lora_mm(l.ffn_gate_inp, shortcut);
            auto * latent = build_lora_mm(l.ffn_latent_down, shortcut);
            routed_latent = build_moe_ffn(latent,
                    l.ffn_gate_inp,
                    l.ffn_up_exps,
                    nullptr,
                    l.ffn_down_exps,
                    l.ffn_exp_probs_b,
                    hparams.n_expert, hparams.n_expert_used(il),
                    LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
                    hparams.expert_weights_scale,
                    (llama_expert_gating_func_type) hparams.expert_gating_func,
                    il, logits);
            ggml_build_forward_expand(gf, routed_latent);
        }

        if (hparams.is_recr(il)) {
            cur = build_gdp(inp->get_recr(), cur, il);
        } else {
            cur = build_mqa(inp, cur, il);
        }
        write(l.hc_attn_mix, l.hc_attn_write, cur);
        if (l.ffn_norm) {
            cur = read(l.hc_ffn_read, l.ffn_norm, il);
            if (routed_latent) {
                auto * shared = build_ffn(cur,
                        l.ffn_up_shexp,   nullptr,
                        nullptr,          nullptr,
                        l.ffn_down_shexp, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
                ggml_build_forward_expand(gf, shared);
                routed_latent = build_norm(routed_latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
                cur = ggml_add(ctx0, shared, build_lora_mm(l.ffn_latent_up, routed_latent));

            } else {
                cur = build_ffn(cur,
                        l.ffn_up,   nullptr,
                        nullptr,    nullptr,
                        l.ffn_down, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
            }
            write(l.hc_ffn_mix, l.hc_ffn_write, cur);
        }
        cb(streams, "l_out", il);
    }
    return read(model.hc_head_read, model.output_norm, -1);
}

ggml_tensor * llama_model_nemochonk::graph::build_mtp(llm_graph_input_mem_hybrid * inp) {
    const int il = hparams.n_layer();
    const auto & l = model.layers[il];
    ggml_build_forward_expand(gf, inp->get_recr()->s_copy);

    ASSERT_EMBD_OR_TOKEN(ubatch);
    auto input = std::make_unique<llm_graph_input_embd_h>(n_embd, n_embd);
    input->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    input->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(input->tokens);
    ggml_set_input(input->embd);
    input->h = build_inp_embd_state(input.get(), n_embd);
    auto * e = ubatch.token ? ggml_get_rows(ctx0, model.tok_embd, input->tokens) : input->embd;
    auto * h = input->h;
    res->add_input(std::move(input));

    e = build_norm(e, l.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    h = build_norm(h, l.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    auto * x = build_lora_mm(l.nextn.eh_proj, ggml_concat(ctx0, e, h, 0));
    auto * cur = build_norm(x, l.attn_norm, nullptr, LLM_NORM_RMS, il);
    auto * residual = ggml_add(ctx0, x, build_mqa(inp, cur, il));
    cur = build_norm(residual, l.ffn_norm, nullptr, LLM_NORM_RMS, il);
    auto * routed = l.ffn_pre_exp_norm ? build_norm(x, l.ffn_pre_exp_norm, nullptr, LLM_NORM_RMS, il) : cur;
    cur = ggml_add(ctx0, residual, build_moe(cur, routed, il));
    return build_norm(cur, l.nextn.shared_head_norm, nullptr, LLM_NORM_RMS, il);
}

ggml_tensor * llama_model_nemochonk::graph::build_mqa(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    ggml_tensor * q = nullptr;
    ggml_tensor * k = nullptr;
    ggml_tensor * v = nullptr;
    if (l.wqkv) {
        auto * qkv = build_lora_mm(l.wqkv, x);
        const int64_t q_dim = n_embd_head_k * n_head;
        const int64_t k_dim = hparams.n_embd_k_gqa(il);
        const int64_t v_dim = hparams.n_embd_v_gqa(il);
        const size_t  esize = ggml_element_size(qkv);
        auto slice = [&](int64_t dim, int64_t off) {
            if (n_tokens == 1) {
                return ggml_view_2d(ctx0, qkv, dim, 1, dim * esize, off * esize);
            }
            return ggml_cont(ctx0, ggml_view_2d(ctx0, qkv, dim, n_tokens, qkv->nb[1], off * esize));
        };
        q = ggml_reshape_3d(ctx0, slice(q_dim, 0),             n_embd_head_k, n_head,              n_tokens);
        k = ggml_reshape_3d(ctx0, slice(k_dim, q_dim),         n_embd_head_k, hparams.n_head_kv(il), n_tokens);
        v = ggml_reshape_3d(ctx0, slice(v_dim, q_dim + k_dim), n_embd_head_v, hparams.n_head_kv(il), n_tokens);
    } else {
        q = ggml_reshape_3d(ctx0, build_lora_mm(l.wq, x), n_embd_head_k, n_head,              n_tokens);
        k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, x), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
        v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, x), n_embd_head_v, hparams.n_head_kv(il), n_tokens);
    }
    auto * top_k = build_indexer_top_k(inp, x, il);
    const float kq_scale = 1.0f/sqrtf(n_embd_head_k);
    auto * attn = inp->get_attn();
    if (top_k == nullptr) {
        return build_attn(attn, l.wo, nullptr, q, k, v, nullptr, nullptr, nullptr, kq_scale, il);
    }

    if (attn->self_k_rot[il]) {
        q = llama_mul_mat_hadamard(ctx0, q, attn->self_k_rot[il]);
        k = llama_mul_mat_hadamard(ctx0, k, attn->self_k_rot[il]);
    }
    if (attn->self_v_rot[il]) {
        v = llama_mul_mat_hadamard(ctx0, v, attn->self_v_rot[il]);
    }

    const auto * mctx_cur = attn->mctx;
    if (ggml_tensor * scale = mctx_cur->get_k_scale(il)) {
        k = ggml_div(ctx0, k, scale);
    }
    if (ggml_tensor * scale = mctx_cur->get_v_scale(il)) {
        v = ggml_div(ctx0, v, scale);
    }

    ggml_build_forward_expand(gf, q);
    ggml_build_forward_expand(gf, k);
    ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k, attn->get_k_idxs(), il));
    ggml_build_forward_expand(gf, v);
    ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v, attn->get_v_idxs(), il));

    ggml_tensor * selected = nullptr;
    ggml_tensor * kq_mask  = attn->self_attn_mask.raw;
    if (cparams.flash_attn && top_k->ne[3] == 1) {
        selected = ggml_reshape_2d(ctx0, top_k, top_k->ne[0], top_k->ne[1]);
        ggml_build_forward_expand(gf, selected);
    } else {
        kq_mask = build_top_k_mask(kq_mask, top_k, il);
    }

    ggml_tensor * cur = build_attn_mha(
            q, mctx_cur->get_k(ctx0, il), mctx_cur->get_v(ctx0, il),
            kq_mask, nullptr, nullptr, nullptr, nullptr, nullptr,
            top_k->ne[0], kq_scale, il,
            mctx_cur->get_k_scale(il), mctx_cur->get_v_scale(il), selected);
    cb(cur, "kqv_out", il);

    if (attn->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, attn->self_v_rot[il]);
    }
    return build_lora_mm(l.wo, cur);

}

ggml_tensor * llama_model_nemochonk::graph::build_moe(ggml_tensor * x, ggml_tensor * routed, int il) {
    const auto & l = model.layers[il];
    auto * logits = build_lora_mm(l.ffn_gate_inp, routed);
    auto * latent = build_lora_mm(l.ffn_latent_down, routed);
    latent = build_moe_ffn(latent,
            l.ffn_gate_inp,
            l.ffn_up_exps,
            nullptr,
            l.ffn_down_exps,
            l.ffn_exp_probs_b,
            hparams.n_expert, hparams.n_expert_used(il),
            LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il, logits);
    latent = build_norm(latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
    auto * shared = build_ffn(x,
            l.ffn_up_shexp,   nullptr,
            nullptr,          nullptr,
            l.ffn_down_shexp, nullptr,
            nullptr,
            LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
    return ggml_add(ctx0, shared, build_lora_mm(l.ffn_latent_up, latent));
}

ggml_tensor * llama_model_nemochonk::graph::build_indexer_top_k(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const auto * cache = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
    const auto * attn = inp->get_attn();
    // The indexer writes through the attention cell indices, even on the dense path.
    GGML_ASSERT(cache && cache->get_n_kv() == inp->mctx->get_attn()->get_n_kv());

    const int64_t dim = hparams.indexer_head_size;
    const int64_t heads = hparams.indexer_n_head;

    auto * k = build_lora_mm(l.indexer_attn_k, x);
    k = build_norm(k, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
    k = ggml_reshape_3d(ctx0, k, dim, 1, n_tokens);
    ggml_build_forward_expand(gf, cache->cpy_k(ctx0, k, attn->get_k_idxs(), il));

    const int64_t n_kv = cache->get_n_kv();
    const int64_t n_top_k = std::min<int64_t>(n_kv, hparams.indexer_top_k);
    if (n_top_k == n_kv) {

        return nullptr;
    }

    auto * keys = cache->get_k(ctx0, il);
    const int64_t streams = keys->ne[3];
    const int64_t tokens = n_tokens / streams;
    auto * q = build_norm(x, l.indexer_q_norm, l.indexer_q_norm_b, LLM_NORM, il);
    q = ggml_reshape_4d(ctx0, build_lora_mm(l.indexer_attn_q_b, q), dim, heads, tokens, streams);
    auto * weights = ggml_scale(ctx0, build_lora_mm(l.indexer_proj, x), 1.0f/sqrtf(float(dim*heads)));
    weights = ggml_reshape_4d(ctx0, weights, heads, tokens, 1, streams);

    auto * mask = attn->self_attn_mask.raw;
    const bool compact_mask = (mask->type == GGML_TYPE_I32);
    if (!compact_mask && mask->type != GGML_TYPE_F16) {
        mask = ggml_cast(ctx0, mask, GGML_TYPE_F16);
    }

    // Cap peak F32 indexer score buffer (~32 MiB) by chunking prefill queries
    // in multiples of LIGHTNING_INDEXER_TILE_TOKENS (8) so long contexts stay flat in VRAM.
    // Size chunks from the full context length (n_kv_max) so the chunk count, top-k slice
    // shapes, and ggml_gallocr arena layout stay identical across all n_kv <= n_kv_max,
    // guaranteeing sched_reserve() bounds the true runtime peak without mid-prompt growth.
    constexpr int64_t score_budget_bytes = 32LL * 1024 * 1024;
    const int64_t n_kv_max = std::max<int64_t>(n_kv, (int64_t) cparams.n_ctx / std::max<int64_t>(1, streams));
    const int64_t row_bytes = n_kv_max * (int64_t) sizeof(float) * streams;
    int64_t chunk = row_bytes > 0 ? (score_budget_bytes / row_bytes) : tokens;
    chunk = std::max<int64_t>(8, (chunk / 8) * 8);

    if (tokens <= chunk) {
        auto * scores = ggml_lightning_indexer(ctx0, q, keys, weights, mask);
        cb(scores, "indexer_score", il);
        auto * indices = ggml_top_k(ctx0, scores, n_top_k);
        cb(indices, "indexer_top_k", il);
        return indices;
    }

    ggml_tensor * indices = nullptr;
    for (int64_t t0 = 0; t0 < tokens; t0 += chunk) {
        const int64_t tc = std::min<int64_t>(chunk, tokens - t0);
        auto * q_c = ggml_view_4d(ctx0, q, dim, heads, tc, streams,
                q->nb[1], q->nb[2], q->nb[3], t0 * q->nb[2]);
        auto * w_c = ggml_view_4d(ctx0, weights, heads, tc, 1, streams,
                weights->nb[1], weights->nb[2], weights->nb[3], t0 * weights->nb[1]);
        auto * m_c = compact_mask ? mask :
                ggml_view_4d(ctx0, mask, mask->ne[0], tc, 1, mask->ne[3],
                        mask->nb[1], mask->nb[2], mask->nb[3], t0 * mask->nb[1]);
        auto * scores_c = ggml_lightning_indexer(ctx0, q_c, keys, w_c, m_c);
        if (compact_mask) {
            scores_c->op_params[0] = (int32_t) t0;
        }
        auto * idx_c = ggml_top_k(ctx0, scores_c, n_top_k);
        indices = indices ? ggml_concat(ctx0, indices, idx_c, 1) : idx_c;
        ggml_build_forward_expand(gf, indices);
    }
    cb(indices, "indexer_top_k", il);
    return indices;

}

ggml_tensor * llama_model_nemochonk::graph::build_gdp(llm_graph_input_rs * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const int64_t h = hparams.ssm_n_group;
    const int64_t d = hparams.ssm_d_state;
    const int64_t v = hparams.ssm_d_inner/h;
    const int64_t r = hparams.ssm_householder_count;
    const int64_t t = ubatch.n_seq_tokens;
    const int64_t s = ubatch.n_seqs;
    const int64_t channels = h*(d + r*(d + v));
    GGML_ASSERT(ubatch.equal_seqs() && t*s == n_tokens);

    ggml_tensor * qkv  = nullptr;
    ggml_tensor * wg_x = nullptr;
    if (l.wqkv_z) {
        auto * qkvz = build_lora_mm(l.wqkv_z, x);
        qkv  = ggml_view_3d(ctx0, qkvz, channels, t, s,
                qkvz->nb[1], qkvz->nb[1]*t, 0);
        wg_x = ggml_view_2d(ctx0, qkvz, v*h, n_tokens,
                qkvz->nb[1], ggml_row_size(qkvz->type, channels));
    } else if (l.wqkv) {
        qkv  = ggml_reshape_3d(ctx0, build_lora_mm(l.wqkv, x), channels, t, s);
        wg_x = build_lora_mm(l.wg, x);
        ggml_build_forward_expand(gf, wg_x);
    } else {
        auto * wq_x = build_lora_mm(l.wq, x);
        auto * wk_x = build_lora_mm(l.wk, x);
        auto * wv_x = build_lora_mm(l.wv, x);
        ggml_build_forward_expand(gf, wq_x);
        ggml_build_forward_expand(gf, wk_x);
        ggml_build_forward_expand(gf, wv_x);
        qkv  = ggml_reshape_3d(ctx0, ggml_concat(ctx0, ggml_concat(ctx0, wq_x, wk_x, 0), wv_x, 0), channels, t, s);
        wg_x = build_lora_mm(l.wg, x);
        ggml_build_forward_expand(gf, wg_x);
    }
    auto * conv  = build_conv_state(inp, inp->mctx->get_r_l(il), qkv, hparams.ssm_d_conv, channels, il);
    auto * mixed = ggml_silu(ctx0, ggml_ssm_conv_channels_major(ctx0, conv, l.ssm_conv1d));


    auto part = [&](int64_t offset, int64_t width, int64_t steps) {
        return ggml_view_4d(ctx0, mixed, width, h, steps, n_tokens,
                width*mixed->nb[0], width*h*mixed->nb[0], mixed->nb[1], offset*mixed->nb[0]);
    };
    auto * q     = build_gdn_l2_norm(ctx0, part(0,   d, 1), 1e-6f);
    auto * k     = build_gdn_l2_norm(ctx0, part(h*d, d, r), 1e-6f);
    auto * value = part(h*d*(1 + r), v, r);
    ggml_tensor * beta_raw  = nullptr;
    ggml_tensor * alpha_raw = nullptr;
    if (l.ssm_beta_alpha_cat) {
        auto * ba = build_lora_mm(l.ssm_beta_alpha_cat, x);
        beta_raw  = ggml_view_2d(ctx0, ba, h*r, n_tokens, ba->nb[1], 0);
        alpha_raw = ggml_view_2d(ctx0, ba, h,   n_tokens, ba->nb[1], ggml_row_size(ba->type, h*r));
    } else {
        beta_raw  = build_lora_mm(l.ssm_beta, x);
        alpha_raw = build_lora_mm(l.ssm_alpha, x);
    }
    auto * beta = ggml_sigmoid(ctx0, beta_raw);
    auto * g = ggml_softplus(ctx0, ggml_add(ctx0, alpha_raw, l.ssm_dt_b));

    g = ggml_mul(ctx0, g, l.ssm_a);
    if (hparams.ssm_decay_min < 0.0f) {
        g = ggml_clamp(ctx0, g, hparams.ssm_decay_min, 0.0f);
    }

    // decay on the first update, read on the last one
    q = ggml_pad_ext(ctx0, q, 0, 0, 0, 0, r - 1, 0, 0, 0);
    g = ggml_pad(ctx0, ggml_reshape_3d(ctx0, g, h, 1, n_tokens), 0, r - 1, 0, 0);

    // the delta-net kernel expects a square state
    value = ggml_pad(ctx0, value, d - v, 0, 0, 0);
    auto * states = inp->mctx->get_s_l(il);
    auto * state = ggml_reshape_4d(ctx0, build_rs(inp, states, hparams.n_embd_s(), s), d, d, h, s);
    auto * out = build_recurrent_attn(inp, states,
            ggml_reshape_4d(ctx0, q,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, k,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, value, d, h, t*r, s),
            ggml_reshape_4d(ctx0, g,     1, h, t*r, s),
            ggml_reshape_4d(ctx0, beta,  1, h, t*r, s), state, il, r);
    if (out->view_src != nullptr && out->view_src->op == GGML_OP_GATED_DELTA_NET) {
        out->view_src->op_params[3] = (int32_t) v;
        out->view_src->op_params[4] = (int32_t) r;
    }
    out = ggml_view_3d(ctx0, out, v, h, n_tokens, out->nb[1], r*out->nb[2], (r - 1)*out->nb[2]);
    out = ggml_cont_2d(ctx0, out, v*h, n_tokens);
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, wg_x));

    out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, n_tokens), hparams.f_norm_rms_eps);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v*h, n_tokens), l.ssm_norm);
    return build_lora_mm(l.wo, out);
}
