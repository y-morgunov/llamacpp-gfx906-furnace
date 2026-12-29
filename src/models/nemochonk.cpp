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
    const auto nf = nextn_flags(ml);
    output       = create_tensor(tn(LLM_TENSOR_OUTPUT,       "weight"), {n_embd, n_vocab}, nf.trunk ? TENSOR_NOT_REQUIRED : 0); // a head can use that of the target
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

            l.wq         = create_tensor(tn(LLM_TENSOR_ATTN_Q,       "weight", i), {n_embd, d}, 0);
            l.wk         = create_tensor(tn(LLM_TENSOR_ATTN_K,       "weight", i), {n_embd, d*r}, 0);
            l.wv         = create_tensor(tn(LLM_TENSOR_ATTN_V,       "weight", i), {n_embd, v*r}, 0);
            l.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT,     "weight", i), {v, n_embd}, 0);
            l.wg         = create_tensor(tn(LLM_TENSOR_ATTN_GATE,    "weight", i), {n_embd, v}, 0);
            l.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,   "weight", i), {k, d + r*(d + v)}, 0);
            l.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,    "weight", i), {n_embd, h}, 0);
            l.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,     "weight", i), {n_embd, h*r}, 0);
            l.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, "weight", i), {h}, 0);
            l.ssm_dt_b   = create_tensor(tn(LLM_TENSOR_SSM_DT,       "bias",   i), {h}, 0);
            l.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,     "weight", i), {v}, 0);
        } else {
            const int64_t h = hparams.indexer_n_head;
            const int64_t d = hparams.indexer_head_size;

            l.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_embd, n_embd_head_k*n_head}, flags);
            l.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_embd, hparams.n_embd_k_gqa(i)}, flags);
            l.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_embd, hparams.n_embd_v_gqa(i)}, flags);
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
    if (auto * out = build_trunk_tokens(inp, x)) {
        return out;
    }
    if (auto * out = build_trunk_steps(inp, x)) {
        return out;
    }

    const int64_t n_stream = hparams.dsv4_hc_mult;
    auto * streams = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, x, 1, n_embd*n_tokens), n_stream, n_embd*n_tokens, 1, 1);
    auto read = [&](ggml_tensor * weights, ggml_tensor * norm, int il) {
        auto * sum = build_lora_mm(weights, streams);
        return build_norm(ggml_reshape_2d(ctx0, sum, n_embd, n_tokens), norm, nullptr, LLM_NORM_RMS, il);
    };
    auto write = [&](ggml_tensor * mix, ggml_tensor * weights, ggml_tensor * update) {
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
        if (hparams.is_recr(il)) {
            cur = build_gdp(inp->get_recr(), cur, il);
        } else {
            cur = build_mqa(inp, cur, il);
        }
        write(l.hc_attn_mix, l.hc_attn_write, cur);
        if (l.ffn_norm) {
            cur = read(l.hc_ffn_read, l.ffn_norm, il);
            if (shortcut) {
                cur = build_moe(cur, shortcut, il);
            } else {
                cur = build_ffn(cur,
                        l.ffn_up,   nullptr, nullptr,
                        nullptr,    nullptr, nullptr,
                        l.ffn_down, nullptr, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
            }
            write(l.hc_ffn_mix, l.hc_ffn_write, cur);
        }
        cb(streams, "l_out", il);
    }
    return read(model.hc_head_read, model.output_norm, -1);
}

ggml_tensor * llama_model_nemochonk::graph::build_trunk_tokens(llm_graph_input_mem_hybrid * inp, ggml_tensor * x) {
    const bool plain = getenv("LLAMA_NEMOCHONK_PLAIN") != nullptr || getenv("LLAMA_NEMOCHONK_NO_TOKENS") != nullptr;
    const auto * rs = inp->get_recr()->mctx;
    if (plain || n_tokens > 4 || cparams.training || n_embd != 3072 || ubatch.n_seqs != 1 || rs->get_n_rs() != 1 || rs->get_rs_z() >= 0 || rs->get_rs_replay()) {
        return nullptr;
    }
    const auto & m = static_cast<const llama_model_nemochonk &>(model);

    std::vector<const ggml_tensor *> list; // of the layers of the next op
    int first = 0;
    ggml_tensor * u = nullptr;             // output of the attention of the first of them
    ggml_tensor * streams = x;
    bool ok = true;

    auto add = [&](int il) {
        const auto & l = model.layers[il];
        const bool gdp = hparams.is_recr(il), moe = l.ffn_up_exps != nullptr;
        auto g = [&](const ggml_tensor * t) { return gdp ? t : nullptr; };
        list.insert(list.end(), {
            g(l.hc_attn_read), l.hc_moe_read, l.hc_ffn_read, l.hc_attn_mix, l.hc_attn_write, l.hc_ffn_mix, l.hc_ffn_write,
            g(l.attn_norm), moe ? l.ffn_pre_exp_norm : nullptr, l.ffn_norm,
            g(l.wq), g(l.wk), g(l.wv), g(l.ssm_beta), g(l.ssm_alpha), g(l.wg), g(l.wo), g(l.ssm_conv1d), g(l.ssm_dt_b), g(l.ssm_a), g(l.ssm_norm),
            gdp ? rs->get_r_l(il) : nullptr, gdp ? rs->get_s_l(il) : nullptr,
            l.ffn_gate_inp, l.ffn_exp_probs_b, l.ffn_latent_down, l.ffn_latent_up, l.ffn_routed_norm, l.ffn_up_exps, l.ffn_down_exps,
            moe ? l.ffn_up_shexp : l.ffn_up, moe ? l.ffn_down_shexp : l.ffn_down });
    };
    // the layers [first, il) and the read for what follows, nullptr: only the streams
    auto run = [&](int il, ggml_tensor * read, ggml_tensor * norm) -> ggml_tensor * {
        list.insert(list.end(), { read, norm });
        const std::vector<const ggml_tensor *> * own;
        {
            std::lock_guard<std::mutex> lock(m.token_ops_mutex);
            auto & p = m.token_ops[list];
            if (!p) {
                p = std::make_unique<std::vector<const ggml_tensor *>>(list);
            }
            own = p.get();
        }
        ggml_tensor * args[4] = { streams, inp->get_recr()->s_copy, il > first ? model.layers[first].hc_attn_mix : read, u };
        const int64_t n = n_embd*n_tokens;
        auto * all = ggml_custom_4d(ctx0, GGML_TYPE_F32, n*(read ? 4 : 3), 1, 1, 1, args, u ? 4 : 3, nullptr, 1, const_cast<char *>("ggml_internal_n6"));
        int32_t * p = &all->op_params[GGML_INTERNAL_OP_PARAMS];
        const void * data = own->data();
        const float f[3] = { hparams.f_norm_rms_eps, hparams.ssm_decay_min, hparams.expert_weights_scale };
        memcpy(p, &data, sizeof(data));
        p[2] = il - first;
        p[3] = (int32_t) rs->get_head();
        memcpy(p + 4, f, sizeof(f));
        p[7] = (streams == x) | std::min<int32_t>(cparams.n_rs_seq, 3) << 1 | (int32_t) rs->get_size() << 3;
        const auto dev = first < n_layer ? model.dev_layer(first) : model.dev_output();
        ok = ok && ggml_backend_dev_supports_op(dev, all);
        cb(all, "n6", il > first ? first : il - 1);
        list.clear();
        const size_t es = ggml_element_size(all);
        streams = ggml_view_3d(ctx0, all, n_embd, 3, n_tokens, n_embd*es, 3*n_embd*es, 0);
        first = il;
        u = nullptr;
        return read ? ggml_view_2d(ctx0, all, n_embd, n_tokens, n_embd*es, 3*n*es) : nullptr;
    };

    for (int il = 0; il < n_layer && ok; ++il) {
        const auto & l = model.layers[il];
        if (!hparams.is_recr(il)) {
            if (first == il && il > 0 && model.dev_layer(il) != model.dev_layer(il - 1)) {
                return nullptr; // the read before it would be on the other device
            }
            auto * cur = run(il, l.hc_attn_read, l.attn_norm);
            if (!ok) {
                break;
            }
            u = build_mqa(inp, cur, il);
        }
        add(il);
        const bool last = il + 1 == n_layer;
        if (last ? model.dev_output() == model.dev_layer(il) : model.dev_layer(il + 1) == model.dev_layer(il)) {
            continue;
        }
        run(il + 1, nullptr, nullptr);
    }
    return ok ? run(n_layer, model.hc_head_read, model.output_norm) : nullptr;
}

ggml_tensor * llama_model_nemochonk::graph::build_trunk_steps(llm_graph_input_mem_hybrid * inp, ggml_tensor * x) {
    static const bool plain = getenv("LLAMA_NEMOCHONK_PLAIN") != nullptr || getenv("LLAMA_NEMOCHONK_NO_STEPS") != nullptr;
    if (plain || n_tokens < 2 || cparams.training || n_embd != 3072) {
        return nullptr;
    }
    auto * streams = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, x, n_embd, 1, n_tokens), n_embd, 3, n_tokens, 1);
    const size_t es = ggml_element_size(streams);

    std::vector<ggml_tensor *> cur; // inputs of the next blocks that the last op has made
    // mix, weights and update are nullptr if there is no block before; reads: pairs of read weights and norm
    auto step = [&](ggml_tensor * mix, ggml_tensor * weights, ggml_tensor * update, const std::vector<ggml_tensor *> & reads, int il) {
        std::vector<ggml_tensor *> args = { streams };
        if (update) {
            args.insert(args.end(), { mix, weights, update });
        }
        args.insert(args.end(), reads.begin(), reads.end());
        const int64_t first = update ? 3 : 0, nr = reads.size()/2;
        auto * all = ggml_custom_4d(ctx0, GGML_TYPE_F32, n_embd*n_tokens*(first + nr), 1, 1, 1, args.data(), args.size(), nullptr, 1,
                const_cast<char *>("ggml_internal_hcs"));
        const float eps = hparams.f_norm_rms_eps;
        memcpy(&all->op_params[GGML_INTERNAL_OP_PARAMS], &eps, sizeof(eps));
        all->op_params[GGML_INTERNAL_OP_PARAMS + 1] = update != nullptr;
        all->op_params[GGML_INTERNAL_OP_PARAMS + 2] = (int32_t) nr;
        cb(all, "hc_step", il);
        ggml_build_forward_expand(gf, all);
        if (update) {
            streams = ggml_view_3d(ctx0, all, n_embd, 3, n_tokens, n_embd*es, 3*n_embd*es, 0);
        }
        cur.clear();
        for (int64_t j = 0; j < nr; ++j) {
            cur.push_back(ggml_view_2d(ctx0, all, n_embd, n_tokens, n_embd*es, (first + j)*n_embd*n_tokens*es));
        }
    };
    // what layer il reads at its start, n_layer: the output
    auto start = [&](int il) -> std::vector<ggml_tensor *> {
        if (il == n_layer) {
            return { model.hc_head_read, model.output_norm };
        }
        const auto & l = model.layers[il];
        std::vector<ggml_tensor *> r = { l.hc_attn_read, l.attn_norm };
        if (l.hc_moe_read) {
            r.insert(r.end(), { l.hc_moe_read, l.ffn_pre_exp_norm });
        }
        return r;
    };
    // the step after layer il reads for the next one if that is on the same device
    auto next = [&](int il) -> std::vector<ggml_tensor *> {
        const auto dev = il + 1 < n_layer ? model.dev_layer(il + 1) : model.dev_output();
        return dev == model.dev_layer(il) ? start(il + 1) : std::vector<ggml_tensor *>();
    };

    for (int il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];
        if (cur.empty()) {
            step(nullptr, nullptr, nullptr, start(il), il);
        }
        auto * shortcut = l.hc_moe_read ? cur[1] : nullptr;
        auto * y = hparams.is_recr(il) ? build_gdp(inp->get_recr(), cur[0], il) : build_mqa(inp, cur[0], il);
        step(l.hc_attn_mix, l.hc_attn_write, y, l.ffn_norm ? std::vector<ggml_tensor *>{ l.hc_ffn_read, l.ffn_norm } : next(il), il);
        if (l.ffn_norm) {
            y = shortcut ? build_moe(cur[0], shortcut, il) : build_ffn(cur[0],
                    l.ffn_up,   nullptr, nullptr,
                    nullptr,    nullptr, nullptr,
                    l.ffn_down, nullptr, nullptr,
                    nullptr,
                    LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
            step(l.hc_ffn_mix, l.hc_ffn_write, y, next(il), il);
        }
    }
    if (cur.empty()) {
        step(nullptr, nullptr, nullptr, start(n_layer), n_layer - 1);
    }
    return cur[0];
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

// how many of the first cells each token of a prompt batch sees, instead of a mask
class llm_graph_input_seen : public llm_graph_input_i {
public:
    llm_graph_input_seen(const llama_kv_cache_context * mctx) : mctx(mctx), n_kv(mctx->get_n_kv()) {}

    void set_input(const llama_ubatch * ubatch) override {
        if (seen->buffer) {
            GGML_ASSERT(ggml_backend_buffer_is_host(seen->buffer) && mctx->get_seen_cells(*ubatch, (int32_t *) seen->data));
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_context *>(params.mctx)->get_attn();
        return seen->ne[0] == params.ubatch.n_tokens && n_kv == mctx->get_n_kv() && mctx->get_seen_cells(params.ubatch, nullptr);
    }

    ggml_tensor * seen = nullptr; // I32 [n_tokens]

    const llama_kv_cache_context * mctx;
    const uint32_t n_kv;
};

// the choice of the cells and the attention to them as one op of the backend (gcn-tka.cu), nullptr: not for this batch
ggml_tensor * llama_model_nemochonk::graph::build_mqa_prompt(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    static const bool plain = getenv("LLAMA_NEMOCHONK_PLAIN") != nullptr || getenv("LLAMA_NEMOCHONK_MASK") != nullptr;
    const auto & l = model.layers[il];
    const auto * idx = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
    const auto * kv  = inp->get_attn()->mctx;
    const int64_t n_kv = kv->get_n_kv(), dim = hparams.indexer_head_size, heads = hparams.indexer_n_head;
    if (plain || n_tokens < 2 || cparams.training || !cparams.flash_attn || dim != 128 || heads != 4 || n_embd_head_k != 256 || n_embd_head_v != 256 || n_head != 16 ||
            hparams.n_head_kv(il) != 1 || hparams.indexer_top_k != 2048 || n_kv <= 2048 || n_kv % 256 != 0 || n_kv > (1 << 17) || idx->get_n_kv() != n_kv ||
            inp->get_attn()->self_k_rot[il] || inp->get_attn()->self_v_rot[il] || kv->get_k_scale(il) || kv->get_v_scale(il)) {
        return nullptr;
    }
    if (!inp_seen) {
        if (!kv->get_seen_cells(ubatch, nullptr)) {
            return nullptr;
        }
        auto input = std::make_unique<llm_graph_input_seen>(kv);
        input->seen = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(input->seen);
        cb(input->seen, "inp_seen", -1);
        inp_seen = input->seen;
        res->add_input(std::move(input));
    }

    auto * ik = build_norm(build_lora_mm(l.indexer_attn_k, x), l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
    ggml_build_forward_expand(gf, idx->cpy_k(ctx0, ggml_reshape_3d(ctx0, ik, dim, 1, n_tokens), inp->get_attn()->get_k_idxs(), il));
    auto * q = ggml_reshape_3d(ctx0, build_lora_mm(l.wq, x), n_embd_head_k, n_head, n_tokens);
    auto * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, x), n_embd_head_k, 1, n_tokens);
    auto * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, x), n_embd_head_v, 1, n_tokens);
    ggml_build_forward_expand(gf, q);
    ggml_build_forward_expand(gf, v);
    ggml_build_forward_expand(gf, k);
    ggml_build_forward_expand(gf, kv->cpy_k(ctx0, k, inp->get_attn()->get_k_idxs(), il));
    ggml_build_forward_expand(gf, kv->cpy_v(ctx0, v, inp->get_attn()->get_v_idxs(), il));

    auto * iq = build_norm(x, l.indexer_q_norm, l.indexer_q_norm_b, LLM_NORM, il);
    iq = ggml_reshape_3d(ctx0, build_lora_mm(l.indexer_attn_q_b, iq), dim, heads, n_tokens);
    ggml_tensor * args[7] = { iq, build_lora_mm(l.indexer_proj, x), idx->get_k(ctx0, il), inp_seen, q, kv->get_k(ctx0, il), kv->get_v(ctx0, il) };
    // result: [4096, T], then the scores of the cells [n_kv, T]
    const int64_t n_out = n_embd_head_v*n_head;
    auto * all = ggml_custom_4d(ctx0, GGML_TYPE_F32, (n_out + n_kv)*n_tokens, 1, 1, 1, args, 7, nullptr, 1, const_cast<char *>("ggml_internal_tka"));
    const float scale = 1.0f/sqrtf(n_embd_head_k);
    memcpy(&all->op_params[GGML_INTERNAL_OP_PARAMS], &scale, sizeof(scale));
    cb(all, "tka", il);
    return build_lora_mm(l.wo, ggml_view_2d(ctx0, all, n_out, n_tokens, n_out*ggml_element_size(all), 0));
}

ggml_tensor * llama_model_nemochonk::graph::build_mqa(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    if (auto * cur = build_mqa_prompt(inp, x, il)) {
        return cur;
    }
    auto * q = ggml_reshape_3d(ctx0, build_lora_mm(l.wq, x), n_embd_head_k, n_head, n_tokens);
    auto * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, x), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
    auto * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, x), n_embd_head_v, hparams.n_head_kv(il), n_tokens);
    auto * top_k = build_indexer_top_k(inp, x, il);
    return build_attn(inp->get_attn(), l.wo, nullptr, nullptr, q, k, v, nullptr, nullptr, nullptr, 1.0f/sqrtf(n_embd_head_k), il, nullptr, top_k);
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
            l.ffn_up_shexp,   nullptr, nullptr,
            nullptr,          nullptr, nullptr,
            l.ffn_down_shexp, nullptr, nullptr,
            nullptr,
            LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
    return ggml_add(ctx0, shared, build_lora_mm(l.ffn_latent_up, latent));
}

ggml_tensor * llama_model_nemochonk::graph::build_indexer_top_k(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const auto * cache = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
    const auto * attn = inp->get_attn();
    const int64_t dim = hparams.indexer_head_size;
    const int64_t heads = hparams.indexer_n_head;

    auto * k = build_lora_mm(l.indexer_attn_k, x);
    k = build_norm(k, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
    k = ggml_reshape_3d(ctx0, k, dim, 1, n_tokens);
    ggml_build_forward_expand(gf, cache->cpy_k(ctx0, k, attn->get_k_idxs(), il));

    if (cache->get_n_kv() <= hparams.indexer_top_k) {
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
    auto * scores = ggml_lightning_indexer(ctx0, q, keys, weights,
            mask->type == GGML_TYPE_F16 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F16));
    cb(scores, "indexer_score", il);
    auto * indices = ggml_top_k(ctx0, scores, hparams.indexer_top_k);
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

    auto * states = inp->mctx->get_s_l(il);
    static const bool plain = getenv("LLAMA_NEMOCHONK_PLAIN") != nullptr;
    if (!plain && s == 1 && h == 24 && d == 128 && v == 64 && r == 3 && hparams.ssm_d_conv == 4) {
        auto * convs = inp->mctx->get_r_l(il);
        const int64_t n_r = hparams.n_embd_r(), n_s = hparams.n_embd_s(), head = inp->mctx->get_head();
        ggml_tensor * args[10] = {
            build_lora_mm(l.wq, x), build_lora_mm(l.wk, x), build_lora_mm(l.wv, x), l.ssm_conv1d,
            build_lora_mm(l.ssm_beta, x), build_lora_mm(l.ssm_alpha, x), l.ssm_dt_b, l.ssm_a,
            build_rs(inp, convs, n_r, s), build_rs(inp, states, n_s, s) };
        const float g_min = hparams.ssm_decay_min;
        // a ubatch that can be rolled back goes token by token, every state is kept
        const int64_t step = t <= (int64_t) cparams.n_rs_seq + 1 ? 1 : t;
        ggml_tensor * out = nullptr;
        for (int64_t i = 0; i < t; i += step) {
            ggml_tensor * cur[10];
            for (int j = 0; j < 10; j++) {
                const bool per_token = j < 3 || j == 4 || j == 5;
                cur[j] = per_token && step < t ? ggml_view_2d(ctx0, args[j], args[j]->ne[0], step, args[j]->nb[1], i*args[j]->nb[1]) : args[j];
            }
            auto * all = ggml_custom_4d(ctx0, GGML_TYPE_F32, v*h*step + n_r + n_s, 1, 1, 1, cur, 9, nullptr, 1, const_cast<char *>("ggml_internal_gdp"));
            all->src[9] = cur[9]; // ggml_custom_4d takes nine at most
            memcpy(&all->op_params[GGML_INTERNAL_OP_PARAMS], &g_min, sizeof(g_min));
            cb(all, "gdp", il);
            const size_t es = ggml_element_size(all);
            args[8] = ggml_view_1d(ctx0, all, n_r, v*h*step*es);
            args[9] = ggml_view_1d(ctx0, all, n_s, (v*h*step + n_r)*es);
            const int64_t row = head + (t - step - i)*inp->mctx->get_size();
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, args[8], ggml_view_1d(ctx0, convs, n_r, row*convs->nb[1])));
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, args[9], ggml_view_1d(ctx0, states, n_s, row*states->nb[1])));
            auto * part = ggml_view_2d(ctx0, all, v*h, step, v*h*es, 0);
            out = out ? ggml_concat(ctx0, out, part, 1) : part;
        }
        out = ggml_mul(ctx0, out, ggml_silu(ctx0, build_lora_mm(l.wg, x)));
        out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, n_tokens), hparams.f_norm_rms_eps);
        out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v*h, n_tokens), l.ssm_norm);
        return build_lora_mm(l.wo, out);
    }

    auto * qkv = ggml_concat(ctx0, build_lora_mm(l.wq, x), build_lora_mm(l.wk, x), 0);
    qkv = ggml_concat(ctx0, qkv, build_lora_mm(l.wv, x), 0);
    qkv = ggml_reshape_3d(ctx0, qkv, channels, t, s);
    auto * conv  = build_conv_state(inp, inp->mctx->get_r_l(il), qkv, hparams.ssm_d_conv, channels, il);
    auto * mixed = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv, l.ssm_conv1d));

    auto part = [&](int64_t offset, int64_t width, int64_t steps) {
        return ggml_view_4d(ctx0, mixed, width, h, steps, n_tokens,
                width*mixed->nb[0], width*h*mixed->nb[0], mixed->nb[1], offset*mixed->nb[0]);
    };
    auto * q     = build_gdn_l2_norm(ctx0, part(0,   d, 1), 1e-6f);
    auto * k     = build_gdn_l2_norm(ctx0, part(h*d, d, r), 1e-6f);
    auto * value = part(h*d*(1 + r), v, r);
    auto * beta = ggml_sigmoid(ctx0, build_lora_mm(l.ssm_beta, x));
    auto * g = ggml_softplus(ctx0, ggml_add(ctx0, build_lora_mm(l.ssm_alpha, x), l.ssm_dt_b));
    g = ggml_mul(ctx0, g, l.ssm_a);
    if (hparams.ssm_decay_min < 0.0f) {
        g = ggml_clamp(ctx0, g, hparams.ssm_decay_min, 0.0f);
    }

    // decay on the first update, read on the last one
    q = ggml_pad_ext(ctx0, q, 0, 0, 0, 0, r - 1, 0, 0, 0);
    g = ggml_pad(ctx0, ggml_reshape_3d(ctx0, g, h, 1, n_tokens), 0, r - 1, 0, 0);

    // the delta-net kernel expects a square state
    value = ggml_pad(ctx0, value, d - v, 0, 0, 0);
    auto * state = ggml_pad(ctx0, ggml_reshape_4d(ctx0, build_rs(inp, states, hparams.n_embd_s(), s), d, v, h, s), 0, d - v, 0, 0);
    GGML_ASSERT(cparams.n_rs_seq == 0 && !cparams.rs_replay);
    auto res = build_delta_net(
            ggml_reshape_4d(ctx0, q,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, k,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, value, d, h, t*r, s),
            ggml_reshape_4d(ctx0, g,     1, h, t*r, s),
            ggml_reshape_4d(ctx0, beta,  1, h, t*r, s), state);
    ggml_build_forward_expand(gf, ggml_cpy(ctx0,
            ggml_view_4d(ctx0, res.second, d, v, h, s, res.second->nb[1], res.second->nb[2], res.second->nb[3], 0),
            ggml_view_2d(ctx0, states, hparams.n_embd_s(), s, states->nb[1], inp->mctx->get_head()*states->nb[1])));
    auto * out = res.first;
    out = ggml_view_3d(ctx0, out, v, h, n_tokens, out->nb[1], r*out->nb[2], (r - 1)*out->nb[2]);
    out = ggml_cont_2d(ctx0, out, v*h, n_tokens);
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, build_lora_mm(l.wg, x)));
    out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, n_tokens), hparams.f_norm_rms_eps);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v*h, n_tokens), l.ssm_norm);
    return build_lora_mm(l.wo, out);
}
