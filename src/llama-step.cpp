#include "llama-step.h"

#include "llama-tensor-as.h"

#include "llama-cparams.h"
#include "llama-graph.h"
#include "llama-heads.h"
#include "llama-impl.h"
#include "llama-kv-cache-dsv4.h"
#include "llama-model.h"
#include "llama-rows.h"

#if defined(__linux__)
#include <cerrno>
#include <cstring>
#include <sys/mman.h>
#endif
#include "models/models.h"

#include "../ggml/src/ggml-cuda/gcn-ds1.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>

bool llama_step::wanted() {
    const char * v = getenv("LLAMA_STEP");
    return v != nullptr && *v != '\0' && strcmp(v, "0") != 0;
}

bool llama_step::batches_wanted() {
    const char * v = getenv("LLAMA_STEP_BATCH");
    return v == nullptr || strcmp(v, "0") != 0;
}

struct llama_step::impl {
    const ggml_ds1_iface *         f = nullptr;
    const ggml_ds1_batch_iface *   fb = nullptr;
    const llama_model_deepseek41 & model;
    const llama_cparams &          cparams;
    const llama_heads &            heads;
    std::vector<ggml_ds1_layer>    layers;
    std::vector<int>               ratio;  // of the sources
    int                            cand = -1; // source whose rows are picked by blocks when there are many
    std::vector<float>             embd, eng[DS1_ENG];
    std::vector<float>             dump;     // LLAMA_STEP_DUMP=<file>: streams behind every half layer, [n_layer*2][4][5120], and the experts of the tokens
    std::vector<int32_t>           dump_ids;
    void *                         bound_at = nullptr;
    int64_t                        n_run = 0, t_run = 0, t_host = 0;
    int64_t                        nb_run = 0, tb_run = 0, tb_host = 0; // tokens of batches

    ~impl() {
        if (n_run > 0) {
            LLAMA_LOG_INFO("llama_step: %lld tokens, %.3f ms each, %.3f ms before the launch\n", (long long) n_run, t_run/1e3/n_run, t_host/1e3/n_run);
        }
        if (nb_run > 0) {
            LLAMA_LOG_INFO("llama_step: %lld tokens in batches, %.1f per second, %.1f ms on the host\n", (long long) nb_run, nb_run/(tb_run/1e6), tb_host/1e3);
        }
        if (fb != nullptr) {
            fb->free();
        }
        if (f != nullptr) {
            f->free();
        }
    }


    void put(int il, int which, const ggml_tensor * t) {
        if (t == nullptr) {
            throw std::runtime_error(format("LLAMA_STEP: layer %d lacks a weight", il));
        }
        std::vector<uint8_t> raw, buf;
        const ggml_type type = which <= DS1_OUTPUT ? GGML_TYPE_Q8_0 : GGML_TYPE_F32;
        const void * data = t->data;
        if (!ggml_backend_buffer_is_host(t->buffer)) {
            if (type == GGML_TYPE_Q8_0) {
                if (t->type != type) {
                    throw std::runtime_error(format("LLAMA_STEP: %s has to be Q8_0, see LLAMA_LOAD_Q8", t->name));
                }
                f->put(il, which, t, nullptr);
                return;
            }
            if (ggml_is_quantized(t->type)) {
                throw std::runtime_error(format("LLAMA_STEP: %s is quantized", t->name));
            }
            raw.resize(ggml_nbytes(t));
            ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
            data = raw.data();
        }
        f->put(il, which, t, llama_tensor_as(type, t->type, data, t->ne[0], ggml_nrows(t), buf));
    }

    impl(const llama_model & m, const llama_cparams & cp, const std::vector<ggml_backend_t> & backends, const llama_heads & h) :
            model(static_cast<const llama_model_deepseek41 &>(m)), cparams(cp), heads(h) {
        const int64_t t0 = ggml_time_us();
        const auto & hp = model.hparams;
        if (backends.size() != DS1_CARDS || hp.n_embd != 5120 || hp.dsv4_hc_mult != 4 || hp.dsv4_hc_sinkhorn_iters != 20 || hp.n_expert != 384 || hp.n_expert_used() != 6 ||
                hp.router_bias_on_logits || hp.expert_weights_scale != 1.5f || !hp.expert_weights_norm || hp.n_swa != 128 || model.vocab.n_tokens() != 129280 || cp.n_seq_max != 1) {
            throw std::runtime_error("LLAMA_STEP: made for DeepSeek V4.1 Flash on four cards, one sequence");
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backends[0]));
        auto get = (const ggml_ds1_iface * (*)()) ggml_backend_reg_get_proc_address(reg, "ggml_backend_ds1");
        const ggml_ds1_iface * api = get ? get() : nullptr;
        if (api == nullptr) {
            throw std::runtime_error("LLAMA_STEP: not supported by the backend");
        }
        const int n_layer = (int) model.layers.size();
        layers.assign(n_layer, {});
        std::map<int, int> src_of; // the order of llama-heads.cpp
        for (int il = 0; il < n_layer; ++il) {
            const auto & l = model.layers[il];
            ggml_ds1_layer & y = layers[il];
            y.home = -1;
            for (int k = 0; k < DS1_CARDS; ++k) {
                if (ggml_backend_get_device(backends[k]) == model.dev_layer(il)) {
                    y.home = k;
                }
            }
            if (y.home < 0) {
                throw std::runtime_error(format("LLAMA_STEP: layer %d is not on a card", il));
            }
            y.src    = -1;
            y.ratio  = hp.dsv4_compress_ratios[il];
            y.engram = model.engram_index(il);
            if (y.engram >= DS1_ENG || (y.ratio != 0 && y.ratio != 1 && y.ratio != 2)) {
                throw std::runtime_error("LLAMA_STEP: other layers");
            }
            if (y.ratio != 0) {
                const int src = hp.dsv41_kv_src[il];
                if (!src_of.count(src)) {
                    const int n = (int) src_of.size();
                    if (n >= DS1_SRC) {
                        throw std::runtime_error("LLAMA_STEP: too many sources of compressed rows");
                    }
                    src_of[src] = n;
                    ratio.push_back(y.ratio);
                }
                y.src    = src_of[src];
                y.fresh  = src == il;
                y.choose = hp.dsv41_topk_src[il] == il;
                if (hp.dsv41_cand_src == il) {
                    cand = y.src;
                }
            }
            const ggml_tensor * sb[4] = { l.hc_attn_scale, l.hc_attn_base, l.hc_ffn_scale, l.hc_ffn_base };
            for (int i = 0; i < 4; ++i) {
                float * dst = i % 2 ? y.hc_base[i/2] : y.hc_scale[i/2];
                if (sb[i]->type != GGML_TYPE_F32 || ggml_nelements(sb[i]) != (i % 2 ? 24 : 3)) {
                    throw std::runtime_error("LLAMA_STEP: hyper-connections of another kind");
                }
                ggml_backend_tensor_get(sb[i], dst, 0, ggml_nbytes(sb[i]));
            }
        }
        ggml_ds1_setup s = {};
        s.n_layer = n_layer;
        s.n_src   = (int) src_of.size();
        s.layers  = layers.data();
        for (int k = 0; k < DS1_CARDS; ++k) {
            s.backend[k] = backends[k];
        }
        if (!api->init(&s)) {
            throw std::runtime_error("LLAMA_STEP: no memory on the cards");
        }
        f = api;
        for (int il = 0; il < n_layer; ++il) {
            const auto & l = model.layers[il];
            put(il, DS1_Q_A,       l.wq_a);
            put(il, DS1_KV,        l.wkv);
            put(il, DS1_SH_DOWN,   l.ffn_down_shexp);
            put(il, DS1_Q_NORM,    l.attn_q_a_norm);
            put(il, DS1_KV_NORM,   l.attn_kv_norm);
            put(il, DS1_ATTN_NORM, l.attn_norm);
            put(il, DS1_FFN_NORM,  l.ffn_norm);
            put(il, DS1_HC_ATTN,   l.hc_attn_fn);
            put(il, DS1_HC_FFN,    l.hc_ffn_fn);
            put(il, DS1_ROUTER,    l.ffn_gate_inp);
            put(il, DS1_BIAS,      l.ffn_exp_probs_b);
            if (layers[il].fresh) {
                put(il, DS1_C_KV,     l.attn_comp_wkv);
                put(il, DS1_C_NORM,   l.attn_comp_norm);
                put(il, DS1_I_K,      l.indexer_attn_k);
                put(il, DS1_I_K_NORM, l.indexer_k_norm);
                if (layers[il].ratio == 2) {
                    put(il, DS1_C_GATE, l.attn_comp_wgate);
                }
            }
            if (layers[il].choose) {
                put(il, DS1_I_PROJ, l.indexer_proj);
            }
            if (layers[il].engram >= 0) {
                put(il, DS1_ENG_KV,   l.engram_kv);
                put(il, DS1_ENG_GATE, l.engram_gate);
            }
        }
        put(-1, DS1_OUT_NORM, model.output_norm);
        put(-1, DS1_OUTPUT,   model.output);
#if defined(__linux__)
        if (ggml_backend_buffer_is_host(model.tok_embd->buffer)) { // from a disk every new token would wait for its row
            const uintptr_t a = (uintptr_t) model.tok_embd->data/4096*4096;
            if (mlock((void *) a, (uintptr_t) model.tok_embd->data + ggml_nbytes(model.tok_embd) - a) != 0) {
                LLAMA_LOG_WARN("%s: the token table does not stay in memory: %s\n", __func__, strerror(errno));
            }
        }
#endif
        embd.resize(5120);
        for (auto & e : eng) {
            e.resize(6144);
        }
        LLAMA_LOG_INFO("%s: single tokens without a graph, %.0f MiB of each card, ready in %.1f s\n", __func__, s.size/1024.0/1024.0, (ggml_time_us() - t0)/1e6);

        auto get_batch = (const ggml_ds1_batch_iface * (*)()) ggml_backend_reg_get_proc_address(reg, "ggml_backend_ds1_batch");
        if (llama_step::batches_wanted() && cp.n_rs_seq == 0 && get_batch && model.tok_embd->type == GGML_TYPE_Q8_0 && (hp.ple_n_heads == 0 || model.per_layer_tok_embd->type == GGML_TYPE_Q5_K)) {
            const char * e = getenv("LLAMA_STEP_LANES");
            const int lanes = e ? atoi(e) : std::min(4u, std::max(1u, cp.n_ubatch/1536)), n = GGML_PAD((cp.n_ubatch + lanes - 1)/lanes, 32);
            fb = get_batch();
            if (!fb->init(n, lanes)) {
                throw std::runtime_error("LLAMA_STEP_BATCH: no memory on the cards");
            }
            LLAMA_LOG_INFO("%s: batches without a graph, %d x %d tokens, %.0f MiB of each card\n", __func__, lanes, n, fb->size()/1024.0/1024.0);
        }
    }

    void bind(const llama_kv_cache_dsv4_context & mctx) {
        ggml_init_params p = { ggml_tensor_overhead()*32*(layers.size() + 1), nullptr, true };
        ggml_context_ptr ctx(ggml_init(p));
        if (mctx.get_raw()->get_k(ctx.get(), 0)->data == bound_at) {
            return;
        }
        for (int il = 0; il < (int) layers.size(); ++il) {
            ggml_ds1_layer & y = layers[il];
            const ggml_tensor * w = mctx.get_raw()->get_k(ctx.get(), il);
            GGML_ASSERT(w->type == GGML_TYPE_F16 && w->nb[2] == 1024);
            y.window = w->data;
            if (y.fresh) {
                const auto * comp  = y.ratio == 2 ? mctx.get_csa()       : mctx.get_hca();
                const auto * state = y.ratio == 2 ? mctx.get_csa_state() : mctx.get_hca_state();
                const ggml_tensor * r = comp->get_k(ctx.get(), mctx.get_comp_read_layer(il)), * a = state->get_kv_all(ctx.get(), il), * b = state->get_score_all(ctx.get(), il);
                GGML_ASSERT(r->type == GGML_TYPE_F16 && r->nb[2] == 1280 && a->type == GGML_TYPE_F32 && a->ne[0] == 512 && a->nb[1] == 2048 && b->type == GGML_TYPE_F32 && b->nb[1] == 2048);
                y.rows        = r->data;
                y.state_kv    = a->data;
                y.state_score = b->data;
            }
        }
        bound_at = layers[0].window;
        f->caches(layers.data());
    }

    void rope(bool comp, int32_t pos, float (*cs)[2]) const { // as in da_rope() of gcn-da.cu
        const auto & hp = model.hparams;
        const float base = comp ? hp.dsv4_compress_rope_base : cparams.rope_freq_base, scale = comp ? cparams.rope_freq_scale : 1.0f, ext = comp ? cparams.yarn_ext_factor : 0.0f;
        float low = 0.0f, high = 0.0f;
        if (ext != 0.0f) {
            auto dim = [&](float beta) { return 64.0f*logf(cparams.n_ctx_orig_yarn/(beta*2.0f*(float) M_PI))/(2.0f*logf(base)); };
            low  = std::max(0.0f, floorf(dim(cparams.yarn_beta_fast)));
            high = std::min(63.0f, ceilf(dim(cparams.yarn_beta_slow)));
        }
        const float attn = ext > 0.0f && scale < 1.0f ? 1.0f/(1.0f + 0.1f*logf(1.0f/scale)) : 1.0f;
        for (int k = 0; k < 32; ++k) {
            const float te = pos*powf(base, -(2*k)/64.0f);
            float th = te*scale, m = attn;
            if (ext != 0.0f) {
                const float mix = (1.0f - std::min(1.0f, std::max(0.0f, (k - low)/std::max(0.001f, high - low))))*ext;
                th = th*(1.0f - mix) + te*mix;
                m *= 1.0f + 0.1f*logf(1.0f/scale);
            }
            cs[k][0] = cosf(th)*m;
            cs[k][1] = sinf(th)*m;
        }
    }
};

llama_step::llama_step(const llama_model & model, const llama_cparams & cparams, const std::vector<ggml_backend_t> & backends, const llama_heads & heads) :
    pimpl(new impl(model, cparams, backends, heads)) {
}

llama_step::~llama_step() = default;

bool llama_step::batches() const {
    return pimpl->fb != nullptr;
}

// LLAMA_STEP_IMAGES=0: images go through the graph, for comparisons
static bool step_images() {
    static const bool on = getenv("LLAMA_STEP_IMAGES") == nullptr || atoi(getenv("LLAMA_STEP_IMAGES")) != 0;
    return on;
}

bool llama_step::takes(const llama_batch & batch) const {
    if ((batch.embd && !step_images()) || pimpl->fb == nullptr || (batch.token == nullptr) == (batch.embd == nullptr) || batch.pos == nullptr || batch.n_seq_id == nullptr) {
        return false;
    }
    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        if (batch.n_seq_id[i] != 1 || batch.seq_id[i][0] != batch.seq_id[0][0] || batch.pos[i] != batch.pos[0] + i) {
            return false;
        }
    }
    return true;
}

bool llama_step::takes(const llama_ubatch & ubatch, const llama_kv_cache_dsv4_context & mctx) const {
    if ((ubatch.n_tokens != 1 && pimpl->fb == nullptr) || (ubatch.token == nullptr) == (ubatch.embd == nullptr) || (ubatch.embd && (!step_images() || pimpl->fb == nullptr || ubatch.is_mixed() || ubatch.n_tokens > DS1_VECS)) || ubatch.pos == nullptr || ubatch.n_seq_id[0] != 1 || !pimpl->heads.takes(ubatch)) {
        return false;
    }
    for (const int r : pimpl->ratio) {
        if (ubatch.n_tokens == 1 && (ubatch.pos[0] + 1)/r > DS1_ROWS) {
            return false;
        }
    }
    for (const auto * p : { &mctx.get_csa_plan(), &mctx.get_hca_plan() }) {
        if (!p->state_restore_src_idxs.empty() || !p->state_snapshot_src_idxs.empty()) {
            return false;
        }
    }
    return true;
}

void llama_step::run_batch(const llama_ubatch & ubatch, const llama_kv_cache_dsv4_context & mctx, float * logits, const bool more) {
    impl & d = *pimpl;
    const int64_t t0 = ggml_time_us();
    const auto & model = d.model;
    d.bind(mctx);
    ggml_ds1_batch b = {};
    b.n_tokens = (int32_t) ubatch.n_tokens;
    b.pos      = ubatch.pos[0];
    b.token    = ubatch.token;
    b.vec      = ubatch.embd;
    b.embd     = model.tok_embd->data;
    GGML_ASSERT(ggml_backend_buffer_is_host(model.tok_embd->buffer));
    std::vector<int32_t> cells, out;
    mctx.get_raw()->get_cells(ubatch.seq_id[0][0], b.pos - (DS1_WIN - 1), DS1_WIN - 1 + b.n_tokens, cells);
    b.cells    = cells.data();
    b.n_state  = 1;
    for (int i = 0; i < DS1_SRC; ++i) {
        b.srow_prev[i] = -1;
        if (i < (int) d.ratio.size() && d.ratio[i] == 2) {
            b.n_state      = mctx.get_csa_state()->get_state_size();
            b.srow_prev[i] = b.pos % 2 ? (b.pos - 1) % b.n_state : -1;
        }
    }
    for (int i = 0; i < b.n_tokens; ++i) {
        GGML_ASSERT(cells[DS1_WIN - 1 + i] >= 0);
        if (logits && ubatch.output[i]) {
            out.push_back(i);
        }
    }
    b.n_out   = (int32_t) out.size();
    b.out     = out.data();
    b.logits  = logits;
    static const int n_blind = getenv("LLAMA_STEP_BLIND") ? atoi(getenv("LLAMA_STEP_BLIND")) : 2048;
    b.n_blind = n_blind;
    b.more    = more;
    if (model.hparams.ple_n_heads > 0 && ubatch.token) {
        std::vector<llama_token> prev;
        mctx.get_raw()->get_prev_tokens(ubatch, model.hparams.ple_ngram_size - 1, prev);
        std::vector<int32_t> ids[DS1_ENG];
        for (int i = 0; i < DS1_ENG; ++i) {
            if (std::any_of(d.layers.begin(), d.layers.end(), [&](const ggml_ds1_layer & l) { return l.engram == i; })) {
                model.engram_hash(i, ubatch, prev, ids[i]);
                if (model.embd_rows) {
                    model.embd_rows->ahead(ids[i].data(), ids[i].size());
                }
            }
        }
        for (int i = 0; i < DS1_ENG; ++i) {
            if (ids[i].empty()) {
                continue;
            }
            uint8_t * dst = (uint8_t *) d.fb->rows(i);
            if (model.embd_rows) {
                model.embd_rows->get_raw(ids[i].data(), ids[i].size(), dst);
            } else {
                const ggml_tensor * w = model.per_layer_tok_embd;
                GGML_ASSERT(ggml_backend_buffer_is_host(w->buffer));
                for (size_t j = 0; j < ids[i].size(); ++j) {
                    memcpy(dst + j*w->nb[1], (const uint8_t *) w->data + (size_t) ids[i][j]*w->nb[1], w->nb[1]);
                }
            }
        }
    }
    const int64_t t1 = ggml_time_us();
    if (!d.fb->batch(&b)) {
        GGML_ABORT("LLAMA_STEP: the experts and the heads are not on the cards");
    }
    d.nb_run  += b.n_tokens;
    d.tb_host += t1 - t0;
    d.tb_run  += ggml_time_us() - t0;
}

void llama_step::run(const llama_ubatch & ubatch, const llama_kv_cache_dsv4_context & mctx, float * logits, const bool more) {
    impl & d = *pimpl;
    if (ubatch.n_tokens > 1 || ubatch.embd) {
        run_batch(ubatch, mctx, logits, more);
        return;
    }
    finish();
    const int64_t t0 = ggml_time_us();
    const auto & model = d.model;
    d.bind(mctx);
    ggml_ds1_token t = {};
    const llama_pos pos = ubatch.pos[0];
    t.pos = pos;
    std::vector<int32_t> cells;
    mctx.get_raw()->get_cells(ubatch.seq_id[0][0], pos - (DS1_WIN - 1), DS1_WIN, cells);
    memcpy(t.cells, cells.data(), sizeof(t.cells));
    GGML_ASSERT(t.cells[DS1_WIN - 1] >= 0);
    int first = pos;
    for (int i = 0; i < DS1_SRC; ++i) {
        t.vis[i] = 0;
        t.row[i] = t.srow[i] = t.srow_prev[i] = -1;
        if (i < (int) d.ratio.size()) {
            const int r = d.ratio[i];
            t.vis[i] = (pos + 1)/r;
            if ((pos + 1) % r == 0) {
                t.row[i] = pos/r;
            }
            if (r == 2) {
                const auto * state = mctx.get_csa_state();
                t.srow[i]      = pos % state->get_state_size();
                t.srow_prev[i] = pos % 2 ? (pos - 1) % state->get_state_size() : -1;
                first = pos/2*2;
            }
        }
    }
    d.rope(false, pos,   t.cs[0]);
    d.rope(true,  pos,   t.cs[1]);
    d.rope(true,  first, t.cs[2]); // a row for each token: this one
    const ggml_tensor * e = model.tok_embd;
    GGML_ASSERT(ggml_backend_buffer_is_host(e->buffer));
    ggml_get_type_traits(e->type)->to_float((const char *) e->data + (size_t) ubatch.token[0]*e->nb[1], d.embd.data(), 5120);
    t.embd = d.embd.data();
    if (model.hparams.ple_n_heads > 0) {
        std::vector<llama_token> prev;
        mctx.get_raw()->get_prev_tokens(ubatch, model.hparams.ple_ngram_size - 1, prev);
        std::vector<int32_t> ids[DS1_ENG], all;
        for (int i = 0; i < DS1_ENG; ++i) {
            if (std::any_of(d.layers.begin(), d.layers.end(), [&](const ggml_ds1_layer & l) { return l.engram == i; })) {
                model.engram_hash(i, ubatch, prev, ids[i]);
                all.insert(all.end(), ids[i].begin(), ids[i].end());
            }
        }
        if (model.embd_rows) {
            model.embd_rows->ahead(all.data(), all.size());
        }
        for (int i = 0; i < DS1_ENG; ++i) {
            if (ids[i].empty()) {
                continue;
            }
            if (model.embd_rows) {
                model.embd_rows->get(ids[i].data(), ids[i].size(), d.eng[i].data());
            } else {
                const ggml_tensor * w = model.per_layer_tok_embd;
                GGML_ASSERT(ggml_backend_buffer_is_host(w->buffer));
                for (size_t j = 0; j < ids[i].size(); ++j) {
                    ggml_get_type_traits(w->type)->to_float((const char *) w->data + (size_t) ids[i][j]*w->nb[1], d.eng[i].data() + j*w->ne[0], w->ne[0]);
                }
            }
            t.eng[i] = d.eng[i].data();
        }
    }
    t.logits = logits;
    static const char * dump = getenv("LLAMA_STEP_DUMP");
    if (dump && d.dump.empty()) {
        d.dump.resize(d.layers.size()*2*4*5120);
        d.dump_ids.resize(d.layers.size()*12);
        d.f->dump(d.dump.data(), d.dump_ids.data());
    }
    const int64_t t1 = ggml_time_us();
    if (!d.f->run(&t)) {
        GGML_ABORT("LLAMA_STEP: the experts and the heads are not on the cards");
    }
    d.n_run++;
    d.t_host += t1 - t0;
    d.t_run  += ggml_time_us() - t0;
    if (dump) {
        std::ofstream o(dump, std::ios::binary | std::ios::app);
        o.write((const char *) d.dump.data(),     d.dump.size()*4);
        o.write((const char *) d.dump_ids.data(), d.dump_ids.size()*4);
    }
}

void llama_step::finish() {
    if (pimpl->fb != nullptr) {
        pimpl->fb->sync();
    }
}

void llama_step::reset() {
    finish();
    pimpl->f->reset();
}
