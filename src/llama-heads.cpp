#include "llama-heads.h"

#include "llama-cparams.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-kv-cache-dsv4.h"
#include "llama-model.h"

#include "../ggml/src/ggml-cuda/gcn-heads.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <thread>

bool llama_heads::wanted() {
    const char * v = getenv("LLAMA_HEADS");
    return v != nullptr && *v != '\0' && strcmp(v, "0") != 0;
}

struct llama_heads::impl {
    const ggml_heads_iface * f = nullptr;
    std::vector<ggml_backend_t>   backends;
    std::vector<int>              home; // by layer
    std::vector<ggml_heads_layer> layers;
    std::vector<int>              ratio; // of the sources
    int  n_window = 0;
    bool single = false;

    ~impl() {
        if (f != nullptr) {
            f->free();
        }
    }

    // a matrix as Q8_0 or F32
    static const void * as(ggml_type type, const ggml_tensor * t, std::vector<uint8_t> & buf) {
        if (t->type == type) {
            return t->data;
        }
        const int64_t K = t->ne[0], R = ggml_nrows(t);
        const size_t  row = ggml_row_size(type, K), src = ggml_row_size(t->type, K);
        buf.resize(row*R);
        std::atomic<int64_t> next{0};
        std::vector<std::thread> v;
        for (unsigned i = 0; i < std::max(1u, std::thread::hardware_concurrency()/2); ++i) {
            v.emplace_back([&]() {
                std::vector<float> x(K);
                for (int64_t r0; (r0 = next.fetch_add(32)) < R; ) {
                    for (int64_t r = r0; r < std::min(R, r0 + 32); ++r) {
                        const char * p = (const char *) t->data + r*src;
                        if (t->type == GGML_TYPE_F32) {
                            memcpy(x.data(), p, K*sizeof(float));
                        } else {
                            ggml_get_type_traits(t->type)->to_float(p, x.data(), K);
                        }
                        if (type == GGML_TYPE_F32) {
                            memcpy(buf.data() + r*row, x.data(), row);
                        } else {
                            ggml_quantize_chunk(type, x.data(), buf.data() + r*row, 0, 1, K, nullptr);
                        }
                    }
                }
            });
        }
        for (auto & h : v) {
            h.join();
        }
        return buf.data();
    }

    impl(const llama_model & model, const llama_cparams & cparams, const std::vector<ggml_backend_t> & be) : backends(be) {
        const int64_t t0 = ggml_time_us();
        const auto & hp = model.hparams;
        if (backends.size() != HEADS_CARDS || hp.n_embd != 5120 || hp.n_head() != 64 || hp.n_embd_head_k() != 512 || hp.n_rot() != 64 || hp.n_lora_q != 1280 ||
                hp.dsv4_o_group_count != 8 || hp.dsv4_o_lora_rank != 1024 || hp.n_swa != 128 || hp.indexer_head_size != 128 || hp.indexer_n_head != 32 || hp.indexer_top_k != 512) {
            throw std::runtime_error("LLAMA_HEADS: made for DeepSeek V4.1 Flash on four cards");
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backends[0]));
        auto get = (const ggml_heads_iface * (*)()) ggml_backend_reg_get_proc_address(reg, "ggml_backend_heads");
        if (get == nullptr) {
            throw std::runtime_error("LLAMA_HEADS: not supported by the backend");
        }
        n_window = hp.n_swa - 1;
        single   = cparams.n_seq_max == 1 && cparams.flash_attn;
        const int n_layer = (int) model.layers.size();
        home.assign(n_layer, -1);
        layers.assign(n_layer, {});
        ggml_heads_setup s = {};
        std::map<int, int> src_of;
        for (int il = 0; il < n_layer; ++il) {
            for (int k = 0; k < HEADS_CARDS; ++k) {
                if (ggml_backend_get_device(backends[k]) == model.dev_layer(il)) {
                    home[il] = k;
                }
            }
            if (home[il] < 0) {
                throw std::runtime_error(format("LLAMA_HEADS: layer %d is not on a card", il));
            }
            ggml_heads_layer & l = layers[il];
            const int  r    = hp.dsv4_compress_ratios[il];
            const bool comp = r != 0;
            l.src = -1;
            if (comp) {
                const int src = hp.dsv41_kv_src[il];
                if (!src_of.count(src)) {
                    const int n = (int) src_of.size();
                    if (n >= HEADS_SRC) {
                        throw std::runtime_error("LLAMA_HEADS: too many sources of compressed rows");
                    }
                    src_of[src]  = n;
                    s.n_rows[n]  = cparams.n_ctx_seq/r + 1;
                    ratio.push_back(r);
                }
                l.src    = src_of[src];
                l.fresh  = src == il;
                l.choose = hp.dsv41_topk_src[il] == il;
                l.blocks = !l.choose || hp.dsv41_cand_src < 0 ? 0 : hp.dsv41_cand_src == il ? 1 : hp.dsv41_cand_src < il ? 2 : 0;
                if (l.blocks && (hp.dsv41_cand_block_size != 8 || hp.dsv41_cand_topk_blocks != 2048)) {
                    throw std::runtime_error("LLAMA_HEADS: other blocks of candidates");
                }
            }
            l.scale       = 1.0f/sqrtf(512.0f);
            l.base        = comp ? hp.dsv4_compress_rope_base : cparams.rope_freq_base;
            l.freq_scale  = comp ? cparams.rope_freq_scale : 1.0f;
            l.ext_factor  = comp ? cparams.yarn_ext_factor : 0.0f;
            l.attn_factor = l.ext_factor > 0.0f && l.freq_scale < 1.0f ? 1.0f/(1.0f + 0.1f*logf(1.0f/l.freq_scale)) : 1.0f;
            if (l.ext_factor != 0.0f) {
                auto dim = [&](float beta) { return 64.0f*logf(cparams.n_ctx_orig_yarn/(beta*2.0f*(float) M_PI))/(2.0f*logf(l.base)); };
                l.low  = std::max(0.0f, floorf(dim(cparams.yarn_beta_fast)));
                l.high = std::min(63.0f, ceilf(dim(cparams.yarn_beta_slow)));
            }
            ggml_backend_tensor_get(model.layers[il].attn_sinks, l.sinks, 0, sizeof(l.sinks));
        }
        s.n_cards  = HEADS_CARDS;
        s.n_layer  = n_layer;
        s.n_src    = (int) src_of.size();
        s.n_tokens = cparams.n_ubatch;
        s.layers   = layers.data();
        for (int k = 0; k < HEADS_CARDS; ++k) {
            s.backend[k] = backends[k];
        }
        const ggml_heads_iface * api = get();
        if (!api->init(&s)) {
            throw std::runtime_error("LLAMA_HEADS: no memory on the cards");
        }
        f = api;
        std::vector<uint8_t> buf;
        for (int il = 0; il < n_layer; ++il) {
            const auto & l = model.layers[il];
            const ggml_tensor * w[HEADS_WEIGHTS] = { l.wq_b, l.wo_a, l.wo_b, l.indexer_attn_q_b };
            for (int i = 0; i < HEADS_WEIGHTS; ++i) {
                if (i == HEADS_I_B && !layers[il].choose) {
                    continue;
                }
                std::vector<uint8_t> own;
                const void * data;
                const ggml_type type = i == HEADS_I_B ? GGML_TYPE_F32 : GGML_TYPE_Q8_0;
                if (ggml_backend_buffer_is_host(w[i]->buffer)) {
                    data = as(type, w[i], buf);
                } else if (!ggml_is_quantized(w[i]->type)) { // small ones may be on a card
                    ggml_tensor t = *w[i];
                    own.resize(ggml_nbytes(w[i]));
                    ggml_backend_tensor_get(w[i], own.data(), 0, own.size());
                    t.data = own.data();
                    data = as(type, &t, buf);
                } else {
                    throw std::runtime_error(format("LLAMA_HEADS: %s has to be in host memory", w[i]->name));
                }
                f->put(il, i, data);
            }
        }
        LLAMA_LOG_INFO("%s: attention on %d cards, %.0f MiB of each, ready in %.1f s\n", __func__, HEADS_CARDS, s.size/1024.0/1024.0, (ggml_time_us() - t0)/1e6);
    }
};

llama_heads::llama_heads(const llama_model & model, const llama_cparams & cparams, const std::vector<ggml_backend_t> & backends) :
    pimpl(new impl(model, cparams, backends)) {
}

llama_heads::~llama_heads() = default;

bool llama_heads::fresh (int il) const { return pimpl->layers[il].fresh;  }
bool llama_heads::choose(int il) const { return pimpl->layers[il].choose; }

bool llama_heads::takes(const llama_ubatch & ubatch) const {
    if (!pimpl->single || ubatch.n_seqs_unq > 1) {
        return false;
    }
    // graphs are reserved without positions
    if (ubatch.pos == nullptr || (ubatch.n_tokens > 1 && ubatch.pos[0] == ubatch.pos[1])) {
        return ubatch.pos == nullptr || std::all_of(ubatch.pos, ubatch.pos + ubatch.n_tokens, [&](llama_pos p) { return p == ubatch.pos[0]; });
    }
    for (uint32_t i = 1; i < ubatch.n_tokens; ++i) {
        if (ubatch.pos[i] != ubatch.pos[0] + (llama_pos) i) {
            return false;
        }
    }
    return true;
}

ggml_tensor * llama_heads::build(const llm_graph_context & g, int il, ggml_tensor * qr, ggml_tensor * window, ggml_tensor * comp, ggml_tensor * iw) const {
    ggml_tensor * args[4] = { qr, window, comp, iw };
    ggml_tensor * res = ggml_custom_4d(g.ctx0, GGML_TYPE_F32, 5120, qr->ne[1], 1, 1, args, 4, nullptr, 1, const_cast<char *>("ggml_internal_heads"));
    res->op_params[GGML_INTERNAL_OP_PARAMS] = il;
    ggml_backend_sched_set_tensor_backend(g.sched, res, pimpl->backends[pimpl->home[il]]);
    return res;
}

void llama_heads::batch(const llama_kv_cache_dsv4_context & mctx, const llama_ubatch & ubatch) const {
    const int n = (int) ubatch.n_tokens;
    GGML_ASSERT(takes(ubatch));
    const llama_pos p0 = ubatch.pos[0];
    std::vector<int32_t> cells;
    mctx.get_raw()->get_cells(ubatch.seq_id[0][0], p0 - pimpl->n_window, pimpl->n_window + n, cells);
    for (int i = 0; i < n; ++i) {
        GGML_ASSERT(cells[pimpl->n_window + i] >= 0);
    }
    std::vector<int32_t> vis[HEADS_SRC];
    ggml_heads_batch b = {};
    b.n_tokens = n;
    b.cells    = cells.data();
    b.pos      = ubatch.pos;
    for (size_t i = 0; i < pimpl->ratio.size(); ++i) {
        const int r = pimpl->ratio[i];
        for (int t = 0; t < n; ++t) {
            vis[i].push_back((p0 + t + 1)/r);
        }
        b.vis[i]   = vis[i].data();
        b.first[i] = p0/r;
        b.n_new[i] = (p0 + n)/r - p0/r;
    }
    pimpl->f->batch(&b);
}

void llama_heads::reset() const {
    pimpl->f->reset();
}
