#pragma once

#include "ggml-backend.h"

#include <memory>
#include <vector>

struct llama_cparams;
struct llama_model;
struct llama_ubatch;
class  llama_heads;
class  llama_kv_cache_dsv4_context;

// Single tokens of deepseek41 without a graph, one kernel on each of four cards, see gcn-ds1.h. LLAMA_STEP=1 turns it on, needs LLAMA_HEADS and LLAMA_MOE_TIER
class llama_step {
public:
    static bool wanted();

    llama_step(const llama_model & model, const llama_cparams & cparams, const std::vector<ggml_backend_t> & backends, const llama_heads & heads);
    ~llama_step();

    bool takes(const llama_ubatch & ubatch, const llama_kv_cache_dsv4_context & mctx) const;

    // the cards have nothing else to do and the cells of the token are applied. logits: [n_vocab] or nullptr
    void run(const llama_ubatch & ubatch, const llama_kv_cache_dsv4_context & mctx, float * logits);
    void reset();

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
