#pragma once

#include "llama.h"

#include "ggml-backend.h"

#include <memory>
#include <vector>

struct llama_cparams;
struct llama_model;
struct llama_ubatch;
class  llama_heads;
class  llama_kv_cache_dsv4_context;

// deepseek41 without a graph on four cards, see gcn-ds1.h: single tokens and batches. LLAMA_STEP=1 turns it on, needs LLAMA_HEADS and LLAMA_MOE_TIER.
// LLAMA_STEP_BATCH=0: batches as graphs
class llama_step {
public:
    static bool wanted();

    llama_step(const llama_model & model, const llama_cparams & cparams, const std::vector<ggml_backend_t> & backends, const llama_heads & heads);
    ~llama_step();

    static bool batches_wanted();

    bool batches() const;
    bool takes(const llama_batch & batch) const; // before it is split
    bool takes(const llama_ubatch & ubatch, const llama_kv_cache_dsv4_context & mctx) const;

    // the cards have nothing else to do and the cells of the tokens are applied. logits: [n_outputs][n_vocab] or nullptr
    // more: another batch comes next, a batch without outputs may still be on its way then
    void run(const llama_ubatch & ubatch, const llama_kv_cache_dsv4_context & mctx, float * logits, bool more = false);
    void finish(); // before anything else reads the caches or uses the cards
    void reset();

private:
    void run_batch(const llama_ubatch & ubatch, const llama_kv_cache_dsv4_context & mctx, float * logits, bool more);

    struct impl;
    std::unique_ptr<impl> pimpl;
};
