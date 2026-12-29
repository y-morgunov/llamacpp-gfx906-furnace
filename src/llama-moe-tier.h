#pragma once

#include "ggml-backend.h"

#include <memory>
#include <vector>

struct llama_model;
struct llm_graph_context;

// The experts of deepseek41 on all cards and in host memory, see gcn-tier.h. LLAMA_MOE_TIER=<MiB of each card, with commas> turns it on.
//   LLAMA_MOE_TIER_COUNTS  uses of the experts, a line for each layer: the layer, then a number for each expert
//   LLAMA_MOE_TIER_STORE   a file in shared memory for the experts that are not on the cards, it is kept between runs
//   LLAMA_MOE_TIER_RING    MiB of a card for experts on their way, LLAMA_MOE_TIER_PART: of a part of it
//   LLAMA_MOE_TIER_BLIND   batches from this size on get all missing experts and do not wait for the ids
//   LLAMA_MOE_TIER_WINDOW  experts of tokens that a card has in work at a time
class llama_moe_tier {
public:
    static bool wanted();

    llama_moe_tier(const llama_model & model, const std::vector<ggml_backend_t> & backends, int n_ubatch);
    ~llama_moe_tier();

    // [n_embd, n_tokens] sum of the experts, nullptr if the layer is not here
    ggml_tensor * build(const llm_graph_context & g, int il, ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * weights) const;

    // tokens of the prompt after this batch
    // the result has the output of the shared expert too
    bool has_shared(int il) const;

    void more(int64_t n_tokens) const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
