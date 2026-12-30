#pragma once

#include "ggml-backend.h"

#include <memory>
#include <vector>

struct llama_cparams;
struct llama_model;
struct llama_ubatch;
struct llm_graph_context;
class  llama_kv_cache_dsv4;
class  llama_kv_cache_dsv4_context;

// The attention of deepseek41 with its heads on four cards, see gcn-heads.h. LLAMA_HEADS=1 turns it on. Its large matrices have to be in host memory:
// -ot "attn_(q_b|output_a|output_b)\.weight=CPU"
class llama_heads {
public:
    static bool wanted();

    llama_heads(const llama_model & model, const llama_cparams & cparams, const std::vector<ggml_backend_t> & backends, const llama_kv_cache_dsv4 & kv);
    ~llama_heads();

    // one sequence without gaps
    bool takes(const llama_ubatch & ubatch) const;

    // [n_embd, n_tokens] attention from the reduced queries, the window cache with this batch in it, the compressed rows and the weights of the index heads
    ggml_tensor * build(const llm_graph_context & g, int il, ggml_tensor * qr, ggml_tensor * window, ggml_tensor * comp, ggml_tensor * iw) const;

    bool fresh (int il) const;
    bool choose(int il) const;

    void batch(const llama_kv_cache_dsv4_context & mctx, const llama_ubatch & ubatch) const;
    void reset() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
