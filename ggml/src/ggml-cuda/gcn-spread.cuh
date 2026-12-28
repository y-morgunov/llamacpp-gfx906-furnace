#pragma once
#include "gcn-moe4.cuh"

// The missing experts of a layer on several cards, for prompts in which the cards take turns anyway: every link brings its share
// and every card computes with it. The owner of the layer sends the inputs of the experts through host memory and adds the sums.
struct ggml_cuda_spread_part {
    ggml_backend_cuda_context * ctx;
    const uint8_t * gate, * up, * down; // stacks of the card
    const int32_t * places;             // in host memory: expert -> place in the stacks, -1: not on this card
};

struct ggml_cuda_spread {
    std::vector<ggml_cuda_spread_part> parts;
    ggml_cuda_moe_host host = {};
    int64_t at = 0; // tokens that have been started
};

// table: the places of the experts on the card of the layer, as its kernels get them. nullptr: not shared
ggml_cuda_spread * ggml_cuda_spread_find(const void * table);
void ggml_cuda_spread_start(ggml_backend_cuda_context & ctx, const ggml_cuda_moe4_args & a, ggml_cuda_spread & x);
// true: the experts are those of the last start, dst gets the weighted sum of all of them
bool ggml_cuda_spread_finish(ggml_backend_cuda_context & ctx, const void * experts, const float * weights, float * dst, int64_t n_tokens);

bool ggml_backend_cuda_moe_spread(ggml_backend_t backend, const void * table, const ggml_cuda_moe_part * parts, int n, const ggml_cuda_moe_host * host);
void * ggml_backend_cuda_moe_host_alloc(size_t size); // the cards see what the CPU writes while they run
bool ggml_backend_cuda_moe_area(ggml_backend_t backend, void * p, size_t size);
