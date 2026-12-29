#pragma once
// Experts of deepseek41 on all cards and in host memory: interface between llama-moe-tier.cpp and gcn-tier.cu.
// A part of the experts of every layer stays on the cards, spread over them; the others are in pinned memory only. Every card computes the ones it has and
// its share of the missing ones for all tokens, the card of the layer adds the sums.
#include "ggml-backend.h"
#include <cstddef>
#include <cstdint>

#define MOE_TIER_CARDS   4
#define MOE_TIER_EXPERTS 384
#define MOE_TIER_SIDES   2    // an expert in host memory is in two parts, each next to other cards

struct ggml_moe_tier_setup {
    int            n_cards;
    ggml_backend_t backend[MOE_TIER_CARDS];
    int            side[MOE_TIER_CARDS];   // the part of the missing experts that is next to the card
    size_t         arena[MOE_TIER_CARDS];  // bytes to take
    size_t         ring, part;             // bytes of the arena for experts on their way, of a part of it
    int            n_tokens, n_window;     // the largest batch, see ggml_cuda_iq_args
    int            n_layer, min_blind;     // batches of this size do not wait for their expert ids
    size_t         room[MOE_TIER_CARDS];   // out: bytes for experts that stay
};

struct ggml_moe_tier_layer {
    ggml_type       gate_up, down;
    size_t          size;                    // of an expert
    float           limit;                   // of the activation
    const uint8_t * host[MOE_TIER_SIDES][MOE_TIER_EXPERTS]; // nullptr: only on its card
    int8_t          card[MOE_TIER_EXPERTS];  // -1: not on a card
    size_t          at[MOE_TIER_EXPERTS];    // where it is there
    size_t          shared[MOE_TIER_CARDS];  // the shared expert: every card has a part of its hidden units; 0: not here
    float           shared_limit;
};

struct ggml_moe_tier_iface {
    bool   (*init)(ggml_moe_tier_setup * s);
    void   (*put)(int card, size_t at, const void * data, size_t size); // from pinned memory, waits
    void   (*layer)(int il, const ggml_moe_tier_layer * l);
    size_t (*shared_size)();                                            // on a card
    void   (*shared_put)(int card, size_t at, const void * gate, const void * up, const void * down); // whole matrices in Q8_0
    void   (*ready)();                                                  // all layers are known
    void   (*more)(int n);                                              // large batches after the current one
    void   (*counts)(int64_t * hit, int64_t * miss, int64_t * sent);    // uses of experts in small batches, experts sent
    void   (*free)();
    size_t (*expert_size)(ggml_type gate_up, ggml_type down);           // 0: not supported
    size_t (*side_size)(ggml_type gate_up, ggml_type down, int e, int side);
    void   (*pack)(ggml_type gate_up, ggml_type down, const void * gate, const void * up, const void * down_w, void * dst);
};
