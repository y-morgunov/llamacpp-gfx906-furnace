#pragma once
// Attention of deepseek41 on four cards: interface between llama-heads.cpp and gcn-heads.cu.
// Every card has 16 of the 64 heads, its rows of the matrices around them and a copy of the compressed rows. The card of a layer sends the reduced
// queries and the window, the cards exchange the chosen keys and the outputs of their heads, and each sends its rows of the result.
#include "ggml-backend.h"
#include <cstddef>
#include <cstdint>

#define HEADS_CARDS 4
#define HEADS_SRC   8

enum ggml_heads_weight { HEADS_Q_B, HEADS_O_A, HEADS_O_B, HEADS_I_B, HEADS_WEIGHTS };

struct ggml_heads_layer {
    int   src;          // compressed rows that it reads, -1: window only
    bool  fresh;        // they get new rows here
    bool  choose;       // keys are chosen here, the layers after it take the same
    int   blocks;       // of keys: 1: chosen here too, 2: only keys of the chosen ones
    float scale;        // of the scores
    float base, freq_scale, ext_factor, attn_factor, low, high; // rope, the same for all layers with src < 0 and for all others
    float sinks[64];
};

struct ggml_heads_setup {
    int            n_cards, n_layer, n_src;
    ggml_backend_t backend[HEADS_CARDS];
    int            n_tokens;           // the largest batch
    int64_t        n_rows[HEADS_SRC];
    int            home[HEADS_SRC];    // card with the cache of these rows
    void *         rows[HEADS_SRC];    // the cache: its card needs no copy
    const ggml_heads_layer * layers;
    size_t         size;               // out: bytes of a card
};

struct ggml_heads_batch {
    int             n_tokens;
    const int32_t * cells;             // [127 + n_tokens] of the window cache, -1: none
    const int32_t * pos;
    const int32_t * vis[HEADS_SRC];    // [n_tokens] compressed rows that can be seen
    int64_t         first[HEADS_SRC];  // new rows start here
    int64_t         n_new[HEADS_SRC];
};

struct ggml_heads_iface {
    bool (*init)(ggml_heads_setup * s);
    void (*put)(int il, int which, const void * data); // a whole matrix, Q8_0; HEADS_I_B: F32
    void (*batch)(const ggml_heads_batch * b);         // before its graph
    void (*reset)();                                   // the caches have changed, not by a batch
    void (*free)();
};
