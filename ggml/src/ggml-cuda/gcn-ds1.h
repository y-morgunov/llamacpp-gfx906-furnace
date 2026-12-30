#pragma once
// One token of deepseek41 without a graph: interface between llama-step.cpp and gcn-ds1.cu.
// Needs the matrices of gcn-heads.cu and the experts of gcn-tier.cu, the rest of the weights is split here.
#include "ggml-backend.h"
#include <cstddef>
#include <cstdint>

#define DS1_CARDS 4
#define DS1_SRC   4
#define DS1_ENG   2
#define DS1_WIN   128
#define DS1_VECS  2048    // tokens of a batch of embeddings
#define DS1_ROWS  245760  // compressed rows that a single token can look through

enum ggml_ds1_weight {
    // Q8_0
    DS1_Q_A, DS1_KV, DS1_SH_DOWN, DS1_ENG_KV, DS1_OUTPUT,
    // F32
    DS1_Q_NORM, DS1_KV_NORM, DS1_ATTN_NORM, DS1_FFN_NORM, DS1_OUT_NORM, DS1_HC_ATTN, DS1_HC_FFN, DS1_C_KV, DS1_C_GATE, DS1_C_NORM, DS1_I_K, DS1_I_K_NORM, DS1_I_PROJ,
    DS1_ROUTER, DS1_BIAS, DS1_ENG_GATE,
};

struct ggml_ds1_layer {
    int   home;                 // card of the layer
    int   src, ratio;           // compressed rows that it reads, -1: window only; tokens of a row
    bool  fresh, choose;        // makes the rows, picks them
    int   engram;               // -1: none
    float hc_scale[2][3], hc_base[2][24];
    // caches of llama.cpp on the card of the layer; the last three for fresh
    void * window, * rows, * state_kv, * state_score;
};

struct ggml_ds1_setup {
    int            n_layer, n_src;
    ggml_backend_t backend[DS1_CARDS];
    const ggml_ds1_layer * layers; // without the caches
    size_t         size;           // out: bytes of a card
};

struct ggml_ds1_token {
    int32_t       pos;
    int32_t       cells[DS1_WIN];  // of the window cache for the positions pos - 127 .. pos, -1: none
    int32_t       vis[DS1_SRC];    // compressed rows with the one that this token completes
    int32_t       row[DS1_SRC];    // this one, -1: none
    int32_t       srow[DS1_SRC];   // row of the state for this token, of the one before it
    int32_t       srow_prev[DS1_SRC];
    float         cs[3][32][2];    // cos, sin: window, compressed rows, first token of the row
    const float * embd;            // [5120]
    const float * eng[DS1_ENG];    // [6144]
    float *       logits;          // nullptr: not needed
};

// Prompts, see gcn-db.cu. The batch may be longer than the graphs of llama.cpp allow
struct ggml_ds1_batch {
    int32_t         n_tokens, pos;
    const int32_t * token;
    const float *   vec;                 // [n_tokens][5120] instead of the tokens: an image, at most DS1_VECS; no n-grams then
    const int32_t * cells;               // [127 + n_tokens] of the window cache for the positions pos - 127 .., -1: none
    const void *    embd;                // Q8_0 [vocab][5120]
    int32_t         n_state;             // rows of the compressor state
    int32_t         srow_prev[DS1_SRC];  // of the state: the token before the batch, if it has started a pair, or -1
    int32_t         n_out;
    const int32_t * out;                 // tokens with an output, ascending
    float *         logits;              // [n_out][vocab], nullptr: not needed
    int32_t         n_blind;             // a batch of fewer tokens looks up its experts before they are fetched
    int32_t         more;                // the next one is a batch too: batch() without outputs does not wait for the cards, see sync()
};

struct ggml_ds1_batch_iface {
    bool   (*init)(int n_tokens, int lanes); // tokens of a lane; after ggml_ds1_iface::init() and the other modules
    size_t (*size)();                        // bytes of a card
    void * (*rows)(int e);                   // host memory for the rows of n-gram table e, Q5_K [tokens][24][256], to be filled before batch()
    bool   (*batch)(const ggml_ds1_batch * b); // returns when all is done unless there is more; false: nothing has been computed
    void   (*sync)();                        // all batches are done
    void   (*free)();
};

struct ggml_ds1_iface {
    bool (*init)(ggml_ds1_setup * s);
    void (*put)(int il, int which, const ggml_tensor * t, const void * data); // a whole matrix; nullptr: Q8_0 that is on a card
    void (*caches)(const ggml_ds1_layer * layers);
    bool (*run)(const ggml_ds1_token * t);  // waits for the logits; false: nothing has been computed
    void (*reset)();                        // the caches have changed, not by run()
    void (*free)();
    void (*dump)(float * streams, int32_t * experts); // of the next tokens: [n_layer*2][4][5120], [n_layer][12]; nullptr: none
};
