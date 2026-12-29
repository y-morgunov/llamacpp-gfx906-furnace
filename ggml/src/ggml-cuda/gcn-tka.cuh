#pragma once
#include "common.cuh"

// Attention of a prompt batch to the cells that an indexer picks, for gfx906. Indexer: keys of 128 values, 4 query heads, the score of
// a cell is the sum of the positive products times a weight per head. The best n_top visible cells of a query go to the attention of
// gcn-attn.cu as packs of 64 single cells
#define TK_Q    1088 // bytes of a query: [head][128 values] fp16, the signs of the four weights | visible cells << 4
#define TK_LIST 4096 // scores of a query in registers
#define TK_T    512  // queries of a pass of the attention

struct ggml_cuda_tk_args {
    const char * q;     // F32 [128, 4, T], contiguous
    const char * w;     // F32 [4, T], contiguous
    const char * k;     // F16 [128, n_kv], contiguous
    const char * mask;  // F16 [n_kv, T], 0 for a visible cell; or nullptr and
    const char * seen;  // I32 [T], a query sees that many of the first cells
    int64_t      sm;
    char *       qf;    // [T + 1] TK_Q
    float *      score; // [T][n_kv]
    uint32_t *   list;  // [T][TK_LIST] scores around the threshold
    uint64_t *   bits;  // [T][n_kv/64] the chosen cells
    int32_t      T, n_kv, n_top;
};

#if defined(GGML_USE_HIP)
// LIGHTNING_INDEXER, TOP_K, TOP_K_MASK and FLASH_ATTN_EXT of a prompt batch; returns the number of nodes after i that are done
int ggml_cuda_try_tka(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// the same as an op: query and weights of the indexer, its keys, visible cells of a query, q, K, V
// result: attention [4096, T], then the scores [n_kv, T]
bool ggml_cuda_tka_supported(const ggml_tensor * op);
void ggml_cuda_tka(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
#endif
