#pragma once
#include "common.cuh"

// Choice of the pools of a prompt batch for gfx906: keys of 128 values, 4 query heads, the score of a pool is the sum of the
// positive products. A sample of the pools gives each query a threshold that a little more pools reach than it takes; only
// these are kept, and the best of them are picked exactly.
#define QS_Q      1088 // bytes of a query: [head][128 values] fp16, then its threshold, first visible pool, number of visible pools
#define QS_DIRECT 4096 // up to this many pools all are kept, without a threshold
#define QS_LIST   2048 // kept pools of a query that fit into the registers of a wave
#define QS_GROUPS 180

struct ggml_cuda_qs_args {
    const char *    q;      // F32 [128, 4, T], contiguous
    const char *    k;      // F32 [128, n_pool], contiguous
    const int32_t * vis;    // [T][2] first visible pool, number of visible pools
    float *         score;  // [T][n_pool], written where a pool is kept. Before: [T][n_smp] scores of the sample. After: [T] rows
                            // that begin with n_top pools in ascending order, -1 for none
    char *          qf;     // [T + 1] QS_Q
    uint32_t *      live;   // [T][nw][2] bits of the kept pools
    int32_t         T, n_pool;
    int32_t         nw;     // words of 64 pools
    int32_t         n_top;
    int32_t         n_smp;  // pools of the sample, 0 for none
    int32_t         stride;
    int32_t         rank;   // the threshold is this largest score of the sample
};

#if defined(GGML_USE_HIP)
size_t ggml_cuda_qs_plan(ggml_cuda_qs_args & a, char * mem); // sizes and places of the buffers, returns the bytes they take
void   ggml_cuda_qs_run(const ggml_cuda_qs_args & a, cudaStream_t stream);

// LIGHTNING_INDEXER, TOP_K, TOP_K_MASK and FLASH_ATTN_EXT of a prompt batch; returns the number of nodes after i that are done
int    ggml_cuda_try_qsa(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
#endif
