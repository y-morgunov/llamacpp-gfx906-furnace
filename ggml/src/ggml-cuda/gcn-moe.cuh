#pragma once
#include "common.cuh"

// Prompt batches of an expert FFN (gate, up, SiLU, down) with Q8_0 weights in the repacked layout, for gfx906.
// The work is limited by reading the weights, so a pass over an expert serves up to MOE_TN of its tokens.
#ifndef MOE_TN
#define MOE_TN     64   // tokens of a tile
#endif
#define MOE_NE     2048 // embedding
#define MOE_FF     512  // rows of gate and up
#define MOE_NEXP   256
#define MOE_XS     2112 // bytes of a quantized activation row: MOE_NE and an odd number of cache lines
#define MOE_QS     576  // the same for MOE_FF

struct moe_tile {
    uint32_t expert, first, count, pad;
};

struct ggml_cuda_moe_args {
    const float *   x;       // [MOE_NE, T]
    int64_t         s1;      // token stride of x in floats
    const int32_t * ids;     // [n_used, T]
    int32_t         si1, n_used, T;
    const uint8_t * wg;      // gate, up and down experts
    const uint8_t * wu;
    const uint8_t * wd;
    int64_t         sgu, sd; // expert strides in bytes
    float *         out;     // [MOE_NE, n_used, T]
    // scratch
    char *     xc;       // activations in the order of the tiles
    char *     qc;       // the same for the input of down
    uint32_t * xs;       // [n + 4, 32] pairs of fp16 scales of xc, one per 32 values
    uint32_t * qs;       // [n + 4, 8] the same for qc
    uint32_t * order;    // place in that order -> token*n_used + slot
    uint32_t * pos;      // the inverse
    moe_tile * tiles;    // large and small ones take turns
    uint32_t * n_tiles;
};

size_t ggml_cuda_moe_scratch(int64_t n_assign);
void   ggml_cuda_moe_ffn(ggml_cuda_moe_args a, void * scratch, cudaStream_t stream);
int    ggml_cuda_try_moe_ffn(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
bool   ggml_cuda_moe_reduce(const float * experts, const float * weights, float * dst, int64_t n_embd, int64_t n_tokens, int n_used, cudaStream_t stream);
