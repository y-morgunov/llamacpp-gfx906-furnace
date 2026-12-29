#pragma once
#include "common.cuh"

// Prompt batches of an expert FFN (gate, up, SiLU, down) for gfx906 with gate and up in Q4_K, down in Q5_1 or Q8_0, repacked.
// A pass over the weights of an expert serves up to 64 of its tokens. All weights are d*q - m with q >= 0 for blocks of 32,
// so the sums of the activations of a block go along with their scale.
#define M4_NE   2560
#define M4_FF   640
#define M4_NEXP 512
#ifndef M4_TN
#define M4_TN   64
#endif
#define M4_XK   (M4_NE/64) // steps of 64 values
#define M4_QK   (M4_FF/64)

struct moe4_tile {
    uint32_t place, first, count, store; // expert in the stack, first token in order[], tokens, where its activations start
};

struct ggml_cuda_moe4_args {
    const float *   x;       // [NE, T]
    int64_t         s1;      // token stride of x in floats
    const int32_t * ids;     // [n_used, T]
    const int32_t * slot_of; // places of the experts in the stacks, nullptr: in their order
    int32_t         si1, n_used, T;
    const uint8_t * wg, * wu, * wd;
    float *         out;     // [NE, n_used, T]
    // scratch. Activations of a tile: [step][token] lines of 64 values, tokens rounded up to even; scales and sums the same way, fp16
    char *      xc, * qc;
    char *      xs, * qs;    // [2 scales, 2 scale*sum]
    uint32_t *  order;       // tokens of the tiles -> token*n_used + slot
    uint32_t *  loc;         // [assignment][2]: store of the tile, place in it | even count << 8
    moe4_tile * tiles;
    uint32_t *  n_tiles;
};

size_t ggml_cuda_moe4_scratch(int64_t n_assign);
// skip: experts with a negative place are left out, so are their outputs
void   ggml_cuda_moe4_ffn(ggml_cuda_moe4_args a, void * scratch, cudaStream_t stream, bool down_q8 = false, bool skip = false);
int    ggml_cuda_try_moe4_ffn(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
bool   ggml_cuda_moe4_reduce(const float * experts, const float * weights, float * dst, int64_t n_embd, int64_t n_tokens, int n_used, cudaStream_t stream);
