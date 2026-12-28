#pragma once
#include "common.cuh"

// Gated delta net with three reflections per token for gfx906: 24 heads, 128 keys, 64 values, one sequence.
// From the projections of the tokens to the read-out of the state
#define GDP_H   24
#define GDP_D   128
#define GDP_V   64
#define GDP_C   (GDP_H*(GDP_D + 3*(GDP_D + GDP_V))) // channels of the convolution: q, k [3][head], v [3][head]
#define GDP_REC 1536 // record of a head and a token, fp16: [64 pairs][k1, k2, k3, q][2], then [64 values][v1, v2, v3, 0]
#define GDP_CF  64   // its scalars: k1k2, k1k3, k2k3, qk1 | qk2, qk3, decay, - | the three betas

struct ggml_cuda_gdp_args {
    const float * q, * k, * v; // [3072, T], [9216, T], [4608, T]
    const float * w;           // [4, GDP_C]
    const float * beta;        // [24, 3, T] logits
    const float * alpha;       // [24, T]
    const float * dt_b, * a;   // [24]
    const float * r;           // [3, GDP_C] inputs of the convolution before the first token
    const float * s;           // [128, 64, 24]
    float *       y;           // [64, 24, T]
    float *       r_out;
    float *       s_out;
    char *        rec;         // [24][T] GDP_REC
    char *        cf;          // [24][T] GDP_CF
    int32_t       T, nc;       // tokens, chunks of them
    float         g_min;       // least log of the decay, 0 for no limit
};

#if defined(GGML_USE_HIP)
size_t ggml_cuda_gdp_plan(ggml_cuda_gdp_args & a, char * mem);
void   ggml_cuda_gdp_run(const ggml_cuda_gdp_args & a, cudaStream_t stream);
#endif
