#pragma once
#include "common.cuh"
#include "gcn-iq-layout.h"

// Expert FFN (gate, up, SiLU, down) of deepseek41 for gfx906 with the low-bit formats of the GGUF.

struct iq_tile {
    uint32_t place, first, count, store; // of the expert, first token in order[], tokens, where its activations start
};

struct ggml_cuda_iq_args {
    const float *   x;       // [NE, T]
    int64_t         s1;      // token stride of x in floats
    const int32_t * ids;     // [n_used, T]
    const int32_t * slot_of; // places of the experts in units of 256 bytes from base
    int32_t         si1, n_used, T;
    const uint8_t * base;
    uint32_t        share, down; // bytes of a share, where its columns of down start
    float *         out;     // [NE, n_used, T]
    // scratch. Activations of a tile: [step][token] lines of 64 values, tokens rounded up to even; pairs of fp16 scales the same way
    char *      xc, * qc;
    char *      xs, * qs;
    uint32_t *  order;       // tokens of the tiles -> token*n_used + slot
    uint32_t *  loc;         // [assignment][2]: store of the tile, place in it | even count << 8
    iq_tile *   tiles;
    uint32_t *  n_tiles;
};

size_t ggml_cuda_iq_scratch(int64_t n_assign);
// skip: experts with a negative place are left out, so are their outputs
void   ggml_cuda_iq_ffn(ggml_cuda_iq_args a, int t_gu, int t_d, void * scratch, cudaStream_t stream, bool skip = false);
bool   ggml_cuda_iq_reduce(const float * experts, const float * weights, float * dst, int64_t n_embd, int64_t n_tokens, int n_used, cudaStream_t stream);

// One token. The work is a list of shares, each with the weight of its expert in the sum
struct iq1_job {
    const uint8_t * share;  // nullptr: nothing to do
    float           weight;
    uint32_t        pad;
};
struct ggml_cuda_iq1_args {
    const int8_t *  xq;     // [NE] and the scales of 32 values
    const float *   xd;
    const iq1_job * jobs;
    int32_t         n_jobs;
    uint32_t        down;   // where the columns of down start in a share
    int8_t *        hq;     // [n_jobs][256], the scales have the weight of the job
    float *         hd;     // [n_jobs][8]
    float *         out;    // [NE]
};
#define IQ1_JOBS (IQ_USED*IQ_SH)
#define IQ1_SCRATCH (IQ1_JOBS*(256 + 32))
void ggml_cuda_iq1_quant(const float * x, int8_t * xq, float * xd, cudaStream_t stream);
void ggml_cuda_iq1_ffn(ggml_cuda_iq1_args a, int t_gu, int t_d, cudaStream_t stream); // hq, hd: scratch
