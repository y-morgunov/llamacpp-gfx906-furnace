#pragma once
#include "common.cuh"
#include "gcn-iq-layout.h"

// Expert FFN (gate, up, SiLU, down) of deepseek41 for gfx906 with the low-bit formats of the GGUF.

struct iq_tile {
    uint32_t place, count, store, shares; // of the expert, tokens, row where its activations and outputs start; first share | end << 8
};

// A pass computes some of the experts, those with a place. Its assignments (token, expert) go in windows of n_win rows: activations and outputs of
// single experts exist for one window at a time. A tile takes an even number of rows
struct ggml_cuda_iq_args {
    const int8_t *   q;       // [NE, T] activations
    const uint32_t * qs;      // [NE/64, T] pairs of fp16 scales of 32 values
    const int32_t *  ids;     // [n_used, T]
    const float *    w;       // [n_used, T] weights of the experts
    const int32_t *  slot_of; // places of the experts in units of 256 bytes from base, < 0: not in this pass
    int32_t          side;    // only these shares of the experts, see iq_first(), the place is that of share 0 all the same; -1: all
    int32_t          T, n_win;
    float            limit;   // gate is at most this, up at most this in size
    const uint8_t *  base;
    uint32_t         share, down; // bytes of a share, where its columns of down start
    float *          y;       // [NE, T] sum of the experts
    // scratch. Activations of a tile: [step][token] lines of 64 values; pairs of fp16 scales the same way
    char *      xc, * qc;
    char *      xs, * qx;
    float *     out;          // [NE, rows]
    uint32_t *  loc;          // [assignment][2]: store of the tile | window << 24, place in it | even count << 8
    iq_tile *   tiles;        // [window][iq_win_tiles]
    uint32_t *  n_tiles;      // [window]
    uint32_t *  n_next;       // [window][2] the next part of gate and up, of down
};
#define IQ_WINS 16 // at most

size_t ggml_cuda_iq_scratch(int64_t T, int n_win);
void   ggml_cuda_iq_quant(const float * x, int64_t s1, int8_t * q, uint32_t * qs, int T, cudaStream_t stream);
// first: y = sum, else y += sum
void   ggml_cuda_iq_pass(ggml_cuda_iq_args a, int t_gu, int t_d, void * scratch, bool first, cudaStream_t stream);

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
    float           limit;
    uint32_t        down;   // where the columns of down start in a share
    int8_t *        hq;     // [n_jobs][256], the scales have the weight of the job
    float *         hd;     // [n_jobs][8]
    float *         out;    // [NE]
};
#define IQ1_JOBS (IQ_USED*IQ_SH)
#define IQ1_SCRATCH (IQ1_JOBS*(256 + 32))
void ggml_cuda_iq1_quant(const float * x, int8_t * xq, float * xd, cudaStream_t stream);
void ggml_cuda_iq1_ffn(ggml_cuda_iq1_args a, int t_gu, int t_d, cudaStream_t stream); // hq, hd: scratch
