#pragma once
#include "common.cuh"

// Dense Q8_0 products of prompt batches for gfx906. The work is a list of tiles (128 tokens x 128 rows), each of K/64 steps.
// Every group gets the same number of whole tiles, and the steps of the tiles left over are cut into equal parts, so all
// CUs work from start to end whatever the shape of the matrix. A second launch adds up the parts of a tile.
struct ggml_cuda_gq_args {
    const char *    x;      // quantized activations, see gq_quant
    int32_t         K, R, T;
    const uint8_t * w;      // repacked Q8_0
    float *         y;      // [R, T]
    float *         part;   // partial tiles
    int32_t         ng;     // groups
    int32_t         ns;     // stripes of 8 tokens
    int32_t         nt, nr; // token tiles, row groups
    // kernels of the hyper-connections
    char *          yq;     // output in the format of x
    float           scale;  // of the output
    float *         w4;     // second copy of the last four rows [4, T]
    const float *   p;      // streams [2048, 4, T]
    const float *   nf;     // their norm factors [4, T]
    const float *   gamma;  // [2048, 4]
    // gated FFN
    const uint8_t * w2;     // second matrix, of the values that are not activated
    const float *   add;    // [R, T], added to the output
    const float *   g;      // [T], the output is multiplied by sigmoid(g)
};

struct ggml_cuda_gq_streams_args {
    const float * x;        // output of the block [2048, T], nullptr if there is none
    int64_t       sx;       // strides in floats
    const float * r;        // streams before it [2048, 4, T]
    int64_t       sr1, sr2;
    float *       p;        // streams after it, contiguous; r without a block
    const float * w;        // weights of the streams [4, T] before s_out*sigmoid(s_in*w)
    int64_t       sw;
    float         s_in, s_out, eps;
    const float * gamma;    // [2048, 4]
    float *       nf;       // norm factors [4, T]
    char *        q;        // quantized norm*gamma*p
    int32_t       T;
};

// rms_norm(y)*gamma*sigmoid(z) over heads of 128 values, K of them in a token
struct ggml_cuda_gq_norm_gate_args {
    const float * y, * z;   // [K, T]
    int64_t       sy, sz;   // strides in floats
    const float * gamma;    // [128]
    float *       o;        // [K, T] or nullptr
    char *        q;        // the same quantized, or nullptr
    float         eps;
    int32_t       K, T;
};
void ggml_cuda_gq_norm_gate(const ggml_cuda_gq_norm_gate_args & a, cudaStream_t stream);

size_t ggml_cuda_gq_x_size(int64_t K, int64_t T);
size_t ggml_cuda_gq_part_size(int64_t K, int64_t R, int64_t T);
void   ggml_cuda_gq_quantize(const float * v, int64_t s1, char * x, int64_t K, int64_t T, cudaStream_t stream);
void   ggml_cuda_gq_from_blocks(const block_q8_1 * b, int64_t bs, char * x, int64_t K, int64_t T, cudaStream_t stream);
void   ggml_cuda_gq_gemm(const uint8_t * w, const char * x, float * y, float * part,
        int64_t K, int64_t R, int64_t T, cudaStream_t stream);

// y = add + sigmoid(g)*(down*(silu(gate*x)*(up*x))) with F hidden values, x from ggml_cuda_gq_quantize
size_t ggml_cuda_gq_ffn_size(int64_t K, int64_t F, int64_t T);
void   ggml_cuda_gq_ffn(const uint8_t * gate, const uint8_t * up, const uint8_t * down, const char * x, const float * add, const float * g, float * y,
        char * scratch, int64_t K, int64_t F, int64_t T, cudaStream_t stream);

// Hyper-connections between two blocks: streams += block, mixed = scale*sum over the streams of xn*sigmoid(up*silu(scale*down*xn)),
// xn = gamma*rms_norm(streams). down has 256 + 4 rows, the last four of scale*down*xn go to lo [260, T] and to inject [4, T].
size_t ggml_cuda_gq_hc_size(int64_t T);
void   ggml_cuda_gq_hc(ggml_cuda_gq_streams_args s, const uint8_t * down, float * lo, float * inject, const uint8_t * up, float * mixed,
        char * mixed_q, float scale, char * scratch, cudaStream_t stream);

// Hyper-connections of nemochonk between two blocks: streams' = mix*streams + weight x update, then up to two inputs of the next
// blocks: gamma*rms_norm(sum of the streams times read weights), as floats and quantized. Streams are [3072, 3, T].
struct ggml_cuda_hcs_args {
    const float * s;     // streams
    const float * u;     // output of the block [3072, T], nullptr: the streams stay as they are
    const char  * mix;   // BF16 [3, 3]
    const float * w;     // [3]
    const float * r[2];  // read weights [3]
    const float * g[2];  // [3072]
    float *       o;     // streams after the block
    float *       y[2];  // [3072, T]
    char *        q[2];  // the same for gq_gemm
    float         eps;
    int32_t       T, nr; // tokens, inputs
};

void ggml_cuda_gq_hcs(const ggml_cuda_hcs_args & a, cudaStream_t stream);
