#pragma once
#include "common.cuh"

// Dense Q8_0 products of prompt batches for gfx906. The work is a list of tiles (128 tokens x 128 rows), each of K/64 steps.
// Every group gets the same number of whole tiles, and the steps of the tiles left over are cut into equal parts, so all
// CUs work from start to end whatever the shape of the matrix. The parts of a tile are added up by the group that ends last.
struct ggml_cuda_gq_args {
    const char *    x;      // quantized activations, see gq_quant
    int32_t         K, R, T;
    const uint8_t * w;      // repacked Q8_0
    float *         y;      // [R, T]
    float *         part;   // partial tiles
    uint32_t *      cnt;    // [tiles that are cut, waves], parts that are ready; zero before and after a launch
    int32_t         ng;     // groups
    int32_t         ns;     // stripes of 8 tokens
    int32_t         nt, nr; // token tiles, row groups
#ifdef GQ_TRACE
    uint64_t *      tr;
#endif
};

size_t ggml_cuda_gq_x_size(int64_t K, int64_t T);
size_t ggml_cuda_gq_part_size(int64_t K, int64_t R, int64_t T);
size_t ggml_cuda_gq_cnt_size();
void   ggml_cuda_gq_quantize(const float * v, int64_t s1, char * x, int64_t K, int64_t T, cudaStream_t stream);
void   ggml_cuda_gq_from_blocks(const block_q8_1 * b, int64_t bs, char * x, int64_t K, int64_t T, cudaStream_t stream);
void   ggml_cuda_gq_gemm(const uint8_t * w, const char * x, float * y, float * part, uint32_t * cnt,
        int64_t K, int64_t R, int64_t T, cudaStream_t stream);
