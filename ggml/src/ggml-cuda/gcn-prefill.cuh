#pragma once
#include "common.cuh"

// prompt kernels for gfx906 (wave64, no peer to the CUDA paths)

// im2col + mul_mat + cont(permute) + silu of a dilated depthwise convolution over the tokens (qwen4exp n-gram layer)
struct ggml_cuda_ple_conv {
    const ggml_tensor * x   = nullptr; // [hist + T, 1, C*S]
    const ggml_tensor * w   = nullptr; // [K, 1, C]
    ggml_tensor *       dst = nullptr; // [C, T, S]
    int                 dil     = 0;
    int                 n_nodes = 0;
};

bool ggml_cuda_match_ple_conv(const ggml_cgraph * cgraph, int i, ggml_cuda_ple_conv & m);
void ggml_cuda_op_ple_conv(ggml_backend_cuda_context & ctx, const ggml_cuda_ple_conv & m);

// gated delta net over many tokens, strides in floats
struct ggml_cuda_gdn_reg_args {
    const float *   q;
    const float *   k;
    const float *   v;
    const float *   g;
    const float *   beta;
    const float *   s_in;
    float *         dst;
    float *         s_out;
    const int32_t * state_rows;
    int64_t         state_row_stride;
    int64_t         H, n_tokens;
    int64_t         sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3;
    uint3           neqk1_magic, rq3_magic;
    float           scale;
};

bool ggml_cuda_gdn_reg(const ggml_cuda_gdn_reg_args & a, int64_t n_seqs, cudaStream_t stream);
