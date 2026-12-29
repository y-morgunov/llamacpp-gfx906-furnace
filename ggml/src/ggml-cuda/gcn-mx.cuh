#pragma once
#include "common.cuh"

// Expert FFN of nemochonk (up, soft clamp, squared ReLU, down) in MXFP4 for gfx906.
// Weights of an expert: groups of 64 rows, steps of 64 columns, two chunks of 16 bytes per row, one lane per row; after the
// steps of a group come 8 bytes per row for four steps: the shifts of the eight blocks and, in the first ones, the scale of the
// row. A chunk holds a block of 32 values as in repack-gcn.cu.
#define MX_NE   768
#define MX_FF   4096
#define MX_NEXP 512
#define MX_PAD  768 // bytes after a group of down, or its groups start in the same memory channel

bool   ggml_cuda_mx_shape(const ggml_tensor * t);
size_t ggml_cuda_mx_nbytes(int64_t ne0, int64_t ne1); // of an expert
void   ggml_cuda_mx_repack(const block_mxfp4 * src, uint8_t * dst, int64_t ne0, int64_t ne1);
size_t ggml_cuda_mx_scratch(int64_t n_assign);
// returns the number of nodes done
int    ggml_cuda_try_mx_ffn(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
