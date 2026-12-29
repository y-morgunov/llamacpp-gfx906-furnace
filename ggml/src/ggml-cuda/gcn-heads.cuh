#pragma once
#include "common.cuh"
#include "gcn-heads.h"

bool ggml_cuda_heads_supported(const ggml_tensor * op);
void ggml_cuda_heads(ggml_backend_cuda_context & ctx, ggml_tensor * dst); // [NE, T] = attention(reduced queries, window cache, compressed rows, weights of the index heads)
const ggml_heads_iface * ggml_cuda_heads_get();

struct ggml_cuda_heads_view { // what card k has for a layer
    const void * q_b, * o_a[2], * o_b, * i_b;
    const float * sinks;
    void * rows;
    const ggml_heads_layer * layer;
};
size_t ggml_cuda_heads_blocks(); // bytes of the chosen blocks of a token
bool ggml_cuda_heads_get_view(int k, int il, ggml_cuda_heads_view & v);
// the first n compressed rows are in all copies, somebody else adds rows up to valid
void ggml_cuda_heads_fill(int home, int src, const char * comp, int64_t n, int64_t valid);
