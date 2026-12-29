#pragma once
#include "common.cuh"
#include "gcn-heads.h"

bool ggml_cuda_heads_supported(const ggml_tensor * op);
void ggml_cuda_heads(ggml_backend_cuda_context & ctx, ggml_tensor * dst); // [NE, T] = attention(reduced queries, window cache, compressed rows, weights of the index heads)
const ggml_heads_iface * ggml_cuda_heads_get();
