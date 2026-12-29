#pragma once
#include "common.cuh"
#include "gcn-tier.h"

bool ggml_cuda_tier_supported(const ggml_tensor * op);
void ggml_cuda_tier(ggml_backend_cuda_context & ctx, ggml_tensor * dst); // [NE, T] = experts(x, ids, weights)
const ggml_moe_tier_iface * ggml_cuda_tier_get();
