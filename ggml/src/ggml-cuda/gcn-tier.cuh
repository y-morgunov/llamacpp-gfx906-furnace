#pragma once
#include "common.cuh"
#include "gcn-tier.h"

bool ggml_cuda_tier_supported(const ggml_tensor * op);
void ggml_cuda_tier(ggml_backend_cuda_context & ctx, ggml_tensor * dst); // [NE, T] = experts(x, ids, weights)
const ggml_moe_tier_iface * ggml_cuda_tier_get();

struct ggml_cuda_tier_view { // what card k has for a layer
    const void * base, * shared;
    size_t  shared_up;                // from its gate to its up, bytes
    float   limit, shared_limit;
    int     gate_up, down;            // IQ_*
    int     side;                     // of the experts in host memory
    int32_t place[MOE_TIER_EXPERTS];  // from base, in 256 bytes; on the card of the expert
    int8_t  where[MOE_TIER_EXPERTS];  // the card, 4: on none
    const uint8_t * host[MOE_TIER_SIDES][MOE_TIER_EXPERTS]; // nullptr: only on its card
};
bool ggml_cuda_tier_get_view(int k, int il, ggml_cuda_tier_view & v);
