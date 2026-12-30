#pragma once
#include "common.cuh"
#include "gcn-tier.h"
#include "gcn-iq.cuh"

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

// A layer for gcn-db.cu: every card has the inputs of all tokens and adds up what its experts give, tokens may come in two lanes
struct ggml_cuda_tier_work {
    ggml_cuda_iq_args a;       // without places, limit and base
    void *            scratch;
    cudaStream_t      stream;
    bool              first;   // nothing is in y
};
void ggml_cuda_tier_plan(int il, const int32_t * ids, int64_t n); // the experts in host memory, nullptr: all are needed
void ggml_cuda_tier_card(int k, int il, ggml_cuda_tier_work * w, int lanes);

// DB_PROF=<i>: times of the stages in batch i of a prompt, for /tmp/db.prof. A tick ends a stage of a queue
extern bool g_tier_prof;
void ggml_cuda_tier_tick_(const char * name, cudaStream_t s);
void ggml_cuda_tier_ticks(const char * file);
static inline void ggml_cuda_tier_tick(const char * name, cudaStream_t s) {
    if (g_tier_prof) {
        ggml_cuda_tier_tick_(name, s);
    }
}
