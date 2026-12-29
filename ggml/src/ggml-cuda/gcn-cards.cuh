#pragma once
// Work of several cards on one operation: they exchange through pinned host memory
#include "common.cuh"

#if defined(GGML_USE_HIP) && defined(GCN)
typedef float tier_f4 __attribute__((ext_vector_type(4)));
typedef int   tier_i4 __attribute__((ext_vector_type(4)));
#endif

// wide reads: a wave takes 1 KB at a time, that fills the link
static __global__ void __launch_bounds__(256) tier_fetch(const char * __restrict__ src, char * __restrict__ dst, const size_t n) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const uint32_t lane = threadIdx.x & 63, w = __builtin_amdgcn_readfirstlane(blockIdx.x*4 + (threadIdx.x >> 6)), N = (n + 4095)/4096;
    for (uint32_t c = w; c < N; c += gridDim.x*4) {
        const tier_i4 * a = (const tier_i4 *) (src + (size_t) c*4096) + lane;
        tier_i4 * b = (tier_i4 *) (dst + (size_t) c*4096) + lane;
        const tier_i4 x = a[0], y = a[64], z = a[128], u = a[192];
        b[0] = x; b[64] = y; b[128] = z; b[192] = u;
    }
#else
    GGML_UNUSED(src); GGML_UNUSED(dst); GGML_UNUSED(n);
    NO_DEVICE_CODE;
#endif
}

struct tier_event {
    cudaEvent_t e = nullptr;
    bool        set = false;
    void record(cudaStream_t s) {
        if (e == nullptr) {
            CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming)); // of the current card
        }
        CUDA_CHECK(cudaEventRecord(e, s));
        set = true;
    }
    void wait(cudaStream_t s) const {
        if (set) {
            CUDA_CHECK(cudaStreamWaitEvent(s, e, 0));
        }
    }
    void sync() const {
        if (set) {
            CUDA_CHECK(cudaEventSynchronize(e));
        }
    }
};

static inline void * tier_host_alloc(const size_t size) {
    void * p = nullptr;
    CUDA_CHECK(hipHostMalloc(&p, size, hipHostMallocCoherent | hipHostMallocMapped));
    return p;
}
