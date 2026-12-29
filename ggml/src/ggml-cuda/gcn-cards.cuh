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

// a card to host memory. The DMA engines have one queue for both directions, a copy would wait for gigabytes on their way to the card
static __global__ void __launch_bounds__(256) tier_send(const char * __restrict__ src, char * __restrict__ dst, const size_t n) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const uint32_t lane = threadIdx.x & 63, w = __builtin_amdgcn_readfirstlane(blockIdx.x*4 + (threadIdx.x >> 6)), N = (n + 4095)/4096;
    const size_t last = (n + 15)/16 - 1;
    const tier_i4 * a = (const tier_i4 *) src;
    tier_i4 * b = (tier_i4 *) dst;
    for (uint32_t c = w; c < N; c += gridDim.x*4) {
        size_t  i[4];
        tier_i4 x[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            i[j] = min((size_t) c*256 + j*64 + lane, last);
            x[j] = a[i[j]];
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            b[i[j]] = x[j];
        }
    }
#else
    GGML_UNUSED(src); GGML_UNUSED(dst); GGML_UNUSED(n);
    NO_DEVICE_CODE;
#endif
}
// pieces of host memory to a card, a wave takes a piece. dst and n in 256 bytes
struct tier_piece { uint64_t src; uint32_t dst, n; };
static constexpr uint32_t TIER_PIECE = 256;
static __global__ void __launch_bounds__(256) tier_gather(const tier_piece * __restrict__ list, char * __restrict__ base, const uint32_t N) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const uint32_t lane = threadIdx.x & 63, w = __builtin_amdgcn_readfirstlane(blockIdx.x*4 + (threadIdx.x >> 6));
    for (uint32_t c = w; c < N; c += gridDim.x*4) {
        const tier_piece p = list[c];
        const tier_i4 * a = (const tier_i4 *) p.src;
        tier_i4 * b = (tier_i4 *) (base + (size_t) p.dst*256);
        const uint32_t last = p.n*16 - 1;
        for (uint32_t o = lane; o <= last + lane; o += 256) {
            tier_i4 x[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                x[j] = a[min(o + j*64, last)];
            }
#pragma unroll
            for (int j = 0; j < 4; j++) {
                b[min(o + j*64, last)] = x[j];
            }
        }
    }
#else
    GGML_UNUSED(list); GGML_UNUSED(base); GGML_UNUSED(N);
    NO_DEVICE_CODE;
#endif
}
static inline void tier_to_host(char * dst, const void * src, const size_t n, cudaStream_t s) {
    tier_send<<<16, 256, 0, s>>>((const char *) src, dst, n);
    CUDA_CHECK(cudaGetLastError());
}
// a queue for tier_send: four units fill the link, the others stay with the kernels
static inline cudaStream_t tier_link_stream(const uint32_t lo = 0xF, const uint32_t hi = 0) {
    cudaStream_t s = nullptr;
#if defined(GGML_USE_HIP)
    const uint32_t mask[2] = { lo, hi };
    CUDA_CHECK(hipExtStreamCreateWithCUMask(&s, 2, mask));
#endif
    return s;
}

// between pinned memory and a card in a stream, while gigabytes of experts wait for the DMA engine. false: not for this copy
bool ggml_cuda_tier_copy(void * dst, const void * src, size_t n, cudaStream_t s);
// from card to card through a small ring in host memory
bool ggml_cuda_tier_link(int from, int to, const void * src, void * dst, size_t n, cudaStream_t out, cudaStream_t in);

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
