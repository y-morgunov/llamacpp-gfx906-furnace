#include "gcn-spread.cuh"
#include "gcn-q8.cuh"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include <unordered_map>

static constexpr int    SP_CARDS = 4, SP_RING = 4, SP_USED = 10;
static constexpr size_t SP_X = M4_NE*sizeof(float), SP_OUT = (size_t) SP_USED*M4_NE*sizeof(float); // bytes of a token

static std::unordered_map<const void *, ggml_cuda_spread> g_spread;
static struct { char * p; size_t size; } g_area[GGML_CUDA_MAX_DEVICES];

ggml_cuda_spread * ggml_cuda_spread_find(const void * table) {
    if (g_spread.empty()) {
        return nullptr;
    }
    const auto it = g_spread.find(table);
    return it == g_spread.end() ? nullptr : &it->second;
}

bool ggml_backend_cuda_moe_spread(ggml_backend_t backend, const void * table, const ggml_cuda_moe_part * parts, int n, const ggml_cuda_moe_host * host) {
    GGML_UNUSED(backend);
    if (n == 0 && (host == nullptr || host->y == nullptr)) {
        g_spread.erase(table);
        return true;
    }
    GGML_ASSERT(n < SP_CARDS);
    ggml_cuda_spread & x = g_spread[table];
    x.host = host ? *host : ggml_cuda_moe_host {};
    x.at   = 0;
    auto & v = x.parts;
    v.clear();
    for (int i = 0; i < n; i++) {
        v.push_back({ (ggml_backend_cuda_context *) parts[i].backend->context, (const uint8_t *) parts[i].bank[0], (const uint8_t *) parts[i].bank[1],
            (const uint8_t *) parts[i].bank[2], parts[i].places });
    }
    return true;
}

void * ggml_backend_cuda_moe_host_alloc(size_t size) {
    void * p = nullptr;
    CUDA_CHECK(hipHostMalloc(&p, size, hipHostMallocCoherent | hipHostMallocMapped));
    return p;
}

// memory for the outputs of the experts, only the kernels of the card's own stream may touch it
bool ggml_backend_cuda_moe_area(ggml_backend_t backend, void * p, size_t size) {
    const int device = ((ggml_backend_cuda_context *) backend->context)->device;
    g_area[device] = { (char *) GGML_PAD((uintptr_t) p, 256), size > 256 ? size - 256 : 0 };
    return true;
}

static __global__ void sp_fetch(const int32_t * __restrict__ src, int32_t * __restrict__ dst, const int n) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = src[i];
    }
}

// moe4_reduce() without the experts that are not here
static __global__ void __launch_bounds__(256) sp_reduce(const float * __restrict__ experts, const float * __restrict__ weights, const int32_t * __restrict__ ids,
        const int32_t * __restrict__ places, float * __restrict__ dst, const int T) {
#if defined(GGML_USE_HIP) && defined(GCN)
    typedef float   f4 __attribute__((ext_vector_type(4)));
    const uint32_t lane = threadIdx.x & 63, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), U = T*(M4_NE/256);
    for (uint32_t u = blockIdx.x*4 + wave; u < U; u += gridDim.x*4) { // 256 values of a token
        const size_t t = u/(M4_NE/256), col = (u%(M4_NE/256))*256;
        const moe_sptr wp = (moe_sptr) (uintptr_t) (weights + t*SP_USED), ip = (moe_sptr) (uintptr_t) (ids + t*SP_USED), pp = (moe_sptr) (uintptr_t) places;
        const float * e = experts + t*SP_USED*M4_NE + col;
        f4 s = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (int i = 0; i < SP_USED; i++) {
            const int id = moe_sload<int>(ip + i*4);
            if (moe_sload<int>(pp + (size_t) (uint32_t) id*4) < 0) {
                continue;
            }
            const float q = moe_sload<float>(wp + i*4);
            const f4    x = *(const f4 *) (e + i*M4_NE + lane*4);
#pragma unroll
            for (int k = 0; k < 4; k++) {
                s[k] = fmaf(x[k], q, s[k]);
            }
        }
        *(f4 *) (dst + t*M4_NE + col + lane*4) = s;
    }
#else
    GGML_UNUSED(experts); GGML_UNUSED(weights); GGML_UNUSED(ids); GGML_UNUSED(places); GGML_UNUSED(dst); GGML_UNUSED(T);
    NO_DEVICE_CODE;
#endif
}

static __global__ void __launch_bounds__(256) sp_add(float * __restrict__ dst, const float * __restrict__ src, const size_t step, const int n_src, const int n) {
#if defined(GGML_USE_HIP) && defined(GCN)
    typedef float f4 __attribute__((ext_vector_type(4)));
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < n; i += gridDim.x*blockDim.x) {
        f4 s = ((const f4 *) dst)[i];
        for (int k = 0; k < n_src; k++) {
            s += ((const f4 *) (src + k*step))[i];
        }
        ((f4 *) dst)[i] = s;
    }
#else
    GGML_UNUSED(dst); GGML_UNUSED(src); GGML_UNUSED(step); GGML_UNUSED(n_src); GGML_UNUSED(n);
    NO_DEVICE_CODE;
#endif
}

static __global__ void sp_wait(const uint32_t * flag, const uint32_t seq) {
#if defined(GGML_USE_HIP) && defined(GCN)
    while ((int32_t) (__builtin_amdgcn_readfirstlane(*(const volatile uint32_t *) flag) - seq) < 0) {
        __builtin_amdgcn_s_sleep(32);
    }
#else
    GGML_UNUSED(flag); GGML_UNUSED(seq);
    NO_DEVICE_CODE;
#endif
}

// dst[t] += rows of y
static __global__ void __launch_bounds__(256) sp_add_rows(float * __restrict__ dst, const float * __restrict__ y, const int32_t * __restrict__ rows, const int T) {
#if defined(GGML_USE_HIP) && defined(GCN)
    typedef float f4 __attribute__((ext_vector_type(4)));
    const uint32_t lane = threadIdx.x & 63, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), U = T*(M4_NE/256);
    for (uint32_t u = blockIdx.x*4 + wave; u < U; u += gridDim.x*4) {
        const size_t t = u/(M4_NE/256), col = (u%(M4_NE/256))*256;
        const int a = __builtin_amdgcn_readfirstlane(rows[t]), b = __builtin_amdgcn_readfirstlane(rows[t + 1]);
        if (a == b) {
            continue;
        }
        f4 * d = (f4 *) (dst + t*M4_NE + col + lane*4), s = *d;
        for (int r = a; r < b; r++) {
            s += *(const f4 *) (y + (size_t) r*M4_NE + col + lane*4);
        }
        *d = s;
    }
#else
    GGML_UNUSED(dst); GGML_UNUSED(y); GGML_UNUSED(rows); GGML_UNUSED(T);
    NO_DEVICE_CODE;
#endif
}

struct sp_entry {
    char *      host = nullptr;  // x, ids, weights, then a sum for each card
    size_t      size = 0;
    // events belong to a card
    cudaEvent_t sent[GGML_CUDA_MAX_DEVICES] = {}, weights[GGML_CUDA_MAX_DEVICES] = {}, added[GGML_CUDA_MAX_DEVICES] = {}, sum[GGML_CUDA_MAX_DEVICES] = {};
    // the last round: the card of the layer (-1: none), then the others
    int         owner = -1;
    std::vector<int> cards;
};

static void sp_record(cudaEvent_t & e, cudaStream_t stream) {
    if (e == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(e, stream));
}

static struct {
    sp_entry ring[SP_RING];
    int      next = 0;
    int32_t * small[GGML_CUDA_MAX_DEVICES] = {}; // ids, weights and places on a card
    size_t    n_small = 0;
    // the start without its end
    sp_entry * E = nullptr;
    const void * experts = nullptr;
    int64_t T = 0;
    std::vector<ggml_cuda_spread_part> parts;
    ggml_cuda_moe_host cpu = {}; // for these tokens
} sp;

static size_t sp_ids(const int64_t T) { return GGML_PAD((size_t) T*SP_USED*sizeof(int32_t), 4096); }
static size_t sp_x  (const int64_t T) { return GGML_PAD((size_t) T*SP_X, 4096); }

static void sp_copy(const int32_t * src, int32_t * dst, const int n, cudaStream_t stream) {
    sp_fetch<<<(n + 255)/256, 256, 0, stream>>>(src, dst, n);
}

void ggml_cuda_spread_start(ggml_backend_cuda_context & ctx, const ggml_cuda_moe4_args & a, ggml_cuda_spread & x) {
    const std::vector<ggml_cuda_spread_part> & parts = x.parts;
    const int64_t T = a.T, at = x.at;
    x.at += T;
    const int n = parts.size();
    GGML_ASSERT(a.n_used == SP_USED && a.si1 == SP_USED && a.s1 == M4_NE && sp.E == nullptr);
    sp_entry & E = sp.ring[sp.next++ % SP_RING];
    const size_t size = sp_x(T)*(1 + n) + 2*sp_ids(T);
    if (E.size < size) {
        if (E.host != nullptr) {
            if (E.owner >= 0) {
                CUDA_CHECK(cudaEventSynchronize(E.added[E.owner]));
            }
            CUDA_CHECK(cudaFreeHost(E.host));
        }
        E.size = GGML_PAD(size, (size_t) 32 << 20);
        CUDA_CHECK(hipHostMalloc((void **) &E.host, E.size, hipHostMallocCoherent | hipHostMallocMapped));
        E.owner = -1;
    }
    const size_t small = 2*sp_ids(T) + 8192;
    if (sp.n_small < small) {
        sp.n_small = std::max(small, 2*sp_ids(4096) + 8192);
        for (int d = 0; d < ggml_cuda_info().device_count; d++) {
            ggml_cuda_set_device(d);
            if (sp.small[d] != nullptr) {
                CUDA_CHECK(cudaFree(sp.small[d])); // waits for the kernels
            }
            CUDA_CHECK(cudaMalloc(&sp.small[d], sp.n_small));
        }
        ggml_cuda_set_device(ctx.device);
    }
    int32_t * h_ids = (int32_t *) (E.host + sp_x(T));
    cudaStream_t stream = ctx.stream();
    if (E.owner >= 0) {
        for (int d : E.cards) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, E.sum[d], 0)); // the other cards have read the inputs of the last round
        }
    }
    if (x.host.x == nullptr && n > 0) {
        CUDA_CHECK(cudaMemcpyAsync(E.host, a.x, T*SP_X, cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(h_ids, a.ids, T*SP_USED*sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    sp_record(E.sent[ctx.device], stream);
    // the sum may lie over the ids
    int32_t * own = sp.small[ctx.device];
    sp_copy(a.ids, own, T*SP_USED, stream);
    sp_copy(a.slot_of, own + 2*sp_ids(T)/4, M4_NEXP, stream);
    CUDA_CHECK(cudaGetLastError());

    for (int i = 0; i < n; i++) {
        const ggml_cuda_spread_part & p = parts[i];
        ggml_backend_cuda_context & c = *p.ctx;
        ggml_cuda_set_device(c.device);
        GGML_ASSERT(g_area[c.device].size >= T*SP_OUT && "no room for the experts of another card");
        cudaStream_t s = c.stream();
        if (E.owner >= 0) {
            CUDA_CHECK(cudaStreamWaitEvent(s, E.added[E.owner], 0)); // the sum of the last round has been read
        }
        CUDA_CHECK(cudaStreamWaitEvent(s, E.sent[ctx.device], 0));
        int32_t * m = sp.small[c.device];
        sp_copy(h_ids, m, T*SP_USED, s);
        sp_copy(p.places, m + 2*sp_ids(T)/4, M4_NEXP, s);
        ggml_cuda_moe4_args b = a;
        b.x = x.host.x ? x.host.x + at*M4_NE : (const float *) E.host;
        b.ids = m;
        b.slot_of = m + 2*sp_ids(T)/4;
        b.wg = p.gate;
        b.wu = p.up;
        b.wd = p.down;
        b.out = (float *) g_area[c.device].p;
        ggml_cuda_pool_alloc<char> scratch(c.pool());
        char * q = scratch.alloc(ggml_cuda_moe4_scratch(T*SP_USED) + 256);
        ggml_cuda_moe4_ffn(b, (void *) GGML_PAD((uintptr_t) q, 256), s, false, true);
        CUDA_CHECK(cudaGetLastError());
    }
    ggml_cuda_set_device(ctx.device);
    sp.E       = &E;
    sp.experts = a.out;
    sp.T       = T;
    sp.parts   = parts;
    sp.cpu     = x.host;
    if (sp.cpu.rows) {
        sp.cpu.rows += at;
    }
}

bool ggml_cuda_spread_finish(ggml_backend_cuda_context & ctx, const void * experts, const float * weights, float * dst, const int64_t T) {
    if (sp.E == nullptr) {
        return false;
    }
    GGML_ASSERT(experts == sp.experts && T == sp.T);
    sp_entry & E = *sp.E;
    const int n = sp.parts.size();
    float * h_w = (float *) (E.host + sp_x(T) + sp_ids(T));
    float * h_s = (float *) (E.host + sp_x(T) + 2*sp_ids(T));
    cudaStream_t stream = ctx.stream();
    CUDA_CHECK(cudaMemcpyAsync(h_w, weights, T*SP_USED*sizeof(float), cudaMemcpyDeviceToHost, stream));
    sp_record(E.weights[ctx.device], stream);
    const int32_t * own = sp.small[ctx.device];
    sp_reduce<<<240, 256, 0, stream>>>((const float *) experts, weights, own, own + 2*sp_ids(T)/4, dst, (int) T);
    CUDA_CHECK(cudaGetLastError());
    for (int i = 0; i < n; i++) {
        ggml_backend_cuda_context & c = *sp.parts[i].ctx;
        ggml_cuda_set_device(c.device);
        cudaStream_t s = c.stream();
        int32_t * m = sp.small[c.device], * w = m + sp_ids(T)/4;
        CUDA_CHECK(cudaStreamWaitEvent(s, E.weights[ctx.device], 0));
        sp_copy((const int32_t *) h_w, w, T*SP_USED, s);
        sp_reduce<<<240, 256, 0, s>>>((const float *) g_area[c.device].p, (const float *) w, m, m + 2*sp_ids(T)/4, h_s + i*(sp_x(T)/4), (int) T);
        CUDA_CHECK(cudaGetLastError());
        sp_record(E.sum[c.device], s);
    }
    ggml_cuda_set_device(ctx.device);
    for (int i = 0; i < n; i++) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, E.sum[sp.parts[i].ctx->device], 0));
    }
    static const bool check = getenv("LLAMA_MOE_SPREAD_CHECK") != nullptr;
    if (check) { // this card has all the experts: its sums of the others must be the same bits
        static float * tmp[GGML_CUDA_MAX_DEVICES] = {};
        static int64_t n_round = 0, n_bad = 0;
        static double worst = 0.0;
        if (tmp[ctx.device] == nullptr) {
            CUDA_CHECK(cudaMalloc(&tmp[ctx.device], 4096*SP_X));
        }
        std::vector<float> v(T*M4_NE);
        for (int i = 0; i < n; i++) {
            int32_t * pl = sp.small[ctx.device] + 2*sp_ids(T)/4 + 512;
            sp_copy(sp.parts[i].places, pl, M4_NEXP, stream);
            sp_reduce<<<240, 256, 0, stream>>>((const float *) experts, weights, own, pl, tmp[ctx.device], (int) T);
            CUDA_CHECK(cudaMemcpyAsync(v.data(), tmp[ctx.device], T*SP_X, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const float * h = h_s + i*(sp_x(T)/4);
            int64_t bad = 0;
            for (int64_t k = 0; k < T*M4_NE; k++) {
                if (memcmp(&v[k], &h[k], 4) != 0) {
                    bad++;
                    worst = std::max(worst, (double) fabsf(v[k] - h[k]));
                    if (n_bad == 0 && bad == 1) {
                        fprintf(stderr, "spread: round %ld card %d for %d, token %ld value %ld: %g, here %g\n", (long) n_round, sp.parts[i].ctx->device, ctx.device, (long) (k/M4_NE), (long) (k%M4_NE), h[k], v[k]);
                    }
                }
            }
            n_bad += bad;
        }
        if (++n_round % 43 == 0) {
            fprintf(stderr, "spread: %ld rounds, %ld values differ, by %g at most\n", (long) n_round, (long) n_bad, worst);
        }
    }
    const int f4 = T*M4_NE/4;
    if (n > 0) {
        sp_add<<<std::min(1024, (f4 + 255)/256), 256, 0, stream>>>(dst, h_s, sp_x(T)/4, n, f4);
    }
    if (sp.cpu.y) {
        sp_wait<<<1, 64, 0, stream>>>(sp.cpu.done, sp.cpu.seq);
        sp_add_rows<<<240, 256, 0, stream>>>(dst, sp.cpu.y, sp.cpu.rows, (int) T);
    }
    CUDA_CHECK(cudaGetLastError());
    sp_record(E.added[ctx.device], stream);
    E.owner = ctx.device;
    E.cards.clear();
    for (const auto & p : sp.parts) {
        E.cards.push_back(p.ctx->device);
    }
    sp.E = nullptr;
    return true;
}
