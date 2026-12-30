#include "gcn-tier.cuh"
#include "gcn-cards.cuh"
#include "gcn-iq.cuh"
#include "gcn-gemm.cuh"
#include "repack-gcn.cuh"
#include "gcn-q8.cuh"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <memory>
#include <vector>

static_assert(MOE_TIER_EXPERTS == IQ_NEXP && MOE_TIER_SIDES == IQ_SIDES, "");

// what a card needs of a batch: activations, their scales, ids, weights
static size_t tier_in(const int64_t T)  { return (size_t) T*(IQ_NE + (IQ_XK + 2*IQ_USED)*4); }
static size_t tier_sum(const int64_t T) { return (size_t) T*(IQ_NE*2 + IQ_NE/32*4); } // int16 with a scale for 32 values

static __global__ void __launch_bounds__(256) tier_rows(const int32_t * __restrict__ src, const int64_t s1, int32_t * __restrict__ dst, const int T) { // [n_used, T] without gaps
    for (int64_t i = blockIdx.x*blockDim.x + threadIdx.x; i < (int64_t) T*IQ_USED; i += gridDim.x*blockDim.x) {
        dst[i] = src[i/IQ_USED*s1 + i%IQ_USED];
    }
}

// one thread, 32 values
static __global__ void __launch_bounds__(256) tier_pack(const float * __restrict__ y, char * __restrict__ dst, const int T) {
#if defined(GGML_USE_HIP) && defined(GCN)
    for (int b = blockIdx.x*blockDim.x + threadIdx.x; b < T*(IQ_NE/32); b += gridDim.x*blockDim.x) {
        const tier_f4 * s = (const tier_f4 *) (y + (size_t) b*32);
        tier_f4 v[8];
        float   m = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            v[i] = s[i];
            m = fmaxf(m, fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fabsf(v[i].z), fabsf(v[i].w))));
        }
        const float inv = m > 0.0f ? 32767.0f/m : 0.0f;
        tier_i4 * d = (tier_i4 *) (dst + (size_t) b*64);
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            tier_i4 q;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const tier_f4 & u = v[i + k/2];
                const float a = k & 1 ? u.z : u.x, c = k & 1 ? u.w : u.y;
                q[k] = ((int) rintf(a*inv) & 0xFFFF) | (int) rintf(c*inv) << 16;
            }
            d[i/2] = q;
        }
        ((float *) (dst + (size_t) T*IQ_NE*2))[b] = m*(1.0f/32767.0f);
    }
#else
    GGML_UNUSED(y); GGML_UNUSED(dst); GGML_UNUSED(T);
    NO_DEVICE_CODE;
#endif
}

static __global__ void __launch_bounds__(256) tier_add(float * __restrict__ y, const char * __restrict__ src, const int T) {
#if defined(GGML_USE_HIP) && defined(GCN)
    for (int b = blockIdx.x*blockDim.x + threadIdx.x; b < T*(IQ_NE/32); b += gridDim.x*blockDim.x) {
        const tier_i4 * s = (const tier_i4 *) (src + (size_t) b*64);
        const float     f = ((const float *) (src + (size_t) T*IQ_NE*2))[b];
        tier_f4 *       d = (tier_f4 *) (y + (size_t) b*32);
        tier_i4 q[4];
        tier_f4 v[8];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            q[i] = s[i];
        }
#pragma unroll
        for (int i = 0; i < 8; i++) {
            v[i] = d[i];
        }
#pragma unroll
        for (int i = 0; i < 8; i++) {
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const int w = q[i/2][(i & 1)*2 + k/2];
                v[i][k] = fmaf((float) (k & 1 ? w >> 16 : w << 16 >> 16), f, v[i][k]);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; i++) {
            d[i] = v[i];
        }
    }
#else
    GGML_UNUSED(y); GGML_UNUSED(src); GGML_UNUSED(T);
    NO_DEVICE_CODE;
#endif
}

#define TS_F     (IQ_FF/MOE_TIER_CARDS) // hidden units of the shared expert on a card
#define TS_CHUNK 1024                   // tokens
#define TS_XS    576                    // see gq_gemm: bytes of 8 tokens and 64 values

// activations in the format of gq_gemm; a wave has 4 times 2 steps of 8 tokens
static __global__ void __launch_bounds__(256) tier_gq(const char * __restrict__ q, const uint32_t * __restrict__ qs, char * __restrict__ x, const int T) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const uint32_t lane = threadIdx.x & 63, tok = (lane >> 2) & 7, c = lane & 3, U = (T + 7)/8*IQ_XK/2;
    for (uint32_t u = (blockIdx.x*4 + (threadIdx.x >> 6))*4; u < U; u += gridDim.x*16) {
        tier_i4  w[4];
        uint32_t d[4], s[4], k[4];
        const tier_i4 zero = {};
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const uint32_t v = min(u + i, U - 1)*2 + (lane >> 5);
            s[i] = v/IQ_XK;
            k[i] = v - s[i]*IQ_XK;
            const uint32_t t = s[i]*8 + tok;
            w[i] = t < (uint32_t) T ? ((const tier_i4 *) (q + (size_t) t*IQ_NE + k[i]*64))[c] : zero;
            d[i] = t < (uint32_t) T ? qs[(size_t) t*IQ_XK + k[i]] : 0;
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            char * o = x + ((size_t) s[i]*IQ_XK + k[i])*TS_XS;
            ((tier_i4 *) (o + (c >> 1)*256 + tok*32))[c & 1] = w[i];
            if (c == 0) {
                ((uint16_t *) (o + 512))[tok] = (uint16_t) d[i];
                ((uint16_t *) (o + 528))[tok] = (uint16_t) (d[i] >> 16);
            }
        }
    }
#else
    GGML_UNUSED(q); GGML_UNUSED(qs); GGML_UNUSED(x); GGML_UNUSED(T);
    NO_DEVICE_CODE;
#endif
}

static __global__ void __launch_bounds__(256) tier_act(float * __restrict__ g, const float * __restrict__ u, const int64_t n, const float limit) {
    for (int64_t i = blockIdx.x*blockDim.x + threadIdx.x; i < n; i += gridDim.x*blockDim.x) {
        const float x = fminf(g[i], limit);
        g[i] = x/(1.0f + expf(-x))*fmaxf(-limit, fminf(u[i], limit));
    }
}

static constexpr size_t TIER_LIST = (size_t) 1 << 20; // 64 GiB of experts on their way
static constexpr int TIER_TABS = 1024, TIER_PARTS = 32, TIER_LANES = 4; // of tokens

struct tier_part { // experts that go to a part of the ring together, their shares of a side
    int il, side;
    size_t size;
    std::vector<int16_t> experts;
};

struct tier_card {
    int            device = -1, side = 0, n_parts = 0;
    ggml_backend_cuda_context * ctx = nullptr;
    uint8_t *      base = nullptr; // arena
    size_t         ring = 0, part = 0;
    cudaStream_t   up = nullptr, down = nullptr; // copies next to the kernels
    // buffers
    char *         in = nullptr, * scratch = nullptr, * sum = nullptr;
    float *        y = nullptr;
    char *         xg = nullptr, * hg = nullptr; // shared expert: activations, hidden units
    float *        gate = nullptr, * up_h = nullptr, * part_g = nullptr;
    tier_piece *   list = nullptr; // [TIER_LIST] pieces of the parts, a ring in host memory
    size_t         listed = 0;
    int32_t *      tabs = nullptr; // [TIER_TABS][n_expert] places for the kernels, in host memory
    // the ring
    tier_event     filled[TIER_PARTS], used[TIER_PARTS][TIER_LANES];
    int            queued = 0; // commands of `up` and `down` that HIP still holds
    int64_t        n_up = 0, n_use = 0; // parts since the start: uploaded, used. Part i is at i % n_parts
    std::vector<tier_part> plan;        // the missing experts of all layers in order, for blind batches
    std::vector<int32_t>   first;       // [n_layer + 1] in plan
    int64_t        next = 0;            // in plan, to upload
    std::vector<int32_t>   held;        // [n_parts] which part of plan is there, -1: another one
    tier_event     in_sent;             // the last batch of this card is in host memory
    tier_event     mark;
};

struct tier_round {       // buffers of a batch in host memory
    char *     in = nullptr, * sum[MOE_TIER_CARDS] = {};
    tier_event sent[MOE_TIER_CARDS], got[MOE_TIER_CARDS], done[MOE_TIER_CARDS], added[MOE_TIER_CARDS]; // events belong to a card
};

struct tier_layer {
    uint64_t shift[2] = {};
    bool     shift_known[2] = {};
    ggml_moe_tier_layer l;
    int                 t_gu, t_d;
    int32_t *           here[MOE_TIER_CARDS] = {}; // places of the experts that stay, in host memory; nullptr: none
};

static struct {
    ggml_moe_tier_setup     s = {};
    tier_card               card[MOE_TIER_CARDS];
    std::vector<tier_layer> layers;
    tier_round              round[2];
    int64_t                 n_round = 0;
    int                     more = 0;
    int64_t                 hit = 0, miss = 0, sent = 0;
} T;

static bool tier_init(ggml_moe_tier_setup * s) {
#if defined(GGML_USE_HIP)
    GGML_ASSERT(T.s.n_cards == 0 && s->n_cards <= MOE_TIER_CARDS && s->ring/s->part <= TIER_PARTS && s->ring/s->part >= 2);
    const size_t scratch = ggml_cuda_iq_scratch(s->n_tokens, s->n_window);
    for (int k = 0; k < s->n_cards; k++) {
        tier_card & c = T.card[k];
        c.ctx    = (ggml_backend_cuda_context *) s->backend[k]->context;
        c.device = c.ctx->device;
        c.side   = s->side[k];
        ggml_cuda_set_device(c.device);
        tier_host_reserve((size_t) 640 << 20); // also for the batches and single tokens, they come behind the experts
        if (cudaMalloc(&c.base, s->arena[k]) != cudaSuccess) {
            (void) cudaGetLastError();
            GGML_LOG_ERROR("%s: card %d has no %.0f MiB for the experts\n", __func__, c.device, s->arena[k]/1024.0/1024.0);
            return false;
        }
        size_t end = s->arena[k] & ~(size_t) 4095;
        auto place = [&](const size_t size) { end = (end - size) & ~(size_t) 4095; return (char *) c.base + end; };
        c.in      = place(tier_in(s->n_tokens) + 4096);
        c.scratch = place(scratch);
        c.sum     = place(tier_sum(s->n_tokens) + 4096);
        c.y       = (float *) place((size_t) s->n_tokens*IQ_NE*4);
        c.xg      = place(ggml_cuda_gq_x_size(IQ_NE, s->n_tokens) + 4096);
        c.hg      = place(ggml_cuda_gq_x_size(TS_F, TS_CHUNK));
        c.gate    = (float *) place((size_t) TS_CHUNK*TS_F*4);
        c.up_h    = (float *) place((size_t) TS_CHUNK*TS_F*4);
        c.part_g  = (float *) place(std::max(ggml_cuda_gq_part_size(IQ_NE, TS_F, TS_CHUNK), ggml_cuda_gq_part_size(TS_F, IQ_NE, TS_CHUNK)));
        c.part    = s->part & ~(size_t) 4095;
        c.n_parts = (int) (s->ring/c.part);
        c.ring    = (uint8_t *) place(c.n_parts*c.part) - c.base;
        c.held.assign(c.n_parts, -1);
        c.tabs    = (int32_t *) tier_host_alloc((size_t) TIER_TABS*IQ_NEXP*4);
        c.list    = (tier_piece *) tier_host_alloc(TIER_LIST*sizeof(tier_piece));
        c.up   = tier_link_stream(0, 0xF);
        c.down = tier_link_stream();
        s->room[k] = c.ring;
    }
    for (tier_round & r : T.round) {
        r.in = (char *) tier_host_alloc(tier_in(s->n_tokens) + 4096);
        for (int k = 0; k < s->n_cards; k++) {
            r.sum[k] = (char *) tier_host_alloc(tier_sum(s->n_tokens) + 4096);
        }
    }
    T.s = *s;
    T.layers.resize(s->n_layer);
    for (tier_layer & x : T.layers) {
        x.t_gu = -1;
    }
    return true;
#else
    GGML_UNUSED(s);
    return false;
#endif
}

static void tier_put(const int card, const size_t at, const void * data, const size_t size) {
    tier_card & c = T.card[card];
    GGML_ASSERT(at + size <= c.ring);
    ggml_cuda_set_device(c.device);
    CUDA_CHECK(cudaMemcpyAsync(c.base + at, data, size, cudaMemcpyHostToDevice, c.up));
    CUDA_CHECK(cudaStreamSynchronize(c.up));
}

static void tier_set_layer(const int il, const ggml_moe_tier_layer * l) {
    tier_layer & x = T.layers[il];
    x.l    = *l;
    x.shift_known[0] = x.shift_known[1] = false;
    x.t_gu = iq_type_of(l->gate_up);
    x.t_d  = iq_type_of(l->down);
    GGML_ASSERT(x.t_gu >= 0 && x.t_d >= 0 && l->size == (size_t) iq_share(x.t_gu, x.t_d)*IQ_SH);
    for (int k = 0; k < T.s.n_cards; k++) {
        std::vector<int32_t> v(IQ_NEXP, -1);
        bool any = false;
        for (int e = 0; e < IQ_NEXP; e++) {
            if (l->card[e] == k) {
                GGML_ASSERT(l->at[e] % 256 == 0);
                v[e] = (int32_t) (l->at[e]/256);
                any  = true;
            }
        }
        if (any) {
            x.here[k] = (int32_t *) tier_host_alloc(IQ_NEXP*4);
            memcpy(x.here[k], v.data(), IQ_NEXP*4);
        }
    }
}

static size_t tier_side(const tier_layer & x, const int e, const int side) { // bytes
    return (size_t) (iq_first(e, side + 1) - iq_first(e, side))*iq_share(x.t_gu, x.t_d);
}

// experts to the cards next to the halves of their memory, parts of the ring. load: bytes that the cards have already
static void tier_share(const int il, const std::vector<int16_t> & v, std::vector<tier_part> (&res)[MOE_TIER_CARDS]) {
    const tier_layer & x = T.layers[il];
    for (int side = 0; side < IQ_SIDES; side++) {
        const bool any = std::none_of(T.card, T.card + T.s.n_cards, [&](const tier_card & c) { return c.side == side; });
        std::vector<int> to;
        for (int k = 0; k < T.s.n_cards; k++) {
            if (any || T.card[k].side == side) {
                to.push_back(k);
            }
        }
        size_t total = 0, done = 0;
        for (int16_t e : v) {
            total += tier_side(x, e, side);
        }
        for (int16_t e : v) { // neighbours to the same card, they are one piece of host memory
            const size_t size = tier_side(x, e, side);
            const int    best = to[std::min(to.size() - 1, (done + size/2)*to.size()/std::max<size_t>(total, 1))];
            done += size;
            std::vector<tier_part> & p = res[best];
            if (p.empty() || p.back().side != side || p.back().size + size > T.card[best].part) {
                p.push_back({ il, side, 0, {} });
            }
            p.back().experts.push_back(e);
            p.back().size += size;
        }
    }
}

static void tier_ready() {
    for (int k = 0; k < T.s.n_cards; k++) {
        T.card[k].plan.clear();
        T.card[k].first.clear();
    }
    size_t missing = 0;
    for (int il = 0; il < (int) T.layers.size(); il++) {
        std::vector<tier_part> parts[MOE_TIER_CARDS];
        std::vector<int16_t> v;
        for (int e = 0; e < IQ_NEXP && T.layers[il].t_gu >= 0; e++) {
            if (T.layers[il].l.card[e] < 0) {
                v.push_back(e);
                missing += T.layers[il].l.size;
            }
        }
        tier_share(il, v, parts);
        for (int k = 0; k < T.s.n_cards; k++) {
            tier_card & c = T.card[k];
            c.first.push_back((int32_t) c.plan.size());
            for (tier_part & p : parts[k]) {
                c.plan.push_back(std::move(p));
            }
        }
    }
    for (int k = 0; k < T.s.n_cards; k++) {
        T.card[k].first.push_back((int32_t) T.card[k].plan.size());
    }
    GGML_LOG_INFO("%s: %.1f GiB of experts come over the links in a batch\n", __func__, missing/1024.0/1024.0/1024.0);
}

// GGML_CUDA_TIER_LOG=1: when the parts travel
struct tier_log { int card, il; size_t size; double queued; cudaEvent_t a, b; };
static std::vector<tier_log> g_tier_log;
static cudaEvent_t g_tier_zero[MOE_TIER_CARDS];
static bool tier_logs() {
    static const bool on = getenv("GGML_CUDA_TIER_LOG") != nullptr;
    return on;
}
static void tier_log_event(cudaEvent_t & e, cudaStream_t s) {
    CUDA_CHECK(hipEventCreate(&e));
    CUDA_CHECK(cudaEventRecord(e, s));
}
static void tier_log_print() {
    for (const tier_log & l : g_tier_log) {
        float a = 0, b = 0;
        (void) hipEventElapsedTime(&a, g_tier_zero[l.card], l.a);
        (void) hipEventElapsedTime(&b, g_tier_zero[l.card], l.b);
        fprintf(stderr, "part card %d layer %d %.0f MiB queued %.1f start %.1f end %.1f ms\n", l.card, l.il, l.size/1048576.0, l.queued, a, b);
    }
}

struct tier_tick { int card; const void * s; const char * name; cudaEvent_t e; };
static std::vector<tier_tick> g_tier_ticks;
bool g_tier_prof = false;
void ggml_cuda_tier_tick_(const char * name, cudaStream_t s) {
    tier_tick t = { -1, (const void *) s, name, nullptr };
    CUDA_CHECK(cudaGetDevice(&t.card));
    tier_log_event(t.e, s);
    g_tier_ticks.push_back(t);
    static const bool alone = getenv("DB_ALONE") != nullptr; // nothing runs next to a stage
    if (alone) {
        CUDA_CHECK(cudaStreamSynchronize(s));
    }
}
void ggml_cuda_tier_ticks(const char * file) { // the queues have to be through
    FILE * f = fopen(file, "w");
    cudaEvent_t zero[GGML_CUDA_MAX_DEVICES] = {};
    for (const tier_tick & t : g_tier_ticks) {
        zero[t.card] = zero[t.card] ? zero[t.card] : t.e;
        float a = 0;
        ggml_cuda_set_device(t.card);
        (void) hipEventElapsedTime(&a, zero[t.card], t.e);
        fprintf(f, "%d %p %s %.3f\n", t.card, t.s, t.name, a);
    }
    fclose(f);
    g_tier_ticks.clear();
}

// from the addresses of the experts in host memory to those for the cards. UINT64_MAX: the memory is not pinned
static uint64_t tier_shift(tier_layer & x, const int side) {
    if (!x.shift_known[side]) {
        const uint8_t * lo = nullptr, * hi = nullptr;
        for (int e = 0; e < IQ_NEXP; e++) {
            const uint8_t * h = x.l.host[side][e];
            lo = h && (!lo || h < lo) ? h : lo;
            hi = h && (!hi || h > hi) ? h : hi;
        }
        void * a = nullptr, * b = nullptr;
        const bool ok = lo && hipHostGetDevicePointer(&a, (void *) lo, 0) == hipSuccess && hipHostGetDevicePointer(&b, (void *) hi, 0) == hipSuccess &&
            (const uint8_t *) a - lo == (const uint8_t *) b - hi;
        (void) cudaGetLastError();
        x.shift[side]       = ok ? (uint64_t) (uintptr_t) a - (uint64_t) (uintptr_t) lo : UINT64_MAX;
        x.shift_known[side] = true;
    }
    return x.shift[side];
}

// queue the copies of a part, returns its number; the table is for its kernels
static int64_t tier_upload(tier_card & c, const tier_part & p, const int32_t held) {
    const int64_t i = c.n_up++;
    const int     at = (int) (i % c.n_parts);
    const ggml_moe_tier_layer & l = T.layers[p.il].l;
    int32_t * tab = c.tabs + (size_t) (i % TIER_TABS)*IQ_NEXP;
    std::fill(tab, tab + IQ_NEXP, -1);
    for (const tier_event & e : c.used[at]) {
        e.wait(c.up);
    }
    tier_log log = {};
    if (tier_logs()) {
        static double t0 = 0;
        const int k = (int) (&c - T.card);
        if (g_tier_zero[k] == nullptr) {
            tier_log_event(g_tier_zero[k], c.up);
            t0 = t0 == 0 ? ggml_time_us()/1e3 : t0;
        }
        log = { k, p.il, p.size, ggml_time_us()/1e3 - t0, nullptr, nullptr };
        tier_log_event(log.a, c.up);
    }
    size_t o = c.ring + at*c.part, n = 0;
    tier_layer & x = T.layers[p.il];
    const uint8_t * const * host = l.host[p.side];
    const uint64_t shift = tier_shift(x, p.side);
    const bool    mapped = shift != UINT64_MAX && held < 0; // the DMA engine is better at large pieces, but HIP loses a signal with every copy
    const uint8_t * from = nullptr;
    size_t run = 0;
    auto copy = [&](const size_t end) {
        CUDA_CHECK(cudaMemcpyAsync(c.base + end - run, from, run, cudaMemcpyHostToDevice, c.up));
        c.queued++;
        run = 0;
    };
    size_t need = 0;
    for (const int e : p.experts) {
        need += (tier_side(x, e, p.side)/256 + TIER_PIECE - 1)/TIER_PIECE;
    }
    if (c.listed + need > TIER_LIST) {
        c.listed = 0;
    }
    tier_piece * list = c.list + c.listed;
    for (const int e : p.experts) {
        const int64_t at0 = ((int64_t) o - (int64_t) iq_first(e, p.side)*iq_share(x.t_gu, x.t_d))/256;
        GGML_ASSERT(at0 >= 0);
        tab[e] = (int32_t) at0;
        const uint32_t units = tier_side(x, e, p.side)/256;
        const uint64_t src   = (uint64_t) (uintptr_t) host[e] + shift;
        if (!mapped) {
            if (run > 0 && host[e] != from + run) {
                copy(o);
            }
            from = run > 0 ? from : host[e];
            run += (size_t) units*256;
        }
        for (uint32_t u = 0; mapped && u < units; u += TIER_PIECE) {
            list[n++] = { src + (uint64_t) u*256, (uint32_t) (o/256) + u, std::min(TIER_PIECE, units - u) };
        }
        o += (size_t) units*256;
    }
    if (run > 0) {
        copy(o);
    }
    if (n > 0) {
        tier_gather<<<(int) std::min<size_t>(16, (n + 3)/4), 256, 0, c.up>>>(list, (char *) c.base, (uint32_t) n);
        CUDA_CHECK(cudaGetLastError());
    }
    c.listed += n;
    c.queued++;
    c.filled[at].record(c.up);
    c.queued++;
    if (log.size > 0) {
        tier_log_event(log.b, c.up);
        g_tier_log.push_back(log);
    }
    c.held[at] = held;
    T.sent += p.side == 0 ? p.experts.size() : 0;
    return i;
}

// HIP keeps the commands of a stream until somebody waits for it: do that when the copies are through
static void tier_tidy(tier_card & c) {
    if (c.queued < 256 || (c.queued < 8192 && (hipStreamQuery(c.up) != hipSuccess || hipStreamQuery(c.down) != hipSuccess))) {
        (void) cudaGetLastError();
        return;
    }
    CUDA_CHECK(cudaStreamSynchronize(c.up));
    CUDA_CHECK(cudaStreamSynchronize(c.down));
    c.queued = 0;
}

static void tier_ahead(tier_card & c) { // fill the free parts with what comes next
    const int64_t N = (int64_t) c.plan.size();
    while (c.n_up - c.n_use < c.n_parts && (c.next < N || (T.more > 0 && N > 0))) {
        const int64_t i = c.next % N;
        tier_upload(c, c.plan[i], (int32_t) i);
        c.next = i + 1;
    }
}

static size_t tier_shared_size() {
    return GGML_PAD(ggml_cuda_repack_q8_0_size(IQ_NE, TS_F), 256)*2 + GGML_PAD(ggml_cuda_repack_q8_0_size(TS_F, IQ_NE), 256);
}

static void tier_shared_put(const int card, const size_t at, const void * gate, const void * up, const void * down) {
    const size_t row = ggml_row_size(GGML_TYPE_Q8_0, IQ_NE), col = ggml_row_size(GGML_TYPE_Q8_0, IQ_FF), n = ggml_row_size(GGML_TYPE_Q8_0, TS_F);
    const size_t a = GGML_PAD(ggml_cuda_repack_q8_0_size(IQ_NE, TS_F), 256);
    std::vector<uint8_t> v(tier_shared_size()), part(n*IQ_NE);
    ggml_cuda_repack_q8_0((const char *) gate + (size_t) card*TS_F*row, v.data(),     IQ_NE, TS_F);
    ggml_cuda_repack_q8_0((const char *) up   + (size_t) card*TS_F*row, v.data() + a, IQ_NE, TS_F);
    for (int r = 0; r < IQ_NE; r++) {
        memcpy(part.data() + r*n, (const char *) down + r*col + card*n, n);
    }
    ggml_cuda_repack_q8_0(part.data(), v.data() + 2*a, TS_F, IQ_NE);
    tier_put(card, at, v.data(), v.size());
}

// y: output of the hidden units of this card
static void tier_shared(tier_card & c, const ggml_moe_tier_layer & l, const int k, const int8_t * q, const uint32_t * qs, const int n, float * y, cudaStream_t s) {
    const uint8_t * w = c.base + l.shared[k];
    const size_t    a = GGML_PAD(ggml_cuda_repack_q8_0_size(IQ_NE, TS_F), 256);
    tier_gq<<<std::min(240, (n + 7)/8*3), 256, 0, s>>>((const char *) q, qs, c.xg, n);
    for (int t = 0; t < n; t += TS_CHUNK) {
        const int    m = std::min(n - t, TS_CHUNK);
        const char * x = c.xg + (size_t) (t/8)*IQ_XK*TS_XS;
        ggml_cuda_gq_gemm(w,     x, c.gate, c.part_g, IQ_NE, TS_F, m, s);
        ggml_cuda_gq_gemm(w + a, x, c.up_h, c.part_g, IQ_NE, TS_F, m, s);
        tier_act<<<std::min(480, (m*TS_F + 255)/256), 256, 0, s>>>(c.gate, c.up_h, (int64_t) m*TS_F, l.shared_limit > 0.0f ? l.shared_limit : INFINITY);
        ggml_cuda_gq_quantize(c.gate, TS_F, c.hg, TS_F, m, s);
        ggml_cuda_gq_gemm(w + 2*a, c.hg, y + (size_t) t*IQ_NE, c.part_g, TS_F, IQ_NE, m, s);
    }
    CUDA_CHECK(cudaGetLastError());
}

static void tier_run(tier_card & c, const tier_layer & x, const ggml_cuda_iq_args & args, const int32_t * places, const int side, bool & first, cudaStream_t s, void * scratch) {
    ggml_cuda_iq_args a = args;
    a.slot_of = places;
    a.side    = side;
    a.base    = c.base;
    ggml_cuda_iq_pass(a, x.t_gu, x.t_d, scratch, first, s);
    first = false;
}

// what these tokens need
static void tier_need(const int il, const int32_t * v, const int64_t n, std::vector<tier_part> (&parts)[MOE_TIER_CARDS], bool (&stay)[MOE_TIER_CARDS]) {
    const tier_layer & L = T.layers[il];
    std::vector<int32_t> count(IQ_NEXP, 0);
    for (int64_t i = 0; i < n; i++) {
        count[v[i]]++;
    }
    std::vector<int16_t> miss;
    std::fill(stay, stay + MOE_TIER_CARDS, false);
    for (int e = 0; e < IQ_NEXP; e++) {
        if (count[e] == 0) {
            continue;
        }
        if (L.l.card[e] >= 0) {
            stay[L.l.card[e]] = true;
            T.hit += count[e];
        } else {
            miss.push_back(e);
            T.miss += count[e];
        }
    }
    tier_share(il, miss, parts);
}

static void tier_start(tier_card & c, const int il, const int n_parts) {
    // the ring goes on where the last layer has left it, or it starts here
    if (n_parts > 0 && (c.n_up == c.n_use || c.held[c.n_use % c.n_parts] != c.first[il])) {
        c.n_use = c.n_up;
        c.next  = c.first[il];
    }
    tier_ahead(c);
}

static struct {
    std::vector<tier_part> parts[MOE_TIER_CARDS];
    bool stay[MOE_TIER_CARDS];
    bool blind;
} N;

void ggml_cuda_tier_plan(const int il, const int32_t * ids, const int64_t n) {
    N.blind = ids == nullptr;
    for (int k = 0; k < T.s.n_cards; k++) {
        N.parts[k].clear();
        N.stay[k] = T.layers[il].here[k] != nullptr;
    }
    if (!N.blind) {
        tier_need(il, ids, n, N.parts, N.stay);
    }
}

void ggml_cuda_tier_card(const int k, const int il, ggml_cuda_tier_work * w, const int lanes) {
    const tier_layer & L = T.layers[il];
    tier_card & c = T.card[k];
    tier_tidy(c);
    const int n_parts = N.blind ? c.first[il + 1] - c.first[il] : (int) N.parts[k].size();
    for (int i = 0; i < lanes; i++) {
        w[i].a.limit = L.l.limit > 0.0f ? L.l.limit : INFINITY;
    }
    if (N.blind) {
        tier_start(c, il, n_parts);
    }
    for (int i = 0; i < lanes && N.stay[k]; i++) {
        ggml_cuda_tier_tick("w.0", w[i].stream);
        tier_run(c, L, w[i].a, L.here[k], -1, w[i].first, w[i].stream, w[i].scratch);
        ggml_cuda_tier_tick("hot", w[i].stream);
    }
    for (int p = 0; p < n_parts; p++) {
        if (!N.blind) {
            c.n_use = tier_upload(c, N.parts[k][p], -1);
        }
        const int at = (int) (c.n_use % c.n_parts), side = N.blind ? c.plan[c.first[il] + p].side : N.parts[k][p].side;
        GGML_ASSERT(!N.blind || c.held[at] == c.first[il] + p);
        for (int i = 0; i < lanes; i++) {
            c.filled[at].wait(w[i].stream);
            ggml_cuda_tier_tick("w.part", w[i].stream);
            tier_run(c, L, w[i].a, c.tabs + (size_t) (c.n_use % TIER_TABS)*IQ_NEXP, side, w[i].first, w[i].stream, w[i].scratch);
            c.used[at][i].record(w[i].stream);
            ggml_cuda_tier_tick("cold", w[i].stream);
        }
        c.n_use++;
        if (N.blind) {
            tier_ahead(c);
        }
    }
}

static void tier_batch(tier_card & h, const int kh, const int il, const float * x, const int64_t s1, const int32_t * ids, const int64_t si1, const float * w, const int n, float * dst) {
    const tier_layer & L = T.layers[il];
    const int     K = T.s.n_cards;
    tier_round &  r = T.round[T.n_round++ % 2];
    const bool    blind = n >= T.s.min_blind;
    const size_t  oq = (size_t) n*IQ_NE, oi = oq + (size_t) n*IQ_XK*4, ow = oi + (size_t) n*IQ_USED*4; // in a buffer of inputs
    cudaStream_t  sh = h.ctx->stream();

    for (int k = 0; k < K; k++) {
        T.card[k].queued += 4;
        ggml_cuda_set_device(T.card[k].device);
        tier_tidy(T.card[k]);
    }
    ggml_cuda_set_device(h.device);
    h.in_sent.wait(sh); // the copy of the last batch has left the buffer
    ggml_cuda_iq_quant(x, s1, (int8_t *) h.in, (uint32_t *) (h.in + oq), n, sh);
    const int blocks = std::min(64, (n*IQ_USED + 255)/256);
    tier_rows<<<blocks, 256, 0, sh>>>(ids, si1, (int32_t *) (h.in + oi), n);
    tier_rows<<<blocks, 256, 0, sh>>>((const int32_t *) w, IQ_USED, (int32_t *) (h.in + ow), n);
    CUDA_CHECK(cudaGetLastError());
    h.mark.record(sh);
    h.mark.wait(h.down);
    for (int k = 0; k < K; k++) {
        r.got[k].wait(h.down); // the other cards have read the inputs of the last round
    }
    tier_to_host(r.in, h.in, tier_in(n), h.down);
    r.sent[kh].record(h.down);
    h.in_sent.record(h.down);

    std::vector<tier_part> parts[MOE_TIER_CARDS];
    bool stay[MOE_TIER_CARDS];
    for (int k = 0; k < K; k++) {
        stay[k] = L.here[k] != nullptr;
    }
    if (!blind) {
        r.sent[kh].sync();
        tier_need(il, (const int32_t *) (r.in + oi), (int64_t) n*IQ_USED, parts, stay);
    }

    std::vector<int> others;
    for (int j = 0; j < K; j++) {
        const int   k = (kh + 1 + j) % K; // the card of the layer is the last one
        tier_card & c = T.card[k];
        const bool  own = k == kh;
        const int   n_parts = blind ? c.first[il + 1] - c.first[il] : (int) parts[k].size();
        if (!own && !stay[k] && n_parts == 0 && L.l.shared[k] == 0) {
            continue;
        }
        ggml_cuda_set_device(c.device);
        cudaStream_t s = c.ctx->stream();
        if (!own) {
            c.in_sent.wait(s);
            r.sent[kh].wait(s);
            tier_fetch<<<120, 256, 0, s>>>(r.in, c.in, tier_in(n));
            CUDA_CHECK(cudaGetLastError());
            r.got[k].record(s);
            others.push_back(k);
        }
        ggml_cuda_iq_args a = {};
        a.q     = (const int8_t *) c.in;
        a.qs    = (const uint32_t *) (c.in + oq);
        a.ids   = (const int32_t *) (c.in + oi);
        a.w     = (const float *) (c.in + ow);
        a.T     = n;
        a.n_win = std::max(IQ_TN, std::min(T.s.n_window, n*IQ_USED));
        a.limit = L.l.limit > 0.0f ? L.l.limit : INFINITY;
        a.y     = own ? dst : c.y;
        bool first = true;
        if (L.l.shared[k] != 0) {
            tier_shared(c, L.l, k, a.q, a.qs, n, a.y, s);
            first = false;
        }
        if (blind) {
            tier_start(c, il, n_parts);
        }
        if (stay[k]) {
            tier_run(c, L, a, L.here[k], -1, first, s, c.scratch);
        }
        for (int p = 0; p < n_parts; p++) {
            if (!blind) {
                c.n_use = tier_upload(c, parts[k][p], -1);
            }
            const int at = (int) (c.n_use % c.n_parts), side = blind ? c.plan[c.first[il] + p].side : parts[k][p].side;
            GGML_ASSERT(!blind || c.held[at] == c.first[il] + p);
            c.filled[at].wait(s);
            tier_run(c, L, a, c.tabs + (size_t) (c.n_use % TIER_TABS)*IQ_NEXP, side, first, s, c.scratch);
            c.used[at][0].record(s);
            c.n_use++;
            if (blind) {
                tier_ahead(c);
            }
        }
        if (own) {
            if (first) {
                CUDA_CHECK(cudaMemsetAsync(dst, 0, (size_t) n*IQ_NE*4, s));
            }
            continue;
        }
        r.done[k].wait(s); // the last sum has left the buffer
        T.round[T.n_round % 2].done[k].wait(s);
        tier_pack<<<std::min(1024, (n*(IQ_NE/32) + 255)/256), 256, 0, s>>>(c.y, c.sum, n);
        CUDA_CHECK(cudaGetLastError());
        c.mark.record(s);
        c.mark.wait(c.down);
        for (int q = 0; q < K; q++) {
            r.added[q].wait(c.down);
        }
        tier_to_host(r.sum[k], c.sum, tier_sum(n), c.down);
        r.done[k].record(c.down);
    }

    ggml_cuda_set_device(h.device);
    if (!others.empty()) { // its own last sum has left the buffer
        T.round[0].done[kh].wait(sh);
        T.round[1].done[kh].wait(sh);
    }
    for (int k : others) {
        r.done[k].wait(sh);
        tier_fetch<<<120, 256, 0, sh>>>(r.sum[k], h.sum, tier_sum(n));
        tier_add<<<std::min(1024, (n*(IQ_NE/32) + 255)/256), 256, 0, sh>>>(dst, h.sum, n);
    }
    CUDA_CHECK(cudaGetLastError());
    r.added[kh].record(sh);
}

bool ggml_cuda_tier_supported(const ggml_tensor * op) {
    const ggml_tensor * x = op->src[0], * ids = op->src[1], * w = op->src[2];
    return x && ids && w && x->type == GGML_TYPE_F32 && x->ne[0] == IQ_NE && ids->type == GGML_TYPE_I32 && ids->ne[0] == IQ_USED && w->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(w) && op->type == GGML_TYPE_F32 && ggml_is_contiguous(op);
}

void ggml_cuda_tier(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    const ggml_tensor * x = dst->src[0], * ids = dst->src[1], * w = dst->src[2];
    const int il = dst->op_params[GGML_INTERNAL_OP_PARAMS];
    int kh = -1;
    for (int k = 0; k < T.s.n_cards; k++) {
        if (T.card[k].ctx == &ctx) {
            kh = k;
        }
    }
    GGML_ASSERT(kh >= 0 && il < (int) T.layers.size() && T.layers[il].t_gu >= 0 && dst->ne[1] <= T.s.n_tokens);
    tier_batch(T.card[kh], kh, il, (const float *) x->data, x->nb[1]/4, (const int32_t *) ids->data, ids->nb[1]/4, (const float *) w->data, (int) dst->ne[1], (float *) dst->data);
#else
    GGML_UNUSED(ctx); GGML_UNUSED(dst);
#endif
}

static void tier_free() {
    if (tier_logs()) {
        tier_log_print();
    }
    for (int k = 0; k < T.s.n_cards; k++) {
        tier_card & c = T.card[k];
        ggml_cuda_set_device(c.device);
        CUDA_CHECK(cudaStreamSynchronize(c.up));
        CUDA_CHECK(cudaStreamSynchronize(c.down));
        CUDA_CHECK(cudaFree(c.base)); // waits for the kernels
    }
    T.s.n_cards = 0;
}

bool ggml_cuda_tier_copy(void * dst, const void * src, const size_t n, cudaStream_t s) {
#if defined(GGML_USE_HIP)
    if (T.s.n_cards == 0 || n == 0 || n % 16 != 0 || (uintptr_t) dst % 16 != 0 || (uintptr_t) src % 16 != 0) {
        return false;
    }
    hipPointerAttribute_t a, b;
    if (hipPointerGetAttributes(&a, dst) != hipSuccess || hipPointerGetAttributes(&b, src) != hipSuccess || a.devicePointer == nullptr || b.devicePointer == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    if (n % 4096 == 0) {
        tier_fetch<<<(int) std::min<size_t>(120, (n + 16383)/16384), 256, 0, s>>>((const char *) b.devicePointer, (char *) a.devicePointer, n);
    } else {
        tier_send<<<(int) std::min<size_t>(16, (n + 16383)/16384), 256, 0, s>>>((const char *) b.devicePointer, (char *) a.devicePointer, n);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED(dst); GGML_UNUSED(src); GGML_UNUSED(n); GGML_UNUSED(s);
    return false;
#endif
}

struct tier_ring { // from a card to another one
    static constexpr int    N    = 8;
    static constexpr size_t PART = (size_t) 16 << 20;
    char *     host = nullptr;
    int        next = 0;
    tier_event sent[N], got[N];
};
static tier_ring g_tier_ring[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_DEVICES];

bool ggml_cuda_tier_link(const int from, const int to, const void * src, void * dst, const size_t n, cudaStream_t out, cudaStream_t in) {
    if (T.s.n_cards == 0 || n % 4096 != 0) {
        return false;
    }
    tier_ring & r = g_tier_ring[from][to];
    if (r.host == nullptr) {
        r.host = (char *) tier_host_alloc(r.N*r.PART);
    }
    for (size_t o = 0; o < n; o += r.PART, r.next = (r.next + 1) % r.N) {
        const size_t m = std::min(n - o, r.PART);
        char * h = r.host + r.next*r.PART;
        ggml_cuda_set_device(from);
        r.got[r.next].wait(out);
        tier_send<<<16, 256, 0, out>>>((const char *) src + o, h, m);
        r.sent[r.next].record(out);
        ggml_cuda_set_device(to);
        r.sent[r.next].wait(in);
        tier_fetch<<<120, 256, 0, in>>>(h, (char *) dst + o, m);
        r.got[r.next].record(in);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_tier_get_view(const int k, const int il, ggml_cuda_tier_view & v) {
    if (T.s.n_cards != MOE_TIER_CARDS || il >= (int) T.layers.size() || T.layers[il].t_gu < 0 || T.layers[il].l.shared[k] == 0) {
        return false;
    }
    const tier_layer & x = T.layers[il];
    v.base         = T.card[k].base;
    v.shared       = T.card[k].base + x.l.shared[k];
    v.shared_up    = GGML_PAD(ggml_cuda_repack_q8_0_size(IQ_NE, TS_F), 256);
    v.limit        = x.l.limit > 0.0f ? x.l.limit : INFINITY;
    v.shared_limit = x.l.shared_limit > 0.0f ? x.l.shared_limit : INFINITY;
    v.gate_up      = x.t_gu;
    v.side         = T.card[k].side;
    v.down         = x.t_d;
    for (int e = 0; e < MOE_TIER_EXPERTS; e++) {
        v.place[e] = (int32_t) (x.l.at[e]/256);
        v.host[0][e] = x.l.host[0][e];
        v.host[1][e] = x.l.host[1][e];
        v.where[e] = x.l.card[e] >= 0 ? x.l.card[e] : (int8_t) MOE_TIER_CARDS;
    }
    return true;
}

const ggml_moe_tier_iface * ggml_cuda_tier_get() {
    static const ggml_moe_tier_iface f = {
        tier_init, tier_put, tier_set_layer, tier_shared_size, tier_shared_put, tier_ready, [](int n) { T.more = n; },
        [](int64_t * hit, int64_t * miss, int64_t * sent) { *hit = T.hit; *miss = T.miss; *sent = T.sent; },
        tier_free,
        [](ggml_type gu, ggml_type d) { const int a = iq_type_of(gu), b = iq_type_of(d); return a < 0 || b < 0 ? (size_t) 0 : (size_t) iq_share(a, b)*IQ_SH; },
        [](ggml_type gu, ggml_type d, int e, int side) { return (size_t) (iq_first(e, side + 1) - iq_first(e, side))*iq_share(iq_type_of(gu), iq_type_of(d)); },
        iq_pack,
    };
    return &f;
}
