#include "gcn-tier.cuh"
#include "gcn-iq.cuh"
#include "gcn-q8.cuh"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <memory>
#include <vector>

static_assert(MOE_TIER_EXPERTS == IQ_NEXP, "");

// what a card needs of a batch: activations, their scales, ids, weights
static size_t tier_in(const int64_t T)  { return (size_t) T*(IQ_NE + (IQ_XK + 2*IQ_USED)*4); }
static size_t tier_sum(const int64_t T) { return (size_t) T*(IQ_NE*2 + IQ_NE/32*4); } // int16 with a scale for 32 values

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

static constexpr int TIER_TABS = 1024, TIER_PARTS = 32;

struct tier_part { // experts that go to a part of the ring together
    int il;
    std::vector<int16_t> experts;
};

struct tier_card {
    int            device = -1, node = 0, n_parts = 0;
    ggml_backend_cuda_context * ctx = nullptr;
    uint8_t *      base = nullptr; // arena
    size_t         ring = 0, part = 0;
    cudaStream_t   up = nullptr, down = nullptr; // copies next to the kernels
    // buffers
    char *         in = nullptr, * scratch = nullptr, * sum = nullptr;
    float *        y = nullptr;
    int32_t *      tabs = nullptr; // [TIER_TABS][n_expert] places for the kernels, in host memory
    // the ring
    tier_event     filled[TIER_PARTS], used[TIER_PARTS];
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

static void * tier_host_alloc(const size_t size) {
    void * p = nullptr;
    CUDA_CHECK(hipHostMalloc(&p, size, hipHostMallocCoherent | hipHostMallocMapped));
    return p;
}

static bool tier_init(ggml_moe_tier_setup * s) {
#if defined(GGML_USE_HIP)
    GGML_ASSERT(T.s.n_cards == 0 && s->n_cards <= MOE_TIER_CARDS && s->ring/s->part <= TIER_PARTS && s->ring/s->part >= 2);
    const size_t scratch = ggml_cuda_iq_scratch(s->n_tokens, s->n_window);
    for (int k = 0; k < s->n_cards; k++) {
        tier_card & c = T.card[k];
        c.ctx    = (ggml_backend_cuda_context *) s->backend[k]->context;
        c.device = c.ctx->device;
        c.node   = s->node[k];
        ggml_cuda_set_device(c.device);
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
        c.part    = s->part & ~(size_t) 4095;
        c.n_parts = (int) (s->ring/c.part);
        c.ring    = (uint8_t *) place(c.n_parts*c.part) - c.base;
        c.held.assign(c.n_parts, -1);
        c.tabs    = (int32_t *) tier_host_alloc((size_t) TIER_TABS*IQ_NEXP*4);
        CUDA_CHECK(cudaStreamCreateWithFlags(&c.up,   cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamCreateWithFlags(&c.down, cudaStreamNonBlocking));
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

// experts to the cards next to their memory, parts of the ring. load: bytes that the cards have already
static void tier_share(const int il, const std::vector<int16_t> & v, std::vector<tier_part> (&res)[MOE_TIER_CARDS]) {
    const tier_layer & x = T.layers[il];
    size_t load[MOE_TIER_CARDS] = {};
    for (int16_t e : v) {
        int best = -1;
        for (int k = 0; k < T.s.n_cards; k++) {
            if ((T.card[k].node == x.l.node[e] || x.l.node[e] < 0) && (best < 0 || load[k] < load[best])) {
                best = k;
            }
        }
        GGML_ASSERT(best >= 0);
        load[best] += x.l.size;
        std::vector<tier_part> & p = res[best];
        if (p.empty() || (p.back().experts.size() + 1)*x.l.size > T.card[best].part) {
            p.push_back({ il, {} });
        }
        p.back().experts.push_back(e);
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

// queue the copies of a part, returns its number; the table is for its kernels
static int64_t tier_upload(tier_card & c, const tier_part & p, const int32_t held) {
    const int64_t i = c.n_up++;
    const int     at = (int) (i % c.n_parts);
    const ggml_moe_tier_layer & l = T.layers[p.il].l;
    int32_t * tab = c.tabs + (size_t) (i % TIER_TABS)*IQ_NEXP;
    std::fill(tab, tab + IQ_NEXP, -1);
    c.used[at].wait(c.up);
    const size_t o = c.ring + at*c.part;
    for (size_t a = 0; a < p.experts.size();) {
        size_t n = 1;
        while (a + n < p.experts.size() && l.host[p.experts[a + n]] == l.host[p.experts[a]] + n*l.size) {
            n++;
        }
        CUDA_CHECK(cudaMemcpyAsync(c.base + o + a*l.size, l.host[p.experts[a]], n*l.size, cudaMemcpyHostToDevice, c.up));
        a += n;
    }
    for (size_t a = 0; a < p.experts.size(); a++) {
        tab[p.experts[a]] = (int32_t) ((o + a*l.size)/256);
    }
    c.filled[at].record(c.up);
    c.held[at] = held;
    T.sent += p.experts.size();
    return i;
}

static void tier_ahead(tier_card & c) { // fill the free parts with what comes next
    const int64_t N = (int64_t) c.plan.size();
    while (c.n_up - c.n_use < c.n_parts && (c.next < N || (T.more > 0 && N > 0))) {
        const int64_t i = c.next % N;
        tier_upload(c, c.plan[i], (int32_t) i);
        c.next = i + 1;
    }
}

static void tier_run(tier_card & c, const tier_layer & x, const ggml_cuda_iq_args & args, const int32_t * places, bool & first, cudaStream_t s) {
    ggml_cuda_iq_args a = args;
    a.slot_of = places;
    a.base    = c.base;
    ggml_cuda_iq_pass(a, x.t_gu, x.t_d, c.scratch, first, s);
    first = false;
}

static void tier_batch(tier_card & h, const int kh, const int il, const float * x, const int64_t s1, const int32_t * ids, const int64_t si1, const float * w, const int n, float * dst) {
    const tier_layer & L = T.layers[il];
    const int     K = T.s.n_cards;
    tier_round &  r = T.round[T.n_round++ % 2];
    const bool    blind = n >= T.s.min_blind;
    const size_t  oq = (size_t) n*IQ_NE, oi = oq + (size_t) n*IQ_XK*4, ow = oi + (size_t) n*IQ_USED*4; // in a buffer of inputs
    cudaStream_t  sh = h.ctx->stream();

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
    CUDA_CHECK(cudaMemcpyAsync(r.in, h.in, tier_in(n), cudaMemcpyDeviceToHost, h.down));
    r.sent[kh].record(h.down);
    h.in_sent.record(h.down);

    std::vector<tier_part> parts[MOE_TIER_CARDS];
    bool stay[MOE_TIER_CARDS];
    for (int k = 0; k < K; k++) {
        stay[k] = L.here[k] != nullptr;
    }
    if (!blind) {
        r.sent[kh].sync();
        const int32_t * v = (const int32_t *) (r.in + oi);
        std::vector<int32_t> count(IQ_NEXP, 0);
        for (int64_t i = 0; i < (int64_t) n*IQ_USED; i++) {
            count[v[i]]++;
        }
        std::vector<int16_t> miss;
        std::fill(stay, stay + K, false);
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

    std::vector<int> others;
    for (int j = 0; j < K; j++) {
        const int   k = (kh + 1 + j) % K; // the card of the layer is the last one
        tier_card & c = T.card[k];
        const bool  own = k == kh;
        const int   n_parts = blind ? c.first[il + 1] - c.first[il] : (int) parts[k].size();
        if (!own && !stay[k] && n_parts == 0) {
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
        if (blind) {
            // the ring goes on where the last layer has left it, or it starts here
            if (n_parts > 0 && (c.n_up == c.n_use || c.held[c.n_use % c.n_parts] != c.first[il])) {
                c.n_use = c.n_up;
                c.next  = c.first[il];
            }
            tier_ahead(c);
        }
        if (stay[k]) {
            tier_run(c, L, a, L.here[k], first, s);
        }
        for (int p = 0; p < n_parts; p++) {
            if (!blind) {
                c.n_use = tier_upload(c, parts[k][p], -1);
            }
            const int at = (int) (c.n_use % c.n_parts);
            GGML_ASSERT(!blind || c.held[at] == c.first[il] + p);
            c.filled[at].wait(s);
            tier_run(c, L, a, c.tabs + (size_t) (c.n_use % TIER_TABS)*IQ_NEXP, first, s);
            c.used[at].record(s);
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
        CUDA_CHECK(cudaMemcpyAsync(r.sum[k], c.sum, tier_sum(n), cudaMemcpyDeviceToHost, c.down));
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
    for (int k = 0; k < T.s.n_cards; k++) {
        tier_card & c = T.card[k];
        ggml_cuda_set_device(c.device);
        CUDA_CHECK(cudaStreamSynchronize(c.up));
        CUDA_CHECK(cudaStreamSynchronize(c.down));
        CUDA_CHECK(cudaFree(c.base)); // waits for the kernels
    }
    T.s.n_cards = 0;
}

const ggml_moe_tier_iface * ggml_cuda_tier_get() {
    static const ggml_moe_tier_iface f = {
        tier_init, tier_put, tier_set_layer, tier_ready, [](int n) { T.more = n; },
        [](int64_t * hit, int64_t * miss, int64_t * sent) { *hit = T.hit; *miss = T.miss; *sent = T.sent; },
        tier_free,
        [](ggml_type gu, ggml_type d) { const int a = iq_type_of(gu), b = iq_type_of(d); return a < 0 || b < 0 ? (size_t) 0 : (size_t) iq_share(a, b)*IQ_SH; },
        iq_pack,
    };
    return &f;
}
