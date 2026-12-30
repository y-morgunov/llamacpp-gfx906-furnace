#include "gcn-heads.cuh"
#include "gcn-cards.cuh"
#include "gcn-da.cuh"
#include "gcn-gemm.cuh"
#include "gcn-q8.cuh"
#include "repack-gcn.cuh"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <memory>
#include <vector>

#define HD_E     5120
#define HD_ROWS  (HD_E/HEADS_CARDS) // of the result, for a card
#define HD_Q     1280 // reduced query
#define HD_NH    16   // heads of a card
#define HD_A     4096 // values of a group of 8 heads
#define HD_R     1024 // reduced output of a group
#define HD_ROW   1280 // bytes of a compressed row: 512 values, 128 of its index key
#define HD_BEFORE (DA_WIN - 1)
#define HD_CHUNK 1024 // tokens in work at a time, at most
#define HD_XS    576  // of the activations of gq_gemm: bytes of 8 tokens and 64 values
#define HD_PART  ((size_t) 12 << 20)

// rows of the window, zeros for none
static __global__ void __launch_bounds__(256) hd_gather(const char * __restrict__ src, const int32_t * __restrict__ cells, char * __restrict__ dst, const int n) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const uint32_t lane = threadIdx.x & 63;
    for (int i = blockIdx.x*4 + (threadIdx.x >> 6); i < n; i += gridDim.x*4) {
        const int     c = cells[i];
        const tier_i4 x = ((const tier_i4 *) (src + (size_t) max(c, 0)*1024))[lane], zero = {};
        ((tier_i4 *) (dst + (size_t) i*1024))[lane] = c < 0 ? zero : x;
    }
#else
    GGML_UNUSED(src); GGML_UNUSED(cells); GGML_UNUSED(dst); GGML_UNUSED(n);
    NO_DEVICE_CODE;
#endif
}

struct hd_groups {
    const char * src[HEADS_CARDS*2];
};

// outputs of the 8 groups to one row of activations
static __global__ void __launch_bounds__(256) hd_spread(const hd_groups g, char * __restrict__ dst, const int stripes) {
#if defined(GGML_USE_HIP) && defined(GCN)
    constexpr uint32_t B = HD_R/64*HD_XS, Q = B/1024; // 9 KB of a group and a stripe
    const uint32_t lane = threadIdx.x & 63, U = stripes*Q*HEADS_CARDS*2;
    for (uint32_t u = (blockIdx.x*4 + (threadIdx.x >> 6))*4; u < U; u += gridDim.x*16) {
        tier_i4 x[4];
#pragma unroll
        for (uint32_t i = 0; i < 4; i++) {
            const uint32_t v = __builtin_amdgcn_readfirstlane(min(u + i, U - 1)), k = v/(stripes*Q);
            x[i] = ((const tier_i4 *) (g.src[k] + (size_t) (v - k*stripes*Q)*1024))[lane];
        }
#pragma unroll
        for (uint32_t i = 0; i < 4; i++) {
            const uint32_t v = min(u + i, U - 1), k = v/(stripes*Q), w = v - k*stripes*Q, s = w/Q;
            ((tier_i4 *) (dst + ((size_t) s*HEADS_CARDS*2 + k)*B + (w - s*Q)*1024))[lane] = x[i];
        }
    }
#else
    GGML_UNUSED(g); GGML_UNUSED(dst); GGML_UNUSED(stripes);
    NO_DEVICE_CODE;
#endif
}

static __global__ void __launch_bounds__(256) hd_half(const float * __restrict__ src, char * __restrict__ dst, const int64_t n) {
#if defined(GGML_USE_HIP) && defined(GCN)
    for (int64_t i = blockIdx.x*blockDim.x + threadIdx.x; i < n/8; i += gridDim.x*blockDim.x) {
        const tier_f4 a = ((const tier_f4 *) src)[i*2], b = ((const tier_f4 *) src)[i*2 + 1];
        auto two = [](const float x, const float y) MOE_INL {
            uint32_t u;
            asm("v_fma_mixlo_f16 %0, %1, 1.0, 0\nv_fma_mixhi_f16 %0, %2, 1.0, 0" : "=&v"(u) : "v"(x), "v"(y));
            return (int) u;
        };
        ((tier_i4 *) dst)[i] = (tier_i4) { two(a.x, a.y), two(a.z, a.w), two(b.x, b.y), two(b.z, b.w) };
    }
#else
    GGML_UNUSED(src); GGML_UNUSED(dst); GGML_UNUSED(n);
    NO_DEVICE_CODE;
#endif
}

// rows of a card to their place in the result
template <bool HALF>
static __global__ void __launch_bounds__(256) hd_join(const char * __restrict__ src, float * __restrict__ dst, const int T) {
#if defined(GGML_USE_HIP) && defined(GCN)
    for (int64_t i = blockIdx.x*blockDim.x + threadIdx.x; i < (int64_t) T*(HD_ROWS/8); i += gridDim.x*blockDim.x) {
        const int t = (int) (i/(HD_ROWS/8));
        tier_f4 * d = (tier_f4 *) (dst + (size_t) t*HD_E) + (i - (int64_t) t*(HD_ROWS/8))*2;
        tier_f4 a, b;
        if (HALF) {
            const tier_i4 x = ((const tier_i4 *) src)[i];
            auto one = [](const int v) MOE_INL { return __half2float(*(const __half *) &v); };
            a = (tier_f4) { one(x.x & 0xFFFF), one((int) ((uint32_t) x.x >> 16)), one(x.y & 0xFFFF), one((int) ((uint32_t) x.y >> 16)) };
            b = (tier_f4) { one(x.z & 0xFFFF), one((int) ((uint32_t) x.z >> 16)), one(x.w & 0xFFFF), one((int) ((uint32_t) x.w >> 16)) };
        } else {
            a = ((const tier_f4 *) src)[i*2];
            b = ((const tier_f4 *) src)[i*2 + 1];
        }
        d[0] = a;
        d[1] = b;
    }
#else
    GGML_UNUSED(src); GGML_UNUSED(dst); GGML_UNUSED(T);
    NO_DEVICE_CODE;
#endif
}

struct hd_card {
    int            device = -1;
    ggml_backend_cuda_context * ctx = nullptr;
    char *         base = nullptr;
    cudaStream_t   down = nullptr;
    std::vector<std::array<uint8_t *, HEADS_WEIGHTS>> w; // by layer
    float *        sinks = nullptr;                // [n_layer][HD_NH]
    char *         rows[HEADS_SRC] = {};
    char *         xq, * xi, * win, * iw, * xg[2], * xf, * half, * xa, * part, * scratch, * bits;
    int32_t *      lists, * top;
    float *        cs[2], * y, * oa, * yo, * iq;
    int64_t        batch = -1;                     // whose lists are here
    tier_event     mark, x_free, top_free, xg_free, half_free; // the last copy to the host has left the buffer
};

struct hd_round { // buffers of a layer in host memory; events belong to a card
    char *     xq, * xi, * win, * iw, * rows, * top[HEADS_CARDS], * xg[HEADS_CARDS][2], * half[HEADS_CARDS];
    tier_event x_sent[HEADS_CARDS], x_got[HEADS_CARDS], top_sent[HEADS_CARDS], top_got[HEADS_CARDS], xg_sent[HEADS_CARDS], xg_got[HEADS_CARDS],
               half_sent[HEADS_CARDS], half_got[HEADS_CARDS];
};

static constexpr int HD_LISTS = 4; // batches

static struct {
    ggml_heads_setup s = {};
    std::vector<ggml_heads_layer> layers;
    hd_card    card[HEADS_CARDS];
    hd_round   round[2];
    int64_t    n_round = 0, n_batch = 0;
    int32_t *  lists[HD_LISTS] = {};
    tier_event lists_got[HD_LISTS][HEADS_CARDS];
    std::vector<int32_t> vis[HEADS_SRC];
    ggml_heads_batch b = {};
    int64_t    valid[HEADS_SRC] = {}; // rows in the copies
    char *     stage = nullptr;       // host memory for hd_refill()
    size_t     stride = 0, nb = 0;    // of a list; bytes of the blocks of a token
    int        chunk = 0;             // tokens in work at a time
    size_t     scores = 0;            // bytes for the scores of the index
} H;

// lists of a batch, H.stride numbers each: cells of the window cache, places in the window, positions, visible rows of the sources
static size_t hd_list(const int i) { return i*H.stride; }

static int hd_split(const int T, const int k) { // first token of a card
    return k == HEADS_CARDS ? T : T/32*k/HEADS_CARDS*32;
}

static size_t hd_layout(hd_card & c, char * base) {
    const ggml_heads_setup & s = H.s;
    const size_t T = s.n_tokens;
    size_t at = 0;
    auto place = [&](auto *& p, const size_t size) {
        p = (std::remove_reference_t<decltype(p)>) (base + at);
        at += GGML_PAD(size, 4096);
    };
    c.w.resize(s.n_layer);
    for (int il = 0; il < s.n_layer; il++) {
        place(c.w[il][HEADS_Q_B], ggml_cuda_repack_q8_0_size(HD_Q, HD_NH*DA_HD));
        place(c.w[il][HEADS_O_A], ggml_cuda_repack_q8_0_size(HD_A, HD_R)*2);
        place(c.w[il][HEADS_O_B], ggml_cuda_repack_q8_0_size(HD_R*HEADS_CARDS*2, HD_ROWS));
        c.w[il][HEADS_I_B] = nullptr;
        if (H.layers[il].choose) {
            place(c.w[il][HEADS_I_B], DI_W);
        }
    }
    place(c.sinks, (size_t) s.n_layer*HD_NH*4);
    for (int i = 0; i < s.n_src; i++) {
        if (&c == &H.card[s.home[i]]) {
            c.rows[i] = (char *) s.rows[i];
        } else {
            place(c.rows[i], (size_t) s.n_rows[i]*HD_ROW + 4096);
        }
    }
    place(c.xq,    ggml_cuda_gq_x_size(HD_Q, T) + 4096);
    place(c.xi,    ggml_cuda_di_x_size(T) + 4096);
    place(c.win,   (T + HD_BEFORE)*1024 + 4096);
    place(c.iw,    T*128 + 4096);
    place(c.lists, hd_list(3 + s.n_src)*4 + 4096);
    place(c.cs[0], T*256);
    place(c.cs[1], T*256);
    place(c.top,   T*DA_TOP*4 + 4096);
    place(c.bits,  (T/HEADS_CARDS + 128)*H.nb);
    place(c.xg[0], ggml_cuda_gq_x_size(HD_R, T) + 4096);
    place(c.xg[1], ggml_cuda_gq_x_size(HD_R, T) + 4096);
    place(c.xf,    ggml_cuda_gq_x_size(HD_R*HEADS_CARDS*2, T) + 4096);
    place(c.yo,    T*HD_ROWS*4);
    place(c.half,  T*HD_ROWS*2 + 4096);
    place(c.part,  HD_PART);
    // the heads and the index share their memory
    const size_t shared = at;
    place(c.y,     (size_t) H.chunk*HD_NH*DA_HD*4);
    place(c.xa,    ggml_cuda_gq_x_size(HD_A, H.chunk));
    place(c.oa,    (size_t) H.chunk*HD_R*4);
    ggml_cuda_da_args a = {};
    a.T = H.chunk; a.nh = HD_NH; a.nk = DA_WIN + DA_TOP;
    place(c.scratch, ggml_cuda_da_plan(a, nullptr));
    const size_t heads = at;
    at = shared;
    place(c.iq,    (size_t) H.chunk*4096*4 + H.scores);
    at = std::max(at, heads);
    return at;
}

static bool heads_init(ggml_heads_setup * s) {
#if defined(GGML_USE_HIP)
    GGML_ASSERT(H.s.n_cards == 0 && s->n_cards == HEADS_CARDS && s->n_src <= HEADS_SRC);
    H.s = *s;
    H.layers.assign(s->layers, s->layers + s->n_layer);
    H.stride = GGML_PAD((size_t) s->n_tokens + HD_BEFORE, 64);
    H.nb = 8;
    for (const ggml_heads_layer & l : H.layers) {
        if (l.blocks) {
            H.nb = std::max(H.nb, (size_t) GGML_PAD((s->n_rows[l.src] + 7)/8, 64)/8);
        }
    }
    H.chunk = std::min(HD_CHUNK, GGML_PAD(s->n_tokens, 32));
    ggml_cuda_di_args most = {};
    most.T = H.chunk;
    for (int i = 0; i < s->n_src; i++) {
        most.n = std::max(most.n, (int) s->n_rows[i]);
    }
    H.scores = std::min((size_t) 96 << 20, ggml_cuda_di_plan(most, nullptr));
    const size_t T = s->n_tokens;
    for (int k = 0; k < HEADS_CARDS; k++) {
        hd_card & c = H.card[k];
        c.ctx    = (ggml_backend_cuda_context *) s->backend[k]->context;
        c.device = c.ctx->device;
        c.batch  = -1;
        const size_t size = hd_layout(c, nullptr);
        s->size = size;
        ggml_cuda_set_device(c.device);
        if (cudaMalloc(&c.base, size) != cudaSuccess) {
            (void) cudaGetLastError();
            GGML_LOG_ERROR("%s: card %d has no %.0f MiB for the attention\n", __func__, c.device, size/1024.0/1024.0);
            return false;
        }
        hd_layout(c, c.base);
        std::vector<float> sinks;
        for (const ggml_heads_layer & l : H.layers) {
            sinks.insert(sinks.end(), l.sinks + k*HD_NH, l.sinks + (k + 1)*HD_NH);
        }
        CUDA_CHECK(cudaMemcpy(c.sinks, sinks.data(), sinks.size()*4, cudaMemcpyHostToDevice));
        c.down = tier_link_stream();
    }
    for (hd_round & r : H.round) {
        r.xq   = (char *) tier_host_alloc(ggml_cuda_gq_x_size(HD_Q, T) + 4096);
        r.xi   = (char *) tier_host_alloc(ggml_cuda_di_x_size(T) + 4096);
        r.win  = (char *) tier_host_alloc((T + HD_BEFORE)*1024 + 4096);
        r.iw   = (char *) tier_host_alloc(T*128 + 4096);
        r.rows = (char *) tier_host_alloc(T*HD_ROW + 4096);
        for (int k = 0; k < HEADS_CARDS; k++) {
            r.top[k]   = (char *) tier_host_alloc((T/HEADS_CARDS + 128)*DA_TOP*4 + 4096);
            r.xg[k][0] = (char *) tier_host_alloc(ggml_cuda_gq_x_size(HD_R, T) + 4096);
            r.xg[k][1] = (char *) tier_host_alloc(ggml_cuda_gq_x_size(HD_R, T) + 4096);
            r.half[k]  = (char *) tier_host_alloc(T*HD_ROWS*2 + 4096);
        }
    }
    for (int32_t *& l : H.lists) {
        l = (int32_t *) tier_host_alloc(hd_list(3 + s->n_src)*4 + 4096);
    }
    std::fill(H.valid, H.valid + HEADS_SRC, 0);
    return true;
#else
    GGML_UNUSED(s);
    return false;
#endif
}

static void heads_put(const int il, const int which, const void * data) {
    if (which == HEADS_I_B) {
        std::vector<uint16_t> v(DI_W/2);
        ggml_cuda_di_weights((const float *) data, v.data());
        for (hd_card & c : H.card) {
            ggml_cuda_set_device(c.device);
            CUDA_CHECK(cudaMemcpy(c.w[il][which], v.data(), DI_W, cudaMemcpyHostToDevice));
        }
        return;
    }
    const int64_t K = which == HEADS_O_A ? HD_A : which == HEADS_O_B ? HD_R*HEADS_CARDS*2 : HD_Q;
    const int64_t R = which == HEADS_Q_B ? HD_NH*DA_HD : which == HEADS_O_A ? HD_R : HD_ROWS;
    const int     n = which == HEADS_O_A ? 2 : 1;
    const size_t  size = ggml_cuda_repack_q8_0_size(K, R), row = ggml_row_size(GGML_TYPE_Q8_0, K);
    std::vector<uint8_t> v(size*n);
    for (int k = 0; k < HEADS_CARDS; k++) {
        for (int g = 0; g < n; g++) {
            const int64_t first = (k*n + g)*R;
            ggml_cuda_repack_q8_0((const char *) data + first*row, v.data() + g*size, K, R);
        }
        GGML_ASSERT(H.card[k].w[il][which] != nullptr);
        ggml_cuda_set_device(H.card[k].device);
        CUDA_CHECK(cudaMemcpy(H.card[k].w[il][which], v.data(), v.size(), cudaMemcpyHostToDevice));
    }
}

static void heads_batch(const ggml_heads_batch * b) {
    const int T = b->n_tokens;
    GGML_ASSERT(T <= H.s.n_tokens);
    const int i = (int) (++H.n_batch % HD_LISTS);
    for (int k = 0; k < HEADS_CARDS; k++) {
        H.lists_got[i][k].sync();
    }
    int32_t * l = H.lists[i];
    memcpy(l + hd_list(0), b->cells, (T + HD_BEFORE)*4);
    for (int j = 0; j < T + HD_BEFORE; j++) {
        l[hd_list(1) + j] = b->cells[j] >= 0 ? j : -1;
    }
    memcpy(l + hd_list(2), b->pos, T*4);
    H.b = *b;
    for (int j = 0; j < H.s.n_src; j++) {
        memcpy(l + hd_list(3 + j), b->vis[j], T*4);
        H.vis[j].assign(b->vis[j], b->vis[j] + T);
    }
}

static void hd_take_lists(hd_card & c, const int k, cudaStream_t s) {
    if (c.batch == H.n_batch) {
        return;
    }
    c.batch = H.n_batch;
    const int i = (int) (H.n_batch % HD_LISTS), T = H.b.n_tokens;
    tier_fetch<<<8, 256, 0, s>>>((const char *) H.lists[i], (char *) c.lists, hd_list(3 + H.s.n_src)*4);
    CUDA_CHECK(cudaGetLastError());
    H.lists_got[i][k].record(s);
    bool done[2] = {};
    for (const ggml_heads_layer & l : H.layers) {
        const int kind = l.src >= 0;
        if (!done[kind]) {
            const ggml_cuda_da_rope r = { c.lists + hd_list(2), l.base, l.freq_scale, l.ext_factor, l.attn_factor, l.low, l.high };
            ggml_cuda_da_cs(r, c.cs[kind], T, s);
            done[kind] = true;
        }
    }
}

static void hd_fetch(const char * src, char * dst, const size_t n, cudaStream_t s) {
    tier_fetch<<<std::min<size_t>(120, (n + 16383)/16384), 256, 0, s>>>(src, dst, n);
    CUDA_CHECK(cudaGetLastError());
}

// rows that the copies lack after a restored state; rare, waits
static void hd_refill(hd_card & h, const int src, const char * comp, const int64_t from, const int64_t to) {
    constexpr int64_t cap = 4096;
    if (H.stage == nullptr) {
        H.stage = (char *) tier_host_alloc(cap*HD_ROW);
    }
    CUDA_CHECK(cudaStreamSynchronize(h.ctx->stream()));
    for (int64_t i = from; i < to; i += cap) {
        const size_t n = (size_t) std::min(cap, to - i)*HD_ROW;
        ggml_cuda_set_device(h.device);
        tier_to_host(H.stage, comp + i*HD_ROW, n, h.down);
        CUDA_CHECK(cudaStreamSynchronize(h.down));
        for (hd_card & c : H.card) {
            if (c.rows[src] != comp) {
                ggml_cuda_set_device(c.device);
                hd_fetch(H.stage, c.rows[src] + i*HD_ROW, n, c.down);
            }
        }
        for (hd_card & c : H.card) {
            ggml_cuda_set_device(c.device);
            CUDA_CHECK(cudaStreamSynchronize(c.down));
        }
    }
    ggml_cuda_set_device(h.device);
}

static void hd_choose(hd_card & c, const ggml_heads_layer & L, const int il, const int t0, const int t1, cudaStream_t s) {
    const std::vector<int32_t> & vis = H.vis[L.src];
    for (int t = t0; t < t1;) {
        const int64_t most = GGML_PAD((int64_t) vis[t1 - 1], 256)*4 + DI_Q;
        const int     n    = std::min<int64_t>({ t1 - t, H.chunk, std::max<int64_t>(32, ((int64_t) 80 << 20)/most/32*32) });
        ggml_cuda_di_args a = {};
        a.T    = n;
        a.n    = std::max(vis[t + n - 1], 1);
        a.y    = c.iq;
        a.w    = (const float *) (c.iw + (size_t) t*128);
        a.cs   = c.cs[1] + (size_t) t*64;
        a.vis  = c.lists + hd_list(3 + L.src) + t;
        a.k    = c.rows[L.src] + DA_HD*2;
        a.row  = HD_ROW;
        a.top  = c.top + (size_t) t*DA_TOP;
        a.nb   = (int32_t) H.nb;
        char * bits = c.bits + (size_t) (t - t0)*H.nb;
        const bool some = vis[H.b.n_tokens - 1] > DI_BLOCKS*8; // or every block is taken
        a.cand     = L.blocks == 2 && some ? bits : nullptr;
        a.cand_out = L.blocks == 1 && some ? bits : nullptr;
        char * mem = (char *) c.iq + (size_t) H.chunk*4096*4;
        GGML_ASSERT(ggml_cuda_di_plan(a, nullptr) <= H.scores);
        ggml_cuda_di_plan(a, mem);
        if (a.n > DA_TOP) {
            ggml_cuda_di_gemm((const char *) c.w[il][HEADS_I_B], c.xi + (size_t) (t/32)*(HD_Q*64), c.iq, n, s);
        }
        ggml_cuda_di_run(a, s);
        t += n;
    }
}

static void hd_heads(hd_card & c, const ggml_heads_layer & L, const int k, const int il, const int T, hd_round & r, cudaStream_t s) {
    const size_t oa_size = ggml_cuda_repack_q8_0_size(HD_A, HD_R);
    c.xg_free.wait(s);
    for (int j = 0; j < HEADS_CARDS; j++) {
        r.xg_got[j].wait(c.down);
    }
    for (int t = 0; t < T; t += H.chunk) {
        const int n = std::min(T - t, H.chunk);
        ggml_cuda_gq_gemm(c.w[il][HEADS_Q_B], c.xq + (size_t) (t/8)*(HD_Q/64)*HD_XS, c.y, (float *) c.part, HD_Q, HD_NH*DA_HD, n, s);
        ggml_cuda_da_args a = {};
        a.T     = n;
        a.nh    = HD_NH;
        a.nk    = L.src >= 0 && H.vis[L.src][t + n - 1] > 0 ? DA_WIN + DA_TOP : DA_WIN;
        a.y     = c.y;
        a.k     = c.win;
        a.cs    = c.cs[L.src >= 0] + (size_t) t*64;
        a.sinks = c.sinks + (size_t) il*HD_NH;
        a.scale = L.scale;
        ggml_cuda_da_plan(a, c.scratch);
        ggml_cuda_da_keys q = {};
        q.cells = c.lists + hd_list(1) + t;
        q.kw    = 1024/DA_UNIT;
        if (a.nk > DA_WIN) {
            q.top   = c.top + (size_t) t*DA_TOP;
            q.vis   = c.lists + hd_list(3 + L.src) + t;
            q.st    = q.n_top = DA_TOP;
            q.k0    = ggml_cuda_da_far(c.rows[L.src] - c.win);
            q.k1    = HD_ROW/DA_UNIT;
        }
        ggml_cuda_da_run(a, q, s);
        const size_t at = (size_t) (t/8)*(HD_R/64)*HD_XS, size = (size_t) ((n + 7)/8)*(HD_R/64)*HD_XS;
        for (int g = 0; g < 2; g++) {
            ggml_cuda_gq_quantize(c.y + g*HD_A, HD_A*2, c.xa, HD_A, n, s);
            ggml_cuda_gq_gemm(c.w[il][HEADS_O_A] + g*oa_size, c.xa, c.oa, (float *) c.part, HD_A, HD_R, n, s);
            ggml_cuda_gq_quantize(c.oa, HD_R, c.xg[g] + at, HD_R, n, s);
        }
        c.mark.record(s);
        c.mark.wait(c.down);
        for (int g = 0; g < 2; g++) {
            tier_to_host(r.xg[k][g] + at, c.xg[g] + at, size, c.down);
        }
    }
    r.xg_sent[k].record(c.down);
    c.xg_free.record(c.down);
}

static void heads_run(const int kh, const int il, const float * qr, const int64_t s1, const char * window, const char * comp, const float * iw, const int T, float * out) {
    const ggml_heads_layer & L = H.layers[il];
    GGML_ASSERT(T == H.b.n_tokens);
    hd_card & h  = H.card[kh];
    cudaStream_t sh = h.ctx->stream();
    ggml_cuda_set_device(h.device);
    const bool    seen   = L.src >= 0 && H.vis[L.src][T - 1] > 0, choose = L.choose && seen;
    const int64_t first  = L.fresh ? H.b.first[L.src] : 0, n_new = L.fresh ? H.b.n_new[L.src] : 0;
    if (L.fresh) {
        GGML_ASSERT(comp != nullptr && n_new <= T && first + n_new <= H.s.n_rows[L.src]);
        if (H.valid[L.src] < first) {
            hd_refill(h, L.src, comp, H.valid[L.src], first);
        }
        H.valid[L.src] = first + n_new;
    }
    hd_round & r = H.round[H.n_round++ % 2];
    auto stream = [&](const int k) { ggml_cuda_set_device(H.card[k].device); return H.card[k].ctx->stream(); };

    // the card of the layer: queries, window, new rows
    hd_take_lists(h, kh, sh);
    h.x_free.wait(sh);
    ggml_cuda_gq_quantize(qr, s1, h.xq, HD_Q, T, sh);
    hd_gather<<<std::min(120, (T + HD_BEFORE + 3)/4), 256, 0, sh>>>(window, h.lists + hd_list(0), h.win, T + HD_BEFORE);
    CUDA_CHECK(cudaGetLastError());
    if (choose) {
        ggml_cuda_di_x(qr, s1, h.xi, T, sh);
        CUDA_CHECK(cudaMemcpyAsync(h.iw, iw, (size_t) T*128, cudaMemcpyDeviceToDevice, sh));
    }
    h.mark.record(sh);
    h.mark.wait(h.down);
    for (int k = 0; k < HEADS_CARDS; k++) {
        r.x_got[k].wait(h.down);
    }
    const size_t size_x = (size_t) ((T + 7)/8)*(HD_Q/64)*HD_XS;
    tier_to_host(r.xq,  h.xq,  size_x, h.down);
    tier_to_host(r.win, h.win, (size_t) (T + HD_BEFORE)*1024, h.down);
    if (choose) {
        tier_to_host(r.iw, h.iw, (size_t) T*128, h.down);
        tier_to_host(r.xi, h.xi, ggml_cuda_di_x_size(T), h.down);
    }
    if (n_new > 0) {
        tier_to_host(r.rows, comp + first*HD_ROW, n_new*HD_ROW, h.down);
    }
    r.x_sent[kh].record(h.down);
    h.x_free.record(h.down);

    // all take them and choose the keys of a quarter of the tokens
    for (int i = 1; i <= HEADS_CARDS; i++) {
        const int k = (kh + i)%HEADS_CARDS, t0 = hd_split(T, k), t1 = hd_split(T, k + 1);
        hd_card & c = H.card[k];
        cudaStream_t s = stream(k);
        if (k != kh) {
            hd_take_lists(c, k, s);
            c.x_free.wait(s);
            r.x_sent[kh].wait(s);
            hd_fetch(r.xq,  c.xq,  size_x, s);
            hd_fetch(r.win, c.win, (size_t) (T + HD_BEFORE)*1024, s);
            if (choose) {
                hd_fetch(r.iw, c.iw, (size_t) T*128, s);
                if (t1 > t0) { // its tokens; pages are whole
                    const size_t from = (size_t) (t0/32)*(HD_Q*64);
                    hd_fetch(r.xi + from, c.xi + from, (size_t) (t1 - t0 + 31)/32*(HD_Q*64), s);
                }
            }
            if (n_new > 0) {
                hd_fetch(r.rows, c.rows[L.src] + first*HD_ROW, n_new*HD_ROW, s);
            }
            r.x_got[k].record(s);
        } else if (n_new > 0 && c.rows[L.src] != comp) {
            CUDA_CHECK(cudaMemcpyAsync(c.rows[L.src] + first*HD_ROW, comp + first*HD_ROW, n_new*HD_ROW, cudaMemcpyDeviceToDevice, s));
        }
        if (choose) {
            c.top_free.wait(s);
            if (t1 > t0) {
                hd_choose(c, L, il, t0, t1, s);
                c.mark.record(s);
                c.mark.wait(c.down);
                for (int j = 0; j < HEADS_CARDS; j++) {
                    r.top_got[j].wait(c.down);
                }
                tier_to_host(r.top[k], c.top + (size_t) t0*DA_TOP, (size_t) (t1 - t0)*DA_TOP*4, c.down);
            }
            r.top_sent[k].record(c.down);
            c.top_free.record(c.down);
        }
    }

    // the heads
    for (int i = 1; i <= HEADS_CARDS; i++) {
        const int k = (kh + i)%HEADS_CARDS;
        hd_card & c = H.card[k];
        cudaStream_t s = stream(k);
        if (choose) {
            for (int j = 0; j < HEADS_CARDS; j++) {
                const int t0 = hd_split(T, j), t1 = hd_split(T, j + 1);
                if (j != k && t1 > t0) {
                    r.top_sent[j].wait(s);
                    hd_fetch(r.top[j], (char *) (c.top + (size_t) t0*DA_TOP), (size_t) (t1 - t0)*DA_TOP*4, s);
                }
            }
            r.top_got[k].record(s);
        }
        hd_heads(c, L, k, il, T, r, s);
    }

    // rows of the result from the outputs of all heads
    for (int i = 1; i <= HEADS_CARDS; i++) {
        const int k = (kh + i)%HEADS_CARDS;
        hd_card & c = H.card[k];
        cudaStream_t s = stream(k);
        hd_groups g;
        for (int j = 0; j < HEADS_CARDS; j++) {
            if (j != k) {
                r.xg_sent[j].wait(s);
            }
            for (int q = 0; q < 2; q++) {
                g.src[j*2 + q] = j == k ? c.xg[q] : r.xg[j][q];
            }
        }
        const int stripes = (T + 7)/8;
        hd_spread<<<std::min(120, (stripes*HEADS_CARDS*2*9 + 15)/16), 256, 0, s>>>(g, c.xf, stripes);
        CUDA_CHECK(cudaGetLastError());
        r.xg_got[k].record(s);
        ggml_cuda_gq_gemm(c.w[il][HEADS_O_B], c.xf, c.yo, (float *) c.part, HD_R*HEADS_CARDS*2, HD_ROWS, T, s);
        const int blocks = std::min(480, (T*(HD_ROWS/8) + 255)/256);
        if (k == kh) {
            hd_join<false><<<blocks, 256, 0, s>>>((const char *) c.yo, out + k*HD_ROWS, T);
        } else {
            c.half_free.wait(s);
            hd_half<<<blocks, 256, 0, s>>>(c.yo, c.half, (int64_t) T*HD_ROWS);
            c.mark.record(s);
            c.mark.wait(c.down);
            for (int j = 0; j < HEADS_CARDS; j++) {
                r.half_got[j].wait(c.down);
            }
            tier_to_host(r.half[k], c.half, (size_t) T*HD_ROWS*2, c.down);
            r.half_sent[k].record(c.down);
            c.half_free.record(c.down);
        }
        CUDA_CHECK(cudaGetLastError());
    }
    ggml_cuda_set_device(h.device);
    for (int k = 0; k < HEADS_CARDS; k++) {
        if (k != kh) {
            r.half_sent[k].wait(sh);
            hd_join<true><<<std::min(120, (T*(HD_ROWS/8) + 255)/256), 256, 0, sh>>>(r.half[k], out + k*HD_ROWS, T);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    r.half_got[kh].record(sh);
}

bool ggml_cuda_heads_supported(const ggml_tensor * op) {
    const ggml_tensor * q = op->src[0], * w = op->src[1], * iw = op->src[3];
    return q && w && q->type == GGML_TYPE_F32 && q->ne[0] == HD_Q && w->type == GGML_TYPE_F16 && w->ne[0] == DA_HD && w->nb[2] == 1024 &&
        (!op->src[2] || (op->src[2]->type == GGML_TYPE_F16 && op->src[2]->nb[2] == HD_ROW)) && (!iw || (iw->type == GGML_TYPE_F32 && ggml_is_contiguous(iw))) &&
        op->type == GGML_TYPE_F32 && op->ne[0] == HD_E && ggml_is_contiguous(op);
}

void ggml_cuda_heads(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    int kh = -1;
    for (int k = 0; k < H.s.n_cards; k++) {
        if (H.card[k].ctx == &ctx) {
            kh = k;
        }
    }
    const int il = dst->op_params[GGML_INTERNAL_OP_PARAMS];
    GGML_ASSERT(kh >= 0 && il < H.s.n_layer);
    heads_run(kh, il, (const float *) dst->src[0]->data, dst->src[0]->nb[1]/4, (const char *) dst->src[1]->data, dst->src[2] ? (const char *) dst->src[2]->data : nullptr,
        dst->src[3] ? (const float *) dst->src[3]->data : nullptr, (int) dst->ne[1], (float *) dst->data);
#else
    GGML_UNUSED(ctx); GGML_UNUSED(dst);
#endif
}

bool ggml_cuda_heads_get_view(const int k, const int il, ggml_cuda_heads_view & v) {
    if (H.s.n_cards == 0 || il >= H.s.n_layer) {
        return false;
    }
    const hd_card & c = H.card[k];
    v.q_b    = c.w[il][HEADS_Q_B];
    v.o_a[0] = c.w[il][HEADS_O_A];
    v.o_a[1] = c.w[il][HEADS_O_A] + ggml_cuda_repack_q8_0_size(HD_A, HD_R);
    v.o_b    = c.w[il][HEADS_O_B];
    v.i_b    = c.w[il][HEADS_I_B];
    v.sinks  = c.sinks + (size_t) il*HD_NH;
    v.rows   = H.layers[il].src >= 0 ? c.rows[H.layers[il].src] : nullptr;
    v.layer  = &H.layers[il];
    return true;
}

size_t ggml_cuda_heads_blocks() {
    return H.nb;
}

void ggml_cuda_heads_fill(const int home, const int src, const char * comp, const int64_t n, const int64_t valid) {
#if defined(GGML_USE_HIP)
    if (H.valid[src] < n) {
        hd_refill(H.card[home], src, comp, H.valid[src], n);
    }
    H.valid[src] = valid;
#endif
}

static void heads_free() {
    for (int k = 0; k < H.s.n_cards; k++) {
        hd_card & c = H.card[k];
        ggml_cuda_set_device(c.device);
        CUDA_CHECK(cudaStreamSynchronize(c.down));
        CUDA_CHECK(cudaFree(c.base)); // waits for the kernels
    }
    if (H.stage) {
        tier_host_free(H.stage);
        H.stage = nullptr;
    }
    H.s.n_cards = 0;
}

const ggml_heads_iface * ggml_cuda_heads_get() {
    static const ggml_heads_iface f = { heads_init, heads_put, heads_batch, []() { std::fill(H.valid, H.valid + HEADS_SRC, 0); }, heads_free };
    return &f;
}
