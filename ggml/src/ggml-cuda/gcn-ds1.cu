#include "gcn-ds1-kernel.cuh"
#include "gcn-ds1.h"
#include "gcn-ds1-host.h"
#include "gcn-cards.cuh"
#include "gcn-heads.cuh"
#include "gcn-tier.cuh"
#include "repack-gcn.cuh"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <memory>
#include <vector>

#if defined(GGML_USE_HIP)
static_assert(DS1_CARDS == DS_CARDS && DS1_SRC == DS_SRC && DS1_ENG == DS_ENG, "");

struct ds1_card {
    int          device = -1;
    char *       base = nullptr, * x = nullptr; // weights and caches, exchange area
    cudaStream_t stream = nullptr;
    std::vector<ds_layer> L;
    ds_layer *   prog = nullptr;
    float *      norms = nullptr, * flat = nullptr; // for single tokens by blocks, for batches as they are
    char *       wout = nullptr, * win = nullptr, * far = nullptr;
    uint32_t *   fin = nullptr;
    uint32_t     n_fin = 0;
};

static struct {
    ggml_ds1_setup s = {};
    std::vector<ggml_ds1_layer> layers;
    ds1_card   card[DS_CARDS];
    char *     hx[2] = {};           // exchange area in host memory next to a pair
    volatile uint32_t * word = nullptr; // host: done of the cards, abort, stop
    float *    in = nullptr;         // host: embedding, rows of the tables, cos and sin
    float *    logits = nullptr;
    char *     stage = nullptr;      // host: windows of all layers
    int32_t *  cells = nullptr;      // host
    float *    dump = nullptr, * dump_to = nullptr;
    int32_t *  dumpi = nullptr, * dumpi_to = nullptr;
    uint32_t   run = 0;
    int        last = -1;            // position of the last token here, -1: the copies of the caches are old
    bool       dirty = true;         // the tables have changed
    std::unique_ptr<ds1_host> host;  // experts that are on no card
    uint8_t    cpu[DS_FAR + 1] = {}; // see ds1_host::split()
} D;

static constexpr size_t DS1_IN = 5120 + DS_ENG*6144 + 3*64;

// rows of the window in the order of their positions
static __global__ void __launch_bounds__(256) ds1_window(const char * __restrict__ src, const int32_t * __restrict__ cells, char * __restrict__ dst) {
#if defined(GCN)
    const int lane = threadIdx.x & 63, i = blockIdx.x*4 + (threadIdx.x >> 6), c = cells[i];
    const tier_i4 x = ((const tier_i4 *) (src + (size_t) max(c, 0)*1024))[lane];
    ((tier_i4 *) (dst + (size_t) i*1024))[lane] = x;
#endif
}

static size_t ds1_layout(int k, char * base) {
    ds1_card & c = D.card[k];
    const int nl = D.s.n_layer;
    size_t at = 0;
    auto place = [&](const size_t size) {
        const uint64_t p = (uint64_t) (base + at);
        at += GGML_PAD(size + 256, 4096); // the loads run a step ahead
        return base ? p : 0;
    };
    c.L.assign(nl, ds_layer {});
    c.prog  = (ds_layer *) place(nl*sizeof(ds_layer));
    c.norms = (float *) place((size_t) (2*nl + 1)*Q4_NB*96);
    c.flat  = (float *) place((size_t) (2*nl + 1)*1280*4);
    c.win   = (char *) place((size_t) nl*DS1_WIN*1024);
    c.wout  = (char *) place(ggml_cuda_repack_q8_0_size(5120, DS_VOCAB/4));
    c.fin   = (uint32_t *) place(64);
    c.far   = (char *) place((size_t) DS_FAR*iq_share(IQ_2S, IQ_3XXS)); // the largest ones
    for (int il = 0; il < nl; il++) {
        const ggml_ds1_layer & l = D.layers[il];
        ds_layer & y = c.L[il];
        y.src    = l.src;
        y.ratio  = l.ratio;
        y.fresh  = l.fresh;
        y.choose = l.choose;
        y.engram = l.engram;
        y.nc     = l.fresh ? (l.ratio == 2 ? 64 : 32) : 0;
        memcpy(y.hcs, l.hc_scale, sizeof(y.hcs));
        memcpy(y.hcb, l.hc_base,  sizeof(y.hcb));
        for (uint64_t & w : y.hcw) {
            w = place(Q4_NB*9216);
        }
        if (l.engram >= 0) {
            y.eg    = place(ggml_cuda_repack_q8_0_size(6144, 6400));
            y.egate = place(4*5120*4);
        }
        y.wa  = place(ggml_cuda_repack_q8_0_size(5120, 4*DS_R));
        y.qn  = place(1280*4);
        y.kn  = place(512*4);
        y.win = (uint64_t) (c.win + (size_t) il*DS1_WIN*1024);
        if (l.fresh) {
            y.cw  = place((size_t) y.nc*4*5120*2);
            y.ik  = place(128*512*2);
            y.ikn = place(128*4);
            y.cn  = place(512*4);
            y.cst = place(2*512*4);
        }
        if (l.choose) {
            y.iw = place(8*5120*2);
        }
        y.rt    = place(96*5120*2);
        y.bias  = place(384*4);
        y.slots = place(384*4);
        y.cards = place(384);
        y.shd   = place(ggml_cuda_repack_q8_0_size(IQ_FF, 1280));
    }
    return at;
}

static void ds1_to(void * dst, const void * src, size_t n) { CUDA_CHECK(cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice)); }

static bool ds1_init(ggml_ds1_setup * s) {
    static_assert(DS1_ROWS == Q4_NB*4096, "keys of a block of the kernel");
    GGML_ASSERT(D.s.n_layer == 0 && s->n_layer <= DS_LAYERS && s->n_src <= DS_SRC);
    D.s = *s;
    D.layers.assign(s->layers, s->layers + s->n_layer);
    const size_t area = GGML_PAD((size_t) DS_X_SIZE, 4096);
    for (int k = 0; k < DS_CARDS; k++) {
        ds1_card & c = D.card[k];
        c.device = ((ggml_backend_cuda_context *) s->backend[k]->context)->device;
        const size_t size = ds1_layout(k, nullptr);
        s->size = size + area;
        ggml_cuda_set_device(c.device);
        if (cudaMalloc(&c.base, size) != cudaSuccess || hipExtMallocWithFlags((void **) &c.x, area, hipDeviceMallocUncached) != hipSuccess) {
            (void) cudaGetLastError();
            GGML_LOG_ERROR("%s: card %d has no %.0f MiB for single tokens\n", __func__, c.device, s->size/1024.0/1024.0);
            return false;
        }
        CUDA_CHECK(cudaMemset(c.base, 0, size));
        CUDA_CHECK(cudaMemset(c.x, 0, area));
        ds1_layout(k, c.base);
        CUDA_CHECK(cudaStreamCreateWithFlags(&c.stream, cudaStreamNonBlocking));
        c.n_fin = 0;
        if (k % 2 == 0) {
            D.hx[k/2] = (char *) tier_host_alloc(area);
            memset(D.hx[k/2], 0, area);
        }
    }
    for (int k = 0; k < DS_CARDS; k++) { // a pair writes to each other
        ggml_cuda_set_device(D.card[k].device);
        const hipError_t e = hipDeviceEnablePeerAccess(D.card[k ^ 1].device, 0);
        (void) cudaGetLastError();
        if (e != hipSuccess && e != hipErrorPeerAccessAlreadyEnabled) {
            GGML_LOG_ERROR("%s: card %d has no access to card %d\n", __func__, D.card[k].device, D.card[k ^ 1].device);
            return false;
        }
    }
    D.word = (volatile uint32_t *) tier_host_alloc(4096);
    memset((void *) D.word, 0, 4096);
    D.in     = (float *) tier_host_alloc(DS1_IN*4);
    D.logits = (float *) tier_host_alloc((size_t) DS_VOCAB*4);
    D.stage  = (char *) tier_host_alloc((size_t) s->n_layer*DS1_WIN*1024 + 65536);
    D.cells  = (int32_t *) tier_host_alloc(DS1_WIN*4);
    D.run    = 0;
    D.last   = -1;
    D.dirty  = true;
    return true;
}

// rows r0 .. r0 + n of a repacked matrix of M rows to row d0 of one of Md
static void ds1_rows(const uint8_t * src, int64_t M, int64_t r0, int64_t n, uint8_t * dst, int64_t Md, int64_t d0, int64_t K) {
    const int64_t B = ggml_cuda_repack_nsp(K/32);
    memcpy(dst + d0*B*32, src + r0*B*32, n*B*32);
    memcpy(dst + Md*B*32 + d0*B*2, src + M*B*32 + r0*B*2, n*B*2);
}

static void ds1_put(int il, int which, const ggml_tensor * t, const void * data) {
    const int64_t K = t->ne[0], R = ggml_nrows(t);
    std::vector<uint8_t> all;
    if (which <= DS1_OUTPUT) {
        all.resize(ggml_cuda_repack_q8_0_size(K, R));
        if (data) {
            ggml_cuda_repack_q8_0(data, all.data(), K, R);
        } else {
            GGML_ASSERT(t->type == GGML_TYPE_Q8_0 && ggml_backend_buft_is_cuda_repack(t->buffer->buft));
            CUDA_CHECK(cudaMemcpy(all.data(), t->data, all.size(), cudaMemcpyDeviceToHost));
        }
    }
    const float * f = (const float *) data;
    auto half = [&](const float * v, size_t n) {
        std::vector<ggml_fp16_t> h(n);
        ggml_fp32_to_fp16_row(v, h.data(), n);
        return h;
    };
    for (int k = 0; k < DS_CARDS; k++) {
        ds1_card & c = D.card[k];
        ds_layer   none = {}, & y = il >= 0 ? c.L[il] : none;
        ggml_cuda_set_device(c.device);
        std::vector<uint8_t> v;
        auto part = [&](uint64_t dst, int64_t Md) { // of a matrix of the card
            v.resize(ggml_cuda_repack_q8_0_size(K, Md));
            CUDA_CHECK(cudaMemcpy(v.data(), (void *) dst, v.size(), cudaMemcpyDeviceToHost));
        };
        auto norm = [&](int row) {
            std::vector<float> n(Q4_NB*24, 0.0f);
            for (int b = 0; b < Q4_NB; b++) {
                const int u0 = 320*b/Q4_NB, u1 = 320*(b + 1)/Q4_NB;
                memcpy(&n[b*24], f + k*1280 + u0*4, (u1 - u0)*16);
            }
            ds1_to(c.norms + (size_t) row*Q4_NB*24, n.data(), n.size()*4);
            ds1_to(c.flat + (size_t) row*1280, f + k*1280, 1280*4);
        };
        auto mixes = [&](uint64_t dst) {
            GGML_ASSERT(K == 4*5120 && R == 24);
            std::vector<float> n((size_t) Q4_NB*2304, 0.0f);
            for (int b = 0; b < Q4_NB; b++) {
                const int u0 = 320*b/Q4_NB, u1 = 320*(b + 1)/Q4_NB;
                for (int r = 0; r < 24; r++) {
                    for (int h = 0; h < 4; h++) {
                        memcpy(&n[(size_t) b*2304 + (r*4 + h)*24], f + (size_t) r*K + h*5120 + k*1280 + u0*4, (u1 - u0)*16);
                    }
                }
            }
            ds1_to((void *) dst, n.data(), n.size()*4);
        };
        auto rows16 = [&](uint64_t dst, int64_t r0, int64_t n) {
            const auto h = half(f + r0*K, n*K);
            ds1_to((void *) dst, h.data(), h.size()*2);
        };
        auto whole = [&](uint64_t dst, size_t n) {
            GGML_ASSERT((size_t) (K*R) == n);
            ds1_to((void *) dst, f, n*4);
        };
        switch (which) {
            case DS1_Q_A:
                part(y.wa, 4*DS_R);
                ds1_rows(all.data(), R, k*320, 320, v.data(), 4*DS_R, 0, K);
                ds1_to((void *) y.wa, v.data(), v.size());
                break;
            case DS1_KV:
                part(y.wa, 4*DS_R);
                ds1_rows(all.data(), R, k*128, 128, v.data(), 4*DS_R, 320, K);
                ds1_to((void *) y.wa, v.data(), v.size());
                break;
            case DS1_SH_DOWN:
                GGML_ASSERT(K == IQ_FF && R == 5120);
                v.resize(ggml_cuda_repack_q8_0_size(K, 1280));
                ds1_rows(all.data(), R, k*1280, 1280, v.data(), 1280, 0, K);
                ds1_to((void *) y.shd, v.data(), v.size());
                break;
            case DS1_ENG_KV:
                GGML_ASSERT(K == 6144 && R == 5*5120);
                v.resize(ggml_cuda_repack_q8_0_size(K, 6400));
                for (int h = 0; h < 5; h++) {
                    ds1_rows(all.data(), R, h*5120 + k*1280, 1280, v.data(), 6400, h*1280, K);
                }
                ds1_to((void *) y.eg, v.data(), v.size());
                break;
            case DS1_OUTPUT:
                GGML_ASSERT(K == 5120 && R == DS_VOCAB);
                v.resize(ggml_cuda_repack_q8_0_size(K, DS_VOCAB/4));
                ds1_rows(all.data(), R, k*(DS_VOCAB/4), DS_VOCAB/4, v.data(), DS_VOCAB/4, 0, K);
                ds1_to(c.wout, v.data(), v.size());
                break;
            case DS1_Q_NORM:    whole(y.qn,  1280);      break;
            case DS1_KV_NORM:   whole(y.kn,  512);       break;
            case DS1_C_NORM:    whole(y.cn,  512);       break;
            case DS1_I_K_NORM:  whole(y.ikn, 128);       break;
            case DS1_BIAS:      whole(y.bias, 384);      break;
            case DS1_ENG_GATE:  whole(y.egate, 4*5120);  break;
            case DS1_ATTN_NORM: norm(2*il);              break;
            case DS1_FFN_NORM:  norm(2*il + 1);          break;
            case DS1_OUT_NORM:  norm(2*D.s.n_layer);     break;
            case DS1_HC_ATTN:   mixes(y.hcw[0]);         break;
            case DS1_HC_FFN:    mixes(y.hcw[1]);         break;
            case DS1_C_KV:      rows16(y.cw, k*128, 128); break;
            case DS1_C_GATE:    rows16(y.cw + (size_t) 128*5120*2, k*128, 128); break;
            case DS1_I_K:       rows16(y.ik, 0, 128);    break;
            case DS1_I_PROJ:    rows16(y.iw, k*8, 8);    break;
            case DS1_ROUTER:    rows16(y.rt, k*96, 96);  break;
            default: GGML_ABORT("weight");
        }
    }
}

static void ds1_caches(const ggml_ds1_layer * layers) {
    for (int il = 0; il < D.s.n_layer; il++) {
        ggml_ds1_layer & l = D.layers[il];
        l.window      = layers[il].window;
        l.rows        = layers[il].rows;
        l.state_kv    = layers[il].state_kv;
        l.state_score = layers[il].state_score;
    }
    D.dirty = true;
}

// addresses of the other modules
// false: the CPU cannot do its part
static bool ds1_host_layer_set(const int il, const ggml_cuda_tier_view & t) {
    const bool any = std::any_of(t.where, t.where + MOE_TIER_EXPERTS, [](const int8_t c) { return c >= DS_CARDS; });
    if (any && !D.host) {
        if (!ds1_host::supported()) {
            return false;
        }
        static_assert(DS1_NODES == IQ_SIDES, "");
        ds1_host_area a[DS1_NODES];
        for (int j = 0; j < DS1_NODES; j++) {
            a[j] = { j, (uint32_t *) (D.hx[j] + DS_X_F), (uint32_t *) (D.hx[j] + DS_X_RQ), (float *) (D.hx[j] + DS_X_YH), D.hx[j] + DS_X_Y, DS_X_RQ - DS_X_Y };
        }
        D.host = std::make_unique<ds1_host>(D.s.n_layer, a);
        const char * f = getenv("DS1_CPU"); // part of the CPU
        for (int n = 0; n <= DS_FAR; n++) {
            D.cpu[n] = (uint8_t) std::min(15, (int) lrint(n*(f ? atof(f) : 0.3)));
        }
        D.host->split(D.cpu);
    }
    for (int j = 0; D.host && j < DS1_NODES; j++) {
        ds1_host_layer l;
        l.gate_up = t.gate_up;
        l.down    = t.down;
        l.limit   = t.limit;
        for (int e = 0; e < MOE_TIER_EXPERTS; e++) {
            if (t.where[e] >= DS_CARDS) {
                if (t.host[j][e] == nullptr) {
                    return false;
                }
                l.expert[e] = t.host[j][e];
            }
        }
        D.host->layer(j, il, l);
    }
    return true;
}

// places of the missing experts in host memory: where share 0 would be; what card k fetches of a share
static bool ds1_far(const int k, ds_layer & y, ggml_cuda_tier_view & t) {
    if (t.side != k/2) {
        return false;
    }
    const uint32_t  row = iq_row(t.gate_up), half = k & 1;
    const iq_fmt    f   = iq_format(t.down);
    const uint32_t  o[6] = { half*128*row, (256 + half*128)*row, 0, 0, 0, 0 }, n[6] = { 128*row, 128*row, 0, 0, 0, 0 }, w[4] = { 8u*f.a, 8u*f.b, 8u*f.c, (uint32_t) f.d };
    uint32_t at = 512*row;
    y.fk[0] = 0;
    for (int i = 0; i < 6; i++) {
        y.fo[i] = i < 2 ? o[i] : at + half*(IQ_NE/2)*w[i - 2];
        const uint32_t bytes = i < 2 ? n[i] : IQ_NE/2*w[i - 2];
        at += i < 2 ? 0 : IQ_NE*w[i - 2];
        GGML_ASSERT(bytes % 1024 == 0);
        y.fk[i + 1] = y.fk[i] + bytes/1024;
    }
    const uint8_t * low = nullptr;
    for (int e = 0; e < MOE_TIER_EXPERTS; e++) {
        const uint8_t * h = t.where[e] >= DS_CARDS ? t.host[t.side][e] : nullptr;
        low = h && (!low || h < low) ? h : low;
    }
    if (!low) {
        return true;
    }
    void * dev = nullptr;
    if (hipHostGetDevicePointer(&dev, (void *) low, 0) != hipSuccess) {
        return false;
    }
    const uint32_t share = iq_share(t.gate_up, t.down);
    y.fbase = (uint64_t) dev - IQ_SH*share;
    for (int e = 0; e < MOE_TIER_EXPERTS; e++) {
        if (t.where[e] >= DS_CARDS) {
            const int64_t p = t.host[t.side][e] - low + (int64_t) (IQ_SH - iq_first(e, t.side))*share;
            GGML_ASSERT(p % 256 == 0);
            t.place[e] = (int32_t) (p/256);
        }
    }
    return true;
}

static bool ds1_tables() {
    for (int k = 0; k < DS_CARDS; k++) {
        ds1_card & c = D.card[k];
        ggml_cuda_set_device(c.device);
        for (int il = 0; il < D.s.n_layer; il++) {
            const ggml_ds1_layer & l = D.layers[il];
            ds_layer & y = c.L[il];
            ggml_cuda_heads_view h;
            ggml_cuda_tier_view  t;
            if (!ggml_cuda_heads_get_view(k, il, h) || !ggml_cuda_tier_get_view(k, il, t)) {
                return false;
            }
            y.qb    = (uint64_t) h.q_b;
            y.oa0   = (uint64_t) h.o_a[0];
            y.oa1   = (uint64_t) h.o_a[1];
            y.ob    = (uint64_t) h.o_b;
            y.ib    = (uint64_t) h.i_b;
            y.choose = l.choose ? 1 | h.layer->blocks << 1 : 0;
            y.sinks = (uint64_t) h.sinks;
            y.rows  = (uint64_t) h.rows;
            y.base  = (uint64_t) t.base;
            y.sh    = (uint64_t) t.shared;
            y.sh_up = (uint32_t) t.shared_up;
            y.shlimit = t.shared_limit;
            y.limit = t.limit;
            y.tgu   = t.gate_up;
            y.td    = t.down;
            y.share = iq_share(t.gate_up, t.down);
            y.down  = 512*iq_row(t.gate_up);
            if (k == 0 && !ds1_host_layer_set(il, t)) {
                return false;
            }
            if (!ds1_far(k, y, t)) {
                return false;
            }
            ds1_to((void *) y.slots, t.place, sizeof(t.place));
            ds1_to((void *) y.cards, t.where, sizeof(t.where));
            const bool home = l.home == k;
            y.gwin  = home ? (uint64_t) l.window : 0;
            y.grows = home && l.fresh && (uint64_t) l.rows != y.rows ? (uint64_t) l.rows : 0;
            y.gkv   = home && l.fresh ? (uint64_t) l.state_kv : 0;
            y.gsc   = home && l.fresh ? (uint64_t) l.state_score : 0;
        }
        ds1_to(c.prog, c.L.data(), c.L.size()*sizeof(ds_layer));
    }
    return true;
}

// the copies of the caches after a batch or a restored state. cells: of the window that ends with the token at pos
static void ds1_refill(const int pos, const int32_t * cells, const int32_t * srow_prev) {
    for (int j = 0; j < DS1_WIN; j++) {
        D.cells[(pos - (DS1_WIN - 1) + j) & (DS1_WIN - 1)] = cells[j];
    }
    for (int il = 0; il < D.s.n_layer; il++) {
        ds1_card & c = D.card[D.layers[il].home];
        ggml_cuda_set_device(c.device);
        ds1_window<<<DS1_WIN/4, 256, 0, c.stream>>>((const char *) D.layers[il].window, D.cells, D.stage + (size_t) il*DS1_WIN*1024);
        CUDA_CHECK(cudaGetLastError());
    }
    std::vector<float> st;
    for (int il = 0; il < D.s.n_layer; il++) {
        const ggml_ds1_layer & l = D.layers[il];
        if (l.fresh && l.ratio == 2 && srow_prev[l.src] >= 0) {
            st.resize(1024);
            ggml_cuda_set_device(D.card[l.home].device);
            CUDA_CHECK(cudaMemcpy(st.data(),       (const float *) l.state_kv    + (size_t) srow_prev[l.src]*512, 2048, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(st.data() + 512, (const float *) l.state_score + (size_t) srow_prev[l.src]*512, 2048, cudaMemcpyDeviceToHost));
            for (ds1_card & c : D.card) {
                ggml_cuda_set_device(c.device);
                ds1_to((void *) c.L[il].cst, st.data(), 4096);
            }
        }
    }
    for (ds1_card & c : D.card) {
        ggml_cuda_set_device(c.device);
        CUDA_CHECK(cudaStreamSynchronize(c.stream));
    }
    for (ds1_card & c : D.card) {
        ggml_cuda_set_device(c.device);
        CUDA_CHECK(cudaMemcpyAsync(c.win, D.stage, (size_t) D.s.n_layer*DS1_WIN*1024, cudaMemcpyHostToDevice, c.stream));
    }
    for (ds1_card & c : D.card) {
        ggml_cuda_set_device(c.device);
        CUDA_CHECK(cudaStreamSynchronize(c.stream));
    }
}

static bool ds1_ready() {
    if (D.dirty) {
        if (!ds1_tables()) {
            return false;
        }
        D.dirty = false;
        D.last  = -1;
    }
    return true;
}

bool ggml_cuda_ds1_get_shared(ggml_cuda_ds1_shared & s) {
    if (D.s.n_layer == 0) {
        return false;
    }
    s.n_layer = D.s.n_layer;
    s.layers  = D.layers.data();
    for (int k = 0; k < DS_CARDS; k++) {
        const ds1_card & c = D.card[k];
        s.device[k] = c.device;
        s.L[k]      = c.L.data();
        s.norms[k]  = c.flat;
        s.wout[k]   = c.wout;
    }
    return true;
}

bool ggml_cuda_ds1_begin(const ggml_ds1_batch & b) {
    if (!ds1_ready()) {
        return false;
    }
    for (int il = 0; il < D.s.n_layer; il++) {
        const ggml_ds1_layer & l = D.layers[il];
        if (l.fresh) {
            ggml_cuda_heads_fill(l.home, l.src, (const char *) l.rows, b.pos/l.ratio, (b.pos + b.n_tokens)/l.ratio);
        }
    }
    if (D.last < 0 || D.last + 1 != b.pos) {
        ds1_refill(b.pos, b.cells, b.srow_prev);
    }
    D.last = -1;
    return true;
}

void ggml_cuda_ds1_end(const int last) { D.last = last; }

static bool ds1_run(const ggml_ds1_token * t) {
    if (!ds1_ready()) {
        return false;
    }
    for (int il = 0; il < D.s.n_layer; il++) {
        const ggml_ds1_layer & l = D.layers[il];
        if (l.fresh) { // rows before the new one are in the copies, the new one will be
            const int64_t n = t->row[l.src] >= 0 ? t->row[l.src] : t->vis[l.src];
            ggml_cuda_heads_fill(l.home, l.src, (const char *) l.rows, n, t->vis[l.src]);
        }
    }
    if (D.last < 0 || D.last + 1 != t->pos) {
        ds1_refill(t->pos, t->cells, t->srow_prev);
    }
    D.last = -1;
    float * in = D.in;
    memcpy(in, t->embd, 5120*4);
    float * const eng = in + 5120, * const cs = eng + DS_ENG*6144;
    for (int e = 0; e < DS_ENG; e++) {
        if (t->eng[e]) {
            memcpy(eng + e*6144, t->eng[e], 6144*4);
        }
    }
    memcpy(cs, t->cs, sizeof(t->cs));
    static const char * debug = getenv("DS1_DEBUG"); // the exchange areas of the first token behind DS1_LAYERS layers go to this file
    static const int   nl     = debug && getenv("DS1_LAYERS") ? atoi(getenv("DS1_LAYERS")) : D.s.n_layer;
    const uint32_t run = ++D.run;
    if (D.host) {
        D.host->start(run);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    for (int k = 0; k < DS_CARDS; k++) {
        ds1_card & c = D.card[k];
        ds_args A = {};
        A.x        = (uint64_t) c.x;
        A.xm       = (uint64_t) D.card[k ^ 1].x;
        A.hx[0]    = (uint64_t) D.hx[k/2];
        A.hx[1]    = (uint64_t) D.hx[1 - k/2];
        A.abort    = (uint32_t *) D.word + 16;
        A.stop     = (uint32_t *) D.word + 32;
        A.done     = (uint32_t *) D.word + k;
        A.fin      = c.fin;
        A.fin_last = c.n_fin += Q4_NB*Q4_NT/64;
        A.run      = run;
        A.prog     = c.prog;
        A.embd     = (uint64_t) in;
        for (int e = 0; e < DS_ENG; e++) {
            A.eng[e] = t->eng[e] ? (uint64_t) (eng + e*6144) : 0;
        }
        A.norms    = (uint64_t) c.norms;
        A.cs       = (uint64_t) cs;
        A.wout     = (uint64_t) c.wout;
        A.far      = (uint64_t) c.far;
        A.cpu[0]   = A.cpu[1] = 0;
        for (int n = 0; n <= DS_FAR; n++) {
            A.cpu[n/16] |= (uint64_t) D.cpu[n] << (n%16*4);
        }
        A.logits   = t->logits && !debug ? (uint64_t) D.logits : 0;
        A.dump     = D.dump_to ? (uint64_t) D.dump : 0;
        A.dumpi    = (uint64_t) D.dumpi;
#ifdef DS_PROF
        static uint64_t * prof = (uint64_t *) tier_host_alloc((size_t) DS_CARDS*(DS_LAYERS + 1)*24*Q4_NB*8);
        A.prof     = prof + (size_t) k*(DS_LAYERS + 1)*24*Q4_NB;
        if (k == 0 && run > 1) {
            static FILE * f = fopen("/tmp/gdn/ds1.prof", "wb");
            fwrite(prof, 8, (size_t) DS_CARDS*(DS_LAYERS + 1)*24*Q4_NB, f);
            memset(prof, 0, (size_t) DS_CARDS*(DS_LAYERS + 1)*24*Q4_NB*8);
        }
#endif
        A.k        = k;
        A.nlay     = nl;
        A.seq      = run;
        A.pos      = t->pos;
        A.cell     = t->cells[DS1_WIN - 1];
        for (int i = 0; i < DS_SRC; i++) {
            A.vis[i]  = t->vis[i];
            A.row[i]  = t->row[i];
            A.srow[i] = t->srow[i];
        }
        ggml_cuda_set_device(c.device);
        ds1_main<<<Q4_NB, Q4_NT, 0, c.stream>>>(A);
        CUDA_CHECK(cudaGetLastError());
    }
    const int64_t t0 = ggml_time_us();
    for (int k = 0; k < DS_CARDS; k++) {
        for (uint32_t i = 0; D.word[k] != run; i++) {
            if ((i & 0xFFFFF) == 0xFFFFF && ggml_time_us() - t0 > 60000000) {
                GGML_ABORT("ds1: card %d has not finished token %d, place %u", k, t->pos, D.word[16]);
            }
        }
    }
    if (D.host) {
        D.host->finish();
    }
    if (D.word[16]) {
        GGML_ABORT("ds1: token %d: a wave has waited too long at place %u", t->pos, D.word[16]);
    }
    if (debug) {
        FILE * f = fopen(debug, "wb");
        std::vector<char> v(DS_X_SIZE);
        for (ds1_card & c : D.card) {
            ggml_cuda_set_device(c.device);
            CUDA_CHECK(cudaMemcpy(v.data(), c.x, v.size(), cudaMemcpyDeviceToHost));
            fwrite(v.data(), 1, v.size(), f);
        }
        fclose(f);
        exit(0);
    }
    if (t->logits) {
        memcpy(t->logits, D.logits, (size_t) DS_VOCAB*4);
    }
    if (D.dump_to) {
        memcpy(D.dump_to, D.dump, (size_t) D.s.n_layer*2*20480*4);
        memcpy(D.dumpi_to, D.dumpi, (size_t) D.s.n_layer*12*4);
    }
    D.last = t->pos;
    return true;
}

static void ds1_free() {
    D.host.reset();
    for (ds1_card & c : D.card) {
        if (c.base) {
            ggml_cuda_set_device(c.device);
            CUDA_CHECK(cudaStreamSynchronize(c.stream));
            CUDA_CHECK(cudaFree(c.base));
            CUDA_CHECK(cudaFree(c.x));
            c = ds1_card {};
        }
    }
    for (void * p : { (void *) D.hx[0], (void *) D.hx[1], (void *) D.word, (void *) D.in, (void *) D.logits, (void *) D.stage, (void *) D.cells, (void *) D.dump, (void *) D.dumpi }) {
        if (p) {
            tier_host_free(p);
        }
    }
    const uint32_t run = D.run;
    D     = {};
    D.run = run;
}

static void ds1_dump(float * streams, int32_t * experts) {
    if (streams && !D.dump) {
        D.dump  = (float *) tier_host_alloc((size_t) D.s.n_layer*2*20480*4);
        D.dumpi = (int32_t *) tier_host_alloc((size_t) D.s.n_layer*12*4);
    }
    D.dump_to  = streams;
    D.dumpi_to = experts;
}
#endif

const ggml_ds1_iface * ggml_cuda_ds1_get() {
#if defined(GGML_USE_HIP)
    static const ggml_ds1_iface f = { ds1_init, ds1_put, ds1_caches, ds1_run, []() { D.last = -1; }, ds1_free, ds1_dump };
    return &f;
#else
    return nullptr;
#endif
}
