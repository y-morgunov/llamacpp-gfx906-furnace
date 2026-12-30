#include "gcn-db-kernel.cuh"
#include "gcn-loan.h"
#include "gcn-ds1.h"
#include "gcn-heads.cuh"
#include "gcn-tier.cuh"
#include "gcn-iq.cuh"
#include "gcn-gemm.cuh"
#include "repack-gcn.cuh"
#include "ggml-impl.h"

#include <algorithm>
#include <array>
#include <memory>
#include <vector>

// Prompts of deepseek41 without a graph. All four cards work on the same layer: each has a quarter of the dimensions, of the heads and of the matrices, and its
// experts. What they need of each other goes through host memory next to the reader, so a value crosses the link between the processors once.
// A batch goes in lanes of tokens with queues of their own: while the values of one are on their way, the cards compute the other one.
#if defined(GGML_USE_HIP)

#define DB_LANES 4
#define DB_HCH   1024  // tokens in the heads at a time
#define DB_ECH   2048  // tokens of the n-gram product
#define DB_OCH   64    // of the logits
#define DB_SF    (IQ_FF/DS_CARDS)
#define DB_PART  ((size_t) 16 << 20)
#define DB_EROW  (24*sizeof(block_q5_K)) // of a token in an n-gram table

enum { DX_X, DX_R, DX_T, DX_G, DX_E, DX_S, DX_N, DX_KINDS }; // input and partial sums, reduced query and key, chosen rows, outputs of the heads, best experts, sums, n-gram sums

static constexpr size_t db_xsize(const int kind, const size_t T) { // of a slice
    return kind == DX_X ? T*(DB_XB + DB_M*4) :
           kind == DX_R ? T*(DB_R*2 + 32 + 512) + 1024 :
           kind == DX_T ? (T/4 + 128)*DA_TOP*4 :
           kind == DX_G ? (T + 7)/8*2*9216 :
           kind == DX_E ? T*DS_USED*16 :
           kind == DX_S ? T*DB_SB : T*64;
}

struct db_x {
    char *     host[DS_CARDS][DS_CARDS] = {}; // of a card for a reader; both readers of a pair share theirs
    tier_event sent[DS_CARDS][2];             // for the own pair, for the other one
    tier_event got[DS_CARDS];                 // the card has read what the others have sent
    char *     rx[DS_CARDS] = {};             // slices of the others on the card
    tier_event here[DS_CARDS], used[DS_CARDS];
    size_t     size = 0;
};

struct db_card { // of a lane
    cudaStream_t s = nullptr, down = nullptr, up = nullptr;
    float *    H, * M, * y, * ps, * w, * cs[4];
    char *     x, * r, * g, * e, * sum, * n;  // slices to send
    char *     q, * xg, * xq, * win;
    uint32_t * qs;
    int32_t *  top, * lists, * ids;
    char *     bits;                      // blocks of compressed rows for the own tokens
    char *     tmp;
    float *    part;
    tier_event mark;
};

struct db_lane {
    db_card   card[DS_CARDS];
    db_x      x[DX_KINDS];
    int32_t * lists = nullptr;               // host
    char *    embd[DS_CARDS] = {};           // host: Q8_0 blocks of the own dimensions
    int       T = 0, pos = 0, first = 0;     // tokens; of the first one: position, place in the batch
    std::vector<int32_t> out;                // tokens of the lane with an output
    size_t    out_at = 0;
    tier_event begun[DS_CARDS];              // the card has read the lists and embeddings
};

static void db_sync();

static struct {
    int       n_tokens = 0, n_lanes = 0, n_win = 0, n_state = 1;
    size_t    stride = 0, tmp = 0, nb = 0, size = 0;
    db_lane   lane[DB_LANES];
    char *    base[DS_CARDS] = {};
    char *    eng[DS_ENG] = {};
    tier_event eng_read[DS_ENG][DB_LANES][DS_CARDS];
    bool      busy = false;                  // the last batch may not be through
    float *   logits[DS_CARDS] = {};
    float *   vecs[DS_CARDS] = {};           // host: embeddings of an image, own dimensions
    tier_event ring[DS_LAYERS][DS_CARDS];    // the window of the lane in front is complete
    ggml_cuda_ds1_shared d = {};
    ggml_cuda_heads_view h[DS_CARDS][DS_LAYERS];
    ggml_cuda_tier_view  t[DS_CARDS][DS_LAYERS];
} B;

static int db_groups(const int64_t threads, const int most) { return (int) std::max<int64_t>(1, std::min<int64_t>((threads + 255)/256, most)); }
static int db_split(const int T, const int k) { return k == DS_CARDS ? T : T/32*k/DS_CARDS*32; }
enum { DL_WIN, DL_POS, DL_CELL, DL_G1, DL_G2, DL_VIS, DL_N = DL_VIS + DS_SRC };

static size_t db_layout(const int k, char * base) {
    size_t at = 0;
    const size_t T = B.n_tokens;
    auto place = [&](auto *& p, const size_t size) {
        p = (std::remove_reference_t<decltype(p)>) (base + at);
        at += GGML_PAD(size, 4096) + 4096; // the copies take whole pages, the loads run ahead
    };
    ggml_cuda_da_args a = {};
    a.T = DB_HCH; a.nh = 16; a.nk = DA_WIN + DA_TOP;
    const size_t heads = (size_t) DB_HCH*(8192 + 1024)*4 + ggml_cuda_gq_x_size(4096, DB_HCH) + ggml_cuda_da_plan(a, nullptr);
    const size_t index = T*(1280*4 + 32*4) + ggml_cuda_di_x_size(T) + (size_t) DB_HCH*4096*4 + ((size_t) 96 << 20);
    const size_t moe   = T*DB_E*4 + ggml_cuda_iq_scratch(T, B.n_win) + (size_t) DB_HCH*DB_SF*8 + ggml_cuda_gq_x_size(DB_SF, DB_HCH);
    const size_t eng   = (size_t) DB_ECH*(DB_EROW + (6144 + 6400)*4) + ggml_cuda_gq_x_size(6144, DB_ECH) + 4096;
    B.tmp = std::max({ heads, index, moe, eng, ggml_cuda_gq_x_size(8192, T), T*(DB_R + 256)*4 }) + 65536;
    for (int i = 0; i < B.n_lanes; i++) {
        db_lane & l = B.lane[i];
        db_card & c = l.card[k];
        place(c.H,    T*DB_E*4);
        place(c.M,    T*DB_M*4);
        place(c.y,    T*DB_OWN*4);
        place(c.ps,   T*40);
        place(c.w,    T*DS_USED*4);
        for (float *& p : c.cs) {
            place(p,  T*256);
        }
        place(c.x,    db_xsize(DX_X, T));
        place(c.r,    db_xsize(DX_R, T));
        place(c.g,    db_xsize(DX_G, T));
        place(c.e,    db_xsize(DX_E, T));
        place(c.sum,  db_xsize(DX_S, T)*DS_CARDS);
        place(c.n,    db_xsize(DX_N, T));
        place(c.q,    T*DB_E);
        place(c.qs,   T*320);
        place(c.xg,   ggml_cuda_gq_x_size(DB_E, T));
        place(c.xq,   ggml_cuda_gq_x_size(1280, T));
        place(c.win,  (T + DA_WIN)*1024);
        place(c.top,  T*DA_TOP*4);
        place(c.bits, (T/DS_CARDS + 128)*B.nb);
        place(c.lists, B.stride*DL_N*4);
        place(c.ids,  T*DS_USED*4);
        place(c.part, DB_PART);
        place(c.tmp,  B.tmp);
        for (int j = 0; j < DX_KINDS; j++) {
            l.x[j].size = GGML_PAD(db_xsize(j, T), 4096) + 4096;
            if (j != DX_T) {
                place(l.x[j].rx[k], l.x[j].size*(DS_CARDS - 1));
            }
        }
    }
    return at;
}

static bool db_init(const int n_tokens, const int n_lanes) {
    GGML_ASSERT(B.n_tokens == 0 && n_lanes >= 1 && n_lanes <= DB_LANES);
    B.n_tokens = GGML_PAD(n_tokens, 32);
    B.n_lanes  = n_lanes;
    B.n_win    = std::clamp<int>(B.n_tokens, IQ_TN, 2048); // larger ones need more memory than the index
    B.stride   = GGML_PAD((size_t) B.n_tokens + DA_WIN, 64);
    if (!ggml_cuda_ds1_get_shared(B.d)) {
        return false;
    }
    B.nb = ggml_cuda_heads_blocks();
    B.size = db_layout(0, nullptr);
    for (int k = 0; k < DS_CARDS; k++) {
        ggml_cuda_set_device(B.d.device[k]);
        if (cudaMalloc(&B.base[k], B.size) != cudaSuccess) {
            (void) cudaGetLastError();
            GGML_LOG_ERROR("%s: card %d has no %.0f MiB for the prompts\n", __func__, B.d.device[k], B.size/1024.0/1024.0);
            return false;
        }
        db_layout(k, B.base[k]);
        ggml_cuda_loan_offer(B.d.device[k], B.base[k], B.size, db_sync); // nothing in it outlives a batch
        for (int i = 0; i < n_lanes; i++) {
            db_lane & l = B.lane[i];
            db_card & c = l.card[k];
            // queues of their own, streams without a mask would share a few
            const uint32_t all[2] = { 0xFFFFFFFFu, 0x0FFFFFFFu }, d[2] = { 0xFu << (8*i), 0 }, u[2] = { 0xF0u << (8*i), 0 };
            static const char * pr = getenv("DB_PRIO"); // -1 high, 0, 1 low; for both lanes
            int p[DB_LANES] = { 9, 9, 9, 9 };
            if (pr) {
                sscanf(pr, "%d,%d,%d,%d", &p[0], &p[1], &p[2], &p[3]);
            }
            if (p[i] < 9) {
                CUDA_CHECK(hipStreamCreateWithPriority(&c.s, cudaStreamNonBlocking, p[i]));
            } else {
                CUDA_CHECK(hipExtStreamCreateWithCUMask(&c.s, 2, all));
            }
            CUDA_CHECK(hipExtStreamCreateWithCUMask(&c.down, 2, d));
            CUDA_CHECK(hipExtStreamCreateWithCUMask(&c.up, 2, u));
        }
    }
    for (int i = 0; i < n_lanes; i++) {
        db_lane & l = B.lane[i];
        for (int k = 0; k < DS_CARDS; k += 2) {
            ggml_cuda_set_device(B.d.device[k]); // memory next to the pair
            for (int j = 0; j < DX_KINDS; j++) {
                db_x & x = l.x[j];
                for (int w = 0; w < DS_CARDS; w++) {
                    x.host[w][k]     = (char *) tier_host_alloc(x.size);
                    x.host[w][k + 1] = j == DX_S ? (char *) tier_host_alloc(x.size) : x.host[w][k];
                }
            }
            l.embd[k]     = (char *) tier_host_alloc((size_t) B.n_tokens*40*34 + 4096);
            l.embd[k + 1] = (char *) tier_host_alloc((size_t) B.n_tokens*40*34 + 4096);
        }
        l.lists = (int32_t *) tier_host_alloc(B.stride*DL_N*4 + 4096);
    }
    for (int il = 0; il < B.d.n_layer; il++) {
        const int e = B.d.L[0][il].engram;
        if (e >= 0) {
            B.eng[e] = (char *) tier_host_alloc((size_t) B.n_tokens*n_lanes*DB_EROW + 4096);
        }
    }
    for (int k = 0; k < DS_CARDS; k++) {
        B.logits[k] = (float *) tier_host_alloc((size_t) DB_OCH*DS_VOCAB/DS_CARDS*4);
        B.vecs[k]   = (float *) tier_host_alloc((size_t) DS1_VECS*DB_OWN*4 + 4096);
    }
    return true;
}

// ---- exchange

static cudaStream_t db_on(const int k, cudaStream_t s) {
    ggml_cuda_set_device(B.d.device[k]);
    return s;
}
static void db_copy(const char * src, char * dst, const size_t n, cudaStream_t s) { // host memory to a card
    tier_fetch<<<(int) std::min<size_t>(32, (n + 16383)/16384), 256, 0, s>>>(src, dst, n);
    CUDA_CHECK(cudaGetLastError());
}
// the slice src of card k is ready on its queue: to both pairs
static void db_send_begin(db_lane & l, const int kind, const int k) {
    db_card & c = l.card[k];
    for (int j = 0; j < DS_CARDS; j++) {
        if (j != k) {
            l.x[kind].got[j].wait(c.down);
        }
    }
}
static void db_send_part(db_lane & l, const int kind, const int k, const char * src, const size_t at, const size_t n) {
    db_card & c = l.card[k];
    c.mark.record(c.s);
    c.mark.wait(c.down);
    tier_to_host(l.x[kind].host[k][k] + at,     src + at, n, c.down);
    if (at == 0) { // the only part or the first of several, see db_send_end()
        l.x[kind].sent[k][0].record(c.down);
    }
    tier_to_host(l.x[kind].host[k][k ^ 2] + at, src + at, n, c.down);
}
static void db_send(db_lane & l, const int kind, const int k, const char * src, const size_t n) {
    db_x & x = l.x[kind];
    db_card & c = l.card[k];
    db_send_begin(l, kind, k);
    if (kind == DX_S) {
        c.mark.record(c.s);
        c.mark.wait(c.down);
        tier_to_host(x.host[k][k ^ 1], src + (size_t) (k ^ 1)*n, n, c.down);
        x.sent[k][0].record(c.down);
        tier_to_host(x.host[k][k ^ 2], src + (size_t) (k ^ 2)*n, n, c.down);
        tier_to_host(x.host[k][k ^ 3], src + (size_t) (k ^ 3)*n, n, c.down);
    } else {
        db_send_part(l, kind, k, src, 0, n);
    }
    x.sent[k][1].record(c.down);
}
static const char * db_slice(const db_lane & l, const int kind, const int k, const int j, const char * own) {
    return j == k ? own : l.x[kind].rx[k] + (size_t) (j < k ? j : j - 1)*l.x[kind].size;
}
// the slices of the others to card k
static void db_recv(db_lane & l, const int kind, const int k, const size_t n) {
    db_x & x = l.x[kind];
    db_card & c = l.card[k];
    x.used[k].wait(c.up); // the last ones have been read
    for (const int j : { k ^ 1, k ^ 2, k ^ 3 }) {
        x.sent[j][(j ^ k) >> 1].wait(c.up);
        db_copy(x.host[j][k], (char *) db_slice(l, kind, k, j, nullptr), n, c.up);
    }
    x.got[k].record(c.up);
    x.here[k].record(c.up);
    x.here[k].wait(c.s);
}
static void db_used(db_lane & l, const int kind, const int k) {
    l.x[kind].used[k].record(l.card[k].s);
}
#define DB_OK CUDA_CHECK(cudaGetLastError())
#define DB_TICK(name) ggml_cuda_tier_tick(name, c.s)

// ---- stages, each for all cards

static void db_gemm(db_card & c, const void * w, const char * x, float * y, const int64_t K, const int64_t R, const int64_t T) {
    GGML_ASSERT(ggml_cuda_gq_part_size(K, R, T) <= DB_PART);
    ggml_cuda_gq_gemm((const uint8_t *) w, x, y, c.part, K, R, T, c.s);
}

// the streams take the output of half layer h, then input h + 1 goes out. h = -1: only the input
static void db_streams(db_lane & l, const int k, const int h, const bool next, const bool add) {
    db_card & c = l.card[k];
    const int T = l.T, nl = B.d.n_layer;
    db_post_args a = { c.y, c.H, c.M, B.d.norms[k] + (size_t) (h + 1)*DB_OWN, c.x, c.ps, T };
    const int g = std::min(480, T);
    if (add && next) {
        db_post<true, true>  <<<g, 256, 0, c.s>>>(a);
    } else if (add) {
        db_post<true, false> <<<g, 256, 0, c.s>>>(a);
    } else {
        db_post<false, true> <<<g, 256, 0, c.s>>>(a);
    }
    if (next) {
        const int  half = (h + 1) & 1, il = (h + 1)/2;
        const char * w = h + 1 < 2*nl ? (const char *) B.d.L[k][il].hcw[half] : nullptr;
        db_mix_args m = { c.H, w, c.ps, (float *) (c.x + (size_t) T*DB_XB), T };
        db_mix<<<std::min(240, (T + 63)/64), 256, 0, c.s>>>(m);
        DB_OK;
        DB_TICK("streams");
        db_send(l, DX_X, k, c.x, (size_t) T*(DB_XB + DB_M*4));
    }
    DB_OK;
}

// input h: weights of the streams, rows of all dimensions
static void db_input(db_lane & l, const int k, const int h, const bool gq) {
    db_card & c = l.card[k];
    const int T = l.T;
    db_recv(l, DX_X, k, (size_t) T*(DB_XB + DB_M*4));
    DB_TICK("w.x");
    db_mixes_args m = {};
    const char * x[DS_CARDS];
    for (int j = 0; j < DS_CARDS; j++) {
        x[j]   = db_slice(l, DX_X, k, j, c.x);
        m.P[j] = (const float *) (x[j] + (size_t) T*DB_XB);
    }
    m.M = c.M;
    m.T = T;
    if (h < 2*B.d.n_layer) {
        const ds_layer & y = B.d.L[k][h/2];
        memcpy(m.sc,   y.hcs[h & 1], sizeof(m.sc));
        memcpy(m.base, y.hcb[h & 1], sizeof(m.base));
    }
    db_mixes<<<db_groups(T, 60), 256, 0, c.s>>>(m);
    db_rows<<<db_groups((int64_t) T*320, 480), 256, 0, c.s>>>(x[0], x[1], x[2], x[3], c.M, c.q, c.qs, T);
    if (gq) {
        db_gq<false><<<std::min(240, (T + 7)/8*3), 256, 0, c.s>>>(c.q, c.qs, nullptr, c.xg, T, 80);
    }
    DB_OK;
    db_used(l, DX_X, k);
    DB_TICK("input");
}

struct db_src { int64_t first, n; int last; }; // new rows of a source; the last token that starts a pair, -1: none
static db_src db_new(const db_lane & l, const ds_layer & y) {
    const int64_t a = l.pos/y.ratio, b = (l.pos + l.T)/y.ratio;
    return { a, b - a, y.ratio == 2 ? l.T - 1 - ((l.pos + l.T - 1) & 1) : -1 };
}
static size_t db_rbytes(const db_lane & l, const ds_layer & y) {
    return (size_t) l.T*(DB_R*2) + (y.choose ? (size_t) l.T*32 : 0) + (y.fresh ? (size_t) db_new(l, y).n*512 + 1024 : 0);
}

static void db_a1(db_lane & l, const int k, const int il) {
    db_card & c = l.card[k];
    DB_TICK("w.0");
    const ds_layer & y = B.d.L[k][il];
    const int T = l.T;
    db_input(l, k, 2*il, true);
    if (y.fresh) { // the state of the compressor
        B.ring[il][k].wait(c.s);
        DB_TICK("w.ring");
    }
    float * r = (float *) c.tmp, * v = r + (size_t) T*DB_R;
    db_gemm(c, (const uint8_t *) y.wa, c.xg, r, DB_E, DB_R, T);
    db_half<<<db_groups((int64_t) T*(DB_R/8), 240), 256, 0, c.s>>>(r, c.r, (int64_t) T*DB_R);
    char * at = c.r + (size_t) T*(DB_R*2);
    if (y.choose) {
        db_dot16<<<db_groups((int64_t) (T + 63)/64*64, 240), 256, 0, c.s>>>((const char *) y.iw, c.q, c.qs, (float *) at, 8, T);
        at += (size_t) T*32;
    }
    if (y.fresh) {
        const db_src n = db_new(l, y);
        db_dot16<<<db_groups((int64_t) (T + 63)/64*((y.nc*4 + DB_DR - 1)/DB_DR)*64, 240), 256, 0, c.s>>>((const char *) y.cw, c.q, c.qs, v, y.nc*4, T);
        const db_pair_args p = { v, (const float *) y.cst, (float *) at, T, y.nc*4, y.ratio, (int32_t) n.first, (int32_t) n.n, l.pos, k, n.last };
        db_pair<<<db_groups(n.n*128 + 256, 240), 256, 0, c.s>>>(p);
    }
    DB_OK;
    DB_TICK("a1");
    db_send(l, DX_R, k, c.r, db_rbytes(l, y));
}

static __global__ void __launch_bounds__(256) db_iw(const float * const a0, const float * const a1, const float * const a2, const float * const a3, float * __restrict__ o, const int T) {
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < T*32; i += gridDim.x*blockDim.x) {
        const int t = i >> 5, c = (i & 31) >> 3;
        o[i] = (c == 0 ? a0 : c == 1 ? a1 : c == 2 ? a2 : a3)[t*8 + (i & 7)]*(1.0f/64.0f); // 1/sqrt(128*32)
    }
}

static void db_a2(db_lane & l, const int k, const int il) {
    db_card & c = l.card[k];
    DB_TICK("w.0");
    const ds_layer & y = B.d.L[k][il];
    const ggml_ds1_layer & L = B.d.layers[il];
    const int T = l.T;
    db_recv(l, DX_R, k, db_rbytes(l, y));
    DB_TICK("w.r");
    const char * r[DS_CARDS];
    for (int j = 0; j < DS_CARDS; j++) {
        r[j] = db_slice(l, DX_R, k, j, c.r);
    }
    float * qr = (float *) c.tmp, * iw = qr + (size_t) T*1280;
    char *  xi = (char *) (iw + (size_t) T*32);
    B.ring[il][k].wait(c.s);
    DB_TICK("w.ring");
    db_window<<<32, 256, 0, c.s>>>((const char *) y.win, c.win, l.pos);
    db_qk_args a = {};
    for (int j = 0; j < DS_CARDS; j++) {
        a.r[j] = r[j];
    }
    a.qn = (const float *) y.qn;
    a.kn = (const float *) y.kn;
    a.cs = c.cs[y.src >= 0];
    a.qr = qr;
    a.win   = c.win + (size_t) (DA_WIN - 1)*1024;
    a.ring  = (char *) y.win;
    a.home  = L.home == k ? (char *) L.window : nullptr;
    a.cells = c.lists + DL_CELL*B.stride;
    a.T     = T;
    a.pos   = l.pos;
    db_qk<<<std::min(480, T), 256, 0, c.s>>>(a);
    ggml_cuda_gq_quantize(qr, 1280, c.xq, 1280, T, c.s);
    size_t at = (size_t) T*(DB_R*2);
    if (y.choose) {
        db_iw<<<db_groups((int64_t) T*32, 60), 256, 0, c.s>>>((const float *) (r[0] + at), (const float *) (r[1] + at), (const float *) (r[2] + at), (const float *) (r[3] + at), iw, T);
        at += (size_t) T*32;
    }
    if (y.fresh) {
        const db_src n = db_new(l, y);
        db_row_args b = {};
        for (int j = 0; j < DS_CARDS; j++) {
            b.o[j] = (const float *) (r[j] + at);
        }
        b.cn   = (const float *) y.cn;
        b.ikn  = (const float *) y.ikn;
        b.ik   = (const char *) y.ik;
        b.cs   = c.cs[y.ratio == 2 ? 3 : 2];
        b.rows = (char *) y.rows + n.first*DS_ROW;
        b.home = L.home == k && L.rows != (void *) y.rows ? (char *) L.rows + n.first*DS_ROW : nullptr;
        b.n    = (int32_t) n.n;
        if (n.last >= 0) {
            b.state = (float *) y.cst;
            if (L.home == k) {
                const int row = (l.pos + n.last) % B.n_state;
                b.hv = (float *) L.state_kv    + (size_t) row*512;
                b.hs = (float *) L.state_score + (size_t) row*512;
            }
        }
        db_row<<<std::max(1, std::min<int>(480, (int) n.n)), 256, 0, c.s>>>(b);
    }
    DB_OK;
    B.ring[il][k].record(c.s);
    db_used(l, DX_R, k);
    DB_TICK("a2");
    const int vis = y.src >= 0 ? (l.pos + T)/y.ratio : 0;
    if (!y.choose || vis == 0) {
        return;
    }
    // a quarter of the tokens
    ggml_cuda_di_x(qr, 1280, xi, T, c.s);
    const int t0 = db_split(T, k), t1 = db_split(T, k + 1);
    char * mem = xi + GGML_PAD(ggml_cuda_di_x_size(T), 4096);
    const ggml_cuda_heads_view & h = B.h[k][il];
    for (int t = t0; t < t1;) {
        const int64_t most = GGML_PAD((int64_t) vis, 256)*4 + DI_Q;
        const int     n    = std::min<int64_t>({ t1 - t, DB_HCH, std::max<int64_t>(32, ((int64_t) 80 << 20)/most/32*32) });
        ggml_cuda_di_args d = {};
        d.T   = n;
        d.n   = std::max((l.pos + t + n)/y.ratio, 1);
        d.y   = (float *) mem;
        d.w   = iw + (size_t) t*32;
        d.cs  = c.cs[1] + (size_t) t*64;
        d.vis = c.lists + (DL_VIS + y.src)*B.stride + t;
        d.k   = (const char *) h.rows + 1024;
        d.row = DS_ROW;
        d.top = c.top + (size_t) t*DA_TOP;
        d.nb  = (int32_t) B.nb;
        const bool some = (l.pos + T)/y.ratio > DI_BLOCKS*8; // or every block is taken
        char * bits = c.bits + (size_t) (t - t0)*B.nb;
        d.cand     = h.layer->blocks == 2 && some ? bits : nullptr;
        d.cand_out = h.layer->blocks == 1 && some ? bits : nullptr;
        char * plan = mem + (size_t) DB_HCH*4096*4;
        GGML_ASSERT(ggml_cuda_di_plan(d, nullptr) <= (size_t) 96 << 20);
        ggml_cuda_di_plan(d, plan);
        if (d.n > DA_TOP) {
            ggml_cuda_di_gemm((const char *) h.i_b, xi + (size_t) (t/32)*(1280*64), (float *) mem, n, c.s);
        }
        ggml_cuda_di_run(d, c.s);
        t += n;
    }
    DB_TICK("index");
    db_send(l, DX_T, k, (const char *) (c.top + (size_t) t0*DA_TOP), (size_t) std::max(1, t1 - t0)*DA_TOP*4);
}

static void db_a3(db_lane & l, const int k, const int il) {
    db_card & c = l.card[k];
    DB_TICK("w.0");
    const ds_layer & y = B.d.L[k][il];
    const ggml_cuda_heads_view & h = B.h[k][il];
    const int T = l.T, r = std::max(1, y.ratio);
    if (y.choose && (l.pos + T)/r > 0) {
        db_x & x = l.x[DX_T];
        x.used[k].wait(c.up);
        for (const int j : { k ^ 1, k ^ 2, k ^ 3 }) {
            const int t0 = db_split(T, j), t1 = db_split(T, j + 1);
            x.sent[j][(j ^ k) >> 1].wait(c.up);
            if (t1 > t0) {
                db_copy(x.host[j][k], (char *) (c.top + (size_t) t0*DA_TOP), (size_t) (t1 - t0)*DA_TOP*4, c.up);
            }
        }
        x.got[k].record(c.up);
        x.here[k].record(c.up);
        x.here[k].wait(c.s);
    }
    DB_TICK("w.t");
    float * q  = (float *) c.tmp, * oa = q + (size_t) DB_HCH*8192;
    char *  xa = (char *) (oa + (size_t) DB_HCH*1024), * mem = xa + ggml_cuda_gq_x_size(4096, DB_HCH);
    const size_t group = (size_t) (T + 7)/8*9216;
    db_send_begin(l, DX_G, k);
    for (int t = 0; t < T; t += DB_HCH) {
        const int n = std::min(T - t, DB_HCH);
        db_gemm(c, h.q_b, c.xq + (size_t) (t/8)*(20*576), q, 1280, 8192, n);
        DB_TICK("q_b");
        ggml_cuda_da_args a = {};
        a.T     = n;
        a.nh    = 16;
        a.nk    = y.src >= 0 && (l.pos + t + n)/r > 0 ? DA_WIN + DA_TOP : DA_WIN;
        a.y     = q;
        a.k     = c.win;
        a.cs    = c.cs[y.src >= 0] + (size_t) t*64;
        a.sinks = h.sinks;
        a.scale = 1.0f/sqrtf(512.0f);
        ggml_cuda_da_plan(a, mem);
        ggml_cuda_da_keys e = {};
        e.cells = c.lists + DL_WIN*B.stride + t;
        e.kw    = 1024/DA_UNIT;
        if (a.nk > DA_WIN) {
            e.top = c.top + (size_t) t*DA_TOP;
            e.vis = c.lists + (DL_VIS + y.src)*B.stride + t;
            e.st  = e.n_top = DA_TOP;
            e.k0  = ggml_cuda_da_far((const char *) h.rows - c.win);
            e.k1  = DS_ROW/DA_UNIT;
        }
        ggml_cuda_da_run(a, e, c.s);
        DB_TICK("da");
        const size_t at = (size_t) (t/8)*9216, size = (size_t) ((n + 7)/8)*9216;
        for (int g = 0; g < 2; g++) {
            ggml_cuda_gq_quantize(q + g*4096, 8192, xa, 4096, n, c.s);
            db_gemm(c, h.o_a[g], xa, oa, 4096, 1024, n);
            ggml_cuda_gq_quantize(oa, 1024, c.g + g*group + at, 1024, n, c.s);
        }
        DB_TICK("o_a");
        c.mark.record(c.s);
        c.mark.wait(c.down);
        for (const int to : { k, k ^ 2 }) {
            for (int g = 0; g < 2; g++) {
                tier_to_host(l.x[DX_G].host[k][to] + g*group + at, c.g + g*group + at, size, c.down);
            }
        }
    }
    l.x[DX_G].sent[k][0].record(c.down);
    l.x[DX_G].sent[k][1].record(c.down);
    db_used(l, DX_T, k);
}

static void db_a4(db_lane & l, const int k, const int il) {
    db_card & c = l.card[k];
    DB_TICK("w.0");
    const int T = l.T, stripes = (T + 7)/8;
    db_recv(l, DX_G, k, (size_t) stripes*2*9216);
    DB_TICK("w.g");
    const char * g[DS_CARDS];
    for (int j = 0; j < DS_CARDS; j++) {
        g[j] = db_slice(l, DX_G, k, j, c.g);
    }
    db_spread<<<std::min(120, (stripes*72 + 15)/16), 256, 0, c.s>>>(g[0], g[1], g[2], g[3], c.tmp, stripes);
    DB_OK;
    db_used(l, DX_G, k);
    db_gemm(c, B.h[k][il].o_b, c.tmp, c.y, 8192, DB_OWN, T);
    DB_TICK("o_b");
    db_streams(l, k, 2*il, true, true);
}

static void db_f1(db_lane & l, const int k, const int il) {
    db_card & c = l.card[k];
    DB_TICK("w.0");
    const ds_layer & y = B.d.L[k][il];
    const int T = l.T;
    db_input(l, k, 2*il + 1, true);
    float * x = (float *) c.tmp;
    db_dot16<<<db_groups((int64_t) (T + 63)/64*(96/DB_DR)*64, 240), 256, 0, c.s>>>((const char *) y.rt, c.q, c.qs, x, 96, T);
    db_top<<<db_groups(T, 60), 256, 0, c.s>>>(x, (const float *) y.bias + k*96, (float *) c.e, T, k*96);
    DB_OK;
    DB_TICK("f1");
    db_send(l, DX_E, k, c.e, db_xsize(DX_E, T));
}

static __global__ void __launch_bounds__(256) db_act(float * __restrict__ g, const float * __restrict__ u, const int64_t n, const float limit) {
    for (int64_t i = blockIdx.x*blockDim.x + threadIdx.x; i < n; i += gridDim.x*blockDim.x) {
        const float x = fminf(g[i], limit);
        g[i] = x/(1.0f + expf(-x))*fmaxf(-limit, fminf(u[i], limit));
    }
}

static void db_f2(db_lane & l, const int k, const int il, ggml_cuda_tier_work & w) {
    db_card & c = l.card[k];
    DB_TICK("w.0");
    const ggml_cuda_tier_view & v = B.t[k][il];
    const int T = l.T;
    db_recv(l, DX_E, k, db_xsize(DX_E, T));
    DB_TICK("w.e");
    db_pick<<<db_groups(T, 60), 256, 0, c.s>>>(db_slice(l, DX_E, k, 0, c.e), db_slice(l, DX_E, k, 1, c.e), db_slice(l, DX_E, k, 2, c.e), db_slice(l, DX_E, k, 3, c.e), c.ids, c.w, T);
    DB_OK;
    db_used(l, DX_E, k);
    float * y = (float *) c.tmp, * g = y + (size_t) T*DB_E, * u = g + (size_t) DB_HCH*DB_SF;
    char *  hg = (char *) (u + (size_t) DB_HCH*DB_SF);
    const uint8_t * sh = (const uint8_t *) v.shared;
    for (int t = 0; t < T; t += DB_HCH) {
        const int    n = std::min(T - t, DB_HCH);
        const char * x = c.xg + (size_t) (t/8)*80*576;
        db_gemm(c, sh,               x, g, DB_E, DB_SF, n);
        db_gemm(c, sh + v.shared_up, x, u, DB_E, DB_SF, n);
        db_act<<<db_groups((int64_t) n*DB_SF, 480), 256, 0, c.s>>>(g, u, (int64_t) n*DB_SF, v.shared_limit);
        DB_OK;
        ggml_cuda_gq_quantize(g, DB_SF, hg, DB_SF, n, c.s);
        db_gemm(c, sh + 2*v.shared_up, hg, y + (size_t) t*DB_E, DB_SF, DB_E, n);
    }
    DB_TICK("shared");
    w = {};
    w.a.q     = (const int8_t *) c.q;
    w.a.qs    = c.qs;
    w.a.ids   = c.ids;
    w.a.w     = c.w;
    w.a.T     = T;
    w.a.n_win = std::max<int>(IQ_TN, std::min<int>(B.n_win, T*IQ_USED));
    w.a.y     = y;
    w.scratch = (void *) GGML_PAD((uintptr_t) hg + ggml_cuda_gq_x_size(DB_SF, DB_HCH), 4096);
    w.stream  = c.s;
    w.first   = false; // the shared expert is in y
}

static void db_f3(db_lane & l, const int k) {
    db_card & c = l.card[k];
    DB_TICK("w.0");
    const int T = l.T;
    const float * y = (const float *) c.tmp;
    db_own<<<db_groups((int64_t) T*320, 480), 256, 0, c.s>>>(y, c.y, T, k);
    db_pack<<<db_groups((int64_t) T*160, 480), 256, 0, c.s>>>(y, c.sum, T, k);
    DB_OK;
    DB_TICK("f3");
    db_send(l, DX_S, k, c.sum, (size_t) T*DB_SB);
}

static void db_f4(db_lane & l, const int k, const int il) {
    db_card & c = l.card[k];
    DB_TICK("w.0");
    const int T = l.T;
    db_recv(l, DX_S, k, (size_t) T*DB_SB);
    DB_TICK("w.s");
    const char * a[3];
    int n = 0;
    for (int j = 0; j < DS_CARDS; j++) {
        if (j != k) {
            a[n++] = db_slice(l, DX_S, k, j, nullptr);
        }
    }
    db_add<<<db_groups((int64_t) T*40, 480), 256, 0, c.s>>>(c.y, a[0], a[1], a[2], T);
    DB_OK;
    db_used(l, DX_S, k);
    const bool wait = il + 1 < B.d.n_layer && B.d.L[k][il + 1].engram >= 0;
    db_streams(l, k, 2*il + 1, !wait, true); // the n-grams change the streams first
}

static __global__ void __launch_bounds__(256) db_q5k(const char * __restrict__ b, float * __restrict__ o, const int64_t n) {
    for (int64_t i = blockIdx.x*blockDim.x + threadIdx.x; i < n; i += gridDim.x*blockDim.x) {
        const block_q5_K * x = (const block_q5_K *) b + (i >> 8);
        const int v = i & 255, n = v >> 5, j = v & 31; // 8 sub-blocks of 32
        uint32_t u[3];
        memcpy(u, x->scales, 12);
        const uint32_t sc = n < 4 ? u[0] & 0x3f3f3f3f : (u[2] & 0x0f0f0f0f)        | (((u[0] >> 6) & 0x03030303) << 4);
        const uint32_t mn = n < 4 ? u[1] & 0x3f3f3f3f : ((u[2] >> 4) & 0x0f0f0f0f) | (((u[1] >> 6) & 0x03030303) << 4);
        const uint32_t s  = 8*(n & 3), l = x->qs[(v >> 6)*32 + j];
        const int      q  = (n & 1 ? l >> 4 : l & 15) | (((x->qh[j] >> n) & 1) << 4);
        uint16_t       d[2];
        memcpy(d, x, 4);
        o[i] = __half2float(*(const __half *) &d[0])*((sc >> s) & 255)*q - __half2float(*(const __half *) &d[1])*((mn >> s) & 255);
    }
}

static void db_e1(db_lane & l, const int k, const int il) {
    db_card & c = l.card[k];
    DB_TICK("w.0");
    const ds_layer & y = B.d.L[k][il];
    char *  raw = c.tmp;
    float * v   = (float *) (raw + GGML_PAD((size_t) DB_ECH*DB_EROW, 4096)), * kv = v + (size_t) DB_ECH*6144;
    char *  x   = (char *) (kv + (size_t) DB_ECH*6400);
    for (int t = 0; t < l.T; t += DB_ECH) {
        const int n = std::min(l.T - t, DB_ECH);
        db_copy(B.eng[y.engram] + (size_t) (l.first + t)*DB_EROW, raw, (size_t) n*DB_EROW, c.s);
        db_q5k<<<db_groups((int64_t) n*6144, 480), 256, 0, c.s>>>(raw, v, (int64_t) n*6144);
        ggml_cuda_gq_quantize(v, 6144, x, 6144, n, c.s);
        db_gemm(c, (const uint8_t *) y.eg, x, kv, 6144, 6400, n);
        db_engram<<<std::min(480, n), 256, 0, c.s>>>(kv, c.H + (size_t) t*DB_E, (const float *) y.egate + k*DB_OWN, (float *) c.n + (size_t) t*16, c.y + (size_t) t*DB_OWN, n);
        DB_OK;
    }
    B.eng_read[y.engram][&l - B.lane][k].record(c.s);
    DB_TICK("e1");
    db_send(l, DX_N, k, c.n, (size_t) l.T*64);
}
static void db_e2(db_lane & l, const int k, const int il) {
    db_card & c = l.card[k];
    DB_TICK("w.0");
    db_recv(l, DX_N, k, (size_t) l.T*64);
    DB_TICK("w.n");
    auto part = [&](const int j) { return (const float *) db_slice(l, DX_N, k, j, c.n); };
    db_gate<<<std::min(480, l.T), 256, 0, c.s>>>(part(0), part(1), part(2), part(3), c.y, c.H, l.T);
    DB_OK;
    db_used(l, DX_N, k);
    db_streams(l, k, 2*il - 1, true, false);
}

static void db_output(db_lane & l, float * logits) {
    for (int k = 0; k < DS_CARDS; k++) {
        db_on(k, nullptr);
        db_input(l, k, 2*B.d.n_layer, false);
    }
    const int V = DS_VOCAB/DS_CARDS, n = (int) l.out.size();
    for (int k = 0; k < DS_CARDS; k++) { // the lists of the batch are on the cards then
        db_on(k, nullptr);
        CUDA_CHECK(cudaStreamSynchronize(l.card[k].s));
    }
    for (int o = 0; o < n; o += DB_OCH) {
        const int m = std::min(n - o, DB_OCH);
        for (int k = 0; k < DS_CARDS; k++) {
            db_card & c = l.card[k];
            db_on(k, nullptr);
            char *  x = c.tmp;
            float * y = (float *) (x + ggml_cuda_gq_x_size(DB_E, DB_OCH));
            memcpy(l.lists + (size_t) k*DB_OCH, l.out.data() + o, m*4);
            CUDA_CHECK(cudaMemcpyAsync(c.lists, l.lists + (size_t) k*DB_OCH, m*4, cudaMemcpyHostToDevice, c.s));
            db_gq<true><<<std::min(240, (m + 7)/8*3), 256, 0, c.s>>>(c.q, c.qs, c.lists, x, m, 80);
            DB_OK;
            db_gemm(c, (const uint8_t *) B.d.wout[k], x, y, DB_E, V, m);
            CUDA_CHECK(cudaMemcpyAsync(B.logits[k], y, (size_t) m*V*4, cudaMemcpyDeviceToHost, c.s));
        }
        for (int k = 0; k < DS_CARDS; k++) {
            db_on(k, nullptr);
            CUDA_CHECK(cudaStreamSynchronize(l.card[k].s));
            for (int j = 0; j < m; j++) {
                memcpy(logits + (l.out_at + o + j)*DS_VOCAB + (size_t) k*V, B.logits[k] + (size_t) j*V, (size_t) V*4);
            }
        }
    }
}

static void db_begin(db_lane & l, const ggml_ds1_batch & b) {
    const int T = l.T;
    for (const tier_event & e : l.begun) {
        e.sync();
    }
    int32_t * const p = l.lists;
    auto list = [&](const int i) { return p + i*B.stride; };
    for (int j = 0; j < T + DA_WIN - 1; j++) {
        list(DL_WIN)[j] = b.cells[l.first + j] >= 0 ? j : -1;
    }
    for (int t = 0; t < T; t++) {
        list(DL_POS)[t]  = l.pos + t;
        list(DL_CELL)[t] = b.cells[l.first + DA_WIN - 1 + t];
        list(DL_G1)[t]   = l.pos + t;
        list(DL_G2)[t]   = (l.pos/2 + t)*2;
    }
    for (int il = 0; il < B.d.n_layer; il++) {
        const ds_layer & y = B.d.L[0][il];
        if (y.src >= 0 && y.fresh) {
            for (int t = 0; t < T; t++) {
                list(DL_VIS + y.src)[t] = (l.pos + t + 1)/y.ratio;
            }
        }
    }
    for (int t = 0; t < T && b.vec; t++) {
        for (int k = 0; k < DS_CARDS; k++) {
            memcpy(B.vecs[k] + (size_t) (l.first + t)*DB_OWN, b.vec + (size_t) (l.first + t)*DB_OWN*DS_CARDS + k*DB_OWN, DB_OWN*4);
        }
    }
    for (int t = 0; t < T && !b.vec; t++) {
        const char * s = (const char *) b.embd + (size_t) b.token[l.first + t]*160*34;
        for (int k = 0; k < DS_CARDS; k++) {
            memcpy(l.embd[k] + (size_t) t*40*34, s + k*40*34, 40*34);
        }
    }
    const ggml_heads_layer * kind[2] = {};
    for (int il = 0; il < B.d.n_layer; il++) {
        kind[B.d.L[0][il].src >= 0] = B.h[0][il].layer;
    }
    for (int k = 0; k < DS_CARDS; k++) {
        db_card & c = l.card[k];
        db_on(k, nullptr);
        db_copy((const char *) p, (char *) c.lists, B.stride*DL_N*4, c.s);
        if (b.vec) {
            db_copy((const char *) (B.vecs[k] + (size_t) l.first*DB_OWN), c.tmp, (size_t) T*DB_OWN*4, c.s);
        } else {
            db_copy(l.embd[k], c.tmp, (size_t) T*40*34, c.s);
        }
        l.begun[k].record(c.s);
        for (int i = 0; i < 4; i++) {
            const ggml_heads_layer * h = kind[i > 0];
            if (h) {
                const ggml_cuda_da_rope r = { c.lists + (i < 2 ? DL_POS : i == 2 ? DL_G1 : DL_G2)*B.stride, h->base, h->freq_scale, h->ext_factor, h->attn_factor, h->low, h->high };
                ggml_cuda_da_cs(r, c.cs[i], T, c.s);
            }
        }
        if (b.vec) {
            db_start_vec<<<db_groups((int64_t) T*DB_OWN, 240), 256, 0, c.s>>>((const float *) c.tmp, c.H, c.M, T);
        } else {
            db_start<<<db_groups((int64_t) T*40, 240), 256, 0, c.s>>>(c.tmp, c.H, c.M, T);
        }
        DB_OK;
        DB_TICK("begin");
    }
}

// DB_DUMP=<file>: streams of every 64th token (DB_DUMP_STEP) behind each half layer, [half layers][tokens of the batch / 64][4][5120]
static void db_dump(const int n) {
    static const char * name = getenv("DB_DUMP");
    if (!name) {
        return;
    }
    static FILE * f = fopen(name, "wb");
    static const int step = getenv("DB_DUMP_STEP") ? atoi(getenv("DB_DUMP_STEP")) : 64;
    static const int from = getenv("DB_DUMP_FROM") ? atoi(getenv("DB_DUMP_FROM")) : 0;
    std::vector<float> v(20480);
    for (int i = 0; i < n; i++) {
        db_lane & l = B.lane[i];
        if (l.pos + l.T <= from) {
            continue;
        }
        for (int t = 0; t < l.T; t++) {
            if ((l.first + t) % step != step - 1) {
                continue;
            }
            for (int k = 0; k < DS_CARDS; k++) {
                db_on(k, nullptr);
                std::vector<float> u(DB_E);
                CUDA_CHECK(cudaMemcpyAsync(u.data(), l.card[k].H + (size_t) t*DB_E, DB_E*4, cudaMemcpyDeviceToHost, l.card[k].s));
                CUDA_CHECK(cudaStreamSynchronize(l.card[k].s));
                for (int h = 0; h < 4; h++) {
                    memcpy(&v[h*DB_E + k*DB_OWN], &u[h*DB_OWN], DB_OWN*4);
                }
            }
            fwrite(v.data(), 4, v.size(), f);
        }
    }
    fflush(f);
}

static void * db_eng(const int e) {
    for (const auto & lane : B.eng_read[e]) {
        for (const tier_event & r : lane) {
            r.sync();
        }
    }
    return B.eng[e];
}

static void db_sync() {
    if (!B.busy) {
        return;
    }
    for (int i = 0; i < B.n_lanes; i++) {
        for (int k = 0; k < DS_CARDS; k++) {
            db_on(k, nullptr);
            for (cudaStream_t s : { B.lane[i].card[k].s, B.lane[i].card[k].down, B.lane[i].card[k].up }) {
                CUDA_CHECK(cudaStreamSynchronize(s));
            }
        }
    }
    B.busy = false;
}

static bool db_batch(const ggml_ds1_batch * b) {
    const int N = b->n_tokens;
    if (B.n_tokens == 0 || N < 1 || N > B.n_tokens*B.n_lanes || (b->vec && N > DS1_VECS) || !ggml_cuda_ds1_begin(*b)) {
        return false;
    }
    if (b->vec) {
        db_sync(); // the cards may still read the last image
    }
    B.n_state = std::max(1, b->n_state);
    static const int prof = getenv("DB_PROF") ? atoi(getenv("DB_PROF")) : -1;
    static int       turn = 0;
    turn = b->pos == 0 ? 0 : turn + 1;
    g_tier_prof = turn == prof && N >= 1024;
    for (int k = 0; k < DS_CARDS; k++) {
        for (int il = 0; il < B.d.n_layer; il++) {
            if (!ggml_cuda_heads_get_view(k, il, B.h[k][il]) || !ggml_cuda_tier_get_view(k, il, B.t[k][il])) {
                return false;
            }
        }
    }
    const int lanes = std::min(B.n_lanes, std::max(1, N/512)), each = std::min(B.n_tokens, GGML_PAD((N + lanes - 1)/lanes, 32));
    int n = 0;
    size_t o = 0;
    for (int at = 0; at < N; n++) {
        db_lane & l = B.lane[n];
        l.first = at;
        l.pos   = b->pos + at;
        l.T     = std::min(each, N - at);
        l.out.clear();
        l.out_at = o;
        for (; o < (size_t) b->n_out && b->out[o] < at + l.T; o++) {
            l.out.push_back(b->out[o] - at);
        }
        at += l.T;
        db_begin(l, *b);
    }
    const bool few = N < b->n_blind; // only the experts of these tokens go to the cards, that needs their numbers here
    auto all = [&](auto && f) {
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < DS_CARDS; k++) {
                db_on(k, nullptr);
                f(B.lane[i], k, i);
            }
        }
    };
    for (int il = 0; il < B.d.n_layer; il++) {
        const bool eng = B.d.L[0][il].engram >= 0;
        for (int i = 0; i < n; i++) { // a lane needs what the one in front leaves in a layer
            db_lane & l = B.lane[i];
            auto cards = [&](auto && f) { for (int k = 0; k < DS_CARDS; k++) { db_on(k, nullptr); f(k); } };
            if (eng && !b->vec) {
                cards([&](int k) { db_e1(l, k, il); });
                cards([&](int k) { db_e2(l, k, il); });
            } else if (eng || il == 0) {
                cards([&](int k) { db_streams(l, k, 2*il - 1, true, false); });
            }
            cards([&](int k) { db_a1(l, k, il); });
            cards([&](int k) { db_a2(l, k, il); });
            cards([&](int k) { db_a3(l, k, il); });
            cards([&](int k) { db_a4(l, k, il); });
            cards([&](int k) { db_f1(l, k, il); });
        }
        db_dump(n);
        ggml_cuda_tier_work w[DS_CARDS][DB_LANES];
        all([&](db_lane & l, int k, int i) { db_f2(l, k, il, w[k][i]); });
        std::vector<int32_t> ids;
        if (few) {
            for (int i = 0; i < n; i++) {
                db_card & c = B.lane[i].card[0];
                db_on(0, nullptr);
                const size_t at = ids.size(), m = (size_t) B.lane[i].T*DS_USED;
                ids.resize(at + m);
                CUDA_CHECK(cudaMemcpyAsync(ids.data() + at, c.ids, m*4, cudaMemcpyDeviceToHost, c.s));
                CUDA_CHECK(cudaStreamSynchronize(c.s));
            }
        }
        ggml_cuda_tier_plan(il, few ? ids.data() : nullptr, (int64_t) ids.size());
        for (int k = 0; k < DS_CARDS; k++) {
            db_on(k, nullptr);
            ggml_cuda_tier_card(k, il, w[k], n);
        }
        all([&](db_lane & l, int k, int) { db_f3(l, k); });
        all([&](db_lane & l, int k, int) { db_f4(l, k, il); });
        db_dump(n);
    }
    for (int i = 0; i < n; i++) {
        if (!B.lane[i].out.empty() && b->logits) {
            db_output(B.lane[i], b->logits);
        }
    }
    B.busy = true;
    if (!b->more || b->n_out > 0 || g_tier_prof) {
        db_sync();
    }
    if (g_tier_prof) {
        g_tier_prof = false;
        ggml_cuda_tier_ticks("/tmp/db.prof");
    }
    ggml_cuda_ds1_end(b->pos + N - 1);
    return true;
}

static void db_free() {
    for (int k = 0; k < DS_CARDS; k++) {
        if (B.base[k] == nullptr) {
            continue;
        }
        ggml_cuda_loan_offer(B.d.device[k], nullptr, 0, nullptr);
        ggml_cuda_set_device(B.d.device[k]);
        for (int i = 0; i < B.n_lanes; i++) {
            db_card & c = B.lane[i].card[k];
            for (cudaStream_t * s : { &c.s, &c.down, &c.up }) {
                if (*s) {
                    CUDA_CHECK(cudaStreamSynchronize(*s));
                    CUDA_CHECK(cudaStreamDestroy(*s));
                    *s = nullptr;
                }
            }
        }
        CUDA_CHECK(cudaFree(B.base[k]));
        B.base[k] = nullptr;
    }
    auto drop = [](auto *& p) {
        if (p) {
            tier_host_free(p);
            p = nullptr;
        }
    };
    for (db_lane & l : B.lane) {
        for (int j = 0; j < DX_KINDS; j++) {
            for (int w = 0; w < DS_CARDS; w++) {
                for (int k = 0; k < DS_CARDS; k += 2) {
                    char *& a = l.x[j].host[w][k], *& b = l.x[j].host[w][k + 1];
                    if (b == a) {
                        b = nullptr;
                    }
                    drop(a);
                    drop(b);
                }
            }
        }
        for (char *& p : l.embd) {
            drop(p);
        }
        drop(l.lists);
    }
    for (char *& p : B.eng) {
        drop(p);
    }
    for (float *& p : B.logits) {
        drop(p);
    }
    B.n_tokens = 0;
}
#endif

const ggml_ds1_batch_iface * ggml_cuda_db_get() {
#if defined(GGML_USE_HIP)
    static const ggml_ds1_batch_iface f = { db_init, []() { return B.size; }, db_eng, db_batch, db_sync, db_free };
    return &f;
#else
    return nullptr;
#endif
}
