#include "gcn-df.cuh"
#include "gcn-vm.cuh"
#include "repack-gcn.cuh"

#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#if defined(GGML_USE_HIP) && (defined(GCN) || !defined(__HIP_DEVICE_COMPILE__))

#define GCN_VM_HELPERS
#include "gcn-df-kernel.cuh"

struct df_q8 { // ggml block
    uint16_t d;
    int8_t   q[32];
};
static_assert(sizeof(df_q8) == 34);

static constexpr int DF_E = 2048, DF_F = 6144, DF_TAPS = 5, DF_RANK = 256, DF_TOPK = 16;
static constexpr int DF_ROWS = 64, DF_FEED = 512; // launches whose features are kept, rows of a prompt

struct df_req {
    int           seq  = 0;
    int32_t       last = 0, pos = 0;      // last token and its position
    const float * emb  = nullptr;         // its embedding, null: features only
    int           p0   = 1;               // first position whose word is needed
    int           ni   = 0;               // rows of features
    uint64_t      ft[DF_NI]   = {};       // their addresses, visible to the card
    int32_t       fpos[DF_NI] = {};       // their positions
    bool          plain = false;          // f32 values, otherwise chunks of the single-token kernel
};

struct df_pick { // candidates of a position with the scores of the short list
    int32_t id[DF_TOPK];
    float   s[DF_TOPK];
};

struct df_model {
    ~df_model();
    int         card = 0, nseq = 0, n_vocab = 0, window = 512;
    int         stage = 0;
    hipStream_t stream = nullptr;
    uint8_t *   w = nullptr, * x = nullptr, * kv = nullptr, * hw = nullptr, * f = nullptr;
    uint8_t *   host = nullptr;           // embedding, flags, logits
    size_t      host_size = 0;
    uint32_t *  fin = nullptr;
    df_args     A = {};
    uint32_t    tok = 8, run = 0;
    std::vector<int32_t> ids;             // words of the short list
    std::vector<df_q8>   prev, next;      // factors of the word pairs, 8 blocks per word
    struct ring {
        int64_t first = 0, next = 0;      // cells [first, next)
        int32_t pos[DF_RING] = {};
    };
    std::vector<ring>    rings;           // by sequence
    std::vector<int32_t> layers;
};

df_model::~df_model() {
    if (stream) {
        CUDA_CHECK(hipSetDevice(card));
        CUDA_CHECK(hipStreamSynchronize(stream));
    }
    for (uint8_t * p : { w, x, kv, hw, f }) {
        if (p) {
            CUDA_CHECK(hipFree(p));
        }
    }
    if (host) {
        CUDA_CHECK(hipHostFree(host));
    }
}

static constexpr size_t DF_H_EMB = 0, DF_H_DONE = 8192, DF_H_ABORT = 8192 + 256, DF_H_Y = 16384;

// 4 rows with the weights [64*sub, 64*sub + 64) blocks
static void df_pack(uint8_t * dst, const df_q8 * const * rows, int sub) {
    uint16_t * d = (uint16_t *) (dst + 8192);
    for (int r = 0; r < 4; r++) {
        for (int i = 0; i < 64; i++) {
            const df_q8 & b = rows[r][64*sub + i];
            memcpy(dst + r*2048 + i*32, b.q, 32);
            d[r*64 + i] = b.d;
        }
    }
}

static std::unique_ptr<df_model> df_load(const char * path, int card, int nseq, hipStream_t stream, int32_t & mask) {
    gguf_init_params ip = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    ggml_context * meta = nullptr;
    ip.ctx = &meta;
    gguf_context * g = gguf_init_from_file(path, ip);
    FILE * fd = fopen(path, "rb");
    if (!g || !fd) {
        GGML_LOG_WARN("%s: cannot read %s\n", __func__, path);
        return nullptr;
    }
    auto M = std::make_unique<df_model>();
    M->card   = card;
    M->nseq   = nseq;
    M->stream = stream;
    M->rings.resize(nseq);
    bool ok = true;
    auto read = [&](const char * name, ggml_type type, int64_t n0, int64_t n) { // n0 values per row, n in all
        std::vector<uint8_t> v;
        const int64_t i = gguf_find_tensor(g, name);
        const ggml_tensor * t = i < 0 ? nullptr : ggml_get_tensor(meta, name);
        if (!t || t->type != type || t->ne[0] != n0 || (n > 0 && ggml_nelements(t) != n)) {
            GGML_LOG_WARN("%s: %s: unexpected tensor %s\n", __func__, path, name);
            ok = false;
            return v;
        }
        v.resize(ggml_nbytes(t));
        ok = ok && fseeko(fd, gguf_get_data_offset(g) + gguf_get_tensor_offset(g, i), SEEK_SET) == 0 && fread(v.data(), 1, v.size(), fd) == v.size();
        return v;
    };
    auto matrix = [&](const char * name, int64_t K, int64_t rows) { return read(name, GGML_TYPE_Q8_0, K, K*rows); };

    constexpr int NW = DF_NB*(9*DF_TAPS + DF_NL*(11 + 9 + 13*4 + 9*3)) + DF_NL*2*128 + 64;
    constexpr int NF = DF_E*2 + DF_NL*(DF_E*2 + 2*4*DF_E + 2*128) + DF_E;
    ggml_cuda_set_device(card);
    CUDA_CHECK(hipMalloc((void **) &M->w, (size_t) NW*DF_STEP));
    CUDA_CHECK(hipMalloc((void **) &M->f, NF*4 + DF_NL*sizeof(df_layer)));
    CUDA_CHECK(hipMalloc((void **) &M->x, DF_X_SIZE + 256));
    CUDA_CHECK(hipMalloc((void **) &M->kv, (size_t) nseq*DF_NL*DF_KV));
    CUDA_CHECK(hipMemset(M->x, 0, DF_X_SIZE + 256));
    M->fin = (uint32_t *) (M->x + DF_X_SIZE);
    std::vector<uint8_t> S((size_t) NW*DF_STEP), T, F(NF*4);
    int nw = 0, nf = 0;
    df_args & A = M->A;
    // steps of a matrix: row(i) is the first of 4 rows of group i, rows stride apart
    auto put = [&](const std::vector<uint8_t> & m, int64_t K, int groups, int stride, const std::function<int(int)> & row, int every = 1, int at = 0) {
        std::vector<uint8_t> & D = T.empty() ? S : T;
        const df_q8 * b = (const df_q8 *) m.data();
        const int nb = (int) (K/32), subs = nb/64;
        for (int i = 0; ok && i < groups; i++) {
            const df_q8 * r[4];
            for (int k = 0; k < 4; k++) {
                r[k] = b + (int64_t) (row(i) + k*stride)*nb;
            }
            for (int s = 0; s < subs; s++) {
                df_pack(D.data() + (size_t) (at + i*every*subs + s)*DF_STEP, r, s);
            }
        }
    };
    // units of k steps, block b has the units from units*b/DF_NB; the blocks take turns in memory
    auto spread = [&](int units, int k, const std::function<void()> & fill) {
        T.assign((size_t) units*k*DF_STEP, 0);
        fill();
        const int at = nw;
        for (int b = 0; b < DF_NB; b++) {
            const int u0 = units*b/DF_NB, u1 = units*(b + 1)/DF_NB;
            for (int n = 0; n < (u1 - u0)*k; n++) {
                memcpy(S.data() + (size_t) (at + n*DF_NB + b)*DF_STEP, T.data() + (size_t) (u0*k + n)*DF_STEP, DF_STEP);
            }
        }
        nw += (units + DF_NB - 1)/DF_NB*k*DF_NB;
        T.clear();
        return at;
    };
    auto floats = [&](const char * name, int64_t n0, int64_t n) {
        const std::vector<uint8_t> v = read(name, GGML_TYPE_F32, n0, n);
        const uint64_t p = (uint64_t) (M->f + (size_t) nf*4);
        if (ok) {
            memcpy(F.data() + (size_t) nf*4, v.data(), n*4);
        }
        nf += (int) n;
        return p;
    };
    auto rows4 = [](int i) { return 4*i; };
    A.fc = spread(512, DF_TAPS, [&] { put(matrix("fc.weight", DF_TAPS*DF_E, DF_E), DF_TAPS*DF_E, 512, 1, rows4); });
    A.en = floats("enc.output_norm.weight", DF_E, DF_E);
    A.on = floats("output_norm.weight", DF_E, DF_E);
    std::vector<df_layer> L(DF_NL);
    for (int il = 0; il < DF_NL; il++) {
        df_layer & Y = L[il];
        const std::string p = "blk." + std::to_string(il) + ".";
        auto n = [&](const char * s) { return p + s; };
        Y.an  = floats(n("attn_norm.weight").c_str(), DF_E, DF_E);
        Y.fn  = floats(n("ffn_norm.weight").c_str(), DF_E, DF_E);
        Y.acb = floats(n("attn_conv_base").c_str(), DF_E, 4*DF_E);
        Y.fcb = floats(n("ffn_conv_base").c_str(), DF_E, 4*DF_E);
        Y.qn  = floats(n("attn_q_norm.weight").c_str(), 128, 128);
        Y.kn  = floats(n("attn_k_norm.weight").c_str(), 128, 128);
        auto conv = [&](const char * s) {
            put(matrix(n(s).c_str(), DF_E, 512), DF_E, 128, 128, [](int i) { return i; }, 1, nw);
            nw += 128;
            return nw - 128;
        };
        Y.acp = conv("attn_conv_proj.weight");
        Y.fcp = conv("ffn_conv_proj.weight");
        Y.qkv = spread(640, 1, [&] {
            const std::vector<uint8_t> q = matrix(n("attn_q.weight").c_str(), DF_E, DF_E), k = matrix(n("attn_k.weight").c_str(), DF_E, 256), v = matrix(n("attn_v.weight").c_str(), DF_E, 256);
            for (int i = 0; ok && i < 512; i++) {
                put(q, DF_E, 1, 1, [&](int) { return 4*i; }, 1, i + i/4);
            }
            put(k, DF_E, 64, 1, rows4, 5, 4);
            put(v, DF_E, 64, 1, rows4, 5, 64*5 + 4);
        });
        Y.o  = spread(512, 1, [&] { put(matrix(n("attn_output.weight").c_str(), DF_E, DF_E), DF_E, 512, 1, rows4); });
        Y.gu = spread(768, 4, [&] {
            put(matrix(n("ffn_gate.weight").c_str(), DF_E, DF_F), DF_E, 1536, 1, rows4, 2, 0);
            put(matrix(n("ffn_up.weight").c_str(), DF_E, DF_F), DF_E, 1536, 1, rows4, 2, 1);
        });
        Y.dn = spread(512, 3, [&] { put(matrix(n("ffn_down.weight").c_str(), DF_F, DF_E), DF_F, 512, 1, rows4); });
    }
    A.sh = nw;
    put(matrix("selector_hidden.weight", DF_E, DF_RANK), DF_E, 64, 1, rows4, 1, nw);
    nw += 64;
    GGML_ASSERT(nw == NW && nf <= NF);
    for (int k = 0; k < 2; k++) {
        const std::vector<uint8_t> v = read(k ? "selector_successor.weight" : "selector_predecessor.weight", GGML_TYPE_Q8_0, DF_RANK, 0);
        std::vector<df_q8> & d = k ? M->next : M->prev;
        d.resize(v.size()/sizeof(df_q8));
        memcpy(d.data(), v.data(), v.size());
    }
    M->n_vocab = (int) (M->next.size()/8);
    const float eps = [&] { const int64_t k = gguf_find_key(g, "dflash.attention.layer_norm_rms_epsilon"); return k < 0 ? 1e-6f : gguf_get_val_f32(g, k); }();
    const float fb  = [&] { const int64_t k = gguf_find_key(g, "dflash.rope.freq_base"); return k < 0 ? 1e7f : gguf_get_val_f32(g, k); }();
    const int64_t kl = gguf_find_key(g, "dflash.target_layers"), km = gguf_find_key(g, "tokenizer.ggml.mask_token_id");
    if (kl >= 0 && gguf_get_kv_type(g, kl) == GGUF_TYPE_ARRAY && (gguf_get_arr_type(g, kl) == GGUF_TYPE_INT32 || gguf_get_arr_type(g, kl) == GGUF_TYPE_UINT32)) {
        const int32_t * v = (const int32_t *) gguf_get_arr_data(g, kl);
        M->layers.assign(v, v + gguf_get_arr_n(g, kl));
    }
    mask = km < 0 ? -1 : (int32_t) gguf_get_val_u32(g, km);
    const int64_t kt = gguf_find_key(g, "dflash.target_feature_tap");
    ok = ok && M->layers.size() == DF_TAPS && mask >= 0 && kt >= 0 && strcmp(gguf_get_val_str(g, kt), "attn_input") == 0;
    fclose(fd);
    gguf_free(g);
    ggml_free(meta);
    if (!ok) {
        return nullptr;
    }
    M->A.mask = (uint64_t) (M->f + (size_t) nf*4); // written by df_set_head()
    A.L     = (const df_layer *) (M->f + (size_t) NF*4);
    A.eps   = eps;
    A.theta = fb;
    A.w     = (uint64_t) M->w;
    A.x     = (uint64_t) M->x;
    A.fin   = M->fin;
    CUDA_CHECK(hipMemcpy(M->w, S.data(), S.size(), hipMemcpyHostToDevice));
    CUDA_CHECK(hipMemcpy(M->f, F.data(), F.size(), hipMemcpyHostToDevice));
    CUDA_CHECK(hipMemcpy(M->f + (size_t) NF*4, L.data(), DF_NL*sizeof(df_layer), hipMemcpyHostToDevice));
    return M;
}

// the short list: words and a function that gives a row of the output matrix; embedding of the mask
static void df_set_head(df_model & M, std::vector<int32_t> ids, const std::function<const df_q8 *(int32_t)> & row, const float * mask) {
    M.ids = std::move(ids);
    M.ids.resize(M.ids.size() & ~(size_t) 3);
    const size_t n = M.ids.size();
    const size_t W = 8*DF_NB; // waves, they take turns in memory
    std::vector<uint8_t> S((n + W - 1)/W*W*DF_ROW);
    for (size_t i = 0; i < n; i++) {
        const df_q8 * b = row(M.ids[i]);
        const size_t w = (i*W + W - 1)/n;
        uint8_t * p = S.data() + ((i - n*w/W)*W + w)*DF_ROW;
        for (int k = 0; k < 64; k++) {
            memcpy(p + k*32, b[k].q, 32);
            ((uint16_t *) (p + 2048))[(k & 31)*2 + (k >> 5)] = b[k].d;
        }
    }
    ggml_cuda_set_device(M.card);
    CUDA_CHECK(hipMalloc((void **) &M.hw, S.size()));
    CUDA_CHECK(hipMemcpy(M.hw, S.data(), S.size(), hipMemcpyHostToDevice));
    CUDA_CHECK(hipMemcpy((void *) M.A.mask, mask, DF_E*4, hipMemcpyHostToDevice));
    M.host_size = DF_H_Y + (3*n + 3*DF_RANK + 3*W*4)*4;
    CUDA_CHECK(hipHostMalloc((void **) &M.host, M.host_size, hipHostMallocCoherent | hipHostMallocMapped));
    memset(M.host, 0, M.host_size);
    df_args & A = M.A;
    A.hw    = (uint64_t) M.hw;
    A.nh    = (int32_t) n;
    A.emb   = (uint64_t) (M.host + DF_H_EMB);
    A.y     = (uint64_t) (M.host + DF_H_Y);
    A.done  = (uint32_t *) (M.host + DF_H_DONE);
    A.abort = (uint32_t *) (M.host + DF_H_ABORT);
}

static void df_launch(df_model & M, const df_req & R) {
    df_args & A = M.A;
    df_model::ring & C = M.rings[R.seq];
    ggml_cuda_set_device(M.card);
    if (M.tok + DF_OPS > 0xFF00) { // tokens have 16 bits
        CUDA_CHECK(hipStreamSynchronize(M.stream));
        CUDA_CHECK(hipMemsetAsync(M.x, 0, DF_X_SIZE, M.stream));
        CUDA_CHECK(hipStreamSynchronize(M.stream));
        M.tok = 8;
    }
    A.kv = (uint64_t) (M.kv + (size_t) R.seq*DF_NL*DF_KV);
    A.ni = R.ni;
    A.nb = R.emb ? DF_NP : 0;
    A.plain = R.plain;
    A.p0  = R.p0;
    A.pos = R.pos;
    const int32_t p0 = R.ni > 0 ? R.fpos[0] : R.pos; // the text may have been cut back
    while (C.next > C.first && C.pos[(C.next - 1) % DF_RING] >= p0) {
        C.next--;
    }
    const int64_t first = std::max(C.first, C.next + R.ni - M.window);
    A.first = (int32_t) (first % DF_RING);
    A.nctx  = (int32_t) std::max<int64_t>(C.next - first, 0);
    for (int i = 0; i < DF_NI; i++) {
        A.ft[i]   = R.ft[i];
        A.ipos[i] = R.fpos[i];
        A.cell[i] = (int32_t) ((C.next + i) % DF_RING);
        if (i < R.ni) {
            C.pos[A.cell[i]] = R.fpos[i];
        }
    }
    C.next += R.ni;
    C.first = std::max(C.first, C.next - (DF_RING - DF_NI));
    if (R.emb) {
        memcpy(M.host + DF_H_EMB, R.emb, DF_E*4);
    }
    A.tok0 = M.tok;
    M.tok += DF_OPS;
    A.run  = ++M.run;
    A.fin_last += DF_NB;
    (void) hipGetLastError(); // errors of earlier calls
    df_main<<<DF_NB, DF_NT, 0, M.stream>>>(A);
    CUDA_CHECK(hipGetLastError());
}

static void df_wait(const df_model & M) {
    const int64_t t0 = ggml_time_us();
    for (uint32_t spin = 1; (int32_t) (__atomic_load_n(M.A.done, __ATOMIC_ACQUIRE) - M.run) < 0; spin++) {
#if defined(__x86_64__) && !defined(__HIP_DEVICE_COMPILE__)
        __builtin_ia32_pause();
#endif
        if (spin % (1u << 20) == 0 && ggml_time_us() - t0 > 30*1000*1000) {
            GGML_ABORT("gcn-df: launch %u does not end", M.run);
        }
    }
    if (*M.A.abort != 0) {
        GGML_ABORT("gcn-df: exchange %u timed out", *M.A.abort);
    }
}

static float df_h2f(uint16_t h) { return ggml_fp16_to_fp32(h); }

// the best words of position p (1..3)
static void df_top(const df_model & M, int p, df_pick & R) {
    const float * y = (const float *) (M.host + DF_H_Y) + (size_t) (p - 1)*M.ids.size();
    std::vector<std::pair<float, int>> h;
    const int64_t n = (int64_t) M.ids.size(), W = 8*DF_NB;
    const float * top = (const float *) (M.host + DF_H_Y) + 3*n + 3*DF_RANK + (p - 1)*W*4; // bounds for 64 words
    float low = -INFINITY;
    for (int64_t w = 0; w < W; w++) {
        const int64_t a0 = n*w/W, a1 = n*(w + 1)/W;
        for (int64_t k = 0; a0 + 64*k < a1; k++) {
            if (top[w*4 + k] <= low) {
                continue;
            }
            for (int64_t i = a0 + 64*k; i < std::min(a1, a0 + 64*k + 64); i++) {
                if (y[i] > low) {
                    h.emplace_back(y[i], (int) i);
                    std::push_heap(h.begin(), h.end(), std::greater<>());
                    if (h.size() > DF_TOPK) {
                        std::pop_heap(h.begin(), h.end(), std::greater<>());
                        h.pop_back();
                    }
                    low = h.size() == DF_TOPK ? h.front().first : -INFINITY;
                }
            }
        }
    }
    std::sort(h.begin(), h.end(), std::greater<>());
    for (int i = 0; i < DF_TOPK; i++) {
        R.id[i] = i < (int) h.size() ? M.ids[h[i].second] : -1;
        R.s[i]  = i < (int) h.size() ? h[i].first : -INFINITY;
    }
}

// adds the scores of the pairs with the word before
static void df_pairs(const df_model & M, int p, int32_t before, df_pick & R) {
    const float * gate = (const float *) (M.host + DF_H_Y) + 3*M.ids.size() + (size_t) (p - 1)*DF_RANK;
    float a[DF_RANK];
    const df_q8 * b = M.prev.data() + (size_t) before*8;
    for (int k = 0; k < 8; k++) {
        const float d = df_h2f(b[k].d);
        for (int i = 0; i < 32; i++) {
            a[k*32 + i] = gate[k*32 + i]*d*b[k].q[i];
        }
    }
    for (int c = 0; c < DF_TOPK; c++) {
        if (R.id[c] < 0) {
            continue;
        }
        const df_q8 * n = M.next.data() + (size_t) R.id[c]*8;
        float s = 0.0f;
        for (int k = 0; k < 8; k++) {
            float e = 0.0f;
            for (int i = 0; i < 32; i++) {
                e += a[k*32 + i]*n[k].q[i];
            }
            s += e*df_h2f(n[k].d);
        }
        R.s[c] += s;
    }
}

// ---------------------------------------------------------------- interface

struct df_row { // features of a token that is not in the ring yet
    int32_t  pos;
    uint64_t launch;
};

static struct df_state {
    std::unique_ptr<df_model>        m;
    const ggml_tensor *              embd = nullptr;  // embeddings of the words, host memory
    uint8_t *                        rows = nullptr;  // host memory: features of the last launches
    float *                          feed = nullptr;  // host memory: features of a prompt
    std::vector<std::vector<df_row>> pend;            // by sequence
    std::vector<float>               e;               // embedding of the last token
    std::vector<int>                 layers;
    int32_t                          token = -1;      // of the last draft
    int                              p0    = 1;
} g_df;

static constexpr size_t DF_ROW_SIZE = (size_t) DF_TAPS*DF_E*4; // f32, or 16 bytes for 4 values of the kernel

static int df_device(const ggml_tensor * t) {
    int d = -1;
    if (t == nullptr || t->data == nullptr || hipPointerGetAttribute(&d, HIP_POINTER_ATTRIBUTE_DEVICE_ORDINAL, (hipDeviceptr_t) t->data) != hipSuccess) {
        (void) hipGetLastError();
        return -1;
    }
    return d;
}

static void df_embd(int32_t token, float * dst) {
    const ggml_tensor * t = g_df.embd;
    const uint8_t * p = (const uint8_t *) t->data + (size_t) token*t->nb[1];
    if (t->type == GGML_TYPE_F32) {
        memcpy(dst, p, DF_E*4);
    } else {
        ggml_get_type_traits(t->type)->to_float(p, dst, DF_E);
    }
}

int ggml_cuda_draft_load(const char * path, int n_seq, const ggml_tensor * first, const ggml_tensor * output, const ggml_tensor * embd,
                         const int32_t * ids, size_t n_ids, int32_t * layers) {
    df_state & S = g_df;
    if (S.m) {
        CUDA_CHECK(hipHostFree(S.rows));
        CUDA_CHECK(hipHostFree(S.feed));
    }
    S = {};
    const int card = df_device(first), from = df_device(output);
    const hipStream_t stream = card < 0 ? nullptr : ggml_cuda_vm_stream(card);
    if (stream == nullptr || from < 0 || output->type != GGML_TYPE_Q8_0 || output->ne[0] != DF_E || !ggml_backend_buft_is_cuda_repack(output->buffer->buft) ||
            embd == nullptr || embd->ne[0] != DF_E || !ggml_backend_buffer_is_host(embd->buffer) || (embd->type != GGML_TYPE_F32 && !ggml_get_type_traits(embd->type)->to_float)) {
        GGML_LOG_WARN("%s: this model has no place for a drafter\n", __func__);
        return 0;
    }
    int32_t mask = -1;
    auto M = df_load(path, card, n_seq, stream, mask);
    if (!M || mask >= embd->ne[1] || M->n_vocab < output->ne[1]) {
        return 0;
    }
    S.embd = embd;
    S.e.resize(DF_E);
    df_embd(mask, S.e.data());
    {
        const size_t rows = (size_t) output->ne[1], nsp = DF_E/32 + 1; // see repack_q8_0_host()
        std::vector<uint8_t> O(rows*nsp*34);
        ggml_cuda_set_device(from);
        CUDA_CHECK(hipMemcpy(O.data(), output->data, O.size(), hipMemcpyDeviceToHost));
        df_q8 r[DF_E/32];
        df_set_head(*M, std::vector<int32_t>(ids, ids + n_ids), [&](int32_t id) {
            for (size_t k = 0; k < DF_E/32; k++) {
                memcpy(r[k].q, O.data() + (id*nsp + k)*32, 32);
                memcpy(&r[k].d, O.data() + rows*nsp*32 + (id*nsp + k)*2, 2);
            }
            return (const df_q8 *) r;
        }, S.e.data());
    }
    CUDA_CHECK(hipHostMalloc((void **) &S.rows, DF_ROWS*DF_ROW_SIZE, hipHostMallocCoherent | hipHostMallocMapped));
    CUDA_CHECK(hipHostMalloc((void **) &S.feed, DF_FEED*DF_ROW_SIZE, hipHostMallocCoherent | hipHostMallocMapped));
    S.pend.resize(n_seq);
    S.layers.assign(M->layers.begin(), M->layers.end());
    std::copy(S.layers.begin(), S.layers.end(), layers);
    S.m = std::move(M);
    GGML_LOG_INFO("%s: drafter with %zu words on device %d\n", __func__, S.m->ids.size(), card);
    return (int) S.layers.size();
}

const std::vector<int> & ggml_cuda_draft_layers() { return g_df.layers; }

uint8_t * ggml_cuda_draft_row(uint64_t launch) {
    return g_df.rows ? g_df.rows + (launch % DF_ROWS)*DF_ROW_SIZE : nullptr;
}

static void df_push(int seq, int n) { // the first pending rows into the ring
    std::vector<df_row> & V = g_df.pend[seq];
    df_req R;
    R.seq = seq;
    R.ni  = n;
    for (int i = 0; i < n; i++) {
        R.ft[i]   = (uint64_t) ggml_cuda_draft_row(V[i].launch);
        R.fpos[i] = V[i].pos;
    }
    V.erase(V.begin(), V.begin() + n);
    df_launch(*g_df.m, R);
}

void ggml_cuda_draft_note(int seq, int32_t pos, uint64_t launch) {
    if (!g_df.m || seq < 0 || seq >= (int) g_df.pend.size()) {
        return;
    }
    std::vector<df_row> & V = g_df.pend[seq];
    while (!V.empty() && V.back().pos >= pos) {
        V.pop_back();
    }
    V.push_back({ pos, launch });
    int card = 0;
    CUDA_CHECK(hipGetDevice(&card));
    for (int s = 0; s < (int) g_df.pend.size(); s++) { // nobody drafts, the memory is needed again
        std::vector<df_row> & W = g_df.pend[s];
        while (W.size() >= 2*DF_NI || (!W.empty() && launch - W.front().launch > DF_ROWS/2)) {
            df_push(s, std::min<int>(DF_NI, W.size()));
        }
    }
    CUDA_CHECK(hipSetDevice(card));
}

float * ggml_cuda_draft_rows(int n) {
    df_state & S = g_df;
    if (!S.m || n > DF_FEED) {
        return nullptr;
    }
    ggml_cuda_set_device(S.m->card);
    CUDA_CHECK(hipStreamSynchronize(S.m->stream)); // the last ones may be in use
    return S.feed;
}

void ggml_cuda_draft_feed(int seq, const int32_t * pos, int n) {
    df_state & S = g_df;
    if (!S.m || seq < 0 || seq >= (int) S.pend.size() || n <= 0) {
        return;
    }
    std::vector<df_row> & V = S.pend[seq];
    while (!V.empty() && V.back().pos >= pos[0]) {
        V.pop_back();
    }
    while (!V.empty()) {
        df_push(seq, std::min<int>(DF_NI, V.size()));
    }
    for (int i = 0; i < n; i += DF_NI) {
        df_req R;
        R.seq   = seq;
        R.plain = true;
        R.ni    = std::min(DF_NI, n - i);
        for (int k = 0; k < R.ni; k++) {
            R.ft[k]   = (uint64_t) (S.feed + (size_t) (i + k)*DF_TAPS*DF_E);
            R.fpos[k] = pos[i + k];
        }
        df_launch(*S.m, R);
    }
}

bool ggml_cuda_draft_launch(int seq, int32_t pos, int32_t token, int p0) {
    df_state & S = g_df;
    if (!S.m || seq < 0 || seq >= (int) S.pend.size() || token < 0 || token >= S.embd->ne[1] || p0 < 1 || p0 >= DF_NP) {
        return false;
    }
    std::vector<df_row> & V = S.pend[seq];
    while (!V.empty() && V.back().pos >= pos) {
        V.pop_back();
    }
    while (V.size() > DF_NI) {
        df_push(seq, DF_NI);
    }
    df_embd(token, S.e.data());
    df_req R;
    R.seq  = seq;
    R.last = token;
    R.pos  = pos;
    R.emb  = S.e.data();
    R.p0   = p0;
    R.ni   = (int) V.size();
    for (int i = 0; i < R.ni; i++) {
        R.ft[i]   = (uint64_t) ggml_cuda_draft_row(V[i].launch);
        R.fpos[i] = V[i].pos;
    }
    V.clear();
    df_wait(*S.m); // the card has read the last embedding
    df_launch(*S.m, R);
    S.token = token;
    S.p0    = p0;
    return true;
}

int ggml_cuda_draft_result(const int32_t * given, int32_t * out, float * prob) {
    df_state & S = g_df;
    if (!S.m || S.token < 0) {
        return 0;
    }
    df_wait(*S.m);
    int32_t before = S.p0 > 1 ? given[S.p0 - 2] : S.token;
    int n = 0;
    for (int p = S.p0; p < DF_NP; p++) {
        df_pick P;
        df_top(*S.m, p, P);
        df_pairs(*S.m, p, before, P);
        const int k = (int) (std::max_element(P.s, P.s + DF_TOPK) - P.s);
        if (P.id[k] < 0) {
            break;
        }
        float sum = 0.0f;
        for (int i = 0; i < DF_TOPK; i++) {
            sum += expf(P.s[i] - P.s[k]);
        }
        out[n]    = before = P.id[k];
        prob[n++] = 1.0f/sum;
    }
    S.token = -1;
    return n;
}

void ggml_cuda_draft_clear(int seq) {
    df_state & S = g_df;
    if (S.m && seq >= 0 && seq < (int) S.pend.size()) {
        S.pend[seq].clear();
        S.m->rings[seq] = {};
    }
}

#else

int  ggml_cuda_draft_load(const char *, int, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const int32_t *, size_t, int32_t *) { return 0; }
float * ggml_cuda_draft_rows(int) { return nullptr; }
void ggml_cuda_draft_feed(int, const int32_t *, int) {}
bool ggml_cuda_draft_launch(int, int32_t, int32_t, int) { return false; }
int  ggml_cuda_draft_result(const int32_t *, int32_t *, float *) { return 0; }
void ggml_cuda_draft_clear(int) {}
const std::vector<int> & ggml_cuda_draft_layers() { static const std::vector<int> v; return v; }
uint8_t * ggml_cuda_draft_row(uint64_t) { return nullptr; }
void ggml_cuda_draft_note(int, int32_t, uint64_t) {}

#endif
