#include "gcn-nsp.cuh"
#include "gcn-vm.cuh"
#include "gcn-df.cuh"
#include "repack-gcn.cuh"
#include "ggml-cuda.h"

#include "ggml-backend-impl.h"

#include <deque>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <unordered_map>
#include <vector>

static void vm_dump_tensor(FILE * f, const ggml_tensor * t) {
    const ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    fprintf(f, "%s{%s|%s|%lldx%lldx%lldx%lld|nb %zu,%zu,%zu|%s|%p}", t->name, ggml_op_desc(t), ggml_type_name(t->type),
            (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3], t->nb[1], t->nb[2], t->nb[3],
            buf ? ggml_backend_buffer_name(buf) : "-", t->data);
}

// values of the small inputs, $GGML_CUDA_VM_DUMP_VALS graphs per device and size
static void vm_dump_values(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, FILE * f) {
    std::set<const void *> seen;
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    for (int i = 0; i < cgraph->n_nodes; i++) {
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            const ggml_tensor * t = cgraph->nodes[i]->src[j];
            if (t == nullptr || t->op != GGML_OP_NONE || strchr(t->name, '#') == nullptr || !seen.insert(t->data).second) {
                continue;
            }
            std::vector<uint8_t> v(std::min<size_t>(ggml_nbytes(t), 1u << 20));
            CUDA_CHECK(cudaMemcpy(v.data(), t->data, v.size(), cudaMemcpyDeviceToHost));
            fprintf(f, "   %s %s %lldx%lld:", t->name, ggml_type_name(t->type), (long long) t->ne[0], (long long) t->ne[1]);
            const size_t n = v.size()/ggml_type_size(t->type);
            for (size_t k = 0; k < n; k++) {
                if (k >= 40 && k + 12 < n) {
                    continue;
                }
                switch (t->type) {
                    case GGML_TYPE_I32: fprintf(f, " %d", ((const int32_t *) v.data())[k]); break;
                    case GGML_TYPE_I64: fprintf(f, " %lld", (long long) ((const int64_t *) v.data())[k]); break;
                    case GGML_TYPE_F16: fprintf(f, " %g", ggml_fp16_to_fp32(((const ggml_fp16_t *) v.data())[k])); break;
                    case GGML_TYPE_F32: fprintf(f, " %g", ((const float *) v.data())[k]); break;
                    default: break;
                }
            }
            fprintf(f, "\n");
        }
    }
}

void ggml_cuda_vm_dump(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    static const char * path = getenv("GGML_CUDA_VM_DUMP");
    if (path == nullptr || cgraph->n_nodes < 8) {
        return;
    }
    static const char * vals = getenv("GGML_CUDA_VM_DUMP_VALS");
    if (vals) {
        static std::map<std::pair<int, int>, int> cnt;
        if (cnt[{ ctx.device, cgraph->n_nodes }]++ < atoi(vals)) {
            FILE * f = fopen((std::string(path) + ".val").c_str(), "a");
            fprintf(f, "## device %d, %d nodes, uid %llu\n", ctx.device, cgraph->n_nodes, (unsigned long long) cgraph->uid);
            vm_dump_values(ctx, cgraph, f);
            fclose(f);
        }
    }
    static std::set<std::pair<int, int>> seen;
    if (!seen.insert({ ctx.device, cgraph->n_nodes }).second) {
        return;
    }
    FILE * f = fopen(path, "a");
    fprintf(f, "## device %d, %d nodes, uid %llu\n", ctx.device, cgraph->n_nodes, (unsigned long long) cgraph->uid);
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * n = cgraph->nodes[i];
        fprintf(f, "%4d %d ", i, n->flags & GGML_TENSOR_FLAG_COMPUTE ? 1 : 0);
        vm_dump_tensor(f, n);
        fprintf(f, " p");
        for (int k = 0; k < 12; k++) {
            fprintf(f, " %d", ((const int32_t *) n->op_params)[k]);
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            if (n->src[j]) {
                fprintf(f, "\n        <- ");
                vm_dump_tensor(f, n->src[j]);
            }
        }
        fprintf(f, "\n");
    }
    fclose(f);
}

#if defined(GGML_USE_HIP) && (defined(GCN) || !defined(__HIP_DEVICE_COMPILE__))

#include "gcn-vm-kernel.cuh"

static constexpr int    VM_MAXC    = 8;            // cards
static constexpr int    VM_SLOTS   = 32;           // cached programs
static constexpr int    VM_MAXI    = 1024;         // instructions per program and card
static constexpr size_t VM_SCRATCH = 16u << 20;
static constexpr size_t VM_HOST    = 8u << 20;
static constexpr size_t VM_HLAYER  = 512u << 10;   // exchange area of one layer, two of them alternate
static constexpr int    VM_FLIGHTS = 4;            // whole tokens on the cards at the same time
static constexpr int    VM_STOPS   = 64;           // launches that can be stopped

static int vm_env(const char * name, int def) {
    const char * e = getenv(name);
    return e ? atoi(e) : def;
}

static bool vm_debug() {
    static const bool d = vm_env("GGML_CUDA_VM_DEBUG", 0) != 0;
    return d;
}

struct vm_card {
    cudaStream_t stream  = nullptr;
    cudaEvent_t  ev_in   = nullptr;
    cudaEvent_t  ev_out  = nullptr;
    vm_bar *     bar     = nullptr;
    uint8_t *    scratch = nullptr;
    vm_ins *     prog    = nullptr; // VM_SLOTS programs
    vm_ins *     prog_h  = nullptr; // pinned copy
    uint64_t *   prof    = nullptr;
    uint32_t *   gate    = nullptr; // arrival counter
    uint32_t     arrived = 0;
    uint32_t     fin     = 0;       // waves that have reported their end, gate[32]
    uint32_t *   stop    = nullptr; // numbers of the launches that nobody needs, a ring; VRAM, the host writes it
    volatile uint32_t * hdp = nullptr; // register that flushes the writes of the host
    uint32_t     k       = 0;
    int          ncu     = 0;
};

// rows [r0, r1) of up to 4 weights of one activation, stored back to back per card
struct vm_group {
    int       nt = 0;
    int64_t   K  = 0;
    const ggml_tensor * t[4] = {};
    int       r0[VM_MAXC][4] = {}, r1[VM_MAXC][4] = {};
    uint8_t * w[VM_MAXC]    = {};
    int       rows[VM_MAXC] = {};
};

struct vm_out {
    const ggml_tensor * t;
    uint64_t            p; // where the program leaves it
};

struct v2_prog;
struct q4_prog;

struct vm_prog {
    ~vm_prog();
    std::unique_ptr<v2_prog> v2;           // dataflow version instead of the fields below
    std::unique_ptr<q4_prog> q4;           // the same for qwen4exp
    int      owner   = 0;
    int      ncards  = 1;                  // 1: no exchange
    int      slot    = 0;
    int      n[VM_MAXC]    = {};
    int      nbar[VM_MAXC] = {};
    uint32_t hops    = 0;
    std::vector<vm_out> outs;              // for the check mode
    // v2, q4
    uint64_t in = 0, out = 0;              // residual at the ends of the split
    uint64_t in2 = 0, out2 = 0;            // q4: normalized
    bool     first = false, last = false;  // the token starts, ends here
};

struct vm_wait { // split that is launched together with the following ones
    ggml_backend_cuda_context * ctx;
    ggml_cgraph *               cgraph;
    vm_prog *                   prog;
    vm_run                      run;       // the regular kernels
    std::vector<std::function<void()>> copies; // move the residual to the next split if they do not run together
};

struct vm_input { // copy of a tensor from host memory to a card that is not made yet
    uint64_t              dst;
    const ggml_tensor *   src;
    std::function<void()> copy;
    bool                  used = false; // taken by a program
};

struct vm_get { // part of the logits that is wanted elsewhere
    size_t off;
    void * dst;
    size_t n;
};

struct vm_flight { // qwen4exp: a whole token on the cards, its end is a flag in host memory
    std::vector<const ggml_backend_cuda_context *> cards;
    std::vector<cudaEvent_t> events;           // complete when it is done
    std::vector<vm_get>      gets;
    uint32_t                 seq = 0;
    const uint8_t *          h   = nullptr;    // its logits
    uint64_t                 ahead = 0;        // nobody has asked for it yet
    int32_t                  chat = -1, pos = 0; // place of the token
    uint64_t                 launch = 0;       // number for the drafter
};

struct vm_chain {
    ~vm_chain();
    std::vector<uint64_t>    uids;
    std::unique_ptr<v2_prog> v2;
};

static struct vm_state {
    std::recursive_mutex mu;
    bool       ready    = false;
    bool       failed   = false;
    int        ncards   = 0;
    vm_card    card[VM_MAXC];
    uint8_t *  host     = nullptr;
    uint32_t * abort    = nullptr;
    uint32_t * here     = nullptr;         // last complete launch of every card, 16 words apart
    uint32_t * go       = nullptr;
    uint32_t   seq      = 0;
    uint32_t   tok      = 1;
    int        slot     = 0;
    uint64_t   slot_uid[VM_SLOTS] = {};
    std::unordered_map<uint64_t, std::unique_ptr<vm_prog>> cache; // null: not covered
    std::map<const void *, vm_group> groups;
    std::vector<vm_wait> wait;
    std::atomic<bool>    waiting = false;
    uint64_t             link[2] = {};     // inputs of the split that continues the last one in wait
    std::vector<std::pair<ggml_backend_cuda_context *, cudaEvent_t>> events; // to be recorded after the launch
    std::unordered_map<uint64_t, vm_chain> chains; // by the last split
    std::vector<vm_input> inputs[VM_MAXC];         // copies the next launch replaces
    bool                  hot[VM_MAXC] = {};       // the last split of the card was launched by a program that reads them itself
    // qwen4exp: the end of a token is a flag in host memory, no stream or event waits for it
    bool                  full    = false;         // wait is a whole token, the next call of the backend launches it
    bool                  want    = true;          // hints for this token, see ggml_cuda_vm_token_hint()
    bool                  more    = false;
    bool                  ahead   = false;
    bool                  refused = false;         // the token ahead was not launched
    void *                state   = nullptr;       // the residual behind the last layer goes here
    uint64_t              n_ahead = 0;             // number of the last one
    bool                  quiet   = false;         // the last graph was a whole token, it has taken its inputs
    std::deque<vm_flight> run;                     // the tokens that run, as far as we know
    std::deque<vm_flight> late;                    // the last ones that ended before anybody asked for them
    int32_t               chat = -1, pos = 0;      // place of the next token
    uint32_t *            done    = nullptr;       // host: last finished launch of every card, 16 words apart
    uint32_t              run_seq = 0;
    std::atomic<uint64_t> run_y   = 0;             // logits of the last one: the tensor, not written, and the host memory that has them; 0: none
    const uint8_t *       run_h   = nullptr;
    size_t                run_n   = 0;
    std::atomic<bool>     open    = false;         // the caches of the cards may not be written back yet
} g_vm;

static const ggml_tensor * vm_deferred(int card, uint64_t dst) {
    for (vm_input & x : g_vm.inputs[card]) {
        if (x.dst == dst) {
            x.used = true;
            return x.src;
        }
    }
    return nullptr;
}

// the regular kernels need the inputs on the card
static void vm_copy_inputs(ggml_backend_cuda_context & ctx) {
    vm_state & S = g_vm;
    std::vector<vm_input> V;
    V.swap(S.inputs[ctx.device]);
    S.hot[ctx.device] = false;
    if (V.empty()) {
        return;
    }
    ggml_cuda_set_device(ctx.device);
    CUDA_CHECK(hipStreamSynchronize(S.card[ctx.device].stream));
    CUDA_CHECK(hipStreamSynchronize(ctx.stream()));
    for (const vm_input & x : V) {
        x.copy();
    }
}

static int64_t vm_nsp(int64_t K) {
    const int64_t n = K/32;
    return ggml_cuda_repack_nsp(n);
}
static size_t vm_sm_off(int64_t rows, int64_t K) { return (size_t) rows*vm_nsp(K)*16; }
static size_t vm_dd_off(int64_t rows, int64_t K) { return ((size_t) rows*vm_nsp(K)*18 + 3) & ~(size_t) 3; }
static size_t vm_w_size(int64_t rows, int64_t K) { return GGML_PAD(vm_dd_off(rows, K) + (size_t) rows*(K/256)*4, 256); }

static void vm_fence() {
#if defined(__x86_64__) && !defined(__HIP_DEVICE_COMPILE__)
    __builtin_ia32_sfence();
#endif
}

// the cards look at these numbers all the time, so they are in VRAM if the host can write there
static void vm_init_stop(int device, vm_card & C) {
    const size_t size = 4096;
    hipDeviceProp_t P;
    CUDA_CHECK(hipGetDeviceProperties(&P, device));
    if (P.isLargeBar && P.hdpMemFlushCntl && hipExtMallocWithFlags((void **) &C.stop, size, hipDeviceMallocUncached) == hipSuccess) {
        C.hdp = P.hdpMemFlushCntl;
    } else {
        (void) hipGetLastError();
        CUDA_CHECK(hipHostMalloc((void **) &C.stop, size, hipHostMallocCoherent | hipHostMallocMapped));
    }
    for (int i = 0; i <= VM_STOPS; i++) { // the last one is for launches that go on in any case
        ((volatile uint32_t *) C.stop)[i] = 0xFFFFFFFFu;
    }
    vm_fence();
    if (C.hdp) {
        *C.hdp = 1;
    }
}

// the launches of a token ahead end as soon as they can
static void vm_stop(uint64_t id) {
    static const bool on = vm_env("GGML_CUDA_VM_STOP", 1) != 0;
    for (const vm_flight & F : g_vm.run) {
        if (!on || F.ahead != id) {
            continue;
        }
        for (const ggml_backend_cuda_context * ctx : F.cards) {
            const vm_card & C = g_vm.card[ctx->device];
            ((volatile uint32_t *) C.stop)[F.seq % VM_STOPS] = F.seq;
            vm_fence();
            if (C.hdp) {
                *C.hdp = 1;
            }
        }
    }
}

static bool vm_init(int device) {
    vm_state & S = g_vm;
    if (S.ready || S.failed) {
        return S.ready;
    }
    S.ncards = std::min(ggml_backend_cuda_get_device_count(), VM_MAXC);
    CUDA_CHECK(hipHostMalloc((void **) &S.host, VM_HOST, hipHostMallocCoherent | hipHostMallocMapped));
    CUDA_CHECK(hipHostMalloc((void **) &S.abort, 4096, hipHostMallocCoherent | hipHostMallocMapped));
    memset(S.host, 0, VM_HOST);
    memset(S.abort, 0, 4096);
    S.go   = S.abort + 256;
    S.here = S.abort + 512;
    S.done = S.abort + 768;
    for (int c = 0; c < S.ncards; c++) {
        if (!GGML_CUDA_CC_IS_GCN(ggml_cuda_info().devices[c].cc)) {
            S.failed = true;
            ggml_cuda_set_device(device);
            return false;
        }
        vm_card & C = S.card[c];
        ggml_cuda_set_device(c);
        CUDA_CHECK(hipStreamCreateWithFlags(&C.stream, hipStreamNonBlocking));
        CUDA_CHECK(hipEventCreateWithFlags(&C.ev_in, hipEventDisableTiming));
        CUDA_CHECK(hipEventCreateWithFlags(&C.ev_out, hipEventDisableTiming));
        CUDA_CHECK(hipMalloc((void **) &C.bar, sizeof(vm_bar)));
        CUDA_CHECK(hipMalloc((void **) &C.gate, 256));
        CUDA_CHECK(hipMemset(C.gate, 0, 256));
        CUDA_CHECK(hipMalloc((void **) &C.scratch, VM_SCRATCH));
        CUDA_CHECK(hipMalloc((void **) &C.prog, sizeof(vm_ins)*VM_MAXI*VM_SLOTS));
        CUDA_CHECK(hipMalloc((void **) &C.prof, 8*(VM_MAXI + 1)));
        CUDA_CHECK(hipHostMalloc((void **) &C.prog_h, sizeof(vm_ins)*VM_MAXI*VM_SLOTS, 0));
        CUDA_CHECK(hipMemset(C.bar, 0, sizeof(vm_bar)));
        CUDA_CHECK(hipDeviceGetAttribute(&C.ncu, hipDeviceAttributeMultiprocessorCount, c));
        vm_init_stop(c, C);
    }
    ggml_cuda_set_device(device);
    S.ready = true;
    return true;
}

// launches a program on the cards until all its blocks are resident; the blocks leave again if another program has the CUs
template <class F> static void vm_gang(const int * cards, int ncards, int nblocks, F && launch) {
    vm_state & S = g_vm;
    for (int k = 0; ; k++) {
        S.seq = (S.seq + 1) & 0x3FFFFFFF;
        for (int i = 0; i < ncards; i++) {
            const int c = cards[i];
            vm_card & C = S.card[c];
            C.arrived += nblocks;
            const vm_gate gate = { C.gate, S.here + 16*c, S.go, C.arrived, S.seq };
            ggml_cuda_set_device(c);
            (void) hipGetLastError(); // errors of earlier calls
            launch(i, gate);
            CUDA_CHECK(hipGetLastError());
        }
        const int64_t t0 = ggml_time_us();
        const int     sh = std::min(k, 3);
        bool all = false;
        static const int late = vm_env("GGML_CUDA_VM_LATE", 0); // debugging: arrival times over this limit
        if (late) {
            int64_t ta[VM_MAXC] = {};
            for (int left = ncards; left > 0 && ggml_time_us() - t0 < 20000; ) {
                for (int i = 0; i < ncards; i++) {
                    if (ta[i] == 0 && __atomic_load_n(S.here + 16*cards[i], __ATOMIC_ACQUIRE) == S.seq) {
                        ta[i] = ggml_time_us() - t0 + 1;
                        left--;
                    }
                }
            }
            for (int i = 0; i < ncards; i++) {
                if (ta[i] > late || ta[i] == 0) {
                    fprintf(stderr, "gcn-vm: launch %u: card %d after %lld us\n", S.seq, cards[i], (long long) ta[i]);
                }
            }
        }
        while (!all && ggml_time_us() - t0 < (300 << sh)) {
            all = true;
            for (int i = 0; i < ncards; i++) {
                all = all && __atomic_load_n(S.here + 16*cards[i], __ATOMIC_ACQUIRE) == S.seq;
            }
        }
        __atomic_store_n(S.go, 2*S.seq + (all ? 1 : 0), __ATOMIC_RELEASE);
        if (all) {
            return;
        }
        if (vm_debug()) {
            std::string miss;
            for (int i = 0; i < ncards; i++) {
                if (S.here[16*cards[i]] != S.seq) {
                    miss += " " + std::to_string(cards[i]);
                }
            }
            fprintf(stderr, "gcn-vm: launch %u, attempt %d: not enough free CUs, cards%s, waited %lld us\n", S.seq, k, miss.c_str(), (long long) (ggml_time_us() - t0));
        }
        for (int i = 0; i < ncards; i++) {
            CUDA_CHECK(hipStreamSynchronize(S.card[cards[i]].stream));
        }
        std::this_thread::sleep_for(std::chrono::microseconds(250 << sh));
    }
}

// ---------------------------------------------------------------- weight slices of the helpers

static void vm_copy(void * dst, int ddev, const void * src, int sdev, size_t n) {
    static uint8_t * bounce = nullptr;
    constexpr size_t B = 32u << 20;
    if (bounce == nullptr) {
        CUDA_CHECK(hipHostMalloc((void **) &bounce, B, 0));
    }
    for (size_t o = 0; o < n; o += B) {
        const size_t m = std::min(B, n - o);
        ggml_cuda_set_device(sdev);
        if (sdev == ddev) {
            CUDA_CHECK(hipMemcpy((uint8_t *) dst + o, (const uint8_t *) src + o, m, hipMemcpyDeviceToDevice));
        } else {
            CUDA_CHECK(hipMemcpy(bounce, (const uint8_t *) src + o, m, hipMemcpyDeviceToHost));
            ggml_cuda_set_device(ddev);
            CUDA_CHECK(hipMemcpy((uint8_t *) dst + o, bounce, m, hipMemcpyHostToDevice));
        }
    }
}

static vm_group * vm_get_group(int owner, std::vector<const ggml_tensor *> ts, int gran) {
    vm_state & S = g_vm;
    auto it = S.groups.find(ts[0]->data);
    if (it != S.groups.end()) {
        return &it->second;
    }
    vm_group g;
    g.nt = (int) ts.size();
    g.K  = ts[0]->ne[0];
    for (int i = 0; i < g.nt; i++) {
        g.t[i] = ts[i];
    }
    for (int c = 0; c < S.ncards; c++) {
        for (int i = 0; i < g.nt; i++) {
            const int64_t nu = ts[i]->ne[1]/gran;
            g.r0[c][i] = (int) (nu*c/S.ncards)*gran;
            g.r1[c][i] = c == S.ncards - 1 ? (int) ts[i]->ne[1] : (int) (nu*(c + 1)/S.ncards)*gran;
            g.rows[c] += g.r1[c][i] - g.r0[c][i];
        }
        ggml_cuda_set_device(c);
        const size_t size = vm_w_size(g.rows[c], g.K);
        size_t mfree = 0, mtotal = 0;
        CUDA_CHECK(hipMemGetInfo(&mfree, &mtotal));
        if (mfree < size + (256u << 20) || hipMalloc((void **) &g.w[c], size) != hipSuccess) {
            GGML_LOG_WARN("%s: no memory for the weight slices on device %d\n", __func__, c);
            return nullptr;
        }
        const size_t bn = vm_nsp(g.K)*16, bs = vm_nsp(g.K)*2, bd = g.K/256*4;
        size_t at = 0;
        for (int i = 0; i < g.nt; i++) {
            const uint8_t * src = (const uint8_t *) ts[i]->data;
            const int64_t   M = ts[i]->ne[1], a = g.r0[c][i], m = g.r1[c][i] - a;
            vm_copy(g.w[c] + at*bn,                              c, src + a*bn,                         owner, m*bn);
            vm_copy(g.w[c] + vm_sm_off(g.rows[c], g.K) + at*bs,  c, src + vm_sm_off(M, g.K) + a*bs,     owner, m*bs);
            vm_copy(g.w[c] + vm_dd_off(g.rows[c], g.K) + at*bd,  c, src + vm_dd_off(M, g.K) + a*bd,     owner, m*bd);
            at += m;
        }
        CUDA_CHECK(hipDeviceSynchronize()); // hipMemcpy inside a device returns early
    }
    ggml_cuda_set_device(owner);
    return &S.groups.emplace(ts[0]->data, g).first->second;
}

static bool v2_free_range(const uint8_t * b, size_t size);
static bool q4_free_range(const uint8_t * b, size_t size);
static void q4_free_tables(const uint8_t * b, size_t size);
static void vm_finish(size_t keep = 0);
static void q4_home();
static bool q4_can_go_ahead(const std::vector<vm_wait> & W);

void ggml_cuda_vm_wait(int device, void * event) {
    CUDA_CHECK(hipStreamWaitEvent(g_vm.card[device].stream, (hipEvent_t) event, 0));
}

void ggml_cuda_vm_free_range(const void * base, size_t size) {
    vm_state & S = g_vm;
    std::lock_guard<std::recursive_mutex> lock(S.mu);
    if (!S.ready) {
        return;
    }
    ggml_cuda_vm_flush(nullptr);
    S.run_y = 0;
    const uint8_t * b = (const uint8_t *) base;
    q4_free_tables(b, size);
    for (auto it = S.groups.begin(); it != S.groups.end(); ) {
        const uint8_t * p = (const uint8_t *) it->first;
        if (p >= b && p < b + size) {
            for (int c = 0; c < S.ncards; c++) {
                CUDA_CHECK(hipFree(it->second.w[c]));
            }
            it = S.groups.erase(it);
            S.cache.clear();
        } else {
            ++it;
        }
    }
    if (v2_free_range(b, size) || q4_free_range(b, size)) {
        S.cache.clear();
        S.chains.clear();
    }
}

// ---------------------------------------------------------------- program builder

struct vm_segs {
    int      n = 0;
    int      end[4] = {};
    uint64_t y[4]   = {};
    void add(int rows, uint64_t p) {
        end[n] = (n ? end[n - 1] : 0) + rows;
        y[n++] = p;
    }
};

struct vm_builder {
    int  owner;
    int  nc;                       // cards that take part
    std::vector<vm_ins> ins[VM_MAXC];
    uint32_t hop = 0;
    size_t   so = 0, ho = 0, hbase = 0;
    bool     fail = false;

    int card(int i) const { return nc == 1 ? owner : i; }

    vm_ins & add(int c, uint32_t op, bool bar) {
        ins[c].push_back({});
        vm_ins & I = ins[c].back();
        I.op  = op;
        I.bar = bar;
        return I;
    }
    size_t salloc(size_t n) {
        const size_t r = so;
        so += GGML_PAD(n, 256);
        fail |= so > VM_SCRATCH;
        return r;
    }
    uint64_t sp(int c, size_t off) const { return (uint64_t) (g_vm.card[c].scratch + off); }
    void hbegin(size_t base) { hbase = base; ho = 0; }
    uint64_t halloc(size_t n, size_t limit = VM_HLAYER) {
        const uint64_t r = (uint64_t) (g_vm.host + hbase + ho);
        ho += GGML_PAD(n, 4096);
        fail |= ho > limit || hbase + ho > VM_HOST;
        return r;
    }

    void set_segs(vm_ins & I, const vm_segs & s) {
        for (int i = 0; i < 4; i++) {
            I.seg_end[i] = i < s.n ? s.end[i] : INT32_MAX;
            I.seg_y[i]   = i < s.n ? s.y[i] : 0;
        }
    }
    void mv(int c, uint64_t w, int64_t rows, int64_t K, uint64_t xq, uint64_t xs, const vm_segs * segs, uint64_t host, uint32_t h,
            uint32_t flags, const float * f, bool bar) {
        vm_ins & I = add(c, VM_MV_Q4K, bar);
        const int G = (int) (K/512);
        I.hop   = h;
        I.flags = flags;
        I.n[0]  = (int) rows;
        I.n[1]  = (int) K;
        I.n[2]  = (int) ((VM_LDS - K - K/32*4)/(4*G)/3*3);
        I.p[0]  = w;
        I.p[1]  = vm_sm_off(rows, K);
        I.p[2]  = vm_dd_off(rows, K);
        I.p[3]  = xq;
        I.p[4]  = xs;
        I.p[5]  = host;
        if (f) {
            memcpy(I.f, f, sizeof(I.f));
        }
        if (segs) {
            set_segs(I, *segs);
        }
    }
    void recv3(int c, uint64_t host, uint32_t h, int rows, const vm_segs & segs, int & waves, bool bar) {
        vm_ins & I = add(c, VM_RECV3, bar);
        I.hop  = h;
        I.n[0] = rows;
        I.n[1] = waves % g_vm.card[c].ncu;
        I.p[0] = host;
        set_segs(I, segs);
        waves += ((rows + 2)/3 + 63)/64;
    }
    void recvq(int c, uint64_t host, uint32_t h, int nsb, int sb0, int64_t K, uint64_t xq, uint64_t xs, int & waves, bool bar) {
        vm_ins & I = add(c, VM_RECVQ, bar);
        I.hop  = h;
        I.n[0] = nsb;
        I.n[1] = waves % g_vm.card[c].ncu;
        I.n[2] = (int) (K/2);
        I.n[3] = sb0;
        I.p[0] = host;
        I.p[1] = xq;
        I.p[2] = xs;
        waves += (nsb*3 + 63)/64;
    }

    // y[i] = w[i] * x for every weight of the group; the rows are spread over the cards, the owner gets everything
    void matvecs(std::vector<const ggml_tensor *> ts, size_t xq, size_t xs, std::vector<uint64_t> y, uint32_t flags, const float * f) {
        const int64_t K = ts[0]->ne[0];
        if (nc == 1) {
            for (size_t i = 0; i < ts.size(); i++) {
                vm_segs s;
                s.add((int) ts[i]->ne[1], y[i]);
                mv(owner, (uint64_t) ts[i]->data, ts[i]->ne[1], K, sp(owner, xq), sp(owner, xs), &s, 0, 0, flags, f, i + 1 == ts.size());
            }
            return;
        }
        const vm_group * g = vm_get_group(owner, ts, 1);
        if (g == nullptr) {
            fail = true;
            return;
        }
        int waves = 0;
        vm_segs own;
        for (int i = 0; i < g->nt; i++) {
            own.add(g->r1[owner][i] - g->r0[owner][i], y[i] + (uint64_t) g->r0[owner][i]*4);
        }
        mv(owner, (uint64_t) g->w[owner], g->rows[owner], K, sp(owner, xq), sp(owner, xs), &own, 0, 0, flags, f, false);
        int left = nc - 1;
        for (int c = 0; c < nc; c++) {
            if (c == owner) {
                continue;
            }
            const uint32_t h    = ++hop;
            const uint64_t host = halloc((size_t) (g->rows[c] + 2)/3*16, VM_HOST);
            mv(c, (uint64_t) g->w[c], g->rows[c], K, sp(c, xq), sp(c, xs), nullptr, host, h, flags, f, false);
            vm_segs s;
            for (int i = 0; i < g->nt; i++) {
                s.add(g->r1[c][i] - g->r0[c][i], y[i] + (uint64_t) g->r0[c][i]*4);
            }
            recv3(owner, host, h, g->rows[c], s, waves, --left == 0);
        }
    }
};

static int g_vm_cut = 0; // debugging: 10*layer + stage, the program ends there

struct vm_cursor {
    std::vector<ggml_tensor *> v;
    size_t i  = 0;
    bool   ok = true;
    ggml_tensor * take(ggml_op op) {
        if (ok && i < v.size() && v[i]->op == op) {
            return v[i++];
        }
        ok = false;
        return nullptr;
    }
    ggml_op peek(size_t k = 0) const { return i + k < v.size() ? v[i + k]->op : GGML_OP_NONE; }
};

static bool vm_is_w(const ggml_tensor * t, int64_t K) {
    return t->type == GGML_TYPE_Q4_K && t->buffer && ggml_backend_buft_is_cuda_repack(t->buffer->buft) && t->ne[0] == K && t->ne[2] == 1 &&
        K % 512 == 0;
}

static float vm_pf(const ggml_tensor * t, int i) { return ggml_get_op_params_f32(t, i); }

// muse-glimmer, one token
static bool vm_build_glimmer(vm_builder & B, vm_cursor & C, std::vector<vm_out> & outs) {
    const int o = B.owner;
    const int cut = g_vm_cut;
#define VM_CUT(stage, ...) if (cut == 10*il + (stage)) { outs = { __VA_ARGS__ }; return !B.fail; }
#define VM_REQ(x) do { if (!(x)) { if (vm_debug()) { fprintf(stderr, "gcn-vm: node %zu: %s\n", C.i, #x); } return false; } } while (0)
    VM_REQ(C.peek() == GGML_OP_RMS_NORM);
    const int64_t E = C.v[0]->ne[0];
    VM_REQ(E % 512 == 0 && ggml_nelements(C.v[0]) == E);

    const size_t P0 = B.salloc(VM_NPM*4), P1 = B.salloc(VM_NPM*4);
    const size_t xq = B.salloc(E), xs = B.salloc(E/8);
    uint64_t x = (uint64_t) C.v[0]->src[0]->data;

    auto norm = [&](uint64_t px, uint64_t mul, uint64_t res, uint64_t out, uint64_t pin, uint64_t pout, float eps, int64_t n, bool bar) -> vm_ins & {
        vm_ins & I = B.add(o, VM_NORM, bar);
        I.n[0] = (int) n;
        I.n[1] = 1;
        I.p[0] = px; I.p[1] = mul; I.p[2] = res; I.p[3] = out; I.p[4] = pin; I.p[5] = pout;
        I.f[0] = eps;
        return I;
    };
    // quantized output of an owner op, received by the other cards
    auto bcast = [&](vm_ins & I, size_t q, size_t s, int64_t K) {
        I.n[2] = (int) (K/2);
        I.p[6] = B.sp(o, q);
        I.p[7] = B.sp(o, s);
        if (B.nc > 1) {
            I.hop  = ++B.hop;
            I.p[8] = B.halloc(K/32*48);
            const uint64_t host = I.p[8];
            const uint32_t h    = I.hop;
            for (int c = 0; c < B.nc; c++) {
                if (c != o) {
                    int waves = 0;
                    B.recvq(c, host, h, (int) (K/32), 0, K, B.sp(c, q), B.sp(c, s), waves, true);
                }
            }
        }
    };

    B.hbegin(0);
    norm(x, 0, 0, 0, 0, B.sp(o, P0), 0, E, true);
    if (C.peek(1) == GGML_OP_RMS_NORM) { // embd_norm
        ggml_tensor * n = C.take(GGML_OP_RMS_NORM);
        norm(x, 0, 0, (uint64_t) n->data, B.sp(o, P0), B.sp(o, P1), vm_pf(n, 0), E, true);
        // keep the sums of the new residual in P0
        norm((uint64_t) n->data, 0, 0, 0, 0, B.sp(o, P0), 0, E, true);
        x = (uint64_t) n->data;
    }

    size_t yq = 0, yk = 0, yv = 0, yg = 0, qr = 0, acc = 0, pm = 0, aq = 0, as = 0, yo = 0, hg = 0, hu = 0, hq = 0, hs = 0;
    int    il = 0;
    while (C.peek() == GGML_OP_RMS_NORM && C.peek(3) != GGML_OP_SCALE) {
        B.hbegin((il & 1)*VM_HLAYER);
        ggml_tensor * n0 = C.take(GGML_OP_RMS_NORM), * m0 = C.take(GGML_OP_MUL);
        ggml_tensor * q  = C.take(GGML_OP_MUL_MAT), * qn = C.take(GGML_OP_RMS_NORM), * qm = C.take(GGML_OP_MUL), * qp = C.peek() == GGML_OP_ROPE ? C.take(GGML_OP_ROPE) : nullptr;
        ggml_tensor * k  = C.take(GGML_OP_MUL_MAT), * kn = C.take(GGML_OP_RMS_NORM), * km = C.take(GGML_OP_MUL), * kp = C.peek() == GGML_OP_ROPE ? C.take(GGML_OP_ROPE) : nullptr;
        ggml_tensor * v  = C.take(GGML_OP_MUL_MAT);
        ggml_tensor * sk = C.take(GGML_OP_SET_ROWS), * sv = C.take(GGML_OP_SET_ROWS);
        ggml_tensor * fa = C.take(GGML_OP_FLASH_ATTN_EXT);
        ggml_tensor * ga = C.take(GGML_OP_MUL_MAT), * gs = C.take(GGML_OP_UNARY), * gm = C.take(GGML_OP_MUL), * ao = C.take(GGML_OP_MUL_MAT);
        ggml_tensor * n1 = C.take(GGML_OP_RMS_NORM), * m1 = C.take(GGML_OP_MUL);
        VM_REQ(C.ok);
        while (C.peek() == GGML_OP_GET_ROWS) { // output selection, one row
            VM_REQ(C.v[C.i]->ne[1] == 1 && C.v[C.i]->src[0]->ne[1] == 1);
            C.i++;
        }
        ggml_tensor * a1 = C.take(GGML_OP_ADD);
        ggml_tensor * n2 = C.take(GGML_OP_RMS_NORM), * m2 = C.take(GGML_OP_MUL);
        ggml_tensor * fg = C.take(GGML_OP_MUL_MAT), * fu = C.take(GGML_OP_MUL_MAT), * gl = C.take(GGML_OP_GLU), * fd = C.take(GGML_OP_MUL_MAT);
        ggml_tensor * n3 = C.take(GGML_OP_RMS_NORM), * m3 = C.take(GGML_OP_MUL), * a2 = C.take(GGML_OP_ADD);
        VM_REQ(C.ok);

        const int64_t D = qm->ne[0], nq = qm->ne[1], nk = km->ne[1];
        const ggml_tensor * K = fa->src[1], * V = fa->src[2], * msk = fa->src[3];
        VM_REQ(D == 128 && nq == nk*16 && qm->ne[2] == 1 && fa->ne[2] == 1 && !qp == !kp);
        VM_REQ(vm_is_w(q->src[0], E) && vm_is_w(k->src[0], E) && vm_is_w(v->src[0], E) && vm_is_w(ga->src[0], E) && vm_is_w(ao->src[0], nq*D));
        VM_REQ(ggml_get_unary_op(gs) == GGML_UNARY_OP_SIGMOID && ggml_get_glu_op(gl) == GGML_GLU_OP_SWIGLU);
        VM_REQ(K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16 && msk && msk->type == GGML_TYPE_F16 && K->ne[3] == 1 && K->nb[2] == 256 &&
               V->nb[1] == K->nb[1] && V->nb[2] == K->nb[2] && sk->nb[1] == K->nb[1] && sv->nb[1] == K->nb[1] && vm_pf(fa, 1) == 0.0f);
        for (int j = 4; j < GGML_MAX_SRC; j++) {
            VM_REQ(fa->src[j] == nullptr);
        }
        for (const ggml_tensor * r : { qp, kp }) {
            VM_REQ(r == nullptr || (ggml_get_op_params_i32(r, 1) == D && ggml_get_op_params_i32(r, 2) == 0 && vm_pf(r, 7) == 0.0f && vm_pf(r, 8) == 1.0f &&
                   ggml_get_op_params_i32(r, 15) == 0 && r->src[2] == nullptr));
        }
        const int64_t F = fg->src[0]->ne[1];
        VM_REQ(vm_is_w(fg->src[0], E) && vm_is_w(fu->src[0], E) && vm_is_w(fd->src[0], F) && F % (32*B.nc) == 0);
        VM_REQ((uint64_t) n0->src[0]->data == x || il == 0);
        VM_REQ(fg->src[0] == gl->src[0]->src[0] && fu->src[0] == gl->src[1]->src[0]);

        if (yq == 0) {
            yq = B.salloc(nq*D*4); yk = B.salloc(nk*D*4); yv = B.salloc(nk*D*4); yg = B.salloc(nq*D*4); qr = B.salloc(nq*D*4);
            acc = B.salloc((size_t) g_vm.card[o].ncu*16*D*4); pm = B.salloc((size_t) g_vm.card[o].ncu*16*8);
            aq = B.salloc(nq*D); as = B.salloc(nq*D/8); yo = B.salloc(E*4);
            hg = B.salloc(F*4); hu = B.salloc(F*4); hq = B.salloc(F); hs = B.salloc(F/8);
        }

        bcast(norm(x, (uint64_t) m0->src[1]->data, 0, 0, B.sp(o, P0), 0, vm_pf(n0, 0), E, true), xq, xs, E);
        B.matvecs({ q->src[0], k->src[0], v->src[0], ga->src[0] }, xq, xs, { B.sp(o, yq), B.sp(o, yk), B.sp(o, yv), B.sp(o, yg) }, 0, nullptr);
        VM_CUT(1, { ga, B.sp(o, yg) });
        {
            vm_ins & I = B.add(o, VM_QKPREP, true);
            I.n[0] = (int) D; I.n[1] = (int) nq; I.n[2] = (int) nk; I.n[3] = (int) K->nb[1]; I.n[4] = (int) K->nb[2];
            I.f[0] = vm_pf(qn, 0);
            if (qp) {
                I.f[1] = powf(vm_pf(qp, 5), -2.0f/D);
                I.f[2] = vm_pf(qp, 6);
                I.p[9] = (uint64_t) qp->src[1]->data;
            }
            I.p[0] = B.sp(o, yq); I.p[1] = B.sp(o, yk); I.p[2] = B.sp(o, yv);
            I.p[3] = (uint64_t) qm->src[1]->data; I.p[4] = (uint64_t) km->src[1]->data; I.p[5] = B.sp(o, qr);
            I.p[6] = (uint64_t) sk->data; I.p[7] = (uint64_t) sv->data; I.p[8] = (uint64_t) sk->src[1]->data;
            VM_REQ(vm_pf(kn, 0) == vm_pf(qn, 0));
        }
        {
            vm_ins & I = B.add(o, VM_ATTN, true);
            I.n[0] = (int) K->ne[1]; I.n[1] = (int) nk; I.n[2] = (int) K->nb[1]; I.n[3] = (int) K->nb[2];
            I.f[0] = vm_pf(fa, 0);
            I.p[0] = B.sp(o, qr); I.p[1] = (uint64_t) K->data; I.p[2] = (uint64_t) V->data; I.p[3] = (uint64_t) msk->data;
            I.p[4] = B.sp(o, acc); I.p[5] = B.sp(o, pm);
        }
        {
            vm_ins & I = B.add(o, VM_ATTN_OUT, true);
            I.n[0] = (int) nq; I.n[1] = (int) nk;
            I.p[0] = B.sp(o, acc); I.p[1] = B.sp(o, pm); I.p[2] = B.sp(o, yg);
            I.p[3] = cut ? B.sp(o, yo) : 0;
            bcast(I, aq, as, nq*D);
            VM_CUT(2, { gm, B.sp(o, yo) });
        }
        B.matvecs({ ao->src[0] }, aq, as, { B.sp(o, yo) }, 0, nullptr);
        VM_CUT(3, { ao, B.sp(o, yo) });
        norm(B.sp(o, yo), 0, 0, 0, 0, B.sp(o, P1), 0, E, true);
        norm(B.sp(o, yo), (uint64_t) m1->src[1]->data, x, (uint64_t) a1->data, B.sp(o, P1), B.sp(o, P0), vm_pf(n1, 0), E, true);
        VM_CUT(4, { a1, (uint64_t) a1->data });
        bcast(norm((uint64_t) a1->data, (uint64_t) m2->src[1]->data, 0, 0, B.sp(o, P0), 0, vm_pf(n2, 0), E, true), xq, xs, E);

        // hidden layer: every card computes and quantizes its rows, then all cards need the whole vector
        {
            const vm_group * g = B.nc > 1 ? vm_get_group(o, { fg->src[0], fu->src[0] }, 32) : nullptr;
            VM_REQ(B.nc == 1 || g != nullptr);
            uint64_t hp[VM_MAXC] = {};
            uint32_t hh[VM_MAXC] = {};
            if (B.nc > 1) {
                for (int c = 0; c < B.nc; c++) {
                    hh[c] = ++B.hop;
                    hp[c] = B.halloc((size_t) g->rows[c]/2/32*48);
                }
            }
            for (int i = 0; i < B.nc; i++) {
                const int c = B.card(i);
                const int a = g ? g->r0[c][0] : 0, m = g ? g->r1[c][0] - a : (int) F;
                if (g) {
                    vm_segs s;
                    s.add(m, B.sp(c, hg));
                    s.add(m, B.sp(c, hu));
                    B.mv(c, (uint64_t) g->w[c], g->rows[c], E, B.sp(c, xq), B.sp(c, xs), &s, 0, 0, 0, nullptr, true);
                } else {
                    B.matvecs({ fg->src[0], fu->src[0] }, xq, xs, { B.sp(c, hg), B.sp(c, hu) }, 0, nullptr);
                }
                vm_ins & I = B.add(c, VM_NORM, B.nc == 1);
                I.flags = VM_F_GLU;
                I.hop  = hh[c];
                I.n[0] = m; I.n[1] = 1; I.n[2] = (int) (F/2); I.n[3] = a/32;
                I.p[0] = B.sp(c, hg); I.p[1] = B.sp(c, hu); I.p[3] = cut ? B.sp(c, hu) + (uint64_t) a*4 : 0; I.p[6] = B.sp(c, hq); I.p[7] = B.sp(c, hs); I.p[8] = hp[c];
                int waves = (m + 255)/256, left = B.nc - 1;
                for (int d = 0; d < B.nc && B.nc > 1; d++) {
                    if (d != c) {
                        const int da = g->r0[d][0], dm = g->r1[d][0] - da;
                        B.recvq(c, hp[d], hh[d], dm/32, da/32, F, B.sp(c, hq), B.sp(c, hs), waves, --left == 0);
                    }
                }
            }
        }
        VM_CUT(5, { gl, B.sp(o, hu) });
        B.matvecs({ fd->src[0] }, hq, hs, { B.sp(o, yo) }, 0, nullptr);
        VM_CUT(6, { fd, B.sp(o, yo) });
        norm(B.sp(o, yo), 0, 0, 0, 0, B.sp(o, P1), 0, E, true);
        norm(B.sp(o, yo), (uint64_t) m3->src[1]->data, (uint64_t) a1->data, (uint64_t) a2->data, B.sp(o, P1), B.sp(o, P0), vm_pf(n3, 0), E, true);
        x = (uint64_t) a2->data;
        VM_CUT(7, { a2, x });
        outs.push_back({ sk, (uint64_t) sk->data });
        outs.push_back({ sv, (uint64_t) sv->data });
        if (C.i == C.v.size()) {
            outs.push_back({ a2, x });
        }
        il++;
    }
    VM_REQ(il > 0);
    if (C.i < C.v.size()) { // output head
        ggml_tensor * n = C.take(GGML_OP_RMS_NORM), * m = C.take(GGML_OP_MUL), * h = C.take(GGML_OP_MUL_MAT);
        ggml_tensor * s0 = C.take(GGML_OP_SCALE), * s1 = C.take(GGML_OP_SCALE), * th = C.take(GGML_OP_UNARY), * s2 = C.take(GGML_OP_SCALE);
        VM_REQ(C.ok && C.i == C.v.size() && vm_is_w(h->src[0], E) && ggml_get_unary_op(th) == GGML_UNARY_OP_TANH);
        VM_REQ(vm_pf(s0, 1) == 0.0f && vm_pf(s1, 1) == 0.0f && vm_pf(s2, 1) == 0.0f);
        B.hbegin(2*VM_HLAYER);
        bcast(norm(x, (uint64_t) m->src[1]->data, 0, (uint64_t) m->data, B.sp(o, P0), 0, vm_pf(n, 0), E, true), xq, xs, E);
        const float f[4] = { vm_pf(s0, 0), vm_pf(s1, 0), vm_pf(s2, 0), 0.0f };
        B.matvecs({ h->src[0] }, xq, xs, { (uint64_t) s2->data }, VM_F_SOFT, f);
        outs.push_back({ s2, (uint64_t) s2->data });
    }
#undef VM_CUT
#undef VM_REQ
    return !B.fail;
}

struct vm_part { // one split
    int       owner = 0;
    vm_cursor C;
    uint64_t  in = 0, out = 0;
    bool      first = false, last = false;
};

static float vm_val(const std::vector<uint8_t> & b, ggml_type type, size_t i) {
    return type == GGML_TYPE_F16 ? ggml_fp16_to_fp32(((const ggml_fp16_t *) b.data())[i]) : ((const float *) b.data())[i];
}

#include "gcn-vm2-host.h"
#include "gcn-vm4-host.h"
#include "gcn-vm5-host.h"

vm_prog::~vm_prog()   = default;
vm_chain::~vm_chain() = default;

// false: more than one token
static bool vm_nodes(const ggml_cgraph * cgraph, vm_cursor & C) {
    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * n = cgraph->nodes[i];
        switch (n->op) {
            case GGML_OP_NONE: case GGML_OP_VIEW: case GGML_OP_RESHAPE: case GGML_OP_PERMUTE: case GGML_OP_TRANSPOSE: continue;
            default: break;
        }
        if ((n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_is_empty(n)) {
            continue;
        }
        if (n->op == GGML_OP_MUL_MAT && n->ne[1] != 1) {
            return false;
        }
        C.v.push_back(n);
    }
    return C.v.size() >= 8;
}

static std::unique_ptr<vm_prog> vm_build(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int ncards) {
    std::vector<vm_part> parts(1);
    vm_cursor & C = parts[0].C;
    if (!vm_nodes(cgraph, C) || !vm_init(ctx.device)) {
        return nullptr;
    }
    vm_state & S = g_vm;
    auto P = std::make_unique<vm_prog>();
    for (const ggml_tensor * n : C.v) {
        if (n->op == GGML_OP_DSV4_HC_PRE) {
            P->owner = ctx.device;
            P->q4    = n->ne[0] == F5_E ? f5_build(ctx.device, C, *P) : q4_build(ctx.device, C, *P);
            ggml_cuda_set_device(ctx.device);
            return P->q4 ? std::move(P) : nullptr;
        }
    }
    if (ncards == V2_CARDS && S.ncards == V2_CARDS) {
        P->owner = parts[0].owner = ctx.device;
        P->v2    = v2_compile(parts, P->outs);
        P->in    = parts[0].in;
        P->out   = parts[0].out;
        P->first = parts[0].first;
        P->last  = parts[0].last;
        ggml_cuda_set_device(ctx.device);
        return P->v2 ? std::move(P) : nullptr;
    }
    vm_builder B;
    B.owner = ctx.device;
    B.nc    = std::min(ncards, S.ncards);
    if (!vm_build_glimmer(B, C, P->outs)) {
        return nullptr;
    }
    P->owner  = ctx.device;
    P->ncards = B.nc;
    P->hops   = B.hop;
    P->slot   = S.slot;
    S.slot    = (S.slot + 1) % VM_SLOTS;
    S.cache.erase(S.slot_uid[P->slot]);
    S.slot_uid[P->slot] = cgraph->uid;
    for (int i = 0; i < B.nc; i++) {
        const int c = B.card(i), n = (int) B.ins[c].size();
        if (n > VM_MAXI) {
            return nullptr;
        }
        P->n[c] = n;
        for (const vm_ins & I : B.ins[c]) {
            P->nbar[c] += I.bar != 0;
        }
        vm_ins * h = S.card[c].prog_h + (size_t) P->slot*VM_MAXI;
        memcpy(h, B.ins[c].data(), sizeof(vm_ins)*n);
        ggml_cuda_set_device(c);
        CUDA_CHECK(hipMemcpyAsync(S.card[c].prog + (size_t) P->slot*VM_MAXI, h, sizeof(vm_ins)*n, hipMemcpyHostToDevice, S.card[c].stream));
    }
    ggml_cuda_set_device(ctx.device);
    return P;
}

static void vm_launch(ggml_backend_cuda_context & ctx, const vm_prog & P) {
    vm_state & S = g_vm;
    if (*S.abort != 0) {
        GGML_ABORT("gcn-vm: exchange %u timed out", *S.abort);
    }
    vm_card & O = S.card[P.owner];
    if (P.v2) {
        CUDA_CHECK(hipStreamSynchronize(ctx.stream()));
        v2_launch(*P.v2);
        ggml_cuda_set_device(P.owner);
        CUDA_CHECK(hipEventRecord(O.ev_out, O.stream));
        CUDA_CHECK(hipStreamWaitEvent(ctx.stream(), O.ev_out, 0));
        return;
    }
    CUDA_CHECK(hipEventRecord(O.ev_in, ctx.stream()));
    CUDA_CHECK(hipStreamWaitEvent(O.stream, O.ev_in, 0));
    static const bool prof = vm_env("GGML_CUDA_VM_PROF", 0) != 0;
    for (int i = 0; i < P.ncards; i++) {
        const int c = P.ncards == 1 ? P.owner : (P.owner + i) % P.ncards;
        vm_card & D = S.card[c];
        vm_args A;
        A.bar   = D.bar;
        A.prog  = D.prog + (size_t) P.slot*VM_MAXI;
        A.abort = S.abort;
        A.k0    = D.k;
        A.tok0  = S.tok;
        A.n     = P.n[c];
        A.prof  = prof ? D.prof : nullptr;
        D.k    += P.nbar[c];
        ggml_cuda_set_device(c);
        (void) hipGetLastError(); // errors of earlier calls
        vm_main<<<D.ncu, VM_NTH, 0, D.stream>>>(A);
        CUDA_CHECK(hipGetLastError());
    }
    ggml_cuda_set_device(P.owner);
    S.tok += P.hops + 1;
    CUDA_CHECK(hipEventRecord(O.ev_out, O.stream));
    CUDA_CHECK(hipStreamWaitEvent(ctx.stream(), O.ev_out, 0));
}

// ---------------------------------------------------------------- the splits of a token as one program

// waits until at most keep tokens run, the others have written everything
static void vm_finish(size_t keep) {
    vm_state & S = g_vm;
    while (S.run.size() > keep) {
        const vm_flight & F = S.run.front();
        const int64_t t0 = ggml_time_us();
        for (const ggml_backend_cuda_context * ctx : F.cards) {
            for (uint32_t spin = 1; (int32_t) (__atomic_load_n(S.done + 16*ctx->device, __ATOMIC_ACQUIRE) - F.seq) < 0; spin++) {
#if defined(__x86_64__) && !defined(__HIP_DEVICE_COMPILE__)
                __builtin_ia32_pause();
#endif
                if (spin % (1u << 20) == 0 && ggml_time_us() - t0 > 30*1000*1000) {
                    GGML_ABORT("gcn-vm: launch %u does not end on device %d", F.seq, ctx->device);
                }
            }
        }
        if (*S.abort != 0) {
            GGML_ABORT("gcn-vm: exchange %u timed out", *S.abort);
        }
        for (const vm_get & g : F.gets) {
            memcpy(g.dst, F.h + g.off, g.n);
        }
        if (F.chat >= 0 && F.ahead == 0) {
            ggml_cuda_draft_note(F.chat, F.pos, F.launch);
        } else if (F.chat >= 0) {
            S.late.push_back(F);
            if (S.late.size() > VM_FLIGHTS) {
                S.late.pop_front();
            }
        }
        S.run.pop_front();
    }
    S.waiting = !S.wait.empty() || !S.run.empty();
}

static thread_local bool t_aside = false;

void ggml_cuda_vm_aside(bool on) { t_aside = on; }

// the DMA engines read past the caches of the cards, their copies need the real end of the kernels
void ggml_cuda_vm_settle() {
    vm_state & S = g_vm;
    if (!S.open || t_aside) {
        return;
    }
    std::lock_guard<std::recursive_mutex> lock(S.mu);
    for (int c = 0; c < S.ncards; c++) {
        CUDA_CHECK(hipStreamSynchronize(S.card[c].stream));
    }
    S.open = false;
    q4_home();
}

void ggml_cuda_vm_drain() {
    vm_state & S = g_vm;
    std::lock_guard<std::recursive_mutex> lock(S.mu);
    ggml_cuda_vm_flush(nullptr, true);
    int n = 0;
    CUDA_CHECK(hipGetDeviceCount(&n));
    for (int c = 0; c < n; c++) {
        ggml_cuda_set_device(c);
        CUDA_CHECK(hipDeviceSynchronize());
    }
}

// a token ahead that cannot be launched as a whole is dropped, the regular kernels would overwrite the states
static bool vm_refuse() {
    vm_state & S = g_vm;
    if (!S.ahead) {
        return false;
    }
    for (auto & V : S.inputs) {
        V.clear();
    }
    S.wait.clear();
    S.events.clear();
    S.link[0] = S.link[1] = 0;
    S.full    = false;
    S.refused = true;
    S.waiting = !S.run.empty();
    return true;
}

// pinned memory, the cards can write it
static bool vm_direct(void * p, size_t n) {
    for (void * q : { p, (void *) ((uint8_t *) p + n - 1) }) {
        unsigned int type = 0;
        if (hipPointerGetAttribute(&type, HIP_POINTER_ATTRIBUTE_MEMORY_TYPE, (hipDeviceptr_t) q) != hipSuccess || type != hipMemoryTypeHost) {
            (void) hipGetLastError();
            return false;
        }
    }
    return true;
}

// dst: host memory for the logits of a whole token, null: any; false: they are in the tensor
static bool vm_launch_waiting(bool together, void * dst = nullptr) {
    vm_state & S = g_vm;
    static const bool flags = vm_env("GGML_CUDA_VM_FLAGS", 1) != 0;
    if (S.ahead && (S.refused || !together || !flags || S.wait.empty() || !S.wait.back().prog->last || !q4_can_go_ahead(S.wait))) {
        vm_refuse();
        return false;
    }
    const bool ahead = S.ahead;
    S.ahead = false;
    std::vector<vm_wait> W;
    W.swap(S.wait);
    const bool want = S.want, more = S.more;
    S.want = true;
    S.more = false;
    S.full = false;
    const bool q4   = !W.empty() && W[0].prog->q4 != nullptr;
    const bool fast = together && q4 && flags && W.back().prog->last;
    vm_finish(fast && (dst || !want) ? VM_FLIGHTS - 1 : 0);
    if (!together) {
        ggml_cuda_vm_settle();
    }
    S.link[0] = S.link[1] = 0;
    S.run_y   = 0;
    S.quiet   = false;
    if (W.empty()) {
        return false;
    }
    v2_prog * P = nullptr;
    if (together && !q4) {
        std::vector<uint64_t> uids;
        for (const vm_wait & w : W) {
            uids.push_back(w.cgraph->uid);
        }
        vm_chain & H = S.chains[uids.back()];
        if (H.uids != uids) {
            std::vector<vm_part> parts(W.size());
            std::vector<vm_out>  outs;
            for (size_t i = 0; i < W.size(); i++) {
                parts[i].owner = W[i].ctx->device;
                (void) vm_nodes(W[i].cgraph, parts[i].C);
            }
            H.uids = uids;
            H.v2   = v2_compile(parts, outs);
        }
        P = H.v2.get();
    }
    static const bool timing = vm_env("GGML_CUDA_VM_TIME", 0) != 0;
    static int64_t tm[4] = {}, tprev = 0;
    static int     ntm = 0;
    if (P || (together && q4)) {
        const int64_t t0 = timing ? ggml_time_us() : 0;
        if (*S.abort != 0) {
            GGML_ABORT("gcn-vm: exchange %u timed out", *S.abort);
        }
        std::vector<q4_prog *> Q;
        for (const vm_wait & w : W) {
            ggml_cuda_set_device(w.ctx->device);
            CUDA_CHECK(hipStreamSynchronize(w.ctx->stream()));
            Q.push_back(w.prog->q4.get());
        }
        if (P) {
            v2_launch(*P);
        } else {
            q4_how how;
            if (fast) {
                const q4_args & A = Q.back()->A;
                if (want) {
                    S.run_y = A.y;
                    S.run_n = (size_t) A.vrows*4;
                    if (dst == nullptr) {
                        dst = q4_logits_mem(S.run_n);
                    }
                    S.run_h = (const uint8_t *) dst;
                }
                how.yh    = (uint64_t) dst;
                how.flag  = true;
                how.head  = want;
                how.share = !more;
                how.ahead = ahead ? ++S.n_ahead : 0;
                how.tap   = S.chat >= 0;
                how.state = (uint64_t) S.state;
            }
            q4_launch(Q, how);
            for (const vm_wait & w : W) {
                S.inputs[w.ctx->device].clear();
                S.hot[w.ctx->device] = true;
            }
        }
        if (fast) {
            vm_flight F;
            for (const vm_wait & w : W) {
                F.cards.push_back(w.ctx);
            }
            for (const auto & e : S.events) {
                F.events.push_back(e.second);
            }
            F.seq   = S.run_seq;
            F.h     = (const uint8_t *) dst;
            F.ahead = ahead ? S.n_ahead : 0;
            F.chat  = S.chat;
            F.pos   = S.pos;
            F.launch = g_q4.launch - 1;
            S.run.push_back(std::move(F));
            S.events.clear();
            S.waiting = S.open = S.quiet = true;
        }
        if (timing) { // us per token: host before the launch, launch, cards
            const int64_t t1 = ggml_time_us();
            vm_finish();
            for (const vm_wait & w : W) {
                if (!fast) {
                    CUDA_CHECK(hipStreamSynchronize(S.card[w.ctx->device].stream));
                }
            }
            const int64_t t2 = ggml_time_us();
            if (tprev != 0 && t0 - tprev < 20000) {
                tm[0] += t0 - tprev;
                tm[1] += t1 - t0;
                tm[2] += t2 - t1;
                if (++ntm == 100) {
                    fprintf(stderr, "gcn-vm: us per token: host %lld, launch %lld, cards %lld\n", (long long) tm[0]/ntm, (long long) tm[1]/ntm, (long long) tm[2]/ntm);
                    tm[0] = tm[1] = tm[2] = ntm = 0;
                }
            }
            tprev = t2;
        }
        for (const vm_wait & w : W) {
            if (fast) {
                break;
            }
            vm_card & C = S.card[w.ctx->device];
            ggml_cuda_set_device(w.ctx->device);
            CUDA_CHECK(hipEventRecord(C.ev_out, C.stream));
            CUDA_CHECK(hipStreamWaitEvent(w.ctx->stream(), C.ev_out, 0));
        }
    } else {
        for (const vm_wait & w : W) {
            ggml_cuda_set_device(w.ctx->device);
            if (q4) {
                vm_copy_inputs(*w.ctx);
                g_q4.epoch++;
                w.run(w.cgraph);
            } else {
                vm_launch(*w.ctx, *w.prog);
            }
            for (const auto & copy : w.copies) {
                copy();
            }
        }
    }
    for (const auto & e : S.events) {
        ggml_cuda_set_device(e.first->device);
        CUDA_CHECK(hipEventRecord(e.second, e.first->stream()));
    }
    S.events.clear();
    if (S.chains.size() > 256) {
        S.chains.clear();
    }
    ggml_cuda_set_device(W.back().ctx->device);
    return fast;
}

bool ggml_cuda_vm_defer(const ggml_backend_cuda_context & ctx, const ggml_tensor * src, const ggml_tensor * dst, const std::function<void()> & copy) {
    vm_state & S = g_vm;
    static const bool on = vm_env("GGML_CUDA_VM_DEFER", 1) != 0;
    if (!on || !S.hot[ctx.device] || t_aside) {
        return false;
    }
    std::lock_guard<std::recursive_mutex> lock(S.mu);
    std::vector<vm_input> & V = S.inputs[ctx.device];
    V.erase(std::remove_if(V.begin(), V.end(), [&](const vm_input & x) { return x.dst == (uint64_t) dst->data; }), V.end());
    V.push_back({ (uint64_t) dst->data, src, copy });
    return true;
}

void ggml_cuda_vm_flush(const ggml_backend_cuda_context * ctx, bool ahead) {
    vm_state & S = g_vm;
    if (!S.waiting || t_aside) {
        return;
    }
    std::lock_guard<std::recursive_mutex> lock(S.mu);
    if (S.full) {
        vm_launch_waiting(true);
    }
    for (const vm_wait & w : S.wait) {
        if (ctx == nullptr || w.ctx == ctx) {
            const int device = w.ctx->device;
            vm_launch_waiting(false);
            ggml_cuda_set_device(device);
            break;
        }
    }
    size_t n = 0; // up to the last one that is wanted
    for (size_t i = 0; i < S.run.size(); i++) {
        const vm_flight & F = S.run[i];
        if ((ahead || F.ahead == 0) && (ctx == nullptr || std::count(F.cards.begin(), F.cards.end(), ctx) > 0)) {
            n = i + 1;
        }
    }
    if (n > 0) {
        vm_finish(S.run.size() - n);
    }
    if (ctx) {
        ggml_cuda_set_device(ctx->device);
    }
}

// launches what has been collected, the tokens that run go on
static void vm_submit() {
    vm_state & S = g_vm;
    if (S.full || !S.wait.empty()) {
        vm_launch_waiting(S.full);
    }
}

void ggml_cuda_vm_token_hint(bool logits, bool more, bool ahead, int32_t seq, int32_t pos, void * state) {
    std::lock_guard<std::recursive_mutex> lock(g_vm.mu);
    vm_submit(); // the hint is for the next one
    g_vm.want    = logits;
    g_vm.more    = more;
    g_vm.ahead   = ahead;
    g_vm.chat    = seq;
    g_vm.pos     = pos;
    g_vm.state   = state;
    g_vm.refused = false;
}

uint64_t ggml_cuda_vm_token_ahead() {
    std::lock_guard<std::recursive_mutex> lock(g_vm.mu);
    vm_submit();
    const bool ok = !g_vm.ahead && !g_vm.refused;
    g_vm.ahead = g_vm.refused = false;
    return ok ? g_vm.n_ahead : 0;
}

bool ggml_cuda_vm_token_adopt(uint64_t id) {
    std::lock_guard<std::recursive_mutex> lock(g_vm.mu);
    if (!q4_adopt(id)) {
        return false;
    }
    for (vm_flight & F : g_vm.run) {
        F.ahead = F.ahead == id ? 0 : F.ahead;
    }
    for (vm_flight & F : g_vm.late) {
        if (F.ahead == id) {
            ggml_cuda_draft_note(F.chat, F.pos, F.launch);
            F.ahead = 0;
        }
    }
    return true;
}

void ggml_cuda_vm_token_cancel(uint64_t id) {
    std::lock_guard<std::recursive_mutex> lock(g_vm.mu);
    q4_cancel(id);
}

cudaStream_t ggml_cuda_vm_stream(int device) {
    std::lock_guard<std::recursive_mutex> lock(g_vm.mu);
    return vm_init(device) ? g_vm.card[device].stream : nullptr;
}

bool ggml_cuda_vm_token_done() {
    std::lock_guard<std::recursive_mutex> lock(g_vm.mu);
    vm_submit();
    for (const vm_flight & F : g_vm.run) {
        for (const ggml_backend_cuda_context * ctx : F.cards) {
            if (F.ahead == 0 && (int32_t) (__atomic_load_n(g_vm.done + 16*ctx->device, __ATOMIC_ACQUIRE) - F.seq) < 0) {
                return false;
            }
        }
    }
    return true;
}

bool ggml_cuda_vm_token_submit() {
    std::lock_guard<std::recursive_mutex> lock(g_vm.mu);
    vm_submit();
    return g_vm.quiet;
}

bool ggml_cuda_vm_get(const ggml_backend_cuda_context & ctx, const ggml_tensor * t, void * dst, size_t offset, size_t size) {
    vm_state & S = g_vm;
    if ((!S.waiting && S.run_y == 0) || size == 0 || t_aside) {
        return false;
    }
    std::lock_guard<std::recursive_mutex> lock(S.mu);
    const uint64_t p = (uint64_t) t->data + offset;
    if (S.full) {
        const vm_wait & w = S.wait.back();
        const uint64_t  y = w.prog->q4->A.y;
        const size_t    n = (size_t) w.prog->q4->A.vrows*4;
        if (w.ctx != &ctx || p < y || p + size > y + n) {
            return false;
        }
        const bool direct = size == n && vm_direct(dst, n);
        const bool host   = vm_launch_waiting(true, direct ? dst : nullptr);
        ggml_cuda_set_device(ctx.device);
        if (!host || direct) {
            return host;
        }
    }
    if (S.refused) { // nobody will read them
        return true;
    }
    if (S.run_y == 0 || p < S.run_y || p + size > S.run_y + S.run_n) {
        return false;
    }
    if (S.run.empty()) {
        memcpy(dst, S.run_h + (p - S.run_y), size);
    } else {
        S.run.back().gets.push_back({ (size_t) (p - S.run_y), dst, size });
    }
    return true;
}

bool ggml_cuda_vm_token_link(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    vm_state & S = g_vm;
    std::lock_guard<std::recursive_mutex> lock(S.mu);
    const vm_prog * p = S.wait.empty() || S.full ? nullptr : S.wait.back().prog;
    const uint64_t  s = (uint64_t) src->data;
    if (p == nullptr || !ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst) || !((s == p->out && S.link[0] == 0) || (s == p->out2 && S.link[1] == 0))) {
        return false;
    }
    return ggml_cuda_vm_link(src, dst, [=] {
        ggml_backend_synchronize(backend_src);
        ggml_backend_synchronize(backend_dst);
        ggml_backend_tensor_copy(src, dst);
    });
}

bool ggml_cuda_vm_link(const ggml_tensor * src, const ggml_tensor * dst, const std::function<void()> & copy) {
    vm_state & S = g_vm;
    if (!S.waiting || t_aside) {
        return false;
    }
    std::lock_guard<std::recursive_mutex> lock(S.mu);
    const uint64_t s = (uint64_t) src->data;
    const vm_prog * p = S.wait.empty() ? nullptr : S.wait.back().prog;
    const int       k = p == nullptr ? -1 : s == p->out && S.link[0] == 0 ? 0 : s == p->out2 && S.link[1] == 0 ? 1 : -1;
    if (k < 0) {
        ggml_cuda_vm_flush(nullptr);
        return false;
    }
    S.link[k] = (uint64_t) dst->data;
    S.wait.back().copies.push_back(copy);
    return true;
}

bool ggml_cuda_vm_event_record(ggml_backend_cuda_context & ctx, void * event) {
    vm_state & S = g_vm;
    if (!S.waiting || t_aside) {
        return false;
    }
    std::lock_guard<std::recursive_mutex> lock(S.mu);
    for (const vm_wait & w : S.wait) {
        if (w.ctx == &ctx) {
            S.events.push_back({ &ctx, (cudaEvent_t) event });
            return true;
        }
    }
    for (auto F = S.run.rbegin(); F != S.run.rend(); ++F) {
        if (std::count(F->cards.begin(), F->cards.end(), &ctx) > 0) {
            F->events.push_back((cudaEvent_t) event);
            return true;
        }
    }
    return false;
}

void ggml_cuda_vm_event_use(const void * event) {
    vm_state & S = g_vm;
    if (!S.waiting || t_aside) {
        return;
    }
    std::lock_guard<std::recursive_mutex> lock(S.mu);
    bool hit = false;
    for (const vm_flight & F : S.run) {
        hit = hit || std::count(F.events.begin(), F.events.end(), (cudaEvent_t) event) > 0;
    }
    for (const auto & e : S.events) {
        hit = hit || e.second == (cudaEvent_t) event;
    }
    if (hit) {
        ggml_cuda_vm_flush(nullptr);
    }
}

static void vm_print_prof(const vm_prog & P) {
    vm_state & S = g_vm;
    static const char * names[] = { "", "norm", "matvec", "recv3", "recvq", "qkprep", "attn", "attn_out" };
    for (int i = 0; i < P.ncards; i++) {
        const int c = P.ncards == 1 ? P.owner : i;
        std::vector<uint64_t> t(P.n[c] + 1);
        ggml_cuda_set_device(c);
        CUDA_CHECK(hipStreamSynchronize(S.card[c].stream));
        CUDA_CHECK(hipMemcpy(t.data(), S.card[c].prof, 8*t.size(), hipMemcpyDeviceToHost));
        const vm_ins * h = S.card[c].prog_h + (size_t) P.slot*VM_MAXI;
        double sum[8] = {};
        int    cnt[8] = {};
        fprintf(stderr, "vm prof: owner %d card %d, %d ins, %d barriers, total %.1f us\n", P.owner, c, P.n[c], P.nbar[c], (t[P.n[c]] - t[0])/1.8e3);
        for (int j = 0; j < P.n[c]; j++) {
            const double us = (t[j + 1] - t[j])/1.8e3;
            sum[h[j].op] += us;
            cnt[h[j].op]++;
            if (j < 48) {
                fprintf(stderr, "  %-9s%s %7.2f  n %d %d\n", names[h[j].op], h[j].bar ? "|" : " ", us, h[j].n[0], h[j].n[1]);
            }
        }
        for (int k = 1; k < 8; k++) {
            fprintf(stderr, "  sum %-9s %4d %9.1f us\n", names[k], cnt[k], sum[k]);
        }
    }
    ggml_cuda_set_device(P.owner);
}

static std::vector<std::vector<uint8_t>> g_vm_chk;

static std::vector<uint8_t> vm_read(const ggml_tensor * t, uint64_t p) {
    std::vector<uint8_t> b(ggml_nbytes(t));
    CUDA_CHECK(hipMemcpy(b.data(), (const void *) p, b.size(), hipMemcpyDeviceToHost));
    return b;
}

static void vm_save(ggml_backend_cuda_context & ctx, const vm_prog & P) {
    CUDA_CHECK(hipStreamSynchronize(ctx.stream()));
    if (*g_vm.abort != 0) {
        GGML_ABORT("gcn-vm: exchange %u timed out", *g_vm.abort);
    }
    g_vm_chk.clear();
    for (const vm_out & t : P.outs) {
        g_vm_chk.push_back(vm_read(t.t, t.p));
    }
}

static void vm_compare(ggml_backend_cuda_context & ctx, const vm_prog & P, const char * tag) {
    CUDA_CHECK(hipStreamSynchronize(ctx.stream()));
    double worst = 0.0;
    for (size_t j = 0; j < P.outs.size(); j++) {
        const ggml_tensor * t = P.outs[j].t;
        const std::vector<uint8_t> ref = vm_read(t, (uint64_t) t->data);
        double e = 0.0, r = 0.0, m = 0.0;
        size_t mi = 0;
        for (size_t i = 0; i < ref.size()/ggml_type_size(t->type); i++) {
            const double a = vm_val(g_vm_chk[j], t->type, i), b = vm_val(ref, t->type, i);
            e += (a - b)*(a - b);
            r += b*b;
            if (!(std::fabs(a - b) <= m)) {
                m  = std::fabs(a - b);
                mi = i;
            }
        }
        const double rel = std::sqrt(e/std::max(r, 1e-30));
        worst = std::max(worst, rel);
        fprintf(stderr, "vm check: device %d %s%-28s rel %.2e max %.2e at %zu (%g / %g)%s\n", ctx.device, tag, t->name, rel, m, mi,
                vm_val(g_vm_chk[j], t->type, mi), vm_val(ref, t->type, mi), rel < 1e-2 ? "" : "  <-- !");
    }
    fprintf(stderr, "vm check: device %d %sworst %.2e\n", ctx.device, tag, worst);
    g_vm_chk.clear();
}

void ggml_cuda_vm_check(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    if (!g_vm_chk.empty()) {
        vm_compare(ctx, *g_vm.cache.at(cgraph->uid), "");
    }
}

void ggml_cuda_vm_cuts(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, const std::function<void()> & run) {
    static const char * list = getenv("GGML_CUDA_VM_CUT");
    static const int    mode = vm_env("GGML_CUDA_VM", 0);
    if (list == nullptr || mode <= 0 || cgraph->n_nodes < 32) {
        return;
    }
    static std::set<int> done;
    std::lock_guard<std::recursive_mutex> lock(g_vm.mu);
    if (done.count(ctx.device)) {
        return;
    }
    const int n_nodes = cgraph->n_nodes;
    for (const char * c = list; c && *c; c = strchr(c, ',') ? strchr(c, ',') + 1 : nullptr) {
        g_vm_cut = atoi(c);
        auto P = vm_build(ctx, cgraph, mode);
        if (!P) {
            break;
        }
        done.insert(ctx.device);
        vm_launch(ctx, *P);
        vm_save(ctx, *P);
        for (int i = 0; i < n_nodes; i++) {
            if (cgraph->nodes[i] == P->outs.back().t) {
                cgraph->n_nodes = i + 1;
            }
        }
        run();
        cgraph->n_nodes = n_nodes;
        vm_compare(ctx, *P, (std::to_string(g_vm_cut) + " ").c_str());
    }
    g_vm_cut = 0;
}

static vm_prog * vm_find(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int mode) {
    if (cgraph->uid == 0 || cgraph->n_nodes < 32) {
        return nullptr;
    }
    vm_state & S = g_vm;
    auto it = S.cache.find(cgraph->uid);
    if (it == S.cache.end()) {
        auto P = vm_build(ctx, cgraph, mode);
        if (S.cache.size() > 256 && S.wait.empty()) {
            S.cache.clear();
        }
        it = S.cache.emplace(cgraph->uid, std::move(P)).first;
    }
    return it->second.get();
}

bool ggml_cuda_vm_graph_compute(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, const vm_run & run) {
    static const int  mode  = vm_env("GGML_CUDA_VM", 0);     // number of cards, 1: no exchange
    static const bool chain = vm_env("GGML_CUDA_VM_CHAIN", 1) != 0;
    static int        check = vm_env("GGML_CUDA_VM_CHECK", 0);
    if (mode <= 0 || t_aside) {
        return false;
    }
    vm_state & S = g_vm;
    std::lock_guard<std::recursive_mutex> lock(S.mu);
    vm_prog * P = vm_find(ctx, cgraph, mode);
    if (P && (P->v2 || P->q4) && chain && check <= 0) {
        bool busy = false;
        for (const vm_wait & w : S.wait) {
            busy = busy || w.ctx->device == ctx.device;
        }
        if (P->first || busy) {
            vm_submit();
        }
        if (P->first || (!S.wait.empty() && S.link[0] == P->in && S.link[1] == P->in2 && !P->q4 == !S.wait.back().prog->q4)) {
            S.wait.push_back({ &ctx, cgraph, P, run, {} });
            S.waiting = true;
            S.link[0] = S.link[1] = 0;
            if (P->last && P->q4) {
                S.full = true;
            } else if (P->last) {
                vm_launch_waiting(true);
            }
            return true;
        }
    }
    if (vm_refuse()) {
        return true;
    }
    ggml_cuda_vm_flush(nullptr);
    ggml_cuda_vm_settle();
    S.run_y = 0;
    S.quiet = S.more = false;
    S.want  = true;
    vm_copy_inputs(ctx);
    g_q4.epoch++;
    ggml_cuda_set_device(ctx.device);
    if (!P) {
        return false;
    }
    if (P->q4) {
        if (check > 0) {
            check--;
            q4_check(ctx, cgraph, *P->q4, run);
            return true;
        }
        return false;
    }
    vm_launch(ctx, *P);
    static int nprof = vm_env("GGML_CUDA_VM_PROF", 0);
    if (nprof > 0 && !P->v2 && --nprof < 4) {
        vm_print_prof(*P);
    }
    if (check > 0) {
        check--;
        vm_save(ctx, *P);
        return false;
    }
    return true;
}

#else

bool ggml_cuda_vm_graph_compute(ggml_backend_cuda_context &, ggml_cgraph *, const vm_run &) { return false; }
void ggml_cuda_vm_check(ggml_backend_cuda_context &, const ggml_cgraph *) {}
void ggml_cuda_vm_cuts(ggml_backend_cuda_context &, ggml_cgraph *, const std::function<void()> &) {}
void ggml_cuda_vm_wait(int, void *) {}
void ggml_cuda_vm_free_range(const void *, size_t) {}

void ggml_cuda_vm_flush(const ggml_backend_cuda_context *, bool) {}
void ggml_cuda_vm_settle() {}
void ggml_cuda_vm_drain() {}
void ggml_cuda_vm_aside(bool) {}
bool ggml_cuda_vm_get(const ggml_backend_cuda_context &, const ggml_tensor *, void *, size_t, size_t) { return false; }
bool ggml_cuda_vm_defer(const ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const std::function<void()> &) { return false; }
bool ggml_cuda_vm_link(const ggml_tensor *, const ggml_tensor *, const std::function<void()> &) { return false; }
void ggml_cuda_vm_token_hint(bool, bool, bool, int32_t, int32_t, void *) {}
cudaStream_t ggml_cuda_vm_stream(int) { return nullptr; }
void ggml_cuda_vm_moe_set(const ggml_cuda_moe_iface *) {}
bool ggml_cuda_vm_moe_lookup(ggml_backend_cuda_context &, ggml_tensor *) { return false; }
uint64_t ggml_cuda_vm_token_ahead() { return 0; }
bool ggml_cuda_vm_token_adopt(uint64_t) { return false; }
void ggml_cuda_vm_token_cancel(uint64_t) {}
bool ggml_cuda_vm_token_submit() { return false; }
bool ggml_cuda_vm_token_done() { return true; }
bool ggml_cuda_vm_token_link(ggml_backend_t, ggml_backend_t, const ggml_tensor *, ggml_tensor *) { return false; }
bool ggml_cuda_vm_event_record(ggml_backend_cuda_context &, void *) { return false; }
void ggml_cuda_vm_event_use(const void *) {}

#endif
