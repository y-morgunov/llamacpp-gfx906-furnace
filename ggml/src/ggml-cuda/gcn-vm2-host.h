#pragma once

// included by gcn-vm.cu: dataflow version for muse-glimmer 30B on 4 cards

#include "gcn-vm2-build.h"

static constexpr int V2_MAXI = 320; // instructions per program, card and kind of block

struct v2_pack {                 // one matrix of a weight stream
    const uint8_t * src[4];      // repacked Q4_K
    int64_t         smo[4], ddo[4];
    int             end[4];      // rows below end[k] (and not below end[k - 1]) belong to weight k
    int             sub[4];      // their number minus the row of the weight
    int             K, nsp, G, nr, r0, rows;
    uint8_t *       dst;
};

static __global__ void vm2_pack(const v2_pack P) {
    const int rec = blockIdx.x, step = rec/V2_NW, wb = rec % V2_NW;
    for (int i = threadIdx.x; i < (int) (V2_REC/4); i += blockDim.x) {
        const int part = i < 2048 ? 0 : i < 2304 ? 1 : 2;
        const int j = i - (part == 0 ? 0 : part == 1 ? 2048 : 2304), n = part == 0 ? 64 : part == 1 ? 8 : 2;
        const int e = j/n + 32*step, dw = j % n, rb = e/P.G, g = e % P.G, rv = wb*P.nr + rb;
        uint32_t v = 0;
        if (rb < P.nr && rv < P.rows) {
            int r = P.r0 + rv, k = 0;
            while (r >= P.end[k]) {
                k++;
            }
            r -= P.sub[k];
            const uint8_t * s = P.src[k];
            if (part == 0) {
                v = *(const uint32_t *) (s + (size_t) r*P.nsp*16 + g*256 + dw*4);
            } else if (part == 1) {
                const uint16_t * h = (const uint16_t *) (s + P.smo[k] + (size_t) r*P.nsp*2 + g*32 + dw*4);
                v = h[0] | ((uint32_t) h[1] << 16);
            } else {
                v = *(const uint32_t *) (s + P.ddo[k] + (size_t) r*(P.K/256)*4 + g*8 + dw*4);
            }
        }
        ((uint32_t *) (P.dst + (size_t) rec*V2_REC))[i] = v;
    }
}

struct v2_lw { // weight stream of a layer on every card, the norm weights follow
    uint8_t * w[V2_CARDS]    = {};
    uint64_t  n[V2_CARDS][4] = {};
};

struct v2_prog {
    ~v2_prog();
    v2_program P;
    int        slot = -1;                               // place on the cards, from the first launch on
};

static struct v2_state {
    bool        ready = false;
    v2_card_mem M[V2_CARDS];
    v2_host_mem H;
    v2_wins *   wp[V2_CARDS] = {}, * wh[V2_CARDS] = {}; // VM_SLOTS programs, pinned copy
    v2_cins *   cp[V2_CARDS] = {}, * ch[V2_CARDS] = {};
    uint32_t    gen[V2_CARDS] = {}, cnt[V2_CARDS] = {}, tok = 1;
    v2_prog *   slots[VM_SLOTS] = {};
    int         next = 0;
    std::map<const void *, v2_lw> lw;                   // by the first weight
} g_v2;

v2_prog::~v2_prog() {
    if (slot >= 0) {
        g_v2.slots[slot] = nullptr;
    }
}

static void v2_init() {
    v2_state & S = g_v2;
    if (S.ready) {
        return;
    }
    size_t ho = 0;
    auto H = [&](size_t n) { const uint64_t p = (uint64_t) g_vm.host + ho; ho += GGML_PAD(n, 4096); return p; };
    S.H.q = H(V2_SZ_H_Q); S.H.a = H(V2_SZ_ACT_A); S.H.to = H(V2_SZ_H_T); S.H.td = H(V2_SZ_H_T); S.H.h = H(V2_SZ_ACT_H); S.H.x = H(V2_SZ_H_X); S.H.l = H(V2_SZ_H_L);
    GGML_ASSERT(ho <= VM_HOST);
    for (int c = 0; c < V2_CARDS; c++) {
        ggml_cuda_set_device(c);
        size_t so = 0;
        auto A = [&](size_t n) { const uint64_t p = (uint64_t) g_vm.card[c].scratch + so; so += GGML_PAD(n, 256); return p; };
        v2_card_mem & M = S.M[c];
        M.own_q = A(V2_SZ_OWN_Q); M.own_t = A(V2_SZ_OWN_T); M.own_u = A(V2_SZ_OWN_U);
        M.act_x = A(V2_SZ_ACT_X); M.act_a = A(V2_SZ_ACT_A); M.act_h = A(V2_SZ_ACT_H);
        M.qbuf  = A(4096*2); M.acc = A(V2_NW*16*128*4); M.pm = A(V2_NW*16*8); M.red = A(64); M.flags = A(256);
        GGML_ASSERT(so <= VM_SCRATCH/2);
        CUDA_CHECK(hipMemset(g_vm.card[c].scratch, 0, so));
        CUDA_CHECK(hipMalloc((void **) &S.wp[c], sizeof(v2_wins)*V2_MAXI*VM_SLOTS));
        CUDA_CHECK(hipMalloc((void **) &S.cp[c], sizeof(v2_cins)*V2_MAXI*VM_SLOTS));
        CUDA_CHECK(hipHostMalloc((void **) &S.wh[c], sizeof(v2_wins)*V2_MAXI*VM_SLOTS, 0));
        CUDA_CHECK(hipHostMalloc((void **) &S.ch[c], sizeof(v2_cins)*V2_MAXI*VM_SLOTS, 0));
        CUDA_CHECK(hipDeviceSynchronize());
    }
    S.ready = true;
}

struct v2_item {
    v2_mat m;
    std::vector<const ggml_tensor *> t;
};

// weight stream of the items for every card
static const v2_lw * v2_get_stream(int owner, const std::vector<v2_item> & items, const std::vector<const ggml_tensor *> & norms) {
    v2_state & S = g_v2;
    const void * key = items[0].t[0]->data;
    auto it = S.lw.find(key);
    if (it != S.lw.end()) {
        return &it->second;
    }
    static uint8_t * bounce = nullptr;
    static size_t    bsize  = 0;
    v2_lw L;
    for (int c = 0; c < V2_CARDS; c++) {
        const int j = v2_helper(c, owner);
        size_t size = 0;
        for (const v2_item & x : items) {
            size += x.m == V2_M_GATE && j < 0 ? 0 : (size_t) v2_mat_shape(x.m, j).ns*V2_NW*V2_REC;
        }
        const size_t total = size + norms.size()*V2_E*4;
        ggml_cuda_set_device(c);
        size_t mfree = 0, mtotal = 0;
        CUDA_CHECK(hipMemGetInfo(&mfree, &mtotal));
        if (mfree < total + (256u << 20) || hipMalloc((void **) &L.w[c], total) != hipSuccess) {
            GGML_LOG_WARN("%s: no memory for the weight stream on device %d\n", __func__, c);
            for (int d = 0; d < c; d++) {
                CUDA_CHECK(hipFree(L.w[d]));
            }
            ggml_cuda_set_device(owner);
            return nullptr;
        }
        if (total > bsize) {
            if (bounce) {
                CUDA_CHECK(hipHostFree(bounce));
            }
            CUDA_CHECK(hipHostMalloc((void **) &bounce, total, 0));
            bsize = total;
        }
        ggml_cuda_set_device(owner);
        uint8_t * base = c == owner ? L.w[c] : bounce;
        size_t    at   = 0;
        for (const v2_item & x : items) {
            if (x.m == V2_M_GATE && j < 0) {
                continue;
            }
            const v2_shape s = v2_mat_shape(x.m, j);
            v2_pack P = {};
            P.K = s.K; P.nsp = (int) vm_nsp(s.K); P.G = s.G; P.nr = s.nr; P.rows = s.rows;
            P.dst = base + at;
            int sum = 0;
            for (size_t i = 0; i < x.t.size(); i++) {
                const int64_t M = x.t[i]->ne[1];
                P.src[i] = (const uint8_t *) x.t[i]->data;
                P.smo[i] = vm_sm_off(M, s.K);
                P.ddo[i] = vm_dd_off(M, s.K);
                if (x.m == V2_M_QKV || x.m == V2_M_GATE) {
                    P.sub[i] = sum;
                    sum += (int) M;
                } else {
                    const int part = s.rows/(int) x.t.size();
                    P.sub[i] = sum - c*part;
                    sum += part;
                }
                P.end[i] = sum;
            }
            if (x.m == V2_M_QKV || x.m == V2_M_GATE) {
                P.r0 = x.m == V2_M_GATE ? V2_VR1 + j*V2_NW*V2_R_QH : j < 0 ? V2_VR0 : j*V2_NW*V2_R_QH;
            }
            (void) hipGetLastError();
            vm2_pack<<<s.ns*V2_NW, 256, 0, g_vm.card[owner].stream>>>(P);
            CUDA_CHECK(hipGetLastError());
            at += (size_t) s.ns*V2_NW*V2_REC;
        }
        CUDA_CHECK(hipStreamSynchronize(g_vm.card[owner].stream));
        if (c != owner) {
            ggml_cuda_set_device(c);
            CUDA_CHECK(hipMemcpy(L.w[c], bounce, size, hipMemcpyHostToDevice));
        }
        for (size_t i = 0; i < norms.size(); i++) {
            L.n[c][i] = (uint64_t) L.w[c] + size + i*V2_E*4;
            vm_copy((void *) L.n[c][i], c, norms[i]->data, owner, V2_E*4);
        }
        CUDA_CHECK(hipDeviceSynchronize());
    }
    ggml_cuda_set_device(owner);
    return &S.lw.emplace(key, L).first->second;
}

static bool v2_free_range(const uint8_t * b, size_t size) {
    v2_state & S = g_v2;
    bool any = false;
    for (auto it = S.lw.begin(); it != S.lw.end(); ) {
        const uint8_t * p = (const uint8_t *) it->first;
        if (p >= b && p < b + size) {
            for (uint8_t * w : it->second.w) {
                CUDA_CHECK(hipFree(w));
            }
            it  = S.lw.erase(it);
            any = true;
        } else {
            ++it;
        }
    }
    return any;
}

// muse-glimmer, one token, the layers of one split; first, last: ends of a chain of splits that runs as one program
static bool v2_build_glimmer(vm_part & A, v2_build & B, std::vector<vm_out> & outs, bool first, bool last_part) {
    const int   o = A.owner;
    vm_cursor & C = A.C;
    const int cut = g_vm_cut;
    auto dbg = [&](size_t i) { return (uint64_t) g_vm.card[o].scratch + VM_SCRATCH/2 + i*V2_E*4; };
#define V2_REQ(x) do { if (!(x)) { if (vm_debug()) { fprintf(stderr, "gcn-vm2: node %zu: %s\n", C.i, #x); } return false; } } while (0)
    V2_REQ(C.peek() == GGML_OP_RMS_NORM && ggml_nelements(C.v[0]) == V2_E);
    A.in    = (uint64_t) C.v[0]->src[0]->data;
    A.first = C.peek(1) == GGML_OP_RMS_NORM; // embd_norm
    if (first) {
        const float eps = A.first ? vm_pf(C.take(GGML_OP_RMS_NORM), 0) : 0.0f;
        B.begin(o, A.in, !A.first, eps);
    }
    int      il = 0;
    uint64_t dump[V2_CARDS] = {};
    const ggml_tensor * last = nullptr;
    while (C.peek() == GGML_OP_RMS_NORM && C.peek(3) != GGML_OP_SCALE) {
        ggml_tensor * n0 = C.take(GGML_OP_RMS_NORM), * m0 = C.take(GGML_OP_MUL);
        ggml_tensor * q  = C.take(GGML_OP_MUL_MAT), * qn = C.take(GGML_OP_RMS_NORM), * qm = C.take(GGML_OP_MUL), * qp = C.peek() == GGML_OP_ROPE ? C.take(GGML_OP_ROPE) : nullptr;
        ggml_tensor * k  = C.take(GGML_OP_MUL_MAT), * kn = C.take(GGML_OP_RMS_NORM), * km = C.take(GGML_OP_MUL), * kp = C.peek() == GGML_OP_ROPE ? C.take(GGML_OP_ROPE) : nullptr;
        ggml_tensor * v  = C.take(GGML_OP_MUL_MAT);
        ggml_tensor * sk = C.take(GGML_OP_SET_ROWS), * sv = C.take(GGML_OP_SET_ROWS);
        ggml_tensor * fa = C.take(GGML_OP_FLASH_ATTN_EXT);
        ggml_tensor * ga = C.take(GGML_OP_MUL_MAT), * gs = C.take(GGML_OP_UNARY), * gm = C.take(GGML_OP_MUL), * ao = C.take(GGML_OP_MUL_MAT);
        ggml_tensor * n1 = C.take(GGML_OP_RMS_NORM), * m1 = C.take(GGML_OP_MUL);
        V2_REQ(C.ok);
        while (C.peek() == GGML_OP_GET_ROWS) { // output selection, one row
            V2_REQ(C.v[C.i]->ne[1] == 1 && C.v[C.i]->src[0]->ne[1] == 1);
            C.i++;
        }
        ggml_tensor * a1 = C.take(GGML_OP_ADD);
        ggml_tensor * n2 = C.take(GGML_OP_RMS_NORM), * m2 = C.take(GGML_OP_MUL);
        ggml_tensor * fg = C.take(GGML_OP_MUL_MAT), * fu = C.take(GGML_OP_MUL_MAT), * gl = C.take(GGML_OP_GLU), * fd = C.take(GGML_OP_MUL_MAT);
        ggml_tensor * n3 = C.take(GGML_OP_RMS_NORM), * m3 = C.take(GGML_OP_MUL), * a2 = C.take(GGML_OP_ADD);
        V2_REQ(C.ok);

        const int64_t D = qm->ne[0];
        const ggml_tensor * K = fa->src[1], * V = fa->src[2], * msk = fa->src[3];
        auto rows = [](const ggml_tensor * t, int64_t n) { return t->src[0]->ne[1] == n; };
        V2_REQ(D == 128 && qm->ne[1] == 32 && km->ne[1] == 2 && qm->ne[2] == 1 && fa->ne[2] == 1 && !qp == !kp);
        V2_REQ(vm_is_w(q->src[0], V2_E) && vm_is_w(k->src[0], V2_E) && vm_is_w(v->src[0], V2_E) && vm_is_w(ga->src[0], V2_E) && vm_is_w(ao->src[0], 4096));
        V2_REQ(rows(q, 4096) && rows(k, 256) && rows(v, 256) && rows(ga, 4096) && rows(ao, V2_E));
        V2_REQ(vm_is_w(fg->src[0], V2_E) && vm_is_w(fu->src[0], V2_E) && vm_is_w(fd->src[0], V2_F) && rows(fg, V2_F) && rows(fu, V2_F) && rows(fd, V2_E));
        V2_REQ(ggml_get_unary_op(gs) == GGML_UNARY_OP_SIGMOID && ggml_get_glu_op(gl) == GGML_GLU_OP_SWIGLU);
        V2_REQ(K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16 && msk && msk->type == GGML_TYPE_F16 && K->ne[3] == 1 && K->nb[2] == 256 &&
               V->nb[1] == K->nb[1] && V->nb[2] == K->nb[2] && sk->nb[1] == K->nb[1] && sv->nb[1] == K->nb[1] && vm_pf(fa, 1) == 0.0f);
        for (int j = 4; j < GGML_MAX_SRC; j++) {
            V2_REQ(fa->src[j] == nullptr);
        }
        for (const ggml_tensor * r : { qp, kp }) {
            V2_REQ(r == nullptr || (ggml_get_op_params_i32(r, 1) == D && ggml_get_op_params_i32(r, 2) == 0 && vm_pf(r, 7) == 0.0f && vm_pf(r, 8) == 1.0f &&
                   ggml_get_op_params_i32(r, 15) == 0 && r->src[2] == nullptr));
        }
        V2_REQ(fg->src[0] == gl->src[0]->src[0] && fu->src[0] == gl->src[1]->src[0] && vm_pf(kn, 0) == vm_pf(qn, 0));
        V2_REQ(vm_pf(n0, 0) == vm_pf(n2, 0) && vm_pf(n1, 0) == vm_pf(n3, 0));
        for (const ggml_tensor * m : { m0, m1, m2, m3 }) {
            V2_REQ(m->src[1]->type == GGML_TYPE_F32 && ggml_nelements(m->src[1]) == V2_E);
        }

        const v2_lw * W = v2_get_stream(o, { { V2_M_QKV, { q->src[0], k->src[0], v->src[0], ga->src[0] } }, { V2_M_GATE, { q->src[0], k->src[0], v->src[0], ga->src[0] } },
            { V2_M_O, { ao->src[0] } }, { V2_M_UG, { fu->src[0], fg->src[0] } }, { V2_M_D, { fd->src[0] } } }, { m0->src[1], m1->src[1], m2->src[1], m3->src[1] });
        V2_REQ(W != nullptr);

        v2_layer L = {};
        L.owner = o;
        for (int c = 0; c < V2_CARDS; c++) {
            L.w[c] = (uint64_t) W->w[c];
            L.n_attn[c] = W->n[c][0]; L.n_post_attn[c] = W->n[c][1]; L.n_ffn[c] = W->n[c][2]; L.n_post_ffw[c] = W->n[c][3];
        }
        L.n_q = (uint64_t) qm->src[1]->data; L.n_k = (uint64_t) km->src[1]->data;
        L.k = (uint64_t) K->data; L.v = (uint64_t) V->data; L.ks = (uint64_t) sk->data; L.vs = (uint64_t) sv->data;
        L.mask = (uint64_t) msk->data; L.idx = (uint64_t) sk->src[1]->data;
        L.nkv = (uint32_t) K->ne[1]; L.rs = (uint32_t) K->nb[1]; L.hs = (uint32_t) K->nb[2];
        L.rope = qp != nullptr;
        L.eps_norm = vm_pf(n0, 0); L.eps_post = vm_pf(n1, 0); L.eps_qk = vm_pf(qn, 0); L.scale = vm_pf(fa, 0);
        L.dump_mid = cut == 10*il + 4 ? dbg(0) : 0;
        B.layer(L, nullptr);
        last = a2;
        if (cut == 10*il + 4 || cut == 10*il + 7) {
            dump[o] = dbg(1);
            B.norm(nullptr, 0.0f, dump, false);
            outs = { cut == 10*il + 4 ? vm_out { a1, dbg(0) } : vm_out { a2, dbg(1) } };
            return true;
        }
        outs.push_back({ sk, (uint64_t) sk->data });
        outs.push_back({ sv, (uint64_t) sv->data });
        il++;
    }
    V2_REQ(il > 0);
    if (C.i < C.v.size()) { // output head
        ggml_tensor * n = C.take(GGML_OP_RMS_NORM), * m = C.take(GGML_OP_MUL), * h = C.take(GGML_OP_MUL_MAT);
        ggml_tensor * s0 = C.take(GGML_OP_SCALE), * s1 = C.take(GGML_OP_SCALE), * th = C.take(GGML_OP_UNARY), * s2 = C.take(GGML_OP_SCALE);
        V2_REQ(C.ok && C.i == C.v.size() && vm_is_w(h->src[0], V2_E) && h->src[0]->ne[1] == V2_CARDS*V2_NW*V2_R_H && ggml_get_unary_op(th) == GGML_UNARY_OP_TANH);
        V2_REQ(vm_pf(s0, 1) == 0.0f && vm_pf(s1, 1) == 0.0f && vm_pf(s2, 1) == 0.0f);
        const v2_lw * W = v2_get_stream(o, { { V2_M_HEAD, { h->src[0] } } }, { m->src[1] });
        V2_REQ(W != nullptr);
        uint64_t w[V2_CARDS], nw[V2_CARDS];
        for (int c = 0; c < V2_CARDS; c++) {
            w[c]  = (uint64_t) W->w[c];
            nw[c] = W->n[c][0];
        }
        const float f[3] = { vm_pf(s0, 0), vm_pf(s1, 0), vm_pf(s2, 0) };
        B.head(nw, vm_pf(n, 0), w, nullptr, o, (uint64_t) s2->data, f);
        outs.push_back({ s2, (uint64_t) s2->data });
        A.last = true;
    } else {
        A.out = (uint64_t) last->data;
        if (last_part) {
            dump[o] = A.out;
            B.norm(nullptr, 0.0f, dump, false);
            outs.push_back({ last, A.out });
        }
    }
#undef V2_REQ
    return true;
}

static std::unique_ptr<v2_prog> v2_compile(std::vector<vm_part> & parts, std::vector<vm_out> & outs) {
    v2_init();
    v2_state & S = g_v2;
    v2_build B;
    for (int c = 0; c < V2_CARDS; c++) {
        B.M[c] = S.M[c];
    }
    B.H = S.H;
    for (vm_part & A : parts) { // every layer with positions uses the same ones
        for (const ggml_tensor * r : A.C.v) {
            if (r->op == GGML_OP_ROPE) {
                B.rope(A.owner, (uint64_t) r->src[1]->data, powf(vm_pf(r, 5), -2.0f/ggml_get_op_params_i32(r, 1)), vm_pf(r, 6));
                break;
            }
        }
    }
    for (size_t i = 0; i < parts.size(); i++) {
        ggml_cuda_set_device(parts[i].owner);
        if (!v2_build_glimmer(parts[i], B, outs, i == 0, i + 1 == parts.size())) {
            return nullptr;
        }
    }
    for (int c = 0; c < V2_CARDS; c++) {
        if (B.P.w[c].size() >= V2_MAXI || B.P.c[c].size() >= V2_MAXI) {
            return nullptr;
        }
    }
    auto P = std::make_unique<v2_prog>();
    P->P = std::move(B.P);
    return P;
}

static void v2_upload(v2_prog & P) {
    v2_state & S = g_v2;
    P.slot = S.next;
    S.next = (S.next + 1) % VM_SLOTS;
    if (S.slots[P.slot]) {
        S.slots[P.slot]->slot = -1;
    }
    S.slots[P.slot] = &P;
    const size_t at = (size_t) P.slot*V2_MAXI;
    for (int c = 0; c < V2_CARDS; c++) {
        memcpy(S.wh[c] + at, P.P.w[c].data(), sizeof(v2_wins)*P.P.w[c].size());
        memcpy(S.ch[c] + at, P.P.c[c].data(), sizeof(v2_cins)*P.P.c[c].size());
        ggml_cuda_set_device(c);
        CUDA_CHECK(hipMemcpyAsync(S.wp[c] + at, S.wh[c] + at, sizeof(v2_wins)*P.P.w[c].size(), hipMemcpyHostToDevice, g_vm.card[c].stream));
        CUDA_CHECK(hipMemcpyAsync(S.cp[c] + at, S.ch[c] + at, sizeof(v2_cins)*P.P.c[c].size(), hipMemcpyHostToDevice, g_vm.card[c].stream));
    }
    for (int c = 0; c < V2_CARDS; c++) {
        CUDA_CHECK(hipStreamSynchronize(g_vm.card[c].stream));
    }
}

static void v2_launch(v2_prog & P) {
    v2_state & S = g_v2;
    if (P.slot < 0) {
        v2_upload(P);
    }
    static const int cards[V2_CARDS] = { 0, 1, 2, 3 };
    vm_gang(cards, V2_CARDS, V2_NC + V2_NW, [&](int c, const vm_gate & gate) {
        v2_args A;
        A.wprog = S.wp[c] + (size_t) P.slot*V2_MAXI;
        A.cprog = S.cp[c] + (size_t) P.slot*V2_MAXI;
        A.flags = (uint32_t *) S.M[c].flags;
        A.abort = g_vm.abort;
        A.prof  = nullptr;
        A.gate  = gate;
        A.gen0  = S.gen[c];
        A.cnt0  = S.cnt[c];
        A.tok0  = S.tok;
        A.nw    = (int32_t) P.P.w[c].size();
        A.nc    = (int32_t) P.P.c[c].size();
        vm2_main<<<V2_NC + V2_NW, VM_NTH, 0, g_vm.card[c].stream>>>(A);
    });
    for (int c = 0; c < V2_CARDS; c++) {
        S.gen[c] += P.P.gen[c];
        S.cnt[c] += P.P.cnt[c];
    }
    S.tok += P.P.tok;
}
