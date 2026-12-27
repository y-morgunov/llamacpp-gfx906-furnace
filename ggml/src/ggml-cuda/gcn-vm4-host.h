#pragma once

// included by gcn-vm.cu: qwen4exp 35B-A3B, every card runs the layers of its split with one kernel, all are launched at once

#include "gcn-vm5-kernel.cuh"

#include "ggml-impl.h"

static constexpr int    Q4_MAXL = 24;             // layers per split
static constexpr size_t Q4_HOST = 2048*16;        // residual on its way to the next card, 4 values per chunk
static constexpr int    Q4_DESC = Q4_MAXL + 2 + (int) ((Q4_MAXL*sizeof(f5_layer) + sizeof(q4_layer) - 1)/sizeof(q4_layer)); // descriptors of a program: layers, inputs, n-gram layer, layers of vm5

// host memory of a token in flight: the residuals, then the embedding, the n-gram embedding and the input of the output matrix, 8 KB each,
// then the changes of the two pool arrays. The vectors of vm5 have 2560 values
static constexpr size_t Q4_FLIGHT = 1u << 20, Q4_H_EMB = 512u << 10, Q4_H_PLE = Q4_H_EMB + 16384, Q4_H_X = Q4_H_EMB + 32768;
static constexpr size_t Q4_H_POOL = Q4_H_EMB + 65536, Q4_POOL = 128u << 10;
static_assert(F5_E*16*VM_MAXC <= Q4_H_EMB && F5_E*4 <= 16384 && Q4_H_POOL + 2*Q4_POOL <= Q4_FLIGHT && Q4_FLIGHT*VM_FLIGHTS <= VM_HOST);
static_assert(sizeof(q4_inputs) <= sizeof(q4_layer) && sizeof(q4_ple) <= sizeof(q4_layer));

struct q4_mem { // part of a tensor that the program changes
    const ggml_tensor * t;
    uint64_t            p;
    size_t              size;
    ggml_type           type;
    bool                state; // the regular kernels start from the old value
    bool                rep = false; // row of the pooled key, written only by a token that completes a pool
};

struct q4_prog {
    ~q4_prog();
    std::vector<q4_layer> D;
    std::vector<f5_layer> F;                      // vm5 instead
    int       hid = 2048;                         // width of the model
    q4_inputs I    = {};
    struct { uint64_t pos, cell, vcell, icell, s_copy, tail, nidx, nrep, npos, vis; } T = {}; // token inputs on the card: i32[4], 3 x i64, i32, i32[3], i32[4], i64, i32[4], i32[2]
    q4_ple    ple  = {};
    q4_args   A    = {};
    int       card = 0;
    int       slot = -1;                          // place on the card, from the first launch on
    uint64_t  epoch = 0;                          // the pool arrays of the card are up to date if it is the current one
    uint64_t  skip = 0;                           // input that says nothing for one token
    uint64_t  rs = 0, rs_size = 0;                // buffer with the states of the card
    int       cell = -1;                          // the states of the token go to this row
    int       il0  = 0;                           // number of the first layer
    std::vector<const ggml_tensor *> half;        // residual after every half of a layer
    std::vector<q4_mem>              mem;
};

struct q4_head { // rows [r[i], r[i + 1]) of the output matrix on the cards of a launch, the last one has the tensor itself
    int       n = 0;
    int       card[VM_MAXC]  = {};
    int       r[VM_MAXC + 1] = {};
    uint8_t * w[VM_MAXC]     = {};
};

struct q4_table { // pool array of a graph as its cards last got it, host memory
    uint8_t * h    = nullptr;
    size_t    size = 0;
    uint64_t  used = 0;
    bool      busy = false;                       // the last launches read it directly
};

struct q4_how { // kind of a launch
    uint64_t yh    = 0;                           // host memory for the logits, 0: the tensor
    bool     flag  = false;                       // the cards report the end of launch g_vm.run_seq
    bool     head  = true;                        // the logits are needed
    bool     share = true;                        // all cards compute them
    uint64_t ahead = 0;                           // number of a token that may be taken back
    bool     tap   = false;                       // features for the drafter
    uint64_t state = 0;                           // host memory for the last residual
    bool     in_place = false;                    // the states stay where they are
};

// States of the sequences. A token writes them to the next one of Q4_COPIES buffers with the same layout, the first one is that of the graph.
// The old ones stay for the case that a token ahead is taken back, and stores that miss the L2 cache go to the memory at once instead of
// getting in the way of the weights later
static constexpr int Q4_COPIES = VM_FLIGHTS;
struct q4_states {
    uint64_t  base = 0, size = 0;
    uint8_t * copy[Q4_COPIES] = {};
    std::map<int, std::vector<q4_mem>> rows;      // by cell
};

static struct q4_state {
    uint8_t *  x[VM_MAXC]     = {};               // exchange areas
    q4_layer * d[VM_MAXC]     = {}, * h[VM_MAXC] = {};
    uint64_t * prof[VM_MAXC]  = {};
    q4_prog *  slots[VM_MAXC][VM_SLOTS] = {};
    int        next[VM_MAXC]  = {};
    uint32_t   tok = 8;
    uint64_t   epoch  = 1;                        // changes with every graph of the regular kernels
    uint64_t   launch = 0;                        // number of launches
    std::map<const void *, q4_table> tables;      // by the input tensor
    std::map<uint64_t, q4_head> heads;            // by the output matrix
    q4_states  st[VM_MAXC];
    std::map<int, int> loc;                       // buffer with the states of a cell, none: 0
    std::deque<std::pair<uint64_t, int>> ahead;   // tokens that may be taken back: number, cell
    uint8_t *  yh      = nullptr;                 // logits, host memory
    size_t     yh_size = 0;
} g_q4;

q4_prog::~q4_prog() {
    if (slot >= 0) {
        g_q4.slots[card][slot] = nullptr;
    }
}

static bool q4_is_w(const ggml_tensor * t, int64_t K, int64_t M, int64_t n) {
    return t->type == GGML_TYPE_Q8_0 && t->buffer && ggml_backend_buft_is_cuda_repack(t->buffer->buft) &&
        t->ne[0] == K && t->ne[1] == M && t->ne[2] == n && t->ne[3] == 1;
}

static constexpr int Q4_U = 1 << 16; // unary ops

static void q4_init_card(int card) {
    for (int c = 0; c < VM_MAXC && g_q4.x[card] == nullptr; c++) {
        if (c != card) {
            continue;
        }
        ggml_cuda_set_device(card);
        CUDA_CHECK(hipMalloc((void **) &g_q4.x[card], F5_X_SIZE));
        CUDA_CHECK(hipMemset(g_q4.x[card], 0, F5_X_SIZE));
        CUDA_CHECK(hipMalloc((void **) &g_q4.d[card], sizeof(q4_layer)*Q4_DESC*VM_SLOTS));
#ifdef Q4_PROF
        CUDA_CHECK(hipMalloc((void **) &g_q4.prof[card], 8*8*Q4_NB*Q4_MARKS*(Q4_MAXL + 1)));
#endif
        CUDA_CHECK(hipHostMalloc((void **) &g_q4.h[card], sizeof(q4_layer)*Q4_DESC*VM_SLOTS, 0));
        CUDA_CHECK(hipDeviceSynchronize());
    }
}

// the layers of a split, one token
static std::unique_ptr<q4_prog> q4_build(int card, vm_cursor & C, vm_prog & V) {
    auto P = std::make_unique<q4_prog>();
    P->card = card;
    bool ok = true;
#define Q4_REQ(x) do { if (!(x)) { if (vm_debug()) { fprintf(stderr, "gcn-vm4: node %zu (%s): %s\n", C.i, C.i < C.v.size() ? C.v[C.i]->name : "-", #x); } return nullptr; } } while (0)
    auto take = [&](std::initializer_list<int> ops) {
        std::vector<ggml_tensor *> r;
        for (int op : ops) {
            ggml_tensor * t = C.take(op & Q4_U ? GGML_OP_UNARY : (ggml_op) op);
            if (t && (op & Q4_U) && ggml_get_unary_op(t) != (ggml_unary_op) (op & 0xFFFF)) {
                C.ok = false;
            }
            r.push_back(t);
        }
        return r;
    };
    auto need = [&](bool x, const ggml_tensor * t) {
        if (!x && ok && vm_debug()) {
            fprintf(stderr, "gcn-vm4: unexpected %s (%s, %s, %lld x %lld x %lld)\n", t->name, ggml_op_desc(t), ggml_type_name(t->type), (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2]);
        }
        ok = ok && x;
        return (uint64_t) t->data;
    };
    auto W = [&](const ggml_tensor * t, int64_t K, int64_t M, int64_t n = 1) { return need(q4_is_w(t, K, M, n), t); };
    auto F = [&](const ggml_tensor * t, ggml_type type, int64_t n) { return need(t->type == type && ggml_nelements(t) == n && ggml_is_contiguous(t), t); };
    auto same = [&](uint64_t & a, const ggml_tensor * t) { a = need(a == 0 || a == (uint64_t) t->data, t); };
    auto state = [&](const ggml_tensor * t) { // all of them are in one buffer
        const ggml_backend_buffer_t b = t->view_src ? t->view_src->buffer : t->buffer;
        const uint64_t p = (uint64_t) ggml_backend_buffer_get_base(b);
        need(P->rs == 0 || P->rs == p, t);
        P->rs      = p;
        P->rs_size = ggml_backend_buffer_get_size(b);
    };
    auto rope = [&](const ggml_tensor * r) {
        const int32_t * s = (const int32_t *) r->op_params + 11;
        need(ggml_get_op_params_i32(r, 1) == 64 && ggml_get_op_params_i32(r, 2) == GGML_ROPE_TYPE_IMROPE && vm_pf(r, 6) == 1.0f && vm_pf(r, 7) == 0.0f &&
             vm_pf(r, 8) == 1.0f && s[0] == 11 && s[1] == 11 && s[2] == 10 && s[3] == 0 && ggml_get_op_params_i32(r, 15) == 0 && r->src[2] == nullptr, r);
        P->I.theta = powf(vm_pf(r, 5), -2.0f/64);
        return r->src[1];
    };
    constexpr int SILU = Q4_U | GGML_UNARY_OP_SILU, SIGM = Q4_U | GGML_UNARY_OP_SIGMOID;
    constexpr ggml_type F32 = GGML_TYPE_F32;

    uint64_t xd = 0; // residual
    V.first = C.peek() == GGML_OP_REPEAT;
    if (V.first) {
        const auto n = take({ GGML_OP_REPEAT });
        P->A.in   = F(n[0]->src[0], F32, 2048);
        P->A.embd = 1;
        xd = (uint64_t) n[0]->data;
    }
    float eps = 0.0f;
    bool  ple = false;
    for (int il = 0; ; il++) {
        Q4_REQ(il < Q4_MAXL);
        q4_layer L = {};
        if (ple) { // the first part of the n-gram layer is in front of the shared expert of the previous layer
            const auto n = take({ GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL, GGML_OP_SUM_ROWS, GGML_OP_SCALE, Q4_U | GGML_UNARY_OP_SGN, Q4_U | GGML_UNARY_OP_ABS,
                GGML_OP_CLAMP, GGML_OP_SQRT, GGML_OP_MUL, SIGM, GGML_OP_MUL, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_IM2COL,
                GGML_OP_MUL_MAT, GGML_OP_CONT, SILU, GGML_OP_ADD, GGML_OP_ADD });
            Q4_REQ(C.ok);
            P->ple.nq   = F(n[1]->src[1], F32, 8192);
            P->ple.nc   = F(n[13]->src[1], F32, 8192);
            P->ple.pd   = (uint64_t) n[15]->data;
            P->ple.conv = F(n[17]->src[0], GGML_TYPE_F16, 4*8192);
            P->mem.push_back({ n[15], P->ple.pd, 8192*36, F32, true });
            state(n[15]);
            Q4_REQ(ok && fabsf(vm_pf(n[4], 0)*sqrtf(2048.0f) - 1.0f) < 1e-6f && ggml_get_op_params_i32(n[16], 4) == 3 && vm_pf(n[7], 0) == 1e-6f &&
                   ggml_nelements(n[15]) == 9*8192 && (uint64_t) n[21]->src[0]->data == xd);
            L.kind |= Q4_K_PLE;
            xd  = (uint64_t) n[21]->data;
            ple = false;
        }
        for (int h = 0; h < 2; h++) {
            {
                if (il > 0 || h > 0 || V.first) {
                    const auto n = take({ GGML_OP_RMS_NORM });
                    Q4_REQ(C.ok && (uint64_t) n[0]->src[0]->data == xd && (eps == 0.0f || eps == vm_pf(n[0], 0)));
                    eps = vm_pf(n[0], 0);
                }
                const auto n = take({ GGML_OP_MUL, GGML_OP_MUL_MAT, GGML_OP_SCALE, SILU, GGML_OP_MUL_MAT, GGML_OP_DSV4_HC_PRE });
                Q4_REQ(C.ok);
                if (il == 0 && h == 0 && !V.first) {
                    V.in2 = (uint64_t) n[0]->src[0]->data;
                }
                L.hc[h].norm = F(n[0]->src[1], F32, 8192);
                L.hc[h].down = W(n[1]->src[0], 8192, 260);
                L.hc[h].up   = W(n[4]->src[0], 256, 8192);
                Q4_REQ(ok && vm_pf(n[2], 0) == 0.25f && vm_pf(n[2], 1) == 0.0f && vm_pf(n[5], 0) == 0.25f);
            }
            if (h == 0 && C.peek() == GGML_OP_GET_ROWS) { // linear attention
                const auto n = take({ GGML_OP_GET_ROWS, GGML_OP_MUL_MAT, GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_SSM_CONV, SILU, GGML_OP_GET_ROWS, GGML_OP_RMS_NORM, GGML_OP_SCALE,
                    GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_MUL_MAT, GGML_OP_ADD, Q4_U | GGML_UNARY_OP_SOFTPLUS, GGML_OP_MUL, SIGM, GGML_OP_GATED_DELTA_NET, GGML_OP_CPY,
                    GGML_OP_RMS_NORM, GGML_OP_MUL, SIGM, GGML_OP_MUL, GGML_OP_MUL_MAT });
                Q4_REQ(C.ok);
                L.rs    = (uint64_t) n[0]->src[0]->data;
                L.rd    = (uint64_t) n[3]->data;
                L.ss    = (uint64_t) n[6]->src[0]->data;
                L.sd    = (uint64_t) n[17]->data;
                L.qkvz  = W(n[1]->src[0], 2048, 12288);
                L.conv  = F(n[4]->src[1], F32, 4*8192);
                L.ab    = W(n[11]->src[0], 2048, 64);
                L.dt    = F(n[12]->src[1], F32, 32);
                L.a     = F(n[14]->src[1], F32, 32);
                L.onorm = F(n[19]->src[1], F32, 128);
                L.out   = W(n[22]->src[0], 4096, 2048);
                L.eps_l2 = vm_pf(n[7], 0);
                L.l2     = vm_pf(n[8], 0);
                same(P->T.s_copy, n[0]->src[1]);
                same(P->T.s_copy, n[6]->src[1]);
                Q4_REQ(ok && ggml_nelements(n[0]) == 24576 && ggml_nelements(n[3]) == 24576 && ggml_nelements(n[6]) == 524288 && ggml_nelements(n[17]) == 524288);
                Q4_REQ(n[0]->src[0]->nb[1] == 24576*4 && n[6]->src[0]->nb[1] == 524288*4 && ggml_get_op_params_i32(n[16], 0) == 1);
                eps = eps == 0.0f ? vm_pf(n[18], 0) : eps;
                Q4_REQ(vm_pf(n[9], 0) == L.eps_l2 && vm_pf(n[10], 0) == L.l2 && vm_pf(n[18], 0) == eps);
                P->mem.push_back({ n[3],  L.rd, 24576*4,  F32, true });
                P->mem.push_back({ n[17], L.sd, 524288*4, F32, true });
                for (const ggml_tensor * t : { n[0]->src[0], n[3], n[6]->src[0], n[17] }) {
                    state(t);
                }
                const int cell = (int) ((L.sd - L.ss)/(524288*4));
                need(P->cell < 0 || P->cell == cell, n[17]);
                P->cell = cell;
            } else if (h == 0) { // full attention over the best pools of 4 cells
                const auto n = take({ GGML_OP_MUL_MAT, GGML_OP_SET_ROWS, GGML_OP_GET_ROWS, GGML_OP_CONT, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_SCALE,
                    GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_SET_ROWS });
                Q4_REQ(C.ok);
                const auto q = take({ GGML_OP_MUL_MAT, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE,
                    GGML_OP_SET_ROWS, GGML_OP_SET_ROWS });
                Q4_REQ(C.ok);
                const auto s = take({ GGML_OP_FILL, GGML_OP_MUL_MAT, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_GET_ROWS, GGML_OP_FILL, GGML_OP_LIGHTNING_INDEXER, GGML_OP_TOP_K,
                    GGML_OP_TOP_K_MASK, GGML_OP_FLASH_ATTN_EXT, GGML_OP_CONT, SIGM, GGML_OP_MUL, GGML_OP_MUL_MAT });
                Q4_REQ(C.ok);
                const ggml_tensor * fa = s[10], * K = fa->src[1], * Vv = fa->src[2];
                L.kind |= Q4_K_ATTN;
                L.ik  = F(n[0]->src[0],  GGML_TYPE_BF16, 2048*128);
                L.ikn = F(n[9]->src[1], F32, 128);
                L.wq  = W(q[0]->src[0],  2048, 8192);
                L.qn  = F(q[2]->src[1],  F32, 256);
                L.wv  = W(q[4]->src[0],  2048, 512);
                L.wk  = W(q[5]->src[0],  2048, 512);
                L.kn  = F(q[7]->src[1],  F32, 256);
                L.iq  = F(s[1]->src[0],  GGML_TYPE_BF16, 2048*512);
                L.iqn = F(s[3]->src[1],  F32, 128);
                L.out = W(s[14]->src[0], 4096, 2048);
                L.kc  = (uint64_t) q[9]->data;
                L.vc  = (uint64_t) q[10]->data;
                L.ic  = (uint64_t) n[1]->data;
                L.pk  = (uint64_t) n[11]->data;
                same(P->T.icell, n[1]->src[1]);
                same(P->T.nidx,  n[2]->src[1]);
                same(P->T.npos,  rope(n[10]));
                same(P->T.nrep,  n[11]->src[1]);
                same(P->T.pos,   rope(q[3]));
                same(P->T.pos,   rope(q[8]));
                same(P->T.cell,  q[9]->src[1]);
                same(P->T.vcell, q[10]->src[1]);
                same(P->T.pos,   rope(s[4]));
                same(P->I.pcell, s[5]->src[1]);
                same(P->T.vis,   s[7]->src[3]);
                same(P->I.pidx,  s[9]->src[3]);
                same(P->T.tail,  s[9]->src[4]);
                P->I.npool = (int32_t) s[5]->src[1]->ne[0];
                P->I.ntop  = (int32_t) s[8]->ne[0];
                P->I.nkv   = (int32_t) K->ne[1];
                Q4_REQ(ok);
                Q4_REQ(n[2]->ne[1] == 4 && n[2]->type == F32 && vm_pf(n[7], 0) == 0.25f && n[1]->nb[1] == 256 && n[1]->type == GGML_TYPE_F16);
                Q4_REQ(n[11]->nb[1] == 256 && n[11]->type == GGML_TYPE_F16 && s[5]->src[0]->data == n[11]->data && s[5]->src[0]->nb[1] == 256);
                Q4_REQ(q[9]->nb[1] == 1024 && q[10]->nb[1] == 1024 && q[9]->type == GGML_TYPE_F16 && q[10]->type == GGML_TYPE_F16);
                Q4_REQ((uint64_t) K->data == L.kc && (uint64_t) Vv->data == L.vc && K->nb[1] == 1024 && Vv->nb[1] == 1024 && K->nb[2] == 512 && Vv->nb[2] == 512);
                Q4_REQ(K->ne[2] == 2 && fa->src[0]->ne[2] == 16 && fa->src[0]->ne[1] == 1 && vm_pf(fa, 0) == 0.0625f && vm_pf(fa, 1) == 0.0f);
                Q4_REQ(s[9]->src[3]->ne[0] == 4 && s[9]->src[3]->ne[1] == P->I.npool && s[9]->src[4]->ne[0] == 3 && s[7]->src[3]->type == GGML_TYPE_I32);
                Q4_REQ(P->I.npool <= Q4_NB*Q4_MAXP && P->I.ntop <= 512 && P->I.ntop <= P->I.npool);
                eps = eps == 0.0f ? vm_pf(n[8], 0) : eps;
                for (const ggml_tensor * r : { n[8], q[1], q[6], s[2] }) {
                    Q4_REQ(vm_pf(r, 0) == eps);
                }
                P->mem.push_back({ q[9],  L.kc, 1024, GGML_TYPE_F16, false });
                P->mem.push_back({ q[10], L.vc, 1024, GGML_TYPE_F16, false });
                P->mem.push_back({ n[1],  L.ic, 256,  GGML_TYPE_F16, false });
                P->mem.push_back({ n[11], L.pk, 256,  GGML_TYPE_F16, false, true });
            } else { // experts
                const auto n = take({ GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_ARGSORT, GGML_OP_GET_ROWS, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID,
                    GGML_OP_GLU, GGML_OP_MUL_MAT_ID, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD });
                Q4_REQ(C.ok);
                if (C.peek() == GGML_OP_GET_ROWS) {
                    const auto p = take({ GGML_OP_GET_ROWS, GGML_OP_MUL_MAT, GGML_OP_REPEAT, GGML_OP_MUL_MAT, GGML_OP_RMS_NORM, GGML_OP_MUL });
                    Q4_REQ(C.ok && P->ple.key == 0);
                    P->ple.ps    = (uint64_t) p[0]->src[0]->data;
                    state(p[0]->src[0]);
                    P->ple.value = W(p[1]->src[0], 2048, 2048);
                    P->ple.emb   = F(p[1]->src[1], F32, 2048);
                    P->ple.key   = W(p[3]->src[0], 2048, 8192);
                    P->ple.nk    = F(p[5]->src[1], F32, 8192);
                    same(P->T.s_copy, p[0]->src[1]);
                    Q4_REQ(ok && p[1]->src[1]->data == p[3]->src[1]->data && ggml_nelements(p[0]) == 9*8192 && p[0]->src[0]->nb[1] == 8192*36 && vm_pf(p[4], 0) == eps);
                    ple = true;
                }
                const auto s = take({ GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, SIGM, GGML_OP_MUL, GGML_OP_ADD });
                Q4_REQ(C.ok);
                L.router = F(n[0]->src[0], F32, 2048*256);
                need(il > 0 || sscanf(n[0]->src[0]->name, "blk.%d.", &P->il0) == 1, n[0]->src[0]);
                L.gex    = W(n[7]->src[0],  2048, 512, 256);
                L.uex    = W(n[8]->src[0],  2048, 512, 256);
                L.dex    = W(n[10]->src[0], 512, 2048, 256);
                L.gsh    = W(s[0]->src[0],  2048, 512);
                L.ush    = W(s[1]->src[0],  2048, 512);
                L.dsh    = W(s[3]->src[0],  512, 2048);
                L.shgate = F(s[4]->src[0], F32, 2048);
                Q4_REQ(ok && n[7]->ne[1] == 8 && ggml_get_glu_op(n[9]) == GGML_GLU_OP_SWIGLU && ggml_get_glu_op(s[2]) == GGML_GLU_OP_SWIGLU && vm_pf(n[1], 0) == 1.0f && vm_pf(n[1], 1) == 0.0f);
                // the first operand is the gate
                Q4_REQ(n[9]->src[0] == n[7] && n[9]->src[1] == n[8] && s[2]->src[0] == s[0] && s[2]->src[1] == s[1] && ggml_get_op_params_i32(n[9], 1) == 0 && ggml_get_op_params_i32(s[2], 1) == 0);
            }
            const bool head = il == 0 && h == 0 && !V.first; // the residual comes from the previous split
            if (C.peek() == GGML_OP_GET_ROWS) { // output selection, one row
                const auto n = take({ GGML_OP_GET_ROWS, GGML_OP_GET_ROWS, GGML_OP_GET_ROWS });
                Q4_REQ(C.ok && ggml_nrows(n[0]) == 1 && ggml_nelements(n[1]) == 8192 && ggml_nelements(n[2]) == 4);
                P->skip = (uint64_t) n[0]->src[1]->data;
                if (head) {
                    P->A.in = V.in = xd = (uint64_t) n[1]->src[0]->data;
                }
                Q4_REQ((uint64_t) n[1]->src[0]->data == xd);
                xd = (uint64_t) n[1]->data;
            }
            const auto n = take({ SIGM, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST });
            Q4_REQ(C.ok && vm_pf(n[1], 0) == 2.0f && vm_pf(n[1], 1) == 0.0f);
            if (head && xd == 0) {
                P->A.in = V.in = xd = (uint64_t) n[2]->src[1]->data;
            }
            Q4_REQ((uint64_t) n[2]->src[1]->data == xd);
            xd = (uint64_t) n[2]->data;
            P->half.push_back(n[2]);
        }
        L.eps = eps;
        P->D.push_back(L);
        if (C.i + 1 == C.v.size() && C.peek() == GGML_OP_RMS_NORM) { // goes to the next split together with the residual
            V.out  = xd;
            V.out2 = (uint64_t) C.v[C.i]->data;
            break;
        }
        if (C.peek() == GGML_OP_RMS_NORM && C.peek(1) == GGML_OP_MUL && C.peek(2) == GGML_OP_MUL_MAT && C.v[C.i + 2]->src[0]->ne[1] == 256) { // output head
            const auto n = take({ GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL_MAT, GGML_OP_SCALE, SILU, GGML_OP_MUL_MAT, SIGM, GGML_OP_MUL, GGML_OP_CONT, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD,
                GGML_OP_SCALE, GGML_OP_MUL_MAT });
            Q4_REQ(C.ok && C.i == C.v.size());
            P->A.hd.norm = F(n[1]->src[1], F32, 8192);
            P->A.hd.down = W(n[2]->src[0], 8192, 256);
            P->A.hd.up   = W(n[5]->src[0], 256, 8192);
            P->A.wout    = W(n[13]->src[0], 2048, n[13]->src[0]->ne[1]);
            P->A.vrows   = P->A.r1 = (int32_t) n[13]->src[0]->ne[1];
            P->A.y       = (uint64_t) n[13]->data;
            P->A.out     = xd;
            Q4_REQ(ok && vm_pf(n[0], 0) == eps && vm_pf(n[3], 0) == 0.25f && vm_pf(n[12], 0) == 0.25f && ggml_nrows(n[13]) == 1);
            P->mem.push_back({ n[13], P->A.y, (size_t) P->A.vrows*4, F32, false });
            V.last = true;
            break;
        }
        Q4_REQ(C.i < C.v.size());
    }
#undef Q4_REQ
    P->A.nl = (int32_t) P->D.size();
    q4_init_card(card);
    return P;
}

static void q4_upload(q4_prog & P) {
    q4_state & S = g_q4;
    const int c = P.card;
    if (P.slot < 0) {
        P.slot    = S.next[c];
        S.next[c] = (S.next[c] + 1) % VM_SLOTS;
        if (S.slots[c][P.slot]) {
            S.slots[c][P.slot]->slot = -1;
        }
        S.slots[c][P.slot] = &P;
    }
    const size_t nl = P.A.nl;
    q4_layer * h = S.h[c] + (size_t) P.slot*Q4_DESC, * d = S.d[c] + (size_t) P.slot*Q4_DESC;
    for (size_t i = 0; i < P.D.size(); i++) {
        h[i]     = P.D[i];
        h[i].ple = (uint64_t) (d + nl + 1);
    }
    f5_layer * f = (f5_layer *) (h + nl + 2);
    for (size_t i = 0; i < P.F.size(); i++) {
        f[i]     = P.F[i];
        f[i].ple = (uint64_t) (d + nl + 1);
    }
    memcpy((void *) (h + nl), &P.I, sizeof(P.I));
    memcpy((void *) (h + nl + 1), &P.ple, sizeof(P.ple));
    ggml_cuda_set_device(c);
    CUDA_CHECK(hipMemcpyAsync(d, h, sizeof(q4_layer)*(nl + 2) + sizeof(f5_layer)*P.F.size(), hipMemcpyHostToDevice, g_vm.card[c].stream));
    CUDA_CHECK(hipStreamSynchronize(g_vm.card[c].stream));
}

static uint8_t * q4_logits_mem(size_t n) {
    q4_state & S = g_q4;
    if (S.yh_size < n) {
        if (S.yh) {
            CUDA_CHECK(hipHostFree(S.yh));
        }
        CUDA_CHECK(hipHostMalloc((void **) &S.yh, n, hipHostMallocCoherent | hipHostMallocMapped));
        S.yh_size = n;
    }
    return S.yh;
}

static void q4_free_head(q4_head & H) {
    for (uint8_t *& w : H.w) {
        if (w) {
            CUDA_CHECK(hipFree(w));
        }
        w = nullptr;
    }
}

static bool q4_free_range(const uint8_t * b, size_t size) {
    bool any = false;
    for (int c = 0; c < VM_MAXC; c++) {
        q4_states & D = g_q4.st[c];
        const uint8_t * p = (const uint8_t *) D.base;
        if (p && p >= b && p < b + size) {
            for (uint8_t * m : D.copy) {
                CUDA_CHECK(hipFree(m));
            }
            D = {};
            g_q4.loc.clear();
            g_q4.ahead.clear();
        }
    }
    for (auto it = g_q4.heads.begin(); it != g_q4.heads.end(); ) {
        const uint8_t * p = (const uint8_t *) it->first;
        if (p >= b && p < b + size) {
            q4_free_head(it->second);
            it  = g_q4.heads.erase(it);
            any = true;
        } else {
            ++it;
        }
    }
    return any;
}

// the cards share the output matrix if there is memory for it
static const q4_head & q4_get_head(const std::vector<q4_prog *> & P) {
    static const bool split = vm_env("GGML_CUDA_VM_HEAD", 1) != 0;
    const q4_args & A = P.back()->A;
    q4_head & H = g_q4.heads[A.wout];
    const int n = (int) P.size(), owner = P.back()->card;
    bool same = H.n == n;
    for (int i = 0; i < n; i++) {
        same = same && H.card[i] == P[i]->card;
    }
    if (same) {
        return H;
    }
    q4_free_head(H);
    H   = {};
    H.n = n;
    const int64_t M = A.vrows;
    const size_t  bn = 65*32, bs = 65*2; // bytes per row, see q4_row: values, then the scales of all rows
    bool ok = split;
    for (int i = 0; i < n; i++) {
        H.card[i] = P[i]->card;
        H.r[i]    = (int) (M*i/n) & ~63;
    }
    H.r[n] = (int) M;
    for (int i = 0; i + 1 < n && ok; i++) {
        const int     c = H.card[i];
        const int64_t a = H.r[i], m = H.r[i + 1] - a;
        const size_t  size = m*(bn + bs);
        size_t mfree = 0, mtotal = 0;
        ggml_cuda_set_device(c);
        CUDA_CHECK(hipMemGetInfo(&mfree, &mtotal));
        if (mfree < size + (256u << 20) || hipMalloc((void **) &H.w[i], size) != hipSuccess) {
            GGML_LOG_WARN("%s: no memory for a part of the output matrix on device %d\n", __func__, c);
            H.w[i] = nullptr;
            ok = false;
            break;
        }
        const uint8_t * src = (const uint8_t *) A.wout;
        vm_copy(H.w[i],        c, src + a*bn,        owner, m*bn);
        vm_copy(H.w[i] + m*bn, c, src + M*bn + a*bs, owner, m*bs);
        ggml_cuda_set_device(c);
        CUDA_CHECK(hipDeviceSynchronize());
    }
    if (!ok) {
        q4_free_head(H);
        std::fill(H.r, H.r + n, 0);
    }
    return H;
}

// memory for the copies of the states
static bool q4_make_copies(const std::vector<q4_prog *> & P) {
    static bool failed = false;
    for (const q4_prog * p : P) {
        if (failed || p == nullptr || p->cell < 0 || p->cell != P[0]->cell) {
            return false;
        }
        q4_states & D = g_q4.st[p->card];
        if (D.base != p->rs || D.size != p->rs_size) {
            GGML_ASSERT(D.base == 0);
            D.base = p->rs;
            D.size = p->rs_size;
            ggml_cuda_set_device(p->card);
            for (int k = 1; k < Q4_COPIES; k++) {
                if (hipMalloc((void **) &D.copy[k], D.size) != hipSuccess) {
                    (void) hipGetLastError();
                    GGML_LOG_WARN("%s: no memory for copies of the states on device %d\n", __func__, p->card);
                    failed = true;
                    return false;
                }
            }
        }
        std::vector<q4_mem> & R = D.rows[p->cell];
        if (R.empty()) {
            std::copy_if(p->mem.begin(), p->mem.end(), std::back_inserter(R), [&](const q4_mem & m) { return m.p >= D.base && m.p < D.base + D.size; });
        }
    }
    return true;
}

static bool q4_can_go_ahead(const std::vector<vm_wait> & W) {
    const auto & A = g_q4.ahead;
    if (W[0].prog->q4 && std::count_if(A.begin(), A.end(), [&](const std::pair<uint64_t, int> & a) { return a.second == W[0].prog->q4->cell; }) >= Q4_COPIES - 1) {
        return false;
    }
    std::vector<q4_prog *> P;
    for (const vm_wait & w : W) {
        P.push_back(w.prog->q4.get());
    }
    return q4_make_copies(P);
}

static bool f5_stop(uint32_t run);
static void f5_clear();

static bool q4_adopt(uint64_t id) {
    auto & V = g_q4.ahead;
    const auto it = std::find_if(V.begin(), V.end(), [&](const std::pair<uint64_t, int> & a) { return a.first == id; });
    if (it == V.end()) {
        return false;
    }
    V.erase(it);
    return true;
}

static void q4_cancel(uint64_t id) {
    auto & V = g_q4.ahead;
    const auto it = std::find_if(V.begin(), V.end(), [&](const std::pair<uint64_t, int> & a) { return a.first == id; });
    if (it == V.end()) {
        return;
    }
    const int cell = it->second;
    bool f5 = false;
    for (auto i = it; i != V.end(); ) {
        if (i->second == cell) {
            int & k = g_q4.loc[cell];
            k = (k + Q4_COPIES - 1) % Q4_COPIES;
            for (const vm_flight & F : g_vm.run) {
                f5 = (F.ahead == i->first && f5_stop(F.seq)) || f5;
            }
            vm_stop(i->first);
            i = V.erase(i);
        } else {
            ++i;
        }
    }
    if (f5) {
        f5_clear();
    }
}

// The regular kernels and copies need the states where the graph has them. The cards are idle.
// Tokens ahead are taken back, whoever asks does not know of them
static void q4_home() {
    q4_state & S = g_q4;
    while (!S.ahead.empty()) {
        q4_cancel(S.ahead.front().first);
    }
    bool any = false;
    for (const auto & l : S.loc) {
        for (int c = 0; c < VM_MAXC && l.second != 0; c++) {
            const q4_states & D = S.st[c];
            const auto rows = D.rows.find(l.first);
            if (D.base == 0 || rows == D.rows.end()) {
                continue;
            }
            ggml_cuda_set_device(c);
            for (const q4_mem & m : rows->second) {
                CUDA_CHECK(hipMemcpyDtoDAsync((hipDeviceptr_t) m.p, (hipDeviceptr_t) (D.copy[l.second] + (m.p - D.base)), m.size, g_vm.card[c].stream));
            }
            any = true;
        }
    }
    S.loc.clear();
    for (int c = 0; c < g_vm.ncards && any; c++) {
        CUDA_CHECK(hipStreamSynchronize(g_vm.card[c].stream));
    }
}

// the tokens in flight are done with the arrays
static void q4_wait_tables() {
    vm_finish();
    for (int c = 0; c < g_vm.ncards; c++) {
        CUDA_CHECK(hipStreamSynchronize(g_vm.card[c].stream));
    }
    for (auto & t : g_q4.tables) {
        t.second.busy = false;
    }
}

static void q4_free_tables(const uint8_t * b, size_t size) {
    for (auto it = g_q4.tables.begin(); it != g_q4.tables.end(); ) {
        const uint8_t * p = (const uint8_t *) it->first;
        if (p >= b && p - b < (ptrdiff_t) size) {
            CUDA_CHECK(hipHostFree(it->second.h));
            it = g_q4.tables.erase(it);
        } else {
            ++it;
        }
    }
}

// fresh: the contents are not those of the cards
static q4_table & q4_get_table(const void * key, size_t size, bool & fresh) {
    q4_state & S = g_q4;
    q4_table & T = S.tables[key];
    T.used = S.launch;
    fresh  = T.size < size;
    if (fresh || T.busy) {
        q4_wait_tables();
    }
    if (!fresh) {
        return T;
    }
    if (T.h) {
        CUDA_CHECK(hipHostFree(T.h));
    }
    T.size = GGML_PAD(size + size/4, 65536);
    CUDA_CHECK(hipHostMalloc((void **) &T.h, T.size, hipHostMallocCoherent | hipHostMallocMapped));
    memset(T.h, 0, T.size);
    while (S.tables.size() > 16) { // graphs that are gone
        auto old = S.tables.begin();
        for (auto it = S.tables.begin(); it != S.tables.end(); ++it) {
            old = it->second.used < old->second.used ? it : old;
        }
        CUDA_CHECK(hipHostFree(old->second.h));
        S.tables.erase(old);
        S.epoch++;
    }
    return T;
}

// range [a, b) in which n bytes differ, in chunks of 16
static void q4_range(const uint8_t * x, const uint8_t * y, size_t n, size_t & a, size_t & b) {
    constexpr size_t B = 1024;
    for (a = 0; a + B <= n && memcmp(x + a, y + a, B) == 0; a += B) {}
    for (; a < n && memcmp(x + a, y + a, 16) == 0; a += 16) {}
    for (b = n; b >= a + B && memcmp(x + b - B, y + b - B, B) == 0; b -= B) {}
    for (; b > a && memcmp(x + b - 16, y + b - 16, 16) == 0; b -= 16) {}
}

// inputs of the token: the small ones go with the arguments, the embedding and changes of the pool arrays through host memory
static void q4_feed(const std::vector<q4_prog *> & P, std::vector<f5_args> & A, uint8_t * host) {
    q4_state & S = g_q4;
    const ggml_tensor * done[2] = {};
    q4_table * tab[2] = {};
    bool   fresh[2] = {};
    size_t from[2] = {}, to[2] = {};
    for (size_t i = 0; i < P.size(); i++) {
        q4_prog & p = *P[i];
        auto get = [&](uint64_t src, void * dst, size_t n) {
            if (src == 0) {
                return;
            }
            if (const ggml_tensor * t = vm_deferred(p.card, src)) {
                memcpy(dst, t->data, n);
            } else {
                ggml_cuda_set_device(p.card);
                CUDA_CHECK(hipMemcpy(dst, (const void *) src, n, hipMemcpyDeviceToHost));
            }
        };
        auto get64 = [&](uint64_t src, int32_t & dst) {
            int64_t x = 0;
            get(src, &x, 8);
            dst = (int32_t) x;
        };
        q4_tok & K = A[i].tk;
        get(p.T.pos,    K.pos,  16);
        get(p.T.npos,   K.npos, 16);
        get(p.T.nidx,   K.nidx, 16);
        get(p.T.tail,   K.tail, 12);
        get(p.T.vis,    K.vis,  8);
        get(p.T.s_copy, &K.s_copy, 4);
        get64(p.T.cell,  K.cell);
        int32_t vcell = 0;
        get64(p.T.vcell, vcell);
        GGML_ASSERT(vcell == K.cell);
        get64(p.T.icell, K.icell);
        get64(p.T.nrep,  K.nrep);
        if (p.A.embd) {
            if (const ggml_tensor * t = vm_deferred(p.card, p.A.in)) {
                memcpy(host + Q4_H_EMB, t->data, p.hid*4);
                A[i].in = (uint64_t) (host + Q4_H_EMB);
            }
        }
        if (p.ple.emb) {
            if (const ggml_tensor * t = vm_deferred(p.card, p.ple.emb)) {
                memcpy(host + Q4_H_PLE, t->data, p.hid*4);
                A[i].up[3] = { (uint64_t) (host + Q4_H_PLE), p.ple.emb, p.hid/4 };
            }
        }
        const uint64_t dst[2] = { p.I.pcell, p.I.pidx };
        const size_t   len[2] = { (size_t) p.I.npool*4, (size_t) p.I.npool*16 };
        bool all = p.I.pcell != 0;
        for (int k = 0; k < 2 && p.I.pcell; k++) {
            const ggml_tensor * t = vm_deferred(p.card, dst[k]);
            if (t == nullptr) { // the regular copy
                all = false;
                continue;
            }
            if (done[k] != t) {
                GGML_ASSERT(done[k] == nullptr && ggml_nbytes(t) == len[k] && len[k] % 16 == 0);
                tab[k] = &q4_get_table(t->data, len[k], fresh[k]);
                q4_range((const uint8_t *) t->data, tab[k]->h, len[k], from[k], to[k]);
                memcpy(tab[k]->h + from[k], (const uint8_t *) t->data + from[k], to[k] - from[k]);
                if (to[k] - from[k] <= Q4_POOL) {
                    memcpy(host + Q4_H_POOL + k*Q4_POOL, tab[k]->h + from[k], to[k] - from[k]);
                }
                done[k] = t;
            }
            const bool   keep = p.epoch == S.epoch && !fresh[k]; // no other graph has written there
            const size_t a = keep ? from[k] : 0, b = keep ? to[k] : len[k];
            const bool   own  = keep && b - a <= Q4_POOL;
            tab[k]->busy |= !own;
            A[i].up[k] = { (uint64_t) (own ? host + Q4_H_POOL + k*Q4_POOL : tab[k]->h + a), dst[k] + a, (int64_t) (b - a)/16 };
        }
        p.epoch = all ? S.epoch : 0;
        if (p.skip) {
            (void) vm_deferred(p.card, p.skip);
        }
        for (const vm_input & x : g_vm.inputs[p.card]) { // inputs the program does not take
            if (!x.used) {
                static bool told = false;
                if (!told) {
                    GGML_LOG_WARN("gcn-vm: input %s is copied to the card\n", x.src->name);
                    told = true;
                }
                ggml_cuda_set_device(p.card);
                x.copy();
            }
        }
    }
    S.launch++;
}

static void f5_feed(const std::vector<q4_prog *> & P, std::vector<f5_args> & T, uint64_t launch, uint32_t tok);
static struct { uint32_t seq, run; uint32_t stop; bool dirty; } f5_ring[VM_FLIGHTS]; // the last vm5 launch of a place

// the splits of a token; the residual goes from card to card through host memory
static void q4_launch(const std::vector<q4_prog *> & P, const q4_how & how = {}) {
    q4_state & S = g_q4;
    static const bool prof = vm_env("GGML_CUDA_VM_PROF", 0) != 0;
    uint32_t need = 0;
    for (size_t i = 0; i < P.size(); i++) {
        need = std::max(need, (uint32_t) (2*P[i]->A.nl + 2)*Q4_OPS);
        if (P[i]->slot < 0) {
            q4_upload(*P[i]);
        }
    }
    if (S.tok + need > 0xFF00) { // tokens have 16 bits: no chunk may be left from the previous round
        vm_finish();
        for (int c = 0; c < g_vm.ncards; c++) {
            if (S.x[c]) {
                ggml_cuda_set_device(c);
                CUDA_CHECK(hipStreamSynchronize(g_vm.card[c].stream));
                CUDA_CHECK(hipMemsetAsync(S.x[c], 0, F5_X_SIZE, g_vm.card[c].stream));
                CUDA_CHECK(hipStreamSynchronize(g_vm.card[c].stream));
            }
        }
        for (int f = 0; f < VM_FLIGHTS; f++) {
            memset(g_vm.host + f*Q4_FLIGHT, 0, Q4_H_EMB);
            memset(g_vm.host + f*Q4_FLIGHT + Q4_H_X, 0, 8192);
        }
        S.tok = 8;
    }
    std::vector<f5_args> T(P.size());
    for (size_t i = 0; i < P.size(); i++) {
        (q4_args &) T[i] = P[i]->A;
    }
    const bool   vm5 = !P[0]->F.empty();
    const size_t hop = P[0]->hid*16;
    const int place = (int) (S.launch % VM_FLIGHTS);
    uint8_t * const host = g_vm.host + place*Q4_FLIGHT;
    uint8_t * const row = how.tap ? ggml_cuda_draft_row(S.launch) : nullptr;
    if (vm5) {
        f5_feed(P, T, S.launch, S.tok);
    }
    q4_feed(P, T, host);
    const int n = (int) P.size();
    for (size_t k = 0; row && k < ggml_cuda_draft_layers().size(); k++) {
        for (int i = 0; i < n; i++) {
            const int il = ggml_cuda_draft_layers()[k] - P[i]->il0;
            if (il >= 0 && il < P[i]->A.nl) {
                T[i].tap   = T[i].tapm ? T[i].tap : (uint64_t) (row + k*8192);
                T[i].tapm |= 1u << il;
            }
        }
    }
    if (!how.head) {
        T[n - 1].hd = {};
    } else if (how.yh) {
        static const q4_head none;
        const q4_head & H = vm5 ? none : q4_get_head(P);
        const bool share = how.share && H.r[n - 1] > 0;
        for (int i = 0; i < n; i++) {
            q4_args & A = T[i];
            const int rows = H.r[i + 1] - H.r[i];
            if (share && i + 1 < n && rows > 0) {
                A.wout  = (uint64_t) H.w[i];
                A.vrows = A.r1 = rows;
                A.yo    = H.r[i];
            } else if (share && i + 1 == n) {
                A.r0 = H.r[i];
            }
            A.hx = share ? (uint64_t) (host + Q4_H_X) : 0;
            A.yh = how.yh;
        }
    }
    if (P[0]->cell >= 0) { // where the states are
        const int  cs = T[0].tk.s_copy, cd = P[0]->cell;
        const auto ls = S.loc.find(cs);
        const int  from = ls == S.loc.end() ? 0 : ls->second;
        const int  to   = cs != cd || how.in_place ? 0 : how.ahead || q4_make_copies(P) ? (from + 1) % Q4_COPIES : from;
        GGML_ASSERT(how.ahead == 0 || cs == cd);
        GGML_ASSERT(!how.in_place || from == 0);
        for (int i = 0; i < n; i++) {
            const q4_states & D = S.st[P[i]->card];
            T[i].ds = from ? (uint64_t) D.copy[from] - D.base : 0;
            T[i].dd = to   ? (uint64_t) D.copy[to]   - D.base : 0;
        }
        if (from != 0 || to != 0) {
            S.loc[cd] = to;
        }
        if (how.ahead) {
            S.ahead.push_back({ how.ahead, cd });
        }
    }
    if (how.flag) {
        g_vm.run_seq++;
        for (int i = 0; i < n; i++) {
            vm_card & C = g_vm.card[P[i]->card];
            T[i].fin      = C.gate + 32;
            T[i].done     = g_vm.done + 16*P[i]->card;
            T[i].fin_last = C.fin += Q4_NB*Q4_NT/64;
            T[i].run      = g_vm.run_seq;
        }
        if (vm5) {
            f5_ring[place].run = g_vm.run_seq;
        }
    }
    for (int i = 0; i < n; i++) { // every card starts as soon as it is done with the token before
        const q4_prog & p = *P[i];
        q4_args & A = T[i];
        A.L     = S.d[p.card] + (size_t) p.slot*Q4_DESC;
        A.x     = (uint64_t) S.x[p.card];
        A.hin   = i > 0 ? (uint64_t) (host + hop*(i - 1)) : 0;
        A.hout  = i + 1 < n ? (uint64_t) (host + hop*i) : how.state;
        A.abort = g_vm.abort;
        A.stop  = g_vm.card[p.card].stop + (how.flag ? A.run % VM_STOPS : VM_STOPS);
        A.prof  = prof ? S.prof[p.card] : nullptr;
        A.gate  = {};
        A.tok0  = S.tok;
        A.xt    = S.tok + need - 1;
        ggml_cuda_set_device(p.card);
        (void) hipGetLastError(); // errors of earlier calls
        if (vm5) {
            vm5_main<<<Q4_NB, Q4_NT, 0, g_vm.card[p.card].stream>>>(T[i]);
        } else {
            vm4_main<<<Q4_NB, Q4_NT, 0, g_vm.card[p.card].stream>>>(A);
        }
        CUDA_CHECK(hipGetLastError());
    }
    S.tok += need;
}

// ---------------------------------------------------------------- comparison with the regular kernels

static double q4_diff(int device, const char * tag, const char * name, const std::vector<uint8_t> & a, const std::vector<uint8_t> & b, ggml_type type) {
    double e = 0.0, r = 0.0, m = 0.0;
    size_t mi = 0;
    for (size_t i = 0; i < a.size()/ggml_type_size(type); i++) {
        const double x = vm_val(a, type, i), y = vm_val(b, type, i);
        e += (x - y)*(x - y);
        r += y*y;
        if (!(std::fabs(x - y) <= m)) {
            m  = std::fabs(x - y);
            mi = i;
        }
    }
    const double rel = std::sqrt(e/std::max(r, 1e-30));
    fprintf(stderr, "vm check: device %d %-9s %-28s rel %.2e max %.2e at %zu (%g / %g)%s\n", device, tag, name, rel, m, mi, vm_val(a, type, mi), vm_val(b, type, mi), rel < 1e-2 ? "" : "  <-- !");
    return rel;
}

static ggml_cgraph q4_part(const ggml_cgraph * g, int i0, int i1) {
    ggml_cgraph r = *g;
    r.nodes  += i0;
    r.n_nodes = i1 - i0;
    r.uid     = 0;
    return r;
}

// runs the split with the program, then with the regular kernels, and compares the residual after every half of a layer
static void q4_check(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, q4_prog & P, const vm_run & run) {
    CUDA_CHECK(hipStreamSynchronize(ctx.stream()));
    auto read = [&](uint64_t p, size_t n) {
        std::vector<uint8_t> b(n);
        CUDA_CHECK(hipMemcpy(b.data(), (const void *) p, n, hipMemcpyDeviceToHost));
        return b;
    };
    const size_t nh = P.half.size(), rb = P.hid*16; // bytes of the residual
    auto set_dump = [&](size_t i, uint64_t p) { (P.F.empty() ? P.D[i/2].hc[i & 1].dump : P.F[i/2].hc[i & 1].dump) = p; };
    uint8_t * dump = nullptr;
    CUDA_CHECK(hipMalloc((void **) &dump, nh*rb + rb));
    int64_t cell = 0, rep = 0;
    if (P.T.cell) {
        CUDA_CHECK(hipMemcpy(&cell, (const void *) P.T.cell, 8, hipMemcpyDeviceToHost));
        CUDA_CHECK(hipMemcpy(&rep,  (const void *) P.T.nrep, 8, hipMemcpyDeviceToHost));
    }
    auto place = [&](const q4_mem & m) { return m.p + (m.type == GGML_TYPE_F16 ? (uint64_t) (m.rep ? rep : cell)*m.size : 0); };
    std::vector<std::vector<uint8_t>> old, got, res;
    for (const q4_mem & m : P.mem) {
        old.push_back(m.state ? read(place(m), m.size) : std::vector<uint8_t>());
    }
    for (size_t i = 0; i < nh; i++) {
        set_dump(i, (uint64_t) (dump + i*rb));
    }
    const uint64_t out = P.A.out;
    P.A.out = (uint64_t) (dump + (nh - 1)*rb);
    q4_upload(P);
    const int64_t t0 = ggml_time_us();
    q4_how how;
    how.in_place = true;
    q4_launch({ &P }, how);
    ggml_cuda_set_device(ctx.device);
    CUDA_CHECK(hipStreamSynchronize(g_vm.card[ctx.device].stream));
    fprintf(stderr, "vm check: device %d %d layers in %lld us%s\n", ctx.device, P.A.nl, (long long) (ggml_time_us() - t0), *g_vm.abort ? " ABORTED" : "");
    if (*g_vm.abort != 0) {
        fprintf(stderr, "gcn-vm4: exchange %x timed out\n", *g_vm.abort);
        *g_vm.abort = 0;
    }
    for (size_t i = 0; i < nh; i++) {
        res.push_back(read((uint64_t) (dump + i*rb), rb));
        set_dump(i, 0);
    }
    P.A.out = out;
    for (size_t i = 0; i < P.mem.size(); i++) {
        const q4_mem & m = P.mem[i];
        got.push_back(read(place(m), m.size));
        if (m.state) {
            CUDA_CHECK(hipMemcpy((void *) place(m), old[i].data(), m.size, hipMemcpyHostToDevice));
        }
    }
    CUDA_CHECK(hipDeviceSynchronize());
    q4_upload(P);
    ggml_cuda_set_device(ctx.device);
    int at = 0;
    for (size_t i = 0; i < nh; i++) {
        int e = at;
        while (cgraph->nodes[e] != P.half[i]) {
            e++;
        }
        ggml_cgraph part = q4_part(cgraph, at, e + 1);
        run(&part);
        CUDA_CHECK(hipStreamSynchronize(ctx.stream()));
        const std::vector<uint8_t> ref = read((uint64_t) P.half[i]->data, rb);
        q4_diff(ctx.device, "residual", P.half[i]->name, res[i], ref, GGML_TYPE_F32);
        at = e + 1;
    }
    ggml_cgraph part = q4_part(cgraph, at, cgraph->n_nodes);
    run(&part);
    CUDA_CHECK(hipStreamSynchronize(ctx.stream()));
    for (size_t i = 0; i < P.mem.size(); i++) {
        const q4_mem & m = P.mem[i];
        q4_diff(ctx.device, m.state ? "state" : "memory", m.t->name, got[i], read(place(m), m.size), m.type);
    }
    CUDA_CHECK(hipFree(dump));
}
