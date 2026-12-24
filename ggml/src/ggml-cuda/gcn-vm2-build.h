#pragma once

// builds the per-card programs of gcn-vm2-kernel.cuh; no ggml types here so that the standalone tests can use it

#include "gcn-vm2-kernel.cuh"

#include <cstdint>
#include <algorithm>
#include <vector>

#define V2_CARDS 4

struct v2_card_mem { // device addresses of one card
    uint64_t own_q, own_t, own_u, act_x, act_a, act_h, qbuf, acc, pm, red, flags;
};
struct v2_host_mem { // the same address on every card
    uint64_t q, a, to, td, h, x, l;
};

static constexpr size_t V2_SZ_OWN_Q = V2_NW*64;
static constexpr size_t V2_SZ_OWN_T = V2_NW*5*16;
static constexpr size_t V2_SZ_OWN_U = V2_NW*((V2_R_UG + 2)/3)*16;
static constexpr size_t V2_SZ_ACT_X = V2_E/32*48;
static constexpr size_t V2_SZ_ACT_A = 4096/32*48;
static constexpr size_t V2_SZ_ACT_H = V2_F/32*48;
static constexpr size_t V2_SZ_H_Q   = 7*V2_NW*64;
static constexpr size_t V2_SZ_H_T   = V2_CARDS*V2_ROWS_STRIDE;
static constexpr size_t V2_SZ_H_X   = V2_CARDS*((V2_EQ + 2)/3)*16;
static constexpr size_t V2_SZ_H_L   = V2_CARDS*V2_NW*((V2_R_H + 2)/3)*16;

enum v2_mat { V2_M_QKV = 0, V2_M_GATE, V2_M_O, V2_M_UG, V2_M_D, V2_M_HEAD };

struct v2_shape {
    int G, K, nr, ns, rows;
};

// j: number of the helper, -1 for the owner of the layer
static inline v2_shape v2_mat_shape(v2_mat m, int j) {
    auto mk = [](int G, int nr, int rows) { return v2_shape { G, G*512, nr, (nr*G + 31)/32, rows }; };
    switch (m) {
        case V2_M_QKV:  return j < 0 ? mk(13, V2_R_QO, V2_NW*V2_R_QO) : mk(13, V2_R_QH, V2_NW*V2_R_QH);
        case V2_M_GATE: return mk(13, V2_R_QH, j < 2 ? V2_NW*V2_R_QH : 8704 - V2_VR1 - 2*V2_NW*V2_R_QH);
        case V2_M_O:    return mk(8,  V2_R_T, V2_EQ);
        case V2_M_UG:   return mk(13, V2_R_UG, 2*V2_FC);
        case V2_M_D:    return mk(39, V2_R_T, V2_EQ);
        default:        return mk(13, V2_R_H, V2_NW*V2_R_H);
    }
}

static inline int v2_helper(int me, int owner) { return me == owner ? -1 : (me - owner + V2_CARDS - 1) % V2_CARDS; }

static inline int v2_layer_steps(int me, int owner) {
    const int j = v2_helper(me, owner);
    int n = v2_mat_shape(V2_M_QKV, j).ns + v2_mat_shape(V2_M_O, j).ns + v2_mat_shape(V2_M_UG, j).ns + v2_mat_shape(V2_M_D, j).ns;
    return j < 0 ? n : n + v2_mat_shape(V2_M_GATE, j).ns;
}

struct v2_layer { // what a layer needs besides its matrices
    int      owner;
    uint64_t w[V2_CARDS];                                            // weight stream of the layer, V2_NW*V2_REC bytes per step
    uint64_t n_attn[V2_CARDS], n_post_attn[V2_CARDS], n_ffn[V2_CARDS], n_post_ffw[V2_CARDS];
    uint64_t n_q, n_k;                                               // on the owner
    uint64_t k, v, ks, vs, mask, idx;                                // cache as attention sees it, as it is written
    uint32_t nkv, rs, hs;
    bool     rope;
    float    eps_norm, eps_post, eps_qk, scale;
    uint64_t dump_mid, dump_out;                                     // residual copies on the owner, 0: none
};

struct v2_program {
    std::vector<v2_wins> w[V2_CARDS];
    std::vector<v2_cins> c[V2_CARDS];
    uint32_t gen[V2_CARDS] = {}, cnt[V2_CARDS] = {}, tok = 0;
};

struct v2_build {
    v2_program  P;
    v2_card_mem M[V2_CARDS];
    v2_host_mem H;
    // the added vector that the next norm has to pick up
    uint32_t    prev_tok = 0;
    uint64_t    prev_host = 0, prev_w[V2_CARDS] = {};
    float       prev_eps = 0.0f;
    bool        input = false, raw = false;
    int         input_card = 0;
    uint64_t    input_ptr = 0;

    v2_cins & ci(int c, uint32_t op, uint32_t tok, bool publish) {
        P.c[c].push_back({});
        v2_cins & I = P.c[c].back();
        I.op  = op;
        I.tok = tok;
        I.me  = c;
        I.gen = publish ? ++P.gen[c] : 0;
        return I;
    }
    uint32_t atok = 0; // token of the activation that the next matrices use
    v2_wins & mv(int c, v2_mat m, int j, uint64_t & w, uint32_t gen, uint64_t act, uint32_t tail, uint32_t tok) {
        const v2_shape s = v2_mat_shape(m, j);
        P.w[c].push_back({});
        v2_wins & I = P.w[c].back();
        I.op = V2_W_MV; I.tail = tail; I.gen = gen; I.tok = tok; I.atok = atok;
        I.ns = s.ns; I.G = s.G; I.K = s.K; I.nr = s.nr; I.rows = s.rows;
        I.w     = w;
        I.act   = act;
        I.f[0]  = 1.0f;
        w += (uint64_t) s.ns*V2_NW*V2_REC;
        return I;
    }

    // x of card c starts the program: the embedding (normalized) or the output of the previous layer (raw)
    void begin(int card, uint64_t x, bool is_raw, float eps) {
        input = true; raw = is_raw; input_card = card; input_ptr = x; prev_eps = eps;
        prev_tok = ++P.tok;
    }
    void norm(const uint64_t * w, float eps, const uint64_t * dump, bool act) {
        for (int c = 0; c < V2_CARDS; c++) {
            v2_cins & I = ci(c, V2_C_NORM, prev_tok, act);
            I.f[0] = prev_eps;
            I.f[1] = eps;
            I.p[0] = M[c].own_t;
            I.p[1] = prev_host;
            I.p[2] = input ? 0 : prev_w[c];
            I.p[3] = act ? w[c] : 0;
            I.p[4] = act ? M[c].act_x : 0;
            I.p[5] = M[c].red;
            I.p[6] = dump ? dump[c] : 0;
            if (input) {
                I.flags = V2_N_INPUT | (raw ? V2_N_RAW : 0);
                I.src   = input_card;
                I.p[7]  = input_ptr;
                I.p[8]  = H.x;
            }
        }
        input = false;
    }
    void rope(int c, uint64_t pos, float theta_scale, float freq_scale) {
        v2_cins & I = ci(c, V2_C_ROPE, 0, false);
        I.f[1] = theta_scale; I.f[2] = freq_scale; I.p[0] = pos;
    }
    void layer(const v2_layer & L, const uint64_t * dump_prev) {
        const int o = L.owner;
        uint64_t w[V2_CARDS];
        uint32_t gx[V2_CARDS], gq = 0;
        atok = prev_tok;
        norm(L.n_attn, L.eps_norm, dump_prev, true);
        const uint32_t tq = ++P.tok, tg = ++P.tok, ta = ++P.tok, to = ++P.tok, th = ++P.tok, td = ++P.tok;
        for (int c = 0; c < V2_CARDS; c++) {
            w[c]  = L.w[c];
            gx[c] = P.gen[c];
        }
        for (int c = 0; c < V2_CARDS; c++) {
            const int j = v2_helper(c, o);
            v2_wins & A = mv(c, V2_M_QKV, j, w[c], gx[c], M[c].act_x, V2_T_ROW7, tq);
            if (j < 0) {
                A.yv = M[c].own_q;
                v2_cins & Q = ci(c, V2_C_QKV, tq, true);
                Q.p[0] = M[c].own_q; Q.p[1] = H.q; Q.p[2] = L.n_q; Q.p[3] = L.n_k; Q.p[4] = M[c].qbuf; Q.p[5] = L.ks; Q.p[6] = L.vs; Q.p[7] = L.idx;
                Q.f[0] = L.eps_qk; Q.f[1] = L.rope ? 1.0f : 0.0f; Q.f[2] = L.scale; Q.rs = L.rs; Q.hs = L.hs;
                gq = Q.gen;
                P.w[c].push_back({});
                v2_wins & T = P.w[c].back();
                T.op = V2_W_ATTN; T.pad0 = (uint32_t) P.w[c].size(); T.gen = gq; T.nkv = L.nkv; T.rs = L.rs; T.hs = L.hs; T.f[0] = L.scale;
                T.q = M[c].qbuf; T.k = L.k; T.v = L.v; T.mask = L.mask; T.acc = M[c].acc; T.pm = M[c].pm;
                T.pad1 = std::min(V2_NW/2, (int) (L.nkv + 447)/448*7); // short contexts: fewer partial sums to add up
                P.cnt[c] += 8*2*T.pad1;
                const float nb = T.pad1;
                v2_cins & O = ci(c, V2_C_AOUT, ta, true);
                O.src = tg; O.pad = tq; O.cnt = P.cnt[c]; O.f[0] = nb;
                O.p[0] = M[c].own_q; O.p[1] = H.q; O.p[2] = M[c].acc; O.p[3] = M[c].pm; O.p[4] = M[c].act_a; O.p[5] = H.a;
            } else {
                A.yh = H.q + (uint64_t) j*V2_NW*64;
                v2_wins & B = mv(c, V2_M_GATE, j, w[c], 0, 0, V2_T_ROW7, tg);
                B.yh = H.q + (uint64_t) (4 + j)*V2_NW*64;
                v2_cins & Y = ci(c, V2_C_COPY, ta, true);
                Y.cnt = 96; Y.p[0] = H.a; Y.p[1] = M[c].act_a;
            }
            const uint32_t at = atok;
            atok = ta;
            v2_wins & O = mv(c, V2_M_O, j, w[c], P.gen[c], M[c].act_a, V2_T_ROW7, to);
            atok = at;
            O.f[0] = 1.0f/V2_TS; O.yv = M[c].own_t; O.yh = H.to + (uint64_t) c*V2_ROWS_STRIDE;
        }
        prev_tok = to; prev_host = H.to; prev_eps = L.eps_post;
        for (int c = 0; c < V2_CARDS; c++) {
            prev_w[c] = L.n_post_attn[c];
        }
        uint64_t mid[V2_CARDS] = {};
        mid[o] = L.dump_mid;
        norm(L.n_ffn, L.eps_norm, mid, true);
        for (int c = 0; c < V2_CARDS; c++) {
            const int j = v2_helper(c, o);
            atok = to;
            v2_wins & A = mv(c, V2_M_UG, j, w[c], P.gen[c], M[c].act_x, V2_T_ROW3, th);
            atok = th;
            A.yv = M[c].own_u;
            v2_cins & G = ci(c, V2_C_GLU, th, true);
            G.p[0] = M[c].own_u; G.p[1] = M[c].act_h; G.p[2] = H.h;
            v2_wins & D = mv(c, V2_M_D, j, w[c], P.gen[c], M[c].act_h, V2_T_ROW7, td);
            D.f[0] = 1.0f/V2_TS; D.yv = M[c].own_t; D.yh = H.td + (uint64_t) c*V2_ROWS_STRIDE;
        }
        prev_tok = td; prev_host = H.td; prev_eps = L.eps_post;
        for (int c = 0; c < V2_CARDS; c++) {
            prev_w[c] = L.n_post_ffw[c];
        }
    }
    void head(const uint64_t * n_out, float eps, const uint64_t * w, const uint64_t * dump_prev, int dst, uint64_t logits, const float * f) {
        atok = prev_tok;
        norm(n_out, eps, dump_prev, true);
        const uint32_t tl = ++P.tok;
        for (int c = 0; c < V2_CARDS; c++) {
            uint64_t s = w[c];
            v2_wins & A = mv(c, V2_M_HEAD, 0, s, P.gen[c], M[c].act_x, V2_T_SOFT, tl);
            A.f[0] = f[0]; A.f[1] = f[1]; A.f[2] = f[2];
            if (c == dst) {
                A.yv = logits + (uint64_t) c*V2_NW*V2_R_H*4;
                P.w[c].push_back({});
                v2_wins & B = P.w[c].back();
                B.op = V2_W_LOGITS; B.tok = tl; B.first = c; B.yh = H.l; B.yv = logits;
            } else {
                A.yh = H.l + (uint64_t) c*V2_NW*((V2_R_H + 2)/3)*16;
            }
        }
    }
};
