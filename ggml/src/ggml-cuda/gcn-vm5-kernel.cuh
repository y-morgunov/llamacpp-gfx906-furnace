#pragma once

// persistent decode kernel for gfx906: one token of qwen4exp with 512 experts (2560 wide) through the layers of one card.
// Like gcn-vm4-kernel.cuh, but a block keeps the whole input of a matrix in LDS, and its lanes walk the rows as one stream of
// 16-byte chunks. Experts that are not on the card are computed by the host, see llama-moe-host.cpp

#include "gcn-vm4-kernel.cuh"

static constexpr int F5_E = 2560, F5_NU = F5_E/4, F5_NC = 6144/4, F5_USED = 10, F5_FU = 640/4;
static __device__ __forceinline__ int f5_u0(int b) { return F5_NU*b/Q4_NB; } // units of the residual: 10 or 11
static __host__ __device__ constexpr int f5_c0(int b) { return F5_NC*b/Q4_NB; } // units of the values: 25 or 26

enum : uint32_t { // behind the areas of the older kernel. unit: 4 x int8 and their scale, pair: float and token
    F5_X_XN = (Q4_X_SIZE + 255) & ~255u,    // residual * norm weight: 4 streams, 640 units
    F5_X_SS = F5_X_XN + 4*F5_NU*8,          // sums of squares: stream, block
    F5_X_C  = F5_X_SS + 4*Q4_NB*16,         // down projection: 320 pairs
    F5_X_GT = F5_X_C  + 320*8,              // weights of the block output
    F5_X_M  = F5_X_GT + 4*16,               // mixed input: units
    F5_X_MF = F5_X_M  + F5_NU*8,            // the same, 4 floats per chunk
    F5_X_QK = F5_X_MF + F5_NU*16,           // q and k of the linear attention
    F5_X_AB = F5_X_QK + 1024*16,            // beta and exp(gate): 48 x 2 pairs
    F5_X_A  = F5_X_AB + 48*16,              // input of the output projection: unit, -, sum of squares
    F5_X_RL = F5_X_A  + F5_NC*16,           // router: 512 pairs, the gate of the shared expert
    F5_X_H  = F5_X_RL + 514*8,              // hidden values: 10 experts and the shared one, 160 units each
    F5_X_PL = F5_X_H  + 11*F5_FU*8,         // sums of the n-gram layer
    F5_X_Q  = F5_X_PL + 5*64*16,            // full attention: q, k, v, indexer q and k, 4 floats per chunk
    F5_X_AC = F5_X_Q  + 1952*16,            // partial results: block, head, 64 chunks
    F5_X_PM = F5_X_AC + Q4_NB*24*64*16,     // their maximum and sum
    F5_X_SIZE = F5_X_PM + Q4_NB*24*16,
};

enum : int { // LDS
    F5_L_R  = 0,                            // residual [4][64]
    F5_L_XN = 1024,                         // times the norm weight
    F5_L_G  = 2048,                         // 1/rms of the streams
    F5_L_HE = F5_L_G  + 16,                 // experts on the card: slots [10]
    F5_L_HW = F5_L_HE + 40,                 // their weights [10], the gate of the shared expert
    F5_L_NH = F5_L_HW + 44,                 // number of them, of the others
    F5_L_ML = F5_L_NH + 28,                 // own rows of the mixed input
    F5_L_RT = F5_L_ML + 256,                // cos, sin
    F5_L_TK = F5_L_RT + 512,                // q4_tok
    F5_L_V  = F5_L_TK + 128,                // v
    F5_L_Z  = F5_L_V  + 448,                // z, gates
    F5_L_W  = 4096,                         // work area, up to Q4_L_DEAD
    F5_L_U  = F5_L_W,                       // input of a matrix, units
    // the other parts by stage
    F5_L_DP = F5_L_U  + 20480,              // down
    F5_L_UP = F5_L_U  + 640,                // up
    F5_L_F  = F5_L_U  + 5120,               // mixed input, floats
    F5_L_AP = F5_L_F  + 10240,              // sums of the f32 or f16 rows
    F5_L_QP = F5_L_AP + 2048,               // sums of the q8 rows
    F5_L_QL = F5_L_W,                       // linear attention: q, k of two heads, norms, gates
    F5_L_NL = F5_L_QL + 2048,
    F5_L_EL = F5_L_NL + 32,
    F5_L_SA = F5_L_U  + F5_NC*8,            // out: sums of squares, factors of the heads, sums
    F5_L_HN = F5_L_SA + F5_NC*4,
    F5_L_OP = F5_L_HN + 192,
    F5_L_SX = F5_L_U  + 5120,               // experts: sums of 32 values
    F5_L_SP = F5_L_SX + 320,                // shared one
    F5_L_EP = F5_L_SP + 2560,
    F5_L_HS = F5_L_U  + 11*F5_FU*8,         // sums of 32 hidden values
    F5_L_PE = F5_L_HS + 880,                // [8 steps][128]
};
static_assert(F5_L_Z + 448 <= F5_L_W && F5_L_QP + 13000 <= Q4_L_DEAD && F5_L_G % 16 == 0 && F5_L_ML % 16 == 0 && F5_L_RT % 16 == 0 && F5_L_HN % 16 == 0 && F5_L_PE % 16 == 0, "");

enum : uint32_t { F5_K_ATTN = 1, F5_K_PLE = 2, F5_K_Q5K = 4, F5_K_D8 = 8 }; // gate and up in Q5_K, down in Q8_0

struct f5_layer {
    uint32_t kind;
    float    eps, eps_l2, l2;
    struct { uint64_t norm, down, inj, up, dump; } hc[2];
    uint64_t out, router, shgate, gex, uex, dex, gsh, ush, dsh;
    uint64_t tab;                           // slots of the experts, < 0: not on the card. null: the matrices have all of them
    union {
        struct { uint64_t qkv, z, alpha, beta, conv, dt, a, onorm, rs, rd, ss, sd; };
        struct { uint64_t wq, wk, wv, ik, iq, qn, kn, ikn, iqn, kc, vc, ic, pk; };
    };
    uint64_t ple;
};
// host memory of a layer. request: 5 chunks (id, weight, id, weight and token), at F5_REQ_X 640 units of the input;
// at F5_REQ the result: number of the launch, padding, at F5_RES_Y 2560 floats
static constexpr uint32_t F5_REQ_X = 128, F5_REQ = F5_REQ_X + F5_NU*8 + 64, F5_RES_Y = 64, F5_MH = (F5_REQ + F5_RES_Y + F5_E*4 + 255) & ~255u;

struct f5_args : q4_args {
    uint64_t mh;                            // host memory of the first layer
    uint32_t mseq;                          // number of the launch, not 0
    int32_t  n_slot;                        // changes of the slots: place, slot
    uint64_t slot_new, slot_tab;
};

static __device__ __forceinline__ uint64_t f5_min(uint64_t a, uint64_t b) { return a < b ? a : b; }
#define f5_tk(L, field) __builtin_amdgcn_readfirstlane(*(VM_L const int32_t *) ((L) + F5_L_TK + offsetof(q4_tok, field)))

static __device__ __forceinline__ const VM_C f5_layer & f5_lay(const VM_C f5_layer & y) { // see q4_lay()
    uint64_t p = (uint64_t) &y;
    asm volatile("" : "+s"(p));
    return *(const VM_C f5_layer *) p;
}
static __device__ __forceinline__ vm_u4 f5_ld(const q4_args & A, uint32_t vo, uint32_t so) { return q4_ld16(q4_rsrc(A.x, F5_X_SIZE), vo, so); }
static __device__ __forceinline__ void f5_st16(const q4_args & A, uint32_t vo, uint32_t so, vm_u4 v) {
    __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(v2_ub4, v), q4_rsrc(A.x, F5_X_SIZE), vo, so, 3);
}
static __device__ __forceinline__ void f5_st8(const q4_args & A, uint32_t vo, uint32_t so, uint32_t x, uint32_t y) {
    const v2_ub2 v = { x, y };
    __builtin_amdgcn_raw_buffer_store_b64(v, q4_rsrc(A.x, F5_X_SIZE), vo, so, 3);
}
template <bool TWO> static __device__ __forceinline__ void f5_poll(const q4_args & A, vm_u4 & x, uint32_t vo, uint32_t so, uint32_t tok, bool on) {
    uint32_t spin = 0;
    for (;;) {
        const bool miss = on && ((x.w & 0xFF) != tok || (TWO && (x.y & 0xFF) != tok));
        if (__builtin_amdgcn_ballot_w64(miss) == 0) {
            break;
        }
        if (miss) {
            x = f5_ld(A, vo, so);
        }
        if (__builtin_expect((++spin & Q4_SPINS) == 0, 0)) {
            q4_look_up<5>(spin);
        }
    }
    x.w &= 0xFFFFFF00u;
    if (TWO) {
        x.y &= 0xFFFFFF00u;
    }
}
// N chunks of the exchange area, lane t takes t, t + 512, ...
template <int N> struct f5_take {
    static constexpr int IT = (N + Q4_NT - 1)/Q4_NT;
    vm_u4 v[IT];
    template <class ON> __device__ __forceinline__ void ask(const q4_args & A, uint32_t so, const ON & on) {
#pragma unroll
        for (int k = 0; k < IT; k++) {
            const int c = v2_tid() + k*Q4_NT;
            v[k] = f5_ld(A, on(c) ? c*16 : Q4_NONE, so);
        }
    }
    template <bool TWO, class ON, class PU> __device__ __forceinline__ void get(const q4_args & A, uint32_t so, uint32_t tok, const ON & on, const PU & put) {
#pragma unroll
        for (int k = 0; k < IT; k++) {
            const int  c = v2_tid() + k*Q4_NT;
            const bool o = on(c);
            f5_poll<TWO>(A, v[k], o ? c*16 : Q4_NONE, so, tok, o);
            put(c, o, v[k]);
        }
    }
};
#define F5_ALL Q4_NONE                      // size of a buffer without a limit: only offsets that mean nothing are outside
#define F5_ON(N) [&](int c) Q4_INL { return c < (N); }

// ---------------------------------------------------------------- rows as a stream of chunks

struct f5_slot {
    vm_u4    w;
    uint32_t d, m, col;
};
static __device__ __forceinline__ void f5_any(f5_slot & s) { s = { q4_any<vm_u4>(), q4_any<uint32_t>(), q4_any<uint32_t>(), q4_any<uint32_t>() }; }
static __device__ __forceinline__ uint32_t f5_ld2(__amdgpu_buffer_rsrc_t r, uint32_t vo) { return (uint32_t) (uint16_t) __builtin_amdgcn_raw_buffer_load_b16(r, vo, 0, 3); }
static __device__ __forceinline__ uint32_t f5_ld4(__amdgpu_buffer_rsrc_t r, uint32_t vo) { return (uint32_t) __builtin_amdgcn_raw_buffer_load_b32(r, vo, 0, 3); }

template <int KC, class LD> static __device__ __forceinline__ void f5_load(f5_slot & s, int j, int n, const LD & load) {
    const uint32_t c = j*Q4_NT + v2_tid(), i = c/KC;
    s.col = c - i*KC;
    load(s, (int) i, (int) s.col, (int) i < n);
}
template <int KC, class LD> static __device__ __forceinline__ void f5_fill(f5_slot * s, int n, const LD & load) {
#pragma unroll
    for (int p = 0; p < 4; p++) {
        f5_load<KC>(s[p], p, n, load);
    }
}
// n rows of KC chunks, 4 steps in flight, the first ones are loaded already. P[chunk/G]: sums over G lanes, a few more than n*KC/G
template <int KC, int G, class LD, class US>
static __device__ __forceinline__ void f5_flat(f5_slot * s, int n, const LD & load, const US & use, VM_L float * P) {
    const int t = v2_tid(), ns = (n*KC + Q4_NT - 1)/Q4_NT;
    auto put = [&](int j, const float * y) Q4_INL {
        if (G == 16) {
            P[(j + ((t >> 2) & 3))*32 + (t >> 4)] = q5_fold4(y[0], y[1], y[2], y[3]);
        } else {
#pragma unroll
            for (int p = 0; p < 4; p++) {
                P[(j + p)*128 + (t >> 2)] = q4_sum4(y[p]);
            }
        }
    };
    for (int j = 0; ns > 0; j += 4) {
        float y[4];
        if (j + 4 >= ns) {
#pragma unroll
            for (int p = 0; p < 4; p++) {
                y[p] = use(s[p]);
            }
            put(j, y);
            break;
        }
#pragma unroll
        for (int p = 0; p < 4; p++) {
            y[p] = use(s[p]);
            f5_load<KC>(s[p], j + p + 4, n, load);
        }
        put(j, y);
    }
}
// n values one after another; n even: place even
template <int N> static __device__ __forceinline__ float f5_add(VM_L const float * p) {
    float r = 0.0f;
    if (N % 2) {
#pragma unroll
        for (int k = 0; k < N; k++) {
            r += p[k];
        }
    } else {
#pragma unroll
        for (int k = 0; k < N/2; k++) {
            const v2_f2 x = ((VM_L const v2_f2 *) p)[k];
            r += x.x + x.y;
        }
    }
    return r;
}

// Q8_0: 16 weights and the units of their columns
static __device__ __forceinline__ void f5_get8(__amdgpu_buffer_rsrc_t r, f5_slot & s, uint32_t v, uint32_t d, int col, bool on) {
    s.w = q4_ld16(r, on ? v + col*16 : Q4_NONE, 0);
    s.d = f5_ld2(r, on ? d + (col >> 1)*2 : Q4_NONE);
}
static __device__ __forceinline__ float f5_dot8(const f5_slot & s, VM_L const vm_u4 * U, float f = 1.0f) {
    const vm_u4 x0 = U[2*s.col], x1 = U[2*s.col + 1];
    const q4_slot q = { s.w, s.d };
    return q5_dot(q, (vm_u4) { x0.x, x0.z, x1.x, x1.z }, (vm_f4) { q5_f(x0.y), q5_f(x0.w), q5_f(x1.y), q5_f(x1.w) })*f;
}
static __device__ __forceinline__ float f5_isum(uint32_t q) { // of 4 int8
    int s;
    VM_DOT4Z(s, q, 0x01010101u);
    return (float) s;
}
static __device__ __forceinline__ uint32_t f5_bits(uint32_t h) { return ((h & 1u) << 4) | ((h & 2u) << 11) | ((h & 4u) << 18) | ((h & 8u) << 25); }
// 32 weights of 4 or 5 bits, h: the fifth ones; without scale
template <bool FIVE> static __device__ __forceinline__ float f5_dot4(vm_u4 w, uint32_t h, VM_L const vm_u4 * U) {
    const vm_u4 x[4] = { U[0], U[1], U[2], U[3] };
    const uint32_t v[4] = { w.x, w.y, w.z, w.w };
    float f = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        uint32_t lo = v[j] & 0x0F0F0F0Fu, hi = (v[j] >> 4) & 0x0F0F0F0Fu;
        if (FIVE) {
            lo |= f5_bits(h >> (8*j));
            hi |= f5_bits(h >> (8*j + 4));
        }
        const vm_u4 a = x[j >> 1], b = x[2 + (j >> 1)];
        int s0, s1;
        VM_DOT4Z(s0, lo, (j & 1 ? a.z : a.x));
        VM_DOT4Z(s1, hi, (j & 1 ? b.z : b.x));
        f += (float) s0*q5_f(j & 1 ? a.w : a.y) + (float) s1*q5_f(j & 1 ? b.w : b.y);
    }
    return f;
}

// ---------------------------------------------------------------- residual

static __device__ __forceinline__ void f5_res(const q4_args & A, q4_lds L, int w, float r, float nw, bool pub, uint32_t ti, uint64_t dump, uint64_t host) {
    const int  l = v2_tid() & 63, b = q4_bid(), u0 = f5_u0(b), ni = 4*(f5_u0(b + 1) - u0);
    const bool on = l < ni;
    r = on ? r : 0.0f;
    ((VM_L float *) (L + F5_L_R))[w*64 + l] = r;
    if (pub) {
        const uint32_t tok = q5_tok(ti);
        const float    x   = r*nw;
        ((VM_L float *) (L + F5_L_XN))[w*64 + l] = x;
        uint32_t q, d;
        q5_quant(x, tok, q, d);
        if (on && (l & 3) == 0) {
            f5_st8(A, l*2, F5_X_XN + (w*F5_NU + u0)*8, q, d);
        }
        const float ss = vm_sum64(r*r);
        if (l == 0) {
            f5_st16(A, 0, F5_X_SS + (w*Q4_NB + b)*16, (vm_u4) { __float_as_uint(ss), 0, 0, tok });
        }
    }
    if (dump && on) {
        ((VM_G float *) dump)[w*F5_E + 4*u0 + l] = r;
    }
    if (host) {
        const vm_f4 v = q5_quad4(r);
        if (on && (l & 3) == 0) {
            vm_st16(host + (uint64_t) (w*F5_NU + u0 + (l >> 2))*16, q4_pack4(v, A.tok0));
        }
    }
}
static __device__ __forceinline__ void f5_res_load(q4_lds L, int w, uint64_t norm, float & r, float & nw) {
    const int l = v2_tid() & 63, b = q4_bid(), u0 = f5_u0(b), ni = 4*(f5_u0(b + 1) - u0);
    r  = ((VM_L float *) (L + F5_L_R))[w*64 + l];
    nw = __builtin_bit_cast(float, __builtin_amdgcn_raw_buffer_load_b32(q4_rsrc(norm, norm ? 4*F5_E*4 : 0), l < ni ? l*4 : Q4_NONE, (w*F5_E + 4*u0)*4, 0));
}
static __device__ __forceinline__ void f5_first(const q4_args & A, q4_lds L, uint64_t norm) {
    const int w = Q5_WAVE(), l = v2_tid() & 63, b = q4_bid(), u0 = f5_u0(b), ni = 4*(f5_u0(b + 1) - u0);
    if (w < 4) {
        float r = 0.0f, r0, nw;
        if (A.hin) {
            const uint32_t tok = A.tok0 & 0xFFFF;
            const uint64_t p   = A.hin + (uint64_t) (w*F5_NU + u0 + (l >> 2))*16;
            uint32_t spin = 0;
            while (__builtin_amdgcn_readfirstlane(((const VM_G volatile uint32_t *) p)[3] >> 16) != tok) {
                __builtin_amdgcn_s_sleep(12);
                q4_look_up<3>(++spin);
            }
            if (l < ni) {
                const vm_f4 v = q4_unpack4(q4_wait(p, tok));
                const int   j = l & 3;
                r = j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w;
            }
        } else if (l < ni) {
            r = ((const VM_G float *) A.in)[(A.embd ? 0 : w*F5_E) + 4*u0 + l];
        }
        f5_res_load(L, w, norm, r0, nw);
        f5_res(A, L, w, r, nw, norm != 0, A.tok0, 0, 0);
    }
}

// ---------------------------------------------------------------- hyper-connection: down (10240 x 320), weights of the output (10240 x 4)

// blocks 0..53: 6 rows of the matrix, the last one 2; 54..57: a row of the weights
static __device__ __forceinline__ void f5_down(const q4_args & A, q4_lds L, float eps, uint32_t ti, uint32_t to, uint64_t down, uint64_t inj, int n) {
    Q4_OP("down");
    const int t = v2_tid(), l = t & 63, w = Q5_WAVE(), b = q4_bid();
    const int r0 = b < 54 ? 6*b : b - 54, nr = b < 53 ? 6 : b == 53 ? 2 : b < 58 && inj ? 1 : 0;
    const bool ask = b == 0 && w == 7;
    uint32_t st = 0;
    if (ask) {
        st = q4_ask_stop();
    }
    const uint32_t tok = q5_tok(ti);
    const auto r = q4_rsrc(b < 54 ? down : inj, b < 54 ? 320*320*34 : 4*10240*4);
    auto ld8 = [&](f5_slot & s, int i, int col, bool on) Q4_INL { f5_get8(r, s, (r0 + i)*(320*32), 320*320*32 + (r0 + i)*640, col, on); };
    auto ldf = [&](f5_slot & s, int, int col, bool on) Q4_INL { s.w = q4_ld16(r, on ? r0*40960 + col*16 : Q4_NONE, 0); };
    f5_slot s[4];
    if (b < 54) {
        f5_fill<640>(s, nr, ld8);
    } else {
        f5_fill<2560>(s, nr, ldf);
    }
    VM_L vm_u4 * const U = (VM_L vm_u4 *) (L + F5_L_U);
    VM_L float * const P = (VM_L float *) (L + F5_L_DP), * const G = (VM_L float *) (L + F5_L_G);
    f5_take<1280> X;
    X.ask(A, F5_X_XN, F5_ON(1280));
    const uint32_t zo = l < Q4_NB ? l*16 : Q4_NONE, zs = F5_X_SS + (w & 3)*Q4_NB*16;
    vm_u4 z = q4_any<vm_u4>();
    if (w < 4) {
        z = f5_ld(A, zo, zs);
    }
    X.get<true>(A, F5_X_XN, tok, F5_ON(1280), [&](int c, bool on, vm_u4 v) Q4_INL { if (on) { U[c] = v; } });
    if (ask) {
        q4_check_stop(st);
    }
    if (w < 4) {
        f5_poll<false>(A, z, zo, zs, tok, l < Q4_NB);
        const float g = rsqrtf(vm_sum64(l < Q4_NB ? q5_f(z.x) : 0.0f)*(1.0f/F5_E) + eps);
        if (l == 0) {
            G[w] = g*0.25f;
        }
    }
    q4_mark(A, n & 255, n >> 8 ? 0 + 29 : 0);
    q4_lsync();
    if (b < 54) {
        f5_flat<640, 16>(s, nr, ld8, [&](const f5_slot & x) Q4_INL { return f5_dot8(x, U); }, P);
    } else {
        f5_flat<2560, 16>(s, nr, ldf, [&](const f5_slot & x) Q4_INL {
            const v2_u2 u = ((VM_L const v2_u2 *) U)[x.col];
            const int q = (int) u.x;
            return q4_dot4(__builtin_bit_cast(vm_f4, x.w), (vm_f4) { (float) (q << 24 >> 24), (float) (q << 16 >> 24), (float) (q << 8 >> 24), (float) (q >> 24) })*q5_f(u.y);
        }, P);
    }
    q4_lsync();
    q4_mark(A, n & 255, n >> 8 ? 1 + 29 : 1);
    if (w == 0) { // lane: row, stream
        const int i = l >> 2, k = l & 3;
        const float y = q4_sum4(i >= nr ? 0.0f : (b < 54 ? f5_add<10>(P + i*40 + k*10) : f5_add<40>(P + k*40))*G[k]);
        const uint32_t tk = q5_tok(to);
        if (k == 0 && i < nr) {
            if (b < 54) {
                f5_st8(A, i*8, F5_X_C + r0*8, __float_as_uint(q4_silu(y)), tk);
            } else {
                f5_st16(A, 0, F5_X_GT + r0*16, (vm_u4) { __float_as_uint(2.0f*q4_sigm(y)), 0, 0, tk });
            }
        }
    }
}

// ---------------------------------------------------------------- hyper-connection: up (320 x 10240) and mean of the gated streams

// hx: host memory for the mixed input, 4 floats per chunk
static __device__ __forceinline__ void f5_up(const q4_args & A, q4_lds L, uint32_t ti, uint32_t to, uint64_t up, uint64_t hx, int n) {
    Q4_OP("up");
    const int t = v2_tid(), l = t & 63, w = Q5_WAVE(), b = q4_bid(), u0 = f5_u0(b), nu = f5_u0(b + 1) - u0;
    const auto r = q4_rsrc(up, 10240*10*34);
    auto load = [&](f5_slot & s, int i, int col, bool on) Q4_INL { // item: own row, stream
        const int row = (i & 3)*F5_E + 4*u0 + (i >> 2);
        f5_get8(r, s, row*320, 10240*320 + row*20, col, on);
    };
    f5_slot s[4];
    f5_fill<20>(s, 16*nu, load);
    VM_L v2_u2 * const U = (VM_L v2_u2 *) (L + F5_L_U);
    VM_L float * const P = (VM_L float *) (L + F5_L_UP), * const ML = (VM_L float *) (L + F5_L_ML);
    f5_take<160> X;
    X.ask(A, F5_X_C, F5_ON(160));
    X.get<true>(A, F5_X_C, q5_tok(ti), F5_ON(160), [&](int c, bool on, vm_u4 v) Q4_INL {
        const float a0 = q5_f(v.x), a1 = q5_f(v.z), b0 = vm_dppf<0xB1>(a0), b1 = vm_dppf<0xB1>(a1); // two neighbours have a unit
        uint32_t q, d;
        q5_quant4((vm_f4) { a0, a1, b0, b1 }, 0, q, d);
        if (on && (c & 1) == 0) {
            U[c >> 1] = (v2_u2) { q, d };
        }
    });
    q4_mark(A, n & 255, n >> 8 ? 2 + 29 : 2);
    q4_lsync();
    f5_flat<20, 4>(s, 16*nu, load, [&](const f5_slot & x) Q4_INL { return f5_dot8(x, (VM_L const vm_u4 *) U); }, P);
    q4_lsync();
    q4_mark(A, n & 255, n >> 8 ? 3 + 29 : 3);
    if (w < 3) {
        const int k = t & 3, j = t >> 2;
        const bool on = j < 4*nu;
        float y = 0.0f;
        if (on) {
            y = q4_sigm(f5_add<5>(P + t*5))*((VM_L const float *) (L + F5_L_XN))[k*64 + j]*((VM_L const float *) (L + F5_L_G))[k];
        }
        y = q4_sum4(y);
        if (on && k == 0) {
            ML[j] = y;
        }
    }
    q4_lsync();
    if (w == 0 && l < nu) {
        const vm_f4 m = ((VM_L const vm_f4 *) ML)[l];
        uint32_t q, d;
        q5_quant4(m, q5_tok(to), q, d);
        f5_st8(A, l*8, F5_X_M + u0*8, q, d);
        f5_st16(A, l*16, F5_X_MF + u0*16, q5_f4(m, q5_tok(to)));
        if (hx) {
            vm_st16(hx + (uint64_t) (u0 + l)*16, q4_pack4(m, to));
        }
    }
}

// the mixed input as units and as floats
static __device__ __forceinline__ void f5_take_mixed(const q4_args & A, q4_lds L, f5_take<320> & X, f5_take<640> * F, uint32_t tok) {
    VM_L vm_u4 * const U = (VM_L vm_u4 *) (L + F5_L_U), * const M = (VM_L vm_u4 *) (L + F5_L_F);
    X.get<true>(A, F5_X_M, tok, F5_ON(320), [&](int c, bool on, vm_u4 v) Q4_INL { if (on) { U[c] = v; } });
    if (F) {
        F->get<false>(A, F5_X_MF, tok, F5_ON(640), [&](int c, bool on, vm_u4 v) Q4_INL { if (on) { M[c] = v; } });
    }
}
// rows of f32 matrices, KC = 640
static __device__ __forceinline__ float f5_dotf(const f5_slot & s, q4_lds L) {
    return q4_dot4(__builtin_bit_cast(vm_f4, s.w), ((VM_L const vm_f4 *) (L + F5_L_F))[s.col]);
}

// ---------------------------------------------------------------- linear attention: q, k, v, z, gate, beta and the convolution

struct f5_split { // units of q and k; every block has 69 or 70 units with those of v and z, 48 blocks a row of gate and of beta
    uint32_t v[Q4_NB];
    __host__ __device__ constexpr f5_split() : v() {
        uint32_t k = 0;
        for (int b = 0; b < Q4_NB; b++) {
            const uint32_t n = 70 - 2*(f5_c0(b + 1) - f5_c0(b)) - (b < 48 ? 2 : 0) - (b >= Q4_NB - 8 ? 1 : 0);
            v[b] = k | (n << 16);
            k += n;
        }
        v[0] = k == 1024 ? v[0] : 1/(k - k); // does not compile then
    }
};
static __constant__ constexpr f5_split f5_qk;

static __device__ __forceinline__ void f5_qkvz(const q4_args & A, q4_lds L, const VM_C f5_layer & Y, uint32_t ti, uint32_t to, int n) {
    Q4_OP("qkvz");
    const int t = v2_tid(), l = t & 63, w = Q5_WAVE(), b = q4_bid(), c0 = f5_c0(b), nc = f5_c0(b + 1) - c0;
    const uint32_t kn = f5_qk.v[b];
    const int k0 = kn & 0xFFFF, nk = kn >> 16, nr = 4*(nk + 2*nc), na = b < 48 ? 2 : 0;
    const uint64_t wq = Y.qkv, wz = Y.z, base = f5_min(wq, wz), wa = Y.alpha, wb = Y.beta, fbase = f5_min(wa, wb);
    const uint32_t oq = (uint32_t) (wq - base), oz = (uint32_t) (wz - base), oa = (uint32_t) (wa - fbase), ob = (uint32_t) (wb - fbase);
    const auto r = q4_rsrc(base, F5_ALL), rf = q4_rsrc(fbase, na ? F5_ALL : 0);
    auto load = [&](f5_slot & s, int i, int col, bool on) Q4_INL {
        const bool z   = i >= 4*(nk + nc);
        const int  row = z ? 4*c0 + i - 4*(nk + nc) : i >= 4*nk ? 4096 + 4*c0 + i - 4*nk : 4*k0 + i;
        f5_get8(r, s, (z ? oz : oq) + row*2560u, (z ? oz + 6144u*2560u : oq + 10240u*2560u) + row*160u, col, on);
    };
    auto ldf = [&](f5_slot & s, int i, int col, bool on) Q4_INL { s.w = q4_ld16(rf, on ? (i ? ob : oa) + b*10240u + col*16 : Q4_NONE, 0); };
    f5_slot s[4], f[3];
#pragma unroll
    for (int p = 0; p < 3; p++) {
        f5_any(f[p]);
    }
    if (na) {
#pragma unroll
        for (int p = 0; p < 3; p++) {
            f5_load<640>(f[p], p, na, ldf);
        }
    }
    f5_fill<160>(s, nr, load);
    f5_take<320> X;
    f5_take<640> F;
    F.v[0] = F.v[1] = q4_any<vm_u4>();
    X.ask(A, F5_X_M, F5_ON(320));
    if (na) {
        F.ask(A, F5_X_MF, F5_ON(640));
    }
    // a lane has a row in the end
    const bool conv = t < 4*(nk + nc), z = !conv && t < nr;
    const uint32_t ch = t < 4*nk ? 4*k0 + t : 4096 + 4*c0 + t - 4*nk;
    const v2_u3 cs = __builtin_bit_cast(v2_u3, __builtin_amdgcn_raw_buffer_load_b96(q4_rsrc(Y.rs + A.ds + (uint64_t) f5_tk(L, s_copy)*(10240*12), 10240*12), conv ? ch*12 : Q4_NONE, 0, 0));
    const vm_u4 ck = __builtin_bit_cast(vm_u4, __builtin_amdgcn_raw_buffer_load_b128(q4_rsrc(Y.conv, 10240*16), conv ? ch*16 : Q4_NONE, 0, 0));
    const int   zi = t - 4*(nk + nc);
    const float nw = __builtin_bit_cast(float, __builtin_amdgcn_raw_buffer_load_b32(q4_rsrc(Y.onorm, 512), z ? ((4*c0 + zi) & 127)*4 : Q4_NONE, 0, 0));
    f5_take_mixed(A, L, X, na ? &F : nullptr, q5_tok(ti));
    q4_mark(A, n, 4);
    q4_lsync();
    VM_L float * const P = (VM_L float *) (L + F5_L_QP), * const PA = (VM_L float *) (L + F5_L_AP);
    if (na) {
#pragma unroll
        for (int p = 0; p < 3; p++) {
            const int c = p*Q4_NT + t; // the column of the slot
            f[p].col = c >= 640 ? c - 640 : c;
            PA[p*32 + (t >> 4)] = vm_sum16(c < 1280 ? f5_dotf(f[p], L) : 0.0f);
        }
    }
    f5_flat<160, 16>(s, nr, load, [&](const f5_slot & x) Q4_INL { return f5_dot8(x, (VM_L const vm_u4 *) (L + F5_L_U)); }, P);
    q4_mark(A, n, 5);
    q4_lsync();
    const uint32_t tk = q5_tok(to);
    if (w < 5) {
        const float x = t < nr ? f5_add<10>(P + t*10) : 0.0f;
        const float y = q4_silu(q5_f(cs.x)*q5_f(ck.x) + q5_f(cs.y)*q5_f(ck.y) + q5_f(cs.z)*q5_f(ck.z) + x*q5_f(ck.w));
        const vm_f4 v = q5_quad4(y);
        if (t < 4*nk && (t & 3) == 0) {
            f5_st16(A, t*4, F5_X_QK + k0*16, q5_f4(v, tk));
        }
        if (conv) {
            *(VM_G v2_f3 *) (Y.rd + A.dd + (uint64_t) ch*12) = (v2_f3) { q5_f(cs.y), q5_f(cs.z), x };
            if (t >= 4*nk) {
                ((VM_L float *) (L + F5_L_V))[t - 4*nk] = y;
            }
        }
        if (z) {
            ((VM_L float *) (L + F5_L_Z))[zi] = q4_sigm(x)*nw;
        }
    } else if (w == 7 && l < na) {
        const float x = f5_add<40>(PA + l*40);
        const float e = l ? q4_sigm(x) : v2_exp(logf(1.0f + v2_exp(x + ((const VM_G float *) Y.dt)[b]))*((const VM_G float *) Y.a)[b]);
        f5_st8(A, (1 - l)*8, F5_X_AB + b*16, __float_as_uint(e), tk);
    }
    q4_mark(A, n, 6);
}

// ---------------------------------------------------------------- linear attention: output and state, 16 lanes have 4 columns

static __device__ __forceinline__ void f5_gdn(const q4_args & A, q4_lds L, const VM_C f5_layer & Y, uint32_t ti, uint32_t to, int n) {
    Q4_OP("gdn");
    const int t = v2_tid(), l = t & 63, w = Q5_WAVE(), b = q4_bid(), c0 = f5_c0(b), nc = f5_c0(b + 1) - c0;
    const int k = t >> 4, p = (t >> 2) & 3, u = t & 3, col = 4*(c0 + k) + p, h0 = c0 >> 5, h1 = (c0 + nc - 1) >> 5;
    const bool on = k < nc;
    const uint32_t tok = q5_tok(ti);
    constexpr uint32_t SB = 786432*4;
    vm_f4 S[8];
    {
        const auto r = q4_rsrc(Y.ss + A.ds + (uint64_t) f5_tk(L, s_copy)*SB, SB);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            S[j] = __builtin_bit_cast(vm_f4, __builtin_amdgcn_raw_buffer_load_b128(r, (on ? col*512 + u*16 : Q4_NONE - 512) + j*64, 0, 0));
        }
    }
    VM_L float * const QL = (VM_L float *) (L + F5_L_QL), * const NL = (VM_L float *) (L + F5_L_NL), * const EL = (VM_L float *) (L + F5_L_EL);
    if (w < 2) {
        const uint32_t so = F5_X_QK + ((w == 0 ? h0 : h1) & 15)*32*16, vo = l < 32 ? l*16 : Q4_NONE;
        vm_u4 xq = f5_ld(A, vo, so), xk = f5_ld(A, vo, so + 512*16);
        f5_poll<false>(A, xq, vo, so, tok, l < 32);
        f5_poll<false>(A, xk, vo, so + 512*16, tok, l < 32);
        if (l < 32) {
            ((VM_L vm_u4 *) (QL + w*256))[l]       = xq;
            ((VM_L vm_u4 *) (QL + w*256 + 128))[l] = xk;
        }
        const vm_f4 q = __builtin_bit_cast(vm_f4, xq), kk = __builtin_bit_cast(vm_f4, xk);
        float f = q5_fold4(q4_dot4(q, q), q4_dot4(kk, kk), q4_dot4(q, kk), 0.0f);
        f += vm_swap16(f);
        f = ((l >> 2) & 3) == 2 ? f : rsqrtf(f*(1.0f/128.0f) + Y.eps_l2)*Y.l2;
        if (l < 16) {
            NL[w*4 + (l >> 2)] = f;
        }
    } else if (w == 2) {
        const uint32_t vo = l < 2 ? (l ? h1 : h0)*16 : Q4_NONE;
        vm_u4 x = f5_ld(A, vo, F5_X_AB);
        f5_poll<true>(A, x, vo, F5_X_AB, tok, l < 2);
        if (l < 2) {
            EL[2*l]     = q5_f(x.x);
            EL[2*l + 1] = q5_f(x.z);
        }
    }
    q4_mark(A, n, 7);
    q4_lsync();
    const int hh = (col >> 7) - h0;
    VM_L const vm_f4 * const ql = (VM_L const vm_f4 *) (QL + (on ? hh : 0)*256) + u, * const kl = ql + 32;
    const float v = ((VM_L const float *) (L + F5_L_V))[4*k + p], z = ((VM_L const float *) (L + F5_L_Z))[4*k + p];
    const v2_f2 e = ((VM_L const v2_f2 *) EL)[on ? hh : 0];
    const vm_f4 m = ((VM_L const vm_f4 *) NL)[on ? hh : 0];
    float kv = 0.0f, so = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        kv += q4_dot4(S[j], kl[j*4]);
        so += q4_dot4(S[j], ql[j*4]);
    }
    kv = q4_sum4(kv)*m.y;
    so = q4_sum4(so)*m.x;
    const float de = (v - e.y*kv)*e.x, o = (e.y*so + m.z*m.x*m.y*de)*Y.l2;
    const float ss = q5_quads(o*o);
    {
        const uint32_t tk = q5_tok(to);
        uint32_t q, d;
        q5_quantc<0x124, 0x128>(o*z, p, 0, q, d);
        if (on && (t & 15) == 0) {
            f5_st16(A, k*16, F5_X_A + c0*16, (vm_u4) { q, d, 0, (__float_as_uint(ss) & 0xFFFFFF00u) | tk });
        }
    }
    const float f = m.y*de;
    const auto  r = q4_rsrc(Y.sd + A.dd, SB);
    if (on) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
            S[j] = e.y*S[j] + kl[j*4]*f;
            __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(v2_ub4, S[j]), r, col*512 + u*16 + j*64, 0, 3);
        }
    }
    q4_mark(A, n, 8);
}

// ---------------------------------------------------------------- output projection of both kinds of attention (6144 x 2560), residual

static __device__ __forceinline__ void f5_out(const q4_args & A, q4_lds L, uint64_t wp, float eps, bool heads, uint32_t ti, uint32_t tg, uint64_t norm, uint64_t dump, uint32_t tn, int n) {
    Q4_OP("out");
    const int t = v2_tid(), l = t & 63, w = Q5_WAVE(), b = q4_bid(), u0 = f5_u0(b), nr = 4*(f5_u0(b + 1) - u0);
    const auto rs = q4_rsrc(wp, 2560*192*34);
    auto load = [&](f5_slot & s, int i, int col, bool on) Q4_INL { f5_get8(rs, s, (4*u0 + i)*6144, 2560*6144 + (4*u0 + i)*384, col, on); };
    f5_slot s[4];
    f5_fill<384>(s, nr, load);
    VM_L v2_u2 * const U = (VM_L v2_u2 *) (L + F5_L_U);
    VM_L float * const SA = (VM_L float *) (L + F5_L_SA), * const HN = (VM_L float *) (L + F5_L_HN), * const P = (VM_L float *) (L + F5_L_OP);
    f5_take<F5_NC> X;
    X.ask(A, F5_X_A, F5_ON(F5_NC));
    float r = 0.0f, nw = 0.0f;
    vm_u4 gt = q4_any<vm_u4>();
    if (w < 4) {
        gt = f5_ld(A, 0, F5_X_GT + w*16);
        f5_res_load(L, w, norm, r, nw);
    }
    X.get<false>(A, F5_X_A, q5_tok(ti), F5_ON(F5_NC), [&](int c, bool, vm_u4 v) Q4_INL {
        U[c]  = (v2_u2) { v.x, v.y };
        SA[c] = q5_f(v.w);
    });
    q4_mark(A, n, 9);
    q4_lsync();
    if (t < 48*8) {
        const float x = heads ? rsqrtf(q4_sum8(q5_add4(((VM_L const vm_f4 *) SA)[t]))*(1.0f/128.0f) + eps) : 1.0f;
        if ((t & 7) == 0) {
            HN[t >> 3] = x;
        }
    }
    q4_lsync();
    f5_flat<384, 16>(s, nr, load, [&](const f5_slot & x) Q4_INL { return f5_dot8(x, (VM_L const vm_u4 *) U, HN[x.col >> 3]); }, P);
    q4_mark(A, n, 10);
    q4_lsync();
    if (w < 4) {
        f5_poll<false>(A, gt, 0, F5_X_GT + w*16, q5_tok(tg), true);
        const float o = l < nr ? f5_add<24>(P + l*24) : 0.0f;
        f5_res(A, L, w, r + q5_f(gt.x)*o, nw, norm != 0, tn, dump, 0);
    }
    q4_mark(A, n, 11);
}

// ---------------------------------------------------------------- router (2560 x 512, f32) and gate of the shared expert

static __device__ __forceinline__ void f5_router(const q4_args & A, q4_lds L, const VM_C f5_layer & Y, uint32_t ti, uint32_t to, int n) {
    Q4_OP("router");
    const int t = v2_tid(), b = q4_bid(), r0 = 513*b/Q4_NB, nr = 513*(b + 1)/Q4_NB - r0;
    const uint64_t wr = Y.router, wg = Y.shgate, base = f5_min(wr, wg);
    const uint32_t oR = (uint32_t) (wr - base), oG = (uint32_t) (wg - base);
    const auto r = q4_rsrc(base, F5_ALL);
    auto load = [&](f5_slot & s, int i, int col, bool on) Q4_INL { s.w = q4_ld16(r, on ? (r0 + i == 512 ? oG : oR + (r0 + i)*10240u) + col*16 : Q4_NONE, 0); };
    f5_slot s[4];
    f5_fill<640>(s, nr, load);
    VM_L vm_u4 * const M = (VM_L vm_u4 *) (L + F5_L_F);
    VM_L float * const P = (VM_L float *) (L + F5_L_AP);
    f5_take<640> F;
    F.ask(A, F5_X_MF, F5_ON(640));
    F.get<false>(A, F5_X_MF, q5_tok(ti), F5_ON(640), [&](int c, bool on, vm_u4 v) Q4_INL { if (on) { M[c] = v; } });
    q4_mark(A, n, 12);
    q4_lsync();
    f5_flat<640, 16>(s, nr, load, [&](const f5_slot & x) Q4_INL { return f5_dotf(x, L); }, P);
    q4_lsync();
    if (t < nr) {
        float y = f5_add<40>(P + t*40);
        if (r0 + t == 512) {
            f5_st16(A, 0, F5_X_RL + 512*8, (vm_u4) { __float_as_uint(q4_sigm(y)), 0, 0, q5_tok(to) });
        } else {
            f5_st8(A, t*8, F5_X_RL + r0*8, __float_as_uint(y), q5_tok(to));
        }
    }
    q4_mark(A, n, 13);
}

// ---------------------------------------------------------------- experts: choice, gate and up (2560 x 640)

// the 10 largest of 512 values, 8 per lane of a wave, and their softmax: lane k gets the number and the weight of the k-th
static __device__ __forceinline__ void f5_top(vm_f4 a, vm_f4 b, uint32_t & id, float & wt) {
    const int l = v2_tid() & 63;
    float k[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
    float top = -INFINITY;
    id = 0;
#pragma clang loop unroll(disable)
    for (int n = 0; n < F5_USED; n++) {
        float m = fmaxf(fmaxf(fmaxf(k[0], k[1]), fmaxf(k[2], k[3])), fmaxf(fmaxf(k[4], k[5]), fmaxf(k[6], k[7])));
        const float g = vm_max16(m);
        const float M = q5_f(__builtin_amdgcn_readfirstlane(__float_as_uint(fmaxf(fmaxf(vm_lane(g, 0), vm_lane(g, 16)), fmaxf(vm_lane(g, 32), vm_lane(g, 48))))));
        const int  f = __builtin_ctzll(__builtin_amdgcn_ballot_w64(m == M) | (1ull << 63)); // first lane that has it
        int j = 0;
#pragma unroll
        for (int i = 7; i >= 0; i--) {
            j = k[i] == M ? i : j;
        }
        const uint32_t e = __builtin_amdgcn_readlane((uint32_t) ((j >> 1)*128 + 2*l + (j & 1)), f);
        if (l == f) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                k[i] = i == j ? -INFINITY : k[i];
            }
        }
        top = l == n ? M : top;
        id  = l == n ? e : id;
    }
    const float f = l < F5_USED ? v2_exp(top - vm_lane(top, 0)) : 0.0f;
    wt = f/vm_lane(vm_sum16(f), 0);
}

// the slots of the cards span more than 4 GB. on = false: the load goes to p0
static __device__ __forceinline__ vm_u4 f5_g16(uint64_t p) { return *(const VM_G vm_u4 *) p; }
static __device__ __forceinline__ uint32_t f5_g4(uint64_t p) { return *(const VM_G uint32_t *) p; }

// gate and up of the experts on the card, K = 2560: nibbles, (fifth bits), scale and minimum in 6 bits, two fp16 for 256 weights
template <bool FIVE> static __device__ __forceinline__ void f5_exp1_run(q4_lds L, const VM_C f5_layer & Y, int x0, int xn) {
    constexpr uint32_t H = 640*80*16, S = H + (FIVE ? 640*80*4 : 0), D = S + 640*80*2, SIZE = D + 640*10*4;
    const uint64_t wg = Y.gex, wu = Y.uex;
    VM_L const uint32_t * const HE = (VM_L const uint32_t *) (L + F5_L_HE);
    VM_L const vm_u4 * const U = (VM_L const vm_u4 *) (L + F5_L_U);
    VM_L const float * const SX = (VM_L const float *) (L + F5_L_SX);
    const int nr = 8*xn, t = v2_tid(), ns = (nr*80 + Q4_NT - 1)/Q4_NT;
    vm_u4    q[4];
    uint32_t sm[4], dd[4], h[4], col[4];
    bool     on[4];
    auto load = [&](int p, int j) Q4_INL {
        const uint32_t c = j*Q4_NT + t;
        uint32_t i = c/80;
        const uint32_t k = c - i*80;
        on[p] = (int) i < nr;
        i = on[p] ? i : 0;
        const uint32_t x = x0 + (i >> 3), e = x/F5_FU, a = (4*(x - e*F5_FU) + (i & 3))*80 + k; // row i: unit, matrix, row of the unit
        const uint64_t w = ((i & 4) ? wu : wg) + (uint64_t) HE[e]*SIZE;
        col[p] = k;
        q[p]  = f5_g16(w + a*16);
        sm[p] = *(const VM_G uint16_t *) (w + S + a*2);
        dd[p] = f5_g4(w + D + (a >> 3)*4);
        h[p]  = FIVE ? f5_g4(w + H + a*4) : 0;
    };
    auto use = [&](int p) Q4_INL {
        const float f = f5_dot4<FIVE>(q[p], h[p], U + 4*col[p]);
        const float y = f*(float) (sm[p] & 0xFF)*vm_h2f(dd[p] & 0xFFFF) - SX[col[p]]*(float) (sm[p] >> 8)*vm_h2f(dd[p] >> 16);
        return on[p] ? y : 0.0f;
    };
    VM_L float * const P = (VM_L float *) (L + F5_L_EP);
#pragma unroll
    for (int p = 0; p < 4; p++) {
        q[p]  = q4_any<vm_u4>();
        sm[p] = q4_any<uint32_t>(); dd[p] = q4_any<uint32_t>(); h[p] = q4_any<uint32_t>(); col[p] = q4_any<uint32_t>();
        on[p] = false;
    }
    if (nr > 0) {
#pragma unroll
        for (int p = 0; p < 4; p++) {
            load(p, p);
        }
    }
#pragma clang loop unroll(disable)
    for (int j = 0; j < ns; j += 4) {
        float y[4];
#pragma unroll
        for (int p = 0; p < 4; p++) {
            y[p] = use(p);
            load(p, j + p + 4);
        }
        P[(j + ((t >> 2) & 3))*32 + (t >> 4)] = q5_fold4(y[0], y[1], y[2], y[3]);
    }
}

static __device__ __forceinline__ void f5_exp1(const f5_args & A, q4_lds L, const VM_C f5_layer & Y, uint32_t tm, uint32_t tr, uint32_t to, int n) {
    Q4_OP("exp1");
    const int t = v2_tid(), l = t & 63, w = Q5_WAVE(), b = q4_bid(), b1 = b ^ 1;
    const int s0 = F5_FU*b1/Q4_NB, sn = F5_FU*(b1 + 1)/Q4_NB - s0;
    const uint64_t wg = Y.gsh, wu = Y.ush, base = f5_min(wg, wu);
    const uint32_t og = (uint32_t) (wg - base), ou = (uint32_t) (wu - base);
    const auto r = q4_rsrc(base, F5_ALL);
    auto load = [&](f5_slot & s, int i, int col, bool on) Q4_INL { // shared expert, row: unit, matrix, row of the unit
        const uint32_t o = (i & 4) ? ou : og, row = 4*(s0 + (i >> 3)) + (i & 3);
        f5_get8(r, s, o + row*2560, o + 640*2560 + row*160, col, on);
    };
    f5_slot s[4];
    f5_fill<160>(s, 8*sn, load);
    f5_take<320> X;
    X.ask(A, F5_X_M, F5_ON(320));
    VM_L vm_u4 * const U = (VM_L vm_u4 *) (L + F5_L_U);
    VM_L float * const SX = (VM_L float *) (L + F5_L_SX), * const PS = (VM_L float *) (L + F5_L_SP), * const PE = (VM_L float *) (L + F5_L_EP);
    X.get<true>(A, F5_X_M, q5_tok(tm), F5_ON(320), [&](int c, bool on, vm_u4 v) Q4_INL {
        const float x = q4_sum4(f5_isum(v.x)*q5_f(v.y) + f5_isum(v.z)*q5_f(v.w)); // a quad has 32 values
        if (on) {
            U[c] = v;
            SX[c >> 2] = x;
        }
    });
    q4_mark(A, n, 14);
    q4_lsync();
    f5_flat<160, 16>(s, 8*sn, load, [&](const f5_slot & x) Q4_INL { return f5_dot8(x, U); }, PS);
    VM_L int32_t * const NH = (VM_L int32_t *) (L + F5_L_NH);
    VM_L float *   const HW = (VM_L float *) (L + F5_L_HW);
    const uint32_t tok = q5_tok(tr);
    if (w == 0) {
        vm_u4 x[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            x[i] = f5_ld(A, l*16, F5_X_RL + i*1024);
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            f5_poll<true>(A, x[i], l*16, F5_X_RL + i*1024, tok, true);
        }
        uint32_t id;
        float    wt;
        f5_top((vm_f4) { q5_f(x[0].x), q5_f(x[0].z), q5_f(x[1].x), q5_f(x[1].z) }, (vm_f4) { q5_f(x[2].x), q5_f(x[2].z), q5_f(x[3].x), q5_f(x[3].z) }, id, wt);
        const uint64_t tab = Y.tab;
        int32_t slot = (int32_t) id;
        if (tab && l < F5_USED) {
            slot = ((const VM_G int32_t *) tab)[id];
        }
        const uint64_t hit = __builtin_amdgcn_ballot_w64(l < F5_USED && slot >= 0);
        const int      nh  = __builtin_popcountll(hit);
        if (l < F5_USED && slot >= 0) {
            const int k = q4_mbcnt(hit);
            ((VM_L int32_t *) (L + F5_L_HE))[k] = slot;
            HW[k] = wt;
        }
        if (l == 0) {
            NH[0] = nh;
            NH[1] = F5_USED - nh;
        }
        if (tab && b == 0) { // the host keeps count of all experts, bit 16: the card has it
            const uint32_t e = id | (slot >= 0 ? 0x10000u : 0), e1 = vm_dpp<0xB1>(e), tk = q5_tok(to);
            const float w1 = vm_dppf<0xB1>(wt);
            if (l < F5_USED && (l & 1) == 0) {
                vm_st16(A.mh + (uint64_t) n*F5_MH + l*8, (vm_u4) { e, __float_as_uint(wt), e1, (__float_as_uint(w1) & 0xFFFFFF00u) | tk });
            }
        }
    } else if (w == 1) {
        const uint32_t vo = l == 0 ? 512*8 : Q4_NONE;
        vm_u4 x = f5_ld(A, vo, F5_X_RL);
        f5_poll<false>(A, x, vo, F5_X_RL, tok, l == 0);
        if (l == 0) {
            HW[F5_USED] = q5_f(x.x);
        }
    }
    q4_mark(A, n, 15);
    q4_lsync();
    q4_check_dead();
    const int nh = __builtin_amdgcn_readfirstlane(NH[0]), nm = __builtin_amdgcn_readfirstlane(NH[1]);
    if (nm > 0 && w == 2) { // own part of the input for the host
        const int u0 = f5_u0(b);
        if (l < f5_u0(b + 1) - u0) {
            const v2_u2 x = ((VM_L const v2_u2 *) U)[u0 + l];
            *(VM_G v2_u2 *) (A.mh + (uint64_t) n*F5_MH + F5_REQ_X + (uint64_t) (u0 + l)*8) = (v2_u2) { x.x, x.y | q5_tok(to) };
        }
    }
    const int x0 = nh*F5_FU*b/Q4_NB, xn = nh*F5_FU*(b + 1)/Q4_NB - x0;
    if (Y.kind & F5_K_Q5K) {
        f5_exp1_run<true>(L, Y, x0, xn);
    } else {
        f5_exp1_run<false>(L, Y, x0, xn);
    }
    q4_mark(A, n, 16);
    q4_lsync();
    if (w < 2) { // unit, row; the shared units come first
        const int  k = t >> 2, i = t & 3, x = k - sn;
        const bool sh = k < sn, on = x < xn;
        float g = 0.0f, u = 0.0f;
        if (sh) {
            g = f5_add<10>(PS + (8*k + i)*10);
            u = f5_add<10>(PS + (8*k + 4 + i)*10);
        } else if (on) {
            g = f5_add<5>(PE + (8*x + i)*5);
            u = f5_add<5>(PE + (8*x + 4 + i)*5);
        }
        uint32_t q, e;
        q5_quant(q4_silu(g)*u, q5_tok(to), q, e);
        if (on && i == 0) {
            f5_st8(A, (sh ? F5_USED*F5_FU + s0 + k : x0 + x)*8, F5_X_H, q, e);
        }
    }
    if (nh < F5_USED && w == 2) { // no unit keeps the token of an older layer
        const int z0 = nh*F5_FU, nz = (F5_USED - nh)*F5_FU, a = z0 + nz*b/Q4_NB;
        if (l < z0 + nz*(b + 1)/Q4_NB - a) {
            f5_st8(A, (a + l)*8, F5_X_H, 0, 0);
        }
    }
    q4_mark(A, n, 17);
}

// ---------------------------------------------------------------- experts: down (640 x 2560), weighted sum, residual

template <bool D8> static __device__ __forceinline__ void f5_exp2_run(q4_lds L, uint64_t dex, int nh, int u0, int nr, VM_L const vm_u4 * U, VM_L float * PE) {
    constexpr int KC = D8 ? 40 : 20, NJ = D8 ? 4 : 2; // chunks of a row, steps of an expert
    constexpr uint32_t SIZE = 2560*20*(D8 ? 34 : 24);
    const int  t = v2_tid();
    const auto r = q4_rsrc(dex, F5_ALL); // for D8, whole matrices
    VM_L const uint32_t * const HE = (VM_L const uint32_t *) (L + F5_L_HE);
    VM_L const float *    const HW = (VM_L const float *) (L + F5_L_HW), * const HS = (VM_L const float *) (L + F5_L_HS);
    uint32_t col[NJ], vo[NJ];
    bool     on[NJ];
    int      row[NJ];
#pragma unroll
    for (int j = 0; j < NJ; j++) {
        const uint32_t c = j*Q4_NT + t, i = c/KC;
        col[j] = c - i*KC; on[j] = (int) i < nr; row[j] = 4*u0 + i;
    }
    f5_slot s[4];
    const int ns = nh*NJ;
    auto load = [&](int p, int q) Q4_INL {
        const int j = p % NJ, e = q/NJ;
        const bool o = on[j] && q < ns;
        const uint32_t slot = HE[q < ns ? e : 0];
        if (D8) {
            const uint32_t at = slot*SIZE;
            f5_get8(r, s[p], at + row[j]*640, at + 2560*640 + row[j]*40, col[j], o);
        } else {
            const uint64_t at = dex + (uint64_t) slot*SIZE;
            const uint32_t i  = on[j] ? row[j]*20 + col[j] : 0;
            s[p].w = f5_g16(at + i*16);
            s[p].d = f5_g4(at + 2560*20*16 + i*4);
            s[p].m = f5_g4(at + 2560*20*20 + i*4);
        }
        s[p].col = col[j];
    };
    float acc[NJ];
#pragma unroll
    for (int j = 0; j < NJ; j++) {
        acc[j] = 0.0f;
    }
#pragma unroll
    for (int p = 0; p < 4; p++) {
        f5_any(s[p]);
    }
    if (ns > 0) {
#pragma unroll
        for (int p = 0; p < 4; p++) {
            load(p, p);
        }
    }
#pragma clang loop unroll(disable)
    for (int q = 0; q < ns; q += 4) {
#pragma unroll
        for (int p = 0; p < 4; p++) {
            const int e = (q + p)/NJ, j = p % NJ;
            const float wt = q + p < ns && on[j] ? HW[e < F5_USED ? e : 0] : 0.0f;
            const int ee = e < F5_USED ? e : 0;
            if (D8) {
                acc[j] += f5_dot8(s[p], U + ee*(F5_FU/2), wt);
            } else {
                acc[j] += (f5_dot4<true>(s[p].w, s[p].d, U + ee*(F5_FU/2) + 4*s[p].col)*vm_h2f(s[p].m & 0xFFFF) + HS[ee*20 + s[p].col]*vm_h2f(s[p].m >> 16))*wt;
            }
            load(p, q + p + 4);
        }
    }
#pragma unroll
    for (int j = 0; j < NJ; j++) {
        PE[j*128 + (t >> 2)] = q4_sum4(acc[j]);
    }
}

static __device__ __forceinline__ void f5_exp2(const f5_args & A, q4_lds L, const VM_C f5_layer & Y, uint32_t ti, uint32_t tg, uint64_t norm, uint64_t dump, uint64_t host, uint32_t tn, int n) {
    Q4_OP("exp2");
    const int t = v2_tid(), l = t & 63, w = Q5_WAVE(), b = q4_bid(), u0 = f5_u0(b), nr = 4*(f5_u0(b + 1) - u0);
    const auto rs = q4_rsrc(Y.dsh, 2560*20*34);
    auto load = [&](f5_slot & s, int i, int col, bool on) Q4_INL { f5_get8(rs, s, (4*u0 + i)*640, 2560*640 + (4*u0 + i)*40, col, on); };
    f5_slot s[4];
    f5_fill<40>(s, nr, load);
    const int nh = __builtin_amdgcn_readfirstlane(((VM_L const int32_t *) (L + F5_L_NH))[0]), nm = __builtin_amdgcn_readfirstlane(((VM_L const int32_t *) (L + F5_L_NH))[1]);
    float r = 0.0f, nw = 0.0f;
    vm_u4 gt = q4_any<vm_u4>();
    if (w < 4) {
        gt = f5_ld(A, 0, F5_X_GT + w*16);
        f5_res_load(L, w, norm, r, nw);
    }
    VM_L vm_u4 * const U = (VM_L vm_u4 *) (L + F5_L_U);
    VM_L float * const HS = (VM_L float *) (L + F5_L_HS), * const PE = (VM_L float *) (L + F5_L_PE), * const YH = PE + 8*128;
    auto need = [&](int c) Q4_INL { return c < nh*(F5_FU/2) || (c >= F5_USED*(F5_FU/2) && c < (F5_USED + 1)*(F5_FU/2)); };
    f5_take<(F5_USED + 1)*F5_FU/2> X;
    X.ask(A, F5_X_H, need);
    X.get<true>(A, F5_X_H, q5_tok(ti), need, [&](int c, bool on, vm_u4 v) Q4_INL {
        const float x = q4_sum4(on ? f5_isum(v.x)*q5_f(v.y) + f5_isum(v.z)*q5_f(v.w) : 0.0f);
        if (on) {
            U[c] = v;
            HS[c >> 2] = x;
        }
    });
    q4_mark(A, n, 18);
    q4_lsync();
    f5_flat<40, 4>(s, nr, load, [&](const f5_slot & x) Q4_INL { return f5_dot8(x, U + F5_USED*(F5_FU/2)); }, PE + 4*128);
    if (Y.kind & F5_K_D8) {
        f5_exp2_run<true>(L, Y.dex, nh, u0, nr, U, PE);
    } else {
        f5_exp2_run<false>(L, Y.dex, nh, u0, nr, U, PE);
    }
    q4_mark(A, n, 33);
    if (nm > 0 && w == 4) { // the experts of the host
        const uint64_t res = A.mh + (uint64_t) n*F5_MH + F5_REQ;
        const VM_G volatile uint32_t * const p = (const VM_G volatile uint32_t *) res;
        uint32_t spin = 0;
        while (__builtin_amdgcn_readfirstlane(*p) != A.mseq) {
            __builtin_amdgcn_s_sleep(4);
            q4_look_up<6>(++spin);
        }
        const float y = l < nr ? ((const VM_G volatile float *) (res + F5_RES_Y))[4*u0 + l] : 0.0f;
        YH[l] = y;
    }
    q4_mark(A, n, 19);
    q4_lsync();
    if (w < 4) {
        f5_poll<false>(A, gt, 0, F5_X_GT + w*16, q5_tok(tg), true);
        float o = 0.0f;
        if (l < nr) {
            o  = f5_add<10>(PE + 4*128 + l*10)*((VM_L const float *) (L + F5_L_HW))[F5_USED];
            o += (Y.kind & F5_K_D8) ? f5_add<10>(PE + l*10) : f5_add<5>(PE + l*5);
            o += nm > 0 ? YH[l] : 0.0f;
        }
        f5_res(A, L, w, r + q5_f(gt.x)*o, nw, norm != 0, tn, dump, host);
    }
    q4_mark(A, n, 20);
}

// ---------------------------------------------------------------- full attention: queries, gates, key, value, indexer vectors

struct f5_asplit { // units of q, k and v that go to all blocks, besides own gates and 2 or 3 units of the indexer
    uint32_t v[Q4_NB];
    __host__ __device__ constexpr f5_asplit() : v() {
        uint32_t k = 0;
        for (int b = 0; b < Q4_NB; b++) {
            const uint32_t n = 61 - (f5_c0(b + 1) - f5_c0(b)) - 2*(8*(b + 1)/3 - 8*b/3) - (b < 12 ? 1 : 0);
            v[b] = k | (n << 16);
            k += n;
        }
        v[0] = k == 1792 ? v[0] : 1/(k - k);
    }
};
static __constant__ constexpr f5_asplit f5_aq;

static __device__ __forceinline__ void f5_att1(const q4_args & A, q4_lds L, const VM_C f5_layer & Y, uint32_t ti, uint32_t to, int n) {
    Q4_OP("att1");
    const int t = v2_tid(), l = t & 63, w = Q5_WAVE(), b = q4_bid(), c0 = f5_c0(b), nc = f5_c0(b + 1) - c0;
    const uint32_t kn = f5_aq.v[b];
    const int k0 = kn & 0xFFFF, nk = kn >> 16, nr = 4*(nk + nc), f0 = 8*b/3, nf = 8*(b + 1)/3 - f0;
    const uint64_t wq = Y.wq, wk = Y.wk, wv = Y.wv, base = f5_min(wq, f5_min(wk, wv)), wa = Y.iq, wb = Y.ik, fbase = f5_min(wa, wb);
    const uint32_t oq = (uint32_t) (wq - base), ok = (uint32_t) (wk - base), ov = (uint32_t) (wv - base), oa = (uint32_t) (wa - fbase), ob = (uint32_t) (wb - fbase);
    const auto r = q4_rsrc(base, F5_ALL), rf = q4_rsrc(fbase, F5_ALL);
    auto load = [&](f5_slot & s, int i, int col, bool on) Q4_INL {
        const bool own = i >= 4*nk;
        const int  g   = own ? 4*c0 + i - 4*nk : 4*k0 + i;
        const bool q   = own || g < 6144;
        const uint32_t o = q ? oq : g < 6656 ? ok : ov, row = q ? (g >> 8)*512 + (own ? 256 : 0) + (g & 255) : (g - 6144) & 511;
        f5_get8(r, s, o + row*2560, o + (q ? 12288u*2560u : 512u*2560u) + row*160, col, on);
    };
    auto ldh = [&](f5_slot & s, int i, int col, bool on) Q4_INL { // 8 fp16
        const int g = 4*f0 + i;
        s.w = q4_ld16(rf, on ? (g < 512 ? oa + g*5120u : ob + (g - 512)*5120u) + col*16 : Q4_NONE, 0);
    };
    f5_slot s[4], f[4];
    f5_fill<160>(s, nr, load);
    f5_fill<320>(f, 4*nf, ldh);
    f5_take<320> X;
    f5_take<640> F;
    X.ask(A, F5_X_M, F5_ON(320));
    F.ask(A, F5_X_MF, F5_ON(640));
    f5_take_mixed(A, L, X, &F, q5_tok(ti));
    q4_mark(A, n, 21);
    q4_lsync();
    VM_L float * const P = (VM_L float *) (L + F5_L_QP), * const PA = (VM_L float *) (L + F5_L_AP);
    f5_flat<320, 16>(f, 4*nf, ldh, [&](const f5_slot & x) Q4_INL {
        const vm_f4 a = ((VM_L const vm_f4 *) (L + F5_L_F))[2*x.col], e = ((VM_L const vm_f4 *) (L + F5_L_F))[2*x.col + 1];
        float y = 0.0f;
        y = v2_mac_lo(x.w.x, a.x, y); y = v2_mac_hi(x.w.x, a.y, y); y = v2_mac_lo(x.w.y, a.z, y); y = v2_mac_hi(x.w.y, a.w, y);
        y = v2_mac_lo(x.w.z, e.x, y); y = v2_mac_hi(x.w.z, e.y, y); y = v2_mac_lo(x.w.w, e.z, y); y = v2_mac_hi(x.w.w, e.w, y);
        return y;
    }, PA);
    f5_flat<160, 16>(s, nr, load, [&](const f5_slot & x) Q4_INL { return f5_dot8(x, (VM_L const vm_u4 *) (L + F5_L_U)); }, P);
    q4_lsync();
    const uint32_t tk = q5_tok(to);
    if (w < 4) {
        const float x = t < nr ? f5_add<10>(P + t*10) : 0.0f;
        const vm_f4 v = q5_quad4(x);
        if (t < 4*nk) {
            if ((t & 3) == 0) {
                f5_st16(A, t*4, F5_X_Q + k0*16, q5_f4(v, tk));
            }
        } else if (t < nr) {
            ((VM_L float *) (L + F5_L_Z))[t - 4*nk] = q4_sigm(x);
        }
    } else if (w == 7) {
        const vm_f4 v = q5_quad4(l < 4*nf ? f5_add<20>(PA + l*20) : 0.0f);
        if (l < 4*nf && (l & 3) == 0) {
            f5_st16(A, l*4, F5_X_Q + (1792 + f0)*16, q5_f4(v, tk));
        }
    }
    q4_mark(A, n, 22);
}

// ---------------------------------------------------------------- full attention: own part of the selected cells, see q4_att2()

enum : int {
    F5_A_Q  = F5_L_W,                       // f16 [24][256]
    F5_A_K  = F5_A_Q  + 12288,              // floats: k, v [512], indexer q [512], k [128]
    F5_A_IQ = F5_A_K  + 6656,               // indexer q, final
    F5_A_GQ = F5_A_IQ + 2048,               // scales [24], of the indexer [4]
    F5_A_TM = F5_A_GQ + 128,
    F5_A_KC = F5_A_TM + 512,                // f16 rows of the token: k, v [512], pooled, raw indexer key [128]
    F5_A_N  = F5_A_KC + 2560,               // numbers of cells, cells
    F5_A_W  = F5_A_N  + 16 + Q4_MAXC*4,     // raw queries, then scores, then partial sums
};
static_assert(F5_A_W % 16 == 0 && F5_A_W + 8*32*7*16 <= Q4_L_DEAD && F5_A_W + 24576 <= Q4_L_DEAD, "");

static __device__ __forceinline__ vm_f4 f5_rot4(VM_L const v2_f2 * RT, vm_f4 x, vm_f4 y, int u) { // units u and u ^ 8
    VM_L const v2_f2 * const c = RT + 4*(u & 7);
    const vm_f4 a = ((VM_L const vm_f4 *) c)[0], b = ((VM_L const vm_f4 *) c)[1], cs = { a.x, a.z, b.x, b.z }, sn = { a.y, a.w, b.y, b.w };
    return u & 8 ? y*sn + x*cs : x*cs - y*sn;
}
static __device__ __forceinline__ v2_u2 f5_half4(vm_f4 x) { return (v2_u2) { vm_f2h(x.x) | (vm_f2h(x.y) << 16), vm_f2h(x.z) | (vm_f2h(x.w) << 16) }; }

static __device__ __forceinline__ void f5_att2(const q4_args & A, q4_lds L, const VM_C f5_layer & Y, uint32_t ti, uint32_t ts, uint32_t to, int il) {
    Q4_OP("att2");
    const int t = v2_tid(), b = q4_bid(), l = t & 63;
    const VM_C q4_inputs & I = q4_in(A);
    const int cur = f5_tk(L, cell), icur = f5_tk(L, icell);
    VM_L vm_f4 *    const QR = (VM_L vm_f4 *) (L + F5_A_W), * const KV = (VM_L vm_f4 *) (L + F5_A_K);
    VM_L v2_u2 *    const Q  = (VM_L v2_u2 *) (L + F5_A_Q);
    VM_L float *    const GQ = (VM_L float *) (L + F5_A_GQ), * const IQ = (VM_L float *) (L + F5_A_IQ);
    VM_L uint16_t * const KC = (VM_L uint16_t *) (L + F5_A_KC), * const VC = KC + 512, * const NP = VC + 512, * const RK = NP + 128;
    VM_L uint32_t * const N  = (VM_L uint32_t *) (L + F5_A_N), * const CL = N + 4, * const W = (VM_L uint32_t *) (L + F5_A_W);
    VM_L const v2_f2 * const RT = (VM_L const v2_f2 *) (L + F5_L_RT);
    const float eps = Y.eps;
    {
        f5_take<1952> X;
        X.ask(A, F5_X_Q, F5_ON(1952));
        X.get<false>(A, F5_X_Q, q5_tok(ti), F5_ON(1952), [&](int c, bool on, vm_u4 v) Q4_INL {
            const vm_f4 f = __builtin_bit_cast(vm_f4, v);
            if (c < 1536) {
                QR[c] = f;
            } else if (on) {
                KV[c - 1536] = f;
            }
        });
    }
    const int   nid[4] = { f5_tk(L, nidx[0]), f5_tk(L, nidx[1]), f5_tk(L, nidx[2]), f5_tk(L, nidx[3]) };
    const bool  real = nid[0] != nid[1]; // the token completes a pool
    const int   rep  = f5_tk(L, nrep);
    uint32_t old[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
        old[k] = q4_any<uint32_t>();
    }
    if (t < 64 && real) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
            old[k] = *(const VM_G uint32_t *) (Y.ic + (uint64_t) nid[k]*256 + t*4);
        }
    }
    const float ikn0 = t < 64 && real ? ((const VM_G float *) Y.ikn)[2*t] : 0.0f, ikn1 = t < 64 && real ? ((const VM_G float *) Y.ikn)[2*t + 1] : 0.0f;
    // norm weights of the queries, then of the key and of the indexer
    const uint64_t qn = Y.qn, kn = Y.kn, iqn = Y.iqn;
    const vm_f4 nq0 = ((const VM_G vm_f4 *) qn)[l], nq1 = ((const VM_G vm_f4 *) qn)[l < 16 ? l ^ 8 : l];
    const int   iu  = t < 128 ? l : l & 31;
    const vm_f4 nk0 = ((const VM_G vm_f4 *) (t < 128 ? kn : iqn))[iu], nk1 = ((const VM_G vm_f4 *) (t < 128 ? kn : iqn))[iu < 16 ? iu ^ 8 : iu];
    q4_lsync();
    q4_check_dead();
    q4_mark(A, il, 23);
#pragma unroll
    for (int k = 0; k < 3; k++) {
        const int   c = t + 512*k;
        const vm_f4 v = QR[c];
        const float s = vm_sum64(q4_dot4(v, v));
        if (l == 0) {
            GQ[c >> 6] = 0.0625f*rsqrtf(s*(1.0f/256.0f) + eps);
        }
        vm_f4 y = v*nq0;
        if (l < 16) {
            y = f5_rot4(RT, y, QR[c ^ 8]*nq1, l);
        }
        Q[c] = f5_half4(y);
    }
    if (t < 256) { // key, value
        const vm_f4 v = KV[t];
        const float g = rsqrtf(vm_sum64(q4_dot4(v, v))*(1.0f/256.0f) + eps);
        vm_f4 y = v;
        if (t < 128) {
            y = v*nk0;
            if (l < 16) {
                y = f5_rot4(RT, y, KV[t ^ 8]*nk1, l);
            }
            y *= g;
        }
        ((VM_L v2_u2 *) KC)[t] = f5_half4(y);
    } else if (t < 384) { // indexer
        const vm_f4 v = KV[t];
        const float s = v2_sum32(q4_dot4(v, v));
        if (iu == 0) {
            GQ[24 + ((t - 256) >> 5)] = 0.08838834765f*rsqrtf(s*(1.0f/128.0f) + eps);
        }
        vm_f4 y = v*nk0;
        if (iu < 16) {
            y = f5_rot4(RT, y, KV[t ^ 8]*nk1, iu);
        }
        ((VM_L vm_f4 *) IQ)[t - 256] = y;
    }
    if (t < 64) {
        const v2_f2 ik = ((VM_L const v2_f2 *) (KV + 384))[t];
        const uint32_t own = vm_f2h(ik.x) | (vm_f2h(ik.y) << 16);
        ((VM_L uint32_t *) RK)[t] = own;
        if (real) { // mean of 4 raw keys, norm, rotation to the first member
            float m0 = 0.0f, m1 = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const uint32_t h = nid[k] == icur ? own : old[k];
                m0 += vm_h2f(h & 0xFFFF);
                m1 += vm_h2f(h >> 16);
            }
            m0 *= 0.25f;
            m1 *= 0.25f;
            const float g = rsqrtf(vm_sum64(m0*m0 + m1*m1)*(1.0f/128.0f) + eps);
            VM_L v2_f2 * const M = (VM_L v2_f2 *) (L + F5_A_TM);
            M[t] = (v2_f2) { m0*g*ikn0, m1*g*ikn1 };
            asm volatile("" ::: "memory");
            v2_f2 y = M[t];
            if (t < 32) {
                const v2_f2 z = M[t ^ 16];
                y = (v2_f2) { q4_rot(RT + 32, y.x, z.x, (2*t) & 31, t >= 16), q4_rot(RT + 32, y.y, z.y, (2*t + 1) & 31, t >= 16) };
            }
            ((VM_L uint32_t *) NP)[t] = vm_f2h(y.x) | (vm_f2h(y.y) << 16);
        }
    }
    __syncthreads(); // the raw queries are done with
    const bool score = I.npool > I.ntop;
    const int  n     = (I.npool + Q4_NB - 1)/Q4_NB;
    VM_L uint32_t * const SC = W + 1024;
    {
        const uint32_t v0 = f5_tk(L, vis[0]), nv = f5_tk(L, vis[1]);
        int k = 0;
        do {
            const int i = t + 512*k, p = q4_pool(b, i);
            if (i < n) {
                const bool vis = p < I.npool && (uint32_t) p - v0 < nv;
                const int  c   = p < I.npool ? ((const VM_G int32_t *) I.pcell)[p] : 0;
                SC[i] = vis ? (uint32_t) c : 0xFFFFFFFFu;
            }
            k++;
        } while (512*k < n);
    }
    if (b == Q4_NB - 1 && t < 64) { // the rows of the token go to the caches
        *(VM_G vm_u4 *) (Y.kc + (uint64_t) cur*1024 + t*16) = ((VM_L vm_u4 *) KC)[t];
        *(VM_G vm_u4 *) (Y.vc + (uint64_t) cur*1024 + t*16) = ((VM_L vm_u4 *) VC)[t];
        if (t < 16) {
            *(VM_G vm_u4 *) (Y.ic + (uint64_t) icur*256 + t*16) = ((VM_L vm_u4 *) RK)[t];
        } else if (t < 32 && real) {
            *(VM_G vm_u4 *) (Y.pk + (uint64_t) rep*256 + (t & 15)*16) = ((VM_L vm_u4 *) NP)[t & 15];
        }
    }
    __syncthreads();
    uint32_t sel = 0;
    if (score) {
        q4_scores(A, Y, SC, IQ, (VM_L const vm_u4 *) NP, n, real ? rep : -2, GQ[24], GQ[25], GQ[26], GQ[27]);
        __syncthreads();
        q4_mark(A, il, 24);
        sel = q4_select(A, SC, W, n, ts);
    } else if (t < n) {
        sel = SC[t] != 0xFFFFFFFFu ? 1 : 0;
    }
    {
        uint64_t pick[4];
        uint32_t np = 0;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            pick[k] = __builtin_amdgcn_ballot_w64((sel >> k & 1) != 0);
            np += __builtin_popcountll(pick[k]);
        }
        if (l == 0) {
            W[t >> 6] = np;
        }
        __syncthreads();
        int sum, o = q4_before(W, sum);
#pragma unroll
        for (int k = 0; k < 4; k++) {
            if (sel >> k & 1) {
                const vm_u4 m  = ((const VM_G vm_u4 *) I.pidx)[q4_pool(b, t + 512*k)];
                const int   at = 4*(o + q4_mbcnt(pick[k]));
                if (at + 4 <= Q4_MAXC - 4) {
                    *(VM_L vm_u4 *) (CL + at) = m;
                }
            }
            o += __builtin_popcountll(pick[k]);
        }
        if (t == 0) {
            N[0] = 4*sum;
        }
    }
    if (t == 0 && b >= Q4_NB - 3) { // cells after the last complete pool
        const int c = ((VM_L const int32_t *) (L + F5_L_TK + offsetof(q4_tok, tail)))[Q4_NB - 1 - b];
        if (c < I.nkv) {
            CL[Q4_MAXC - 4] = c;
            N[1] = 1;
        } else {
            N[1] = 0;
        }
    } else if (t == 0) {
        N[1] = 0;
    }
    __syncthreads();
    q4_mark(A, il, 25);

    // a wave: 3 heads, two cells at a time with 32 lanes each, 8 values per lane
    constexpr int P = 2;
    const int wave = t >> 6, kvh = wave >> 2, hd = 12*kvh + 3*(wave & 3), half = (t >> 5) & 1, seg = t & 31;
    const int nl = min((int) __builtin_amdgcn_readfirstlane(N[0]), Q4_MAXC - 4), nc = nl + (int) __builtin_amdgcn_readfirstlane(N[1]), ns = (nc + 1) >> 1;
    vm_u4 q[3];
    float g[3], ref[3], S[3], a[3][8];
#pragma unroll
    for (int h = 0; h < 3; h++) {
        q[h]   = ((VM_L const vm_u4 *) Q)[(hd + h)*32 + seg];
        g[h]   = GQ[hd + h];
        ref[h] = -1e30f;
        S[h]   = 0.0f;
#pragma unroll
        for (int d = 0; d < 8; d++) {
            a[h][d] = 0.0f;
        }
    }
    const uint64_t kb = Y.kc + kvh*512 + seg*16, vb = Y.vc + kvh*512 + seg*16;
    vm_u4 k[P], x[P];
    int   c[P];
    auto load = [&](int p, int i) Q4_INL {
        const int j = 2*i + half;
        c[p] = j < nc ? (int) CL[j < nl ? j : Q4_MAXC - 4] : -1;
        const uint64_t o = (uint64_t) (c[p] < 0 ? 0 : c[p])*1024;
        k[p] = *(const VM_G vm_u4 *) (kb + o);
        x[p] = *(const VM_G vm_u4 *) (vb + o);
    };
#pragma unroll
    for (int p = 0; p < P; p++) {
        load(p, p);
    }
    const vm_u4 kc = ((VM_L vm_u4 *) KC)[kvh*32 + seg], xc = ((VM_L vm_u4 *) VC)[kvh*32 + seg];
    auto rescale = [&](int h, float f) Q4_INL {
        S[h] *= f;
#pragma unroll
        for (int d = 0; d < 8; d++) {
            a[h][d] *= f;
        }
    };
    for (int i = 0; i < ns; i += P) {
#pragma unroll
        for (int p = 0; p < P; p++) {
            const vm_u4 kk = c[p] == cur ? kc : k[p], xx = c[p] == cur ? xc : x[p];
            const uint32_t v[4] = { xx.x, xx.y, xx.z, xx.w };
#pragma unroll
            for (int h = 0; h < 3; h++) {
                float s = 0.0f;
                s = v2_dot2(q[h].x, kk.x, s); s = v2_dot2(q[h].y, kk.y, s); s = v2_dot2(q[h].z, kk.z, s); s = v2_dot2(q[h].w, kk.w, s);
                s = v2_sum32(s)*g[h];
                s = c[p] >= 0 ? s : -1e38f;
                const float nr = fmaxf(ref[h], s);
                if (__builtin_amdgcn_ballot_w64(nr != ref[h]) != 0) {
                    rescale(h, v2_exp(ref[h] - nr));
                    ref[h] = nr;
                }
                const float e = v2_exp(s - ref[h]);
                S[h] += e;
#pragma unroll
                for (int d = 0; d < 4; d++) {
                    a[h][2*d]     = v2_mac_lo(v[d], e, a[h][2*d]);
                    a[h][2*d + 1] = v2_mac_hi(v[d], e, a[h][2*d + 1]);
                }
            }
            load(p, i + p + P);
        }
    }
    // the halves of the wave meet in LDS, accesses of one wave are ordered
    VM_L vm_f4 * const ac = (VM_L vm_f4 *) W + wave*(32*7);
    ac[l] = (vm_f4) { ref[0], ref[1], ref[2], 0.0f };
    asm volatile("" ::: "memory");
    {
        const vm_f4 ro = ac[l ^ 32];
        const float o[3] = { ro.x, ro.y, ro.z };
#pragma unroll
        for (int h = 0; h < 3; h++) {
            const float nr = fmaxf(ref[h], o[h]);
            rescale(h, v2_exp(ref[h] - nr));
            ref[h] = nr;
        }
    }
    asm volatile("" ::: "memory");
    VM_L vm_f4 * const o = ac + seg*7;
    if (half) {
#pragma unroll
        for (int h = 0; h < 3; h++) {
            o[2*h]     = (vm_f4) { a[h][0], a[h][1], a[h][2], a[h][3] };
            o[2*h + 1] = (vm_f4) { a[h][4], a[h][5], a[h][6], a[h][7] };
        }
        o[6] = (vm_f4) { S[0], S[1], S[2], 0.0f };
    }
    asm volatile("" ::: "memory");
    if (!half) {
        const uint64_t dst = A.x + F5_X_AC + (uint64_t) ((b*24 + hd)*64 + 2*seg)*16;
        const vm_f4 so = o[6];
#pragma unroll
        for (int h = 0; h < 3; h++) {
            vm_st16(dst + h*1024,      q4_pack4(o[2*h]     + (vm_f4) { a[h][0], a[h][1], a[h][2], a[h][3] }, to));
            vm_st16(dst + h*1024 + 16, q4_pack4(o[2*h + 1] + (vm_f4) { a[h][4], a[h][5], a[h][6], a[h][7] }, to));
        }
        if (seg < 3) {
            const float rr = seg == 0 ? ref[0] : seg == 1 ? ref[1] : ref[2], ss = seg == 0 ? S[0] + so.x : seg == 1 ? S[1] + so.y : S[2] + so.z;
            vm_st16(A.x + F5_X_PM + (b*24 + hd + seg)*16, q4_f3(rr, ss, 0.0f, to));
        }
    }
    q4_mark(A, il, 26);
}

// ---------------------------------------------------------------- full attention: sum of the partial results for own columns, gate

static __device__ __forceinline__ void f5_att3(const q4_args & A, q4_lds L, uint32_t ti, uint32_t to, int n) {
    Q4_OP("att3");
    constexpr int NK = 26, NA = NK*Q4_NB, N = NA + 2*Q4_NB, IT = (N + Q4_NT - 1)/Q4_NT;
    const int t = v2_tid(), l = t & 63, w = Q5_WAVE(), b = q4_bid(), c0 = f5_c0(b), nc = f5_c0(b + 1) - c0, h0 = c0 >> 6, h1 = (c0 + nc - 1) >> 6;
    VM_L vm_f4 * const AC = (VM_L vm_f4 *) (L + F5_L_W);                       // [26][64]
    VM_L v2_f2 * const PM = (VM_L v2_f2 *) (AC + NK*64);                       // [2][64]
    VM_L vm_f4 * const O  = (VM_L vm_f4 *) (PM + 128);                         // [26]
    q4_lsync(); // other waves still read the list of cells
    {
        const auto r = q4_rsrc(A.x, F5_X_SIZE);
        auto off = [&](int c) Q4_INL {
            if (c < NA) {
                const int k = c/Q4_NB, bb = c - k*Q4_NB, u = c0 + k;
                return k < nc ? F5_X_AC + (uint32_t) ((bb*24 + (u >> 6))*64 + (u & 63))*16 : Q4_NONE;
            }
            const int j = c - NA, hh = j/Q4_NB;
            return c < N && (hh == 0 || h1 > h0) ? F5_X_PM + (uint32_t) ((j - hh*Q4_NB)*24 + h0 + hh)*16 : Q4_NONE;
        };
        vm_u4 v[IT];
#pragma unroll
        for (int k = 0; k < IT; k++) {
            v[k] = q4_ld16(r, off(t + k*Q4_NT), 0);
        }
        const uint32_t tok = ti & 0xFFFF;
#pragma unroll
        for (int k = 0; k < IT; k++) {
            const int      c = t + k*Q4_NT;
            const uint32_t o = off(c);
            if (o != Q4_NONE) {
                vm_u4 x = v[k];
                if ((x.w >> 16) != tok) {
                    x = q4_wait(A.x + o, tok);
                }
                if (c < NA) {
                    const int u = c/Q4_NB;
                    AC[u*64 + c - u*Q4_NB] = q4_unpack4(x);
                } else {
                    const int hh = (c - NA)/Q4_NB;
                    PM[hh*64 + c - NA - hh*Q4_NB] = (v2_f2) { __uint_as_float(x.x), __uint_as_float(x.y) };
                }
            }
        }
    }
    q4_lsync();
    q4_mark(A, n, 27);
#pragma clang loop unroll(disable)
    for (int k = w; k < nc; k += 8) {
        const int   hh = ((c0 + k) >> 6) - h0;
        const bool  on = l < Q4_NB;
        const v2_f2 m  = on ? PM[hh*64 + l] : (v2_f2) { -1e30f, 0.0f };
        const float r  = vm_max16(m.x), M = fmaxf(fmaxf(vm_lane(r, 0), vm_lane(r, 16)), fmaxf(vm_lane(r, 32), vm_lane(r, 48)));
        const float f  = v2_exp(m.x - M), s = 1.0f/vm_sum64(f*m.y);
        const vm_f4 a  = (on ? AC[k*64 + l] : (vm_f4) { 0.0f, 0.0f, 0.0f, 0.0f })*f;
        const vm_f4 y  = { vm_sum64(a.x), vm_sum64(a.y), vm_sum64(a.z), vm_sum64(a.w) };
        if (l == 0) {
            O[k] = y*s*((VM_L const vm_f4 *) (L + F5_L_Z))[k];
        }
    }
    q4_lsync();
    if (w == 0 && l < nc) {
        const uint32_t tk = q5_tok(to);
        uint32_t q, d;
        q5_quant4(O[l], 0, q, d);
        f5_st16(A, l*16, F5_X_A + c0*16, (vm_u4) { q, d, 0, tk });
    }
    q4_mark(A, n, 28);
}

// ---------------------------------------------------------------- n-gram embedding: gated value and a dilated convolution of it

static __device__ __forceinline__ void f5_ngram(const q4_args & A, q4_lds L, const VM_C q4_ple & Y, float eps, uint32_t tb, uint64_t norm, uint32_t tn) {
    Q4_OP("ngram");
    const int t = v2_tid(), l = t & 63, w = Q5_WAVE(), b = q4_bid(), u0 = f5_u0(b), nu = f5_u0(b + 1) - u0;
    const uint64_t wv = Y.value, wk = Y.key, base = f5_min(wv, wk);
    const uint32_t ov = (uint32_t) (wv - base), ok = (uint32_t) (wk - base);
    const auto r8 = q4_rsrc(base, F5_ALL);
    auto load = [&](f5_slot & s, int i, int col, bool on) Q4_INL { // a unit of the value and its keys of the 4 streams
        const int j = i >> 2, u = j/5, k = j - 5*u, row = 4*(u0 + u) + (i & 3) + (k > 0 ? F5_E*(k - 1) : 0);
        f5_get8(r8, s, (k ? ok : ov) + row*2560u, (k ? ok + 10240u*2560u : ov + 2560u*2560u) + row*160u, col, on);
    };
    f5_slot s[4];
    f5_fill<160>(s, 20*nu, load);
    VM_L v2_u2 * const U = (VM_L v2_u2 *) (L + F5_L_U);
#pragma unroll
    for (int k = 0; k < 2; k++) {
        const int c = t + 512*k;
        if (c < F5_NU) {
            uint32_t q, d;
            q5_quant4(((const VM_G vm_f4 *) Y.emb)[c], 0, q, d);
            U[c] = (v2_u2) { q, d };
        }
    }
    __syncthreads();
    VM_L float * const P = (VM_L float *) (L + F5_L_QP), * const VL = (VM_L float *) (L + F5_L_V), * const G = (VM_L float *) (L + F5_L_Z);
    f5_flat<160, 16>(s, 20*nu, load, [&](const f5_slot & x) Q4_INL { return f5_dot8(x, (VM_L const vm_u4 *) U); }, P);
    q4_lsync();
    // waves 0..3: keys of a stream, 4: values; a lane has a row
    const bool on = l < 4*nu;
    const int  e  = w*F5_E + 4*u0 + l;
    const uint64_t ps = Y.ps + A.ds + (uint64_t) f5_tk(L, s_copy)*(10240*36) + (uint64_t) e*36;
    float r = 0.0f, nw = 0.0f, wc = 0.0f, h8 = 0.0f;
    vm_f4 h0 = { 0.0f, 0.0f, 0.0f, 0.0f }, h4 = h0, cw = h0;
    if (w < 5) {
        const float y = on ? f5_add<10>(P + ((5*(l >> 2) + (w < 4 ? 1 + w : 0))*4 + (l & 3))*10) : 0.0f;
        float f0 = y, f1 = 0.0f, f2 = 0.0f;
        if (w == 4) {
            VL[l] = y;
        } else {
            f5_res_load(L, w, norm, r, nw);
            if (on) {
                f1 = y*((const VM_G float *) Y.nk)[e]*r*((const VM_G float *) Y.nq)[e];
                f2 = r*r;
                wc = ((const VM_G float *) Y.nc)[e];
                cw = ((const VM_G vm_f4 *) Y.conv)[e];
                h0 = *(const VM_G vm_f4u *) ps;
                h4 = *(const VM_G vm_f4u *) (ps + 16);
                h8 = *(const VM_G float *) (ps + 32);
            }
        }
        f0 = vm_sum64(f0*f0);
        f1 = vm_sum64(f1);
        f2 = vm_sum64(f2);
        const uint32_t tk = q5_tok(tb), zo = l < Q4_NB ? l*16 : Q4_NONE, zs = F5_X_PL + w*1024;
        if (l == 0) {
            f5_st16(A, b*16, zs, (vm_u4) { __float_as_uint(f0), __float_as_uint(f1), __float_as_uint(f2), tk });
        }
        vm_u4 z = f5_ld(A, zo, zs);
        f5_poll<false>(A, z, zo, zs, tk, l < Q4_NB);
        const bool ok1 = l < Q4_NB;
        const float kk = vm_sum64(ok1 ? q5_f(z.x) : 0.0f), kx = vm_sum64(ok1 ? q5_f(z.y) : 0.0f), xx = vm_sum64(ok1 ? q5_f(z.z) : 0.0f);
        const float sc = kx*rsqrtf(kk/F5_E + eps)*rsqrtf(xx/F5_E + eps)/50.596442562694f;
        const float g  = q4_sigm(copysignf(sqrtf(fmaxf(fabsf(sc), 1e-6f)), sc)*(sc != 0.0f ? 1.0f : 0.0f));
        if (l == 0) {
            G[w] = w < 4 ? g : kk;
        }
    }
    q4_lsync();
    if (w < 4) {
        const float g = G[w], gv = (on ? VL[l] : 0.0f)*g, x = gv*rsqrtf(g*g*G[4]/F5_E + eps)*wc;
        const float y = q4_silu(cw.x*h0.x + cw.y*h0.w + cw.z*h4.z + cw.w*x);
        if (on) {
            r += gv + y;
            const uint64_t pd = Y.pd + A.dd + (uint64_t) e*36;
            *(VM_G vm_f4u *) pd        = (vm_f4) { h0.y, h0.z, h0.w, h4.x };
            *(VM_G vm_f4u *) (pd + 16) = (vm_f4) { h4.y, h4.z, h4.w, h8 };
            *(VM_G float *) (pd + 32)  = x;
        }
        f5_res(A, L, w, r, nw, true, tn, 0, 0);
    }
}

// ---------------------------------------------------------------- logits (2560 x rows): a wave takes two rows at a time

static __device__ __forceinline__ void f5_logits(const q4_args & A, q4_lds L, uint32_t ti) {
    Q4_OP("logits");
    const int t = v2_tid(), b = q4_bid(), l = t & 63, wv = b*8 + (t >> 6), np = (A.r1 - A.r0)/2;
    const int a0 = A.r0/2 + (int) ((int64_t) np*wv/(Q4_NB*8)), a1 = A.r0/2 + (int) ((int64_t) np*(wv + 1)/(Q4_NB*8)); // pairs
    const uint32_t M = A.vrows;
    const uint64_t y = (A.yh ? A.yh : A.y) + (int64_t) A.yo*4;
    const bool host = A.yh != 0;
    const auto r = q4_rsrc(A.wout, F5_ALL);
    VM_L const vm_u4 * const U = (VM_L const vm_u4 *) (L + F5_L_U);
    f5_slot s[2][5];
    auto col = [&](int i) Q4_INL { return i < 2 ? i*64 + l : i > 2 ? i*64 - 160 + l : l < 32 ? 128 + l : l - 32; };
    auto load = [&](f5_slot * p, int k) Q4_INL {
#pragma unroll
        for (int i = 0; i < 5; i++) {
            const uint32_t row = 2*k + (i > 2 || (i == 2 && l >= 32) ? 1 : 0);
            f5_get8(r, p[i], row*2560u, M*2560u + row*160u, col(i), k < a1);
        }
    };
    load(s[0], a0);
    load(s[1], a0 + 1);
    f5_take<320> X;
    X.ask(A, F5_X_M, F5_ON(320));
    f5_take_mixed(A, L, X, nullptr, q5_tok(ti));
    q4_lsync();
    float acc = 0.0f;
    for (int k = a0; k < a1; k += 2) {
#pragma unroll
        for (int p = 0; p < 2; p++) {
            float v0 = 0.0f, v1 = 0.0f;
#pragma unroll
            for (int i = 0; i < 5; i++) {
                s[p][i].col = col(i);
                const float f = f5_dot8(s[p][i], U);
                const bool  second = i > 2 || (i == 2 && l >= 32);
                v0 += second ? 0.0f : f;
                v1 += second ? f : 0.0f;
            }
            v0 = vm_sum64(v0);
            v1 = vm_sum64(v1);
            const int q = 2*((k + p - a0) & 31);
            acc = q == l ? v0 : q + 1 == l ? v1 : acc;
            load(s[p], k + p + 2);
        }
        if (((k - a0) & 31) == 30 || k + 2 >= a1) {
            const int i = 2*(a0 + ((k - a0) & ~31)) + l;
            if (i < 2*a1 && i < 2*(k + 2)) {
                if (host) {
                    asm volatile("global_store_dword %0, %1, off glc slc" :: "v"(y + (int64_t) i*4), "v"(acc) : "memory");
                } else {
                    ((VM_G float *) y)[i] = acc;
                }
            }
        }
    }
}

// ---------------------------------------------------------------- program

static __device__ __forceinline__ void f5_start(const f5_args & A, q4_lds L) {
    const int t = v2_tid();
    const VM_G int32_t * const tk = (const VM_G int32_t *) ((uint64_t) __builtin_amdgcn_kernarg_segment_ptr() + offsetof(q4_args, tk));
    if (t < (int) (sizeof(q4_tok)/4)) {
        ((VM_L int32_t *) (L + F5_L_TK))[t] = tk[t];
    }
    if (t == 0) {
        *(VM_L uint32_t *) (L + Q4_L_DEAD) = 0;
    }
    const float theta = q4_in(A).theta;
    if (t < 64 && theta != 0.0f) {
        const int   j  = t & 31, k = j % 3;
        const float th = (float) tk[t < 32 ? k : 4 + k]*powf(theta, (float) j);
        ((VM_L v2_f2 *) (L + F5_L_RT))[t] = (v2_f2) { cosf(th), sinf(th) };
    }
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const q4_upd u = A.up[k];
#pragma clang loop unroll(disable)
        for (int64_t i = t + 512*q4_bid(); i < u.n; i += 512*Q4_NB) {
            ((VM_G vm_u4 *) u.dst)[i] = ((const VM_G vm_u4 *) u.src)[i];
        }
    }
#pragma clang loop unroll(disable)
    for (int i = t + 512*q4_bid(); i < A.n_slot; i += 512*Q4_NB) { // slots of the experts that have changed
        const v2_u2 x = ((const VM_G v2_u2 *) A.slot_new)[i];
        ((VM_G uint32_t *) A.slot_tab)[x.x] = x.y;
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
}

#ifndef GCN_VM_HELPERS
static __global__ void __launch_bounds__(Q4_NT, 1) __attribute__((amdgpu_num_vgpr(128))) vm5_main(const f5_args A) {
    __shared__ __align__(16) uint8_t lds[Q4_LDS];
    if (!vm_enter(A.gate, (uint32_t *) lds)) {
        return;
    }
    __builtin_amdgcn_s_dcache_inv();
    __builtin_amdgcn_buffer_wbinvl1();
    const q4_lds L = (q4_lds) lds;
    const VM_C f5_layer * const prog = (const VM_C f5_layer *) (uint64_t) (A.L + A.nl + 2); // behind the inputs and the n-gram layer
    q4_way_out();
    f5_start(A, L);
    f5_first(A, L, prog[0].kind & F5_K_PLE ? 0 : prog[0].hc[0].norm);
    for (int n = 0; n < A.nl; n++) {
        const VM_C f5_layer & Y = prog[n];
        const bool attn = (Y.kind & F5_K_ATTN) != 0;
        const uint32_t T = A.tok0 + 2*n*Q4_OPS, U = T + Q4_OPS;
        if (Y.kind & F5_K_PLE) {
            f5_ngram(A, L, *(const VM_C q4_ple *) Y.ple, Y.eps, T - 2, Y.hc[0].norm, T);
        }
        const uint64_t tap = (A.tapm >> n) & 1 ? A.tap + (uint64_t) (F5_NU*16)*__builtin_popcount(A.tapm & ((1u << n) - 1)) : 0;
#pragma clang loop unroll(disable)
        for (int h = 0; h < 2; h++) {
            asm volatile("" : "+s"(h));
            const uint32_t H = T + h*Q4_OPS;
            f5_down(A, L, Y.eps, H, H + 1, f5_lay(Y).hc[h].down, f5_lay(Y).hc[h].inj, n | (h << 8));
            f5_up(A, L, H + 1, H + 2, f5_lay(Y).hc[h].up, h ? 0 : tap, n | (h << 8));
            if (h == 0) {
                if (attn) {
                    f5_att1(A, L, f5_lay(Y), T + 2, T + 3, n);
                    f5_att2(A, L, f5_lay(Y), T + 3, T + 5, T + 8, n);
                    f5_att3(A, L, T + 8, T + 4, n);
                } else {
                    f5_qkvz(A, L, f5_lay(Y), T + 2, T + 3, n);
                    f5_gdn(A, L, f5_lay(Y), T + 3, T + 4, n);
                }
                f5_out(A, L, f5_lay(Y).out, Y.eps, !attn, T + 4, T + 1, Y.hc[1].norm, Y.hc[0].dump, U, n);
            } else {
                f5_router(A, L, f5_lay(Y), U + 2, U + 3, n);
                f5_exp1(A, L, f5_lay(Y), U + 2, U + 3, U + 4, n);
                const bool last = n + 1 == A.nl, ple = !last && (prog[n + 1].kind & F5_K_PLE) != 0;
                f5_exp2(A, L, f5_lay(Y), U + 4, U + 1, last ? A.hd.norm : ple ? 0 : prog[n + 1].hc[0].norm, last ? A.out : Y.hc[1].dump, last ? A.hout : 0, U + Q4_OPS, n);
            }
        }
    }
    if (A.hd.norm) {
        const uint32_t T = A.tok0 + 2*A.nl*Q4_OPS;
        f5_down(A, L, prog[0].eps, T, T + 1, A.hd.down, 0, A.nl);
        f5_up(A, L, T + 1, A.xt, A.hd.up, 0, A.nl);
        f5_logits(A, L, A.xt);
    }
    q4_done(A);
}
#endif
