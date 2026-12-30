#pragma once
// One token of deepseek41 through all layers, one launch on each of four cards, 60 blocks with a CU each.
// A card owns 1280 of the 5120 dimensions: that part of the residual streams and these rows of the matrices around it, 16 heads, its experts.
// A block owns 5 or 6 units of 4 dimensions, they stay in LDS. Every vector goes to all cards: a unit is 4 x int8 and their scale, whose low
// byte is the token of the layer, so whoever needs it polls. Cards of a pair write to each other, the others get it through host memory of
// their node, where a few waves of each card fetch it.
#define V2_SPIN (1u << 22)
#define Q4_SPINS 4095 // the flag is in host memory: reads of one address queue up, 480 waves take 100 us and more
#define GCN_VM_HELPERS
#include "gcn-vm5-kernel.cuh"
#include "gcn-iq-kernel.cuh"
#include "gcn-ds1.cuh"
#include "gcn-nsp.cuh"

#define DS_INL __attribute__((always_inline))

struct ds_args : q4_args { // of the base: x, abort, stop, fin, done, fin_last, run
    const ds_layer * prog;
    uint64_t xm;                            // exchange area of the other card of the pair
    uint64_t hx[2];                         // host memory: the area that this pair reads, that of the other pair
    uint64_t embd;                          // host memory: embedding of the token
    uint64_t eng[DS_ENG];                   // host memory: rows of the n-gram tables [6144], 0: none
    uint64_t norms;                         // norm weights [2*layers + 1][60][24]
    uint64_t cs;                            // host memory: cos, sin [3][32][2]
    uint64_t wout;                          // Q8_0 32320 x 5120
    uint64_t logits;                        // host memory, 0: not needed
    uint64_t dump, dumpi;                   // host memory: streams behind every half layer, experts; 0: none
    uint64_t far;                           // room for the shares from host memory
    uint64_t cpu[2];                        // of n shares of a node its CPU takes the last cpu[n], 4 bits each
    int32_t  k, nlay;
    uint32_t seq;                           // number of the launch, not 0
    int32_t  pos, cell;                     // of the token, its row in the window cache
    int32_t  vis[DS_SRC];                   // visible compressed rows, with the new one
    int32_t  row[DS_SRC];                   // the row that this token completes, -1: none
    int32_t  srow[DS_SRC];                  // row of the compressor state for this token
};
#define DS_FN  static __device__ __forceinline__
// the way out has to be within 128 KB of the polls: it is there more than once, the last one before a use counts
#ifndef DS_CODE
#define DS_CODE 24                          // KB of code that a few waves read ahead at the start of a part
#endif
// whole pages before the label at the end of the kernel only: behind the program nothing is mapped
static __device__ __forceinline__ void ds_code() {
    uint64_t p, e;
    asm volatile("s_getpc_b64 %0" : "=s"(p));
    asm volatile("s_getpc_b64 vcc\n\ts_add_u32 vcc_lo, vcc_lo, q4_at_ds_end@rel32@lo+4\n\t"
        "s_addc_u32 vcc_hi, vcc_hi, q4_at_ds_end@rel32@hi+12\n\ts_mov_b64 %0, vcc" : "=s"(e) :: "vcc", "scc");
    const uint32_t i = __builtin_amdgcn_readfirstlane(blockIdx.x*(Q4_NT/64) + (threadIdx.x >> 6)) - 8*30;
    p = (p & ~63ull) + (uint64_t) i*4096;
    if (i < DS_CODE/4 && p + 4096 <= e) {
        asm volatile("global_load_ubyte v127, %0, %1\n\ts_waitcnt vmcnt(0)" :: "v"((uint32_t) ((threadIdx.x & 63)*64)), "s"(p) : "v127", "memory");
    }
}
#define DS_PART(name) Q4_OP(name); q4_way_out(); ds_code()

enum : int { // LDS
    D_H   = 0,                          // residual [4][24]
    D_NW  = D_H + 384,                  // norm weights of the own dimensions [81][24]
    D_RT  = D_NW + 81*96,               // cos, sin [3][32]: window, compressed rows, the row that this token completes
    D_PRE = D_RT + 768,                 // weights of the streams for the next input
    D_MX  = D_PRE + 16,                 // of the half layer: pre [4], post [4], comb [16], 1/rms of its input
    D_K   = D_MX + 112,                 // key of this token, fp16 [512]
    D_NR  = D_K + 1024,                 // the new compressed row, fp16 [640]
    D_Y   = D_NR + 1280,                // output of the half layer [24]
    D_ID  = D_Y + 96,                   // experts [6], weights [6]
    D_BL  = D_ID + 48,                  // blocks of 8 compressed rows to pick from: number, then 16 bits for each of the own ones
    D_W   = 12544,                      // work area, up to Q4_L_DEAD
    // rows of the experts
    D_TB  = D_W,                        // bias [384], places [384], cards [384 bytes]
    D_SH  = D_TB + 3456,                // hidden units of the shared expert
    D_GD  = D_SH + 4608,                // table of down
    D_GR  = D_GD + 8192,                // table of gate and up
    D_XI  = D_GR + 8192,                // input: int8 [5120], a scale for 32 values [160]
    D_FU  = D_XI + 5760,                // input as units, and the sums
    D_FP  = D_FU + 10240,
    D_HU  = D_GR,                       // hidden units of the experts
    D_HP  = D_HU + 27648,
};
static constexpr int DS_BLOCKS = 2048; // of the rows, that an index layer picks for the ones behind it
static_assert(D_BL + 4 + 1024 <= D_W && D_FP + 4096 <= Q4_L_DEAD && D_HP + 2560 <= Q4_L_DEAD, "");

#ifdef GCN
#ifdef DS_PROF
#define DS_MARKS 24
#define ds_mark(A, n, id) do { q4_lsync(); if (ds_wave() == 0) { uint64_t t_; \
    asm volatile("s_memrealtime %0\n\ts_waitcnt lgkmcnt(0)\n\ts_store_dwordx2 %0, %1, 0x0" : "=&s"(t_) : "s"((uint64_t) A.prof + (uint32_t) ((((n)*DS_MARKS + (id))*Q4_NB + q4_bid())*8)) : "memory"); } } while (0)
// a value of one wave, without a barrier; id 0: the time
#define ds_note(A, n, id, v) ds_note_((uint64_t) (A).prof + (uint32_t) ((((n)*DS_MARKS + (id))*Q4_NB + q4_bid())*8), v)
static __device__ __forceinline__ void ds_note_(uint64_t p, uint32_t v) {
    uint32_t lo = __builtin_amdgcn_readfirstlane((uint32_t) p), hi = __builtin_amdgcn_readfirstlane((uint32_t) (p >> 32)), x = __builtin_amdgcn_readfirstlane(v);
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_mov_b32 vcc_lo, %0\n\ts_mov_b32 vcc_hi, 0\n\ts_cmp_eq_u32 vcc_lo, 0\n\ts_cbranch_scc0 1f\n\ts_memrealtime vcc\n\ts_waitcnt lgkmcnt(0)\n1:\n\t"
        "s_store_dwordx2 vcc, %1, 0x0" :: "s"(x), "s"(((uint64_t) hi << 32) | lo) : "vcc", "scc", "m0", "memory");
}
#define ds_step(id) do { if (ds_wave() == 0) { ds_note(A, (tok + 254 - A.seq*41 % 255) % 255, id, 0); } } while (0)
#else
#define ds_step(id)
#define ds_mark(A, n, id)
#endif
typedef VM_L vm_f4 * ds_lf4;
typedef VM_L vm_u4 * ds_lu4;

DS_FN int ds_part(int n, int b) { return n*b/Q4_NB; }
DS_FN int ds_wave() { return __builtin_amdgcn_readfirstlane(v2_tid() >> 6); }
DS_FN float ds_sum64(float x) {
    x = vm_sum16(x);
    return __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(x), 0)) + __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(x), 16)) +
           __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(x), 32)) + __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(x), 48));
}
DS_FN void ds_st8(uint64_t p, uint32_t x, uint32_t y) {
    asm volatile("" : "+v"(x), "+v"(y)); // or half of the pair lives through the whole kernel
    asm volatile("global_store_dwordx2 %0, %1, off glc slc\n\ts_nop 0" :: "v"(p), "v"((v2_u2) { x, y }) : "memory");
}
DS_FN vm_u4 ds_get(uint64_t p) { return *(const VM_G vm_u4 *) p; }
DS_FN const VM_C ds_layer & ds_lay(const VM_C ds_layer & y) {
    uint64_t p = (uint64_t) &y;
    asm volatile("" : "+s"(p));
    return *(const VM_C ds_layer *) p;
}
// to all cards; HOST: the CPU needs it too
template <bool HOST = false> DS_FN void ds_send16(const ds_args & A, uint32_t off, vm_u4 v) {
    vm_st16(A.x + off, v);
    vm_st16(A.xm + off, v);
    vm_st16(A.hx[1] + off, v);
    if (HOST) {
        vm_st16(A.hx[0] + off, v);
    }
}
template <bool HOST = false> DS_FN void ds_send8(const ds_args & A, uint32_t off, uint32_t x, uint32_t y) {
    ds_st8(A.x + off, x, y);
    ds_st8(A.xm + off, x, y);
    ds_st8(A.hx[1] + off, x, y);
    if (HOST) {
        ds_st8(A.hx[0] + off, x, y);
    }
}
// again until the token is there; the token stays. W: words to look at, 2: y and w, 1: w, 0: y
// A wave asks with one lane until that one has its data, then with all: polls of 30000 lanes keep the code and the weights waiting
template <int W, int PLACE> DS_FN uint32_t ds_poll(vm_u4 & v, uint64_t p, uint32_t tok, bool on) {
    uint32_t spin = 0;
    bool     full = true;
    for (;;) {
        const bool     miss = on && ((W != 0 && (v.w & 0xFF) != tok) || (W != 1 && (v.y & 0xFF) != tok));
        const uint64_t m    = __builtin_amdgcn_ballot_w64(miss);
        if (m == 0) {
            break;
        }
        const bool go = miss && (full || q4_mbcnt(m) == 0);
        if (go) {
            v = vm_ld16(p);
        }
        full = __builtin_amdgcn_ballot_w64(go && ((W != 0 && (v.w & 0xFF) != tok) || (W != 1 && (v.y & 0xFF) != tok))) == 0;
        if (__builtin_expect((++spin & Q4_SPINS) == 0, 0)) {
            q4_look_up<PLACE>(spin);
        }
    }
    return spin;
}
// N chunks of which every card has sent a quarter: a wave of W blocks from b0 on gets the half of the other pair
template <int N, bool TWO, int PLACE> DS_FN void ds_relay(const ds_args & A, uint32_t off, uint32_t tok, int b0) {
    constexpr int W = (N/2 + 63)/64;
    const int i = q4_bid() - b0;
    if (i >= 0 && i < W && ds_wave() == 7) {
        const int      c  = i*64 + (v2_tid() & 63);
        const bool     on = c < N/2;
        const uint32_t o  = off + (uint32_t) ((on ? c : 0) + (A.k < 2 ? N/2 : 0))*16;
        vm_u4 v = vm_ld16(A.hx[0] + o);
        const uint32_t n = ds_poll<TWO ? 2 : 1, PLACE>(v, A.hx[0] + o, tok, on);
        if (on) {
            vm_st16(A.x + o, v);
        }
#ifdef DS_PROF
        if (PLACE == 1021) {
            const uint32_t il = (tok + 254 - A.seq*41 % 255) % 255;
            ds_note(A, il, 19, 0); ds_note(A, il, 20, n + 1);
        }
#else
        (void) n;
#endif
    }
}
// N chunks to put(chunk, is there, words)
template <int N, bool TWO, int PLACE, class PU> DS_FN void ds_take(const ds_args & A, uint32_t off, uint32_t tok, const PU & put) {
    constexpr int IT = (N + Q4_NT - 1)/Q4_NT;
    const uint64_t x = A.x + off;
    vm_u4 v[IT];
#pragma unroll
    for (int k = 0; k < IT; k++) {
        const int c = v2_tid() + k*Q4_NT;
        v[k] = q4_ld16(q4_rsrc(x, N*16), (uint32_t) c*16, 0);
    }
#pragma unroll
    for (int k = 0; k < IT; k++) {
        const int  c  = v2_tid() + k*Q4_NT;
        const bool on = c < N;
        const uint32_t n = ds_poll<TWO ? 2 : 1, PLACE>(v[k], x + (uint32_t) (on ? c : 0)*16, tok, on);
#ifdef DS_PROF
        if (PLACE == 1022 && k == 0 && ds_wave() == 0) {
            const uint32_t il = (tok + 254 - A.seq*41 % 255) % 255;
            ds_note(A, il, 21, 0); ds_note(A, il, 22, n + 1);
        }
#else
        (void) n;
#endif
        v[k].w &= 0xFFFFFF00u;
        if (TWO) {
            v[k].y &= 0xFFFFFF00u;
        }
        put(c, on, v[k]);
    }
}
#define DS_TO(P) [&](int c, bool on, vm_u4 v) DS_INL { if (on) { ((ds_lu4) (L + (P)))[c] = v; } }

DS_FN float ds_swiglu(float g, float u, float lim) {
    g = fminf(g, lim);
    return g*q4_sigm(g)*fmaxf(fminf(u, lim), -lim);
}
// a quad of lanes has 4 values: unit for its first lane
DS_FN void ds_unit(float x, uint32_t tok, uint32_t & q, uint32_t & d) { q5_quant(x, tok, q, d); }

// 8 weights in fp16 and two units
DS_FN float ds_doth(const f5_slot & s, VM_L const vm_u4 * U) {
    const vm_u4 x = U[s.col];
    auto four = [](uint32_t w0, uint32_t w1, uint32_t q) DS_INL {
        float a = v2_mac_lo(w0, (float) (int8_t) (q & 0xFF), 0.0f);
        a = v2_mac_hi(w0, (float) (int8_t) ((q >> 8) & 0xFF), a);
        a = v2_mac_lo(w1, (float) (int8_t) ((q >> 16) & 0xFF), a);
        return v2_mac_hi(w1, (float) (int8_t) (q >> 24), a);
    };
    return four(s.w.x, s.w.y, x.x)*q5_f(x.y) + four(s.w.z, s.w.w, x.z)*q5_f(x.w);
}
// and 8 floats
DS_FN float ds_dotf(vm_u4 w, vm_f4 a, vm_f4 b) {
    float s = v2_mac_lo(w.x, a.x, 0.0f);
    s = v2_mac_hi(w.x, a.y, s); s = v2_mac_lo(w.y, a.z, s); s = v2_mac_hi(w.y, a.w, s);
    s = v2_mac_lo(w.z, b.x, s); s = v2_mac_hi(w.z, b.y, s); s = v2_mac_lo(w.w, b.z, s);
    return v2_mac_hi(w.w, b.w, s);
}
// n rows of KC chunks of 16 weights in Q8_0, row(i): its number, M: rows of the matrix
template <int KC, class RW> DS_FN void ds_rows8(uint64_t w, uint32_t M, int n, VM_L const vm_u4 * U, VM_L float * P, const RW & row, bool go, f5_slot * s) {
    auto load = [&](f5_slot & s, int i, int col, bool on) DS_INL {
        constexpr uint32_t B = ggml_cuda_repack_nsp(KC/2); // blocks from row to row, some widths have one more
        const uint32_t r = on ? row(i) : 0;
        f5_get8(q4_rsrc(w, F5_ALL), s, r*(B*32), M*(B*32) + r*(B*2), col, on);
    };
    if (!go) {
#pragma unroll
        for (int p = 0; p < 4; p++) {
            f5_any(s[p]);
        }
        f5_fill<KC>(s, n, load);
        return;
    }
    f5_flat<KC, 16>(s, n, load, [&](const f5_slot & s) DS_INL { return f5_dot8(s, U); }, P);
}
// the same for fp16, chunks of 8 weights
template <int KC, class DT> DS_FN void ds_rows16(uint64_t w, int r0, int n, VM_L float * P, const DT & dot) {
    f5_slot s[4];
#pragma unroll
    for (int p = 0; p < 4; p++) {
        f5_any(s[p]);
    }
    auto load = [&](f5_slot & s, int i, int col, bool on) DS_INL { s.w = q4_ld16(q4_rsrc(w, F5_ALL), on ? (uint32_t) (r0 + i)*(KC*16) + col*16 : Q4_NONE, 0); };
    f5_fill<KC>(s, n, load);
    f5_flat<KC, 16>(s, n, load, dot, P);
}

// ---------------------------------------------------------------- ends of a half layer

// input of the half layer: weighted streams times the norm weight, to all; sums for the norms and the weights of its end to the card
DS_FN void ds_push(const ds_args & A, q4_lds L, uint64_t hcw, int sub, uint32_t area, uint32_t parts, uint32_t tok, bool host) {
    Q4_OP("push");
    const int t = v2_tid(), b = q4_bid(), u0 = ds_part(DS_U, b), n = 4*(ds_part(DS_U, b + 1) - u0);
    VM_L const float * const H = (VM_L const float *) (L + D_H), * const pre = (VM_L const float *) (L + D_PRE);
    VM_L float * const P = (VM_L float *) (L + D_W), * const S = P + 576;
    vm_u4 w[2];
#pragma unroll
    for (int k = 0; k < 2; k++) {
        const int c = t + 512*k;
        w[k] = q4_ld16(q4_rsrc(hcw + (uint64_t) b*9216, hcw ? 9216u : 0u), (uint32_t) c*16, 0);
    }
    if (t < 24) {
        float cur = 0.0f, hh = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; h++) {
            const float x = t < n ? H[h*24 + t] : 0.0f;
            cur += x*pre[h];
            hh  += x*x;
        }
        S[t]      = cur*cur;
        S[24 + t] = hh;
        uint32_t q, d;
        ds_unit(cur*((VM_L const float *) (L + D_NW))[sub*24 + t], tok, q, d);
        if ((t & 3) == 0 && t < n) {
            const uint32_t o = area + (uint32_t) (A.k*DS_U + u0 + (t >> 2))*8;
            ds_send8(A, o, q, d);
            if (host) {
                ds_st8(A.hx[0] + o, q, d);
            }
        }
    }
#pragma unroll
    for (int k = 0; k < 2; k++) {
        const int c = t + 512*k;
        if (c < 576) {
            const int r = c/24, j = c - r*24, h = j/6;
            P[c] = hcw ? q4_dot4(__builtin_bit_cast(vm_f4, w[k]), *(VM_L const vm_f4 *) (H + h*24 + (j - h*6)*4)) : 0.0f;
        }
    }
    q4_lsync();
    if (t < 28) {
        float m = 0.0f;
        const bool own = t < 24;
#pragma unroll
        for (int j = 0; j < 6; j++) {
            m += q5_add4(*(VM_L const vm_f4 *) ((own ? P + t*24 : S + ((t - 24) & 1)*24) + j*4));
        }
        m = t < 26 ? m : 0.0f;
        const vm_f4 v = q5_quad4(m);
        if ((t & 3) == 0) {
            vm_st16(A.x + parts + (uint32_t) (b*DS_J + (t >> 2))*16, q5_f4(v, tok));
        }
    }
    q4_lsync();
}
// J chunks of every block to their sums, to all
template <int J> DS_FN void ds_reduce(const ds_args & A, uint32_t parts, uint32_t area, uint32_t tok, int b0) {
    const int j = q4_bid() - b0;
    if (j >= 0 && j < J && ds_wave() == 6) {
        const int      l  = v2_tid() & 63;
        const bool     on = l < Q4_NB;
        const uint64_t p  = A.x + parts + (uint32_t) ((on ? l : 0)*J + j)*16;
        vm_u4 v = vm_ld16(p);
        ds_poll<1, 11>(v, p, tok, on);
        v.w &= 0xFFFFFF00u;
        vm_f4 f = __builtin_bit_cast(vm_f4, v);
        f = on ? f : (vm_f4) { 0.0f, 0.0f, 0.0f, 0.0f };
        const vm_f4 s = { ds_sum64(f.x), ds_sum64(f.y), ds_sum64(f.z), ds_sum64(f.w) };
        if (l == 0) {
            ds_send16(A, area + (uint32_t) (A.k*J + j)*16, q5_f4(s, tok));
        }
    }
}
// weights of the streams from these sums
DS_FN void ds_mixes(const ds_args & A, q4_lds L, const VM_C ds_layer & Y, int half, uint32_t area, uint32_t tok, int at) {
    Q4_OP("mixes");
    const int t = v2_tid();
    ds_lf4 const G = (ds_lf4) (L + at);
    VM_L float * const M = (VM_L float *) (L + D_MX);
    ds_take<4*DS_J, false, 12>(A, area, tok, [&](int c, bool on, vm_u4 v) DS_INL { if (on) { G[c] = __builtin_bit_cast(vm_f4, v); } });
    q4_lsync();
    if (t < 7) {
        const vm_f4 s = G[t] + G[7 + t] + G[14 + t] + G[21 + t];
        G[28 + t] = s;
    }
    q4_lsync();
    if (t < 64) {
        VM_L const float * const S = (VM_L const float *) (G + 28);
        const float ss = S[24], hh = S[25], inv = 1.0f/sqrtf(hh*(1.0f/20480.0f) + DS_EPS);
        const int   j  = t < 24 ? t : 0, c = (t - 8) & 15;
        const float v  = S[j]*inv*Y.hcs[half][j < 4 ? 0 : j < 8 ? 1 : 2] + Y.hcb[half][j], s = q4_sigm(v);
        if (t < 8) {
            M[t] = t < 4 ? s + DS_HC_EPS : 2.0f*s;
        }
        if (t == 8) {
            M[24] = 1.0f/sqrtf(ss*(1.0f/5120.0f) + DS_EPS);
        }
        // lanes 16..31: comb, a quad is a source
        const int   e = 8 + (t & 15);
        float x = S[e]*inv*Y.hcs[half][2] + Y.hcb[half][e];
        float m = fmaxf(x, vm_dppf<0xB1>(x));
        m = fmaxf(m, vm_dppf<0x4E>(m));
        x = v2_exp(x - m);
        x = x*__builtin_amdgcn_rcpf(q4_sum4(x)) + DS_HC_EPS;
        x *= __builtin_amdgcn_rcpf(q5_quads(x) + DS_HC_EPS);
#pragma clang loop unroll(disable)
        for (int i = 1; i < DS_SINK; i++) {
            x *= __builtin_amdgcn_rcpf(q4_sum4(x) + DS_HC_EPS);
            x *= __builtin_amdgcn_rcpf(q5_quads(x) + DS_HC_EPS);
        }
        if (t >= 16 && t < 32) {
            M[8 + (t & 15)] = x;
        }
        (void) c;
    }
    q4_lsync();
}
// the streams take the output D_Y
DS_FN void ds_post(const ds_args & A, q4_lds L, int sub) {
    const int t = v2_tid();
    VM_L float * const H = (VM_L float *) (L + D_H);
    VM_L const float * const M = (VM_L const float *) (L + D_MX);
    if (t < 128) {
        const int h = t >> 5, i = t & 31;
        float x = 0.0f;
        if (i < 24) {
            x = M[4 + h]*((VM_L const float *) (L + D_Y))[i];
#pragma unroll
            for (int s = 0; s < 4; s++) {
                x += M[8 + h + 4*s]*H[s*24 + i];
            }
        }
        q4_lsync();
        if (i < 24) {
            H[h*24 + i] = x;
        }
        if (t < 4) {
            ((VM_L float *) (L + D_PRE))[t] = M[t];
        }
        const int b = q4_bid(), u0 = ds_part(DS_U, b), n = 4*(ds_part(DS_U, b + 1) - u0);
        if (A.dump && i < n) {
            ((VM_G float *) A.dump)[(sub*4 + h)*5120 + A.k*1280 + 4*u0 + i] = x;
        }
    } else {
        q4_lsync();
    }
    q4_lsync();
}

// ---------------------------------------------------------------- n-gram embedding in front of a layer

DS_FN void ds_engram_copy(const ds_args & A, uint32_t tok) { // rows from host memory to units
    const int b = q4_bid(), e = b/12, l = v2_tid() & 63;
    if (e < DS_ENG && A.eng[e < DS_ENG ? e : 0] && ds_wave() == 5) {
        const int   c = (b - e*12)*64 + l;
        const uint64_t p = A.eng[e] + (uint64_t) c*32;
        const vm_f4 f0 = __builtin_bit_cast(vm_f4, vm_ld16(p)), f1 = __builtin_bit_cast(vm_f4, vm_ld16(p + 16));
        uint32_t q0, d0, q1, d1;
        q5_quant4(f0, tok, q0, d0);
        q5_quant4(f1, tok, q1, d1);
        vm_st16(A.x + DS_X_E + (uint32_t) (e*768 + c)*16, (vm_u4) { q0, d0, q1, d1 });
    }
}
DS_FN void ds_engram(const ds_args & A, q4_lds L, const VM_C ds_layer & Y, uint32_t t0, uint32_t tok) {
    DS_PART("engram");
    const int t = v2_tid(), b = q4_bid(), u0 = ds_part(DS_U, b), nd = 4*(ds_part(DS_U, b + 1) - u0), n = 5*nd;
    VM_L float * const P = (VM_L float *) (L + D_W + 12288), * const V = (VM_L float *) (L + D_W + 12288 + 13312), * const H = (VM_L float *) (L + D_H);
    f5_slot s[4];
    auto row = [&](int i) DS_INL { const int k = i/nd; return (uint32_t) (k*1280 + 4*u0 + i - k*nd); };
    ds_rows8<384>(Y.eg, 6400, n, (ds_lu4) (L + D_W), P, row, false, s);
    ds_take<768, true, 13>(A, DS_X_E + (uint32_t) Y.engram*768*16, t0, DS_TO(D_W));
    q4_lsync();
    q4_check_dead();
    ds_rows8<384>(Y.eg, 6400, n, (ds_lu4) (L + D_W), P, row, true, s);
    q4_lsync();
    if (t < 120) {
        V[(t/nd)*24 + t%nd] = t < n ? f5_add<24>(P + t*24) : 0.0f;
        if (t >= n) {
            V[96 + 24*(t >= n)] = 0.0f;
        }
    }
    q4_lsync();
    VM_L float * const Q = V + 144; // [4 streams][3][24]
    if (t < 128) {
        const int h = t >> 5, i = t & 31;
        if (i < 24) {
            const bool  on = i < nd;
            const float k  = on ? V[h*24 + i] : 0.0f, x = on ? H[h*24 + i] : 0.0f, g = on ? ((const VM_G float *) Y.egate)[h*5120 + A.k*1280 + 4*u0 + i] : 0.0f;
            Q[(h*3 + 0)*24 + i] = k*k;
            Q[(h*3 + 1)*24 + i] = x*x;
            Q[(h*3 + 2)*24 + i] = k*x*g;
        }
    }
    q4_lsync();
    if (t < 12) {
        float m = 0.0f;
#pragma unroll
        for (int j = 0; j < 6; j++) {
            m += q5_add4(*(VM_L const vm_f4 *) (Q + t*24 + j*4));
        }
        const vm_f4 v = q5_quad4(m);
        if ((t & 3) == 0) {
            vm_st16(A.x + DS_X_PG + (uint32_t) (b*3 + (t >> 2))*16, q5_f4(v, tok));
        }
    }
    ds_reduce<3>(A, DS_X_PG, DS_X_G, tok, 20);
    ds_relay<12, false, 14>(A, DS_X_G, tok, 30);
    ds_take<12, false, 15>(A, DS_X_G, tok, [&](int c, bool on, vm_u4 v) DS_INL { if (on) { ((ds_lu4) Q)[c] = v; } });
    q4_lsync();
    if (t < 128 && (t & 31) < nd) {
        const int h = t >> 5, i = t & 31;
        auto sum = [&](int j) DS_INL { return Q[j] + Q[12 + j] + Q[24 + j] + Q[36 + j]; };
        const float kk = sum(h*3), hh = sum(h*3 + 1), x = sum(h*3 + 2);
        const float dot = x/(sqrtf(kk*(1.0f/5120.0f) + DS_EPS)*sqrtf(hh*(1.0f/5120.0f) + DS_EPS))*0.0139754249f; // 1/sqrt(5120)
        const float g   = q4_sigm(copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot));
        H[h*24 + i] += V[96 + i]*g;
    }
    q4_lsync();
}

// ---------------------------------------------------------------- attention

DS_FN vm_f4 ds_rot(vm_f4 v, vm_f4 r, float s) { // two pairs, r: cos, sin of each; s = -1: back
    return (vm_f4) { v.x*r.x - s*v.y*r.y, s*v.x*r.y + v.y*r.x, v.z*r.z - s*v.w*r.w, s*v.z*r.w + v.w*r.z };
}
DS_FN v2_u2 ds_half4(vm_f4 x) { return (v2_u2) { vm_f2h(x.x) | (vm_f2h(x.y) << 16), vm_f2h(x.z) | (vm_f2h(x.w) << 16) }; }

// reduced query and key, on some layers the two inputs of a compressed row and the weights of the index heads
DS_FN void ds_a2(const ds_args & A, q4_lds L, const VM_C ds_layer & Y, uint32_t tok) {
    DS_PART("a2");
    const int t = v2_tid(), b = q4_bid(), v0 = ds_part(DS_R, b), n = 4*(ds_part(DS_R, b + 1) - v0);
    ds_lu4 const U = (ds_lu4) (L + D_W);
    VM_L float * const P = (VM_L float *) (L + D_W + 10240);
    f5_slot s[4];
    auto row = [&](int i) DS_INL { return (uint32_t) (4*v0 + i); };
    ds_rows8<320>(Y.wa, 4*DS_R, n, U, P, row, false, s);
    ds_relay<640, true, 21>(A, DS_X_A, tok, 0);
    ds_take<640, true, 22>(A, DS_X_A, tok, DS_TO(D_W));
    q4_lsync();
    ds_step(19);
    q4_check_dead();
    ds_rows8<320>(Y.wa, 4*DS_R, n, U, P, row, true, s);
    q4_lsync();
    ds_step(20);
    if (t < n) {
        const vm_f4 v = q5_quad4(f5_add<20>(P + t*20));
        if ((t & 3) == 0) {
            ds_send16(A, DS_X_R + (uint32_t) (A.k*DS_R + v0 + (t >> 2))*16, q5_f4(v, tok));
        }
    }
    ds_step(21);
    if (Y.nc > 0) { // fp16: 32 units of the values, 32 of the scores
        const int c0 = ds_part(Y.nc, b), m = 4*(ds_part(Y.nc, b + 1) - c0);
        q4_lsync();
        if (m > 0) {
            ds_rows16<640>(Y.cw, 4*c0, m, P, [&](const f5_slot & s) DS_INL { return ds_doth(s, U); });
        }
        q4_lsync();
        if (t < m) {
            const vm_f4 v = q5_quad4(f5_add<40>(P + t*40));
            if ((t & 3) == 0) {
                const int c = c0 + (t >> 2);
                ds_send16(A, (c < 32 ? DS_X_CV + (uint32_t) (A.k*32 + c)*16 : DS_X_CS + (uint32_t) (A.k*32 + c - 32)*16), q5_f4(v, tok));
            }
        }
    }
    if (Y.choose) {
        q4_lsync();
        if (b >= 58) {
            ds_rows16<640>(Y.iw, (b - 58)*4, 4, P, [&](const f5_slot & s) DS_INL { return ds_doth(s, U); });
        }
        q4_lsync();
        if (b >= 58 && t < 4) {
            const vm_f4 v = q5_quad4(f5_add<40>(P + t*40));
            if (t == 0) {
                ds_send16(A, DS_X_W + (uint32_t) (A.k*2 + b - 58)*16, q5_f4(v, tok));
            }
        }
    }
    ds_step(22);
    ds_reduce<DS_J>(A, DS_X_PA, DS_X_MA, tok, 10);
    q4_lsync();
}

// the new compressed row: two tokens or one, its index key
DS_FN void ds_comp(const ds_args & A, q4_lds L, const VM_C ds_layer & Y, uint32_t tok) {
    DS_PART("comp");
    const int t = v2_tid(), b = q4_bid();
    ds_lf4 const C = (ds_lf4) (L + D_W + 24576); // 512 values
    VM_L float * const S = (VM_L float *) (L + D_W + 24576 + 2048), * const P = S + 32;
    const float r = ((VM_L const float *) (L + D_MX))[24];
    const bool two = Y.ratio == 2, full = A.row[Y.src] >= 0;
    vm_f4 v = { 0.0f, 0.0f, 0.0f, 0.0f }, s = v, v0 = v, s0 = v;
    if (t < 128) {
        v0 = two ? __builtin_bit_cast(vm_f4, ds_get(Y.cst + t*16)) : v0;
        s0 = two ? __builtin_bit_cast(vm_f4, ds_get(Y.cst + 2048 + t*16)) : s0;
    }
    ds_take<128, false, 23>(A, DS_X_CV, tok, [&](int, bool on, vm_u4 x) DS_INL { if (on) { v = __builtin_bit_cast(vm_f4, x)*r; } });
    if (two) {
        ds_take<128, false, 24>(A, DS_X_CS, tok, [&](int, bool on, vm_u4 x) DS_INL { if (on) { s = __builtin_bit_cast(vm_f4, x)*r; } });
    }
    if (!full) { // the first one of a pair waits for the other
        if (t < 128 && b == 7) {
            *(VM_G vm_f4 *) (Y.cst + t*16) = v;
            *(VM_G vm_f4 *) (Y.cst + 2048 + t*16) = s;
            if (Y.gkv) {
                *(VM_G vm_f4 *) (Y.gkv + (uint64_t) A.srow[Y.src]*2048 + t*16) = v;
                *(VM_G vm_f4 *) (Y.gsc + (uint64_t) A.srow[Y.src]*2048 + t*16) = s;
            }
        }
        return;
    }
    if (two) {
        const vm_f4 w = { q4_sigm(s.x - s0.x), q4_sigm(s.y - s0.y), q4_sigm(s.z - s0.z), q4_sigm(s.w - s0.w) };
        v = v0*(1.0f - w) + v*w;
    }
    if (t < 128) {
        const float x = ds_sum64(q4_dot4(v, v));
        if ((t & 63) == 0) {
            S[t >> 6] = x;
        }
        s = __builtin_bit_cast(vm_f4, ds_get(Y.cn + t*16));
    }
    q4_lsync();
    if (t < 128) {
        v = v*s*(1.0f/sqrtf((S[0] + S[1])*(1.0f/512.0f) + DS_EPS));
        C[t] = v;
    }
    q4_lsync();
    if (b < 32) {
        ds_rows16<64>(Y.ik, b*4, 4, P, [&](const f5_slot & s) DS_INL { return ds_dotf(s.w, C[2*s.col], C[2*s.col + 1]); });
    }
    q4_lsync();
    if (b < 32 && t < 4) {
        const vm_f4 y = q5_quad4(f5_add<4>(P + t*4));
        if (t == 0) {
            vm_st16(A.x + DS_X_CK + b*16, q5_f4(y, tok));
        }
    }
    vm_f4 k = { 0.0f, 0.0f, 0.0f, 0.0f };
    ds_take<32, false, 25>(A, DS_X_CK, tok, [&](int, bool on, vm_u4 x) DS_INL { if (on) { k = __builtin_bit_cast(vm_f4, x); } });
    if (t < 64) {
        const float x = 1.0f/sqrtf(ds_sum64(t < 32 ? q4_dot4(k, k) : 0.0f)*(1.0f/128.0f) + DS_EPS);
        k = k*x*__builtin_bit_cast(vm_f4, ds_get(Y.ikn + (t & 31)*16));
    }
    VM_L const vm_f4 * const R = (VM_L const vm_f4 *) (L + D_RT) + 32; // of the first token of the group
    auto put = [&](int c, vm_f4 x, int rot) DS_INL {
        const v2_u2 h = ds_half4(rot >= 0 ? ds_rot(x, R[rot >= 0 ? rot : 0], 1.0f) : x);
        ((VM_L v2_u2 *) (L + D_NR))[c] = h;
        if (b == 7) {
            *(VM_G v2_u2 *) (Y.rows + (uint64_t) A.row[Y.src]*DS_ROW + c*8) = h;
            if (Y.grows) {
                *(VM_G v2_u2 *) (Y.grows + (uint64_t) A.row[Y.src]*DS_ROW + c*8) = h;
            }
        }
    };
    if (t < 128) {
        put(t, v, t - 112);
    }
    if (t < 32) {
        put(128 + t, k, t - 16);
    }
}

// queries of 16 heads, on some layers those of the index
DS_FN void ds_a3(const ds_args & A, q4_lds L, const VM_C ds_layer & Y, uint32_t tok, int il) {
    DS_PART("a3");
    const int t = v2_tid(), b = q4_bid(), v0 = ds_part(2048, b), n = 4*(ds_part(2048, b + 1) - v0);
    ds_lf4 const F = (ds_lf4) (L + D_W);                       // reduced query
    VM_L v2_u2 * const U = (VM_L v2_u2 *) (L + D_W + 5120);     // the same in units
    VM_L float * const P = (VM_L float *) (L + D_W + 7680), * const S = (VM_L float *) (L + D_W + 12288);
    f5_slot s[4];
    auto row = [&](int i) DS_INL { return (uint32_t) (4*v0 + i); };
    ds_rows8<80>(Y.qb, 8192, n, (ds_lu4) U, P, row, false, s);
    // chunk of a card: 80 of the query, 32 of the key
    const int  c0 = t < 4*DS_R ? t : 0, card = c0/DS_R, r = c0 - card*DS_R;
    const bool isq = r < 80;
    const int  j = isq ? card*80 + r : card*32 + r - 80;
    const vm_f4 w = __builtin_bit_cast(vm_f4, ds_get((isq ? Y.qn : Y.kn) + j*16));
    ds_relay<4*DS_R, false, 26>(A, DS_X_R, tok, 5);
    ds_relay<4*DS_J, false, 27>(A, DS_X_MA, tok, 9);
    if (Y.nc > 0) {
        ds_relay<128, false, 28>(A, DS_X_CV, tok, 11);
        if (Y.nc > 32) {
            ds_relay<128, false, 28>(A, DS_X_CS, tok, 12);
        }
    }
    if (Y.choose) {
        ds_relay<8, false, 28>(A, DS_X_W, tok, 13);
    }
    vm_f4 v = { 0.0f, 0.0f, 0.0f, 0.0f };
    ds_take<4*DS_R, false, 29>(A, DS_X_R, tok, [&](int, bool on, vm_u4 x) DS_INL { if (on) { v = __builtin_bit_cast(vm_f4, x); } });
    {
        const float x = q4_dot4(v, v), sq = ds_sum64(isq ? x : 0.0f), sk = ds_sum64(isq ? 0.0f : x);
        if ((t & 63) == 0) {
            S[t >> 6] = sq;
            S[8 + (t >> 6)] = sk;
        }
    }
    q4_lsync();
    q4_check_dead();
    {
        const float x = q5_add8(S + (isq ? 0 : 8));
        v = v*w*(1.0f/sqrtf(x*(isq ? 1.0f/1280.0f : 1.0f/512.0f) + DS_EPS));
    }
    if (t < 4*DS_R) {
        if (isq) {
            uint32_t q, d;
            q5_quant4(v, 0, q, d);
            F[j] = v;
            U[j] = (v2_u2) { q, d };
        } else {
            const int rot = j - 112;
            const v2_u2 h = ds_half4(rot >= 0 ? ds_rot(v, ((VM_L const vm_f4 *) (L + D_RT))[(Y.src >= 0 ? 16 : 0) + (rot >= 0 ? rot : 0)], 1.0f) : v);
            ((VM_L v2_u2 *) (L + D_K))[j] = h;
            if (b == 3) {
                *(VM_G v2_u2 *) (Y.win + (uint64_t) (A.pos & 127)*1024 + j*8) = h;
                if (Y.gwin) {
                    *(VM_G v2_u2 *) (Y.gwin + (uint64_t) A.cell*1024 + j*8) = h;
                }
            }
        }
    }
    q4_lsync();
    ds_rows8<80>(Y.qb, 8192, n, (ds_lu4) U, P, row, true, s);
    q4_lsync();
    if (t < n) {
        float x = f5_add<5>(P + t*5);
        const int d = (4*v0 + t) & 511;
        const v2_f2 cs = ((VM_L const v2_f2 *) (L + D_RT))[(Y.src >= 0 ? 32 : 0) + (d >= 448 ? (d - 448) >> 1 : 0)];
        const float o = vm_dppf<0xB1>(x), z = (t & 1) ? o*cs.y + x*cs.x : x*cs.x - o*cs.y;
        x = d >= 448 ? z : x;
        uint32_t q, e;
        ds_unit(x, tok, q, e);
        if ((t & 3) == 0) {
            ds_st8(A.x + DS_X_Q + (uint32_t) (v0 + (t >> 2))*8, q, e);
        }
    }
    if (Y.choose || Y.fresh) {
        ds_mixes(A, L, Y, 0, DS_X_MA, tok, D_W + 16384);
    }
    if (Y.choose) { // 64 rows of the index per group, a lane has a row and a wave an eighth of the columns
        VM_L float * const IP = (VM_L float *) (L + D_W + 16384);
        const int l = t & 63, wv = ds_wave();
#pragma clang loop unroll(disable)
        for (int g = b; g < 64; g += 60) {
            const uint64_t p = Y.ib + (uint64_t) g*163840 + (uint32_t) wv*20480 + l*16;
            vm_u4 k[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                k[i] = ds_get(p + i*1024);
            }
            float acc = 0.0f;
#pragma clang loop unroll(disable)
            for (int c = 0; c < 20; c += 4) {
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const int x = (wv*20 + c + i)*2;
                    acc += ds_dotf(k[i], F[x], F[x + 1]);
                    k[i] = ds_get(p + (uint32_t) (c + 4 < 20 ? c + 4 + i : i)*1024);
                }
            }
            IP[t] = acc;
            q4_lsync();
            if (t < 64) {
                float x = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    x += IP[i*64 + t];
                }
                const v2_f2 cs = ((VM_L const v2_f2 *) (L + D_RT))[32 + (t >> 1)];
                const float o = vm_dppf<0xB1>(x), z = (t & 1) ? o*cs.y + x*cs.x : x*cs.x - o*cs.y;
                const vm_f4 y = q5_quad4(g & 1 ? z : x);
                if ((t & 3) == 0) {
                    vm_st16(A.x + DS_X_IQ + (uint32_t) (g*16 + (t >> 2))*16, q5_f4(y, tok));
                }
            }
            q4_lsync();
        }
    }
    if (Y.fresh) {
        q4_lsync();
        ds_comp(A, L, Y, tok);
    }
    q4_lsync();
}

// bits of the rows of this lane: 1 for the ntop best ones, keys are integers, 0: none. See q4_select()
template <int NK> DS_FN uint32_t ds_select(const ds_args & A, VM_L const uint32_t * SC, VM_L uint32_t * H, int n, uint32_t ntop, uint32_t tok) {
    DS_PART("select");
    const int t = v2_tid(), b = q4_bid();
    VM_L uint32_t * const G = H + 128, * const R = G + 64;
    uint32_t key[NK]; // of 512*NK
#pragma unroll
    for (int k = 0; k < NK; k++) {
        const int i = t + 512*k;
        key[k] = i < n ? SC[i] : 0u;
    }
    uint32_t path = 0, need = ntop, sel = 0;
    bool     all  = false;
#pragma clang loop unroll(disable)
    for (int r = 0; r < 4; r++) {
        const int sft = 25 - 7*r;
        if (t < 192) {
            H[t] = 0;
        }
        q4_lsync();
#pragma unroll
        for (int k = 0; k < NK; k++) {
            if (key[k] != 0 && (r == 0 || (key[k] >> (sft + 7)) == path)) {
                (void) q4_ds_add(H + ((key[k] >> sft) & 127), 1);
            }
        }
        q4_lsync();
        const uint32_t area = DS_X_SEL + (r & 1)*(Q4_NB*22*16), tk = (tok + r) & 0xFFFF;
        if (t < 22) {
            uint32_t w[3];
#pragma unroll
            for (int k = 0; k < 3; k++) {
                const uint32_t c0 = 6*t + 2*k < 128 ? H[6*t + 2*k] : 0, c1 = 6*t + 2*k + 1 < 128 ? H[6*t + 2*k + 1] : 0;
                w[k] = (c0 > 1023 ? 1023 : c0) | ((c1 > 1023 ? 1023 : c1) << 16);
            }
            vm_st16(A.x + area + (uint32_t) (b*22 + t)*16, (vm_u4) { w[0], w[1], w[2], tk << 16 });
        }
        vm_u4 got[3] = { { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, { 0, 0, 0, 0 } };
#pragma unroll
        for (int k = 0; k < 3; k++) {
            const int c = t + 512*k;
            if (c < Q4_NB*22) {
                got[k] = q4_wait(A.x + area + (uint32_t) c*16, tk);
                const int j = c % 22;
                (void) q4_ds_add(G + 3*j, got[k].x);
                (void) q4_ds_add(G + 3*j + 1, got[k].y);
                if (j < 21) {
                    (void) q4_ds_add(G + 3*j + 2, got[k].z);
                }
            }
        }
        q4_lsync();
        q4_check_dead();
        if (t < 64) { // sums from the largest key down
            const uint32_t g = G[63 - t], hi = g >> 16, own = hi + (g & 0xFFFF);
            uint32_t x = own;
            x += vm_dpp<0x111>(x);
            x += vm_dpp<0x112>(x);
            x += vm_dpp<0x114>(x);
            x += vm_dpp<0x118>(x);
            const uint32_t s0 = __builtin_amdgcn_readlane(x, 15), s1 = __builtin_amdgcn_readlane(x, 31), s2 = __builtin_amdgcn_readlane(x, 47);
            x += t < 16 ? 0 : t < 32 ? s0 : t < 48 ? s0 + s1 : s0 + s1 + s2;
            const uint64_t m = __builtin_amdgcn_ballot_w64(x >= need);
            const int      f = m ? __builtin_ctzll(m) : 0;
            if (t == f) {
                const bool odd = x - own + hi >= need;
                R[0] = m ? 2*(63 - t) + (odd ? 1 : 0) : 0xFFFFFFFFu;
                R[1] = need - (x - own) - (odd ? 0 : hi);
            }
        }
        q4_lsync();
        const uint32_t B = R[0];
        if (B == 0xFFFFFFFFu) {
            all = true;
            break;
        }
        path = path*128 + B;
        need = R[1];
        if (r == 3) { // equal ones: the first blocks take theirs
            uint32_t before = 0;
#pragma unroll
            for (int k = 0; k < 3; k++) {
                const int c = t + 512*k;
                if (c < b*22 && (uint32_t) (c % 22) == B/6) {
                    const uint32_t w = B % 6 < 2 ? got[k].x : B % 6 < 4 ? got[k].y : got[k].z;
                    before += (B & 1) ? w >> 16 : w & 0xFFFF;
                }
            }
            if (t == 0) {
                R[2] = 0;
            }
            uint64_t tie[NK];
            uint32_t nt = 0;
#pragma unroll
            for (int k = 0; k < NK; k++) {
                tie[k] = __builtin_amdgcn_ballot_w64(key[k] != 0 && (key[k] >> sft) == path);
                nt += __builtin_popcountll(tie[k]);
            }
            q4_lsync();
            if (before) {
                (void) q4_ds_add(R + 2, before);
            }
            if ((t & 63) == 0) {
                H[t >> 6] = nt;
            }
            q4_lsync();
            const uint32_t bf = R[2];
            const int      quota = need > bf ? (int) (need - bf) : 0;
            int sum, rank = q4_before(H, sum);
#pragma unroll
            for (int k = 0; k < NK; k++) {
                if (key[k] != 0) {
                    const uint32_t x = key[k] >> sft;
                    if (x > path || (x == path && rank + q4_mbcnt(tie[k]) < quota)) {
                        sel |= 1u << k;
                    }
                }
                rank += __builtin_popcountll(tie[k]);
            }
        }
    }
    if (all) {
#pragma unroll
        for (int k = 0; k < NK; k++) {
            sel |= key[k] != 0 ? 1u << k : 0;
        }
    }
    return sel;
}

// the 512 compressed rows with the best sum over 32 heads of max(0, q k) w
DS_FN void ds_index(const ds_args & A, q4_lds L, const VM_C ds_layer & Y, uint32_t tok, uint32_t tsel) {
    DS_PART("index");
    const int t = v2_tid(), b = q4_bid(), l = t & 63, wv = ds_wave(), vis = A.vis[Y.src], fresh = A.row[Y.src];
    const int  nb   = (vis + 7) >> 3, own_b = nb > b ? (nb - b + Q4_NB - 1)/Q4_NB : 0; // blocks of 8 rows b, b + 60, ...
    const bool many = vis > DS_BLOCKS*8, few = many && (Y.choose & 4);                 // few: only the blocks that an earlier layer has picked
    VM_L uint32_t * const BN = (VM_L uint32_t *) (L + D_BL);
    VM_L uint16_t * const BL = (VM_L uint16_t *) (BN + 1);
    const int  n    = 8*(few ? (int) BN[0] : own_b);
    auto row_of = [&](int i) DS_INL { const int j = i >> 3; return ((few ? (int) BL[j & 511] : j)*Q4_NB + b)*8 + (i & 7); };
    VM_L v2_u2 * const Q = (VM_L v2_u2 *) (L + D_W);  // fp16 [32][128]
    VM_L float * const W = (VM_L float *) (L + D_W + 8192);
    VM_L uint32_t * const SC = (VM_L uint32_t *) (L + D_W + 8192 + 128), * const HS = SC + 4096;
    const float r = ((VM_L const float *) (L + D_MX))[24]*(1.0f/64.0f); // sqrt(128*32)
    ds_take<8, false, 31>(A, DS_X_W, tok, [&](int c, bool on, vm_u4 v) DS_INL { if (on) { ((ds_lf4) W)[c] = __builtin_bit_cast(vm_f4, v)*r; } });
    ds_take<1024, false, 32>(A, DS_X_IQ, tok, [&](int c, bool on, vm_u4 v) DS_INL { if (on) { Q[c] = ds_half4(__builtin_bit_cast(vm_f4, v)); } });
    q4_lsync();
    q4_check_dead();
    const float w = W[l & 31];
#pragma clang loop unroll(disable)
    for (int i0 = wv*64; i0 < n; i0 += 512) {
        const int  i   = i0 + l, row = row_of(i);
        const bool ok  = i < n && row < vis, own = row == fresh;
        const uint64_t p = Y.rows + (uint64_t) (ok ? row : 0)*DS_ROW + 1024;
        float acc[32];
#pragma unroll
        for (int h = 0; h < 32; h++) {
            acc[h] = 0.0f;
        }
        vm_u4 k[4];
#pragma unroll
        for (int c = 0; c < 4; c++) {
            k[c] = ds_get(p + c*16);
        }
#pragma clang loop unroll(disable)
        for (int c = 0; c < 16; c += 4) {
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const vm_u4 q = ((VM_L const vm_u4 *) Q)[(l & 31)*16 + c + j];
                vm_u4 x = k[j];
                if (own) {
                    x = ((VM_L const vm_u4 *) (L + D_NR + 1024))[c + j];
                }
                k[j] = ds_get(p + (uint32_t) (c + 4 < 16 ? c + 4 + j : j)*16);
#pragma unroll
                for (int h = 0; h < 32; h++) {
                    const uint32_t q0 = __builtin_amdgcn_readlane(q.x, h), q1 = __builtin_amdgcn_readlane(q.y, h), q2 = __builtin_amdgcn_readlane(q.z, h), q3 = __builtin_amdgcn_readlane(q.w, h);
                    asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(acc[h]) : "v"(x.x), "s"(q0));
                    asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(acc[h]) : "v"(x.y), "s"(q1));
                    asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(acc[h]) : "v"(x.z), "s"(q2));
                    asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(acc[h]) : "v"(x.w), "s"(q3));
                }
            }
        }
        float s = 0.0f;
#pragma unroll
        for (int h = 0; h < 32; h++) {
            s += fmaxf(acc[h], 0.0f)*__uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(w), h));
        }
        const int o = __float_as_int(s);
        if (ok) {
            const uint32_t u = (uint32_t) (o ^ ((o >> 31) & 0x7fffffff)) ^ 0x80000000u;
            SC[i] = u == 0 ? 1u : u;
        } else if (i < n) {
            SC[i] = 0;
        }
    }
    q4_lsync();
    if (many && (Y.choose & 2)) { // the blocks with the best rows and the newest one
        VM_L uint32_t * const BM = (VM_L uint32_t *) (L + D_W);
        {
            uint32_t x = 0;
            if (t < own_b) {
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const uint32_t y = SC[t*8 + j];
                    x = y > x ? y : x;
                }
                x = t*Q4_NB + b == (vis - 1) >> 3 ? 0xFFFFFFFFu : x;
            }
            BM[t] = x;
        }
        q4_lsync();
        const bool     take = ds_select<1>(A, BM, HS, own_b, DS_BLOCKS, tsel + 5) & 1;
        const uint64_t mb   = __builtin_amdgcn_ballot_w64(take);
        q4_lsync();
        if (l == 0) {
            HS[t >> 6] = __builtin_popcountll(mb);
        }
        q4_lsync();
        int sum, at = q4_before(HS, sum);
        if (take) {
            BL[at + q4_mbcnt(mb)] = (uint16_t) t;
        }
        if (t == 0) {
            BN[0] = (uint32_t) sum;
        }
        q4_lsync();
    }
    const uint32_t sel = ds_select<8>(A, SC, HS, n, DA_TOP, tsel);
    // places in the list: the blocks one after another
    uint64_t m[8];
    uint32_t cnt = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        m[k] = __builtin_amdgcn_ballot_w64((sel >> k) & 1);
        cnt += __builtin_popcountll(m[k]);
    }
    q4_lsync();
    if (l == 0) {
        HS[t >> 6] = cnt;
    }
    q4_lsync();
    int mine, at = q4_before(HS, mine);
    if (t == 0) {
        vm_st16(A.x + DS_X_CN + b*16, (vm_u4) { (uint32_t) mine, 0, 0, tok });
    }
    ds_take<60, false, 33>(A, DS_X_CN, tok, [&](int c, bool on, vm_u4 v) DS_INL { if (on) { HS[16 + c] = v.x; } });
    q4_lsync();
    if (t < 64) {
        const uint32_t x = t < Q4_NB ? HS[16 + t] : 0;
        const uint32_t a = (uint32_t) ds_sum64((float) (t < b ? x : 0)), s = (uint32_t) ds_sum64((float) x);
        if (t == 0) {
            HS[0] = a;
            HS[1] = s;
        }
    }
    q4_lsync();
    const int before = (int) HS[0], total = (int) HS[1];
    const uint32_t tt = tok;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        if ((sel >> k) & 1) {
            const int o = before + at + q4_mbcnt(m[k]);
            ds_st8(A.x + DS_X_TOP + (uint32_t) o*8, (uint32_t) row_of(t + 512*k), tt);
        }
        at += __builtin_popcountll(m[k]);
    }
    if (total + b*512 + t < DA_TOP) {
        ds_st8(A.x + DS_X_TOP + (uint32_t) (total + b*512 + t)*8, 0xFFFFFFFFu, tt);
    }
    q4_lsync();
}

// address of a key: window of the last 128 tokens, then the chosen rows. 0: none, 1: this token, 2: the new row
DS_FN uint64_t ds_key(const ds_args & A, const VM_C ds_layer & Y, int j, int top) {
    const int p = A.pos - 127 + j;
    if (j < 128) {
        return p < 0 ? 0 : p == A.pos ? 1 : Y.win + (uint64_t) (p & 127)*1024;
    }
    return top < 0 ? 0 : top == A.row[Y.src] ? 2 : Y.rows + (uint64_t) top*DS_ROW;
}

// scores: a block has 2 or 11 keys, a wave a key, a lane 8 dimensions
DS_FN void ds_a4(const ds_args & A, q4_lds L, const VM_C ds_layer & Y, uint32_t tok, uint32_t ttop) {
    DS_PART("a4");
    const int  t = v2_tid(), b = q4_bid(), l = t & 63, wv = ds_wave();
    const bool more = Y.src >= 0 && A.vis[Y.src] > 0;
    const int  nk = more ? 640 : 128, k0 = ds_part(nk, b), n = ds_part(nk, b + 1) - k0;
    VM_L v2_u2 * const Q = (VM_L v2_u2 *) (L + D_W); // fp16 [16][512]
    VM_L uint64_t * const KA = (VM_L uint64_t *) (L + D_W + 16384);
    VM_L float * const S = (VM_L float *) (L + D_W + 16384 + 256);
    if (t < 16) {
        const int j = k0 + t, i = j - 128;
        const bool     on = t < n && i >= 0, odd = on && (i & 1);
        const uint64_t p  = A.x + DS_X_TOP + (uint32_t) (on ? i & ~1 : 0)*8;
        vm_u4 v = vm_ld16(p);
        uint32_t spin = 0;
        for (;;) {
            const bool miss = on && ((odd ? v.w : v.y) & 0xFF) != ttop;
            if (__builtin_amdgcn_ballot_w64(miss) == 0) {
                break;
            }
            if (miss) {
                v = vm_ld16(p);
            }
            if (__builtin_expect((++spin & Q4_SPINS) == 0, 0)) {
                q4_look_up<40>(spin);
            }
        }
        const int top = on ? (int) (odd ? v.z : v.x) : -1;
        KA[t] = t < n ? ds_key(A, Y, j, top) : 0;
    }
    ds_take<1024, true, 41>(A, DS_X_Q, tok, [&](int c, bool on, vm_u4 v) DS_INL {
        if (on) {
            auto half = [](uint32_t q, float d) DS_INL {
                return ds_half4((vm_f4) { (float) (int8_t) (q & 0xFF), (float) (int8_t) ((q >> 8) & 0xFF), (float) (int8_t) ((q >> 16) & 0xFF), (float) (int8_t) (q >> 24) }*d);
            };
            Q[2*c]     = half(v.x, q5_f(v.y));
            Q[2*c + 1] = half(v.z, q5_f(v.w));
        }
    });
    q4_lsync();
    q4_check_dead();
#pragma clang loop unroll(disable)
    for (int j = wv; j < n; j += 8) {
        const uint64_t p = KA[j];
        vm_u4 k = ds_get((p > 2 ? p : Y.win) + l*16);
        if (p == 1) {
            k = ((ds_lu4) (L + D_K))[l];
        } else if (p == 2) {
            k = ((ds_lu4) (L + D_NR))[l];
        }
        float y[16];
#pragma unroll
        for (int h = 0; h < 16; h++) {
            const vm_u4 q = ((ds_lu4) Q)[h*64 + l];
            float a = 0.0f;
            asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(a) : "v"(k.x), "v"(q.x));
            asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(a) : "v"(k.y), "v"(q.y));
            asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(a) : "v"(k.z), "v"(q.z));
            asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(a) : "v"(k.w), "v"(q.w));
            y[h] = a;
        }
#pragma unroll
        for (int f = 0; f < 4; f++) {
            const float z = q5_fold4(y[f*4], y[f*4 + 1], y[f*4 + 2], y[f*4 + 3]);
            if ((l & 3) == 0) {
                S[j*64 + (l >> 4)*16 + f*4 + ((l >> 2) & 3)] = z;
            }
        }
    }
    q4_lsync();
    if (t < n*4) {
        const int j = t >> 2, g = t & 3;
        ds_lf4 const a = (ds_lf4) (S + j*64 + g*4);
        const vm_f4 y = KA[j] == 0 ? (vm_f4) { -1e30f, -1e30f, -1e30f, -1e30f } : (a[0] + a[4] + a[8] + a[12])*(1.44269504f*0.0441941738f); // 1/sqrt(512), exponents of 2
        vm_st16(A.x + DS_X_S + (uint32_t) ((k0 + j)*4 + g)*16, q5_f4(y, tok));
    }
    q4_lsync();
}

// sums of the values: a block has 2 or 3 times 4 dimensions of all heads
template <int NK> DS_FN void ds_a5n(const ds_args & A, q4_lds L, const VM_C ds_layer & Y, uint32_t tok, uint32_t ttop) {
    DS_PART("a5");
    constexpr int IT = (NK*4 + 511)/512, KT = (NK + 511)/512;
    const int t = v2_tid(), b = q4_bid(), i0 = ds_part(128, b), n = ds_part(128, b + 1) - i0, g = t & 3;
    VM_L uint16_t * const W = (VM_L uint16_t *) (L + D_W);                  // [pair of keys][16 heads][2]
    VM_L uint16_t * const V = (VM_L uint16_t *) (L + D_W + 20480);          // [3][pair of keys][4 dimensions][2]
    VM_L int * const TL = (VM_L int *) (L + D_W + 36864);                   // [512]
    VM_L float * const S = (VM_L float *) (L + D_W + 36864 + 2048);
    if (NK > 128) {
        ds_take<256, true, 42>(A, DS_X_TOP, ttop, [&](int c, bool on, vm_u4 v) DS_INL { if (on) { TL[2*c] = (int) v.x; TL[2*c + 1] = (int) v.z; } });
        q4_lsync();
    }
    v2_u2    v[KT][3];
    uint64_t p[KT];
#pragma unroll
    for (int k = 0; k < KT; k++) {
        const int  j  = t + 512*k;
        const bool on = j < NK;
        p[k] = on ? ds_key(A, Y, j, NK > 128 && j >= 128 ? TL[on && j >= 128 ? j - 128 : 0] : -1) : 0;
#pragma unroll
        for (int i = 0; i < 3; i++) {
            v[k][i] = *(const VM_G v2_u2 *) ((p[k] > 2 ? p[k] : Y.win) + (uint32_t) (i0 + (i < n ? i : 0))*8);
        }
    }
    vm_f4 s[IT];
    int   at = 0; // constant after unrolling, or the array ends up in memory
    ds_take<NK*4, false, 43>(A, DS_X_S, tok, [&](int, bool on, vm_u4 x) DS_INL { s[at++] = on ? __builtin_bit_cast(vm_f4, x) : (vm_f4) { -1e30f, -1e30f, -1e30f, -1e30f }; });
#pragma unroll
    for (int k = 0; k < KT; k++) {
        const int j = t + 512*k;
        if (j < NK) {
#pragma unroll
            for (int i = 0; i < 3; i++) {
                v2_u2 x = v[k][i];
                if (p[k] == 0) {
                    x = (v2_u2) { 0, 0 };
                } else if (p[k] <= 2) {
                    x = ((VM_L const v2_u2 *) (L + (p[k] == 1 ? D_K : D_NR)))[i0 + (i < n ? i : 0)];
                }
                VM_L uint16_t * const o = V + (i*320 + (j >> 1))*8 + (j & 1);
                o[0] = (uint16_t) x.x; o[2] = (uint16_t) (x.x >> 16); o[4] = (uint16_t) x.y; o[6] = (uint16_t) (x.y >> 16);
            }
        }
    }
    // largest score of a head, then the sum: lanes with the same g have the same 4 heads
    auto all = [&](vm_f4 x, bool mx) DS_INL {
        auto op = [&](vm_f4 a, vm_f4 b) DS_INL { return mx ? (vm_f4) { fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z), fmaxf(a.w, b.w) } : a + b; };
        x = op(x, (vm_f4) { vm_dppf<0x124>(x.x), vm_dppf<0x124>(x.y), vm_dppf<0x124>(x.z), vm_dppf<0x124>(x.w) });
        x = op(x, (vm_f4) { vm_dppf<0x128>(x.x), vm_dppf<0x128>(x.y), vm_dppf<0x128>(x.z), vm_dppf<0x128>(x.w) });
        if ((t & 15) < 4) {
            ((ds_lf4) S)[(t >> 4)*4 + g] = x;
        }
        q4_lsync();
        if (t < 4) {
            vm_f4 y = ((ds_lf4) S)[g];
#pragma clang loop unroll(full)
            for (int i = 1; i < 32; i++) {
                y = op(y, ((ds_lf4) S)[i*4 + g]);
            }
            ((ds_lf4) S)[128 + g] = y;
        }
        q4_lsync();
        return ((ds_lf4) S)[128 + g];
    };
    const vm_f4 sink = __builtin_bit_cast(vm_f4, ds_get(Y.sinks + g*16))*1.44269504f;
    vm_f4 m = s[0];
#pragma unroll
    for (int k = 1; k < IT; k++) {
        m = (vm_f4) { fmaxf(m.x, s[k].x), fmaxf(m.y, s[k].y), fmaxf(m.z, s[k].z), fmaxf(m.w, s[k].w) };
    }
    m = all(m, true);
    m = (vm_f4) { fmaxf(m.x, sink.x), fmaxf(m.y, sink.y), fmaxf(m.z, sink.z), fmaxf(m.w, sink.w) };
    auto e2 = [&](vm_f4 x) DS_INL { x -= m; return (vm_f4) { __builtin_exp2f(x.x), __builtin_exp2f(x.y), __builtin_exp2f(x.z), __builtin_exp2f(x.w) }; };
    vm_f4 z = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
    for (int k = 0; k < IT; k++) {
        s[k] = e2(s[k]);
        z += s[k];
    }
    z = all(z, false) + e2(sink);
    z = 1.0f/z;
#pragma unroll
    for (int k = 0; k < IT; k++) {
        const int c = t + 512*k, j = c >> 2;
        if (c < NK*4) {
            const v2_u2 h = ds_half4(s[k]*z);
            VM_L uint16_t * const o = W + (j >> 1)*32 + g*8 + (j & 1);
            o[0] = (uint16_t) h.x; o[2] = (uint16_t) (h.x >> 16); o[4] = (uint16_t) h.y; o[6] = (uint16_t) (h.y >> 16);
        }
    }
    q4_lsync();
    q4_check_dead();
    const int o = t & 63, wv = ds_wave();
#pragma clang loop unroll(disable)
    for (int i = 0; i < n; i++) {
        float acc = 0.0f;
        VM_L const uint32_t * a = (VM_L const uint32_t *) W + wv*(NK/16)*16 + (o >> 2), * d = (VM_L const uint32_t *) V + (i*320 + wv*(NK/16))*4 + (o & 3);
#pragma clang loop unroll_count(4)
        for (int j = 0; j < NK/16; j++) {
            asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(acc) : "v"(a[j*16]), "v"(d[j*4]));
        }
        S[t] = acc;
        q4_lsync();
        if (t < 64) {
            float x = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; w++) {
                x += S[w*64 + t];
            }
            const int dim = (i0 + i)*4 + (t & 3);
            const v2_f2 cs = ((VM_L const v2_f2 *) (L + D_RT))[(Y.src >= 0 ? 32 : 0) + (dim >= 448 ? (dim - 448) >> 1 : 0)];
            const float y = vm_dppf<0xB1>(x), r = (t & 1) ? x*cs.x - y*cs.y : x*cs.x + y*cs.y;
            uint32_t q, e;
            ds_unit(dim >= 448 ? r : x, tok, q, e);
            if ((t & 3) == 0) {
                ds_st8(A.x + DS_X_V + (uint32_t) ((t >> 2)*128 + i0 + i)*8, q, e);
            }
        }
        q4_lsync();
    }
}
DS_FN void ds_a5(const ds_args & A, q4_lds L, const VM_C ds_layer & Y, uint32_t tok, uint32_t ttop) {
    if (Y.src >= 0 && A.vis[Y.src] > 0) {
        ds_a5n<640>(A, L, Y, tok, ttop);
    } else {
        ds_a5n<128>(A, L, Y, tok, ttop);
    }
}

// first output matrix: 8 heads to 1024 values, two groups of blocks
DS_FN void ds_a6(const ds_args & A, q4_lds L, const VM_C ds_layer & Y, uint32_t tok) {
    DS_PART("a6");
    const int t = v2_tid(), b = q4_bid(), g = b >= 30 ? 1 : 0, c = b - 30*g, v0 = 256*c/30, n = 4*(256*(c + 1)/30 - v0);
    VM_L float * const P = (VM_L float *) (L + D_W + 8192);
    f5_slot s[4];
    auto row = [&](int i) DS_INL { return (uint32_t) (4*v0 + i); };
    const uint64_t w = g ? Y.oa1 : Y.oa0;
    ds_rows8<256>(w, 1024, n, (ds_lu4) (L + D_W), P, row, false, s);
    ds_take<512, true, 44>(A, DS_X_V + (uint32_t) g*8192, tok, DS_TO(D_W));
    q4_lsync();
    q4_check_dead();
    ds_rows8<256>(w, 1024, n, (ds_lu4) (L + D_W), P, row, true, s);
    q4_lsync();
    if (t < n) {
        uint32_t q, d;
        ds_unit(f5_add<16>(P + t*16), tok, q, d);
        if ((t & 3) == 0) {
            ds_send8(A, DS_X_O + (uint32_t) (A.k*512 + g*256 + v0 + (t >> 2))*8, q, d);
        }
    }
}
// second one, own rows
DS_FN void ds_a7(const ds_args & A, q4_lds L, const VM_C ds_layer & Y, uint32_t tok) {
    Q4_OP("a7");
    const int t = v2_tid(), b = q4_bid(), u0 = ds_part(DS_U, b), n = 4*(ds_part(DS_U, b + 1) - u0);
    VM_L float * const P = (VM_L float *) (L + D_W + 16384);
    f5_slot s[4];
    auto row = [&](int i) DS_INL { return (uint32_t) (4*u0 + i); };
    ds_rows8<512>(Y.ob, 1280, n, (ds_lu4) (L + D_W), P, row, false, s);
    ds_relay<1024, true, 45>(A, DS_X_O, tok, 14);
    ds_take<1024, true, 46>(A, DS_X_O, tok, DS_TO(D_W));
    q4_lsync();
    q4_check_dead();
    ds_rows8<512>(Y.ob, 1280, n, (ds_lu4) (L + D_W), P, row, true, s);
    q4_lsync();
    if (t < 24) {
        ((VM_L float *) (L + D_Y))[t] = t < n ? f5_add<32>(P + t*32) : 0.0f;
    }
    if (!Y.choose && !Y.fresh) {
        ds_mixes(A, L, Y, 0, DS_X_MA, tok, D_W + 8192);
    }
    q4_lsync();
}

// ---------------------------------------------------------------- experts

DS_FN void ds_grid(int f, VM_L uint32_t * T) {
    const int t = v2_tid();
    switch (f) {
        case IQ_1S:   iq_fill<IQ_1S>  ((uint32_t *) T, t, Q4_NT); break;
        case IQ_2XXS: iq_fill<IQ_2XXS>((uint32_t *) T, t, Q4_NT); break;
        case IQ_2XS:  iq_fill<IQ_2XS> ((uint32_t *) T, t, Q4_NT); break;
        case IQ_2S:   iq_fill<IQ_2S>  ((uint32_t *) T, t, Q4_NT); break;
        case IQ_3XXS: iq_fill<IQ_3XXS>((uint32_t *) T, t, Q4_NT); break;
        default: break;
    }
}

// router and the hidden units of the shared expert
DS_FN void ds_f2(const ds_args & A, q4_lds L, const VM_C ds_layer & Y, uint32_t tok) {
    DS_PART("f2");
    const int t = v2_tid(), b = q4_bid();
    ds_lu4 const U = (ds_lu4) (L + D_FU);
    VM_L float * const P = (VM_L float *) (L + D_FP);
    const bool sh = b < 48;
    f5_slot s[4];
    const uint32_t up = Y.sh_up;
    auto load = [&](f5_slot & s, int i, int col, bool on) DS_INL { // 12 rows of gate, 12 of up
        const uint32_t r = on ? 12*b + (i < 12 ? i : i - 12) : 0, o = on && i >= 12 ? up : 0;
        f5_get8(q4_rsrc(Y.sh, F5_ALL), s, o + r*5120, o + 576*5120 + r*320, col, on);
    };
#pragma unroll
    for (int p = 0; p < 4; p++) {
        f5_any(s[p]);
    }
    if (sh) {
        f5_fill<320>(s, 24, load);
    }
    vm_u4 tb[3];
    {
        const int c = t < 96 ? t : 0;
        tb[0] = ds_get(Y.bias + c*16);
        tb[1] = ds_get(Y.slots + c*16);
        tb[2] = ds_get(Y.cards + (t < 24 ? t : 0)*16);
    }
    ds_relay<640, true, 51>(A, DS_X_F, tok, 22);
    VM_L uint32_t * const XI = (VM_L uint32_t *) (L + D_XI);
    ds_take<640, true, 52>(A, DS_X_F, tok, [&](int c, bool on, vm_u4 v) DS_INL {
        if (on) {
            U[c] = v;
            // int8 with a scale for 32 values: 4 lanes
            auto top = [](uint32_t q) DS_INL {
                int m = 0;
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const int x = (int8_t) (q >> (8*i));
                    m = m > (x < 0 ? -x : x) ? m : (x < 0 ? -x : x);
                }
                return (float) m;
            };
            float m = fmaxf(top(v.x)*q5_f(v.y), top(v.z)*q5_f(v.w));
            m = fmaxf(m, vm_dppf<0xB1>(m));
            m = fmaxf(m, vm_dppf<0x4E>(m));
            const float d = m*(1.0f/127.0f), i = m > 0.0f ? 1.0f/d : 0.0f;
            auto four = [&](uint32_t q, float e) DS_INL {
                uint32_t r = 0;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    r |= ((uint32_t) (int) rintf((float) (int8_t) (q >> (8*j))*e*i) & 0xFF) << (8*j);
                }
                return r;
            };
            XI[2*c]     = four(v.x, q5_f(v.y));
            XI[2*c + 1] = four(v.z, q5_f(v.w));
            if ((c & 3) == 0) {
                ((VM_L float *) (XI + 1280))[c >> 2] = d;
            }
        }
    });
    if (t < 96) {
        ((ds_lu4) (L + D_TB))[t] = tb[0];
        ((ds_lu4) (L + D_TB + 1536))[t] = tb[1];
        if (t < 24) {
            ((ds_lu4) (L + D_TB + 3072))[t] = tb[2];
        }
    }
    ds_reduce<DS_J>(A, DS_X_PF, DS_X_MF, tok, 32);
    q4_lsync();
    q4_check_dead();
    if (sh) {
        f5_flat<320, 16>(s, 24, load, [&](const f5_slot & s) DS_INL { return f5_dot8(s, U); }, P);
    } else {
        ds_rows16<640>(Y.rt, (b - 48)*8, 8, P, [&](const f5_slot & s) DS_INL { return ds_doth(s, U); });
    }
    ds_relay<4*DS_J, false, 53>(A, DS_X_MF, tok, 40);
    q4_lsync();
    ds_mixes(A, L, Y, 1, DS_X_MF, tok, D_FU);
    const float r = ((VM_L const float *) (L + D_MX))[24];
    if (sh && t < 12) {
        const float g = f5_add<20>(P + t*20)*r, u = f5_add<20>(P + (12 + t)*20)*r;
        uint32_t q, d;
        ds_unit(ds_swiglu(g, u, Y.shlimit), tok, q, d);
        if ((t & 3) == 0) {
            ds_send8(A, DS_X_H + (uint32_t) (A.k*144 + b*3 + (t >> 2))*8, q, d);
        }
    }
    if (!sh && t < 8) {
        const vm_f4 v = q5_quad4(f5_add<40>(P + t*40)*r);
        if ((t & 3) == 0) {
            ds_send16(A, DS_X_L + (uint32_t) (A.k*24 + (b - 48)*2 + (t >> 2))*16, q5_f4(v, tok));
        }
    }
    ds_grid(Y.tgu, (VM_L uint32_t *) (L + D_GR));
    q4_lsync();
}

// the 6 best experts of all, the best first
DS_FN void ds_top(q4_lds L, float p, float s, VM_L float * T) {
    const int t = v2_tid(), w = ds_wave();
    if (t < 384) {
        // 6 best ones of a wave
        float x = s;
#pragma unroll
        for (int r = 0; r < DS_USED; r++) {
            float m = x;
            m = fmaxf(m, vm_dppf<0xB1>(m)); m = fmaxf(m, vm_dppf<0x4E>(m)); m = fmaxf(m, vm_dppf<0x141>(m)); m = fmaxf(m, vm_dppf<0x140>(m));
            const uint32_t u = __float_as_uint(m);
            const float    a = fmaxf(fmaxf(__uint_as_float(__builtin_amdgcn_readlane(u, 0)), __uint_as_float(__builtin_amdgcn_readlane(u, 16))),
                                     fmaxf(__uint_as_float(__builtin_amdgcn_readlane(u, 32)), __uint_as_float(__builtin_amdgcn_readlane(u, 48))));
            const uint64_t e = __builtin_amdgcn_ballot_w64(x == a);
            const int      i = __builtin_ctzll(e | (1ull << 63));
            if ((t & 63) == i) {
                VM_L float * const o = T + (w*DS_USED + r)*4;
                o[0] = s; o[1] = p; ((VM_L int *) o)[2] = t;
                x = -INFINITY;
            }
        }
    }
    q4_lsync();
    if (t < 6*DS_USED) {
        const float x = T[t*4];
        int rank = 0;
#pragma clang loop unroll(full)
        for (int i = 0; i < 6*DS_USED; i++) {
            const float y = T[i*4];
            rank += y > x || (y == x && i < t) ? 1 : 0;
        }
        if (rank < DS_USED) {
            ((VM_L int *) (L + D_ID))[rank] = ((VM_L const int *) T)[t*4 + 2];
            ((VM_L float *) (L + D_ID))[DS_USED + rank] = T[t*4 + 1];
        }
    }
    q4_lsync();
}

template <int F> DS_FN void ds_ld(iq_raw & r, uint64_t pa, uint64_t pb, uint64_t pc, uint64_t pd, bool on) {
    iq_load<F>(r, (moe_gptr) pa, (moe_gptr) pb, (moe_gptr) pc, (moe_gptr) pd, 0, 0, 0, 0, on);
}
// 64 weights with 16 units
template <int F> DS_FN float ds_macu(const iq_weights & k, VM_L const vm_u4 * u) {
    float s[4];
#pragma unroll
    for (int q = 0; q < 4; q++) {
        const vm_u4 a = u[q*2], b = u[q*2 + 1];
        int i0, i1, i2, i3;
        VM_DOT4Z(i0, k.w[q][0], a.x); VM_DOT4Z(i1, k.w[q][1], a.z); VM_DOT4Z(i2, k.w[q][2], b.x); VM_DOT4Z(i3, k.w[q][3], b.z);
        s[q] = (float) i0*q5_f(a.y) + (float) i1*q5_f(a.w) + (float) i2*q5_f(b.y) + (float) i3*q5_f(b.w);
    }
    if constexpr (F == IQ_2K) {
        return s[0]*k.q[0] + s[1]*k.q[1] + s[2]*k.q[2] + s[3]*k.q[3];
    } else if constexpr (iq_two<F>()) {
        return (s[0]*(float) k.s[0] + s[1]*(float) k.s[1] + s[2]*(float) k.s[2] + s[3]*(float) k.s[3])*k.d[0];
    } else {
        return (s[0] + s[1])*k.d[0] + (s[2] + s[3])*k.d[1];
    }
}
// 64 weights with int8 and two scales
template <int F> DS_FN float ds_mac(const iq_weights & k, VM_L const vm_u4 * x, float d0, float d1) {
    int i[4];
#pragma unroll
    for (int q = 0; q < 4; q++) {
        const vm_u4 a = x[q];
        VM_DOT4Z(i[q], k.w[q][0], a.x); VM_DOT4(i[q], k.w[q][1], a.y); VM_DOT4(i[q], k.w[q][2], a.z); VM_DOT4(i[q], k.w[q][3], a.w);
    }
    if constexpr (F == IQ_2K) {
        return ((float) i[0]*k.q[0] + (float) i[1]*k.q[1])*d0 + ((float) i[2]*k.q[2] + (float) i[3]*k.q[3])*d1;
    } else if constexpr (iq_two<F>()) {
        return ((float) (i[0]*k.s[0] + i[1]*k.s[1])*d0 + (float) (i[2]*k.s[2] + i[3]*k.s[3])*d1)*k.d[0];
    } else {
        return (float) (i[0] + i[1])*k.d[0]*d0 + (float) (i[2] + i[3])*k.d[1]*d1;
    }
}

// 16 hidden units at a time: 32 rows, 16 lanes share a row
struct ds_job { // a share of an expert
    uint64_t base, from;                    // from: in host memory
    float    w;
    uint32_t pad[3];
};
typedef VM_L const ds_job * ds_jobs;

// the half of this card of the shares that the pair takes from host memory: one KB after the other, that is how the link is at its best
DS_FN void ds_fetch(const ds_args & A, const VM_C ds_layer & Y, int nf, ds_jobs J, uint32_t tok) {
    DS_PART("fetch");
    const int      t = v2_tid() & 63, b = q4_bid(), w = b*8 + ds_wave();
    const uint32_t K = Y.fk[6], N = nf*K;
#pragma clang loop unroll(disable)
    for (uint32_t u = w; u < N; u += 4*8*Q4_NB) {
        vm_u4    v[4];
        uint64_t to[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const uint32_t c = u + i*8*Q4_NB < N ? u + i*8*Q4_NB : u, q = c/K, x = c - q*K;
            uint32_t o = 0;
#pragma unroll
            for (int k = 0; k < 6; k++) {
                o = x >= Y.fk[k] ? Y.fo[k] + (x - Y.fk[k])*1024 : o;
            }
            const uint64_t from = J[q].from + o;
            to[i] = J[q].base + o;
            v[i]  = *(const VM_G vm_u4 *) (from + (uint32_t) t*16);
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            *(VM_G vm_u4 *) (to[i] + (uint32_t) t*16) = v[i];
        }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    q4_lsync();
    if (v2_tid() == 0) {
        vm_st16(A.x + DS_X_FC + (uint32_t) b*16, (vm_u4) { 0, 0, 0, tok });
    }
    ds_take<60, false, 62>(A, DS_X_FC, tok, [&](int, bool, vm_u4) DS_INL {});
    __builtin_amdgcn_buffer_wbinvl1();
    q4_lsync();
}

// 16 units of a share at a time: a card has all of its own shares, of the others the half that it has fetched
template <int F> DS_FN void ds_hidden(const ds_args & A, q4_lds L, const VM_C ds_layer & Y, int nl, int nf, ds_jobs J, uint32_t tok) {
    DS_PART("hidden");
    constexpr iq_fmt   f = iq_format(F);
    constexpr uint32_t G = IQ_NE/32, B = G*f.a, C = B + G*f.b, D = C + G*f.c;
    const int t = v2_tid(), b = q4_bid(), r = t & 31, g = t >> 5, s0 = g*5;
    VM_L float * const P = (VM_L float *) (L + D_FP);
    const iq_lds T = (iq_lds) (L + D_GR);
    iq_raw w[5];
    const int N = (nl*2 + nf)*8;
    auto share = [&](int c) DS_INL { return c < nl*16 ? c >> 4 : nl + ((c - nl*16) >> 3); };
    auto group = [&](int c) DS_INL { return c < nl*16 ? c & 15 : ((c - nl*16) & 7) + (A.k & 1)*8; };
    // the chunk is an address in SGPRs, a lane adds its row and its steps
    const uint32_t R = (uint32_t) ((r & 15) + (r >> 4)*256)*iq_row(F), va = R + s0*2*f.a, vb = R + B + s0*2*f.b, vc = R + C + s0*2*f.c;
    auto load = [&](int i, int c0) DS_INL { // always, or the arrays of the two ways are merged
        const int c = c0 < N ? c0 : 0, j = share(c);
        const v2_u2 at = *(VM_L const v2_u2 *) (J + j);
        const moe_gptr p = (moe_gptr) (((uint64_t) (uint32_t) __builtin_amdgcn_readfirstlane(at.y) << 32 | (uint32_t) __builtin_amdgcn_readfirstlane(at.x)) + (uint32_t) (group(c)*16*iq_row(F)));
        iq_load<F>(w[i], p + (size_t) (i*2*f.a), p + (size_t) (i*2*f.b), p + (size_t) (i*2*f.c), p, va, vb, vc, R + D + ((s0 + i) >> 2)*f.d, true);
    };
#pragma unroll
    for (int i = 0; i < 5; i++) {
        load(i, b);
    }
#pragma clang loop unroll(disable)
    for (int c = b; c < N; c += Q4_NB) {
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 5; i++) {
            const int s = s0 + i;
            iq_weights k;
            iq_decode<F>(k, w[i], T);
            VM_L const float * const e = (VM_L const float *) (L + D_XI + 5120) + s*2;
            acc += ds_mac<F>(k, (ds_lu4) (L + D_XI) + s*4, e[0], e[1]);
            asm volatile("" : "+v"(acc));
            load(i, c + Q4_NB);
            __builtin_amdgcn_sched_barrier(0); // or the steps overlap and need more registers than there are
        }
        P[t] = acc;
        q4_lsync();
        if (t < 16) {
            float a = 0.0f, u = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; i++) {
                a += P[i*32 + t];
                u += P[i*32 + 16 + t];
            }
            const float n = ((VM_L const float *) (L + D_MX))[24];
            uint32_t q, e;
            ds_unit(ds_swiglu(a*n, u*n, Y.limit), tok, q, e);
            if ((t & 3) == 0) {
                const bool     far = c >= nl*16;
                const uint32_t o   = (far ? DS_X_HF : DS_X_HE) + (uint32_t) (((share(c) - (far ? nl : 0))*16 + group(c))*4 + (t >> 2))*8;
                ds_st8(A.x + o, q, e);
                if (far) {
                    ds_st8(A.xm + o, q, e);
                }
            }
        }
        q4_lsync();
    }
}
// 32 rows of down at a time, 16 lanes share a row and take the columns in turn. The first half of the rows is the one that has all shares
template <int F> DS_FN void ds_down(const ds_args & A, q4_lds L, const VM_C ds_layer & Y, int nl, int nf, ds_jobs J, uint32_t tok) {
    DS_PART("down");
    constexpr iq_fmt   f = iq_format(F);
    constexpr uint32_t B = IQ_NE*8*f.a, C = B + IQ_NE*8*f.b, D = C + IQ_NE*8*f.c;
    const int t = v2_tid(), b = q4_bid(), r = t & 31, g = t >> 5;
    VM_L float * const P = (VM_L float *) (L + D_HP);
    const iq_lds T = (iq_lds) (L + D_GD);
#pragma clang loop unroll(disable)
    for (int ch = b; ch < (nl > 0 ? 160 : 80); ch += Q4_NB) {
        const int      c   = ch + (A.k & 1)*80 - (ch + (A.k & 1)*80 >= 160 ? 160 : 0), N = (ch < 80 ? nl + nf : nl)*4;
        const uint32_t row = c*32 + r;
        auto load = [&](iq_raw & w, int s) DS_INL { // step of 64 columns
            const int      x = s < N ? s : 0, i = x & 3;
            const uint64_t p = J[x >> 2].base + Y.down;
            ds_ld<F>(w, p + row*8*f.a + i*2*f.a, p + B + row*8*f.b + i*2*f.b, p + C + row*8*f.c + i*2*f.c, p + D + row*f.d, true);
        };
        iq_raw w[3];
#pragma unroll
        for (int i = 0; i < 3; i++) {
            load(w[i], g + 16*i);
        }
        float acc = 0.0f;
#pragma clang loop unroll(disable)
        for (int s = g; s < N; s += 48) {
#pragma unroll
            for (int i = 0; i < 3; i++) {
                const int  x  = s + 16*i;
                const bool on = x < N;
                iq_weights k;
                iq_decode<F>(k, w[i], T);
                const float v = ds_macu<F>(k, (ds_lu4) (L + D_HU) + (on ? x : 0)*8);
                acc += on ? v : 0.0f;
                load(w[i], x + 48);
            }
        }
        P[t] = acc;
        q4_lsync();
        if (t < 32) {
            float a = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; i++) {
                a += P[i*32 + t];
            }
            uint32_t q, e;
            ds_unit(a, tok, q, e);
            if ((t & 3) == 0) {
                const int u = c*8 + (t >> 2), k = c/40;
                const uint32_t o = DS_X_Y + (uint32_t) (A.k*1280 + u)*8;
                const uint64_t p = k == A.k ? A.x : k == (A.k ^ 1) ? A.xm : A.hx[1];
                ds_st8(p + o, q, e);
            }
        }
        q4_lsync();
    }
}

DS_FN void ds_f3(const ds_args & A, q4_lds L, const VM_C ds_layer & Y, uint32_t tok, int il) {
    DS_PART("f3");
    const int t = v2_tid(), b = q4_bid(), u0 = ds_part(DS_U, b), n = 4*(ds_part(DS_U, b + 1) - u0);
    ds_relay<96, false, 54>(A, DS_X_L, tok, 25);
    ds_relay<288, true, 55>(A, DS_X_H, tok, 27);
    VM_L float * const LG = (VM_L float *) (L + D_FU);
    ds_take<96, false, 56>(A, DS_X_L, tok, [&](int c, bool on, vm_u4 v) DS_INL { if (on) { ((ds_lu4) LG)[c] = v; } });
    ds_grid(Y.td, (VM_L uint32_t *) (L + D_GD));
    q4_lsync();
    {
        const int   i = t < 384 ? t : 0;
        const float x = LG[i], p = sqrtf(x > 40.0f ? x : __logf(1.0f + v2_exp(x))), s = p + ((VM_L const float *) (L + D_TB))[i];
        ds_top(L, p, s, LG + 384);
    }
    VM_L int * const ID = (VM_L int *) (L + D_ID);
    VM_L float * const WT = (VM_L float *) (L + D_ID + 24);
    // experts of this card: place, number in the list; missing ones: place, number in the list, first share and shares of this node; counts
    VM_L int * const HP = (VM_L int *) (L + D_FU + 8192), * const HI = HP + 6, * const FP = HP + 12, * const FI = HP + 18, * const FL = HP + 24, * const FN = HP + 30, * const HN = HP + 36;
    if (t == 0) {
        float s = 1e-20f;
#pragma unroll
        for (int i = 0; i < DS_USED; i++) {
            s += WT[i];
            FN[i] = 0;
        }
        int nh = 0, nm = 0, S[2] = { 0, 0 };
        uint32_t src = 0;
#pragma unroll
        for (int i = 0; i < DS_USED; i++) {
            WT[i] = WT[i]*1.5f/s;
            const int e = ID[i], c = ((VM_L const int8_t *) (L + D_TB + 3072))[e], at = ((VM_L const int *) (L + D_TB + 1536))[e];
            if (c == A.k) {
                HP[nh] = at;
                HI[nh] = i;
                nh++;
            }
            if (c < DS_CARDS) {
                src |= 1u << c;
            } else {
                const int l = iq_first(e, 1), n = A.k & 2 ? IQ_SH - l : l;
                FP[nm] = at;
                FI[nm] = i;
                FL[nm] = A.k & 2 ? l : 0;
                FN[nm] = n;
                S[0] += l;
                S[1] += IQ_SH - l;
                nm++;
            }
        }
        const int c0 = (int) (A.cpu[S[0] >> 4] >> ((S[0] & 15)*4)) & 15, c1 = (int) (A.cpu[S[1] >> 4] >> ((S[1] & 15)*4)) & 15;
        HN[0] = nh*IQ_SH;
        HN[1] = A.k & 2 ? S[1] - c1 : S[0] - c0;
        HN[2] = (int) (src | (S[0] > c0 ? 16u : 0u) | (S[1] > c1 ? 32u : 0u) | (c0 > 0 ? 64u : 0u) | (c1 > 0 ? 128u : 0u) | (nm > 0 ? 256u : 0u));
    }
    q4_lsync();
    q4_check_dead();
    const int      nl  = __builtin_amdgcn_readfirstlane(HN[0]), nf = __builtin_amdgcn_readfirstlane(HN[1]);
    const uint32_t src = __builtin_amdgcn_readfirstlane(HN[2]); // cards that have experts, pairs that fetch, CPUs that compute, something is missing
    ds_jobs const J = (ds_jobs) (L + D_TB);
    if (t < nl + nf) {
        const int e = t/IQ_SH;
        ds_job    j = {};
        if (t < nl) {
            j.base = Y.base + (uint64_t) (uint32_t) HP[e]*256 + (uint32_t) (t - e*IQ_SH)*Y.share;
            j.w    = WT[HI[e]];
        } else {
            int q = t - nl, m = 0, x = 0;
            j.base = A.far + (uint64_t) ((uint32_t) q*Y.share);
#pragma unroll
            for (int i = 0; i < DS_USED - 1; i++) {
                const int n = FN[i];
                const bool on = m == i && q >= n;
                q -= on ? n : 0;
                m += on ? 1 : 0;
            }
            x = FL[m] + q;
            j.from = Y.fbase + (uint64_t) (uint32_t) FP[m]*256 + (uint32_t) x*Y.share;
            j.w    = WT[FI[m]];
        }
        ((VM_L vm_u4 *) (L + D_TB))[2*t]     = (vm_u4) { (uint32_t) j.base, (uint32_t) (j.base >> 32), (uint32_t) j.from, (uint32_t) (j.from >> 32) };
        ((VM_L vm_u4 *) (L + D_TB))[2*t + 1] = (vm_u4) { __float_as_uint(j.w), 0, 0, 0 };
    }
    if (b == 0 && (A.k & 1) == 0 && (src >> 8) != 0 && t < 4) { // the CPU of this node: numbers and weights, 1/rms of the input
        const float r = ((VM_L const float *) (L + D_MX))[24];
        const vm_u4 v = t < 3 ? (vm_u4) { (uint32_t) ID[2*(t < 3 ? t : 0)], (__float_as_uint(WT[2*(t < 3 ? t : 0)]) & 0xFFFFFF00u) | tok, (uint32_t) ID[2*(t < 3 ? t : 0) + 1], (__float_as_uint(WT[2*(t < 3 ? t : 0) + 1]) & 0xFFFFFF00u) | tok }
                              : (vm_u4) { __float_as_uint(r), tok, 0, tok };
        vm_st16(A.hx[0] + DS_X_RQ + (uint32_t) (il*4 + t)*16, v);
    }
    q4_lsync();
    if (A.dump && b == 0 && t < 12 && A.k == 0) {
        ((VM_G int *) A.dumpi)[il*12 + t] = ((VM_L const int *) (L + D_ID))[t];
    }
    ds_mark(A, il, 12);
    if (nf > 0) {
        ds_fetch(A, ds_lay(Y), nf, J + nl, tok);
    }
    if (nl + nf > 0) {
        switch (Y.tgu) {
            case IQ_1S:   ds_hidden<IQ_1S>  (A, L, Y, nl, nf, J, tok); break;
            case IQ_2XXS: ds_hidden<IQ_2XXS>(A, L, Y, nl, nf, J, tok); break;
            case IQ_2XS:  ds_hidden<IQ_2XS> (A, L, Y, nl, nf, J, tok); break;
            default:      ds_hidden<IQ_2S>  (A, L, Y, nl, nf, J, tok); break;
        }
        ds_mark(A, il, 13);
        const int M = (nl + nf)*32; // 8 units each
        ds_lu4 const HU = (ds_lu4) (L + D_HU);
        auto at = [&](int c) DS_INL { return A.x + (uint32_t) (c < nl*32 ? DS_X_HE + c*16 : c < M ? DS_X_HF + (c - nl*32)*16 : DS_X_HF); };
        vm_u4 v[4];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            v[k] = vm_ld16(at(t + 512*k));
        }
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int  c  = t + 512*k;
            const bool on = c < M;
            ds_poll<2, 57>(v[k], at(c), tok, on);
            if (on) {
                const float w = J[c >> 5].w;
                v[k].y = __float_as_uint(q5_f(v[k].y & 0xFFFFFF00u)*w);
                v[k].w = __float_as_uint(q5_f(v[k].w & 0xFFFFFF00u)*w);
                HU[c] = v[k];
            }
        }
        q4_lsync();
        q4_check_dead();
        ds_mark(A, il, 14);
        switch (Y.td) {
            case IQ_2XXS: ds_down<IQ_2XXS>(A, L, Y, nl, nf, J, tok); break;
            case IQ_2XS:  ds_down<IQ_2XS> (A, L, Y, nl, nf, J, tok); break;
            case IQ_2S:   ds_down<IQ_2S>  (A, L, Y, nl, nf, J, tok); break;
            case IQ_3XXS: ds_down<IQ_3XXS>(A, L, Y, nl, nf, J, tok); break;
            default:      ds_down<IQ_2K>  (A, L, Y, nl, nf, J, tok); break;
        }
    }
    // own rows of the shared expert
    DS_PART("shared");
    ds_mark(A, il, 15);
    ds_take<288, true, 58>(A, DS_X_H, tok, DS_TO(D_SH));
    q4_lsync();
    VM_L float * const P = (VM_L float *) (L + D_HU);
    f5_slot s[4];
    auto row = [&](int i) DS_INL { return (uint32_t) (4*u0 + i); };
    ds_rows8<144>(Y.shd, 1280, n, (ds_lu4) (L + D_SH), P, row, false, s);
    ds_rows8<144>(Y.shd, 1280, n, (ds_lu4) (L + D_SH), P, row, true, s);
    ds_mark(A, il, 16);
    // who has sums for the dimensions of this card: cards with experts, of the pairs that fetch the card with this half, CPUs
    const uint32_t give = (src & 15) | ((src >> 4) & 1)*(A.k & 2 ? 2u : 1u) | ((src >> 5) & 1)*(A.k & 2 ? 8u : 4u) | ((src >> 6) & 3) << 4;
    // sums of the other pair and of the CPU come through host memory
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const int c = (A.k & 2 ? 0 : 2) + j, i = b - 33 - 3*j;
        if (((give >> c) & 1) && i >= 0 && i < 3 && ds_wave() == 7) {
            const int      x  = i*64 + (t & 63);
            const bool     on = x < 160;
            const uint32_t o  = DS_X_Y + (uint32_t) (c*640 + A.k*160 + (on ? x : 0))*16;
            vm_u4 v = vm_ld16(A.hx[0] + o);
            ds_poll<2, 59>(v, A.hx[0] + o, tok, on);
            if (on) {
                vm_st16(A.x + o, v);
            }
        }
        const int h = b - 40 - 5*j;
        if (((give >> (4 + j)) & 1) && h >= 0 && h < 5 && ds_wave() == 7) {
            const uint32_t o = DS_X_YH + (uint32_t) (j*1280 + A.k*320 + h*64 + (t & 63))*16;
            vm_u4 v = vm_ld16(A.hx[0] + o);
            ds_poll<1, 60>(v, A.hx[0] + o, tok, true);
            vm_st16(A.x + o, v);
        }
    }
    q4_lsync();
    ds_lf4 const Z = (ds_lf4) (L + D_HP);
    if (t < 64) {
        const int      c = t >> 3, u = t & 7;
        const bool     on = c < 6 && u*4 < n && ((give >> c) & 1);
        const int      unit = A.k*DS_U + u0 + u;
        const uint64_t p = A.x + (c < 4 ? DS_X_Y + (uint32_t) (c*1280 + (unit & ~1))*8 : DS_X_YH + (uint32_t) ((c - 4)*1280 + unit)*16);
        vm_f4 y = { 0.0f, 0.0f, 0.0f, 0.0f };
        vm_u4 v = { 0, 0, 0, 0 };
        if (on) {
            v = vm_ld16(p);
        }
        uint32_t spin = 0;
        for (;;) {
            const uint32_t w = c < 4 && (unit & 1) == 0 ? v.y : v.w;
            const bool miss = on && (w & 0xFF) != tok;
            if (__builtin_amdgcn_ballot_w64(miss) == 0) {
                break;
            }
            if (miss) {
                v = vm_ld16(p);
            }
            if (__builtin_expect((++spin & Q4_SPINS) == 0, 0)) {
                q4_look_up<61>(spin);
            }
        }
        if (on) {
            if (c < 4) {
                const uint32_t q = unit & 1 ? v.z : v.x;
                const float    d = q5_f((unit & 1 ? v.w : v.y) & 0xFFFFFF00u);
                y = (vm_f4) { (float) (int8_t) (q & 0xFF), (float) (int8_t) ((q >> 8) & 0xFF), (float) (int8_t) ((q >> 16) & 0xFF), (float) (int8_t) (q >> 24) }*d;
            } else {
                v.w &= 0xFFFFFF00u;
                y = __builtin_bit_cast(vm_f4, v);
            }
        }
        Z[t] = y;
    }
    q4_lsync();
    if (t < 24) {
        float y = t < n ? f5_add<9>(P + t*9) : 0.0f;
#pragma unroll
        for (int c = 0; c < 6; c++) {
            y += ((VM_L const float *) (Z + c*8))[t];
        }
        ((VM_L float *) (L + D_Y))[t] = t < n ? y : 0.0f;
    }
    q4_lsync();
}

// ---------------------------------------------------------------- start and end

DS_FN void ds_start(const ds_args & A, q4_lds L, const VM_C ds_layer * prog) {
    const int t = v2_tid(), b = q4_bid(), u0 = ds_part(DS_U, b), n = 4*(ds_part(DS_U, b + 1) - u0);
    if (t == 0) {
        *(VM_L uint32_t *) (L + Q4_L_DEAD) = 0;
    }
    if (t < 24) {
        const float x = t < n ? ((const VM_G float *) A.embd)[A.k*1280 + 4*u0 + t] : 0.0f;
#pragma unroll
        for (int h = 0; h < 4; h++) {
            ((VM_L float *) (L + D_H))[h*24 + t] = x;
        }
    }
    if (t < 4) {
        ((VM_L float *) (L + D_PRE))[t] = t == 0 ? 1.0f : 0.0f;
    }
#pragma unroll
    for (int k = 0; k < 4; k++) { // norm weights: [half layer][block][24]
        const int c = t + 512*k;
        if (c < (2*A.nlay + 1)*6) {
            const int s = c/6;
            ((ds_lu4) (L + D_NW))[c] = ds_get(A.norms + (uint64_t) ((s*Q4_NB + b)*6 + c - s*6)*16);
        }
    }
    if (b < 5) { // what not every layer has: no token of 255 layers ago
        const int c = b*512 + t;
        if (c >= 1280 && c < 1280 + (DS_X_SIZE - DS_X_HF)/16) {
            vm_st16(A.x + DS_X_HF + (uint32_t) (c - 1280)*16, (vm_u4) { 0, 0, 0, 0 });
        }
        if (c < 640) {
            vm_st16(A.x + DS_X_Y + (uint32_t) ((c/160)*640 + A.k*160 + c % 160)*16, (vm_u4) { 0, 0, 0, 0 });
        } else if (c < 1280) {
            vm_st16(A.x + DS_X_YH + (uint32_t) (((c - 640)/320)*1280 + A.k*320 + c % 320)*16, (vm_u4) { 0, 0, 0, 0 });
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    }
    if (t < 96) {
        ((VM_L v2_f2 *) (L + D_RT))[t] = ((const VM_G v2_f2 *) A.cs)[t];
    }
    q4_lsync();
}

// own part of the logits
DS_FN void ds_logits(const ds_args & A, q4_lds L, uint32_t tok) {
    DS_PART("logits");
    const int t = v2_tid(), b = q4_bid(), N = DS_VOCAB/16; // units of a card
    ds_lu4 const U = (ds_lu4) (L + D_W);
    VM_L float * const P = (VM_L float *) (L + D_W + 10240);
    ds_relay<640, true, 71>(A, DS_X_A, tok, 0);
    ds_take<640, true, 72>(A, DS_X_A, tok, DS_TO(D_W));
    ds_reduce<DS_J>(A, DS_X_PA, DS_X_MA, tok, 10);
    ds_relay<4*DS_J, false, 73>(A, DS_X_MA, tok, 20);
    ds_take<4*DS_J, false, 74>(A, DS_X_MA, tok, [&](int c, bool on, vm_u4 v) DS_INL { if (on) { ((ds_lu4) P)[c] = v; } });
    q4_lsync();
    q4_check_dead();
    const float r = 1.0f/sqrtf((P[24] + P[28 + 24] + P[56 + 24] + P[84 + 24])*(1.0f/5120.0f) + DS_EPS);
    q4_lsync();
    const int v0 = N*b/Q4_NB, v1 = N*(b + 1)/Q4_NB;
#pragma clang loop unroll(disable)
    for (int v = v0; v < v1; v += 48) {
        const int n = 4*(v1 - v < 48 ? v1 - v : 48);
        f5_slot s[4];
        auto row = [&](int i) DS_INL { return (uint32_t) (4*v + i); };
        ds_rows8<320>(A.wout, DS_VOCAB/4, n, U, P, row, false, s);
        ds_rows8<320>(A.wout, DS_VOCAB/4, n, U, P, row, true, s);
        q4_lsync();
        if (t < n) {
            const vm_f4 y = q5_quad4(f5_add<20>(P + t*20)*r);
            if ((t & 3) == 0) {
                *(VM_G vm_f4 *) (A.logits + (uint64_t) (A.k*(DS_VOCAB/4) + 4*v + t)*4) = y;
            }
        }
        q4_lsync();
    }
}

static __global__ void __launch_bounds__(Q4_NT, 1) __attribute__((amdgpu_num_vgpr(128))) ds1_main(const ds_args A) {
    __shared__ __align__(16) uint8_t lds[Q4_LDS];
    __builtin_amdgcn_s_dcache_inv();
    __builtin_amdgcn_buffer_wbinvl1();
    const q4_lds L = (q4_lds) lds;
    const VM_C ds_layer * const prog = (const VM_C ds_layer *) A.prog;
    q4_way_out();
    ds_start(A, L, prog);
    auto token = [&](int n) DS_INL { return (A.seq*41u + (uint32_t) n) % 255u + 1u; };
    ds_engram_copy(A, token(0));
    uint32_t ttop = 0, tsel = (A.seq*48u) & 0xFFFF;
#pragma clang loop unroll(disable)
    for (int il = 0; il < A.nlay; il++) {
        const VM_C ds_layer & Y = ds_lay(prog[il]);
        const uint32_t tok = token(il);
        ds_mark(A, il, 0);
        if (Y.engram >= 0 && A.eng[Y.engram]) {
            ds_engram(A, L, Y, token(0), tok);
        }
        ds_mark(A, il, 1);
        ds_push(A, L, Y.hcw[0], 2*il, DS_X_A, DS_X_PA, tok, false);
        ds_mark(A, il, 2);
        ds_a2(A, L, ds_lay(Y), tok);
        ds_mark(A, il, 3);
        ds_a3(A, L, ds_lay(Y), tok, il);
        ds_mark(A, il, 4);
        if (Y.choose) {
            if (A.vis[Y.src] > 0) {
                ds_index(A, L, ds_lay(Y), tok, tsel);
                tsel += (Y.choose & 2) ? 10 : 5;
            }
            ttop = tok;
        }
        ds_mark(A, il, 5);
        ds_a4(A, L, ds_lay(Y), tok, ttop);
        ds_mark(A, il, 6);
        ds_a5(A, L, ds_lay(Y), tok, ttop);
        ds_mark(A, il, 7);
        ds_a6(A, L, ds_lay(Y), tok);
        ds_mark(A, il, 8);
        ds_a7(A, L, ds_lay(Y), tok);
        ds_mark(A, il, 9);
        ds_post(A, L, 2*il);
        ds_push(A, L, ds_lay(Y).hcw[1], 2*il + 1, DS_X_F, DS_X_PF, tok, true);
        ds_mark(A, il, 10);
        ds_f2(A, L, ds_lay(Y), tok);
        ds_mark(A, il, 11);
        ds_f3(A, L, ds_lay(Y), tok, il);
        ds_mark(A, il, 17);
        ds_post(A, L, 2*il + 1);
    }
    ds_mark(A, A.nlay, 0);
    if (A.logits) {
        ds_push(A, L, 0, 2*A.nlay, DS_X_A, DS_X_PA, token(A.nlay), false);
        ds_logits(A, L, token(A.nlay));
    }
    ds_mark(A, A.nlay, 1);
#ifdef DS_PROF
    asm volatile("s_dcache_wb\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
#endif
    q4_done(A);
    Q4_LABEL(ds_end);
}
#else
static __global__ void __launch_bounds__(Q4_NT, 1) ds1_main(const ds_args) {}
#endif
