#pragma once

// persistent decode kernel for gfx906: one token of qwen4exp 35B-A3B (Q8_0) through the layers of one card.
// The 2048 rows of the residual streams are divided into 64 shares. 60 blocks, one per CU: 56 own one share, the last 4 own two
// and leave a part of their matrix rows to the others. The owner keeps the rows in LDS, does the element-wise steps and
// computes the matrix rows that end up in its share. Vectors travel in 16-byte chunks with a token, there are no grid barriers.

#include "gcn-vm2-kernel.cuh"

#define Q4_INL __attribute__((always_inline))
// any value: without it a variable that is set under a condition stays in registers from the previous layer on
template <typename T> static __device__ __forceinline__ T q4_any() {
    T x;
    asm("" : "=v"(x));
    return x;
}
#define Q4_NB  60
#define Q4_N1  56                   // blocks with one share
#define Q4_NT  512                  // 32 groups of 16 lanes, a group multiplies 256 weights of a row
#ifndef Q4_P
#define Q4_P   4                    // steps in flight
#endif
#define Q4_LDS (60*1024 + 128)

typedef VM_L uint8_t * q4_lds;
typedef float    v2_f3 __attribute__((ext_vector_type(3), aligned(4))); // takes 16 bytes in arrays
typedef uint32_t v2_ub4 __attribute__((vector_size(16)));
typedef vm_f4    vm_f4u __attribute__((aligned(4)));

// exchange area of a card
enum : uint32_t {
    Q4_X_XN   = 0,                          // quantized residual * norm weight, 256 groups of 3 chunks
    Q4_X_SS   = Q4_X_XN + 256*48,           // sums of squares of the streams, kind*64 + share
    Q4_X_C    = Q4_X_SS + 2*64*16,          // rows of the down projection, 2 chunks per block
    Q4_X_M    = Q4_X_C  + 2*64*16,          // mixed input, 512 chunks of 4 values
    Q4_X_QK   = Q4_X_M  + 512*16,           // q and k, 16 chunks per share
    Q4_X_AB   = Q4_X_QK + 64*16*16,         // beta, exp(gate), 1 chunk per share
    Q4_X_A    = Q4_X_AB + 64*16,            // input of the output projection, 128 groups
    Q4_X_AS   = Q4_X_A  + 128*48,           // sums of squares of its half heads, 1 chunk per share
    Q4_X_RL   = Q4_X_AS + 64*16,            // router logits, 2 chunks per block
    Q4_X_H    = Q4_X_RL + 2*64*16,          // hidden values of the 8 experts and the shared one, 1152 chunks of 4 values
    Q4_X_E    = Q4_X_H  + 1152*16,          // rows computed for the owners of two shares, 3 areas: block, wave, 2 chunks
    // full attention
    Q4_X_AQ   = Q4_X_E  + 3*Q4_N1*8*2*16,   // queries (1024 chunks), key, value, indexer query (128 each), sums (2*64)
    Q4_X_SEL  = Q4_X_AQ + 1536*16,          // histograms of the pool scores, two areas: 22 chunks per block
    Q4_X_AC   = Q4_X_SEL + 2*Q4_NB*22*16,   // partial results: block, head, 64 chunks
    Q4_X_PM   = Q4_X_AC + Q4_NB*16*64*16,   // their maximum and sum: block, head
    Q4_X_PL   = Q4_X_PM + Q4_NB*16*16,      // sums of the n-gram layer, 5 per share
    Q4_X_SIZE = Q4_X_PL + 5*64*16,
};
#define Q4_NONE 0xFFFFFFF0u                 // offset beyond every buffer: the load returns 0

// LDS
enum : int {
    Q4_L_R   = 0,                           // residual [4][32] of the share, Q4_L_SH bytes per share
    Q4_L_XN  = 512,                         // the same times the norm weight
    Q4_L_MX  = 1024,                        // mixed input [32]
    Q4_L_O   = 1152,                        // block output [32]
    Q4_L_V   = 1280,                        // [64]
    Q4_L_Z   = 1536,                        // [64]
    Q4_L_SH  = 1792,
    Q4_L_G   = 2*Q4_L_SH,                   // 1/rms of the streams [4], weights of the block output [4]
    Q4_L_ID  = Q4_L_G + 32,                 // experts [8] (int), their weights and the gate of the shared expert [9]
    Q4_L_X   = Q4_L_ID + 96,                // quantized mixed input [2048], scales [64]
    Q4_L_RT  = Q4_L_X + 2048 + 256,         // cos, sin of the token and of the pool it completes [2][32]
    Q4_L_TK  = Q4_L_RT + 512,               // q4_tok
    Q4_L_W   = Q4_L_TK + 128,               // work area
};

struct q4_hc {
    uint64_t norm, down, up, dump;
};

enum : uint32_t { Q4_K_ATTN = 1, Q4_K_PLE = 2 };

struct q4_ple { // n-gram embedding in front of a layer
    uint64_t emb, key, value, nk, nq, nc, conv, ps, pd;
};

struct q4_layer {
    uint32_t kind;
    float    eps, eps_l2, l2;
    q4_hc    hc[2];
    uint64_t out;
    uint64_t router, shgate, gex, uex, dex, gsh, ush, dsh;               // experts
    union {
        struct { uint64_t qkvz, ab, conv, dt, a, onorm, rs, rd, ss, sd; };             // linear attention: weights, conv state (all cells, own), state
        struct { uint64_t wq, wk, wv, ik, iq, qn, kn, ikn, iqn, kc, vc, ic, pk; };     // full attention: weights, norms, caches of key, value, indexer, pooled keys
    };
    uint64_t ple;
};

struct q4_inputs { // the same for all layers
    uint64_t pcell, pidx;                   // pools: cell of the pooled key, 4 cells
    int32_t  npool, ntop, nkv;
    float    theta;                         // step of the rotary frequencies, 0: no full attention
};

struct q4_tok { // inputs of the token, travel with the arguments
    int32_t pos[4], npos[4];                // of the token, of the first member of the pool it completes
    int32_t nidx[4];                        // cells of this pool
    int32_t tail[4];                        // 3 cells after the last pool
    int32_t cell, icell, s_copy, nrep;      // cache row, that of the indexer, row of the states, cell of the pooled key
    int32_t vis[4];                         // first visible pool, number of visible pools
};
struct q4_upd { // changes of an input array: chunks of 16 bytes from host memory
    uint64_t src, dst;
    int64_t  n;
};

struct q4_args {
    const q4_layer * L;
    uint64_t         x;                     // exchange area
    uint64_t         in, out;               // residual in VRAM
    uint64_t         hin, hout;             // residual in host memory: from the previous, for the next card
    uint32_t *       abort;
    uint64_t *       prof;
    vm_gate          gate;
    q4_hc            hd;                    // output head, 0: none
    uint64_t         wout, y;
    int32_t          vrows, r0, r1;         // rows of wout, own part
    int32_t          yo;                    // logit of row 0 of wout
    uint32_t         xt;                    // token of the input of wout
    uint64_t         hx;                    // host memory: this input on its way to the other cards
    uint64_t         yh;                    // host memory: logits, 0: they go to y
    uint32_t *       fin;                   // blocks of this card that are done, null: not counted
    uint32_t *       done;                  // host memory: the last launch that is done
    uint32_t         fin_last, run;         // fin after this launch, its number
    uint32_t         tok0;
    int32_t          nl;
    int32_t          embd;                  // the input is an embedding, all streams start with it
    int32_t          cut;                   // tests: number of operations, 0: all
    q4_upd           up[4];                 // pool arrays, n-gram embedding
    uint64_t         ds, dd;                // copies of the states: added to the addresses of the old, the new ones
    q4_tok           tk;
};

#ifdef Q4_MARK_ASM
#define Q4_OP(name) asm volatile(";OP " name)
#else
#define Q4_OP(name)
#endif

static __device__ __forceinline__ const VM_C q4_inputs & q4_in(const q4_args & A) { // behind the layers
    return *(const VM_C q4_inputs *) (uint64_t) (A.L + A.nl);
}

#define q4_tk(L, field) __builtin_amdgcn_readfirstlane(*(VM_L const int32_t *) ((L) + Q4_L_TK + offsetof(q4_tok, field)))

// a new copy of the pointer: the fields are loaded where they are used, not kept in registers from one operation to the next
static __device__ __forceinline__ const VM_C q4_layer & q4_lay(const VM_C q4_layer & y) {
    uint64_t p = (uint64_t) &y;
    asm volatile("" : "+s"(p));
    return *(const VM_C q4_layer *) p;
}

#define Q4_OPS 12                           // tokens per half layer

#ifdef Q4_PROF
static __device__ __forceinline__ void q4_mark(const q4_args & A, uint32_t tok, int phase) {
    if (threadIdx.x < 64 && A.prof) {
        const uint64_t t = __builtin_amdgcn_s_memrealtime();
        if (threadIdx.x == 0) {
            ((VM_G uint64_t *) A.prof)[((tok - A.tok0) % (4*Q4_OPS)*4 + phase)*64 + blockIdx.x] = t;
        }
    }
}
#else
#define q4_mark(A, op, phase)
#endif

// ---------------------------------------------------------------- helpers

// the block number, opaque to the optimizer like v2_tid(); plain "s" operands do not compile in this kernel
static __device__ __forceinline__ int q4_bid() {
    int b;
    asm volatile("v_readfirstlane_b32 %0, %1" : "=s"(b) : "v"((int) blockIdx.x));
    return b;
}
static __device__ __forceinline__ int q4_sh0(int b) { return b < Q4_N1 ? b : 2*b - Q4_N1; } // first share of block b
static __device__ __forceinline__ int q4_nsh(int b) { return b < Q4_N1 ? 1 : 2; }

// barrier for LDS only: __syncthreads() also waits for all loads and stores in flight
static __device__ __forceinline__ void q4_lsync() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

struct q4_slot {
    vm_u4    w;
    uint32_t d;
};

static __device__ __forceinline__ __amdgpu_buffer_rsrc_t q4_rsrc(uint64_t p, uint32_t n) {
    return __builtin_amdgcn_make_buffer_rsrc((void *) p, (short) 0, n, 0x00027000);
}
static __device__ __forceinline__ vm_u4 q4_ld16(__amdgpu_buffer_rsrc_t r, uint32_t vo, uint32_t so) {
    return __builtin_bit_cast(vm_u4, __builtin_amdgcn_raw_buffer_load_b128(r, vo, so, 3));
}
// row of a repacked Q8_0 matrix with M rows, KP groups per row incl. padding; row < 0: zeros
template <int KP> static __device__ __forceinline__ q4_slot q4_row(uint64_t p, uint32_t M, int row, uint32_t vw, uint32_t vs) {
    const bool     ok = row >= 0;
    const uint32_t r  = ok ? row : 0;
    const auto     b  = q4_rsrc(p, ok ? M*KP*34 : 0u);
    q4_slot s;
    s.w = q4_ld16(b, vw, r*(KP*32));
    s.d = (uint32_t) __builtin_amdgcn_raw_buffer_load_b16(b, vs, (ok ? M*KP*32 : 0u) + r*(KP*2), 3);
    return s;
}
static __device__ __forceinline__ float q4_dot(const q4_slot & s, vm_u4 a) {
    int t;
    VM_DOT4Z(t, s.w.x, a.x); VM_DOT4(t, s.w.y, a.y); VM_DOT4(t, s.w.z, a.z); VM_DOT4(t, s.w.w, a.w);
    return (float) t*vm_h2f(s.d);
}
static __device__ __forceinline__ float q4_sum4(float x) {
    x += vm_dppf<0x4E>(x);
    x += vm_dppf<0xB1>(x);
    return x;
}
static __device__ __forceinline__ float q4_sum8(float x) {
    x += vm_dppf<0x141>(x);
    return q4_sum4(x);
}
static __device__ __forceinline__ float q4_dot4(vm_f4 a, vm_f4 b) {
    return a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
}
static __device__ __forceinline__ float q4_sigm(float x) { return 1.0f/(1.0f + v2_exp(-x)); }
static __device__ __forceinline__ float q4_silu(float x) { return x*q4_sigm(x); }

static __device__ __forceinline__ vm_u4 q4_f3(float a, float b, float c, uint32_t tok) {
    return (vm_u4) { __float_as_uint(a), __float_as_uint(b), __float_as_uint(c), tok << 16 };
}
static __device__ __forceinline__ v2_f3 q4_g3(vm_u4 v) {
    return (v2_f3) { __uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z) };
}
// 4 floats without their low 8 bits
static __device__ __forceinline__ vm_u4 q4_pack4(vm_f4 v, uint32_t tok) {
    const vm_u4 x = __builtin_bit_cast(vm_u4, v) >> 8u;
    return (vm_u4) { x.x | (x.y << 24), (x.y >> 8) | (x.z << 16), (x.z >> 16) | (x.w << 8), tok << 16 };
}
static __device__ __forceinline__ vm_f4 q4_unpack4(vm_u4 w) {
    const vm_u4 x = { w.x << 8, (w.y << 16) | ((w.x >> 16) & 0xFF00), (w.z << 24) | ((w.y >> 8) & 0xFFFF00), w.z & 0xFFFFFF00 };
    return __builtin_bit_cast(vm_f4, x);
}

// group of 32 values, 4 per lane
static __device__ __forceinline__ uint32_t q4_quant(vm_f4 v, float & d) {
    const float a   = vm_max8(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    const float inv = a > 0.0f ? 127.0f/a : 0.0f;
    d = a/127.0f;
    const int q0 = (int) roundf(v.x*inv), q1 = (int) roundf(v.y*inv), q2 = (int) roundf(v.z*inv), q3 = (int) roundf(v.w*inv);
    return (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((uint32_t) (q3 & 0xFF) << 24);
}
// lane j of the group sends a part of it: [q0 q1 q2 t] [q3 q4 q5 t] [q6 q7 d t]
static __device__ __forceinline__ void q4_emit(vm_f4 v, int j, uint32_t tok, uint64_t dst) {
    float d;
    const uint32_t q  = q4_quant(v, d);
    const uint32_t a1 = vm_dpp<0x101>(q), a2 = vm_dpp<0x102>(q); // from the next lanes
    if (j == 0 || j == 3 || j == 6) {
        vm_st16(dst + (j == 0 ? 0 : j == 3 ? 16 : 32), (vm_u4) { q, a1, j == 6 ? __float_as_uint(d) : a2, tok << 16 });
    }
}

// lane t takes the chunks t, t + 512, ... < N; off(c): place in the exchange area or Q4_NONE, put(c, words)
template <int N, class O, class F>
static __device__ __forceinline__ void q4_gather(const q4_args & A, uint32_t tok, O && off, F && put) {
    constexpr int IT = (N + Q4_NT - 1)/Q4_NT;
    const int  t = v2_tid();
    const auto r = q4_rsrc(A.x, Q4_X_SIZE);
    tok &= 0xFFFF;
    vm_u4 v[IT];
#pragma unroll
    for (int k = 0; k < IT; k++) {
        const int c = t + k*Q4_NT;
        v[k] = q4_ld16(r, c < N ? off(c) : Q4_NONE, 0);
    }
#pragma unroll
    for (int k = 0; k < IT; k++) {
        const int      c = t + k*Q4_NT;
        const uint32_t o = c < N ? off(c) : Q4_NONE;
        if (o != Q4_NONE) {
            vm_u4 x = v[k];
            if ((x.w >> 16) != tok) {
                x = v2_wait(A.x + o, tok, true, A.abort);
            }
            put(c, x);
        }
    }
}

// chunk c = 3*group + j of a quantized vector
static __device__ __forceinline__ void q4_put_q(int c, vm_u4 v, VM_L uint8_t * X, VM_L float * XS) {
    const int g = c/3, j = c - g*3;
    VM_L uint32_t * p = (VM_L uint32_t *) X + g*8 + j*3;
    if (j < 2) {
        *(VM_L v2_u3 *) p = (v2_u3) { v.x, v.y, v.z };
    } else {
        *(VM_L v2_u2 *) p = (v2_u2) { v.x, v.y };
        XS[g] = __uint_as_float(v.z);
    }
}

// the mixed input: every lane gets 4 values, the quantized vector goes to LDS
static __device__ __forceinline__ vm_f4 q4_take_mixed(const q4_args & A, q4_lds L, uint32_t tok) {
    vm_f4 x = { 0.0f, 0.0f, 0.0f, 0.0f };
    q4_gather<512>(A, tok, [&](int c) Q4_INL { return Q4_X_M + (uint32_t) c*16; }, [&](int, vm_u4 v) Q4_INL { x = q4_unpack4(v); });
    const int t = v2_tid();
    float d;
    const uint32_t q = q4_quant(x, d);
    ((VM_L uint32_t *) (L + Q4_L_X))[t] = q;
    if ((t & 7) == 0) {
        ((VM_L float *) (L + Q4_L_X + 2048))[t >> 3] = d;
    }
    return x;
}

// ns steps with Q4_P loads in flight. The slots are loaded in a fixed order and unconditionally (load() returns zeros beyond the
// end), so the compiler waits for one step at a time; the last round has no loads that would delay the results.
// extra() runs after the first E steps
template <int E, class S, class LD, class ST, class EX>
static __device__ __forceinline__ void q4_run(S * s, int ns, LD && load, ST && step, EX && extra) {
    for (int i = 0; ; i += Q4_P) {
        if (i + Q4_P >= ns) {
#pragma unroll
            for (int p = 0; p < Q4_P; p++) {
                step(s[p], i + p);
            }
            break;
        }
#pragma unroll
        for (int p = 0; p < Q4_P; p++) {
            step(s[p], i + p);
            load(s[p], i + Q4_P + p);
            if (p == E - 1 && i == 0) {
                extra();
            }
        }
    }
}

// Rows computed for the blocks with two shares. P[step][32]: partial sums of the groups of lanes, a wave has 4 of them.
// HALF: they belong to two rows, otherwise to one. Every wave sends its sums of the first 4 (2) steps
template <bool HALF> static __device__ __forceinline__ void q4_send_extra(const q4_args & A, int area, VM_L const float * P, uint32_t tok) {
    const int t = v2_tid(), l = t & 15, w = t >> 6;
    if ((t & 63) < 16) {
        const uint64_t dst = A.x + Q4_X_E + ((area*Q4_N1 + q4_bid())*8 + w)*32;
        float x = P[(l >> 2)*32 + w*4 + (l & 3)];
        x += vm_dppf<0xB1>(x);
        if (HALF) {
            const float y = vm_dppf<0x102>(x);
            if (l == 0 || l == 4) {
                vm_st16(dst + l*4, q4_f3(x, y, 0.0f, tok));
            }
        } else {
            x += vm_dppf<0x4E>(x);
            const float y = vm_dppf<0x104>(x), z = vm_dppf<0x108>(x);
            if (l == 0 || l == 12) {
                vm_st16(dst + (l ? 16 : 0), q4_f3(x, y, z, tok));
            }
        }
    }
}
// the owner puts F steps into the rows g0.. of P
template <bool HALF, int F> static __device__ __forceinline__ void q4_take_extra(const q4_args & A, int area, VM_L float * P, int g0, uint32_t tok) {
    const int k = q4_bid() - Q4_N1;
    q4_gather<F*8>(A, tok, [&](int c) Q4_INL {
        const int x = k*F + (c >> 3), j = x/Q4_N1, h = x - j*Q4_N1;
        return Q4_X_E + (uint32_t) (((area*Q4_N1 + h)*8 + (c & 7))*2 + (HALF ? j : j/3))*16;
    }, [&](int c, vm_u4 v) Q4_INL {
        const int   x = k*F + (c >> 3), j = x/Q4_N1;
        const v2_f3 f = q4_g3(v);
        *(VM_L vm_f4 *) (P + (g0 + (c >> 3))*32 + (c & 7)*4) =
            HALF ? (vm_f4) { f.x, 0.0f, f.y, 0.0f } : (vm_f4) { j == 1 ? f.y : j == 2 ? f.z : f.x, 0.0f, 0.0f, 0.0f };
    });
}

// ---------------------------------------------------------------- residual: set it or add the block output, publish the next input

enum : int { Q4_R_ADD, Q4_R_LOAD, Q4_R_EMBD, Q4_R_KEEP };

static __device__ __forceinline__ void q4_res(const q4_args & A, q4_lds L, int mode, uint64_t x, uint64_t norm, uint64_t dump, uint64_t host, uint32_t tok) {
    Q4_OP("res");
    const int t = v2_tid(), b = q4_bid(), v = t >> 6;
    if (v < q4_nsh(b)) {
        const q4_lds S = L + v*Q4_L_SH;
        const bool on = (t & 63) < 32;
        const int  sh = q4_sh0(b) + v, s = (t >> 3) & 3, j = t & 7, e = (s*2048 + 32*sh)/4 + j;
        VM_L vm_f4 * R = (VM_L vm_f4 *) (S + Q4_L_R) + (t & 31);
        vm_f4 w = { 0.0f, 0.0f, 0.0f, 0.0f }, r = w;
        if (norm) {
            w = ((const VM_G vm_f4 *) norm)[e];
        }
        if (mode == Q4_R_LOAD || mode == Q4_R_EMBD) {
            r = ((const VM_G vm_f4 *) x)[mode == Q4_R_EMBD ? 8*sh + j : e];
        } else {
            r = *R;
            if (mode == Q4_R_ADD) {
                r += ((VM_L float *) (L + Q4_L_G))[4 + s]*((VM_L vm_f4 *) (S + Q4_L_O))[j];
            }
        }
        if (on) {
            *R = r;
            if (dump) {
                ((VM_G vm_f4 *) dump)[e] = r;
            }
            if (host) {
                vm_st16(host + (sh*32 + (t & 31))*16, q4_pack4(r, A.tok0));
            }
        }
        if (norm) {
            const float ss = q4_sum8(q4_dot4(r, r));
            const vm_f4 y  = r*w;
            const float s0 = vm_lane(ss, 0), s1 = vm_lane(ss, 8), s2 = vm_lane(ss, 16), s3 = vm_lane(ss, 24);
            if (on) {
                ((VM_L vm_f4 *) (S + Q4_L_XN))[t & 31] = y;
                q4_emit(y, j, tok, A.x + Q4_X_XN + (s*64 + sh)*48);
            }
            if ((t & 63) < 2) {
                vm_st16(A.x + Q4_X_SS + (j*64 + sh)*16, j == 0 ? q4_f3(s0, s1, s2, tok) : q4_f3(s3, 0.0f, 0.0f, tok));
            }
        }
    }
    q4_mark(A, tok - 1, 0);
}

// tells the host that everything is written
static __device__ __forceinline__ void q4_done(const q4_args & A) {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    if (A.fin && threadIdx.x < 64 && vm_s_add(vm_sptr(A.fin), 1) + 1 == A.fin_last && threadIdx.x == 0) {
        *(VM_G volatile uint32_t *) A.done = A.run;
    }
}

// takes the residual from the previous card
static __device__ __forceinline__ void q4_recv(const q4_args & A, q4_lds L) {
    Q4_OP("recv");
    const int t = v2_tid(), b = q4_bid(), sh0 = q4_sh0(b);
    const uint32_t tok = A.tok0 & 0xFFFF;
    if (t < 64) { // the wait takes milliseconds, one wave looks at one chunk
        const uint64_t p = A.hin + (uint64_t) sh0*512;
        uint32_t spin = 0;
        while (__builtin_amdgcn_readfirstlane(((const VM_G volatile uint32_t *) p)[3] >> 16) != tok) {
            __builtin_amdgcn_s_sleep(12);
            if (v2_give_up(spin, A.abort, tok | 0x50000)) {
                break;
            }
        }
    }
    __syncthreads();
    if (t < 32*q4_nsh(b)) {
        const vm_u4 v = v2_wait(A.hin + (uint64_t) (sh0*32 + t)*16, tok, true, A.abort);
        ((VM_L vm_f4 *) (L + (t >> 5)*Q4_L_SH + Q4_L_R))[t & 31] = q4_unpack4(v);
    }
    __syncthreads();
}

// ---------------------------------------------------------------- hyper-connection, down projection (8192 x 260, output head: 256)
// block b: rows 4b.., b < 20: row 240 + b; the last 4 rows are the gates of the block output

static __device__ __forceinline__ void q4_down(const q4_args & A, q4_lds L, uint64_t w, int rows, float eps, uint32_t ti, uint32_t to) {
    Q4_OP("down");
    const int t = v2_tid(), b = q4_bid(), l = t & 15, qw = t >> 4;
    q4_slot s[5];
#pragma unroll
    for (int k = 0; k < 5; k++) {
        s[k] = q4_row<257>(w, rows, k < 4 ? 4*b + k : b < rows - 240 ? 240 + b : -1, t*16, (t >> 1)*2);
    }
    VM_L uint8_t * const X  = L + Q4_L_W;
    VM_L float *   const XS = (VM_L float *) (X + 8192), * const G = (VM_L float *) (L + Q4_L_G);
    VM_L vm_f4 *   const P  = (VM_L vm_f4 *) (XS + 256);
    VM_L float *   const Pe = (VM_L float *) (P + 8);
    v2_f3 ss = { 0.0f, 0.0f, 0.0f };
    q4_gather<896>(A, ti, [&](int c) Q4_INL { return Q4_X_XN + (uint32_t) c*16; }, [&](int c, vm_u4 v) Q4_INL {
        if (c < 768) {
            q4_put_q(c, v, X, XS);
        } else {
            ss = q4_g3(v);
        }
    });
    if (t >= 256 && t < 384) { // waves 4 and 5 hold the sums of squares
        const float a0 = rsqrtf(vm_sum64(ss.x)/2048.0f + eps), a1 = rsqrtf(vm_sum64(ss.y)/2048.0f + eps), a2 = rsqrtf(vm_sum64(ss.z)/2048.0f + eps);
        if ((t & 63) == 0) {
            if (t < 320) {
                *(VM_L v2_f3 *) G = (v2_f3) { a0, a1, a2 };
            } else {
                G[3] = a0;
            }
        }
    }
    __syncthreads();
    q4_mark(A, ti, 0);
    const vm_u4 a  = ((VM_L vm_u4 *) X)[t];
    const float as = XS[t >> 1]*G[qw >> 3]*0.25f;
    float y[5];
#pragma unroll
    for (int k = 0; k < 5; k++) {
        y[k] = vm_sum64(q4_dot(s[k], a)*as);
    }
    if ((t & 63) == 0) {
        P[t >> 6]  = (vm_f4) { y[0], y[1], y[2], y[3] };
        Pe[t >> 6] = y[4];
    }
    __syncthreads();
    if (t < 64) {
        const vm_f4 v = P[l & 7];
        const float v0 = q4_sum8(v.x), v1 = q4_sum8(v.y), v2 = q4_sum8(v.z), v3 = q4_sum8(v.w), v4 = q4_sum8(Pe[l & 7]);
        if (t < 2) {
            vm_st16(A.x + Q4_X_C + (2*b + t)*16, t == 0 ? q4_f3(v0, v1, v2, to) : q4_f3(v3, v4, 0.0f, to));
        }
    }
    q4_mark(A, ti, 1);
}

// ---------------------------------------------------------------- hyper-connection, up projection (256 x 8192) and mean of the gated streams

static __device__ __forceinline__ void q4_up(const q4_args & A, q4_lds L, uint64_t w, uint32_t ti, uint32_t to, uint64_t hx) {
    Q4_OP("up");
    const int t = v2_tid(), b = q4_bid(), l = t & 15, qw = t >> 4, sh0 = q4_sh0(b), nv = q4_nsh(b);
    q4_slot s[8];
#pragma unroll
    for (int k = 0; k < 8; k++) {
        s[k] = q4_row<9>(w, 8192, k < 4*nv ? (k & 3)*2048 + 32*(sh0 + (k >> 2)) : -1, qw*288 + l*16, qw*18 + (l >> 1)*2);
    }
    VM_L float * const Y = (VM_L float *) (L + Q4_L_W), * const YS = Y + 320, * const G = (VM_L float *) (L + Q4_L_G);
    VM_L uint32_t * const YQ = (VM_L uint32_t *) (Y + 256);
    q4_gather<2*Q4_NB>(A, ti, [&](int c) Q4_INL { return Q4_X_C + (uint32_t) c*16; }, [&](int c, vm_u4 v) Q4_INL {
        const int   i = c >> 1;
        const v2_f3 f = q4_g3(v);
        if ((c & 1) == 0) {
            *(VM_L v2_f3 *) (Y + 4*i) = f;
        } else {
            Y[4*i + 3] = f.x;
            if (i < 16) {
                Y[240 + i] = f.y;
            } else if (i < 20) {
                G[4 + i - 16] = 2.0f*q4_sigm(f.y);
            }
        }
    });
    __syncthreads();
    q4_mark(A, ti, 0);
    if (t < 64) {
        const vm_f4 y = ((VM_L vm_f4 *) Y)[t];
        float d;
        YQ[t] = q4_quant((vm_f4) { q4_silu(y.x), q4_silu(y.y), q4_silu(y.z), q4_silu(y.w) }, d);
        if ((t & 7) == 0) {
            YS[t >> 3] = d;
        }
    }
    __syncthreads();
    const vm_u4 a  = ((VM_L vm_u4 *) YQ)[l];
    const float as = YS[l >> 1];
#pragma unroll
    for (int v = 0; v < 2; v++) {
        if (v < nv) {
            float m = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                m += ((VM_L float *) (L + v*Q4_L_SH + Q4_L_XN))[k*32 + qw]*G[k]*q4_sigm(vm_sum16(q4_dot(s[v*4 + k], a)*as));
            }
            if (l == 0) {
                ((VM_L float *) (L + v*Q4_L_SH + Q4_L_MX))[qw] = m*0.25f;
            }
        }
    }
    __syncthreads();
    q4_mark(A, ti, 1);
    if (t < 128 && (t & 63) < 8 && (t >> 6) < nv) {
        const uint32_t o = ((sh0 + (t >> 6))*8 + l)*16;
        const vm_u4    v = q4_pack4(((VM_L vm_f4 *) (L + (t >> 6)*Q4_L_SH + Q4_L_MX))[l], to);
        vm_st16(A.x + Q4_X_M + o, v);
        if (hx) {
            vm_st16(hx + o, v);
        }
    }
    q4_mark(A, ti, 2);
}

// ---------------------------------------------------------------- linear attention: q, k, v, z, beta, alpha and the convolution
// share s: rows 64s.. of (q, k), of v and of z, row s of beta_alpha

static __device__ __forceinline__ void q4_qkvz(const q4_args & A, q4_lds L, const VM_C q4_layer & Y, uint32_t ti, uint32_t to) {
    Q4_OP("qkvz");
    constexpr int N = 48, NX = 176, F = NX/4; // steps of a share, steps for the owners of two shares
    const int  t = v2_tid(), b = q4_bid(), l = t & 15, qw = t >> 4, sh0 = q4_sh0(b), nv = q4_nsh(b), v = t >> 8, u = t & 255, sh = sh0 + v;
    const bool one = b < Q4_N1;
    const int  g0  = one ? 4 : 0; // P row of the first own step
    const uint32_t vw = (qw >> 3)*2080 + (qw & 7)*256 + l*16, vs = (qw >> 3)*130 + (qw & 7)*16 + (l >> 1)*2;
    const uint64_t wp = Y.qkvz;
    auto load = [&](q4_slot & s, int j) Q4_INL {
        int ss = sh0, i = j - g0;
        if (one && j < 4) {
            const int x = b + Q4_N1*j, k = x/F;
            ss = x < NX ? Q4_N1 + 1 + 2*k : -1;
            i  = 4 + x - k*F; // the first 4 steps of the second share stay with the owner
        } else if (i >= N) {
            ss = one ? -1 : sh0 + 1;
            i -= N;
            ss = i < 4 ? ss : -1;
        }
        s = q4_row<65>(wp, 12288, ss < 0 ? -1 : 64*ss + (i >> 4)*4096 + (i & 15)*4, vw, vs);
    };
    q4_slot s[Q4_P];
#pragma unroll
    for (int p = 0; p < Q4_P; p++) {
        load(s[p], p);
    }

    VM_L uint8_t * const X  = L + Q4_L_X;
    VM_L float *   const XS = (VM_L float *) (X + 2048), * const P = (VM_L float *) (L + Q4_L_W), * const CV = P + (2*N + Q4_P)*32, * const T = CV + 256*8;
    v2_u3 cs = { 0, 0, 0 };
    vm_u4 ck = { 0, 0, 0, 0 };
    v2_u2 wb = { 0, 0 };
    float nw = 0.0f;
    uint32_t db = 0;
    const uint64_t rs = Y.rs + A.ds + (uint64_t) q4_tk(L, s_copy)*(8192*12);
    if (v < nv) {
        const int ch = 64*sh + (u & 63) + (u & 64 ? 4096 : 0);
        if (u < 128) { // convolution: state and taps of the channels of (q, k) and v
            cs = *(const VM_G v2_u3 *) (rs + (uint64_t) ch*12);
            ck = ((const VM_G vm_u4 *) Y.conv)[ch];
            nw = ((const VM_G float *) Y.onorm)[64*(sh & 1) + (u & 63)];
        }
        wb = ((const VM_G v2_u2 *) (Y.ab + (uint64_t) sh*2080))[u];
        db = ((const VM_G uint16_t *) (Y.ab + 64*2080 + (uint64_t) sh*130))[u >> 2];
    }
    q4_take_mixed(A, L, ti);
    if (v < nv && u < 128) {
        *(VM_L v2_u3 *) (CV + (v*128 + u)*8)     = cs;
        *(VM_L vm_u4 *) (CV + (v*128 + u)*8 + 4) = ck;
        if (u < 64) {
            T[v*64 + u] = nw;
        }
    }
    __syncthreads();
    q4_mark(A, ti, 0);
    const vm_u4 a  = ((VM_L vm_u4 *) X)[t & 127];
    const float as = XS[(t & 127) >> 1];
    if (v < nv) {
        int z;
        const v2_u2 x = ((VM_L v2_u2 *) X)[u];
        VM_DOT4Z(z, wb.x, x.x);
        VM_DOT4(z, wb.y, x.y);
        const float y = vm_sum64((float) z*vm_h2f(db)*XS[u >> 2]);
        if ((t & 63) == 0) {
            T[128 + (t >> 6)] = y;
        }
    }
    q4_run<4>(s, N + 4, load, [&](const q4_slot & x, int j) Q4_INL {
        const float y = vm_sum16(q4_dot(x, a)*as);
        if (l == 0 && j < N + 4) {
            P[j*32 + qw] = y;
        }
    }, [&]() Q4_INL {
        if (one) {
            q4_send_extra<false>(A, 0, P, to);
        }
    });
    if (!one) {
        q4_take_extra<false, F>(A, 0, P, N + 4, to);
    }
    __syncthreads();
    q4_mark(A, ti, 1);
    if (v < nv) { // 4 lanes per row
        const q4_lds S = L + v*Q4_L_SH;
        const int    i = u >> 2, g = u & 3;
        const VM_L v2_f2 * p = (const VM_L v2_f2 *) (P + (g0 + v*N + (i >> 2))*32 + (i & 3)*8) + g;
        const v2_f2 p0 = p[0], p1 = p[256], p2 = p[512];
        const float x0 = q4_sum4(p0.x + p0.y), x1 = q4_sum4(p1.x + p1.y), x2 = q4_sum4(p2.x + p2.y);
        if (g < 2) {
            const float x = g == 0 ? x0 : x1;
            VM_L float * const c = CV + (v*128 + g*64 + i)*8;
            const v2_f3 s3 = *(VM_L v2_f3 *) c;
            const vm_f4 k4 = *(VM_L vm_f4 *) (c + 4);
            const float y  = q4_silu(s3.x*k4.x + s3.y*k4.y + s3.z*k4.z + x*k4.w);
            *(VM_G v2_f3 *) (Y.rd + A.dd + (uint64_t) (64*sh + i + g*4096)*12) = (v2_f3) { s3.y, s3.z, x };
            (g == 0 ? T + 144 + v*64 : (VM_L float *) (S + Q4_L_V))[i] = y;
            if (g == 0) {
                ((VM_L float *) (S + Q4_L_Z))[i] = q4_sigm(x2)*T[v*64 + i];
            }
        }
    }
    __syncthreads();
    if (t < 128 && (t >> 6) < nv) {
        const int   w = t >> 6, i = t & 63, r = sh0 + w;
        const float dt = ((const VM_C float *) Y.dt)[r & 31], aa = ((const VM_C float *) Y.a)[r & 31];
        const float yb = q4_sum4(T[128 + w*4 + (i & 3)]);
        const vm_f4 y  = ((VM_L vm_f4 *) (T + 144))[w*16 + (i & 15)];
        if (i < 16) {
            vm_st16(A.x + Q4_X_QK + (r*16 + i)*16, q4_pack4(y, to));
        }
        if (i == 0) {
            const float e = r < 32 ? q4_sigm(yb) : v2_exp(logf(1.0f + v2_exp(yb + dt))*aa);
            vm_st16(A.x + Q4_X_AB + r*16, q4_f3(e, 0.0f, 0.0f, to));
        }
    }
    q4_mark(A, ti, 2);
}

// ---------------------------------------------------------------- linear attention: state update, a share has half of the columns of a head

static __device__ __forceinline__ void q4_gdn(const q4_args & A, q4_lds L, const VM_C q4_layer & Y, uint32_t ti, uint32_t to) {
    Q4_OP("gdn");
    const int t = v2_tid(), b = q4_bid(), v = t >> 8, u = t & 255, nv = q4_nsh(b), sh0 = q4_sh0(b), sh = sh0 + v, h = sh >> 1, hq = h & 15, col = u >> 2;
    const uint64_t so = (uint64_t) h*65536 + (64*(sh & 1) + col)*512 + (u & 3)*16;
    const uint64_t ss = Y.ss + A.ds + (uint64_t) q4_tk(L, s_copy)*(524288*4), sd = Y.sd + A.dd;
    vm_f4 S[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        S[j] = q4_any<vm_f4>();
    }
    if (v < nv) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
            S[j] = *(const VM_G vm_f4 *) (ss + so + j*64);
        }
    }
    VM_L float * const Q = (VM_L float *) (L + Q4_L_W) + v*512, * const T = Q + 256;
    VM_L float * const OA = (VM_L float *) (L + Q4_L_W) + 4096; // [2][2][64], q4_out() does not write here before its barrier
    q4_gather<512>(A, ti, [&](int) Q4_INL {
        return v >= nv || u >= 66 ? Q4_NONE : u >= 64 ? Q4_X_AB + (u == 64 ? h : 32 + h)*16 : Q4_X_QK + ((u & 32) + 2*hq)*256 + (u & 31)*16;
    }, [&](int, vm_u4 x) Q4_INL {
        if (u < 64) {
            ((VM_L vm_f4 *) Q)[u] = q4_unpack4(x);
        } else {
            T[u - 64] = __uint_as_float(x.x);
        }
    });
    __syncthreads();
    q4_mark(A, ti, 0);
    if (v < nv) {
        const q4_lds K = L + v*Q4_L_SH;
        const float be = T[0], eg = T[1], x = ((VM_L float *) (K + Q4_L_V))[col];
        VM_L const vm_f4 * const q = (VM_L const vm_f4 *) Q + (u & 3), * const k = q + 32;
        float sq = 0.0f, sk = 0.0f, kv = 0.0f, o = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const vm_f4 qj = q[j*4], kj = k[j*4];
            sq += q4_dot4(qj, qj);
            sk += q4_dot4(kj, kj);
            kv += q4_dot4(S[j], kj);
        }
        const float nq = rsqrtf(q4_sum4(sq)/128.0f + Y.eps_l2)*Y.l2, nk = rsqrtf(q4_sum4(sk)/128.0f + Y.eps_l2)*Y.l2;
        const float de = (x - eg*q4_sum4(kv)*nk)*be*nk;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            S[j] = eg*S[j] + k[j*4]*de;
            o   += q4_dot4(S[j], q[j*4]);
            *(VM_G vm_f4 *) (sd + so + j*64) = S[j];
        }
        o = q4_sum4(o)*nq*Y.l2;
        if ((u & 3) == 0) {
            OA[v*128 + col]      = o;
            OA[v*128 + 64 + col] = o*((VM_L float *) (K + Q4_L_Z))[col];
        }
    }
    __syncthreads();
    q4_mark(A, ti, 1);
    if (t < 128 && (t >> 6) < nv) {
        VM_L float * const O = OA + (t >> 6)*128;
        const int   i = t & 63, r = sh0 + (t >> 6);
        const vm_f4 p = ((VM_L vm_f4 *) O)[i & 15], y = ((VM_L vm_f4 *) (O + 64))[i & 15];
        const float ss = vm_sum16(q4_dot4(p, p));
        if (i < 16) {
            q4_emit(y, i & 7, to, A.x + Q4_X_A + (2*r + (i >> 3))*48);
        }
        if (i == 0) {
            vm_st16(A.x + Q4_X_AS + r*16, q4_f3(ss, 0.0f, 0.0f, to));
        }
    }
    q4_mark(A, ti, 2);
}

// ---------------------------------------------------------------- output projection of both kinds of attention (4096 x 2048)

static __device__ __forceinline__ void q4_out(const q4_args & A, q4_lds L, uint64_t w, float eps, uint32_t ti) {
    Q4_OP("out");
    constexpr int N = 16, F = 14;
    const int  t = v2_tid(), b = q4_bid(), l = t & 15, qw = t >> 4, sh0 = q4_sh0(b), nv = q4_nsh(b), v = t >> 8, u = t & 255;
    const bool one = b < Q4_N1;
    const int  g0  = one ? 1 : 0;
    const uint32_t vw = (qw >> 4)*4128 + (qw & 15)*256 + l*16, vs = (qw >> 4)*258 + (qw & 15)*16 + (l >> 1)*2;
    auto load = [&](q4_slot & s, int j) Q4_INL {
        int ss = sh0, i = j - g0;
        if (i < 0) {
            ss = Q4_N1 + 1 + 2*(b/F);
            i  = 2 + b % F;
        } else if (i >= N) {
            ss = one || i >= N + 2 ? -1 : sh0 + 1;
            i -= N;
        }
        s = q4_row<129>(w, 2048, ss < 0 ? -1 : 32*ss + 2*i, vw, vs);
    };
    q4_slot s[Q4_P];
#pragma unroll
    for (int p = 0; p < Q4_P; p++) {
        load(s[p], p);
    }
    VM_L uint8_t * const X  = L + Q4_L_W;
    VM_L float *   const XS = (VM_L float *) (X + 4096), * const SA = XS + 128, * const P = SA + 64;
    q4_gather<448>(A, ti, [&](int c) Q4_INL { return Q4_X_A + (uint32_t) c*16; }, [&](int c, vm_u4 x) Q4_INL {
        if (c < 384) {
            q4_put_q(c, x, X, XS);
        } else {
            SA[c - 384] = __uint_as_float(x.x);
        }
    });
    __syncthreads();
    q4_mark(A, ti, 0);
    const int   hd = u >> 2; // half head of 64 values
    const vm_u4 a  = ((VM_L vm_u4 *) X)[u];
    const float as = XS[u >> 1]*rsqrtf((SA[hd & ~1] + SA[hd | 1])/128.0f + eps);
    q4_run<1>(s, N + 2 - g0, load, [&](const q4_slot & x, int j) Q4_INL {
        const float y = vm_sum16(q4_dot(x, a)*as);
        if (l == 0 && j < N + 2) {
            P[j*32 + qw] = y;
        }
    }, [&]() Q4_INL {
        if (one) {
            q4_send_extra<false>(A, 1, P, ti);
        }
    });
    if (!one) {
        q4_take_extra<false, F>(A, 1, P, N + 2, ti);
    }
    __syncthreads();
    q4_mark(A, ti, 1);
    if (v < nv) {
        const int   r = u >> 3;
        const v2_f2 p = ((VM_L v2_f2 *) (P + (g0 + v*N + (r >> 1))*32 + (r & 1)*16))[u & 7];
        const float y = q4_sum8(p.x + p.y);
        if ((u & 7) == 0) {
            ((VM_L float *) (L + v*Q4_L_SH + Q4_L_O))[r] = y;
        }
    }
    __syncthreads();
}

// ---------------------------------------------------------------- router (2048 x 256, f32) and gate of the shared expert
// block b: rows 4b.., b < 16: row 240 + b, 16: the gate; leaves the quantized input in LDS

static __device__ __forceinline__ void q4_router(const q4_args & A, q4_lds L, const VM_C q4_layer & Y, uint32_t ti, uint32_t to) {
    Q4_OP("router");
    const int t = v2_tid(), b = q4_bid(), l = t & 15;
    const auto r = q4_rsrc(Y.router, 256*8192), re = q4_rsrc(b < 16 ? Y.router + (240 + b)*8192 : Y.shgate, b <= 16 ? 8192 : 0);
    vm_f4 w[5];
#pragma unroll
    for (int k = 0; k < 4; k++) {
        w[k] = __builtin_bit_cast(vm_f4, q4_ld16(r, t*16, (4*b + k)*8192));
    }
    w[4] = __builtin_bit_cast(vm_f4, q4_ld16(re, t*16, 0));
    VM_L vm_f4 * const P  = (VM_L vm_f4 *) (L + Q4_L_W);
    VM_L float * const Pe = (VM_L float *) (P + 8);
    const vm_f4 x = q4_take_mixed(A, L, ti);
    q4_mark(A, ti, 0);
    float y[5];
#pragma unroll
    for (int k = 0; k < 5; k++) {
        y[k] = vm_sum64(q4_dot4(w[k], x));
    }
    if ((t & 63) == 0) {
        P[t >> 6]  = (vm_f4) { y[0], y[1], y[2], y[3] };
        Pe[t >> 6] = y[4];
    }
    __syncthreads();
    if (t < 64) {
        const vm_f4 v = P[l & 7];
        const float v0 = q4_sum8(v.x), v1 = q4_sum8(v.y), v2 = q4_sum8(v.z), v3 = q4_sum8(v.w), v4 = q4_sum8(Pe[l & 7]);
        if (t < 2) {
            vm_st16(A.x + Q4_X_RL + (2*b + t)*16, t == 0 ? q4_f3(v0, v1, v2, to) : q4_f3(v3, v4, 0.0f, to));
        }
    }
    q4_mark(A, ti, 1);
}

// the 8 largest of 256 values, softmax over them; runs in one wave
static __device__ __forceinline__ void q4_top8(q4_lds L, VM_L const float * lg) {
    const int t = v2_tid() & 63;
    vm_f4 v = ((VM_L const vm_f4 *) lg)[t];
    VM_L uint32_t * const id = (VM_L uint32_t *) (L + Q4_L_ID);
    VM_L float *    const wt = (VM_L float *) (id + 8);
    float m0 = 0.0f, sum = 0.0f;
#pragma clang loop unroll(disable)
    for (int n = 0; n < 8; n++) {
        const float m = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)), r = vm_max16(m);
        const float M = fmaxf(fmaxf(vm_lane(r, 0), vm_lane(r, 16)), fmaxf(vm_lane(r, 32), vm_lane(r, 48)));
        const int   c = v.x == M ? 0 : v.y == M ? 1 : v.z == M ? 2 : 3;
        const int   f = __builtin_ctzll(__builtin_amdgcn_ballot_w64(m == M));
        const int   i = f*4 + (int) __builtin_amdgcn_readlane((uint32_t) c, f);
        if (t == f) {
            v.x = c == 0 ? -INFINITY : v.x;
            v.y = c == 1 ? -INFINITY : v.y;
            v.z = c == 2 ? -INFINITY : v.z;
            v.w = c == 3 ? -INFINITY : v.w;
        }
        m0 = n == 0 ? M : m0;
        const float e = v2_exp(M - m0);
        sum += e;
        if (t == 0) {
            id[n] = i;
            wt[n] = e;
        }
    }
    asm volatile("" ::: "memory");
    const float k = 1.0f/sum;
    if (t < 8) {
        wt[t] *= k;
    }
}

// ---------------------------------------------------------------- experts: gate and up (2048 x 512)
// A unit is 4 hidden values, 4 rows of both matrices. Shared expert: 128 units, the chosen ones: 1024

static __device__ __forceinline__ void q4_exp1(const q4_args & A, q4_lds L, const VM_C q4_layer & Y, uint32_t tr, uint32_t to) {
    Q4_OP("exp1");
    constexpr uint32_t SL = 512*65*34;
    const int t = v2_tid(), b = q4_bid(), l = t & 15, qw = t >> 4;
    const int s0 = b < 8 ? 3*b : 2*b + 8, sn = b < 8 ? 3 : 2, x0 = b < 57 ? 17*b : 18*b - 56, xn = b < 56 ? 17 : 18;
    const uint32_t vw = (qw >> 3)*2080 + (qw & 7)*256 + l*16, vs = (qw >> 3)*130 + (qw & 7)*16 + (l >> 1)*2;
    q4_slot h[6];
#pragma unroll
    for (int k = 0; k < 6; k++) {
        h[k] = q4_row<65>(k < 3 ? Y.gsh : Y.ush, 512, k % 3 < sn ? 4*(s0 + k % 3) : -1, vw, vs);
    }
    VM_L uint8_t * const X  = L + Q4_L_X;
    VM_L float *   const XS = (VM_L float *) (X + 2048), * const P = (VM_L float *) (L + Q4_L_W), * const LG = P + (6 + 36 + Q4_P)*32, * const H = LG;
    __syncthreads();
    const vm_u4 a  = ((VM_L vm_u4 *) X)[t & 127];
    const float as = XS[(t & 127) >> 1];
#pragma unroll
    for (int k = 0; k < 6; k++) {
        const float y = vm_sum16(q4_dot(h[k], a)*as);
        if (l == 0) {
            P[k*32 + qw] = y;
        }
    }
    q4_gather<2*Q4_NB>(A, tr, [&](int c) Q4_INL { return Q4_X_RL + (uint32_t) c*16; }, [&](int c, vm_u4 v) Q4_INL {
        const int   i = c >> 1;
        const v2_f3 f = q4_g3(v);
        if ((c & 1) == 0) {
            *(VM_L v2_f3 *) (LG + 4*i) = f;
        } else {
            LG[4*i + 3] = f.x;
            if (i < 16) {
                LG[240 + i] = f.y;
            } else if (i == 16) {
                ((VM_L float *) (L + Q4_L_ID))[16] = q4_sigm(f.y);
            }
        }
    });
    __syncthreads();
    q4_mark(A, tr, 0);
    if (t < 64) {
        q4_top8(L, LG);
    }
    __syncthreads();
    const int      e0 = x0 >> 7, ub = (e0 + 1)*128 - x0; // units before the next expert
    const uint32_t i0 = __builtin_amdgcn_readfirstlane(((VM_L uint32_t *) (L + Q4_L_ID))[e0]);
    const uint32_t i1 = __builtin_amdgcn_readfirstlane(((VM_L uint32_t *) (L + Q4_L_ID))[e0 < 7 ? e0 + 1 : 7]);
    auto load = [&](q4_slot & s, int j) Q4_INL {
        const int n = j < xn ? j : j - xn;
        s = q4_row<65>((j < xn ? Y.gex : Y.uex) + (uint64_t) (n < ub ? i0 : i1)*SL, 512, n < xn ? 4*((x0 + n) & 127) : -1, vw, vs);
    };
    q4_slot s[Q4_P];
#pragma unroll
    for (int p = 0; p < Q4_P; p++) {
        load(s[p], p);
    }
    q4_run<0>(s, 2*xn, load, [&](const q4_slot & x, int j) Q4_INL {
        const float y = vm_sum16(q4_dot(x, a)*as);
        if (l == 0) {
            P[(6 + j)*32 + qw] = y;
        }
    }, [&]() Q4_INL {});
    __syncthreads();
    q4_mark(A, tr, 1);
    if (t < 4*4*21) { // 4 lanes per row; P: 3 steps of the shared gate, 3 of the shared up, xn of the gates, xn of the ups
        const int   r = t >> 2, n = r >> 2;
        const VM_L v2_f2 * p = (const VM_L v2_f2 *) (P + (n < 3 ? n : n + 3)*32 + (r & 3)*8) + (t & 3);
        const v2_f2 g = p[0], u = p[(n < 3 ? 3 : xn)*16];
        const float y = q4_silu(q4_sum4(g.x + g.y))*q4_sum4(u.x + u.y);
        if ((t & 3) == 0) {
            H[r] = y;
        }
    }
    __syncthreads();
    if (t < 64) {
        const vm_f4 y = ((VM_L vm_f4 *) H)[t < 21 ? t : 0];
        const int   n = t < 3 ? (t < sn ? 1024 + s0 + t : -1) : t - 3 < xn ? x0 + t - 3 : -1;
        if (n >= 0) {
            vm_st16(A.x + Q4_X_H + n*16, q4_pack4(y, to));
        }
    }
    q4_mark(A, tr, 2);
}

// ---------------------------------------------------------------- experts: down (512 x 2048), weighted sum of the own rows

static __device__ __forceinline__ void q4_exp2(const q4_args & A, q4_lds L, const VM_C q4_layer & Y, uint32_t ti) {
    Q4_OP("exp2");
    constexpr int N = 18, F = 17, NX = 4*F; // two steps per expert
    constexpr uint32_t SL = 2048*17*34;
    const int  t = v2_tid(), b = q4_bid(), l = t & 15, qw = t >> 4, sh0 = q4_sh0(b), nv = q4_nsh(b), v = t >> 8, u = t & 255;
    const bool one = b < Q4_N1;
    const int  g0  = one ? 2 : 0;
    const uint32_t vw = (qw >> 1)*544 + (qw & 1)*256 + l*16, vs = (qw >> 1)*34 + (qw & 1)*16 + (l >> 1)*2;
    VM_L uint32_t * const ID = (VM_L uint32_t *) (L + Q4_L_ID);
    auto where = [&](int j, int & ss) Q4_INL { // step of the share ss
        int i = j - g0;
        ss = sh0;
        if (i < 0) {
            const int x = b + Q4_N1*j, k = x/F;
            ss = x < NX ? Q4_N1 + 1 + 2*k : -1;
            i  = 1 + x - k*F;
        } else if (i >= N) {
            ss = one || i > N ? -1 : sh0 + 1;
            i  = 0;
        }
        return i;
    };
    auto load = [&](q4_slot & s, int j) Q4_INL {
        int ss;
        const int      i  = where(j, ss), e = i >> 1;
        const uint32_t id = __builtin_amdgcn_readfirstlane(ID[e & 7]);
        s = q4_row<17>(e < 8 ? Y.dex + (uint64_t) id*SL : Y.dsh, 2048, ss < 0 ? -1 : 32*ss + 16*(i & 1), vw, vs);
    };
    q4_slot s[Q4_P];
#pragma unroll
    for (int p = 0; p < Q4_P; p++) {
        load(s[p], p);
    }
    VM_L uint8_t * const X  = L + Q4_L_W;
    VM_L float *   const XS = (VM_L float *) (X + 9*512), * const P = XS + 144;
    q4_gather<1152>(A, ti, [&](int c) Q4_INL { return Q4_X_H + (uint32_t) c*16; }, [&](int c, vm_u4 x) Q4_INL {
        float d;
        ((VM_L uint32_t *) X)[c] = q4_quant(q4_unpack4(x), d);
        if ((c & 7) == 0) {
            XS[c >> 3] = d;
        }
    });
    __syncthreads();
    q4_mark(A, ti, 0);
    q4_run<2>(s, one ? N + 2 : N + 1, load, [&](const q4_slot & x, int j) Q4_INL {
        int ss;
        const int   e  = where(j, ss) >> 1;
        const vm_u4 a  = ((VM_L vm_u4 *) X)[e*32 + (t & 31)];
        const float as = XS[e*16 + ((t & 31) >> 1)]*((VM_L float *) (ID + 8))[e];
        const float y  = vm_sum16(q4_dot(x, a)*as);
        if (l == 0 && j < (one ? N + 2 : N + 1)) {
            P[j*32 + qw] = y;
        }
    }, [&]() Q4_INL {
        if (one) {
            q4_send_extra<true>(A, 2, P, ti);
        }
    });
    if (!one) {
        q4_take_extra<true, F>(A, 2, P, N + 1, ti);
    }
    __syncthreads();
    q4_mark(A, ti, 1);
    if (v < nv) { // 8 lanes per row, lane 0 also takes the shared expert
        const int r = u >> 3, e = u & 7;
        const VM_L v2_f2 * p = (const VM_L v2_f2 *) (P + (g0 + v*N + (r >> 4))*32) + (r & 15);
        const v2_f2 y = p[e*32], z = p[8*32];
        const float o = q4_sum8(y.x + y.y + (e == 0 ? z.x + z.y : 0.0f));
        if (e == 0) {
            ((VM_L float *) (L + v*Q4_L_SH + Q4_L_O))[r] = o;
        }
    }
    __syncthreads();
}

// ---------------------------------------------------------------- full attention: queries, gates, key, value, indexer vectors
// share s: 64 queries and 64 gates (rows 64(s & 3).. of head s >> 2), 8 rows of key, value and indexer query, 2 of the indexer key

// dimensions of the two groups of 4 rows of a head that share m computes; pairs of the rotary embedding stay together
static __device__ __forceinline__ int q4_dim(int m, int half) { return m < 8 ? 4*m + 32*half : 64 + 8*(m - 8) + 4*half; }

static __device__ __forceinline__ float q4_rot(VM_L const v2_f2 * RT, float x, float y, int j, bool hi) { // x: own, y: other half of the pair
    const v2_f2 c = RT[j];
    return hi ? y*c.y + x*c.x : x*c.x - y*c.y;
}
static __device__ __forceinline__ float q4_dotb(vm_u4 h, vm_f4 a, vm_f4 b) { // 8 bf16 values
    return __uint_as_float(h.x << 16)*a.x + __uint_as_float(h.x & 0xFFFF0000)*a.y + __uint_as_float(h.y << 16)*a.z + __uint_as_float(h.y & 0xFFFF0000)*a.w +
           __uint_as_float(h.z << 16)*b.x + __uint_as_float(h.z & 0xFFFF0000)*b.y + __uint_as_float(h.w << 16)*b.z + __uint_as_float(h.w & 0xFFFF0000)*b.w;
}
// the next 4 lanes' values as one chunk
static __device__ __forceinline__ vm_u4 q4_quad(float y, uint32_t tok) {
    return q4_pack4((vm_f4) { y, vm_dppf<0x101>(y), vm_dppf<0x102>(y), vm_dppf<0x103>(y) }, tok);
}

static __device__ __forceinline__ void q4_att1(const q4_args & A, q4_lds L, const VM_C q4_layer & Y, uint32_t ti, uint32_t to) {
    Q4_OP("att1");
    constexpr int N = 36, E = 3;
    const int  t = v2_tid(), b = q4_bid(), l = t & 15, qw = t >> 4, sh0 = q4_sh0(b), nv = q4_nsh(b), v = t >> 8, u = t & 255;
    const bool one = b < Q4_N1;
    const int  g0  = one ? E : 0;
    const uint32_t vw = (qw >> 3)*2080 + (qw & 7)*256 + l*16, vs = (qw >> 3)*130 + (qw & 7)*16 + (l >> 1)*2;
    const uint64_t wq = Y.wq, wk = Y.wk, wv = Y.wv;
    auto load = [&](q4_slot & s, int j) Q4_INL {
        int ss = sh0, i = j - g0;
        if (one && j < E) {
            const int x = b + Q4_N1*j, k = x/N;
            ss = x < 4*N ? Q4_N1 + 1 + 2*k : -1;
            i  = x - k*N;
        } else if (i >= N) {
            ss = -1;
        }
        const int r = i < 32 ? 512*(ss >> 2) + 64*(ss & 3) + (i >> 4)*256 + (i & 15)*4 : 256*(ss >> 5) + q4_dim(ss & 31, i & 1);
        uint64_t w = wq;
        w = i < 32 ? w : wk;
        w = i < 34 ? w : wv;
        s = q4_row<65>(w, i < 32 ? 8192 : 512, ss < 0 ? -1 : r, vw, vs);
    };
    // indexer (bf16): 2 rows per load, 2 of the key, 8 of the query
    vm_u4 h[2][5];
    const bool score = q4_in(A).npool > q4_in(A).ntop;
#pragma unroll
    for (int w = 0; w < 2; w++) {
        const int  r  = sh0 + w;
        const auto bk = q4_rsrc(Y.ik, w < nv ? 128*4096 : 0), bq = q4_rsrc(Y.iq, w < nv && score ? 512*4096 : 0);
        h[w][0] = q4_ld16(bk, v*4096 + u*16, 2*r*4096);
#pragma unroll
        for (int k = 0; k < 4; k++) {
            h[w][1 + k] = q4_ld16(bq, v*4096 + u*16, (128*(r >> 4) + q4_dim(r & 15, k >> 1) + 2*(k & 1))*4096);
        }
    }
    q4_slot s[Q4_P];
#pragma unroll
    for (int p = 0; p < Q4_P; p++) {
        load(s[p], p);
    }

    VM_L uint8_t * const X  = L + Q4_L_X;
    VM_L float *   const XS = (VM_L float *) (X + 2048), * const P = (VM_L float *) (L + Q4_L_W), * const F = P + (2*N + Q4_P)*32, * const B = F + 2048, * const T = B + 2*5*8;
    ((VM_L vm_f4 *) F)[t] = q4_take_mixed(A, L, ti);
    __syncthreads();
    q4_mark(A, ti, 0);
    {
        const vm_f4 a = ((VM_L vm_f4 *) F)[2*u], c = ((VM_L vm_f4 *) F)[2*u + 1];
#pragma unroll
        for (int w = 0; w < 2; w++) {
#pragma unroll
            for (int k = 0; k < 5; k++) {
                const float y = vm_sum64(q4_dotb(h[w][k], a, c));
                if ((t & 63) == 0) {
                    B[(w*5 + k)*8 + (t >> 6)] = y;
                }
            }
        }
    }
    const vm_u4 a  = ((VM_L vm_u4 *) X)[t & 127];
    const float as = XS[(t & 127) >> 1];
    q4_run<E>(s, N + g0, load, [&](const q4_slot & x, int j) Q4_INL {
        const float y = vm_sum16(q4_dot(x, a)*as);
        if (l == 0 && j < N + g0) {
            P[j*32 + qw] = y;
        }
    }, [&]() Q4_INL {
        if (one) {
            q4_send_extra<false>(A, 0, P, to);
        }
    });
    if (!one) {
        q4_take_extra<false, N>(A, 0, P, N, to);
    }
    __syncthreads();
    q4_mark(A, ti, 1);
    if (v < nv) { // 4 lanes per row
        const int i = u >> 2;
        const VM_L v2_f2 * p = (const VM_L v2_f2 *) (P + (g0 + v*N + (i >> 2))*32 + (i & 3)*8) + (u & 3);
        const v2_f2 p0 = p[0], p1 = p[256], p2 = p[i < 16 ? 512 : 0];
        const float x0 = q4_sum4(p0.x + p0.y), x1 = q4_sum4(p1.x + p1.y), x2 = q4_sum4(p2.x + p2.y);
        if ((u & 3) == 0) {
            T[v*96 + i] = x0;
            ((VM_L float *) (L + v*Q4_L_SH + Q4_L_Z))[i] = q4_sigm(x1);
            if (i < 16) {
                T[v*96 + 64 + i] = x2;
            }
        }
    }
    __syncthreads();
    if (t < 128 && (t >> 6) < nv) {
        const int w = t >> 6, i = t & 63, n = i & 7, r = sh0 + w;
        const uint64_t dst = A.x + Q4_X_AQ;
        VM_L const float * const Tw = T + w*96;
        VM_L const v2_f2 * const RT = (VM_L const v2_f2 *) (L + Q4_L_RT);
        // norm weights
        const int  m = r & 31, mi = r & 15, d = 64*(r & 3) + i, dk = q4_dim(m, n >> 2) + (n & 3), di = q4_dim(mi, n >> 2) + (n & 3);
        const bool rq = (r & 3) == 0, rk = m < 8, ri = mi < 8;
        const float wq0 = ((const VM_G float *) Y.qn)[d],  wq1 = ((const VM_G float *) Y.qn)[rq ? d ^ 32 : d];
        const float wk0 = ((const VM_G float *) Y.kn)[dk], wk1 = ((const VM_G float *) Y.kn)[rk ? dk ^ 32 : dk];
        const float wi0 = ((const VM_G float *) Y.iqn)[di], wi1 = ((const VM_G float *) Y.iqn)[ri ? di ^ 32 : di];
        // queries
        const float x = Tw[i], ssq = vm_sum64(x*x);
        float y = x*wq0;
        if (rq) {
            y = q4_rot(RT, y, Tw[i ^ 32]*wq1, i & 31, i >= 32);
        }
        const vm_u4 cq = q4_quad(y, to);
        if ((i & 3) == 0) {
            vm_st16(dst + (r*16 + (i >> 2))*16, cq);
        }
        // key, value
        const float xk = Tw[64 + n];
        float yk = xk*wk0;
        if (rk) {
            yk = q4_rot(RT, yk, Tw[64 + (n ^ 4)]*wk1, dk & 31, n >= 4);
        }
        const vm_u4 ck = q4_quad(yk, to), cv = q4_quad(Tw[72 + n], to);
        // indexer
        const vm_f4 q0 = ((VM_L vm_f4 *) (B + (w*5 + 1)*8))[n], q1 = ((VM_L vm_f4 *) (B + (w*5 + 1)*8))[n ^ 4], k0 = ((VM_L vm_f4 *) (B + w*5*8))[i & 1];
        const float xi = q0.x + q0.y + q0.z + q0.w, kr = k0.x + k0.y + k0.z + k0.w;
        float yi = xi*wi0;
        if (ri) {
            yi = q4_rot(RT, yi, (q1.x + q1.y + q1.z + q1.w)*wi1, di & 31, n >= 4);
        }
        const vm_u4 ci = q4_quad(yi, to);
        if (i < 8 && (i & 3) == 0) {
            vm_st16(dst + (1024 + r*2 + (i >> 2))*16, ck);
            vm_st16(dst + (1152 + r*2 + (i >> 2))*16, cv);
            vm_st16(dst + (1280 + r*2 + (i >> 2))*16, ci);
        }
        const float ssk = q4_sum8(xk*xk), ssi = q4_sum8(xi*xi), k1 = vm_dppf<0x101>(kr);
        if (i < 2) {
            vm_st16(dst + (1408 + 64*i + r)*16, i == 0 ? q4_f3(kr, k1, ssq, to) : q4_f3(ssk, ssi, 0.0f, to));
        }
    }
    q4_mark(A, ti, 2);
}

// ---------------------------------------------------------------- full attention: own part of the selected cells
// Block b owns a pool of every 60. The best ntop pools are found with three histograms of the scores (7 bits each).

#define Q4_MAXP 2048                        // pools of a block
#define Q4_MAXC 512                         // selected cells of a block

// pool i of a block: every row of 60 is turned by another amount, or a text with a period would pile up on one block
static __device__ __forceinline__ int q4_pool(int b, int i) {
    const int h = (int) (((uint32_t) i*2654435769u) >> 26), p = b + (h >= Q4_NB ? h - Q4_NB : h);
    return Q4_NB*i + (p >= Q4_NB ? p - Q4_NB : p);
}

static __device__ __forceinline__ uint32_t q4_ds_add(VM_L uint32_t * p, uint32_t v) {
    return __atomic_fetch_add(p, v, __ATOMIC_RELAXED);
}

static __device__ __forceinline__ int q4_mbcnt(uint64_t m) {
    return __builtin_amdgcn_mbcnt_hi((uint32_t) (m >> 32), __builtin_amdgcn_mbcnt_lo((uint32_t) m, 0));
}

// C: a count of every wave. Sum of the waves before this one: a fixed order, whichever wave comes first
static __device__ __forceinline__ int q4_before(VM_L const uint32_t * C, int & sum) {
    const int      wave = __builtin_amdgcn_readfirstlane(v2_tid() >> 6);
    const uint32_t x    = C[v2_tid() & 7];
    int before = 0;
    sum = 0;
#pragma unroll
    for (int w = 0; w < 8; w++) {
        const int c = (int) __builtin_amdgcn_readlane(x, w);
        before += w < wave ? c : 0;
        sum    += c;
    }
    return before;
}

// score of every own pool: replaces its cell in SC, -1: not visible
static __device__ __forceinline__ void q4_scores(const q4_args & A, const VM_C q4_layer & Y, VM_L uint32_t * SC, VM_L const float * IQ, VM_L const vm_u4 * NP,
                                                 int n, int fresh, float g0, float g1, float g2, float g3) {
    Q4_OP("scores");
    const int t = v2_tid(), seg = t & 15, wave = t >> 6, gr = (t >> 4) & 3;
    const vm_f4 q00 = ((VM_L const vm_f4 *) IQ)[2*seg],      q01 = ((VM_L const vm_f4 *) IQ)[2*seg + 1];
    const vm_f4 q10 = ((VM_L const vm_f4 *) IQ)[32 + 2*seg], q11 = ((VM_L const vm_f4 *) IQ)[32 + 2*seg + 1];
    const vm_f4 q20 = ((VM_L const vm_f4 *) IQ)[64 + 2*seg], q21 = ((VM_L const vm_f4 *) IQ)[64 + 2*seg + 1];
    const vm_f4 q30 = ((VM_L const vm_f4 *) IQ)[96 + 2*seg], q31 = ((VM_L const vm_f4 *) IQ)[96 + 2*seg + 1];
    const vm_u4 np  = NP[seg];
    constexpr int P = 3;
    vm_u4 k[P];
    int   c[P];
    auto load = [&](int p, int r) Q4_INL {
        const int i = r*32 + wave*4 + gr;
        c[p] = i < n ? (int) SC[i] : -1;
        k[p] = *(const VM_G vm_u4 *) (Y.pk + (uint64_t) (c[p] < 0 ? 0 : c[p])*256 + seg*16);
    };
    auto dot = [&](vm_u4 h, vm_f4 a, vm_f4 e) Q4_INL {
        float s = 0.0f;
        s = v2_mac_lo(h.x, a.x, s); s = v2_mac_hi(h.x, a.y, s); s = v2_mac_lo(h.y, a.z, s); s = v2_mac_hi(h.y, a.w, s);
        s = v2_mac_lo(h.z, e.x, s); s = v2_mac_hi(h.z, e.y, s); s = v2_mac_lo(h.w, e.z, s); s = v2_mac_hi(h.w, e.w, s);
        return fmaxf(vm_sum16(s), 0.0f);
    };
    const int nr = (n + 31) >> 5;
#pragma unroll
    for (int p = 0; p < P; p++) {
        load(p, p);
    }
    for (int r = 0; r < nr; r += P) {
#pragma unroll
        for (int p = 0; p < P; p++) {
            const vm_u4 h = c[p] == fresh ? np : k[p];
            const float s = dot(h, q00, q01)*g0 + dot(h, q10, q11)*g1 + dot(h, q20, q21)*g2 + dot(h, q30, q31)*g3;
            const int   i = (r + p)*32 + wave*4 + gr;
            if (seg == 0 && i < n) {
                SC[i] = c[p] < 0 ? 0xFFFFFFFFu : __float_as_uint(s);
            }
            load(p, r + p + P);
        }
    }
}

// bits of the pools of this lane: 1 selected
static __device__ __forceinline__ uint32_t q4_select(const q4_args & A, VM_L const uint32_t * SC, VM_L uint32_t * H, int n, uint32_t tok) {
    Q4_OP("select");
    constexpr uint32_t LO = 0x3B800000u, TOP = (1u << 27) - 1; // scores 2^-8 .. 2^8 keep their order, 64 ulp apart at the end
    const int t = v2_tid(), b = q4_bid();
    VM_L uint32_t * const G = H + 128, * const R = G + 64;
    uint32_t key[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const int      i = t + 512*k;
        const uint32_t x = i < n ? SC[i] : 0xFFFFFFFFu;
        const uint32_t y = x < LO ? 0u : x - LO;
        key[k] = x == 0xFFFFFFFFu ? x : y > TOP ? TOP : y;
    }
    uint32_t path = 0, need = q4_in(A).ntop, sel = 0;
    bool     all  = false;
#pragma clang loop unroll(disable)
    for (int r = 0; r < 3; r++) {
        const int sft = 20 - 7*r;
        if (t < 192) {
            H[t] = 0; // both histograms; R of the last round may still be read
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 4; k++) {
            if (key[k] != 0xFFFFFFFFu && (key[k] >> (sft + 7)) == path) {
                (void) q4_ds_add(H + ((key[k] >> sft) & 127), 1);
            }
        }
        __syncthreads();
        const uint32_t area = Q4_X_SEL + (r & 1)*(Q4_NB*22*16);
        if (t < 22) {
            uint32_t w[3];
#pragma unroll
            for (int k = 0; k < 3; k++) {
                const uint32_t c0 = 6*t + 2*k < 128 ? H[6*t + 2*k] : 0, c1 = 6*t + 2*k + 1 < 128 ? H[6*t + 2*k + 1] : 0;
                w[k] = (c0 > 1023 ? 1023 : c0) | ((c1 > 1023 ? 1023 : c1) << 16);
            }
            vm_st16(A.x + area + (b*22 + t)*16, (vm_u4) { w[0], w[1], w[2], (tok + r) << 16 });
        }
        vm_u4    got0 = { 0, 0, 0, 0 }, got1 = got0, got2 = got0;
        q4_gather<Q4_NB*22>(A, tok + r, [&](int c) Q4_INL { return area + (uint32_t) c*16; }, [&](int c, vm_u4 x) Q4_INL {
            const int j = c % 22;
            got0 = c < 512 ? x : got0;
            got1 = c >= 512 && c < 1024 ? x : got1;
            got2 = c >= 1024 ? x : got2;
            (void) q4_ds_add(G + 3*j, x.x);
            (void) q4_ds_add(G + 3*j + 1, x.y);
            if (j < 21) {
                (void) q4_ds_add(G + 3*j + 2, x.z);
            }
        });
        __syncthreads();
        if (t < 64) { // sums from the largest score down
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
                const bool     odd = x - own + hi >= need;
                R[0] = m ? 2*(63 - t) + (odd ? 1 : 0) : 0xFFFFFFFFu;
                R[1] = need - (x - own) - (odd ? 0 : hi);
            }
        }
        __syncthreads();
        const uint32_t B = R[0];
        if (B == 0xFFFFFFFFu) { // fewer than ntop visible pools
            all = true;
            break;
        }
        path = path*128 + B;
        need = R[1];
        if (r == 2) { // the last bin may have more pools than needed: the first blocks take theirs
            uint32_t before = 0;
#pragma unroll
            for (int k = 0; k < 3; k++) {
                const int c = t + 512*k;
                if (c < b*22 && (uint32_t) (c % 22) == B/6) {
                    const vm_u4    g = k == 0 ? got0 : k == 1 ? got1 : got2;
                    const uint32_t w = B % 6 < 2 ? g.x : B % 6 < 4 ? g.y : g.z;
                    before += (B & 1) ? w >> 16 : w & 0xFFFF;
                }
            }
            if (t == 0) {
                R[2] = 0;
            }
            uint64_t tie[4];
            uint32_t nt = 0;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                tie[k] = __builtin_amdgcn_ballot_w64(key[k] != 0xFFFFFFFFu && (key[k] >> sft) == path);
                nt += __builtin_popcountll(tie[k]);
            }
            __syncthreads();
            if (before) {
                (void) q4_ds_add(R + 2, before);
            }
            if ((t & 63) == 0) {
                H[t >> 6] = nt;
            }
            __syncthreads();
            const uint32_t bf = R[2];
            const int      quota = need > bf ? (int) (need - bf) : 0;
            int sum, rank = q4_before(H, sum);
#pragma unroll
            for (int k = 0; k < 4; k++) {
                if (key[k] != 0xFFFFFFFFu) {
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
        for (int k = 0; k < 4; k++) {
            sel |= key[k] != 0xFFFFFFFFu ? 1u << k : 0;
        }
    }
    return sel;
}

static __device__ __forceinline__ void q4_att2(const q4_args & A, q4_lds L, const VM_C q4_layer & Y, uint32_t ti, uint32_t ts, uint32_t to) {
    Q4_OP("att2");
    const int t = v2_tid(), b = q4_bid();
    const VM_C q4_inputs & I = q4_in(A);
    const int cur = q4_tk(L, cell), icur = q4_tk(L, icell);
    VM_L uint32_t * const Q  = (VM_L uint32_t *) (L + Q4_L_W);                 // f16 [16][256]
    VM_L float *    const K  = (VM_L float *) (Q + 2048), * const V = K + 512, * const IQ = V + 512, * const IK = IQ + 512, * const SQ = IK + 128, * const SK = SQ + 64, * const SI = SK + 64;
    VM_L float *    const GQ = SI + 64;                                        // scales of the query heads
    VM_L uint16_t * const KC = (VM_L uint16_t *) (GQ + 16), * const VC = KC + 512, * const NP = VC + 512, * const RK = NP + 128; // f16 rows of the token
    VM_L uint32_t * const N  = (VM_L uint32_t *) (RK + 128), * const CL = N + 4;     // number of cells, cells
    VM_L uint32_t * const W  = CL + Q4_MAXC;                                   // 16 KB of partial sums or the pool scores
    q4_gather<1536>(A, ti, [&](int c) Q4_INL { return Q4_X_AQ + (uint32_t) c*16; }, [&](int c, vm_u4 x) Q4_INL {
        const vm_f4 f = q4_unpack4(x);
        if (c < 1024) {
            *(VM_L v2_u2 *) (Q + 2*c) = (v2_u2) { vm_f2h(f.x) | (vm_f2h(f.y) << 16), vm_f2h(f.z) | (vm_f2h(f.w) << 16) };
        } else if (c < 1408) {
            const int k = (c - 1024) >> 7, r = (c & 127) >> 1, h = c & 1;
            *(VM_L vm_f4 *) (K + k*512 + (k < 2 ? 256*(r >> 5) + q4_dim(r & 31, h) : 128*(r >> 4) + q4_dim(r & 15, h))) = f;
        } else {
            const v2_f3 g = q4_g3(x);
            const int   r = c & 63;
            if (c < 1472) {
                *(VM_L v2_f2 *) (IK + 2*r) = (v2_f2) { g.x, g.y };
                SQ[r] = g.z;
            } else {
                SK[r] = g.x;
                SI[r] = g.y;
            }
        }
    });
    const int   nid[4] = { q4_tk(L, nidx[0]), q4_tk(L, nidx[1]), q4_tk(L, nidx[2]), q4_tk(L, nidx[3]) };
    const bool  real = nid[0] != nid[1]; // the token completes a pool
    const int   rep  = q4_tk(L, nrep);
    uint32_t old[4]; // raw indexer keys of the pool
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
    __syncthreads();
    q4_mark(A, ti, 0);
    const int   l = t & 63;
    const float eps = Y.eps;
    {
        const float sk = v2_sum32(SK[l]), g0 = rsqrtf(vm_lane(sk, 0)/256.0f + eps), g1 = rsqrtf(vm_lane(sk, 32)/256.0f + eps);
        KC[t] = (uint16_t) vm_f2h(K[t]*(t < 256 ? g0 : g1));
        VC[t] = (uint16_t) vm_f2h(V[t]);
    }
    if (t < 64) {
        const float s = q4_sum4(SQ[t]);
        if ((t & 3) == 0) {
            GQ[t >> 2] = 0.0625f*rsqrtf(s/256.0f + eps);
        }
        ((VM_L uint32_t *) RK)[t] = vm_f2h(IK[2*t]) | (vm_f2h(IK[2*t + 1]) << 16);
        if (real) { // mean of 4 raw keys, norm, rotation to the first member
            asm volatile("" ::: "memory");
            const uint32_t own = ((VM_L uint32_t *) RK)[t];
            float m0 = 0.0f, m1 = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const uint32_t h = nid[k] == icur ? own : old[k];
                m0 += vm_h2f(h & 0xFFFF);
                m1 += vm_h2f(h >> 16);
            }
            m0 *= 0.25f;
            m1 *= 0.25f;
            const float g = rsqrtf(vm_sum64(m0*m0 + m1*m1)/128.0f + eps);
            VM_L v2_f2 * const M = (VM_L v2_f2 *) W;
            M[t] = (v2_f2) { m0*g*ikn0, m1*g*ikn1 };
            asm volatile("" ::: "memory");
            v2_f2 y = M[t];
            if (t < 32) { // dimensions 2t, 2t + 1 and their partners 32 further
                const v2_f2 z = M[t ^ 16];
                VM_L const v2_f2 * const RT = (VM_L const v2_f2 *) (L + Q4_L_RT) + 32;
                y = (v2_f2) { q4_rot(RT, y.x, z.x, (2*t) & 31, t >= 16), q4_rot(RT, y.y, z.y, (2*t + 1) & 31, t >= 16) };
            }
            ((VM_L uint32_t *) NP)[t] = vm_f2h(y.x) | (vm_f2h(y.y) << 16);
        }
    }
    // own pools: visible or not
    const bool score = I.npool > I.ntop;
    const int  n     = (I.npool + Q4_NB - 1)/Q4_NB;
    VM_L uint32_t * const SC = W + 1024;
    {
        const uint32_t v0 = q4_tk(L, vis[0]), nv = q4_tk(L, vis[1]);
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
    __syncthreads();
    if (b == Q4_NB - 1) { // the rows of the token go to the caches
        if (t < 64) {
            *(VM_G vm_u4 *) (Y.kc + (uint64_t) cur*1024 + t*16) = ((VM_L vm_u4 *) KC)[t];
            *(VM_G vm_u4 *) (Y.vc + (uint64_t) cur*1024 + t*16) = ((VM_L vm_u4 *) VC)[t];
            if (t < 16) {
                *(VM_G vm_u4 *) (Y.ic + (uint64_t) icur*256 + t*16) = ((VM_L vm_u4 *) RK)[t];
            } else if (t < 32 && real) {
                *(VM_G vm_u4 *) (Y.pk + (uint64_t) rep*256 + (t & 15)*16) = ((VM_L vm_u4 *) NP)[t & 15];
            }
        }
    }
    uint32_t sel = 0;
    if (score) {
        const float si = vm_sum16(SI[l]), sc = 0.08838834765f;
        const float g0 = sc*rsqrtf(vm_lane(si, 0)/128.0f + eps), g1 = sc*rsqrtf(vm_lane(si, 16)/128.0f + eps),
                    g2 = sc*rsqrtf(vm_lane(si, 32)/128.0f + eps), g3 = sc*rsqrtf(vm_lane(si, 48)/128.0f + eps);
        q4_scores(A, Y, SC, IQ, (VM_L const vm_u4 *) NP, n, real ? rep : -2, g0, g1, g2, g3);
        __syncthreads();
        q4_mark(A, ti, 1);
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
        if ((t & 63) == 0) {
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
        const int c = ((VM_L const int32_t *) (L + Q4_L_TK + offsetof(q4_tok, tail)))[Q4_NB - 1 - b];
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
    q4_mark(A, ti, 2);

    // a wave: 2 heads, two cells at a time with 32 lanes each, 8 values per lane
    constexpr int P = 3;
    const int wave = t >> 6, kvh = wave >> 2, hd = 8*kvh + 2*(wave & 3), half = (t >> 5) & 1, seg = t & 31;
    const int nl = min((int) __builtin_amdgcn_readfirstlane(N[0]), Q4_MAXC - 4), nc = nl + (int) __builtin_amdgcn_readfirstlane(N[1]), ns = (nc + 1) >> 1;
    const vm_u4 q0 = ((VM_L vm_u4 *) Q)[hd*32 + seg], q1 = ((VM_L vm_u4 *) Q)[hd*32 + 32 + seg];
    const float g0 = GQ[hd], g1 = GQ[hd + 1];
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
    float a0[8], a1[8];
#pragma unroll
    for (int d = 0; d < 8; d++) {
        a0[d] = a1[d] = 0.0f;
    }
    v2_f2 ref = { -1e30f, -1e30f }, S = { 0.0f, 0.0f };
    auto rescale = [&](v2_f2 f) Q4_INL {
        S *= f;
#pragma unroll
        for (int d = 0; d < 8; d++) {
            a0[d] *= f.x;
            a1[d] *= f.y;
        }
    };
    for (int i = 0; i < ns; i += P) {
#pragma unroll
        for (int p = 0; p < P; p++) {
            const vm_u4 kk = c[p] == cur ? kc : k[p], xx = c[p] == cur ? xc : x[p];
            v2_f2 s = { 0.0f, 0.0f };
            s.x = v2_dot2(q0.x, kk.x, s.x); s.y = v2_dot2(q1.x, kk.x, s.y);
            s.x = v2_dot2(q0.y, kk.y, s.x); s.y = v2_dot2(q1.y, kk.y, s.y);
            s.x = v2_dot2(q0.z, kk.z, s.x); s.y = v2_dot2(q1.z, kk.z, s.y);
            s.x = v2_dot2(q0.w, kk.w, s.x); s.y = v2_dot2(q1.w, kk.w, s.y);
            s = (v2_f2) { v2_sum32(s.x)*g0, v2_sum32(s.y)*g1 };
            s = c[p] >= 0 ? s : (v2_f2) { -1e38f, -1e38f };
            const v2_f2 nr = { fmaxf(ref.x, s.x), fmaxf(ref.y, s.y) };
            if (__builtin_amdgcn_ballot_w64(nr.x != ref.x || nr.y != ref.y) != 0) {
                rescale((v2_f2) { v2_exp(ref.x - nr.x), v2_exp(ref.y - nr.y) });
                ref = nr;
            }
            const v2_f2 w = { v2_exp(s.x - ref.x), v2_exp(s.y - ref.y) };
            S += w;
            const uint32_t h[4] = { xx.x, xx.y, xx.z, xx.w };
#pragma unroll
            for (int d = 0; d < 4; d++) {
                a0[2*d]     = v2_mac_lo(h[d], w.x, a0[2*d]);
                a1[2*d]     = v2_mac_lo(h[d], w.y, a1[2*d]);
                a0[2*d + 1] = v2_mac_hi(h[d], w.x, a0[2*d + 1]);
                a1[2*d + 1] = v2_mac_hi(h[d], w.y, a1[2*d + 1]);
            }
            load(p, i + p + P);
        }
    }
    // the halves of the wave meet in LDS, accesses of one wave are ordered
    VM_L vm_f4 * const ac = (VM_L vm_f4 *) W + wave*(32*5 + 32);
    ((VM_L v2_f2 *) (ac + 160))[t & 63] = ref;
    asm volatile("" ::: "memory");
    const v2_f2 ro = ((VM_L v2_f2 *) (ac + 160))[(t & 63) ^ 32], r = { fmaxf(ref.x, ro.x), fmaxf(ref.y, ro.y) };
    rescale((v2_f2) { v2_exp(ref.x - r.x), v2_exp(ref.y - r.y) });
    VM_L vm_f4 * const o = ac + seg*5;
    if (half) {
        o[0] = (vm_f4) { a0[0], a0[1], a0[2], a0[3] };
        o[1] = (vm_f4) { a0[4], a0[5], a0[6], a0[7] };
        o[2] = (vm_f4) { a1[0], a1[1], a1[2], a1[3] };
        o[3] = (vm_f4) { a1[4], a1[5], a1[6], a1[7] };
        *(VM_L v2_f2 *) (o + 4) = S;
    }
    asm volatile("" ::: "memory");
    if (!half) {
        const uint64_t dst = A.x + Q4_X_AC + (uint64_t) ((b*16 + hd)*64 + 2*seg)*16;
        vm_st16(dst,        q4_pack4(o[0] + (vm_f4) { a0[0], a0[1], a0[2], a0[3] }, to));
        vm_st16(dst + 16,   q4_pack4(o[1] + (vm_f4) { a0[4], a0[5], a0[6], a0[7] }, to));
        vm_st16(dst + 1024, q4_pack4(o[2] + (vm_f4) { a1[0], a1[1], a1[2], a1[3] }, to));
        vm_st16(dst + 1040, q4_pack4(o[3] + (vm_f4) { a1[4], a1[5], a1[6], a1[7] }, to));
        S += *(VM_L v2_f2 *) (o + 4);
        if (seg < 2) {
            vm_st16(A.x + Q4_X_PM + (b*16 + hd + seg)*16, seg == 0 ? q4_f3(r.x, S.x, 0.0f, to) : q4_f3(r.y, S.y, 0.0f, to));
        }
    }
    q4_mark(A, ti, 3);
}

// ---------------------------------------------------------------- full attention: sum of the partial results, gate

static __device__ __forceinline__ void q4_att3(const q4_args & A, q4_lds L, const VM_C q4_layer & Y, uint32_t ti, uint32_t to) {
    Q4_OP("att3");
    const int t = v2_tid(), b = q4_bid(), sh0 = q4_sh0(b), nv = q4_nsh(b), wave = t >> 6, bb = t & 63;
    VM_L vm_f4 * const AC = (VM_L vm_f4 *) (L + Q4_L_W);                       // [2][60][16]
    VM_L v2_f2 * const PM = (VM_L v2_f2 *) (AC + 2*960);                       // [2][64]
    VM_L float * const O  = (VM_L float *) (PM + 128);                         // [2][64]
    q4_lsync(); // other waves still read the list of cells
    q4_gather<2048>(A, ti, [&](int c) Q4_INL {
        const int w = c >> 10, k = c & 1023, r = sh0 + w, h = r >> 2;
        return w >= nv || k >= 1020 ? Q4_NONE : k < 960 ? Q4_X_AC + (uint32_t) (((k >> 4)*16 + h)*64 + 16*(r & 3) + (k & 15))*16 : Q4_X_PM + (uint32_t) ((k - 960)*16 + h)*16;
    }, [&](int c, vm_u4 x) Q4_INL {
        const int w = c >> 10, k = c & 1023;
        if (k < 960) {
            AC[w*960 + k] = q4_unpack4(x);
        } else {
            PM[w*64 + k - 960] = (v2_f2) { __uint_as_float(x.x), __uint_as_float(x.y) };
        }
    });
    __syncthreads();
    q4_mark(A, ti, 0);
#pragma unroll
    for (int w = 0; w < 2; w++) {
        if (w < nv) {
            const v2_f2 m = bb < Q4_NB ? PM[w*64 + bb] : (v2_f2) { -1e30f, 0.0f };
            const float r = vm_max16(m.x), M = fmaxf(fmaxf(vm_lane(r, 0), vm_lane(r, 16)), fmaxf(vm_lane(r, 32), vm_lane(r, 48)));
            const float f = v2_exp(m.x - M), k = 1.0f/vm_sum64(f*m.y);
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int   g = 2*wave + j;
                const vm_f4 a = (bb < Q4_NB ? AC[(w*60 + bb)*16 + g] : (vm_f4) { 0.0f, 0.0f, 0.0f, 0.0f })*f;
                const vm_f4 y = { vm_sum64(a.x), vm_sum64(a.y), vm_sum64(a.z), vm_sum64(a.w) };
                if (bb == 0) {
                    *(VM_L vm_f4 *) (O + w*64 + 4*g) = y*k*((VM_L vm_f4 *) (L + w*Q4_L_SH + Q4_L_Z))[g];
                }
            }
        }
    }
    __syncthreads();
    if (t < 128 && wave < nv) {
        const int i = t & 63, r = sh0 + wave;
        const vm_f4 y = ((VM_L vm_f4 *) (O + wave*64))[i & 15];
        if (i < 16) {
            q4_emit(y, i & 7, to, A.x + Q4_X_A + (2*r + (i >> 3))*48);
        }
        if (i == 0) { // q4_out() normalizes the heads: these sums make the factor 1
            vm_st16(A.x + Q4_X_AS + r*16, q4_f3(64.0f*(1.0f - Y.eps), 0.0f, 0.0f, to));
        }
    }
    q4_mark(A, ti, 1);
}

// ---------------------------------------------------------------- n-gram embedding: gated value and a dilated convolution of it
// share s: rows 32s.. of the value and of the 4 streams of the key

static __device__ __forceinline__ void q4_ngram(const q4_args & A, q4_lds L, const VM_C q4_ple & Y, float eps, uint32_t ta, uint32_t tb) {
    Q4_OP("ngram");
    constexpr int N = 40, E = 3;
    const int  t = v2_tid(), b = q4_bid(), l = t & 15, qw = t >> 4, sh0 = q4_sh0(b), nv = q4_nsh(b);
    const bool one = b < Q4_N1;
    const int  g0  = one ? E : 0;
    const uint32_t vw = (qw >> 3)*2080 + (qw & 7)*256 + l*16, vs = (qw >> 3)*130 + (qw & 7)*16 + (l >> 1)*2;
    auto load = [&](q4_slot & s, int j) Q4_INL {
        int ss = sh0, i = j - g0;
        if (one && j < E) {
            const int x = b + Q4_N1*j, k = x/N;
            ss = x < 4*N ? Q4_N1 + 1 + 2*k : -1;
            i  = x - k*N;
        } else if (i >= N) {
            ss = -1;
        }
        const int r = 32*ss + 4*(i & 7) + (i < 8 ? 0 : 2048*((i >> 3) - 1));
        s = q4_row<65>(i < 8 ? Y.value : Y.key, i < 8 ? 2048 : 8192, ss < 0 ? -1 : r, vw, vs);
    };
    VM_L uint8_t * const X  = L + Q4_L_X;
    VM_L float *   const XS = (VM_L float *) (X + 2048), * const P = (VM_L float *) (L + Q4_L_W), * const KY = P + (2*N + Q4_P)*32, * const VL = KY + 256, * const G = VL + 64;
    {
        const vm_f4 x = ((const VM_G vm_f4 *) Y.emb)[t];
        float d;
        const uint32_t q = q4_quant(x, d);
        ((VM_L uint32_t *) X)[t] = q;
        if ((t & 7) == 0) {
            XS[t >> 3] = d;
        }
    }
    q4_slot s[Q4_P];
#pragma unroll
    for (int p = 0; p < Q4_P; p++) {
        load(s[p], p);
    }
    __syncthreads();
    const vm_u4 a  = ((VM_L vm_u4 *) X)[t & 127];
    const float as = XS[(t & 127) >> 1];
    q4_run<E>(s, N + g0, load, [&](const q4_slot & x, int j) Q4_INL {
        const float y = vm_sum16(q4_dot(x, a)*as);
        if (l == 0 && j < N + g0) {
            P[j*32 + qw] = y;
        }
    }, [&]() Q4_INL {
        if (one) {
            q4_send_extra<false>(A, 0, P, ta);
        }
    });
    if (!one) {
        q4_take_extra<false, N>(A, 0, P, N, ta);
    }
    __syncthreads();
    {
        const int v = t >> 8, u = t & 255, i = u >> 1;
        if (v < nv) { // 2 lanes per row
            const VM_L float * p = P + (g0 + v*N)*32;
            const vm_f4 k = *(const VM_L vm_f4 *) (p + (8 + (i >> 2))*32 + (i & 3)*8 + (u & 1)*4), w = *(const VM_L vm_f4 *) (p + ((i & 31) >> 2)*32 + (i & 3)*8 + (u & 1)*4);
            float x0 = k.x + k.y + k.z + k.w, x1 = w.x + w.y + w.z + w.w;
            x0 += vm_dppf<0xB1>(x0);
            x1 += vm_dppf<0xB1>(x1);
            if ((u & 1) == 0) {
                KY[v*128 + i] = x0;
                if (i < 32) {
                    VL[v*32 + i] = x1;
                }
            }
        }
    }
    __syncthreads();
    const int  v = t >> 7, i = t & 127, st = i >> 5, j = i & 31, sh = sh0 + v, e = st*2048 + 32*sh + j;
    const bool on = v < nv;
    const uint64_t ps = Y.ps + A.ds + (uint64_t) q4_tk(L, s_copy)*(8192*36) + e*36;
    float wc = 0.0f, h8 = 0.0f;
    vm_f4 h0 = { 0.0f, 0.0f, 0.0f, 0.0f }, h4 = h0;
    v2_u2 cw = { 0, 0 };
    if (on) {
        const float wk = ((const VM_G float *) Y.nk)[e], wq = ((const VM_G float *) Y.nq)[e];
        wc = ((const VM_G float *) Y.nc)[e];
        cw = ((const VM_G v2_u2 *) Y.conv)[e];
        h0 = *(const VM_G vm_f4u *) ps;
        h4 = *(const VM_G vm_f4u *) (ps + 16);
        h8 = *(const VM_G float *) (ps + 32);
        const float k = KY[v*128 + i], x = ((VM_L float *) (L + v*Q4_L_SH + Q4_L_R))[i], y = VL[v*32 + j];
        const float kk = v2_sum32(k*k), kx = v2_sum32(k*wk*x*wq), xx = v2_sum32(x*x), vv = v2_sum32(y*y);
        if (j == 0) {
            vm_st16(A.x + Q4_X_PL + (st*64 + sh)*16, q4_f3(kk, kx, xx, tb));
        }
        if (i == 1) {
            vm_st16(A.x + Q4_X_PL + (256 + sh)*16, q4_f3(vv, 0.0f, 0.0f, tb));
        }
    }
    v2_f3 f = { 0.0f, 0.0f, 0.0f };
    q4_gather<320>(A, tb, [&](int c) Q4_INL { return Q4_X_PL + (uint32_t) c*16; }, [&](int, vm_u4 x) Q4_INL { f = q4_g3(x); });
    if (t < 320) { // a wave per stream
        const float kk = vm_sum64(f.x), kx = vm_sum64(f.y), xx = vm_sum64(f.z);
        const float sc = kx*rsqrtf(kk/2048.0f + eps)*rsqrtf(xx/2048.0f + eps)/45.254833995939f;
        const float g  = q4_sigm(copysignf(sqrtf(fmaxf(fabsf(sc), 1e-6f)), sc)*(sc != 0.0f ? 1.0f : 0.0f));
        if ((t & 63) == 0) {
            G[t >> 6] = t < 256 ? g : kk;
        }
    }
    __syncthreads();
    if (on) {
        const float g = G[st], gv = VL[v*32 + j]*g, x = gv*rsqrtf(g*g*G[4]/2048.0f + eps)*wc;
        const float y = q4_silu(vm_h2f(cw.x & 0xFFFF)*h0.x + vm_h2f(cw.x >> 16)*h0.w + vm_h2f(cw.y & 0xFFFF)*h4.z + vm_h2f(cw.y >> 16)*x);
        ((VM_L float *) (L + v*Q4_L_SH + Q4_L_R))[i] += gv + y;
        const uint64_t pd = Y.pd + A.dd + e*36;
        *(VM_G vm_f4u *) pd        = (vm_f4) { h0.y, h0.z, h0.w, h4.x };
        *(VM_G vm_f4u *) (pd + 16) = (vm_f4) { h4.y, h4.z, h4.w, h8 };
        *(VM_G float *) (pd + 32)  = x;
    }
    __syncthreads();
}

// ---------------------------------------------------------------- logits: rows r0..r1, every wave has its own

// passes the input of the output matrix on from the last card; every block takes a part, the wait takes milliseconds
static __device__ __forceinline__ void q4_relay(const q4_args & A, uint32_t tok) {
    Q4_OP("relay");
    const int t = v2_tid(), b = q4_bid(), c0 = 512*b/Q4_NB, n = 512*(b + 1)/Q4_NB - c0;
    const uint64_t p = A.hx + (uint64_t) c0*16;
    tok &= 0xFFFF;
    if (t < 64) {
        uint32_t spin = 0;
        while (__builtin_amdgcn_readfirstlane(((const VM_G volatile uint32_t *) p)[3] >> 16) != tok) {
            __builtin_amdgcn_s_sleep(12);
            if (v2_give_up(spin, A.abort, tok | 0x60000)) {
                break;
            }
        }
        if (t < n) {
            vm_st16(A.x + Q4_X_M + (c0 + t)*16, v2_wait(p + t*16, tok, true, A.abort));
        }
    }
    __syncthreads();
}

static __device__ __forceinline__ void q4_logits(const q4_args & A, q4_lds L, uint32_t ti) {
    Q4_OP("logits");
    const int t = v2_tid(), b = q4_bid(), l = t & 63, w = b*8 + (t >> 6), n = A.r1 - A.r0;
    const int a0 = A.r0 + (int) ((int64_t) n*w/(Q4_NB*8)), a1 = A.r0 + (int) ((int64_t) n*(w + 1)/(Q4_NB*8));
    const int M = A.vrows;
    const uint64_t wp = A.wout, y = (A.yh ? A.yh : A.y) + (int64_t) A.yo*4;
    const bool host = A.yh != 0;
    q4_slot s[4][2];
    auto load = [&](q4_slot * p, int r) Q4_INL {
        p[0] = q4_row<65>(wp, M, r < a1 ? r : -1, l*16, (l >> 1)*2);
        p[1] = q4_row<65>(wp, M, r < a1 ? r : -1, 1024 + l*16, 64 + (l >> 1)*2);
    };
#pragma unroll
    for (int p = 0; p < 4; p++) {
        load(s[p], a0 + p);
    }
    (void) q4_take_mixed(A, L, ti);
    __syncthreads();
    const vm_u4 x0 = ((VM_L vm_u4 *) (L + Q4_L_X))[l], x1 = ((VM_L vm_u4 *) (L + Q4_L_X))[64 + l];
    const float d0 = ((VM_L float *) (L + Q4_L_X + 2048))[l >> 1], d1 = ((VM_L float *) (L + Q4_L_X + 2048))[32 + (l >> 1)];
    float acc = 0.0f;
    for (int r = a0; r < a1; r += 4) {
#pragma unroll
        for (int p = 0; p < 4; p++) {
            const float v = vm_sum64(q4_dot(s[p][0], x0)*d0 + q4_dot(s[p][1], x1)*d1);
            acc = ((r - a0) & 63) + p == l ? v : acc;
            load(s[p], r + p + 4);
        }
        if (((r - a0) & 63) == 60 || r + 4 >= a1) {
            const int k = a0 + ((r - a0) & ~63) + l;
            if (k < a1 && k < r + 4) {
                if (host) {
                    asm volatile("global_store_dword %0, %1, off glc slc" :: "v"(y + (int64_t) k*4), "v"(acc) : "memory");
                } else {
                    ((VM_G float *) y)[k] = acc;
                }
            }
        }
    }
}

// ---------------------------------------------------------------- program

#ifdef Q4_TEST
#define Q4_CUT(k) if (A.cut == half*8 + (k)) { asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); return; }
#else
#define Q4_CUT(k)
#endif

#ifndef GCN_VM_HELPERS
static __global__ void __launch_bounds__(Q4_NT, 1) __attribute__((amdgpu_num_vgpr(128))) vm4_main(const q4_args A) {
    __shared__ __align__(16) uint8_t lds[Q4_LDS];
    if (!vm_enter(A.gate, (uint32_t *) lds)) {
        return;
    }
    __builtin_amdgcn_s_dcache_inv();
    __builtin_amdgcn_buffer_wbinvl1();
    const q4_lds L = (q4_lds) lds;
    const VM_C q4_layer * const prog = (const VM_C q4_layer *) (uint64_t) A.L;
    {
        const int t = v2_tid();
        const VM_G int32_t * const tk = (const VM_G int32_t *) ((uint64_t) __builtin_amdgcn_kernarg_segment_ptr() + offsetof(q4_args, tk));
        if (t < (int) (sizeof(q4_tok)/4)) {
            ((VM_L int32_t *) (L + Q4_L_TK))[t] = tk[t];
        }
        const float theta = q4_in(A).theta;
        if (t < 64 && theta != 0.0f) { // angles of the token and of the first member of the pool it completes; the components take turns
            const int   j  = t & 31, k = j % 3;
            const float th = (float) tk[t < 32 ? k : 4 + k]*powf(theta, (float) j);
            ((VM_L v2_f2 *) (L + Q4_L_RT))[t] = (v2_f2) { cosf(th), sinf(th) };
        }
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const q4_upd u = A.up[k];
#pragma clang loop unroll(disable)
            for (int64_t i = t + 512*q4_bid(); i < u.n; i += 512*Q4_NB) {
                ((VM_G vm_u4 *) u.dst)[i] = ((const VM_G vm_u4 *) u.src)[i];
            }
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    }
    const uint64_t n0 = prog[0].kind & Q4_K_PLE ? 0 : prog[0].hc[0].norm;
    if (A.hin) {
        q4_recv(A, L);
        q4_res(A, L, Q4_R_KEEP, 0, n0, 0, 0, A.tok0);
    } else {
        q4_res(A, L, A.embd ? Q4_R_EMBD : Q4_R_LOAD, A.in, n0, 0, 0, A.tok0);
    }
    for (int n = 0; n < A.nl; n++) {
        const VM_C q4_layer & Y = prog[n];
        uint32_t tk[4];
#pragma unroll
        for (int k = 0; k < 4; k++) { // the next descriptor
            tk[k] = v2_touch((const uint8_t *) (A.L + n + 1) + 64*k);
        }
        if (Y.kind & Q4_K_PLE) {
            const uint32_t T = A.tok0 + 2*n*Q4_OPS;
            __syncthreads();
            q4_ngram(A, L, *(const VM_C q4_ple *) Y.ple, Y.eps, T - 3, T - 2);
            q4_res(A, L, Q4_R_KEEP, 0, Y.hc[0].norm, 0, 0, T);
        }
#pragma clang loop unroll(disable)
        for (int half = 0; half < 2; half++) {
            const uint32_t T = A.tok0 + (2*n + half)*Q4_OPS;
            Q4_CUT(1)
            q4_down(A, L, q4_lay(Y).hc[half].down, 260, Y.eps, T, T + 1);
            Q4_CUT(2)
            q4_up(A, L, q4_lay(Y).hc[half].up, T + 1, T + 2, 0);
            Q4_CUT(3)
            if (half == 0) {
                if (Y.kind & Q4_K_ATTN) {
                    q4_att1(A, L, q4_lay(Y), T + 2, T + 3);
                    q4_att2(A, L, q4_lay(Y), T + 3, T + 5, T + 8);
                    q4_att3(A, L, q4_lay(Y), T + 8, T + 4);
                } else {
                    q4_qkvz(A, L, q4_lay(Y), T + 2, T + 3);
                    Q4_CUT(4)
                    q4_gdn(A, L, q4_lay(Y), T + 3, T + 4);
                }
                Q4_CUT(5)
                q4_out(A, L, q4_lay(Y).out, Y.eps, T + 4);
            } else {
                q4_router(A, L, q4_lay(Y), T + 2, T + 3);
                Q4_CUT(4)
                q4_exp1(A, L, q4_lay(Y), T + 3, T + 4);
                Q4_CUT(5)
                q4_exp2(A, L, q4_lay(Y), T + 4);
            }
            const bool last = half == 1 && n + 1 == A.nl, ple = half == 1 && !last && (prog[n + 1].kind & Q4_K_PLE) != 0;
            q4_res(A, L, Q4_R_ADD, 0, half == 0 ? Y.hc[1].norm : last ? A.hd.norm : ple ? 0 : prog[n + 1].hc[0].norm,
                   last ? A.out : Y.hc[half].dump, last ? A.hout : 0, T + Q4_OPS);
        }
        asm volatile("" :: "s"(tk[0]), "s"(tk[1]), "s"(tk[2]), "s"(tk[3]));
    }
    if (A.hd.norm) {
        const uint32_t T = A.tok0 + 2*A.nl*Q4_OPS;
        q4_down(A, L, A.hd.down, 256, prog[0].eps, T, T + 1);
        q4_up(A, L, A.hd.up, T + 1, A.xt, A.hx);
    } else if (A.hx) {
        q4_relay(A, A.xt);
    }
    if (A.hd.norm || A.hx) {
        q4_logits(A, L, A.xt);
    }
    q4_done(A);
}
#endif
