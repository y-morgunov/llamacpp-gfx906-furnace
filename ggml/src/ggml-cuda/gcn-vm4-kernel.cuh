#pragma once

// persistent decode kernel for gfx906: one token of qwen4exp 35B-A3B (Q8_0) through the layers of one card.
// 64 equal blocks, block b owns the rows 32b..32b+31 of the residual streams and computes the rows of every matrix
// that end up there. Vectors travel in 16-byte chunks with a token, there are no grid barriers.

#include "gcn-vm2-kernel.cuh"

#define Q4_NB  64
#define Q4_NT  512                  // 32 groups of 16 lanes, a group multiplies 256 weights of a row
#ifndef Q4_P
#define Q4_P   6                    // steps in flight
#endif
#ifndef Q4_VGPR
#define Q4_VGPR 64                  // two blocks have to fit in a CU
#endif
#define Q4_LDS (20*1024)

typedef VM_L uint8_t * q4_lds;
typedef float v2_f3 __attribute__((ext_vector_type(3), aligned(4)));

// exchange area of a card
enum : uint32_t {
    Q4_X_XN   = 0,                          // quantized residual * norm weight, 256 groups of 3 chunks
    Q4_X_SS   = Q4_X_XN + 256*48,           // sums of squares of the streams, chunk kind*64 + block
    Q4_X_C    = Q4_X_SS + 2*64*16,          // rows of the down projection and parts of the inject rows, kind*64 + block
    Q4_X_M    = Q4_X_C  + 3*64*16,          // mixed input, 64 groups
    Q4_X_MF   = Q4_X_M  + 64*48,            // the same as floats, 11 chunks per block
    Q4_X_QK   = Q4_X_MF + 64*11*16,         // halves of q and k, 22 chunks per block
    Q4_X_AB   = Q4_X_QK + 64*22*16,         // beta, exp(gate), 1 chunk per block
    Q4_X_A    = Q4_X_AB + 64*16,            // input of the output projection, 128 groups
    Q4_X_AS   = Q4_X_A  + 128*48,           // sums of squares of its half heads, 1 chunk per block
    Q4_X_RL   = Q4_X_AS + 64*16,            // router logits, part of the shared expert's gate, kind*64 + block
    Q4_X_H    = Q4_X_RL + 2*64*16,          // hidden values of the experts, 128 groups
    Q4_X_HS   = Q4_X_H  + 128*48,           // hidden values of the shared expert, 3 chunks per block
    Q4_X_SIZE = Q4_X_HS + 64*48,
};
#define Q4_NONE 0xFFFFFFF0u                 // offset beyond every buffer: the load returns 0

// LDS, floats unless noted
enum : int {
    Q4_L_R   = 0,                           // own rows of the residual [4][32]
    Q4_L_XN  = 512,                         // the same times the norm weight
    Q4_L_G   = 1024,                        // 1/rms of the streams [4], weights of the block output [4]
    Q4_L_ID  = 1056,                        // experts [8] (int), their weights [8], gate of the shared expert
    Q4_L_MX  = 1152,                        // own rows of the mixed input [32]
    Q4_L_O   = 1280,                        // own rows of the block output [32]
    Q4_L_V   = 1408,                        // [64]
    Q4_L_Z   = 1664,                        // [64]
    Q4_L_W   = 2048,                        // work area
};

struct q4_hc {
    uint64_t norm, down, up, dump;
};

struct q4_layer {
    uint32_t kind, pad;
    float    eps, eps_l2, l2, pad1;
    q4_hc    hc[2];
    uint64_t qkvz, ab, out, conv, dt, a, onorm, rs, rd, ss, sd;          // linear attention: weights, conv state (in, out), state (in, out)
    uint64_t router, shgate, gex, uex, dex, gsh, ush, dsh;               // experts
};

struct q4_args {
    const q4_layer * L;
    uint64_t         x;                     // exchange area
    uint64_t         in, out;               // residual
    uint32_t *       abort;
    uint64_t *       prof;
    uint32_t         tok0;
    int32_t          nl;
};

#define Q4_OPS 12                           // tokens per half layer

// ---------------------------------------------------------------- helpers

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
static __device__ __forceinline__ q4_slot q4_ldw(__amdgpu_buffer_rsrc_t r, uint32_t vw, uint32_t vs, uint32_t sw, uint32_t ss) {
    q4_slot s;
    s.w = q4_ld16(r, vw, sw);
    s.d = (uint32_t) __builtin_amdgcn_raw_buffer_load_b16(r, vs, ss, 3);
    return s;
}
static __device__ __forceinline__ float q4_dot(const q4_slot & s, vm_u4 a) {
    int t;
    VM_DOT4Z(t, s.w.x, a.x); VM_DOT4(t, s.w.y, a.y); VM_DOT4(t, s.w.z, a.z); VM_DOT4(t, s.w.w, a.w);
    return (float) t*vm_h2f(s.d);
}
static __device__ __forceinline__ float q4_sum8(float x) {
    x += vm_dppf<0x141>(x);
    x += vm_dppf<0x4E>(x);
    x += vm_dppf<0xB1>(x);
    return x;
}
static __device__ __forceinline__ float q4_dot4(vm_f4 a, vm_f4 b) {
    return a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
}
static __device__ __forceinline__ float q4_sigm(float x) { return 1.0f/(1.0f + v2_exp(-x)); }
static __device__ __forceinline__ float q4_silu(float x) { return x*q4_sigm(x); }

static __device__ __forceinline__ vm_u4 q4_f3(float a, float b, float c, uint32_t tok) {
    return (vm_u4) { __float_as_uint(a), __float_as_uint(b), __float_as_uint(c), tok << 16 };
}

// group of 32 values, 4 per lane: [q0 q1 q2 t] [q3 q4 q5 t] [q6 q7 d t]
static __device__ __forceinline__ void q4_emit(vm_f4 v, int j, uint32_t tok, uint64_t dst) {
    const float a   = vm_max8(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    const float inv = a > 0.0f ? 127.0f/a : 0.0f, d = a/127.0f;
    const int q0 = (int) roundf(v.x*inv), q1 = (int) roundf(v.y*inv), q2 = (int) roundf(v.z*inv), q3 = (int) roundf(v.w*inv);
    const uint32_t q  = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((uint32_t) (q3 & 0xFF) << 24);
    const uint32_t a1 = vm_dpp<0x101>(q), a2 = vm_dpp<0x102>(q); // from the next lanes
    if (j == 0 || j == 3 || j == 6) {
        vm_st16(dst + (j == 0 ? 0 : j == 3 ? 16 : 32), (vm_u4) { q, a1, j == 6 ? __float_as_uint(d) : a2, tok << 16 });
    }
}
// the same into LDS
static __device__ __forceinline__ void q4_quant(vm_f4 v, int j, VM_L uint32_t * q8, VM_L float * d8) {
    const float a   = vm_max8(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    const float inv = a > 0.0f ? 127.0f/a : 0.0f;
    const int q0 = (int) roundf(v.x*inv), q1 = (int) roundf(v.y*inv), q2 = (int) roundf(v.z*inv), q3 = (int) roundf(v.w*inv);
    *q8 = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((uint32_t) (q3 & 0xFF) << 24);
    if (j == 0) {
        *d8 = a/127.0f;
    }
}

// chunk c of N: off(c) is its place in the exchange area, put(c, words) takes it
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
        const int c = t + k*Q4_NT;
        if (c < N) {
            vm_u4 x = v[k];
            if ((x.w >> 16) != tok) {
                x = v2_wait(A.x + off(c), tok, true, A.abort);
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

template <class LD>
static __device__ __forceinline__ void q4_fill(q4_slot * s, LD && load) {
#pragma unroll
    for (int p = 0; p < Q4_P; p++) {
        load(s[p], p, true);
    }
}
// the slots are always loaded in the same order and unconditionally, only then the compiler waits for one step at a time
template <int NS, class LD, class ST>
static __device__ __forceinline__ void q4_run(q4_slot * s, LD && load, ST && step) {
    for (int i = 0; ; i += Q4_P) {
        if (i + Q4_P >= NS) {
#pragma unroll
            for (int p = 0; p < Q4_P; p++) {
                if (i + p < NS) {
                    step(s[p], i + p);
                }
            }
            break;
        }
#pragma unroll
        for (int p = 0; p < Q4_P; p++) {
            step(s[p], i + p);
            load(s[p], i + Q4_P + p, i + Q4_P + p < NS);
        }
    }
}

// ---------------------------------------------------------------- residual: add the block output, publish the next input
// x: residual to start with, norm: 0 at the end

static __device__ __forceinline__ void q4_res(const q4_args & A, q4_lds L, uint64_t x, uint64_t norm, uint64_t dump, uint32_t tok) {
    const int t = v2_tid(), b = v2_bid(blockIdx.x);
    if (t < 64) {
        const bool on = t < 32;
        const int  s = (t >> 3) & 3, j = t & 7, e = (s*2048 + 32*b)/4 + j;
        VM_L vm_f4 * R = (VM_L vm_f4 *) (L + Q4_L_R) + (t & 31);
        vm_f4 w = { 0.0f, 0.0f, 0.0f, 0.0f }, r = w;
        if (norm) {
            w = ((const VM_G vm_f4 *) norm)[e];
        }
        if (x) {
            r = ((const VM_G vm_f4 *) x)[e];
        } else {
            r = *R + ((VM_L float *) (L + Q4_L_G))[4 + s]*((VM_L vm_f4 *) (L + Q4_L_O))[j];
        }
        if (on) {
            *R = r;
            if (dump) {
                ((VM_G vm_f4 *) dump)[e] = r;
            }
        }
        if (norm) {
            const float ss = q4_sum8(q4_dot4(r, r));
            const vm_f4 v  = r*w;
            const float s0 = vm_lane(ss, 0), s1 = vm_lane(ss, 8), s2 = vm_lane(ss, 16), s3 = vm_lane(ss, 24);
            if (on) {
                ((VM_L vm_f4 *) (L + Q4_L_XN))[t] = v;
                q4_emit(v, j, tok, A.x + Q4_X_XN + (s*64 + b)*48);
            }
            if (t < 2) {
                vm_st16(A.x + Q4_X_SS + (t*64 + b)*16, t == 0 ? q4_f3(s0, s1, s2, tok) : q4_f3(s3, 0.0f, 0.0f, tok));
            }
        }
    }
}

// ---------------------------------------------------------------- hyper-connection, down projection (8192 x 260)

static __device__ __forceinline__ void q4_down(const q4_args & A, q4_lds L, uint64_t w, float eps, uint32_t ti, uint32_t to) {
    constexpr uint32_t RW = 257*32, RS = 257*2, SO = 260*RW;
    const int t = v2_tid(), b = v2_bid(blockIdx.x), l = t & 15, qw = t >> 4;
    const auto r = q4_rsrc(w, 260*(RW + RS));
    q4_slot s[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
        s[k] = q4_ldw(r, qw*256 + l*16, qw*16 + (l >> 1)*2, (4*b + k)*RW, SO + (4*b + k)*RS);
    }
    // the four inject rows: own columns, the sums are added up by the receivers
    const int  ir = (t >> 3) & 3, is = (t >> 1) & 3;
    const bool in = t < 32;
    const q4_slot si = q4_ldw(r, in ? (256 + ir)*RW + (is*64 + b)*32 + (t & 1)*16 : Q4_NONE, in ? SO + (256 + ir)*RS + (is*64 + b)*2 : Q4_NONE, 0, 0);

    VM_L uint8_t * const X  = L + Q4_L_W;
    VM_L float *   const XS = (VM_L float *) (X + 8192), * const G = (VM_L float *) (L + Q4_L_G);
    VM_L vm_f4 *   const P  = (VM_L vm_f4 *) (XS + 256);
    vm_f3 ss = { 0.0f, 0.0f, 0.0f };
    q4_gather<896>(A, ti, [&](int c) { return Q4_X_XN + (uint32_t) c*16; }, [&](int c, vm_u4 v) {
        if (c < 768) {
            q4_put_q(c, v, X, XS);
        } else {
            ss = (vm_f3) { __uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z) };
        }
    });
    if (t >= 256 && t < 384) { // waves 4 and 5 hold the sums of squares
        const float a0 = rsqrtf(vm_sum64(ss.x)/2048.0f + eps), a1 = rsqrtf(vm_sum64(ss.y)/2048.0f + eps), a2 = rsqrtf(vm_sum64(ss.z)/2048.0f + eps);
        if ((t & 63) == 0) {
            if (t < 320) {
                G[0] = a0; G[1] = a1; G[2] = a2;
            } else {
                G[3] = a0;
            }
        }
    }
    __syncthreads();
    const vm_u4 a  = ((VM_L vm_u4 *) X)[t];
    const float as = XS[t >> 1 & ~7 | (l >> 1)]*G[qw >> 3];
    vm_f4 y = { q4_dot(s[0], a)*as, q4_dot(s[1], a)*as, q4_dot(s[2], a)*as, q4_dot(s[3], a)*as };
    y = (vm_f4) { vm_sum16(y.x), vm_sum16(y.y), vm_sum16(y.z), vm_sum16(y.w) };
    if (l == 0) {
        P[qw] = y;
    }
    if (t < 64) {
        const int g = is*64 + b;
        const float i = q4_sum8(in ? q4_dot(si, ((VM_L vm_u4 *) X)[g*2 + (t & 1)])*XS[g]*G[is] : 0.0f);
        if (in && (t & 7) == 0) {
            ((VM_L float *) (P + 32))[ir] = i;
        }
    }
    __syncthreads();
    if (t < 64) {
        y = P[t & 31];
        y = (vm_f4) { v2_sum32(y.x), v2_sum32(y.y), v2_sum32(y.z), v2_sum32(y.w) }*0.25f;
        const vm_f4 i = P[32]*0.25f;
        if (t < 3) {
            vm_st16(A.x + Q4_X_C + (t*64 + b)*16, t == 0 ? q4_f3(y.x, y.y, y.z, to) : t == 1 ? q4_f3(y.w, i.x, i.y, to) : q4_f3(i.z, i.w, 0.0f, to));
        }
    }
}

// ---------------------------------------------------------------- hyper-connection, up projection (256 x 8192) and mean of the gated streams

static __device__ __forceinline__ void q4_up(const q4_args & A, q4_lds L, uint64_t w, uint32_t ti, uint32_t to) {
    constexpr uint32_t RW = 9*32, RS = 9*2, SO = 8192*RW;
    const int t = v2_tid(), b = v2_bid(blockIdx.x), l = t & 15, qw = t >> 4;
    const auto r = q4_rsrc(w, 8192*(RW + RS));
    q4_slot s[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
        s[k] = q4_ldw(r, qw*RW + l*16, qw*RS + (l >> 1)*2, (k*2048 + 32*b)*RW, SO + (k*2048 + 32*b)*RS);
    }
    VM_L float * const Y  = (VM_L float *) (L + Q4_L_W), * const YS = Y + 512, * const G = (VM_L float *) (L + Q4_L_G);
    VM_L uint32_t * const YQ = (VM_L uint32_t *) (Y + 256);
    v2_f2 in = { 0.0f, 0.0f };
    q4_gather<192>(A, ti, [&](int c) { return Q4_X_C + (uint32_t) c*16; }, [&](int c, vm_u4 v) {
        const int k = c >> 6, i = c & 63;
        const v2_f3 f = { __uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z) };
        if (k == 0) {
            *(VM_L v2_f3 *) (Y + 4*i) = f;
        } else if (k == 1) {
            Y[4*i + 3] = f.x;
            in = (v2_f2) { f.y, f.z };
        } else {
            in = (v2_f2) { f.x, f.y };
        }
    });
    if (t >= 64 && t < 192) {
        const float a0 = 2.0f*q4_sigm(vm_sum64(in.x)), a1 = 2.0f*q4_sigm(vm_sum64(in.y));
        if ((t & 63) == 0) {
            *(VM_L v2_f2 *) (G + (t < 128 ? 4 : 6)) = (v2_f2) { a0, a1 };
        }
    }
    __syncthreads();
    if (t < 64) {
        const vm_f4 y = ((VM_L vm_f4 *) Y)[t];
        q4_quant((vm_f4) { q4_silu(y.x), q4_silu(y.y), q4_silu(y.z), q4_silu(y.w) }, t & 7, YQ + t, YS + (t >> 3));
    }
    __syncthreads();
    const vm_u4 a  = ((VM_L vm_u4 *) YQ)[l];
    const float as = YS[l >> 1];
    VM_L float * const XN = (VM_L float *) (L + Q4_L_XN), * const M = (VM_L float *) (L + Q4_L_MX);
    float m = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        m += XN[k*32 + qw]*G[k]*q4_sigm(vm_sum16(q4_dot(s[k], a)*as));
    }
    if (l == 0) {
        M[qw] = m*0.25f;
    }
    __syncthreads();
    if (t < 64) {
        const vm_f4 v = ((VM_L vm_f4 *) M)[t & 7];
        if (t < 8) {
            q4_emit(v, t, to, A.x + Q4_X_M + b*48);
        }
        if (t < 11) {
            vm_st16(A.x + Q4_X_MF + (b*11 + t)*16, q4_f3(M[3*t], M[3*t + 1], t < 10 ? M[3*t + 2] : 0.0f, to));
        }
    }
}

// ---------------------------------------------------------------- linear attention: q, k, v, z, beta, alpha and the convolution
// block b: rows 64b.. of (q, k), of v and of z, row b of beta_alpha

static __device__ __forceinline__ void q4_qkvz(const q4_args & A, q4_lds L, const VM_C q4_layer & Y, uint32_t ti, uint32_t to) {
    constexpr uint32_t RW = 65*32, RS = 65*2, M = 12288, SO = M*RW;
    const int t = v2_tid(), b = v2_bid(blockIdx.x), l = t & 15, qw = t >> 4;
    const uint32_t vw = (qw >> 3)*RW + (qw & 7)*256 + l*16, vs = (qw >> 3)*RS + (qw & 7)*16 + (l >> 1)*2;
    void * const w = (void *) Y.qkvz;
    auto load = [&](q4_slot & s, int i, bool real) {
        const uint32_t row = 64*b + (i >> 4)*4096 + (i & 15)*4;
        s = q4_ldw(__builtin_amdgcn_make_buffer_rsrc(w, (short) 0, real ? M*(RW + RS) : 0u, 0x00027000), vw, vs, row*RW, SO + row*RS);
    };
    q4_slot s[Q4_P];
    q4_fill(s, load);

    VM_L uint8_t * const X  = L + Q4_L_W;
    VM_L float *   const XS = (VM_L float *) (X + 2048), * const P = XS + 64, * const CV = P + 48*32, * const T = CV + 128*8;
    // row of beta_alpha, 4 weights per lane
    const auto     rb = q4_rsrc(Y.ab, 64*(RW + RS));
    const uint32_t wb = __builtin_amdgcn_raw_buffer_load_b32(rb, t*4, b*RW, 3), db = (uint32_t) __builtin_amdgcn_raw_buffer_load_b16(rb, (t >> 3)*2, 64*RW + b*RS, 3);
    // convolution: state and taps of the channels of (q, k) and v
    const int ch = 64*b + (t & 63) + (t & 64 ? 4096 : 0);
    v2_u3 cs = { 0, 0, 0 };
    vm_u4 ck = { 0, 0, 0, 0 };
    float nw = 0.0f;
    if (t < 128) {
        cs = ((const VM_G v2_u3 *) Y.rs)[ch];
        ck = ((const VM_G vm_u4 *) Y.conv)[ch];
        nw = ((const VM_G float *) Y.onorm)[64*(b & 1) + (t & 63)];
    }
    const float dt = ((const VM_C float *) Y.dt)[b & 31], aa = ((const VM_C float *) Y.a)[b & 31];

    q4_gather<192>(A, ti, [&](int c) { return Q4_X_M + (uint32_t) c*16; }, [&](int c, vm_u4 v) { q4_put_q(c, v, X, XS); });
    if (t < 128) {
        *(VM_L v2_u3 *) (CV + t*8)     = cs;
        *(VM_L vm_u4 *) (CV + t*8 + 4) = ck;
        if (t < 64) {
            T[t] = nw;
        }
    }
    __syncthreads();
    const vm_u4 a  = ((VM_L vm_u4 *) X)[(qw & 7)*16 + l];
    const float as = XS[(qw & 7)*8 + (l >> 1)];
    {
        int z;
        VM_DOT4Z(z, wb, ((VM_L uint32_t *) X)[t]);
        const float y = vm_sum16((float) z*vm_h2f(db)*XS[t >> 3]);
        if (l == 0) {
            T[64 + qw] = y;
        }
    }
    VM_L float * pp = P + qw;
    q4_run<48>(s, load, [&](const q4_slot & x, int) {
        const float v = vm_sum16(q4_dot(x, a)*as);
        if (l == 0) {
            *pp = v;
        }
        pp += 32;
    });
    __syncthreads();
    // 8 lanes per row
    const int i = t >> 3, g = t & 7, o = (i >> 2)*32 + (i & 3)*8 + g;
    const float x0 = q4_sum8(P[o]), x1 = q4_sum8(P[o + 512]), x2 = q4_sum8(P[o + 1024]);
    const float yb = v2_sum32(t < 32 ? T[64 + t] : 0.0f);
    if (g < 2) {
        const float x = g == 0 ? x0 : x1;
        VM_L float * const c = CV + (g*64 + i)*8;
        const v2_f3 s3 = *(VM_L v2_f3 *) c;
        const vm_f4 k4 = *(VM_L vm_f4 *) (c + 4);
        const float y  = q4_silu(s3.x*k4.x + s3.y*k4.y + s3.z*k4.z + x*k4.w);
        ((VM_G v2_f3 *) Y.rd)[64*b + i + g*4096] = (v2_f3) { s3.y, s3.z, x };
        (g == 0 ? T + 96 : (VM_L float *) (L + Q4_L_V))[i] = y;
        if (g == 0) {
            ((VM_L float *) (L + Q4_L_Z))[i] = q4_sigm(x2)*T[i];
        }
    }
    __syncthreads();
    if (t < 64) {
        if (t < 22) {
            vm_st16(A.x + Q4_X_QK + (b*22 + t)*16, q4_f3(T[96 + 3*t], t < 21 ? T[97 + 3*t] : 0.0f, t < 21 ? T[98 + 3*t] : 0.0f, to));
        }
        if (t == 0) {
            const float v = b < 32 ? q4_sigm(yb) : v2_exp(logf(1.0f + v2_exp(yb + dt))*aa);
            vm_st16(A.x + Q4_X_AB + b*16, q4_f3(v, 0.0f, 0.0f, to));
        }
    }
}

// ---------------------------------------------------------------- linear attention: state update, block b has half of the columns of head b/2

static __device__ __forceinline__ void q4_gdn(const q4_args & A, q4_lds L, const VM_C q4_layer & Y, uint32_t ti, uint32_t to) {
    const int t = v2_tid(), b = v2_bid(blockIdx.x), h = b >> 1, hq = h & 15, col = t >> 3, l8 = t & 7;
    const auto     rs = q4_rsrc(Y.ss, 32*65536), rd = q4_rsrc(Y.sd, 32*65536);
    const uint32_t vo = (64*(b & 1) + col)*512 + l8*16;
    vm_f4 S[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        S[j] = __builtin_bit_cast(vm_f4, __builtin_amdgcn_raw_buffer_load_b128(rs, vo + j*128, h*65536, 1));
    }
    VM_L float * const Q = (VM_L float *) (L + Q4_L_W), * const T = Q + 256;
    q4_gather<90>(A, ti, [&](int c) {
        return c < 44 ? Q4_X_QK + (2*hq*22 + c)*16 : c < 88 ? Q4_X_QK + ((32 + 2*hq)*22 + c - 44)*16 : Q4_X_AB + (c == 88 ? h : 32 + h)*16;
    }, [&](int c, vm_u4 v) {
        const v2_f3 f = { __uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z) };
        if (c < 88) {
            const int k = c/22, i = c - k*22;
            Q[64*k + 3*i] = f.x;
            if (i < 21) {
                *(VM_L v2_f2 *) (Q + 64*k + 3*i + 1) = (v2_f2) { f.y, f.z };
            }
        } else {
            T[c - 88] = f.x;
        }
    });
    __syncthreads();
    const float be = T[0], eg = T[1], v = ((VM_L float *) (L + Q4_L_V))[col];
    vm_f4 q[4], k[4];
    float sq = 0.0f, sk = 0.0f, kv = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        q[j] = ((VM_L vm_f4 *) Q)[j*8 + l8];
        k[j] = ((VM_L vm_f4 *) Q)[j*8 + l8 + 32];
        sq  += q4_dot4(q[j], q[j]);
        sk  += q4_dot4(k[j], k[j]);
        kv  += q4_dot4(S[j], k[j]);
    }
    const float nq = rsqrtf(q4_sum8(sq)/128.0f + Y.eps_l2)*Y.l2, nk = rsqrtf(q4_sum8(sk)/128.0f + Y.eps_l2)*Y.l2;
    const float de = (v - eg*q4_sum8(kv)*nk)*be*nk;
    float o = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        S[j] = eg*S[j] + k[j]*de;
        o   += q4_dot4(S[j], q[j]);
        __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(v2_ub4, S[j]), rd, vo + j*128, h*65536, 1);
    }
    o = q4_sum8(o)*nq;
    if (l8 == 0) {
        T[4 + col]  = o;
        T[68 + col] = o*((VM_L float *) (L + Q4_L_Z))[col];
    }
    __syncthreads();
    if (t < 64) {
        const vm_f4 u  = ((VM_L vm_f4 *) (T + 4))[t & 15], y = ((VM_L vm_f4 *) (T + 68))[t & 15];
        const float ss = vm_sum16(q4_dot4(u, u));
        if (t < 16) {
            q4_emit(y, l8, to, A.x + Q4_X_A + (2*b + (t >> 3))*48);
        }
        if (t == 0) {
            vm_st16(A.x + Q4_X_AS + b*16, q4_f3(ss, 0.0f, 0.0f, to));
        }
    }
}

// ---------------------------------------------------------------- output projection of both kinds of attention (4096 x 2048)

static __device__ __forceinline__ void q4_out(const q4_args & A, q4_lds L, uint64_t w, float eps, uint32_t ti) {
    constexpr uint32_t RW = 129*32, RS = 129*2, M = 2048, SO = M*RW;
    const int t = v2_tid(), b = v2_bid(blockIdx.x), l = t & 15, qw = t >> 4;
    const uint32_t vw = (qw >> 4)*RW + (qw & 15)*256 + l*16, vs = (qw >> 4)*RS + (qw & 15)*16 + (l >> 1)*2;
    void * const wp = (void *) w;
    auto load = [&](q4_slot & s, int i, bool real) {
        const uint32_t row = 32*b + i*2;
        s = q4_ldw(__builtin_amdgcn_make_buffer_rsrc(wp, (short) 0, real ? M*(RW + RS) : 0u, 0x00027000), vw, vs, row*RW, SO + row*RS);
    };
    q4_slot s[Q4_P];
    q4_fill(s, load);
    VM_L uint8_t * const X  = L + Q4_L_W;
    VM_L float *   const XS = (VM_L float *) (X + 4096), * const SA = XS + 128, * const P = SA + 64;
    q4_gather<448>(A, ti, [&](int c) { return Q4_X_A + (uint32_t) c*16; }, [&](int c, vm_u4 v) {
        if (c < 384) {
            q4_put_q(c, v, X, XS);
        } else {
            SA[c - 384] = __uint_as_float(v.x);
        }
    });
    __syncthreads();
    const int   g = qw & 15, hd = 2*g + (l >> 3);
    const vm_u4 a  = ((VM_L vm_u4 *) X)[g*16 + l];
    const float as = XS[g*8 + (l >> 1)]*rsqrtf((SA[2*hd] + SA[2*hd + 1])/128.0f + eps);
    VM_L float * pp = P + qw;
    q4_run<16>(s, load, [&](const q4_slot & x, int) {
        const float v = vm_sum16(q4_dot(x, a)*as);
        if (l == 0) {
            *pp = v;
        }
        pp += 32;
    });
    __syncthreads();
    const float y = vm_sum16(P[t]);
    if (l == 0) {
        ((VM_L float *) (L + Q4_L_O))[qw] = y;
    }
    __syncthreads();
}

// ---------------------------------------------------------------- router (2048 x 256, f32), gate of the shared expert

static __device__ __forceinline__ void q4_router(const q4_args & A, q4_lds L, const VM_C q4_layer & Y, uint32_t ti, uint32_t to) {
    const int t = v2_tid(), b = v2_bid(blockIdx.x), l = t & 15, qw = t >> 4;
    const auto r = q4_rsrc(Y.router, 256*8192), rs = q4_rsrc(Y.shgate, 8192);
    vm_f4 w[4], ws;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        w[k] = __builtin_bit_cast(vm_f4, q4_ld16(r, t*16, (4*b + k)*8192));
    }
    ws = __builtin_bit_cast(vm_f4, q4_ld16(rs, t < 8 ? t*16 : Q4_NONE, 128*b));
    VM_L float * const X = (VM_L float *) (L + Q4_L_W);
    VM_L vm_f4 * const P = (VM_L vm_f4 *) (X + 2048);
    q4_gather<704>(A, ti, [&](int c) { return Q4_X_MF + (uint32_t) c*16; }, [&](int c, vm_u4 v) {
        const int k = c/11, i = c - k*11;
        VM_L float * const p = X + 32*k + 3*i;
        *(VM_L v2_u2 *) p = (v2_u2) { v.x, v.y };
        if (i < 10) {
            p[2] = __uint_as_float(v.z);
        }
    });
    __syncthreads();
    const vm_f4 x = ((VM_L vm_f4 *) X)[t];
    vm_f4 y = { vm_sum16(q4_dot4(w[0], x)), vm_sum16(q4_dot4(w[1], x)), vm_sum16(q4_dot4(w[2], x)), vm_sum16(q4_dot4(w[3], x)) };
    if (l == 0) {
        P[qw] = y;
    }
    __syncthreads();
    if (t < 64) {
        y = P[t & 31];
        y = (vm_f4) { v2_sum32(y.x), v2_sum32(y.y), v2_sum32(y.z), v2_sum32(y.w) };
        const float sh = q4_sum8(q4_dot4(ws, ((VM_L vm_f4 *) (L + Q4_L_MX))[t & 7]));
        if (t < 2) {
            vm_st16(A.x + Q4_X_RL + (t*64 + b)*16, t == 0 ? q4_f3(y.x, y.y, y.z, to) : q4_f3(y.w, sh, 0.0f, to));
        }
    }
}

// the 8 largest of 256 values, softmax over them; runs in one wave
static __device__ __forceinline__ void q4_top8(q4_lds L, VM_L const float * lg, float sh) {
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
    if (t == 8) {
        wt[8] = sh;
    }
}

// ---------------------------------------------------------------- experts: gate and up (2048 x 512), block b has 64 pairs of rows of expert b/8

static __device__ __forceinline__ void q4_exp1(const q4_args & A, q4_lds L, const VM_C q4_layer & Y, uint32_t tm, uint32_t tr, uint32_t to) {
    constexpr uint32_t RW = 65*32, RS = 65*2, M = 512, SO = M*RW, SL = M*(RW + RS);
    const int t = v2_tid(), b = v2_bid(blockIdx.x), l = t & 15, qw = t >> 4;
    const uint32_t vw = (qw >> 3)*RW + (qw & 7)*256 + l*16, vs = (qw >> 3)*RS + (qw & 7)*16 + (l >> 1)*2;
    q4_slot h[4]; // shared expert: 8 pairs of rows
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const uint32_t row = 8*b + 4*(k & 1);
        h[k] = q4_ldw(q4_rsrc(k < 2 ? Y.gsh : Y.ush, SL), vw, vs, row*RW, SO + row*RS);
    }
    VM_L uint8_t * const X  = L + Q4_L_W;
    VM_L float *   const XS = (VM_L float *) (X + 2048), * const P = XS + 64, * const LG = P + 36*32, * const H = LG;
    q4_gather<192>(A, tm, [&](int c) { return Q4_X_M + (uint32_t) c*16; }, [&](int c, vm_u4 v) { q4_put_q(c, v, X, XS); });
    __syncthreads();
    const vm_u4 a  = ((VM_L vm_u4 *) X)[(qw & 7)*16 + l];
    const float as = XS[(qw & 7)*8 + (l >> 1)];
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const float v = vm_sum16(q4_dot(h[k], a)*as);
        if (l == 0) {
            P[k*32 + qw] = v;
        }
    }
    float sh = 0.0f;
    q4_gather<128>(A, tr, [&](int c) { return Q4_X_RL + (uint32_t) c*16; }, [&](int c, vm_u4 v) {
        const int i = c & 63;
        if (c < 64) {
            *(VM_L v2_u3 *) (LG + 4*i) = (v2_u3) { v.x, v.y, v.z };
        } else {
            LG[4*i + 3] = __uint_as_float(v.x);
            sh = __uint_as_float(v.y);
        }
    });
    __syncthreads();
    if (t >= 64 && t < 128) {
        q4_top8(L, LG, q4_sigm(vm_sum64(sh)));
    }
    __syncthreads();
    const uint32_t id = __builtin_amdgcn_readfirstlane(((VM_L uint32_t *) (L + Q4_L_ID))[b >> 3]);
    const uint64_t pg = Y.gex + (uint64_t) id*SL, pu = Y.uex + (uint64_t) id*SL;
    auto load = [&](q4_slot & s, int i, bool real) {
        const uint32_t row = 64*(b & 7) + (i & 15)*4;
        s = q4_ldw(q4_rsrc(i < 16 ? pg : pu, real ? SL : 0u), vw, vs, row*RW, SO + row*RS);
    };
    q4_slot s[Q4_P];
    q4_fill(s, load);
    VM_L float * pp = P + 128 + qw;
    q4_run<32>(s, load, [&](const q4_slot & x, int) {
        const float v = vm_sum16(q4_dot(x, a)*as);
        if (l == 0) {
            *pp = v;
        }
        pp += 32;
    });
    __syncthreads();
    const int i = t >> 3, g = t & 7, o = 128 + (i >> 2)*32 + (i & 3)*8 + g;
    const float y = q4_silu(q4_sum8(P[o]))*q4_sum8(P[o + 512]);
    if (g == 0) {
        H[i] = y;
    }
    if (t < 64) {
        const float ys = q4_silu(q4_sum8(P[(i >> 2)*32 + (i & 3)*8 + g]))*q4_sum8(P[64 + (i >> 2)*32 + (i & 3)*8 + g]);
        if (g == 0) {
            H[64 + i] = ys;
        }
    }
    __syncthreads();
    if (t < 64) {
        const vm_f4 v = ((VM_L vm_f4 *) H)[t & 15];
        if (t < 16) {
            q4_emit(v, t & 7, to, A.x + Q4_X_H + (2*b + (t >> 3))*48);
        }
        if (t < 3) {
            vm_st16(A.x + Q4_X_HS + (b*3 + t)*16, q4_f3(H[64 + 3*t], H[65 + 3*t], t < 2 ? H[66 + 3*t] : 0.0f, to));
        }
    }
}

// ---------------------------------------------------------------- experts: down (512 x 2048), weighted sum of the own rows

static __device__ __forceinline__ void q4_exp2(const q4_args & A, q4_lds L, const VM_C q4_layer & Y, uint32_t ti) {
    constexpr uint32_t RW = 17*32, RS = 17*2, M = 2048, SO = M*RW, SL = M*(RW + RS);
    const int t = v2_tid(), b = v2_bid(blockIdx.x), l = t & 15, qw = t >> 4;
    const uint32_t vw = (qw >> 1)*RW + (qw & 1)*256 + l*16, vs = (qw >> 1)*RS + (qw & 1)*16 + (l >> 1)*2;
    VM_L uint32_t * const ID = (VM_L uint32_t *) (L + Q4_L_ID);
    uint32_t id[8];
#pragma unroll
    for (int k = 0; k < 8; k++) {
        id[k] = __builtin_amdgcn_readfirstlane(ID[k]);
    }
    auto load = [&](q4_slot & s, int i, bool real) { // two steps per expert
        const uint32_t row = 32*b + 16*(i & 1);
        const uint64_t p = i < 16 ? Y.dex + (uint64_t) id[(i >> 1) & 7]*SL : Y.dsh;
        s = q4_ldw(q4_rsrc(p, real ? SL : 0u), vw, vs, row*RW, SO + row*RS);
    };
    q4_slot s[Q4_P];
    q4_fill(s, load);
    VM_L uint8_t * const X  = L + Q4_L_W;
    VM_L float *   const XS = (VM_L float *) (X + 9*512), * const F = XS + 144;
    q4_gather<576>(A, ti, [&](int c) { return Q4_X_H + (uint32_t) c*16; }, [&](int c, vm_u4 v) {
        if (c < 384) {
            q4_put_q(c, v, X, XS);
        } else {
            const int k = (c - 384)/3, i = c - 384 - k*3;
            VM_L float * const p = F + 8*k + 3*i;
            *(VM_L v2_u2 *) p = (v2_u2) { v.x, v.y };
            if (i < 2) {
                p[2] = __uint_as_float(v.z);
            }
        }
    });
    __syncthreads();
    if (t < 128) {
        q4_quant(((VM_L vm_f4 *) F)[t], t & 7, (VM_L uint32_t *) (X + 4096) + t, XS + 128 + (t >> 3));
    }
    __syncthreads();
    float y[2] = { 0.0f, 0.0f };
    q4_run<18>(s, load, [&](const q4_slot & x, int i) {
        const int   k  = i >> 1;
        const vm_u4 a  = ((VM_L vm_u4 *) X)[k*32 + (qw & 1)*16 + l];
        const float as = XS[k*16 + (qw & 1)*8 + (l >> 1)]*((VM_L float *) (ID + 8))[k];
        y[i & 1] += q4_dot(x, a)*as;
    });
    y[0] = v2_sum32(y[0]);
    y[1] = v2_sum32(y[1]);
    if ((t & 31) == 0) {
        ((VM_L float *) (L + Q4_L_O))[t >> 5]        = y[0];
        ((VM_L float *) (L + Q4_L_O))[(t >> 5) + 16] = y[1];
    }
    __syncthreads();
}

// ---------------------------------------------------------------- program

static __device__ __forceinline__ void q4_stamp(const q4_args & A, int n, int op) {
    if (A.prof && threadIdx.x < 64) {
        v2_stamp(A.prof + ((n & 15)*16 + op)*Q4_NB + blockIdx.x);
    }
}

static __global__ void __launch_bounds__(Q4_NT, 1) __attribute__((amdgpu_num_vgpr(Q4_VGPR))) vm4_main(const q4_args A) {
    __shared__ __align__(16) uint8_t lds[Q4_LDS];
    __builtin_amdgcn_s_dcache_inv();
    __builtin_amdgcn_buffer_wbinvl1();
    const q4_lds L = (q4_lds) lds;
    const VM_C q4_layer * const prog = (const VM_C q4_layer *) (uint64_t) A.L;
    q4_stamp(A, 0, 15);
    q4_res(A, L, A.in, prog[0].hc[0].norm, 0, A.tok0);
    for (int n = 0; n < A.nl; n++) {
        const VM_C q4_layer & Y = prog[n];
        uint32_t tk[5];
#pragma unroll
        for (int k = 0; k < 5; k++) { // the next descriptor
            tk[k] = v2_touch((const uint8_t *) (A.L + n + 1) + 64*k);
        }
#pragma clang loop unroll(disable)
        for (int half = 0; half < 2; half++) {
            const uint32_t T = A.tok0 + (2*n + half)*Q4_OPS;
            q4_down(A, L, Y.hc[half].down, Y.eps, T, T + 1);
            q4_stamp(A, n, half*8);
            q4_up(A, L, Y.hc[half].up, T + 1, T + 2);
            q4_stamp(A, n, half*8 + 1);
            if (half == 0) {
                q4_qkvz(A, L, Y, T + 2, T + 3);
                q4_stamp(A, n, 2);
                q4_gdn(A, L, Y, T + 3, T + 4);
                q4_stamp(A, n, 3);
                q4_out(A, L, Y.out, Y.eps, T + 4);
                q4_stamp(A, n, 4);
            } else {
                q4_router(A, L, Y, T + 2, T + 3);
                q4_stamp(A, n, 10);
                q4_exp1(A, L, Y, T + 2, T + 3, T + 4);
                q4_stamp(A, n, 11);
                q4_exp2(A, L, Y, T + 4);
                q4_stamp(A, n, 12);
            }
            const bool last = half == 1 && n + 1 == A.nl;
            q4_res(A, L, 0, half == 0 ? Y.hc[1].norm : last ? 0 : prog[n + 1].hc[0].norm, last ? A.out : Y.hc[half].dump, T + Q4_OPS);
        }
        asm volatile("" :: "s"(tk[0]), "s"(tk[1]), "s"(tk[2]), "s"(tk[3]), "s"(tk[4]));
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    q4_stamp(A, A.nl - 1, 14);
}
