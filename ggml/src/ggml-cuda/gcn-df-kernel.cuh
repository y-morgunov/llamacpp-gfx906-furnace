#pragma once

// DFlash2 drafter of qwen4exp 35B-A3B on one gfx906 card, one launch per token. The features of accepted tokens become keys and values
// in a ring; a block of the last token and 3 masks gives the logits of the next 3 tokens over a short list of words.
// Same scheme as gcn-vm4-kernel.cuh: 60 blocks with a CU each, vectors travel in 16-byte chunks with a token. A block owns 8 or 9
// chunks of 4 rows of every vector. All matrices are stored as steps: 4 rows of 2048 weights, then their scales.

#include "gcn-vm4-kernel.cuh"

#define DF_NB   60
#define DF_NT   512
#define DF_NP   4                   // positions of a block
#define DF_NI   4                   // rows of features
#define DF_NL   5
#define DF_RING 1024                // cells per sequence
#define DF_KV   (2*DF_RING*512u)    // bytes of a layer: keys, values
#define DF_STEP 8704u
#define DF_ROW  2176u               // row of the short list: values, scales
#define DF_AP   15                  // parts of the cells
#define DF_AC   516                 // chunks of a partial result: 16 heads x 32, 4 with the sums of the weights
#ifndef DF_P
#define DF_P    2                   // steps in flight: more of them make the memory slower
#endif
#ifndef DF_PH
#define DF_PH   4                   // rows of the short list in flight, 1, 2 or 4
#endif
#ifndef DF_PD
#define DF_PD   2                   // the same in df_down()
#endif
#define DF_OPS  48                  // tokens per launch
#define DF_LDS  (60*1024 + 128)

enum : uint32_t { // exchange area
    DF_X_F    = 0,                                // features: row, 2560 chunks
    DF_X_G    = DF_X_F + DF_NI*2560*16,           // fused features: row, 512
    DF_X_X    = DF_X_G + DF_NI*512*16,            // residual: position, 512
    DF_X_Z    = DF_X_X + DF_NP*512*16,            // input of a group of matrices: position, 256 packets of 8 values
    DF_X_Q    = DF_X_Z + DF_NP*256*16,            // q, k, v: position or 4 + row, 640
    DF_X_AC   = DF_X_Q + 8*640*16,                // partial results of the attention: block, DF_AC
    DF_X_AT   = DF_X_AC + DF_NB*DF_AC*16,         // result of the attention: position, 256 packets
    DF_X_H    = DF_X_AT + DF_NP*256*16,           // hidden values: position, 768 packets
    DF_X_SIZE = DF_X_H + DF_NP*768*16
};

enum : int { // LDS
    DF_L_XO = 0,                    // own residual [9 chunks][4 positions]
    DF_L_C  = 640,                  // coefficients of the convolution [3 groups][4 positions][8 parts][4]
    DF_L_RT = 2176,                 // cos, sin [4 positions, 4 rows][64]
    DF_L_G  = 6528,                 // quantized fused features [4][2048], scales [4][64]
    DF_L_W  = 15744,                // work area
};

struct df_layer {
    uint64_t an, acb, qn, kn, fn, fcb;            // norms, fixed part of the convolutions [side][tap][2048]
    int32_t  acp, qkv, o, fcp, gu, dn;            // first steps of the matrices
};

struct df_args {
    const df_layer * L;
    uint64_t   w;                   // steps
    uint64_t   x;                   // exchange area
    uint64_t   kv;                  // ring of the sequence
    uint64_t   en, on, mask;        // norm of the fused features and of the output, embedding of the mask
    uint64_t   emb;                 // host memory: embedding of the last token
    uint64_t   ft[DF_NI];           // features, 2560 chunks each
    uint64_t   hw, y;               // short list; host memory: logits [3][nh], gate [3][256]
    uint64_t   dump;                // tests: residual after every half of a layer
    uint64_t * prof;                // tests: clock of the blocks
    uint32_t * abort;
    uint32_t * fin;                 // blocks that are done
    uint32_t * done;                // host memory: the last launch that is done
    uint32_t   fin_last, run, tok0;
    int32_t    fc, sh;              // first steps
    int32_t    nh;
    int32_t    ni, nb;              // rows of features, 0: no block
    int32_t    plain;               // the features are f32
    int32_t    p0;                  // first position with logits, 1..3
    int32_t    pos, ipos[DF_NI];    // position of the last token, of the rows
    int32_t    cell[DF_NI];         // cells of the rows
    int32_t    first, nctx;         // visible cells
    float      theta, eps;
};

#ifdef DF_PROF
static __device__ __forceinline__ void df_mark(const df_args & A, uint32_t tok, int phase) {
    if (A.prof) {
        const uint64_t t = __builtin_amdgcn_s_memrealtime();
        if ((threadIdx.x & 63) == 0) {
            ((VM_G uint64_t *) A.prof)[((tok - A.tok0)*4 + phase)*512 + blockIdx.x*8 + (threadIdx.x >> 6)] = t;
        }
    }
}
#else
#define df_mark(A, tok, phase)
#endif

static __device__ __forceinline__ int df_c0(int b) { return 512*b/DF_NB; } // first chunk of a block

// first group of the convolution that a block needs: for its chunks and for its pairs of chunks
static __device__ __forceinline__ int df_g0(int b) {
    const int c = df_c0(b), q = 2*(256*b/DF_NB);
    return (c < q ? c : q) >> 2;
}
// step n of a block: the blocks take turns, so all of them read neighbouring memory
static __device__ __forceinline__ int df_at(int w0, int n) { return w0 + n*DF_NB + q4_bid(); }

static __device__ __forceinline__ q4_slot df_step(uint64_t w, int i, int t) { // i < 0: zeros
    const bool     ok = i >= 0;
    const auto     r  = q4_rsrc(w, ok ? 0xFFFFFFF0u : 0u);
    const uint32_t so = (uint32_t) (ok ? i : 0)*DF_STEP;
    q4_slot s;
    s.w = q4_ld16(r, t*16, so);
    s.d = (uint32_t) __builtin_amdgcn_raw_buffer_load_b16(r, 8192 + (t >> 1)*2, so, 3);
    return s;
}

// lane t takes the chunks t + 512*k < N; off(k, c): place in the exchange area or Q4_NONE
template <int N, class O, class F>
static __device__ __forceinline__ void df_gather(const df_args & A, uint32_t tok, O && off, F && put) {
    constexpr int IT = (N + DF_NT - 1)/DF_NT;
    const int  t = v2_tid();
    const auto r = q4_rsrc(A.x, DF_X_SIZE);
    tok &= 0xFFFF;
    vm_u4 v[IT];
#pragma unroll
    for (int k = 0; k < IT; k++) {
        const int c = t + k*DF_NT;
        v[k] = q4_ld16(r, c < N ? off(k, c) : Q4_NONE, 0);
    }
#pragma unroll
    for (int k = 0; k < IT; k++) {
        const int      c = t + k*DF_NT;
        const uint32_t o = c < N ? off(k, c) : Q4_NONE;
        if (o != Q4_NONE) {
            vm_u4 x = v[k];
            if ((x.w >> 16) != tok) {
                x = v2_wait(A.x + o, tok, true, A.abort);
            }
            put(k, c, x);
        }
    }
}

// 4 values with a given scale; the conversion rounds to nearest and clamps
static __device__ __forceinline__ uint32_t df_pk4(vm_f4 v, float inv) {
    const vm_f4 x = v*inv + 128.0f;
    uint32_t q;
    asm("v_cvt_pk_u8_f32 %0, %1, 0, 0\n\tv_cvt_pk_u8_f32 %0, %2, 1, %0\n\tv_cvt_pk_u8_f32 %0, %3, 2, %0\n\tv_cvt_pk_u8_f32 %0, %4, 3, %0"
        : "=&v"(q) : "v"(x.x), "v"(x.y), "v"(x.z), "v"(x.w));
    return q ^ 0x80808080u;
}
static __device__ __forceinline__ float df_max4(vm_f4 v) { return fmaxf(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fabsf(v.z)), fabsf(v.w)); }

// ns steps with DF_P loads in flight
template <class S, class LD, class ST> static __device__ __forceinline__ void df_run(S * s, int ns, LD && load, ST && step) {
    for (int i = 0; ; i += DF_P) {
        if (i + DF_P >= ns) {
#pragma unroll
            for (int p = 0; p < DF_P; p++) {
                step(s[p], i + p);
            }
            break;
        }
#pragma unroll
        for (int p = 0; p < DF_P; p++) {
            step(s[p], i + p);
            load(s[p], i + DF_P + p);
        }
    }
}

// 4 vectors in packets of 8 values: X [4][2048], XS [4][256]
static __device__ __forceinline__ void df_take(const df_args & A, uint32_t area, uint32_t tok, VM_L uint8_t * X, VM_L float * XS) {
    df_gather<1024>(A, tok, [&](int, int c) Q4_INL { return area + (uint32_t) c*16; }, [&](int, int c, vm_u4 v) Q4_INL {
        ((VM_L v2_u2 *) X)[c] = (v2_u2) { v.x, v.y };
        XS[c] = __uint_as_float(v.z);
    });
}
static __device__ __forceinline__ float df_dot2(const q4_slot & x, float d, vm_u4 a, v2_f2 as) {
    int t0, t1;
    VM_DOT4Z(t0, x.w.x, a.x); VM_DOT4(t0, x.w.y, a.y);
    VM_DOT4Z(t1, x.w.z, a.z); VM_DOT4(t1, x.w.w, a.w);
    return ((float) t0*as.x + (float) t1*as.y)*d;
}
struct df_in { // what a lane needs of 4 vectors
    vm_u4 a[4];
    v2_f2 s[4];
};
static __device__ __forceinline__ df_in df_mine(VM_L const uint8_t * X, VM_L const float * XS, int tl) {
    df_in r;
#pragma unroll
    for (int p = 0; p < 4; p++) {
        r.a[p] = ((VM_L const vm_u4 *) (X + p*2048))[tl];
        r.s[p] = ((VM_L const v2_f2 *) (XS + p*256))[tl];
    }
    return r;
}

// chunk e of a vector that is quantized in groups of 8 chunks
static __device__ __forceinline__ uint32_t df_q32(vm_f4 v, float & d) {
    const float a = vm_max8(df_max4(v));
    d = a*(1.0f/127.0f);
    return df_pk4(v, 127.0f*__builtin_amdgcn_rcpf(a));
}
static __device__ __forceinline__ void df_quant(VM_L uint8_t * X, VM_L float * XS, int e, vm_f4 v) {
    float d;
    const uint32_t q = df_q32(v, d);
    ((VM_L uint32_t *) X)[e] = q;
    if ((e & 7) == 0) {
        XS[e >> 3] = d;
    }
}
// 8 values with their own scale
static __device__ __forceinline__ vm_u4 df_pack8(vm_f4 a, vm_f4 b, uint32_t tok) {
    const float m = fmaxf(df_max4(a), df_max4(b)), inv = 127.0f*__builtin_amdgcn_rcpf(m);
    return (vm_u4) { df_pk4(a, inv), df_pk4(b, inv), __float_as_uint(m*(1.0f/127.0f)), tok << 16 };
}

// partial sum of 256 products: P[e][8 parts][4 rows]
static __device__ __forceinline__ void df_part(VM_L float * P, int e, float y) {
    const int t = v2_tid(), qw = t >> 4;
    y = vm_sum16(y);
    if ((t & 15) == 0) {
        P[e*32 + (qw & 7)*4 + (qw >> 3)] = y;
    }
}
// sums of 4 vectors over 16 lanes: the lanes 4*p.. get the sum of y[p]
static __device__ __forceinline__ float df_fold4(const float * y) {
    float u, w, z;
    asm("s_nop 1\n\t"
        "v_add_f32_dpp %0, %3, %3 row_ror:8 row_mask:0xf bank_mask:0xf\n\t"
        "v_add_f32_dpp %1, %4, %4 row_ror:8 row_mask:0xf bank_mask:0xf\n\t"
        "v_add_f32_dpp %0, %5, %5 row_ror:8 row_mask:0xf bank_mask:0xc\n\t"
        "v_add_f32_dpp %1, %6, %6 row_ror:8 row_mask:0xf bank_mask:0xc\n\t"
        "s_nop 0\n\t"
        "v_add_f32_dpp %2, %0, %0 row_ror:12 row_mask:0xf bank_mask:0xf\n\t"
        "v_add_f32_dpp %2, %1, %1 row_ror:4 row_mask:0xf bank_mask:0xa\n\t"
        "s_nop 1\n\t"
        "v_add_f32_dpp %2, %2, %2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
        "s_nop 1\n\t"
        "v_add_f32_dpp %2, %2, %2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf"
        : "=&v"(u), "=&v"(w), "=&v"(z) : "v"(y[0]), "v"(y[1]), "v"(y[2]), "v"(y[3]));
    return z;
}
// the same for the 4 positions of a step
static __device__ __forceinline__ void df_part4(VM_L float * P, int j, const float * y, int t) {
    const float z  = df_fold4(y);
    const int   qw = t >> 4;
    if ((t & 3) == 0) {
        P[j*128 + ((t >> 2) & 3)*32 + (qw & 7)*4 + (qw >> 3)] = z;
    }
}
static __device__ __forceinline__ vm_f4 df_sum8(vm_f4 v) {
    return (vm_f4) { q4_sum8(v.x), q4_sum8(v.y), q4_sum8(v.z), q4_sum8(v.w) };
}

static __device__ __forceinline__ void df_mul4(VM_L float * P, int j, const q4_slot & x, const df_in & I, int t) {
    const float d = vm_h2f(x.d);
    float y[4];
#pragma unroll
    for (int p = 0; p < 4; p++) {
        y[p] = df_dot2(x, d, I.a[p], I.s[p]);
    }
    df_part4(P, j, y, t);
}

// takes N vectors of 2048 values, leaves them normalized in v, quantized in X with the scales XS; SS: [32][4]. keep(v) before the last barrier
template <int N, class K> static __device__ __forceinline__ void df_norm(const df_args & A, uint32_t area, uint32_t tok, int n, uint64_t norm,
                                                                         VM_L uint8_t * X, VM_L float * XS, VM_L float * SS, vm_f4 * v, K && keep) {
    const int   t = v2_tid();
    const vm_f4 w = ((const VM_G vm_f4 *) norm)[t];
    float d[N], ss[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
    for (int i = 0; i < N; i++) {
        v[i] = (vm_f4) { 0.0f, 0.0f, 0.0f, 0.0f };
    }
    df_gather<N*512>(A, tok, [&](int k, int c) Q4_INL { return k < n ? area + (uint32_t) c*16 : Q4_NONE; }, [&](int k, int, vm_u4 x) Q4_INL { v[k] = q4_unpack4(x); });
#pragma unroll
    for (int i = 0; i < N; i++) {
        ss[i] = q4_dot4(v[i], v[i]);
        v[i] *= w;
        ((VM_L uint32_t *) X)[i*512 + t] = df_q32(v[i], d[i]);
    }
    const float z = df_fold4(ss);
    if ((t & 3) == 0) {
        SS[(t >> 4)*4 + ((t >> 2) & 3)] = z;
    }
    __syncthreads();
    vm_f4 s = ((VM_L const vm_f4 *) SS)[t & 15];
    s += ((VM_L const vm_f4 *) SS)[16 + (t & 15)];
#pragma unroll
    for (int i = 0; i < N; i++) {
        const float r = rsqrtf(vm_sum16(s[i])/2048.0f + A.eps);
        v[i] *= r;
        if ((t & 7) == 0) {
            XS[i*64 + (t >> 3)] = d[i]*r;
        }
    }
    keep();
    __syncthreads();
}

// N chunks from sums of 8 parts
template <class O> static __device__ __forceinline__ void df_send(const df_args & A, VM_L const float * P, int n, O && off, uint32_t to) {
    const int t = v2_tid();
    if ((t >> 3) < n) {
        const vm_f4 v = df_sum8(((VM_L const vm_f4 *) P)[t]);
        if ((t & 7) == 0) {
            vm_st16(A.x + off(t >> 3), q4_pack4(v, to));
        }
    }
}

// 8 values of a head per lane: normalized, weighted, rotated, f16
static __device__ __forceinline__ void df_rotate(vm_f4 a, vm_f4 b, vm_f4 wa, vm_f4 wb, VM_L const vm_f4 * rt, float eps, uint32_t * o) {
    const int   l = v2_tid() & 15;
    const float r = rsqrtf(vm_sum16(q4_dot4(a, a) + q4_dot4(b, b))/128.0f + eps), g = l < 8 ? -1.0f : 1.0f;
    const vm_f4 x[2] = { a*wa*r, b*wb*r };
#pragma unroll
    for (int m = 0; m < 2; m++) {
        const vm_f4 y = v2_dpp4<0x128>(x[m])*g, c0 = rt[(l & 7)*4 + 2*m], c1 = rt[(l & 7)*4 + 2*m + 1]; // the other half of the pairs
        o[2*m]     = vm_f2h(x[m].x*c0.x + y.x*c0.y) | (vm_f2h(x[m].y*c0.z + y.y*c0.w) << 16);
        o[2*m + 1] = vm_f2h(x[m].z*c1.x + y.z*c1.y) | (vm_f2h(x[m].w*c1.z + y.w*c1.w) << 16);
    }
}

// ---------------------------------------------------------------- features of the tokens: 5 x 2048 values, fused to 2048

static __device__ __forceinline__ void df_relay(const df_args & A, uint32_t to) {
    Q4_OP("relay");
    const int t = v2_tid(), b = q4_bid(), N = A.ni*2560, c0 = N*b/DF_NB, n = N*(b + 1)/DF_NB - c0;
    if (t < n) {
        const int c = c0 + t, i = c/2560;
        const uint64_t p = i < 2 ? (i == 0 ? A.ft[0] : A.ft[1]) : (i == 2 ? A.ft[2] : A.ft[3]);
        vm_u4 v = vm_ld16(p + (uint64_t) (c - i*2560)*16);
        if (A.plain) {
            v = q4_pack4(__builtin_bit_cast(vm_f4, v), to);
        } else {
            v.w = to << 16;
        }
        vm_st16(A.x + DF_X_F + (uint32_t) c*16, v);
    }
}

template <int NI> static __device__ __forceinline__ void df_fc(const df_args & A, q4_lds L, uint32_t ti, uint32_t to) {
    Q4_OP("fc");
    const int t = v2_tid(), b = q4_bid(), c0 = df_c0(b), nc = df_c0(b + 1) - c0, ni = A.ni, fc = A.fc, tl = t & 127;
    const uint64_t w = A.w;
    VM_L uint8_t * const X  = L + DF_L_G;
    VM_L float *   const XS = (VM_L float *) (X + NI*10240), * const P = XS + NI*320;
    auto load = [&](q4_slot & s, int n) Q4_INL { s = df_step(w, n < 5*nc ? df_at(fc, n) : -1, t); };
    q4_slot s[DF_P];
#pragma unroll
    for (int p = 0; p < DF_P; p++) {
        load(s[p], p);
    }
    df_gather<NI*2560>(A, ti, [&](int k, int c) Q4_INL { return k < ni*5 ? DF_X_F + (uint32_t) c*16 : Q4_NONE; },
                              [&](int, int c, vm_u4 v) Q4_INL { df_quant(X, XS, c, q4_unpack4(v)); });
    __syncthreads();
    df_mark(A, ti, 0);
#pragma unroll
    for (int j = 0; j < 9; j++) {
        float y[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
        for (int k = 0; k < 5; k++) {
            const int n = j*5 + k;
#pragma unroll
            for (int i = 0; i < NI; i++) {
                y[i] += q4_dot(s[n % DF_P], ((VM_L const vm_u4 *) (X + i*10240 + k*2048))[tl])*XS[i*320 + k*64 + (tl >> 1)];
            }
            if (n + DF_P < 45) {
                load(s[n % DF_P], n + DF_P);
            }
        }
        if (NI == 1) {
            df_part(P, j*4, y[0]);
        } else {
            df_part4(P, j, y, t);
        }
    }
    __syncthreads();
    df_mark(A, ti, 1);
    if (((t >> 3) & 3) < NI) {
        df_send(A, P, nc*4, [&](int e) Q4_INL { return DF_X_G + (uint32_t) ((e & 3)*512 + c0 + (e >> 2))*16; }, to);
    }
    df_mark(A, ti, 2);
}

template <int NI> static __device__ __forceinline__ void df_fused(const df_args & A, q4_lds L, uint32_t ti) {
    Q4_OP("fused");
    vm_f4 v[NI];
    df_norm<NI>(A, DF_X_G, ti, A.ni, A.en, L + DF_L_G, (VM_L float *) (L + DF_L_G + 8192), (VM_L float *) (L + DF_L_W), v, [&]() Q4_INL {});
    df_mark(A, ti, 2);
}

// ---------------------------------------------------------------- norm and convolution in front of the attention and of the hidden layer
// the coefficients of a group of 16 rows: tap 0, tap 1 of the input, the same of the output

static __device__ __forceinline__ void df_conv_in(const df_args & A, q4_lds L, uint64_t norm, uint64_t base, int cp, uint32_t ti, uint32_t to) {
    Q4_OP("conv_in");
    const int  t = v2_tid(), b = q4_bid(), q0 = 256*b/DF_NB, nq = 256*(b + 1)/DF_NB - q0, g0 = df_g0(b), tl = t & 127;
    const int  p1 = (t >> 4) & 3, j1 = t >> 6, c1 = 2*(q0 + j1) + ((t >> 3) & 1);    // 16 lanes per packet, 8 per chunk
    q4_slot s[3];
#pragma unroll
    for (int k = 0; k < 3; k++) {
        s[k] = df_step(A.w, g0 + k < 128 ? cp + g0 + k : -1, t);
    }
    vm_f4 b0 = q4_any<vm_f4>(), b1 = b0;
    if (j1 < nq) {
        b0 = ((const VM_G vm_f4 *) base)[c1];
        b1 = ((const VM_G vm_f4 *) base)[512 + c1];
    }
    q4_lsync(); // other waves still read the sums of the last step
    VM_L uint8_t * const X  = L + DF_L_W;
    VM_L float *   const XS = (VM_L float *) (X + 8192), * const C = (VM_L float *) (L + DF_L_C);
    VM_L vm_f4 *   const V  = (VM_L vm_f4 *) (X + 16384);
    vm_f4 v[4];
    df_norm<4>(A, DF_X_X, ti, 4, norm, X, XS, XS + 256, v, [&]() Q4_INL {
        if (t >= 2*q0 && t < 2*(q0 + nq)) {
#pragma unroll
            for (int p = 0; p < 4; p++) {
                V[(t - 2*q0)*4 + p] = v[p];
            }
        }
    });
    df_mark(A, ti, 0);
    vm_u4 a[4];
    float as[4];
#pragma unroll
    for (int p = 0; p < 4; p++) {
        a[p]  = ((VM_L const vm_u4 *) (X + p*2048))[tl];
        as[p] = XS[p*64 + (tl >> 1)];
    }
#pragma unroll
    for (int k = 0; k < 3; k++) {
        float y[4];
#pragma unroll
        for (int p = 0; p < 4; p++) {
            y[p] = q4_dot(s[k], a[p])*as[p];
        }
        df_part4(C, k, y, t);
    }
    __syncthreads();
    df_mark(A, ti, 1);
    if (j1 < nq) {
        const v2_f2 c = *(VM_L const v2_f2 *) ((VM_L const vm_f4 *) C + (((c1 >> 2) - g0)*4 + p1)*8 + (t & 7));
        const float f0 = q4_sum8(c.x), f1 = q4_sum8(c.y);
        vm_f4 y = q4_any<vm_f4>();
        if ((t & 7) == 0) {
            VM_L const vm_f4 * const x = V + (c1 - 2*q0)*4 + p1;
            const vm_f4 y0 = x[0], y1 = p1 > 0 ? x[-1] : (vm_f4) { 0.0f, 0.0f, 0.0f, 0.0f };
            y = (f0 + b0)*y0 + (f1 + b1)*y1;
        }
        const vm_f4 z = v2_dpp4<0x128>(y);
        if ((t & 15) == 0) {
            vm_st16(A.x + DF_X_Z + (uint32_t) (p1*256 + q0 + j1)*16, df_pack8(y, z, to));
        }
    }
    df_mark(A, ti, 2);
}

struct df_base {
    vm_f4 b0, b1;
};
static __device__ __forceinline__ df_base df_conv_base(uint64_t base) { // taps of the chunk of the lane
    const int j = v2_tid() >> 5, b = q4_bid(), c0 = df_c0(b);
    df_base r = { q4_any<vm_f4>(), q4_any<vm_f4>() };
    if (j < df_c0(b + 1) - c0) {
        r.b0 = ((const VM_G vm_f4 *) base)[1024 + c0 + j];
        r.b1 = ((const VM_G vm_f4 *) base)[1536 + c0 + j];
    }
    return r;
}

// P: sums of the 8 or 9 chunks of the block and 4 positions; 8 lanes per chunk and position
static __device__ __forceinline__ void df_conv_out(const df_args & A, q4_lds L, const df_base & B, VM_L const float * P, uint64_t dump, uint32_t to) {
    Q4_OP("conv_out");
    const int t = v2_tid(), b = q4_bid(), c0 = df_c0(b), nc = df_c0(b + 1) - c0, p = (t >> 3) & 3, j = t >> 5, i = t & 7, c = c0 + j;
    if (j < nc) {
        VM_L const vm_f4 * const y = (VM_L const vm_f4 *) P + (j*4 + p)*8 + i;
        const v2_f2 f = *(VM_L const v2_f2 *) ((VM_L const float *) (L + DF_L_C) + ((((c >> 2) - df_g0(b))*4 + p)*8 + i)*4 + 2);
        const vm_f4 a0 = y[0], a1 = p > 0 ? y[-8] : (vm_f4) { 0.0f, 0.0f, 0.0f, 0.0f };
        const vm_f4 y0 = df_sum8(a0), y1 = df_sum8(a1);
        const float f0 = q4_sum8(f.x), f1 = q4_sum8(f.y);
        if (i == 0) {
            VM_L vm_f4 * const X = (VM_L vm_f4 *) (L + DF_L_XO) + j*4 + p;
            const vm_f4 x = *X + (f0 + B.b0)*y0 + (f1 + B.b1)*y1;
            vm_st16(A.x + DF_X_X + (uint32_t) (p*512 + c)*16, q4_pack4(x, to));
            *X = x;
            if (dump) {
                ((VM_G vm_f4 *) dump)[p*512 + c] = x;
            }
        }
    }
}

// ---------------------------------------------------------------- attention: every 5th step has keys or values

static __device__ __forceinline__ void df_qkv(const df_args & A, q4_lds L, int w0, uint32_t ti, uint32_t to) {
    Q4_OP("qkv");
    const int t = v2_tid(), b = q4_bid(), u0 = 640*b/DF_NB, nu = 640*(b + 1)/DF_NB - u0, v0 = u0/5, tl = t & 127, ni = A.ni;
    const uint64_t w = A.w;
    auto load = [&](q4_slot & s, int j) Q4_INL { s = df_step(w, j < nu ? df_at(w0, j) : -1, t); };
    q4_slot s[DF_P];
#pragma unroll
    for (int p = 0; p < DF_P; p++) {
        load(s[p], p);
    }
    VM_L uint8_t * const X  = L + DF_L_W, * const G = L + DF_L_G;
    VM_L float *   const XS = (VM_L float *) (X + 8192), * const GS = (VM_L float *) (G + 8192), * const P = XS + 1024, * const PI = P + 48*32;
    df_take(A, DF_X_Z, ti, X, XS);
    __syncthreads();
    df_mark(A, ti, 0);
    const df_in I = df_mine(X, XS, tl);
    df_run(s, nu, load, [&](const q4_slot & x, int j) Q4_INL {
        df_mul4(P, j, x, I, t);
        if ((u0 + j) % 5 == 4 && j < nu) {
#pragma clang loop unroll(disable)
            for (int i = 0; i < ni; i++) {
                df_part(PI, ((u0 + j)/5 - v0)*4 + i, q4_dot(x, ((VM_L const vm_u4 *) (G + i*2048))[tl])*GS[i*64 + (tl >> 1)]);
            }
        }
    });
    __syncthreads();
    df_mark(A, ti, 1);
    df_send(A, P, 4*nu, [&](int e) Q4_INL { return DF_X_Q + (uint32_t) ((e & 3)*640 + u0 + (e >> 2))*16; }, to);
    if (ni > 0) { // 2 or 3 steps
        const int e = t >> 3, r = e & 3, u = (v0 + (e >> 2))*5 + 4;
        if (e < 12 && r < ni && u < u0 + nu) {
            const vm_f4 v = df_sum8(((VM_L const vm_f4 *) PI)[t]);
            if ((t & 7) == 0) {
                vm_st16(A.x + DF_X_Q + (uint32_t) ((4 + r)*640 + u)*16, q4_pack4(v, to));
            }
        }
    }
    df_mark(A, ti, 2);
}

struct df_cell {
    vm_u4 k, v;
};

// Partial results over a part of the cells: a block has a position, 16 lanes have 2 heads and a quarter of the part.
// The scores are small enough for exp() without a reference
static __device__ __forceinline__ void df_att(const df_args & A, q4_lds L, int il, uint64_t qn, uint64_t kn, uint32_t ti, uint32_t to) {
    Q4_OP("att");
    const int  t = v2_tid(), b = q4_bid(), l = t & 15, qw = t >> 4, kh = t >> 8, sub = (t >> 6) & 3, h0 = kh*8 + (qw & 3)*2, ni = A.ni;
    const int  p = b & 3, part = b >> 2, i0 = A.nctx*part/DF_AP, n = A.nctx*(part + 1)/DF_AP - i0, first = A.first + i0 + sub;
    const int  e = part < 8 ? part : 8;           // new cell of the part: row of features, 4 + position
    const bool fresh = sub == 0 && (e < 4 ? e < ni : e < 8 && p >= e - 4);
    const uint64_t kv = A.kv + (uint64_t) il*DF_KV;
    auto load = [&](df_cell & s, int i) Q4_INL {
        const bool     ok = sub + 4*i < n;
        const auto     r  = q4_rsrc(kv, ok ? DF_KV : 0u);
        const uint32_t vo = kh*256 + l*16, so = ok ? ((first + 4*i) & (DF_RING - 1))*512 : 0;
        s.k = q4_ld16(r, vo, so);
        s.v = q4_ld16(r, DF_RING*512 + vo, so);
    };
    const vm_f4 qa = ((const VM_G vm_f4 *) qn)[2*l], qb = ((const VM_G vm_f4 *) qn)[2*l + 1];
    vm_f4 ka = q4_any<vm_f4>(), kb = ka;
    if (fresh) {
        ka = ((const VM_G vm_f4 *) kn)[2*l];
        kb = ((const VM_G vm_f4 *) kn)[2*l + 1];
    }
    df_cell s[DF_P], f;
#pragma unroll
    for (int j = 0; j < DF_P; j++) {
        load(s[j], j);
    }
    vm_f4 qv[4], fv[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        qv[j] = fv[j] = q4_any<vm_f4>();
    }
    df_gather<4096>(A, ti, [&](int k, int) Q4_INL {
        if (k < 4) {
            const int q = (h0 + (k >> 1))*32 + 2*l + (k & 1);
            return DF_X_Q + (uint32_t) (p*640 + q + (q >> 2))*16;
        }
        const int c = (k < 6 ? 0 : 64) + kh*32 + 2*l + (k & 1);
        return fresh ? DF_X_Q + (uint32_t) ((e < 4 ? 4 + e : e - 4)*640 + c*5 + 4)*16 : Q4_NONE;
    }, [&](int k, int, vm_u4 x) Q4_INL {
        if (k < 4) {
            qv[k] = q4_unpack4(x);
        } else {
            fv[k - 4] = q4_unpack4(x);
        }
    });
    VM_L const vm_f4 * const rt = (VM_L const vm_f4 *) (L + DF_L_RT);
    uint32_t q[2][4];
    df_rotate(qv[0], qv[1], qa, qb, rt + p*32, A.eps, q[0]);
    df_rotate(qv[2], qv[3], qa, qb, rt + p*32, A.eps, q[1]);
    df_mark(A, ti, 0);
    float acc[2][8], S[2] = { 0.0f, 0.0f };
#pragma unroll
    for (int j = 0; j < 8; j++) {
        acc[0][j] = acc[1][j] = 0.0f;
    }
    auto step = [&](const df_cell & x, bool on) Q4_INL {
        const uint32_t k[4] = { x.k.x, x.k.y, x.k.z, x.k.w }, v[4] = { x.v.x, x.v.y, x.v.z, x.v.w };
        float y[2];
#pragma unroll
        for (int h = 0; h < 2; h++) {
            y[h] = v2_dot2(q[h][3], k[3], v2_dot2(q[h][2], k[2], v2_dot2(q[h][1], k[1], v2_dot2(q[h][0], k[0], 0.0f))));
        }
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const float g = v2_exp(vm_sum16(y[h])*0.08838834765f); // 1/sqrt(128)
            const float m = on ? g : 0.0f;
            S[h] += m;
#pragma unroll
            for (int d = 0; d < 4; d++) {
                acc[h][2*d]     = v2_mac_lo(v[d], m, acc[h][2*d]);
                acc[h][2*d + 1] = v2_mac_hi(v[d], m, acc[h][2*d + 1]);
            }
        }
    };
    if (fresh) {
        uint32_t k[4];
        df_rotate(fv[0], fv[1], ka, kb, rt + (e < 4 ? 4 + e : e - 4)*32, A.eps, k);
        f.k = (vm_u4) { k[0], k[1], k[2], k[3] };
        f.v = (vm_u4) { vm_f2h(fv[2].x) | (vm_f2h(fv[2].y) << 16), vm_f2h(fv[2].z) | (vm_f2h(fv[2].w) << 16),
                        vm_f2h(fv[3].x) | (vm_f2h(fv[3].y) << 16), vm_f2h(fv[3].z) | (vm_f2h(fv[3].w) << 16) };
        step(f, true);
        if (e < 4 && p == 0 && (qw & 3) == 0) {
            const uint64_t d = kv + (uint64_t) (A.cell[e] & (DF_RING - 1))*512 + kh*256 + l*16;
            *(VM_G vm_u4 *) d = f.k;
            *(VM_G vm_u4 *) (d + DF_RING*512) = f.v;
        }
    }
    df_run(s, (n + 3) >> 2, load, [&](const df_cell & x, int i) Q4_INL { step(x, sub + 4*i < n); });
    VM_L vm_f4 * const Y  = (VM_L vm_f4 *) (L + DF_L_W);  // [32 groups][2 heads][32 chunks]
    VM_L v2_f2 * const SL = (VM_L v2_f2 *) (Y + 2048);
    q4_lsync(); // other waves still read the sums of the last step
#pragma unroll
    for (int h = 0; h < 2; h++) {
#pragma unroll
        for (int m = 0; m < 2; m++) {
            Y[(qw*2 + h)*32 + 2*l + m] = (vm_f4) { acc[h][4*m], acc[h][4*m + 1], acc[h][4*m + 2], acc[h][4*m + 3] };
        }
    }
    if (l == 0) {
        SL[qw] = (v2_f2) { S[0], S[1] };
    }
    __syncthreads();
    df_mark(A, ti, 1);
    const uint64_t dst = A.x + DF_X_AC + (uint64_t) (b*DF_AC)*16;
    {
        const int h = t >> 5, g = ((h >> 3)*16 + ((h & 7) >> 1))*2 + (h & 1);
        vm_f4 y = Y[g*32 + (t & 31)];
#pragma unroll
        for (int k = 1; k < 4; k++) {
            y += Y[(g + 8*k)*32 + (t & 31)];
        }
        vm_st16(dst + (uint32_t) t*16, q4_pack4(y, to));
    }
    if (t < 4) {
        const int g = (t >> 1)*16 + (t & 1)*2; // heads 4*t..
        vm_f4 y = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
        for (int k = 0; k < 4; k++) {
            y += *(VM_L const vm_f4 *) (SL + g + 4*k);
        }
        vm_st16(dst + (uint32_t) (512 + t)*16, q4_pack4(y, to));
    }
    df_mark(A, ti, 2);
}

// 8 lanes add the parts of 8 values and divide them by the sum of the weights
static __device__ __forceinline__ void df_att_sum(const df_args & A, uint32_t ti, uint32_t to) {
    Q4_OP("att_sum");
    const int t = v2_tid(), b = q4_bid(), q0 = 1024*b/DF_NB, nq = 1024*(b + 1)/DF_NB - q0, q = q0 + (t >> 3), i = t & 7;
    const int p = q >> 8, r = q & 255, h = r >> 4;
    const bool on = (t >> 3) < nq;
    q4_lsync(); // the sums of the block are still read
    vm_f4 v[2];
    v[0] = v[1] = (vm_f4) { 0.0f, 0.0f, 0.0f, 0.0f };
    float s = 0.0f;
    df_gather<3072>(A, ti, [&](int k, int) Q4_INL {
        const int m = k & 1, src = (2*i + m)*4 + p;
        return on && 2*i + m < DF_AP ? DF_X_AC + (uint32_t) (src*DF_AC + (k < 4 ? 2*r + (k >> 1) : 512 + (h >> 2)))*16 : Q4_NONE;
    }, [&](int k, int, vm_u4 x) Q4_INL {
        const vm_f4 y = q4_unpack4(x);
        if (k < 4) {
            v[k >> 1] += y;
        } else {
            s += (h & 3) == 0 ? y.x : (h & 3) == 1 ? y.y : (h & 3) == 2 ? y.z : y.w;
        }
    });
    df_mark(A, ti, 0);
    if (on) {
        const vm_f4 a = df_sum8(v[0]), c = df_sum8(v[1]);
        const float g = __builtin_amdgcn_rcpf(q4_sum8(s));
        if (i == 0) {
            vm_st16(A.x + DF_X_AT + (uint32_t) q*16, df_pack8(a*g, c*g, to));
        }
    }
    df_mark(A, ti, 2);
}

static __device__ __forceinline__ void df_att_out(const df_args & A, q4_lds L, int w0, uint64_t base, uint64_t dump, uint32_t ti, uint32_t to) {
    Q4_OP("att_out");
    const int t = v2_tid(), b = q4_bid(), c0 = df_c0(b), nc = df_c0(b + 1) - c0, tl = t & 127;
    const uint64_t w = A.w;
    const df_base  B = df_conv_base(base);
    auto load = [&](q4_slot & s, int n) Q4_INL { s = df_step(w, n < nc ? df_at(w0, n) : -1, t); };
    q4_slot s[DF_P];
#pragma unroll
    for (int j = 0; j < DF_P; j++) {
        load(s[j], j);
    }
    VM_L uint8_t * const X  = L + DF_L_W;
    VM_L float *   const XS = (VM_L float *) (X + 8192), * const P = XS + 1024;
    df_take(A, DF_X_AT, ti, X, XS);
    __syncthreads();
    df_mark(A, ti, 0);
    const df_in I = df_mine(X, XS, tl);
#pragma unroll
    for (int j = 0; j < 9; j++) {
        df_mul4(P, j, s[j % DF_P], I, t);
        if (j + DF_P < 9) {
            load(s[j % DF_P], j + DF_P);
        }
    }
    __syncthreads();
    df_mark(A, ti, 1);
    df_conv_out(A, L, B, P, dump, to);
    df_mark(A, ti, 2);
}

// ---------------------------------------------------------------- hidden layer: 6144 gated values; steps: gate, up, gate, ...

static __device__ __forceinline__ float df_silu(float x) { return x*__builtin_amdgcn_rcpf(1.0f + v2_exp(-x)); }
static __device__ __forceinline__ vm_f4 df_glu(vm_f4 g, vm_f4 u) {
    return (vm_f4) { df_silu(g.x)*u.x, df_silu(g.y)*u.y, df_silu(g.z)*u.z, df_silu(g.w)*u.w };
}

static __device__ __forceinline__ void df_gate(const df_args & A, q4_lds L, int w0, uint32_t ti, uint32_t to) {
    Q4_OP("gate");
    const int t = v2_tid(), b = q4_bid(), c0 = 768*b/DF_NB, nc = 768*(b + 1)/DF_NB - c0, tl = t & 127; // 12 or 13 groups of 8 values
    const uint64_t w = A.w;
    auto load = [&](q4_slot & s, int j) Q4_INL { s = df_step(w, j < 4*nc ? df_at(w0, j) : -1, t); };
    q4_slot s[DF_P];
#pragma unroll
    for (int p = 0; p < DF_P; p++) {
        load(s[p], p);
    }
    VM_L uint8_t * const X  = L + DF_L_W;
    VM_L float *   const XS = (VM_L float *) (X + 8192), * const P = XS + 1024;
    df_take(A, DF_X_Z, ti, X, XS);
    __syncthreads();
    df_mark(A, ti, 0);
    const df_in I = df_mine(X, XS, tl);
    df_run(s, 4*nc, load, [&](const q4_slot & x, int j) Q4_INL { df_mul4(P, j, x, I, t); });
    __syncthreads();
    df_mark(A, ti, 1);
    const int e = t >> 3, m = e >> 2, p = e & 3;
    if (m < nc) {
        VM_L const vm_f4 * const y = (VM_L const vm_f4 *) P + (4*m*4 + p)*8 + (t & 7); // gate, up, gate, up
        const vm_f4 y0 = y[0], y1 = y[32], y2 = y[64], y3 = y[96];
        const vm_f4 g0 = df_sum8(y0), u0 = df_sum8(y1), g1 = df_sum8(y2), u1 = df_sum8(y3);
        if ((t & 7) == 0) {
            vm_st16(A.x + DF_X_H + (uint32_t) (p*768 + c0 + m)*16, df_pack8(df_glu(g0, u0), df_glu(g1, u1), to));
        }
    }
    df_mark(A, ti, 2);
}

static __device__ __forceinline__ void df_down(const df_args & A, q4_lds L, int w0, uint64_t base, uint64_t dump, uint32_t ti, uint32_t to) {
    Q4_OP("down");
    const int t = v2_tid(), b = q4_bid(), c0 = df_c0(b), nc = df_c0(b + 1) - c0, tl = t & 127;
    const uint64_t w = A.w;
    const df_base  B = df_conv_base(base);
    auto load = [&](q4_slot & s, int n) Q4_INL { s = df_step(w, n < 3*nc ? df_at(w0, n) : -1, t); };
    q4_slot s[DF_PD];
#pragma unroll
    for (int p = 0; p < DF_PD; p++) {
        load(s[p], p);
    }
    q4_lsync(); // other waves still read the sums
    VM_L uint8_t * const X  = L + DF_L_W;
    VM_L float *   const XS = (VM_L float *) (X + 4*6144), * const P = XS + 4*768;
    df_gather<3072>(A, ti, [&](int, int c) Q4_INL { return DF_X_H + (uint32_t) c*16; }, [&](int, int c, vm_u4 v) Q4_INL {
        ((VM_L v2_u2 *) X)[c] = (v2_u2) { v.x, v.y };
        XS[c] = __uint_as_float(v.z);
    });
    __syncthreads();
    df_mark(A, ti, 0);
    vm_u4 a[3][4];
#pragma unroll
    for (int k = 0; k < 3; k++) {
#pragma unroll
        for (int p = 0; p < 4; p++) {
            a[k][p] = ((VM_L const vm_u4 *) (X + p*6144 + k*2048))[tl];
        }
    }
#pragma unroll
    for (int j = 0; j < 9; j++) {
        float y[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
        for (int k = 0; k < 3; k++) {
            const int n = j*3 + k;
            v2_f2 as[4];
#pragma unroll
            for (int p = 0; p < 4; p++) {
                as[p] = ((VM_L const v2_f2 *) (XS + p*768 + k*256))[tl];
            }
            const q4_slot & x = s[n % DF_PD];
            const float d = vm_h2f(x.d);
#pragma unroll
            for (int p = 0; p < 4; p++) {
                int t0, t1;
                VM_DOT4Z(t0, x.w.x, a[k][p].x); VM_DOT4(t0, x.w.y, a[k][p].y);
                VM_DOT4Z(t1, x.w.z, a[k][p].z); VM_DOT4(t1, x.w.w, a[k][p].w);
                y[p] += ((float) t0*as[p].x + (float) t1*as[p].y)*d;
            }
            if (n + DF_PD < 27) {
                load(s[n % DF_PD], n + DF_PD);
            }
        }
        df_part4(P, j, y, t);
    }
    __syncthreads();
    df_mark(A, ti, 1);
    df_conv_out(A, L, B, P, dump, to);
    df_mark(A, ti, 2);
}

// ---------------------------------------------------------------- output: gate of the word pairs and logits over the short list

static __device__ __forceinline__ void df_head(const df_args & A, q4_lds L, uint32_t ti) {
    Q4_OP("head");
    const int t = v2_tid(), b = q4_bid(), l = t & 63, W = b*8 + (t >> 6), tl = t & 127, R = A.nh, p0 = A.p0;
    const int a0 = (int) ((int64_t) R*W/(8*DF_NB)), a1 = (int) ((int64_t) R*(W + 1)/(8*DF_NB));
    const uint64_t hw = A.hw, y0 = A.y;
    q4_lsync();
    q4_slot g[2], s[DF_PH][2];
#pragma unroll
    for (int k = 0; k < 2; k++) {
        g[k] = df_step(A.w, b + DF_NB*k < 64 ? A.sh + b + DF_NB*k : -1, t);
    }
    auto load = [&](q4_slot * p, int r) Q4_INL {
        const bool     ok = r < a1;
        const auto     q  = q4_rsrc(hw, ok ? 0xFFFFFFF0u : 0u);
        const uint32_t so = (uint32_t) (ok ? (r - a0)*8*DF_NB + W : 0)*DF_ROW; // the waves take turns
        p[0].w = q4_ld16(q, l*16, so);
        p[1].w = q4_ld16(q, 1024 + l*16, so);
        const uint32_t d = (uint32_t) __builtin_amdgcn_raw_buffer_load_b32(q, 2048 + (l >> 1)*4, so, 3);
        p[0].d = d & 0xFFFF;
        p[1].d = d >> 16;
    };
#pragma unroll
    for (int p = 0; p < DF_PH; p++) {
        load(s[p], a0 + p);
    }
    VM_L uint8_t * const X  = L + DF_L_W;
    VM_L float *   const XS = (VM_L float *) (X + 8192), * const P = XS + 256;
    {
        vm_f4 v[4];
        df_norm<4>(A, DF_X_X, ti, 4, A.on, X, XS, P, v, [&]() Q4_INL {});
    }
#pragma unroll
    for (int p = 1; p < 4; p++) {
        const vm_u4 a  = ((VM_L const vm_u4 *) (X + p*2048))[tl];
        const float as = XS[p*64 + (tl >> 1)];
        df_part(P, p,     q4_dot(g[0], a)*as);
        df_part(P, 4 + p, q4_dot(g[1], a)*as);
    }
    __syncthreads();
    df_mark(A, ti, 0);
    {
        const int e = t >> 3, p = e & 3, u = b + (e >> 2)*DF_NB;
        if (e < 8 && p > 0 && u < 64) {
            const vm_f4 v = df_sum8(((VM_L const vm_f4 *) P)[t]);
            if ((t & 7) == 0) {
                vm_st16(y0 + (uint64_t) (3*R + (p - 1)*256 + 4*u)*4, __builtin_bit_cast(vm_u4, v));
            }
        }
    }
    vm_u4 x[3][2];
    float d[3][2];
#pragma unroll
    for (int p = 0; p < 3; p++) {
#pragma unroll
        for (int k = 0; k < 2; k++) {
            x[p][k] = ((VM_L const vm_u4 *) (X + (p + 1)*2048 + k*1024))[l];
            d[p][k] = XS[(p + 1)*64 + k*32 + (l >> 1)];
        }
    }
    __syncthreads();
    VM_L float * const R4 = (VM_L float *) (L + DF_L_W + 12288) + (t >> 6)*768; // [3 positions][64 rows][4 parts], every wave has its own
    for (int r = a0; r < a1; r += 4) {
        const int i = (r - a0) & 63;
        float y[3][4];
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const q4_slot * const z = s[q % DF_PH];
            const float e0 = vm_h2f(z[0].d), e1 = vm_h2f(z[1].d);
#pragma unroll
            for (int p = 0; p < 3; p++) {
                int t0, t1;
                VM_DOT4Z(t0, z[0].w.x, x[p][0].x); VM_DOT4(t0, z[0].w.y, x[p][0].y); VM_DOT4(t0, z[0].w.z, x[p][0].z); VM_DOT4(t0, z[0].w.w, x[p][0].w);
                VM_DOT4Z(t1, z[1].w.x, x[p][1].x); VM_DOT4(t1, z[1].w.y, x[p][1].y); VM_DOT4(t1, z[1].w.z, x[p][1].z); VM_DOT4(t1, z[1].w.w, x[p][1].w);
                y[p][q] = (float) t0*(e0*d[p][0]) + (float) t1*(e1*d[p][1]);
            }
            load(s[q % DF_PH], r + q + DF_PH);
        }
#pragma unroll
        for (int p = 0; p < 3; p++) {
            const float v = df_fold4(y[p]);
            if ((l & 3) == 0) {
                R4[p*256 + (i + ((l >> 2) & 3))*4 + (l >> 4)] = v;
            }
        }
        if (i == 60 || r + 4 >= a1) {
            const int k = a0 + ((r - a0) & ~63) + l, blk = (r - a0) >> 6;
#pragma unroll
            for (int p = 0; p < 3; p++) {
                if (p + 1 >= p0) {
                    const vm_f4 v = ((VM_L const vm_f4 *) (R4 + p*256))[l];
                    const float g = k < a1 && k < r + 4 ? v.x + v.y + v.z + v.w : -INFINITY;
                    const float u = vm_max16(g), m = fmaxf(fmaxf(vm_lane(u, 0), vm_lane(u, 16)), fmaxf(vm_lane(u, 32), vm_lane(u, 48)));
                    if (k < a1 && k < r + 4) {
                        asm volatile("global_store_dword %0, %1, off glc slc" :: "v"(y0 + (uint64_t) (p*R + k)*4), "v"(g) : "memory");
                    }
                    if (l == 0) { // the best of the 64 words
                        asm volatile("global_store_dword %0, %1, off glc slc" :: "v"(y0 + (uint64_t) (3*R + 768 + (p*8*DF_NB + W)*4 + blk)*4), "v"(m) : "memory");
                    }
                }
            }
        }
    }
    df_mark(A, ti, 2);
}

// ---------------------------------------------------------------- features only: keys and values of all layers

static __device__ __forceinline__ void df_fill(const df_args & A, q4_lds L, uint32_t ti) {
    Q4_OP("fill");
    const int t = v2_tid(), b = q4_bid(), l = t & 15, v0 = DF_NL*128*b/DF_NB, nv = DF_NL*128*(b + 1)/DF_NB - v0, tl = t & 127, ni = A.ni;
    const uint64_t w = A.w;
    const VM_C df_layer * const Y = (const VM_C df_layer *) (uint64_t) A.L;
    auto load = [&](q4_slot & s, int j) Q4_INL {
        const int v = v0 + j;
        const int u = (v & 127)*5 + 4, o = (u*DF_NB + DF_NB - 1)/640; // block that has the step in df_qkv()
        s = df_step(w, j < nv ? Y[v >> 7].qkv + (u - 640*o/DF_NB)*DF_NB + o : -1, t);
    };
    q4_slot s[Q4_P];
#pragma unroll
    for (int p = 0; p < Q4_P; p++) {
        load(s[p], p);
    }
    VM_L uint8_t * const G  = L + DF_L_G;
    VM_L float *   const GS = (VM_L float *) (G + 8192), * const P = (VM_L float *) (L + DF_L_W + 512);
    vm_u4 a[4];
    float as[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        a[i]  = ((VM_L const vm_u4 *) (G + i*2048))[tl];
        as[i] = GS[i*64 + (tl >> 1)];
    }
    q4_run<Q4_P>(s, nv, load, [&](const q4_slot & x, int j) Q4_INL {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            df_part(P, j*4 + i, q4_dot(x, a[i])*as[i]);
        }
    }, [&]() Q4_INL {});
    __syncthreads();
    df_mark(A, ti, 1);
    df_send(A, P, 4*nv, [&](int e) Q4_INL { return DF_X_Q + (uint32_t) ((e & 3)*640 + v0 + (e >> 2))*16; }, ti);
    const int il = b >> 3, i = (b >> 1) & 3, kh = b & 1;
    if (il < DF_NL && i < ni && t < 64) {
        vm_f4 f[4];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int c = il*128 + (k < 2 ? 0 : 64) + kh*32 + 2*l + (k & 1);
            f[k] = q4_unpack4(v2_wait(A.x + DF_X_Q + (uint32_t) (i*640 + c)*16, ti & 0xFFFF, true, A.abort));
        }
        const uint64_t kn = Y[il].kn;
        uint32_t k[4];
        df_rotate(f[0], f[1], ((const VM_G vm_f4 *) kn)[2*l], ((const VM_G vm_f4 *) kn)[2*l + 1], (VM_L const vm_f4 *) (L + DF_L_RT) + (4 + i)*32, A.eps, k);
        if (t < 16) {
            const uint64_t d = A.kv + (uint64_t) il*DF_KV + (uint64_t) (A.cell[i] & (DF_RING - 1))*512 + kh*256 + l*16;
            *(VM_G vm_u4 *) d = (vm_u4) { k[0], k[1], k[2], k[3] };
            *(VM_G vm_u4 *) (d + DF_RING*512) = (vm_u4) { vm_f2h(f[2].x) | (vm_f2h(f[2].y) << 16), vm_f2h(f[2].z) | (vm_f2h(f[2].w) << 16),
                                                          vm_f2h(f[3].x) | (vm_f2h(f[3].y) << 16), vm_f2h(f[3].z) | (vm_f2h(f[3].w) << 16) };
        }
    }
    df_mark(A, ti, 2);
}

// ---------------------------------------------------------------- program

static __global__ void __launch_bounds__(DF_NT, 1) __attribute__((amdgpu_num_vgpr(128))) df_main(const df_args A) {
    __shared__ __align__(16) uint8_t lds[DF_LDS];
    __builtin_amdgcn_s_dcache_inv();
    __builtin_amdgcn_buffer_wbinvl1();
    const q4_lds L = (q4_lds) lds;
    const VM_C df_layer * const Y = (const VM_C df_layer *) (uint64_t) A.L;
    const uint32_t T0 = A.tok0, T1 = T0 + 4;
    df_mark(A, T0, 3);
    {
        const int t = v2_tid(), b = q4_bid(), r = t >> 6, i = r & 3, c0 = df_c0(b), nc = df_c0(b + 1) - c0;
        const int ip = i < 2 ? (i == 0 ? A.ipos[0] : A.ipos[1]) : (i == 2 ? A.ipos[2] : A.ipos[3]);
        const float th = (float) (r < 4 ? A.pos + r : ip)*powf(A.theta, (float) (t & 63)/-64.0f);
        ((VM_L v2_f2 *) (L + DF_L_RT))[t] = (v2_f2) { cosf(th), sinf(th) };
        if (A.nb && t < nc*4) {
            const int   c = c0 + (t >> 2), p = t & 3;
            const vm_f4 x = __builtin_bit_cast(vm_f4, vm_ld16((p == 0 ? A.emb : A.mask) + c*16));
            ((VM_L vm_f4 *) (L + DF_L_XO))[t] = x;
            vm_st16(A.x + DF_X_X + (uint32_t) (p*512 + c)*16, q4_pack4(x, T1));
        }
    }
    if (A.ni) {
        df_relay(A, T0);
        if (A.ni == 1) {
            df_fc<1>(A, L, T0, T0 + 1);
        } else {
            df_fc<4>(A, L, T0, T0 + 1);
        }
        df_fused<4>(A, L, T0 + 1);
    }
    __syncthreads();
    if (A.nb) {
        for (int il = 0; il < DF_NL; il++) {
            const VM_C df_layer & y = Y[il];
            const uint32_t T = T1 + 8*il;
            const uint64_t dump = A.dump ? A.dump + (uint64_t) il*65536 : 0;
            df_conv_in(A, L, y.an, y.acb, y.acp, T, T + 1);
            df_qkv(A, L, y.qkv, T + 1, T + 2);
            df_att(A, L, il, y.qn, y.kn, T + 2, T + 3);
            df_att_sum(A, T + 3, T + 4);
            df_att_out(A, L, y.o, y.acb, dump, T + 4, T + 5);
            df_conv_in(A, L, y.fn, y.fcb, y.fcp, T + 5, T + 6);
            df_gate(A, L, y.gu, T + 6, T + 7);
            df_down(A, L, y.dn, y.fcb, dump ? dump + 32768 : 0, T + 7, T + 8);
        }
        df_head(A, L, T1 + 8*DF_NL);
    } else {
        df_fill(A, L, T0 + 2);
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    if (threadIdx.x < 64 && vm_s_add(vm_sptr(A.fin), 1) + 1 == A.fin_last && threadIdx.x == 0) {
        *(VM_G volatile uint32_t *) A.done = A.run;
    }
}
