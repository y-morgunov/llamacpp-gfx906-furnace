#pragma once
// Kernels of deepseek41 for prompts on four cards. A card owns 1280 of the 5120 dimensions for all tokens: that part of the streams and of the sums.
// What the matrices need of the others comes as slices, one from each card, in memory of this card
#define GCN_VM_HELPERS
#include "gcn-vm5-kernel.cuh"
#include "gcn-cards.cuh"
#include "gcn-q8.cuh"
#include "gcn-ds1.cuh"

#define DB_E    5120
#define DB_OWN  (DB_E/DS_CARDS)
#define DB_XB   (DB_OWN + DB_OWN/32*4)     // bytes of a token in a slice of the input: int8, scales of 32 values
#define DB_SB   (DB_OWN*2 + DB_OWN/32*4)   // in a slice of the sums: int16
#define DB_M    32                         // numbers of a token in the partial sums and in the weights of the streams
#define DB_R    448                        // reduced query (320) and key (128) of a card
#define DB_FN   static __device__ __forceinline__
#define DB_INL  __attribute__((always_inline))

#ifdef GCN
typedef int db_i8 __attribute__((ext_vector_type(8), aligned(4)));
DB_FN float db_sum64(float x) {
    x = vm_sum16(x);
    return __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(x), 0)) + __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(x), 16)) +
           __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(x), 32)) + __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(x), 48));
}
DB_FN float db_dot(tier_f4 a, tier_f4 b) { return a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w; }
DB_FN float db_sigm(float x) { return 1.0f/(1.0f + expf(-x)); }
DB_FN float db_h2f(uint32_t h) { const uint16_t u = (uint16_t) h; return __half2float(*(const __half *) &u); }
DB_FN uint32_t db_f2h(float x) { const __half h = __float2half(x); return *(const uint16_t *) &h; }
DB_FN uint32_t db_half2(float x, float y) {
    uint32_t u;
    asm("v_fma_mixlo_f16 %0, %1, 1.0, 0\nv_fma_mixhi_f16 %0, %2, 1.0, 0" : "=&v"(u) : "v"(x), "v"(y));
    return u;
}
DB_FN int db_wave() { return __builtin_amdgcn_readfirstlane(blockIdx.x*4 + (threadIdx.x >> 6)); }
#endif

struct db_post_args {
    const float * y;   // [T][1280] output of the half layer
    float *       H;   // [T][4][1280] streams
    const float * M;   // [T][32] weights of the streams: input [4], output [4], from stream to stream [4][4]; 1/rms of the input
    const float * nw;  // [1280] norm weights
    char *        x;   // next input: int8 [T][1280], scales [T][40], without 1/rms
    float *       ps;  // [T][5][2] square sums of the input and of the streams
    int32_t       T;
};
// POST: the streams take the output, NEXT: the next input from them. A lane has 4 dimensions
template <bool POST, bool NEXT> static __global__ void __launch_bounds__(256) db_post(const db_post_args a) {
#ifdef GCN
    const uint32_t lane = threadIdx.x & 63, U = a.T*5;
    for (uint32_t u = db_wave(); u < U; u += gridDim.x*4) {
        const uint32_t t = u/5, c = u - t*5;
        const moe_sptr m = (moe_sptr) (uintptr_t) (a.M + (size_t) t*DB_M);
        const moe_i4   m0 = moe_sload<moe_i4>(m), m1 = moe_sload<moe_i4>(m + 16);
        const moe_i16  m2 = moe_sload<moe_i16>(m + 32);
        tier_f4 * const h = (tier_f4 *) (a.H + (size_t) t*DB_E + c*256) + lane;
        tier_f4 v[4], g[4];
#pragma unroll
        for (int s = 0; s < 4; s++) {
            v[s] = h[s*(DB_OWN/4)];
        }
        if (POST) {
            const tier_f4 y = ((const tier_f4 *) (a.y + (size_t) t*DB_OWN + c*256))[lane];
#pragma unroll
            for (int d = 0; d < 4; d++) {
                g[d] = y*__int_as_float(m1[d]);
#pragma unroll
                for (int s = 0; s < 4; s++) {
                    g[d] += v[s]*__int_as_float(m2[s*4 + d]);
                }
            }
#pragma unroll
            for (int d = 0; d < 4; d++) {
                h[d*(DB_OWN/4)] = g[d];
            }
        } else {
#pragma unroll
            for (int d = 0; d < 4; d++) {
                g[d] = v[d];
            }
        }
        if (NEXT) {
            tier_f4 x = { 0.0f, 0.0f, 0.0f, 0.0f };
            float   hh = 0.0f;
#pragma unroll
            for (int s = 0; s < 4; s++) {
                x  += g[s]*__int_as_float(m0[s]);
                hh += db_dot(g[s], g[s]);
            }
            const float xx = db_sum64(db_dot(x, x));
            hh = db_sum64(hh);
            x *= ((const tier_f4 *) (a.nw + c*256))[lane];
            float am = fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w)));
            am = fmaxf(am, vm_dppf<0xB1>(am));
            am = fmaxf(am, vm_dppf<0x4E>(am));
            am = fmaxf(am, vm_dppf<0x141>(am)); // 8 lanes backwards: the other half of 8
            const float d = am/127.0f, i = am == 0.0f ? 0.0f : 1.0f/d;
            const int q0 = (int) roundf(x.x*i), q1 = (int) roundf(x.y*i), q2 = (int) roundf(x.z*i), q3 = (int) roundf(x.w*i);
            ((uint32_t *) (a.x + (size_t) t*DB_OWN + c*256))[lane] = (q0 & 255) | ((q1 & 255) << 8) | ((q2 & 255) << 16) | ((uint32_t) q3 << 24);
            if ((lane & 7) == 0) {
                ((float *) (a.x + (size_t) a.T*DB_OWN))[t*40 + c*8 + (lane >> 3)] = d;
            }
            if (lane < 2) {
                a.ps[(size_t) t*10 + c*2 + lane] = lane == 0 ? xx : hh;
            }
        }
    }
#endif
}

struct db_mix_args {
    const float * H;
    const char *  w;  // [60 blocks][24 rows][4 streams][24], see ds_layer; nullptr: only the square sums
    const float * ps;
    float *       P;  // [T][32] parts of this card: 24 rows, square sums of the input and of the streams
    int32_t       T;
};
// a lane is a token, a wave has a quarter of the dimensions
static __global__ void __launch_bounds__(256) db_mix(const db_mix_args a) {
#ifdef GCN
    __shared__ float S[4][24][64];
    const uint32_t lane = threadIdx.x & 63, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), N = (a.T + 63)/64;
    for (uint32_t u = blockIdx.x; u < N; u += gridDim.x) {
        const uint32_t t0 = u*64 + lane;
        const bool     on = t0 < (uint32_t) a.T;
        const uint32_t t  = on ? t0 : 0;
        if (a.w) {
            float acc[24];
#pragma unroll
            for (int r = 0; r < 24; r++) {
                acc[r] = 0.0f;
            }
            const moe_gptr h = (moe_gptr) (uintptr_t) (a.H + (size_t) t*DB_E);
            tier_f4 v[6], n[6];
            auto load = [&](tier_f4 (&x)[6], int i) DB_INL { // block and stream i
                const int k = wave*60 + (i < 60 ? i : 0), b = k >> 2, s = k & 3, u0 = 320*b/60;
#pragma unroll
                for (int j = 0; j < 6; j++) {
                    x[j] = moe_gload<tier_f4>(h + (size_t) (uint32_t) (s*(DB_OWN*4) + (u0 + j)*16));
                }
            };
            moe_sptr w = (moe_sptr) (uintptr_t) (a.w + (size_t) (wave*15*9216));
            moe_i16  p0 = moe_sload_now<moe_i16>(w);
            db_i8    p1 = moe_sload_now<db_i8>(w + 64);
            load(v, 0);
#pragma clang loop unroll(disable)
            for (int i = 0; i < 60; i++) {
                load(n, i + 1);
#pragma unroll
                for (int r = 0; r < 24; r++) {
                    // the weights of the next row, then of the next stream or block
                    const uint32_t o = r < 23 ? (r + 1)*384 : (uint32_t) ((i & 3) == 3 ? 9216 - 3*96 : 96);
                    const moe_i16 q0 = moe_sload_now<moe_i16>(w + (size_t) o);
                    const db_i8   q1 = moe_sload_now<db_i8>(w + (size_t) (o + 64));
                    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                    for (int j = 0; j < 24; j++) {
                        acc[r] = fmaf(__int_as_float(j < 16 ? p0[j & 15] : p1[j & 7]), v[j >> 2][j & 3], acc[r]);
                    }
                    asm volatile("" : "+v"(acc[r]));
                    p0 = q0;
                    p1 = q1;
                }
                w += (size_t) ((i & 3) == 3 ? 9216 - 3*96 : 96);
#pragma unroll
                for (int j = 0; j < 6; j++) {
                    v[j] = n[j];
                }
            }
#pragma unroll
            for (int r = 0; r < 24; r++) {
                S[wave][r][lane] = acc[r];
            }
        }
        __syncthreads();
        if (on) {
            float * p = a.P + (size_t) t*DB_M;
#pragma unroll
            for (int j = 0; j < 6; j++) {
                const int r = wave*6 + j;
                p[r] = a.w ? S[0][r][lane] + S[1][r][lane] + S[2][r][lane] + S[3][r][lane] : 0.0f;
            }
            if (wave == 0) {
                const float * s = a.ps + (size_t) t*10;
                p[24] = s[0] + s[2] + s[4] + s[6] + s[8];
                p[25] = s[1] + s[3] + s[5] + s[7] + s[9];
            }
        }
        __syncthreads();
    }
#endif
}

struct db_mixes_args {
    const float * P[DS_CARDS];
    float *       M;
    float         sc[3], base[24];
    int32_t       T;
};
static __global__ void __launch_bounds__(256) db_mixes(const db_mixes_args a) {
    for (int t = blockIdx.x*blockDim.x + threadIdx.x; t < a.T; t += gridDim.x*blockDim.x) {
        float s[26];
#pragma unroll
        for (int j = 0; j < 26; j++) {
            s[j] = a.P[0][(size_t) t*DB_M + j] + a.P[1][(size_t) t*DB_M + j] + a.P[2][(size_t) t*DB_M + j] + a.P[3][(size_t) t*DB_M + j];
        }
        const float inv = 1.0f/sqrtf(s[25]*(1.0f/20480.0f) + DS_EPS);
        float * m = a.M + (size_t) t*DB_M;
        m[24] = 1.0f/sqrtf(s[24]*(1.0f/5120.0f) + DS_EPS);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const float v = 1.0f/(1.0f + expf(-(s[j]*inv*a.sc[j >> 2] + a.base[j])));
            m[j] = j < 4 ? v + DS_HC_EPS : 2.0f*v;
        }
        float x[16];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float mx = -INFINITY, sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                x[i*4 + j] = s[8 + i*4 + j]*inv*a.sc[2] + a.base[8 + i*4 + j];
                mx = fmaxf(mx, x[i*4 + j]);
            }
#pragma unroll
            for (int j = 0; j < 4; j++) {
                x[i*4 + j] = expf(x[i*4 + j] - mx);
                sum += x[i*4 + j];
            }
#pragma unroll
            for (int j = 0; j < 4; j++) {
                x[i*4 + j] = x[i*4 + j]/sum + DS_HC_EPS;
            }
        }
        for (int it = 0; it < DS_SINK; it++) {
            if (it > 0) {
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const float r = 1.0f/(x[i*4] + x[i*4 + 1] + x[i*4 + 2] + x[i*4 + 3] + DS_HC_EPS);
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        x[i*4 + j] *= r;
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float r = 1.0f/(x[j] + x[4 + j] + x[8 + j] + x[12 + j] + DS_HC_EPS);
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    x[i*4 + j] *= r;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 16; j++) {
            m[8 + j] = x[j];
        }
    }
}

// slices of the input to rows of all dimensions with pairs of fp16 scales, times 1/rms
static __global__ void __launch_bounds__(256) db_rows(const char * const x0, const char * const x1, const char * const x2, const char * const x3, const float * __restrict__ M,
        char * __restrict__ q, uint32_t * __restrict__ qs, const int T) {
#ifdef GCN
    const uint32_t lane = threadIdx.x & 63, U = T*5;
    for (uint32_t u = db_wave(); u < U; u += gridDim.x*4) {
        const uint32_t t = u/5, c = u - t*5, i = c*64 + lane, k = i/80;
        auto slice = [&](uint32_t k) DB_INL { return k == 0 ? x0 : k == 1 ? x1 : k == 2 ? x2 : x3; };
        ((tier_i4 *) (q + (size_t) t*DB_E))[i] = ((const tier_i4 *) (slice(k) + (size_t) t*DB_OWN))[i - k*80];
        if (i < 80) {
            const uint32_t j = i/20;
            const float    r = M[(size_t) t*DB_M + 24], * d = (const float *) (slice(j) + (size_t) T*DB_OWN) + t*40 + (i - j*20)*2;
            qs[(size_t) t*80 + i] = db_half2(d[0]*r, d[1]*r);
        }
    }
#endif
}

// rows [T][K] with pairs of scales to the format of gq_gemm; ids: only these tokens
template <bool IDS> static __global__ void __launch_bounds__(256) db_gq(const char * __restrict__ q, const uint32_t * __restrict__ qs, const int32_t * __restrict__ ids, char * __restrict__ x,
        const int T, const int XK) {
#ifdef GCN
    const uint32_t lane = threadIdx.x & 63, tok = (lane >> 2) & 7, c = lane & 3, U = (T + 7)/8*XK/2;
    for (uint32_t u = db_wave()*4; u < U; u += gridDim.x*16) {
        tier_i4  w[4];
        uint32_t d[4], s[4], k[4];
        const tier_i4 zero = {};
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const uint32_t v = min(u + i, U - 1)*2 + (lane >> 5);
            s[i] = v/XK;
            k[i] = v - s[i]*XK;
            const uint32_t t = s[i]*8 + tok;
            const bool     on = t < (uint32_t) T;
            const uint32_t r = IDS ? (uint32_t) ids[on ? t : 0] : t;
            w[i] = on ? ((const tier_i4 *) (q + (size_t) r*XK*64 + k[i]*64))[c] : zero;
            d[i] = on ? qs[(size_t) r*XK + k[i]] : 0;
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            char * o = x + ((size_t) s[i]*XK + k[i])*576;
            ((tier_i4 *) (o + (c >> 1)*256 + tok*32))[c & 1] = w[i];
            if (c == 0) {
                ((uint16_t *) (o + 512))[tok] = (uint16_t) d[i];
                ((uint16_t *) (o + 528))[tok] = (uint16_t) (d[i] >> 16);
            }
        }
    }
#endif
}

// Q8_0 blocks [T][K/32] to rows with pairs of scales
static __global__ void __launch_bounds__(256) db_blocks(const char * __restrict__ b, char * __restrict__ q, uint32_t * __restrict__ qs, const int T, const int XK) {
#ifdef GCN
    for (int64_t i = blockIdx.x*blockDim.x + threadIdx.x; i < (int64_t) T*XK*2; i += gridDim.x*blockDim.x) {
        const char * s = b + i*34;
        uint32_t v[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            v[j] = (uint32_t) ((const uint16_t *) s)[1 + 2*j] | ((uint32_t) ((const uint16_t *) s)[2 + 2*j] << 16);
        }
#pragma unroll
        for (int j = 0; j < 2; j++) {
            ((tier_i4 *) (q + i*32))[j] = (tier_i4) { (int) v[j*4], (int) v[j*4 + 1], (int) v[j*4 + 2], (int) v[j*4 + 3] };
        }
        ((uint16_t *) qs)[i] = *(const uint16_t *) s;
    }
#endif
}

// embeddings of the own dimensions, Q8_0 blocks [T][40], to the four streams
static __global__ void __launch_bounds__(256) db_start(const char * __restrict__ b, float * __restrict__ H, float * __restrict__ M, const int T) {
#ifdef GCN
    for (int64_t i = blockIdx.x*blockDim.x + threadIdx.x; i < (int64_t) T*40; i += gridDim.x*blockDim.x) {
        const int    t = i/40, k = i - (int64_t) t*40;
        const char * s = b + i*34;
        const float  d = db_h2f(*(const uint16_t *) s);
#pragma unroll
        for (int j = 0; j < 32; j += 4) {
            const uint32_t v = (uint32_t) *(const uint16_t *) (s + 2 + j) | ((uint32_t) *(const uint16_t *) (s + 4 + j) << 16);
            const tier_f4  x = (tier_f4) { (float) (int8_t) (v & 255), (float) (int8_t) ((v >> 8) & 255), (float) (int8_t) ((v >> 16) & 255), (float) (int8_t) (v >> 24) }*d;
#pragma unroll
            for (int h = 0; h < 4; h++) {
                *(tier_f4 *) (H + (size_t) t*DB_E + h*DB_OWN + k*32 + j) = x;
            }
        }
        if (k < 4) {
            M[(size_t) t*DB_M + k] = k == 0 ? 1.0f : 0.0f;
        }
    }
#endif
}

// the same for floats [T][DB_OWN]
static __global__ void __launch_bounds__(256) db_start_vec(const float * __restrict__ x, float * __restrict__ H, float * __restrict__ M, const int T) {
#ifdef GCN
    for (int64_t i = blockIdx.x*blockDim.x + threadIdx.x; i < (int64_t) T*DB_OWN; i += gridDim.x*blockDim.x) {
        const int   t = i/DB_OWN, k = i - (int64_t) t*DB_OWN;
        const float v = x[i];
#pragma unroll
        for (int h = 0; h < 4; h++) {
            H[(size_t) t*DB_E + h*DB_OWN + k] = v;
        }
        if (k < 4) {
            M[(size_t) t*DB_M + k] = k == 0 ? 1.0f : 0.0f;
        }
    }
#endif
}

#ifdef GCN
// two fp16 numbers from bytes 2h, 2h + 1
template <int h> DB_FN uint32_t db_b2h(uint32_t x) {
    uint32_t r;
    if constexpr (h == 0) {
        asm("v_cvt_f16_i16_sdwa %0, sext(%1) dst_sel:WORD_0 dst_unused:UNUSED_PAD src0_sel:BYTE_0\n\t"
            "v_cvt_f16_i16_sdwa %0, sext(%1) dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_1" : "=&v"(r) : "v"(x));
    } else {
        asm("v_cvt_f16_i16_sdwa %0, sext(%1) dst_sel:WORD_0 dst_unused:UNUSED_PAD src0_sel:BYTE_2\n\t"
            "v_cvt_f16_i16_sdwa %0, sext(%1) dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_3" : "=&v"(r) : "v"(x));
    }
    return r;
}
DB_FN float db_dot2(int w, uint32_t x, float acc) {
    asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(acc) : "s"(w), "v"(x));
    return acc;
}
#endif
#define DB_DR 6
// R rows of fp16 weights [5120] times all tokens. A lane is a token, a wave has 6 rows
static __global__ void __launch_bounds__(256) db_dot16(const char * __restrict__ w, const char * __restrict__ q, const uint32_t * __restrict__ qs, float * __restrict__ y, const int R, const int T) {
#ifdef GCN
    const uint32_t lane = threadIdx.x & 63, G = (R + DB_DR - 1)/DB_DR, N = (T + 63)/64*G;
    for (uint32_t u = db_wave(); u < N; u += gridDim.x*4) {
        const uint32_t g = u/G, r0 = (u - g*G)*DB_DR, t0 = g*64 + lane;
        const bool     on = t0 < (uint32_t) T;
        const uint32_t t  = on ? t0 : 0;
        const moe_gptr x = (moe_gptr) (uintptr_t) (q + (size_t) t*DB_E);
        const moe_gptr d = (moe_gptr) (uintptr_t) (qs + (size_t) t*80);
        float acc[DB_DR];
#pragma unroll
        for (int r = 0; r < DB_DR; r++) {
            acc[r] = 0.0f;
        }
        tier_i4  v[4];
        uint32_t s;
        auto load = [&](int c0) DB_INL {
            const int c = c0 < 80 ? c0 : 0;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                v[i] = moe_gload<tier_i4>(x + (size_t) (uint32_t) (c*64 + i*16));
            }
            s = moe_gload<uint32_t>(d + (size_t) (uint32_t) (c*4));
        };
        load(0);
#pragma clang loop unroll(disable)
        for (int c = 0; c < 80; c++) {
            tier_i4 a[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                a[i] = v[i];
            }
            const uint32_t e = s;
            load(c + 1);
#pragma unroll
            for (int h = 0; h < 2; h++) {
                float p[DB_DR];
#pragma unroll
                for (int r = 0; r < DB_DR; r++) {
                    p[r] = 0.0f;
                }
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    uint32_t f[8];
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const uint32_t b = a[h*2 + i][j];
                        f[j*2]     = db_b2h<0>(b);
                        f[j*2 + 1] = db_b2h<1>(b);
                    }
#pragma unroll
                    for (int r = 0; r < DB_DR; r++) {
                        const uint32_t row = r0 + r < (uint32_t) R ? r0 + r : 0;
                        const db_i8 k = moe_sload<db_i8>((moe_sptr) (uintptr_t) (w + (size_t) (row*(DB_E*2) + (uint32_t) (c*128 + h*64 + i*32))));
#pragma unroll
                        for (int j = 0; j < 8; j++) {
                            p[r] = db_dot2(k[j], f[j], p[r]);
                        }
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
                const float m = db_h2f(h ? e >> 16 : e & 0xFFFF);
#pragma unroll
                for (int r = 0; r < DB_DR; r++) {
                    acc[r] = fmaf(p[r], m, acc[r]);
                }
            }
        }
        if (on) {
#pragma unroll
            for (int r = 0; r < DB_DR; r++) {
                if (r0 + r < (uint32_t) R) {
                    y[(size_t) t*R + r0 + r] = acc[r];
                }
            }
        }
    }
#endif
}

static __global__ void __launch_bounds__(256) db_half(const float * __restrict__ src, char * __restrict__ dst, const int64_t n) {
#ifdef GCN
    for (int64_t i = blockIdx.x*blockDim.x + threadIdx.x; i < n/8; i += gridDim.x*blockDim.x) {
        const tier_f4 a = ((const tier_f4 *) src)[i*2], b = ((const tier_f4 *) src)[i*2 + 1];
        ((tier_i4 *) dst)[i] = (tier_i4) { (int) db_half2(a.x, a.y), (int) db_half2(a.z, a.w), (int) db_half2(b.x, b.y), (int) db_half2(b.z, b.w) };
    }
#endif
}

// the 127 rows in front of the batch, from the ring of the last 128
static __global__ void __launch_bounds__(256) db_window(const char * __restrict__ ring, char * __restrict__ win, const int pos) {
#ifdef GCN
    const uint32_t lane = threadIdx.x & 63;
    for (int j = db_wave(); j < DA_WIN - 1; j += gridDim.x*4) {
        ((tier_i4 *) (win + (size_t) j*1024))[lane] = ((const tier_i4 *) (ring + (size_t) ((pos - (DA_WIN - 1) + j) & (DA_WIN - 1))*1024))[lane];
    }
#endif
}

struct db_qk_args {
    const char *    r[DS_CARDS]; // fp16 [T][448]
    const float *   qn, * kn;
    const float *   cs;          // [T][32][2]
    float *         qr;          // [T][1280]
    char *          win, * ring; // rows of the tokens; the last 128 by position
    char *          home;        // window cache of llama.cpp or nullptr
    const int32_t * cells;       // [T] rows there
    int32_t         T, pos;
};
// reduced query and key: norm, rope. A group has a token
static __global__ void __launch_bounds__(256) db_qk(const db_qk_args a) {
#ifdef GCN
    __shared__ float S[8];
    const int i = threadIdx.x;
    for (int t = blockIdx.x; t < a.T; t += gridDim.x) {
        float v[5], k[2];
        float q2 = 0.0f, k2 = 0.0f;
#pragma unroll
        for (int j = 0; j < 5; j++) {
            const int d = i + 256*j, c = d/320;
            v[j] = db_h2f(((const uint16_t *) a.r[c])[(size_t) t*DB_R + d - c*320]);
            q2  += v[j]*v[j];
        }
        {
            const int d = i*2, c = d >> 7;
            const uint32_t h = *(const uint32_t *) (a.r[c] + ((size_t) t*DB_R + 320 + d - c*128)*2);
            k[0] = db_h2f(h & 0xFFFF);
            k[1] = db_h2f(h >> 16);
            k2   = k[0]*k[0] + k[1]*k[1];
        }
        q2 = db_sum64(q2);
        k2 = db_sum64(k2);
        if ((i & 63) == 0) {
            S[i >> 6]       = q2;
            S[4 + (i >> 6)] = k2;
        }
        __syncthreads();
        const float qi = 1.0f/sqrtf((S[0] + S[1] + S[2] + S[3])*(1.0f/1280.0f) + DS_EPS), ki = 1.0f/sqrtf((S[4] + S[5] + S[6] + S[7])*(1.0f/512.0f) + DS_EPS);
#pragma unroll
        for (int j = 0; j < 5; j++) {
            a.qr[(size_t) t*1280 + i + 256*j] = v[j]*a.qn[i + 256*j]*qi;
        }
        float x = k[0]*a.kn[i*2]*ki, y = k[1]*a.kn[i*2 + 1]*ki;
        if (i >= 224) {
            const float c = a.cs[(size_t) t*64 + (i - 224)*2], s = a.cs[(size_t) t*64 + (i - 224)*2 + 1], z = x*c - y*s;
            y = x*s + y*c;
            x = z;
        }
        const uint32_t h = db_half2(x, y);
        ((uint32_t *) (a.win + (size_t) t*1024))[i] = h;
        if (t >= a.T - DA_WIN) {
            ((uint32_t *) (a.ring + (size_t) ((a.pos + t) & (DA_WIN - 1))*1024))[i] = h;
        }
        if (a.home) {
            ((uint32_t *) (a.home + (size_t) a.cells[t]*1024))[i] = h;
        }
        __syncthreads();
    }
#endif
}

struct db_pair_args {
    const float * v;     // [T][nc]: values [128] of the own rows, with a ratio of 2 their scores too
    const float * state; // values and scores [2][512] of the token in front, if it is the first one of a pair
    float *       o;     // [n][128], then values and scores of token last
    int32_t       T, nc, ratio, first, n, pos, k, last; // rows first .. first + n
};
static __global__ void __launch_bounds__(256) db_pair(const db_pair_args a) {
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < a.n*128 + 256; i += gridDim.x*blockDim.x) {
        const int g = i >> 7, c = i & 127;
        if (g >= a.n) {
            const int s = g - a.n;
            a.o[i] = s*128 < a.nc && a.last >= 0 ? a.v[(size_t) a.last*a.nc + s*128 + c] : 0.0f;
            continue;
        }
        const int t = (a.first + g)*a.ratio + a.ratio - 1 - a.pos;
        float     x = a.v[(size_t) t*a.nc + c];
        if (a.ratio == 2) {
            const float v0 = t > 0 ? a.v[(size_t) (t - 1)*a.nc + c]       : a.state[a.k*128 + c];
            const float s0 = t > 0 ? a.v[(size_t) (t - 1)*a.nc + 128 + c] : a.state[512 + a.k*128 + c];
            const float w  = 1.0f/(1.0f + expf(s0 - a.v[(size_t) t*a.nc + 128 + c]));
            x = v0*(1.0f - w) + x*w;
        }
        a.o[i] = x;
    }
}

struct db_row_args {
    const float * o[DS_CARDS]; // see db_pair_args
    const float * cn, * ikn;
    const char *  ik;          // fp16 [128][512]
    const float * cs;          // [n][32][2] of the first tokens of the rows
    char *        rows, * home; // new rows; those of llama.cpp or nullptr
    float *       state, * hv, * hs; // state on the card, [512] rows of llama.cpp or nullptr
    int32_t       n;
};
// compressed rows with their index keys. A group has a row
static __global__ void __launch_bounds__(256) db_row(const db_row_args a) {
#ifdef GCN
    __shared__ float C[512], K[128], S[4];
    const int i = threadIdx.x;
    for (int g = blockIdx.x; g < a.n; g += gridDim.x) {
        float x[2], s = 0.0f;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const int d = i*2 + j;
            x[j] = a.o[d >> 7][(size_t) g*128 + (d & 127)];
            s   += x[j]*x[j];
        }
        s = db_sum64(s);
        if ((i & 63) == 0) {
            S[i >> 6] = s;
        }
        __syncthreads();
        s = 1.0f/sqrtf((S[0] + S[1] + S[2] + S[3])*(1.0f/512.0f) + DS_EPS);
#pragma unroll
        for (int j = 0; j < 2; j++) {
            x[j] *= a.cn[i*2 + j]*s;
            C[i*2 + j] = x[j];
        }
        __syncthreads();
        // two threads share a row of the index key
        float acc = 0.0f;
        const uint32_t * w = (const uint32_t *) (a.ik + (size_t) (i >> 1)*1024 + (i & 1)*512);
        for (int j = 0; j < 128; j += 4) {
            const tier_i4 h = *(const tier_i4 *) (w + j);
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const uint32_t u = h[q];
                acc += db_h2f(u & 0xFFFF)*C[(i & 1)*256 + (j + q)*2] + db_h2f(u >> 16)*C[(i & 1)*256 + (j + q)*2 + 1];
            }
        }
        acc += vm_dppf<0xB1>(acc);
        if ((i & 1) == 0) {
            K[i >> 1] = acc;
        }
        __syncthreads();
        s = db_sum64(i < 128 ? K[i & 127]*K[i & 127] : 0.0f);
        if ((i & 63) == 0) {
            S[i >> 6] = s;
        }
        __syncthreads();
        s = 1.0f/sqrtf((S[0] + S[1])*(1.0f/128.0f) + DS_EPS);
        auto put = [&](int d, float u, float v, int rot) DB_INL { // pair d of the row
            if (rot >= 0) {
                const float c = a.cs[(size_t) g*64 + rot*2], z = a.cs[(size_t) g*64 + rot*2 + 1], y = u*c - v*z;
                v = u*z + v*c;
                u = y;
            }
            const uint32_t h = db_half2(u, v);
            ((uint32_t *) (a.rows + (size_t) g*DS_ROW))[d] = h;
            if (a.home) {
                ((uint32_t *) (a.home + (size_t) g*DS_ROW))[d] = h;
            }
        };
        put(i, x[0], x[1], i - 224);
        if (i < 64) {
            put(256 + i, K[i*2]*a.ikn[i*2]*s, K[i*2 + 1]*a.ikn[i*2 + 1]*s, i - 32);
        }
        __syncthreads();
    }
    if (a.state && blockIdx.x == 0) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int   d = i + 256*j, c = d & 511;
            const float x = a.o[c >> 7][(size_t) a.n*128 + (d >> 9)*128 + (c & 127)];
            a.state[d] = x;
            if (a.hv) {
                (d < 512 ? a.hv : a.hs)[c] = x;
            }
        }
    }
#endif
}

// the 6 best of the own 96 experts: score, probability, number. A lane is a token
static __global__ void __launch_bounds__(256) db_top(const float * __restrict__ x, const float * __restrict__ bias, float * __restrict__ o, const int T, const int first) {
#ifdef GCN
    for (int t = blockIdx.x*blockDim.x + threadIdx.x; t < T; t += gridDim.x*blockDim.x) {
        float s[DS_USED], p[DS_USED];
        int   e[DS_USED];
#pragma unroll
        for (int r = 0; r < DS_USED; r++) {
            s[r] = -INFINITY; p[r] = 0.0f; e[r] = 0;
        }
#pragma clang loop unroll(disable)
        for (int i = 0; i < 96; i += 4) {
            const tier_f4 v = *(const tier_f4 *) (x + (size_t) t*96 + i), b = *(const tier_f4 *) (bias + i);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float P = sqrtf(v[j] > 40.0f ? v[j] : logf(1.0f + expf(v[j]))), S = P + b[j];
                int   E = first + i + j;
#pragma unroll
                for (int r = 0; r < DS_USED; r++) {
                    const bool  up = S > s[r];
                    const float a = s[r], c = p[r];
                    const int   d = e[r];
                    s[r] = up ? S : a; p[r] = up ? P : c; e[r] = up ? E : d;
                    S    = up ? a : S; P    = up ? c : P; E    = up ? d : E;
                }
            }
        }
#pragma unroll
        for (int r = 0; r < DS_USED; r++) {
            ((tier_i4 *) o)[(size_t) t*DS_USED + r] = (tier_i4) { __float_as_int(s[r]), __float_as_int(p[r]), e[r], 0 };
        }
    }
#endif
}

// the 6 best of all, their weights
static __global__ void __launch_bounds__(256) db_pick(const char * const c0, const char * const c1, const char * const c2, const char * const c3, int32_t * __restrict__ ids, float * __restrict__ w, const int T) {
#ifdef GCN
    for (int t = blockIdx.x*blockDim.x + threadIdx.x; t < T; t += gridDim.x*blockDim.x) {
        float s[DS_USED], p[DS_USED];
        int   e[DS_USED];
#pragma unroll
        for (int r = 0; r < DS_USED; r++) {
            s[r] = -INFINITY; p[r] = 0.0f; e[r] = 0;
        }
#pragma unroll
        for (int k = 0; k < DS_CARDS; k++) {
            const tier_i4 * c = (const tier_i4 *) (k == 0 ? c0 : k == 1 ? c1 : k == 2 ? c2 : c3) + (size_t) t*DS_USED;
#pragma unroll
            for (int i = 0; i < DS_USED; i++) {
                const tier_i4 v = c[i];
                float S = __int_as_float(v.x), P = __int_as_float(v.y);
                int   E = v.z;
#pragma unroll
                for (int r = 0; r < DS_USED; r++) {
                    const bool  up = S > s[r];
                    const float a = s[r], b = p[r];
                    const int   d = e[r];
                    s[r] = up ? S : a; p[r] = up ? P : b; e[r] = up ? E : d;
                    S    = up ? a : S; P    = up ? b : P; E    = up ? d : E;
                }
            }
        }
        float sum = 1e-20f;
#pragma unroll
        for (int r = 0; r < DS_USED; r++) {
            sum += p[r];
        }
#pragma unroll
        for (int r = 0; r < DS_USED; r++) {
            ids[(size_t) t*DS_USED + r] = e[r];
            w  [(size_t) t*DS_USED + r] = p[r]*1.5f/sum;
        }
    }
#endif
}

// sums of the experts of this card for the dimensions of the others: slices of int16 [T][1280] with a scale for 32 values. A thread has 32 values
static __global__ void __launch_bounds__(256) db_pack(const float * __restrict__ y, char * __restrict__ o, const int T, const int k) {
#ifdef GCN
    for (int64_t i = blockIdx.x*blockDim.x + threadIdx.x; i < (int64_t) T*160; i += gridDim.x*blockDim.x) {
        const int t = i/160, b = i - (int64_t) t*160, c = b/40, j = b - c*40;
        if (c == k) {
            continue;
        }
        const tier_f4 * s = (const tier_f4 *) (y + (size_t) t*DB_E + b*32);
        tier_f4 v[8];
        float   m = 0.0f;
#pragma unroll
        for (int q = 0; q < 8; q++) {
            v[q] = s[q];
            m = fmaxf(m, fmaxf(fmaxf(fabsf(v[q].x), fabsf(v[q].y)), fmaxf(fabsf(v[q].z), fabsf(v[q].w))));
        }
        const float r = m > 0.0f ? 32767.0f/m : 0.0f;
        char * d = o + (size_t) c*T*DB_SB;
        auto two = [&](float a, float b) DB_INL { return ((int) rintf(a*r) & 0xFFFF) | ((int) rintf(b*r) << 16); };
#pragma unroll
        for (int q = 0; q < 8; q += 2) {
            ((tier_i4 *) (d + (size_t) t*(DB_OWN*2) + j*64))[q/2] = (tier_i4) { two(v[q].x, v[q].y), two(v[q].z, v[q].w), two(v[q + 1].x, v[q + 1].y), two(v[q + 1].z, v[q + 1].w) };
        }
        ((float *) (d + (size_t) T*(DB_OWN*2)))[t*40 + j] = m*(1.0f/32767.0f);
    }
#endif
}

// the own part of the sums and what the others have for it. own: [T][1280] too
static __global__ void __launch_bounds__(256) db_add(float * __restrict__ y, const char * const a0, const char * const a1, const char * const a2, const int T) {
#ifdef GCN
    for (int64_t i = blockIdx.x*blockDim.x + threadIdx.x; i < (int64_t) T*40; i += gridDim.x*blockDim.x) {
        tier_f4 * d = (tier_f4 *) (y + i*32);
        tier_f4   v[8];
#pragma unroll
        for (int q = 0; q < 8; q++) {
            v[q] = d[q];
        }
#pragma unroll
        for (int k = 0; k < 3; k++) {
            const char *    a = k == 0 ? a0 : k == 1 ? a1 : a2;
            const float     f = ((const float *) (a + (size_t) T*(DB_OWN*2)))[i];
            const tier_i4 * s = (const tier_i4 *) (a + i*64);
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const tier_i4 w = s[q];
                v[q*2]     += (tier_f4) { (float) (w.x << 16 >> 16), (float) (w.x >> 16), (float) (w.y << 16 >> 16), (float) (w.y >> 16) }*f;
                v[q*2 + 1] += (tier_f4) { (float) (w.z << 16 >> 16), (float) (w.z >> 16), (float) (w.w << 16 >> 16), (float) (w.w >> 16) }*f;
            }
        }
#pragma unroll
        for (int q = 0; q < 8; q++) {
            d[q] = v[q];
        }
    }
#endif
}
static __global__ void __launch_bounds__(256) db_own(const float * __restrict__ y, float * __restrict__ o, const int T, const int k) {
#ifdef GCN
    for (int64_t i = blockIdx.x*blockDim.x + threadIdx.x; i < (int64_t) T*320; i += gridDim.x*blockDim.x) {
        const int t = i/320;
        ((tier_f4 *) o)[i] = ((const tier_f4 *) (y + (size_t) t*DB_E + k*DB_OWN))[i - (int64_t) t*320];
    }
#endif
}

// n-gram embedding: square sums of keys and streams and their product, the values. A group has a token
static __global__ void __launch_bounds__(256) db_engram(const float * __restrict__ kv, const float * __restrict__ H, const float * __restrict__ gate, float * __restrict__ part, float * __restrict__ val,
        const int T) {
#ifdef GCN
    __shared__ float S[4*12];
    const int i = threadIdx.x;
    for (int t = blockIdx.x; t < T; t += gridDim.x) {
        float a[12];
#pragma unroll
        for (int h = 0; h < 4; h++) {
            float kk = 0.0f, hh = 0.0f, x = 0.0f;
#pragma unroll
            for (int j = 0; j < 5; j++) {
                const int   d = i + 256*j;
                const float k = kv[(size_t) t*6400 + h*1280 + d], v = H[(size_t) t*DB_E + h*DB_OWN + d];
                kk += k*k; hh += v*v; x += k*v*gate[h*DB_E + d];
            }
            a[h*3] = kk; a[h*3 + 1] = hh; a[h*3 + 2] = x;
        }
#pragma unroll
        for (int j = 0; j < 5; j++) {
            val[(size_t) t*DB_OWN + i + 256*j] = kv[(size_t) t*6400 + 4*1280 + i + 256*j];
        }
#pragma unroll
        for (int j = 0; j < 12; j++) {
            const float s = db_sum64(a[j]);
            if ((i & 63) == 0) {
                S[(i >> 6)*12 + j] = s;
            }
        }
        __syncthreads();
        if (i < 16) {
            part[(size_t) t*16 + i] = i < 12 ? S[i] + S[12 + i] + S[24 + i] + S[36 + i] : 0.0f;
        }
        __syncthreads();
    }
#endif
}
static __global__ void __launch_bounds__(256) db_gate(const float * const p0, const float * const p1, const float * const p2, const float * const p3, const float * __restrict__ val, float * __restrict__ H,
        const int T) {
    for (int t = blockIdx.x; t < T; t += gridDim.x) {
#pragma unroll
        for (int h = 0; h < 4; h++) {
            auto sum = [&](int j) { const size_t i = (size_t) t*16 + h*3 + j; return p0[i] + p1[i] + p2[i] + p3[i]; };
            const float dot = sum(2)/(sqrtf(sum(0)*(1.0f/5120.0f) + DS_EPS)*sqrtf(sum(1)*(1.0f/5120.0f) + DS_EPS))*0.0139754249f; // 1/sqrt(5120)
            const float g   = 1.0f/(1.0f + expf(-copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot)));
#pragma unroll
            for (int j = 0; j < 5; j++) {
                H[(size_t) t*DB_E + h*DB_OWN + threadIdx.x + 256*j] += g*val[(size_t) t*DB_OWN + threadIdx.x + 256*j];
            }
        }
    }
}

// outputs of 16 heads of every card, in groups of 8, to one row of activations
static __global__ void __launch_bounds__(256) db_spread(const char * const g0, const char * const g1, const char * const g2, const char * const g3, char * __restrict__ dst, const int stripes) {
#ifdef GCN
    constexpr uint32_t B = 1024/64*576, Q = B/1024; // 9 KB of a group and a stripe
    const uint32_t lane = threadIdx.x & 63, U = stripes*Q*8;
    for (uint32_t u = db_wave()*4; u < U; u += gridDim.x*16) {
        tier_i4 x[4];
#pragma unroll
        for (uint32_t i = 0; i < 4; i++) {
            const uint32_t v = __builtin_amdgcn_readfirstlane(min(u + i, U - 1)), k = v/(stripes*Q), c = k >> 1;
            const char *   g = c == 0 ? g0 : c == 1 ? g1 : c == 2 ? g2 : g3;
            x[i] = ((const tier_i4 *) (g + (size_t) (v - c*2*stripes*Q)*1024))[lane]; // both groups of a card one after the other
        }
#pragma unroll
        for (uint32_t i = 0; i < 4; i++) {
            const uint32_t v = min(u + i, U - 1), k = v/(stripes*Q), w = v - k*stripes*Q, s = w/Q;
            ((tier_i4 *) (dst + ((size_t) s*8 + k)*B + (w - s*Q)*1024))[lane] = x[i];
        }
    }
#endif
}
