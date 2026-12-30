#include "gcn-da.cuh"
#include "gcn-q8.cuh"

#include <algorithm>

#if defined(GGML_USE_HIP) && defined(GCN)
typedef int da_i8 __attribute__((ext_vector_type(8), aligned(4)));
#define DA_U(x) ((uint32_t) __builtin_amdgcn_readfirstlane((int) (x)))
typedef const __attribute__((address_space(4))) ggml_cuda_da_args * da_kargs;
#define DA_ARG(f) (*(const volatile __attribute__((address_space(4))) decltype(ggml_cuda_da_args::f) *) &ka->f)

static __device__ __forceinline__ float da_dot2(const uint32_t a, const int b, float c) {
    asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(c) : "v"(a), "s"(b));
    return c;
}
static __device__ __forceinline__ uint32_t da_perm(const uint32_t hi, const uint32_t lo, const int sel) {
    uint32_t u;
    asm("v_perm_b32 %0, %1, %2, %3" : "=v"(u) : "v"(hi), "v"(lo), "s"(sel));
    return u;
}
static __device__ __forceinline__ uint32_t da_half2(const float a, const float b) {
    uint32_t u;
    asm("v_fma_mixlo_f16 %0, %1, 1.0, 0\nv_fma_mixhi_f16 %0, %2, 1.0, 0" : "=&v"(u) : "v"(a), "v"(b));
    return u;
}
#endif

static __global__ void __launch_bounds__(256) da_rope(const ggml_cuda_da_rope r, float * cs, const int T) {
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < T*32; i += gridDim.x*blockDim.x) {
        const int   k  = i & 31;
        const float te = r.pos[i >> 5]*powf(r.base, -(2*k)/64.0f);
        float       th = te*r.freq_scale, m = r.attn_factor;
        if (r.ext_factor != 0.0f) {
            const float mix = (1.0f - fminf(1.0f, fmaxf(0.0f, (k - r.low)/fmaxf(0.001f, r.high - r.low))))*r.ext_factor;
            th = th*(1.0f - mix) + te*mix;
            m *= 1.0f + 0.1f*logf(1.0f/r.freq_scale);
        }
        cs[i*2]     = cosf(th)*m;
        cs[i*2 + 1] = sinf(th)*m;
    }
}

static __global__ void __launch_bounds__(256) da_keys(const ggml_cuda_da_keys k, int32_t * __restrict__ idx, const int T, const int nk) {
    for (int64_t i = blockIdx.x*blockDim.x + threadIdx.x; i < (int64_t) T*nk; i += gridDim.x*blockDim.x) {
        const int t = i/nk, j = i%nk;
        int v = DA_NONE;
        if (j < DA_WIN) {
            const int c = k.cells[t + j];
            v = c >= 0 ? c*k.kw : DA_NONE;
        } else if (j - DA_WIN < k.n_top) {
            const int c = k.top[(int64_t) t*k.st + j - DA_WIN];
            v = c >= 0 && c < k.vis[t] ? k.k0 + c*k.k1 : DA_NONE;
        }
        idx[i] = v;
    }
}

// queries: rope of the last 64 values, fp16. A lane has 8 values
static __global__ void __launch_bounds__(256) da_query(const ggml_cuda_da_args) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const da_kargs ka = (da_kargs) __builtin_amdgcn_kernarg_segment_ptr();
    typedef float f4 __attribute__((ext_vector_type(4)));
    const uint32_t lane = threadIdx.x & 63, nh = DA_ARG(nh), U = DA_ARG(T)*nh;
    for (uint32_t u = blockIdx.x*4 + DA_U(threadIdx.x >> 6); u < U; u += gridDim.x*4) {
        const uint32_t t = DA_U(u/nh), h = u - t*nh;
        const moe_gptr y = (moe_gptr) DA_ARG(y) + (size_t) u*DA_HD*4 + lane*32;
        f4 v[2] = { moe_gload<f4>(y), moe_gload<f4>(y + 16) };
        const moe_gptr c = (moe_gptr) DA_ARG(cs) + (size_t) t*256 + max((int) lane - 56, 0)*32;
        const f4 r[2] = { moe_gload<f4>(c), moe_gload<f4>(c + 16) };
        char * o = DA_ARG(q) + (size_t) (t*(nh >> 4) + (h >> 4))*16384 + lane*256 + (h & 15)*8;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            if (lane >= 56) {
                const f4 x = v[i];
                v[i] = (f4) { x.x*r[i].x - x.y*r[i].y, x.x*r[i].y + x.y*r[i].x, x.z*r[i].z - x.w*r[i].w, x.z*r[i].w + x.w*r[i].z };
            }
            *(__attribute__((address_space(1))) moe_i2 *) (o + i*128) = (moe_i2) { (int) da_half2(v[i].x, v[i].y), (int) da_half2(v[i].z, v[i].w) };
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

#if defined(GGML_USE_HIP) && defined(GCN)
// largest or sum over the lanes of a wave, the same in all of them
template <bool MAX>
static __device__ __forceinline__ float da_reduce(float x) {
    auto op = [](const float a, const float b) MOE_INL { return MAX ? fmaxf(a, b) : a + b; };
#define DA_DPP(c) x = op(x, __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(x), __float_as_int(x), c, 0xF, 0xF, true)))
    DA_DPP(0xB1); DA_DPP(0x4E); DA_DPP(0x141); DA_DPP(0x140);
#undef DA_DPP
    const float r0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), 0)),  r1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), 16)),
                r2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), 32)), r3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), 48));
    return op(op(r0, r1), op(r2, r3));
}
#endif

// A wave has 128 keys of a token, two per lane, and 16 heads. The keys come in lines of 64 bytes, a line for four lanes, and change their order in LDS.
// Weights relative to the largest of the 128 go to p, that score and their sum to s
static __global__ void __attribute__((amdgpu_num_vgpr(128))) __launch_bounds__(256) da_score(const ggml_cuda_da_args) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const da_kargs ka = (da_kargs) __builtin_amdgcn_kernarg_segment_ptr();
    typedef __attribute__((address_space(3))) moe_i2 * lptr;
    __shared__ __align__(16) char lds[4][8192]; // [2 x 64 keys][8 steps][64 keys][2 words], a step is turned by 16 bytes against the last one: no bank conflicts
    const uint32_t lane = threadIdx.x & 63, wave = DA_U(threadIdx.x >> 6), nhg = DA_ARG(nh) >> 4, nk = DA_ARG(nk), P = nk >> 7, U = DA_ARG(T)*nhg*P;
    auto place = [&](const uint32_t key, const uint32_t st) MOE_INL { return (lptr) (uintptr_t) ((uint32_t) (uintptr_t) (__attribute__((address_space(3))) char *) &lds[0][0] + wave*8192 + st*512 + ((key*8 + st*16) & 511)); };
    lptr wr[4][2], rd[8];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        wr[i][0] = place(i*16 + (lane >> 2), (lane & 3)*2);
        wr[i][1] = place(i*16 + (lane >> 2), (lane & 3)*2 + 1);
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
        rd[i] = place(lane, i);
    }
#pragma unroll 1
    for (uint32_t u = blockIdx.x*4 + wave; u < U; u += gridDim.x*4) {
        const uint32_t th = DA_U(u/P), pr = u - th*P, t = DA_U(th/nhg);
        moe_gptr a[8]; // lines of 16 keys, four lanes to a line
        bool     ok[2];
        {
            const moe_gptr ip = (moe_gptr) DA_ARG(idx) + (size_t) (t*nk + pr*128)*4, kb = (moe_gptr) DA_ARG(k);
#pragma unroll
            for (int m = 0; m < 2; m++) {
                ok[m] = moe_gload<int>(ip + m*256 + lane*4) != DA_NONE;
            }
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const int r = moe_gload<int>(ip + (i*16 + (lane >> 2))*4);
                a[i] = kb + (int64_t) (r != DA_NONE ? r : 0)*DA_UNIT + (lane & 3)*16;
            }
        }
        moe_sptr qp = (moe_sptr) (uintptr_t) DA_ARG(q) + (size_t) th*16384;
        float acc[2][16];
#pragma unroll
        for (int h = 0; h < 16; h++) {
            acc[0][h] = acc[1][h] = 0.0f;
        }
        moe_i4 l[8];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            l[i] = moe_gload<moe_i4>(a[i]);
        }
        da_i8  x0 = moe_sload_now<da_i8>(qp), x1 = moe_sload_now<da_i8>(qp + 32), x2 = moe_sload_now<da_i8>(qp + 64), x3 = moe_sload_now<da_i8>(qp + 96);
#pragma unroll 1
        for (int c = 0; c < 16; c++) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                *(lptr) ((__attribute__((address_space(3))) char *) wr[i & 3][0] + (i >> 2)*4096) = l[i].xy;
                *(lptr) ((__attribute__((address_space(3))) char *) wr[i & 3][1] + (i >> 2)*4096) = l[i].zw;
            }
            const int off = c < 15 ? 64 : 0;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                a[i] += off;
                l[i] = moe_gload<moe_i4>(a[i]);
            }
            __builtin_amdgcn_sched_barrier(0);
            auto key = [&](const int st, const int m) MOE_INL { return *(const lptr) ((__attribute__((address_space(3))) char *) rd[st] + m*4096); };
            moe_i2 k0 = key(0, 0), k1 = key(0, 1);
#pragma unroll
            for (int s = 0; s < 8; s++) {
                MOE_AFTER(qp, x0, x1, x2);
                asm volatile("" : "+s"(qp) : "s"(x3));
                // the products of these four values run while the next ones load
                const da_i8 y0 = moe_sload_now<da_i8>(qp + (s + 1)*128),      y1 = moe_sload_now<da_i8>(qp + (s + 1)*128 + 32),
                            y2 = moe_sload_now<da_i8>(qp + (s + 1)*128 + 64), y3 = moe_sload_now<da_i8>(qp + (s + 1)*128 + 96);
                const moe_i2 n0 = key(min(s + 1, 7), 0), n1 = key(min(s + 1, 7), 1);
                __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for (int e = 0; e < 2; e++) {
#pragma unroll
                    for (int h = 0; h < 16; h++) {
                        const int i = (h & 3)*2 + e, q = h < 4 ? x0[i] : h < 8 ? x1[i] : h < 12 ? x2[i] : x3[i];
                        acc[0][h] = da_dot2(k0[e], q, acc[0][h]);
                        acc[1][h] = da_dot2(k1[e], q, acc[1][h]);
                    }
                }
                x0 = y0; x1 = y1; x2 = y2; x3 = y3;
                k0 = n0; k1 = n1;
            }
            qp += (size_t) 1024;
        }
        const float scale = DA_ARG(scale)*1.44269504f; // exponents of 2 from here
        uint32_t w[2][16];
        char * so = (char *) DA_ARG(s) + (size_t) u*128;
#pragma unroll
        for (int h = 0; h < 16; h++) {
            const float s0 = ok[0] ? acc[0][h]*scale : -1e30f, s1 = ok[1] ? acc[1][h]*scale : -1e30f;
            const float m  = da_reduce<true>(fmaxf(s0, s1));
            const float e0 = __builtin_amdgcn_exp2f(s0 - m), e1 = __builtin_amdgcn_exp2f(s1 - m);
            const float sum = da_reduce<false>(e0 + e1);
            if (lane == 0) {
                *(__attribute__((address_space(1))) moe_i2 *) (so + h*8) = (moe_i2) { __float_as_int(m), __float_as_int(sum) };
            }
#pragma unroll
            for (int g = 0; g < 2; g++) {
                const int x = __float_as_int(g == 0 ? e0 : e1), n = __builtin_amdgcn_update_dpp(x, x, 0xB1, 0xF, 0xF, true);
                w[g][h] = da_half2(__int_as_float(lane & 1 ? n : x), __int_as_float(lane & 1 ? x : n));
            }
        }
        char * po = DA_ARG(p) + (size_t) (u*64 + (lane >> 1))*64 + (lane & 1)*32;
#pragma unroll
        for (int g = 0; g < 2; g++) {
#pragma unroll
            for (int j = 0; j < 2; j++) {
                moe_i4 v;
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const uint32_t x = w[g][j*4 + i], y = w[g][8 + j*4 + i];
                    v[i] = lane & 1 ? y : x;
                }
                *(__attribute__((address_space(1))) moe_i4 *) (po + g*2048 + j*16) = v;
            }
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

// the weights of each 128 keys get their part of the whole
static __global__ void __launch_bounds__(256) da_soft(const ggml_cuda_da_args) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const da_kargs ka = (da_kargs) __builtin_amdgcn_kernarg_segment_ptr();
    const uint32_t lane = threadIdx.x & 63, h = lane & 15, nhg = DA_ARG(nh) >> 4, P = DA_ARG(nk) >> 7, U = DA_ARG(T)*nhg;
#pragma unroll 1
    for (uint32_t u = blockIdx.x*4 + DA_U(threadIdx.x >> 6); u < U; u += gridDim.x*4) {
        const uint32_t hg = u - DA_U(u/nhg)*nhg;
        const moe_gptr s  = (moe_gptr) DA_ARG(s) + (size_t) (u*P)*128 + h*8;
        const float sink = DA_ARG(sinks) ? moe_gload<float>((moe_gptr) DA_ARG(sinks) + (size_t) (hg*64) + h*4)*1.44269504f : -1e30f;
        float M = sink, S;
#pragma unroll 1
        for (uint32_t p = 0; p < P; p++) {
            M = fmaxf(M, moe_gload<float>(s + p*128));
        }
        S = __builtin_amdgcn_exp2f(sink - M);
#pragma unroll 1
        for (uint32_t p = 0; p < P; p++) {
            S += __builtin_amdgcn_exp2f(moe_gload<float>(s + p*128) - M)*moe_gload<float>(s + p*128 + 4);
        }
        S = 1.0f/S;
#pragma unroll 1
        for (uint32_t p = 0; p < P; p++) {
            const float f = __builtin_amdgcn_exp2f(moe_gload<float>(s + p*128) - M)*S;
            const uint32_t f2 = da_half2(f, f);
            char * a = DA_ARG(p) + (size_t) (u*P + p)*4096 + lane*4;
            uint32_t v[16];
#pragma unroll
            for (int i = 0; i < 16; i++) {
                v[i] = moe_gload<uint32_t>((moe_gptr) a + i*256);
            }
#pragma unroll
            for (int i = 0; i < 16; i++) {
                uint32_t r;
                asm("v_pk_mul_f16 %0, %1, %2" : "=v"(r) : "v"(v[i]), "v"(f2));
                *(__attribute__((address_space(1))) uint32_t *) (a + i*256) = r;
            }
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

// sums of the values: a wave has 256 of the 512, four per lane, and 16 heads
static __global__ void __attribute__((amdgpu_num_vgpr(84))) __launch_bounds__(256) da_mix(const ggml_cuda_da_args) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const da_kargs ka = (da_kargs) __builtin_amdgcn_kernarg_segment_ptr();
    const uint32_t lane = threadIdx.x & 63, nhg = DA_ARG(nh) >> 4, nk = DA_ARG(nk), B = nk >> 3, U = DA_ARG(T)*nhg*2;
#pragma unroll 1
    for (uint32_t u = blockIdx.x*4 + DA_U(threadIdx.x >> 6); u < U; u += gridDim.x*4) {
        const uint32_t t = DA_U(u/(nhg*2)), r = u - t*nhg*2, half = DA_U(r/nhg), hg = r - half*nhg;
        moe_sptr ip = (moe_sptr) (uintptr_t) DA_ARG(idx) + (size_t) (t*nk)*4, pp = (moe_sptr) (uintptr_t) DA_ARG(p) + (size_t) (t*nhg + hg)*nk*32;
        const moe_gptr kb = (moe_gptr) DA_ARG(k) + (size_t) half*512;
        const uint32_t lo = lane*4;
        float acc[2][2][16];
#pragma unroll
        for (int h = 0; h < 16; h++) {
            acc[0][0][h] = acc[0][1][h] = acc[1][0][h] = acc[1][1][h] = 0.0f;
        }
        da_i8   ix = moe_sload_now<da_i8>(ip);
        moe_i16 x  = moe_sload_now<moe_i16>(pp);
        auto rows = [&](const int a, const int b) MOE_INL {
            const moe_gptr r0 = kb + (int64_t) (a == DA_NONE ? 0 : a)*DA_UNIT, r1 = kb + (int64_t) (b == DA_NONE ? 0 : b)*DA_UNIT;
            return (moe_i4) { moe_gload<int>(r0 + lo), moe_gload<int>(r1 + lo), moe_gload<int>(r0 + 256 + lo), moe_gload<int>(r1 + 256 + lo) };
        };
        moe_i4 v = rows(ix[0], ix[1]);
#pragma unroll 1
        for (uint32_t b = 0; b < B; b++) {
            const bool last = b + 1 == B;
            ip += (size_t) (last ? 0 : 32);
            const da_i8 in = moe_sload_now<da_i8>(ip);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                moe_i16 y;
                MOE_AFTER(pp, x, 0, 0);
                y = moe_sload_now<moe_i16>(pp + (i + 1)*64);
                uint32_t a[2][2];
#pragma unroll
                for (int g = 0; g < 2; g++) {
                    a[g][0] = da_perm(v[g*2 + 1], v[g*2], 0x05040100);
                    a[g][1] = da_perm(v[g*2 + 1], v[g*2], 0x07060302);
                }
                __builtin_amdgcn_sched_barrier(0);
                v = i < 3 ? rows(ix[(i*2 + 2) & 7], ix[(i*2 + 3) & 7]) : rows(in[0], in[1]);
                __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for (int g = 0; g < 2; g++) {
#pragma unroll
                    for (int h = 0; h < 16; h++) {
                        acc[g][0][h] = da_dot2(a[g][0], x[h], acc[g][0][h]);
                        acc[g][1][h] = da_dot2(a[g][1], x[h], acc[g][1][h]);
                    }
                }
                x = y;
            }
            pp += (size_t) 256;
            ix = in;
        }
        // the rope is taken back in the last 64 values
        const bool  rot = half == 1 && lane >= 32;
        const moe_gptr c = (moe_gptr) DA_ARG(cs) + (size_t) t*256 + max((int) lane - 32, 0)*8;
        const float cc = moe_gload<float>(c), ss = moe_gload<float>(c + 4);
        __attribute__((address_space(1))) float * o = (__attribute__((address_space(1))) float *) DA_ARG(y) + (size_t) (t*nhg + hg)*16*DA_HD + half*256 + lane*2;
#pragma unroll
        for (int h = 0; h < 16; h++) {
#pragma unroll
            for (int g = 0; g < 2; g++) {
                float a0 = acc[g][0][h], a1 = acc[g][1][h];
                if (g == 1) {
                    const float z = a0*cc + a1*ss;
                    a1 = rot ? a1*cc - a0*ss : a1;
                    a0 = rot ? z : a0;
                }
                *(__attribute__((address_space(1))) moe_i2 *) (o + h*DA_HD + g*128) = (moe_i2) { __float_as_int(a0), __float_as_int(a1) };
            }
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

// ---- other keys of a token: 512 with the best scores of 32 small queries

#if defined(GGML_USE_HIP) && defined(GCN)
typedef const __attribute__((address_space(4))) ggml_cuda_di_args * di_kargs;
#define DI_ARG(f) (*(const volatile __attribute__((address_space(4))) decltype(ggml_cuda_di_args::f) *) &ka->f)

static __device__ __forceinline__ int da_order(const float x) { // integers in the order of the floats
    const int i = __float_as_int(x);
    return i ^ ((i >> 31) & 0x7fffffff);
}
static __device__ __forceinline__ uint32_t da_mbcnt(const uint64_t m) {
    return __builtin_amdgcn_mbcnt_hi((uint32_t) (m >> 32), __builtin_amdgcn_mbcnt_lo((uint32_t) m, 0));
}
static __device__ __forceinline__ uint32_t da_count(const bool c) {
    return __builtin_popcountll(__builtin_amdgcn_ballot_w64(c));
}
#endif

// reduced queries as fp16: [stripe of 32 tokens][pair of values][token]
static __global__ void __launch_bounds__(256) da_index_x(const float * v, const int64_t s1, uint32_t * x, const int T) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const uint32_t N = (T + 31)/32*32*(DI_RED/2);
    for (uint32_t i = blockIdx.x*blockDim.x + threadIdx.x; i < N; i += gridDim.x*blockDim.x) {
        const uint32_t s = i/(16*DI_RED), r = i - s*16*DI_RED, t = s*32 + (r & 31), p = r >> 5;
        const moe_gptr a = (moe_gptr) (v + min(t, (uint32_t) T - 1)*s1 + p*2);
        const float x0 = moe_gload<float>(a), x1 = moe_gload<float>(a + 4);
        x[i] = t < (uint32_t) T ? da_half2(x0, x1) : 0;
    }
#else
    NO_DEVICE_CODE;
#endif
}

// 4096 rows of queries for the index: a wave has 64 rows, one per lane, and 32 tokens in scalar registers
static __global__ void __attribute__((amdgpu_num_vgpr(64))) __launch_bounds__(256) da_index_gemm(const char * w, const char * x, float * y, const int T) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const uint32_t lane = threadIdx.x & 63, G = 4096/64, U = (T + 31)/32*G;
#pragma unroll 1
    for (uint32_t u = blockIdx.x*4 + DA_U(threadIdx.x >> 6); u < U; u += gridDim.x*4) {
        const uint32_t s = u/G, g = u - s*G;
        moe_gptr wp = (moe_gptr) w + (size_t) g*(DI_RED*128) + lane*16;
        moe_sptr xp = (moe_sptr) (uintptr_t) x + (size_t) s*(DI_RED*64);
        float acc[32];
#pragma unroll
        for (int t = 0; t < 32; t++) {
            acc[t] = 0.0f;
        }
        moe_i4  v  = moe_gload<moe_i4>(wp);
        moe_i16 x0 = moe_sload_now<moe_i16>(xp), x1 = moe_sload_now<moe_i16>(xp + 64);
#pragma unroll 1
        for (int c = 0; c < DI_RED/8; c++) {
            wp += c + 1 < DI_RED/8 ? 1024 : 0;
            const moe_i4 n = moe_gload<moe_i4>(wp);
#pragma unroll
            for (int p = 0; p < 4; p++) {
                MOE_AFTER(xp, x0, x1, 0);
                const moe_i16 y0 = moe_sload_now<moe_i16>(xp + (p + 1)*128), y1 = moe_sload_now<moe_i16>(xp + (p + 1)*128 + 64);
                __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for (int t = 0; t < 32; t++) {
                    acc[t] = da_dot2(v[p], t < 16 ? x0[t & 15] : x1[t & 15], acc[t]);
                }
                x0 = y0;
                x1 = y1;
            }
            xp += (size_t) 512;
            v = n;
        }
        __attribute__((address_space(1))) float * o = (__attribute__((address_space(1))) float *) y + (size_t) s*32*4096 + g*64 + lane;
#pragma unroll
        for (int t = 0; t < 32; t++) {
            if (s*32 + t < (uint32_t) T) {
                o[t*4096] = acc[t];
            }
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

// queries: rope of the last 64 of 128 values, fp16, weights of the heads behind them. A wave has a token
static __global__ void __launch_bounds__(256) da_index_query(const ggml_cuda_di_args) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const di_kargs ka = (di_kargs) __builtin_amdgcn_kernarg_segment_ptr();
    typedef float f4 __attribute__((ext_vector_type(4)));
    const uint32_t lane = threadIdx.x & 63, l = lane & 15;
    for (uint32_t t = blockIdx.x*4 + DA_U(threadIdx.x >> 6); t < (uint32_t) DI_ARG(T); t += gridDim.x*4) {
        const moe_gptr c = (moe_gptr) DI_ARG(cs) + (size_t) t*256 + max((int) l - 8, 0)*32;
        const f4 r[2] = { moe_gload<f4>(c), moe_gload<f4>(c + 16) };
        char * o = DI_ARG(q) + (size_t) t*DI_Q;
#pragma unroll 1
        for (int i = 0; i < 8; i++) {
            const moe_gptr y = (moe_gptr) DI_ARG(y) + ((size_t) t*16384 + i*2048 + lane*32);
            f4 v[2] = { moe_gload<f4>(y), moe_gload<f4>(y + 16) };
            moe_i4 w;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const f4 x = v[j];
                if (l >= 8) {
                    v[j] = (f4) { x.x*r[j].x - x.y*r[j].y, x.x*r[j].y + x.y*r[j].x, x.z*r[j].z - x.w*r[j].w, x.z*r[j].w + x.w*r[j].z };
                }
                w[j*2]     = da_half2(v[j].x, v[j].y);
                w[j*2 + 1] = da_half2(v[j].z, v[j].w);
            }
            *(__attribute__((address_space(1))) moe_i4 *) (o + i*1024 + lane*16) = w;
        }
        if (lane < 32) {
            *(__attribute__((address_space(1))) float *) (o + 8192 + lane*4) = moe_gload<float>((moe_gptr) DI_ARG(w) + ((size_t) t*32 + lane)*4);
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

// Scores of 64 keys per wave. The pairs of 256 keys and a token are cut into equal parts for the workgroups. Its waves read the same query,
// each starts with another head: what misses the scalar cache is a hit for the other three
template <bool CAND>
static __global__ void __attribute__((amdgpu_num_vgpr(84))) __launch_bounds__(256) da_index_score(const ggml_cuda_di_args) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const di_kargs ka = (di_kargs) __builtin_amdgcn_kernarg_segment_ptr();
    const uint32_t lane = threadIdx.x & 63, wave = DA_U(threadIdx.x >> 6), T = DI_ARG(T), n = DI_ARG(n), ns = (n + 255) & ~255u, total = (ns >> 8)*T;
    const uint32_t end = (uint64_t) total*(blockIdx.x + 1)/gridDim.x;
    uint32_t at = (uint64_t) total*blockIdx.x/gridDim.x;
#pragma unroll 1
    while (at < end) {
        const uint32_t tile = DA_U(at/T), t0 = at - tile*T, nt = min(T - t0, end - at);
        at += nt;
        const uint32_t i = tile*256 + wave*64 + lane;
        uint32_t k[64];
        {
            const moe_gptr kb = (moe_gptr) DI_ARG(k) + (size_t) min(i, n - 1)*DI_ARG(row);
#pragma unroll
            for (int b = 0; b < 16; b++) {
                const moe_i4 r = moe_gload<moe_i4>(kb + b*16);
                k[b*4] = r.x; k[b*4 + 1] = r.y; k[b*4 + 2] = r.z; k[b*4 + 3] = r.w;
            }
        }
        __attribute__((address_space(1))) int * o = (__attribute__((address_space(1))) int *) DI_ARG(s) + (size_t) t0*ns + i;
        moe_sptr qp = (moe_sptr) (uintptr_t) DI_ARG(q) + (size_t) t0*DI_Q, vp = (moe_sptr) (uintptr_t) DI_ARG(vis) + (size_t) t0*4;
        moe_sptr cp = (moe_sptr) (uintptr_t) DI_ARG(cand) + (CAND ? (size_t) t0*DI_ARG(nb) + ((tile*4 + wave) & ~3u) : 0);
        uint32_t off = wave*2048;
        moe_i16  x0 = moe_sload_now<moe_i16>(qp + off), x1 = moe_sload_now<moe_i16>(qp + off + 64);
        float    w  = moe_sload_now<float>(qp + 8192 + (off >> 6));
#pragma unroll 1
        for (uint32_t c = 0; c < nt; c++) {
            float s = 0.0f;
#pragma unroll 1
            for (int h = 0; h < 32; h++) {
                float a = 0.0f, wn = 0.0f;
#pragma unroll
                for (int g = 0; g < 2; g++) {
                    asm volatile("" : "+s"(qp), "+s"(off) : "s"(x0), "s"(x1), "s"(w));
                    if (g == 1) {
                        off = (off + 256) & 8191;
                        qp += (size_t) (h == 31 ? DI_Q : 0);
                        wn = moe_sload_now<float>(qp + 8192 + (off >> 6));
                    }
                    const uint32_t lo = off + (g == 0 ? 128 : 0);
                    const moe_i16 y0 = moe_sload_now<moe_i16>(qp + lo), y1 = moe_sload_now<moe_i16>(qp + lo + 64);
                    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                    for (int d = 0; d < 32; d++) {
                        a = da_dot2(k[g*32 + d], d < 16 ? x0[d & 15] : x1[d & 15], a);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    x0 = y0;
                    x1 = y1;
                }
                s += fmaxf(a, 0.0f)*w;
                w = wn;
            }
            bool seen = i < (uint32_t) moe_sload<int>(vp + (size_t) c*4);
            if (CAND) {
                const uint32_t bits = moe_sload<uint32_t>(cp + (size_t) c*DI_ARG(nb)) >> ((tile*4 + wave) % 4*8);
                seen = seen && ((bits >> (lane >> 3)) & 1);
            }
            *o = seen ? da_order(s) : INT32_MIN;
            o += (size_t) ns;
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

// The best keys of a token, in ascending order. From the scores of up to 4096 keys a value is found with a few more keys above it than needed
static __global__ void __attribute__((amdgpu_num_vgpr(128))) __launch_bounds__(64) da_index_select(const ggml_cuda_di_args) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const di_kargs ka = (di_kargs) __builtin_amdgcn_kernarg_segment_ptr();
    __shared__ int ids[4096];
    const uint32_t lane = threadIdx.x & 63, ns = (DI_ARG(n) + 255) & ~255u;
#pragma unroll 1
    for (uint32_t t = blockIdx.x; t < (uint32_t) DI_ARG(T); t += gridDim.x) {
        const uint32_t n = DA_U(moe_gload<int>((moe_gptr) DI_ARG(vis) + (size_t) t*4)), want = min(n, (uint32_t) DA_TOP);
        const moe_gptr sb = (moe_gptr) DI_ARG(s) + (size_t) t*ns*4;
        __attribute__((address_space(1))) int * out = (__attribute__((address_space(1))) int *) DI_ARG(top) + (size_t) t*DA_TOP;
        // 4096 scores, a load for each register without branches
        auto fetch = [&](int (&s)[64], const uint32_t m, auto place) MOE_INL {
#pragma unroll
            for (int i = 0; i < 64; i++) {
                const uint32_t j = i*64 + lane;
                const int      v = moe_gload<int>(sb + place(min(j, m - 1))*4);
                s[i] = j < m ? v : INT32_MIN;
                if (i % 8 == 7) {
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        };
        // largest value with at least r of the scores not below it
        auto rank = [&](const int (&s)[64], const uint32_t r) MOE_INL {
            int lo = INT32_MIN;
            uint32_t step = 1u << 31;
#pragma unroll 1
            while (step) {
                const int mid = (int) ((uint32_t) lo + step);
                uint32_t c = 0;
#pragma unroll
                for (int i = 0; i < 64; i++) {
                    c += da_count(s[i] >= mid);
                    __builtin_amdgcn_sched_barrier(0);
                }
                lo = c >= r ? mid : lo;
                step >>= 1;
            }
            return lo;
        };
        uint32_t N = n;
        const bool some = n > want, big = n > 4096;
        if (big) {
            const uint32_t stride = DA_U((n + 4095)/4096), n_smp = DA_U(n/stride);
            const float    e = (float) want/stride;
            int lo;
            {
                int s[64];
                fetch(s, n_smp, [&](const uint32_t j) MOE_INL { return j*stride + __umulhi(j*0x9E3779B1u, stride); }); // equal steps would hit one memory channel
                lo = rank(s, (uint32_t) (e + 6.0f*sqrtf(e) + 1.0f));
            }
            int64_t top = INT32_MAX, low = INT32_MIN;
#pragma unroll 1
            while (true) { // once as a rule
                N = 0;
#pragma unroll 1
                for (uint32_t r = 0; r < n; r += 512) {
                    int v[8];
#pragma unroll
                    for (int i = 0; i < 8; i++) {
                        v[i] = moe_gload<int>(sb + min(r + i*64 + lane, ns - 1)*4);
                    }
#pragma unroll
                    for (int i = 0; i < 8; i++) {
                        const uint32_t p = r + i*64 + lane;
                        const bool     k = p < n && v[i] >= lo;
                        const uint64_t m = __builtin_amdgcn_ballot_w64(k);
                        const uint32_t a = N + da_mbcnt(m);
                        if (k && a < 4096) {
                            ids[a] = p;
                        }
                        N += __builtin_popcountll(m);
                    }
                }
                if (N >= want && N <= 4096) {
                    break;
                }
                if (N < want) { top = lo; } else { low = lo; }
                if (top - low <= 1) { // more than 4096 equal scores: the first ones do
                    N = min(N, 4096u);
                    break;
                }
                lo = (int) ((low + top) >> 1);
            }
            __scoped_atomic_thread_fence(__ATOMIC_SEQ_CST, __MEMORY_SCOPE_WRKGRP);
        }
        uint32_t at = 0;
        if (some) {
            int s[64];
            fetch(s, N, [&](const uint32_t j) MOE_INL { const uint32_t x = ids[j]; return big ? x : j; });
            const int lo = rank(s, want);
            uint32_t eq = want;
#pragma unroll
            for (int i = 0; i < 64; i++) {
                eq -= da_count(s[i] > lo);
                __builtin_amdgcn_sched_barrier(0);
            }
#pragma unroll
            for (int i = 0; i < 64; i++) { // of the scores equal to lo the first ones
                const uint64_t e = __builtin_amdgcn_ballot_w64(s[i] == lo);
                const bool     k = s[i] > lo || (s[i] == lo && da_mbcnt(e) < eq);
                const uint64_t m = __builtin_amdgcn_ballot_w64(k);
                eq -= min(eq, (uint32_t) __builtin_popcountll(e));
                const uint32_t j = i*64 + lane, x = ids[j];
                if (k) {
                    out[at + da_mbcnt(m)] = big ? x : j;
                }
                at += __builtin_popcountll(m);
                __builtin_amdgcn_sched_barrier(0);
            }
        } else {
#pragma unroll 1
            for (uint32_t j = lane; j < want; j += 64) {
                out[j] = j;
            }
            at = want;
        }
#pragma unroll 1
        for (uint32_t j = at + lane; j < DA_TOP; j += 64) {
            out[j] = -1;
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

// Blocks of 8 keys with the 2048 best keys on top, and the newest block. A bit for each
static __global__ void __attribute__((amdgpu_num_vgpr(64))) __launch_bounds__(256) da_index_blocks(const ggml_cuda_di_args) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const di_kargs ka = (di_kargs) __builtin_amdgcn_kernarg_segment_ptr();
    const uint32_t lane = threadIdx.x & 63, ns = (DI_ARG(n) + 255) & ~255u, nb = DI_ARG(nb);
#pragma unroll 1
    for (uint32_t t = blockIdx.x*4 + DA_U(threadIdx.x >> 6); t < (uint32_t) DI_ARG(T); t += gridDim.x*4) {
        const uint32_t n = DA_U(moe_gload<int>((moe_gptr) DI_ARG(vis) + (size_t) t*4)), blocks = (n + 7) >> 3, rows = (blocks + 63) >> 6;
        __attribute__((address_space(1))) int * s = (__attribute__((address_space(1))) int *) DI_ARG(s) + (size_t) t*ns;
        __attribute__((address_space(1))) uint64_t * out = (__attribute__((address_space(1))) uint64_t *) (DI_ARG(cand_out) + (size_t) t*nb);
        int lo = INT32_MIN;
        if (blocks > DI_BLOCKS) {
            int hi = INT32_MAX;
            auto best = [&](const uint32_t b) MOE_INL {
                const moe_i4 x = moe_gload<moe_i4>((moe_gptr) s + (size_t) min(b, blocks - 1)*32), y = moe_gload<moe_i4>((moe_gptr) s + (size_t) min(b, blocks - 1)*32 + 16);
                return max(max(max(x.x, x.y), max(x.z, x.w)), max(max(y.x, y.y), max(y.z, y.w)));
            };
#pragma unroll 1
            while (hi - (int64_t) lo > 1) {
                const int mid = (int) (((int64_t) lo + hi) >> 1);
                uint32_t c = 0;
#pragma unroll 4
                for (uint32_t r = 0; r < rows; r++) {
                    const uint32_t b = r*64 + lane;
                    c += da_count(b < blocks && best(b) >= mid);
                }
                if (c >= DI_BLOCKS) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
#pragma unroll 1
            for (uint32_t r = 0; r < nb/8; r++) {
                const uint32_t b = r*64 + lane;
                const uint64_t m = r < rows ? __builtin_amdgcn_ballot_w64(b < blocks && (best(b) >= lo || b == blocks - 1)) : 0;
                if (lane == 0) {
                    out[r] = m;
                }
            }
        } else {
#pragma unroll 1
            for (uint32_t r = lane; r < nb/8; r += 64) {
                out[r] = ~0ull;
            }
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

#if defined(GGML_USE_HIP)
size_t ggml_cuda_da_plan(ggml_cuda_da_args & a, char * mem) {
    size_t n = 0;
    auto place = [&](auto *& p, const size_t size) {
        p = (std::remove_reference_t<decltype(p)>) (mem + n);
        n += GGML_PAD(size + 256, 4096); // the loads run a step ahead
    };
    const size_t T = a.T, nh = a.nh, nk = a.nk;
    place(a.q,   T*nh*DA_HD*2);
    place(a.idx, T*nk*4);
    place(a.s,   T*(nh/16)*(nk/128)*128);
    place(a.p,   T*nh*nk*2);
    return n;
}

void ggml_cuda_da_cs(const ggml_cuda_da_rope & r, float * cs, const int T, cudaStream_t stream) {
    da_rope<<<std::min((T*32 + 255)/256, 60), 256, 0, stream>>>(r, cs, T);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_da_run(const ggml_cuda_da_args & a, const ggml_cuda_da_keys & k, cudaStream_t stream) {
    GGML_ASSERT(a.nh % 16 == 0 && (a.nk == DA_WIN || a.nk == DA_WIN + DA_TOP));
    auto groups = [](const int64_t waves, const int most) { return (int) std::min<int64_t>((waves + 3)/4, most); }; // a launch of many more waves ends late
    const int64_t T = a.T, nhg = a.nh/16;
    da_keys <<<groups(T*a.nk/64, 120), 256, 0, stream>>>(k, a.idx, a.T, a.nk);
    da_query<<<groups(T*a.nh, 240), 256, 0, stream>>>(a);
    da_score<<<groups(T*nhg*(a.nk/128), 120), 256, 0, stream>>>(a);
    da_soft <<<groups(T*nhg, 240), 256, 0, stream>>>(a);
    da_mix<<<groups(T*nhg*2, 180), 256, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

size_t ggml_cuda_di_plan(ggml_cuda_di_args & a, char * mem) {
    const size_t nq = GGML_PAD((size_t) (a.T + 1)*DI_Q, 4096);
    a.q = mem;
    a.s = (int32_t *) (mem + nq);
    return nq + (size_t) a.T*GGML_PAD(a.n, 256)*4;
}

size_t ggml_cuda_di_x_size(const int64_t T) {
    return (size_t) (T + 31)/32*(DI_RED*64) + 256; // the loads run a step ahead
}

void ggml_cuda_di_x(const float * v, const int64_t s1, char * x, const int T, cudaStream_t stream) {
    da_index_x<<<std::min<int64_t>(240, ((int64_t) (T + 31)/32*16*DI_RED + 255)/256), 256, 0, stream>>>(v, s1, (uint32_t *) x, T);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_di_weights(const float * w, uint16_t * dst) {
    for (int r = 0; r < 4096; r++) {
        for (int i = 0; i < DI_RED; i++) {
            dst[(size_t) (r/64)*64*DI_RED + (i/8)*512 + (r%64)*8 + i%8] = ggml_fp32_to_fp16(w[(size_t) r*DI_RED + i]);
        }
    }
}

void ggml_cuda_di_gemm(const char * w, const char * x, float * y, const int T, cudaStream_t stream) {
    da_index_gemm<<<std::min((T + 31)/32*16, 240), 256, 0, stream>>>(w, x, y, T);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_di_run(const ggml_cuda_di_args & a, cudaStream_t stream) {
    const int T = a.T, waves = (T + 3)/4;
    if (a.n > DA_TOP) {
        da_index_query<<<std::min(waves, 240), 256, 0, stream>>>(a);
        const int64_t parts = std::min<int64_t>((a.n + 255)/256*(int64_t) T, 180);
        if (a.cand) {
            da_index_score<true><<<parts, 256, 0, stream>>>(a);
        } else {
            da_index_score<false><<<parts, 256, 0, stream>>>(a);
        }
    }
    da_index_select<<<std::min(T, 480), 64, 0, stream>>>(a);
    if (a.cand_out) {
        da_index_blocks<<<std::min(waves, 180), 256, 0, stream>>>(a);
    }
    CUDA_CHECK(cudaGetLastError());
}
#endif
