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

// Four waves read the same 128 keys of a token, two per lane, each for its 16 heads. The keys come in lines of 64 bytes, a quarter from every wave, and
// change their order in LDS. Weights relative to the largest of the 128 go to p, that score and their sum to s
static __global__ void __attribute__((amdgpu_num_vgpr(84))) __launch_bounds__(256) da_score(const ggml_cuda_da_args) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const da_kargs ka = (da_kargs) __builtin_amdgcn_kernarg_segment_ptr();
    __shared__ __align__(16) int kl[2][2][8*132]; // [slot][64 keys][step][key][2], four words apart so that the lanes of a write hit different banks
    const uint32_t lane = threadIdx.x & 63, wave = DA_U(threadIdx.x >> 6), nk = DA_ARG(nk), P = nk >> 7, U = DA_ARG(T)*P;
#pragma unroll 1
    for (uint32_t u = blockIdx.x; u < U; u += gridDim.x) {
        const uint32_t t = DA_U(u/P), pr = u - t*P;
        moe_gptr a[2]; // lines of 32 keys, four lanes to a line
        bool     ok[2];
        {
            const moe_gptr ip = (moe_gptr) DA_ARG(idx) + (size_t) (t*nk + pr*128)*4, kb = (moe_gptr) DA_ARG(k);
#pragma unroll
            for (int m = 0; m < 2; m++) {
                ok[m] = moe_gload<int>(ip + m*256 + lane*4) != DA_NONE;
                const int i = moe_gload<int>(ip + (wave*32 + m*16 + (lane >> 2))*4);
                a[m] = kb + (int64_t) (i != DA_NONE ? i : 0)*64 + (lane & 3)*16;
            }
        }
        moe_sptr qp = (moe_sptr) (uintptr_t) DA_ARG(q) + (size_t) (t*4 + wave)*16384;
        float acc[2][16];
#pragma unroll
        for (int h = 0; h < 16; h++) {
            acc[0][h] = acc[1][h] = 0.0f;
        }
        moe_i4 l0 = moe_gload<moe_i4>(a[0]), l1 = moe_gload<moe_i4>(a[1]);
        da_i8  x0 = moe_sload_now<da_i8>(qp), x1 = moe_sload_now<da_i8>(qp + 32), x2 = moe_sload_now<da_i8>(qp + 64), x3 = moe_sload_now<da_i8>(qp + 96);
#pragma unroll 1
        for (int c = 0; c < 16; c++) {
            const int sl = c & 1;
            {
                const uint32_t key = wave*32 + (lane >> 2), st = (lane & 3)*2;
                auto put = [&](const uint32_t k, const moe_i4 & v) MOE_INL {
                    int * d = &kl[sl][0][0] + (k >> 6)*1056 + st*132 + (k & 63)*2;
                    *(__attribute__((address_space(3))) moe_i2 *) d         = v.xy;
                    *(__attribute__((address_space(3))) moe_i2 *) (d + 132) = v.zw;
                };
                put(key, l0);
                put(key + 16, l1);
            }
            const int off = c < 15 ? 64 : 0;
            a[0] += off; a[1] += off;
            l0 = moe_gload<moe_i4>(a[0]);
            l1 = moe_gload<moe_i4>(a[1]);
            __syncthreads();
            const __attribute__((address_space(3))) moe_i2 * kp = (const __attribute__((address_space(3))) moe_i2 *) (&kl[sl][0][0] + lane*2);
            moe_i2 k0 = kp[0], k1 = kp[528];
#pragma unroll
            for (int s = 0; s < 8; s++) {
                MOE_AFTER(qp, x0, x1, x2);
                asm volatile("" : "+s"(qp) : "s"(x3));
                // the products of these four values run while the next ones load
                const da_i8 y0 = moe_sload_now<da_i8>(qp + (s + 1)*128),      y1 = moe_sload_now<da_i8>(qp + (s + 1)*128 + 32),
                            y2 = moe_sload_now<da_i8>(qp + (s + 1)*128 + 64), y3 = moe_sload_now<da_i8>(qp + (s + 1)*128 + 96);
                const moe_i2 n0 = kp[min(s + 1, 7)*66], n1 = kp[528 + min(s + 1, 7)*66];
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
        char * so = (char *) DA_ARG(s) + (size_t) ((t*4 + wave)*P + pr)*128;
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
        char * po = DA_ARG(p) + (size_t) ((t*4 + wave)*(nk >> 1) + pr*64 + (lane >> 1))*64 + (lane & 1)*32;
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
        __syncthreads();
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
            const moe_gptr r0 = kb + (int64_t) (a == DA_NONE ? 0 : a)*64, r1 = kb + (int64_t) (b == DA_NONE ? 0 : b)*64;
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
    place(a.cs,  T*32*8);
    return n;
}

void ggml_cuda_da_run(const ggml_cuda_da_args & a, const ggml_cuda_da_keys & k, const ggml_cuda_da_rope & r, cudaStream_t stream) {
    GGML_ASSERT(a.nh == 64 && (a.nk == DA_WIN || a.nk == DA_WIN + DA_TOP));
    auto groups = [](const int64_t waves, const int most) { return (int) std::min<int64_t>((waves + 3)/4, most); }; // a launch of many more waves ends late
    const int64_t T = a.T, nhg = a.nh/16;
    da_rope <<<groups(T*32/64 + 1, 60), 256, 0, stream>>>(r, a.cs, a.T);
    da_keys <<<groups(T*a.nk/64, 120), 256, 0, stream>>>(k, a.idx, a.T, a.nk);
    da_query<<<groups(T*a.nh, 240), 256, 0, stream>>>(a);
    da_score<<<groups(T*nhg*(a.nk/128), 180), 256, 0, stream>>>(a);
    da_soft <<<groups(T*nhg, 240), 256, 0, stream>>>(a);
    da_mix<<<groups(T*nhg*2, 180), 256, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}
#endif
