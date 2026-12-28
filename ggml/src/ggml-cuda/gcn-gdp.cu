#include "gcn-gdp.cuh"
#include "gcn-q8.cuh"

#include <algorithm>

#if defined(GGML_USE_HIP) && defined(GCN)
#define GDP_U(x) ((uint32_t) __builtin_amdgcn_readfirstlane((int) (x)))
typedef const __attribute__((address_space(4))) ggml_cuda_gdp_args * gdp_kargs;
#define GDP_ARG(f) (*(const volatile __attribute__((address_space(4))) decltype(ggml_cuda_gdp_args::f) *) &ka->f)
#define GDP_KARGS const gdp_kargs ka = (gdp_kargs) __builtin_amdgcn_kernarg_segment_ptr()

template <typename T>
static __device__ __forceinline__ void gdp_store(void * p, const T x) {
    *(__attribute__((address_space(1))) T *) p = x;
}
static __device__ __forceinline__ float gdp_exp2(const float x) {
    float e;
    asm("v_exp_f32 %0, %1" : "=v"(e) : "v"(x));
    return e;
}
static __device__ __forceinline__ float gdp_rcp(const float x) {
    float e;
    asm("v_rcp_f32 %0, %1" : "=v"(e) : "v"(x));
    return e;
}
static __device__ __forceinline__ float gdp_rsq(const float x) {
    float e;
    asm("v_rsq_f32 %0, %1" : "=v"(e) : "v"(x));
    return e;
}
static __device__ __forceinline__ float gdp_sigmoid(const float x) {
    return gdp_rcp(1.0f + gdp_exp2(x*-1.44269504f));
}
static __device__ __forceinline__ int gdp_half2(const float a, const float b) {
    uint32_t x, y, r;
    asm("v_cvt_f16_f32 %0, %1" : "=v"(x) : "v"(a));
    asm("v_cvt_f16_f32 %0, %1" : "=v"(y) : "v"(b));
    asm("v_pack_b32_f16 %0, %1, %2" : "=v"(r) : "v"(x), "v"(y));
    return r;
}
// acc + k*s, k is the low or the high half of a register
template <int HI>
static __device__ __forceinline__ float gdp_mix(const float acc, const int k, const float s) {
    float r;
    if constexpr (HI) {
        asm("v_fma_mix_f32 %0, %1, %2, %3 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "=v"(r) : "v"(k), "v"(s), "v"(acc));
    } else {
        asm("v_fma_mix_f32 %0, %1, %2, %3 op_sel_hi:[1,0,0]" : "=v"(r) : "v"(k), "v"(s), "v"(acc));
    }
    return r;
}

// Sums over the lanes: of a wave, in lane 63, and of eight neighbours, in each of them. The nop is for a write right before the block
#define GDP_DPP(r, c, rows) "v_add_f32_dpp %" #r ", %" #r ", %" #r " " c " row_mask:" rows " bank_mask:0xf\n"
#define GDP_DPP4(c, rows)  GDP_DPP(0, c, rows) GDP_DPP(1, c, rows) GDP_DPP(2, c, rows) GDP_DPP(3, c, rows)
#define GDP_DPP10(c, rows) GDP_DPP4(c, rows) GDP_DPP(4, c, rows) GDP_DPP(5, c, rows) GDP_DPP(6, c, rows) GDP_DPP(7, c, rows) GDP_DPP(8, c, rows) GDP_DPP(9, c, rows)
static __device__ __forceinline__ void gdp_sum64(float (&a)[10]) {
    asm("s_nop 1\n" GDP_DPP10("quad_perm:[1,0,3,2]", "0xf") GDP_DPP10("quad_perm:[2,3,0,1]", "0xf") GDP_DPP10("row_half_mirror", "0xf")
        GDP_DPP10("row_mirror", "0xf") GDP_DPP10("row_bcast:15", "0xa") GDP_DPP10("row_bcast:31", "0xc")
        : "+v"(a[0]), "+v"(a[1]), "+v"(a[2]), "+v"(a[3]), "+v"(a[4]), "+v"(a[5]), "+v"(a[6]), "+v"(a[7]), "+v"(a[8]), "+v"(a[9]));
}
static __device__ __forceinline__ void gdp_sum8(float (&a)[4]) {
    asm("s_nop 1\n" GDP_DPP4("quad_perm:[1,0,3,2]", "0xf") GDP_DPP4("quad_perm:[2,3,0,1]", "0xf") GDP_DPP4("row_half_mirror", "0xf")
        : "+v"(a[0]), "+v"(a[1]), "+v"(a[2]), "+v"(a[3]));
}
#endif

// Convolution, silu and norms. A wave per head and chunk of tokens; a lane has a pair of keys of each of the four vectors and a value of each v
static __global__ void __attribute__((amdgpu_num_vgpr(128))) __launch_bounds__(64) gdp_mix_tokens(const ggml_cuda_gdp_args) {
#if defined(GGML_USE_HIP) && defined(GCN)
    GDP_KARGS;
    const uint32_t lane = threadIdx.x, h = blockIdx.x, c = blockIdx.y, T = GDP_ARG(T), nc = GDP_ARG(nc);
    const int      t0 = T*c/nc, t1 = T*(c + 1)/nc;
    constexpr int  N = 11; // q q | k1 k1 | k2 k2 | k3 k3 | v1 | v2 | v3
    const uint32_t oq = (h*GDP_D + lane*2)*4, ov = (h*GDP_V + lane)*4;

    float w[N][4], x[N][3], y[N];
    auto each = [&](auto f) MOE_INL { // f(first of its places, channel)
        f(0, oq/4);
#pragma unroll
        for (int r = 0; r < 3; r++) {
            f(2 + 2*r, GDP_H*GDP_D*(1 + r) + oq/4);
        }
    };
    {
        const moe_gptr wb = (moe_gptr) GDP_ARG(w), rb = (moe_gptr) GDP_ARG(r);
        auto fetch = [&](const int i, const uint32_t ch) MOE_INL {
            const moe_i4 a = moe_gload<moe_i4>(wb + ch*16);
            const moe_i2 b = moe_gload<moe_i2>(rb + ch*12);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                w[i][j] = __int_as_float(a[j]);
            }
            x[i][0] = __int_as_float(b.x);
            x[i][1] = __int_as_float(b.y);
            x[i][2] = __int_as_float(moe_gload<int>(rb + (ch*12 + 8)));
        };
        each([&](const int i, const uint32_t ch) MOE_INL { fetch(i, ch); fetch(i + 1, ch + 1); });
#pragma unroll
        for (int r = 0; r < 3; r++) {
            fetch(8 + r, GDP_H*(GDP_D*4 + GDP_V*r) + ov/4);
        }
    }
    const moe_gptr qb = (moe_gptr) GDP_ARG(q), kb = (moe_gptr) GDP_ARG(k), vb = (moe_gptr) GDP_ARG(v);
    float bl[3], al; // logits of the betas and of the decay
    auto load = [&](const int t) MOE_INL {
        const moe_i2 a = moe_gload<moe_i2>(qb + (size_t) (uint32_t) t*(GDP_H*GDP_D*4) + oq);
        y[0] = __int_as_float(a.x);
        y[1] = __int_as_float(a.y);
#pragma unroll
        for (int r = 0; r < 3; r++) {
            const moe_i2 b = moe_gload<moe_i2>(kb + (size_t) (((uint32_t) t*3 + r)*(GDP_H*GDP_D*4)) + oq);
            y[2 + 2*r] = __int_as_float(b.x);
            y[3 + 2*r] = __int_as_float(b.y);
            y[8 + r]   = moe_gload<float>(vb + (size_t) (((uint32_t) t*3 + r)*(GDP_H*GDP_V*4)) + ov);
        }
    };
    auto load_logits = [&](const int t) MOE_INL {
        const moe_sptr b = (moe_sptr) (uintptr_t) GDP_ARG(beta) + (size_t) (((uint32_t) t*3*GDP_H + h)*4);
#pragma unroll
        for (int r = 0; r < 3; r++) {
            bl[r] = __int_as_float(moe_sload<int>(b + (size_t) (r*GDP_H*4)));
        }
        al = __int_as_float(moe_sload<int>((moe_sptr) (uintptr_t) GDP_ARG(alpha) + (size_t) (((uint32_t) t*GDP_H + h)*4)));
    };
    const float db = __int_as_float(moe_sload<int>((moe_sptr) (uintptr_t) GDP_ARG(dt_b) + (size_t) (h*4)));
    const float da = __int_as_float(moe_sload<int>((moe_sptr) (uintptr_t) GDP_ARG(a) + (size_t) (h*4)));
    const float g_min = GDP_ARG(g_min);
    char * rec = GDP_ARG(rec) + (size_t) ((h*T + t0)*GDP_REC), * cf = GDP_ARG(cf) + (size_t) ((h*T + t0)*GDP_CF);

    // the tokens before the chunk
    int t = max(t0 - 3, 0);
    load(t);
#pragma unroll 1
    for (; t < t1; t++) {
        float z[N];
#pragma unroll
        for (int i = 0; i < N; i++) {
            const float n = y[i];
            z[i] = fmaf(w[i][3], n, fmaf(w[i][2], x[i][2], fmaf(w[i][1], x[i][1], w[i][0]*x[i][0])));
            x[i][0] = x[i][1];
            x[i][1] = x[i][2];
            x[i][2] = n;
        }
        if (t + 1 < t1) {
            load(t + 1);
        }
        if (t < t0) {
            continue;
        }
        load_logits(t);
#pragma unroll
        for (int i = 0; i < N; i++) {
            z[i] *= gdp_sigmoid(z[i]);
        }
        // squares of q, k1, k2, k3, then k1k2, k1k3, k2k3, qk1, qk2, qk3
        float a[10];
        auto dot = [&](const int i, const int j) MOE_INL { return fmaf(z[i], z[j], z[i + 1]*z[j + 1]); };
#pragma unroll
        for (int i = 0; i < 4; i++) {
            a[i] = dot(2*i, 2*i);
        }
        a[4] = dot(2, 4); a[5] = dot(2, 6); a[6] = dot(4, 6);
        a[7] = dot(0, 2); a[8] = dot(0, 4); a[9] = dot(0, 6);
        gdp_sum64(a);
        float n[4], g[6];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            n[i] = gdp_rsq(__int_as_float(__builtin_amdgcn_readlane(__float_as_int(a[i]), 63)) + 1e-6f);
        }
#pragma unroll
        for (int i = 0; i < 6; i++) {
            g[i] = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(a[4 + i]), 63));
        }
        gdp_store(rec + lane*16, (moe_i4) { gdp_half2(z[2]*n[1], z[3]*n[1]), gdp_half2(z[4]*n[2], z[5]*n[2]),
                                            gdp_half2(z[6]*n[3], z[7]*n[3]), gdp_half2(z[0]*n[0], z[1]*n[0]) });
        gdp_store(rec + 1024 + lane*8, (moe_i2) { gdp_half2(z[8], z[9]), gdp_half2(z[10], 0.0f) });
        // softplus, times its factor
        const float u = al + db, sp = (u > 0.0f ? u : 0.0f) + log1pf(expf(-fabsf(u)));
        const float e = expf(g_min < 0.0f ? fminf(fmaxf(sp*da, g_min), 0.0f) : sp*da);
        if (lane == 0) {
            typedef float f4 __attribute__((ext_vector_type(4)));
            gdp_store(cf,      (f4) { g[0]*n[1]*n[2], g[1]*n[1]*n[3], g[2]*n[2]*n[3], g[3]*n[0]*n[1] });
            gdp_store(cf + 16, (f4) { g[4]*n[0]*n[2], g[5]*n[0]*n[3], e, 0.0f });
            gdp_store(cf + 32, (f4) { gdp_sigmoid(bl[0]), gdp_sigmoid(bl[1]), gdp_sigmoid(bl[2]), 0.0f });
        }
        rec += (size_t) GDP_REC;
        cf  += (size_t) GDP_CF;
    }
    if (c == nc - 1) {
        auto keep = [&](const int i, const uint32_t ch) MOE_INL {
            char * o = (char *) GDP_ARG(r_out) + ch*12;
            gdp_store(o, (moe_i2) { __float_as_int(x[i][0]), __float_as_int(x[i][1]) });
            gdp_store(o + 8, x[i][2]);
        };
        each([&](const int i, const uint32_t ch) MOE_INL { keep(i, ch); keep(i + 1, ch + 1); });
#pragma unroll
        for (int r = 0; r < 3; r++) {
            keep(8 + r, GDP_H*(GDP_D*4 + GDP_V*r) + ov/4);
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

// The state. A wave keeps eight columns of a head in registers for all tokens, eight lanes to a column. The products of the
// three keys and of the query with the state are taken before the updates and corrected with the products of the vectors
#define GDP_AHEAD 4 // tokens in registers
static __global__ void __attribute__((amdgpu_num_vgpr(256))) __launch_bounds__(64) gdp_state(const ggml_cuda_gdp_args) {
#if defined(GGML_USE_HIP) && defined(GCN)
    GDP_KARGS;
    const uint32_t lane = threadIdx.x, h = blockIdx.x, part = lane & 7, col = blockIdx.y*8 + (lane >> 3), T = GDP_ARG(T);
    const uint32_t so = ((h*GDP_V + col)*GDP_D + part*2)*4; // pairs of keys part + 8*i: four lanes read a cache line
    float S[16];
    {
        const moe_gptr s = (moe_gptr) GDP_ARG(s) + so;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const moe_i2 a = moe_gload<moe_i2>(s + i*64);
            S[2*i]     = __int_as_float(a.x);
            S[2*i + 1] = __int_as_float(a.y);
        }
    }
    moe_i4 R[GDP_AHEAD][8]; // [token][pair of keys][vector]
    moe_i2 V[GDP_AHEAD];
    moe_gptr rb = (moe_gptr) GDP_ARG(rec) + (size_t) (h*T*GDP_REC);
    moe_sptr cb = (moe_sptr) (uintptr_t) GDP_ARG(cf) + (size_t) (h*T*GDP_CF);
    uint32_t ok = part*16, ov = 1024 + col*8;
    asm volatile("" : "+v"(ok), "+v"(ov));
    uint32_t tl = 0; // token to load
    auto load = [&](const int j) MOE_INL {
        const moe_gptr b = rb + (size_t) (min(tl, T - 1)*GDP_REC);
#pragma unroll
        for (int i = 0; i < 8; i++) {
            R[j][i] = moe_gload<moe_i4>(b + ok + i*128);
        }
        V[j] = moe_gload<moe_i2>(b + ov);
        tl++;
        __builtin_amdgcn_sched_barrier(0);
    };
#pragma unroll
    for (int j = 0; j < GDP_AHEAD; j++) {
        load(j);
    }
    typedef int i12 __attribute__((ext_vector_type(16), aligned(4)));
    i12 c = moe_sload_now<i12>(cb);
    char * yb = (char *) GDP_ARG(y) + (size_t) ((h*GDP_V + col)*4);
    float keep = 0.0f;
#pragma unroll 1
    for (uint32_t t = 0; t < T;) {
#pragma unroll
        for (int j = 0; j < GDP_AHEAD; j++) {
            if (t >= T) {
                break;
            }
            float d[4] = {};
#pragma unroll
            for (int i = 0; i < 8; i++) {
#pragma unroll
                for (int v = 0; v < 4; v++) {
                    d[v] = gdp_mix<1>(gdp_mix<0>(d[v], R[j][i][v], S[2*i]), R[j][i][v], S[2*i + 1]);
                }
            }
            gdp_sum8(d);
            const auto  f  = [&](const int i) MOE_INL { return __int_as_float(c[i]); };
            const float e  = f(6);
            const float u1 = gdp_mix<0>(-d[0]*e, V[j].x, 1.0f)*f(8);
            const float u2 = gdp_mix<1>(-fmaf(u1, f(0), d[1]*e), V[j].x, 1.0f)*f(9);
            const float u3 = gdp_mix<0>(-fmaf(u2, f(2), fmaf(u1, f(1), d[2]*e)), V[j].y, 1.0f)*f(10);
            const float o  = fmaf(u3, f(5), fmaf(u2, f(4), fmaf(u1, f(3), d[3]*e)));
#pragma unroll
            for (int i = 0; i < 8; i++) {
                float a = S[2*i]*e, b = S[2*i + 1]*e;
                a = gdp_mix<0>(a, R[j][i].x, u1); b = gdp_mix<1>(b, R[j][i].x, u1);
                a = gdp_mix<0>(a, R[j][i].y, u2); b = gdp_mix<1>(b, R[j][i].y, u2);
                S[2*i]     = gdp_mix<0>(a, R[j][i].z, u3);
                S[2*i + 1] = gdp_mix<1>(b, R[j][i].z, u3);
            }
            __builtin_amdgcn_sched_barrier(0);
            load(j);
            // each of the eight lanes of a column stores one token
            keep = (t & 7) == part ? o*0.0883883476f : keep;
            const uint32_t at = (t & ~7u) + part;
            if (((t & 7) == 7 || t + 1 == T) && at < T) {
                gdp_store(yb + (size_t) (at*(GDP_H*GDP_V*4)), keep);
            }
            t++;
            cb += (size_t) GDP_CF;
            c = moe_sload_now<i12>(cb); // one past the end is allocated
        }
    }
    char * o = (char *) GDP_ARG(s_out) + so;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        gdp_store(o + i*64, (moe_i2) { __float_as_int(S[2*i]), __float_as_int(S[2*i + 1]) });
    }
#else
    NO_DEVICE_CODE;
#endif
}

#if defined(GGML_USE_HIP)
size_t ggml_cuda_gdp_plan(ggml_cuda_gdp_args & a, char * mem) {
    a.nc = std::min(a.T, 40);
    const size_t n = (size_t) GDP_H*a.T;
    a.rec = mem;
    a.cf  = mem + n*GDP_REC;
    return n*GDP_REC + (n + 1)*GDP_CF;
}

void ggml_cuda_gdp_run(const ggml_cuda_gdp_args & a, cudaStream_t stream) {
    gdp_mix_tokens<<<dim3(GDP_H, a.nc), 64, 0, stream>>>(a);
    gdp_state<<<dim3(GDP_H, GDP_V/8), 64, 0, stream>>>(a);
}
#endif
