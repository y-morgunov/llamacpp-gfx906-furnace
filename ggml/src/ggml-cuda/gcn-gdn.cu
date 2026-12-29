#include "gcn-gdn.cuh"
#include "gcn-gdp-kernel.cuh"

#include <algorithm>

#if defined(GGML_USE_HIP) && defined(GCN)
typedef const __attribute__((address_space(4))) ggml_cuda_gdn_args * gdn_kargs;
#define GDN_ARG(f) (*(const volatile __attribute__((address_space(4))) decltype(ggml_cuda_gdn_args::f) *) &ka->f)
#define GDN_KARGS const gdn_kargs ka = (gdn_kargs) __builtin_amdgcn_kernarg_segment_ptr()
#define GDN_U(x) ((uint32_t) __builtin_amdgcn_readfirstlane((int) (x)))
// base in scalar registers plus a 32-bit offset: the extension of the offset must stay next to the access
#define GDN_OPAQUE_V(x) asm volatile("" : "+v"(x))
typedef float gdn_f4 __attribute__((ext_vector_type(4)));

// places of the scalars of four tokens, those of token j in whole fours
#define GDN_CF_AT(j)    ((j) == 0 ? 0 : 8*(j) - 4)
#define GDN_CF_D(j)     (GDN_CF_AT(j))               // decay from the first token to j
#define GDN_CF_B(j)     (GDN_CF_AT(j) + 1)           // beta
#define GDN_CF_KQ(i, j) (GDN_CF_AT(j) + 2 + (i))     // i <= j: k_i q_j times the decay after i up to j
#define GDN_CF_KK(i, j) (GDN_CF_AT(j) + 3 + (j) + (i)) // i < j: the same with k_j
#define GDN_CF_E(i)     (29 + (i))                   // decay after i up to the last token
#endif

// Convolution, silu and norms. A wave per head of k and chunk of tokens; a lane has a pair of q, of k and of two heads of v
static __global__ void __attribute__((amdgpu_num_vgpr(256))) __launch_bounds__(64) gdn_mix_tokens(const ggml_cuda_gdn_args) {
#if defined(GGML_USE_HIP) && defined(GCN)
    GDN_KARGS;
    const uint32_t lane = threadIdx.x, h = blockIdx.x, c = blockIdx.y, T = GDN_ARG(T), nb = GDN_ARG(nb), nc = GDN_ARG(nc);
    const int      b0 = nb*c/nc, b1 = nb*(c + 1)/nc;
    constexpr int  N = 8;
    const uint32_t ch[4] = { h*GDN_D + lane*2, (GDN_HK + h)*GDN_D + lane*2, (2*GDN_HK + h)*GDN_D + lane*2, (3*GDN_HK + h)*GDN_D + lane*2 };
    if (h == 0 && c == 0) {
        gdp_store((char *) GDN_ARG(flag) + lane*16, (moe_i4) { 0, 0, 0, 0 });
    }

    float w[N][4], x[N][3], y[N];
    int   gl[2], bl[2]; // logs of the decay and betas of the two heads of v
    const uint32_t rc = GDN_ARG(rc)*4, rt = GDN_ARG(rt)*4;
    {
        const moe_gptr wb = (moe_gptr) GDN_ARG(w), rb = (moe_gptr) GDN_ARG(r);
#pragma unroll
        for (int i = 0; i < N; i++) {
            const uint32_t k = ch[i >> 1] + (i & 1);
            const moe_i4   a = moe_gload<moe_i4>(wb + k*16);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                w[i][j] = __int_as_float(a[j]);
            }
#pragma unroll
            for (int j = 0; j < 3; j++) {
                x[i][j] = moe_gload<float>(rb + (k*rc + j*rt));
            }
        }
    }
    // offsets the compiler knows nothing about, or it keeps an address of every access in registers
    uint32_t ox[4] = { ch[0]*4, ch[1]*4, ch[2]*4, ch[3]*4 }, ok = lane*8, ov = lane*32, oc = 0;
    asm volatile("" : "+v"(ox[0]), "+v"(ox[1]), "+v"(ox[2]), "+v"(ox[3]), "+v"(ok), "+v"(ov), "+v"(oc));
    const moe_gptr xb = (moe_gptr) GDN_ARG(x);
    const uint32_t sx = GDN_ARG(sx)*4;
    auto load = [&](const int t) MOE_INL {
        moe_gptr p = xb + (size_t) ((uint64_t) (uint32_t) min(t, (int) T - 1)*sx);
        MOE_OPAQUE(p);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            GDN_OPAQUE_V(ox[i]);
            const moe_i2 a = moe_gload<moe_i2>(p + ox[i]);
            y[2*i]     = __int_as_float(a.x);
            y[2*i + 1] = __int_as_float(a.y);
        }
    };
    char * kq = GDN_ARG(kq) + (size_t) ((h*nb + b0)*4096), * vo = GDN_ARG(v) + (size_t) ((h*nb + b0)*2048), * cf = GDN_ARG(cf) + (size_t) ((h*nb + b0)*GDN_CF);
    const size_t   v2 = GDN_HK*nb*2048, cf2 = GDN_HK*nb*GDN_CF;
    const moe_sptr gb = (moe_sptr) (uintptr_t) GDN_ARG(g), bb = (moe_sptr) (uintptr_t) GDN_ARG(b);

    auto load_gb = [&](const int t) MOE_INL {
        const size_t o = ((uint32_t) min(t, (int) T - 1)*GDN_HV + h)*4;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            gl[i] = moe_sload_now<int>(gb + o + (size_t) (i*GDN_HK*4));
            bl[i] = moe_sload_now<int>(bb + o + (size_t) (i*GDN_HK*4));
        }
    };

    int t = max(4*b0 - 3, 0);
    load(t);
    auto shift = [&]() MOE_INL {
#pragma unroll
        for (int i = 0; i < N; i++) {
            x[i][0] = x[i][1];
            x[i][1] = x[i][2];
            x[i][2] = y[i];
        }
    };
#pragma unroll 1
    for (; t < 4*b0; t++) {
        shift();
        load(t + 1);
    }
    load_gb(t);
#pragma unroll 1
    for (int b = b0; b < b1; b++) {
        MOE_OPAQUE(kq);
        MOE_OPAQUE(vo);
        MOE_OPAQUE(cf);
        float K[4][2], V[4][4], e[2][4]; // keys of the tokens before, values, decays
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float z[N];
#pragma unroll
            for (int i = 0; i < N; i++) {
                z[i] = fmaf(w[i][3], y[i], fmaf(w[i][2], x[i][2], fmaf(w[i][1], x[i][1], w[i][0]*x[i][0])));
            }
            const bool in = t < (int) T;
            shift();
            __builtin_amdgcn_sched_barrier(0);
            load(t + 1);
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < N; i++) {
                z[i] *= gdp_sigmoid(z[i]);
            }
            float be[2];
#pragma unroll
            for (int i = 0; i < 2; i++) {
                e[i][j] = in ? gdp_exp2(1.44269504f*__int_as_float(gl[i])) : 1.0f;
                be[i]   = in ? __int_as_float(bl[i]) : 0.0f;
            }
            load_gb(t + 1);
            // squares, k_j q_j, then the keys before with k_j and q_j
            float a[10] = {};
            a[0] = fmaf(z[0], z[0], z[1]*z[1]);
            a[1] = fmaf(z[2], z[2], z[3]*z[3]);
            a[2] = fmaf(z[0], z[2], z[1]*z[3]);
#pragma unroll
            for (int i = 0; i < j; i++) {
                a[3 + i] = fmaf(K[i][0], z[2], K[i][1]*z[3]);
                a[6 + i] = fmaf(K[i][0], z[0], K[i][1]*z[1]);
            }
            gdp_sum64(a);
#pragma unroll
            for (int i = 0; i < 10; i++) {
                a[i] = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(a[i]), 63));
            }
            const float eps = GDN_ARG(eps), nq = gdp_rsq(a[0] + eps), nk = gdp_rsq(a[1] + eps);
            K[j][0] = z[2]*nk;
            K[j][1] = z[3]*nk;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                V[i][j] = z[4 + i];
            }
            GDN_OPAQUE_V(ok);
            gdp_store(kq + (size_t) (j*1024) + ok,       (moe_i2) { __float_as_int(K[j][0]), __float_as_int(K[j][1]) });
            gdp_store(kq + (size_t) (j*1024 + 512) + ok, (moe_i2) { __float_as_int(z[0]*nq), __float_as_int(z[1]*nq) });
#pragma unroll
            for (int v = 0; v < 2; v++) {
                float d = 1.0f; // decay after i up to j
                float C[32] = {};
                C[GDN_CF_B(j)]     = be[v];
                C[GDN_CF_KQ(j, j)] = a[2]*nk*nq;
#pragma unroll
                for (int i = j - 1; i >= 0; i--) {
                    d *= e[v][i + 1];
                    C[GDN_CF_KK(i, j)] = d*a[3 + i]*nk;
                    C[GDN_CF_KQ(i, j)] = d*a[6 + i]*nq;
                    if (j == 3) {
                        C[GDN_CF_E(i)] = d;
                    }
                }
                C[GDN_CF_D(j)] = d*e[v][0];
                if (lane == 0) {
                    GDN_OPAQUE_V(oc);
#pragma unroll
                    for (int i = GDN_CF_AT(j); i < (j == 3 ? 32 : GDN_CF_AT(j + 1)); i += 4) {
                        gdp_store(cf + (v ? cf2 : (size_t) 0) + (size_t) (i*4) + oc, (gdn_f4) { C[i], C[i + 1], C[i + 2], C[i + 3] });
                    }
                }
            }
            t++;
            __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int v = 0; v < 2; v++) {
#pragma unroll
            for (int i = 0; i < 2; i++) {
                GDN_OPAQUE_V(ov);
                gdp_store(vo + (v ? v2 : (size_t) 0) + (size_t) (i*16) + ov, (gdn_f4) { V[2*v + i][0], V[2*v + i][1], V[2*v + i][2], V[2*v + i][3] });
            }
        }
        kq += (size_t) 4096;
        vo += (size_t) 2048;
        cf += (size_t) GDN_CF;
    }
    if (c == nc - 1) { // the last inputs for the next batch
        char * o = (char *) GDN_ARG(r_out);
#pragma unroll
        for (int j = 0; j < 3; j++) {
            load(T - 3 + j);
#pragma unroll
            for (int i = 0; i < N; i++) {
                gdp_store(o + ((ch[i >> 1] + (i & 1))*rc + j*rt), y[i]);
            }
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

#if defined(GGML_USE_HIP) && defined(GCN)
// Lane i of quad j of a row of 16 has column 4*row + i and the keys 32*j.. of it, S[r][m]: key 32*j + 16*(r/4) + 4*m + r%4.
// The keys of a vector are spread over the quad, k[r] of lane m is that of S[r][m], and reach the products through dpp
#define GDN_MAC(d, k, s, m) "v_fmac_f32_dpp %" #d ", %" #k ", %" #s " quad_perm:[" #m "," #m "," #m "," #m "] row_mask:0xf bank_mask:0xf\n"
static __device__ __forceinline__ void gdn_dot(float & d, const float (&k)[8], const float (&S)[8][4]) {
#pragma unroll
    for (int r = 0; r < 8; r++) {
        asm(GDN_MAC(0, 1, 2, 0) GDN_MAC(0, 1, 3, 1) GDN_MAC(0, 1, 4, 2) GDN_MAC(0, 1, 5, 3)
            : "+v"(d) : "v"(k[r]), "v"(S[r][0]), "v"(S[r][1]), "v"(S[r][2]), "v"(S[r][3]));
    }
}
static __device__ __forceinline__ void gdn_add(float (&S)[4], const float k, const float u) {
    asm(GDN_MAC(0, 4, 5, 0) GDN_MAC(1, 4, 5, 1) GDN_MAC(2, 4, 5, 2) GDN_MAC(3, 4, 5, 3)
        : "+v"(S[0]), "+v"(S[1]), "+v"(S[2]), "+v"(S[3]) : "v"(k), "v"(u));
}
// sums over the four quads of a row
static __device__ __forceinline__ void gdn_sum(float (&a)[4]) {
    asm("s_nop 1\n" GDP_DPP4("row_ror:8", "0xf") GDP_DPP4("row_ror:4", "0xf") : "+v"(a[0]), "+v"(a[1]), "+v"(a[2]), "+v"(a[3]));
}
#endif

// The state. A wave keeps 16 columns of a head in registers and takes four tokens at a time: the products of their keys and
// queries with the state before them, corrected with the products of the vectors. 256 blocks of columns are cut into equal
// shares for 240 waves: a wave does the first tokens of a block at its start or the last ones at its end, those after the wave
// of the first tokens has raised the flag
static __global__ void __attribute__((amdgpu_num_vgpr(256))) __launch_bounds__(256) gdn_state(const ggml_cuda_gdn_args) {
#if defined(GGML_USE_HIP) && defined(GCN)
    GDN_KARGS;
    const uint32_t lane = threadIdx.x & 63, part = (lane >> 2) & 3, m = lane & 3, cl = (lane >> 4)*4 + m;
    const uint32_t wave = GDN_U(threadIdx.x >> 6), wk = GDN_WAVES - 1 - (blockIdx.x*4 + wave);
    const uint32_t nb = GDN_ARG(nb), T = GDN_ARG(T), share = GDN_ARG(share);
    const uint32_t end = min((wk + 1)*share, 256*nb);
    uint32_t ko = part*128 + m*16, vo = cl*16, yo = (cl + part*(GDN_HV*GDN_D))*4;
    asm volatile("" : "+v"(ko), "+v"(vo), "+v"(yo)); // or the compiler keeps whole addresses in registers
    const moe_gptr kq = (moe_gptr) GDN_ARG(kq), vb = (moe_gptr) GDN_ARG(v);
    char * const   yb = (char *) GDN_ARG(y);

    float S[8][4], K[2][4][8], Q[2][4][8], V[2][4];
#pragma unroll 1
    for (uint32_t pos = wk*share; pos < end;) {
        const uint32_t job = pos/nb, p0 = job*nb;
        const uint32_t cut = (p0/share + 1)*share - p0; // where the shares cut this block, nb or more: nowhere
        const uint32_t to  = min(end, p0 + nb);
        const bool     split = cut < nb, last = !split || pos == p0; // last: this part has the last tokens
        uint32_t       b = !split ? pos - p0 : last ? nb - cut : 0;
        const uint32_t n = to - pos, be = b + n;
        const uint32_t hk = job >> 4, hv = hk + ((job >> 3) & 1)*GDN_HK, c0 = (job & 7)*16, col = c0 + cl;
        const uint32_t so = ((hv*GDN_D + col)*GDN_D + part*32)*4;
        uint32_t * const flag = GDN_ARG(flag) + job;
        if (split && last) {
            for (int i = 0; i < (1 << 20) && __hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == 0; i++) { // never for ever
                __builtin_amdgcn_s_sleep(8);
            }
        }
        {
            const moe_gptr s = (moe_gptr) (split && last ? (const float *) GDN_ARG(s_out) : GDN_ARG(s)) + so;
#pragma unroll
            for (int i = 0; i < 8; i++) { // keys 16*(i/4) + 4*(i%4)
                const moe_i4 a = moe_gload<moe_i4>(s + i*16);
#pragma unroll
                for (int r = 0; r < 4; r++) {
                    S[(i >> 2)*4 + r][i & 3] = __int_as_float(a[r]);
                }
            }
        }
        if (b == 0 && GDN_ARG(n_rep) != nullptr) {
            const int nr = moe_sload<int>((moe_sptr) (uintptr_t) GDN_ARG(n_rep)), P = GDN_ARG(P);
#pragma unroll 1
            for (int t = 0; t < nr; t++) {
                const float e  = gdp_exp2(1.44269504f*__int_as_float(moe_sload<int>((moe_sptr) (uintptr_t) GDN_ARG(pgb) + (size_t) ((t*GDN_HV + hv)*4))));
                const float be = __int_as_float(moe_sload<int>((moe_sptr) (uintptr_t) GDN_ARG(pgb) + (size_t) (((P + t)*GDN_HV + hv)*4)));
                const moe_gptr kp = (moe_gptr) GDN_ARG(pk) + (size_t) ((t*GDN_HK + hk)*GDN_D*4) + ko;
                float k[8], d[4] = {};
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    const moe_i4 a = moe_gload<moe_i4>(kp + i*64);
#pragma unroll
                    for (int r = 0; r < 4; r++) {
                        k[4*i + r] = __int_as_float(a[r]);
                    }
                }
                const float v = moe_gload<float>((moe_gptr) GDN_ARG(pv) + (size_t) (((t*GDN_HV + hv)*GDN_D)*4) + col*4);
                gdn_dot(d[0], k, S);
                gdn_sum(d);
                const float u = (v - d[0]*e)*be;
#pragma unroll
                for (int r = 0; r < 8; r++) {
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        S[r][i] *= e;
                    }
                    gdn_add(S[r], k[r], u);
                }
            }
        }

        const moe_gptr kb = kq + (size_t) (hk*nb*4096);
        const moe_gptr vj = vb + (size_t) (hv*nb*2048 + c0*16);
        const moe_sptr cb = (moe_sptr) (uintptr_t) GDN_ARG(cf) + (size_t) (hv*nb*GDN_CF);
        char * const   yj = yb + (size_t) ((hv*GDN_D + c0)*4);
        // vectors of token j of four. Spread over the products: a queue of loads would hold up the arithmetic
        auto load = [&](const int u, const uint32_t b, const int j, const bool q) MOE_INL {
            moe_gptr k = kb + (size_t) (min(b, nb - 1)*4096);
            MOE_OPAQUE(k);
            GDN_OPAQUE_V(ko);
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const moe_i4 a = moe_gload<moe_i4>(k + (size_t) (j*1024 + (q ? 512 : 0) + i*64) + ko);
#pragma unroll
                for (int r = 0; r < 4; r++) {
                    (q ? Q : K)[u][j][4*i + r] = __int_as_float(a[r]);
                }
            }
            __builtin_amdgcn_sched_barrier(0);
        };
        auto load_v = [&](const int u, const uint32_t b) MOE_INL {
            moe_gptr v = vj + (size_t) (min(b, nb - 1)*2048);
            MOE_OPAQUE(v);
            GDN_OPAQUE_V(vo);
            const moe_i4 a = moe_gload<moe_i4>(v + vo);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                V[u][j] = __int_as_float(a[j]);
            }
        };
#pragma unroll
        for (int j = 0; j < 4; j++) {
            load(0, b, j, false);
            load(0, b, j, true);
        }
        load_v(0, b);
        moe_i16 s0 = moe_sload_now<moe_i16>(cb + (size_t) (b*GDN_CF)), s1 = moe_sload_now<moe_i16>(cb + (size_t) (b*GDN_CF + 64));
#pragma unroll 1
        while (b < be) {
#pragma unroll
            for (int u = 0; u < 2; u++) {
                if (b >= be) {
                    break;
                }
                auto cf = [&](const int i) MOE_INL { return __int_as_float(i < 16 ? s0[i] : s1[i - 16]); };
                float d[4] = {}, f[4] = {};
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    load(1 - u, b + 1, j, false);
                    gdn_dot(d[j], K[u][j], S);
                    load(1 - u, b + 1, j, true);
                    gdn_dot(f[j], Q[u][j], S);
                    __builtin_amdgcn_sched_barrier(0);
                }
                gdn_sum(d);
                gdn_sum(f);
                float z[4], o = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    float a = d[j]*cf(GDN_CF_D(j));
#pragma unroll
                    for (int i = 0; i < j; i++) {
                        a = fmaf(z[i], cf(GDN_CF_KK(i, j)), a);
                    }
                    z[j] = (V[u][j] - a)*cf(GDN_CF_B(j));
                    float q = f[j]*cf(GDN_CF_D(j));
#pragma unroll
                    for (int i = 0; i <= j; i++) {
                        q = fmaf(z[i], cf(GDN_CF_KQ(i, j)), q);
                    }
                    o = part == j ? q : o;
                }
#pragma unroll
                for (int j = 0; j < 3; j++) {
                    z[j] *= cf(GDN_CF_E(j));
                }
                asm volatile("" :: "s"(s0), "s"(s1)); // the unused ones too, or their registers are taken and wait for the load
                float dc = cf(GDN_CF_D(3));
                asm volatile("" : "+v"(dc), "+v"(o), "+v"(z[0]), "+v"(z[1]), "+v"(z[2]), "+v"(z[3])); // the old scalars are done with
                __builtin_amdgcn_sched_barrier(0);
                {
                    moe_sptr c = cb + (size_t) (min(b + 1, nb - 1)*GDN_CF);
                    MOE_OPAQUE(c);
                    s0 = moe_sload_now<moe_i16>(c);
                    s1 = moe_sload_now<moe_i16>(c + 64);
                }
                if (4*b + part < T) {
                    char * y = yj + (size_t) ((uint64_t) (4*b)*(GDN_HV*GDN_D*4));
                    MOE_OPAQUE(y);
                    GDN_OPAQUE_V(yo);
                    gdp_store(y + yo, o*0.0883883476f);
                }
                load_v(1 - u, b + 1);
                __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for (int r = 0; r < 8; r++) {
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        S[r][i] *= dc;
                    }
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        gdn_add(S[r], K[u][j][r], z[j]);
                    }
                }
                asm volatile("" :: "v"(V[u][0]), "v"(V[u][1]), "v"(V[u][2]), "v"(V[u][3])); // as above
                b++;
            }
        }
        char * o = (char *) GDN_ARG(s_out) + so;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const int r = (i >> 2)*4;
            gdp_store(o + i*16, (gdn_f4) { S[r][i & 3], S[r + 1][i & 3], S[r + 2][i & 3], S[r + 3][i & 3] });
        }
        if (split && !last) {
            __atomic_signal_fence(__ATOMIC_SEQ_CST);
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            if (lane == 0) {
                __hip_atomic_store(flag, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        pos = to;
    }
#else
    NO_DEVICE_CODE;
#endif
}

#if defined(GGML_USE_HIP)
size_t ggml_cuda_gdn_plan(ggml_cuda_gdn_args & a, char * mem) {
    a.nb    = (a.T + 3)/4;
    a.nc    = std::min(a.nb, GDN_WAVES/GDN_HK);
    a.share = (256*a.nb + GDN_WAVES - 1)/GDN_WAVES;
    const size_t nb = a.nb;
    a.kq   = mem;
    a.v    = a.kq + nb*GDN_HK*4096;
    a.cf   = a.v  + nb*GDN_HV*2048;
    a.flag = (uint32_t *) (a.cf + nb*GDN_HV*GDN_CF);
    return nb*(GDN_HK*4096 + GDN_HV*(2048 + GDN_CF)) + 1024;
}

void ggml_cuda_gdn_run(const ggml_cuda_gdn_args & a, cudaStream_t stream) {
    gdn_mix_tokens<<<dim3(GDN_HK, a.nc), 64, 0, stream>>>(a);
    gdn_state<<<dim3(GDN_WAVES/4), 256, 0, stream>>>(a);
}
#endif
