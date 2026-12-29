#include "gcn-n6.cuh"
#include "gcn-gdp-kernel.cuh"
#include "gcn-nsp.cuh"
#include "gcn-vm-kernel.cuh"
#include "repack-gcn.cuh"
#include "ggml-backend-impl.h"

#include <memory>
#include <vector>

#define N6_E    3072
#define N6_F    4096  // hidden values of an expert
#define N6_D    12288 // of a dense FFN
#define N6_R    768   // routed width
#define N6_NEXP 512
#define N6_USED 10
#define N6_Y    18528 // outputs of the input projections of the delta net
#define N6_NB   60    // blocks
#define N6_NM   48    // of the residual, 64 values each
#define N6_SLOT 40    // partial sums of 64 outputs of the experts

// a quantized vector: int8, scales of 32 values, sums of squares of 64
static constexpr size_t n6_xs(const int K) { return (size_t) K + K/8 + 256; }
static constexpr size_t N6_GU = (N6_R/64)*2176, N6_GD = (N6_F/64)*2176 + 768; // rows of the expert matrices by 64, see mx_group()

enum : size_t { // exchange, bytes
    N6_XA  = 0,
    N6_XM  = N6_XA  + N6_MAXT*n6_xs(N6_E),
    N6_XMF = N6_XM  + N6_MAXT*n6_xs(N6_E),      // floats
    N6_XG  = N6_XMF + N6_MAXT*N6_E*4,
    N6_XF  = N6_XG  + N6_MAXT*n6_xs(1536),
    N6_XL  = N6_XF  + N6_MAXT*n6_xs(N6_E),      // scales of 64 values
    N6_XR  = N6_XL  + N6_MAXT*n6_xs(N6_R),
    N6_XH  = N6_XR  + N6_MAXT*n6_xs(N6_R),
    N6_YA  = N6_XH  + N6_MAXT*n6_xs(N6_D),
    N6_LG  = N6_YA  + N6_MAXT*N6_Y*4,
    N6_SEL = N6_LG  + N6_MAXT*N6_NEXP*4,        // experts and their weights
    N6_HE  = N6_SEL + 512,                      // hidden values of the experts, scales of 64
    N6_DS  = N6_HE  + N6_MAXT*N6_USED*(N6_F + 256),
    N6_O   = N6_DS  + N6_MAXT*(N6_R/64)*N6_SLOT*256,
    N6_U1  = N6_O   + N6_MAXT*N6_E*4,
    N6_U2  = N6_U1  + N6_MAXT*N6_E*4,
    N6_SZ  = N6_U2  + N6_MAXT*N6_E*4,
};

#if defined(GGML_USE_HIP) && defined(GCN)
#define N6_L __attribute__((address_space(3)))
#define N6_G __attribute__((address_space(1)))
#define N6_NONE 0xFFFFFF00u
#define N6_LDS (60*1024)
#ifndef N6_ONLY
#define N6_IF(x)
#else
enum { HEAD = 1, SEL = 2, UP = 4, DOWN = 8, ROUT = 16, HIDD = 32, HID = 64, ROUTER = 128, DSH = 256, DFF = 512, LU = 1024, WO = 2048, M1 = 4096 }; // debugging: the stages to compile
#define N6_IF(x) if constexpr ((N6_ONLY) & x)
#endif
enum : int { // LDS
    N6_L_S = 0,                         // streams [T][3][64]
    N6_L_I = N6_L_S + N6_MAXT*768,      // experts [T][10], weights [T][10]
    N6_L_A = N6_L_I + N6_MAXT*80,       // factors of the norms [T]
    N6_L_W = 3584,                      // work area
};
// a stage is a function of its own: registers are allocated for it alone
#define N6_FN static __device__ __attribute__((noinline))
typedef N6_L char * n6_lds;
typedef N6_G char * n6_gp;
typedef const VM_C ggml_cuda_n6_args  * n6_ka;
typedef const VM_C ggml_cuda_n6_layer * n6_la;
static __device__ __forceinline__ N6_G char * n6_base(const n6_ka a) { uint64_t p = (uint64_t) a->x; asm volatile("" : "+s"(p)); return (N6_G char *) p; }

// asm: what is computed from them stays in its stage, and not in a register for the whole program
static __device__ __forceinline__ int n6_tid() { int t = threadIdx.x; asm volatile("" : "+v"(t)); return t; }
static __device__ __forceinline__ int n6_bid() { int b = blockIdx.x; asm volatile("" : "+s"(b)); return b; }
// arguments of a stage come in vector registers
template <typename V> static __device__ __forceinline__ V n6_u(const V v) {
    if constexpr (sizeof(V) == 8) {
        const uint64_t q = (uint64_t) v;
        return (V) ((uint64_t) (uint32_t) __builtin_amdgcn_readfirstlane((int) q) | (uint64_t) (uint32_t) __builtin_amdgcn_readfirstlane((int) (q >> 32)) << 32);
    } else if constexpr (__is_pointer(V)) {
        return (V) (uint32_t) __builtin_amdgcn_readfirstlane((int) (uint32_t) v);
    } else {
        return (V) __builtin_amdgcn_readfirstlane((int) v);
    }
}
// a/b of uniform values is computed in vector registers, and all that follows from it would stay there
static __device__ __forceinline__ int n6_div(const int a, const int b) { return __builtin_amdgcn_readfirstlane(a/b); }
static __device__ __forceinline__ int n6_wave() { return __builtin_amdgcn_readfirstlane((int) (threadIdx.x >> 6)); }
template <typename V> static __device__ __forceinline__ V n6_ld(const n6_gp p) { return *(const N6_G V *) p; }
template <typename V> static __device__ __forceinline__ void n6_st(n6_gp p, const V v) { *(N6_G V *) p = v; }
template <typename V> static __device__ __forceinline__ N6_L V & n6_at(n6_lds p) { return *(N6_L V *) p; }
static __device__ __forceinline__ vm_u4 n6_ld16(__amdgpu_buffer_rsrc_t r, uint32_t vo, uint32_t so) { return __builtin_bit_cast(vm_u4, __builtin_amdgcn_raw_buffer_load_b128(r, vo, so, 0)); }
static __device__ __forceinline__ float n6_max32(float x) { x = vm_max16(x); return fmaxf(x, vm_swap16(x)); }
static __device__ __forceinline__ float n6_max64(float x) { x = n6_max32(x); return fmaxf(vm_lane(x, 0), vm_lane(x, 32)); }
static __device__ __forceinline__ float n6_sum32(float x) { x = vm_sum16(x); return x + vm_swap16(x); }
static __device__ __forceinline__ float n6_silu(const float x) { return x*gdp_sigmoid(x); }
static __device__ __forceinline__ float n6_act(const float x) { // (16 tanh(x/16))^2 of the positive ones
    const float y = 16.0f*tanhf(fmaxf(x, 0.0f)*0.0625f);
    return y*y;
}

// every block has arrived; false after a timeout: the results are lost, but the card goes on
static __device__ __forceinline__ void n6_bar(const n6_ka a, uint32_t & k, uint32_t & np) { // k: generation, the last one is kept in bar[2]
    k++;
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t * b = vm_sptr(a->bar), * c = b + (k & 1), * g = b + 2;
        if (vm_s_add(c, 1) == gridDim.x - 1) {
            vm_s_st2(c, 0, g, k);
        } else {
            uint32_t spin = 0;
            while ((int32_t) (vm_s_ld(g) - k) < 0) {
                __builtin_amdgcn_s_sleep(1);
                if ((++spin & 4095) == 0) {
                    volatile N6_G uint32_t * f = (volatile N6_G uint32_t *) a->abort;
                    if (spin > (3u << 20)) {
                        *f = k;
                    }
                    if (__builtin_amdgcn_readfirstlane(*f) != 0) {
                        break;
                    }
                }
            }
        }
        if (blockIdx.x == 0 && a->prof) {
            *(volatile N6_G uint64_t *) (a->prof + np) = __builtin_readcyclecounter();
        }
    }
    np++;
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();
    __builtin_amdgcn_s_dcache_inv();
}

// ---------------------------------------------------------------- vectors

// 64 values of a vector, one per lane: int8 with a scale for 32 of them
static __device__ __forceinline__ void n6_put(n6_gp x, const int K, const int at, const float v, const bool ok) {
    const uint32_t lane = n6_tid() & 63;
    const float m = n6_max32(ok ? fabsf(v) : 0.0f), d = m*(1.0f/127.0f);
    const uint32_t w = moe_pack_quad(m > 0.0f ? (int) rintf(v*(127.0f/m)) : 0);
    if (ok && (lane & 3) == 0) {
        n6_st<uint32_t>(x + at + lane, w);
    }
    if (ok && (lane & 31) == 0) {
        n6_st<float>(x + K + (at + lane)/8, d);
    }
}
// a vector to LDS for all tokens: int8 [T][K], scales [T][K/32] times 1/rms if the vector has sums of squares
template <int K, int T, bool NORM>
static __device__ __forceinline__ void n6_get(const n6_gp x, n6_lds q, n6_lds s, const float eps) {
    const int tid = n6_tid(), lane = tid & 63, w = n6_wave();
#pragma unroll
    for (int t = 0; t < T; t++) {
        const n6_gp p = x + t*n6_xs(K);
        for (int i = tid; i < K/16; i += VM_NTH) {
            n6_at<vm_u4>(q + t*K + i*16) = n6_ld<vm_u4>(p + i*16);
        }
    }
    if (w < T) {
        const n6_gp p = x + w*n6_xs(K) + K;
        float g = 1.0f;
        if constexpr (NORM) {
            g = rsqrtf(vm_sum64(lane < K/64 ? n6_ld<float>(p + K/8 + (lane < K/64 ? lane : 0)*4) : 0.0f)*(1.0f/K) + eps);
        }
        for (int i = lane; i < K/32; i += 64) {
            n6_at<float>(s + (w*(K/32) + i)*4) = n6_ld<float>(p + i*4)*g;
        }
    }
}

// ---------------------------------------------------------------- matrices

struct n6_none { template <typename... A> __device__ __forceinline__ void operator()(A...) const {} };

// rows [r0, r1) of a repacked Q8_0 matrix, L lanes per row; a wave takes every eighth group of rows and keeps P parts of rows in flight
template <int K, int L, int T, class PUT>
static __device__ __forceinline__ void n6_rows(const uint64_t wp, const int M, const int r0, const int r1, const n6_lds xq, const n6_lds xs, const PUT & put) {
    constexpr int S = K/16/L, N = S > 4 ? 4 : S, Q = S/N, P = N > 3 ? 2 : 3, RG = 64/L;
    constexpr int SW = ggml_cuda_repack_nsp(K/32)*32, SD = SW/16;
    static_assert(Q*N == S, "steps");
    const int lane = n6_tid() & 63, w = n6_wave(), sub = lane/L, col = lane%L;
    const int ng = (r1 - r0 + RG - 1)/RG, nb = ng > w ? Q*((ng - w + 7) >> 3) : 0;
    const auto Rw = vm_rsrc(wp, (uint32_t) M*SW), Rd = vm_rsrc(wp + (uint64_t) M*SW, (uint32_t) M*SD);
    vm_u4    W[P][N];
    uint32_t D[P][N];
    auto row_of = [&](const int j) MOE_INL { return r0 + (w + 8*(j/Q))*RG + sub; };
    auto load = [&](const int p, const int j) MOE_INL {
        const int  row = row_of(j), q = j%Q;
        const bool ok  = row < r1;
        const uint32_t vo = ok ? row*SW + col*16 : N6_NONE, vd = ok ? row*SD + (col >> 1)*2 : N6_NONE;
#pragma unroll
        for (int n = 0; n < N; n++) {
            W[p][n] = n6_ld16(Rw, vo, (q*N + n)*L*16);
            D[p][n] = (uint32_t) (uint16_t) __builtin_amdgcn_raw_buffer_load_b16(Rd, vd, (q*N + n)*L, 0);
        }
    };
    float acc[T];
    auto comp = [&](const int p, const int j) MOE_INL {
        const int q = j%Q;
        if (q == 0) {
#pragma unroll
            for (int t = 0; t < T; t++) {
                acc[t] = 0.0f;
            }
        }
        const n6_lds xb = xq + q*N*L*16 + col*16, sb = xs + (q*N*L/2 + (col >> 1))*4;
#pragma unroll
        for (int n = 0; n < N; n++) {
            const float dw = vm_h2f(D[p][n]);
#pragma unroll
            for (int t = 0; t < T; t++) {
                const vm_u4 x = n6_at<vm_u4>(xb + t*K + n*L*16);
                int s;
                VM_DOT4Z(s, W[p][n].x, x.x);
                VM_DOT4 (s, W[p][n].y, x.y);
                VM_DOT4 (s, W[p][n].z, x.z);
                VM_DOT4 (s, W[p][n].w, x.w);
                acc[t] = fmaf((float) s*dw, n6_at<float>(sb + (t*(K/32) + n*L/2)*4), acc[t]);
            }
        }
        if (q == Q - 1) {
            const int row = row_of(j);
#pragma unroll
            for (int t = 0; t < T; t++) {
                const float v = L == 64 ? vm_sum64(acc[t]) : L == 32 ? n6_sum32(acc[t]) : vm_sum16(acc[t]);
                if (col == 0 && row < r1) {
                    put(t, row, v);
                }
            }
        }
    };
#pragma unroll
    for (int p = 0; p < P; p++) {
        if (p < nb) {
            load(p, p);
        }
    }
#pragma unroll 1
    for (int j = 0; j < nb; j += P) {
#pragma unroll
        for (int p = 0; p < P; p++) {
            if (j + p < nb) {
                comp(p, j + p);
                if (j + p + P < nb) {
                    load(p, j + p + P);
                }
            }
        }
    }
}

// rows of the router, F32; x: floats [T][3072]
template <int T, class PUT>
static __device__ __forceinline__ void n6_router(const uint64_t wp, const int r0, const int r1, const n6_lds x, const PUT & put) {
    constexpr int N = 4, Q = 3, P = 2;
    const int lane = n6_tid() & 63, w = n6_wave(), nr = r1 - r0, nb = nr > w ? Q*((nr - w + 7) >> 3) : 0;
    const auto R = vm_rsrc(wp, N6_NEXP*N6_E*4);
    vm_u4 W[P][N];
    auto load = [&](const int p, const int j) MOE_INL {
        const uint32_t so = (r0 + w + 8*(j/Q))*N6_E*4 + (j%Q)*4096;
#pragma unroll
        for (int n = 0; n < N; n++) {
            W[p][n] = n6_ld16(R, lane*16, so + n*1024);
        }
    };
    float acc[T];
    auto comp = [&](const int p, const int j) MOE_INL {
        const int q = j%Q;
#pragma unroll
        for (int t = 0; t < T; t++) {
            acc[t] = q == 0 ? 0.0f : acc[t];
#pragma unroll
            for (int n = 0; n < N; n++) {
                const vm_f4 v = n6_at<vm_f4>(x + t*N6_E*4 + (q*4 + n)*1024 + lane*16), y = __builtin_bit_cast(vm_f4, W[p][n]);
                acc[t] = fmaf(v.w, y.w, fmaf(v.z, y.z, fmaf(v.y, y.y, fmaf(v.x, y.x, acc[t]))));
            }
            if (q == Q - 1) {
                const float s = vm_sum64(acc[t]);
                if (lane == 0) {
                    put(t, r0 + w + 8*(j/Q), s);
                }
            }
        }
    };
#pragma unroll
    for (int p = 0; p < P; p++) {
        if (p < nb) {
            load(p, p);
        }
    }
#pragma unroll 1
    for (int j = 0; j < nb; j += P) {
#pragma unroll
        for (int p = 0; p < P; p++) {
            if (j + p < nb) {
                comp(p, j + p);
                if (j + p + P < nb) {
                    load(p, j + p + P);
                }
            }
        }
    }
}

// Expert matrices: 64 rows, one per lane, with 256 columns are a unit. at(i): place of the rows, part of the columns, activations and
// their scales, factor; sum(i, v): takes the products of unit i
struct n6_unit {
    uint32_t w, e;      // offsets of the codes and of the exponents
    moe_sptr x, s;
    float    f;
};
template <class AT, class SUM>
static __device__ __forceinline__ void n6_mx(const uint64_t wp, const int n, const AT & at, const SUM & sum) {
    constexpr int P = 2;
    const int lane = n6_tid() & 63;
    const auto R = vm_rsrc(wp, 0xFFFFFFFFu);
    uint32_t t0 = 0x030201FFu, t1 = 0xF3F7F904u, t2 = 0x0201FF00u, t3 = 0x0B0705FCu; // see mx_block in gcn-mx.cu
    asm volatile("" : "+v"(t0), "+v"(t1), "+v"(t2), "+v"(t3));
    vm_u4  W[P][8];
    moe_i2 E[P];
    auto load = [&](const int p, const int i) MOE_INL {
        const n6_unit u = at(i);
#pragma unroll
        for (int k = 0; k < 8; k++) {
            W[p][k] = n6_ld16(R, lane*16, u.w + k*1024);
        }
        E[p] = __builtin_bit_cast(moe_i2, __builtin_amdgcn_raw_buffer_load_b64(R, lane*8, u.e, 0));
    };
    auto code = [&](const uint32_t c) MOE_INL { return __builtin_amdgcn_perm(t1, t0, c) ^ __builtin_amdgcn_perm(t3, t2, c ^ 0x08080808u); };
    auto comp = [&](const int p, const int i) MOE_INL {
        const n6_unit u = at(i);
        const moe_i4 sc = moe_sload_now<moe_i4>(u.s);
        moe_i16 x = moe_sload_now<moe_i16>(u.x);
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            moe_i16 z = x;
            if (k < 3) {
                z = moe_sload_now<moe_i16>(u.x + (k + 1)*64);
            }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int c = 0; c < 2; c++) {
                const vm_u4 v = W[p][2*k + c];
                int s = 0;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const uint32_t lo = code(v[j] & 0x0F0F0F0Fu), hi = code((v[j] >> 4) & 0x0F0F0F0Fu);
                    asm("v_dot4_i32_i8 %0, %1, %2, %0" : "+v"(s) : "v"(lo), "s"(x[8*c + j]));
                    asm("v_dot4_i32_i8 %0, %1, %2, %0" : "+v"(s) : "v"(hi), "s"(x[8*c + 4 + j]));
                }
                acc = fmaf(__builtin_ldexpf((float) s, (int) (((uint32_t) E[p].x >> (4*(2*k + c))) & 15u)), __int_as_float(sc[k]), acc);
            }
            asm volatile("" : "+v"(acc));
            x = z;
        }
        sum(i, acc*__int_as_float(E[p].y)*u.f);
    };
#pragma unroll
    for (int p = 0; p < P; p++) {
        if (p < n) {
            load(p, p);
        }
    }
#pragma unroll 1
    for (int i = 0; i < n; i += P) {
#pragma unroll
        for (int p = 0; p < P; p++) {
            if (i + p < n) {
                comp(p, i + p);
                if (i + p + P < n) {
                    load(p, i + p + P);
                }
            }
        }
    }
}

// ---------------------------------------------------------------- residual

// block b < N6_NM has values 64*b.. of the streams in LDS, wave t token t
static __device__ __forceinline__ void n6_read(const n6_lds L, const VM_C float * r, const uint64_t norm, const n6_gp x, const n6_gp xf, const int t) {
    const int lane = n6_tid() & 63, b = n6_bid();
    const N6_L float * s = (const N6_L float *) (L + N6_L_S) + t*192 + lane;
    const float v = fmaf(r[2], s[128], fmaf(r[1], s[64], r[0]*s[0])), ss = vm_sum64(v*v);
    if (lane == 0) {
        n6_st<float>(x + t*n6_xs(N6_E) + N6_E + N6_E/8 + b*4, ss);
    }
    const float y = v*n6_ld<float>((n6_gp) norm + (b*64 + lane)*4);
    n6_put(x + t*n6_xs(N6_E), N6_E, b*64, y, true);
    if (xf) {
        n6_st<float>(xf + (t*N6_E + b*64 + lane)*4, y);
    }
}
static __device__ __forceinline__ void n6_write(const n6_lds L, const VM_C float * m, const VM_C float * w, const n6_gp u, const n6_gp u2, const int t) {
    const int lane = n6_tid() & 63, b = n6_bid();
    N6_L float * s = (N6_L float *) (L + N6_L_S) + t*192 + lane;
    const uint32_t at = (t*N6_E + b*64 + lane)*4;
    float v = n6_ld<float>(u + at);
    if (u2) {
        v += n6_ld<float>(u2 + at);
    }
    const float a = s[0], c = s[64], d = s[128];
#pragma unroll
    for (int i = 0; i < 3; i++) {
        s[i*64] = fmaf(w[i], v, fmaf(m[3*i + 2], d, fmaf(m[3*i + 1], c, m[3*i]*a)));
    }
}

// ---------------------------------------------------------------- experts

template <int T>
N6_FN void n6_select(const n6_ka a_, const n6_la Y_, const n6_lds L_, const bool pub_) {
    const n6_ka a = n6_u(a_);
    const n6_la Y = n6_u(Y_);
    const n6_lds L = n6_u(L_);
    const bool pub = n6_u(pub_);
    const int lane = n6_tid() & 63, t = n6_wave();
    if (t >= T) {
        return;
    }
    float p[8], s[8];
    const n6_gp lg = n6_base(a) + N6_LG + t*N6_NEXP*4 + lane*32, bi = (n6_gp) Y->bias + lane*32;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        p[j] = gdp_sigmoid(n6_ld<float>(lg + j*4));
        s[j] = p[j] + n6_ld<float>(bi + j*4);
    }
    int   id[N6_USED];
    float pw[N6_USED], sum = 0.0f;
#pragma unroll
    for (int i = 0; i < N6_USED; i++) {
        float m = s[0];
#pragma unroll
        for (int j = 1; j < 8; j++) {
            m = fmaxf(m, s[j]);
        }
        m = n6_max64(m);
        int   at = -1;
        float v  = 0.0f;
#pragma unroll
        for (int j = 7; j >= 0; j--) {
            const bool hit = s[j] == m;
            at = hit ? j : at;
            v  = hit ? p[j] : v;
        }
        const int l = (int) __builtin_ctzll(__builtin_amdgcn_ballot_w64(at >= 0) | 1ull << 63), k = __builtin_amdgcn_readlane(at, l);
        id[i] = l*8 + k;
        pw[i] = vm_lane(v, l);
        sum  += pw[i];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            s[j] = lane == l && j == k ? -INFINITY : s[j];
        }
    }
    const float f = a->scale/fmaxf(sum, 6.103515625e-05f);
    if (lane == 0) {
#pragma unroll
        for (int i = 0; i < N6_USED; i++) {
            n6_at<int>(L + N6_L_I + (t*N6_USED + i)*4) = id[i];
            if (pub) {
                n6_st<int>(n6_base(a) + N6_SEL + (t*N6_USED + i)*4, id[i]);
                n6_st<float>(n6_base(a) + N6_SEL + ((N6_MAXT + t)*N6_USED + i)*4, pw[i]*f);
            }
        }
    }
}

// groups [g0, g1) of 64 hidden values of all experts of all tokens
N6_FN void n6_up(const n6_ka a_, const n6_la Y_, const n6_lds L_, const int g0_, const int g1_) {
    const n6_ka a = n6_u(a_);
    const n6_la Y = n6_u(Y_);
    const n6_lds L = n6_u(L_);
    const int g0 = n6_u(g0_);
    const int g1 = n6_u(g1_);
    constexpr int CAP = 64;
    const int lane = n6_tid() & 63, w = n6_wave();
    const n6_gp X = n6_base(a);
    const N6_L int * id = (const N6_L int *) (L + N6_L_I);
    N6_L float * P = (N6_L float *) (L + N6_L_W);
#pragma unroll 1
    for (int g = g0; g < g1; g += CAP) {
        const int n = min(CAP, g1 - g), nu = 3*n > w ? (3*n - w + 7) >> 3 : 0;
        __syncthreads();
        n6_mx(Y->ue, nu, [&](const int i) MOE_INL {
            const int u = w + 8*i, k = g + u/3, part = u%3, te = k >> 6, t = te/N6_USED;
            const uint32_t at = (uint32_t) __builtin_amdgcn_readfirstlane(id[te])*(uint32_t) (64*N6_GU) + (uint32_t) (k & 63)*(uint32_t) N6_GU;
            const moe_sptr x = (moe_sptr) (uint64_t) (X + N6_XL + t*n6_xs(N6_R));
            return n6_unit { at + part*8192, at + (N6_R/64)*2048 + part*512, x + part*256, x + N6_R + part*16, 1.0f };
        }, [&](const int i, const float v) MOE_INL { P[(w + 8*i)*64 + lane] = v; });
        __syncthreads();
#pragma unroll 1
        for (int j = w; j < n; j += 8) {
            const N6_L float * q = P + j*192 + lane;
            const float v = n6_act(q[0] + q[64] + q[128]), m = n6_max64(v);
            const int   k = g + j;
            const n6_gp o = X + N6_HE + (k >> 6)*(N6_F + 256);
            const uint32_t c = moe_pack_quad(m > 0.0f ? (int) rintf(v*(127.0f/m)) : 0);
            if ((lane & 3) == 0) {
                n6_st<uint32_t>(o + (k & 63)*64 + lane, c);
            }
            if (lane == 0) {
                n6_st<float>(o + N6_F + (k & 63)*4, m*(1.0f/127.0f));
            }
        }
    }
}
static __device__ __forceinline__ int n6_slots(const int nb, const int T) { return min(nb*8/(T*(N6_R/64)), N6_SLOT); }
// weighted sums of the experts, a slot per wave
N6_FN void n6_down(const n6_ka a_, const n6_la Y_, const int b_, const int nb_, const int T_) {
    const n6_ka a = n6_u(a_);
    const n6_la Y = n6_u(Y_);
    const int b = n6_u(b_);
    const int nb = n6_u(nb_);
    const int T = n6_u(T_);
    const int lane = n6_tid() & 63, W = b*8 + n6_wave(), ns = n6_slots(nb, T), tg = n6_div(W, ns), s = W - tg*ns;
    if (tg >= T*(N6_R/64)) {
        return;
    }
    const n6_gp X = n6_base(a);
    const int t = tg/(N6_R/64), g = tg - t*(N6_R/64), u0 = n6_div(N6_USED*16*s, ns), u1 = n6_div(N6_USED*16*(s + 1), ns);
    float acc = 0.0f;
    n6_mx(Y->de, u1 - u0, [&](const int i) MOE_INL {
        const int u = u0 + i, te = t*N6_USED + (u >> 4), part = u & 15;
        const moe_sptr sel = (moe_sptr) (uint64_t) (X + N6_SEL);
        const uint32_t at = moe_sload<uint32_t>(sel + te*4)*(uint32_t) ((N6_R/64)*N6_GD) + (uint32_t) g*(uint32_t) N6_GD;
        const moe_sptr x = (moe_sptr) (uint64_t) (X + N6_HE + te*(N6_F + 256));
        return n6_unit { at + part*8192, at + (N6_F/64)*2048 + part*512, x + part*256, x + N6_F + part*16, moe_sload<float>(sel + (N6_MAXT*N6_USED + te)*4) };
    }, [&](const int, const float v) MOE_INL { acc += v; });
    n6_st<float>(X + N6_DS + (size_t) (tg*N6_SLOT + s)*256 + lane*4, acc);
}
// sum of the slots with its norm, 64 values per block
N6_FN void n6_routed(const n6_ka a_, const n6_la Y_, const int g_, const int ns_, const int t_) {
    const n6_ka a = n6_u(a_);
    const n6_la Y = n6_u(Y_);
    const int g = n6_u(g_);
    const int ns = n6_u(ns_);
    const int t = n6_u(t_);
    const int lane = n6_tid() & 63;
    const n6_gp X = n6_base(a), d = X + N6_DS + (size_t) (t*(N6_R/64) + g)*N6_SLOT*256 + lane*4, x = X + N6_XR + t*n6_xs(N6_R);
    float v = 0.0f;
#pragma unroll 1
    for (int s = 0; s < ns; s += 8) {
        float p[8];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            p[i] = n6_ld<float>(d + min(s + i, ns - 1)*256);
        }
#pragma unroll
        for (int i = 0; i < 8; i++) {
            v += s + i < ns ? p[i] : 0.0f;
        }
    }
    const float ss = vm_sum64(v*v);
    if (lane == 0) {
        n6_st<float>(x + N6_R + N6_R/8 + g*4, ss);
    }
    n6_put(x, N6_R, g*64, v*n6_ld<float>((n6_gp) Y->nr + (g*64 + lane)*4), true);
}

// ---------------------------------------------------------------- gated delta net, a head per block. As gcn-gdp.cu, for a few tokens

template <int T>
N6_FN void n6_head(const n6_ka a_, const n6_la Y_, const n6_lds L_, const int h_) {
    const n6_ka a = n6_u(a_);
    const n6_la Y = n6_u(Y_);
    const n6_lds L = n6_u(L_);
    const int h = n6_u(h_);
    constexpr int N = 11; // q q | k1 k1 | k2 k2 | k3 k3 | v1 | v2 | v3
    const int lane = n6_tid() & 63, w = n6_wave();
    const n6_gp X = n6_base(a), in = X + N6_YA;
    const n6_lds R = L + N6_L_W, V = R + T*1024, C = V + T*512, O = C + T*64;
    const int cell = *(const VM_C int32_t *) a->cell;
    // place i of the vectors: channel of the lane with the keys lane*2 and lane*2 + 1, or the value lane; three groups for as many waves
    auto chan = [&](const int i) MOE_INL { return i < 8 ? (i >> 1)*(GDP_H*GDP_D) + (i & 1) : GDP_H*(GDP_D*4 + GDP_V*(i - 8)); };
    const n6_lds Z = O + T*256, M = Z + T*N*256; // mixed values [T][N][64], raw values from three tokens back [N][3 + T][64]
#pragma unroll 1
    for (int j = w; j < 3*T; j += 8) {
        const int t1 = j/3, g = j%3, i0 = 4*g, vo = g < 2 ? h*GDP_D + lane*2 : h*GDP_V + lane;
        const auto Rc = vm_rsrc(Y->conv, 4*GDP_C*4), Rr = vm_rsrc(Y->r + (uint64_t) cell*(3*GDP_C*4), 3*GDP_C*4), Ry = vm_rsrc((uint64_t) in, T*N6_Y*4);
        float c[4][4], x[4][3], y[4];
        auto row = [&](const int t) MOE_INL {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                y[i] = __uint_as_float(__builtin_amdgcn_raw_buffer_load_b32(Ry, vo*4, (t*N6_Y + chan(min(i0 + i, N - 1)))*4, 0));
            }
        };
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int   ch = chan(min(i0 + i, N - 1));
            const vm_f4 k  = __builtin_bit_cast(vm_f4, n6_ld16(Rc, vo*16, ch*16));
            c[i][0] = k.x; c[i][1] = k.y; c[i][2] = k.z; c[i][3] = k.w;
#pragma unroll
            for (int q = 0; q < 3; q++) {
                x[i][q] = __uint_as_float(__builtin_amdgcn_raw_buffer_load_b32(Rr, vo*12, ch*12 + q*4, 0));
            }
        }
        int t = max(t1 - 3, 0);
        row(t);
#pragma unroll 1
        for (;; t++) {
            if (t == t1) {
                break;
            }
#pragma unroll
            for (int i = 0; i < 4; i++) {
                x[i][0] = x[i][1]; x[i][1] = x[i][2]; x[i][2] = y[i];
            }
            row(t + 1);
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            if (i0 + i < N) {
                const n6_lds m = M + ((i0 + i)*(3 + T) + t1)*256 + lane*4;
                n6_at<float>(Z + (t1*N + i0 + i)*256 + lane*4) = n6_silu(fmaf(c[i][3], y[i], fmaf(c[i][2], x[i][2], fmaf(c[i][1], x[i][1], c[i][0]*x[i][0]))));
#pragma unroll
                for (int q = 0; q < 3; q++) {
                    n6_at<float>(m + q*256) = x[i][q];
                }
                n6_at<float>(m + 768) = y[i];
            }
        }
    }
    __syncthreads();
#pragma unroll 1
    for (int j = 7 - w; j < 3*T; j += 8) { // the windows after the last tokens
        const int back = j/3, g = j%3;
        if (back > a->keep) {
            break;
        }
        const int vo = g < 2 ? h*GDP_D + lane*2 : h*GDP_V + lane;
        const auto Rr = vm_rsrc(Y->r + (uint64_t) (a->head + back*a->size)*(3*GDP_C*4), 3*GDP_C*4);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            if (4*g + i < N) {
#pragma unroll
                for (int q = 0; q < 3; q++) {
                    __builtin_amdgcn_raw_buffer_store_b32(__float_as_uint(n6_at<float>(M + ((4*g + i)*(3 + T) + T - back + q)*256 + lane*4)), Rr, vo*12, chan(4*g + i)*12 + q*4, 0);
                }
            }
        }
    }
    if (w < T) {
        float z[N];
#pragma unroll
        for (int i = 0; i < N; i++) {
            z[i] = n6_at<float>(Z + (w*N + i)*256 + lane*4);
        }
        float d[10];
        auto dot = [&](const int i, const int j) MOE_INL { return fmaf(z[i], z[j], z[i + 1]*z[j + 1]); };
#pragma unroll
        for (int i = 0; i < 4; i++) {
            d[i] = dot(2*i, 2*i);
        }
        d[4] = dot(2, 4); d[5] = dot(2, 6); d[6] = dot(4, 6);
        d[7] = dot(0, 2); d[8] = dot(0, 4); d[9] = dot(0, 6);
        gdp_sum64(d);
        float n[4], g[6];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            n[i] = gdp_rsq(vm_lane(d[i], 63) + 1e-6f);
        }
#pragma unroll
        for (int i = 0; i < 6; i++) {
            g[i] = vm_lane(d[4 + i], 63);
        }
        n6_at<moe_i4>(R + w*1024 + lane*16) = (moe_i4) { gdp_half2(z[2]*n[1], z[3]*n[1]), gdp_half2(z[4]*n[2], z[5]*n[2]),
                                                         gdp_half2(z[6]*n[3], z[7]*n[3]), gdp_half2(z[0]*n[0], z[1]*n[0]) };
        n6_at<uint32_t>(V + w*512 + lane*8)     = gdp_half2(z[8], z[9]);
        n6_at<uint32_t>(V + w*512 + lane*8 + 4) = gdp_half2(z[10], 0.0f);
        const n6_gp p = in + (w*N6_Y + 16896 + h)*4;
        const float u = n6_ld<float>(p + 72*4) + n6_ld<float>((n6_gp) Y->dt + h*4), sp = fmaxf(u, 0.0f) + log1pf(expf(-fabsf(u)));
        const float e = sp*n6_ld<float>((n6_gp) Y->a + h*4), gm = a->g_min;
        const float f[10] = { g[0]*n[1]*n[2], g[1]*n[1]*n[3], g[2]*n[2]*n[3], g[3]*n[0]*n[1], g[4]*n[0]*n[2], g[5]*n[0]*n[3],
            expf(gm < 0.0f ? fminf(fmaxf(e, gm), 0.0f) : e), gdp_sigmoid(n6_ld<float>(p)), gdp_sigmoid(n6_ld<float>(p + 24*4)), gdp_sigmoid(n6_ld<float>(p + 48*4)) };
        if (lane == 0) {
#pragma unroll
            for (int i = 0; i < 10; i++) {
                n6_at<float>(C + w*64 + i*4) = f[i];
            }
        }
    }
    __syncthreads();
    // the state, eight columns per wave
    const int part = lane & 7, col = w*8 + (lane >> 3);
    const uint32_t so = ((h*GDP_V + col)*GDP_D + part*2)*4;
    float S[16];
    {
        const n6_gp s = (n6_gp) Y->s + (size_t) cell*(GDP_H*GDP_V*GDP_D*4) + so;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const moe_i2 v = n6_ld<moe_i2>(s + i*64);
            S[2*i]     = __int_as_float(v.x);
            S[2*i + 1] = __int_as_float(v.y);
        }
    }
#pragma unroll
    for (int t = 0; t < T; t++) {
        moe_i4 r[8];
        float  d[4] = {}, f[10];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            r[i] = n6_at<moe_i4>(R + t*1024 + (part + 8*i)*16);
#pragma unroll
            for (int v = 0; v < 4; v++) {
                d[v] = gdp_mix<1>(gdp_mix<0>(d[v], r[i][v], S[2*i]), r[i][v], S[2*i + 1]);
            }
        }
        gdp_sum8(d);
#pragma unroll
        for (int i = 0; i < 10; i++) {
            f[i] = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__float_as_int(n6_at<float>(C + t*64 + i*4))));
        }
        const int   v0 = n6_at<int>(V + t*512 + col*8), v1 = n6_at<int>(V + t*512 + col*8 + 4);
        const float e  = f[6];
        const float u1 = gdp_mix<0>(-d[0]*e, v0, 1.0f)*f[7];
        const float u2 = gdp_mix<1>(-fmaf(u1, f[0], d[1]*e), v0, 1.0f)*f[8];
        const float u3 = gdp_mix<0>(-fmaf(u2, f[2], fmaf(u1, f[1], d[2]*e)), v1, 1.0f)*f[9];
        const float o  = fmaf(u3, f[5], fmaf(u2, f[4], fmaf(u1, f[3], d[3]*e)));
#pragma unroll
        for (int i = 0; i < 8; i++) {
            float p = S[2*i]*e, q = S[2*i + 1]*e;
            p = gdp_mix<0>(p, r[i].x, u1); q = gdp_mix<1>(q, r[i].x, u1);
            p = gdp_mix<0>(p, r[i].y, u2); q = gdp_mix<1>(q, r[i].y, u2);
            S[2*i]     = gdp_mix<0>(p, r[i].z, u3);
            S[2*i + 1] = gdp_mix<1>(q, r[i].z, u3);
        }
        if (part == 0) {
            n6_at<float>(O + t*256 + col*4) = o*0.0883883476f;
        }
        const int back = T - 1 - t;
        if (back <= a->keep) {
            const n6_gp s = (n6_gp) Y->s + (size_t) (a->head + back*a->size)*(GDP_H*GDP_V*GDP_D*4) + so;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                n6_st<moe_i2>(s + i*64, (moe_i2) { __float_as_int(S[2*i]), __float_as_int(S[2*i + 1]) });
            }
        }
    }
    __syncthreads();
    if (w < T) {
        const float v = n6_at<float>(O + w*256 + lane*4)*n6_silu(n6_ld<float>(in + (w*N6_Y + 16992 + h*64 + lane)*4));
        const float g = rsqrtf(vm_sum64(v*v)*(1.0f/64) + a->eps);
        n6_put(X + N6_XG + w*n6_xs(1536), 1536, h*64, v*g*n6_ld<float>((n6_gp) Y->ns + (h*64 + lane)*4), true);
    }
}

// ---------------------------------------------------------------- the program

// rows of an up projection to hidden values in units of 32
template <int M, int T>
N6_FN void n6_hidden(const n6_ka a_, const uint64_t w_, const n6_lds L_, const int b_, const int nb_) {
    const n6_ka a = n6_u(a_);
    const uint64_t w = n6_u(w_);
    const n6_lds L = n6_u(L_);
    const int b = n6_u(b_);
    const int nb = n6_u(nb_);
    const int lane = n6_tid() & 63, wave = n6_wave(), r0 = n6_div(M/32*b, nb)*32, r1 = n6_div(M/32*(b + 1), nb)*32;
    const n6_gp X = n6_base(a);
    const n6_lds q = L + N6_L_W, s = q + T*N6_E, z = s + T*(N6_E/8);
    __syncthreads();
    n6_get<N6_E, T, true>(X + N6_XF, q, s, a->eps);
    __syncthreads();
    n6_rows<N6_E, 64, T>(w, M, r0, r1, q, s, [&](const int t, const int r, const float v) MOE_INL { n6_at<float>(z + (t*256 + r - r0)*4) = v; });
    __syncthreads();
#pragma unroll 1
    for (int j = wave; j < T*4; j += 8) { // token, 64 rows
        const int  t = j >> 2, i = (j & 3)*64 + lane;
        const bool ok = i < r1 - r0;
        n6_put(X + N6_XH + t*n6_xs(N6_D), N6_D, r0 + (j & 3)*64, ok ? n6_act(n6_at<float>(z + (t*256 + i)*4)) : 0.0f, ok);
    }
}
template <int T>
static __device__ __forceinline__ void n6_shift_hidden(const n6_gp x, const n6_lds q, const n6_lds s, const int K) { // K of N6_D values
    const int tid = n6_tid();
#pragma unroll
    for (int t = 0; t < T; t++) {
        const n6_gp p = x + t*n6_xs(N6_D);
        for (int i = tid; i < K/16; i += VM_NTH) {
            n6_at<vm_u4>(q + t*K + i*16) = n6_ld<vm_u4>(p + i*16);
        }
        for (int i = tid; i < K/32; i += VM_NTH) {
            n6_at<float>(s + (t*(K/32) + i)*4) = n6_ld<float>(p + N6_D + i*4);
        }
    }
}

template <int T>
N6_FN void n6_inputs(const n6_ka a_, const n6_la Y_, const n6_lds L_, const int na_, const int nl_) {
    const n6_ka a = n6_u(a_);
    const n6_la Y = n6_u(Y_);
    const n6_lds L = n6_u(L_);
    const int na = n6_u(na_);
    const int nl = n6_u(nl_);
    const n6_lds W = L + N6_L_W;
    const int b = n6_bid(), lane = n6_tid() & 63, w = n6_wave(), nr = N6_NB - na - nl;
    const n6_gp X = n6_base(a);
    if (b < na + nl) { // Q8_0 rows of the inputs
        const bool lat = b >= na;
        const n6_lds q = W, s = q + T*N6_E, z = s + T*(N6_E/8);
        n6_get<N6_E, T, true>(X + (lat ? N6_XM : N6_XA), q, s, a->eps);
        __syncthreads();
        const int R0 = lat ? n6_div(N6_R/64*(b - na), nl)*64 : n6_div(N6_Y*b, na), R1 = lat ? n6_div(N6_R/64*(b - na + 1), nl)*64 : n6_div(N6_Y*(b + 1), na);
#pragma unroll 1
        for (int i = 0; i < (lat ? 1 : 6); i++) {
            const int at = lat ? 0 : Y->in[i].at, rows = lat ? N6_R : Y->in[i].rows, r0 = max(R0 - at, 0), r1 = min(R1 - at, rows);
            if (r0 < r1) {
                N6_IF(M1) n6_rows<N6_E, 64, T>(lat ? Y->ld : Y->in[i].w, rows, r0, r1, q, s, [&](const int t, const int r, const float v) MOE_INL {
                    if (lat) {
                        n6_at<float>(z + (t*384 + r - R0)*4) = v;
                    } else {
                        n6_st<float>(X + N6_YA + (t*N6_Y + at + r)*4, v);
                    }
                });
            }
        }
        if (lat) {
            __syncthreads();
            const int ng = (R1 - R0)/64;
#pragma unroll 1
            for (int j = w; j < T*ng; j += 8) {
                const int   t = n6_div(j, ng), i = j - t*ng, g = R0/64 + i;
                const float v = n6_at<float>(z + (t*384 + i*64 + lane)*4), m = n6_max64(fabsf(v));
                const uint32_t c = moe_pack_quad(m > 0.0f ? (int) rintf(v*(127.0f/m)) : 0);
                const n6_gp o = X + N6_XL + t*n6_xs(N6_R);
                if ((lane & 3) == 0) {
                    n6_st<uint32_t>(o + g*64 + lane, c);
                }
                if (lane == 0) {
                    n6_st<float>(o + N6_R + g*4, m*(1.0f/127.0f));
                }
            }
        }
    } else {
        const int i = b - na - nl;
        N6_L float * g = (N6_L float *) (L + N6_L_A);
        if (w < T) {
            const n6_gp p = X + N6_XM + w*n6_xs(N6_E) + N6_E + N6_E/8;
            const float v = rsqrtf(vm_sum64(lane < N6_NM ? n6_ld<float>(p + (lane < N6_NM ? lane : 0)*4) : 0.0f)*(1.0f/N6_E) + a->eps);
            if (lane == 0) {
                g[w] = v;
            }
        }
        for (int j = n6_tid(); j < T*N6_E/4; j += VM_NTH) {
            n6_at<vm_f4>(W + j*16) = n6_ld<vm_f4>(X + N6_XMF + j*16);
        }
        __syncthreads();
        N6_IF(ROUTER) n6_router<T>(Y->router, n6_div(N6_NEXP*i, nr), n6_div(N6_NEXP*(i + 1), nr), W, [&](const int t, const int r, const float v) MOE_INL {
            n6_st<float>(X + N6_LG + (t*N6_NEXP + r)*4, v*g[t]);
        });
    }
}
template <int T>
N6_FN void n6_mixed(const n6_ka a_, const n6_la Y_, const n6_lds L_, const int b_, const int no_) {
    const n6_ka a = n6_u(a_);
    const n6_la Y = n6_u(Y_);
    const n6_lds L = n6_u(L_);
    const int b = n6_u(b_);
    const int no = n6_u(no_);
    const n6_lds W = L + N6_L_W;
    const n6_gp X = n6_base(a);
    const n6_lds q = W, s = q + T*1536;
    n6_get<1536, T, false>(X + N6_XG, q, s, 0.0f);
    __syncthreads();
    N6_IF(WO) n6_rows<1536, 32, T>(Y->wo, N6_E, n6_div(N6_E*b, no), n6_div(N6_E*(b + 1), no), q, s, [&](const int t, const int r, const float v) MOE_INL {
        n6_st<float>(X + N6_O + (t*N6_E + r)*4, v);
    });
}
template <int T>
N6_FN void n6_latent_up(const n6_ka a_, const n6_la Y_, const n6_lds L_, const int i_, const int nb_) {
    const n6_ka a = n6_u(a_);
    const n6_la Y = n6_u(Y_);
    const n6_lds L = n6_u(L_);
    const int i = n6_u(i_);
    const int nb = n6_u(nb_);
    const n6_lds W = L + N6_L_W;
    const n6_gp X = n6_base(a);
    const n6_lds q = W, s = q + T*N6_R;
    n6_get<N6_R, T, true>(X + N6_XR, q, s, a->eps);
    __syncthreads();
    N6_IF(LU) n6_rows<N6_R, 16, T>(Y->lu, N6_E, n6_div(N6_E*i, nb), n6_div(N6_E*(i + 1), nb), q, s, [&](const int t, const int r, const float v) MOE_INL {
        n6_st<float>(X + N6_U2 + (t*N6_E + r)*4, v);
    });
}
template <int K, int T>
N6_FN void n6_ffn_down(const n6_ka a_, const n6_la Y_, const n6_lds L_) {
    const n6_ka a = n6_u(a_);
    const n6_la Y = n6_u(Y_);
    const n6_lds L = n6_u(L_);
    const n6_lds q = L + N6_L_W, s = q + T*K;
    const n6_gp X = n6_base(a);
    const int b = n6_bid();
    n6_shift_hidden<T>(X + N6_XH, q, s, K);
    __syncthreads();
    n6_rows<K, 64, T>(Y->ds, N6_E, N6_E*b/N6_NB, N6_E*(b + 1)/N6_NB, q, s, [&](const int t, const int r, const float v) MOE_INL { n6_st<float>(X + N6_U1 + (t*N6_E + r)*4, v); });
}

template <int T>
static __global__ void __attribute__((amdgpu_num_vgpr(128))) __launch_bounds__(VM_NTH) n6_run(const ggml_cuda_n6_args) {
    __shared__ __align__(16) char lds[N6_LDS];
    const n6_ka  a = (n6_ka) __builtin_amdgcn_kernarg_segment_ptr();
    const n6_lds L = (n6_lds) lds, W = L + N6_L_W;
    const int    b = n6_bid(), w = n6_wave(), lane = n6_tid() & 63;
    const n6_gp  X = n6_base(a);
    const bool   res = b < N6_NM && w < T;
    uint32_t k = vm_s_ld(vm_sptr(a->bar) + 2), np = 0; // not from the host: a recorded launch is replayed
    if (res) {
        const n6_gp p = (n6_gp) a->in + (a->embd ? w*N6_E + b*64 + lane : w*3*N6_E + b*64 + lane)*4;
#pragma unroll
        for (int i = 0; i < 3; i++) {
            n6_at<float>(L + N6_L_S + (w*192 + i*64 + lane)*4) = n6_ld<float>(p + (a->embd ? 0 : i*N6_E*4));
        }
    }
    const int n = a->n;
#pragma unroll 1
    for (int il = 0; il < n; il++) {
        const n6_la Y = (n6_la) (a->L + il);
        const uint32_t kind = Y->kind;
        const bool gdp = kind & N6_GDP, moe = kind & N6_MOE;
        if (gdp || moe) {
            const int na = !moe ? N6_NB : !gdp ? 0 : T == 1 ? 52 : 52, nl = na ? 2 : 12, nr = N6_NB - na - nl;
            if (res && gdp) {
                n6_read(L, Y->ra, Y->na, X + N6_XA, nullptr, w);
            }
            if (res && moe) {
                n6_read(L, Y->rm, Y->nm, X + N6_XM, X + N6_XMF, w);
            }
            n6_bar(a, k, np);
            n6_inputs<T>(a, Y, L, na, nl);
            n6_bar(a, k, np);
            if (gdp && b < GDP_H) {
                N6_IF(HEAD) n6_head<T>(a, Y, L, b);
                __syncthreads();
            }
            if (moe) {
                N6_IF(SEL) n6_select<T>(a, Y, L, b == N6_NB - 1);
                __syncthreads();
                // the blocks with a head take fewer experts
                constexpr int S0 = T == 1 ? 9 : 10, S1 = 16;
                const int G = T*N6_USED*64, nh = gdp ? GDP_H : 0, all = nh*S0 + (N6_NB - nh)*S1;
                auto from = [&](const int i) MOE_INL { return n6_div(G*(i < nh ? i*S0 : nh*S0 + (i - nh)*S1), all); };
                N6_IF(UP) n6_up(a, Y, L, from(b), from(b + 1));
            }
            n6_bar(a, k, np);
            const int no = !gdp ? 0 : !moe ? N6_NB : T == 1 ? 15 : T == 2 ? 10 : 6;
            if (b < no) {
                n6_mixed<T>(a, Y, L, b, no);
            } else if (moe) {
                N6_IF(DOWN) n6_down(a, Y, b - no, N6_NB - no, T);
            }
            n6_bar(a, k, np);
            if (moe && b >= N6_NM && w < T) {
                N6_IF(ROUT) n6_routed(a, Y, b - N6_NM, n6_slots(N6_NB - no, T), w);
            }
        }
        if (res) {
            n6_write(L, Y->ma, Y->wa, gdp ? X + N6_O : (n6_gp) a->u, nullptr, w);
        }
        if (kind & (N6_MOE | N6_FFN)) {
            if (res) {
                n6_read(L, Y->rf, Y->nf, X + N6_XF, nullptr, w);
            }
            n6_bar(a, k, np);
            const int nu = moe ? 43 : N6_NB;
            if (!moe) {
                N6_IF(HIDD) n6_hidden<N6_D, T>(a, Y->us, L, b, nu);
            } else if (b < nu) {
                N6_IF(HID) n6_hidden<N6_F, T>(a, Y->us, L, b, nu);
            } else {
                n6_latent_up<T>(a, Y, L, b - nu, N6_NB - nu);
            }
            n6_bar(a, k, np);
            if (moe) {
                n6_ffn_down<N6_F, T>(a, Y, L);
            } else {
                n6_ffn_down<N6_D, T>(a, Y, L);
            }
            n6_bar(a, k, np);
            if (res) {
                n6_write(L, Y->mf, Y->wf, X + N6_U1, moe ? X + N6_U2 : nullptr, w);
            }
        }
    }
    if (res && a->out) {
        const n6_gp p = (n6_gp) a->out + (w*3*N6_E + b*64 + lane)*4;
#pragma unroll
        for (int i = 0; i < 3; i++) {
            n6_st<float>(p + i*N6_E*4, n6_at<float>(L + N6_L_S + (w*192 + i*64 + lane)*4));
        }
    }
    if (a->y) {
        float v = 0.0f;
        const n6_gp x = X + N6_XA + w*n6_xs(N6_E) + N6_E + N6_E/8;
        if (res) {
            const N6_L float * s = (const N6_L float *) (L + N6_L_S) + w*192 + lane;
            v = fmaf(a->ry[2], s[128], fmaf(a->ry[1], s[64], a->ry[0]*s[0]));
            const float ss = vm_sum64(v*v);
            if (lane == 0) {
                n6_st<float>(x + b*4, ss);
            }
        }
        n6_bar(a, k, np);
        if (res) {
            const float g = rsqrtf(vm_sum64(lane < N6_NM ? n6_ld<float>(x + (lane < N6_NM ? lane : 0)*4) : 0.0f)*(1.0f/N6_E) + a->eps);
            n6_st<float>((n6_gp) a->y + (w*N6_E + b*64 + lane)*4, v*g*n6_ld<float>((n6_gp) a->ny + (b*64 + lane)*4));
        }
    }
}
#else
template <int T> static __global__ void __launch_bounds__(VM_NTH) n6_run(const ggml_cuda_n6_args) { NO_DEVICE_CODE; }
#endif

#if defined(GGML_USE_HIP)
size_t ggml_cuda_n6_size() { return N6_SZ; }

void ggml_cuda_n6_run(const ggml_cuda_n6_args & a, cudaStream_t stream) {
    switch (a.T) {
        case 1:  n6_run<1><<<N6_NB, VM_NTH, 0, stream>>>(a); break;
        case 2:  n6_run<2><<<N6_NB, VM_NTH, 0, stream>>>(a); break;
        case 3:  n6_run<3><<<N6_NB, VM_NTH, 0, stream>>>(a); break;
        case 4:  n6_run<4><<<N6_NB, VM_NTH, 0, stream>>>(a); break;
        default: GGML_ABORT("n6: %d tokens", a.T);
    }
    CUDA_CHECK(cudaGetLastError());
}

#ifndef N6_BENCH // the test bench has only the kernel
// ---------------------------------------------------------------- ggml_internal_n6

// args: streams [3072, 3, T] or the embeddings [3072, T], the state to read (I32), a weight of the first layer (for the device), the output
// of the attention of the first layer or nullptr
// params: pointer to n*N6_TN + 2 tensors, n, state to write, eps, g_min, scale of the experts, flags: embeddings (1 bit), older snapshots (2 bits), states in a snapshot
// result: streams [3072, 3, T], then the input of the next block [3072, T] if the last two tensors, its read weights and norm, are given
enum : int { // tensors of a layer
    N6_T_RA, N6_T_RM, N6_T_RF, N6_T_MA, N6_T_WA, N6_T_MF, N6_T_WF, N6_T_NA, N6_T_NM, N6_T_NF, N6_T_Q, N6_T_K, N6_T_V, N6_T_BETA, N6_T_ALPHA, N6_T_GATE,
    N6_T_O, N6_T_CONV, N6_T_DT, N6_T_A, N6_T_NS, N6_T_R, N6_T_S, N6_T_ROUTER, N6_T_BIAS, N6_T_LD, N6_T_LU, N6_T_NR, N6_T_UE, N6_T_DE, N6_T_US, N6_T_DS, N6_TN
};
typedef const ggml_tensor * const * n6_tensors;

static n6_tensors n6_op_tensors(const ggml_tensor * op) {
    n6_tensors t;
    memcpy(&t, &op->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(t));
    return t;
}
static bool n6_is(const ggml_tensor * t, const ggml_type type, const int64_t K, const int64_t M, const int64_t E = 1) {
    return t != nullptr && t->type == type && t->ne[0] == K && t->ne[1] == M && t->ne[2] == E && ggml_is_contiguous(t) &&
        (type == GGML_TYPE_F32 || (t->buffer != nullptr && ggml_backend_buft_is_cuda_repack(t->buffer->buft)));
}
static bool n6_small(const ggml_tensor * t, const int64_t n) {
    return t != nullptr && (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_BF16) && ggml_nelements(t) == n && ggml_is_contiguous(t);
}

bool ggml_cuda_n6_supported(const ggml_tensor * op) {
    const n6_tensors t = n6_op_tensors(op);
    const int n = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    const ggml_tensor * x = op->src[0], * u = op->src[3];
    const int64_t T = x->ne[2]*x->ne[3] > 1 || x->ne[1] == 3 ? x->ne[2] : x->ne[1];
    const bool embd = op->op_params[GGML_INTERNAL_OP_PARAMS + 7] & 1, y = t[n*N6_TN] != nullptr;
    const auto Q8 = GGML_TYPE_Q8_0, MX = GGML_TYPE_MXFP4, F = GGML_TYPE_F32;
    if (ggml_cuda_info().devices[0].warp_size != 64 || n < 0 || n > N6_MAXL || x->type != F || !ggml_is_contiguous(x) || op->type != F) {
        return false;
    }
    const int64_t nt = ggml_nelements(x)/(embd ? N6_E : 3*N6_E);
    if (nt < 1 || nt > N6_MAXT || (T != nt && !embd) || ggml_nelements(op) != nt*N6_E*(3 + y) || op->src[1]->type != GGML_TYPE_I32 ||
            (y && !(n6_small(t[n*N6_TN], 3) && n6_is(t[n*N6_TN + 1], F, N6_E, 1)))) {
        return false;
    }
    for (int i = 0; i < n; i++) {
        const n6_tensors l = t + i*N6_TN;
        const bool gdp = l[N6_T_Q] != nullptr, moe = l[N6_T_UE] != nullptr, ffn = !moe && l[N6_T_US] != nullptr;
        if (!n6_small(l[N6_T_MA], 9) || !n6_small(l[N6_T_WA], 3)) {
            return false;
        }
        if (!gdp && (i > 0 || u == nullptr || u->type != F || ggml_nelements(u) != nt*N6_E || !ggml_is_contiguous(u))) {
            return false;
        }
        if (gdp && !(n6_small(l[N6_T_RA], 3) && n6_is(l[N6_T_NA], F, N6_E, 1) && n6_is(l[N6_T_Q], Q8, N6_E, 3072) && n6_is(l[N6_T_K], Q8, N6_E, 9216) &&
                n6_is(l[N6_T_V], Q8, N6_E, 4608) && n6_is(l[N6_T_BETA], Q8, N6_E, 72) && n6_is(l[N6_T_ALPHA], Q8, N6_E, 24) && n6_is(l[N6_T_GATE], Q8, N6_E, 1536) &&
                n6_is(l[N6_T_O], Q8, 1536, N6_E) && l[N6_T_CONV]->type == F && ggml_nelements(l[N6_T_CONV]) == 4*GDP_C && n6_small(l[N6_T_DT], GDP_H) &&
                n6_small(l[N6_T_A], GDP_H) && l[N6_T_DT]->type == F && l[N6_T_A]->type == F && n6_is(l[N6_T_NS], F, 1536, 1) &&
                l[N6_T_R]->type == F && l[N6_T_R]->ne[0] == 3*GDP_C && l[N6_T_S]->type == F && l[N6_T_S]->ne[0] == GDP_H*GDP_V*GDP_D)) {
            return false;
        }
        if (moe && !(n6_small(l[N6_T_RM], 3) && n6_is(l[N6_T_NM], F, N6_E, 1) && n6_is(l[N6_T_ROUTER], F, N6_E, N6_NEXP) && n6_is(l[N6_T_BIAS], F, N6_NEXP, 1) &&
                n6_is(l[N6_T_LD], Q8, N6_E, N6_R) && n6_is(l[N6_T_LU], Q8, N6_R, N6_E) && n6_is(l[N6_T_NR], F, N6_R, 1) &&
                n6_is(l[N6_T_UE], MX, N6_R, N6_F, N6_NEXP) && n6_is(l[N6_T_DE], MX, N6_F, N6_R, N6_NEXP))) {
            return false;
        }
        const int64_t f = moe ? N6_F : N6_D;
        if ((moe || ffn) && !(n6_small(l[N6_T_RF], 3) && n6_small(l[N6_T_MF], 9) && n6_small(l[N6_T_WF], 3) && n6_is(l[N6_T_NF], F, N6_E, 1) &&
                n6_is(l[N6_T_US], Q8, N6_E, f) && n6_is(l[N6_T_DS], Q8, f, N6_E))) {
            return false;
        }
    }
    return true;
}

// of a backend: what stays on the card between the launches
struct ggml_cuda_n6_state {
    struct table {
        std::vector<const void *> key; // addresses of the tensors
        ggml_cuda_n6_layer * dev;
        float    ry[3];
    };
    std::vector<table> tables;
    char *     x     = nullptr;
    uint32_t * bar   = nullptr;
    uint32_t * abort = nullptr;

    ~ggml_cuda_n6_state() {
        for (auto & t : tables) {
            CUDA_CHECK(cudaFree(t.dev));
        }
        if (x) {
            CUDA_CHECK(cudaFree(x));
            CUDA_CHECK(cudaFree(bar));
            CUDA_CHECK(cudaFreeHost(abort));
        }
    }
};

static void n6_floats(const ggml_tensor * t, float * v) { // small weights to the host
    const int64_t n = ggml_nelements(t);
    if (t->type == GGML_TYPE_F32) {
        CUDA_CHECK(cudaMemcpy(v, t->data, n*sizeof(float), cudaMemcpyDeviceToHost));
        return;
    }
    ggml_bf16_t b[9];
    GGML_ASSERT(n <= 9);
    CUDA_CHECK(cudaMemcpy(b, t->data, n*sizeof(b[0]), cudaMemcpyDeviceToHost));
    ggml_bf16_to_fp32_row(b, v, n);
}

static const ggml_cuda_n6_state::table & n6_table(ggml_cuda_n6_state & st, const n6_tensors t, const int n) {
    const int nt = n*N6_TN + 2;
    auto addr = [&](const int i) -> const void * { return t[i] ? t[i]->data : nullptr; };
    for (const auto & c : st.tables) {
        bool same = (int) c.key.size() == nt;
        for (int i = 0; i < nt && same; i++) {
            same = c.key[i] == addr(i);
        }
        if (same) {
            return c;
        }
    }
    ggml_cuda_n6_state::table c = {};
    std::vector<ggml_cuda_n6_layer> L(std::max(n, 1));
    for (int i = 0; i < nt; i++) {
        c.key.push_back(addr(i));
    }
    for (int i = 0; i < n; i++) {
        const n6_tensors l = t + i*N6_TN;
        ggml_cuda_n6_layer & o = L[i];
        auto p = [&](const int k) { return (uint64_t) (l[k] ? l[k]->data : nullptr); };
        o = {};
        o.kind = (l[N6_T_Q] ? N6_GDP : 0) | (l[N6_T_UE] ? N6_MOE : l[N6_T_US] ? N6_FFN : 0);
        n6_floats(l[N6_T_MA], o.ma);
        n6_floats(l[N6_T_WA], o.wa);
        if (o.kind & N6_GDP) {
            n6_floats(l[N6_T_RA], o.ra);
        }
        if (o.kind & N6_MOE) {
            n6_floats(l[N6_T_RM], o.rm);
        }
        if (o.kind & (N6_MOE | N6_FFN)) {
            n6_floats(l[N6_T_RF], o.rf);
            n6_floats(l[N6_T_MF], o.mf);
            n6_floats(l[N6_T_WF], o.wf);
        }
        int at = 0;
        for (int k = 0; k < 6 && (o.kind & N6_GDP); k++) {
            const int rows = (int) l[N6_T_Q + k]->ne[1];
            o.in[k] = { p(N6_T_Q + k), rows, at };
            at += rows;
        }
        o.na = p(N6_T_NA); o.nm = p(N6_T_NM); o.nf = p(N6_T_NF);
        o.wo = p(N6_T_O); o.conv = p(N6_T_CONV); o.dt = p(N6_T_DT); o.a = p(N6_T_A); o.ns = p(N6_T_NS); o.r = p(N6_T_R); o.s = p(N6_T_S);
        o.router = p(N6_T_ROUTER); o.bias = p(N6_T_BIAS); o.ld = p(N6_T_LD); o.lu = p(N6_T_LU); o.nr = p(N6_T_NR);
        o.ue = p(N6_T_UE); o.de = p(N6_T_DE); o.us = p(N6_T_US); o.ds = p(N6_T_DS);
    }
    const bool y = t[n*N6_TN] != nullptr;
    if (y) {
        n6_floats(t[n*N6_TN], c.ry);
    }
    CUDA_CHECK(cudaMalloc(&c.dev, L.size()*sizeof(L[0])));
    CUDA_CHECK(cudaMemcpy(c.dev, L.data(), L.size()*sizeof(L[0]), cudaMemcpyHostToDevice));
    st.tables.push_back(std::move(c));
    return st.tables.back();
}

void ggml_cuda_n6(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!ctx.n6) {
        auto st = std::make_shared<ggml_cuda_n6_state>();
        CUDA_CHECK(cudaMalloc(&st->x, N6_SZ));
        CUDA_CHECK(cudaMalloc(&st->bar, 64));
        CUDA_CHECK(cudaMemset(st->x, 0, N6_SZ));
        CUDA_CHECK(cudaMemset(st->bar, 0, 64));
        CUDA_CHECK(cudaHostAlloc(&st->abort, 4096, cudaHostAllocMapped));
        *st->abort = 0;
        ctx.n6 = st;
    }
    ggml_cuda_n6_state & st = *ctx.n6;
    const n6_tensors t = n6_op_tensors(dst);
    const int32_t *  p = &dst->op_params[GGML_INTERNAL_OP_PARAMS];
    const auto & tb = n6_table(st, t, p[2]);

    ggml_cuda_n6_args a = {};
    a.L    = tb.dev;
    a.n    = p[2];
    a.head = p[3];
    memcpy(&a.eps,   p + 4, sizeof(float));
    memcpy(&a.g_min, p + 5, sizeof(float));
    memcpy(&a.scale, p + 6, sizeof(float));
    a.embd = p[7] & 1;
    a.keep = p[7] >> 1 & 3;
    a.size = p[7] >> 3;
    a.in   = (const float *) dst->src[0]->data;
    a.cell = (const int32_t *) dst->src[1]->data;
    a.u    = dst->src[3] ? (const float *) dst->src[3]->data : nullptr;
    a.T    = (int32_t) (ggml_nelements(dst->src[0])/(a.embd ? N6_E : 3*N6_E));
    a.out  = (float *) dst->data;
    if (const ggml_tensor * ny = t[a.n*N6_TN + 1]) {
        a.y  = a.out + (size_t) a.T*3*N6_E;
        a.ny = (uint64_t) ny->data;
        memcpy(a.ry, tb.ry, sizeof(a.ry));
    }
    a.x     = st.x;
    a.bar   = st.bar;
    a.abort = st.abort;
    ggml_cuda_n6_run(a, ctx.stream());
}

void ggml_cuda_n6_check(const ggml_cuda_n6_state & st) {
    if (const uint32_t k = *(volatile uint32_t *) st.abort) {
        GGML_ABORT("n6: a block did not come to barrier %u", k);
    }
}
#endif
#endif
