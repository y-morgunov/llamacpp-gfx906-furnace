#include "gcn-gemm.cuh"
#include "gcn-q8.cuh"

#define GQ_RN    128 // rows of a tile, two per lane
#define GQ_WT    8   // tokens of a wave
#define GQ_WAVES 16  // waves of a group, each with its own tokens. One group fills a CU: a SIMD serves its oldest wave first,
                     // and of two groups the younger one would lag behind and finish alone with all its latencies exposed
#define GQ_XS    576 // bytes of a stripe per step: [half of the step][token] blocks of 32 values, then their fp16 scales
#ifndef GQ_SLOTS
#define GQ_SLOTS 3   // steps of weights in LDS
#endif
#ifndef GQ_EXP
#define GQ_EXP 0 // 1: activations from the cache, 2: weights from the cache, 4: no waiting
#endif
#ifndef GQ_PRIO
#define GQ_PRIO 1
#endif
#define GQ_PART  (GQ_WAVES*GQ_WT*GQ_RN) // values of a tile
#define GQ_CUS   60  // of the card
#define GQ_MAX_PARTS(KS, ng, rem) ((KS)*(ng)/(rem) + 2) // of a tile that is cut

// first unit of work of group g
static __host__ __device__ __forceinline__ uint32_t gq_first(const uint32_t n, const uint32_t ng, const uint32_t g) {
    return n*g/ng;
}

#if defined(GGML_USE_HIP) && defined(GCN)
#define GQ_U(x) ((uint32_t) __builtin_amdgcn_readfirstlane((int) (x))) // divisions run in VGPRs
// 64 values, one per lane, to a token of a stripe: the arithmetic of quantize_q8_1
static __device__ __forceinline__ void gq_put(char * o, const uint32_t tok, const float v) {
    const int   lane = threadIdx.x & 63;
    const float d    = warp_reduce_max<32>(fabsf(v))/127.0f;
    const float r    = __builtin_amdgcn_rcpf(d);
    float q = v*r;
    q = fmaf(fmaf(-q, d, v), r, q); // v/d
    const uint32_t w = moe_pack_quad(d == 0.0f ? 0 : (int) truncf(q + __builtin_copysignf(0.5f, q)));
    const __half   h = __float2half(d);
    if ((lane & 3) == 0) {
        *(uint32_t *) (o + (lane >> 5)*256 + tok*32 + (lane & 31)) = w;
    }
    if ((lane & 31) == 0) {
        *(__half *) (o + 512 + (lane >> 5)*16 + tok*2) = h;
    }
}
#endif

// Quantize the activations: [stripe of 8 tokens][step of 64 values], GQ_XS bytes each; the last stripe is padded with zeros.
// The work is dealt to a fixed number of waves: a launch of more than about 2000 waves can end 65536 clocks too late.
#define GQ_QS 4   // steps of a unit of work
#define GQ_QG 240 // groups of four waves
static __global__ void __launch_bounds__(256) gq_quant(const float * v, const int64_t s1, const ggml_cuda_gq_args a) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const uint32_t lane = threadIdx.x & 63, KS = a.K/64, per = (KS + GQ_QS - 1)/GQ_QS, U = a.ns*GQ_WT*per, NW = gridDim.x*4;
    auto load = [&](const uint32_t u, float (&x)[GQ_QS]) MOE_INL {
        const uint32_t t = GQ_U(u/per), s = (u - t*per)*GQ_QS;
        const moe_gptr p = (moe_gptr) (v + t*s1 + s*64);
#pragma unroll
        for (uint32_t i = 0; i < GQ_QS; i++) {
            x[i] = t < (uint32_t) a.T && s + i < KS ? moe_gload<float>(p + i*256 + lane*4) : 0.0f;
        }
    };
    uint32_t u = blockIdx.x*4 + __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    float x[GQ_QS], y[GQ_QS] = {};
    if (u < U) {
        load(u, x);
    }
    while (u < U) {
        if (u + NW < U) {
            load(u + NW, y); // on the way while this unit is packed
        }
        __builtin_amdgcn_sched_barrier(0);
        const uint32_t t = GQ_U(u/per), s = (u - t*per)*GQ_QS;
#pragma unroll
        for (uint32_t i = 0; i < GQ_QS; i++) {
            if (s + i < KS) {
                gq_put(const_cast<char *>(a.x) + (size_t) (t/GQ_WT*KS + s + i)*GQ_XS, t%GQ_WT, x[i]);
            }
            x[i] = y[i];
        }
        u += NW;
    }
#else
    GGML_UNUSED(v); GGML_UNUSED(s1); GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif
}

// the same from q8_1 blocks, [tokens][K/32]; a unit is 4 steps of 4 tokens
static __global__ void __launch_bounds__(256) gq_from_blocks(const block_q8_1 * b, const int64_t bs, const ggml_cuda_gq_args a) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const uint32_t lane = threadIdx.x & 63, KS = a.K/64, per = (KS + 3)/4, U = a.ns*2*per, NW = gridDim.x*4;
    for (uint32_t u = blockIdx.x*4 + (threadIdx.x >> 6); u < U; u += NW) {
        const uint32_t half = GQ_U(u/per), blk = (u - half*per)*8 + (lane >> 3), k = lane & 7;
        if (blk >= 2*KS) {
            continue;
        }
        uint32_t w[4], d[4] = {};
#pragma unroll
        for (uint32_t j = 0; j < 4; j++) {
            const uint32_t t = half*4 + j;
            const block_q8_1 * p = b + t*bs + blk;
            const bool in = t < (uint32_t) a.T;
            w[j] = in ? ((const uint32_t *) p->qs)[k] : 0;
            if (k == 0) {
                d[j] = in ? *(const uint16_t *) p : 0;
            }
        }
        char * o = const_cast<char *>(a.x) + (size_t) ((half >> 1)*KS + (blk >> 1))*GQ_XS;
#pragma unroll
        for (uint32_t j = 0; j < 4; j++) {
            const uint32_t tok = (half & 1)*4 + j;
            ((uint32_t *) (o + (blk & 1)*256 + tok*32))[k] = w[j];
            if (k == 0) {
                ((uint16_t *) (o + 512 + (blk & 1)*16))[tok] = d[j];
            }
        }
    }
#else
    GGML_UNUSED(b); GGML_UNUSED(bs); GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif
}

#if defined(GGML_USE_HIP) && defined(GCN)
// A sum of products that starts from the bits of GQ_BIAS is, read as a float, GQ_BIAS + sum: no conversion is needed.
#define GQ_BIAS 12582912.0f // 1.5*2^23
// f*a(half h) + c
template <int h>
static __device__ __forceinline__ float gq_mad(const float f, const uint32_t a, const float c) {
    float r;
    if constexpr (h == 0) {
        asm("v_fma_mix_f32 %0, %1, %2, %3 op_sel_hi:[0,1,0]" : "=v"(r) : "v"(f), "v"(a), "v"(c));
    } else {
        asm("v_fma_mix_f32 %0, %1, %2, %3 op_sel:[0,1,0] op_sel_hi:[0,1,0]" : "=v"(r) : "v"(f), "v"(a), "v"(c));
    }
    return r;
}
// acc + f*s(half h)
template <int h>
static __device__ __forceinline__ float gq_mac(float acc, const float f, const int s) {
    if constexpr (h == 0) {
        asm("v_fma_mix_f32 %0, %1, %2, %0 op_sel_hi:[0,1,0]" : "+v"(acc) : "v"(f), "s"(s));
    } else {
        asm("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[0,1,0] op_sel_hi:[0,1,0]" : "+v"(acc) : "v"(f), "s"(s));
    }
    return acc;
}

typedef uint32_t gq_u32a2 __attribute__((aligned(2)));
typedef int gq_i2 __attribute__((ext_vector_type(2)));
typedef float gq_f4 __attribute__((ext_vector_type(4)));
typedef __attribute__((address_space(3))) uint32_t * gq_lptr;

// activations of a wave: the next four tokens load while the products of these four run
struct gq_stream {
    moe_sptr xq; // the step
    moe_i16  x0, x1;
    moe_i2   d;
    template <int k>
    __device__ __forceinline__ void load(moe_i16 & a, moe_i16 & b, moe_i2 & c) const {
        a = moe_sload_now<moe_i16>(xq + k*128);
        b = moe_sload_now<moe_i16>(xq + k*128 + 64);
        c = moe_sload_now<moe_i2>(xq + 512 + k*8);
    }
    __device__ __forceinline__ void start(const moe_sptr p) {
        xq = p;
        load<0>(x0, x1, d);
    }
    // half h of a step of two rows with four of the tokens
    template <int h, int f>
    __device__ __forceinline__ void four(float (&acc)[2][GQ_WT], const moe_i4 (&w)[2][2], const uint32_t (&dw)[2], const float (&dc)[2], const int bias) {
        constexpr int k = (h*2 + f + 1) & 3;
        moe_i16 y0, y1;
        moe_i2  e;
        MOE_AFTER(xq, x0, x1, d);
        if constexpr (k == 0) {
            xq += (size_t) (GQ_EXP & 1 ? 0 : GQ_XS);
        }
        load<k>(y0, y1, e);
        __builtin_amdgcn_sched_barrier(0); // or the loads sink below the products
        auto one = [&](auto Q) MOE_INL {
            constexpr int q = decltype(Q)::value;
            const moe_i16 & x = q < 2 ? x0 : x1;
#pragma unroll
            for (int r = 0; r < 2; r++) {
                int i = bias;
#pragma unroll
                for (int m = 0; m < 8; m++) {
                    i = ggml_cuda_dp4a(w[r][m >> 2][m & 3], x[(q & 1)*8 + m], i);
                }
                acc[r][f*4 + q] = gq_mac<q & 1>(acc[r][f*4 + q], gq_mad<h>(__int_as_float(i), dw[r], dc[r]), q < 2 ? d.x : d.y);
            }
        };
        one(std::integral_constant<int, 0>{});
        one(std::integral_constant<int, 1>{});
        one(std::integral_constant<int, 2>{});
        one(std::integral_constant<int, 3>{});
        x0 = y0; x1 = y1; d = e;
    }
};
#endif // defined(GGML_USE_HIP) && defined(GCN)

#if defined(GGML_USE_HIP) && defined(GCN)
typedef const __attribute__((address_space(4))) ggml_cuda_gq_args * gq_kargs;
// the arguments are read where they are needed: SGPRs are scarce in the inner loop
#define GQ_ARG(f) (*(const volatile __attribute__((address_space(4))) decltype(ggml_cuda_gq_args::f) *) &ka->f)

// A wave has its part of a tile that was cut between groups. The last wave to come adds up all parts in the order of the
// groups, so the result does not depend on who was last: true for that wave, acc has the sums.
static __device__ __forceinline__ bool gq_join(const gq_kargs ka, float (&acc)[2][GQ_WT], const uint32_t tile,
        const int wave, const int lane
#ifdef GQ_TRACE
        , uint64_t (&gq_t)[3]
#endif
        ) {
#ifdef GQ_TRACE
    gq_t[0] = __builtin_readcyclecounter();
#define GQ_TJ , gq_t
#else
#define GQ_TJ
#endif
    const uint32_t KS = GQ_ARG(K)/64, NT = GQ_ARG(nt)*GQ_ARG(nr), ng = GQ_ARG(ng);
    const uint32_t q = GQ_U(NT/ng), rem = (NT - q*ng)*KS, u = tile - q*ng;
    // group g starts at rem*g/ng: g0 has the first step of this tile. With less steps than groups some have none, the others one
    const uint32_t g0    = GQ_U(((u*KS + 1)*ng + rem - 1)/rem) - 1;
    const uint32_t parts = rem < ng ? KS : GQ_U(((u + 1)*KS*ng + rem - 1)/rem) - g0;
    // [tile][wave][part][row of the wave][token]: the parts to add are neighbours, a page apart each would miss the TLB
    __attribute__((address_space(1))) gq_f4 * const buf = (__attribute__((address_space(1))) gq_f4 *) (GQ_ARG(part) +
        (size_t) ((u*GQ_WAVES + wave)*GQ_MAX_PARTS(KS, ng, rem))*(GQ_WT*GQ_RN)) + lane*2;
    {
        const uint32_t k = rem < ng ? GQ_U(rem*blockIdx.x/ng) - u*KS : blockIdx.x - g0;
        __attribute__((address_space(1))) gq_f4 * o = buf + (size_t) k*(GQ_WT*GQ_RN/4);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float * v = acc[i >> 1] + (i & 1)*4;
            const gq_f4 x = { v[0], v[1], v[2], v[3] };
            o[(i >> 1)*128 + (i & 1)] = x;
        }
    }
    uint32_t * cnt = GQ_ARG(cnt) + u*GQ_WAVES + wave;
    uint32_t c = 0;
    if (lane == 0) {
        c = __hip_atomic_fetch_add(cnt, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    }
    c = GQ_U(c);
#ifdef GQ_TRACE
    gq_t[1] = __builtin_readcyclecounter();
#endif
    if (c + 1 != parts) {
        return false;
    }
#pragma unroll
    for (int j = 0; j < GQ_WT; j++) {
        acc[0][j] = 0.0f;
        acc[1][j] = 0.0f;
    }
    // the next part loads while this one is added
    auto load = [&](gq_f4 (&v)[4], const uint32_t k) MOE_INL {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            v[i] = buf[k*(GQ_WT*GQ_RN/4) + (i >> 1)*128 + (i & 1)];
        }
    };
    gq_f4 v[4], x[4];
    load(x, 0);
    for (uint32_t k = 1; k <= parts; k++) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            v[i] = x[i];
        }
        if (k < parts) {
            load(x, k);
        }
#pragma unroll
        for (int j = 0; j < GQ_WT; j++) {
            acc[0][j] += v[j >> 2][j & 3];
            acc[1][j] += v[2 + (j >> 2)][j & 3];
        }
    }
    if (lane == 0) {
        *cnt = 0; // for the next launch
    }
#ifdef GQ_TRACE
    asm volatile("" : "+v"(acc[0][0]), "+v"(acc[1][7]));
    gq_t[2] = __builtin_readcyclecounter();
#endif
    return true;
}
#endif // defined(GGML_USE_HIP) && defined(GCN)

static __global__ void __attribute__((amdgpu_num_vgpr(64))) __launch_bounds__(64*GQ_WAVES) gq_gemm(const ggml_cuda_gq_args) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const gq_kargs ka = (gq_kargs) __builtin_amdgcn_kernarg_segment_ptr();
    __shared__ moe_i4   lw[GQ_SLOTS][4][GQ_RN]; // [step][quarter of 64 weights][row]
    __shared__ uint32_t ld[GQ_SLOTS][GQ_RN];    // pairs of fp16 scales
    __shared__ uint32_t lc;                     // steps committed to LDS by all waves together

    const int lane = threadIdx.x & 63;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int part = wave >> 1; // each thread brings an eighth of a row
    const int row  = lane + (wave & 1)*64;
    const gq_lptr cnt = (gq_lptr) &lc;

    if (wave == 0 && lane == 0) {
        *cnt = 0;
    }
#ifdef GQ_TRACE
    const uint64_t tb = __builtin_readcyclecounter();
    uint64_t tw = 0, tl = 0, gq_t[3] = {};
#endif
    __syncthreads();

    // n1 steps of whole tiles, then a part of the tiles left over from (tr, sr)
    uint32_t n1, n, tr, sr;
    {
        const uint32_t KS = GQ_ARG(K)/64, NT = GQ_ARG(nt)*GQ_ARG(nr), ng = GQ_ARG(ng);
        const uint32_t q = NT/ng, rem = (NT - q*ng)*KS;
        const uint32_t r0 = gq_first(rem, ng, blockIdx.x), r1 = gq_first(rem, ng, blockIdx.x + 1);
        n1 = GQ_U(q*KS);
        n  = n1 + GQ_U(r1 - r0);
        tr = GQ_U(q*ng + r0/KS);
        sr = GQ_U(r0%KS);
    }
    if (n == 0) {
        return;
    }

    // token stripe and row group of a tile; token tiles vary fastest, so that groups running together share weight rows
    auto place = [&](const uint32_t tile, uint32_t & rg, uint32_t & st, uint32_t & nst) MOE_INL {
        const uint32_t nt = GQ_ARG(nt), ns = GQ_ARG(ns);
        rg = GQ_U(tile/nt);
        const uint32_t tt = tile - rg*nt;
        st  = GQ_U(tt*ns/nt);
        nst = GQ_U((tt + 1)*ns/nt) - st;
    };

    // loads of step p: a quarter of the weights, the scales, and the activations to L2
    uint32_t lt = n1 ? blockIdx.x : tr, ls = n1 ? 0 : sr;
    moe_gptr wb, db, xb;
    uint32_t vq = 0, vd = 0;
    const uint32_t vx = (uint32_t) min(lane, 8)*64;
    auto locate = [&]() MOE_INL {
        uint32_t rg, st, nst;
        place(lt, rg, st, nst);
        const uint32_t KS = GQ_ARG(K)/64, R = GQ_ARG(R), nsub = 2*KS, nsp = (nsub & (nsub - 1)) == 0 ? nsub + 1 : nsub;
        const uint32_t r = min(rg*GQ_RN + row, R - 1);
        vq = r*(nsp*32) + part*8;
        vd = r*(nsp*2);
        wb = (moe_gptr) GQ_ARG(w) + (size_t) (ls*64);
        db = (moe_gptr) GQ_ARG(w) + (size_t) R*nsp*32 + (size_t) (ls*4);
        xb = (moe_gptr) GQ_ARG(x) + (size_t) ((st + min((uint32_t) wave, nst - 1))*KS + ls)*GQ_XS;
    };
    gq_i2    v;
    uint32_t dv = 0;
    int      pf = 0;
    auto issue = [&](const uint32_t p) MOE_INL {
        v = moe_gload<gq_i2>(wb + vq);
        if (part == (int) (p & 7)) {
            dv = moe_gload<gq_u32a2>(db + vd);
        }
        asm volatile("" :: "v"(pf));
        pf = moe_gload<int>(xb + vx);
        wb += (size_t) (GQ_EXP & 2 ? 0 : 64);
        db += (size_t) (GQ_EXP & 2 ? 0 : 4);
        xb += (size_t) GQ_XS;
        ls++;
        if (ls == GQ_U(GQ_ARG(K)/64) || p + 1 == n1) {
            const bool rest = p + 1 >= n1;
            lt = p + 1 == n1 ? tr : lt + (rest ? 1 : GQ_ARG(ng));
            ls = p + 1 == n1 ? sr : 0;
            if (p + 1 < n) {
                locate();
            }
        }
    };
    auto commit = [&](const uint32_t p, const uint32_t sl) MOE_INL {
        ((__attribute__((address_space(3))) gq_i2 *) &lw[sl][part >> 1][row])[part & 1] = v;
        if (part == (int) (p & 7)) {
            ld[sl][row] = dv;
        }
        asm volatile("" ::: "memory");
        if (lane == 0) {
            __atomic_fetch_add(cnt, 1, __ATOMIC_RELAXED); // LDS keeps the order of a wave
        }
    };
    locate();
    issue(0);
    commit(0, 0);
    if (n > 1) {
        issue(1);
    }

    float acc[2][GQ_WT];
    uint32_t ct = n1 ? blockIdx.x : tr, cs = n1 ? 0 : sr, sl = 0, rg = 0, st = 0, nst = 0;
    bool fresh = true;
    gq_stream x;
    int bias = __float_as_int(GQ_BIAS);
    asm volatile("" : "+v"(bias));
    for (uint32_t p = 0; p < n; p++) {
        // the weights of this step have arrived, and the step before the last one is not in use any more
#ifdef GQ_TRACE
        const uint64_t t1 = __builtin_readcyclecounter();
#endif
        uint32_t seen = 0;
        for (int i = 0; i < 1 << 20; i++) { // bounded: a wrong result is better than a hung card
            uint32_t c = 0;
            if (lane == 0) {
                c = *(const volatile __attribute__((address_space(3))) uint32_t *) cnt;
            }
            seen = __builtin_amdgcn_readfirstlane((int) c);
            if (seen >= (p + 1)*GQ_WAVES || (GQ_EXP & 4)) {
                break;
            }
            __builtin_amdgcn_s_sleep(1);
        }
        asm volatile("" ::: "memory");
#if GQ_PRIO == 1
        // the later a wave enters the step, the higher its priority
        seen -= (p + 1)*GQ_WAVES;
        if (seen < GQ_WAVES/4) {
            asm volatile("s_setprio 0");
        } else if (seen < GQ_WAVES/2) {
            asm volatile("s_setprio 1");
        } else if (seen < 3*GQ_WAVES/4) {
            asm volatile("s_setprio 2");
        } else {
            asm volatile("s_setprio 3");
        }
#elif GQ_PRIO == 2
        // in turn
        switch (((wave >> 2) + p) & 3) {
            case 0: asm volatile("s_setprio 0"); break;
            case 1: asm volatile("s_setprio 1"); break;
            case 2: asm volatile("s_setprio 2"); break;
            default: asm volatile("s_setprio 3"); break;
        }
#endif
#ifdef GQ_TRACE
        const uint64_t t2 = __builtin_readcyclecounter();
        tw += t2 - t1;
#endif
        const uint32_t sn = sl == GQ_SLOTS - 1 ? 0 : sl + 1;
        if (p + 1 < n) {
            commit(p + 1, sn);
        }
        if (p + 2 < n) {
            issue(p + 2);
        }

#ifdef GQ_TRACE
        tl += __builtin_readcyclecounter() - t2;
#endif
        if (fresh) {
            place(ct, rg, st, nst);
#pragma unroll
            for (int j = 0; j < GQ_WT; j++) {
                acc[0][j] = 0.0f;
                acc[1][j] = 0.0f;
            }
            x.start((moe_sptr) (uintptr_t) GQ_ARG(x) + (size_t) ((st + min((uint32_t) wave, nst - 1))*(GQ_ARG(K)/64) + cs)*GQ_XS);
            fresh = false;
        }
        if (wave < (int) nst) {
            const uint32_t dw[2] = { ld[sl][lane], ld[sl][lane + 64] };
            {
                const moe_i4 w[2][2] = { { lw[sl][0][lane], lw[sl][1][lane] }, { lw[sl][0][lane + 64], lw[sl][1][lane + 64] } };
                const float dc[2] = { gq_mad<0>(-GQ_BIAS, dw[0], 0.0f), gq_mad<0>(-GQ_BIAS, dw[1], 0.0f) };
                x.four<0, 0>(acc, w, dw, dc, bias);
                x.four<0, 1>(acc, w, dw, dc, bias);
            }
            {
                const moe_i4 w[2][2] = { { lw[sl][2][lane], lw[sl][3][lane] }, { lw[sl][2][lane + 64], lw[sl][3][lane + 64] } };
                const float dc[2] = { gq_mad<1>(-GQ_BIAS, dw[0], 0.0f), gq_mad<1>(-GQ_BIAS, dw[1], 0.0f) };
                x.four<1, 0>(acc, w, dw, dc, bias);
                x.four<1, 1>(acc, w, dw, dc, bias);
            }
#pragma unroll
            for (int j = 0; j < GQ_WT; j++) {
                asm volatile("" : "+v"(acc[0][j]), "+v"(acc[1][j]));
            }
        }
        sl = sn;
        cs++;

        const uint32_t KS = GQ_ARG(K)/64;
        if (cs == KS || p + 1 == n) {
            const bool whole = p < n1;
            if (wave < (int) nst && (whole || gq_join(ka, acc, ct, wave, lane GQ_TJ))) {
                // to [rows, tokens] of the matrix
                const uint32_t R    = GQ_ARG(R);
                const uint32_t row0 = rg*GQ_RN;
                const uint32_t nj   = min((uint32_t) GQ_WT, GQ_ARG(T) - (st + wave)*GQ_WT);
                const uint32_t vr   = lane*4;
                __attribute__((address_space(1))) char * o = (__attribute__((address_space(1))) char *) (GQ_ARG(y) + (size_t) (st + wave)*GQ_WT*R + row0);
                auto flush = [&](const int r) MOE_INL {
                    if (row0 + 64*r + lane < R) {
                        __attribute__((address_space(1))) char * q = o + (size_t) (256*r);
                        auto one = [&](auto J) MOE_INL {
                            constexpr int j = decltype(J)::value;
                            MOE_OPAQUE(q);
                            *(__attribute__((address_space(1))) float *) (q + vr) = acc[r][j];
                            q += (size_t) R*4;
                        };
                        moe_for<0, GQ_WT>(nj, one);
                    }
                };
                flush(0);
                flush(1);
            }
            ct = p + 1 == n1 ? tr : ct + (whole ? GQ_ARG(ng) : 1);
            cs = p + 1 == n1 ? sr : 0;
            fresh = true;
        }
    }
#ifdef GQ_TRACE
    if (lane == 0) {
        uint64_t * o = (uint64_t *) (uintptr_t) GQ_ARG(tr) + (blockIdx.x*GQ_WAVES + wave)*8;
        uint32_t hw; asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID)" : "=s"(hw));
        o[0] = tb; o[1] = __builtin_readcyclecounter(); o[2] = hw; o[3] = tw; o[4] = tl; o[5] = gq_t[0]; o[6] = gq_t[1]; o[7] = gq_t[2];
    }
#endif
#else
    NO_DEVICE_CODE;
#endif
}

static ggml_cuda_gq_args gq_plan(const int64_t K, const int64_t R, const int64_t T) {
    ggml_cuda_gq_args a = {};
    a.K  = K;
    a.R  = R;
    a.T  = T;
    a.ns = (T + GQ_WT - 1)/GQ_WT;
    a.nt = (a.ns + GQ_WAVES - 1)/GQ_WAVES;
    a.nr = (R + GQ_RN - 1)/GQ_RN;
    a.ng = std::min<int64_t>(GQ_CUS, (int64_t) a.nt*a.nr*(K/64));
    return a;
}

size_t ggml_cuda_gq_x_size(const int64_t K, const int64_t T) {
    return (size_t) ((T + GQ_WT - 1)/GQ_WT*(K/64) + 1)*GQ_XS; // the scalar loads run a step ahead
}

size_t ggml_cuda_gq_part_size(const int64_t K, const int64_t R, const int64_t T) {
    const ggml_cuda_gq_args a = gq_plan(K, R, T);
    const uint32_t left = a.nt*a.nr%a.ng, KS = K/64;
    return left == 0 ? 0 : (size_t) left*GQ_PART*GQ_MAX_PARTS(KS, a.ng, left*KS)*sizeof(float);
}

size_t ggml_cuda_gq_cnt_size() {
    return GQ_CUS*GQ_WAVES*sizeof(uint32_t);
}

void ggml_cuda_gq_quantize(const float * v, const int64_t s1, char * x, const int64_t K, const int64_t T, cudaStream_t stream) {
    ggml_cuda_gq_args a = gq_plan(K, 1, T);
    a.x = x;
    const int64_t units = (int64_t) a.ns*GQ_WT*((K/64 + GQ_QS - 1)/GQ_QS);
    gq_quant<<<std::min<int64_t>(GQ_QG, (units + 3)/4), 256, 0, stream>>>(v, s1, a);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_gq_from_blocks(const block_q8_1 * b, const int64_t bs, char * x, const int64_t K, const int64_t T, cudaStream_t stream) {
    ggml_cuda_gq_args a = gq_plan(K, 1, T);
    a.x = x;
    const int64_t units = (int64_t) a.ns*2*((K/64 + 3)/4);
    gq_from_blocks<<<std::min<int64_t>(GQ_QG, (units + 3)/4), 256, 0, stream>>>(b, bs, a);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_gq_gemm(const uint8_t * w, const char * x, float * y, float * part, uint32_t * cnt,
        const int64_t K, const int64_t R, const int64_t T, cudaStream_t stream) {
    ggml_cuda_gq_args a = gq_plan(K, R, T);
    a.x    = x;
    a.w    = w;
    a.y    = y;
    a.part = part;
    a.cnt  = cnt;
    gq_gemm<<<a.ng, 64*GQ_WAVES, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}
