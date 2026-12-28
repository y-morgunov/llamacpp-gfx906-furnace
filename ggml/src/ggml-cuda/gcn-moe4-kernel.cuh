#pragma once
// parts of the expert kernels shared by gcn-moe4.cu and gcn-mx.cu
#include "gcn-moe4.cuh"
#include "gcn-q8.cuh"

#define M4_PF 8 // lines of a prefetch block

static constexpr size_t M4_SGU = (size_t) M4_FF*(M4_NE/32)*18 + (size_t) M4_FF*(M4_NE/256)*4; // bytes of an expert
static constexpr size_t M4_SD  = (size_t) M4_NE*(M4_FF/32)*24, M4_SD8 = (size_t) M4_NE*(M4_FF/32)*34; // down in Q5_1 or Q8_0

static int64_t moe4_max_tiles(const int64_t n_assign) { return n_assign/M4_TN + M4_NEXP; }

// counting sort of the assignments by expert, tiles of up to 64 tokens sorted by size; one workgroup
static __global__ void __launch_bounds__(M4_NEXP) moe4_route(const ggml_cuda_moe4_args a) {
#if defined(GGML_USE_HIP) && defined(GCN)
    __shared__ uint32_t cnt[M4_NEXP], off[M4_NEXP], toff[M4_NEXP], nxt[M4_NEXP], hist[64], hoff[64], sum[8], total;
    const int t = threadIdx.x, lane = t & 63, wave = t >> 6, A = a.T*a.n_used;
    auto expert = [&](const int i) MOE_INL { return a.ids[(int64_t) (i/a.n_used)*a.si1 + i%a.n_used]; };
    auto scan = [&](const uint32_t x) MOE_INL {
        uint32_t o = moe_exscan(x);
        if (lane == 63) {
            sum[wave] = o + x;
        }
        __syncthreads();
#pragma unroll
        for (int w = 0; w < 7; w++) {
            o += w < wave ? sum[w] : 0;
        }
        __syncthreads();
        return o;
    };
    cnt[t] = nxt[t] = 0;
    if (wave == 0) {
        hist[lane] = 0;
    }
    __syncthreads();
    for (int i = t; i < A; i += M4_NEXP) {
        atomicAdd(&cnt[expert(i)], 1u);
    }
    __syncthreads();
    if (a.slot_of && a.slot_of[t] < 0) { // on another card
        cnt[t] = 0;
    }
    __syncthreads();
    // np tiles, rem of them with sz + 1 tokens and then those with sz; hist[64 - size]
    const uint32_t c = cnt[t], np = (c + M4_TN - 1)/M4_TN, sz = np ? c/np : 0, rem = c - sz*np;
    uint32_t o = scan(c);
    off[t]  = o;
    const uint32_t to = scan(np);
    toff[t] = to;
    if (np) {
        if (rem) {
            atomicAdd(&hist[M4_TN - 1 - sz], rem);
        }
        atomicAdd(&hist[M4_TN - sz], np - rem);
    }
    __syncthreads();
    if (wave == 0) {
        const uint32_t h = hist[lane], e = moe_exscan(h);
        hoff[lane] = e;
        if (lane == 63) {
            *a.n_tiles = e + h;
            total      = e + h;
        }
    }
    __syncthreads();
    for (int i = t; i < A; i += M4_NEXP) {
        const int      e = expert(i);
        if (cnt[e] == 0) {
            a.loc[i*2] = ~0u;
            continue;
        }
        const uint32_t k = atomicAdd(&nxt[e], 1u), ce = cnt[e], ne = (ce + M4_TN - 1)/M4_TN, se = ce/ne, re = ce - se*ne, big = re*(se + 1);
        const bool     b = k < big;
        const uint32_t n = b ? se + 1 : se, r0 = b ? k : k - big, q0 = r0/n, q = b ? q0 : re + q0, r = r0 - q0*n, start = k - r;
        a.order[off[e] + k] = i;
        a.loc[i*2]     = off[e] + start + toff[e] + q; // every tile before this one may have an unused token
        a.loc[i*2 + 1] = r | ((n + 1) & ~1u) << 8;
    }
    if (np) {
        uint32_t k1 = rem ? atomicAdd(&hoff[M4_TN - 1 - sz], rem) : 0, k0 = atomicAdd(&hoff[M4_TN - sz], np - rem);
        const uint32_t nt = total, place = a.slot_of ? (uint32_t) a.slot_of[t] : t;
        for (uint32_t q = 0; q < np; q++) {
            const uint32_t n = q < rem ? sz + 1 : sz, k = q < rem ? k1++ : k0++;
            moe4_tile * d = &a.tiles[k < (nt + 1)/2 ? 2*k : 2*(nt - 1 - k) + 1]; // large and small ones take turns
            d->place = place; d->first = o; d->count = n; d->store = o + to + q;
            o += n;
        }
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif
}

#if defined(GGML_USE_HIP) && defined(GCN)
// 64 values, one per lane, as in quantize_q8_1: the packed word, two fp16 scales and two fp16 scale*sum
static __device__ __forceinline__ uint32_t moe4_quant64(const float v, uint32_t & dd, uint32_t & ss) {
    const float  amax = warp_reduce_max<32>(fabsf(v));
    const float  d    = amax/127.0f;
    const int    q    = amax == 0.0f ? 0 : (int) roundf(v/d);
    auto pair = [](const float x) MOE_INL {
        const __half h  = __float2half(x);
        const int    hb = *reinterpret_cast<const uint16_t *>(&h);
        return (uint32_t) __builtin_amdgcn_readlane(hb, 0) | ((uint32_t) __builtin_amdgcn_readlane(hb, 32) << 16);
    };
    dd = pair(d);
    ss = pair(d*warp_reduce_sum<32>((float) q));
    return moe_pack_quad(q);
}
#endif

// quantize the activations and copy them to the places of their experts
template <bool SKIP>
static __global__ void __launch_bounds__(256) moe4_quant_scatter(const ggml_cuda_moe4_args a) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const int t = blockIdx.x, lane = threadIdx.x & 63, step = blockIdx.y*4 + __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    uint32_t dd, ss;
    const uint32_t w = moe4_quant64(a.x[t*a.s1 + step*64 + lane], dd, ss);
    auto line = [&](const int i) MOE_INL {
        const uint32_t * l = a.loc + (size_t) (t*a.n_used + i)*2;
        const uint32_t   r = l[1];
        return (size_t) l[0]*M4_XK + step*(r >> 8) + (r & 255);
    };
    auto here = [&](const int i) MOE_INL { return !SKIP || a.loc[(size_t) (t*a.n_used + i)*2] != ~0u; };
    for (int i = lane & 3; i < a.n_used; i += 4) {
        if (here(i)) {
            *(uint32_t *) (a.xc + line(i)*64 + (lane & ~3)) = w;
        }
    }
    if (lane < a.n_used && here(lane)) {
        *(uint2 *) (a.xs + line(lane)*8) = make_uint2(dd, ss);
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif
}

#if defined(GGML_USE_HIP) && defined(GCN)
// f(VGPR)*s(half h of an SGPR)
template <int h> static __device__ __forceinline__ float moe4_mul(const float f, const int s) {
    float r;
    if constexpr (h == 0) {
        asm("v_fma_mix_f32 %0, %1, %2, 0 op_sel_hi:[0,1,0]" : "=v"(r) : "v"(f), "s"(s));
    } else {
        asm("v_fma_mix_f32 %0, %1, %2, 0 op_sel:[0,1,0] op_sel_hi:[0,1,0]" : "=v"(r) : "v"(f), "s"(s));
    }
    return r;
}
// acc - f*s(half h)
template <int h> static __device__ __forceinline__ float moe4_nmac(float acc, const float f, const int s) {
    if constexpr (h == 0) {
        asm("v_fma_mix_f32 %0, -%1, %2, %0 op_sel_hi:[0,1,0]" : "+v"(acc) : "v"(f), "s"(s));
    } else {
        asm("v_fma_mix_f32 %0, -%1, %2, %0 op_sel:[0,1,0] op_sel_hi:[0,1,0]" : "+v"(acc) : "v"(f), "s"(s));
    }
    return acc;
}
// fp16 half h of a VGPR times f
template <int h> static __device__ __forceinline__ float moe4_half(const uint32_t a, const float f) {
    float r;
    if constexpr (h == 0) {
        asm("v_fma_mix_f32 %0, %1, %2, 0 op_sel_hi:[1,0,0]" : "=v"(r) : "v"(a), "v"(f));
    } else {
        asm("v_fma_mix_f32 %0, %1, %2, 0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "=v"(r) : "v"(a), "v"(f));
    }
    return r;
}

struct moe4_weights { // 64 of a row
    moe_i4 w[4];
    float  d[2], m[2];
};

template <bool MIN>
static __device__ __forceinline__ float moe4_mac(float acc, const moe4_weights & k, const moe_i16 x, const int dx, const int sx) {
    int i0 = 0, i1 = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        i0 = ggml_cuda_dp4a(k.w[j >> 2][j & 3], x[j], i0);
    }
#pragma unroll
    for (int j = 0; j < 8; j++) {
        i1 = ggml_cuda_dp4a(k.w[2 + (j >> 2)][j & 3], x[8 + j], i1);
    }
    acc = fmaf(moe4_mul<0>(k.d[0], dx), (float) i0, acc);
    acc = fmaf(moe4_mul<1>(k.d[1], dx), (float) i1, acc);
    if constexpr (MIN) {
        acc = moe4_nmac<0>(acc, k.m[0], sx);
        acc = moe4_nmac<1>(acc, k.m[1], sx);
    }
    return acc;
}

// the activations of a tile as one stream, two tokens ahead of the products
struct moe4_stream {
    moe_sptr xq, xd;
    moe_i16  x0, x1;
    moe_i4   d;
    uint32_t vx;
    int      pf;
    __device__ __forceinline__ void start(const moe_sptr x, const moe_sptr s) {
        xq = x;
        xd = s;
        vx = (threadIdx.x & (M4_PF - 1))*64;
        x0 = moe_sload_now<moe_i16>(xq);
        x1 = moe_sload_now<moe_i16>(xq + 64);
        d  = moe_sload_now<moe_i4>(xd);
        pf = moe_gload<int>((moe_gptr) (uintptr_t) xq + vx);
    }
    // back: the stream starts again behind the last pair
    template <bool MIN>
    __device__ __forceinline__ void step(float (&acc)[M4_TN], const moe4_weights & k, const int n_pairs, const bool back, const moe_sptr x, const moe_sptr s) {
        auto pair = [&](auto I) MOE_INL {
            constexpr int j = 2*decltype(I)::value;
            MOE_AFTER(xq, x0, x1, d);
            const bool turn = back && j/2 + 1 == n_pairs;
            xq = turn ? x : xq + (size_t) 128;
            xd = turn ? s : xd + (size_t) 16;
            const moe_i16 y0 = moe_sload_now<moe_i16>(xq), y1 = moe_sload_now<moe_i16>(xq + 64);
            const moe_i4  e  = moe_sload_now<moe_i4>(xd);
            if constexpr (j%M4_PF == 0) {
                asm volatile("" :: "v"(pf));
                pf = moe_gload<int>((moe_gptr) (uintptr_t) xq + (size_t) ((M4_PF - 2)*64) + vx);
            }
            __builtin_amdgcn_sched_barrier(0); // or the loads sink below the products
            acc[j]     = moe4_mac<MIN>(acc[j],     k, x0, d.x, d.y);
            acc[j + 1] = moe4_mac<MIN>(acc[j + 1], k, x1, d.z, d.w);
            asm volatile("" : "+v"(acc[j]), "+v"(acc[j + 1])); // or the sums sink below the loop
            x0 = y0; x1 = y1; d = e;
        };
        moe_for<0, M4_TN/2>(n_pairs, pair);
    }
};
#endif
