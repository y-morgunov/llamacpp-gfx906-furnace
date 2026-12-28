#include "gcn-moe4.cuh"
#include "gcn-spread.cuh"
#include "gcn-q8.cuh"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "repack-gcn.cuh"
#include "unary.cuh"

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

// A wave runs 64 weight rows, one per lane, against the tokens of a tile. gate/up: two waves, one per matrix; they swap half of the
// sums at the end and write the quantized SiLU(gate)*up. down: a wave has 4 x 64 rows one after another
// KIND 0: gate and up, 1: down in Q5_1, 2: down in Q8_0
template <int KIND>
static __global__ void __attribute__((amdgpu_num_vgpr(128))) __launch_bounds__(128) moe4_gemm(const ggml_cuda_moe4_args) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const auto ka = (const __attribute__((address_space(4))) ggml_cuda_moe4_args *) __builtin_amdgcn_kernarg_segment_ptr();
#define M4_ARG(f) (*(const volatile __attribute__((address_space(4))) decltype(ggml_cuda_moe4_args::f) *) &ka->f) // SGPRs are scarce in the inner loop
    constexpr bool DOWN = KIND > 0, Q8 = KIND == 2;
    constexpr int KS    = DOWN ? M4_QK : M4_XK;        // steps of a row
    constexpr int NSTEP = M4_XK;                       // steps of a wave
    constexpr int CH    = DOWN ? 2 : 4;                // steps that share a load of scales
    constexpr int NG    = DOWN ? M4_NE/64/(NSTEP/KS)/2 : M4_FF/64; // groups of a tile
    constexpr size_t ROWS = DOWN ? M4_NE : M4_FF, NSUB = KS*2;
    __shared__ float xf[2][M4_TN/2][DOWN ? 1 : 64];

    const uint32_t p = blockIdx.x/NG, part = blockIdx.x%NG;
    if (p >= moe_sload<uint32_t>((moe_sptr) (uintptr_t) M4_ARG(n_tiles))) {
        return;
    }
    const moe_i4   tile  = moe_sload<moe_i4>((moe_sptr) (uintptr_t) (M4_ARG(tiles) + p));
    const uint32_t first = tile.y;
    const int      cnt   = tile.z, even = (cnt + 1) & ~1, n_pairs = even >> 1;
    const int      lane  = threadIdx.x & 63, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const uint32_t row0  = DOWN ? (part*2 + wave)*(NSTEP/KS)*64 : part*64;
    const moe_gptr w0    = (moe_gptr) (DOWN ? M4_ARG(wd) + tile.x*(Q8 ? M4_SD8 : M4_SD) : (wave ? M4_ARG(wu) : M4_ARG(wg)) + tile.x*M4_SGU);
    const moe_sptr xb    = (moe_sptr) (uintptr_t) ((DOWN ? M4_ARG(qc) : M4_ARG(xc)) + (size_t) (uint32_t) tile.w*(KS*64));
    const moe_sptr db    = (moe_sptr) (uintptr_t) ((DOWN ? M4_ARG(qs) : M4_ARG(xs)) + (size_t) (uint32_t) tile.w*(KS*8));

    // planes: [row][block] 16 bytes of nibbles; Q4_K: scale and minimum in 6 bits, two fp16 for 8 blocks; Q5_1: fifth bits, two fp16
    const uint32_t vq = lane*(uint32_t) NSUB*16, v1 = lane*(uint32_t) NSUB*(DOWN ? 4 : 2), v2 = lane*(uint32_t) (DOWN ? NSUB*4 : NSUB/2);
    constexpr size_t P1 = ROWS*NSUB*16, P2 = P1 + ROWS*NSUB*(DOWN ? 4 : 2);
    moe_i4   nw[Q8 ? 4 : 2], ns = {};
    moe_i4   nd = {};
    auto load = [&](const int s) MOE_INL {
        const size_t   r = row0 + s/KS*64;
        const uint32_t k = s%KS;
        if constexpr (Q8) { // [row][block] 32 values, then the fp16 scales
            const moe_gptr b = w0 + (r*NSUB*32 + k*64);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                nw[i] = moe_gload<moe_i4>(b + vq*2 + 16*i);
            }
            nd.x = moe_gload<int>(w0 + (ROWS*NSUB*32 + r*NSUB*2 + k*4) + lane*(uint32_t) NSUB*2);
            return;
        }
        const moe_gptr b = w0 + (r*NSUB*16 + k*32);
        nw[0] = moe_gload<moe_i4>(b + vq);
        nw[1] = moe_gload<moe_i4>(b + vq + 16);
        if (k%CH == 0) {
            ns = *(const __attribute__((address_space(1))) moe_i4u2 *) (w0 + (P1 + r*NSUB*(DOWN ? 4 : 2) + k/CH*16) + v1);
            if constexpr (DOWN) {
                nd = moe_gload<moe_i4>(w0 + (P2 + r*NSUB*4 + k/CH*16) + v2);
            } else {
                nd.x = moe_gload<int>(w0 + (P2 + r*(NSUB/2) + k/CH*4) + v2);
            }
        }
    };
    load(0);
    moe4_stream st;
    st.start(xb, db);

    float acc[M4_TN];
#pragma unroll
    for (int j = 0; j < M4_TN; j++) {
        acc[j] = 0.0f;
    }
    moe_i4 sc = {}, dm = {};
#pragma unroll 1
    for (int s = 0; s < NSTEP; s++) {
        moe4_weights k;
        {
            const moe_i4 n0 = nw[0], n1 = nw[1];
            if constexpr (Q8) {
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    k.w[i] = nw[i];
                }
            }
            if (Q8 || s%CH == 0) {
                sc = ns;
                dm = nd;
            }
            if (s + 1 < NSTEP) {
                load(s + 1);
            }
            const uint32_t F = 0x0F0F0F0Fu;
#pragma unroll
            for (int j = 0; j < 4 && !Q8; j++) {
                k.w[0][j] = n0[j] & F;
                k.w[1][j] = ((uint32_t) n0[j] >> 4) & F;
                k.w[2][j] = n1[j] & F;
                k.w[3][j] = ((uint32_t) n1[j] >> 4) & F;
            }
        }
        const int c = s%CH;
        if constexpr (Q8) {
            k.d[0] = moe4_half<0>(dm.x, 1.0f);
            k.d[1] = moe4_half<1>(dm.x, 1.0f);
        } else if constexpr (DOWN) {
            const uint32_t h[2] = { (uint32_t) (c ? sc.z : sc.x), (uint32_t) (c ? sc.w : sc.y) }, f[2] = { (uint32_t) (c ? dm.z : dm.x), (uint32_t) (c ? dm.w : dm.y) };
#pragma unroll
            for (int b = 0; b < 2; b++) {
#pragma unroll
                for (int j = 0; j < 8; j++) { // group j: of the low nibbles of word j/2 or of the high ones
                    const uint32_t v = __builtin_amdgcn_ubfe(h[b], j*4, 4);
                    k.w[b*2 + (j & 1)][j >> 1] |= ((v*0x204081u) & 0x01010101u) << 4;
                }
                k.d[b] = moe4_half<0>(f[b], 1.0f);
                k.m[b] = moe4_half<1>(f[b], -1.0f);
            }
        } else {
            const uint32_t v = c == 0 ? sc.x : c == 1 ? sc.y : c == 2 ? sc.z : sc.w; // two blocks: scale, minimum
            k.d[0] = moe4_half<0>(dm.x, (float) (v & 255));
            k.m[0] = moe4_half<1>(dm.x, (float) ((v >> 8) & 255));
            k.d[1] = moe4_half<0>(dm.x, (float) ((v >> 16) & 255));
            k.m[1] = moe4_half<1>(dm.x, (float) (v >> 24));
        }
        st.template step<!Q8>(acc, k, n_pairs, DOWN && s%KS == KS - 1, xb, db);

        if (DOWN && s%KS == KS - 1) {
            moe_sptr ob = (moe_sptr) (uintptr_t) (M4_ARG(order) + first);
            const uint32_t vr = lane*4;
            auto flush = [&](auto J) MOE_INL {
                constexpr int j = decltype(J)::value;
                MOE_OPAQUE(ob);
                char * o = (char *) M4_ARG(out) + (size_t) moe_sload<uint32_t>(ob + 4*j)*(M4_NE*4) + (row0 + s/KS*64)*4;
                *(float *) (o + vr) = acc[j];
            };
            moe_for<0, M4_TN>(cnt, flush);
#pragma unroll
            for (int j = 0; j < M4_TN; j++) {
                acc[j] = 0.0f;
            }
        }
    }

    if constexpr (!DOWN) {
        // the wave of gate finishes the even tokens, that of up the odd ones
        auto swap = [&](auto I) MOE_INL {
            constexpr int j = 2*decltype(I)::value;
            xf[wave][j >> 1][lane] = wave ? acc[j] : acc[j + 1];
        };
        moe_for<0, M4_TN/2>(n_pairs, swap);
        __syncthreads();
        const size_t l0 = (size_t) (uint32_t) tile.w*M4_QK + part*even + wave;
        char * o = M4_ARG(qc) + l0*64, * od = M4_ARG(qs) + l0*8;
        auto finish = [&](auto I) MOE_INL {
            constexpr int j = 2*decltype(I)::value;
            const float mine = wave ? acc[j + 1] : acc[j], other = xf[wave ^ 1][j >> 1][lane];
            const float g = wave ? other : mine, u = wave ? mine : other;
            uint32_t dd, ss;
            const uint32_t q = moe4_quant64(ggml_cuda_op_silu_single(g)*u, dd, ss);
            if ((lane & 3) == 0) {
                *(uint32_t *) (o + j*64 + lane) = q;
            }
            if (lane == 0) {
                *(uint2 *) (od + j*8) = make_uint2(dd, ss);
            }
        };
        moe_for<0, M4_TN/2>((cnt + 1 - wave) >> 1, finish);
    }
#else
    NO_DEVICE_CODE;
#endif
}

size_t ggml_cuda_moe4_scratch(const int64_t n) {
    const int64_t nt = moe4_max_tiles(n), ns = n + nt + 8; // the streams read a few lines past the last tile
    return (size_t) ns*(M4_XK + M4_QK)*72 + 4*256 + GGML_PAD(nt*sizeof(moe4_tile), 256) + GGML_PAD(n*sizeof(uint32_t), 256) + GGML_PAD(n*2*sizeof(uint32_t), 256);
}

void ggml_cuda_moe4_ffn(ggml_cuda_moe4_args a, void * scratch, cudaStream_t stream, const bool down_q8, const bool skip) {
    const int64_t n = (int64_t) a.T*a.n_used, nt = moe4_max_tiles(n), ns = n + nt + 8;
    char * p = (char *) scratch;
    auto place = [&](const size_t size) { char * r = p; p += GGML_PAD(size, 256); return r; };
    a.n_tiles = (uint32_t *)  place(4);
    a.tiles   = (moe4_tile *) place(nt*sizeof(moe4_tile));
    a.order   = (uint32_t *)  place(n*sizeof(uint32_t));
    a.loc     = (uint32_t *)  place(n*2*sizeof(uint32_t));
    a.xc      = place((size_t) ns*M4_XK*64);
    a.qc      = place((size_t) ns*M4_QK*64);
    a.xs      = place((size_t) ns*M4_XK*8);
    a.qs      = p;
    moe4_route<<<1, M4_NEXP, 0, stream>>>(a);
    if (skip) {
        moe4_quant_scatter<true><<<dim3(a.T, M4_XK/4), 256, 0, stream>>>(a);
    } else {
        moe4_quant_scatter<false><<<dim3(a.T, M4_XK/4), 256, 0, stream>>>(a);
    }
    moe4_gemm<0><<<nt*(M4_FF/64), 128, 0, stream>>>(a);
    const int64_t nd = nt*(M4_NE/64/(M4_XK/M4_QK)/2);
    if (down_q8) {
        moe4_gemm<2><<<nd, 128, 0, stream>>>(a);
    } else {
        moe4_gemm<1><<<nd, 128, 0, stream>>>(a);
    }
    CUDA_CHECK(cudaGetLastError());
}

// router-weighted sum of 10 experts, four values per lane
static __global__ void __launch_bounds__(256) moe4_reduce(const float * __restrict__ experts, const float * __restrict__ weights, float * __restrict__ dst, const int T) {
#if defined(GGML_USE_HIP) && defined(GCN)
    typedef float f4 __attribute__((ext_vector_type(4)));
    typedef float f8 __attribute__((ext_vector_type(8), aligned(4)));
    typedef float f2 __attribute__((ext_vector_type(2), aligned(4)));
    const uint32_t lane = threadIdx.x & 63, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), U = T*(M4_NE/256);
    for (uint32_t u = blockIdx.x*4 + wave; u < U; u += gridDim.x*4) { // 256 values of a token
        const size_t t = u/(M4_NE/256), col = (u%(M4_NE/256))*256;
        const moe_sptr wp = (moe_sptr) (uintptr_t) (weights + t*10);
        const f8 w = moe_sload<f8>(wp);
        const f2 v = moe_sload<f2>(wp + 32);
        const float * e = experts + t*10*M4_NE + col;
        f4 x[10];
#pragma unroll
        for (int i = 0; i < 10; i++) {
            x[i] = *(const f4 *) (e + i*M4_NE + lane*4);
        }
        f4 s = x[0]*w[0];
#pragma unroll
        for (int i = 1; i < 10; i++) {
            const float q = i < 8 ? w[i & 7] : v[i & 1];
#pragma unroll
            for (int k = 0; k < 4; k++) {
                s[k] = fmaf(x[i][k], q, s[k]);
            }
        }
        *(f4 *) (dst + t*M4_NE + col + lane*4) = s;
    }
#else
    GGML_UNUSED(experts); GGML_UNUSED(weights); GGML_UNUSED(dst); GGML_UNUSED(T);
    NO_DEVICE_CODE;
#endif
}

bool ggml_cuda_moe4_reduce(const float * experts, const float * weights, float * dst, const int64_t n_embd, const int64_t n_tokens, const int n_used, cudaStream_t stream) {
#ifdef GGML_USE_HIP
    static const bool off = getenv("GGML_CUDA_NO_MOE4_FFN") != nullptr;
    if (off || n_embd != M4_NE || n_used != 10 || n_tokens < 25 || ((uintptr_t) experts | (uintptr_t) dst) % 16 != 0) {
        return false;
    }
    moe4_reduce<<<240, 256, 0, stream>>>(experts, weights, dst, (int) n_tokens);
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED(experts); GGML_UNUSED(weights); GGML_UNUSED(dst); GGML_UNUSED(n_embd); GGML_UNUSED(n_tokens); GGML_UNUSED(n_used); GGML_UNUSED(stream);
    return false;
#endif
}

static int moe4_no(const int why) {
    static const bool log = getenv("GGML_CUDA_MOE4_LOG") != nullptr;
    static int left = 20;
    if (log && left > 0) {
        left--;
        fprintf(stderr, "moe4: not used, reason %d\n", why);
    }
    return 0;
}

// MUL_MAT_ID (gate, up) -> GLU -> MUL_MAT_ID (down) at node i; returns the number of nodes done
static int moe4_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
#ifdef GGML_USE_HIP
    static const bool off = getenv("GGML_CUDA_NO_MOE4_FFN") != nullptr;
    const ggml_tensor * m = cgraph->nodes[i];
    if (off || i + 3 >= cgraph->n_nodes || m->src[2]->ne[1] < 25 || ggml_cuda_info().devices[ctx.device].warp_size != 64) {
        return 0;
    }
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU, GGML_OP_MUL_MAT_ID };
    const int out = i + 3;
    if (!ggml_can_fuse_subgraph(cgraph, i, 4, ops, &out, 1)) {
        static const bool log = getenv("GGML_CUDA_MOE4_LOG") != nullptr;
        if (log) {
            for (int k = 0; k < 6 && i + k < cgraph->n_nodes; k++) {
                fprintf(stderr, "moe4 node %d %s %s uses %d\n", k, ggml_op_name(cgraph->nodes[i + k]->op), cgraph->nodes[i + k]->name, ggml_node_get_use_count(cgraph, i + k));
            }
        }
        return moe4_no(2);
    }
    const ggml_tensor * glu = cgraph->nodes[i + 2], * down = cgraph->nodes[i + 3];
    const ggml_tensor * gate = glu->src[0], * up = glu->src[1];
    const ggml_tensor * ids = m->src[2], * x = m->src[1], * slots = m->src[3];
    const bool pair = (gate == m && up == cgraph->nodes[i + 1]) || (up == m && gate == cgraph->nodes[i + 1]);
    if (!pair || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0 || down->src[1] != glu) {
        return moe4_no(3);
    }
    for (const ggml_tensor * t : { gate, up, down }) {
        if (t->src[2] != ids || t->src[3] != slots || (t != down && t->src[1] != x)) {
            return moe4_no(4);
        }
    }
    auto weight = [&](const ggml_tensor * w, const ggml_type type, const int64_t k, const int64_t r) {
        return w->type == type && w->buffer && ggml_backend_buft_is_cuda_repack(w->buffer->buft) &&
            w->ne[0] == k && w->ne[1] == r && (slots || w->ne[2] == M4_NEXP) && w->ne[3] == 1;
    };
    const int64_t T = ids->ne[1], U = ids->ne[0];
    const bool q8 = down->src[0]->type == GGML_TYPE_Q8_0;
    if (!weight(gate->src[0], GGML_TYPE_Q4_K, M4_NE, M4_FF) || !weight(up->src[0], GGML_TYPE_Q4_K, M4_NE, M4_FF) || !weight(down->src[0], q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q5_1, M4_FF, M4_NE) ||
            (slots && (ggml_nelements(slots) != M4_NEXP || slots->type != GGML_TYPE_I32)) ||
            x->type != GGML_TYPE_F32 || x->ne[1] != 1 || x->ne[2] != T || x->ne[3] != 1 || x->nb[0] != sizeof(float) ||
            ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) || U > 64 || T*U > (1 << 20) ||
            down->type != GGML_TYPE_F32 || !ggml_is_contiguous(down)) {
        return moe4_no(5);
    }
    ggml_cuda_moe4_args a = {};
    a.x       = (const float *) x->data;
    a.s1      = x->nb[2]/sizeof(float);
    a.ids     = (const int32_t *) ids->data;
    a.slot_of = slots ? (const int32_t *) slots->data : nullptr;
    a.si1     = ids->nb[1]/sizeof(int32_t);
    a.n_used  = U;
    a.T       = T;
    a.wg      = (const uint8_t *) gate->src[0]->data;
    a.wu      = (const uint8_t *) up->src[0]->data;
    a.wd      = (const uint8_t *) down->src[0]->data;
    a.out     = (float *) down->data; // may lie over x or ids: both are read before the first write
    ggml_cuda_pool_alloc<char> scratch(ctx.pool());
    char * p = scratch.alloc(ggml_cuda_moe4_scratch(T*U) + 256);
    ggml_cuda_spread * parts = slots ? ggml_cuda_spread_find(slots->data) : nullptr;
    if (parts) {
        ggml_cuda_spread_start(ctx, a, *parts);
    }
    ggml_cuda_moe4_ffn(a, (void *) GGML_PAD((uintptr_t) p, 256), ctx.stream(), q8, parts != nullptr);
    return 4;
#else
    GGML_UNUSED(ctx); GGML_UNUSED(cgraph); GGML_UNUSED(i);
    return 0;
#endif
}

int ggml_cuda_try_moe4_ffn(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    const int n = moe4_try(ctx, cgraph, i);
    const ggml_tensor * slots = cgraph->nodes[i]->src[3];
    GGML_ASSERT((n > 0 || slots == nullptr || ggml_cuda_spread_find(slots->data) == nullptr) && "experts on several cards need the fused kernels");
    return n;
}
