#include "gcn-iq-kernel.cuh"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "unary.cuh"

static int64_t iq_max_tiles(const int64_t n_assign) { return n_assign/IQ_TN + IQ_NEXP; }

int ggml_cuda_iq_type(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return IQ_1S;
        case GGML_TYPE_IQ2_XXS: return IQ_2XXS;
        case GGML_TYPE_IQ2_XS:  return IQ_2XS;
        case GGML_TYPE_IQ2_S:   return IQ_2S;
        case GGML_TYPE_IQ3_XXS: return IQ_3XXS;
        case GGML_TYPE_Q2_K:    return IQ_2K;
        default:                return -1;
    }
}

void ggml_cuda_iq_pack(const ggml_type type, const void * src, void * dst, const int64_t K, const int64_t rows) {
    const int t = ggml_cuda_iq_type(type);
    GGML_ASSERT(t >= 0 && K % 256 == 0);
    const iq_fmt f = iq_format(t);
    const size_t G = K/32, rs = iq_row(t, K), bs = ggml_type_size(type);
    const uint8_t * s = (const uint8_t *) src;
    for (int64_t r = 0; r < rows; r++) {
        uint8_t * a = (uint8_t *) dst + r*rs, * b = a + G*f.a, * c = b + G*f.b, * d = c + G*f.c, * end = a + rs;
        for (int64_t i = 0; i < K/256; i++, s += bs, a += 8*f.a, b += 8*f.b, c += 8*f.c, d += f.d) {
            const uint8_t * q = s + 2;
            switch (t) {
                case IQ_1S:   memcpy(a, q, 32); memcpy(b, q + 32, 16); break;
                case IQ_2XXS: memcpy(a, q, 64); break;
                case IQ_2XS:  memcpy(a, q, 64); memcpy(b, q + 64, 8); break;
                case IQ_2S:
                    for (int g = 0; g < 8; g++) {
                        memcpy(a + 8*g, q + 4*g, 4);
                        memcpy(a + 8*g + 4, q + 32 + 4*g, 4);
                    }
                    memcpy(b, q + 64, 8);
                    memcpy(c, q + 72, 8);
                    break;
                case IQ_3XXS: memcpy(a, q, 64); memcpy(b, q + 64, 32); break;
                case IQ_2K: { // scales, weights, d, dmin
                    memcpy(b, s, 16);
                    memset(a, 0, 64);
                    for (int w = 0; w < 256; w++) {
                        const int v = (s[16 + w/128*32 + w%32] >> (w%128/32*2)) & 3;
                        a[w/16*4 + w%4] |= v << (w%16/4*2);
                    }
                    memcpy(d, s + 80, 4);
                } break;
            }
            if (t != IQ_2K) {
                memcpy(d, s, 2);
            }
        }
        memset(d, 0, end - d);
    }
}

// counting sort of the assignments by expert, tiles of up to 64 tokens sorted by size; one workgroup
static __global__ void __launch_bounds__(IQ_NEXP) iq_route(const ggml_cuda_iq_args a) {
#if defined(GGML_USE_HIP) && defined(GCN)
    constexpr int NW = IQ_NEXP/64;
    __shared__ uint32_t cnt[IQ_NEXP], off[IQ_NEXP], toff[IQ_NEXP], nxt[IQ_NEXP], hist[64], hoff[64], sum[NW], total;
    const int t = threadIdx.x, lane = t & 63, wave = t >> 6, A = a.T*a.n_used;
    auto expert = [&](const int i) MOE_INL { return a.ids[(int64_t) (i/a.n_used)*a.si1 + i%a.n_used]; };
    auto scan = [&](const uint32_t x) MOE_INL {
        uint32_t o = moe_exscan(x);
        if (lane == 63) {
            sum[wave] = o + x;
        }
        __syncthreads();
#pragma unroll
        for (int w = 0; w < NW - 1; w++) {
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
    for (int i = t; i < A; i += IQ_NEXP) {
        atomicAdd(&cnt[expert(i)], 1u);
    }
    __syncthreads();
    if (a.slot_of && a.slot_of[t] < 0) { // on another card
        cnt[t] = 0;
    }
    __syncthreads();
    // np tiles, rem of them with sz + 1 tokens and then those with sz; hist[64 - size]
    const uint32_t c = cnt[t], np = (c + IQ_TN - 1)/IQ_TN, sz = np ? c/np : 0, rem = c - sz*np;
    uint32_t o = scan(c);
    off[t]  = o;
    const uint32_t to = scan(np);
    toff[t] = to;
    if (np) {
        if (rem) {
            atomicAdd(&hist[IQ_TN - 1 - sz], rem);
        }
        atomicAdd(&hist[IQ_TN - sz], np - rem);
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
    for (int i = t; i < A; i += IQ_NEXP) {
        const int      e = expert(i);
        if (cnt[e] == 0) {
            a.loc[i*2] = ~0u;
            continue;
        }
        const uint32_t k = atomicAdd(&nxt[e], 1u), ce = cnt[e], ne = (ce + IQ_TN - 1)/IQ_TN, se = ce/ne, re = ce - se*ne, big = re*(se + 1);
        const bool     b = k < big;
        const uint32_t n = b ? se + 1 : se, r0 = b ? k : k - big, q0 = r0/n, q = b ? q0 : re + q0, r = r0 - q0*n, start = k - r;
        a.order[off[e] + k] = i;
        a.loc[i*2]     = off[e] + start + toff[e] + q; // every tile before this one may have an unused token
        a.loc[i*2 + 1] = r | ((n + 1) & ~1u) << 8;
    }
    if (np) {
        uint32_t k1 = rem ? atomicAdd(&hoff[IQ_TN - 1 - sz], rem) : 0, k0 = atomicAdd(&hoff[IQ_TN - sz], np - rem);
        const uint32_t nt = total, place = a.slot_of ? (uint32_t) a.slot_of[t] : t;
        for (uint32_t q = 0; q < np; q++) {
            const uint32_t n = q < rem ? sz + 1 : sz, k = q < rem ? k1++ : k0++;
            iq_tile * d = &a.tiles[k < (nt + 1)/2 ? 2*k : 2*(nt - 1 - k) + 1]; // large and small ones take turns
            d->place = place; d->first = o; d->count = n; d->store = o + to + q;
            o += n;
        }
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif
}

// quantize the activations and copy them to the places of their experts
template <bool SKIP>
static __global__ void __launch_bounds__(256) iq_quant_scatter(const ggml_cuda_iq_args a) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const int t = blockIdx.x, lane = threadIdx.x & 63, step = blockIdx.y*4 + __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    uint32_t dd;
    const uint32_t w = moe_quant64(a.x[t*a.s1 + step*64 + lane], dd);
    auto line = [&](const int i) MOE_INL {
        const uint32_t * l = a.loc + (size_t) (t*a.n_used + i)*2;
        const uint32_t   r = l[1];
        return (size_t) l[0]*IQ_XK + step*(r >> 8) + (r & 255);
    };
    auto here = [&](const int i) MOE_INL { return !SKIP || a.loc[(size_t) (t*a.n_used + i)*2] != ~0u; };
    for (int i = lane & 3; i < a.n_used; i += 4) {
        if (here(i)) {
            *(uint32_t *) (a.xc + line(i)*64 + (lane & ~3)) = w;
        }
    }
    if (lane < a.n_used && here(lane)) {
        *(uint32_t *) (a.xs + line(lane)*4) = dd;
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif
}

// A wave runs 64 weight rows, one per lane, against the tokens of a tile. gate/up: two waves, one per matrix; they swap half of the
// sums at the end and write the quantized SiLU(gate)*up. down: a wave has 2 x 64 rows one after another
template <int F, bool DOWN>
static __global__ void __attribute__((amdgpu_num_vgpr(128))) __launch_bounds__(128) iq_gemm(const ggml_cuda_iq_args) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const auto ka = (const __attribute__((address_space(4))) ggml_cuda_iq_args *) __builtin_amdgcn_kernarg_segment_ptr();
#define IQ_ARG(f) (*(const volatile __attribute__((address_space(4))) decltype(ggml_cuda_iq_args::f) *) &ka->f) // SGPRs are scarce in the inner loop
    constexpr int K     = DOWN ? IQ_FF : IQ_NE, KS = K/64;
    constexpr int NSTEP = DOWN ? 2*KS : KS;                  // steps of a wave
    constexpr int NG    = DOWN ? IQ_NE/64/4 : IQ_FF/64;      // groups of a tile
    constexpr uint32_t RS = iq_row(F, K);
    __shared__ uint32_t lds[iq_words<F>()];
    __shared__ float    xf[2][IQ_TN/4][DOWN ? 1 : 64];

    const uint32_t p = blockIdx.x/NG, part = blockIdx.x%NG;
    if (p >= moe_sload<uint32_t>((moe_sptr) (uintptr_t) IQ_ARG(n_tiles))) {
        return;
    }
    iq_fill<F>(lds, threadIdx.x, 128);
    __syncthreads();
    const moe_i4   tile  = moe_sload<moe_i4>((moe_sptr) (uintptr_t) (IQ_ARG(tiles) + p));
    const uint32_t first = tile.y;
    const int      cnt   = tile.z, even = (cnt + 1) & ~1, n_pairs = even >> 1;
    const int      lane  = threadIdx.x & 63, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const uint32_t row0  = DOWN ? (part*2 + wave)*128 : part*64;
    const moe_gptr w0    = (moe_gptr) (DOWN ? IQ_ARG(wd) + tile.x*IQ_ARG(sd) : (wave ? IQ_ARG(wu) : IQ_ARG(wg)) + tile.x*IQ_ARG(sgu)) + (size_t) row0*RS;
    const moe_sptr xb    = (moe_sptr) (uintptr_t) ((DOWN ? IQ_ARG(qc) : IQ_ARG(xc)) + (size_t) (uint32_t) tile.w*(KS*64));
    const moe_sptr db    = (moe_sptr) (uintptr_t) ((DOWN ? IQ_ARG(qs) : IQ_ARG(xs)) + (size_t) (uint32_t) tile.w*(KS*4));
    const uint32_t vrow  = lane*RS;

    iq_raw next = {};
    iq_load<F, K>(next, w0, vrow, 0);
    iq_stream st;
    st.start(xb, db);

    float acc[IQ_TN];
#pragma unroll
    for (int j = 0; j < IQ_TN; j++) {
        acc[j] = 0.0f;
    }
#pragma unroll 1
    for (int s = 0; s < NSTEP; s++) {
        iq_raw now = next;
        if (s + 1 < NSTEP) {
            iq_load<F, K>(next, w0 + (size_t) ((s + 1)/KS*64*RS), vrow, (s + 1)%KS);
        }
        iq_weights k;
        iq_decode<F>(k, now, (iq_lds) lds);
        const bool last = DOWN && s%KS == KS - 1;
        st.template step<F>(acc, k, n_pairs, last, xb, db);

        if (last) {
            moe_sptr ob = (moe_sptr) (uintptr_t) (IQ_ARG(order) + first);
            const uint32_t vr = lane*4;
            auto flush = [&](auto J) MOE_INL {
                constexpr int j = decltype(J)::value;
                MOE_OPAQUE(ob);
                char * o = (char *) IQ_ARG(out) + (size_t) moe_sload<uint32_t>(ob + 4*j)*(IQ_NE*4) + (row0 + s/KS*64)*4;
                *(float *) (o + vr) = acc[j];
            };
            moe_for<0, IQ_TN>(cnt, flush);
#pragma unroll
            for (int j = 0; j < IQ_TN; j++) {
                acc[j] = 0.0f;
            }
        }
    }

    if constexpr (!DOWN) {
        // the wave of gate finishes the even tokens, that of up the odd ones, half of the tile at a time
        const size_t l0 = (size_t) (uint32_t) tile.w*IQ_QK + part*even + wave;
        char * o = IQ_ARG(qc) + l0*64, * od = IQ_ARG(qs) + l0*4;
        auto part_of = [&](auto H) MOE_INL {
            constexpr int a0 = decltype(H)::value*(IQ_TN/4);
            __syncthreads();
            auto swap = [&](auto I) MOE_INL {
                constexpr int i = decltype(I)::value, j = (a0 + i)*2;
                xf[wave][i][lane] = wave ? acc[j] : acc[j + 1];
            };
            moe_for<0, IQ_TN/4>(n_pairs - a0, swap);
            __syncthreads();
            auto finish = [&](auto I) MOE_INL {
                constexpr int i = decltype(I)::value, j = (a0 + i)*2;
                const float mine = wave ? acc[j + 1] : acc[j], other = xf[wave ^ 1][i][lane];
                const float g = wave ? other : mine, u = wave ? mine : other;
                uint32_t dd;
                const uint32_t q = moe_quant64(ggml_cuda_op_silu_single(g)*u, dd);
                if ((lane & 3) == 0) {
                    *(uint32_t *) (o + j*64 + lane) = q;
                }
                if (lane == 0) {
                    *(uint32_t *) (od + j*4) = dd;
                }
            };
            moe_for<0, IQ_TN/4>(((cnt + 1 - wave) >> 1) - a0, finish);
        };
        part_of(std::integral_constant<int, 0>{});
        part_of(std::integral_constant<int, 1>{});
    }
#else
    NO_DEVICE_CODE;
#endif
}

size_t ggml_cuda_iq_scratch(const int64_t n) {
    const int64_t nt = iq_max_tiles(n), ns = n + nt + 8; // the streams read a few lines past the last tile
    return (size_t) ns*(IQ_XK + IQ_QK)*68 + 4*256 + GGML_PAD(nt*sizeof(iq_tile), 256) + GGML_PAD(n*sizeof(uint32_t), 256) + GGML_PAD(n*2*sizeof(uint32_t), 256);
}

static void iq_layout(ggml_cuda_iq_args & a, void * scratch) {
    const int64_t n = (int64_t) a.T*a.n_used, nt = iq_max_tiles(n), ns = n + nt + 8;
    char * p = (char *) scratch;
    auto place = [&](const size_t size) { char * r = p; p += GGML_PAD(size, 256); return r; };
    a.n_tiles = (uint32_t *) place(4);
    a.tiles   = (iq_tile *)  place(nt*sizeof(iq_tile));
    a.order   = (uint32_t *) place(n*sizeof(uint32_t));
    a.loc     = (uint32_t *) place(n*2*sizeof(uint32_t));
    a.xc      = place((size_t) ns*IQ_XK*64);
    a.qc      = place((size_t) ns*IQ_QK*64);
    a.xs      = place((size_t) ns*IQ_XK*4);
    a.qs      = p;
}

template <bool DOWN> static void iq_launch(const ggml_cuda_iq_args & a, const int type, cudaStream_t stream) {
    const int64_t n = iq_max_tiles((int64_t) a.T*a.n_used)*(DOWN ? IQ_NE/64/4 : IQ_FF/64);
    switch (type) {
        case IQ_1S:   iq_gemm<IQ_1S,   DOWN><<<n, 128, 0, stream>>>(a); break;
        case IQ_2XXS: iq_gemm<IQ_2XXS, DOWN><<<n, 128, 0, stream>>>(a); break;
        case IQ_2S:   iq_gemm<IQ_2S,   DOWN><<<n, 128, 0, stream>>>(a); break;
        case IQ_2XS:  iq_gemm<IQ_2XS,  DOWN><<<n, 128, 0, stream>>>(a); break;
        case IQ_3XXS: iq_gemm<IQ_3XXS, DOWN><<<n, 128, 0, stream>>>(a); break;
        case IQ_2K:   iq_gemm<IQ_2K,   DOWN><<<n, 128, 0, stream>>>(a); break;
        default: GGML_ABORT("low-bit experts: unknown type");
    }
}

void ggml_cuda_iq_ffn(ggml_cuda_iq_args a, const int t_gu, const int t_d, void * scratch, cudaStream_t stream, const bool skip) {
    iq_layout(a, scratch);
    iq_route<<<1, IQ_NEXP, 0, stream>>>(a);
    if (skip) {
        iq_quant_scatter<true><<<dim3(a.T, IQ_XK/4), 256, 0, stream>>>(a);
    } else {
        iq_quant_scatter<false><<<dim3(a.T, IQ_XK/4), 256, 0, stream>>>(a);
    }
    iq_launch<false>(a, t_gu, stream);
    iq_launch<true>(a, t_d, stream);
    CUDA_CHECK(cudaGetLastError());
}

// router-weighted sum of 6 experts, four values per lane
static __global__ void __launch_bounds__(256) iq_reduce(const float * __restrict__ experts, const float * __restrict__ weights, float * __restrict__ dst, const int T) {
#if defined(GGML_USE_HIP) && defined(GCN)
    typedef float f4 __attribute__((ext_vector_type(4)));
    typedef float f2 __attribute__((ext_vector_type(2), aligned(4)));
    typedef float f4u __attribute__((ext_vector_type(4), aligned(4)));
    const uint32_t lane = threadIdx.x & 63, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), U = T*(IQ_NE/256);
    for (uint32_t u = blockIdx.x*4 + wave; u < U; u += gridDim.x*4) { // 256 values of a token
        const size_t t = u/(IQ_NE/256), col = (u%(IQ_NE/256))*256;
        const moe_sptr wp = (moe_sptr) (uintptr_t) (weights + t*IQ_USED);
        const f4u w = moe_sload<f4u>(wp);
        const f2  v = moe_sload<f2>(wp + 16);
        const float * e = experts + t*IQ_USED*IQ_NE + col;
        f4 x[IQ_USED];
#pragma unroll
        for (int i = 0; i < IQ_USED; i++) {
            x[i] = *(const f4 *) (e + i*IQ_NE + lane*4);
        }
        f4 s = x[0]*w[0];
#pragma unroll
        for (int i = 1; i < IQ_USED; i++) {
            const float q = i < 4 ? w[i & 3] : v[i & 1];
#pragma unroll
            for (int k = 0; k < 4; k++) {
                s[k] = fmaf(x[i][k], q, s[k]);
            }
        }
        *(f4 *) (dst + t*IQ_NE + col + lane*4) = s;
    }
#else
    GGML_UNUSED(experts); GGML_UNUSED(weights); GGML_UNUSED(dst); GGML_UNUSED(T);
    NO_DEVICE_CODE;
#endif
}

bool ggml_cuda_iq_reduce(const float * experts, const float * weights, float * dst, const int64_t n_embd, const int64_t n_tokens, const int n_used, cudaStream_t stream) {
    if (n_embd != IQ_NE || n_used != IQ_USED || ((uintptr_t) experts | (uintptr_t) dst) % 16 != 0) {
        return false;
    }
    iq_reduce<<<240, 256, 0, stream>>>(experts, weights, dst, (int) n_tokens);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
