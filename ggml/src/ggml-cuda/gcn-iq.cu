#include "gcn-iq-kernel.cuh"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "unary.cuh"
#include <algorithm>

#ifndef IQ_GROUPS
#define IQ_GROUPS 480 // of a product, twice what the cards run at once
#endif
static int iq_win_tiles(const int n_win) { return n_win/32 + IQ_NEXP + 2; } // tiles of experts with more than one have more than 32 tokens
static int iq_win_rows (const int n_win) { return n_win + IQ_TN + iq_win_tiles(n_win); }

// counting sort of the assignments by expert, tiles of up to 64 tokens; one workgroup
static __global__ void __launch_bounds__(IQ_NEXP) iq_route(const ggml_cuda_iq_args a, const int wt) {
#if defined(GGML_USE_HIP) && defined(GCN)
    constexpr int NW = IQ_NEXP/64;
    __shared__ uint32_t cnt[IQ_NEXP], off[IQ_NEXP], toff[IQ_NEXP], nxt[IQ_NEXP], hist[IQ_WINS][64], first[IQ_WINS], sum[NW];
    const int t = threadIdx.x, lane = t & 63, wave = t >> 6, A = a.T*IQ_USED;
    const uint32_t win = a.n_win;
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
    for (int i = t; i < IQ_WINS*64; i += IQ_NEXP) {
        hist[i/64][i%64] = 0;
    }
    if (t < IQ_WINS) {
        first[t] = ~0u;
    }
    __syncthreads();
    for (int i = t; i < A; i += IQ_NEXP) {
        atomicAdd(&cnt[a.ids[i]], 1u);
    }
    __syncthreads();
    const int place = a.slot_of[t];
    if (place < 0) {
        cnt[t] = 0;
    }
    __syncthreads();
    // np tiles, rem of them with sz + 1 tokens and then those with sz
    const uint32_t c = cnt[t], np = (c + IQ_TN - 1)/IQ_TN, sz = np ? c/np : 0, rem = c - sz*np, o = scan(c), to = scan(np);
    off[t]  = o;
    toff[t] = to;
    uint32_t f = o;
    for (uint32_t q = 0; q < np; q++) {
        const uint32_t n = q < rem ? sz + 1 : sz;
        atomicAdd(&hist[f/win][IQ_TN - n], 1u);
        atomicMin(&first[f/win], to + q);
        f += n;
    }
    __syncthreads();
    // positions in a window: large tiles first
    for (int w = wave; w < IQ_WINS; w += NW) {
        const uint32_t h = hist[w][lane], e = moe_exscan(h);
        hist[w][lane] = e;
        if (lane == 63 && w*win < (uint32_t) A) {
            a.n_tiles[w] = e + h;
            a.n_next[w*2] = a.n_next[w*2 + 1] = 0;
        }
    }
    __syncthreads();
    f = o;
    for (uint32_t q = 0; q < np; q++) {
        const uint32_t n = q < rem ? sz + 1 : sz, w = f/win;
        iq_tile * d = &a.tiles[w*wt + atomicAdd(&hist[w][IQ_TN - n], 1u)];
        d->place = place; d->count = n; d->store = f - w*win + to + q - first[w];
        d->shares = a.side < 0 ? IQ_SH << 8 : iq_first(t, a.side) | iq_first(t, a.side + 1) << 8;
        f += n;
    }
    for (int i = t; i < A; i += IQ_NEXP) {
        const int      e = a.ids[i];
        if (cnt[e] == 0) {
            a.loc[i*2] = ~0u;
            continue;
        }
        const uint32_t k = atomicAdd(&nxt[e], 1u), ce = cnt[e], ne = (ce + IQ_TN - 1)/IQ_TN, se = ce/ne, re = ce - se*ne, big = re*(se + 1);
        const bool     b = k < big;
        const uint32_t n = b ? se + 1 : se, r0 = b ? k : k - big, q0 = r0/n, q = b ? q0 : re + q0, r = r0 - q0*n, start = off[e] + k - r, w = start/win;
        a.loc[i*2]     = (start - w*win + toff[e] + q - first[w]) | w << 24;
        a.loc[i*2 + 1] = r | ((n + 1) & ~1u) << 8;
    }
#else
    GGML_UNUSED(a); GGML_UNUSED(wt);
    NO_DEVICE_CODE;
#endif
}

static __global__ void __launch_bounds__(256) iq_quant(const float * __restrict__ x, const int64_t s1, int8_t * __restrict__ q, uint32_t * __restrict__ qs) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const int t = blockIdx.x, lane = threadIdx.x & 63, step = blockIdx.y*4 + (threadIdx.x >> 6);
    uint32_t dd;
    const uint32_t w = moe_quant64(x[t*s1 + step*64 + lane], dd);
    if ((lane & 3) == 0) {
        *(uint32_t *) (q + (size_t) t*IQ_NE + step*64 + lane) = w;
    }
    if (lane == 0) {
        qs[(size_t) t*IQ_XK + step] = dd;
    }
#else
    GGML_UNUSED(x); GGML_UNUSED(s1); GGML_UNUSED(q); GGML_UNUSED(qs);
    NO_DEVICE_CODE;
#endif
}

// the activations to the rows of a window. A wave copies 16 lines of a token or all its scales
static __global__ void __launch_bounds__(256) iq_scatter(const ggml_cuda_iq_args a, const uint32_t win) {
#if defined(GGML_USE_HIP) && defined(GCN)
    constexpr uint32_t P = IQ_XK/16 + 1;
    const uint32_t lane = threadIdx.x & 63, N = a.T*P;
    if (moe_sload<uint32_t>((moe_sptr) (uintptr_t) (a.n_tiles + win)) == 0) {
        return;
    }
    for (uint32_t u = blockIdx.x*4 + __builtin_amdgcn_readfirstlane(threadIdx.x >> 6); u < N; u += gridDim.x*4) {
        const uint32_t t = u/P, p = u - t*P;
        const moe_sptr l = (moe_sptr) (uintptr_t) (a.loc + (size_t) t*IQ_USED*2);
        moe_i4   v = {};
        uint32_t s0 = 0, s1 = 0;
        bool     read = false;
#pragma unroll 1
        for (int i = 0; i < IQ_USED; i++) {
            const moe_i2 r = moe_sload<moe_i2>(l + (size_t) (i*8));
            if ((uint32_t) r.x >> 24 != win) {
                continue;
            }
            const uint32_t store = r.x & 0xFFFFFF, even = (uint32_t) r.y >> 8, at = r.y & 255;
            if (p < P - 1) {
                if (!read) {
                    v = *(const moe_i4 *) (a.q + (size_t) t*IQ_NE + p*1024 + lane*16);
                    read = true;
                }
                const uint32_t step = p*16 + lane/4;
                *(moe_i4 *) (a.xc + ((size_t) store*IQ_XK + step*even + at)*64 + (lane & 3)*16) = v;
            } else {
                if (!read) {
                    s0 = a.qs[(size_t) t*IQ_XK + lane];
                    s1 = lane < IQ_XK - 64 ? a.qs[(size_t) t*IQ_XK + 64 + lane] : 0;
                    read = true;
                }
                *(uint32_t *) (a.xs + ((size_t) store*IQ_XK + lane*even + at)*4) = s0;
                if (lane < IQ_XK - 64) {
                    *(uint32_t *) (a.xs + ((size_t) store*IQ_XK + (64 + lane)*even + at)*4) = s1;
                }
            }
        }
    }
#else
    GGML_UNUSED(a); GGML_UNUSED(win);
    NO_DEVICE_CODE;
#endif
}

// A wave runs 64 weight rows, one per lane, against the tokens of a tile. gate/up: two waves, one per matrix; they swap half of the
// sums at the end and write the quantized SiLU(gate)*up. down: a wave has 2 x 64 rows one after another.
// The groups take the parts of the tiles one after another: nobody knows how many there are when the kernel starts, a group per part would be mostly empty ones
template <int F, bool DOWN>
static __global__ void __attribute__((amdgpu_num_vgpr(128))) __launch_bounds__(128) iq_gemm(const ggml_cuda_iq_args, const uint32_t, const uint32_t) { // window, tiles of one at most
#if defined(GGML_USE_HIP) && defined(GCN)
    const auto ka = (const __attribute__((address_space(4))) ggml_cuda_iq_args *) __builtin_amdgcn_kernarg_segment_ptr();
#define IQ_ARG(f) (*(const volatile __attribute__((address_space(4))) decltype(ggml_cuda_iq_args::f) *) &ka->f) // SGPRs are scarce in the inner loop
    constexpr int K     = DOWN ? IQ_FF : IQ_NE, KS = K/64;
    constexpr int NG    = DOWN ? IQ_NE/64/4 : IQ_FF/64;      // groups of a tile
    constexpr uint32_t RS = iq_row(F);
    __shared__ uint32_t lds[iq_words<F>()];
    __shared__ float    xf[2][IQ_TN/4][DOWN ? 1 : 64];

    const uint32_t win = *(const __attribute__((address_space(4))) uint32_t *) (ka + 1), first = win*(uint32_t) *(const __attribute__((address_space(4))) uint32_t *) ((const __attribute__((address_space(4))) uint32_t *) (ka + 1) + 1);
    const uint32_t most = !DOWN && IQ_ARG(side) >= 0 ? (IQ_SH/2 + 1)*4 : NG; // parts of a tile, a side has 4 or 5 shares
    const uint32_t n_parts = moe_sload<uint32_t>((moe_sptr) (uintptr_t) (IQ_ARG(n_tiles) + win))*most;
    if (blockIdx.x >= n_parts) {
        return;
    }
    uint32_t * const job = (uint32_t *) &xf[0][0][0]; // LDS of its own would leave a group less on a CU
    iq_fill<F>(lds, threadIdx.x, 128);
#pragma unroll 1
  while (true) {
    __syncthreads();
    if (threadIdx.x == 0) {
        *job = atomicAdd(IQ_ARG(n_next) + win*2 + (DOWN ? 1 : 0), 1u);
    }
    __syncthreads();
    const uint32_t u = __builtin_amdgcn_readfirstlane(*job);
    if (u >= n_parts) {
        break;
    }
    const uint32_t p = u/most;
    const moe_i4   tile  = moe_sload<moe_i4>((moe_sptr) (uintptr_t) (IQ_ARG(tiles) + first + p));
    const uint32_t sh0   = tile.w & 255, sh1 = (uint32_t) tile.w >> 8;
    const uint32_t part = u - p*most + (DOWN ? 0 : sh0*4);
    if (!DOWN && part/4 >= sh1) {
        continue;
    }
    __syncthreads();
    const uint32_t store = tile.z;
    const int      cnt   = tile.y, even = (cnt + 1) & ~1, n_pairs = even >> 1;
    const int      lane  = threadIdx.x & 63, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const uint32_t row0  = DOWN ? (part*2 + wave)*128 : part*64;
    const uint32_t share = IQ_ARG(share);
    const moe_gptr w0    = (moe_gptr) IQ_ARG(base) + (size_t) (uint32_t) tile.x*256 + (size_t) (DOWN ? IQ_ARG(down) : part/4*share + (wave*256 + part%4*64)*RS);
    const int      c0    = DOWN ? sh0*4 : 0, KN = DOWN ? (sh1 - sh0)*4 : KS, n_step = DOWN ? 2*KN : KN; // columns / 64 of the shares, steps of a wave
    const moe_sptr xb    = (moe_sptr) (uintptr_t) ((DOWN ? IQ_ARG(qc) : IQ_ARG(xc)) + ((size_t) store*KS + c0*even)*64);
    const moe_sptr db    = (moe_sptr) (uintptr_t) ((DOWN ? IQ_ARG(qx) : IQ_ARG(xs)) + ((size_t) store*KS + c0*even)*4);

    iq_raw   next = {};
    iq_ahead ahead = {};
    auto load = [&](const int s) MOE_INL {
        if constexpr (DOWN) {
            const int c = c0 + (s < KN ? s : s - KN);
            iq_next_cols<F>(next, ahead, w0 + (size_t) (c/4*share), row0 + (s < KN ? 0 : 64), c%4);
        } else {
            iq_next_row<F>(next, ahead, w0, s);
        }
    };
    load(0);
    iq_stream st;
    st.start(xb, db);

    float acc[IQ_TN];
#pragma unroll
    for (int j = 0; j < IQ_TN; j++) {
        acc[j] = 0.0f;
    }
#pragma unroll 1
    for (int s = 0; s < n_step; s++) {
        iq_raw now = next;
        if (s + 1 < n_step) {
            load(s + 1);
        }
        iq_weights k;
        iq_decode<F>(k, now, (iq_lds) lds);
        const bool last = DOWN && (s == KN - 1 || s == 2*KN - 1);
        st.template step<F>(acc, k, n_pairs, last, xb, db);

        if (last) {
            char * o = (char *) IQ_ARG(out) + (size_t) store*(IQ_NE*4) + (row0 + (s < KN ? 0 : 64))*4;
            const uint32_t vr = lane*4;
            auto flush = [&](auto J) MOE_INL {
                constexpr int j = decltype(J)::value;
                MOE_OPAQUE(o);
                *(float *) (o + (size_t) (j*(IQ_NE*4)) + vr) = acc[j];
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
        const size_t l0 = (size_t) store*IQ_QK + part*even + wave;
        char * o = IQ_ARG(qc) + l0*64, * od = IQ_ARG(qx) + l0*4;
        const float limit = IQ_ARG(limit);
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
                const uint32_t q = moe_quant64(ggml_cuda_op_swiglu_clamp_single(g, u, limit), dd);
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
  }
#else
    NO_DEVICE_CODE;
#endif
}

// y (+)= weights*outputs of the experts of a window
template <bool FIRST>
static __global__ void __launch_bounds__(256) iq_reduce(const ggml_cuda_iq_args a, const uint32_t win) {
#if defined(GGML_USE_HIP) && defined(GCN)
    typedef float f4 __attribute__((ext_vector_type(4)));
    constexpr uint32_t P = IQ_NE/256;
    const uint32_t lane = threadIdx.x & 63, N = a.T*P;
    if (!FIRST && moe_sload<uint32_t>((moe_sptr) (uintptr_t) (a.n_tiles + win)) == 0) {
        return;
    }
    for (uint32_t u = blockIdx.x*4 + __builtin_amdgcn_readfirstlane(threadIdx.x >> 6); u < N; u += gridDim.x*4) { // 256 values of a token
        const uint32_t t = u/P, col = (u - t*P)*256;
        const moe_sptr l = (moe_sptr) (uintptr_t) (a.loc + (size_t) t*IQ_USED*2), wp = (moe_sptr) (uintptr_t) (a.w + (size_t) t*IQ_USED);
        f4 * d = (f4 *) (a.y + (size_t) t*IQ_NE + col) + lane;
        f4   s = { 0.0f, 0.0f, 0.0f, 0.0f };
        bool any = FIRST;
#pragma unroll 1
        for (int i = 0; i < IQ_USED; i++) {
            const moe_i2 r = moe_sload<moe_i2>(l + (size_t) (i*8));
            if ((uint32_t) r.x >> 24 != win) {
                continue;
            }
            any = true;
            const float w = moe_sload<float>(wp + (size_t) (i*4));
            const f4    x = *(const f4 *) (a.out + (size_t) (uint32_t) ((r.x & 0xFFFFFF) + (r.y & 255))*IQ_NE + col + lane*4);
#pragma unroll
            for (int k = 0; k < 4; k++) {
                s[k] = fmaf(x[k], w, s[k]);
            }
        }
        if (any) {
            *d = FIRST ? s : *d + s;
        }
    }
#else
    GGML_UNUSED(a); GGML_UNUSED(win);
    NO_DEVICE_CODE;
#endif
}

static size_t iq_layout(ggml_cuda_iq_args & a, void * scratch) {
    const int64_t n = (int64_t) a.T*IQ_USED, nw = (n + a.n_win - 1)/a.n_win, rows = iq_win_rows(a.n_win) + 8; // the streams read a few lines past the last tile
    char * p = (char *) scratch;
    auto place = [&](const size_t size) { char * r = p; p += GGML_PAD(size, 256); return r; };
    a.n_tiles = (uint32_t *) place(IQ_WINS*4);
    a.n_next  = (uint32_t *) place(IQ_WINS*8);
    a.tiles   = (iq_tile *)  place(nw*iq_win_tiles(a.n_win)*sizeof(iq_tile));
    a.loc     = (uint32_t *) place(n*2*sizeof(uint32_t));
    a.xc      = place((size_t) rows*IQ_XK*64);
    a.qc      = place((size_t) rows*IQ_QK*64);
    a.xs      = place((size_t) rows*IQ_XK*4);
    a.qx      = place((size_t) rows*IQ_QK*4);
    a.out     = (float *) place((size_t) rows*IQ_NE*4);
    return p - (char *) scratch;
}

size_t ggml_cuda_iq_scratch(const int64_t T, const int n_win) {
    ggml_cuda_iq_args a = {};
    a.T     = (int32_t) T;
    a.n_win = n_win;
    return iq_layout(a, nullptr);
}

template <bool DOWN> static void iq_launch(const ggml_cuda_iq_args & a, const int type, const uint32_t w, cudaStream_t stream) {
    const uint32_t wt = iq_win_tiles(a.n_win);
    const int      n  = std::min<int>(IQ_GROUPS, wt*(DOWN ? IQ_NE/64/4 : IQ_FF/64));
    switch (type) {
        case IQ_1S:   iq_gemm<IQ_1S,   DOWN><<<n, 128, 0, stream>>>(a, w, wt); break;
        case IQ_2XXS: iq_gemm<IQ_2XXS, DOWN><<<n, 128, 0, stream>>>(a, w, wt); break;
        case IQ_2S:   iq_gemm<IQ_2S,   DOWN><<<n, 128, 0, stream>>>(a, w, wt); break;
        case IQ_2XS:  iq_gemm<IQ_2XS,  DOWN><<<n, 128, 0, stream>>>(a, w, wt); break;
        case IQ_3XXS: iq_gemm<IQ_3XXS, DOWN><<<n, 128, 0, stream>>>(a, w, wt); break;
        case IQ_2K:   iq_gemm<IQ_2K,   DOWN><<<n, 128, 0, stream>>>(a, w, wt); break;
        default: GGML_ABORT("low-bit experts: unknown type");
    }
}

void ggml_cuda_iq_quant(const float * x, const int64_t s1, int8_t * q, uint32_t * qs, const int T, cudaStream_t stream) {
    iq_quant<<<dim3(T, IQ_XK/4), 256, 0, stream>>>(x, s1, q, qs);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_iq_pass(ggml_cuda_iq_args a, const int t_gu, const int t_d, void * scratch, const bool first, cudaStream_t stream) {
    GGML_ASSERT(a.n_win >= IQ_TN && a.n_win < 1 << 23 && (int64_t) a.T*IQ_USED <= (int64_t) a.n_win*IQ_WINS);
    a.share = iq_share(t_gu, t_d);
    a.down  = 512*iq_row(t_gu);
    iq_layout(a, scratch);
    iq_route<<<1, IQ_NEXP, 0, stream>>>(a, iq_win_tiles(a.n_win));
    for (uint32_t w = 0; w*a.n_win < (uint32_t) a.T*IQ_USED; w++) {
        iq_scatter<<<std::min(480, (a.T*(IQ_XK/16 + 1) + 3)/4), 256, 0, stream>>>(a, w);
        iq_launch<false>(a, t_gu, w, stream);
        iq_launch<true>(a, t_d, w, stream);
        const int n = std::min(480, (a.T*(IQ_NE/256) + 3)/4);
        if (first && w == 0) {
            iq_reduce<true><<<n, 256, 0, stream>>>(a, w);
        } else {
            iq_reduce<false><<<n, 256, 0, stream>>>(a, w);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}
