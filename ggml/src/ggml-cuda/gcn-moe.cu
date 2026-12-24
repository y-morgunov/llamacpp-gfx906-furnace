#include "gcn-moe.cuh"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "repack-gcn.cuh"
#include "unary.cuh"

#include <type_traits>
#define MOE_GW 2 // waves of a group
#define MOE_PF 8 // tokens of a prefetch block

#if defined(GGML_USE_HIP) && defined(GCN)
#define MOE_INL __attribute__((always_inline))
typedef int moe_i4   __attribute__((ext_vector_type(4)));
typedef int moe_i4u2 __attribute__((ext_vector_type(4), aligned(2)));
typedef int moe_i16  __attribute__((ext_vector_type(16), aligned(4)));
typedef int moe_i2   __attribute__((ext_vector_type(2), aligned(4)));
typedef const __attribute__((address_space(4))) char * moe_sptr; // scalar loads
typedef const __attribute__((address_space(1))) char * moe_gptr;

template <typename T>
static __device__ __forceinline__ T moe_sload(const moe_sptr p) {
    return *(const __attribute__((address_space(4))) T *) p;
}

static __device__ __forceinline__ uint32_t moe_exscan(uint32_t x) { // exclusive prefix sum over a wave
    const int lane = threadIdx.x & 63;
    uint32_t s = ggml_cuda_shfl_up(x, 1, 64);
    s = lane >= 1 ? s : 0;
#pragma unroll
    for (int o = 1; o < 64; o <<= 1) {
        const uint32_t u = ggml_cuda_shfl_up(s, o, 64);
        s += lane >= o ? u : 0;
    }
    return s;
}

// bytes of the four lanes of a quad in one word, the same in each lane
static __device__ __forceinline__ uint32_t moe_pack_quad(const int q) {
    uint32_t w = ((uint32_t) q & 255u) << (8*(threadIdx.x & 3));
    w |= (uint32_t) __builtin_amdgcn_update_dpp((int) w, (int) w, 0xB1, 0xF, 0xF, true);
    w |= (uint32_t) __builtin_amdgcn_update_dpp((int) w, (int) w, 0x4E, 0xF, 0xF, true);
    return w;
}

// arithmetic of quantize_q8_1 for 64 values, one per lane; returns the packed word, dd gets both fp16 scales
static __device__ __forceinline__ uint32_t moe_quant64(const float v, uint32_t & dd) {
    const float  amax = warp_reduce_max<32>(fabsf(v));
    const float  d    = amax / 127.0f;
    const int8_t q    = amax == 0.0f ? 0 : roundf(v / d);
    const __half h    = __float2half(d);
    const int    hb   = *reinterpret_cast<const uint16_t *>(&h);
    dd = (uint32_t) __builtin_amdgcn_readlane(hb, 0) | ((uint32_t) __builtin_amdgcn_readlane(hb, 32) << 16);
    return moe_pack_quad(q);
}
#endif // defined(GGML_USE_HIP) && defined(GCN)

// counting sort of the assignments by expert, tiles of up to MOE_TN tokens sorted by size; one workgroup
static __global__ void __launch_bounds__(MOE_NEXP) moe_route(const ggml_cuda_moe_args a) {
#if defined(GGML_USE_HIP) && defined(GCN)
    __shared__ uint32_t cnt[MOE_NEXP], off[MOE_NEXP], nxt[MOE_NEXP], hist[64], hoff[64], sum[4];
    const int t    = threadIdx.x;
    const int lane = t & 63;
    const int wave = t >> 6;
    const int A    = a.T*a.n_used;
    cnt[t] = 0;
    nxt[t] = 0;
    if (wave == 0) {
        hist[lane] = 0;
    }
    __syncthreads();
    for (int i = t; i < A; i += MOE_NEXP) {
        atomicAdd(&cnt[a.ids[(int64_t) (i/a.n_used)*a.si1 + i%a.n_used]], 1u);
    }
    __syncthreads();

    const uint32_t c = cnt[t];
    uint32_t       o = moe_exscan(c);
    if (lane == 63) {
        sum[wave] = o + c;
    }
    __syncthreads();
#pragma unroll
    for (int w = 0; w < 3; w++) {
        o += w < wave ? sum[w] : 0;
    }
    off[t] = o;

    // np tiles of sz or sz + 1 tokens, hist[64 - size]
    const uint32_t np  = (c + MOE_TN - 1)/MOE_TN;
    const uint32_t sz  = np ? c/np : 0;
    const uint32_t rem = c - sz*np;
    if (np) {
        if (rem) {
            atomicAdd(&hist[MOE_TN - 1 - sz], rem);
        }
        atomicAdd(&hist[MOE_TN - sz], np - rem);
    }
    __syncthreads();
    if (wave == 0) {
        const uint32_t h = hist[lane];
        const uint32_t e = moe_exscan(h);
        hoff[lane] = e;
        if (lane == 63) {
            *a.n_tiles = e + h;
            sum[3] = e + h;
        }
    }
    __syncthreads();

    for (int i = t; i < A; i += MOE_NEXP) {
        const int      e = a.ids[(int64_t) (i/a.n_used)*a.si1 + i%a.n_used];
        const uint32_t p = off[e] + atomicAdd(&nxt[e], 1u);
        a.order[p] = i;
        a.pos[i]   = p;
    }
    if (np) {
        uint32_t k1 = rem ? atomicAdd(&hoff[MOE_TN - 1 - sz], rem) : 0;
        uint32_t k0 = atomicAdd(&hoff[MOE_TN - sz], np - rem);
        const uint32_t nt = sum[3];
        for (uint32_t q = 0; q < np; q++) {
            const uint32_t n = q < rem ? sz + 1 : sz;
            const uint32_t k = q < rem ? k1++ : k0++;
            moe_tile * d = &a.tiles[k < (nt + 1)/2 ? 2*k : 2*(nt - 1 - k) + 1];
            d->expert = t; d->first = o; d->count = n;
            o += n;
        }
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif
}

// quantize the activations and copy them to the places of their experts
static __global__ void __launch_bounds__(256) moe_quant_scatter(const ggml_cuda_moe_args a) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const int t    = blockIdx.x;
    const int lane = threadIdx.x & 63;
    const int step = blockIdx.y*4 + __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    uint32_t dd;
    const uint32_t w = moe_quant64(a.x[t*a.s1 + step*64 + lane], dd);
    for (int i = lane & 3; i < a.n_used; i += 4) {
        *(uint32_t *) (a.xc + (size_t) a.pos[t*a.n_used + i]*MOE_XS + step*64 + (lane & ~3)) = w;
    }
    if (lane < a.n_used) {
        a.xs[step*(a.T*a.n_used + 4) + a.pos[t*a.n_used + lane]] = dd;
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif
}

#if defined(GGML_USE_HIP) && defined(GCN)
// fp16 scales of a weight row and of an activation row: a(half) * s(half), exact in fp32
static __device__ __forceinline__ float moe_mul_lo(const uint32_t a, const int s) {
    float r;
    asm("v_fma_mix_f32 %0, %1, %2, 0 op_sel_hi:[1,1,0]" : "=v"(r) : "v"(a), "s"(s));
    return r;
}
static __device__ __forceinline__ float moe_mul_hi(const uint32_t a, const int s) {
    float r;
    asm("v_fma_mix_f32 %0, %1, %2, 0 op_sel:[1,1,0] op_sel_hi:[1,1,0]" : "=v"(r) : "v"(a), "s"(s));
    return r;
}
// a value the compiler knows nothing about: keeps it from hoisting the work of later tokens into the first block
#define MOE_OPAQUE(x) asm volatile("" : "+s"(x))

// f(0), f(1) .. f(N - 1) while the index is below n; unrolled by the front end, the arrays stay in registers
template <int I, int N, typename F>
static __device__ __forceinline__ void moe_for(int n, F & f) {
    if constexpr (I < N) {
        if (I < n) {
            f(std::integral_constant<int, I>{});
            MOE_OPAQUE(n);
            moe_for<I + 1, N>(n, f);
        }
    }
}
// two sub-blocks of 32 weights of the row of a lane with those of one token
static __device__ __forceinline__ float moe_mac(float acc, const moe_i4 * w, const uint32_t dw, const moe_i16 x, const int dx) {
    int i0 = 0, i1 = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        i0 = ggml_cuda_dp4a(w[k >> 2][k & 3], x[k], i0);
    }
#pragma unroll
    for (int k = 8; k < 16; k++) {
        i1 = ggml_cuda_dp4a(w[k >> 2][k & 3], x[k], i1);
    }
    acc = fmaf(moe_mul_lo(dw, dx), (float) i0, acc);
    acc = fmaf(moe_mul_hi(dw, dx), (float) i1, acc);
    return acc;
}
#endif // defined(GGML_USE_HIP) && defined(GCN)

// A wave runs 64 weight rows (one per lane, the weights straight from memory) against up to MOE_TN tokens, whose
// activations come from scalar loads. gate/up: two waves, one per matrix, 64 rows; they swap half of the sums at the
// end and write the quantized SiLU(gate)*up. down: one wave, 4 x 64 rows one after another.
template <bool DOWN>
static __global__ void __attribute__((amdgpu_num_vgpr(128))) __launch_bounds__(64*MOE_GW) moe_gemm_q8(const ggml_cuda_moe_args a) {
#if defined(GGML_USE_HIP) && defined(GCN)
    constexpr int NSUB = (DOWN ? MOE_FF : MOE_NE)/32; // sub-blocks of a weight row
    constexpr int NSP  = NSUB + 1;                    // with the padding of the repacked layout
    constexpr int ROWS = DOWN ? MOE_NE : MOE_FF;
    constexpr int XS   = DOWN ? MOE_QS : MOE_XS;
    constexpr int KS   = NSUB/2;                      // steps per row
    constexpr int NS   = 32/KS;                       // row strips of a wave
    __shared__ uint32_t sc[MOE_GW][32][64];

    constexpr int NP = DOWN ? MOE_GW : MOE_GW/2; // parts of the rows in a group
    const uint32_t p = blockIdx.x/(8/NP);
    if (p >= moe_sload<uint32_t>((moe_sptr) (uintptr_t) a.n_tiles)) {
        return;
    }
    const moe_sptr tp     = (moe_sptr) (uintptr_t) (a.tiles + p);
    const uint32_t expert = moe_sload<uint32_t>(tp);
    const uint32_t first  = moe_sload<uint32_t>(tp + 4);
    const int      cnt    = moe_sload<int>(tp + 8);

    const int  lane = threadIdx.x & 63;
    const int  wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int  mat  = DOWN ? 0 : wave & 1; // gate or up
    const uint32_t part = blockIdx.x%(8/NP)*NP + (DOWN ? wave : wave >> 1);
    const moe_gptr w0  = (moe_gptr) (DOWN ? a.wd + expert*a.sd : (mat ? a.wu : a.wg) + expert*a.sgu);
    const uint32_t row0 = part*64*NS;
    const uint32_t vq   = lane*NSP*32;
    const uint32_t vd   = lane*NSP*2;
    const moe_sptr xb   = (moe_sptr) (uintptr_t) ((DOWN ? a.qc : a.xc) + (size_t) first*XS);
    const uint32_t ds   = a.T*a.n_used + 4;
    const moe_sptr db   = (moe_sptr) (uintptr_t) ((DOWN ? a.qs : a.xs) + first);

    auto load_w = [&](moe_i4 * w, const int s) MOE_INL {
        const moe_gptr b = w0 + (size_t) ((row0 + s/KS*64)*NSP*32 + s%KS*64);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            w[i] = *(const __attribute__((address_space(1))) moe_i4 *) (b + vq + 16*i);
        }
    };

    // all scales of the rows go to LDS
    {
        moe_i4 d[8];
        const moe_gptr b = w0 + (size_t) (ROWS*NSP*32 + row0*NSP*2);
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const int s = i/(8/NS);
            d[i] = *(const __attribute__((address_space(1))) moe_i4u2 *) (b + (uint32_t) (s*64*NSP*2 + i%(8/NS)*16) + vd);
        }
#pragma unroll
        for (int i = 0; i < 32; i++) {
            sc[wave][i][lane] = d[i >> 2][i & 3];
        }
    }

    // a scalar load that misses L2 stalls the wave: vector loads bring the rows of the next MOE_PF tokens there, of this
    // step or the first ones of the next step (further ahead the weights push them out again)
    const moe_gptr xv = (moe_gptr) (uintptr_t) xb;
    const uint32_t vx = (lane & (MOE_PF - 1))*XS;
    auto prefetch = [&](const uint32_t o) MOE_INL {
        return *(const __attribute__((address_space(1))) int *) (xv + (o + vx));
    };
    int pf = prefetch(0);

    float acc[MOE_TN];
#pragma unroll
    for (int j = 0; j < MOE_TN; j++) {
        acc[j] = 0.0f;
    }
    moe_i4 wn[4];
    load_w(wn, 0);

    for (int s = 0; s < 32; s++) {
        const moe_i4 w[4] = { wn[0], wn[1], wn[2], wn[3] };
        asm volatile("" :: "v"(pf));
        if (s < 31) {
            load_w(wn, s + 1);
        }
        const uint32_t dw = sc[wave][s][lane];
        moe_sptr xq = xb + s%KS*64;
        moe_sptr xd = db + (size_t) (s%KS*ds*4);

        // the activations of the next two tokens load while a pair is computed; an odd last pair reads a neighbour
        moe_i16 x0 = moe_sload<moe_i16>(xq), x1 = moe_sload<moe_i16>(xq + XS);
        moe_i2  d  = moe_sload<moe_i2>(xd);
        auto pair = [&](auto I) MOE_INL {
            constexpr int j = 2*decltype(I)::value;
            MOE_OPAQUE(xq);
            MOE_OPAQUE(xd);
            if constexpr (j%MOE_PF == 0) {
                asm volatile("" :: "v"(pf));
                pf = prefetch(j + MOE_PF < cnt ? s%KS*64 + (j + MOE_PF)*XS : (s + 1)%KS*64);
            }
            const moe_i16 y0 = moe_sload<moe_i16>(xq + (j + 2)*XS), y1 = moe_sload<moe_i16>(xq + (j + 3)*XS);
            const moe_i2  e  = moe_sload<moe_i2>(xd + (j + 2)*4);
            acc[j]     = moe_mac(acc[j],     w, dw, x0, d.x);
            acc[j + 1] = moe_mac(acc[j + 1], w, dw, x1, d.y);
            asm volatile("" : "+v"(acc[j]), "+v"(acc[j + 1])); // or the sums sink below the loop
            x0 = y0; x1 = y1; d = e;
        };
        moe_for<0, MOE_TN/2>((cnt + 1) >> 1, pair);

        if (DOWN && s%KS == KS - 1) {
            moe_sptr ob = (moe_sptr) (uintptr_t) (a.order + first);
            const uint32_t vr = lane*4;
            auto flush = [&](auto J) MOE_INL {
                constexpr int j = decltype(J)::value;
                MOE_OPAQUE(ob);
                char * o = (char *) a.out + (size_t) moe_sload<uint32_t>(ob + 4*j)*(MOE_NE*4) + (row0 + s/KS*64)*4;
                *(float *) (o + vr) = acc[j];
                acc[j] = 0.0f;
            };
            moe_for<0, MOE_TN>(cnt, flush);
        }
    }

    if constexpr (!DOWN) {
        // the wave of gate finishes the even tokens, that of up the odd ones; the scales in LDS are not needed any more
        float (*xf)[32][64] = reinterpret_cast<float (*)[32][64]>(sc);
        auto swap = [&](auto I) MOE_INL {
            constexpr int j = 2*decltype(I)::value;
            xf[wave][j >> 1][lane] = mat ? acc[j] : acc[j + 1];
        };
        moe_for<0, MOE_TN/2>((cnt + 1) >> 1, swap);
        __syncthreads();
        char *     o  = a.qc + (size_t) (first + mat)*MOE_QS;
        uint32_t * od = a.qs + part*ds + first + mat;
        auto finish = [&](auto I) MOE_INL {
            constexpr int j = 2*decltype(I)::value;
            const float mine  = mat ? acc[j + 1] : acc[j];
            const float other = xf[wave ^ 1][j >> 1][lane];
            const float g = mat ? other : mine;
            const float u = mat ? mine : other;
            uint32_t dd;
            const uint32_t q = moe_quant64(ggml_cuda_op_silu_single(g)*u, dd);
            if ((lane & 3) == 0) {
                *(uint32_t *) (o + j*MOE_QS + part*64 + lane) = q;
            }
            if (lane == 0) {
                od[j] = dd;
            }
        };
        moe_for<0, MOE_TN/2>((cnt + 1 - mat) >> 1, finish);
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif
}

static int64_t moe_max_tiles(const int64_t n_assign) {
    return n_assign/MOE_TN + MOE_NEXP;
}

// a tile reads up to three rows past its last token
size_t ggml_cuda_moe_scratch(const int64_t n_assign) {
    return (size_t) (n_assign + 4)*(MOE_XS + MOE_QS + 40*sizeof(uint32_t)) + 2*GGML_PAD(n_assign*sizeof(uint32_t), 256) + GGML_PAD(moe_max_tiles(n_assign)*sizeof(moe_tile), 256) + 256;
}

static void moe_split_scratch(ggml_cuda_moe_args & a, void * scratch) {
    const int64_t n = (int64_t) a.T*a.n_used;
    char * p = (char *) scratch;
    a.n_tiles = (uint32_t *) p; p += 256;
    a.tiles   = (moe_tile *) p; p += GGML_PAD(moe_max_tiles(n)*sizeof(moe_tile), 256);
    a.order   = (uint32_t *) p; p += GGML_PAD(n*sizeof(uint32_t), 256);
    a.pos     = (uint32_t *) p; p += GGML_PAD(n*sizeof(uint32_t), 256);
    a.xc      = p;              p += (n + 4)*MOE_XS;
    a.qc      = p;              p += (n + 4)*MOE_QS;
    a.xs      = (uint32_t *) p; p += (n + 4)*32*sizeof(uint32_t);
    a.qs      = (uint32_t *) p;
}

void ggml_cuda_moe_ffn(ggml_cuda_moe_args a, void * scratch, cudaStream_t stream) {
    moe_split_scratch(a, scratch);
    const int64_t nt = moe_max_tiles((int64_t) a.T*a.n_used);
    moe_route<<<1, MOE_NEXP, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
    moe_quant_scatter<<<dim3(a.T, MOE_NE/256), 256, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
    moe_gemm_q8<false><<<nt*(16/MOE_GW), 64*MOE_GW, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
    moe_gemm_q8<true><<<nt*(8/MOE_GW), 64*MOE_GW, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

// router-weighted sum of 8 experts, four values per lane
static __global__ void __launch_bounds__(256) moe_reduce(const float * __restrict__ experts, const float * __restrict__ weights, float * __restrict__ dst) {
#if defined(GGML_USE_HIP) && defined(GCN)
    typedef float f4 __attribute__((ext_vector_type(4)));
    typedef float f8 __attribute__((ext_vector_type(8), aligned(4)));
    const size_t t   = blockIdx.x;
    const size_t col = (blockIdx.y*256 + threadIdx.x)*4;
    const f8 w = moe_sload<f8>((moe_sptr) (uintptr_t) (weights + t*8));
    const float * e = experts + t*8*MOE_NE + col;
    f4 x[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        x[i] = *(const f4 *) (e + i*MOE_NE);
    }
    f4 s = x[0]*w[0];
#pragma unroll
    for (int i = 1; i < 8; i++) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
            s[k] = fmaf(x[i][k], w[i], s[k]);
        }
    }
    *(f4 *) (dst + t*MOE_NE + col) = s;
#else
    GGML_UNUSED(experts); GGML_UNUSED(weights); GGML_UNUSED(dst);
    NO_DEVICE_CODE;
#endif
}

bool ggml_cuda_moe_reduce(const float * experts, const float * weights, float * dst, const int64_t n_embd, const int64_t n_tokens, const int n_used, cudaStream_t stream) {
#ifdef GGML_USE_HIP
    static const bool off = getenv("GGML_CUDA_NO_MOE_FFN") != nullptr;
    if (off || n_embd != MOE_NE || n_used != 8 || ((uintptr_t) experts | (uintptr_t) dst) % 16 != 0) {
        return false;
    }
    moe_reduce<<<dim3(n_tokens, MOE_NE/1024), 256, 0, stream>>>(experts, weights, dst);
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED(experts); GGML_UNUSED(weights); GGML_UNUSED(dst); GGML_UNUSED(n_embd); GGML_UNUSED(n_tokens); GGML_UNUSED(n_used); GGML_UNUSED(stream);
    return false;
#endif
}

// MUL_MAT_ID (gate, up) -> GLU -> MUL_MAT_ID (down) at node i; returns the number of nodes done
int ggml_cuda_try_moe_ffn(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
#ifdef GGML_USE_HIP
    static const bool off = getenv("GGML_CUDA_NO_MOE_FFN") != nullptr;
    constexpr int MIN_TOKENS = 25; // up to 24 go through the kernels of single tokens
    const ggml_tensor * m = cgraph->nodes[i];
    if (off || i + 3 >= cgraph->n_nodes || m->src[2]->ne[1] < MIN_TOKENS || ggml_cuda_info().devices[ctx.device].warp_size != 64) {
        return 0;
    }
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU, GGML_OP_MUL_MAT_ID };
    const int out = i + 3;
    if (!ggml_can_fuse_subgraph(cgraph, i, 4, ops, &out, 1)) {
        return 0;
    }
    const ggml_tensor * glu = cgraph->nodes[i + 2], * down = cgraph->nodes[i + 3];
    const ggml_tensor * gate = glu->src[0], * up = glu->src[1];
    const ggml_tensor * ids = m->src[2], * x = m->src[1];
    const bool pair = (gate == m && up == cgraph->nodes[i + 1]) || (up == m && gate == cgraph->nodes[i + 1]);
    if (!pair || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0 || down->src[1] != glu ||
            gate->src[1] != x || up->src[1] != x || gate->src[2] != ids || up->src[2] != ids || down->src[2] != ids) {
        return 0;
    }
    auto weight = [](const ggml_tensor * w, const int64_t k, const int64_t r) {
        return w->type == GGML_TYPE_Q8_0 && w->buffer && ggml_backend_buft_is_cuda_repack(w->buffer->buft) &&
            w->ne[0] == k && w->ne[1] == r && w->ne[2] == MOE_NEXP && w->ne[3] == 1;
    };
    const int64_t T = ids->ne[1], U = ids->ne[0];
    if (!weight(gate->src[0], MOE_NE, MOE_FF) || !weight(up->src[0], MOE_NE, MOE_FF) || !weight(down->src[0], MOE_FF, MOE_NE) ||
            x->type != GGML_TYPE_F32 || x->ne[1] != 1 || x->ne[2] != T || x->ne[3] != 1 || x->nb[0] != sizeof(float) ||
            ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) || U > 64 ||
            down->type != GGML_TYPE_F32 || !ggml_is_contiguous(down)) {
        return 0;
    }
    ggml_cuda_moe_args a = {};
    a.x   = (const float *) x->data;
    a.s1  = x->nb[2]/sizeof(float);
    a.ids = (const int32_t *) ids->data;
    a.si1 = ids->nb[1]/sizeof(int32_t);
    a.n_used = U;
    a.T   = T;
    a.wg  = (const uint8_t *) gate->src[0]->data;
    a.wu  = (const uint8_t *) up->src[0]->data;
    a.wd  = (const uint8_t *) down->src[0]->data;
    a.sgu = (int64_t) MOE_FF*(MOE_NE/32 + 1)*34;
    a.sd  = (int64_t) MOE_NE*(MOE_FF/32 + 1)*34;
    a.out = (float *) down->data; // may lie over x or ids: both are read before the first write
    ggml_cuda_pool_alloc<char> scratch(ctx.pool());
    char * p = scratch.alloc(ggml_cuda_moe_scratch(T*U) + 256);
    ggml_cuda_moe_ffn(a, (void *) GGML_PAD((uintptr_t) p, 256), ctx.stream());
    return 4;
#else
    GGML_UNUSED(ctx); GGML_UNUSED(cgraph); GGML_UNUSED(i);
    return 0;
#endif
}
