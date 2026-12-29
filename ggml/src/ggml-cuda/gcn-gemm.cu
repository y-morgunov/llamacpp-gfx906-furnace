#include "gcn-nsp.cuh"
#include "gcn-gemm.cuh"
#include "gcn-q8.cuh"

#define GQ_RN    128 // rows of a tile, two per lane
#define GQ_WT    8   // tokens of a wave
#define GQ_WAVES 16  // waves of a group, each with its own tokens. One group fills a CU: a SIMD serves its oldest wave first,
                     // and of two groups the younger one would lag behind and finish alone with all its latencies exposed
#define GQ_XS    576 // bytes of a stripe per step: [half of the step][token] blocks of 32 values, then their fp16 scales
#define GQ_AHEAD 2   // steps a wave can be ahead of the others: it brings its share of the weights that early
#define GQ_SLOTS (2*GQ_AHEAD + 1) // steps of weights in LDS
#define GQ_E     2048 // embedding, for the kernels of the hyper-connections
#define GQ_CUS   60  // of the card
#define GQ_MAX_PARTS(n, ng, rem) ((n)*(ng)/(rem) + 2) // of a tile that is cut, n units of work in it

// what becomes of the sums
enum gq_out {
    GQ_FLOAT,
    GQ_SILU,  // rows 0 .. 255: q8_1(silu(scale*v)) for the next product; the rows after them: scale*v
    GQ_GLU,   // rows of two matrices, 64 of each in a tile: q8_1(silu(v)*v2) for the next product
    GQ_ADD,   // add + sigmoid(g)*v
    GQ_MIX,   // rows [4 streams][GQ_E]: scale*sum over the streams of (normalized stream)*sigmoid(v), as floats and quantized
};

// first unit of work of group g
static __host__ __device__ __forceinline__ uint32_t gq_first(const uint32_t n, const uint32_t ng, const uint32_t g) {
    return n*g/ng;
}

#if defined(GGML_USE_HIP) && defined(GCN)
#define GQ_U(x) ((uint32_t) __builtin_amdgcn_readfirstlane((int) (x))) // divisions run in VGPRs
typedef float gq_f4 __attribute__((ext_vector_type(4)));

template <int C>
static __device__ __forceinline__ float gq_dpp(const float x) {
    return __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(x), __float_as_int(x), C, 0xF, 0xF, true));
}
#define GQ_DPP_1 0xB1  // neighbours of a quad
#define GQ_DPP_2 0x4E  // halves of a quad
#define GQ_DPP_4 0x141 // eight lanes mirrored
#define GQ_DPP_8 0x140 // sixteen lanes mirrored

// sum over a wave
static __device__ __forceinline__ float gq_sum64(float s) {
    s += gq_dpp<GQ_DPP_1>(s);
    s += gq_dpp<GQ_DPP_2>(s);
    s += gq_dpp<GQ_DPP_4>(s);
    s += gq_dpp<GQ_DPP_8>(s);
    auto lane = [&](const int l) MOE_INL { return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(s), l)); };
    return (lane(0) + lane(16)) + (lane(32) + lane(48));
}

// A sum that starts from the bits of GQ_BIAS is, read as a float, GQ_BIAS + sum: no conversion is needed. The other way round,
// the low byte of x + GQ_BIAS is x rounded.
#define GQ_BIAS 12582912.0f // 1.5*2^23

static __device__ __forceinline__ float gq_inv(const float amax) { // 1/scale of a block
    return 127.0f*__builtin_amdgcn_rcpf(fmaxf(amax, 1e-30f));
}

// 64 values, one per lane, to a token of a stripe
static __device__ __forceinline__ void gq_put(char * o, const uint32_t tok, const float v) {
    const int lane = threadIdx.x & 63;
    float m = fabsf(v);
    m = fmaxf(m, gq_dpp<GQ_DPP_1>(m));
    m = fmaxf(m, gq_dpp<GQ_DPP_2>(m));
    m = fmaxf(m, gq_dpp<GQ_DPP_4>(m));
    m = fmaxf(m, gq_dpp<GQ_DPP_8>(m));
    auto at = [&](const int l) MOE_INL { return __builtin_amdgcn_readlane(__float_as_int(m), l); };
    const int lo = max(at(0), at(16)), hi = max(at(32), at(48)); // floats >= 0 are ordered like their bits
    m = __int_as_float(lane < 32 ? lo : hi);
    const uint32_t w = moe_pack_quad(__float_as_int(fmaf(v, gq_inv(m), GQ_BIAS)));
    if ((lane & 3) == 0) {
        *(uint32_t *) (o + (lane >> 5)*256 + tok*32 + (lane & 31)) = w;
    }
    if ((lane & 31) == 0) {
        *(__half *) (o + 512 + (lane >> 5)*16 + tok*2) = __float2half(m*(1.0f/127.0f));
    }
}

// Four consecutive values per lane, a block of 32 in eight lanes. Loads and stores take 1 KB per instruction, and the packing needs
// no other lane. Returns the packed word, d gets the scale.
static __device__ __forceinline__ uint32_t gq_pack4(const gq_f4 v, float & d) {
    float m = fmaxf(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fabsf(v.z)), fabsf(v.w));
    m = fmaxf(m, gq_dpp<GQ_DPP_1>(m));
    m = fmaxf(m, gq_dpp<GQ_DPP_2>(m));
    m = fmaxf(m, gq_dpp<GQ_DPP_4>(m));
    d = m*(1.0f/127.0f);
    const float r = gq_inv(m);
    auto one  = [&](const float x) MOE_INL { return (uint32_t) __float_as_int(fmaf(x, r, GQ_BIAS)); };
    auto perm = [](const uint32_t hi, const uint32_t lo, const uint32_t sel) MOE_INL {
        uint32_t u;
        asm("v_perm_b32 %0, %1, %2, %3" : "=v"(u) : "v"(hi), "v"(lo), "s"(sel));
        return u;
    };
    return perm(one(v.y), one(v.x), 0x0c0c0400u) | perm(one(v.w), one(v.z), 0x04000c0cu);
}
// block b of the row of a stripe that starts at o
static __device__ __forceinline__ void gq_put4(char * o, const uint32_t b, const uint32_t tok, const uint32_t w, const float d) {
    const uint32_t k = threadIdx.x & 7;
    o += (size_t) (b >> 1)*GQ_XS;
    *(__attribute__((address_space(1))) uint32_t *) (o + (b & 1)*256 + tok*32 + k*4) = w;
    if (k == 0) {
        *(__attribute__((address_space(1))) __half *) (o + 512 + (b & 1)*16 + tok*2) = __float2half(d);
    }
}

static __device__ __forceinline__ float gq_sigmoid(const float x) {
    float e;
    asm("v_exp_f32 %0, %1" : "=v"(e) : "v"(x*-1.44269504f));
    return __builtin_amdgcn_rcpf(1.0f + e);
}
#endif

// Quantize the activations: [stripe of 8 tokens][step of 64 values], GQ_XS bytes each; the last stripe is padded with zeros.
// The work is dealt to a fixed number of waves: a launch of more than about 2000 waves can end 65536 clocks too late.
#define GQ_QG 240 // groups of four waves
static __global__ void __launch_bounds__(256) gq_quant(const float * v, const int64_t s1, const ggml_cuda_gq_args a) {
#if defined(GGML_USE_HIP) && defined(GCN)
    // a unit is 2048 values
    const uint32_t lane = threadIdx.x & 63, Q = a.K/4, TP = a.ns*GQ_WT, U = (TP*Q + 511)/512;
    for (uint32_t u = blockIdx.x*4 + (threadIdx.x >> 6); u < U; u += gridDim.x*4) {
        gq_f4 x[8];
        uint32_t t[8], b[8];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const uint32_t j = u*512 + i*64 + lane;
            // a unit can have the end of one token and the start of the next one (K = 2560)
            t[i] = a.K % 2048 == 0 ? GQ_U(u*512/Q) : a.K % 256 == 0 ? GQ_U((u*512 + i*64)/Q) : j/Q;
            const uint32_t c = j - t[i]*Q;
            b[i] = c >> 3;
            const gq_f4 zero = {};
            x[i] = t[i] < (uint32_t) a.T ? moe_gload<gq_f4>((moe_gptr) (v + t[i]*s1 + c*4)) : zero;
        }
#pragma unroll
        for (int i = 0; i < 8; i++) {
            if (t[i] < TP) {
                float d;
                const uint32_t w = gq_pack4(x[i], d);
                gq_put4(const_cast<char *>(a.x) + (size_t) (t[i]/GQ_WT*(a.K/64))*GQ_XS, b[i], t[i]%GQ_WT, w, d);
            }
        }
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
            xq += (size_t) GQ_XS;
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

#define GQ_NB(OUT) ((OUT) == GQ_MIX ? 1 : 2) // sums of a lane and a token

// token stripe and row group of a tile. Token tiles vary fastest, so that groups running together share weight rows; with the
// streams it is the row group, or all of them would read the same few channels of the memory
template <int OUT>
static __device__ __forceinline__ void gq_place(const gq_kargs ka, const uint32_t tile, uint32_t & rg, uint32_t & st, uint32_t & nst) {
    const uint32_t nt = GQ_ARG(nt), ns = GQ_ARG(ns);
    const uint32_t n0 = OUT == GQ_MIX ? GQ_ARG(nr) : nt, q = GQ_U(tile/n0), r = tile - q*n0, tt = OUT == GQ_MIX ? q : r;
    rg  = OUT == GQ_MIX ? r : q;
    st  = GQ_U(tt*ns/nt);
    nst = GQ_U((tt + 1)*ns/nt) - st;
}

// Tiles that were cut between groups, UT units of work in each: the tiles, the first group and the number of the parts
struct gq_cut {
    uint32_t q, rem, g0, parts;
    __device__ __forceinline__ gq_cut(const gq_kargs ka, const uint32_t u, const uint32_t UT) {
        const uint32_t NT = GQ_ARG(nt)*GQ_ARG(nr), ng = GQ_ARG(ng);
        q   = GQ_U(NT/ng);
        rem = (NT - q*ng)*UT;
        // group g starts at rem*g/ng: g0 has the first unit of this tile. With less units than groups some have none, the others one
        g0    = GQ_U(((u*UT + 1)*ng + rem - 1)/rem) - 1;
        parts = rem < ng ? UT : GQ_U(((u + 1)*UT*ng + rem - 1)/rem) - g0;
    }
};
typedef __attribute__((address_space(1))) gq_f4 * gq_part;
// [tile][wave][part][row of the wave][token]: the parts to add are neighbours, a page apart each would miss the TLB
template <int NB>
static __device__ __forceinline__ gq_part gq_parts(const gq_kargs ka, const gq_cut & c, const uint32_t u, const uint32_t UT, const uint32_t wave, const int lane) {
    return (gq_part) (GQ_ARG(part) + (size_t) ((u*GQ_WAVES + wave)*GQ_MAX_PARTS(UT, GQ_ARG(ng), c.rem))*(NB*64*GQ_WT)) + lane*(GQ_WT/4);
}
#define GQ_PART_AT(i) (((i)*4/GQ_WT)*(64*GQ_WT/4) + (i)%(GQ_WT/4))

// the sums of a wave are its part of a tile
template <int NB>
static __device__ __forceinline__ void gq_put_part(const gq_kargs ka, const float (&acc)[NB][GQ_WT], const uint32_t tile, const uint32_t UT,
        const int wave, const int lane) {
    const uint32_t ng = GQ_ARG(ng), u = tile - GQ_U(GQ_ARG(nt)*GQ_ARG(nr)/ng)*ng;
    const gq_cut c(ka, u, UT);
    const uint32_t k = c.rem < ng ? GQ_U(c.rem*blockIdx.x/ng) - u*UT : blockIdx.x - c.g0;
    const gq_part  o = gq_parts<NB>(ka, c, u, UT, wave, lane) + (size_t) k*(NB*64*GQ_WT/4);
#pragma unroll
    for (int i = 0; i < NB*GQ_WT/4; i++) {
        const float * v = &acc[0][0] + i*4;
        const gq_f4 x = { v[0], v[1], v[2], v[3] };
        o[GQ_PART_AT(i)] = x;
    }
}

// what becomes of the sums of the tokens of a stripe
template <int OUT, bool PACK, int NB>
static __device__ __forceinline__ void gq_emit(const gq_kargs ka, float (&acc)[NB][GQ_WT], const uint32_t rg, const uint32_t stripe, const int lane) {
    constexpr bool MIX = OUT == GQ_MIX;
    const uint32_t R    = MIX ? GQ_E : GQ_ARG(R);
    const uint32_t row0 = rg*(MIX ? 64 : GQ_RN);
    const uint32_t t0   = stripe*GQ_WT;
    const uint32_t nj   = min((uint32_t) GQ_WT, GQ_ARG(T) - t0);
    const uint32_t vr   = lane*4;
    __attribute__((address_space(1))) char * o = (__attribute__((address_space(1))) char *) (GQ_ARG(y) + (size_t) t0*R + row0);
    // [rows, tokens] of the matrix
    auto flush = [&](const int r, const float (&v)[GQ_WT]) MOE_INL {
        if (row0 + 64*r + lane < R) {
            __attribute__((address_space(1))) char * q = o + (size_t) (256*r);
            auto one = [&](auto J) MOE_INL {
                constexpr int j = decltype(J)::value;
                MOE_OPAQUE(q);
                *(__attribute__((address_space(1))) float *) (q + vr) = v[j];
                q += (size_t) R*4;
            };
            moe_for<0, GQ_WT>(nj, one);
        }
    };
    // [stripe][64 rows]: the tokens of a wave are a stripe
    auto pack = [&](const uint32_t step, const uint32_t steps, const float (&v)[GQ_WT]) MOE_INL {
        char * q = GQ_ARG(yq) + (size_t) (stripe*steps + step)*GQ_XS;
        auto one = [&](auto J) MOE_INL {
            gq_put(q, decltype(J)::value, v[decltype(J)::value]);
        };
        moe_for<0, GQ_WT>(GQ_WT, one);
    };
    if constexpr (OUT == GQ_FLOAT) {
        flush(0, acc[0]);
        flush(1, acc[1]);
    } else if constexpr (OUT == GQ_ADD) {
        const moe_gptr ab = (moe_gptr) (GQ_ARG(add) + (size_t) t0*R + row0);
        const moe_sptr gb = (moe_sptr) (uintptr_t) (GQ_ARG(g) + t0);
#pragma unroll
        for (int r = 0; r < 2; r++) {
            float v[GQ_WT] = {};
            auto load = [&](auto J) MOE_INL {
                constexpr int j = decltype(J)::value;
                v[j] = moe_gload<float>(ab + (size_t) (j*R*4 + r*256) + lane*4);
            };
            moe_for<0, GQ_WT>(nj, load);
            __builtin_amdgcn_sched_barrier(0);
            auto sum = [&](auto J) MOE_INL {
                constexpr int j = decltype(J)::value;
                v[j] = fmaf(acc[r][j], gq_sigmoid(__int_as_float(moe_sload<int>(gb + j*4))), v[j]);
            };
            moe_for<0, GQ_WT>(nj, sum);
            flush(r, v);
            __builtin_amdgcn_sched_barrier(0);
        }
    } else if constexpr (OUT == GQ_GLU) {
#pragma unroll
        for (int j = 0; j < GQ_WT; j++) {
            acc[0][j] *= gq_sigmoid(acc[0][j])*acc[1][j];
        }
        pack(rg, R/64, acc[0]);
    } else {
        const float scale = GQ_ARG(scale);
        auto act = [&](float (&v)[GQ_WT], const bool silu) MOE_INL {
#pragma unroll
            for (int j = 0; j < GQ_WT; j++) {
                v[j] *= scale;
                if (silu) {
                    v[j] *= gq_sigmoid(v[j]);
                }
            }
        };
        if constexpr (MIX) {
            act(acc[0], false);
            flush(0, acc[0]);
            if constexpr (PACK) {
                pack(rg, GQ_E/64, acc[0]);
            }
        } else {
            const bool lo = row0 < 256;
            act(acc[0], lo);
            act(acc[1], lo);
            if (lo) {
                pack(rg*2, 4, acc[0]);
                pack(rg*2 + 1, 4, acc[1]);
            } else {
                flush(0, acc[0]);
                flush(1, acc[1]);
                const uint32_t k = row0 + lane - 256;
                if (k < 4) {
                    float * w = GQ_ARG(w4) + (size_t) t0*4 + k;
                    for (uint32_t j = 0; j < nj; j++) {
                        w[j*4] = acc[0][j];
                    }
                }
            }
        }
    }
}
#endif // defined(GGML_USE_HIP) && defined(GCN)

template <int OUT>
static __global__ void __attribute__((amdgpu_num_vgpr(64))) __launch_bounds__(64*GQ_WAVES) gq_gemm(const ggml_cuda_gq_args) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const gq_kargs ka = (gq_kargs) __builtin_amdgcn_kernarg_segment_ptr();
    __shared__ moe_i4   lw[GQ_SLOTS][4][GQ_RN]; // [step][quarter of 64 weights][row]
    __shared__ uint32_t ld[GQ_SLOTS][GQ_RN];    // pairs of fp16 scales
    __shared__ uint32_t lc[GQ_SLOTS];           // how many times a wave brought its share of a step

    const int lane = threadIdx.x & 63;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int part = wave >> 1; // each thread brings an eighth of a row
    const int row  = lane + (wave & 1)*64;
    const gq_lptr cnt = (gq_lptr) lc;
    constexpr bool MIX = OUT == GQ_MIX; // a tile is 64 columns of all streams: two passes over the activations with two streams each
    constexpr int  NP  = MIX ? 2 : 1;

    if (wave == 0 && lane < GQ_SLOTS) {
        cnt[lane] = 0;
    }
    __syncthreads();

    // n1 steps of whole tiles, then a part of the tiles left over from (tr, sr), in units of a step or of a pass
    uint32_t n1, n, tr, sr;
    {
        const uint32_t KP = GQ_ARG(K)/64, unit = MIX ? KP : 1, UT = NP*KP/unit, NT = GQ_ARG(nt)*GQ_ARG(nr), ng = GQ_ARG(ng);
        const uint32_t q = NT/ng, rem = (NT - q*ng)*UT;
        const uint32_t r0 = gq_first(rem, ng, blockIdx.x), r1 = gq_first(rem, ng, blockIdx.x + 1);
        n1 = GQ_U(q*NP*KP);
        n  = n1 + GQ_U((r1 - r0)*unit);
        tr = GQ_U(q*ng + r0/UT);
        sr = GQ_U(r0%UT*unit);
    }
    if (n == 0) {
        return;
    }

    // loads of step p: a quarter of the weights, the scales, and the activations to L2
    uint32_t lt = n1 ? blockIdx.x : tr, ls = n1 ? 0 : sr;
    moe_gptr wb, db, xb;
    uint32_t vq = 0, vd = 0;
    const uint32_t vx = (uint32_t) min(lane, 8)*64;
    auto locate = [&]() MOE_INL {
        uint32_t rg, st, nst;
        gq_place<OUT>(ka, lt, rg, st, nst);
        const uint32_t KP = GQ_ARG(K)/64, R = GQ_ARG(R), nsub = 2*KP, nsp = ggml_cuda_repack_nsp(nsub);
        const uint32_t pass = MIX && ls >= KP ? 1 : 0, lk = ls - pass*KP;
        const uint32_t r = MIX ? (2*pass + (row >> 6))*GQ_E + rg*64 + lane : OUT == GQ_GLU ? rg*64 + lane : min(rg*GQ_RN + row, R - 1);
        const moe_gptr w = (moe_gptr) (OUT == GQ_GLU && (wave & 1) ? GQ_ARG(w2) : GQ_ARG(w));
        vq = r*(nsp*32) + part*8;
        vd = r*(nsp*2);
        wb = w + (size_t) (lk*64);
        db = w + (size_t) R*nsp*32 + (size_t) (lk*4);
        xb = (moe_gptr) GQ_ARG(x) + (size_t) ((st + min((uint32_t) wave, nst - 1))*KP + lk)*GQ_XS;
    };
    gq_i2    v = {};
    uint32_t dv = 0;
    int      pf = 0;
    auto issue = [&](const uint32_t p) MOE_INL {
        v = moe_gload<gq_i2>(wb + vq);
        if (part == (int) (p & 7)) {
            dv = moe_gload<gq_u32a2>(db + vd);
        }
        asm volatile("" :: "v"(pf));
        pf = moe_gload<int>(xb + vx);
        wb += (size_t) 64;
        db += (size_t) 4;
        xb += (size_t) GQ_XS;
        ls++;
        const uint32_t KP = GQ_U(GQ_ARG(K)/64);
        if (ls == NP*KP || p + 1 == n1) {
            const bool rest = p + 1 >= n1;
            lt = p + 1 == n1 ? tr : lt + (rest ? 1 : GQ_ARG(ng));
            ls = p + 1 == n1 ? sr : 0;
            if (p + 1 < n) {
                locate();
            }
        } else if (MIX && ls == KP) {
            locate();
        }
    };
    auto commit = [&](const uint32_t p) MOE_INL {
        const uint32_t sl = p%GQ_SLOTS;
        ((__attribute__((address_space(3))) gq_i2 *) &lw[sl][part >> 1][row])[part & 1] = v;
        if (part == (int) (p & 7)) {
            ld[sl][row] = dv;
        }
        asm volatile("" ::: "memory");
        if (lane == 0) {
            __atomic_fetch_add(cnt + sl, 1, __ATOMIC_RELAXED); // LDS keeps the order of a wave
        }
    };
    locate();
#pragma unroll
    for (uint32_t p = 0; p <= GQ_AHEAD; p++) {
        if (p < n) {
            issue(p);
            if (p < GQ_AHEAD) {
                commit(p);
            }
        }
    }

    float acc[2][GQ_WT], mix[1][GQ_WT];
    int   ps = 0;
#pragma unroll
    for (int j = 0; j < GQ_WT; j++) {
        mix[0][j] = 0.0f;
    }
    uint32_t ct = n1 ? blockIdx.x : tr, cs = n1 ? 0 : sr, sl = 0, full = GQ_WAVES, rg = 0, st = 0, nst = 0;
    bool fresh = true;
    gq_stream x;
    int bias = __float_as_int(GQ_BIAS);
    asm volatile("" : "+v"(bias));
    for (uint32_t p = 0; p < n; p++) {
        // the weights of this step have arrived, and the step before the last one is not in use any more
        uint32_t seen = 0;
        for (int i = 0; i < 1 << 20; i++) { // bounded: a wrong result is better than a hung card
            uint32_t c = 0;
            if (lane == 0) {
                c = *(const volatile __attribute__((address_space(3))) uint32_t *) (cnt + sl);
            }
            seen = __builtin_amdgcn_readfirstlane((int) c);
            if (seen >= full) {
                break;
            }
            __builtin_amdgcn_s_sleep(1);
        }
        asm volatile("" ::: "memory");
        // the later a wave enters the step, the higher its priority
        if (p + GQ_AHEAD < n) {
            uint32_t c = 0;
            if (lane == 0) {
                c = *(const volatile __attribute__((address_space(3))) uint32_t *) (cnt + (p + GQ_AHEAD)%GQ_SLOTS);
            }
            const uint32_t late = __builtin_amdgcn_readfirstlane((int) c)%GQ_WAVES;
            if (late < GQ_WAVES/4) {
                asm volatile("s_setprio 0");
            } else if (late < GQ_WAVES/2) {
                asm volatile("s_setprio 1");
            } else if (late < 3*GQ_WAVES/4) {
                asm volatile("s_setprio 2");
            } else {
                asm volatile("s_setprio 3");
            }
        }
        // All waves have brought step p, so none is behind step p - GQ_AHEAD, and the place of step p + GQ_AHEAD - GQ_SLOTS is free
        if (p + GQ_AHEAD < n) {
            commit(p + GQ_AHEAD);
        }
        if (p + GQ_AHEAD + 1 < n) {
            issue(p + GQ_AHEAD + 1);
        }

        if (fresh) {
            gq_place<OUT>(ka, ct, rg, st, nst);
#pragma unroll
            for (int j = 0; j < GQ_WT; j++) {
                acc[0][j] = 0.0f;
                acc[1][j] = 0.0f;
            }
            const uint32_t KP = GQ_ARG(K)/64, ck = MIX && cs >= KP ? cs - KP : cs;
            x.start((moe_sptr) (uintptr_t) GQ_ARG(x) + (size_t) ((st + min((uint32_t) wave, nst - 1))*KP + ck)*GQ_XS);
            fresh = false;
            if constexpr (OUT == GQ_ADD) { // the same for what is added
                const uint32_t t = min((st + min((uint32_t) wave, nst - 1))*GQ_WT + (lane >> 3), GQ_ARG(T) - 1);
                asm volatile("" :: "v"(ps));
                ps = moe_gload<int>((moe_gptr) (GQ_ARG(add) + (size_t) t*GQ_ARG(R) + rg*GQ_RN) + (size_t) ((lane & 7)*64));
            }
            if constexpr (MIX) { // the streams for the end of this pass to L2: a line per lane
                const uint32_t t = min((st + min((uint32_t) wave, nst - 1))*GQ_WT + (lane >> 3), GQ_ARG(T) - 1);
                asm volatile("" :: "v"(ps));
                ps = moe_gload<int>((moe_gptr) (GQ_ARG(p) + ((size_t) t*4 + (cs >= KP ? 2 : 0) + ((lane >> 2) & 1))*GQ_E) + (size_t) (rg*256) + (lane & 3)*64);
            }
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
        sl++;
        if (sl == GQ_SLOTS) {
            sl = 0;
            full += GQ_WAVES;
        }
        cs++;

        const uint32_t KP = GQ_ARG(K)/64;
        if (MIX && (cs == KP || cs == 2*KP)) {
            if (wave < (int) nst) {
                const uint32_t t0 = (st + wave)*GQ_WT, s0 = cs == KP ? 0 : 2;
                const int      nj = min((uint32_t) GQ_WT, GQ_ARG(T) - t0);
                uint32_t       vr = lane*4;
                asm volatile("" : "+v"(vr));
                const moe_sptr nf = (moe_sptr) (uintptr_t) (GQ_ARG(nf) + (size_t) t0*4 + s0);
#pragma unroll
                for (int r = 0; r < 2; r++) { // one stream after the other: registers are scarce
                    float v[GQ_WT] = {};
                    moe_gptr pb = (moe_gptr) (GQ_ARG(p) + ((size_t) t0*4 + s0 + r)*GQ_E + rg*64), gb = (moe_gptr) (GQ_ARG(gamma) + (size_t) (s0 + r)*GQ_E + rg*64);
                    auto load = [&](auto J) MOE_INL {
                        MOE_OPAQUE(pb);
                        v[decltype(J)::value] = moe_gload<float>(pb + vr);
                        pb += (size_t) (4*GQ_E*4);
                    };
                    moe_for<0, GQ_WT>(nj, load);
                    MOE_OPAQUE(gb);
                    const float ga = moe_gload<float>(gb + vr);
                    __builtin_amdgcn_sched_barrier(0);
                    auto fold = [&](auto J) MOE_INL {
                        constexpr int j = decltype(J)::value;
                        const float f = __int_as_float(moe_sload<int>(nf + j*16 + r*4));
                        mix[0][j] = fmaf(v[j]*f*ga, gq_sigmoid(acc[r][j]), mix[0][j]);
                    };
                    moe_for<0, GQ_WT>(nj, fold);
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
            fresh = true;
        }
        if (cs == NP*KP || p + 1 == n) {
            const bool whole = p < n1;
            float (&sum)[GQ_NB(OUT)][GQ_WT] = [&]() MOE_INL -> auto & {
                if constexpr (MIX) {
                    return mix;
                } else {
                    return acc;
                }
            }();
            if (wave < (int) nst) {
                if (whole) {
                    gq_emit<OUT, !MIX>(ka, sum, rg, st + wave, lane); // gq_reduce packs the mixed streams, a lane there has four neighbours
                } else {
                    gq_put_part(ka, sum, ct, MIX ? 2 : KP, wave, lane);
                }
            }
#pragma unroll
            for (int j = 0; j < GQ_WT; j++) {
                mix[0][j] = 0.0f;
            }
            ct = p + 1 == n1 ? tr : ct + (whole ? GQ_ARG(ng) : 1);
            cs = p + 1 == n1 ? sr : 0;
            fresh = true;
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

// Adds the parts of the tiles that were cut, in the order of the groups. The last group of gq_gemm could do it, but then one CU
// would work while the others wait. A wave takes the tokens of one wave of a tile
template <int OUT>
static __global__ void __launch_bounds__(64) gq_reduce(const ggml_cuda_gq_args) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const gq_kargs ka = (gq_kargs) __builtin_amdgcn_kernarg_segment_ptr();
    constexpr int NB = GQ_NB(OUT), NV = NB*GQ_WT/4;
    const int lane = threadIdx.x & 63;
    const uint32_t ng = GQ_ARG(ng), NT = GQ_ARG(nt)*GQ_ARG(nr), q = GQ_U(NT/ng), UT = OUT == GQ_MIX ? 2 : GQ_ARG(K)/64;
    const uint32_t cut = (NT - q*ng)*GQ_WAVES, all = cut + (OUT == GQ_MIX && q > 0 ? GQ_ARG(nt)*GQ_WAVES*(GQ_E/256) : 0);
#pragma unroll 1
    for (uint32_t i = blockIdx.x; i < all; i += gridDim.x) {
        uint32_t rg, st, nst;
        if (OUT == GQ_MIX && i >= cut) { // 256 values of a stripe from the whole tiles
            const uint32_t k = i - cut, wave = k%GQ_WAVES, c = (k/GQ_WAVES)%(GQ_E/256), tile = k/GQ_WAVES/(GQ_E/256)*GQ_ARG(nr) + c*4;
            gq_place<OUT>(ka, tile, rg, st, nst);
            if (wave >= nst || tile >= q*ng) {
                continue;
            }
            const uint32_t t0 = (st + wave)*GQ_WT, T = GQ_ARG(T);
            const moe_gptr y = (moe_gptr) (GQ_ARG(y) + (size_t) t0*GQ_E + c*256);
            char * const   o = GQ_ARG(yq) + (size_t) ((st + wave)*(GQ_E/64))*GQ_XS;
            gq_f4 v[GQ_WT] = {};
            auto load = [&](auto J) MOE_INL {
                constexpr int j = decltype(J)::value;
                v[j] = moe_gload<gq_f4>(y + (size_t) (j*GQ_E*4) + lane*16);
            };
            moe_for<0, GQ_WT>(min((uint32_t) GQ_WT, T - t0), load);
            const bool mine = tile + (lane >> 4) < q*ng;
#pragma unroll
            for (int j = 0; j < GQ_WT; j++) {
                float d;
                const uint32_t w = gq_pack4(v[j], d);
                if (mine) {
                    gq_put4(o, c*8 + (lane >> 3), j, w, d);
                }
            }
            continue;
        }
        const uint32_t u = i/GQ_WAVES, wave = i%GQ_WAVES;
        gq_place<OUT>(ka, q*ng + u, rg, st, nst);
        if (wave >= nst) {
            continue;
        }
        const gq_cut  c(ka, u, UT);
        const gq_part b = gq_parts<NB>(ka, c, u, UT, wave, lane);
        float acc[NB][GQ_WT] = {};
#pragma unroll 1
        for (uint32_t k = 0; k < c.parts; k += 4) {
            gq_f4 v[4][NV] = {};
            const int n = min(c.parts - k, 4u);
            auto load = [&](auto P) MOE_INL {
                constexpr int p = decltype(P)::value;
#pragma unroll
                for (int j = 0; j < NV; j++) {
                    v[p][j] = b[(size_t) ((k + p)*(NB*64*GQ_WT/4) + GQ_PART_AT(j))];
                }
            };
            moe_for<0, 4>(n, load);
            __builtin_amdgcn_sched_barrier(0);
            auto add = [&](auto P) MOE_INL {
                constexpr int p = decltype(P)::value;
#pragma unroll
                for (int j = 0; j < NB*GQ_WT; j++) {
                    (&acc[0][0])[j] += v[p][j >> 2][j & 3];
                }
            };
            moe_for<0, 4>(n, add);
        }
        gq_emit<OUT, true>(ka, acc, rg, st + wave, lane);
    }
#else
    NO_DEVICE_CODE;
#endif
}

template <int OUT>
static void gq_launch(const ggml_cuda_gq_args & a, cudaStream_t stream) {
    gq_gemm<OUT><<<a.ng, 64*GQ_WAVES, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
    const int units = a.nt*a.nr%a.ng*GQ_WAVES + (OUT == GQ_MIX && a.nt*a.nr >= a.ng ? a.nt*GQ_WAVES*(GQ_E/256) : 0);
    if (units > 0) {
        gq_reduce<OUT><<<std::min(units, 24*GQ_CUS), 64, 0, stream>>>(a);
        CUDA_CHECK(cudaGetLastError());
    }
}

// Hyper-connections: streams after a block = streams before it + weight of the stream * output of the block, then their RMS
// norm times gamma, quantized. A wave takes two streams of a token. BLOCK: false if the streams are given as they are.
template <bool BLOCK>
static __global__ void __attribute__((amdgpu_num_vgpr(84))) __launch_bounds__(64) gq_streams(const ggml_cuda_gq_streams_args a) {
#if defined(GGML_USE_HIP) && defined(GCN)
    typedef __attribute__((address_space(1))) char * gptr;
    const uint32_t lane = threadIdx.x & 63, TP = (a.T + GQ_WT - 1)/GQ_WT*GQ_WT;
    // offsets of a lane: every address is a uniform base plus one of them
    uint32_t vf = lane*16, vw = (lane >> 4)*GQ_XS + ((lane >> 3) & 1)*256 + (lane & 7)*4, vd = (lane >> 4)*GQ_XS + 512 + ((lane >> 3) & 1)*16;
    asm volatile("" : "+v"(vf), "+v"(vw), "+v"(vd));
    for (uint32_t u = blockIdx.x; u < 2*TP; u += gridDim.x) {
        const uint32_t t = u >> 1, half = u & 1, tok = t%GQ_WT;
        gptr q = (gptr) a.q + (size_t) (t/GQ_WT)*(4*GQ_E/64*GQ_XS);
        auto put = [&](const uint32_t c, const uint32_t w, const float d) MOE_INL { // 256 values
            gptr p = q + (size_t) (c*4*GQ_XS);
            *(__attribute__((address_space(1))) uint32_t *) (p + tok*32 + vw) = w;
            if ((lane & 7) == 0) {
                *(__attribute__((address_space(1))) __half *) (p + tok*2 + vd) = __float2half(d);
            }
        };
        if (t >= (uint32_t) a.T) {
#pragma unroll 1
            for (uint32_t c = 0; c < 2*GQ_E/256; c++) {
                put(half*(2*GQ_E/256) + c, 0, 0.0f);
            }
            continue;
        }
        gq_f4 x[8];
        moe_i4 wg;
        if constexpr (BLOCK) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                x[i] = moe_gload<gq_f4>((moe_gptr) (a.x + t*a.sx) + i*1024 + vf);
            }
            wg = moe_sload<moe_i4>((moe_sptr) (uintptr_t) (a.w + t*a.sw));
        }
#pragma unroll 1
        for (uint32_t s = half*2; s < half*2 + 2; s++) {
            gq_f4 p[8];
            {
                const moe_gptr r = (moe_gptr) (a.r + t*a.sr2 + s*a.sr1);
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    p[i] = moe_gload<gq_f4>(r + i*1024 + vf);
                }
            }
            float ss = 0.0f;
            const gptr  o = (gptr) (a.p + ((size_t) t*4 + s)*GQ_E);
            const float w = BLOCK ? a.s_out*gq_sigmoid(a.s_in*__int_as_float(wg[s])) : 0.0f;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                if constexpr (BLOCK) {
                    p[i] = { fmaf(x[i].x, w, p[i].x), fmaf(x[i].y, w, p[i].y), fmaf(x[i].z, w, p[i].z), fmaf(x[i].w, w, p[i].w) };
                    *(__attribute__((address_space(1))) gq_f4 *) (o + i*1024 + vf) = p[i];
                }
                ss = fmaf(p[i].x, p[i].x, fmaf(p[i].y, p[i].y, fmaf(p[i].z, p[i].z, fmaf(p[i].w, p[i].w, ss))));
            }
            __builtin_amdgcn_sched_barrier(0);
            const float nf = rsqrtf(gq_sum64(ss)*(1.0f/GQ_E) + a.eps);
            if (lane == 0) {
                a.nf[t*4 + s] = nf;
            }
            const moe_gptr gp = (moe_gptr) (a.gamma + (size_t) s*GQ_E);
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const gq_f4 g = moe_gload<gq_f4>(gp + i*1024 + vf);
                __builtin_amdgcn_sched_barrier(0);
                float d;
                const uint32_t w = gq_pack4(p[i]*nf*g, d);
                put(s*(GQ_E/256) + i, w, d);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif
}

// A wave takes 1024 values of a token, a pair of heads at a time
static __global__ void __launch_bounds__(64) gq_norm_gate(const ggml_cuda_gq_norm_gate_args a) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const uint32_t lane = threadIdx.x & 63, parts = a.K/1024, U = (a.T + GQ_WT - 1)/GQ_WT*GQ_WT*parts;
    uint32_t vf = lane*16;
    asm volatile("" : "+v"(vf));
    const gq_f4 g = moe_gload<gq_f4>((moe_gptr) a.gamma + (lane & 31)*16);
    for (uint32_t u = blockIdx.x; u < U; u += gridDim.x) {
        const uint32_t t = GQ_U(u/parts), p = u - t*parts;
        char * q = a.q + (size_t) (t/GQ_WT*(a.K/64))*GQ_XS;
        if (t >= (uint32_t) a.T) {
#pragma unroll
            for (uint32_t i = 0; i < 4 && a.q; i++) {
                gq_put4(q, (p*4 + i)*8 + (lane >> 3), t%GQ_WT, 0, 0.0f);
            }
            continue;
        }
        const moe_gptr yb = (moe_gptr) (a.y + t*a.sy + p*1024), zb = (moe_gptr) (a.z + t*a.sz + p*1024);
        gq_f4 y[4], z[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            y[i] = moe_gload<gq_f4>(yb + i*1024 + vf);
            z[i] = moe_gload<gq_f4>(zb + i*1024 + vf);
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float s = fmaf(y[i].x, y[i].x, fmaf(y[i].y, y[i].y, fmaf(y[i].z, y[i].z, y[i].w*y[i].w)));
            s += gq_dpp<GQ_DPP_1>(s);
            s += gq_dpp<GQ_DPP_2>(s);
            s += gq_dpp<GQ_DPP_4>(s);
            s += gq_dpp<GQ_DPP_8>(s);
            auto at = [&](const int l) MOE_INL { return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(s), l)); };
            const float s0 = at(0) + at(16), s1 = at(32) + at(48);
            const float n = rsqrtf((lane < 32 ? s0 : s1)*(1.0f/128) + a.eps);
            const gq_f4 v = y[i]*n*g*(gq_f4) { gq_sigmoid(z[i].x), gq_sigmoid(z[i].y), gq_sigmoid(z[i].z), gq_sigmoid(z[i].w) };
            if (a.q) {
                float d;
                const uint32_t w = gq_pack4(v, d);
                gq_put4(q, (p*4 + i)*8 + (lane >> 3), t%GQ_WT, w, d);
            }
            if (a.o) {
                *(__attribute__((address_space(1))) gq_f4 *) ((__attribute__((address_space(1))) char *) (a.o + (size_t) t*a.K + p*1024) + i*1024 + vf) = v;
            }
        }
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif
}

void ggml_cuda_gq_norm_gate(const ggml_cuda_gq_norm_gate_args & a, cudaStream_t stream) {
    const int units = (a.T + GQ_WT - 1)/GQ_WT*GQ_WT*(a.K/1024), rounds = (units + 1439)/1440;
    gq_norm_gate<<<(units + rounds - 1)/rounds, 64, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

// A group takes a token, each of its waves 3 of the 12 parts of 256 values
#define GQ_HCS    3072
#define GQ_HCS_NG 480 // groups, see GQ_QG
template <bool WRITE, int NR>
static __global__ void __launch_bounds__(256) gq_hcs(const ggml_cuda_hcs_args a) {
#if defined(GGML_USE_HIP) && defined(GCN)
    typedef __attribute__((address_space(1))) char * gptr;
    __shared__ float part[4][2];
    const uint32_t lane = threadIdx.x & 63, wave = GQ_U(threadIdx.x >> 6), TP = (a.T + GQ_WT - 1)/GQ_WT*GQ_WT;
    uint32_t vf = lane*16, vw = (lane >> 4)*GQ_XS + ((lane >> 3) & 1)*256 + (lane & 7)*4, vd = (lane >> 4)*GQ_XS + 512 + ((lane >> 3) & 1)*16;
    asm volatile("" : "+v"(vf), "+v"(vw), "+v"(vd));
    float m[3][3] = {}, w[3] = {}, rd[2][3] = {};
#pragma unroll
    for (int i = 0; i < 3; i++) {
        if constexpr (WRITE) {
            w[i] = moe_sload<float>((moe_sptr) (uintptr_t) (a.w + i));
#pragma unroll
            for (int k = 0; k < 3; k++) {
                const int b = i*3 + k;
                const uint32_t v = moe_sload<uint32_t>((moe_sptr) (uintptr_t) (a.mix + b/2*4));
                m[i][k] = __uint_as_float(b & 1 ? v & 0xffff0000u : v << 16);
            }
        }
#pragma unroll
        for (int j = 0; j < NR; j++) {
            rd[j][i] = moe_sload<float>((moe_sptr) (uintptr_t) (a.r[j] + i));
        }
    }
    for (uint32_t t = blockIdx.x; t < TP; t += gridDim.x) {
        const uint32_t tok = t%GQ_WT;
        auto put = [&](const int j, const int i, const uint32_t x, const float d) MOE_INL { // 256 values
            gptr p = (gptr) a.q[j] + (size_t) (t/GQ_WT)*(GQ_HCS/64*GQ_XS) + (size_t) ((wave*3 + i)*4*GQ_XS);
            *(__attribute__((address_space(1))) uint32_t *) (p + tok*32 + vw) = x;
            if ((lane & 7) == 0) {
                *(__attribute__((address_space(1))) __half *) (p + tok*2 + vd) = __float2half(d);
            }
        };
        if (t >= (uint32_t) a.T) {
#pragma unroll
            for (int i = 0; i < 3*NR; i++) {
                if (a.q[i/3] != nullptr) {
                    put(i/3, i%3, 0, 0.0f);
                }
            }
            continue;
        }
        gq_f4 s[3][3], u[3], y[2][3];
        const moe_gptr ps = (moe_gptr) (a.s + (size_t) t*3*GQ_HCS) + wave*3072;
#pragma unroll
        for (int k = 0; k < 3; k++) {
#pragma unroll
            for (int i = 0; i < 3; i++) {
                s[k][i] = moe_gload<gq_f4>(ps + k*4*GQ_HCS + i*1024 + vf);
            }
        }
        if constexpr (WRITE) {
            const moe_gptr pu = (moe_gptr) (a.u + (size_t) t*GQ_HCS) + wave*3072;
#pragma unroll
            for (int i = 0; i < 3; i++) {
                u[i] = moe_gload<gq_f4>(pu + i*1024 + vf);
            }
        }
        __builtin_amdgcn_sched_barrier(0);
        float ss[2] = {};
        const gptr po = (gptr) (a.o + (size_t) t*3*GQ_HCS) + wave*3072;
#pragma unroll
        for (int i = 0; i < 3; i++) {
            gq_f4 v[3];
#pragma unroll
            for (int k = 0; k < 3; k++) {
                v[k] = s[k][i];
                if constexpr (WRITE) {
#pragma unroll
                    for (int c = 0; c < 4; c++) {
                        v[k][c] = fmaf(w[k], u[i][c], fmaf(m[k][2], s[2][i][c], fmaf(m[k][1], s[1][i][c], m[k][0]*s[0][i][c])));
                    }
                    *(__attribute__((address_space(1))) gq_f4 *) (po + k*4*GQ_HCS + i*1024 + vf) = v[k];
                }
            }
#pragma unroll
            for (int j = 0; j < NR; j++) {
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    y[j][i][c] = fmaf(rd[j][2], v[2][c], fmaf(rd[j][1], v[1][c], rd[j][0]*v[0][c]));
                    ss[j] = fmaf(y[j][i][c], y[j][i][c], ss[j]);
                }
            }
        }
        if constexpr (NR > 0) {
#pragma unroll
            for (int j = 0; j < NR; j++) {
                const float x = gq_sum64(ss[j]);
                if (lane == 0) {
                    part[wave][j] = x;
                }
            }
            __syncthreads();
            float nf[2];
#pragma unroll
            for (int j = 0; j < NR; j++) {
                nf[j] = rsqrtf(((part[0][j] + part[1][j]) + (part[2][j] + part[3][j]))*(1.0f/GQ_HCS) + a.eps);
            }
            __syncthreads();
#pragma unroll
            for (int j = 0; j < NR; j++) {
                const moe_gptr pg = (moe_gptr) a.g[j] + wave*3072;
                const gptr     py = (gptr) (a.y[j] + (size_t) t*GQ_HCS) + wave*3072;
#pragma unroll
                for (int i = 0; i < 3; i++) {
                    const gq_f4 v = y[j][i]*nf[j]*moe_gload<gq_f4>(pg + i*1024 + vf);
                    *(__attribute__((address_space(1))) gq_f4 *) (py + i*1024 + vf) = v;
                    if (a.q[j] != nullptr) {
                        float d;
                        const uint32_t x = gq_pack4(v, d);
                        put(j, i, x, d);
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif
}

void ggml_cuda_gq_hcs(const ggml_cuda_hcs_args & a, cudaStream_t stream) {
    const int g = std::min(GGML_PAD(a.T, GQ_WT), GQ_HCS_NG);
    if (a.u == nullptr) {
        if (a.nr == 1) {
            gq_hcs<false, 1><<<g, 256, 0, stream>>>(a);
        } else {
            gq_hcs<false, 2><<<g, 256, 0, stream>>>(a);
        }
    } else if (a.nr == 0) {
        gq_hcs<true, 0><<<g, 256, 0, stream>>>(a);
    } else if (a.nr == 1) {
        gq_hcs<true, 1><<<g, 256, 0, stream>>>(a);
    } else {
        gq_hcs<true, 2><<<g, 256, 0, stream>>>(a);
    }
    CUDA_CHECK(cudaGetLastError());
}

static ggml_cuda_gq_args gq_plan(const int64_t K, const int64_t R, const int64_t T, const gq_out out = GQ_FLOAT) {
    ggml_cuda_gq_args a = {};
    a.K  = K;
    a.R  = R;
    a.T  = T;
    a.ns = (T + GQ_WT - 1)/GQ_WT;
    a.nt = (a.ns + GQ_WAVES - 1)/GQ_WAVES;
    a.nr = out == GQ_MIX ? GQ_E/64 : (R + GQ_RN - 1)/GQ_RN;
    a.ng = std::min<int64_t>(GQ_CUS, (int64_t) a.nt*a.nr*(out == GQ_MIX ? 2 : K/64));
    return a;
}

size_t ggml_cuda_gq_x_size(const int64_t K, const int64_t T) {
    return (size_t) ((T + GQ_WT - 1)/GQ_WT*(K/64) + 1)*GQ_XS; // the scalar loads run a step ahead
}

static size_t gq_part_size(const ggml_cuda_gq_args & a, const gq_out out) {
    const uint32_t left = a.nt*a.nr%a.ng, UT = out == GQ_MIX ? 2 : a.K/64;
    return left == 0 ? 0 : (size_t) left*GQ_MAX_PARTS(UT, a.ng, left*UT)*GQ_WAVES*GQ_WT*(out == GQ_MIX ? 64 : GQ_RN)*sizeof(float);
}

size_t ggml_cuda_gq_part_size(const int64_t K, const int64_t R, const int64_t T) {
    return gq_part_size(gq_plan(K, R, T), GQ_FLOAT);
}

void ggml_cuda_gq_quantize(const float * v, const int64_t s1, char * x, const int64_t K, const int64_t T, cudaStream_t stream) {
    ggml_cuda_gq_args a = gq_plan(K, 1, T);
    a.x = x;
    const int64_t units = (a.ns*GQ_WT*(K/4) + 511)/512;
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

void ggml_cuda_gq_gemm(const uint8_t * w, const char * x, float * y, float * part,
        const int64_t K, const int64_t R, const int64_t T, cudaStream_t stream) {
    ggml_cuda_gq_args a = gq_plan(K, R, T);
    a.x    = x;
    a.w    = w;
    a.y    = y;
    a.part = part;
    gq_launch<GQ_FLOAT>(a, stream);
}

// both matrices of a gated FFN: R stays the number of rows of one
static ggml_cuda_gq_args gq_plan_glu(const int64_t K, const int64_t F, const int64_t T) {
    ggml_cuda_gq_args a = gq_plan(K, 2*F, T);
    a.R = F;
    return a;
}

size_t ggml_cuda_gq_ffn_size(const int64_t K, const int64_t F, const int64_t T) {
    return GGML_PAD(ggml_cuda_gq_x_size(F, T), 4096) + std::max(gq_part_size(gq_plan_glu(K, F, T), GQ_GLU), gq_part_size(gq_plan(F, K, T), GQ_ADD));
}

void ggml_cuda_gq_ffn(const uint8_t * gate, const uint8_t * up, const uint8_t * down, const char * x, const float * add, const float * g, float * y,
        char * scratch, const int64_t K, const int64_t F, const int64_t T, cudaStream_t stream) {
    ggml_cuda_gq_args a = gq_plan_glu(K, F, T);
    a.x    = x;
    a.w    = gate;
    a.w2   = up;
    a.yq   = scratch;
    a.part = (float *) (scratch + GGML_PAD(ggml_cuda_gq_x_size(F, T), 4096));
    gq_launch<GQ_GLU>(a, stream);
    ggml_cuda_gq_args b = gq_plan(F, K, T);
    b.x    = scratch;
    b.w    = down;
    b.y    = y;
    b.add  = add;
    b.g    = g;
    b.part = a.part;
    gq_launch<GQ_ADD>(b, stream);
}

// scratch of ggml_cuda_gq_hc: norm factors, activations of the two products, parts of tiles
static void gq_hc_layout(const int64_t T, size_t (&off)[5]) {
    const size_t part = std::max(gq_part_size(gq_plan(4*GQ_E, 256 + 4, T), GQ_SILU), gq_part_size(gq_plan(256, 4*GQ_E, T, GQ_MIX), GQ_MIX));
    const size_t n[4] = { T*4*sizeof(float), ggml_cuda_gq_x_size(4*GQ_E, T), ggml_cuda_gq_x_size(256, T), part };
    off[0] = 0;
    for (int i = 0; i < 4; i++) {
        off[i + 1] = GGML_PAD(off[i] + n[i], 4096);
    }
}

size_t ggml_cuda_gq_hc_size(const int64_t T) {
    size_t off[5];
    gq_hc_layout(T, off);
    return off[4];
}

void ggml_cuda_gq_hc(ggml_cuda_gq_streams_args s, const uint8_t * down, float * lo, float * inject, const uint8_t * up, float * mixed, char * mixed_q,
        const float scale, char * scratch, cudaStream_t stream) {
    const int64_t T = s.T;
    size_t off[5];
    gq_hc_layout(T, off);
    s.nf = (float *) (scratch + off[0]);
    s.q  = scratch + off[1];
    const int units = 2*GGML_PAD(T, GQ_WT), rounds = (units + 24*GQ_CUS - 1)/(24*GQ_CUS), groups = (units + rounds - 1)/rounds;
    if (s.x != nullptr) {
        gq_streams<true><<<groups, 64, 0, stream>>>(s);
    } else {
        gq_streams<false><<<groups, 64, 0, stream>>>(s);
    }
    CUDA_CHECK(cudaGetLastError());

    ggml_cuda_gq_args a = gq_plan(4*GQ_E, 256 + 4, T);
    a.x     = s.q;
    a.w     = down;
    a.y     = lo;
    a.yq    = scratch + off[2];
    a.w4    = inject;
    a.scale = scale;
    a.part  = (float *) (scratch + off[3]);
    gq_launch<GQ_SILU>(a, stream);

    ggml_cuda_gq_args b = gq_plan(256, 4*GQ_E, T, GQ_MIX);
    b.x     = a.yq;
    b.w     = up;
    b.y     = mixed;
    b.yq    = mixed_q;
    b.scale = scale;
    b.p     = s.p;
    b.nf    = s.nf;
    b.gamma = s.gamma;
    b.part  = a.part;
    gq_launch<GQ_MIX>(b, stream);
}
