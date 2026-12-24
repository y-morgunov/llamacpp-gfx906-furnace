#pragma once
#include "common.cuh"

// Building blocks of the Q8_0 prompt kernels for gfx906 (wave64): activations in SGPRs, weights in VGPRs.
#if defined(GGML_USE_HIP) && defined(GCN)
#include <type_traits>
#define MOE_INL __attribute__((always_inline))
typedef int moe_i2   __attribute__((ext_vector_type(2), aligned(4)));
typedef int moe_i4   __attribute__((ext_vector_type(4)));
typedef int moe_i4u2 __attribute__((ext_vector_type(4), aligned(2)));
typedef int moe_i16  __attribute__((ext_vector_type(16), aligned(4)));
typedef const __attribute__((address_space(4))) char * moe_sptr; // scalar loads
typedef const __attribute__((address_space(1))) char * moe_gptr;

template <typename T>
static __device__ __forceinline__ T moe_sload(const moe_sptr p) {
    return *(const __attribute__((address_space(4))) T *) p;
}

// volatile: stays where it is written, or the compiler moves the load of the next tokens down to their use
template <typename T>
static __device__ __forceinline__ T moe_sload_now(const moe_sptr p) {
    return *(const volatile __attribute__((address_space(4))) T *) p;
}

template <typename T>
static __device__ __forceinline__ T moe_gload(const moe_gptr p) {
    return *(const __attribute__((address_space(1))) T *) p;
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
// scalar loads return out of order, so a wait is a wait for all of them: p becomes known only after x0, x1 and d have
// arrived, and the next loads (from p) are issued after that wait and not before it
#define MOE_AFTER(p, x0, x1, d) asm volatile("" : "+s"(p) : "s"(x0), "s"(x1), "s"(d))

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

// Activations of a tile of tokens: [step][token] cache lines of 64 values and a plane of pairs of fp16 scales. A wave reads
// them as one stream, two tokens ahead of the products. Neighbouring lines matter: the scalar cache hashes its sets, and
// at the stride of a whole row it keeps only 32 lines of 256. The number of tokens of a tile is rounded up to even.
#define Q8_PF 8 // tokens of a block fetched to L2 ahead of the scalar loads, or the weights push the activations out
struct q8_stream {
    moe_sptr xq, xd;
    moe_i16  x0, x1;
    moe_i2   d;
    uint32_t vx;
    int      pf;
    __device__ __forceinline__ void start(const moe_sptr x, const moe_sptr s) {
        xq = x;
        xd = s;
        vx = (threadIdx.x & (Q8_PF - 1))*64;
        x0 = moe_sload_now<moe_i16>(xq);
        x1 = moe_sload_now<moe_i16>(xq + 64);
        d  = moe_sload_now<moe_i2>(xd);
        pf = moe_gload<int>((moe_gptr) (uintptr_t) xq + vx);
    }
    // 64 weights of the rows of the lanes with all tokens of the tile
    template <int TN>
    __device__ __forceinline__ void step(float (&acc)[TN], const moe_i4 * w, const uint32_t dw, const int n_pairs) {
        auto pair = [&](auto I) MOE_INL {
            constexpr int j = 2*decltype(I)::value;
            MOE_AFTER(xq, x0, x1, d);
            xq += (size_t) 128;
            xd += (size_t) 8;
            const moe_i16 y0 = moe_sload_now<moe_i16>(xq), y1 = moe_sload_now<moe_i16>(xq + 64);
            const moe_i2  e  = moe_sload_now<moe_i2>(xd);
            if constexpr (j%Q8_PF == 0) {
                asm volatile("" :: "v"(pf));
                pf = moe_gload<int>((moe_gptr) (uintptr_t) xq + (size_t) ((Q8_PF - 2)*64) + vx);
            }
            __builtin_amdgcn_sched_barrier(0); // or the loads sink below the products
            acc[j]     = moe_mac(acc[j],     w, dw, x0, d.x);
            acc[j + 1] = moe_mac(acc[j + 1], w, dw, x1, d.y);
            asm volatile("" : "+v"(acc[j]), "+v"(acc[j + 1])); // or the sums sink below the loop
            x0 = y0; x1 = y1; d = e;
        };
        moe_for<0, TN/2>(n_pairs, pair);
    }
};

// The same with two weight rows per lane: [step of 32 values][token] blocks of 32 bytes, tokens in fours. Twice the work per
// loaded word hides twice the latency.
template <int ha, int hb>
static __device__ __forceinline__ float q8_scale(const uint32_t a, const int s) { // fp16 halves ha of a and hb of s
    float r;
    if constexpr (ha == 0 && hb == 0) {
        asm("v_fma_mix_f32 %0, %1, %2, 0 op_sel_hi:[1,1,0]" : "=v"(r) : "v"(a), "s"(s));
    } else if constexpr (ha == 1 && hb == 0) {
        asm("v_fma_mix_f32 %0, %1, %2, 0 op_sel:[1,0,0] op_sel_hi:[1,1,0]" : "=v"(r) : "v"(a), "s"(s));
    } else if constexpr (ha == 0) {
        asm("v_fma_mix_f32 %0, %1, %2, 0 op_sel:[0,1,0] op_sel_hi:[1,1,0]" : "=v"(r) : "v"(a), "s"(s));
    } else {
        asm("v_fma_mix_f32 %0, %1, %2, 0 op_sel:[1,1,0] op_sel_hi:[1,1,0]" : "=v"(r) : "v"(a), "s"(s));
    }
    return r;
}
struct q8_stream2 {
    moe_sptr xq, xd;
    moe_i16  x0, x1;
    moe_i2   d;
    uint32_t vx;
    int      pf;
    __device__ __forceinline__ void start(const moe_sptr x, const moe_sptr s) {
        xq = x;
        xd = s;
        vx = (threadIdx.x & 7)*64;
        x0 = moe_sload_now<moe_i16>(xq);
        x1 = moe_sload_now<moe_i16>(xq + 64);
        d  = moe_sload_now<moe_i2>(xd);
        pf = moe_gload<int>((moe_gptr) (uintptr_t) xq + vx);
    }
    // 32 weights (w[row][2]) of two rows with all tokens of the tile, half h of the pairs of scales dw[row]
    template <int h, int TN>
    __device__ __forceinline__ void step(float (&acc)[2][TN], const moe_i4 (&w)[2][2], const uint32_t (&dw)[2], const int n_fours) {
        auto four = [&](auto I) MOE_INL {
            constexpr int j = 4*decltype(I)::value;
            MOE_AFTER(xq, x0, x1, d);
            xq += (size_t) 128;
            xd += (size_t) 8;
            const moe_i16 y0 = moe_sload_now<moe_i16>(xq), y1 = moe_sload_now<moe_i16>(xq + 64);
            const moe_i2  e  = moe_sload_now<moe_i2>(xd);
            if constexpr (j%16 == 0) { // to L2, or the weights push the activations out
                asm volatile("" :: "v"(pf));
                pf = moe_gload<int>((moe_gptr) (uintptr_t) xq + (size_t) 384 + vx);
            }
            __builtin_amdgcn_sched_barrier(0); // or the loads sink below the products
            auto one = [&](auto QQ) MOE_INL {
                constexpr int q = decltype(QQ)::value;
                const moe_i16 & x = q < 2 ? x0 : x1;
#pragma unroll
                for (int r = 0; r < 2; r++) {
                    int i = 0;
#pragma unroll
                    for (int k = 0; k < 8; k++) {
                        i = ggml_cuda_dp4a(w[r][k >> 2][k & 3], x[(q & 1)*8 + k], i);
                    }
                    acc[r][j + q] = fmaf(q8_scale<h, q & 1>(dw[r], q < 2 ? d.x : d.y), (float) i, acc[r][j + q]);
                }
            };
            one(std::integral_constant<int, 0>{});
            one(std::integral_constant<int, 1>{});
            one(std::integral_constant<int, 2>{});
            one(std::integral_constant<int, 3>{});
            asm volatile("" : "+v"(acc[0][j]), "+v"(acc[0][j + 1]), "+v"(acc[0][j + 2]), "+v"(acc[0][j + 3]),
                              "+v"(acc[1][j]), "+v"(acc[1][j + 1]), "+v"(acc[1][j + 2]), "+v"(acc[1][j + 3])); // or the sums sink below the loop
            x0 = y0; x1 = y1; d = e;
        };
        moe_for<0, TN/4>(n_fours, four);
    }
};
#endif // defined(GGML_USE_HIP) && defined(GCN)
