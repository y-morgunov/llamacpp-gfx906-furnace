#pragma once
// decoders of the low-bit formats, see gcn-iq.cuh
#include "gcn-iq.cuh"
#include "gcn-q8.cuh"

#define GGML_COMMON_DECL_HIP
#define GGML_COMMON_IMPL_HIP
#include "ggml-common.h"

#if defined(GGML_USE_HIP) && defined(GCN)
typedef const __attribute__((address_space(3))) uint32_t * iq_lds;

// words of the table that a format looks its groups of 8 (IQ3_XXS: 4) weights up in
template <int F> static constexpr __host__ __device__ int iq_words() {
    return F == IQ_1S ? 2048 : F == IQ_2XXS ? 512 : F == IQ_2XS ? 1024 : F == IQ_2S ? 2048 : F == IQ_3XXS ? 256 : 1;
}
template <int F> static __device__ __forceinline__ void iq_fill(uint32_t * lds, const int t, const int n) {
    for (int i = t; i < iq_words<F>(); i += n) {
        if constexpr (F == IQ_1S) {
            lds[i] = iq1s_grid_gpu[i];
        } else if constexpr (F == IQ_2XXS) {
            lds[i] = ((const uint32_t *) iq2xxs_grid)[i];
        } else if constexpr (F == IQ_2XS) {
            lds[i] = ((const uint32_t *) iq2xs_grid)[i];
        } else if constexpr (F == IQ_2S) {
            lds[i] = ((const uint32_t *) iq2s_grid)[i];
        } else if constexpr (F == IQ_3XXS) {
            lds[i] = iq3xxs_grid[i];
        }
    }
}

struct iq_raw { // 64 weights of a row as they are in memory
    moe_i4   a;
    moe_i2   b;
    uint32_t c, d;
};
struct iq_ahead { // the small fields of four steps: a load for each step would miss the cache every time
    moe_i4 b;
    moe_i2 c;
};

// 64 weights: pa, pb, pc, pd are where the fields of the row of lane 0 are, sa .. sd bytes to the next row
template <int F>
static __device__ __forceinline__ void iq_load(iq_raw & r, const moe_gptr pa, const moe_gptr pb, const moe_gptr pc, const moe_gptr pd,
        const uint32_t va, const uint32_t vb, const uint32_t vc, const uint32_t vd, const bool factors) {
    constexpr iq_fmt f = iq_format(F);
    if constexpr (f.a == 8) {
        r.a = *(const __attribute__((address_space(1))) moe_i4u2 *) (pa + va);
    } else {
        const moe_i2 v = *(const __attribute__((address_space(1))) moe_i2 *) (pa + va);
        r.a.x = v.x;
        r.a.y = v.y;
    }
    if constexpr (f.b == 4) {
        r.b = *(const __attribute__((address_space(1))) moe_i2 *) (pb + vb);
    } else if constexpr (f.b == 2) {
        r.b.x = *(const __attribute__((address_space(1))) int *) (pb + vb);
    } else if constexpr (f.b == 1) {
        r.b.x = *(const __attribute__((address_space(1))) uint16_t *) (pb + vb);
    }
    if constexpr (f.c == 1) {
        r.c = *(const __attribute__((address_space(1))) uint16_t *) (pc + vc);
    }
    if (factors) {
        if constexpr (f.d == 2) {
            r.d = *(const __attribute__((address_space(1))) uint16_t *) (pd + vd);
        } else {
            r.d = *(const __attribute__((address_space(1))) uint32_t *) (pd + vd);
        }
    }
}
// step of 64 weights of 64 rows of gate or up, from row0 on
template <int F> static __device__ __forceinline__ void iq_load_row(iq_raw & r, const moe_gptr row0, const int step) {
    constexpr iq_fmt   f = iq_format(F);
    constexpr uint32_t G = IQ_NE/32, B = G*f.a, C = B + G*f.b, D = C + G*f.c;
    const uint32_t v = (threadIdx.x & 63)*iq_row(F);
    iq_load<F>(r, row0 + (size_t) (step*2*f.a), row0 + (size_t) (B + step*2*f.b), row0 + (size_t) (C + step*2*f.c), row0 + (size_t) (D + step/4*f.d), v, v, v, v, step%4 == 0);
}
// the same of down: cols are the columns of a share, row is the first row, step is below 4
template <int F> static __device__ __forceinline__ void iq_load_cols(iq_raw & r, const moe_gptr cols, const uint32_t row, const int step) {
    constexpr iq_fmt   f = iq_format(F);
    constexpr uint32_t B = IQ_NE*8*f.a, C = B + IQ_NE*8*f.b, D = C + IQ_NE*8*f.c;
    const uint32_t v = threadIdx.x & 63;
    iq_load<F>(r, cols + (size_t) (row*8*f.a + step*2*f.a), cols + (size_t) (B + row*8*f.b + step*2*f.b), cols + (size_t) (C + row*8*f.c + step*2*f.c),
        cols + (size_t) (D + row*f.d), v*(8*f.a), v*(8*f.b), v*(8*f.c), v*f.d, step == 0);
}

// the same step by step in a loop, the small fields come for four steps at once
template <int F>
static __device__ __forceinline__ void iq_next(iq_raw & r, iq_ahead & h, const int sub, const moe_gptr pa, const moe_gptr pb, const moe_gptr pc, const moe_gptr pd,
        const uint32_t va, const uint32_t vb, const uint32_t vc, const uint32_t vd) {
    const bool factors = sub == 0; // step of four, pb and pc are those of the first one
    constexpr iq_fmt f = iq_format(F);
    if constexpr (f.a == 8) {
        r.a = *(const __attribute__((address_space(1))) moe_i4u2 *) (pa + va);
    } else {
        const moe_i2 v = *(const __attribute__((address_space(1))) moe_i2 *) (pa + va);
        r.a.x = v.x;
        r.a.y = v.y;
    }
    if constexpr (f.b == 4) {
        r.b = *(const __attribute__((address_space(1))) moe_i2 *) (pb + vb);
    } else if constexpr (f.b == 2) {
        if (sub == 0) {
            h.b = *(const __attribute__((address_space(1))) moe_i4u2 *) (pb + vb);
        }
        r.b.x = sub == 0 ? h.b.x : sub == 1 ? h.b.y : sub == 2 ? h.b.z : h.b.w;
    } else if constexpr (f.b == 1) {
        if (sub == 0) {
            const moe_i2 v = *(const __attribute__((address_space(1))) moe_i2 *) (pb + vb);
            h.b.x = v.x;
            h.b.y = v.y;
        }
        r.b.x = (int) ((uint32_t) (sub < 2 ? h.b.x : h.b.y) >> ((sub & 1)*16));
    }
    if constexpr (f.c == 1) {
        if (sub == 0) {
            h.c = *(const __attribute__((address_space(1))) moe_i2 *) (pc + vc);
        }
        r.c = (uint32_t) (sub < 2 ? h.c.x : h.c.y) >> ((sub & 1)*16);
    }
    if (factors) {
        if constexpr (f.d == 2) {
            r.d = *(const __attribute__((address_space(1))) uint16_t *) (pd + vd);
        } else {
            r.d = *(const __attribute__((address_space(1))) uint32_t *) (pd + vd);
        }
    }
}
template <int F> static __device__ __forceinline__ void iq_next_row(iq_raw & r, iq_ahead & h, const moe_gptr row0, const int step) {
    constexpr iq_fmt   f = iq_format(F);
    constexpr uint32_t G = IQ_NE/32, B = G*f.a, C = B + G*f.b, D = C + G*f.c;
    const uint32_t v = (threadIdx.x & 63)*iq_row(F);
    const int g = f.b == 4 ? step : step & ~3;
    iq_next<F>(r, h, step & 3, row0 + (size_t) (step*2*f.a), row0 + (size_t) (B + g*2*f.b), row0 + (size_t) (C + g*2*f.c), row0 + (size_t) (D + step/4*f.d), v, v, v, v);
}
template <int F> static __device__ __forceinline__ void iq_next_cols(iq_raw & r, iq_ahead & h, const moe_gptr cols, const uint32_t row, const int step) {
    constexpr iq_fmt   f = iq_format(F);
    constexpr uint32_t B = IQ_NE*8*f.a, C = B + IQ_NE*8*f.b, D = C + IQ_NE*8*f.c;
    const uint32_t v = threadIdx.x & 63;
    iq_next<F>(r, h, step, cols + (size_t) (row*8*f.a + step*2*f.a), cols + (size_t) (B + row*8*f.b + (f.b == 4 ? step*2*f.b : 0)), cols + (size_t) (C + row*8*f.c),
        cols + (size_t) (D + row*f.d), v*(8*f.a), v*(8*f.b), v*(8*f.c), v*f.d);
}

template <int F> static constexpr __device__ bool iq_two() { return F == IQ_2XS || F == IQ_2S || F == IQ_2K; } // scales of 16 weights, else of 32

struct iq_weights { // value = w*d (scales of 32), w*s*d (of 16, integers) or w*q (of 16)
    moe_i4 w[4];
    float  d[2];
    int    s[4];
    float  q[4];
};

static __device__ __forceinline__ uint32_t iq_neg(const uint32_t g, const uint32_t nib) { // changes the sign of the bytes i of g with bit i of nib, none of them is 0
    const uint32_t b = (nib*0x204081u) & 0x01010101u;
    return (g ^ ((b << 8) - b)) + b;
}
static __device__ __forceinline__ uint32_t iq_sign8(const uint32_t s7) { // the number of signs is even
    return s7 | (((uint32_t) __builtin_popcount(s7) & 1u) << 7);
}
static __device__ __forceinline__ float iq_half(const uint32_t h) {
    return __half2float(*reinterpret_cast<const __half *>(&h));
}

template <int F> static __device__ __forceinline__ void iq_decode(iq_weights & k, const iq_raw & r, const iq_lds lds) {
    auto bits = [](const uint32_t v, const int o, const int n) MOE_INL { return (uint32_t) __builtin_amdgcn_ubfe(v, o, n); };
    auto put8 = [&](const int g, const uint32_t idx, const uint32_t s8) MOE_INL { // group g of 8 weights
        k.w[g >> 1][(g & 1)*2]     = iq_neg(lds[idx*2],     s8 & 15u);
        k.w[g >> 1][(g & 1)*2 + 1] = iq_neg(lds[idx*2 + 1], bits(s8, 4, 4));
    };
    const float d = iq_half(r.d);
    if constexpr (F == IQ_1S) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const uint32_t v = h ? (uint32_t) r.b.x >> 16 : (uint32_t) r.b.x & 0xFFFFu, a = h ? r.a.y : r.a.x;
            // 8*(g - 1) + 1 or - 1
            const uint32_t lut = (v >> 15) ? 0x0007FFF7u : 0x000901F9u;
            k.d[h] = 0.125f*d*(float) (2*bits(v, 12, 3) + 1);
#pragma unroll
            for (int l = 0; l < 4; l++) {
                const uint32_t g = lds[bits(a, 8*l, 8) | bits(v, 3*l, 3) << 8];
                k.w[h*2 + (l >> 1)][(l & 1)*2]     = __builtin_amdgcn_perm(lut, lut, g & 0x0F0F0F0Fu);
                k.w[h*2 + (l >> 1)][(l & 1)*2 + 1] = __builtin_amdgcn_perm(lut, lut, (g >> 4) & 0x0F0F0F0Fu);
            }
        }
    } else if constexpr (F == IQ_2XXS) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const uint32_t a = r.a[h*2], s = r.a[h*2 + 1];
            k.d[h] = 0.125f*d*(float) (2*(s >> 28) + 1);
#pragma unroll
            for (int l = 0; l < 4; l++) {
                put8(h*4 + l, bits(a, 8*l, 8), iq_sign8(bits(s, 7*l, 7)));
            }
        }
    } else if constexpr (F == IQ_2XS) {
        k.d[0] = 0.125f*d;
#pragma unroll
        for (int l = 0; l < 8; l++) {
            const uint32_t v = r.a[l >> 1];
            put8(l, bits(v, (l & 1)*16, 9), iq_sign8(bits(v, (l & 1)*16 + 9, 7)));
        }
#pragma unroll
        for (int q = 0; q < 4; q++) {
            k.s[q] = 2*bits(r.b.x, 4*q, 4) + 1;
        }
    } else if constexpr (F == IQ_2S) {
        k.d[0] = 0.125f*d;
#pragma unroll
        for (int l = 0; l < 8; l++) {
            put8(l, bits(r.a[(l >> 2)*2], (l & 3)*8, 8) | bits(r.b.x, l*2, 2) << 8, bits(r.a[(l >> 2)*2 + 1], (l & 3)*8, 8));
        }
#pragma unroll
        for (int q = 0; q < 4; q++) {
            k.s[q] = 2*bits(r.c, 4*q, 4) + 1;
        }
    } else if constexpr (F == IQ_3XXS) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const uint32_t s = r.b[h];
            k.d[h] = 0.25f*d*(float) (2*(s >> 28) + 1);
#pragma unroll
            for (int l = 0; l < 4; l++) {
                const uint32_t a = r.a[h*2 + (l >> 1)], s8 = iq_sign8(bits(s, 7*l, 7));
                k.w[h*2 + (l >> 1)][(l & 1)*2]     = iq_neg(lds[bits(a, (l & 1)*16, 8)],     s8 & 15u);
                k.w[h*2 + (l >> 1)][(l & 1)*2 + 1] = iq_neg(lds[bits(a, (l & 1)*16 + 8, 8)], bits(s8, 4, 4));
            }
        }
    } else { // the four values of 16 weights as int8
        const float m = iq_half(r.d >> 16);
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const uint32_t v = bits(r.b.x, 8*q, 8);
            const float s = d*(float) (v & 15u), o = -m*(float) (v >> 4), top = fmaxf(fabsf(o), fabsf(o + 3.0f*s)), inv = top > 0.0f ? 127.0f/top : 0.0f;
            uint32_t lut = 0;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                lut |= ((uint32_t) (int) rintf((o + (float) i*s)*inv) & 255u) << (8*i);
            }
            k.q[q] = top*(1.0f/127.0f);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                k.w[q][i] = __builtin_amdgcn_perm(lut, lut, ((uint32_t) r.a[q] >> (2*i)) & 0x03030303u);
            }
        }
    }
}

static __device__ __forceinline__ int iq_mad24(const int a, const int b, const int c) {
    int r;
    asm("v_mad_i32_i24 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
    return r;
}

// a VGPR times fp16 half h of an SGPR
template <int h> static __device__ __forceinline__ float iq_mul(const float f, const int s) {
    float r;
    if constexpr (h == 0) {
        asm("v_fma_mix_f32 %0, %1, %2, 0 op_sel_hi:[0,1,0]" : "=v"(r) : "v"(f), "s"(s));
    } else {
        asm("v_fma_mix_f32 %0, %1, %2, 0 op_sel:[0,1,0] op_sel_hi:[0,1,0]" : "=v"(r) : "v"(f), "s"(s));
    }
    return r;
}

template <int F> static __device__ __forceinline__ float iq_mac(float acc, const iq_weights & k, const moe_i16 x, const int dx) {
    auto dot = [&](const int q, const int i0) MOE_INL { // 16 weights
        int i = i0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            i = ggml_cuda_dp4a(k.w[q][j], x[q*4 + j], i);
        }
        return i;
    };
    if constexpr (!iq_two<F>()) {
        acc = fmaf(iq_mul<0>(k.d[0], dx), (float) dot(1, dot(0, 0)), acc);
        acc = fmaf(iq_mul<1>(k.d[1], dx), (float) dot(3, dot(2, 0)), acc);
    } else if constexpr (F == IQ_2K) {
        acc = fmaf(iq_mul<0>(k.q[0], dx), (float) dot(0, 0), acc);
        acc = fmaf(iq_mul<0>(k.q[1], dx), (float) dot(1, 0), acc);
        acc = fmaf(iq_mul<1>(k.q[2], dx), (float) dot(2, 0), acc);
        acc = fmaf(iq_mul<1>(k.q[3], dx), (float) dot(3, 0), acc);
    } else {
        const int i0 = iq_mad24(dot(1, 0), k.s[1], iq_mad24(dot(0, 0), k.s[0], 0));
        const int i1 = iq_mad24(dot(3, 0), k.s[3], iq_mad24(dot(2, 0), k.s[2], 0));
        acc = fmaf(iq_mul<0>(k.d[0], dx), (float) i0, acc);
        acc = fmaf(iq_mul<1>(k.d[0], dx), (float) i1, acc);
    }
    return acc;
}

// the activations of a tile as one stream, two tokens ahead of the products (see q8_stream)
struct iq_stream {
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
    // back: the stream starts again behind the last pair
    template <int F>
    __device__ __forceinline__ void step(float (&acc)[IQ_TN], const iq_weights & k, const int n_pairs, const bool back, const moe_sptr x, const moe_sptr s) {
        auto pair = [&](auto I) MOE_INL {
            constexpr int j = 2*decltype(I)::value;
            MOE_AFTER(xq, x0, x1, d);
            const bool turn = back && j/2 + 1 == n_pairs;
            xq = turn ? x : xq + (size_t) 128;
            xd = turn ? s : xd + (size_t) 8;
            const moe_i16 y0 = moe_sload_now<moe_i16>(xq), y1 = moe_sload_now<moe_i16>(xq + 64);
            const moe_i2  e  = moe_sload_now<moe_i2>(xd);
            if constexpr (j%Q8_PF == 0) {
                asm volatile("" :: "v"(pf));
                pf = moe_gload<int>((moe_gptr) (uintptr_t) xq + (size_t) ((Q8_PF - 2)*64) + vx);
            }
            __builtin_amdgcn_sched_barrier(0); // or the loads sink below the products
            acc[j]     = iq_mac<F>(acc[j],     k, x0, d.x);
            acc[j + 1] = iq_mac<F>(acc[j + 1], k, x1, d.y);
            asm volatile("" : "+v"(acc[j]), "+v"(acc[j + 1])); // or the sums sink below the loop
            x0 = y0; x1 = y1; d = e;
        };
        moe_for<0, IQ_TN/2>(n_pairs, pair);
    }
};
#endif
