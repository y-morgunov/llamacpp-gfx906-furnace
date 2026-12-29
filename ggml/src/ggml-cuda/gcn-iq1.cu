#include "gcn-iq-kernel.cuh"
#include "ggml-impl.h"
#include "unary.cuh"

#if defined(GGML_USE_HIP) && defined(GCN)
// by value: a bit cast of an element of a vector takes the first one
static __device__ __forceinline__ float iq_f32(const int v) {
    return __builtin_bit_cast(float, v);
}

// 64 weights of the row of a lane with 64 activations
template <int F> static __device__ __forceinline__ float iq1_mac(float acc, const iq_weights & k, const moe_i16 x, const float d0, const float d1) {
    auto dot = [&](const int q, const int i0) MOE_INL { // 16 weights
        int i = i0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            i = ggml_cuda_dp4a(k.w[q][j], x[q*4 + j], i);
        }
        return i;
    };
    if constexpr (!iq_two<F>()) {
        acc = fmaf(k.d[0]*d0, (float) dot(1, dot(0, 0)), acc);
        acc = fmaf(k.d[1]*d1, (float) dot(3, dot(2, 0)), acc);
    } else if constexpr (F == IQ_2K) {
        acc = fmaf(d0, fmaf(k.q[0], (float) dot(0, 0), k.q[1]*(float) dot(1, 0)), acc);
        acc = fmaf(d1, fmaf(k.q[2], (float) dot(2, 0), k.q[3]*(float) dot(3, 0)), acc);
    } else {
        const int i0 = iq_mad24(dot(1, 0), k.s[1], iq_mad24(dot(0, 0), k.s[0], 0));
        const int i1 = iq_mad24(dot(3, 0), k.s[3], iq_mad24(dot(2, 0), k.s[2], 0));
        acc = fmaf(k.d[0]*d0, (float) i0, acc);
        acc = fmaf(k.d[0]*d1, (float) i1, acc);
    }
    return acc;
}
#endif

// int8 with a scale for 32 values
static __global__ void __launch_bounds__(256) iq1_quant(const float * __restrict__ x, int8_t * __restrict__ xq, float * __restrict__ xd) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const int lane = threadIdx.x & 63, o = blockIdx.x*256 + (threadIdx.x & ~63);
    const float v = x[o + lane], m = warp_reduce_max<32>(fabsf(v)), d = m/127.0f;
    const uint32_t w = moe_pack_quad(m == 0.0f ? 0 : (int) roundf(v/d));
    if ((lane & 3) == 0) {
        *(uint32_t *) (xq + o + lane) = w;
    }
    if ((lane & 31) == 0) {
        xd[(o + lane)/32] = d;
    }
#else
    GGML_UNUSED(x); GGML_UNUSED(xq); GGML_UNUSED(xd);
    NO_DEVICE_CODE;
#endif
}

// 64 hidden units of a share: four waves, gate and up, half of the columns each
template <int F>
static __global__ void __launch_bounds__(256) iq1_rows(const ggml_cuda_iq1_args a) {
#if defined(GGML_USE_HIP) && defined(GCN)
    __shared__ uint32_t lds[iq_words<F>()];
    __shared__ float    part[4][64];
    const int     lane = threadIdx.x & 63, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), ij = blockIdx.x/4, un = blockIdx.x%4;
    const moe_i4  job  = moe_sload<moe_i4>((moe_sptr) (uintptr_t) (a.jobs + ij));
    if ((job.x | job.y) == 0) {
        return;
    }
    iq_fill<F>(lds, threadIdx.x, 256);
    __syncthreads();
    const moe_gptr row0 = (moe_gptr) (((uintptr_t) (uint32_t) job.y << 32) | (uint32_t) job.x) + (size_t) (((wave & 1)*256 + un*64)*iq_row(F));
    const int      s0   = (wave >> 1)*(IQ_XK/2);
    const moe_sptr xq   = (moe_sptr) (uintptr_t) a.xq + (size_t) (s0*64), xd = (moe_sptr) (uintptr_t) a.xd + (size_t) (s0*8);
    iq_raw r[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        iq_load_row<F>(r[i], row0, s0 + i);
    }
    float acc = 0.0f;
#pragma unroll 1
    for (int s = 0; s < IQ_XK/2; s += 4) {
        iq_raw n[4] = { r[0], r[1], r[2], r[3] };
        if (s + 4 < IQ_XK/2) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                iq_load_row<F>(r[i], row0, s0 + s + 4 + i);
            }
        }
        const uint32_t d = n[0].d;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const moe_i16 x = moe_sload<moe_i16>(xq + (size_t) ((s + i)*64));
            const moe_i2  e = moe_sload<moe_i2>(xd + (size_t) ((s + i)*8));
            iq_weights k;
            n[i].d = d;
            iq_decode<F>(k, n[i], (iq_lds) lds);
            acc = iq1_mac<F>(acc, k, x, iq_f32(e.x), iq_f32(e.y));
        }
    }
    part[wave][lane] = acc;
    __syncthreads();
    if (wave == 0) {
        const float v = ggml_cuda_op_swiglu_clamp_single(part[0][lane] + part[2][lane], part[1][lane] + part[3][lane], a.limit), m = warp_reduce_max<32>(fabsf(v)), d = m/127.0f;
        const uint32_t w = moe_pack_quad(m == 0.0f ? 0 : (int) roundf(v/d));
        const int o = (ij*4 + un)*64 + lane;
        if ((lane & 3) == 0) {
            *(uint32_t *) (a.hq + o) = w;
        }
        if ((lane & 31) == 0) {
            a.hd[o/32] = d*iq_f32(job.z);
        }
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif
}

// 64 outputs: the waves share the jobs
template <int F>
static __global__ void __launch_bounds__(512) iq1_cols(const ggml_cuda_iq1_args a) {
#if defined(GGML_USE_HIP) && defined(GCN)
    __shared__ uint32_t lds[iq_words<F>()];
    __shared__ float    part[8][64];
    const int lane = threadIdx.x & 63, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), row0 = blockIdx.x*64;
    iq_fill<F>(lds, threadIdx.x, 512);
    __syncthreads();
    float acc = 0.0f;
#pragma unroll 1
    for (int j = wave; j < a.n_jobs; j += 8) {
        const moe_i2 job = moe_sload<moe_i2>((moe_sptr) (uintptr_t) (a.jobs + j));
        if ((job.x | job.y) == 0) {
            continue;
        }
        const moe_gptr cols = (moe_gptr) (((uintptr_t) (uint32_t) job.y << 32) | (uint32_t) job.x) + (size_t) a.down;
        const moe_sptr hq = (moe_sptr) (uintptr_t) a.hq + (size_t) (j*256), hd = (moe_sptr) (uintptr_t) a.hd + (size_t) (j*32);
        iq_raw r[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            iq_load_cols<F>(r[i], cols, row0, i);
        }
        const uint32_t d = r[0].d;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const moe_i16 x = moe_sload<moe_i16>(hq + (size_t) (i*64));
            const moe_i2  e = moe_sload<moe_i2>(hd + (size_t) (i*8));
            iq_weights k;
            r[i].d = d;
            iq_decode<F>(k, r[i], (iq_lds) lds);
            acc = iq1_mac<F>(acc, k, x, iq_f32(e.x), iq_f32(e.y));
        }
    }
    part[wave][lane] = acc;
    __syncthreads();
    if (wave == 0) {
        float s = part[0][lane];
#pragma unroll
        for (int i = 1; i < 8; i++) {
            s += part[i][lane];
        }
        a.out[row0 + lane] = s;
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif
}

void ggml_cuda_iq1_quant(const float * x, int8_t * xq, float * xd, cudaStream_t stream) {
    iq1_quant<<<IQ_NE/256, 256, 0, stream>>>(x, xq, xd);
}

void ggml_cuda_iq1_ffn(ggml_cuda_iq1_args a, const int t_gu, const int t_d, cudaStream_t stream) {
    a.down = 512*iq_row(t_gu);
    const int n = a.n_jobs*4;
    switch (t_gu) {
        case IQ_1S:   iq1_rows<IQ_1S>  <<<n, 256, 0, stream>>>(a); break;
        case IQ_2XXS: iq1_rows<IQ_2XXS><<<n, 256, 0, stream>>>(a); break;
        case IQ_2XS:  iq1_rows<IQ_2XS> <<<n, 256, 0, stream>>>(a); break;
        case IQ_2S:   iq1_rows<IQ_2S>  <<<n, 256, 0, stream>>>(a); break;
        case IQ_3XXS: iq1_rows<IQ_3XXS><<<n, 256, 0, stream>>>(a); break;
        case IQ_2K:   iq1_rows<IQ_2K>  <<<n, 256, 0, stream>>>(a); break;
        default: GGML_ABORT("low-bit experts: unknown type");
    }
    switch (t_d) {
        case IQ_1S:   iq1_cols<IQ_1S>  <<<IQ_NE/64, 512, 0, stream>>>(a); break;
        case IQ_2XXS: iq1_cols<IQ_2XXS><<<IQ_NE/64, 512, 0, stream>>>(a); break;
        case IQ_2XS:  iq1_cols<IQ_2XS> <<<IQ_NE/64, 512, 0, stream>>>(a); break;
        case IQ_2S:   iq1_cols<IQ_2S>  <<<IQ_NE/64, 512, 0, stream>>>(a); break;
        case IQ_3XXS: iq1_cols<IQ_3XXS><<<IQ_NE/64, 512, 0, stream>>>(a); break;
        case IQ_2K:   iq1_cols<IQ_2K>  <<<IQ_NE/64, 512, 0, stream>>>(a); break;
        default: GGML_ABORT("low-bit experts: unknown type");
    }
    CUDA_CHECK(cudaGetLastError());
}
