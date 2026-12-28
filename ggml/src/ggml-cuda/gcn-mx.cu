#include "gcn-mx.cuh"
#include "gcn-moe4-kernel.cuh"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "repack-gcn.cuh"

#define MX_XK (MX_NE/64) // steps of 64 values
#define MX_QK (MX_FF/64)

static constexpr size_t mx_group(const int64_t ne0) { return (size_t) (ne0/64)*2176 + (ne0 == MX_FF ? MX_PAD : 0); }
static constexpr size_t MX_SU = (MX_FF/64)*mx_group(MX_NE), MX_SD = (MX_NE/64)*mx_group(MX_FF);

bool ggml_cuda_mx_shape(const ggml_tensor * t) {
    return t->ne[3] == 1 && ((t->ne[0] == MX_NE && t->ne[1] == MX_FF) || (t->ne[0] == MX_FF && t->ne[1] == MX_NE));
}

size_t ggml_cuda_mx_nbytes(const int64_t ne0, const int64_t ne1) { return (size_t) (ne1/64)*mx_group(ne0); }

void ggml_cuda_mx_repack(const block_mxfp4 * src, uint8_t * dst, const int64_t ne0, const int64_t ne1) {
    const int64_t nb = ne0/32, ns = ne0/64;
    for (int64_t r = 0; r < ne1; r++) {
        uint8_t * g = dst + r/64*mx_group(ne0);
        for (int64_t b = 0; b < nb; b++) {
            const block_mxfp4 & s = src[r*nb + b];
            uint8_t * d = g + b/2*2048 + (b & 1)*1024 + r%64*16;
            for (int k = 0; k < 16; k++) { // no negative zero, its two's complement would carry into the next value
                const uint8_t lo = s.qs[k] & 15, hi = s.qs[k] >> 4;
                d[k] = (lo == 8 ? 0 : lo) | (hi == 8 ? 0 : hi) << 4;
            }
            g[ns*2048 + b/8*512 + r%64*8 + b%8] = s.e > 1 ? s.e - 1 : 0; // the values are doubled
        }
    }
}

// quantize the activations and copy them to the places of their experts
static __global__ void __launch_bounds__(256) mx_scatter(const ggml_cuda_moe4_args a) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const int t = blockIdx.x, lane = threadIdx.x & 63, step = blockIdx.y*4 + __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    uint32_t dd;
    const uint32_t w = moe_quant64(a.x[t*a.s1 + step*64 + lane], dd);
    auto line = [&](const int i) MOE_INL {
        const uint32_t * l = a.loc + (size_t) (t*a.n_used + i)*2;
        const uint32_t   r = l[1];
        return (size_t) l[0]*MX_XK + step*(r >> 8) + (r & 255);
    };
    for (int i = lane & 3; i < a.n_used; i += 4) {
        *(uint32_t *) (a.xc + line(i)*64 + (lane & ~3)) = w;
    }
    if (lane < a.n_used) {
        *(uint2 *) (a.xs + line(lane)*8) = make_uint2(dd, 0);
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif
}

#if defined(GGML_USE_HIP) && defined(GCN)
// four codes, one per byte, of sign and three bits -> twice their values
static __device__ __forceinline__ int mx_decode(const uint32_t code, const uint32_t sign) {
    const uint32_t m = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, code);
    const uint32_t s = __builtin_amdgcn_perm(0u, 0x0000FF00u, sign);
    return (int) ((m ^ s) + sign);
}
#endif

// A wave runs 64 weight rows, one per lane, against the tokens of a tile, up: four such groups of rows one after another
template <bool DOWN>
static __global__ void __attribute__((amdgpu_num_vgpr(128))) __launch_bounds__(128) mx_gemm(const ggml_cuda_moe4_args, const float) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const auto ka = (const __attribute__((address_space(4))) ggml_cuda_moe4_args *) __builtin_amdgcn_kernarg_segment_ptr();
#define MX_ARG(f) (*(const volatile __attribute__((address_space(4))) decltype(ggml_cuda_moe4_args::f) *) &ka->f) // SGPRs are scarce in the inner loop
    constexpr int KS = DOWN ? MX_QK : MX_XK, NR = DOWN ? 1 : 4, NG = (DOWN ? MX_NE : MX_FF)/64/NR/2;
    constexpr size_t GB = mx_group(DOWN ? MX_FF : MX_NE);

    const uint32_t p = blockIdx.x/NG, part = blockIdx.x%NG;
    if (p >= moe_sload<uint32_t>((moe_sptr) (uintptr_t) MX_ARG(n_tiles))) {
        return;
    }
    const moe_i4   tile  = moe_sload<moe_i4>((moe_sptr) (uintptr_t) (MX_ARG(tiles) + p));
    const uint32_t first = tile.y;
    const int      cnt   = tile.z, even = (cnt + 1) & ~1, n_pairs = even >> 1;
    const int      lane  = threadIdx.x & 63, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const uint32_t g0    = (part*2 + wave)*NR;
    const moe_gptr w0    = (moe_gptr) ((DOWN ? MX_ARG(wd) : MX_ARG(wu)) + tile.x*(DOWN ? MX_SD : MX_SU) + g0*GB);
    const moe_sptr xb    = (moe_sptr) (uintptr_t) ((DOWN ? MX_ARG(qc) : MX_ARG(xc)) + (size_t) (uint32_t) tile.w*(KS*64));
    const moe_sptr db    = (moe_sptr) (uintptr_t) ((DOWN ? MX_ARG(qs) : MX_ARG(xs)) + (size_t) (uint32_t) tile.w*(KS*8));
    const uint32_t v16 = lane*16, v8 = lane*8;

    moe_i4 n0, n1;
    moe_i2 ne = {}, e = {};
    auto load = [&](const int s) MOE_INL {
        const moe_gptr g = w0 + (size_t) (s/KS)*GB;
        const int      k = s%KS;
        n0 = moe_gload<moe_i4>(g + (size_t) (k*2048) + v16);
        n1 = moe_gload<moe_i4>(g + (size_t) (k*2048 + 1024) + v16);
        if (k%4 == 0) {
            ne = moe_gload<moe_i2>(g + (size_t) (KS*2048 + k/4*512) + v8);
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
#pragma unroll 1
    for (int s = 0; s < KS*NR; s++) {
        moe4_weights k;
        const moe_i4 a0 = n0, a1 = n1;
        if (s%4 == 0) { // KS is a multiple of 4
            e = ne;
        }
        if (s + 1 < KS*NR) {
            load(s + 1);
        }
        const uint32_t M = 0x07070707u, S = 0x01010101u;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint32_t u0 = a0[j], u1 = a1[j];
            k.w[0][j] = mx_decode(u0 & M, (u0 >> 3) & S);
            k.w[1][j] = mx_decode((u0 >> 4) & M, (u0 >> 7) & S);
            k.w[2][j] = mx_decode(u1 & M, (u1 >> 3) & S);
            k.w[3][j] = mx_decode((u1 >> 4) & M, (u1 >> 7) & S);
        }
        const uint32_t ew = s & 2 ? e.y : e.x, sh = (s & 1)*16;
        k.d[0] = __uint_as_float(__builtin_amdgcn_ubfe(ew, sh, 8) << 23);
        k.d[1] = __uint_as_float(__builtin_amdgcn_ubfe(ew, sh + 8, 8) << 23);
        st.template step<false>(acc, k, n_pairs, s%KS == KS - 1, xb, db);

        if (s%KS == KS - 1) {
            const uint32_t g = g0 + s/KS;
            if constexpr (DOWN) {
                moe_sptr ob = (moe_sptr) (uintptr_t) (MX_ARG(order) + first);
                const uint32_t vr = lane*4;
                auto flush = [&](auto J) MOE_INL {
                    constexpr int j = decltype(J)::value;
                    MOE_OPAQUE(ob);
                    char * o = (char *) MX_ARG(out) + (size_t) moe_sload<uint32_t>(ob + 4*j)*(MX_NE*4) + g*256;
                    *(float *) (o + vr) = acc[j];
                };
                moe_for<0, M4_TN>(cnt, flush);
            } else {
                const float  lim = *(const volatile __attribute__((address_space(4))) float *) ((moe_sptr) ka + sizeof(ggml_cuda_moe4_args));
                const float  inv = 1.0f/lim;
                const size_t l0  = (size_t) (uint32_t) tile.w*MX_QK + g*even;
                char * o = MX_ARG(qc) + l0*64, * od = MX_ARG(qs) + l0*8;
                auto finish = [&](auto J) MOE_INL {
                    constexpr int j = decltype(J)::value;
                    const float v = fmaxf(tanhf(acc[j]*inv)*lim, 0.0f);
                    uint32_t dd;
                    const uint32_t q = moe_quant64(v*v, dd);
                    if ((lane & 3) == 0) {
                        *(uint32_t *) (o + j*64 + lane) = q;
                    }
                    if (lane == 0) {
                        *(uint2 *) (od + j*8) = make_uint2(dd, 0);
                    }
                };
                moe_for<0, M4_TN>(cnt, finish);
            }
#pragma unroll
            for (int j = 0; j < M4_TN; j++) {
                acc[j] = 0.0f;
            }
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

size_t ggml_cuda_mx_scratch(const int64_t n) {
    const int64_t nt = moe4_max_tiles(n), ns = n + nt + 8; // the streams read a few lines past the last tile
    return (size_t) ns*(MX_XK + MX_QK)*72 + 4*256 + GGML_PAD(nt*sizeof(moe4_tile), 256) + GGML_PAD(n*sizeof(uint32_t), 256) + GGML_PAD(n*2*sizeof(uint32_t), 256);
}

static ggml_cuda_moe4_args mx_place(ggml_cuda_moe4_args a, void * scratch) {
    const int64_t n = (int64_t) a.T*a.n_used, nt = moe4_max_tiles(n), ns = n + nt + 8;
    char * p = (char *) scratch;
    auto place = [&](const size_t size) { char * r = p; p += GGML_PAD(size, 256); return r; };
    a.n_tiles = (uint32_t *)  place(4);
    a.tiles   = (moe4_tile *) place(nt*sizeof(moe4_tile));
    a.order   = (uint32_t *)  place(n*sizeof(uint32_t));
    a.loc     = (uint32_t *)  place(n*2*sizeof(uint32_t));
    a.xc      = place((size_t) ns*MX_XK*64);
    a.qc      = place((size_t) ns*MX_QK*64);
    a.xs      = place((size_t) ns*MX_XK*8);
    a.qs      = p;
    return a;
}

static void mx_ffn(const ggml_cuda_moe4_args & args, void * scratch, const float limit, cudaStream_t stream) {
    const ggml_cuda_moe4_args a = mx_place(args, scratch);
    const int64_t n = (int64_t) a.T*a.n_used, nt = std::min(n, moe4_max_tiles(n));
    moe4_route<<<1, M4_NEXP, 0, stream>>>(a);
    mx_scatter<<<dim3(a.T, MX_XK/4), 256, 0, stream>>>(a);
    mx_gemm<false><<<nt*(MX_FF/512), 128, 0, stream>>>(a, limit);
    mx_gemm<true><<<nt*(MX_NE/128), 128, 0, stream>>>(a, limit);
    CUDA_CHECK(cudaGetLastError());
}

#ifndef MX_BENCH
// MUL_MAT_ID (up) -> SCALE, TANH, SCALE, RELU, SQR -> MUL_MAT_ID (down)
int ggml_cuda_try_mx_ffn(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
#if defined(GGML_USE_HIP)
    const ggml_tensor * up = cgraph->nodes[i], * w = up->src[0];
    if (w->type != GGML_TYPE_MXFP4 || w->buffer == nullptr || !ggml_backend_buft_is_cuda_repack(w->buffer->buft)) {
        return 0;
    }
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SQR, GGML_OP_MUL_MAT_ID };
    const int out = i + 6;
    // other kernels do not know this layout, so there is no way back
    GGML_ASSERT(w->ne[0] == MX_NE && w->ne[2] == MX_NEXP && i + 6 < cgraph->n_nodes && ggml_can_fuse_subgraph(cgraph, i, 7, ops, &out, 1));
    const ggml_tensor * const * t = cgraph->nodes + i;
    const ggml_tensor * down = t[6], * x = up->src[1], * ids = up->src[2];
    for (int k = 1; k < 6; k++) {
        GGML_ASSERT(t[k]->src[0] == t[k - 1]);
    }
    const float limit = ggml_get_op_params_f32(t[3], 0);
    GGML_ASSERT(down->src[1] == t[5] && down->src[2] == ids && up->src[3] == nullptr && down->src[3] == nullptr);
    GGML_ASSERT(ggml_get_unary_op(t[2]) == GGML_UNARY_OP_TANH && ggml_get_unary_op(t[4]) == GGML_UNARY_OP_RELU);
    GGML_ASSERT(limit > 0.0f && ggml_get_op_params_f32(t[1], 1) == 0.0f && ggml_get_op_params_f32(t[3], 1) == 0.0f && fabsf(limit*ggml_get_op_params_f32(t[1], 0) - 1.0f) < 1e-5f);
    const int64_t T = ids->ne[1], U = ids->ne[0];
    GGML_ASSERT(down->src[0]->type == GGML_TYPE_MXFP4 && down->src[0]->ne[0] == MX_FF && down->src[0]->ne[2] == MX_NEXP && ggml_backend_buft_is_cuda_repack(down->src[0]->buffer->buft));
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[1] == 1 && x->ne[2] == T && x->ne[3] == 1 && x->nb[0] == sizeof(float));
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t) && U <= 64 && T*U <= (1 << 20) && down->type == GGML_TYPE_F32 && ggml_is_contiguous(down));
    ggml_cuda_moe4_args a = {};
    a.x      = (const float *) x->data;
    a.s1     = x->nb[2]/sizeof(float);
    a.ids    = (const int32_t *) ids->data;
    a.si1    = ids->nb[1]/sizeof(int32_t);
    a.n_used = U;
    a.T      = T;
    a.wu     = (const uint8_t *) w->data;
    a.wd     = (const uint8_t *) down->src[0]->data;
    a.out    = (float *) down->data; // may lie over x or ids: both are read before the first write
    ggml_cuda_pool_alloc<char> scratch(ctx.pool());
    char * p = scratch.alloc(ggml_cuda_mx_scratch(T*U) + 256);
    mx_ffn(a, (void *) GGML_PAD((uintptr_t) p, 256), limit, ctx.stream());
    return 7;
#else
    GGML_UNUSED(ctx); GGML_UNUSED(cgraph); GGML_UNUSED(i);
    return 0;
#endif
}
#endif
