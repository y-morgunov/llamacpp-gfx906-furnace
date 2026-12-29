#include "gcn-tka.cuh"
#include "gcn-attn.cuh"
#include "gcn-q8.cuh"
#include "ggml-impl.h"

#include <algorithm>

#if defined(GGML_USE_HIP) && defined(GCN)
#define TK_U(x) ((uint32_t) __builtin_amdgcn_readfirstlane((int) (x)))
#define TK_L(x, l) ((uint32_t) __builtin_amdgcn_readlane((int) (x), l))
typedef const __attribute__((address_space(4))) ggml_cuda_tk_args * tk_kargs;
#define TK_ARG(f) (*(const volatile __attribute__((address_space(4))) decltype(ggml_cuda_tk_args::f) *) &ka->f)
#define TK_KARGS const tk_kargs ka = (tk_kargs) __builtin_amdgcn_kernarg_segment_ptr()
#define TK_NONE 0x007fffffu // of a cell that is not visible, -inf

static __device__ __forceinline__ float tk_dot2(const uint32_t a, const int b, float c) {
    asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(c) : "v"(a), "s"(b));
    return c;
}
static __device__ __forceinline__ float tk_dot2_first(const uint32_t a, const int b) {
    float c;
    asm("v_dot2_f32_f16 %0, %1, %2, 0" : "=v"(c) : "v"(a), "s"(b));
    return c;
}
static __device__ __forceinline__ int tk_half2(const float a, const float b) {
    uint32_t x, y, r;
    asm("v_cvt_f16_f32 %0, %1" : "=v"(x) : "v"(a));
    asm("v_cvt_f16_f32 %0, %1" : "=v"(y) : "v"(b));
    asm("v_pack_b32_f16 %0, %1, %2" : "=v"(r) : "v"(x), "v"(y));
    return r;
}
static __device__ __forceinline__ uint32_t tk_mbcnt(const uint64_t m) { // lanes of m below this one
    return __builtin_amdgcn_mbcnt_hi((uint32_t) (m >> 32), __builtin_amdgcn_mbcnt_lo((uint32_t) m, 0));
}
static __device__ __forceinline__ uint32_t tk_sum(uint32_t x) { // over the lanes of a wave
#pragma unroll
    for (int o = 1; o < 64; o <<= 1) {
        x += ggml_cuda_shfl_xor(x, o, 64);
    }
    return TK_U(x);
}
static __device__ __forceinline__ uint32_t tk_key(const uint32_t x) { // floats in the order of integers
    return (int) x < 0 ? ~x : x | 0x80000000u;
}
#endif // defined(GGML_USE_HIP) && defined(GCN)

// Queries as fp16 times the size of their weights, a wave per query. Only the order of the scores of a query matters
static __global__ void __launch_bounds__(256) tk_query(const ggml_cuda_tk_args) {
#if defined(GGML_USE_HIP) && defined(GCN)
    TK_KARGS;
    const uint32_t lane = threadIdx.x & 63, q = TK_U(blockIdx.x*4 + (threadIdx.x >> 6));
    if (q >= (uint32_t) TK_ARG(T)) {
        return;
    }
    const moe_gptr in = (moe_gptr) TK_ARG(q) + (size_t) (q*2048) + lane*32;
    const moe_i4   a[2] = { moe_gload<moe_i4>(in), moe_gload<moe_i4>(in + 16) };
    const moe_i4   ws = moe_sload<moe_i4>((moe_sptr) (uintptr_t) TK_ARG(w) + (size_t) (q*16));
    const float    w = fabsf(__int_as_float(lane < 32 ? (lane < 16 ? ws.x : ws.y) : (lane < 48 ? ws.z : ws.w)));
    float x[8], m = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        x[i] = __int_as_float(a[i >> 2][i & 3])*w;
        m = fmaxf(m, fabsf(x[i]));
    }
#pragma unroll
    for (int o = 1; o < 64; o <<= 1) {
        m = fmaxf(m, ggml_cuda_shfl_xor(m, o, 64));
    }
    const float c = m > 0.0f ? 8.0f/m : 0.0f;
    __attribute__((address_space(1))) char * out = (__attribute__((address_space(1))) char *) TK_ARG(qf) + (size_t) (q*TK_Q);
    *(__attribute__((address_space(1))) moe_i4 *) (out + lane*16) = (moe_i4) { tk_half2(x[0]*c, x[1]*c), tk_half2(x[2]*c, x[3]*c), tk_half2(x[4]*c, x[5]*c), tk_half2(x[6]*c, x[7]*c) };
    const char * const seen = TK_ARG(seen);
    const uint32_t n = seen != nullptr ? moe_sload<uint32_t>((moe_sptr) (uintptr_t) seen + (size_t) (q*4)) : TK_ARG(n_kv);
    const uint32_t s = (uint32_t) ws.x >> 31 | (uint32_t) ws.y >> 31 << 1 | (uint32_t) ws.z >> 31 << 2 | (uint32_t) ws.w >> 31 << 3 | n << 4;
    if (lane == 0) {
        *(__attribute__((address_space(1))) uint32_t *) (out + 1024) = s;
    }
#else
    NO_DEVICE_CODE;
#endif
}

// Scores of 64 cells per wave, -inf for those that are not visible. As qs_scores: the pairs of a tile of 256 cells and a query are cut
// into TK_GROUPS equal parts, and the waves of a workgroup read the same queries, each starts with another head
#define TK_GROUPS 180
template<bool MASK> static __global__ void __attribute__((amdgpu_num_vgpr(84))) __launch_bounds__(256) tk_scores(const ggml_cuda_tk_args) {
#if defined(GGML_USE_HIP) && defined(GCN)
    TK_KARGS;
    const uint32_t lane = threadIdx.x & 63, wave = TK_U(threadIdx.x >> 6), j = blockIdx.x;
    const uint32_t T = TK_ARG(T), n = TK_ARG(n_kv), total = (n >> 8)*T, end = (uint32_t) ((uint64_t) total*(j + 1)/TK_GROUPS), first = wave*256;
    const size_t   sm = TK_ARG(sm);
    uint32_t at = (uint32_t) ((uint64_t) total*j/TK_GROUPS);
#pragma unroll 1
    while (at < end) {
        const uint32_t tile = at/T, q0 = at - tile*T, nq = min(T - q0, end - at), i = tile*256 + wave*64 + lane;
        at += nq;
        uint32_t k[64];
        {
            const moe_gptr kb = (moe_gptr) TK_ARG(k) + (size_t) ((tile*4 + wave)*64*256) + lane*256;
#pragma unroll
            for (int b = 0; b < 16; b++) {
                const moe_i4 r = moe_gload<moe_i4>(kb + b*16);
                k[b*4] = r.x; k[b*4 + 1] = r.y; k[b*4 + 2] = r.z; k[b*4 + 3] = r.w;
            }
        }
        uint32_t so = i*4, mo = i*2;
        asm volatile("" : "+v"(so), "+v"(mo));
        __attribute__((address_space(1))) char * sb = (__attribute__((address_space(1))) char *) TK_ARG(score) + (size_t) q0*(n*4);
        moe_gptr mb  = (moe_gptr) TK_ARG(mask) + q0*sm;
        uint32_t see = MASK ? moe_gload<uint16_t>(mb + mo) : 0;
        moe_sptr xp  = (moe_sptr) (uintptr_t) TK_ARG(qf) + (size_t) (q0*TK_Q);
        uint32_t off = first;
        moe_i16  x0  = moe_sload_now<moe_i16>(xp + off), x1 = moe_sload_now<moe_i16>(xp + off + 64);
        uint32_t t   = moe_sload_now<uint32_t>(xp + 1024);
#pragma unroll 1
        for (uint32_t c = 0; c < nq; c++) {
            float s = 0.0f;
            uint32_t tn;
#pragma unroll
            for (int h = 0; h < 4; h++) {
                float a;
#pragma unroll
                for (int g = 0; g < 2; g++) {
                    asm volatile("" : "+s"(xp), "+s"(off) : "s"(x0), "s"(x1), "s"(t));
                    off = (off + 128) & 1023;
                    if (h == 3 && g == 1) {
                        xp += (size_t) TK_Q;
                    }
                    const moe_i16 y0 = moe_sload_now<moe_i16>(xp + off), y1 = moe_sload_now<moe_i16>(xp + off + 64);
                    if (h == 3 && g == 1) {
                        tn = moe_sload_now<uint32_t>(xp + 1024);
                    }
                    __builtin_amdgcn_sched_barrier(0); // or the loads sink below the products
#pragma unroll
                    for (int d = 0; d < 32; d++) {
                        const int x = d < 16 ? x0[d & 15] : x1[d & 15];
                        a = g == 0 && d == 0 ? tk_dot2_first(k[0], x) : tk_dot2(k[g*32 + d], x, a);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    x0 = y0;
                    x1 = y1;
                }
                // heads in turn from that of the wave
                const uint32_t hh = (wave + h) & 3;
                const int sg = 0x3f800000 | (t >> hh) << 31;
                s = fmaf(fmaxf(a, 0.0f), __int_as_float(sg), s);
            }
            *(__attribute__((address_space(1))) float *) (sb + so) = (MASK ? (see & 0x7FFFu) == 0 : i < t >> 4) ? s : -INFINITY;
            sb += (size_t) (n*4);
            if (MASK) {
                mb += c + 1 < nq ? sm : 0;
                see = moe_gload<uint16_t>(mb + mo);
            }
            t = tn;
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

// The best n_top visible cells of a query as bits, a wave per query. A sample of the scores gives two bounds around the threshold,
// those between them are listed and the threshold is found among them
static __global__ void __attribute__((amdgpu_num_vgpr(84))) __launch_bounds__(64) tk_select(const ggml_cuda_tk_args) {
#if defined(GGML_USE_HIP) && defined(GCN)
    TK_KARGS;
    constexpr int R = TK_LIST/64;
    const uint32_t lane = threadIdx.x, t = blockIdx.x, n = TK_ARG(n_kv), top = TK_ARG(n_top), nr = n >> 6, st = (n + TK_LIST - 1)/TK_LIST;
    const moe_gptr sb = (moe_gptr) TK_ARG(score) + (size_t) t*n*4;
    __attribute__((address_space(1))) uint64_t * out = (__attribute__((address_space(1))) uint64_t *) TK_ARG(bits) + (size_t) t*nr;

    uint32_t v[R];
#pragma unroll
    for (int r = 0; r < R; r++) { // a sample at random places: equal steps hit one memory channel
        const uint32_t i = r*64 + lane, p = st == 1 ? i : i*st + __umulhi(i*0x9E3779B1u, st);
        v[r] = moe_gload<uint32_t>(sb + min(p, n - 1)*4);
        if (p >= n) {
            v[r] = 0xff800000u;
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        v[r] = tk_key(v[r]);
    }
    auto count = [&](const uint32_t x) MOE_INL {
        uint32_t c = 0;
#pragma unroll
        for (int r = 0; r < R; r++) {
            c += v[r] >= x;
        }
        return tk_sum(c);
    };
    // the largest bound that k or more values reach, there are k above TK_NONE; c: how many do
    auto kth = [&](const uint32_t k, uint32_t & c) MOE_INL {
        uint32_t lo = TK_NONE + 1, hi = ~0u;
        c = ~0u;
#pragma unroll 1
        while (hi - lo > 1 && c != k) {
            const uint32_t mid = lo + (hi - lo)/2, m = count(mid);
            if (m >= k) {
                lo = mid;
                c  = m;
            } else {
                hi = mid;
            }
        }
        if (c == ~0u) {
            c = count(lo);
        }
        return lo;
    };
    // f(row, key) for all scores, eight rows ahead
    auto each = [&](auto f) MOE_INL {
        uint32_t a[8];
        auto load = [&](const uint32_t r) MOE_INL {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                a[i] = moe_gload<uint32_t>(sb + (size_t) (min(r + i, nr - 1)*256) + lane*4);
            }
        };
        load(0);
#pragma unroll 1
        for (uint32_t r = 0; r < nr; r += 8) {
            uint32_t b[8];
#pragma unroll
            for (int i = 0; i < 8; i++) {
                b[i] = a[i];
            }
            load(r + 8);
#pragma unroll
            for (int i = 0; i < 8; i++) {
                f(r + i, r + i < nr ? tk_key(b[i]) : TK_NONE);
            }
        }
    };

    uint32_t th = TK_NONE, take = 0, c; // cells above th are taken and the first of those equal to it
    const uint32_t sv = count(TK_NONE + 1);
    if (st == 1) {
        if (sv > top) {
            th   = kth(top, c);
            take = c == top ? ~0u : top - count(th + 1);
        }
    } else {
        const float    m = (float) top/st, d = 5.0f*sqrtf(m);
        const uint32_t r0 = (uint32_t) (m + d + 2.0f), r1 = (uint32_t) max(m - d - 1.0f, 0.0f);
        const uint32_t lo = sv > r0 ? kth(r0, c) : TK_NONE + 1, hi = r1 > 0 && sv > r1 ? kth(r1, c) : ~0u;
        __attribute__((address_space(1))) uint32_t * list = (__attribute__((address_space(1))) uint32_t *) TK_ARG(list) + (size_t) (t*TK_LIST);
        uint32_t nv = 0, nh = 0, nl = 0;
        each([&](const uint32_t, const uint32_t x) MOE_INL {
            nv += __builtin_popcountll(__builtin_amdgcn_ballot_w64(x > TK_NONE));
            nh += __builtin_popcountll(__builtin_amdgcn_ballot_w64(x >= hi));
            const uint64_t l = __builtin_amdgcn_ballot_w64(x >= lo && x < hi);
            if (l != 0 && nl + 64 <= TK_LIST) {
                if (x >= lo && x < hi) {
                    list[nl + tk_mbcnt(l)] = x;
                }
            }
            nl += __builtin_popcountll(l);
        });
        if (nv > top) {
            if (nh < top && nh + nl >= top && nl + 64 <= TK_LIST) {
                __scoped_atomic_thread_fence(__ATOMIC_SEQ_CST, __MEMORY_SCOPE_WRKGRP);
#pragma unroll
                for (int r = 0; r < R; r++) {
                    const uint32_t i = r*64 + lane;
                    v[r] = i < nl ? moe_gload<uint32_t>((moe_gptr) list + i*4) : TK_NONE;
                }
                th   = kth(top - nh, c);
                take = nh + c == top ? ~0u : top - nh - count(th + 1);
            } else { // rare: as many passes over the memory as it takes
                uint32_t a = TK_NONE + 1, b = ~0u, na = nv;
#pragma unroll 1
                while (b - a > 1 && na != top) {
                    const uint32_t mid = a + (b - a)/2;
                    uint32_t m = 0;
                    each([&](const uint32_t, const uint32_t x) MOE_INL { m += __builtin_popcountll(__builtin_amdgcn_ballot_w64(x >= mid)); });
                    if (m >= top) {
                        a  = mid;
                        na = m;
                    } else {
                        b = mid;
                    }
                }
                uint32_t m = 0;
                each([&](const uint32_t, const uint32_t x) MOE_INL { m += __builtin_popcountll(__builtin_amdgcn_ballot_w64(x > a)); });
                th   = a;
                take = na == top ? ~0u : top - m;
            }
        }
    }
    uint32_t eq = 0;
    each([&](const uint32_t r, const uint32_t x) MOE_INL {
        uint64_t m = __builtin_amdgcn_ballot_w64(x > th);
        if (take != 0) {
            const uint64_t e = __builtin_amdgcn_ballot_w64(x == th);
            if (e != 0) {
                m  |= __builtin_amdgcn_ballot_w64(x == th && (take == ~0u || eq + tk_mbcnt(e) < take));
                eq += __builtin_popcountll(e);
            }
        }
        if (lane == 0 && r < nr) {
            out[r] = m;
        }
    });
#else
    NO_DEVICE_CODE;
#endif
}

#if defined(GGML_USE_HIP)
static size_t tk_plan(ggml_cuda_tk_args & a, char * mem) {
    size_t at = 0;
    auto place = [&](const size_t n) { char * p = mem + at; at += GGML_PAD(n, 256); return p; };
    a.qf   = place((size_t) (a.T + 1)*TK_Q);
    a.bits = (uint64_t *) place((size_t) a.T*a.n_kv/8);
    a.list = (uint32_t *) place((size_t) a.T*TK_LIST*4);
    return at;
}

static void tk_run(const ggml_cuda_tk_args & a, cudaStream_t stream) {
    tk_query<<<(a.T + 3)/4, 256, 0, stream>>>(a);
    if (a.mask != nullptr) {
        tk_scores<true><<<TK_GROUPS, 256, 0, stream>>>(a);
    } else {
        tk_scores<false><<<TK_GROUPS, 256, 0, stream>>>(a);
    }
    tk_select<<<a.T, 64, 0, stream>>>(a);
}

#ifndef TK_BENCH
// q: F32 [256] with the strides of a, y: [4096, T]
static void tka_run(ggml_backend_cuda_context & ctx, ggml_cuda_tk_args & s, ggml_cuda_fa_args & a, float * y) {
    const int64_t T = s.T;
    const char * q = a.q;
    a.n_kv = s.n_kv;
    a.T    = (int32_t) std::min<int64_t>(T, TK_T);
    // the attention begins when the list of the choice is done with, only the bits stay
    const size_t size_tk = tk_plan(s, nullptr), keep = (char *) s.list - (char *) nullptr;
    ggml_cuda_pool_alloc<char> mem(ctx.pool(), std::max(size_tk, keep + ggml_cuda_fa_plan_cells(a, nullptr)));
    tk_plan(s, mem.get());
    tk_run(s, ctx.stream());
    for (int64_t t0 = 0; t0 < T; t0 += TK_T) { // only the last kernel of a pass writes the result, and no later one reads what that may lie on
        a.T    = (int32_t) std::min<int64_t>(T - t0, TK_T);
        a.q    = q + t0*a.sqt;
        a.y    = y + t0*a.nh*256;
        a.pick = s.bits + t0*(s.n_kv/64);
        ggml_cuda_fa_plan_cells(a, mem.get() + keep);
        ggml_cuda_fa_run_cells(a, ctx.stream());
    }
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_tka_supported(const ggml_tensor * op) {
    const ggml_tensor * const * s = op->src;
    for (int i = 0; i < 7; i++) {
        if (s[i] == nullptr || s[i]->type != (i == 3 ? GGML_TYPE_I32 : i == 2 || i > 4 ? GGML_TYPE_F16 : GGML_TYPE_F32) || !ggml_is_contiguous(s[i])) {
            return false;
        }
    }
    const int64_t T = s[3]->ne[0], n_kv = ggml_nelements(s[2])/128;
    return ggml_cuda_info().devices[0].warp_size == 64 && T >= 2 && n_kv >= 2048 && n_kv <= (1 << 17) && n_kv % 256 == 0 && ggml_nelements(s[0]) == 512*T && ggml_nelements(s[1]) == 4*T &&
        s[2]->ne[0] == 128 && ggml_nelements(s[3]) == T && s[4]->ne[0] == 256 && ggml_nelements(s[4]) == 4096*T && s[5]->ne[0] == 256 && ggml_nelements(s[5]) == 256*n_kv &&
        s[6]->ne[0] == 256 && ggml_nelements(s[6]) == 256*n_kv && op->type == GGML_TYPE_F32 && ggml_nelements(op) == (4096 + n_kv)*T;
}

void ggml_cuda_tka(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_tensor ** in = dst->src;
    ggml_cuda_tk_args s = {};
    s.T     = (int32_t) in[3]->ne[0];
    s.n_kv  = (int32_t) (ggml_nelements(in[2])/128);
    s.n_top = 2048;
    s.q     = (const char *) in[0]->data;
    s.w     = (const char *) in[1]->data;
    s.k     = (const char *) in[2]->data;
    s.seen  = (const char *) in[3]->data;
    s.score = (float *) dst->data + (size_t) s.T*4096;
    ggml_cuda_fa_args a = {};
    a.nh    = 16;
    a.q     = (const char *) in[4]->data;
    a.sqh   = 256*4;
    a.sqt   = 16*a.sqh;
    a.k     = (const char *) in[5]->data;
    a.v     = (const char *) in[6]->data;
    memcpy(&a.scale, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(float));
    tka_run(ctx, s, a, (float *) dst->data);
}

int ggml_cuda_try_tka(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    static const bool disabled = getenv("GGML_CUDA_NO_TKA") != nullptr;
    const ggml_tensor * li = cgraph->nodes[i], * iq = li->src[0], * ik = li->src[1], * iw = li->src[2], * mask = li->src[3];
    const int64_t T = iq->ne[2], n_kv = ik->ne[2];
    if (disabled || ggml_cuda_info().devices[ctx.device].warp_size != 64 || T < 2 || n_kv > (1 << 17) || n_kv % 256 != 0 ||
            iq->ne[0] != 128 || iq->ne[1] != 4 || iq->ne[3] != 1 || iq->type != GGML_TYPE_F32 || !ggml_is_contiguous(iq) ||
            ik->type != GGML_TYPE_F16 || ik->nb[2] != 256 || ik->ne[1] != 1 || iw->type != GGML_TYPE_F32 || !ggml_is_contiguous(iw) ||
            mask->type != GGML_TYPE_F16 || mask->ne[0] != n_kv || mask->ne[1] != T || mask->ne[2] != 1 || mask->ne[3] != 1 || !ggml_node_has_n_uses(cgraph, i, 1)) {
        return 0;
    }
    const ggml_tensor * top = nullptr, * sel = nullptr, * fa = nullptr;
    int n = 0;
    while (fa == nullptr) {
        if (i + ++n >= cgraph->n_nodes) {
            return 0;
        }
        const ggml_tensor * t = cgraph->nodes[i + n];
        switch (t->op) {
            case GGML_OP_VIEW:
            case GGML_OP_RESHAPE:
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
                if ((t->view_src == li || t->view_src == top || t->view_src == sel) &&
                        (ggml_node_get_use_count(cgraph, i + n) != 1 || (t->flags & GGML_TENSOR_FLAG_OUTPUT))) {
                    return 0;
                }
                break;
            case GGML_OP_TOP_K:
                if (top != nullptr || t->src[0] != li || t->ne[0] != 2048 || !ggml_node_has_n_uses(cgraph, i + n, 1)) {
                    return 0;
                }
                top = t;
                break;
            case GGML_OP_TOP_K_MASK:
                if (top == nullptr || sel != nullptr || (t->src[1] != top && t->src[1]->view_src != top) || t->src[0] != mask ||
                        t->src[2] || t->src[3] || t->src[4] || !ggml_node_has_n_uses(cgraph, i + n, 1)) {
                    return 0;
                }
                sel = t;
                break;
            case GGML_OP_FLASH_ATTN_EXT:
                if (sel == nullptr || t->src[3] == nullptr || (t->src[3] != sel && t->src[3]->view_src != sel)) {
                    return 0;
                }
                fa = t;
                break;
            default:
                return 0;
        }
    }
    const ggml_tensor * Q = fa->src[0], * K = fa->src[1], * V = fa->src[2];
    for (const ggml_tensor * t : { K, V }) {
        if (t->type != GGML_TYPE_F16 || t->ne[0] != 256 || t->ne[1] != n_kv || t->ne[2] != 1 || t->ne[3] != 1 || t->nb[1] != 512) {
            return 0;
        }
    }
    if (Q->type != GGML_TYPE_F32 || Q->ne[0] != 256 || Q->ne[1] != T || Q->ne[2] != 16 || Q->ne[3] != 1 || Q->nb[0] != 4 || Q->nb[1] % 16 != 0 || Q->nb[2] % 16 != 0 ||
            fa->src[4] != nullptr || fa->src[5] != nullptr || ggml_flash_attn_ext_has_indexed_bias(fa) || !ggml_is_contiguous(fa) ||
            ggml_get_op_params_f32(fa, 1) != 0.0f || ggml_get_op_params_f32(fa, 2) != 0.0f) {
        return 0;
    }

    ggml_cuda_tk_args s = {};
    s.q     = (const char *) iq->data;
    s.w     = (const char *) iw->data;
    s.k     = (const char *) ik->data;
    s.mask  = (const char *) mask->data;
    s.sm    = mask->nb[1];
    s.score = (float *) li->data;
    s.T     = (int32_t) T;
    s.n_kv  = (int32_t) n_kv;
    s.n_top = (int32_t) top->ne[0];
    ggml_cuda_fa_args a = {};
    a.q     = (const char *) Q->data;
    a.nh    = Q->ne[2];
    a.sqt   = Q->nb[1];
    a.sqh   = Q->nb[2];
    a.k     = (const char *) K->data;
    a.v     = (const char *) V->data;
    a.scale = ggml_get_op_params_f32(fa, 0);
    tka_run(ctx, s, a, (float *) fa->data);
    return n;
}
#endif
#endif
