#include "gcn-qsa.cuh"
#include "gcn-attn.cuh"
#include "gcn-q8.cuh"
#include "ggml-impl.h"

#include <algorithm>

#if defined(GGML_USE_HIP) && defined(GCN)
#define QS_U(x) ((uint32_t) __builtin_amdgcn_readfirstlane((int) (x)))
#define QS_L(x, l) ((uint32_t) __builtin_amdgcn_readlane((int) (x), l))
typedef const __attribute__((address_space(4))) ggml_cuda_qs_args * qs_kargs;
#define QS_ARG(f) (*(const volatile __attribute__((address_space(4))) decltype(ggml_cuda_qs_args::f) *) &ka->f)
#define QS_KARGS const qs_kargs ka = (qs_kargs) __builtin_amdgcn_kernarg_segment_ptr()

static __device__ __forceinline__ float qs_dot2(const uint32_t a, const int b, float c) {
    asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(c) : "v"(a), "s"(b));
    return c;
}
static __device__ __forceinline__ float qs_dot2_first(const uint32_t a, const int b) {
    float c;
    asm("v_dot2_f32_f16 %0, %1, %2, 0" : "=v"(c) : "v"(a), "s"(b));
    return c;
}
static __device__ __forceinline__ uint32_t qs_half2(const int a, const int b) { // two fp32 to a pair of fp16
    uint32_t x, y, r;
    asm("v_cvt_f16_f32 %0, %1" : "=v"(x) : "v"(a));
    asm("v_cvt_f16_f32 %0, %1" : "=v"(y) : "v"(b));
    asm("v_pack_b32_f16 %0, %1, %2" : "=v"(r) : "v"(x), "v"(y));
    return r;
}
static __device__ __forceinline__ uint32_t qs_mbcnt(const uint64_t m) { // lanes of m below this one
    return __builtin_amdgcn_mbcnt_hi((uint32_t) (m >> 32), __builtin_amdgcn_mbcnt_lo((uint32_t) m, 0));
}
static __device__ __forceinline__ uint32_t qs_sum(uint32_t x) { // over the lanes of a wave
#pragma unroll
    for (int o = 1; o < 64; o <<= 1) {
        x += ggml_cuda_shfl_xor(x, o, 64);
    }
    return QS_U(x);
}

// the keys of the pools p of the lanes
static __device__ __forceinline__ void qs_keys(const moe_gptr kb, uint32_t (&k)[64]) {
#pragma unroll
    for (int b = 0; b < 4; b++) {
        moe_i4 r[8];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            r[i] = moe_gload<moe_i4>(kb + (b*8 + i)*16);
        }
#pragma unroll
        for (int i = 0; i < 8; i++) {
            k[b*16 + i*2]     = qs_half2(r[i].x, r[i].y);
            k[b*16 + i*2 + 1] = qs_half2(r[i].z, r[i].w);
        }
        __builtin_amdgcn_sched_barrier(0);
    }
}
#endif // defined(GGML_USE_HIP) && defined(GCN)

// Queries as fp16, a wave per query
static __global__ void __launch_bounds__(256) qs_query(const ggml_cuda_qs_args) {
#if defined(GGML_USE_HIP) && defined(GCN)
    QS_KARGS;
    const uint32_t lane = threadIdx.x & 63, q = blockIdx.x*4 + (threadIdx.x >> 6);
    if (q >= (uint32_t) QS_ARG(T)) {
        return;
    }
    const moe_gptr in = (moe_gptr) QS_ARG(q) + (size_t) (q*2048 + lane*32);
    const moe_i4   a = moe_gload<moe_i4>(in), b = moe_gload<moe_i4>(in + 16);
    moe_i4 r;
    r.x = qs_half2(a.x, a.y); r.y = qs_half2(a.z, a.w); r.z = qs_half2(b.x, b.y); r.w = qs_half2(b.z, b.w);
    __attribute__((address_space(1))) char * out = (__attribute__((address_space(1))) char *) QS_ARG(qf) + (size_t) (q*QS_Q);
    *(__attribute__((address_space(1))) moe_i4 *) (out + lane*16) = r;
    if (lane == 0) {
        const moe_i2 v = moe_gload<moe_i2>((moe_gptr) QS_ARG(vis) + (size_t) (q*8));
        *(__attribute__((address_space(1))) moe_i4 *) (out + 1024) = (moe_i4) { 0, v.x, v.y, 0 };
    }
#else
    NO_DEVICE_CODE;
#endif
}

// Scores of 64 pools per wave. The pairs of a tile of 256 pools and a query are cut into ng equal parts, so that a workgroup
// changes the keys two or three times. Its waves read the same queries, each starts with another head: a load that misses the
// scalar cache is a hit for the other three
template <bool SMP>
static __global__ void __attribute__((amdgpu_num_vgpr(84))) __launch_bounds__(256) qs_scores(const ggml_cuda_qs_args) {
#if defined(GGML_USE_HIP) && defined(GCN)
    QS_KARGS;
    const uint32_t lane = threadIdx.x & 63, wave = QS_U(threadIdx.x >> 6), j = blockIdx.x;
    const uint32_t T = QS_ARG(T), np = QS_ARG(n_pool), n = SMP ? QS_ARG(n_smp) : np, ng = QS_GROUPS;
    const uint32_t total = ((n + 255) >> 8)*T, end = total*(j + 1)/ng, first = wave*256;
    uint32_t at = total*j/ng;
#pragma unroll 1
    while (at < end) {
        const uint32_t tile = at/T, q0 = at - tile*T, nq = min(T - q0, end - at);
        at += nq;
        const uint32_t i = tile*256 + wave*64 + lane, p = SMP ? i*QS_ARG(stride) + __umulhi(i*0x9E3779B1u, QS_ARG(stride)) : i; // a sample at random places: equal steps hit one memory channel
        uint32_t k[64];
        qs_keys((moe_gptr) QS_ARG(k) + (size_t) (min(p, np - 1)*512), k);

        uint32_t so = i*4;
        asm volatile("" : "+v"(so));
        const uint32_t rs = SMP ? n*4 : np*4, ls = QS_ARG(nw)*8;
        __attribute__((address_space(1))) char * sb = (__attribute__((address_space(1))) char *) QS_ARG(score) + (size_t) q0*rs;
        __attribute__((address_space(1))) char * lb = (__attribute__((address_space(1))) char *) QS_ARG(live) + ((size_t) q0*ls + (tile*4 + wave)*8);

        moe_sptr xp  = (moe_sptr) (uintptr_t) QS_ARG(qf) + (size_t) (q0*QS_Q);
        uint32_t off = first;
        moe_i16  x0  = moe_sload_now<moe_i16>(xp + off), x1 = moe_sload_now<moe_i16>(xp + off + 64);
        moe_i4   t   = moe_sload_now<moe_i4>(xp + 1024);
#pragma unroll 1
        for (uint32_t c = 0; c < nq; c++) {
            float s = 0.0f;
            moe_i4 tn;
#pragma unroll
            for (int h = 0; h < 4; h++) {
                float a;
#pragma unroll
                for (int g = 0; g < 2; g++) {
                    asm volatile("" : "+s"(xp), "+s"(off) : "s"(x0), "s"(x1), "s"(t));
                    off = (off + 128) & 1023;
                    if (h == 3 && g == 1) {
                        xp += (size_t) QS_Q;
                    }
                    const moe_i16 y0 = moe_sload_now<moe_i16>(xp + off), y1 = moe_sload_now<moe_i16>(xp + off + 64);
                    if (h == 3 && g == 1) {
                        tn = moe_sload_now<moe_i4>(xp + 1024);
                    }
                    __builtin_amdgcn_sched_barrier(0); // or the loads sink below the products
#pragma unroll
                    for (int d = 0; d < 32; d++) {
                        const int x = d < 16 ? x0[d & 15] : x1[d & 15];
                        a = g == 0 && d == 0 ? qs_dot2_first(k[0], x) : qs_dot2(k[g*32 + d], x, a);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    x0 = y0;
                    x1 = y1;
                }
                s = h == 0 ? fmaxf(a, 0.0f) : s + fmaxf(a, 0.0f);
            }
            const bool seen = p - (uint32_t) t.y < (uint32_t) t.z;
            if constexpr (SMP) {
                if (i < n) {
                    *(__attribute__((address_space(1))) float *) (sb + so) = seen ? s : -1.0f;
                }
            } else {
                const bool     keep = seen && s >= __int_as_float(t.x);
                const uint64_t m    = __builtin_amdgcn_ballot_w64(keep);
                if (keep) {
                    *(__attribute__((address_space(1))) float *) (sb + so) = s;
                }
                if (lane == 0) {
                    *(__attribute__((address_space(1))) uint64_t *) lb = m;
                }
                lb += (size_t) ls;
            }
            sb += (size_t) rs;
            t = tn;
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

// The threshold of a query from its scores in the sample, a wave per query
static __global__ void __attribute__((amdgpu_num_vgpr(84))) __launch_bounds__(256) qs_threshold(const ggml_cuda_qs_args) {
#if defined(GGML_USE_HIP) && defined(GCN)
    QS_KARGS;
    const uint32_t lane = threadIdx.x & 63, q = QS_U(blockIdx.x*4 + (threadIdx.x >> 6)), n = QS_ARG(n_smp), rank = QS_ARG(rank);
    if (q >= (uint32_t) QS_ARG(T)) {
        return;
    }
    const moe_gptr sb = (moe_gptr) QS_ARG(score) + (size_t) q*n*4;
    int s[QS_DIRECT/64]; // positive floats compare as integers
#pragma unroll
    for (int r = 0; r < QS_DIRECT/64; r++) {
        s[r] = r*64 + lane < n ? moe_gload<int>(sb + (r*64 + lane)*4) : -1;
    }
    int m = -1;
#pragma unroll
    for (int r = 0; r < QS_DIRECT/64; r++) {
        m = max(m, s[r]);
    }
#pragma unroll
    for (int o = 1; o < 64; o <<= 1) {
        m = max(m, ggml_cuda_shfl_xor(m, o, 64));
    }
    auto count = [&](const int t) MOE_INL {
        uint32_t c = 0;
#pragma unroll
        for (int r = 0; r < QS_DIRECT/64; r++) {
            c += s[r] >= t;
        }
        return qs_sum(c);
    };
    int hi = (int) QS_U(m) + 1, lo = max(hi - (8 << 23), 0); // down to 1/256 of the largest score
    if (count(lo) < rank) {
        lo = 0;
    }
#pragma unroll 1
    for (int i = 0; i < 15 && hi - lo > 1; i++) {
        const int mid = lo + (hi - lo)/2;
        if (count(mid) >= rank) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    if (lane == 0) {
        *(__attribute__((address_space(1))) int *) ((__attribute__((address_space(1))) char *) QS_ARG(qf) + (size_t) (q*QS_Q + 1024)) = lo;
    }
#else
    NO_DEVICE_CODE;
#endif
}

// The best n_top pools of a query, a wave per query. They replace its scores: what is written lies before what is still to be read
static __global__ void __attribute__((amdgpu_num_vgpr(128))) __launch_bounds__(64) qs_select(const ggml_cuda_qs_args) {
#if defined(GGML_USE_HIP) && defined(GCN)
    QS_KARGS;
    __shared__ uint32_t ids[QS_LIST];
    const uint32_t lane = threadIdx.x & 63, q = blockIdx.x, np = QS_ARG(n_pool), nw = QS_ARG(nw), n_top = QS_ARG(n_top);
    const moe_i2   v  = moe_sload<moe_i2>((moe_sptr) (uintptr_t) QS_ARG(vis) + (size_t) (q*8));
    const uint32_t v0 = v.x, nv = v.y, want = min(n_top, nv);
    const moe_gptr lb = (moe_gptr) QS_ARG(live) + (size_t) q*nw*8;
    const moe_gptr sb = (moe_gptr) QS_ARG(score) + (size_t) q*np*4;
    __attribute__((address_space(1))) int * out = (__attribute__((address_space(1))) int *) sb;
    const bool dense = QS_ARG(n_smp) == 0;

    // kept pools in ascending order: 32 of them per lane at a time
    uint32_t N = dense ? nv : 0;
    if (!dense) {
        const uint32_t nr = (nw*2 + 63) >> 6;
        uint32_t w = moe_gload<uint32_t>(lb + lane*4);
#pragma unroll 1
        for (uint32_t r = 0; r < nr; r++) {
            uint32_t b = r*64 + lane < nw*2 ? w : 0, id = (r*64 + lane)*32;
            if (r + 1 < nr) {
                w = moe_gload<uint32_t>(lb + (min((r + 1)*64 + lane, nw*2 - 1))*4);
            }
            const uint32_t c = __builtin_popcount(b);
            uint32_t at = moe_exscan(c) + N;
            N = QS_L(at + c, 63);
            if (N <= QS_LIST) {
#pragma unroll 1
                while (b) {
                    ids[at++] = id + __builtin_ctz(b);
                    b &= b - 1;
                }
            }
        }
    }
    const bool lost = N < want; // the threshold was too high
    if (dense || (!lost && N <= QS_LIST)) {
        const uint32_t rows = ((dense ? np : N) + 63) >> 6;
        int s[QS_DIRECT/64];
        auto block = [&](auto B) MOE_INL { // 16 rows
#pragma unroll
            for (int r = decltype(B)::value*16; r < decltype(B)::value*16 + 16; r++) {
                const uint32_t i = r*64 + lane;
                if (dense) {
                    s[r] = i - v0 < nv && i < np ? moe_gload<int>(sb + i*4) : -1;
                } else if (r < QS_LIST/64) {
                    s[r] = i < N ? moe_gload<int>(sb + ids[i & (QS_LIST - 1)]*4) : -1;
                } else {
                    s[r] = -1;
                }
            }
        };
        block(std::integral_constant<int, 0>{});
        if (rows > 16) {
            block(std::integral_constant<int, 1>{});
        }
        if (rows > 32) {
            block(std::integral_constant<int, 2>{});
            block(std::integral_constant<int, 3>{});
        }
        auto each = [&](auto f) MOE_INL { // f of the rows in use
#pragma unroll
            for (int r = 0; r < 16; r++) { f(r); }
            if (rows > 16) {
#pragma unroll
                for (int r = 16; r < 32; r++) { f(r); }
            }
            if (rows > 32) {
#pragma unroll
                for (int r = 32; r < 64; r++) { f(r); }
            }
        };
        int m = 0;
        each([&](const int r) MOE_INL { m = max(m, s[r]); });
#pragma unroll
        for (int o = 1; o < 64; o <<= 1) {
            m = max(m, ggml_cuda_shfl_xor(m, o, 64));
        }
        int hi = (int) QS_U(m) + 1, lo = 0; // the number of scores from hi on is below want, from lo on it is not
        uint32_t n_lo = N;
#pragma unroll 1
        while (n_lo != want && hi - lo > 1) {
            const int mid = lo == 0 && hi > (1 << 24) ? hi - (1 << 24) : lo + (hi - lo)/2; // a factor of four below the largest first
            uint32_t c = 0;
            each([&](const int r) MOE_INL { c += s[r] >= mid; });
            const uint32_t n = qs_sum(c);
            if (n >= want) {
                lo = mid;
                n_lo = n;
            } else {
                hi = mid;
            }
        }
        // of the scores equal to lo the first ones are taken
        uint32_t n_eq = 0;
        if (n_lo != want) {
            uint32_t c = 0;
            each([&](const int r) MOE_INL { c += s[r] == lo; });
            n_eq = qs_sum(c);
        }
        const uint32_t take = n_eq - (n_lo - want);
        uint32_t at = 0, eq = 0;
        auto emit = [&](const int r) MOE_INL {
            bool keep = s[r] >= lo;
            if (n_lo != want) {
                const uint64_t e = __builtin_amdgcn_ballot_w64(s[r] == lo);
                keep = s[r] > lo || (s[r] == lo && eq + qs_mbcnt(e) < take);
                eq += __builtin_popcountll(e);
            }
            const uint64_t k = __builtin_amdgcn_ballot_w64(keep);
            if (keep) {
                out[at + qs_mbcnt(k)] = dense ? r*64 + lane : ids[(r*64 + lane) & (QS_LIST - 1)];
            }
            at += __builtin_popcountll(k);
        };
        each(emit);
    } else {
        // Rare: all scores from memory, as many times as it takes. If pools got lost, all scores are computed first
        const uint32_t nr = (np + 63) >> 6;
        if (lost) {
            const moe_sptr x = (moe_sptr) (uintptr_t) QS_ARG(qf) + (size_t) (q*QS_Q);
#pragma unroll 1
            for (uint32_t r = 0; r < nr; r++) {
                const uint32_t p = r*64 + lane;
                uint32_t k[64];
                qs_keys((moe_gptr) QS_ARG(k) + (size_t) (min(p, np - 1)*512), k);
                float s = 0.0f;
#pragma unroll 1
                for (int h = 0; h < 4; h++) {
                    float a = 0.0f;
#pragma unroll
                    for (int g = 0; g < 4; g++) {
                        const moe_i16 y = moe_sload_now<moe_i16>(x + (size_t) (h*256 + g*64));
#pragma unroll
                        for (int d = 0; d < 16; d++) {
                            a = qs_dot2(k[g*16 + d], y[d], a);
                        }
                        __builtin_amdgcn_sched_barrier(0);
                    }
                    s += fmaxf(a, 0.0f);
                }
                if (p - v0 < nv && p < np) {
                    *(__attribute__((address_space(1))) float *) (sb + p*4) = s;
                }
            }
            __scoped_atomic_thread_fence(__ATOMIC_SEQ_CST, __MEMORY_SCOPE_WRKGRP);
        }
        auto row = [&](const uint32_t r) MOE_INL {
            const uint32_t p = r*64 + lane;
            const uint64_t l = lost ? ~0ull : moe_sload<uint64_t>((moe_sptr) (uintptr_t) lb + (size_t) (r*8));
            return p - v0 < nv && p < np && ((l >> lane) & 1) ? moe_gload<int>(sb + p*4) : -1;
        };
        int hi = 0x7f800001, lo = 0;
        uint32_t n_lo = lost ? nv : N;
#pragma unroll 1
        while (n_lo != want && hi - lo > 1) {
            const int mid = lo + (hi - lo)/2;
            uint32_t c = 0;
#pragma unroll 1
            for (uint32_t r = 0; r < nr; r++) {
                c += row(r) >= mid;
            }
            const uint32_t n = qs_sum(c);
            if (n >= want) {
                lo = mid;
                n_lo = n;
            } else {
                hi = mid;
            }
        }
        uint32_t n_gt = 0;
        if (n_lo != want) {
            uint32_t c = 0;
#pragma unroll 1
            for (uint32_t r = 0; r < nr; r++) {
                c += row(r) > lo;
            }
            n_gt = qs_sum(c);
        }
        uint32_t at = 0, eq = 0;
#pragma unroll 1
        for (uint32_t r = 0; r < nr && at < want; r++) {
            const int s = row(r);
            bool keep = s >= lo;
            if (n_lo != want) {
                const uint64_t e = __builtin_amdgcn_ballot_w64(s == lo);
                keep = s > lo || (s == lo && eq + qs_mbcnt(e) < want - n_gt);
                eq += __builtin_popcountll(e);
            }
            const uint64_t k = __builtin_amdgcn_ballot_w64(keep);
            if (keep) {
                out[at + qs_mbcnt(k)] = r*64 + lane;
            }
            at += __builtin_popcountll(k);
        }
    }
#pragma unroll 1
    for (uint32_t i = want + lane; i < n_top; i += 64) {
        out[i] = -1;
    }
#else
    NO_DEVICE_CODE;
#endif
}

#if defined(GGML_USE_HIP)
size_t ggml_cuda_qs_plan(ggml_cuda_qs_args & a, char * mem) {
    a.nw     = (a.n_pool + 255)/256*4; // whole tiles, a wave writes its word even when empty
    a.n_smp  = 0;
    a.stride = a.rank = 1;
    if (a.n_pool > QS_DIRECT) {
        a.stride = (a.n_pool + QS_DIRECT - 1)/QS_DIRECT;
        a.n_smp  = a.n_pool/a.stride;
        const float want = (float) a.n_top/a.stride; // six deviations above the mean, or pools get lost
        a.rank   = (int) (want + 6.0f*sqrtf(want) + 1.0f);
    }
    size_t at = 0;
    auto place = [&](const size_t n) { char * p = mem + at; at += GGML_PAD(n, 256); return p; };
    a.qf   = place((size_t) (a.T + 1)*QS_Q);
    a.live = (uint32_t *) place((size_t) a.T*a.nw*8);
    return at;
}

void ggml_cuda_qs_run(const ggml_cuda_qs_args & a, cudaStream_t stream) {
    const int nq = (a.T + 3)/4;
    qs_query<<<nq, 256, 0, stream>>>(a);
    if (a.n_smp) {
        qs_scores<true><<<QS_GROUPS, 256, 0, stream>>>(a);
        qs_threshold<<<nq, 256, 0, stream>>>(a);
    }
    qs_scores<false><<<QS_GROUPS, 256, 0, stream>>>(a);
    qs_select<<<a.T, 64, 0, stream>>>(a);
}

int ggml_cuda_try_qsa(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    static const bool disabled = getenv("GGML_CUDA_NO_QSA_BATCH") != nullptr;
    const ggml_tensor * li = cgraph->nodes[i], * iq = li->src[0], * ik = li->src[1], * iw = li->src[2], * vis = li->src[3];
    const int64_t T = iq->ne[2], n_pool = ik->ne[2];
    if (disabled || ggml_cuda_info().devices[ctx.device].warp_size != 64 || T < 2 || T > 512 || n_pool > (1 << 17) ||
            iq->ne[0] != 128 || iq->ne[1] != 4 || iq->ne[3] != 1 || ik->type != GGML_TYPE_F32 || vis->type != GGML_TYPE_I32 ||
            !ggml_is_contiguous(iq) || !ggml_is_contiguous(ik) || !ggml_is_contiguous(vis) || !ggml_node_has_n_uses(cgraph, i, 2) ||
            iw->op != GGML_OP_FILL || !(ggml_get_op_params_f32(iw, 0) > 0.0f)) { // equal weights do not change the order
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
                if (top != nullptr || t->src[0] != li || t->ne[0] > FA_TOP || !ggml_node_has_n_uses(cgraph, i + n, 1)) {
                    return 0;
                }
                top = t;
                break;
            case GGML_OP_TOP_K_MASK:
                if (top == nullptr || sel != nullptr || t->src[1] != top || t->src[2] != li || !ggml_node_has_n_uses(cgraph, i + n, 1)) {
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
    const ggml_tensor * keep = sel->src[0], * pidx = sel->src[3], * tail = sel->src[4];
    const ggml_tensor * Q = fa->src[0], * K = fa->src[1], * V = fa->src[2];
    if (keep->op != GGML_OP_FILL || ggml_get_op_params_f32(keep, 0) != 0.0f || pidx == nullptr || tail == nullptr ||
            pidx->type != GGML_TYPE_I32 || pidx->ne[0] != 4 || pidx->ne[1] != n_pool || !ggml_is_contiguous(pidx) ||
            tail->type != GGML_TYPE_I32 || tail->ne[0] != 3 || tail->ne[1] != T || !ggml_is_contiguous(tail)) {
        return 0;
    }
    for (const ggml_tensor * t : { K, V }) {
        if (t->type != GGML_TYPE_F16 || t->ne[0] != 256 || t->ne[1] != sel->ne[0] || t->ne[2] != 2 || t->ne[3] != 1 || t->nb[1] != 1024 || t->nb[2] != 512) {
            return 0;
        }
    }
    if (Q->type != GGML_TYPE_F32 || Q->ne[0] != 256 || Q->ne[1] != T || (Q->ne[2] != 16 && Q->ne[2] != 24) || Q->ne[3] != 1 || Q->nb[0] != 4 || Q->nb[1] % 16 != 0 || Q->nb[2] % 16 != 0 ||
            fa->src[4] != nullptr || fa->src[5] != nullptr || ggml_flash_attn_ext_has_indexed_bias(fa) || !ggml_is_contiguous(fa) ||
            ggml_get_op_params_f32(fa, 1) != 0.0f || ggml_get_op_params_f32(fa, 2) != 0.0f) {
        return 0;
    }

    ggml_cuda_qs_args s = {};
    s.q      = (const char *) iq->data;
    s.k      = (const char *) ik->data;
    s.vis    = (const int32_t *) vis->data;
    s.score  = (float *) li->data;
    s.T      = (int32_t) T;
    s.n_pool = (int32_t) n_pool;
    s.n_top  = (int32_t) top->ne[0];
    ggml_cuda_fa_args a = {};
    a.top   = (const int32_t *) li->data;
    a.st    = s.n_pool;
    a.n_top = s.n_top;
    a.n_kv  = (int32_t) sel->ne[0];
    a.pidx  = (const int32_t *) pidx->data;
    a.tail  = (const int32_t *) tail->data;
    a.T     = s.T;
    a.q     = (const char *) Q->data;
    a.nh    = Q->ne[2];
    a.sqt   = Q->nb[1];
    a.sqh   = Q->nb[2];
    a.k     = (const char *) K->data;
    a.v     = (const char *) V->data;
    a.y     = (float *) fa->data; // may lie on inputs of the nodes before: only the last kernel writes it, and that reads none of them
    a.scale = ggml_get_op_params_f32(fa, 0);
    const size_t size = std::max(ggml_cuda_fa_plan(a, s.n_pool, nullptr), ggml_cuda_qs_plan(s, nullptr));
    ggml_cuda_pool_alloc<char> mem(ctx.pool(), size);
    ggml_cuda_fa_plan(a, s.n_pool, mem.get());
    GGML_ASSERT(a.rec + ggml_cuda_qs_plan(s, a.rec) <= mem.get() + size); // the records come after the choice is made
    ggml_cuda_qs_run(s, ctx.stream());
    ggml_cuda_fa_run(a, ctx.stream());
    return n;
}
#endif
