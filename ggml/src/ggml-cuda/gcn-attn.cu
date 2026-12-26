#include "gcn-attn.cuh"
#include "gcn-q8.cuh"

#define FA_QS     32768 // bytes of the queries of a row
#define FA_REC    576   // record: weights of a query for half a pack, [head][32 keys] fp16, then the factors of the heads
#define FA_GROUPS 120   // two per CU
#define FA_NONE   -1e30f

#if defined(GGML_USE_HIP) && defined(GCN)
#define FA_U(x) ((uint32_t) __builtin_amdgcn_readfirstlane((int) (x)))
#define FA_L(x, l) __builtin_amdgcn_readlane((int) (x), l)
#define FA_LF(x, l) __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), l))
typedef const __attribute__((address_space(4))) ggml_cuda_fa_args * fa_kargs;
#define FA_ARG(f) (*(const volatile __attribute__((address_space(4))) decltype(ggml_cuda_fa_args::f) *) &ka->f)

// Eight registers over the lanes of a wave, the results are in lane 63. A register is read by DPP eight instructions after it was
// written; the nop is for a write right before the block
#define FA_DPP1(op, r, c, rows) op " %" #r ", %" #r ", %" #r " " c " row_mask:" rows " bank_mask:0xf\n"
#define FA_DPP8(op, c, rows) FA_DPP1(op, 0, c, rows) FA_DPP1(op, 1, c, rows) FA_DPP1(op, 2, c, rows) FA_DPP1(op, 3, c, rows) \
                             FA_DPP1(op, 4, c, rows) FA_DPP1(op, 5, c, rows) FA_DPP1(op, 6, c, rows) FA_DPP1(op, 7, c, rows)
#define FA_REDUCE(op, a) asm("s_nop 1\n" FA_DPP8(op, "quad_perm:[1,0,3,2]", "0xf") FA_DPP8(op, "quad_perm:[2,3,0,1]", "0xf") \
        FA_DPP8(op, "row_half_mirror", "0xf") FA_DPP8(op, "row_mirror", "0xf") FA_DPP8(op, "row_bcast:15", "0xa") FA_DPP8(op, "row_bcast:31", "0xc") \
        : "+v"(a[0]), "+v"(a[1]), "+v"(a[2]), "+v"(a[3]), "+v"(a[4]), "+v"(a[5]), "+v"(a[6]), "+v"(a[7]))

static __device__ __forceinline__ float fa_dot2(const uint32_t a, const int b, float c) {
    asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(c) : "v"(a), "s"(b));
    return c;
}
static __device__ __forceinline__ float fa_dot2_first(const uint32_t a, const int b) {
    float c;
    asm("v_dot2_f32_f16 %0, %1, %2, 0" : "=v"(c) : "v"(a), "s"(b));
    return c;
}
static __device__ __forceinline__ float fa_exp2(const float x) {
    float e;
    asm("v_exp_f32 %0, %1" : "=v"(e) : "v"(x));
    return e;
}
static __device__ __forceinline__ uint32_t fa_perm(const uint32_t hi, const uint32_t lo, const uint32_t sel) {
    uint32_t u;
    asm("v_perm_b32 %0, %1, %2, %3" : "=v"(u) : "v"(hi), "v"(lo), "v"(sel));
    return u;
}

// Four cells in, each spread over the lanes of a quad; a cell per lane out. The nop is for a VALU write right before the block
static __device__ __forceinline__ void fa_transpose(const moe_i4 (&r)[4], uint32_t (&k)[16]) {
#pragma unroll
    for (int j = 0; j < 4; j += 2) {
        uint32_t a0, b0, c0, d0, a1, b1, c1, d1, s0, t0, u0, v0, s1, t1, u1, v1;
#define FA_CND(o, x, y, p) "v_cndmask_b32_dpp %[" #o "], %[" #x "], %[" #y "], vcc quad_perm:" p " row_mask:0xf bank_mask:0xf\n"
#define FA_P1 "[1,0,3,2]"
#define FA_P2 "[2,3,0,1]"
        asm("s_nop 1\n"
            "s_mov_b32 vcc_lo, 0x55555555\ns_mov_b32 vcc_hi, vcc_lo\n"
            FA_CND(s0, w0, x0, FA_P1) FA_CND(u0, z0, y0, FA_P1) FA_CND(s1, w1, x1, FA_P1) FA_CND(u1, z1, y1, FA_P1)
            "s_not_b64 vcc, vcc\n"
            FA_CND(t0, x0, w0, FA_P1) FA_CND(v0, y0, z0, FA_P1) FA_CND(t1, x1, w1, FA_P1) FA_CND(v1, y1, z1, FA_P1)
            "s_mov_b32 vcc_lo, 0x33333333\ns_mov_b32 vcc_hi, vcc_lo\n"
            FA_CND(a0, u0, s0, FA_P2) FA_CND(b0, v0, t0, FA_P2) FA_CND(a1, u1, s1, FA_P2) FA_CND(b1, v1, t1, FA_P2)
            "s_not_b64 vcc, vcc\n"
            FA_CND(c0, s0, u0, FA_P2) FA_CND(d0, t0, v0, FA_P2) FA_CND(c1, s1, u1, FA_P2) FA_CND(d1, t1, v1, FA_P2)
            : [a0] "=&v"(a0), [b0] "=&v"(b0), [c0] "=&v"(c0), [d0] "=&v"(d0), [a1] "=&v"(a1), [b1] "=&v"(b1), [c1] "=&v"(c1), [d1] "=&v"(d1),
              [s0] "=&v"(s0), [t0] "=&v"(t0), [u0] "=&v"(u0), [v0] "=&v"(v0), [s1] "=&v"(s1), [t1] "=&v"(t1), [u1] "=&v"(u1), [v1] "=&v"(v1)
            : [x0] "v"(r[0][j]), [w0] "v"(r[1][j]), [y0] "v"(r[2][j]), [z0] "v"(r[3][j]),
              [x1] "v"(r[0][j + 1]), [w1] "v"(r[1][j + 1]), [y1] "v"(r[2][j + 1]), [z1] "v"(r[3][j + 1]) : "vcc", "scc");
#undef FA_CND
#undef FA_P1
#undef FA_P2
        k[j]     = a0; k[4 + j] = b0; k[8 + j] = c0; k[12 + j] = d0;
        k[j + 1] = a1; k[5 + j] = b1; k[9 + j] = c1; k[13 + j] = d1;
    }
}

#ifdef FA_TIME
#define FA_T0(k) const uint64_t tm##k = __builtin_amdgcn_s_memtime()
#define FA_T1(k) tms[k] += (uint32_t) (__builtin_amdgcn_s_memtime() - tm##k)
#else
#define FA_T0(k)
#define FA_T1(k)
#endif

// The waves of a workgroup read the same stream of SGPR loads; each starts a query with another pair of heads, so that a load that
// misses the scalar cache is a hit for the other three. Sums h belong to head FA_HEAD(h)
#ifndef FA_ROT
#define FA_ROT 1
#endif
#define FA_PAIR(i) ((((i) + wave*FA_ROT) & 3)*128)
#define FA_HEAD(h) (((h) + 2*wave*FA_ROT) & 7)

// f(q) for each query q of the set
template <int Q, typename F>
static __device__ __forceinline__ void fa_each(uint32_t set, F & f) {
    if constexpr (Q < 8) {
        if ((set >> Q) & 1) {
            f(std::integral_constant<int, Q>{});
        }
        MOE_OPAQUE(set);
        fa_each<Q + 1>(set, f);
    }
}

// All packs of a row are done: the factors of its records, 2^(largest score of the pack - largest of all)/sum of all weights
static __device__ __forceinline__ void fa_factors(const fa_kargs ka, const uint32_t row, const uint32_t np, float (* lm)[64], const uint32_t wave, const uint32_t lane) {
    const uint32_t LP = FA_ARG(LP), CAP = FA_ARG(CAP), below = (1u << (lane >> 3)) - 1, q = lane >> 3;
    const moe_sptr inf = (moe_sptr) (uintptr_t) FA_ARG(info) + (size_t) ((row >> 1)*LP*8);
    char * rb = FA_ARG(rec) + (size_t) (row*CAP)*FA_REC + 512 + (lane & 7)*4;
    char * trash = FA_ARG(rec) + (size_t) (FA_ARG(G)*2*CAP)*FA_REC + lane*4;
    float M = FA_NONE, S = 0.0f;
#pragma unroll 1
    for (int pass = 0; pass < 3; pass++) {
        float acc = pass == 0 ? FA_NONE : 0.0f;
#pragma unroll 1
        for (uint32_t p = wave; p < np; p += 32) {
            char * a[8][2];
            float  m[8], s[8];
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const uint32_t pk = p + i*4;
                const moe_i2 d = moe_sload<moe_i2>(inf + (size_t) (min(pk, np - 1)*8));
#pragma unroll
                for (int k = 0; k < 2; k++) {
                    const uint32_t w = d[k];
                    a[i][k] = pk < np && ((w >> q) & 1) ? rb + (size_t) ((w >> 8) + __popc(w & below))*FA_REC : nullptr;
                }
                const char * r = a[i][0] ? a[i][0] : a[i][1];
                m[i] = r ? moe_gload<float>((moe_gptr) r) : FA_NONE;
                s[i] = r && pass == 1 ? moe_gload<float>((moe_gptr) r + 32) : 0.0f;
            }
#pragma unroll
            for (int i = 0; i < 8; i++) {
                if (pass == 0) {
                    acc = fmaxf(acc, m[i]);
                } else {
                    const float f = fa_exp2(m[i] - M);
                    if (pass == 1) {
                        acc = fmaf(f, s[i], acc);
                    } else {
#pragma unroll
                        for (int k = 0; k < 2; k++) {
                            *(__attribute__((address_space(1))) float *) (a[i][k] ? a[i][k] : trash) = f*S;
                        }
                    }
                }
            }
        }
        if (pass < 2) {
            lm[wave][lane] = acc;
            __syncthreads();
            if (pass == 0) {
                M = fmaxf(fmaxf(lm[0][lane], lm[1][lane]), fmaxf(lm[2][lane], lm[3][lane]));
            } else {
                S = 1.0f/fmaxf((lm[0][lane] + lm[1][lane]) + (lm[2][lane] + lm[3][lane]), 1e-30f);
            }
            __syncthreads();
        }
    }
}

#endif // defined(GGML_USE_HIP) && defined(GCN)

// Scores and weights. A workgroup takes units of four packs of a row, one per wave: the waves read the same queries at the same time
static __global__ void __attribute__((amdgpu_num_vgpr(128))) __launch_bounds__(256) fa_scores(const ggml_cuda_fa_args) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const fa_kargs ka = (fa_kargs) __builtin_amdgcn_kernarg_segment_ptr();
    __shared__ uint32_t lu[2];
    __shared__ float    lm[4][64];

    const uint32_t lane = threadIdx.x & 63, wave = FA_U(threadIdx.x >> 6);
    const uint32_t np = lane < (uint32_t) FA_ARG(G) ? moe_gload<uint32_t>((moe_gptr) FA_ARG(np) + lane*4) : 0;
    const uint32_t nu = (np + 3) >> 2, cu = moe_exscan(2*nu);
    uint32_t tms[6] = {};
    FA_T0(5);
    if (threadIdx.x == 0) {
        lu[0] = __hip_atomic_fetch_add(FA_ARG(cnt), 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    uint32_t u = FA_U(lu[0]);
    while (u < (uint32_t) FA_L(cu + 2*nu, 63)) {
        uint32_t row, p; // the row and the pack of this wave
        {
            const uint32_t g = __builtin_popcountll(__builtin_amdgcn_uicmp(cu, u, 37 /* <= */)) - 1, nug = FA_L(nu, g), r = u - FA_L(cu, g), kv = r >= nug ? 1 : 0;
            row = g*2 + kv;
            p   = (r - kv*nug)*4 + wave;
        }
        uint32_t un = 0;
        if (threadIdx.x == 0) { // the number of the next unit arrives in the meantime
            un = __hip_atomic_fetch_add(FA_ARG(cnt), 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        FA_T0(0);
        if (p < (uint32_t) FA_L(np, row >> 1)) {
            moe_i2   inf;  // the halves of the pack
            uint32_t act, first, off, bits;
            {
                const uint32_t at = (row >> 1)*FA_ARG(LP) + p, b = (at*16 + (lane >> 2))*4;
                inf   = moe_sload<moe_i2>((moe_sptr) (uintptr_t) FA_ARG(info) + (size_t) (at*8));
                act   = (inf.x | inf.y) & 255;
                first = __builtin_ctz(act);
                off   = moe_gload<uint32_t>((moe_gptr) FA_ARG(ids) + b)*1024 + (lane & 3)*16;
                bits  = moe_gload<uint32_t>((moe_gptr) FA_ARG(bits) + b) >> (lane & 3);
                asm volatile("" : "+v"(off));
            }
            moe_gptr kb = (moe_gptr) FA_ARG(k) + (size_t) ((row & 1)*512);
            moe_i4   raw[4];
            uint32_t k[16];
            auto issue = [&]() MOE_INL {
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    raw[c] = moe_gload<moe_i4>(kb + off + c*1024);
                }
                kb += (size_t) 64;
                asm volatile("" : "+s"(kb));
            };
            issue();

            int pf = 0;
            const moe_gptr qv = (moe_gptr) FA_ARG(qf) + (size_t) (row*FA_QS);
            float    acc[8][8] = {};
            moe_sptr xp = (moe_sptr) (uintptr_t) FA_ARG(qf) + (size_t) (row*FA_QS + first*512);
            const uint32_t po[4] = { FA_PAIR(0), FA_PAIR(1), FA_PAIR(2), FA_PAIR(3) };
            moe_i16  x0 = moe_sload_now<moe_i16>(xp + po[0]), x1 = moe_sload_now<moe_i16>(xp + po[0] + 64);
#pragma unroll 1
            for (int step = 0; step < 8; step++) {
                fa_transpose(raw, k);
#ifdef FA_PK
                if (wave == (uint32_t) (step & 3)) { // queries of the step after the next one to L2
                    asm volatile("" :: "v"(pf));
                    pf = moe_gload<int>(qv + (size_t) (((step + FA_PK) & 7)*4096) + lane*64);
                }
#endif
#ifndef FA_X2
                if (step < 7) {
                    issue();
                }
#endif
                // two heads at a time: the next two load while the products of these two run
                auto query = [&](auto Q) MOE_INL {
                    constexpr int q = decltype(Q)::value;
#pragma unroll
                    for (int h = 0; h < 8; h += 2) {
                        asm volatile("" : "+s"(xp) : "s"(x0), "s"(x1));
                        if (h == 6) { // on to the next query of the set, or to the first one of the next step
                            uint32_t rest = act;
                            MOE_OPAQUE(rest);
                            rest = q < 7 ? rest >> (q + 1) : 0;
                            xp += (size_t) ((1 + (rest ? __builtin_ctz(rest) : first + 7 - q))*512);
                        }
                        const uint32_t n = po[(h/2 + 1) & 3];
                        const moe_i16 y0 = moe_sload_now<moe_i16>(xp + n), y1 = moe_sload_now<moe_i16>(xp + n + 64);
                        __builtin_amdgcn_sched_barrier(0); // or the loads sink below the products
#pragma unroll
                        for (int i = 0; i < 16; i++) {
                            acc[q][h] = fa_dot2(k[i], x0[i], acc[q][h]);
                        }
#pragma unroll
                        for (int i = 0; i < 16; i++) {
                            acc[q][h + 1] = fa_dot2(k[i], x1[i], acc[q][h + 1]);
                        }
                        __builtin_amdgcn_sched_barrier(0); // or the loads of the next heads rise above them
                        x0 = y0;
                        x1 = y1;
                    }
                };
                uint32_t set = act;
                MOE_OPAQUE(set);
                fa_each<0>(set, query);
            }

            // weights relative to the largest one of the pack
            const uint32_t CAP = FA_ARG(CAP), trash = FA_ARG(G)*2*CAP*FA_REC;
            __attribute__((address_space(1))) char * rb = (__attribute__((address_space(1))) char *) FA_ARG(rec);
            auto weights = [&](auto Q) MOE_INL {
                constexpr int q = decltype(Q)::value;
                auto place = [&](const uint32_t w) MOE_INL { return (w >> q) & 1 ? (row*CAP + (w >> 8) + __builtin_popcount(w & ((1u << q) - 1)))*FA_REC : trash; };
                const uint32_t o0 = place(inf.x), o1 = place(inf.y), o = lane < 32 ? o0 : o1;
                const bool take = (bits >> (q*4)) & 1;
                float s[8], m[8], w[8];
#pragma unroll
                for (int h = 0; h < 8; h++) {
                    s[h] = take ? acc[q][h] : FA_NONE;
                    m[h] = s[h];
                }
                FA_REDUCE("v_max_f32_dpp", m);
#pragma unroll
                for (int h = 0; h < 8; h++) {
                    w[h] = fa_exp2(s[h] - FA_LF(m[h], 63));
                }
#pragma unroll
                for (int h = 0; h < 8; h++) {
                    *(__attribute__((address_space(1))) __half *) (rb + FA_HEAD(h)*64 + (o + (lane & 31)*2)) = __float2half(w[h]);
                }
                FA_REDUCE("v_add_f32_dpp", w);
                if (lane >= 62) { // both records get the largest score and the sum of the weights
                    const uint32_t e = lane & 1 ? o1 : o0;
#pragma unroll
                    for (int h = 0; h < 8; h++) {
                        const uint32_t H = FA_HEAD(h);
                        *(__attribute__((address_space(1))) float *) (rb + (e + 512 + H*4)) = m[h];
                        *(__attribute__((address_space(1))) float *) (rb + (e + 544 + H*4)) = w[h];
                    }
                }
            };
            FA_T0(1);
            fa_each<0>(act, weights);
            FA_T1(1);
        }
        FA_T1(0);
        FA_T0(2);
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        __syncthreads();
        if (threadIdx.x == 0) {
            lu[0] = un;
            lu[1] = __hip_atomic_fetch_add(FA_ARG(cnt) + 1 + row, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        }
        __syncthreads();
        FA_T1(2);
        u = FA_U(lu[0]);
        FA_T0(3);
        if (FA_U(lu[1]) + 1 == (uint32_t) FA_L(nu, row >> 1)) {
            fa_factors(ka, row, FA_L(np, row >> 1), lm, wave, lane);
        }
        __syncthreads();
        FA_T1(3);
        tms[4]++;
    }
#ifdef FA_TIME
    FA_T1(5);
    if (lane == 0) { // [workgroup][wave] end, whole, work, of it weights, wait, factors, units
        uint32_t * o = (uint32_t *) FA_ARG(part) + (blockIdx.x*4 + wave)*8;
        o[0] = (uint32_t) __builtin_amdgcn_s_memtime(); o[1] = tms[5]; o[2] = tms[0]; o[3] = tms[1]; o[4] = tms[2]; o[5] = tms[3]; o[6] = tms[4];
    }
#endif
#else
    NO_DEVICE_CODE;
#endif
}

// Sums of the values. The rows are cut into ng parts of equal cost; a wave has a quarter of the 256 values for all heads of a row
static __global__ void __attribute__((amdgpu_num_vgpr(128))) __launch_bounds__(256) fa_values(const ggml_cuda_fa_args) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const fa_kargs ka = (fa_kargs) __builtin_amdgcn_kernarg_segment_ptr();
    const uint32_t lane = threadIdx.x & 63, wave = FA_U(threadIdx.x >> 6), j = blockIdx.x;
    const moe_i2   se = moe_sload<moe_i2>((moe_sptr) (uintptr_t) FA_ARG(start) + (size_t) (j*4));
    uint32_t off = wave*128 + (lane >> 1)*4, sel = lane & 1 ? 0x07060302u : 0x05040100u;
    asm volatile("" : "+v"(off), "+v"(sel));
#pragma unroll 1
    for (uint32_t at = se.x; at < (uint32_t) se.y; at = (at & ~0xFFFFu) + 0x10000u) {
        const uint32_t row = at >> 16, g = row >> 1, kv = row & 1;
        const uint32_t ns  = 2*moe_sload<uint32_t>((moe_sptr) (uintptr_t) FA_ARG(np) + (size_t) (g*4));
        const uint32_t s0  = at & 0xFFFFu, s1 = (uint32_t) se.y >> 16 == row ? (uint32_t) se.y & 0xFFFFu : ns;
        if (s0 >= s1) {
            continue;
        }
        float acc[8][8] = {};
        int pf = 0;
        {
            // of the half packs s0 .. s1 - 1: what is there (64 of them) and their blocks (8 of them)
            const uint32_t at0 = g*FA_ARG(LP)*2;
            uint32_t in = 0, id = 0;
            auto infos  = [&](const uint32_t s) MOE_INL { in = moe_gload<uint32_t>((moe_gptr) FA_ARG(info) + (at0 + s + lane)*4); };
            auto blocks = [&](const uint32_t s) MOE_INL { id = moe_gload<uint32_t>((moe_gptr) FA_ARG(ids) + ((at0 + s)*8 + lane)*4); };
            infos(s0);
            blocks(s0);
            uint32_t raw[32], act = FA_L(in, 0);
            auto issue = [&](const uint32_t i) MOE_INL {
                const moe_gptr vb = (moe_gptr) FA_ARG(v) + (size_t) (kv*512);
#pragma unroll
                for (int b = 0; b < 8; b++) {
                    const moe_gptr a = vb + (size_t) (uint32_t) FA_L(id, i*8 + b)*1024;
#pragma unroll
                    for (int c = 0; c < 4; c++) {
                        raw[b*4 + c] = moe_gload<uint32_t>(a + off + c*1024);
                    }
                }
            };
            issue(0);
            moe_sptr xp  = (moe_sptr) (uintptr_t) FA_ARG(rec) + (size_t) (row*FA_ARG(CAP) + (act >> 8))*FA_REC;
            const uint32_t po[4] = { FA_PAIR(0), FA_PAIR(1), FA_PAIR(2), FA_PAIR(3) };
            moe_i16  x0 = moe_sload_now<moe_i16>(xp + po[0]), x1 = moe_sload_now<moe_i16>(xp + po[0] + 64);
            moe_i2   f  = moe_sload_now<moe_i2>(xp + 512 + po[0]/16);
#pragma unroll 1
            for (uint32_t s = s0; s < s1; s++) {
                uint32_t v[16];
#pragma unroll
                for (int i = 0; i < 16; i++) {
                    v[i] = fa_perm(raw[2*i + 1], raw[2*i], sel);
                }
                __builtin_amdgcn_sched_barrier(0);
                const uint32_t n = s + 1 - s0, now = act;
                if (s + 1 < s1) {
                    if ((n & 63) == 0) {
                        infos(s + 1);
                    }
                    if ((n & 7) == 0) {
                        blocks(s + 1);
                    }
#ifndef FA_X2
                    issue(n & 7);
#endif
                    act = FA_L(in, n & 63);
                }
#ifdef FA_PV
                if (wave == (n & 3)) { // weights of the half packs ahead to L2, up to 64 lines
                    asm volatile("" :: "v"(pf));
                    pf = moe_gload<int>((moe_gptr) (uintptr_t) xp + (size_t) (FA_PV*FA_REC) + lane*64);
                }
#endif
                auto query = [&](auto Q) MOE_INL {
                    constexpr int q = decltype(Q)::value;
#pragma unroll
                    for (int h = 0; h < 8; h += 2) {
                        MOE_AFTER(xp, x0, x1, f);
                        if (h == 6) {
                            xp += (size_t) FA_REC;
                        }
                        const uint32_t n = po[(h/2 + 1) & 3];
                        const moe_i16 y0 = moe_sload_now<moe_i16>(xp + n), y1 = moe_sload_now<moe_i16>(xp + n + 64);
                        const moe_i2  e  = moe_sload_now<moe_i2>(xp + 512 + n/16);
                        __builtin_amdgcn_sched_barrier(0);
                        float t = fa_dot2_first(v[0], x0[0]);
#pragma unroll
                        for (int i = 1; i < 16; i++) {
                            t = fa_dot2(v[i], x0[i], t);
                        }
                        acc[q][h] = fmaf(t, __int_as_float(f.x), acc[q][h]);
                        t = fa_dot2_first(v[0], x1[0]);
#pragma unroll
                        for (int i = 1; i < 16; i++) {
                            t = fa_dot2(v[i], x1[i], t);
                        }
                        acc[q][h + 1] = fmaf(t, __int_as_float(f.y), acc[q][h + 1]);
                        __builtin_amdgcn_sched_barrier(0);
                        x0 = y0; x1 = y1; f = e;
                    }
                };
                fa_each<0>(now & 255, query);
            }
        }
        bool all = s0 == 0 && s1 == ns;
        if (!all) {
            // [workgroup][first row or last row][wave][64 lanes][64 sums]; the last to come adds up the parts of the row in their order
            typedef float f4 __attribute__((ext_vector_type(4)));
            typedef __attribute__((address_space(1))) f4 * f4p;
            auto place = [&](const uint32_t i, const uint32_t slot) MOE_INL { return (f4p) (FA_ARG(part) + (size_t) ((i*2 + slot)*4 + wave)*4096) + lane; };
            {
                const f4p o = place(j, (uint32_t) se.x >> 16 == row ? 0 : 1);
#pragma unroll
                for (int i = 0; i < 16; i++) {
                    const float * a = &acc[0][0] + i*4;
                    o[i*64] = (f4) { a[0], a[1], a[2], a[3] };
                }
            }
            uint32_t * cnt = FA_ARG(cnt) + 1 + FA_ARG(G)*2 + row*4 + wave;
            uint32_t c = 0;
            if (lane == 0) {
                c = __hip_atomic_fetch_add(cnt, s1 - s0, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            }
            all = FA_U(c) + (s1 - s0) == ns;
            if (all) {
                const uint32_t ng = FA_ARG(ng);
                const moe_gptr st = (moe_gptr) FA_ARG(start) + lane*4;
                const uint32_t k0 = lane < ng ? moe_gload<uint32_t>(st) : ~0u, k1 = lane + 64 < ng ? moe_gload<uint32_t>(st + 256) : ~0u, key = row << 16;
                const uint32_t j0 = __builtin_popcountll(__builtin_amdgcn_uicmp(k0, key, 37)) + __builtin_popcountll(__builtin_amdgcn_uicmp(k1, key, 37)) - 1;
                const uint32_t j1 = __builtin_popcountll(__builtin_amdgcn_uicmp(k0, key + 0x10000u, 36 /* < */)) + __builtin_popcountll(__builtin_amdgcn_uicmp(k1, key + 0x10000u, 36));
#pragma unroll
                for (int i = 0; i < 64; i++) {
                    (&acc[0][0])[i] = 0.0f;
                }
#pragma unroll 1
                for (uint32_t i = j0; i < j1; i++) {
                    const moe_i2 e = moe_sload<moe_i2>((moe_sptr) (uintptr_t) FA_ARG(start) + (size_t) (i*4));
                    if (e.x == e.y) {
                        continue;
                    }
                    const f4p p = place(i, (uint32_t) e.x >> 16 == row ? 0 : 1);
#pragma unroll
                    for (int h = 0; h < 2; h++) { // half of the sums at a time, for lack of registers
                        f4 t[8];
#pragma unroll
                        for (int n = 0; n < 8; n++) {
                            t[n] = p[(h*8 + n)*64];
                        }
#pragma unroll
                        for (int n = 0; n < 32; n++) {
                            (&acc[0][0])[h*32 + n] += t[n >> 2][n & 3];
                        }
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
            }
        }
        if (all) {
            float * o = FA_ARG(y) + (size_t) ((g*8)*16 + kv*8)*256 + wave*64 + lane;
            const uint32_t T = FA_ARG(T);
#pragma unroll
            for (uint32_t q = 0; q < 8; q++) {
                if (g*8 + q < T) {
#pragma unroll
                    for (int h = 0; h < 8; h++) {
                        ((__attribute__((address_space(1))) float *) (o + FA_HEAD(h)*256))[q*4096] = acc[q][h];
                    }
                }
            }
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}
