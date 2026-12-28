#include "gcn-attn.cuh"
#include "gcn-q8.cuh"

#include <algorithm>

#define FA_QS     32768 // bytes of the queries of a row
#define FA_REC    576   // record: weights of a query for half a pack, [head][32 keys] fp16, then the factors of the heads
#define FA_PK     1     // steps and records that are fetched to L2 ahead of their use
#define FA_PV     8
#define FA_GROUPS 120   // two per CU
#define FA_CAP    896   // records of a row at most
#define FA_NONE   -1e30f
#define FA_FIRST(i) (((i) & ~FA_APART) >> 8)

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

// The waves of a workgroup read the same stream of SGPR loads; each starts a query with another pair of heads, so that a load that
// misses the scalar cache is a hit for the other three. Sums h belong to head FA_HEAD(h)
// H: heads of a pass, 8 or 4
#define FA_PAIR(i) ((((i) + wave) & (H/2 - 1))*128)
#define FA_HEAD(h) (((h) + 2*wave) & (H - 1))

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
                    a[i][k] = pk < np && ((w >> q) & 1) ? rb + (size_t) (FA_FIRST(w) + __popc(w & below))*FA_REC : nullptr;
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

// The lists of a group of queries to packs, a wave per query. It looks its pools up in the other lists; the first query that takes
// a pool places the block, blocks taken by the same queries become neighbours
static __global__ void __attribute__((amdgpu_num_vgpr(64))) __launch_bounds__(512) fa_pack(const ggml_cuda_fa_args) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const fa_kargs ka = (fa_kargs) __builtin_amdgcn_kernarg_segment_ptr();
    __shared__ uint32_t ids[8*FA_TOP], hist[256], act[2*FA_LP], ord[FA_LP], sum[2];
    typedef __attribute__((address_space(1))) uint32_t * u32p;
    const uint32_t lane = threadIdx.x & 63, q = FA_U(threadIdx.x >> 6), g = blockIdx.x, T = FA_ARG(T), t = g*8 + q, n_top = FA_ARG(n_top), n_kv = FA_ARG(n_kv);
    const uint32_t me = 1u << q;
    uint32_t id[8], set[8], pos[8];
    {
        const moe_gptr a = (moe_gptr) FA_ARG(top) + (size_t) min(t, T - 1)*FA_ARG(st)*4;
#pragma unroll
        for (int r = 0; r < 8; r++) {
            const uint32_t i = r*64 + lane;
            id[r] = t < T && i < n_top ? moe_gload<uint32_t>(a + i*4) : ~0u;
        }
#pragma unroll
        for (int r = 0; r < 8; r++) {
            ids[q*FA_TOP + r*64 + lane] = id[r];
            set[r] = me;
        }
    }
    // the cells after the last pool: a block of neighbours that ends with the first of them, if they fit in
    moe_i4   tc = { 0, 1, 2, 3 };
    uint32_t tb = 0;
    if (t < T) {
        const moe_sptr a = (moe_sptr) (uintptr_t) FA_ARG(tail) + (size_t) (t*12);
        const moe_i2 x = moe_sload<moe_i2>(a);
        const uint32_t c[3] = { (uint32_t) x.x, (uint32_t) x.y, moe_sload<uint32_t>(a + 8) };
        const uint32_t f = c[0] < n_kv ? c[0] : c[1] < n_kv ? c[1] : c[2], b = f > 3 && f < n_kv ? f - 3 : 0;
        bool near = true;
#pragma unroll
        for (int i = 0; i < 3; i++) {
            if (c[i] < n_kv) {
                near &= c[i] - b < 4;
                tb   |= 1u << ((c[i] - b) & 3);
            }
        }
        tc = (moe_i4) { (int) b, (int) b + 1, (int) b + 2, (int) b + 3 };
        if (!near) {
            tb = (c[0] < n_kv) | (c[1] < n_kv) << 1 | (c[2] < n_kv) << 2;
            tc = (moe_i4) { c[0] < n_kv ? (int) c[0] : 0, c[1] < n_kv ? (int) c[1] : 0, c[2] < n_kv ? (int) c[2] : 0, 0 };
        }
    }
    __syncthreads();
#pragma unroll 1
    for (uint32_t d = 1; d < 8; d++) {
        const uint32_t j = (q + d) & 7;
        uint32_t at[8], v[8];
#pragma unroll
        for (int r = 0; r < 8; r++) {
            at[r] = j*FA_TOP;
        }
#pragma unroll
        for (int s = FA_TOP/2; s > 0; s >>= 1) {
#pragma unroll
            for (int r = 0; r < 8; r++) {
                v[r] = ids[at[r] + s];
            }
#pragma unroll
            for (int r = 0; r < 8; r++) {
                at[r] += v[r] <= id[r] ? s : 0;
            }
        }
#pragma unroll
        for (int r = 0; r < 8; r++) {
            v[r] = ids[at[r]];
        }
#pragma unroll
        for (int r = 0; r < 8; r++) {
            set[r] |= v[r] == id[r] ? 1u << j : 0;
        }
    }

    auto rank_of = [](uint32_t m) MOE_INL { m ^= m >> 4; m ^= m >> 2; return m ^ (m >> 1); }; // place of a set in the Gray order
    uint32_t tpos = 0, nb;
#pragma unroll 1
    for (bool alone = false;; alone = true) { // when too many packs are taken by many queries: each query gets packs of its own
        for (uint32_t i = threadIdx.x; i < 2*FA_LP; i += 512) {
            act[i] = 0;
        }
        if (q < 4) {
            hist[threadIdx.x] = 0;
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < 8; r++) {
            if (alone) {
                set[r] = me;
            }
            pos[r] = ~0u;
            if (id[r] != ~0u && (set[r] & (me - 1)) == 0) {
                pos[r] = atomicAdd(&hist[rank_of(set[r])], 1u);
            }
        }
        if (tb && lane == 0) {
            tpos = atomicAdd(&hist[rank_of(me)], 1u);
        }
        __syncthreads();
        if (q == 0) {
            uint32_t n = 0;
#pragma unroll
            for (int r = 0; r < 4; r++) {
                const uint32_t c = hist[r*64 + lane], e = moe_exscan(c) + n;
                hist[r*64 + lane] = e;
                n = FA_L(e + c, 63);
            }
            sum[0] = n;
        }
        __syncthreads();
        nb = FA_U(sum[0]);
#pragma unroll
        for (int r = 0; r < 8; r++) {
            if (pos[r] != ~0u) {
                pos[r] += hist[rank_of(set[r])];
                atomicOr(&act[pos[r] >> 3], set[r]);
            }
        }
        if (tb && lane == 0) {
            tpos += hist[rank_of(me)];
            atomicOr(&act[tpos >> 3], me);
        }
        __syncthreads();
        if (q == 0) {
            uint32_t n = 0;
#pragma unroll
            for (int r = 0; r < (2*FA_LP + 63)/64; r++) {
                n += r*64 + lane < 2*FA_LP ? __popc(act[min(r*64 + lane, 2u*FA_LP - 1)]) : 0;
            }
            n += ggml_cuda_shfl_xor(n, 1, 64); n += ggml_cuda_shfl_xor(n, 2, 64); n += ggml_cuda_shfl_xor(n, 4, 64);
            n += ggml_cuda_shfl_xor(n, 8, 64); n += ggml_cuda_shfl_xor(n, 16, 64); n += ggml_cuda_shfl_xor(n, 32, 64);
            sum[1] = n;
        }
        __syncthreads();
        if (alone || FA_U(sum[1]) <= (uint32_t) FA_ARG(CAP)) {
            break;
        }
    }

    // packs taken by more queries first: the four waves that work on neighbouring packs finish together
    const uint32_t np = (nb + 15) >> 4, LP = FA_ARG(LP);
    __attribute__((address_space(1))) moe_i4 * cells = (__attribute__((address_space(1))) moe_i4 *) FA_ARG(cells) + (size_t) (g*LP*16);
    const u32p bits = (u32p) FA_ARG(bits) + (size_t) (g*LP*16);
    if (q == 0) {
        constexpr int R = (FA_LP + 63)/64;
        uint32_t a[R][2], o[R], c[R], n = 0;
#pragma unroll
        for (int r = 0; r < R; r++) {
            const uint32_t p = min(r*64 + lane, FA_LP - 1u);
            a[r][0] = act[p*2];
            a[r][1] = act[p*2 + 1];
            c[r]    = r*64 + lane < np ? __popc(a[r][0] | a[r][1]) : 0;
            o[r]    = 0;
        }
#pragma unroll 1
        for (uint32_t k = 8; k > 0; k--) {
#pragma unroll
            for (int r = 0; r < R; r++) {
                const uint64_t m = __builtin_amdgcn_ballot_w64(c[r] == k);
                o[r] = c[r] == k ? n + __builtin_amdgcn_mbcnt_hi((uint32_t) (m >> 32), __builtin_amdgcn_mbcnt_lo((uint32_t) m, 0)) : o[r];
                n += __builtin_popcountll(m);
            }
        }
#pragma unroll
        for (int r = 0; r < R; r++) {
            if (r*64 + lane < np) {
                ord[r*64 + lane] = o[r];
                act[o[r]*2]      = a[r][0];
                act[o[r]*2 + 1]  = a[r][1];
            }
        }
        const uint32_t i = nb + lane;
        if (i < np*16) {
            const uint32_t f = ord[i >> 4]*16 + (i & 15);
            cells[f] = (moe_i4) { 0, 1, 2, 3 };
            bits[f]  = 0;
        }
    }
    __syncthreads();
    auto put = [&](const uint32_t at, const moe_i4 c, const uint32_t b) MOE_INL {
        const uint32_t f = ord[at >> 4]*16 + (at & 15);
        cells[f] = c;
        bits[f]  = b;
        if (c.y != c.x + 1 || c.z != c.x + 2 || c.w != c.x + 3) {
            atomicOr(&act[f >> 3], FA_APART);
        }
    };
#pragma unroll
    for (int r = 0; r < 8; r++) {
        if (pos[r] != ~0u) {
            uint32_t b = set[r];
            b = (b | b << 12) & 0x000F000Fu;
            b = (b | b << 6)  & 0x03030303u;
            b = (b | b << 3)  & 0x11111111u;
            put(pos[r], moe_gload<moe_i4>((moe_gptr) FA_ARG(pidx) + (size_t) id[r]*16), (b << 4) - b);
        }
    }
    if (tb && lane == 0) {
        put(tpos, tc, tb << (q*4));
    }
    __syncthreads();
    if (q == 0) {
        uint32_t n = 0;
#pragma unroll 1
        for (uint32_t r = 0; r*64 < 2*np; r++) {
            const uint32_t s = r*64 + lane, a = s < 2*np ? act[min(s, 2u*FA_LP - 1)] : 0, c = __popc(a & 255), e = moe_exscan(c) + n;
            n = FA_L(e + c, 63);
            if (s < 2*np) {
                ((u32p) FA_ARG(info))[(size_t) (g*LP*2 + s)] = a | e << 8;
            }
        }
        if (lane == 0) {
            ((u32p) FA_ARG(np))[g] = np | n << 16;
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

// The same for single cells: a wave of the group takes its share of the words of the eight queries. The sets of the cells are counted,
// that gives the packs; then the cells go to their places
static __global__ void __attribute__((amdgpu_num_vgpr(64))) __launch_bounds__(512) fa_pack_cells(const ggml_cuda_fa_args) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const fa_kargs ka = (fa_kargs) __builtin_amdgcn_kernarg_segment_ptr();
    __shared__ uint32_t hist[256], act[2*FA_LP], ord[FA_LP], sum[2];
    typedef __attribute__((address_space(1))) uint32_t * u32p;
    const uint32_t lane = threadIdx.x & 63, wave = FA_U(threadIdx.x >> 6), g = blockIdx.x, T = FA_ARG(T), nw = (uint32_t) FA_ARG(n_kv) >> 5, LP = FA_ARG(LP);
    const uint32_t rows = (nw + 511) >> 9;
    const moe_gptr pick = (moe_gptr) FA_ARG(pick) + (size_t) (g*8)*(nw*4);
    auto rank_of = [](uint32_t m) MOE_INL { m ^= m >> 4; m ^= m >> 2; return m ^ (m >> 1); }; // place of a set in the Gray order
    // f(cell, set of its queries) for the cells of this lane that some query takes
    auto each = [&](auto f) MOE_INL {
#pragma unroll 1
        for (uint32_t r = 0; r < rows; r++) {
            const uint32_t w = r*512 + threadIdx.x;
            uint32_t u[8], any = 0;
#pragma unroll
            for (uint32_t q = 0; q < 8; q++) {
                u[q] = g*8 + q < T && w < nw ? moe_gload<uint32_t>(pick + (size_t) (q*nw*4) + w*4) : 0;
            }
#pragma unroll
            for (int q = 0; q < 8; q++) {
                any |= u[q];
            }
#pragma unroll 1
            while (any) {
                const uint32_t b = __builtin_ctz(any);
                uint32_t set = 0;
#pragma unroll
                for (int q = 7; q >= 0; q--) {
                    set = set << 1 | __builtin_amdgcn_ubfe(u[q], b, 1);
                }
                f(w*32 + b, set);
                any &= any - 1;
            }
        }
    };
    bool alone = false;
    uint32_t nb;
#pragma unroll 1
    for (;; alone = true) { // when too many packs are taken by many queries: each query gets cells of its own
        for (uint32_t i = threadIdx.x; i < 2*FA_LP; i += 512) {
            act[i] = 0;
        }
        if (wave < 4) {
            hist[threadIdx.x] = 0;
        }
        __syncthreads();
        each([&](const uint32_t, uint32_t set) MOE_INL {
            if (!alone) {
                atomicAdd(&hist[rank_of(set)], 1u);
            } else {
#pragma unroll 1
                for (; set; set &= set - 1) {
                    atomicAdd(&hist[rank_of(set & -set)], 1u);
                }
            }
        });
        __syncthreads();
        if (wave == 0) {
            uint32_t n = 0;
#pragma unroll
            for (int r = 0; r < 4; r++) {
                const uint32_t i = r*64 + lane, c = hist[i], e = moe_exscan(c) + n;
                hist[i] = e;
                n = FA_L(e + c, 63);
#pragma unroll 1
                for (uint32_t h = e >> 5; c && h*32 < e + c && h < 2*FA_LP; h++) {
                    atomicOr(&act[h], i ^ i >> 1);
                }
            }
            sum[0] = n;
        }
        __syncthreads();
        nb = FA_U(sum[0]);
        if (wave == 0) {
            uint32_t n = 0;
#pragma unroll
            for (int r = 0; r < (2*FA_LP + 63)/64; r++) {
                n += r*64 + lane < 2*FA_LP ? __popc(act[min(r*64 + lane, 2u*FA_LP - 1)]) : 0;
            }
            n += ggml_cuda_shfl_xor(n, 1, 64); n += ggml_cuda_shfl_xor(n, 2, 64); n += ggml_cuda_shfl_xor(n, 4, 64);
            n += ggml_cuda_shfl_xor(n, 8, 64); n += ggml_cuda_shfl_xor(n, 16, 64); n += ggml_cuda_shfl_xor(n, 32, 64);
            sum[1] = n;
        }
        __syncthreads();
        if (alone || (nb <= LP*64 && FA_U(sum[1]) <= (uint32_t) FA_ARG(CAP))) {
            break;
        }
    }

    const uint32_t np = (nb + 63) >> 6;
    __attribute__((address_space(1))) int32_t * cells = (__attribute__((address_space(1))) int32_t *) FA_ARG(cells) + (size_t) (g*LP*64);
    __attribute__((address_space(1))) uint8_t * bits  = (__attribute__((address_space(1))) uint8_t *) FA_ARG(bits) + (size_t) (g*LP*64);
    if (wave == 0) { // packs taken by more queries first
        constexpr int R = (FA_LP + 63)/64;
        uint32_t a[R][2], o[R], c[R], n = 0;
#pragma unroll
        for (int r = 0; r < R; r++) {
            const uint32_t p = min(r*64 + lane, FA_LP - 1u);
            a[r][0] = act[p*2];
            a[r][1] = act[p*2 + 1];
            c[r]    = r*64 + lane < np ? __popc(a[r][0] | a[r][1]) : 0;
            o[r]    = 0;
        }
#pragma unroll 1
        for (uint32_t k = 8; k > 0; k--) {
#pragma unroll
            for (int r = 0; r < R; r++) {
                const uint64_t m = __builtin_amdgcn_ballot_w64(c[r] == k);
                o[r] = c[r] == k ? n + __builtin_amdgcn_mbcnt_hi((uint32_t) (m >> 32), __builtin_amdgcn_mbcnt_lo((uint32_t) m, 0)) : o[r];
                n += __builtin_popcountll(m);
            }
        }
#pragma unroll
        for (int r = 0; r < R; r++) {
            if (r*64 + lane < np) {
                ord[r*64 + lane] = o[r];
                act[o[r]*2]      = a[r][0];
                act[o[r]*2 + 1]  = a[r][1];
            }
        }
        const uint32_t i = nb + lane;
        if (i < np*64) {
            const uint32_t f = ord[i >> 6]*64 + (i & 63);
            cells[f] = 0;
            bits[f]  = 0;
        }
    }
    __syncthreads();
    each([&](const uint32_t cell, uint32_t set) MOE_INL {
        auto put = [&](const uint32_t x) MOE_INL {
            const uint32_t at = atomicAdd(&hist[rank_of(x)], 1u), f = ord[at >> 6]*64 + (at & 63);
            cells[f] = cell;
            bits[f]  = x;
        };
        if (!alone) {
            put(set);
        } else {
#pragma unroll 1
            for (; set; set &= set - 1) {
                put(set & -set);
            }
        }
    });
    if (wave == 0) {
        uint32_t n = 0;
#pragma unroll 1
        for (uint32_t r = 0; r*64 < 2*np; r++) {
            const uint32_t s = r*64 + lane, a = s < 2*np ? act[min(s, 2u*FA_LP - 1)] : 0, c = __popc(a), e = moe_exscan(c) + n;
            n = FA_L(e + c, 63);
            if (s < 2*np) {
                ((u32p) FA_ARG(info))[(size_t) (g*LP*2 + s)] = a | e << 8 | FA_APART;
            }
        }
        if (lane == 0) {
            ((u32p) FA_ARG(np))[g] = np | n << 16;
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

// Queries as fp16 of powers of two, cleared counters, and the parts of fa_values. A wave per query and per part
#define FA_COST_REC 17 // of a record and of half a pack
#define FA_COST_SET 10
template <int H>
static __global__ void __launch_bounds__(256) fa_query(const ggml_cuda_fa_args) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const fa_kargs ka = (fa_kargs) __builtin_amdgcn_kernarg_segment_ptr();
    const uint32_t lane = threadIdx.x & 63, t = FA_U(blockIdx.x*4 + (threadIdx.x >> 6)), G = FA_ARG(G), nw = gridDim.x*4;
    if (t < (uint32_t) FA_ARG(T)) {
        const float c = FA_ARG(scale)*1.44269504f;
#pragma unroll 1
        for (int kv = 0; kv < 2; kv++) {
            moe_i4 r[H];
#pragma unroll
            for (int h = 0; h < H; h++) {
                r[h] = moe_gload<moe_i4>((moe_gptr) FA_ARG(q) + (size_t) (t*FA_ARG(sqt) + (kv*FA_ARG(hkv) + FA_ARG(h0) + h)*FA_ARG(sqh)) + lane*16);
            }
            __attribute__((address_space(1))) char * o = (__attribute__((address_space(1))) char *) FA_ARG(qf) + (size_t) (((t >> 3)*2 + kv)*FA_QS + (t & 7)*512) + ((lane >> 3)*4096 + (lane & 7)*8);
#pragma unroll
            for (int h = 0; h < H; h++) {
                __half2 v[2];
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    v[i] = __float22half2_rn(make_float2(__int_as_float(r[h][i*2])*c, __int_as_float(r[h][i*2 + 1])*c));
                }
                *(__attribute__((address_space(1))) moe_i2 *) (o + h*64) = (moe_i2) { *(const int *) &v[0], *(const int *) &v[1] };
            }
        }
    }
#pragma unroll 1
    for (uint32_t i = t*64 + lane; i < 1 + G*10; i += nw*64) {
        FA_ARG(cnt)[i] = 0;
    }

    // the part j starts where the cost of all before reaches j/ng of the whole
    const uint32_t ng = FA_ARG(ng), n = lane < G ? moe_gload<uint32_t>((moe_gptr) FA_ARG(np) + lane*4) : 0;
    const uint32_t w = (n >> 16)*FA_COST_REC + (n & 0xFFFFu)*(2*FA_COST_SET), c = moe_exscan(2*w), W = FA_L(c + 2*w, 63);
    const uint32_t parts = max(1u, min(ng, W/(8*FA_COST_REC + FA_COST_SET))); // none is empty, but for those left over
#pragma unroll 1
    for (uint32_t j = t; j <= ng; j += nw) {
        uint32_t at = (2*G) << 16;
        if (j < parts) {
            const uint32_t x = (uint32_t) ((uint64_t) W*j/parts), g = __builtin_popcountll(__builtin_amdgcn_uicmp(c, x, 37 /* <= */) & (G < 64 ? (1ull << G) - 1 : ~0ull)) - 1;
            const uint32_t wg = FA_L(w, g), ns = 2*(FA_L(n, g) & 0xFFFFu), r0 = x - FA_L(c, g), kv = r0 >= wg ? 1 : 0, r = r0 - kv*wg;
            const moe_gptr in = (moe_gptr) FA_ARG(info) + (size_t) (g*FA_ARG(LP)*8);
            auto below = [&](const uint32_t s) MOE_INL { // of the half packs s, one per lane, those that start before r
                const uint32_t i = moe_gload<uint32_t>(in + min(s, ns - 1)*4);
                return (uint32_t) __builtin_popcountll(__builtin_amdgcn_ballot_w64(s < ns && FA_FIRST(i)*FA_COST_REC + s*FA_COST_SET < r));
            };
            const uint32_t k = below(lane*16);
            const uint32_t s = k ? (k - 1)*16 + below((k - 1)*16 + lane) : 0; // the last 48 lanes are not below or are beyond the next one
            at = s < ns ? (g*2 + kv) << 16 | s : (g*2 + kv + 1) << 16;
        }
        if (lane == 0) {
            FA_ARG(start)[j] = at;
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

// Scores and weights. A workgroup takes units of four packs of a row, one per wave: the waves read the same queries at the same time
template <int H, bool CELLS = false>
static __global__ void __attribute__((amdgpu_num_vgpr(128))) __launch_bounds__(256) fa_scores(const ggml_cuda_fa_args) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const fa_kargs ka = (fa_kargs) __builtin_amdgcn_kernarg_segment_ptr();
    __shared__ uint32_t lu[2];
    __shared__ float    lm[4][64];

    const uint32_t lane = threadIdx.x & 63, wave = FA_U(threadIdx.x >> 6);
    const uint32_t np = lane < (uint32_t) FA_ARG(G) ? moe_gload<uint32_t>((moe_gptr) FA_ARG(np) + lane*4) & 0xFFFFu : 0;
    const uint32_t nu = (np + 3) >> 2, cu = moe_exscan(2*nu);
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
        if (p < (uint32_t) FA_L(np, row >> 1)) {
            moe_i2   inf;  // the halves of the pack
            uint32_t act, first, off[4], bits;
            {
                const uint32_t at = (row >> 1)*FA_ARG(LP) + p, b = (at*16 + (lane >> 2))*4;
                inf   = moe_sload<moe_i2>((moe_sptr) (uintptr_t) FA_ARG(info) + (size_t) (at*8));
                act   = (inf.x | inf.y) & 255;
                first = __builtin_ctz(act);
                if constexpr (CELLS) { // a lane reads its cell by itself
                    const uint32_t c = moe_gload<uint32_t>((moe_gptr) FA_ARG(cells) + (size_t) (at*256) + lane*4)*512;
                    bits = moe_gload<uint8_t>((moe_gptr) FA_ARG(bits) + (size_t) (at*64) + lane);
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        off[i] = c + i*16;
                    }
                } else {
                const moe_i4 c = moe_gload<moe_i4>((moe_gptr) FA_ARG(cells) + (size_t) b*4);
                bits  = moe_gload<uint32_t>((moe_gptr) FA_ARG(bits) + b) >> (lane & 3);
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    off[i] = c[i]*1024 + (lane & 3)*16;
                    asm volatile("" : "+v"(off[i]));
                }
                }
            }
            moe_gptr kb = (moe_gptr) FA_ARG(k) + (size_t) (CELLS ? 0 : (row & 1)*512);
            moe_i4   raw[4];
            uint32_t k[16];
            auto issue = [&]() MOE_INL {
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    raw[c] = moe_gload<moe_i4>(kb + off[c]);
                }
                kb += (size_t) 64;
                asm volatile("" : "+s"(kb));
            };
            issue();

            int pf = 0;
            const moe_gptr qv = (moe_gptr) FA_ARG(qf) + (size_t) (row*FA_QS);
            float    acc[8][H] = {};
            moe_sptr xp = (moe_sptr) (uintptr_t) FA_ARG(qf) + (size_t) (row*FA_QS + first*512);
            const uint32_t po[4] = { FA_PAIR(0), FA_PAIR(1), FA_PAIR(2), FA_PAIR(3) };
            moe_i16  x0 = moe_sload_now<moe_i16>(xp + po[0]), x1 = moe_sload_now<moe_i16>(xp + po[0] + 64);
#pragma unroll 1
            for (int step = 0; step < 8; step++) {
                if constexpr (CELLS) {
#pragma unroll
                    for (int i = 0; i < 16; i++) {
                        k[i] = raw[i >> 2][i & 3];
                    }
                } else {
                    fa_transpose(raw, k);
                }
                if (wave == (uint32_t) (step & 3)) { // queries of the step after the next one to L2
                    asm volatile("" :: "v"(pf));
                    pf = moe_gload<int>(qv + (size_t) (((step + FA_PK) & 7)*4096) + lane*64);
                }
                if (step < 7) {
                    issue();
                }
                // two heads at a time: the next two load while the products of these two run
                auto query = [&](auto Q) MOE_INL {
                    constexpr int q = decltype(Q)::value;
#pragma unroll
                    for (int h = 0; h < H; h += 2) {
                        asm volatile("" : "+s"(xp) : "s"(x0), "s"(x1));
                        if (h == H - 2) { // on to the next query of the set, or to the first one of the next step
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
                auto place = [&](const uint32_t w) MOE_INL { return (w >> q) & 1 ? (row*CAP + FA_FIRST(w) + __builtin_popcount(w & ((1u << q) - 1)))*FA_REC : trash; };
                const uint32_t o0 = place(inf.x), o1 = place(inf.y), o = lane < 32 ? o0 : o1;
                const bool take = (bits >> (CELLS ? q : q*4)) & 1;
                float s[8], m[8], w[8];
                if constexpr (H < 8) {
#pragma unroll
                    for (int h = H; h < 8; h++) {
                        m[h] = w[h] = 0.0f;
                    }
                }
#pragma unroll
                for (int h = 0; h < H; h++) {
                    s[h] = take ? acc[q][h] : FA_NONE;
                    m[h] = s[h];
                }
                FA_REDUCE("v_max_f32_dpp", m);
#pragma unroll
                for (int h = 0; h < H; h++) {
                    w[h] = fa_exp2(s[h] - FA_LF(m[h], 63));
                }
#pragma unroll
                for (int h = 0; h < H; h++) {
                    *(__attribute__((address_space(1))) __half *) (rb + FA_HEAD(h)*64 + (o + (lane & 31)*2)) = __float2half(w[h]);
                }
                FA_REDUCE("v_add_f32_dpp", w);
                if (lane >= 62) { // both records get the largest score and the sum of the weights
                    const uint32_t e = lane & 1 ? o1 : o0;
#pragma unroll
                    for (int h = 0; h < H; h++) {
                        const uint32_t at = FA_HEAD(h);
                        *(__attribute__((address_space(1))) float *) (rb + (e + 512 + at*4)) = m[h];
                        *(__attribute__((address_space(1))) float *) (rb + (e + 544 + at*4)) = w[h];
                    }
                }
            };
            fa_each<0>(act, weights);
        }
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        __syncthreads();
        if (threadIdx.x == 0) {
            lu[0] = un;
            lu[1] = __hip_atomic_fetch_add(FA_ARG(cnt) + 1 + row, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        }
        __syncthreads();
        u = FA_U(lu[0]);
        if (FA_U(lu[1]) + 1 == (uint32_t) FA_L(nu, row >> 1)) {
            fa_factors(ka, row, FA_L(np, row >> 1), lm, wave, lane);
        }
        __syncthreads();
    }
#else
    NO_DEVICE_CODE;
#endif
}

// Sums of the values. The rows are cut into ng parts of equal cost; a wave has a quarter of the 256 values for all heads of a row
template <int H, bool CELLS = false>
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
        const uint32_t ns  = 2*(moe_sload<uint32_t>((moe_sptr) (uintptr_t) FA_ARG(np) + (size_t) (g*4)) & 0xFFFFu);
        const uint32_t s0  = at & 0xFFFFu, s1 = (uint32_t) se.y >> 16 == row ? (uint32_t) se.y & 0xFFFFu : ns;
        if (s0 >= s1) {
            continue;
        }
        float acc[8][H] = {};
        int pf = 0;
        {
            // of the half packs s0 .. s1 - 1: what is there (64 of them) and their blocks (8 of them)
            const uint32_t at0 = g*FA_ARG(LP)*2;
            uint32_t in = 0;
            moe_i4   id;
            auto infos  = [&](const uint32_t s) MOE_INL { in = moe_gload<uint32_t>((moe_gptr) FA_ARG(info) + (at0 + s + lane)*4); };
            auto blocks = [&](const uint32_t s) MOE_INL { id = moe_gload<moe_i4>((moe_gptr) FA_ARG(cells) + (size_t) ((at0 + s)*8 + lane)*16); };
            infos(s0);
            blocks(s0);
            uint32_t raw[32], act = FA_L(in, 0);
            auto issue = [&](const uint32_t i) MOE_INL { // of the half pack of act
                const moe_gptr vb = (moe_gptr) FA_ARG(v) + (size_t) (CELLS ? 0 : kv*512);
                if (CELLS || (act & FA_APART)) {
#pragma unroll
                    for (int b = 0; b < 32; b++) {
                        raw[b] = moe_gload<uint32_t>(vb + (size_t) (uint32_t) FA_L(id[b & 3], i*8 + (b >> 2))*(CELLS ? 512 : 1024) + off);
                    }
                } else {
#pragma unroll
                    for (int b = 0; b < 8; b++) {
                        const moe_gptr a = vb + (size_t) (uint32_t) FA_L(id.x, i*8 + b)*1024;
#pragma unroll
                        for (int c = 0; c < 4; c++) {
                            raw[b*4 + c] = moe_gload<uint32_t>(a + off + c*1024);
                        }
                    }
                }
            };
            issue(0);
            moe_sptr xp  = (moe_sptr) (uintptr_t) FA_ARG(rec) + (size_t) (row*FA_ARG(CAP) + FA_FIRST(act))*FA_REC;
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
                    act = FA_L(in, n & 63);
                    issue(n & 7);
                }
                if (wave == (n & 3)) { // weights of the half packs ahead to L2, up to 64 lines
                    asm volatile("" :: "v"(pf));
                    pf = moe_gload<int>((moe_gptr) (uintptr_t) xp + (size_t) (FA_PV*FA_REC) + lane*64);
                }
                auto query = [&](auto Q) MOE_INL {
                    constexpr int q = decltype(Q)::value;
#pragma unroll
                    for (int h = 0; h < H; h += 2) {
                        MOE_AFTER(xp, x0, x1, f);
                        if (h == H - 2) {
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
                for (int i = 0; i < 2*H; i++) {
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
                for (int i = 0; i < 8*H; i++) {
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
                    for (int h = 0; h < H/4; h++) { // 32 sums at a time, for lack of registers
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
            const uint32_t T = FA_ARG(T), nh = FA_ARG(nh);
            float * o = FA_ARG(y) + (size_t) ((g*8)*nh + kv*FA_ARG(hkv) + FA_ARG(h0))*256 + wave*64 + lane;
#pragma unroll
            for (uint32_t q = 0; q < 8; q++) {
                if (g*8 + q < T) {
#pragma unroll
                    for (int h = 0; h < H; h++) {
                        ((__attribute__((address_space(1))) float *) (o + FA_HEAD(h)*256))[q*nh*256] = acc[q][h];
                    }
                }
            }
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

#if defined(GGML_USE_HIP)
size_t ggml_cuda_fa_plan(ggml_cuda_fa_args & a, const int n_pool, char * mem) {
    a.G   = (a.T + 7)/8;
    a.CAP = std::min(FA_CAP, n_pool + 24);                 // blocks of the union and of the tails, eight to a record
    a.LP  = a.CAP < FA_CAP ? (n_pool + 8 + 15)/16 : FA_LP; // if they do not fit, a query has packs of its own
    a.ng  = FA_GROUPS;
    size_t at = 0;
    auto place = [&](const size_t n) { char * p = mem + at; at += GGML_PAD(n, 256); return p; };
    // sizes that depend on T only, or the pool would collect blocks as the context grows
    const size_t G = a.G;
    a.cells = (int32_t *)  place(G*FA_LP*16*16);
    a.bits  = (uint32_t *) place(G*FA_LP*16*4);
    a.info  = (uint32_t *) place(G*FA_LP*2*4);
    a.np    = (uint32_t *) place(G*4);
    a.start = (uint32_t *) place((a.ng + 1)*4);
    a.cnt   = (uint32_t *) place((1 + G*10)*4);
    a.qf    = place(G*2*FA_QS + 4096);
    a.part  = (float *) place((size_t) a.ng*2*4*4096*4);
    a.rec   = place((G*2*FA_CAP + 128)*FA_REC);
    a.hkv   = a.nh/2;
    a.h0    = 0;
    a.qf2   = nullptr;
    if (a.hkv > 8) {
        a.start2 = (uint32_t *) place((a.ng + 1)*4);
        a.cnt2   = (uint32_t *) place((1 + G*10)*4);
        a.qf2    = place(G*2*FA_QS + 4096);
    }
    return at;
}

size_t ggml_cuda_fa_plan_cells(ggml_cuda_fa_args & a, char * mem) {
    const size_t n = ggml_cuda_fa_plan(a, 1 << 20, mem);
    GGML_ASSERT(a.LP == FA_LP && a.CAP == FA_CAP && a.nh == 16 && !a.qf2);
    return n;
}

void ggml_cuda_fa_run_cells(const ggml_cuda_fa_args & a, cudaStream_t stream) {
    fa_pack_cells<<<a.G, 512, 0, stream>>>(a);
    fa_query<8><<<dim3(std::max((a.T + 3)/4, a.ng/4 + 1)), 256, 0, stream>>>(a);
    fa_scores<8, true><<<FA_GROUPS, 256, 0, stream>>>(a);
    fa_values<8, true><<<a.ng, 256, 0, stream>>>(a);
}

void ggml_cuda_fa_run(const ggml_cuda_fa_args & a, cudaStream_t stream) {
    fa_pack<<<a.G, 512, 0, stream>>>(a);
    const dim3 nq(std::max((a.T + 3)/4, a.ng/4 + 1));
    ggml_cuda_fa_args b = a; // the other four heads of each KV head
    b.h0    = 8;
    b.qf    = a.qf2;
    b.start = a.start2;
    b.cnt   = a.cnt2;
    fa_query<8><<<nq, 256, 0, stream>>>(a);
    if (a.qf2) {
        fa_query<4><<<nq, 256, 0, stream>>>(b); // before any output: that may lie on the queries
    }
    fa_scores<8><<<FA_GROUPS, 256, 0, stream>>>(a);
    fa_values<8><<<a.ng, 256, 0, stream>>>(a);
    if (a.qf2) {
        fa_scores<4><<<FA_GROUPS, 256, 0, stream>>>(b);
        fa_values<4><<<a.ng, 256, 0, stream>>>(b);
    }
}
#endif
