#pragma once

// persistent decode kernel for gfx906: one launch per card runs a whole token graph

#include "gcn-nsp.cuh"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cstdint>

#define VM_NTH 512           // threads per block, one block per CU
#define VM_LDS (56*1024)
#define VM_NPM 64            // slots for the partial sums of one row
#define VM_APC 256           // attention positions per LDS chunk

#define VM_G __attribute__((address_space(1)))
#define VM_C __attribute__((address_space(4)))

typedef uint32_t vm_u4 __attribute__((ext_vector_type(4)));
typedef float    vm_f4 __attribute__((ext_vector_type(4)));

struct vm_bar {
    uint32_t cnt[2];
    uint32_t gen;
    uint32_t pad[13];
};

enum vm_opcode : uint32_t {
    VM_NORM = 1,   // [rms scale] [*mul | silu*mul] [+res] -> [f32] [partial sums] [q8] [host]
    VM_MV_Q4K,     // repacked Q4_K matvec -> f32 segments or host
    VM_RECV3,      // host chunks of 3 floats -> f32 segments
    VM_RECVQ,      // host q8 chunks -> q8 planes
    VM_QKPREP,     // q/k norm, rope, kv store
    VM_ATTN,       // online softmax partials per block
    VM_ATTN_OUT,   // combine partials, *sigmoid(gate) -> q8 [host]
};

enum vm_flag : uint32_t {
    VM_F_GLU  = 1,
    VM_F_SOFT = 2,   // logits: a*x, b*x, tanh, c*x
};

struct vm_ins {
    uint32_t op;
    uint32_t bar;        // grid barrier after the op
    uint32_t hop;        // host exchange number, 0 = none
    uint32_t flags;
    int32_t  n[8];
    float    f[4];
    uint64_t p[10];
    int32_t  seg_end[4]; // cumulative rows of the output segments
    uint64_t seg_y[4];
};

struct vm_args {
    vm_bar *       bar;
    const vm_ins * prog;
    uint32_t *     abort;  // host flag
    uint64_t *     prof;   // clock after every instruction of block 0
    uint32_t       k0;     // barrier generation before the launch
    uint32_t       tok0;
    int32_t        n;
};

// ---------------------------------------------------------------- helpers

template <class P> static __device__ __forceinline__ P vm_sptr(P p) {
    const uint64_t a  = (uint64_t) p;
    const uint32_t lo = __builtin_amdgcn_readfirstlane((uint32_t) a);
    const uint32_t hi = __builtin_amdgcn_readfirstlane((uint32_t) (a >> 32));
    return (P) (((uint64_t) hi << 32) | lo);
}

static __device__ __forceinline__ uint32_t vm_s_add(uint32_t * p, uint32_t v) {
    uint32_t r = __builtin_amdgcn_readfirstlane(v);
    asm volatile("s_atomic_add %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)" : "+s"(r) : "s"(p) : "memory");
    return r;
}

static __device__ __forceinline__ uint32_t vm_s_ld(const uint32_t * p) {
    uint32_t r;
    asm volatile("s_load_dword %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)" : "=s"(r) : "s"(p) : "memory");
    return r;
}

static __device__ __forceinline__ void vm_s_st2(uint32_t * p0, uint32_t v0, uint32_t * p1, uint32_t v1) {
    asm volatile("s_store_dword %0, %1, 0x0 glc\n\ts_store_dword %2, %3, 0x0 glc\n\ts_waitcnt lgkmcnt(0)" ::
                 "s"((uint32_t) __builtin_amdgcn_readfirstlane(v0)), "s"(p0),
                 "s"((uint32_t) __builtin_amdgcn_readfirstlane(v1)), "s"(p1) : "memory");
}

// A program needs all its blocks on all cards at the same time. The blocks report their arrival and the host decides: start,
// or leave the cards to other programs and try again later. Blocks that wait for the rest would starve them.
struct vm_gate {
    uint32_t *       cnt;     // arrivals on this card, null: no gate
    uint32_t *       here;    // host: the last launch that arrived completely
    const uint32_t * go;      // host: 2*launch + decision
    uint32_t         last;    // cnt after the last arrival of this launch
    uint32_t         seq;     // number of the launch
};

static __device__ __forceinline__ bool vm_enter(const vm_gate & G, uint32_t * lds) {
    if (G.cnt == nullptr) {
        return true;
    }
    if (threadIdx.x < 64) {
        const uint32_t n = vm_s_add(vm_sptr(G.cnt), 1) + 1;
        if (n == G.last && threadIdx.x == 0) {
            *(VM_G volatile uint32_t *) G.here = G.seq;
        }
        uint32_t v = 0;
        for (uint32_t spin = 0; spin < (1u << 25); spin++) {
            v = __builtin_amdgcn_readfirstlane(*(const VM_G volatile uint32_t *) G.go);
            if ((v >> 1) == G.seq) {
                break;
            }
        }
        if (threadIdx.x == 0) {
            *lds = v;
        }
    }
    __syncthreads();
    const uint32_t v = *lds;
    __syncthreads();
    return v == 2*G.seq + 1;
}

// waits until every block of the grid has arrived, then drops L1
static __device__ __forceinline__ void vm_gbar(vm_bar * st, uint32_t k) {
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t * c = vm_sptr(&st->cnt[k & 1]);
        uint32_t * g = vm_sptr(&st->gen);
        if (vm_s_add(c, 1) == gridDim.x - 1) {
            vm_s_st2(c, 0, g, k);
        } else {
            while ((int32_t) (vm_s_ld(g) - k) < 0) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();
}

template <int C> static __device__ __forceinline__ uint32_t vm_dpp(uint32_t x) {
    return __builtin_amdgcn_update_dpp(0u, x, C, 0xF, 0xF, true);
}
template <int C> static __device__ __forceinline__ float vm_dppf(float x) {
    return __uint_as_float(vm_dpp<C>(__float_as_uint(x)));
}

static __device__ __forceinline__ float vm_sum16(float x) {
    x += vm_dppf<0x128>(x);
    x += vm_dppf<0x124>(x);
    x += vm_dppf<0x4E>(x);
    x += vm_dppf<0xB1>(x);
    return x;
}
static __device__ __forceinline__ float vm_swap16(float x) {
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x401F)); // lane ^ 16
}
static __device__ __forceinline__ float vm_max16(float x) {
    x = fmaxf(x, vm_dppf<0x128>(x));
    x = fmaxf(x, vm_dppf<0x124>(x));
    x = fmaxf(x, vm_dppf<0x4E>(x));
    x = fmaxf(x, vm_dppf<0xB1>(x));
    return x;
}
static __device__ __forceinline__ float vm_max8(float x) {
    x = fmaxf(x, vm_dppf<0x141>(x));
    x = fmaxf(x, vm_dppf<0x4E>(x));
    x = fmaxf(x, vm_dppf<0xB1>(x));
    return x;
}
static __device__ __forceinline__ int vm_isum8(int x) {
    x += (int) vm_dpp<0x141>((uint32_t) x);
    x += (int) vm_dpp<0x4E>((uint32_t) x);
    x += (int) vm_dpp<0xB1>((uint32_t) x);
    return x;
}
static __device__ __forceinline__ float vm_lane(float x, int l) {
    return __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(x), l));
}
static __device__ __forceinline__ float vm_sum64(float x) {
    x = vm_sum16(x);
    return vm_lane(x, 0) + vm_lane(x, 16) + vm_lane(x, 32) + vm_lane(x, 48);
}

static __device__ __forceinline__ __amdgpu_buffer_rsrc_t vm_rsrc(uint64_t p, uint32_t bytes) {
    return __builtin_amdgcn_make_buffer_rsrc((void *) vm_sptr((void *) p), (short) 0, bytes, 0x00027000);
}

#define VM_DOT4(d, w, a)  asm("v_dot4_i32_i8 %0, %1, %2, %0" : "+v"(d) : "v"(w), "v"(a))
#define VM_DOT4Z(d, w, a) asm("v_dot4_i32_i8 %0, %1, %2, 0" : "=v"(d) : "v"(w), "v"(a))

static __device__ __forceinline__ float vm_h2f(uint32_t h) { return __half2float(__ushort_as_half((unsigned short) h)); }
static __device__ __forceinline__ uint32_t vm_f2h(float f) { return __half_as_ushort(__float2half(f)); }

// ---------------------------------------------------------------- host exchange: 16-byte chunks, the last word is the token

static __device__ __forceinline__ vm_u4 vm_ld16(uint64_t p) {
    vm_u4 r;
    asm volatile("global_load_dwordx4 %0, %1, off glc slc\n\ts_waitcnt vmcnt(0)" : "=v"(r) : "v"(p) : "memory");
    return r;
}
static __device__ __forceinline__ void vm_st16(uint64_t p, vm_u4 v) { // the next instruction must not write the data registers yet
    asm volatile("global_store_dwordx4 %0, %1, off glc slc\n\ts_nop 0" :: "v"(p), "v"(v) : "memory");
}

static __device__ __forceinline__ vm_u4 vm_poll(uint64_t p, uint32_t tok, uint32_t * abort) {
    vm_u4    r    = vm_ld16(p);
    uint32_t spin = 0;
    while (r.w != tok) {
        if ((++spin & 1023) == 0) {
            VM_G volatile uint32_t * a = (VM_G volatile uint32_t *) abort;
            if (spin >= (16u << 20)) {
                *a = tok;
            }
            if (*a != 0) {
                break;
            }
        }
        r = vm_ld16(p);
    }
    return r;
}

// v: 4 elements per lane, e: index of the 4-group inside the slice; 8 lanes make a q8 block of 32
static __device__ __forceinline__ void vm_emit_q(const VM_C vm_ins & I, vm_f4 v, int e, bool ok, uint32_t tok,
                                                 uint64_t xq, uint64_t xs, uint64_t host, int half, int sb0) {
    float a = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    a = vm_max8(ok ? a : 0.0f);
    const float d  = a/127.0f;
    const bool  nz = a != 0.0f && ok;
    const int   q0 = nz ? (int) roundf(v.x/d) : 0;
    const int   q1 = nz ? (int) roundf(v.y/d) : 0;
    const int   q2 = nz ? (int) roundf(v.z/d) : 0;
    const int   q3 = nz ? (int) roundf(v.w/d) : 0;
    const uint32_t q  = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((uint32_t) (q3 & 0xFF) << 24);
    const int      s  = vm_isum8(q0 + q1 + q2 + q3);
    const uint32_t hs = vm_f2h(d) | (vm_f2h(d*s) << 16);
    const int j = e & 7, sb = sb0 + (e >> 3);
    if (ok) {
        *(VM_G uint32_t *) (xq + (j < 4 ? 0 : half) + sb*16 + (j & 3)*4) = q;
        if (j == 0) {
            *(VM_G uint32_t *) (xs + sb*4) = hs;
        }
    }
    if (host) {
        const uint32_t a1 = vm_dpp<0x101>(q); // from lane + 1
        const uint32_t a2 = vm_dpp<0x102>(q); // from lane + 2
        if (ok && (j == 0 || j == 3 || j == 6)) {
            vm_st16(host + ((e >> 3)*3 + j/3)*16, (vm_u4) { q, a1, j == 6 ? hs : a2, tok });
        }
    }
}

// ---------------------------------------------------------------- VM_NORM
// n: 0 elements per row, 1 rows, 2 K/2 (second q8 plane), 3 first q8 block; f: 0 eps
// p: 0 x, 1 mul, 2 res, 3 out, 4 part_in, 5 part_out, 6 xq, 7 xs, 8 host

static __device__ __forceinline__ void vm_op_norm(const VM_C vm_ins & I, int bi, int nb, uint32_t tok) {
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), lane = threadIdx.x & 63;
    const int n = I.n[0], nw = (n + 255) >> 8, total = nw*I.n[1];
    const uint64_t px = I.p[0], pm = I.p[1], pr = I.p[2], po = I.p[3], pi = I.p[4], pp = I.p[5];
    for (int W = bi + nb*wave; W < total; W += nb*(VM_NTH/64)) {
        const int  t = W/nw, w = W - t*nw, e = w*64 + lane;
        const bool ok = e*4 < n;
        const uint64_t eo = (uint64_t) (t*(n >> 2) + (ok ? e : 0))*16;
        vm_f4 v = *(const VM_G vm_f4 *) (px + eo);
        if (!ok) {
            v = (vm_f4) { 0.0f, 0.0f, 0.0f, 0.0f };
        }
        if (pi) {
            const float s     = vm_sum64(lane < nw ? *(const VM_G float *) (pi + (t*VM_NPM + (lane < nw ? lane : 0))*4) : 0.0f);
            const float scale = rsqrtf(s/n + I.f[0]);
            v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
        }
        if (I.flags & VM_F_GLU) {
            const vm_f4 m = *(const VM_G vm_f4 *) (pm + eo);
            v.x = m.x*(v.x/(1.0f + expf(-v.x)));
            v.y = m.y*(v.y/(1.0f + expf(-v.y)));
            v.z = m.z*(v.z/(1.0f + expf(-v.z)));
            v.w = m.w*(v.w/(1.0f + expf(-v.w)));
        } else if (pm) {
            v *= *(const VM_G vm_f4 *) (pm + (uint64_t) (ok ? e : 0)*16);
        }
        if (pr) {
            v += *(const VM_G vm_f4 *) (pr + eo);
        }
        if (po && ok) {
            *(VM_G vm_f4 *) (po + eo) = v;
        }
        if (pp) {
            const float s = vm_sum64(ok ? v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w : 0.0f);
            if (lane == 0) {
                *(VM_G float *) (pp + (t*VM_NPM + w)*4) = s;
            }
        }
        if (I.p[6]) {
            vm_emit_q(I, v, e, ok, tok, I.p[6], I.p[7], I.p[8], I.n[2], I.n[3]);
        }
    }
}

// ---------------------------------------------------------------- VM_MV_Q4K
// n: 0 rows, 1 K, 2 rows per LDS pass; p: 0 weights, 1 sm offset, 2 dd offset, 3 xq, 4 xs, 5 host

static __device__ __forceinline__ void vm_op_mv_q4k(const VM_C vm_ins & I, uint8_t * lds, int bi, int nb, uint32_t tok) {
    constexpr int P = 4;
    const int tid = threadIdx.x, qw = tid >> 4, l = tid & 15;
    const int rows = I.n[0], K = I.n[1], cap = I.n[2];
    const int nsub = K >> 5, G = nsub >> 4, nsp = ggml_cuda_repack_nsp(nsub), nsup = nsub >> 3;
    const uint64_t host = I.p[5];

    uint8_t  * xl   = lds;
    uint32_t * xs   = (uint32_t *) (lds + K);
    float    * part = (float *) (lds + K + nsub*4);

    __syncthreads();
    for (int i = tid; i < K/16; i += VM_NTH) {
        ((vm_u4 *) xl)[i] = ((const VM_G vm_u4 *) I.p[3])[i];
    }
    for (int i = tid; i < nsub; i += VM_NTH) {
        xs[i] = ((const VM_G uint32_t *) I.p[4])[i];
    }
    __syncthreads();

    // chunks of 3 rows go to the host, single rows to memory
    const int gran = host ? 3 : 1;
    const int nu   = (rows + gran - 1)/gran;
    const int ra0  = (int) ((int64_t) nu*bi/nb)*gran;
    const int ra1  = min((int) ((int64_t) nu*(bi + 1)/nb)*gran, rows);

    const auto Rn = vm_rsrc(I.p[0], (uint32_t) rows*nsp*16);
    const auto Rs = vm_rsrc(I.p[0] + I.p[1], (uint32_t) rows*nsp*2);
    const auto Rd = vm_rsrc(I.p[0] + I.p[2], (uint32_t) rows*nsup*4);
    const int dr = 32/G, dc = 32%G;

    for (int r0 = ra0; r0 < ra1; r0 += cap) {
        const int nr = min(cap, ra1 - r0), ns = (nr*G + 31) >> 5;
        int row = qw/G, col = qw%G;
        vm_u4    w[P];
        uint32_t sm[P], dd[P];
        int      rr[P], cc[P];
        auto load = [&](int p) {
            const bool     ok = row < nr;
            const uint32_t sb = (uint32_t) (r0 + row)*nsp + col*16 + l;
            const uint32_t sd = (uint32_t) (r0 + row)*nsup + col*2 + (l >> 3);
            w[p]  = __builtin_bit_cast(vm_u4, __builtin_amdgcn_raw_buffer_load_b128(Rn, ok ? sb*16 : 0xFFFFFF00u, 0, 3));
            sm[p] = __builtin_amdgcn_raw_buffer_load_b16(Rs, ok ? sb*2 : 0xFFFFFF00u, 0, 0);
            dd[p] = __builtin_amdgcn_raw_buffer_load_b32(Rd, ok ? sd*4 : 0xFFFFFF00u, 0, 0);
            rr[p] = row;
            cc[p] = col;
            col += dc;
            row += dr;
            if (col >= G) {
                col -= G;
                row++;
            }
        };
        auto comp = [&](int p) {
            const int      sb = cc[p]*16 + l;
            const vm_u4    a  = ((const vm_u4 *) xl)[sb], b = ((const vm_u4 *) (xl + K/2))[sb];
            const uint32_t s  = xs[sb];
            const float dx = vm_h2f(s & 0xFFFF), sx = vm_h2f(s >> 16);
            const float ds = vm_h2f(dd[p] & 0xFFFF)*(float) (sm[p] & 0xFF);
            const float dm = vm_h2f(dd[p] >> 16)*(float) ((sm[p] >> 8) & 0xFF);
            int t;
            VM_DOT4Z(t, w[p].x & 0x0F0F0F0Fu, a.x); VM_DOT4(t, (w[p].x >> 4) & 0x0F0F0F0Fu, b.x);
            VM_DOT4 (t, w[p].y & 0x0F0F0F0Fu, a.y); VM_DOT4(t, (w[p].y >> 4) & 0x0F0F0F0Fu, b.y);
            VM_DOT4 (t, w[p].z & 0x0F0F0F0Fu, a.z); VM_DOT4(t, (w[p].z >> 4) & 0x0F0F0F0Fu, b.z);
            VM_DOT4 (t, w[p].w & 0x0F0F0F0Fu, a.w); VM_DOT4(t, (w[p].w >> 4) & 0x0F0F0F0Fu, b.w);
            const float v = vm_sum16(ds*dx*(float) t - dm*sx);
            if (l == 0 && rr[p] < nr) {
                part[rr[p]*G + cc[p]] = v;
            }
        };
#pragma unroll
        for (int p = 0; p < P; p++) {
            load(p);
        }
        for (int s = 0; s < ns; s += P) {
#pragma unroll
            for (int p = 0; p < P; p++) {
                comp(p);
                load(p);
            }
        }
        __syncthreads();

        auto row_sum = [&](int r) {
            float v = 0.0f;
            for (int c = 0; c < G; c++) {
                v += part[r*G + c];
            }
            if (I.flags & VM_F_SOFT) {
                v *= I.f[0];
                v *= I.f[1];
                v  = tanhf(v);
                v *= I.f[2];
            }
            return v;
        };
        if (host) {
            for (int c = tid; c*3 < nr; c += VM_NTH) {
                float v[3];
#pragma unroll
                for (int i = 0; i < 3; i++) {
                    v[i] = c*3 + i < nr ? row_sum(c*3 + i) : 0.0f;
                }
                vm_st16(host + (uint64_t) (r0/3 + c)*16,
                        (vm_u4) { __float_as_uint(v[0]), __float_as_uint(v[1]), __float_as_uint(v[2]), tok });
            }
        } else {
            for (int r = tid; r < nr; r += VM_NTH) {
                const int g = r0 + r;
                const int e0 = I.seg_end[0], e1 = I.seg_end[1], e2 = I.seg_end[2];
                const uint64_t y = g < e0 ? I.seg_y[0] : g < e1 ? I.seg_y[1] : g < e2 ? I.seg_y[2] : I.seg_y[3];
                const int      b = g < e0 ? 0 : g < e1 ? e0 : g < e2 ? e1 : e2;
                *(VM_G float *) (y + (uint64_t) (g - b)*4) = row_sum(r);
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------- VM_RECV3
// n: 0 rows, 1 block rotation; p: 0 host

static __device__ __forceinline__ void vm_op_recv3(const VM_C vm_ins & I, int bi, int nb, uint32_t tok, uint32_t * abort) {
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), lane = threadIdx.x & 63;
    const int rows = I.n[0], nch = (rows + 2)/3, nw = (nch + 63) >> 6;
    int b = bi - I.n[1];
    if (b < 0) {
        b += nb;
    }
    for (int W = b + nb*wave; W < nw; W += nb*(VM_NTH/64)) {
        const uint64_t host = I.p[0] + (uint64_t) W*64*16;
        if (lane == 0) {
            vm_poll(host, tok, abort);
        }
        const int c = W*64 + lane;
        if (c < nch) {
            const vm_u4 d = vm_poll(host + lane*16, tok, abort);
            const uint32_t v[3] = { d.x, d.y, d.z };
#pragma unroll
            for (int i = 0; i < 3; i++) {
                const int g = c*3 + i;
                if (g < rows) {
                    const int e0 = I.seg_end[0], e1 = I.seg_end[1], e2 = I.seg_end[2];
                    const uint64_t y = g < e0 ? I.seg_y[0] : g < e1 ? I.seg_y[1] : g < e2 ? I.seg_y[2] : I.seg_y[3];
                    const int      o = g < e0 ? 0 : g < e1 ? e0 : g < e2 ? e1 : e2;
                    *(VM_G uint32_t *) (y + (uint64_t) (g - o)*4) = v[i];
                }
            }
        }
    }
}

// ---------------------------------------------------------------- VM_RECVQ
// n: 0 q8 blocks, 1 block rotation, 2 K/2, 3 first q8 block; p: 0 host, 1 xq, 2 xs

static __device__ __forceinline__ void vm_op_recvq(const VM_C vm_ins & I, int bi, int nb, uint32_t tok, uint32_t * abort) {
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), lane = threadIdx.x & 63;
    const int nch = I.n[0]*3, nw = (nch + 63) >> 6;
    int b = bi - I.n[1];
    if (b < 0) {
        b += nb;
    }
    for (int W = b + nb*wave; W < nw; W += nb*(VM_NTH/64)) {
        const uint64_t host = I.p[0] + (uint64_t) W*64*16;
        if (lane == 0) {
            vm_poll(host, tok, abort);
        }
        const int c = W*64 + lane;
        if (c < nch) {
            const vm_u4    d  = vm_poll(host + lane*16, tok, abort);
            const int      sb = I.n[3] + c/3, j = (c%3)*3;
            const uint64_t lo = I.p[1] + sb*16, hi = lo + I.n[2];
            const uint32_t v[3] = { d.x, d.y, d.z };
#pragma unroll
            for (int i = 0; i < 3; i++) {
                const int      k = j + i;
                const uint64_t a = k < 4 ? lo + k*4 : k < 8 ? hi + (k - 4)*4 : I.p[2] + sb*4;
                *(VM_G uint32_t *) a = v[i];
            }
        }
    }
}

// ---------------------------------------------------------------- VM_QKPREP
// n: 0 head size, 1 q heads, 2 kv heads, 3 kv row stride, 4 kv head stride; f: 0 eps, 1 theta_scale, 2 freq_scale
// p: 0 q, 1 k, 2 v, 3 q_norm, 4 k_norm, 5 q out, 6 cache_k, 7 cache_v, 8 row index (i64), 9 pos (0: no rope)

static __device__ __forceinline__ void vm_op_qkprep(const VM_C vm_ins & I, int bi, int nb) {
    const int l = threadIdx.x & 15;
    const int D = I.n[0], nq = I.n[1], nk = I.n[2];
    for (int u = bi + nb*(threadIdx.x >> 4); u < nq + 2*nk; u += nb*32) {
        const bool     isq = u < nq, isk = !isq && u < nq + nk;
        const int      h   = isq ? u : isk ? u - nq : u - nq - nk;
        const uint64_t src = isq ? I.p[0] : isk ? I.p[1] : I.p[2];
        float x[8];
        {
            const vm_f4 a = ((const VM_G vm_f4 *) (src + (uint64_t) h*D*4))[2*l];
            const vm_f4 b = ((const VM_G vm_f4 *) (src + (uint64_t) h*D*4))[2*l + 1];
            x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w; x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
        }
        if (isq || isk) {
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                s += x[i]*x[i];
            }
            const float    scale = rsqrtf(vm_sum16(s)/D + I.f[0]);
            const uint64_t wn    = isq ? I.p[3] : I.p[4];
            const vm_f4 a = ((const VM_G vm_f4 *) wn)[2*l];
            const vm_f4 b = ((const VM_G vm_f4 *) wn)[2*l + 1];
            const float m[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
#pragma unroll
            for (int i = 0; i < 8; i++) {
                x[i] = scale*x[i]*m[i];
            }
            if (I.p[9]) {
                const int pos = *(const VM_G int32_t *) I.p[9];
#pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    const float th = pos*powf(I.f[1], (l*8 + i)/2.0f)*I.f[2];
                    const float c = cosf(th), sn = sinf(th);
                    const float x0 = x[i], x1 = x[i + 1];
                    x[i]     = x0*c - x1*sn;
                    x[i + 1] = x0*sn + x1*c;
                }
            }
        }
        if (isq) {
            VM_G vm_f4 * o = (VM_G vm_f4 *) (I.p[5] + (uint64_t) h*D*4);
            o[2*l]     = (vm_f4) { x[0], x[1], x[2], x[3] };
            o[2*l + 1] = (vm_f4) { x[4], x[5], x[6], x[7] };
        } else {
            const int64_t  idx = *(const VM_G int64_t *) I.p[8];
            const uint64_t o   = (isk ? I.p[6] : I.p[7]) + idx*I.n[3] + (uint64_t) h*I.n[4];
            ((VM_G vm_u4 *) o)[l] = (vm_u4) { vm_f2h(x[0]) | (vm_f2h(x[1]) << 16), vm_f2h(x[2]) | (vm_f2h(x[3]) << 16),
                                              vm_f2h(x[4]) | (vm_f2h(x[5]) << 16), vm_f2h(x[6]) | (vm_f2h(x[7]) << 16) };
        }
    }
}

// ---------------------------------------------------------------- VM_ATTN
// 16 q heads per kv head, head size 128; every block takes one kv head and a range of positions
// n: 0 n_kv, 1 kv heads, 2 row stride, 3 head stride; f: 0 scale
// p: 0 q, 1 k, 2 v, 3 mask (f16), 4 acc[kvh][block][16][128], 5 {max, sum}[kvh][block][16]

static __device__ __forceinline__ void vm_h8(vm_u4 a, float * x) {
    x[0] = vm_h2f(a.x & 0xFFFF); x[1] = vm_h2f(a.x >> 16);
    x[2] = vm_h2f(a.y & 0xFFFF); x[3] = vm_h2f(a.y >> 16);
    x[4] = vm_h2f(a.z & 0xFFFF); x[5] = vm_h2f(a.z >> 16);
    x[6] = vm_h2f(a.w & 0xFFFF); x[7] = vm_h2f(a.w >> 16);
}

static __device__ __forceinline__ void vm_op_attn(const VM_C vm_ins & I, uint8_t * lds, int bi, int nb) {
    constexpr int P = 4, QH = 16, D = 128;
    const int tid = threadIdx.x, l = tid & 15, qw = tid >> 4, wave = tid >> 6, rj = qw & 3;
    const int nk = I.n[1], nbh = nb/nk, kvh = bi%nk, bj = bi/nk;
    if (bj >= nbh) {
        return;
    }
    const int nkv = I.n[0], p0 = (int) ((int64_t) nkv*bj/nbh), p1 = (int) ((int64_t) nkv*(bj + 1)/nbh);
    const uint64_t kb = I.p[1] + (uint64_t) kvh*I.n[3], vb = I.p[2] + (uint64_t) kvh*I.n[3];
    const uint32_t rs = I.n[2];

    float * Q  = (float *) lds;                   // [16][128]
    float * sc = (float *) (lds + 8*1024);        // [VM_APC][16]
    float * mw = (float *) (lds + 24*1024);       // [8 waves][16]
    float * rl = (float *) (lds + 24*1024 + 512); // [16] rescale of the accumulators
    float * rd = (float *) (lds + 8*1024);        // [4][16][128] final reduction, reuses sc

    __syncthreads();
    ((vm_f4 *) Q)[tid] = ((const VM_G vm_f4 *) (I.p[0] + (uint64_t) kvh*QH*D*4))[tid];

    float acc[4][8];
#pragma unroll
    for (int h = 0; h < 4; h++) {
#pragma unroll
        for (int d = 0; d < 8; d++) {
            acc[h][d] = 0.0f;
        }
    }
    float M = -1e30f, S = 0.0f; // head l, equal in every quarter-wave
    __syncthreads();

    for (int c0 = p0; c0 < p1; c0 += VM_APC) {
        const int np = min(VM_APC, p1 - c0);
        {   // scores: wave & 3 selects 4 heads, 8 quarter-waves share the positions of a head group
            const int hg = wave & 3;
            float q[4][8];
#pragma unroll
            for (int h = 0; h < 4; h++) {
                const vm_f4 a = ((const vm_f4 *) Q)[(hg*4 + h)*32 + 2*l], b = ((const vm_f4 *) Q)[(hg*4 + h)*32 + 2*l + 1];
                q[h][0] = a.x; q[h][1] = a.y; q[h][2] = a.z; q[h][3] = a.w;
                q[h][4] = b.x; q[h][5] = b.y; q[h][6] = b.z; q[h][7] = b.w;
            }
            vm_u4 k[P];
            float m[P];
            int   ps[P];
            int   s = (wave >> 2)*4 + rj;
            auto load = [&](int p) {
                const int pos = c0 + (s < np ? s : 0);
                k[p]  = ((const VM_G vm_u4 *) (kb + (uint64_t) pos*rs))[l];
                m[p]  = vm_h2f(((const VM_G uint16_t *) I.p[3])[pos]);
                ps[p] = s;
                s += 8;
            };
            auto comp = [&](int p) {
                float x[8], r[4];
                vm_h8(k[p], x);
#pragma unroll
                for (int h = 0; h < 4; h++) {
                    float a = q[h][0]*x[0];
#pragma unroll
                    for (int d = 1; d < 8; d++) {
                        a += q[h][d]*x[d];
                    }
                    r[h] = vm_sum16(a)*I.f[0] + m[p];
                }
                if (l == 0 && ps[p] < np) {
                    ((vm_f4 *) sc)[ps[p]*4 + hg] = (vm_f4) { r[0], r[1], r[2], r[3] };
                }
            };
            const int ns = (np + 7) >> 3;
#pragma unroll
            for (int p = 0; p < P; p++) {
                load(p);
            }
            for (int i = 0; i < ns; i += P) {
#pragma unroll
                for (int p = 0; p < P; p++) {
                    comp(p);
                    load(p);
                }
            }
        }
        __syncthreads();
        // largest score of the chunk per head (lane l = head l)
        float mx = -1e30f;
        for (int s = qw; s < np; s += 32) {
            mx = fmaxf(mx, sc[s*16 + l]);
        }
        mx = fmaxf(mx, vm_swap16(mx));
        mx = fmaxf(mx, __shfl_xor(mx, 32));
        if ((qw & 3) == 0) {
            mw[wave*16 + l] = mx;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; i++) {
            mx = fmaxf(mx, mw[i*16 + l]);
        }
        const float ref = fmaxf(M, mx), resc = expf(M - ref);
        M = ref;
        __syncthreads();
        float sw = 0.0f;
        for (int s = qw; s < np; s += 32) {
            const float e = expf(sc[s*16 + l] - ref);
            sc[s*16 + l] = e;
            sw += e;
        }
        sw += vm_swap16(sw);
        sw += __shfl_xor(sw, 32);
        if ((qw & 3) == 0) {
            mw[wave*16 + l] = sw;
        }
        if (tid < 16) {
            rl[l] = resc;
        }
        __syncthreads();
        sw = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            sw += mw[i*16 + l];
        }
        S = S*resc + sw;
        {   // values: a wave takes a position, its row rj heads 4*rj..4*rj+3
            const vm_f4 r4 = ((const vm_f4 *) rl)[rj];
#pragma unroll
            for (int d = 0; d < 8; d++) {
                acc[0][d] *= r4.x; acc[1][d] *= r4.y; acc[2][d] *= r4.z; acc[3][d] *= r4.w;
            }
            vm_u4 v[P];
            int   ps[P];
            int   s = wave;
            auto load = [&](int p) {
                const int pos = c0 + (s < np ? s : 0);
                v[p]  = ((const VM_G vm_u4 *) (vb + (uint64_t) pos*rs))[l];
                ps[p] = s;
                s += 8;
            };
            auto comp = [&](int p) {
                float x[8];
                vm_h8(v[p], x);
                vm_f4 w = ((const vm_f4 *) sc)[(ps[p] < np ? ps[p] : 0)*4 + rj];
                if (ps[p] >= np) {
                    w = (vm_f4) { 0.0f, 0.0f, 0.0f, 0.0f };
                }
#pragma unroll
                for (int d = 0; d < 8; d++) {
                    acc[0][d] += w.x*x[d]; acc[1][d] += w.y*x[d]; acc[2][d] += w.z*x[d]; acc[3][d] += w.w*x[d];
                }
            };
            const int ns = (np + 7) >> 3;
#pragma unroll
            for (int p = 0; p < P; p++) {
                load(p);
            }
            for (int i = 0; i < ns; i += P) {
#pragma unroll
                for (int p = 0; p < P; p++) {
                    comp(p);
                    load(p);
                }
            }
        }
        __syncthreads();
    }

    // sum over the waves, pairwise so that the order is fixed
#pragma unroll
    for (int half = 4; half >= 1; half >>= 1) {
        if (wave >= half && wave < 2*half) {
#pragma unroll
            for (int h = 0; h < 4; h++) {
                vm_f4 * o = (vm_f4 *) (rd + ((wave - half)*QH + rj*4 + h)*D + l*8);
                o[0] = (vm_f4) { acc[h][0], acc[h][1], acc[h][2], acc[h][3] };
                o[1] = (vm_f4) { acc[h][4], acc[h][5], acc[h][6], acc[h][7] };
            }
        }
        __syncthreads();
        if (wave < half) {
#pragma unroll
            for (int h = 0; h < 4; h++) {
                const vm_f4 * o = (const vm_f4 *) (rd + (wave*QH + rj*4 + h)*D + l*8);
                const vm_f4 a = o[0], b = o[1];
                acc[h][0] += a.x; acc[h][1] += a.y; acc[h][2] += a.z; acc[h][3] += a.w;
                acc[h][4] += b.x; acc[h][5] += b.y; acc[h][6] += b.z; acc[h][7] += b.w;
            }
        }
        __syncthreads();
    }
    const int pi = kvh*nbh + bj;
    if (wave == 0) {
#pragma unroll
        for (int h = 0; h < 4; h++) {
            VM_G vm_f4 * o = (VM_G vm_f4 *) (I.p[4] + ((uint64_t) (pi*QH + rj*4 + h)*D + l*8)*4);
            o[0] = (vm_f4) { acc[h][0], acc[h][1], acc[h][2], acc[h][3] };
            o[1] = (vm_f4) { acc[h][4], acc[h][5], acc[h][6], acc[h][7] };
        }
    }
    if (tid < 16) {
        ((VM_G float *) I.p[5])[(pi*QH + l)*2]     = M;
        ((VM_G float *) I.p[5])[(pi*QH + l)*2 + 1] = S;
    }
}

// ---------------------------------------------------------------- VM_ATTN_OUT
// n: 0 q heads, 1 kv heads, 2 K/2, 3 first q8 block; p: 0 acc, 1 {max, sum}, 2 gate, 3 f32 out, 6 xq, 7 xs, 8 host

static __device__ __forceinline__ void vm_op_attn_out(const VM_C vm_ins & I, uint8_t * lds, int bi, int nb, uint32_t tok) {
    constexpr int QH = 16, D = 128, U = 10;
    const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63, l32 = lane & 31;
    const int nq = I.n[0], nk = I.n[1], nbh = nb/nk, total = nq*D/256;
    const int W = bi + nb*wave;
    const bool on = W < total;
    const int e = W*64 + lane, h = e >> 5, kvh = h/QH, hh = h%QH;
    float * F = (float *) lds + (wave*2 + (lane >> 5))*32;

    float S = 1.0f;
    if (on) {
        const VM_G float * pm = (const VM_G float *) I.p[1] + ((kvh*nbh + (l32 < nbh ? l32 : 0))*QH + hh)*2;
        const float mx = l32 < nbh ? pm[0] : -1e30f, sm = l32 < nbh ? pm[1] : 0.0f;
        const float m16 = vm_max16(mx), M = fmaxf(m16, vm_swap16(m16));
        const float f   = expf(mx - M), s16 = vm_sum16(f*sm);
        S = s16 + vm_swap16(s16);
        F[l32] = f;
    }
    __syncthreads();
    if (on) {
        vm_f4 v = { 0.0f, 0.0f, 0.0f, 0.0f };
        const uint64_t base = I.p[0] + ((uint64_t) (kvh*nbh*QH + hh)*D + l32*4)*4;
        for (int j = 0; j < nbh; j += U) {
            vm_f4 a[U];
            float f[U];
#pragma unroll
            for (int i = 0; i < U; i++) {
                const int jj = j + i < nbh ? j + i : 0;
                a[i] = *(const VM_G vm_f4 *) (base + (uint64_t) jj*QH*D*4);
                f[i] = j + i < nbh ? F[jj] : 0.0f;
            }
#pragma unroll
            for (int i = 0; i < U; i++) {
                v.x += a[i].x*f[i]; v.y += a[i].y*f[i]; v.z += a[i].z*f[i]; v.w += a[i].w*f[i];
            }
        }
        v.x /= S; v.y /= S; v.z /= S; v.w /= S;
        if (I.p[2]) {
            const vm_f4 g = ((const VM_G vm_f4 *) I.p[2])[e];
            v.x *= 1.0f/(1.0f + expf(-g.x));
            v.y *= 1.0f/(1.0f + expf(-g.y));
            v.z *= 1.0f/(1.0f + expf(-g.z));
            v.w *= 1.0f/(1.0f + expf(-g.w));
        }
        if (I.p[3]) {
            ((VM_G vm_f4 *) I.p[3])[e] = v;
        }
        vm_emit_q(I, v, e, true, tok, I.p[6], I.p[7], I.p[8], I.n[2], I.n[3]);
    }
}

// ----------------------------------------------------------------

#ifndef GCN_VM_HELPERS
static __global__ void __launch_bounds__(VM_NTH, 2) vm_main(const vm_args A) {
    __shared__ __align__(16) uint8_t lds[VM_LDS];
    __builtin_amdgcn_s_dcache_inv();
    const VM_C vm_ins * prog = (const VM_C vm_ins *) (uint64_t) A.prog;
    const int bi = blockIdx.x, nb = gridDim.x;
    uint32_t k = A.k0;
    if (A.prof && bi == 0 && threadIdx.x == 0) {
        *(VM_G uint64_t *) A.prof = __builtin_amdgcn_s_memtime();
    }
    for (int i = 0; i < A.n; i++) {
        const VM_C vm_ins & I = prog[i];
        const uint32_t tok = A.tok0 + I.hop;
        switch (I.op) {
            case VM_NORM:     vm_op_norm(I, bi, nb, tok);                break;
            case VM_MV_Q4K:   vm_op_mv_q4k(I, lds, bi, nb, tok);         break;
            case VM_RECV3:    vm_op_recv3(I, bi, nb, tok, A.abort);      break;
            case VM_RECVQ:    vm_op_recvq(I, bi, nb, tok, A.abort);      break;
            case VM_QKPREP:   vm_op_qkprep(I, bi, nb);                   break;
            case VM_ATTN:     vm_op_attn(I, lds, bi, nb);                break;
            case VM_ATTN_OUT: vm_op_attn_out(I, lds, bi, nb, tok);       break;
            default: break;
        }
        if (I.bar) {
            vm_gbar(A.bar, ++k);
        }
        if (A.prof && bi == 0 && threadIdx.x == 0) {
            ((VM_G uint64_t *) A.prof)[i + 1] = __builtin_amdgcn_s_memtime();
        }
    }
}
#endif
