#pragma once

// persistent decode kernel for gfx906, dataflow version for muse-glimmer 30B on 4 cards.
// Blocks 0..3 (comm) gather the pieces of every vector, run the element-wise steps and publish activations,
// each owns a quarter of the residual. The other blocks (workers) stream weights without a pause: the first
// steps of the next matrix are loaded while the activation is still on its way. There are no grid barriers.

#include "gcn-vm-kernel.cuh"

#define V2_NC   4
#define V2_NW   56
#define V2_P    8                  // steps in flight
#define V2_REC  9472u              // one step of a worker: 32 x (256 B nibbles, 32 B scales, 8 B d/dmin)
#define V2_LDS  (60*1024)
#define V2_APC  256                // attention positions per LDS chunk

// model
#define V2_E    6656
#define V2_F    19968
// rows per worker block
#define V2_R_QH 22                 // q,k,v,gate on a helper
#define V2_R_QO 24                 // q,k,v,gate on the owner of the layer
#define V2_R_T  30                 // attn_output, ffn_down
#define V2_R_UG 179                // ffn_up, ffn_gate
#define V2_R_H  902                // output
#define V2_EQ   (V2_E/4)           // rows of a card, values of a comm block
#define V2_FC   (V2_F/4)           // hidden values of a card
#define V2_TS   8.0f               // scale of the fp16 rows

typedef uint32_t v2_u2 __attribute__((ext_vector_type(2)));
typedef uint32_t v2_u3 __attribute__((ext_vector_type(3), aligned(4)));
typedef float    v2_f2 __attribute__((ext_vector_type(2)));

#define VM_L __attribute__((address_space(3)))
#ifndef V2_SPIN
#define V2_SPIN (1u << 25)            // polls before a hang is reported, 10 s or more
#endif

struct v2_wins { // worker instruction
    uint32_t op, tail;
    uint32_t gen;                  // activation to wait for, 0: keep the one in LDS
    uint32_t tok;                  // token of the output chunks
    uint32_t atok;                 // token of the activation chunks
    uint32_t ns, G, K, nr;         // steps, K/512, activation size, rows per block
    uint32_t first;                // logits: this card
    uint32_t rows;                 // rows of the card
    uint32_t nkv, rs, hs;          // attention: positions, row stride, head stride
    uint32_t pad0, pad1;           // number for the profile, blocks per kv head
    float    f[4];
    uint64_t w;                    // records of the matrix: step*V2_NW + block
    uint64_t act;                  // activation chunks
    uint64_t yv, yh;               // output chunks: own memory, host
    uint64_t q, k, v, mask, acc, pm;
};

struct v2_cins { // comm instruction
    uint32_t op, flags;
    uint32_t gen;                  // published at the end, 0: nothing
    uint32_t tok;
    uint32_t me;                   // card
    uint32_t src;                  // card that has the input
    uint32_t cnt;                  // attention blocks to wait for
    uint32_t rs, hs;
    float    f[4];
    uint32_t pad;
    uint64_t p[12];
};

struct v2_args {
    const v2_wins * wprog;
    const v2_cins * cprog;
    uint32_t *      flags;         // [0..3] generation of the comm blocks, [16] finished attention blocks
    uint32_t *      abort;         // host
    uint64_t *      prof;
    vm_gate         gate;
    uint32_t        gen0, cnt0, tok0;
    int32_t         nw, nc;
};

enum : uint32_t { V2_W_MV = 1, V2_W_ATTN, V2_W_LOGITS };
enum : uint32_t { V2_T_ROW7 = 1, V2_T_ROW3, V2_T_SOFT };
enum : uint32_t { V2_C_NORM = 1, V2_C_GLU, V2_C_QKV, V2_C_AOUT, V2_C_COPY, V2_C_ROPE };
enum : uint32_t { V2_N_INPUT = 1, V2_N_RAW = 2 }; // f32 input of card src instead of rows; no normalization of it

// The thread number as seen by one instruction. Without the barrier the optimizer moves everything derived from it out of
// the loop over instructions, and all these values occupy registers at the same time.
static __device__ __forceinline__ int v2_tid() {
    int t = threadIdx.x;
    asm volatile("" : "+v"(t));
    return t;
}
static __device__ __forceinline__ int v2_bid(int b) {
    asm volatile("" : "+s"(b));
    return b;
}

// ---------------------------------------------------------------- waiting

static __device__ __forceinline__ bool v2_give_up(uint32_t & spin, uint32_t * abort, uint32_t code) {
    if ((++spin & 1023) == 0) {
        VM_G volatile uint32_t * a = (VM_G volatile uint32_t *) abort;
        if (spin >= V2_SPIN) {
            *a = code;
        }
        return *a != 0;
    }
    return false;
}

// 16-byte chunks, the token is the upper half of the last word; every missing chunk is read again and again
static __device__ __forceinline__ vm_u4 v2_wait(uint64_t p, uint32_t tok, bool on, uint32_t * abort) {
    vm_u4 r = { 0, 0, 0, tok << 16 };
    uint32_t spin = 0;
    if (on) {
        for (;;) {
            r = vm_ld16(p);
            if ((r.w >> 16) == tok) {
                break;
            }
            if (v2_give_up(spin, abort, tok | 0x10000)) {
                r.w = tok << 16;
                break;
            }
        }
    }
    return r;
}

// one wave waits until the four comm blocks have published generation g
static __device__ __forceinline__ void v2_wait_gen(const uint32_t * fl, uint32_t g, uint32_t * abort) {
    const uint32_t * f = vm_sptr(fl);
    uint32_t spin = 0;
    for (;;) {
        vm_u4 v;
        asm volatile("s_load_dwordx4 %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)" : "=s"(v) : "s"(f) : "memory");
        if ((int32_t) (v.x - g) >= 0 && (int32_t) (v.y - g) >= 0 && (int32_t) (v.z - g) >= 0 && (int32_t) (v.w - g) >= 0) {
            break;
        }
        if (v2_give_up(spin, abort, g | 0x20000000)) {
            break;
        }
    }
}

static __device__ __forceinline__ void v2_publish(uint32_t * fl, uint32_t g) {
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
    __syncthreads();
    if (threadIdx.x < 64) {
        uint32_t * f = vm_sptr(fl + blockIdx.x);
        asm volatile("s_store_dword %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)" :: "s"((uint32_t) __builtin_amdgcn_readfirstlane(g)), "s"(f) : "memory");
    }
}

// loads a word of the next descriptor; the result must stay alive (V2_KEEP), a late load would hit a reused register
static __device__ __forceinline__ uint32_t v2_touch(const void * p) {
    return *(const volatile VM_C uint32_t *) vm_sptr(p);
}
#define V2_KEEP(a, b) asm volatile("" :: "s"(a), "s"(b))

static __device__ __forceinline__ void v2_stamp(uint64_t * p) {
    if (p && (threadIdx.x & 63) == 0) {
        *(VM_G uint64_t *) p = __builtin_amdgcn_s_memrealtime();
    }
}

static __device__ __forceinline__ float v2_sum32(float x) {
    x = vm_sum16(x);
    return x + vm_swap16(x);
}
static __device__ __forceinline__ float v2_max32(float x) {
    x = vm_max16(x);
    return fmaxf(x, vm_swap16(x));
}

// 4 values per lane, 8 lanes are a group of 32: 3 chunks [q0 q1 q2 t] [q3 q4 q5 t] [q6 q7 d,sum t]
static __device__ __forceinline__ void v2_emit(vm_f4 v, int e, uint32_t tok, uint64_t dst, uint64_t host) {
    const float a   = vm_max8(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    const float inv = a > 0.0f ? 127.0f/a : 0.0f, d = a/127.0f;
    const int q0 = (int) roundf(v.x*inv), q1 = (int) roundf(v.y*inv), q2 = (int) roundf(v.z*inv), q3 = (int) roundf(v.w*inv);
    const uint32_t q  = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((uint32_t) (q3 & 0xFF) << 24);
    const int      s  = vm_isum8(q0 + q1 + q2 + q3), j = e & 7;
    const uint32_t hs = vm_f2h(d) | (vm_f2h(d*s) << 16);
    const uint32_t a1 = vm_dpp<0x101>(q), a2 = vm_dpp<0x102>(q); // from the next lanes
    if (j == 0 || j == 3 || j == 6) {
        const uint32_t o = ((e >> 3)*3 + (j == 0 ? 0 : j == 3 ? 1 : 2))*16;
        const vm_u4    c = { q, a1, j == 6 ? hs : a2, tok << 16 };
        vm_st16(dst + o, c);
        if (host) {
            vm_st16(host + o, c);
        }
    }
}

// ---------------------------------------------------------------- comm: residual update, norm, quantization
// p: 0 own rows, 1 host rows (all cards), 2 weight of the added vector, 3 weight of the norm, 4 activation, 5 sums, 6 residual copy,
//    7 f32 input, 8 host f32 input; f: 0 eps of the added vector, 1 eps of the norm
// x += w2*rms(y); act = quant(w3*rms(x))

static constexpr int V2_ROWS_STRIDE = V2_NW*5*16;

static __device__ __forceinline__ void v2_c_norm(const VM_C v2_cins & I, const v2_args & A, uint8_t * lds, float & X, uint64_t * pr) {
    constexpr int N = V2_EQ/4;
    const int t = v2_tid(), q = v2_bid(blockIdx.x), lane = t & 63, wave = t >> 6;
    vm_f4 * Xl = (vm_f4 *) lds;              // kept between the instructions
    float * Yl = (float *) (lds + 8192);
    vm_f4 * rl = (vm_f4 *) (lds + 16384);
    const uint32_t tok = (A.tok0 + I.tok) & 0xFFFF;
    const bool     on  = t < N;
    const int      e   = q*N + t;

    vm_f4 w1 = { 1.0f, 1.0f, 1.0f, 1.0f }, w2 = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (on && I.p[2]) {
        w1 = ((const VM_G vm_f4 *) I.p[2])[e];
    }
    if (on && I.p[3]) {
        w2 = ((const VM_G vm_f4 *) I.p[3])[e];
    }
    if ((I.flags & V2_N_INPUT) == 0) {
        const int  b = t/5, j = t - b*5, r0 = V2_R_T*b + 7*j;
        const bool ok = b < V2_NW && r0 < V2_EQ;
        const uint64_t src = (uint32_t) q == I.me ? I.p[0] : I.p[1] + (uint64_t) q*V2_ROWS_STRIDE;
        const vm_u4 r = v2_wait(src + (ok ? t : 0)*16, tok, ok, A.abort);
        if (ok) {
            const uint32_t h[7] = { r.x & 0xFFFF, r.x >> 16, r.y & 0xFFFF, r.y >> 16, r.z & 0xFFFF, r.z >> 16, r.w & 0xFFFF };
#pragma unroll
            for (int k = 0; k < 7; k++) {
                if (r0 + k < V2_EQ && (j < 4 || k < V2_R_T - 28)) {
                    Yl[r0 + k] = vm_h2f(h[k])*V2_TS;
                }
            }
        }
    } else {
        constexpr int NCH = (V2_EQ + 2)/3;
#pragma unroll
        for (int it = 0; it < 2; it++) {
            const int  c  = t + it*VM_NTH;
            const bool ok = c < NCH;
            const uint64_t host = I.p[8] + (uint64_t) (q*NCH + (ok ? c : 0))*16;
            vm_u4 r;
            if (I.me == I.src) {
                r = (vm_u4) { 0, 0, 0, tok << 16 };
#pragma unroll
                for (int k = 0; k < 3; k++) {
                    if (ok && c*3 + k < V2_EQ) {
                        ((uint32_t *) &r)[k] = ((const VM_G uint32_t *) I.p[7])[q*V2_EQ + c*3 + k];
                    }
                }
                if (ok) {
                    vm_st16(host, r);
                }
            } else {
                r = v2_wait(host, tok, ok, A.abort);
            }
            if (ok) {
                Yl[c*3]     = __uint_as_float(r.x);
                Yl[c*3 + 1] = __uint_as_float(r.y);
                Yl[c*3 + 2] = __uint_as_float(r.z);
            }
        }
    }
    __syncthreads();
    v2_stamp(pr ? pr + 0 : nullptr);

    vm_f4 x = { 0.0f, 0.0f, 0.0f, 0.0f }, y = x;
    if (on) {
        y = ((const vm_f4 *) Yl)[t];
        if ((I.flags & V2_N_INPUT) == 0) {
            x = Xl[t];
        }
    }
    const vm_f4 z = y*w1;
    float a = vm_sum64(y.x*y.x + y.y*y.y + y.z*y.z + y.w*y.w);
    float b = vm_sum64(x.x*z.x + x.y*z.y + x.z*z.z + x.w*z.w);
    float c = vm_sum64(z.x*z.x + z.y*z.y + z.z*z.z + z.w*z.w);
    if (lane == 0) {
        rl[wave] = (vm_f4) { a, b, c, 0.0f };
    }
    __syncthreads();
    v2_stamp(pr ? pr + 1 : nullptr);
    if (wave == 0) {
        vm_f4 s = rl[0];
#pragma unroll
        for (int i = 1; i < 8; i++) {
            s += rl[i];
        }
        if (lane == 0) {
            vm_st16(I.p[5] + q*16, (vm_u4) { __float_as_uint(s.x), __float_as_uint(s.y), __float_as_uint(s.z), tok << 16 });
        }
        const vm_u4 r = v2_wait(I.p[5] + (lane & 3)*16, tok, lane < 4, A.abort);
        if (lane < 4) {
            rl[8 + lane] = __builtin_bit_cast(vm_f4, r);
        }
    }
    __syncthreads();
    v2_stamp(pr ? pr + 2 : nullptr);
    {
        const vm_f4 s0 = rl[8], s1 = rl[9], s2 = rl[10], s3 = rl[11];
        a = s0.x + s1.x + s2.x + s3.x;
        b = s0.y + s1.y + s2.y + s3.y;
        c = s0.z + s1.z + s2.z + s3.z;
    }
    const float g1 = (I.flags & V2_N_RAW) ? 1.0f : rsqrtf(a/V2_E + I.f[0]);
    X = ((I.flags & V2_N_INPUT) ? 0.0f : X) + 2.0f*g1*b + g1*g1*c;
    const float g2 = rsqrtf(X/V2_E + I.f[1]);
    if (on) {
        x += g1*z;
        Xl[t] = x;
        if (I.p[6]) {
            ((VM_G vm_f4 *) I.p[6])[e] = x;
        }
    }
    if (I.p[4]) {
        const vm_f4 v = x*g2*w2;
        if (on) {
            v2_emit(v, e, tok, I.p[4], 0);
        }
    }
    __syncthreads();
}

// ---------------------------------------------------------------- comm: hidden layer
// p: 0 rows of the workers, 1 activation, 2 host activation

static __device__ __forceinline__ void v2_c_glu(const VM_C v2_cins & I, const v2_args & A, uint8_t * lds, uint64_t * pr) {
    constexpr int N = V2_FC/4, NCB = (V2_R_UG + 2)/3, CC = V2_FC/32*3; // values of a block, chunks of a worker, chunks of a card
    const int t = v2_tid(), q = v2_bid(blockIdx.x);
    float * L = (float *) (lds + 8192); // up [N], gate [N]
    const uint32_t tok = (A.tok0 + I.tok) & 0xFFFF;
#pragma unroll
    for (int g = 0; g < 2; g++) {
        const int  r0 = g*V2_FC + q*N, b = r0/V2_R_UG + t/NCB, j = (t % NCB)*3, s0 = b*V2_R_UG + j;
        const bool ok = b < V2_NW && s0 < r0 + N && s0 + 2 >= r0;
        const vm_u4 r = v2_wait(I.p[0] + (uint64_t) (ok ? b*NCB + j/3 : 0)*16, tok, ok, A.abort);
        const uint32_t v[3] = { r.x, r.y, r.z };
#pragma unroll
        for (int k = 0; k < 3; k++) {
            if (ok && j + k < V2_R_UG && s0 + k >= r0 && s0 + k < r0 + N) {
                L[g*N + s0 + k - r0] = __uint_as_float(v[k]);
            }
        }
    }
    __syncthreads();
    v2_stamp(pr ? pr + 0 : nullptr);
    if (t < N/4) {
        const vm_f4 u = ((const vm_f4 *) L)[t], g = ((const vm_f4 *) (L + N))[t];
        const vm_f4 h = { u.x*(g.x/(1.0f + expf(-g.x))), u.y*(g.y/(1.0f + expf(-g.y))),
                          u.z*(g.z/(1.0f + expf(-g.z))), u.w*(g.w/(1.0f + expf(-g.w))) };
        const uint64_t o = (uint64_t) (I.me*CC + q*(CC/4))*16;
        v2_emit(h, t, tok, I.p[1] + o, I.p[2] + o);
    }
    // the parts of the other cards
    {
        const int  i = q*(CC*3/4) + t, k = i/CC, c = (k + (k >= (int) I.me ? 1 : 0))*CC + i % CC;
        const bool ok = t < CC*3/4;
        const vm_u4 r = v2_wait(I.p[2] + (uint64_t) (ok ? c : 0)*16, tok, ok, A.abort);
        if (ok) {
            vm_st16(I.p[1] + (uint64_t) c*16, r);
        }
    }
}

// ---------------------------------------------------------------- comm: rows of q, k, v, gate
// virtual row order: q, k, v of the helpers (22 rows per block), the owner (24), gate of the helpers (22); 4 chunks per block

static constexpr int V2_V0 = 3*V2_NW, V2_V1 = 4*V2_NW;                       // first virtual block of the owner, of the gate part
static constexpr int V2_VR0 = V2_V0*V2_R_QH, V2_VR1 = V2_VR0 + V2_NW*V2_R_QO;

static __device__ __forceinline__ int v2_vblock(int r) {
    return r < V2_VR0 ? r/V2_R_QH : r < V2_VR1 ? V2_V0 + (r - V2_VR0)/V2_R_QO : V2_V1 + (r - V2_VR1)/V2_R_QH;
}
static __device__ __forceinline__ int v2_vfirst(int b) {
    return b < V2_V0 ? b*V2_R_QH : b < V2_V1 ? V2_VR0 + (b - V2_V0)*V2_R_QO : V2_VR1 + (b - V2_V1)*V2_R_QH;
}

// chunk i of the blocks that hold rows [r0, r0 + n) -> L
static __device__ __forceinline__ void v2_get_rows(int i, int r0, int n, uint64_t own, uint64_t host, uint32_t tok, uint32_t tok_gate,
                                                    uint32_t * abort, float * L) {
    const int  b0 = v2_vblock(r0), b1 = v2_vblock(r0 + n - 1), b = b0 + (i >> 2), j = i & 3;
    const bool in = i >= 0 && b <= b1, mine = b >= V2_V0 && b < V2_V1;
    const int  nr = mine ? V2_R_QO : V2_R_QH, f = v2_vfirst(b) + 7*j;
    const bool ok = in && f < r0 + n && f + 6 >= r0;
    const uint64_t src = mine ? own + (uint64_t) (b - V2_V0)*64 : host + (uint64_t) b*64;
    const vm_u4 r = v2_wait(ok ? src + j*16 : own, b >= V2_V1 ? tok_gate : tok, ok, abort);
    if (ok) {
        const uint32_t h[7] = { r.x & 0xFFFF, r.x >> 16, r.y & 0xFFFF, r.y >> 16, r.z & 0xFFFF, r.z >> 16, r.w & 0xFFFF };
#pragma unroll
        for (int k = 0; k < 7; k++) {
            if (7*j + k < nr && f + k >= r0 && f + k < r0 + n) {
                L[f + k - r0] = vm_h2f(h[k]);
            }
        }
    }
}

// p: 0 own rows, 1 host rows, 2 q norm, 3 k norm, 4 q out (fp16), 5 cache k, 6 cache v, 7 row index; f: 0 eps, 1 != 0: rope, 2 score scale
static __device__ __forceinline__ void v2_c_qkv(const VM_C v2_cins & I, const v2_args & A, uint8_t * lds, uint64_t * pr) {
    const int t = v2_tid(), q = v2_bid(blockIdx.x);
    float * L = (float *) (lds + 8192);
    const float * rope = (const float *) (lds + 6656);
    const uint32_t tok = (A.tok0 + I.tok) & 0xFFFF;
    const vm_f4 wq = ((const VM_G vm_f4 *) I.p[2])[t & 31], wk = ((const VM_G vm_f4 *) I.p[3])[t & 31];
    if (t < 256) {
        v2_get_rows(t, 1024*q, 1024, I.p[0], I.p[1], tok, tok, A.abort, L);
    } else {
        v2_get_rows(t - 256, 4096 + 128*q, 128, I.p[0], I.p[1], tok, tok, A.abort, L + 1024);
    }
    __syncthreads();
    v2_stamp(pr ? pr + 0 : nullptr);
    if (t < 288) {
        const int  h = t >> 5, i = t & 31;
        const bool isq = h < 8, isk = !isq && q < 2;
        vm_f4 y = ((const vm_f4 *) L)[t];
        const float s = v2_sum32(y.x*y.x + y.y*y.y + y.z*y.z + y.w*y.w);
        if (isq || isk) {
            y *= rsqrtf(s/128.0f + I.f[0]);
            y *= isq ? wq : wk;
            if (I.f[1] != 0.0f) {
                const vm_f4 r = ((const vm_f4 *) rope)[i]; // cos, sin of two pairs
                y = (vm_f4) { y.x*r.x - y.y*r.y, y.x*r.y + y.y*r.x, y.z*r.z - y.w*r.w, y.z*r.w + y.w*r.z };
            }
        }
        if (isq) {
            y *= I.f[2];
            *(VM_G v2_u2 *) (I.p[4] + (uint64_t) ((8*q + h)*256 + i*8)) = (v2_u2) { vm_f2h(y.x) | (vm_f2h(y.y) << 16), vm_f2h(y.z) | (vm_f2h(y.w) << 16) };
        } else {
            const int64_t  row = *(const VM_G int64_t *) I.p[7];
            const uint64_t o   = (isk ? I.p[5] : I.p[6]) + row*I.rs + (uint64_t) (q & 1)*I.hs + i*8;
            *(VM_G v2_u2 *) o = (v2_u2) { vm_f2h(y.x) | (vm_f2h(y.y) << 16), vm_f2h(y.z) | (vm_f2h(y.w) << 16) };
        }
    }
}

// p: 0 own rows, 1 host rows, 2 acc, 3 {max, sum}, 4 activation, 5 host activation; src: token of the gate part
static __device__ __forceinline__ void v2_c_aout(const VM_C v2_cins & I, const v2_args & A, uint8_t * lds, uint64_t * pr) {
    constexpr int NBH = V2_NW/2, U = 7;
    const int t = v2_tid(), q = v2_bid(blockIdx.x), l32 = t & 31, hh = (q & 1)*8 + (t >> 5), kvh = q >> 1, nb = I.f[0];
    float * L = (float *) (lds + 8192);
    float * W = (float *) (lds + 16384) + (t >> 5)*32;
    const uint32_t tok = (A.tok0 + I.tok) & 0xFFFF, tg = (A.tok0 + I.src) & 0xFFFF;
    if (t < 256) {
        v2_get_rows(t, 4608 + 1024*q, 1024, I.p[0], I.p[1], (A.tok0 + I.pad) & 0xFFFF, tg, A.abort, L);
    }
    if (t < 64) { // attention finished
        uint32_t * c = vm_sptr(A.flags + 16);
        uint32_t spin = 0;
        while ((int32_t) (vm_s_ld(c) - (A.cnt0 + I.cnt)) < 0) {
            if (v2_give_up(spin, A.abort, 0x80000)) {
                break;
            }
        }
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();
    v2_stamp(pr ? pr + 0 : nullptr);
    if (t < 256) {
        const uint64_t pm = I.p[3] + (uint64_t) ((kvh*NBH + (l32 < nb ? l32 : 0))*16 + hh)*8;
        const float mx = l32 < nb ? ((const VM_G float *) pm)[0] : -1e30f, sm = l32 < nb ? ((const VM_G float *) pm)[1] : 0.0f;
        const float M  = v2_max32(mx), f = expf(mx - M), S = v2_sum32(f*sm);
        W[l32] = f;
        asm volatile("" ::: "memory");
        vm_f4 v = { 0.0f, 0.0f, 0.0f, 0.0f };
        const uint64_t base = I.p[2] + (uint64_t) ((kvh*NBH*16 + hh)*128 + l32*4)*4;
        for (int j = 0; j < nb; j += U) {
            vm_f4 a[U];
#pragma unroll
            for (int i = 0; i < U; i++) {
                a[i] = *(const VM_G vm_f4 *) (base + (uint64_t) (j + i)*16*128*4);
            }
#pragma unroll
            for (int i = 0; i < U; i++) {
                const float w = W[j + i];
                v.x += a[i].x*w; v.y += a[i].y*w; v.z += a[i].z*w; v.w += a[i].w*w;
            }
        }
        const float n = 1.0f/S;
        const vm_f4 g = ((const vm_f4 *) L)[t];
        v = (vm_f4) { v.x*n/(1.0f + expf(-g.x)), v.y*n/(1.0f + expf(-g.y)), v.z*n/(1.0f + expf(-g.z)), v.w*n/(1.0f + expf(-g.w)) };
        v2_emit(v, q*256 + t, tok, I.p[4], I.p[5]);
    }
}

// p: 0 host, 1 own; cnt: chunks of a block
static __device__ __forceinline__ void v2_c_copy(const VM_C v2_cins & I, const v2_args & A) {
    const int  t  = v2_tid(), n = I.cnt;
    const bool ok = t < n;
    const uint64_t o = (uint64_t) (blockIdx.x*n + (ok ? t : 0))*16;
    const vm_u4 r = v2_wait(I.p[0] + o, (A.tok0 + I.tok) & 0xFFFF, ok, A.abort);
    if (ok) {
        vm_st16(I.p[1] + o, r);
    }
}

// p: 0 position; f: 1 theta scale, 2 frequency scale
static __device__ __forceinline__ void v2_c_rope(const VM_C v2_cins & I, uint8_t * lds) {
    const int t = v2_tid();
    if (t < 64) {
        const float th = *(const VM_G int32_t *) I.p[0]*powf(I.f[1], (float) t)*I.f[2];
        ((v2_f2 *) (lds + 6656))[t] = (v2_f2) { cosf(th), sinf(th) };
    }
    __syncthreads();
}

// ---------------------------------------------------------------- worker: attention of one kv head over a range of positions
// Waves work alone: wave w takes 4 heads, each of its quarters its own positions, K and V of a position are loaded together.
// Result per block and head: max score, sum of exp(score - max), sum of exp(score - max)*V.

static __device__ __forceinline__ float v2_exp(float x) { return __builtin_exp2f(x*1.44269504f); }

static __device__ __forceinline__ float v2_dot2(uint32_t a, uint32_t b, float c) {
    asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(c) : "v"(a), "v"(b));
    return c;
}
static __device__ __forceinline__ float v2_mac_lo(uint32_t h, float w, float a) {
    asm("v_fma_mix_f32 %0, %1, %2, %0 op_sel_hi:[1,0,0]" : "+v"(a) : "v"(h), "v"(w));
    return a;
}
static __device__ __forceinline__ float v2_mac_hi(uint32_t h, float w, float a) {
    asm("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(a) : "v"(h), "v"(w));
    return a;
}
template <int C> static __device__ __forceinline__ vm_f4 v2_dpp4(vm_f4 x) {
    return (vm_f4) { vm_dppf<C>(x.x), vm_dppf<C>(x.y), vm_dppf<C>(x.z), vm_dppf<C>(x.w) };
}
static __device__ __forceinline__ vm_f4 v2_max4(vm_f4 a, vm_f4 b) {
    return (vm_f4) { fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z), fmaxf(a.w, b.w) };
}
static __device__ __forceinline__ vm_f4 v2_exp4(vm_f4 x) {
    return (vm_f4) { v2_exp(x.x), v2_exp(x.y), v2_exp(x.z), v2_exp(x.w) };
}

static __device__ __forceinline__ void v2_w_attn(const VM_C v2_wins & I, const v2_args & A, uint8_t * lds, int wb) {
    constexpr int P = 3, QH = 16, D = 128;
    const int tid = v2_tid(), l = tid & 15, wave = tid >> 6, wl = tid & 63;
    wb = v2_bid(wb);
    const int kvh = wb & 1, bj = wb >> 1, nkv = I.nkv, nb = I.pad1;
    if (bj >= nb) {
        return;
    }
    const int p0 = (uint32_t) nkv*bj/nb, np = (uint32_t) nkv*(bj + 1)/nb - p0;
    const uint32_t rs = I.rs;
    const uint64_t kb = I.k + (uint64_t) kvh*I.hs + (uint64_t) p0*rs + l*16, vb = I.v + (uint64_t) kvh*I.hs + (uint64_t) p0*rs + l*16;
    const uint64_t mb = I.mask + (uint64_t) p0*2;
    VM_L vm_f4 * const ac = (VM_L vm_f4 *) lds + wave*(32 + 16*5);         // [32] references, then [16][5] sums

    uint64_t * pr = A.prof && wb == 0 && wave == 0 ? A.prof + 5000 + (I.pad0 & 63)*8 : nullptr;
    v2_stamp(pr);

    const int s0 = (tid >> 4) & 3, ns = (np + 3) >> 2; // positions s0 + 4*i
    vm_u4    k[P], v[P];
    uint32_t m[P];
    auto load = [&](int p, int i) {
        const uint32_t pos = s0 + i*4 < np ? s0 + i*4 : 0;
        k[p] = *(const VM_G vm_u4 *) (kb + (uint64_t) pos*rs);
        v[p] = *(const VM_G vm_u4 *) (vb + (uint64_t) pos*rs);
        m[p] = *(const VM_G uint16_t *) (mb + pos*2);
    };
    if (wave == 0) {
        v2_wait_gen(A.flags, A.gen0 + I.gen, A.abort);
    }
    __syncthreads();
    v2_stamp(pr ? pr + 1 : nullptr);
#pragma unroll
    for (int p = 0; p < P; p++) {
        load(p, p);
    }

    // scaled queries of the two heads of the wave; the buffer is reused by every layer
    const vm_u4 q0 = vm_ld16(I.q + (uint64_t) ((kvh*QH + 2*wave)*D*2 + l*16)), q1 = vm_ld16(I.q + (uint64_t) ((kvh*QH + 2*wave + 1)*D*2 + l*16));

    float a0[8], a1[8];
#pragma unroll
    for (int d = 0; d < 8; d++) {
        a0[d] = a1[d] = 0.0f;
    }
    v2_f2 ref = { -1e30f, -1e30f }, S = { 0.0f, 0.0f };

    auto rescale = [&](v2_f2 f) {
        S *= f;
#pragma unroll
        for (int d = 0; d < 8; d++) {
            a0[d] *= f.x;
            a1[d] *= f.y;
        }
    };
    auto step = [&](int p, int i) {
        v2_f2 s = { 0.0f, 0.0f };
        s.x = v2_dot2(q0.x, k[p].x, s.x); s.y = v2_dot2(q1.x, k[p].x, s.y);
        s.x = v2_dot2(q0.y, k[p].y, s.x); s.y = v2_dot2(q1.y, k[p].y, s.y);
        s.x = v2_dot2(q0.z, k[p].z, s.x); s.y = v2_dot2(q1.z, k[p].z, s.y);
        s.x = v2_dot2(q0.w, k[p].w, s.x); s.y = v2_dot2(q1.w, k[p].w, s.y);
        s += (v2_f2) { vm_dppf<0x128>(s.x), vm_dppf<0x128>(s.y) };
        s += (v2_f2) { vm_dppf<0x124>(s.x), vm_dppf<0x124>(s.y) };
        s += (v2_f2) { vm_dppf<0x4E>(s.x), vm_dppf<0x4E>(s.y) };
        s += (v2_f2) { vm_dppf<0xB1>(s.x), vm_dppf<0xB1>(s.y) };
        s += s0 + i*4 < np ? vm_h2f(m[p]) : -1e38f;
        const v2_f2 nr = { fmaxf(ref.x, s.x), fmaxf(ref.y, s.y) };
        if (__builtin_amdgcn_ballot_w64(nr.x != ref.x || nr.y != ref.y) != 0) {
            rescale((v2_f2) { v2_exp(ref.x - nr.x), v2_exp(ref.y - nr.y) });
            ref = nr;
        }
        const v2_f2 w = { v2_exp(s.x - ref.x), v2_exp(s.y - ref.y) };
        S += w;
        const uint32_t x[4] = { v[p].x, v[p].y, v[p].z, v[p].w };
#pragma unroll
        for (int d = 0; d < 4; d++) {
            a0[2*d]     = v2_mac_lo(x[d], w.x, a0[2*d]);
            a1[2*d]     = v2_mac_lo(x[d], w.y, a1[2*d]);
            a0[2*d + 1] = v2_mac_hi(x[d], w.x, a0[2*d + 1]);
            a1[2*d + 1] = v2_mac_hi(x[d], w.y, a1[2*d + 1]);
        }
    };
    for (int i = 0; i < ns; i += P) {
#pragma unroll
        for (int p = 0; p < P; p++) {
            if (i + p < ns) {
                step(p, i + p);
            }
            load(p, i + p + P);
        }
    }
    v2_stamp(pr ? pr + 2 : nullptr);

    // quarters of the wave: neighbours by swizzle, halves through LDS (accesses of one wave are ordered)
    v2_f2 r = { fmaxf(ref.x, vm_swap16(ref.x)), fmaxf(ref.y, vm_swap16(ref.y)) };
    ((VM_L v2_f2 *) ac)[wl] = r;
    asm volatile("" ::: "memory");
    const v2_f2 rh = ((VM_L v2_f2 *) ac)[wl ^ 32];
    r = (v2_f2) { fmaxf(r.x, rh.x), fmaxf(r.y, rh.y) };
    rescale((v2_f2) { v2_exp(ref.x - r.x), v2_exp(ref.y - r.y) });
    S += (v2_f2) { vm_swap16(S.x), vm_swap16(S.y) };
#pragma unroll
    for (int d = 0; d < 8; d++) {
        a0[d] += vm_swap16(a0[d]);
        a1[d] += vm_swap16(a1[d]);
    }
    VM_L vm_f4 * const o = ac + 32 + l*5;
    if (wl >= 32 && wl < 48) {
        o[0] = (vm_f4) { a0[0], a0[1], a0[2], a0[3] };
        o[1] = (vm_f4) { a0[4], a0[5], a0[6], a0[7] };
        o[2] = (vm_f4) { a1[0], a1[1], a1[2], a1[3] };
        o[3] = (vm_f4) { a1[4], a1[5], a1[6], a1[7] };
        ((VM_L v2_f2 *) (o + 4))[0] = S;
    }
    asm volatile("" ::: "memory");
    if (wl < 16) {
        const int pi = (kvh*(V2_NW/2) + bj)*QH + 2*wave;
        VM_G vm_f4 * g = (VM_G vm_f4 *) (I.acc + (uint64_t) (pi*D + l*8)*4);
        g[0]       = o[0] + (vm_f4) { a0[0], a0[1], a0[2], a0[3] };
        g[1]       = o[1] + (vm_f4) { a0[4], a0[5], a0[6], a0[7] };
        g[D/4]     = o[2] + (vm_f4) { a1[0], a1[1], a1[2], a1[3] };
        g[D/4 + 1] = o[3] + (vm_f4) { a1[4], a1[5], a1[6], a1[7] };
        S += ((VM_L v2_f2 *) (o + 4))[0];
        if (l < 2) {
            *(VM_G v2_f2 *) (I.pm + (uint64_t) (pi + l)*8) = l == 0 ? (v2_f2) { r.x, S.x } : (v2_f2) { r.y, S.y };
        }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    (void) vm_s_add(vm_sptr(A.flags + 16), 1);
    v2_stamp(pr ? pr + 3 : nullptr);
}

// ---------------------------------------------------------------- worker

static __device__ __forceinline__ void v2_worker(const v2_args & A, uint8_t * lds, int wb) {
    const VM_C v2_wins * prog = (const VM_C v2_wins *) (uint64_t) A.wprog;
    const int o_nib = threadIdx.x*16, o_sm = 8192 + (threadIdx.x >> 1)*4, o_dd = 9216 + (threadIdx.x >> 3)*4;

    VM_L uint8_t * const L = (VM_L uint8_t *) lds;
    VM_L vm_u4   * xl   = (VM_L vm_u4 *) L;  // low halves, then high halves of the groups of 32
    VM_L v2_f2   * xs   = nullptr;           // scale, scale*sum
    VM_L float   * part = nullptr;
    int            xh   = 0;

    for (int n = 0; n < A.nw; n++) {
        const VM_C v2_wins & I = prog[n];
        const int tid = v2_tid(), qw = tid >> 4, l = tid & 15, wave = tid >> 6;
        uint64_t * prof = A.prof && wb == 0 && wave == 0 ? A.prof + n*4 : nullptr;
        v2_stamp(prof);
        const uint32_t t0 = v2_touch(A.wprog + n + 1), t1 = v2_touch((const uint8_t *) (A.wprog + n + 1) + 64);
        if (I.op == V2_W_ATTN) {
            v2_w_attn(I, A, lds, wb);
            v2_stamp(prof ? prof + 1 : nullptr);
            V2_KEEP(t0, t1);
            continue;
        }
        if (I.op == V2_W_LOGITS) {
            // rows of the other cards
            constexpr int NCB = (V2_R_H + 2)/3;
            for (int i = tid; i < 3*NCB; i += VM_NTH) { // neighbours of a wave read neighbouring chunks
                const int  c = wb*3*NCB + i, k = c/(NCB*V2_NW), ci = c % (NCB*V2_NW), src = k + (k >= (int) I.first ? 1 : 0);
                const bool ok = true;
                const vm_u4 r = v2_wait(I.yh + (uint64_t) (ok ? src*NCB*V2_NW + ci : 0)*16, (A.tok0 + I.tok) & 0xFFFF, ok, A.abort);
                const uint32_t v[3] = { r.x, r.y, r.z };
#pragma unroll
                for (int j = 0; j < 3; j++) {
                    const int g = (ci % NCB)*3 + j;
                    if (ok && g < V2_R_H) {
                        ((VM_G uint32_t *) I.yv)[src*(V2_R_H*V2_NW) + (ci/NCB)*V2_R_H + g] = v[j];
                    }
                }
            }
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            v2_stamp(prof ? prof + 1 : nullptr);
            V2_KEEP(t0, t1);
            continue;
        }

        const int G = I.G, K = I.K, ns = I.ns, nr = I.nr;

        // ---- the first steps, while the activation is on its way
        // The slots are always loaded in the order 0..P-1 and every load is unconditional: only then the compiler can
        // wait for one step instead of all outstanding ones. Loads without a step read past the end of an empty buffer.
        vm_u4    w[V2_P];
        uint32_t sm[V2_P], dd[V2_P];
        void * const   wp = (void *) I.w;
        const uint32_t wn = ns*V2_NW*V2_REC;
        uint32_t so = wb*V2_REC;
        auto load = [&](int i, bool real) {
            const auto r = __builtin_amdgcn_make_buffer_rsrc(wp, (short) 0, real ? wn : 0u, 0x00027000);
            const uint32_t o = real ? so : 0u;
            w[i]  = __builtin_bit_cast(vm_u4, __builtin_amdgcn_raw_buffer_load_b128(r, o_nib, o, 3));
            sm[i] = __builtin_amdgcn_raw_buffer_load_b32(r, o_sm, o, 0);
            dd[i] = __builtin_amdgcn_raw_buffer_load_b32(r, o_dd, o, 0);
            so   += real ? V2_NW*V2_REC : 0u;
        };
#pragma unroll
        for (int i = 0; i < V2_P; i++) {
            load(i, true); // ns >= P
        }

        // ---- activation
        if (I.gen) {
            if (wave == 0) {
                v2_wait_gen(A.flags, A.gen0 + I.gen, A.abort);
            }
            __syncthreads();
            v2_stamp(prof ? prof + 1 : nullptr);
            xh   = K/32;
            xs   = (VM_L v2_f2 *) (L + K);
            part = (VM_L float *) (L + K + K/4);
            const int      nch  = K/32*3;
            const uint32_t atok = (A.tok0 + I.atok) & 0xFFFF;
            vm_u4 r[4]; // K <= 4*512/3*32
#pragma unroll
            for (int k = 0; k < 4; k++) {
                if (tid + k*VM_NTH < nch) {
                    r[k] = vm_ld16(I.act + (uint64_t) (tid + k*VM_NTH)*16);
                }
            }
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const int c = tid + k*VM_NTH;
                if (c < nch) {
                    vm_u4 x = r[k];
                    if ((x.w >> 16) != atok) {
                        x = v2_wait(I.act + (uint64_t) c*16, atok, true, A.abort);
                    }
                    const int sb = c/3, j = c - sb*3;
                    if (j == 0) {
                        ((VM_L v2_u3 *) (xl + sb))[0] = (v2_u3) { x.x, x.y, x.z };
                    } else if (j == 1) {
                        ((VM_L uint32_t *) (xl + sb))[3] = x.x;
                        ((VM_L v2_u2 *) (xl + xh + sb))[0] = (v2_u2) { x.y, x.z };
                    } else {
                        ((VM_L v2_u2 *) (xl + xh + sb))[1] = (v2_u2) { x.x, x.y };
                        xs[sb] = (v2_f2) { vm_h2f(x.z & 0xFFFF), vm_h2f(x.z >> 16) };
                    }
                }
            }
        }
        __syncthreads();
        v2_stamp(prof ? prof + 2 : nullptr);

        // ---- stream
        int       col = qw % G;
        const int dc  = 32 % G;
        VM_L float * pp = part + qw;
        const uint32_t sh = (tid & 1)*16;
        auto step = [&](int i) {
            const int      sb = col*16 + l;
            const vm_u4    a  = xl[sb], b = xl[sb + xh];
            const v2_f2    s  = xs[sb];
            const uint32_t q  = sm[i] >> sh;
            const float ds = vm_h2f(dd[i] & 0xFFFF)*(float) (q & 0xFF);
            const float dm = vm_h2f(dd[i] >> 16)*(float) ((q >> 8) & 0xFF);
            const uint32_t F4 = 0x0F0F0F0Fu;
            int t;
            VM_DOT4Z(t, w[i].x & F4, a.x); VM_DOT4(t, (w[i].x >> 4) & F4, b.x);
            VM_DOT4 (t, w[i].y & F4, a.y); VM_DOT4(t, (w[i].y >> 4) & F4, b.y);
            VM_DOT4 (t, w[i].z & F4, a.z); VM_DOT4(t, (w[i].z >> 4) & F4, b.z);
            VM_DOT4 (t, w[i].w & F4, a.w); VM_DOT4(t, (w[i].w >> 4) & F4, b.w);
            const float v = vm_sum16(ds*s.x*(float) t - dm*s.y);
            if (l == 0) {
                *pp = v;
            }
            pp  += 32;
            col += dc;
            col -= col >= G ? G : 0;
        };
        for (int cur = ns; ; cur -= V2_P) {
            const int lim = cur - V2_P; // steps that this round loads
            if (lim <= 0) {
#pragma unroll
                for (int i = 0; i < V2_P; i++) {
                    if (i < cur) {
                        step(i);
                    }
                }
                break;
            }
#pragma unroll
            for (int i = 0; i < V2_P; i++) {
                if (i < cur) {
                    step(i);
                }
                load(i, i < lim);
            }
        }
        v2_stamp(prof ? A.prof + 12288 + (n & 127)*4 : nullptr);
        __syncthreads();
        v2_stamp(prof ? A.prof + 12288 + (n & 127)*4 + 1 : nullptr);
        v2_stamp(A.prof && wave == 0 && n < 40 ? A.prof + 13312 + n*64 + wb : nullptr);

        // ---- rows
        const uint32_t tok = (A.tok0 + I.tok) & 0xFFFF;
        VM_L float * const tl = part + ((nr*G + 31) & ~31); // free after the partial sums
        if (G > 16) { // 16 lanes add up a row; here nr <= 32
            float a[3], v = 0.0f;
#pragma unroll
            for (int k = 0; k < 3; k++) {
                a[k] = part[qw < nr && l + 16*k < G ? qw*G + l + 16*k : 0];
            }
#pragma unroll
            for (int k = 0; k < 3; k++) {
                v += qw < nr && l + 16*k < G ? a[k] : 0.0f;
            }
            v = vm_sum16(v);
            if (l == 0 && qw < nr) {
                tl[qw] = v;
            }
        } else {
            for (int r = qw; r < nr; r += 32*4) {
                float a[4];
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    a[k] = part[l < G && r + 32*k < nr ? (r + 32*k)*G + l : 0];
                }
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const float v = vm_sum16(l < G ? a[k] : 0.0f);
                    if (l == 0 && r + 32*k < nr) {
                        tl[r + 32*k] = v;
                    }
                }
            }
        }
        __syncthreads();
        if (I.tail == V2_T_ROW7) {
            if (wave == 0) {
                const int nc = (nr + 6)/7;
                if (tid < nc) {
                    uint32_t h[7];
#pragma unroll
                    for (int k = 0; k < 7; k++) {
                        const int g = tid*7 + k;
                        h[k] = g < nr && wb*nr + g < (int) I.rows ? vm_f2h(tl[g]*I.f[0]) : 0;
                    }
                    const vm_u4 c = { h[0] | (h[1] << 16), h[2] | (h[3] << 16), h[4] | (h[5] << 16), h[6] | (tok << 16) };
                    const uint32_t o = (wb*nc + tid)*16;
                    if (I.yh) {
                        vm_st16(I.yh + o, c);
                    }
                    if (I.yv) {
                        vm_st16(I.yv + o, c);
                    }
                }
            }
        } else if (I.tail == V2_T_ROW3) {
            const int nc = (nr + 2)/3;
            if (tid < nc) {
                float v[3];
#pragma unroll
                for (int k = 0; k < 3; k++) {
                    v[k] = tid*3 + k < nr ? tl[tid*3 + k] : 0.0f;
                }
                vm_st16(I.yv + (uint32_t) (wb*nc + tid)*16, (vm_u4) { __float_as_uint(v[0]), __float_as_uint(v[1]), __float_as_uint(v[2]), tok << 16 });
            }
        } else {
            const int nc = (nr + 2)/3;
            if (tid < nc) {
                float v[3];
#pragma unroll
                for (int k = 0; k < 3; k++) {
                    v[k] = tid*3 + k < nr ? tanhf(tl[tid*3 + k]*I.f[0]*I.f[1])*I.f[2] : 0.0f;
                    if (I.yv && tid*3 + k < nr) {
                        ((VM_G float *) I.yv)[wb*nr + tid*3 + k] = v[k];
                    }
                }
                if (I.yh) {
                    vm_st16(I.yh + (uint64_t) (wb*nc + tid)*16, (vm_u4) { __float_as_uint(v[0]), __float_as_uint(v[1]), __float_as_uint(v[2]), tok << 16 });
                }
            }
        }
        __syncthreads();
        v2_stamp(prof ? prof + 3 : nullptr);
        v2_stamp(A.prof && wave == 0 ? A.prof + 8192 + (n & 127)*64 + wb : nullptr);
        V2_KEEP(t0, t1);
    }
}

static __device__ __forceinline__ void v2_comm(const v2_args & A, uint8_t * lds) {
    const VM_C v2_cins * prog = (const VM_C v2_cins *) (uint64_t) A.cprog;
    float X = 0.0f;
    for (int n = 0; n < A.nc; n++) {
        const VM_C v2_cins & I = prog[n];
        uint64_t * prof = A.prof && blockIdx.x == 0 && threadIdx.x < 64 ? A.prof + 4096 + n : nullptr;
        v2_stamp(prof ? prof + 512 : nullptr);
        const uint32_t t0 = v2_touch(A.cprog + n + 1), t1 = v2_touch((const uint8_t *) (A.cprog + n + 1) + 64);
        uint64_t * pr = A.prof && threadIdx.x < 64 ? A.prof + 16384 + (n & 127)*16 + blockIdx.x*4 : nullptr;
        switch (I.op) {
            case V2_C_NORM: v2_c_norm(I, A, lds, X, pr); break;
            case V2_C_GLU:  v2_c_glu(I, A, lds, pr);     break;
            case V2_C_QKV:  v2_c_qkv(I, A, lds, pr);     break;
            case V2_C_AOUT: v2_c_aout(I, A, lds, pr);    break;
            case V2_C_COPY: v2_c_copy(I, A);         break;
            case V2_C_ROPE: v2_c_rope(I, lds);       break;
            default: break;
        }
        if (I.gen) {
            v2_publish(A.flags, A.gen0 + I.gen);
        }
        v2_stamp(prof);
        v2_stamp(pr ? pr + 3 : nullptr);
        V2_KEEP(t0, t1);
    }
}

#ifndef GCN_VM_HELPERS
static __global__ void __launch_bounds__(VM_NTH, 2) vm2_main(const v2_args A) {
    __shared__ __align__(16) uint8_t lds[V2_LDS];
    if (!vm_enter(A.gate, (uint32_t *) lds)) {
        return;
    }
    __builtin_amdgcn_s_dcache_inv();
    __builtin_amdgcn_buffer_wbinvl1();
    if (blockIdx.x < V2_NC) {
        v2_comm(A, lds);
    } else {
        v2_worker(A, lds, (int) blockIdx.x - V2_NC);
    }
}
#endif
