#pragma once

// persistent decode kernel for gfx906: one token of qwen4exp 35B-A3B (Q8_0) through the layers of one card, 60 blocks with a CU each.
// A block owns 8 or 9 units of 4 rows of the residual, keeps them in LDS and computes the matrix rows that end there, and 17 or 18
// units of the linear attention and of the experts. Every wave has its part of the final work of a stage, there are no grid barriers.
// Vectors travel with tokens. q5_: a unit is 4 floats or 4 int8 with their scale, the low byte of the last float is the token.
// q4_ (full attention, output matrix, other cards): chunks of 16 bytes with a 16-bit token; the 2048 rows are divided into 64
// shares, 56 blocks own one, the last 4 own two and leave a part of their matrix rows to the others.

#include "gcn-vm2-kernel.cuh"

#define Q4_INL __attribute__((always_inline))
// any value: without it a variable that is set under a condition stays in registers from the previous layer on
template <typename T> static __device__ __forceinline__ T q4_any() {
    T x;
    asm("" : "=v"(x));
    return x;
}
#define Q4_NB  60
#define Q4_N1  56                   // blocks with one share
#define Q4_NT  512                  // 32 groups of 16 lanes, a group multiplies 256 weights of a row
#ifndef Q4_P
#define Q4_P   4                    // steps in flight
#endif
#define Q4_L_DEAD (60*1024 + 128)   // LDS: not 0 if a wave of the block has quit
#define Q4_LDS (Q4_L_DEAD + 16)

typedef VM_L uint8_t * q4_lds;
typedef float    v2_f3 __attribute__((ext_vector_type(3), aligned(4))); // takes 16 bytes in arrays
typedef uint32_t v2_ub4 __attribute__((vector_size(16)));
typedef vm_f4    vm_f4u __attribute__((aligned(4)));

// exchange area of a card
enum : uint32_t {
    Q4_X_M    = 0,                          // mixed input, 512 chunks of 4 values
    Q4_X_E    = Q4_X_M  + 512*16,           // rows computed for the owners of two shares: block, wave, 2 chunks
    Q4_X_AQ   = Q4_X_E  + Q4_N1*8*2*16,     // queries (1024 chunks), key, value, indexer query (128 each), sums (2*64)
    Q4_X_SEL  = Q4_X_AQ + 1536*16,          // histograms of the pool scores, two areas: 22 chunks per block
    Q4_X_AC   = Q4_X_SEL + 2*Q4_NB*22*16,   // partial results: block, head, 64 chunks
    Q4_X_PM   = Q4_X_AC + Q4_NB*16*64*16,   // their maximum and sum: block, head
    Q5_X_XN   = (Q4_X_PM + Q4_NB*16*16 + 255) & ~255u, // quantized residual * norm weight: stream, 512 units of 8 bytes
    Q5_X_SS   = Q5_X_XN + 2048*8,           // sums of squares: stream, block
    Q5_X_C    = Q5_X_SS + 4*Q4_NB*16,       // rows of the down projection, 64 units of 8 bytes
    Q5_X_GT   = Q5_X_C  + 64*8,             // weights of the block output, 1 chunk per stream
    Q5_X_M    = Q5_X_GT + 4*16,             // mixed input: 512 units of 8 bytes
    Q5_X_MF   = Q5_X_M  + 512*8,            // the same, 4 floats per unit
    Q5_X_QK   = Q5_X_MF + 512*16,           // q and k, 4 floats per unit
    Q5_X_AB   = Q5_X_QK + 1024*16,          // beta, exp(gate), 1 chunk per half head
    Q5_X_A    = Q5_X_AB + 64*16,            // input of the output projection: unit, scale, -, sum of squares
    Q5_X_RL   = Q5_X_A  + 1024*16,          // router logits, 4 per chunk; the gate of the shared expert
    Q5_X_H    = Q5_X_RL + 65*16 + 48,       // hidden values of the 8 experts and the shared one, 1152 units of 8 bytes
    Q5_X_PL   = Q5_X_H  + 1152*8,           // sums of the n-gram layer: stream or value, block
    Q4_X_SIZE = Q5_X_PL + 5*64*16,
};
#define Q4_NONE 0xFFFFFFF0u                 // offset beyond every buffer: the load returns 0

// LDS
enum : int {
    Q5_L_R   = 0,                           // residual [4][64]
    Q5_L_XN  = Q5_L_R  + 1024,              // the same times the norm weight [4][64]
    Q4_L_Z   = Q5_L_XN + 1024,              // full attention: gates [2 shares][64]
    Q5_L_G   = Q4_L_Z  + 512,               // 1/rms of the streams [4]
    Q5_L_ID  = Q5_L_G  + 16,                // experts [8] (int), their weights and the gate of the shared expert [9]
    Q4_L_X   = Q5_L_ID + 80,                // quantized mixed input [2048], scales [64]
    Q4_L_RT  = Q4_L_X  + 2048 + 256,        // cos, sin of the token and of the pool it completes [2][32]
    Q4_L_TK  = Q4_L_RT + 512,               // q4_tok
    Q4_L_W   = Q4_L_TK + 128,               // work area
    // the same area in the other stages, the parts of neighbours do not overlap
    Q5_L_PD = Q4_L_W,                       // down: [2 groups][4 rows][4 streams][8]
    Q5_L_U9 = Q5_L_PD + 1024,               // up: unit 8 [4][4]
    Q5_L_V  = Q5_L_U9 + 64,                 // v, z [2][64]
    Q5_L_Z  = Q5_L_V + 512,
    Q5_L_PQ = Q5_L_Z + 512,                 // q, k, v, z: [56 steps][4 rows][8]
    Q5_L_QL = Q5_L_PQ + 56*128,             // q, k of two heads [2][2][128]
    Q5_L_NL = Q5_L_QL + 2048,               // norms of q, k, their product [2][4]
    Q5_L_EL = Q5_L_NL + 32,                 // beta, exp(gate) [2][2]
    Q5_L_PO = Q5_L_EL + 16,                 // out: [40 rows][16]
    Q5_L_PR = Q5_L_PO + 40*64,              // router: [2 groups][4 rows][32]
    Q5_L_PH = Q5_L_PR + 1024,               // hidden values: [8 + 40 steps][4 rows][8]
    Q5_L_HL = Q5_L_PH + 48*128,             // input of the last matrix [1152][2]
    Q5_L_PE = Q5_L_HL + 9216,               // experts: [36 rows][8]
};

struct q4_hc {
    uint64_t norm, down, up, dump;
};

enum : uint32_t { Q4_K_ATTN = 1, Q4_K_PLE = 2 };

struct q4_ple { // n-gram embedding in front of a layer
    uint64_t emb, key, value, nk, nq, nc, conv, ps, pd;
};

struct q4_layer {
    uint32_t kind;
    float    eps, eps_l2, l2;
    q4_hc    hc[2];
    uint64_t out;
    uint64_t router, shgate, gex, uex, dex, gsh, ush, dsh;               // experts
    union {
        struct { uint64_t qkvz, ab, conv, dt, a, onorm, rs, rd, ss, sd; };             // linear attention: weights, conv state (all cells, own), state
        struct { uint64_t wq, wk, wv, ik, iq, qn, kn, ikn, iqn, kc, vc, ic, pk; };     // full attention: weights, norms, caches of key, value, indexer, pooled keys
    };
    uint64_t ple;
};

struct q4_inputs { // the same for all layers
    uint64_t pcell, pidx;                   // pools: cell of the pooled key, 4 cells
    int32_t  npool, ntop, nkv;
    float    theta;                         // step of the rotary frequencies, 0: no full attention
};

struct q4_tok { // inputs of the token, travel with the arguments
    int32_t pos[4], npos[4];                // of the token, of the first member of the pool it completes
    int32_t nidx[4];                        // cells of this pool
    int32_t tail[4];                        // 3 cells after the last pool
    int32_t cell, icell, s_copy, nrep;      // cache row, that of the indexer, row of the states, cell of the pooled key
    int32_t vis[4];                         // first visible pool, number of visible pools
};
struct q4_upd { // changes of an input array: chunks of 16 bytes from host memory
    uint64_t src, dst;
    int64_t  n;
};

struct q4_args {
    const q4_layer * L;
    uint64_t         x;                     // exchange area
    uint64_t         in, out;               // residual in VRAM
    uint64_t         hin, hout;             // residual in host memory: from the previous, for the next card
    uint32_t *       abort;
    const uint32_t * stop;                  // the host writes the number of the launch here when nobody needs it any more
    uint64_t *       prof;
    vm_gate          gate;
    q4_hc            hd;                    // output head, 0: none
    uint64_t         wout, y;
    int32_t          vrows, r0, r1;         // rows of wout, own part
    int32_t          yo;                    // logit of row 0 of wout
    uint32_t         xt;                    // token of the input of wout
    uint64_t         hx;                    // host memory: this input on its way to the other cards
    uint64_t         yh;                    // host memory: logits, 0: they go to y
    uint32_t *       fin;                   // waves of this card that are done, null: not counted
    uint32_t *       done;                  // host memory: the last launch that is done
    uint32_t         fin_last, run;         // fin after this launch, its number
    uint32_t         tok0;
    int32_t          nl;
    int32_t          embd;                  // the input is an embedding, all streams start with it
    q4_upd           up[4];                 // pool arrays, n-gram embedding
    uint64_t         ds, dd;                // copies of the states: added to the addresses of the old, the new ones
    uint64_t         tap;                   // host memory: inputs of the attention of the layers in tapm, 512 chunks each
    uint32_t         tapm;
    q4_tok           tk;
};

#ifdef Q4_MARK_ASM
#define Q4_OP(name) asm volatile(";OP " name)
#else
#define Q4_OP(name)
#endif

// The weights keep pushing the code out of the L2 cache, and code that comes from memory runs at half the speed (1 us per KB).
// So a few waves read what follows as data: KB kilobytes from here or from a label, 4 per wave, starting with wave FIRST of the card
#ifdef Q4_NO_CODE
#define Q4_LABEL(name)
#define Q4_CODE(FIRST, KB)
#define Q4_CODE_AT(name, FIRST, KB)
#else
#define Q4_LABEL(name) asm volatile("q4_at_" #name ":")
#define Q4_CODE(FIRST, KB) do { uint64_t p_; asm volatile("s_getpc_b64 %0" : "=s"(p_)); q4_code<FIRST, KB>(p_); } while (0)
#define Q4_CODE_AT(name, FIRST, KB) do { uint64_t p_; asm volatile("s_getpc_b64 vcc\n\ts_add_u32 vcc_lo, vcc_lo, q4_at_" #name "@rel32@lo+4\n\t" \
    "s_addc_u32 vcc_hi, vcc_hi, q4_at_" #name "@rel32@hi+12\n\ts_mov_b64 %0, vcc" : "=s"(p_) :: "vcc", "scc"); q4_code<FIRST, KB>(p_); } while (0)
#endif
template <int FIRST, int KB> static __device__ __forceinline__ void q4_code(uint64_t p) {
    const uint32_t i = __builtin_amdgcn_readfirstlane(blockIdx.x*(Q4_NT/64) + (threadIdx.x >> 6)) - FIRST;
    if (i < KB/4) { // the register is free again when the data is there
        asm volatile("global_load_ubyte v127, %0, %1\n\ts_waitcnt vmcnt(0)" :: "v"((uint32_t) ((threadIdx.x & 63)*64)), "s"((p & ~63ull) + i*4096) : "v127", "memory");
    }
}

static __device__ __forceinline__ const VM_C q4_inputs & q4_in(const q4_args & A) { // behind the layers
    return *(const VM_C q4_inputs *) (uint64_t) (A.L + A.nl);
}

#define q4_tk(L, field) __builtin_amdgcn_readfirstlane(*(VM_L const int32_t *) ((L) + Q4_L_TK + offsetof(q4_tok, field)))

// a new copy of the pointer: the fields are loaded where they are used, not kept in registers from one operation to the next
static __device__ __forceinline__ const VM_C q4_layer & q4_lay(const VM_C q4_layer & y) {
    uint64_t p = (uint64_t) &y;
    asm volatile("" : "+s"(p));
    return *(const VM_C q4_layer *) p;
}

#define Q4_OPS 12                           // tokens per half layer

#ifdef Q4_PROF
#define Q4_MARKS 40
static __device__ __forceinline__ void q4_mark(const q4_args & A, int n, int id) { // clock of every wave: layer, place, block, wave
    if (A.prof) {
        const uint64_t t = __builtin_amdgcn_s_memrealtime();
        if ((threadIdx.x & 63) == 0) {
            ((VM_G uint64_t *) A.prof)[((n*Q4_MARKS + id)*Q4_NB + blockIdx.x)*8 + (threadIdx.x >> 6)] = t;
        }
    }
}
#else
#define q4_mark(A, n, id)
#endif

// ---------------------------------------------------------------- helpers

// the block number, opaque to the optimizer like v2_tid(); plain "s" operands do not compile in this kernel
static __device__ __forceinline__ int q4_bid() {
    int b;
    asm volatile("v_readfirstlane_b32 %0, %1" : "=s"(b) : "v"((int) blockIdx.x));
    return b;
}
static __device__ __forceinline__ int q4_sh0(int b) { return b < Q4_N1 ? b : 2*b - Q4_N1; } // first share of block b
static __device__ __forceinline__ int q4_nsh(int b) { return b < Q4_N1 ? 1 : 2; }

// barrier for LDS only: __syncthreads() also waits for all loads and stores in flight
static __device__ __forceinline__ void q4_lsync() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

// Launches that nobody needs. A wave that finds out ends at once: barriers do not wait for it, and the others miss its results
// and look at the flag themselves. For the compiler the wave goes on, the way out is a piece of assembler that all of them share.
#ifndef Q4_SPINS
#define Q4_SPINS 31                         // rounds of a poll before the flag is looked at, 2^n - 1
#endif
#define Q4_ARG(f) [f] "i"(offsetof(q4_args, f))
#define Q4_KA     [ka] "s"((uint64_t) __builtin_amdgcn_kernarg_segment_ptr())
static_assert(offsetof(q4_args, done) == offsetof(q4_args, fin) + 8 && offsetof(q4_args, run) == offsetof(q4_args, fin_last) + 4, "");

// vcc: arguments, m0: place of a poll that has waited too long; once per kernel, in its first block: 77 and 78 are the last ones before a use
static __device__ __forceinline__ void q4_way_out() {
    asm volatile("s_branch 9f\n77:\n\ts_load_dwordx2 s[0:1], vcc, %[abort]\n\ts_waitcnt lgkmcnt(0)\n\tv_mov_b32_e32 v0, 0\n\tv_mov_b32_e32 v1, m0\n\t"
                 "global_store_dword v0, v1, s[0:1]\n"
                 "78:\n\ts_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_mov_b64 exec, 1\n\tv_mov_b32_e32 v0, %[dead]\n\tv_mov_b32_e32 v1, 1\n\tds_write_b32 v0, v1\n\t"
                 "s_load_dwordx4 s[0:3], vcc, %[fin]\n\ts_load_dwordx2 s[4:5], vcc, %[fin_last]\n\ts_waitcnt lgkmcnt(0)\n\ts_cmp_eq_u64 s[0:1], 0\n\ts_cbranch_scc1 8f\n\t"
                 "s_mov_b32 s6, 1\n\ts_atomic_add s6, s[0:1], 0x0 glc\n\ts_waitcnt lgkmcnt(0)\n\ts_add_u32 s6, s6, 1\n\ts_cmp_eq_u32 s6, s4\n\ts_cbranch_scc0 8f\n\t"
                 "v_mov_b32_e32 v0, 0\n\tv_mov_b32_e32 v1, s5\n\tglobal_store_dword v0, v1, s[2:3]\n\ts_waitcnt vmcnt(0)\n8:\n\ts_endpgm\n9:"
                 :: Q4_ARG(abort), Q4_ARG(fin), Q4_ARG(fin_last), [dead] "i"(Q4_L_DEAD) : "memory");
}
// asks for the number of the launch to stop, takes about 1 us; the wave may go on with something else meanwhile
static __device__ __forceinline__ uint32_t q4_ask_stop() {
    uint32_t v;
    asm volatile("s_load_dwordx2 vcc, %[ka], %[stop]\n\ts_waitcnt lgkmcnt(0)\n\ts_load_dword %[v], vcc, 0x0 glc" : [v] "=&s"(v) : Q4_KA, Q4_ARG(stop) : "vcc", "memory");
    return v;
}
static __device__ __forceinline__ void q4_check_stop(uint32_t v) {
    asm volatile("s_load_dword vcc_lo, %[ka], %[run]\n\ts_waitcnt lgkmcnt(0)\n\ts_cmp_eq_u32 vcc_lo, %[v]\n\ts_mov_b64 vcc, %[ka]\n\ts_cbranch_scc1 78b"
                 :: [v] "s"(v), Q4_KA, Q4_ARG(run) : "vcc", "scc", "memory");
}
// behind a barrier, where the results of the other waves become addresses
static __device__ __forceinline__ void q4_check_dead() {
    uint32_t v = Q4_L_DEAD;
    asm volatile("ds_read_b32 %[v], %[v]\n\ts_waitcnt lgkmcnt(0)\n\tv_readfirstlane_b32 vcc_lo, %[v]\n\ts_cmp_lg_u32 vcc_lo, 0\n\ts_mov_b64 vcc, %[ka]\n\ts_cbranch_scc1 78b"
                 : [v] "+v"(v) : Q4_KA : "vcc", "scc", "memory");
}
// after spin rounds without the data
template <int PLACE> static __device__ __forceinline__ void q4_look_up(uint32_t spin) {
    q4_check_stop(q4_ask_stop());
    asm volatile("s_mov_b32 m0, %[place]\n\ts_cmp_ge_u32 %[spin], %[most]\n\ts_cbranch_scc1 77b"
                 :: [spin] "s"(spin), [place] "i"(PLACE), [most] "i"(V2_SPIN) : "scc", "m0", "memory");
}
// 16-byte chunks, the token is the upper half of the last word
static __device__ __forceinline__ vm_u4 q4_wait(uint64_t p, uint32_t tok) {
    vm_u4 r = vm_ld16(p);
    uint32_t spin = 0;
    for (;;) {
        const bool miss = (r.w >> 16) != tok;
        if (__builtin_amdgcn_ballot_w64(miss) == 0) {
            break;
        }
        if (miss) {
            r = vm_ld16(p);
        }
        if (__builtin_expect((++spin & Q4_SPINS) == 0, 0)) {
            q4_look_up<1>(spin);
        }
    }
    return r;
}

struct q4_slot {
    vm_u4    w;
    uint32_t d;
};

static __device__ __forceinline__ __amdgpu_buffer_rsrc_t q4_rsrc(uint64_t p, uint32_t n) {
    return __builtin_amdgcn_make_buffer_rsrc((void *) p, (short) 0, n, 0x00027000);
}
static __device__ __forceinline__ vm_u4 q4_ld16(__amdgpu_buffer_rsrc_t r, uint32_t vo, uint32_t so) {
    return __builtin_bit_cast(vm_u4, __builtin_amdgcn_raw_buffer_load_b128(r, vo, so, 3));
}
// row of a repacked Q8_0 matrix with M rows, KP groups per row incl. padding; row < 0: zeros
template <int KP> static __device__ __forceinline__ q4_slot q4_row(uint64_t p, uint32_t M, int row, uint32_t vw, uint32_t vs) {
    const bool     ok = row >= 0;
    const uint32_t r  = ok ? row : 0;
    const auto     b  = q4_rsrc(p, ok ? M*KP*34 : 0u);
    q4_slot s;
    s.w = q4_ld16(b, vw, r*(KP*32));
    s.d = (uint32_t) __builtin_amdgcn_raw_buffer_load_b16(b, vs, (ok ? M*KP*32 : 0u) + r*(KP*2), 3);
    return s;
}
static __device__ __forceinline__ float q4_dot(const q4_slot & s, vm_u4 a) {
    int t;
    VM_DOT4Z(t, s.w.x, a.x); VM_DOT4(t, s.w.y, a.y); VM_DOT4(t, s.w.z, a.z); VM_DOT4(t, s.w.w, a.w);
    return (float) t*vm_h2f(s.d);
}
static __device__ __forceinline__ float q4_sum4(float x) {
    x += vm_dppf<0x4E>(x);
    x += vm_dppf<0xB1>(x);
    return x;
}
static __device__ __forceinline__ float q4_sum8(float x) {
    x += vm_dppf<0x141>(x);
    return q4_sum4(x);
}
static __device__ __forceinline__ float q4_dot4(vm_f4 a, vm_f4 b) {
    return a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
}
static __device__ __forceinline__ float q4_sigm(float x) { return 1.0f/(1.0f + v2_exp(-x)); }
static __device__ __forceinline__ float q4_silu(float x) { return x*q4_sigm(x); }

static __device__ __forceinline__ vm_u4 q4_f3(float a, float b, float c, uint32_t tok) {
    return (vm_u4) { __float_as_uint(a), __float_as_uint(b), __float_as_uint(c), tok << 16 };
}
static __device__ __forceinline__ v2_f3 q4_g3(vm_u4 v) {
    return (v2_f3) { __uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z) };
}
// 4 floats without their low 8 bits
static __device__ __forceinline__ vm_u4 q4_pack4(vm_f4 v, uint32_t tok) {
    const vm_u4 x = __builtin_bit_cast(vm_u4, v) >> 8u;
    return (vm_u4) { x.x | (x.y << 24), (x.y >> 8) | (x.z << 16), (x.z >> 16) | (x.w << 8), tok << 16 };
}
static __device__ __forceinline__ vm_f4 q4_unpack4(vm_u4 w) {
    const vm_u4 x = { w.x << 8, (w.y << 16) | ((w.x >> 16) & 0xFF00), (w.z << 24) | ((w.y >> 8) & 0xFFFF00), w.z & 0xFFFFFF00 };
    return __builtin_bit_cast(vm_f4, x);
}

// group of 32 values, 4 per lane
static __device__ __forceinline__ uint32_t q4_quant(vm_f4 v, float & d) {
    const float a   = vm_max8(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    const float inv = a > 0.0f ? 127.0f/a : 0.0f;
    d = a/127.0f;
    const int q0 = (int) roundf(v.x*inv), q1 = (int) roundf(v.y*inv), q2 = (int) roundf(v.z*inv), q3 = (int) roundf(v.w*inv);
    return (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((uint32_t) (q3 & 0xFF) << 24);
}
// lane t takes the chunks t, t + 512, ... < N; off(c): place in the exchange area or Q4_NONE, put(c, words)
template <int N, class O, class F>
static __device__ __forceinline__ void q4_gather(const q4_args & A, uint32_t tok, O && off, F && put) {
    constexpr int IT = (N + Q4_NT - 1)/Q4_NT;
    const int  t = v2_tid();
    const auto r = q4_rsrc(A.x, Q4_X_SIZE);
    tok &= 0xFFFF;
    vm_u4 v[IT];
#pragma unroll
    for (int k = 0; k < IT; k++) {
        const int c = t + k*Q4_NT;
        v[k] = q4_ld16(r, c < N ? off(c) : Q4_NONE, 0);
    }
#pragma unroll
    for (int k = 0; k < IT; k++) {
        const int      c = t + k*Q4_NT;
        const uint32_t o = c < N ? off(c) : Q4_NONE;
        if (o != Q4_NONE) {
            vm_u4 x = v[k];
            if ((x.w >> 16) != tok) {
                x = q4_wait(A.x + o, tok);
            }
            put(c, x);
        }
    }
}

// the mixed input: every lane gets 4 values, the quantized vector goes to LDS
static __device__ __forceinline__ vm_f4 q4_take_mixed(const q4_args & A, q4_lds L, uint32_t tok) {
    vm_f4 x = { 0.0f, 0.0f, 0.0f, 0.0f };
    q4_gather<512>(A, tok, [&](int c) Q4_INL { return Q4_X_M + (uint32_t) c*16; }, [&](int, vm_u4 v) Q4_INL { x = q4_unpack4(v); });
    const int t = v2_tid();
    float d;
    const uint32_t q = q4_quant(x, d);
    ((VM_L uint32_t *) (L + Q4_L_X))[t] = q;
    if ((t & 7) == 0) {
        ((VM_L float *) (L + Q4_L_X + 2048))[t >> 3] = d;
    }
    return x;
}

// ns steps with Q4_P loads in flight. The slots are loaded in a fixed order and unconditionally (load() returns zeros beyond the
// end), so the compiler waits for one step at a time; the last round has no loads that would delay the results.
// extra() runs after the first E steps
template <int E, class S, class LD, class ST, class EX>
static __device__ __forceinline__ void q4_run(S * s, int ns, LD && load, ST && step, EX && extra) {
    for (int i = 0; ; i += Q4_P) {
        if (i + Q4_P >= ns) {
#pragma unroll
            for (int p = 0; p < Q4_P; p++) {
                step(s[p], i + p);
            }
            break;
        }
#pragma unroll
        for (int p = 0; p < Q4_P; p++) {
            step(s[p], i + p);
            load(s[p], i + Q4_P + p);
            if (p == E - 1 && i == 0) {
                extra();
            }
        }
    }
}

// Rows computed for the blocks with two shares. P[step][32]: partial sums of the groups of lanes, a wave has 4 of them.
// Every wave sends its sums of the first 4 steps
static __device__ __forceinline__ void q4_send_extra(const q4_args & A, VM_L const float * P, uint32_t tok) {
    const int t = v2_tid(), l = t & 15, w = t >> 6;
    if ((t & 63) < 16) {
        float x = P[(l >> 2)*32 + w*4 + (l & 3)];
        x += vm_dppf<0xB1>(x);
        x += vm_dppf<0x4E>(x);
        const float y = vm_dppf<0x104>(x), z = vm_dppf<0x108>(x);
        if (l == 0 || l == 12) {
            vm_st16(A.x + Q4_X_E + (q4_bid()*8 + w)*32 + (l ? 16 : 0), q4_f3(x, y, z, tok));
        }
    }
}
// the owner puts F steps into the rows g0.. of P
template <int F> static __device__ __forceinline__ void q4_take_extra(const q4_args & A, VM_L float * P, int g0, uint32_t tok) {
    const int k = q4_bid() - Q4_N1;
    q4_gather<F*8>(A, tok, [&](int c) Q4_INL {
        const int x = k*F + (c >> 3), j = x/Q4_N1, h = x - j*Q4_N1;
        return Q4_X_E + (uint32_t) ((h*8 + (c & 7))*2 + j/3)*16;
    }, [&](int c, vm_u4 v) Q4_INL {
        const int   x = k*F + (c >> 3), j = x/Q4_N1;
        const v2_f3 f = q4_g3(v);
        *(VM_L vm_f4 *) (P + (g0 + (c >> 3))*32 + (c & 7)*4) = (vm_f4) { j == 1 ? f.y : j == 2 ? f.z : f.x, 0.0f, 0.0f, 0.0f };
    });
}

// tells the host that everything is written
static __device__ __forceinline__ void q4_done(const q4_args & A) {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    if (A.fin && vm_s_add(vm_sptr(A.fin), 1) + 1 == A.fin_last && (threadIdx.x & 63) == 0) {
        *(VM_G volatile uint32_t *) A.done = A.run;
    }
}

#define Q5_WAVE() __builtin_amdgcn_readfirstlane((int) (threadIdx.x >> 6))

static __device__ __forceinline__ int q5_u0(int b) { return 512*b/Q4_NB; }  // first unit of the residual
static __device__ __forceinline__ int q5_c0(int b) { return 1024*b/Q4_NB; } // first unit of 4096 rows
static __device__ __forceinline__ uint32_t q5_tok(uint32_t t) { return t % 255u + 1u; } // never 0: the area starts with zeros

// ---------------------------------------------------------------- helpers for units

#ifndef Q5_P
#define Q5_P 4                              // steps in flight: 2 or 4
#endif

static __device__ __forceinline__ vm_u4 q5_ld(const q4_args & A, uint32_t vo, uint32_t so) {
    return q4_ld16(q4_rsrc(A.x, Q4_X_SIZE), vo, so);
}
static __device__ __forceinline__ void q5_st16(const q4_args & A, uint32_t vo, uint32_t so, vm_u4 v) {
    __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(v2_ub4, v), q4_rsrc(A.x, Q4_X_SIZE), vo, so, 3);
}
typedef uint32_t v2_ub2 __attribute__((vector_size(8)));
static __device__ __forceinline__ void q5_st8(const q4_args & A, uint32_t vo, uint32_t so, uint32_t x, uint32_t y) {
    const v2_ub2 v = { x, y };
    __builtin_amdgcn_raw_buffer_store_b64(v, q4_rsrc(A.x, Q4_X_SIZE), vo, so, 3);
}
// reads x again in the lanes "on" until the token is there; TWO: the chunk has two units
template <bool TWO> static __device__ __forceinline__ void q5_poll(const q4_args & A, vm_u4 & x, uint32_t vo, uint32_t so, uint32_t tok, bool on) {
    uint32_t spin = 0;
    for (;;) {
        const bool miss = on && ((x.w & 0xFF) != tok || (TWO && (x.y & 0xFF) != tok));
        if (__builtin_amdgcn_ballot_w64(miss) == 0) {
            break;
        }
        if (miss) {
            x = q5_ld(A, vo, so);
        }
        if (__builtin_expect((++spin & Q4_SPINS) == 0, 0)) {
            q4_look_up<2>(spin);
        }
    }
    x.w &= 0xFFFFFF00u; // the values must not depend on the token
    if (TWO) {
        x.y &= 0xFFFFFF00u;
    }
}
static __device__ __forceinline__ float q5_f(uint32_t x) { return __uint_as_float(x); }

// 16 products with a scale for every 4 of them
static __device__ __forceinline__ float q5_dot(const q4_slot & s, vm_u4 a, vm_f4 d) {
    int t0, t1, t2, t3;
    VM_DOT4Z(t0, s.w.x, a.x); VM_DOT4Z(t1, s.w.y, a.y); VM_DOT4Z(t2, s.w.z, a.z); VM_DOT4Z(t3, s.w.w, a.w);
    return ((float) t0*d.x + (float) t1*d.y + (float) t2*d.z + (float) t3*d.w)*vm_h2f(s.d);
}
// sums of 4 vectors over 16 lanes: the lanes 4p.. get the sum of y[p]
static __device__ __forceinline__ float q5_fold4(float y0, float y1, float y2, float y3) {
    float u, w, z;
    asm("s_nop 1\n\t"
        "v_add_f32_dpp %0, %3, %3 row_ror:8 row_mask:0xf bank_mask:0xf\n\t"
        "v_add_f32_dpp %1, %4, %4 row_ror:8 row_mask:0xf bank_mask:0xf\n\t"
        "v_add_f32_dpp %0, %5, %5 row_ror:8 row_mask:0xf bank_mask:0xc\n\t"
        "v_add_f32_dpp %1, %6, %6 row_ror:8 row_mask:0xf bank_mask:0xc\n\t"
        "s_nop 0\n\t"
        "v_add_f32_dpp %2, %0, %0 row_ror:12 row_mask:0xf bank_mask:0xf\n\t"
        "v_add_f32_dpp %2, %1, %1 row_ror:4 row_mask:0xf bank_mask:0xa\n\t"
        "s_nop 1\n\t"
        "v_add_f32_dpp %2, %2, %2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
        "s_nop 1\n\t"
        "v_add_f32_dpp %2, %2, %2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf"
        : "=&v"(u), "=&v"(w), "=&v"(z) : "v"(y0), "v"(y1), "v"(y2), "v"(y3));
    return z;
}
// sum over the 4 quads of 16 lanes, every quad gets it
static __device__ __forceinline__ float q5_quads(float x) {
    x += vm_dppf<0x124>(x);
    x += vm_dppf<0x128>(x);
    return x;
}
// 4 lanes with one value each: 4 x int8 and their scale with the token. C1, C2: DPP modes that reach the others, i: place of the lane
template <int C1, int C2> static __device__ __forceinline__ void q5_quantc(float x, int i, uint32_t tok, uint32_t & q, uint32_t & d) {
    float m = fabsf(x);
    m = fmaxf(m, vm_dppf<C1>(m));
    m = fmaxf(m, vm_dppf<C2>(m));
    d = __float_as_uint(m*(1.0f/127.0f)) & 0xFFFFFF00u;
    const float v = x*__builtin_amdgcn_rcpf(q5_f(d)) + 128.0f;
    d |= tok;
    asm("v_cvt_pk_u8_f32 %0, %1, %2, 0" : "=v"(q) : "v"(v), "v"(i));
    q |= vm_dpp<C1>(q);
    q |= vm_dpp<C2>(q);
    q ^= 0x80808080u;
}
static __device__ __forceinline__ void q5_quant(float x, uint32_t tok, uint32_t & q, uint32_t & d) { // a quad of lanes
    q5_quantc<0xB1, 0x4E>(x, v2_tid() & 3, tok, q, d);
}
// the same for 4 values of a lane
static __device__ __forceinline__ void q5_quant4(vm_f4 v, uint32_t tok, uint32_t & q, uint32_t & d) {
    const float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    d = __float_as_uint(m*(1.0f/127.0f)) & 0xFFFFFF00u;
    const vm_f4 x = v*__builtin_amdgcn_rcpf(q5_f(d)) + 128.0f;
    d |= tok;
    asm("v_cvt_pk_u8_f32 %0, %1, 0, 0\n\tv_cvt_pk_u8_f32 %0, %2, 1, %0\n\tv_cvt_pk_u8_f32 %0, %3, 2, %0\n\tv_cvt_pk_u8_f32 %0, %4, 3, %0"
        : "=&v"(q) : "v"(x.x), "v"(x.y), "v"(x.z), "v"(x.w));
    q ^= 0x80808080u;
}
// a quad of lanes with one value each: 4 floats, for the first lane
static __device__ __forceinline__ vm_f4 q5_quad4(float x) { return (vm_f4) { x, vm_dppf<0x55>(x), vm_dppf<0xAA>(x), vm_dppf<0xFF>(x) }; }
static __device__ __forceinline__ vm_u4 q5_f4(vm_f4 v, uint32_t tok) {
    vm_u4 x = __builtin_bit_cast(vm_u4, v);
    x.w = (x.w & 0xFFFFFF00u) | tok;
    return x;
}
static __device__ __forceinline__ float q5_add4(vm_f4 v) { return v.x + v.y + v.z + v.w; }
static __device__ __forceinline__ float q5_add8(VM_L const float * p) {
    const vm_f4 a = ((VM_L const vm_f4 *) p)[0], b = ((VM_L const vm_f4 *) p)[1];
    return q5_add4(a + b);
}
static __device__ __forceinline__ float q5_bperm(float x, int lane) { return __uint_as_float(__builtin_amdgcn_ds_bpermute(lane*4, __float_as_int(x))); }

// ns steps with Q5_P loads in flight, 4 steps are folded together: put(first step, sums)
template <class LD, class US, class PU>
static __device__ __forceinline__ void q5_run(q4_slot * s, int ns, LD && load, US && use, PU && put) {
    for (int i = 0; ; i += 4) {
        float y[4];
        if (i + 4 >= ns) {
#pragma unroll
            for (int p = 0; p < 4; p++) {
                y[p] = use(s[p % Q5_P], i + p);
                if (p + Q5_P < 4) {
                    load(s[p % Q5_P], i + p + Q5_P);
                }
            }
            put(i, q5_fold4(y[0], y[1], y[2], y[3]));
            break;
        }
#pragma unroll
        for (int p = 0; p < 4; p++) {
            y[p] = use(s[p % Q5_P], i + p);
            load(s[p % Q5_P], i + p + Q5_P);
        }
        put(i, q5_fold4(y[0], y[1], y[2], y[3]));
    }
}

// ---------------------------------------------------------------- residual: waves 0..3 have a stream each, a lane has a row

static __device__ __forceinline__ void q5_res(const q4_args & A, q4_lds L, int w, float r, float nw, bool pub, uint32_t ti, uint64_t dump, uint64_t host) {
    const int  l = v2_tid() & 63, b = q4_bid(), u0 = q5_u0(b), ni = 4*(q5_u0(b + 1) - u0);
    const bool on = l < ni;
    ((VM_L float *) (L + Q5_L_R))[w*64 + l] = r;
    if (pub) {
        const uint32_t tok = q5_tok(ti);
        const float    x   = r*nw;
        ((VM_L float *) (L + Q5_L_XN))[w*64 + l] = x;
        uint32_t q, d;
        q5_quant(x, tok, q, d);
        if (on && (l & 3) == 0) {
            q5_st8(A, l*2, Q5_X_XN + (w*512 + u0)*8, q, d);
        }
        const float ss = vm_sum16(r*r), s3 = vm_lane(ss, 0) + vm_lane(ss, 16) + vm_lane(ss, 32);
        if (l == 0) {
            q5_st16(A, 0, Q5_X_SS + (w*Q4_NB + b)*16, (vm_u4) { __float_as_uint(s3), 0, 0, tok });
        }
    }
    if (dump && on) {
        ((VM_G float *) dump)[w*2048 + 4*u0 + l] = r;
    }
    if (host) { // the format of the first version: share, stream, 8 chunks
        const vm_f4 v = q5_quad4(r);
        const int   i = 4*u0 + l;
        if (on && (l & 3) == 0) {
            vm_st16(host + ((i >> 5)*32 + w*8 + ((i & 31) >> 2))*16, q4_pack4(v, A.tok0));
        }
    }
}
// weights of the norm behind this half layer and the residual, waves 0..3
static __device__ __forceinline__ void q5_res_load(q4_lds L, int w, uint64_t norm, float & r, float & nw) {
    const int l = v2_tid() & 63, b = q4_bid(), u0 = q5_u0(b), ni = 4*(q5_u0(b + 1) - u0);
    r  = ((VM_L float *) (L + Q5_L_R))[w*64 + l];
    nw = __builtin_bit_cast(float, __builtin_amdgcn_raw_buffer_load_b32(q4_rsrc(norm, norm ? 32768 : 0), l < ni ? l*4 : Q4_NONE, (w*2048 + 4*u0)*4, 0));
}
// first residual: from the card before, from VRAM or the embedding
static __device__ __forceinline__ void q5_first(const q4_args & A, q4_lds L, uint64_t norm) {
    const int w = Q5_WAVE(), l = v2_tid() & 63, b = q4_bid(), u0 = q5_u0(b), ni = 4*(q5_u0(b + 1) - u0);
    if (w < 4) {
        const int i = 4*u0 + l;
        float r = 0.0f, r0, nw;
        if (A.hin) {
            const uint32_t tok = A.tok0 & 0xFFFF;
            const uint64_t p   = A.hin + (uint64_t) ((i >> 5)*32 + w*8 + ((i & 31) >> 2))*16;
            uint32_t spin = 0;
            while (__builtin_amdgcn_readfirstlane(((const VM_G volatile uint32_t *) p)[3] >> 16) != tok) { // takes milliseconds
                __builtin_amdgcn_s_sleep(12);
                q4_look_up<3>(++spin);
            }
            if (l < ni) {
                const vm_f4 v = q4_unpack4(q4_wait(p, tok));
                const int   j = l & 3;
                r = j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w;
            }
        } else if (l < ni) {
            r = ((const VM_G float *) A.in)[(A.embd ? 0 : w*2048) + i];
        }
        q5_res_load(L, w, norm, r0, nw);
        q5_res(A, L, w, r, nw, norm != 0, A.tok0, 0, 0);
    }
}

// ---------------------------------------------------------------- loads of the stages

struct q5_ld_down { // rows 4b.., the blocks from 55 on also have the groups 60..
    uint64_t w; int rows;
    __device__ __forceinline__ int second(int b) const { return b >= 55 && 4*(b + 5) < rows ? b + 5 : -1; }
    __device__ __forceinline__ void operator()(q4_slot & s, int k) const {
        const int t = v2_tid(), b = q4_bid(), g = k < 4 ? b : second(b);
        s = q4_row<257>(w, rows ? rows : 256, !rows || g < 0 ? -1 : 4*g + (k & 3), t*16, (t >> 1)*2);
    }
};
struct q5_ld_up { // 0..3: a stream each, a wave has 4 rows of the units 0..7; 4: unit 8, waves 0..3 have a stream each
    uint64_t w;
    __device__ __forceinline__ void operator()(q4_slot & s, int k) const {
        const int t = v2_tid(), b = q4_bid(), wv = Q5_WAVE(), c = t & 15, r = 4*q5_u0(b);
        const int row = k < 4 ? k*2048 + r + 4*wv : wv < 4 ? wv*2048 + r + 32 : -1, g = (t >> 4) & 3;
        s = q4_row<9>(w, 8192, row, g*288 + c*16, g*18 + (c >> 1)*2);
    }
};
struct q5_split { // units of q and k: with those of v, z and beta, alpha every block has 51 or 52 steps
    uint32_t v[Q4_NB];
    __host__ __device__ constexpr q5_split() : v() {
        uint32_t k = 0;
        for (uint32_t b = 0; b < Q4_NB; b++) {
            const uint32_t nc = 1024*(b + 1)/Q4_NB - 1024*b/Q4_NB, n = 52 - 2*nc - (b < 16) - (32*(b + 1)/Q4_NB - 32*b/Q4_NB);
            v[b] = k | (n << 16);
            k += n;
        }
    }
};
static __constant__ constexpr q5_split q5_qk;

struct q5_ld_qkvz { // beta and alpha, q and k, v, z
    uint64_t w, ab;
    uint32_t vw, vs;
    int      b, e, k0, nk, c0, nc;
    __device__ __forceinline__ q5_ld_qkvz(uint64_t p, uint64_t q) {
        const int t = v2_tid(), l = t & 15, qw = t >> 4;
        w = p; ab = q; b = q4_bid();
        const uint32_t k = q5_qk.v[b];
        e = b < 16; k0 = k & 0xFFFF; nk = k >> 16; c0 = q5_c0(b); nc = q5_c0(b + 1) - c0;
        vw = (qw >> 3)*2080 + (qw & 7)*256 + l*16; vs = (qw >> 3)*130 + (qw & 7)*16 + (l >> 1)*2;
    }
    __device__ __forceinline__ int steps() const { return e + nk + 2*nc; }
    __device__ __forceinline__ void operator()(q4_slot & s, int j) const {
        const int i = j - e;
        const int r = i < 0 ? 4*b : i < nk ? 4*(k0 + i) : i < nk + nc ? 4096 + 4*(c0 + i - nk) : i < nk + 2*nc ? 8192 + 4*(c0 + i - nk - nc) : -1;
        s = q4_row<65>(i < 0 ? ab : w, i < 0 ? 64 : 12288, r, vw, vs);
    }
};
struct q5_ld_out { // 2 rows per step, a wave has a quarter of a row
    uint64_t w;
    uint32_t vw, vs;
    int      u0, nu;
    __device__ __forceinline__ q5_ld_out(uint64_t p) {
        const int t = v2_tid(), l = t & 15, qw = t >> 4, b = q4_bid();
        w = p; u0 = q5_u0(b); nu = q5_u0(b + 1) - u0;
        vw = (qw >> 4)*4128 + (qw & 15)*256 + l*16; vs = (qw >> 4)*258 + (qw & 15)*16 + (l >> 1)*2;
    }
    __device__ __forceinline__ void operator()(q4_slot & s, int j) const { s = q4_row<129>(w, 2048, j < 2*nu ? 4*u0 + 2*j : -1, vw, vs); }
};
struct q5_ld_router { // f32: rows 4b.., 50 <= b < 54 also the groups 60.., 54: the gate of the shared expert
    uint64_t w, g;
    __device__ __forceinline__ void operator()(q4_slot & s, int k) const {
        const int  t = v2_tid(), b = q4_bid();
        const bool x = k >= 4, on = !x || (b >= 50 && (b < 54 || (b == 54 && k == 4)));
        s.w = q4_ld16(q4_rsrc(x && b == 54 ? g : w, on ? 256*8192 : 0), t*16, x ? (b == 54 ? 0 : (4*(b + 10) + k - 4)*8192) : (4*b + k)*8192);
        s.d = 0;
    }
};
struct q5_ld_exp1 { // gate and up take turns, a unit has 4 rows of both
    uint64_t gsh, ush, gex, uex;
    uint32_t vw, vs, i0, i1;
    int      s0, sn, x0, xn, ub;
    __device__ __forceinline__ q5_ld_exp1(const VM_C q4_layer & Y) {
        const int t = v2_tid(), l = t & 15, qw = t >> 4, b = q4_bid();
        gsh = Y.gsh; ush = Y.ush; gex = Y.gex; uex = Y.uex;
        s0 = 128*(b ^ 1)/Q4_NB; sn = 128*((b ^ 1) + 1)/Q4_NB - s0; x0 = q5_c0(b); xn = q5_c0(b + 1) - x0; ub = ((x0 >> 7) + 1)*128 - x0;
        i0 = i1 = 0;
        vw = (qw >> 3)*2080 + (qw & 7)*256 + l*16; vs = (qw >> 3)*130 + (qw & 7)*16 + (l >> 1)*2;
    }
    __device__ __forceinline__ void shared(q4_slot & s, int j) const { s = q4_row<65>(j & 1 ? ush : gsh, 512, (j >> 1) < sn ? 4*(s0 + (j >> 1)) : -1, vw, vs); }
    __device__ __forceinline__ void ids(q4_lds L) {
        VM_L const uint32_t * id = (VM_L const uint32_t *) (L + Q5_L_ID);
        const int e = x0 >> 7;
        i0 = __builtin_amdgcn_readfirstlane(id[e]);
        i1 = __builtin_amdgcn_readfirstlane(id[e < 7 ? e + 1 : 7]);
    }
    __device__ __forceinline__ void operator()(q4_slot & s, int j) const {
        const int n = j >> 1;
        s = q4_row<65>((j & 1 ? uex : gex) + (uint64_t) (n < ub ? i0 : i1)*(512*65*34), 512, n < xn ? 4*((x0 + n) & 127) : -1, vw, vs);
    }
};
struct q5_ld_exp2 { // two steps of 16 rows per expert, then unit 8 of 4 experts per step
    uint64_t dex, dsh;
    VM_L const uint32_t * ID;
    uint32_t vw, vs;
    int      u0, nu, wv;
    __device__ __forceinline__ q5_ld_exp2(q4_lds L, uint64_t e, uint64_t h) {
        const int t = v2_tid(), l = t & 15, qw = t >> 4, b = q4_bid();
        dex = e; dsh = h; ID = (VM_L const uint32_t *) (L + Q5_L_ID); u0 = q5_u0(b); nu = q5_u0(b + 1) - u0; wv = Q5_WAVE();
        vw = ((qw & 3) >> 1)*544 + (qw & 1)*256 + l*16; vs = ((qw & 3) >> 1)*34 + (qw & 1)*16 + (l >> 1)*2;
    }
    __device__ __forceinline__ void two(q4_slot & s, int j) const { // half j & 1 of the own rows, expert j >> 1 < 8
        const uint32_t id = __builtin_amdgcn_readfirstlane(ID[j >> 1]);
        s = q4_row<17>(dex + (uint64_t) id*(2048*17*34), 2048, 4*u0 + 16*(j & 1) + 2*wv, vw, vs);
    }
    __device__ __forceinline__ void shared(q4_slot & s, int k) const { s = q4_row<17>(dsh, 2048, 4*u0 + 16*k + 2*wv, vw, vs); }
    __device__ __forceinline__ void nine(q4_slot & s, int k) const { // unit 8, experts 4k..; 8 is the shared one
        const uint32_t id = __builtin_amdgcn_readfirstlane(ID[(4*k + (wv >> 1)) & 7]);
        s = q4_row<17>(k < 2 ? dex + (uint64_t) id*(2048*17*34) : dsh, 2048, nu == 9 && (k < 2 || wv < 2) ? 4*u0 + 32 + 2*(wv & 1) : -1, vw, vs);
    }
};

// ---------------------------------------------------------------- hyper-connection, down projection (8192 x 260, output head: 256)

static __device__ __forceinline__ void q5_down(const q4_args & A, q4_lds L, float eps, uint32_t ti, uint32_t to, const q5_ld_down & ld, q4_slot * s, int n) {
    Q4_OP("down");
    const int t = v2_tid(), l = t & 63, w = Q5_WAVE(), b = q4_bid(), g2 = ld.second(b);
    const bool ask = b == 0 && w == 7; // the others find out when its results do not come
    uint32_t st = 0;
    if (ask) {
        st = q4_ask_stop();
    }
    const uint32_t tok = q5_tok(ti);
#pragma unroll
    for (int p = 0; p < 4; p++) {
        ld(s[p], p);
    }
    if (g2 >= 0) {
#pragma unroll
        for (int p = 4; p < 8; p++) {
            ld(s[p], p);
        }
    } else {
#pragma unroll
        for (int p = 4; p < 8; p++) {
            s[p].w = q4_any<vm_u4>();
            s[p].d = q4_any<uint32_t>();
        }
    }
    vm_u4 x0 = q5_ld(A, t*32, Q5_X_XN), x1 = q5_ld(A, t*32, Q5_X_XN + 16), z = q4_any<vm_u4>();
    const uint32_t zo = l < Q4_NB ? l*16 : Q4_NONE, zs = Q5_X_SS + (w & 3)*Q4_NB*16;
    if (w >= 4) {
        z = q5_ld(A, zo, zs);
    }
    q5_poll<true>(A, x0, t*32, Q5_X_XN, tok, true);
    q5_poll<true>(A, x1, t*32, Q5_X_XN + 16, tok, true);
    if (ask) {
        q4_check_stop(st);
    }
    q4_mark(A, n, 0);
    const vm_u4 a = { x0.x, x0.z, x1.x, x1.z };
    const vm_f4 d = { q5_f(x0.y), q5_f(x0.w), q5_f(x1.y), q5_f(x1.w) };
    VM_L float * const PD = (VM_L float *) (L + Q5_L_PD), * const G = (VM_L float *) (L + Q5_L_G);
    const int at = ((l >> 2) & 3)*32 + (w >> 1)*8 + (w & 1)*4 + (l >> 4);
    PD[at] = q5_fold4(q5_dot(s[0], a, d), q5_dot(s[1], a, d), q5_dot(s[2], a, d), q5_dot(s[3], a, d));
    if (g2 >= 0) {
        PD[128 + at] = q5_fold4(q5_dot(s[4], a, d), q5_dot(s[5], a, d), q5_dot(s[6], a, d), q5_dot(s[7], a, d));
    }
    if (w >= 4) {
        q5_poll<false>(A, z, zo, zs, tok, l < Q4_NB);
        const float g = rsqrtf(vm_sum64(l < Q4_NB ? q5_f(z.x) : 0.0f)*(1.0f/2048.0f) + eps);
        if (l == 0) {
            G[w & 3] = g*0.25f;
        }
    }
    q4_lsync();
    q4_mark(A, n, 1);
    if (w == 0 || (w == 1 && g2 >= 0)) { // lane: stream, row
        const int      st = (l >> 2) & 3, g = w == 0 ? b : g2;
        const uint32_t tk = q5_tok(to);
        const float    y  = q5_quads(q5_add8(PD + w*128 + (l & 3)*32 + st*8)*G[st]);
        if (g < 64) {
            uint32_t q, e;
            q5_quant(q4_silu(y), tk, q, e);
            if (l == 0) {
                q5_st8(A, 0, Q5_X_C + g*8, q, e);
            }
        } else if (l < 4) {
            q5_st16(A, l*16, Q5_X_GT, (vm_u4) { __float_as_uint(2.0f*q4_sigm(y)), 0, 0, tk });
        }
    }
    q4_mark(A, n, 2);
}

// ---------------------------------------------------------------- hyper-connection, up projection (256 x 8192) and mean of the gated streams

enum : int { Q5_M_Q = 1, Q5_M_F = 2, Q5_M_OLD = 4, Q5_M_TAP = 8 }; // int8, floats, the format of the first version, the same for the host only

static __device__ __forceinline__ void q5_mixed(const q4_args & A, int what, float m, int unit, uint32_t to, uint64_t hx) {
    const int l = v2_tid() & 63;
    if (what & Q5_M_Q) {
        uint32_t q, d;
        q5_quant(m, q5_tok(to), q, d);
        if (l == 0) {
            q5_st8(A, 0, Q5_X_M + unit*8, q, d);
        }
    }
    if (what & (Q5_M_F | Q5_M_OLD)) {
        const vm_f4 v = q5_quad4(m);
        if (l == 0) {
            if (what & Q5_M_F) {
                q5_st16(A, 0, Q5_X_MF + unit*16, q5_f4(v, q5_tok(to)));
            } else {
                const vm_u4 x = q4_pack4(v, to);
                vm_st16(A.x + Q4_X_M + unit*16, x);
                if (hx) {
                    vm_st16(hx + unit*16, x);
                }
            }
        }
    }
    if ((what & Q5_M_TAP) && hx) {
        const vm_f4 v = q5_quad4(m);
        if (l == 0) {
            vm_st16(hx + unit*16, q4_pack4(v, to));
        }
    }
}

static __device__ __forceinline__ void q5_up(const q4_args & A, q4_lds L, uint32_t ti, uint32_t to, int what, uint64_t hx, const q5_ld_up & ld, q4_slot * s, int n) {
    Q4_OP("up");
    const int t = v2_tid(), l = t & 63, w = Q5_WAVE(), b = q4_bid(), g = l >> 4, p = (l >> 2) & 3, c = l & 15, u0 = q5_u0(b), nu = q5_u0(b + 1) - u0;
    const uint32_t tok = q5_tok(ti);
#pragma unroll
    for (int k = 0; k < 4; k++) {
        ld(s[k], k);
    }
    s[4].w = q4_any<vm_u4>();
    s[4].d = q4_any<uint32_t>();
    if (nu == 9 && w < 4) {
        ld(s[4], 4);
    }
    VM_L const float * const XN = (VM_L const float *) (L + Q5_L_XN), * const G = (VM_L const float *) (L + Q5_L_G);
    const float xg = XN[p*64 + 4*w + g]*G[p];
    VM_L vm_u4 * const CL = (VM_L vm_u4 *) (L + Q5_L_PD); // wave 0 is done with this part
    if (w == 0) { // 480 waves that ask for the same 512 bytes would stand in line at two channels of the L2 cache
        const uint32_t co = l < 32 ? l*16 : Q4_NONE;
        vm_u4 x = q5_ld(A, co, Q5_X_C);
        q5_poll<true>(A, x, co, Q5_X_C, tok, l < 32);
        if (l < 32) {
            CL[l] = x;
        }
    }
    q4_lsync();
    const vm_u4 x0 = CL[2*c], x1 = CL[2*c + 1];
    q4_mark(A, n, 3);
    const vm_u4 a = { x0.x, x0.z, x1.x, x1.z };
    const vm_f4 d = { q5_f(x0.y), q5_f(x0.w), q5_f(x1.y), q5_f(x1.w) };
    const float y = q5_fold4(q5_dot(s[0], a, d), q5_dot(s[1], a, d), q5_dot(s[2], a, d), q5_dot(s[3], a, d));
    q5_mixed(A, what, q5_bperm(q5_quads(q4_sigm(y)*xg), (l & 3)*16), u0 + w, to, hx);
    if (nu == 9) {
        VM_L float * const U9 = (VM_L float *) (L + Q5_L_U9);
        if (w < 4) {
            U9[g*4 + w] = q4_sigm(vm_sum16(q5_dot(s[4], a, d)))*XN[w*64 + 32 + g]*G[w];
        }
        q4_lsync();
        if (w == 4) {
            q5_mixed(A, what, q5_add4(((VM_L const vm_f4 *) U9)[l & 3]), u0 + 8, to, hx);
        }
    }
    q4_mark(A, n, 4);
}

// ---------------------------------------------------------------- linear attention: q, k, v, z, beta, alpha and the convolution

static __device__ __forceinline__ void q5_qkvz(const q4_args & A, q4_lds L, const VM_C q4_layer & Y, uint32_t ti, uint32_t to, q4_slot * s, int n) {
    Q4_OP("qkvz");
    const int t = v2_tid(), l = t & 63, w = Q5_WAVE(), b = q4_bid(), g = l >> 4;
    const uint32_t tok = q5_tok(ti);
    const q5_ld_qkvz load(Y.qkvz, Y.ab);
#pragma unroll
    for (int p = 0; p < Q5_P; p++) {
        load(s[p], p);
    }
    const uint32_t xo = (t & 127)*32;
    vm_u4 x0 = q5_ld(A, xo, Q5_X_M), x1 = q5_ld(A, xo, Q5_X_M + 16);
    // the final work: waves 0, 1: q and k, 2, 3: v, 4, 5: z; a lane has a row
    const int  un = 9*(w & 1) + (l >> 2), nun = w < 2 ? load.nk : load.nc, u0 = w < 2 ? load.k0 : load.c0;
    const bool on = l < 36 && un < nun;
    v2_u3 cs = q4_any<v2_u3>();
    vm_u4 ck = q4_any<vm_u4>();
    float nw = 0.0f, na = 0.0f;
    const uint32_t ch = 4*(u0 + un) + (l & 3) + (w < 2 ? 0 : 4096);
    if (w < 4) {
        cs = __builtin_bit_cast(v2_u3, __builtin_amdgcn_raw_buffer_load_b96(q4_rsrc(Y.rs + A.ds + (uint64_t) q4_tk(L, s_copy)*(8192*12), 8192*12), on ? ch*12 : Q4_NONE, 0, 0));
        ck = __builtin_bit_cast(vm_u4, __builtin_amdgcn_raw_buffer_load_b128(q4_rsrc(Y.conv, 8192*16), on ? ch*16 : Q4_NONE, 0, 0));
    } else if (w < 6) {
        nw = __builtin_bit_cast(float, __builtin_amdgcn_raw_buffer_load_b32(q4_rsrc(Y.onorm, 512), (ch & 127)*4, 0, 0));
    } else if (w == 6 && b < 16) { // lanes 0..3: rows of beta and alpha
        nw = __builtin_bit_cast(float, __builtin_amdgcn_raw_buffer_load_b32(q4_rsrc(Y.dt, 128), ((4*b + (l & 3)) & 31)*4, 0, 0));
        na = __builtin_bit_cast(float, __builtin_amdgcn_raw_buffer_load_b32(q4_rsrc(Y.a, 128), ((4*b + (l & 3)) & 31)*4, 0, 0));
    }
    q5_poll<true>(A, x0, xo, Q5_X_M, tok, true);
    q5_poll<true>(A, x1, xo, Q5_X_M + 16, tok, true);
    q4_mark(A, n, 5);
    const vm_u4 a = { x0.x, x0.z, x1.x, x1.z };
    const vm_f4 d = { q5_f(x0.y), q5_f(x0.w), q5_f(x1.y), q5_f(x1.w) };
    VM_L float * const PQ = (VM_L float *) (L + Q5_L_PQ);
    const int at = ((l >> 2) & 3)*32 + (w >> 1)*8 + (w & 1)*4 + g;
    q5_run(s, load.steps(), load, [&](const q4_slot & x, int) Q4_INL { return q5_dot(x, a, d); }, [&](int i, float f) Q4_INL { PQ[at + i*32] = f; });
    q4_mark(A, n, 6);
    Q4_CODE(0, 8);
    q4_lsync();
    q4_mark(A, n, 7);
    if (w < 4) {
        const float x = q5_add8(PQ + (load.e + (w < 2 ? 0 : load.nk) + un)*32 + (l & 3)*8);
        const float y = q4_silu(q5_f(cs.x)*q5_f(ck.x) + q5_f(cs.y)*q5_f(ck.y) + q5_f(cs.z)*q5_f(ck.z) + x*q5_f(ck.w));
        if (w < 2) {
            const vm_f4 v = q5_quad4(y);
            if (on && (l & 3) == 0) {
                q5_st16(A, un*16, Q5_X_QK + u0*16, q5_f4(v, q5_tok(to)));
            }
        } else {
            ((VM_L float *) (L + Q5_L_V))[(w & 1)*64 + l] = y;
        }
        if (on) {
            *(VM_G v2_f3 *) (Y.rd + A.dd + (uint64_t) ch*12) = (v2_f3) { q5_f(cs.y), q5_f(cs.z), x };
        }
    } else if (w < 6) {
        const float x = q5_add8(PQ + (load.e + load.nk + load.nc + un)*32 + (l & 3)*8);
        ((VM_L float *) (L + Q5_L_Z))[(w & 1)*64 + l] = q4_sigm(x)*nw;
    } else if (w == 6 && b < 16) {
        const int   r = 4*b + (l & 3);
        const float x = q5_add8(PQ + (l & 3)*8), e = r < 32 ? q4_sigm(x) : v2_exp(logf(1.0f + v2_exp(x + nw))*na);
        if (l < 4) {
            q5_st16(A, l*16, Q5_X_AB + 4*b*16, (vm_u4) { __float_as_uint(e), 0, 0, q5_tok(to) });
        }
    }
    q4_mark(A, n, 8);
}

// ---------------------------------------------------------------- linear attention: output and state update
// 16 lanes have a unit of 4 columns: lane = column, quarter of its 128 values

struct q5_gdn_at {
    int  c0, nc, k, p, u, col;
    bool on;
    __device__ __forceinline__ q5_gdn_at() {
        const int t = v2_tid(), l = t & 63, w = Q5_WAVE(), b = q4_bid(), g = l >> 4;
        c0 = q5_c0(b); nc = q5_c0(b + 1) - c0;
        k = g < 2 ? 2*w + g : 16 + w; p = (l >> 2) & 3; u = l & 3; col = 4*(c0 + k) + p;
        on = (g < 2 || (g == 2 && w < 2)) && k < nc;
    }
};
static __device__ __forceinline__ void q5_gdn_load(const q4_args & A, q4_lds L, const VM_C q4_layer & Y, const q5_gdn_at & I, vm_f4 * S, int j) {
    const auto r = q4_rsrc(Y.ss + A.ds + (uint64_t) q4_tk(L, s_copy)*(524288*4), 524288*4);
    S[j] = __builtin_bit_cast(vm_f4, __builtin_amdgcn_raw_buffer_load_b128(r, (I.on ? I.col*512 + I.u*16 : Q4_NONE - 512) + j*64, 0, 0));
}

static __device__ __forceinline__ void q5_gdn(const q4_args & A, q4_lds L, const VM_C q4_layer & Y, uint32_t ti, uint32_t to, vm_f4 * S, int n) {
    Q4_OP("gdn");
    const int t = v2_tid(), l = t & 63, w = Q5_WAVE();
    const q5_gdn_at I;
    const int h0 = (4*I.c0) >> 7, h1 = (4*(I.c0 + I.nc) - 1) >> 7; // heads of the block
    const uint32_t tok = q5_tok(ti);
#pragma unroll
    for (int j = 0; j < 8; j++) {
        q5_gdn_load(A, L, Y, I, S, j);
    }
    VM_L float * const QL = (VM_L float *) (L + Q5_L_QL), * const NL = (VM_L float *) (L + Q5_L_NL), * const EL = (VM_L float *) (L + Q5_L_EL);
    if (w < 2) { // q and k of a head
        const uint32_t so = Q5_X_QK + ((w == 0 ? h0 : h1) & 15)*32*16, vo = l < 32 ? l*16 : Q4_NONE;
        vm_u4 xq = q5_ld(A, vo, so), xk = q5_ld(A, vo, so + 512*16);
        q5_poll<false>(A, xq, vo, so, tok, l < 32);
        q5_poll<false>(A, xk, vo, so + 512*16, tok, l < 32);
        if (l < 32) {
            ((VM_L vm_u4 *) (QL + w*256))[l]       = xq;
            ((VM_L vm_u4 *) (QL + w*256 + 128))[l] = xk;
        }
        const vm_f4 q = __builtin_bit_cast(vm_f4, xq), k = __builtin_bit_cast(vm_f4, xk);
        float f = q5_fold4(q4_dot4(q, q), q4_dot4(k, k), q4_dot4(q, k), 0.0f);
        f += vm_swap16(f);
        f = ((l >> 2) & 3) == 2 ? f : rsqrtf(f*(1.0f/128.0f) + Y.eps_l2)*Y.l2;
        if (l < 16) {
            NL[w*4 + (l >> 2)] = f;
        }
    } else if (w == 2) { // beta and gate of both heads
        const uint32_t vo = l < 4 ? ((l < 2 ? h0 : h1) + 32*(l & 1))*16 : Q4_NONE;
        vm_u4 x = q5_ld(A, vo, Q5_X_AB);
        q5_poll<false>(A, x, vo, Q5_X_AB, tok, l < 4);
        if (l < 4) {
            EL[l] = q5_f(x.x);
        }
    }
    q4_lsync();
    q4_mark(A, n, 9);
    const int hh = (I.col >> 7) - h0;
    VM_L const vm_f4 * const ql = (VM_L const vm_f4 *) (QL + hh*256) + I.u, * const kl = ql + 32;
    const VM_L float * const vz = (VM_L const float *) (L + Q5_L_V) + (I.k < 9 ? 4*I.k : 64 + 4*(I.k - 9)) + I.p;
    const float v = vz[0], z = vz[(Q5_L_Z - Q5_L_V)/4];
    const v2_f2 e = ((VM_L const v2_f2 *) EL)[hh];
    const vm_f4 m = ((VM_L const vm_f4 *) NL)[hh];
    float kv = 0.0f, so = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        kv += q4_dot4(S[j], kl[j*4]);
        so += q4_dot4(S[j], ql[j*4]);
    }
    kv = q4_sum4(kv)*m.y;
    so = q4_sum4(so)*m.x;
    const float de = (v - e.y*kv)*e.x, o = (e.y*so + m.z*m.x*m.y*de)*Y.l2;
    const float ss = q5_quads(o*o);
    {
        const uint32_t tk = q5_tok(to);
        uint32_t q, d;
        q5_quantc<0x124, 0x128>(o*z, I.p, 0, q, d); // the columns are 4 lanes apart
        if (I.on && (l & 15) == 0) {
            q5_st16(A, I.k*16, Q5_X_A + I.c0*16, (vm_u4) { q, d, 0, (__float_as_uint(ss) & 0xFFFFFF00u) | tk });
        }
    }
    q4_mark(A, n, 10);
    const float f = m.y*de;
    const auto  r = q4_rsrc(Y.sd + A.dd, 524288*4);
    if (I.on) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
            S[j] = e.y*S[j] + kl[j*4]*f;
            __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(v2_ub4, S[j]), r, I.col*512 + I.u*16 + j*64, 0, 3);
        }
    }
    q4_mark(A, n, 11);
}

// ---------------------------------------------------------------- output projection of both kinds of attention (4096 x 2048), residual

static __device__ __forceinline__ void q5_out(const q4_args & A, q4_lds L, uint64_t wp, float eps, bool heads, uint32_t ti, uint32_t tg, uint64_t norm, uint64_t dump, uint32_t tn,
                                              q4_slot * s, int n) {
    Q4_OP("out");
    const int t = v2_tid(), l = t & 63, w = Q5_WAVE();
    const uint32_t tok = q5_tok(ti);
    const q5_ld_out load(wp);
#pragma unroll
    for (int p = 0; p < Q5_P; p++) {
        load(s[p], p);
    }
    const uint32_t xo = (t & 255)*64;
    vm_u4 x[4], gt = q4_any<vm_u4>();
    float r = 0.0f, nw = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        x[i] = q5_ld(A, xo, Q5_X_A + i*16);
    }
    if (w < 4) {
        gt = q5_ld(A, 0, Q5_X_GT + w*16);
        q5_res_load(L, w, norm, r, nw);
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        q5_poll<false>(A, x[i], xo, Q5_X_A + i*16, tok, true);
    }
    q4_mark(A, n, 12);
    const float nr = !heads ? 1.0f : rsqrtf(q4_sum8(q5_f(x[0].w) + q5_f(x[1].w) + q5_f(x[2].w) + q5_f(x[3].w))*(1.0f/128.0f) + eps); // of the head
    const vm_u4 a  = { x[0].x, x[1].x, x[2].x, x[3].x };
    const vm_f4 d  = (vm_f4) { q5_f(x[0].y), q5_f(x[1].y), q5_f(x[2].y), q5_f(x[3].y) }*nr;
    VM_L float * const PO = (VM_L float *) (L + Q5_L_PO);
    const int at = ((l >> 2) & 3)*32 + (w >> 2)*16 + (w & 3)*4 + (l >> 4);
    q5_run(s, 2*load.nu, load, [&](const q4_slot & x, int) Q4_INL { return q5_dot(x, a, d); }, [&](int i, float f) Q4_INL { PO[at + i*32] = f; });
    q4_mark(A, n, 13);
    Q4_CODE(8, 4);
    Q4_CODE_AT(half, 16, 12);
    q4_lsync();
    q4_mark(A, n, 14);
    if (w < 4) {
        q5_poll<false>(A, gt, 0, Q5_X_GT + w*16, q5_tok(tg), true);
        VM_L const float * const p = PO + l*16;
        const float o = l < 4*load.nu ? q5_add8(p) + q5_add8(p + 8) : 0.0f;
        q5_res(A, L, w, r + q5_f(gt.x)*o, nw, norm != 0, tn, dump, 0);
    }
    q4_mark(A, n, 15);
}

// ---------------------------------------------------------------- router (2048 x 256, f32) and gate of the shared expert

static __device__ __forceinline__ void q5_router(const q4_args & A, q4_lds L, uint32_t ti, uint32_t to, const q5_ld_router & ld, q4_slot * s, int n) {
    Q4_OP("router");
    const int t = v2_tid(), l = t & 63, w = Q5_WAVE(), b = q4_bid();
    const uint32_t tok = q5_tok(ti);
    const bool two = b >= 50 && b <= 54;
#pragma unroll
    for (int p = 0; p < 4; p++) {
        ld(s[p], p);
    }
#pragma unroll
    for (int p = 4; p < 8; p++) {
        s[p].w = q4_any<vm_u4>();
    }
    if (two) {
#pragma unroll
        for (int p = 4; p < 8; p++) {
            ld(s[p], p);
        }
    }
    vm_u4 xm = q5_ld(A, t*16, Q5_X_MF);
    q5_poll<false>(A, xm, t*16, Q5_X_MF, tok, true);
    q4_mark(A, n, 16);
    const vm_f4 x = __builtin_bit_cast(vm_f4, xm);
    auto dot = [&](int k) Q4_INL { return q4_dot4(__builtin_bit_cast(vm_f4, s[k].w), x); };
    VM_L float * const PR = (VM_L float *) (L + Q5_L_PR);
    const int at = ((l >> 2) & 3)*32 + w*4 + (l >> 4);
    PR[at] = q5_fold4(dot(0), dot(1), dot(2), dot(3));
    if (two) {
        PR[128 + at] = q5_fold4(dot(4), dot(5), dot(6), dot(7));
    }
    q4_lsync();
    if (w == 0 || (w == 1 && two)) {
        float y = q5_quads(q5_add8(PR + w*128 + (l & 3)*32 + ((l >> 2) & 3)*8));
        const int g = w == 0 ? b : b + 10;
        if (g == 64) {
            y = q4_sigm(y);
        }
        const vm_f4 v = q5_quad4(y);
        if (l == 0) {
            q5_st16(A, 0, Q5_X_RL + g*16, q5_f4(v, q5_tok(to)));
        }
    }
    q4_mark(A, n, 17);
}

// the 8 largest of 256 values, softmax over them; runs in one wave. The keys are the values with their number in the low byte
static __device__ __forceinline__ void q5_top8(q4_lds L, vm_f4 v) {
    const int l = v2_tid() & 63;
    VM_L uint32_t * const id = (VM_L uint32_t *) (L + Q5_L_ID);
    VM_L float *    const wt = (VM_L float *) (id + 8);
    auto key = [&](float x, int c) Q4_INL { return q5_f((__float_as_uint(x) & 0xFFFFFF00u) | (uint32_t) (4*l + c)); };
    float k0 = key(v.x, 0), k1 = key(v.y, 1), k2 = key(v.z, 2), k3 = key(v.w, 3), top = 0.0f;
#pragma unroll
    for (int n = 0; n < 8; n++) {
        float r;
        asm("v_max3_f32 %0, %1, %2, %3\n\tv_max_f32_e32 %0, %0, %4\n\ts_nop 1\n\t"
            "v_max_f32_dpp %0, %0, %0 row_ror:8 row_mask:0xf bank_mask:0xf\n\ts_nop 1\n\t"
            "v_max_f32_dpp %0, %0, %0 row_ror:4 row_mask:0xf bank_mask:0xf\n\ts_nop 1\n\t"
            "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\ts_nop 1\n\t"
            "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf"
            : "=&v"(r) : "v"(k0), "v"(k1), "v"(k2), "v"(k3));
        const float a = vm_lane(r, 0), b = vm_lane(r, 16), c = vm_lane(r, 32), d = vm_lane(r, 48);
        const float M = q5_f(__builtin_amdgcn_readfirstlane(__float_as_uint(fmaxf(fmaxf(a, b), fmaxf(c, d)))));
        top = l == n ? M : top;
        if (n < 7) {
            k0 = k0 == M ? -INFINITY : k0;
            k1 = k1 == M ? -INFINITY : k1;
            k2 = k2 == M ? -INFINITY : k2;
            k3 = k3 == M ? -INFINITY : k3;
        }
    }
    // the lanes 0..7 have the keys; the weights come from the exact values
    const uint32_t e = __float_as_uint(top) & 0xFF;
    const float y = __uint_as_float(__builtin_amdgcn_ds_bpermute((int) ((e >> 2)*4), __float_as_int(v.x))), y1 = __uint_as_float(__builtin_amdgcn_ds_bpermute((int) ((e >> 2)*4), __float_as_int(v.y))),
                y2 = __uint_as_float(__builtin_amdgcn_ds_bpermute((int) ((e >> 2)*4), __float_as_int(v.z))), y3 = __uint_as_float(__builtin_amdgcn_ds_bpermute((int) ((e >> 2)*4), __float_as_int(v.w)));
    const float x = (e & 3) == 0 ? y : (e & 3) == 1 ? y1 : (e & 3) == 2 ? y2 : y3;
    const float f = v2_exp(x - vm_lane(x, 0)), z = 1.0f/vm_lane(q4_sum8(f), 0);
    if (l < 8) {
        id[l] = e;
        wt[l] = f*z;
    }
}

// ---------------------------------------------------------------- experts: gate and up (2048 x 512)
// A unit is 4 hidden values, 4 rows of both matrices. Shared expert: 128 units, the chosen ones: 1024

static __device__ __forceinline__ void q5_exp1(const q4_args & A, q4_lds L, const VM_C q4_layer & Y, uint32_t tm, uint32_t tr, uint32_t to, q4_slot * h, int n) {
    Q4_OP("exp1");
    const int t = v2_tid(), l = t & 63, w = Q5_WAVE(), b = q4_bid();
    q5_ld_exp1 load(Y);
#pragma unroll
    for (int p = 0; p < 6; p++) {
        load.shared(h[p], p);
    }
    const uint32_t xo = (t & 127)*32, tok = q5_tok(tr);
    vm_u4 x0 = q5_ld(A, xo, Q5_X_M), x1 = q5_ld(A, xo, Q5_X_M + 16), lg = q4_any<vm_u4>();
    const uint32_t lo = w == 0 ? l*16 : 64*16;
    if (w < 2) {
        lg = q5_ld(A, lo, Q5_X_RL);
    }
    q5_poll<true>(A, x0, xo, Q5_X_M, q5_tok(tm), true);
    q5_poll<true>(A, x1, xo, Q5_X_M + 16, q5_tok(tm), true);
    const vm_u4 a = { x0.x, x0.z, x1.x, x1.z };
    const vm_f4 d = { q5_f(x0.y), q5_f(x0.w), q5_f(x1.y), q5_f(x1.w) };
    VM_L float * const PH = (VM_L float *) (L + Q5_L_PH);
    const int at = ((l >> 2) & 3)*32 + (w >> 1)*8 + (w & 1)*4 + (l >> 4);
    PH[at]       = q5_fold4(q5_dot(h[0], a, d), q5_dot(h[1], a, d), q5_dot(h[2], a, d), q5_dot(h[3], a, d));
    PH[at + 128] = q5_fold4(q5_dot(h[4], a, d), q5_dot(h[5], a, d), 0.0f, 0.0f);
    if (w < 2) {
        q5_poll<false>(A, lg, lo, Q5_X_RL, tok, true);
        q4_mark(A, n, 18);
        if (w == 0) {
            q5_top8(L, __builtin_bit_cast(vm_f4, lg));
        } else if (l == 0) {
            ((VM_L float *) (L + Q5_L_ID))[16] = q5_f(lg.x);
        }
    }
    q4_lsync();
    q4_mark(A, n, 19);
    load.ids(L);
    q4_slot s[Q5_P];
#pragma unroll
    for (int p = 0; p < Q5_P; p++) {
        load(s[p], p);
    }
    q5_run(s, 2*load.xn, load, [&](const q4_slot & x, int) Q4_INL { return q5_dot(x, a, d); }, [&](int i, float f) Q4_INL { PH[at + 256 + i*32] = f; });
    q4_mark(A, n, 20);
    Q4_CODE(24, 8);
    q4_lsync();
    q4_mark(A, n, 21);
    if (w < 4) { // lane: unit, row; the shared units come first
        const int  k = 6*w + (l >> 2), sn = 3;
        const int  j = k < sn ? 2*k : 8 + 2*(k - sn), un = k < sn ? 1024 + load.s0 + k : load.x0 + k - sn;
        const bool on = l < 24 && (k < sn ? k < load.sn : k - sn < load.xn);
        const float g = q5_add8(PH + j*32 + (l & 3)*8), u = q5_add8(PH + (j + 1)*32 + (l & 3)*8);
        uint32_t q, e;
        q5_quant(q4_silu(g)*u, q5_tok(to), q, e);
        if (on && (l & 3) == 0) {
            q5_st8(A, un*8, Q5_X_H, q, e);
        }
    }
    q4_mark(A, n, 22);
}

// ---------------------------------------------------------------- experts: down (512 x 2048), weighted sum of the own rows, residual

static __device__ __forceinline__ void q5_exp2(const q4_args & A, q4_lds L, const VM_C q4_layer & Y, uint32_t ti, uint32_t tg, uint64_t norm, uint64_t dump, uint64_t host, uint32_t tn,
                                               q4_slot * s, int n) {
    Q4_OP("exp2");
    const int t = v2_tid(), l = t & 63, w = Q5_WAVE(), c = l & 31;
    const uint32_t tok = q5_tok(ti);
    const q5_ld_exp2 load(L, Y.dex, Y.dsh);
#pragma unroll
    for (int p = 0; p < Q5_P; p++) {
        load.two(s[p], p);
    }
    vm_u4 x0 = q5_ld(A, t*16, Q5_X_H), x1 = q4_any<vm_u4>(), gt = q4_any<vm_u4>();
    float r = 0.0f, nw = 0.0f;
    if (w == 0) {
        x1 = q5_ld(A, l*16, Q5_X_H + 8192);
    }
    if (w < 4) {
        gt = q5_ld(A, 0, Q5_X_GT + w*16);
        q5_res_load(L, w, norm, r, nw);
    }
    VM_L vm_u4 * const HL = (VM_L vm_u4 *) (L + Q5_L_HL);
    q5_poll<true>(A, x0, t*16, Q5_X_H, tok, true);
    HL[t] = x0;
    if (w == 0) {
        q5_poll<true>(A, x1, l*16, Q5_X_H + 8192, tok, true);
        HL[512 + l] = x1;
    }
    q4_lsync();
    q4_mark(A, n, 23);
    VM_L const float * const WT = (VM_L const float *) (L + Q5_L_ID) + 8;
    float acc[3] = { 0.0f, 0.0f, 0.0f };
    vm_u4 a = q4_any<vm_u4>();
    vm_f4 d = q4_any<vm_f4>();
    auto act = [&](int e) Q4_INL { // input of expert e
        const vm_u4 v0 = HL[e*64 + 2*c], v1 = HL[e*64 + 2*c + 1];
        a = (vm_u4) { v0.x, v0.z, v1.x, v1.z };
        d = (vm_f4) { q5_f(v0.y), q5_f(v0.w), q5_f(v1.y), q5_f(v1.w) }*WT[e];
    };
    auto use = [&](int p, int k) Q4_INL { acc[k] += q5_dot(s[p % Q5_P], a, d); };
#pragma clang loop unroll(disable)
    for (int i = 0; i < 16 - Q5_P; i += 4) {
#pragma unroll
        for (int p = 0; p < 4; p++) {
            if ((p & 1) == 0) {
                act((i + p) >> 1);
            }
            use(p, p & 1);
            load.two(s[p % Q5_P], i + p + Q5_P);
        }
    }
    static_assert(Q5_P == 4, "");
    act(6);
    use(0, 0);
    load.shared(s[0], 0);
    use(1, 1);
    load.shared(s[1], 1);
    act(7);
    use(2, 0);
    load.nine(s[2], 0);
    use(3, 1);
    load.nine(s[3], 1);
    act(8);
    use(0, 0);
    use(1, 1);
    if (load.nu == 9) {
        load.nine(s[0], 2);
        act(w >> 1);
        use(2, 2);
        act(4 + (w >> 1));
        use(3, 2);
        act(8);
        use(0, 2);
    }
    q4_mark(A, n, 24);
    Q4_CODE(32, 4);
    Q4_CODE_AT(half, 40, 8);
    Q4_CODE_AT(qkvz, 48, 4);
    Q4_CODE_AT(att, 52, 8);
    VM_L float * const PE = (VM_L float *) (L + Q5_L_PE); // rows of a wave: 2w, 2w + 1, 16 + .., unit 8: 32 + 2*(w & 1)
    {
        const float f = q5_fold4(acc[0], acc[1], acc[2], 0.0f);
        const int   k = (l >> 2) & 3, rw = (k == 2 ? 32 + 2*(w & 1) : 16*k + 2*w) + (l >> 5), pt = (k == 2 ? 2*(w >> 1) : 0) + ((l >> 4) & 1);
        if (k < 3) {
            PE[rw*8 + pt] = f;
        }
    }
    q4_lsync();
    q4_mark(A, n, 25);
    if (w < 4) {
        q5_poll<false>(A, gt, 0, Q5_X_GT + w*16, q5_tok(tg), true);
        const v2_f2 p = ((VM_L const v2_f2 *) PE)[l*4];
        float o = l < 32 ? p.x + p.y : 0.0f;
        if (load.nu == 9 && l >= 32 && l < 36) {
            o = q5_add8(PE + l*8);
        }
        q5_res(A, L, w, r + q5_f(gt.x)*o, nw, norm != 0, tn, dump, host);
    }
    q4_mark(A, n, 26);
}

// ---------------------------------------------------------------- full attention: queries, gates, key, value, indexer vectors
// share s: 64 queries and 64 gates (rows 64(s & 3).. of head s >> 2), 8 rows of key, value and indexer query, 2 of the indexer key

// dimensions of the two groups of 4 rows of a head that share m computes; pairs of the rotary embedding stay together
static __device__ __forceinline__ int q4_dim(int m, int half) { return m < 8 ? 4*m + 32*half : 64 + 8*(m - 8) + 4*half; }

static __device__ __forceinline__ float q4_rot(VM_L const v2_f2 * RT, float x, float y, int j, bool hi) { // x: own, y: other half of the pair
    const v2_f2 c = RT[j];
    return hi ? y*c.y + x*c.x : x*c.x - y*c.y;
}
static __device__ __forceinline__ float q4_dotb(vm_u4 h, vm_f4 a, vm_f4 b) { // 8 bf16 values
    return __uint_as_float(h.x << 16)*a.x + __uint_as_float(h.x & 0xFFFF0000)*a.y + __uint_as_float(h.y << 16)*a.z + __uint_as_float(h.y & 0xFFFF0000)*a.w +
           __uint_as_float(h.z << 16)*b.x + __uint_as_float(h.z & 0xFFFF0000)*b.y + __uint_as_float(h.w << 16)*b.z + __uint_as_float(h.w & 0xFFFF0000)*b.w;
}
// the next 4 lanes' values as one chunk
static __device__ __forceinline__ vm_u4 q4_quad(float y, uint32_t tok) {
    return q4_pack4((vm_f4) { y, vm_dppf<0x101>(y), vm_dppf<0x102>(y), vm_dppf<0x103>(y) }, tok);
}

static __device__ __forceinline__ void q4_att1(const q4_args & A, q4_lds L, const VM_C q4_layer & Y, uint32_t ti, uint32_t to, int il) {
    Q4_OP("att1");
    constexpr int N = 36, E = 3;
    const int  t = v2_tid(), b = q4_bid(), l = t & 15, qw = t >> 4, sh0 = q4_sh0(b), nv = q4_nsh(b), v = t >> 8, u = t & 255;
    const bool one = b < Q4_N1;
    const int  g0  = one ? E : 0;
    const uint32_t vw = (qw >> 3)*2080 + (qw & 7)*256 + l*16, vs = (qw >> 3)*130 + (qw & 7)*16 + (l >> 1)*2;
    const uint64_t wq = Y.wq, wk = Y.wk, wv = Y.wv;
    auto load = [&](q4_slot & s, int j) Q4_INL {
        int ss = sh0, i = j - g0;
        if (one && j < E) {
            const int x = b + Q4_N1*j, k = x/N;
            ss = x < 4*N ? Q4_N1 + 1 + 2*k : -1;
            i  = x - k*N;
        } else if (i >= N) {
            ss = -1;
        }
        const int r = i < 32 ? 512*(ss >> 2) + 64*(ss & 3) + (i >> 4)*256 + (i & 15)*4 : 256*(ss >> 5) + q4_dim(ss & 31, i & 1);
        uint64_t w = wq;
        w = i < 32 ? w : wk;
        w = i < 34 ? w : wv;
        s = q4_row<65>(w, i < 32 ? 8192 : 512, ss < 0 ? -1 : r, vw, vs);
    };
    // indexer (bf16): 2 rows per load, 2 of the key, 8 of the query
    vm_u4 h[2][5];
    const bool score = q4_in(A).npool > q4_in(A).ntop;
#pragma unroll
    for (int w = 0; w < 2; w++) {
        const int  r  = sh0 + w;
        const auto bk = q4_rsrc(Y.ik, w < nv ? 128*4096 : 0), bq = q4_rsrc(Y.iq, w < nv && score ? 512*4096 : 0);
        h[w][0] = q4_ld16(bk, v*4096 + u*16, 2*r*4096);
#pragma unroll
        for (int k = 0; k < 4; k++) {
            h[w][1 + k] = q4_ld16(bq, v*4096 + u*16, (128*(r >> 4) + q4_dim(r & 15, k >> 1) + 2*(k & 1))*4096);
        }
    }
    q4_slot s[Q4_P];
#pragma unroll
    for (int p = 0; p < Q4_P; p++) {
        load(s[p], p);
    }

    VM_L uint8_t * const X  = L + Q4_L_X;
    VM_L float *   const XS = (VM_L float *) (X + 2048), * const P = (VM_L float *) (L + Q4_L_W), * const F = P + (2*N + Q4_P)*32, * const B = F + 2048, * const T = B + 2*5*8;
    ((VM_L vm_f4 *) F)[t] = q4_take_mixed(A, L, ti);
    __syncthreads();
    q4_mark(A, il, 27);
    {
        const vm_f4 a = ((VM_L vm_f4 *) F)[2*u], c = ((VM_L vm_f4 *) F)[2*u + 1];
#pragma unroll
        for (int w = 0; w < 2; w++) {
#pragma unroll
            for (int k = 0; k < 5; k++) {
                const float y = vm_sum64(q4_dotb(h[w][k], a, c));
                if ((t & 63) == 0) {
                    B[(w*5 + k)*8 + (t >> 6)] = y;
                }
            }
        }
    }
    const vm_u4 a  = ((VM_L vm_u4 *) X)[t & 127];
    const float as = XS[(t & 127) >> 1];
    q4_run<E>(s, N + g0, load, [&](const q4_slot & x, int j) Q4_INL {
        const float y = vm_sum16(q4_dot(x, a)*as);
        if (l == 0 && j < N + g0) {
            P[j*32 + qw] = y;
        }
    }, [&]() Q4_INL {
        if (one) {
            q4_send_extra(A, P, to);
        }
    });
    Q4_CODE(56, 12);
    if (!one) {
        q4_take_extra<N>(A, P, N, to);
    }
    __syncthreads();
    q4_mark(A, il, 28);
    if (v < nv) { // 4 lanes per row
        const int i = u >> 2;
        const VM_L v2_f2 * p = (const VM_L v2_f2 *) (P + (g0 + v*N + (i >> 2))*32 + (i & 3)*8) + (u & 3);
        const v2_f2 p0 = p[0], p1 = p[256], p2 = p[i < 16 ? 512 : 0];
        const float x0 = q4_sum4(p0.x + p0.y), x1 = q4_sum4(p1.x + p1.y), x2 = q4_sum4(p2.x + p2.y);
        if ((u & 3) == 0) {
            T[v*96 + i] = x0;
            ((VM_L float *) (L + Q4_L_Z + v*256))[i] = q4_sigm(x1);
            if (i < 16) {
                T[v*96 + 64 + i] = x2;
            }
        }
    }
    __syncthreads();
    if (t < 128 && (t >> 6) < nv) {
        const int w = t >> 6, i = t & 63, n = i & 7, r = sh0 + w;
        const uint64_t dst = A.x + Q4_X_AQ;
        VM_L const float * const Tw = T + w*96;
        VM_L const v2_f2 * const RT = (VM_L const v2_f2 *) (L + Q4_L_RT);
        // norm weights
        const int  m = r & 31, mi = r & 15, d = 64*(r & 3) + i, dk = q4_dim(m, n >> 2) + (n & 3), di = q4_dim(mi, n >> 2) + (n & 3);
        const bool rq = (r & 3) == 0, rk = m < 8, ri = mi < 8;
        const float wq0 = ((const VM_G float *) Y.qn)[d],  wq1 = ((const VM_G float *) Y.qn)[rq ? d ^ 32 : d];
        const float wk0 = ((const VM_G float *) Y.kn)[dk], wk1 = ((const VM_G float *) Y.kn)[rk ? dk ^ 32 : dk];
        const float wi0 = ((const VM_G float *) Y.iqn)[di], wi1 = ((const VM_G float *) Y.iqn)[ri ? di ^ 32 : di];
        // queries
        const float x = Tw[i], ssq = vm_sum64(x*x);
        float y = x*wq0;
        if (rq) {
            y = q4_rot(RT, y, Tw[i ^ 32]*wq1, i & 31, i >= 32);
        }
        const vm_u4 cq = q4_quad(y, to);
        if ((i & 3) == 0) {
            vm_st16(dst + (r*16 + (i >> 2))*16, cq);
        }
        // key, value
        const float xk = Tw[64 + n];
        float yk = xk*wk0;
        if (rk) {
            yk = q4_rot(RT, yk, Tw[64 + (n ^ 4)]*wk1, dk & 31, n >= 4);
        }
        const vm_u4 ck = q4_quad(yk, to), cv = q4_quad(Tw[72 + n], to);
        // indexer
        const vm_f4 q0 = ((VM_L vm_f4 *) (B + (w*5 + 1)*8))[n], q1 = ((VM_L vm_f4 *) (B + (w*5 + 1)*8))[n ^ 4], k0 = ((VM_L vm_f4 *) (B + w*5*8))[i & 1];
        const float xi = q0.x + q0.y + q0.z + q0.w, kr = k0.x + k0.y + k0.z + k0.w;
        float yi = xi*wi0;
        if (ri) {
            yi = q4_rot(RT, yi, (q1.x + q1.y + q1.z + q1.w)*wi1, di & 31, n >= 4);
        }
        const vm_u4 ci = q4_quad(yi, to);
        if (i < 8 && (i & 3) == 0) {
            vm_st16(dst + (1024 + r*2 + (i >> 2))*16, ck);
            vm_st16(dst + (1152 + r*2 + (i >> 2))*16, cv);
            vm_st16(dst + (1280 + r*2 + (i >> 2))*16, ci);
        }
        const float ssk = q4_sum8(xk*xk), ssi = q4_sum8(xi*xi), k1 = vm_dppf<0x101>(kr);
        if (i < 2) {
            vm_st16(dst + (1408 + 64*i + r)*16, i == 0 ? q4_f3(kr, k1, ssq, to) : q4_f3(ssk, ssi, 0.0f, to));
        }
    }
    q4_mark(A, il, 29);
}

// ---------------------------------------------------------------- full attention: own part of the selected cells
// Block b owns a pool of every 60. The best ntop pools are found with three histograms of the scores (7 bits each).

#define Q4_MAXP 2048                        // pools of a block
#define Q4_MAXC 512                         // selected cells of a block

// pool i of a block: every row of 60 is turned by another amount, or a text with a period would pile up on one block
static __device__ __forceinline__ int q4_pool(int b, int i) {
    const int h = (int) (((uint32_t) i*2654435769u) >> 26), p = b + (h >= Q4_NB ? h - Q4_NB : h);
    return Q4_NB*i + (p >= Q4_NB ? p - Q4_NB : p);
}

static __device__ __forceinline__ uint32_t q4_ds_add(VM_L uint32_t * p, uint32_t v) {
    return __atomic_fetch_add(p, v, __ATOMIC_RELAXED);
}

static __device__ __forceinline__ int q4_mbcnt(uint64_t m) {
    return __builtin_amdgcn_mbcnt_hi((uint32_t) (m >> 32), __builtin_amdgcn_mbcnt_lo((uint32_t) m, 0));
}

// C: a count of every wave. Sum of the waves before this one: a fixed order, whichever wave comes first
static __device__ __forceinline__ int q4_before(VM_L const uint32_t * C, int & sum) {
    const int      wave = __builtin_amdgcn_readfirstlane(v2_tid() >> 6);
    const uint32_t x    = C[v2_tid() & 7];
    int before = 0;
    sum = 0;
#pragma unroll
    for (int w = 0; w < 8; w++) {
        const int c = (int) __builtin_amdgcn_readlane(x, w);
        before += w < wave ? c : 0;
        sum    += c;
    }
    return before;
}

// score of every own pool: replaces its cell in SC, -1: not visible
template <class LY> static __device__ __forceinline__ void q4_scores(const q4_args & A, const VM_C LY & Y, VM_L uint32_t * SC, VM_L const float * IQ, VM_L const vm_u4 * NP,
                                                 int n, int fresh, float g0, float g1, float g2, float g3) {
    Q4_OP("scores");
    const int t = v2_tid(), seg = t & 15, wave = t >> 6, gr = (t >> 4) & 3;
    const vm_f4 q00 = ((VM_L const vm_f4 *) IQ)[2*seg],      q01 = ((VM_L const vm_f4 *) IQ)[2*seg + 1];
    const vm_f4 q10 = ((VM_L const vm_f4 *) IQ)[32 + 2*seg], q11 = ((VM_L const vm_f4 *) IQ)[32 + 2*seg + 1];
    const vm_f4 q20 = ((VM_L const vm_f4 *) IQ)[64 + 2*seg], q21 = ((VM_L const vm_f4 *) IQ)[64 + 2*seg + 1];
    const vm_f4 q30 = ((VM_L const vm_f4 *) IQ)[96 + 2*seg], q31 = ((VM_L const vm_f4 *) IQ)[96 + 2*seg + 1];
    const vm_u4 np  = NP[seg];
    constexpr int P = 3;
    vm_u4 k[P];
    int   c[P];
    auto load = [&](int p, int r) Q4_INL {
        const int i = r*32 + wave*4 + gr;
        c[p] = i < n ? (int) SC[i] : -1;
        k[p] = *(const VM_G vm_u4 *) (Y.pk + (uint64_t) (c[p] < 0 ? 0 : c[p])*256 + seg*16);
    };
    auto dot = [&](vm_u4 h, vm_f4 a, vm_f4 e) Q4_INL {
        float s = 0.0f;
        s = v2_mac_lo(h.x, a.x, s); s = v2_mac_hi(h.x, a.y, s); s = v2_mac_lo(h.y, a.z, s); s = v2_mac_hi(h.y, a.w, s);
        s = v2_mac_lo(h.z, e.x, s); s = v2_mac_hi(h.z, e.y, s); s = v2_mac_lo(h.w, e.z, s); s = v2_mac_hi(h.w, e.w, s);
        return fmaxf(vm_sum16(s), 0.0f);
    };
    const int nr = (n + 31) >> 5;
#pragma unroll
    for (int p = 0; p < P; p++) {
        load(p, p);
    }
    for (int r = 0; r < nr; r += P) {
#pragma unroll
        for (int p = 0; p < P; p++) {
            const vm_u4 h = c[p] == fresh ? np : k[p];
            const float s = dot(h, q00, q01)*g0 + dot(h, q10, q11)*g1 + dot(h, q20, q21)*g2 + dot(h, q30, q31)*g3;
            const int   i = (r + p)*32 + wave*4 + gr;
            if (seg == 0 && i < n) {
                SC[i] = c[p] < 0 ? 0xFFFFFFFFu : __float_as_uint(s);
            }
            load(p, r + p + P);
        }
    }
}

// bits of the pools of this lane: 1 selected
static __device__ __forceinline__ uint32_t q4_select(const q4_args & A, VM_L const uint32_t * SC, VM_L uint32_t * H, int n, uint32_t tok) {
    Q4_OP("select");
    constexpr uint32_t LO = 0x3B800000u, TOP = (1u << 27) - 1; // scores 2^-8 .. 2^8 keep their order, 64 ulp apart at the end
    const int t = v2_tid(), b = q4_bid();
    VM_L uint32_t * const G = H + 128, * const R = G + 64;
    uint32_t key[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const int      i = t + 512*k;
        const uint32_t x = i < n ? SC[i] : 0xFFFFFFFFu;
        const uint32_t y = x < LO ? 0u : x - LO;
        key[k] = x == 0xFFFFFFFFu ? x : y > TOP ? TOP : y;
    }
    uint32_t path = 0, need = q4_in(A).ntop, sel = 0;
    bool     all  = false;
#pragma clang loop unroll(disable)
    for (int r = 0; r < 3; r++) {
        const int sft = 20 - 7*r;
        if (t < 192) {
            H[t] = 0; // both histograms; R of the last round may still be read
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 4; k++) {
            if (key[k] != 0xFFFFFFFFu && (key[k] >> (sft + 7)) == path) {
                (void) q4_ds_add(H + ((key[k] >> sft) & 127), 1);
            }
        }
        __syncthreads();
        const uint32_t area = Q4_X_SEL + (r & 1)*(Q4_NB*22*16);
        if (t < 22) {
            uint32_t w[3];
#pragma unroll
            for (int k = 0; k < 3; k++) {
                const uint32_t c0 = 6*t + 2*k < 128 ? H[6*t + 2*k] : 0, c1 = 6*t + 2*k + 1 < 128 ? H[6*t + 2*k + 1] : 0;
                w[k] = (c0 > 1023 ? 1023 : c0) | ((c1 > 1023 ? 1023 : c1) << 16);
            }
            vm_st16(A.x + area + (b*22 + t)*16, (vm_u4) { w[0], w[1], w[2], (tok + r) << 16 });
        }
        vm_u4    got0 = { 0, 0, 0, 0 }, got1 = got0, got2 = got0;
        q4_gather<Q4_NB*22>(A, tok + r, [&](int c) Q4_INL { return area + (uint32_t) c*16; }, [&](int c, vm_u4 x) Q4_INL {
            const int j = c % 22;
            got0 = c < 512 ? x : got0;
            got1 = c >= 512 && c < 1024 ? x : got1;
            got2 = c >= 1024 ? x : got2;
            (void) q4_ds_add(G + 3*j, x.x);
            (void) q4_ds_add(G + 3*j + 1, x.y);
            if (j < 21) {
                (void) q4_ds_add(G + 3*j + 2, x.z);
            }
        });
        __syncthreads();
        q4_check_dead();
        if (t < 64) { // sums from the largest score down
            const uint32_t g = G[63 - t], hi = g >> 16, own = hi + (g & 0xFFFF);
            uint32_t x = own;
            x += vm_dpp<0x111>(x);
            x += vm_dpp<0x112>(x);
            x += vm_dpp<0x114>(x);
            x += vm_dpp<0x118>(x);
            const uint32_t s0 = __builtin_amdgcn_readlane(x, 15), s1 = __builtin_amdgcn_readlane(x, 31), s2 = __builtin_amdgcn_readlane(x, 47);
            x += t < 16 ? 0 : t < 32 ? s0 : t < 48 ? s0 + s1 : s0 + s1 + s2;
            const uint64_t m = __builtin_amdgcn_ballot_w64(x >= need);
            const int      f = m ? __builtin_ctzll(m) : 0;
            if (t == f) {
                const bool     odd = x - own + hi >= need;
                R[0] = m ? 2*(63 - t) + (odd ? 1 : 0) : 0xFFFFFFFFu;
                R[1] = need - (x - own) - (odd ? 0 : hi);
            }
        }
        __syncthreads();
        const uint32_t B = R[0];
        if (B == 0xFFFFFFFFu) { // fewer than ntop visible pools
            all = true;
            break;
        }
        path = path*128 + B;
        need = R[1];
        if (r == 2) { // the last bin may have more pools than needed: the first blocks take theirs
            uint32_t before = 0;
#pragma unroll
            for (int k = 0; k < 3; k++) {
                const int c = t + 512*k;
                if (c < b*22 && (uint32_t) (c % 22) == B/6) {
                    const vm_u4    g = k == 0 ? got0 : k == 1 ? got1 : got2;
                    const uint32_t w = B % 6 < 2 ? g.x : B % 6 < 4 ? g.y : g.z;
                    before += (B & 1) ? w >> 16 : w & 0xFFFF;
                }
            }
            if (t == 0) {
                R[2] = 0;
            }
            uint64_t tie[4];
            uint32_t nt = 0;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                tie[k] = __builtin_amdgcn_ballot_w64(key[k] != 0xFFFFFFFFu && (key[k] >> sft) == path);
                nt += __builtin_popcountll(tie[k]);
            }
            __syncthreads();
            if (before) {
                (void) q4_ds_add(R + 2, before);
            }
            if ((t & 63) == 0) {
                H[t >> 6] = nt;
            }
            __syncthreads();
            const uint32_t bf = R[2];
            const int      quota = need > bf ? (int) (need - bf) : 0;
            int sum, rank = q4_before(H, sum);
#pragma unroll
            for (int k = 0; k < 4; k++) {
                if (key[k] != 0xFFFFFFFFu) {
                    const uint32_t x = key[k] >> sft;
                    if (x > path || (x == path && rank + q4_mbcnt(tie[k]) < quota)) {
                        sel |= 1u << k;
                    }
                }
                rank += __builtin_popcountll(tie[k]);
            }
        }
    }
    if (all) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
            sel |= key[k] != 0xFFFFFFFFu ? 1u << k : 0;
        }
    }
    return sel;
}

static __device__ __forceinline__ void q4_att2(const q4_args & A, q4_lds L, const VM_C q4_layer & Y, uint32_t ti, uint32_t ts, uint32_t to, int il) {
    Q4_OP("att2");
    const int t = v2_tid(), b = q4_bid();
    const VM_C q4_inputs & I = q4_in(A);
    const int cur = q4_tk(L, cell), icur = q4_tk(L, icell);
    VM_L uint32_t * const Q  = (VM_L uint32_t *) (L + Q4_L_W);                 // f16 [16][256]
    VM_L float *    const K  = (VM_L float *) (Q + 2048), * const V = K + 512, * const IQ = V + 512, * const IK = IQ + 512, * const SQ = IK + 128, * const SK = SQ + 64, * const SI = SK + 64;
    VM_L float *    const GQ = SI + 64;                                        // scales of the query heads
    VM_L uint16_t * const KC = (VM_L uint16_t *) (GQ + 16), * const VC = KC + 512, * const NP = VC + 512, * const RK = NP + 128; // f16 rows of the token
    VM_L uint32_t * const N  = (VM_L uint32_t *) (RK + 128), * const CL = N + 4;     // number of cells, cells
    VM_L uint32_t * const W  = CL + Q4_MAXC;                                   // 16 KB of partial sums or the pool scores
    q4_gather<1536>(A, ti, [&](int c) Q4_INL { return Q4_X_AQ + (uint32_t) c*16; }, [&](int c, vm_u4 x) Q4_INL {
        const vm_f4 f = q4_unpack4(x);
        if (c < 1024) {
            *(VM_L v2_u2 *) (Q + 2*c) = (v2_u2) { vm_f2h(f.x) | (vm_f2h(f.y) << 16), vm_f2h(f.z) | (vm_f2h(f.w) << 16) };
        } else if (c < 1408) {
            const int k = (c - 1024) >> 7, r = (c & 127) >> 1, h = c & 1;
            *(VM_L vm_f4 *) (K + k*512 + (k < 2 ? 256*(r >> 5) + q4_dim(r & 31, h) : 128*(r >> 4) + q4_dim(r & 15, h))) = f;
        } else {
            const v2_f3 g = q4_g3(x);
            const int   r = c & 63;
            if (c < 1472) {
                *(VM_L v2_f2 *) (IK + 2*r) = (v2_f2) { g.x, g.y };
                SQ[r] = g.z;
            } else {
                SK[r] = g.x;
                SI[r] = g.y;
            }
        }
    });
    const int   nid[4] = { q4_tk(L, nidx[0]), q4_tk(L, nidx[1]), q4_tk(L, nidx[2]), q4_tk(L, nidx[3]) };
    const bool  real = nid[0] != nid[1]; // the token completes a pool
    const int   rep  = q4_tk(L, nrep);
    uint32_t old[4]; // raw indexer keys of the pool
#pragma unroll
    for (int k = 0; k < 4; k++) {
        old[k] = q4_any<uint32_t>();
    }
    if (t < 64 && real) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
            old[k] = *(const VM_G uint32_t *) (Y.ic + (uint64_t) nid[k]*256 + t*4);
        }
    }
    const float ikn0 = t < 64 && real ? ((const VM_G float *) Y.ikn)[2*t] : 0.0f, ikn1 = t < 64 && real ? ((const VM_G float *) Y.ikn)[2*t + 1] : 0.0f;
    __syncthreads();
    q4_check_dead();
    q4_mark(A, il, 30);
    const int   l = t & 63;
    const float eps = Y.eps;
    {
        const float sk = v2_sum32(SK[l]), g0 = rsqrtf(vm_lane(sk, 0)/256.0f + eps), g1 = rsqrtf(vm_lane(sk, 32)/256.0f + eps);
        KC[t] = (uint16_t) vm_f2h(K[t]*(t < 256 ? g0 : g1));
        VC[t] = (uint16_t) vm_f2h(V[t]);
    }
    if (t < 64) {
        const float s = q4_sum4(SQ[t]);
        if ((t & 3) == 0) {
            GQ[t >> 2] = 0.0625f*rsqrtf(s/256.0f + eps);
        }
        ((VM_L uint32_t *) RK)[t] = vm_f2h(IK[2*t]) | (vm_f2h(IK[2*t + 1]) << 16);
        if (real) { // mean of 4 raw keys, norm, rotation to the first member
            asm volatile("" ::: "memory");
            const uint32_t own = ((VM_L uint32_t *) RK)[t];
            float m0 = 0.0f, m1 = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const uint32_t h = nid[k] == icur ? own : old[k];
                m0 += vm_h2f(h & 0xFFFF);
                m1 += vm_h2f(h >> 16);
            }
            m0 *= 0.25f;
            m1 *= 0.25f;
            const float g = rsqrtf(vm_sum64(m0*m0 + m1*m1)/128.0f + eps);
            VM_L v2_f2 * const M = (VM_L v2_f2 *) W;
            M[t] = (v2_f2) { m0*g*ikn0, m1*g*ikn1 };
            asm volatile("" ::: "memory");
            v2_f2 y = M[t];
            if (t < 32) { // dimensions 2t, 2t + 1 and their partners 32 further
                const v2_f2 z = M[t ^ 16];
                VM_L const v2_f2 * const RT = (VM_L const v2_f2 *) (L + Q4_L_RT) + 32;
                y = (v2_f2) { q4_rot(RT, y.x, z.x, (2*t) & 31, t >= 16), q4_rot(RT, y.y, z.y, (2*t + 1) & 31, t >= 16) };
            }
            ((VM_L uint32_t *) NP)[t] = vm_f2h(y.x) | (vm_f2h(y.y) << 16);
        }
    }
    // own pools: visible or not
    const bool score = I.npool > I.ntop;
    const int  n     = (I.npool + Q4_NB - 1)/Q4_NB;
    VM_L uint32_t * const SC = W + 1024;
    {
        const uint32_t v0 = q4_tk(L, vis[0]), nv = q4_tk(L, vis[1]);
        int k = 0;
        do {
            const int i = t + 512*k, p = q4_pool(b, i);
            if (i < n) {
                const bool vis = p < I.npool && (uint32_t) p - v0 < nv;
                const int  c   = p < I.npool ? ((const VM_G int32_t *) I.pcell)[p] : 0;
                SC[i] = vis ? (uint32_t) c : 0xFFFFFFFFu;
            }
            k++;
        } while (512*k < n);
    }
    __syncthreads();
    if (b == Q4_NB - 1) { // the rows of the token go to the caches
        if (t < 64) {
            *(VM_G vm_u4 *) (Y.kc + (uint64_t) cur*1024 + t*16) = ((VM_L vm_u4 *) KC)[t];
            *(VM_G vm_u4 *) (Y.vc + (uint64_t) cur*1024 + t*16) = ((VM_L vm_u4 *) VC)[t];
            if (t < 16) {
                *(VM_G vm_u4 *) (Y.ic + (uint64_t) icur*256 + t*16) = ((VM_L vm_u4 *) RK)[t];
            } else if (t < 32 && real) {
                *(VM_G vm_u4 *) (Y.pk + (uint64_t) rep*256 + (t & 15)*16) = ((VM_L vm_u4 *) NP)[t & 15];
            }
        }
    }
    uint32_t sel = 0;
    if (score) {
        const float si = vm_sum16(SI[l]), sc = 0.08838834765f;
        const float g0 = sc*rsqrtf(vm_lane(si, 0)/128.0f + eps), g1 = sc*rsqrtf(vm_lane(si, 16)/128.0f + eps),
                    g2 = sc*rsqrtf(vm_lane(si, 32)/128.0f + eps), g3 = sc*rsqrtf(vm_lane(si, 48)/128.0f + eps);
        q4_scores(A, Y, SC, IQ, (VM_L const vm_u4 *) NP, n, real ? rep : -2, g0, g1, g2, g3);
        Q4_CODE(64, 12);
        __syncthreads();
        q4_mark(A, il, 31);
        sel = q4_select(A, SC, W, n, ts);
    } else if (t < n) {
        sel = SC[t] != 0xFFFFFFFFu ? 1 : 0;
    }
    {
        uint64_t pick[4];
        uint32_t np = 0;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            pick[k] = __builtin_amdgcn_ballot_w64((sel >> k & 1) != 0);
            np += __builtin_popcountll(pick[k]);
        }
        if ((t & 63) == 0) {
            W[t >> 6] = np;
        }
        __syncthreads();
        int sum, o = q4_before(W, sum);
#pragma unroll
        for (int k = 0; k < 4; k++) {
            if (sel >> k & 1) {
                const vm_u4 m  = ((const VM_G vm_u4 *) I.pidx)[q4_pool(b, t + 512*k)];
                const int   at = 4*(o + q4_mbcnt(pick[k]));
                if (at + 4 <= Q4_MAXC - 4) {
                    *(VM_L vm_u4 *) (CL + at) = m;
                }
            }
            o += __builtin_popcountll(pick[k]);
        }
        if (t == 0) {
            N[0] = 4*sum;
        }
    }
    if (t == 0 && b >= Q4_NB - 3) { // cells after the last complete pool
        const int c = ((VM_L const int32_t *) (L + Q4_L_TK + offsetof(q4_tok, tail)))[Q4_NB - 1 - b];
        if (c < I.nkv) {
            CL[Q4_MAXC - 4] = c;
            N[1] = 1;
        } else {
            N[1] = 0;
        }
    } else if (t == 0) {
        N[1] = 0;
    }
    __syncthreads();
    q4_mark(A, il, 32);

    // a wave: 2 heads, two cells at a time with 32 lanes each, 8 values per lane
    constexpr int P = 3;
    const int wave = t >> 6, kvh = wave >> 2, hd = 8*kvh + 2*(wave & 3), half = (t >> 5) & 1, seg = t & 31;
    const int nl = min((int) __builtin_amdgcn_readfirstlane(N[0]), Q4_MAXC - 4), nc = nl + (int) __builtin_amdgcn_readfirstlane(N[1]), ns = (nc + 1) >> 1;
    const vm_u4 q0 = ((VM_L vm_u4 *) Q)[hd*32 + seg], q1 = ((VM_L vm_u4 *) Q)[hd*32 + 32 + seg];
    const float g0 = GQ[hd], g1 = GQ[hd + 1];
    const uint64_t kb = Y.kc + kvh*512 + seg*16, vb = Y.vc + kvh*512 + seg*16;
    vm_u4 k[P], x[P];
    int   c[P];
    auto load = [&](int p, int i) Q4_INL {
        const int j = 2*i + half;
        c[p] = j < nc ? (int) CL[j < nl ? j : Q4_MAXC - 4] : -1;
        const uint64_t o = (uint64_t) (c[p] < 0 ? 0 : c[p])*1024;
        k[p] = *(const VM_G vm_u4 *) (kb + o);
        x[p] = *(const VM_G vm_u4 *) (vb + o);
    };
#pragma unroll
    for (int p = 0; p < P; p++) {
        load(p, p);
    }
    const vm_u4 kc = ((VM_L vm_u4 *) KC)[kvh*32 + seg], xc = ((VM_L vm_u4 *) VC)[kvh*32 + seg];
    float a0[8], a1[8];
#pragma unroll
    for (int d = 0; d < 8; d++) {
        a0[d] = a1[d] = 0.0f;
    }
    v2_f2 ref = { -1e30f, -1e30f }, S = { 0.0f, 0.0f };
    auto rescale = [&](v2_f2 f) Q4_INL {
        S *= f;
#pragma unroll
        for (int d = 0; d < 8; d++) {
            a0[d] *= f.x;
            a1[d] *= f.y;
        }
    };
    for (int i = 0; i < ns; i += P) {
#pragma unroll
        for (int p = 0; p < P; p++) {
            const vm_u4 kk = c[p] == cur ? kc : k[p], xx = c[p] == cur ? xc : x[p];
            v2_f2 s = { 0.0f, 0.0f };
            s.x = v2_dot2(q0.x, kk.x, s.x); s.y = v2_dot2(q1.x, kk.x, s.y);
            s.x = v2_dot2(q0.y, kk.y, s.x); s.y = v2_dot2(q1.y, kk.y, s.y);
            s.x = v2_dot2(q0.z, kk.z, s.x); s.y = v2_dot2(q1.z, kk.z, s.y);
            s.x = v2_dot2(q0.w, kk.w, s.x); s.y = v2_dot2(q1.w, kk.w, s.y);
            s = (v2_f2) { v2_sum32(s.x)*g0, v2_sum32(s.y)*g1 };
            s = c[p] >= 0 ? s : (v2_f2) { -1e38f, -1e38f };
            const v2_f2 nr = { fmaxf(ref.x, s.x), fmaxf(ref.y, s.y) };
            if (__builtin_amdgcn_ballot_w64(nr.x != ref.x || nr.y != ref.y) != 0) {
                rescale((v2_f2) { v2_exp(ref.x - nr.x), v2_exp(ref.y - nr.y) });
                ref = nr;
            }
            const v2_f2 w = { v2_exp(s.x - ref.x), v2_exp(s.y - ref.y) };
            S += w;
            const uint32_t h[4] = { xx.x, xx.y, xx.z, xx.w };
#pragma unroll
            for (int d = 0; d < 4; d++) {
                a0[2*d]     = v2_mac_lo(h[d], w.x, a0[2*d]);
                a1[2*d]     = v2_mac_lo(h[d], w.y, a1[2*d]);
                a0[2*d + 1] = v2_mac_hi(h[d], w.x, a0[2*d + 1]);
                a1[2*d + 1] = v2_mac_hi(h[d], w.y, a1[2*d + 1]);
            }
            load(p, i + p + P);
        }
    }
    Q4_CODE(72, 8);
    Q4_CODE_AT(out, 80, 4);
    // the halves of the wave meet in LDS, accesses of one wave are ordered
    VM_L vm_f4 * const ac = (VM_L vm_f4 *) W + wave*(32*5 + 32);
    ((VM_L v2_f2 *) (ac + 160))[t & 63] = ref;
    asm volatile("" ::: "memory");
    const v2_f2 ro = ((VM_L v2_f2 *) (ac + 160))[(t & 63) ^ 32], r = { fmaxf(ref.x, ro.x), fmaxf(ref.y, ro.y) };
    rescale((v2_f2) { v2_exp(ref.x - r.x), v2_exp(ref.y - r.y) });
    VM_L vm_f4 * const o = ac + seg*5;
    if (half) {
        o[0] = (vm_f4) { a0[0], a0[1], a0[2], a0[3] };
        o[1] = (vm_f4) { a0[4], a0[5], a0[6], a0[7] };
        o[2] = (vm_f4) { a1[0], a1[1], a1[2], a1[3] };
        o[3] = (vm_f4) { a1[4], a1[5], a1[6], a1[7] };
        *(VM_L v2_f2 *) (o + 4) = S;
    }
    asm volatile("" ::: "memory");
    if (!half) {
        const uint64_t dst = A.x + Q4_X_AC + (uint64_t) ((b*16 + hd)*64 + 2*seg)*16;
        vm_st16(dst,        q4_pack4(o[0] + (vm_f4) { a0[0], a0[1], a0[2], a0[3] }, to));
        vm_st16(dst + 16,   q4_pack4(o[1] + (vm_f4) { a0[4], a0[5], a0[6], a0[7] }, to));
        vm_st16(dst + 1024, q4_pack4(o[2] + (vm_f4) { a1[0], a1[1], a1[2], a1[3] }, to));
        vm_st16(dst + 1040, q4_pack4(o[3] + (vm_f4) { a1[4], a1[5], a1[6], a1[7] }, to));
        S += *(VM_L v2_f2 *) (o + 4);
        if (seg < 2) {
            vm_st16(A.x + Q4_X_PM + (b*16 + hd + seg)*16, seg == 0 ? q4_f3(r.x, S.x, 0.0f, to) : q4_f3(r.y, S.y, 0.0f, to));
        }
    }
    q4_mark(A, il, 33);
}

// ---------------------------------------------------------------- full attention: sum of the partial results, gate

static __device__ __forceinline__ void q5_att3(const q4_args & A, q4_lds L, uint32_t ti, uint32_t to, int n) {
    Q4_OP("att3");
    const int t = v2_tid(), b = q4_bid(), sh0 = q4_sh0(b), nv = q4_nsh(b), wave = t >> 6, bb = t & 63;
    VM_L vm_f4 * const AC = (VM_L vm_f4 *) (L + Q4_L_W);                       // [2][60][16]
    VM_L v2_f2 * const PM = (VM_L v2_f2 *) (AC + 2*960);                       // [2][64]
    VM_L float * const O  = (VM_L float *) (PM + 128);                         // [2][64]
    q4_lsync(); // other waves still read the list of cells
    q4_gather<2048>(A, ti, [&](int c) Q4_INL {
        const int w = c >> 10, k = c & 1023, r = sh0 + w, h = r >> 2;
        return w >= nv || k >= 1020 ? Q4_NONE : k < 960 ? Q4_X_AC + (uint32_t) (((k >> 4)*16 + h)*64 + 16*(r & 3) + (k & 15))*16 : Q4_X_PM + (uint32_t) ((k - 960)*16 + h)*16;
    }, [&](int c, vm_u4 x) Q4_INL {
        const int w = c >> 10, k = c & 1023;
        if (k < 960) {
            AC[w*960 + k] = q4_unpack4(x);
        } else {
            PM[w*64 + k - 960] = (v2_f2) { __uint_as_float(x.x), __uint_as_float(x.y) };
        }
    });
    q4_lsync();
    q4_mark(A, n, 34);
#pragma unroll
    for (int w = 0; w < 2; w++) {
        if (w < nv) {
            const v2_f2 m = bb < Q4_NB ? PM[w*64 + bb] : (v2_f2) { -1e30f, 0.0f };
            const float r = vm_max16(m.x), M = fmaxf(fmaxf(vm_lane(r, 0), vm_lane(r, 16)), fmaxf(vm_lane(r, 32), vm_lane(r, 48)));
            const float f = v2_exp(m.x - M), k = 1.0f/vm_sum64(f*m.y);
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int   g = 2*wave + j;
                const vm_f4 a = (bb < Q4_NB ? AC[(w*60 + bb)*16 + g] : (vm_f4) { 0.0f, 0.0f, 0.0f, 0.0f })*f;
                const vm_f4 y = { vm_sum64(a.x), vm_sum64(a.y), vm_sum64(a.z), vm_sum64(a.w) };
                if (bb == 0) {
                    *(VM_L vm_f4 *) (O + w*64 + 4*g) = y*k*((VM_L vm_f4 *) (L + Q4_L_Z + w*256))[g];
                }
            }
        }
    }
    q4_lsync();
    if (t < 128 && wave < nv) {
        const int i = t & 63;
        const uint32_t tk = q5_tok(to);
        uint32_t q, d;
        q5_quant4(((VM_L vm_f4 *) (O + wave*64))[i & 15], 0, q, d);
        if (i < 16) {
            q5_st16(A, i*16, Q5_X_A + (sh0 + wave)*256, (vm_u4) { q, d, 0, tk });
        }
    }
    q4_mark(A, n, 35);
}

// ---------------------------------------------------------------- n-gram embedding: gated value and a dilated convolution of it

static __device__ __forceinline__ void q5_ngram(const q4_args & A, q4_lds L, const VM_C q4_ple & Y, float eps, uint32_t tb, uint64_t norm, uint32_t tn) {
    Q4_OP("ngram");
    const int t = v2_tid(), l = t & 63, w = Q5_WAVE(), b = q4_bid(), u0 = q5_u0(b), nu = q5_u0(b + 1) - u0, c = t & 15, qw = t >> 4;
    const uint32_t vw = (qw >> 3)*2080 + (qw & 7)*256 + c*16, vs = (qw >> 3)*130 + (qw & 7)*16 + (c >> 1)*2;
    auto load = [&](q4_slot & s, int j) Q4_INL { // a unit of the value and its keys of the 4 streams
        const int i = j/5, k = j - 5*i, r = 4*(u0 + i) + (k > 0 ? 2048*(k - 1) : 0);
        s = q4_row<65>(k == 0 ? Y.value : Y.key, k == 0 ? 2048 : 8192, i < nu ? r : -1, vw, vs);
    };
    q4_slot s[Q5_P];
#pragma unroll
    for (int p = 0; p < Q5_P; p++) {
        load(s[p], p);
    }
    uint32_t aq[4], ad[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        q5_quant4(((const VM_G vm_f4 *) Y.emb)[(t & 127)*4 + i], 1, aq[i], ad[i]);
    }
    const vm_u4 a = { aq[0], aq[1], aq[2], aq[3] };
    const vm_f4 d = { q5_f(ad[0]), q5_f(ad[1]), q5_f(ad[2]), q5_f(ad[3]) };
    VM_L float * const P = (VM_L float *) (L + Q5_L_PQ), * const VL = (VM_L float *) (L + Q5_L_V), * const G = (VM_L float *) (L + Q5_L_Z);
    const int at = ((l >> 2) & 3)*32 + (w >> 1)*8 + (w & 1)*4 + (l >> 4);
    q5_run(s, 5*nu, load, [&](const q4_slot & x, int) Q4_INL { return q5_dot(x, a, d); }, [&](int i, float f) Q4_INL { P[at + i*32] = f; });
    q4_lsync();
    // waves 0..3: keys of a stream, 4: values; a lane has a row
    const bool on = l < 4*nu;
    const int  e  = w*2048 + 4*u0 + l;
    const uint64_t ps = Y.ps + A.ds + (uint64_t) q4_tk(L, s_copy)*(8192*36) + (uint64_t) e*36;
    float r = 0.0f, nw = 0.0f, wc = 0.0f, h8 = 0.0f;
    vm_f4 h0 = { 0.0f, 0.0f, 0.0f, 0.0f }, h4 = h0;
    v2_u2 cw = { 0, 0 };
    if (w < 5) {
        const float y = on ? q5_add8(P + (5*(l >> 2) + (w < 4 ? 1 + w : 0))*32 + (l & 3)*8) : 0.0f;
        float f0 = y, f1 = 0.0f, f2 = 0.0f;
        if (w == 4) {
            VL[l] = y;
        } else {
            q5_res_load(L, w, norm, r, nw);
            if (on) {
                f1 = y*((const VM_G float *) Y.nk)[e]*r*((const VM_G float *) Y.nq)[e];
                f2 = r*r;
                wc = ((const VM_G float *) Y.nc)[e];
                cw = ((const VM_G v2_u2 *) Y.conv)[e];
                h0 = *(const VM_G vm_f4u *) ps;
                h4 = *(const VM_G vm_f4u *) (ps + 16);
                h8 = *(const VM_G float *) (ps + 32);
            }
        }
        f0 = vm_sum64(f0*f0);
        f1 = vm_sum64(f1);
        f2 = vm_sum64(f2);
        const uint32_t tk = q5_tok(tb), zo = l < Q4_NB ? l*16 : Q4_NONE, zs = Q5_X_PL + w*1024;
        if (l == 0) {
            q5_st16(A, b*16, zs, (vm_u4) { __float_as_uint(f0), __float_as_uint(f1), __float_as_uint(f2), tk });
        }
        vm_u4 z = q5_ld(A, zo, zs);
        q5_poll<false>(A, z, zo, zs, tk, l < Q4_NB);
        const bool ok = l < Q4_NB;
        const float kk = vm_sum64(ok ? q5_f(z.x) : 0.0f), kx = vm_sum64(ok ? q5_f(z.y) : 0.0f), xx = vm_sum64(ok ? q5_f(z.z) : 0.0f);
        const float sc = kx*rsqrtf(kk/2048.0f + eps)*rsqrtf(xx/2048.0f + eps)/45.254833995939f;
        const float g  = q4_sigm(copysignf(sqrtf(fmaxf(fabsf(sc), 1e-6f)), sc)*(sc != 0.0f ? 1.0f : 0.0f));
        if (l == 0) {
            G[w] = w < 4 ? g : kk;
        }
    }
    q4_lsync();
    if (w < 4) {
        const float g = G[w], gv = VL[l]*g, x = gv*rsqrtf(g*g*G[4]/2048.0f + eps)*wc;
        const float y = q4_silu(vm_h2f(cw.x & 0xFFFF)*h0.x + vm_h2f(cw.x >> 16)*h0.w + vm_h2f(cw.y & 0xFFFF)*h4.z + vm_h2f(cw.y >> 16)*x);
        if (on) {
            r += gv + y;
            const uint64_t pd = Y.pd + A.dd + (uint64_t) e*36;
            *(VM_G vm_f4u *) pd        = (vm_f4) { h0.y, h0.z, h0.w, h4.x };
            *(VM_G vm_f4u *) (pd + 16) = (vm_f4) { h4.y, h4.z, h4.w, h8 };
            *(VM_G float *) (pd + 32)  = x;
        }
        q5_res(A, L, w, r, nw, true, tn, 0, 0);
    }
}

// ---------------------------------------------------------------- logits: rows r0..r1, every wave has its own

// passes the input of the output matrix on from the last card; every block takes a part, the wait takes milliseconds
static __device__ __forceinline__ void q4_relay(const q4_args & A, uint32_t tok) {
    Q4_OP("relay");
    const int t = v2_tid(), b = q4_bid(), c0 = 512*b/Q4_NB, n = 512*(b + 1)/Q4_NB - c0;
    const uint64_t p = A.hx + (uint64_t) c0*16;
    tok &= 0xFFFF;
    if (t < 64) {
        uint32_t spin = 0;
        while (__builtin_amdgcn_readfirstlane(((const VM_G volatile uint32_t *) p)[3] >> 16) != tok) {
            __builtin_amdgcn_s_sleep(12);
            q4_look_up<4>(++spin);
        }
        if (t < n) {
            vm_st16(A.x + Q4_X_M + (c0 + t)*16, q4_wait(p + t*16, tok));
        }
    }
    __syncthreads();
}

static __device__ __forceinline__ void q4_logits(const q4_args & A, q4_lds L, uint32_t ti) {
    Q4_OP("logits");
    const int t = v2_tid(), b = q4_bid(), l = t & 63, w = b*8 + (t >> 6), n = A.r1 - A.r0;
    const int a0 = A.r0 + (int) ((int64_t) n*w/(Q4_NB*8)), a1 = A.r0 + (int) ((int64_t) n*(w + 1)/(Q4_NB*8));
    const int M = A.vrows;
    const uint64_t wp = A.wout, y = (A.yh ? A.yh : A.y) + (int64_t) A.yo*4;
    const bool host = A.yh != 0;
    q4_slot s[4][2];
    auto load = [&](q4_slot * p, int r) Q4_INL {
        p[0] = q4_row<65>(wp, M, r < a1 ? r : -1, l*16, (l >> 1)*2);
        p[1] = q4_row<65>(wp, M, r < a1 ? r : -1, 1024 + l*16, 64 + (l >> 1)*2);
    };
#pragma unroll
    for (int p = 0; p < 4; p++) {
        load(s[p], a0 + p);
    }
    (void) q4_take_mixed(A, L, ti);
    __syncthreads();
    const vm_u4 x0 = ((VM_L vm_u4 *) (L + Q4_L_X))[l], x1 = ((VM_L vm_u4 *) (L + Q4_L_X))[64 + l];
    const float d0 = ((VM_L float *) (L + Q4_L_X + 2048))[l >> 1], d1 = ((VM_L float *) (L + Q4_L_X + 2048))[32 + (l >> 1)];
    float acc = 0.0f;
    for (int r = a0; r < a1; r += 4) {
#pragma unroll
        for (int p = 0; p < 4; p++) {
            const float v = vm_sum64(q4_dot(s[p][0], x0)*d0 + q4_dot(s[p][1], x1)*d1);
            acc = ((r - a0) & 63) + p == l ? v : acc;
            load(s[p], r + p + 4);
        }
        if (((r - a0) & 63) == 60 || r + 4 >= a1) {
            const int k = a0 + ((r - a0) & ~63) + l;
            if (k < a1 && k < r + 4) {
                if (host) {
                    asm volatile("global_store_dword %0, %1, off glc slc" :: "v"(y + (int64_t) k*4), "v"(acc) : "memory");
                } else {
                    ((VM_G float *) y)[k] = acc;
                }
            }
        }
    }
}

// ---------------------------------------------------------------- program

static __device__ __forceinline__ void q5_start(const q4_args & A, q4_lds L) { // inputs of the token
    const int t = v2_tid();
    const VM_G int32_t * const tk = (const VM_G int32_t *) ((uint64_t) __builtin_amdgcn_kernarg_segment_ptr() + offsetof(q4_args, tk));
    if (t < (int) (sizeof(q4_tok)/4)) {
        ((VM_L int32_t *) (L + Q4_L_TK))[t] = tk[t];
    }
    if (t < 8) { // addresses
        ((VM_L uint32_t *) (L + Q5_L_ID))[t] = 0;
    }
    if (t == 0) {
        *(VM_L uint32_t *) (L + Q4_L_DEAD) = 0;
    }
    const float theta = q4_in(A).theta;
    if (t < 64 && theta != 0.0f) { // angles of the token and of the first member of the pool it completes; the components take turns
        const int   j  = t & 31, k = j % 3;
        const float th = (float) tk[t < 32 ? k : 4 + k]*powf(theta, (float) j);
        ((VM_L v2_f2 *) (L + Q4_L_RT))[t] = (v2_f2) { cosf(th), sinf(th) };
    }
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const q4_upd u = A.up[k];
#pragma clang loop unroll(disable)
        for (int64_t i = t + 512*q4_bid(); i < u.n; i += 512*Q4_NB) {
            ((VM_G vm_u4 *) u.dst)[i] = ((const VM_G vm_u4 *) u.src)[i];
        }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
}

#ifndef GCN_VM_HELPERS
static __global__ void __launch_bounds__(Q4_NT, 1) __attribute__((amdgpu_num_vgpr(128))) vm4_main(const q4_args A) {
    __shared__ __align__(16) uint8_t lds[Q4_LDS];
    if (!vm_enter(A.gate, (uint32_t *) lds)) {
        return;
    }
    __builtin_amdgcn_s_dcache_inv();
    __builtin_amdgcn_buffer_wbinvl1();
    const q4_lds L = (q4_lds) lds;
    const VM_C q4_layer * const prog = (const VM_C q4_layer *) (uint64_t) A.L;
    q4_way_out();
    q5_start(A, L);
    q5_first(A, L, prog[0].kind & Q4_K_PLE ? 0 : prog[0].hc[0].norm);
    for (int n = 0; n < A.nl; n++) {
        const VM_C q4_layer & Y = prog[n];
        uint32_t tk[4];
#pragma unroll
        for (int k = 0; k < 4; k++) { // the next descriptor
            tk[k] = v2_touch((const uint8_t *) (A.L + n + 1) + 64*k);
        }
        const bool attn = (Y.kind & Q4_K_ATTN) != 0;
        q4_slot s[8];
        const uint32_t T = A.tok0 + 2*n*Q4_OPS, U = T + Q4_OPS;
        if (Y.kind & Q4_K_PLE) {
            q5_ngram(A, L, *(const VM_C q4_ple *) Y.ple, Y.eps, T - 2, Y.hc[0].norm, T);
        }
        const uint64_t tap = (A.tapm >> n) & 1 ? A.tap + 8192*__builtin_popcount(A.tapm & ((1u << n) - 1)) : 0;
        // one copy of the shared stages for both halves: the code of a layer has to fit into the instruction cache (32 KB)
#pragma clang loop unroll(disable)
        for (int h = 0; h < 2; h++) {
            asm volatile("" : "+s"(h));
            const uint32_t H = T + h*Q4_OPS;
            Q4_LABEL(half);
            q5_down(A, L, Y.eps, H, H + 1, q5_ld_down { q4_lay(Y).hc[h].down, 260 }, s, n);
            q5_up(A, L, H + 1, H + 2, h ? Q5_M_Q | Q5_M_F : attn ? Q5_M_OLD : Q5_M_Q | Q5_M_TAP, h ? 0 : tap, q5_ld_up { q4_lay(Y).hc[h].up }, s, n);
            if (h == 0) {
                if (attn) {
                    Q4_LABEL(att);
                    q4_att1(A, L, q4_lay(Y), T + 2, T + 3, n);
                    q4_att2(A, L, q4_lay(Y), T + 3, T + 5, T + 8, n);
                    q5_att3(A, L, T + 8, T + 4, n);
                } else {
                    Q4_LABEL(qkvz);
                    q5_qkvz(A, L, q4_lay(Y), T + 2, T + 3, s, n);
                    vm_f4 S[8];
                    q5_gdn(A, L, q4_lay(Y), T + 3, T + 4, S, n);
                }
                Q4_LABEL(out);
                q5_out(A, L, q4_lay(Y).out, Y.eps, !attn, T + 4, T + 1, Y.hc[1].norm, Y.hc[0].dump, U, s, n);
            } else {
                q5_router(A, L, U + 2, U + 3, q5_ld_router { q4_lay(Y).router, q4_lay(Y).shgate }, s, n);
                q5_exp1(A, L, q4_lay(Y), U + 2, U + 3, U + 4, s, n);
                const bool last = n + 1 == A.nl, ple = !last && (prog[n + 1].kind & Q4_K_PLE) != 0;
                q5_exp2(A, L, q4_lay(Y), U + 4, U + 1, last ? A.hd.norm : ple ? 0 : prog[n + 1].hc[0].norm, last ? A.out : Y.hc[1].dump, last ? A.hout : 0, U + Q4_OPS, s, n);
            }
        }
        asm volatile("" :: "s"(tk[0]), "s"(tk[1]), "s"(tk[2]), "s"(tk[3]));
    }
    if (A.hd.norm) {
        const uint32_t T = A.tok0 + 2*A.nl*Q4_OPS;
        q4_slot s[8];
        q5_down(A, L, prog[0].eps, T, T + 1, q5_ld_down { A.hd.down, 256 }, s, A.nl);
        q5_up(A, L, T + 1, A.xt, Q5_M_OLD, A.hx, q5_ld_up { A.hd.up }, s, A.nl);
    } else if (A.hx) {
        q4_relay(A, A.xt);
    }
    if (A.hd.norm || A.hx) {
        q4_logits(A, L, A.xt);
    }
    q4_done(A);
}
#endif
