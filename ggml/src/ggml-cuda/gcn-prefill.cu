#include "gcn-prefill.cuh"

#if defined(GGML_USE_HIP) && defined(GCN)
typedef float pf_f4  __attribute__((ext_vector_type(4)));
typedef float pf_f4u __attribute__((ext_vector_type(4), aligned(4)));
#define PF_INL __attribute__((always_inline))
#endif

// ---------------------------------------------------------------- n-gram convolution

bool ggml_cuda_match_ple_conv(const ggml_cgraph * cgraph, int i, ggml_cuda_ple_conv & m) {
    static const ggml_op ops[] = { GGML_OP_IM2COL, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_RESHAPE, GGML_OP_UNARY };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);
    if (i + n > cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * t[n];
    for (int k = 0; k < n; ++k) {
        t[k] = cgraph->nodes[i + k];
        // the views of the chain have one use too, ggml_node_has_n_uses() rejects them
        const bool one_use = t[k]->view_src ? ggml_node_get_use_count(cgraph, i + k) == 1 && !(t[k]->flags & GGML_TENSOR_FLAG_OUTPUT)
                                            : ggml_node_has_n_uses(cgraph, i + k, 1);
        if (t[k]->op != ops[k] || (k + 1 < n && !one_use) || (t[k]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
        if (k > 0 && t[k]->src[k == 2 ? 1 : 0] != t[k - 1]) {
            return false;
        }
    }
    const ggml_tensor * im = t[0];
    const ggml_tensor * x  = im->src[1];
    const ggml_tensor * y  = t[2];
    const ggml_tensor * w  = y->src[0];
    const int32_t *     p  = (const int32_t *) im->op_params;
    const int64_t K = w->ne[0], C = w->ne[2], T = y->ne[1], S = y->ne[3];
    if (p[0] != 1 || p[2] != 0 || p[4] < 1 || p[6] != 0 || ggml_get_unary_op(t[6]) != GGML_UNARY_OP_SILU) {
        return false;
    }
    if (K != 4 || w->ne[1] != 1 || w->ne[3] != 1 || (w->type != GGML_TYPE_F16 && w->type != GGML_TYPE_F32) || !ggml_is_contiguous(w)) {
        return false;
    }
    const int64_t hist = (K - 1)*p[4];
    if (hist > 32 || C % 32 != 0 || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[0] != hist + T || x->ne[1] != 1 || x->ne[2] != C*S ||
            im->type != GGML_TYPE_F32 || y->ne[0] != 1 || y->ne[2] != C || y->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * pm = t[3];
    const ggml_tensor * d  = t[6];
    if (pm->ne[0] != C || pm->ne[1] != T || pm->ne[2] != 1 || pm->ne[3] != S || d->type != GGML_TYPE_F32 || !ggml_is_contiguous(d)) {
        return false;
    }
    m.x       = x;
    m.w       = w;
    m.dst     = (ggml_tensor *) d;
    m.dil     = p[4];
    m.n_nodes = n;
    return true;
}

// 32 channels x 32 tokens per block: x runs along the tokens, the output along the channels
template <typename W>
static __global__ void __launch_bounds__(256) ple_conv_f32(
        const float * __restrict__ x, const W * __restrict__ w, float * __restrict__ y,
        const int ldx, const int T, const int C, const int dil) {
#if defined(GGML_USE_HIP) && defined(GCN)
    __shared__ float tile[32][65];
    const int t0 = blockIdx.y*32;
    const int c0 = blockIdx.x*32;
    const int a  = threadIdx.x >> 3;
    const int b  = threadIdx.x & 7;
    const int n  = min(32, T - t0) + 3*dil; // columns in use
    x += ((size_t) blockIdx.z*C + c0 + a)*ldx + t0;
#pragma unroll
    for (int r = 0; r < 2; r++) {
        const int p = 4*b + 32*r;
        if (p + 4 <= n) {
            const pf_f4u v = *(const pf_f4u *) (x + p);
            tile[a][p] = v.x; tile[a][p + 1] = v.y; tile[a][p + 2] = v.z; tile[a][p + 3] = v.w;
        } else {
            for (int k = 0; k < 4; k++) {
                if (p + k < n) {
                    tile[a][p + k] = x[p + k];
                }
            }
        }
    }
    __syncthreads();
    if (t0 + a >= T) {
        return;
    }
    pf_f4 o;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int c = 4*b + j;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const W wk = w[(size_t) (c0 + c)*4 + k];
            float wf;
            if constexpr (sizeof(W) == 2) { wf = __half2float(wk); } else { wf = wk; }
            s += wf*tile[c][a + k*dil];
        }
        o[j] = s/(1.0f + expf(-s));
    }
    *(pf_f4u *) (y + ((size_t) blockIdx.z*T + t0 + a)*C + c0 + 4*b) = o;
#else
    GGML_UNUSED_VARS(x, w, y, ldx, T, C, dil);
    NO_DEVICE_CODE;
#endif
}

void ggml_cuda_op_ple_conv(ggml_backend_cuda_context & ctx, const ggml_cuda_ple_conv & m) {
    const int C = m.w->ne[2], ldx = m.x->ne[0], T = ldx - 3*m.dil, S = m.x->ne[2]/C;
    const dim3 grid(C/32, (T + 31)/32, S);
    if (m.w->type == GGML_TYPE_F16) {
        ple_conv_f32<__half><<<grid, 256, 0, ctx.stream()>>>((const float *) m.x->data, (const __half *) m.w->data, (float *) m.dst->data, ldx, T, C, m.dil);
    } else {
        ple_conv_f32<float><<<grid, 256, 0, ctx.stream()>>>((const float *) m.x->data, (const float *) m.w->data, (float *) m.dst->data, ldx, T, C, m.dil);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------- gated delta net over many tokens

#define GDN_RD  32  // k elements of a lane: 4 lanes per state column
#define GDN_RC  16  // state columns of a wave
#define GDN_RLD 36  // LDS words of one part of k or q: the four parts of a quad hit different banks
#define GDN_RT  8   // tokens of k and q in LDS

#if defined(GGML_USE_HIP) && defined(GCN)
// sum over the four lanes of a quad, the same value in each
static __device__ __forceinline__ float gdn_quad_sum(float x) {
    x += __builtin_amdgcn_update_dpp(x, x, 0xB1, 0xF, 0xF, true); // 1 0 3 2
    x += __builtin_amdgcn_update_dpp(x, x, 0x4E, 0xF, 0xF, true); // 2 3 0 1
    return x;
}
// the group is one wave and its LDS operations stay in order: only the compiler needs the fence
static __device__ __forceinline__ void gdn_fence() {
    __builtin_amdgcn_wave_barrier();
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
}
template <typename T>
static __device__ __forceinline__ T gdn_ld(const char * base, const uint32_t off) {
    return *(const __attribute__((address_space(1))) T *) (base + off);
}
#endif

// One wave keeps 16 columns of the state of a head in registers for all tokens, four lanes to a column.
// k, q and v of a block of four tokens are loaded one block ahead; k and q go through LDS, which hands every lane
// its 32 elements in the order of gated_delta_net_lds_wave64, so the sums are the same bit for bit.
// Stores sit right before the loads of the next block: waiting for a load also waits for the older stores.
static __global__ void __launch_bounds__(64) gated_delta_net_reg_wave64(const ggml_cuda_gdn_reg_args a) {
#if defined(GGML_USE_HIP) && defined(GCN)
    typedef const __attribute__((address_space(1))) char * gptr;
    __shared__ float kq[GDN_RT][2][4*GDN_RLD];
    __shared__ float gd[2][128]; // decay, beta

    const int      tid  = threadIdx.x;
    const int      part = tid & 3;
    const int      col  = blockIdx.z*GDN_RC + (tid >> 2);
    const uint32_t h    = blockIdx.x;
    const uint32_t seq  = blockIdx.y;
    const int      n    = (int) a.n_tokens;

    const uint32_t iq1 = fastmodulo(h, a.neqk1_magic);
    const uint32_t iq3 = fastdiv(seq, a.rq3_magic);

    const float * s_in  = a.s_in + (a.state_rows ? (int64_t) a.state_rows[seq]*a.state_row_stride : (int64_t) seq*a.H*128*128) + (int64_t) h*128*128;
    float *       s_out = a.s_out + ((int64_t) seq*a.H + h)*128*128;

    float S[GDN_RD];
#pragma unroll
    for (int l = 0; l < GDN_RD; l++) {
        S[l] = s_in[col*128 + 4*l + part];
    }

    // lanes 0-31 stage k, lanes 32-63 q, four elements each
    const int     kqi = tid >> 5;
    const int     l0  = tid & 31;
    const int64_t kqo = (iq3*a.sq3 + iq1*a.sq1)*4;
    const gptr    kb  = (gptr) a.k + kqo;
    const gptr    qb  = (gptr) a.q + kqo;
    const gptr    vb  = (gptr) a.v + (seq*a.sv3 + h*a.sv1)*4;
    const float * gb  = a.g    + seq*a.sb3 + h*a.sb1;
    const float * bb  = a.beta + seq*a.sb3 + h*a.sb1;
    const uint32_t s2 = (uint32_t) a.sq2*4;
    const uint32_t v2 = (uint32_t) a.sv2*4;
    const gptr    kq0 = kqi ? qb : kb;

    float * out = a.dst + ((int64_t) seq*n*a.H + h)*128 + col;
    const int64_t so = a.H*128;

    pf_f4 R[4];
    float V1[4];
    float g1, b1;

    auto load_kqv = [&](const int t0) PF_INL {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint32_t t = min(t0 + j, n - 1);
            R[j]  = *(const __attribute__((address_space(1))) pf_f4 *) (kq0 + (uint64_t) t*s2 + l0*16);
            V1[j] = *(const __attribute__((address_space(1))) float *) (vb + (uint64_t) t*v2 + (uint32_t) col*4);
        }
    };
    auto load_gb = [&](const int t0) PF_INL {
        const int64_t t = min(t0 + tid, n - 1);
        g1 = gb[t*a.sb2];
        b1 = bb[t*a.sb2];
    };
    auto stage_gb = [&](const int half) PF_INL {
        gd[0][64*half + tid] = expf(g1);
        gd[1][64*half + tid] = b1;
    };
#define GDN_STAGE_KQ(half)                                                                                  \
    _Pragma("unroll")                                                                                       \
    for (int j = 0; j < 4; j++) {                                                                           \
        float * d = &kq[4*(half) + j][kqi][l0];                                                             \
        d[0] = R[j].x; d[GDN_RLD] = R[j].y; d[2*GDN_RLD] = R[j].z; d[3*GDN_RLD] = R[j].w;                   \
    }
    auto read_kq = [&](pf_f4 * r, const int which, const int slot) PF_INL {
        const pf_f4 * s = (const pf_f4 *) &kq[slot][which][part*GDN_RLD];
#pragma unroll
        for (int l = 0; l < GDN_RD/4; l++) {
            r[l] = s[l];
        }
    };

    load_gb(0);
    load_kqv(0);
    stage_gb(0);
    GDN_STAGE_KQ(0);
    gdn_fence();
    float V[4] = { V1[0], V1[1], V1[2], V1[3] };
    load_gb(64);
    load_kqv(4);

    pf_f4 K[GDN_RD/4];
    float decay = gd[0][0];
    float beta  = gd[1][0];
    read_kq(K, 0, 0);

    float o_prev = 0.0f;
    int   t_prev = n; // nothing to store yet

    for (int t8 = 0; t8 < n; t8 += 8) {
#pragma unroll
        for (int half = 0; half < 2; half++) {
            const int t0 = t8 + 4*half;
            if (t0 >= n) {
                break;
            }
            if (half == 0 && (t0 & 63) == 0) {
                stage_gb(((t0 >> 6) + 1) & 1);
                load_gb(t0 + 128);
            }
            GDN_STAGE_KQ(1 - half);
            const float Vn[4] = { V1[0], V1[1], V1[2], V1[3] };
            gdn_fence();
            if (t_prev < n) {
                out[t_prev*so] = o_prev;
            }
            load_kqv(t0 + 8);
            __builtin_amdgcn_sched_barrier(0);

            float o[4] = {};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                if (t0 + j >= n) {
                    break;
                }
                const int slot = 4*half + j;
                pf_f4 Q[GDN_RD/4];
                read_kq(Q, 1, slot);
                __builtin_amdgcn_sched_barrier(0);

                float p = 0.0f;
#pragma unroll
                for (int l = 0; l < GDN_RD; l++) {
                    S[l] *= decay;
                    p += S[l]*K[l >> 2][l & 3];
                }
                p = gdn_quad_sum(p);
                const float delta = (V[j] - p)*beta;
                __builtin_amdgcn_sched_barrier(0);

                // for the next token: consumed after the loop below
                pf_f4 K1[GDN_RD/4];
                const float decay1 = gd[0][(t0 + j + 1) & 127];
                const float beta1  = gd[1][(t0 + j + 1) & 127];
                read_kq(K1, 0, (slot + 1) & (GDN_RT - 1));
                __builtin_amdgcn_sched_barrier(0);

                float po = 0.0f;
#pragma unroll
                for (int l = 0; l < GDN_RD; l++) {
                    S[l] += K[l >> 2][l & 3]*delta;
                    po += S[l]*Q[l >> 2][l & 3];
                }
                o[j] = gdn_quad_sum(po)*a.scale;
#pragma unroll
                for (int l = 0; l < GDN_RD/4; l++) {
                    K[l] = K1[l];
                }
                decay = decay1;
                beta  = beta1;
                __builtin_amdgcn_sched_barrier(0);
            }
            // every lane of a quad stores one token
            const float o0 = part & 1 ? o[1] : o[0];
            const float o1 = part & 1 ? o[3] : o[2];
            o_prev = part & 2 ? o1 : o0;
            t_prev = t0 + part;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                V[j] = Vn[j];
            }
        }
    }
    if (t_prev < n) {
        out[t_prev*so] = o_prev;
    }
#undef GDN_STAGE_KQ

#pragma unroll
    for (int l = 0; l < GDN_RD; l++) {
        s_out[col*128 + 4*l + part] = S[l];
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif
}

bool ggml_cuda_gdn_reg(const ggml_cuda_gdn_reg_args & a, const int64_t n_seqs, cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    static const bool disabled = getenv("GGML_CUDA_NO_GDN_REG") != nullptr;
    if (disabled || a.n_tokens > (1 << 24)) {
        return false;
    }
    gated_delta_net_reg_wave64<<<dim3(a.H, n_seqs, 128/GDN_RC), 64, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED_VARS(a, n_seqs, stream);
    return false;
#endif
}
