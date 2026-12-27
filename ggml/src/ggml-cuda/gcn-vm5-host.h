#pragma once

// included by gcn-vm.cu: qwen4exp with 512 experts, see gcn-vm5-kernel.cuh. The launches are those of gcn-vm4-host.h

// The nodes are found by the names of their weights and caches, the order in the graph does not matter.
// Another number of operations of any kind means that the graph is not the one that the kernel computes
static std::unique_ptr<q4_prog> f5_build(int card, const vm_cursor & C, vm_prog & V) {
    auto P = std::make_unique<q4_prog>();
    P->card = card;
    P->hid  = F5_E;
    bool ok = true;
    auto need = [&](bool x, const ggml_tensor * t, const char * what) {
        if (!x && ok && vm_debug()) {
            fprintf(stderr, "gcn-vm5: %s: %s (%s, %s, %lld x %lld x %lld)\n", what, t ? t->name : "-", t ? ggml_op_desc(t) : "-", t ? ggml_type_name(t->type) : "-",
                    t ? (long long) t->ne[0] : 0, t ? (long long) t->ne[1] : 0, t ? (long long) t->ne[2] : 0);
        }
        ok = ok && x;
        return t ? (uint64_t) t->data : 0;
    };
    auto same = [&](uint64_t & a, const ggml_tensor * t) { a = need(a == 0 || a == (uint64_t) t->data, t, "another input"); };
    auto state = [&](const ggml_tensor * t) { // all of them are in one buffer
        const ggml_backend_buffer_t b = t->view_src ? t->view_src->buffer : t->buffer;
        const uint64_t p = (uint64_t) ggml_backend_buffer_get_base(b);
        need(P->rs == 0 || P->rs == p, t, "another buffer");
        P->rs      = p;
        P->rs_size = ggml_backend_buffer_get_size(b);
    };
    auto op_of = [](const ggml_tensor * n) { return n->op == GGML_OP_UNARY ? Q4_U | (int) ggml_get_unary_op(n) : (int) n->op; };
    auto num = [](const ggml_tensor * t, const char * head) { // the number behind it, -1: another name
        const size_t k = strlen(head);
        return strncmp(t->name, head, k) == 0 && t->name[k] >= '0' && t->name[k] <= '9' ? atoi(t->name + k) : -1;
    };
    constexpr ggml_type F32 = GGML_TYPE_F32, F16 = GGML_TYPE_F16;
    constexpr int SILU = Q4_U | GGML_UNARY_OP_SILU, SIGM = Q4_U | GGML_UNARY_OP_SIGMOID;

    std::map<std::string, const ggml_tensor *> W;
    int i0 = 1 << 20, i1 = -1;
    for (const ggml_tensor * n : C.v) {
        for (const ggml_tensor * s : n->src) {
            if (s && s->op == GGML_OP_NONE && (strncmp(s->name, "blk.", 4) == 0 || strncmp(s->name, "output", 6) == 0)) {
                W[s->name] = s;
                const int il = num(s, "blk.");
                if (il >= 0) {
                    i0 = std::min(i0, il);
                    i1 = std::max(i1, il);
                }
            }
        }
    }
    const int nl = i1 - i0 + 1;
    if (nl < 1 || nl > Q4_MAXL) {
        need(false, C.v[0], "layers");
        return nullptr;
    }
    std::vector<f5_layer> & L = P->F;
    L.assign(nl, f5_layer {});
    auto find = [&](const std::string & name) {
        const auto it = W.find(name);
        return it == W.end() ? nullptr : it->second;
    };
    auto wq = [&](const std::string & name, int64_t K, int64_t M) { const ggml_tensor * t = find(name); return need(t && q4_is_w(t, K, M, 1), t, name.c_str()); };
    auto wf = [&](const std::string & name, ggml_type type, int64_t n) {
        const ggml_tensor * t = find(name);
        return need(t && t->type == type && ggml_nelements(t) == n && ggml_is_contiguous(t), t, name.c_str());
    };

    // operations of the parts
    std::map<int, int> want, have;
    auto count = [&](std::initializer_list<std::pair<int, int>> l) {
        for (const auto & x : l) {
            want[x.first] += x.second;
        }
    };
    int nattn = 0, nsel = 0;
    bool ple = false;
    V.first = C.v[0]->op == GGML_OP_REPEAT;
    for (int i = 0; i < nl; i++) {
        const std::string b = "blk." + std::to_string(i0 + i) + ".";
        f5_layer & Y = L[i];
        const bool attn = find(b + "attn_k.weight") != nullptr;
        for (int h = 0; h < 2; h++) {
            const std::string p = b + (h ? "hc_ffn_" : "hc_attn_");
            Y.hc[h].norm = wf(p + "norm.weight", F32, 4*F5_E);
            Y.hc[h].down = wq(p + "down.weight", 4*F5_E, 320);
            Y.hc[h].up   = wq(p + "up.weight", 320, 4*F5_E);
            Y.hc[h].inj  = wf(p + "inject.weight", F32, 16*F5_E);
            count({ { GGML_OP_RMS_NORM, 1 }, { GGML_OP_MUL, 1 }, { GGML_OP_MUL_MAT, 3 }, { GGML_OP_SCALE, 3 }, { SILU, 1 }, { SIGM, 1 }, { GGML_OP_DSV4_HC_PRE, 1 }, { GGML_OP_DSV4_HC_POST, 1 } });
        }
        if (attn) {
            nattn++;
            Y.kind |= F5_K_ATTN;
            Y.wq  = wq(b + "attn_q.weight", F5_E, 12288);
            Y.wk  = wq(b + "attn_k.weight", F5_E, 512);
            Y.wv  = wq(b + "attn_v.weight", F5_E, 512);
            Y.ik  = wf(b + "indexer.k_proj.weight", F16, F5_E*128);
            Y.iq  = wf(b + "indexer.q_proj.weight", F16, F5_E*512);
            Y.qn  = wf(b + "attn_q_norm.weight", F32, 256);
            Y.kn  = wf(b + "attn_k_norm.weight", F32, 256);
            Y.ikn = wf(b + "indexer.k_norm.weight", F32, 128);
            Y.iqn = wf(b + "indexer.q_norm.weight", F32, 128);
            Y.out = wq(b + "attn_output.weight", 6144, F5_E);
            count({ { GGML_OP_MUL_MAT, 6 }, { GGML_OP_SET_ROWS, 4 }, { GGML_OP_GET_ROWS, 2 }, { GGML_OP_CONT, 2 }, { GGML_OP_ADD, 3 }, { GGML_OP_SCALE, 1 }, { GGML_OP_RMS_NORM, 4 },
                { GGML_OP_MUL, 5 }, { GGML_OP_ROPE, 4 }, { GGML_OP_FILL, 2 }, { GGML_OP_LIGHTNING_INDEXER, 1 }, { GGML_OP_TOP_K, 1 }, { GGML_OP_TOP_K_MASK, 1 }, { GGML_OP_FLASH_ATTN_EXT, 1 }, { SIGM, 1 } });
        } else {
            Y.qkv   = wq(b + "attn_qkv.weight", F5_E, 10240);
            Y.z     = wq(b + "attn_gate.weight", F5_E, 6144);
            Y.alpha = wf(b + "ssm_alpha.weight", F32, F5_E*48);
            Y.beta  = wf(b + "ssm_beta.weight", F32, F5_E*48);
            Y.conv  = wf(b + "ssm_conv1d.weight", F32, 4*10240);
            Y.dt    = wf(b + "ssm_dt.bias", F32, 48);
            Y.a     = wf(b + "ssm_a", F32, 48);
            Y.onorm = wf(b + "ssm_norm.weight", F32, 128);
            Y.out   = wq(b + "ssm_out.weight", 6144, F5_E);
            count({ { GGML_OP_GET_ROWS, 2 }, { GGML_OP_MUL_MAT, 5 }, { GGML_OP_CONCAT, 1 }, { GGML_OP_CPY, 2 }, { GGML_OP_SSM_CONV, 1 }, { SILU, 1 }, { GGML_OP_RMS_NORM, 3 }, { GGML_OP_SCALE, 2 },
                { GGML_OP_ADD, 1 }, { Q4_U | GGML_UNARY_OP_SOFTPLUS, 1 }, { GGML_OP_MUL, 3 }, { SIGM, 2 }, { GGML_OP_GATED_DELTA_NET, 1 } });
        }
        Y.router = wf(b + "ffn_gate_inp.weight", F32, F5_E*512);
        Y.shgate = wf(b + "ffn_gate_inp_shexp.weight", F32, F5_E);
        Y.gsh    = wq(b + "ffn_gate_shexp.weight", F5_E, 640);
        Y.ush    = wq(b + "ffn_up_shexp.weight", F5_E, 640);
        Y.dsh    = wq(b + "ffn_down_shexp.weight", 640, F5_E);
        count({ { GGML_OP_MUL_MAT, 5 }, { GGML_OP_SOFT_MAX, 1 }, { GGML_OP_ARGSORT, 1 }, { GGML_OP_GET_ROWS, 1 }, { GGML_OP_SUM_ROWS, 1 }, { GGML_OP_CLAMP, 1 }, { GGML_OP_DIV, 1 }, { GGML_OP_MUL_MAT_ID, 3 },
            { GGML_OP_GLU, 2 }, { GGML_OP_MUL, 2 }, { GGML_OP_ADD, F5_USED }, { SIGM, 1 } });
        if (find(b + "ple_value.weight")) {
            need(!ple && (i > 0 || V.first), C.v[0], "n-gram layer");
            ple = true;
            Y.kind |= F5_K_PLE;
            P->ple.value = wq(b + "ple_value.weight", F5_E, F5_E);
            P->ple.key   = wq(b + "ple_key.weight", F5_E, 4*F5_E);
            P->ple.conv  = wf(b + "ple_conv1d.weight", F32, 16*F5_E);
            count({ { GGML_OP_GET_ROWS, 1 }, { GGML_OP_MUL_MAT, 3 }, { GGML_OP_REPEAT, 1 }, { GGML_OP_RMS_NORM, 3 }, { GGML_OP_MUL, 6 }, { GGML_OP_SUM_ROWS, 1 }, { GGML_OP_SCALE, 1 },
                { Q4_U | GGML_UNARY_OP_SGN, 1 }, { Q4_U | GGML_UNARY_OP_ABS, 1 }, { GGML_OP_CLAMP, 1 }, { GGML_OP_SQRT, 1 }, { SIGM, 1 }, { GGML_OP_CONCAT, 1 }, { GGML_OP_CPY, 1 }, { GGML_OP_IM2COL, 1 },
                { GGML_OP_CONT, 1 }, { SILU, 1 }, { GGML_OP_ADD, 2 } });
        }
    }
    if (!ok) {
        return nullptr;
    }
    const ggml_tensor * head = find("output.weight"), * last = C.v.back(), * post = nullptr;
    V.last = head != nullptr;
    if (V.first) {
        count({ { GGML_OP_REPEAT, 1 } });
        P->A.in   = need(C.v[0]->src[0]->type == F32 && ggml_nelements(C.v[0]->src[0]) == F5_E, C.v[0]->src[0], "embedding");
        P->A.embd = 1;
    } else {
        count({ { GGML_OP_RMS_NORM, -1 } });
    }
    if (V.last) {
        P->A.hd.norm = wf("output_hc_norm.weight", F32, 4*F5_E);
        P->A.hd.down = wq("output_hc_down.weight", 4*F5_E, 320);
        P->A.hd.up   = wq("output_hc_up.weight", 320, 4*F5_E);
        P->A.wout    = wq("output.weight", F5_E, head->ne[1]);
        P->A.vrows   = P->A.r1 = (int32_t) head->ne[1];
        P->A.y       = need(last->op == GGML_OP_MUL_MAT && last->src[0] == head && ggml_nrows(last) == 1 && head->ne[1] % 2 == 0, last, "logits");
        P->mem.push_back({ last, P->A.y, (size_t) P->A.vrows*4, F32, false });
        count({ { GGML_OP_RMS_NORM, 1 }, { GGML_OP_MUL, 2 }, { GGML_OP_MUL_MAT, 3 }, { GGML_OP_SCALE, 2 }, { SILU, 1 }, { SIGM, 1 }, { GGML_OP_CONT, 1 }, { GGML_OP_ADD, 3 } });
    } else {
        count({ { GGML_OP_RMS_NORM, 1 } }); // goes to the next split together with the residual
        need(last->op == GGML_OP_RMS_NORM, last, "end");
        V.out2 = (uint64_t) last->data;
    }

    // caches, inputs, constants
    float eps = 0.0f, eps2 = 0.0f, l2 = 0.0f;
    auto one = [&](float & a, float x, const ggml_tensor * t) {
        need(a == 0.0f || a == x, t, "another constant");
        a = x;
    };
    auto rope = [&](const ggml_tensor * r) {
        const int32_t * s = (const int32_t *) r->op_params + 11;
        need(ggml_get_op_params_i32(r, 1) == 64 && ggml_get_op_params_i32(r, 2) == GGML_ROPE_TYPE_IMROPE && vm_pf(r, 6) == 1.0f && vm_pf(r, 7) == 0.0f &&
             vm_pf(r, 8) == 1.0f && s[0] == 11 && s[1] == 11 && s[2] == 10 && s[3] == 0 && ggml_get_op_params_i32(r, 15) == 0 && r->src[2] == nullptr, r, "rope");
        P->I.theta = powf(vm_pf(r, 5), -2.0f/64);
    };
    auto lay = [&](int il, const ggml_tensor * t) -> f5_layer & {
        need(il >= i0 && il <= i1, t, "layer");
        return L[std::max(0, std::min(nl - 1, il - i0))];
    };
    int nslots = 0;
    for (const ggml_tensor * n : C.v) {
        have[op_of(n)]++;
        const ggml_tensor * a = n->src[0], * b = n->src[1];
        int il;
        switch (n->op) {
            case GGML_OP_RMS_NORM:
                one(n->ne[0] == 128 && n->ne[1] == 16 ? eps2 : eps, vm_pf(n, 0), n);
                break;
            case GGML_OP_SCALE:
                if (n->ne[0] == 128 && n->ne[1] == 16) {
                    one(l2, vm_pf(n, 0), n);
                } else if (n->ne[0] == 320 || n->ne[0] == 128 || n->ne[0] == F5_E) {
                    need(vm_pf(n, 0) == 0.25f, n, "scale");
                } else if (n->ne[0] == 4) {
                    need(vm_pf(n, 0) == (a->op == GGML_OP_UNARY ? 2.0f : 0.25f), n, "scale");
                } else {
                    need(n->ne[0] == 1 && fabsf(vm_pf(n, 0)*sqrtf(F5_E) - 1.0f) < 1e-6f, n, "scale");
                }
                need(vm_pf(n, 1) == 0.0f, n, "bias");
                break;
            case GGML_OP_GET_ROWS:
                if ((il = num(a, "cache_r_l")) >= 0) {
                    lay(il, n).rs = need(a->nb[1] == 30720*4 && ggml_nelements(n) == 30720, a, "state");
                    same(P->T.s_copy, b);
                    state(a);
                } else if ((il = num(a, "cache_s_l")) >= 0) {
                    lay(il, n).ss = need(a->nb[1] == 786432*4 && ggml_nelements(n) == 786432, a, "state");
                    same(P->T.s_copy, b);
                    state(a);
                } else if (num(a, "cache_ple_r_l") >= 0) {
                    P->ple.ps = need(a->nb[1] == 92160*4 && ggml_nelements(n) == 92160, a, "state");
                    same(P->T.s_copy, b);
                    state(a);
                } else if ((il = num(a, "cache_idx_k_l")) >= 0) {
                    need(a->nb[1] == 256 && a->type == F16 && ggml_nelements(b) == 4, n, "members");
                    same(P->T.nidx, b);
                } else if ((il = num(a, "cache_idx_aux_l")) >= 0) {
                    need(a->nb[1] == 256 && a->type == F16, n, "pools");
                    same(P->I.pcell, b);
                    P->I.npool = (int32_t) b->ne[0];
                } else if ((il = num(n, "ffn_moe_slots-")) >= 0) {
                    lay(il, n).tab = need(ggml_get_op_params_i32(n, 0) == GGML_CUDA_MOE_LOOKUP && a->ne[1] == 512 && ggml_nelements(n) == F5_USED, a, "slots");
                    nslots++;
                } else if (num(n, "ffn_moe_weights-") < 0) { // output selection, one row
                    need(ggml_nrows(n) == 1 || ggml_nelements(n) == 4*F5_E, n, "rows");
                    P->skip = (uint64_t) b->data;
                    nsel++;
                }
                break;
            case GGML_OP_CPY:
                if ((il = num(b, "cache_r_l")) >= 0) {
                    lay(il, n).rd = need(ggml_nelements(n) == 30720, n, "state");
                    P->mem.push_back({ n, (uint64_t) n->data, 30720*4, F32, true });
                } else if ((il = num(b, "cache_s_l")) >= 0) {
                    lay(il, n).sd = need(ggml_nelements(n) == 786432, n, "state");
                    P->mem.push_back({ n, (uint64_t) n->data, 786432*4, F32, true });
                } else {
                    P->ple.pd = need(num(b, "cache_ple_r_l") >= 0 && ggml_nelements(n) == 92160, n, "state");
                    P->mem.push_back({ n, (uint64_t) n->data, 92160*4, F32, true });
                }
                state(b);
                break;
            case GGML_OP_SET_ROWS: {
                bool rep = false;
                if ((il = num(n, "cache_k_l")) >= 0) {
                    lay(il, n).kc = (uint64_t) n->data;
                    same(P->T.cell, b);
                } else if ((il = num(n, "cache_v_l")) >= 0) {
                    lay(il, n).vc = (uint64_t) n->data;
                    same(P->T.vcell, b);
                } else if ((il = num(n, "cache_idx_k_l")) >= 0) {
                    lay(il, n).ic = (uint64_t) n->data;
                    same(P->T.icell, b);
                } else {
                    il = num(n, "cache_idx_aux_l");
                    lay(il, n).pk = (uint64_t) n->data;
                    same(P->T.nrep, b);
                    rep = true;
                }
                const size_t size = n->ne[0]*2;
                need(n->type == F16 && n->nb[1] == size && (n->ne[0] == 512 || n->ne[0] == 128), n, "cache");
                P->mem.push_back({ n, (uint64_t) n->data, size, F16, false, rep });
            } break;
            case GGML_OP_ROPE:
                rope(n);
                same(n->ne[0] == 128 && n->ne[1] == 1 ? P->T.npos : P->T.pos, b);
                break;
            case GGML_OP_LIGHTNING_INDEXER:
                same(P->T.vis, n->src[3]);
                break;
            case GGML_OP_TOP_K:
                P->I.ntop = (int32_t) n->ne[0];
                break;
            case GGML_OP_TOP_K_MASK:
                same(P->I.pidx, n->src[3]);
                same(P->T.tail, n->src[4]);
                need(n->src[3]->ne[0] == 4 && n->src[4]->ne[0] == 3, n, "cells");
                break;
            case GGML_OP_FLASH_ATTN_EXT:
                P->I.nkv = (int32_t) b->ne[1];
                need(b->ne[0] == 256 && b->ne[2] == 2 && b->nb[1] == 1024 && b->nb[2] == 512 && n->src[2]->nb[1] == 1024 && n->src[2]->nb[2] == 512 && a->ne[1] == 1 && a->ne[2] == 24 &&
                     vm_pf(n, 0) == 0.0625f && vm_pf(n, 1) == 0.0f, n, "attention");
                break;
            case GGML_OP_MUL_MAT_ID: {
                const ggml_type t = a->type;
                need(a->buffer && ggml_backend_buft_is_cuda_repack(a->buffer->buft), a, "experts");
                if ((il = num(n, "ffn_moe_gate-")) >= 0 || (il = num(n, "ffn_moe_up-")) >= 0) {
                    f5_layer & Y = lay(il, n);
                    (num(n, "ffn_moe_gate-") >= 0 ? Y.gex : Y.uex) = need((t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K) && a->ne[0] == F5_E && a->ne[1] == 640 && ggml_nelements(n) == 640*F5_USED, a, "experts");
                    Y.kind |= t == GGML_TYPE_Q5_K ? F5_K_Q5K : 0;
                } else {
                    f5_layer & Y = lay(num(n, "ffn_moe_down-"), n);
                    Y.dex   = need((t == GGML_TYPE_Q5_1 || t == GGML_TYPE_Q8_0) && a->ne[0] == 640 && a->ne[1] == F5_E, a, "experts");
                    Y.kind |= t == GGML_TYPE_Q8_0 ? F5_K_D8 : 0;
                }
            } break;
            case GGML_OP_DSV4_HC_PRE:
                need(vm_pf(n, 0) == 0.25f && n->ne[0] == F5_E, n, "mean");
                break;
            case GGML_OP_DSV4_HC_POST:
                if (post == nullptr && !V.first) {
                    const ggml_tensor * r = b->op == GGML_OP_GET_ROWS ? b->src[0] : b;
                    V.in = P->A.in = (uint64_t) r->data;
                }
                P->half.push_back(n);
                post = n;
                break;
            case GGML_OP_MUL:
                if (!V.first && V.in2 == 0 && b->op == GGML_OP_NONE && num(b, "blk.") == i0 && strstr(b->name, "hc_attn_norm")) {
                    V.in2 = (uint64_t) a->data;
                }
                if (b->op == GGML_OP_NONE && strstr(b->name, ".ple_")) {
                    (strstr(b->name, "query") ? P->ple.nq : strstr(b->name, "key") ? P->ple.nk : P->ple.nc) = need(b->type == F32 && ggml_nelements(b) == 4*F5_E, b, "norm");
                }
                break;
            case GGML_OP_MUL_MAT:
                if (ple && a->op == GGML_OP_NONE && strstr(a->name, "ple_value")) {
                    P->ple.emb = need(b->type == F32 && ggml_nelements(b) == F5_E, b, "n-gram embedding");
                }
                break;
            case GGML_OP_IM2COL:
                need(ggml_get_op_params_i32(n, 4) == 3, n, "dilation");
                break;
            default:
                break;
        }
    }
    count({ { GGML_OP_GET_ROWS, nslots + nsel } });
    need(nsel == 0 || nsel == 1 || nsel == 3, C.v[0], "output selection");
    for (const auto & x : want) {
        if (have[x.first] != x.second) {
            if (ok && vm_debug()) {
                fprintf(stderr, "gcn-vm5: device %d, layers %d..%d: %d x %s, expected %d\n", card, i0, i1, have[x.first],
                    x.first & Q4_U ? ggml_unary_op_name((ggml_unary_op) (x.first & 0xFFFF)) : ggml_op_name((ggml_op) x.first), x.second);
            }
            ok = false;
        }
    }
    for (const auto & x : have) {
        need(want.count(x.first) > 0, C.v[0], "another operation");
    }
    for (f5_layer & Y : L) {
        Y.eps    = eps;
        Y.eps_l2 = eps2;
        Y.l2     = l2;
        need(Y.gex && Y.uex && Y.dex, C.v[0], "experts");
        if (Y.kind & F5_K_ATTN) {
            need(Y.kc && Y.vc && Y.ic && Y.pk, C.v[0], "caches");
        } else {
            need(Y.rs && Y.rd && Y.ss && Y.sd, C.v[0], "states");
            const int cell = (int) ((Y.sd - Y.ss)/(786432*4));
            need(P->cell < 0 || P->cell == cell, C.v[0], "cells");
            P->cell = cell;
        }
    }
    if (ple) {
        need(P->ple.emb && P->ple.nk && P->ple.nq && P->ple.nc && P->ple.ps && P->ple.pd, C.v[0], "n-gram layer");
    }
    if (nattn > 0) {
        need(P->I.npool > 0 && P->I.npool <= Q4_NB*Q4_MAXP && P->I.ntop <= 512 && P->I.ntop <= P->I.npool && P->I.nkv > 0, C.v[0], "pools");
    }
    need((int) P->half.size() == 2*nl && (V.first || (V.in && V.in2)), C.v[0], "residual");
    if (!ok) {
        return nullptr;
    }
    (V.last ? P->A.out : V.out) = (uint64_t) post->data;
    P->il0  = i0;
    P->A.nl = nl;
    q4_init_card(card);
    static const bool addr = vm_env("GGML_CUDA_VM_DEBUG", 0) > 1;
    if (addr) { // to find the owner of a page fault
        auto words = [&](const char * what, int i, const void * p, size_t n) {
            fprintf(stderr, "addr %d %s %d:", card, what, i);
            for (size_t k = 0; k < n/8; k++) {
                fprintf(stderr, " %llx", ((const unsigned long long *) p)[k]);
            }
            fprintf(stderr, "\n");
        };
        for (int i = 0; i < nl; i++) {
            words("layer", i, &L[i], sizeof(f5_layer));
        }
        words("args", 0, &P->A, sizeof(P->A));
        words("token", 0, &P->T, sizeof(P->T));
        words("inputs", 0, &P->I, sizeof(P->I));
        words("ple", 0, &P->ple, sizeof(P->ple));
        fprintf(stderr, "addr %d exchange %p descriptors %p\n", card, (void *) g_q4.x[card], (void *) g_q4.d[card]);
    }
    return P;
}

// ---------------------------------------------------------------- experts of the host

static ggml_cuda_moe_iface g_moe = {};

void ggml_cuda_vm_moe_set(const ggml_cuda_moe_iface * iface) {
    std::lock_guard<std::recursive_mutex> lock(g_vm.mu);
    g_moe = iface ? *iface : ggml_cuda_moe_iface {};
}

bool ggml_cuda_vm_moe_lookup(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (dst->op != GGML_OP_GET_ROWS || ggml_get_op_params_i32(dst, 0) != GGML_CUDA_MOE_LOOKUP) {
        return false;
    }
    GGML_ASSERT(g_moe.lookup != nullptr);
    g_moe.lookup(g_moe.ctx, dst);
    ggml_cuda_set_device(ctx.device);
    return true;
}

static constexpr int    F5_LAYERS = 64;                 // of a launch
static constexpr size_t F5_LIST   = 512*8*Q4_MAXL;      // changes of the slots of a card
static constexpr size_t F5_FLIGHT = GGML_PAD(F5_LAYERS*F5_MH + VM_MAXC*F5_LIST, 4096);

// tok: that of the launch
// the launch with this number for the cards is not needed: the host drops it as well
static bool f5_stop(uint32_t run) {
    for (auto & r : f5_ring) {
        if (r.seq != 0 && r.run == run) {
            __atomic_store_n(&r.stop, r.seq, __ATOMIC_RELEASE);
            r.dirty = true;
            return true;
        }
    }
    return false;
}

// tokens of 8 bits: a stopped launch leaves some that later ones could take for theirs
static void f5_clear() {
    for (int c = 0; c < g_vm.ncards; c++) {
        if (g_q4.x[c]) {
            ggml_cuda_set_device(c);
            CUDA_CHECK(hipMemsetAsync((uint8_t *) g_q4.x[c] + Q4_X_SIZE, 0, F5_X_AC - Q4_X_SIZE, g_vm.card[c].stream));
        }
    }
}

static void f5_feed(const std::vector<q4_prog *> & P, std::vector<f5_args> & T, uint64_t launch, uint32_t tok) {
    static uint8_t * mem = nullptr;
    static uint32_t  seq = 0;
    if (mem == nullptr) {
        CUDA_CHECK(hipHostMalloc((void **) &mem, F5_FLIGHT*VM_FLIGHTS, hipHostMallocCoherent | hipHostMallocMapped));
        memset(mem, 0, F5_FLIGHT*VM_FLIGHTS);
    }
    seq += seq + 1 == 0 ? 2 : 1;
    uint8_t * h = mem + (launch % VM_FLIGHTS)*F5_FLIGHT, * list = h + F5_LAYERS*F5_MH;
    auto & ring = f5_ring[launch % VM_FLIGHTS];
    if (ring.dirty) {
        for (int i = 0; i < F5_LAYERS; i++) {
            memset(h + i*F5_MH, 0, F5_REQ);
        }
    }
    ring.seq   = seq;
    ring.run   = 0;
    ring.dirty = false;
    std::vector<ggml_cuda_moe_layer> L;
    int k = 0;
    for (size_t i = 0; i < P.size(); i++) {
        f5_args & A = T[i];
        A.mh   = (uint64_t) (h + k*F5_MH);
        A.mseq = seq;
        const void * tab = nullptr;
        for (size_t n = 0; n < P[i]->F.size(); n++, k++) {
            GGML_ASSERT(k < F5_LAYERS);
            if (P[i]->F[n].tab) {
                tab = (const void *) P[i]->F[n].tab;
                uint8_t * p = h + k*F5_MH;
                L.push_back({ tab, (uint32_t *) p, (float *) (p + F5_REQ + F5_RES_Y), (tok + (2*(uint32_t) n + 1)*Q4_OPS + 4) % 255u + 1u, seq, &ring.stop });
            }
        }
        if (tab) {
            GGML_ASSERT(g_moe.changes != nullptr);
            const void * base = nullptr;
            A.slot_new = (uint64_t) (list + i*F5_LIST);
            const uint32_t end = __atomic_load_n(g_vm.done + 16*P[i]->card, __ATOMIC_ACQUIRE);
            const int  running = (int) std::count_if(g_vm.run.begin(), g_vm.run.end(), [&](const vm_flight & F) { return (int32_t) (end - F.seq) < 0; });
            A.n_slot   = g_moe.changes(g_moe.ctx, tab, &base, (int32_t *) (list + i*F5_LIST), (int) (F5_LIST/8), (int64_t) launch, running);
            A.slot_tab = (uint64_t) base;
        }
    }
    static const bool addr = vm_env("GGML_CUDA_VM_DEBUG", 0) > 1;
    if (addr) {
        fprintf(stderr, "addr launch %llu: requests %p, first card: %d changes of %llx\n", (unsigned long long) launch, (void *) h, T[0].n_slot, (unsigned long long) T[0].slot_tab);
    }
    if (!L.empty()) {
        g_moe.launch(g_moe.ctx, L.data(), (int) L.size());
    }
}
