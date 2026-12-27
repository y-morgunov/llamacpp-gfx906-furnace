#pragma once

#include "common.h"
#include "gguf.h"
#include "../src/llama-ext.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <mutex>
#include <thread>

// Guesses the next tokens with the MTP head of the model (a file of its own), for llama_run_lookahead().
// The head reads the hidden state of a token together with the token after it. Its cache holds a window of the text
class common_lookahead_mtp {
public:
    bool init(const char * path, llama_context * tgt, int device) {
        ctx_tgt = tgt;
        gguf_init_params gp = { true, nullptr };
        gguf_context * g = gguf_init_from_file(path, gp);
        if (!g) {
            return false;
        }
        const int64_t k = gguf_find_key(g, "qwen4exp.mtp.output_ids"); // tokens of the rows of the output matrix
        if (k >= 0) {
            const int32_t * p = (const int32_t *) gguf_get_arr_data(g, k);
            ids.assign(p, p + gguf_get_arr_n(g, k));
        }
        gguf_free(g);

        std::vector<ggml_backend_dev_t> gpus;
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            if (ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                gpus.push_back(ggml_backend_dev_get(i));
            }
        }
        if (gpus.empty()) {
            return false;
        }
        ggml_backend_dev_t devs[2] = { gpus[device < 0 ? gpus.size() - 1 : std::min<size_t>(device, gpus.size() - 1)], nullptr };
        llama_model_params mp = llama_model_default_params();
        mp.devices      = devs;
        mp.n_gpu_layers = 999;
        mp.split_mode   = LLAMA_SPLIT_MODE_NONE;
        mp.load_mtp     = true;
        model.reset(llama_model_load_from_file(path, mp));
        if (!model) {
            return false;
        }
        llama_context_params cp = llama_context_default_params();
        cp.ctx_type        = LLAMA_CONTEXT_TYPE_MTP;
        cp.ctx_other       = tgt;
        cp.n_ctx           = n_cells;
        cp.n_batch         = n_window;
        cp.n_ubatch        = n_window;
        cp.n_seq_max       = 1;
        cp.n_threads       = 1;
        cp.n_threads_batch = 1;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        ctx.reset(llama_init_from_model(model.get(), cp));
        if (!ctx) {
            return false;
        }
        auto * reg = ggml_backend_dev_backend_reg(devs[0]);
        aside_fn = (decltype(aside_fn)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_aside");
        done_fn  = (decltype(done_fn))  ggml_backend_reg_get_proc_address(reg, "ggml_backend_token_done");
        n_embd  = llama_model_n_embd_out(model.get());
        n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        if (n_embd != llama_model_n_embd_out(llama_get_model(tgt)) || !llama_set_state_rows(tgt, n_window + 64)) {
            return false;
        }
        llama_set_embeddings_nextn(ctx.get(), true, true);
        batch = common_batch(ctx.get());
        th = std::thread([this] { run(); });
        return true;
    }
    ~common_lookahead_mtp() {
        if (th.joinable()) {
            {
                std::lock_guard<std::mutex> lock(mu);
                state = -1;
            }
            cv.notify_all();
            th.join();
        }
    }

    void reset() {
        collect(true);
        end = -1;
        chain.clear();
    }

    // the token at pos is known and under way, given: those after it that are as well
    void begin(llama_pos pos, llama_token last, const llama_tokens & given) {
        const bool here  = !chain.empty() && chain.front().pos == pos, right = here && chain.front().t == last;
        const int64_t now = ggml_time_us();
        if (known.pos + 1 == pos) {
            t_kind[kind] += now - t_begin;
            n_kind[kind]++;
        }
        t_begin = now;
        kind    = right ? 1 : here ? 2 : 0;
        if (here) {
            n_all[chain.front().depth]++;
            n_right[chain.front().depth] += right;
        }
        if (right) {
            chain.erase(chain.begin());
        } else {
            stale = busy;
            chain.clear();
        }
        known     = { pos, last, 0 };
        in_flight = given;
        low       = low && !chain.empty();
    }
    enum status { NOTHING, WAIT, GUESS };
    // the next guess, next: all of them. The head works on its own thread and gets its turn on the card after the tokens launched before
    status advance(llama_tokens & next, size_t n_max) {
        if (busy) {
            if (!ready.load(std::memory_order_acquire)) {
                return WAIT;
            }
            if (collect(false)) {
                next.clear();
                for (const link & g : chain) {
                    next.push_back(g.t);
                }
                return GUESS;
            }
        }
        if (low || chain.size() >= n_max) {
            return NOTHING;
        }
        const link from = chain.empty() ? known : chain.back();
        job.keep  = -1;
        job.clear = false;
        job.toks.clear();
        job.fresh = chain.empty();
        if (chain.empty()) {
            if (!feed(known.pos) || !llama_get_state_row(ctx_tgt, known.pos - 1, nullptr, job_h())) {
                return NOTHING;
            }
        } else if (end != from.pos) {
            chain.clear();
            low = true;
            return NOTHING;
        }
        job.pos   = from.pos;
        job.token = from.t;
        job.depth = chain.empty() ? 0 : std::min(from.depth + 1, n_all.size() - 1);
        end       = from.pos + 1;
        busy      = true;
        stale     = false;
        ready.store(false, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lock(mu);
            state = 1;
            posted.store(true, std::memory_order_release);
        }
        cv.notify_all();
        return WAIT;
    }
    // the token that everybody waits for has come
    bool token_done() const { return done_fn == nullptr || done_fn(); }
    size_t size() const { return chain.size(); }

    std::string stats() const {
        std::string s;
        for (size_t i = 0; i < n_all.size() && n_all[i] > 0; i++) {
            s += string_format(" %d/%d", (int) n_right[i], (int) n_all[i]);
        }
        for (int i = 0; i < 3; i++) {
            s += string_format(", %s %d x %.2f ms", i == 0 ? "no guess" : i == 1 ? "right" : "wrong", (int) n_kind[i], 1e-3*t_kind[i]/std::max<int64_t>(1, n_kind[i]));
        }
        return string_format("right%s, %.2f ms per step", s.c_str(), 1e-3*t_step.load()/std::max<int64_t>(1, n_step.load()));
    }
    void reset_stats() { t_kind = n_kind = {}; n_all = n_right = {}; t_step = n_step = 0; }

private:
    static constexpr int n_window = 256, n_cells = 8192;
    static float env(const char * name, float x) { const char * v = getenv(name); return v ? (float) atof(v) : x; }
    const float p_min    = env("LLAMA_MTP_P", 0.25f);         // a wrong guess delays the right token
    const float p_change = env("LLAMA_MTP_P_CHANGE", 0.7f);  // from here on it replaces another guess in flight

    // the tokens in flight go on while the head runs
    void (*aside_fn)(bool on) = nullptr;
    struct aside {
        void (*fn)(bool on);
        explicit aside(void (*f)(bool)) : fn(f) { if (fn) { fn(true); } }
        ~aside() { if (fn) { fn(false); } }
    };

    llama_model_ptr   model;
    llama_context_ptr ctx;
    llama_context *   ctx_tgt = nullptr;
    common_batch      batch;
    std::vector<int32_t> ids;
    std::vector<float>   h;       // state behind the last step
    int32_t   n_embd = 0, n_vocab = 0;
    llama_pos beg = 0, end = -1;  // positions in the cache, -1: nothing
    struct link { llama_pos pos; llama_token t; size_t depth; };
    std::vector<link> chain;      // guesses, h belongs to the last one
    link known = {};
    llama_tokens in_flight;
    bool low = false;             // the next guess is too uncertain

    // a step for the thread: the cache loses the positions from keep on (-1: none), gets the tokens and rows, then the token itself
    struct {
        llama_pos    keep, pos, from;
        bool         clear, fresh;
        llama_tokens toks;
        std::vector<float> rows;  // of the tokens, behind them the one of the step
        llama_token  token, t;
        float        p;
        bool         ok;
        size_t       depth;
    } job = {};
    bool busy = false, stale = false; // under way, for a chain that is gone
    std::thread th;
    std::mutex  mu;
    std::condition_variable cv;
    int state = 0;                // -1: end
    std::atomic<bool> posted{false}, ready{false};
    bool (*done_fn)() = nullptr;
    int kind = 0;

    float * job_h() {
        job.rows.resize((job.toks.size() + 1)*n_embd);
        return job.rows.data() + job.toks.size()*n_embd;
    }
    // the result of the step; true: a guess more
    bool collect(bool wait) {
        if (!busy) {
            return false;
        }
        while (!ready.load(std::memory_order_acquire)) {
            GGML_ASSERT(wait);
            std::this_thread::yield();
        }
        busy = false;
        if (!job.ok) {
            end = -1;
            chain.clear();
            low = true;
            return false;
        }
        if (stale || wait) {
            return false;
        }
        const size_t i = chain.size();
        llama_token  t = job.t;
        const llama_pos at = job.pos - known.pos; // tokens in flight are counted from the known one
        if (at >= 0 && (size_t) at < in_flight.size() && (in_flight[at] == t || job.p < p_change)) {
            t = in_flight[at];
        } else if (job.p < p_min) {
            low = i > 0 || job.pos == known.pos;
            return false;
        }
        chain.push_back({ job.pos + 1, t, job.depth });
        return true;
    }
    void run() {
        const aside here(aside_fn);
        for (;;) {
            int64_t t0 = ggml_time_us();
            for (int spin = 0; !posted.load(std::memory_order_acquire); spin++) {
                if (spin % 1024 == 1023 && ggml_time_us() - t0 > 30000) {
                    std::unique_lock<std::mutex> lock(mu);
                    cv.wait(lock, [&] { return posted.load() || state < 0; });
                    if (state < 0) {
                        return;
                    }
                }
#if defined(__x86_64__)
                __builtin_ia32_pause();
#endif
            }
            posted.store(false, std::memory_order_relaxed);
            t0 = ggml_time_us();
            job.ok = work();
            t_step += ggml_time_us() - t0;
            n_step++;
            ready.store(true, std::memory_order_release);
        }
    }
    std::array<int64_t, 8> n_all = {}, n_right = {};
    std::array<int64_t, 3> t_kind = {}, n_kind = {}; // from a token to the next one: it had no guess, a right one, a wrong one
    int64_t t_begin = 0;
    std::atomic<int64_t> t_step{0}, n_step{0};

    // the job gets the tokens in front of pos that the cache lacks
    bool feed(llama_pos pos) {
        if (end >= 0 && end >= pos) {
            job.keep = pos;
            end = pos;
        }
        if (end >= 0 && (pos - end > n_window/2 || pos - beg + 8 > n_cells)) {
            end = -1;
        }
        llama_pos p = pos;
        while (p > std::max(1, std::max(end, pos - n_window)) && llama_get_state_row(ctx_tgt, p - 2, nullptr, nullptr)) {
            llama_token t = -1;
            if (!llama_get_state_row(ctx_tgt, p - 1, &t, nullptr) || t < 0) {
                break;
            }
            p--;
        }
        if (end >= 0 && p > end) {
            end = -1; // a gap
        }
        if (end < 0) {
            job.clear = true;
            p   = std::min(pos, (p + 3) & ~3); // whole pools
            beg = p;
        }
        end = pos;
        job.from = p;
        job.rows.resize((size_t) (pos - p + 1)*n_embd);
        for (llama_pos q = p; q < pos; q++) {
            llama_token t = -1;
            llama_get_state_row(ctx_tgt, q, &t, nullptr);
            llama_get_state_row(ctx_tgt, q - 1, nullptr, job.rows.data() + (size_t) (q - p)*n_embd);
            job.toks.push_back(t);
        }
        return true;
    }

    // on the thread of the head: the guess for the token after job.token, and its state
    bool work() {
        auto * mem = llama_get_memory(ctx.get());
        if (job.clear) {
            llama_memory_clear(mem, true);
        } else if (job.keep >= 0) {
            llama_memory_seq_rm(mem, 0, job.keep, -1);
        }
        const size_t n = job.toks.size();
        if (n > 0) {
            batch.clear();
            for (size_t i = 0; i < n; i++) {
                batch.set_embd_state(batch.add(job.toks[i], job.from + (llama_pos) i, 0, false), { job.rows.data() + i*n_embd, 1, (size_t) n_embd });
            }
            if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                return false;
            }
        }
        if (job.fresh) {
            h.assign(job.rows.begin() + n*n_embd, job.rows.begin() + (n + 1)*n_embd);
        }
        batch.clear();
        batch.set_embd_state(batch.add(job.token, job.pos, 0, true), { h.data(), 1, (size_t) n_embd });
        if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            return false;
        }
        const float * y = llama_get_logits_ith(ctx.get(), 0);
        const float * s = llama_get_embeddings_nextn_ith(ctx.get(), 0);
        if (!y || !s) {
            return false;
        }
        memcpy(h.data(), s, n_embd*sizeof(float));
        const int nv = ids.empty() ? n_vocab : (int) ids.size();
        int best = 0;
        for (int i = 1; i < nv; i++) {
            best = y[i] > y[best] ? i : best;
        }
        double sum = 0.0;
        for (int i = 0; i < nv; i++) {
            const float d = y[i] - y[best];
            sum += d > -10.0f ? std::exp(d) : 0.0f;
        }
        job.t = ids.empty() ? best : ids[best];
        job.p = (float) (1.0/sum);
        return true;
    }
};
