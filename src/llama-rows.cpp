#include "llama-rows.h"

#include "llama-impl.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

static constexpr size_t ROWS_PAGE = 4096;

static int64_t rows_env(const char * name, int64_t def) {
    const char * s = getenv(name);
    return s ? atoll(s) : def;
}

// submission and completion queues of the kernel
struct rows_ring {
    int fd = -1;
    unsigned * sq_tail, * sq_mask, * sq_array, * cq_head, * cq_tail, * cq_mask;
    io_uring_sqe * sqes;
    io_uring_cqe * cqes;
    void * sq_mem = MAP_FAILED, * cq_mem = MAP_FAILED, * sqe_mem = MAP_FAILED;
    size_t sq_size = 0, cq_size = 0, sqe_size = 0;

    explicit rows_ring(unsigned n) {
        io_uring_params p = {};
        fd = (int) syscall(__NR_io_uring_setup, n, &p);
        if (fd < 0) {
            throw std::runtime_error(std::string("io_uring_setup: ") + strerror(errno));
        }
        sq_size  = p.sq_off.array + p.sq_entries*sizeof(unsigned);
        cq_size  = p.cq_off.cqes + p.cq_entries*sizeof(io_uring_cqe);
        sqe_size = p.sq_entries*sizeof(io_uring_sqe);
        sq_mem  = mmap(nullptr, sq_size,  PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
        cq_mem  = mmap(nullptr, cq_size,  PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
        sqe_mem = mmap(nullptr, sqe_size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
        if (sq_mem == MAP_FAILED || cq_mem == MAP_FAILED || sqe_mem == MAP_FAILED) {
            unmap();
            throw std::runtime_error("io_uring: mmap failed");
        }
        char * s = (char *) sq_mem, * c = (char *) cq_mem;
        sq_tail  = (unsigned *) (s + p.sq_off.tail);
        sq_mask  = (unsigned *) (s + p.sq_off.ring_mask);
        sq_array = (unsigned *) (s + p.sq_off.array);
        cq_head  = (unsigned *) (c + p.cq_off.head);
        cq_tail  = (unsigned *) (c + p.cq_off.tail);
        cq_mask  = (unsigned *) (c + p.cq_off.ring_mask);
        cqes     = (io_uring_cqe *) (c + p.cq_off.cqes);
        sqes     = (io_uring_sqe *) sqe_mem;
    }

    ~rows_ring() {
        unmap();
    }

    void unmap() {
        if (sq_mem  != MAP_FAILED) { munmap(sq_mem,  sq_size);  }
        if (cq_mem  != MAP_FAILED) { munmap(cq_mem,  cq_size);  }
        if (sqe_mem != MAP_FAILED) { munmap(sqe_mem, sqe_size); }
        if (fd >= 0) { close(fd); }
        fd = -1;
    }

    void read(int file, void * buf, unsigned len, uint64_t off, uint64_t tag) {
        const unsigned tail = *sq_tail, i = tail & *sq_mask;
        io_uring_sqe & e = sqes[i];
        memset(&e, 0, sizeof(e));
        e.opcode    = IORING_OP_READ;
        e.fd        = file;
        e.addr      = (uint64_t) (uintptr_t) buf;
        e.len       = len;
        e.off       = off;
        e.user_data = tag;
        sq_array[i] = i;
        __atomic_store_n(sq_tail, tail + 1, __ATOMIC_RELEASE);
    }

    int enter(unsigned n_submit, unsigned n_wait) {
        return (int) syscall(__NR_io_uring_enter, fd, n_submit, n_wait, n_wait ? IORING_ENTER_GETEVENTS : 0, nullptr, 0);
    }
};

struct llama_rows::impl {
    enum : uint8_t { EMPTY, READING, READY };

    int            fd = -1;
    size_t         offs;
    ggml_type      type;
    int64_t        n_embd, n_rows;
    size_t         row; // bytes
    size_t         n_slots;
    int            depth;

    uint8_t *      mem = nullptr;
    std::vector<int32_t>  key;   // row in a slot
    std::vector<uint8_t>  ref;   // asked for since the hand has passed
    std::vector<uint32_t> epoch; // the last get() that needs it
    std::unique_ptr<std::atomic<uint8_t>[]> state;
    std::vector<int32_t>  tab;   // hash table: slot or -1
    size_t         mask;
    size_t         hand = 0;
    uint32_t       now  = 1;
    stats          st;

    std::mutex              mtx;
    std::condition_variable cv_todo, cv_done;
    std::vector<int32_t>    todo;    // slots to read, the first todo_at are taken
    size_t                  todo_at = 0;
    bool                    stop    = false;
    std::atomic<bool>       waiting{false};
    std::atomic<bool>       failed{false};
    std::unique_ptr<rows_ring> ring;
    std::thread             thread;

    impl(int fd_any, size_t offs, ggml_type type, int64_t n_embd, int64_t n_rows) : offs(offs), type(type), n_embd(n_embd), n_rows(n_rows), row(ggml_row_size(type, n_embd)) {
        GGML_ASSERT(row <= ROWS_PAGE && n_rows <= INT32_MAX);
        const std::string path = "/proc/self/fd/" + std::to_string(fd_any);
        fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        const bool direct = fd >= 0;
        if (!direct) { // tmpfs has no direct reads
            fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        }
        if (fd < 0) {
            throw std::runtime_error(std::string("cannot open the table of rows: ") + strerror(errno));
        }
        n_slots = std::max<size_t>((size_t) rows_env("LLAMA_ROWS_MIB", 1024)*1024*1024/row, 1 << 16);
        n_slots = std::min<size_t>(n_slots, std::max<int64_t>(n_rows, 1 << 16));
        depth   = (int) std::min<int64_t>(4096, std::max<int64_t>(1, rows_env("LLAMA_ROWS_DEPTH", 256)));
        void * p = mmap(nullptr, n_slots*row, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED) {
            close(fd);
            throw std::runtime_error("no memory for rows");
        }
        mem = (uint8_t *) p;
        key.assign(n_slots, -1);
        ref.assign(n_slots, 0);
        epoch.assign(n_slots, 0);
        state.reset(new std::atomic<uint8_t>[n_slots]);
        for (size_t i = 0; i < n_slots; ++i) {
            state[i].store(EMPTY, std::memory_order_relaxed);
        }
        size_t n = 1;
        while (n < n_slots*2) {
            n *= 2;
        }
        tab.assign(n, -1);
        mask = n - 1;
        try {
            ring = std::make_unique<rows_ring>(depth);
        } catch (...) {
            munmap(mem, n_slots*row);
            close(fd);
            throw;
        }
        thread = std::thread([this]() { serve(); });
        LLAMA_LOG_INFO("%s: %.1f GiB in the file, %zu rows of %zu bytes in memory, %d reads at once%s\n", __func__,
            (double) n_rows*row/1024/1024/1024, n_slots, row, depth, direct ? "" : ", through the page cache");
    }

    ~impl() {
        {
            std::lock_guard<std::mutex> lock(mtx);
            stop = true;
        }
        cv_todo.notify_one();
        thread.join();
        munmap(mem, n_slots*row);
        close(fd);
    }

    size_t home(int32_t r) const {
        return (size_t) ((uint32_t) r*2654435769u >> 7)*31 & mask;
    }

    int32_t find(int32_t r) const {
        for (size_t i = home(r);; i = (i + 1) & mask) {
            if (tab[i] < 0 || key[tab[i]] == r) {
                return tab[i];
            }
        }
    }

    void insert(int32_t r, int32_t slot) {
        size_t i = home(r);
        while (tab[i] >= 0) {
            i = (i + 1) & mask;
        }
        tab[i] = slot;
    }

    void remove(int32_t r) {
        size_t i = home(r);
        while (key[tab[i]] != r) {
            i = (i + 1) & mask;
        }
        for (size_t j = i;;) { // close the gap
            j = (j + 1) & mask;
            if (tab[j] < 0) {
                break;
            }
            const size_t h = home(key[tab[j]]);
            if (((j - h) & mask) >= ((j - i) & mask)) {
                tab[i] = tab[j];
                i = j;
            }
        }
        tab[i] = -1;
    }

    // a slot whose row is not needed now; -1: none
    int32_t take() {
        for (size_t n = 0; n < n_slots*2 + 1; ++n) {
            const size_t i = hand;
            hand = hand + 1 == n_slots ? 0 : hand + 1;
            if (epoch[i] == now || state[i].load(std::memory_order_acquire) == READING) {
                continue;
            }
            if (ref[i]) {
                ref[i] = 0;
                continue;
            }
            if (key[i] >= 0) {
                remove(key[i]);
            }
            return (int32_t) i;
        }
        return -1;
    }

    // queue the reads of the rows that are not here
    void want(const int32_t * rows, size_t n, bool need) {
        std::vector<int32_t> v;
        for (size_t i = 0; i < n; ++i) {
            GGML_ASSERT(rows[i] >= 0 && rows[i] < n_rows);
            int32_t s = find(rows[i]);
            if (s < 0) {
                s = take();
                if (s < 0) {
                    GGML_ASSERT(!need && "LLAMA_ROWS_MIB is too small for a batch");
                    break;
                }
                key[s] = rows[i];
                state[s].store(READING, std::memory_order_relaxed);
                insert(rows[i], s);
                v.push_back(s);
            } else if (need) {
                ref[s] = 1;
            }
            if (need) {
                epoch[s] = now;
            }
        }
        if (v.empty()) {
            return;
        }
        st.n_read += v.size();
        std::sort(v.begin(), v.end(), [&](int32_t a, int32_t b) { return key[a] < key[b]; }); // short seeks
        {
            std::lock_guard<std::mutex> lock(mtx);
            if (need) { // before the reads that are only a guess
                todo.erase(todo.begin(), todo.begin() + todo_at);
                todo_at = 0;
                todo.insert(todo.begin(), v.begin(), v.end());
            } else {
                todo.insert(todo.end(), v.begin(), v.end());
            }
        }
        cv_todo.notify_one();
    }

    bool ready(const std::vector<int32_t> & slots, size_t & at) const {
        while (at < slots.size() && state[slots[at]].load(std::memory_order_acquire) == READY) {
            at++;
        }
        return at == slots.size();
    }

    void get(const int32_t * rows, size_t n, float * out, bool raw = false) {
        now++;
        st.n_get += n;
        want(rows, n, true);
        std::vector<int32_t> slots(n);
        for (size_t i = 0; i < n; ++i) {
            slots[i] = find(rows[i]);
        }
        const int64_t t0 = ggml_time_us();
        size_t at = 0;
        while (!ready(slots, at)) {
            if (failed) {
                GGML_ABORT("reading the table of rows failed");
            }
            if (ggml_time_us() - t0 < 500) {
                std::this_thread::yield();
                continue;
            }
            std::unique_lock<std::mutex> lock(mtx);
            waiting = true;
            cv_done.wait_for(lock, std::chrono::milliseconds(20), [&]() { return failed || ready(slots, at); });
            waiting = false;
        }
        st.t_wait += ggml_time_us() - t0;
        const auto to_float = raw ? nullptr : ggml_get_type_traits(type)->to_float;
        const auto convert = [&](size_t a, size_t b) {
            for (size_t i = a; i < b; ++i) {
                const uint8_t * p = mem + slots[i]*row;
                if (to_float) {
                    to_float(p, out + i*n_embd, n_embd);
                } else {
                    memcpy((uint8_t *) out + i*row, p, row);
                }
            }
        };
        const size_t nt = std::min<size_t>(16, n/2048);
        if (nt < 2) {
            convert(0, n);
            return;
        }
        std::vector<std::thread> v;
        for (size_t t = 0; t < nt; ++t) {
            v.emplace_back(convert, n*t/nt, n*(t + 1)/nt);
        }
        for (auto & t : v) {
            t.join();
        }
    }

    void serve() {
        const size_t each = ROWS_PAGE*2; // a row may cross the border of two pages
        void * b = nullptr;
        if (posix_memalign(&b, ROWS_PAGE, each*depth)) {
            failed = true;
            return;
        }
        uint8_t * bufs = (uint8_t *) b;
        std::vector<int32_t> slot(depth), idle(depth), next;
        for (int i = 0; i < depth; ++i) {
            idle[i] = i;
        }
        unsigned n_new = 0; // prepared, not submitted
        while (true) {
            {
                std::unique_lock<std::mutex> lock(mtx);
                if ((int) idle.size() == depth) {
                    cv_todo.wait(lock, [&]() { return stop || todo_at < todo.size(); });
                }
                if (stop) {
                    todo.clear();
                    todo_at = 0;
                    if ((int) idle.size() == depth) {
                        break;
                    }
                }
                next.clear();
                while (next.size() < idle.size() && todo_at < todo.size()) {
                    next.push_back(todo[todo_at++]);
                }
                if (todo_at == todo.size()) {
                    todo.clear();
                    todo_at = 0;
                }
            }
            for (int32_t s : next) {
                const int i = idle.back();
                idle.pop_back();
                slot[i] = s;
                const size_t o = offs + (size_t) key[s]*row, page = o/ROWS_PAGE*ROWS_PAGE;
                ring->read(fd, bufs + i*each, o + row - page > ROWS_PAGE ? each : ROWS_PAGE, page, i);
                n_new++;
            }
            const int r = ring->enter(n_new, 1);
            if (r < 0) {
                if (errno == EINTR || errno == EAGAIN || errno == EBUSY) {
                    continue;
                }
                LLAMA_LOG_ERROR("%s: io_uring_enter: %s\n", __func__, strerror(errno));
                failed = true;
                break;
            }
            n_new -= r;
            unsigned head = *ring->cq_head;
            const unsigned tail = __atomic_load_n(ring->cq_tail, __ATOMIC_ACQUIRE);
            for (; head != tail; ++head) {
                const io_uring_cqe & c = ring->cqes[head & *ring->cq_mask];
                const int    i = (int) c.user_data;
                const int32_t s = slot[i];
                const size_t o = offs + (size_t) key[s]*row, page = o/ROWS_PAGE*ROWS_PAGE;
                if (c.res < (int64_t) (o + row - page)) {
                    const ssize_t got = pread(fd, bufs + i*each, each, page); // once more; the last page of the file is short
                    if (got < (ssize_t) (o + row - page)) {
                        LLAMA_LOG_ERROR("%s: row %d: read %d, then %zd\n", __func__, key[s], c.res, got);
                        failed = true;
                    }
                }
                memcpy(mem + (size_t) s*row, bufs + i*each + (o - page), row);
                state[s].store(READY, std::memory_order_release);
                idle.push_back(i);
            }
            __atomic_store_n(ring->cq_head, head, __ATOMIC_RELEASE);
            if (waiting) {
                std::lock_guard<std::mutex> lock(mtx);
                cv_done.notify_all();
            }
        }
        free(b);
    }
};
#else
struct llama_rows::impl {
    size_t n_slots = 0;
    stats  st;
    impl(int, size_t, ggml_type, int64_t, int64_t) { throw std::runtime_error("reading rows from a file needs Linux"); }
    void want(const int32_t *, size_t, bool) {}
    void get(const int32_t *, size_t, float *, bool = false) {}
};
#endif

llama_rows::llama_rows(int fd, size_t offs, ggml_type type, int64_t n_embd, int64_t n_rows) : pimpl(new impl(fd, offs, type, n_embd, n_rows)) {}

llama_rows::~llama_rows() = default;

void llama_rows::ahead(const int32_t * rows, size_t n) {
    pimpl->want(rows, n, false);
}

void llama_rows::get(const int32_t * rows, size_t n, float * out) {
    pimpl->get(rows, n, out);
}

void llama_rows::get_raw(const int32_t * rows, size_t n, void * out) {
    pimpl->get(rows, n, (float *) out, true);
}

size_t llama_rows::capacity() const {
    return pimpl->n_slots;
}

llama_rows::stats llama_rows::get_stats() const {
    return pimpl->st;
}
