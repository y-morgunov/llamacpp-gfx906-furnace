// Serves rows of a table in a file: a client sends numbers of rows and gets the rows back in the same order.
// rows-server <file> <port> [address to listen on]
// Greeting of a client: "ROWS", u32 size of a row, u64 start of the table, u64 number of rows; answer u32 1.
// Request: u32 n, n numbers i32; answer n rows. Requests may be sent before the answers arrive.
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

static constexpr uint32_t MAX_ROWS = 1u << 16; // in a request
static constexpr uint32_t PART     = 8;        // rows in one job
static constexpr int      WORKERS  = 128;      // reads of the file at a time

static int      g_fd;
static uint64_t g_size;

struct answer {
    std::vector<int32_t> rows;
    std::vector<char>    data;
    std::atomic<uint32_t> left{0};
    std::atomic<bool>     bad{false};
};

struct client {
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::shared_ptr<answer>> q; // in the order of the requests
    bool stop = false;
};

struct part {
    std::shared_ptr<answer> a;
    uint32_t from, n, row;
    uint64_t offs;
    std::shared_ptr<client> c;
};

static std::mutex              g_m;
static std::condition_variable g_cv;
static std::deque<part>        g_q;

static void worker() {
    for (;;) {
        part p;
        {
            std::unique_lock<std::mutex> l(g_m);
            g_cv.wait(l, [] { return !g_q.empty(); });
            p = std::move(g_q.front());
            g_q.pop_front();
        }
        for (uint32_t i = p.from; i < p.from + p.n; i++) {
            if (pread(g_fd, p.a->data.data() + (size_t) i*p.row, p.row, p.offs + (uint64_t) p.a->rows[i]*p.row) != (ssize_t) p.row) {
                p.a->bad = true;
            }
        }
        if (p.a->left.fetch_sub(1) == 1) {
            std::lock_guard<std::mutex> l(p.c->m);
            p.c->cv.notify_one();
        }
    }
}

static bool rd(int s, void * p, size_t n) {
    return n == 0 || recv(s, p, n, MSG_WAITALL) == (ssize_t) n;
}
static bool wr(int s, const void * p, size_t n) {
    for (const char * c = (const char *) p; n > 0;) {
        const ssize_t k = send(s, c, n, MSG_NOSIGNAL);
        if (k <= 0) {
            return false;
        }
        c += k;
        n -= k;
    }
    return true;
}

static void serve(int s) {
    const int one = 1;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    setsockopt(s, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
    struct __attribute__((packed)) { char magic[4]; uint32_t row; uint64_t offs, n; } h;
    if (!rd(s, &h, sizeof(h)) || memcmp(h.magic, "ROWS", 4) != 0 || h.row == 0 || h.row > 65536 || h.offs > g_size || h.n > (g_size - h.offs)/h.row) {
        close(s);
        return;
    }
    const uint32_t ok = 1;
    wr(s, &ok, 4);
    const auto own = std::make_shared<client>(); // the workers hold it until they are done
    client & c = *own;
    std::thread out([&] {
        for (;;) {
            std::shared_ptr<answer> a;
            {
                std::unique_lock<std::mutex> l(c.m);
                c.cv.wait(l, [&] { return c.q.empty() ? c.stop : c.q.front()->left == 0; });
                if (c.q.empty()) {
                    return;
                }
                a = c.q.front();
                c.q.pop_front();
            }
            if (a->bad || !wr(s, a->data.data(), a->data.size())) {
                shutdown(s, SHUT_RDWR);
            }
        }
    });
    for (uint32_t n; rd(s, &n, 4) && n > 0 && n <= MAX_ROWS;) {
        auto a = std::make_shared<answer>();
        a->rows.resize(n);
        if (!rd(s, a->rows.data(), n*4) || std::any_of(a->rows.begin(), a->rows.end(), [&](int32_t r) { return r < 0 || (uint64_t) r >= h.n; })) {
            break;
        }
        a->data.resize((size_t) n*h.row);
        a->left = (n + PART - 1)/PART;
        {
            std::lock_guard<std::mutex> l(c.m);
            c.q.push_back(a);
        }
        {
            std::lock_guard<std::mutex> l(g_m);
            for (uint32_t i = 0; i < n; i += PART) {
                g_q.push_back({ a, i, std::min(PART, n - i), h.row, h.offs, own });
            }
        }
        if (n <= PART) {
            g_cv.notify_one();
        } else {
            g_cv.notify_all();
        }
    }
    shutdown(s, SHUT_RDWR);
    {
        std::lock_guard<std::mutex> l(c.m);
        c.stop = true;
    }
    c.cv.notify_one();
    out.join();
    close(s);
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "rows-server <file> <port> [address to listen on]\n");
        return 2;
    }
    signal(SIGPIPE, SIG_IGN);
    g_fd = open(argv[1], O_RDONLY | O_CLOEXEC);
    struct stat st;
    if (g_fd < 0 || fstat(g_fd, &st) != 0) {
        perror(argv[1]);
        return 1;
    }
    g_size = st.st_size;
    posix_fadvise(g_fd, 0, 0, POSIX_FADV_RANDOM);
    const int l = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0), one = 1;
    setsockopt(l, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in a = {};
    a.sin_family = AF_INET;
    a.sin_port   = htons(atoi(argv[2]));
    if (inet_pton(AF_INET, argc > 3 ? argv[3] : "127.0.0.1", &a.sin_addr) != 1 || bind(l, (sockaddr *) &a, sizeof(a)) != 0 || listen(l, 16) != 0) {
        perror("bind");
        return 1;
    }
    for (int i = 0; i < WORKERS; i++) {
        std::thread(worker).detach();
    }
    printf("%s: %llu bytes, port %s\n", argv[1], (unsigned long long) g_size, argv[2]);
    fflush(stdout);
    for (;;) {
        const int s = accept4(l, nullptr, nullptr, SOCK_CLOEXEC);
        if (s >= 0) {
            std::thread(serve, s).detach();
        }
    }
}
