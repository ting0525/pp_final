// SGM (census 9x7 + 8-path aggregation + WTA + left-right check), CPU reference and GPU versions.
// usage: sgm <datadir> <version> [reps=20] [--dump outdir | --dumpS file] [--block N] [--lanes G] [--noref]   |   sgm selftest
//   version: cpu | W0 | W1 | W2 | W3 | W3s | W4 ...   (see table in cfg_of)
// Rules (shared with the team guide, section 15): layout [y][x][d]; census 9x7, bit = neighbour < centre,
// rows top->bottom, columns left->right, centre skipped, first visited = highest bit; border (3 rows, 4 cols)
// census = 0; cost = popcount(cl[x] ^ cr[x-d]) if x >= d else 62; P1 = 10, P2 = 120; path start L = C;
// ties -> smaller d; left-right check keeps d if |r[x-d] - d| <= 1 else -1.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cerrno>
#include <csignal>
#include <dirent.h>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(2); } } while (0)

typedef uint8_t u8; typedef uint16_t u16; typedef uint32_t u32; typedef uint64_t u64;
static const int P1 = 10, P2 = 120;
static const int DX[8] = {1, -1, 0, 0, 1, -1, 1, -1};   // travel direction; previous cell is (x-dx, y-dy)
static const int DY[8] = {0, 0, 1, -1, 1, 1, -1, -1};
static const char *DNAME[8] = {"right", "left", "down", "up", "downright", "downleft", "upright", "upleft"};
__constant__ int c_dx[8] = {1, -1, 0, 0, 1, -1, 1, -1};
__constant__ int c_dy[8] = {0, 0, 1, -1, 1, 1, -1, -1};

// ---------------------------------------------------------------- file helpers
static std::vector<char> readf(const std::string &p, bool must = true) {
    std::vector<char> v; FILE *f = fopen(p.c_str(), "rb");
    if (!f) { if (must) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(1); } return v; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET); v.resize(n);
    if (n && fread(v.data(), 1, n, f) != (size_t)n) { fprintf(stderr, "short read %s\n", p.c_str()); exit(1); }
    fclose(f); return v;
}
// ---------------------------------------------------------------- output files (REVIEW_FIXES P1-1, REVIEW_FIXES2 P1-1)
// Promise: a run never truncates or replaces an existing file, and never writes under a dataset.
//  * Output root: the real path of an output directory must not lie inside the input directory, inside the input's parent
//    (the collection of datasets, e.g. data/ when the input is data/tiny), or inside any directory that holds a meta.txt
//    (any dataset, also one outside that collection). A filesystem root as the collection is refused.
//  * --dump D: D must be missing (then it is created, mode 0700) or an empty directory. Every file is created inside it with
//    O_CREAT | O_EXCL relative to the directory descriptor, so an existing name of any kind (file, link, FIFO) is refused.
//  * --dumpS P: the parent directory is checked like --dump; P must be new (O_CREAT | O_EXCL) or an existing FIFO, opened
//    without truncation and without blocking; with no reader it waits at most SGM_FIFO_WAIT seconds (default 60).
//  * --dump and --dumpS are mutually exclusive; outputs are opened only after the arguments, the version and the input
//    files were accepted, and every write goes through the descriptor that was checked (no path is resolved again).
// Assumes /proc/self/fd, and that the directories involved are not moved or re-mounted during the run.
static int g_dumpfd = -1;
static std::string g_in, g_coll;   // real paths of the input directory and of its parent (the dataset collection)
static bool fd_realpath(int fd, std::string &out) {
    char link[64], buf[4096]; snprintf(link, sizeof link, "/proc/self/fd/%d", fd);
    if (!realpath(link, buf)) return false; out = buf; return true;
}
static bool inside(const std::string &p, const std::string &root) {
    if (root == "/") return true;
    return p == root || (p.size() > root.size() && !p.compare(0, root.size(), root) && p[root.size()] == '/');
}
static void check_out_root(int fd, const char *what, const std::string &shown) {
    std::string rp;
    if (!fd_realpath(fd, rp)) { fprintf(stderr, "%s: cannot resolve %s\n", what, shown.c_str()); exit(64); }
    if (inside(rp, g_in) || inside(rp, g_coll)) {
        fprintf(stderr, "%s: %s is inside the dataset collection %s (input %s); refusing\n", what, rp.c_str(), g_coll.c_str(), g_in.c_str()); exit(64); }
    for (std::string q = rp;;) {   // a dataset anywhere above the output (checked by name; the result is advisory, O_EXCL is the guarantee)
        struct stat st; if (!stat((q + "/meta.txt").c_str(), &st)) { fprintf(stderr, "%s: %s is inside the dataset %s; refusing\n", what, rp.c_str(), q.c_str()); exit(64); }
        if (q == "/") break; size_t k = q.rfind('/'); q = k == 0 ? "/" : q.substr(0, k);
    }
}
static void split_path(const std::string &p, std::string &parent, std::string &base) {
    std::string t = p; while (t.size() > 1 && t.back() == '/') t.pop_back();
    size_t k = t.rfind('/'); parent = k == std::string::npos ? "." : k == 0 ? "/" : t.substr(0, k); base = k == std::string::npos ? t : t.substr(k + 1);
}
static int open_parent(const std::string &parent, const char *what) {
    int dfd = open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd < 0) { fprintf(stderr, "%s: cannot open directory %s (%s)\n", what, parent.c_str(), strerror(errno)); exit(64); }
    check_out_root(dfd, what, parent); return dfd;
}
static int open_dump_dir(const std::string &d) {
    std::string parent, base; split_path(d, parent, base);
    if (base.empty() || base == "." || base == ".." || base == "/") { fprintf(stderr, "--dump: %s is not a directory name\n", d.c_str()); exit(64); }
    int pfd = open_parent(parent, "--dump");
    if (mkdirat(pfd, base.c_str(), 0700) && errno != EEXIST) { fprintf(stderr, "--dump: cannot create %s (%s)\n", d.c_str(), strerror(errno)); exit(64); }
    int fd = openat(pfd, base.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC); close(pfd);
    if (fd < 0) { fprintf(stderr, "--dump: %s is not a directory (or is a symlink): %s\n", d.c_str(), strerror(errno)); exit(64); }
    check_out_root(fd, "--dump", d);
    int fd2 = dup(fd); DIR *dp = fd2 >= 0 ? fdopendir(fd2) : nullptr; int n = 0;
    if (!dp) { fprintf(stderr, "--dump: cannot list %s\n", d.c_str()); exit(64); }
    for (struct dirent *e; (e = readdir(dp));) if (strcmp(e->d_name, ".") && strcmp(e->d_name, "..")) n++;
    closedir(dp);
    if (n) { fprintf(stderr, "--dump: %s is not empty (%d entries); the output directory must be missing or empty\n", d.c_str(), n); exit(64); }
    return fd;
}
static void write_all(int fd, const void *d, size_t n, const std::string &label) {
    const char *c = (const char *)d;
    while (n) { ssize_t k = write(fd, c, n > (1u << 30) ? (1u << 30) : n); if (k < 0 && errno == EINTR) continue;
                if (k <= 0) { fprintf(stderr, "write failed %s\n", label.c_str()); exit(1); } c += k; n -= (size_t)k; }
    if (close(fd)) { fprintf(stderr, "close failed %s\n", label.c_str()); exit(1); }
}
static void dumpw(const std::string &name, const void *d, size_t n) {
    int fd = openat(g_dumpfd, name.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);   // O_EXCL: never an existing entry, never follows a link
    if (fd < 0) { fprintf(stderr, "--dump: cannot create new file %s (%s); refusing\n", name.c_str(), strerror(errno)); exit(64); }
    write_all(fd, d, n, name);
}
static int open_dumpS(const std::string &p) {
    std::string parent, base; split_path(p, parent, base);
    if (p.back() == '/' || base.empty() || base == "." || base == "..") { fprintf(stderr, "--dumpS: %s is not a file name\n", p.c_str()); exit(64); }
    int dfd = open_parent(parent, "--dumpS");
    struct stat st; int fd = -1;
    int wait = 60; if (const char *w = getenv("SGM_FIFO_WAIT")) wait = atoi(w);
    for (int t = 0;; t++) {   // existing entry: no O_TRUNC, no blocking open (a FIFO without a reader gives ENXIO)
        fd = openat(dfd, base.c_str(), O_WRONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
        if (fd >= 0 || errno != ENXIO) break;
        if (t >= wait * 10) { fprintf(stderr, "--dumpS: FIFO %s has no reader after %d s; refusing\n", p.c_str(), wait); exit(64); }
        usleep(100000);
    }
    if (fd >= 0) {
        if (fstat(fd, &st) || !S_ISFIFO(st.st_mode)) { fprintf(stderr, "--dumpS: %s exists and is not a FIFO; refusing to overwrite\n", p.c_str()); exit(64); }
        fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) & ~O_NONBLOCK);
    } else if (errno == ENOENT) {
        fd = openat(dfd, base.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
        if (fd < 0) { fprintf(stderr, "--dumpS: cannot create a new file %s (%s)\n", p.c_str(), strerror(errno)); exit(64); }
    } else { fprintf(stderr, "--dumpS: cannot open %s (%s); refusing\n", p.c_str(), strerror(errno)); exit(64); }
    close(dfd); return fd;
}

// ---------------------------------------------------------------- CPU reference (V0)
// Straightforward scalar code; OpenMP only over independent paths of one direction.
static void cpu_census(const u8 *I, int W, int H, u64 *o) {
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            u64 v = 0;
            if (y >= 3 && y < H - 3 && x >= 4 && x < W - 4)
                for (int j = -3; j <= 3; j++)
                    for (int i = -4; i <= 4; i++)
                        if (i || j) v = (v << 1) | (I[(y + j) * W + x + i] < I[y * W + x] ? 1u : 0u);
            o[y * W + x] = v;
        }
}
static int npaths_h(int r, int W, int H) { return DY[r] == 0 ? H : DX[r] == 0 ? W : W + H - 1; }
static void path_start_h(int r, int p, int W, int H, int &x, int &y) {
    int dx = DX[r], dy = DY[r];
    if (dy == 0) { y = p; x = dx > 0 ? 0 : W - 1; }
    else if (dx == 0) { x = p; y = dy > 0 ? 0 : H - 1; }
    else if (p < W) { x = p; y = dy > 0 ? 0 : H - 1; }
    else { y = dy > 0 ? p - W + 1 : H - 2 - (p - W); x = dx > 0 ? 0 : W - 1; }
}
// number of cells on the path that starts at (x, y) and travels (dx, dy); 1 << 30 stands for "no limit" on a still axis
static inline int path_len(int dx, int dy, int x, int y, int W, int H) {
    return std::min(dx > 0 ? W - x : dx < 0 ? x + 1 : 1 << 30, dy > 0 ? H - y : dy < 0 ? y + 1 : 1 << 30);
}
// left argmin over d < min(D, x+1), right argmin r(x) = argmin_{d < min(D, W-x)} S(y, x+d, d), ties -> smaller d
static void cpu_wta(const u16 *S, int W, int H, int D, int16_t *l, int16_t *r, int16_t *f) {
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            int m = 1 << 30, bl = 0, br = 0;
            for (int d = 0; d < std::min(D, x + 1); d++) { int s = S[((size_t)y * W + x) * D + d]; if (s < m) { m = s; bl = d; } }
            m = 1 << 30;
            for (int d = 0; d < std::min(D, W - x); d++) { int s = S[((size_t)y * W + x + d) * D + d]; if (s < m) { m = s; br = d; } }
            l[y * W + x] = bl; r[y * W + x] = br;
        }
        for (int x = 0; x < W; x++) { int d = l[y * W + x]; f[y * W + x] = std::abs(r[y * W + x - d] - d) <= 1 ? d : -1; }
    }
}
struct CpuOut { std::vector<u8> C; std::vector<u16> S; std::vector<int16_t> l, r, f; std::vector<u64> cl, cr; double ms_census, ms_cost, ms_agg, ms_wta; };
static void cpu_sgm(const u8 *a, const u8 *b, int W, int H, int D, CpuOut &o) {
    using clk = std::chrono::steady_clock; auto ms = [](clk::time_point s) { return std::chrono::duration<double, std::milli>(clk::now() - s).count(); };
    size_t N = (size_t)W * H;
    std::vector<u64> &cl = o.cl, &cr = o.cr; cl.assign(N, 0); cr.assign(N, 0);
    auto t = clk::now(); cpu_census(a, W, H, cl.data()); cpu_census(b, W, H, cr.data()); o.ms_census = ms(t);
    t = clk::now(); o.C.assign(N * D, 0);
    #pragma omp parallel for schedule(static)
    for (long q = 0; q < (long)N; q++) {
        int x = q % W;
        for (int d = 0; d < D; d++) o.C[q * D + d] = x >= d ? (u8)__builtin_popcountll(cl[q] ^ cr[q - d]) : 62;
    }
    o.ms_cost = ms(t);
    t = clk::now(); o.S.assign(N * D, 0);
    for (int r = 0; r < 8; r++) {
        int np = npaths_h(r, W, H);
        #pragma omp parallel for schedule(dynamic, 16)
        for (int p = 0; p < np; p++) {
            std::vector<int> Lp(D), Ln(D); int x, y; path_start_h(r, p, W, H, x, y);
            bool first = true;
            for (; x >= 0 && x < W && y >= 0 && y < H; x += DX[r], y += DY[r]) {
                size_t c = ((size_t)y * W + x) * D;
                if (first) { for (int d = 0; d < D; d++) Ln[d] = o.C[c + d]; first = false; }
                else {
                    int m = 1 << 30; for (int d = 0; d < D; d++) m = std::min(m, Lp[d]);
                    for (int d = 0; d < D; d++) {
                        int v = std::min(Lp[d], m + P2);
                        if (d > 0) v = std::min(v, Lp[d - 1] + P1);
                        if (d < D - 1) v = std::min(v, Lp[d + 1] + P1);
                        Ln[d] = o.C[c + d] + v - m;
                    }
                }
                for (int d = 0; d < D; d++) o.S[c + d] += (u16)Ln[d];
                std::swap(Lp, Ln);
            }
        }
    }
    o.ms_agg = ms(t);
    t = clk::now(); o.l.assign(N, 0); o.r.assign(N, 0); o.f.assign(N, 0);
    cpu_wta(o.S.data(), W, H, D, o.l.data(), o.r.data(), o.f.data());
    o.ms_wta = ms(t);
}

// ---------------------------------------------------------------- GPU kernels
__global__ void census_kernel(const u8 *__restrict__ I, int W, int H, u64 *__restrict__ o) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
    if (x >= W) return;
    u64 v = 0;
    if (y >= 3 && y < H - 3 && x >= 4 && x < W - 4) {
        int c = I[y * W + x];
        #pragma unroll
        for (int j = -3; j <= 3; j++)
            #pragma unroll
            for (int i = -4; i <= 4; i++)
                if (i || j) v = (v << 1) | (__ldg(&I[(y + j) * W + x + i]) < c ? 1ull : 0ull);
    }
    o[y * W + x] = v;
}
// cost table, 4 disparities per thread (D % 4 == 0)
__global__ void cost_kernel(const u64 *__restrict__ cl, const u64 *__restrict__ cr, int W, int H, int D, u32 *__restrict__ C) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x, n = (size_t)W * H * (D / 4);
    if (i >= n) return;
    int d0 = (int)(i % (D / 4)) * 4; size_t q = i / (D / 4); int x = (int)(q % W);
    u64 a = cl[q]; u32 w = 0;
    #pragma unroll
    for (int k = 0; k < 4; k++) { int d = d0 + k; u32 c = x >= d ? __popcll(a ^ cr[q - d]) : 62; w |= c << (8 * k); }
    C[i] = w;
}

struct AggArgs {
    int W, H, D, ndir;
    int dirs[8], blk_off[9];     // active directions and first block of each
    const u32 *C; const u64 *cl, *cr;
    u16 *S; u8 *Lr;              // OUT 0: S += L ; OUT 1: Lr[dir][cell][d] = L ; OUT 2: S += L with 32-bit atomicAdd (W9) ; OUT 3: 64-bit (W9w)
};
__device__ __forceinline__ void path_start_d(int r, int p, int W, int H, int &x, int &y) {
    int dx = c_dx[r], dy = c_dy[r];
    if (dy == 0) { y = p; x = dx > 0 ? 0 : W - 1; }
    else if (dx == 0) { x = p; y = dy > 0 ? 0 : H - 1; }
    else if (p < W) { x = p; y = dy > 0 ? 0 : H - 1; }
    else { y = dy > 0 ? p - W + 1 : H - 2 - (p - W); x = dx > 0 ? 0 : W - 1; }
}
__device__ __forceinline__ int npaths_d(int r, int W, int H) { return c_dy[r] == 0 ? H : c_dx[r] == 0 ? W : W + H - 1; }
__device__ __forceinline__ int path_len_d(int dx, int dy, int x, int y, int W, int H) {
    return min(dx > 0 ? W - x : dx < 0 ? x + 1 : 1 << 30, dy > 0 ? H - y : dy < 0 ? y + 1 : 1 << 30);
}

// byte-wise helpers on 4 packed u8 (SIMD = video intrinsics, else plain per-byte code)
template <bool SIMD> __device__ __forceinline__ u32 bmin(u32 a, u32 b) {
    if (SIMD) return __vminu4(a, b);
    u32 r = 0;
    #pragma unroll
    for (int k = 0; k < 4; k++) r |= min((a >> 8 * k) & 255u, (b >> 8 * k) & 255u) << 8 * k;
    return r;
}
template <bool SIMD> __device__ __forceinline__ u32 baddsat(u32 a, u32 b) {
    if (SIMD) return __vaddus4(a, b);
    u32 r = 0;
    #pragma unroll
    for (int k = 0; k < 4; k++) r |= min(((a >> 8 * k) & 255u) + ((b >> 8 * k) & 255u), 255u) << 8 * k;
    return r;
}
template <bool SIMD> __device__ __forceinline__ u32 bsub(u32 a, u32 b) {   // caller guarantees a >= b per byte
    if (SIMD) return __vsub4(a, b);
    return a - b;                                                       // no borrows when a >= b per byte
}
template <bool SIMD> __device__ __forceinline__ u32 badd(u32 a, u32 b) {   // caller guarantees no byte overflow
    if (SIMD) return __vadd4(a, b);
    return a + b;
}

// One group of G lanes walks one path; each lane holds VPT = 4*Q consecutive disparities as Q packed words.
// Disparities >= D are padding fixed at 255 (they never win a min because real L <= 182).
// 【路線二核心：1-Warp 全暫存器 + 八方向並行 + 64-bit 原子折衷版】
// 每條路徑只用 1 個 warp（32 lane）、狀態全放暫存器不用 shared memory；單一 kernel 靠 blk_off 讓 8 方向同時跑
template <int G, int Q, bool ONFLY, bool SIMD, int OUT>
__global__ void __launch_bounds__(256) agg_kernel(AggArgs a) {
    constexpr int VPT = 4 * Q;
    const int b = blockIdx.x;
    int k = 0; while (k + 1 < a.ndir && b >= a.blk_off[k + 1]) k++;
    const int r = a.dirs[k];
    const int ppb = blockDim.x / G;
    const int p = (b - a.blk_off[k]) * ppb + threadIdx.x / G;
    if (p >= npaths_d(r, a.W, a.H)) return;                 // whole group exits together
    const int gl = threadIdx.x % G;
    const u32 gmask = G == 32 ? 0xffffffffu : (((1u << G) - 1) << ((threadIdx.x % 32) & ~(G - 1)));
    const int W = a.W, H = a.H, D = a.D, dx = c_dx[r], dy = c_dy[r];
    const int dbase = gl * VPT;
    bool valid[Q];
    #pragma unroll
    for (int q = 0; q < Q; q++) valid[q] = dbase + 4 * q < D;  // D % 4 == 0: words are all-valid or all-pad
    int x, y; path_start_d(r, p, W, H, x, y);
    u8 *Lout = OUT == 1 ? a.Lr + (size_t)r * W * H * D : nullptr;

    auto load_cost = [&](int x, int y, u32 *c) {
        size_t cell = (size_t)y * W + x;
        if (!ONFLY) {
            #pragma unroll
            for (int q = 0; q < Q; q++) c[q] = valid[q] ? __ldg(&a.C[(cell * D + dbase + 4 * q) / 4]) : 0xffffffffu;
        } else {
            u64 cl = __ldg(&a.cl[cell]);
            #pragma unroll
            for (int q = 0; q < Q; q++) {
                u32 w = 0xffffffffu;
                if (valid[q]) {
                    w = 0;
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        int d = dbase + 4 * q + j;
                        u32 cc = x >= d ? __popcll(cl ^ __ldg(&a.cr[cell - d])) : 62u;
                        w |= cc << (8 * j);
                    }
                }
                c[q] = w;
            }
        }
    };
    auto store = [&](int x, int y, const u32 *L) {
        size_t cell = (size_t)y * W + x;
        #pragma unroll
        for (int q = 0; q < Q; q++) {
            if (!valid[q]) continue;
            size_t o = cell * D + dbase + 4 * q;
            // 【優化重點：各方向獨立寫出 1-byte 表】只寫不讀舊總分表 S，大幅降低聚合階段記憶體流量
            if (OUT == 1) *(u32 *)(Lout + o) = L[q];
            else if (OUT == 2) {
                // W9: S as u32 words, word i = S[2i] (low half) | S[2i+1] << 16. Each direction adds a real L <= 182 once,
                // so a half never exceeds 8 * 182 = 1456 < 65536: no carry into the high half, any order gives the same bits.
                u32 *S32 = (u32 *)a.S;
                atomicAdd(S32 + o / 2, (L[q] & 0xff) | ((L[q] & 0xff00) << 8));
                atomicAdd(S32 + o / 2 + 1, ((L[q] >> 16) & 0xff) | ((L[q] >> 8) & 0xff0000));
            } else if (OUT == 3) {
                // 【優化重點：64-bit 打包 atomicAdd 省記憶體並行版】4 個 16-bit 視差塞成 1 個 64-bit 整數做單次原子加法；
                // 每欄八方向總和上限 1456 < 65536 絕不進位，只花 1/4 顯存就能讓 8 方向並行且 100% 順序無關
                u64 v = (u64)((L[q] & 0xff) | ((L[q] & 0xff00) << 8)) | (u64)(((L[q] >> 16) & 0xff) | ((L[q] >> 8) & 0xff0000)) << 32;
                atomicAdd((unsigned long long *)(a.S + o), (unsigned long long)v);
            } else {
                uint2 s = *(uint2 *)(a.S + o);
                s.x += (L[q] & 0xff) | ((L[q] & 0xff00) << 8);
                s.y += ((L[q] >> 16) & 0xff) | ((L[q] >> 8) & 0xff0000);
                *(uint2 *)(a.S + o) = s;
            }
        }
    };
    auto groupmin = [&](const u32 *L) -> u32 {
        u32 m = L[0];
        #pragma unroll
        for (int q = 1; q < Q; q++) m = bmin<SIMD>(m, L[q]);
        m = bmin<SIMD>(m, m >> 16); m = bmin<SIMD>(m, m >> 8); m &= 255u;
        // 【優化重點：硬體單行最小值歸約】直接用 __reduce_min_sync 一行算出整個 warp 的最小值（完全免 shared memory）
        if (G == 32) m = __reduce_min_sync(0xffffffffu, m);
        else {
            #pragma unroll
            for (int o = G / 2; o > 0; o >>= 1) m = min(m, __shfl_xor_sync(gmask, m, o, G));
        }
        return m;
    };

    u32 L[Q], c[Q];
    load_cost(x, y, c);
    #pragma unroll
    for (int q = 0; q < Q; q++) L[q] = c[q];
    store(x, y, L);
    u32 m = groupmin(L);
    const u32 P1x4 = P1 * 0x01010101u;
    for (x += dx, y += dy; x >= 0 && x < W && y >= 0 && y < H; x += dx, y += dy) {
        load_cost(x, y, c);
        // 【實作難度：跨 Lane 鄰居交換】相鄰視差跨執行緒時用 warp shuffle 傳遞端點，並把首尾邊界遮罩為 255
        u32 fromL = __shfl_up_sync(gmask, L[Q - 1] >> 24, 1, G);
        u32 fromR = __shfl_down_sync(gmask, L[0] & 255u, 1, G);
        if (gl == 0) fromL = 255u;
        if (gl == G - 1) fromR = 255u;
        const u32 mP2 = min(m + P2, 255u) * 0x01010101u, mx4 = m * 0x01010101u;
        u32 Ln[Q];
        #pragma unroll
        for (int q = 0; q < Q; q++) {
            u32 inL = q > 0 ? L[q - 1] >> 24 : fromL;
            u32 inR = q < Q - 1 ? L[q + 1] & 255u : fromR;
            u32 Lm1 = (L[q] << 8) | inL;           // byte k = L[d-1]
            u32 Lp1 = (L[q] >> 8) | (inR << 24);   // byte k = L[d+1]
            u32 t = bmin<SIMD>(L[q], bmin<SIMD>(baddsat<SIMD>(Lm1, P1x4), baddsat<SIMD>(Lp1, P1x4)));
            t = bmin<SIMD>(t, mP2);
            u32 v = badd<SIMD>(bsub<SIMD>(t, mx4), c[q]);
            Ln[q] = valid[q] ? v : 0xffffffffu;
        }
        #pragma unroll
        for (int q = 0; q < Q; q++) L[q] = Ln[q];
        store(x, y, L);
        m = groupmin(L);
    }
}

// 【優化重點：half2 成對計算 + 16-byte 向量讀取（極速最佳版）】
// 數值以 FP16 的 1024 + v 儲存，有效上限 1216 < 2048 落在半精度精確整數區間，完全零浮點誤差！
// ---- half2 version ("H" kernels): every value v is kept as the fp16 number 1024 + v, whose bit pattern is
// 0x6400 + v. Integers below 2048 are exact in fp16.
// Real disparities (d < D): 0 <= L <= 182 and the path minimum m <= 62, so every value they take
// (1024 + m + P2 <= 1206, real neighbour + P1 <= 1216, 1024 + L <= 1206) is exact.
// Padding disparities (d >= D, cost 2047): NOT exact - e.g. 2047 + P1 rounds - but they stay in [2047, 2168],
// i.e. always above every real value, so they never become the minimum, never lower a real neighbour,
// and are never stored (vq mask). (Invariant reviewed in Codex REVIEW_PLAN_20261217 P1-1.)
// min on positive finite halves equals min on their bit patterns, so the group reduction runs on the
// 16-bit bits after splitting each half2 (comparing a whole half2 as u32 would NOT be equivalent),
// and the low byte of the bit pattern is v itself, so packing the u8 output is one byte_perm.
__device__ __forceinline__ __half2 asH(u32 v) { __half2 h; memcpy(&h, &v, 4); return h; }
__device__ __forceinline__ u32 asU(__half2 h) { u32 v; memcpy(&v, &h, 4); return v; }
static const u32 H_INF2 = 0x67ff67ffu;   // 2047.0 in both halves: cost of padding disparities, above any real 1024 + v
// G lanes per path, each lane holds VPT = 4Q disparities as NW = 2Q half2 words (low half = smaller d).
// ONFLY: cost from census (prefetched one step ahead when PF); else from the u8 cost table.
// MINB > 1 (W8, W8b): ask the compiler to fit MINB blocks of 256 threads per SM, i.e. cap the registers
// (5 blocks -> <= 48, 6 blocks -> <= 40 registers per thread). The computation is unchanged.
// VEC (W5v): the VPT right-census words one lane needs, cr[cell-dbase-VPT+1 .. cell-dbase], are contiguous, so when the
// whole window lies inside the row they are read as 16-byte vectors (VPT/2 loads, plus one 8-byte load when the window
// starts at an odd index) instead of VPT 8-byte loads. The parity is the same for every lane of a group (VPT is even).
// VEC == 2 (W5v2): only when a lane holds 8 disparities (D > 128) and only on lanes that have real disparities; with
// 4 per lane (D <= 128) the kernel is exactly W5. (R7: W5v slowed D=64 by 17%, D=144 by 4%.)
template <int G, int Q, bool ONFLY, bool PF, int MINB = 1, int VEC = 0>
__global__ void __launch_bounds__(256, MINB) agg_h2_kernel(AggArgs a) {
    constexpr int VPT = 4 * Q, NW = 2 * Q;
    const int b = blockIdx.x;
    int k = 0; while (k + 1 < a.ndir && b >= a.blk_off[k + 1]) k++;
    const int r = a.dirs[k];
    const int p = (b - a.blk_off[k]) * (blockDim.x / G) + threadIdx.x / G;
    if (p >= npaths_d(r, a.W, a.H)) return;
    const int gl = threadIdx.x % G;
    const u32 gmask = G == 32 ? 0xffffffffu : (((1u << G) - 1) << ((threadIdx.x % 32) & ~(G - 1)));
    const int W = a.W, H = a.H, D = a.D, dx = c_dx[r], dy = c_dy[r];
    const int dbase = gl * VPT;
    int x, y; path_start_d(r, p, W, H, x, y);
    const int n = path_len_d(dx, dy, x, y, W, H);
    const long step = (long)dy * W + dx;
    long cell = (long)y * W + x;
    // output address is formed only inside the guarded store (a padding lane's base can lie past the allocation)
    u8 *const plane = a.Lr + (size_t)r * W * H * D;
    bool vq[Q];                                       // u32 output word q (4 disparities) is real
    #pragma unroll
    for (int q = 0; q < Q; q++) vq[q] = dbase + 4 * q < D;

    // raw inputs of one cell: census (ONFLY) or cost-table words
    u64 rl = 0, rr[VPT]; u32 rc[Q];
    auto fetch = [&](long cl, int xx) {
        if (ONFLY) {
            rl = __ldg(&a.cl[cl]);
            // 【優化重點：16-byte ulonglong2 向量讀取】只在大視差（D>128）且非補位 lane 啟用，一次讀兩筆指紋，
            // 同時處理記憶體奇偶對齊與右圖位置 x-d 的反向順序（4K 原圖再省 17.8%）
            if (VEC && (VEC == 1 || (VPT >= 8 && dbase < D)) && xx >= dbase + VPT) {   // window inside the row (lo - 1 >= row start)
                const long lo = cl - dbase - (VPT - 1); // element lo + k goes to rr[VPT - 1 - k]
                if (!(lo & 1)) {
                    const ulonglong2 *p = (const ulonglong2 *)(a.cr + lo);
                    #pragma unroll
                    for (int i = 0; i < VPT / 2; i++) { ulonglong2 v = __ldg(p + i); rr[VPT - 1 - 2 * i] = v.x; rr[VPT - 2 - 2 * i] = v.y; }
                } else {
                    const ulonglong2 *p = (const ulonglong2 *)(a.cr + lo - 1);
                    #pragma unroll
                    for (int i = 0; i < VPT / 2; i++) { ulonglong2 v = __ldg(p + i); if (i) rr[VPT - 2 * i] = v.x; rr[VPT - 1 - 2 * i] = v.y; }
                    rr[0] = __ldg(&a.cr[lo + VPT - 1]);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < VPT; j++) { int d = dbase + j; rr[j] = (dbase + (j & ~3) < D && d <= xx) ? __ldg(&a.cr[cl - d]) : 0; }
            }
        } else {
            #pragma unroll
            for (int q = 0; q < Q; q++) rc[q] = vq[q] ? __ldg(&a.C[(cl * D + dbase + 4 * q) / 4]) : 0;
        }
    };
    auto costw = [&](int xx, u32 *c) {                 // -> NW half2 words of 1024 + C
        #pragma unroll
        for (int q = 0; q < Q; q++) {
            if (ONFLY) {
                u32 cc[4];
                #pragma unroll
                for (int j = 0; j < 4; j++) { int d = dbase + 4 * q + j; cc[j] = __popcll(rl ^ rr[4 * q + j]); if (d > xx) cc[j] = 62; }
                c[2 * q] = (cc[0] | cc[1] << 16) | 0x64006400u; c[2 * q + 1] = (cc[2] | cc[3] << 16) | 0x64006400u;
            } else {
                c[2 * q] = __byte_perm(rc[q], 0x64646464u, 0x4140); c[2 * q + 1] = __byte_perm(rc[q], 0x64646464u, 0x4342);
            }
            if (!vq[q]) c[2 * q] = c[2 * q + 1] = H_INF2;
        }
    };
    auto store = [&](const u32 *w) {
        #pragma unroll
        for (int q = 0; q < Q; q++) if (vq[q]) *(u32 *)(plane + ((size_t)cell * D + dbase + 4 * q)) = __byte_perm(w[2 * q], w[2 * q + 1], 0x6420);
    };
    auto groupmin = [&](const u32 *w) -> u32 {
        __half2 h = asH(w[0]);
        #pragma unroll
        for (int i = 1; i < NW; i++) h = __hmin2(h, asH(w[i]));
        u32 v = asU(h); u32 m = min(v & 0xffffu, v >> 16);
        if (G == 32) m = __reduce_min_sync(0xffffffffu, m);
        else {
            #pragma unroll
            for (int o = G / 2; o > 0; o >>= 1) m = min(m, __shfl_xor_sync(gmask, m, o, G));
        }
        return m;
    };

    const __half2 P1h = __floats2half2_rn((float)P1, (float)P1), P2h = __floats2half2_rn((float)P2, (float)P2);
    u32 w[NW], c[NW];
    fetch(cell, x);
    costw(x, c);
    #pragma unroll
    for (int i = 0; i < NW; i++) w[i] = c[i];
    store(w);
    u32 m = groupmin(w);
    for (int i = 1; i < n; i++) {
        cell += step; x += dx;
        if (!PF || i == 1) fetch(cell, x);             // PF: this cell's inputs were fetched during the last step
        costw(x, c);
        if (PF && i + 1 < n) fetch(cell + step, x + dx);
        // 【優化重點：half2 成對 DP 更新】shuffle 傳端點 + __byte_perm 錯位拼鄰居 + __hmin2/__hadd2/__hsub2 一次算 2 個視差
        u32 up = __shfl_up_sync(gmask, w[NW - 1], 1, G), dn = __shfl_down_sync(gmask, w[0], 1, G);
        if (gl == 0) up = H_INF2;
        if (gl == G - 1) dn = H_INF2;
        const u32 m2 = m * 0x10001u;
        const __half2 mh = asH(m2), mP2 = __hadd2(mh, P2h);
        u32 mid[NW];                                   // mid[k] = (d of word k high, d of word k+1 low)
        #pragma unroll
        for (int k2 = 0; k2 < NW; k2++) mid[k2] = __byte_perm(w[k2], k2 + 1 < NW ? w[k2 + 1] : dn, 0x5432);
        u32 nw[NW];
        #pragma unroll
        for (int k2 = 0; k2 < NW; k2++) {
            u32 lm1 = k2 == 0 ? __byte_perm(w[0], up, 0x1076) : mid[k2 - 1];
            __half2 t = __hmin2(asH(w[k2]), __hadd2(__hmin2(asH(lm1), asH(mid[k2])), P1h));
            t = __hmin2(t, mP2);
            nw[k2] = asU(__hadd2(__hsub2(t, mh), asH(c[k2])));
        }
        #pragma unroll
        for (int k2 = 0; k2 < NW; k2++) w[k2] = nw[k2];
        store(w);
        m = groupmin(w);
    }
}

// 【優化重點：WTA 選視差與左右一致性檢查】讀回 8 張 1-byte 方向表加總，用 key=(score<<8)|d 打包分數與視差，
// 透過 shared memory atomicMin 一次掃描同時算出左圖與右圖最佳視差
// Per-row WTA: left argmin, right argmin via shared atomicMin on key = S<<8 | d, then left-right check.
// FROM_S: read S (u16); else sum the 8 Lr planes.
template <int G, int Q, bool FROM_S>
__global__ void __launch_bounds__(256) wta_kernel(const u16 *__restrict__ S, const u8 *__restrict__ Lr, int W, int H, int D,
                                                 int16_t *__restrict__ dl, int16_t *__restrict__ dr, int16_t *__restrict__ df) {
    constexpr int VPT = 4 * Q;
    extern __shared__ u32 sm[];
    u32 *rkey = sm; u16 *lrow = (u16 *)(sm + W);
    const int y = blockIdx.x, gl = threadIdx.x % G, ng = blockDim.x / G;
    const u32 gmask = G == 32 ? 0xffffffffu : (((1u << G) - 1) << ((threadIdx.x % 32) & ~(G - 1)));
    const size_t plane = (size_t)W * H * D;
    for (int i = threadIdx.x; i < W; i += blockDim.x) rkey[i] = 0xffffffffu;
    __syncthreads();
    const int dbase = gl * VPT;
    for (int x = threadIdx.x / G; x < W; x += ng) {
        size_t cell = (size_t)y * W + x;
        u32 best = 0xffffffffu;
        #pragma unroll
        for (int q = 0; q < Q; q++) {
            int d0 = dbase + 4 * q;
            if (d0 >= D) continue;
            u32 s02, s13;                       // 16-bit pairs: (d0, d0+2), (d0+1, d0+3)
            size_t o = cell * D + d0;
            if (FROM_S) { uint2 v = *(const uint2 *)(S + o); s02 = (v.x & 0xffff) | (v.y << 16); s13 = (v.x >> 16) | (v.y & 0xffff0000u); }
            else {
                s02 = s13 = 0;
                #pragma unroll
                for (int rr = 0; rr < 8; rr++) { u32 w = __ldg((const u32 *)(Lr + rr * plane + o)); s02 += w & 0x00ff00ffu; s13 += (w >> 8) & 0x00ff00ffu; }
            }
            u32 sv[4] = {s02 & 0xffff, s13 & 0xffff, s02 >> 16, s13 >> 16};
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int d = d0 + j;
                if (d <= x) { u32 key = sv[j] << 8 | d; best = min(best, key); atomicMin(&rkey[x - d], key); }
            }
        }
        if (G == 32) best = __reduce_min_sync(0xffffffffu, best);
        else {
            #pragma unroll
            for (int o = G / 2; o > 0; o >>= 1) best = min(best, __shfl_xor_sync(gmask, best, o, G));
        }
        if (gl == 0) lrow[x] = best & 255u;
    }
    __syncthreads();
    for (int x = threadIdx.x; x < W; x += blockDim.x) {
        int l = lrow[x], rr = rkey[x] & 255u, rl = rkey[x - l] & 255u;
        size_t i = (size_t)y * W + x;
        dl[i] = l; dr[i] = rr; df[i] = abs(rl - l) <= 1 ? l : -1;
    }
}

// Self-test: walk every path of direction r with the same start/length formulas the aggregation kernels use,
// count visits per cell, and flag paths whose start has an in-image predecessor or whose end has an in-image successor.
__global__ void path_cover_kernel(int r, int W, int H, int *cnt, int *bad) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npaths_d(r, W, H)) return;
    int x, y; path_start_d(r, p, W, H, x, y);
    const int dx = c_dx[r], dy = c_dy[r], n = path_len_d(dx, dy, x, y, W, H);
    auto in = [&](int u, int v) { return u >= 0 && u < W && v >= 0 && v < H; };
    if (!in(x, y) || in(x - dx, y - dy) || n < 1) { atomicAdd(bad, 1); return; }
    int m = 0;                                        // agg_kernel's loop: walk while inside the image
    for (int u = x, v = y; in(u, v); u += dx, v += dy) { atomicAdd(&cnt[v * W + u], 1); m++; }
    if (m != n) atomicAdd(bad, 1);                    // agg_h2_kernel's step count must agree
}

// Self-test for W9's packed atomics: 8 blocks (one per "direction") each add (182 | 182 << 16) once to every word, from
// many threads at once and in a block-dependent order; every word must end at 0x05B005B0 (both halves 8 * 182 = 1456).
__global__ void atom_pack_kernel(u32 *w, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) atomicAdd(&w[(i + blockIdx.x * 97) % n], 182u | 182u << 16);
}
// REVIEW_RESULTS P2-1: different values in every half (catches swapped halves) and untouched guard words between the
// target words (catch a wrong address): 32-bit adds (182, 1), 64-bit adds (182, 0, 1, 181), 8 times each.
__global__ void atom_pack2_kernel(u32 *w32, unsigned long long *w64, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        int j = 2 * ((i + blockIdx.x * 97) % n);
        atomicAdd(&w32[j], 182u | 1u << 16);
        atomicAdd(&w64[j], 182ull | 1ull << 32 | 181ull << 48);
    }
}

// ---------------------------------------------------------------- GPU pipeline
struct Cfg {
    std::string name; bool onfly, simd; int out;   // out 0: S read-modify-write, 1: per-direction Lr planes, 2: S atomicAdd
    int conc;                                       // 0: 8 launches in order, 1: one launch for all 8, 2: 8 streams
    int kern = 0; bool pf = false;                  // kern 1: half2 aggregation kernel; pf: prefetch one step ahead
    int lanes = 0;                                  // lanes per path (0: 32, or 16 when D <= 64)
    int minb = 1;                                   // half2 kernel: __launch_bounds__ minimum blocks per SM
    int vec = 0;                                    // half2 kernel: 16-byte census loads (1: W5v, 2: W5v2)
};
static bool cfg_of(const std::string &v, Cfg &c) {
    struct E { const char *n; bool onfly, simd; int out, conc; };
    static const E T[] = {
        {"W0", false, false, 0, 0},   // warp-per-path registers, cost table, S += L in 8 sequential launches
        {"W1", true, false, 0, 0},    // + cost computed on the fly from census (no cost table)
        {"W2", true, false, 1, 0},    // + write-only u8 L per direction, WTA sums the 8 planes (no S)
        {"W3", true, false, 1, 1},    // + all 8 directions in one launch
        {"W3s", true, false, 1, 2},   //   (alternative to W3: 8 CUDA streams, as libSGM)
        {"W4", true, true, 1, 1},     // + byte-SIMD video intrinsics
        {"W0t", false, false, 1, 1},  // W3 with the cost table instead of on-the-fly (isolates on-the-fly at W3)
        {"W4t", false, true, 1, 1},
        {"W9q", true, false, 2, 0},   // W1 with S += L by 32-bit atomicAdd, still 8 sequential launches (cost of the atomics)
        {"W9", true, false, 2, 1},    // the same atomic kernel, all 8 directions in one launch (2 bytes per cell, 8-way parallel)
        {"W9w", true, false, 3, 1},   // W9 with one 64-bit atomicAdd per 4 disparities instead of two 32-bit ones
    };
    for (auto &e : T) if (v == e.n) { c = {e.n, e.onfly, e.simd, e.out, e.conc}; return true; }
    struct E2 { const char *n; bool onfly, pf; };
    static const E2 T2[] = {
        {"W5", true, false},          // W3 with the half2 kernel (fewer instructions per step)
        {"W6", true, true},           // + prefetch of the next step's census
        {"W5t", false, false}, {"W6t", false, true},   // same with the cost table
    };
    for (auto &e : T2) if (v == e.n) { c = {e.n, e.onfly, false, 1, 1, 1, e.pf}; return true; }
    if (v == "W7") { c = {"W7", true, false, 1, 1, 1, false, 16}; return true; }   // W5 with 16 lanes per path
    if (v == "W8") { c = {"W8", true, false, 1, 1, 1, false, 0, 5}; return true; }   // W5 + __launch_bounds__(256, 5)
    if (v == "W8b") { c = {"W8b", true, false, 1, 1, 1, false, 0, 6}; return true; } // W5 + __launch_bounds__(256, 6)
    if (v == "W5v") { c = {"W5v", true, false, 1, 1, 1, false, 0, 1, 1}; return true; }   // W5 + 16-byte census loads
    if (v == "W5v2") { c = {"W5v2", true, false, 1, 1, 1, false, 0, 1, 2}; return true; } // ... only for 8 per lane, real lanes
    return false;
}

template <int G, int Q, bool ONFLY, bool SIMD, int OUT>
static void launch_agg(const AggArgs &a, int blocks, int bs, cudaStream_t s) {
    agg_kernel<G, Q, ONFLY, SIMD, OUT><<<blocks, bs, 0, s>>>(a);
}
typedef void (*AggFn)(const AggArgs &, int, int, cudaStream_t);
template <int G, int Q, bool ONFLY, bool PF, int MINB = 1, int VEC = 0>
static void launch_h2(const AggArgs &a, int blocks, int bs, cudaStream_t s) { agg_h2_kernel<G, Q, ONFLY, PF, MINB, VEC><<<blocks, bs, 0, s>>>(a); }
template <int G, int Q> static AggFn pick_h2(bool onfly, bool pf) {
    return onfly ? (pf ? launch_h2<G, Q, true, true> : launch_h2<G, Q, true, false>) : (pf ? launch_h2<G, Q, false, true> : launch_h2<G, Q, false, false>);
}
static AggFn pick_h2_minb(int G, int Q, int minb) {     // W8 / W8b: on-the-fly cost, no prefetch
#define PM(g, q, mb) if (G == g && Q == q && minb == mb) return launch_h2<g, q, true, false, mb>;
    PM(32, 1, 5) PM(32, 2, 5) PM(16, 1, 5) PM(32, 1, 6) PM(32, 2, 6) PM(16, 1, 6)
#undef PM
    return nullptr;
}
static AggFn pick_h2_vec(int G, int Q, int vec) {       // W5v / W5v2: on-the-fly cost, no prefetch, 16-byte census loads
#define PV(g, q) if (G == g && Q == q) return vec == 1 ? launch_h2<g, q, true, false, 1, 1> : launch_h2<g, q, true, false, 1, 2>;
    PV(32, 1) PV(32, 2) PV(16, 1) PV(16, 2) PV(16, 4)
#undef PV
    return nullptr;
}
static AggFn pick_h2_any(int G, int Q, bool onfly, bool pf) {
#define PK(g, q) if (G == g && Q == q) return pick_h2<g, q>(onfly, pf);
    PK(32, 1) PK(32, 2) PK(16, 1) PK(16, 2) PK(16, 4) PK(8, 2) PK(8, 4)
#undef PK
    return nullptr;
}
template <int G, int Q> static AggFn pick_agg(bool onfly, bool simd, int out) {
    if (out == 2) return onfly && !simd ? launch_agg<G, Q, true, false, 2> : nullptr;   // W9 / W9q only
    if (out == 3) return onfly && !simd ? launch_agg<G, Q, true, false, 3> : nullptr;   // W9w only
    int k = onfly * 4 + simd * 2 + out;
    switch (k) {
        case 0: return launch_agg<G, Q, false, false, 0>; case 1: return launch_agg<G, Q, false, false, 1>;
        case 2: return launch_agg<G, Q, false, true, 0>;  case 3: return launch_agg<G, Q, false, true, 1>;
        case 4: return launch_agg<G, Q, true, false, 0>;  case 5: return launch_agg<G, Q, true, false, 1>;
        case 6: return launch_agg<G, Q, true, true, 0>;   default: return launch_agg<G, Q, true, true, 1>;
    }
}
template <int G, int Q> static void wta_launch(bool fromS, int H, int bs, size_t smem, const u16 *S, const u8 *Lr, int W, int D, int16_t *l, int16_t *r, int16_t *f) {
    if (fromS) wta_kernel<G, Q, true><<<H, bs, smem>>>(S, Lr, W, H, D, l, r, f);
    else wta_kernel<G, Q, false><<<H, bs, smem>>>(S, Lr, W, H, D, l, r, f);
}

static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0 : v[v.size() / 2]; }
static void group_shape(int D, int &G, int &Q) { if (D <= 64) { G = 16; Q = 1; } else if (D <= 128) { G = 32; Q = 1; } else { G = 32; Q = 2; } }
typedef void (*WL)(bool, int, int, size_t, const u16 *, const u8 *, int, int, int16_t *, int16_t *, int16_t *);
static WL pick_wta(int G, int Q) { return G == 16 ? (WL)wta_launch<16, 1> : Q == 1 ? (WL)wta_launch<32, 1> : (WL)wta_launch<32, 2>; }
static bool parse_int(const char *s, int &v) { char *e; long x = strtol(s, &e, 10); if (!*s || *e || x < INT32_MIN || x > INT32_MAX) return false; v = (int)x; return true; }

// ---------------------------------------------------------------- self-test (no data needed)
// 1. path coverage: every direction visits every cell exactly once, starts have no in-image predecessor,
//    and the h2 kernel's step count equals the walk-until-outside count (GPU and CPU formulas).
// 2. WTA + left-right check on crafted S volumes against cpu_wta, for every (G, Q) the pipeline uses.
static int selftest() {
    int fails = 0;
    const int sz[][2] = {{1, 1}, {1, 9}, {9, 1}, {3, 2}, {7, 11}, {8, 9}, {9, 7}, {9, 8}, {17, 13}, {257, 9}, {40, 7}, {40, 24}, {1482, 1000}, {2964, 2000}};
    for (auto &s : sz) {
        int W = s[0], H = s[1]; size_t N = (size_t)W * H; int *dcnt, *dbad; CK(cudaMalloc(&dcnt, N * 4)); CK(cudaMalloc(&dbad, 4));
        std::vector<int> cnt(N); int bad, okdirs = 0;
        for (int r = 0; r < 8; r++) {
            CK(cudaMemset(dcnt, 0, N * 4)); CK(cudaMemset(dbad, 0, 4));
            int np = npaths_h(r, W, H);
            path_cover_kernel<<<(np + 127) / 128, 128>>>(r, W, H, dcnt, dbad); CK(cudaGetLastError());
            CK(cudaMemcpy(cnt.data(), dcnt, N * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&bad, dbad, 4, cudaMemcpyDeviceToHost));
            size_t off = 0; for (size_t i = 0; i < N; i++) off += cnt[i] != 1;
            // the CPU reference's own formulas
            std::vector<int> hc(N, 0); int hbad = 0;
            for (int p = 0; p < np; p++) {
                int x, y; path_start_h(r, p, W, H, x, y); int n = path_len(DX[r], DY[r], x, y, W, H), m = 0;
                auto in = [&](int u, int v) { return u >= 0 && u < W && v >= 0 && v < H; };
                if (!in(x, y) || in(x - DX[r], y - DY[r])) { hbad++; continue; }
                for (; in(x, y); x += DX[r], y += DY[r]) { hc[(size_t)y * W + x]++; m++; }
                if (m != n) hbad++;
            }
            for (size_t i = 0; i < N; i++) off += hc[i] != 1;
            if (off || bad || hbad) { fails++; printf("  path cover %dx%d %s: FAIL (cells not visited once %zu, bad paths gpu %d cpu %d)\n", W, H, DNAME[r], off, bad, hbad); }
            else okdirs++;
        }
        printf("  path cover %dx%d: %d/8 directions visit every cell exactly once\n", W, H, okdirs);
        CK(cudaFree(dcnt)); CK(cudaFree(dbad));
    }
    // WTA on crafted S
    const int Ds[] = {4, 16, 64, 68, 128, 132, 144, 192, 196, 256}, Ws[] = {1, 9, 17, 300}, bss[] = {64, 256};
    u32 seed = 12345; auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
    int ncase = 0, nok = 0; long n_lr1 = 0, n_lr2 = 0, n_inv = 0;
    for (int D : Ds) for (int W : Ws) for (int mode = 0; mode < 3; mode++) for (int bs : bss) {
        const int H = 3; size_t N = (size_t)W * H, ND = N * D;
        std::vector<u16> S(ND);
        for (size_t i = 0; i < ND; i++) S[i] = mode == 0 ? rnd() % 1457 : mode == 1 ? 1456 : 0;
        if (mode == 0) {
            for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) for (int d = x + 1; d < D; d++) S[((size_t)y * W + x) * D + d] = 0;  // d > x: lowest, must be ignored
            auto at = [&](int x, int d) -> u16 & { return S[(size_t)x * D + d]; };   // row 0
            if (W - 1 >= D - 1) { for (int d = 0; d < D; d++) at(W - 1, d) = 1 + rnd() % 1456; at(W - 1, D - 1) = 0; }   // largest d wins alone
            if (W - 2 >= D - 1 && D >= 2) { for (int d = 0; d < D; d++) at(W - 2, d) = 1 + rnd() % 1456; at(W - 2, D - 1) = at(W - 2, D - 2) = 0; }   // tie -> D-2
        }
        int G, Q; group_shape(D, G, Q);
        u16 *dS; int16_t *dl, *dr, *df; CK(cudaMalloc(&dS, ND * 2)); CK(cudaMalloc(&dl, N * 2)); CK(cudaMalloc(&dr, N * 2)); CK(cudaMalloc(&df, N * 2));
        CK(cudaMemcpy(dS, S.data(), ND * 2, cudaMemcpyHostToDevice));
        pick_wta(G, Q)(true, H, bs, W * 4 + W * 2 + 16, dS, nullptr, W, D, dl, dr, df); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        std::vector<int16_t> gl(N), gr(N), gf(N), cl(N), cr(N), cf(N);
        CK(cudaMemcpy(gl.data(), dl, N * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(gr.data(), dr, N * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(gf.data(), df, N * 2, cudaMemcpyDeviceToHost));
        cpu_wta(S.data(), W, H, D, cl.data(), cr.data(), cf.data());
        bool ok = gl == cl && gr == cr && gf == cf;
        if (mode == 0 && W - 1 >= D - 1 && cl[W - 1] != D - 1) ok = false;                 // the plants must really decide
        if (mode == 0 && W - 2 >= D - 1 && D >= 2 && cl[W - 2] != D - 2) ok = false;
        if (mode == 1) for (size_t i = 0; i < N; i++) if (cl[i] != 0 || cr[i] != 0) ok = false;   // all ties -> 0
        for (size_t i = 0; i < N; i++) { int l = cl[i], dd = std::abs(cr[i - l] - l); n_lr1 += dd == 1; n_lr2 += dd == 2; n_inv += cf[i] < 0; }
        ncase++; nok += ok;
        if (!ok) { fails++; printf("  wta D=%d W=%d mode=%d block=%d: FAIL\n", D, W, mode, bs); }
        CK(cudaFree(dS)); CK(cudaFree(dl)); CK(cudaFree(dr)); CK(cudaFree(df));
    }
    {   // W9 packing: no carry from the low half into the high half at the maximum sum
        const int n = 1 << 16; u32 *dw; CK(cudaMalloc(&dw, n * 4)); CK(cudaMemset(dw, 0, n * 4));
        atom_pack_kernel<<<8, 256>>>(dw, n); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        std::vector<u32> h(n); CK(cudaMemcpy(h.data(), dw, n * 4, cudaMemcpyDeviceToHost)); CK(cudaFree(dw));
        size_t badw = 0; for (u32 v : h) badw += v != 0x05B005B0u;
        printf("  atomic pack: %zu / %d words hold 0x05B005B0 (two halves of 1456) after 8 concurrent packed adds\n", n - badw, n);
        if (badw) fails++;
        u32 *d32; unsigned long long *d64; CK(cudaMalloc(&d32, 2 * n * 4)); CK(cudaMalloc(&d64, 2 * n * 8));
        CK(cudaMemset(d32, 0, 2 * n * 4)); CK(cudaMemset(d64, 0, 2 * n * 8));
        atom_pack2_kernel<<<8, 256>>>(d32, d64, n); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        std::vector<u32> h32(2 * n); std::vector<unsigned long long> h64(2 * n);
        CK(cudaMemcpy(h32.data(), d32, 2 * n * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(h64.data(), d64, 2 * n * 8, cudaMemcpyDeviceToHost));
        CK(cudaFree(d32)); CK(cudaFree(d64));
        const u32 e32 = 1456u | 8u << 16; const unsigned long long e64 = 1456ull | 8ull << 32 | 1448ull << 48;
        size_t b32 = 0, b64 = 0, bg = 0;
        size_t g32 = 0, g64 = 0;
        for (int i = 0; i < 2 * n; i += 2) { b32 += h32[i] != e32; b64 += h64[i] != e64; g32 += h32[i + 1] != 0; g64 += h64[i + 1] != 0; }
        bg = g32 + g64;
        printf("  atomic pack (distinct halves): 32-bit %zu / %d words = (1456, 8), 64-bit %zu / %d words = (1456, 0, 8, 1448), guard words still zero at the end: 32-bit %zu / %d, 64-bit %zu / %d\n",
               n - b32, n, n - b64, n, n - g32, n, n - g64, n);
        if (b32 || b64 || bg) fails++;
    }
    printf("  wta: %d/%d crafted cases match cpu_wta (cells with |r-l|=1: %ld, =2: %ld, invalidated: %ld)\n", nok, ncase, n_lr1, n_lr2, n_inv);
    printf("  selftest: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 3 : 0;
}

static const char *USAGE =
    "usage: sgm <datadir> <version> [reps>0] [--dump outdir] [--block 32..256, multiple of 32] [--lanes 8|16|32] [--noref]\n"
    "  --dump outdir: a missing or empty directory outside the input's parent and outside any dataset; files are only created, never overwritten\n"
    "       sgm selftest\n"
    "  the three reference disparities (disp_left/right/final.i16) must exist in datadir unless --noref;\n"
    "  --dumpS path (GPU S versions, not with --dump): write only S (u16) of the last timed run to a new file or an existing FIFO\n"
    "  --stress K (S versions): after timing, K more aggregations with the direction list in forward / reversed / rotated order,\n"
    "    each compared bit for bit with the timed S;  --neg skip|dup|nozero (S versions): deliberately wrong pipeline for negative tests\n"
    "  exit 0 = ran and matched (or --noref), 3 = mismatch, 64 = bad arguments / unsupported, 1 = bad input files\n";

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "selftest")) return selftest();
    if (argc < 3) { fputs(USAGE, stderr); return 64; }
    std::string dir = argv[1], ver = argv[2], dump; int reps = 20, bs = 256, lanes = 0, stress = 0; bool noref = false, reps_given = false; std::string neg, dumpS;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--dump") && i + 1 < argc) dump = argv[++i];
        else if (!strcmp(argv[i], "--block") && i + 1 < argc) { if (!parse_int(argv[++i], bs)) { fputs(USAGE, stderr); return 64; } }
        else if (!strcmp(argv[i], "--lanes") && i + 1 < argc) { if (!parse_int(argv[++i], lanes)) { fputs(USAGE, stderr); return 64; } }
        else if (!strcmp(argv[i], "--noref")) noref = true;
        else if (!strcmp(argv[i], "--dumpS") && i + 1 < argc) dumpS = argv[++i];
        else if (!strcmp(argv[i], "--stress") && i + 1 < argc) { if (!parse_int(argv[++i], stress) || stress < 0) { fputs(USAGE, stderr); return 64; } }
        else if (!strcmp(argv[i], "--neg") && i + 1 < argc) { neg = argv[++i]; if (neg != "skip" && neg != "dup" && neg != "nozero") { fputs(USAGE, stderr); return 64; } }
        else if (!parse_int(argv[i], reps)) { fprintf(stderr, "unknown argument %s\n%s", argv[i], USAGE); return 64; }
        else reps_given = true;
    }
    if (reps <= 0) { fprintf(stderr, "reps must be > 0\n"); return 64; }
    if (bs < 32 || bs > 256 || bs % 32) { fprintf(stderr, "--block must be a multiple of 32 in [32, 256]\n"); return 64; }
    if (lanes && lanes != 8 && lanes != 16 && lanes != 32) { fprintf(stderr, "--lanes must be 8, 16 or 32\n"); return 64; }
    if (!dump.empty() && !dumpS.empty()) { fprintf(stderr, "--dump and --dumpS are mutually exclusive\n"); return 64; }
    int dumpSfd = -1;
    // REVIEW_FIXES2 P2-1: outputs are opened only after arguments, version and inputs were accepted (open_outputs below)
    auto open_outputs = [&]() {
        if (dump.empty() && dumpS.empty()) return;
        char rd[4096]; if (!realpath(dir.c_str(), rd)) { fprintf(stderr, "cannot resolve data directory %s\n", dir.c_str()); exit(64); }
        g_in = rd; size_t k = g_in.rfind('/'); g_coll = k == 0 ? "/" : g_in.substr(0, k);
        if (g_coll == "/") { fprintf(stderr, "the input %s sits directly under /, so no output location is outside its collection; refusing\n", rd); exit(64); }
        if (!dump.empty()) g_dumpfd = open_dump_dir(dump);
        if (!dumpS.empty()) { signal(SIGPIPE, SIG_IGN); dumpSfd = open_dumpS(dumpS); }   // a reader that quits early -> EPIPE -> "write failed", rc 1
    };
    int W, H, D, mP1, mP2;
    {
        auto m = readf(dir + "/meta.txt"); m.push_back(0);
        if (sscanf(m.data(), "%d %d %d %d %d", &W, &H, &D, &mP1, &mP2) != 5) { fprintf(stderr, "meta.txt needs: W H D P1 P2\n"); return 1; }
    }
    if (W <= 0 || H <= 0 || (long long)W * H > (1ll << 30)) { fprintf(stderr, "bad size %dx%d\n", W, H); return 1; }
    if (D < 4 || D > 256 || D % 4) { fprintf(stderr, "need 4 <= D <= 256 and D %% 4 == 0 (got %d)\n", D); return 64; }
    if (mP1 != P1 || mP2 != P2) { fprintf(stderr, "meta penalties %d %d differ from the compiled P1=%d P2=%d\n", mP1, mP2, P1, P2); return 1; }
    auto L8 = readf(dir + "/left.u8"), R8 = readf(dir + "/right.u8");
    size_t N = (size_t)W * H, ND = N * D;
    if (L8.size() != N || R8.size() != N) { fprintf(stderr, "left/right.u8 must be %zu bytes (got %zu, %zu)\n", N, L8.size(), R8.size()); return 1; }
    // references: all three required (unless --noref), each exactly N int16
    const char *nm[3] = {"disp_left", "disp_right", "disp_final"};
    std::vector<char> ref[3];
    if (!noref)
        for (int k = 0; k < 3; k++) {
            ref[k] = readf(dir + "/" + nm[k] + ".i16", false);
            if (ref[k].size() != N * 2) { fprintf(stderr, "reference %s.i16 missing or not %zu bytes (got %zu); use --noref to only generate\n", nm[k], N * 2, ref[k].size()); return 1; }
        }
    auto tr = readf(dir + "/truth.f32", false);
    if (!tr.empty() && tr.size() != N * 4) { fprintf(stderr, "truth.f32 must be %zu bytes (got %zu)\n", N * 4, tr.size()); return 1; }
    std::vector<int16_t> hl(N), hr(N), hf(N);
    printf("data %s  %dx%dx%d  cells %.1fM  version %s\n", dir.c_str(), W, H, D, ND / 1e6, ver.c_str());

    if (ver == "cpu") {
        if (stress || !neg.empty() || !dumpS.empty()) { fprintf(stderr, "--stress / --neg / --dumpS only apply to the GPU S versions\n"); return 64; }
        open_outputs();
        CpuOut o; using clk = std::chrono::steady_clock; auto t = clk::now();
        cpu_sgm((const u8 *)L8.data(), (const u8 *)R8.data(), W, H, D, o);
        double tot = std::chrono::duration<double, std::milli>(clk::now() - t).count();
        int th = 1;
#ifdef _OPENMP
        th = omp_get_max_threads();
#endif
        // first run is "cold" (allocates and page-faults the C, S, census buffers)
        printf("cpu threads %d  census %.1f  cost %.1f  agg %.1f  wta+lr %.1f  total %.1f ms  (cold, first run)\n", th, o.ms_census, o.ms_cost, o.ms_agg, o.ms_wta, tot);
        if (reps_given) {
            // warm runs: buffers keep their capacity, so this is the reference implementation's time on host input -> host disparities
            std::vector<double> tt, tc, tk, ta, tw;
            for (int i = 0; i < reps; i++) {
                t = clk::now(); cpu_sgm((const u8 *)L8.data(), (const u8 *)R8.data(), W, H, D, o);
                tt.push_back(std::chrono::duration<double, std::milli>(clk::now() - t).count());
                tc.push_back(o.ms_census); tk.push_back(o.ms_cost); ta.push_back(o.ms_agg); tw.push_back(o.ms_wta);
            }
            std::vector<double> s = tt; std::sort(s.begin(), s.end());
            printf("cpu threads %d  census %.1f  cost %.1f  agg %.1f  wta+lr %.1f  total %.1f ms (min %.1f max %.1f, n=%d, warm)\n", th, median(tc), median(tk), median(ta), median(tw), median(tt), s.front(), s.back(), reps);
            printf("  samples total ms:"); for (double v : tt) printf(" %.1f", v); printf("\n");
        }
        hl = o.l; hr = o.r; hf = o.f;
        if (!dump.empty()) {
            dumpw(std::string("C.u8"), o.C.data(), ND); dumpw(std::string("S.u16"), o.S.data(), ND * 2);
            dumpw(std::string("census_left.u64"), o.cl.data(), N * 8); dumpw(std::string("census_right.u64"), o.cr.data(), N * 8);
        }
    } else {
        Cfg c; if (!cfg_of(ver, c)) { fprintf(stderr, "unknown version %s\n", ver.c_str()); return 64; }
        // group shape: G lanes x 4Q disparities, G*4Q >= D
        int G, Q; group_shape(D, G, Q);
        if ((stress || !neg.empty() || !dumpS.empty()) && c.out == 1) { fprintf(stderr, "--stress / --neg / --dumpS only apply to the S versions\n"); return 64; }
        AggFn agg = G == 16 ? pick_agg<16, 1>(c.onfly, c.simd, c.out) : Q == 1 ? pick_agg<32, 1>(c.onfly, c.simd, c.out) : pick_agg<32, 2>(c.onfly, c.simd, c.out);
        if (!agg) { printf("  UNSUPPORTED: no aggregation kernel for %s\n", c.name.c_str()); return 64; }
        int aG = G;                                     // lanes per path in the aggregation kernel
        if (c.kern == 1) {
            if (lanes == 0) lanes = c.lanes;
            if (lanes) aG = lanes;
            int aQ = (D + 4 * aG - 1) / (4 * aG);
            agg = c.vec ? pick_h2_vec(aG, aQ, c.vec) : c.minb > 1 ? pick_h2_minb(aG, aQ, c.minb) : pick_h2_any(aG, aQ, c.onfly, c.pf);
            if (!agg) { printf("  UNSUPPORTED: no aggregation kernel for %d lanes x Q=%d (D=%d)\n", aG, aQ, D); return 64; }
            printf("  aggregation: %d lanes x %d disparities per path\n", aG, 4 * aQ);
        } else if (lanes) { fprintf(stderr, "--lanes only applies to the half2 versions (W5..W7)\n"); return 64; }
        open_outputs();
        size_t bytes = 0, mem_base, mem_tot, mem_run;
        CK(cudaFree(0)); CK(cudaMemGetInfo(&mem_base, &mem_tot));   // baseline after context creation, before any allocation
        auto dmal = [&](void **p, size_t n) { CK(cudaMalloc(p, n)); bytes += n; };
        u8 *dA, *dB, *dLr = nullptr; u64 *dcl, *dcr; u32 *dC = nullptr; u16 *dS = nullptr; int16_t *dl, *dr, *df;
        dmal((void **)&dA, N); dmal((void **)&dB, N); dmal((void **)&dcl, N * 8); dmal((void **)&dcr, N * 8);
        if (!c.onfly) dmal((void **)&dC, ND);
        if (c.out != 1) dmal((void **)&dS, ND * 2); else dmal((void **)&dLr, ND * 8);   // S versions (W0, W1, W9) hold only S
        if (dS && neg == "nozero") CK(cudaMemset(dS, 1, ND * 2));   // REVIEW_FIXES P2-1: the negative test starts from a known S (every u16 = 0x0101), never from uninitialised memory
        dmal((void **)&dl, N * 2); dmal((void **)&dr, N * 2); dmal((void **)&df, N * 2);
        CK(cudaMemcpy(dA, L8.data(), N, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dB, R8.data(), N, cudaMemcpyHostToDevice));
        size_t wsm = W * 4 + W * 2 + 16;
        int dev; cudaDeviceProp prop; CK(cudaGetDevice(&dev)); CK(cudaGetDeviceProperties(&prop, dev));
        if (wsm > prop.sharedMemPerBlockOptin) { printf("  UNSUPPORTED: WTA needs %zu bytes of shared memory per block (max %zu)\n", wsm, (size_t)prop.sharedMemPerBlockOptin); return 64; }
        WL wtaf = pick_wta(G, Q);
        if (wsm > 48 * 1024) {
            const void *k1 = G == 16 ? (const void *)wta_kernel<16, 1, true> : Q == 1 ? (const void *)wta_kernel<32, 1, true> : (const void *)wta_kernel<32, 2, true>;
            const void *k2 = G == 16 ? (const void *)wta_kernel<16, 1, false> : Q == 1 ? (const void *)wta_kernel<32, 1, false> : (const void *)wta_kernel<32, 2, false>;
            CK(cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)wsm));
            CK(cudaFuncSetAttribute(k2, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)wsm));
        }
        cudaStream_t st[8]; for (int i = 0; i < 8; i++) CK(cudaStreamCreateWithFlags(&st[i], cudaStreamNonBlocking));
        cudaEvent_t ev[6], evs[8]; for (auto &e : ev) CK(cudaEventCreate(&e)); for (auto &e : evs) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        const int ppb = bs / aG;                        // >= 1: bs is a multiple of 32 and aG <= 32
        AggArgs base{}; base.W = W; base.H = H; base.D = D; base.C = dC; base.cl = dcl; base.cr = dcr; base.S = dS; base.Lr = dLr;
        auto args_for = [&](std::vector<int> ds, int &blocks) {
            AggArgs a = base; a.ndir = ds.size(); blocks = 0;
            for (int i = 0; i < (int)ds.size(); i++) { a.dirs[i] = ds[i]; a.blk_off[i] = blocks; blocks += (npaths_h(ds[i], W, H) + ppb - 1) / ppb; }
            a.blk_off[ds.size()] = blocks; return a;
        };
        // direction list; --neg skip drops direction 7, --neg dup runs direction 0 once more in an extra launch
        // (AggArgs holds at most 8 directions, and its layout is kept as in the frozen build)
        std::vector<int> all8 = {0, 1, 2, 3, 4, 5, 6, 7};
        if (neg == "skip") all8.pop_back();
        auto run = [&]() {
            CK(cudaEventRecord(ev[0]));
            dim3 cg((W + 127) / 128, H);
            census_kernel<<<cg, 128>>>(dA, W, H, dcl); census_kernel<<<cg, 128>>>(dB, W, H, dcr);
            CK(cudaEventRecord(ev[1]));
            if (!c.onfly) { size_t n = ND / 4; cost_kernel<<<(unsigned)((n + 255) / 256), 256>>>(dcl, dcr, W, H, D, dC); }
            CK(cudaEventRecord(ev[2]));
            if (c.out != 1 && neg != "nozero") CK(cudaMemsetAsync(dS, 0, ND * 2));   // same stream as the aggregation and WTA
            CK(cudaEventRecord(ev[3]));
            int blocks;
            if (c.conc == 0) for (int r : all8) { AggArgs a = args_for({r}, blocks); agg(a, blocks, bs, 0); }
            else if (c.conc == 1) { AggArgs a = args_for(all8, blocks); agg(a, blocks, bs, 0); }
            else {
                CK(cudaEventRecord(evs[0]));
                for (int r = 0; r < 8; r++) { CK(cudaStreamWaitEvent(st[r], evs[0])); AggArgs a = args_for({r}, blocks); agg(a, blocks, bs, st[r]); }
                for (int r = 0; r < 8; r++) { CK(cudaEventRecord(evs[r], st[r])); CK(cudaStreamWaitEvent(0, evs[r])); }
            }
            if (neg == "dup") { AggArgs a = args_for({0}, blocks); agg(a, blocks, bs, 0); }
            CK(cudaEventRecord(ev[4]));
            wtaf(c.out != 1, H, bs, wsm, dS, dLr, W, D, dl, dr, df);
            CK(cudaEventRecord(ev[5]));
        };
        for (int i = 0; i < 5; i++) run();
        CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
        CK(cudaMemGetInfo(&mem_run, &mem_tot));        // same method as bench/libsgm_bench.cpp (includes streams/events, page rounding)
        std::vector<double> tt, tc, tk, ta, tw;
        for (int i = 0; i < reps; i++) {
            run(); CK(cudaEventSynchronize(ev[5]));
            float a, b2, c2, d2, e2;
            CK(cudaEventElapsedTime(&a, ev[0], ev[5])); CK(cudaEventElapsedTime(&b2, ev[0], ev[1])); CK(cudaEventElapsedTime(&c2, ev[1], ev[3]));
            CK(cudaEventElapsedTime(&d2, ev[3], ev[4])); CK(cudaEventElapsedTime(&e2, ev[4], ev[5]));
            tt.push_back(a); tc.push_back(b2); tk.push_back(c2); ta.push_back(d2); tw.push_back(e2);
        }
        CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
        std::vector<double> s = tt; std::sort(s.begin(), s.end());
        double agg_ms = median(ta);
        printf("gpu %s  census %.3f  cost/memset %.3f  agg %.3f  wta+lr %.3f  total %.3f ms (min %.3f max %.3f, n=%d)  agg %.1f Gcell-upd/s  device %.3f GB\n",
               c.name.c_str(), median(tc), median(tk), agg_ms, median(tw), median(tt), s.front(), s.back(), reps, 8.0 * ND / (agg_ms * 1e-3) / 1e9, bytes / 1e9);
        printf("  samples total ms:"); for (double v : tt) printf(" %.3f", v); printf("\n");
        printf("  memory: requested %.4f GB (%.2f bytes/cell + %.1f bytes/pixel); cudaMemGetInfo from baseline after warm-up %.4f GB\n",
               bytes / 1e9, (double)(c.onfly ? 0 : 1) + (c.out == 1 ? 8 : 2), (double)(bytes - (c.onfly ? 0 : ND) - (c.out == 1 ? 8 : 2) * ND) / N, (mem_base - mem_run) / 1e9);
        CK(cudaMemcpy(hl.data(), dl, N * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hr.data(), dr, N * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hf.data(), df, N * 2, cudaMemcpyDeviceToHost));
        if (dumpSfd >= 0) {   // S of the last timed run only (motofull's 3 GB goes to a FIFO read by a hashing process)
            std::vector<u16> h(ND); CK(cudaMemcpy(h.data(), dS, ND * 2, cudaMemcpyDeviceToHost)); write_all(dumpSfd, h.data(), ND * 2, dumpS); dumpSfd = -1;
        }
        if (stress) {
            // REVIEW_NEXT P1-3: repeat the real aggregation with other direction orders; every S must equal the timed run's S
            std::vector<u16> s0(ND), s1(ND); CK(cudaMemcpy(s0.data(), dS, ND * 2, cudaMemcpyDeviceToHost));
            int bad = 0;
            for (int i = 0; i < stress; i++) {
                std::vector<int> ord = all8;
                if (i % 3 == 1) std::reverse(ord.begin(), ord.end());
                else if (i % 3 == 2) std::rotate(ord.begin(), ord.begin() + (i / 3) % ord.size(), ord.end());
                CK(cudaMemsetAsync(dS, 0, ND * 2)); int blocks;
                if (c.conc == 0) for (int r : ord) { AggArgs a = args_for({r}, blocks); agg(a, blocks, bs, 0); }
                else { AggArgs a = args_for(ord, blocks); agg(a, blocks, bs, 0); }
                CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
                CK(cudaMemcpy(s1.data(), dS, ND * 2, cudaMemcpyDeviceToHost));
                if (s1 != s0) { bad++; size_t k = 0; while (s1[k] == s0[k]) k++; printf("  STRESS MISMATCH run %d order", i); for (int r : ord) printf(" %d", r); printf(": first cell %zu d %zu\n", k / D, k % D); }
            }
            printf("  stress: %d / %d repeated aggregations (forward, reversed, rotated direction lists) give the timed S bit for bit\n", stress - bad, stress);
            if (bad) return 3;
        }
        // end-to-end (warm): one host wall clock from two decoded grey images in pinned host memory, through upload,
        // every kernel, and download of the final (left-right checked) disparity, until the host can read it.
        // Allocation, context creation, file I/O and the verification downloads (left/right maps) are outside.
        {
            u8 *hA, *hB; int16_t *hF;
            CK(cudaMallocHost(&hA, N)); CK(cudaMallocHost(&hB, N)); CK(cudaMallocHost(&hF, N * 2));
            memcpy(hA, L8.data(), N); memcpy(hB, R8.data(), N);
            using clk = std::chrono::steady_clock; std::vector<double> te;
            for (int i = 0; i < 5 + reps; i++) {
                auto t0 = clk::now();
                CK(cudaMemcpyAsync(dA, hA, N, cudaMemcpyHostToDevice, 0)); CK(cudaMemcpyAsync(dB, hB, N, cudaMemcpyHostToDevice, 0));
                run();
                CK(cudaMemcpyAsync(hF, df, N * 2, cudaMemcpyDeviceToHost, 0)); CK(cudaStreamSynchronize(0));
                if (i >= 5) te.push_back(std::chrono::duration<double, std::milli>(clk::now() - t0).count());
            }
            CK(cudaGetLastError());
            if (memcmp(hF, hf.data(), N * 2)) { printf("  MISMATCH: end-to-end run gave a different final disparity\n"); return 3; }
            std::vector<double> se = te; std::sort(se.begin(), se.end());
            printf("  e2e %s  pinned host images -> final disparity on host: %.3f ms (min %.3f max %.3f, n=%d)\n", c.name.c_str(), median(te), se.front(), se.back(), reps);
            printf("  samples e2e ms:"); for (double v : te) printf(" %.3f", v); printf("\n");
            CK(cudaFreeHost(hA)); CK(cudaFreeHost(hB)); CK(cudaFreeHost(hF));
        }
        if (!dump.empty()) {
            { std::vector<u64> h(N); CK(cudaMemcpy(h.data(), dcl, N * 8, cudaMemcpyDeviceToHost)); dumpw(std::string("census_left.u64"), h.data(), N * 8);
              CK(cudaMemcpy(h.data(), dcr, N * 8, cudaMemcpyDeviceToHost)); dumpw(std::string("census_right.u64"), h.data(), N * 8); }
            if (dLr) { std::vector<u8> h(ND); for (int r = 0; r < 8; r++) { CK(cudaMemcpy(h.data(), dLr + r * ND, ND, cudaMemcpyDeviceToHost)); dumpw(std::string("L_") + DNAME[r] + ".u8", h.data(), ND); } }
            if (dS) {
                std::vector<u16> timed(ND); CK(cudaMemcpy(timed.data(), dS, ND * 2, cudaMemcpyDeviceToHost));
                dumpw(std::string("S.u16"), timed.data(), ND * 2);
                {
                    // S versions: re-run the 8 directions one at a time and difference the S snapshots,
                    // so each direction's L can be checked on its own (a plain S check can hide two errors that cancel).
                    // W9 (one launch): the timed S above came from the real concurrent run; this re-run uses the same atomic kernel.
                    CK(cudaMemset(dS, 0, ND * 2)); std::vector<u16> prev(ND, 0), cur(ND); std::vector<u8> Lh(ND);
                    for (int r = 0; r < 8; r++) {
                        int blocks; AggArgs a = args_for({r}, blocks); agg(a, blocks, bs, 0); CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
                        CK(cudaMemcpy(cur.data(), dS, ND * 2, cudaMemcpyDeviceToHost));
                        for (size_t i = 0; i < ND; i++) {
                            int v = (int)cur[i] - (int)prev[i];
                            if (v < 0 || v > 255) { fprintf(stderr, "S snapshot difference out of u8 range at %zu, direction %s\n", i, DNAME[r]); return 3; }
                            Lh[i] = (u8)v;
                        }
                        dumpw(std::string("L_") + DNAME[r] + ".u8", Lh.data(), ND); prev.swap(cur);
                    }
                    if (prev != timed) { printf("  MISMATCH S: snapshot run differs from the timed run\n"); return 3; }
                }
            }
            if (dC) { std::vector<u8> h(ND); CK(cudaMemcpy(h.data(), dC, ND, cudaMemcpyDeviceToHost)); dumpw(std::string("C.u8"), h.data(), ND); }
        }
    }
    if (!dump.empty()) { dumpw(std::string("disp_left.i16"), hl.data(), N * 2); dumpw(std::string("disp_right.i16"), hr.data(), N * 2); dumpw(std::string("disp_final.i16"), hf.data(), N * 2); }
    // compare with the reference disparities (read before anything was written), and report quality against ground truth
    std::vector<int16_t> *mine[3] = {&hl, &hr, &hf};
    int ok = 1;
    if (!noref)
        for (int k = 0; k < 3; k++) {
            const int16_t *g = (const int16_t *)ref[k].data(); size_t bad = 0, first = N;
            for (size_t i = 0; i < N; i++) if (g[i] != (*mine[k])[i]) { if (first == N) first = i; bad++; }
            if (bad) { ok = 0; printf("  MISMATCH %s: %zu / %zu differ, first x=%zu y=%zu ref %d got %d\n", nm[k], bad, N, first % W, first / W, g[first], (*mine[k])[first]); }
        }
    if (!tr.empty()) {
        const float *g = (const float *)tr.data(); size_t n = 0, b2 = 0, nk = 0, bk = 0;
        for (size_t i = 0; i < N; i++) if (g[i] > 0) { n++; if (fabsf(hl[i] - g[i]) > 2) b2++; if (hf[i] >= 0) { nk++; if (fabsf(hf[i] - g[i]) > 2) bk++; } }
        printf("  quality: bad-2px %.2f%% (left WTA, |d - truth| > 2, %zu px with truth > 0); after L-R check kept %.1f%%, bad among kept %.2f%%\n", 100.0 * b2 / std::max<size_t>(n, 1), n, 100.0 * nk / std::max<size_t>(n, 1), 100.0 * bk / std::max<size_t>(nk, 1));
    }
    printf("  check: %s\n", noref ? "skipped (--noref)" : ok ? "ALL MATCH reference disparities (3/3 files)" : "FAIL");
    return noref || ok ? 0 : 3;
}
