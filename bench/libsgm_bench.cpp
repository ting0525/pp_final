// Time libSGM (commit e4c669b) on our raw inputs: same P1/P2, 8 paths, 9x7 census (plain as ours, or symmetric),
// LR max diff 1, uniqueness 1.0 (in winner_takes_all.cu the test is cost*1.0 >= best, always true: off), no subpixel.
// libSGM always runs its median filter on both maps and invalidates pixels whose left intensity is 0 (check_consistency.cu).
// usage: libsgm_bench <datadir> [reps=20] [sym]
// Timing: (1) device: events around execute() on the legacy default stream (its 8 path streams are blocking streams,
//         created and host-synchronised inside every execute); (2) e2e: one host wall clock from pinned host images,
//         upload, execute, download of the 16-bit disparity, as in our sgm e2e line.
// Memory: cudaMemGetInfo at a baseline taken after context creation and BEFORE any allocation, then after our external
//         buffers (2 images + output), after construction, after the first execute, and the lowest free value seen after
//         every later execute; transient allocations inside one execute would not be visible.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cmath>
#include <string>
#include <chrono>
#include <cstdint>
#include <cuda_runtime.h>
#include <libsgm.h>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(2); } } while (0)
static std::vector<char> readf(const std::string &p) { std::vector<char> v; FILE *f = fopen(p.c_str(), "rb"); if (!f) return v; fseek(f, 0, SEEK_END); v.resize(ftell(f)); fseek(f, 0, SEEK_SET); if (fread(v.data(), 1, v.size(), f)) {} fclose(f); return v; }
static double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: libsgm_bench <datadir> [reps=20] [sym]\n"); return 64; }
    std::string d = argv[1]; int reps = argc > 2 ? atoi(argv[2]) : 20; bool sym = argc > 3 && !strcmp(argv[3], "sym");
    if (reps <= 0 || (argc > 3 && !sym)) { fprintf(stderr, "bad arguments\n"); return 64; }
    int W, H, D; { auto m = readf(d + "/meta.txt"); m.push_back(0); if (sscanf(m.data(), "%d %d %d", &W, &H, &D) != 3) { fprintf(stderr, "bad meta\n"); return 1; } }
    if (D != 64 && D != 128 && D != 256) { printf("libSGM needs D in {64,128,256}\n"); return 64; }
    size_t N = (size_t)W * H;
    auto a = readf(d + "/left.u8"), b = readf(d + "/right.u8");
    if (a.size() != N || b.size() != N) { fprintf(stderr, "bad input sizes\n"); return 1; }
    CK(cudaFree(0));                                        // create the context first
    size_t fb, tot; CK(cudaMemGetInfo(&fb, &tot));
    void *dA, *dB, *dO; CK(cudaMalloc(&dA, N)); CK(cudaMalloc(&dB, N)); CK(cudaMalloc(&dO, N * 2));
    size_t fe; CK(cudaMemGetInfo(&fe, &tot));
    CK(cudaMemcpy(dA, a.data(), N, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dB, b.data(), N, cudaMemcpyHostToDevice));
    sgm::StereoSGM::Parameters p(10, 120, 1.0f, false, sgm::PathType::SCAN_8PATH, 0, 1, sym ? sgm::CensusType::SYMMETRIC_CENSUS_9x7 : sgm::CensusType::CENSUS_9x7);
    sgm::StereoSGM s(W, H, D, 8, 16, sgm::EXECUTE_INOUT_CUDA2CUDA, p);
    size_t fc; CK(cudaMemGetInfo(&fc, &tot));
    s.execute(dA, dB, dO); CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
    size_t f1; CK(cudaMemGetInfo(&f1, &tot)); size_t fmin = f1;
    for (int i = 0; i < 5; i++) s.execute(dA, dB, dO);
    CK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); std::vector<double> t;
    for (int i = 0; i < reps; i++) {
        CK(cudaEventRecord(e0)); s.execute(dA, dB, dO); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); t.push_back(ms);
        size_t f; CK(cudaMemGetInfo(&f, &tot)); fmin = std::min(fmin, f);
    }
    CK(cudaGetLastError());
    std::vector<uint16_t> disp(N); CK(cudaMemcpy(disp.data(), dO, N * 2, cudaMemcpyDeviceToHost));
    // e2e
    uint8_t *hA, *hB; uint16_t *hO; CK(cudaMallocHost(&hA, N)); CK(cudaMallocHost(&hB, N)); CK(cudaMallocHost(&hO, N * 2));
    memcpy(hA, a.data(), N); memcpy(hB, b.data(), N); std::vector<double> te;
    for (int i = 0; i < 5 + reps; i++) {
        auto t0 = std::chrono::steady_clock::now();
        CK(cudaMemcpyAsync(dA, hA, N, cudaMemcpyHostToDevice, 0)); CK(cudaMemcpyAsync(dB, hB, N, cudaMemcpyHostToDevice, 0));
        s.execute(dA, dB, dO);
        CK(cudaMemcpyAsync(hO, dO, N * 2, cudaMemcpyDeviceToHost, 0)); CK(cudaStreamSynchronize(0));
        if (i >= 5) te.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    if (memcmp(hO, disp.data(), N * 2)) { printf("libSGM e2e output differs from the device-timed output\n"); return 3; }
    int inv = s.get_invalid_disparity();
    auto tr = readf(d + "/truth.f32"); size_t n = 0, bad = 0, kept = 0, badk = 0;
    if (tr.size() == N * 4) { const float *gt = (const float *)tr.data(); for (size_t i = 0; i < N; i++) if (gt[i] > 0) { n++; if ((int)(int16_t)disp[i] != inv) { kept++; if (fabsf((float)disp[i] - gt[i]) > 2) badk++; } } }
    (void)bad;
    std::vector<double> st = t; std::sort(st.begin(), st.end()); std::vector<double> se = te; std::sort(se.begin(), se.end());
    printf("libSGM %s census  total %.3f ms (min %.3f max %.3f, n=%d)  e2e %.3f ms (min %.3f max %.3f)\n", sym ? "symmetric" : "plain", med(t), st.front(), st.back(), reps, med(te), se.front(), se.back());
    printf("  memory from baseline (GB): external in/out %.4f, +construction %.4f, after first execute %.4f, lowest free seen %.4f; libSGM own = %.4f\n",
           (fb - fe) / 1e9, (fb - fc) / 1e9, (fb - f1) / 1e9, (fb - fmin) / 1e9, (fe - f1) / 1e9);
    if (n) printf("  quality: kept %.1f%%, bad among kept %.2f%% (|d - truth| > 2, after its median filter)\n", 100.0 * kept / n, 100.0 * badk / std::max<size_t>(kept, 1));
    printf("  samples total ms:"); for (double v : t) printf(" %.3f", v); printf("\n");
    printf("  samples e2e ms:"); for (double v : te) printf(" %.3f", v); printf("\n");
    return 0;
}
