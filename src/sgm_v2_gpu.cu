#include "sgm_gpu_common.cuh"

namespace {

using namespace sgm_gpu_detail;

template <int D>
__device__ __forceinline__ void store_merged_path(std::uint8_t* sh_L, std::uint8_t* sh_wmin,
                                                  std::size_t slot, int d, std::uint8_t value) {
    constexpr int NUM_WARPS = D / 32;
    sh_L[slot * D + d] = value;
    const int wmin = warp_min(value);
    if ((d & 31) == 0) {
        sh_wmin[slot * NUM_WARPS + (d >> 5)] = static_cast<std::uint8_t>(wmin);
    }
}

template <int D>
__device__ __forceinline__ std::uint8_t merged_path_step(const std::uint8_t* sh_L,
                                                         const std::uint8_t* sh_wmin,
                                                         std::size_t slot, int d, int cost,
                                                         int P1, int P2) {
    constexpr int NUM_WARPS = D / 32;
    const auto* mins = sh_wmin + slot * NUM_WARPS;
    int m = mins[0];
    #pragma unroll
    for (int w = 1; w < NUM_WARPS; ++w) {
        m = min(m, static_cast<int>(mins[w]));
    }
    const auto* prev = sh_L + slot * D;
    const int p_same = prev[d];
    const int p_m1 = d > 0 ? prev[d - 1] + P1 : INF_PEN;
    const int p_p1 = d + 1 < D ? prev[d + 1] + P1 : INF_PEN;
    const int best = min(min(p_same, m + P2), min(p_m1, p_p1));
    // CPU V0 narrows each path value before aggregation and reuse.
    return static_cast<std::uint8_t>(cost + (best - m));
}

template <int DIR_Y, int D_VAL, int COLS_PAR>
__global__ void sweep_merged_v2_kernel(const std::uint8_t* __restrict__ C,
                                       std::uint16_t* __restrict__ S,
                                       const std::uint8_t* __restrict__ Lold,
                                       std::uint8_t* __restrict__ Lnew,
                                       int W, int H, int y0, int K_actual, int Wb, int P1, int P2) {
    static_assert(DIR_Y == 1 || DIR_Y == -1);
    static_assert(D_VAL % 32 == 0 && D_VAL * COLS_PAR == 512);
    const int d = static_cast<int>(threadIdx.x);
    const int c = static_cast<int>(threadIdx.y);
    const int a = static_cast<int>(blockIdx.x) * Wb;
    const int b = a + min(W - a, Wb);
    const int span = Wb + 2 * K_actual;
    const int origin = a - K_actual;

    extern __shared__ std::uint8_t smem[];
    // Both arrays use the same [buffer][local column][direction] slot.
    auto* sh_L = smem;
    auto* sh_wmin = sh_L + static_cast<std::size_t>(2) * span * 3 * D_VAL;

    if (y0 > 0) {
        const int lx_lo = max(0, origin) - origin;
        const int lx_hi = a + min(W - a, Wb + K_actual) - origin;
        for (int lx = lx_lo + c; lx < lx_hi; lx += COLS_PAR) {
            const int gx = origin + lx;
            #pragma unroll
            for (int dir = 0; dir < 3; ++dir) {
                const auto global_slot = static_cast<std::size_t>(gx) * 3 + dir;
                const auto shared_slot = static_cast<std::size_t>(lx) * 3 + dir;
                store_merged_path<D_VAL>(sh_L, sh_wmin, shared_slot, d, Lold[global_slot * D_VAL + d]);
            }
        }
        __syncthreads();
    }

    for (int k = 0; k < K_actual; ++k) {
        const int prev_b = k & 1;
        const int cur_b = prev_b ^ 1;
        const int y_cur = DIR_Y > 0 ? y0 + k : (H - 1 - y0) - k;
        const bool first_row = y0 == 0 && k == 0;
        const bool last_in_batch = k + 1 == K_actual;
        // The previous row's halo is one column wider on each side.
        const int r = K_actual - 1 - k;
        const int lx_lo = max(0, a - r) - origin;
        const int lx_hi = b + min(W - b, r) - origin;
        const auto prev_row = static_cast<std::size_t>(prev_b) * span;
        const auto cur_row = static_cast<std::size_t>(cur_b) * span;
        for (int lx = lx_lo + c; lx < lx_hi; lx += COLS_PAR) {
            const int gx = origin + lx;
            const auto offset = (static_cast<std::size_t>(y_cur) * W + gx) * D_VAL + d;
            const auto cost = C[offset];
            std::uint8_t curL[3] = {cost, cost, cost};
            if (!first_row) {
                curL[0] = merged_path_step<D_VAL>(sh_L, sh_wmin, (prev_row + lx) * 3, d, cost, P1, P2);
                if (gx > 0) {
                    curL[1] = merged_path_step<D_VAL>(sh_L, sh_wmin, (prev_row + (lx - 1)) * 3 + 1,
                                                      d, cost, P1, P2);
                }
                if (gx < W - 1) {
                    curL[2] = merged_path_step<D_VAL>(sh_L, sh_wmin, (prev_row + (lx + 1)) * 3 + 2,
                                                      d, cost, P1, P2);
                }
            }
            if (gx >= a && gx < b) {
                S[offset] += static_cast<std::uint16_t>(curL[0] + curL[1] + curL[2]);
            }

            if (!last_in_batch) {
                const auto cur_slot = (cur_row + lx) * 3;
                #pragma unroll
                for (int dir = 0; dir < 3; ++dir) {
                    store_merged_path<D_VAL>(sh_L, sh_wmin, cur_slot + dir, d, curL[dir]);
                }
            } else if (y0 + K_actual < H) {
                // The last row has no halo, so each column has exactly one writer.
                const auto global_slot = static_cast<std::size_t>(gx) * 3;
                #pragma unroll
                for (int dir = 0; dir < 3; ++dir) {
                    Lnew[(global_slot + dir) * D_VAL + d] = curL[dir];
                }
            }
        }
        if (!last_in_batch) {
            __syncthreads();
        }
    }
}

template <int D>
constexpr std::size_t merged_smem_bytes(int Wb, int K_actual) {
    const auto span = static_cast<std::size_t>(Wb) + static_cast<std::size_t>(2) * K_actual;
    return 2 * span * 3 * (D + D / 32);
}

template <int DIR_Y, int D, int COLS_PAR>
void launch_merged_sweep(const std::uint8_t* C, std::uint16_t* S, std::uint8_t* Lold,
                         std::uint8_t* Lnew, int W, int H, int K, int Wb, int P1, int P2) {
    const dim3 grid((W - 1) / Wb + 1);
    const dim3 block(D, COLS_PAR);
    for (int y0 = 0; y0 < H;) {
        const int K_actual = std::min(K, H - y0);
        sweep_merged_v2_kernel<DIR_Y, D, COLS_PAR><<<grid, block, merged_smem_bytes<D>(Wb, K_actual)>>>(
            C, S, Lold, Lnew, W, H, y0, K_actual, Wb, P1, P2);
        CUDA_CHECK(cudaGetLastError());
        std::swap(Lold, Lnew);
        y0 += K_actual;
    }
}

template <int D>
void run_v2(const GrayImage& left, const GrayImage& right, const SgmParams& params,
            SgmOutputs* out, const GpuBenchConfig& cfg, GpuBenchResult& res) {
    constexpr int COLS_PAR = 512 / D;
    const std::size_t pixels = validate_image_sizes(left, right);
    const int W = left.width;
    const int H = left.height;
    const auto smem_bytes = merged_smem_bytes<D>(cfg.Wb, std::min(cfg.K, H));
    int dev = 0;
    int max_optin = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    if (smem_bytes > static_cast<std::size_t>(max_optin)) {
        throw std::runtime_error("V2 merged sweep requests " + std::to_string(smem_bytes) +
                                 " bytes of shared memory per block, device maximum is " +
                                 std::to_string(max_optin) + " bytes");
    }
    if (smem_bytes > 48 * 1024) {
        const int bytes = static_cast<int>(smem_bytes);
        CUDA_CHECK(cudaFuncSetAttribute(sweep_merged_v2_kernel<1, D, COLS_PAR>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
        CUDA_CHECK(cudaFuncSetAttribute(sweep_merged_v2_kernel<-1, D, COLS_PAR>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    }

    const auto boundary_count = static_cast<std::size_t>(W) * 3 * D;
    const DeviceBuffer<std::uint8_t> d_Lold(boundary_count), d_Lnew(boundary_count);
    auto launch_vert_diag = [&](const std::uint8_t* C, std::uint16_t* S, int P1, int P2) {
        launch_merged_sweep<1, D, COLS_PAR>(C, S, d_Lold.data(), d_Lnew.data(),
                                           W, H, cfg.K, cfg.Wb, P1, P2);
        launch_merged_sweep<-1, D, COLS_PAR>(C, S, d_Lold.data(), d_Lnew.data(),
                                            W, H, cfg.K, cfg.Wb, P1, P2);
    };
    run_gpu_pipeline<std::uint8_t, std::uint16_t, D>(
        left, right, params, out, cfg, res, pixels, d_Lold.bytes() + d_Lnew.bytes(), launch_vert_diag);
}

}  // namespace

void sgm_v2a_gpu(const GrayImage& left, const GrayImage& right, const SgmParams& params,
                 SgmOutputs* out, const GpuBenchConfig& cfg, GpuBenchResult& res) {
    auto single_row = cfg;
    single_row.K = 1;
    sgm_v2b_gpu(left, right, params, out, single_row, res);
}

void sgm_v2b_gpu(const GrayImage& left, const GrayImage& right, const SgmParams& params,
                 SgmOutputs* out, const GpuBenchConfig& cfg, GpuBenchResult& res) {
    if (params.num_paths != 8) {
        throw std::invalid_argument("GPU V2 requires exactly 8 paths");
    }
    if (cfg.K <= 0 || cfg.Wb <= 0) {
        throw std::invalid_argument("GPU V2 requires positive K and Wb");
    }
    validate_iterations(cfg.warmup, cfg.iters);
    validate_penalties(params);
    switch (params.D) {
        case 64: return run_v2<64>(left, right, params, out, cfg, res);
        case 128: return run_v2<128>(left, right, params, out, cfg, res);
        case 256: return run_v2<256>(left, right, params, out, cfg, res);
        default: throw std::invalid_argument("GPU D must be 64, 128, or 256");
    }
}
