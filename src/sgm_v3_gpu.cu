#include "sgm_gpu_merged.cuh"

namespace {

using namespace sgm_gpu_detail;

template <int DIR_Y, int D_VAL, int COLS_PAR>
__global__ void sweep_merged_v3_kernel(const std::uint64_t* __restrict__ censusL,
                                      const std::uint64_t* __restrict__ censusR,
                                      std::uint16_t* __restrict__ S,
                                      const std::uint8_t* __restrict__ Lold,
                                      std::uint8_t* __restrict__ Lnew,
                                      int W, int H, int y0, int K_actual, int Wb, int P1, int P2) {
    extern __shared__ std::uint8_t smem[];
    sweep_merged<DIR_Y, D_VAL, COLS_PAR>(CensusCost{censusL, censusR}, S, Lold, Lnew,
                                       W, H, y0, K_actual, Wb, P1, P2, smem);
}

template <int DIR_Y, int D, int COLS_PAR>
void launch_merged_sweep(const std::uint64_t* censusL, const std::uint64_t* censusR, std::uint16_t* S,
                         std::uint8_t* Lold, std::uint8_t* Lnew, int W, int H, int K, int Wb,
                         int P1, int P2) {
    const dim3 grid((W - 1) / Wb + 1);
    const dim3 block(D, COLS_PAR);
    for (int y0 = 0; y0 < H;) {
        const int K_actual = std::min(K, H - y0);
        sweep_merged_v3_kernel<DIR_Y, D, COLS_PAR><<<grid, block, merged_smem_bytes<D>(Wb, K_actual)>>>(
            censusL, censusR, S, Lold, Lnew, W, H, y0, K_actual, Wb, P1, P2);
        CUDA_CHECK(cudaGetLastError());
        std::swap(Lold, Lnew);
        y0 += K_actual;
    }
}

template <int D>
void run_v3(const GrayImage& left, const GrayImage& right, const SgmParams& params,
            SgmOutputs* out, const GpuBenchConfig& cfg, GpuBenchResult& res) {
    constexpr int COLS_PAR = 512 / D;
    const std::size_t pixels = validate_image_sizes(left, right);
    const int W = left.width;
    const int H = left.height;
    configure_merged_sweep<D>(cfg.K, cfg.Wb, H, sweep_merged_v3_kernel<1, D, COLS_PAR>,
                              sweep_merged_v3_kernel<-1, D, COLS_PAR>, "V3");

    const auto boundary_count = static_cast<std::size_t>(W) * 3 * D;
    const DeviceBuffer<std::uint8_t> d_Lold(boundary_count), d_Lnew(boundary_count);
    auto launch_horiz = [&](const std::uint64_t* censusL, const std::uint64_t* censusR,
                            std::uint16_t* S, int P1, int P2) {
        launch_v3_horiz<D>(censusL, censusR, S, W, H, P1, P2);
    };
    auto launch_vert_diag = [&](const std::uint64_t* censusL, const std::uint64_t* censusR,
                                std::uint16_t* S, int P1, int P2) {
        launch_merged_sweep<1, D, COLS_PAR>(censusL, censusR, S, d_Lold.data(), d_Lnew.data(),
                                           W, H, cfg.K, cfg.Wb, P1, P2);
        launch_merged_sweep<-1, D, COLS_PAR>(censusL, censusR, S, d_Lold.data(), d_Lnew.data(),
                                            W, H, cfg.K, cfg.Wb, P1, P2);
    };
    run_gpu_pipeline<std::uint8_t, std::uint16_t, D, false>(
        left, right, params, out, cfg, res, pixels, d_Lold.bytes() + d_Lnew.bytes(),
        launch_vert_diag, launch_horiz);
}

// 【優化重點：八趟現場重算省記憶體版】不配置匹配成本表 C，直接透過 CensusCost 在聚合迴圈內現場重算成本
template <int D_VAL>
__global__ void aggregate_v1c_path_kernel(const std::uint64_t* __restrict__ censusL,
                                          const std::uint64_t* __restrict__ censusR,
                                          std::uint16_t* __restrict__ S,
                                          int W, int H, int dx, int dy, int P1, int P2) {
    constexpr int NUM_WARPS = D_VAL / 32;
    __shared__ int sh_L[2][D_VAL + 2];
    __shared__ int warp_mins[2][NUM_WARPS];

    const int route = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    const int wid = d / 32;
    const int lane = d % 32;
    int x = dx > 0 ? 0 : W - 1;
    int y = dy > 0 ? 0 : H - 1;
    if (dy == 0) {
        y = route;
    } else if (route < W) {
        x = route;
    } else {
        y = route - W + (dy > 0 ? 1 : 0);
    }

    if (d == 0) {
        sh_L[0][0] = sh_L[1][0] = INF_PEN;
        sh_L[0][D_VAL + 1] = sh_L[1][D_VAL + 1] = INF_PEN;
    }

    const CensusCost cost_at{censusL, censusR};
    auto row = static_cast<std::size_t>(y) * W;
    auto offset = (row + x) * D_VAL + d;
    int curL = cost_at(row, x, d, offset);
    S[offset] += static_cast<std::uint16_t>(curL);
    sh_L[0][d + 1] = curL;
    int reduced = warp_min(curL);
    if (lane == 0) {
        warp_mins[0][wid] = reduced;
    }
    __syncthreads();

    int prev_b = 0;
    for (x += dx, y += dy; x >= 0 && x < W && y >= 0 && y < H; x += dx, y += dy) {
        const int cur_b = prev_b ^ 1;
        int m = warp_mins[prev_b][0];
        #pragma unroll
        for (int w = 1; w < NUM_WARPS; ++w) {
            m = min(m, warp_mins[prev_b][w]);
        }
        const int p_same = sh_L[prev_b][d + 1];
        const int p_m1 = sh_L[prev_b][d] + P1;
        const int p_p1 = sh_L[prev_b][d + 2] + P1;
        const int best = min(min(p_same, m + P2), min(p_m1, p_p1));
        row = static_cast<std::size_t>(y) * W;
        offset = (row + x) * D_VAL + d;
        // 現場呼叫 CensusCost（__ldg + __popcll）算出當前格匹配成本，完全不碰大表 C
        const int cur_cost = cost_at(row, x, d, offset);
        curL = static_cast<std::uint8_t>(cur_cost + (best - m));
        S[offset] += static_cast<std::uint16_t>(curL);
        sh_L[cur_b][d + 1] = curL;
        reduced = warp_min(curL);
        if (lane == 0) {
            warp_mins[cur_b][wid] = reduced;
        }
        __syncthreads();
        prev_b = cur_b;
    }
}

template <int D>
void run_v1c(const GrayImage& left, const GrayImage& right, const SgmParams& params,
             SgmOutputs* out, const GpuBenchConfig& cfg, GpuBenchResult& res) {
    const std::size_t pixels = validate_image_sizes(left, right);
    const int W = left.width;
    const int H = left.height;
    const std::size_t diagonal_routes = static_cast<std::size_t>(W) + H - 1;

    auto launch_horiz = [&](const std::uint64_t* censusL, const std::uint64_t* censusR,
                            std::uint16_t* S, int P1, int P2) {
        launch_v3_horiz<D>(censusL, censusR, S, W, H, P1, P2);
    };
    auto launch_vert_diag = [&](const std::uint64_t* censusL, const std::uint64_t* censusR,
                                std::uint16_t* S, int P1, int P2) {
        for (int i = 2; i < params.num_paths; ++i) {
            const int dx = directions[i][0];
            const int dy = directions[i][1];
            const auto routes = static_cast<unsigned>(dx == 0 ? W : diagonal_routes);
            aggregate_v1c_path_kernel<D><<<routes, D>>>(censusL, censusR, S, W, H, dx, dy, P1, P2);
            CUDA_CHECK(cudaGetLastError());
        }
    };
    run_gpu_pipeline<std::uint8_t, std::uint16_t, D, false>(
        left, right, params, out, cfg, res, pixels, 0, launch_vert_diag, launch_horiz);
}

}  // namespace

void sgm_v1c_gpu(const GrayImage& left, const GrayImage& right, const SgmParams& params,
                 SgmOutputs* out, const GpuBenchConfig& cfg, GpuBenchResult& res) {
    if (params.num_paths != 4 && params.num_paths != 8) {
        throw std::invalid_argument("Number of paths must be 4 or 8");
    }
    validate_iterations(cfg.warmup, cfg.iters);
    validate_penalties(params);
    switch (params.D) {
        case 64: return run_v1c<64>(left, right, params, out, cfg, res);
        case 128: return run_v1c<128>(left, right, params, out, cfg, res);
        case 256: return run_v1c<256>(left, right, params, out, cfg, res);
        default: throw std::invalid_argument("GPU D must be 64, 128, or 256");
    }
}

void sgm_v3_gpu(const GrayImage& left, const GrayImage& right, const SgmParams& params,
                SgmOutputs* out, const GpuBenchConfig& cfg, GpuBenchResult& res) {
    if (params.num_paths != 8) {
        throw std::invalid_argument("GPU V3 requires exactly 8 paths");
    }
    if (cfg.K <= 0 || cfg.Wb <= 0) {
        throw std::invalid_argument("GPU V3 requires positive K and Wb");
    }
    validate_iterations(cfg.warmup, cfg.iters);
    validate_penalties(params);
    switch (params.D) {
        case 64: return run_v3<64>(left, right, params, out, cfg, res);
        case 128: return run_v3<128>(left, right, params, out, cfg, res);
        case 256: return run_v3<256>(left, right, params, out, cfg, res);
        default: throw std::invalid_argument("GPU D must be 64, 128, or 256");
    }
}
