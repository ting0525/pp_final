#include "sgm_gpu_merged.cuh"

#include <cooperative_groups.h>

namespace {

using namespace sgm_gpu_detail;
namespace cg = cooperative_groups;

template <int DIR_Y, int D_VAL, typename CostAt>
__global__ void sweep_coop_kernel(CostAt cost_at, std::uint16_t* __restrict__ S,
                                  std::uint8_t* __restrict__ Lbuf,
                                  std::uint8_t* __restrict__ Lmin,
                                  int W, int H, int P1, int P2) {
    static_assert(DIR_Y == 1 || DIR_Y == -1);
    constexpr int NUM_WARPS = D_VAL / 32;
    __shared__ std::uint8_t sh_wmin[3][NUM_WARPS];
    // 【實作難度：協作式全域同步物件】讓整張 GPU 上所有常駐 block 能在每列結束時一起對齊
    cg::grid_group grid = cg::this_grid();
    const int d = static_cast<int>(threadIdx.x);
    const int wid = d / 32;
    const int lane = d % 32;

    for (int y_step = 0; y_step < H; ++y_step) {
        const int y_cur = DIR_Y > 0 ? y_step : H - 1 - y_step;
        const auto row = static_cast<std::size_t>(y_cur) * W;
        const int cur_b = y_step & 1;
        const auto prev_base = static_cast<std::size_t>(cur_b ^ 1) * W * 3;
        const auto cur_base = static_cast<std::size_t>(cur_b) * W * 3;
        const bool save_row = y_step + 1 < H;

        for (std::size_t column = blockIdx.x; column < static_cast<std::size_t>(W); column += gridDim.x) {
            const int gx = static_cast<int>(column);
            const auto offset = (row + column) * D_VAL + d;
            const auto cost = cost_at(row, gx, d, offset);
            std::uint8_t curL[3] = {cost, cost, cost};
            if (y_step > 0) {
                auto step_dir = [&](int pred_gx, int dir) -> std::uint8_t {
                    const auto slot = prev_base + static_cast<std::size_t>(pred_gx) * 3 + dir;
                    const auto* prev = Lbuf + slot * D_VAL;
                    // 【實作難度：跨 Block 記憶體一致性】上一列由隔壁 block 寫入，必須用 __ldcg 繞過私有 L1 直接從共享 L2 讀
                    const int m = __ldcg(Lmin + slot);
                    const int p_same = __ldcg(prev + d);
                    const int p_m1 = d > 0 ? __ldcg(prev + d - 1) + P1 : INF_PEN;
                    const int p_p1 = d + 1 < D_VAL ? __ldcg(prev + d + 1) + P1 : INF_PEN;
                    const int best = min(min(p_same, m + P2), min(p_m1, p_p1));
                    return static_cast<std::uint8_t>(cost + (best - m));
                };
                curL[0] = step_dir(gx, 0);
                if (gx > 0) {
                    curL[1] = step_dir(gx - 1, 1);
                }
                if (gx < W - 1) {
                    curL[2] = step_dir(gx + 1, 2);
                }
            }
            S[offset] += static_cast<std::uint16_t>(curL[0] + curL[1] + curL[2]);

            if (save_row) {
                const auto slot = cur_base + column * 3;
                #pragma unroll
                for (int dir = 0; dir < 3; ++dir) {
                    Lbuf[(slot + dir) * D_VAL + d] = curL[dir];
                    const int wmin = warp_min(curL[dir]);
                    if (lane == 0) {
                        sh_wmin[dir][wid] = static_cast<std::uint8_t>(wmin);
                    }
                }
                __syncthreads();
                if (d < 3) {
                    int m = sh_wmin[d][0];
                    #pragma unroll
                    for (int w = 1; w < NUM_WARPS; ++w) {
                        m = min(m, static_cast<int>(sh_wmin[d][w]));
                    }
                    Lmin[slot + d] = static_cast<std::uint8_t>(m);
                }
                __syncthreads();
            }
        }
        // 【瓶頸剖析：全卡逐列同步】上下共 1998 次 grid.sync()；DRAM 流量雖省 52%，但 Barrier Stall 飆到 43.8%
        if (save_row) {
            grid.sync();
        }
    }
}

// 【實作難度：協作式啟動常駐上限】先查每 SM 最多可常駐的 block 數，搭配 cudaLaunchCooperativeKernel 避免 deadlock
template <int D, typename Kernel>
int cooperative_grid_blocks(Kernel kernel, int W, int num_sms) {
    int bpsm = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, kernel, D, 0));
    if (bpsm == 0) {
        throw std::runtime_error("No resident blocks available for cooperative sweep");
    }
    return std::min(W, bpsm * num_sms);
}

template <int DIR_Y, int D, typename CostAt>
void launch_cooperative_sweep(CostAt cost_at, std::uint16_t* S, std::uint8_t* Lbuf,
                              std::uint8_t* Lmin, int W, int H, int P1, int P2, int blocks) {
    const auto kernel = sweep_coop_kernel<DIR_Y, D, CostAt>;
    void* args[] = {&cost_at, &S, &Lbuf, &Lmin, &W, &H, &P1, &P2};
    CUDA_CHECK(cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(kernel),
                                          dim3(blocks), dim3(D), args, 0, nullptr));
}

template <int D, bool MaterializeCost>
void run_cooperative(const GrayImage& left, const GrayImage& right, const SgmParams& params,
                     SgmOutputs* out, const GpuBenchConfig& cfg, GpuBenchResult& res, int num_sms) {
    using CostAt = std::conditional_t<MaterializeCost, MaterializedCost, CensusCost>;
    const std::size_t pixels = validate_image_sizes(left, right);
    const int W = left.width;
    const int H = left.height;
    const int down_blocks = cooperative_grid_blocks<D>(sweep_coop_kernel<1, D, CostAt>, W, num_sms);
    const int up_blocks = cooperative_grid_blocks<D>(sweep_coop_kernel<-1, D, CostAt>, W, num_sms);
    const auto boundary_slots = static_cast<std::size_t>(W) * 2 * 3;
    const DeviceBuffer<std::uint8_t> d_Lbuf(boundary_slots * D), d_Lmin(boundary_slots);
    const auto boundary_bytes = d_Lbuf.bytes() + d_Lmin.bytes();

    auto sweep = [&](CostAt cost_at, std::uint16_t* S, int P1, int P2) {
        launch_cooperative_sweep<1, D>(cost_at, S, d_Lbuf.data(), d_Lmin.data(), W, H, P1, P2, down_blocks);
        launch_cooperative_sweep<-1, D>(cost_at, S, d_Lbuf.data(), d_Lmin.data(), W, H, P1, P2, up_blocks);
    };
    if constexpr (MaterializeCost) {
        auto launch_vert_diag = [&](const std::uint8_t* C, std::uint16_t* S, int P1, int P2) {
            sweep(MaterializedCost{C}, S, P1, P2);
        };
        run_gpu_pipeline<std::uint8_t, std::uint16_t, D>(
            left, right, params, out, cfg, res, pixels, boundary_bytes, launch_vert_diag);
    } else {
        auto launch_vert_diag = [&](const std::uint64_t* censusL, const std::uint64_t* censusR,
                                    std::uint16_t* S, int P1, int P2) {
            sweep(CensusCost{censusL, censusR}, S, P1, P2);
        };
        auto launch_horiz = [&](const std::uint64_t* censusL, const std::uint64_t* censusR,
                                std::uint16_t* S, int P1, int P2) {
            launch_v3_horiz<D>(censusL, censusR, S, W, H, P1, P2);
        };
        run_gpu_pipeline<std::uint8_t, std::uint16_t, D, false>(
            left, right, params, out, cfg, res, pixels, boundary_bytes, launch_vert_diag, launch_horiz);
    }
    res.launch_count = 2;
}

template <bool MaterializeCost>
void dispatch_cooperative(const GrayImage& left, const GrayImage& right, const SgmParams& params,
                          SgmOutputs* out, const GpuBenchConfig& cfg, GpuBenchResult& res) {
    if (params.num_paths != 8) {
        throw std::invalid_argument("GPU cooperative sweep requires exactly 8 paths");
    }
    validate_iterations(cfg.warmup, cfg.iters);
    validate_penalties(params);

    int dev = 0, supports_coop = 0, num_sms = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&supports_coop, cudaDevAttrCooperativeLaunch, dev));
    if (!supports_coop) {
        throw std::runtime_error("Device does not support cooperative launch");
    }
    CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev));
    switch (params.D) {
        case 64: return run_cooperative<64, MaterializeCost>(left, right, params, out, cfg, res, num_sms);
        case 128: return run_cooperative<128, MaterializeCost>(left, right, params, out, cfg, res, num_sms);
        case 256: return run_cooperative<256, MaterializeCost>(left, right, params, out, cfg, res, num_sms);
        default: throw std::invalid_argument("GPU D must be 64, 128, or 256");
    }
}

}  // namespace

void sgm_v2c_gpu(const GrayImage& left, const GrayImage& right, const SgmParams& params,
                 SgmOutputs* out, const GpuBenchConfig& cfg, GpuBenchResult& res) {
    dispatch_cooperative<true>(left, right, params, out, cfg, res);
}

void sgm_v3c_gpu(const GrayImage& left, const GrayImage& right, const SgmParams& params,
                 SgmOutputs* out, const GpuBenchConfig& cfg, GpuBenchResult& res) {
    dispatch_cooperative<false>(left, right, params, out, cfg, res);
}
