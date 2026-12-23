#include "sgm_gpu_common.cuh"

namespace {

using namespace sgm_gpu_detail;

__global__ void empty_kernel() {}

template <typename CostT, typename SumT, int D>
void run_v1(const GrayImage& left, const GrayImage& right, const SgmParams& params,
            SgmOutputs* out, const GpuBenchConfig& cfg, GpuBenchResult& res) {
    const std::size_t pixels = validate_image_sizes(left, right);
    const int W = left.width;
    const int H = left.height;
    const std::size_t diagonal_routes = static_cast<std::size_t>(W) + H - 1;
    if (params.num_paths == 8 && diagonal_routes > std::numeric_limits<int>::max()) {
        throw std::length_error("Diagonal route count exceeds CUDA grid width");
    }
    auto launch_vert_diag = [&](const CostT* C, SumT* S, int P1, int P2) {
        for (int i = 2; i < params.num_paths; ++i) {
            const auto routes = static_cast<unsigned>(directions[i][0] == 0 ? W : diagonal_routes);
            launch_v1_path<CostT, SumT, D>(C, S, W, H, i, routes, P1, P2);
        }
    };
    run_gpu_pipeline<CostT, SumT, D>(left, right, params, out, cfg, res, pixels, 0, launch_vert_diag);
}

template <typename CostT, typename SumT>
void dispatch_v1(const GrayImage& left, const GrayImage& right, const SgmParams& params,
                 SgmOutputs* out, const GpuBenchConfig& cfg, GpuBenchResult& res) {
    validate_iterations(cfg.warmup, cfg.iters);
    if (params.num_paths != 4 && params.num_paths != 8) {
        throw std::invalid_argument("Number of paths must be 4 or 8");
    }
    validate_penalties(params);
    switch (params.D) {
        case 64: return run_v1<CostT, SumT, 64>(left, right, params, out, cfg, res);
        case 128: return run_v1<CostT, SumT, 128>(left, right, params, out, cfg, res);
        case 256: return run_v1<CostT, SumT, 256>(left, right, params, out, cfg, res);
        default: throw std::invalid_argument("GPU D must be 64, 128, or 256");
    }
}

}  // namespace

double measure_empty_kernel_launch_us(int warmup, int iters) {
    validate_iterations(warmup, iters);
    for (int i = 0; i < warmup; ++i) {
        empty_kernel<<<1, 1>>>();
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CudaEventTimer start, end;
    start.record();
    for (int i = 0; i < iters; ++i) {
        empty_kernel<<<1, 1>>>();
    }
    CUDA_CHECK(cudaGetLastError());
    end.record();
    end.synchronize();
    return start.elapsed_ms(end) * 1000 / iters;
}

// 【基本 GPU 八趟版】匹配成本 C 與總分表 S 皆用 32-bit int（每格 8 bytes，當作 GPU 基準）
void sgm_v1a_gpu(const GrayImage& left, const GrayImage& right, const SgmParams& params,
                 SgmOutputs* out, const GpuBenchConfig& cfg, GpuBenchResult& res) {
    dispatch_v1<std::int32_t, std::int32_t>(left, right, params, out, cfg, res);
}

// 【優化重點：無損資料壓縮版】因單方向成本上限 182、八方向總和上限 1456，無損壓成 uint8 / uint16（每格 3 bytes，VRAM 省 61%）
void sgm_v1b_gpu(const GrayImage& left, const GrayImage& right, const SgmParams& params,
                 SgmOutputs* out, const GpuBenchConfig& cfg, GpuBenchResult& res) {
    dispatch_v1<std::uint8_t, std::uint16_t>(left, right, params, out, cfg, res);
}
