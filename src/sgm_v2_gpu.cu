#include "sgm_gpu_merged.cuh"

namespace {

using namespace sgm_gpu_detail;

struct MaterializedCost {
    const std::uint8_t* volume;

    __device__ __forceinline__ std::uint8_t operator()(std::size_t, int, int, std::size_t offset) const {
        return volume[offset];
    }
};

template <int DIR_Y, int D_VAL, int COLS_PAR>
__global__ void sweep_merged_v2_kernel(const std::uint8_t* __restrict__ C,
                                      std::uint16_t* __restrict__ S,
                                      const std::uint8_t* __restrict__ Lold,
                                      std::uint8_t* __restrict__ Lnew,
                                      int W, int H, int y0, int K_actual, int Wb, int P1, int P2) {
    extern __shared__ std::uint8_t smem[];
    sweep_merged<DIR_Y, D_VAL, COLS_PAR>(MaterializedCost{C}, S, Lold, Lnew,
                                       W, H, y0, K_actual, Wb, P1, P2, smem);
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
    configure_merged_sweep<D>(cfg.K, cfg.Wb, H, sweep_merged_v2_kernel<1, D, COLS_PAR>,
                              sweep_merged_v2_kernel<-1, D, COLS_PAR>, "V2");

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
