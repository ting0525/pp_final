#include "sgm_gpu_common.cuh"

#include <array>
#include <limits>
#include <type_traits>
#include <utility>

namespace {

using namespace sgm_gpu_detail;

constexpr int INF_PEN = 1000000;
constexpr int directions[][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1},
                                 {1, 1}, {-1, 1}, {1, -1}, {-1, -1}};

__device__ int warp_min(int value) {
    for (int delta = 16; delta > 0; delta /= 2) {
        value = min(value, __shfl_down_sync(0xffffffffu, value, delta));
    }
    return value;
}

template <typename CostT, typename SumT, int D_VAL>
__global__ void aggregate_v1_kernel(const CostT* __restrict__ C, SumT* __restrict__ S,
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

    std::size_t offset = (static_cast<std::size_t>(y) * W + x) * D_VAL;
    int curL = static_cast<int>(C[offset + d]);
    S[offset + d] += static_cast<SumT>(curL);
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
        offset = (static_cast<std::size_t>(y) * W + x) * D_VAL;
        // V0 stores each path value in uint8_t, including for custom penalties.
        curL = static_cast<std::uint8_t>(static_cast<int>(C[offset + d]) + (best - m));
        S[offset + d] += static_cast<SumT>(curL);
        sh_L[cur_b][d + 1] = curL;
        reduced = warp_min(curL);
        if (lane == 0) {
            warp_mins[cur_b][wid] = reduced;
        }
        __syncthreads();
        prev_b = cur_b;
    }
}

__global__ void empty_kernel() {}

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) : count_(count) {
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::length_error("CUDA allocation size overflows size_t");
        }
        CUDA_CHECK(cudaMalloc(&data_, bytes()));
    }

    ~DeviceBuffer() { cudaFree(data_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    T* data() const { return data_; }
    std::size_t size() const { return count_; }
    std::size_t bytes() const { return count_ * sizeof(T); }

private:
    T* data_ = nullptr;
    std::size_t count_;
};

template <typename T, typename U>
void download(const DeviceBuffer<T>& src, std::vector<U>& dst) {
    dst.resize(src.size());
    if constexpr (std::is_same_v<T, U>) {
        CUDA_CHECK(cudaMemcpy(dst.data(), src.data(), src.bytes(), cudaMemcpyDeviceToHost));
    } else {
        // Keep V1a verification from allocating another full int32 volume on the host.
        std::vector<T> chunk(std::min<std::size_t>(src.size(), 1u << 20));
        for (std::size_t offset = 0; offset < src.size(); offset += chunk.size()) {
            const std::size_t count = std::min(chunk.size(), src.size() - offset);
            CUDA_CHECK(cudaMemcpy(chunk.data(), src.data() + offset, count * sizeof(T),
                                  cudaMemcpyDeviceToHost));
            for (std::size_t i = 0; i < count; ++i) {
                dst[offset + i] = static_cast<U>(chunk[i]);
            }
        }
    }
}

enum StageBoundary { Start, CensusEnd, CostEnd, MemsetEnd, HorizEnd, AggEnd, End, BoundaryCount };

template <typename CostT, typename SumT, int D>
void run_v1(const GrayImage& left, const GrayImage& right, const SgmParams& params,
            SgmOutputs* out, const GpuBenchConfig& cfg, GpuBenchResult& res) {
    const int W = left.width;
    const int H = left.height;
    if (W <= 0 || H <= 0 || W != right.width || H != right.height) {
        throw std::invalid_argument("Input images must have matching, positive dimensions");
    }
    const std::size_t pixels = static_cast<std::size_t>(W) * H;
    if (left.data.size() != pixels || right.data.size() != pixels) {
        throw std::invalid_argument("Input data sizes must match image dimensions");
    }
    const std::size_t diagonal_routes = static_cast<std::size_t>(W) + H - 1;
    if (params.num_paths == 8 && diagonal_routes > std::numeric_limits<int>::max()) {
        throw std::length_error("Diagonal route count exceeds CUDA grid width");
    }
    constexpr std::size_t pixel_bytes = 2 * sizeof(std::uint8_t) + 2 * sizeof(std::uint64_t) +
                                         3 * sizeof(std::int16_t) + D * (sizeof(CostT) + sizeof(SumT));
    if (pixels > std::numeric_limits<std::size_t>::max() / pixel_bytes) {
        throw std::length_error("GPU buffer sizes overflow size_t");
    }

    res = {};
    const std::size_t volume = pixels * D;
    const DeviceBuffer<std::uint8_t> d_imgL(pixels), d_imgR(pixels);
    const DeviceBuffer<std::uint64_t> d_censusL(pixels), d_censusR(pixels);
    const DeviceBuffer<CostT> d_cost(volume);
    const DeviceBuffer<SumT> d_S(volume);
    const DeviceBuffer<std::int16_t> d_dispL(pixels), d_dispR(pixels), d_dispLR(pixels);
    res.gpu_mem_bytes = d_imgL.bytes() + d_imgR.bytes() + d_censusL.bytes() + d_censusR.bytes() +
                        d_cost.bytes() + d_S.bytes() + d_dispL.bytes() + d_dispR.bytes() +
                        d_dispLR.bytes();

    CudaEventTimer copy_start, copy_end;
    copy_start.record();
    CUDA_CHECK(cudaMemcpy(d_imgL.data(), left.data.data(), d_imgL.bytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_imgR.data(), right.data.data(), d_imgR.bytes(), cudaMemcpyHostToDevice));
    copy_end.record();
    copy_end.synchronize();
    auto& stages = res.median_stages;
    stages.h2d_ms = copy_start.elapsed_ms(copy_end);

    const dim3 image_block(16, 16);
    const dim3 image_grid((W - 1) / 16 + 1, std::min((H - 1) / 16 + 1, 65535));
    const dim3 cost_grid(W, std::min(H, 65535));
    constexpr int output_threads = 256;
    const auto output_blocks = static_cast<unsigned>(
        std::min<std::size_t>((pixels - 1) / output_threads + 1, std::numeric_limits<int>::max()));
    const bool compute_outputs = cfg.compute_outputs || out != nullptr;
    // A candidate with P1 above 255 cannot beat the unpenalized uint8 path value.
    const int P1 = std::min(params.P1, 255);
    auto launch_path = [&](int i) {
        const int dx = directions[i][0];
        const int dy = directions[i][1];
        const auto routes = static_cast<unsigned>(dy == 0 ? H : (dx == 0 ? W : diagonal_routes));
        aggregate_v1_kernel<CostT, SumT, D><<<routes, D>>>(
            d_cost.data(), d_S.data(), W, H, dx, dy, P1, params.P2);
        CUDA_CHECK(cudaGetLastError());
    };

    using Events = std::array<CudaEventTimer, BoundaryCount>;
    auto pipeline = [&](const Events* events) {
        auto mark = [&](StageBoundary stage) {
            if (events != nullptr) {
                (*events)[stage].record();
            }
        };
        mark(Start);
        census_9x7_kernel<<<image_grid, image_block>>>(d_imgL.data(), d_censusL.data(), W, H);
        CUDA_CHECK(cudaGetLastError());
        census_9x7_kernel<<<image_grid, image_block>>>(d_imgR.data(), d_censusR.data(), W, H);
        CUDA_CHECK(cudaGetLastError());
        mark(CensusEnd);
        cost_hamming_kernel<<<cost_grid, D>>>(d_censusL.data(), d_censusR.data(), d_cost.data(), W, H, D);
        CUDA_CHECK(cudaGetLastError());
        mark(CostEnd);
        CUDA_CHECK(cudaMemsetAsync(d_S.data(), 0, d_S.bytes()));
        mark(MemsetEnd);
        launch_path(0);
        launch_path(1);
        mark(HorizEnd);
        for (int i = 2; i < params.num_paths; ++i) {
            launch_path(i);
        }
        mark(AggEnd);
        if (compute_outputs) {
            wta_left_right_kernel<<<output_blocks, output_threads>>>(
                d_S.data(), d_dispL.data(), d_dispR.data(), W, H, D);
            CUDA_CHECK(cudaGetLastError());
            lr_check_kernel<<<output_blocks, output_threads>>>(
                d_dispL.data(), d_dispR.data(), d_dispLR.data(), W, H);
            CUDA_CHECK(cudaGetLastError());
        }
        mark(End);
    };
    for (int i = 0; i < cfg.warmup; ++i) {
        pipeline(nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    Events events;
    struct StageSamples {
        StageBoundary begin, end;
        std::vector<double> ms;
        TimingStats stats() { return compute_stats(std::move(ms)); }
    };
    StageSamples census{Start, CensusEnd, {}}, cost{CensusEnd, CostEnd, {}},
        horiz{MemsetEnd, HorizEnd, {}}, vert_diag{HorizEnd, AggEnd, {}},
        agg{CostEnd, AggEnd, {}}, wta{AggEnd, End, {}}, full{Start, End, {}};
    const std::array samples{&census, &cost, &horiz, &vert_diag, &agg, &wta, &full};
    for (auto* sample : samples) {
        sample->ms.reserve(cfg.iters);
    }
    for (int i = 0; i < cfg.iters; ++i) {
        pipeline(&events);
        events[End].synchronize();
        for (auto* sample : samples) {
            sample->ms.push_back(events[sample->begin].elapsed_ms(events[sample->end]));
        }
    }
    res.agg_horiz = horiz.stats();
    res.agg_vert_diag = vert_diag.stats();
    res.agg_total = agg.stats();
    res.full_pipeline = full.stats();
    stages.census_ms = census.stats().median_ms;
    stages.cost_ms = cost.stats().median_ms;
    stages.agg_horiz_ms = res.agg_horiz.median_ms;
    stages.agg_vert_diag_ms = res.agg_vert_diag.median_ms;
    stages.agg_total_ms = res.agg_total.median_ms;
    stages.wta_lr_ms = compute_outputs ? wta.stats().median_ms : 0;
    stages.gpu_mem_bytes = res.gpu_mem_bytes;

    if (compute_outputs) {
        SgmOutputs scratch;
        auto& dst = out != nullptr ? *out : scratch;
        dst.dispL.resize(pixels);
        dst.dispLR.resize(pixels);
        copy_start.record();
        CUDA_CHECK(cudaMemcpy(dst.dispL.data(), d_dispL.data(), d_dispL.bytes(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(dst.dispLR.data(), d_dispLR.data(), d_dispLR.bytes(), cudaMemcpyDeviceToHost));
        copy_end.record();
        copy_end.synchronize();
        stages.d2h_ms = copy_start.elapsed_ms(copy_end);
        if (out != nullptr) {
            download(d_censusL, out->censusL);
            download(d_censusR, out->censusR);
            download(d_cost, out->cost);
            download(d_S, out->S);
            download(d_dispR, out->dispR);
        }
    }
    stages.total_ms = stages.h2d_ms + res.full_pipeline.median_ms + stages.d2h_ms;
}

void validate_iterations(int warmup, int iters) {
    if (warmup < 0 || iters <= 0) {
        throw std::invalid_argument("Expected nonnegative warmup and positive iteration count");
    }
}

template <typename CostT, typename SumT>
void dispatch_v1(const GrayImage& left, const GrayImage& right, const SgmParams& params,
                 SgmOutputs* out, const GpuBenchConfig& cfg, GpuBenchResult& res) {
    validate_iterations(cfg.warmup, cfg.iters);
    if (params.num_paths != 4 && params.num_paths != 8) {
        throw std::invalid_argument("Number of paths must be 4 or 8");
    }
    constexpr int max_penalty = std::numeric_limits<std::int32_t>::max() - 255;
    if (params.P1 < 0 || params.P1 > max_penalty || params.P2 < 0 || params.P2 > max_penalty) {
        throw std::invalid_argument("Expected nonnegative penalties that fit the recurrence");
    }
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

void sgm_v1a_gpu(const GrayImage& left, const GrayImage& right, const SgmParams& params,
                 SgmOutputs* out, const GpuBenchConfig& cfg, GpuBenchResult& res) {
    dispatch_v1<std::int32_t, std::int32_t>(left, right, params, out, cfg, res);
}

void sgm_v1b_gpu(const GrayImage& left, const GrayImage& right, const SgmParams& params,
                 SgmOutputs* out, const GpuBenchConfig& cfg, GpuBenchResult& res) {
    dispatch_v1<std::uint8_t, std::uint16_t>(left, right, params, out, cfg, res);
}
