#pragma once

#include "sgm_gpu.h"

#include <algorithm>
#include <array>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

namespace sgm_gpu_detail {

constexpr int INF_PEN = 1000000;
inline constexpr int directions[][2] = {
    {1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {-1, 1}, {1, -1}, {-1, -1}
};

// 【優化重點：Warp 內最小值歸約】用 __shfl_down_sync 跨 lane 交換找最小值，完全不佔用 shared memory
static __device__ __forceinline__ int warp_min(int value) {
    for (int delta = 16; delta > 0; delta /= 2) {
        value = min(value, __shfl_down_sync(0xffffffffu, value, delta));
    }
    return value;
}

// 【優化起點：基本 GPU 八趟版】每條掃描路徑交給一個 CUDA block，各執行緒負責一個視差 d
template <typename CostT, typename SumT, int D_VAL>
static __global__ void aggregate_v1_kernel(const CostT* __restrict__ C, SumT* __restrict__ S,
                                          int W, int H, int dx, int dy, int P1, int P2) {
    constexpr int NUM_WARPS = D_VAL / 32;
    // 【實作難度：雙緩衝隔離新舊狀態】開兩份緩衝區交替讀寫避免 race condition，左右各加 1 格哨兵省去邊界 if 判斷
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

    // 【實作難度：Ping-Pong 推進路徑】prev_b 唯讀上一格、cur_b 寫入目前格，每像素只靠單次 __syncthreads() 同步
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

template <typename CostT, typename SumT, int D>
static void launch_v1_path(const CostT* C, SumT* S, int W, int H, int i,
                           unsigned routes, int P1, int P2) {
    aggregate_v1_kernel<CostT, SumT, D><<<routes, D>>>(
        C, S, W, H, directions[i][0], directions[i][1], P1, P2);
    CUDA_CHECK(cudaGetLastError());
}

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

static __global__ void census_9x7_kernel(const std::uint8_t* __restrict__ img,
                                        std::uint64_t* __restrict__ out, int W, int H) {
    const std::size_t x = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (x >= static_cast<std::size_t>(W)) {
        return;
    }
    const std::size_t first_y = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    const std::size_t stride = static_cast<std::size_t>(gridDim.y) * blockDim.y;
    for (std::size_t y = first_y; y < static_cast<std::size_t>(H); y += stride) {
        const std::size_t pixel = y * W + x;
        std::uint64_t code = 0;
        if (y >= CENSUS_RY && y + CENSUS_RY < static_cast<std::size_t>(H) &&
            x >= CENSUS_RX && x + CENSUS_RX < static_cast<std::size_t>(W)) {
            const auto center = img[pixel];
            for (int dy = -CENSUS_RY; dy <= CENSUS_RY; ++dy) {
                const std::size_t row = static_cast<std::size_t>(static_cast<int>(y) + dy) * W;
                for (int dx = -CENSUS_RX; dx <= CENSUS_RX; ++dx) {
                    if (dx != 0 || dy != 0) {
                        code = (code << 1) | (img[row + (static_cast<int>(x) + dx)] < center);
                    }
                }
            }
        }
        out[pixel] = code;
    }
}

template <typename CostT>
static __global__ void cost_hamming_kernel(const std::uint64_t* __restrict__ censusL,
                                          const std::uint64_t* __restrict__ censusR,
                                          CostT* __restrict__ cost, int W, int H, int D) {
    const int x = static_cast<int>(blockIdx.x);
    for (std::size_t y = blockIdx.y; y < static_cast<std::size_t>(H); y += gridDim.y) {
        const std::size_t pixel = y * W + x;
        const std::size_t offset = pixel * D;
        const auto left = censusL[pixel];
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            cost[offset + d] = static_cast<CostT>(
                x < d ? MAX_CENSUS_COST : __popcll(left ^ censusR[pixel - d]));
        }
    }
}

template <typename SumT>
static __global__ void wta_left_right_kernel(const SumT* __restrict__ S,
                                            std::int16_t* __restrict__ dispL,
                                            std::int16_t* __restrict__ dispR, int W, int H, int D) {
    const std::size_t pixels = static_cast<std::size_t>(W) * H;
    const std::size_t first = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t pixel = first; pixel < pixels; pixel += stride) {
        const int x = static_cast<int>(pixel % W);
        const std::size_t offset = pixel * D;
        int left_d = 0;
        int right_d = 0;
        SumT left_min = S[offset];
        SumT right_min = left_min;
        for (int d = 1, last = min(D - 1, x); d <= last; ++d) {
            const SumT score = S[offset + d];
            if (score < left_min) {
                left_min = score;
                left_d = d;
            }
        }
        for (int d = 1, last = min(D - 1, W - 1 - x); d <= last; ++d) {
            const SumT score = S[(pixel + d) * D + d];
            if (score < right_min) {
                right_min = score;
                right_d = d;
            }
        }
        dispL[pixel] = static_cast<std::int16_t>(left_d);
        dispR[pixel] = static_cast<std::int16_t>(right_d);
    }
}

static __global__ void lr_check_kernel(const std::int16_t* dispL, const std::int16_t* dispR,
                                      std::int16_t* dispLR, int W, int H) {
    const std::size_t pixels = static_cast<std::size_t>(W) * H;
    const std::size_t first = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t pixel = first; pixel < pixels; pixel += stride) {
        const auto d = dispL[pixel];
        const int diff = d - dispR[pixel - d];
        dispLR[pixel] = diff >= -1 && diff <= 1 ? d : -1;
    }
}

inline TimingStats compute_stats(std::vector<double> samples) {
    if (samples.empty()) {
        return {};
    }
    std::sort(samples.begin(), samples.end());
    const std::size_t mid = samples.size() / 2;
    const double median = samples.size() % 2 ? samples[mid] : (samples[mid - 1] + samples[mid]) / 2;
    return {median, samples.front(), samples.back()};
}

class CudaEventTimer {
public:
    CudaEventTimer() { CUDA_CHECK(cudaEventCreate(&event_)); }
    ~CudaEventTimer() { cudaEventDestroy(event_); }
    CudaEventTimer(const CudaEventTimer&) = delete;
    CudaEventTimer& operator=(const CudaEventTimer&) = delete;

    void record() const { CUDA_CHECK(cudaEventRecord(event_)); }
    void synchronize() const { CUDA_CHECK(cudaEventSynchronize(event_)); }

    double elapsed_ms(const CudaEventTimer& end) const {
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, event_, end.event_));
        return ms;
    }

private:
    cudaEvent_t event_{};
};

inline void validate_iterations(int warmup, int iters) {
    if (warmup < 0 || iters <= 0) {
        throw std::invalid_argument("Expected nonnegative warmup and positive iteration count");
    }
}

inline void validate_penalties(const SgmParams& params) {
    constexpr int max_penalty = std::numeric_limits<std::int32_t>::max() - 255;
    if (params.P1 < 0 || params.P1 > max_penalty || params.P2 < 0 || params.P2 > max_penalty) {
        throw std::invalid_argument("Expected nonnegative penalties that fit the recurrence");
    }
}

inline std::size_t validate_image_sizes(const GrayImage& left, const GrayImage& right) {
    const int W = left.width;
    const int H = left.height;
    if (W <= 0 || H <= 0 || W != right.width || H != right.height) {
        throw std::invalid_argument("Input images must have matching, positive dimensions");
    }
    const std::size_t pixels = static_cast<std::size_t>(W) * H;
    if (left.data.size() != pixels || right.data.size() != pixels) {
        throw std::invalid_argument("Input data sizes must match image dimensions");
    }
    return pixels;
}

enum StageBoundary { Start, CensusEnd, CostEnd, MemsetEnd, HorizEnd, AggEnd, End, BoundaryCount };

template <typename CostT, typename SumT, int D, bool MaterializeCost = true,
          typename LaunchVertDiag, typename LaunchHoriz = std::nullptr_t>
void run_gpu_pipeline(const GrayImage& left, const GrayImage& right, const SgmParams& params,
                      SgmOutputs* out, const GpuBenchConfig& cfg, GpuBenchResult& res,
                      std::size_t pixels, std::size_t boundary_bytes, LaunchVertDiag launch_vert_diag,
                      [[maybe_unused]] LaunchHoriz launch_horiz = nullptr) {
    const int W = left.width;
    const int H = left.height;
    constexpr std::size_t pixel_bytes = 2 * sizeof(std::uint8_t) + 2 * sizeof(std::uint64_t) +
                                         3 * sizeof(std::int16_t) + D * sizeof(SumT) +
                                         (MaterializeCost ? D * sizeof(CostT) : 0);
    if (pixels > (std::numeric_limits<std::size_t>::max() - boundary_bytes) / pixel_bytes) {
        throw std::length_error("GPU buffer sizes overflow size_t");
    }

    res = {};
    const std::size_t volume = pixels * D;
    const DeviceBuffer<std::uint8_t> d_imgL(pixels), d_imgR(pixels);
    const DeviceBuffer<std::uint64_t> d_censusL(pixels), d_censusR(pixels);
    std::optional<DeviceBuffer<CostT>> d_cost;
    std::size_t cost_bytes = 0;
    if constexpr (MaterializeCost) {
        cost_bytes = d_cost.emplace(volume).bytes();
    }
    const DeviceBuffer<SumT> d_S(volume);
    const DeviceBuffer<std::int16_t> d_dispL(pixels), d_dispR(pixels), d_dispLR(pixels);
    res.gpu_mem_bytes = d_imgL.bytes() + d_imgR.bytes() + d_censusL.bytes() + d_censusR.bytes() +
                        cost_bytes + d_S.bytes() + d_dispL.bytes() + d_dispR.bytes() +
                        d_dispLR.bytes() + boundary_bytes;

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
    constexpr int output_threads = 256;
    const auto output_blocks = static_cast<unsigned>(
        std::min<std::size_t>((pixels - 1) / output_threads + 1, std::numeric_limits<int>::max()));
    const bool compute_outputs = cfg.compute_outputs || out != nullptr;
    // A candidate with P1 above 255 cannot beat the unpenalized uint8 path value.
    const int P1 = std::min(params.P1, 255);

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
        if constexpr (MaterializeCost) {
            const dim3 cost_grid(W, std::min(H, 65535));
            cost_hamming_kernel<<<cost_grid, D>>>(
                d_censusL.data(), d_censusR.data(), d_cost->data(), W, H, D);
            CUDA_CHECK(cudaGetLastError());
            mark(CostEnd);
        }
        CUDA_CHECK(cudaMemsetAsync(d_S.data(), 0, d_S.bytes()));
        mark(MemsetEnd);
        if constexpr (MaterializeCost) {
            launch_v1_path<CostT, SumT, D>(d_cost->data(), d_S.data(), W, H, 0, H, P1, params.P2);
            launch_v1_path<CostT, SumT, D>(d_cost->data(), d_S.data(), W, H, 1, H, P1, params.P2);
        } else {
            launch_horiz(d_censusL.data(), d_censusR.data(), d_S.data(), P1, params.P2);
        }
        mark(HorizEnd);
        if constexpr (MaterializeCost) {
            launch_vert_diag(d_cost->data(), d_S.data(), P1, params.P2);
        } else {
            launch_vert_diag(d_censusL.data(), d_censusR.data(), d_S.data(), P1, params.P2);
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
        agg{MaterializeCost ? CostEnd : CensusEnd, AggEnd, {}}, wta{AggEnd, End, {}},
        full{Start, End, {}};
    const std::array samples{&census, &horiz, &vert_diag, &agg, &wta, &full};
    if constexpr (MaterializeCost) {
        cost.ms.reserve(cfg.iters);
    }
    for (auto* sample : samples) {
        sample->ms.reserve(cfg.iters);
    }
    for (int i = 0; i < cfg.iters; ++i) {
        pipeline(&events);
        events[End].synchronize();
        if constexpr (MaterializeCost) {
            cost.ms.push_back(events[cost.begin].elapsed_ms(events[cost.end]));
        }
        for (auto* sample : samples) {
            sample->ms.push_back(events[sample->begin].elapsed_ms(events[sample->end]));
        }
    }
    res.agg_horiz = horiz.stats();
    res.agg_vert_diag = vert_diag.stats();
    res.agg_total = agg.stats();
    res.full_pipeline = full.stats();
    stages.census_ms = census.stats().median_ms;
    stages.cost_ms = MaterializeCost ? cost.stats().median_ms : 0.0;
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
            if constexpr (MaterializeCost) {
                download(*d_cost, out->cost);
            } else {
                out->cost.clear();
            }
            download(d_S, out->S);
            download(d_dispR, out->dispR);
        }
    }
    stages.total_ms = stages.h2d_ms + res.full_pipeline.median_ms + stages.d2h_ms;
}

}  // namespace sgm_gpu_detail
