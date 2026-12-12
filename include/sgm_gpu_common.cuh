#pragma once

#include "sgm_gpu.h"

#include <algorithm>
#include <vector>

namespace sgm_gpu_detail {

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
__global__ void cost_hamming_kernel(const std::uint64_t* __restrict__ censusL,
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
__global__ void wta_left_right_kernel(const SumT* __restrict__ S,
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

}  // namespace sgm_gpu_detail
