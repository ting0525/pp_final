#pragma once

#include "sgm_cpu.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace sgm_cpu_detail {

using Clock = std::chrono::steady_clock;

inline constexpr int directions[][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1},
                                        {1, 1}, {-1, 1}, {1, -1}, {-1, -1}};

inline double elapsed_ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

inline void validate_recurrence(int D, int P1, int P2) {
    constexpr int max_penalty = std::numeric_limits<std::int32_t>::max() - 255;
    if (D <= 0 || P1 < 0 || P2 < 0 || P1 > max_penalty || P2 > max_penalty) {
        throw std::invalid_argument("Expected positive D and nonnegative penalties that fit the recurrence");
    }
}

inline void validate_inputs(const GrayImage& left, const GrayImage& right, const SgmParams& params,
                            const SgmOutputs& out) {
    validate_recurrence(params.D, params.P1, params.P2);
    if (params.D - 1 > std::numeric_limits<std::int16_t>::max()) {
        throw std::invalid_argument("D exceeds the int16 disparity range");
    }
    if (params.num_paths != 4 && params.num_paths != 8) {
        throw std::invalid_argument("Number of paths must be 4 or 8");
    }
    if (left.width <= 0 || left.height <= 0 || left.width != right.width || left.height != right.height ||
        static_cast<std::size_t>(left.width) > std::numeric_limits<std::size_t>::max() / left.height) {
        throw std::invalid_argument("Input images must have matching, positive dimensions");
    }
    const std::size_t pixels = static_cast<std::size_t>(left.width) * left.height;
    if (left.data.size() != pixels || right.data.size() != pixels) {
        throw std::invalid_argument("Input data sizes must match image dimensions");
    }
    if (pixels > out.S.max_size() / params.D || pixels > out.cost.max_size() / params.D) {
        throw std::length_error("Cost volume is too large");
    }
}

inline std::uint8_t scalar_path_value(std::uint8_t cost, const std::uint8_t* previous,
                                      int d, int D, int P1, int min_plus_P2, int minimum) {
    int best = std::min<int>(previous[d], min_plus_P2);
    if (d > 0) {
        best = std::min(best, previous[d - 1] + P1);
    }
    if (d + 1 < D) {
        best = std::min(best, previous[d + 1] + P1);
    }
    return static_cast<std::uint8_t>(cost + (best - minimum));
}

inline void census_row(const GrayImage& image, std::vector<std::uint64_t>& output, int y) {
    const int width = image.width;
    for (int x = CENSUS_RX; x < width - CENSUS_RX; ++x) {
        const std::size_t pixel = static_cast<std::size_t>(y) * width + x;
        const auto center = image.data[pixel];
        std::uint64_t code = 0;
        for (int dy = -CENSUS_RY; dy <= CENSUS_RY; ++dy) {
            const std::size_t row = static_cast<std::size_t>(y + dy) * width;
            for (int dx = -CENSUS_RX; dx <= CENSUS_RX; ++dx) {
                if (dx != 0 || dy != 0) {
                    code = (code << 1) | (image.data[row + (x + dx)] < center);
                }
            }
        }
        output[pixel] = code;
    }
}

inline std::uint8_t hamming_cost(std::uint64_t bits) {
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<std::uint8_t>(__builtin_popcountll(bits));
#else
    std::uint8_t count = 0;
    while (bits != 0) {
        bits &= bits - 1;
        ++count;
    }
    return count;
#endif
}

inline void build_cost_row(int width, int D, SgmOutputs& out, int y) {
    const std::size_t row = static_cast<std::size_t>(y) * width;
    for (int x = 0; x < width; ++x) {
        const std::size_t pixel = row + x;
        const auto left = out.censusL[pixel];
        const int last = std::min(D - 1, x);
        for (int d = 0; d <= last; ++d) {
            out.cost[pixel * D + d] = hamming_cost(left ^ out.censusR[pixel - d]);
        }
    }
}

inline void select_disparities_row(int width, int D, SgmOutputs& out, int y) {
    const std::size_t row = static_cast<std::size_t>(y) * width;
    for (int x = 0; x < width; ++x) {
        const std::size_t pixel = row + x;
        int left_d = 0;
        auto left_min = out.S[pixel * D];
        const int last_left = std::min(D - 1, x);
        for (int d = 1; d <= last_left; ++d) {
            const auto score = out.S[pixel * D + d];
            if (score < left_min) {
                left_min = score;
                left_d = d;
            }
        }
        out.dispL[pixel] = static_cast<std::int16_t>(left_d);

        int right_d = 0;
        auto right_min = out.S[pixel * D];
        const int last_right = std::min(D - 1, width - 1 - x);
        for (int d = 1; d <= last_right; ++d) {
            const auto score = out.S[(pixel + d) * D + d];
            if (score < right_min) {
                right_min = score;
                right_d = d;
            }
        }
        out.dispR[pixel] = static_cast<std::int16_t>(right_d);
    }
    for (int x = 0; x < width; ++x) {
        const std::size_t pixel = row + x;
        const auto d = out.dispL[pixel];
        out.dispLR[pixel] = std::abs(d - out.dispR[pixel - d]) <= 1 ? d : -1;
    }
}

}  // namespace sgm_cpu_detail
