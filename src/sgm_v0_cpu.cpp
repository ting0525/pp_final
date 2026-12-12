#include "sgm_cpu.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

void validate_recurrence(int D, int P1, int P2) {
    constexpr int max_penalty = std::numeric_limits<std::int32_t>::max() - 255;
    if (D <= 0 || P1 < 0 || P2 < 0 || P1 > max_penalty || P2 > max_penalty) {
        throw std::invalid_argument("Expected positive D and nonnegative penalties that fit the recurrence");
    }
}

void aggregate_step(const std::uint8_t* cost, const std::uint8_t* previous,
                    std::uint8_t* current, int D, int P1, int P2) {
    const std::int32_t minimum = *std::min_element(previous, previous + D);
    for (int d = 0; d < D; ++d) {
        std::int32_t best = std::min<std::int32_t>(previous[d], minimum + P2);
        if (d > 0) {
            best = std::min<std::int32_t>(best, previous[d - 1] + P1);
        }
        if (d + 1 < D) {
            best = std::min<std::int32_t>(best, previous[d + 1] + P1);
        }
        current[d] = static_cast<std::uint8_t>(cost[d] + (best - minimum));
    }
}

void census(const GrayImage& image, std::vector<std::uint64_t>& output) {
    const int width = image.width;
    output.assign(image.data.size(), 0);
    for (int y = CENSUS_RY; y < image.height - CENSUS_RY; ++y) {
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
}

std::uint8_t hamming_cost(std::uint64_t bits) {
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

void build_cost(int width, int height, int D, SgmOutputs& out) {
    out.cost.assign(out.censusL.size() * D, MAX_CENSUS_COST);
    for (int y = 0; y < height; ++y) {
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
}

void aggregate_direction(int width, int height, int dx, int dy, const SgmParams& params,
                         SgmOutputs& out, std::vector<std::uint8_t>& scratch) {
    const int D = params.D;
    auto walk = [&](int x, int y) {
        std::size_t offset = (static_cast<std::size_t>(y) * width + x) * D;
        const std::uint8_t* previous = out.cost.data() + offset;
        for (int d = 0; d < D; ++d) {
            out.S[offset + d] += previous[d];
        }
        auto* current = scratch.data();
        auto* spare = scratch.data() + D;
        for (x += dx, y += dy; x >= 0 && x < width && y >= 0 && y < height; x += dx, y += dy) {
            offset = (static_cast<std::size_t>(y) * width + x) * D;
            aggregate_step(out.cost.data() + offset, previous, current, D, params.P1, params.P2);
            for (int d = 0; d < D; ++d) {
                out.S[offset + d] += current[d];
            }
            previous = current;
            std::swap(current, spare);
        }
    };

    const int start_y = dy > 0 ? 0 : height - 1;
    if (dy != 0) {
        for (int x = 0; x < width; ++x) {
            walk(x, start_y);
        }
    }
    if (dx != 0) {
        const int start_x = dx > 0 ? 0 : width - 1;
        // The incoming row already supplied the shared diagonal corner.
        const int first_y = dy > 0 ? 1 : 0;
        const int end_y = dy < 0 ? height - 1 : height;
        for (int y = first_y; y < end_y; ++y) {
            walk(start_x, y);
        }
    }
}

void select_disparities(int width, int height, int D, SgmOutputs& out) {
    out.dispL.resize(out.censusL.size());
    out.dispR.resize(out.censusL.size());
    out.dispLR.resize(out.censusL.size());
    for (int y = 0; y < height; ++y) {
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
}

}  // namespace

std::vector<std::uint8_t> sgm_aggregate_1d_line(const std::vector<std::uint8_t>& cost,
                                              int D, int P1, int P2, bool reverse) {
    validate_recurrence(D, P1, P2);
    if (cost.size() % D != 0) {
        throw std::invalid_argument("Line costs must contain D entries per pixel");
    }
    std::vector<std::uint8_t> result(cost.size());
    const std::size_t pixels = cost.size() / D;
    const std::uint8_t* previous = nullptr;
    for (std::size_t step = 0; step < pixels; ++step) {
        const std::size_t offset = (reverse ? pixels - 1 - step : step) * D;
        auto* current = result.data() + offset;
        if (previous == nullptr) {
            std::copy_n(cost.data() + offset, D, current);
        } else {
            aggregate_step(cost.data() + offset, previous, current, D, P1, P2);
        }
        previous = current;
    }
    return result;
}

void sgm_v0_cpu(const GrayImage& left, const GrayImage& right, const SgmParams& params,
                SgmOutputs& out, StageTimings* timings) {
    const auto start = Clock::now();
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

    StageTimings measured;
    const auto census_start = Clock::now();
    census(left, out.censusL);
    census(right, out.censusR);
    const auto cost_start = Clock::now();
    build_cost(left.width, left.height, params.D, out);
    const auto agg_start = Clock::now();
    out.S.assign(out.cost.size(), 0);
    std::vector<std::uint8_t> scratch(static_cast<std::size_t>(2) * params.D);
    const int directions[][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1},
                                 {1, 1}, {-1, 1}, {1, -1}, {-1, -1}};
    for (int i = 0; i < 2; ++i) {
        aggregate_direction(left.width, left.height, directions[i][0], directions[i][1], params, out, scratch);
    }
    const auto vert_start = Clock::now();
    for (int i = 2; i < params.num_paths; ++i) {
        aggregate_direction(left.width, left.height, directions[i][0], directions[i][1], params, out, scratch);
    }
    const auto wta_start = Clock::now();
    select_disparities(left.width, left.height, params.D, out);
    const auto end = Clock::now();

    if (timings != nullptr) {
        measured.census_ms = elapsed_ms(census_start, cost_start);
        measured.cost_ms = elapsed_ms(cost_start, agg_start);
        measured.agg_horiz_ms = elapsed_ms(agg_start, vert_start);
        measured.agg_vert_diag_ms = elapsed_ms(vert_start, wta_start);
        measured.agg_total_ms = elapsed_ms(agg_start, wta_start);
        measured.wta_lr_ms = elapsed_ms(wta_start, end);
        measured.total_ms = elapsed_ms(start, end);
        *timings = measured;
    }
}
