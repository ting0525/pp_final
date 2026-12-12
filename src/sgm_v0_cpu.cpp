#include "sgm_cpu_common.h"

namespace {

using namespace sgm_cpu_detail;

void aggregate_step(const std::uint8_t* cost, const std::uint8_t* previous,
                    std::uint8_t* current, int D, int P1, int P2) {
    const int minimum = *std::min_element(previous, previous + D);
    for (int d = 0; d < D; ++d) {
        current[d] = scalar_path_value(cost[d], previous, d, D, P1, minimum + P2, minimum);
    }
}

void census(const GrayImage& image, std::vector<std::uint64_t>& output) {
    output.assign(image.data.size(), 0);
    for (int y = CENSUS_RY; y < image.height - CENSUS_RY; ++y) {
        census_row(image, output, y);
    }
}

void build_cost(int width, int height, int D, SgmOutputs& out) {
    out.cost.assign(out.censusL.size() * D, MAX_CENSUS_COST);
    for (int y = 0; y < height; ++y) {
        build_cost_row(width, D, out, y);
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
        select_disparities_row(width, D, out, y);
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
    validate_inputs(left, right, params, out);

    StageTimings measured;
    const auto census_start = Clock::now();
    census(left, out.censusL);
    census(right, out.censusR);
    const auto cost_start = Clock::now();
    build_cost(left.width, left.height, params.D, out);
    const auto agg_start = Clock::now();
    out.S.assign(out.cost.size(), 0);
    std::vector<std::uint8_t> scratch(static_cast<std::size_t>(2) * params.D);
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
