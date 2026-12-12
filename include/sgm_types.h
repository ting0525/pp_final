#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

inline constexpr int CENSUS_W = 9;
inline constexpr int CENSUS_H = 7;
inline constexpr int CENSUS_RX = 4;
inline constexpr int CENSUS_RY = 3;
inline constexpr int MAX_CENSUS_COST = 62;
inline constexpr int DEFAULT_P1 = 10;
inline constexpr int DEFAULT_P2 = 120;

struct SgmParams {
    int D = 128;
    int P1 = DEFAULT_P1;
    int P2 = DEFAULT_P2;
    int num_paths = 8;
};

struct SgmOutputs {
    std::vector<std::uint64_t> censusL, censusR;
    std::vector<std::uint8_t> cost;
    std::vector<std::uint16_t> S;
    std::vector<std::int16_t> dispL, dispR, dispLR;
};

struct StageTimings {
    double h2d_ms = 0, census_ms = 0, cost_ms = 0, agg_horiz_ms = 0;
    double agg_vert_diag_ms = 0, agg_total_ms = 0, wta_lr_ms = 0;
    double d2h_ms = 0, total_ms = 0;
    std::size_t gpu_mem_bytes = 0;
    int cpu_threads = 1;  // Actual team size in the CPU cost stage.
};

struct DiffReport {
    std::size_t count = 0, first_idx = 0;
    std::int64_t first_ref = 0, first_got = 0;
};

namespace sgm_detail {

inline std::int64_t diff_value(std::uint64_t value) {
    constexpr auto signed_max = std::numeric_limits<std::int64_t>::max();
    if (value <= static_cast<std::uint64_t>(signed_max)) {
        return static_cast<std::int64_t>(value);
    }
    return -1 - static_cast<std::int64_t>(std::numeric_limits<std::uint64_t>::max() - value);
}

template <typename T>
inline std::int64_t diff_value(T value) {
    return static_cast<std::int64_t>(value);
}

}  // namespace sgm_detail

// Extra elements count as mismatches. A missing first value is reported as zero.
template <typename T>
DiffReport diff_vectors(const std::vector<T>& ref, const std::vector<T>& got) {
    DiffReport report;
    const std::size_t common = ref.size() < got.size() ? ref.size() : got.size();
    for (std::size_t i = 0; i < common; ++i) {
        if (ref[i] != got[i]) {
            if (report.count == 0) {
                report.first_idx = i;
                report.first_ref = sgm_detail::diff_value(ref[i]);
                report.first_got = sgm_detail::diff_value(got[i]);
            }
            ++report.count;
        }
    }
    if (ref.size() != got.size()) {
        if (report.count == 0) {
            report.first_idx = common;
            report.first_ref = ref.size() > common ? sgm_detail::diff_value(ref[common]) : 0;
            report.first_got = got.size() > common ? sgm_detail::diff_value(got[common]) : 0;
        }
        report.count += (ref.size() > got.size() ? ref.size() : got.size()) - common;
    }
    return report;
}
