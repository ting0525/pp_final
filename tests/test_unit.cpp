#include "sgm_cpu.h"

#include <algorithm>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename T>
void require_equal(const std::vector<T>& expected, const std::vector<T>& actual, const char* label) {
    const auto diff = diff_vectors(expected, actual);
    if (diff.count != 0) {
        throw std::runtime_error(std::string(label) + " differs at index " + std::to_string(diff.first_idx) +
                                 " (expected " + std::to_string(diff.first_ref) + ", got " +
                                 std::to_string(diff.first_got) + ")");
    }
}

void test_hand_calculated_line() {
    constexpr int D = 3;
    const std::vector<std::uint8_t> cost = {1, 8, 9,  3, 2, 9,  1, 7, 8,  8, 7, 1,  9, 3, 4,  9, 8, 1};
    const std::vector<std::uint8_t> expected_right = {
        1, 8, 9,  3, 4, 15,  1, 8, 11,  8, 9, 7,  10, 5, 4,  12, 9, 1};
    const std::vector<std::uint8_t> expected_left = {
        1, 9, 12,  3, 4, 10,  7, 9, 8,  11, 8, 1,  15, 5, 4,  9, 8, 1};
    const std::vector<std::uint16_t> expected_sum = {
        2, 17, 21,  6, 8, 25,  8, 17, 19,  19, 17, 8,  25, 10, 8,  21, 17, 2};
    const std::vector<std::int16_t> expected_argmin = {0, 0, 0, 2, 2, 2};

    const auto right = sgm_aggregate_1d_line(cost, D, 2, 6);
    const auto left = sgm_aggregate_1d_line(cost, D, 2, 6, true);
    require_equal(expected_right, right, "Rightward path");
    require_equal(expected_left, left, "Leftward path");

    std::vector<std::uint16_t> sum(cost.size());
    std::vector<std::int16_t> argmin;
    for (std::size_t i = 0; i < sum.size(); ++i) {
        sum[i] = static_cast<std::uint16_t>(right[i]) + left[i];
    }
    for (std::size_t i = 0; i < sum.size(); i += D) {
        const auto* start = sum.data() + i;
        argmin.push_back(static_cast<std::int16_t>(std::min_element(start, start + D) - start));
    }
    require_equal(expected_sum, sum, "Sum of the two paths");
    require_equal(expected_argmin, argmin, "Hand-calculated argmin");
}

std::vector<std::uint16_t> aggregate_test_lines(int width, int height, const SgmParams& params,
                                               const std::vector<std::uint8_t>& cost) {
    const int directions[][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1},
                                 {1, 1}, {-1, 1}, {1, -1}, {-1, -1}};
    const auto inside = [&](int x, int y) { return x >= 0 && x < width && y >= 0 && y < height; };
    std::vector<std::uint16_t> sum(cost.size(), 0);
    for (int i = 0; i < params.num_paths; ++i) {
        const int dx = directions[i][0], dy = directions[i][1];
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                if (inside(x - dx, y - dy)) {
                    continue;
                }
                std::vector<std::uint8_t> line;
                std::vector<std::size_t> offsets;
                for (int px = x, py = y; inside(px, py); px += dx, py += dy) {
                    const std::size_t offset = (static_cast<std::size_t>(py) * width + px) * params.D;
                    offsets.push_back(offset);
                    line.insert(line.end(), cost.data() + offset, cost.data() + offset + params.D);
                }
                const auto path = sgm_aggregate_1d_line(line, params.D, params.P1, params.P2);
                require(*std::max_element(path.begin(), path.end()) <= 182, "Path costs exceed 182");
                for (std::size_t p = 0; p < offsets.size(); ++p) {
                    for (int d = 0; d < params.D; ++d) {
                        sum[offsets[p] + d] += path[p * params.D + d];
                    }
                }
            }
        }
    }
    return sum;
}

void test_synthetic_image() {
    constexpr int width = 20, height = 16, D = 8;
    constexpr int pixels = width * height;
    GrayImage left{width, height, std::vector<std::uint8_t>(pixels)};
    GrayImage right = left;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            left.data[y * width + x] = static_cast<std::uint8_t>(x * 37 + y * 17 + x * y * 13);
            right.data[y * width + x] = static_cast<std::uint8_t>(x * 19 + y * 53 + x * y * 7);
        }
    }

    SgmOutputs out;
    for (const int paths : {8, 4}) {
        const SgmParams params{D, DEFAULT_P1, DEFAULT_P2, paths};
        sgm_v0_cpu(left, right, params, out);
        require(out.censusL.size() == pixels && out.censusR.size() == pixels, "Unexpected census size");
        require(out.cost.size() == pixels * D && out.S.size() == pixels * D, "Unexpected volume size");
        require(out.dispL.size() == pixels && out.dispR.size() == pixels && out.dispLR.size() == pixels,
                "Unexpected disparity size");
        require(out.censusL[3 * width + 4] == 0x3878cccc94b69454ULL &&
                    out.censusR[3 * width + 4] == 0x3c101060830a1111ULL,
                "Interior census does not match the scan order");
        require(*std::max_element(out.S.begin(), out.S.end()) <= paths * 182, "Aggregate costs exceed path bound");
        require_equal(aggregate_test_lines(width, height, params, out.cost), out.S, "Synthetic path sum");

        int rejected = 0;
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const int p = y * width + x;
                if (x < CENSUS_RX || x >= width - CENSUS_RX || y < CENSUS_RY || y >= height - CENSUS_RY) {
                    require(out.censusL[p] == 0 && out.censusR[p] == 0, "Nonzero census at the border");
                }
                for (int d = 0; d < D; ++d) {
                    if (x < d) {
                        require(out.cost[p * D + d] == MAX_CENSUS_COST, "Incorrect invalid disparity cost");
                    } else {
                        const auto bits = out.censusL[p] ^ out.censusR[p - d];
                        int expected = 0;
                        for (int b = 0; b < MAX_CENSUS_COST; ++b) {
                            expected += static_cast<int>((bits >> b) & 1ULL);
                        }
                        require(out.cost[p * D + d] == expected, "Incorrect Hamming cost");
                    }
                }

                const int last_left = std::min(D - 1, x);
                const int last_right = std::min(D - 1, width - 1 - x);
                const int dl = out.dispL[p], dr = out.dispR[p];
                require(dl >= 0 && dl <= last_left && dr >= 0 && dr <= last_right,
                        "WTA selected an out-of-range disparity");
                for (int d = 0; d <= last_left; ++d) {
                    const auto chosen = out.S[p * D + dl], candidate = out.S[p * D + d];
                    require(chosen < candidate || (chosen == candidate && dl <= d), "Incorrect left WTA");
                }
                for (int d = 0; d <= last_right; ++d) {
                    const auto chosen = out.S[(p + dr) * D + dr], candidate = out.S[(p + d) * D + d];
                    require(chosen < candidate || (chosen == candidate && dr <= d), "Incorrect right WTA");
                }
                const bool consistent = std::abs(dl - out.dispR[p - dl]) <= 1;
                require(out.dispLR[p] == (consistent ? dl : -1), "Incorrect left-right consistency result");
                rejected += !consistent;
            }
        }
        require(rejected > 0 && rejected < pixels, "Fixture must exercise both LR outcomes");
    }

    const GrayImage flat{width, height, std::vector<std::uint8_t>(pixels, 42)};
    // Zero transition penalty keeps invalid-border costs from breaking the interior ties.
    sgm_v0_cpu(flat, flat, SgmParams{D, 0}, out);
    constexpr int p = 8 * width + 12;
    require(out.S[p * D] == out.S[p * D + 1] && out.S[p * D] == out.S[(p + 1) * D + 1],
            "Flat fixture must tie in both WTA searches");
    require(out.dispL[p] == 0 && out.dispR[p] == 0 && out.dispLR[p] == 0,
            "Ties must select and retain the smallest disparity");
}

}  // namespace

int main() {
    try {
        test_hand_calculated_line();
        std::cout << "PASS: six-pixel aggregation\n";
        test_synthetic_image();
        std::cout << "PASS: synthetic stereo image\n";
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
