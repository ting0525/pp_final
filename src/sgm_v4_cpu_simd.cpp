#include "sgm_cpu_common.h"

#include <memory>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX512BW__) && defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace {

using namespace sgm_cpu_detail;

constexpr std::size_t alignment = 64;
constexpr std::uint8_t pad_cost = 255;

#if defined(__AVX512BW__) && defined(__AVX512F__)
int reduce_byte_min(__m512i values) {
    const auto halves = _mm256_min_epu8(_mm512_castsi512_si256(values), _mm512_extracti64x4_epi64(values, 1));
    auto lanes = _mm_min_epu8(_mm256_castsi256_si128(halves), _mm256_extracti128_si256(halves, 1));
    lanes = _mm_min_epu8(lanes, _mm_srli_si128(lanes, 8));
    lanes = _mm_min_epu8(lanes, _mm_srli_si128(lanes, 4));
    lanes = _mm_min_epu8(lanes, _mm_srli_si128(lanes, 2));
    lanes = _mm_min_epu8(lanes, _mm_srli_si128(lanes, 1));
    return _mm_cvtsi128_si32(lanes) & 0xff;
}

void add_paths(__m256i values, std::uint16_t* sum) {
    const auto paths = _mm512_cvtepu8_epi16(values);
    _mm512_storeu_si512(sum, _mm512_add_epi16(_mm512_loadu_si512(sum), paths));
}

// 【CPU 加速對照：64-way AVX-512 向量化】一次計算 64 個 8-bit 路徑成本，再分兩組各 32 筆擴展成 16-bit 加進總分表 S
void aggregate_step_simd(const std::uint8_t* cost, const std::uint8_t* previous,
                         std::uint8_t* current, std::uint16_t* sum, int D, int P1, int P2) {
    auto minima = _mm512_load_si512(previous);
    for (int d = 64; d < D; d += 64) {
        minima = _mm512_min_epu8(minima, _mm512_load_si512(previous + d));
    }
    const auto minimum = _mm512_set1_epi8(static_cast<char>(reduce_byte_min(minima)));
    const auto penalty1 = _mm512_set1_epi8(static_cast<char>(P1));
    const auto min_plus_P2 = _mm512_adds_epu8(minimum, _mm512_set1_epi8(static_cast<char>(P2)));

    for (int d = 0; d < D; d += 64) {
        const auto same = _mm512_load_si512(previous + d);
        // Both path buffers provide 255 at previous[-1] and previous[D].
        // Saturating candidates at 255 preserves the min because same is a byte.
        const auto lower = _mm512_adds_epu8(_mm512_loadu_si512(previous + d - 1), penalty1);
        const auto higher = _mm512_adds_epu8(_mm512_loadu_si512(previous + d + 1), penalty1);
        const auto best = _mm512_min_epu8(_mm512_min_epu8(same, min_plus_P2), _mm512_min_epu8(lower, higher));
        const auto next = _mm512_add_epi8(_mm512_loadu_si512(cost + d), _mm512_sub_epi8(best, minimum));
        _mm512_store_si512(current + d, next);
        add_paths(_mm512_castsi512_si256(next), sum + d);
        add_paths(_mm512_extracti64x4_epi64(next, 1), sum + d + 32);
    }
}
#endif

void aggregate_step_scalar(const std::uint8_t* cost, const std::uint8_t* previous,
                           std::uint8_t* current, std::uint16_t* sum, int D, int P1, int P2) {
    const int minimum = *std::min_element(previous, previous + D);
    for (int d = 0; d < D; ++d) {
        current[d] = scalar_path_value(cost[d], previous, d, D, P1, minimum + P2, minimum);
        sum[d] += current[d];
    }
}

template <auto AggregateStep>
void aggregate_direction(int width, int height, int dx, int dy, const SgmParams& params,
                         SgmOutputs& out, std::uint8_t* scratch, std::size_t path_stride) {
    const int D = params.D;
    const int start_x = dx > 0 ? 0 : width - 1;
    const int start_y = dy > 0 ? 0 : height - 1;
    const std::int64_t top_routes = dy != 0 ? width : 0;
    // Diagonal routes share one incoming corner between the row and column.
    const std::int64_t side_routes = dx != 0 ? height - (dy != 0) : 0;

    #ifdef _OPENMP
    #pragma omp parallel
    #endif
    {
        int worker = 0;
        #ifdef _OPENMP
        worker = omp_get_thread_num();
        #endif
        auto* first = scratch + static_cast<std::size_t>(worker) * 2 * path_stride + alignment;
        auto* second = first + path_stride;
        first[-1] = first[D] = second[-1] = second[D] = pad_cost;

        #ifdef _OPENMP
        // 【CPU 多核心分工】8 執行緒動態領取路徑（每次 16 條），平衡斜角路徑長短不一的工作量
        #pragma omp for schedule(dynamic, 16)
        #endif
        for (std::int64_t route = 0; route < top_routes + side_routes; ++route) {
            int x = start_x;
            int y = start_y;
            if (route < top_routes) {
                x = static_cast<int>(route);
            } else {
                y = static_cast<int>(route - top_routes) + (dy > 0 ? 1 : 0);
            }

            auto* previous = first;
            auto* current = second;
            auto offset = (static_cast<std::size_t>(y) * width + x) * D;
            const auto* cost = out.cost.data();
            auto* sum = out.S.data();
            std::copy_n(cost + offset, D, previous);
            for (int d = 0; d < D; ++d) {
                sum[offset + d] += previous[d];
            }
            for (x += dx, y += dy; x >= 0 && x < width && y >= 0 && y < height; x += dx, y += dy) {
                offset = (static_cast<std::size_t>(y) * width + x) * D;
                AggregateStep(cost + offset, previous, current, sum + offset, D, params.P1, params.P2);
                std::swap(previous, current);
            }
        }
    }
}

}  // namespace

bool sgm_v4_uses_avx512(const SgmParams& params) {
#if defined(__AVX512BW__) && defined(__AVX512F__)
    return params.D > 0 && params.D % 64 == 0 &&
           params.P1 >= 0 && params.P1 <= 73 && params.P2 >= 0 && params.P2 <= 255;
#else
    (void)params;
    return false;
#endif
}

void sgm_v4_cpu(const GrayImage& left, const GrayImage& right, const SgmParams& params,
                SgmOutputs& out, StageTimings* timings, int num_threads) {
    const auto start = Clock::now();
    validate_inputs(left, right, params, out);
    int max_threads = 1;
    #ifdef _OPENMP
    if (num_threads > 0) {
        omp_set_num_threads(num_threads);
    }
    max_threads = omp_get_max_threads();
    #else
    (void)num_threads;
    #endif
    const int width = left.width;
    const int height = left.height;
    const int D = params.D;
    const auto pixels = left.data.size();
    StageTimings measured;

    const auto census_start = Clock::now();
    out.censusL.assign(pixels, 0);
    out.censusR.assign(pixels, 0);
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (int y = CENSUS_RY; y < height - CENSUS_RY; ++y) {
        census_row(left, out.censusL, y);
        census_row(right, out.censusR, y);
    }

    const auto cost_start = Clock::now();
    out.cost.assign(pixels * D, MAX_CENSUS_COST);
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (int y = 0; y < height; ++y) {
        #ifdef _OPENMP
        if (y == 0) {
            measured.cpu_threads = omp_get_num_threads();
        }
        #endif
        build_cost_row(width, D, out, y);
    }

    const auto agg_start = Clock::now();
    out.S.assign(out.cost.size(), 0);
    // Align both paths and leave room for their leading and trailing sentinels.
    const std::size_t path_stride = (static_cast<std::size_t>(D) / alignment + 2) * alignment;
    const std::size_t scratch_bytes = static_cast<std::size_t>(max_threads) * 2 * path_stride;
    std::vector<std::uint8_t> storage(scratch_bytes + alignment - 1);
    void* scratch = storage.data();
    auto space = storage.size();
    std::align(alignment, scratch_bytes, scratch, space);
    auto aggregate = aggregate_direction<aggregate_step_scalar>;
    #if defined(__AVX512BW__) && defined(__AVX512F__)
    if (sgm_v4_uses_avx512(params)) {
        aggregate = aggregate_direction<aggregate_step_simd>;
    }
    #endif
    auto run_direction = [&](int i) {
        aggregate(width, height, directions[i][0], directions[i][1], params, out,
                  static_cast<std::uint8_t*>(scratch), path_stride);
    };
    for (int i = 0; i < 2; ++i) {
        run_direction(i);
    }
    const auto vert_start = Clock::now();
    for (int i = 2; i < params.num_paths; ++i) {
        run_direction(i);
    }

    const auto wta_start = Clock::now();
    out.dispL.resize(pixels);
    out.dispR.resize(pixels);
    out.dispLR.resize(pixels);
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (int y = 0; y < height; ++y) {
        select_disparities_row(width, D, out, y);
    }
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
