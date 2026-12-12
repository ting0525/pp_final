#pragma once

#include "image_io.h"
#include "sgm_types.h"

// Costs and output are pixel-major with D entries per pixel. Reverse traversal
// starts at the last pixel and keeps the output in the original pixel order.
std::vector<std::uint8_t> sgm_aggregate_1d_line(const std::vector<std::uint8_t>& cost,
                                              int D, int P1, int P2, bool reverse = false);

void sgm_v0_cpu(const GrayImage& left, const GrayImage& right, const SgmParams& params,
                SgmOutputs& out, StageTimings* timings = nullptr);

void sgm_v4_cpu(const GrayImage& left, const GrayImage& right, const SgmParams& params,
                SgmOutputs& out, StageTimings* timings = nullptr, int num_threads = 0);
bool sgm_v4_uses_avx512(const SgmParams& params);
